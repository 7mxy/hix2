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

#include "hix2_metal_block_union.h"
#include "hix2_metal_common.h"
#include "hix2_metal_epilogue.h"
#include "hix2_metal_fwht.h"
#include "hix2_metal_gdn.h"
#include "hix2_metal_moe_sort.h"
#include "hix2_metal_mtp_w8.h"
#include "hix2_metal_nax.h"
#include "hix2_metal_reduce.h"
#include "hix2_metal_rkv_gqa.h"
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

struct Hix2Qwen4HcDownSiluInjArgs {
    uint64_t s_hat_va;
    uint64_t down_w_va;
    uint64_t inj_w_va;
    uint64_t hc_u_out_va;
    uint64_t hc_inj_out_va;
    uint32_t m_tokens;
    uint32_t r_hc;
    uint32_t hc_count;
    uint32_t hch_cols;
    float inv_hc;
    uint32_t pad;
};
static_assert(sizeof(Hix2Qwen4HcDownSiluInjArgs) == 64, "Hix2Qwen4HcDownSiluInjArgs size");

struct Hix2Qwen4HcUpGateMixArgs {
    uint64_t s_hat_va;
    uint64_t hc_u_va;
    uint64_t up_w_va;
    uint64_t out_va;
    uint32_t m_tokens;
    uint32_t hidden_size;
    uint32_t hc_count;
    uint32_t r_hc;
    float inv_hc;
    uint32_t pad;
};
static_assert(sizeof(Hix2Qwen4HcUpGateMixArgs) == 56, "Hix2Qwen4HcUpGateMixArgs size");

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

struct Hix2Qwen4GdnConvSilu2dArgs {
    uint64_t src_va;
    uint64_t dst_va;
    uint64_t conv_w_va;
    uint64_t conv_state_va;
    uint32_t m_tokens;
    uint32_t channels;
    uint32_t kernel_size;
    uint32_t chunk_t;
};

struct Hix2Qwen4GdnConvStateCommitArgs {
    uint64_t src_va;
    uint64_t conv_state_io_va;
    uint32_t m_tokens;
    uint32_t channels;
    uint32_t kernel_size;
    uint32_t dilation;
};

struct Hix2Qwen4GdnChunkPrepArgs {
    uint64_t qkv_va;
    uint64_t a_va;
    uint64_t b_va;
    uint64_t a_log_va;
    uint64_t dt_bias_va;
    uint64_t w_out_va;
    uint64_t uv_out_va;
    uint64_t kend_out_va;
    uint64_t qeff_out_va;
    uint64_t ointra_out_va;
    uint64_t decay_out_va;
    uint32_t m_tokens;
    uint32_t num_k_heads;
    uint32_t num_v_heads;
    uint32_t head_dim;
    float eps;
    float q_scale;
};
static_assert(sizeof(Hix2Qwen4GdnChunkPrepArgs) == 112, "Hix2Qwen4GdnChunkPrepArgs size");

struct Hix2Qwen4GdnChunkScanArgs {
    uint64_t w_va;
    uint64_t uv_va;
    uint64_t kend_va;
    uint64_t qeff_va;
    uint64_t ointra_va;
    uint64_t decay_va;
    uint64_t state_io_va;
    uint64_t y_raw_va;
    uint32_t m_tokens;
    uint32_t num_v_heads;
    uint32_t head_dim;
    uint32_t update_state;
};
static_assert(sizeof(Hix2Qwen4GdnChunkScanArgs) == 80, "Hix2Qwen4GdnChunkScanArgs size");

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

struct Hix2Qwen4GdnNormGateFwhtArgs {
    uint64_t y_raw_va;
    uint64_t z_va;
    uint64_t norm_w_va;
    uint64_t inv_col_scale_va;
    uint64_t out_i8_va;
    uint64_t out_sc_va;
    uint32_t m_tokens;
    uint32_t num_v_heads;
    uint32_t head_dim;
    uint32_t output_gate_type;
    uint32_t col_off;
    uint32_t seed;
    float eps;
    uint32_t pad;
    uint64_t fitq_sign_in_va;
    uint64_t out_sum_va;
};
static_assert(sizeof(Hix2Qwen4GdnNormGateFwhtArgs) == 96, "Hix2Qwen4GdnNormGateFwhtArgs size");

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

struct Hix2Qwen4QsaPrepRkvArgs {
    Hix2Qwen4QsaPrepArgs base;
    uint64_t side_slot_va;
    uint32_t side_sink_rows;
    uint32_t side_win_cap;
};

struct Hix2Qwen4QsaAttnRkvArgs {
    Hix2Qwen4QsaAttnArgs base;
    uint64_t side_slot_va;
    uint32_t side_sink_rows;
    uint32_t side_win_cap;
};

struct Hix2Qwen4QsaAttnSplitRkvArgs {
    Hix2Qwen4QsaAttnSplitArgs base;
    uint64_t side_slot_va;
    uint32_t side_sink_rows;
    uint32_t side_win_cap;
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
    if ((H & 7u) == 0u && (((uint64_t(src) | uint64_t(dst)) & 15ull) == 0ull)) {
        const uint nv4 = H >> 3;
        const device uint4* s4 = reinterpret_cast<const device uint4*>(src);
        device uint4* d4 = reinterpret_cast<device uint4*>(dst);
        for (uint i = tid; i < nv4; i += 256u) d4[i] = s4[i];
        return;
    }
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
    if ((H & 7u) == 0u && H <= 4096u && (((uint64_t(x) | uint64_t(w) | uint64_t(out)) & 15ull) == 0ull)) {
        const uint nv4 = H >> 3;
        const device uint4* x4 = reinterpret_cast<const device uint4*>(x);
        const device uint4* w4 = reinterpret_cast<const device uint4*>(w);
        device uint4* o4 = reinterpret_cast<device uint4*>(out);
        uint4 rx[2];
        float sq = 0.0f;
        uint k = 0u;
        for (uint i = tid; i < nv4; i += 256u) {
            const uint4 xv = x4[i];
            rx[k++] = xv;
            const half2 h0 = as_type<half2>(xv.x), h1 = as_type<half2>(xv.y);
            const half2 h2 = as_type<half2>(xv.z), h3 = as_type<half2>(xv.w);
            const float f0 = float(h0.x), f1 = float(h0.y), f2 = float(h1.x), f3 = float(h1.y);
            const float f4 = float(h2.x), f5 = float(h2.y), f6 = float(h3.x), f7 = float(h3.y);
            sq = fma(f0, f0, fma(f1, f1, fma(f2, f2, fma(f3, f3, fma(f4, f4, fma(f5, f5, fma(f6, f6, fma(f7, f7, sq))))))));
        }
        const float inv_rms = rsqrt(hix2_metal::kir_metal_block_sum_f32<256>(sq, tid, s_red) / float(H) + args.eps);
        k = 0u;
        for (uint i = tid; i < nv4; i += 256u) {
            const uint4 xv = rx[k++];
            const uint4 wv = w4[i];
            const half2 x0 = as_type<half2>(xv.x), x1 = as_type<half2>(xv.y);
            const half2 x2 = as_type<half2>(xv.z), x3 = as_type<half2>(xv.w);
            const half2 u0 = as_type<half2>(wv.x), u1 = as_type<half2>(wv.y);
            const half2 u2 = as_type<half2>(wv.z), u3 = as_type<half2>(wv.w);
            o4[i] = uint4(
                hix2_pack_h2_bits((float(x0.x) * inv_rms) * (1.0f + float(u0.x)), (float(x0.y) * inv_rms) * (1.0f + float(u0.y))),
                hix2_pack_h2_bits((float(x1.x) * inv_rms) * (1.0f + float(u1.x)), (float(x1.y) * inv_rms) * (1.0f + float(u1.y))),
                hix2_pack_h2_bits((float(x2.x) * inv_rms) * (1.0f + float(u2.x)), (float(x2.y) * inv_rms) * (1.0f + float(u2.y))),
                hix2_pack_h2_bits((float(x3.x) * inv_rms) * (1.0f + float(u3.x)), (float(x3.y) * inv_rms) * (1.0f + float(u3.y))));
        }
        return;
    }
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
    const float inv_s = args.inv_scale;
    if ((D & 7u) == 0u && ((uint64_t(x_io) & 15ull) == 0ull)) {
        const uint nv4 = D >> 3;
        device uint4* x4 = reinterpret_cast<device uint4*>(x_io);
        for (uint i = tid; i < nv4; i += 256u) {
            const uint4 v = x4[i];
            const half2 h0 = as_type<half2>(v.x), h1 = as_type<half2>(v.y);
            const half2 h2 = as_type<half2>(v.z), h3 = as_type<half2>(v.w);
            x4[i] = uint4(
                hix2_pack_h2_bits(q4_silu(float(h0.x) * inv_s), q4_silu(float(h0.y) * inv_s)),
                hix2_pack_h2_bits(q4_silu(float(h1.x) * inv_s), q4_silu(float(h1.y) * inv_s)),
                hix2_pack_h2_bits(q4_silu(float(h2.x) * inv_s), q4_silu(float(h2.y) * inv_s)),
                hix2_pack_h2_bits(q4_silu(float(h3.x) * inv_s), q4_silu(float(h3.y) * inv_s)));
        }
        return;
    }
    for (uint i = tid; i < D; i += 256u) {
        x_io[i] = hix2_f2h_bits(q4_silu(hix2_h_bits2f(x_io[i]) * inv_s));
    }
}

kernel void hix2_qwen4_hc_gate_mix_f16(
    constant Hix2Qwen4HcGateMixArgs& args [[buffer(0)]],
    uint3 bg [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]]) {
    const uint t = bg.x;
    if (t >= args.m_tokens) return;
    const uint H = args.hidden_size;
    const uint HC = args.hc_count;
    const device uint16_t* sh_base = reinterpret_cast<const device uint16_t*>(args.s_hat_va) + uint64_t(t) * HC * H;
    const device uint16_t* gl_base = reinterpret_cast<const device uint16_t*>(args.g_logits_va) + uint64_t(t) * HC * H;
    device uint16_t* out_row = reinterpret_cast<device uint16_t*>(args.out_va) + uint64_t(t) * H;
    if ((H & 7u) == 0u && (((uint64_t(sh_base) | uint64_t(gl_base) | uint64_t(out_row)) & 15ull) == 0ull)) {
        const uint nv4 = H >> 3;
        const uint idx = bg.y * 256u + tid;
        if (idx >= nv4) return;
        float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
        float a4 = 0.0f, a5 = 0.0f, a6 = 0.0f, a7 = 0.0f;
        for (uint c = 0u; c < HC; ++c) {
            const uint4 sv = reinterpret_cast<const device uint4*>(sh_base + uint64_t(c) * H)[idx];
            const uint4 gv = reinterpret_cast<const device uint4*>(gl_base + uint64_t(c) * H)[idx];
            const half2 s0 = as_type<half2>(sv.x), s1 = as_type<half2>(sv.y);
            const half2 s2 = as_type<half2>(sv.z), s3 = as_type<half2>(sv.w);
            const half2 g0 = as_type<half2>(gv.x), g1 = as_type<half2>(gv.y);
            const half2 g2 = as_type<half2>(gv.z), g3 = as_type<half2>(gv.w);
            a0 = fma(float(s0.x), 1.0f / (1.0f + exp(-float(g0.x))), a0);
            a1 = fma(float(s0.y), 1.0f / (1.0f + exp(-float(g0.y))), a1);
            a2 = fma(float(s1.x), 1.0f / (1.0f + exp(-float(g1.x))), a2);
            a3 = fma(float(s1.y), 1.0f / (1.0f + exp(-float(g1.y))), a3);
            a4 = fma(float(s2.x), 1.0f / (1.0f + exp(-float(g2.x))), a4);
            a5 = fma(float(s2.y), 1.0f / (1.0f + exp(-float(g2.y))), a5);
            a6 = fma(float(s3.x), 1.0f / (1.0f + exp(-float(g3.x))), a6);
            a7 = fma(float(s3.y), 1.0f / (1.0f + exp(-float(g3.y))), a7);
        }
        const float ihc = args.inv_hc;
        reinterpret_cast<device uint4*>(out_row)[idx] = uint4(
            hix2_pack_h2_bits(a0 * ihc, a1 * ihc),
            hix2_pack_h2_bits(a2 * ihc, a3 * ihc),
            hix2_pack_h2_bits(a4 * ihc, a5 * ihc),
            hix2_pack_h2_bits(a6 * ihc, a7 * ihc));
        return;
    }
    const uint i = bg.y * 256u + tid;
    if (i >= H) return;
    float acc = 0.0f;
    for (uint c = 0u; c < HC; ++c) {
        const uint64_t off = uint64_t(c) * H + i;
        const float sig = 1.0f / (1.0f + exp(-hix2_h_bits2f(gl_base[off])));
        acc += sig * hix2_h_bits2f(sh_base[off]);
    }
    out_row[i] = hix2_f2h_bits(acc * args.inv_hc);
}

// Fused HC down GEMV + SiLU(x * inv_hc) + optional inj logits GEMV (eliminates 2 launches/sublayer).
// Direct L1 reads of s_hat (0 bytes TG memory, 0 barriers!).
// Fast launch (M5U / multi-wave split-K): Grid (ceil(r_hc/2) + ceil(hc_count/2), m_tokens, 1), Threadgroup (256, 1, 1):
//   2 rows/TG split across 8 SIMD32 waves reusing s_hat[i] in registers + threadgroup float reduction.
// Compact launch (32t/TG): Grid (ceil(r_hc/2) + ceil(hc_count/2), m_tokens, 1), Threadgroup (32, 1, 1).
kernel void hix2_qwen4_hc_down_silu_inj_f16(
    constant Hix2Qwen4HcDownSiluInjArgs& args [[buffer(0)]],
    uint3 bg [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint3 tg_size [[threads_per_threadgroup]]) {
    const uint t = bg.y;
    if (t >= args.m_tokens) return;
    const uint HCH = args.hch_cols;
    const uint R = args.r_hc;
    const uint HC = args.hc_count;
    const bool has_inj = (args.inj_w_va != 0ull && args.hc_inj_out_va != 0ull);
    const device uint16_t* s_row = reinterpret_cast<const device uint16_t*>(args.s_hat_va) + uint64_t(t) * HCH;
    const device uint16_t* down_w = reinterpret_cast<const device uint16_t*>(args.down_w_va);
    const device uint16_t* inj_w = reinterpret_cast<const device uint16_t*>(args.inj_w_va);
    device uint16_t* u_out = reinterpret_cast<device uint16_t*>(args.hc_u_out_va) + uint64_t(t) * R;
    device uint16_t* inj_out = reinterpret_cast<device uint16_t*>(args.hc_inj_out_va) + uint64_t(t) * HC;

    const bool aligned_u4 = ((HCH & 7u) == 0u) &&
        (((args.s_hat_va | args.down_w_va | (has_inj ? args.inj_w_va : 0ull)) & 15ull) == 0ull);

    if (tg_size.x == 256u && aligned_u4) {
        threadgroup float red0[8];
        threadgroup float red1[8];
        const uint wave = tid >> 5;
        const uint lane = tid & 31u;
        const uint nv4 = HCH >> 3;
        const uint n_dn_tgs = (R + 1u) >> 1;
        const bool is_inj = (bg.x >= n_dn_tgs);
        if (is_inj && !has_inj) return;
        const uint row_limit = is_inj ? HC : R;
        const uint row0 = (is_inj ? (bg.x - n_dn_tgs) : bg.x) * 2u;
        if (row0 >= row_limit) return;
        const uint row1 = row0 + 1u;
        const device uint4* s4 = reinterpret_cast<const device uint4*>(s_row);
        const device uint4* w0 = reinterpret_cast<const device uint4*>(is_inj ? inj_w : down_w) + uint64_t(row0) * nv4;
        if (row1 < row_limit) {
            const device uint4* w1 = w0 + nv4;
            float a0 = 0.0f, b0 = 0.0f;
            for (uint i = tid; i < nv4; i += 256u) {
                const uint4 s0 = s4[i];
                a0 = hix2_dot_u4_f16(s0, w0[i], a0);
                b0 = hix2_dot_u4_f16(s0, w1[i], b0);
            }
            const float ws0 = simd_sum(a0);
            const float ws1 = simd_sum(b0);
            if (lane == 0u) {
                red0[wave] = ws0;
                red1[wave] = ws1;
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            if (tid == 0u) {
                float t0 = 0.0f, t1 = 0.0f;
                #pragma unroll
                for (uint k = 0u; k < 8u; ++k) {
                    t0 += red0[k];
                    t1 += red1[k];
                }
                if (is_inj) {
                    inj_out[row0] = hix2_f2h_bits(t0);
                    inj_out[row1] = hix2_f2h_bits(t1);
                } else {
                    u_out[row0] = hix2_f2h_bits(q4_silu(t0 * args.inv_hc));
                    u_out[row1] = hix2_f2h_bits(q4_silu(t1 * args.inv_hc));
                }
            }
        } else {
            float a0 = 0.0f;
            for (uint i = tid; i < nv4; i += 256u) {
                a0 = hix2_dot_u4_f16(s4[i], w0[i], a0);
            }
            const float ws0 = simd_sum(a0);
            if (lane == 0u) red0[wave] = ws0;
            threadgroup_barrier(mem_flags::mem_threadgroup);
            if (tid == 0u) {
                float t0 = 0.0f;
                #pragma unroll
                for (uint k = 0u; k < 8u; ++k) t0 += red0[k];
                if (is_inj) inj_out[row0] = hix2_f2h_bits(t0);
                else u_out[row0] = hix2_f2h_bits(q4_silu(t0 * args.inv_hc));
            }
        }
        return;
    }

    if (tg_size.x == 32u && aligned_u4) {
        const uint lane = tid;
        const uint nv4 = HCH >> 3;
        const uint n_dn_tgs = (R + 1u) >> 1;
        const bool is_inj = (bg.x >= n_dn_tgs);
        if (is_inj && !has_inj) return;
        const uint row_limit = is_inj ? HC : R;
        const uint row0 = (is_inj ? (bg.x - n_dn_tgs) : bg.x) * 2u;
        if (row0 >= row_limit) return;
        const uint row1 = row0 + 1u;
        const device uint4* s4 = reinterpret_cast<const device uint4*>(s_row);
        const device uint4* w0 = reinterpret_cast<const device uint4*>(is_inj ? inj_w : down_w) + uint64_t(row0) * nv4;
        if (row1 < row_limit) {
            const device uint4* w1 = w0 + nv4;
            float a0 = 0.0f, a1 = 0.0f, b0 = 0.0f, b1 = 0.0f;
            uint i = lane;
            for (; i + 32u < nv4; i += 64u) {
                const uint4 s0 = s4[i], s1 = s4[i + 32u];
                a0 = hix2_dot_u4_f16(s0, w0[i], a0);
                b0 = hix2_dot_u4_f16(s0, w1[i], b0);
                a1 = hix2_dot_u4_f16(s1, w0[i + 32u], a1);
                b1 = hix2_dot_u4_f16(s1, w1[i + 32u], b1);
            }
            if (i < nv4) {
                const uint4 s0 = s4[i];
                a0 = hix2_dot_u4_f16(s0, w0[i], a0);
                b0 = hix2_dot_u4_f16(s0, w1[i], b0);
            }
            const float t0 = simd_sum(a0 + a1);
            const float t1 = simd_sum(b0 + b1);
            if (lane == 0u) {
                if (is_inj) {
                    inj_out[row0] = hix2_f2h_bits(t0);
                    inj_out[row1] = hix2_f2h_bits(t1);
                } else {
                    u_out[row0] = hix2_f2h_bits(q4_silu(t0 * args.inv_hc));
                    u_out[row1] = hix2_f2h_bits(q4_silu(t1 * args.inv_hc));
                }
            }
        } else {
            float a0 = 0.0f, a1 = 0.0f;
            uint i = lane;
            for (; i + 32u < nv4; i += 64u) {
                a0 = hix2_dot_u4_f16(s4[i], w0[i], a0);
                a1 = hix2_dot_u4_f16(s4[i + 32u], w0[i + 32u], a1);
            }
            if (i < nv4) a0 = hix2_dot_u4_f16(s4[i], w0[i], a0);
            const float t0 = simd_sum(a0 + a1);
            if (lane == 0u) {
                if (is_inj) inj_out[row0] = hix2_f2h_bits(t0);
                else u_out[row0] = hix2_f2h_bits(q4_silu(t0 * args.inv_hc));
            }
        }
        return;
    }

    const uint wave = tid >> 5;
    const uint lane = tid & 31u;
    const uint n_waves = max(1u, tg_size.x >> 5);
    const uint r = bg.x * n_waves + wave;
    if (aligned_u4) {
        const uint nv4 = HCH >> 3;
        const device uint4* s4 = reinterpret_cast<const device uint4*>(s_row);
        if (r < R) {
            const device uint4* w4 = reinterpret_cast<const device uint4*>(down_w + uint64_t(r) * HCH);
            float acc0 = 0.0f, acc1 = 0.0f;
            uint i = lane;
            for (; i + 32u < nv4; i += 64u) {
                acc0 = hix2_dot_u4_f16(s4[i], w4[i], acc0);
                acc1 = hix2_dot_u4_f16(s4[i + 32u], w4[i + 32u], acc1);
            }
            if (i < nv4) acc0 = hix2_dot_u4_f16(s4[i], w4[i], acc0);
            const float tot = simd_sum(acc0 + acc1);
            if (lane == 0u) u_out[r] = hix2_f2h_bits(q4_silu(tot * args.inv_hc));
        }
        const uint n_down_tgs = (R + n_waves - 1u) / n_waves;
        if (has_inj) {
            for (uint c = bg.x; c < HC; c += n_down_tgs) {
                if (wave == 0u) {
                    const device uint4* iw4 = reinterpret_cast<const device uint4*>(inj_w + uint64_t(c) * HCH);
                    float iacc0 = 0.0f, iacc1 = 0.0f;
                    uint i = lane;
                    for (; i + 32u < nv4; i += 64u) {
                        iacc0 = hix2_dot_u4_f16(s4[i], iw4[i], iacc0);
                        iacc1 = hix2_dot_u4_f16(s4[i + 32u], iw4[i + 32u], iacc1);
                    }
                    if (i < nv4) iacc0 = hix2_dot_u4_f16(s4[i], iw4[i], iacc0);
                    const float itot = simd_sum(iacc0 + iacc1);
                    if (lane == 0u) inj_out[c] = hix2_f2h_bits(itot);
                }
            }
        }
        return;
    }

    if (r < R) {
        float acc = 0.0f;
        const device uint16_t* w_row = down_w + uint64_t(r) * HCH;
        for (uint i = lane; i < HCH; i += 32u) {
            acc = fma(hix2_h_bits2f(s_row[i]), hix2_h_bits2f(w_row[i]), acc);
        }
        const float tot = simd_sum(acc);
        if (lane == 0u) u_out[r] = hix2_f2h_bits(q4_silu(tot * args.inv_hc));
    }
    if (has_inj) {
        const uint n_down_tgs = (R + n_waves - 1u) / n_waves;
        for (uint c = bg.x; c < HC; c += n_down_tgs) {
            if (wave == 0u) {
                float acc = 0.0f;
                const device uint16_t* iw_row = inj_w + uint64_t(c) * HCH;
                for (uint i = lane; i < HCH; i += 32u) {
                    acc = fma(hix2_h_bits2f(s_row[i]), hix2_h_bits2f(iw_row[i]), acc);
                }
                const float tot = simd_sum(acc);
                if (lane == 0u) inj_out[c] = hix2_f2h_bits(tot);
            }
        }
    }
}

// Fused HC up GEMV + sigmoid gate mix (eliminates ple_key DRAM round-trip & 2nd launch).
// Keeps hc_u[256] in a SINGLE uint4 register per lane (zero TG memory, zero barriers!).
// Fast launch (M5U / higher occupancy): Grid (ceil(hidden_size / 8), m_tokens, 1), Threadgroup (64, 1, 1):
//   2 SIMD32 waves * 4 cols/wave with 4-way weight dot prefetch before simd_sum.
// Default launch: Grid (ceil(hidden_size / 32), m_tokens, 1), Threadgroup (128, 1, 1) (4 SIMD32 waves * 8 cols/wave).
kernel void hix2_qwen4_hc_up_gate_mix_f16(
    constant Hix2Qwen4HcUpGateMixArgs& args [[buffer(0)]],
    uint3 bg [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint3 tg_size [[threads_per_threadgroup]]) {
    const uint t = bg.y;
    if (t >= args.m_tokens) return;
    const uint wave = tid >> 5;
    const uint lane = tid & 31u;
    const uint H = args.hidden_size;
    const uint HC = args.hc_count;
    const uint R = args.r_hc;

    const device uint16_t* u_row = reinterpret_cast<const device uint16_t*>(args.hc_u_va) + uint64_t(t) * R;
    const device uint16_t* sh_row = reinterpret_cast<const device uint16_t*>(args.s_hat_va) + uint64_t(t) * HC * H;
    const device uint16_t* up_w = reinterpret_cast<const device uint16_t*>(args.up_w_va);
    device uint16_t* out_row = reinterpret_cast<device uint16_t*>(args.out_va) + uint64_t(t) * H;
    const float ihc = args.inv_hc;

    if (tg_size.x == 64u && R == 256u && (H & 3u) == 0u &&
        (((args.hc_u_va | args.up_w_va | args.s_hat_va | args.out_va) & 15ull) == 0ull)) {
        const uint col_base = (bg.x * 2u + wave) * 4u;
        if (col_base >= H) return;
        const uint4 u4 = reinterpret_cast<const device uint4*>(u_row)[lane];
        const device uint4* w4_base = reinterpret_cast<const device uint4*>(up_w);
        float out_f[4] = { 0.0f, 0.0f, 0.0f, 0.0f };
        for (uint c = 0u; c < HC; ++c) {
            const uint64_t wb = uint64_t(c * H + col_base) * 32u + lane;
            const float d0 = hix2_dot_u4_f16(u4, w4_base[wb + 0u], 0.0f);
            const float d1 = hix2_dot_u4_f16(u4, w4_base[wb + 32u], 0.0f);
            const float d2 = hix2_dot_u4_f16(u4, w4_base[wb + 64u], 0.0f);
            const float d3 = hix2_dot_u4_f16(u4, w4_base[wb + 96u], 0.0f);
            const uint2 sv = *reinterpret_cast<const device uint2*>(sh_row + uint64_t(c) * H + col_base);
            const half2 sh0 = as_type<half2>(sv.x), sh1 = as_type<half2>(sv.y);
            out_f[0] = fma(1.0f / (1.0f + exp(-simd_sum(d0))), float(sh0.x), out_f[0]);
            out_f[1] = fma(1.0f / (1.0f + exp(-simd_sum(d1))), float(sh0.y), out_f[1]);
            out_f[2] = fma(1.0f / (1.0f + exp(-simd_sum(d2))), float(sh1.x), out_f[2]);
            out_f[3] = fma(1.0f / (1.0f + exp(-simd_sum(d3))), float(sh1.y), out_f[3]);
        }
        if (lane == 0u) {
            *reinterpret_cast<device uint2*>(out_row + col_base) = uint2(
                hix2_pack_h2_bits(out_f[0] * ihc, out_f[1] * ihc),
                hix2_pack_h2_bits(out_f[2] * ihc, out_f[3] * ihc));
        }
        return;
    }

    const uint col_base = bg.x * 32u + wave * 8u;
    if (col_base >= H) return;

    if (R == 256u && (H & 7u) == 0u && (((args.hc_u_va | args.up_w_va | args.s_hat_va | args.out_va) & 15ull) == 0ull)) {
        // Exact Qwen4 fast path: all 256 halfs of hc_u fit in 1 uint4 register per lane!
        const uint4 u4 = reinterpret_cast<const device uint4*>(u_row)[lane];
        float out_f[8];
        #pragma unroll
        for (uint q = 0u; q < 8u; ++q) out_f[q] = 0.0f;
        for (uint c = 0u; c < HC; ++c) {
            const uint4 sv = *reinterpret_cast<const device uint4*>(sh_row + uint64_t(c) * H + col_base);
            const half2 sh0 = as_type<half2>(sv.x), sh1 = as_type<half2>(sv.y);
            const half2 sh2 = as_type<half2>(sv.z), sh3 = as_type<half2>(sv.w);
            const float sh_f[8] = {
                float(sh0.x), float(sh0.y), float(sh1.x), float(sh1.y),
                float(sh2.x), float(sh2.y), float(sh3.x), float(sh3.y)
            };
            const uint64_t w_base = uint64_t(c * H + col_base) * 32u + lane;
            const device uint4* w4_base = reinterpret_cast<const device uint4*>(up_w);
            #pragma unroll
            for (uint q = 0u; q < 8u; ++q) {
                const uint4 wv = w4_base[w_base + uint64_t(q) * 32u];
                const float logit = simd_sum(hix2_dot_u4_f16(u4, wv, 0.0f));
                const float sig = 1.0f / (1.0f + exp(-logit));
                out_f[q] = fma(sig, sh_f[q], out_f[q]);
            }
        }
        if (lane == 0u) {
            *reinterpret_cast<device uint4*>(out_row + col_base) = uint4(
                hix2_pack_h2_bits(out_f[0] * ihc, out_f[1] * ihc),
                hix2_pack_h2_bits(out_f[2] * ihc, out_f[3] * ihc),
                hix2_pack_h2_bits(out_f[4] * ihc, out_f[5] * ihc),
                hix2_pack_h2_bits(out_f[6] * ihc, out_f[7] * ihc));
        }
        return;
    }

    for (uint q = 0u; q < 8u; ++q) {
        const uint col = col_base + q;
        if (col >= H) break;
        float acc = 0.0f;
        for (uint c = 0u; c < HC; ++c) {
            const device uint16_t* w_row = up_w + uint64_t(c * H + col) * R;
            float dot = 0.0f;
            for (uint k = lane; k < R; k += 32u) {
                dot = fma(hix2_h_bits2f(u_row[k]), hix2_h_bits2f(w_row[k]), dot);
            }
            const float logit = simd_sum(dot);
            const float sig = 1.0f / (1.0f + exp(-logit));
            acc = fma(sig, hix2_h_bits2f(sh_row[uint64_t(c) * H + col]), acc);
        }
        if (lane == 0u) out_row[col] = hix2_f2h_bits(acc * ihc);
    }
}

template <uint32_t MVal>
static inline void hix2_qwen4_hc_down_silu_inj_m_exact(
    constant Hix2Qwen4HcDownSiluInjArgs& args,
    uint32_t row,
    bool is_inj,
    uint32_t wave,
    uint32_t lane,
    uint32_t tid,
    uint32_t nv4,
    const device uint4* s_base,
    const device uint4* w_row,
    device uint16_t* u_out,
    device uint16_t* inj_out,
    threadgroup float* s_out) {
    float acc[MVal];
    #pragma unroll
    for (uint m = 0u; m < MVal; ++m) acc[m] = 0.0f;
    const uint nv4_u4 = nv4 & ~1023u;
    uint i = tid;
    for (; i < nv4_u4; i += 256u * 4u) {
        uint4 w[4];
        #pragma unroll
        for (uint u = 0u; u < 4u; ++u) w[u] = w_row[i + u * 256u];
        #pragma unroll
        for (uint u = 0u; u < 4u; ++u) {
            const uint idx = i + u * 256u;
            #pragma unroll
            for (uint m = 0u; m < MVal; ++m) {
                acc[m] = hix2_dot_u4_f16(s_base[uint64_t(m) * nv4 + idx], w[u], acc[m]);
            }
        }
    }
    for (; i < nv4; i += 256u) {
        const uint4 wv = w_row[i];
        #pragma unroll
        for (uint m = 0u; m < MVal; ++m) {
            acc[m] = hix2_dot_u4_f16(s_base[uint64_t(m) * nv4 + i], wv, acc[m]);
        }
    }
    #pragma unroll
    for (uint m = 0u; m < MVal; ++m) {
        const float ws = simd_sum(acc[m]);
        if (lane == 0u) s_out[m * 8u + wave] = ws;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid < MVal) {
        float tot = 0.0f;
        #pragma unroll
        for (uint k = 0u; k < 8u; ++k) tot += s_out[tid * 8u + k];
        if (is_inj) inj_out[uint64_t(tid) * args.hc_count + row] = hix2_f2h_bits(tot);
        else u_out[uint64_t(tid) * args.r_hc + row] = hix2_f2h_bits(q4_silu(tot * args.inv_hc));
    }
}

// Multi-M HC down+SiLU+inj GEMV (M = 2..8): reads each down_w/inj_w row ONCE across all M tokens.
// 1-row/TG, Grid: (r_hc + (has_inj ? hc_count : 0), 1, 1), Threadgroup: (256, 1, 1).
// Branchless exact-M UNROLL_W=4 paths for M=5..8 and M<=4 (1.50x-1.73x cold-DRAM on M5U).
kernel void hix2_qwen4_hc_down_silu_inj_m_f16(
    constant Hix2Qwen4HcDownSiluInjArgs& args [[buffer(0)]],
    uint3 bg [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]]) {
    const uint M = args.m_tokens;
    const uint HCH = args.hch_cols;
    const uint R = args.r_hc;
    const uint HC = args.hc_count;
    const bool has_inj = (args.inj_w_va != 0ull && args.hc_inj_out_va != 0ull);
    const bool is_inj = (bg.x >= R);
    if (M == 0u || M > 8u || (is_inj && !has_inj)) return;
    const uint row = is_inj ? (bg.x - R) : bg.x;
    if (row >= (is_inj ? HC : R)) return;

    threadgroup float s_out[8 * 8];
    const uint wave = tid >> 5;
    const uint lane = tid & 31u;
    const uint nv4 = HCH >> 3;
    const device uint4* s_base = reinterpret_cast<const device uint4*>(args.s_hat_va);
    const device uint4* w_row = reinterpret_cast<const device uint4*>(is_inj ? args.inj_w_va : args.down_w_va) + uint64_t(row) * nv4;
    device uint16_t* u_out = reinterpret_cast<device uint16_t*>(args.hc_u_out_va);
    device uint16_t* inj_out = reinterpret_cast<device uint16_t*>(args.hc_inj_out_va);

    switch (M) {
        case 2u: hix2_qwen4_hc_down_silu_inj_m_exact<2u>(args, row, is_inj, wave, lane, tid, nv4, s_base, w_row, u_out, inj_out, s_out); return;
        case 3u: hix2_qwen4_hc_down_silu_inj_m_exact<3u>(args, row, is_inj, wave, lane, tid, nv4, s_base, w_row, u_out, inj_out, s_out); return;
        case 4u: hix2_qwen4_hc_down_silu_inj_m_exact<4u>(args, row, is_inj, wave, lane, tid, nv4, s_base, w_row, u_out, inj_out, s_out); return;
        case 5u: hix2_qwen4_hc_down_silu_inj_m_exact<5u>(args, row, is_inj, wave, lane, tid, nv4, s_base, w_row, u_out, inj_out, s_out); return;
        case 6u: hix2_qwen4_hc_down_silu_inj_m_exact<6u>(args, row, is_inj, wave, lane, tid, nv4, s_base, w_row, u_out, inj_out, s_out); return;
        case 7u: hix2_qwen4_hc_down_silu_inj_m_exact<7u>(args, row, is_inj, wave, lane, tid, nv4, s_base, w_row, u_out, inj_out, s_out); return;
        case 8u: hix2_qwen4_hc_down_silu_inj_m_exact<8u>(args, row, is_inj, wave, lane, tid, nv4, s_base, w_row, u_out, inj_out, s_out); return;
        default: hix2_qwen4_hc_down_silu_inj_m_exact<1u>(args, row, is_inj, wave, lane, tid, nv4, s_base, w_row, u_out, inj_out, s_out); return;
    }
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
    if ((H & 7u) == 0u && (((uint64_t(s_io) | uint64_t(sub)) & 15ull) == 0ull)) {
        const uint nv4 = H >> 3;
        device uint4* s4 = reinterpret_cast<device uint4*>(s_io);
        const device uint4* b4 = reinterpret_cast<const device uint4*>(sub);
        for (uint i = tid; i < nv4; i += 256u) {
            const uint4 sv = s4[i];
            const uint4 bv = b4[i];
            const half2 a0 = as_type<half2>(sv.x), a1 = as_type<half2>(sv.y);
            const half2 a2 = as_type<half2>(sv.z), a3 = as_type<half2>(sv.w);
            const half2 u0 = as_type<half2>(bv.x), u1 = as_type<half2>(bv.y);
            const half2 u2 = as_type<half2>(bv.z), u3 = as_type<half2>(bv.w);
            s4[i] = uint4(
                hix2_pack_h2_bits(fma(alpha, float(u0.x), float(a0.x)), fma(alpha, float(u0.y), float(a0.y))),
                hix2_pack_h2_bits(fma(alpha, float(u1.x), float(a1.x)), fma(alpha, float(u1.y), float(a1.y))),
                hix2_pack_h2_bits(fma(alpha, float(u2.x), float(a2.x)), fma(alpha, float(u2.y), float(a2.y))),
                hix2_pack_h2_bits(fma(alpha, float(u3.x), float(a3.x)), fma(alpha, float(u3.y), float(a3.y))));
        }
        return;
    }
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
    if ((H & 7u) == 0u && H <= 4096u && (((uint64_t(s_io) | uint64_t(sub) | uint64_t(nw) | uint64_t(s_hat)) & 15ull) == 0ull)) {
        const uint nv4 = H >> 3;
        device uint4* s4 = reinterpret_cast<device uint4*>(s_io);
        const device uint4* b4 = reinterpret_cast<const device uint4*>(sub);
        const device uint4* w4 = reinterpret_cast<const device uint4*>(nw);
        device uint4* o4 = reinterpret_cast<device uint4*>(s_hat);
        uint4 r_nv[2];
        float sq = 0.0f;
        uint k = 0u;
        for (uint i = tid; i < nv4; i += 256u) {
            const uint4 sv = s4[i];
            const uint4 bv = b4[i];
            const half2 a0 = as_type<half2>(sv.x), a1 = as_type<half2>(sv.y);
            const half2 a2 = as_type<half2>(sv.z), a3 = as_type<half2>(sv.w);
            const half2 u0 = as_type<half2>(bv.x), u1 = as_type<half2>(bv.y);
            const half2 u2 = as_type<half2>(bv.z), u3 = as_type<half2>(bv.w);
            const uint4 nv4_pk = uint4(
                hix2_pack_h2_bits(fma(alpha, float(u0.x), float(a0.x)), fma(alpha, float(u0.y), float(a0.y))),
                hix2_pack_h2_bits(fma(alpha, float(u1.x), float(a1.x)), fma(alpha, float(u1.y), float(a1.y))),
                hix2_pack_h2_bits(fma(alpha, float(u2.x), float(a2.x)), fma(alpha, float(u2.y), float(a2.y))),
                hix2_pack_h2_bits(fma(alpha, float(u3.x), float(a3.x)), fma(alpha, float(u3.y), float(a3.y))));
            s4[i] = nv4_pk;
            r_nv[k++] = nv4_pk;
            const half2 n0 = as_type<half2>(nv4_pk.x), n1 = as_type<half2>(nv4_pk.y);
            const half2 n2 = as_type<half2>(nv4_pk.z), n3 = as_type<half2>(nv4_pk.w);
            const float f0 = float(n0.x), f1 = float(n0.y), f2 = float(n1.x), f3 = float(n1.y);
            const float f4 = float(n2.x), f5 = float(n2.y), f6 = float(n3.x), f7 = float(n3.y);
            sq = fma(f0, f0, fma(f1, f1, fma(f2, f2, fma(f3, f3, fma(f4, f4, fma(f5, f5, fma(f6, f6, fma(f7, f7, sq))))))));
        }
        const float inv_rms = rsqrt(hix2_metal::kir_metal_block_sum_f32<256>(sq, tid, s_red) / float(H) + args.eps);
        k = 0u;
        for (uint i = tid; i < nv4; i += 256u) {
            const uint4 nv4_pk = r_nv[k++];
            const uint4 wv = w4[i];
            const half2 n0 = as_type<half2>(nv4_pk.x), n1 = as_type<half2>(nv4_pk.y);
            const half2 n2 = as_type<half2>(nv4_pk.z), n3 = as_type<half2>(nv4_pk.w);
            const half2 v0 = as_type<half2>(wv.x), v1 = as_type<half2>(wv.y);
            const half2 v2 = as_type<half2>(wv.z), v3 = as_type<half2>(wv.w);
            o4[i] = uint4(
                hix2_pack_h2_bits((float(n0.x) * inv_rms) * (1.0f + float(v0.x)), (float(n0.y) * inv_rms) * (1.0f + float(v0.y))),
                hix2_pack_h2_bits((float(n1.x) * inv_rms) * (1.0f + float(v1.x)), (float(n1.y) * inv_rms) * (1.0f + float(v1.y))),
                hix2_pack_h2_bits((float(n2.x) * inv_rms) * (1.0f + float(v2.x)), (float(n2.y) * inv_rms) * (1.0f + float(v2.y))),
                hix2_pack_h2_bits((float(n3.x) * inv_rms) * (1.0f + float(v3.x)), (float(n3.y) * inv_rms) * (1.0f + float(v3.y))));
        }
        return;
    }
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

struct Hix2Qwen4HcCombineNormQuantInjArgs {
    uint64_t s_io_va;
    uint64_t sublayer_out_va;
    uint64_t inj_logits_va;
    uint64_t norm_w_va;
    uint64_t next_inj_w_va;
    uint64_t s_hat_out_va;
    uint64_t s_hat_i8_out_va;
    uint64_t s_hat_sc_out_va;
    uint64_t next_hc_inj_out_va;
    uint32_t m_tokens;
    uint32_t hidden_size;
    uint32_t hc_count;
    float inv_hc;
    float eps;
    uint32_t pad;
};

// Fused prefill HC residual combine + RMSNorm + optional s_hat write + per-row INT8 quant + optional hc_inj
// (2.362x vs unfused triple on M5U: 792.4 -> 335.4 us, saves 457 us/call, dsc=0.000e+00).
// Grid: (m_tokens, 1, 1), Threadgroup: (256, 1, 1). Requires H=2048, HC=4, 16-byte aligned pointers.
kernel void hix2_qwen4_hc_combine_norm_quant_inj_f16(
    constant Hix2Qwen4HcCombineNormQuantInjArgs& a [[buffer(0)]],
    uint3 bg [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]]) {
    const uint t = bg.x;
    if (t >= a.m_tokens || a.hidden_size != 2048u || a.hc_count != 4u) return;
    threadgroup float s_rms[4][8];
    threadgroup float s_max[8];
    threadgroup float s_inj[4][8];
    const uint H = 2048u;
    const uint HC = 4u;
    const uint nv4 = H >> 3;
    const uint hch_v4 = (H * HC) >> 3;
    const uint wave = tid >> 5;
    const uint lane = tid & 31u;
    device uint4* s_base = reinterpret_cast<device uint4*>(a.s_io_va) + uint64_t(t) * HC * nv4;
    const device uint4* b4 = reinterpret_cast<const device uint4*>(a.sublayer_out_va) + uint64_t(t) * nv4;
    const device uint4* w_base = reinterpret_cast<const device uint4*>(a.norm_w_va);
    const device uint4* iw_base = reinterpret_cast<const device uint4*>(a.next_inj_w_va);
    device uint4* o_base = (a.s_hat_out_va != 0ull)
        ? (reinterpret_cast<device uint4*>(a.s_hat_out_va) + uint64_t(t) * HC * nv4)
        : nullptr;
    device uint2* q_base = reinterpret_cast<device uint2*>(a.s_hat_i8_out_va) + uint64_t(t) * HC * nv4;
    const device uint16_t* inj = reinterpret_cast<const device uint16_t*>(a.inj_logits_va) + uint64_t(t) * HC;
    const bool do_inj = (a.next_inj_w_va != 0ull && a.next_hc_inj_out_va != 0ull);

    const uint4 bv = b4[tid];
    const half2 u0 = as_type<half2>(bv.x), u1 = as_type<half2>(bv.y);
    const half2 u2 = as_type<half2>(bv.z), u3 = as_type<half2>(bv.w);
    const float uf[8] = {float(u0.x), float(u0.y), float(u1.x), float(u1.y), float(u2.x), float(u2.y), float(u3.x), float(u3.y)};

    uint4 sh_pk[4];
    #pragma unroll
    for (uint c = 0u; c < 4u; ++c) {
        const float alpha = 2.0f / (1.0f + exp(-hix2_h_bits2f(inj[c]) * a.inv_hc));
        const uint4 sv = s_base[c * nv4 + tid];
        const half2 a0 = as_type<half2>(sv.x), a1 = as_type<half2>(sv.y);
        const half2 a2 = as_type<half2>(sv.z), a3 = as_type<half2>(sv.w);
        const float n0 = float(half(fma(alpha, uf[0], float(a0.x)))), n1 = float(half(fma(alpha, uf[1], float(a0.y))));
        const float n2 = float(half(fma(alpha, uf[2], float(a1.x)))), n3 = float(half(fma(alpha, uf[3], float(a1.y))));
        const float n4 = float(half(fma(alpha, uf[4], float(a2.x)))), n5 = float(half(fma(alpha, uf[5], float(a2.y))));
        const float n6 = float(half(fma(alpha, uf[6], float(a3.x)))), n7 = float(half(fma(alpha, uf[7], float(a3.y))));
        const uint4 pk = uint4(
            hix2_pack_h2_bits(n0, n1), hix2_pack_h2_bits(n2, n3),
            hix2_pack_h2_bits(n4, n5), hix2_pack_h2_bits(n6, n7));
        s_base[c * nv4 + tid] = pk;
        sh_pk[c] = pk;
        const float sq = simd_sum(fma(n0, n0, fma(n1, n1, fma(n2, n2, fma(n3, n3, fma(n4, n4, fma(n5, n5, fma(n6, n6, n7 * n7))))))));
        if (lane == 0u) s_rms[c][wave] = sq;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    float am_local = 0.0f;
    float d_inj[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    #pragma unroll
    for (uint c = 0u; c < 4u; ++c) {
        const float s = (s_rms[c][0] + s_rms[c][1] + s_rms[c][2] + s_rms[c][3]) +
                        (s_rms[c][4] + s_rms[c][5] + s_rms[c][6] + s_rms[c][7]);
        const float ir = rsqrt(s / float(H) + a.eps);
        const uint4 pk = sh_pk[c];
        const uint4 wv = w_base[c * nv4 + tid];
        const half2 n0 = as_type<half2>(pk.x), n1 = as_type<half2>(pk.y);
        const half2 n2 = as_type<half2>(pk.z), n3 = as_type<half2>(pk.w);
        const half2 v0 = as_type<half2>(wv.x), v1 = as_type<half2>(wv.y);
        const half2 v2 = as_type<half2>(wv.z), v3 = as_type<half2>(wv.w);
        const uint4 opk = uint4(
            hix2_pack_h2_bits((float(n0.x) * ir) * (1.0f + float(v0.x)), (float(n0.y) * ir) * (1.0f + float(v0.y))),
            hix2_pack_h2_bits((float(n1.x) * ir) * (1.0f + float(v1.x)), (float(n1.y) * ir) * (1.0f + float(v1.y))),
            hix2_pack_h2_bits((float(n2.x) * ir) * (1.0f + float(v2.x)), (float(n2.y) * ir) * (1.0f + float(v2.y))),
            hix2_pack_h2_bits((float(n3.x) * ir) * (1.0f + float(v3.x)), (float(n3.y) * ir) * (1.0f + float(v3.y))));
        if (o_base != nullptr) o_base[c * nv4 + tid] = opk;
        sh_pk[c] = opk;
        const half2 p0 = as_type<half2>(opk.x), p1 = as_type<half2>(opk.y);
        const half2 p2 = as_type<half2>(opk.z), p3 = as_type<half2>(opk.w);
        const float f0 = float(p0.x), f1 = float(p0.y), f2 = float(p1.x), f3 = float(p1.y);
        const float f4 = float(p2.x), f5 = float(p2.y), f6 = float(p3.x), f7 = float(p3.y);
        am_local = max(am_local, max(max(fabs(f0), fabs(f1)), max(fabs(f2), fabs(f3))));
        am_local = max(am_local, max(max(fabs(f4), fabs(f5)), max(fabs(f6), fabs(f7))));
        if (do_inj) {
            #pragma unroll
            for (uint o = 0u; o < 4u; ++o) {
                const uint4 iw = iw_base[o * hch_v4 + c * nv4 + tid];
                const half2 g0 = as_type<half2>(iw.x), g1 = as_type<half2>(iw.y);
                const half2 g2 = as_type<half2>(iw.z), g3 = as_type<half2>(iw.w);
                d_inj[o] = fma(f0, float(g0.x), fma(f1, float(g0.y), fma(f2, float(g1.x), fma(f3, float(g1.y),
                           fma(f4, float(g2.x), fma(f5, float(g2.y), fma(f6, float(g3.x), fma(f7, float(g3.y), d_inj[o]))))))));
            }
        }
    }
    const float am_w = simd_max(am_local);
    if (lane == 0u) s_max[wave] = am_w;
    if (do_inj) {
        #pragma unroll
        for (uint o = 0u; o < 4u; ++o) {
            const float dw = simd_sum(d_inj[o]);
            if (lane == 0u) s_inj[o][wave] = dw;
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const float am = max(max(max(s_max[0], s_max[1]), max(s_max[2], s_max[3])),
                         max(max(s_max[4], s_max[5]), max(s_max[6], s_max[7])));
    const float sc = (am > 0.0f) ? (am / 127.0f) : 0.0f;
    const float inv = (am > 0.0f) ? (127.0f / am) : 0.0f;
    if (tid == 0u) reinterpret_cast<device float*>(a.s_hat_sc_out_va)[t] = sc;
    if (do_inj && tid < 4u) {
        const float tot = (s_inj[tid][0] + s_inj[tid][1] + s_inj[tid][2] + s_inj[tid][3]) +
                          (s_inj[tid][4] + s_inj[tid][5] + s_inj[tid][6] + s_inj[tid][7]);
        reinterpret_cast<device uint16_t*>(a.next_hc_inj_out_va)[uint64_t(t) * HC + tid] = hix2_f2h_bits(tot);
    }
    #pragma unroll
    for (uint c = 0u; c < 4u; ++c) {
        const uint4 pk = sh_pk[c];
        const half2 h0 = as_type<half2>(pk.x), h1 = as_type<half2>(pk.y);
        const half2 h2 = as_type<half2>(pk.z), h3 = as_type<half2>(pk.w);
        const char4 c0 = char4(
            int8_t(clamp(int(rint(float(h0.x) * inv)), -127, 127)),
            int8_t(clamp(int(rint(float(h0.y) * inv)), -127, 127)),
            int8_t(clamp(int(rint(float(h1.x) * inv)), -127, 127)),
            int8_t(clamp(int(rint(float(h1.y) * inv)), -127, 127)));
        const char4 c1 = char4(
            int8_t(clamp(int(rint(float(h2.x) * inv)), -127, 127)),
            int8_t(clamp(int(rint(float(h2.y) * inv)), -127, 127)),
            int8_t(clamp(int(rint(float(h3.x) * inv)), -127, 127)),
            int8_t(clamp(int(rint(float(h3.y) * inv)), -127, 127)));
        q_base[c * nv4 + tid] = uint2(as_type<uint32_t>(c0), as_type<uint32_t>(c1));
    }
}

struct Hix2Qwen4HcCombineNormDownArgs {
    uint64_t s_io_va;
    uint64_t s_io_out_va;
    uint64_t sublayer_out_va;
    uint64_t inj_logits_va;
    uint64_t norm_w_va;
    uint64_t s_hat_out_va;
    uint64_t down_w_va;
    uint64_t inj_w_va;
    uint64_t hc_u_out_va;
    uint64_t hc_inj_out_va;
    uint32_t hidden_size;
    uint32_t r_hc;
    uint32_t hc_count;
    float inv_hc;
    float eps;
    uint32_t pad;
};

// Fused HC residual combine + RMSNorm + down_silu + inj GEMV (M=1, HC=4, H=2048, 16-byte aligned).
// 1-row-per-TG zero-s_hat_tg fast path: prefetches all 4 streams, norm weights, and row weights upfront
// (0 B s_hat_tg, 260 TGs × 256 threads -> 1.62× faster cold-DRAM, 388 -> 626 GB/s on M5U).
// Grid: (r_hc + (has_inj ? hc_count : 0), 1, 1), Threadgroup: (256, 1, 1).
kernel void hix2_qwen4_hc_combine_norm_down_silu_inj_f16(
    constant Hix2Qwen4HcCombineNormDownArgs& a [[buffer(0)]],
    uint3 bg [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]]) {
    const uint H = a.hidden_size; // 2048
    const uint R = a.r_hc;
    const uint HC = a.hc_count; // 4
    const uint nv4_h = H >> 3; // 256
    const uint nv4_all = nv4_h * HC; // 1024
    const bool has_inj = (a.inj_w_va != 0ull && a.hc_inj_out_va != 0ull);
    const bool is_inj = (bg.x >= R);
    if (is_inj && !has_inj) return;
    const uint row = is_inj ? (bg.x - R) : bg.x;
    if (row >= (is_inj ? HC : R)) return;

    threadgroup float s_sq[4][8];
    threadgroup float s_out[8];
    const bool is_writer = (bg.x == 0u);
    const uint4 bv = reinterpret_cast<const device uint4*>(a.sublayer_out_va)[tid];
    const half2 u0 = as_type<half2>(bv.x), u1 = as_type<half2>(bv.y);
    const half2 u2 = as_type<half2>(bv.z), u3 = as_type<half2>(bv.w);
    const device uint16_t* il = reinterpret_cast<const device uint16_t*>(a.inj_logits_va);
    const device uint4* w_row = reinterpret_cast<const device uint4*>(is_inj ? a.inj_w_va : a.down_w_va) + uint64_t(row) * nv4_all;

    // Issue all 4× (stream, norm_w, weight_row) loads upfront for maximum DRAM MLP.
    uint4 sv_arr[4], nw_arr[4], wv_arr[4];
    float sq_arr[4];
    #pragma unroll
    for (uint c = 0u; c < 4u; ++c) {
        sv_arr[c] = (reinterpret_cast<const device uint4*>(a.s_io_va) + c * nv4_h)[tid];
        nw_arr[c] = (reinterpret_cast<const device uint4*>(a.norm_w_va) + c * nv4_h)[tid];
        wv_arr[c] = w_row[c * nv4_h + tid];
    }
    #pragma unroll
    for (uint c = 0u; c < 4u; ++c) {
        const float alpha = 2.0f / (1.0f + exp(-hix2_h_bits2f(il[c]) * a.inv_hc));
        const half2 a0 = as_type<half2>(sv_arr[c].x), a1 = as_type<half2>(sv_arr[c].y);
        const half2 a2 = as_type<half2>(sv_arr[c].z), a3 = as_type<half2>(sv_arr[c].w);
        const uint4 pk = uint4(
            hix2_pack_h2_bits(fma(alpha, float(u0.x), float(a0.x)), fma(alpha, float(u0.y), float(a0.y))),
            hix2_pack_h2_bits(fma(alpha, float(u1.x), float(a1.x)), fma(alpha, float(u1.y), float(a1.y))),
            hix2_pack_h2_bits(fma(alpha, float(u2.x), float(a2.x)), fma(alpha, float(u2.y), float(a2.y))),
            hix2_pack_h2_bits(fma(alpha, float(u3.x), float(a3.x)), fma(alpha, float(u3.y), float(a3.y))));
        sv_arr[c] = pk;
        if (is_writer) (reinterpret_cast<device uint4*>(a.s_io_out_va) + c * nv4_h)[tid] = pk;
        const half2 n0 = as_type<half2>(pk.x), n1 = as_type<half2>(pk.y);
        const half2 n2 = as_type<half2>(pk.z), n3 = as_type<half2>(pk.w);
        sq_arr[c] = simd_sum(fma(float(n0.x), float(n0.x), fma(float(n0.y), float(n0.y),
                    fma(float(n1.x), float(n1.x), fma(float(n1.y), float(n1.y),
                    fma(float(n2.x), float(n2.x), fma(float(n2.y), float(n2.y),
                    fma(float(n3.x), float(n3.x), float(n3.y) * float(n3.y)))))))));
    }
    if ((tid & 31u) == 0u) {
        #pragma unroll
        for (uint c = 0u; c < 4u; ++c) s_sq[c][tid >> 5] = sq_arr[c];
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float acc = 0.0f;
    #pragma unroll
    for (uint c = 0u; c < 4u; ++c) {
        const float tot = s_sq[c][0] + s_sq[c][1] + s_sq[c][2] + s_sq[c][3] +
                          s_sq[c][4] + s_sq[c][5] + s_sq[c][6] + s_sq[c][7];
        const float inv_rms = rsqrt(tot / float(H) + a.eps);
        const half2 n0 = as_type<half2>(sv_arr[c].x), n1 = as_type<half2>(sv_arr[c].y);
        const half2 n2 = as_type<half2>(sv_arr[c].z), n3 = as_type<half2>(sv_arr[c].w);
        const half2 v0 = as_type<half2>(nw_arr[c].x), v1 = as_type<half2>(nw_arr[c].y);
        const half2 v2 = as_type<half2>(nw_arr[c].z), v3 = as_type<half2>(nw_arr[c].w);
        const uint4 sh = uint4(
            hix2_pack_h2_bits((float(n0.x) * inv_rms) * (1.0f + float(v0.x)), (float(n0.y) * inv_rms) * (1.0f + float(v0.y))),
            hix2_pack_h2_bits((float(n1.x) * inv_rms) * (1.0f + float(v1.x)), (float(n1.y) * inv_rms) * (1.0f + float(v1.y))),
            hix2_pack_h2_bits((float(n2.x) * inv_rms) * (1.0f + float(v2.x)), (float(n2.y) * inv_rms) * (1.0f + float(v2.y))),
            hix2_pack_h2_bits((float(n3.x) * inv_rms) * (1.0f + float(v3.x)), (float(n3.y) * inv_rms) * (1.0f + float(v3.y))));
        if (is_writer) (reinterpret_cast<device uint4*>(a.s_hat_out_va) + c * nv4_h)[tid] = sh;
        acc = hix2_dot_u4_f16(sh, wv_arr[c], acc);
    }
    const float ws = simd_sum(acc);
    if ((tid & 31u) == 0u) s_out[tid >> 5] = ws;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid == 0u) {
        float t = 0.0f;
        #pragma unroll
        for (uint k = 0u; k < 8u; ++k) t += s_out[k];
        if (is_inj) reinterpret_cast<device uint16_t*>(a.hc_inj_out_va)[row] = hix2_f2h_bits(t);
        else reinterpret_cast<device uint16_t*>(a.hc_u_out_va)[row] = hix2_f2h_bits(q4_silu(t * a.inv_hc));
    }
}

struct Hix2Qwen4MoeCombineHcCnDownArgs {
    uint64_t s_io_va;
    uint64_t s_io_out_va;
    uint64_t x_va;
    uint64_t routed_outs_va;
    uint64_t shared_out_va;
    uint64_t shared_gate_w_va;
    uint64_t router_wts_va;
    uint64_t sublayer_out_va;
    uint64_t inj_logits_va;
    uint64_t norm_w_va;
    uint64_t s_hat_out_va;
    uint64_t down_w_va;
    uint64_t inj_w_va;
    uint64_t hc_u_out_va;
    uint64_t hc_inj_out_va;
    uint32_t hidden_size;
    uint32_t top_k;
    uint32_t r_hc;
    uint32_t hc_count;
    float inv_hc;
    float eps;
    uint32_t pad0;
    uint32_t pad1;
};
static_assert(sizeof(Hix2Qwen4MoeCombineHcCnDownArgs) == 152, "Hix2Qwen4MoeCombineHcCnDownArgs size");

// Fused MoE combine + HC residual combine + RMSNorm + down_silu + inj GEMV (M=1, HC=4, H=2048).
// 1-row-per-TG zero-s_hat_tg fast path (260 TGs × 256 threads).
// Eliminates the standalone 1-TG moe_combine launch + q_pipe barrier (-40 launches/barriers/tok).
// Grid: (r_hc + (has_inj ? hc_count : 0), 1, 1), Threadgroup: (256, 1, 1).
kernel void hix2_qwen4_moe_combine_hc_cn_down_silu_inj_f16(
    constant Hix2Qwen4MoeCombineHcCnDownArgs& a [[buffer(0)]],
    uint3 bg [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]]) {
    const uint H = a.hidden_size; // 2048
    const uint K = a.top_k;
    const uint R = a.r_hc;
    const uint HC = a.hc_count; // 4
    const uint nv4_h = H >> 3; // 256
    const uint nv4_all = nv4_h * HC; // 1024
    const bool has_inj = (a.inj_w_va != 0ull && a.hc_inj_out_va != 0ull);
    const bool is_inj = (bg.x >= R);
    if (is_inj && !has_inj) return;
    const uint row = is_inj ? (bg.x - R) : bg.x;
    if (row >= (is_inj ? HC : R)) return;

    threadgroup float s_red[8];
    threadgroup float s_sq[4][8];
    const bool is_writer = (bg.x == 0u);

    // 1. Inline moe_combine_f16 for element slice tid (8 fp16s).
    const device uint4* x4 = reinterpret_cast<const device uint4*>(a.x_va);
    const device uint4* sgw4 = reinterpret_cast<const device uint4*>(a.shared_gate_w_va);
    const float dot_sg = hix2_dot_u4_f16(x4[tid], sgw4[tid], 0.0f);
    const float sg = 1.0f / (1.0f + exp(-hix2_metal::kir_metal_block_sum_f32<256>(dot_sg, tid, s_red)));
    const uint4 sv_sh = reinterpret_cast<const device uint4*>(a.shared_out_va)[tid];
    float acc0, acc1, acc2, acc3, acc4, acc5, acc6, acc7;
    hix2_unpack_h2_word(sv_sh.x, acc0, acc1);
    hix2_unpack_h2_word(sv_sh.y, acc2, acc3);
    hix2_unpack_h2_word(sv_sh.z, acc4, acc5);
    hix2_unpack_h2_word(sv_sh.w, acc6, acc7);
    acc0 *= sg; acc1 *= sg; acc2 *= sg; acc3 *= sg;
    acc4 *= sg; acc5 *= sg; acc6 *= sg; acc7 *= sg;
    const bool has_rw = (a.router_wts_va != 0ull);
    const device float* rw = has_rw ? reinterpret_cast<const device float*>(a.router_wts_va) : nullptr;
    const device uint4* rt4 = reinterpret_cast<const device uint4*>(a.routed_outs_va);
    for (uint k = 0u; k < K; ++k) {
        const float w = has_rw ? rw[k] : 1.0f;
        const uint4 rv = rt4[uint64_t(k) * nv4_h + tid];
        float r0, r1, r2, r3, r4, r5, r6, r7;
        hix2_unpack_h2_word(rv.x, r0, r1);
        hix2_unpack_h2_word(rv.y, r2, r3);
        hix2_unpack_h2_word(rv.z, r4, r5);
        hix2_unpack_h2_word(rv.w, r6, r7);
        acc0 = fma(w, r0, acc0); acc1 = fma(w, r1, acc1);
        acc2 = fma(w, r2, acc2); acc3 = fma(w, r3, acc3);
        acc4 = fma(w, r4, acc4); acc5 = fma(w, r5, acc5);
        acc6 = fma(w, r6, acc6); acc7 = fma(w, r7, acc7);
    }
    const uint4 bv = uint4(
        hix2_pack_h2_bits(acc0, acc1),
        hix2_pack_h2_bits(acc2, acc3),
        hix2_pack_h2_bits(acc4, acc5),
        hix2_pack_h2_bits(acc6, acc7));
    if (is_writer && a.sublayer_out_va != 0ull) {
        reinterpret_cast<device uint4*>(a.sublayer_out_va)[tid] = bv;
    }

    // 2. Prefetch all 4 streams, norm weights, and weight_row slices upfront (zero s_hat_tg).
    const device uint16_t* il = reinterpret_cast<const device uint16_t*>(a.inj_logits_va);
    const device uint4* w_row = reinterpret_cast<const device uint4*>(is_inj ? a.inj_w_va : a.down_w_va) + uint64_t(row) * nv4_all;
    const half2 u0 = as_type<half2>(bv.x), u1 = as_type<half2>(bv.y);
    const half2 u2 = as_type<half2>(bv.z), u3 = as_type<half2>(bv.w);
    uint4 sv_arr[4], nw_arr[4], wv_arr[4];
    float sq_arr[4];
    #pragma unroll
    for (uint c = 0u; c < 4u; ++c) {
        sv_arr[c] = (reinterpret_cast<const device uint4*>(a.s_io_va) + c * nv4_h)[tid];
        nw_arr[c] = (reinterpret_cast<const device uint4*>(a.norm_w_va) + c * nv4_h)[tid];
        wv_arr[c] = w_row[c * nv4_h + tid];
    }
    #pragma unroll
    for (uint c = 0u; c < 4u; ++c) {
        const float alpha = 2.0f / (1.0f + exp(-hix2_h_bits2f(il[c]) * a.inv_hc));
        const half2 a0 = as_type<half2>(sv_arr[c].x), a1 = as_type<half2>(sv_arr[c].y);
        const half2 a2 = as_type<half2>(sv_arr[c].z), a3 = as_type<half2>(sv_arr[c].w);
        const uint4 pk = uint4(
            hix2_pack_h2_bits(fma(alpha, float(u0.x), float(a0.x)), fma(alpha, float(u0.y), float(a0.y))),
            hix2_pack_h2_bits(fma(alpha, float(u1.x), float(a1.x)), fma(alpha, float(u1.y), float(a1.y))),
            hix2_pack_h2_bits(fma(alpha, float(u2.x), float(a2.x)), fma(alpha, float(u2.y), float(a2.y))),
            hix2_pack_h2_bits(fma(alpha, float(u3.x), float(a3.x)), fma(alpha, float(u3.y), float(a3.y))));
        sv_arr[c] = pk;
        if (is_writer) (reinterpret_cast<device uint4*>(a.s_io_out_va) + c * nv4_h)[tid] = pk;
        const half2 n0 = as_type<half2>(pk.x), n1 = as_type<half2>(pk.y);
        const half2 n2 = as_type<half2>(pk.z), n3 = as_type<half2>(pk.w);
        sq_arr[c] = simd_sum(fma(float(n0.x), float(n0.x), fma(float(n0.y), float(n0.y),
                    fma(float(n1.x), float(n1.x), fma(float(n1.y), float(n1.y),
                    fma(float(n2.x), float(n2.x), fma(float(n2.y), float(n2.y),
                    fma(float(n3.x), float(n3.x), float(n3.y) * float(n3.y)))))))));
    }
    if ((tid & 31u) == 0u) {
        #pragma unroll
        for (uint c = 0u; c < 4u; ++c) s_sq[c][tid >> 5] = sq_arr[c];
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float acc = 0.0f;
    #pragma unroll
    for (uint c = 0u; c < 4u; ++c) {
        const float tot = s_sq[c][0] + s_sq[c][1] + s_sq[c][2] + s_sq[c][3] +
                          s_sq[c][4] + s_sq[c][5] + s_sq[c][6] + s_sq[c][7];
        const float inv_rms = rsqrt(tot / float(H) + a.eps);
        const half2 n0 = as_type<half2>(sv_arr[c].x), n1 = as_type<half2>(sv_arr[c].y);
        const half2 n2 = as_type<half2>(sv_arr[c].z), n3 = as_type<half2>(sv_arr[c].w);
        const half2 v0 = as_type<half2>(nw_arr[c].x), v1 = as_type<half2>(nw_arr[c].y);
        const half2 v2 = as_type<half2>(nw_arr[c].z), v3 = as_type<half2>(nw_arr[c].w);
        const uint4 sh = uint4(
            hix2_pack_h2_bits((float(n0.x) * inv_rms) * (1.0f + float(v0.x)), (float(n0.y) * inv_rms) * (1.0f + float(v0.y))),
            hix2_pack_h2_bits((float(n1.x) * inv_rms) * (1.0f + float(v1.x)), (float(n1.y) * inv_rms) * (1.0f + float(v1.y))),
            hix2_pack_h2_bits((float(n2.x) * inv_rms) * (1.0f + float(v2.x)), (float(n2.y) * inv_rms) * (1.0f + float(v2.y))),
            hix2_pack_h2_bits((float(n3.x) * inv_rms) * (1.0f + float(v3.x)), (float(n3.y) * inv_rms) * (1.0f + float(v3.y))));
        if (is_writer) (reinterpret_cast<device uint4*>(a.s_hat_out_va) + c * nv4_h)[tid] = sh;
        acc = hix2_dot_u4_f16(sh, wv_arr[c], acc);
    }
    const float ws = simd_sum(acc);
    if ((tid & 31u) == 0u) s_red[tid >> 5] = ws;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid == 0u) {
        float t = 0.0f;
        #pragma unroll
        for (uint k = 0u; k < 8u; ++k) t += s_red[k];
        if (is_inj) reinterpret_cast<device uint16_t*>(a.hc_inj_out_va)[row] = hix2_f2h_bits(t);
        else reinterpret_cast<device uint16_t*>(a.hc_u_out_va)[row] = hix2_f2h_bits(q4_silu(t * a.inv_hc));
    }
}

struct Hix2Qwen4HcUpGateMixCopyArgs {
    uint64_t hc_u_va;
    uint64_t up_w_va;
    uint64_t s_hat_va;
    uint64_t out_va;
    uint64_t s_dst_va;
    uint64_t s_src_va;
    uint64_t inj_dst_va;
    uint64_t inj_src_va;
    uint32_t hidden_size;
    uint32_t hc_count;
    uint32_t r_hc;
    float inv_hc;
};

struct Hix2Qwen4HcUpGateMixCopyQuantArgs {
    uint64_t hc_u_va;
    uint64_t up_w_va;
    uint64_t s_hat_va;
    uint64_t out_va;
    uint64_t s_dst_va;
    uint64_t s_src_va;
    uint64_t inj_dst_va;
    uint64_t inj_src_va;
    uint64_t sign_in_va;
    uint64_t out_i8_va;
    uint64_t out_sc_va;
    uint64_t out_sum_va;
    uint64_t ctr_va;
    uint32_t hidden_size;
    uint32_t hc_count;
    uint32_t r_hc;
    float inv_hc;
};

// Split-C 8-col/TG fast path for hix2_qwen4_hc_up_gate_mix_copy_s_f16 (M=1, HC=4, R=256, H=2048, grid=256, blk=128).
// Reuses `u4` across 8 contiguous columns per wave (1.45x faster vs 4-col grid=512 on M5U: 10.61 -> 7.32 us/L),
// and optionally fuses coherent atomic_uint* FP16 handoff + single-wave FWHT128/int8 quant (1.68x vs unfused).
template <uint32_t COLS_PER_TG, bool DoQuant>
static inline void hix2_qwen4_hc_up_copy_s_impl(
    uint64_t hc_u_va,
    uint64_t up_w_va,
    uint64_t s_hat_va,
    uint64_t out_va,
    uint64_t s_dst_va,
    uint64_t s_src_va,
    uint64_t inj_dst_va,
    uint64_t inj_src_va,
    uint64_t sign_in_va,
    uint64_t out_i8_va,
    uint64_t out_sc_va,
    uint64_t out_sum_va,
    uint64_t ctr_va,
    uint32_t H,
    uint32_t HC,
    float inv_hc,
    uint3 bg,
    uint tid,
    threadgroup float* tg) {
    const uint nv4_s = (HC * H) >> 3; // 1024
    const uint gtid = bg.x * 128u + tid;
    if (gtid < nv4_s) {
        reinterpret_cast<device uint4*>(s_dst_va)[gtid] =
            reinterpret_cast<const device uint4*>(s_src_va)[gtid];
    } else if (gtid == nv4_s && inj_dst_va != 0ull && inj_src_va != 0ull) {
        *reinterpret_cast<device uint2*>(inj_dst_va) =
            *reinterpret_cast<const device uint2*>(inj_src_va);
    }
    const uint c = tid >> 5;
    const uint lane = tid & 31u;
    const uint col_base = bg.x * COLS_PER_TG;
    if (col_base >= H) return;
    const uint4 u4 = reinterpret_cast<const device uint4*>(hc_u_va)[lane];
    const device uint4* w4_base = reinterpret_cast<const device uint4*>(up_w_va) + uint64_t(c * H + col_base) * 32u + lane;
    const device uint16_t* s_base = reinterpret_cast<const device uint16_t*>(s_hat_va) + uint64_t(c) * H + col_base;
    #pragma unroll
    for (uint j = 0u; j < COLS_PER_TG; j += 4u) {
        const uint4 w0 = w4_base[(j + 0u) * 32u];
        const uint4 w1 = w4_base[(j + 1u) * 32u];
        const uint4 w2 = w4_base[(j + 2u) * 32u];
        const uint4 w3 = w4_base[(j + 3u) * 32u];
        const uint2 sv = *reinterpret_cast<const device uint2*>(s_base + j);
        const half2 s0 = as_type<half2>(sv.x), s1 = as_type<half2>(sv.y);
        const float d0 = simd_sum(hix2_dot_u4_f16(u4, w0, 0.0f));
        const float d1 = simd_sum(hix2_dot_u4_f16(u4, w1, 0.0f));
        const float d2 = simd_sum(hix2_dot_u4_f16(u4, w2, 0.0f));
        const float d3 = simd_sum(hix2_dot_u4_f16(u4, w3, 0.0f));
        if (lane == 0u) {
            const uint base = c * COLS_PER_TG + j;
            tg[base + 0u] = float(s0.x) / (1.0f + exp(-d0));
            tg[base + 1u] = float(s0.y) / (1.0f + exp(-d1));
            tg[base + 2u] = float(s1.x) / (1.0f + exp(-d2));
            tg[base + 3u] = float(s1.y) / (1.0f + exp(-d3));
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if constexpr (!DoQuant) {
        if (tid < COLS_PER_TG) {
            const float sum = ((tg[0u * COLS_PER_TG + tid] + tg[1u * COLS_PER_TG + tid]) +
                               (tg[2u * COLS_PER_TG + tid] + tg[3u * COLS_PER_TG + tid]));
            reinterpret_cast<device uint16_t*>(out_va)[col_base + tid] = hix2_f2h_bits(sum * inv_hc);
        }
    } else {
        if (tid < (COLS_PER_TG >> 1)) {
            const uint k0 = tid * 2u;
            const float s0 = ((tg[0u * COLS_PER_TG + k0] + tg[1u * COLS_PER_TG + k0]) +
                              (tg[2u * COLS_PER_TG + k0] + tg[3u * COLS_PER_TG + k0])) * inv_hc;
            const float s1 = ((tg[0u * COLS_PER_TG + k0 + 1u] + tg[1u * COLS_PER_TG + k0 + 1u]) +
                              (tg[2u * COLS_PER_TG + k0 + 1u] + tg[3u * COLS_PER_TG + k0 + 1u])) * inv_hc;
            // Coherent atomic_uint* handoff required for 16B/TG half stores sharing 64B cachelines on AGXMetalG17X.
            atomic_store_explicit(
                reinterpret_cast<device atomic_uint*>(out_va) + ((col_base + k0) >> 1),
                as_type<uint32_t>(half2(half(s0), half(s1))),
                memory_order_relaxed);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (c == 0u) {
            uint32_t is_last = 0u;
            const uint32_t kb = col_base >> 7;
            constexpr uint32_t MOD = 128u / COLS_PER_TG;
            if (lane == 0u) {
                atomic_thread_fence(mem_flags::mem_device, memory_order_seq_cst, thread_scope_device);
                const uint32_t old = atomic_fetch_add_explicit(
                    reinterpret_cast<device atomic_uint*>(ctr_va) + kb, 1u, memory_order_relaxed);
                is_last = (((old + 1u) & (MOD - 1u)) == 0u) ? 1u : 0u;
                if (is_last) {
                    atomic_store_explicit(reinterpret_cast<device atomic_uint*>(ctr_va) + kb, 0u, memory_order_relaxed);
                }
            }
            if (simd_broadcast_first(is_last) != 0u) {
                atomic_thread_fence(mem_flags::mem_device, memory_order_seq_cst, thread_scope_device);
                device atomic_uint* o_u32 = reinterpret_cast<device atomic_uint*>(out_va) + ((kb * 128u + lane * 4u) >> 1);
                const half2 h0 = as_type<half2>(atomic_load_explicit(o_u32 + 0u, memory_order_relaxed));
                const half2 h1 = as_type<half2>(atomic_load_explicit(o_u32 + 1u, memory_order_relaxed));
                float v[4] = {float(h0.x), float(h0.y), float(h1.x), float(h1.y)};
                hix2_metal::kir_metal_fitq2_fwht128_quant_wave(
                    v,
                    (sign_in_va != 0ull) ? reinterpret_cast<device const uint32_t*>(sign_in_va) : nullptr,
                    reinterpret_cast<device uint32_t*>(out_i8_va),
                    reinterpret_cast<device float*>(out_sc_va),
                    reinterpret_cast<device int32_t*>(out_sum_va),
                    kb,
                    lane);
            }
        }
    }
}

kernel void hix2_qwen4_hc_up_gate_mix_copy_s_f16(
    constant Hix2Qwen4HcUpGateMixCopyArgs& args [[buffer(0)]],
    uint3 bg [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]]) {
    threadgroup float tg[4u * 8u];
    hix2_qwen4_hc_up_copy_s_impl<8u, false>(
        args.hc_u_va, args.up_w_va, args.s_hat_va, args.out_va,
        args.s_dst_va, args.s_src_va, args.inj_dst_va, args.inj_src_va,
        0ull, 0ull, 0ull, 0ull, 0ull,
        args.hidden_size, args.hc_count, args.inv_hc, bg, tid, tg);
}

kernel void hix2_qwen4_hc_up_gate_mix_copy_s_quant_a8_blk128_f16(
    constant Hix2Qwen4HcUpGateMixCopyQuantArgs& args [[buffer(0)]],
    uint3 bg [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]]) {
    threadgroup float tg[4u * 8u];
    hix2_qwen4_hc_up_copy_s_impl<8u, true>(
        args.hc_u_va, args.up_w_va, args.s_hat_va, args.out_va,
        args.s_dst_va, args.s_src_va, args.inj_dst_va, args.inj_src_va,
        args.sign_in_va, args.out_i8_va, args.out_sc_va, args.out_sum_va, args.ctr_va,
        args.hidden_size, args.hc_count, args.inv_hc, bg, tid, tg);
}

struct Hix2Qwen4HcCombineNormDownI8Args {
    uint64_t s_io_va;
    uint64_t s_io_out_va;
    uint64_t sublayer_out_va;
    uint64_t inj_logits_va;
    uint64_t norm_w_va;
    uint64_t s_hat_out_va;
    uint64_t down_i8_va;
    uint64_t down_sc_va;
    uint64_t inj_w_va;
    uint64_t hc_u_out_va;
    uint64_t hc_inj_out_va;
    uint32_t hidden_size;
    uint32_t r_hc;
    uint32_t hc_count;
    float inv_hc;
    float eps;
    uint32_t pad;
};

// INT8 hyper-connection decode helpers (uses already-resident symmetric per-row .q + s_row scales).
static inline float hix2_dot_u4_h4_i8(uint4 a_f16, half4 w0, half4 w1, float acc) {
    const half2 a0 = as_type<half2>(a_f16.x), a1 = as_type<half2>(a_f16.y);
    const half2 a2 = as_type<half2>(a_f16.z), a3 = as_type<half2>(a_f16.w);
    const half4 p = fma(half4(a0, a1), w0, half4(a2, a3) * w1);
    return acc + (float(p.x) + float(p.y)) + (float(p.z) + float(p.w));
}

static inline float hix2_dot_u4_h4_i8_2(
    uint4 a0_f16, uint4 a1_f16,
    half4 w0, half4 w1, half4 w2, half4 w3,
    float acc) {
    const half2 x0 = as_type<half2>(a0_f16.x), x1 = as_type<half2>(a0_f16.y);
    const half2 x2 = as_type<half2>(a0_f16.z), x3 = as_type<half2>(a0_f16.w);
    const half2 x4 = as_type<half2>(a1_f16.x), x5 = as_type<half2>(a1_f16.y);
    const half2 x6 = as_type<half2>(a1_f16.z), x7 = as_type<half2>(a1_f16.w);
    const half4 p = fma(half4(x0, x1), w0, fma(half4(x2, x3), w1, fma(half4(x4, x5), w2, half4(x6, x7) * w3)));
    return acc + ((float(p.x) + float(p.y)) + (float(p.z) + float(p.w)));
}

// INT8 fused HC residual combine + RMSNorm + down_silu + FP16 inj GEMV (M=1, HC=4, H=2048).
// Reads uint2 (8B) down_i8 (2x smaller than FP16 -> 1.26x cold-DRAM on M5U, md=2.59e-4).
kernel void hix2_qwen4_hc_combine_norm_down_silu_inj_i8_f16(
    constant Hix2Qwen4HcCombineNormDownI8Args& a [[buffer(0)]],
    uint3 bg [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]]) {
    const uint H = a.hidden_size;
    const uint R = a.r_hc;
    const uint HC = a.hc_count;
    const uint nv4_h = H >> 3;
    const uint nv4_all = nv4_h * HC;
    const bool has_inj = (a.inj_w_va != 0ull && a.hc_inj_out_va != 0ull);
    const bool is_inj = (bg.x >= R);
    if (is_inj && !has_inj) return;
    const uint row = is_inj ? (bg.x - R) : bg.x;
    if (row >= (is_inj ? HC : R)) return;

    threadgroup float s_sq[4][8];
    threadgroup float s_out[8];
    const bool is_writer = (bg.x == 0u);
    const uint4 bv = reinterpret_cast<const device uint4*>(a.sublayer_out_va)[tid];
    const half2 u0 = as_type<half2>(bv.x), u1 = as_type<half2>(bv.y);
    const half2 u2 = as_type<half2>(bv.z), u3 = as_type<half2>(bv.w);
    const device uint16_t* il = reinterpret_cast<const device uint16_t*>(a.inj_logits_va);
    const device uint4* iw_row = reinterpret_cast<const device uint4*>(a.inj_w_va) + uint64_t(row) * nv4_all;
    const device uint2* dw_row = reinterpret_cast<const device uint2*>(a.down_i8_va) + uint64_t(row) * nv4_all;
    const float sc = is_inj ? 1.0f : reinterpret_cast<const device float*>(a.down_sc_va)[row];

    uint4 sv_arr[4], nw_arr[4], iw_arr[4];
    uint2 dw_arr[4];
    float sq_arr[4];
    #pragma unroll
    for (uint c = 0u; c < 4u; ++c) {
        sv_arr[c] = (reinterpret_cast<const device uint4*>(a.s_io_va) + c * nv4_h)[tid];
        nw_arr[c] = (reinterpret_cast<const device uint4*>(a.norm_w_va) + c * nv4_h)[tid];
        if (is_inj) iw_arr[c] = iw_row[c * nv4_h + tid];
        else dw_arr[c] = dw_row[c * nv4_h + tid];
    }
    #pragma unroll
    for (uint c = 0u; c < 4u; ++c) {
        const float alpha = 2.0f / (1.0f + exp(-hix2_h_bits2f(il[c]) * a.inv_hc));
        const half2 a0 = as_type<half2>(sv_arr[c].x), a1 = as_type<half2>(sv_arr[c].y);
        const half2 a2 = as_type<half2>(sv_arr[c].z), a3 = as_type<half2>(sv_arr[c].w);
        const uint4 pk = uint4(
            hix2_pack_h2_bits(fma(alpha, float(u0.x), float(a0.x)), fma(alpha, float(u0.y), float(a0.y))),
            hix2_pack_h2_bits(fma(alpha, float(u1.x), float(a1.x)), fma(alpha, float(u1.y), float(a1.y))),
            hix2_pack_h2_bits(fma(alpha, float(u2.x), float(a2.x)), fma(alpha, float(u2.y), float(a2.y))),
            hix2_pack_h2_bits(fma(alpha, float(u3.x), float(a3.x)), fma(alpha, float(u3.y), float(a3.y))));
        sv_arr[c] = pk;
        if (is_writer) (reinterpret_cast<device uint4*>(a.s_io_out_va) + c * nv4_h)[tid] = pk;
        const half2 n0 = as_type<half2>(pk.x), n1 = as_type<half2>(pk.y);
        const half2 n2 = as_type<half2>(pk.z), n3 = as_type<half2>(pk.w);
        sq_arr[c] = simd_sum(fma(float(n0.x), float(n0.x), fma(float(n0.y), float(n0.y),
                    fma(float(n1.x), float(n1.x), fma(float(n1.y), float(n1.y),
                    fma(float(n2.x), float(n2.x), fma(float(n2.y), float(n2.y),
                    fma(float(n3.x), float(n3.x), float(n3.y) * float(n3.y)))))))));
    }
    if ((tid & 31u) == 0u) {
        #pragma unroll
        for (uint c = 0u; c < 4u; ++c) s_sq[c][tid >> 5] = sq_arr[c];
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float acc = 0.0f;
    #pragma unroll
    for (uint c = 0u; c < 4u; ++c) {
        const float tot = s_sq[c][0] + s_sq[c][1] + s_sq[c][2] + s_sq[c][3] +
                          s_sq[c][4] + s_sq[c][5] + s_sq[c][6] + s_sq[c][7];
        const float inv_rms = rsqrt(tot / float(H) + a.eps);
        const half2 n0 = as_type<half2>(sv_arr[c].x), n1 = as_type<half2>(sv_arr[c].y);
        const half2 n2 = as_type<half2>(sv_arr[c].z), n3 = as_type<half2>(sv_arr[c].w);
        const half2 v0 = as_type<half2>(nw_arr[c].x), v1 = as_type<half2>(nw_arr[c].y);
        const half2 v2 = as_type<half2>(nw_arr[c].z), v3 = as_type<half2>(nw_arr[c].w);
        const uint4 sh = uint4(
            hix2_pack_h2_bits((float(n0.x) * inv_rms) * (1.0f + float(v0.x)), (float(n0.y) * inv_rms) * (1.0f + float(v0.y))),
            hix2_pack_h2_bits((float(n1.x) * inv_rms) * (1.0f + float(v1.x)), (float(n1.y) * inv_rms) * (1.0f + float(v1.y))),
            hix2_pack_h2_bits((float(n2.x) * inv_rms) * (1.0f + float(v2.x)), (float(n2.y) * inv_rms) * (1.0f + float(v2.y))),
            hix2_pack_h2_bits((float(n3.x) * inv_rms) * (1.0f + float(v3.x)), (float(n3.y) * inv_rms) * (1.0f + float(v3.y))));
        if (is_writer) (reinterpret_cast<device uint4*>(a.s_hat_out_va) + c * nv4_h)[tid] = sh;
        if (is_inj) acc = hix2_dot_u4_f16(sh, iw_arr[c], acc);
        else acc = hix2_dot_u4_h4_i8(sh, half4(as_type<char4>(dw_arr[c].x)), half4(as_type<char4>(dw_arr[c].y)), acc);
    }
    const float ws = simd_sum(acc);
    if ((tid & 31u) == 0u) s_out[tid >> 5] = ws;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid == 0u) {
        float t = 0.0f;
        #pragma unroll
        for (uint k = 0u; k < 8u; ++k) t += s_out[k];
        if (is_inj) reinterpret_cast<device uint16_t*>(a.hc_inj_out_va)[row] = hix2_f2h_bits(t);
        else reinterpret_cast<device uint16_t*>(a.hc_u_out_va)[row] = hix2_f2h_bits(q4_silu(t * sc * a.inv_hc));
    }
}

struct Hix2Qwen4MoeCombineHcCnDownI8Args {
    uint64_t s_io_va;
    uint64_t s_io_out_va;
    uint64_t x_va;
    uint64_t routed_outs_va;
    uint64_t shared_out_va;
    uint64_t shared_gate_w_va;
    uint64_t router_wts_va;
    uint64_t sublayer_out_va;
    uint64_t inj_logits_va;
    uint64_t norm_w_va;
    uint64_t s_hat_out_va;
    uint64_t down_i8_va;
    uint64_t down_sc_va;
    uint64_t inj_w_va;
    uint64_t hc_u_out_va;
    uint64_t hc_inj_out_va;
    uint32_t hidden_size;
    uint32_t top_k;
    uint32_t r_hc;
    uint32_t hc_count;
    float inv_hc;
    float eps;
    uint32_t pad0;
    uint32_t pad1;
};

// INT8 fused MoE combine + HC residual combine + RMSNorm + down_silu + FP16 inj GEMV (M=1).
kernel void hix2_qwen4_moe_combine_hc_cn_down_silu_inj_i8_f16(
    constant Hix2Qwen4MoeCombineHcCnDownI8Args& a [[buffer(0)]],
    uint3 bg [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]]) {
    const uint H = a.hidden_size;
    const uint K = a.top_k;
    const uint R = a.r_hc;
    const uint HC = a.hc_count;
    const uint nv4_h = H >> 3;
    const uint nv4_all = nv4_h * HC;
    const bool has_inj = (a.inj_w_va != 0ull && a.hc_inj_out_va != 0ull);
    const bool is_inj = (bg.x >= R);
    if (is_inj && !has_inj) return;
    const uint row = is_inj ? (bg.x - R) : bg.x;
    if (row >= (is_inj ? HC : R)) return;

    threadgroup float s_red[8];
    threadgroup float s_sq[4][8];
    const bool is_writer = (bg.x == 0u);

    const device uint4* x4 = reinterpret_cast<const device uint4*>(a.x_va);
    const device uint4* sgw4 = reinterpret_cast<const device uint4*>(a.shared_gate_w_va);
    const float dot_sg = hix2_dot_u4_f16(x4[tid], sgw4[tid], 0.0f);
    const float sg = 1.0f / (1.0f + exp(-hix2_metal::kir_metal_block_sum_f32<256>(dot_sg, tid, s_red)));
    const uint4 sv_sh = reinterpret_cast<const device uint4*>(a.shared_out_va)[tid];
    float acc0, acc1, acc2, acc3, acc4, acc5, acc6, acc7;
    hix2_unpack_h2_word(sv_sh.x, acc0, acc1);
    hix2_unpack_h2_word(sv_sh.y, acc2, acc3);
    hix2_unpack_h2_word(sv_sh.z, acc4, acc5);
    hix2_unpack_h2_word(sv_sh.w, acc6, acc7);
    acc0 *= sg; acc1 *= sg; acc2 *= sg; acc3 *= sg;
    acc4 *= sg; acc5 *= sg; acc6 *= sg; acc7 *= sg;
    const bool has_rw = (a.router_wts_va != 0ull);
    const device float* rw = has_rw ? reinterpret_cast<const device float*>(a.router_wts_va) : nullptr;
    const device uint4* rt4 = reinterpret_cast<const device uint4*>(a.routed_outs_va);
    for (uint k = 0u; k < K; ++k) {
        const float w = has_rw ? rw[k] : 1.0f;
        const uint4 rv = rt4[uint64_t(k) * nv4_h + tid];
        float r0, r1, r2, r3, r4, r5, r6, r7;
        hix2_unpack_h2_word(rv.x, r0, r1);
        hix2_unpack_h2_word(rv.y, r2, r3);
        hix2_unpack_h2_word(rv.z, r4, r5);
        hix2_unpack_h2_word(rv.w, r6, r7);
        acc0 = fma(w, r0, acc0); acc1 = fma(w, r1, acc1);
        acc2 = fma(w, r2, acc2); acc3 = fma(w, r3, acc3);
        acc4 = fma(w, r4, acc4); acc5 = fma(w, r5, acc5);
        acc6 = fma(w, r6, acc6); acc7 = fma(w, r7, acc7);
    }
    const uint4 bv = uint4(
        hix2_pack_h2_bits(acc0, acc1),
        hix2_pack_h2_bits(acc2, acc3),
        hix2_pack_h2_bits(acc4, acc5),
        hix2_pack_h2_bits(acc6, acc7));
    if (is_writer && a.sublayer_out_va != 0ull) {
        reinterpret_cast<device uint4*>(a.sublayer_out_va)[tid] = bv;
    }

    const device uint16_t* il = reinterpret_cast<const device uint16_t*>(a.inj_logits_va);
    const device uint4* iw_row = reinterpret_cast<const device uint4*>(a.inj_w_va) + uint64_t(row) * nv4_all;
    const device uint2* dw_row = reinterpret_cast<const device uint2*>(a.down_i8_va) + uint64_t(row) * nv4_all;
    const float sc = is_inj ? 1.0f : reinterpret_cast<const device float*>(a.down_sc_va)[row];
    const half2 u0 = as_type<half2>(bv.x), u1 = as_type<half2>(bv.y);
    const half2 u2 = as_type<half2>(bv.z), u3 = as_type<half2>(bv.w);
    uint4 sv_arr[4], nw_arr[4], iw_arr[4];
    uint2 dw_arr[4];
    float sq_arr[4];
    #pragma unroll
    for (uint c = 0u; c < 4u; ++c) {
        sv_arr[c] = (reinterpret_cast<const device uint4*>(a.s_io_va) + c * nv4_h)[tid];
        nw_arr[c] = (reinterpret_cast<const device uint4*>(a.norm_w_va) + c * nv4_h)[tid];
        if (is_inj) iw_arr[c] = iw_row[c * nv4_h + tid];
        else dw_arr[c] = dw_row[c * nv4_h + tid];
    }
    #pragma unroll
    for (uint c = 0u; c < 4u; ++c) {
        const float alpha = 2.0f / (1.0f + exp(-hix2_h_bits2f(il[c]) * a.inv_hc));
        const half2 a0 = as_type<half2>(sv_arr[c].x), a1 = as_type<half2>(sv_arr[c].y);
        const half2 a2 = as_type<half2>(sv_arr[c].z), a3 = as_type<half2>(sv_arr[c].w);
        const uint4 pk = uint4(
            hix2_pack_h2_bits(fma(alpha, float(u0.x), float(a0.x)), fma(alpha, float(u0.y), float(a0.y))),
            hix2_pack_h2_bits(fma(alpha, float(u1.x), float(a1.x)), fma(alpha, float(u1.y), float(a1.y))),
            hix2_pack_h2_bits(fma(alpha, float(u2.x), float(a2.x)), fma(alpha, float(u2.y), float(a2.y))),
            hix2_pack_h2_bits(fma(alpha, float(u3.x), float(a3.x)), fma(alpha, float(u3.y), float(a3.y))));
        sv_arr[c] = pk;
        if (is_writer) (reinterpret_cast<device uint4*>(a.s_io_out_va) + c * nv4_h)[tid] = pk;
        const half2 n0 = as_type<half2>(pk.x), n1 = as_type<half2>(pk.y);
        const half2 n2 = as_type<half2>(pk.z), n3 = as_type<half2>(pk.w);
        sq_arr[c] = simd_sum(fma(float(n0.x), float(n0.x), fma(float(n0.y), float(n0.y),
                    fma(float(n1.x), float(n1.x), fma(float(n1.y), float(n1.y),
                    fma(float(n2.x), float(n2.x), fma(float(n2.y), float(n2.y),
                    fma(float(n3.x), float(n3.x), float(n3.y) * float(n3.y)))))))));
    }
    if ((tid & 31u) == 0u) {
        #pragma unroll
        for (uint c = 0u; c < 4u; ++c) s_sq[c][tid >> 5] = sq_arr[c];
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float acc = 0.0f;
    #pragma unroll
    for (uint c = 0u; c < 4u; ++c) {
        const float tot = s_sq[c][0] + s_sq[c][1] + s_sq[c][2] + s_sq[c][3] +
                          s_sq[c][4] + s_sq[c][5] + s_sq[c][6] + s_sq[c][7];
        const float inv_rms = rsqrt(tot / float(H) + a.eps);
        const half2 n0 = as_type<half2>(sv_arr[c].x), n1 = as_type<half2>(sv_arr[c].y);
        const half2 n2 = as_type<half2>(sv_arr[c].z), n3 = as_type<half2>(sv_arr[c].w);
        const half2 v0 = as_type<half2>(nw_arr[c].x), v1 = as_type<half2>(nw_arr[c].y);
        const half2 v2 = as_type<half2>(nw_arr[c].z), v3 = as_type<half2>(nw_arr[c].w);
        const uint4 sh = uint4(
            hix2_pack_h2_bits((float(n0.x) * inv_rms) * (1.0f + float(v0.x)), (float(n0.y) * inv_rms) * (1.0f + float(v0.y))),
            hix2_pack_h2_bits((float(n1.x) * inv_rms) * (1.0f + float(v1.x)), (float(n1.y) * inv_rms) * (1.0f + float(v1.y))),
            hix2_pack_h2_bits((float(n2.x) * inv_rms) * (1.0f + float(v2.x)), (float(n2.y) * inv_rms) * (1.0f + float(v2.y))),
            hix2_pack_h2_bits((float(n3.x) * inv_rms) * (1.0f + float(v3.x)), (float(n3.y) * inv_rms) * (1.0f + float(v3.y))));
        if (is_writer) (reinterpret_cast<device uint4*>(a.s_hat_out_va) + c * nv4_h)[tid] = sh;
        if (is_inj) acc = hix2_dot_u4_f16(sh, iw_arr[c], acc);
        else acc = hix2_dot_u4_h4_i8(sh, half4(as_type<char4>(dw_arr[c].x)), half4(as_type<char4>(dw_arr[c].y)), acc);
    }
    const float ws = simd_sum(acc);
    if ((tid & 31u) == 0u) s_red[tid >> 5] = ws;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid == 0u) {
        float t = 0.0f;
        #pragma unroll
        for (uint k = 0u; k < 8u; ++k) t += s_red[k];
        if (is_inj) reinterpret_cast<device uint16_t*>(a.hc_inj_out_va)[row] = hix2_f2h_bits(t);
        else reinterpret_cast<device uint16_t*>(a.hc_u_out_va)[row] = hix2_f2h_bits(q4_silu(t * sc * a.inv_hc));
    }
}

struct Hix2Qwen4HcUpCopyQuantI8Args {
    uint64_t hc_u_va;
    uint64_t up_i8_va;
    uint64_t up_sc_va;
    uint64_t s_hat_va;
    uint64_t out_va;
    uint64_t s_dst_va;
    uint64_t s_src_va;
    uint64_t inj_dst_va;
    uint64_t inj_src_va;
    uint64_t sign_in_va;
    uint64_t out_i8_va;
    uint64_t out_sc_va;
    uint64_t out_sum_va;
    uint64_t ctr_va;
    uint32_t hidden_size;
    uint32_t hc_count;
    uint32_t r_hc;
    float inv_hc;
};

// Re-fused 1-op M=1 INT8 hc_up + s/inj copy + FWHT128 quant (eliminates 78 dispatches + 78 barriers
// vs the 2-op Wave 41 path while keeping 2x smaller uint2 INT8 weights).
// Grid: (H/8, 1, 1), Threadgroup: (128, 1, 1).
kernel void hix2_qwen4_hc_up_gate_mix_copy_s_i8_quant_a8_blk128_f16(
    constant Hix2Qwen4HcUpCopyQuantI8Args& args [[buffer(0)]],
    uint3 bg [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]]) {
    constexpr uint32_t COLS_PER_TG = 8u;
    threadgroup float tg[4u * COLS_PER_TG];
    const uint H = args.hidden_size;
    const uint HC = args.hc_count;
    const uint nv4_s = (HC * H) >> 3;
    const uint gtid = bg.x * 128u + tid;
    if (gtid < nv4_s) {
        reinterpret_cast<device uint4*>(args.s_dst_va)[gtid] =
            reinterpret_cast<const device uint4*>(args.s_src_va)[gtid];
    } else if (gtid == nv4_s && args.inj_dst_va != 0ull && args.inj_src_va != 0ull) {
        *reinterpret_cast<device uint2*>(args.inj_dst_va) =
            *reinterpret_cast<const device uint2*>(args.inj_src_va);
    }
    const uint c = tid >> 5;
    const uint lane = tid & 31u;
    const uint col_base = bg.x * COLS_PER_TG;
    if (col_base >= H) return;
    const uint4 u4 = reinterpret_cast<const device uint4*>(args.hc_u_va)[lane];
    const device uint2* w2_base = reinterpret_cast<const device uint2*>(args.up_i8_va) + uint64_t(c * H + col_base) * 32u + lane;
    const device float* sc_base = reinterpret_cast<const device float*>(args.up_sc_va) + uint64_t(c * H + col_base);
    const device uint16_t* s_base = reinterpret_cast<const device uint16_t*>(args.s_hat_va) + uint64_t(c) * H + col_base;
    #pragma unroll
    for (uint j = 0u; j < COLS_PER_TG; j += 4u) {
        const uint2 w0 = w2_base[(j + 0u) * 32u];
        const uint2 w1 = w2_base[(j + 1u) * 32u];
        const uint2 w2 = w2_base[(j + 2u) * 32u];
        const uint2 w3 = w2_base[(j + 3u) * 32u];
        const uint2 sv = *reinterpret_cast<const device uint2*>(s_base + j);
        const half2 s0 = as_type<half2>(sv.x), s1 = as_type<half2>(sv.y);
        const float d0 = simd_sum(hix2_dot_u4_h4_i8(u4, half4(as_type<char4>(w0.x)), half4(as_type<char4>(w0.y)), 0.0f)) * sc_base[j + 0u];
        const float d1 = simd_sum(hix2_dot_u4_h4_i8(u4, half4(as_type<char4>(w1.x)), half4(as_type<char4>(w1.y)), 0.0f)) * sc_base[j + 1u];
        const float d2 = simd_sum(hix2_dot_u4_h4_i8(u4, half4(as_type<char4>(w2.x)), half4(as_type<char4>(w2.y)), 0.0f)) * sc_base[j + 2u];
        const float d3 = simd_sum(hix2_dot_u4_h4_i8(u4, half4(as_type<char4>(w3.x)), half4(as_type<char4>(w3.y)), 0.0f)) * sc_base[j + 3u];
        if (lane == 0u) {
            const uint base = c * COLS_PER_TG + j;
            tg[base + 0u] = float(s0.x) / (1.0f + exp(-d0));
            tg[base + 1u] = float(s0.y) / (1.0f + exp(-d1));
            tg[base + 2u] = float(s1.x) / (1.0f + exp(-d2));
            tg[base + 3u] = float(s1.y) / (1.0f + exp(-d3));
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid < (COLS_PER_TG >> 1)) {
        const uint k0 = tid * 2u;
        const float s0 = ((tg[0u * COLS_PER_TG + k0] + tg[1u * COLS_PER_TG + k0]) +
                          (tg[2u * COLS_PER_TG + k0] + tg[3u * COLS_PER_TG + k0])) * args.inv_hc;
        const float s1 = ((tg[0u * COLS_PER_TG + k0 + 1u] + tg[1u * COLS_PER_TG + k0 + 1u]) +
                          (tg[2u * COLS_PER_TG + k0 + 1u] + tg[3u * COLS_PER_TG + k0 + 1u])) * args.inv_hc;
        atomic_store_explicit(
            reinterpret_cast<device atomic_uint*>(args.out_va) + ((col_base + k0) >> 1),
            as_type<uint32_t>(half2(half(s0), half(s1))),
            memory_order_relaxed);
        atomic_thread_fence(mem_flags::mem_device, memory_order_seq_cst, thread_scope_device);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (c == 0u) {
        uint32_t is_last = 0u;
        const uint32_t kb = col_base >> 7;
        constexpr uint32_t MOD = 128u / COLS_PER_TG;
        if (lane == 0u) {
            atomic_thread_fence(mem_flags::mem_device, memory_order_seq_cst, thread_scope_device);
            const uint32_t old = atomic_fetch_add_explicit(
                reinterpret_cast<device atomic_uint*>(args.ctr_va) + kb, 1u, memory_order_relaxed);
            is_last = (((old + 1u) & (MOD - 1u)) == 0u) ? 1u : 0u;
            if (is_last) {
                atomic_store_explicit(reinterpret_cast<device atomic_uint*>(args.ctr_va) + kb, 0u, memory_order_relaxed);
            }
        }
        if (simd_broadcast_first(is_last) != 0u) {
            atomic_thread_fence(mem_flags::mem_device, memory_order_seq_cst, thread_scope_device);
            device atomic_uint* o_u32 = reinterpret_cast<device atomic_uint*>(args.out_va) + ((kb * 128u + lane * 4u) >> 1);
            const half2 h0 = as_type<half2>(atomic_load_explicit(o_u32 + 0u, memory_order_relaxed));
            const half2 h1 = as_type<half2>(atomic_load_explicit(o_u32 + 1u, memory_order_relaxed));
            float v[4] = {float(h0.x), float(h0.y), float(h1.x), float(h1.y)};
            hix2_metal::kir_metal_fitq2_fwht128_quant_wave(
                v,
                (args.sign_in_va != 0ull) ? reinterpret_cast<device const uint32_t*>(args.sign_in_va) : nullptr,
                reinterpret_cast<device uint32_t*>(args.out_i8_va),
                reinterpret_cast<device float*>(args.out_sc_va),
                reinterpret_cast<device int32_t*>(args.out_sum_va),
                kb,
                lane);
        }
    }
}

struct Hix2Qwen4HcUpGateMixQuantMArgs {
    uint64_t hc_u_va;
    uint64_t up_w_va;
    uint64_t s_hat_va;
    uint64_t out_va;
    uint64_t sign_in_va;
    uint64_t out_i8_va;
    uint64_t out_sc_va;
    uint64_t out_sum_va;
    uint64_t ctr_va;
    uint32_t m_tokens;
    uint32_t hidden_size;
    uint32_t hc_count;
    float inv_hc;
};

// Multi-M fused HC up_gate_mix + FWHT128 int8 quant (M=2..8, HC=4, R=256, H multiple of 128).
// Grid: (H/32, M, 1), Threadgroup: (128, 1, 1) — 4 TGs per (token, 128-col block), MOD=4 coherent
// atomic_uint* handoff. Replaces hc_up_gate_mix_f16 + fitq2_quant_a8_blk128 (1.26x-1.65x on M5U).
kernel void hix2_qwen4_hc_up_gate_mix_quant_a8_blk128_m_f16(
    constant Hix2Qwen4HcUpGateMixQuantMArgs& args [[buffer(0)]],
    uint3 bg [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]]) {
    const uint t = bg.y;
    const uint H = args.hidden_size;
    if (t >= args.m_tokens || bg.x * 32u >= H) return;
    const uint wave = tid >> 5;
    const uint lane = tid & 31u;
    const uint col_base = bg.x * 32u + wave * 8u;
    const uint4 u4 = reinterpret_cast<const device uint4*>(args.hc_u_va + uint64_t(t) * 512ull)[lane];
    const device uint4* w4_base = reinterpret_cast<const device uint4*>(args.up_w_va);
    const device uint16_t* sh_row = reinterpret_cast<const device uint16_t*>(args.s_hat_va) + uint64_t(t) * 4u * H;
    float out_f[8] = { 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f };
    for (uint c = 0u; c < 4u; ++c) {
        const uint4 sv = *reinterpret_cast<const device uint4*>(sh_row + uint64_t(c) * H + col_base);
        const half2 sh0 = as_type<half2>(sv.x), sh1 = as_type<half2>(sv.y);
        const half2 sh2 = as_type<half2>(sv.z), sh3 = as_type<half2>(sv.w);
        const float sh_f[8] = {
            float(sh0.x), float(sh0.y), float(sh1.x), float(sh1.y),
            float(sh2.x), float(sh2.y), float(sh3.x), float(sh3.y)
        };
        const uint64_t wb = uint64_t(c * H + col_base) * 32u + lane;
        #pragma unroll
        for (uint q = 0u; q < 8u; ++q) {
            const float logit = simd_sum(hix2_dot_u4_f16(u4, w4_base[wb + uint64_t(q) * 32u], 0.0f));
            out_f[q] = fma(1.0f / (1.0f + exp(-logit)), sh_f[q], out_f[q]);
        }
    }
    const uint k_blk = H >> 7;
    if (lane == 0u) {
        device atomic_uint* o_u32 = reinterpret_cast<device atomic_uint*>(args.out_va) + ((uint64_t(t) * H + col_base) >> 1);
        atomic_store_explicit(o_u32 + 0u, as_type<uint32_t>(half2(half(out_f[0] * args.inv_hc), half(out_f[1] * args.inv_hc))), memory_order_relaxed);
        atomic_store_explicit(o_u32 + 1u, as_type<uint32_t>(half2(half(out_f[2] * args.inv_hc), half(out_f[3] * args.inv_hc))), memory_order_relaxed);
        atomic_store_explicit(o_u32 + 2u, as_type<uint32_t>(half2(half(out_f[4] * args.inv_hc), half(out_f[5] * args.inv_hc))), memory_order_relaxed);
        atomic_store_explicit(o_u32 + 3u, as_type<uint32_t>(half2(half(out_f[6] * args.inv_hc), half(out_f[7] * args.inv_hc))), memory_order_relaxed);
    }
    threadgroup_barrier(mem_flags::mem_device | mem_flags::mem_threadgroup);
    if (wave == 0u) {
        const uint32_t kb = bg.x >> 2;
        const uint32_t ctr_idx = t * k_blk + kb;
        uint32_t is_last = 0u;
        if (lane == 0u) {
            atomic_thread_fence(mem_flags::mem_device, memory_order_seq_cst, thread_scope_device);
            const uint32_t old = atomic_fetch_add_explicit(
                reinterpret_cast<device atomic_uint*>(args.ctr_va) + ctr_idx, 1u, memory_order_relaxed);
            is_last = (((old + 1u) & 3u) == 0u) ? 1u : 0u;
            if (is_last) {
                atomic_store_explicit(reinterpret_cast<device atomic_uint*>(args.ctr_va) + ctr_idx, 0u, memory_order_relaxed);
            }
        }
        if (simd_broadcast_first(is_last) != 0u) {
            atomic_thread_fence(mem_flags::mem_device, memory_order_seq_cst, thread_scope_device);
            device atomic_uint* o_u32 = reinterpret_cast<device atomic_uint*>(args.out_va) + ((uint64_t(t) * H + kb * 128u + lane * 4u) >> 1);
            const half2 h0 = as_type<half2>(atomic_load_explicit(o_u32 + 0u, memory_order_relaxed));
            const half2 h1 = as_type<half2>(atomic_load_explicit(o_u32 + 1u, memory_order_relaxed));
            float v[4] = { float(h0.x), float(h0.y), float(h1.x), float(h1.y) };
            hix2_metal::kir_metal_fitq2_fwht128_quant_wave(
                v,
                (args.sign_in_va != 0ull) ? reinterpret_cast<device const uint32_t*>(args.sign_in_va) : nullptr,
                reinterpret_cast<device uint32_t*>(args.out_i8_va) + uint64_t(t) * (H >> 2),
                reinterpret_cast<device float*>(args.out_sc_va) + uint64_t(t) * k_blk,
                reinterpret_cast<device int32_t*>(args.out_sum_va) + uint64_t(t) * k_blk,
                kb,
                lane);
        }
    }
}

// Multi-M 1-col-per-wave HC up_gate_mix (M=2..8, HC=4, R=256, H multiple of 128).
// Reads up_w ONCE across all M tokens with zero atomics and zero seq_cst device fences,
// paired with hix2_qwen4_fitq2_quant_a8_blk128_wave_f16 (1.14x-1.25x cold-DRAM vs atomic
// handoff on M5U, bit-exact df=0).
template <uint32_t MVal>
static inline void hix2_qwen4_hc_up_gate_mix_1cw_m_impl(
    constant Hix2Qwen4HcUpGateMixQuantMArgs& args,
    uint3 bg,
    uint tid) {
    const uint H = args.hidden_size;
    const uint wave = tid >> 5;
    const uint lane = tid & 31u;
    const uint col = bg.x * 8u + wave;
    if (col >= H) return;
    const device uint4* w4_base = reinterpret_cast<const device uint4*>(args.up_w_va);
    const device uint16_t* sh_base = reinterpret_cast<const device uint16_t*>(args.s_hat_va);
    float out_f[MVal];
    #pragma unroll
    for (uint t = 0u; t < MVal; ++t) out_f[t] = 0.0f;
    #pragma unroll
    for (uint c = 0u; c < 4u; ++c) {
        const uint4 wv = w4_base[uint64_t(c * H + col) * 32u + lane];
        #pragma unroll
        for (uint t = 0u; t < MVal; ++t) {
            const uint4 u4 = reinterpret_cast<const device uint4*>(args.hc_u_va + uint64_t(t) * 512ull)[lane];
            const float logit = simd_sum(hix2_dot_u4_f16(u4, wv, 0.0f));
            const float shv = float(as_type<half>(sh_base[uint64_t(t) * 4u * H + uint64_t(c) * H + col]));
            out_f[t] = fma(1.0f / (1.0f + exp(-logit)), shv, out_f[t]);
        }
    }
    if (lane == 0u) {
        #pragma unroll
        for (uint t = 0u; t < MVal; ++t) {
            reinterpret_cast<device half*>(args.out_va)[uint64_t(t) * H + col] = half(out_f[t] * args.inv_hc);
        }
    }
}

kernel void hix2_qwen4_hc_up_gate_mix_1cw_m_f16(
    constant Hix2Qwen4HcUpGateMixQuantMArgs& args [[buffer(0)]],
    uint3 bg [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]]) {
    switch (args.m_tokens) {
        case 2u: hix2_qwen4_hc_up_gate_mix_1cw_m_impl<2u>(args, bg, tid); return;
        case 3u: hix2_qwen4_hc_up_gate_mix_1cw_m_impl<3u>(args, bg, tid); return;
        case 4u: hix2_qwen4_hc_up_gate_mix_1cw_m_impl<4u>(args, bg, tid); return;
        case 5u: hix2_qwen4_hc_up_gate_mix_1cw_m_impl<5u>(args, bg, tid); return;
        case 6u: hix2_qwen4_hc_up_gate_mix_1cw_m_impl<6u>(args, bg, tid); return;
        case 7u: hix2_qwen4_hc_up_gate_mix_1cw_m_impl<7u>(args, bg, tid); return;
        case 8u: hix2_qwen4_hc_up_gate_mix_1cw_m_impl<8u>(args, bg, tid); return;
        default: return;
    }
}

// 1-wave-per-(token, 128-col block) FWHT128 int8 quantizer paired with 1cw_m_f16.
// Grid: (H/128, M, 1), Threadgroup: (32, 1, 1).
kernel void hix2_qwen4_fitq2_quant_a8_blk128_wave_f16(
    constant Hix2Qwen4HcUpGateMixQuantMArgs& args [[buffer(0)]],
    uint3 bg [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_threadgroup]]) {
    const uint kb = bg.x;
    const uint t = bg.y;
    const uint H = args.hidden_size;
    const uint k_blk = H >> 7;
    if (t >= args.m_tokens || kb >= k_blk) return;
    const device half2* hp = reinterpret_cast<const device half2*>(args.out_va) + ((uint64_t(t) * H + kb * 128u + lane * 4u) >> 1);
    const half2 h0 = hp[0];
    const half2 h1 = hp[1];
    float v[4] = { float(h0.x), float(h0.y), float(h1.x), float(h1.y) };
    hix2_metal::kir_metal_fitq2_fwht128_quant_wave(
        v,
        (args.sign_in_va != 0ull) ? reinterpret_cast<device const uint32_t*>(args.sign_in_va) : nullptr,
        reinterpret_cast<device uint32_t*>(args.out_i8_va) + uint64_t(t) * (H >> 2),
        reinterpret_cast<device float*>(args.out_sc_va) + uint64_t(t) * k_blk,
        reinterpret_cast<device int32_t*>(args.out_sum_va) + uint64_t(t) * k_blk,
        kb,
        lane);
}

struct Hix2Qwen4HcUpI8MArgs {
    uint64_t hc_u_va;
    uint64_t up_i8_va;
    uint64_t up_sc_va;
    uint64_t s_hat_va;
    uint64_t out_va;
    uint64_t s_dst_va;
    uint64_t s_src_va;
    uint64_t inj_dst_va;
    uint64_t inj_src_va;
    uint32_t m_tokens;
    uint32_t hidden_size;
    uint32_t hc_count;
    float inv_hc;
};

// M=1 INT8 HC up_gate_mix (uint2 coalesced 8B weight load, zero atomics/seq_cst, optional s/inj copy).
// Grid: (H/8, 1, 1), Threadgroup: (256, 1, 1). 1.54x faster vs FP16 on M5U (md=1.53e-5).
// M=2..8 INT8 HC up_gate_mix (uint4 coalesced 16B load, 16-lane sub-warp, hoisted half4).
// Grid: (H/16, 1, 1), Threadgroup: (256, 1, 1). 1.28x @ M=4, 1.23x @ M=6 vs FP16 (md=3.05e-5).
template <uint32_t MVal>
static inline void hix2_qwen4_hc_up_i8_u4_impl(
    constant Hix2Qwen4HcUpI8MArgs& a,
    uint3 bg,
    uint tid) {
    const uint H = a.hidden_size;
    const uint wave = tid >> 5;
    const uint lane = tid & 31u;
    const uint half_l = lane & 15u;
    const uint sub = lane >> 4;
    const uint col = bg.x * 16u + wave * 2u + sub;
    if (col >= H) return;
    const device uint4* wb = reinterpret_cast<const device uint4*>(a.up_i8_va);
    const device float* scb = reinterpret_cast<const device float*>(a.up_sc_va);
    const device uint16_t* shb = reinterpret_cast<const device uint16_t*>(a.s_hat_va);
    float o[MVal];
    #pragma unroll
    for (uint t = 0u; t < MVal; ++t) o[t] = 0.0f;
    #pragma unroll
    for (uint c = 0u; c < 4u; ++c) {
        const uint64_t row = uint64_t(c * H + col);
        const uint4 wv = wb[row * 16u + half_l];
        const half4 w0 = half4(as_type<char4>(wv.x));
        const half4 w1 = half4(as_type<char4>(wv.y));
        const half4 w2 = half4(as_type<char4>(wv.z));
        const half4 w3 = half4(as_type<char4>(wv.w));
        const float sc = scb[row];
        #pragma unroll
        for (uint t = 0u; t < MVal; ++t) {
            const device uint4* up = reinterpret_cast<const device uint4*>(a.hc_u_va + uint64_t(t) * 512ull);
            float d = hix2_dot_u4_h4_i8_2(up[half_l * 2u], up[half_l * 2u + 1u], w0, w1, w2, w3, 0.0f);
            d += simd_shuffle_xor(d, 8u);
            d += simd_shuffle_xor(d, 4u);
            d += simd_shuffle_xor(d, 2u);
            d += simd_shuffle_xor(d, 1u);
            const float lg = d * sc;
            o[t] = fma(1.0f / (1.0f + exp(-lg)), float(as_type<half>(shb[uint64_t(t) * 4u * H + uint64_t(c) * H + col])), o[t]);
        }
    }
    if (half_l == 0u) {
        #pragma unroll
        for (uint t = 0u; t < MVal; ++t) {
            reinterpret_cast<device half*>(a.out_va)[uint64_t(t) * H + col] = half(o[t] * a.inv_hc);
        }
    }
}

// Fused M=2..8 INT8 HC up_gate_mix + parallel-FWHT128 int8 quant (MOD=4 coherent atomic_uint*).
// Grid: (H/32, 1, 1) = 64 TGs @ H=2048 (1 TG/core on M5U), Threadgroup: (512, 1, 1).
// Eliminates 80 dispatches + 80 MTL4 barriers per decode/verify step (7/7 wins 1.071x-1.183x,
// M=5 +104.1 us, di8=0, dsc=0.00e+00 on M5U).
struct Hix2Qwen4HcUpI8QuantMArgs {
    uint64_t hc_u_va;
    uint64_t up_i8_va;
    uint64_t up_sc_va;
    uint64_t s_hat_va;
    uint64_t out_va;
    uint64_t sign_in_va;
    uint64_t out_i8_va;
    uint64_t out_sc_va;
    uint64_t out_sum_va;
    uint64_t ctr_va;
    uint32_t m_tokens;
    uint32_t hidden_size;
    uint32_t hc_count;
    float inv_hc;
};

template <uint32_t MVal, uint32_t ColsPerTg, uint32_t Mod>
static inline void hix2_qwen4_hc_up_i8_32c_quant_a8_par_impl(
    constant Hix2Qwen4HcUpI8QuantMArgs& a,
    uint3 bg,
    uint tid,
    threadgroup uint32_t& s_last) {
    const uint H = a.hidden_size;
    const uint k_blk = H >> 7;
    const uint wave = tid >> 5;
    const uint lane = tid & 31u;
    const uint half_l = lane & 15u;
    const uint sub = lane >> 4;
    const uint col = bg.x * ColsPerTg + wave * 2u + sub;
    if (col < H) {
        const device uint4* wb = reinterpret_cast<const device uint4*>(a.up_i8_va);
        const device float* scb = reinterpret_cast<const device float*>(a.up_sc_va);
        const device uint16_t* shb = reinterpret_cast<const device uint16_t*>(a.s_hat_va);
        float o[MVal];
        #pragma unroll
        for (uint t = 0u; t < MVal; ++t) o[t] = 0.0f;
        #pragma unroll
        for (uint c = 0u; c < 4u; ++c) {
            const uint64_t row = uint64_t(c * H + col);
            const uint4 wv = wb[row * 16u + half_l];
            const half4 w0 = half4(as_type<char4>(wv.x));
            const half4 w1 = half4(as_type<char4>(wv.y));
            const half4 w2 = half4(as_type<char4>(wv.z));
            const half4 w3 = half4(as_type<char4>(wv.w));
            const float sc = scb[row];
            #pragma unroll
            for (uint t = 0u; t < MVal; ++t) {
                const device uint4* up = reinterpret_cast<const device uint4*>(a.hc_u_va + uint64_t(t) * 512ull);
                float d = hix2_dot_u4_h4_i8_2(up[half_l * 2u], up[half_l * 2u + 1u], w0, w1, w2, w3, 0.0f);
                d += simd_shuffle_xor(d, 8u);
                d += simd_shuffle_xor(d, 4u);
                d += simd_shuffle_xor(d, 2u);
                d += simd_shuffle_xor(d, 1u);
                o[t] = fma(1.0f / (1.0f + exp(-d * sc)), float(as_type<half>(shb[uint64_t(t) * 4u * H + uint64_t(c) * H + col])), o[t]);
            }
        }
        #pragma unroll
        for (uint t = 0u; t < MVal; ++t) {
            const float v_me = o[t] * a.inv_hc;
            const float v_hi = simd_shuffle_down(v_me, 16u);
            if (lane == 0u) {
                atomic_store_explicit(
                    reinterpret_cast<device atomic_uint*>(a.out_va) + ((uint64_t(t) * H + col) >> 1),
                    as_type<uint32_t>(half2(half(v_me), half(v_hi))),
                    memory_order_relaxed);
            }
        }
        if (lane == 0u) {
            atomic_thread_fence(mem_flags::mem_device, memory_order_seq_cst, thread_scope_device);
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const uint32_t kb = (bg.x * ColsPerTg) >> 7;
    if (tid == 0u) {
        const uint32_t old = atomic_fetch_add_explicit(
            reinterpret_cast<device atomic_uint*>(a.ctr_va) + kb, 1u, memory_order_relaxed);
        const uint32_t last = (((old + 1u) & (Mod - 1u)) == 0u) ? 1u : 0u;
        if (last) atomic_store_explicit(reinterpret_cast<device atomic_uint*>(a.ctr_va) + kb, 0u, memory_order_relaxed);
        s_last = last;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (s_last != 0u && wave < MVal) {
        atomic_thread_fence(mem_flags::mem_device, memory_order_seq_cst, thread_scope_device);
        device atomic_uint* o_u32 = reinterpret_cast<device atomic_uint*>(a.out_va) + ((uint64_t(wave) * H + kb * 128u + lane * 4u) >> 1);
        const half2 h0 = as_type<half2>(atomic_load_explicit(o_u32 + 0u, memory_order_relaxed));
        const half2 h1 = as_type<half2>(atomic_load_explicit(o_u32 + 1u, memory_order_relaxed));
        float v[4] = {float(h0.x), float(h0.y), float(h1.x), float(h1.y)};
        hix2_metal::kir_metal_fitq2_fwht128_quant_wave(
            v,
            (a.sign_in_va != 0ull) ? reinterpret_cast<device const uint32_t*>(a.sign_in_va) : nullptr,
            reinterpret_cast<device uint32_t*>(a.out_i8_va) + uint64_t(wave) * (H >> 2),
            reinterpret_cast<device float*>(a.out_sc_va) + uint64_t(wave) * k_blk,
            reinterpret_cast<device int32_t*>(a.out_sum_va) + uint64_t(wave) * k_blk,
            kb, lane);
    }
}

kernel void hix2_qwen4_hc_up_gate_mix_i8_32c_quant_a8_blk128_m_f16(
    constant Hix2Qwen4HcUpI8QuantMArgs& a [[buffer(0)]],
    uint3 bg [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]]) {
    threadgroup uint32_t s_last;
    switch (a.m_tokens) {
        case 2u: hix2_qwen4_hc_up_i8_32c_quant_a8_par_impl<2u, 32u, 4u>(a, bg, tid, s_last); break;
        case 3u: hix2_qwen4_hc_up_i8_32c_quant_a8_par_impl<3u, 32u, 4u>(a, bg, tid, s_last); break;
        case 4u: hix2_qwen4_hc_up_i8_32c_quant_a8_par_impl<4u, 32u, 4u>(a, bg, tid, s_last); break;
        case 5u: hix2_qwen4_hc_up_i8_32c_quant_a8_par_impl<5u, 32u, 4u>(a, bg, tid, s_last); break;
        case 6u: hix2_qwen4_hc_up_i8_32c_quant_a8_par_impl<6u, 32u, 4u>(a, bg, tid, s_last); break;
        case 7u: hix2_qwen4_hc_up_i8_32c_quant_a8_par_impl<7u, 32u, 4u>(a, bg, tid, s_last); break;
        case 8u: hix2_qwen4_hc_up_i8_32c_quant_a8_par_impl<8u, 32u, 4u>(a, bg, tid, s_last); break;
        default: break;
    }
}

kernel void hix2_qwen4_hc_up_gate_mix_i8_1cw_m_f16(
    constant Hix2Qwen4HcUpI8MArgs& a [[buffer(0)]],
    uint3 bg [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]]) {
    if (a.m_tokens == 1u) {
        const uint H = a.hidden_size;
        const uint wave = tid >> 5;
        const uint lane = tid & 31u;
        const uint col = bg.x * 8u + wave;
        if (col >= H) return;
        const device uint2* wb = reinterpret_cast<const device uint2*>(a.up_i8_va);
        const device float* scb = reinterpret_cast<const device float*>(a.up_sc_va);
        const device uint16_t* shb = reinterpret_cast<const device uint16_t*>(a.s_hat_va);
        const uint4 u4 = reinterpret_cast<const device uint4*>(a.hc_u_va)[lane];
        float o = 0.0f;
        #pragma unroll
        for (uint c = 0u; c < 4u; ++c) {
            const uint64_t row = uint64_t(c * H + col);
            const uint2 wv = wb[row * 32u + lane];
            const half4 w0 = half4(as_type<char4>(wv.x));
            const half4 w1 = half4(as_type<char4>(wv.y));
            const float lg = simd_sum(hix2_dot_u4_h4_i8(u4, w0, w1, 0.0f)) * scb[row];
            o = fma(1.0f / (1.0f + exp(-lg)), float(as_type<half>(shb[uint64_t(c) * H + col])), o);
        }
        if (lane == 0u) reinterpret_cast<device half*>(a.out_va)[col] = half(o * a.inv_hc);
        if (lane == 0u && a.s_dst_va != 0ull && a.s_src_va != 0ull && wave < 4u) {
            const uint64_t off_u4 = (uint64_t(wave) * H + uint64_t(bg.x) * 8u) >> 3;
            reinterpret_cast<device uint4*>(a.s_dst_va)[off_u4] = reinterpret_cast<const device uint4*>(a.s_src_va)[off_u4];
        }
        if (bg.x == 0u && tid == 0u && a.inj_dst_va != 0ull && a.inj_src_va != 0ull) {
            *reinterpret_cast<device uint2*>(a.inj_dst_va) = *reinterpret_cast<const device uint2*>(a.inj_src_va);
        }
        return;
    }
    switch (a.m_tokens) {
        case 2u: hix2_qwen4_hc_up_i8_u4_impl<2u>(a, bg, tid); return;
        case 3u: hix2_qwen4_hc_up_i8_u4_impl<3u>(a, bg, tid); return;
        case 4u: hix2_qwen4_hc_up_i8_u4_impl<4u>(a, bg, tid); return;
        case 5u: hix2_qwen4_hc_up_i8_u4_impl<5u>(a, bg, tid); return;
        case 6u: hix2_qwen4_hc_up_i8_u4_impl<6u>(a, bg, tid); return;
        case 7u: hix2_qwen4_hc_up_i8_u4_impl<7u>(a, bg, tid); return;
        case 8u: hix2_qwen4_hc_up_i8_u4_impl<8u>(a, bg, tid); return;
        default: return;
    }
}

struct Hix2Qwen4HcDownI8MArgs {
    uint64_t s_hat_va;
    uint64_t down_i8_va;
    uint64_t down_sc_va;
    uint64_t inj_w_va;
    uint64_t hc_u_out_va;
    uint64_t hc_inj_out_va;
    uint32_t m_tokens;
    uint32_t r_hc;
    uint32_t hc_count;
    uint32_t hch_cols;
    float inv_hc;
    uint32_t pad;
};

// INT8 HC down+SiLU + FP16 inj GEMV (M=1..8): reads uint4 (16B) down_i8 ONCE across all M tokens.
// Grid: (R + (has_inj ? HC : 0), 1, 1), Threadgroup: (256, 1, 1).
// 1.39x @ M=1, 1.20x @ M=4, 1.06x @ M=6 vs FP16 on M5U (md<=5.63e-5).
template <uint32_t MVal>
static inline void hix2_qwen4_hc_down_i8_m_impl(
    constant Hix2Qwen4HcDownI8MArgs& a,
    uint3 bg,
    uint tid,
    threadgroup float* s_out) {
    const uint R = a.r_hc;
    const uint HC = a.hc_count;
    const uint HCH = a.hch_cols;
    const bool has_inj = (a.inj_w_va != 0ull && a.hc_inj_out_va != 0ull);
    const bool is_inj = (bg.x >= R);
    if (is_inj && !has_inj) return;
    const uint row = is_inj ? (bg.x - R) : bg.x;
    if (row >= (is_inj ? HC : R)) return;

    const device uint4* s_base = reinterpret_cast<const device uint4*>(a.s_hat_va);
    const uint nv4 = HCH >> 3;
    float acc[MVal];
    #pragma unroll
    for (uint t = 0u; t < MVal; ++t) acc[t] = 0.0f;

    float sc = 1.0f;
    if (is_inj) {
        const device uint4* wr = reinterpret_cast<const device uint4*>(a.inj_w_va) + uint64_t(row) * nv4;
        for (uint i = tid; i < nv4; i += 256u) {
            const uint4 wv = wr[i];
            #pragma unroll
            for (uint t = 0u; t < MVal; ++t) acc[t] = hix2_dot_u4_f16(s_base[uint64_t(t) * nv4 + i], wv, acc[t]);
        }
    } else {
        const uint nv16 = HCH >> 4;
        const device uint4* wr = reinterpret_cast<const device uint4*>(a.down_i8_va) + uint64_t(row) * nv16;
        sc = reinterpret_cast<const device float*>(a.down_sc_va)[row];
        for (uint i = tid; i < nv16; i += 256u) {
            const uint4 wv = wr[i];
            const half4 w0 = half4(as_type<char4>(wv.x));
            const half4 w1 = half4(as_type<char4>(wv.y));
            const half4 w2 = half4(as_type<char4>(wv.z));
            const half4 w3 = half4(as_type<char4>(wv.w));
            #pragma unroll
            for (uint t = 0u; t < MVal; ++t) {
                const uint64_t off = uint64_t(t) * nv4 + i * 2u;
                acc[t] = hix2_dot_u4_h4_i8_2(s_base[off], s_base[off + 1u], w0, w1, w2, w3, acc[t]);
            }
        }
    }
    const uint wave = tid >> 5;
    const uint lane = tid & 31u;
    #pragma unroll
    for (uint t = 0u; t < MVal; ++t) {
        const float ws = simd_sum(acc[t]);
        if (lane == 0u) s_out[t * 8u + wave] = ws;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid < MVal) {
        float tot = 0.0f;
        #pragma unroll
        for (uint k = 0u; k < 8u; ++k) tot += s_out[tid * 8u + k];
        if (is_inj) reinterpret_cast<device uint16_t*>(a.hc_inj_out_va)[uint64_t(tid) * HC + row] = hix2_f2h_bits(tot);
        else reinterpret_cast<device uint16_t*>(a.hc_u_out_va)[uint64_t(tid) * R + row] = hix2_f2h_bits(q4_silu(tot * sc * a.inv_hc));
    }
}

kernel void hix2_qwen4_hc_down_silu_inj_i8_m_f16(
    constant Hix2Qwen4HcDownI8MArgs& a [[buffer(0)]],
    uint3 bg [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]]) {
    threadgroup float s_out[8 * 8];
    switch (a.m_tokens) {
        case 1u: hix2_qwen4_hc_down_i8_m_impl<1u>(a, bg, tid, s_out); return;
        case 2u: hix2_qwen4_hc_down_i8_m_impl<2u>(a, bg, tid, s_out); return;
        case 3u: hix2_qwen4_hc_down_i8_m_impl<3u>(a, bg, tid, s_out); return;
        case 4u: hix2_qwen4_hc_down_i8_m_impl<4u>(a, bg, tid, s_out); return;
        case 5u: hix2_qwen4_hc_down_i8_m_impl<5u>(a, bg, tid, s_out); return;
        case 6u: hix2_qwen4_hc_down_i8_m_impl<6u>(a, bg, tid, s_out); return;
        case 7u: hix2_qwen4_hc_down_i8_m_impl<7u>(a, bg, tid, s_out); return;
        case 8u: hix2_qwen4_hc_down_i8_m_impl<8u>(a, bg, tid, s_out); return;
        default: return;
    }
}

struct Hix2Qwen4HcQuantRowsMArgs {
    uint64_t x_va;
    uint64_t out_i8_va;
    uint64_t out_sc_va;
    uint32_t m_tokens;
    uint32_t k_cols;
};

// Symmetric per-row INT8 quantizer matching uploadHcProjectionWithI8 (8 rows/TG, 1 wave/row).
// Grid: (ceil(m_tokens / 8), 1, 1), Threadgroup: (256, 1, 1).
kernel void hix2_qwen4_hc_quant_rows_i8_f16(
    constant Hix2Qwen4HcQuantRowsMArgs& a [[buffer(0)]],
    uint3 bg [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]]) {
    const uint wave = tid >> 5;
    const uint lane = tid & 31u;
    const uint row = bg.x * 8u + wave;
    if (row >= a.m_tokens) return;
    const uint K = a.k_cols;
    const uint nv4 = K >> 3;
    const device uint4* x4 = reinterpret_cast<const device uint4*>(a.x_va) + uint64_t(row) * nv4;
    device int8_t* o8 = reinterpret_cast<device int8_t*>(a.out_i8_va) + uint64_t(row) * K;
    float am = 0.0f;
    for (uint i = lane; i < nv4; i += 32u) {
        const uint4 v = x4[i];
        const half2 h0 = as_type<half2>(v.x), h1 = as_type<half2>(v.y);
        const half2 h2 = as_type<half2>(v.z), h3 = as_type<half2>(v.w);
        am = max(am, max(max(fabs(float(h0.x)), fabs(float(h0.y))), max(fabs(float(h1.x)), fabs(float(h1.y)))));
        am = max(am, max(max(fabs(float(h2.x)), fabs(float(h2.y))), max(fabs(float(h3.x)), fabs(float(h3.y)))));
    }
    am = simd_max(am);
    const float sc = (am > 0.0f) ? (am / 127.0f) : 0.0f;
    const float inv = (am > 0.0f) ? (127.0f / am) : 0.0f;
    if (lane == 0u) reinterpret_cast<device float*>(a.out_sc_va)[row] = sc;
    for (uint i = lane; i < nv4; i += 32u) {
        const uint4 v = x4[i];
        const half2 h0 = as_type<half2>(v.x), h1 = as_type<half2>(v.y);
        const half2 h2 = as_type<half2>(v.z), h3 = as_type<half2>(v.w);
        const char4 c0 = char4(
            int8_t(clamp(int(rint(float(h0.x) * inv)), -127, 127)),
            int8_t(clamp(int(rint(float(h0.y) * inv)), -127, 127)),
            int8_t(clamp(int(rint(float(h1.x) * inv)), -127, 127)),
            int8_t(clamp(int(rint(float(h1.y) * inv)), -127, 127)));
        const char4 c1 = char4(
            int8_t(clamp(int(rint(float(h2.x) * inv)), -127, 127)),
            int8_t(clamp(int(rint(float(h2.y) * inv)), -127, 127)),
            int8_t(clamp(int(rint(float(h3.x) * inv)), -127, 127)),
            int8_t(clamp(int(rint(float(h3.y) * inv)), -127, 127)));
        reinterpret_cast<device uint2*>(o8)[i] = uint2(as_type<uint32_t>(c0), as_type<uint32_t>(c1));
    }
}

#if HIX2_METAL_HAS_NAX
struct Hix2Qwen4HcNaxDownArgs {
    uint64_t x_i8_va;
    uint64_t x_sc_va;
    uint64_t w_i8_va;
    uint64_t w_sc_va;
    uint64_t out_va;
    uint32_t m_tokens;
    uint32_t k_cols;
    uint32_t n_rows;
    float inv_hc;
};

// Prefill INT8 NAX 64x128 HC down with fused SiLU(x * inv_hc) epilogue (SG=4, 1.244-1.673x vs SG=8, diffs=0).
// Grid: (ceil(m_tokens / 64), ceil(n_rows / 128), 1), Threadgroup: (128, 1, 1).
// Requires m_tokens >= 64, (k_cols % 128) == 0, (n_rows % 128) == 0.
kernel void hix2_qwen4_hc_down_nax_64x128_i8(
    constant Hix2Qwen4HcNaxDownArgs& a [[buffer(0)]],
    uint3 bg [[threadgroup_position_in_grid]]) {
    const uint m0 = bg.x * 64u;
    const uint n0 = bg.y * 128u;
    if (m0 >= a.m_tokens || n0 >= a.n_rows || a.m_tokens < 64u) return;
    const uint m_base = (m0 + 64u <= a.m_tokens) ? m0 : (a.m_tokens - 64u);
    using G = hix2_metal::KirMetalNaxTileSpec<64, 128, 128, 4, int8_t, int8_t, int32_t, false, true, true, 1, 0>;
    typename G::op_type op;
    auto cT = op.template get_destination_cooperative_tensor<typename G::tg_tensor_a, typename G::tg_tensor_b, int32_t>();
    #pragma unroll
    for (uint16_t i = 0u; i < 64u; ++i) cT[i] = 0;
    using DevT = metal::tensor<device int8_t, metal::dextents<int32_t, 2>, metal::tensor_inline>;
    DevT tA(reinterpret_cast<device int8_t*>(a.x_i8_va), metal::dextents<int32_t, 2>(int32_t(a.k_cols), int32_t(a.m_tokens)));
    DevT tB(reinterpret_cast<device int8_t*>(a.w_i8_va), metal::dextents<int32_t, 2>(int32_t(a.k_cols), int32_t(a.n_rows)));
    for (uint32_t k0 = 0u; k0 < a.k_cols; k0 += 128u) {
        auto sA = tA.slice(int32_t(k0), int32_t(m_base));
        auto sB = tB.slice(int32_t(k0), int32_t(n0));
        op.run(sA, sB, cT);
    }
    const device float* xsc = reinterpret_cast<const device float*>(a.x_sc_va);
    const device float* wsc = reinterpret_cast<const device float*>(a.w_sc_va);
    device half* og = reinterpret_cast<device half*>(a.out_va);
    #pragma unroll
    for (uint16_t i = 0u; i < 64u; ++i) {
        if (!cT.is_valid_element(i)) continue;
        const auto cr = cT.get_multidimensional_index(i);
        const uint mm = m_base + uint32_t(cr[1]);
        const uint nn = n0 + uint32_t(cr[0]);
        if (mm >= m0 && mm < a.m_tokens && nn < a.n_rows) {
            const float val = float(cT[i]) * xsc[mm] * wsc[nn] * a.inv_hc;
            og[uint64_t(mm) * a.n_rows + nn] = half(val / (1.0f + fast::exp2(-val * HIX2_LOG2E)));
        }
    }
}

struct Hix2Qwen4HcNaxUpArgs {
    uint64_t s_hat_va;
    uint64_t u_i8_va;
    uint64_t u_sc_va;
    uint64_t up_i8_va;
    uint64_t up_sc_va;
    uint64_t out_va;
    uint32_t m_tokens;
    uint32_t hidden_size;
    uint32_t hc_count;
    uint32_t r_hc;
    float inv_hc;
    uint32_t pad;
};

// Prefill INT8 NAX 32x128 HC up_gate_mix fused across all c=0..3 streams (SG=4, 1.046x vs 64x128 SG=8, md=2.44e-4).
// Grid: (ceil(m_tokens / 32), ceil(hidden_size / 128), 1), Threadgroup: (128, 1, 1).
// Requires m_tokens >= 32, (r_hc % 128) == 0, (hidden_size % 128) == 0.
kernel void hix2_qwen4_hc_up_gate_mix_nax_64x128_i8(
    constant Hix2Qwen4HcNaxUpArgs& a [[buffer(0)]],
    uint3 bg [[threadgroup_position_in_grid]]) {
    const uint m0 = bg.x * 32u;
    const uint n0 = bg.y * 128u;
    const uint H = a.hidden_size;
    const uint HC = a.hc_count;
    const uint R = a.r_hc;
    if (m0 >= a.m_tokens || n0 >= H || a.m_tokens < 32u) return;
    const uint m_base = (m0 + 32u <= a.m_tokens) ? m0 : (a.m_tokens - 32u);
    using G = hix2_metal::KirMetalNaxTileSpec<32, 128, 128, 4, int8_t, int8_t, int32_t, false, true, true, 1, 0>;
    typename G::op_type op;
    auto cT = op.template get_destination_cooperative_tensor<typename G::tg_tensor_a, typename G::tg_tensor_b, int32_t>();
    using DevT = metal::tensor<device int8_t, metal::dextents<int32_t, 2>, metal::tensor_inline>;
    DevT tA(reinterpret_cast<device int8_t*>(a.u_i8_va), metal::dextents<int32_t, 2>(int32_t(R), int32_t(a.m_tokens)));
    const device float* usc = reinterpret_cast<const device float*>(a.u_sc_va);
    const device float* wsc = reinterpret_cast<const device float*>(a.up_sc_va);
    const device half* sh = reinterpret_cast<const device half*>(a.s_hat_va);
    device half* og = reinterpret_cast<device half*>(a.out_va);
    float acc[32];
    #pragma unroll
    for (uint16_t i = 0u; i < 32u; ++i) acc[i] = 0.0f;
    for (uint c = 0u; c < HC; ++c) {
        #pragma unroll
        for (uint16_t i = 0u; i < 32u; ++i) cT[i] = 0;
        DevT tB(reinterpret_cast<device int8_t*>(a.up_i8_va) + uint64_t(c) * H * R, metal::dextents<int32_t, 2>(int32_t(R), int32_t(H)));
        for (uint32_t k0 = 0u; k0 < R; k0 += 128u) {
            auto sA = tA.slice(int32_t(k0), int32_t(m_base));
            auto sB = tB.slice(int32_t(k0), int32_t(n0));
            op.run(sA, sB, cT);
        }
        #pragma unroll
        for (uint16_t i = 0u; i < 32u; ++i) {
            if (!cT.is_valid_element(i)) continue;
            const auto cr = cT.get_multidimensional_index(i);
            const uint mm = m_base + uint32_t(cr[1]);
            const uint nn = n0 + uint32_t(cr[0]);
            if (mm >= m0 && mm < a.m_tokens && nn < H) {
                const float lg = float(cT[i]) * usc[mm] * wsc[uint64_t(c) * H + nn];
                const float sv = float(sh[(uint64_t(mm) * HC + c) * H + nn]);
                acc[i] = fma(1.0f / (1.0f + fast::exp2(-lg * HIX2_LOG2E)), sv, acc[i]);
            }
        }
    }
    #pragma unroll
    for (uint16_t i = 0u; i < 32u; ++i) {
        if (!cT.is_valid_element(i)) continue;
        const auto cr = cT.get_multidimensional_index(i);
        const uint mm = m_base + uint32_t(cr[1]);
        const uint nn = n0 + uint32_t(cr[0]);
        if (mm >= m0 && mm < a.m_tokens && nn < H) {
            og[uint64_t(mm) * H + nn] = half(acc[i] * a.inv_hc);
        }
    }
}
#endif

struct Hix2Qwen4HcUpGateMixQuantV5MArgs {
    uint64_t hc_u_va;
    uint64_t up_w_va;
    uint64_t s_hat_va;
    uint64_t out_va;
    uint64_t out_i8_va;
    uint64_t out_sc_va;
    uint64_t ctr_va;
    uint32_t m_tokens;
    uint32_t hidden_size;
    uint32_t hc_count;
    uint32_t col_off;
    uint32_t seed;
    float inv_hc;
};

// Multi-M fused HC up_gate_mix + whole-row FWHT-128 int8 quant for HI2-v7 (M=2..8, HC=4, R=256,
// H in [128, 6144] multiple of 128). Grid: (H/32, M, 1), Threadgroup: (128, 1, 1).
// Eliminates standalone hix2_v5_fwht_quant_i8 launches + barriers across GDN, QSA, and MoE.
kernel void hix2_qwen4_hc_up_gate_mix_quant_v5_m_f16(
    constant Hix2Qwen4HcUpGateMixQuantV5MArgs& args [[buffer(0)]],
    uint3 bg [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]]) {
    const uint t = bg.y;
    const uint H = args.hidden_size;
    if (t >= args.m_tokens || bg.x * 32u >= H) return;
    const uint wave = tid >> 5;
    const uint lane = tid & 31u;
    const uint col_base = bg.x * 32u + wave * 8u;
    const uint4 u4 = reinterpret_cast<const device uint4*>(args.hc_u_va + uint64_t(t) * 512ull)[lane];
    const device uint4* w4_base = reinterpret_cast<const device uint4*>(args.up_w_va);
    const device uint16_t* sh_row = reinterpret_cast<const device uint16_t*>(args.s_hat_va) + uint64_t(t) * 4u * H;
    float out_f[8] = { 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f };
    for (uint c = 0u; c < 4u; ++c) {
        const uint4 sv = *reinterpret_cast<const device uint4*>(sh_row + uint64_t(c) * H + col_base);
        const half2 sh0 = as_type<half2>(sv.x), sh1 = as_type<half2>(sv.y);
        const half2 sh2 = as_type<half2>(sv.z), sh3 = as_type<half2>(sv.w);
        const float sh_f[8] = {
            float(sh0.x), float(sh0.y), float(sh1.x), float(sh1.y),
            float(sh2.x), float(sh2.y), float(sh3.x), float(sh3.y)
        };
        const uint64_t wb = uint64_t(c * H + col_base) * 32u + lane;
        #pragma unroll
        for (uint q = 0u; q < 8u; ++q) {
            const float logit = simd_sum(hix2_dot_u4_f16(u4, w4_base[wb + uint64_t(q) * 32u], 0.0f));
            out_f[q] = fma(1.0f / (1.0f + exp(-logit)), sh_f[q], out_f[q]);
        }
    }
    if (lane == 0u) {
        device atomic_uint* o_u32 = reinterpret_cast<device atomic_uint*>(args.out_va) + ((uint64_t(t) * H + col_base) >> 1);
        atomic_store_explicit(o_u32 + 0u, as_type<uint32_t>(half2(half(out_f[0] * args.inv_hc), half(out_f[1] * args.inv_hc))), memory_order_relaxed);
        atomic_store_explicit(o_u32 + 1u, as_type<uint32_t>(half2(half(out_f[2] * args.inv_hc), half(out_f[3] * args.inv_hc))), memory_order_relaxed);
        atomic_store_explicit(o_u32 + 2u, as_type<uint32_t>(half2(half(out_f[4] * args.inv_hc), half(out_f[5] * args.inv_hc))), memory_order_relaxed);
        atomic_store_explicit(o_u32 + 3u, as_type<uint32_t>(half2(half(out_f[6] * args.inv_hc), half(out_f[7] * args.inv_hc))), memory_order_relaxed);
    }
    threadgroup_barrier(mem_flags::mem_device | mem_flags::mem_threadgroup);
    threadgroup uint s_is_last[1];
    threadgroup float s_red[4];
    const uint n_tgs = H >> 5;
    if (tid == 0u) {
        atomic_thread_fence(mem_flags::mem_device, memory_order_seq_cst, thread_scope_device);
        const uint32_t old = atomic_fetch_add_explicit(
            reinterpret_cast<device atomic_uint*>(args.ctr_va) + t, 1u, memory_order_relaxed);
        const bool is_last = ((old + 1u) == n_tgs);
        s_is_last[0] = is_last ? 1u : 0u;
        if (is_last) {
            atomic_store_explicit(reinterpret_cast<device atomic_uint*>(args.ctr_va) + t, 0u, memory_order_relaxed);
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (s_is_last[0] != 0u) {
        atomic_thread_fence(mem_flags::mem_device, memory_order_seq_cst, thread_scope_device);
        hix2_metal::kir_metal_v5_fwht128_row_quant_i8_atomic<128>(
            reinterpret_cast<device atomic_uint*>(args.out_va) + ((uint64_t(t) * H) >> 1),
            reinterpret_cast<device int8_t*>(args.out_i8_va) + uint64_t(t) * H,
            reinterpret_cast<device float*>(args.out_sc_va) + t,
            H,
            args.col_off,
            args.seed,
            tid,
            s_red);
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
    uint3 gd [[threadgroups_per_grid]],
    uint3 bg [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]]) {
    const uint c = bg.x * 256u + tid;
    if (c >= args.total_dim) return;
    const uint M = args.m_tokens;
    const uint D = args.total_dim;
    const uint K = args.kernel_size;
    const uint dil = args.dilation;
    const uint state_len = (K - 1u) * dil;
    const uint gy = max(1u, gd.y);
    const uint t_chunk = (M + gy - 1u) / gy;
    const uint t0 = bg.y * t_chunk;
    const uint t1 = min(M, t0 + t_chunk);
    device uint16_t* h_io = reinterpret_cast<device uint16_t*>(args.h_io_va);
    const device uint16_t* gated = reinterpret_cast<const device uint16_t*>(args.gated_va);
    const device uint16_t* conv_in = reinterpret_cast<const device uint16_t*>(args.conv_in_va);
    const device uint16_t* conv_w = reinterpret_cast<const device uint16_t*>(args.conv_w_va) + uint64_t(c) * K;
    device uint16_t* conv_st = reinterpret_cast<device uint16_t*>(args.conv_state_io_va) + uint64_t(c) * state_len;
    for (uint t = t0; t < t1; ++t) {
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

kernel void hix2_qwen4_ple_conv_update_state_f16(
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
    if (state_len == 0u) return;
    const device uint16_t* conv_in = reinterpret_cast<const device uint16_t*>(args.conv_in_va);
    device uint16_t* conv_st = reinterpret_cast<device uint16_t*>(args.conv_state_io_va) + uint64_t(c) * state_len;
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

struct Hix2MetalGdnConvSiluBatchArgs {
    uint64_t qkv_io_va;
    uint64_t conv_w_va;
    uint64_t conv_state_vas[4];
    uint32_t tok_offs[4];
    uint32_t m_tokens[4];
    uint32_t batch_count;
    uint32_t channels;
    uint32_t kernel_size;
    uint32_t update_state;
};
static_assert(sizeof(Hix2MetalGdnConvSiluBatchArgs) == 96, "Hix2MetalGdnConvSiluBatchArgs size");

// Batched causal depthwise conv1d (K=4) + SiLU for concurrent decode (c=2..4/launch).
// Grid: (ceil(channels / 256), batch_count, 1), Block: (256, 1, 1).
kernel void hix2_qwen4_gdn_conv_silu_batch_f16(
    constant Hix2MetalGdnConvSiluBatchArgs& args [[buffer(0)]],
    uint3 bg [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]]) {
    uint64_t st_vas[4];
    uint32_t toffs[4];
    uint32_t mtoks[4];
    #pragma unroll
    for (uint i = 0u; i < 4u; ++i) {
        st_vas[i] = args.conv_state_vas[i];
        toffs[i] = args.tok_offs[i];
        mtoks[i] = args.m_tokens[i];
    }
    hix2_metal::kir_metal_gdn_conv_silu_k4_batch(
        args.qkv_io_va, args.conv_w_va, st_vas, toffs, mtoks,
        args.batch_count, args.channels, args.kernel_size, args.update_state, bg, tid);
}

// 2D out-of-place causal depthwise conv1d (K=4) + SiLU for prefill (1,051 GB/s on M5U, 12.8x vs 1D).
// Grid: (ceil(channels / 512), ceil(m_tokens / chunk_t), 1), Block: (256, 1, 1) (2 channels/thread).
kernel void hix2_qwen4_gdn_conv_silu_2d_f16(
    constant Hix2Qwen4GdnConvSilu2dArgs& args [[buffer(0)]],
    uint3 bg [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]]) {
    const uint c0 = (bg.x * 256u + tid) * 2u;
    const uint t_start = bg.y * args.chunk_t;
    if (c0 >= args.channels || t_start >= args.m_tokens || args.kernel_size != 4u || args.chunk_t == 0u) return;

    const uint C = args.channels;
    const uint M = args.m_tokens;
    const uint t_end = min(t_start + args.chunk_t, M);
    const device uint16_t* src16 = reinterpret_cast<const device uint16_t*>(args.src_va);
    device uint16_t* dst16 = reinterpret_cast<device uint16_t*>(args.dst_va);
    const device uint16_t* st16 = reinterpret_cast<const device uint16_t*>(args.conv_state_va);

    auto tap_f16 = [&](int32_t t, uint c) -> float {
        if (t < 0) {
            const int32_t sidx = 3 + t;
            return (sidx >= 0) ? hix2_h_bits2f(st16[uint64_t(c) * 3u + uint(sidx)]) : 0.0f;
        }
        return hix2_h_bits2f(src16[uint64_t(t) * C + c]);
    };

    const bool vec2_ok = (c0 + 1u < C) && ((C & 1u) == 0u) &&
                         ((args.src_va & 3ull) == 0ull) &&
                         ((args.dst_va & 3ull) == 0ull) &&
                         ((args.conv_w_va & 7ull) == 0ull);
    if (vec2_ok) {
        const device uint32_t* src32 = reinterpret_cast<const device uint32_t*>(args.src_va);
        device uint32_t* dst32 = reinterpret_cast<device uint32_t*>(args.dst_va);
        const device uint2* cw2 = reinterpret_cast<const device uint2*>(args.conv_w_va);
        const uint c_pair = c0 >> 1;
        const uint stride32 = C >> 1;
        const half2 w0 = half2(as_type<half>(ushort(cw2[c0].x & 0xFFFFu)), as_type<half>(ushort(cw2[c0 + 1u].x & 0xFFFFu)));
        const half2 w1 = half2(as_type<half>(ushort(cw2[c0].x >> 16)),    as_type<half>(ushort(cw2[c0 + 1u].x >> 16)));
        const half2 w2 = half2(as_type<half>(ushort(cw2[c0].y & 0xFFFFu)), as_type<half>(ushort(cw2[c0 + 1u].y & 0xFFFFu)));
        const half2 w3 = half2(as_type<half>(ushort(cw2[c0].y >> 16)),    as_type<half>(ushort(cw2[c0 + 1u].y >> 16)));
        const float2 w0f = float2(w0), w1f = float2(w1), w2f = float2(w2), w3f = float2(w3);
        float2 h0, h1, h2;
        if (t_start >= 3u) {
            h0 = float2(as_type<half2>(src32[uint64_t(t_start - 3u) * stride32 + c_pair]));
            h1 = float2(as_type<half2>(src32[uint64_t(t_start - 2u) * stride32 + c_pair]));
            h2 = float2(as_type<half2>(src32[uint64_t(t_start - 1u) * stride32 + c_pair]));
        } else {
            const int32_t base = int32_t(t_start);
            h0 = float2(tap_f16(base - 3, c0), tap_f16(base - 3, c0 + 1u));
            h1 = float2(tap_f16(base - 2, c0), tap_f16(base - 2, c0 + 1u));
            h2 = float2(tap_f16(base - 1, c0), tap_f16(base - 1, c0 + 1u));
        }
        for (uint t = t_start; t < t_end; ++t) {
            const uint64_t idx = uint64_t(t) * stride32 + c_pair;
            const float2 x = float2(as_type<half2>(src32[idx]));
            const float2 y = fma(w0f, h0, fma(w1f, h1, fma(w2f, h2, w3f * x)));
            const float2 o = float2(q4_silu(y.x), q4_silu(y.y));
            h0 = h1; h1 = h2; h2 = x;
            dst32[idx] = as_type<uint32_t>(half2(o));
        }
        return;
    }

    for (uint sub = 0u; sub < 2u; ++sub) {
        const uint c = c0 + sub;
        if (c >= C) break;
        const device uint16_t* cw = reinterpret_cast<const device uint16_t*>(args.conv_w_va) + uint64_t(c) * 4u;
        const float w0 = hix2_h_bits2f(cw[0]), w1 = hix2_h_bits2f(cw[1]);
        const float w2 = hix2_h_bits2f(cw[2]), w3 = hix2_h_bits2f(cw[3]);
        float h0 = tap_f16(int32_t(t_start) - 3, c);
        float h1 = tap_f16(int32_t(t_start) - 2, c);
        float h2 = tap_f16(int32_t(t_start) - 1, c);
        for (uint t = t_start; t < t_end; ++t) {
            const uint64_t idx = uint64_t(t) * C + c;
            const float x = hix2_h_bits2f(src16[idx]);
            const float y = fma(w0, h0, fma(w1, h1, fma(w2, h2, w3 * x)));
            h0 = h1; h1 = h2; h2 = x;
            dst16[idx] = hix2_f2h_bits(q4_silu(y));
        }
    }
}

kernel void hix2_qwen4_gdn_conv_state_commit_f16(
    constant Hix2Qwen4GdnConvStateCommitArgs& args [[buffer(0)]],
    uint3 bg [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]]) {
    const uint c0 = (bg.x * 256u + tid) * 2u;
    if (c0 >= args.channels || args.kernel_size <= 1u) return;
    const uint C = args.channels;
    const uint M = args.m_tokens;
    const uint dil = max(1u, args.dilation);
    const uint state_len = (args.kernel_size - 1u) * dil;
    const device uint16_t* src16 = reinterpret_cast<const device uint16_t*>(args.src_va);
    device uint16_t* st16 = reinterpret_cast<device uint16_t*>(args.conv_state_io_va);
    for (uint sub = 0u; sub < 2u; ++sub) {
        const uint c = c0 + sub;
        if (c >= C) break;
        device uint16_t* cs = st16 + uint64_t(c) * state_len;
        for (uint j = 0u; j < state_len; ++j) {
            const int32_t src_t = int32_t(M) - int32_t(state_len) + int32_t(j);
            uint16_t v = 0u;
            if (src_t < 0) {
                const int32_t old_idx = int32_t(state_len) + src_t;
                if (old_idx >= 0) v = cs[old_idx];
            } else {
                v = src16[uint64_t(src_t) * C + c];
            }
            cs[j] = v;
        }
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
        threadgroup_barrier(mem_flags::mem_threadgroup);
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

// Register-resident split-J GDN recurrence (grid = (num_v_heads, n_jblk, 1), block = (128, 1, 1)).
// Each wave holds its assigned state[j, 0..127] rows as float4 in registers across the entire
// token loop (eliminating M-1 DRAM state round-trips during prefill and saturating all 64 M5U cores).
// Supported n_jblk: 8 (4 rows/wave), 16 (2 rows/wave), 32 (1 row/wave).
kernel void hix2_qwen4_gdn_rec_reg_f32(
    constant Hix2Qwen4GdnRecurrenceArgs& args [[buffer(0)]],
    uint3 grid_dim [[threadgroups_per_grid]],
    uint3 bg [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]]) {
    threadgroup float s_q[128];
    threadgroup float s_k[128];
    threadgroup float s_red[8];

    const uint hv = bg.x;
    const uint j_blk = bg.y;
    const uint n_jblk = grid_dim.y;
    if (hv >= args.num_v_heads || args.head_dim != 128u || n_jblk == 0u) return;

    const uint wave = tid >> 5;
    const uint lane = tid & 31u;
    const uint hk = hv / (args.num_v_heads / args.num_k_heads);
    const uint k_off = args.num_k_heads * 128u;
    const uint v_off = 2u * k_off;
    const uint qkv_stride = v_off + args.num_v_heads * 128u;
    const uint y_stride = args.num_v_heads * 128u;

    const device uint16_t* qkv_base = reinterpret_cast<const device uint16_t*>(args.qkv_va);
    const device uint16_t* a_base = reinterpret_cast<const device uint16_t*>(args.a_va);
    const device uint16_t* b_base = reinterpret_cast<const device uint16_t*>(args.b_va);
    const device float* a_log_p = reinterpret_cast<const device float*>(args.a_log_va);
    const device uint16_t* dt_bias_p = reinterpret_cast<const device uint16_t*>(args.dt_bias_va);
    device float* state_base = reinterpret_cast<device float*>(args.state_io_va) + uint64_t(hv) * 128u * 128u;
    device float* y_raw_base = reinterpret_cast<device float*>(args.y_raw_va);

    const float neg_exp_a_log = -exp(a_log_p[hv]);
    const float dt_b = hix2_h_bits2f(dt_bias_p[hv]);

    // Each wave owns `rows_per_wave = 128 / (n_jblk * 4)` state rows (up to 4).
    const uint total_waves = n_jblk * 4u;
    const uint j_base = j_blk * 4u + wave;
    float4 s_reg[4];
    uint n_owned = 0u;
    for (uint j = j_base; j < 128u && n_owned < 4u; j += total_waves) {
        s_reg[n_owned++] = *(reinterpret_cast<device const float4*>(state_base + uint64_t(j) * 128u) + lane);
    }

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
        threadgroup_barrier(mem_flags::mem_threadgroup);
        const device uint16_t* v_row = qkv_row + v_off + hv * 128u;
        device float* y_row = y_raw_base + uint64_t(t) * y_stride + hv * 128u;

        for (uint r = 0u; r < n_owned; ++r) {
            const uint j = j_base + r * total_waves;
            float4 s4 = s_reg[r] * decay;
            const float v_pred = simd_sum(dot(s4, k4));
            const float delta = beta * (hix2_h_bits2f(v_row[j]) - v_pred);
            s4 = fma(float4(delta), k4, s4);
            s_reg[r] = s4;
            const float yj = simd_sum(dot(s4, q4));
            if (lane == 0u) y_row[j] = yj;
        }
    }

    if (args.update_state != 0u) {
        for (uint r = 0u; r < n_owned; ++r) {
            const uint j = j_base + r * total_waves;
            *(reinterpret_cast<device float4*>(state_base + uint64_t(j) * 128u) + lane) = s_reg[r];
        }
    }
}

struct Hix2Qwen4GdnRecurrenceBatchedArgs {
    uint64_t qkv_va;
    uint64_t a_va;
    uint64_t b_va;
    uint64_t a_log_va;
    uint64_t dt_bias_va;
    uint64_t y_raw_va;
    uint64_t state_io_vas[4];
    uint32_t tok_offs[4];
    uint32_t m_tokens[4];
    uint32_t batch_count;
    uint32_t num_k_heads;
    uint32_t num_v_heads;
    uint32_t head_dim;
    uint32_t update_state;
    float eps;
    float q_scale;
    uint32_t pad;
};
static_assert(sizeof(Hix2Qwen4GdnRecurrenceBatchedArgs) == 144, "Hix2Qwen4GdnRecurrenceBatchedArgs size");

// Batched register-resident GDN recurrence for concurrent decode (c=2..4/launch).
// Grid: (num_v_heads, n_jblk, batch_count), Block: (128, 1, 1).
kernel void hix2_qwen4_gdn_rec_reg_batched_f32(
    constant Hix2Qwen4GdnRecurrenceBatchedArgs& args [[buffer(0)]],
    uint3 grid_dim [[threadgroups_per_grid]],
    uint3 bg [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]]) {
    threadgroup float s_q[128];
    threadgroup float s_k[128];
    threadgroup float s_red[8];
    uint64_t st_vas[4];
    uint32_t toffs[4];
    uint32_t mtoks[4];
    #pragma unroll
    for (uint i = 0u; i < 4u; ++i) {
        st_vas[i] = args.state_io_vas[i];
        toffs[i] = args.tok_offs[i];
        mtoks[i] = args.m_tokens[i];
    }
    hix2_metal::kir_metal_gdn_rec_reg_d128_batch(
        args.qkv_va, args.a_va, args.b_va, args.a_log_va, args.dt_bias_va, args.y_raw_va,
        st_vas, toffs, mtoks,
        args.batch_count, args.num_k_heads, args.num_v_heads, args.head_dim,
        args.update_state, args.eps, args.q_scale,
        grid_dim, bg, tid, s_q, s_k, s_red);
}

// -----------------------------------------------------------------------------
// 3a. Single-token fused GDN recurrence + norm_gate + FWHT-128 + blk128 int8 quant
//     Delegates to hix2_metal::kir_metal_gdn_rec_norm_fwht_i8_blk128_m1 (block=512).
// -----------------------------------------------------------------------------
struct Hix2Qwen4GdnRecNormFwhtM1Args {
    uint64_t qkv_va;
    uint64_t a_va;
    uint64_t b_va;
    uint64_t a_log_va;
    uint64_t dt_bias_va;
    uint64_t state_read_va;
    uint64_t state_write_va;
    uint64_t z_va;
    uint64_t norm_w_va;
    uint64_t fitq_sign_in_va;
    uint64_t out_i8_va;
    uint64_t out_sc_va;
    uint64_t out_sum_va;
    uint32_t num_k_heads;
    uint32_t num_v_heads;
    uint32_t output_gate_silu;
    float eps;
    float q_scale;
    uint32_t pad[3];
};

kernel void hix2_qwen4_gdn_rec_norm_fwht_i8_blk128_m1(
    constant Hix2Qwen4GdnRecNormFwhtM1Args& args [[buffer(0)]],
    uint3 bg [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]]) {
    threadgroup float s_q[128];
    threadgroup float s_k[128];
    threadgroup float s_y[128];
    threadgroup float s_red[8];
    hix2_metal::kir_metal_gdn_rec_norm_fwht_i8_blk128_m1(
        args.qkv_va, args.a_va, args.b_va, args.a_log_va, args.dt_bias_va,
        args.state_read_va, args.state_write_va, args.z_va, args.norm_w_va,
        args.fitq_sign_in_va, args.out_i8_va, args.out_sc_va, args.out_sum_va,
        args.num_k_heads, args.num_v_heads, args.output_gate_silu,
        args.eps, args.q_scale, bg, tid, s_q, s_k, s_y, s_red);
}

// -----------------------------------------------------------------------------
// 3b. Metal 4 NAX Chunkwise WY GDN Prefill (BT=32, D=128)
//     Reuses Hix2Qwen4GdnChunkPrepArgs / Hix2Qwen4GdnChunkScanArgs and
//     carveGdnChunkScratch (zero new ABI structs, zero extra allocations).
//     Compact layout inside carveGdnChunkScratch elem_bytes = h_v * M * 128 * 4:
//       w_out_va      : half  [h_v, M, 128]
//       uv_out_va     : float [h_v, M, 128]
//       kend_out_va   : half  [h_v, M, 128]
//       qeff_out_va   : half  [h_v, M, 128]
//       ointra_out_va : half  [h_v, num_chunks, 32, 32] (P_causal)
//       decay_out_va  : float [h_v, num_chunks]         (decay_end)
// -----------------------------------------------------------------------------

// Grid: (num_v_heads, num_chunks, 1), Threadgroup: (256, 1, 1)
kernel void hix2_qwen4_gdn_chunk_prep_nax_32_f32(
    constant Hix2Qwen4GdnChunkPrepArgs& args [[buffer(0)]],
    uint3 bg [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]]) {
    const uint hv = bg.x;
    const uint c_idx = bg.y;
    const uint M = args.m_tokens;
    const uint c_start = c_idx * 32u;
    if (hv >= args.num_v_heads || c_start >= M || args.head_dim != 128u || args.num_k_heads == 0u) return;

    const uint c_len = min(32u, M - c_start);
    const uint num_chunks = (M + 31u) >> 5;
    const uint wave = tid >> 5;
    const uint lane = tid & 31u;
    const uint hk = hv / (args.num_v_heads / args.num_k_heads);
    const uint k_off = args.num_k_heads * 128u;
    const uint v_off = 2u * k_off;
    const uint qkv_stride = v_off + args.num_v_heads * 128u;

    const device uint16_t* qkv_base = reinterpret_cast<const device uint16_t*>(args.qkv_va) + uint64_t(c_start) * qkv_stride;
    const device uint16_t* a_base = reinterpret_cast<const device uint16_t*>(args.a_va) + uint64_t(c_start) * args.num_v_heads;
    const device uint16_t* b_base = reinterpret_cast<const device uint16_t*>(args.b_va) + uint64_t(c_start) * args.num_v_heads;
    const float neg_exp_a_log = -exp(reinterpret_cast<const device float*>(args.a_log_va)[hv]);
    const float dt_b = hix2_h_bits2f(reinterpret_cast<const device uint16_t*>(args.dt_bias_va)[hv]);

    const uint64_t head_tok_off = uint64_t(hv) * M + c_start;
    device half* w_out = reinterpret_cast<device half*>(args.w_out_va) + head_tok_off * 128u;
    device float* uv_out = reinterpret_cast<device float*>(args.uv_out_va) + head_tok_off * 128u;
    device half* kend_out = reinterpret_cast<device half*>(args.kend_out_va) + head_tok_off * 128u;
    device half* qeff_out = reinterpret_cast<device half*>(args.qeff_out_va) + head_tok_off * 128u;
    device half* p_out = reinterpret_cast<device half*>(args.ointra_out_va) + (uint64_t(hv) * num_chunks + c_idx) * 1024u;
    device float* decay_out = reinterpret_cast<device float*>(args.decay_out_va) + uint64_t(hv) * num_chunks;

    threadgroup half tg_q[32 * 128];   // 8 KiB
    threadgroup half tg_k[32 * 128];   // 8 KiB
    threadgroup float tg_m[32 * 32];   // 4 KiB
    threadgroup float tg_t[32 * 32];   // 4 KiB
    threadgroup half tg_p[32 * 32];    // 2 KiB
    threadgroup float tg_g[32];
    threadgroup float tg_beta[32];
    threadgroup float tg_expg[32];

    // 1. Load & L2-normalize Q and K into tg_q / tg_k (half), and compute g/beta/prefix-sum in wave 0.
    for (uint t = wave; t < 32u; t += 8u) {
        const uint d0 = lane * 4u;
        float q0 = 0.0f, q1 = 0.0f, q2 = 0.0f, q3 = 0.0f;
        float k0 = 0.0f, k1 = 0.0f, k2 = 0.0f, k3 = 0.0f;
        if (t < c_len) {
            const device uint16_t* row = qkv_base + uint64_t(t) * qkv_stride;
            const uint2 qu = *reinterpret_cast<const device uint2*>(row + hk * 128u + d0);
            const uint2 ku = *reinterpret_cast<const device uint2*>(row + k_off + hk * 128u + d0);
            hix2_unpack_h2_word(qu.x, q0, q1); hix2_unpack_h2_word(qu.y, q2, q3);
            hix2_unpack_h2_word(ku.x, k0, k1); hix2_unpack_h2_word(ku.y, k2, k3);
            const float inv_q = rsqrt(simd_sum(q0*q0 + q1*q1 + q2*q2 + q3*q3) + args.eps) * args.q_scale;
            const float inv_k = rsqrt(simd_sum(k0*k0 + k1*k1 + k2*k2 + k3*k3) + args.eps);
            q0 *= inv_q; q1 *= inv_q; q2 *= inv_q; q3 *= inv_q;
            k0 *= inv_k; k1 *= inv_k; k2 *= inv_k; k3 *= inv_k;
        }
        *reinterpret_cast<threadgroup uint2*>(tg_q + t * 128u + d0) =
            uint2(as_type<uint>(half2(half(q0), half(q1))), as_type<uint>(half2(half(q2), half(q3))));
        *reinterpret_cast<threadgroup uint2*>(tg_k + t * 128u + d0) =
            uint2(as_type<uint>(half2(half(k0), half(k1))), as_type<uint>(half2(half(k2), half(k3))));
    }

    // 2. Compute g[t], beta[t], and inclusive prefix sum G[0..31] on wave 0 before barrier 1.
    if (wave == 0u) {
        float g_val = 0.0f;
        float b_val = 0.0f;
        if (lane < c_len) {
            const float av = hix2_h_bits2f(a_base[uint64_t(lane) * args.num_v_heads + hv]);
            const float bv = hix2_h_bits2f(b_base[uint64_t(lane) * args.num_v_heads + hv]);
            const float x_dt = av + dt_b;
            const float sp = (x_dt > 20.0f) ? x_dt : log(1.0f + exp(x_dt));
            g_val = neg_exp_a_log * sp;
            b_val = 1.0f / (1.0f + exp(-bv));
        }
        #pragma unroll
        for (int off = 1; off < 32; off <<= 1) {
            const float up = simd_shuffle_up(g_val, ushort(off));
            if (lane >= uint(off)) g_val += up;
        }
        const float eg = exp(min(g_val, 0.0f));
        tg_g[lane] = g_val;
        tg_beta[lane] = b_val;
        tg_expg[lane] = eg;
        if (lane == c_len - 1u) decay_out[c_idx] = eg;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const float g_end = tg_g[c_len - 1u];

#if HIX2_METAL_HAS_NAX
    // Metal 4 NAX fast path (2.42x faster on M5U, -19.4ms/chunk across 30 GDN layers):
    //   - Single SpecK128 op each for Q@K^T and K@K^T with direct in-register causal mask.
    //   - Exact FP32 block-recursive inversion of (I + A)^{-1} (4x 8x8 parallel in waves 0..3
    //     overlapped with V_beta/Q_eff/K_end/K_beta_g, then 16x16 & 32x32 Schur merges).
    //     Zero FP16 overflow even on adversarial all-ones A (unlike naive Neumann A^16).
    //   - Single SpecW128 op each for W = T@K_beta_g and U = T@V_beta with direct global stores.
    using SpecK128 = hix2_metal::KirMetalNaxTileSpec<32, 32, 128, 8, half, half, float, false, true, false, 1, 0>;
    using SpecW128 = hix2_metal::KirMetalNaxTileSpec<32, 128, 32, 8, half, half, float, false, false, false, 1, 0>;
    using TgMat = metal::tensor<threadgroup half, metal::dextents<int32_t, 2>, metal::tensor_inline>;
    SpecK128::op_type opK;
    SpecW128::op_type opW;
    auto cK = opK.get_destination_cooperative_tensor<SpecK128::tg_tensor_a, SpecK128::tg_tensor_b, float>();
    auto cW = opW.get_destination_cooperative_tensor<SpecW128::tg_tensor_a, SpecW128::tg_tensor_b, float>();
    TgMat tQ(tg_q, metal::dextents<int32_t, 2>(128, 32), metal::array<int32_t, 2>{1, 128});
    TgMat tK(tg_k, metal::dextents<int32_t, 2>(128, 32), metal::array<int32_t, 2>{1, 128});

    opK.run(tQ, tK, cK);
    const uint16_t capK = cK.get_capacity();
    #pragma unroll
    for (uint16_t i = 0u; i < capK; ++i) {
        if (!cK.is_valid_element(i)) continue;
        auto cd = cK.get_multidimensional_index(i);
        const uint r = uint(cd[1]), c = uint(cd[0]);
        p_out[r * 32u + c] = half((r >= c && r < c_len && c < c_len)
            ? (cK[i] * exp(min(tg_g[r] - tg_g[c], 0.0f)))
            : 0.0f);
    }

    opK.run(tK, tK, cK);
    #pragma unroll
    for (uint16_t i = 0u; i < capK; ++i) {
        if (!cK.is_valid_element(i)) continue;
        auto cd = cK.get_multidimensional_index(i);
        const uint r = uint(cd[1]), c = uint(cd[0]);
        const float av = (r > c && r < c_len && c < c_len)
            ? (tg_beta[r] * exp(min(tg_g[r] - tg_g[c], 0.0f)) * cK[i])
            : 0.0f;
        const float tv = (r == c && r < c_len) ? 1.0f : 0.0f;
        tg_m[r * 32u + c] = av;
        tg_t[r * 32u + c] = tv;
        tg_p[r * 32u + c] = half(tv);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // Waves 0..3 invert four 8x8 diagonal blocks in exact FP32 (zero cross-wave barriers);
    // waves 4..7 concurrently emit Q_eff/K_end, scale tg_k -> K_beta_g, and overwrite tg_q -> V_beta.
    if (tid < 128u) {
        const uint r0 = wave * 8u;
        #pragma unroll
        for (uint i = 1u; i < 8u; ++i) {
            if (lane < i && (r0 + i) < c_len) {
                float s = tg_m[(r0 + i) * 32u + (r0 + lane)];
                for (uint m = lane + 1u; m < i; ++m) {
                    s = fma(tg_m[(r0 + i) * 32u + (r0 + m)], tg_t[(r0 + m) * 32u + (r0 + lane)], s);
                }
                const float tv = -s;
                tg_t[(r0 + i) * 32u + (r0 + lane)] = tv;
                tg_p[(r0 + i) * 32u + (r0 + lane)] = half(tv);
            }
            simdgroup_barrier(mem_flags::mem_threadgroup);
        }
    } else {
        for (uint t = wave - 4u; t < 32u; t += 4u) {
            const uint d0 = lane * 4u;
            if (t < c_len) {
                const float qm = tg_expg[t];
                const float km = exp(min(g_end - tg_g[t], 0.0f));
                const float bgt = tg_beta[t] * qm;
                const uint2 qv = *reinterpret_cast<threadgroup const uint2*>(tg_q + t * 128u + d0);
                const uint2 kv = *reinterpret_cast<threadgroup const uint2*>(tg_k + t * 128u + d0);
                float q0, q1, q2, q3, k0, k1, k2, k3;
                hix2_unpack_h2_word(qv.x, q0, q1); hix2_unpack_h2_word(qv.y, q2, q3);
                hix2_unpack_h2_word(kv.x, k0, k1); hix2_unpack_h2_word(kv.y, k2, k3);
                *reinterpret_cast<device uint2*>(qeff_out + uint64_t(t) * 128u + d0) =
                    uint2(as_type<uint>(half2(half(q0 * qm), half(q1 * qm))), as_type<uint>(half2(half(q2 * qm), half(q3 * qm))));
                *reinterpret_cast<device uint2*>(kend_out + uint64_t(t) * 128u + d0) =
                    uint2(as_type<uint>(half2(half(k0 * km), half(k1 * km))), as_type<uint>(half2(half(k2 * km), half(k3 * km))));
                *reinterpret_cast<threadgroup uint2*>(tg_k + t * 128u + d0) =
                    uint2(as_type<uint>(half2(half(k0 * bgt), half(k1 * bgt))), as_type<uint>(half2(half(k2 * bgt), half(k3 * bgt))));
                const uint2 vu = *reinterpret_cast<const device uint2*>(qkv_base + uint64_t(t) * qkv_stride + v_off + hv * 128u + d0);
                float v0, v1, v2, v3;
                hix2_unpack_h2_word(vu.x, v0, v1); hix2_unpack_h2_word(vu.y, v2, v3);
                const float bt = tg_beta[t];
                *reinterpret_cast<threadgroup uint2*>(tg_q + t * 128u + d0) =
                    uint2(as_type<uint>(half2(half(v0 * bt), half(v1 * bt))), as_type<uint>(half2(half(v2 * bt), half(v3 * bt))));
            } else {
                *reinterpret_cast<threadgroup uint2*>(tg_k + t * 128u + d0) = uint2(0u);
                *reinterpret_cast<threadgroup uint2*>(tg_q + t * 128u + d0) = uint2(0u);
            }
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // Merge two 16x16 off-diagonal 8x8 blocks: T_10 = -T_11 @ (A_10 @ T_00).
    if (tid < 128u) {
        const uint p = tid >> 6, li = tid & 63u, lr = li >> 3, lc = li & 7u;
        const uint r0 = p * 16u + 8u, c0 = p * 16u;
        float z = 0.0f;
        #pragma unroll
        for (uint k = 0u; k < 8u; ++k) {
            if (k >= lc) z = fma(tg_m[(r0 + lr) * 32u + (c0 + k)], tg_t[(c0 + k) * 32u + (c0 + lc)], z);
        }
        simdgroup_barrier(mem_flags::mem_threadgroup);
        tg_m[(r0 + lr) * 32u + (c0 + lc)] = z;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid < 128u) {
        const uint p = tid >> 6, li = tid & 63u, lr = li >> 3, lc = li & 7u;
        const uint r0 = p * 16u + 8u, c0 = p * 16u;
        float t10 = 0.0f;
        #pragma unroll
        for (uint k = 0u; k < 8u; ++k) {
            if (k <= lr) t10 = fma(tg_t[(r0 + lr) * 32u + (r0 + k)], tg_m[(r0 + k) * 32u + (c0 + lc)], t10);
        }
        const float tv = ((r0 + lr) < c_len && (c0 + lc) < c_len) ? -t10 : 0.0f;
        tg_t[(r0 + lr) * 32u + (c0 + lc)] = tv;
        tg_p[(r0 + lr) * 32u + (c0 + lc)] = half(tv);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // Merge 32x32 off-diagonal 16x16 block (all 256 threads, 1 element/thread).
    {
        const uint lr = tid >> 4, lc = tid & 15u, r = 16u + lr, c = lc;
        float z = 0.0f;
        #pragma unroll
        for (uint k = 0u; k < 16u; ++k) {
            if (k >= lc) z = fma(tg_m[r * 32u + k], tg_t[k * 32u + c], z);
        }
        simdgroup_barrier(mem_flags::mem_threadgroup);
        tg_m[r * 32u + c] = z;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    {
        const uint lr = tid >> 4, lc = tid & 15u, r = 16u + lr, c = lc;
        float t10 = 0.0f;
        #pragma unroll
        for (uint k = 0u; k < 16u; ++k) {
            if (k <= lr) t10 = fma(tg_t[r * 32u + (16u + k)], tg_m[(16u + k) * 32u + c], t10);
        }
        tg_p[r * 32u + c] = half((r < c_len && c < c_len) ? -t10 : 0.0f);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    TgMat tT(tg_p, metal::dextents<int32_t, 2>(32, 32), metal::array<int32_t, 2>{1, 32});
    TgMat tKb(tg_k, metal::dextents<int32_t, 2>(128, 32), metal::array<int32_t, 2>{1, 128});
    TgMat tVb(tg_q, metal::dextents<int32_t, 2>(128, 32), metal::array<int32_t, 2>{1, 128});
    const uint16_t capW = cW.get_capacity();
    opW.run(tT, tKb, cW);
    #pragma unroll
    for (uint16_t i = 0u; i < capW; ++i) {
        if (!cW.is_valid_element(i)) continue;
        auto cd = cW.get_multidimensional_index(i);
        const uint r = uint(cd[1]), c = uint(cd[0]);
        if (r < c_len) w_out[uint64_t(r) * 128u + c] = half(cW[i]);
    }
    opW.run(tT, tVb, cW);
    #pragma unroll
    for (uint16_t i = 0u; i < capW; ++i) {
        if (!cW.is_valid_element(i)) continue;
        auto cd = cW.get_multidimensional_index(i);
        const uint r = uint(cd[1]), c = uint(cd[0]);
        if (r < c_len) uv_out[uint64_t(r) * 128u + c] = cW[i];
    }
#else
    // 3. Write Q_eff = exp(G) * Q and K_end = exp(g_end - G) * K (half).
    for (uint t = wave; t < c_len; t += 8u) {
        const float q_mult = tg_expg[t];
        const float k_mult = exp(min(g_end - tg_g[t], 0.0f));
        const uint d0 = lane * 4u;
        #pragma unroll
        for (uint e = 0u; e < 4u; ++e) {
            qeff_out[uint64_t(t) * 128u + d0 + e] = half(float(tg_q[t * 128u + d0 + e]) * q_mult);
            kend_out[uint64_t(t) * 128u + d0 + e] = half(float(tg_k[t * 128u + d0 + e]) * k_mult);
        }
    }

    for (uint idx = tid; idx < 1024u; idx += 256u) {
        const uint r = idx >> 5, c = idx & 31u;
        float pq = 0.0f, kk = 0.0f;
        if (r < c_len && c < c_len) {
            if (r >= c) {
                for (uint d = 0u; d < 128u; ++d) pq = fma(float(tg_q[r * 128u + d]), float(tg_k[c * 128u + d]), pq);
                pq *= exp(min(tg_g[r] - tg_g[c], 0.0f));
            }
            if (r > c) {
                for (uint d = 0u; d < 128u; ++d) kk = fma(float(tg_k[r * 128u + d]), float(tg_k[c * 128u + d]), kk);
            }
        }
        p_out[idx] = half(pq);
        tg_m[idx] = kk;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // 5. Form strictly lower triangular A in tg_m, initialize T = I in tg_t.
    for (uint idx = tid; idx < 1024u; idx += 256u) {
        const uint r = idx >> 5, c = idx & 31u;
        tg_m[idx] = (r > c && r < c_len && c < c_len)
            ? (tg_beta[r] * exp(min(tg_g[r] - tg_g[c], 0.0f)) * tg_m[idx])
            : 0.0f;
        tg_t[idx] = (r == c && r < c_len) ? 1.0f : 0.0f;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // 6. Exact forward substitution: T = (I + A)^{-1}.
    for (uint i = 1u; i < c_len; ++i) {
        if (tid < i) {
            float s = tg_m[i * 32u + tid];
            for (uint m = tid + 1u; m < i; ++m) {
                s = fma(tg_m[i * 32u + m], tg_t[m * 32u + tid], s);
            }
            tg_t[i * 32u + tid] = -s;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    // 7. Scale tg_k in-place by beta * exp(G) and write W = T @ K_beta_g (half).
    for (uint t = wave; t < 32u; t += 8u) {
        const float s = (t < c_len) ? (tg_beta[t] * tg_expg[t]) : 0.0f;
        const uint d0 = lane * 4u;
        #pragma unroll
        for (uint e = 0u; e < 4u; ++e) tg_k[t * 128u + d0 + e] = half(float(tg_k[t * 128u + d0 + e]) * s);
    }
    for (uint idx = tid; idx < 1024u; idx += 256u) tg_p[idx] = half(tg_t[idx]);
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (uint idx = tid; idx < 1024u; idx += 256u) {
        const uint r = idx >> 5, c_base = (idx & 31u) * 4u;
        if (r < c_len) {
            for (uint e = 0u; e < 4u; ++e) {
                const uint d = c_base + e;
                float s = 0.0f;
                for (uint j = 0u; j <= r; ++j) s = fma(tg_t[r * 32u + j], float(tg_k[j * 128u + d]), s);
                w_out[uint64_t(r) * 128u + d] = half(s);
            }
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // 8. Load beta * V into tg_k (half) and write U = T @ V_beta (float).
    for (uint t = wave; t < 32u; t += 8u) {
        const uint d0 = lane * 4u;
        const float b_t = (t < c_len) ? tg_beta[t] : 0.0f;
        float v0 = 0.0f, v1 = 0.0f, v2 = 0.0f, v3 = 0.0f;
        if (t < c_len) {
            const device uint2* vp = reinterpret_cast<const device uint2*>(qkv_base + uint64_t(t) * qkv_stride + v_off + hv * 128u + d0);
            const uint2 vu = vp[0];
            hix2_unpack_h2_word(vu.x, v0, v1); hix2_unpack_h2_word(vu.y, v2, v3);
            v0 *= b_t; v1 *= b_t; v2 *= b_t; v3 *= b_t;
        }
        tg_k[t * 128u + d0 + 0u] = half(v0); tg_k[t * 128u + d0 + 1u] = half(v1);
        tg_k[t * 128u + d0 + 2u] = half(v2); tg_k[t * 128u + d0 + 3u] = half(v3);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (uint idx = tid; idx < 1024u; idx += 256u) {
        const uint r = idx >> 5, c_base = (idx & 31u) * 4u;
        if (r < c_len) {
            for (uint e = 0u; e < 4u; ++e) {
                const uint d = c_base + e;
                float s = 0.0f;
                for (uint j = 0u; j <= r; ++j) s = fma(tg_t[r * 32u + j], float(tg_k[j * 128u + d]), s);
                uv_out[uint64_t(r) * 128u + d] = s;
            }
        }
    }
#endif
}

// Grid: (num_v_heads, 4, 1), Threadgroup: (256, 1, 1)
// Keeps state S[v0..v0+31, 0..127] resident in 16 KiB threadgroup memory across all chunks.
// Peak TG: tg_s(16K) + tg_a(4K) + tg_sh(4K) + tg_vn(2K) + tg_c(4K) = 30 KiB <= 32 KiB.
kernel void hix2_qwen4_gdn_chunk_scan_nax_32_f32(
    constant Hix2Qwen4GdnChunkScanArgs& args [[buffer(0)]],
    uint3 bg [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]]) {
    const uint hv = bg.x;
    const uint v_tile = bg.y;
    const uint M = args.m_tokens;
    if (hv >= args.num_v_heads || v_tile >= 4u || args.head_dim != 128u || M == 0u) return;

    const uint v0 = v_tile * 32u;
    const uint num_chunks = (M + 31u) >> 5;
    device float* state_base = reinterpret_cast<device float*>(args.state_io_va) + (uint64_t(hv) * 128u + v0) * 128u;
    const device half* w_head = reinterpret_cast<const device half*>(args.w_va) + uint64_t(hv) * M * 128u;
    const device float* uv_head = reinterpret_cast<const device float*>(args.uv_va) + uint64_t(hv) * M * 128u;
    const device half* kend_head = reinterpret_cast<const device half*>(args.kend_va) + uint64_t(hv) * M * 128u;
    const device half* qeff_head = reinterpret_cast<const device half*>(args.qeff_va) + uint64_t(hv) * M * 128u;
    const device half* p_head = reinterpret_cast<const device half*>(args.ointra_va) + uint64_t(hv) * num_chunks * 1024u;
    const device float* decay_head = reinterpret_cast<const device float*>(args.decay_va) + uint64_t(hv) * num_chunks;
    device float* y_raw_base = reinterpret_cast<device float*>(args.y_raw_va);
    const uint y_stride = args.num_v_heads * 128u;

    threadgroup half tg_vn[32 * 32];    // 2 KiB  (v_new)
#if HIX2_METAL_HAS_NAX
    // Keep FP32 state S[32,128] in s_reg[16] and only half(S) in tg_sh (10 KiB total TG vs 30 KiB,
    // 1.692x faster on M5U, bit-exact maxdy=0.00e+00 maxds=0.00e+00).
    threadgroup half tg_sh[32 * 128];   // 8 KiB  (cached half(S))

    using SpecK128 = hix2_metal::KirMetalNaxTileSpec<32, 32, 128, 8, half, half, float, false, true, true, 1, 0>;
    using SpecP32 = hix2_metal::KirMetalNaxTileSpec<32, 32, 32, 8, half, half, float, false, false, true, 1, 0>;
    using SpecUpd128 = hix2_metal::KirMetalNaxTileSpec<32, 128, 32, 8, half, half, float, true, false, false, 1, 0>;
    using TgMat = metal::tensor<threadgroup half, metal::dextents<int32_t, 2>, metal::tensor_inline>;
    using DevMat = metal::tensor<device half, metal::dextents<int32_t, 2>, metal::tensor_inline>;
    using DevMatF32 = metal::tensor<device float, metal::dextents<int32_t, 2>, metal::tensor_inline>;
    SpecK128::op_type op_k128;
    SpecP32::op_type op_p32;
    SpecUpd128::op_type op_upd;
    auto c_acc = op_k128.get_destination_cooperative_tensor<DevMat, TgMat, float>();
    auto c_upd = op_upd.get_destination_cooperative_tensor<TgMat, DevMat, float>();
    constexpr uint CAP_A = 8u;
    constexpr uint CAP_U = 16u;
    uint16_t ar[CAP_A], ac[CAP_A], ur[CAP_U], uc[CAP_U];
    float s_reg[CAP_U];
    const bool dev_direct_ok = (M & 31u) == 0u;
    if (dev_direct_ok) {
        #pragma unroll
        for (uint16_t i = 0u; i < CAP_A; ++i) {
            if (i < c_acc.get_capacity() && c_acc.is_valid_element(i)) {
                auto cd = c_acc.get_multidimensional_index(i);
                ar[i] = uint16_t(cd[1]);
                ac[i] = uint16_t(cd[0]);
            } else {
                ar[i] = 0u;
                ac[i] = 0u;
            }
        }
        #pragma unroll
        for (uint16_t i = 0u; i < CAP_U; ++i) {
            if (i < c_upd.get_capacity() && c_upd.is_valid_element(i)) {
                auto cd = c_upd.get_multidimensional_index(i);
                ur[i] = uint16_t(cd[1]);
                uc[i] = uint16_t(cd[0]);
                const float v = state_base[uint64_t(cd[1]) * 128u + uint64_t(cd[0])];
                s_reg[i] = v;
                tg_sh[uint32_t(cd[1]) * 128u + uint32_t(cd[0])] = half(v);
            } else {
                ur[i] = 0u;
                uc[i] = 0u;
                s_reg[i] = 0.0f;
            }
        }
    } else {
        #pragma unroll
        for (uint e = 0u; e < 16u; ++e) {
            const uint idx = tid + e * 256u;
            const uint r = idx >> 7, c = idx & 127u;
            s_reg[e] = state_base[uint64_t(r) * 128u + c];
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    TgMat tSh(tg_sh, metal::dextents<int32_t, 2>(128, 32), metal::array<int32_t, 2>{1, 128});
    TgMat tVn(tg_vn, metal::dextents<int32_t, 2>(32, 32), metal::array<int32_t, 2>{1, 32});
#else
    threadgroup float tg_s[32 * 128];   // 16 KiB (state S[v0..v0+31, 0..127] in FP32)
    // Load initial state S[32, 128] into TG (4096 floats = 1024 float4).
    for (uint idx = tid; idx < 1024u; idx += 256u) {
        const uint r = idx >> 5, c4 = idx & 31u;
        const float4 v = *reinterpret_cast<const device float4*>(state_base + uint64_t(r) * 128u + c4 * 4u);
        *reinterpret_cast<threadgroup float4*>(&tg_s[r * 128u + c4 * 4u]) = v;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
#endif

    for (uint c_idx = 0u; c_idx < num_chunks; ++c_idx) {
        const uint c_start = c_idx * 32u;
        const uint c_len = min(32u, M - c_start);
        const float decay_end = decay_head[c_idx];

#if HIX2_METAL_HAS_NAX
        if (dev_direct_ok) {
            // 1. v_new[32, 32] = U[32, v0..v0+31] - W[32, 128] @ S[32, 128]^T (direct regs -> tg_vn)
            #pragma unroll
            for (uint16_t i = 0u; i < CAP_A; ++i) {
                if (i < c_acc.get_capacity() && c_acc.is_valid_element(i)) c_acc[i] = 0.0f;
            }
            DevMat dW(const_cast<device half*>(w_head + uint64_t(c_start) * 128u), metal::dextents<int32_t, 2>(128, 32), metal::array<int32_t, 2>{1, 128});
            op_k128.run(dW, tSh, c_acc);
            #pragma unroll
            for (uint16_t i = 0u; i < CAP_A; ++i) {
                if (i < c_acc.get_capacity() && c_acc.is_valid_element(i)) {
                    tg_vn[uint32_t(ar[i]) * 32u + ac[i]] = half(uv_head[uint64_t(c_start + ar[i]) * 128u + v0 + ac[i]] - c_acc[i]);
                }
            }
            #pragma unroll
            for (uint16_t i = 0u; i < CAP_A; ++i) {
                if (i < c_acc.get_capacity() && c_acc.is_valid_element(i)) c_acc[i] = 0.0f;
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);

            // 2. Y[32, 32] = Q_eff[32, 128] @ S[32, 128]^T + P_causal[32, 32] @ v_new[32, 32] (direct store to dY)
            DevMat dQ(const_cast<device half*>(qeff_head + uint64_t(c_start) * 128u), metal::dextents<int32_t, 2>(128, 32), metal::array<int32_t, 2>{1, 128});
            op_k128.run(dQ, tSh, c_acc);
            DevMat dP(const_cast<device half*>(p_head + uint64_t(c_idx) * 1024u), metal::dextents<int32_t, 2>(32, 32), metal::array<int32_t, 2>{1, 32});
            op_p32.run(dP, tVn, c_acc);
            DevMatF32 dY(y_raw_base + uint64_t(c_start) * y_stride + hv * 128u + v0, metal::dextents<int32_t, 2>(32, 32), metal::array<int32_t, 2>{1, int32_t(y_stride)});
            c_acc.store(dY);

            // 3. S[32, 128] = decay_end * S[32, 128] + v_new^T @ K_end[32, 128] (single 32x128x32 NAX update -> s_reg)
            DevMat dKe(const_cast<device half*>(kend_head + uint64_t(c_start) * 128u), metal::dextents<int32_t, 2>(128, 32), metal::array<int32_t, 2>{1, 128});
            op_upd.run(tVn, dKe, c_upd);
            threadgroup_barrier(mem_flags::mem_threadgroup);
            #pragma unroll
            for (uint16_t i = 0u; i < CAP_U; ++i) {
                if (i >= c_upd.get_capacity() || !c_upd.is_valid_element(i)) continue;
                const float s = fma(s_reg[i], decay_end, c_upd[i]);
                s_reg[i] = s;
                tg_sh[uint32_t(ur[i]) * 128u + uc[i]] = half(s);
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        } else {
            // Exact FP32 scalar tail fallback (executes only when M is not a multiple of 32).
            // Reuses tg_sh (8 KiB) as float tg_sf[16 * 128] in two row halves to keep 10 KiB peak TG.
            threadgroup float* tg_sf = reinterpret_cast<threadgroup float*>(tg_sh);
            for (uint ch = 0u; ch < 2u; ++ch) {
                const uint r_lo = ch * 16u;
                const uint r_hi = r_lo + 16u;
                #pragma unroll
                for (uint e = 0u; e < 16u; ++e) {
                    const uint idx = tid + e * 256u;
                    const uint r = idx >> 7;
                    if (r >= r_lo && r < r_hi) tg_sf[idx - r_lo * 128u] = s_reg[e];
                }
                threadgroup_barrier(mem_flags::mem_threadgroup);
                for (uint idx = tid; idx < 512u; idx += 256u) {
                    const uint r = idx >> 4, cl = idx & 15u, c = r_lo + cl;
                    float vn = 0.0f;
                    if (r < c_len) {
                        float ws = 0.0f;
                        for (uint k = 0u; k < 128u; ++k) ws = fma(float(w_head[uint64_t(c_start + r) * 128u + k]), tg_sf[cl * 128u + k], ws);
                        vn = uv_head[uint64_t(c_start + r) * 128u + v0 + c] - ws;
                    }
                    tg_vn[r * 32u + c] = half(vn);
                }
                threadgroup_barrier(mem_flags::mem_threadgroup);
            }
            for (uint ch = 0u; ch < 2u; ++ch) {
                const uint r_lo = ch * 16u;
                const uint r_hi = r_lo + 16u;
                #pragma unroll
                for (uint e = 0u; e < 16u; ++e) {
                    const uint idx = tid + e * 256u;
                    const uint r = idx >> 7;
                    if (r >= r_lo && r < r_hi) tg_sf[idx - r_lo * 128u] = s_reg[e];
                }
                threadgroup_barrier(mem_flags::mem_threadgroup);
                for (uint idx = tid; idx < 512u; idx += 256u) {
                    const uint r = idx >> 4, cl = idx & 15u, c = r_lo + cl;
                    if (r < c_len) {
                        float yv = 0.0f;
                        for (uint k = 0u; k < 128u; ++k) yv = fma(float(qeff_head[uint64_t(c_start + r) * 128u + k]), tg_sf[cl * 128u + k], yv);
                        for (uint j = 0u; j <= r; ++j) yv = fma(float(p_head[uint64_t(c_idx) * 1024u + r * 32u + j]), float(tg_vn[j * 32u + c]), yv);
                        y_raw_base[uint64_t(c_start + r) * y_stride + hv * 128u + v0 + c] = yv;
                    }
                }
                threadgroup_barrier(mem_flags::mem_threadgroup);
            }
            #pragma unroll
            for (uint e = 0u; e < 16u; ++e) {
                const uint idx = tid + e * 256u;
                const uint r = idx >> 7, k = idx & 127u;
                float upd = 0.0f;
                for (uint j = 0u; j < c_len; ++j) upd = fma(float(tg_vn[j * 32u + r]), float(kend_head[uint64_t(c_start + j) * 128u + k]), upd);
                s_reg[e] = fma(s_reg[e], decay_end, upd);
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
#else
        // Metal 3.2 exact fallback (same buffer layout).
        for (uint idx = tid; idx < 1024u; idx += 256u) {
            const uint r = idx >> 5, c = idx & 31u;
            float vn = 0.0f;
            if (r < c_len) {
                float ws = 0.0f;
                for (uint k = 0u; k < 128u; ++k) ws = fma(float(w_head[uint64_t(c_start + r) * 128u + k]), tg_s[c * 128u + k], ws);
                vn = uv_head[uint64_t(c_start + r) * 128u + v0 + c] - ws;
            }
            tg_vn[idx] = half(vn);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (uint idx = tid; idx < 1024u; idx += 256u) {
            const uint r = idx >> 5, c = idx & 31u;
            if (r < c_len) {
                float yv = 0.0f;
                for (uint k = 0u; k < 128u; ++k) yv = fma(float(qeff_head[uint64_t(c_start + r) * 128u + k]), tg_s[c * 128u + k], yv);
                for (uint j = 0u; j <= r; ++j) yv = fma(float(p_head[uint64_t(c_idx) * 1024u + r * 32u + j]), float(tg_vn[j * 32u + c]), yv);
                y_raw_base[uint64_t(c_start + r) * y_stride + hv * 128u + v0 + c] = yv;
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (uint idx = tid; idx < 4096u; idx += 256u) {
            const uint r = idx >> 7, k = idx & 127u;
            float upd = 0.0f;
            for (uint j = 0u; j < c_len; ++j) upd = fma(float(tg_vn[j * 32u + r]), float(kend_head[uint64_t(c_start + j) * 128u + k]), upd);
            tg_s[idx] = fma(tg_s[idx], decay_end, upd);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
#endif
    }

    if (args.update_state != 0u) {
#if HIX2_METAL_HAS_NAX
        if (dev_direct_ok) {
            #pragma unroll
            for (uint16_t i = 0u; i < CAP_U; ++i) {
                if (i < c_upd.get_capacity() && c_upd.is_valid_element(i)) {
                    state_base[uint64_t(ur[i]) * 128u + uc[i]] = s_reg[i];
                }
            }
        } else {
            #pragma unroll
            for (uint e = 0u; e < 16u; ++e) {
                const uint idx = tid + e * 256u;
                const uint r = idx >> 7, c = idx & 127u;
                state_base[uint64_t(r) * 128u + c] = s_reg[e];
            }
        }
#else
        for (uint idx = tid; idx < 1024u; idx += 256u) {
            const uint r = idx >> 5, c4 = idx & 31u;
            *reinterpret_cast<device float4*>(state_base + uint64_t(r) * 128u + c4 * 4u) =
                *reinterpret_cast<threadgroup const float4*>(&tg_s[r * 128u + c4 * 4u]);
        }
#endif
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

// Fused GDN RMSNorm(128) + gate(z) + pw_sign + FWHT-128 + int8 row quantization.
// Single-pass register-cached (rot_cache[4] covers num_v_heads <= 32 across 8 waves).
// Eliminates gdn_out DRAM round-trip and standalone v5_fwht_quant_i8 launch per GDN layer.
// Grid: (m_tokens, 1, 1), Threadgroup: (256, 1, 1)
kernel void hix2_qwen4_gdn_norm_gate_fwht_i8(
    constant Hix2Qwen4GdnNormGateFwhtArgs& args [[buffer(0)]],
    uint3 bg [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]]) {
    const uint t = bg.x;
    if (t >= args.m_tokens || args.head_dim != 128u || args.num_v_heads == 0u || args.num_v_heads > 32u) return;
    threadgroup float s_red[8];
    const uint wave = tid >> 5;
    const uint lane = tid & 31u;
    const uint h_v = args.num_v_heads;
    const uint64_t tok_off = uint64_t(t) * h_v * 128u;
    const device float* y_raw_t = reinterpret_cast<const device float*>(args.y_raw_va) + tok_off;
    const device uint16_t* z_t = reinterpret_cast<const device uint16_t*>(args.z_va) + tok_off;
    const device uint16_t* nw_p = reinterpret_cast<const device uint16_t*>(args.norm_w_va);
    const device uint16_t* ics = reinterpret_cast<const device uint16_t*>(args.inv_col_scale_va);
    const device uint32_t* sig = (args.fitq_sign_in_va != 0ull) ? reinterpret_cast<const device uint32_t*>(args.fitq_sign_in_va) : nullptr;
    device int8_t* out_i8_t = reinterpret_cast<device int8_t*>(args.out_i8_va) + tok_off;
    device float* out_sc = reinterpret_cast<device float*>(args.out_sc_va);
    device int32_t* out_sum = (args.out_sum_va != 0ull) ? reinterpret_cast<device int32_t*>(args.out_sum_va) : nullptr;
    const bool is_blk128 = (out_sum != nullptr);

    const uint2 nw_u2 = *reinterpret_cast<const device uint2*>(nw_p + lane * 4u);
    float nw0, nw1, nw2, nw3;
    hix2_unpack_h2_word(nw_u2.x, nw0, nw1);
    hix2_unpack_h2_word(nw_u2.y, nw2, nw3);
    const float fwht128_norm = 1.0f / sqrt(128.0f);

    float4 rot_cache[4];
    float local_am = 0.0f;
    uint hi = 0u;
    for (uint hv = wave; hv < h_v; hv += 8u) {
        const uint col0 = hv * 128u + lane * 4u;
        const float4 y4 = *reinterpret_cast<const device float4*>(y_raw_t + col0);
        const float sq = simd_sum(fma(y4.x, y4.x, fma(y4.y, y4.y, fma(y4.z, y4.z, y4.w * y4.w))));
        const float inv_rms = rsqrt(sq / 128.0f + args.eps);
        const uint2 z_u2 = *reinterpret_cast<const device uint2*>(z_t + col0);
        float z0, z1, z2, z3;
        hix2_unpack_h2_word(z_u2.x, z0, z1);
        hix2_unpack_h2_word(z_u2.y, z2, z3);
        const float s0 = 1.0f / (1.0f + exp(-z0));
        const float s1 = 1.0f / (1.0f + exp(-z1));
        const float s2 = 1.0f / (1.0f + exp(-z2));
        const float s3 = 1.0f / (1.0f + exp(-z3));
        const bool use_silu = (args.output_gate_type == HIX2_QWEN4_OUTPUT_GATE_SILU);
        float f0 = hix2_round_f16_f((y4.x * inv_rms) * nw0 * (use_silu ? (z0 * s0) : s0));
        float f1 = hix2_round_f16_f((y4.y * inv_rms) * nw1 * (use_silu ? (z1 * s1) : s1));
        float f2 = hix2_round_f16_f((y4.z * inv_rms) * nw2 * (use_silu ? (z2 * s2) : s2));
        float f3 = hix2_round_f16_f((y4.w * inv_rms) * nw3 * (use_silu ? (z3 * s3) : s3));
        if (is_blk128) {
            if (sig != nullptr) {
                const uint32_t sw = sig[col0 >> 5];
                const uint32_t b = col0 & 31u;
                if (((sw >> (b + 0u)) & 1u) != 0u) f0 = -f0;
                if (((sw >> (b + 1u)) & 1u) != 0u) f1 = -f1;
                if (((sw >> (b + 2u)) & 1u) != 0u) f2 = -f2;
                if (((sw >> (b + 3u)) & 1u) != 0u) f3 = -f3;
            }
            hix2_metal::kir_metal_fwht128_reg(lane, f0, f1, f2, f3);
            f0 *= fwht128_norm;
            f1 *= fwht128_norm;
            f2 *= fwht128_norm;
            f3 *= fwht128_norm;
            float h_am = fmax(fmax(fabs(f0), fabs(f1)), fmax(fabs(f2), fabs(f3)));
            h_am = hix2_metal::kir_metal_wave_max_f32(h_am);
            const float inv = (h_am > 0.0f) ? (127.0f / h_am) : 0.0f;
            const uint32_t q4 = hix2_metal::kir_metal_pack_i8x4(f0, f1, f2, f3, inv);
            *reinterpret_cast<device uint32_t*>(out_i8_t + col0) = q4;
            const int32_t sloc = hix2_metal::kir_metal_wave_sum_i32(hix2_dot_i8x4_s16(q4, 0x01010101u, 0));
            if (lane == 0u) {
                const uint64_t blk_idx = uint64_t(t) * h_v + hv;
                out_sc[blk_idx] = h_am * (1.0f / 127.0f);
                out_sum[blk_idx] = sloc;
            }
        } else {
            if (ics != nullptr) {
                const uint2 ic_u2 = *reinterpret_cast<const device uint2*>(ics + col0);
                float i0, i1, i2, i3;
                hix2_unpack_h2_word(ic_u2.x, i0, i1);
                hix2_unpack_h2_word(ic_u2.y, i2, i3);
                f0 *= i0; f1 *= i1; f2 *= i2; f3 *= i3;
            }
            const uint cbase = args.col_off + col0;
            f0 *= hix2_metal::kir_metal_pw_sign_f32(cbase + 0u, args.seed);
            f1 *= hix2_metal::kir_metal_pw_sign_f32(cbase + 1u, args.seed);
            f2 *= hix2_metal::kir_metal_pw_sign_f32(cbase + 2u, args.seed);
            f3 *= hix2_metal::kir_metal_pw_sign_f32(cbase + 3u, args.seed);
            hix2_metal::kir_metal_fwht128_reg(lane, f0, f1, f2, f3);
            const float4 rv = float4(f0 * fwht128_norm, f1 * fwht128_norm, f2 * fwht128_norm, f3 * fwht128_norm);
            rot_cache[hi++] = rv;
            local_am = fmax(local_am, fmax(fmax(fabs(rv.x), fabs(rv.y)), fmax(fabs(rv.z), fabs(rv.w))));
        }
    }
    if (is_blk128) return;

    const float tok_am = hix2_metal::kir_metal_block_max_f32<256>(local_am, tid, s_red);
    const float inv = (tok_am > 0.0f) ? (127.0f / tok_am) : 0.0f;
    if (tid == 0u) out_sc[t] = tok_am * (1.0f / 127.0f);

    hi = 0u;
    for (uint hv = wave; hv < h_v; hv += 8u) {
        const uint col0 = hv * 128u + lane * 4u;
        const float4 rv = rot_cache[hi++];
        *reinterpret_cast<device uint32_t*>(out_i8_t + col0) = hix2_metal::kir_metal_pack_i8x4(
            rv.x, rv.y, rv.z, rv.w, inv);
    }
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

template <bool IS_SPLIT>
static inline void q4_qsa_attn_flash_core(
    uint t,
    uint kh,
    uint sp,
    uint n_splits,
    uint pos_start,
    uint seq_len_total,
    uint num_q_heads,
    uint num_kv_heads,
    uint block_size,
    uint compress_ratio,
    uint max_sel_blocks,
    uint use_sparse,
    float attn_scale,
    uint kv_mode,
    uint64_t q_va,
    uint64_t gate_va,
    uint64_t kv_pool_va,
    uint64_t block_table_va,
    uint64_t sel_blocks_va,
    uint64_t sel_counts_va,
    uint64_t out_va,
    uint64_t partial_ml_va,
    uint64_t partial_acc_va,
    uint64_t kv_res_va,
    uint tid,
    threadgroup uint4* tg_scratch) {
    if (num_kv_heads == 0u || block_size == 0u || kv_mode != HIX2_KV_MODE_FP16) return;
    const bool is_bidir = (use_sparse & HIX2_QSA_ATTN_BIDIR_BIT) != 0u;
    const uint p = (is_bidir && seq_len_total > 0u) ? (seq_len_total - 1u) : (pos_start + t);
    const uint causal_end = min(p + 1u, seq_len_total);
    const bool is_sp = (use_sparse & HIX2_QSA_ATTN_SPARSE_BIT) != 0u;
    const uint R = compress_ratio;
    if (is_sp && (R == 0u || sel_blocks_va == 0ull || sel_counts_va == 0ull)) return;

    const uint n_sel = is_sp ? reinterpret_cast<const device uint32_t*>(sel_counts_va)[t] : 0u;
    const device uint32_t* sb = is_sp
        ? (reinterpret_cast<const device uint32_t*>(sel_blocks_va) + uint64_t(t) * max_sel_blocks)
        : nullptr;
    const uint sel_items = is_sp ? (n_sel * R) : 0u;
    const uint tail_start = is_sp ? (((p + 1u) / R) * R) : 0u;
    const uint tail_len = (is_sp && causal_end > tail_start) ? (causal_end - tail_start) : 0u;
    const uint total_items = is_sp ? (sel_items + tail_len) : causal_end;

    const uint gqa = num_q_heads / num_kv_heads;
    const uint wave = tid >> 5;   // 0..7
    const uint lane = tid & 31u;  // 0..31 -> 8 halfs (uint4) per lane = 256 elems!
    const device uint32_t* bt = reinterpret_cast<const device uint32_t*>(block_table_va);
    const device int32_t* kv_res = (kv_res_va != 0ull)
        ? reinterpret_cast<const device int32_t*>(kv_res_va)
        : nullptr;
    const uint64_t pool_stride = uint64_t(num_kv_heads) * block_size * 256u;
    const device uint16_t* kv_pool = reinterpret_cast<const device uint16_t*>(kv_pool_va);
    const float scale_log2 = attn_scale * HIX2_LOG2E;

#if HIX2_METAL_HAS_NAX
    // Metal 4 NAX GQA-8 FlashAttention fast path (BM=8 query heads, BN=32 KV positions, D=256).
    // Loads each K/V tile ONCE across all 8 query heads (8x less KV DRAM traffic), caches
    // (blk, slot) from K-load to skip duplicate page-table lookups on V-load, and executes
    // PV as 2x matmul2d(8,128,32) instead of 8x matmul2d(8,32,32) (16 -> 4 barriers/tile).
    // Peak threadgroup memory: tg_q(4K) + tg_kv(16K) + tg_s(4K) + tg_p(0.5K) + tg_meta(0.32K) = 24.8 KiB.
    if (gqa == 8u && total_items >= 1u) {
        threadgroup half* tg_q = reinterpret_cast<threadgroup half*>(tg_scratch);             // 8*256 half = 4 KiB
        threadgroup half* tg_kv = tg_q + 8 * 256;                                            // 32*256 half = 16 KiB
        threadgroup float* tg_s = reinterpret_cast<threadgroup float*>(tg_kv + 32 * 256);    // 8*128 float = 4 KiB
        threadgroup half* tg_p = reinterpret_cast<threadgroup half*>(tg_s + 8 * 128);        // 8*32 half = 0.5 KiB
        threadgroup uint8_t* tg_valid = reinterpret_cast<threadgroup uint8_t*>(tg_p + 8 * 32); // 32 B
        threadgroup float* tg_alpha = reinterpret_cast<threadgroup float*>(tg_valid + 32);   // 32 B
        threadgroup uint32_t* tg_blk = reinterpret_cast<threadgroup uint32_t*>(tg_alpha + 8); // 128 B
        threadgroup uint32_t* tg_slot = tg_blk + 32;                                         // 128 B

        // Cooperatively load Q[8, 256] (512 uint4 = 2 uint4/thread).
        const device uint4* q_u4 = reinterpret_cast<const device uint4*>(
            reinterpret_cast<const device uint16_t*>(q_va) + (uint64_t(t) * num_q_heads + kh * 8u) * 256u);
        #pragma unroll
        for (uint i = tid; i < 256u * 2u; i += 256u) {
            reinterpret_cast<threadgroup uint4*>(tg_q)[i] = q_u4[i];
        }

        using QkSpec = hix2_metal::KirMetalNaxTileSpec<8, 32, 64, 8, half, half, float, false, true, true, 1, 0>;
        using PvSpec = hix2_metal::KirMetalNaxTileSpec<8, 128, 32, 8, half, half, float, false, false, false, 1, 0>;
        using TgKvA = metal::tensor<threadgroup half, metal::dextents<int32_t, 2>, metal::tensor_inline>;
        QkSpec::op_type qk_op;
        PvSpec::op_type pv_op;
        auto qk_cT = qk_op.get_destination_cooperative_tensor<QkSpec::tg_tensor_a, QkSpec::tg_tensor_b, float>();
        auto pv_cT = pv_op.get_destination_cooperative_tensor<PvSpec::tg_tensor_a, PvSpec::tg_tensor_b, float>();

        float m_cur = -1.0e30f;
        float l_cur = 0.0f;
        float o_reg[8] = { 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f };

        const uint n_tiles = (total_items + 31u) >> 5;
        for (uint tile = sp; tile < n_tiles; tile += n_splits) {
            const uint base_idx = tile << 5;
            const uint tile_len = min(32u, total_items - base_idx);

            // Cooperatively load K[32, 256] (1024 uint4 = 4 uint4/thread) and cache (blk, slot).
            #pragma unroll
            for (uint j = 0u; j < 4u; ++j) {
                const uint r = wave + j * 8u;
                uint4 kv4 = uint4(0u);
                bool ok = false;
                uint32_t blk_c = 0u, slot_c = 0u;
                if (r < tile_len) {
                    const uint idx = base_idx + r;
                    uint kp = idx;
                    if (is_sp) {
                        if (idx < sel_items) {
                            const uint s_i = idx / R;
                            const uint u = idx - s_i * R;
                            kp = sb[s_i] * R + u;
                            ok = (kp <= p && kp < seq_len_total);
                        } else {
                            kp = tail_start + (idx - sel_items);
                            ok = (kp < seq_len_total);
                        }
                    } else {
                        ok = true;
                    }
                    if (ok) {
                        blk_c = bt[kp / block_size];
                        if (kv_res != nullptr) {
                            const int32_t mapped = kv_res[blk_c];
                            blk_c = (mapped >= 0) ? uint32_t(mapped) : 0u;
                        }
                        slot_c = kp % block_size;
                        const uint64_t kv_off = uint64_t(blk_c) * 2u * pool_stride +
                            (uint64_t(kh) * block_size + slot_c) * 256u + lane * 8u;
                        kv4 = *reinterpret_cast<const device uint4*>(kv_pool + kv_off);
                    }
                }
                reinterpret_cast<threadgroup uint4*>(tg_kv)[r * 32u + lane] = kv4;
                if (lane == 0u) {
                    tg_valid[r] = ok ? 1u : 0u;
                    tg_blk[r] = blk_c;
                    tg_slot[r] = slot_c;
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);

            // S[8, 32] = Q[8, 256] @ K[32, 256]^T via 4 NAX steps of K=64.
            QkSpec::zero_coop_tensor(qk_cT);
            #pragma unroll
            for (uint ks = 0u; ks < 4u; ++ks) {
                TgKvA tQ(tg_q + ks * 64u, metal::dextents<int32_t, 2>(64, 8), metal::array<int32_t, 2>{1, 256});
                TgKvA tK(tg_kv + ks * 64u, metal::dextents<int32_t, 2>(64, 32), metal::array<int32_t, 2>{1, 256});
                qk_op.run(tQ, tK, qk_cT);
            }
            QkSpec::store_tg(qk_cT, tg_s);
            threadgroup_barrier(mem_flags::mem_threadgroup);

            // Online softmax across the 32 KV positions (wave = qg in 0..7, lane = 0..31).
            const bool vld = (tg_valid[lane] != 0u);
            const float s_log2 = vld ? (tg_s[wave * 32u + lane] * scale_log2) : -1.0e30f;
            const float row_max = simd_max(s_log2);
            const bool any_valid = (row_max > -1.0e29f);
            float alpha = 1.0f;
            float p_w = 0.0f;
            if (any_valid) {
                const float m_new = max(m_cur, row_max);
                alpha = (m_cur > -1.0e29f) ? exp2(m_cur - m_new) : 0.0f;
                p_w = vld ? exp2(s_log2 - m_new) : 0.0f;
                l_cur = fma(l_cur, alpha, simd_sum(p_w));
                m_cur = m_new;
            }
            tg_p[wave * 32u + lane] = half(p_w);
            if (lane == 0u) tg_alpha[wave] = alpha;
            threadgroup_barrier(mem_flags::mem_threadgroup);

            // Overwrite tg_kv with V[32, 256] using cached (tg_blk, tg_slot) — zero bt/kv_res re-reads!
            #pragma unroll
            for (uint j = 0u; j < 4u; ++j) {
                const uint r = wave + j * 8u;
                uint4 vv4 = uint4(0u);
                if (tg_valid[r] != 0u) {
                    const uint64_t v_off = uint64_t(tg_blk[r]) * 2u * pool_stride +
                        (uint64_t(kh) * block_size + tg_slot[r]) * 256u + pool_stride + lane * 8u;
                    vv4 = *reinterpret_cast<const device uint4*>(kv_pool + v_off);
                }
                reinterpret_cast<threadgroup uint4*>(tg_kv)[r * 32u + lane] = vv4;
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);

            // PV[8, 256] = P[8, 32] @ V[32, 256] as 2 x NAX matmul2d(8, 128, 32) (4 barriers vs 16!).
            const float a_row = tg_alpha[wave];
            TgKvA tP(tg_p, metal::dextents<int32_t, 2>(32, 8), metal::array<int32_t, 2>{1, 32});
            #pragma unroll
            for (uint half_d = 0u; half_d < 2u; ++half_d) {
                TgKvA tV(tg_kv + half_d * 128u, metal::dextents<int32_t, 2>(128, 32), metal::array<int32_t, 2>{1, 256});
                pv_op.run(tP, tV, pv_cT);
                PvSpec::store_tg(pv_cT, tg_s);
                threadgroup_barrier(mem_flags::mem_threadgroup);
                #pragma unroll
                for (uint cs = 0u; cs < 4u; ++cs) {
                    const uint oi = half_d * 4u + cs;
                    o_reg[oi] = fma(o_reg[oi], a_row, tg_s[wave * 128u + cs * 32u + lane]);
                }
                threadgroup_barrier(mem_flags::mem_threadgroup);
            }
        }

        const uint qh = kh * 8u + wave;
        if (IS_SPLIT) {
            const uint64_t base_hs = (uint64_t(t) * num_q_heads + qh) * n_splits + sp;
            if (lane == 0u) {
                device float* ml_dst = reinterpret_cast<device float*>(partial_ml_va) + base_hs * 2u;
                ml_dst[0] = m_cur;
                ml_dst[1] = l_cur;
            }
            device float* acc_dst = reinterpret_cast<device float*>(partial_acc_va) + base_hs * 256u;
            #pragma unroll
            for (uint cs = 0u; cs < 8u; ++cs) acc_dst[cs * 32u + lane] = o_reg[cs];
        } else {
            const float inv_l = (l_cur > 0.0f) ? (1.0f / l_cur) : 0.0f;
            const uint64_t q_off = (uint64_t(t) * num_q_heads + qh) * 256u;
            const device uint16_t* g_row = reinterpret_cast<const device uint16_t*>(gate_va) + q_off;
            device uint16_t* o_row = reinterpret_cast<device uint16_t*>(out_va) + q_off;
            #pragma unroll
            for (uint cs = 0u; cs < 8u; ++cs) {
                const uint d = cs * 32u + lane;
                const float g = float(as_type<half>(g_row[d]));
                o_row[d] = hix2_f2h_bits((o_reg[cs] * inv_l) / (1.0f + exp(-g)));
            }
        }
        return;
    }
#else
    // GQA-8 cooperative tiled K/V path (Metal 3.2 fallback): loads each K/V tile of 16 ONCE
    // into threadgroup memory across all 8 query heads (8x less KV DRAM traffic!).
    if (gqa == 8u && total_items >= 1u) {
        threadgroup uint4* tg_k = tg_scratch;                                                // 16*32 uint4 = 8 KiB
        threadgroup uint4* tg_v = tg_scratch + 16 * 32;                                      // 16*32 uint4 = 8 KiB
        threadgroup uint8_t* tg_valid = reinterpret_cast<threadgroup uint8_t*>(tg_v + 16 * 32); // 16 B
        const uint qh = kh * 8u + wave;
        const uint64_t q_off = (uint64_t(t) * num_q_heads + qh) * 256u;
        const uint4 q_u4 = *reinterpret_cast<const device uint4*>(reinterpret_cast<const device uint16_t*>(q_va) + q_off + lane * 8u);
        const half2 qh0 = as_type<half2>(q_u4.x), qh1 = as_type<half2>(q_u4.y);
        const half2 qh2 = as_type<half2>(q_u4.z), qh3 = as_type<half2>(q_u4.w);
        const float q0 = float(qh0.x), q1 = float(qh0.y), q2 = float(qh1.x), q3 = float(qh1.y);
        const float q4 = float(qh2.x), q5 = float(qh2.y), q6 = float(qh3.x), q7 = float(qh3.y);

        float m_cur = -1.0e30f;
        float l_cur = 0.0f;
        float o0 = 0.0f, o1 = 0.0f, o2 = 0.0f, o3 = 0.0f;
        float o4 = 0.0f, o5 = 0.0f, o6 = 0.0f, o7 = 0.0f;

        const uint n_tiles = (total_items + 15u) >> 4;
        for (uint tile = sp; tile < n_tiles; tile += n_splits) {
            const uint base_idx = tile << 4;
            const uint tile_len = min(16u, total_items - base_idx);
            #pragma unroll
            for (uint j = 0u; j < 2u; ++j) {
                const uint r = wave + j * 8u;
                uint4 kv4 = uint4(0u), vv4 = uint4(0u);
                bool ok = false;
                if (r < tile_len) {
                    const uint idx = base_idx + r;
                    uint kp = idx;
                    if (is_sp) {
                        if (idx < sel_items) {
                            const uint s_i = idx / R;
                            const uint u = idx - s_i * R;
                            kp = sb[s_i] * R + u;
                            ok = (kp <= p && kp < seq_len_total);
                        } else {
                            kp = tail_start + (idx - sel_items);
                            ok = (kp < seq_len_total);
                        }
                    } else {
                        ok = true;
                    }
                    if (ok) {
                        uint32_t blk = bt[kp / block_size];
                        if (kv_res != nullptr) {
                            const int32_t mapped = kv_res[blk];
                            blk = (mapped >= 0) ? uint32_t(mapped) : 0u;
                        }
                        const uint32_t slot = kp % block_size;
                        const uint64_t kv_off = uint64_t(blk) * 2u * pool_stride +
                            (uint64_t(kh) * block_size + slot) * 256u + lane * 8u;
                        kv4 = *reinterpret_cast<const device uint4*>(kv_pool + kv_off);
                        vv4 = *reinterpret_cast<const device uint4*>(kv_pool + kv_off + pool_stride);
                    }
                }
                tg_k[r * 32u + lane] = kv4;
                tg_v[r * 32u + lane] = vv4;
                if (lane == 0u) tg_valid[r] = ok ? 1u : 0u;
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);

            for (uint r = 0u; r < tile_len; ++r) {
                if (tg_valid[r] == 0u) continue;
                const uint4 k_u4 = tg_k[r * 32u + lane];
                const uint4 v_u4 = tg_v[r * 32u + lane];
                const half2 kh0 = as_type<half2>(k_u4.x), kh1 = as_type<half2>(k_u4.y);
                const half2 kh2 = as_type<half2>(k_u4.z), kh3 = as_type<half2>(k_u4.w);
                float dot = fma(q0, float(kh0.x), fma(q1, float(kh0.y),
                            fma(q2, float(kh1.x), fma(q3, float(kh1.y),
                            fma(q4, float(kh2.x), fma(q5, float(kh2.y),
                            fma(q6, float(kh3.x), q7 * float(kh3.y))))))));
                const float dot_log2 = simd_sum(dot) * scale_log2;
                const float m_new = max(m_cur, dot_log2);
                const float alpha = (m_cur > -1.0e29f) ? exp2(m_cur - m_new) : 0.0f;
                const float p_w = exp2(dot_log2 - m_new);
                l_cur = fma(l_cur, alpha, p_w);
                const half2 vh0 = as_type<half2>(v_u4.x), vh1 = as_type<half2>(v_u4.y);
                const half2 vh2 = as_type<half2>(v_u4.z), vh3 = as_type<half2>(v_u4.w);
                o0 = fma(o0, alpha, p_w * float(vh0.x));
                o1 = fma(o1, alpha, p_w * float(vh0.y));
                o2 = fma(o2, alpha, p_w * float(vh1.x));
                o3 = fma(o3, alpha, p_w * float(vh1.y));
                o4 = fma(o4, alpha, p_w * float(vh2.x));
                o5 = fma(o5, alpha, p_w * float(vh2.y));
                o6 = fma(o6, alpha, p_w * float(vh3.x));
                o7 = fma(o7, alpha, p_w * float(vh3.y));
                m_cur = m_new;
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }

        if (IS_SPLIT) {
            const uint64_t base_hs = (uint64_t(t) * num_q_heads + qh) * n_splits + sp;
            if (lane == 0u) {
                device float* ml_dst = reinterpret_cast<device float*>(partial_ml_va) + base_hs * 2u;
                ml_dst[0] = m_cur;
                ml_dst[1] = l_cur;
            }
            device float4* acc_dst = reinterpret_cast<device float4*>(reinterpret_cast<device float*>(partial_acc_va) + base_hs * 256u + lane * 8u);
            acc_dst[0] = float4(o0, o1, o2, o3);
            acc_dst[1] = float4(o4, o5, o6, o7);
        } else {
            const float inv_l = (l_cur > 0.0f) ? (1.0f / l_cur) : 0.0f;
            const uint4 g_u4 = *reinterpret_cast<const device uint4*>(reinterpret_cast<const device uint16_t*>(gate_va) + q_off + lane * 8u);
            const half2 gh0 = as_type<half2>(g_u4.x), gh1 = as_type<half2>(g_u4.y);
            const half2 gh2 = as_type<half2>(g_u4.z), gh3 = as_type<half2>(g_u4.w);
            *reinterpret_cast<device uint4*>(reinterpret_cast<device uint16_t*>(out_va) + q_off + lane * 8u) = uint4(
                hix2_pack_h2_bits((o0 * inv_l) / (1.0f + exp(-float(gh0.x))), (o1 * inv_l) / (1.0f + exp(-float(gh0.y)))),
                hix2_pack_h2_bits((o2 * inv_l) / (1.0f + exp(-float(gh1.x))), (o3 * inv_l) / (1.0f + exp(-float(gh1.y)))),
                hix2_pack_h2_bits((o4 * inv_l) / (1.0f + exp(-float(gh2.x))), (o5 * inv_l) / (1.0f + exp(-float(gh2.y)))),
                hix2_pack_h2_bits((o6 * inv_l) / (1.0f + exp(-float(gh3.x))), (o7 * inv_l) / (1.0f + exp(-float(gh3.y)))));
        }
        return;
    }
#endif

    for (uint qg = wave; qg < gqa; qg += 8u) {
        const uint qh = kh * gqa + qg;
        const uint64_t q_off = (uint64_t(t) * num_q_heads + qh) * 256u;
        const uint4 q_u4 = *reinterpret_cast<const device uint4*>(reinterpret_cast<const device uint16_t*>(q_va) + q_off + lane * 8u);
        const half2 qh0 = as_type<half2>(q_u4.x);
        const half2 qh1 = as_type<half2>(q_u4.y);
        const half2 qh2 = as_type<half2>(q_u4.z);
        const half2 qh3 = as_type<half2>(q_u4.w);
        const float q0 = float(qh0.x), q1 = float(qh0.y), q2 = float(qh1.x), q3 = float(qh1.y);
        const float q4 = float(qh2.x), q5 = float(qh2.y), q6 = float(qh3.x), q7 = float(qh3.y);

        float m_cur = -1.0e30f;
        float l_cur = 0.0f;
        float o0 = 0.0f, o1 = 0.0f, o2 = 0.0f, o3 = 0.0f;
        float o4 = 0.0f, o5 = 0.0f, o6 = 0.0f, o7 = 0.0f;

        for (uint idx = sp; idx < total_items; idx += n_splits) {
            uint kp = idx;
            if (is_sp) {
                if (idx < sel_items) {
                    const uint s_i = idx / R;
                    const uint u = idx - s_i * R;
                    kp = sb[s_i] * R + u;
                    if (kp > p || kp >= seq_len_total) continue;
                } else {
                    kp = tail_start + (idx - sel_items);
                }
            }
            uint32_t blk = bt[kp / block_size];
            if (kv_res != nullptr) {
                const int32_t mapped = kv_res[blk];
                blk = (mapped >= 0) ? uint32_t(mapped) : 0u;
            }
            const uint32_t slot = kp % block_size;
            const uint64_t kv_off = uint64_t(blk) * 2u * pool_stride + (uint64_t(kh) * block_size + slot) * 256u + lane * 8u;
            const uint4 k_u4 = *reinterpret_cast<const device uint4*>(kv_pool + kv_off);
            const uint4 v_u4 = *reinterpret_cast<const device uint4*>(kv_pool + kv_off + pool_stride);
            const half2 kh0 = as_type<half2>(k_u4.x);
            const half2 kh1 = as_type<half2>(k_u4.y);
            const half2 kh2 = as_type<half2>(k_u4.z);
            const half2 kh3 = as_type<half2>(k_u4.w);
            float dot = fma(q0, float(kh0.x), fma(q1, float(kh0.y),
                        fma(q2, float(kh1.x), fma(q3, float(kh1.y),
                        fma(q4, float(kh2.x), fma(q5, float(kh2.y),
                        fma(q6, float(kh3.x), q7 * float(kh3.y))))))));
            const float dot_log2 = simd_sum(dot) * scale_log2;
            const float m_new = max(m_cur, dot_log2);
            const float alpha = (m_cur > -1.0e29f) ? exp2(m_cur - m_new) : 0.0f;
            const float p_w = exp2(dot_log2 - m_new);
            l_cur = fma(l_cur, alpha, p_w);
            const half2 vh0 = as_type<half2>(v_u4.x);
            const half2 vh1 = as_type<half2>(v_u4.y);
            const half2 vh2 = as_type<half2>(v_u4.z);
            const half2 vh3 = as_type<half2>(v_u4.w);
            o0 = fma(o0, alpha, p_w * float(vh0.x));
            o1 = fma(o1, alpha, p_w * float(vh0.y));
            o2 = fma(o2, alpha, p_w * float(vh1.x));
            o3 = fma(o3, alpha, p_w * float(vh1.y));
            o4 = fma(o4, alpha, p_w * float(vh2.x));
            o5 = fma(o5, alpha, p_w * float(vh2.y));
            o6 = fma(o6, alpha, p_w * float(vh3.x));
            o7 = fma(o7, alpha, p_w * float(vh3.y));
            m_cur = m_new;
        }

        if (IS_SPLIT) {
            const uint64_t base_hs = (uint64_t(t) * num_q_heads + qh) * n_splits + sp;
            if (lane == 0u) {
                device float* ml_dst = reinterpret_cast<device float*>(partial_ml_va) + base_hs * 2u;
                ml_dst[0] = m_cur;
                ml_dst[1] = l_cur;
            }
            device float4* acc_dst = reinterpret_cast<device float4*>(reinterpret_cast<device float*>(partial_acc_va) + base_hs * 256u + lane * 8u);
            acc_dst[0] = float4(o0, o1, o2, o3);
            acc_dst[1] = float4(o4, o5, o6, o7);
        } else {
            const float inv_l = (l_cur > 0.0f) ? (1.0f / l_cur) : 0.0f;
            const uint4 g_u4 = *reinterpret_cast<const device uint4*>(reinterpret_cast<const device uint16_t*>(gate_va) + q_off + lane * 8u);
            const half2 gh0 = as_type<half2>(g_u4.x);
            const half2 gh1 = as_type<half2>(g_u4.y);
            const half2 gh2 = as_type<half2>(g_u4.z);
            const half2 gh3 = as_type<half2>(g_u4.w);
            const float s0 = (o0 * inv_l) / (1.0f + exp(-float(gh0.x)));
            const float s1 = (o1 * inv_l) / (1.0f + exp(-float(gh0.y)));
            const float s2 = (o2 * inv_l) / (1.0f + exp(-float(gh1.x)));
            const float s3 = (o3 * inv_l) / (1.0f + exp(-float(gh1.y)));
            const float s4 = (o4 * inv_l) / (1.0f + exp(-float(gh2.x)));
            const float s5 = (o5 * inv_l) / (1.0f + exp(-float(gh2.y)));
            const float s6 = (o6 * inv_l) / (1.0f + exp(-float(gh3.x)));
            const float s7 = (o7 * inv_l) / (1.0f + exp(-float(gh3.y)));
            *reinterpret_cast<device uint4*>(reinterpret_cast<device uint16_t*>(out_va) + q_off + lane * 8u) = uint4(
                hix2_pack_h2_bits(s0, s1),
                hix2_pack_h2_bits(s2, s3),
                hix2_pack_h2_bits(s4, s5),
                hix2_pack_h2_bits(s6, s7));
        }
    }
}

kernel void hix2_qwen4_qsa_attn_f16(
    constant Hix2Qwen4QsaAttnArgs& args [[buffer(0)]],
    uint3 bg [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]]) {
    const uint t = bg.x;
    const uint kh = bg.y;
    if (t >= args.m_tokens || kh >= args.num_kv_heads || args.head_dim != 256u) return;
#if HIX2_METAL_HAS_NAX
    threadgroup uint4 tg_scratch[1592]; // 25,472 B <= 32 KiB
#else
    threadgroup uint4 tg_scratch[1025]; // 16,400 B <= 32 KiB
#endif
    q4_qsa_attn_flash_core<false>(
        t, kh, 0u, 1u,
        args.pos_start, args.seq_len_total, args.num_q_heads, args.num_kv_heads,
        args.block_size, args.compress_ratio, args.max_sel_blocks, args.use_sparse,
        args.attn_scale, args.kv_mode,
        args.q_va, args.gate_va, args.kv_pool_va, args.block_table_va,
        args.sel_blocks_va, args.sel_counts_va, args.out_va, 0ull, 0ull, args.kv_res_va, tid, tg_scratch);
}

struct Hix2MetalQsaAttnBatchArgs {
    uint64_t q_va;
    uint64_t gate_va;
    uint64_t kv_pool_va;
    uint64_t out_va;
    uint64_t kv_res_va;
    uint64_t block_table_vas[4];
    uint64_t sel_blocks_vas[4];
    uint64_t sel_counts_vas[4];
    uint32_t tok_offs[4];
    uint32_t pos_start[4];
    uint32_t seq_len_total[4];
    uint32_t use_sparse[4];
    uint32_t batch_count;
    uint32_t num_q_heads;
    uint32_t num_kv_heads;
    uint32_t block_size;
    uint32_t compress_ratio;
    uint32_t max_sel_blocks;
    float attn_scale;
    uint32_t kv_mode;
};
static_assert(sizeof(Hix2MetalQsaAttnBatchArgs) == 232, "Hix2MetalQsaAttnBatchArgs size");

// Batched single-token QSA FlashAttention for concurrent decode (c=2..4/launch).
// Grid: (num_kv_heads, batch_count, 1), Block: (256, 1, 1).
kernel void hix2_qwen4_qsa_attn_batch_f16(
    constant Hix2MetalQsaAttnBatchArgs& args [[buffer(0)]],
    uint3 bg [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]]) {
    const uint kh = bg.x;
    const uint b = bg.y;
    if (b >= args.batch_count || kh >= args.num_kv_heads) return;
#if HIX2_METAL_HAS_NAX
    threadgroup uint4 tg_scratch[1592]; // 25,472 B <= 32 KiB
#else
    threadgroup uint4 tg_scratch[1025]; // 16,400 B <= 32 KiB
#endif
    const uint64_t tok_stride_bytes = uint64_t(args.tok_offs[b]) * uint64_t(args.num_q_heads) * 256u * 2u;
    q4_qsa_attn_flash_core<false>(
        0u, kh, 0u, 1u,
        args.pos_start[b], args.seq_len_total[b], args.num_q_heads, args.num_kv_heads,
        args.block_size, args.compress_ratio, args.max_sel_blocks, args.use_sparse[b],
        args.attn_scale, args.kv_mode,
        args.q_va + tok_stride_bytes, args.gate_va + tok_stride_bytes, args.kv_pool_va,
        args.block_table_vas[b], args.sel_blocks_vas[b], args.sel_counts_vas[b],
        args.out_va + tok_stride_bytes, 0ull, 0ull, args.kv_res_va, tid, tg_scratch);
}

kernel void hix2_qwen4_qsa_attn_split_f16(
    constant Hix2Qwen4QsaAttnSplitArgs& args [[buffer(0)]],
    uint3 bg [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]]) {
    const uint t = bg.x;
    const uint kh = bg.y;
    const uint sp = bg.z;
    if (t >= args.m_tokens || kh >= args.num_kv_heads || sp >= args.num_splits || args.head_dim != 256u) return;
#if HIX2_METAL_HAS_NAX
    threadgroup uint4 tg_scratch[1592]; // 25,472 B <= 32 KiB
#else
    threadgroup uint4 tg_scratch[1025]; // 16,400 B <= 32 KiB
#endif
    q4_qsa_attn_flash_core<true>(
        t, kh, sp, args.num_splits,
        args.pos_start, args.seq_len_total, args.num_q_heads, args.num_kv_heads,
        args.block_size, args.compress_ratio, args.max_sel_blocks, args.use_sparse,
        args.attn_scale, args.kv_mode,
        args.q_va, 0ull, args.kv_pool_va, args.block_table_va,
        args.sel_blocks_va, args.sel_counts_va, 0ull, args.partial_ml_va, args.partial_acc_va, args.kv_res_va, tid, tg_scratch);
}

// Token-tiled Metal 4 NAX GQA-8 dense prefill FlashAttention (4 tokens x 8 heads = BM=32, BN=32, BK=64).
// Reuses each K/V tile across 4 consecutive query tokens (4x less KV DRAM traffic) with only
// 14.4 KiB threadgroup memory. Falls back to q4_qsa_attn_flash_core on Metal 3.2 / sparse.
// Grid: (ceil(m_tokens / 4), num_kv_heads, 1), Threadgroup: (256, 1, 1)
kernel void hix2_qwen4_qsa_attn_prefill_nax_f16(
    constant Hix2Qwen4QsaAttnArgs& args [[buffer(0)]],
    uint3 bg [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]]) {
    const uint t0 = bg.x * 4u;
    const uint kh = bg.y;
    const uint M = args.m_tokens;
    if (t0 >= M || kh >= args.num_kv_heads || args.head_dim != 256u) return;

#if HIX2_METAL_HAS_NAX
    const uint gqa = (args.num_kv_heads != 0u) ? (args.num_q_heads / args.num_kv_heads) : 0u;
    const bool is_sp = (args.use_sparse & HIX2_QSA_ATTN_SPARSE_BIT) != 0u;
    const bool is_bidir = (args.use_sparse & HIX2_QSA_ATTN_BIDIR_BIT) != 0u;
    if (!is_sp && !is_bidir && gqa == 8u && args.kv_mode == HIX2_KV_MODE_FP16 && args.block_size != 0u) {
        threadgroup half tg_q[32 * 64];     // 4 KiB
        threadgroup half tg_kv[32 * 64];    // 4 KiB
        threadgroup float tg_s[32 * 32];    // 4 KiB
        threadgroup half tg_p[32 * 32];     // 2 KiB
        threadgroup float tg_alpha[32];     // 128 B
        threadgroup uint32_t tg_blk[32];    // 128 B
        threadgroup uint32_t tg_slot[32];   // 128 B

        using QkSpec = hix2_metal::KirMetalNaxTileSpec<32, 32, 64, 8, half, half, float, false, true, true, 1, 0>;
        using PvSpec = hix2_metal::KirMetalNaxTileSpec<32, 32, 32, 8, half, half, float, false, false, false, 1, 0>;
        using TgMat = metal::tensor<threadgroup half, metal::dextents<int32_t, 2>, metal::tensor_inline>;
        QkSpec::op_type qk_op;
        PvSpec::op_type pv_op;
        auto qk_cT = qk_op.get_destination_cooperative_tensor<QkSpec::tg_tensor_a, QkSpec::tg_tensor_b, float>();
        auto pv_cT = pv_op.get_destination_cooperative_tensor<PvSpec::tg_tensor_a, PvSpec::tg_tensor_b, float>();

        const uint wave = tid >> 5;
        const uint lane = tid & 31u;
        const uint r_load = tid >> 3;  // 0..31
        const uint c_load = tid & 7u;  // 0..7 -> 8*8 = 64 halfs
        const device uint16_t* q_base = reinterpret_cast<const device uint16_t*>(args.q_va);
        const device uint16_t* kv_pool = reinterpret_cast<const device uint16_t*>(args.kv_pool_va);
        const device uint32_t* bt = reinterpret_cast<const device uint32_t*>(args.block_table_va);
        const device int32_t* kv_res = (args.kv_res_va != 0ull)
            ? reinterpret_cast<const device int32_t*>(args.kv_res_va)
            : nullptr;
        const uint64_t pool_stride = uint64_t(args.num_kv_heads) * args.block_size * 256u;
        const float scale_log2 = args.attn_scale * HIX2_LOG2E;
        const uint t_hi = min(t0 + 4u, M);
        const uint tile_end = min(args.seq_len_total, args.pos_start + t_hi);

        float m_cur[4] = { -1.0e30f, -1.0e30f, -1.0e30f, -1.0e30f };
        float l_cur[4] = { 0.0f, 0.0f, 0.0f, 0.0f };
        float o_reg[4][8];
        #pragma unroll
        for (uint g = 0u; g < 4u; ++g) {
            #pragma unroll
            for (uint cs = 0u; cs < 8u; ++cs) o_reg[g][cs] = 0.0f;
        }

        const uint q_t = t0 + (r_load >> 3);
        const uint q_h = kh * 8u + (r_load & 7u);
        const bool q_ok = (q_t < M);
        const uint64_t q_row_off = (uint64_t(q_t) * args.num_q_heads + q_h) * 256u;

        for (uint k0 = 0u; k0 < tile_end; k0 += 32u) {
            const uint tile_len = min(32u, tile_end - k0);
            if (tid < tile_len) {
                const uint kp = k0 + tid;
                uint32_t blk_c = bt[kp / args.block_size];
                if (kv_res != nullptr) {
                    const int32_t mapped = kv_res[blk_c];
                    blk_c = (mapped >= 0) ? uint32_t(mapped) : 0u;
                }
                tg_blk[tid] = blk_c;
                tg_slot[tid] = kp % args.block_size;
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);

            const bool k_ok = (r_load < tile_len);
            const uint64_t kv_row_base = k_ok
                ? (uint64_t(tg_blk[r_load]) * 2u * pool_stride + (uint64_t(kh) * args.block_size + tg_slot[r_load]) * 256u)
                : 0ull;

            // S[32, 32] = Q[32, 256] @ K[32, 256]^T in 4 streamed BK=64 slices.
            QkSpec::zero_coop_tensor(qk_cT);
            #pragma unroll
            for (uint ks = 0u; ks < 4u; ++ks) {
                const uint d_off = ks * 64u + c_load * 8u;
                reinterpret_cast<threadgroup uint4*>(tg_q)[tid] = q_ok
                    ? *reinterpret_cast<const device uint4*>(q_base + q_row_off + d_off)
                    : uint4(0u);
                reinterpret_cast<threadgroup uint4*>(tg_kv)[tid] = k_ok
                    ? *reinterpret_cast<const device uint4*>(kv_pool + kv_row_base + d_off)
                    : uint4(0u);
                threadgroup_barrier(mem_flags::mem_threadgroup);
                TgMat tQ(tg_q, metal::dextents<int32_t, 2>(64, 32), metal::array<int32_t, 2>{1, 64});
                TgMat tK(tg_kv, metal::dextents<int32_t, 2>(64, 32), metal::array<int32_t, 2>{1, 64});
                qk_op.run(tQ, tK, qk_cT);
                threadgroup_barrier(mem_flags::mem_threadgroup);
            }
            QkSpec::store_tg(qk_cT, tg_s);
            threadgroup_barrier(mem_flags::mem_threadgroup);

            // Online softmax per row (4 rows/wave across 32 keys).
            const uint kp_lane = k0 + lane;
            #pragma unroll
            for (uint g = 0u; g < 4u; ++g) {
                const uint r = wave * 4u + g;
                const uint t = t0 + (r >> 3);
                const uint p_r = args.pos_start + t;
                const bool vld = (t < M && lane < tile_len && kp_lane <= p_r);
                const float s_log2 = vld ? (tg_s[r * 32u + lane] * scale_log2) : -1.0e30f;
                const float row_max = simd_max(s_log2);
                float alpha = 1.0f;
                float p_w = 0.0f;
                if (row_max > -1.0e29f) {
                    const float m_new = max(m_cur[g], row_max);
                    alpha = (m_cur[g] > -1.0e29f) ? exp2(m_cur[g] - m_new) : 0.0f;
                    p_w = vld ? exp2(s_log2 - m_new) : 0.0f;
                    l_cur[g] = fma(l_cur[g], alpha, simd_sum(p_w));
                    m_cur[g] = m_new;
                }
                tg_p[r * 32u + lane] = half(p_w);
                if (lane == 0u) tg_alpha[r] = alpha;
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);

            // PV[32, 256] = P[32, 32] @ V[32, 256]: load V[32, 64] 4 times, run 8x matmul2d(32,32,32).
            TgMat tP(tg_p, metal::dextents<int32_t, 2>(32, 32), metal::array<int32_t, 2>{1, 32});
            #pragma unroll
            for (uint vs = 0u; vs < 4u; ++vs) {
                const uint d_off = vs * 64u + c_load * 8u;
                reinterpret_cast<threadgroup uint4*>(tg_kv)[tid] = k_ok
                    ? *reinterpret_cast<const device uint4*>(kv_pool + kv_row_base + pool_stride + d_off)
                    : uint4(0u);
                threadgroup_barrier(mem_flags::mem_threadgroup);
                #pragma unroll
                for (uint sub = 0u; sub < 2u; ++sub) {
                    const uint cs = vs * 2u + sub;
                    TgMat tV(tg_kv + sub * 32u, metal::dextents<int32_t, 2>(32, 32), metal::array<int32_t, 2>{1, 64});
                    pv_op.run(tP, tV, pv_cT);
                    PvSpec::store_tg(pv_cT, tg_s);
                    threadgroup_barrier(mem_flags::mem_threadgroup);
                    #pragma unroll
                    for (uint g = 0u; g < 4u; ++g) {
                        const uint r = wave * 4u + g;
                        o_reg[g][cs] = fma(o_reg[g][cs], tg_alpha[r], tg_s[r * 32u + lane]);
                    }
                    threadgroup_barrier(mem_flags::mem_threadgroup);
                }
            }
        }

        const device uint16_t* gate_base = reinterpret_cast<const device uint16_t*>(args.gate_va);
        device uint16_t* out_base = reinterpret_cast<device uint16_t*>(args.out_va);
        #pragma unroll
        for (uint g = 0u; g < 4u; ++g) {
            const uint r = wave * 4u + g;
            const uint t = t0 + (r >> 3);
            if (t >= M) continue;
            const uint qh = kh * 8u + (r & 7u);
            const float inv_l = (l_cur[g] > 0.0f) ? (1.0f / l_cur[g]) : 0.0f;
            const uint64_t q_off = (uint64_t(t) * args.num_q_heads + qh) * 256u;
            #pragma unroll
            for (uint cs = 0u; cs < 8u; ++cs) {
                const uint d = cs * 32u + lane;
                const float gv = float(as_type<half>(gate_base[q_off + d]));
                out_base[q_off + d] = hix2_f2h_bits((o_reg[g][cs] * inv_l) / (1.0f + exp(-gv)));
            }
        }
        return;
    }
#endif
    threadgroup uint4 tg_scratch[1025];
    for (uint lt = 0u; lt < 4u && (t0 + lt) < M; ++lt) {
        q4_qsa_attn_flash_core<false>(
            t0 + lt, kh, 0u, 1u,
            args.pos_start, args.seq_len_total, args.num_q_heads, args.num_kv_heads,
            args.block_size, args.compress_ratio, args.max_sel_blocks, args.use_sparse,
            args.attn_scale, args.kv_mode,
            args.q_va, args.gate_va, args.kv_pool_va, args.block_table_va,
            args.sel_blocks_va, args.sel_counts_va, args.out_va, 0ull, 0ull, args.kv_res_va, tid, tg_scratch);
    }
}

// Builds exact 2-token block union across pairs of consecutive queries using a single
// 8 KiB threadgroup atomic hash table (packed entry: (blk_id << 2) | mask2, empty = 0xFFFFFFFFu).
// Reuses Hix2Qwen4QsaAttnArgs: out_va = union_out_va, gate_va = union_cnt_va, kv_res_va = max_union.
// Grid: (ceil(m_tokens / 2), 1, 1), Threadgroup: (256, 1, 1)
kernel void hix2_qwen4_qsa_union_2tok(
    constant Hix2Qwen4QsaAttnArgs& args [[buffer(0)]],
    uint3 bg [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]]) {
    const uint grp = bg.x;
    const uint t0 = grp * 2u;
    const uint M = args.m_tokens;
    const uint max_u = uint(args.kv_res_va);
    if (t0 >= M || max_u == 0u) return;

    threadgroup atomic_uint ht[2048];
    threadgroup atomic_uint out_cnt;
    hix2_metal::kir_metal_block_union_masked<2u, 2048u, 256u>(
        reinterpret_cast<const device uint32_t*>(args.sel_blocks_va),
        reinterpret_cast<const device uint32_t*>(args.sel_counts_va),
        reinterpret_cast<device uint32_t*>(args.out_va) + uint64_t(grp) * max_u,
        reinterpret_cast<device uint32_t*>(args.gate_va) + grp,
        t0,
        M,
        args.max_sel_blocks,
        max_u,
        tid,
        ht,
        out_cnt);
}

// Exact 2-token (BM=16, BN=128, BK=256) Metal 4 NAX GQA-8 sparse prefill FlashAttention.
// Single-burst tg_kv[32,256] (16 KiB) + pre-resolved tg_koff[32] + V register prefetch during QK
// cuts TG barriers 11->4 per 32-key tile (1.156x on M5U cold 1 GiB 64K pool, md=8.58e-6, nan=0).
// Grid: (ceil(m_tokens / 2), num_kv_heads, 1), Threadgroup: (256, 1, 1)
#if HIX2_METAL_HAS_NAX
kernel void hix2_qwen4_qsa_attn_2tok_f16(
    constant Hix2Qwen4QsaAttnArgs& args [[buffer(0)]],
    uint3 bg [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]]) {
    const uint grp = bg.x;
    const uint t0 = grp * 2u;
    const uint kh = bg.y;
    const uint M = args.m_tokens;
    if (t0 >= M || kh >= args.num_kv_heads || args.head_dim != 256u || args.compress_ratio == 0u || args.block_size == 0u) return;

    const uint R = args.compress_ratio;
    const uint u_cnt = min(reinterpret_cast<const device uint32_t*>(args.sel_counts_va)[grp], args.max_sel_blocks);
    const device uint32_t* ub = reinterpret_cast<const device uint32_t*>(args.sel_blocks_va) + uint64_t(grp) * args.max_sel_blocks;
    const uint sel_items = u_cnt * R;
    const uint g_cnt = min(2u, M - t0);
    const uint p_min = args.pos_start + t0;
    const uint p_max = min(args.pos_start + t0 + g_cnt - 1u, args.seq_len_total > 0u ? (args.seq_len_total - 1u) : 0u);
    const uint min_tail = ((p_min + 1u) / R) * R;
    const uint max_end = min(p_max + 1u, args.seq_len_total);
    const uint tail_len = (max_end > min_tail) ? (max_end - min_tail) : 0u;
    const uint total_items = sel_items + tail_len;

    const uint wave = tid >> 5;
    const uint lane = tid & 31u;
    const device uint32_t* bt = reinterpret_cast<const device uint32_t*>(args.block_table_va);
    const device int32_t* kv_res = (args.kv_res_va != 0ull)
        ? reinterpret_cast<const device int32_t*>(args.kv_res_va)
        : nullptr;
    const uint64_t pool_stride = uint64_t(args.num_kv_heads) * args.block_size * 256u;
    const uint64_t kh_off = uint64_t(kh) * args.block_size * 256u;
    const device uint16_t* kv_pool = reinterpret_cast<const device uint16_t*>(args.kv_pool_va);
    const device uint16_t* q_base = reinterpret_cast<const device uint16_t*>(args.q_va);
    const float scale_log2 = args.attn_scale * HIX2_LOG2E;

    threadgroup half tg_q[16 * 256];
    threadgroup half tg_kv[32 * 256];
    threadgroup float tg_s[16 * 32];
    threadgroup half tg_p[16 * 32];
    threadgroup float tg_alpha[16];
    threadgroup float tg_inv_l[16];
    threadgroup uint64_t tg_koff[32];
    threadgroup uint32_t tg_kp[32];
    threadgroup uint8_t tg_m2[32];

    #pragma unroll
    for (uint j = 0u; j < 2u; ++j) {
        const uint r = wave + j * 8u;
        const uint q_t = t0 + (r >> 3);
        const uint q_h = kh * 8u + (r & 7u);
        const uint64_t q_row_off = (uint64_t(q_t) * args.num_q_heads + q_h) * 256u;
        reinterpret_cast<threadgroup uint4*>(tg_q)[r * 32u + lane] = (q_t < M)
            ? *reinterpret_cast<const device uint4*>(q_base + q_row_off + lane * 8u)
            : uint4(0u);
    }

    using PvSpec = hix2_metal::KirMetalNaxTileSpec<16, 128, 32, 8, half, half, float, false, false, true, 1, 0>;
    using TgMat = metal::tensor<threadgroup half, metal::dextents<int32_t, 2>, metal::tensor_inline>;
    // BK=256 matches full head_dim=256 in one QK matmul2d (KirMetalNaxTileSpec caps BK at 128).
    constexpr auto qk_desc = mpp::tensor_ops::matmul2d_descriptor(
        16, 32, 256, false, true, true, mpp::tensor_ops::matmul2d_descriptor::mode::multiply);
    mpp::tensor_ops::matmul2d<qk_desc, metal::execution_simdgroups<8>> qk_op;
    PvSpec::op_type pv_op;
    auto qk_cT = qk_op.get_destination_cooperative_tensor<TgMat, TgMat, float>();
    auto pv_cT0 = pv_op.get_destination_cooperative_tensor<PvSpec::tg_tensor_a, PvSpec::tg_tensor_b, float>();
    auto pv_cT1 = pv_op.get_destination_cooperative_tensor<PvSpec::tg_tensor_a, PvSpec::tg_tensor_b, float>();
    constexpr int PV_CAP = (16 * 128) / 256;
    uint8_t pv_lm[PV_CAP];
    #pragma unroll
    for (uint16_t i = 0u; i < PV_CAP; ++i) {
        if (pv_cT0.is_valid_element(i)) {
            pv_cT0[i] = 0.0f;
            pv_cT1[i] = 0.0f;
            pv_lm[i] = uint8_t(pv_cT0.get_multidimensional_index(i)[1]);
        } else {
            pv_lm[i] = 0u;
        }
    }

    float m_cur[2] = { -1.0e30f, -1.0e30f };
    float l_cur[2] = { 0.0f, 0.0f };
    TgMat tQ(tg_q, metal::dextents<int32_t, 2>(256, 16), metal::array<int32_t, 2>{1, 256});
    TgMat tK(tg_kv, metal::dextents<int32_t, 2>(256, 32), metal::array<int32_t, 2>{1, 256});
    TgMat tP(tg_p, metal::dextents<int32_t, 2>(32, 16), metal::array<int32_t, 2>{1, 32});
    TgMat tV0(tg_kv, metal::dextents<int32_t, 2>(128, 32), metal::array<int32_t, 2>{1, 256});
    TgMat tV1(tg_kv + 128u, metal::dextents<int32_t, 2>(128, 32), metal::array<int32_t, 2>{1, 256});

    auto resolve_meta = [&](uint base_idx) {
        if (tid < 32u) {
            uint64_t koff = 0ull;
            uint32_t kp_c = 0xFFFFFFFFu;
            uint8_t m2 = 0u;
            const uint idx = base_idx + tid;
            if (idx < total_items) {
                if (idx < sel_items) {
                    const uint32_t ue = ub[idx / R];
                    kp_c = (ue >> 2) * R + (idx % R);
                    m2 = uint8_t(ue & 3u);
                } else {
                    kp_c = min_tail + (idx - sel_items);
                    m2 = 0x83u;
                }
                if (kp_c < args.seq_len_total) {
                    uint32_t blk_c = bt[kp_c / args.block_size];
                    if (kv_res != nullptr) {
                        const int32_t mapped = kv_res[blk_c];
                        blk_c = (mapped >= 0) ? uint32_t(mapped) : 0u;
                    }
                    const uint32_t slot_c = kp_c % args.block_size;
                    koff = uint64_t(blk_c) * 2u * pool_stride + kh_off + uint64_t(slot_c) * 256u;
                } else {
                    m2 = 0u;
                }
            }
            tg_koff[tid] = koff;
            tg_kp[tid] = kp_c;
            tg_m2[tid] = m2;
        }
    };
    resolve_meta(0u);
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (uint base_idx = 0u; base_idx < total_items; base_idx += 32u) {
        uint64_t koff_r[4];
        bool ok_r[4];
        #pragma unroll
        for (uint j = 0u; j < 4u; ++j) {
            const uint r = wave + j * 8u;
            ok_r[j] = (tg_m2[r] != 0u);
            koff_r[j] = tg_koff[r];
            reinterpret_cast<threadgroup uint4*>(tg_kv)[r * 32u + lane] = ok_r[j]
                ? *reinterpret_cast<const device uint4*>(kv_pool + koff_r[j] + lane * 8u)
                : uint4(0u);
        }
        const uint32_t kp_l = tg_kp[lane];
        const uint8_t m2_l = tg_m2[lane];
        const bool is_tail_l = (m2_l & 0x80u) != 0u;
        threadgroup_barrier(mem_flags::mem_threadgroup);

        #pragma unroll
        for (uint16_t i = 0u; i < qk_cT.get_capacity(); ++i) {
            if (qk_cT.is_valid_element(i)) qk_cT[i] = 0.0f;
        }
        qk_op.run(tQ, tK, qk_cT);
        #pragma unroll
        for (uint16_t i = 0u; i < qk_cT.get_capacity(); ++i) {
            if (qk_cT.is_valid_element(i)) {
                auto cd = qk_cT.get_multidimensional_index(i);
                tg_s[uint32_t(cd[1]) * 32u + uint32_t(cd[0])] = qk_cT[i];
            }
        }

        // Prefetch V[32,256] into registers right while QK store finishes (overlaps DRAM latency).
        uint4 vreg[4];
        #pragma unroll
        for (uint j = 0u; j < 4u; ++j) {
            vreg[j] = ok_r[j]
                ? *reinterpret_cast<const device uint4*>(kv_pool + koff_r[j] + pool_stride + lane * 8u)
                : uint4(0u);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        #pragma unroll
        for (uint g = 0u; g < 2u; ++g) {
            const uint r = wave * 2u + g;
            const uint tg = r >> 3;
            const uint p_r = args.pos_start + t0 + tg;
            const uint ts_r = ((p_r + 1u) / R) * R;
            const bool vld = (tg < g_cnt) && ((m2_l & (1u << tg)) != 0u) && (kp_l <= p_r) && (!is_tail_l || kp_l >= ts_r);
            const float s_log2 = vld ? (tg_s[r * 32u + lane] * scale_log2) : -1.0e30f;
            const float row_max = simd_max(s_log2);
            float alpha = 1.0f;
            float p_w = 0.0f;
            if (row_max > -1.0e29f) {
                const float m_new = max(m_cur[g], row_max);
                alpha = (m_cur[g] > -1.0e29f) ? exp2(m_cur[g] - m_new) : 0.0f;
                p_w = vld ? exp2(s_log2 - m_new) : 0.0f;
                l_cur[g] = fma(l_cur[g], alpha, simd_sum(p_w));
                m_cur[g] = m_new;
            }
            tg_p[r * 32u + lane] = half(p_w);
            if (lane == 0u) tg_alpha[r] = alpha;
        }
        #pragma unroll
        for (uint j = 0u; j < 4u; ++j) {
            reinterpret_cast<threadgroup uint4*>(tg_kv)[(wave + j * 8u) * 32u + lane] = vreg[j];
        }
        if (base_idx + 32u < total_items) resolve_meta(base_idx + 32u);
        threadgroup_barrier(mem_flags::mem_threadgroup);

        #pragma unroll
        for (uint16_t i = 0u; i < PV_CAP; ++i) {
            if (!pv_cT0.is_valid_element(i)) continue;
            const float a_r = tg_alpha[pv_lm[i]];
            pv_cT0[i] *= a_r;
            pv_cT1[i] *= a_r;
        }
        pv_op.run(tP, tV0, pv_cT0);
        pv_op.run(tP, tV1, pv_cT1);
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    #pragma unroll
    for (uint g = 0u; g < 2u; ++g) {
        if (lane == 0u) tg_inv_l[wave * 2u + g] = (l_cur[g] > 0.0f) ? (1.0f / l_cur[g]) : 0.0f;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const device uint16_t* gate_base = reinterpret_cast<const device uint16_t*>(args.gate_va);
    device uint16_t* out_base = reinterpret_cast<device uint16_t*>(args.out_va);
    #pragma unroll
    for (uint16_t i = 0u; i < PV_CAP; ++i) {
        if (!pv_cT0.is_valid_element(i)) continue;
        auto coord = pv_cT0.get_multidimensional_index(i);
        const uint r = uint(coord[1]);
        const uint d0 = uint(coord[0]);
        const uint tg = r >> 3;
        if (tg >= g_cnt) continue;
        const uint qh = kh * 8u + (r & 7u);
        const float inv_l = tg_inv_l[r];
        const uint64_t q_off = (uint64_t(t0 + tg) * args.num_q_heads + qh) * 256u;
        const float g0 = float(as_type<half>(gate_base[q_off + d0]));
        const float g1 = float(as_type<half>(gate_base[q_off + 128u + d0]));
        out_base[q_off + d0] = hix2_f2h_bits((pv_cT0[i] * inv_l) / (1.0f + exp(-g0)));
        out_base[q_off + 128u + d0] = hix2_f2h_bits((pv_cT1[i] * inv_l) / (1.0f + exp(-g1)));
    }
}
#endif

kernel void hix2_qwen4_qsa_attn_reduce_f16(
    constant Hix2Qwen4QsaAttnReduceArgs& args [[buffer(0)]],
    uint3 bg [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]]) {
    const uint t = bg.x;
    const uint h = bg.y;
    if (h >= args.num_q_heads || args.head_dim != 256u) return;
    const uint64_t q_off = (uint64_t(t) * args.num_q_heads + h) * 256u;
    if (t >= args.m_tokens) {
        reinterpret_cast<device uint32_t*>(args.out_va + q_off * 2ull)[tid] = 0u;
        return;
    }
    const uint S = args.num_splits;
    const uint64_t base_hs = (uint64_t(t) * args.num_q_heads + h) * S;
    const device float* ml_base = reinterpret_cast<const device float*>(args.partial_ml_va) + base_hs * 2u;
    const device float* acc_base = reinterpret_cast<const device float*>(args.partial_acc_va) + base_hs * 256u;

    float g_m = -1.0e30f;
    for (uint sp = 0u; sp < S; ++sp) {
        const float m_s = ml_base[sp * 2u];
        const float l_s = ml_base[sp * 2u + 1u];
        if (l_s > 0.0f && m_s > g_m) g_m = m_s;
    }

    float tot_l = 0.0f;
    float a0 = 0.0f;
    float a1 = 0.0f;
    const uint d_pair = tid * 2u;
    for (uint sp = 0u; sp < S; ++sp) {
        const float m_s = ml_base[sp * 2u];
        const float l_s = ml_base[sp * 2u + 1u];
        if (l_s > 0.0f) {
            const float w = exp2(m_s - g_m);
            tot_l += w * l_s;
            const device float* pa = acc_base + uint64_t(sp) * 256u;
            a0 = fma(w, pa[d_pair], a0);
            a1 = fma(w, pa[d_pair + 1u], a1);
        }
    }

    const float inv_l = (tot_l > 0.0f) ? (1.0f / tot_l) : 0.0f;
    const uint32_t g_u32 = reinterpret_cast<const device uint32_t*>(args.gate_va + q_off * 2ull)[tid];
    const half2 gh = as_type<half2>(g_u32);
    const float s0 = (a0 * inv_l) / (1.0f + exp(-float(gh.x)));
    const float s1 = (a1 * inv_l) / (1.0f + exp(-float(gh.y)));
    reinterpret_cast<device uint32_t*>(args.out_va + q_off * 2ull)[tid] = hix2_pack_h2_bits(s0, s1);
}

template <bool CommitRing>
static inline void q4_qsa_idx_prep_impl(
    constant Hix2Qwen4QsaIdxPrepArgs& args,
    uint3 bg,
    uint tid,
    threadgroup float* s_red) {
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
        const device uint16_t* qk_base = reinterpret_cast<const device uint16_t*>(args.qk_idx_va) +
            uint64_t(args.idx_n_heads) * 128u;
        device uint16_t* ring_base = reinterpret_cast<device uint16_t*>(args.k_raw_ring_va);
        if ((pos % R) == (R - 1u)) {
            const uint32_t blk = pos / R;
            const uint32_t blk_start_pos = blk * R;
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
        } else if (CommitRing && t == 0u && args.m_tokens == 1u) {
            ring_base[uint64_t(pos % R) * 128u + tid] = qk_base[tid];
        }
    }
}

kernel void hix2_qwen4_qsa_idx_prep_f16(
    constant Hix2Qwen4QsaIdxPrepArgs& args [[buffer(0)]],
    uint3 bg [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]]) {
    threadgroup float s_red[4];
    q4_qsa_idx_prep_impl<false>(args, bg, tid, s_red);
}

// Single-token decode variant that also commits the raw indexer key into the
// compression ring buffer, eliminating the separate qsa_idx_ring_commit launch.
kernel void hix2_qwen4_qsa_idx_prep_commit_f16(
    constant Hix2Qwen4QsaIdxPrepArgs& args [[buffer(0)]],
    uint3 bg [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]]) {
    threadgroup float s_red[4];
    q4_qsa_idx_prep_impl<true>(args, bg, tid, s_red);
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
    // Note: Wave 2 register-cached uint2 loop beats NAX BM=8 matmul2d (1.32x faster on M5U).
    if (args.idx_n_heads == 4u) {
        // Cache all 4 query heads (4 halfs/lane = uint2) in registers; vectorized uint2 key loads.
        float q0[4], q1[4], q2[4], q3[4];
        const device uint2* q_u2 = reinterpret_cast<const device uint2*>(q_idx);
        #pragma unroll
        for (uint32_t h = 0u; h < 4u; ++h) {
            const uint2 v = q_u2[h * 32u + lane];
            const half2 lo = as_type<half2>(v.x);
            const half2 hi = as_type<half2>(v.y);
            if (h == 0u) { q0[0] = float(lo.x); q0[1] = float(lo.y); q0[2] = float(hi.x); q0[3] = float(hi.y); }
            else if (h == 1u) { q1[0] = float(lo.x); q1[1] = float(lo.y); q1[2] = float(hi.x); q1[3] = float(hi.y); }
            else if (h == 2u) { q2[0] = float(lo.x); q2[1] = float(lo.y); q2[2] = float(hi.x); q2[3] = float(hi.y); }
            else { q3[0] = float(lo.x); q3[1] = float(lo.y); q3[2] = float(hi.x); q3[3] = float(hi.y); }
        }
        const device uint2* k_u2 = reinterpret_cast<const device uint2*>(k_comp);
        for (uint32_t b = wave; b < n_vis; b += 8u) {
            const uint2 kv = k_u2[uint64_t(b) * 32u + lane];
            const half2 klo = as_type<half2>(kv.x);
            const half2 khi = as_type<half2>(kv.y);
            const float k0 = float(klo.x), k1 = float(klo.y), k2 = float(khi.x), k3 = float(khi.y);
            const float d0 = hix2_metal::kir_metal_wave_sum_f32(fma(q0[0], k0, fma(q0[1], k1, fma(q0[2], k2, q0[3] * k3))));
            const float d1 = hix2_metal::kir_metal_wave_sum_f32(fma(q1[0], k0, fma(q1[1], k1, fma(q1[2], k2, q1[3] * k3))));
            const float d2 = hix2_metal::kir_metal_wave_sum_f32(fma(q2[0], k0, fma(q2[1], k1, fma(q2[2], k2, q2[3] * k3))));
            const float d3 = hix2_metal::kir_metal_wave_sum_f32(fma(q3[0], k0, fma(q3[1], k1, fma(q3[2], k2, q3[3] * k3))));
            if (lane == 0u) {
                const float sum_relu = max(d0, 0.0f) + max(d1, 0.0f) + max(d2, 0.0f) + max(d3, 0.0f);
                scores_u32[b] = q4_nonneg_f32_to_u32(sum_relu * args.idx_scale);
            }
        }
    } else {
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

// Split/tiled QSA indexer scoring (`q_idx @ k_comp^T` summed over ReLU heads):
// - Decode/small-M (`m_tokens <= 8`): strided grid (grid.x >= 1, m_tokens, 1), block 256.
//   Spreads the 16K..65K compressed-key scan across all 64 M5U GPU cores with full coverage.
// - Prefill (`m_tokens > 8`, Metal 4 NAX, idx_n_heads == 4): grid (ceil(n_vis_max / 64), ceil(m_tokens / 32), 1), block 256.
//   Uses matmul2d(32, 64, 64) to reuse k_comp across 32 query tokens (32x less DRAM traffic!).
// Reuses Hix2Qwen4QsaIdxTopkArgs and existing `qsa_scores` scratch (zero ABI/alloc changes).
kernel void hix2_qwen4_qsa_idx_score_gemm_f16(
    constant Hix2Qwen4QsaIdxTopkArgs& args [[buffer(0)]],
    uint3 grid_dim [[threadgroups_per_grid]],
    uint3 bg [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]]) {
    if (args.idx_head_dim != 128u || args.compress_ratio == 0u || args.m_tokens == 0u) return;
    const bool bidir = (args.max_sel_blocks & HIX2_QSA_IDX_TOPK_BIDIR_BIT) != 0u;
    const uint32_t n_vis_tot = args.seq_len_total / args.compress_ratio;
    const uint32_t scratch_stride = n_vis_tot + 1u;
    const device uint16_t* k_comp = reinterpret_cast<const device uint16_t*>(args.k_comp_va);
    device uint32_t* scores_base = reinterpret_cast<device uint32_t*>(args.scores_scratch_va);

    const uint32_t wave = tid >> 5;
    const uint32_t lane = tid & 31u;

    if (args.m_tokens <= 8u || args.idx_n_heads != 4u) {
        if (args.idx_n_heads == 4u &&
            ((args.q_idx_va | args.k_comp_va) & 15ull) == 0ull) {
            // Single-k_comp-read uint4 16-lane sub-wave path for M=1..8 (idx_n_heads == 4).
            // Reads k_comp once per 4 query tokens (up to 4x less DRAM traffic at 250K verify).
            if (bg.y != 0u) return;
            const uint32_t M = args.m_tokens;
            const uint32_t sub = tid >> 4;     // 0..15 sub-waves/TG
            const uint32_t sl = tid & 15u;     // 0..15 -> 8 halfs (uint4) = 128 elems
            const uint32_t b_start0 = bg.x * 16u;
            const uint32_t b_stride = max(grid_dim.x, 1u) * 16u;
            const device uint4* q4_base = reinterpret_cast<const device uint4*>(args.q_idx_va);
            const device uint4* k4_base = reinterpret_cast<const device uint4*>(k_comp);
            for (uint32_t m0 = 0u; m0 < M; m0 += 4u) {
                const uint32_t mc = min(4u, M - m0);
                uint4 qv[4][4];
                #pragma unroll
                for (uint32_t mi = 0u; mi < 4u; ++mi) {
                    if (mi < mc) {
                        #pragma unroll
                        for (uint32_t h = 0u; h < 4u; ++h) {
                            qv[mi][h] = q4_base[((m0 + mi) * 4u + h) * 16u + sl];
                        }
                    }
                }
                const uint32_t p_max = (bidir && args.seq_len_total > 0u)
                    ? (args.seq_len_total - 1u)
                    : (args.pos_start + m0 + mc - 1u);
                const uint32_t n_vis_max = min((p_max + 1u) / args.compress_ratio, n_vis_tot);
                for (uint32_t b = b_start0 + sub; b < n_vis_max; b += b_stride) {
                    const uint4 kv = k4_base[uint64_t(b) * 16u + sl];
                    const half2 k0 = as_type<half2>(kv.x), k1 = as_type<half2>(kv.y);
                    const half2 k2 = as_type<half2>(kv.z), k3 = as_type<half2>(kv.w);
                    const float kf0 = float(k0.x), kf1 = float(k0.y), kf2 = float(k1.x), kf3 = float(k1.y);
                    const float kf4 = float(k2.x), kf5 = float(k2.y), kf6 = float(k3.x), kf7 = float(k3.y);
                    #pragma unroll
                    for (uint32_t mi = 0u; mi < 4u; ++mi) {
                        if (mi < mc) {
                            const uint32_t t = m0 + mi;
                            const uint32_t p = (bidir && args.seq_len_total > 0u) ? (args.seq_len_total - 1u) : (args.pos_start + t);
                            const uint32_t nv = min((p + 1u) / args.compress_ratio, n_vis_tot);
                            if (b < nv) {
                                float ds[4];
                                #pragma unroll
                                for (uint32_t h = 0u; h < 4u; ++h) {
                                    const uint4 qh = qv[mi][h];
                                    const half2 q0 = as_type<half2>(qh.x), q1 = as_type<half2>(qh.y);
                                    const half2 q2 = as_type<half2>(qh.z), q3 = as_type<half2>(qh.w);
                                    float d = fma(float(q0.x), kf0, float(q0.y) * kf1);
                                    d = fma(float(q1.x), kf2, fma(float(q1.y), kf3, d));
                                    d = fma(float(q2.x), kf4, fma(float(q2.y), kf5, d));
                                    d = fma(float(q3.x), kf6, fma(float(q3.y), kf7, d));
                                    d += simd_shuffle_xor(d, 8);
                                    d += simd_shuffle_xor(d, 4);
                                    d += simd_shuffle_xor(d, 2);
                                    d += simd_shuffle_xor(d, 1);
                                    ds[h] = d;
                                }
                                if (sl == 0u) {
                                    const float sr = max(ds[0], 0.0f) + max(ds[1], 0.0f) + max(ds[2], 0.0f) + max(ds[3], 0.0f);
                                    scores_base[uint64_t(t) * scratch_stride + b] = q4_nonneg_f32_to_u32(sr * args.idx_scale);
                                }
                            }
                        }
                    }
                }
            }
            return;
        }
        const uint32_t t = bg.y;
        if (t >= args.m_tokens) return;
        const uint32_t p = (bidir && args.seq_len_total > 0u) ? (args.seq_len_total - 1u) : (args.pos_start + t);
        const uint32_t n_vis = min((p + 1u) / args.compress_ratio, n_vis_tot);
        const uint32_t b_start0 = bg.x * 256u;
        if (b_start0 >= n_vis) return;
        const uint32_t b_stride = max(grid_dim.x, 1u) * 256u;
        const device uint16_t* q_idx = reinterpret_cast<const device uint16_t*>(args.q_idx_va) +
            uint64_t(t) * args.idx_n_heads * 128u;
        device uint32_t* scores_u32 = scores_base + uint64_t(t) * scratch_stride;

        for (uint32_t b0 = b_start0; b0 < n_vis; b0 += b_stride) {
            const uint32_t b_end = min(b0 + 256u, n_vis);
            for (uint32_t b = b0 + wave; b < b_end; b += 8u) {
                const device uint16_t* k_row = k_comp + uint64_t(b) * 128u;
                float sum_relu = 0.0f;
                for (uint32_t h = 0u; h < args.idx_n_heads; ++h) {
                    const device uint16_t* q_row = q_idx + uint64_t(h) * 128u;
                    float dot = 0.0f;
                    for (uint32_t i = lane; i < 128u; i += 32u) {
                        dot = fma(hix2_h_bits2f(q_row[i]), hix2_h_bits2f(k_row[i]), dot);
                    }
                    dot = hix2_metal::kir_metal_wave_sum_f32(dot);
                    if (dot > 0.0f) sum_relu += dot;
                }
                if (lane == 0u) scores_u32[b] = q4_nonneg_f32_to_u32(sum_relu * args.idx_scale);
            }
        }
        return;
    }

    const uint32_t m0 = bg.y * 32u;
    const uint32_t b0 = bg.x * 64u;
    if (m0 >= args.m_tokens || b0 >= n_vis_tot) return;
    const uint32_t t_hi = min(m0 + 32u, args.m_tokens);
    const uint32_t p_hi = (bidir && args.seq_len_total > 0u) ? (args.seq_len_total - 1u) : (args.pos_start + t_hi - 1u);
    const uint32_t n_vis_tile = min((p_hi + 1u) / args.compress_ratio, n_vis_tot);
    if (b0 >= n_vis_tile) return;

#if HIX2_METAL_HAS_NAX
    // Peak TG: tg_q(4K) + tg_k(8K) + tg_s(8K) = 20 KiB <= 32 KiB.
    threadgroup half tg_q[32 * 64];
    threadgroup half tg_k[64 * 64];
    threadgroup float tg_s[32 * 64];

    using IdxSpec = hix2_metal::KirMetalNaxTileSpec<32, 64, 64, 8, half, half, float, false, true, true, 1, 0>;
    using TgMat = metal::tensor<threadgroup half, metal::dextents<int32_t, 2>, metal::tensor_inline>;
    IdxSpec::op_type op;
    auto cT = op.get_destination_cooperative_tensor<IdxSpec::tg_tensor_a, IdxSpec::tg_tensor_b, float>();

    const device uint16_t* q_base = reinterpret_cast<const device uint16_t*>(args.q_idx_va);
    const uint32_t qr = tid >> 3;         // 0..31
    const uint32_t kc = (tid & 7u) << 3;  // 0, 8, ..., 56
    const uint32_t q_t = m0 + qr;
    const bool q_ok = (q_t < args.m_tokens);
    const uint32_t k_r0 = b0 + qr;
    const uint32_t k_r1 = b0 + qr + 32u;
    const bool k_ok0 = (k_r0 < n_vis_tile);
    const bool k_ok1 = (k_r1 < n_vis_tile);

    float acc[8] = { 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f };
    #pragma unroll
    for (uint32_t h = 0u; h < 4u; ++h) {
        IdxSpec::zero_coop_tensor(cT);
        #pragma unroll
        for (uint32_t ks = 0u; ks < 2u; ++ks) {
            const uint32_t d_off = ks * 64u + kc;
            reinterpret_cast<threadgroup uint4*>(tg_q)[tid] = q_ok
                ? *reinterpret_cast<const device uint4*>(q_base + (uint64_t(q_t) * 4u + h) * 128u + d_off)
                : uint4(0u);
            reinterpret_cast<threadgroup uint4*>(tg_k)[tid] = k_ok0
                ? *reinterpret_cast<const device uint4*>(k_comp + uint64_t(k_r0) * 128u + d_off)
                : uint4(0u);
            reinterpret_cast<threadgroup uint4*>(tg_k)[tid + 256u] = k_ok1
                ? *reinterpret_cast<const device uint4*>(k_comp + uint64_t(k_r1) * 128u + d_off)
                : uint4(0u);
            threadgroup_barrier(mem_flags::mem_threadgroup);
            TgMat tQ(tg_q, metal::dextents<int32_t, 2>(64, 32), metal::array<int32_t, 2>{1, 64});
            TgMat tK(tg_k, metal::dextents<int32_t, 2>(64, 64), metal::array<int32_t, 2>{1, 64});
            op.run(tQ, tK, cT);
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
        IdxSpec::store_tg(cT, tg_s);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        #pragma unroll
        for (uint32_t e = 0u; e < 8u; ++e) {
            acc[e] += max(tg_s[e * 256u + tid], 0.0f);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    #pragma unroll
    for (uint32_t e = 0u; e < 8u; ++e) {
        const uint32_t idx = e * 256u + tid;
        const uint32_t tm = idx >> 6;
        const uint32_t bn = idx & 63u;
        const uint32_t t = m0 + tm;
        const uint32_t b = b0 + bn;
        if (t < args.m_tokens) {
            const uint32_t p = (bidir && args.seq_len_total > 0u) ? (args.seq_len_total - 1u) : (args.pos_start + t);
            const uint32_t n_vis = min((p + 1u) / args.compress_ratio, n_vis_tot);
            if (b < n_vis) {
                scores_base[uint64_t(t) * scratch_stride + b] = q4_nonneg_f32_to_u32(acc[e] * args.idx_scale);
            }
        }
    }
#else
    // Metal 3.2 fallback (scalar 4-head scoring over the 32x64 tile).
    const device uint2* k_u2 = reinterpret_cast<const device uint2*>(k_comp);
    const device uint2* q_u2_base = reinterpret_cast<const device uint2*>(args.q_idx_va);
    const uint32_t b_end = min(b0 + 64u, n_vis_tile);
    for (uint32_t t = m0; t < t_hi; ++t) {
        const uint32_t p = (bidir && args.seq_len_total > 0u) ? (args.seq_len_total - 1u) : (args.pos_start + t);
        const uint32_t n_vis = min((p + 1u) / args.compress_ratio, n_vis_tot);
        const uint32_t tb_end = min(b_end, n_vis);
        if (b0 >= tb_end) continue;
        const device uint2* q_u2 = q_u2_base + uint64_t(t) * 4u * 32u;
        device uint32_t* scores_u32 = scores_base + uint64_t(t) * scratch_stride;
        float q0[4], q1[4], q2[4], q3[4];
        #pragma unroll
        for (uint32_t h = 0u; h < 4u; ++h) {
            const uint2 v = q_u2[h * 32u + lane];
            const half2 lo = as_type<half2>(v.x), hi = as_type<half2>(v.y);
            if (h == 0u) { q0[0] = float(lo.x); q0[1] = float(lo.y); q0[2] = float(hi.x); q0[3] = float(hi.y); }
            else if (h == 1u) { q1[0] = float(lo.x); q1[1] = float(lo.y); q1[2] = float(hi.x); q1[3] = float(hi.y); }
            else if (h == 2u) { q2[0] = float(lo.x); q2[1] = float(lo.y); q2[2] = float(hi.x); q2[3] = float(hi.y); }
            else { q3[0] = float(lo.x); q3[1] = float(lo.y); q3[2] = float(hi.x); q3[3] = float(hi.y); }
        }
        for (uint32_t b = b0 + wave; b < tb_end; b += 8u) {
            const uint2 kv = k_u2[uint64_t(b) * 32u + lane];
            const half2 klo = as_type<half2>(kv.x), khi = as_type<half2>(kv.y);
            const float k0 = float(klo.x), k1 = float(klo.y), k2 = float(khi.x), k3 = float(khi.y);
            const float d0 = hix2_metal::kir_metal_wave_sum_f32(fma(q0[0], k0, fma(q0[1], k1, fma(q0[2], k2, q0[3] * k3))));
            const float d1 = hix2_metal::kir_metal_wave_sum_f32(fma(q1[0], k0, fma(q1[1], k1, fma(q1[2], k2, q1[3] * k3))));
            const float d2 = hix2_metal::kir_metal_wave_sum_f32(fma(q2[0], k0, fma(q2[1], k1, fma(q2[2], k2, q2[3] * k3))));
            const float d3 = hix2_metal::kir_metal_wave_sum_f32(fma(q3[0], k0, fma(q3[1], k1, fma(q3[2], k2, q3[3] * k3))));
            if (lane == 0u) {
                const float sum_relu = max(d0, 0.0f) + max(d1, 0.0f) + max(d2, 0.0f) + max(d3, 0.0f);
                scores_u32[b] = q4_nonneg_f32_to_u32(sum_relu * args.idx_scale);
            }
        }
    }
#endif
}

// Radix top-K selection over precomputed `scores_scratch_va` (uint4-vectorized, early-exit).
// Grid: (m_tokens, 1, 1), Block: (256, 1, 1).
kernel void hix2_qwen4_qsa_idx_topk_select_f16(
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

    threadgroup atomic_uint s_hist_at[8][256];
    threadgroup uint32_t s_scan[256];
    threadgroup uint32_t s_prefix_ok;
    threadgroup uint32_t s_thresh;

    const uint32_t wave = tid >> 5;
    const uint32_t scratch_stride = n_vis_tot + 1u;
    const device uint32_t* scores_u32 = reinterpret_cast<const device uint32_t*>(args.scores_scratch_va) +
        uint64_t(t) * scratch_stride;
    // Peel 0..3 elements when scores_u32 starts unaligned (e.g., odd n_vis_tot + 1 stride)
    // so the entire body stays on coalesced uint4 loads across every token row.
    const uint32_t misalign_u32 = static_cast<uint32_t>((reinterpret_cast<uint64_t>(scores_u32) >> 2) & 3ull);
    const uint32_t head_len = min((4u - misalign_u32) & 3u, n_vis);
    const uint32_t n_vec = (n_vis - head_len) >> 2;
    const uint32_t tail_start = head_len + (n_vec << 2);
    const device uint4* scores_u4 = reinterpret_cast<const device uint4*>(scores_u32 + head_len);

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
        #pragma unroll
        for (uint32_t w = 0u; w < 8u; ++w) {
            atomic_store_explicit(&s_hist_at[w][tid], 0u, memory_order_relaxed);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        if (tid < head_len) {
            const uint32_t key = scores_u32[tid];
            if ((key & mask) == prefix) {
                atomic_fetch_add_explicit(&s_hist_at[wave][(key >> shift) & 0xFFu], 1u, memory_order_relaxed);
            }
        }
        for (uint32_t vi = tid; vi < n_vec; vi += 256u) {
            const uint4 kv = scores_u4[vi];
            if ((kv.x & mask) == prefix) atomic_fetch_add_explicit(&s_hist_at[wave][(kv.x >> shift) & 0xFFu], 1u, memory_order_relaxed);
            if ((kv.y & mask) == prefix) atomic_fetch_add_explicit(&s_hist_at[wave][(kv.y >> shift) & 0xFFu], 1u, memory_order_relaxed);
            if ((kv.z & mask) == prefix) atomic_fetch_add_explicit(&s_hist_at[wave][(kv.z >> shift) & 0xFFu], 1u, memory_order_relaxed);
            if ((kv.w & mask) == prefix) atomic_fetch_add_explicit(&s_hist_at[wave][(kv.w >> shift) & 0xFFu], 1u, memory_order_relaxed);
        }
        for (uint32_t i = tail_start + tid; i < n_vis; i += 256u) {
            const uint32_t key = scores_u32[i];
            if ((key & mask) == prefix) {
                atomic_fetch_add_explicit(&s_hist_at[wave][(key >> shift) & 0xFFu], 1u, memory_order_relaxed);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        const uint32_t rev_bkt = 255u - tid;
        uint32_t c = 0u;
        #pragma unroll
        for (uint32_t w = 0u; w < 8u; ++w) {
            c += atomic_load_explicit(&s_hist_at[w][rev_bkt], memory_order_relaxed);
        }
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
        if (rem_k == 0u) break;
    }

    const uint32_t thresh = s_thresh;
    uint32_t local_gt = 0u;
    uint32_t local_eq = 0u;
    if (tid < head_len) {
        const uint32_t k = scores_u32[tid];
        if (k > thresh) ++local_gt;
        else if (k == thresh) ++local_eq;
    }
    for (uint32_t vi = tid; vi < n_vec; vi += 256u) {
        const uint4 kv = scores_u4[vi];
        if (kv.x > thresh) ++local_gt; else if (kv.x == thresh) ++local_eq;
        if (kv.y > thresh) ++local_gt; else if (kv.y == thresh) ++local_eq;
        if (kv.z > thresh) ++local_gt; else if (kv.z == thresh) ++local_eq;
        if (kv.w > thresh) ++local_gt; else if (kv.w == thresh) ++local_eq;
    }
    for (uint32_t i = tail_start + tid; i < n_vis; i += 256u) {
        const uint32_t k = scores_u32[i];
        if (k > thresh) ++local_gt;
        else if (k == thresh) ++local_eq;
    }
    uint32_t total_gt = 0u;
    uint32_t total_eq = 0u;
    uint32_t gt_pos = hix2_metal::kir_metal_block_exc_scan_u32<256>(local_gt, tid, s_scan, &total_gt);
    uint32_t eq_pos = total_gt + hix2_metal::kir_metal_block_exc_scan_u32<256>(local_eq, tid, s_scan, &total_eq);
    if (tid == 0u) sel_counts[t] = min(total_gt + total_eq, max_sel);
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (tid < head_len) {
        const uint32_t k = scores_u32[tid];
        if (k > thresh) {
            if (gt_pos < max_sel) sel_blocks[gt_pos++] = tid;
        } else if (k == thresh) {
            if (eq_pos < max_sel) sel_blocks[eq_pos++] = tid;
        }
    }
    for (uint32_t vi = tid; vi < n_vec; vi += 256u) {
        const uint4 kv = scores_u4[vi];
        const uint32_t base_i = head_len + (vi << 2);
        if (kv.x > thresh) { if (gt_pos < max_sel) sel_blocks[gt_pos++] = base_i + 0u; }
        else if (kv.x == thresh) { if (eq_pos < max_sel) sel_blocks[eq_pos++] = base_i + 0u; }
        if (kv.y > thresh) { if (gt_pos < max_sel) sel_blocks[gt_pos++] = base_i + 1u; }
        else if (kv.y == thresh) { if (eq_pos < max_sel) sel_blocks[eq_pos++] = base_i + 1u; }
        if (kv.z > thresh) { if (gt_pos < max_sel) sel_blocks[gt_pos++] = base_i + 2u; }
        else if (kv.z == thresh) { if (eq_pos < max_sel) sel_blocks[eq_pos++] = base_i + 2u; }
        if (kv.w > thresh) { if (gt_pos < max_sel) sel_blocks[gt_pos++] = base_i + 3u; }
        else if (kv.w == thresh) { if (eq_pos < max_sel) sel_blocks[eq_pos++] = base_i + 3u; }
    }
    for (uint32_t i = tail_start + tid; i < n_vis; i += 256u) {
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

static inline float q4_dot_f16_u4_or_scalar(
    const device uint16_t* x_row,
    const device uint16_t* w_row,
    uint H,
    uint lane) {
    float acc = 0.0f;
    if ((H & 7u) == 0u && (((uint64_t(x_row) | uint64_t(w_row)) & 15ull) == 0ull)) {
        const uint nv4 = H >> 3;
        const device uint4* x4 = reinterpret_cast<const device uint4*>(x_row);
        const device uint4* w4 = reinterpret_cast<const device uint4*>(w_row);
        for (uint i = lane; i < nv4; i += 32u) {
            acc = hix2_dot_u4_f16(x4[i], w4[i], acc);
        }
        return simd_sum(acc);
    }
    for (uint i = lane; i < H; i += 32u) {
        acc = fma(hix2_h_bits2f(x_row[i]), hix2_h_bits2f(w_row[i]), acc);
    }
    return simd_sum(acc);
}

static inline void q4_router_select_wave32(
    const device float* logits_row,
    device uint32_t* oids,
    device float* owts,
    uint ne,
    uint top_k,
    uint norm_topk_prob,
    uint lane) {
    hix2_metal::kir_metal_router_select_wave32<16u, HIX2_QWEN4_ROUTER_NORM_BIT>(
        [&](uint32_t e) -> float { return logits_row[e]; },
        oids, owts, ne, top_k, norm_topk_prob, lane);
}

kernel void hix2_qwen4_router_logits_f32(
    constant Hix2Qwen4RouterLogitsArgs& args [[buffer(0)]],
    uint3 bg [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]]) {
    const uint wave = tid >> 5;
    const uint lane = tid & 31u;
    const uint e = bg.x * 8u + wave;
    const uint m_base = bg.y * 4u;
    if (e >= args.num_experts || m_base >= args.m_tokens) return;
    const uint rem_m = min(4u, args.m_tokens - m_base);
    const uint H = args.hidden_size;
    const device uint16_t* gw = reinterpret_cast<const device uint16_t*>(args.gate_w_va) + uint64_t(e) * H;
    const device uint16_t* x_base = reinterpret_cast<const device uint16_t*>(args.x_va) + uint64_t(m_base) * H;
    device float* out = reinterpret_cast<device float*>(args.out_logits_va);

    float acc[4] = { 0.0f, 0.0f, 0.0f, 0.0f };
    if ((H & 7u) == 0u && (((uint64_t(x_base) | uint64_t(gw)) & 15ull) == 0ull)) {
        const uint nv4 = H >> 3;
        const device uint4* w4 = reinterpret_cast<const device uint4*>(gw);
        if (rem_m == 1u) {
            const device uint4* x4 = reinterpret_cast<const device uint4*>(x_base);
            float a0 = 0.0f, a1 = 0.0f;
            uint i = lane;
            for (; i + 32u < nv4; i += 64u) {
                a0 = hix2_dot_u4_f16(x4[i], w4[i], a0);
                a1 = hix2_dot_u4_f16(x4[i + 32u], w4[i + 32u], a1);
            }
            for (; i < nv4; i += 32u) {
                a0 = hix2_dot_u4_f16(x4[i], w4[i], a0);
            }
            acc[0] = a0 + a1;
        } else {
            for (uint i = lane; i < nv4; i += 32u) {
                const uint4 wv = w4[i];
                for (uint mm = 0u; mm < rem_m; ++mm) {
                    const device uint4* xm = reinterpret_cast<const device uint4*>(x_base + uint64_t(mm) * H);
                    acc[mm] = hix2_dot_u4_f16(xm[i], wv, acc[mm]);
                }
            }
        }
    } else {
        for (uint i = lane; i < H; i += 32u) {
            const float wv = hix2_h_bits2f(gw[i]);
            for (uint mm = 0u; mm < rem_m; ++mm) {
                acc[mm] = fma(hix2_h_bits2f(x_base[uint64_t(mm) * H + i]), wv, acc[mm]);
            }
        }
    }
    for (uint mm = 0u; mm < rem_m; ++mm) {
        const float tot = simd_sum(acc[mm]);
        if (lane == 0u) out[uint64_t(m_base + mm) * args.num_experts + e] = tot;
    }
}

// Single-weight-read multi-M router logits (M = 2..8): 4 experts/TG (64 TGs on M5U = 100% cores), grid.y = 1.
kernel void hix2_qwen4_router_logits_m8_f32(
    constant Hix2Qwen4RouterLogitsArgs& args [[buffer(0)]],
    uint3 bg [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]]) {
    const uint wave = tid >> 5;
    const uint lane = tid & 31u;
    const uint e = bg.x * 4u + wave;
    const uint M = args.m_tokens;
    if (e >= args.num_experts || M == 0u || M > 8u) return;
    const uint H = args.hidden_size;
    const device uint16_t* gw = reinterpret_cast<const device uint16_t*>(args.gate_w_va) + uint64_t(e) * H;
    const device uint16_t* x_base = reinterpret_cast<const device uint16_t*>(args.x_va);
    device float* out = reinterpret_cast<device float*>(args.out_logits_va);

    float acc[8] = { 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f };
    if ((H & 7u) == 0u && (((uint64_t(x_base) | uint64_t(gw)) & 15ull) == 0ull)) {
        const uint nv4 = H >> 3;
        const device uint4* w4 = reinterpret_cast<const device uint4*>(gw);
        for (uint i = lane; i < nv4; i += 32u) {
            const uint4 wv = w4[i];
            #pragma unroll
            for (uint mm = 0u; mm < 8u; ++mm) {
                if (mm < M) {
                    const device uint4* xm = reinterpret_cast<const device uint4*>(x_base + uint64_t(mm) * H);
                    acc[mm] = hix2_dot_u4_f16(xm[i], wv, acc[mm]);
                }
            }
        }
    } else {
        for (uint i = lane; i < H; i += 32u) {
            const float wv = hix2_h_bits2f(gw[i]);
            for (uint mm = 0u; mm < M; ++mm) {
                acc[mm] = fma(hix2_h_bits2f(x_base[uint64_t(mm) * H + i]), wv, acc[mm]);
            }
        }
    }
    for (uint mm = 0u; mm < M; ++mm) {
        const float tot = simd_sum(acc[mm]);
        if (lane == 0u) out[uint64_t(mm) * args.num_experts + e] = tot;
    }
}

#if HIX2_METAL_HAS_NAX
// Metal 4 NAX split-K=32 FP16 router logits (M = 2..8, (H % 64) == 0).
// Grid: (ceil(E/32), 32, 1), Threadgroup: (64, 1, 1). Writes [32, M, E] partials to out_logits_va
// with zero atomics and zero memset; paired with hix2_qwen4_router_select_batch_sk32_f32.
kernel void hix2_qwen4_router_logits_nax_sk32_f32(
    constant Hix2Qwen4RouterLogitsArgs& args [[buffer(0)]],
    uint3 bg [[threadgroup_position_in_grid]]) {
    hix2_metal::kir_metal_nax_router_logits_sk_f32<32, 64, 2, 32>(
        args.x_va, args.gate_w_va, args.out_logits_va,
        args.m_tokens, args.hidden_size, args.num_experts, bg);
}
#endif

// Fused SK=32 partial-sum reduction + top-k router select (pairs with router_logits_nax_sk32_f32).
// Grid: (M, 1, 1), Threadgroup: (256, 1, 1). Thin wrapper over KIR helper in hix2_metal_nax.h.
kernel void hix2_qwen4_router_select_batch_sk32_f32(
    constant Hix2Qwen4RouterSelectArgs& args [[buffer(0)]],
    uint3 bg [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]]) {
    threadgroup float s_v[512];
    hix2_metal::kir_metal_router_select_sk_f32<32u, 256u, HIX2_QWEN4_ROUTER_NORM_BIT>(
        args.logits_va, args.out_ids_va, args.out_weights_va,
        args.m_tokens, args.num_experts, args.top_k, args.norm_topk_prob,
        bg.x, tid, s_v);
}

kernel void hix2_qwen4_router_select_f32(
    constant Hix2Qwen4RouterSelectArgs& args [[buffer(0)]],
    uint3 bg [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]]) {
    const uint t = bg.x;
    if (t >= args.m_tokens || args.num_experts == 0u || args.num_experts > 512u ||
        args.top_k == 0u || args.top_k > args.num_experts) return;
    const device float* lrow = reinterpret_cast<const device float*>(args.logits_va) + uint64_t(t) * args.num_experts;
    device uint32_t* oids = reinterpret_cast<device uint32_t*>(args.out_ids_va) + uint64_t(t) * args.top_k;
    device float* owts = reinterpret_cast<device float*>(args.out_weights_va) + uint64_t(t) * args.top_k;
    q4_router_select_wave32(lrow, oids, owts, args.num_experts, args.top_k, args.norm_topk_prob, tid & 31u);
}

kernel void hix2_qwen4_router_select_batch_f32(
    constant Hix2Qwen4RouterSelectArgs& args [[buffer(0)]],
    uint3 bg [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]]) {
    const uint wave = tid >> 5;
    const uint lane = tid & 31u;
    const uint t = bg.x * 4u + wave;
    if (t >= args.m_tokens || args.num_experts == 0u || args.num_experts > 512u ||
        args.top_k == 0u || args.top_k > args.num_experts) return;
    const device float* lrow = reinterpret_cast<const device float*>(args.logits_va) + uint64_t(t) * args.num_experts;
    device uint32_t* oids = reinterpret_cast<device uint32_t*>(args.out_ids_va) + uint64_t(t) * args.top_k;
    device float* owts = reinterpret_cast<device float*>(args.out_weights_va) + uint64_t(t) * args.top_k;
    q4_router_select_wave32(lrow, oids, owts, args.num_experts, args.top_k, args.norm_topk_prob, lane);
}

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
        const float acc = q4_dot_f16_u4_or_scalar(x_row, gw_base + uint64_t(e) * H, H, lane);
        if (lane == 0u) s_logits[e] = acc;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (wave == 0u) {
        float vals[16];
        float mx = -1.0e30f;
        #pragma unroll
        for (uint j = 0u; j < 16u; ++j) {
            const uint e = j * 32u + lane;
            const float v = (e < ne) ? s_logits[e] : -1.0e30f;
            vals[j] = v;
            mx = max(mx, v);
        }
        mx = simd_max(mx);
        float sum_e = 0.0f;
        #pragma unroll
        for (uint j = 0u; j < 16u; ++j) {
            const uint e = j * 32u + lane;
            const float p = (e < ne) ? exp(vals[j] - mx) : 0.0f;
            vals[j] = p;
            sum_e += p;
        }
        const float inv_s = 1.0f / max(simd_sum(sum_e), 1.0e-30f);
        #pragma unroll
        for (uint j = 0u; j < 16u; ++j) vals[j] *= inv_s;

        device uint32_t* oids = reinterpret_cast<device uint32_t*>(args.out_ids_va) + uint64_t(t) * args.top_k;
        device float* owts = reinterpret_cast<device float*>(args.out_weights_va) + uint64_t(t) * args.top_k;
        float sel_sum = 0.0f;
        for (uint k = 0u; k < args.top_k; ++k) {
            float best_v = -1.0f;
            uint best_i = 0xFFFFFFFFu;
            #pragma unroll
            for (uint j = 0u; j < 16u; ++j) {
                const uint e = j * 32u + lane;
                if (e < ne && (vals[j] > best_v || (vals[j] == best_v && e < best_i))) {
                    best_v = vals[j];
                    best_i = e;
                }
            }
            const float g_max = simd_max(best_v);
            const uint win_i = simd_min((best_v == g_max) ? best_i : 0xFFFFFFFFu);
            if (lane == 0u) {
                oids[k] = win_i;
                owts[k] = g_max;
            }
            sel_sum += g_max;
            #pragma unroll
            for (uint j = 0u; j < 16u; ++j) {
                if (j * 32u + lane == win_i) vals[j] = -2.0f;
            }
        }
        if ((args.norm_topk_prob & HIX2_QWEN4_ROUTER_NORM_BIT) != 0u && sel_sum > 0.0f && lane == 0u) {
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
    const device uint16_t* routed = reinterpret_cast<const device uint16_t*>(args.routed_outs_va) + uint64_t(t) * K * H;
    const device uint16_t* shared = reinterpret_cast<const device uint16_t*>(args.shared_out_va) + uint64_t(t) * H;
    const bool has_rw = (args.router_wts_va != 0ull);
    const device float* rw = has_rw ? (reinterpret_cast<const device float*>(args.router_wts_va) + uint64_t(t) * K) : nullptr;
    device uint16_t* out = reinterpret_cast<device uint16_t*>(args.out_va) + uint64_t(t) * H;

    const bool vec_ok = ((H & 7u) == 0u) &&
        (((uint64_t(x_row) | uint64_t(sg_w) | uint64_t(routed) | uint64_t(shared) | uint64_t(out)) & 15ull) == 0ull);
    if (vec_ok) {
        const uint nv4 = H >> 3;
        const device uint4* x4 = reinterpret_cast<const device uint4*>(x_row);
        const device uint4* sgw4 = reinterpret_cast<const device uint4*>(sg_w);
        float dot_sg = 0.0f;
        for (uint i = tid; i < nv4; i += 256u) {
            dot_sg = hix2_dot_u4_f16(x4[i], sgw4[i], dot_sg);
        }
        const float sg = 1.0f / (1.0f + exp(-hix2_metal::kir_metal_block_sum_f32<256>(dot_sg, tid, s_red)));
        const device uint4* sh4 = reinterpret_cast<const device uint4*>(shared);
        const device uint4* rt4 = reinterpret_cast<const device uint4*>(routed);
        device uint4* out4 = reinterpret_cast<device uint4*>(out);
        for (uint i = tid; i < nv4; i += 256u) {
            const uint4 sv = sh4[i];
            float a0, a1, a2, a3, a4, a5, a6, a7;
            hix2_unpack_h2_word(sv.x, a0, a1);
            hix2_unpack_h2_word(sv.y, a2, a3);
            hix2_unpack_h2_word(sv.z, a4, a5);
            hix2_unpack_h2_word(sv.w, a6, a7);
            a0 *= sg; a1 *= sg; a2 *= sg; a3 *= sg;
            a4 *= sg; a5 *= sg; a6 *= sg; a7 *= sg;
            for (uint k = 0u; k < K; ++k) {
                const float w = has_rw ? rw[k] : 1.0f;
                const uint4 rv = rt4[uint64_t(k) * nv4 + i];
                float r0, r1, r2, r3, r4, r5, r6, r7;
                hix2_unpack_h2_word(rv.x, r0, r1);
                hix2_unpack_h2_word(rv.y, r2, r3);
                hix2_unpack_h2_word(rv.z, r4, r5);
                hix2_unpack_h2_word(rv.w, r6, r7);
                a0 = fma(w, r0, a0); a1 = fma(w, r1, a1);
                a2 = fma(w, r2, a2); a3 = fma(w, r3, a3);
                a4 = fma(w, r4, a4); a5 = fma(w, r5, a5);
                a6 = fma(w, r6, a6); a7 = fma(w, r7, a7);
            }
            out4[i] = uint4(
                hix2_pack_h2_bits(a0, a1),
                hix2_pack_h2_bits(a2, a3),
                hix2_pack_h2_bits(a4, a5),
                hix2_pack_h2_bits(a6, a7));
        }
        return;
    }

    float dot_sg = 0.0f;
    for (uint i = tid; i < H; i += 256u) {
        dot_sg += hix2_h_bits2f(x_row[i]) * hix2_h_bits2f(sg_w[i]);
    }
    const float sg = 1.0f / (1.0f + exp(-hix2_metal::kir_metal_block_sum_f32<256>(dot_sg, tid, s_red)));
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

// ============================================================================
// Qwen4 MoE+HC fused combine+norm & MTP draft layer kernels (Metal 4 / SIMD32)
// Exact ABI & formula parity with kernels/hip/qwen4/qwen4_moe.hip & qwen4_mtp.hip.
// ============================================================================

struct Hix2Qwen4MoeHcCombineNormArgs {
    uint64_t x_va;
    uint64_t routed_outs_va;
    uint64_t shared_out_va;
    uint64_t shared_gate_w_va;
    uint64_t router_wts_va;
    uint64_t inj_logits_va;
    uint64_t s_io_va;
    uint64_t next_norm_w_va;
    uint64_t s_hat_out_va;
    uint32_t m_tokens;
    uint32_t hidden_size;
    uint32_t top_k;
    uint32_t hc_count;
    float inv_hc;
    float eps;
};
static_assert(sizeof(Hix2Qwen4MoeHcCombineNormArgs) == 96, "Hix2Qwen4MoeHcCombineNormArgs size");

struct Hix2Qwen4MtpGemmaNormArgs {
    uint64_t x_va;
    uint64_t weight_va;
    uint64_t out_va;
    uint32_t m_tokens;
    uint32_t dim;
    float eps;
    uint32_t pad;
};
static_assert(sizeof(Hix2Qwen4MtpGemmaNormArgs) == 40, "Hix2Qwen4MtpGemmaNormArgs size");

struct Hix2Qwen4MtpBroadcastAddArgs {
    uint64_t hidden_proj_va;
    uint64_t embed_proj_va;
    uint64_t out_va;
    uint32_t m_tokens;
    uint32_t hidden_size;
    uint32_t hc_count;
    uint32_t pad;
};
static_assert(sizeof(Hix2Qwen4MtpBroadcastAddArgs) == 40, "Hix2Qwen4MtpBroadcastAddArgs size");

struct Hix2Qwen4MtpDenseW8Args {
    uint64_t x_va;
    uint64_t w_u8_va;
    uint64_t w_scale_va;
    uint64_t out_va;
    uint32_t m_tokens;
    uint32_t n_rows;
    uint32_t k_cols;
    uint32_t pad;
};
static_assert(sizeof(Hix2Qwen4MtpDenseW8Args) == 48, "Hix2Qwen4MtpDenseW8Args size");

struct Hix2Qwen4MtpMoeGateUpW8Args {
    uint64_t x_va;
    uint64_t w13_u8_va;
    uint64_t w13_scale_va;
    uint64_t router_ids_va;
    uint64_t out_va;
    uint32_t m_tokens;
    uint32_t top_k;
    uint32_t hidden_size;
    uint32_t inter_size;
};
static_assert(sizeof(Hix2Qwen4MtpMoeGateUpW8Args) == 56, "Hix2Qwen4MtpMoeGateUpW8Args size");

struct Hix2Qwen4MtpMoeDownW8Args {
    uint64_t x_va;
    uint64_t w2_u8_va;
    uint64_t w2_scale_va;
    uint64_t router_ids_va;
    uint64_t out_va;
    uint32_t m_tokens;
    uint32_t top_k;
    uint32_t hidden_size;
    uint32_t inter_size;
};
static_assert(sizeof(Hix2Qwen4MtpMoeDownW8Args) == 56, "Hix2Qwen4MtpMoeDownW8Args size");

struct Hix2Qwen4MtpQ4LmArgmaxArgs {
    uint64_t x_va;
    uint64_t w_q4_va;
    uint64_t w_scale_va;
    uint64_t part_val_va;
    uint64_t part_idx_va;
    uint32_t vocab_local;
    uint32_t hidden_size;
    uint32_t col_off;
    uint32_t seed;
    uint32_t rot_in;
    uint32_t pad;
};
static_assert(sizeof(Hix2Qwen4MtpQ4LmArgmaxArgs) == 64, "Hix2Qwen4MtpQ4LmArgmaxArgs size");

struct Hix2Qwen4MtpEmbedGemmaNormArgs {
    uint64_t tok_ids_va;
    uint64_t row_i8_va;
    uint64_t row_scale_va;
    uint64_t norm_w_va;
    uint64_t out_va;
    uint32_t m_tokens;
    uint32_t hidden_size;
    uint32_t vocab_size;
    float eps;
};
static_assert(sizeof(Hix2Qwen4MtpEmbedGemmaNormArgs) == 56, "Hix2Qwen4MtpEmbedGemmaNormArgs size");

struct Hix2Qwen4MtpDenseGateUpSwigluW8Args {
    uint64_t x_va;
    uint64_t w_gate_u8_va;
    uint64_t w_gate_scale_va;
    uint64_t w_up_u8_va;
    uint64_t w_up_scale_va;
    uint64_t out_va;
    uint32_t m_tokens;
    uint32_t n_rows;
    uint32_t k_cols;
    uint32_t pad;
};
static_assert(sizeof(Hix2Qwen4MtpDenseGateUpSwigluW8Args) == 64, "Hix2Qwen4MtpDenseGateUpSwigluW8Args size");

static inline float hix2_mtp_silu(float x) {
    return x / (1.0f + exp2(-x * HIX2_LOG2E));
}

static inline float4 hix2_mtp_dot_w8_h4s8_f4(uint4 wv, half4 x0, half4 x1, half4 x2, half4 x3, float4 acc) {
    return hix2_metal::kir_metal_mtp_dot_w8_s8_f4(wv, x0, x1, x2, x3, acc);
}

static inline float hix2_mtp_dot_w8_u4_x2(uint4 wv, uint4 xa, uint4 xb, float acc) {
    const float4 d = hix2_mtp_dot_w8_h4s8_f4(
        wv,
        as_type<half4>(xa.xy),
        as_type<half4>(xa.zw),
        as_type<half4>(xb.xy),
        as_type<half4>(xb.zw),
        float4(0.0f));
    return acc + ((d.x + d.y) + (d.z + d.w));
}

static inline void hix2_mtp_dec_u8_u4_f16x8(uint4 wv, thread uint32_t (&d)[8]) {
    const uint32_t ww[4] = { wv.x, wv.y, wv.z, wv.w };
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        const uint32_t wb = ww[i];
        d[i * 2 + 0] = hix2_pack_h2_bits(float(int((wb >> 0) & 0xFFu) - 128), float(int((wb >> 8) & 0xFFu) - 128));
        d[i * 2 + 1] = hix2_pack_h2_bits(float(int((wb >> 16) & 0xFFu) - 128), float(int((wb >> 24) & 0xFFu) - 128));
    }
}

kernel void hix2_qwen4_moe_hc_combine_norm_f16(
    constant Hix2Qwen4MoeHcCombineNormArgs& args [[buffer(0)]],
    uint3 bg [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]]) {
    threadgroup float lds_red[8];
    threadgroup float s_rw[16];
    const uint t = bg.x;
    const uint c = bg.y;
    if (t >= args.m_tokens || c >= args.hc_count) return;

    const uint H = args.hidden_size;
    const uint K = args.top_k;
    const uint HC = args.hc_count;
    const device uint16_t* x_row = reinterpret_cast<const device uint16_t*>(args.x_va) + uint64_t(t) * H;
    const device uint16_t* sg_w = reinterpret_cast<const device uint16_t*>(args.shared_gate_w_va);
    float dot_sg = 0.0f;
    const bool vec_sg = ((H & 7u) == 0u) && (((args.x_va | args.shared_gate_w_va) & 15ull) == 0ull);
    if (vec_sg) {
        const device uint4* x4 = reinterpret_cast<const device uint4*>(x_row);
        const device uint4* sgw4 = reinterpret_cast<const device uint4*>(sg_w);
        const uint nv4 = H >> 3;
        for (uint i = tid; i < nv4; i += 256u) {
            dot_sg = hix2_dot_u4_f16(x4[i], sgw4[i], dot_sg);
        }
    } else {
        for (uint i = tid; i < H; i += 256u) {
            dot_sg = fma(float(as_type<half>(x_row[i])), float(as_type<half>(sg_w[i])), dot_sg);
        }
    }
    const float sg = 1.0f / (1.0f + exp2(-hix2_metal::kir_metal_block_sum_f32<256>(dot_sg, tid, lds_red) * HIX2_LOG2E));
    const float inj_v = float(as_type<half>(reinterpret_cast<const device uint16_t*>(args.inj_logits_va)[uint64_t(t) * HC + c])) * args.inv_hc;
    const float alpha = 2.0f / (1.0f + exp2(-inj_v * HIX2_LOG2E));

    const bool has_rw = (args.router_wts_va != 0ull);
    const device float* rw = has_rw ? (reinterpret_cast<const device float*>(args.router_wts_va) + uint64_t(t) * K) : nullptr;
    if (K <= 16u && tid < K) {
        s_rw[tid] = has_rw ? rw[tid] : 1.0f;
    }
    if (K <= 16u) threadgroup_barrier(mem_flags::mem_threadgroup);

    const device uint16_t* routed = reinterpret_cast<const device uint16_t*>(args.routed_outs_va) + uint64_t(t) * K * H;
    const device uint16_t* shared = reinterpret_cast<const device uint16_t*>(args.shared_out_va) + uint64_t(t) * H;
    const uint64_t stream_off = (uint64_t(t) * HC + c) * H;
    device uint16_t* s_io = reinterpret_cast<device uint16_t*>(args.s_io_va) + stream_off;
    const device uint16_t* nw = (args.next_norm_w_va != 0ull)
        ? (reinterpret_cast<const device uint16_t*>(args.next_norm_w_va) + uint64_t(c) * H)
        : nullptr;
    device uint16_t* s_hat = (args.next_norm_w_va != 0ull)
        ? (reinterpret_cast<device uint16_t*>(args.s_hat_out_va) + stream_off)
        : nullptr;

    float sq = 0.0f;
    for (uint i = tid; i < H; i += 256u) {
        float acc = sg * float(as_type<half>(shared[i]));
        for (uint k = 0u; k < K; ++k) {
            const float w = (K <= 16u) ? s_rw[k] : (has_rw ? rw[k] : 1.0f);
            acc = fma(w, float(as_type<half>(routed[uint64_t(k) * H + i])), acc);
        }
        const float sub = float(as_type<half>(hix2_f2h_bits(acc)));
        const float sv = float(as_type<half>(s_io[i])) + alpha * sub;
        s_io[i] = hix2_f2h_bits(sv);
        if (nw != nullptr) {
            const float sr = float(as_type<half>(hix2_f2h_bits(sv)));
            sq = fma(sr, sr, sq);
        }
    }
    if (nw != nullptr) {
        const float inv_rms = rsqrt(hix2_metal::kir_metal_block_sum_f32<256>(sq, tid, lds_red) / float(H) + args.eps);
        for (uint i = tid; i < H; i += 256u) {
            const float sr = float(as_type<half>(s_io[i]));
            const float w = float(as_type<half>(nw[i]));
            s_hat[i] = hix2_f2h_bits((sr * inv_rms) * w);
        }
    }
}

kernel void hix2_qwen4_mtp_gemma_rmsnorm_f16(
    constant Hix2Qwen4MtpGemmaNormArgs& args [[buffer(0)]],
    uint3 bg [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]]) {
    threadgroup float s_red[8];
    const uint t = bg.x;
    if (t >= args.m_tokens || args.dim == 0u) return;
    const uint dim = args.dim;
    const device uint16_t* x_row = reinterpret_cast<const device uint16_t*>(args.x_va) + uint64_t(t) * dim;
    const device uint16_t* w_ptr = reinterpret_cast<const device uint16_t*>(args.weight_va);
    device uint16_t* out_row = reinterpret_cast<device uint16_t*>(args.out_va) + uint64_t(t) * dim;
    const bool vec_ok = ((dim & 7u) == 0u) &&
        (((args.x_va | args.weight_va | args.out_va) & 15ull) == 0ull);
    float ss = 0.0f;
    if (vec_ok) {
        const device uint4* x4 = reinterpret_cast<const device uint4*>(x_row);
        const uint nv4 = dim >> 3;
        for (uint i = tid; i < nv4; i += 256u) {
            const uint4 xv = x4[i];
            const uint32_t xw[4] = { xv.x, xv.y, xv.z, xv.w };
            #pragma unroll
            for (int p = 0; p < 4; ++p) {
                float a, b;
                hix2_unpack_h2_word(xw[p], a, b);
                ss = fma(a, a, fma(b, b, ss));
            }
        }
    } else {
        for (uint i = tid; i < dim; i += 256u) {
            const float x = float(as_type<half>(x_row[i]));
            ss = fma(x, x, ss);
        }
    }
    const float inv_rms = rsqrt(hix2_metal::kir_metal_block_sum_f32<256>(ss, tid, s_red) / float(dim) + args.eps);
    if (vec_ok) {
        const device uint4* x4 = reinterpret_cast<const device uint4*>(x_row);
        const device uint4* w4 = reinterpret_cast<const device uint4*>(w_ptr);
        device uint4* o4 = reinterpret_cast<device uint4*>(out_row);
        const uint nv4 = dim >> 3;
        for (uint i = tid; i < nv4; i += 256u) {
            const uint4 xv = x4[i];
            const uint4 wv = w4[i];
            const uint32_t xw[4] = { xv.x, xv.y, xv.z, xv.w };
            const uint32_t ww[4] = { wv.x, wv.y, wv.z, wv.w };
            uint32_t ow[4];
            #pragma unroll
            for (int p = 0; p < 4; ++p) {
                float x0, x1, w0, w1;
                hix2_unpack_h2_word(xw[p], x0, x1);
                hix2_unpack_h2_word(ww[p], w0, w1);
                ow[p] = hix2_pack_h2_bits((x0 * inv_rms) * (1.0f + w0), (x1 * inv_rms) * (1.0f + w1));
            }
            o4[i] = uint4(ow[0], ow[1], ow[2], ow[3]);
        }
    } else {
        for (uint i = tid; i < dim; i += 256u) {
            const float x = float(as_type<half>(x_row[i]));
            const float w = float(as_type<half>(w_ptr[i]));
            out_row[i] = hix2_f2h_bits((x * inv_rms) * (1.0f + w));
        }
    }
}

kernel void hix2_qwen4_mtp_broadcast_add_f16(
    constant Hix2Qwen4MtpBroadcastAddArgs& args [[buffer(0)]],
    uint3 bg [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]]) {
    const uint H = args.hidden_size;
    const uint HC = args.hc_count;
    if (H == 0u || HC == 0u || args.m_tokens == 0u) return;
    const uint64_t total = uint64_t(args.m_tokens) * HC * H;
    const device uint16_t* hp = reinterpret_cast<const device uint16_t*>(args.hidden_proj_va);
    const device uint16_t* ep = reinterpret_cast<const device uint16_t*>(args.embed_proj_va);
    device uint16_t* out = reinterpret_cast<device uint16_t*>(args.out_va);
    const uint64_t gid = uint64_t(bg.x) * 256ull + tid;
    const bool vec_ok = ((H & 7u) == 0u) &&
        (((args.hidden_proj_va | args.embed_proj_va | args.out_va) & 15ull) == 0ull);
    if (vec_ok) {
        const uint64_t total_v4 = total >> 3;
        if (gid >= total_v4) return;
        const uint hv4 = H >> 3;
        const uint64_t stream_v4 = uint64_t(HC) * hv4;
        const uint64_t t = gid / stream_v4;
        const uint col_v4 = uint(gid - t * stream_v4) % hv4;
        const uint4 hv = reinterpret_cast<const device uint4*>(hp)[gid];
        const uint4 ev = reinterpret_cast<const device uint4*>(ep)[t * hv4 + col_v4];
        const uint32_t hw[4] = { hv.x, hv.y, hv.z, hv.w };
        const uint32_t ew[4] = { ev.x, ev.y, ev.z, ev.w };
        uint32_t ow[4];
        #pragma unroll
        for (int p = 0; p < 4; ++p) {
            float a0, a1, b0, b1;
            hix2_unpack_h2_word(hw[p], a0, a1);
            hix2_unpack_h2_word(ew[p], b0, b1);
            ow[p] = hix2_pack_h2_bits(a0 + b0, a1 + b1);
        }
        reinterpret_cast<device uint4*>(out)[gid] = uint4(ow[0], ow[1], ow[2], ow[3]);
        return;
    }
    if (gid >= total) return;
    const uint64_t stream_stride = uint64_t(HC) * H;
    const uint64_t t = gid / stream_stride;
    const uint col = uint(gid % H);
    out[gid] = hix2_f2h_bits(float(as_type<half>(hp[gid])) + float(as_type<half>(ep[t * H + col])));
}

kernel void hix2_qwen4_mtp_embed_gemma_norm_f16(
    constant Hix2Qwen4MtpEmbedGemmaNormArgs& args [[buffer(0)]],
    uint3 bg [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]]) {
    threadgroup float s_red[8];
    const uint t = bg.x;
    const uint H = args.hidden_size;
    if (t >= args.m_tokens || H == 0u) return;
    const uint tok = reinterpret_cast<const device uint32_t*>(args.tok_ids_va)[t];
    if (tok >= args.vocab_size) return;
    const float sc = float(as_type<half>(reinterpret_cast<const device uint16_t*>(args.row_scale_va)[tok]));
    const device int8_t* q_row = reinterpret_cast<const device int8_t*>(args.row_i8_va) + uint64_t(tok) * H;
    const device uint16_t* w_ptr = reinterpret_cast<const device uint16_t*>(args.norm_w_va);
    device uint16_t* out_row = reinterpret_cast<device uint16_t*>(args.out_va) + uint64_t(t) * H;
    float ss = 0.0f;
    for (uint i = tid; i < H; i += 256u) {
        const float x = float(as_type<half>(hix2_f2h_bits(float(q_row[i]) * sc)));
        ss = fma(x, x, ss);
    }
    const float inv_rms = rsqrt(hix2_metal::kir_metal_block_sum_f32<256>(ss, tid, s_red) / float(H) + args.eps);
    for (uint i = tid; i < H; i += 256u) {
        const float x = float(as_type<half>(hix2_f2h_bits(float(q_row[i]) * sc)));
        const float w = float(as_type<half>(w_ptr[i]));
        out_row[i] = hix2_f2h_bits((x * inv_rms) * (1.0f + w));
    }
}

template <bool IsSwiglu>
static inline void mtp_dense_w8_small_m_impl(
    uint m_tokens,
    uint n_rows,
    uint k_cols,
    uint64_t x_va,
    uint64_t wg_u8_va,
    uint64_t wg_scale_va,
    uint64_t wu_u8_va,
    uint64_t wu_scale_va,
    uint64_t out_va,
    uint3 bg,
    uint tid) {
    const uint m_base = bg.y * 4u;
    if (m_base >= m_tokens || n_rows == 0u || k_cols == 0u) return;
    const uint rem_m = m_tokens - m_base;
    const uint n_m = (rem_m < 4u) ? rem_m : 4u;
    const uint wave = tid >> 5;
    const uint lane = tid & 31u;
    const uint row = bg.x * 4u + wave;
    if (row >= n_rows) return;

    const uint K = k_cols;
    const device uint16_t* x_base = reinterpret_cast<const device uint16_t*>(x_va) + uint64_t(m_base) * K;
    const device uint8_t* wg_row = reinterpret_cast<const device uint8_t*>(wg_u8_va) + uint64_t(row) * K;
    const device uint8_t* wu_row = IsSwiglu ? (reinterpret_cast<const device uint8_t*>(wu_u8_va) + uint64_t(row) * K) : nullptr;
    const float sc_g = reinterpret_cast<const device float*>(wg_scale_va)[row];
    const float sc_u = IsSwiglu ? reinterpret_cast<const device float*>(wu_scale_va)[row] : 0.0f;
    device uint16_t* out_base = reinterpret_cast<device uint16_t*>(out_va);

    const bool vec_ok = ((K & 15u) == 0u) &&
        (((x_va | wg_u8_va | (IsSwiglu ? wu_u8_va : 0ull)) & 15ull) == 0ull);

    float acc_g[4] = { 0.0f, 0.0f, 0.0f, 0.0f };
    float acc_u[4] = { 0.0f, 0.0f, 0.0f, 0.0f };
    if (vec_ok) {
        const uint n_v4_w = K >> 4;
        const device uint4* wg4 = reinterpret_cast<const device uint4*>(wg_row);
        const device uint4* wu4 = IsSwiglu ? reinterpret_cast<const device uint4*>(wu_row) : nullptr;
        if (n_m == 1u) {
            const device uint4* x4 = reinterpret_cast<const device uint4*>(x_base);
            float4 ag4 = float4(0.0f), au4 = float4(0.0f);
            for (uint kw = lane; kw < n_v4_w; kw += 32u) {
                const uint4 xa = x4[kw * 2u + 0u];
                const uint4 xb = x4[kw * 2u + 1u];
                const half4 x0 = as_type<half4>(xa.xy), x1 = as_type<half4>(xa.zw);
                const half4 x2 = as_type<half4>(xb.xy), x3 = as_type<half4>(xb.zw);
                ag4 = hix2_mtp_dot_w8_h4s8_f4(wg4[kw], x0, x1, x2, x3, ag4);
                if (IsSwiglu) {
                    au4 = hix2_mtp_dot_w8_h4s8_f4(wu4[kw], x0, x1, x2, x3, au4);
                }
            }
            const float sg = simd_sum((ag4.x + ag4.y) + (ag4.z + ag4.w)) * sc_g;
            const float su = IsSwiglu ? (simd_sum((au4.x + au4.y) + (au4.z + au4.w)) * sc_u) : 0.0f;
            if (lane == 0u) {
                out_base[uint64_t(m_base) * n_rows + row] = IsSwiglu
                    ? hix2_f2h_bits(hix2_mtp_silu(sg) * su)
                    : hix2_f2h_bits(sg);
            }
            return;
        }
        if (n_m == 4u) {
            float4 ag4[4] = { float4(0.0f), float4(0.0f), float4(0.0f), float4(0.0f) };
            float4 au4[4] = { float4(0.0f), float4(0.0f), float4(0.0f), float4(0.0f) };
            for (uint kw = lane; kw < n_v4_w; kw += 32u) {
                const uint4 gv = wg4[kw];
                const uint4 uv = IsSwiglu ? wu4[kw] : uint4(0u);
                #pragma unroll
                for (uint b = 0u; b < 4u; ++b) {
                    const device uint4* x4 = reinterpret_cast<const device uint4*>(x_base + uint64_t(b) * K);
                    const uint4 xa = x4[kw * 2u + 0u];
                    const uint4 xb = x4[kw * 2u + 1u];
                    const half4 x0 = as_type<half4>(xa.xy), x1 = as_type<half4>(xa.zw);
                    const half4 x2 = as_type<half4>(xb.xy), x3 = as_type<half4>(xb.zw);
                    ag4[b] = hix2_mtp_dot_w8_h4s8_f4(gv, x0, x1, x2, x3, ag4[b]);
                    if (IsSwiglu) {
                        au4[b] = hix2_mtp_dot_w8_h4s8_f4(uv, x0, x1, x2, x3, au4[b]);
                    }
                }
            }
            #pragma unroll
            for (uint b = 0u; b < 4u; ++b) {
                const float sg = simd_sum((ag4[b].x + ag4[b].y) + (ag4[b].z + ag4[b].w)) * sc_g;
                const float su = IsSwiglu ? (simd_sum((au4[b].x + au4[b].y) + (au4[b].z + au4[b].w)) * sc_u) : 0.0f;
                if (lane == 0u) {
                    out_base[uint64_t(m_base + b) * n_rows + row] = IsSwiglu
                        ? hix2_f2h_bits(hix2_mtp_silu(sg) * su)
                        : hix2_f2h_bits(sg);
                }
            }
            return;
        }
        float4 ag4[4] = { float4(0.0f), float4(0.0f), float4(0.0f), float4(0.0f) };
        float4 au4[4] = { float4(0.0f), float4(0.0f), float4(0.0f), float4(0.0f) };
        for (uint kw = lane; kw < n_v4_w; kw += 32u) {
            const uint4 gv = wg4[kw];
            const uint4 uv = IsSwiglu ? wu4[kw] : uint4(0u);
            for (uint b = 0u; b < n_m; ++b) {
                const device uint4* x4 = reinterpret_cast<const device uint4*>(x_base + uint64_t(b) * K);
                const uint4 xa = x4[kw * 2u + 0u];
                const uint4 xb = x4[kw * 2u + 1u];
                const half4 x0 = as_type<half4>(xa.xy), x1 = as_type<half4>(xa.zw);
                const half4 x2 = as_type<half4>(xb.xy), x3 = as_type<half4>(xb.zw);
                ag4[b] = hix2_mtp_dot_w8_h4s8_f4(gv, x0, x1, x2, x3, ag4[b]);
                if (IsSwiglu) {
                    au4[b] = hix2_mtp_dot_w8_h4s8_f4(uv, x0, x1, x2, x3, au4[b]);
                }
            }
        }
        for (uint b = 0u; b < n_m; ++b) {
            const float sg = simd_sum((ag4[b].x + ag4[b].y) + (ag4[b].z + ag4[b].w)) * sc_g;
            const float su = IsSwiglu ? (simd_sum((au4[b].x + au4[b].y) + (au4[b].z + au4[b].w)) * sc_u) : 0.0f;
            if (lane == 0u) {
                out_base[uint64_t(m_base + b) * n_rows + row] = IsSwiglu
                    ? hix2_f2h_bits(hix2_mtp_silu(sg) * su)
                    : hix2_f2h_bits(sg);
            }
        }
        return;
    } else {
        for (uint k = lane; k < K; k += 32u) {
            const float wg = float(int(wg_row[k]) - 128);
            const float wu = IsSwiglu ? float(int(wu_row[k]) - 128) : 0.0f;
            for (uint b = 0u; b < n_m; ++b) {
                const float xv = float(as_type<half>(x_base[uint64_t(b) * K + k]));
                acc_g[b] = fma(xv, wg, acc_g[b]);
                if (IsSwiglu) acc_u[b] = fma(xv, wu, acc_u[b]);
            }
        }
    }

    for (uint b = 0u; b < n_m; ++b) {
        const float sg = simd_sum(acc_g[b]) * sc_g;
        const float su = IsSwiglu ? (simd_sum(acc_u[b]) * sc_u) : 0.0f;
        if (lane == 0u) {
            out_base[uint64_t(m_base + b) * n_rows + row] = IsSwiglu
                ? hix2_f2h_bits(hix2_mtp_silu(sg) * su)
                : hix2_f2h_bits(sg);
        }
    }
}

kernel void hix2_qwen4_mtp_dense_w8a16(
    constant Hix2Qwen4MtpDenseW8Args& args [[buffer(0)]],
    uint3 bg [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]]) {
    mtp_dense_w8_small_m_impl<false>(
        args.m_tokens, args.n_rows, args.k_cols,
        args.x_va, args.w_u8_va, args.w_scale_va, 0ull, 0ull, args.out_va, bg, tid);
}

kernel void hix2_qwen4_mtp_dense_gate_up_swiglu_w8a16(
    constant Hix2Qwen4MtpDenseGateUpSwigluW8Args& args [[buffer(0)]],
    uint3 bg [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]]) {
    mtp_dense_w8_small_m_impl<true>(
        args.m_tokens, args.n_rows, args.k_cols,
        args.x_va, args.w_gate_u8_va, args.w_gate_scale_va,
        args.w_up_u8_va, args.w_up_scale_va, args.out_va, bg, tid);
}

kernel void hix2_qwen4_mtp_dense_w8a16_prefill(
    constant Hix2Qwen4MtpDenseW8Args& args [[buffer(0)]],
    uint3 bg [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]]) {
    const uint n_base = bg.x * 64u;
    const uint m_base = bg.y * 64u;
    if (m_base >= args.m_tokens || n_base >= args.n_rows || args.k_cols == 0u) return;

    const uint M = args.m_tokens;
    const uint N = args.n_rows;
    const uint K = args.k_cols;
    const uint wave = tid >> 5;
    const uint lane = tid & 31u;
    const uint wm = wave >> 1;
    const uint wn = wave & 1u;
    const uint lm = lane >> 3;
    const uint ln = lane & 7u;

    threadgroup uint32_t s_x[64][16];
    threadgroup uint32_t s_w[64][16];
    threadgroup float s_scale[64];

    const device float* w_scales = reinterpret_cast<const device float*>(args.w_scale_va);
    if (tid < 64u) {
        const uint gn = n_base + tid;
        s_scale[tid] = (gn < N) ? w_scales[gn] : 0.0f;
    }
    const bool vec_ok = ((K & 15u) == 0u) && (((args.x_va | args.w_u8_va) & 15ull) == 0ull);
    const device uint16_t* x_ptr = reinterpret_cast<const device uint16_t*>(args.x_va);
    const device uint8_t* w_ptr = reinterpret_cast<const device uint8_t*>(args.w_u8_va);
    device uint16_t* out_ptr = reinterpret_cast<device uint16_t*>(args.out_va);

    float acc[4][4] = {};
    const uint ld_x_row = tid >> 2;
    const uint ld_x_h2 = (tid & 3u) * 4u;
    const uint ld_x_k = ld_x_h2 * 2u;
    const uint ld_w_row = tid >> 1;
    const uint ld_w_k16 = (tid & 1u) * 16u;
    const uint ld_w_h2 = (tid & 1u) * 8u;

    for (uint k_base = 0u; k_base < K; k_base += 32u) {
        const uint gm_ld = m_base + ld_x_row;
        const uint gk_x = k_base + ld_x_k;
        uint4 xv = uint4(0u);
        if (gm_ld < M && gk_x < K) {
            if (vec_ok && gk_x + 8u <= K) {
                xv = *reinterpret_cast<const device uint4*>(x_ptr + uint64_t(gm_ld) * K + gk_x);
            } else {
                uint32_t tmp[4] = {};
                const device uint16_t* xr = x_ptr + uint64_t(gm_ld) * K + gk_x;
                for (uint p = 0u; p < 4u; ++p) {
                    const uint k0 = gk_x + p * 2u;
                    const uint32_t a = (k0 < K) ? uint32_t(xr[p * 2u + 0u]) : 0u;
                    const uint32_t b = (k0 + 1u < K) ? uint32_t(xr[p * 2u + 1u]) : 0u;
                    tmp[p] = a | (b << 16);
                }
                xv = uint4(tmp[0], tmp[1], tmp[2], tmp[3]);
            }
        }
        *reinterpret_cast<threadgroup uint4*>(&s_x[ld_x_row][ld_x_h2]) = xv;

        if (tid < 128u) {
            const uint gn_ld = n_base + ld_w_row;
            const uint gk_w = k_base + ld_w_k16;
            uint4 d_lo = uint4(0u), d_hi = uint4(0u);
            if (gn_ld < N && gk_w < K) {
                if (vec_ok && gk_w + 16u <= K) {
                    const uint4 wv = *reinterpret_cast<const device uint4*>(w_ptr + uint64_t(gn_ld) * K + gk_w);
                    uint32_t d[8];
                    hix2_mtp_dec_u8_u4_f16x8(wv, d);
                    d_lo = uint4(d[0], d[1], d[2], d[3]);
                    d_hi = uint4(d[4], d[5], d[6], d[7]);
                } else {
                    uint32_t tmp[8] = {};
                    const device uint8_t* wr = w_ptr + uint64_t(gn_ld) * K + gk_w;
                    for (uint p = 0u; p < 8u; ++p) {
                        const uint k0 = gk_w + p * 2u;
                        const uint32_t a = (k0 < K) ? uint32_t(hix2_f2h_bits(float(int(wr[p * 2u + 0u]) - 128))) : 0u;
                        const uint32_t b = (k0 + 1u < K) ? uint32_t(hix2_f2h_bits(float(int(wr[p * 2u + 1u]) - 128))) : 0u;
                        tmp[p] = a | (b << 16);
                    }
                    d_lo = uint4(tmp[0], tmp[1], tmp[2], tmp[3]);
                    d_hi = uint4(tmp[4], tmp[5], tmp[6], tmp[7]);
                }
            }
            *reinterpret_cast<threadgroup uint4*>(&s_w[ld_w_row][ld_w_h2 + 0u]) = d_lo;
            *reinterpret_cast<threadgroup uint4*>(&s_w[ld_w_row][ld_w_h2 + 4u]) = d_hi;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        for (uint kk = 0u; kk < 16u; kk += 2u) {
            uint2 xf[4];
            #pragma unroll
            for (uint mi = 0u; mi < 4u; ++mi) {
                xf[mi] = *reinterpret_cast<const threadgroup uint2*>(&s_x[wm * 16u + mi * 4u + lm][kk]);
            }
            #pragma unroll
            for (uint ni = 0u; ni < 4u; ++ni) {
                const uint2 wf = *reinterpret_cast<const threadgroup uint2*>(&s_w[wn * 32u + ni * 8u + ln][kk]);
                #pragma unroll
                for (uint mi = 0u; mi < 4u; ++mi) {
                    acc[mi][ni] = hix2_dot2_u32(xf[mi].x, wf.x, acc[mi][ni]);
                    acc[mi][ni] = hix2_dot2_u32(xf[mi].y, wf.y, acc[mi][ni]);
                }
            }
        }
        if (k_base + 32u < K) threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    #pragma unroll
    for (uint ni = 0u; ni < 4u; ++ni) {
        const uint ln_local = wn * 32u + ni * 8u + ln;
        const uint gn = n_base + ln_local;
        if (gn < N) {
            const float sc = s_scale[ln_local];
            #pragma unroll
            for (uint mi = 0u; mi < 4u; ++mi) {
                const uint gm = m_base + wm * 16u + mi * 4u + lm;
                if (gm < M) {
                    out_ptr[uint64_t(gm) * N + gn] = hix2_f2h_bits(acc[mi][ni] * sc);
                }
            }
        }
    }
}

kernel void hix2_qwen4_mtp_moe_gate_up_swiglu_w8a16(
    constant Hix2Qwen4MtpMoeGateUpW8Args& args [[buffer(0)]],
    uint3 bg [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]]) {
    const uint pair = bg.y;
    if (pair >= args.m_tokens * args.top_k) return;
    const uint wave = tid >> 5;
    const uint lane = tid & 31u;
    const uint row = bg.x * 2u + wave;
    if (row >= args.inter_size) return;

    const uint tok = pair / args.top_k;
    const uint eid = reinterpret_cast<const device uint32_t*>(args.router_ids_va)[pair];
    const uint64_t H = args.hidden_size;
    const uint64_t inter = args.inter_size;
    const device uint16_t* x_row = reinterpret_cast<const device uint16_t*>(args.x_va) + uint64_t(tok) * H;
    const uint64_t exp_base = uint64_t(eid) * (2ull * inter) * H;
    const device uint8_t* wg_row = reinterpret_cast<const device uint8_t*>(args.w13_u8_va) + exp_base + uint64_t(row) * H;
    const device uint8_t* wu_row = reinterpret_cast<const device uint8_t*>(args.w13_u8_va) + exp_base + uint64_t(inter + row) * H;

    float acc_g = 0.0f, acc_u = 0.0f;
    const bool vec_ok = ((args.hidden_size & 15u) == 0u) &&
        (((args.x_va | uint64_t(wg_row) | uint64_t(wu_row)) & 15ull) == 0ull);
    if (vec_ok) {
        const device uint4* x4 = reinterpret_cast<const device uint4*>(x_row);
        const device uint4* wg4 = reinterpret_cast<const device uint4*>(wg_row);
        const device uint4* wu4 = reinterpret_cast<const device uint4*>(wu_row);
        const uint n_v4_w = args.hidden_size >> 4;
        for (uint kw = lane; kw < n_v4_w; kw += 32u) {
            const uint4 xa = x4[kw * 2u + 0u];
            const uint4 xb = x4[kw * 2u + 1u];
            acc_g = hix2_mtp_dot_w8_u4_x2(wg4[kw], xa, xb, acc_g);
            acc_u = hix2_mtp_dot_w8_u4_x2(wu4[kw], xa, xb, acc_u);
        }
    } else {
        for (uint k = lane; k < args.hidden_size; k += 32u) {
            const float xv = float(as_type<half>(x_row[k]));
            acc_g = fma(xv, float(int(wg_row[k]) - 128), acc_g);
            acc_u = fma(xv, float(int(wu_row[k]) - 128), acc_u);
        }
    }
    acc_g = simd_sum(acc_g);
    acc_u = simd_sum(acc_u);
    if (lane == 0u) {
        const device float* sc_base = reinterpret_cast<const device float*>(args.w13_scale_va) + uint64_t(eid) * (2ull * inter);
        const float g = acc_g * sc_base[row];
        const float u = acc_u * sc_base[inter + row];
        reinterpret_cast<device uint16_t*>(args.out_va)[uint64_t(pair) * inter + row] =
            hix2_f2h_bits(hix2_mtp_silu(g) * u);
    }
}

kernel void hix2_qwen4_mtp_moe_gate_up_swiglu_w8a16_r2w4(
    constant Hix2Qwen4MtpMoeGateUpW8Args& args [[buffer(0)]],
    uint3 bg [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]]) {
    hix2_metal::kir_metal_mtp_moe_gate_up_swiglu_w8_r2w4(
        args.x_va, args.w13_u8_va, args.w13_scale_va, args.router_ids_va, args.out_va,
        args.m_tokens, args.top_k, args.hidden_size, args.inter_size, bg, tid);
}

kernel void hix2_qwen4_mtp_moe_down_w8a16(
    constant Hix2Qwen4MtpMoeDownW8Args& args [[buffer(0)]],
    uint3 bg [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]]) {
    const uint pair = bg.y;
    if (pair >= args.m_tokens * args.top_k) return;
    const uint wave = tid >> 5;
    const uint lane = tid & 31u;
    const uint row = bg.x * 2u + wave;
    if (row >= args.hidden_size) return;

    const uint eid = reinterpret_cast<const device uint32_t*>(args.router_ids_va)[pair];
    const uint64_t H = args.hidden_size;
    const uint64_t inter = args.inter_size;
    const device uint16_t* x_row = reinterpret_cast<const device uint16_t*>(args.x_va) + uint64_t(pair) * inter;
    const device uint8_t* w_row = reinterpret_cast<const device uint8_t*>(args.w2_u8_va) + (uint64_t(eid) * H + row) * inter;

    float acc = 0.0f;
    const bool vec_ok = ((args.inter_size & 15u) == 0u) &&
        (((args.x_va | uint64_t(w_row)) & 15ull) == 0ull);
    if (vec_ok) {
        const device uint4* x4 = reinterpret_cast<const device uint4*>(x_row);
        const device uint4* w4 = reinterpret_cast<const device uint4*>(w_row);
        const uint n_v4_w = args.inter_size >> 4;
        for (uint kw = lane; kw < n_v4_w; kw += 32u) {
            acc = hix2_mtp_dot_w8_u4_x2(w4[kw], x4[kw * 2u + 0u], x4[kw * 2u + 1u], acc);
        }
    } else {
        for (uint k = lane; k < args.inter_size; k += 32u) {
            acc = fma(float(as_type<half>(x_row[k])), float(int(w_row[k]) - 128), acc);
        }
    }
    acc = simd_sum(acc);
    if (lane == 0u) {
        const float sc = reinterpret_cast<const device float*>(args.w2_scale_va)[uint64_t(eid) * H + row];
        reinterpret_cast<device uint16_t*>(args.out_va)[uint64_t(pair) * H + row] = hix2_f2h_bits(acc * sc);
    }
}

kernel void hix2_qwen4_mtp_q4_lm_argmax_part(
    constant Hix2Qwen4MtpQ4LmArgmaxArgs& args [[buffer(0)]],
    uint3 bg [[threadgroup_position_in_grid]],
    uint3 grid [[threadgroups_per_grid]],
    uint tid [[thread_index_in_threadgroup]]) {
    const uint H = args.hidden_size;
    if (H == 0u || H > 4096u || (H & 127u) != 0u || args.vocab_local == 0u) return;

    // Pre-permuted FP16 activations matching uint4 nibble pairs (e0,e2),(e1,e3),(e4,e6),(e5,e7)
    // so Apple Silicon runs coalesced 16B loads + magic-half2 FMA instead of emulated char4 dot.
    threadgroup half2 s_x2[2048];
    threadgroup float s_val[8];
    threadgroup uint32_t s_idx[8];

    const uint cta = bg.x;
    const uint grid_x = grid.x;
    const uint wave = tid >> 5;
    const uint lane = tid & 31u;
    const uint tiles = H >> 7;
    const device uint16_t* x_ptr = reinterpret_cast<const device uint16_t*>(args.x_va);

    for (uint slot = 0u; slot < 4u; ++slot) {
        const uint t = slot * 8u + wave;
        if (t < tiles) {
            const uint base_c = t * 128u + lane * 4u;
            const uint2 xv = *reinterpret_cast<const device uint2*>(x_ptr + base_c);
            float r0, r1, r2, r3;
            hix2_unpack_h2_word(xv.x, r0, r1);
            hix2_unpack_h2_word(xv.y, r2, r3);
            if (args.rot_in == 128u) {
                r0 *= hix2_metal::kir_metal_pw_sign_f32(args.col_off + base_c + 0u, args.seed);
                r1 *= hix2_metal::kir_metal_pw_sign_f32(args.col_off + base_c + 1u, args.seed);
                r2 *= hix2_metal::kir_metal_pw_sign_f32(args.col_off + base_c + 2u, args.seed);
                r3 *= hix2_metal::kir_metal_pw_sign_f32(args.col_off + base_c + 3u, args.seed);
                hix2_metal::kir_metal_fwht128_norm_reg(lane, r0, r1, r2, r3);
            }
            const uint dst_idx = t * 64u + lane * 2u;
            s_x2[dst_idx + 0u] = half2(half(r0), half(r2));
            s_x2[dst_idx + 1u] = half2(half(r1), half(r3));
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const uint k_u4 = H >> 5;
    const uint n_groups = H >> 7;
    const device uint4* w_base = reinterpret_cast<const device uint4*>(args.w_q4_va);
    const device uint16_t* sc_base = reinterpret_cast<const device uint16_t*>(args.w_scale_va);
    const uint global_wave = cta * 8u + wave;
    const uint total_waves = grid_x * 8u;
    const half2 hbias = half2(1032.0h);
    float best_val = -1.0e30f;
    uint32_t best_idx = 0xFFFFFFFFu;

    for (uint row = global_wave; row < args.vocab_local; row += total_waves) {
        const device uint4* w_row = w_base + uint64_t(row) * k_u4;
        const device uint16_t* sc_row = sc_base + uint64_t(row) * n_groups;
        const uint32_t sc_lane = (lane < n_groups) ? uint32_t(sc_row[lane]) : 0u;
        float row_acc = 0.0f;
        for (uint b = lane; b < k_u4; b += 32u) {
            const uint4 wv = w_row[b];
            const uint x_off = b * 16u;
            half2 gs0 = half2(0.0h);
            half2 gs1 = half2(0.0h);
            #pragma unroll
            for (int c = 0; c < 4; ++c) {
                const uint32_t u = wv[c];
                gs0 = fma(as_type<half2>((u & 0x000F000Fu) | 0x64006400u) - hbias, s_x2[x_off + uint(c) * 4u + 0u], gs0);
                gs1 = fma(as_type<half2>(((u >> 8) & 0x000F000Fu) | 0x64006400u) - hbias, s_x2[x_off + uint(c) * 4u + 1u], gs1);
                gs0 = fma(as_type<half2>(((u >> 4) & 0x000F000Fu) | 0x64006400u) - hbias, s_x2[x_off + uint(c) * 4u + 2u], gs0);
                gs1 = fma(as_type<half2>(((u >> 12) & 0x000F000Fu) | 0x64006400u) - hbias, s_x2[x_off + uint(c) * 4u + 3u], gs1);
            }
            const half2 gtot = gs0 + gs1;
            const uint16_t g_bits = uint16_t(simd_shuffle(sc_lane, ushort(b >> 2)));
            row_acc = fma(float(gtot.x + gtot.y), float(as_type<half>(g_bits)), row_acc);
        }
        float logit = simd_sum(row_acc);
        if (isnan(logit)) logit = -1.0e30f;
        if (lane == 0u) {
            if (logit > best_val || (logit == best_val && row < best_idx)) {
                best_val = logit;
                best_idx = row;
            }
        }
    }

    if (lane == 0u) {
        s_val[wave] = best_val;
        s_idx[wave] = best_idx;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid == 0u) {
        float c_val = s_val[0];
        uint32_t c_idx = s_idx[0];
        for (uint w = 1u; w < 8u; ++w) {
            if (s_val[w] > c_val || (s_val[w] == c_val && s_idx[w] < c_idx)) {
                c_val = s_val[w];
                c_idx = s_idx[w];
            }
        }
        reinterpret_cast<device float*>(args.part_val_va)[cta] = c_val;
        reinterpret_cast<device uint32_t*>(args.part_idx_va)[cta] = c_idx;
    }
}

// ============================================================================
// Banked speculative-verify state kernels (PLE conv, GDN conv, GDN rec, QSA ring)
// Convention: read initial state from bank_vas[base_bank]; after token t, write
// updated state to bank_vas[(base_bank + t) % num_banks].
// ============================================================================

struct Hix2Qwen4PleConvAddBankedArgs {
    uint64_t h_io_va;
    uint64_t gated_va;
    uint64_t conv_in_va;
    uint64_t conv_w_va;
    uint64_t conv_state_bank_vas[8];
    uint32_t m_tokens;
    uint32_t total_dim;
    uint32_t kernel_size;
    uint32_t dilation;
    uint32_t base_bank;
    uint32_t num_banks;
};
static_assert(sizeof(Hix2Qwen4PleConvAddBankedArgs) == 120, "Hix2Qwen4PleConvAddBankedArgs size");

struct Hix2Qwen4GdnConvSiluBankedArgs {
    uint64_t qkv_io_va;
    uint64_t conv_w_va;
    uint64_t conv_state_bank_vas[8];
    uint32_t m_tokens;
    uint32_t channels;
    uint32_t kernel_size;
    uint32_t base_bank;
    uint32_t num_banks;
    uint32_t pad;
};
static_assert(sizeof(Hix2Qwen4GdnConvSiluBankedArgs) == 104, "Hix2Qwen4GdnConvSiluBankedArgs size");

struct Hix2Qwen4GdnRecurrenceBankedArgs {
    uint64_t qkv_va;
    uint64_t a_va;
    uint64_t b_va;
    uint64_t a_log_va;
    uint64_t dt_bias_va;
    uint64_t y_raw_va;
    uint64_t state_bank_vas[8];
    uint32_t m_tokens;
    uint32_t base_bank;
    uint32_t num_banks;
    uint32_t num_k_heads;
    uint32_t num_v_heads;
    uint32_t head_dim;
    float eps;
    float q_scale;
};
static_assert(sizeof(Hix2Qwen4GdnRecurrenceBankedArgs) == 144, "Hix2Qwen4GdnRecurrenceBankedArgs size");

struct Hix2Qwen4QsaIdxRingCommitBankedArgs {
    uint64_t qk_idx_va;
    uint64_t ring_vas[8];
    uint32_t m_tokens;
    uint32_t pos_start;
    uint32_t idx_n_heads;
    uint32_t idx_head_dim;
    uint32_t compress_ratio;
    uint32_t base_bank;
    uint32_t num_banks;
    uint32_t pad;
};
static_assert(sizeof(Hix2Qwen4QsaIdxRingCommitBankedArgs) == 104, "Hix2Qwen4QsaIdxRingCommitBankedArgs size");

kernel void hix2_qwen4_ple_conv_add_banked_f16(
    constant Hix2Qwen4PleConvAddBankedArgs& args [[buffer(0)]],
    uint3 bg [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]]) {
    const uint c = bg.x * 256u + tid;
    if (c >= args.total_dim || args.num_banks == 0u) return;
    const uint M = args.m_tokens;
    const uint D = args.total_dim;
    const uint K = args.kernel_size;
    const uint dil = args.dilation;
    const uint state_len = (K - 1u) * dil;
    if (state_len > 16u) return;
    device uint16_t* h_io = reinterpret_cast<device uint16_t*>(args.h_io_va);
    const device uint16_t* gated = reinterpret_cast<const device uint16_t*>(args.gated_va);
    const device uint16_t* conv_in = reinterpret_cast<const device uint16_t*>(args.conv_in_va);
    const device uint16_t* conv_w = reinterpret_cast<const device uint16_t*>(args.conv_w_va) + uint64_t(c) * K;
    const device uint16_t* st_init = reinterpret_cast<const device uint16_t*>(args.conv_state_bank_vas[args.base_bank]) + uint64_t(c) * state_len;
    uint16_t s_old[16];
    for (uint i = 0u; i < state_len; ++i) s_old[i] = st_init[i];
    for (uint t = 0u; t < M; ++t) {
        float y = 0.0f;
        for (uint k = 0u; k < K; ++k) {
            const int32_t src_t = int32_t(t) - int32_t((K - 1u - k) * dil);
            float xv = 0.0f;
            if (src_t < 0) {
                const int32_t st_idx = int32_t(state_len) + src_t;
                if (st_idx >= 0) xv = hix2_h_bits2f(s_old[st_idx]);
            } else {
                xv = hix2_h_bits2f(conv_in[uint64_t(src_t) * D + c]);
            }
            y += hix2_h_bits2f(conv_w[k]) * xv;
        }
        const float yr = hix2_round_f16_f(y);
        const uint64_t idx = uint64_t(t) * D + c;
        h_io[idx] = hix2_f2h_bits(hix2_h_bits2f(h_io[idx]) + hix2_h_bits2f(gated[idx]) + q4_silu(yr));
        if (state_len > 0u) {
            const uint dst_bank = (args.base_bank + t) % args.num_banks;
            device uint16_t* st_dst = reinterpret_cast<device uint16_t*>(args.conv_state_bank_vas[dst_bank]) + uint64_t(c) * state_len;
            for (uint j = 0u; j < state_len; ++j) {
                const int32_t src_t = int32_t(t + 1u) - int32_t(state_len) + int32_t(j);
                uint16_t next_b = 0u;
                if (src_t < 0) {
                    const int32_t old_idx = int32_t(state_len) + src_t;
                    if (old_idx >= 0) next_b = s_old[old_idx];
                } else {
                    next_b = conv_in[uint64_t(src_t) * D + c];
                }
                st_dst[j] = next_b;
            }
        }
    }
}

kernel void hix2_qwen4_gdn_conv_silu_banked_f16(
    constant Hix2Qwen4GdnConvSiluBankedArgs& args [[buffer(0)]],
    uint3 bg [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]]) {
    const uint c = bg.x * 256u + tid;
    if (c >= args.channels || args.kernel_size != 4u || args.num_banks == 0u) return;
    const uint C = args.channels;
    device uint16_t* qkv = reinterpret_cast<device uint16_t*>(args.qkv_io_va);
    const device uint16_t* cw = reinterpret_cast<const device uint16_t*>(args.conv_w_va) + uint64_t(c) * 4u;
    const device uint16_t* st_init = reinterpret_cast<const device uint16_t*>(args.conv_state_bank_vas[args.base_bank]) + uint64_t(c) * 3u;
    const float w0 = hix2_h_bits2f(cw[0]);
    const float w1 = hix2_h_bits2f(cw[1]);
    const float w2 = hix2_h_bits2f(cw[2]);
    const float w3 = hix2_h_bits2f(cw[3]);
    uint16_t h0 = st_init[0], h1 = st_init[1], h2 = st_init[2];
    for (uint t = 0u; t < args.m_tokens; ++t) {
        const uint64_t idx = uint64_t(t) * C + c;
        const uint16_t xb = qkv[idx];
        const float y = w0 * hix2_h_bits2f(h0) + w1 * hix2_h_bits2f(h1) + w2 * hix2_h_bits2f(h2) + w3 * hix2_h_bits2f(xb);
        h0 = h1;
        h1 = h2;
        h2 = xb;
        qkv[idx] = hix2_f2h_bits(q4_silu(y));
        const uint dst_bank = (args.base_bank + t) % args.num_banks;
        device uint16_t* st_dst = reinterpret_cast<device uint16_t*>(args.conv_state_bank_vas[dst_bank]) + uint64_t(c) * 3u;
        st_dst[0] = h0;
        st_dst[1] = h1;
        st_dst[2] = h2;
    }
}

kernel void hix2_qwen4_gdn_rec_banked_f32(
    constant Hix2Qwen4GdnRecurrenceBankedArgs& args [[buffer(0)]],
    uint3 grid_dim [[threadgroups_per_grid]],
    uint3 bg [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]]) {
    threadgroup float s_q[128];
    threadgroup float s_k[128];
    threadgroup float s_red[8];

    const uint num_banks = args.num_banks & 0xFFu;
    const uint hv = bg.x;
    const uint j_blk = bg.y;
    const uint n_jblk = grid_dim.y;
    if (hv >= args.num_v_heads || args.head_dim != 128u || n_jblk == 0u || num_banks == 0u) return;

    const uint wave = tid >> 5;
    const uint lane = tid & 31u;
    const uint hk = hv / (args.num_v_heads / args.num_k_heads);
    const uint k_off = args.num_k_heads * 128u;
    const uint v_off = 2u * k_off;
    const uint qkv_stride = v_off + args.num_v_heads * 128u;
    const uint y_stride = args.num_v_heads * 128u;

    const device uint16_t* qkv_base = reinterpret_cast<const device uint16_t*>(args.qkv_va);
    const device uint16_t* a_base = reinterpret_cast<const device uint16_t*>(args.a_va);
    const device uint16_t* b_base = reinterpret_cast<const device uint16_t*>(args.b_va);
    const device float* a_log_p = reinterpret_cast<const device float*>(args.a_log_va);
    const device uint16_t* dt_bias_p = reinterpret_cast<const device uint16_t*>(args.dt_bias_va);
    const uint64_t hv_off = uint64_t(hv) * 128u * 128u;
    const device float* state_init = reinterpret_cast<const device float*>(args.state_bank_vas[args.base_bank]) + hv_off;
    device float* y_raw_base = reinterpret_cast<device float*>(args.y_raw_va);

    const float neg_exp_a_log = -exp(a_log_p[hv]);
    const float dt_b = hix2_h_bits2f(dt_bias_p[hv]);

    const uint total_waves = n_jblk * 4u;
    const uint j_base = j_blk * 4u + wave;
    float4 s_reg[4];
    uint n_owned = 0u;
    for (uint j = j_base; j < 128u && n_owned < 4u; j += total_waves) {
        s_reg[n_owned++] = *(reinterpret_cast<const device float4*>(state_init + uint64_t(j) * 128u) + lane);
    }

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
        threadgroup_barrier(mem_flags::mem_threadgroup);
        const device uint16_t* v_row = qkv_row + v_off + hv * 128u;
        device float* y_row = y_raw_base + uint64_t(t) * y_stride + hv * 128u;
        const uint dst_bank = (args.base_bank + t) % num_banks;
        device float* state_dst = reinterpret_cast<device float*>(args.state_bank_vas[dst_bank]) + hv_off;

        for (uint r = 0u; r < n_owned; ++r) {
            const uint j = j_base + r * total_waves;
            float4 s4 = s_reg[r] * decay;
            const float v_pred = simd_sum(dot(s4, k4));
            const float delta = beta * (hix2_h_bits2f(v_row[j]) - v_pred);
            s4 = fma(float4(delta), k4, s4);
            s_reg[r] = s4;
            *(reinterpret_cast<device float4*>(state_dst + uint64_t(j) * 128u) + lane) = s4;
            const float yj = simd_sum(dot(s4, q4));
            if (lane == 0u) y_row[j] = yj;
        }
    }
}

kernel void hix2_qwen4_qsa_idx_ring_commit_banked_f16(
    constant Hix2Qwen4QsaIdxRingCommitBankedArgs& args [[buffer(0)]],
    uint3 bg [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]]) {
    if (bg.x != 0u || args.idx_head_dim != 128u || args.num_banks == 0u) return;
    threadgroup uint16_t s_old[16][128];
    const uint R = args.compress_ratio;
    if (R == 0u || R > 16u) return;
    const uint64_t in_row_stride = uint64_t(args.idx_n_heads + 1u) * 128u;
    const device uint16_t* qk_base = reinterpret_cast<const device uint16_t*>(args.qk_idx_va) + uint64_t(args.idx_n_heads) * 128u;
    const device uint16_t* ring_init = reinterpret_cast<const device uint16_t*>(args.ring_vas[args.base_bank]);
    for (uint u = 0u; u < R; ++u) s_old[u][tid] = ring_init[uint64_t(u) * 128u + tid];
    for (uint t = 0u; t < args.m_tokens; ++t) {
        const uint pos_end_t = args.pos_start + t + 1u;
        const uint tail_start_t = (pos_end_t / R) * R;
        const uint dst_bank = (args.base_bank + t) % args.num_banks;
        device uint16_t* ring_dst = reinterpret_cast<device uint16_t*>(args.ring_vas[dst_bank]);
        for (uint pu = tail_start_t; pu < pos_end_t; ++pu) {
            const uint16_t val = (pu >= args.pos_start)
                ? qk_base[uint64_t(pu - args.pos_start) * in_row_stride + tid]
                : s_old[pu % R][tid];
            ring_dst[uint64_t(pu % R) * 128u + tid] = val;
        }
    }
}

// -----------------------------------------------------------------------------
// Qwen4 QSA HI2-KV / HI4-KV Rotated KV-Cache (D=256)
// Reuses hix2_metal_rkv_gqa.h (zero duplication across models).
// NOTE: Metal's hix2_qwen4_qsa_attn_reduce_f16 uses exp2(m_s - g_m), so split
// partials store base-2 m_l2 directly.
// -----------------------------------------------------------------------------

constant constexpr uint32_t kQsaRkvTileK = 8u;
constant constexpr uint32_t kQsaRkvMaxSink = 4u;
constant constexpr uint32_t kQsaRkvMaxWin = 32u;
constant constexpr uint32_t kQsaRkvMaxSide = kQsaRkvMaxSink + kQsaRkvMaxWin;

template <uint32_t KBits, uint32_t VBits>
struct QsaRkvLds {
    enum : uint32_t {
        kKBytes = hix2_metal::rkv_gqa_rec_bytes<KBits, 256u>(),
        kVBytes = hix2_metal::rkv_gqa_rec_bytes<VBits, 256u>(),
    };
    uint8_t s_k[2][kQsaRkvTileK][kKBytes];
    uint8_t s_v[2][kQsaRkvTileK][kVBytes];
    uint8_t s_valid[2][kQsaRkvTileK];
    uint32_t s_prot_kp[kQsaRkvMaxSide];
};

kernel void hix2_qwen4_qsa_prep_rkv(
    constant Hix2Qwen4QsaPrepRkvArgs& rargs [[buffer(0)]],
    uint3 bg [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]]) {
    constant Hix2Qwen4QsaPrepArgs& args = rargs.base;
    const uint32_t t = bg.x;
    const uint32_t by = bg.y;
    if (t >= args.m_tokens || by >= (args.num_q_heads + args.num_kv_heads) || args.head_dim != 256u ||
        args.rotary_dim > 128u || (args.rotary_dim & 1u) != 0u || !hix2_metal::rkv_gqa_valid_mode(args.kv_mode)) return;

    const uint32_t wave = tid >> 5;
    const uint32_t lane = tid & 31u;
    const uint32_t pos = args.pos_start + t;
    const uint32_t half_r = args.rotary_dim >> 1;
    const uint32_t idx0 = (tid < half_r) ? tid : (half_r + tid);
    const uint32_t idx1 = (tid < half_r) ? (tid + half_r) : (128u + tid);
    threadgroup float s_red[4];
    threadgroup uint16_t s_kv_stage[256];

    if (by < args.num_q_heads) {
        const uint32_t h = by;
        const uint64_t qg_off = (uint64_t(t) * args.num_q_heads * 2u + h * 2u) * 256u;
        const uint64_t q_out_off = (uint64_t(t) * args.num_q_heads + h) * 256u;
        device const uint16_t* qp = reinterpret_cast<device const uint16_t*>(args.q_gate_va) + qg_off;
        device const uint16_t* gp = qp + 256u;
        device const uint16_t* nw = reinterpret_cast<device const uint16_t*>(args.q_norm_w_va);
        device uint16_t* q_out = reinterpret_cast<device uint16_t*>(args.q_out_va) + q_out_off;
        device uint16_t* g_out = reinterpret_cast<device uint16_t*>(args.gate_out_va) + q_out_off;
        g_out[tid] = gp[tid];
        g_out[tid + 128u] = gp[tid + 128u];
        const float x0 = hix2_h_bits2f(qp[idx0]);
        const float x1 = hix2_h_bits2f(qp[idx1]);
        const float inv_rms = rsqrt(hix2_metal::kir_metal_block_sum_f32<128>(x0 * x0 + x1 * x1, tid, s_red) / 256.0f + args.eps);
        float r0 = hix2_round_f16_f((x0 * inv_rms) * (1.0f + hix2_h_bits2f(nw[idx0])));
        float r1 = hix2_round_f16_f((x1 * inv_rms) * (1.0f + hix2_h_bits2f(nw[idx1])));
        q4_apply_mrope_128(tid, pos, args.mrope_pos_va, args.mrope_len, args.rope_delta, args.rotary_dim, args.rope_theta, r0, r1);
        q_out[idx0] = hix2_f2h_bits(r0);
        q_out[idx1] = hix2_f2h_bits(r1);
        return;
    }

    const uint32_t kh = by - args.num_q_heads;
    const uint64_t kv_in_off = (uint64_t(t) * args.num_kv_heads + kh) * 256u;
    device const uint16_t* kp = reinterpret_cast<device const uint16_t*>(args.k_va) + kv_in_off;
    device const uint16_t* vp = reinterpret_cast<device const uint16_t*>(args.v_va) + kv_in_off;
    device const uint16_t* nw = reinterpret_cast<device const uint16_t*>(args.k_norm_w_va);
    device const uint32_t* bt = reinterpret_cast<device const uint32_t*>(args.block_table_va);

    const float x0 = hix2_h_bits2f(kp[idx0]);
    const float x1 = hix2_h_bits2f(kp[idx1]);
    const float inv_rms = rsqrt(hix2_metal::kir_metal_block_sum_f32<128>(x0 * x0 + x1 * x1, tid, s_red) / 256.0f + args.eps);
    float r0 = hix2_round_f16_f((x0 * inv_rms) * (1.0f + hix2_h_bits2f(nw[idx0])));
    float r1 = hix2_round_f16_f((x1 * inv_rms) * (1.0f + hix2_h_bits2f(nw[idx1])));
    q4_apply_mrope_128(tid, pos, args.mrope_pos_va, args.mrope_len, args.rope_delta, args.rotary_dim, args.rope_theta, r0, r1);

    s_kv_stage[idx0] = hix2_f2h_bits(r0);
    s_kv_stage[idx1] = hix2_f2h_bits(r1);
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (rargs.side_slot_va != 0ull && rargs.side_sink_rows <= kQsaRkvMaxSink && rargs.side_win_cap <= kQsaRkvMaxWin) {
        const uint32_t n_slots = rargs.side_sink_rows + rargs.side_win_cap;
        uint32_t slot = n_slots;
        if (pos < rargs.side_sink_rows) {
            slot = pos;
        } else if (rargs.side_win_cap > 0u && (t + rargs.side_win_cap) >= args.m_tokens) {
            slot = rargs.side_sink_rows + (pos % rargs.side_win_cap);
        }
        if (slot < n_slots) {
            if (tid < 32u) {
                device uint16_t* k_dst_s = reinterpret_cast<device uint16_t*>(rargs.side_slot_va) +
                    (uint64_t(kh) * n_slots + slot) * 256u;
                device uint16_t* v_dst_s = reinterpret_cast<device uint16_t*>(rargs.side_slot_va) +
                    (uint64_t(args.num_kv_heads + kh) * n_slots + slot) * 256u;
                reinterpret_cast<device uint4*>(k_dst_s)[tid] = reinterpret_cast<threadgroup const uint4*>(s_kv_stage)[tid];
                reinterpret_cast<device uint4*>(v_dst_s)[tid] = reinterpret_cast<device const uint4*>(vp)[tid];
            }
            threadgroup_barrier(mem_flags::mem_device);
            if (tid == 0u) {
                device uint32_t* tags = reinterpret_cast<device uint32_t*>(
                    rargs.side_slot_va + uint64_t(args.num_kv_heads) * 2u * n_slots * 512u);
                tags[uint64_t(kh) * n_slots + slot] = pos + 1u;
            }
        }
    }

    const uint32_t blk = bt[pos / args.block_size];
    const uint32_t ps = pos % args.block_size;
    const uint64_t pool_recs = uint64_t(args.num_kv_heads) * args.block_size;
    const uint32_t k_mode = hix2_metal::rkv_gqa_k_mode(args.kv_mode);
    const uint32_t v_mode = hix2_metal::rkv_gqa_v_mode(args.kv_mode);
    const uint64_t k_rec_b = hix2_metal::rkv_record_bytes(k_mode, 256u);
    const uint64_t v_rec_b = hix2_metal::rkv_record_bytes(v_mode, 256u);
    const uint64_t blk_bytes = pool_recs * (k_rec_b + v_rec_b);
    const uint64_t v_blk_off = pool_recs * k_rec_b;
    const uint64_t intra_rec = uint64_t(kh) * args.block_size + ps;

    int32_t v_blk = -1;
    if (args.kv_pool_va != 0ull) {
        if (args.kv_res_va != 0ull) {
            if (blk < args.kv_stream_blocks) {
                const int32_t m = reinterpret_cast<device const int32_t*>(args.kv_res_va)[blk];
                if (m >= 0 && uint32_t(m) < args.kv_stream_slots) v_blk = m;
            }
        } else {
            v_blk = int32_t(blk);
        }
    }
    const bool has_host = (args.kv_host_pool_va != 0ull) && (blk < args.kv_stream_blocks);
    const uint32_t g0 = wave;
    const uint32_t g1 = wave + 4u;
    const float k0 = hix2_metal::rkv_fwht32_fwd(hix2_h_bits2f(s_kv_stage[g0 * 32u + lane]), lane, g0);
    const float k1 = hix2_metal::rkv_fwht32_fwd(hix2_h_bits2f(s_kv_stage[g1 * 32u + lane]), lane, g1);
    const float v0 = hix2_metal::rkv_fwht32_fwd(hix2_h_bits2f(vp[g0 * 32u + lane]), lane, g0);
    const float v1 = hix2_metal::rkv_fwht32_fwd(hix2_h_bits2f(vp[g1 * 32u + lane]), lane, g1);

    if (v_blk >= 0) {
        device uint8_t* base_d = reinterpret_cast<device uint8_t*>(args.kv_pool_va) + uint64_t(v_blk) * blk_bytes;
        device uint8_t* k_dst = base_d + intra_rec * k_rec_b;
        device uint8_t* v_dst = base_d + v_blk_off + intra_rec * v_rec_b;
        hix2_metal::rkv_encode_group32(k0, lane, g0, 256u, k_mode, k_dst);
        hix2_metal::rkv_encode_group32(k1, lane, g1, 256u, k_mode, k_dst);
        hix2_metal::rkv_encode_group32(v0, lane, g0, 256u, v_mode, v_dst);
        hix2_metal::rkv_encode_group32(v1, lane, g1, 256u, v_mode, v_dst);
    }
    if (has_host) {
        device uint8_t* base_h = reinterpret_cast<device uint8_t*>(args.kv_host_pool_va) + uint64_t(blk) * blk_bytes;
        device uint8_t* k_dst_h = base_h + intra_rec * k_rec_b;
        device uint8_t* v_dst_h = base_h + v_blk_off + intra_rec * v_rec_b;
        hix2_metal::rkv_encode_group32(k0, lane, g0, 256u, k_mode, k_dst_h);
        hix2_metal::rkv_encode_group32(k1, lane, g1, 256u, k_mode, k_dst_h);
        hix2_metal::rkv_encode_group32(v0, lane, g0, 256u, v_mode, v_dst_h);
        hix2_metal::rkv_encode_group32(v1, lane, g1, 256u, v_mode, v_dst_h);
    }
}

template <uint32_t KBits, uint32_t VBits, bool UseHi4, bool IsSplit>
static inline void qsa_rkv_attn_impl(
    uint32_t t,
    uint32_t kh,
    uint32_t sp,
    uint32_t num_splits,
    Hix2Qwen4QsaAttnArgs a,
    uint64_t partial_ml_va,
    uint64_t partial_acc_va,
    uint64_t side_slot_va,
    uint32_t side_sink_rows,
    uint32_t side_win_cap,
    uint tid,
    threadgroup QsaRkvLds<KBits, VBits>& lds) {
    constexpr uint32_t kKBytes = hix2_metal::rkv_gqa_rec_bytes<KBits, 256u>();
    constexpr uint32_t kVBytes = hix2_metal::rkv_gqa_rec_bytes<VBits, 256u>();
    constexpr uint32_t kKRowU4 = kKBytes >> 4;
    constexpr uint32_t kVRowU4 = kVBytes >> 4;

    const uint32_t wave = tid >> 5;
    const uint32_t lane = tid & 31u;
    const uint32_t g_in_b = lane >> 3;
    const uint32_t tl = lane & 7u;
    const uint32_t gqa = a.num_q_heads / a.num_kv_heads;
    if (gqa == 0u || gqa > 8u) return;
    const bool active = (wave < gqa);
    const uint32_t h = kh * gqa + wave;

    const bool is_bidir = (a.use_sparse & HIX2_QSA_ATTN_BIDIR_BIT) != 0u;
    const uint32_t p = (is_bidir && a.seq_len_total > 0u) ? (a.seq_len_total - 1u) : (a.pos_start + t);
    const uint32_t causal_end = min(p + 1u, a.seq_len_total);
    const uint32_t R = a.compress_ratio;
    const bool is_sp = ((a.use_sparse & HIX2_QSA_ATTN_SPARSE_BIT) != 0u) &&
                       (a.sel_blocks_va != 0ull) && (a.sel_counts_va != 0ull) && (R > 0u);
    const uint32_t n_sel = is_sp ? min(a.max_sel_blocks, reinterpret_cast<device const uint32_t*>(a.sel_counts_va)[t]) : 0u;
    device const uint32_t* sb = is_sp
        ? (reinterpret_cast<device const uint32_t*>(a.sel_blocks_va) + uint64_t(t) * a.max_sel_blocks)
        : nullptr;
    const uint32_t sel_items = n_sel * R;
    const uint32_t tail_start = (R > 0u) ? (((p + 1u) / R) * R) : causal_end;
    const uint32_t tail_len = (causal_end > tail_start) ? (causal_end - tail_start) : 0u;
    const uint32_t total_items = is_sp ? (sel_items + tail_len) : causal_end;
    const uint32_t eff_splits = (num_splits > 0u) ? num_splits : 1u;
    const uint32_t per_sp = (total_items + eff_splits - 1u) / eff_splits;
    const uint32_t start = sp * per_sp;
    const uint32_t end = min(total_items, start + per_sp);

    const uint64_t pool_recs = uint64_t(a.num_kv_heads) * a.block_size;
    const uint64_t blk_bytes = pool_recs * (kKBytes + kVBytes);
    const uint64_t v_blk_off = pool_recs * kKBytes;
    device const uint32_t* blk_tbl = reinterpret_cast<device const uint32_t*>(a.block_table_va);
    device const uint8_t* kv_pool = reinterpret_cast<device const uint8_t*>(a.kv_pool_va);

    const bool has_side = (side_slot_va != 0ull) && (side_sink_rows <= kQsaRkvMaxSink) &&
                          (side_win_cap <= kQsaRkvMaxWin) && ((side_sink_rows + side_win_cap) > 0u);
    const uint32_t n_slots = has_side ? (side_sink_rows + side_win_cap) : 0u;
    device const uint16_t* side_k_kh = has_side
        ? (reinterpret_cast<device const uint16_t*>(side_slot_va) + uint64_t(kh) * n_slots * 256u)
        : nullptr;
    device const uint16_t* side_v_kh = has_side
        ? (reinterpret_cast<device const uint16_t*>(side_slot_va) + uint64_t(a.num_kv_heads + kh) * n_slots * 256u)
        : nullptr;
    device const uint32_t* tags_kh = has_side
        ? (reinterpret_cast<device const uint32_t*>(side_slot_va + uint64_t(a.num_kv_heads) * 2u * n_slots * 512u) +
           uint64_t(kh) * n_slots)
        : nullptr;

    uint2 qp[2] = { uint2(0u, 0u), uint2(0u, 0u) };
    float acc[8] = { 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f };
    if (active) {
        device const uint16_t* q_ptr = reinterpret_cast<device const uint16_t*>(a.q_va) +
            (uint64_t(t) * a.num_q_heads + h) * 256u;
        for (int b = 0; b < 2; ++b) {
            qp[b] = *reinterpret_cast<device const uint2*>(q_ptr + uint32_t(b) * 128u + lane * 4u);
        }
    }

    const float attn_scale_l2 = a.attn_scale * HIX2_LOG2E;
    float m_i_l2 = -1.0e30f;
    float l_i = 0.0f;

    auto resolve_kp = [&](uint32_t idx, thread uint32_t& out_kp) -> bool {
        if (idx >= end) return false;
        if (!is_sp) { out_kp = idx; return true; }
        if (idx < sel_items) {
            const uint32_t s_i = idx / R;
            const uint32_t u = idx - s_i * R;
            const uint32_t kp = sb[s_i] * R + u;
            out_kp = kp;
            return (kp <= p) && (kp < a.seq_len_total);
        }
        out_kp = tail_start + (idx - sel_items);
        return true;
    };

    if (has_side && start < end) {
        if (tid < n_slots) lds.s_prot_kp[tid] = 0u;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (!is_sp) {
            if (tid < n_slots) {
                const uint32_t tag = tags_kh[tid];
                if (tag != 0u) {
                    const uint32_t kp = tag - 1u;
                    if (kp >= start && kp < end) lds.s_prot_kp[tid] = tag;
                }
            }
        } else {
            for (uint32_t idx = start + tid; idx < end; idx += 256u) {
                uint32_t kp = 0u, slot = 0u;
                if (resolve_kp(idx, kp) && hix2_metal::rkv_prot_slot(kp, tags_kh, side_sink_rows, side_win_cap, slot)) {
                    lds.s_prot_kp[slot] = kp + 1u;
                }
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (active) {
            for (uint32_t slot = 0u; slot < n_slots; ++slot) {
                if (lds.s_prot_kp[slot] == 0u) continue;
                device const uint16_t* k_src = side_k_kh + uint64_t(slot) * 256u;
                device const uint16_t* v_src = side_v_kh + uint64_t(slot) * 256u;
                float dot = 0.0f;
                for (int b = 0; b < 2; ++b) {
                    const uint2 kv = *reinterpret_cast<device const uint2*>(k_src + uint32_t(b) * 128u + lane * 4u);
                    dot = hix2_dot2_u32(qp[b].x, kv.x, dot);
                    dot = hix2_dot2_u32(qp[b].y, kv.y, dot);
                }
                const float sc_l2 = hix2_metal::rkv_wave_sum_asc_f32(dot) * attn_scale_l2;
                float w;
                if (sc_l2 > m_i_l2) {
                    const float alpha = (m_i_l2 > -1.0e29f) ? exp2(m_i_l2 - sc_l2) : 0.0f;
                    l_i *= alpha;
                    for (int i = 0; i < 8; ++i) acc[i] *= alpha;
                    m_i_l2 = sc_l2;
                    w = 1.0f;
                } else {
                    w = exp2(sc_l2 - m_i_l2);
                }
                l_i += w;
                for (int b = 0; b < 2; ++b) {
                    const float4 vf = hix2_metal::rkv_unpack_u2_f4(
                        *reinterpret_cast<device const uint2*>(v_src + uint32_t(b) * 128u + lane * 4u));
                    acc[b * 4 + 0] = fma(w, vf.x, acc[b * 4 + 0]);
                    acc[b * 4 + 1] = fma(w, vf.y, acc[b * 4 + 1]);
                    acc[b * 4 + 2] = fma(w, vf.z, acc[b * 4 + 2]);
                    acc[b * 4 + 3] = fma(w, vf.w, acc[b * 4 + 3]);
                }
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    if (start < end) {
        uint32_t q_i8[2] = { 0u, 0u };
        float q_sc[2] = { 0.0f, 0.0f };
        float q_bias[2] = { 0.0f, 0.0f };
        float zp_acc[2] = { 0.0f, 0.0f };
        if (active) {
            for (int b = 0; b < 2; ++b) {
                const uint32_t g = uint32_t(b) * 4u + g_in_b;
                const float4 qv = hix2_metal::rkv_unpack_u2_f4(qp[b]);
                float q0 = qv.x, q1 = qv.y, q2 = qv.z, q3 = qv.w;
                hix2_metal::rkv_fwht32_fwd_b4(q0, q1, q2, q3, g, lane);
                qp[b] = uint2(hix2_metal::rkv_gqa_pack_h2(q0, q1), hix2_metal::rkv_gqa_pack_h2(q2, q3));
                hix2_metal::rkv_fwht32_fwd_b4(acc[b * 4 + 0], acc[b * 4 + 1], acc[b * 4 + 2], acc[b * 4 + 3], g, lane);
                if constexpr (UseHi4) {
                    const float amax = hix2_metal::rkv_gqa_group8_absmax_f32(q0, q1, q2, q3);
                    q_sc[b] = amax * (1.0f / 127.0f) * attn_scale_l2;
                    q_bias[b] = 0.5f * ((q0 + q1) + (q2 + q3)) * attn_scale_l2;
                    const float inv = (amax > 0.0f) ? (127.0f / amax) : 0.0f;
                    q_i8[b] = hix2_metal::rkv_gqa_pack_i8x4_from_f(q0, q1, q2, q3, inv);
                }
            }
        }

        auto load_tile = [&](uint32_t buf, uint32_t idx) {
            uint32_t kp = 0u;
            bool valid = resolve_kp(idx, kp);
            if (valid && has_side) {
                uint32_t dummy = 0u;
                if (hix2_metal::rkv_prot_slot(kp, tags_kh, side_sink_rows, side_win_cap, dummy)) valid = false;
            }
            uint32_t pb = 0u;
            if (valid) {
                pb = blk_tbl[kp / a.block_size];
                if (a.kv_res_va != 0ull) {
                    const int32_t m = reinterpret_cast<device const int32_t*>(a.kv_res_va)[pb];
                    if (m < 0) valid = false;
                    else pb = uint32_t(m);
                }
            }
            if (lane == 0u) lds.s_valid[buf][wave] = valid ? 1u : 0u;
            if (!valid) return;
            const uint32_t ps = kp % a.block_size;
            const uint64_t intra = uint64_t(kh) * a.block_size + ps;
            device const uint8_t* blk_base = kv_pool + uint64_t(pb) * blk_bytes;
            device const uint4* k_src = reinterpret_cast<device const uint4*>(blk_base + intra * kKBytes);
            device const uint4* v_src = reinterpret_cast<device const uint4*>(blk_base + v_blk_off + intra * kVBytes);
            if (lane < kKRowU4) {
                reinterpret_cast<threadgroup uint4*>(&lds.s_k[buf][wave][0])[lane] = k_src[lane];
            } else if (lane < kKRowU4 + kVRowU4) {
                reinterpret_cast<threadgroup uint4*>(&lds.s_v[buf][wave][0])[lane - kKRowU4] = v_src[lane - kKRowU4];
            }
            if constexpr (kKRowU4 + kVRowU4 > 32u) {
                const uint32_t vt = lane + 32u - kKRowU4;
                if (vt < kVRowU4) {
                    reinterpret_cast<threadgroup uint4*>(&lds.s_v[buf][wave][0])[vt] = v_src[vt];
                }
            }
        };

        load_tile(0u, start + wave);
        threadgroup_barrier(mem_flags::mem_threadgroup);

        uint32_t cur_buf = 0u;
        for (uint32_t base = start; base < end; base += kQsaRkvTileK) {
            const uint32_t nxt_buf = cur_buf ^ 1u;
            const bool has_next = (base + kQsaRkvTileK < end);
            if (active) {
                const uint32_t tile_n = min(end - base, kQsaRkvTileK);
                for (uint32_t kt = 0u; kt < tile_n; ++kt) {
                    if (lds.s_valid[cur_buf][kt] == 0u) continue;
                    float d_acc = 0.0f;
                    for (int b = 0; b < 2; ++b) {
                        const uint32_t g = uint32_t(b) * 4u + g_in_b;
                        d_acc += hix2_metal::rkv_gqa_dot_k_rec_tg<KBits, 256u>(
                            &lds.s_k[cur_buf][kt][0], g, tl, qp[b], q_i8[b], q_sc[b], q_bias[b], UseHi4);
                    }
                    const float sc_l2 = UseHi4
                        ? hix2_metal::rkv_wave_sum_asc_f32(d_acc)
                        : (hix2_metal::rkv_wave_sum_asc_f32(d_acc) * attn_scale_l2);
                    float w;
                    if (sc_l2 > m_i_l2) {
                        const float alpha = (m_i_l2 > -1.0e29f) ? exp2(m_i_l2 - sc_l2) : 0.0f;
                        l_i *= alpha;
                        for (int i = 0; i < 8; ++i) acc[i] *= alpha;
                        if constexpr (UseHi4) { zp_acc[0] *= alpha; zp_acc[1] *= alpha; }
                        m_i_l2 = sc_l2;
                        w = 1.0f;
                    } else {
                        w = exp2(sc_l2 - m_i_l2);
                    }
                    l_i += w;
                    for (int b = 0; b < 2; ++b) {
                        const uint32_t g = uint32_t(b) * 4u + g_in_b;
                        float a4[4] = { acc[b * 4 + 0], acc[b * 4 + 1], acc[b * 4 + 2], acc[b * 4 + 3] };
                        hix2_metal::rkv_gqa_acc_v_rec_tg<VBits, 256u>(
                            &lds.s_v[cur_buf][kt][0], g, tl, w, UseHi4, a4, zp_acc[b]);
                        acc[b * 4 + 0] = a4[0]; acc[b * 4 + 1] = a4[1];
                        acc[b * 4 + 2] = a4[2]; acc[b * 4 + 3] = a4[3];
                    }
                }
            }
            if (has_next) {
                load_tile(nxt_buf, base + kQsaRkvTileK + wave);
                threadgroup_barrier(mem_flags::mem_threadgroup);
            }
            cur_buf = nxt_buf;
        }

        if (active) {
            for (int b = 0; b < 2; ++b) {
                if constexpr (UseHi4) {
                    const float zb = zp_acc[b];
                    acc[b * 4 + 0] += zb; acc[b * 4 + 1] += zb;
                    acc[b * 4 + 2] += zb; acc[b * 4 + 3] += zb;
                }
                const uint32_t g = uint32_t(b) * 4u + g_in_b;
                hix2_metal::rkv_fwht32_inv_b4(acc[b * 4 + 0], acc[b * 4 + 1], acc[b * 4 + 2], acc[b * 4 + 3], g, lane);
            }
        }
    }

    if (active) {
        if constexpr (!IsSplit) {
            const uint64_t q_off = (uint64_t(t) * a.num_q_heads + h) * 256u;
            const float inv_l = (l_i > 0.0f) ? (1.0f / l_i) : 0.0f;
            device const uint16_t* g_ptr = reinterpret_cast<device const uint16_t*>(a.gate_va) + q_off;
            device uint16_t* o_ptr = reinterpret_cast<device uint16_t*>(a.out_va) + q_off;
            for (int b = 0; b < 2; ++b) {
                const uint32_t d = uint32_t(b) * 128u + lane * 4u;
                const float4 gf = hix2_metal::rkv_unpack_u2_f4(*reinterpret_cast<device const uint2*>(g_ptr + d));
                *reinterpret_cast<device uint2*>(o_ptr + d) = uint2(
                    hix2_metal::rkv_gqa_pack_h2((acc[b * 4 + 0] * inv_l) / (1.0f + exp(-gf.x)),
                                                (acc[b * 4 + 1] * inv_l) / (1.0f + exp(-gf.y))),
                    hix2_metal::rkv_gqa_pack_h2((acc[b * 4 + 2] * inv_l) / (1.0f + exp(-gf.z)),
                                                (acc[b * 4 + 3] * inv_l) / (1.0f + exp(-gf.w))));
            }
        } else {
            // Metal hix2_qwen4_qsa_attn_reduce_f16 uses exp2(m_s - g_m), so store base-2 m_i_l2 directly.
            const uint64_t hs_idx = (uint64_t(t) * a.num_q_heads + h) * eff_splits + sp;
            if (lane == 0u) {
                device float* ml = reinterpret_cast<device float*>(partial_ml_va) + hs_idx * 2u;
                ml[0] = (l_i > 0.0f) ? m_i_l2 : -1.0e30f;
                ml[1] = l_i;
            }
            device float* po = reinterpret_cast<device float*>(partial_acc_va) + hs_idx * 256u;
            for (int b = 0; b < 2; ++b) {
                const uint32_t d = uint32_t(b) * 128u + lane * 4u;
                *reinterpret_cast<device float4*>(po + d) = float4(
                    acc[b * 4 + 0], acc[b * 4 + 1], acc[b * 4 + 2], acc[b * 4 + 3]);
            }
        }
    }
}

template <uint32_t KBits, uint32_t VBits, bool IsSplit>
static inline void qsa_rkv_prefill_impl(
    uint32_t t0,
    uint32_t kh,
    uint32_t sp,
    uint32_t num_splits,
    Hix2Qwen4QsaAttnArgs a,
    uint64_t partial_ml_va,
    uint64_t partial_acc_va,
    uint tid,
    threadgroup QsaRkvLds<KBits, VBits>& lds) {
    // Reuse qsa_rkv_attn_impl per token in the chunk tile (exact parity for sparse/dense + base-2 split partials).
    const uint32_t gqa = a.num_q_heads / a.num_kv_heads;
    if (gqa == 0u || gqa > 8u) return;
    const uint32_t chunk_br = (gqa <= 4u) ? 8u : (32u / gqa);
    const uint32_t ntok = min(a.m_tokens - t0, chunk_br);
    for (uint32_t tq = 0u; tq < ntok; ++tq) {
        qsa_rkv_attn_impl<KBits, VBits, false, IsSplit>(
            t0 + tq, kh, sp, num_splits, a, partial_ml_va, partial_acc_va, 0ull, 0u, 0u, tid, lds);
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
}

static inline Hix2Qwen4QsaAttnArgs qsa_rkv_args_from_split(constant Hix2Qwen4QsaAttnSplitArgs& sa) {
    Hix2Qwen4QsaAttnArgs a;
    a.q_va = sa.q_va;
    a.gate_va = 0ull;
    a.kv_pool_va = sa.kv_pool_va;
    a.block_table_va = sa.block_table_va;
    a.sel_blocks_va = sa.sel_blocks_va;
    a.sel_counts_va = sa.sel_counts_va;
    a.out_va = 0ull;
    a.m_tokens = sa.m_tokens;
    a.pos_start = sa.pos_start;
    a.seq_len_total = sa.seq_len_total;
    a.num_q_heads = sa.num_q_heads;
    a.num_kv_heads = sa.num_kv_heads;
    a.head_dim = sa.head_dim;
    a.block_size = sa.block_size;
    a.compress_ratio = sa.compress_ratio;
    a.max_sel_blocks = sa.max_sel_blocks;
    a.use_sparse = sa.use_sparse;
    a.attn_scale = sa.attn_scale;
    a.kv_mode = sa.kv_mode;
    a.kv_res_va = sa.kv_res_va;
    return a;
}

#define DEFINE_QSA_RKV_SUITE(SUFFIX, KBITS, VBITS, USE_HI4)                                   \
kernel void hix2_qwen4_qsa_attn_rkv_##SUFFIX(                                                 \
    constant Hix2Qwen4QsaAttnRkvArgs& args [[buffer(0)]],                                     \
    uint3 bg [[threadgroup_position_in_grid]],                                                \
    uint tid [[thread_index_in_threadgroup]]) {                                               \
    constant Hix2Qwen4QsaAttnArgs& a = args.base;                                             \
    if (bg.y >= a.num_kv_heads || a.head_dim != 256u || a.num_kv_heads == 0u) return;         \
    if (bg.x >= a.m_tokens) {                                                                 \
        const uint32_t gqa = a.num_q_heads / a.num_kv_heads;                                  \
        device uint16_t* out_t = reinterpret_cast<device uint16_t*>(a.out_va) +               \
            (uint64_t(bg.x) * a.num_q_heads + uint64_t(bg.y) * gqa) * 256u;                   \
        for (uint32_t qh = 0u; qh < gqa; ++qh) out_t[uint64_t(qh) * 256u + tid] = 0u;         \
        return;                                                                               \
    }                                                                                         \
    threadgroup QsaRkvLds<KBITS, VBITS> lds;                                                  \
    qsa_rkv_attn_impl<KBITS, VBITS, USE_HI4, false>(                                          \
        bg.x, bg.y, 0u, 1u, a, 0ull, 0ull, args.side_slot_va, args.side_sink_rows, args.side_win_cap, tid, lds); \
}                                                                                             \
kernel void hix2_qwen4_qsa_attn_split_rkv_##SUFFIX(                                           \
    constant Hix2Qwen4QsaAttnSplitRkvArgs& args [[buffer(0)]],                                \
    uint3 bg [[threadgroup_position_in_grid]],                                                \
    uint tid [[thread_index_in_threadgroup]]) {                                               \
    constant Hix2Qwen4QsaAttnSplitArgs& sa = args.base;                                       \
    if (bg.x >= sa.m_tokens || bg.y >= sa.num_kv_heads || bg.z >= sa.num_splits ||            \
        sa.head_dim != 256u || sa.num_kv_heads == 0u) return;                                 \
    threadgroup QsaRkvLds<KBITS, VBITS> lds;                                                  \
    qsa_rkv_attn_impl<KBITS, VBITS, USE_HI4, true>(                                           \
        bg.x, bg.y, bg.z, sa.num_splits, qsa_rkv_args_from_split(sa),                         \
        sa.partial_ml_va, sa.partial_acc_va, args.side_slot_va, args.side_sink_rows, args.side_win_cap, tid, lds); \
}                                                                                             \
kernel void hix2_qwen4_qsa_attn_prefill_rkv_##SUFFIX(                                         \
    constant Hix2Qwen4QsaAttnRkvArgs& args [[buffer(0)]],                                     \
    uint3 bg [[threadgroup_position_in_grid]],                                                \
    uint tid [[thread_index_in_threadgroup]]) {                                               \
    constant Hix2Qwen4QsaAttnArgs& a = args.base;                                             \
    if (a.num_kv_heads == 0u || (a.num_q_heads % a.num_kv_heads) != 0u || a.head_dim != 256u) return; \
    const uint32_t gqa = a.num_q_heads / a.num_kv_heads;                                      \
    if (gqa == 0u || gqa > 8u) return;                                                        \
    const uint32_t chunk_br = (gqa <= 4u) ? 8u : (32u / gqa);                                 \
    const uint32_t t0 = bg.x * chunk_br;                                                      \
    if (t0 >= a.m_tokens || bg.y >= a.num_kv_heads) return;                                   \
    threadgroup QsaRkvLds<KBITS, VBITS> lds;                                                  \
    qsa_rkv_prefill_impl<KBITS, VBITS, false>(t0, bg.y, 0u, 1u, a, 0ull, 0ull, tid, lds);     \
}                                                                                             \
kernel void hix2_qwen4_qsa_attn_prefill_split_rkv_##SUFFIX(                                   \
    constant Hix2Qwen4QsaAttnSplitRkvArgs& args [[buffer(0)]],                                \
    uint3 bg [[threadgroup_position_in_grid]],                                                \
    uint tid [[thread_index_in_threadgroup]]) {                                               \
    constant Hix2Qwen4QsaAttnSplitArgs& sa = args.base;                                       \
    if (sa.num_kv_heads == 0u || (sa.num_q_heads % sa.num_kv_heads) != 0u || sa.head_dim != 256u) return; \
    const uint32_t gqa = sa.num_q_heads / sa.num_kv_heads;                                    \
    if (gqa == 0u || gqa > 8u) return;                                                        \
    const uint32_t chunk_br = (gqa <= 4u) ? 8u : (32u / gqa);                                 \
    const uint32_t t0 = bg.x * chunk_br;                                                      \
    if (t0 >= sa.m_tokens || bg.y >= sa.num_kv_heads || bg.z >= sa.num_splits) return;        \
    threadgroup QsaRkvLds<KBITS, VBITS> lds;                                                  \
    qsa_rkv_prefill_impl<KBITS, VBITS, true>(                                                 \
        t0, bg.y, bg.z, sa.num_splits, qsa_rkv_args_from_split(sa),                           \
        sa.partial_ml_va, sa.partial_acc_va, tid, lds);                                       \
}

DEFINE_QSA_RKV_SUITE(8b,  8u, 8u, false)
DEFINE_QSA_RKV_SUITE(6b,  6u, 6u, false)
DEFINE_QSA_RKV_SUITE(5b,  6u, 4u, false)
DEFINE_QSA_RKV_SUITE(4b,  4u, 4u, false)
DEFINE_QSA_RKV_SUITE(hi4, 4u, 4u, true)
#undef DEFINE_QSA_RKV_SUITE


// ===========================================================================
// 2-token (BM=16, BN=128, BK=256) Metal 4 NAX GQA-8 sparse prefill for HI2-KV
// Reuses hix2_qwen4_qsa_union_2tok and hix2_metal_rkv_gqa.h decode/FWHT32.
// Q is FWHT32-rotated once on stage into tg_q; K/V decode directly in the
// FWHT32 domain into tg_kv; inverse FWHT32 runs once in FP32 via tg_kv alias.
// ===========================================================================
#if HIX2_METAL_HAS_NAX
struct Qsa2TokRkvLds {
    half tg_q[16 * 256];     // 8 KiB
    half tg_kv[32 * 256];    // 16 KiB (aliased as float[16 * 256] in epilogue)
    float tg_s[16 * 32];     // 2 KiB
    half tg_p[16 * 32];      // 1 KiB
    float tg_alpha[16];      // 64 B
    float tg_inv_l[16];      // 64 B
    uint32_t tg_pb[32];      // 128 B
    uint32_t tg_ps[32];      // 128 B
    uint32_t tg_kp[32];      // 128 B
    uint8_t tg_m2[32];       // 32 B
};

template <uint32_t KBits, uint32_t VBits>
static inline void qsa_attn_2tok_rkv_impl(
    constant Hix2Qwen4QsaAttnArgs& args,
    uint3 bg,
    uint tid,
    threadgroup Qsa2TokRkvLds& lds) {
    const uint grp = bg.x;
    const uint t0 = grp * 2u;
    const uint kh = bg.y;
    const uint M = args.m_tokens;
    if (t0 >= M || kh >= args.num_kv_heads || args.head_dim != 256u ||
        args.compress_ratio == 0u || args.block_size == 0u) return;

    const uint R = args.compress_ratio;
    const uint u_cnt = min(reinterpret_cast<const device uint32_t*>(args.sel_counts_va)[grp], args.max_sel_blocks);
    const device uint32_t* ub = reinterpret_cast<const device uint32_t*>(args.sel_blocks_va) + uint64_t(grp) * args.max_sel_blocks;
    const uint sel_items = u_cnt * R;
    const uint g_cnt = min(2u, M - t0);
    const uint p_min = args.pos_start + t0;
    const uint p_max = min(args.pos_start + t0 + g_cnt - 1u, args.seq_len_total > 0u ? (args.seq_len_total - 1u) : 0u);
    const uint min_tail = ((p_min + 1u) / R) * R;
    const uint max_end = min(p_max + 1u, args.seq_len_total);
    const uint tail_len = (max_end > min_tail) ? (max_end - min_tail) : 0u;
    const uint total_items = sel_items + tail_len;

    const uint wave = tid >> 5;
    const uint lane = tid & 31u;
    const uint g_in_b = lane >> 3;
    const uint tl = lane & 7u;

    constexpr uint32_t kKBytes = hix2_metal::rkv_gqa_rec_bytes<KBits, 256u>();
    constexpr uint32_t kVBytes = hix2_metal::rkv_gqa_rec_bytes<VBits, 256u>();
    const uint64_t pool_recs = uint64_t(args.num_kv_heads) * args.block_size;
    const uint64_t blk_bytes = pool_recs * (kKBytes + kVBytes);
    const uint64_t v_blk_off = pool_recs * kKBytes;
    const device uint32_t* bt = reinterpret_cast<const device uint32_t*>(args.block_table_va);
    const device int32_t* kv_res = (args.kv_res_va != 0ull)
        ? reinterpret_cast<const device int32_t*>(args.kv_res_va)
        : nullptr;
    const device uint8_t* kv_pool = reinterpret_cast<const device uint8_t*>(args.kv_pool_va);
    const device uint16_t* q_base = reinterpret_cast<const device uint16_t*>(args.q_va);
    const float scale_log2 = args.attn_scale * HIX2_LOG2E;

    threadgroup half* tg_q = lds.tg_q;
    threadgroup half* tg_kv = lds.tg_kv;
    threadgroup float* tg_s = lds.tg_s;
    threadgroup half* tg_p = lds.tg_p;
    threadgroup float* tg_alpha = lds.tg_alpha;
    threadgroup float* tg_inv_l = lds.tg_inv_l;
    threadgroup uint32_t* tg_pb = lds.tg_pb;
    threadgroup uint32_t* tg_ps = lds.tg_ps;
    threadgroup uint32_t* tg_kp = lds.tg_kp;
    threadgroup uint8_t* tg_m2 = lds.tg_m2;

    // Stage Q[16, 256] in FWHT32-rotated domain (exact match to qsa_rkv_attn_impl).
    threadgroup uint2* tg_q_u2 = reinterpret_cast<threadgroup uint2*>(tg_q);
    #pragma unroll
    for (uint j = 0u; j < 2u; ++j) {
        const uint r = wave + j * 8u;
        const uint q_t = t0 + (r >> 3);
        const uint q_h = kh * 8u + (r & 7u);
        const bool q_ok = (q_t < M);
        const uint64_t q_row_off = (uint64_t(q_t) * args.num_q_heads + q_h) * 256u;
        #pragma unroll
        for (uint b = 0u; b < 2u; ++b) {
            uint2 out_q = uint2(0u, 0u);
            if (q_ok) {
                const uint2 qp = *reinterpret_cast<const device uint2*>(q_base + q_row_off + b * 128u + lane * 4u);
                const float4 qv = hix2_metal::rkv_unpack_u2_f4(qp);
                float q0 = qv.x, q1 = qv.y, q2 = qv.z, q3 = qv.w;
                hix2_metal::rkv_fwht32_fwd_b4(q0, q1, q2, q3, b * 4u + g_in_b, lane);
                out_q = uint2(hix2_metal::rkv_gqa_pack_h2(q0, q1), hix2_metal::rkv_gqa_pack_h2(q2, q3));
            }
            tg_q_u2[r * 64u + b * 32u + lane] = out_q;
        }
    }

    using PvSpec = hix2_metal::KirMetalNaxTileSpec<16, 128, 32, 8, half, half, float, false, false, true, 1, 0>;
    using TgMat = metal::tensor<threadgroup half, metal::dextents<int32_t, 2>, metal::tensor_inline>;
    constexpr auto qk_desc = mpp::tensor_ops::matmul2d_descriptor(
        16, 32, 256, false, true, true, mpp::tensor_ops::matmul2d_descriptor::mode::multiply);
    mpp::tensor_ops::matmul2d<qk_desc, metal::execution_simdgroups<8>> qk_op;
    PvSpec::op_type pv_op;
    auto qk_cT = qk_op.get_destination_cooperative_tensor<TgMat, TgMat, float>();
    auto pv_cT0 = pv_op.get_destination_cooperative_tensor<PvSpec::tg_tensor_a, PvSpec::tg_tensor_b, float>();
    auto pv_cT1 = pv_op.get_destination_cooperative_tensor<PvSpec::tg_tensor_a, PvSpec::tg_tensor_b, float>();
    constexpr int PV_CAP = (16 * 128) / 256;
    uint8_t pv_lm[PV_CAP];
    #pragma unroll
    for (uint16_t i = 0u; i < PV_CAP; ++i) {
        if (pv_cT0.is_valid_element(i)) {
            pv_cT0[i] = 0.0f;
            pv_cT1[i] = 0.0f;
            pv_lm[i] = uint8_t(pv_cT0.get_multidimensional_index(i)[1]);
        } else {
            pv_lm[i] = 0u;
        }
    }

    float m_cur[2] = { -1.0e30f, -1.0e30f };
    float l_cur[2] = { 0.0f, 0.0f };
    TgMat tQ(tg_q, metal::dextents<int32_t, 2>(256, 16), metal::array<int32_t, 2>{1, 256});
    TgMat tK(tg_kv, metal::dextents<int32_t, 2>(256, 32), metal::array<int32_t, 2>{1, 256});
    TgMat tP(tg_p, metal::dextents<int32_t, 2>(32, 16), metal::array<int32_t, 2>{1, 32});
    TgMat tV0(tg_kv, metal::dextents<int32_t, 2>(128, 32), metal::array<int32_t, 2>{1, 256});
    TgMat tV1(tg_kv + 128u, metal::dextents<int32_t, 2>(128, 32), metal::array<int32_t, 2>{1, 256});

    auto resolve_meta = [&](uint base_idx) {
        if (tid < 32u) {
            uint32_t pb_c = 0u;
            uint32_t ps_c = 0u;
            uint32_t kp_c = 0xFFFFFFFFu;
            uint8_t m2 = 0u;
            const uint idx = base_idx + tid;
            if (idx < total_items) {
                if (idx < sel_items) {
                    const uint32_t ue = ub[idx / R];
                    kp_c = (ue >> 2) * R + (idx % R);
                    m2 = uint8_t(ue & 3u);
                } else {
                    kp_c = min_tail + (idx - sel_items);
                    m2 = 0x83u;
                }
                if (kp_c < args.seq_len_total) {
                    uint32_t blk_c = bt[kp_c / args.block_size];
                    if (kv_res != nullptr) {
                        const int32_t mapped = kv_res[blk_c];
                        if (mapped < 0) m2 = 0u;
                        else blk_c = uint32_t(mapped);
                    }
                    pb_c = blk_c;
                    ps_c = kp_c % args.block_size;
                } else {
                    m2 = 0u;
                }
            }
            tg_pb[tid] = pb_c;
            tg_ps[tid] = ps_c;
            tg_kp[tid] = kp_c;
            tg_m2[tid] = m2;
        }
    };
    resolve_meta(0u);
    threadgroup_barrier(mem_flags::mem_threadgroup);

    threadgroup uint2* tg_kv_u2 = reinterpret_cast<threadgroup uint2*>(tg_kv);
    for (uint base_idx = 0u; base_idx < total_items; base_idx += 32u) {
        uint32_t pb_r[4];
        uint32_t ps_r[4];
        bool ok_r[4];
        #pragma unroll
        for (uint j = 0u; j < 4u; ++j) {
            const uint r = wave + j * 8u;
            ok_r[j] = (tg_m2[r] != 0u);
            pb_r[j] = tg_pb[r];
            ps_r[j] = tg_ps[r];
            uint2 h0 = uint2(0u, 0u), h1 = uint2(0u, 0u);
            if (ok_r[j]) {
                const uint64_t intra = uint64_t(kh) * args.block_size + ps_r[j];
                const device uint8_t* k_rec = kv_pool + uint64_t(pb_r[j]) * blk_bytes + intra * kKBytes;
                uint32_t kw0 = 0u, kw1 = 0u;
                float ksc0 = 0.0f, ksc1 = 0.0f;
                hix2_metal::rkv_decode_x4_i8_dev<KBits, 256u>(k_rec, g_in_b, tl, kw0, ksc0);
                hix2_metal::rkv_decode_x4_i8_dev<KBits, 256u>(k_rec, 4u + g_in_b, tl, kw1, ksc1);
                h0 = hix2_metal::rkv_i8x4_to_h2_pair<KBits>(kw0, ksc0);
                h1 = hix2_metal::rkv_i8x4_to_h2_pair<KBits>(kw1, ksc1);
            }
            tg_kv_u2[r * 64u + lane] = h0;
            tg_kv_u2[r * 64u + 32u + lane] = h1;
        }
        const uint32_t kp_l = tg_kp[lane];
        const uint8_t m2_l = tg_m2[lane];
        const bool is_tail_l = (m2_l & 0x80u) != 0u;
        threadgroup_barrier(mem_flags::mem_threadgroup);

        #pragma unroll
        for (uint16_t i = 0u; i < qk_cT.get_capacity(); ++i) {
            if (qk_cT.is_valid_element(i)) qk_cT[i] = 0.0f;
        }
        qk_op.run(tQ, tK, qk_cT);
        #pragma unroll
        for (uint16_t i = 0u; i < qk_cT.get_capacity(); ++i) {
            if (qk_cT.is_valid_element(i)) {
                auto cd = qk_cT.get_multidimensional_index(i);
                tg_s[uint32_t(cd[1]) * 32u + uint32_t(cd[0])] = qk_cT[i];
            }
        }

        // Prefetch & decode V[32, 256] into registers while QK finishes writing tg_s.
        uint2 vh0[4], vh1[4];
        #pragma unroll
        for (uint j = 0u; j < 4u; ++j) {
            if (ok_r[j]) {
                const uint64_t intra = uint64_t(kh) * args.block_size + ps_r[j];
                const device uint8_t* v_rec = kv_pool + uint64_t(pb_r[j]) * blk_bytes + v_blk_off + intra * kVBytes;
                uint32_t vw0 = 0u, vw1 = 0u;
                float vsc0 = 0.0f, vsc1 = 0.0f;
                hix2_metal::rkv_decode_x4_i8_dev<VBits, 256u>(v_rec, g_in_b, tl, vw0, vsc0);
                hix2_metal::rkv_decode_x4_i8_dev<VBits, 256u>(v_rec, 4u + g_in_b, tl, vw1, vsc1);
                vh0[j] = hix2_metal::rkv_i8x4_to_h2_pair<VBits>(vw0, vsc0);
                vh1[j] = hix2_metal::rkv_i8x4_to_h2_pair<VBits>(vw1, vsc1);
            } else {
                vh0[j] = uint2(0u, 0u);
                vh1[j] = uint2(0u, 0u);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        #pragma unroll
        for (uint g = 0u; g < 2u; ++g) {
            const uint r = wave * 2u + g;
            const uint tg = r >> 3;
            const uint p_r = args.pos_start + t0 + tg;
            const uint ts_r = ((p_r + 1u) / R) * R;
            const bool vld = (tg < g_cnt) && ((m2_l & (1u << tg)) != 0u) && (kp_l <= p_r) && (!is_tail_l || kp_l >= ts_r);
            const float s_log2 = vld ? (tg_s[r * 32u + lane] * scale_log2) : -1.0e30f;
            const float row_max = simd_max(s_log2);
            float alpha = 1.0f;
            float p_w = 0.0f;
            if (row_max > -1.0e29f) {
                const float m_new = max(m_cur[g], row_max);
                alpha = (m_cur[g] > -1.0e29f) ? exp2(m_cur[g] - m_new) : 0.0f;
                p_w = vld ? exp2(s_log2 - m_new) : 0.0f;
                l_cur[g] = fma(l_cur[g], alpha, simd_sum(p_w));
                m_cur[g] = m_new;
            }
            tg_p[r * 32u + lane] = half(p_w);
            if (lane == 0u) tg_alpha[r] = alpha;
        }
        #pragma unroll
        for (uint j = 0u; j < 4u; ++j) {
            const uint r = wave + j * 8u;
            tg_kv_u2[r * 64u + lane] = vh0[j];
            tg_kv_u2[r * 64u + 32u + lane] = vh1[j];
        }
        if (base_idx + 32u < total_items) resolve_meta(base_idx + 32u);
        threadgroup_barrier(mem_flags::mem_threadgroup);

        #pragma unroll
        for (uint16_t i = 0u; i < PV_CAP; ++i) {
            if (!pv_cT0.is_valid_element(i)) continue;
            const float a_r = tg_alpha[pv_lm[i]];
            pv_cT0[i] *= a_r;
            pv_cT1[i] *= a_r;
        }
        pv_op.run(tP, tV0, pv_cT0);
        pv_op.run(tP, tV1, pv_cT1);
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    #pragma unroll
    for (uint g = 0u; g < 2u; ++g) {
        if (lane == 0u) tg_inv_l[wave * 2u + g] = (l_cur[g] > 0.0f) ? (1.0f / l_cur[g]) : 0.0f;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // Reuse dead tg_kv[32*256 half = 16 KiB] as FP32 tg_o[16*256] for exact inverse FWHT32.
    threadgroup float* tg_o = reinterpret_cast<threadgroup float*>(tg_kv);
    #pragma unroll
    for (uint16_t i = 0u; i < PV_CAP; ++i) {
        if (!pv_cT0.is_valid_element(i)) continue;
        auto coord = pv_cT0.get_multidimensional_index(i);
        const uint r = uint(coord[1]);
        const uint d0 = uint(coord[0]);
        const float inv_l = tg_inv_l[r];
        tg_o[r * 256u + d0] = pv_cT0[i] * inv_l;
        tg_o[r * 256u + 128u + d0] = pv_cT1[i] * inv_l;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const device uint16_t* gate_base = reinterpret_cast<const device uint16_t*>(args.gate_va);
    device uint16_t* out_base = reinterpret_cast<device uint16_t*>(args.out_va);
    threadgroup const float4* tg_o_f4 = reinterpret_cast<threadgroup const float4*>(tg_o);
    #pragma unroll
    for (uint j = 0u; j < 2u; ++j) {
        const uint r = wave + j * 8u;
        const uint tg = r >> 3;
        if (tg >= g_cnt) continue;
        const uint qh = kh * 8u + (r & 7u);
        const uint64_t q_off = (uint64_t(t0 + tg) * args.num_q_heads + qh) * 256u;
        #pragma unroll
        for (uint b = 0u; b < 2u; ++b) {
            const float4 ov = tg_o_f4[r * 64u + b * 32u + lane];
            float o0 = ov.x, o1 = ov.y, o2 = ov.z, o3 = ov.w;
            hix2_metal::rkv_fwht32_inv_b4(o0, o1, o2, o3, b * 4u + g_in_b, lane);
            const uint d = b * 128u + lane * 4u;
            const float4 gf = hix2_metal::rkv_unpack_u2_f4(*reinterpret_cast<const device uint2*>(gate_base + q_off + d));
            *reinterpret_cast<device uint2*>(out_base + q_off + d) = uint2(
                hix2_metal::rkv_gqa_pack_h2(o0 / (1.0f + exp(-gf.x)), o1 / (1.0f + exp(-gf.y))),
                hix2_metal::rkv_gqa_pack_h2(o2 / (1.0f + exp(-gf.z)), o3 / (1.0f + exp(-gf.w))));
        }
    }
}

#define DEFINE_QSA_2TOK_RKV(SUFFIX, KBITS, VBITS)                             \
kernel void hix2_qwen4_qsa_attn_2tok_rkv_##SUFFIX(                            \
    constant Hix2Qwen4QsaAttnArgs& args [[buffer(0)]],                        \
    uint3 bg [[threadgroup_position_in_grid]],                                \
    uint tid [[thread_index_in_threadgroup]]) {                               \
    threadgroup Qsa2TokRkvLds lds;                                            \
    qsa_attn_2tok_rkv_impl<KBITS, VBITS>(args, bg, tid, lds);                 \
}

DEFINE_QSA_2TOK_RKV(8b, 8u, 8u)
DEFINE_QSA_2TOK_RKV(6b, 6u, 6u)
DEFINE_QSA_2TOK_RKV(5b, 6u, 4u)
DEFINE_QSA_2TOK_RKV(4b, 4u, 4u)
#undef DEFINE_QSA_2TOK_RKV
#endif
