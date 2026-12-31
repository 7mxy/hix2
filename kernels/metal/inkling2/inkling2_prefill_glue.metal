// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the hix2 project
//
// HIX2-KIR-METAL: Apple Silicon Metal 4 / SIMD32 prefill glue kernels for Inkling-2.
// Mirrors kernels/hip/inkling2/inkling2_prefill_glue.hip using exact ABI structs in [[buffer(0)]].

#include "hix2_metal_common.h"
#include "hix2_metal_reduce.h"

static inline uint16_t ink2_f2bf16_rtne_bits(float v) {
    uint32_t b = as_type<uint32_t>(v);
    const uint32_t lsb = (b >> 16) & 1u;
    b += 0x7FFFu + lsb;
    return uint16_t(b >> 16);
}

struct Hix2PrefillEmbedArgs {
    uint64_t tokens_va;
    uint64_t embed_table_va;
    uint64_t embed_norm_w_va;
    uint64_t out_hidden_va;
    uint32_t m_tokens;
    uint32_t hidden_size;
    float rms_eps;
    uint32_t pad;
};

struct Hix2PrefillAttnResArgs {
    uint64_t block_states_va;
    uint64_t partial_va;
    uint64_t query_va;
    uint64_t norm_w_va;
    uint64_t out_f32_va;
    uint64_t out_f16_va;
    uint32_t m_tokens;
    uint32_t n_blocks;
    uint32_t num_queries;
    uint32_t hidden_size;
    uint32_t block_stride_elems;
    uint32_t tok_stride_elems;
    float eps;
    uint32_t pad;
};

struct Hix2PrefillMsgPrepArgs {
    uint64_t ar_qkv_va;
    uint64_t messages_va;
    uint64_t out_cat_va;
    uint32_t m_tokens;
    uint32_t hidden_size;
    uint32_t num_streams;
    uint32_t is_sliding;
    float rms_eps;
    uint32_t pad;
};

struct Hix2PrefillMsgMixArgs {
    uint64_t ar_qkv_va;
    uint64_t messages_va;
    uint64_t g_low_va;
    uint64_t w_forget_va;
    uint64_t w_msg_va;
    uint64_t norm_w_va;
    uint64_t out_f16_va;
    uint32_t m_tokens;
    uint32_t hidden_size;
    uint32_t gate_rank;
    uint32_t num_streams;
    uint32_t is_sliding;
    float rms_eps;
};

struct Hix2PrefillMsgMixGvArgs {
    uint64_t ar_qkv_va;
    uint64_t messages_va;
    uint64_t g_low_va;
    uint64_t w_forget_va;
    uint64_t w_msg_va;
    uint64_t out_gv_f32_va;
    uint32_t m_tokens;
    uint32_t hidden_size;
    uint32_t gate_rank;
    uint32_t num_streams;
    uint32_t is_sliding;
    uint32_t pad;
};

struct Hix2PrefillMsgNormArgs {
    uint64_t gv_f32_va;
    uint64_t norm_w_va;
    uint64_t out_f16_va;
    uint32_t m_tokens;
    uint32_t hidden_size;
    uint32_t num_streams;
    uint32_t is_sliding;
    float rms_eps;
    uint32_t pad;
};

struct Hix2PrefillSconvResArgs {
    uint64_t o_out_va;
    uint64_t attn_state_va;
    uint64_t conv_w_va;
    uint64_t post_attn_va;
    uint64_t hidden_va;
    uint64_t residual_va;
    uint64_t block_states_va;
    uint32_t m_tokens;
    uint32_t hidden_size;
    uint32_t seq_pos_start;
    uint32_t is_boundary;
    uint32_t n_blocks;
    uint32_t block_stride_elems;
};

struct Hix2PrefillMoeAccumArgs {
    uint64_t expert_outs_va;
    uint64_t router_wts_va;
    uint64_t mlp_state_va;
    uint64_t conv_w_va;
    uint64_t residual_va;
    uint64_t hidden_va;
    uint32_t m_tokens;
    uint32_t hidden_size;
    uint32_t top_k;
    uint32_t seq_pos_start;
};

struct Hix2PrefillFinalNormArgs {
    uint64_t in_f32_va;
    uint64_t norm_w_va;
    uint64_t out_f16_va;
    uint64_t tap_bf16_va;
    uint32_t hidden_size;
    uint32_t write_tap;
    float rms_eps;
    uint32_t pad;
};

struct Hix2SconvCommitArgs {
    uint64_t src_va;
    uint64_t state_f32_va;
    uint32_t m_tokens;
    uint32_t hidden_size;
};

struct Hix2MoeCommitArgs {
    uint64_t expert_outs_va;
    uint64_t router_wts_va;
    uint64_t mlp_state_va;
    uint32_t m_tokens;
    uint32_t hidden_size;
    uint32_t top_k;
    uint32_t pad;
};

struct Hix2CaptureTapArgs {
    uint64_t src_f32_va;
    uint64_t dst_bf16_va;
    uint32_t hidden_size;
    uint32_t pad;
};

// 1. Batched Embed + EmbedNorm -> FP32 hidden[m_tokens, H]
kernel void hix2_embed_norm_prefill(
    constant Hix2PrefillEmbedArgs& args [[buffer(0)]],
    uint3 tg_id [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]]) {
    const uint32_t m = tg_id.x;
    if (m >= args.m_tokens) return;
    threadgroup float lds_w[8];
    const uint32_t H = args.hidden_size;
    const uint32_t tok = reinterpret_cast<device const uint32_t*>(args.tokens_va)[m];
    device const uint16_t* row = reinterpret_cast<device const uint16_t*>(args.embed_table_va) + uint64_t(tok) * H;
    device const float* ew = reinterpret_cast<device const float*>(args.embed_norm_w_va);
    device float* out = reinterpret_cast<device float*>(args.out_hidden_va) + uint64_t(m) * H;

    float sq = 0.0f;
    for (uint32_t h = tid; h < H; h += 256u) {
        const float x = hix2_h_bits2f(row[h]);
        sq += x * x;
    }
    const float inv = rsqrt(hix2_metal::kir_metal_block_sum_f32<256>(sq, tid, lds_w) / float(H) + args.rms_eps);
    for (uint32_t h = tid; h < H; h += 256u) {
        out[h] = hix2_h_bits2f(row[h]) * inv * ew[h];
    }
}

// 2. Batched AttnRes -> out_f32[q, M, H] + optional RMSNorm out_f16[q, M, H]
kernel void hix2_attn_res_prefill(
    constant Hix2PrefillAttnResArgs& args [[buffer(0)]],
    uint3 tg_id [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]]) {
    const uint32_t m = tg_id.x;
    if (m >= args.m_tokens) return;
    constexpr uint32_t kMaxStates = 16u;
    constexpr uint32_t kWaves = 8u;
    constexpr float kLog2E_AR = 1.4426950408889634f;

    threadgroup float lds2[40];
    threadgroup float lds_inv[kMaxStates];
    threadgroup float lds_w[4u * kMaxStates];

    const uint32_t wave = tid >> 5;
    const uint32_t lane = tid & 31u;
    const uint32_t H = args.hidden_size;
    const uint32_t M = args.m_tokens;
    const uint32_t n_blocks = args.n_blocks;
    const uint32_t n_states = n_blocks + 1u;
    if (n_states > kMaxStates) return;
    const uint32_t num_queries = args.num_queries;
    const uint32_t h4_cnt = H >> 2;
    const float scaling = rsqrt(float(H));
    const uint64_t tok_off = uint64_t(m) * H;
    const uint64_t out_q_stride = uint64_t(M) * H;

    device const float* block_states = reinterpret_cast<device const float*>(args.block_states_va) + uint64_t(m) * args.tok_stride_elems;
    device const float* partial = reinterpret_cast<device const float*>(args.partial_va) + tok_off;
    device const float* query = reinterpret_cast<device const float*>(args.query_va);
    device const float* norm_w = reinterpret_cast<device const float*>(args.norm_w_va);
    device float* out_f32 = (args.out_f32_va != 0ull) ? (reinterpret_cast<device float*>(args.out_f32_va) + tok_off) : nullptr;
    device uint16_t* out_f16 = (args.out_f16_va != 0ull) ? (reinterpret_cast<device uint16_t*>(args.out_f16_va) + tok_off) : nullptr;

    device const float4* q0 = reinterpret_cast<device const float4*>(query + 0u * H);
    device const float4* q1 = reinterpret_cast<device const float4*>(query + 1u * H);
    device const float4* q2 = reinterpret_cast<device const float4*>(query + 2u * H);
    device const float4* q3 = reinterpret_cast<device const float4*>(query + 3u * H);

    for (uint32_t s = 0u; s < n_states; ++s) {
        device const float4* st_ptr = reinterpret_cast<device const float4*>(
            (s < n_blocks) ? (block_states + uint64_t(s) * args.block_stride_elems) : partial);
        float sq = 0.0f, d0 = 0.0f, d1 = 0.0f, d2 = 0.0f, d3 = 0.0f;
        for (uint32_t h4 = tid; h4 < h4_cnt; h4 += 256u) {
            const float4 x = st_ptr[h4];
            sq += x.x * x.x + x.y * x.y + x.z * x.z + x.w * x.w;
            const float4 y0 = q0[h4];
            d0 += x.x * y0.x + x.y * y0.y + x.z * y0.z + x.w * y0.w;
            if (num_queries > 1u) {
                const float4 y1 = q1[h4];
                d1 += x.x * y1.x + x.y * y1.y + x.z * y1.z + x.w * y1.w;
            }
            if (num_queries > 2u) {
                const float4 y2 = q2[h4];
                d2 += x.x * y2.x + x.y * y2.y + x.z * y2.z + x.w * y2.w;
            }
            if (num_queries > 3u) {
                const float4 y3 = q3[h4];
                d3 += x.x * y3.x + x.y * y3.y + x.z * y3.z + x.w * y3.w;
            }
        }
        sq = simd_sum(sq);
        d0 = simd_sum(d0);
        if (num_queries > 1u) d1 = simd_sum(d1);
        if (num_queries > 2u) d2 = simd_sum(d2);
        if (num_queries > 3u) d3 = simd_sum(d3);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (lane == 0u) {
            lds2[0u * kWaves + wave] = sq;
            lds2[1u * kWaves + wave] = d0;
            if (num_queries > 1u) lds2[2u * kWaves + wave] = d1;
            if (num_queries > 2u) lds2[3u * kWaves + wave] = d2;
            if (num_queries > 3u) lds2[4u * kWaves + wave] = d3;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (tid == 0u) {
            float tot_sq = 0.0f, tot0 = 0.0f, tot1 = 0.0f, tot2 = 0.0f, tot3 = 0.0f;
            for (uint32_t w = 0u; w < kWaves; ++w) {
                tot_sq += lds2[0u * kWaves + w];
                tot0 += lds2[1u * kWaves + w];
                if (num_queries > 1u) tot1 += lds2[2u * kWaves + w];
                if (num_queries > 2u) tot2 += lds2[3u * kWaves + w];
                if (num_queries > 3u) tot3 += lds2[4u * kWaves + w];
            }
            const float inv_rms = rsqrt(tot_sq / float(H) + args.eps);
            lds_inv[s] = inv_rms;
            lds_w[0u * kMaxStates + s] = tot0 * inv_rms * scaling;
            if (num_queries > 1u) lds_w[1u * kMaxStates + s] = tot1 * inv_rms * scaling;
            if (num_queries > 2u) lds_w[2u * kMaxStates + s] = tot2 * inv_rms * scaling;
            if (num_queries > 3u) lds_w[3u * kMaxStates + s] = tot3 * inv_rms * scaling;
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (tid == 0u) {
        for (uint32_t q = 0u; q < num_queries; ++q) {
            float mv = lds_w[q * kMaxStates];
            for (uint32_t s = 1u; s < n_states; ++s) mv = fmax(mv, lds_w[q * kMaxStates + s]);
            float denom = 0.0f;
            for (uint32_t s = 0u; s < n_states; ++s) {
                const float e = exp2((lds_w[q * kMaxStates + s] - mv) * kLog2E_AR);
                lds_w[q * kMaxStates + s] = e;
                denom += e;
            }
            const float inv_d = 1.0f / denom;
            for (uint32_t s = 0u; s < n_states; ++s) lds_w[q * kMaxStates + s] *= inv_d;
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (norm_w == nullptr && out_f32 != nullptr && num_queries > 1u && num_queries <= 4u) {
        for (uint32_t h4 = tid; h4 < h4_cnt; h4 += 256u) {
            float4 acc0(0.0f), acc1(0.0f), acc2(0.0f), acc3(0.0f);
            for (uint32_t s = 0u; s < n_states; ++s) {
                device const float4* st_ptr = reinterpret_cast<device const float4*>(
                    (s < n_blocks) ? (block_states + uint64_t(s) * args.block_stride_elems) : partial);
                const float inv_s = lds_inv[s];
                const float4 v = st_ptr[h4];
                acc0 += (lds_w[0u * kMaxStates + s] * inv_s) * v;
                acc1 += (lds_w[1u * kMaxStates + s] * inv_s) * v;
                if (num_queries > 2u) acc2 += (lds_w[2u * kMaxStates + s] * inv_s) * v;
                if (num_queries > 3u) acc3 += (lds_w[3u * kMaxStates + s] * inv_s) * v;
            }
            reinterpret_cast<device float4*>(out_f32 + 0u * out_q_stride)[h4] = acc0;
            reinterpret_cast<device float4*>(out_f32 + 1u * out_q_stride)[h4] = acc1;
            if (num_queries > 2u) reinterpret_cast<device float4*>(out_f32 + 2u * out_q_stride)[h4] = acc2;
            if (num_queries > 3u) reinterpret_cast<device float4*>(out_f32 + 3u * out_q_stride)[h4] = acc3;
        }
        return;
    }

    for (uint32_t q = 0u; q < num_queries; ++q) {
        const uint64_t q_out_off = uint64_t(q) * out_q_stride;
        float out_sq = 0.0f;
        for (uint32_t h4 = tid; h4 < h4_cnt; h4 += 256u) {
            float4 acc(0.0f);
            for (uint32_t s = 0u; s < n_states; ++s) {
                device const float4* st_ptr = reinterpret_cast<device const float4*>(
                    (s < n_blocks) ? (block_states + uint64_t(s) * args.block_stride_elems) : partial);
                acc += (lds_w[q * kMaxStates + s] * lds_inv[s]) * st_ptr[h4];
            }
            if (out_f32 != nullptr) reinterpret_cast<device float4*>(out_f32 + q_out_off)[h4] = acc;
            out_sq += acc.x * acc.x + acc.y * acc.y + acc.z * acc.z + acc.w * acc.w;
        }
        if (norm_w != nullptr && out_f16 != nullptr) {
            const float inv_o = rsqrt(hix2_metal::kir_metal_block_sum_f32<256>(out_sq, tid, lds2) / float(H) + args.eps);
            device const float4* nw4 = reinterpret_cast<device const float4*>(norm_w + uint64_t(q) * H);
            device uint2* dst2 = reinterpret_cast<device uint2*>(out_f16 + q_out_off);
            if (out_f32 != nullptr) {
                device const float4* src4 = reinterpret_cast<device const float4*>(out_f32 + q_out_off);
                for (uint32_t h4 = tid; h4 < h4_cnt; h4 += 256u) {
                    const float4 v = src4[h4];
                    const float4 w = nw4[h4];
                    dst2[h4] = uint2(
                        hix2_pack_h2_bits(v.x * inv_o * w.x, v.y * inv_o * w.y),
                        hix2_pack_h2_bits(v.z * inv_o * w.z, v.w * inv_o * w.w));
                }
            } else {
                for (uint32_t h4 = tid; h4 < h4_cnt; h4 += 256u) {
                    float4 acc(0.0f);
                    for (uint32_t s = 0u; s < n_states; ++s) {
                        device const float4* st_ptr = reinterpret_cast<device const float4*>(
                            (s < n_blocks) ? (block_states + uint64_t(s) * args.block_stride_elems) : partial);
                        acc += (lds_w[q * kMaxStates + s] * lds_inv[s]) * st_ptr[h4];
                    }
                    const float4 w = nw4[h4];
                    dst2[h4] = uint2(
                        hix2_pack_h2_bits(acc.x * inv_o * w.x, acc.y * inv_o * w.y),
                        hix2_pack_h2_bits(acc.z * inv_o * w.z, acc.w * inv_o * w.w));
                }
            }
        }
    }
}

// 3. Batched MsgGate Prep: cat[s, M, 2*H] (f16)
kernel void hix2_msg_gate_prep_prefill(
    constant Hix2PrefillMsgPrepArgs& args [[buffer(0)]],
    uint3 tg_id [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]]) {
    const uint32_t m = tg_id.x;
    const uint32_t s = tg_id.y;
    if (m >= args.m_tokens || s >= args.num_streams) return;
    threadgroup float lds_w[8];
    const uint32_t H = args.hidden_size;
    const uint32_t M = args.m_tokens;
    const uint32_t x_slot = (args.is_sliding != 0u) ? 0u : s;
    device const float* x_s = reinterpret_cast<device const float*>(args.ar_qkv_va) + (uint64_t(x_slot) * M + m) * H;
    device const float* m_s = reinterpret_cast<device const float*>(args.messages_va) + (uint64_t(s) * M + m) * H;
    device uint16_t* cat = reinterpret_cast<device uint16_t*>(args.out_cat_va) + (uint64_t(s) * M + m) * (2u * H);

    float sq_h = 0.0f, sq_m = 0.0f;
    for (uint32_t h = tid; h < H; h += 256u) {
        sq_h += x_s[h] * x_s[h];
        sq_m += m_s[h] * m_s[h];
    }
    const float inv_h = rsqrt(hix2_metal::kir_metal_block_sum_f32<256>(sq_h, tid, lds_w) / float(H) + args.rms_eps);
    const float inv_m = rsqrt(hix2_metal::kir_metal_block_sum_f32<256>(sq_m, tid, lds_w) / float(H) + args.rms_eps);
    for (uint32_t h = tid; h < H; h += 256u) {
        cat[h] = hix2_f2h_bits(x_s[h] * inv_h);
        cat[H + h] = hix2_f2h_bits(m_s[h] * inv_m);
    }
}

// 4. Batched MsgGate Mix + RMSNorm
kernel void hix2_msg_gate_mix_norm_prefill(
    constant Hix2PrefillMsgMixArgs& args [[buffer(0)]],
    uint3 tg_id [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]]) {
    const uint32_t m = tg_id.x;
    const uint32_t s = tg_id.y;
    if (m >= args.m_tokens || s >= args.num_streams) return;
    threadgroup float4 s_glow4[16];
    threadgroup float* s_glow = reinterpret_cast<threadgroup float*>(s_glow4);
    threadgroup float s_gv[2304];
    threadgroup float lds_w[8];

    const uint32_t wave = tid >> 5;
    const uint32_t lane = tid & 31u;
    const uint32_t H = args.hidden_size;
    const uint32_t M = args.m_tokens;
    const uint32_t rank = args.gate_rank;
    const uint32_t x_slot = (args.is_sliding != 0u) ? 0u : s;

    device const float* gl_g = reinterpret_cast<device const float*>(args.g_low_va) + (uint64_t(s) * M + m) * rank;
    if (tid < rank) s_glow[tid] = gl_g[tid];
    threadgroup_barrier(mem_flags::mem_threadgroup);

    device const float* x_s = reinterpret_cast<device const float*>(args.ar_qkv_va) + (uint64_t(x_slot) * M + m) * H;
    device const float* m_s = reinterpret_cast<device const float*>(args.messages_va) + (uint64_t(s) * M + m) * H;
    device const float* wf_s = reinterpret_cast<device const float*>(args.w_forget_va) + uint64_t(s) * H * rank;
    device const float* wg_s = reinterpret_cast<device const float*>(args.w_msg_va) + uint64_t(s) * H * rank;
    device const float* nw = reinterpret_cast<device const float*>(args.norm_w_va) + uint64_t(x_slot) * H;
    device uint16_t* dst = reinterpret_cast<device uint16_t*>(args.out_f16_va) + (uint64_t(s) * M + m) * H;

    float sq_sum = 0.0f;
    if (rank == 64u && H <= 2304u && ((args.w_forget_va | args.w_msg_va) & 15ull) == 0ull) {
        const uint32_t sub_row = lane >> 4;
        const uint32_t sub_col = lane & 15u;
        const float4 g4 = *reinterpret_cast<threadgroup const float4*>(s_glow + sub_col * 4u);
        for (uint32_t h_base = wave * 2u; h_base < H; h_base += 16u) {
            const uint32_t h = h_base + sub_row;
            float df = 0.0f, dm = 0.0f;
            if (h < H) {
                const float4 wf4 = reinterpret_cast<device const float4*>(wf_s + uint64_t(h) * 64u)[sub_col];
                const float4 wg4 = reinterpret_cast<device const float4*>(wg_s + uint64_t(h) * 64u)[sub_col];
                df = dot(wf4, g4);
                dm = dot(wg4, g4);
            }
            df += simd_shuffle_xor(df, ushort(1u));
            df += simd_shuffle_xor(df, ushort(2u));
            df += simd_shuffle_xor(df, ushort(4u));
            df += simd_shuffle_xor(df, ushort(8u));
            dm += simd_shuffle_xor(dm, ushort(1u));
            dm += simd_shuffle_xor(dm, ushort(2u));
            dm += simd_shuffle_xor(dm, ushort(4u));
            dm += simd_shuffle_xor(dm, ushort(8u));
            if (sub_col == 0u && h < H) {
                const float gv = (1.0f - tanh(df)) * x_s[h] + tanh(dm) * m_s[h];
                s_gv[h] = gv;
                sq_sum += gv * gv;
            }
        }
    } else {
        for (uint32_t h = wave; h < H; h += 8u) {
            device const float* wfr = wf_s + uint64_t(h) * rank;
            device const float* wgr = wg_s + uint64_t(h) * rank;
            float df = 0.0f, dm = 0.0f;
            for (uint32_t r = lane; r < rank; r += 32u) {
                const float g = s_glow[r];
                df += wfr[r] * g;
                dm += wgr[r] * g;
            }
            df = simd_sum(df);
            dm = simd_sum(dm);
            if (lane == 0u) {
                const float gv = (1.0f - tanh(df)) * x_s[h] + tanh(dm) * m_s[h];
                s_gv[h] = gv;
                sq_sum += gv * gv;
            }
        }
    }
    const float inv_g = rsqrt(hix2_metal::kir_metal_block_sum_f32<256>(sq_sum, tid, lds_w) / float(H) + args.rms_eps);
    if ((H & 3u) == 0u && ((reinterpret_cast<uint64_t>(nw) & 15ull) == 0ull) && ((reinterpret_cast<uint64_t>(dst) & 7ull) == 0ull)) {
        device const float4* nw4 = reinterpret_cast<device const float4*>(nw);
        device uint2* dst2 = reinterpret_cast<device uint2*>(dst);
        for (uint32_t h4 = tid; h4 < (H >> 2); h4 += 256u) {
            const float4 w = nw4[h4];
            const uint32_t h = h4 * 4u;
            dst2[h4] = uint2(
                hix2_pack_h2_bits(s_gv[h + 0u] * inv_g * w.x, s_gv[h + 1u] * inv_g * w.y),
                hix2_pack_h2_bits(s_gv[h + 2u] * inv_g * w.z, s_gv[h + 3u] * inv_g * w.w));
        }
    } else {
        for (uint32_t h = tid; h < H; h += 256u) dst[h] = hix2_f2h_bits(s_gv[h] * inv_g * nw[h]);
    }
}

// 4a. Tiled MsgGate Mix -> FP32 gv[s, M, H] (24,832 B TG < 32 KiB)
kernel void hix2_msg_gate_mix_gv_prefill(
    constant Hix2PrefillMsgMixGvArgs& args [[buffer(0)]],
    uint3 tg_id [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]]) {
    const uint32_t h0 = tg_id.x * 32u;
    const uint32_t m0 = tg_id.y * 32u;
    const uint32_t s = tg_id.z;
    const uint32_t H = args.hidden_size;
    const uint32_t M = args.m_tokens;
    const uint32_t rank = args.gate_rank;
    if (h0 >= H || m0 >= M || s >= args.num_streams) return;

    threadgroup float4 s_g4[32][16];
    threadgroup float (*s_g)[64] = reinterpret_cast<threadgroup float (*)[64]>(s_g4);
    threadgroup float s_wf[32][65];
    threadgroup float s_wm[32][65];

    const uint32_t wave = tid >> 5;
    const uint32_t lane = tid & 31u;
    const uint32_t x_slot = (args.is_sliding != 0u) ? 0u : s;
    const uint32_t m_cnt = min(32u, M - m0);
    const uint32_t h_cnt = min(32u, H - h0);

    device const float* gl_g = reinterpret_cast<device const float*>(args.g_low_va) + uint64_t(s) * M * rank;
    device const float* wf_s = reinterpret_cast<device const float*>(args.w_forget_va) + uint64_t(s) * H * rank;
    device const float* wg_s = reinterpret_cast<device const float*>(args.w_msg_va) + uint64_t(s) * H * rank;
    float df[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    float dm[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    const bool can_v4 = ((rank & 3u) == 0u) && (((args.g_low_va | args.w_forget_va | args.w_msg_va) & 15ull) == 0ull);

    for (uint32_t k_base = 0u; k_base < rank; k_base += 64u) {
        const uint32_t k_lim = min(64u, rank - k_base);
        if (can_v4 && k_lim == 64u) {
            for (uint32_t pass = 0u; pass < 2u; ++pass) {
                const uint32_t idx = tid + pass * 256u;
                const uint32_t row = idx >> 4;
                const uint32_t kc = (idx & 15u) * 4u;
                float4 vf(0.0f), vm(0.0f);
                if (row < h_cnt) {
                    const uint64_t w_off = uint64_t(h0 + row) * rank + k_base + kc;
                    vf = *reinterpret_cast<device const float4*>(wf_s + w_off);
                    vm = *reinterpret_cast<device const float4*>(wg_s + w_off);
                }
                s_wf[row][kc + 0u] = vf.x; s_wf[row][kc + 1u] = vf.y; s_wf[row][kc + 2u] = vf.z; s_wf[row][kc + 3u] = vf.w;
                s_wm[row][kc + 0u] = vm.x; s_wm[row][kc + 1u] = vm.y; s_wm[row][kc + 2u] = vm.z; s_wm[row][kc + 3u] = vm.w;
                if (row < m_cnt) {
                    *reinterpret_cast<threadgroup float4*>(&s_g[row][kc]) =
                        *reinterpret_cast<device const float4*>(gl_g + uint64_t(m0 + row) * rank + k_base + kc);
                }
            }
        } else {
            for (uint32_t idx = tid; idx < 32u * k_lim; idx += 256u) {
                const uint32_t row = idx / k_lim;
                const uint32_t kc = idx - row * k_lim;
                const uint32_t k = k_base + kc;
                s_wf[row][kc] = (row < h_cnt) ? wf_s[uint64_t(h0 + row) * rank + k] : 0.0f;
                s_wm[row][kc] = (row < h_cnt) ? wg_s[uint64_t(h0 + row) * rank + k] : 0.0f;
                if (row < m_cnt) s_g[row][kc] = gl_g[uint64_t(m0 + row) * rank + k];
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (lane < h_cnt) {
            const uint32_t n_p = (m_cnt > wave) ? ((m_cnt - wave + 7u) >> 3) : 0u;
            for (uint32_t k = 0u; k < k_lim; ++k) {
                const float wf = s_wf[lane][k];
                const float wm = s_wm[lane][k];
                for (uint32_t p = 0u; p < 4u; ++p) {
                    if (p < n_p) {
                        const float g = s_g[wave + p * 8u][k];
                        df[p] += wf * g;
                        dm[p] += wm * g;
                    }
                }
            }
        }
        if (k_base + 64u < rank) threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    if (lane >= h_cnt) return;
    const uint32_t h = h0 + lane;
    device const float* x_s = reinterpret_cast<device const float*>(args.ar_qkv_va) + uint64_t(x_slot) * M * H;
    device const float* m_s = reinterpret_cast<device const float*>(args.messages_va) + uint64_t(s) * M * H;
    device float* out_gv = reinterpret_cast<device float*>(args.out_gv_f32_va) + uint64_t(s) * M * H;
    for (uint32_t p = 0u; p < 4u; ++p) {
        const uint32_t m_local = wave + p * 8u;
        if (m_local < m_cnt) {
            const uint64_t off = uint64_t(m0 + m_local) * H + h;
            out_gv[off] = (1.0f - tanh(df[p])) * x_s[off] + tanh(dm[p]) * m_s[off];
        }
    }
}

// 4b. Vectorized RMSNorm F32 -> F16
kernel void hix2_msg_gate_norm_f16_prefill(
    constant Hix2PrefillMsgNormArgs& args [[buffer(0)]],
    uint3 tg_id [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]]) {
    const uint32_t m = tg_id.x;
    const uint32_t s = tg_id.y;
    if (m >= args.m_tokens || s >= args.num_streams) return;
    threadgroup float lds_w[8];
    const uint32_t H = args.hidden_size;
    const uint32_t M = args.m_tokens;
    const uint32_t x_slot = (args.is_sliding != 0u) ? 0u : s;
    device const float* src = reinterpret_cast<device const float*>(args.gv_f32_va) + (uint64_t(s) * M + m) * H;
    device const float* nw = reinterpret_cast<device const float*>(args.norm_w_va) + uint64_t(x_slot) * H;
    device uint16_t* dst = reinterpret_cast<device uint16_t*>(args.out_f16_va) + (uint64_t(s) * M + m) * H;

    float sq_sum = 0.0f;
    if ((H & 3u) == 0u && (((reinterpret_cast<uint64_t>(src) | reinterpret_cast<uint64_t>(nw)) & 15ull) == 0ull) && ((reinterpret_cast<uint64_t>(dst) & 7ull) == 0ull)) {
        device const float4* src4 = reinterpret_cast<device const float4*>(src);
        device const float4* nw4 = reinterpret_cast<device const float4*>(nw);
        device uint2* dst2 = reinterpret_cast<device uint2*>(dst);
        for (uint32_t h4 = tid; h4 < (H >> 2); h4 += 256u) {
            const float4 v = src4[h4];
            sq_sum += dot(v, v);
        }
        const float inv_g = rsqrt(hix2_metal::kir_metal_block_sum_f32<256>(sq_sum, tid, lds_w) / float(H) + args.rms_eps);
        for (uint32_t h4 = tid; h4 < (H >> 2); h4 += 256u) {
            const float4 v = src4[h4];
            const float4 w = nw4[h4];
            dst2[h4] = uint2(
                hix2_pack_h2_bits(v.x * inv_g * w.x, v.y * inv_g * w.y),
                hix2_pack_h2_bits(v.z * inv_g * w.z, v.w * inv_g * w.w));
        }
    } else {
        for (uint32_t h = tid; h < H; h += 256u) sq_sum += src[h] * src[h];
        const float inv_g = rsqrt(hix2_metal::kir_metal_block_sum_f32<256>(sq_sum, tid, lds_w) / float(H) + args.rms_eps);
        for (uint32_t h = tid; h < H; h += 256u) dst[h] = hix2_f2h_bits(src[h] * inv_g * nw[h]);
    }
}

template <typename SrcT>
static inline float ink2_load_sconv(device const SrcT* p, uint64_t idx);
template <>
inline float ink2_load_sconv<uint16_t>(device const uint16_t* p, uint64_t idx) { return hix2_h_bits2f(p[idx]); }
template <>
inline float ink2_load_sconv<float>(device const float* p, uint64_t idx) { return p[idx]; }

template <typename SrcT>
static inline void ink2_sconv_residual_impl(constant Hix2PrefillSconvResArgs& args, uint3 tg_id, uint tid) {
    const uint32_t c = tg_id.x * 256u + tid;
    const uint32_t m_base = tg_id.y * 32u;
    const uint32_t H = args.hidden_size;
    if (c >= H || m_base >= args.m_tokens) return;
    const uint32_t m_end = min(args.m_tokens, m_base + 32u);
    device const SrcT* o_out = reinterpret_cast<device const SrcT*>(args.o_out_va);
    device const float* ast = reinterpret_cast<device const float*>(args.attn_state_va);
    device const float* cw = reinterpret_cast<device const float*>(args.conv_w_va) + uint64_t(c) * 4u;
    const float w0 = cw[3], w1 = cw[2], w2 = cw[1], w3 = cw[0];
    const float inv_r5 = rsqrt(5.0f);
    device float* pa_ptr = (args.post_attn_va != 0ull) ? reinterpret_cast<device float*>(args.post_attn_va) : nullptr;
    device const float* hid = reinterpret_cast<device const float*>(args.hidden_va);
    device float* res = reinterpret_cast<device float*>(args.residual_va);
    device float* bs = reinterpret_cast<device float*>(args.block_states_va) + uint64_t(args.n_blocks) * args.block_stride_elems;

    const uint32_t pos0 = args.seq_pos_start + m_base;
    float h1 = (pos0 >= 1u) ? ((m_base >= 1u) ? ink2_load_sconv(o_out, uint64_t(m_base - 1u) * H + c) : ast[0u * H + c]) : 0.0f;
    float h2 = (pos0 >= 2u) ? ((m_base >= 2u) ? ink2_load_sconv(o_out, uint64_t(m_base - 2u) * H + c) : ast[uint64_t(1u - m_base) * H + c]) : 0.0f;
    float h3 = (pos0 >= 3u) ? ((m_base >= 3u) ? ink2_load_sconv(o_out, uint64_t(m_base - 3u) * H + c) : ast[uint64_t(2u - m_base) * H + c]) : 0.0f;

    for (uint32_t m = m_base; m < m_end; ++m) {
        const float x0 = ink2_load_sconv(o_out, uint64_t(m) * H + c);
        const float pa = (x0 * w0 + h1 * w1 + h2 * w2 + h3 * w3 + x0) * inv_r5;
        h3 = h2; h2 = h1; h1 = x0;
        const uint64_t idx = uint64_t(m) * H + c;
        if (pa_ptr != nullptr) pa_ptr[idx] = pa;
        const float hv = hid[idx];
        if (args.is_boundary != 0u) {
            bs[idx] = hv;
            res[idx] = pa;
        } else {
            res[idx] = hv + pa;
        }
    }
}

kernel void hix2_sconv_residual_prefill(
    constant Hix2PrefillSconvResArgs& args [[buffer(0)]],
    uint3 tg_id [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]]) { ink2_sconv_residual_impl<uint16_t>(args, tg_id, tid); }

kernel void hix2_sconv_residual_f32_prefill(
    constant Hix2PrefillSconvResArgs& args [[buffer(0)]],
    uint3 tg_id [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]]) { ink2_sconv_residual_impl<float>(args, tg_id, tid); }

template <typename SrcT>
static inline void ink2_sconv_commit_impl(constant Hix2SconvCommitArgs& args, uint3 tg_id, uint tid) {
    const uint32_t c = tg_id.x * 256u + tid;
    const uint32_t M = args.m_tokens;
    const uint32_t H = args.hidden_size;
    if (c >= H || M == 0u) return;
    device const SrcT* src = reinterpret_cast<device const SrcT*>(args.src_va);
    device float* st = reinterpret_cast<device float*>(args.state_f32_va);
    const float n0 = ink2_load_sconv(src, uint64_t(M - 1u) * H + c);
    const float n1 = (M >= 2u) ? ink2_load_sconv(src, uint64_t(M - 2u) * H + c) : st[0u * H + c];
    const float n2 = (M >= 3u) ? ink2_load_sconv(src, uint64_t(M - 3u) * H + c) : ((M == 2u) ? st[0u * H + c] : st[1u * H + c]);
    st[0u * H + c] = n0;
    st[1u * H + c] = n1;
    st[2u * H + c] = n2;
}

kernel void hix2_sconv_state_commit_f16(
    constant Hix2SconvCommitArgs& args [[buffer(0)]],
    uint3 tg_id [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]]) { ink2_sconv_commit_impl<uint16_t>(args, tg_id, tid); }

kernel void hix2_sconv_state_commit_f32(
    constant Hix2SconvCommitArgs& args [[buffer(0)]],
    uint3 tg_id [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]]) { ink2_sconv_commit_impl<float>(args, tg_id, tid); }

// 6. Batched TopK-8 MoE Weighted Sum + post_mlp SConv + residual update
kernel void hix2_moe_accum_prefill(
    constant Hix2PrefillMoeAccumArgs& args [[buffer(0)]],
    uint3 tg_id [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]]) {
    const uint32_t c = tg_id.x * 256u + tid;
    const uint32_t m_base = tg_id.y * 32u;
    const uint32_t H = args.hidden_size;
    if (c >= H || m_base >= args.m_tokens) return;
    const uint32_t m_end = min(args.m_tokens, m_base + 32u);
    device const uint16_t* eo = reinterpret_cast<device const uint16_t*>(args.expert_outs_va);
    device const float* wts = reinterpret_cast<device const float*>(args.router_wts_va);
    device const float* mst = reinterpret_cast<device const float*>(args.mlp_state_va);
    device const float* cw = reinterpret_cast<device const float*>(args.conv_w_va) + uint64_t(c) * 4u;
    const float w0 = cw[3], w1 = cw[2], w2 = cw[1], w3 = cw[0];
    const float inv_r5 = rsqrt(5.0f);
    device const float* res = reinterpret_cast<device const float*>(args.residual_va);
    device float* hid = reinterpret_cast<device float*>(args.hidden_va);

    auto eval_moe = [&](uint32_t tok) -> float {
        const uint64_t p_base = uint64_t(tok) * args.top_k;
        float s = 0.0f;
        for (uint32_t k = 0u; k < args.top_k; ++k) s += wts[p_base + k] * hix2_h_bits2f(eo[(p_base + k) * H + c]);
        return s;
    };
    const uint32_t pos0 = args.seq_pos_start + m_base;
    float h1 = (pos0 >= 1u) ? ((m_base >= 1u) ? eval_moe(m_base - 1u) : mst[0u * H + c]) : 0.0f;
    float h2 = (pos0 >= 2u) ? ((m_base >= 2u) ? eval_moe(m_base - 2u) : mst[uint64_t(1u - m_base) * H + c]) : 0.0f;
    float h3 = (pos0 >= 3u) ? ((m_base >= 3u) ? eval_moe(m_base - 3u) : mst[uint64_t(2u - m_base) * H + c]) : 0.0f;
    for (uint32_t m = m_base; m < m_end; ++m) {
        const float x0 = eval_moe(m);
        const float pm = (x0 * w0 + h1 * w1 + h2 * w2 + h3 * w3 + x0) * inv_r5;
        h3 = h2; h2 = h1; h1 = x0;
        const uint64_t idx = uint64_t(m) * H + c;
        hid[idx] = res[idx] + pm;
    }
}

kernel void hix2_moe_state_commit(
    constant Hix2MoeCommitArgs& args [[buffer(0)]],
    uint3 tg_id [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]]) {
    const uint32_t c = tg_id.x * 256u + tid;
    if (c >= args.hidden_size || args.m_tokens == 0u) return;
    device const uint16_t* eo = reinterpret_cast<device const uint16_t*>(args.expert_outs_va);
    device const float* wts = reinterpret_cast<device const float*>(args.router_wts_va);
    device float* mst = reinterpret_cast<device float*>(args.mlp_state_va);
    const uint32_t H = args.hidden_size;
    const uint32_t M = args.m_tokens;
    auto eval_moe = [&](uint32_t tok) -> float {
        const uint64_t p_base = uint64_t(tok) * args.top_k;
        float s = 0.0f;
        for (uint32_t k = 0u; k < args.top_k; ++k) s += wts[p_base + k] * hix2_h_bits2f(eo[(p_base + k) * H + c]);
        return s;
    };
    const float n0 = eval_moe(M - 1u);
    const float n1 = (M >= 2u) ? eval_moe(M - 2u) : mst[0u * H + c];
    const float n2 = (M >= 3u) ? eval_moe(M - 3u) : ((M == 2u) ? mst[0u * H + c] : mst[1u * H + c]);
    mst[0u * H + c] = n0;
    mst[1u * H + c] = n1;
    mst[2u * H + c] = n2;
}

// 7. Capture BF16 auxiliary tap from FP32 hidden buffer
kernel void hix2_capture_tap_bf16(
    constant Hix2CaptureTapArgs& args [[buffer(0)]],
    uint3 tg_id [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]]) {
    const uint32_t h = tg_id.x * 256u + tid;
    if (h < args.hidden_size) {
        reinterpret_cast<device uint16_t*>(args.dst_bf16_va)[h] =
            ink2_f2bf16_rtne_bits(reinterpret_cast<device const float*>(args.src_f32_va)[h]);
    }
}

// 8. Batched RMSNorm (F32 -> FP16) + optional BF16 tap
kernel void hix2_final_norm_tap_prefill(
    constant Hix2PrefillFinalNormArgs& args [[buffer(0)]],
    uint3 tg_id [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]]) {
    threadgroup float lds_w[8];
    const uint32_t m = tg_id.x;
    const uint32_t H = args.hidden_size;
    device const float* src = reinterpret_cast<device const float*>(args.in_f32_va) + uint64_t(m) * H;
    device const float* nw = reinterpret_cast<device const float*>(args.norm_w_va);
    device uint16_t* dst16 = reinterpret_cast<device uint16_t*>(args.out_f16_va) + uint64_t(m) * H;
    device uint16_t* tap = reinterpret_cast<device uint16_t*>(args.tap_bf16_va);

    float sq = 0.0f;
    for (uint32_t h = tid; h < H; h += 256u) sq += src[h] * src[h];
    const float inv = rsqrt(hix2_metal::kir_metal_block_sum_f32<256>(sq, tid, lds_w) / float(H) + args.rms_eps);
    for (uint32_t h = tid; h < H; h += 256u) {
        const float y = src[h] * inv * nw[h];
        if (m == 0u && args.write_tap != 0u && tap != nullptr) tap[h] = ink2_f2bf16_rtne_bits(y);
        dst16[h] = hix2_f2h_bits(y);
    }
}
