#include "hix2_abi.h"
#include "hix2_common.h"
#include "hix2_qwen4.h"
#include "hix2_qsa_prefill.h"
#include "hix2_kir_attn_reduce.h"
#include "hix2_kir_mma.h"

#define block_sum_128 hix2_block_sum_128_f32
#define apply_partial_neox_rope_128 hix2_apply_partial_neox_rope_128
#define apply_partial_neox_mrope_128 hix2_apply_partial_neox_mrope_128
#define nonneg_f32_to_u32 hix2_nonneg_f32_to_u32

extern "C" __global__ __launch_bounds__(128)
void hix2_qwen4_qsa_prep_f16(Hix2Qwen4QsaPrepArgs args) {
    const uint32_t t = static_cast<uint32_t>(blockIdx.x);
    const uint32_t by = static_cast<uint32_t>(blockIdx.y);
    if (t >= args.m_tokens || by >= (args.num_q_heads + args.num_kv_heads) || args.head_dim != 256u ||
        args.rotary_dim > 128u || (args.rotary_dim & 1u) != 0u) return;

    const uint32_t tid = static_cast<uint32_t>(threadIdx.x);
    const int wave = static_cast<int>(tid >> 5);
    const int lane = static_cast<int>(tid & 31u);
    const uint32_t pos = args.pos_start + t;
    const uint32_t half = args.rotary_dim >> 1;
    const uint32_t idx0 = (tid < half) ? tid : (half + tid);
    const uint32_t idx1 = (tid < half) ? (tid + half) : (128u + tid);

    __shared__ float s_red[4];
    __shared__ __attribute__((aligned(16))) uint16_t s_kv_stage[256];

    if (by < args.num_q_heads) {
        const uint32_t h = by;
        const uint64_t qg_off = (static_cast<uint64_t>(t) * args.num_q_heads * 2u + h * 2u) * 256u;
        const uint64_t q_out_off = (static_cast<uint64_t>(t) * args.num_q_heads + h) * 256u;
        G_CPTR(uint16_t) q_ptr = reinterpret_cast<G_CPTR(uint16_t)>(args.q_gate_va) + qg_off;
        G_CPTR(uint16_t) g_ptr = q_ptr + 256u;
        G_CPTR(uint16_t) nw = reinterpret_cast<G_CPTR(uint16_t)>(args.q_norm_w_va);
        G_PTR(uint16_t) q_out = reinterpret_cast<G_PTR(uint16_t)>(args.q_out_va) + q_out_off;
        G_PTR(uint16_t) g_out = reinterpret_cast<G_PTR(uint16_t)>(args.gate_out_va) + q_out_off;

        if (tid < 32u) {
            reinterpret_cast<G_PTR(uint4)>(g_out)[tid] = reinterpret_cast<G_CPTR(uint4)>(g_ptr)[tid];
        }

        const float x0 = hix2_h_bits2f(q_ptr[idx0]);
        const float x1 = hix2_h_bits2f(q_ptr[idx1]);
        const float inv_rms = rsqrtf(block_sum_128(x0 * x0 + x1 * x1, wave, lane, s_red) / 256.0f + args.eps);
        float r0 = hix2_round_f16_f((x0 * inv_rms) * (1.0f + hix2_h_bits2f(nw[idx0])));
        float r1 = hix2_round_f16_f((x1 * inv_rms) * (1.0f + hix2_h_bits2f(nw[idx1])));
        apply_partial_neox_mrope_128(tid, pos, args.mrope_pos_va, args.mrope_len, args.rope_delta, args.rotary_dim, args.rope_theta, r0, r1);
        q_out[idx0] = hix2_f2h_bits(r0);
        q_out[idx1] = hix2_f2h_bits(r1);
    } else {
        const uint32_t kh = by - args.num_q_heads;
        const uint64_t kv_in_off = (static_cast<uint64_t>(t) * args.num_kv_heads + kh) * 256u;
        G_CPTR(uint16_t) k_ptr = reinterpret_cast<G_CPTR(uint16_t)>(args.k_va) + kv_in_off;
        G_CPTR(uint16_t) v_ptr = reinterpret_cast<G_CPTR(uint16_t)>(args.v_va) + kv_in_off;
        G_CPTR(uint16_t) nw = reinterpret_cast<G_CPTR(uint16_t)>(args.k_norm_w_va);
        G_CPTR(uint32_t) blk_tbl = reinterpret_cast<G_CPTR(uint32_t)>(args.block_table_va);

        const float x0 = hix2_h_bits2f(k_ptr[idx0]);
        const float x1 = hix2_h_bits2f(k_ptr[idx1]);
        const float inv_rms = rsqrtf(block_sum_128(x0 * x0 + x1 * x1, wave, lane, s_red) / 256.0f + args.eps);
        float r0 = hix2_round_f16_f((x0 * inv_rms) * (1.0f + hix2_h_bits2f(nw[idx0])));
        float r1 = hix2_round_f16_f((x1 * inv_rms) * (1.0f + hix2_h_bits2f(nw[idx1])));
        apply_partial_neox_mrope_128(tid, pos, args.mrope_pos_va, args.mrope_len, args.rope_delta, args.rotary_dim, args.rope_theta, r0, r1);

        const uint32_t blk = blk_tbl[pos / args.block_size];
        const uint32_t slot = pos % args.block_size;
        const uint64_t pool_recs = static_cast<uint64_t>(args.num_kv_heads) * args.block_size;
        const bool has_host = (args.kv_host_pool_va != 0ull) && (blk < args.kv_stream_blocks);
        int32_t v_blk = -1;
        if (args.kv_pool_va != 0ull) {
            if (args.kv_res_va != 0ull) {
                if (blk < args.kv_stream_blocks) {
                    const int32_t m = reinterpret_cast<G_CPTR(int32_t)>(args.kv_res_va)[blk];
                    if (m >= 0 && static_cast<uint32_t>(m) < args.kv_stream_slots) v_blk = m;
                }
            } else {
                v_blk = static_cast<int32_t>(blk);
            }
        }
        if (args.kv_mode == HIX2_KV_MODE_FP16) {
            const uint64_t pool_stride = pool_recs * 256u;
            const uint64_t intra_off = (static_cast<uint64_t>(kh) * args.block_size + slot) * 256u;
            s_kv_stage[idx0] = hix2_f2h_bits(r0);
            s_kv_stage[idx1] = hix2_f2h_bits(r1);
            __syncthreads();
            if (tid < 32u) {
                const uint4 k4_v = reinterpret_cast<const uint4*>(s_kv_stage)[tid];
                const uint4 v4_v = reinterpret_cast<G_CPTR(uint4)>(v_ptr)[tid];
                if (v_blk >= 0) {
                    const uint64_t dst_off = static_cast<uint64_t>(v_blk) * 2u * pool_stride + intra_off;
                    G_PTR(uint16_t) k_dst = reinterpret_cast<G_PTR(uint16_t)>(args.kv_pool_va) + dst_off;
                    G_PTR(uint16_t) v_dst = k_dst + pool_stride;
                    reinterpret_cast<G_PTR(uint4)>(k_dst)[tid] = k4_v;
                    reinterpret_cast<G_PTR(uint4)>(v_dst)[tid] = v4_v;
                }
                if (has_host) {
                    const uint64_t dst_off = static_cast<uint64_t>(blk) * 2u * pool_stride + intra_off;
                    G_PTR(uint16_t) k_dst_h = reinterpret_cast<G_PTR(uint16_t)>(args.kv_host_pool_va) + dst_off;
                    G_PTR(uint16_t) v_dst_h = k_dst_h + pool_stride;
                    reinterpret_cast<G_PTR(uint4)>(k_dst_h)[tid] = k4_v;
                    reinterpret_cast<G_PTR(uint4)>(v_dst_h)[tid] = v4_v;
                }
            }
        } else {
            constexpr uint64_t rec_bytes = 288ull;
            const uint64_t intra_rec = static_cast<uint64_t>(kh) * args.block_size + slot;
            G_PTR(uint8_t) k_rec = nullptr;
            G_PTR(uint8_t) v_rec = nullptr;
            if (v_blk >= 0) {
                const uint64_t k_rec_idx = static_cast<uint64_t>(v_blk) * 2u * pool_recs + intra_rec;
                k_rec = reinterpret_cast<G_PTR(uint8_t)>(args.kv_pool_va) + k_rec_idx * rec_bytes;
                v_rec = k_rec + pool_recs * rec_bytes;
            }
            G_PTR(uint8_t) k_rec_h = nullptr;
            G_PTR(uint8_t) v_rec_h = nullptr;
            if (has_host) {
                const uint64_t k_rec_idx_h = static_cast<uint64_t>(blk) * 2u * pool_recs + intra_rec;
                k_rec_h = reinterpret_cast<G_PTR(uint8_t)>(args.kv_host_pool_va) + k_rec_idx_h * rec_bytes;
                v_rec_h = k_rec_h + pool_recs * rec_bytes;
            }
            hix2_kv_quant_group32_dual_write(r0, idx0 >> 5, idx0 & 31u, 256u, k_rec, k_rec_h);
            hix2_kv_quant_group32_dual_write(r1, idx1 >> 5, idx1 & 31u, 256u, k_rec, k_rec_h);
            const float v0 = hix2_h_bits2f(v_ptr[tid]);
            const float v1 = hix2_h_bits2f(v_ptr[tid + 128u]);
            hix2_kv_quant_group32_dual_write(v0, static_cast<uint32_t>(wave), static_cast<uint32_t>(lane), 256u, v_rec, v_rec_h);
            hix2_kv_quant_group32_dual_write(v1, static_cast<uint32_t>(wave) + 4u, static_cast<uint32_t>(lane), 256u, v_rec, v_rec_h);
        }
    }
}

extern "C" __global__ __launch_bounds__(128)
void hix2_qwen4_qsa_idx_prep_f16(Hix2Qwen4QsaIdxPrepArgs args) {
    const uint32_t t = static_cast<uint32_t>(blockIdx.x);
    const uint32_t by = static_cast<uint32_t>(blockIdx.y);
    if (t >= args.m_tokens || by > args.idx_n_heads || args.idx_head_dim != 128u ||
        args.rotary_dim > 128u || (args.rotary_dim & 1u) != 0u) return;

    const uint32_t tid = static_cast<uint32_t>(threadIdx.x);
    const int wave = static_cast<int>(tid >> 5);
    const int lane = static_cast<int>(tid & 31u);
    const uint32_t pos = args.pos_start + t;
    const uint32_t R = args.compress_ratio;
    const uint64_t in_row_stride = static_cast<uint64_t>(args.idx_n_heads + 1u) * 128u;
    const uint32_t half = args.rotary_dim >> 1;
    const bool a0 = (tid < half) || (tid >= args.rotary_dim);
    const bool a1 = (tid < half);
    const uint32_t idx0 = tid;
    const uint32_t idx1 = tid + half;

    __shared__ float s_red[4];

    if (by < args.idx_n_heads) {
        G_CPTR(uint16_t) q_ptr = reinterpret_cast<G_CPTR(uint16_t)>(args.qk_idx_va) +
                                 static_cast<uint64_t>(t) * in_row_stride + static_cast<uint64_t>(by) * 128u;
        G_CPTR(uint16_t) nw = reinterpret_cast<G_CPTR(uint16_t)>(args.q_ln_w_va);
        G_PTR(uint16_t) q_out = reinterpret_cast<G_PTR(uint16_t)>(args.q_out_va) +
                                (static_cast<uint64_t>(t) * args.idx_n_heads + by) * 128u;

        const float x0 = a0 ? hix2_h_bits2f(q_ptr[idx0]) : 0.0f;
        const float x1 = a1 ? hix2_h_bits2f(q_ptr[idx1]) : 0.0f;
        const float inv_rms = rsqrtf(block_sum_128(x0 * x0 + x1 * x1, wave, lane, s_red) / 128.0f + args.eps);
        float r0 = a0 ? hix2_round_f16_f((x0 * inv_rms) * (1.0f + hix2_h_bits2f(nw[idx0]))) : 0.0f;
        float r1 = a1 ? hix2_round_f16_f((x1 * inv_rms) * (1.0f + hix2_h_bits2f(nw[idx1]))) : 0.0f;
        apply_partial_neox_mrope_128(tid, pos, args.mrope_pos_va, args.mrope_len, args.rope_delta, args.rotary_dim, args.rope_theta, r0, r1);
        if (a0) q_out[idx0] = hix2_f2h_bits(r0);
        if (a1) q_out[idx1] = hix2_f2h_bits(r1);
    } else {
        if ((pos % R) != (R - 1u)) return;
        const uint32_t blk = pos / R;
        const uint32_t blk_start_pos = blk * R;
        G_CPTR(uint16_t) qk_base = reinterpret_cast<G_CPTR(uint16_t)>(args.qk_idx_va) + static_cast<uint64_t>(args.idx_n_heads) * 128u;
        G_CPTR(uint16_t) ring_base = reinterpret_cast<G_CPTR(uint16_t)>(args.k_raw_ring_va);
        G_CPTR(uint16_t) kw = reinterpret_cast<G_CPTR(uint16_t)>(args.k_ln_w_va);
        G_PTR(uint16_t) k_comp = reinterpret_cast<G_PTR(uint16_t)>(args.k_comp_va) + static_cast<uint64_t>(blk) * 128u;

        float mean0 = 0.0f;
        float mean1 = 0.0f;
        for (uint32_t u = 0u; u < R; ++u) {
            const uint32_t pu = blk_start_pos + u;
            if (pu >= args.pos_start) {
                G_CPTR(uint16_t) row = qk_base + static_cast<uint64_t>(pu - args.pos_start) * in_row_stride;
                if (a0) mean0 += hix2_h_bits2f(row[idx0]);
                if (a1) mean1 += hix2_h_bits2f(row[idx1]);
            } else {
                G_CPTR(uint16_t) row = ring_base + static_cast<uint64_t>(u) * 128u;
                if (a0) mean0 += hix2_h_bits2f(row[idx0]);
                if (a1) mean1 += hix2_h_bits2f(row[idx1]);
            }
        }
        const float k0 = a0 ? hix2_round_f16_f(mean0 / static_cast<float>(R)) : 0.0f;
        const float k1 = a1 ? hix2_round_f16_f(mean1 / static_cast<float>(R)) : 0.0f;
        const float inv_rms = rsqrtf(block_sum_128(k0 * k0 + k1 * k1, wave, lane, s_red) / 128.0f + args.eps);
        float r0 = a0 ? hix2_round_f16_f((k0 * inv_rms) * (1.0f + hix2_h_bits2f(kw[idx0]))) : 0.0f;
        float r1 = a1 ? hix2_round_f16_f((k1 * inv_rms) * (1.0f + hix2_h_bits2f(kw[idx1]))) : 0.0f;
        // CRITICAL: RoPE uses the FIRST token position (4 * blk) of the compressed block.
        apply_partial_neox_mrope_128(tid, blk_start_pos, args.mrope_pos_va, args.mrope_len, args.rope_delta, args.rotary_dim, args.rope_theta, r0, r1);
        if (a0) k_comp[idx0] = hix2_f2h_bits(r0);
        if (a1) k_comp[idx1] = hix2_f2h_bits(r1);
    }
}

extern "C" __global__ __launch_bounds__(128)
void hix2_qwen4_qsa_idx_ring_commit_f16(Hix2Qwen4QsaIdxPrepArgs args) {
    if (blockIdx.x != 0 || args.idx_head_dim != 128u) return;
    const uint32_t tid = static_cast<uint32_t>(threadIdx.x);
    const uint32_t R = args.compress_ratio;
    const uint32_t pos_end = args.pos_start + args.m_tokens;
    const uint32_t tail_start = (pos_end / R) * R;
    const uint64_t in_row_stride = static_cast<uint64_t>(args.idx_n_heads + 1u) * 128u;
    G_CPTR(uint16_t) qk_base = reinterpret_cast<G_CPTR(uint16_t)>(args.qk_idx_va) + static_cast<uint64_t>(args.idx_n_heads) * 128u;
    G_PTR(uint16_t) ring_base = reinterpret_cast<G_PTR(uint16_t)>(args.k_raw_ring_va);

    for (uint32_t pu = tail_start; pu < pos_end; ++pu) {
        if (pu >= args.pos_start) {
            ring_base[static_cast<uint64_t>(pu % R) * 128u + tid] =
                qk_base[static_cast<uint64_t>(pu - args.pos_start) * in_row_stride + tid];
        }
    }
}

extern "C" __global__ __launch_bounds__(128)
void hix2_qwen4_qsa_idx_ring_commit_banked_f16(Hix2Qwen4QsaIdxRingCommitBankedArgs args) {
    if (blockIdx.x != 0 || args.idx_head_dim != 128u || args.num_banks == 0u) return;
    __shared__ uint16_t s_old[16][128];
    const uint32_t tid = static_cast<uint32_t>(threadIdx.x);
    const uint32_t R = args.compress_ratio;
    if (R == 0u || R > 16u) return;

    const uint64_t in_row_stride = static_cast<uint64_t>(args.idx_n_heads + 1u) * 128u;
    G_CPTR(uint16_t) qk_base = reinterpret_cast<G_CPTR(uint16_t)>(args.qk_idx_va) + static_cast<uint64_t>(args.idx_n_heads) * 128u;
    G_CPTR(uint16_t) ring_init = reinterpret_cast<G_CPTR(uint16_t)>(args.ring_vas[args.base_bank]);

    for (uint32_t u = 0u; u < R; ++u) {
        s_old[u][tid] = ring_init[static_cast<uint64_t>(u) * 128u + tid];
    }

    for (uint32_t t = 0u; t < args.m_tokens; ++t) {
        const uint32_t pos_end_t = args.pos_start + t + 1u;
        const uint32_t tail_start_t = (pos_end_t / R) * R;
        const uint32_t dst_bank = (args.base_bank + t) % args.num_banks;
        G_PTR(uint16_t) ring_dst = reinterpret_cast<G_PTR(uint16_t)>(args.ring_vas[dst_bank]);
        for (uint32_t pu = tail_start_t; pu < pos_end_t; ++pu) {
            const uint16_t val = (pu >= args.pos_start)
                ? qk_base[static_cast<uint64_t>(pu - args.pos_start) * in_row_stride + tid]
                : s_old[pu % R][tid];
            ring_dst[static_cast<uint64_t>(pu % R) * 128u + tid] = val;
        }
    }
}

extern "C" __global__ __launch_bounds__(256)
void hix2_qwen4_qsa_idx_topk(Hix2Qwen4QsaIdxTopkArgs args) {
    const uint32_t t = static_cast<uint32_t>(blockIdx.x);
    if (t >= args.m_tokens || args.idx_head_dim != 128u) return;

    const uint32_t tid = static_cast<uint32_t>(threadIdx.x);
    const bool bidir = (args.max_sel_blocks & HIX2_QSA_IDX_TOPK_BIDIR_BIT) != 0u;
    const uint32_t max_sel = args.max_sel_blocks & ~HIX2_QSA_IDX_TOPK_BIDIR_BIT;
    const uint32_t p = (bidir && args.seq_len_total > 0u) ? (args.seq_len_total - 1u) : (args.pos_start + t);
    const uint32_t n_vis_q = (p + 1u) / args.compress_ratio;
    const uint32_t n_vis_tot = args.seq_len_total / args.compress_ratio;
    const uint32_t n_vis = (n_vis_q < n_vis_tot) ? n_vis_q : n_vis_tot;

    G_PTR(uint32_t) sel_blocks = reinterpret_cast<G_PTR(uint32_t)>(args.sel_blocks_va) + static_cast<uint64_t>(t) * max_sel;
    G_PTR(uint32_t) sel_counts = reinterpret_cast<G_PTR(uint32_t)>(args.sel_counts_va);

    if (n_vis <= max_sel) {
        for (uint32_t b = tid; b < n_vis; b += 256u) {
            sel_blocks[b] = b;
        }
        if (tid == 0u) sel_counts[t] = n_vis;
        return;
    }

    __shared__ uint32_t s_hist[256];
    __shared__ uint32_t s_prefix_ok;
    __shared__ uint32_t s_thresh;
    __shared__ uint32_t s_gt_count;

    const uint32_t scratch_stride = args.seq_len_total / args.compress_ratio + 1u;
    G_CPTR(uint16_t) q_idx = reinterpret_cast<G_CPTR(uint16_t)>(args.q_idx_va) +
                             static_cast<uint64_t>(t) * args.idx_n_heads * 128u;
    G_CPTR(uint16_t) k_comp = reinterpret_cast<G_CPTR(uint16_t)>(args.k_comp_va);
    G_PTR(uint32_t) scores_u32 = reinterpret_cast<G_PTR(uint32_t)>(args.scores_scratch_va) +
                                 static_cast<uint64_t>(t) * scratch_stride;

    if (args.idx_n_heads <= 4u) {
        constexpr uint32_t kWaves = 8u;
        constexpr uint32_t kBPW = 4u;
        const uint32_t wave = tid >> 5;
        const uint32_t lane = tid & 31u;

        uint2 q_reg[4];
        #pragma unroll
        for (uint32_t h = 0u; h < 4u; ++h) {
            if (h < args.idx_n_heads) {
                q_reg[h] = reinterpret_cast<G_CPTR(uint2)>(
                    q_idx + static_cast<uint64_t>(h) * 128u)[lane];
            } else {
                q_reg[h] = make_uint2(0u, 0u);
            }
        }

        for (uint32_t b_base = 0u; b_base < n_vis; b_base += kWaves * kBPW) {
            uint2 kv[kBPW];
            #pragma unroll
            for (uint32_t i = 0u; i < kBPW; ++i) {
                const uint32_t b = b_base + wave + i * kWaves;
                if (b < n_vis) {
                    kv[i] = reinterpret_cast<G_CPTR(uint2)>(
                        k_comp + static_cast<uint64_t>(b) * 128u)[lane];
                } else {
                    kv[i] = make_uint2(0u, 0u);
                }
            }
            #pragma unroll
            for (uint32_t i = 0u; i < kBPW; ++i) {
                const uint32_t b = b_base + wave + i * kWaves;
                if (b >= n_vis) break;
                const uint2 kvec = kv[i];
                float dv[4];
                #pragma unroll
                for (uint32_t h = 0u; h < 4u; ++h) {
                    if (h < args.idx_n_heads) {
                        const float d = hix2_dot2_u32(q_reg[h].x, kvec.x, 0.0f);
                        dv[h] = hix2_dot2_u32(q_reg[h].y, kvec.y, d);
                    } else {
                        dv[h] = 0.0f;
                    }
                }
                #pragma unroll
                for (uint32_t h = 0u; h < 4u; ++h) dv[h] += hix2_shfl_xor_f32<16>(dv[h]);
                #pragma unroll
                for (uint32_t h = 0u; h < 4u; ++h) dv[h] += hix2_shfl_xor_f32<8>(dv[h]);
                #pragma unroll
                for (uint32_t h = 0u; h < 4u; ++h) dv[h] += hix2_shfl_xor_f32<4>(dv[h]);
                #pragma unroll
                for (uint32_t h = 0u; h < 4u; ++h) dv[h] += hix2_shfl_xor_f32<2>(dv[h]);
                #pragma unroll
                for (uint32_t h = 0u; h < 4u; ++h) dv[h] += hix2_shfl_xor_f32<1>(dv[h]);
                if (lane == 0u) {
                    float sum_relu = 0.0f;
                    #pragma unroll
                    for (uint32_t h = 0u; h < 4u; ++h) {
                        if (h < args.idx_n_heads && dv[h] > 0.0f) sum_relu += dv[h];
                    }
                    scores_u32[b] = nonneg_f32_to_u32(sum_relu * args.idx_scale);
                }
            }
        }
        __syncthreads();
    } else {
        hix2_qwen4_idx_score_blocks_256(
            q_idx, k_comp, scores_u32, n_vis, args.idx_n_heads, args.idx_scale, tid, nullptr);
    }

    hix2_radix_topk_compact_u32_256(
        scores_u32, n_vis, max_sel, tid, sel_blocks, sel_counts + t,
        s_hist, &s_prefix_ok, &s_thresh, &s_gt_count);
}

extern "C" __global__ __launch_bounds__(256)
void hix2_qwen4_qsa_attn_f16(Hix2Qwen4QsaAttnArgs args) {
    const uint32_t t = static_cast<uint32_t>(blockIdx.x);
    const uint32_t kh = static_cast<uint32_t>(blockIdx.y);
    if (kh >= args.num_kv_heads || args.head_dim != 256u || args.num_kv_heads == 0u) return;
    if (t >= args.m_tokens) {
        const uint32_t gqa = args.num_q_heads / args.num_kv_heads;
        const uint32_t tid = static_cast<uint32_t>(threadIdx.x);
        G_PTR(uint16_t) out_t = reinterpret_cast<G_PTR(uint16_t)>(args.out_va) +
            (static_cast<uint64_t>(t) * args.num_q_heads + static_cast<uint64_t>(kh) * gqa) * 256u;
        for (uint32_t qh = 0u; qh < gqa; ++qh) {
            out_t[static_cast<uint64_t>(qh) * 256u + tid] = 0u;
        }
        return;
    }

    hix2_qwen4_qsa_attn_core<false>(
        t, kh, 0u, 1u,
        args.pos_start, args.seq_len_total, args.num_q_heads, args.num_kv_heads,
        args.block_size, args.compress_ratio, args.max_sel_blocks, args.use_sparse,
        args.attn_scale, args.kv_mode,
        args.q_va, args.gate_va, args.kv_pool_va, args.block_table_va,
        args.sel_blocks_va, args.sel_counts_va, args.out_va, 0ull, 0ull, args.kv_res_va);
}

extern "C" __global__ __launch_bounds__(256)
void hix2_qwen4_qsa_attn_split_f16(Hix2Qwen4QsaAttnSplitArgs args) {
    const uint32_t t = static_cast<uint32_t>(blockIdx.x);
    const uint32_t kh = static_cast<uint32_t>(blockIdx.y);
    const uint32_t sp = static_cast<uint32_t>(blockIdx.z);
    if (t >= args.m_tokens || kh >= args.num_kv_heads || sp >= args.num_splits || args.head_dim != 256u || args.num_kv_heads == 0u) return;

    hix2_qwen4_qsa_attn_core<true>(
        t, kh, sp, args.num_splits,
        args.pos_start, args.seq_len_total, args.num_q_heads, args.num_kv_heads,
        args.block_size, args.compress_ratio, args.max_sel_blocks, args.use_sparse,
        args.attn_scale, args.kv_mode,
        args.q_va, 0ull, args.kv_pool_va, args.block_table_va,
        args.sel_blocks_va, args.sel_counts_va, 0ull, args.partial_ml_va, args.partial_acc_va, args.kv_res_va);
}

extern "C" __global__ __launch_bounds__(128)
void hix2_qwen4_qsa_attn_reduce_f16(Hix2Qwen4QsaAttnReduceArgs args) {
    const uint32_t t = static_cast<uint32_t>(blockIdx.x);
    const uint32_t h = static_cast<uint32_t>(blockIdx.y);
    if (h >= args.num_q_heads || args.head_dim != 256u) return;
    if (t >= args.m_tokens) {
        const uint64_t q_off = (static_cast<uint64_t>(t) * args.num_q_heads + h) * 256u;
        reinterpret_cast<G_PTR(uint32_t)>(args.out_va + q_off * 2ull)[static_cast<uint32_t>(threadIdx.x)] = 0u;
        return;
    }

    const uint32_t tid = static_cast<uint32_t>(threadIdx.x);
    const uint32_t S = args.num_splits;
    const uint64_t base_hs = (static_cast<uint64_t>(t) * args.num_q_heads + h) * S;
    G_CPTR(float) ml_base = reinterpret_cast<G_CPTR(float)>(args.partial_ml_va) + base_hs * 2u;
    G_CPTR(float) acc_base = reinterpret_cast<G_CPTR(float)>(args.partial_acc_va) + base_hs * 256u;
    const uint64_t q_off = (static_cast<uint64_t>(t) * args.num_q_heads + h) * 256u;

    if (S >= 8u && S <= 64u && ((args.partial_acc_va | args.gate_va | args.out_va) & 15ull) == 0ull) {
        hix2_kir::kir_attn_split_reduce_d256_s64(
            S, tid, ml_base, acc_base, args.gate_va + q_off * 2ull, args.out_va + q_off * 2ull);
        return;
    }

    float g_m = -1.0e30f;
    for (uint32_t sp = 0u; sp < S; ++sp) {
        const float m_s = ml_base[sp * 2u];
        const float l_s = ml_base[sp * 2u + 1u];
        if (l_s > 0.0f && m_s > g_m) g_m = m_s;
    }

    float tot_l = 0.0f;
    float a0 = 0.0f;
    float a1 = 0.0f;
    const uint32_t d_pair = tid * 2u;
    for (uint32_t sp = 0u; sp < S; ++sp) {
        const float m_s = ml_base[sp * 2u];
        const float l_s = ml_base[sp * 2u + 1u];
        if (l_s > 0.0f) {
            const float w = hw_exp2_f32((m_s - g_m) * HIX2_LOG2E);
            tot_l += w * l_s;
            G_CPTR(float) pa = acc_base + static_cast<uint64_t>(sp) * 256u;
            a0 += w * pa[d_pair];
            a1 += w * pa[d_pair + 1u];
        }
    }

    const float inv_l = (tot_l > 0.0f) ? __builtin_amdgcn_rcpf(tot_l) : 0.0f;
    const uint32_t g_u32 = reinterpret_cast<G_CPTR(uint32_t)>(args.gate_va + q_off * 2ull)[tid];
    const float g0 = hix2_h_bits2f(static_cast<uint16_t>(g_u32 & 0xFFFFu));
    const float g1 = hix2_h_bits2f(static_cast<uint16_t>(g_u32 >> 16));
    const float sig0 = __builtin_amdgcn_rcpf(1.0f + expf(-g0));
    const float sig1 = __builtin_amdgcn_rcpf(1.0f + expf(-g1));
    const uint32_t o0 = static_cast<uint32_t>(hix2_f2h_bits((a0 * inv_l) * sig0));
    const uint32_t o1 = static_cast<uint32_t>(hix2_f2h_bits((a1 * inv_l) * sig1));
    reinterpret_cast<G_PTR(uint32_t)>(args.out_va + q_off * 2ull)[tid] = o0 | (o1 << 16);
}

#if defined(HIX2_RDNA3)
#define HIX2_QSA_PREFILL_THREADS 128
#else
#define HIX2_QSA_PREFILL_THREADS 256
#endif

extern "C" __global__ __launch_bounds__(128)
void hix2_qwen4_qsa_idx_prep_prefill_f16(Hix2Qwen4QsaIdxPrepArgs args) {
    const uint32_t t = static_cast<uint32_t>(blockIdx.x);
    if (t >= args.m_tokens || args.idx_n_heads != 4u || args.idx_head_dim != 128u ||
        args.rotary_dim > 128u || (args.rotary_dim & 1u) != 0u) return;

    const uint32_t tid = static_cast<uint32_t>(threadIdx.x);
    const int wave = static_cast<int>(tid >> 5);
    const int lane = static_cast<int>(tid & 31u);
    const uint32_t pos = args.pos_start + t;
    const uint32_t R = args.compress_ratio;
    const uint64_t in_row_stride = static_cast<uint64_t>(args.idx_n_heads + 1u) * 128u;
    const uint32_t half = args.rotary_dim >> 1;

    // 4 waves each process 1 indexer Q head (wave 0..3) with wave-local DPP reduction (no LDS barriers).
    {
        const uint32_t h = static_cast<uint32_t>(wave);
        G_CPTR(uint16_t) q_ptr = reinterpret_cast<G_CPTR(uint16_t)>(args.qk_idx_va) +
                                 static_cast<uint64_t>(t) * in_row_stride + static_cast<uint64_t>(h) * 128u;
        G_CPTR(uint16_t) nw = reinterpret_cast<G_CPTR(uint16_t)>(args.q_ln_w_va);
        G_PTR(uint16_t) q_out = reinterpret_cast<G_PTR(uint16_t)>(args.q_out_va) +
                                (static_cast<uint64_t>(t) * args.idx_n_heads + h) * 128u;

        float x0[4], x1[4];
        bool a0[4], a1[4];
        uint32_t idx0[4], idx1[4], vt[4];
        float sq = 0.0f;
        #pragma unroll
        for (uint32_t k = 0u; k < 4u; ++k) {
            const uint32_t tv = static_cast<uint32_t>(lane) + k * 32u;
            vt[k] = tv;
            a0[k] = (tv < half) || (tv >= args.rotary_dim);
            a1[k] = (tv < half);
            idx0[k] = tv;
            idx1[k] = tv + half;
            x0[k] = a0[k] ? hix2_h_bits2f(q_ptr[idx0[k]]) : 0.0f;
            x1[k] = a1[k] ? hix2_h_bits2f(q_ptr[idx1[k]]) : 0.0f;
            sq += x0[k] * x0[k] + x1[k] * x1[k];
        }
        const float inv_rms = rsqrtf(hix2_wave_sum_f32(sq) / 128.0f + args.eps);
        #pragma unroll
        for (uint32_t k = 0u; k < 4u; ++k) {
            float r0 = a0[k] ? hix2_round_f16_f((x0[k] * inv_rms) * (1.0f + hix2_h_bits2f(nw[idx0[k]]))) : 0.0f;
            float r1 = a1[k] ? hix2_round_f16_f((x1[k] * inv_rms) * (1.0f + hix2_h_bits2f(nw[idx1[k]]))) : 0.0f;
            apply_partial_neox_mrope_128(vt[k], pos, args.mrope_pos_va, args.mrope_len, args.rope_delta,
                                         args.rotary_dim, args.rope_theta, r0, r1);
            if (a0[k]) q_out[idx0[k]] = hix2_f2h_bits(r0);
            if (a1[k]) q_out[idx1[k]] = hix2_f2h_bits(r1);
        }
    }

    if ((pos % R) != (R - 1u)) return;

    __shared__ float s_red[4];
    const uint32_t blk = pos / R;
    const uint32_t blk_start_pos = blk * R;
    const bool ka0 = (tid < half) || (tid >= args.rotary_dim);
    const bool ka1 = (tid < half);
    const uint32_t kidx0 = tid;
    const uint32_t kidx1 = tid + half;
    G_CPTR(uint16_t) qk_base = reinterpret_cast<G_CPTR(uint16_t)>(args.qk_idx_va) + static_cast<uint64_t>(args.idx_n_heads) * 128u;
    G_CPTR(uint16_t) ring_base = reinterpret_cast<G_CPTR(uint16_t)>(args.k_raw_ring_va);
    G_CPTR(uint16_t) kw = reinterpret_cast<G_CPTR(uint16_t)>(args.k_ln_w_va);
    G_PTR(uint16_t) k_comp = reinterpret_cast<G_PTR(uint16_t)>(args.k_comp_va) + static_cast<uint64_t>(blk) * 128u;

    float mean0 = 0.0f;
    float mean1 = 0.0f;
    for (uint32_t u = 0u; u < R; ++u) {
        const uint32_t pu = blk_start_pos + u;
        if (pu >= args.pos_start) {
            G_CPTR(uint16_t) row = qk_base + static_cast<uint64_t>(pu - args.pos_start) * in_row_stride;
            if (ka0) mean0 += hix2_h_bits2f(row[kidx0]);
            if (ka1) mean1 += hix2_h_bits2f(row[kidx1]);
        } else {
            G_CPTR(uint16_t) row = ring_base + static_cast<uint64_t>(u) * 128u;
            if (ka0) mean0 += hix2_h_bits2f(row[kidx0]);
            if (ka1) mean1 += hix2_h_bits2f(row[kidx1]);
        }
    }
    const float k0 = ka0 ? hix2_round_f16_f(mean0 / static_cast<float>(R)) : 0.0f;
    const float k1 = ka1 ? hix2_round_f16_f(mean1 / static_cast<float>(R)) : 0.0f;
    const float inv_rms = rsqrtf(block_sum_128(k0 * k0 + k1 * k1, wave, lane, s_red) / 128.0f + args.eps);
    float r0 = ka0 ? hix2_round_f16_f((k0 * inv_rms) * (1.0f + hix2_h_bits2f(kw[kidx0]))) : 0.0f;
    float r1 = ka1 ? hix2_round_f16_f((k1 * inv_rms) * (1.0f + hix2_h_bits2f(kw[kidx1]))) : 0.0f;
    apply_partial_neox_mrope_128(tid, blk_start_pos, args.mrope_pos_va, args.mrope_len, args.rope_delta,
                                 args.rotary_dim, args.rope_theta, r0, r1);
    if (ka0) k_comp[kidx0] = hix2_f2h_bits(r0);
    if (ka1) k_comp[kidx1] = hix2_f2h_bits(r1);
}

#if defined(HIX2_RDNA1) || defined(HIX2_RDNA2)
extern "C" __global__ __launch_bounds__(HIX2_QSA_PREFILL_THREADS, 2) __attribute__((amdgpu_waves_per_eu(8, 8)))
#else
extern "C" __global__ __launch_bounds__(HIX2_QSA_PREFILL_THREADS, 2)
#endif
void hix2_qwen4_qsa_idx_score_gemm(Hix2Qwen4QsaIdxTopkArgs args) {
    if (args.idx_head_dim != 128u || args.idx_n_heads == 0u) return;
    hix2_qsa_idx_score_gemm_impl(
        args.q_idx_va,
        args.k_comp_va,
        args.scores_scratch_va,
        args.m_tokens,
        args.pos_start,
        args.seq_len_total,
        args.idx_n_heads,
        args.compress_ratio,
        args.max_sel_blocks,
        args.idx_scale);
}

extern "C" __global__ __launch_bounds__(256, 2)
void hix2_qwen4_qsa_idx_topk_select(Hix2Qwen4QsaIdxTopkArgs args) {
    hix2_qsa_idx_topk_select_impl(args);
}

template <bool HasWmma>
__device__ __forceinline__ void qwen4_qsa_attn_prefill_br1_wmma_f16_impl(Hix2Qwen4QsaAttnArgs args) {
    if constexpr (!HasWmma) {
        (void)args;
        return;
    } else {
    const uint32_t t = blockIdx.x;
    const uint32_t kh = blockIdx.y;
    if (t >= args.m_tokens || kh >= args.num_kv_heads || args.head_dim != 256u ||
        args.kv_mode != 1u || args.compress_ratio != 4u || args.num_kv_heads == 0u ||
        args.num_q_heads != args.num_kv_heads * 8u) return;

    const uint32_t tid = threadIdx.x;
    const uint32_t wave = tid >> 5;   // 0..3
    const uint32_t lane = tid & 31u;
    const uint32_t col = lane & 15u;
    const uint32_t q_pos = args.pos_start + t;
    const uint32_t hi_pos = (q_pos + 1u < args.seq_len_total) ? (q_pos + 1u) : args.seq_len_total;
    const uint32_t n_vis_t = hi_pos >> 2;
    const uint32_t n_sel = reinterpret_cast<G_CPTR(uint32_t)>(args.sel_counts_va)[t];
    G_CPTR(uint32_t) sb = reinterpret_cast<G_CPTR(uint32_t)>(args.sel_blocks_va) +
                          static_cast<uint64_t>(t) * args.max_sel_blocks;
    G_CPTR(uint32_t) blk_tbl = reinterpret_cast<G_CPTR(uint32_t)>(args.block_table_va);
    const uint32_t block_size = args.block_size;
    const bool bs16 = (block_size == 16u);
    const uint64_t pool_recs = static_cast<uint64_t>(args.num_kv_heads) * block_size;
    G_CPTR(uint8_t) kv_pool = reinterpret_cast<G_CPTR(uint8_t)>(args.kv_pool_va);
    G_CPTR(uint16_t) q_ptr = reinterpret_cast<G_CPTR(uint16_t)>(args.q_va);
    const float scale_l2 = args.attn_scale * HIX2_LOG2E;
    const uint32_t h_q = args.num_q_heads;

    using br1_f32x8 = hix2_kir::kir_f32x8;
    using br1_f16x16 = hix2_kir::kir_f16x16;
    using br1_i32x4 = hix2_kir::kir_i32x4;
    using br1_i32x8 = hix2_kir::kir_i32x8;
    using br1_u32x4 = uint32_t __attribute__((ext_vector_type(4)));
    auto br1_wmma = [](br1_f16x16 a, br1_f16x16 b, br1_f32x8 c) -> br1_f32x8 {
        return hix2_kir::kir_wmma_f32_f16(a, b, c);
    };
    auto br1_wmma_row = [](int lane_i, int i) -> int { return hix2_kir::kir_wmma_row(lane_i, i); };
    auto br1_wmma_i8 = [](br1_i32x4 a, br1_i32x4 b, br1_i32x8 c) -> br1_i32x8 {
        return hix2_kir::kir_wmma_i32_s8(a, b, c);
    };
    auto br1_pack16 = [](br1_u32x4 lo, br1_u32x4 hi) -> br1_f16x16 {
        uint32_t tmp[8] = {lo[0], lo[1], lo[2], lo[3], hi[0], hi[1], hi[2], hi[3]};
        return *reinterpret_cast<const br1_f16x16*>(tmp);
    };
    auto br1_i8x8_to_f16x8 = [](uint2 v) -> br1_u32x4 {
        const __half2 bias = __float2half2_rn(-1152.0f);
        const uint32_t x0 = v.x ^ 0x80808080u;
        const uint32_t x1 = v.y ^ 0x80808080u;
        const uint32_t a = ((x0 & 0x000000ffu) | ((x0 & 0x0000ff00u) << 8)) | 0x64006400u;
        const uint32_t b = (((x0 >> 16) & 0x000000ffu) | ((x0 >> 8) & 0x00ff0000u)) | 0x64006400u;
        const uint32_t c = ((x1 & 0x000000ffu) | ((x1 & 0x0000ff00u) << 8)) | 0x64006400u;
        const uint32_t d = (((x1 >> 16) & 0x000000ffu) | ((x1 >> 8) & 0x00ff0000u)) | 0x64006400u;
        const __half2 h0 = __hadd2(*reinterpret_cast<const __half2*>(&a), bias);
        const __half2 h1 = __hadd2(*reinterpret_cast<const __half2*>(&b), bias);
        const __half2 h2 = __hadd2(*reinterpret_cast<const __half2*>(&c), bias);
        const __half2 h3 = __hadd2(*reinterpret_cast<const __half2*>(&d), bias);
        return br1_u32x4{
            *reinterpret_cast<const uint32_t*>(&h0),
            *reinterpret_cast<const uint32_t*>(&h1),
            *reinterpret_cast<const uint32_t*>(&h2),
            *reinterpret_cast<const uint32_t*>(&h3)
        };
    };

    __shared__ uint16_t sQ[8][272];     // 4.25 KiB (272=16B-aligned, 4-bank shift)
    __shared__ int8_t   sQi8[8][272];   // 2.13 KiB (exact per-32 symmetric i8 Q for WMMA_i8 KQ)
    __shared__ float    sQsc[8][8];     // 256 B
    __shared__ float    sQsum[8][8];    // 256 B
    __shared__ uint8_t  sK8[16][272];   // 4.25 KiB (+16B pad avoids bank conflicts)
    __shared__ uint32_t sKmeta[16][8];  // 512 B
    __shared__ uint8_t  sV8[16][272];   // 4.25 KiB (+16B pad avoids bank conflicts)
    __shared__ uint32_t sVmeta[16][8];  // 512 B
    __shared__ uint16_t sP[8][16];      // 256 B
    __shared__ float    sSc[4][8][16];  // 2 KiB
    __shared__ uint32_t sRec[16];
    __shared__ uint8_t  sValid[16];
    __shared__ float    sCorr[8], sMrun[8], sLrun[8];

    for (uint32_t idx = tid; idx < 8u * 32u; idx += 128u) {
        const uint32_t g = idx >> 5;
        const uint32_t c = idx & 31u;
        *reinterpret_cast<uint4*>(&sQ[g][c * 8u]) =
            *reinterpret_cast<G_CPTR(uint4)>(q_ptr + (static_cast<uint64_t>(t) * h_q + kh * 8u + g) * 256ull + c * 8u);
    }
    if (tid < 8u) { sMrun[tid] = -INFINITY; sLrun[tid] = 0.0f; }
    __syncthreads();

    if (tid < 64u) {
        const uint32_t g = tid >> 3;
        const uint32_t grp = tid & 7u;
        float qs = 0.0f, mx = 0.0f;
        #pragma unroll
        for (uint32_t d = 0u; d < 32u; ++d) {
            const float qv = __half2float(*reinterpret_cast<const __half*>(&sQ[g][grp * 32u + d]));
            qs += qv;
            mx = fmaxf(mx, fabsf(qv));
        }
        sQsum[g][grp] = qs;
        const float scq = (mx > 0.0f) ? (mx / 127.0f) : 1.0f;
        const float inv = __builtin_amdgcn_rcpf(scq);
        sQsc[g][grp] = scq;
        #pragma unroll
        for (uint32_t d = 0u; d < 32u; ++d) {
            const float qv = __half2float(*reinterpret_cast<const __half*>(&sQ[g][grp * 32u + d]));
            int qi = __float2int_rn(qv * inv);
            qi = (qi < -127) ? -127 : ((qi > 127) ? 127 : qi);
            sQi8[g][grp * 32u + d] = static_cast<int8_t>(qi);
        }
    }
    __syncthreads();

    br1_f32x8 o0 = {0.f,0.f,0.f,0.f,0.f,0.f,0.f,0.f};
    br1_f32x8 o1 = {0.f,0.f,0.f,0.f,0.f,0.f,0.f,0.f};
    br1_f32x8 o2 = {0.f,0.f,0.f,0.f,0.f,0.f,0.f,0.f};
    br1_f32x8 o3 = {0.f,0.f,0.f,0.f,0.f,0.f,0.f,0.f};
    const uint32_t q_row = (col < 8u) ? col : 0u;
    const uint32_t d_base = wave * 64u;
    const uint32_t n_sel_tiles = (n_sel + 3u) >> 2;
    const uint32_t tail_lo = n_vis_t << 2;
    const uint32_t tail_cnt = (hi_pos > tail_lo) ? (hi_pos - tail_lo) : 0u;
    const uint32_t tot_tiles = n_sel_tiles + (tail_cnt > 0u ? 1u : 0u);

    auto fill_rec = [&](uint32_t tl) __attribute__((always_inline)) {
        if (tid < 16u) {
            const uint32_t ki = tid;
            bool v = false;
            uint32_t kp = 0u;
            if (tl < n_sel_tiles) {
                const uint32_t s_idx = (tl << 2) + (ki >> 2);
                if (s_idx < n_sel) {
                    const uint32_t b = sb[s_idx];
                    if (b < n_vis_t) {
                        kp = (b << 2) + (ki & 3u);
                        v = (kp < hi_pos);
                    }
                }
            } else if (ki < tail_cnt) {
                kp = tail_lo + ki;
                v = (kp < hi_pos);
            }
            uint32_t rec = 0u;
            if (v) {
                const uint32_t pb = bs16 ? blk_tbl[kp >> 4] : blk_tbl[kp / block_size];
                const uint32_t ps = bs16 ? (kp & 15u) : (kp % block_size);
                rec = static_cast<uint32_t>(
                    static_cast<uint64_t>(pb) * 2ull * pool_recs +
                    static_cast<uint64_t>(kh) * block_size + ps);
            }
            sRec[ki] = rec;
            sValid[ki] = v ? 1u : 0u;
        }
    };

    for (uint32_t tile = 0u; tile < tot_tiles; ++tile) {
        fill_rec(tile);
        __syncthreads();

        #pragma unroll
        for (uint32_t it = 0u; it < 2u; ++it) {
            const uint32_t idx = tid + it * 128u;
            const uint32_t ki = idx >> 4;
            const uint32_t u = idx & 15u;
            uint4 kv = make_uint4(0u, 0u, 0u, 0u);
            uint4 vv = make_uint4(0u, 0u, 0u, 0u);
            if (sValid[ki]) {
                const uint64_t kr = static_cast<uint64_t>(sRec[ki]);
                const uint64_t vr = kr + pool_recs;
                kv = *reinterpret_cast<G_CPTR(uint4)>(kv_pool + kr * 288ull + u * 16u);
                vv = *reinterpret_cast<G_CPTR(uint4)>(kv_pool + vr * 288ull + u * 16u);
            }
            *reinterpret_cast<uint4*>(&sK8[ki][u * 16u]) = kv;
            *reinterpret_cast<uint4*>(&sV8[ki][u * 16u]) = vv;
        }
        {
            const uint32_t ki = tid >> 3;
            const uint32_t g = tid & 7u;
            uint32_t km = 0u, vm = 0u;
            if (sValid[ki]) {
                const uint64_t kr = static_cast<uint64_t>(sRec[ki]);
                const uint64_t vr = kr + pool_recs;
                km = *reinterpret_cast<G_CPTR(uint32_t)>(kv_pool + kr * 288ull + 256u + g * 4u);
                vm = *reinterpret_cast<G_CPTR(uint32_t)>(kv_pool + vr * 288ull + 256u + g * 4u);
            }
            sKmeta[ki][g] = km;
            sVmeta[ki][g] = vm;
        }
        __syncthreads();

        float s_part[4] = {0.f, 0.f, 0.f, 0.f};
        #pragma unroll
        for (int grp = 0; grp < 2; ++grp) {
            const uint32_t d0 = d_base + static_cast<uint32_t>(grp) * 32u;
            br1_i32x8 a = {0,0,0,0,0,0,0,0};
            #pragma unroll
            for (int kk = 0; kk < 2; ++kk) {
                const uint32_t dk = d0 + static_cast<uint32_t>(kk) * 16u;
                const br1_i32x4 qv = *reinterpret_cast<const br1_i32x4*>(&sQi8[q_row][dk]);
                const br1_i32x4 kv = *reinterpret_cast<const br1_i32x4*>(&sK8[col][dk]);
                a = br1_wmma_i8(qv, kv, a);
            }
            const uint32_t meta = sKmeta[col][wave * 2u + static_cast<uint32_t>(grp)];
            const uint16_t ksc_h = static_cast<uint16_t>(meta & 0xffffu);
            const uint16_t kzp_h = static_cast<uint16_t>(meta >> 16);
            const float ksc = __half2float(*reinterpret_cast<const __half*>(&ksc_h));
            const float kzp = __half2float(*reinterpret_cast<const __half*>(&kzp_h));
            #pragma unroll
            for (int e = 0; e < 4; ++e) {
                const uint32_t gr = static_cast<uint32_t>(br1_wmma_row(static_cast<int>(lane), e));
                if (gr < 8u) {
                    const uint32_t g_idx = wave * 2u + static_cast<uint32_t>(grp);
                    s_part[e] += static_cast<float>(a[e]) * (sQsc[gr][g_idx] * ksc) + sQsum[gr][g_idx] * kzp;
                }
            }
        }
        #pragma unroll
        for (int e = 0; e < 4; ++e) {
            const uint32_t gr = static_cast<uint32_t>(br1_wmma_row(static_cast<int>(lane), e));
            if (gr < 8u) sSc[wave][gr][col] = s_part[e];
        }
        __syncthreads();

        #pragma unroll
        for (int hh = 0; hh < 2; ++hh) {
            const uint32_t g = wave * 2u + static_cast<uint32_t>(hh);
            float score = -INFINITY;
            if (lane < 16u && sValid[lane]) {
                score = (sSc[0][g][lane] + sSc[1][g][lane] + sSc[2][g][lane] + sSc[3][g][lane]) * scale_l2;
            }
            float m_blk = score;
            m_blk = fmaxf(m_blk, __shfl_xor(m_blk, 1, 32));
            m_blk = fmaxf(m_blk, __shfl_xor(m_blk, 2, 32));
            m_blk = fmaxf(m_blk, __shfl_xor(m_blk, 4, 32));
            m_blk = fmaxf(m_blk, __shfl_xor(m_blk, 8, 32));
            const float m_old = sMrun[g];
            const float m_new = fmaxf(m_old, m_blk);
            const float corr = (m_old == -INFINITY) ? 0.0f : exp2f(m_old - m_new);
            const float p = (lane < 16u && sValid[lane]) ? exp2f(score - m_new) : 0.0f;
            float l_blk = p;
            l_blk += __shfl_xor(l_blk, 1, 32);
            l_blk += __shfl_xor(l_blk, 2, 32);
            l_blk += __shfl_xor(l_blk, 4, 32);
            l_blk += __shfl_xor(l_blk, 8, 32);
            if (lane == 0u) {
                sCorr[g] = corr;
                sMrun[g] = m_new;
                sLrun[g] = sLrun[g] * corr + l_blk;
            }
            if (lane < 16u) {
                const __half ph = __float2half(p);
                sP[g][lane] = *reinterpret_cast<const uint16_t*>(&ph);
            }
        }
        __syncthreads();

        #pragma unroll
        for (int e = 0; e < 4; ++e) {
            const uint32_t g = static_cast<uint32_t>(br1_wmma_row(static_cast<int>(lane), e));
            if (g < 8u) {
                const float c = sCorr[g];
                o0[e] *= c; o1[e] *= c; o2[e] *= c; o3[e] *= c;
            }
        }
        const br1_f16x16 pf = *reinterpret_cast<const br1_f16x16*>(&sP[q_row][0]);
        #pragma unroll
        for (int g = 0; g < 2; ++g) {
            const uint32_t grp = wave * 2u + static_cast<uint32_t>(g);
            const uint32_t dg = d_base + static_cast<uint32_t>(g) * 32u + col;
            uint16_t vh0[16], vh1[16];
            #pragma unroll
            for (int k = 0; k < 16; ++k) {
                const uint32_t vm = sVmeta[k][grp];
                const uint16_t vsc_h = static_cast<uint16_t>(vm & 0xffffu);
                const uint16_t vzp_h = static_cast<uint16_t>(vm >> 16);
                const float vsc = __half2float(*reinterpret_cast<const __half*>(&vsc_h));
                const float vzp = __half2float(*reinterpret_cast<const __half*>(&vzp_h));
                const __half hv0 = __float2half(static_cast<float>(static_cast<int8_t>(sV8[k][dg])) * vsc + vzp);
                const __half hv1 = __float2half(static_cast<float>(static_cast<int8_t>(sV8[k][dg + 16u])) * vsc + vzp);
                vh0[k] = *reinterpret_cast<const uint16_t*>(&hv0);
                vh1[k] = *reinterpret_cast<const uint16_t*>(&hv1);
            }
            const br1_f16x16 vf0 = *reinterpret_cast<const br1_f16x16*>(vh0);
            const br1_f16x16 vf1 = *reinterpret_cast<const br1_f16x16*>(vh1);
            if (g == 0) {
                o0 = br1_wmma(pf, vf0, o0);
                o1 = br1_wmma(pf, vf1, o1);
            } else {
                o2 = br1_wmma(pf, vf0, o2);
                o3 = br1_wmma(pf, vf1, o3);
            }
        }
        __syncthreads();
    }

    G_CPTR(uint16_t) gate_ptr = reinterpret_cast<G_CPTR(uint16_t)>(args.gate_va);
    G_PTR(uint16_t) out_ptr = reinterpret_cast<G_PTR(uint16_t)>(args.out_va);
    #pragma unroll
    for (int sub = 0; sub < 4; ++sub) {
        const br1_f32x8& ov = (sub == 0) ? o0 : ((sub == 1) ? o1 : ((sub == 2) ? o2 : o3));
        const uint32_t d = d_base + static_cast<uint32_t>(sub) * 16u + col;
        #pragma unroll
        for (int e = 0; e < 4; ++e) {
            const uint32_t g = static_cast<uint32_t>(br1_wmma_row(static_cast<int>(lane), e));
            if (g < 8u) {
                const uint64_t off = (static_cast<uint64_t>(t) * h_q + kh * 8u + g) * 256ull + d;
                const float inv_l = (sLrun[g] > 0.0f) ? __builtin_amdgcn_rcpf(sLrun[g]) : 0.0f;
                float val = ov[e] * inv_l;
                if (gate_ptr != nullptr) {
                    const uint16_t gh = gate_ptr[off];
                    const float gf = __half2float(*reinterpret_cast<const __half*>(&gh));
                    val *= __builtin_amdgcn_rcpf(1.0f + exp2f(-gf * HIX2_LOG2E));
                }
                const __half oh = __float2half(val);
                out_ptr[off] = *reinterpret_cast<const uint16_t*>(&oh);
            }
        }
    }
    } // if constexpr (HasWmma)
}

extern "C" __global__ __launch_bounds__(128, 2)
void hix2_qwen4_qsa_attn_prefill_br1_wmma_f16(Hix2Qwen4QsaAttnArgs args) {
    qwen4_qsa_attn_prefill_br1_wmma_f16_impl<
        hix2_kir::kTargetArch.has_wmma_i8 && hix2_kir::kTargetArch.has_wmma_f16>(args);
}

extern "C" __global__ __launch_bounds__(HIX2_QSA_PREFILL_THREADS, 2)
void hix2_qwen4_qsa_attn_prefill_f16(Hix2Qwen4QsaAttnArgs args) {
    uint32_t t_tile = 0u, kh = 0u, sp = 0u;
    hix2_qsa_swizzle_attn_grid<kQsaPrefillBr4RastQ>(t_tile, kh, sp);
    (void)sp;
    const uint32_t t0 = t_tile * 4u;
    if (t0 >= args.m_tokens || kh >= args.num_kv_heads || args.head_dim != 256u ||
        args.num_kv_heads == 0u || (args.num_q_heads % args.num_kv_heads) != 0u ||
        (args.num_q_heads / args.num_kv_heads) == 0u || (args.num_q_heads / args.num_kv_heads) > 8u) return;

    hix2_qsa_prefill_br4_impl<false>(
        t0, kh, 0u, 1u,
        args.m_tokens, args.pos_start, args.seq_len_total, args.num_q_heads, args.num_kv_heads,
        args.block_size, args.compress_ratio, args.max_sel_blocks, args.use_sparse,
        args.attn_scale, args.kv_mode,
        args.q_va, args.gate_va, args.kv_pool_va, args.block_table_va,
        args.sel_blocks_va, args.sel_counts_va, args.out_va, 0ull, 0ull, args.kv_res_va);
}

extern "C" __global__ __launch_bounds__(HIX2_QSA_PREFILL_THREADS, 2)
void hix2_qwen4_qsa_attn_prefill_split_f16(Hix2Qwen4QsaAttnSplitArgs args) {
    uint32_t t_tile = 0u, kh = 0u, sp = 0u;
    hix2_qsa_swizzle_attn_grid<kQsaPrefillBr4RastQ>(t_tile, kh, sp);
    const uint32_t t0 = t_tile * 4u;
    if (t0 >= args.m_tokens || kh >= args.num_kv_heads || sp >= args.num_splits ||
        args.head_dim != 256u || args.num_kv_heads == 0u || (args.num_q_heads % args.num_kv_heads) != 0u ||
        (args.num_q_heads / args.num_kv_heads) == 0u || (args.num_q_heads / args.num_kv_heads) > 8u) return;

    hix2_qsa_prefill_br4_impl<true>(
        t0, kh, sp, args.num_splits,
        args.m_tokens, args.pos_start, args.seq_len_total, args.num_q_heads, args.num_kv_heads,
        args.block_size, args.compress_ratio, args.max_sel_blocks, args.use_sparse,
        args.attn_scale, args.kv_mode,
        args.q_va, 0ull, args.kv_pool_va, args.block_table_va,
        args.sel_blocks_va, args.sel_counts_va, 0ull, args.partial_ml_va, args.partial_acc_va, args.kv_res_va);
}

#if defined(HIX2_RDNA3)
extern "C" __global__ __launch_bounds__(512, 1)
#else
extern "C" __global__ __launch_bounds__(256, 2)
#endif
void hix2_qwen4_qsa_attn_prefill_bm16_f16(Hix2Qwen4QsaAttnArgs args) {
    uint32_t t_tile = 0u, kh = 0u, sp = 0u;
    hix2_qsa_swizzle_attn_grid<kQsaPrefillBm16RastQ>(t_tile, kh, sp);
    (void)sp;
#if defined(HIX2_RDNA3)
    const uint32_t t0 = t_tile * 16u;
#else
    const uint32_t t0 = t_tile * 8u;
#endif
    if (t0 >= args.m_tokens || kh >= args.num_kv_heads || args.head_dim != 256u ||
        args.num_kv_heads == 0u || (args.num_q_heads % args.num_kv_heads) != 0u ||
        (args.num_q_heads / args.num_kv_heads) == 0u || (args.num_q_heads / args.num_kv_heads) > 8u) return;

    hix2_qsa_prefill_bm16_impl<false>(
        t0, kh, 0u, 1u,
        args.m_tokens, args.pos_start, args.seq_len_total, args.num_q_heads, args.num_kv_heads,
        args.block_size, args.compress_ratio, args.max_sel_blocks, args.use_sparse,
        args.attn_scale, args.kv_mode,
        args.q_va, args.gate_va, args.kv_pool_va, args.block_table_va,
        args.sel_blocks_va, args.sel_counts_va, args.out_va, 0ull, 0ull);
}

#if defined(HIX2_RDNA3)
extern "C" __global__ __launch_bounds__(512, 1)
#else
extern "C" __global__ __launch_bounds__(256, 2)
#endif
void hix2_qwen4_qsa_attn_prefill_bm16_split_f16(Hix2Qwen4QsaAttnSplitArgs args) {
    uint32_t t_tile = 0u, kh = 0u, sp = 0u;
    hix2_qsa_swizzle_attn_grid<kQsaPrefillBm16RastQ>(t_tile, kh, sp);
#if defined(HIX2_RDNA3)
    const uint32_t t0 = t_tile * 16u;
#else
    const uint32_t t0 = t_tile * 8u;
#endif
    if (t0 >= args.m_tokens || kh >= args.num_kv_heads || sp >= args.num_splits ||
        args.head_dim != 256u || args.num_kv_heads == 0u || (args.num_q_heads % args.num_kv_heads) != 0u ||
        (args.num_q_heads / args.num_kv_heads) == 0u || (args.num_q_heads / args.num_kv_heads) > 8u) return;

    hix2_qsa_prefill_bm16_impl<true>(
        t0, kh, sp, args.num_splits,
        args.m_tokens, args.pos_start, args.seq_len_total, args.num_q_heads, args.num_kv_heads,
        args.block_size, args.compress_ratio, args.max_sel_blocks, args.use_sparse,
        args.attn_scale, args.kv_mode,
        args.q_va, 0ull, args.kv_pool_va, args.block_table_va,
        args.sel_blocks_va, args.sel_counts_va, 0ull, args.partial_ml_va, args.partial_acc_va);
}

#if defined(HIX2_RDNA3)
extern "C" __global__ __launch_bounds__(512, 1)
#else
extern "C" __global__ __launch_bounds__(256, 2)
#endif
void hix2_qwen4_qsa_attn_prefill_bm16_p1_f16(Hix2Qwen4QsaAttnArgs args) {
    if (args.num_kv_heads == 0u || (args.num_q_heads % args.num_kv_heads) != 0u) return;
    const uint32_t gqa = args.num_q_heads / args.num_kv_heads;
    uint32_t t_tile = 0u, kh = 0u, sp = 0u;
    hix2_qsa_swizzle_attn_grid<kQsaPrefillBm16RastQ>(t_tile, kh, sp);
    (void)sp;
#if defined(HIX2_RDNA3)
    const uint32_t t0 = t_tile * 16u;
#else
    const uint32_t chunk_br = (gqa <= 4u) ? 8u : (32u / gqa);
    const uint32_t t0 = t_tile * chunk_br;
#endif
    if (t0 >= args.m_tokens || kh >= args.num_kv_heads || args.head_dim != 256u ||
        gqa == 0u || gqa > 8u) return;

    hix2_qsa_prefill_bm16_impl<false, 1u>(
        t0, kh, 0u, 1u,
        args.m_tokens, args.pos_start, args.seq_len_total, args.num_q_heads, args.num_kv_heads,
        args.block_size, args.compress_ratio, args.max_sel_blocks, args.use_sparse,
        args.attn_scale, args.kv_mode,
        args.q_va, args.gate_va, args.kv_pool_va, args.block_table_va,
        args.sel_blocks_va, args.sel_counts_va, args.out_va, 0ull, 0ull);
}

#if defined(HIX2_RDNA3)
extern "C" __global__ __launch_bounds__(512, 1)
#else
extern "C" __global__ __launch_bounds__(256, 2)
#endif
void hix2_qwen4_qsa_attn_prefill_bm16_p1_split_f16(Hix2Qwen4QsaAttnSplitArgs args) {
    if (args.num_kv_heads == 0u || (args.num_q_heads % args.num_kv_heads) != 0u) return;
    const uint32_t gqa = args.num_q_heads / args.num_kv_heads;
    uint32_t t_tile = 0u, kh = 0u, sp = 0u;
    hix2_qsa_swizzle_attn_grid<kQsaPrefillBm16RastQ>(t_tile, kh, sp);
#if defined(HIX2_RDNA3)
    const uint32_t t0 = t_tile * 16u;
#else
    const uint32_t chunk_br = (gqa <= 4u) ? 8u : (32u / gqa);
    const uint32_t t0 = t_tile * chunk_br;
#endif
    if (t0 >= args.m_tokens || kh >= args.num_kv_heads || sp >= args.num_splits ||
        args.head_dim != 256u || gqa == 0u || gqa > 8u) return;

    hix2_qsa_prefill_bm16_impl<true, 1u>(
        t0, kh, sp, args.num_splits,
        args.m_tokens, args.pos_start, args.seq_len_total, args.num_q_heads, args.num_kv_heads,
        args.block_size, args.compress_ratio, args.max_sel_blocks, args.use_sparse,
        args.attn_scale, args.kv_mode,
        args.q_va, 0ull, args.kv_pool_va, args.block_table_va,
        args.sel_blocks_va, args.sel_counts_va, 0ull, args.partial_ml_va, args.partial_acc_va);
}

// ---------------------------------------------------------------------------
// Spotlight Prefill-Only Attention Score Extraction (Wave32, 0 decode tokens)
// ---------------------------------------------------------------------------
namespace {

__device__ __forceinline__ uint64_t hix2_qsa_spotlight_rec_ptr(
    uint64_t kv_pool_va,
    uint64_t kv_host_pool_va,
    uint64_t kv_res_va,
    uint64_t block_table_va,
    uint32_t kp,
    uint32_t kvh,
    uint32_t num_kv_heads,
    uint32_t block_size,
    uint32_t kv_mode) {
    uint32_t pb = (block_size == 16u) ? (kp >> 4) : (kp / block_size);
    const uint32_t ps = (block_size == 16u) ? (kp & 15u) : (kp % block_size);
    uint64_t pool_va = kv_pool_va;
    if (block_table_va != 0ull) {
        G_CPTR(uint32_t) blk_tbl = reinterpret_cast<G_CPTR(uint32_t)>(block_table_va);
        pb = blk_tbl[pb];
        if (kv_res_va != 0ull) {
            const int32_t m = reinterpret_cast<G_CPTR(int32_t)>(kv_res_va)[pb];
            if (m >= 0) {
                pb = static_cast<uint32_t>(m);
            } else if (kv_host_pool_va != 0ull) {
                pool_va = kv_host_pool_va;
            } else {
                return 0ull;
            }
        }
    }
    const uint64_t pool_recs = static_cast<uint64_t>(num_kv_heads) * block_size;
    const uint64_t rec_idx = static_cast<uint64_t>(pb) * 2ull * pool_recs +
                             static_cast<uint64_t>(kvh) * block_size + ps;
    const uint64_t rec_bytes = (kv_mode == HIX2_KV_MODE_FP16) ? 512ull : 288ull;
    return pool_va + rec_idx * rec_bytes;
}

__device__ __forceinline__ float hix2_qwen4_spotlight_eval_k(
    const Hix2Qwen4SpotlightArgs& a,
    uint32_t kp,
    uint32_t kvh,
    bool is_fp16,
    uint4 q4,
    uint32_t lane,
    float eff_attn_scale) {
    const uint64_t rec = hix2_qsa_spotlight_rec_ptr(
        a.kv_pool_va,
        a.kv_host_pool_va,
        a.kv_res_va,
        a.block_table_va,
        kp,
        kvh,
        a.num_kv_heads,
        a.block_size,
        a.kv_mode);
    if (rec == 0ull) return -1.0e30f;
    if (is_fp16) {
        const uint4 k4 = reinterpret_cast<G_CPTR(uint4)>(rec)[lane];
        return hix2_qwen4_qsa_qk_fp16_score_l2_w32(q4, k4, eff_attn_scale);
    }
    const uint2 k8 = reinterpret_cast<G_CPTR(uint2)>(rec)[lane];
    const uint32_t k_meta = *reinterpret_cast<G_CPTR(uint32_t)>(
        rec + 256ull + static_cast<uint64_t>(lane >> 2) * 4ull);
    return hix2_qwen4_qsa_qk_i8_score_l2_w32(q4, k8, k_meta, eff_attn_scale);
}

__device__ __forceinline__ void hix2_global_atomic_add_f32(G_PTR(float) dst, float val) {
    if (val == 0.0f) return;
    G_PTR(uint32_t) uptr = reinterpret_cast<G_PTR(uint32_t)>(dst);
    uint32_t old = __hip_atomic_load(uptr, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);
    while (true) {
        const float sum = __uint_as_float(old) + val;
        const uint32_t desired = __float_as_uint(sum);
        if (__hip_atomic_compare_exchange_weak(
                uptr, &old, desired,
                __ATOMIC_RELAXED, __ATOMIC_RELAXED,
                __HIP_MEMORY_SCOPE_AGENT)) {
            break;
        }
    }
}

} // namespace

// Compute causal base-2 log-sum-exp lse_l2[qi, h] over QSA's attended keys in [0 .. q_pos_start + qi].
// grid = (q_m, num_q_heads, 1), block = (32, 1, 1).
extern "C" __global__ __launch_bounds__(32)
void hix2_qwen4_spotlight_lse_f16(Hix2Qwen4SpotlightArgs a) {
    const uint32_t qi = blockIdx.x;
    const uint32_t h = blockIdx.y;
    const uint32_t lane = threadIdx.x;
    if (qi >= a.q_m || h >= a.num_q_heads || a.head_dim != 256u) return;

    const uint32_t kvh = h / (a.num_q_heads / a.num_kv_heads);
    const uint32_t p = a.q_pos_start + qi;
    const uint32_t kv_len = p + 1u;
    const bool is_fp16 = (a.kv_mode == HIX2_KV_MODE_FP16);
    const uint4 q4 = reinterpret_cast<G_CPTR(uint4)>(
        a.q_va + (static_cast<uint64_t>(qi) * a.num_q_heads + h) * 512ull)[lane];
    const float inv_temp = (a.head_inv_temps_va != 0ull)
        ? reinterpret_cast<G_CPTR(float)>(a.head_inv_temps_va)[h]
        : 1.0f;
    const float eff_scale = a.attn_scale * inv_temp;

    float m_l2 = -1.0e30f;
    float l_i = 0.0f;
    auto push_score = [&](float score_l2) {
        const float new_m = fmaxf(m_l2, score_l2);
        const float alpha = (m_l2 > -1.0e29f) ? hw_exp2_f32(m_l2 - new_m) : 0.0f;
        l_i = l_i * alpha + hw_exp2_f32(score_l2 - new_m);
        m_l2 = new_m;
    };

    if (a.use_sparse != 0u && a.sel_blocks_va != 0ull && a.sel_counts_va != 0ull && a.compress_ratio > 0u) {
        const uint32_t r = a.compress_ratio;
        const uint32_t n_vis_q = kv_len / r;
        const uint32_t n_vis_tot = a.seq_len_total / r;
        const uint32_t n_vis = (n_vis_q < n_vis_tot) ? n_vis_q : n_vis_tot;
        const uint32_t tail_start = n_vis * r;
        const uint32_t raw_cnt = reinterpret_cast<G_CPTR(uint32_t)>(a.sel_counts_va)[qi];
        const uint32_t n_sel = (raw_cnt < a.max_sel_blocks) ? raw_cnt : a.max_sel_blocks;
        G_CPTR(uint32_t) sb = reinterpret_cast<G_CPTR(uint32_t)>(a.sel_blocks_va) +
                               static_cast<uint64_t>(qi) * a.max_sel_blocks;
        for (uint32_t si = 0u; si < n_sel; ++si) {
            const uint32_t b = sb[si];
            if (b >= n_vis) continue;
            const uint32_t kp_base = b * r;
            for (uint32_t ri = 0u; ri < r; ++ri) {
                push_score(hix2_qwen4_spotlight_eval_k(a, kp_base + ri, kvh, is_fp16, q4, lane, eff_scale));
            }
        }
        for (uint32_t kp = tail_start; kp < kv_len; ++kp) {
            push_score(hix2_qwen4_spotlight_eval_k(a, kp, kvh, is_fp16, q4, lane, eff_scale));
        }
    } else {
        for (uint32_t kp = 0u; kp < kv_len; ++kp) {
            push_score(hix2_qwen4_spotlight_eval_k(a, kp, kvh, is_fp16, q4, lane, eff_scale));
        }
    }

    if (lane == 0u) {
        reinterpret_cast<G_PTR(float)>(a.lse_l2_va)[
            static_cast<uint64_t>(qi) * a.num_q_heads + h] = m_l2 + log2f(fmaxf(l_i, 1.0e-30f));
    }
}

// Accumulate query->context attention mass into out_scores.
// Sparse mode (use_sparse != 0 with sel_blocks/sel_counts and compress_ratio > 0):
//   query-driven O(q_m * n_sel) scatter using portable AS-1 CAS atomic add.
//   grid = (q_m, num_q_heads, 1), block = (32, 1, 1).
// Dense mode:
//   key-driven zero-atomic gather; each CTA handles one context key kp = blockIdx.x.
//   grid = (ctx_len, head_weights_va != 0 ? 1 : num_q_heads, 1), block = (32, 1, 1).
extern "C" __global__ __launch_bounds__(32)
void hix2_qwen4_spotlight_accum_f16(Hix2Qwen4SpotlightArgs a) {
    const uint32_t lane = threadIdx.x;
    if (a.q_m == 0u || a.head_dim != 256u) return;

    const bool weighted = (a.head_weights_va != 0ull);
    const bool is_fp16 = (a.kv_mode == HIX2_KV_MODE_FP16);
    const uint32_t num_q = a.num_q_heads;
    const uint32_t num_kv = a.num_kv_heads;
    const uint32_t G = num_q / num_kv;
    const bool sparse_active = (a.use_sparse != 0u && a.sel_blocks_va != 0ull &&
                                a.sel_counts_va != 0ull && a.compress_ratio > 0u);

    G_CPTR(float) lse = reinterpret_cast<G_CPTR(float)>(a.lse_l2_va);
    G_CPTR(float) head_w = reinterpret_cast<G_CPTR(float)>(a.head_weights_va);
    G_PTR(float) out_scores = reinterpret_cast<G_PTR(float)>(a.out_scores_va);

    if (sparse_active) {
        const uint32_t qi = blockIdx.x;
        const uint32_t h = blockIdx.y;
        if (qi >= a.q_m || h >= num_q) return;
        const float w = weighted ? head_w[h] : 1.0f;
        if (w == 0.0f) return;

        const uint32_t kvh = h / G;
        const uint4 q4 = reinterpret_cast<G_CPTR(uint4)>(
            a.q_va + (static_cast<uint64_t>(qi) * num_q + h) * 512ull)[lane];
        const float inv_temp = (a.head_inv_temps_va != 0ull)
            ? reinterpret_cast<G_CPTR(float)>(a.head_inv_temps_va)[h]
            : 1.0f;
        const float eff_scale = a.attn_scale * inv_temp;
        const float lse_val = lse[static_cast<uint64_t>(qi) * num_q + h];
        const float scale_out = w * a.inv_q_total;

        const uint32_t ctx_end = a.ctx_start + a.ctx_len;
        const uint32_t kv_len = a.q_pos_start + qi + 1u;
        const uint32_t r = a.compress_ratio;
        const uint32_t n_vis_q = kv_len / r;
        const uint32_t n_vis_tot = a.seq_len_total / r;
        const uint32_t n_vis = (n_vis_q < n_vis_tot) ? n_vis_q : n_vis_tot;
        const uint32_t tail_start = n_vis * r;

        auto accum_k = [&](uint32_t k_pos) {
            if (k_pos < a.ctx_start || k_pos >= ctx_end) return;
            const float score_l2 = hix2_qwen4_spotlight_eval_k(a, k_pos, kvh, is_fp16, q4, lane, eff_scale);
            if (lane == 0u) {
                const uint32_t kp_i = k_pos - a.ctx_start;
                const uint64_t out_off = weighted
                    ? static_cast<uint64_t>(kp_i)
                    : (static_cast<uint64_t>(h) * a.ctx_len + kp_i);
                hix2_global_atomic_add_f32(&out_scores[out_off], hw_exp2_f32(score_l2 - lse_val) * scale_out);
            }
        };

        const uint32_t raw_cnt = reinterpret_cast<G_CPTR(uint32_t)>(a.sel_counts_va)[qi];
        const uint32_t n_sel = (raw_cnt < a.max_sel_blocks) ? raw_cnt : a.max_sel_blocks;
        G_CPTR(uint32_t) sb = reinterpret_cast<G_CPTR(uint32_t)>(a.sel_blocks_va) +
                               static_cast<uint64_t>(qi) * a.max_sel_blocks;
        for (uint32_t si = 0u; si < n_sel; ++si) {
            const uint32_t b = sb[si];
            if (b >= n_vis) continue;
            const uint32_t kp_base = b * r;
            if (kp_base + r <= a.ctx_start || kp_base >= ctx_end) continue;
            for (uint32_t ri = 0u; ri < r; ++ri) {
                accum_k(kp_base + ri);
            }
        }
        const uint32_t t0 = (tail_start > a.ctx_start) ? tail_start : a.ctx_start;
        const uint32_t t1 = (kv_len < ctx_end) ? kv_len : ctx_end;
        for (uint32_t k_pos = t0; k_pos < t1; ++k_pos) {
            accum_k(k_pos);
        }
        return;
    }

    const uint32_t kp = blockIdx.x;
    if (kp >= a.ctx_len) return;
    const uint32_t k_pos = a.ctx_start + kp;

    const uint32_t kvh0 = weighted ? 0u : (blockIdx.y / G);
    const uint32_t kvh1 = weighted ? num_kv : (kvh0 + 1u);
    const uint32_t h_single = blockIdx.y;

    float acc = 0.0f;
    for (uint32_t kvh = kvh0; kvh < kvh1; ++kvh) {
        const uint64_t rec = hix2_qsa_spotlight_rec_ptr(
            a.kv_pool_va,
            a.kv_host_pool_va,
            a.kv_res_va,
            a.block_table_va,
            k_pos,
            kvh,
            num_kv,
            a.block_size,
            a.kv_mode);
        if (rec == 0ull) continue;

        uint4 kpack = make_uint4(0u, 0u, 0u, 0u);
        if (is_fp16) {
            kpack = reinterpret_cast<G_CPTR(uint4)>(rec)[lane];
        } else {
            const uint2 k8 = reinterpret_cast<G_CPTR(uint2)>(rec)[lane];
            const uint32_t k_meta = *reinterpret_cast<G_CPTR(uint32_t)>(
                rec + 256ull + static_cast<uint64_t>(lane >> 2) * 4ull);
            kpack = make_uint4(k8.x, k8.y, k_meta, 0u);
        }

        const uint32_t h0 = weighted ? (kvh * G) : h_single;
        const uint32_t h1 = weighted ? ((kvh + 1u) * G) : (h_single + 1u);
        for (uint32_t h = h0; h < h1; ++h) {
            const float w = weighted ? head_w[h] : 1.0f;
            if (w == 0.0f) continue;
            const float inv_temp = (a.head_inv_temps_va != 0ull)
                ? reinterpret_cast<G_CPTR(float)>(a.head_inv_temps_va)[h]
                : 1.0f;
            const float eff_scale = a.attn_scale * inv_temp;

            for (uint32_t qi = 0u; qi < a.q_m; ++qi) {
                if (k_pos > (a.q_pos_start + qi)) continue;
                const uint4 q4 = reinterpret_cast<G_CPTR(uint4)>(
                    a.q_va + (static_cast<uint64_t>(qi) * num_q + h) * 512ull)[lane];
                const float score_l2 = is_fp16
                    ? hix2_qwen4_qsa_qk_fp16_score_l2_w32(q4, kpack, eff_scale)
                    : hix2_qwen4_qsa_qk_i8_score_l2_w32(
                        q4, make_uint2(kpack.x, kpack.y), kpack.z, eff_scale);
                if (lane == 0u) {
                    const float lse_val = lse[static_cast<uint64_t>(qi) * num_q + h];
                    acc += hw_exp2_f32(score_l2 - lse_val) * w;
                }
            }
        }
    }

    if (lane == 0u) {
        const uint64_t out_off = weighted ? static_cast<uint64_t>(kp) : (static_cast<uint64_t>(h_single) * a.ctx_len + kp);
        out_scores[out_off] += acc * a.inv_q_total;
    }
}

// Unified tree-masked QSA attention for SoloSpec/LiteTree verification (m_tokens <= 32).
// Prefix keys [0..pos_start) follow standard dense/sparse visibility; intra-tree keys
// [pos_start..pos_start + m_tokens) are masked strictly by u64 tree_mask_va[t] (bit j => node j visible).
// grid = (m_tokens, num_kv_heads, 1), block = (256, 1, 1).
extern "C" __global__ __launch_bounds__(256)
void hix2_qwen4_qsa_attn_tree_f16(Hix2Qwen4QsaAttnTreeArgs args) {
    const uint32_t t = static_cast<uint32_t>(blockIdx.x);
    const uint32_t kh = static_cast<uint32_t>(blockIdx.y);
    if (t >= args.m_tokens || args.m_tokens > HIX2_SOLOSPEC_MAX_TREE_NODES ||
        kh >= args.num_kv_heads || args.head_dim != 256u || args.num_kv_heads == 0u) return;

    const uint32_t tid = static_cast<uint32_t>(threadIdx.x);
    const uint32_t wave = hix2_readfirst_u32(tid >> 5);
    const int lane = static_cast<int>(tid & 31u);
    const uint32_t gqa_ratio = args.num_q_heads / args.num_kv_heads;
    const uint64_t pool_recs = static_cast<uint64_t>(args.num_kv_heads) * args.block_size;
    const bool blk16 = (args.block_size == 16u);
    const bool is_fp16 = (args.kv_mode == HIX2_KV_MODE_FP16);
    const uint64_t tree_mask = (args.tree_mask_va != 0ull)
        ? reinterpret_cast<G_CPTR(uint64_t)>(args.tree_mask_va)[t]
        : ((t < 63u) ? ((1ull << (t + 1u)) - 1ull) : ~0ull);
    const uint32_t prefix_len = args.pos_start;
    const uint32_t R = (args.compress_ratio > 0u) ? args.compress_ratio : 1u;
    const bool is_sp = ((args.use_sparse & HIX2_QSA_ATTN_SPARSE_BIT) != 0u) &&
                       (args.sel_blocks_va != 0ull) && (args.sel_counts_va != 0ull);
    const uint32_t n_sel = is_sp ? reinterpret_cast<G_CPTR(uint32_t)>(args.sel_counts_va)[t] : 0u;
    G_CPTR(uint32_t) sb = is_sp
        ? (reinterpret_cast<G_CPTR(uint32_t)>(args.sel_blocks_va) + static_cast<uint64_t>(t) * args.max_sel_blocks)
        : nullptr;
    const uint32_t sel_items = n_sel * R;
    const uint32_t tail_start = (prefix_len / R) * R;
    const uint32_t tail_len = (prefix_len > tail_start) ? (prefix_len - tail_start) : 0u;
    const uint32_t prefix_items = is_sp ? (sel_items + tail_len) : prefix_len;

    G_CPTR(uint32_t) blk_tbl = reinterpret_cast<G_CPTR(uint32_t)>(args.block_table_va);
    G_CPTR(uint8_t) kv_pool_bytes = reinterpret_cast<G_CPTR(uint8_t)>(args.kv_pool_va);

    for (uint32_t g_base = 0u; g_base < gqa_ratio; g_base += 8u) {
        const uint32_t g = g_base + wave;
        const uint32_t h = kh * gqa_ratio + g;
        if (g >= gqa_ratio || h >= args.num_q_heads) continue;

        const uint64_t q_off = (static_cast<uint64_t>(t) * args.num_q_heads + h) * 256u;
        const uint4 q4 = reinterpret_cast<G_CPTR(uint4)>(
            reinterpret_cast<G_CPTR(uint16_t)>(args.q_va) + q_off)[lane];

        float m_i_log2 = -1.0e30f;
        float l_i = 0.0f;
        float acc[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};

        for (uint32_t idx = 0u; idx < prefix_items; ++idx) {
            uint32_t kp = idx;
            if (is_sp) {
                if (idx < sel_items) {
                    const uint32_t si = idx / R;
                    const uint32_t ri = idx - si * R;
                    kp = sb[si] * R + ri;
                    if (kp >= prefix_len) continue;
                } else {
                    kp = tail_start + (idx - sel_items);
                }
            }
            hix2_qwen4_qsa_attend_pos_w32<true, false>(
                kp, kh, lane, args.block_size, blk16, is_fp16, args.attn_scale, q4,
                pool_recs, blk_tbl, kv_pool_bytes, m_i_log2, l_i, acc, args.kv_res_va);
        }

        for (uint32_t j = 0u; j < args.m_tokens; ++j) {
            if (((tree_mask >> j) & 1ull) == 0ull) continue;
            const uint32_t kp = prefix_len + j;
            if (kp >= args.seq_len_total) continue;
            hix2_qwen4_qsa_attend_pos_w32<true, false>(
                kp, kh, lane, args.block_size, blk16, is_fp16, args.attn_scale, q4,
                pool_recs, blk_tbl, kv_pool_bytes, m_i_log2, l_i, acc, args.kv_res_va);
        }

        const float inv_l = (l_i > 0.0f) ? __builtin_amdgcn_rcpf(l_i) : 0.0f;
        hix2_qwen4_qsa_gate_store_w32(args.gate_va, args.out_va, q_off, lane, inv_l, acc);
    }
}
