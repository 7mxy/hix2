#include "hix2_abi.h"
#include "hix2_common.h"
#include "hix2_qwen4.h"
#include "hix2_qsa_prefill.h"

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
    const uint64_t q_off = (static_cast<uint64_t>(t) * args.num_q_heads + h) * 256u;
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
    uint32_t lane) {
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
        return hix2_qwen4_qsa_qk_fp16_score_l2_w32(q4, k4, a.attn_scale);
    }
    const uint2 k8 = reinterpret_cast<G_CPTR(uint2)>(rec)[lane];
    const uint32_t k_meta = *reinterpret_cast<G_CPTR(uint32_t)>(
        rec + 256ull + static_cast<uint64_t>(lane >> 2) * 4ull);
    return hix2_qwen4_qsa_qk_i8_score_l2_w32(q4, k8, k_meta, a.attn_scale);
}

__device__ __forceinline__ bool hix2_qwen4_spotlight_key_selected(
    const Hix2Qwen4SpotlightArgs& a,
    uint32_t qi,
    uint32_t k_pos,
    uint32_t b_k,
    uint32_t r,
    uint32_t n_vis_tot) {
    const uint32_t p = a.q_pos_start + qi;
    const uint32_t n_vis_q = (p + 1u) / r;
    const uint32_t n_vis = (n_vis_q < n_vis_tot) ? n_vis_q : n_vis_tot;
    if (k_pos >= n_vis * r) return true;
    const uint32_t raw_cnt = reinterpret_cast<G_CPTR(uint32_t)>(a.sel_counts_va)[qi];
    const uint32_t n_sel = (raw_cnt < a.max_sel_blocks) ? raw_cnt : a.max_sel_blocks;
    G_CPTR(uint32_t) sb = reinterpret_cast<G_CPTR(uint32_t)>(a.sel_blocks_va) +
                           static_cast<uint64_t>(qi) * a.max_sel_blocks;
    for (uint32_t si = 0u; si < n_sel; ++si) {
        if (sb[si] == b_k) return true;
    }
    return false;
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
                push_score(hix2_qwen4_spotlight_eval_k(a, kp_base + ri, kvh, is_fp16, q4, lane));
            }
        }
        for (uint32_t kp = tail_start; kp < kv_len; ++kp) {
            push_score(hix2_qwen4_spotlight_eval_k(a, kp, kvh, is_fp16, q4, lane));
        }
    } else {
        for (uint32_t kp = 0u; kp < kv_len; ++kp) {
            push_score(hix2_qwen4_spotlight_eval_k(a, kp, kvh, is_fp16, q4, lane));
        }
    }

    if (lane == 0u) {
        reinterpret_cast<G_PTR(float)>(a.lse_l2_va)[
            static_cast<uint64_t>(qi) * a.num_q_heads + h] = m_l2 + log2f(fmaxf(l_i, 1.0e-30f));
    }
}

// Accumulate query->context attention mass into out_scores without atomics.
// Each CTA handles one context key kp = blockIdx.x.
// grid = (ctx_len, head_weights_va != 0 ? 1 : num_q_heads, 1), block = (32, 1, 1).
extern "C" __global__ __launch_bounds__(32)
void hix2_qwen4_spotlight_accum_f16(Hix2Qwen4SpotlightArgs a) {
    const uint32_t kp = blockIdx.x;
    const uint32_t lane = threadIdx.x;
    if (kp >= a.ctx_len || a.q_m == 0u || a.head_dim != 256u) return;

    const bool weighted = (a.head_weights_va != 0ull);
    const bool is_fp16 = (a.kv_mode == HIX2_KV_MODE_FP16);
    const uint32_t num_q = a.num_q_heads;
    const uint32_t num_kv = a.num_kv_heads;
    const uint32_t G = num_q / num_kv;
    const uint32_t k_pos = a.ctx_start + kp;
    const bool sparse_active = (a.use_sparse != 0u && a.sel_blocks_va != 0ull &&
                                a.sel_counts_va != 0ull && a.compress_ratio > 0u);
    const uint32_t r = (a.compress_ratio > 0u) ? a.compress_ratio : 1u;
    const uint32_t b_k = k_pos / r;
    const uint32_t n_vis_tot = a.seq_len_total / r;

    G_CPTR(float) lse = reinterpret_cast<G_CPTR(float)>(a.lse_l2_va);
    G_CPTR(float) head_w = reinterpret_cast<G_CPTR(float)>(a.head_weights_va);
    G_PTR(float) out_scores = reinterpret_cast<G_PTR(float)>(a.out_scores_va);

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

            for (uint32_t qi = 0u; qi < a.q_m; ++qi) {
                if (k_pos > (a.q_pos_start + qi)) continue;
                if (sparse_active && !hix2_qwen4_spotlight_key_selected(a, qi, k_pos, b_k, r, n_vis_tot)) {
                    continue;
                }
                const uint4 q4 = reinterpret_cast<G_CPTR(uint4)>(
                    a.q_va + (static_cast<uint64_t>(qi) * num_q + h) * 512ull)[lane];
                const float score_l2 = is_fp16
                    ? hix2_qwen4_qsa_qk_fp16_score_l2_w32(q4, kpack, a.attn_scale)
                    : hix2_qwen4_qsa_qk_i8_score_l2_w32(
                        q4, make_uint2(kpack.x, kpack.y), kpack.z, a.attn_scale);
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
