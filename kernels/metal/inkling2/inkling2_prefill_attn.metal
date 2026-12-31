// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the hix2 project
//
// HIX2-KIR-METAL: Apple Silicon Metal 4 / SIMD32 prefill attention kernels for Inkling-2.
// Mirrors kernels/hip/inkling2/inkling2_prefill_attn.hip using [[buffer(0)]] ABI structs:
// - hix2_prefill_kv_prep_paged
// - hix2_prefill_kv_state_commit
// - hix2_prefill_attn_tiled_{fp16,i8}
// - hix2_prefill_attn_l3_split_{fp16,i8}
// - hix2_prefill_attn_l3_combine

#include "hix2_inkling2_metal.h"

constant constexpr uint32_t kInk2HeadDim = 128u;
constant constexpr uint32_t kInk2DRel = 16u;
constant constexpr uint32_t kInk2TileBR = 16u;
constant constexpr uint32_t kInk2TileBC = 64u;
constant constexpr float kInk2AttnScale128 = 0.08838834764831845f;
constant constexpr float kInk2Log2e = 1.4426950408889634f;
constant constexpr float kInk2Ln2 = 0.6931471805599453f;
constant constexpr float kInk2NegInf = -1.0e30f;
constant constexpr float kInk2LiveThresh = -1.0e29f;

struct Hix2PrefillKvPrepArgs {
    uint64_t k_raw_va;
    uint64_t v_raw_va;
    uint64_t k_state_va;
    uint64_t v_state_va;
    uint64_t k_w_va;
    uint64_t v_w_va;
    uint64_t dyn_k_va;
    uint64_t dyn_v_va;
    uint64_t kv_pool_va;
    uint64_t block_table_va;
    uint32_t m_tokens;
    uint32_t num_kv_heads;
    uint32_t head_dim;
    uint32_t is_dynamic;
    uint32_t seq_pos_start;
    uint32_t window;
    uint32_t kv_mode;
    uint32_t block_size;
    float qk_clip;
    float rms_eps;
};

struct Hix2PrefillKvStateCommitArgs {
    uint64_t k_raw_va;
    uint64_t v_raw_va;
    uint64_t k_state_va;
    uint64_t v_state_va;
    uint32_t m_tokens;
    uint32_t num_kv_heads;
    uint32_t head_dim;
    uint32_t pad;
};

struct Hix2PrefillAttnArgs {
    uint64_t q_raw_va;
    uint64_t q_scale_va;
    uint64_t rel_raw_va;
    uint64_t rel_scale_va;
    uint64_t rel_proj_t_va;
    uint64_t sinks_va;
    uint64_t gate_raw_va;
    uint64_t kv_pool_va;
    uint64_t block_table_va;
    uint64_t out_va;
    uint32_t m_tokens;
    uint32_t seq_pos_start;
    uint32_t num_heads;
    uint32_t num_kv_heads;
    uint32_t head_dim;
    uint32_t d_rel;
    uint32_t rel_extent;
    uint32_t window;
    uint32_t kv_mode;
    uint32_t block_size;
    float qk_clip;
    float rel_clip;
    float log_alpha;
    float log_n_floor;
    uint32_t out_stride;
    uint32_t pad;
};

struct Hix2PrefillAttnSplitArgs {
    uint64_t q_raw_va;
    uint64_t q_scale_va;
    uint64_t rel_raw_va;
    uint64_t rel_scale_va;
    uint64_t rel_proj_t_va;
    uint64_t sinks_va;
    uint64_t gate_raw_va;
    uint64_t kv_pool_va;
    uint64_t block_table_va;
    uint64_t out_va;
    uint64_t split_o_va;
    uint64_t split_m_va;
    uint64_t split_l_va;
    uint32_t m_tokens;
    uint32_t seq_pos_start;
    uint32_t num_heads;
    uint32_t num_kv_heads;
    uint32_t head_dim;
    uint32_t d_rel;
    uint32_t rel_extent;
    uint32_t window;
    uint32_t kv_mode;
    uint32_t block_size;
    float qk_clip;
    float rel_clip;
    float log_alpha;
    float log_n_floor;
    uint32_t out_stride;
    uint32_t num_splits;
    uint32_t tiles_per_split;
    uint32_t pad;
};

struct Hix2PrefillAttnCombineArgs {
    uint64_t split_o_va;
    uint64_t split_m_va;
    uint64_t split_l_va;
    uint64_t sinks_va;
    uint64_t gate_raw_va;
    uint64_t out_va;
    uint32_t m_tokens;
    uint32_t num_heads;
    uint32_t head_dim;
    uint32_t num_splits;
    uint32_t out_stride;
    uint32_t pad;
};

// 1. Batched Paged KV Prep: grid=(nkv, m_tokens), block=(128)
kernel void hix2_prefill_kv_prep_paged(
    constant Hix2PrefillKvPrepArgs& args [[buffer(0)]],
    uint3 tg_id [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]]) {
    const uint32_t kvh = tg_id.x;
    const uint32_t m = tg_id.y;
    const uint32_t d = tid;
    if (kvh >= args.num_kv_heads || m >= args.m_tokens || d >= args.head_dim) return;

    threadgroup float sm_sq[4];
    const uint32_t wave = d >> 5;
    const uint32_t lane = d & 31u;
    const uint32_t nkv = args.num_kv_heads;
    const uint32_t D = args.head_dim;
    const uint32_t channels = nkv * D;
    const uint32_t ch = kvh * D + d;
    const uint32_t seq_pos = args.seq_pos_start + m;
    const uint32_t eff_pos = (args.window > 0u) ? (seq_pos & (args.window - 1u)) : seq_pos;
    device const uint32_t* blk_tbl = reinterpret_cast<device const uint32_t*>(args.block_table_va);
    const uint32_t phys_blk = blk_tbl[eff_pos / args.block_size];
    const uint32_t slot = eff_pos & (args.block_size - 1u);
    device uint8_t* kv_pool = reinterpret_cast<device uint8_t*>(args.kv_pool_va);

    for (uint32_t side = 0u; side < 2u; ++side) {
        device const uint16_t* raw_ptr = reinterpret_cast<device const uint16_t*>((side == 0u) ? args.k_raw_va : args.v_raw_va);
        device const float* st_ptr = reinterpret_cast<device const float*>((side == 0u) ? args.k_state_va : args.v_state_va);
        device const float* w_ptr = reinterpret_cast<device const float*>((side == 0u) ? args.k_w_va : args.v_w_va);
        device const float* dyn_ptr = reinterpret_cast<device const float*>((side == 0u) ? args.dyn_k_va : args.dyn_v_va);

        const float x0 = hix2_h_bits2f(raw_ptr[uint64_t(m) * channels + ch]);
        const float h1 = (seq_pos >= 1u) ? ((m >= 1u) ? hix2_h_bits2f(raw_ptr[uint64_t(m - 1u) * channels + ch]) : st_ptr[0u * channels + ch]) : 0.0f;
        const float h2 = (seq_pos >= 2u) ? ((m >= 2u) ? hix2_h_bits2f(raw_ptr[uint64_t(m - 2u) * channels + ch]) : st_ptr[uint64_t(1u - m) * channels + ch]) : 0.0f;
        const float h3 = (seq_pos >= 3u) ? ((m >= 3u) ? hix2_h_bits2f(raw_ptr[uint64_t(m - 3u) * channels + ch]) : st_ptr[uint64_t(2u - m) * channels + ch]) : 0.0f;

        const uint64_t d_off = uint64_t(m) * (nkv * 4u) + kvh * 4u;
        const float val = ink2_sconv4_eval(x0, h1, h2, h3, seq_pos, w_ptr, dyn_ptr, d_off, channels, ch, args.is_dynamic);
        const float tot_sq = hix2_metal::kir_metal_block_sum_f32<128>(val * val, d, sm_sq);
        const float mul = (side == 0u)
            ? fmin(1.0f, args.qk_clip / (sqrt(tot_sq) + 1.0e-6f))
            : rsqrt(tot_sq / float(D) + args.rms_eps);
        const float norm_val = val * mul;
        const uint64_t head_slot = ((uint64_t(phys_blk) * args.block_size + slot) * nkv + kvh) * 2u + side;
        if (args.kv_mode == HIX2_KV_MODE_FP16) {
            reinterpret_cast<device uint16_t*>(kv_pool)[head_slot * D + d] = hix2_f2h_bits(norm_val);
        } else {
            const uint32_t rec_bytes = D + 4u * (D >> 5);
            ink2_kv_quant_group32_write(norm_val, wave, lane, D, kv_pool + head_slot * rec_bytes);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
}

// 2. Commit final 3 raw tokens into k_state / v_state: grid=(nkv), block=(128)
kernel void hix2_prefill_kv_state_commit(
    constant Hix2PrefillKvStateCommitArgs& args [[buffer(0)]],
    uint3 tg_id [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]]) {
    const uint32_t kvh = tg_id.x;
    const uint32_t d = tid;
    const uint32_t M = args.m_tokens;
    if (kvh >= args.num_kv_heads || d >= args.head_dim || M == 0u) return;

    const uint32_t channels = args.num_kv_heads * args.head_dim;
    const uint32_t ch = kvh * args.head_dim + d;
    for (uint32_t side = 0u; side < 2u; ++side) {
        device const uint16_t* raw_ptr = reinterpret_cast<device const uint16_t*>((side == 0u) ? args.k_raw_va : args.v_raw_va);
        device float* st_ptr = reinterpret_cast<device float*>((side == 0u) ? args.k_state_va : args.v_state_va);
        const float n0 = hix2_h_bits2f(raw_ptr[uint64_t(M - 1u) * channels + ch]);
        const float n1 = (M >= 2u) ? hix2_h_bits2f(raw_ptr[uint64_t(M - 2u) * channels + ch]) : st_ptr[0u * channels + ch];
        const float n2 = (M >= 3u)
            ? hix2_h_bits2f(raw_ptr[uint64_t(M - 3u) * channels + ch])
            : ((M == 2u) ? st_ptr[0u * channels + ch] : st_ptr[1u * channels + ch]);
        st_ptr[0u * channels + ch] = n0;
        st_ptr[1u * channels + ch] = n1;
        st_ptr[2u * channels + ch] = n2;
    }
}

// 3. SIMD32 Tiled GQA=3 FlashAttention Prefill (BR=16, BC=64, 128 threads = 4 waves)
//    One wave per query row iteration (12 iterations covers 48 rows = 16 tokens * G=3).
//    Exact L2 clip + log_scaling + relative bias + attention sink + sigmoid gate.
template <bool IsFp16, bool IsSplit>
static inline void ink2_prefill_attn_impl(
    Hix2PrefillAttnSplitArgs args,
    uint3 tg_id,
    uint tid,
    threadgroup half* sQ,
    threadgroup half* sRel,
    threadgroup half* sKV) {
    constexpr uint32_t G = 3u;
    constexpr uint32_t ROWS = kInk2TileBR * G; // 48
    const uint32_t t_tile = tg_id.x;
    const uint32_t kvh = tg_id.y;
    const uint32_t split = IsSplit ? tg_id.z : 0u;
    const uint32_t i0 = t_tile * kInk2TileBR;
    if (kvh >= args.num_kv_heads || i0 >= args.m_tokens) return;

    const uint32_t ntok = min(kInk2TileBR, args.m_tokens - i0);
    const uint32_t active_rows = ntok * G;
    const uint32_t p_first = args.seq_pos_start + i0;
    const uint32_t p_last = p_first + ntok - 1u;
    const uint32_t win = args.window;
    const uint32_t lo_all = (win > 0u && p_first >= win) ? (p_first - win + 1u) : 0u;
    const uint32_t hi_all = p_last + 1u;
    const uint32_t t0 = lo_all / kInk2TileBC;
    const uint32_t t1 = (hi_all + kInk2TileBC - 1u) / kInk2TileBC;
    const uint32_t t_lo = IsSplit ? (t0 + split * args.tiles_per_split) : t0;
    const uint32_t t_hi = IsSplit ? min(t1, t_lo + args.tiles_per_split) : t1;
    const uint32_t nh = args.num_heads;
    const uint32_t nkv = args.num_kv_heads;

    if (IsSplit && t_lo >= t_hi) {
        if (tid < active_rows) {
            const uint32_t tq = tid / G;
            const uint32_t g = tid - tq * G;
            const uint64_t ml_idx = (uint64_t(split) * args.m_tokens + (i0 + tq)) * nh + (kvh * G + g);
            reinterpret_cast<device float*>(args.split_m_va)[ml_idx] = kInk2NegInf;
            reinterpret_cast<device float*>(args.split_l_va)[ml_idx] = 0.0f;
        }
        return;
    }

    // TG budget: sQ[48*128 half] = 12 KiB, sRel[48*16 half] = 1.5 KiB, sKV[32*128 half] = 8 KiB
    // Total = 21.5 KiB (< 32 KiB Metal limit).

    device const uint16_t* q_base = reinterpret_cast<device const uint16_t*>(args.q_raw_va);
    device const float* qs_base = reinterpret_cast<device const float*>(args.q_scale_va);
    device const uint16_t* r_base = reinterpret_cast<device const uint16_t*>(args.rel_raw_va);
    device const float* rs_base = reinterpret_cast<device const float*>(args.rel_scale_va);
    device const uint16_t* rel_proj = reinterpret_cast<device const uint16_t*>(args.rel_proj_t_va);
    device const uint32_t* blk_tbl = reinterpret_cast<device const uint32_t*>(args.block_table_va);
    device const uint8_t* kv_pool = reinterpret_cast<device const uint8_t*>(args.kv_pool_va);

    const uint32_t wave = tid >> 5;
    const uint32_t lane = tid & 31u;

    // 1. Load, scale, L2-clip, and log-scale Q[active_rows, 128] into sQ (1 wave per row, 4 elems/lane).
    for (uint32_t row = wave; row < active_rows; row += 4u) {
        const uint32_t tq = row / G;
        const uint32_t g = row - tq * G;
        const uint32_t tg = i0 + tq;
        const uint32_t pg = args.seq_pos_start + tg;
        const uint32_t hq = kvh * G + g;
        float x[4];
        float ss = 0.0f;
        for (uint32_t k = 0u; k < 4u; ++k) {
            const uint32_t d = lane * 4u + k;
            x[k] = hix2_h_bits2f(q_base[(uint64_t(tg) * nh + hq) * kInk2HeadDim + d]) * qs_base[hq * kInk2HeadDim + d];
            ss += x[k] * x[k];
        }
        ss = simd_sum(ss);
        const float f = fmin(1.0f, args.qk_clip / (sqrt(ss) + 1.0e-6f));
        const float tau = (win == 0u) ? (1.0f + args.log_alpha * log(fmax(float(pg + 1u) / args.log_n_floor, 1.0f))) : 1.0f;
        for (uint32_t k = 0u; k < 4u; ++k) {
            float y = hix2_round_f16_f(x[k] * f);
            if (win == 0u) y = hix2_round_f16_f(y * tau);
            sQ[row * kInk2HeadDim + lane * 4u + k] = half(y);
        }
    }

    // 2. Load, scale, L2-clip, and log-scale Rel[active_rows, 16] into sRel.
    for (uint32_t row = wave; row < active_rows; row += 4u) {
        const uint32_t tq = row / G;
        const uint32_t g = row - tq * G;
        const uint32_t tg = i0 + tq;
        const uint32_t pg = args.seq_pos_start + tg;
        const uint32_t hq = kvh * G + g;
        const float v = (lane < kInk2DRel)
            ? (hix2_h_bits2f(r_base[(uint64_t(tg) * nh + hq) * kInk2DRel + lane]) * rs_base[hq * kInk2DRel + lane])
            : 0.0f;
        const float ss = simd_sum(v * v);
        const float f = fmin(1.0f, args.rel_clip / (sqrt(ss) + 1.0e-6f));
        const float tau = (win == 0u) ? (1.0f + args.log_alpha * log(fmax(float(pg + 1u) / args.log_n_floor, 1.0f))) : 1.0f;
        if (lane < kInk2DRel) {
            float y = hix2_round_f16_f(v * f);
            if (win == 0u) y = hix2_round_f16_f(y * tau);
            sRel[row * kInk2DRel + lane] = half(y);
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // 3. Process 48 query rows as 12 rows/wave (4 lanes? No, 12 rows serial? Fast: 4 waves cooperate on K/V[32,128]).
    //    Each wave keeps 12 rows in registers? 12 * 4 = 48 floats/lane -> clean!
    constexpr uint32_t kRowsPerWave = ROWS / 4u; // 12
    float m_run[kRowsPerWave];
    float l_run[kRowsPerWave];
    float o_acc[kRowsPerWave][4];
    for (uint32_t ri = 0u; ri < kRowsPerWave; ++ri) {
        m_run[ri] = kInk2NegInf;
        l_run[ri] = 0.0f;
        o_acc[ri][0] = o_acc[ri][1] = o_acc[ri][2] = o_acc[ri][3] = 0.0f;
    }

    const uint32_t k_start = t_lo * kInk2TileBC;
    const uint32_t k_end = min(hi_all, t_hi * kInk2TileBC);
    const uint32_t win_mask = (win > 0u) ? (win - 1u) : 0xFFFFFFFFu;
    const uint32_t bs_mask = args.block_size - 1u;

    for (uint32_t n0 = k_start; n0 < k_end; n0 += 32u) {
        const uint32_t tile_len = min(32u, k_end - n0);
        // Load K[tile_len, 128] into sKV
        const uint32_t key_ld = tid >> 2; // 0..31
        const uint32_t grp_ld = tid & 3u; // 0..3
        const uint32_t kp_ld = n0 + key_ld;
        if (key_ld < tile_len) {
            const uint32_t eff = (win > 0u) ? (kp_ld & win_mask) : kp_ld;
            const uint32_t blk = blk_tbl[eff / args.block_size];
            const uint32_t sl = eff & bs_mask;
            const uint64_t k_slot = ((uint64_t(blk) * args.block_size + sl) * nkv + kvh) * 2u;
            if (IsFp16) {
                device const uint4* src = reinterpret_cast<device const uint4*>(kv_pool + k_slot * 256u + grp_ld * 64u);
                threadgroup uint4* dst = reinterpret_cast<threadgroup uint4*>(sKV + key_ld * 128u + grp_ld * 32u);
                for (uint32_t u = 0u; u < 4u; ++u) dst[u] = src[u];
            } else {
                device const uint8_t* rec = kv_pool + k_slot * HIX2_KV_INT8_HEAD_BYTES;
                for (uint32_t o = 0u; o < 4u; ++o) {
                    float vf[8];
                    ink2_unpack_kv_i8_u8(rec, grp_ld, o, vf);
                    for (uint32_t i = 0u; i < 8u; ++i) sKV[key_ld * 128u + grp_ld * 32u + o * 8u + i] = half(vf[i]);
                }
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        // Compute QK^T + rel_bias + online softmax per wave's 12 rows (1 key per lane!)
        const uint32_t kp_lane = n0 + lane;
        half p_row[kRowsPerWave];
        float alpha_row[kRowsPerWave];
        for (uint32_t ri = 0u; ri < kRowsPerWave; ++ri) {
            const uint32_t row = wave + ri * 4u;
            if (row >= active_rows) {
                p_row[ri] = half(0.0f);
                alpha_row[ri] = 1.0f;
                continue;
            }
            const uint32_t tq = row / G;
            const int pq = int(args.seq_pos_start + i0 + tq);
            const bool vis = (lane < tile_len) && (int(kp_lane) <= pq) && (win == 0u || int(kp_lane) > pq - int(win));
            float sl = kInk2NegInf;
            if (vis) {
                float dot_qk = 0.0f;
                threadgroup const half4* q4 = reinterpret_cast<threadgroup const half4*>(sQ + row * 128u);
                threadgroup const half4* k4 = reinterpret_cast<threadgroup const half4*>(sKV + lane * 128u);
                for (uint32_t c = 0u; c < 32u; ++c) {
                    const float4 qf = float4(q4[c]);
                    const float4 kf = float4(k4[c]);
                    dot_qk += dot(qf, kf);
                }
                const int dist = pq - int(kp_lane);
                float rb = 0.0f;
                if (dist >= 0 && dist < int(args.rel_extent)) {
                    threadgroup const half4* r4 = reinterpret_cast<threadgroup const half4*>(sRel + row * kInk2DRel);
                    device const uint4* rp = reinterpret_cast<device const uint4*>(rel_proj + uint64_t(dist) * kInk2DRel);
                    for (uint32_t c = 0u; c < 2u; ++c) {
                        const uint4 pv = rp[c];
                        const half2 p0 = as_type<half2>(pv.x), p1 = as_type<half2>(pv.y);
                        const half2 p2 = as_type<half2>(pv.z), p3 = as_type<half2>(pv.w);
                        rb += dot(float4(r4[c * 2u + 0u]), float4(float(p0.x), float(p0.y), float(p1.x), float(p1.y)));
                        rb += dot(float4(r4[c * 2u + 1u]), float4(float(p2.x), float(p2.y), float(p3.x), float(p3.y)));
                    }
                }
                sl = (dot_qk * kInk2AttnScale128 + rb) * kInk2Log2e;
            }
            const float m_new = fmax(m_run[ri], simd_max(sl));
            const bool live = (m_new > kInk2LiveThresh);
            const float alpha = live ? exp2(m_run[ri] - m_new) : 1.0f;
            const float pw = live ? exp2(sl - m_new) : 0.0f;
            l_run[ri] = fma(l_run[ri], alpha, simd_sum(pw));
            m_run[ri] = m_new;
            alpha_row[ri] = alpha;
            p_row[ri] = half(pw);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        // Load V[tile_len, 128] into sKV
        if (key_ld < tile_len) {
            const uint32_t eff = (win > 0u) ? (kp_ld & win_mask) : kp_ld;
            const uint32_t blk = blk_tbl[eff / args.block_size];
            const uint32_t sl = eff & bs_mask;
            const uint64_t v_slot = ((uint64_t(blk) * args.block_size + sl) * nkv + kvh) * 2u + 1u;
            if (IsFp16) {
                device const uint4* src = reinterpret_cast<device const uint4*>(kv_pool + v_slot * 256u + grp_ld * 64u);
                threadgroup uint4* dst = reinterpret_cast<threadgroup uint4*>(sKV + key_ld * 128u + grp_ld * 32u);
                for (uint32_t u = 0u; u < 4u; ++u) dst[u] = src[u];
            } else {
                device const uint8_t* rec = kv_pool + v_slot * HIX2_KV_INT8_HEAD_BYTES;
                for (uint32_t o = 0u; o < 4u; ++o) {
                    float vf[8];
                    ink2_unpack_kv_i8_u8(rec, grp_ld, o, vf);
                    for (uint32_t i = 0u; i < 8u; ++i) sKV[key_ld * 128u + grp_ld * 32u + o * 8u + i] = half(vf[i]);
                }
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        // Accumulate PV: each lane owns 4 dims (lane*4 + 0..3) across all 32 keys.
        for (uint32_t ri = 0u; ri < kRowsPerWave; ++ri) {
            const uint32_t row = wave + ri * 4u;
            if (row >= active_rows) continue;
            const float al = alpha_row[ri];
            o_acc[ri][0] *= al; o_acc[ri][1] *= al; o_acc[ri][2] *= al; o_acc[ri][3] *= al;
            const float pw = float(p_row[ri]);
            for (uint32_t k = 0u; k < tile_len; ++k) {
                const float pk = simd_shuffle(pw, ushort(k));
                const float4 vf = float4(*reinterpret_cast<threadgroup const half4*>(sKV + k * 128u + lane * 4u));
                o_acc[ri][0] += pk * vf.x;
                o_acc[ri][1] += pk * vf.y;
                o_acc[ri][2] += pk * vf.z;
                o_acc[ri][3] += pk * vf.w;
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    // Store outputs
    device const float* sinks = reinterpret_cast<device const float*>(args.sinks_va);
    device const uint16_t* gate_base = reinterpret_cast<device const uint16_t*>(args.gate_raw_va);
    device uint16_t* out_base = reinterpret_cast<device uint16_t*>(args.out_va);
    const uint64_t tok_stride = uint64_t(args.m_tokens) * nh;

    for (uint32_t ri = 0u; ri < kRowsPerWave; ++ri) {
        const uint32_t row = wave + ri * 4u;
        if (row >= active_rows) continue;
        const uint32_t tq = row / G;
        const uint32_t g = row - tq * G;
        const uint32_t tg = i0 + tq;
        const uint32_t hq = kvh * G + g;
        if (IsSplit) {
            const uint64_t ml_idx = uint64_t(split) * tok_stride + uint64_t(tg) * nh + hq;
            if (lane == 0u) {
                reinterpret_cast<device float*>(args.split_m_va)[ml_idx] = (m_run[ri] <= kInk2LiveThresh) ? kInk2NegInf : (m_run[ri] * kInk2Ln2);
                reinterpret_cast<device float*>(args.split_l_va)[ml_idx] = l_run[ri];
            }
            device float4* dst = reinterpret_cast<device float4*>(reinterpret_cast<device float*>(args.split_o_va) + ml_idx * kInk2HeadDim);
            dst[lane] = float4(o_acc[ri][0], o_acc[ri][1], o_acc[ri][2], o_acc[ri][3]);
        } else {
            const float sink = sinks[uint64_t(tg) * nh + hq];
            const float m = (m_run[ri] <= kInk2LiveThresh) ? kInk2NegInf : (m_run[ri] * kInk2Ln2);
            const float mg = fmax(m, sink);
            const float w = (m <= kInk2LiveThresh) ? 0.0f : exp(m - mg);
            const float f = w / (l_run[ri] * w + exp(sink - mg));
            const uint64_t goff = (uint64_t(tg) * nh + hq) * kInk2HeadDim + lane * 4u;
            const uint64_t ooff = uint64_t(tg) * args.out_stride + hq * kInk2HeadDim + lane * 4u;
            for (uint32_t c = 0u; c < 4u; ++c) {
                const float gv = hix2_h_bits2f(gate_base[goff + c]);
                out_base[ooff + c] = hix2_f2h_bits((o_acc[ri][c] * f) * ink2_sigmoid_f32(gv));
            }
        }
    }
}

static inline Hix2PrefillAttnSplitArgs ink2_wrap_single(Hix2PrefillAttnArgs a) {
    Hix2PrefillAttnSplitArgs sa;
    sa.q_raw_va = a.q_raw_va; sa.q_scale_va = a.q_scale_va;
    sa.rel_raw_va = a.rel_raw_va; sa.rel_scale_va = a.rel_scale_va;
    sa.rel_proj_t_va = a.rel_proj_t_va; sa.sinks_va = a.sinks_va;
    sa.gate_raw_va = a.gate_raw_va; sa.kv_pool_va = a.kv_pool_va;
    sa.block_table_va = a.block_table_va; sa.out_va = a.out_va;
    sa.split_o_va = 0ull; sa.split_m_va = 0ull; sa.split_l_va = 0ull;
    sa.m_tokens = a.m_tokens; sa.seq_pos_start = a.seq_pos_start;
    sa.num_heads = a.num_heads; sa.num_kv_heads = a.num_kv_heads;
    sa.head_dim = a.head_dim; sa.d_rel = a.d_rel; sa.rel_extent = a.rel_extent;
    sa.window = a.window; sa.kv_mode = a.kv_mode; sa.block_size = a.block_size;
    sa.qk_clip = a.qk_clip; sa.rel_clip = a.rel_clip;
    sa.log_alpha = a.log_alpha; sa.log_n_floor = a.log_n_floor;
    sa.out_stride = a.out_stride; sa.num_splits = 1u; sa.tiles_per_split = 0u; sa.pad = 0u;
    return sa;
}

kernel void hix2_prefill_attn_tiled_fp16(
    constant Hix2PrefillAttnArgs& args [[buffer(0)]],
    uint3 tg_id [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]]) {
    threadgroup half sQ[48u * kInk2HeadDim];
    threadgroup half sRel[48u * kInk2DRel];
    threadgroup half sKV[32u * kInk2HeadDim];
    ink2_prefill_attn_impl<true, false>(ink2_wrap_single(args), tg_id, tid, sQ, sRel, sKV);
}

kernel void hix2_prefill_attn_tiled_i8(
    constant Hix2PrefillAttnArgs& args [[buffer(0)]],
    uint3 tg_id [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]]) {
    threadgroup half sQ[48u * kInk2HeadDim];
    threadgroup half sRel[48u * kInk2DRel];
    threadgroup half sKV[32u * kInk2HeadDim];
    ink2_prefill_attn_impl<false, false>(ink2_wrap_single(args), tg_id, tid, sQ, sRel, sKV);
}

kernel void hix2_prefill_attn_l3_split_fp16(
    constant Hix2PrefillAttnSplitArgs& args [[buffer(0)]],
    uint3 tg_id [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]]) {
    threadgroup half sQ[48u * kInk2HeadDim];
    threadgroup half sRel[48u * kInk2DRel];
    threadgroup half sKV[32u * kInk2HeadDim];
    ink2_prefill_attn_impl<true, true>(args, tg_id, tid, sQ, sRel, sKV);
}

kernel void hix2_prefill_attn_l3_split_i8(
    constant Hix2PrefillAttnSplitArgs& args [[buffer(0)]],
    uint3 tg_id [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]]) {
    threadgroup half sQ[48u * kInk2HeadDim];
    threadgroup half sRel[48u * kInk2DRel];
    threadgroup half sKV[32u * kInk2HeadDim];
    ink2_prefill_attn_impl<false, true>(args, tg_id, tid, sQ, sRel, sKV);
}

// 4. 1-Wave L3 Split-KV Combine: grid=(m_tokens, num_heads), block=(32)
kernel void hix2_prefill_attn_l3_combine(
    constant Hix2PrefillAttnCombineArgs& args [[buffer(0)]],
    uint3 tg_id [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]]) {
    const uint32_t tg = tg_id.x;
    const uint32_t hq = tg_id.y;
    const uint32_t lane = tid;
    if (tg >= args.m_tokens || hq >= args.num_heads || lane >= 32u) return;

    const uint32_t ns = args.num_splits;
    if (ns > 32u) return;
    device const float* split_m = reinterpret_cast<device const float*>(args.split_m_va);
    device const float* split_l = reinterpret_cast<device const float*>(args.split_l_va);
    device const float* split_o = reinterpret_cast<device const float*>(args.split_o_va);
    device const float* sinks = reinterpret_cast<device const float*>(args.sinks_va);
    device const uint2* gate_base = reinterpret_cast<device const uint2*>(args.gate_raw_va);
    device uint2* out_base = reinterpret_cast<device uint2*>(args.out_va);

    const uint64_t tok_stride = uint64_t(args.m_tokens) * args.num_heads;
    const uint64_t q_slot = uint64_t(tg) * args.num_heads + hq;
    float my_m = kInk2NegInf, my_l = 0.0f;
    if (lane < ns) {
        const uint64_t ml_idx = uint64_t(lane) * tok_stride + q_slot;
        my_m = split_m[ml_idx];
        my_l = split_l[ml_idx];
    }
    const float sink = sinks[q_slot];
    float m_tot = sink;
    for (uint32_t s = 0u; s < ns; ++s) {
        const float ms = simd_shuffle(my_m, ushort(s));
        const float ls = simd_shuffle(my_l, ushort(s));
        if (ls > 0.0f && ms > kInk2LiveThresh) m_tot = fmax(m_tot, ms);
    }
    float l_tot = exp(sink - m_tot);
    float4 o(0.0f);
    for (uint32_t s = 0u; s < ns; ++s) {
        const float ms = simd_shuffle(my_m, ushort(s));
        const float ls = simd_shuffle(my_l, ushort(s));
        if (ls <= 0.0f || ms <= kInk2LiveThresh) continue;
        const float w = exp2((ms - m_tot) * kInk2Log2e);
        l_tot += ls * w;
        const uint64_t ml_idx = uint64_t(s) * tok_stride + q_slot;
        o += w * (*reinterpret_cast<device const float4*>(split_o + ml_idx * kInk2HeadDim + lane * 4u));
    }
    const uint2 gr = gate_base[q_slot * 32u + lane];
    float g0, g1, g2, g3;
    hix2_unpack_h2_word(gr.x, g0, g1);
    hix2_unpack_h2_word(gr.y, g2, g3);
    const float inv_l = 1.0f / l_tot;
    const uint64_t out_slot = uint64_t(tg) * (args.out_stride >> 2) + hq * 32u + lane;
    out_base[out_slot] = uint2(
        hix2_pack_h2_bits((o.x * inv_l) * ink2_sigmoid_f32(g0), (o.y * inv_l) * ink2_sigmoid_f32(g1)),
        hix2_pack_h2_bits((o.z * inv_l) * ink2_sigmoid_f32(g2), (o.w * inv_l) * ink2_sigmoid_f32(g3)));
}
