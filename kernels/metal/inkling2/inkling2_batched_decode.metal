// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the hix2 project
//
// HIX2-KIR-METAL: Apple Silicon Metal 4 / SIMD32 batched decode kernels for Inkling-2.
// Mirrors kernels/hip/inkling2/inkling2_batched_decode.hip using [[buffer(0)]] ABI structs:
// - hix2_batched_kv_prep_paged
// - hix2_batched_rel_attn_split / hix2_batched_rel_attn_reduce
// - hix2_decode_l3_mq{4,8}_{fp16,i8}
// - hix2_batched_sconv_res / _attn_f32 / _f32
// - hix2_batched_moe_group / hix2_batched_moe_fwht_scale / hix2_batched_moe_accum_sconv_res

#include "hix2_inkling2_metal.h"
#include "hix2_metal_fwht.h"

constant constexpr uint32_t kInk2DecSkipEid = 0xFFFFFFFFu;
constant constexpr uint32_t kInk2DecDRel = 16u;
constant constexpr float kInk2DecLog2e = 1.4426950408889634f;
constant constexpr float kInk2DecScale128 = 0.08838834764831845f;

struct Hix2BatchedKvPrepArgs {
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
    uint64_t seq_pos_va;
    uint64_t seq_ids_va;
    uint32_t m_batch;
    uint32_t num_kv_heads;
    uint32_t head_dim;
    uint32_t is_dynamic;
    uint32_t window;
    uint32_t kv_mode;
    uint32_t block_size;
    uint32_t max_l_blocks;
    float qk_clip;
    float rms_eps;
};

struct Hix2BatchedAttnSplitArgs {
    uint64_t q_raw_va;
    uint64_t q_scale_va;
    uint64_t rel_raw_va;
    uint64_t rel_scale_va;
    uint64_t rel_proj_t_va;
    uint64_t kv_pool_va;
    uint64_t block_table_va;
    uint64_t seq_pos_va;
    uint64_t seq_ids_va;
    uint64_t split_m_va;
    uint64_t split_l_va;
    uint64_t split_o_va;
    uint32_t m_batch;
    uint32_t num_heads;
    uint32_t num_kv_heads;
    uint32_t head_dim;
    uint32_t d_rel;
    uint32_t rel_extent;
    uint32_t window;
    uint32_t kv_mode;
    uint32_t block_size;
    uint32_t max_l_blocks;
    uint32_t max_splits;
    uint32_t pad;
    float qk_clip;
    float rel_clip;
    float log_alpha;
    float log_n_floor;
};

struct Hix2DecodeL3MqSplitArgs {
    uint64_t q_raw_va;
    uint64_t q_scale_va;
    uint64_t rel_raw_va;
    uint64_t rel_scale_va;
    uint64_t rel_proj_t_va;
    uint64_t kv_pool_va;
    uint64_t block_table_va;
    uint64_t seq_pos_va;
    uint64_t seq_ids_va;
    uint64_t split_m_va;
    uint64_t split_l_va;
    uint64_t split_o_va;
    uint32_t m_queries;
    uint32_t num_heads;
    uint32_t num_kv_heads;
    uint32_t head_dim;
    uint32_t d_rel;
    uint32_t rel_extent;
    uint32_t window;
    uint32_t kv_mode;
    uint32_t block_size;
    uint32_t max_l_blocks;
    uint32_t max_splits;
    uint32_t num_splits;
    uint32_t split_kv;
    uint32_t base_lo;
    uint32_t shared_prefix_tokens;
    uint32_t pad;
    float qk_clip;
    float rel_clip;
    float log_alpha;
    float log_n_floor;
};

struct Hix2BatchedAttnReduceArgs {
    uint64_t split_m_va;
    uint64_t split_l_va;
    uint64_t split_o_va;
    uint64_t sinks_va;
    uint64_t gate_raw_va;
    uint64_t seq_pos_va;
    uint64_t out_va;
    uint32_t m_batch;
    uint32_t num_heads;
    uint32_t head_dim;
    uint32_t window;
    uint32_t max_splits;
    uint32_t override_num_splits;
};

struct Hix2BatchedSconvResArgs {
    uint64_t o_out_va;
    uint64_t attn_state_va;
    uint64_t conv_w_va;
    uint64_t hidden_va;
    uint64_t residual_va;
    uint64_t block_states_va;
    uint64_t seq_pos_va;
    uint64_t seq_ids_va;
    uint32_t m_batch;
    uint32_t hidden_size;
    uint32_t is_boundary;
    uint32_t n_blocks;
    uint32_t block_stride_elems;
    uint32_t pad;
};

struct Hix2BatchedMoeAccumSconvResArgs {
    uint64_t expert_outs_va;
    uint64_t router_wts_va;
    uint64_t mlp_state_va;
    uint64_t conv_w_va;
    uint64_t residual_va;
    uint64_t hidden_va;
    uint64_t seq_pos_va;
    uint64_t seq_ids_va;
    uint32_t m_batch;
    uint32_t hidden_size;
    uint32_t top_k;
    uint32_t pad;
};

static inline uint32_t ink2_compute_attn_split(uint32_t pos, uint32_t window, thread uint32_t& out_base_lo, thread uint32_t& out_num_splits) {
    const uint32_t lo = (window > 0u && pos >= window) ? (pos - window + 1u) : 0u;
    const uint32_t span = (pos >= lo) ? (pos - lo + 1u) : 1u;
    uint32_t sh = 4u;
    while (sh < 14u && span > (64u << sh)) ++sh;
    const uint32_t split_kv = 1u << sh;
    const uint32_t base_lo = (lo / split_kv) * split_kv;
    out_base_lo = base_lo;
    out_num_splits = (pos >= base_lo) ? ((pos - base_lo) / split_kv + 1u) : 1u;
    return split_kv;
}

static inline void ink2_rel_attn_split_wave(
    device const uint16_t* q_raw,
    device const float* q_scale,
    device const uint16_t* rel_raw,
    device const float* rel_scale,
    device const uint16_t* rel_proj,
    device const uint8_t* kv_pool,
    device const uint32_t* blk_tbl,
    device float* split_m,
    device float* split_l,
    device float* split_o,
    uint64_t split_slot,
    uint32_t tok_idx,
    uint32_t pos,
    uint32_t p_lo,
    uint32_t p_hi,
    uint32_t q_h,
    uint32_t num_heads,
    uint32_t num_kv_heads,
    uint32_t head_dim,
    uint32_t d_rel,
    uint32_t rel_extent,
    uint32_t window,
    uint32_t kv_mode,
    uint32_t block_size,
    float qk_clip,
    float rel_clip,
    float log_alpha,
    float log_n_floor,
    uint32_t lane,
    threadgroup float* rel_lds) {
    const bool is_fp16 = (kv_mode == HIX2_KV_MODE_FP16);
    const uint32_t kv_h = q_h / (num_heads / num_kv_heads);

    float q0, q1, q2, q3;
    const uint64_t q_off = (uint64_t(tok_idx) * num_heads + q_h) * head_dim + lane * 4u;
    const uint32_t qs_off = q_h * head_dim + lane * 4u;
    q0 = hix2_h_bits2f(q_raw[q_off + 0u]) * q_scale[qs_off + 0u];
    q1 = hix2_h_bits2f(q_raw[q_off + 1u]) * q_scale[qs_off + 1u];
    q2 = hix2_h_bits2f(q_raw[q_off + 2u]) * q_scale[qs_off + 2u];
    q3 = hix2_h_bits2f(q_raw[q_off + 3u]) * q_scale[qs_off + 3u];
    const float q_ss = simd_sum(q0 * q0 + q1 * q1 + q2 * q2 + q3 * q3);
    const float q_f = fmin(1.0f, qk_clip / (sqrt(q_ss) + 1.0e-6f));
    const float tau = (window == 0u) ? (1.0f + log_alpha * log(fmax(float(pos + 1u) / log_n_floor, 1.0f))) : 1.0f;
    q0 = hix2_round_f16_f(q0 * q_f);
    q1 = hix2_round_f16_f(q1 * q_f);
    q2 = hix2_round_f16_f(q2 * q_f);
    q3 = hix2_round_f16_f(q3 * q_f);
    if (window == 0u) {
        q0 = hix2_round_f16_f(q0 * tau);
        q1 = hix2_round_f16_f(q1 * tau);
        q2 = hix2_round_f16_f(q2 * tau);
        q3 = hix2_round_f16_f(q3 * tau);
    }

    float r_val = 0.0f;
    if (lane < d_rel) {
        const uint64_t r_off = (uint64_t(tok_idx) * num_heads + q_h) * d_rel + lane;
        r_val = hix2_h_bits2f(rel_raw[r_off]) * rel_scale[q_h * d_rel + lane];
    }
    const float r_ss = simd_sum(r_val * r_val);
    const float r_f = fmin(1.0f, rel_clip / (sqrt(r_ss) + 1.0e-6f));
    if (lane < d_rel) {
        float rn = hix2_round_f16_f(r_val * r_f);
        if (window == 0u) rn = hix2_round_f16_f(rn * tau);
        rel_lds[lane] = rn;
    }
    simdgroup_barrier(mem_flags::mem_threadgroup);

    float m_max = -INFINITY;
    float l_sum = 0.0f;
    float o0 = 0.0f, o1 = 0.0f, o2 = 0.0f, o3 = 0.0f;
    const uint32_t win_mask = (window > 0u) ? (window - 1u) : 0xFFFFFFFFu;
    const uint32_t bs_mask = block_size - 1u;

    for (uint32_t p = p_lo; p < p_hi; ++p) {
        const uint32_t eff = (window > 0u) ? (p & win_mask) : p;
        const uint32_t blk = blk_tbl[eff / block_size];
        const uint32_t sl = eff & bs_mask;
        const uint64_t k_slot = ((uint64_t(blk) * block_size + sl) * num_kv_heads + kv_h) * 2u;
        const float k0 = ink2_load_kv_elem_f32(kv_pool, k_slot, lane * 4u + 0u, is_fp16);
        const float k1 = ink2_load_kv_elem_f32(kv_pool, k_slot, lane * 4u + 1u, is_fp16);
        const float k2 = ink2_load_kv_elem_f32(kv_pool, k_slot, lane * 4u + 2u, is_fp16);
        const float k3 = ink2_load_kv_elem_f32(kv_pool, k_slot, lane * 4u + 3u, is_fp16);
        float score = simd_sum(q0 * k0 + q1 * k1 + q2 * k2 + q3 * k3) * kInk2DecScale128;

        const uint32_t dist = pos - p;
        if (dist < rel_extent) {
            const float rb = (lane < d_rel) ? (rel_lds[lane] * hix2_h_bits2f(rel_proj[uint64_t(dist) * d_rel + lane])) : 0.0f;
            score += simd_sum(rb);
        }

        const float new_m = fmax(m_max, score);
        const float alpha = (l_sum > 0.0f) ? exp2((m_max - new_m) * kInk2DecLog2e) : 0.0f;
        const float pv = exp2((score - new_m) * kInk2DecLog2e);
        l_sum = l_sum * alpha + pv;
        const uint64_t v_slot = k_slot + 1u;
        o0 = fma(o0, alpha, pv * ink2_load_kv_elem_f32(kv_pool, v_slot, lane * 4u + 0u, is_fp16));
        o1 = fma(o1, alpha, pv * ink2_load_kv_elem_f32(kv_pool, v_slot, lane * 4u + 1u, is_fp16));
        o2 = fma(o2, alpha, pv * ink2_load_kv_elem_f32(kv_pool, v_slot, lane * 4u + 2u, is_fp16));
        o3 = fma(o3, alpha, pv * ink2_load_kv_elem_f32(kv_pool, v_slot, lane * 4u + 3u, is_fp16));
        m_max = new_m;
    }

    if (lane == 0u) {
        split_m[split_slot] = m_max;
        split_l[split_slot] = l_sum;
    }
    const uint64_t out_base = split_slot * head_dim + lane * 4u;
    split_o[out_base + 0u] = o0;
    split_o[out_base + 1u] = o1;
    split_o[out_base + 2u] = o2;
    split_o[out_base + 3u] = o3;
}

// 1. Batched Paged KV Prep: grid=(nkv, m_batch), block=(128)
kernel void hix2_batched_kv_prep_paged(
    constant Hix2BatchedKvPrepArgs& args [[buffer(0)]],
    uint3 tg_id [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]]) {
    threadgroup float lds_sq[4];
    const uint32_t kv_h = tg_id.x;
    const uint32_t b = tg_id.y;
    const uint32_t d = tid;
    if (kv_h >= args.num_kv_heads || b >= args.m_batch || d >= args.head_dim) return;

    const uint32_t pos = reinterpret_cast<device const uint32_t*>(args.seq_pos_va)[b];
    const uint32_t sid = reinterpret_cast<device const uint32_t*>(args.seq_ids_va)[b];
    const uint32_t wave = d >> 5;
    const uint32_t lane = d & 31u;
    const uint32_t channels = args.num_kv_heads * args.head_dim;
    const uint32_t ch = kv_h * args.head_dim + d;
    device const uint32_t* blk_tbl = reinterpret_cast<device const uint32_t*>(args.block_table_va) + uint64_t(sid) * args.max_l_blocks;
    device uint8_t* kv_pool = reinterpret_cast<device uint8_t*>(args.kv_pool_va);
    const uint64_t d_off = (uint64_t(b) * args.num_kv_heads + kv_h) * 4u;

    for (uint32_t side = 0u; side < 2u; ++side) {
        device const uint16_t* raw_ptr = reinterpret_cast<device const uint16_t*>((side == 0u) ? args.k_raw_va : args.v_raw_va);
        device float* st_ptr = reinterpret_cast<device float*>((side == 0u) ? args.k_state_va : args.v_state_va) + uint64_t(sid) * 3u * channels;
        device const float* w_ptr = reinterpret_cast<device const float*>((side == 0u) ? args.k_w_va : args.v_w_va);
        device const float* dyn_ptr = reinterpret_cast<device const float*>((side == 0u) ? args.dyn_k_va : args.dyn_v_va);

        const float h1 = (pos >= 1u) ? st_ptr[0u * channels + ch] : 0.0f;
        const float h2 = (pos >= 2u) ? st_ptr[1u * channels + ch] : 0.0f;
        const float h3 = (pos >= 3u) ? st_ptr[2u * channels + ch] : 0.0f;
        const float x0 = hix2_h_bits2f(raw_ptr[uint64_t(b) * channels + ch]);
        const float val = ink2_sconv4_eval(x0, h1, h2, h3, pos, w_ptr, dyn_ptr, d_off, channels, ch, args.is_dynamic);
        const float tot_sq = hix2_metal::kir_metal_block_sum_f32<128>(val * val, d, lds_sq);
        const float mul = (side == 0u)
            ? fmin(1.0f, args.qk_clip / (sqrt(tot_sq) + 1.0e-6f))
            : rsqrt(tot_sq / float(args.head_dim) + args.rms_eps);
        const float norm_val = val * mul;
        const uint32_t eff_pos = (args.window > 0u) ? (pos & (args.window - 1u)) : pos;
        const uint32_t phys_blk = blk_tbl[eff_pos / args.block_size];
        const uint32_t slot = eff_pos % args.block_size;
        const uint64_t head_slot = ((uint64_t(phys_blk) * args.block_size + slot) * args.num_kv_heads + kv_h) * 2u + side;
        if (args.kv_mode == HIX2_KV_MODE_FP16) {
            reinterpret_cast<device uint16_t*>(kv_pool)[head_slot * args.head_dim + d] = hix2_f2h_bits(norm_val);
        } else {
            const uint32_t rec_bytes = args.head_dim + 4u * (args.head_dim >> 5);
            ink2_kv_quant_group32_write(norm_val, wave, lane, args.head_dim, kv_pool + head_slot * rec_bytes);
        }
        st_ptr[0u * channels + ch] = x0;
        st_ptr[1u * channels + ch] = h1;
        st_ptr[2u * channels + ch] = h2;
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
}

// 2. Batched Split-KV Paged Relative Attention: grid=(num_heads, max_splits_launch, m_batch), block=(32)
kernel void hix2_batched_rel_attn_split(
    constant Hix2BatchedAttnSplitArgs& args [[buffer(0)]],
    uint3 tg_id [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]]) {
    threadgroup float rel_lds[kInk2DecDRel];
    const uint32_t q_h = tg_id.x;
    const uint32_t s_idx = tg_id.y;
    const uint32_t b = tg_id.z;
    if (q_h >= args.num_heads || b >= args.m_batch) return;

    const uint32_t pos = reinterpret_cast<device const uint32_t*>(args.seq_pos_va)[b];
    const uint32_t sid = reinterpret_cast<device const uint32_t*>(args.seq_ids_va)[b];
    uint32_t base_lo = 0u, num_splits_b = 1u;
    const uint32_t split_kv = ink2_compute_attn_split(pos, args.window, base_lo, num_splits_b);
    if (s_idx >= num_splits_b) return;

    const uint32_t lo = (args.window > 0u && pos >= args.window) ? (pos - args.window + 1u) : 0u;
    const uint32_t chunk_lo = base_lo + s_idx * split_kv;
    const uint32_t p_lo = max(lo, chunk_lo);
    const uint32_t p_hi = min(pos + 1u, chunk_lo + split_kv);
    const uint64_t split_slot = (uint64_t(b) * args.num_heads + q_h) * args.max_splits + s_idx;

    ink2_rel_attn_split_wave(
        reinterpret_cast<device const uint16_t*>(args.q_raw_va),
        reinterpret_cast<device const float*>(args.q_scale_va),
        reinterpret_cast<device const uint16_t*>(args.rel_raw_va),
        reinterpret_cast<device const float*>(args.rel_scale_va),
        reinterpret_cast<device const uint16_t*>(args.rel_proj_t_va),
        reinterpret_cast<device const uint8_t*>(args.kv_pool_va),
        reinterpret_cast<device const uint32_t*>(args.block_table_va) + uint64_t(sid) * args.max_l_blocks,
        reinterpret_cast<device float*>(args.split_m_va),
        reinterpret_cast<device float*>(args.split_l_va),
        reinterpret_cast<device float*>(args.split_o_va),
        split_slot, b, pos, p_lo, p_hi,
        q_h, args.num_heads, args.num_kv_heads, args.head_dim, args.d_rel, args.rel_extent,
        args.window, args.kv_mode, args.block_size, args.qk_clip, args.rel_clip, args.log_alpha, args.log_n_floor,
        tid, rel_lds);
}

// 3. Batched Split-KV Reduce: grid=(num_heads, m_batch), block=(128)
kernel void hix2_batched_rel_attn_reduce(
    constant Hix2BatchedAttnReduceArgs& args [[buffer(0)]],
    uint3 tg_id [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]]) {
    const uint32_t q_h = tg_id.x;
    const uint32_t b = tg_id.y;
    const uint32_t d = tid;
    if (q_h >= args.num_heads || b >= args.m_batch || d >= args.head_dim) return;

    const uint32_t pos = reinterpret_cast<device const uint32_t*>(args.seq_pos_va)[b];
    uint32_t base_lo = 0u, num_splits_b = 1u;
    if (args.override_num_splits > 0u) num_splits_b = args.override_num_splits;
    else (void)ink2_compute_attn_split(pos, args.window, base_lo, num_splits_b);

    const uint64_t head_slot = uint64_t(b) * args.num_heads + q_h;
    device const float* split_m = reinterpret_cast<device const float*>(args.split_m_va);
    device const float* split_l = reinterpret_cast<device const float*>(args.split_l_va);
    device const float* split_o = reinterpret_cast<device const float*>(args.split_o_va);
    float m_tot = reinterpret_cast<device const float*>(args.sinks_va)[head_slot];
    float l_tot = 1.0f;
    float o_tot = 0.0f;
    for (uint32_t s = 0u; s < num_splits_b; ++s) {
        const uint64_t ss = head_slot * args.max_splits + s;
        const float l_s = split_l[ss];
        if (l_s <= 0.0f) continue;
        const float m_s = split_m[ss];
        const float new_m = fmax(m_tot, m_s);
        const float a_tot = exp2((m_tot - new_m) * kInk2DecLog2e);
        const float a_s = exp2((m_s - new_m) * kInk2DecLog2e);
        l_tot = l_tot * a_tot + l_s * a_s;
        o_tot = o_tot * a_tot + split_o[ss * args.head_dim + d] * a_s;
        m_tot = new_m;
    }
    const uint64_t out_idx = head_slot * args.head_dim + d;
    const float g = ink2_sigmoid_f32(hix2_h_bits2f(reinterpret_cast<device const uint16_t*>(args.gate_raw_va)[out_idx]));
    reinterpret_cast<device uint16_t*>(args.out_va)[out_idx] = hix2_f2h_bits((o_tot / l_tot) * g);
}

// 4. L3 Multi-Query Decode Split-KV (grid=(num_kv_heads, num_splits), block=(96 = 3 waves))
template <bool IsFp16, uint32_t MaxM>
static inline void ink2_decode_l3_mq_impl(
    constant Hix2DecodeL3MqSplitArgs& args,
    uint3 tg_id,
    uint tid,
    threadgroup float* rel_lds) {
    const uint32_t kv_h = tg_id.x;
    const uint32_t s_idx = tg_id.y;
    const uint32_t wave = tid >> 5;
    const uint32_t lane = tid & 31u;
    if (kv_h >= args.num_kv_heads || s_idx >= args.num_splits || wave >= 3u) return;
    const uint32_t gqa = args.num_heads / args.num_kv_heads;
    if (gqa != 3u) return;
    const uint32_t q_h = kv_h * 3u + wave;
    const uint32_t chunk_lo = args.base_lo + s_idx * args.split_kv;
    const uint32_t chunk_hi = chunk_lo + args.split_kv;
    const uint32_t m_cnt = min(args.m_queries, MaxM);
    const uint32_t kv_mode = IsFp16 ? HIX2_KV_MODE_FP16 : 1u;

    for (uint32_t b = 0u; b < m_cnt; ++b) {
        const uint32_t pos = reinterpret_cast<device const uint32_t*>(args.seq_pos_va)[b];
        const uint32_t sid = reinterpret_cast<device const uint32_t*>(args.seq_ids_va)[b];
        const uint32_t lo = (args.window > 0u && pos >= args.window) ? (pos - args.window + 1u) : 0u;
        const uint32_t p_lo = max(lo, chunk_lo);
        const uint32_t p_hi = min(pos + 1u, chunk_hi);
        const uint64_t split_slot = (uint64_t(b) * args.num_heads + q_h) * args.max_splits + s_idx;
        if (p_lo >= p_hi) {
            if (lane == 0u) {
                reinterpret_cast<device float*>(args.split_m_va)[split_slot] = -INFINITY;
                reinterpret_cast<device float*>(args.split_l_va)[split_slot] = 0.0f;
            }
            continue;
        }
        ink2_rel_attn_split_wave(
            reinterpret_cast<device const uint16_t*>(args.q_raw_va),
            reinterpret_cast<device const float*>(args.q_scale_va),
            reinterpret_cast<device const uint16_t*>(args.rel_raw_va),
            reinterpret_cast<device const float*>(args.rel_scale_va),
            reinterpret_cast<device const uint16_t*>(args.rel_proj_t_va),
            reinterpret_cast<device const uint8_t*>(args.kv_pool_va),
            reinterpret_cast<device const uint32_t*>(args.block_table_va) + uint64_t(sid) * args.max_l_blocks,
            reinterpret_cast<device float*>(args.split_m_va),
            reinterpret_cast<device float*>(args.split_l_va),
            reinterpret_cast<device float*>(args.split_o_va),
            split_slot, b, pos, p_lo, p_hi,
            q_h, args.num_heads, args.num_kv_heads, args.head_dim, args.d_rel, args.rel_extent,
            args.window, kv_mode, args.block_size, args.qk_clip, args.rel_clip, args.log_alpha, args.log_n_floor,
            lane, rel_lds + wave * kInk2DecDRel);
    }
}

kernel void hix2_decode_l3_mq4_fp16(
    constant Hix2DecodeL3MqSplitArgs& args [[buffer(0)]],
    uint3 tg_id [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]]) {
    threadgroup float rel_lds[3u * kInk2DecDRel];
    ink2_decode_l3_mq_impl<true, 4u>(args, tg_id, tid, rel_lds);
}

kernel void hix2_decode_l3_mq4_i8(
    constant Hix2DecodeL3MqSplitArgs& args [[buffer(0)]],
    uint3 tg_id [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]]) {
    threadgroup float rel_lds[3u * kInk2DecDRel];
    ink2_decode_l3_mq_impl<false, 4u>(args, tg_id, tid, rel_lds);
}

kernel void hix2_decode_l3_mq8_fp16(
    constant Hix2DecodeL3MqSplitArgs& args [[buffer(0)]],
    uint3 tg_id [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]]) {
    threadgroup float rel_lds[3u * kInk2DecDRel];
    ink2_decode_l3_mq_impl<true, 8u>(args, tg_id, tid, rel_lds);
}

kernel void hix2_decode_l3_mq8_i8(
    constant Hix2DecodeL3MqSplitArgs& args [[buffer(0)]],
    uint3 tg_id [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]]) {
    threadgroup float rel_lds[3u * kInk2DecDRel];
    ink2_decode_l3_mq_impl<false, 8u>(args, tg_id, tid, rel_lds);
}

// 5. Batched SConv + state commit + residual (Mode 0: f16 attn, Mode 1: f32 attn rounded f16, Mode 2: f32 mlp)
template <int Mode>
static inline void ink2_batched_sconv_res_impl(constant Hix2BatchedSconvResArgs& args, uint3 tg_id, uint tid) {
    const uint32_t c = tg_id.x * 256u + tid;
    const uint32_t b = tg_id.y;
    const uint32_t H = args.hidden_size;
    if (c >= H || b >= args.m_batch) return;

    const uint32_t pos = reinterpret_cast<device const uint32_t*>(args.seq_pos_va)[b];
    const uint32_t sid = reinterpret_cast<device const uint32_t*>(args.seq_ids_va)[b];
    float x0;
    if (Mode == 0) {
        x0 = hix2_h_bits2f(reinterpret_cast<device const uint16_t*>(args.o_out_va)[uint64_t(b) * H + c]);
    } else if (Mode == 1) {
        x0 = hix2_round_f16_f(reinterpret_cast<device const float*>(args.o_out_va)[uint64_t(b) * H + c]);
    } else {
        x0 = reinterpret_cast<device const float*>(args.o_out_va)[uint64_t(b) * H + c];
    }
    device float* st = reinterpret_cast<device float*>(args.attn_state_va) + uint64_t(sid) * 3u * H;
    device const float* cw = reinterpret_cast<device const float*>(args.conv_w_va) + uint64_t(c) * 4u;
    const float h1 = (pos >= 1u) ? st[0u * H + c] : 0.0f;
    const float h2 = (pos >= 2u) ? st[1u * H + c] : 0.0f;
    const float h3 = (pos >= 3u) ? st[2u * H + c] : 0.0f;
    const float p = (x0 * cw[3] + h1 * cw[2] + h2 * cw[1] + h3 * cw[0] + x0) * rsqrt(5.0f);
    st[0u * H + c] = x0;
    st[1u * H + c] = h1;
    st[2u * H + c] = h2;

    const uint64_t idx = uint64_t(b) * H + c;
    if (Mode == 2) {
        reinterpret_cast<device float*>(args.hidden_va)[idx] = reinterpret_cast<device const float*>(args.residual_va)[idx] + p;
    } else {
        const float hv = reinterpret_cast<device const float*>(args.hidden_va)[idx];
        device float* res = reinterpret_cast<device float*>(args.residual_va);
        if (args.is_boundary != 0u) {
            device float* bs = reinterpret_cast<device float*>(args.block_states_va) + uint64_t(args.n_blocks) * args.block_stride_elems;
            bs[idx] = hv;
            res[idx] = p;
        } else {
            res[idx] = hv + p;
        }
    }
}

kernel void hix2_batched_sconv_res(
    constant Hix2BatchedSconvResArgs& args [[buffer(0)]],
    uint3 tg_id [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]]) { ink2_batched_sconv_res_impl<0>(args, tg_id, tid); }

kernel void hix2_batched_sconv_res_attn_f32(
    constant Hix2BatchedSconvResArgs& args [[buffer(0)]],
    uint3 tg_id [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]]) { ink2_batched_sconv_res_impl<1>(args, tg_id, tid); }

kernel void hix2_batched_sconv_res_f32(
    constant Hix2BatchedSconvResArgs& args [[buffer(0)]],
    uint3 tg_id [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]]) { ink2_batched_sconv_res_impl<2>(args, tg_id, tid); }

// 6. Batched MoE Bucket Sort: grid=(1), block=(256)
kernel void hix2_batched_moe_group(
    constant Hix2BatchedMoeGroupArgs& args [[buffer(0)]],
    uint tid [[thread_index_in_threadgroup]]) {
    threadgroup uint32_t counts[128];
    threadgroup uint32_t cursors[128];
    if (tid != 0u) return;
    const uint32_t pairs = args.m_batch * args.top_k;
    const uint32_t emod = args.expert_mod;
    if (emod == 0u || emod > 128u) return;
    device const uint32_t* rids = reinterpret_cast<device const uint32_t*>(args.router_ids_va);
    device uint32_t* act_exps = reinterpret_cast<device uint32_t*>(args.active_experts_va);
    device uint32_t* offsets = reinterpret_cast<device uint32_t*>(args.expert_offsets_va);
    device uint32_t* exp_pairs = reinterpret_cast<device uint32_t*>(args.expert_pairs_va);
    device uint32_t* num_active = reinterpret_cast<device uint32_t*>(args.num_active_va);
    for (uint32_t e = 0u; e < emod; ++e) { counts[e] = 0u; cursors[e] = 0u; }
    for (uint32_t p = 0u; p < pairs; ++p) {
        const uint32_t raw = rids[p];
        if (raw == kInk2DecSkipEid) continue;
        counts[raw % emod] += 1u;
    }
    uint32_t na = 0u, cur = 0u;
    for (uint32_t e = 0u; e < emod; ++e) {
        if (counts[e] > 0u) {
            act_exps[na] = e;
            offsets[na] = cur;
            cursors[e] = cur;
            cur += counts[e];
            na += 1u;
        }
    }
    offsets[na] = cur;
    *num_active = na;
    for (uint32_t p = 0u; p < pairs; ++p) {
        const uint32_t raw = rids[p];
        if (raw == kInk2DecSkipEid) continue;
        exp_pairs[cursors[raw % emod]++] = p;
    }
}

// 7. Batched MoE FWHT-128 + Optional Softcapped SwiGLU: grid=(pairs), block=(256)
kernel void hix2_batched_moe_fwht_scale(
    constant Hix2BatchedMoeFwhtArgs& args [[buffer(0)]],
    uint3 tg_id [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]]) {
    const uint32_t p = tg_id.x;
    if (p >= args.pairs) return;
    const uint32_t wave = tid >> 5;
    const uint32_t lane = tid & 31u;
    const uint32_t rids_p = reinterpret_cast<device const uint32_t*>(args.router_ids_va)[p];
    if (rids_p == kInk2DecSkipEid) return;
    const uint32_t eid = rids_p % args.expert_mod;
    device const Hix2Hi2ExpertDesc* descs = reinterpret_cast<device const Hix2Hi2ExpertDesc*>(args.experts_desc_va);
    device const uint16_t* inv_cs = reinterpret_cast<device const uint16_t*>(descs[eid].inv_col_scale_va);
    device const uint16_t* x_ptr = reinterpret_cast<device const uint16_t*>(args.x_va);
    device uint16_t* y_ptr = reinterpret_cast<device uint16_t*>(args.y_rot_va) + uint64_t(p) * args.k_pad;
    const uint32_t src_tok = p / args.x_src_div;
    const uint32_t n_tiles = args.k_pad / 128u;

    for (uint32_t t = wave; t < n_tiles; t += 8u) {
        const uint32_t tile_col = t * 128u + lane * 4u;
        float v[4];
        for (uint32_t j = 0u; j < 4u; ++j) {
            const uint32_t c = tile_col + j;
            if (args.use_swiglu != 0u) {
                if (c >= args.act_off && c < args.act_off + args.k_len) {
                    const uint32_t c_loc = c - args.act_off;
                    const uint64_t base = uint64_t(p) * (2u * args.k_len);
                    const float g = hix2_h_bits2f(x_ptr[base + c_loc]);
                    const float u = hix2_h_bits2f(x_ptr[base + args.k_len + c_loc]);
                    float fv = hix2_round_f16_f((tanh(g / args.gate_cap) * args.gate_cap) * ink2_sigmoid_f32(g) * (tanh(u / args.up_cap) * args.up_cap));
                    if (inv_cs != nullptr) fv *= hix2_h_bits2f(inv_cs[c]);
                    const uint32_t sbit = ((HIX2_SEED_COL ^ (args.col_off + c)) * HIX2_HASH_MUL) & 0x80000000u;
                    v[j] = as_type<float>(as_type<uint32_t>(fv) ^ sbit);
                } else {
                    v[j] = 0.0f;
                }
            } else if (c < args.k_len) {
                float fv = hix2_h_bits2f(x_ptr[uint64_t(src_tok) * args.k_len + c]);
                if (inv_cs != nullptr) fv *= hix2_h_bits2f(inv_cs[c]);
                const uint32_t sbit = ((HIX2_SEED_COL ^ c) * HIX2_HASH_MUL) & 0x80000000u;
                v[j] = as_type<float>(as_type<uint32_t>(fv) ^ sbit);
            } else {
                v[j] = 0.0f;
            }
        }
        hix2_metal::kir_metal_fwht128_norm_reg(lane, v[0], v[1], v[2], v[3]);
        *reinterpret_cast<device uint2*>(y_ptr + tile_col) =
            uint2(hix2_pack_h2_bits(v[0], v[1]), hix2_pack_h2_bits(v[2], v[3]));
    }
}

// 8. Batched MoE Weighted Sum + post_mlp SConv + state commit + residual
kernel void hix2_batched_moe_accum_sconv_res(
    constant Hix2BatchedMoeAccumSconvResArgs& args [[buffer(0)]],
    uint3 tg_id [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]]) {
    const uint32_t c = tg_id.x * 256u + tid;
    const uint32_t b = tg_id.y;
    const uint32_t H = args.hidden_size;
    if (c >= H || b >= args.m_batch) return;

    const uint32_t pos = reinterpret_cast<device const uint32_t*>(args.seq_pos_va)[b];
    const uint32_t sid = reinterpret_cast<device const uint32_t*>(args.seq_ids_va)[b];
    device const uint16_t* eo = reinterpret_cast<device const uint16_t*>(args.expert_outs_va);
    device const float* wts = reinterpret_cast<device const float*>(args.router_wts_va);
    device float* mst = reinterpret_cast<device float*>(args.mlp_state_va) + uint64_t(sid) * 3u * H;
    device const float* cw = reinterpret_cast<device const float*>(args.conv_w_va) + uint64_t(c) * 4u;
    const uint64_t p_base = uint64_t(b) * args.top_k;
    float x0 = 0.0f;
    for (uint32_t k = 0u; k < args.top_k; ++k) x0 += wts[p_base + k] * hix2_h_bits2f(eo[(p_base + k) * H + c]);
    const float h1 = (pos >= 1u) ? mst[0u * H + c] : 0.0f;
    const float h2 = (pos >= 2u) ? mst[1u * H + c] : 0.0f;
    const float h3 = (pos >= 3u) ? mst[2u * H + c] : 0.0f;
    const float pm = (x0 * cw[3] + h1 * cw[2] + h2 * cw[1] + h3 * cw[0] + x0) * rsqrt(5.0f);
    mst[0u * H + c] = x0;
    mst[1u * H + c] = h1;
    mst[2u * H + c] = h2;
    const uint64_t idx = uint64_t(b) * H + c;
    reinterpret_cast<device float*>(args.hidden_va)[idx] = reinterpret_cast<device const float*>(args.residual_va)[idx] + pm;
}
