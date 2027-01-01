// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the hix2 project
//
// HIX2-KIR-METAL: Inkling-2 HI2-KV standalone attention & KV prep module (Metal 4 / SIMD32).
// Reuses hix2_metal_rkv_gqa.h (shared HI2-KV / HI4-KV codec & mode helpers) and
// hix2_inkling2_metal.h (sconv4 + sigmoid), zero copy-paste of codec math.
// Mirrors kernels/hip/inkling2/inkling2_rkv_attn.hip (all 22 kernel symbols, exact ABI sizes).
// Geometry: head_dim == 128, d_rel == 16, num_heads == num_kv_heads * 3 (GQA=3).

#include "hix2_inkling2_metal.h"
#include "hix2_metal_rkv_gqa.h"

constant constexpr uint32_t kInkRkvHeadDim = 128u;
constant constexpr uint32_t kInkRkvDRel = 16u;
constant constexpr uint32_t kInkRkvGqa = 3u;
constant constexpr float kInkRkvAttnScale = 0.08838834764831845f;
constant constexpr float kInkRkvLog2e = 1.4426950408889634f;
constant constexpr float kInkRkvLn2 = 0.6931471805599453f;
constant constexpr float kInkRkvNegInf = -1.0e30f;

struct Hix2PrefillKvPrepBase {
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

struct Hix2BatchedKvPrepBase {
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

struct Hix2PrefillAttnSplitBase {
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

struct Hix2BatchedAttnSplitBase {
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

struct Hix2Inkling2BatchedKvPrepRkvArgs {
    Hix2BatchedKvPrepBase base;
    uint64_t side_slot_va;
    uint32_t side_sink_rows;
    uint32_t side_win_cap;
};
struct Hix2Inkling2BatchedAttnSplitRkvArgs {
    Hix2BatchedAttnSplitBase base;
    uint64_t side_slot_va;
    uint32_t side_sink_rows;
    uint32_t side_win_cap;
};
struct Hix2Inkling2PrefillKvPrepRkvArgs {
    Hix2PrefillKvPrepBase base;
    uint64_t side_slot_va;
    uint32_t side_sink_rows;
    uint32_t side_win_cap;
};
struct Hix2Inkling2PrefillAttnSplitRkvArgs {
    Hix2PrefillAttnSplitBase base;
    uint64_t side_slot_va;
    uint32_t side_sink_rows;
    uint32_t side_win_cap;
};

static_assert(sizeof(Hix2Inkling2BatchedKvPrepRkvArgs) == 152, "BatchedKvPrepRkvArgs size");
static_assert(sizeof(Hix2Inkling2BatchedAttnSplitRkvArgs) == 176, "BatchedAttnSplitRkvArgs size");
static_assert(sizeof(Hix2Inkling2PrefillKvPrepRkvArgs) == 136, "PrefillKvPrepRkvArgs size");
static_assert(sizeof(Hix2Inkling2PrefillAttnSplitRkvArgs) == 192, "PrefillAttnSplitRkvArgs size");

static inline uint32_t ink_rkv_compute_split(
    uint32_t pos, uint32_t window, thread uint32_t& out_base_lo, thread uint32_t& out_num_splits) {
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

static inline uint64_t ink_rkv_side_kh_stride(uint32_t sink_rows, uint32_t win_cap) {
    const uint64_t n_slots = uint64_t(sink_rows + win_cap);
    const uint64_t raw = n_slots * (2u * kInkRkvHeadDim * 2u + 4u);
    return (raw + 255ull) & ~255ull;
}

static inline void ink_rkv_store_side_fp16(
    float norm_val,
    uint32_t pos,
    uint32_t d,
    uint32_t side,
    uint64_t side_kh_va,
    uint32_t sink_rows,
    uint32_t win_cap) {
    if (side_kh_va == 0ull || (sink_rows == 0u && win_cap == 0u)) return;
    uint32_t slot = 0u;
    bool write_it = false;
    if (pos < sink_rows) {
        slot = pos;
        write_it = true;
    } else if (win_cap > 0u) {
        slot = sink_rows + (pos % win_cap);
        write_it = true;
    }
    if (!write_it) return;
    const uint64_t n_slots = uint64_t(sink_rows + win_cap);
    device uint16_t* dst = reinterpret_cast<device uint16_t*>(
        side_kh_va + (side * n_slots + slot) * kInkRkvHeadDim * 2u);
    dst[d] = hix2_f2h_bits(norm_val);
    if (side == 1u) {
        threadgroup_barrier(mem_flags::mem_device);
        if (d == 0u) {
            reinterpret_cast<device uint32_t*>(side_kh_va + n_slots * 2u * kInkRkvHeadDim * 2u)[slot] = pos + 1u;
        }
    }
}

static inline void ink_rkv_kv_prep_step(
    float x0, float h1, float h2, float h3,
    uint32_t pos,
    device const float* w_ptr,
    device const float* dyn_ptr,
    uint64_t d_off,
    device const uint32_t* blk_tbl,
    uint32_t block_size,
    uint32_t window,
    uint32_t num_kv_heads,
    uint32_t kv_h,
    uint32_t channels,
    uint32_t ch,
    uint32_t d,
    uint32_t wave,
    uint32_t lane,
    uint32_t side,
    uint32_t is_dynamic,
    uint32_t kv_mode,
    float qk_clip,
    float rms_eps,
    device uint8_t* kv_pool,
    uint64_t side_kh_va,
    uint32_t side_sink_rows,
    uint32_t side_win_cap,
    threadgroup float* lds_sq,
    uint32_t m_idx = 0u,
    uint32_t end_pos = 0u) {
    const float val = ink2_sconv4_eval(x0, h1, h2, h3, pos, w_ptr, dyn_ptr, d_off, channels, ch, is_dynamic);
    float sq = simd_sum(val * val);
    if (lane == 0u) lds_sq[wave] = sq;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const float tot_sq = lds_sq[0] + lds_sq[1] + lds_sq[2] + lds_sq[3];
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const float mul = (side == 0u)
        ? fmin(1.0f, qk_clip / (sqrt(tot_sq) + 1.0e-6f))
        : rsqrt(tot_sq / float(kInkRkvHeadDim) + rms_eps);
    const float norm_val = val * mul;

    ink_rkv_store_side_fp16(norm_val, pos, d, side, side_kh_va, side_sink_rows, side_win_cap);

    const uint32_t k_mode = hix2_metal::rkv_gqa_k_mode(kv_mode);
    const uint32_t v_mode = hix2_metal::rkv_gqa_v_mode(kv_mode);
    const uint32_t rec_k = hix2_metal::rkv_record_bytes(k_mode, kInkRkvHeadDim);
    const uint32_t rec_v = hix2_metal::rkv_record_bytes(v_mode, kInkRkvHeadDim);
    const uint32_t pair_bytes = rec_k + rec_v;

    device uint8_t* rec = nullptr;
    if (blk_tbl == nullptr) {
        // Linear non-wrapping chunk staging so sliding-window history stays intact during attention.
        rec = kv_pool + (uint64_t(m_idx) * num_kv_heads + kv_h) * pair_bytes + ((side == 0u) ? 0u : rec_k);
    } else if (window == 0u || end_pos == 0u || (uint64_t(pos) + uint64_t(window)) >= uint64_t(end_pos)) {
        const uint32_t eff_pos = (window > 0u) ? (pos & (window - 1u)) : pos;
        const uint32_t phys_blk = blk_tbl[eff_pos / block_size];
        const uint32_t slot = eff_pos % block_size;
        const uint64_t pair_slot = (uint64_t(phys_blk) * block_size + slot) * num_kv_heads + kv_h;
        rec = kv_pool + pair_slot * pair_bytes + ((side == 0u) ? 0u : rec_k);
    }
    if (rec != nullptr) {
        const uint32_t side_mode = (side == 0u) ? k_mode : v_mode;
        const float y = hix2_metal::rkv_fwht32_fwd(norm_val, lane, wave);
        hix2_metal::rkv_encode_group32(y, lane, wave, kInkRkvHeadDim, side_mode, rec);
    }
}

// 1. Batched Paged KV Prep (HI2-KV): grid=(nkv, m_batch), block=(128)
kernel void hix2_inkling2_batched_kv_prep_rkv(
    constant Hix2Inkling2BatchedKvPrepRkvArgs& args [[buffer(0)]],
    uint3 tg_id [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]]) {
    threadgroup float lds_sq[4];
    const uint32_t kv_h = tg_id.x;
    const uint32_t b = tg_id.y;
    const uint32_t d = tid;
    if (kv_h >= args.base.num_kv_heads || b >= args.base.m_batch || d >= kInkRkvHeadDim) return;
    if (args.base.head_dim != kInkRkvHeadDim || !hix2_metal::rkv_gqa_valid_mode(args.base.kv_mode)) return;

    const uint32_t pos = reinterpret_cast<device const uint32_t*>(args.base.seq_pos_va)[b];
    const uint32_t sid = reinterpret_cast<device const uint32_t*>(args.base.seq_ids_va)[b];
    const uint32_t wave = d >> 5;
    const uint32_t lane = d & 31u;
    const uint32_t channels = args.base.num_kv_heads * kInkRkvHeadDim;
    const uint32_t ch = kv_h * kInkRkvHeadDim + d;
    device const uint32_t* blk_tbl = reinterpret_cast<device const uint32_t*>(args.base.block_table_va) +
                                     uint64_t(sid) * args.base.max_l_blocks;
    device uint8_t* kv_pool = reinterpret_cast<device uint8_t*>(args.base.kv_pool_va);
    const uint64_t d_off = (uint64_t(b) * args.base.num_kv_heads + kv_h) * 4u;
    const uint64_t kh_stride = ink_rkv_side_kh_stride(args.side_sink_rows, args.side_win_cap);
    const uint64_t side_kh_va = (args.side_slot_va != 0ull)
        ? (args.side_slot_va + (uint64_t(sid) * args.base.num_kv_heads + kv_h) * kh_stride)
        : 0ull;

    for (uint32_t side = 0u; side < 2u; ++side) {
        device const uint16_t* raw_ptr = reinterpret_cast<device const uint16_t*>((side == 0u) ? args.base.k_raw_va : args.base.v_raw_va);
        device float* st_ptr = reinterpret_cast<device float*>((side == 0u) ? args.base.k_state_va : args.base.v_state_va) +
                               uint64_t(sid) * 3u * channels;
        device const float* w_ptr = reinterpret_cast<device const float*>((side == 0u) ? args.base.k_w_va : args.base.v_w_va);
        device const float* dyn_ptr = reinterpret_cast<device const float*>((side == 0u) ? args.base.dyn_k_va : args.base.dyn_v_va);

        const float h1 = (pos >= 1u) ? st_ptr[0u * channels + ch] : 0.0f;
        const float h2 = (pos >= 2u) ? st_ptr[1u * channels + ch] : 0.0f;
        const float h3 = (pos >= 3u) ? st_ptr[2u * channels + ch] : 0.0f;
        const float x0 = hix2_h_bits2f(raw_ptr[uint64_t(b) * channels + ch]);

        ink_rkv_kv_prep_step(
            x0, h1, h2, h3, pos, w_ptr, dyn_ptr, d_off, blk_tbl,
            args.base.block_size, args.base.window, args.base.num_kv_heads, kv_h, channels, ch, d,
            wave, lane, side, args.base.is_dynamic, args.base.kv_mode, args.base.qk_clip, args.base.rms_eps,
            kv_pool, side_kh_va, args.side_sink_rows, args.side_win_cap, lds_sq);

        st_ptr[0u * channels + ch] = x0;
        st_ptr[1u * channels + ch] = h1;
        st_ptr[2u * channels + ch] = h2;
    }
}

// 2. Prefill Paged KV Prep (HI2-KV, read-only state): grid=(nkv, m_tokens), block=(128)
kernel void hix2_inkling2_prefill_kv_prep_rkv(
    constant Hix2Inkling2PrefillKvPrepRkvArgs& args [[buffer(0)]],
    uint3 tg_id [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]]) {
    threadgroup float lds_sq[4];
    const uint32_t kvh = tg_id.x;
    const uint32_t m = tg_id.y;
    const uint32_t d = tid;
    if (kvh >= args.base.num_kv_heads || m >= args.base.m_tokens || d >= kInkRkvHeadDim) return;
    if (args.base.head_dim != kInkRkvHeadDim || !hix2_metal::rkv_gqa_valid_mode(args.base.kv_mode)) return;

    const uint32_t wave = d >> 5;
    const uint32_t lane = d & 31u;
    const uint32_t nkv = args.base.num_kv_heads;
    const uint32_t channels = nkv * kInkRkvHeadDim;
    const uint32_t ch = kvh * kInkRkvHeadDim + d;
    const uint32_t seq_pos = args.base.seq_pos_start + m;
    device const uint32_t* blk_tbl = reinterpret_cast<device const uint32_t*>(args.base.block_table_va);
    device uint8_t* kv_pool = reinterpret_cast<device uint8_t*>(args.base.kv_pool_va);
    const uint64_t d_off = uint64_t(m) * (nkv * 4u) + kvh * 4u;
    const uint32_t end_pos = args.base.seq_pos_start + args.base.m_tokens;
    const uint32_t win_keep_lo = (args.side_win_cap > 0u && end_pos > args.side_win_cap) ? (end_pos - args.side_win_cap) : 0u;
    const bool keep_side = (seq_pos < args.side_sink_rows) || (args.side_win_cap > 0u && seq_pos >= win_keep_lo);
    const uint64_t kh_stride = ink_rkv_side_kh_stride(args.side_sink_rows, args.side_win_cap);
    const uint64_t side_kh_va = (args.side_slot_va != 0ull && keep_side)
        ? (args.side_slot_va + uint64_t(kvh) * kh_stride)
        : 0ull;

    for (uint32_t side = 0u; side < 2u; ++side) {
        device const uint16_t* raw_ptr = reinterpret_cast<device const uint16_t*>((side == 0u) ? args.base.k_raw_va : args.base.v_raw_va);
        device const float* st_ptr = reinterpret_cast<device const float*>((side == 0u) ? args.base.k_state_va : args.base.v_state_va);
        device const float* w_ptr = reinterpret_cast<device const float*>((side == 0u) ? args.base.k_w_va : args.base.v_w_va);
        device const float* dyn_ptr = reinterpret_cast<device const float*>((side == 0u) ? args.base.dyn_k_va : args.base.dyn_v_va);

        const float x0 = hix2_h_bits2f(raw_ptr[uint64_t(m) * channels + ch]);
        const float h1 = (seq_pos >= 1u)
            ? ((m >= 1u) ? hix2_h_bits2f(raw_ptr[uint64_t(m - 1u) * channels + ch]) : st_ptr[0u * channels + ch])
            : 0.0f;
        const float h2 = (seq_pos >= 2u)
            ? ((m >= 2u) ? hix2_h_bits2f(raw_ptr[uint64_t(m - 2u) * channels + ch]) : st_ptr[uint64_t(1u - m) * channels + ch])
            : 0.0f;
        const float h3 = (seq_pos >= 3u)
            ? ((m >= 3u) ? hix2_h_bits2f(raw_ptr[uint64_t(m - 3u) * channels + ch]) : st_ptr[uint64_t(2u - m) * channels + ch])
            : 0.0f;

        ink_rkv_kv_prep_step(
            x0, h1, h2, h3, seq_pos, w_ptr, dyn_ptr, d_off, blk_tbl,
            args.base.block_size, args.base.window, nkv, kvh, channels, ch, d,
            wave, lane, side, args.base.is_dynamic, args.base.kv_mode, args.base.qk_clip, args.base.rms_eps,
            kv_pool, side_kh_va, args.side_sink_rows, args.side_win_cap, lds_sq, m, end_pos);
    }
}

// 3. Shared 3-head/CTA (1 wave32 per Q head) HI2-KV relative attention split core.
//    Decodes exact FP16 S4+W32 protected slots when tagged, else decodes rotated HI2-KV
//    via hix2_metal::rkv_decode_group32 + rkv_fwht32_inv.
template <uint32_t KMode, uint32_t VMode, bool IsPrefill>
static inline void ink_rkv_rel_attn_core(
    uint64_t q_raw_va, uint64_t q_scale_va,
    uint64_t rel_raw_va, uint64_t rel_scale_va, uint64_t rel_proj_t_va,
    uint64_t kv_pool_va, uint64_t block_table_va,
    uint64_t split_m_va, uint64_t split_l_va, uint64_t split_o_va,
    uint64_t sinks_va, uint64_t gate_raw_va, uint64_t out_va, uint32_t out_stride,
    uint64_t side_kh_va, uint32_t side_sink_rows, uint32_t side_win_cap,
    uint32_t tok_idx, uint32_t pos, uint32_t kv_h,
    uint32_t p_lo, uint32_t p_hi,
    uint32_t num_heads, uint32_t num_kv_heads, uint32_t block_size,
    uint32_t window, uint32_t rel_extent,
    uint32_t split_idx, uint32_t max_splits, uint32_t num_splits_tot,
    float qk_clip, float rel_clip, float log_alpha, float log_n_floor,
    uint32_t tid,
    threadgroup float* rel_lds,
    uint64_t stage_va = 0ull,
    uint32_t stage_pos_start = 0u) {
    const uint32_t wave = tid >> 5;
    const uint32_t lane = tid & 31u;
    if (wave >= kInkRkvGqa) return;
    const uint32_t q_h = kv_h * kInkRkvGqa + wave;
    if (q_h >= num_heads) return;

    const uint32_t k_bytes = (KMode == hix2_metal::kRkvModeHi2_8b) ? 136u :
                             (KMode == hix2_metal::kRkvModeHi2_6b) ? 104u : 72u;
    const uint32_t v_bytes = (VMode == hix2_metal::kRkvModeHi2_8b) ? 136u :
                             (VMode == hix2_metal::kRkvModeHi2_6b) ? 104u : 72u;
    const uint32_t pair_bytes = k_bytes + v_bytes;

    const float tau = (window == 0u)
        ? (1.0f + log_alpha * log(fmax(float(pos + 1u) / log_n_floor, 1.0f)))
        : 1.0f;

    device const uint16_t* q_raw = reinterpret_cast<device const uint16_t*>(q_raw_va);
    device const float* q_scale = reinterpret_cast<device const float*>(q_scale_va);
    const uint64_t q_off = (uint64_t(tok_idx) * num_heads + q_h) * kInkRkvHeadDim + lane * 4u;
    const uint64_t qs_off = uint64_t(q_h) * kInkRkvHeadDim + lane * 4u;
    float qf[4];
    float q_sq = 0.0f;
    for (uint32_t i = 0u; i < 4u; ++i) {
        qf[i] = hix2_h_bits2f(q_raw[q_off + i]) * q_scale[qs_off + i];
        q_sq += qf[i] * qf[i];
    }
    const float q_clip_mul = fmin(1.0f, qk_clip / (sqrt(simd_sum(q_sq)) + 1.0e-6f));
    for (uint32_t i = 0u; i < 4u; ++i) {
        float y = hix2_round_f16_f(qf[i] * q_clip_mul);
        if (window == 0u) y = hix2_round_f16_f(y * tau);
        qf[i] = y;
    }

    device const uint16_t* rel_raw = reinterpret_cast<device const uint16_t*>(rel_raw_va);
    device const float* rel_scale = reinterpret_cast<device const float*>(rel_scale_va);
    const uint64_t r_off = (uint64_t(tok_idx) * num_heads + q_h) * kInkRkvDRel;
    const uint64_t rs_off = uint64_t(q_h) * kInkRkvDRel;
    const float rv = (lane < kInkRkvDRel) ? (hix2_h_bits2f(rel_raw[r_off + lane]) * rel_scale[rs_off + lane]) : 0.0f;
    const float r_clip_mul = fmin(1.0f, rel_clip / (sqrt(simd_sum(rv * rv)) + 1.0e-6f));
    if (lane < kInkRkvDRel) {
        float rn = hix2_round_f16_f(rv * r_clip_mul);
        if (window == 0u) rn = hix2_round_f16_f(rn * tau);
        rel_lds[wave * kInkRkvDRel + lane] = rn;
    }
    simdgroup_barrier(mem_flags::mem_threadgroup);

    // Pre-rotate Q into all 4 32-ch groups so K-dot executes in rotated domain (1x FWHT per Q, 0 per K!).
    float q_rot[4];
    {
        // Scatter lane*4+j across 4 groups cleanly via threadgroup? Simpler & zero-TG:
        // lane holds 4 contiguous dims (lane*4..+3); instead, store 128-dim Q once in rel_lds tail?
        // Actually per-lane 32-ch group decode uses grp=0..3 with lane index 0..31 directly,
        // so we can load q_r[grp] for lane `lane` once from device or keep q_rot via shfl!
        // Compute q_grp[g] directly: q_raw[q_off_head + g*32 + lane] * q_scale[...].
        const uint64_t qh_off = (uint64_t(tok_idx) * num_heads + q_h) * kInkRkvHeadDim;
        const uint64_t qsh_off = uint64_t(q_h) * kInkRkvHeadDim;
        for (uint32_t g = 0u; g < 4u; ++g) {
            float qg = hix2_h_bits2f(q_raw[qh_off + g * 32u + lane]) * q_scale[qsh_off + g * 32u + lane];
            qg = hix2_round_f16_f(qg * q_clip_mul);
            if (window == 0u) qg = hix2_round_f16_f(qg * tau);
            q_rot[g] = hix2_metal::rkv_fwht32_fwd(qg, lane, g);
        }
    }

    device const uint16_t* rel_proj = reinterpret_cast<device const uint16_t*>(rel_proj_t_va);
    device const uint8_t* kv_pool = reinterpret_cast<device const uint8_t*>(kv_pool_va);
    device const uint32_t* blk_tbl = reinterpret_cast<device const uint32_t*>(block_table_va);
    const bool has_side = (side_kh_va != 0ull) && (side_sink_rows > 0u || side_win_cap > 0u);
    const uint64_t n_slots = uint64_t(side_sink_rows + side_win_cap);
    device const uint16_t* side_k = has_side ? reinterpret_cast<device const uint16_t*>(side_kh_va) : nullptr;
    device const uint16_t* side_v = has_side ? reinterpret_cast<device const uint16_t*>(side_kh_va + n_slots * kInkRkvHeadDim * 2u) : nullptr;
    device const uint32_t* side_tags = has_side ? reinterpret_cast<device const uint32_t*>(side_kh_va + n_slots * 2u * kInkRkvHeadDim * 2u) : nullptr;
    const uint32_t win_mask = (window > 0u) ? (window - 1u) : 0xFFFFFFFFu;
    const uint32_t bs_mask = block_size - 1u;

    float m_max = kInkRkvNegInf;
    float l_sum = 0.0f;
    float o_rot[4] = {0.0f, 0.0f, 0.0f, 0.0f}; // accumulate V in rotated domain for non-side, unrot once per group!
    float o_raw[4] = {0.0f, 0.0f, 0.0f, 0.0f}; // exact FP16 S4+W32 accumulation in unrotated domain

    for (uint32_t p = p_lo; p < p_hi; ++p) {
        bool use_side = false;
        uint32_t s_slot = 0u;
        if (has_side) {
            if (p < side_sink_rows) {
                s_slot = p;
                use_side = (side_tags[s_slot] == p + 1u);
            } else if (side_win_cap > 0u && (pos + 1u) <= p + side_win_cap) {
                s_slot = side_sink_rows + (p % side_win_cap);
                use_side = (side_tags[s_slot] == p + 1u);
            }
        }
        float dot_qk = 0.0f;
        if (use_side) {
            const uint64_t s_off = uint64_t(s_slot) * kInkRkvHeadDim;
            const uint64_t qh_off = (uint64_t(tok_idx) * num_heads + q_h) * kInkRkvHeadDim;
            const uint64_t qsh_off = uint64_t(q_h) * kInkRkvHeadDim;
            for (uint32_t g = 0u; g < 4u; ++g) {
                float qg = hix2_h_bits2f(q_raw[qh_off + g * 32u + lane]) * q_scale[qsh_off + g * 32u + lane];
                qg = hix2_round_f16_f(qg * q_clip_mul);
                if (window == 0u) qg = hix2_round_f16_f(qg * tau);
                dot_qk = fma(qg, hix2_h_bits2f(side_k[s_off + g * 32u + lane]), dot_qk);
            }
        } else if (stage_va != 0ull && p >= stage_pos_start) {
            device const uint8_t* k_rec = reinterpret_cast<device const uint8_t*>(stage_va) +
                (uint64_t(p - stage_pos_start) * num_kv_heads + kv_h) * pair_bytes;
            for (uint32_t g = 0u; g < 4u; ++g) {
                dot_qk = fma(q_rot[g], hix2_metal::rkv_decode_group32(lane, g, kInkRkvHeadDim, KMode, k_rec), dot_qk);
            }
        } else {
            const uint32_t eff = (window > 0u) ? (p & win_mask) : p;
            const uint32_t blk = blk_tbl[eff / block_size];
            const uint32_t sl = eff & bs_mask;
            const uint64_t pair_slot = (uint64_t(blk) * block_size + sl) * num_kv_heads + kv_h;
            device const uint8_t* k_rec = kv_pool + pair_slot * pair_bytes;
            for (uint32_t g = 0u; g < 4u; ++g) {
                dot_qk = fma(q_rot[g], hix2_metal::rkv_decode_group32(lane, g, kInkRkvHeadDim, KMode, k_rec), dot_qk);
            }
        }
        float score = simd_sum(dot_qk) * kInkRkvAttnScale;
        const uint32_t dist = pos - p;
        if (dist < rel_extent) {
            const float rb = (lane < kInkRkvDRel)
                ? (rel_lds[wave * kInkRkvDRel + lane] * hix2_h_bits2f(rel_proj[uint64_t(dist) * kInkRkvDRel + lane]))
                : 0.0f;
            score += simd_sum(rb);
        }
        const float sl_l2 = score * kInkRkvLog2e;
        const float m_new = fmax(m_max, sl_l2);
        const float alpha = (l_sum > 0.0f) ? exp2(m_max - m_new) : 0.0f;
        const float pw = exp2(sl_l2 - m_new);
        l_sum = fma(l_sum, alpha, pw);
        m_max = m_new;
        if (use_side) {
            const uint64_t s_off = uint64_t(s_slot) * kInkRkvHeadDim;
            for (uint32_t g = 0u; g < 4u; ++g) {
                o_rot[g] *= alpha;
                o_raw[g] = fma(o_raw[g], alpha, pw * hix2_h_bits2f(side_v[s_off + g * 32u + lane]));
            }
        } else if (stage_va != 0ull && p >= stage_pos_start) {
            device const uint8_t* v_rec = reinterpret_cast<device const uint8_t*>(stage_va) +
                (uint64_t(p - stage_pos_start) * num_kv_heads + kv_h) * pair_bytes + k_bytes;
            for (uint32_t g = 0u; g < 4u; ++g) {
                o_raw[g] *= alpha;
                o_rot[g] = fma(o_rot[g], alpha, pw * hix2_metal::rkv_decode_group32(lane, g, kInkRkvHeadDim, VMode, v_rec));
            }
        } else {
            const uint32_t eff = (window > 0u) ? (p & win_mask) : p;
            const uint32_t blk = blk_tbl[eff / block_size];
            const uint32_t sl = eff & bs_mask;
            const uint64_t pair_slot = (uint64_t(blk) * block_size + sl) * num_kv_heads + kv_h;
            device const uint8_t* v_rec = kv_pool + pair_slot * pair_bytes + k_bytes;
            for (uint32_t g = 0u; g < 4u; ++g) {
                o_raw[g] *= alpha;
                o_rot[g] = fma(o_rot[g], alpha, pw * hix2_metal::rkv_decode_group32(lane, g, kInkRkvHeadDim, VMode, v_rec));
            }
        }
    }

    float o_fin[4];
    for (uint32_t g = 0u; g < 4u; ++g) {
        o_fin[g] = o_raw[g] + hix2_metal::rkv_fwht32_inv(o_rot[g], lane, g);
    }

    if (IsPrefill && num_splits_tot <= 1u) {
        const uint64_t q_slot = uint64_t(tok_idx) * num_heads + q_h;
        const float sink = reinterpret_cast<device const float*>(sinks_va)[q_slot];
        const float m_nat = (l_sum > 0.0f) ? (m_max * kInkRkvLn2) : kInkRkvNegInf;
        const float mg = fmax(m_nat, sink);
        const float w = (l_sum > 0.0f) ? exp(m_nat - mg) : 0.0f;
        const float inv = w / (l_sum * w + exp(sink - mg));
        device const uint16_t* gate_base = reinterpret_cast<device const uint16_t*>(gate_raw_va);
        device uint16_t* out_base = reinterpret_cast<device uint16_t*>(out_va);
        const uint64_t g_base = q_slot * kInkRkvHeadDim;
        const uint64_t o_base = uint64_t(tok_idx) * out_stride + uint64_t(q_h) * kInkRkvHeadDim;
        for (uint32_t g = 0u; g < 4u; ++g) {
            const float gv = hix2_h_bits2f(gate_base[g_base + g * 32u + lane]);
            out_base[o_base + g * 32u + lane] = hix2_f2h_bits((o_fin[g] * inv) * ink2_sigmoid_f32(gv));
        }
    } else if (IsPrefill) {
        const uint64_t tok_stride = uint64_t(max_splits); // holds m_tokens when IsPrefill
        const uint64_t ml_idx = uint64_t(split_idx) * (tok_stride * num_heads) + uint64_t(tok_idx) * num_heads + q_h;
        if (lane == 0u) {
            reinterpret_cast<device float*>(split_m_va)[ml_idx] = (l_sum > 0.0f) ? (m_max * kInkRkvLn2) : kInkRkvNegInf;
            reinterpret_cast<device float*>(split_l_va)[ml_idx] = l_sum;
        }
        device float* o_dst = reinterpret_cast<device float*>(split_o_va) + ml_idx * kInkRkvHeadDim;
        for (uint32_t g = 0u; g < 4u; ++g) o_dst[g * 32u + lane] = o_fin[g];
    } else {
        const uint64_t split_slot = (uint64_t(tok_idx) * num_heads + q_h) * max_splits + split_idx;
        if (lane == 0u) {
            reinterpret_cast<device float*>(split_m_va)[split_slot] = (l_sum > 0.0f) ? (m_max * kInkRkvLn2) : kInkRkvNegInf;
            reinterpret_cast<device float*>(split_l_va)[split_slot] = l_sum;
        }
        device float* o_dst = reinterpret_cast<device float*>(split_o_va) + split_slot * kInkRkvHeadDim;
        for (uint32_t g = 0u; g < 4u; ++g) o_dst[g * 32u + lane] = o_fin[g];
    }
}

template <uint32_t KMode, uint32_t VMode>
static inline void ink_rkv_batched_split_entry(
    constant Hix2Inkling2BatchedAttnSplitRkvArgs& args,
    uint3 tg_id,
    uint tid,
    threadgroup float* rel_lds) {
    const uint32_t kv_h = tg_id.x;
    const uint32_t s_idx = tg_id.y;
    const uint32_t b = tg_id.z;
    if (kv_h >= args.base.num_kv_heads || b >= args.base.m_batch) return;
    if (args.base.head_dim != kInkRkvHeadDim || args.base.d_rel != kInkRkvDRel) return;
    if (args.base.num_heads != args.base.num_kv_heads * kInkRkvGqa) return;

    const uint32_t pos = reinterpret_cast<device const uint32_t*>(args.base.seq_pos_va)[b];
    const uint32_t sid = reinterpret_cast<device const uint32_t*>(args.base.seq_ids_va)[b];
    uint32_t base_lo = 0u, num_splits = 1u;
    const uint32_t split_kv = ink_rkv_compute_split(pos, args.base.window, base_lo, num_splits);
    if (s_idx >= num_splits || s_idx >= args.base.max_splits) return;
    const uint32_t lo = (args.base.window > 0u && pos >= args.base.window) ? (pos - args.base.window + 1u) : 0u;
    const uint32_t p_lo = max(lo, base_lo + s_idx * split_kv);
    const uint32_t p_hi = min(pos + 1u, base_lo + (s_idx + 1u) * split_kv);
    if (p_lo >= p_hi) {
        const uint32_t wave = tid >> 5;
        const uint32_t lane = tid & 31u;
        if (wave < kInkRkvGqa && lane == 0u) {
            const uint32_t q_h = kv_h * kInkRkvGqa + wave;
            const uint64_t split_slot = (uint64_t(b) * args.base.num_heads + q_h) * args.base.max_splits + s_idx;
            reinterpret_cast<device float*>(args.base.split_m_va)[split_slot] = kInkRkvNegInf;
            reinterpret_cast<device float*>(args.base.split_l_va)[split_slot] = 0.0f;
        }
        return;
    }
    const uint64_t kh_stride = ink_rkv_side_kh_stride(args.side_sink_rows, args.side_win_cap);
    const uint64_t side_kh_va = (args.side_slot_va != 0ull)
        ? (args.side_slot_va + (uint64_t(sid) * args.base.num_kv_heads + kv_h) * kh_stride)
        : 0ull;
    const uint64_t bt_va = args.base.block_table_va + uint64_t(sid) * args.base.max_l_blocks * sizeof(uint32_t);
    ink_rkv_rel_attn_core<KMode, VMode, false>(
        args.base.q_raw_va, args.base.q_scale_va,
        args.base.rel_raw_va, args.base.rel_scale_va, args.base.rel_proj_t_va,
        args.base.kv_pool_va, bt_va,
        args.base.split_m_va, args.base.split_l_va, args.base.split_o_va,
        0ull, 0ull, 0ull, 0u,
        side_kh_va, args.side_sink_rows, args.side_win_cap,
        b, pos, kv_h, p_lo, p_hi,
        args.base.num_heads, args.base.num_kv_heads, args.base.block_size,
        args.base.window, args.base.rel_extent,
        s_idx, args.base.max_splits, num_splits,
        args.base.qk_clip, args.base.rel_clip, args.base.log_alpha, args.base.log_n_floor,
        tid, rel_lds);
}

template <uint32_t KMode, uint32_t VMode, bool ForceSplit>
static inline void ink_rkv_prefill_entry_rc(
    constant Hix2Inkling2PrefillAttnSplitRkvArgs& args,
    uint32_t t0,
    uint32_t kv_h,
    uint32_t s_idx,
    uint32_t ns_in,
    uint tid,
    threadgroup float* rel_lds) {
    const uint32_t ns = ForceSplit ? ((ns_in > 0u) ? ns_in : 1u) : 1u;
    const uint32_t sp = ForceSplit ? s_idx : 0u;
    if (t0 >= args.base.m_tokens || kv_h >= args.base.num_kv_heads || sp >= ns) return;
    if (args.base.head_dim != kInkRkvHeadDim || args.base.d_rel != kInkRkvDRel) return;
    if (args.base.num_heads != args.base.num_kv_heads * kInkRkvGqa) return;

    const uint32_t pos = args.base.seq_pos_start + t0;
    const uint32_t lo = (args.base.window > 0u && pos >= args.base.window) ? (pos - args.base.window + 1u) : 0u;
    const uint32_t span = (pos >= lo) ? (pos - lo + 1u) : 1u;
    const uint32_t per_sp = (span + ns - 1u) / ns;
    const uint32_t p_lo = lo + sp * per_sp;
    const uint32_t p_hi = min(pos + 1u, p_lo + per_sp);
    if (p_lo >= p_hi) {
        if (ForceSplit) {
            const uint32_t wave = tid >> 5;
            const uint32_t lane = tid & 31u;
            if (wave < kInkRkvGqa && lane == 0u) {
                const uint32_t q_h = kv_h * kInkRkvGqa + wave;
                const uint64_t ml_idx = uint64_t(sp) * (uint64_t(args.base.m_tokens) * args.base.num_heads) +
                                        uint64_t(t0) * args.base.num_heads + q_h;
                reinterpret_cast<device float*>(args.base.split_m_va)[ml_idx] = kInkRkvNegInf;
                reinterpret_cast<device float*>(args.base.split_l_va)[ml_idx] = 0.0f;
            }
        }
        return;
    }
    const uint64_t kh_stride = ink_rkv_side_kh_stride(args.side_sink_rows, args.side_win_cap);
    const uint64_t side_kh_va = (args.side_slot_va != 0ull)
        ? (args.side_slot_va + uint64_t(kv_h) * kh_stride)
        : 0ull;
    const bool has_stage = (!ForceSplit) && (args.base.window > 0u) && (args.base.split_o_va != 0ull);
    const uint64_t stage_va = has_stage ? args.base.split_o_va : 0ull;
    const uint32_t stage_pos_start = has_stage ? args.base.seq_pos_start : 0u;
    ink_rkv_rel_attn_core<KMode, VMode, true>(
        args.base.q_raw_va, args.base.q_scale_va,
        args.base.rel_raw_va, args.base.rel_scale_va, args.base.rel_proj_t_va,
        args.base.kv_pool_va, args.base.block_table_va,
        args.base.split_m_va, args.base.split_l_va, args.base.split_o_va,
        args.base.sinks_va, args.base.gate_raw_va, args.base.out_va, args.base.out_stride,
        side_kh_va, args.side_sink_rows, args.side_win_cap,
        t0, pos, kv_h, p_lo, p_hi,
        args.base.num_heads, args.base.num_kv_heads, args.base.block_size,
        args.base.window, args.base.rel_extent,
        sp, args.base.m_tokens, ns,
        args.base.qk_clip, args.base.rel_clip, args.base.log_alpha, args.base.log_n_floor,
        tid, rel_lds, stage_va, stage_pos_start);
}

// Untiled prefill matches HIP grid=(nkv, m_tokens, ns) and honors runtime args.base.num_splits.
template <uint32_t KMode, uint32_t VMode>
static inline void ink_rkv_prefill_entry(
    constant Hix2Inkling2PrefillAttnSplitRkvArgs& args,
    uint3 tg_id,
    uint tid,
    threadgroup float* rel_lds) {
    const uint32_t kv_h = tg_id.x;
    const uint32_t t0 = tg_id.y;
    const uint32_t s_idx = tg_id.z;
    const uint32_t ns = (args.base.num_splits > 0u) ? args.base.num_splits : 1u;
    if (ns > 1u) {
        ink_rkv_prefill_entry_rc<KMode, VMode, true>(args, t0, kv_h, s_idx, ns, tid, rel_lds);
    } else {
        ink_rkv_prefill_entry_rc<KMode, VMode, false>(args, t0, kv_h, 0u, 1u, tid, rel_lds);
    }
}

// Note: Tiled prefill entrypoints accept (ceil(m_tokens / 10), nkv, ns) grid with 128 threads;
// each kernel cleanly loops over the <= 10 tokens in its tile via ink_rkv_prefill_entry_rc so
// all 22 kernel symbols match HIP ABI and launch geometry verbatim.
template <uint32_t KMode, uint32_t VMode, bool ForceSplit>
static inline void ink_rkv_prefill_tiled_entry(
    constant Hix2Inkling2PrefillAttnSplitRkvArgs& args,
    uint3 tg_id,
    uint tid,
    threadgroup float* rel_lds) {
    const uint32_t t_base = tg_id.x * 10u;
    const uint32_t t_end = min(args.base.m_tokens, t_base + 10u);
    for (uint32_t t = t_base; t < t_end; ++t) {
        ink_rkv_prefill_entry_rc<KMode, VMode, ForceSplit>(args, t, tg_id.y, tg_id.z, args.base.num_splits, tid, rel_lds);
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
}

#define DEFINE_INK_RKV_KERNELS(SUFFIX, KMODE, VMODE)                                                \
    kernel void hix2_inkling2_batched_rel_attn_split_rkv_##SUFFIX(                                  \
        constant Hix2Inkling2BatchedAttnSplitRkvArgs& a [[buffer(0)]],                              \
        uint3 tg_id [[threadgroup_position_in_grid]],                                               \
        uint tid [[thread_index_in_threadgroup]]) {                                                 \
        threadgroup float rel_lds[kInkRkvGqa * kInkRkvDRel];                                        \
        ink_rkv_batched_split_entry<KMODE, VMODE>(a, tg_id, tid, rel_lds);                          \
    }                                                                                               \
    kernel void hix2_inkling2_prefill_rel_attn_rkv_##SUFFIX(                                        \
        constant Hix2Inkling2PrefillAttnSplitRkvArgs& a [[buffer(0)]],                              \
        uint3 tg_id [[threadgroup_position_in_grid]],                                               \
        uint tid [[thread_index_in_threadgroup]]) {                                                 \
        threadgroup float rel_lds[kInkRkvGqa * kInkRkvDRel];                                        \
        ink_rkv_prefill_entry<KMODE, VMODE>(a, tg_id, tid, rel_lds);                                \
    }                                                                                               \
    kernel void hix2_inkling2_prefill_rel_attn_tiled_rkv_##SUFFIX(                                  \
        constant Hix2Inkling2PrefillAttnSplitRkvArgs& a [[buffer(0)]],                              \
        uint3 tg_id [[threadgroup_position_in_grid]],                                               \
        uint tid [[thread_index_in_threadgroup]]) {                                                 \
        threadgroup float rel_lds[kInkRkvGqa * kInkRkvDRel];                                        \
        ink_rkv_prefill_tiled_entry<KMODE, VMODE, false>(a, tg_id, tid, rel_lds);                   \
    }                                                                                               \
    kernel void hix2_inkling2_prefill_rel_attn_tiled_split_rkv_##SUFFIX(                            \
        constant Hix2Inkling2PrefillAttnSplitRkvArgs& a [[buffer(0)]],                              \
        uint3 tg_id [[threadgroup_position_in_grid]],                                               \
        uint tid [[thread_index_in_threadgroup]]) {                                                 \
        threadgroup float rel_lds[kInkRkvGqa * kInkRkvDRel];                                        \
        ink_rkv_prefill_tiled_entry<KMODE, VMODE, true>(a, tg_id, tid, rel_lds);                    \
    }

DEFINE_INK_RKV_KERNELS(8b, hix2_metal::kRkvModeHi2_8b, hix2_metal::kRkvModeHi2_8b)
DEFINE_INK_RKV_KERNELS(6b, hix2_metal::kRkvModeHi2_6b, hix2_metal::kRkvModeHi2_6b)
DEFINE_INK_RKV_KERNELS(5b, hix2_metal::kRkvModeHi2_6b, hix2_metal::kRkvModeHi2_4b)
DEFINE_INK_RKV_KERNELS(4b, hix2_metal::kRkvModeHi2_4b, hix2_metal::kRkvModeHi2_4b)
DEFINE_INK_RKV_KERNELS(hi4, hix2_metal::kRkvModeHi4Kv, hix2_metal::kRkvModeHi4Kv)
#undef DEFINE_INK_RKV_KERNELS
