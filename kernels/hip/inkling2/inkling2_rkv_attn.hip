#include "hix2_abi.h"
#include "hix2_common.h"
#include "hix2_inkling2_attn.h"
#include "hix2_kir_math.h"
#include "hix2_kir_mma.h"
#include "hix2_kir_reduce.h"
#include "hix2_kir_rkv_gqa.h"

// Inkling-2 HI2-KV standalone attention & KV prep module (PR 5b).
// Reuses hix2_kir_rkv_gqa.h (shared D=128/256/512 GQA header) and hix2_kir_rkv.h (bit-exact encoder).
// Leaves Tier-2 inkling2_megakernel.hip, inkling2_batched_decode.hip, and inkling2_prefill_attn.hip untouched.
//
// Supported geometry: head_dim == 128, d_rel == 16, num_heads == num_kv_heads * 3 (GQA=3 across TP=1/2/4).
// All 5 HI2-KV tiers:
//   hi2-8b: K=136 B, V=136 B (pair = 272 B, -46.9% vs fp16, -5.6% vs int8_per32)
//   hi2-6b: K=104 B, V=104 B (pair = 208 B, -59.4% vs fp16)
//   hi2-5b: K=104 B, V= 72 B (pair = 176 B, -65.6% vs fp16, asymmetric K6/V4)
//   hi2-4b: K= 72 B, V= 72 B (pair = 144 B, -71.9% vs fp16)
//   hi4-kv: K= 72 B, V= 72 B (pair = 144 B, -71.9% vs fp16, exact Q8xK4 via 2x kir_dot8_i4 on RDNA2!)

static constexpr uint32_t kInkRkvHeadDim = 128u;
static constexpr uint32_t kInkRkvDRel = 16u;
static constexpr uint32_t kInkRkvGqa = 3u;
static constexpr uint32_t kInkRkvTileK = 8u;
static constexpr float kInkRkvLn2 = 0.6931471805599453f;
static constexpr float kInkRkvAttnScaleL2 = 0.08838834764831845f * hix2_kir::kLog2e;

__device__ __forceinline__ uint32_t ink_rkv_compute_split(
    uint32_t pos, uint32_t window, uint32_t* out_base_lo, uint32_t* out_num_splits) {
    const uint32_t lo = (window > 0u && pos >= window) ? (pos - window + 1u) : 0u;
    const uint32_t span = (pos >= lo) ? (pos - lo + 1u) : 1u;
    uint32_t sh = 4u;
    while (sh < 14u && span > (64u << sh)) {
        ++sh;
    }
    const uint32_t split_kv = 1u << sh;
    const uint32_t base_lo = (lo / split_kv) * split_kv;
    const uint32_t num_splits = (pos >= base_lo) ? ((pos - base_lo) / split_kv + 1u) : 1u;
    *out_base_lo = base_lo;
    *out_num_splits = num_splits;
    return split_kv;
}

__device__ __forceinline__ uint64_t ink_rkv_side_kh_stride(uint32_t sink_rows, uint32_t win_cap) {
    const uint64_t n_slots = static_cast<uint64_t>(sink_rows + win_cap);
    const uint64_t raw = n_slots * (2u * kInkRkvHeadDim * 2u + 4u);
    return (raw + 255ull) & ~255ull;
}

__device__ __forceinline__ void ink_rkv_store_side_fp16(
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
    const uint64_t n_slots = static_cast<uint64_t>(sink_rows + win_cap);
    G_PTR(uint16_t) dst = reinterpret_cast<G_PTR(uint16_t)>(
        side_kh_va + (side * n_slots + slot) * kInkRkvHeadDim * 2u);
    dst[d] = hix2_kir::f32_to_f16_bits_rn(norm_val);
    if (side == 1u) {
        __syncthreads();
        if (d == 0u) {
            reinterpret_cast<G_PTR(uint32_t)>(side_kh_va + n_slots * 2u * kInkRkvHeadDim * 2u)[slot] = pos + 1u;
        }
    }
}

__device__ __forceinline__ void ink_rkv_kv_prep_step(
    float x0, float h1, float h2, float h3,
    uint32_t pos,
    G_CPTR(float) w_ptr,
    G_CPTR(float) dyn_ptr,
    uint64_t d_off,
    G_CPTR(uint32_t) blk_tbl,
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
    G_PTR(uint8_t) kv_pool,
    uint64_t side_kh_va,
    uint32_t side_sink_rows,
    uint32_t side_win_cap,
    float* lds_sq) {
    const float val = hix2_inkling2_sconv4_eval(
        x0, h1, h2, h3, pos, w_ptr, dyn_ptr, d_off, channels, ch, is_dynamic);
    const float tot_sq = hix2_kir::block_sum_f32<128>(val * val, d, lds_sq);
    const float mul = (side == 0u)
        ? fminf(1.0f, qk_clip / (sqrtf(tot_sq) + 1.0e-6f))
        : rsqrtf(tot_sq / static_cast<float>(kInkRkvHeadDim) + rms_eps);
    const float norm_val = val * mul;

    ink_rkv_store_side_fp16(norm_val, pos, d, side, side_kh_va, side_sink_rows, side_win_cap);

    const uint32_t k_mode = hix2_kir::rkv_gqa_k_mode(kv_mode);
    const uint32_t v_mode = hix2_kir::rkv_gqa_v_mode(kv_mode);
    const uint32_t rec_k = hix2_kir::rkv_record_bytes(k_mode, kInkRkvHeadDim);
    const uint32_t rec_v = hix2_kir::rkv_record_bytes(v_mode, kInkRkvHeadDim);
    const uint32_t pair_bytes = rec_k + rec_v;

    const uint32_t eff_pos = (window > 0u) ? (pos & (window - 1u)) : pos;
    const uint32_t phys_blk = blk_tbl[eff_pos / block_size];
    const uint32_t slot = eff_pos % block_size;
    const uint64_t pair_slot = (static_cast<uint64_t>(phys_blk) * block_size + slot) * num_kv_heads + kv_h;
    G_PTR(uint8_t) rec = kv_pool + pair_slot * pair_bytes + ((side == 0u) ? 0u : rec_k);

    const uint32_t side_mode = (side == 0u) ? k_mode : v_mode;
    const float y = hix2_kir::rkv_fwht32_fwd(norm_val, lane, wave);
    hix2_kir::rkv_encode_group32(y, lane, wave, kInkRkvHeadDim, side_mode, rec);
}

// ---------------------------------------------------------------------------
// 1. Batched Paged KV Prep (HI2-KV): grid=(nkv, m_batch), block=(128)
// ---------------------------------------------------------------------------
extern "C" __global__ __launch_bounds__(128)
void hix2_inkling2_batched_kv_prep_rkv(Hix2Inkling2BatchedKvPrepRkvArgs args) {
    __shared__ float lds_sq[4];
    const uint32_t kv_h = static_cast<uint32_t>(blockIdx.x);
    const uint32_t b = static_cast<uint32_t>(blockIdx.y);
    const uint32_t d = static_cast<uint32_t>(threadIdx.x);
    if (kv_h >= args.base.num_kv_heads || b >= args.base.m_batch || d >= kInkRkvHeadDim) return;
    if (args.base.head_dim != kInkRkvHeadDim || !hix2_kir::rkv_gqa_valid_mode(args.base.kv_mode)) return;

    const uint32_t pos = reinterpret_cast<G_CPTR(uint32_t)>(args.base.seq_pos_va)[b];
    const uint32_t sid = reinterpret_cast<G_CPTR(uint32_t)>(args.base.seq_ids_va)[b];
    const uint32_t wave = d >> 5;
    const uint32_t lane = d & 31u;
    const uint32_t channels = args.base.num_kv_heads * kInkRkvHeadDim;
    const uint32_t ch = kv_h * kInkRkvHeadDim + d;
    G_CPTR(uint32_t) blk_tbl = reinterpret_cast<G_CPTR(uint32_t)>(args.base.block_table_va) +
                               static_cast<uint64_t>(sid) * args.base.max_l_blocks;
    G_PTR(uint8_t) kv_pool = reinterpret_cast<G_PTR(uint8_t)>(args.base.kv_pool_va);
    const uint64_t d_off = (static_cast<uint64_t>(b) * args.base.num_kv_heads + kv_h) * 4u;
    const uint64_t kh_stride = ink_rkv_side_kh_stride(args.side_sink_rows, args.side_win_cap);
    const uint64_t side_kh_va = (args.side_slot_va != 0ull)
        ? (args.side_slot_va + (static_cast<uint64_t>(sid) * args.base.num_kv_heads + kv_h) * kh_stride)
        : 0ull;

    #pragma nounroll
    for (uint32_t side = 0u; side < 2u; ++side) {
        G_CPTR(uint16_t) raw_ptr = reinterpret_cast<G_CPTR(uint16_t)>((side == 0u) ? args.base.k_raw_va : args.base.v_raw_va);
        G_PTR(float) st_ptr = reinterpret_cast<G_PTR(float)>((side == 0u) ? args.base.k_state_va : args.base.v_state_va) +
                              static_cast<uint64_t>(sid) * 3u * channels;
        G_CPTR(float) w_ptr = reinterpret_cast<G_CPTR(float)>((side == 0u) ? args.base.k_w_va : args.base.v_w_va);
        G_CPTR(float) dyn_ptr = reinterpret_cast<G_CPTR(float)>((side == 0u) ? args.base.dyn_k_va : args.base.dyn_v_va);

        const float h1 = (pos >= 1u) ? st_ptr[0u * channels + ch] : 0.0f;
        const float h2 = (pos >= 2u) ? st_ptr[1u * channels + ch] : 0.0f;
        const float h3 = (pos >= 3u) ? st_ptr[2u * channels + ch] : 0.0f;
        const float x0 = hix2_kir::f16_bits_to_f32(raw_ptr[static_cast<uint64_t>(b) * channels + ch]);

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

// ---------------------------------------------------------------------------
// 2. Prefill Paged KV Prep (HI2-KV, read-only state): grid=(nkv, m_tokens), block=(128)
// ---------------------------------------------------------------------------
extern "C" __global__ __launch_bounds__(128)
void hix2_inkling2_prefill_kv_prep_rkv(Hix2Inkling2PrefillKvPrepRkvArgs args) {
    __shared__ float lds_sq[4];
    const uint32_t kvh = static_cast<uint32_t>(blockIdx.x);
    const uint32_t m = static_cast<uint32_t>(blockIdx.y);
    const uint32_t d = static_cast<uint32_t>(threadIdx.x);
    if (kvh >= args.base.num_kv_heads || m >= args.base.m_tokens || d >= kInkRkvHeadDim) return;
    if (args.base.head_dim != kInkRkvHeadDim || !hix2_kir::rkv_gqa_valid_mode(args.base.kv_mode)) return;

    const uint32_t wave = d >> 5;
    const uint32_t lane = d & 31u;
    const uint32_t nkv = args.base.num_kv_heads;
    const uint32_t channels = nkv * kInkRkvHeadDim;
    const uint32_t ch = kvh * kInkRkvHeadDim + d;
    const uint32_t seq_pos = args.base.seq_pos_start + m;
    G_CPTR(uint32_t) blk_tbl = reinterpret_cast<G_CPTR(uint32_t)>(args.base.block_table_va);
    G_PTR(uint8_t) kv_pool = reinterpret_cast<G_PTR(uint8_t)>(args.base.kv_pool_va);
    const uint64_t d_off = static_cast<uint64_t>(m) * (nkv * 4u) + kvh * 4u;
    // For prefill, side_slot_va points to seq_idx's row base.
    // Only the latest win_cap tokens and first sink_rows need side-slot writes; guard tag overwrite by
    // only writing slots belonging to [0, sink_rows) or [max(seq_pos_start, end-win_cap), end).
    const uint32_t end_pos = args.base.seq_pos_start + args.base.m_tokens;
    const uint32_t win_keep_lo = (args.side_win_cap > 0u && end_pos > args.side_win_cap) ? (end_pos - args.side_win_cap) : 0u;
    const bool keep_side = (seq_pos < args.side_sink_rows) || (args.side_win_cap > 0u && seq_pos >= win_keep_lo);
    const uint64_t kh_stride = ink_rkv_side_kh_stride(args.side_sink_rows, args.side_win_cap);
    const uint64_t side_kh_va = (args.side_slot_va != 0ull && keep_side)
        ? (args.side_slot_va + static_cast<uint64_t>(kvh) * kh_stride)
        : 0ull;

    #pragma nounroll
    for (uint32_t side = 0u; side < 2u; ++side) {
        G_CPTR(uint16_t) raw_ptr = reinterpret_cast<G_CPTR(uint16_t)>((side == 0u) ? args.base.k_raw_va : args.base.v_raw_va);
        G_CPTR(float) st_ptr = reinterpret_cast<G_CPTR(float)>((side == 0u) ? args.base.k_state_va : args.base.v_state_va);
        G_CPTR(float) w_ptr = reinterpret_cast<G_CPTR(float)>((side == 0u) ? args.base.k_w_va : args.base.v_w_va);
        G_CPTR(float) dyn_ptr = reinterpret_cast<G_CPTR(float)>((side == 0u) ? args.base.dyn_k_va : args.base.dyn_v_va);

        const float x0 = hix2_kir::f16_bits_to_f32(raw_ptr[static_cast<uint64_t>(m) * channels + ch]);
        const float h1 = (seq_pos >= 1u)
            ? ((m >= 1u) ? hix2_kir::f16_bits_to_f32(raw_ptr[static_cast<uint64_t>(m - 1u) * channels + ch]) : st_ptr[0u * channels + ch])
            : 0.0f;
        const float h2 = (seq_pos >= 2u)
            ? ((m >= 2u) ? hix2_kir::f16_bits_to_f32(raw_ptr[static_cast<uint64_t>(m - 2u) * channels + ch]) : st_ptr[static_cast<uint64_t>(1u - m) * channels + ch])
            : 0.0f;
        const float h3 = (seq_pos >= 3u)
            ? ((m >= 3u) ? hix2_kir::f16_bits_to_f32(raw_ptr[static_cast<uint64_t>(m - 3u) * channels + ch]) : st_ptr[static_cast<uint64_t>(2u - m) * channels + ch])
            : 0.0f;

        ink_rkv_kv_prep_step(
            x0, h1, h2, h3, seq_pos, w_ptr, dyn_ptr, d_off, blk_tbl,
            args.base.block_size, args.base.window, nkv, kvh, channels, ch, d,
            wave, lane, side, args.base.is_dynamic, args.base.kv_mode, args.base.qk_clip, args.base.rms_eps,
            kv_pool, side_kh_va, args.side_sink_rows, args.side_win_cap, lds_sq);
    }
}

// ---------------------------------------------------------------------------
// 3. Shared 3-Head/CTA Double-Buffered Relative Attention Split Core (GQA=3, D=128)
//    1 Wave32 per query head (96 threads/CTA, 3x less HBM KV traffic vs 1-head/CTA).
//    Hoists exact-FP16 S4+W32 protected tokens into Phase 1 so Phase 2 is branchless.
//    Uses 2x hix2_kir::kir_dot8_i4 on RDNA2 (has_dot8_i4) for hi4-kv, sdot4 elsewhere.
// ---------------------------------------------------------------------------
template <uint32_t KBits, uint32_t VBits, bool UseHi4, bool IsPrefill>
__device__ __forceinline__ void ink_rkv_rel_attn_core(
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
    float qk_clip, float rel_clip, float log_alpha, float log_n_floor) {
    constexpr uint32_t kKBytes =
        (KBits == 8u) ? 136u : (KBits == 6u) ? 104u : 72u;
    constexpr uint32_t kVBytes =
        (VBits == 8u) ? 136u : (VBits == 6u) ? 104u : 72u;
    constexpr uint32_t kPairBytes = kKBytes + kVBytes;
    constexpr uint32_t kKStride = (kKBytes + 15u) & ~15u;
    constexpr uint32_t kVStride = (kVBytes + 15u) & ~15u;
    constexpr uint32_t kKRowU2 = kKBytes >> 3;
    constexpr uint32_t kVRowU2 = kVBytes >> 3;
    constexpr bool kUseDot8 = UseHi4 && hix2_kir::kTargetArch.has_dot8_i4;
    constexpr float kMidBiasK = 0.5f;
    constexpr float kPVBias = kUseDot8 ? -7.5f : -127.5f;

    __shared__ uint32_t rel_lds[kInkRkvGqa][kInkRkvDRel >> 1];
    __shared__ __align__(16) uint8_t s_k[2][kInkRkvTileK][kKStride];
    __shared__ __align__(16) uint8_t s_v[2][kInkRkvTileK][kVStride];

    const uint32_t tid = static_cast<uint32_t>(threadIdx.x);
    const uint32_t wave = tid >> 5;
    const uint32_t lane = tid & 31u;
    const uint32_t g = lane >> 3;
    const uint32_t tl = lane & 7u;
    const uint32_t q_h = kv_h * kInkRkvGqa + wave;
    const bool active = (wave < kInkRkvGqa) && (q_h < num_heads);

    const float tau = (window == 0u)
        ? (1.0f + log_alpha * logf(fmaxf(static_cast<float>(pos + 1u) / log_n_floor, 1.0f)))
        : 1.0f;

    float qf[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    if (active) {
        G_CPTR(uint16_t) q_raw = reinterpret_cast<G_CPTR(uint16_t)>(q_raw_va);
        G_CPTR(float) q_scale = reinterpret_cast<G_CPTR(float)>(q_scale_va);
        const uint64_t q_off = (static_cast<uint64_t>(tok_idx) * num_heads + q_h) * kInkRkvHeadDim + lane * 4u;
        const uint64_t qs_off = static_cast<uint64_t>(q_h) * kInkRkvHeadDim + lane * 4u;
        float q_sq = 0.0f;
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            qf[i] = hix2_kir::f16_bits_to_f32(q_raw[q_off + i]) * q_scale[qs_off + i];
            q_sq += qf[i] * qf[i];
        }
        const float q_clip_mul = fminf(1.0f, qk_clip / (sqrtf(hix2_kir::wave_sum_f32(q_sq)) + 1.0e-6f));
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            float y = hix2_round_f16_f(qf[i] * q_clip_mul);
            if (window == 0u) y = hix2_round_f16_f(y * tau);
            qf[i] = y;
        }

        G_CPTR(uint16_t) rel_raw = reinterpret_cast<G_CPTR(uint16_t)>(rel_raw_va);
        G_CPTR(float) rel_scale = reinterpret_cast<G_CPTR(float)>(rel_scale_va);
        const uint64_t r_off = (static_cast<uint64_t>(tok_idx) * num_heads + q_h) * kInkRkvDRel;
        const uint64_t rs_off = static_cast<uint64_t>(q_h) * kInkRkvDRel;
        const float rv = (lane < kInkRkvDRel)
            ? (hix2_kir::f16_bits_to_f32(rel_raw[r_off + lane]) * rel_scale[rs_off + lane])
            : 0.0f;
        const float r_clip_mul = fminf(1.0f, rel_clip / (sqrtf(hix2_kir::wave_sum_f32(rv * rv)) + 1.0e-6f));
        float rv_norm = (lane < kInkRkvDRel) ? hix2_round_f16_f(rv * r_clip_mul) : 0.0f;
        if (window == 0u && lane < kInkRkvDRel) rv_norm = hix2_round_f16_f(rv_norm * tau);
        const float rv_hi = hix2_kir::shfl_xor_f32<1>(rv_norm);
        if ((lane & 1u) == 0u && (lane >> 1) < (kInkRkvDRel >> 1)) {
            rel_lds[wave][lane >> 1] = hix2_kir::rkv_gqa_pack_h2(rv_norm, rv_hi);
        }
    }
    __syncthreads();

    G_CPTR(uint32_t) rel_proj_u32 = reinterpret_cast<G_CPTR(uint32_t)>(rel_proj_t_va);
    G_CPTR(uint8_t) kv_pool = reinterpret_cast<G_CPTR(uint8_t)>(kv_pool_va);
    G_CPTR(uint32_t) blk_tbl = reinterpret_cast<G_CPTR(uint32_t)>(block_table_va);
    const bool has_side = (side_kh_va != 0ull) && (side_sink_rows > 0u || side_win_cap > 0u);
    const uint64_t n_slots = static_cast<uint64_t>(side_sink_rows + side_win_cap);
    G_CPTR(uint16_t) side_k = has_side ? reinterpret_cast<G_CPTR(uint16_t)>(side_kh_va) : nullptr;
    G_CPTR(uint16_t) side_v = has_side ? reinterpret_cast<G_CPTR(uint16_t)>(side_kh_va + n_slots * kInkRkvHeadDim * 2u) : nullptr;
    G_CPTR(uint32_t) side_tags = has_side ? reinterpret_cast<G_CPTR(uint32_t)>(side_kh_va + n_slots * 2u * kInkRkvHeadDim * 2u) : nullptr;

    // Disjoint partition [p_lo, p_hi) = [p_lo, sink_hi) U [sink_hi, win_lo) U [win_lo, p_hi).
    uint32_t sink_hi = p_lo;
    uint32_t win_lo = p_hi;
    if (has_side) {
        const uint32_t s_end = (p_hi < side_sink_rows) ? p_hi : side_sink_rows;
        sink_hi = (s_end > p_lo) ? s_end : p_lo;
        const uint32_t w_raw = (side_win_cap > 0u)
            ? ((pos + 1u > side_win_cap) ? (pos + 1u - side_win_cap) : 0u)
            : p_hi;
        const uint32_t w_clamped = (w_raw < p_hi) ? w_raw : p_hi;
        win_lo = (w_clamped > sink_hi) ? w_clamped : sink_hi;
    }
    const uint32_t mid_lo = sink_hi;
    const uint32_t mid_hi = has_side ? win_lo : p_hi;

    auto rel_bias_l2 = [&](uint32_t kp) __attribute__((always_inline)) -> float {
        const uint32_t dist = pos - kp;
        if (dist >= rel_extent) return 0.0f;
        float rb = 0.0f;
        if (lane < (kInkRkvDRel >> 1)) {
            rb = hix2_kir::kir_dot2_f16(
                rel_lds[wave][lane],
                rel_proj_u32[static_cast<uint64_t>(dist) * (kInkRkvDRel >> 1) + lane],
                0.0f);
        }
        rb = hix2_dpp_add_step<1>(rb);
        rb = hix2_dpp_add_step<2>(rb);
        rb = hix2_dpp_add_step<4>(rb);
        return __builtin_bit_cast(float, __builtin_amdgcn_readfirstlane(__builtin_bit_cast(int, rb))) * hix2_kir::kLog2e;
    };

    float m_l2 = -1.0e30f;
    float l_sum = 0.0f;
    float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    float zp_acc = 0.0f;

    // Phase 1: Exact-FP16 protected sink + recent-window keys (with cold tag-mismatch fallback).
    if (active && has_side && (p_lo < sink_hi || win_lo < p_hi)) {
        const uint32_t qp_u0 = hix2_kir::rkv_gqa_pack_h2(qf[0], qf[1]);
        const uint32_t qp_u1 = hix2_kir::rkv_gqa_pack_h2(qf[2], qf[3]);
        auto run_prot_range = [&](uint32_t r0, uint32_t r1) __attribute__((always_inline)) {
            for (uint32_t kp = r0; kp < r1; ++kp) {
                uint32_t pslot = 0u;
                float sc_l2;
                float vf0, vf1, vf2, vf3;
                if (hix2_kir::rkv_prot_slot(kp, side_tags, side_sink_rows, side_win_cap, pslot)) {
                    const uint64_t soff = static_cast<uint64_t>(pslot) * kInkRkvHeadDim + lane * 4u;
                    const uint2 kp2 = *reinterpret_cast<G_CPTR(uint2)>(side_k + soff);
                    const uint2 vp2 = *reinterpret_cast<G_CPTR(uint2)>(side_v + soff);
                    float dot = 0.0f;
                    dot = hix2_dot2_u32(qp_u0, kp2.x, dot);
                    dot = hix2_dot2_u32(qp_u1, kp2.y, dot);
                    sc_l2 = hix2_kir::rkv_wave_sum_asc_f32(dot) * kInkRkvAttnScaleL2 + rel_bias_l2(kp);
                    hix2_unpack_h2_word(vp2.x, vf0, vf1);
                    hix2_unpack_h2_word(vp2.y, vf2, vf3);
                } else {
                    const uint32_t eff_p = (window > 0u) ? (kp & (window - 1u)) : kp;
                    const uint32_t pb = blk_tbl[eff_p / block_size];
                    const uint32_t ps = eff_p % block_size;
                    const uint64_t pair_slot = (static_cast<uint64_t>(pb) * block_size + ps) * num_kv_heads + kv_h;
                    G_CPTR(uint8_t) k_rec = kv_pool + pair_slot * kPairBytes;
                    G_CPTR(uint8_t) v_rec = k_rec + kKBytes;
                    uint32_t kw = 0u, vw = 0u;
                    float ksc = 0.0f, vsc = 0.0f;
                    hix2_kir::rkv_decode_x4_i8_global<KBits, kInkRkvHeadDim>(k_rec, g, tl, kw, ksc);
                    hix2_kir::rkv_decode_x4_i8_global<VBits, kInkRkvHeadDim>(v_rec, g, tl, vw, vsc);
                    const uint2 kh2 = hix2_kir::rkv_i8x4_to_h2_pair<KBits>(kw, ksc);
                    float q_rot[4] = {qf[0], qf[1], qf[2], qf[3]};
                    hix2_kir::rkv_fwht32_fwd_b4(q_rot[0], q_rot[1], q_rot[2], q_rot[3], g, lane);
                    float dot = 0.0f;
                    dot = hix2_dot2_u32(hix2_kir::rkv_gqa_pack_h2(q_rot[0], q_rot[1]), kh2.x, dot);
                    dot = hix2_dot2_u32(hix2_kir::rkv_gqa_pack_h2(q_rot[2], q_rot[3]), kh2.y, dot);
                    sc_l2 = hix2_kir::rkv_wave_sum_asc_f32(dot) * kInkRkvAttnScaleL2 + rel_bias_l2(kp);
                    const uint2 vh2 = hix2_kir::rkv_i8x4_to_h2_pair<VBits>(vw, vsc);
                    hix2_unpack_h2_word(vh2.x, vf0, vf1);
                    hix2_unpack_h2_word(vh2.y, vf2, vf3);
                    hix2_kir::rkv_fwht32_inv_b4(vf0, vf1, vf2, vf3, g, lane);
                }
                float w;
                if (sc_l2 > m_l2) {
                    const float a = (m_l2 > -1.0e29f) ? hw_exp2_f32(m_l2 - sc_l2) : 0.0f;
                    l_sum *= a;
                    #pragma unroll
                    for (int i = 0; i < 4; ++i) acc[i] *= a;
                    m_l2 = sc_l2;
                    w = 1.0f;
                } else {
                    w = hw_exp2_f32(sc_l2 - m_l2);
                }
                l_sum += w;
                acc[0] = fmaf(w, vf0, acc[0]);
                acc[1] = fmaf(w, vf1, acc[1]);
                acc[2] = fmaf(w, vf2, acc[2]);
                acc[3] = fmaf(w, vf3, acc[3]);
            }
        };
        if (p_lo < sink_hi) run_prot_range(p_lo, sink_hi);
        if (win_lo < p_hi) run_prot_range(win_lo, p_hi);
    }

    // Phase 2: Branchless double-buffered rotated KV tile loop over [mid_lo, mid_hi).
    if (mid_lo < mid_hi) {
        uint2 qp = make_uint2(0u, 0u);
        uint32_t q_hi_u32 = 0u, q_lo_u32 = 0u;
        int32_t q_i8 = 0;
        float q_sc = 0.0f, q_bias = 0.0f;

        if (active) {
            if (l_sum > 0.0f) {
                hix2_kir::rkv_fwht32_fwd_b4(acc[0], acc[1], acc[2], acc[3], g, lane);
            }
            hix2_kir::rkv_fwht32_fwd_b4(qf[0], qf[1], qf[2], qf[3], g, lane);
            if constexpr (kUseDot8) {
                hix2_kir::rkv_q8_split_b4(qf[0], qf[1], qf[2], qf[3], kInkRkvAttnScaleL2, kMidBiasK,
                                          q_hi_u32, q_lo_u32, q_sc, q_bias);
            } else if constexpr (UseHi4) {
                float fsum_unused = 0.0f;
                const float amax = __builtin_bit_cast(float, hix2_group8_absmax_and_sum(qf[0], qf[1], qf[2], qf[3], fsum_unused));
                q_sc = amax * (1.0f / 127.0f) * kInkRkvAttnScaleL2;
                q_bias = kMidBiasK * ((qf[0] + qf[1]) + (qf[2] + qf[3])) * kInkRkvAttnScaleL2;
                const float inv = (amax > 0.0f) ? (127.0f / amax) : 0.0f;
                q_i8 = static_cast<int32_t>(hix2_pack_i8x4_from_f(qf[0], qf[1], qf[2], qf[3], inv));
            } else {
                qp.x = hix2_kir::rkv_gqa_pack_h2(qf[0], qf[1]);
                qp.y = hix2_kir::rkv_gqa_pack_h2(qf[2], qf[3]);
            }
        }

        // Cooperative 3-wave (96-thread) prefetch of kInkRkvTileK=8 keys (3x less HBM KV reads).
        auto load_tile = [&](uint32_t buf, uint32_t base) __attribute__((always_inline)) {
            const uint32_t total_k = mid_hi - base;
            const uint32_t tile_n = (total_k < kInkRkvTileK) ? total_k : kInkRkvTileK;
            for (uint32_t kt = wave; kt < tile_n; kt += kInkRkvGqa) {
                const uint32_t kp = base + kt;
                const uint32_t eff_p = (window > 0u) ? (kp & (window - 1u)) : kp;
                const uint32_t pb = blk_tbl[eff_p / block_size];
                const uint32_t ps = eff_p % block_size;
                const uint64_t pair_slot = (static_cast<uint64_t>(pb) * block_size + ps) * num_kv_heads + kv_h;
                G_CPTR(uint2) k_src = reinterpret_cast<G_CPTR(uint2)>(kv_pool + pair_slot * kPairBytes);
                G_CPTR(uint2) v_src = reinterpret_cast<G_CPTR(uint2)>(kv_pool + pair_slot * kPairBytes + kKBytes);
                if (lane < kKRowU2) {
                    reinterpret_cast<uint2*>(&s_k[buf][kt][0])[lane] = k_src[lane];
                } else if (lane < kKRowU2 + kVRowU2) {
                    reinterpret_cast<uint2*>(&s_v[buf][kt][0])[lane - kKRowU2] = v_src[lane - kKRowU2];
                }
                if constexpr (kKRowU2 + kVRowU2 > 32u) {
                    const uint32_t vt = lane + 32u - kKRowU2;
                    if (vt < kVRowU2) {
                        reinterpret_cast<uint2*>(&s_v[buf][kt][0])[vt] = v_src[vt];
                    }
                }
            }
        };

        load_tile(0u, mid_lo);
        __syncthreads();

        uint32_t cur_buf = 0u;
        for (uint32_t base = mid_lo; base < mid_hi; base += kInkRkvTileK) {
            const uint32_t nxt_buf = cur_buf ^ 1u;
            const bool has_next = (base + kInkRkvTileK < mid_hi);
            if (active) {
                const uint32_t rem = mid_hi - base;
                const uint32_t tile_n = (rem < kInkRkvTileK) ? rem : kInkRkvTileK;
                for (uint32_t kt = 0u; kt < tile_n; ++kt) {
                    const uint8_t* k_rec = &s_k[cur_buf][kt][0];
                    const uint8_t* v_rec = &s_v[cur_buf][kt][0];
                    float sc_l2;
                    if constexpr (UseHi4) {
                        float d_acc = 0.0f;
                        if constexpr (kUseDot8) {
                            if ((tl & 1u) == 0u) {
                                const uint32_t k_u32 = *reinterpret_cast<const uint32_t*>(k_rec + g * 16u + (tl >> 1) * 4u);
                                const float ksc = hix2_h_bits2f(reinterpret_cast<const uint16_t*>(k_rec + 64u)[g]);
                                const int32_t gd = hix2_kir::kir_dot8_i4(q_hi_u32, k_u32, 0) * 16 +
                                                   hix2_kir::kir_dot8_i4(q_lo_u32, k_u32, 0);
                                d_acc = ksc * fmaf(q_sc, static_cast<float>(gd), q_bias);
                            }
                        } else {
                            uint32_t kw = 0u;
                            float ksc = 0.0f;
                            hix2_kir::rkv_decode_x4_i8_rec<KBits, kInkRkvHeadDim>(k_rec, g, tl, kw, ksc);
                            const int32_t gd = hix2_kir::kir_dot4_i8(q_i8, static_cast<int32_t>(kw), 0);
                            d_acc = ksc * fmaf(q_sc, static_cast<float>(gd), q_bias);
                        }
                        sc_l2 = hix2_kir::rkv_wave_sum_asc_f32(d_acc) + rel_bias_l2(base + kt);
                    } else {
                        uint32_t kw = 0u;
                        float ksc = 0.0f;
                        hix2_kir::rkv_decode_x4_i8_rec<KBits, kInkRkvHeadDim>(k_rec, g, tl, kw, ksc);
                        const uint2 kh2 = hix2_kir::rkv_i8x4_to_h2_pair<KBits>(kw, ksc);
                        float dot = 0.0f;
                        dot = hix2_dot2_u32(qp.x, kh2.x, dot);
                        dot = hix2_dot2_u32(qp.y, kh2.y, dot);
                        sc_l2 = hix2_kir::rkv_wave_sum_asc_f32(dot) * kInkRkvAttnScaleL2 + rel_bias_l2(base + kt);
                    }

                    float w;
                    if (sc_l2 > m_l2) {
                        const float a = (m_l2 > -1.0e29f) ? hw_exp2_f32(m_l2 - sc_l2) : 0.0f;
                        l_sum *= a;
                        #pragma unroll
                        for (int i = 0; i < 4; ++i) acc[i] *= a;
                        if constexpr (UseHi4) zp_acc *= a;
                        m_l2 = sc_l2;
                        w = 1.0f;
                    } else {
                        w = hw_exp2_f32(sc_l2 - m_l2);
                    }
                    l_sum += w;

                    if constexpr (kUseDot8) {
                        const uint16_t pk = *reinterpret_cast<const uint16_t*>(v_rec + g * 16u + tl * 2u);
                        const float vsc = hix2_h_bits2f(reinterpret_cast<const uint16_t*>(v_rec + 64u)[g]);
                        const float w_sc = w * vsc;
                        zp_acc = fmaf(w_sc, kPVBias, zp_acc);
                        const uint32_t ku = static_cast<uint32_t>(pk) ^ 0x8888u;
                        acc[0] = fmaf(w_sc, static_cast<float>(ku & 15u), acc[0]);
                        acc[1] = fmaf(w_sc, static_cast<float>((ku >> 4) & 15u), acc[1]);
                        acc[2] = fmaf(w_sc, static_cast<float>((ku >> 8) & 15u), acc[2]);
                        acc[3] = fmaf(w_sc, static_cast<float>((ku >> 12) & 15u), acc[3]);
                    } else if constexpr (UseHi4) {
                        uint32_t vw = 0u;
                        float vsc = 0.0f;
                        hix2_kir::rkv_decode_x4_i8_rec<VBits, kInkRkvHeadDim>(v_rec, g, tl, vw, vsc);
                        const float w_sc = w * vsc;
                        zp_acc = fmaf(w_sc, kPVBias, zp_acc);
                        const uint32_t vwu = vw ^ 0x80808080u;
                        acc[0] = fmaf(w_sc, static_cast<float>(vwu & 0xFFu), acc[0]);
                        acc[1] = fmaf(w_sc, static_cast<float>((vwu >> 8) & 0xFFu), acc[1]);
                        acc[2] = fmaf(w_sc, static_cast<float>((vwu >> 16) & 0xFFu), acc[2]);
                        acc[3] = fmaf(w_sc, static_cast<float>(vwu >> 24), acc[3]);
                    } else {
                        uint32_t vw = 0u;
                        float vsc = 0.0f;
                        hix2_kir::rkv_decode_x4_i8_rec<VBits, kInkRkvHeadDim>(v_rec, g, tl, vw, vsc);
                        const uint2 vh2 = hix2_kir::rkv_i8x4_to_h2_pair<VBits>(vw, vsc);
                        float v0, v1, v2, v3;
                        hix2_unpack_h2_word(vh2.x, v0, v1);
                        hix2_unpack_h2_word(vh2.y, v2, v3);
                        acc[0] = fmaf(w, v0, acc[0]);
                        acc[1] = fmaf(w, v1, acc[1]);
                        acc[2] = fmaf(w, v2, acc[2]);
                        acc[3] = fmaf(w, v3, acc[3]);
                    }
                }
            }
            if (has_next) {
                load_tile(nxt_buf, base + kInkRkvTileK);
                __syncthreads();
            }
            cur_buf = nxt_buf;
        }

        if (active) {
            if constexpr (UseHi4) {
                acc[0] += zp_acc;
                acc[1] += zp_acc;
                acc[2] += zp_acc;
                acc[3] += zp_acc;
            }
            hix2_kir::rkv_fwht32_inv_b4(acc[0], acc[1], acc[2], acc[3], g, lane);
        }
    }

    if (!active) return;

    if constexpr (IsPrefill) {
        if (num_splits_tot == 1u) {
            const uint64_t q_slot = static_cast<uint64_t>(tok_idx) * num_heads + q_h;
            const float sink = reinterpret_cast<G_CPTR(float)>(sinks_va)[q_slot];
            const float m_nat = (l_sum > 0.0f) ? (m_l2 * kInkRkvLn2) : -1.0e30f;
            const float m_tot = fmaxf(sink, m_nat);
            const float a_s = hw_exp2_f32((sink - m_tot) * hix2_kir::kLog2e);
            const float a_o = (l_sum > 0.0f) ? hw_exp2_f32((m_nat - m_tot) * hix2_kir::kLog2e) : 0.0f;
            const float inv_l = 1.0f / (a_s + l_sum * a_o);
            const uint2 gr = reinterpret_cast<G_CPTR(uint2)>(gate_raw_va)[q_slot * 32u + lane];
            float g0, g1, g2, g3;
            hix2_kir::unpack_h2_word(gr.x, g0, g1);
            hix2_kir::unpack_h2_word(gr.y, g2, g3);
            const float r0 = acc[0] * a_o * inv_l * hix2_kir::sigmoid_f32(g0);
            const float r1 = acc[1] * a_o * inv_l * hix2_kir::sigmoid_f32(g1);
            const float r2 = acc[2] * a_o * inv_l * hix2_kir::sigmoid_f32(g2);
            const float r3 = acc[3] * a_o * inv_l * hix2_kir::sigmoid_f32(g3);
            const uint64_t out_slot = static_cast<uint64_t>(tok_idx) * (out_stride >> 2) + q_h * 32u + lane;
            reinterpret_cast<G_PTR(uint2)>(out_va)[out_slot] =
                make_uint2(hix2_kir::rkv_gqa_pack_h2(r0, r1), hix2_kir::rkv_gqa_pack_h2(r2, r3));
            return;
        }
        // Multi-split prefill matches hix2_prefill_attn_l3_combine layout verbatim.
        const uint64_t tok_stride = static_cast<uint64_t>(max_splits) * num_heads;
        const uint64_t ml_idx = static_cast<uint64_t>(split_idx) * tok_stride +
                                static_cast<uint64_t>(tok_idx) * num_heads + q_h;
        if (lane == 0u) {
            reinterpret_cast<G_PTR(float)>(split_m_va)[ml_idx] = (l_sum > 0.0f) ? (m_l2 * kInkRkvLn2) : -INFINITY;
            reinterpret_cast<G_PTR(float)>(split_l_va)[ml_idx] = l_sum;
        }
        const uint64_t o_off = ml_idx * kInkRkvHeadDim + lane * 4u;
        reinterpret_cast<G_PTR(float)>(split_o_va)[o_off + 0u] = acc[0];
        reinterpret_cast<G_PTR(float)>(split_o_va)[o_off + 1u] = acc[1];
        reinterpret_cast<G_PTR(float)>(split_o_va)[o_off + 2u] = acc[2];
        reinterpret_cast<G_PTR(float)>(split_o_va)[o_off + 3u] = acc[3];
    } else {
        // Batched decode matches hix2_batched_rel_attn_reduce layout verbatim.
        const uint64_t split_slot = (static_cast<uint64_t>(tok_idx) * num_heads + q_h) * max_splits + split_idx;
        if (lane == 0u) {
            reinterpret_cast<G_PTR(float)>(split_m_va)[split_slot] = (l_sum > 0.0f) ? (m_l2 * kInkRkvLn2) : -1.0e30f;
            reinterpret_cast<G_PTR(float)>(split_l_va)[split_slot] = l_sum;
        }
        const uint64_t o_off = split_slot * kInkRkvHeadDim + lane * 4u;
        reinterpret_cast<G_PTR(float)>(split_o_va)[o_off + 0u] = acc[0];
        reinterpret_cast<G_PTR(float)>(split_o_va)[o_off + 1u] = acc[1];
        reinterpret_cast<G_PTR(float)>(split_o_va)[o_off + 2u] = acc[2];
        reinterpret_cast<G_PTR(float)>(split_o_va)[o_off + 3u] = acc[3];
    }
}

template <uint32_t KBits, uint32_t VBits, bool UseHi4>
__device__ __forceinline__ void ink_rkv_batched_split_entry(const Hix2Inkling2BatchedAttnSplitRkvArgs& args) {
    const uint32_t kv_h = static_cast<uint32_t>(blockIdx.x);
    const uint32_t s_idx = static_cast<uint32_t>(blockIdx.y);
    const uint32_t b = static_cast<uint32_t>(blockIdx.z);
    if (kv_h >= args.base.num_kv_heads || b >= args.base.m_batch) return;
    if (args.base.head_dim != kInkRkvHeadDim || args.base.d_rel != kInkRkvDRel) return;

    const uint32_t pos = reinterpret_cast<G_CPTR(uint32_t)>(args.base.seq_pos_va)[b];
    const uint32_t sid = reinterpret_cast<G_CPTR(uint32_t)>(args.base.seq_ids_va)[b];
    uint32_t base_lo = 0u, num_splits_b = 1u;
    const uint32_t split_kv = ink_rkv_compute_split(pos, args.base.window, &base_lo, &num_splits_b);
    if (s_idx >= num_splits_b) return;

    const uint32_t lo = (args.base.window > 0u && pos >= args.base.window) ? (pos - args.base.window + 1u) : 0u;
    const uint32_t chunk_lo = base_lo + s_idx * split_kv;
    const uint32_t chunk_hi = chunk_lo + split_kv;
    const uint32_t p_lo = (lo > chunk_lo) ? lo : chunk_lo;
    const uint32_t p_hi = ((pos + 1u) < chunk_hi) ? (pos + 1u) : chunk_hi;
    if (p_lo >= p_hi) return;

    const uint64_t kh_stride = ink_rkv_side_kh_stride(args.side_sink_rows, args.side_win_cap);
    const uint64_t side_kh_va = (args.side_slot_va != 0ull)
        ? (args.side_slot_va + (static_cast<uint64_t>(sid) * args.base.num_kv_heads + kv_h) * kh_stride)
        : 0ull;

    ink_rkv_rel_attn_core<KBits, VBits, UseHi4, false>(
        args.base.q_raw_va, args.base.q_scale_va,
        args.base.rel_raw_va, args.base.rel_scale_va, args.base.rel_proj_t_va,
        args.base.kv_pool_va,
        args.base.block_table_va + static_cast<uint64_t>(sid) * args.base.max_l_blocks * 4ull,
        args.base.split_m_va, args.base.split_l_va, args.base.split_o_va,
        0ull, 0ull, 0ull, 0u,
        side_kh_va, args.side_sink_rows, args.side_win_cap,
        b, pos, kv_h, p_lo, p_hi,
        args.base.num_heads, args.base.num_kv_heads, args.base.block_size,
        args.base.window, args.base.rel_extent,
        s_idx, args.base.max_splits, num_splits_b,
        args.base.qk_clip, args.base.rel_clip, args.base.log_alpha, args.base.log_n_floor);
}

template <uint32_t KBits, uint32_t VBits, bool UseHi4>
__device__ __forceinline__ void ink_rkv_prefill_entry(const Hix2Inkling2PrefillAttnSplitRkvArgs& args) {
    const uint32_t kv_h = static_cast<uint32_t>(blockIdx.x);
    const uint32_t tg = static_cast<uint32_t>(blockIdx.y);
    const uint32_t s_idx = static_cast<uint32_t>(blockIdx.z);
    const uint32_t ns = (args.base.num_splits > 0u) ? args.base.num_splits : 1u;
    if (kv_h >= args.base.num_kv_heads || tg >= args.base.m_tokens || s_idx >= ns) return;
    if (args.base.head_dim != kInkRkvHeadDim || args.base.d_rel != kInkRkvDRel) return;

    const uint32_t pos = args.base.seq_pos_start + tg;
    const uint32_t lo = (args.base.window > 0u && pos >= args.base.window) ? (pos - args.base.window + 1u) : 0u;
    const uint32_t hi = pos + 1u;
    uint32_t p_lo = lo;
    uint32_t p_hi = hi;
    if (ns > 1u) {
        const uint32_t span = hi - lo;
        const uint32_t per = (span + ns - 1u) / ns;
        p_lo = lo + s_idx * per;
        p_hi = p_lo + per;
        if (p_hi > hi) p_hi = hi;
        if (p_lo > p_hi) p_lo = p_hi;
    }

    const uint64_t kh_stride = ink_rkv_side_kh_stride(args.side_sink_rows, args.side_win_cap);
    const uint64_t side_kh_va = (args.side_slot_va != 0ull)
        ? (args.side_slot_va + static_cast<uint64_t>(kv_h) * kh_stride)
        : 0ull;

    // Pass m_tokens via max_splits slot when IsPrefill==true so tok_stride = m_tokens * num_heads.
    ink_rkv_rel_attn_core<KBits, VBits, UseHi4, true>(
        args.base.q_raw_va, args.base.q_scale_va,
        args.base.rel_raw_va, args.base.rel_scale_va, args.base.rel_proj_t_va,
        args.base.kv_pool_va, args.base.block_table_va,
        args.base.split_m_va, args.base.split_l_va, args.base.split_o_va,
        args.base.sinks_va, args.base.gate_raw_va, args.base.out_va, args.base.out_stride,
        side_kh_va, args.side_sink_rows, args.side_win_cap,
        tg, pos, kv_h, p_lo, p_hi,
        args.base.num_heads, args.base.num_kv_heads, args.base.block_size,
        args.base.window, args.base.rel_extent,
        s_idx, args.base.m_tokens, ns,
        args.base.qk_clip, args.base.rel_clip, args.base.log_alpha, args.base.log_n_floor);
}

#define INK_RKV_BOUNDS __launch_bounds__(96, 1)

extern "C" __global__ INK_RKV_BOUNDS void hix2_inkling2_batched_rel_attn_split_rkv_8b(Hix2Inkling2BatchedAttnSplitRkvArgs a) {
    ink_rkv_batched_split_entry<8u, 8u, false>(a);
}
extern "C" __global__ INK_RKV_BOUNDS void hix2_inkling2_batched_rel_attn_split_rkv_6b(Hix2Inkling2BatchedAttnSplitRkvArgs a) {
    ink_rkv_batched_split_entry<6u, 6u, false>(a);
}
extern "C" __global__ INK_RKV_BOUNDS void hix2_inkling2_batched_rel_attn_split_rkv_5b(Hix2Inkling2BatchedAttnSplitRkvArgs a) {
    ink_rkv_batched_split_entry<6u, 4u, false>(a);
}
extern "C" __global__ INK_RKV_BOUNDS void hix2_inkling2_batched_rel_attn_split_rkv_4b(Hix2Inkling2BatchedAttnSplitRkvArgs a) {
    ink_rkv_batched_split_entry<4u, 4u, false>(a);
}
extern "C" __global__ INK_RKV_BOUNDS void hix2_inkling2_batched_rel_attn_split_rkv_hi4(Hix2Inkling2BatchedAttnSplitRkvArgs a) {
    ink_rkv_batched_split_entry<4u, 4u, true>(a);
}

extern "C" __global__ INK_RKV_BOUNDS void hix2_inkling2_prefill_rel_attn_rkv_8b(Hix2Inkling2PrefillAttnSplitRkvArgs a) {
    ink_rkv_prefill_entry<8u, 8u, false>(a);
}
extern "C" __global__ INK_RKV_BOUNDS void hix2_inkling2_prefill_rel_attn_rkv_6b(Hix2Inkling2PrefillAttnSplitRkvArgs a) {
    ink_rkv_prefill_entry<6u, 6u, false>(a);
}
extern "C" __global__ INK_RKV_BOUNDS void hix2_inkling2_prefill_rel_attn_rkv_5b(Hix2Inkling2PrefillAttnSplitRkvArgs a) {
    ink_rkv_prefill_entry<6u, 4u, false>(a);
}
extern "C" __global__ INK_RKV_BOUNDS void hix2_inkling2_prefill_rel_attn_rkv_4b(Hix2Inkling2PrefillAttnSplitRkvArgs a) {
    ink_rkv_prefill_entry<4u, 4u, false>(a);
}
extern "C" __global__ INK_RKV_BOUNDS void hix2_inkling2_prefill_rel_attn_rkv_hi4(Hix2Inkling2PrefillAttnSplitRkvArgs a) {
    ink_rkv_prefill_entry<4u, 4u, true>(a);
}

// ---------------------------------------------------------------------------
// 3. Tiled BR=10 (30/32 rows), BC=32 pure-sdot4 HI2-KV / HI4-KV Prefill Attn
//    Grid: (ceil(m_tokens / 10), num_kv_heads, num_splits), Block: (128, 1, 1)
//    Reuses hix2_kir::rkv_gqa_prefill_d128_sdot4_impl (zero duplication).
// ---------------------------------------------------------------------------
template <uint32_t KBits, uint32_t VBits, bool IsSplit>
__device__ __forceinline__ void ink_rkv_prefill_tiled_impl(const Hix2Inkling2PrefillAttnSplitRkvArgs& args) {
    const auto& a = args.base;
    if (a.head_dim != kInkRkvHeadDim || a.d_rel != kInkRkvDRel || a.num_kv_heads == 0u) return;
    if (a.num_heads != a.num_kv_heads * kInkRkvGqa) return;
    constexpr uint32_t kBr = hix2_kir::kRkvGqaPfRows / kInkRkvGqa; // 10 tokens (30 active rows)
    const uint32_t t0 = static_cast<uint32_t>(blockIdx.x) * kBr;
    const uint32_t kv_h = static_cast<uint32_t>(blockIdx.y);
    const uint32_t sp = IsSplit ? static_cast<uint32_t>(blockIdx.z) : 0u;
    const uint32_t ns = IsSplit ? a.num_splits : 1u;
    if (t0 >= a.m_tokens || kv_h >= a.num_kv_heads || (IsSplit && sp >= ns)) return;

    constexpr uint32_t kKBytes = hix2_kir::rkv_gqa_rec_bytes_d128<KBits>();
    constexpr uint32_t kVBytes = hix2_kir::rkv_gqa_rec_bytes_d128<VBits>();
    constexpr uint32_t kPairBytes = kKBytes + kVBytes;

    __shared__ uint32_t s_rel[hix2_kir::kRkvGqaPfRows][kInkRkvDRel >> 1];

    G_CPTR(uint16_t) q_raw = reinterpret_cast<G_CPTR(uint16_t)>(a.q_raw_va);
    G_CPTR(float) q_scale = reinterpret_cast<G_CPTR(float)>(a.q_scale_va);
    G_CPTR(uint16_t) rel_raw = reinterpret_cast<G_CPTR(uint16_t)>(a.rel_raw_va);
    G_CPTR(float) rel_scale = reinterpret_cast<G_CPTR(float)>(a.rel_scale_va);
    G_CPTR(uint32_t) rel_proj_u32 = reinterpret_cast<G_CPTR(uint32_t)>(a.rel_proj_t_va);
    G_CPTR(uint8_t) kv_pool = reinterpret_cast<G_CPTR(uint8_t)>(a.kv_pool_va);
    G_CPTR(uint32_t) blk_tbl = reinterpret_cast<G_CPTR(uint32_t)>(a.block_table_va);
    G_CPTR(float) sinks = reinterpret_cast<G_CPTR(float)>(a.sinks_va);
    G_CPTR(uint16_t) gate_raw = reinterpret_cast<G_CPTR(uint16_t)>(a.gate_raw_va);
    G_PTR(uint16_t) out_base = reinterpret_cast<G_PTR(uint16_t)>(a.out_va);
    G_PTR(float) split_m = reinterpret_cast<G_PTR(float)>(a.split_m_va);
    G_PTR(float) split_l = reinterpret_cast<G_PTR(float)>(a.split_l_va);
    G_PTR(float) split_o = reinterpret_cast<G_PTR(float)>(a.split_o_va);

    auto load_q = [&](uint32_t tq, uint32_t g, uint32_t kg, uint32_t, uint32_t, uint32_t rr, float qf[16]) __attribute__((always_inline)) {
        const uint32_t h = kv_h * kInkRkvGqa + g;
        const uint32_t tok = t0 + tq;
        const uint32_t pos = a.seq_pos_start + tok;
        const float tau = (a.window == 0u)
            ? (1.0f + a.log_alpha * logf(fmaxf(static_cast<float>(pos + 1u) / a.log_n_floor, 1.0f)))
            : 1.0f;
        const uint64_t q_off = (static_cast<uint64_t>(tok) * a.num_heads + h) * kInkRkvHeadDim + kg * 16u;
        const uint64_t qs_off = static_cast<uint64_t>(h) * kInkRkvHeadDim + kg * 16u;
        float q_sq = 0.0f;
        #pragma unroll
        for (int i = 0; i < 16; ++i) {
            qf[i] = hix2_kir::f16_bits_to_f32(q_raw[q_off + i]) * q_scale[qs_off + i];
            q_sq += qf[i] * qf[i];
        }
        q_sq += hix2_kir::rkv_gqa_dpp_row_xor_f32<1>(q_sq);
        q_sq += hix2_kir::rkv_gqa_dpp_row_xor_f32<2>(q_sq);
        q_sq += hix2_kir::rkv_gqa_dpp_row_xor_f32<4>(q_sq);
        const float q_clip_mul = fminf(1.0f, a.qk_clip / (sqrtf(q_sq) + 1.0e-6f));
        #pragma unroll
        for (int i = 0; i < 16; ++i) {
            float y = hix2_round_f16_f(qf[i] * q_clip_mul);
            if (a.window == 0u) y = hix2_round_f16_f(y * tau);
            qf[i] = y;
        }
        // Store clipped/scaled relative-bias query vector once per row (kg == 0).
        if (kg == 0u) {
            const uint64_t r_off = (static_cast<uint64_t>(tok) * a.num_heads + h) * kInkRkvDRel;
            const uint64_t rs_off = static_cast<uint64_t>(h) * kInkRkvDRel;
            float rv[kInkRkvDRel];
            float r_sq = 0.0f;
            #pragma unroll
            for (uint32_t i = 0u; i < kInkRkvDRel; ++i) {
                rv[i] = hix2_kir::f16_bits_to_f32(rel_raw[r_off + i]) * rel_scale[rs_off + i];
                r_sq += rv[i] * rv[i];
            }
            const float r_clip_mul = fminf(1.0f, a.rel_clip / (sqrtf(r_sq) + 1.0e-6f));
            #pragma unroll
            for (uint32_t i = 0u; i < (kInkRkvDRel >> 1); ++i) {
                float r0 = hix2_round_f16_f(rv[i * 2u + 0u] * r_clip_mul);
                float r1 = hix2_round_f16_f(rv[i * 2u + 1u] * r_clip_mul);
                if (a.window == 0u) {
                    r0 = hix2_round_f16_f(r0 * tau);
                    r1 = hix2_round_f16_f(r1 * tau);
                }
                s_rel[rr][i] = hix2_kir::rkv_gqa_pack_h2(r0, r1);
            }
        }
    };

    auto resolve_kv = [&](uint32_t kp, G_CPTR(uint8_t)& k_rec, G_CPTR(uint8_t)& v_rec) __attribute__((always_inline)) {
        const uint32_t eff_p = (a.window > 0u) ? (kp & (a.window - 1u)) : kp;
        const uint32_t pb = blk_tbl[eff_p / a.block_size];
        const uint32_t ps = eff_p % a.block_size;
        const uint64_t pair_slot = (static_cast<uint64_t>(pb) * a.block_size + ps) * a.num_kv_heads + kv_h;
        k_rec = kv_pool + pair_slot * kPairBytes;
        v_rec = k_rec + kKBytes;
    };

    auto rel_bias = [&](uint32_t tq_mine, uint32_t rr_q, uint32_t kp) __attribute__((always_inline)) -> float {
        const uint32_t pos = a.seq_pos_start + t0 + tq_mine;
        if (kp > pos) return 0.0f;
        const uint32_t dist = pos - kp;
        if (dist >= a.rel_extent) return 0.0f;
        G_CPTR(uint32_t) rp = rel_proj_u32 + static_cast<uint64_t>(dist) * (kInkRkvDRel >> 1);
        float rb = 0.0f;
        #pragma unroll
        for (uint32_t i = 0u; i < (kInkRkvDRel >> 1); ++i) {
            rb = hix2_kir::kir_dot2_f16(s_rel[rr_q][i], rp[i], rb);
        }
        return rb * hix2_kir::kLog2e;
    };

    auto epilogue = [&](uint32_t tq, uint32_t g, uint32_t kg_e, uint32_t d_off_e, float m_r, float l_r, const float of[16]) __attribute__((always_inline)) {
        const uint32_t h = kv_h * kInkRkvGqa + g;
        const uint32_t tok = t0 + tq;
        if constexpr (!IsSplit) {
            const uint64_t q_slot = static_cast<uint64_t>(tok) * a.num_heads + h;
            const float sink = sinks[q_slot];
            const float m_nat = (l_r > 0.0f) ? (m_r * kInkRkvLn2) : -1.0e30f;
            const float m_tot = fmaxf(sink, m_nat);
            const float a_s = hw_exp2_f32((sink - m_tot) * hix2_kir::kLog2e);
            const float a_o = (l_r > 0.0f) ? hw_exp2_f32((m_nat - m_tot) * hix2_kir::kLog2e) : 0.0f;
            const float inv_l = 1.0f / (a_s + l_r * a_o);
            const float scale_o = a_o * inv_l;
            G_CPTR(uint4) gp = reinterpret_cast<G_CPTR(uint4)>(gate_raw + q_slot * kInkRkvHeadDim + d_off_e);
            G_PTR(uint2) op = reinterpret_cast<G_PTR(uint2)>(
                out_base + static_cast<uint64_t>(tok) * a.out_stride + h * kInkRkvHeadDim + d_off_e);
            #pragma unroll
            for (int i = 0; i < 2; ++i) {
                const uint4 g4 = gp[i];
                float g0, g1, g2, g3;
                hix2_kir::unpack_h2_word(g4.x, g0, g1);
                hix2_kir::unpack_h2_word(g4.y, g2, g3);
                op[2 * i] = make_uint2(
                    hix2_kir::rkv_gqa_pack_h2(of[i * 8 + 0] * scale_o * hix2_kir::sigmoid_f32(g0),
                                              of[i * 8 + 1] * scale_o * hix2_kir::sigmoid_f32(g1)),
                    hix2_kir::rkv_gqa_pack_h2(of[i * 8 + 2] * scale_o * hix2_kir::sigmoid_f32(g2),
                                              of[i * 8 + 3] * scale_o * hix2_kir::sigmoid_f32(g3)));
                hix2_kir::unpack_h2_word(g4.z, g0, g1);
                hix2_kir::unpack_h2_word(g4.w, g2, g3);
                op[2 * i + 1] = make_uint2(
                    hix2_kir::rkv_gqa_pack_h2(of[i * 8 + 4] * scale_o * hix2_kir::sigmoid_f32(g0),
                                              of[i * 8 + 5] * scale_o * hix2_kir::sigmoid_f32(g1)),
                    hix2_kir::rkv_gqa_pack_h2(of[i * 8 + 6] * scale_o * hix2_kir::sigmoid_f32(g2),
                                              of[i * 8 + 7] * scale_o * hix2_kir::sigmoid_f32(g3)));
            }
        } else {
            // Matches hix2_prefill_attn_l3_combine layout verbatim.
            const uint64_t tok_stride = static_cast<uint64_t>(a.m_tokens) * a.num_heads;
            const uint64_t ml_idx = static_cast<uint64_t>(sp) * tok_stride +
                                    static_cast<uint64_t>(tok) * a.num_heads + h;
            if (kg_e == 0u) {
                split_m[ml_idx] = (l_r > 0.0f) ? (m_r * kInkRkvLn2) : -INFINITY;
                split_l[ml_idx] = l_r;
            }
            G_PTR(float4) pd = reinterpret_cast<G_PTR(float4)>(split_o + ml_idx * kInkRkvHeadDim + d_off_e);
            #pragma unroll
            for (int i = 0; i < 4; ++i) {
                pd[i] = make_float4(of[i * 4 + 0], of[i * 4 + 1], of[i * 4 + 2], of[i * 4 + 3]);
            }
        }
    };

    hix2_kir::rkv_gqa_prefill_d128_sdot4_impl<KBits, VBits, IsSplit, true>(
        t0, a.m_tokens, a.seq_pos_start, a.window, kInkRkvGqa, sp, ns, kInkRkvAttnScaleL2,
        load_q, resolve_kv, rel_bias, epilogue);
}

#define DEFINE_INK_RKV_PREFILL_TILED_PAIR(SUFFIX, KBITS, VBITS)                                   \
    extern "C" __global__ __launch_bounds__(128, 2)                                               \
    void hix2_inkling2_prefill_rel_attn_tiled_rkv_##SUFFIX(Hix2Inkling2PrefillAttnSplitRkvArgs a) { \
        ink_rkv_prefill_tiled_impl<KBITS, VBITS, false>(a);                                       \
    }                                                                                             \
    extern "C" __global__ __launch_bounds__(128, 2)                                               \
    void hix2_inkling2_prefill_rel_attn_tiled_split_rkv_##SUFFIX(Hix2Inkling2PrefillAttnSplitRkvArgs a) { \
        ink_rkv_prefill_tiled_impl<KBITS, VBITS, true>(a);                                        \
    }

DEFINE_INK_RKV_PREFILL_TILED_PAIR(8b, 8u, 8u)
DEFINE_INK_RKV_PREFILL_TILED_PAIR(6b, 6u, 6u)
DEFINE_INK_RKV_PREFILL_TILED_PAIR(5b, 6u, 4u)
DEFINE_INK_RKV_PREFILL_TILED_PAIR(4b, 4u, 4u)
DEFINE_INK_RKV_PREFILL_TILED_PAIR(hi4, 4u, 4u)
#undef DEFINE_INK_RKV_PREFILL_TILED_PAIR
