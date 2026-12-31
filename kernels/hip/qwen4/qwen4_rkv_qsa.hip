// Qwen4 QSA GQA with HI2-KV Rotated Compressed KV Cache
// (hi2-8b, hi2-6b, asymmetric hi2-5b K=6b/V=4b, hi2-4b, and hi4-kv Q8xK4).
//
// Strictly address_space(1) global pointers (zero flat_* ops), zero raw arch #ifdefs,
// double-buffered 8-key LDS tile (<= 8.5 KiB LDS, 1 barrier/tile), zero scratch,
// 1 Wave32/query-head (8 Wave32s/CTA cooperating on KV loads, 8 dims/lane = 2x4 elems).
//
// Reuses the proven #664 fast architecture from day 1:
//   - Single-pass decode per key for dot2 (hi2-8b/6b/5b/4b).
//   - Double-buffered LDS + software-pipelined uint4 register prefetch (1 sync/8 keys).
//   - Hoisted self-verifying S4+W32 exact FP16 side-slot in Phase 1 (before single FWHT-32).
//   - hi4-kv exact Q8xK4 via 2x hix2_kir::kir_dot8_i4 on RDNA2 (has_dot8_i4 = true:
//     gfx1030/gfx1031, zero K unpack) with v_dot4_i32_i8 fallback on !has_dot8_i4
//     (gfx1011/gfx1100; RDNA3/4 use wmma_i4 elsewhere).

#include "hix2_abi.h"
#include "hix2_common.h"
#include "hix2_qwen4.h"
#include "hix2_kir_mall.h"
#include "hix2_kir_rkv.h"
#include "hix2_qsa_prefill.h"

namespace {

constexpr uint32_t kQsaRkvTileK = 8u;
constexpr uint32_t kQsaRkvMaxSink = 4u;
constexpr uint32_t kQsaRkvMaxWin = 32u;
constexpr uint32_t kQsaRkvMaxSide = kQsaRkvMaxSink + kQsaRkvMaxWin;
constexpr float kQsaRkvLn2 = 0.6931471805599453f;

template <uint32_t Bits>
__device__ __forceinline__ constexpr uint32_t qsa_rkv_mode_for_bits() {
    return (Bits == 8u) ? HIX2_KV_MODE_HI2_8B
         : (Bits == 6u) ? HIX2_KV_MODE_HI2_6B
         : (Bits == 5u) ? HIX2_KV_MODE_HI2_5B
                        : HIX2_KV_MODE_HI2_4B;
}

// Per-head record bytes at D=256 (always exact multiples of 16 B):
//   8b -> 272 B (68 u32, 17 u4), 6b -> 208 B (52 u32, 13 u4), 4b -> 144 B (36 u32, 9 u4).
template <uint32_t Bits>
__device__ __forceinline__ constexpr uint32_t qsa_rkv_rec_u32_d256() {
    return (Bits == 8u) ? 68u : (Bits == 6u) ? 52u : 36u;
}

__device__ __forceinline__ uint32_t qsa_rkv_pack_h2(float a, float b) {
    return static_cast<uint32_t>(hix2_f2h_bits(a)) |
           (static_cast<uint32_t>(hix2_f2h_bits(b)) << 16);
}

__device__ __forceinline__ uint32_t qsa_rkv_pack_i8x4(int32_t k0, int32_t k1, int32_t k2, int32_t k3) {
    return (static_cast<uint32_t>(k0) & 0xFFu) |
           ((static_cast<uint32_t>(k1) & 0xFFu) << 8) |
           ((static_cast<uint32_t>(k2) & 0xFFu) << 16) |
           ((static_cast<uint32_t>(k3) & 0xFFu) << 24);
}

__device__ __forceinline__ bool qsa_rkv_valid_mode(uint32_t kv_mode) {
    return kv_mode == HIX2_KV_MODE_HI2_8B ||
           kv_mode == HIX2_KV_MODE_HI2_6B ||
           kv_mode == HIX2_KV_MODE_HI2_5B ||
           kv_mode == HIX2_KV_MODE_HI2_4B ||
           kv_mode == HIX2_KV_MODE_HI4_KV;
}

__device__ __forceinline__ uint32_t qsa_rkv_k_mode(uint32_t kv_mode) {
    return (kv_mode == HIX2_KV_MODE_HI2_5B) ? HIX2_KV_MODE_HI2_6B : kv_mode;
}

__device__ __forceinline__ uint32_t qsa_rkv_v_mode(uint32_t kv_mode) {
    return (kv_mode == HIX2_KV_MODE_HI2_5B) ? HIX2_KV_MODE_HI2_4B : kv_mode;
}

// Bit-identical FWHT-32 for 4 contiguous elements/lane (8 lanes/group, 3 shuffles).
__device__ __forceinline__ void qsa_rkv_fwht32_b4(float& x0, float& x1, float& x2, float& x3, uint32_t lane) {
    float a0 = x0 + x1, a1 = x0 - x1;
    float a2 = x2 + x3, a3 = x2 - x3;
    x0 = a0 + a2; x1 = a1 + a3;
    x2 = a0 - a2; x3 = a1 - a3;

    float p0 = hix2_kir::shfl_xor_f32<1>(x0), p1 = hix2_kir::shfl_xor_f32<1>(x1);
    float p2 = hix2_kir::shfl_xor_f32<1>(x2), p3 = hix2_kir::shfl_xor_f32<1>(x3);
    const bool s4 = (lane & 1u) != 0u;
    x0 = s4 ? (p0 - x0) : (x0 + p0); x1 = s4 ? (p1 - x1) : (x1 + p1);
    x2 = s4 ? (p2 - x2) : (x2 + p2); x3 = s4 ? (p3 - x3) : (x3 + p3);

    p0 = hix2_kir::shfl_xor_f32<2>(x0); p1 = hix2_kir::shfl_xor_f32<2>(x1);
    p2 = hix2_kir::shfl_xor_f32<2>(x2); p3 = hix2_kir::shfl_xor_f32<2>(x3);
    const bool s8 = (lane & 2u) != 0u;
    x0 = s8 ? (p0 - x0) : (x0 + p0); x1 = s8 ? (p1 - x1) : (x1 + p1);
    x2 = s8 ? (p2 - x2) : (x2 + p2); x3 = s8 ? (p3 - x3) : (x3 + p3);

    p0 = hix2_kir::shfl_xor_f32<4>(x0); p1 = hix2_kir::shfl_xor_f32<4>(x1);
    p2 = hix2_kir::shfl_xor_f32<4>(x2); p3 = hix2_kir::shfl_xor_f32<4>(x3);
    const bool s16 = (lane & 4u) != 0u;
    x0 = (s16 ? (p0 - x0) : (x0 + p0)) * hix2_kir::kRkvInvSqrt32;
    x1 = (s16 ? (p1 - x1) : (x1 + p1)) * hix2_kir::kRkvInvSqrt32;
    x2 = (s16 ? (p2 - x2) : (x2 + p2)) * hix2_kir::kRkvInvSqrt32;
    x3 = (s16 ? (p3 - x3) : (x3 + p3)) * hix2_kir::kRkvInvSqrt32;
}

__device__ __forceinline__ void qsa_rkv_flip_signs_b4(float& x0, float& x1, float& x2, float& x3, uint32_t g, uint32_t lane) {
    const uint32_t w = hix2_kir::rkv_sign_word(g) >> ((lane & 7u) * 4u);
    x0 = __uint_as_float(__float_as_uint(x0) ^ (((w >> 0) & 1u) << 31));
    x1 = __uint_as_float(__float_as_uint(x1) ^ (((w >> 1) & 1u) << 31));
    x2 = __uint_as_float(__float_as_uint(x2) ^ (((w >> 2) & 1u) << 31));
    x3 = __uint_as_float(__float_as_uint(x3) ^ (((w >> 3) & 1u) << 31));
}

__device__ __forceinline__ void qsa_rkv_fwht32_fwd_b4(float& x0, float& x1, float& x2, float& x3, uint32_t g, uint32_t lane) {
    qsa_rkv_flip_signs_b4(x0, x1, x2, x3, g, lane);
    qsa_rkv_fwht32_b4(x0, x1, x2, x3, lane);
}

__device__ __forceinline__ void qsa_rkv_fwht32_inv_b4(float& x0, float& x1, float& x2, float& x3, uint32_t g, uint32_t lane) {
    qsa_rkv_fwht32_b4(x0, x1, x2, x3, lane);
    qsa_rkv_flip_signs_b4(x0, x1, x2, x3, g, lane);
}

// Decode 4 contiguous elements (t = lane & 7) in group `g` from a D=256 LDS record.
template <uint32_t Bits>
__device__ __forceinline__ void qsa_rkv_decode_x4_i8_lds(
    const uint8_t* rec, uint32_t g, uint32_t t,
    uint32_t& out_i8x4, float& out_sc) {
    constexpr uint32_t kDim = 256u;
    if constexpr (Bits == 8u) {
        out_i8x4 = *reinterpret_cast<const uint32_t*>(rec + g * 32u + t * 4u);
        out_sc = hix2_h_bits2f(reinterpret_cast<const uint16_t*>(rec + kDim)[g]);
        return;
    }
    constexpr uint32_t kLoBytes = kDim >> 1;
    const uint16_t pk = *reinterpret_cast<const uint16_t*>(rec + g * 16u + t * 2u);
    uint32_t u0 = pk & 15u;
    uint32_t u1 = (pk >> 4) & 15u;
    uint32_t u2 = (pk >> 8) & 15u;
    uint32_t u3 = (pk >> 12) & 15u;
    int32_t q0, q1, q2, q3;
    constexpr uint32_t kScaleOff = (Bits == 6u) ? (kLoBytes + (kDim >> 2)) : kLoBytes;
    if constexpr (Bits == 6u) {
        const uint32_t hw = reinterpret_cast<const uint32_t*>(rec + kLoBytes)[g * 2u + (t >> 2)];
        const uint32_t hi16 = ((t & 1u) != 0u) ? (hw >> 16) : (hw & 0xFFFFu);
        const uint32_t sh = ((t >> 1) & 1u) * 4u;
        u0 |= ((hi16 >> (sh + 0u)) & 3u) << 4;
        u1 |= ((hi16 >> (sh + 2u)) & 3u) << 4;
        u2 |= ((hi16 >> (sh + 8u)) & 3u) << 4;
        u3 |= ((hi16 >> (sh + 10u)) & 3u) << 4;
        q0 = (u0 >= 32u) ? (static_cast<int32_t>(u0) - 64) : static_cast<int32_t>(u0);
        q1 = (u1 >= 32u) ? (static_cast<int32_t>(u1) - 64) : static_cast<int32_t>(u1);
        q2 = (u2 >= 32u) ? (static_cast<int32_t>(u2) - 64) : static_cast<int32_t>(u2);
        q3 = (u3 >= 32u) ? (static_cast<int32_t>(u3) - 64) : static_cast<int32_t>(u3);
    } else {
        q0 = (u0 >= 8u) ? (static_cast<int32_t>(u0) - 16) : static_cast<int32_t>(u0);
        q1 = (u1 >= 8u) ? (static_cast<int32_t>(u1) - 16) : static_cast<int32_t>(u1);
        q2 = (u2 >= 8u) ? (static_cast<int32_t>(u2) - 16) : static_cast<int32_t>(u2);
        q3 = (u3 >= 8u) ? (static_cast<int32_t>(u3) - 16) : static_cast<int32_t>(u3);
    }
    out_i8x4 = qsa_rkv_pack_i8x4(q0, q1, q2, q3);
    out_sc = hix2_h_bits2f(reinterpret_cast<const uint16_t*>(rec + kScaleOff)[g]);
}

template <uint32_t Bits>
__device__ __forceinline__ uint2 qsa_rkv_i8x4_to_h2_pair(uint32_t kw, float sc) {
    constexpr float kBias = (Bits == 8u) ? 0.0f : 0.5f;
    const uint32_t kwu = kw ^ 0x80808080u;
    const float b_off = kBias - 128.0f;
    const float v0 = (static_cast<float>(kwu & 0xFFu) + b_off) * sc;
    const float v1 = (static_cast<float>((kwu >> 8) & 0xFFu) + b_off) * sc;
    const float v2 = (static_cast<float>((kwu >> 16) & 0xFFu) + b_off) * sc;
    const float v3 = (static_cast<float>(kwu >> 24) + b_off) * sc;
    return make_uint2(qsa_rkv_pack_h2(v0, v1), qsa_rkv_pack_h2(v2, v3));
}

// Pure predicate: returns true iff logical key position `kp` is currently stored verbatim in side-slot.
__device__ __forceinline__ bool qsa_rkv_prot_slot(
    uint32_t kp,
    G_CPTR(uint32_t) tags_kh,
    uint32_t sink_rows,
    uint32_t win_cap,
    uint32_t& out_slot) {
    if (tags_kh == nullptr) return false;
    const uint32_t want = kp + 1u;
    if (kp < sink_rows) {
        if (tags_kh[kp] == want) {
            out_slot = kp;
            return true;
        }
        return false;
    }
    if (win_cap > 0u) {
        const uint32_t slot = sink_rows + (kp % win_cap);
        if (tags_kh[slot] == want) {
            out_slot = slot;
            return true;
        }
    }
    return false;
}

template <uint32_t KBits, uint32_t VBits, bool UseHi4, bool IsSplit>
__device__ __forceinline__ void qsa_rkv_attn_impl(
    uint32_t t,
    uint32_t kh,
    uint32_t sp,
    uint32_t num_splits,
    const Hix2Qwen4QsaAttnArgs& a,
    uint64_t partial_ml_va,
    uint64_t partial_acc_va,
    uint64_t side_slot_va,
    uint32_t side_sink_rows,
    uint32_t side_win_cap) {
    constexpr uint32_t kKMode = qsa_rkv_mode_for_bits<KBits>();
    constexpr uint32_t kVMode = qsa_rkv_mode_for_bits<VBits>();
    constexpr uint32_t kKRowU32 = qsa_rkv_rec_u32_d256<KBits>();
    constexpr uint32_t kVRowU32 = qsa_rkv_rec_u32_d256<VBits>();
    constexpr uint32_t kKRowU4 = kKRowU32 >> 2;
    constexpr uint32_t kVRowU4 = kVRowU32 >> 2;
    constexpr uint32_t kKBytes = kKRowU32 << 2;
    constexpr uint32_t kVBytes = kVRowU32 << 2;
    constexpr bool kUseDot8 = (UseHi4 && KBits == 4u && VBits == 4u && hix2_kir::kTargetArch.has_dot8_i4);
    constexpr float kMidBiasK = (KBits == 8u) ? 0.0f : 0.5f;
    constexpr float kMidBiasV = (VBits == 8u) ? 0.0f : 0.5f;
    constexpr float kPVBias = kUseDot8 ? (kMidBiasV - 8.0f) : (kMidBiasV - 128.0f);

    const uint32_t tid = static_cast<uint32_t>(threadIdx.x);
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
    const uint32_t causal_end = (p + 1u < a.seq_len_total) ? (p + 1u) : a.seq_len_total;
    const uint32_t R = a.compress_ratio;
    const bool r_pow2 = (R != 0u) && ((R & (R - 1u)) == 0u);
    const uint32_t r_shift = r_pow2 ? static_cast<uint32_t>(__builtin_ctz(R)) : 0u;
    const bool is_sp = ((a.use_sparse & HIX2_QSA_ATTN_SPARSE_BIT) != 0u) &&
                       (a.sel_blocks_va != 0ull) && (a.sel_counts_va != 0ull) && (R > 0u);
    const uint32_t n_sel = is_sp ? min(a.max_sel_blocks, reinterpret_cast<G_CPTR(uint32_t)>(a.sel_counts_va)[t]) : 0u;
    G_CPTR(uint32_t) sb = is_sp
        ? (reinterpret_cast<G_CPTR(uint32_t)>(a.sel_blocks_va) + static_cast<uint64_t>(t) * a.max_sel_blocks)
        : nullptr;
    const uint32_t sel_items = n_sel * R;
    const uint32_t tail_start = (R > 0u) ? ((r_pow2 ? ((p + 1u) >> r_shift) : ((p + 1u) / R)) * R) : causal_end;
    const uint32_t tail_len = (causal_end > tail_start) ? (causal_end - tail_start) : 0u;
    const uint32_t total_items = is_sp ? (sel_items + tail_len) : causal_end;

    const uint32_t eff_splits = (num_splits > 0u) ? num_splits : 1u;
    const uint32_t per_sp = (total_items + eff_splits - 1u) / eff_splits;
    const uint32_t start = sp * per_sp;
    const uint32_t end = min(total_items, start + per_sp);

    const uint64_t pool_recs = static_cast<uint64_t>(a.num_kv_heads) * a.block_size;
    const uint64_t blk_bytes = pool_recs * (kKBytes + kVBytes);
    const uint64_t v_blk_off = pool_recs * kKBytes;
    const bool blk16 = (a.block_size == 16u);
    G_CPTR(uint32_t) blk_tbl = reinterpret_cast<G_CPTR(uint32_t)>(a.block_table_va);
    G_CPTR(uint8_t) kv_pool = reinterpret_cast<G_CPTR(uint8_t)>(a.kv_pool_va);

    const bool has_side = (side_slot_va != 0ull) &&
                          (side_sink_rows <= kQsaRkvMaxSink) &&
                          (side_win_cap <= kQsaRkvMaxWin) &&
                          ((side_sink_rows + side_win_cap) > 0u);
    const uint32_t n_slots = has_side ? (side_sink_rows + side_win_cap) : 0u;
    G_CPTR(uint16_t) side_k_kh = has_side
        ? (reinterpret_cast<G_CPTR(uint16_t)>(side_slot_va) + static_cast<uint64_t>(kh) * n_slots * 256u)
        : nullptr;
    G_CPTR(uint16_t) side_v_kh = has_side
        ? (reinterpret_cast<G_CPTR(uint16_t)>(side_slot_va) + static_cast<uint64_t>(a.num_kv_heads + kh) * n_slots * 256u)
        : nullptr;
    G_CPTR(uint32_t) tags_kh = has_side
        ? (reinterpret_cast<G_CPTR(uint32_t)>(side_slot_va + static_cast<uint64_t>(a.num_kv_heads) * 2u * n_slots * 512u) +
           static_cast<uint64_t>(kh) * n_slots)
        : nullptr;

    // Double-buffered packed RKV LDS (<= 8.5 KiB even for hi2-8b K+V).
    __shared__ uint32_t s_k[2][kQsaRkvTileK][kKRowU32];
    __shared__ uint32_t s_v[2][kQsaRkvTileK][kVRowU32];
    __shared__ uint8_t s_valid[2][kQsaRkvTileK];
    __shared__ uint32_t s_prot_kp[kQsaRkvMaxSide];

    uint2 qp[2] = { make_uint2(0u, 0u), make_uint2(0u, 0u) };
    float acc[8] = { 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f };
    if (active) {
        G_CPTR(uint16_t) q_ptr = reinterpret_cast<G_CPTR(uint16_t)>(a.q_va) +
            (static_cast<uint64_t>(t) * a.num_q_heads + h) * 256u;
        #pragma unroll
        for (int b = 0; b < 2; ++b) {
            qp[b] = *reinterpret_cast<G_CPTR(uint2)>(q_ptr + static_cast<uint32_t>(b) * 128u + lane * 4u);
        }
    }

    const float attn_scale_l2 = a.attn_scale * HIX2_LOG2E;
    float m_i_l2 = -1.0e30f;
    float l_i = 0.0f;

    auto resolve_kp = [&](uint32_t idx, uint32_t& out_kp) __attribute__((always_inline)) -> bool {
        if (idx >= end) return false;
        if (!is_sp) {
            out_kp = idx;
            return true;
        }
        if (idx < sel_items) {
            const uint32_t s_i = r_pow2 ? (idx >> r_shift) : (idx / R);
            const uint32_t u = r_pow2 ? (idx & (R - 1u)) : (idx - s_i * R);
            const uint32_t kp = sb[s_i] * R + u;
            out_kp = kp;
            return (kp <= p) && (kp < a.seq_len_total);
        }
        out_kp = tail_start + (idx - sel_items);
        return true;
    };

    // Phase 1: Hoist self-verifying S4+W32 exact FP16 tokens BEFORE single FWHT-32 on Q/acc.
    if (has_side && start < end) {
        if (tid < n_slots) s_prot_kp[tid] = 0u;
        __syncthreads();
        if (!is_sp) {
            if (tid < n_slots) {
                const uint32_t tag = tags_kh[tid];
                if (tag != 0u) {
                    const uint32_t kp = tag - 1u;
                    if (kp >= start && kp < end) s_prot_kp[tid] = tag;
                }
            }
        } else {
            for (uint32_t idx = start + tid; idx < end; idx += 256u) {
                uint32_t kp = 0u;
                uint32_t slot = 0u;
                if (resolve_kp(idx, kp) && qsa_rkv_prot_slot(kp, tags_kh, side_sink_rows, side_win_cap, slot)) {
                    s_prot_kp[slot] = kp + 1u;
                }
            }
        }
        __syncthreads();
        if (active) {
            for (uint32_t slot = 0u; slot < n_slots; ++slot) {
                if (s_prot_kp[slot] == 0u) continue;
                G_CPTR(uint16_t) k_src = side_k_kh + static_cast<uint64_t>(slot) * 256u;
                G_CPTR(uint16_t) v_src = side_v_kh + static_cast<uint64_t>(slot) * 256u;
                float dot = 0.0f;
                #pragma unroll
                for (int b = 0; b < 2; ++b) {
                    const uint2 kv = *reinterpret_cast<G_CPTR(uint2)>(k_src + static_cast<uint32_t>(b) * 128u + lane * 4u);
                    dot = hix2_dot2_u32(qp[b].x, kv.x, dot);
                    dot = hix2_dot2_u32(qp[b].y, kv.y, dot);
                }
                const float sc_l2 = hix2_kir::rkv_wave_sum_asc_f32(dot) * attn_scale_l2;
                float w;
                if (sc_l2 > m_i_l2) {
                    const float alpha = (m_i_l2 > -1.0e29f) ? hw_exp2_f32(m_i_l2 - sc_l2) : 0.0f;
                    l_i *= alpha;
                    #pragma unroll
                    for (int i = 0; i < 8; ++i) acc[i] *= alpha;
                    m_i_l2 = sc_l2;
                    w = 1.0f;
                } else {
                    w = hw_exp2_f32(sc_l2 - m_i_l2);
                }
                l_i += w;
                #pragma unroll
                for (int b = 0; b < 2; ++b) {
                    const uint2 vv = *reinterpret_cast<G_CPTR(uint2)>(v_src + static_cast<uint32_t>(b) * 128u + lane * 4u);
                    float v0, v1, v2, v3;
                    hix2_unpack_h2_word(vv.x, v0, v1);
                    hix2_unpack_h2_word(vv.y, v2, v3);
                    acc[b * 4 + 0] = fmaf(w, v0, acc[b * 4 + 0]);
                    acc[b * 4 + 1] = fmaf(w, v1, acc[b * 4 + 1]);
                    acc[b * 4 + 2] = fmaf(w, v2, acc[b * 4 + 2]);
                    acc[b * 4 + 3] = fmaf(w, v3, acc[b * 4 + 3]);
                }
            }
        }
        __syncthreads();
    }

    // Phase 2: Double-buffered compressed HI2-KV / HI4-KV in rotated FWHT-32 basis.
    if (start < end) {
        if (active) {
            #pragma unroll
            for (int b = 0; b < 2; ++b) {
                const uint32_t g = static_cast<uint32_t>(b) * 4u + g_in_b;
                float q0, q1, q2, q3;
                hix2_unpack_h2_word(qp[b].x, q0, q1);
                hix2_unpack_h2_word(qp[b].y, q2, q3);
                qsa_rkv_fwht32_fwd_b4(q0, q1, q2, q3, g, lane);
                qp[b] = make_uint2(qsa_rkv_pack_h2(q0, q1), qsa_rkv_pack_h2(q2, q3));
                qsa_rkv_fwht32_fwd_b4(acc[b * 4 + 0], acc[b * 4 + 1], acc[b * 4 + 2], acc[b * 4 + 3], g, lane);
            }
        }

        int32_t q_i8[2] = { 0, 0 };
        uint32_t q_hi_u32[2] = { 0u, 0u };
        uint32_t q_lo_u32[2] = { 0u, 0u };
        float q_sc[2] = { 0.0f, 0.0f };
        float q_bias[2] = { 0.0f, 0.0f };
        float zp_acc[2] = { 0.0f, 0.0f };
        if constexpr (UseHi4) {
            if (active) {
                #pragma unroll
                for (int b = 0; b < 2; ++b) {
                    float q0, q1, q2, q3;
                    hix2_unpack_h2_word(qp[b].x, q0, q1);
                    hix2_unpack_h2_word(qp[b].y, q2, q3);
                    float fsum_unused = 0.0f;
                    const float amax = __builtin_bit_cast(float, hix2_group8_absmax_and_sum(q0, q1, q2, q3, fsum_unused));
                    if constexpr (kUseDot8) {
                        // Exact Q8 = 16*q_hi + q_lo with q_lo in [-8, 7], q_hi in [-7, 7].
                        q_sc[b] = amax * (1.0f / 119.0f) * attn_scale_l2;
                        const float inv = (amax > 0.0f) ? (119.0f / amax) : 0.0f;
                        const int32_t qi0 = max(-120, min(119, static_cast<int32_t>(rintf(q0 * inv))));
                        const int32_t qi1 = max(-120, min(119, static_cast<int32_t>(rintf(q1 * inv))));
                        const int32_t qi2 = max(-120, min(119, static_cast<int32_t>(rintf(q2 * inv))));
                        const int32_t qi3 = max(-120, min(119, static_cast<int32_t>(rintf(q3 * inv))));
                        const int32_t lo0 = ((qi0 + 8) & 15) - 8;
                        const int32_t lo1 = ((qi1 + 8) & 15) - 8;
                        const int32_t lo2 = ((qi2 + 8) & 15) - 8;
                        const int32_t lo3 = ((qi3 + 8) & 15) - 8;
                        const int32_t hi0 = (qi0 - lo0) >> 4;
                        const int32_t hi1 = (qi1 - lo1) >> 4;
                        const int32_t hi2 = (qi2 - lo2) >> 4;
                        const int32_t hi3 = (qi3 - lo3) >> 4;
                        const uint32_t lo16 = (static_cast<uint32_t>(lo0) & 15u) |
                                              ((static_cast<uint32_t>(lo1) & 15u) << 4) |
                                              ((static_cast<uint32_t>(lo2) & 15u) << 8) |
                                              ((static_cast<uint32_t>(lo3) & 15u) << 12);
                        const uint32_t hi16 = (static_cast<uint32_t>(hi0) & 15u) |
                                              ((static_cast<uint32_t>(hi1) & 15u) << 4) |
                                              ((static_cast<uint32_t>(hi2) & 15u) << 8) |
                                              ((static_cast<uint32_t>(hi3) & 15u) << 12);
                        q_lo_u32[b] = lo16 | (hix2_kir::shfl_xor_u32<1>(lo16) << 16);
                        q_hi_u32[b] = hi16 | (hix2_kir::shfl_xor_u32<1>(hi16) << 16);
                        const float qb_self = kMidBiasK * ((q0 + q1) + (q2 + q3)) * attn_scale_l2;
                        q_bias[b] = qb_self + hix2_kir::shfl_xor_f32<1>(qb_self);
                    } else {
                        q_sc[b] = amax * (1.0f / 127.0f) * attn_scale_l2;
                        q_bias[b] = kMidBiasK * ((q0 + q1) + (q2 + q3)) * attn_scale_l2;
                        const float inv = (amax > 0.0f) ? (127.0f / amax) : 0.0f;
                        q_i8[b] = static_cast<int32_t>(hix2_pack_i8x4_from_f(q0, q1, q2, q3, inv));
                    }
                }
            }
        }

        // Cooperative prefetch: each wave loads 1 key (K + V packed uint4s).
        auto prefetch_kv = [&](uint32_t buf, uint32_t idx, uint4& pf0, uint32_t& pv) __attribute__((always_inline)) {
            pf0 = make_uint4(0u, 0u, 0u, 0u);
            pv = 0u;
            uint32_t kp = 0u;
            if (!resolve_kp(idx, kp)) return;
            if (has_side) {
                uint32_t dummy = 0u;
                if (qsa_rkv_prot_slot(kp, tags_kh, side_sink_rows, side_win_cap, dummy)) return;
            }
            uint32_t pb = blk_tbl[blk16 ? (kp >> 4) : (kp / a.block_size)];
            if (a.kv_res_va != 0ull) {
                const int32_t m = reinterpret_cast<G_CPTR(int32_t)>(a.kv_res_va)[pb];
                if (m < 0) return;
                pb = static_cast<uint32_t>(m);
            }
            pv = 1u;
            const uint32_t ps = blk16 ? (kp & 15u) : (kp % a.block_size);
            const uint64_t intra = static_cast<uint64_t>(kh) * a.block_size + ps;
            G_CPTR(uint8_t) blk_base = kv_pool + static_cast<uint64_t>(pb) * blk_bytes;
            G_CPTR(uint4) k_src = reinterpret_cast<G_CPTR(uint4)>(blk_base + intra * kKBytes);
            G_CPTR(uint4) v_src = reinterpret_cast<G_CPTR(uint4)>(blk_base + v_blk_off + intra * kVBytes);
            if (lane < kKRowU4) {
                pf0 = k_src[lane];
            } else if (lane < kKRowU4 + kVRowU4) {
                pf0 = v_src[lane - kKRowU4];
            }
            if constexpr (kKRowU4 + kVRowU4 > 32u) {
                // hi2-8b tail (2 uint4s) written straight into disjoint nxt_buf LDS.
                const uint32_t v_tail = lane + 32u - kKRowU4;
                if (v_tail < kVRowU4) {
                    *reinterpret_cast<uint4*>(&s_v[buf][wave][v_tail * 4u]) = v_src[v_tail];
                }
            }
        };

        auto store_kv_lds = [&](uint32_t buf, const uint4& pf0, uint32_t pv) __attribute__((always_inline)) {
            if (lane == 0u) s_valid[buf][wave] = static_cast<uint8_t>(pv);
            if (pv == 0u) return;
            if (lane < kKRowU4) {
                *reinterpret_cast<uint4*>(&s_k[buf][wave][lane * 4u]) = pf0;
            } else if (lane < kKRowU4 + kVRowU4) {
                *reinterpret_cast<uint4*>(&s_v[buf][wave][(lane - kKRowU4) * 4u]) = pf0;
            }
        };

        uint4 pf0;
        uint32_t pv = 0u;
        prefetch_kv(0u, start + wave, pf0, pv);
        store_kv_lds(0u, pf0, pv);
        __syncthreads();

        uint32_t cur_buf = 0u;
        for (uint32_t base = start; base < end; base += kQsaRkvTileK) {
            const uint32_t nxt_buf = cur_buf ^ 1u;
            const bool has_next = (base + kQsaRkvTileK < end);
            if (has_next) {
                prefetch_kv(nxt_buf, base + kQsaRkvTileK + wave, pf0, pv);
            }
            if (active) {
                const uint32_t rem = end - base;
                const uint32_t tile_n = (rem < kQsaRkvTileK) ? rem : kQsaRkvTileK;
                for (uint32_t kt = 0u; kt < tile_n; ++kt) {
                    if (s_valid[cur_buf][kt] == 0u) continue;
                    const uint8_t* k_rec = reinterpret_cast<const uint8_t*>(&s_k[cur_buf][kt][0]);
                    const uint8_t* v_rec = reinterpret_cast<const uint8_t*>(&s_v[cur_buf][kt][0]);

                    float sc_l2;
                    if constexpr (UseHi4) {
                        float d_acc = 0.0f;
                        #pragma unroll
                        for (int b = 0; b < 2; ++b) {
                            const uint32_t g = static_cast<uint32_t>(b) * 4u + g_in_b;
                            if constexpr (kUseDot8) {
                                if ((tl & 1u) == 0u) {
                                    const uint32_t k_u32 = *reinterpret_cast<const uint32_t*>(k_rec + g * 16u + (tl >> 1) * 4u);
                                    const float ksc = hix2_h_bits2f(reinterpret_cast<const uint16_t*>(k_rec + 128u)[g]);
                                    const int32_t gd = hix2_kir::kir_dot8_i4(q_hi_u32[b], k_u32, 0) * 16 +
                                                       hix2_kir::kir_dot8_i4(q_lo_u32[b], k_u32, 0);
                                    d_acc = fmaf(ksc, fmaf(q_sc[b], static_cast<float>(gd), q_bias[b]), d_acc);
                                }
                            } else {
                                uint32_t kw = 0u;
                                float ksc = 0.0f;
                                qsa_rkv_decode_x4_i8_lds<KBits>(k_rec, g, tl, kw, ksc);
                                const int32_t gd = hix2_kir::kir_dot4_i8(q_i8[b], static_cast<int32_t>(kw), 0);
                                d_acc = fmaf(ksc, fmaf(q_sc[b], static_cast<float>(gd), q_bias[b]), d_acc);
                            }
                        }
                        sc_l2 = hix2_kir::rkv_wave_sum_asc_f32(d_acc);
                    } else {
                        float dot = 0.0f;
                        #pragma unroll
                        for (int b = 0; b < 2; ++b) {
                            const uint32_t g = static_cast<uint32_t>(b) * 4u + g_in_b;
                            uint32_t kw = 0u;
                            float ksc = 0.0f;
                            qsa_rkv_decode_x4_i8_lds<KBits>(k_rec, g, tl, kw, ksc);
                            const uint2 kh2 = qsa_rkv_i8x4_to_h2_pair<KBits>(kw, ksc);
                            dot = hix2_dot2_u32(qp[b].x, kh2.x, dot);
                            dot = hix2_dot2_u32(qp[b].y, kh2.y, dot);
                        }
                        sc_l2 = hix2_kir::rkv_wave_sum_asc_f32(dot) * attn_scale_l2;
                    }

                    float w;
                    if (sc_l2 > m_i_l2) {
                        const float alpha = (m_i_l2 > -1.0e29f) ? hw_exp2_f32(m_i_l2 - sc_l2) : 0.0f;
                        l_i *= alpha;
                        #pragma unroll
                        for (int i = 0; i < 8; ++i) acc[i] *= alpha;
                        if constexpr (UseHi4) {
                            #pragma unroll
                            for (int b = 0; b < 2; ++b) zp_acc[b] *= alpha;
                        }
                        m_i_l2 = sc_l2;
                        w = 1.0f;
                    } else {
                        w = hw_exp2_f32(sc_l2 - m_i_l2);
                    }
                    l_i += w;

                    #pragma unroll
                    for (int b = 0; b < 2; ++b) {
                        const uint32_t g = static_cast<uint32_t>(b) * 4u + g_in_b;
                        if constexpr (kUseDot8) {
                            const uint16_t pk = *reinterpret_cast<const uint16_t*>(v_rec + g * 16u + tl * 2u);
                            const float vsc = hix2_h_bits2f(reinterpret_cast<const uint16_t*>(v_rec + 128u)[g]);
                            const float w_sc = w * vsc;
                            zp_acc[b] = fmaf(w_sc, kPVBias, zp_acc[b]);
                            const uint32_t ku = static_cast<uint32_t>(pk) ^ 0x8888u;
                            acc[b * 4 + 0] = fmaf(w_sc, static_cast<float>(ku & 15u), acc[b * 4 + 0]);
                            acc[b * 4 + 1] = fmaf(w_sc, static_cast<float>((ku >> 4) & 15u), acc[b * 4 + 1]);
                            acc[b * 4 + 2] = fmaf(w_sc, static_cast<float>((ku >> 8) & 15u), acc[b * 4 + 2]);
                            acc[b * 4 + 3] = fmaf(w_sc, static_cast<float>((ku >> 12) & 15u), acc[b * 4 + 3]);
                        } else if constexpr (UseHi4) {
                            uint32_t vw = 0u;
                            float vsc = 0.0f;
                            qsa_rkv_decode_x4_i8_lds<VBits>(v_rec, g, tl, vw, vsc);
                            const float w_sc = w * vsc;
                            zp_acc[b] = fmaf(w_sc, kPVBias, zp_acc[b]);
                            const uint32_t vwu = vw ^ 0x80808080u;
                            acc[b * 4 + 0] = fmaf(w_sc, static_cast<float>(vwu & 0xFFu), acc[b * 4 + 0]);
                            acc[b * 4 + 1] = fmaf(w_sc, static_cast<float>((vwu >> 8) & 0xFFu), acc[b * 4 + 1]);
                            acc[b * 4 + 2] = fmaf(w_sc, static_cast<float>((vwu >> 16) & 0xFFu), acc[b * 4 + 2]);
                            acc[b * 4 + 3] = fmaf(w_sc, static_cast<float>(vwu >> 24), acc[b * 4 + 3]);
                        } else {
                            uint32_t vw = 0u;
                            float vsc = 0.0f;
                            qsa_rkv_decode_x4_i8_lds<VBits>(v_rec, g, tl, vw, vsc);
                            const uint2 vh2 = qsa_rkv_i8x4_to_h2_pair<VBits>(vw, vsc);
                            float v0, v1, v2, v3;
                            hix2_unpack_h2_word(vh2.x, v0, v1);
                            hix2_unpack_h2_word(vh2.y, v2, v3);
                            acc[b * 4 + 0] = fmaf(w, v0, acc[b * 4 + 0]);
                            acc[b * 4 + 1] = fmaf(w, v1, acc[b * 4 + 1]);
                            acc[b * 4 + 2] = fmaf(w, v2, acc[b * 4 + 2]);
                            acc[b * 4 + 3] = fmaf(w, v3, acc[b * 4 + 3]);
                        }
                    }
                }
            }
            if (has_next) {
                store_kv_lds(nxt_buf, pf0, pv);
                __syncthreads();
            }
            cur_buf = nxt_buf;
        }

        if (active) {
            if constexpr (UseHi4) {
                #pragma unroll
                for (int b = 0; b < 2; ++b) {
                    const float zb = zp_acc[b];
                    acc[b * 4 + 0] += zb;
                    acc[b * 4 + 1] += zb;
                    acc[b * 4 + 2] += zb;
                    acc[b * 4 + 3] += zb;
                }
            }
            #pragma unroll
            for (int b = 0; b < 2; ++b) {
                const uint32_t g = static_cast<uint32_t>(b) * 4u + g_in_b;
                qsa_rkv_fwht32_inv_b4(acc[b * 4 + 0], acc[b * 4 + 1], acc[b * 4 + 2], acc[b * 4 + 3], g, lane);
            }
        }
    }

    if (!active) return;

    if constexpr (!IsSplit) {
        // hix2_qwen4_qsa_gate_store_w32 expects lane holding contiguous 8 elems at lane*8?
        // Verify: in qwen4_qsa.hip, gate_store_w32 indexes uint4[lane], i.e. 8 contiguous f16s!
        // Our lane holds b=0 (lane*4 + 0..3) and b=1 (128 + lane*4 + 0..3), so write uint2 directly.
        const uint64_t q_off = (static_cast<uint64_t>(t) * a.num_q_heads + h) * 256u;
        const float inv_l = (l_i > 0.0f) ? __builtin_amdgcn_rcpf(l_i) : 0.0f;
        G_CPTR(uint16_t) g_ptr = reinterpret_cast<G_CPTR(uint16_t)>(a.gate_va) + q_off;
        G_PTR(uint16_t) o_ptr = reinterpret_cast<G_PTR(uint16_t)>(a.out_va) + q_off;
        #pragma unroll
        for (int b = 0; b < 2; ++b) {
            const uint32_t d = static_cast<uint32_t>(b) * 128u + lane * 4u;
            const uint2 gv = *reinterpret_cast<G_CPTR(uint2)>(g_ptr + d);
            float g0, g1, g2, g3;
            hix2_unpack_h2_word(gv.x, g0, g1);
            hix2_unpack_h2_word(gv.y, g2, g3);
            const float s0 = __builtin_amdgcn_rcpf(1.0f + hw_exp2_f32(-g0 * HIX2_LOG2E));
            const float s1 = __builtin_amdgcn_rcpf(1.0f + hw_exp2_f32(-g1 * HIX2_LOG2E));
            const float s2 = __builtin_amdgcn_rcpf(1.0f + hw_exp2_f32(-g2 * HIX2_LOG2E));
            const float s3 = __builtin_amdgcn_rcpf(1.0f + hw_exp2_f32(-g3 * HIX2_LOG2E));
            *reinterpret_cast<G_PTR(uint2)>(o_ptr + d) = make_uint2(
                qsa_rkv_pack_h2((acc[b * 4 + 0] * inv_l) * s0, (acc[b * 4 + 1] * inv_l) * s1),
                qsa_rkv_pack_h2((acc[b * 4 + 2] * inv_l) * s2, (acc[b * 4 + 3] * inv_l) * s3));
        }
    } else {
        // Matches hix2_qwen4_qsa_attn_reduce_f16 layout: partial_ml[hs*2], partial_acc[hs*256 + d].
        const uint64_t hs_idx = (static_cast<uint64_t>(t) * a.num_q_heads + h) * eff_splits + sp;
        if (lane == 0u) {
            G_PTR(float) ml = reinterpret_cast<G_PTR(float)>(partial_ml_va) + hs_idx * 2u;
            ml[0] = (l_i > 0.0f) ? (m_i_l2 * kQsaRkvLn2) : -1.0e30f;
            ml[1] = l_i;
        }
        G_PTR(float) po = reinterpret_cast<G_PTR(float)>(partial_acc_va) + hs_idx * 256u;
        #pragma unroll
        for (int b = 0; b < 2; ++b) {
            const uint32_t d = static_cast<uint32_t>(b) * 128u + lane * 4u;
            *reinterpret_cast<G_PTR(float4)>(po + d) = make_float4(
                acc[b * 4 + 0], acc[b * 4 + 1], acc[b * 4 + 2], acc[b * 4 + 3]);
        }
    }
}

template <uint32_t KBits, uint32_t VBits, bool UseHi4>
__device__ __forceinline__ void qsa_rkv_attn_nonsplit_entry(const Hix2Qwen4QsaAttnRkvArgs& args) {
    const Hix2Qwen4QsaAttnArgs& a = args.base;
    const uint32_t t = static_cast<uint32_t>(blockIdx.x);
    const uint32_t kh = static_cast<uint32_t>(blockIdx.y);
    if (kh >= a.num_kv_heads || a.head_dim != 256u || a.num_kv_heads == 0u) return;
    if (t >= a.m_tokens) {
        const uint32_t gqa = a.num_q_heads / a.num_kv_heads;
        const uint32_t tid = static_cast<uint32_t>(threadIdx.x);
        G_PTR(uint16_t) out_t = reinterpret_cast<G_PTR(uint16_t)>(a.out_va) +
            (static_cast<uint64_t>(t) * a.num_q_heads + static_cast<uint64_t>(kh) * gqa) * 256u;
        for (uint32_t qh = 0u; qh < gqa; ++qh) {
            out_t[static_cast<uint64_t>(qh) * 256u + tid] = 0u;
        }
        return;
    }
    qsa_rkv_attn_impl<KBits, VBits, UseHi4, false>(
        t, kh, 0u, 1u, a, 0ull, 0ull, args.side_slot_va, args.side_sink_rows, args.side_win_cap);
}

} // namespace

// Prep/append for Qwen4 QSA under HI2-KV (D=256, optional race-free S4+W32 FP16 side-slot).
// Grid: (m_tokens, num_q_heads + num_kv_heads, 1), Block: (128, 1, 1).
extern "C" __global__ __launch_bounds__(128)
void hix2_qwen4_qsa_prep_rkv(Hix2Qwen4QsaPrepRkvArgs rargs) {
    const Hix2Qwen4QsaPrepArgs& args = rargs.base;
    const uint32_t t = static_cast<uint32_t>(blockIdx.x);
    const uint32_t by = static_cast<uint32_t>(blockIdx.y);
    if (t >= args.m_tokens || by >= (args.num_q_heads + args.num_kv_heads) || args.head_dim != 256u ||
        args.rotary_dim > 128u || (args.rotary_dim & 1u) != 0u || !qsa_rkv_valid_mode(args.kv_mode)) return;

    const uint32_t tid = static_cast<uint32_t>(threadIdx.x);
    const uint32_t wave = tid >> 5;
    const uint32_t lane = tid & 31u;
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
        const float inv_rms = rsqrtf(hix2_block_sum_128_f32(x0 * x0 + x1 * x1, static_cast<int>(wave), static_cast<int>(lane), s_red) / 256.0f + args.eps);
        float r0 = hix2_round_f16_f((x0 * inv_rms) * (1.0f + hix2_h_bits2f(nw[idx0])));
        float r1 = hix2_round_f16_f((x1 * inv_rms) * (1.0f + hix2_h_bits2f(nw[idx1])));
        hix2_apply_partial_neox_mrope_128(tid, pos, args.mrope_pos_va, args.mrope_len, args.rope_delta, args.rotary_dim, args.rope_theta, r0, r1);
        q_out[idx0] = hix2_f2h_bits(r0);
        q_out[idx1] = hix2_f2h_bits(r1);
        return;
    }

    const uint32_t kh = by - args.num_q_heads;
    const uint64_t kv_in_off = (static_cast<uint64_t>(t) * args.num_kv_heads + kh) * 256u;
    G_CPTR(uint16_t) k_ptr = reinterpret_cast<G_CPTR(uint16_t)>(args.k_va) + kv_in_off;
    G_CPTR(uint16_t) v_ptr = reinterpret_cast<G_CPTR(uint16_t)>(args.v_va) + kv_in_off;
    G_CPTR(uint16_t) nw = reinterpret_cast<G_CPTR(uint16_t)>(args.k_norm_w_va);
    G_CPTR(uint32_t) blk_tbl = reinterpret_cast<G_CPTR(uint32_t)>(args.block_table_va);

    const float x0 = hix2_h_bits2f(k_ptr[idx0]);
    const float x1 = hix2_h_bits2f(k_ptr[idx1]);
    const float inv_rms = rsqrtf(hix2_block_sum_128_f32(x0 * x0 + x1 * x1, static_cast<int>(wave), static_cast<int>(lane), s_red) / 256.0f + args.eps);
    float r0 = hix2_round_f16_f((x0 * inv_rms) * (1.0f + hix2_h_bits2f(nw[idx0])));
    float r1 = hix2_round_f16_f((x1 * inv_rms) * (1.0f + hix2_h_bits2f(nw[idx1])));
    hix2_apply_partial_neox_mrope_128(tid, pos, args.mrope_pos_va, args.mrope_len, args.rope_delta, args.rotary_dim, args.rope_theta, r0, r1);

    // Stage rotated-ready FP16 K into LDS so each Wave32 owns contiguous g32 groups.
    s_kv_stage[idx0] = hix2_f2h_bits(r0);
    s_kv_stage[idx1] = hix2_f2h_bits(r1);
    __syncthreads();

    // Optional race-free S4+W32 exact FP16 side-slot write.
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
                G_PTR(uint16_t) k_dst_s = reinterpret_cast<G_PTR(uint16_t)>(rargs.side_slot_va) +
                    (static_cast<uint64_t>(kh) * n_slots + slot) * 256u;
                G_PTR(uint16_t) v_dst_s = reinterpret_cast<G_PTR(uint16_t)>(rargs.side_slot_va) +
                    (static_cast<uint64_t>(args.num_kv_heads + kh) * n_slots + slot) * 256u;
                reinterpret_cast<G_PTR(uint4)>(k_dst_s)[tid] = reinterpret_cast<const uint4*>(s_kv_stage)[tid];
                reinterpret_cast<G_PTR(uint4)>(v_dst_s)[tid] = reinterpret_cast<G_CPTR(uint4)>(v_ptr)[tid];
            }
            if (tid == 0u) {
                G_PTR(uint32_t) tags = reinterpret_cast<G_PTR(uint32_t)>(
                    rargs.side_slot_va + static_cast<uint64_t>(args.num_kv_heads) * 2u * n_slots * 512u);
                tags[static_cast<uint64_t>(kh) * n_slots + slot] = pos + 1u;
            }
        }
    }

    const uint32_t blk = blk_tbl[pos / args.block_size];
    const uint32_t ps = pos % args.block_size;
    const uint64_t pool_recs = static_cast<uint64_t>(args.num_kv_heads) * args.block_size;
    const uint32_t k_mode = qsa_rkv_k_mode(args.kv_mode);
    const uint32_t v_mode = qsa_rkv_v_mode(args.kv_mode);
    const uint64_t k_rec_b = hix2_kir::rkv_record_bytes(k_mode, 256u);
    const uint64_t v_rec_b = hix2_kir::rkv_record_bytes(v_mode, 256u);
    const uint64_t blk_bytes = pool_recs * (k_rec_b + v_rec_b);
    const uint64_t v_blk_off = pool_recs * k_rec_b;
    const uint64_t intra_rec = static_cast<uint64_t>(kh) * args.block_size + ps;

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
    const bool has_host = (args.kv_host_pool_va != 0ull) && (blk < args.kv_stream_blocks);

    const uint32_t g0 = wave;
    const uint32_t g1 = wave + 4u;
    const float k0 = hix2_kir::rkv_fwht32_fwd(hix2_h_bits2f(s_kv_stage[g0 * 32u + lane]), lane, g0);
    const float k1 = hix2_kir::rkv_fwht32_fwd(hix2_h_bits2f(s_kv_stage[g1 * 32u + lane]), lane, g1);
    const float v0 = hix2_kir::rkv_fwht32_fwd(hix2_h_bits2f(v_ptr[g0 * 32u + lane]), lane, g0);
    const float v1 = hix2_kir::rkv_fwht32_fwd(hix2_h_bits2f(v_ptr[g1 * 32u + lane]), lane, g1);

    if (v_blk >= 0) {
        G_PTR(uint8_t) base_d = reinterpret_cast<G_PTR(uint8_t)>(args.kv_pool_va) + static_cast<uint64_t>(v_blk) * blk_bytes;
        G_PTR(uint8_t) k_dst = base_d + intra_rec * k_rec_b;
        G_PTR(uint8_t) v_dst = base_d + v_blk_off + intra_rec * v_rec_b;
        hix2_kir::rkv_encode_group32(k0, lane, g0, 256u, k_mode, k_dst);
        hix2_kir::rkv_encode_group32(k1, lane, g1, 256u, k_mode, k_dst);
        hix2_kir::rkv_encode_group32(v0, lane, g0, 256u, v_mode, v_dst);
        hix2_kir::rkv_encode_group32(v1, lane, g1, 256u, v_mode, v_dst);
    }
    if (has_host) {
        G_PTR(uint8_t) base_h = reinterpret_cast<G_PTR(uint8_t)>(args.kv_host_pool_va) + static_cast<uint64_t>(blk) * blk_bytes;
        G_PTR(uint8_t) k_dst_h = base_h + intra_rec * k_rec_b;
        G_PTR(uint8_t) v_dst_h = base_h + v_blk_off + intra_rec * v_rec_b;
        hix2_kir::rkv_encode_group32(k0, lane, g0, 256u, k_mode, k_dst_h);
        hix2_kir::rkv_encode_group32(k1, lane, g1, 256u, k_mode, k_dst_h);
        hix2_kir::rkv_encode_group32(v0, lane, g0, 256u, v_mode, v_dst_h);
        hix2_kir::rkv_encode_group32(v1, lane, g1, 256u, v_mode, v_dst_h);
    }
}

#define DEFINE_QSA_RKV_PAIR(SUFFIX, KBITS, VBITS, USE_HI4)                                        \
    extern "C" __global__ KIR_LAUNCH_BOUNDS_W32(256, 12)                                          \
    void hix2_qwen4_qsa_attn_rkv_##SUFFIX(Hix2Qwen4QsaAttnRkvArgs args) {                         \
        qsa_rkv_attn_nonsplit_entry<KBITS, VBITS, USE_HI4>(args);                                 \
    }                                                                                             \
    extern "C" __global__ KIR_LAUNCH_BOUNDS_W32(256, 12)                                          \
    void hix2_qwen4_qsa_attn_split_rkv_##SUFFIX(Hix2Qwen4QsaAttnSplitRkvArgs args) {              \
        const Hix2Qwen4QsaAttnSplitArgs& sa = args.base;                                          \
        const uint32_t t = static_cast<uint32_t>(blockIdx.x);                                     \
        const uint32_t kh = static_cast<uint32_t>(blockIdx.y);                                    \
        const uint32_t sp = static_cast<uint32_t>(blockIdx.z);                                    \
        if (t >= sa.m_tokens || kh >= sa.num_kv_heads || sp >= sa.num_splits ||                   \
            sa.head_dim != 256u || sa.num_kv_heads == 0u) return;                                 \
        Hix2Qwen4QsaAttnArgs a{};                                                                 \
        a.q_va = sa.q_va;                                                                         \
        a.kv_pool_va = sa.kv_pool_va;                                                             \
        a.block_table_va = sa.block_table_va;                                                     \
        a.sel_blocks_va = sa.sel_blocks_va;                                                       \
        a.sel_counts_va = sa.sel_counts_va;                                                       \
        a.m_tokens = sa.m_tokens;                                                                 \
        a.pos_start = sa.pos_start;                                                               \
        a.seq_len_total = sa.seq_len_total;                                                       \
        a.num_q_heads = sa.num_q_heads;                                                           \
        a.num_kv_heads = sa.num_kv_heads;                                                         \
        a.head_dim = sa.head_dim;                                                                 \
        a.block_size = sa.block_size;                                                             \
        a.compress_ratio = sa.compress_ratio;                                                     \
        a.max_sel_blocks = sa.max_sel_blocks;                                                     \
        a.use_sparse = sa.use_sparse;                                                             \
        a.attn_scale = sa.attn_scale;                                                             \
        a.kv_mode = sa.kv_mode;                                                                   \
        a.kv_res_va = sa.kv_res_va;                                                               \
        qsa_rkv_attn_impl<KBITS, VBITS, USE_HI4, true>(                                           \
            t, kh, sp, sa.num_splits, a, sa.partial_ml_va, sa.partial_acc_va,                     \
            args.side_slot_va, args.side_sink_rows, args.side_win_cap);                           \
    }

DEFINE_QSA_RKV_PAIR(8b, 8u, 8u, false)
DEFINE_QSA_RKV_PAIR(6b, 6u, 6u, false)
DEFINE_QSA_RKV_PAIR(5b, 6u, 4u, false)
DEFINE_QSA_RKV_PAIR(4b, 4u, 4u, false)
DEFINE_QSA_RKV_PAIR(hi4, 4u, 4u, true)
#undef DEFINE_QSA_RKV_PAIR

// ---------------------------------------------------------------------------
// High-throughput BR=4, BC=32, pure-sdot4 (QK^T + PV) HI2-KV/HI4-KV prefill.
// Ports the proven bm16_p1_f16 RDNA2 algorithm (2.66 ms/call):
//   - 2 Q rows/thread (half16=0/1) with DPP row_xor<1> sharing K/V LDS reads
//   - K+V DRAM prefetched together (packed V in regs hides DRAM behind QK^T)
//   - kWinBlks=8192 sparse window (8x fewer sel_blocks scans vs 1024)
//   - Bank-conflict-free padded s_k_meta_i8/s_v_meta_i8[8][36], sP_f32[32][40]
//   - Register-only online softmax (m_mine, l_mine) -> 3 barriers/tile
//   - Half-vector (16-elem + 1 DPP row_xor<1>) FWHT-32 on Q (start) and O (end)
// ---------------------------------------------------------------------------

namespace {

constexpr uint32_t kRkvPfBC = 32u;
constexpr uint32_t kRkvPfD = 256u;
constexpr uint32_t kRkvPfRows = 32u;
constexpr uint32_t kRkvPfThreads = 256u;
constexpr uint32_t kRkvPfWaves = 8u;
constexpr uint32_t kRkvPfWinBlks = 8192u;
constexpr uint32_t kRkvPfStepBlks = 256u;
constexpr uint32_t kRkvPfCompCap = 264u;
constexpr uint32_t kRkvPfKI8StrideU32 = 68u;
constexpr uint32_t kRkvPfSStride = 40u;

struct alignas(16) QsaRkvPfBm16Lds {
    union {
        struct {
            alignas(16) uint32_t sK_i8[kRkvPfBC * kRkvPfKI8StrideU32];
            alignas(16) uint32_t s_k_meta_i8[8][36];
        };
        struct {
            alignas(16) uint32_t sV_i8_t[32][8][8];
            alignas(16) uint32_t s_v_meta_i8[8][36];
        };
    } sKV;
    alignas(16) float sP_f32[kRkvPfRows][kRkvPfSStride];
    alignas(16) uint32_t s_blk_mask_u32[kRkvPfWinBlks / 4u];
    uint32_t s_comp_blk[kRkvPfCompCap];
    uint32_t s_kp[kRkvPfBC];
    uint16_t s_km[kRkvPfBC];
    uint32_t s_wave_scan[kRkvPfWaves];
    uint32_t s_tail_sel_u32[8];
    QsaPrefillParams params;
    QsaPrefillSparseState sp_st;
};

template <int Mask>
__device__ __forceinline__ float qsa_rkv_dpp_row_max_f32(float v) {
    return fmaxf(v, hix2_qsa_dpp_row_xor_f32<Mask>(v));
}

__device__ __forceinline__ uint32_t qsa_rkv_pack_i8x4_f16x2(uint32_t h01, uint32_t h23, float inv) {
    const v2h v01 = __builtin_bit_cast(v2h, h01);
    const v2h v23 = __builtin_bit_cast(v2h, h23);
    const uint32_t u0 = __float_as_uint(fmaf(static_cast<float>(v01[0]), inv, 12582912.0f));
    const uint32_t u1 = __float_as_uint(fmaf(static_cast<float>(v01[1]), inv, 12582912.0f));
    const uint32_t u2 = __float_as_uint(fmaf(static_cast<float>(v23[0]), inv, 12582912.0f));
    const uint32_t u3 = __float_as_uint(fmaf(static_cast<float>(v23[1]), inv, 12582912.0f));
    const uint32_t b01 = __builtin_amdgcn_perm(u1, u0, 0x0400u);
    const uint32_t b23 = __builtin_amdgcn_perm(u3, u2, 0x0400u);
    return __builtin_amdgcn_perm(b23, b01, 0x05040100u);
}

__device__ __forceinline__ uint32_t qsa_rkv_udiv_u32_rcp(uint32_t n, uint32_t d) {
    const float inv = __builtin_amdgcn_rcpf(static_cast<float>(d));
    uint32_t q = static_cast<uint32_t>(static_cast<float>(n) * inv);
    const uint32_t prod = q * d;
    if (prod > n) --q;
    else if (n - prod >= d) ++q;
    return q;
}

__device__ __forceinline__ void qsa_rkv_fwht32_half16(float x[16], uint32_t half16) {
    #pragma unroll
    for (int s = 1; s < 16; s <<= 1) {
        #pragma unroll
        for (int i = 0; i < 16; i += 2 * s) {
            #pragma unroll
            for (int j = 0; j < s; ++j) {
                const float a = x[i + j];
                const float b = x[i + j + s];
                x[i + j] = a + b;
                x[i + j + s] = a - b;
            }
        }
    }
    #pragma unroll
    for (int i = 0; i < 16; ++i) {
        const float peer = hix2_qsa_dpp_row_xor_f32<1>(x[i]);
        const float y = (half16 == 0u) ? (x[i] + peer) : (peer - x[i]);
        x[i] = y * hix2_kir::kRkvInvSqrt32;
    }
}

__device__ __forceinline__ void qsa_rkv_flip_signs_half16(float x[16], uint32_t g, uint32_t half16) {
    const uint32_t w = hix2_kir::rkv_sign_word(g) >> (half16 * 16u);
    #pragma unroll
    for (int i = 0; i < 16; ++i) {
        x[i] = __uint_as_float(__float_as_uint(x[i]) ^ (((w >> i) & 1u) << 31));
    }
}

__device__ __forceinline__ void qsa_rkv_fwht32_fwd_half16(float x[16], uint32_t g, uint32_t half16) {
    qsa_rkv_flip_signs_half16(x, g, half16);
    qsa_rkv_fwht32_half16(x, half16);
}

__device__ __forceinline__ void qsa_rkv_fwht32_inv_half16(float x[16], uint32_t g, uint32_t half16) {
    qsa_rkv_fwht32_half16(x, half16);
    qsa_rkv_flip_signs_half16(x, g, half16);
}

template <uint32_t Bits>
struct QsaRkvPackedG32 {
    uint4 lo;
    uint4 hi;
    uint2 hi6;
    uint16_t sc_h;
};

template <uint32_t Bits>
__device__ __forceinline__ QsaRkvPackedG32<Bits> qsa_rkv_load_g32_packed(G_CPTR(uint8_t) rec, uint32_t g) {
    QsaRkvPackedG32<Bits> p{};
    if constexpr (Bits == 8u) {
        G_CPTR(uint4) r4 = reinterpret_cast<G_CPTR(uint4)>(rec + g * 32u);
        p.lo = r4[0];
        p.hi = r4[1];
        p.sc_h = reinterpret_cast<G_CPTR(uint16_t)>(rec + 256u)[g];
    } else if constexpr (Bits == 6u) {
        p.lo = *reinterpret_cast<G_CPTR(uint4)>(rec + g * 16u);
        p.hi6 = *reinterpret_cast<G_CPTR(uint2)>(rec + 128u + g * 8u);
        p.sc_h = reinterpret_cast<G_CPTR(uint16_t)>(rec + 192u)[g];
    } else {
        p.lo = *reinterpret_cast<G_CPTR(uint4)>(rec + g * 16u);
        p.sc_h = reinterpret_cast<G_CPTR(uint16_t)>(rec + 128u)[g];
    }
    return p;
}

// Decode all 32 elements of group `g` (0..7) into signed int8x4[8] + packed (scale_h16 | zp_h16<<16).
// Bit-exact match with qsa_rkv_decode_x4_i8_lds + qsa_rkv_i8x4_to_h2_pair.
template <uint32_t Bits>
__device__ __forceinline__ void qsa_rkv_unpack_g32_i8_from_regs(
    const QsaRkvPackedG32<Bits>& p,
    uint4& out0, uint4& out1, uint32_t& out_meta) {
    if constexpr (Bits == 8u) {
        out0 = p.lo;
        out1 = p.hi;
        out_meta = static_cast<uint32_t>(p.sc_h); // zp = 0 for 8b
        return;
    }
    const uint32_t lw[4] = { p.lo.x, p.lo.y, p.lo.z, p.lo.w };
    uint32_t ow[8];
    if constexpr (Bits == 6u) {
        const uint32_t hw[2] = { p.hi6.x, p.hi6.y };
        #pragma unroll
        for (uint32_t t = 0u; t < 8u; ++t) {
            const uint32_t pk = (t & 1u) ? (lw[t >> 1] >> 16) : (lw[t >> 1] & 0xFFFFu);
            const uint32_t hi16 = (t & 1u) ? (hw[t >> 2] >> 16) : (hw[t >> 2] & 0xFFFFu);
            const uint32_t sh = ((t >> 1) & 1u) * 4u;
            const uint32_t u0 = (pk & 15u) | (((hi16 >> (sh + 0u)) & 3u) << 4);
            const uint32_t u1 = ((pk >> 4) & 15u) | (((hi16 >> (sh + 2u)) & 3u) << 4);
            const uint32_t u2 = ((pk >> 8) & 15u) | (((hi16 >> (sh + 8u)) & 3u) << 4);
            const uint32_t u3 = ((pk >> 12) & 15u) | (((hi16 >> (sh + 10u)) & 3u) << 4);
            const uint32_t q0 = (u0 ^ 32u) - 32u;
            const uint32_t q1 = (u1 ^ 32u) - 32u;
            const uint32_t q2 = (u2 ^ 32u) - 32u;
            const uint32_t q3 = (u3 ^ 32u) - 32u;
            ow[t] = (q0 & 0xFFu) | ((q1 & 0xFFu) << 8) | ((q2 & 0xFFu) << 16) | ((q3 & 0xFFu) << 24);
        }
    } else {
        #pragma unroll
        for (uint32_t t = 0u; t < 8u; ++t) {
            const uint32_t pk = (t & 1u) ? (lw[t >> 1] >> 16) : (lw[t >> 1] & 0xFFFFu);
            const uint32_t q0 = ((pk & 15u) ^ 8u) - 8u;
            const uint32_t q1 = (((pk >> 4) & 15u) ^ 8u) - 8u;
            const uint32_t q2 = (((pk >> 8) & 15u) ^ 8u) - 8u;
            const uint32_t q3 = (((pk >> 12) & 15u) ^ 8u) - 8u;
            ow[t] = (q0 & 0xFFu) | ((q1 & 0xFFu) << 8) | ((q2 & 0xFFu) << 16) | ((q3 & 0xFFu) << 24);
        }
    }
    const uint16_t zp_h = hix2_f2h_bits(0.5f * hix2_h_bits2f(p.sc_h));
    out_meta = static_cast<uint32_t>(p.sc_h) | (static_cast<uint32_t>(zp_h) << 16);
    out0 = make_uint4(ow[0], ow[1], ow[2], ow[3]);
    out1 = make_uint4(ow[4], ow[5], ow[6], ow[7]);
}

template <uint32_t Bits>
__device__ __forceinline__ void qsa_rkv_unpack_g32_i8(
    G_CPTR(uint8_t) rec, uint32_t g,
    uint4& out0, uint4& out1, uint32_t& out_meta) {
    qsa_rkv_unpack_g32_i8_from_regs<Bits>(qsa_rkv_load_g32_packed<Bits>(rec, g), out0, out1, out_meta);
}

template <uint32_t KBits, uint32_t VBits, bool IsSplit>
__device__ __forceinline__ void qsa_rkv_prefill_sdot4_impl(
    uint32_t t0,
    uint32_t kh,
    uint32_t sp,
    uint32_t num_splits,
    const Hix2Qwen4QsaAttnArgs& a,
    uint64_t partial_ml_va,
    uint64_t partial_acc_va) {
    constexpr uint32_t kKBytes = qsa_rkv_rec_u32_d256<KBits>() << 2;
    constexpr uint32_t kVBytes = qsa_rkv_rec_u32_d256<VBits>() << 2;
    constexpr float kLn2 = 0.6931471805599453f;

    __shared__ QsaRkvPfBm16Lds s_lds;
    const uint32_t tid = static_cast<uint32_t>(threadIdx.x);
    if (tid == 0u) {
        const uint32_t R = (a.compress_ratio > 0u) ? a.compress_ratio : 1u;
        const uint32_t n_vis_tot = a.seq_len_total / R;
        const bool is_bidir = (a.use_sparse & HIX2_QSA_ATTN_BIDIR_BIT) != 0u;
        const uint32_t p_first = (is_bidir && a.seq_len_total > 0u) ? (a.seq_len_total - 1u) : (a.pos_start + t0);
        const uint32_t n_vis_q0 = (p_first + 1u) / R;
        const uint32_t n_vis_first = (n_vis_q0 < n_vis_tot) ? n_vis_q0 : n_vis_tot;
        s_lds.params = {
            a.q_va, a.gate_va, a.kv_pool_va, a.block_table_va, a.sel_blocks_va, a.sel_counts_va,
            a.out_va, partial_ml_va, partial_acc_va,
            t0, kh, sp, num_splits, a.m_tokens, a.pos_start, a.seq_len_total,
            a.num_q_heads, a.num_kv_heads, a.block_size, a.compress_ratio, a.max_sel_blocks,
            a.use_sparse, a.attn_scale,
        };
        s_lds.sp_st = { 0u, 0u, 0u, 0u, 0u, 0u, 0u, 0u, 0u, n_vis_first * R, 0ull };
    }
    hix2_lds_barrier();

    const QsaPrefillParams& pm = s_lds.params;
    const uint32_t gqa = pm.num_q_heads / pm.num_kv_heads;
    if (gqa == 0u || gqa > 8u) return;
    const uint32_t chunk_br = (gqa <= 4u) ? 8u : (32u / gqa);
    const uint32_t ntok = (pm.m_tokens - pm.t0 < chunk_br) ? (pm.m_tokens - pm.t0) : chunk_br;
    const uint32_t active_rows = ntok * gqa;
    const uint32_t pool_recs = pm.num_kv_heads * pm.block_size;
    const uint32_t stride_blk = 2u * pool_recs;
    const bool sb_pow2 = (stride_blk != 0u) && ((stride_blk & (stride_blk - 1u)) == 0u);
    const uint32_t sb_sh = sb_pow2 ? static_cast<uint32_t>(__builtin_ctz(stride_blk)) : 0u;
    const uint64_t blk_bytes = static_cast<uint64_t>(pool_recs) * (kKBytes + kVBytes);
    const uint64_t v_blk_off = static_cast<uint64_t>(pool_recs) * kKBytes;
    const float attn_scale_l2 = pm.attn_scale * HIX2_LOG2E;

    auto& sKV = s_lds.sKV;
    auto& s_kp = s_lds.s_kp;
    auto& s_km = s_lds.s_km;

    // 1. Load Q[ntok][gqa][256] (16 dims/thread), run half16 FWHT-32, quantize to INT8.
    uint32_t tqg_packed = 0u;
    float q_sum_mine = 0.0f;
    float q_sc_mine = 0.0f;
    uint32_t q_i8[2][4];
    {
        uint32_t t_init = tid;
        asm("" : "+v"(t_init));
        const uint32_t slot = t_init >> 4;
        const uint32_t kg = t_init & 15u;
        const uint32_t grp = kg >> 1;
        const uint32_t half16 = kg & 1u;
        float q_sum_tmp[2] = {0.0f, 0.0f};
        float q_sc_tmp[2] = {0.0f, 0.0f};
        #pragma unroll
        for (uint32_t p = 0u; p < 2u; ++p) {
            const uint32_t rr = slot * 2u + p;
            const uint32_t tq = rr / gqa;
            const uint32_t g = rr - tq * gqa;
            tqg_packed |= ((tq << 3) | g) << (p * 10u);
            float qf[16] = {0.f};
            if (rr < active_rows) {
                const uint32_t h = pm.kh * gqa + g;
                G_CPTR(uint16_t) qp = reinterpret_cast<G_CPTR(uint16_t)>(pm.q_va) +
                    (static_cast<uint64_t>(pm.t0 + tq) * pm.num_q_heads + h) * kRkvPfD + kg * 16u;
                #pragma unroll
                for (uint32_t u = 0u; u < 2u; ++u) {
                    const uint4 qv = reinterpret_cast<G_CPTR(uint4)>(qp)[u];
                    hix2_unpack_h2_word(qv.x, qf[u * 8u + 0u], qf[u * 8u + 1u]);
                    hix2_unpack_h2_word(qv.y, qf[u * 8u + 2u], qf[u * 8u + 3u]);
                    hix2_unpack_h2_word(qv.z, qf[u * 8u + 4u], qf[u * 8u + 5u]);
                    hix2_unpack_h2_word(qv.w, qf[u * 8u + 6u], qf[u * 8u + 7u]);
                }
            }
            qsa_rkv_fwht32_fwd_half16(qf, grp, half16);
            float qs_16 = 0.0f;
            float q_max_16 = 0.0f;
            #pragma unroll
            for (int i = 0; i < 16; ++i) {
                qs_16 += qf[i];
                q_max_16 = fmaxf(q_max_16, fabsf(qf[i]));
            }
            const float qs = qs_16 + hix2_qsa_dpp_row_xor_f32<1>(qs_16);
            const float q_max = qsa_rkv_dpp_row_max_f32<1>(q_max_16);
            q_sum_tmp[p] = qs;
            q_sc_tmp[p] = q_max * (1.0f / 127.0f);
            const float inv_q = (q_max > 0.0f) ? (127.0f * __builtin_amdgcn_rcpf(q_max)) : 0.0f;
            #pragma unroll
            for (uint32_t u = 0u; u < 4u; ++u) {
                q_i8[p][u] = hix2_pack_i8x4_from_f(qf[u * 4u + 0u], qf[u * 4u + 1u], qf[u * 4u + 2u], qf[u * 4u + 3u], inv_q);
            }
        }
        q_sum_mine = ((half16 == 0u) ? q_sum_tmp[0] : q_sum_tmp[1]) * attn_scale_l2;
        q_sc_mine = ((half16 == 0u) ? q_sc_tmp[0] : q_sc_tmp[1]) * attn_scale_l2;
    }

    float m_mine = -INFINITY;
    float l_mine = 0.0f;
    f32x4 o_acc[2][4];
    #pragma unroll
    for (uint32_t p = 0u; p < 2u; ++p) {
        #pragma unroll
        for (int i = 0; i < 4; ++i) o_acc[p][i] = f32x4{0.f, 0.f, 0.f, 0.f};
    }

    uint32_t dense_tile = 0u;
    uint32_t dense_hi = 0u;
    const bool is_sp_p1 = (pm.use_sparse & HIX2_QSA_ATTN_SPARSE_BIT) != 0u;
    const bool is_bidir_p1 = (pm.use_sparse & HIX2_QSA_ATTN_BIDIR_BIT) != 0u;
    if (!is_sp_p1) {
        hix2_lds_barrier();
        const uint32_t p_first = (is_bidir_p1 && pm.seq_len_total > 0u) ? (pm.seq_len_total - 1u) : (pm.pos_start + pm.t0);
        const uint32_t hi_all = (p_first + ntok < pm.seq_len_total) ? (p_first + ntok) : pm.seq_len_total;
        const uint32_t n_tiles_dense = (hi_all + kRkvPfBC - 1u) / kRkvPfBC;
        if constexpr (IsSplit) {
            dense_tile = qsa_rkv_udiv_u32_rcp(pm.sp * n_tiles_dense, pm.num_splits);
            dense_hi = qsa_rkv_udiv_u32_rcp((pm.sp + 1u) * n_tiles_dense, pm.num_splits);
        } else {
            dense_tile = 0u;
            dense_hi = n_tiles_dense;
        }
    } else {
        if (tid < 8u) s_lds.s_tail_sel_u32[tid] = 0u;
        hix2_lds_barrier();
        const uint32_t p_first = (is_bidir_p1 && pm.seq_len_total > 0u) ? (pm.seq_len_total - 1u) : (pm.pos_start + pm.t0);
        const uint32_t R = (pm.compress_ratio > 0u) ? pm.compress_ratio : 1u;
        const uint32_t n_vis_tot = pm.seq_len_total / R;
        const uint32_t n_vis_q0 = (p_first + 1u) / R;
        const uint32_t n_vis_first = (n_vis_q0 < n_vis_tot) ? n_vis_q0 : n_vis_tot;
        if (n_vis_first == 0u) {
            for (uint32_t tq = 0u; tq < ntok; ++tq) {
                const uint32_t t_abs = pm.t0 + tq;
                const uint32_t n_sel_tq = reinterpret_cast<G_CPTR(uint32_t)>(pm.sel_counts_va)[t_abs];
                G_CPTR(uint32_t) sb_tq = reinterpret_cast<G_CPTR(uint32_t)>(pm.sel_blocks_va) +
                                         static_cast<uint64_t>(t_abs) * pm.max_sel_blocks;
                for (uint32_t i = tid; i < n_sel_tq; i += kRkvPfThreads) {
                    const uint32_t b = sb_tq[i];
                    if (b < 16u) {
                        atomicOr(&s_lds.s_tail_sel_u32[b >> 1], (1u << tq) << ((b & 1u) * 16u));
                    }
                }
            }
            hix2_lds_barrier();
            if (tid == 0u) s_lds.sp_st.sp_phase = 3u;
            hix2_lds_barrier();
        }
    }

    while (true) {
        uint32_t tile_n = 0u;
        if (!is_sp_p1) {
            if (dense_tile >= dense_hi) break;
            const uint32_t p_first = (is_bidir_p1 && pm.seq_len_total > 0u) ? (pm.seq_len_total - 1u) : (pm.pos_start + pm.t0);
            const uint32_t hi_all = (p_first + ntok < pm.seq_len_total) ? (p_first + ntok) : pm.seq_len_total;
            const uint16_t full_mask = static_cast<uint16_t>((1u << ntok) - 1u);
            const uint32_t n0 = dense_tile * kRkvPfBC;
            const uint32_t rem = hi_all - n0;
            tile_n = (rem < kRkvPfBC) ? rem : kRkvPfBC;
            if (tid < tile_n) {
                const uint32_t kp = n0 + tid;
                s_kp[tid] = hix2_qsa_resolve_rec_idx(pm, kp);
                uint16_t m_kp = 0u;
                if (n0 + kRkvPfBC - 1u <= p_first && n0 + kRkvPfBC <= pm.seq_len_total) {
                    m_kp = full_mask;
                } else {
                    for (uint32_t tq = 0u; tq < ntok; ++tq) {
                        const uint32_t p_tq = (is_bidir_p1 && pm.seq_len_total > 0u) ? (pm.seq_len_total - 1u) : (pm.pos_start + pm.t0 + tq);
                        if (kp <= p_tq && kp < pm.seq_len_total) m_kp |= static_cast<uint16_t>(1u << tq);
                    }
                }
                s_km[tid] = m_kp;
            }
            ++dense_tile;
            hix2_lds_barrier();
        } else {
            tile_n = hix2_qsa_next_sparse_tile<
                IsSplit,
                8u,
                kRkvPfBC,
                kRkvPfThreads,
                kRkvPfWinBlks,
                kRkvPfStepBlks,
                kRkvPfWaves,
                true>(
                pm, s_lds.sp_st, s_lds.s_blk_mask_u32, s_lds.s_comp_blk, s_kp, s_km,
                s_lds.s_wave_scan, s_lds.s_tail_sel_u32, tid, chunk_br);
            if (tile_n == 0u) break;
        }

        // 2. Load K (+ unpack to sK_i8) AND prefetch packed V into registers, compute 2-row QK^T via sdot4!
        float sv0 = 0.f, sv1 = 0.f, sv2 = 0.f, sv3 = 0.f;
        QsaRkvPackedG32<VBits> v_pref{};
        bool v_valid = false;
        {
            uint32_t t_qk = tid;
            asm("" : "+v"(t_qk));
            const uint32_t key = t_qk >> 3;
            const uint32_t seg = t_qk & 7u;
            const uint32_t slot_q = t_qk >> 4;
            const uint32_t kg_q = t_qk & 15u;
            const uint32_t grp_q = kg_q >> 1;
            const uint32_t half16_q = kg_q & 1u;
            G_CPTR(uint8_t) kv_bytes = reinterpret_cast<G_CPTR(uint8_t)>(pm.kv_pool_va);
            if (key < tile_n) {
                const uint32_t rec_idx = s_kp[key];
                const uint32_t pb = sb_pow2 ? (rec_idx >> sb_sh) : (rec_idx / stride_blk);
                const uint32_t intra = sb_pow2 ? (rec_idx & (stride_blk - 1u)) : (rec_idx - pb * stride_blk);
                G_CPTR(uint8_t) blk_base = kv_bytes + static_cast<uint64_t>(pb) * blk_bytes;
                G_CPTR(uint8_t) k_rec = blk_base + static_cast<uint64_t>(intra) * kKBytes;
                G_CPTR(uint8_t) v_rec = blk_base + v_blk_off + static_cast<uint64_t>(intra) * kVBytes;
                uint4 k0, k1;
                uint32_t km = 0u;
                qsa_rkv_unpack_g32_i8<KBits>(k_rec, seg, k0, k1, km);
                v_pref = qsa_rkv_load_g32_packed<VBits>(v_rec, seg);
                v_valid = true;
                reinterpret_cast<uint4*>(&sKV.sK_i8[key * kRkvPfKI8StrideU32 + seg * 8u])[0] = k0;
                reinterpret_cast<uint4*>(&sKV.sK_i8[key * kRkvPfKI8StrideU32 + seg * 8u])[1] = k1;
                sKV.s_k_meta_i8[seg][key] = km;
            } else {
                reinterpret_cast<uint4*>(&sKV.sK_i8[key * kRkvPfKI8StrideU32 + seg * 8u])[0] = make_uint4(0u, 0u, 0u, 0u);
                reinterpret_cast<uint4*>(&sKV.sK_i8[key * kRkvPfKI8StrideU32 + seg * 8u])[1] = make_uint4(0u, 0u, 0u, 0u);
                sKV.s_k_meta_i8[seg][key] = 0u;
            }
            hix2_lds_barrier();

            if (slot_q * 2u < active_rows) {
                #pragma nounroll
                for (uint32_t kb = 0u; kb < 4u; ++kb) {
                    float d[8];
                    const uint4 km_v0 = *reinterpret_cast<const uint4*>(&sKV.s_k_meta_i8[grp_q][kb * 8u + 0u]);
                    const uint4 km_v1 = *reinterpret_cast<const uint4*>(&sKV.s_k_meta_i8[grp_q][kb * 8u + 4u]);
                    uint4 kv_cur = reinterpret_cast<const uint4*>(
                        &sKV.sK_i8[(kb * 8u) * kRkvPfKI8StrideU32 + grp_q * 8u])[half16_q];
                    #pragma unroll
                    for (uint32_t j = 0u; j < 8u; ++j) {
                        uint4 kv_next = kv_cur;
                        if (j + 1u < 8u) {
                            kv_next = reinterpret_cast<const uint4*>(
                                &sKV.sK_i8[(kb * 8u + j + 1u) * kRkvPfKI8StrideU32 + grp_q * 8u])[half16_q];
                        }
                        int32_t idot0 = hix2_kir::kir_dot4_i8(static_cast<int32_t>(q_i8[0][0]), static_cast<int32_t>(kv_cur.x), 0);
                        idot0 = hix2_kir::kir_dot4_i8(static_cast<int32_t>(q_i8[0][1]), static_cast<int32_t>(kv_cur.y), idot0);
                        idot0 = hix2_kir::kir_dot4_i8(static_cast<int32_t>(q_i8[0][2]), static_cast<int32_t>(kv_cur.z), idot0);
                        idot0 = hix2_kir::kir_dot4_i8(static_cast<int32_t>(q_i8[0][3]), static_cast<int32_t>(kv_cur.w), idot0);
                        int32_t idot1 = hix2_kir::kir_dot4_i8(static_cast<int32_t>(q_i8[1][0]), static_cast<int32_t>(kv_cur.x), 0);
                        idot1 = hix2_kir::kir_dot4_i8(static_cast<int32_t>(q_i8[1][1]), static_cast<int32_t>(kv_cur.y), idot1);
                        idot1 = hix2_kir::kir_dot4_i8(static_cast<int32_t>(q_i8[1][2]), static_cast<int32_t>(kv_cur.z), idot1);
                        idot1 = hix2_kir::kir_dot4_i8(static_cast<int32_t>(q_i8[1][3]), static_cast<int32_t>(kv_cur.w), idot1);
                        const int32_t my_id = (half16_q == 0u) ? idot0 : idot1;
                        const int32_t oth_id = (half16_q == 0u) ? idot1 : idot0;
                        const int32_t idot_grp = my_id + hix2_qsa_dpp_row_xor_i32<1>(oth_id);
                        float k_sc = 0.0f, k_zp = 0.0f;
                        const uint32_t k_meta_w = (j < 4u)
                            ? ((j == 0u) ? km_v0.x : ((j == 1u) ? km_v0.y : ((j == 2u) ? km_v0.z : km_v0.w)))
                            : ((j == 4u) ? km_v1.x : ((j == 5u) ? km_v1.y : ((j == 6u) ? km_v1.z : km_v1.w)));
                        hix2_unpack_h2_word(k_meta_w, k_sc, k_zp);
                        d[j] = fmaf(static_cast<float>(idot_grp) * q_sc_mine, k_sc, q_sum_mine * k_zp);
                        kv_cur = kv_next;
                        if ((j & 1u) == 1u) __builtin_amdgcn_sched_barrier(0);
                    }
                    float h4[4];
                    #pragma unroll
                    for (uint32_t j = 0u; j < 4u; ++j) {
                        const float fa = ((grp_q & 4u) == 0u) ? d[j] : d[j + 4u];
                        const float fb = ((grp_q & 4u) == 0u) ? d[j + 4u] : d[j];
                        h4[j] = fa + hix2_qsa_dpp_row_xor_f32<8>(fb);
                    }
                    float h2[2];
                    #pragma unroll
                    for (uint32_t j = 0u; j < 2u; ++j) {
                        const float fa = ((grp_q & 2u) == 0u) ? h4[j] : h4[j + 2u];
                        const float fb = ((grp_q & 2u) == 0u) ? h4[j + 2u] : h4[j];
                        h2[j] = fa + hix2_qsa_dpp_row_xor_f32<4>(fb);
                    }
                    const float fa1 = ((grp_q & 1u) == 0u) ? h2[0] : h2[1];
                    const float fb1 = ((grp_q & 1u) == 0u) ? h2[1] : h2[0];
                    float score = fa1 + hix2_qsa_dpp_row_xor_f32<2>(fb1);
                    asm volatile("" : "+v"(score));
                    if (kb == 0u) sv0 = score;
                    else if (kb == 1u) sv1 = score;
                    else if (kb == 2u) sv2 = score;
                    else sv3 = score;
                }
            }
        }

        // 3. Wave-local online softmax in registers -> disjoint Region B sP_f32[32][40].
        {
            uint32_t t_sm = tid;
            asm("" : "+v"(t_sm));
            const uint32_t slot_s = t_sm >> 4;
            const uint32_t kg_s = t_sm & 15u;
            const uint32_t grp_s = kg_s >> 1;
            const uint32_t half16_s = kg_s & 1u;
            const uint32_t rr_s = slot_s * 2u + half16_s;
            if (slot_s * 2u < active_rows) {
                const bool active_s = (rr_s < active_rows);
                const uint32_t tq_mine = (half16_s == 0u)
                    ? ((tqg_packed >> 3) & 127u)
                    : ((tqg_packed >> 13) & 127u);
                const float raw_arr[4] = {sv0, sv1, sv2, sv3};
                const uint32_t km_arr[4] = {
                    s_km[grp_s], s_km[8u + grp_s], s_km[16u + grp_s], s_km[24u + grp_s]};
                float sv[4];
                float mx = -INFINITY;
                #pragma unroll
                for (uint32_t kb = 0u; kb < 4u; ++kb) {
                    const uint32_t k0 = kb * 8u + grp_s;
                    const bool vis = active_s && (k0 < tile_n) && (((km_arr[kb] >> tq_mine) & 1u) != 0u);
                    const float val = vis ? raw_arr[kb] : -INFINITY;
                    sv[kb] = val;
                    mx = fmaxf(mx, val);
                }
                mx = qsa_rkv_dpp_row_max_f32<2>(mx);
                mx = qsa_rkv_dpp_row_max_f32<4>(mx);
                mx = qsa_rkv_dpp_row_max_f32<8>(mx);

                float o_scale_mine = 1.0f;
                float pv[4] = {0.f, 0.f, 0.f, 0.f};
                if (mx > -INFINITY) {
                    const float m_old = m_mine;
                    const float l_old = l_mine;
                    const float m_new = fmaxf(m_old, mx);
                    o_scale_mine = (m_old == -INFINITY) ? 0.0f : hw_exp2_f32(m_old - m_new);
                    float ls = 0.0f;
                    #pragma unroll
                    for (uint32_t kb = 0u; kb < 4u; ++kb) {
                        const float pval = (sv[kb] == -INFINITY) ? 0.0f : hw_exp2_f32(sv[kb] - m_new);
                        pv[kb] = pval;
                        ls += pval;
                    }
                    ls += hix2_qsa_dpp_row_xor_f32<2>(ls);
                    ls += hix2_qsa_dpp_row_xor_f32<4>(ls);
                    ls += hix2_qsa_dpp_row_xor_f32<8>(ls);
                    m_mine = m_new;
                    l_mine = l_old * o_scale_mine + ls;
                }
                const float o_scale_other = hix2_qsa_dpp_row_xor_f32<1>(o_scale_mine);
                const float o_scale0 = (half16_s == 0u) ? o_scale_mine : o_scale_other;
                const float o_scale1 = (half16_s == 0u) ? o_scale_other : o_scale_mine;
                #pragma unroll
                for (int i = 0; i < 4; ++i) {
                    o_acc[0][i] *= o_scale0;
                    o_acc[1][i] *= o_scale1;
                }
                if (active_s) {
                    #pragma unroll
                    for (uint32_t kb = 0u; kb < 4u; ++kb) {
                        s_lds.sP_f32[rr_s][kb * 8u + grp_s] = pv[kb];
                    }
                }
            }
        }
        hix2_lds_barrier();

        // 4. Unpack prefetched V -> transpose into sV_i8_t, run 2-row pure-sdot4 PV!
        {
            uint32_t t_pv = tid;
            asm("" : "+v"(t_pv));
            const uint32_t q_grp = t_pv >> 5;
            const uint32_t sub_k = (t_pv >> 3) & 3u;
            const uint32_t seg8 = t_pv & 7u;
            const uint32_t v_key = t_pv >> 3;
            uint4 v_my0 = make_uint4(0u, 0u, 0u, 0u);
            uint4 v_my1 = make_uint4(0u, 0u, 0u, 0u);
            uint32_t v_meta_val = 0u;
            if (v_valid) {
                qsa_rkv_unpack_g32_i8_from_regs<VBits>(v_pref, v_my0, v_my1, v_meta_val);
            }
            {
                const uint32_t vw[8] = {v_my0.x, v_my0.y, v_my0.z, v_my0.w, v_my1.x, v_my1.y, v_my1.z, v_my1.w};
                const uint32_t d_sub = (sub_k >> 1) | ((sub_k & 1u) << 1);
                const uint32_t base_swz = q_grp ^ (seg8 & 4u);
                #pragma unroll
                for (uint32_t j = 0u; j < 8u; ++j) {
                    const uint32_t partner1 = hix2_qsa_dpp_row_xor_u32<8>(vw[j]);
                    const uint32_t p_a = ((sub_k & 1u) == 0u)
                        ? __builtin_amdgcn_perm(partner1, vw[j], 0x05010400u)
                        : __builtin_amdgcn_perm(vw[j], partner1, 0x07030602u);
                    const uint32_t partner2 = hix2_shfl_xor_u32<16>(p_a);
                    const uint32_t out_w = ((sub_k & 2u) == 0u)
                        ? __builtin_amdgcn_perm(partner2, p_a, 0x05040100u)
                        : __builtin_amdgcn_perm(p_a, partner2, 0x07060302u);
                    const uint32_t col_swz = base_swz ^ (j & 4u);
                    sKV.sV_i8_t[4u * j + d_sub][seg8][col_swz] = out_w;
                }
            }
            sKV.s_v_meta_i8[seg8][v_key] = v_meta_val;
            hix2_lds_barrier();

            uint32_t t_pq = tid;
            asm("" : "+v"(t_pq));
            const uint32_t slot_p = t_pq >> 4;
            const uint32_t kg_p = t_pq & 15u;
            const uint32_t grp_p = kg_p >> 1;
            const uint32_t half16_p = kg_p & 1u;
            const uint32_t rr_p = slot_p * 2u + half16_p;
            if (slot_p * 2u < active_rows) {
                float zp_mine = 0.0f;
                float p_dn_mine = 0.0f;
                uint32_t p0_i8[8];
                if (rr_p < active_rows) {
                    float zp_a = 0.0f;
                    float zp_b = 0.0f;
                    float max_p = 0.0f;
                    uint32_t p_h2[16];
                    #pragma unroll
                    for (uint32_t qp = 0u; qp < 4u; ++qp) {
                        const uint32_t q0 = qp * 2u;
                        const uint32_t q1 = q0 + 1u;
                        const float4 pv4_0 = *reinterpret_cast<const float4*>(&s_lds.sP_f32[rr_p][q0 * 4u]);
                        const uint4 mv4_0 = *reinterpret_cast<const uint4*>(&sKV.s_v_meta_i8[grp_p][q0 * 4u]);
                        float sc0, zp0, sc1, zp1, sc2, zp2, sc3, zp3;
                        hix2_unpack_h2_word(mv4_0.x, sc0, zp0);
                        hix2_unpack_h2_word(mv4_0.y, sc1, zp1);
                        hix2_unpack_h2_word(mv4_0.z, sc2, zp2);
                        hix2_unpack_h2_word(mv4_0.w, sc3, zp3);
                        zp_a = fmaf(pv4_0.x, zp0, zp_a);
                        zp_a = fmaf(pv4_0.y, zp1, zp_a);
                        zp_a = fmaf(pv4_0.z, zp2, zp_a);
                        zp_a = fmaf(pv4_0.w, zp3, zp_a);
                        const float ps0_0 = pv4_0.x * sc0;
                        const float ps1_0 = pv4_0.y * sc1;
                        const float ps2_0 = pv4_0.z * sc2;
                        const float ps3_0 = pv4_0.w * sc3;
                        max_p = fmaxf(max_p, fabsf(ps0_0));
                        max_p = fmaxf(max_p, fabsf(ps1_0));
                        max_p = fmaxf(max_p, fabsf(ps2_0));
                        max_p = fmaxf(max_p, fabsf(ps3_0));
                        uint32_t w01_0 = __builtin_bit_cast(uint32_t, __builtin_amdgcn_cvt_pkrtz(ps0_0, ps1_0));
                        uint32_t w23_0 = __builtin_bit_cast(uint32_t, __builtin_amdgcn_cvt_pkrtz(ps2_0, ps3_0));
                        asm volatile("" : "+v"(w01_0), "+v"(w23_0), "+v"(max_p), "+v"(zp_a));
                        p_h2[q0 * 2u] = w01_0;
                        p_h2[q0 * 2u + 1u] = w23_0;
                        __builtin_amdgcn_sched_barrier(0);

                        const float4 pv4_1 = *reinterpret_cast<const float4*>(&s_lds.sP_f32[rr_p][q1 * 4u]);
                        const uint4 mv4_1 = *reinterpret_cast<const uint4*>(&sKV.s_v_meta_i8[grp_p][q1 * 4u]);
                        hix2_unpack_h2_word(mv4_1.x, sc0, zp0);
                        hix2_unpack_h2_word(mv4_1.y, sc1, zp1);
                        hix2_unpack_h2_word(mv4_1.z, sc2, zp2);
                        hix2_unpack_h2_word(mv4_1.w, sc3, zp3);
                        zp_b = fmaf(pv4_1.x, zp0, zp_b);
                        zp_b = fmaf(pv4_1.y, zp1, zp_b);
                        zp_b = fmaf(pv4_1.z, zp2, zp_b);
                        zp_b = fmaf(pv4_1.w, zp3, zp_b);
                        const float ps0_1 = pv4_1.x * sc0;
                        const float ps1_1 = pv4_1.y * sc1;
                        const float ps2_1 = pv4_1.z * sc2;
                        const float ps3_1 = pv4_1.w * sc3;
                        max_p = fmaxf(max_p, fabsf(ps0_1));
                        max_p = fmaxf(max_p, fabsf(ps1_1));
                        max_p = fmaxf(max_p, fabsf(ps2_1));
                        max_p = fmaxf(max_p, fabsf(ps3_1));
                        uint32_t w01_1 = __builtin_bit_cast(uint32_t, __builtin_amdgcn_cvt_pkrtz(ps0_1, ps1_1));
                        uint32_t w23_1 = __builtin_bit_cast(uint32_t, __builtin_amdgcn_cvt_pkrtz(ps2_1, ps3_1));
                        asm volatile("" : "+v"(w01_1), "+v"(w23_1), "+v"(max_p), "+v"(zp_b));
                        p_h2[q1 * 2u] = w01_1;
                        p_h2[q1 * 2u + 1u] = w23_1;
                        __builtin_amdgcn_sched_barrier(0);
                    }
                    zp_mine = zp_a + zp_b;
                    if (max_p > 1.0e-30f) {
                        p_dn_mine = max_p * (1.0f / 127.0f);
                        const float inv_p = 126.9999f * __builtin_amdgcn_rcpf(max_p);
                        #pragma unroll
                        for (uint32_t q = 0u; q < 8u; ++q) {
                            uint32_t pq = qsa_rkv_pack_i8x4_f16x2(p_h2[q * 2u], p_h2[q * 2u + 1u], inv_p);
                            asm volatile("" : "+v"(pq));
                            p0_i8[q] = pq;
                        }
                    } else {
                        #pragma unroll
                        for (uint32_t q = 0u; q < 8u; ++q) p0_i8[q] = 0u;
                    }
                } else {
                    #pragma unroll
                    for (uint32_t q = 0u; q < 8u; ++q) p0_i8[q] = 0u;
                }
                const float zp_other = hix2_qsa_dpp_row_xor_f32<1>(zp_mine);
                const float zp0 = (half16_p == 0u) ? zp_mine : zp_other;
                const float zp1 = (half16_p == 0u) ? zp_other : zp_mine;
                #pragma unroll
                for (int i = 0; i < 4; ++i) {
                    o_acc[0][i][0] += zp0; o_acc[0][i][1] += zp0;
                    o_acc[0][i][2] += zp0; o_acc[0][i][3] += zp0;
                    o_acc[1][i][0] += zp1; o_acc[1][i][1] += zp1;
                    o_acc[1][i][2] += zp1; o_acc[1][i][3] += zp1;
                }
                const float p_dn_other = hix2_qsa_dpp_row_xor_f32<1>(p_dn_mine);
                const float p0_dn = (half16_p == 0u) ? p_dn_mine : p_dn_other;
                const float p1_dn = (half16_p == 0u) ? p_dn_other : p_dn_mine;
                uint32_t p1_i8[8];
                #pragma unroll
                for (uint32_t q = 0u; q < 4u; ++q) {
                    const uint32_t ma = p0_i8[q];
                    const uint32_t mb = p0_i8[q + 4u];
                    const uint32_t oa = hix2_qsa_dpp_row_xor_u32<1>(ma);
                    const uint32_t ob = hix2_qsa_dpp_row_xor_u32<1>(mb);
                    p0_i8[q]      = (half16_p == 0u) ? ma : ob;
                    p0_i8[q + 4u] = (half16_p == 0u) ? mb : oa;
                    p1_i8[q]      = (half16_p == 0u) ? oa : mb;
                    p1_i8[q + 4u] = (half16_p == 0u) ? ob : ma;
                }
                if (p0_dn > 0.0f || p1_dn > 0.0f) {
                    const uint32_t q_off = (grp_p & 4u) ^ (half16_p << 2);
                    const uint32_t d_base = half16_p * 16u;
                    uint4 v0 = *reinterpret_cast<const uint4*>(&sKV.sV_i8_t[d_base][grp_p][q_off]);
                    uint4 v1 = *reinterpret_cast<const uint4*>(&sKV.sV_i8_t[d_base][grp_p][4u ^ q_off]);
                    #pragma unroll
                    for (uint32_t d_i = 0u; d_i < 16u; ++d_i) {
                        uint4 v0_next = v0;
                        uint4 v1_next = v1;
                        if (d_i + 1u < 16u) {
                            v0_next = *reinterpret_cast<const uint4*>(&sKV.sV_i8_t[d_base + d_i + 1u][grp_p][q_off]);
                            v1_next = *reinterpret_cast<const uint4*>(&sKV.sV_i8_t[d_base + d_i + 1u][grp_p][4u ^ q_off]);
                        }
                        int32_t idot0 = hix2_kir::kir_dot4_i8(static_cast<int32_t>(p0_i8[0]), static_cast<int32_t>(v0.x), 0);
                        int32_t idot1 = hix2_kir::kir_dot4_i8(static_cast<int32_t>(p1_i8[0]), static_cast<int32_t>(v0.x), 0);
                        idot0 = hix2_kir::kir_dot4_i8(static_cast<int32_t>(p0_i8[1]), static_cast<int32_t>(v0.y), idot0);
                        idot1 = hix2_kir::kir_dot4_i8(static_cast<int32_t>(p1_i8[1]), static_cast<int32_t>(v0.y), idot1);
                        idot0 = hix2_kir::kir_dot4_i8(static_cast<int32_t>(p0_i8[2]), static_cast<int32_t>(v0.z), idot0);
                        idot1 = hix2_kir::kir_dot4_i8(static_cast<int32_t>(p1_i8[2]), static_cast<int32_t>(v0.z), idot1);
                        idot0 = hix2_kir::kir_dot4_i8(static_cast<int32_t>(p0_i8[3]), static_cast<int32_t>(v0.w), idot0);
                        idot1 = hix2_kir::kir_dot4_i8(static_cast<int32_t>(p1_i8[3]), static_cast<int32_t>(v0.w), idot1);
                        idot0 = hix2_kir::kir_dot4_i8(static_cast<int32_t>(p0_i8[4]), static_cast<int32_t>(v1.x), idot0);
                        idot1 = hix2_kir::kir_dot4_i8(static_cast<int32_t>(p1_i8[4]), static_cast<int32_t>(v1.x), idot1);
                        idot0 = hix2_kir::kir_dot4_i8(static_cast<int32_t>(p0_i8[5]), static_cast<int32_t>(v1.y), idot0);
                        idot1 = hix2_kir::kir_dot4_i8(static_cast<int32_t>(p1_i8[5]), static_cast<int32_t>(v1.y), idot1);
                        idot0 = hix2_kir::kir_dot4_i8(static_cast<int32_t>(p0_i8[6]), static_cast<int32_t>(v1.z), idot0);
                        idot1 = hix2_kir::kir_dot4_i8(static_cast<int32_t>(p1_i8[6]), static_cast<int32_t>(v1.z), idot1);
                        idot0 = hix2_kir::kir_dot4_i8(static_cast<int32_t>(p0_i8[7]), static_cast<int32_t>(v1.w), idot0);
                        idot1 = hix2_kir::kir_dot4_i8(static_cast<int32_t>(p1_i8[7]), static_cast<int32_t>(v1.w), idot1);
                        const uint32_t d_grp = d_i >> 2;
                        const uint32_t d_sub = d_i & 3u;
                        o_acc[0][d_grp][d_sub] = fmaf(static_cast<float>(idot0), p0_dn, o_acc[0][d_grp][d_sub]);
                        o_acc[1][d_grp][d_sub] = fmaf(static_cast<float>(idot1), p1_dn, o_acc[1][d_grp][d_sub]);
                        v0 = v0_next;
                        v1 = v1_next;
                        if ((d_i & 1u) == 1u) __builtin_amdgcn_sched_barrier(0);
                    }
                }
            }
        }
    }

    // 5. Half16 inverse FWHT-32 on o_acc[0..1], then gated FP16 store or split partial store.
    {
        uint32_t t_ep = tid;
        asm("" : "+v"(t_ep));
        const uint32_t slot_e = t_ep >> 4;
        const uint32_t kg_e = t_ep & 15u;
        const uint32_t grp_e = kg_e >> 1;
        const uint32_t half16_e = kg_e & 1u;
        if (slot_e * 2u < active_rows) {
            const float m_other = hix2_qsa_dpp_row_xor_f32<1>(m_mine);
            const float l_other = hix2_qsa_dpp_row_xor_f32<1>(l_mine);
            const uint32_t d_off_e = kg_e * 16u;
            #pragma unroll
            for (uint32_t p = 0u; p < 2u; ++p) {
                const uint32_t rr = slot_e * 2u + p;
                float of[16];
                #pragma unroll
                for (int i = 0; i < 4; ++i) {
                    of[i * 4 + 0] = o_acc[p][i][0];
                    of[i * 4 + 1] = o_acc[p][i][1];
                    of[i * 4 + 2] = o_acc[p][i][2];
                    of[i * 4 + 3] = o_acc[p][i][3];
                }
                qsa_rkv_fwht32_inv_half16(of, grp_e, half16_e);
                if (rr >= active_rows) continue;
                const uint32_t pk = (tqg_packed >> (p * 10u)) & 1023u;
                const uint32_t tq = pk >> 3;
                const uint32_t g = pk & 7u;
                const uint32_t h = pm.kh * gqa + g;
                const float m_r = ((p ^ half16_e) == 0u) ? m_mine : m_other;
                const float l_r = ((p ^ half16_e) == 0u) ? l_mine : l_other;
                if constexpr (!IsSplit) {
                    const float inv_l = (l_r > 0.0f) ? __builtin_amdgcn_rcpf(l_r) : 0.0f;
                    const uint64_t q_off = (static_cast<uint64_t>(pm.t0 + tq) * pm.num_q_heads + h) * kRkvPfD + d_off_e;
                    G_CPTR(uint4) gate4 = reinterpret_cast<G_CPTR(uint4)>(reinterpret_cast<G_CPTR(uint16_t)>(pm.gate_va) + q_off);
                    G_PTR(uint2) out2 = reinterpret_cast<G_PTR(uint2)>(reinterpret_cast<G_PTR(uint16_t)>(pm.out_va) + q_off);
                    #pragma unroll
                    for (int i = 0; i < 2; ++i) {
                        const uint4 g4 = hix2_load_uint4_slc(&gate4[i], 1u);
                        float g0, g1, g2f, g3;
                        hix2_unpack_h2_word(g4.x, g0, g1);
                        hix2_unpack_h2_word(g4.y, g2f, g3);
                        const float s0 = __builtin_amdgcn_rcpf(1.0f + hw_exp2_f32(-g0 * HIX2_LOG2E));
                        const float s1 = __builtin_amdgcn_rcpf(1.0f + hw_exp2_f32(-g1 * HIX2_LOG2E));
                        const float s2 = __builtin_amdgcn_rcpf(1.0f + hw_exp2_f32(-g2f * HIX2_LOG2E));
                        const float s3 = __builtin_amdgcn_rcpf(1.0f + hw_exp2_f32(-g3 * HIX2_LOG2E));
                        out2[2 * i] = make_uint2(
                            hix2_pack_h2_bits((of[i * 8 + 0] * inv_l) * s0, (of[i * 8 + 1] * inv_l) * s1),
                            hix2_pack_h2_bits((of[i * 8 + 2] * inv_l) * s2, (of[i * 8 + 3] * inv_l) * s3));
                        hix2_unpack_h2_word(g4.z, g0, g1);
                        hix2_unpack_h2_word(g4.w, g2f, g3);
                        const float s4 = __builtin_amdgcn_rcpf(1.0f + hw_exp2_f32(-g0 * HIX2_LOG2E));
                        const float s5 = __builtin_amdgcn_rcpf(1.0f + hw_exp2_f32(-g1 * HIX2_LOG2E));
                        const float s6 = __builtin_amdgcn_rcpf(1.0f + hw_exp2_f32(-g2f * HIX2_LOG2E));
                        const float s7 = __builtin_amdgcn_rcpf(1.0f + hw_exp2_f32(-g3 * HIX2_LOG2E));
                        out2[2 * i + 1] = make_uint2(
                            hix2_pack_h2_bits((of[i * 8 + 4] * inv_l) * s4, (of[i * 8 + 5] * inv_l) * s5),
                            hix2_pack_h2_bits((of[i * 8 + 6] * inv_l) * s6, (of[i * 8 + 7] * inv_l) * s7));
                    }
                } else {
                    const uint64_t hs_idx = (static_cast<uint64_t>(pm.t0 + tq) * pm.num_q_heads + h) * pm.num_splits + pm.sp;
                    if (kg_e == 0u) {
                        G_PTR(float) ml = reinterpret_cast<G_PTR(float)>(pm.partial_ml_va) + hs_idx * 2u;
                        ml[0] = (l_r > 0.0f) ? (m_r * kLn2) : -1.0e30f;
                        ml[1] = l_r;
                    }
                    G_PTR(float) acc_dst = reinterpret_cast<G_PTR(float)>(pm.partial_acc_va) + hs_idx * kRkvPfD + d_off_e;
                    #pragma unroll
                    for (int i = 0; i < 4; ++i) {
                        hix2_store_nt_f4(acc_dst + i * 4, of[i * 4 + 0], of[i * 4 + 1], of[i * 4 + 2], of[i * 4 + 3]);
                    }
                }
            }
        }
    }
}

} // namespace

#define DEFINE_QSA_RKV_PREFILL_PAIR(SUFFIX, KBITS, VBITS)                                         \
    extern "C" __global__ __launch_bounds__(256, 2)                                               \
    void hix2_qwen4_qsa_attn_prefill_rkv_##SUFFIX(Hix2Qwen4QsaAttnRkvArgs args) {                 \
        const Hix2Qwen4QsaAttnArgs& a = args.base;                                                \
        if (a.num_kv_heads == 0u || (a.num_q_heads % a.num_kv_heads) != 0u) return;               \
        const uint32_t gqa = a.num_q_heads / a.num_kv_heads;                                      \
        if (gqa == 0u || gqa > 8u || a.head_dim != 256u) return;                                  \
        const uint32_t chunk_br = (gqa <= 4u) ? 8u : (32u / gqa);                                 \
        const uint32_t t0 = static_cast<uint32_t>(blockIdx.x) * chunk_br;                         \
        const uint32_t kh = static_cast<uint32_t>(blockIdx.y);                                    \
        if (t0 >= a.m_tokens || kh >= a.num_kv_heads) return;                                     \
        qsa_rkv_prefill_sdot4_impl<KBITS, VBITS, false>(t0, kh, 0u, 1u, a, 0ull, 0ull);           \
    }                                                                                             \
    extern "C" __global__ __launch_bounds__(256, 2)                                               \
    void hix2_qwen4_qsa_attn_prefill_split_rkv_##SUFFIX(Hix2Qwen4QsaAttnSplitRkvArgs args) {      \
        const Hix2Qwen4QsaAttnSplitArgs& sa = args.base;                                          \
        if (sa.num_kv_heads == 0u || (sa.num_q_heads % sa.num_kv_heads) != 0u) return;            \
        const uint32_t gqa = sa.num_q_heads / sa.num_kv_heads;                                    \
        if (gqa == 0u || gqa > 8u || sa.head_dim != 256u) return;                                 \
        const uint32_t chunk_br = (gqa <= 4u) ? 8u : (32u / gqa);                                 \
        const uint32_t t0 = static_cast<uint32_t>(blockIdx.x) * chunk_br;                         \
        const uint32_t kh = static_cast<uint32_t>(blockIdx.y);                                    \
        const uint32_t sp = static_cast<uint32_t>(blockIdx.z);                                    \
        if (t0 >= sa.m_tokens || kh >= sa.num_kv_heads || sp >= sa.num_splits) return;            \
        Hix2Qwen4QsaAttnArgs a{};                                                                 \
        a.q_va = sa.q_va;                                                                         \
        a.kv_pool_va = sa.kv_pool_va;                                                             \
        a.block_table_va = sa.block_table_va;                                                     \
        a.sel_blocks_va = sa.sel_blocks_va;                                                       \
        a.sel_counts_va = sa.sel_counts_va;                                                       \
        a.m_tokens = sa.m_tokens;                                                                 \
        a.pos_start = sa.pos_start;                                                               \
        a.seq_len_total = sa.seq_len_total;                                                       \
        a.num_q_heads = sa.num_q_heads;                                                           \
        a.num_kv_heads = sa.num_kv_heads;                                                         \
        a.head_dim = sa.head_dim;                                                                 \
        a.block_size = sa.block_size;                                                             \
        a.compress_ratio = sa.compress_ratio;                                                     \
        a.max_sel_blocks = sa.max_sel_blocks;                                                     \
        a.use_sparse = sa.use_sparse;                                                             \
        a.attn_scale = sa.attn_scale;                                                             \
        a.kv_mode = sa.kv_mode;                                                                   \
        a.kv_res_va = sa.kv_res_va;                                                               \
        qsa_rkv_prefill_sdot4_impl<KBITS, VBITS, true>(                                           \
            t0, kh, sp, sa.num_splits, a, sa.partial_ml_va, sa.partial_acc_va);                   \
    }

DEFINE_QSA_RKV_PREFILL_PAIR(8b, 8u, 8u)
DEFINE_QSA_RKV_PREFILL_PAIR(6b, 6u, 6u)
DEFINE_QSA_RKV_PREFILL_PAIR(5b, 6u, 4u)
DEFINE_QSA_RKV_PREFILL_PAIR(4b, 4u, 4u)
DEFINE_QSA_RKV_PREFILL_PAIR(hi4, 4u, 4u)
#undef DEFINE_QSA_RKV_PREFILL_PAIR
