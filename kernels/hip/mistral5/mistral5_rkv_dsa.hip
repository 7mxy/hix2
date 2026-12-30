// Mistral-5 DSA with HI2-KV Rotated Compressed KV Cache
// (hi2-8b, hi2-6b, asymmetric hi2-5b K=6b/V=4b/idx=u5, hi2-4b, and hi4-kv Q8xK4).
//
// Strictly address_space(1) global pointers (zero flat_* ops), zero raw arch #ifdefs,
// double-buffered 8-key LDS tile (<= 8.5 KiB LDS, 1 barrier/tile), zero scratch,
// 1 Wave32/query-head (8 query heads/CTA cooperating on MQA K/V loads -> 8x lower HBM traffic).
//
// Reuses hix2_kir_rkv_gqa.h + RDNA2 native 2x kir_dot8_i4 (has_dot8_i4 = true:
// gfx1030/gfx1031, zero K unpack) with sdot4 fallback on !has_dot8_i4 (gfx1011/gfx1100).

#include "hix2_abi.h"
#include "hix2_common.h"
#include "hix2_kir_mall.h"
#include "hix2_kir_rkv_gqa.h"

namespace {

constexpr uint32_t kM5RkvTileK = 8u;
constexpr uint32_t kM5RkvMaxSink = 4u;
constexpr uint32_t kM5RkvMaxWin = 32u;
constexpr uint32_t kM5RkvMaxSide = kM5RkvMaxSink + kM5RkvMaxWin;

template <uint32_t Bits>
__device__ __forceinline__ constexpr uint32_t m5_rkv_mode_for_bits() {
    return (Bits == 8u) ? HIX2_KV_MODE_HI2_8B
         : (Bits == 6u) ? HIX2_KV_MODE_HI2_6B
         : (Bits == 5u) ? HIX2_KV_MODE_HI2_5B
                        : HIX2_KV_MODE_HI2_4B;
}

template <uint32_t Bits>
__device__ __forceinline__ constexpr uint32_t m5_rkv_rec_u32_d256() {
    return (Bits == 8u) ? 68u : (Bits == 6u) ? 52u : (Bits == 5u) ? 44u : 36u;
}

template <uint32_t KBits, uint32_t VBits, bool UseHi4, bool IsSplit>
__device__ __forceinline__ void m5_rkv_mqa_impl(
    uint32_t h_base,
    uint32_t sp,
    uint32_t num_splits,
    uint32_t m,
    uint32_t cur_pos,
    uint64_t q_va,
    uint64_t k_cache_va,
    uint64_t v_cache_va,
    uint64_t topk_ids_va,
    uint64_t block_table_va,
    uint64_t partial_va,
    uint64_t lse_va,
    uint64_t out_va,
    uint32_t n_q_heads,
    uint32_t topk,
    float scale,
    uint64_t side_slot_va,
    uint32_t side_sink_rows,
    uint32_t side_win_cap) {
    constexpr uint32_t kKRowU32 = m5_rkv_rec_u32_d256<KBits>();
    constexpr uint32_t kVRowU32 = m5_rkv_rec_u32_d256<VBits>();
    constexpr uint32_t kKRowU4 = kKRowU32 >> 2;
    constexpr uint32_t kVRowU4 = kVRowU32 >> 2;
    constexpr uint32_t kKBytes = kKRowU32 << 2;
    constexpr uint32_t kVBytes = kVRowU32 << 2;
    constexpr uint32_t kKBlkBytes = 16u * kKBytes;
    constexpr uint32_t kVBlkBytes = 16u * kVBytes;
    constexpr bool kUseDot8 = (UseHi4 && KBits == 4u && VBits == 4u && hix2_kir::kTargetArch.has_dot8_i4);
    constexpr float kMidBiasK = (KBits == 8u) ? 0.0f : 0.5f;
    constexpr float kMidBiasV = (VBits == 8u) ? 0.0f : 0.5f;
    constexpr float kPVBias = kUseDot8 ? (kMidBiasV - 8.0f) : (kMidBiasV - 128.0f);

    const uint32_t tid = static_cast<uint32_t>(threadIdx.x);
    const uint32_t wave = tid >> 5;
    const uint32_t lane = tid & 31u;
    const uint32_t g_in_b = lane >> 3;
    const uint32_t tl = lane & 7u;
    const uint32_t h = h_base + wave;
    const bool active = (h < n_q_heads);

    const uint32_t n_valid = cur_pos + 1u;
    const bool use_topk = (topk_ids_va != 0ull && n_valid > topk);
    const uint32_t eff_len = use_topk ? topk : n_valid;
    const uint32_t eff_splits = (num_splits > 0u) ? num_splits : 1u;
    const uint32_t chunk = (eff_len + eff_splits - 1u) / eff_splits;
    const uint32_t k0 = sp * chunk;
    const uint32_t k1 = min(eff_len, k0 + chunk);

    G_CPTR(uint32_t) blk_tbl = reinterpret_cast<G_CPTR(uint32_t)>(block_table_va);
    G_CPTR(int32_t) tk_ids = use_topk
        ? (reinterpret_cast<G_CPTR(int32_t)>(topk_ids_va) + static_cast<uint64_t>(m) * topk)
        : nullptr;
    G_CPTR(uint8_t) kc = reinterpret_cast<G_CPTR(uint8_t)>(k_cache_va);
    G_CPTR(uint8_t) vc = reinterpret_cast<G_CPTR(uint8_t)>(v_cache_va);

    const bool has_side = (side_slot_va != 0ull) &&
                          (side_sink_rows <= kM5RkvMaxSink) &&
                          (side_win_cap <= kM5RkvMaxWin) &&
                          ((side_sink_rows + side_win_cap) > 0u);
    const uint32_t n_slots = has_side ? (side_sink_rows + side_win_cap) : 0u;
    G_CPTR(uint16_t) side_k = has_side ? reinterpret_cast<G_CPTR(uint16_t)>(side_slot_va) : nullptr;
    G_CPTR(uint16_t) side_v = has_side ? (side_k + static_cast<uint64_t>(n_slots) * 256u) : nullptr;
    G_CPTR(uint32_t) tags = has_side
        ? reinterpret_cast<G_CPTR(uint32_t)>(side_slot_va + static_cast<uint64_t>(n_slots) * 1024u)
        : nullptr;

    if (k0 >= k1) {
        if (!active) return;
        if constexpr (IsSplit) {
            const uint64_t lse_idx = (static_cast<uint64_t>(m) * n_q_heads + h) * eff_splits + sp;
            if (lane == 0u) reinterpret_cast<G_PTR(float)>(lse_va)[lse_idx] = -1.0e30f;
            G_PTR(float) po = reinterpret_cast<G_PTR(float)>(partial_va) + lse_idx * 256u;
            #pragma unroll
            for (int b = 0; b < 2; ++b) {
                *reinterpret_cast<G_PTR(float4)>(po + b * 128u + lane * 4u) = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
            }
        } else {
            G_PTR(uint16_t) o_row = reinterpret_cast<G_PTR(uint16_t)>(out_va) +
                (static_cast<uint64_t>(m) * n_q_heads + h) * 256u;
            #pragma unroll
            for (int b = 0; b < 2; ++b) {
                *reinterpret_cast<G_PTR(uint2)>(o_row + b * 128u + lane * 4u) = make_uint2(0u, 0u);
            }
        }
        return;
    }

    __shared__ uint32_t s_k[2][kM5RkvTileK][kKRowU32];
    __shared__ uint32_t s_v[2][kM5RkvTileK][kVRowU32];
    __shared__ uint8_t s_valid[2][kM5RkvTileK];
    __shared__ uint32_t s_prot_kp[kM5RkvMaxSide];

    uint2 qp[2] = { make_uint2(0u, 0u), make_uint2(0u, 0u) };
    float acc[8] = { 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f };
    if (active) {
        G_CPTR(uint16_t) q_ptr = reinterpret_cast<G_CPTR(uint16_t)>(q_va) +
            (static_cast<uint64_t>(m) * n_q_heads + h) * 256u;
        #pragma unroll
        for (int b = 0; b < 2; ++b) {
            qp[b] = *reinterpret_cast<G_CPTR(uint2)>(q_ptr + b * 128u + lane * 4u);
        }
    }

    const float scale_l2 = scale * HIX2_LOG2E;
    float m_l2 = -1.0e30f;
    float l_sum = 0.0f;

    auto resolve_kp = [&](uint32_t idx, uint32_t& out_kp) __attribute__((always_inline)) -> bool {
        if (idx >= k1) return false;
        if (!use_topk) {
            out_kp = idx;
            return true;
        }
        const int32_t kp = tk_ids[idx];
        if (kp < 0 || static_cast<uint32_t>(kp) >= n_valid) return false;
        out_kp = static_cast<uint32_t>(kp);
        return true;
    };

    // Phase 1: Hoist self-verifying S4+W32 exact-FP16 tokens BEFORE single FWHT-32.
    if (has_side) {
        if (tid < n_slots) s_prot_kp[tid] = 0u;
        __syncthreads();
        if (!use_topk) {
            if (tid < n_slots) {
                const uint32_t tag = tags[tid];
                if (tag != 0u) {
                    const uint32_t kp = tag - 1u;
                    if (kp >= k0 && kp < k1) s_prot_kp[tid] = tag;
                }
            }
        } else {
            for (uint32_t idx = k0 + tid; idx < k1; idx += 256u) {
                uint32_t kp = 0u, slot = 0u;
                if (resolve_kp(idx, kp) && hix2_kir::rkv_prot_slot(kp, tags, side_sink_rows, side_win_cap, slot)) {
                    s_prot_kp[slot] = kp + 1u;
                }
            }
        }
        __syncthreads();
        if (active) {
            for (uint32_t slot = 0u; slot < n_slots; ++slot) {
                if (s_prot_kp[slot] == 0u) continue;
                G_CPTR(uint16_t) ks = side_k + static_cast<uint64_t>(slot) * 256u;
                G_CPTR(uint16_t) vs = side_v + static_cast<uint64_t>(slot) * 256u;
                float dot = 0.0f;
                #pragma unroll
                for (int b = 0; b < 2; ++b) {
                    const uint2 kv = *reinterpret_cast<G_CPTR(uint2)>(ks + b * 128u + lane * 4u);
                    dot = hix2_dot2_u32(qp[b].x, kv.x, dot);
                    dot = hix2_dot2_u32(qp[b].y, kv.y, dot);
                }
                const float sc_l2 = hix2_kir::rkv_wave_sum_asc_f32(dot) * scale_l2;
                float w;
                if (sc_l2 > m_l2) {
                    const float a = (m_l2 > -1.0e29f) ? hw_exp2_f32(m_l2 - sc_l2) : 0.0f;
                    l_sum *= a;
                    #pragma unroll
                    for (int i = 0; i < 8; ++i) acc[i] *= a;
                    m_l2 = sc_l2;
                    w = 1.0f;
                } else {
                    w = hw_exp2_f32(sc_l2 - m_l2);
                }
                l_sum += w;
                #pragma unroll
                for (int b = 0; b < 2; ++b) {
                    const uint2 vv = *reinterpret_cast<G_CPTR(uint2)>(vs + b * 128u + lane * 4u);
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

    // Phase 2: Double-buffered compressed HI2-KV/HI4-KV in rotated FWHT-32 basis.
    if (active) {
        #pragma unroll
        for (int b = 0; b < 2; ++b) {
            const uint32_t g = static_cast<uint32_t>(b) * 4u + g_in_b;
            float q0, q1, q2, q3;
            hix2_unpack_h2_word(qp[b].x, q0, q1);
            hix2_unpack_h2_word(qp[b].y, q2, q3);
            hix2_kir::rkv_fwht32_fwd_b4(q0, q1, q2, q3, g, lane);
            qp[b] = make_uint2(hix2_kir::rkv_gqa_pack_h2(q0, q1), hix2_kir::rkv_gqa_pack_h2(q2, q3));
            hix2_kir::rkv_fwht32_fwd_b4(acc[b * 4 + 0], acc[b * 4 + 1], acc[b * 4 + 2], acc[b * 4 + 3], g, lane);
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
                if constexpr (kUseDot8) {
                    hix2_kir::rkv_q8_split_b4(q0, q1, q2, q3, scale_l2, kMidBiasK,
                                              q_hi_u32[b], q_lo_u32[b], q_sc[b], q_bias[b]);
                } else {
                    float fsum_unused = 0.0f;
                    const float amax = __builtin_bit_cast(float, hix2_group8_absmax_and_sum(q0, q1, q2, q3, fsum_unused));
                    q_sc[b] = amax * (1.0f / 127.0f) * scale_l2;
                    q_bias[b] = kMidBiasK * ((q0 + q1) + (q2 + q3)) * scale_l2;
                    const float inv = (amax > 0.0f) ? (127.0f / amax) : 0.0f;
                    q_i8[b] = static_cast<int32_t>(hix2_pack_i8x4_from_f(q0, q1, q2, q3, inv));
                }
            }
        }
    }

    auto prefetch_kv = [&](uint32_t buf, uint32_t idx, uint4& pf0, uint32_t& pv) __attribute__((always_inline)) {
        pf0 = make_uint4(0u, 0u, 0u, 0u);
        pv = 0u;
        uint32_t kp = 0u;
        if (!resolve_kp(idx, kp)) return;
        if (has_side) {
            uint32_t dummy = 0u;
            if (hix2_kir::rkv_prot_slot(kp, tags, side_sink_rows, side_win_cap, dummy)) return;
        }
        pv = 1u;
        const uint32_t pb = (block_table_va != 0ull) ? blk_tbl[kp >> 4] : (kp >> 4);
        const uint32_t ps = kp & 15u;
        G_CPTR(uint4) k_src = reinterpret_cast<G_CPTR(uint4)>(kc + static_cast<uint64_t>(pb) * kKBlkBytes + static_cast<uint64_t>(ps) * kKBytes);
        G_CPTR(uint4) v_src = reinterpret_cast<G_CPTR(uint4)>(vc + static_cast<uint64_t>(pb) * kVBlkBytes + static_cast<uint64_t>(ps) * kVBytes);
        if (lane < kKRowU4) {
            pf0 = k_src[lane];
        } else if (lane < kKRowU4 + kVRowU4) {
            pf0 = v_src[lane - kKRowU4];
        }
        if constexpr (kKRowU4 + kVRowU4 > 32u) {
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
    prefetch_kv(0u, k0 + wave, pf0, pv);
    store_kv_lds(0u, pf0, pv);
    __syncthreads();

    uint32_t cur_buf = 0u;
    for (uint32_t base = k0; base < k1; base += kM5RkvTileK) {
        const uint32_t nxt_buf = cur_buf ^ 1u;
        const bool has_next = (base + kM5RkvTileK < k1);
        if (has_next) prefetch_kv(nxt_buf, base + kM5RkvTileK + wave, pf0, pv);
        if (active) {
            const uint32_t rem = k1 - base;
            const uint32_t tile_n = (rem < kM5RkvTileK) ? rem : kM5RkvTileK;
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
                            hix2_kir::rkv_decode_x4_i8_rec<KBits, 256u>(k_rec, g, tl, kw, ksc);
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
                        hix2_kir::rkv_decode_x4_i8_rec<KBits, 256u>(k_rec, g, tl, kw, ksc);
                        const uint2 kh2 = hix2_kir::rkv_i8x4_to_h2_pair<KBits>(kw, ksc);
                        dot = hix2_dot2_u32(qp[b].x, kh2.x, dot);
                        dot = hix2_dot2_u32(qp[b].y, kh2.y, dot);
                    }
                    sc_l2 = hix2_kir::rkv_wave_sum_asc_f32(dot) * scale_l2;
                }

                float w;
                if (sc_l2 > m_l2) {
                    const float a = (m_l2 > -1.0e29f) ? hw_exp2_f32(m_l2 - sc_l2) : 0.0f;
                    l_sum *= a;
                    #pragma unroll
                    for (int i = 0; i < 8; ++i) acc[i] *= a;
                    if constexpr (UseHi4) {
                        #pragma unroll
                        for (int b = 0; b < 2; ++b) zp_acc[b] *= a;
                    }
                    m_l2 = sc_l2;
                    w = 1.0f;
                } else {
                    w = hw_exp2_f32(sc_l2 - m_l2);
                }
                l_sum += w;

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
                        hix2_kir::rkv_decode_x4_i8_rec<VBits, 256u>(v_rec, g, tl, vw, vsc);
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
                        hix2_kir::rkv_decode_x4_i8_rec<VBits, 256u>(v_rec, g, tl, vw, vsc);
                        const uint2 vh2 = hix2_kir::rkv_i8x4_to_h2_pair<VBits>(vw, vsc);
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

    if (!active) return;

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
        hix2_kir::rkv_fwht32_inv_b4(acc[b * 4 + 0], acc[b * 4 + 1], acc[b * 4 + 2], acc[b * 4 + 3], g, lane);
    }

    const float inv_s = (l_sum > 0.0f) ? (1.0f / l_sum) : 0.0f;
    if constexpr (IsSplit) {
        // Matches hix2_mistral5_dsa_mqa_reduce_f16: normalized partial + natural-log lse.
        const uint64_t lse_idx = (static_cast<uint64_t>(m) * n_q_heads + h) * eff_splits + sp;
        G_PTR(float) po = reinterpret_cast<G_PTR(float)>(partial_va) + lse_idx * 256u;
        #pragma unroll
        for (int b = 0; b < 2; ++b) {
            *reinterpret_cast<G_PTR(float4)>(po + b * 128u + lane * 4u) = make_float4(
                acc[b * 4 + 0] * inv_s, acc[b * 4 + 1] * inv_s,
                acc[b * 4 + 2] * inv_s, acc[b * 4 + 3] * inv_s);
        }
        if (lane == 0u) {
            constexpr float kLn2 = 0.6931471805599453f;
            reinterpret_cast<G_PTR(float)>(lse_va)[lse_idx] =
                (l_sum > 0.0f) ? (m_l2 * kLn2 + logf(l_sum)) : -1.0e30f;
        }
    } else {
        G_PTR(uint16_t) o_row = reinterpret_cast<G_PTR(uint16_t)>(out_va) +
            (static_cast<uint64_t>(m) * n_q_heads + h) * 256u;
        #pragma unroll
        for (int b = 0; b < 2; ++b) {
            *reinterpret_cast<G_PTR(uint2)>(o_row + b * 128u + lane * 4u) = make_uint2(
                hix2_kir::rkv_gqa_pack_h2(acc[b * 4 + 0] * inv_s, acc[b * 4 + 1] * inv_s),
                hix2_kir::rkv_gqa_pack_h2(acc[b * 4 + 2] * inv_s, acc[b * 4 + 3] * inv_s));
        }
    }
}

// DSA indexer scoring reading FWHT-32 rotated HI2-KV idx_k (idx_dim=128, 4 groups of 32).
// Grid: (ceil(scores_stride / 64), m_tokens, 1), Block: (256, 1, 1) -> 8 Wave32s, 8 keys/wave.
template <uint32_t IdxBits>
__device__ __forceinline__ void m5_rkv_idx_scores_impl(const Hix2Mistral5DsaIdxScoresArgs& args) {
    if (args.head_dim != 128u || args.n_heads == 0u || args.n_heads > 64u) return;
    const uint32_t k0 = static_cast<uint32_t>(blockIdx.x) * 64u;
    const uint32_t m = static_cast<uint32_t>(blockIdx.y);
    if (m >= args.m_tokens) return;

    const uint32_t q_start = (args.q_start_ptr_va != 0ull)
        ? *reinterpret_cast<G_CPTR(uint32_t)>(args.q_start_ptr_va)
        : args.q_start_imm;
    const uint32_t q_abs = q_start + m;
    const uint32_t tid = static_cast<uint32_t>(threadIdx.x);
    const uint32_t wave = tid >> 5;
    const uint32_t lane = tid & 31u;
    const uint32_t tl = lane & 7u;
    const uint32_t g = lane >> 3; // 0..3 -> exact 128 dims!

    constexpr uint32_t kIdxRowBytes =
        (IdxBits == 8u) ? 136u : (IdxBits == 6u) ? 104u : (IdxBits == 5u) ? 88u : 72u;
    constexpr uint32_t kIdxBlkBytes = 16u * kIdxRowBytes;

    // Rotate and decode this wave's 8 keys into shared memory once? No — even better,
    // rotate each key's Q_idx once into sQ[n_heads][32] uint2x2 (max 64*128*2 = 16 KiB)
    // and stream 1 key per lane group!
    __shared__ uint2 s_q[64][32];
    __shared__ float s_w[64];

    G_CPTR(uint16_t) q_base = reinterpret_cast<G_CPTR(uint16_t)>(args.q_idx_va) +
        static_cast<uint64_t>(m) * args.n_heads * 128u;
    G_CPTR(uint16_t) w_base = reinterpret_cast<G_CPTR(uint16_t)>(args.w_proj_va) +
        static_cast<uint64_t>(m) * args.n_heads;

    for (uint32_t h = wave; h < args.n_heads; h += 8u) {
        const uint2 qv = *reinterpret_cast<G_CPTR(uint2)>(q_base + static_cast<uint64_t>(h) * 128u + lane * 4u);
        float q0, q1, q2, q3;
        hix2_unpack_h2_word(qv.x, q0, q1);
        hix2_unpack_h2_word(qv.y, q2, q3);
        hix2_kir::rkv_fwht32_fwd_b4(q0, q1, q2, q3, g, lane);
        s_q[h][lane] = make_uint2(hix2_kir::rkv_gqa_pack_h2(q0, q1), hix2_kir::rkv_gqa_pack_h2(q2, q3));
        if (lane == 0u) s_w[h] = hix2_h_bits2f(w_base[h]) * args.scale;
    }
    __syncthreads();

    G_CPTR(uint8_t) ikc = reinterpret_cast<G_CPTR(uint8_t)>(args.k_idx_cache_va);
    G_CPTR(uint32_t) blk_tbl = reinterpret_cast<G_CPTR(uint32_t)>(args.block_table_va);
    G_PTR(float) sc_row = reinterpret_cast<G_PTR(float)>(args.scores_out_va) +
        static_cast<uint64_t>(m) * args.scores_stride;

    for (uint32_t kb = wave; kb < 64u; kb += 8u) {
        const uint32_t kp = k0 + kb;
        if (kp >= args.scores_stride) continue;
        if (kp > q_abs) {
            if (lane == 0u) sc_row[kp] = -1.0e30f;
            continue;
        }
        const uint32_t pb = (args.block_table_va != 0ull) ? blk_tbl[kp >> 4] : (kp >> 4);
        const uint32_t ps = kp & 15u;
        G_CPTR(uint8_t) k_rec = ikc + static_cast<uint64_t>(pb) * kIdxBlkBytes + static_cast<uint64_t>(ps) * kIdxRowBytes;
        uint32_t kw = 0u;
        float ksc = 0.0f;
        hix2_kir::rkv_decode_x4_i8_global<IdxBits, 128u>(k_rec, g, tl, kw, ksc);
        const uint2 kh2 = hix2_kir::rkv_i8x4_to_h2_pair<IdxBits>(kw, ksc);
        float tot = 0.0f;
        for (uint32_t h = 0u; h < args.n_heads; ++h) {
            const uint2 qh2 = s_q[h][lane];
            float d = hix2_dot2_u32(qh2.x, kh2.x, 0.0f);
            d = hix2_dot2_u32(qh2.y, kh2.y, d);
            d = hix2_kir::rkv_wave_sum_asc_f32(d);
            if (d > 0.0f) tot += d * s_w[h];
        }
        if (lane == 0u) sc_row[kp] = tot;
    }
}

} // namespace

// Commit K/V (D=256) and idx_k (idx_dim=128) into HI2-KV paged pools + optional S4+W32 side-slot.
// Grid: (m_tokens, 1, 1), Block: (256, 1, 1) -> 8 Wave32s covering all 8 g32 groups of D=256.
extern "C" __global__ __launch_bounds__(256)
void hix2_mistral5_dsa_kv_commit_rkv(Hix2Mistral5DsaKvCommitRkvArgs rargs) {
    const Hix2Mistral5DsaKvCommitArgs& args = rargs.base;
    const uint32_t t = static_cast<uint32_t>(blockIdx.x);
    if (t >= args.m_tokens || args.head_dim != 256u || args.idx_dim != 128u ||
        !hix2_kir::rkv_gqa_valid_mode(args.kv_mode)) return;

    const uint32_t tid = static_cast<uint32_t>(threadIdx.x);
    const uint32_t wave = tid >> 5;
    const uint32_t lane = tid & 31u;
    const uint32_t pos0 = (args.pos_ptr_va != 0ull)
        ? *reinterpret_cast<G_CPTR(uint32_t)>(args.pos_ptr_va)
        : args.pos_imm;
    const uint32_t pos = pos0 + t;
    if (pos >= args.max_seq_len) return;

    const uint32_t blk = (args.block_table_va != 0ull)
        ? reinterpret_cast<G_CPTR(uint32_t)>(args.block_table_va)[pos >> 4]
        : (pos >> 4);
    const uint32_t ps = pos & 15u;

    const uint32_t k_mode = hix2_kir::rkv_gqa_k_mode(args.kv_mode);
    const uint32_t v_mode = hix2_kir::rkv_gqa_v_mode(args.kv_mode);
    const uint64_t k_rec_b = hix2_kir::rkv_record_bytes(k_mode, 256u);
    const uint64_t v_rec_b = hix2_kir::rkv_record_bytes(v_mode, 256u);
    const uint64_t ik_rec_b = hix2_kir::rkv_record_bytes(args.kv_mode, 128u);

    G_CPTR(uint16_t) k_src = reinterpret_cast<G_CPTR(uint16_t)>(args.k_in_va) + static_cast<uint64_t>(t) * 256u;
    G_CPTR(uint16_t) v_src = reinterpret_cast<G_CPTR(uint16_t)>(args.v_in_va) + static_cast<uint64_t>(t) * 256u;
    const uint16_t kb = k_src[tid];
    const uint16_t vb = v_src[tid];

    // Optional race-free S4+W32 exact-FP16 side-slot write.
    if (rargs.side_slot_va != 0ull && rargs.side_sink_rows <= kM5RkvMaxSink && rargs.side_win_cap <= kM5RkvMaxWin) {
        const uint32_t n_slots = rargs.side_sink_rows + rargs.side_win_cap;
        uint32_t slot = n_slots;
        if (pos < rargs.side_sink_rows) {
            slot = pos;
        } else if (rargs.side_win_cap > 0u && (t + rargs.side_win_cap) >= args.m_tokens) {
            slot = rargs.side_sink_rows + (pos % rargs.side_win_cap);
        }
        if (slot < n_slots) {
            G_PTR(uint16_t) sk = reinterpret_cast<G_PTR(uint16_t)>(rargs.side_slot_va) + static_cast<uint64_t>(slot) * 256u;
            G_PTR(uint16_t) sv = reinterpret_cast<G_PTR(uint16_t)>(rargs.side_slot_va) + static_cast<uint64_t>(n_slots + slot) * 256u;
            sk[tid] = kb;
            sv[tid] = vb;
            if (tid == 0u) {
                reinterpret_cast<G_PTR(uint32_t)>(rargs.side_slot_va + static_cast<uint64_t>(n_slots) * 1024u)[slot] = pos + 1u;
            }
        }
    }

    if (args.k_cache_va != 0ull) {
        G_PTR(uint8_t) k_dst = reinterpret_cast<G_PTR(uint8_t)>(args.k_cache_va) +
            (static_cast<uint64_t>(blk) * 16u + ps) * k_rec_b;
        const float ky = hix2_kir::rkv_fwht32_fwd(hix2_h_bits2f(kb), lane, wave);
        hix2_kir::rkv_encode_group32(ky, lane, wave, 256u, k_mode, k_dst);
    }
    if (args.v_cache_va != 0ull) {
        G_PTR(uint8_t) v_dst = reinterpret_cast<G_PTR(uint8_t)>(args.v_cache_va) +
            (static_cast<uint64_t>(blk) * 16u + ps) * v_rec_b;
        const float vy = hix2_kir::rkv_fwht32_fwd(hix2_h_bits2f(vb), lane, wave);
        hix2_kir::rkv_encode_group32(vy, lane, wave, 256u, v_mode, v_dst);
    }
    if (args.idx_k_cache_va != 0ull && wave < 4u) {
        G_CPTR(uint16_t) ik_src = reinterpret_cast<G_CPTR(uint16_t)>(args.idx_k_in_va) + static_cast<uint64_t>(t) * 128u;
        G_PTR(uint8_t) ik_dst = reinterpret_cast<G_PTR(uint8_t)>(args.idx_k_cache_va) +
            (static_cast<uint64_t>(blk) * 16u + ps) * ik_rec_b;
        const float iy = hix2_kir::rkv_fwht32_fwd(hix2_h_bits2f(ik_src[wave * 32u + lane]), lane, wave);
        hix2_kir::rkv_encode_group32(iy, lane, wave, 128u, args.kv_mode, ik_dst);
    }
}

extern "C" __global__ __launch_bounds__(256)
void hix2_mistral5_dsa_idx_scores_rkv_8b(Hix2Mistral5DsaIdxScoresArgs args) { m5_rkv_idx_scores_impl<8u>(args); }
extern "C" __global__ __launch_bounds__(256)
void hix2_mistral5_dsa_idx_scores_rkv_6b(Hix2Mistral5DsaIdxScoresArgs args) { m5_rkv_idx_scores_impl<6u>(args); }
extern "C" __global__ __launch_bounds__(256)
void hix2_mistral5_dsa_idx_scores_rkv_5b(Hix2Mistral5DsaIdxScoresArgs args) { m5_rkv_idx_scores_impl<5u>(args); }
extern "C" __global__ __launch_bounds__(256)
void hix2_mistral5_dsa_idx_scores_rkv_4b(Hix2Mistral5DsaIdxScoresArgs args) { m5_rkv_idx_scores_impl<4u>(args); }

#define DEFINE_M5_RKV_PAIR(SUFFIX, KBITS, VBITS, USE_HI4)                                              \
    extern "C" __global__ KIR_LAUNCH_BOUNDS_W32(256, 12)                                               \
    void hix2_mistral5_dsa_mqa_decode_rkv_##SUFFIX(Hix2Mistral5DsaMqaDecodeRkvArgs args) {             \
        const Hix2Mistral5DsaMqaDecodeArgs& a = args.base;                                             \
        const uint32_t h_base = static_cast<uint32_t>(blockIdx.x) * 8u;                                \
        const uint32_t sp = static_cast<uint32_t>(blockIdx.y);                                         \
        const uint32_t m = static_cast<uint32_t>(blockIdx.z);                                          \
        if (h_base >= a.n_q_heads || sp >= a.num_splits || m >= a.m_tokens || a.head_dim != 256u) return; \
        const uint32_t cur_pos = ((a.pos_ptr_va != 0ull) ? *reinterpret_cast<G_CPTR(uint32_t)>(a.pos_ptr_va) : a.pos_imm) + m; \
        m5_rkv_mqa_impl<KBITS, VBITS, USE_HI4, true>(                                                  \
            h_base, sp, a.num_splits, m, cur_pos, a.q_va, a.k_cache_va, a.v_cache_va,                  \
            a.topk_ids_va, a.block_table_va, a.partial_va, a.lse_va, 0ull,                             \
            a.n_q_heads, a.topk, a.scale, args.side_slot_va, args.side_sink_rows, args.side_win_cap);  \
    }                                                                                                  \
    extern "C" __global__ KIR_LAUNCH_BOUNDS_W32(256, 12)                                               \
    void hix2_mistral5_dsa_mqa_prefill_rkv_##SUFFIX(Hix2Mistral5DsaMqaPrefillRkvArgs args) {           \
        const Hix2Mistral5DsaMqaPrefillArgs& a = args.base;                                            \
        const uint32_t h_base = static_cast<uint32_t>(blockIdx.x) * 8u;                                \
        const uint32_t m = static_cast<uint32_t>(blockIdx.y);                                          \
        if (h_base >= a.n_q_heads || m >= a.m_tokens || a.head_dim != 256u) return;                    \
        const uint32_t cur_pos = a.q_start_pos + m;                                                    \
        m5_rkv_mqa_impl<KBITS, VBITS, USE_HI4, false>(                                                 \
            h_base, 0u, 1u, m, cur_pos, a.q_va, a.k_cache_va, a.v_cache_va,                            \
            a.topk_ids_va, a.block_table_va, 0ull, 0ull, a.out_va,                                     \
            a.n_q_heads, a.topk, a.scale, args.side_slot_va, args.side_sink_rows, args.side_win_cap);  \
    }

DEFINE_M5_RKV_PAIR(8b, 8u, 8u, false)
DEFINE_M5_RKV_PAIR(6b, 6u, 6u, false)
DEFINE_M5_RKV_PAIR(5b, 6u, 4u, false)
DEFINE_M5_RKV_PAIR(4b, 4u, 4u, false)
DEFINE_M5_RKV_PAIR(hi4, 4u, 4u, true)
#undef DEFINE_M5_RKV_PAIR
