#pragma once
// HIX2-KIR Megakernel-Friendly Exact-FP32 (Order-Preserving uint32) Radix Top-K
// Select & Half-Wave Helpers.
//
// Zero static __shared__ allocations: all scratch lives in the caller-supplied
// KirQsaTopkU32LdsT<MsbBits, CandCap> struct (16 KiB union for <11, 2048>,
// fitting inside MegaSmem's existing 26 KiB union with zero LDS growth;
// <10, 1024> fits inside 8.3 KiB for MTP megakernel's <=16 KiB static LDS budget).
//
// Replaces scalar multi-pass hix2_radix_topk_compact_u32_256 (10 passes over
// 256 KiB at 256K ctx) with 2 vectorized uint4 passes using direct LDS
// histogram atomics, exact 31-bit non-negative IEEE FP32 precision, strictly
// O(cand0_tot) deterministic lowest-index tie-breaking, and parallel LDS bitonic
// ascending output ordering.

#include "hix2_common.h"
#include "hix2_kir_math.h"
#include "hix2_kir_mma.h"

namespace hix2_kir {

template <uint32_t MsbBits = 11u, uint32_t CandCap = 2048u>
struct KirQsaTopkU32LdsT {
    static constexpr uint32_t kNumBuckets = 1u << MsbBits;
    static constexpr uint32_t kLowBits = 31u - MsbBits;
    static constexpr uint32_t kLowMask = (1u << kLowBits) - 1u;
    union {
        uint32_t s_hist_p1[2][kNumBuckets];  // 16 KiB (MsbBits=11) or 8 KiB (MsbBits=10)
        struct {
            uint32_t s_hist_lds[2][16];
            uint32_t s_cand_idx[CandCap];    // 8 KiB (2048) or 4 KiB (1024)
            uint32_t s_cand_key[CandCap];    // 8 KiB (2048) or 4 KiB (1024)
        } lds;
    } u;
    uint32_t s_bkt0;
    uint32_t s_gt0_tot;
    uint32_t s_cand0_tot;
    uint32_t s_thresh;
    uint32_t s_prefix_ok;
    uint32_t s_gt_cnt;
    uint32_t s_cand_cnt;
    uint32_t s_gt_c_cnt;
    uint32_t s_eq_c_cnt;
    uint32_t s_wave_scan2[2][8];
};

using KirQsaTopkU32Lds = KirQsaTopkU32LdsT<11u, 2048u>;
using KirQsaTopkU32LdsSmall = KirQsaTopkU32LdsT<10u, 1024u>;

__device__ __forceinline__ float kir_qsa_half_wave_sum_f32(float v) {
#if defined(HIX2_RDNA)
    float t;
    asm("v_add_f32_dpp %0, %1, %1 row_xmask:8 row_mask:0xf bank_mask:0xf bound_ctrl:1" : "=v"(t) : "v"(v));
    asm("v_add_f32_dpp %0, %1, %1 row_xmask:4 row_mask:0xf bank_mask:0xf bound_ctrl:1" : "=v"(v) : "v"(t));
    asm("v_add_f32_dpp %0, %1, %1 quad_perm:[2,3,0,1] row_mask:0xf bank_mask:0xf bound_ctrl:1" : "=v"(t) : "v"(v));
    asm("v_add_f32_dpp %0, %1, %1 quad_perm:[1,0,3,2] row_mask:0xf bank_mask:0xf bound_ctrl:1" : "=v"(v) : "v"(t));
    return v;
#else
    v += hix2_shfl_xor_f32<8>(v);
    v += hix2_shfl_xor_f32<4>(v);
    v += hix2_shfl_xor_f32<2>(v);
    v += hix2_shfl_xor_f32<1>(v);
    return v;
#endif
}

__device__ __forceinline__ float kir_qsa_dot4_h2_u4(uint4 qv, uint4 kv) {
    float d = kir_dot2_f16(qv.x, kv.x, 0.0f);
    d = kir_dot2_f16(qv.y, kv.y, d);
    d = kir_dot2_f16(qv.z, kv.z, d);
    return kir_dot2_f16(qv.w, kv.w, d);
}

__device__ __forceinline__ uint32_t kir_qsa_nonneg_f32_to_u32(float v) {
    // Self-contained order-preserving non-negative IEEE FP32 -> uint32 (NaN -> 0).
    return (v > 0.0f) ? __float_as_uint(v) : 0u;
}

__device__ __forceinline__ void kir_qsa_topk_lds_barrier() {
#if defined(__HIP_DEVICE_COMPILE__)
    asm volatile("s_waitcnt lgkmcnt(0)\n\ts_barrier" ::: "memory");
#else
    __syncthreads();
#endif
}

__device__ __forceinline__ void kir_qsa_topk_sort_u32_asc_256(
    G_PTR(uint32_t) sel_blocks,
    uint32_t count,
    uint32_t tid,
    uint32_t* s_buf,
    uint32_t buf_cap) {
    if (count <= 1u || count > buf_cap) return;
    __threadfence_block();
    kir_qsa_topk_lds_barrier();
    uint32_t n_pad = 1u;
    while (n_pad < count && n_pad < buf_cap) n_pad <<= 1;
#if defined(HIX2_RDNA) || (defined(HIX2_WAVE_SIZE) && HIX2_WAVE_SIZE == 32)
    // Wave32 register/shuffle bitonic sort for n_pad == 512 using s_buf[0..1023]
    // as a ping-pong buffer: cuts 46 LDS barriers down to 7.
    if (n_pad == 512u && buf_cap >= 1024u) {
        const uint32_t lane = tid & 31u;
        const uint32_t wave = tid >> 5;
        const uint32_t i0 = wave * 64u + lane;
        const uint32_t i1 = i0 + 32u;
        uint32_t v0 = (i0 < count) ? sel_blocks[i0] : 0xFFFFFFFFu;
        uint32_t v1 = (i1 < count) ? sel_blocks[i1] : 0xFFFFFFFFu;

        auto cas_pair = [](uint32_t& a, uint32_t& b, bool asc) __attribute__((always_inline)) {
            if ((a > b) == asc) {
                const uint32_t t = a;
                a = b;
                b = t;
            }
        };
        auto cas_shfl = [lane](uint32_t& v, uint32_t j, bool asc) __attribute__((always_inline)) {
            const uint32_t o = static_cast<uint32_t>(__shfl_xor(static_cast<int>(v), static_cast<int>(j), HIX2_WAVE_SIZE));
            const bool take_max = (((lane & j) != 0u) == asc);
            v = take_max ? ((v > o) ? v : o) : ((v < o) ? v : o);
        };
        auto wave_tail = [&](bool asc) __attribute__((always_inline)) {
            cas_pair(v0, v1, asc);
            #pragma unroll
            for (uint32_t j = 16u; j > 0u; j >>= 1) {
                cas_shfl(v0, j, asc);
                cas_shfl(v1, j, asc);
            }
        };
        auto lds_step = [&](const uint32_t* src, uint32_t* dst, uint32_t j, bool asc) __attribute__((always_inline)) {
            const uint32_t o0 = src[i0 ^ j];
            const uint32_t o1 = src[i1 ^ j];
            const uint32_t a0 = src[i0];
            const uint32_t a1 = src[i1];
            const bool take_max = (((i0 & j) != 0u) == asc);
            dst[i0] = take_max ? ((a0 > o0) ? a0 : o0) : ((a0 < o0) ? a0 : o0);
            dst[i1] = take_max ? ((a1 > o1) ? a1 : o1) : ((a1 < o1) ? a1 : o1);
        };
        auto lds_load_merge64 = [&](const uint32_t* src, bool asc) __attribute__((always_inline)) {
            const uint32_t a0 = src[i0];
            const uint32_t a1 = src[i1];
            const uint32_t o0 = src[i0 ^ 64u];
            const uint32_t o1 = src[i1 ^ 64u];
            const bool take_max = (((i0 & 64u) != 0u) == asc);
            v0 = take_max ? ((a0 > o0) ? a0 : o0) : ((a0 < o0) ? a0 : o0);
            v1 = take_max ? ((a1 > o1) ? a1 : o1) : ((a1 < o1) ? a1 : o1);
        };

        // k = 2..32: purely intra-wave.
        #pragma unroll
        for (uint32_t k = 2u; k <= 32u; k <<= 1) {
            const bool asc0 = ((i0 & k) == 0u);
            const bool asc1 = ((i1 & k) == 0u);
            #pragma unroll
            for (uint32_t j = k >> 1; j > 0u; j >>= 1) {
                cas_shfl(v0, j, asc0);
                cas_shfl(v1, j, asc1);
            }
        }
        // k = 64: purely intra-wave (pairs v0/v1 across +/-32).
        wave_tail((i0 & 64u) == 0u);

        uint32_t* b0 = s_buf;
        uint32_t* b1 = s_buf + 512u;

        // k = 128
        {
            const bool asc = ((i0 & 128u) == 0u);
            b0[i0] = v0;
            b0[i1] = v1;
            kir_qsa_topk_lds_barrier();
            lds_load_merge64(b0, asc);
            wave_tail(asc);
        }
        // k = 256
        {
            const bool asc = ((i0 & 256u) == 0u);
            b1[i0] = v0;
            b1[i1] = v1;
            kir_qsa_topk_lds_barrier();
            lds_step(b1, b0, 128u, asc);
            kir_qsa_topk_lds_barrier();
            lds_load_merge64(b0, asc);
            wave_tail(asc);
        }
        // k = 512 (final ascending sort)
        {
            b1[i0] = v0;
            b1[i1] = v1;
            kir_qsa_topk_lds_barrier();
            lds_step(b1, b0, 256u, true);
            kir_qsa_topk_lds_barrier();
            lds_step(b0, b1, 128u, true);
            kir_qsa_topk_lds_barrier();
            lds_load_merge64(b1, true);
            wave_tail(true);
        }

        if (i0 < count) sel_blocks[i0] = v0;
        if (i1 < count) sel_blocks[i1] = v1;
        return;
    }
#endif
    for (uint32_t i = tid; i < n_pad; i += 256u) {
        s_buf[i] = (i < count) ? sel_blocks[i] : 0xFFFFFFFFu;
    }
    kir_qsa_topk_lds_barrier();
    const uint32_t half_n = n_pad >> 1;
    #pragma nounroll
    for (uint32_t k = 2u; k <= n_pad; k <<= 1) {
        #pragma nounroll
        for (uint32_t j = k >> 1; j > 0u; j >>= 1) {
            const uint32_t lo_mask = j - 1u;
            #pragma nounroll
            for (uint32_t p = tid; p < half_n; p += 256u) {
                const uint32_t i = ((p & ~lo_mask) << 1) | (p & lo_mask);
                const uint32_t ixj = i | j;
                const uint32_t a = s_buf[i];
                const uint32_t b = s_buf[ixj];
                const bool asc = ((i & k) == 0u);
                if ((a > b) == asc) {
                    s_buf[i] = b;
                    s_buf[ixj] = a;
                }
            }
            kir_qsa_topk_lds_barrier();
        }
    }
    for (uint32_t i = tid; i < count; i += 256u) {
        sel_blocks[i] = s_buf[i];
    }
}

template <uint32_t MsbBits = 11u, uint32_t CandCap = 2048u>
__device__ __forceinline__ void kir_qsa_radix_topk_compact_u32_256(
    G_CPTR(uint32_t) scores_u32,
    uint32_t n_vis,
    uint32_t max_sel,
    uint32_t tid,
    G_PTR(uint32_t) sel_blocks,
    G_PTR(uint32_t) sel_counts,
    KirQsaTopkU32LdsT<MsbBits, CandCap>& s) {
    constexpr uint32_t kNumBuckets = KirQsaTopkU32LdsT<MsbBits, CandCap>::kNumBuckets;
    constexpr uint32_t kBktMask = kNumBuckets - 1u;
    constexpr uint32_t kLowBits = KirQsaTopkU32LdsT<MsbBits, CandCap>::kLowBits;
    constexpr uint32_t kLowMask = KirQsaTopkU32LdsT<MsbBits, CandCap>::kLowMask;
    constexpr uint32_t kGrpPerTid = kNumBuckets / 256u;
    static_assert(MsbBits == 10u || MsbBits == 11u, "MsbBits must be 10 or 11");
    constexpr int kTopLowShift = static_cast<int>(((kLowBits - 1u) / 4u) * 4u);

    if (max_sel == 0u) {
        if (tid == 0u) sel_counts[0] = 0u;
        return;
    }
    if (n_vis <= max_sel) {
        for (uint32_t b = tid; b < n_vis; b += 256u) {
            sel_blocks[b] = b;
        }
        if (tid == 0u) sel_counts[0] = n_vis;
        return;
    }

    const uint32_t w_half = tid >> 7;
    const uint32_t align_u32 = static_cast<uint32_t>((reinterpret_cast<uint64_t>(scores_u32) >> 2) & 3ull);
    const uint32_t head_raw = (4u - align_u32) & 3u;
    const uint32_t lead = (head_raw < n_vis) ? head_raw : n_vis;
    const uint32_t n_vec4 = (n_vis - lead) >> 2;
    const uint32_t tail0 = lead + (n_vec4 << 2);
    const uint32_t n_vec_full2 = n_vec4 & ~511u;
    const uint32_t n_vec_round = (n_vec4 + 255u) & ~255u;
    G_CPTR(uint4) scores_v4 = reinterpret_cast<G_CPTR(uint4)>(scores_u32 + lead);

    auto hist_p1_val = [&](uint32_t v, uint32_t* h) __attribute__((always_inline)) {
        // ReLU indexer outputs are heavily zero-sparse: skip bucket 0 atomics entirely
        // and derive bucket 0's count from n_vis - tot_nz after the scan.
        const uint32_t b = (v >> kLowBits) & kBktMask;
        if (b != 0u) atomicAdd(&h[b], 1u);
    };
    auto hist_p1_full = [&](uint4 v) __attribute__((always_inline)) {
        if ((v.x | v.y | v.z | v.w) == 0u) return;
        uint32_t* h = s.u.s_hist_p1[w_half];
        hist_p1_val(v.x, h);
        hist_p1_val(v.y, h);
        hist_p1_val(v.z, h);
        hist_p1_val(v.w, h);
    };

    for (uint32_t b = tid; b < (kNumBuckets * 2u); b += 256u) {
        s.u.s_hist_p1[b >> MsbBits][b & kBktMask] = 0u;
    }
    if (tid == 0u) {
        s.s_gt_cnt = 0u;
        s.s_cand_cnt = 0u;
        s.s_gt_c_cnt = 0u;
        s.s_eq_c_cnt = 0u;
    }
    kir_qsa_topk_lds_barrier();

    if (tid < lead) {
        hist_p1_val(scores_u32[tid], s.u.s_hist_p1[w_half]);
    }
    for (uint32_t vi = tid; vi < n_vec_full2; vi += 512u) {
        const uint4 v0 = scores_v4[vi];
        const uint4 v1 = scores_v4[vi + 256u];
        hist_p1_full(v0);
        hist_p1_full(v1);
    }
    for (uint32_t vi = n_vec_full2 + tid; vi < n_vec_round; vi += 256u) {
        if (vi < n_vec4) hist_p1_full(scores_v4[vi]);
    }
    if (tail0 + tid < n_vis) {
        hist_p1_val(scores_u32[tail0 + tid], s.u.s_hist_p1[w_half]);
    }
    kir_qsa_topk_lds_barrier();

    uint32_t grp_sum = 0u;
    #pragma unroll
    for (uint32_t k = 0u; k < kGrpPerTid; ++k) {
        const uint32_t b = kBktMask - (tid * kGrpPerTid + k);
        const uint32_t c = s.u.s_hist_p1[0][b] + s.u.s_hist_p1[1][b];
        s.u.s_hist_p1[0][b] = c;
        grp_sum += c;
    }
    uint32_t tot_nz = 0u;
    const uint32_t grp_exc = hix2_block256_exc_scan_u32(grp_sum, tid, s.s_wave_scan2[0], &tot_nz);
    if (grp_exc < max_sel && grp_exc + grp_sum >= max_sel) {
        uint32_t cur = grp_exc;
        #pragma unroll
        for (uint32_t k = 0u; k < kGrpPerTid; ++k) {
            const uint32_t b = kBktMask - (tid * kGrpPerTid + k);
            const uint32_t c = s.u.s_hist_p1[0][b];
            if (cur < max_sel && cur + c >= max_sel) {
                s.s_bkt0 = b;
                s.s_gt0_tot = cur;
                s.s_cand0_tot = c;
                break;
            }
            cur += c;
        }
    } else if (tid == 255u && grp_exc + grp_sum < max_sel) {
        s.s_bkt0 = 0u;
        s.s_gt0_tot = tot_nz;
        s.s_cand0_tot = n_vis - tot_nz;
    }
    kir_qsa_topk_lds_barrier();

    const uint32_t bkt0 = s.s_bkt0;
    const uint32_t gt0_tot = s.s_gt0_tot;
    const uint32_t cand0_tot = s.s_cand0_tot;
    const uint32_t rem_k = max_sel - gt0_tot;

    if (cand0_tot == rem_k && max_sel <= CandCap) {
        auto emit_a = [&](uint32_t k, uint32_t bi) __attribute__((always_inline)) {
            if ((k >> kLowBits) >= bkt0) sel_blocks[atomicAdd(&s.s_gt_cnt, 1u)] = bi;
        };
        if (tid < lead) emit_a(scores_u32[tid], tid);
        for (uint32_t vi = tid; vi < n_vec4; vi += 256u) {
            const uint4 v = scores_v4[vi];
            if (bkt0 != 0u && (v.x | v.y | v.z | v.w) == 0u) continue;
            const uint32_t bi = lead + (vi << 2);
            emit_a(v.x, bi + 0u);
            emit_a(v.y, bi + 1u);
            emit_a(v.z, bi + 2u);
            emit_a(v.w, bi + 3u);
        }
        if (tail0 + tid < n_vis) emit_a(scores_u32[tail0 + tid], tail0 + tid);
        kir_qsa_topk_sort_u32_asc_256(sel_blocks, max_sel, tid, s.u.lds.s_cand_idx, CandCap);
        if (tid == 0u) sel_counts[0] = max_sel;
        return;
    }

    if (cand0_tot <= CandCap && max_sel <= CandCap) {
        auto gather_b = [&](uint32_t k, uint32_t bi) __attribute__((always_inline)) {
            const uint32_t hi = k >> kLowBits;
            if (hi > bkt0) {
                sel_blocks[atomicAdd(&s.s_gt_cnt, 1u)] = bi;
            } else if (hi == bkt0) {
                const uint32_t cp = atomicAdd(&s.s_cand_cnt, 1u);
                s.u.lds.s_cand_idx[cp] = bi;
                s.u.lds.s_cand_key[cp] = k & kLowMask;
            }
        };
        if (tid < lead) gather_b(scores_u32[tid], tid);
        for (uint32_t vi = tid; vi < n_vec4; vi += 256u) {
            const uint4 v = scores_v4[vi];
            if (bkt0 != 0u && (v.x | v.y | v.z | v.w) == 0u) continue;
            const uint32_t bi = lead + (vi << 2);
            gather_b(v.x, bi + 0u);
            gather_b(v.y, bi + 1u);
            gather_b(v.z, bi + 2u);
            gather_b(v.w, bi + 3u);
        }
        if (tail0 + tid < n_vis) gather_b(scores_u32[tail0 + tid], tail0 + tid);
        kir_qsa_topk_lds_barrier();

        // Exact remaining FP32 mantissa bits via 4-bit MSB radix passes in LDS
        // (zero precision loss vs uint32_t oracle, strictly O(cand0_tot)).
        uint32_t prefix = 0u;
        uint32_t rem = rem_k;
        uint32_t eq_tot = 0u;
        #pragma nounroll
        for (int shift = kTopLowShift; shift >= 0; shift -= 4) {
            if (tid < 16u) {
                s.u.lds.s_hist_lds[0][tid] = 0u;
                s.u.lds.s_hist_lds[1][tid] = 0u;
            }
            kir_qsa_topk_lds_barrier();
            #pragma nounroll
            for (uint32_t j = tid; j < cand0_tot; j += 256u) {
                const uint32_t ck = s.u.lds.s_cand_key[j];
                if (shift == kTopLowShift || (ck >> (shift + 4)) == prefix) {
                    atomicAdd(&s.u.lds.s_hist_lds[w_half][(ck >> shift) & 15u], 1u);
                }
            }
            kir_qsa_topk_lds_barrier();
            if (tid == 0u) {
                uint32_t cur = 0u, pick = 0u, pick_cnt = 0u;
                #pragma nounroll
                for (int b = 15; b >= 0; --b) {
                    const uint32_t c = s.u.lds.s_hist_lds[0][b] + s.u.lds.s_hist_lds[1][b];
                    if (cur + c >= rem) {
                        pick = static_cast<uint32_t>(b);
                        pick_cnt = c;
                        rem -= cur;
                        break;
                    }
                    cur += c;
                }
                s.s_thresh = pick;
                s.s_prefix_ok = rem;
                s.s_gt0_tot = pick_cnt;
            }
            kir_qsa_topk_lds_barrier();
            prefix = (prefix << 4) | s.s_thresh;
            rem = s.s_prefix_ok;
            eq_tot = s.s_gt0_tot;
        }
        const uint32_t low_thresh = prefix;
        const uint32_t need_eq = rem;
        const uint32_t eq_base = max_sel - need_eq;
        if (eq_tot == need_eq) {
            for (uint32_t j = tid; j < cand0_tot; j += 256u) {
                const uint32_t ck = s.u.lds.s_cand_key[j];
                const uint32_t my_idx = s.u.lds.s_cand_idx[j];
                if (ck > low_thresh) {
                    sel_blocks[gt0_tot + atomicAdd(&s.s_gt_c_cnt, 1u)] = my_idx;
                } else if (ck == low_thresh) {
                    sel_blocks[eq_base + atomicAdd(&s.s_eq_c_cnt, 1u)] = my_idx;
                }
            }
        } else {
            for (uint32_t j = tid; j < cand0_tot; j += 256u) {
                if (s.u.lds.s_cand_key[j] > low_thresh) {
                    sel_blocks[gt0_tot + atomicAdd(&s.s_gt_c_cnt, 1u)] = s.u.lds.s_cand_idx[j];
                }
            }
            kir_qsa_topk_lds_barrier();
            uint32_t idx_prefix = 0u;
            uint32_t idx_rem = need_eq;
            #pragma nounroll
            for (int shift = 28; shift >= 0; shift -= 4) {
                if (tid < 16u) {
                    s.u.lds.s_hist_lds[0][tid] = 0u;
                    s.u.lds.s_hist_lds[1][tid] = 0u;
                }
                kir_qsa_topk_lds_barrier();
                #pragma nounroll
                for (uint32_t j = tid; j < cand0_tot; j += 256u) {
                    if (s.u.lds.s_cand_key[j] == low_thresh) {
                        const uint32_t idx = s.u.lds.s_cand_idx[j];
                        if (shift == 28 || (idx >> (shift + 4)) == idx_prefix) {
                            atomicAdd(&s.u.lds.s_hist_lds[w_half][(idx >> shift) & 15u], 1u);
                        }
                    }
                }
                kir_qsa_topk_lds_barrier();
                if (tid == 0u) {
                    uint32_t cur = 0u, pick = 0u;
                    #pragma nounroll
                    for (uint32_t b = 0u; b < 16u; ++b) {
                        const uint32_t c = s.u.lds.s_hist_lds[0][b] + s.u.lds.s_hist_lds[1][b];
                        if (cur + c >= idx_rem) {
                            pick = b;
                            idx_rem -= cur;
                            break;
                        }
                        cur += c;
                    }
                    s.s_thresh = pick;
                    s.s_prefix_ok = idx_rem;
                }
                kir_qsa_topk_lds_barrier();
                idx_prefix = (idx_prefix << 4) | s.s_thresh;
                idx_rem = s.s_prefix_ok;
            }
            const uint32_t idx_thresh = idx_prefix;
            for (uint32_t j = tid; j < cand0_tot; j += 256u) {
                if (s.u.lds.s_cand_key[j] == low_thresh) {
                    const uint32_t my_idx = s.u.lds.s_cand_idx[j];
                    if (my_idx <= idx_thresh) {
                        sel_blocks[eq_base + atomicAdd(&s.s_eq_c_cnt, 1u)] = my_idx;
                    }
                }
            }
        }
        kir_qsa_topk_sort_u32_asc_256(sel_blocks, max_sel, tid, s.u.lds.s_cand_idx, CandCap);
        if (tid == 0u) sel_counts[0] = max_sel;
        return;
    }

    // Exact FP32 fallback (> CandCap candidates in bkt0 or max_sel > CandCap).
    hix2_radix_topk_compact_u32_256(
        scores_u32, n_vis, max_sel, tid, sel_blocks, sel_counts,
        s.u.s_hist_p1[0], &s.s_prefix_ok, &s.s_thresh, &s.s_gt_cnt);
}

// Non-inlined wrapper for large multi-token verify kernels to isolate peak
// VGPR live ranges from the caller's matmul loops (e.g. RDNA3 144v limit).
template <uint32_t MsbBits = 11u, uint32_t CandCap = 2048u>
__device__ __noinline__ void kir_qsa_radix_topk_compact_u32_256_noinline(
    G_CPTR(uint32_t) scores_u32,
    uint32_t n_vis,
    uint32_t max_sel,
    uint32_t tid,
    G_PTR(uint32_t) sel_blocks,
    G_PTR(uint32_t) sel_counts,
    KirQsaTopkU32LdsT<MsbBits, CandCap>& s) {
    kir_qsa_radix_topk_compact_u32_256<MsbBits, CandCap>(
        scores_u32, n_vis, max_sel, tid, sel_blocks, sel_counts, s);
}

} // namespace hix2_kir
