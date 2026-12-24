#pragma once
// HIX2-KIR Wave32 Single-Launch Stream-K LeanAttention Decode Header (RDNA1/2/3).
//
// Design properties:
//   - Single persistent launch (zero separate merge kernel launch) compatible with
//     zero-eager AQL graph capture/replay via patched OutDesc/CtaDesc buffers.
//   - Wait-free, deadlock-free partial-tile handoff: each split fragment writes to
//     its unique 16B-aligned FP32 scratch slot (CACHE_GLOBAL / glc), drains all
//     waves via s_waitcnt_vscnt null, 0, then increments a self-resetting
//     device-scope ACQ_REL arrival counter. Zero spin-waits, so any partial wave
//     occupancy or CTA scheduling order completes cleanly.
//   - Strictly address_space(1) global pointers & typed hix2_kir tiles (zero flat_*).
//   - Reuses hix2_arch_spec.h, hix2_kir_tiles.h, hix2_kir_reduce.h, hix2_kir_math.h.
//   - Dynamic Wave32 lane mapping: 4 contiguous elements/lane => coalesced 128B
//     (int8_per32) / 256B (FP16) transactions and exact per-32 group alignment.

#include "hix2_arch_spec.h"
#include "hix2_common.h"
#include "hix2_kir_math.h"
#include "hix2_kir_reduce.h"
#include "hix2_kir_tiles.h"

#include <math.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

// Must match src/gpu/lean_attn_sched.zig and kernels/metal/common/lean_attn_metal.metal.
struct Hix2LeanAttnOutDesc {
    uint32_t batch_idx;
    uint32_t q_head_idx;
    uint32_t kv_head_idx;
    uint32_t seq_len;
    uint32_t tile_base;
    uint32_t tile_end;
    uint32_t partial_slot_base;
    uint32_t split_count;
}; // 32 bytes

struct Hix2LeanAttnCtaDesc {
    uint32_t out_begin;
    uint32_t out_count;
    uint32_t first_kv_start;
    uint32_t last_kv_end;
    uint32_t first_split_idx;
    uint32_t pad0;
    uint32_t pad1;
    uint32_t pad2;
}; // 32 bytes

struct Hix2LeanAttnArgs {
    uint64_t q_va;
    uint64_t k_va;
    uint64_t k_scale_va;
    uint64_t v_va;
    uint64_t v_scale_va;
    uint64_t out_va;
    uint64_t out_desc_va;
    uint64_t cta_desc_va;
    uint64_t partial_va;
    uint64_t arrive_va;
    uint64_t kv_seq_stride;
    uint64_t kv_head_stride;
    uint64_t kv_tok_stride;
    uint64_t sc_seq_stride;
    uint64_t sc_head_stride;
    uint64_t sc_tok_stride;
    uint32_t q_stride_elems;
    uint32_t out_stride_elems;
    uint32_t active_ctas;
    uint32_t num_outputs;
    uint32_t tile_k;
    uint32_t n_q_heads;
    float    attn_scale;
    uint32_t out_is_f32;
}; // 160 bytes

#ifdef __cplusplus
}

static_assert(sizeof(Hix2LeanAttnOutDesc) == 32, "Hix2LeanAttnOutDesc size mismatch");
static_assert(sizeof(Hix2LeanAttnCtaDesc) == 32, "Hix2LeanAttnCtaDesc size mismatch");
static_assert(sizeof(Hix2LeanAttnArgs) == 160, "Hix2LeanAttnArgs size mismatch");
#endif

namespace hix2_kir {

static_assert(kTargetArch.wave_size == 32, "LeanAttention requires Wave32 target");

inline constexpr int kLeanAttnBlockThreads = 128;
inline constexpr int kLeanAttnNumWaves = kLeanAttnBlockThreads / kTargetArch.wave_size;
inline constexpr int kLeanAttnGroupSize = 32;

__device__ __forceinline__ void lean_attn_wait_stores_all_waves() {
#if defined(__gfx1200__) || defined(__gfx1201__)
    asm volatile("s_wait_storecnt 0x0" ::: "memory");
#elif defined(HIX2_RDNA)
    asm volatile("s_waitcnt_vscnt null, 0" ::: "memory");
#endif
}

__device__ __forceinline__ void lean_attn_inv_l1_leader() {
#if defined(__gfx1200__) || defined(__gfx1201__)
    asm volatile("s_wait_loadcnt 0x0" ::: "memory");
#elif defined(HIX2_RDNA)
    asm volatile("buffer_gl1_inv\n\ts_waitcnt vmcnt(0)" ::: "memory");
#endif
}

__device__ __forceinline__ void lean_attn_inv_l0_all() {
#if defined(__gfx1200__) || defined(__gfx1201__)
    asm volatile("s_wait_loadcnt 0x0" ::: "memory");
#elif defined(HIX2_RDNA)
    asm volatile("buffer_gl0_inv\n\ts_waitcnt vmcnt(0)" ::: "memory");
#endif
}

__device__ __forceinline__ kir_u32x2 lean_attn_load_nt_u32x2(G_CPTR(kir_u32x2) p) {
#if defined(HIX2_RDNA)
    return __builtin_nontemporal_load(p);
#else
    return *p;
#endif
}

__device__ __forceinline__ uint32_t lean_attn_load_nt_u32(G_CPTR(uint32_t) p) {
#if defined(HIX2_RDNA)
    return __builtin_nontemporal_load(p);
#else
    return *p;
#endif
}

__device__ __forceinline__ void lean_attn_store_out4(
    uint64_t out_row_va,
    uint32_t d,
    uint32_t out_is_f32,
    float v0,
    float v1,
    float v2,
    float v3) {
    if (out_is_f32 != 0u) {
        G_PTR(float) o32 = reinterpret_cast<G_PTR(float)>(out_row_va);
        o32[d + 0u] = v0;
        o32[d + 1u] = v1;
        o32[d + 2u] = v2;
        o32[d + 3u] = v3;
    } else {
        G_PTR(uint16_t) o16 = reinterpret_cast<G_PTR(uint16_t)>(out_row_va);
        o16[d + 0u] = f32_to_f16_bits_rn(v0);
        o16[d + 1u] = f32_to_f16_bits_rn(v1);
        o16[d + 2u] = f32_to_f16_bits_rn(v2);
        o16[d + 3u] = f32_to_f16_bits_rn(v3);
    }
}

__device__ __forceinline__ float lean_attn_dot_q_i8x4(kir_u32x2 q_h2, uint32_t k_i8x4, float sc) {
    float q0, q1, q2, q3;
    unpack_h2_word(q_h2[0], q0, q1);
    unpack_h2_word(q_h2[1], q2, q3);
    const float k0 = static_cast<float>(static_cast<int8_t>(k_i8x4 & 0xFFu));
    const float k1 = static_cast<float>(static_cast<int8_t>((k_i8x4 >> 8) & 0xFFu));
    const float k2 = static_cast<float>(static_cast<int8_t>((k_i8x4 >> 16) & 0xFFu));
    const float k3 = static_cast<float>(static_cast<int8_t>((k_i8x4 >> 24) & 0xFFu));
    float d = q0 * k0;
    d = fmaf(q1, k1, d);
    d = fmaf(q2, k2, d);
    d = fmaf(q3, k3, d);
    return d * sc;
}

__device__ __forceinline__ void lean_attn_acc_v_fp16x4(
    float (&o_acc)[4],
    float p,
    kir_u32x2 v_h2) {
    float v0, v1, v2, v3;
    unpack_h2_word(v_h2[0], v0, v1);
    unpack_h2_word(v_h2[1], v2, v3);
    o_acc[0] = fmaf(p, v0, o_acc[0]);
    o_acc[1] = fmaf(p, v1, o_acc[1]);
    o_acc[2] = fmaf(p, v2, o_acc[2]);
    o_acc[3] = fmaf(p, v3, o_acc[3]);
}

__device__ __forceinline__ void lean_attn_acc_v_i8x4(
    float (&o_acc)[4],
    float p_scaled,
    uint32_t v_i8x4) {
    const float v0 = static_cast<float>(static_cast<int8_t>(v_i8x4 & 0xFFu));
    const float v1 = static_cast<float>(static_cast<int8_t>((v_i8x4 >> 8) & 0xFFu));
    const float v2 = static_cast<float>(static_cast<int8_t>((v_i8x4 >> 16) & 0xFFu));
    const float v3 = static_cast<float>(static_cast<int8_t>((v_i8x4 >> 24) & 0xFFu));
    o_acc[0] = fmaf(p_scaled, v0, o_acc[0]);
    o_acc[1] = fmaf(p_scaled, v1, o_acc[1]);
    o_acc[2] = fmaf(p_scaled, v2, o_acc[2]);
    o_acc[3] = fmaf(p_scaled, v3, o_acc[3]);
}

template <int Dk, int Dv, bool IsInt8, bool IsMla>
__device__ __forceinline__ void lean_attn_streamk_body(const Hix2LeanAttnArgs& args) {
    static_assert(Dv == 128 || Dv == 256 || Dv == 512, "Supported Dv: 128, 256, 512");
    static_assert(Dk == Dv || (IsMla && Dk == 576 && Dv == 512), "Supported Dk/Dv pair");
    static_assert(!IsMla || (Dk == 576 && Dv == 512), "MLA requires Dk=576, Dv=512");

    constexpr int kChunksV = Dv / 128;
    constexpr bool kHasTail64 = (Dk == Dv + 64);
    constexpr uint32_t kSlotStrideF32 = static_cast<uint32_t>(Dv + 4);
    constexpr uint32_t kSlotStrideBytes = kSlotStrideF32 * 4u;
    constexpr uint32_t kMetaByteOff = static_cast<uint32_t>(Dv) * 4u;
    constexpr uint32_t kDvVec4 = static_cast<uint32_t>(Dv / 4);

    // Typed LDS tile via hix2_kir_tiles.h (4 waves x Dv FP32 <= 8 KiB).
    using OutMergeShape = kir_st_shape<float, kLeanAttnNumWaves, Dv, 4, 0, false>;
    static_assert(OutMergeShape::kTotalBytes <= kTargetArch.lds_per_cu_bytes, "LDS budget exceeded");

    __shared__ kir_st<float, kLeanAttnNumWaves, Dv, OutMergeShape> s_o;
    __shared__ float s_m[kLeanAttnNumWaves];
    __shared__ float s_l[kLeanAttnNumWaves];
    __shared__ float s_red[kLeanAttnNumWaves];
    __shared__ uint32_t s_is_last;
    __shared__ float s_m_all;
    __shared__ float s_inv_l;

    const uint32_t cta_id = hix2_readfirst_u32(static_cast<uint32_t>(blockIdx.x));
    if (cta_id >= args.active_ctas) return;

    G_CPTR(Hix2LeanAttnCtaDesc) cta_descs = reinterpret_cast<G_CPTR(Hix2LeanAttnCtaDesc)>(args.cta_desc_va);
    const Hix2LeanAttnCtaDesc cta = cta_descs[cta_id];
    const uint32_t out_count = hix2_readfirst_u32(cta.out_count);
    if (out_count == 0u) return;

    const uint32_t tid = static_cast<uint32_t>(threadIdx.x);
    const uint32_t wave = hix2_readfirst_u32(tid >> 5);
    const uint32_t lane = tid & 31u;
    const uint32_t lane_d4 = lane << 2;
    const uint32_t lane_g = lane >> 3;
    const float scale_log2 = args.attn_scale * kLog2e;

    G_CPTR(Hix2LeanAttnOutDesc) out_descs = reinterpret_cast<G_CPTR(Hix2LeanAttnOutDesc)>(args.out_desc_va);
    G_PTR(uint32_t) arrive_ptr = reinterpret_cast<G_PTR(uint32_t)>(args.arrive_va);

    // Typed global layout for Q (strictly address_space(1), zero flat_*).
    const kir_gl<uint16_t, 1, 1, -1, Dk, false> q_gl(
        reinterpret_cast<G_CPTR(uint16_t)>(args.q_va),
        1u,
        1u,
        args.num_outputs,
        static_cast<uint32_t>(Dk),
        static_cast<uint64_t>(args.q_stride_elems));

    // Bounded partial scratch descriptor (strictly < 4 GiB, safe raw_buffer access).
    const uint32_t max_partial_slots = (args.active_ctas > 1u && args.num_outputs > 0u)
        ? (((2u * (args.active_ctas - 1u)) < (args.num_outputs + args.active_ctas - 1u))
            ? (2u * (args.active_ctas - 1u))
            : (args.num_outputs + args.active_ctas - 1u))
        : 0u;
    const auto partial_srsrc = kir_uniform_srsrc(
        args.partial_va,
        max_partial_slots * kSlotStrideBytes);

    for (uint32_t oi = 0u; oi < out_count; ++oi) {
        const uint32_t out_idx = hix2_readfirst_u32(cta.out_begin + oi);
        const Hix2LeanAttnOutDesc od = out_descs[out_idx];
        const uint32_t row_idx = od.batch_idx * args.n_q_heads + od.q_head_idx;
        const uint32_t out_elem_bytes = (args.out_is_f32 != 0u) ? 4u : 2u;
        const uint64_t out_row_va = args.out_va +
            static_cast<uint64_t>(row_idx) * static_cast<uint64_t>(args.out_stride_elems) * out_elem_bytes;

        // Deterministic zero output for ragged seq_len == 0 (scheduler guarantees split_count == 1).
        if (od.seq_len == 0u) {
            for (uint32_t d4 = tid; d4 < kDvVec4; d4 += static_cast<uint32_t>(kLeanAttnBlockThreads)) {
                lean_attn_store_out4(out_row_va, d4 << 2, args.out_is_f32, 0.0f, 0.0f, 0.0f, 0.0f);
            }
            continue;
        }

        const uint32_t local_t0 = (oi == 0u) ? cta.first_kv_start : 0u;
        const uint32_t local_t1 = (oi + 1u == out_count) ? cta.last_kv_end : (od.tile_end - od.tile_base);
        const uint32_t p_begin = hix2_readfirst_u32(local_t0 * args.tile_k);
        const uint32_t p_end_raw = local_t1 * args.tile_k;
        const uint32_t p_end = hix2_readfirst_u32((p_end_raw < od.seq_len) ? p_end_raw : od.seq_len);
        const uint32_t split_idx = hix2_readfirst_u32((oi == 0u) ? cta.first_split_idx : 0u);
        const uint32_t split_count = hix2_readfirst_u32(od.split_count);

        // Load Q slice for this lane (packed FP16x2 => minimal VGPR pressure).
        kir_u32x2 q_reg[kChunksV];
        #pragma unroll
        for (int c = 0; c < kChunksV; ++c) {
            G_CPTR(kir_u32x2) qp = reinterpret_cast<G_CPTR(kir_u32x2)>(
                q_gl.at(0u, 0u, row_idx, static_cast<uint32_t>(c * 128) + lane_d4));
            q_reg[c] = *qp;
        }
        kir_u32x2 q_tail = kir_u32x2{0u, 0u};
        if constexpr (kHasTail64) {
            if (lane < 16u) {
                G_CPTR(kir_u32x2) qtp = reinterpret_cast<G_CPTR(kir_u32x2)>(
                    q_gl.at(0u, 0u, row_idx, static_cast<uint32_t>(Dv) + lane_d4));
                q_tail = *qtp;
            }
        }

        const uint64_t kv_base_off =
            static_cast<uint64_t>(od.batch_idx) * args.kv_seq_stride +
            static_cast<uint64_t>(od.kv_head_idx) * args.kv_head_stride;
        const uint64_t sc_base_off =
            static_cast<uint64_t>(od.batch_idx) * args.sc_seq_stride +
            static_cast<uint64_t>(od.kv_head_idx) * args.sc_head_stride;

        float o_acc[kChunksV][4];
        #pragma unroll
        for (int c = 0; c < kChunksV; ++c) {
            o_acc[c][0] = 0.0f;
            o_acc[c][1] = 0.0f;
            o_acc[c][2] = 0.0f;
            o_acc[c][3] = 0.0f;
        }
        float m_cur = -INFINITY;
        float l_cur = 0.0f;

        // Wave-strided KV loop: uniform pos across all 32 lanes => full-EXEC DPP wave_sum_f32.
        for (uint32_t pos = p_begin + wave; pos < p_end; pos += static_cast<uint32_t>(kLeanAttnNumWaves)) {
            const uint64_t tok_off = kv_base_off + static_cast<uint64_t>(pos) * args.kv_tok_stride;
            const uint64_t sc_tok_off = sc_base_off + static_cast<uint64_t>(pos) * args.sc_tok_stride;

            float score_part = 0.0f;
            if constexpr (!IsInt8) {
                G_CPTR(uint16_t) k_row = reinterpret_cast<G_CPTR(uint16_t)>(args.k_va) + tok_off;
                if constexpr (IsMla) {
                    kir_u32x2 kv_reg[kChunksV];
                    #pragma unroll
                    for (int c = 0; c < kChunksV; ++c) {
                        kv_reg[c] = lean_attn_load_nt_u32x2(
                            reinterpret_cast<G_CPTR(kir_u32x2)>(k_row + c * 128 + lane_d4));
                        score_part = hix2_dot2_u32(q_reg[c][0], kv_reg[c][0], score_part);
                        score_part = hix2_dot2_u32(q_reg[c][1], kv_reg[c][1], score_part);
                    }
                    if constexpr (kHasTail64) {
                        if (lane < 16u) {
                            const kir_u32x2 kt = lean_attn_load_nt_u32x2(
                                reinterpret_cast<G_CPTR(kir_u32x2)>(k_row + Dv + lane_d4));
                            score_part = hix2_dot2_u32(q_tail[0], kt[0], score_part);
                            score_part = hix2_dot2_u32(q_tail[1], kt[1], score_part);
                        }
                    }
                    const float score = wave_sum_f32<true>(score_part) * scale_log2;
                    if (score > -INFINITY) {
                        float p = 0.0f;
                        if (score > m_cur) {
                            const float alpha = (m_cur > -INFINITY) ? hw_exp2_f32(m_cur - score) : 0.0f;
                            m_cur = score;
                            l_cur = l_cur * alpha + 1.0f;
                            #pragma unroll
                            for (int c = 0; c < kChunksV; ++c) {
                                o_acc[c][0] *= alpha;
                                o_acc[c][1] *= alpha;
                                o_acc[c][2] *= alpha;
                                o_acc[c][3] *= alpha;
                            }
                            p = 1.0f;
                        } else {
                            p = hw_exp2_f32(score - m_cur);
                            l_cur += p;
                        }
                        #pragma unroll
                        for (int c = 0; c < kChunksV; ++c) {
                            lean_attn_acc_v_fp16x4(o_acc[c], p, kv_reg[c]);
                        }
                    }
                } else {
                    #pragma unroll
                    for (int c = 0; c < kChunksV; ++c) {
                        const kir_u32x2 kv = lean_attn_load_nt_u32x2(
                            reinterpret_cast<G_CPTR(kir_u32x2)>(k_row + c * 128 + lane_d4));
                        score_part = hix2_dot2_u32(q_reg[c][0], kv[0], score_part);
                        score_part = hix2_dot2_u32(q_reg[c][1], kv[1], score_part);
                    }
                    const float score = wave_sum_f32<true>(score_part) * scale_log2;
                    if (score > -INFINITY) {
                        float p = 0.0f;
                        if (score > m_cur) {
                            const float alpha = (m_cur > -INFINITY) ? hw_exp2_f32(m_cur - score) : 0.0f;
                            m_cur = score;
                            l_cur = l_cur * alpha + 1.0f;
                            #pragma unroll
                            for (int c = 0; c < kChunksV; ++c) {
                                o_acc[c][0] *= alpha;
                                o_acc[c][1] *= alpha;
                                o_acc[c][2] *= alpha;
                                o_acc[c][3] *= alpha;
                            }
                            p = 1.0f;
                        } else {
                            p = hw_exp2_f32(score - m_cur);
                            l_cur += p;
                        }
                        G_CPTR(uint16_t) v_row = reinterpret_cast<G_CPTR(uint16_t)>(args.v_va) + tok_off;
                        #pragma unroll
                        for (int c = 0; c < kChunksV; ++c) {
                            const kir_u32x2 vv = lean_attn_load_nt_u32x2(
                                reinterpret_cast<G_CPTR(kir_u32x2)>(v_row + c * 128 + lane_d4));
                            lean_attn_acc_v_fp16x4(o_acc[c], p, vv);
                        }
                    }
                }
            } else {
                G_CPTR(int8_t) k_row = reinterpret_cast<G_CPTR(int8_t)>(args.k_va) + tok_off;
                G_CPTR(uint16_t) k_sc_row = reinterpret_cast<G_CPTR(uint16_t)>(args.k_scale_va) + sc_tok_off;
                if constexpr (IsMla) {
                    uint32_t kv_i8[kChunksV];
                    float kv_sc[kChunksV];
                    #pragma unroll
                    for (int c = 0; c < kChunksV; ++c) {
                        kv_i8[c] = lean_attn_load_nt_u32(
                            reinterpret_cast<G_CPTR(uint32_t)>(k_row + c * 128 + lane_d4));
                        kv_sc[c] = f16_bits_to_f32(k_sc_row[c * 4 + lane_g]);
                        score_part += lean_attn_dot_q_i8x4(q_reg[c], kv_i8[c], kv_sc[c]);
                    }
                    if constexpr (kHasTail64) {
                        if (lane < 16u) {
                            const uint32_t kt = lean_attn_load_nt_u32(
                                reinterpret_cast<G_CPTR(uint32_t)>(k_row + Dv + lane_d4));
                            const float kt_sc = f16_bits_to_f32(k_sc_row[kChunksV * 4 + lane_g]);
                            score_part += lean_attn_dot_q_i8x4(q_tail, kt, kt_sc);
                        }
                    }
                    const float score = wave_sum_f32<true>(score_part) * scale_log2;
                    if (score > -INFINITY) {
                        float p = 0.0f;
                        if (score > m_cur) {
                            const float alpha = (m_cur > -INFINITY) ? hw_exp2_f32(m_cur - score) : 0.0f;
                            m_cur = score;
                            l_cur = l_cur * alpha + 1.0f;
                            #pragma unroll
                            for (int c = 0; c < kChunksV; ++c) {
                                o_acc[c][0] *= alpha;
                                o_acc[c][1] *= alpha;
                                o_acc[c][2] *= alpha;
                                o_acc[c][3] *= alpha;
                            }
                            p = 1.0f;
                        } else {
                            p = hw_exp2_f32(score - m_cur);
                            l_cur += p;
                        }
                        #pragma unroll
                        for (int c = 0; c < kChunksV; ++c) {
                            lean_attn_acc_v_i8x4(o_acc[c], p * kv_sc[c], kv_i8[c]);
                        }
                    }
                } else {
                    #pragma unroll
                    for (int c = 0; c < kChunksV; ++c) {
                        const uint32_t kv = lean_attn_load_nt_u32(
                            reinterpret_cast<G_CPTR(uint32_t)>(k_row + c * 128 + lane_d4));
                        const float ksc = f16_bits_to_f32(k_sc_row[c * 4 + lane_g]);
                        score_part += lean_attn_dot_q_i8x4(q_reg[c], kv, ksc);
                    }
                    const float score = wave_sum_f32<true>(score_part) * scale_log2;
                    if (score > -INFINITY) {
                        float p = 0.0f;
                        if (score > m_cur) {
                            const float alpha = (m_cur > -INFINITY) ? hw_exp2_f32(m_cur - score) : 0.0f;
                            m_cur = score;
                            l_cur = l_cur * alpha + 1.0f;
                            #pragma unroll
                            for (int c = 0; c < kChunksV; ++c) {
                                o_acc[c][0] *= alpha;
                                o_acc[c][1] *= alpha;
                                o_acc[c][2] *= alpha;
                                o_acc[c][3] *= alpha;
                            }
                            p = 1.0f;
                        } else {
                            p = hw_exp2_f32(score - m_cur);
                            l_cur += p;
                        }
                        G_CPTR(int8_t) v_row = reinterpret_cast<G_CPTR(int8_t)>(args.v_va) + tok_off;
                        G_CPTR(uint16_t) v_sc_row = reinterpret_cast<G_CPTR(uint16_t)>(args.v_scale_va) + sc_tok_off;
                        #pragma unroll
                        for (int c = 0; c < kChunksV; ++c) {
                            const uint32_t vv = lean_attn_load_nt_u32(
                                reinterpret_cast<G_CPTR(uint32_t)>(v_row + c * 128 + lane_d4));
                            const float vsc = f16_bits_to_f32(v_sc_row[c * 4 + lane_g]);
                            lean_attn_acc_v_i8x4(o_acc[c], p * vsc, vv);
                        }
                    }
                }
            }
        }

        // Intra-CTA associative online-softmax merge across the 4 waves (uniform barrier).
        #pragma unroll
        for (int c = 0; c < kChunksV; ++c) {
            const uint32_t col = static_cast<uint32_t>(c * 128) + lane_d4;
            float* dst = s_o.ptr_at(static_cast<int>(wave), static_cast<int>(col));
            dst[0] = o_acc[c][0];
            dst[1] = o_acc[c][1];
            dst[2] = o_acc[c][2];
            dst[3] = o_acc[c][3];
        }
        if (lane == 0u) {
            s_m[wave] = m_cur;
            s_l[wave] = l_cur;
        }
        __syncthreads();

        float m_cta = s_m[0];
        #pragma unroll
        for (int w = 1; w < kLeanAttnNumWaves; ++w) {
            m_cta = fmaxf(m_cta, s_m[w]);
        }
        float w_wave[kLeanAttnNumWaves];
        float l_cta = 0.0f;
        if (m_cta > -INFINITY) {
            #pragma unroll
            for (int w = 0; w < kLeanAttnNumWaves; ++w) {
                const float ww = (s_m[w] > -INFINITY) ? hw_exp2_f32(s_m[w] - m_cta) : 0.0f;
                w_wave[w] = ww;
                l_cta = fmaf(ww, s_l[w], l_cta);
            }
        } else {
            #pragma unroll
            for (int w = 0; w < kLeanAttnNumWaves; ++w) w_wave[w] = 0.0f;
        }

        if (split_count <= 1u) {
            const float inv_l = (m_cta > -INFINITY && l_cta > 0.0f) ? (1.0f / l_cta) : 0.0f;
            for (uint32_t d4 = tid; d4 < kDvVec4; d4 += static_cast<uint32_t>(kLeanAttnBlockThreads)) {
                const uint32_t d = d4 << 2;
                float r0 = 0.0f, r1 = 0.0f, r2 = 0.0f, r3 = 0.0f;
                #pragma unroll
                for (int w = 0; w < kLeanAttnNumWaves; ++w) {
                    const float ww = w_wave[w];
                    if (ww != 0.0f) {
                        const float* src = s_o.ptr_at(w, static_cast<int>(d));
                        r0 = fmaf(ww, src[0], r0);
                        r1 = fmaf(ww, src[1], r1);
                        r2 = fmaf(ww, src[2], r2);
                        r3 = fmaf(ww, src[3], r3);
                    }
                }
                lean_attn_store_out4(out_row_va, d, args.out_is_f32, r0 * inv_l, r1 * inv_l, r2 * inv_l, r3 * inv_l);
            }
            __syncthreads();
            continue;
        }

        // Wait-free Stream-K partial write + self-resetting last-writer-finishes combine.
        const uint32_t my_slot_base = (od.partial_slot_base + split_idx) * kSlotStrideBytes;
        for (uint32_t d4 = tid; d4 < kDvVec4; d4 += static_cast<uint32_t>(kLeanAttnBlockThreads)) {
            const uint32_t d = d4 << 2;
            float r0 = 0.0f, r1 = 0.0f, r2 = 0.0f, r3 = 0.0f;
            #pragma unroll
            for (int w = 0; w < kLeanAttnNumWaves; ++w) {
                const float ww = w_wave[w];
                if (ww != 0.0f) {
                    const float* src = s_o.ptr_at(w, static_cast<int>(d));
                    r0 = fmaf(ww, src[0], r0);
                    r1 = fmaf(ww, src[1], r1);
                    r2 = fmaf(ww, src[2], r2);
                    r3 = fmaf(ww, src[3], r3);
                }
            }
            const kir_u32x4 packed = kir_u32x4{
                f32_to_bits(r0), f32_to_bits(r1), f32_to_bits(r2), f32_to_bits(r3)};
            kir_raw_buffer_store_b128<KirCoherency::CACHE_GLOBAL>(
                packed, partial_srsrc, d * 4u, my_slot_base);
        }
        if (tid == 0u) {
            const kir_u32x4 meta = kir_u32x4{f32_to_bits(m_cta), f32_to_bits(l_cta), 0u, 0u};
            kir_raw_buffer_store_b128<KirCoherency::CACHE_GLOBAL>(
                meta, partial_srsrc, kMetaByteOff, my_slot_base);
        }

        // Every wave must drain its global stores to GL2 before leader signals arrival.
        lean_attn_wait_stores_all_waves();
        __syncthreads();

        if (tid == 0u) {
            const uint32_t prev = __hip_atomic_fetch_add(
                arrive_ptr + out_idx, 1u, __ATOMIC_ACQ_REL, __HIP_MEMORY_SCOPE_AGENT);
            const uint32_t is_last = (prev + 1u == split_count) ? 1u : 0u;
            s_is_last = is_last;
            if (is_last != 0u) {
                lean_attn_inv_l1_leader();
            }
        }
        __syncthreads();

        if (s_is_last != 0u) {
            lean_attn_inv_l0_all();
            const uint32_t base_slot = od.partial_slot_base;

            // Pass 1: associative global max across all split fragments.
            float local_m = -INFINITY;
            for (uint32_t s = tid; s < split_count; s += static_cast<uint32_t>(kLeanAttnBlockThreads)) {
                const uint32_t soff = (base_slot + s) * kSlotStrideBytes;
                const float ms = bits_to_f32(
                    kir_raw_buffer_load_b32<KirCoherency::CACHE_GLOBAL>(partial_srsrc, kMetaByteOff, soff));
                local_m = fmaxf(local_m, ms);
            }
            const float m_all = block_max_f32<kLeanAttnBlockThreads, true>(local_m, tid, s_red);
            if (tid == 0u) s_m_all = m_all;

            // Pass 2: associative global denominator l_all.
            float local_l = 0.0f;
            if (m_all > -INFINITY) {
                for (uint32_t s = tid; s < split_count; s += static_cast<uint32_t>(kLeanAttnBlockThreads)) {
                    const uint32_t soff = (base_slot + s) * kSlotStrideBytes;
                    const float ms = bits_to_f32(
                        kir_raw_buffer_load_b32<KirCoherency::CACHE_GLOBAL>(partial_srsrc, kMetaByteOff, soff));
                    const float ls = bits_to_f32(
                        kir_raw_buffer_load_b32<KirCoherency::CACHE_GLOBAL>(partial_srsrc, kMetaByteOff + 4u, soff));
                    if (ms > -INFINITY) {
                        local_l = fmaf(hw_exp2_f32(ms - m_all), ls, local_l);
                    }
                }
            }
            const float l_all = block_sum_f32<kLeanAttnBlockThreads, true>(local_l, tid, s_red);
            if (tid == 0u) {
                s_inv_l = (m_all > -INFINITY && l_all > 0.0f) ? (1.0f / l_all) : 0.0f;
            }
            __syncthreads();

            const float m_ref = s_m_all;
            const float inv_l = s_inv_l;

            // Pass 3: weighted sum of unnormalized O fragments -> final normalized output.
            for (uint32_t d4 = tid; d4 < kDvVec4; d4 += static_cast<uint32_t>(kLeanAttnBlockThreads)) {
                const uint32_t d = d4 << 2;
                float r0 = 0.0f, r1 = 0.0f, r2 = 0.0f, r3 = 0.0f;
                if (inv_l != 0.0f) {
                    for (uint32_t s = 0u; s < split_count; ++s) {
                        const uint32_t soff = (base_slot + s) * kSlotStrideBytes;
                        const float ms = bits_to_f32(
                            kir_raw_buffer_load_b32<KirCoherency::CACHE_GLOBAL>(partial_srsrc, kMetaByteOff, soff));
                        if (ms > -INFINITY) {
                            const float ws = hw_exp2_f32(ms - m_ref);
                            const kir_u32x4 ov = kir_raw_buffer_load_b128<KirCoherency::CACHE_GLOBAL>(
                                partial_srsrc, d * 4u, soff);
                            r0 = fmaf(ws, bits_to_f32(ov[0]), r0);
                            r1 = fmaf(ws, bits_to_f32(ov[1]), r1);
                            r2 = fmaf(ws, bits_to_f32(ov[2]), r2);
                            r3 = fmaf(ws, bits_to_f32(ov[3]), r3);
                        }
                    }
                }
                lean_attn_store_out4(out_row_va, d, args.out_is_f32, r0 * inv_l, r1 * inv_l, r2 * inv_l, r3 * inv_l);
            }

            // Self-reset arrival counter after all waves finished reading scratch.
            __syncthreads();
            if (tid == 0u) {
                __hip_atomic_store(arrive_ptr + out_idx, 0u, __ATOMIC_RELEASE, __HIP_MEMORY_SCOPE_AGENT);
            }
        }
        // Keep all waves synchronized before next loop iteration reuses shared memory.
        __syncthreads();
    }
}

} // namespace hix2_kir
