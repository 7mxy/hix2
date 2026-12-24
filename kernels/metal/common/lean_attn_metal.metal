// HIX2-KIR-METAL: SIMDgroup-32 Single-Launch Stream-K LeanAttention Twin.
// Matches kernels/hip/common/hix2_kir_lean_attn.h & src/gpu/lean_attn_sched.zig ABI byte-for-byte.
#include <metal_stdlib>
using namespace metal;

#include "hix2_metal_reduce.h"
#include "hix2_metal_tiles.h"

constant float HIX2_LA_LOG2E = 1.44269504088896340736f;
constant constexpr int kLaBlockThreads = 128;
constant constexpr int kLaNumWaves = kLaBlockThreads / hix2_metal::kReduceSimdWidth;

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

static_assert(sizeof(Hix2LeanAttnOutDesc) == 32, "Hix2LeanAttnOutDesc size mismatch");
static_assert(sizeof(Hix2LeanAttnCtaDesc) == 32, "Hix2LeanAttnCtaDesc size mismatch");
static_assert(sizeof(Hix2LeanAttnArgs) == 160, "Hix2LeanAttnArgs size mismatch");

static inline float la_f16_bits_to_f32(uint16_t b) {
    return float(as_type<half>(b));
}

static inline uint16_t la_f32_to_f16_bits(float v) {
    return as_type<uint16_t>(half(v));
}

static inline void la_unpack_h2(uint32_t word, thread float& lo, thread float& hi) {
    const half2 h = as_type<half2>(word);
    lo = float(h.x);
    hi = float(h.y);
}

static inline float la_dot2_h2(uint32_t a, uint32_t b, float acc) {
    const half2 ha = as_type<half2>(a);
    const half2 hb = as_type<half2>(b);
    return fma(float(ha.x), float(hb.x), fma(float(ha.y), float(hb.y), acc));
}

static inline float la_dot_q_i8x4(uint2 q_h2, uint32_t k_i8x4, float sc) {
    float q0, q1, q2, q3;
    la_unpack_h2(q_h2.x, q0, q1);
    la_unpack_h2(q_h2.y, q2, q3);
    const char4 kv = as_type<char4>(k_i8x4);
    float d = q0 * float(kv.x);
    d = fma(q1, float(kv.y), d);
    d = fma(q2, float(kv.z), d);
    d = fma(q3, float(kv.w), d);
    return d * sc;
}

static inline void la_acc_v_fp16x4(thread float4& o_acc, float p, uint2 v_h2) {
    float v0, v1, v2, v3;
    la_unpack_h2(v_h2.x, v0, v1);
    la_unpack_h2(v_h2.y, v2, v3);
    o_acc.x = fma(p, v0, o_acc.x);
    o_acc.y = fma(p, v1, o_acc.y);
    o_acc.z = fma(p, v2, o_acc.z);
    o_acc.w = fma(p, v3, o_acc.w);
}

static inline void la_acc_v_i8x4(thread float4& o_acc, float p_scaled, uint32_t v_i8x4) {
    const char4 vv = as_type<char4>(v_i8x4);
    o_acc.x = fma(p_scaled, float(vv.x), o_acc.x);
    o_acc.y = fma(p_scaled, float(vv.y), o_acc.y);
    o_acc.z = fma(p_scaled, float(vv.z), o_acc.z);
    o_acc.w = fma(p_scaled, float(vv.w), o_acc.w);
}

static inline void la_store_out4(uint64_t out_row_va, uint32_t d, uint32_t out_is_f32, float4 v) {
    if (out_is_f32 != 0u) {
        device float* o32 = reinterpret_cast<device float*>(out_row_va);
        o32[d + 0u] = v.x;
        o32[d + 1u] = v.y;
        o32[d + 2u] = v.z;
        o32[d + 3u] = v.w;
    } else {
        device uint16_t* o16 = reinterpret_cast<device uint16_t*>(out_row_va);
        o16[d + 0u] = la_f32_to_f16_bits(v.x);
        o16[d + 1u] = la_f32_to_f16_bits(v.y);
        o16[d + 2u] = la_f32_to_f16_bits(v.z);
        o16[d + 3u] = la_f32_to_f16_bits(v.w);
    }
}

template <int Dk, int Dv, bool IsInt8, bool IsMla>
static inline void lean_attn_metal_body(
    constant Hix2LeanAttnArgs& args,
    uint32_t cta_id,
    uint32_t tid,
    threadgroup float* s_o_buf,
    threadgroup float* s_m,
    threadgroup float* s_l,
    threadgroup float* s_red,
    threadgroup uint32_t* s_is_last,
    threadgroup float* s_m_all,
    threadgroup float* s_inv_l) {
    constexpr int kChunksV = Dv / 128;
    constexpr bool kHasTail64 = (Dk == Dv + 64);
    constexpr uint32_t kSlotStrideF32 = uint32_t(Dv + 4);
    constexpr uint32_t kDvVec4 = uint32_t(Dv / 4);

    if (cta_id >= args.active_ctas) return;

    device const Hix2LeanAttnCtaDesc* cta_descs =
        reinterpret_cast<device const Hix2LeanAttnCtaDesc*>(args.cta_desc_va);
    const Hix2LeanAttnCtaDesc cta = cta_descs[cta_id];
    const uint32_t out_count = cta.out_count;
    if (out_count == 0u) return;

    const uint32_t wave = tid >> 5;
    const uint32_t lane = tid & 31u;
    const uint32_t lane_d4 = lane << 2;
    const uint32_t lane_g = lane >> 3;
    const float scale_log2 = args.attn_scale * HIX2_LA_LOG2E;
    const float neg_inf = -INFINITY;

    device const Hix2LeanAttnOutDesc* out_descs =
        reinterpret_cast<device const Hix2LeanAttnOutDesc*>(args.out_desc_va);
    device float* partial_base = reinterpret_cast<device float*>(args.partial_va);
    device atomic_uint* arrive_ptr = reinterpret_cast<device atomic_uint*>(args.arrive_va);

    const hix2_metal::KirMetalGl<uint16_t, 1, 1, -1, Dk, false> q_gl(
        reinterpret_cast<device const uint16_t*>(args.q_va),
        1u, 1u, args.num_outputs, uint32_t(Dk), uint64_t(args.q_stride_elems));
    hix2_metal::KirMetalStView<float, kLaNumWaves, Dv, 0, false> s_o(s_o_buf);

    for (uint32_t oi = 0u; oi < out_count; ++oi) {
        const uint32_t out_idx = cta.out_begin + oi;
        const Hix2LeanAttnOutDesc od = out_descs[out_idx];
        const uint32_t row_idx = od.batch_idx * args.n_q_heads + od.q_head_idx;
        const uint64_t out_elem_bytes = (args.out_is_f32 != 0u) ? 4ull : 2ull;
        const uint64_t out_row_va = args.out_va +
            uint64_t(row_idx) * uint64_t(args.out_stride_elems) * out_elem_bytes;

        if (od.seq_len == 0u) {
            for (uint32_t d4 = tid; d4 < kDvVec4; d4 += uint32_t(kLaBlockThreads)) {
                la_store_out4(out_row_va, d4 << 2, args.out_is_f32, float4(0.0f));
            }
            continue;
        }

        const uint32_t local_t0 = (oi == 0u) ? cta.first_kv_start : 0u;
        const uint32_t local_t1 = (oi + 1u == out_count) ? cta.last_kv_end : (od.tile_end - od.tile_base);
        const uint32_t p_begin = local_t0 * args.tile_k;
        const uint32_t p_end_raw = local_t1 * args.tile_k;
        const uint32_t p_end = min(p_end_raw, od.seq_len);
        const uint32_t split_idx = (oi == 0u) ? cta.first_split_idx : 0u;
        const uint32_t split_count = od.split_count;

        uint2 q_reg[kChunksV];
        for (int c = 0; c < kChunksV; ++c) {
            q_reg[c] = *reinterpret_cast<device const uint2*>(
                q_gl.at(0u, 0u, row_idx, uint32_t(c * 128) + lane_d4));
        }
        uint2 q_tail = uint2(0u, 0u);
        if (kHasTail64 && lane < 16u) {
            q_tail = *reinterpret_cast<device const uint2*>(
                q_gl.at(0u, 0u, row_idx, uint32_t(Dv) + lane_d4));
        }

        const uint64_t kv_base_off =
            uint64_t(od.batch_idx) * args.kv_seq_stride +
            uint64_t(od.kv_head_idx) * args.kv_head_stride;
        const uint64_t sc_base_off =
            uint64_t(od.batch_idx) * args.sc_seq_stride +
            uint64_t(od.kv_head_idx) * args.sc_head_stride;

        float4 o_acc[kChunksV];
        for (int c = 0; c < kChunksV; ++c) o_acc[c] = float4(0.0f);
        float m_cur = neg_inf;
        float l_cur = 0.0f;

        for (uint32_t pos = p_begin + wave; pos < p_end; pos += uint32_t(kLaNumWaves)) {
            const uint64_t tok_off = kv_base_off + uint64_t(pos) * args.kv_tok_stride;
            const uint64_t sc_tok_off = sc_base_off + uint64_t(pos) * args.sc_tok_stride;

            float score_part = 0.0f;
            if (!IsInt8) {
                device const uint16_t* k_row = reinterpret_cast<device const uint16_t*>(args.k_va) + tok_off;
                if (IsMla) {
                    uint2 kv_reg[kChunksV];
                    for (int c = 0; c < kChunksV; ++c) {
                        kv_reg[c] = *reinterpret_cast<device const uint2*>(k_row + c * 128 + lane_d4);
                        score_part = la_dot2_h2(q_reg[c].x, kv_reg[c].x, score_part);
                        score_part = la_dot2_h2(q_reg[c].y, kv_reg[c].y, score_part);
                    }
                    if (kHasTail64 && lane < 16u) {
                        const uint2 kt = *reinterpret_cast<device const uint2*>(k_row + Dv + lane_d4);
                        score_part = la_dot2_h2(q_tail.x, kt.x, score_part);
                        score_part = la_dot2_h2(q_tail.y, kt.y, score_part);
                    }
                    const float score = hix2_metal::kir_metal_wave_sum_f32(score_part) * scale_log2;
                    if (score > neg_inf) {
                        float p = 0.0f;
                        if (score > m_cur) {
                            const float alpha = (m_cur > neg_inf) ? exp2(m_cur - score) : 0.0f;
                            m_cur = score;
                            l_cur = fma(l_cur, alpha, 1.0f);
                            for (int c = 0; c < kChunksV; ++c) o_acc[c] *= alpha;
                            p = 1.0f;
                        } else {
                            p = exp2(score - m_cur);
                            l_cur += p;
                        }
                        for (int c = 0; c < kChunksV; ++c) la_acc_v_fp16x4(o_acc[c], p, kv_reg[c]);
                    }
                } else {
                    for (int c = 0; c < kChunksV; ++c) {
                        const uint2 kv = *reinterpret_cast<device const uint2*>(k_row + c * 128 + lane_d4);
                        score_part = la_dot2_h2(q_reg[c].x, kv.x, score_part);
                        score_part = la_dot2_h2(q_reg[c].y, kv.y, score_part);
                    }
                    const float score = hix2_metal::kir_metal_wave_sum_f32(score_part) * scale_log2;
                    if (score > neg_inf) {
                        float p = 0.0f;
                        if (score > m_cur) {
                            const float alpha = (m_cur > neg_inf) ? exp2(m_cur - score) : 0.0f;
                            m_cur = score;
                            l_cur = fma(l_cur, alpha, 1.0f);
                            for (int c = 0; c < kChunksV; ++c) o_acc[c] *= alpha;
                            p = 1.0f;
                        } else {
                            p = exp2(score - m_cur);
                            l_cur += p;
                        }
                        device const uint16_t* v_row = reinterpret_cast<device const uint16_t*>(args.v_va) + tok_off;
                        for (int c = 0; c < kChunksV; ++c) {
                            const uint2 vv = *reinterpret_cast<device const uint2*>(v_row + c * 128 + lane_d4);
                            la_acc_v_fp16x4(o_acc[c], p, vv);
                        }
                    }
                }
            } else {
                device const int8_t* k_row = reinterpret_cast<device const int8_t*>(args.k_va) + tok_off;
                device const uint16_t* k_sc_row = reinterpret_cast<device const uint16_t*>(args.k_scale_va) + sc_tok_off;
                if (IsMla) {
                    uint32_t kv_i8[kChunksV];
                    float kv_sc[kChunksV];
                    for (int c = 0; c < kChunksV; ++c) {
                        kv_i8[c] = *reinterpret_cast<device const uint32_t*>(k_row + c * 128 + lane_d4);
                        kv_sc[c] = la_f16_bits_to_f32(k_sc_row[c * 4 + lane_g]);
                        score_part += la_dot_q_i8x4(q_reg[c], kv_i8[c], kv_sc[c]);
                    }
                    if (kHasTail64 && lane < 16u) {
                        const uint32_t kt = *reinterpret_cast<device const uint32_t*>(k_row + Dv + lane_d4);
                        const float kt_sc = la_f16_bits_to_f32(k_sc_row[kChunksV * 4 + lane_g]);
                        score_part += la_dot_q_i8x4(q_tail, kt, kt_sc);
                    }
                    const float score = hix2_metal::kir_metal_wave_sum_f32(score_part) * scale_log2;
                    if (score > neg_inf) {
                        float p = 0.0f;
                        if (score > m_cur) {
                            const float alpha = (m_cur > neg_inf) ? exp2(m_cur - score) : 0.0f;
                            m_cur = score;
                            l_cur = fma(l_cur, alpha, 1.0f);
                            for (int c = 0; c < kChunksV; ++c) o_acc[c] *= alpha;
                            p = 1.0f;
                        } else {
                            p = exp2(score - m_cur);
                            l_cur += p;
                        }
                        for (int c = 0; c < kChunksV; ++c) la_acc_v_i8x4(o_acc[c], p * kv_sc[c], kv_i8[c]);
                    }
                } else {
                    for (int c = 0; c < kChunksV; ++c) {
                        const uint32_t kv = *reinterpret_cast<device const uint32_t*>(k_row + c * 128 + lane_d4);
                        const float ksc = la_f16_bits_to_f32(k_sc_row[c * 4 + lane_g]);
                        score_part += la_dot_q_i8x4(q_reg[c], kv, ksc);
                    }
                    const float score = hix2_metal::kir_metal_wave_sum_f32(score_part) * scale_log2;
                    if (score > neg_inf) {
                        float p = 0.0f;
                        if (score > m_cur) {
                            const float alpha = (m_cur > neg_inf) ? exp2(m_cur - score) : 0.0f;
                            m_cur = score;
                            l_cur = fma(l_cur, alpha, 1.0f);
                            for (int c = 0; c < kChunksV; ++c) o_acc[c] *= alpha;
                            p = 1.0f;
                        } else {
                            p = exp2(score - m_cur);
                            l_cur += p;
                        }
                        device const int8_t* v_row = reinterpret_cast<device const int8_t*>(args.v_va) + tok_off;
                        device const uint16_t* v_sc_row = reinterpret_cast<device const uint16_t*>(args.v_scale_va) + sc_tok_off;
                        for (int c = 0; c < kChunksV; ++c) {
                            const uint32_t vv = *reinterpret_cast<device const uint32_t*>(v_row + c * 128 + lane_d4);
                            const float vsc = la_f16_bits_to_f32(v_sc_row[c * 4 + lane_g]);
                            la_acc_v_i8x4(o_acc[c], p * vsc, vv);
                        }
                    }
                }
            }
        }

        for (int c = 0; c < kChunksV; ++c) {
            threadgroup float* dst = s_o.ptr_at(int(wave), int(uint32_t(c * 128) + lane_d4));
            dst[0] = o_acc[c].x;
            dst[1] = o_acc[c].y;
            dst[2] = o_acc[c].z;
            dst[3] = o_acc[c].w;
        }
        if (lane == 0u) {
            s_m[wave] = m_cur;
            s_l[wave] = l_cur;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        float m_cta = s_m[0];
        for (int w = 1; w < kLaNumWaves; ++w) m_cta = fmax(m_cta, s_m[w]);
        float w_wave[kLaNumWaves];
        float l_cta = 0.0f;
        if (m_cta > neg_inf) {
            for (int w = 0; w < kLaNumWaves; ++w) {
                const float ww = (s_m[w] > neg_inf) ? exp2(s_m[w] - m_cta) : 0.0f;
                w_wave[w] = ww;
                l_cta = fma(ww, s_l[w], l_cta);
            }
        } else {
            for (int w = 0; w < kLaNumWaves; ++w) w_wave[w] = 0.0f;
        }

        if (split_count <= 1u) {
            const float inv_l = (m_cta > neg_inf && l_cta > 0.0f) ? (1.0f / l_cta) : 0.0f;
            for (uint32_t d4 = tid; d4 < kDvVec4; d4 += uint32_t(kLaBlockThreads)) {
                const uint32_t d = d4 << 2;
                float4 r = float4(0.0f);
                for (int w = 0; w < kLaNumWaves; ++w) {
                    const float ww = w_wave[w];
                    if (ww != 0.0f) {
                        threadgroup const float* src = s_o.ptr_at(w, int(d));
                        r.x = fma(ww, src[0], r.x);
                        r.y = fma(ww, src[1], r.y);
                        r.z = fma(ww, src[2], r.z);
                        r.w = fma(ww, src[3], r.w);
                    }
                }
                la_store_out4(out_row_va, d, args.out_is_f32, r * inv_l);
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            continue;
        }

        device float* my_slot = partial_base + uint64_t(od.partial_slot_base + split_idx) * kSlotStrideF32;
        for (uint32_t d4 = tid; d4 < kDvVec4; d4 += uint32_t(kLaBlockThreads)) {
            const uint32_t d = d4 << 2;
            float4 r = float4(0.0f);
            for (int w = 0; w < kLaNumWaves; ++w) {
                const float ww = w_wave[w];
                if (ww != 0.0f) {
                    threadgroup const float* src = s_o.ptr_at(w, int(d));
                    r.x = fma(ww, src[0], r.x);
                    r.y = fma(ww, src[1], r.y);
                    r.z = fma(ww, src[2], r.z);
                    r.w = fma(ww, src[3], r.w);
                }
            }
            *reinterpret_cast<device float4*>(my_slot + d) = r;
        }
        if (tid == 0u) {
            *reinterpret_cast<device float4*>(my_slot + Dv) = float4(m_cta, l_cta, 0.0f, 0.0f);
        }

        atomic_thread_fence(mem_flags::mem_device, memory_order_seq_cst, thread_scope_device);
        threadgroup_barrier(mem_flags::mem_device | mem_flags::mem_threadgroup);

        if (tid == 0u) {
            const uint32_t prev = atomic_fetch_add_explicit(
                arrive_ptr + out_idx, 1u, memory_order_relaxed);
            *s_is_last = (prev + 1u == split_count) ? 1u : 0u;
            if (*s_is_last != 0u) {
                atomic_thread_fence(mem_flags::mem_device, memory_order_seq_cst, thread_scope_device);
            }
        }
        threadgroup_barrier(mem_flags::mem_device | mem_flags::mem_threadgroup);

        if (*s_is_last != 0u) {
            const uint32_t base_slot = od.partial_slot_base;
            float local_m = neg_inf;
            for (uint32_t s = tid; s < split_count; s += uint32_t(kLaBlockThreads)) {
                const float ms = partial_base[uint64_t(base_slot + s) * kSlotStrideF32 + Dv];
                local_m = fmax(local_m, ms);
            }
            const float m_all = hix2_metal::kir_metal_block_max_f32<kLaBlockThreads>(local_m, tid, s_red);
            if (tid == 0u) *s_m_all = m_all;

            float local_l = 0.0f;
            if (m_all > neg_inf) {
                for (uint32_t s = tid; s < split_count; s += uint32_t(kLaBlockThreads)) {
                    device const float* slot = partial_base + uint64_t(base_slot + s) * kSlotStrideF32;
                    const float ms = slot[Dv];
                    const float ls = slot[Dv + 1];
                    if (ms > neg_inf) {
                        local_l = fma(exp2(ms - m_all), ls, local_l);
                    }
                }
            }
            const float l_all = hix2_metal::kir_metal_block_sum_f32<kLaBlockThreads>(local_l, tid, s_red);
            if (tid == 0u) {
                *s_inv_l = (m_all > neg_inf && l_all > 0.0f) ? (1.0f / l_all) : 0.0f;
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);

            const float m_ref = *s_m_all;
            const float inv_l = *s_inv_l;
            for (uint32_t d4 = tid; d4 < kDvVec4; d4 += uint32_t(kLaBlockThreads)) {
                const uint32_t d = d4 << 2;
                float4 r = float4(0.0f);
                if (inv_l != 0.0f) {
                    for (uint32_t s = 0u; s < split_count; ++s) {
                        device const float* slot = partial_base + uint64_t(base_slot + s) * kSlotStrideF32;
                        const float ms = slot[Dv];
                        if (ms > neg_inf) {
                            const float ws = exp2(ms - m_ref);
                            const float4 ov = *reinterpret_cast<device const float4*>(slot + d);
                            r += ws * ov;
                        }
                    }
                }
                la_store_out4(out_row_va, d, args.out_is_f32, r * inv_l);
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            if (tid == 0u) {
                atomic_store_explicit(arrive_ptr + out_idx, 0u, memory_order_relaxed);
                atomic_thread_fence(mem_flags::mem_device, memory_order_seq_cst, thread_scope_device);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
}

#define HIX2_DEFINE_LEAN_ATTN_METAL(name, DK, DV, IS_I8, IS_MLA) \
kernel void name(                                                \
    constant Hix2LeanAttnArgs& args [[buffer(0)]],               \
    uint3 gid [[threadgroup_position_in_grid]],                  \
    uint3 lid [[thread_position_in_threadgroup]]) {              \
    threadgroup float s_o[kLaNumWaves * (DV)];                   \
    threadgroup float s_m[kLaNumWaves];                          \
    threadgroup float s_l[kLaNumWaves];                          \
    threadgroup float s_red[kLaNumWaves];                        \
    threadgroup uint32_t s_is_last;                              \
    threadgroup float s_m_all;                                   \
    threadgroup float s_inv_l;                                   \
    lean_attn_metal_body<(DK), (DV), (IS_I8), (IS_MLA)>(         \
        args, gid.x, lid.x, s_o, s_m, s_l, s_red,                \
        &s_is_last, &s_m_all, &s_inv_l);                         \
}

HIX2_DEFINE_LEAN_ATTN_METAL(hix2_lean_attn_gqa128_fp16, 128, 128, false, false)
HIX2_DEFINE_LEAN_ATTN_METAL(hix2_lean_attn_gqa128_i8,   128, 128, true,  false)
HIX2_DEFINE_LEAN_ATTN_METAL(hix2_lean_attn_gqa256_fp16, 256, 256, false, false)
HIX2_DEFINE_LEAN_ATTN_METAL(hix2_lean_attn_gqa256_i8,   256, 256, true,  false)
HIX2_DEFINE_LEAN_ATTN_METAL(hix2_lean_attn_mla576_fp16, 576, 512, false, true)
HIX2_DEFINE_LEAN_ATTN_METAL(hix2_lean_attn_mla576_i8,   576, 512, true,  true)
