// HIX2-KIR-METAL: HI2 v6.0 / v6.1 / v6.2 Metal 4 Compute Kernels
// Includes:
//   - FWHT-128 activation quantizer (dense + MoE router/clamped SwiGLU support)
//   - SIMD32 cooperative decode GEMV (`hix2_v6_gemv_a8`, dense + routed MoE)
//   - Two-pass prefill: `hix2_v6_decode_to_i8_{nosoa,soa}` + Metal 4 NAX `mpp::tensor_ops::matmul2d`
//     (`int8_t * int8_t -> int32_t`) with `simdgroup_half8x8` fallback
//   - Direct GEMM (`hix2_v6_gemm_a8`), split-K reduce, `mul_row_scale`, and `unrot_out_128`

#include "hix2_metal_hi2_v6.h"
#include "hix2_metal_fwht.h"
#include "hix2_metal_reduce.h"
#include "hix2_metal_tiles.h"

#if defined(__METAL_VERSION__) && (__METAL_VERSION__ >= 400) && defined(__HAVE_TENSOR__)
#include <metal_tensor>
#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>
using namespace mpp::tensor_ops;
#define HIX2_HAS_NAX_TENSOR_OPS 1
#else
#define HIX2_HAS_NAX_TENSOR_OPS 0
#endif

#ifndef HIX2_MOE_SKIP_EID
#define HIX2_MOE_SKIP_EID 0xFFFFFFFFu
#endif

// ---------------------------------------------------------------------------
// 1. FWHT-128 (+ 256/512) Activation Quantizer -> int8 + float row_scale
//    Grid: (n_rows, 1, 1), Block: (256, 1, 1)
// ---------------------------------------------------------------------------
static inline void hix2_v5_fwht_quant_i8_impl(
    constant Hix2FwhtQuantI8Args& a,
    uint32_t pid,
    uint32_t dst_pid,
    uint32_t tid,
    threadgroup float* s_red,
    threadgroup float* s_rot512) {
    if (pid >= a.n_rows) return;

    const uint32_t wave = tid >> 5;
    const uint32_t lane = tid & 31u;
    const uint32_t xrow = (a.x_src_div > 1u) ? (pid / a.x_src_div) : pid;

    uint32_t col_off = a.col_off;
    uint32_t rot_in = a.rot_in;
    device const uint16_t* ics = reinterpret_cast<device const uint16_t*>(a.inv_col_scale_va);
    if (a.experts_desc_va != 0ull) {
        const uint32_t raw_eid = reinterpret_cast<device const uint32_t*>(a.router_ids_va)[pid];
        if (raw_eid == HIX2_MOE_SKIP_EID) return;
        const uint32_t eid = raw_eid % a.expert_mod;
        device const Hix2Hi2V6Desc* desc = &reinterpret_cast<device const Hix2Hi2V6Desc*>(a.experts_desc_va)[eid];
        col_off = desc->col_off;
        rot_in = static_cast<uint32_t>(desc->rot_in);
    }

    device const uint16_t* x_ptr = reinterpret_cast<device const uint16_t*>(a.x_va);
    device int8_t* out_i8 = reinterpret_cast<device int8_t*>(a.out_i8_va) + uint64_t(dst_pid) * a.k_cols;
    device float* out_sc = reinterpret_cast<device float*>(a.out_sc_va);

    const uint32_t tiles = a.k_cols >> 7;
    const float fwht128_norm = 1.0f / sqrt(128.0f);

    // Fast path: single-pass in-register FWHT-128 for rot_in <= 128 && k_cols <= 6144
    // (<= 6 tiles/wave = 6 float4 regs/thread), cutting global reads and FWHT ALU in half.
    if (rot_in <= 128u && tiles <= 48u) {
        float4 rot_cache[6];
        float local_am = 0.0f;
        uint32_t ti = 0u;
        for (uint32_t t = wave; t < tiles; t += 8u) {
            const uint32_t col0 = t * 128u + lane * 4u;
            float f0, f1, f2, f3;
            if (a.swiglu_mode == HIX2_ACT_SWIGLU_NONE && ics == nullptr) {
                const uint2 x_pk = *reinterpret_cast<device const uint2*>(x_ptr + uint64_t(xrow) * a.k_cols + col0);
                hix2_unpack_h2_word(x_pk.x, f0, f1);
                hix2_unpack_h2_word(x_pk.y, f2, f3);
            } else if (a.swiglu_mode == HIX2_ACT_SWIGLU_PLAIN && ics == nullptr) {
                const uint64_t row_off = uint64_t(xrow) * (2u * a.k_cols);
                const uint2 g_pk = *reinterpret_cast<device const uint2*>(x_ptr + row_off + col0);
                const uint2 u_pk = *reinterpret_cast<device const uint2*>(x_ptr + row_off + a.k_cols + col0);
                float g0, g1, g2, g3, u0, u1, u2, u3;
                hix2_unpack_h2_word(g_pk.x, g0, g1);
                hix2_unpack_h2_word(g_pk.y, g2, g3);
                hix2_unpack_h2_word(u_pk.x, u0, u1);
                hix2_unpack_h2_word(u_pk.y, u2, u3);
                f0 = hix2_silu_f32(g0) * u0;
                f1 = hix2_silu_f32(g1) * u1;
                f2 = hix2_silu_f32(g2) * u2;
                f3 = hix2_silu_f32(g3) * u3;
            } else {
                float vv[4];
                #pragma unroll
                for (uint32_t p = 0u; p < 4u; ++p) {
                    const uint32_t col = col0 + p;
                    float v = 0.0f;
                    if (a.swiglu_mode == HIX2_ACT_SWIGLU_NONE) {
                        v = hix2_h_bits2f(x_ptr[uint64_t(xrow) * a.k_cols + col]);
                    } else {
                        const uint64_t row_off = uint64_t(xrow) * (2u * a.k_cols);
                        float g = hix2_h_bits2f(x_ptr[row_off + col]);
                        float u = hix2_h_bits2f(x_ptr[row_off + a.k_cols + col]);
                        if (a.swiglu_mode == HIX2_ACT_SWIGLU_SOFTCAPPED) {
                            if (a.gate_cap > 0.0f) g = min(g, a.gate_cap);
                            if (a.up_cap > 0.0f) u = clamp(u, -a.up_cap, a.up_cap);
                        }
                        v = hix2_silu_f32(g) * u;
                    }
                    if (ics != nullptr) v *= hix2_h_bits2f(ics[col]);
                    vv[p] = v;
                }
                f0 = vv[0]; f1 = vv[1]; f2 = vv[2]; f3 = vv[3];
            }
            f0 *= hix2_metal::kir_metal_pw_sign_f32(col_off + col0 + 0u, a.seed);
            f1 *= hix2_metal::kir_metal_pw_sign_f32(col_off + col0 + 1u, a.seed);
            f2 *= hix2_metal::kir_metal_pw_sign_f32(col_off + col0 + 2u, a.seed);
            f3 *= hix2_metal::kir_metal_pw_sign_f32(col_off + col0 + 3u, a.seed);
            hix2_metal::kir_metal_fwht128_reg(lane, f0, f1, f2, f3);
            const float4 rv = float4(f0 * fwht128_norm, f1 * fwht128_norm, f2 * fwht128_norm, f3 * fwht128_norm);
            rot_cache[ti++] = rv;
            local_am = fmax(local_am, fmax(fmax(fabs(rv.x), fabs(rv.y)), fmax(fabs(rv.z), fabs(rv.w))));
        }

        const float tok_am = hix2_metal::kir_metal_block_max_f32<256>(local_am, tid, s_red);
        const float inv = (tok_am > 0.0f) ? (127.0f / tok_am) : 0.0f;
        if (tid == 0u) out_sc[dst_pid] = tok_am * (1.0f / 127.0f);

        ti = 0u;
        for (uint32_t t = wave; t < tiles; t += 8u) {
            const uint32_t col0 = t * 128u + lane * 4u;
            const float4 rv = rot_cache[ti++];
            *reinterpret_cast<device uint32_t*>(out_i8 + col0) = hix2_metal::kir_metal_pack_i8x4(
                rv.x, rv.y, rv.z, rv.w, inv);
        }
        return;
    }

    // Pass 1: compute max abs across all tiles after FWHT(+rot_in)
    float local_am = 0.0f;
    if (rot_in <= 128u) {
        for (uint32_t t = wave; t < tiles; t += 8u) {
            const uint32_t base_c = t * 128u;
            const uint32_t col0 = base_c + lane * 4u;
            float f0, f1, f2, f3;
            if (a.swiglu_mode == HIX2_ACT_SWIGLU_NONE && ics == nullptr) {
                const uint2 x_pk = *reinterpret_cast<device const uint2*>(x_ptr + uint64_t(xrow) * a.k_cols + col0);
                hix2_unpack_h2_word(x_pk.x, f0, f1);
                hix2_unpack_h2_word(x_pk.y, f2, f3);
            } else {
                float vv[4];
                #pragma unroll
                for (uint32_t p = 0u; p < 4u; ++p) {
                    const uint32_t col = col0 + p;
                    float v = 0.0f;
                    if (a.swiglu_mode == HIX2_ACT_SWIGLU_NONE) {
                        v = hix2_h_bits2f(x_ptr[uint64_t(xrow) * a.k_cols + col]);
                    } else {
                        const uint64_t row_off = uint64_t(xrow) * (2u * a.k_cols);
                        float g = hix2_h_bits2f(x_ptr[row_off + col]);
                        float u = hix2_h_bits2f(x_ptr[row_off + a.k_cols + col]);
                        if (a.swiglu_mode == HIX2_ACT_SWIGLU_SOFTCAPPED) {
                            if (a.gate_cap > 0.0f) g = min(g, a.gate_cap);
                            if (a.up_cap > 0.0f) u = clamp(u, -a.up_cap, a.up_cap);
                        }
                        v = hix2_silu_f32(g) * u;
                    }
                    if (ics != nullptr) v *= hix2_h_bits2f(ics[col]);
                    vv[p] = v;
                }
                f0 = vv[0]; f1 = vv[1]; f2 = vv[2]; f3 = vv[3];
            }
            f0 *= hix2_metal::kir_metal_pw_sign_f32(col_off + col0 + 0u, a.seed);
            f1 *= hix2_metal::kir_metal_pw_sign_f32(col_off + col0 + 1u, a.seed);
            f2 *= hix2_metal::kir_metal_pw_sign_f32(col_off + col0 + 2u, a.seed);
            f3 *= hix2_metal::kir_metal_pw_sign_f32(col_off + col0 + 3u, a.seed);
            hix2_metal::kir_metal_fwht128_reg(lane, f0, f1, f2, f3);
            local_am = fmax(local_am, fmax(fmax(fabs(f0), fabs(f1)), fmax(fabs(f2), fabs(f3))) * fwht128_norm);
        }
    } else {
        const float fwht_r_norm = rsqrt(float(rot_in));
        const hix2_metal::KirMetalStView<float, 1, 512> rot_tile(s_rot512);
        for (uint32_t blk = 0u; blk < a.k_cols; blk += rot_in) {
            for (uint32_t i = tid; i < rot_in; i += 256u) {
                const uint32_t col = blk + i;
                float v = hix2_h_bits2f(x_ptr[uint64_t(xrow) * a.k_cols + col]);
                if (ics != nullptr) v *= hix2_h_bits2f(ics[col]);
                rot_tile.store_elem(0, int(i), v * hix2_metal::kir_metal_pw_sign_f32(col_off + col, a.seed));
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            hix2_metal::kir_metal_fwht_tg_inplace<256, 512>(rot_tile, rot_in, tid);
            for (uint32_t i = tid; i < rot_in; i += 256u) {
                local_am = fmax(local_am, fabs(rot_tile.load_elem(0, int(i)) * fwht_r_norm));
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
    }

    // Reduce block max via shared KIR Metal reduction.
    const float tok_am = hix2_metal::kir_metal_block_max_f32<256>(local_am, tid, s_red);
    const float inv = (tok_am > 0.0f) ? (127.0f / tok_am) : 0.0f;
    if (tid == 0u) out_sc[dst_pid] = tok_am * (1.0f / 127.0f);

    // Pass 2: quantize and write out_i8
    if (rot_in <= 128u) {
        for (uint32_t t = wave; t < tiles; t += 8u) {
            const uint32_t base_c = t * 128u;
            const uint32_t col0 = base_c + lane * 4u;
            float f0, f1, f2, f3;
            if (a.swiglu_mode == HIX2_ACT_SWIGLU_NONE && ics == nullptr) {
                const uint2 x_pk = *reinterpret_cast<device const uint2*>(x_ptr + uint64_t(xrow) * a.k_cols + col0);
                hix2_unpack_h2_word(x_pk.x, f0, f1);
                hix2_unpack_h2_word(x_pk.y, f2, f3);
            } else {
                float vv[4];
                #pragma unroll
                for (uint32_t p = 0u; p < 4u; ++p) {
                    const uint32_t col = col0 + p;
                    float v = 0.0f;
                    if (a.swiglu_mode == HIX2_ACT_SWIGLU_NONE) {
                        v = hix2_h_bits2f(x_ptr[uint64_t(xrow) * a.k_cols + col]);
                    } else {
                        const uint64_t row_off = uint64_t(xrow) * (2u * a.k_cols);
                        float g = hix2_h_bits2f(x_ptr[row_off + col]);
                        float u = hix2_h_bits2f(x_ptr[row_off + a.k_cols + col]);
                        if (a.swiglu_mode == HIX2_ACT_SWIGLU_SOFTCAPPED) {
                            if (a.gate_cap > 0.0f) g = min(g, a.gate_cap);
                            if (a.up_cap > 0.0f) u = clamp(u, -a.up_cap, a.up_cap);
                        }
                        v = hix2_silu_f32(g) * u;
                    }
                    if (ics != nullptr) v *= hix2_h_bits2f(ics[col]);
                    vv[p] = v;
                }
                f0 = vv[0]; f1 = vv[1]; f2 = vv[2]; f3 = vv[3];
            }
            f0 *= hix2_metal::kir_metal_pw_sign_f32(col_off + col0 + 0u, a.seed);
            f1 *= hix2_metal::kir_metal_pw_sign_f32(col_off + col0 + 1u, a.seed);
            f2 *= hix2_metal::kir_metal_pw_sign_f32(col_off + col0 + 2u, a.seed);
            f3 *= hix2_metal::kir_metal_pw_sign_f32(col_off + col0 + 3u, a.seed);
            hix2_metal::kir_metal_fwht128_reg(lane, f0, f1, f2, f3);
            const uint32_t pk = hix2_metal::kir_metal_pack_i8x4(
                f0 * fwht128_norm,
                f1 * fwht128_norm,
                f2 * fwht128_norm,
                f3 * fwht128_norm,
                inv);
            *reinterpret_cast<device uint32_t*>(out_i8 + col0) = pk;
        }
    } else {
        const float fwht_r_norm = rsqrt(float(rot_in));
        const hix2_metal::KirMetalStView<float, 1, 512> rot_tile(s_rot512);
        for (uint32_t blk = 0u; blk < a.k_cols; blk += rot_in) {
            for (uint32_t i = tid; i < rot_in; i += 256u) {
                const uint32_t col = blk + i;
                float v = hix2_h_bits2f(x_ptr[uint64_t(xrow) * a.k_cols + col]);
                if (ics != nullptr) v *= hix2_h_bits2f(ics[col]);
                rot_tile.store_elem(0, int(i), v * hix2_metal::kir_metal_pw_sign_f32(col_off + col, a.seed));
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            hix2_metal::kir_metal_fwht_tg_inplace<256, 512>(rot_tile, rot_in, tid);
            for (uint32_t i = tid; i < rot_in; i += 256u) {
                const float r = rot_tile.load_elem(0, int(i)) * fwht_r_norm;
                out_i8[blk + i] = int8_t(clamp(int(rint(r * inv)), -127, 127));
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
    }
}

kernel void hix2_v5_fwht_quant_i8(
    constant Hix2FwhtQuantI8Args& a [[buffer(0)]],
    uint3 gid [[threadgroup_position_in_grid]],
    uint3 lid [[thread_position_in_threadgroup]]) {
    threadgroup float s_red[8];
    threadgroup float s_rot512[512];
    hix2_v5_fwht_quant_i8_impl(a, gid.x, gid.x, lid.x, s_red, s_rot512);
}

// Quantizes interleaved [m_tokens, expert_mod, K] -> contiguous per-group [expert_mod, m_tokens, K].
kernel void hix2_v5_fwht_quant_i8_grouped(
    constant Hix2FwhtQuantI8Args& a [[buffer(0)]],
    uint3 gid [[threadgroup_position_in_grid]],
    uint3 lid [[thread_position_in_threadgroup]]) {
    threadgroup float s_red[8];
    threadgroup float s_rot512[512];
    const uint32_t pid = gid.x;
    const uint32_t groups = max(a.expert_mod, 1u);
    const uint32_t m_tok = a.n_rows / groups;
    const uint32_t dst_pid = (pid % groups) * m_tok + (pid / groups);
    hix2_v5_fwht_quant_i8_impl(a, pid, dst_pid, lid.x, s_red, s_rot512);
}

// Fused RMSNorm + FWHT-128 activation quantizer (grid=(m_tokens,1,1), block=(256,1,1)).
// Supports hidden % 128 == 0 and rot_in <= 128; caches up to 40 tiles (hidden <= 5120) in registers.
kernel void hix2_ds41_rmsnorm_fwht_i8(
    constant Hix2Ds41RmsNormFwhtArgs& a [[buffer(0)]],
    uint3 gid [[threadgroup_position_in_grid]],
    uint3 lid [[thread_position_in_threadgroup]]) {
    const uint32_t m = gid.x;
    if (m >= a.m_tokens) return;
    const uint32_t tid = lid.x;
    const uint32_t wave = tid >> 5;
    const uint32_t lane = tid & 31u;
    const uint32_t hidden = a.hidden;
    const bool do_pre_mix = (a.in_is_f32 == 2u);
    const uint32_t in_stride = do_pre_mix ? (hidden * 4u) : ((a.in_stride > 0u) ? a.in_stride : hidden);
    const uint32_t tiles = hidden >> 7;
    const float fwht128_norm = 1.0f / sqrt(128.0f);

    device const uint16_t* x16 = reinterpret_cast<device const uint16_t*>(a.x_va) + uint64_t(m) * in_stride;
    device const float* x32 = reinterpret_cast<device const float*>(a.x_va) + uint64_t(m) * in_stride;
    const float4 pm_g = (do_pre_mix && a.has_prev != 0u && a.prev_gates_va != 0ull)
        ? *reinterpret_cast<device const float4*>(reinterpret_cast<device const float*>(a.prev_gates_va) + uint64_t(m) * 24u)
        : float4(1.0f, 0.0f, 0.0f, 0.0f);
    device const uint16_t* w = reinterpret_cast<device const uint16_t*>(a.w_va);
    device uint16_t* o16 = (a.out_f16_va != 0ull)
        ? (reinterpret_cast<device uint16_t*>(a.out_f16_va) + uint64_t(m) * hidden)
        : nullptr;
    device int8_t* out_i8 = reinterpret_cast<device int8_t*>(a.out_i8_va) + uint64_t(m) * hidden;
    device float* out_sc = reinterpret_cast<device float*>(a.out_sc_va);

    threadgroup float s_red[8];

    if (tiles <= 40u) {
        float4 rx[5];
        float4 rw[5];
        float sq = 0.0f;
        uint32_t ti = 0u;
        for (uint32_t t = wave; t < tiles; t += 8u) {
            const uint32_t col0 = t * 128u + lane * 4u;
            float4 xv;
            if (do_pre_mix) {
                if (a.has_prev != 0u && a.prev_gates_va != 0ull) {
                    const float4 r0 = *reinterpret_cast<device const float4*>(x32 + uint64_t(0u) * hidden + col0);
                    const float4 r1 = *reinterpret_cast<device const float4*>(x32 + uint64_t(1u) * hidden + col0);
                    const float4 r2 = *reinterpret_cast<device const float4*>(x32 + uint64_t(2u) * hidden + col0);
                    const float4 r3 = *reinterpret_cast<device const float4*>(x32 + uint64_t(3u) * hidden + col0);
                    xv = pm_g.x * r0 + pm_g.y * r1 + pm_g.z * r2 + pm_g.w * r3;
                } else {
                    xv = *reinterpret_cast<device const float4*>(x32 + col0);
                }
            } else if (a.in_is_f32 != 0u) {
                xv = *reinterpret_cast<device const float4*>(x32 + col0);
            } else {
                const uint2 xp = *reinterpret_cast<device const uint2*>(x16 + col0);
                float a0, a1, a2, a3;
                hix2_unpack_h2_word(xp.x, a0, a1);
                hix2_unpack_h2_word(xp.y, a2, a3);
                xv = float4(a0, a1, a2, a3);
            }
            const uint2 wp = *reinterpret_cast<device const uint2*>(w + col0);
            float w0, w1, w2, w3;
            if (a.w_is_bf16 != 0u) {
                w0 = hix2_bf16_bits2f(static_cast<uint16_t>(wp.x & 0xFFFFu));
                w1 = hix2_bf16_bits2f(static_cast<uint16_t>(wp.x >> 16));
                w2 = hix2_bf16_bits2f(static_cast<uint16_t>(wp.y & 0xFFFFu));
                w3 = hix2_bf16_bits2f(static_cast<uint16_t>(wp.y >> 16));
            } else {
                hix2_unpack_h2_word(wp.x, w0, w1);
                hix2_unpack_h2_word(wp.y, w2, w3);
            }
            sq = fma(xv.x, xv.x, sq);
            sq = fma(xv.y, xv.y, sq);
            sq = fma(xv.z, xv.z, sq);
            sq = fma(xv.w, xv.w, sq);
            rx[ti] = xv;
            rw[ti] = float4(w0, w1, w2, w3);
            ti += 1u;
        }
        const float rms_inv = rsqrt(hix2_block_sum_256_f32(sq, s_red, tid) / float(hidden) + a.eps);

        float local_am = 0.0f;
        ti = 0u;
        for (uint32_t t = wave; t < tiles; t += 8u) {
            const uint32_t col0 = t * 128u + lane * 4u;
            const half4 yh = half4(rx[ti] * rms_inv * rw[ti]);
            if (o16 != nullptr) {
                *reinterpret_cast<device half4*>(o16 + col0) = yh;
            }
            const float4 yf = float4(yh);
            float f0 = yf.x * hix2_metal::kir_metal_pw_sign_f32(a.col_off + col0 + 0u, a.seed);
            float f1 = yf.y * hix2_metal::kir_metal_pw_sign_f32(a.col_off + col0 + 1u, a.seed);
            float f2 = yf.z * hix2_metal::kir_metal_pw_sign_f32(a.col_off + col0 + 2u, a.seed);
            float f3 = yf.w * hix2_metal::kir_metal_pw_sign_f32(a.col_off + col0 + 3u, a.seed);
            hix2_metal::kir_metal_fwht128_reg(lane, f0, f1, f2, f3);
            const float4 rotv = float4(f0, f1, f2, f3) * fwht128_norm;
            rx[ti] = rotv;
            local_am = fmax(local_am, fmax(fmax(fabs(rotv.x), fabs(rotv.y)), fmax(fabs(rotv.z), fabs(rotv.w))));
            ti += 1u;
        }

        const float tok_am = hix2_metal::kir_metal_block_max_f32<256>(local_am, tid, s_red);
        const float qinv = (tok_am > 0.0f) ? (127.0f / tok_am) : 0.0f;
        if (tid == 0u) out_sc[m] = tok_am * (1.0f / 127.0f);

        ti = 0u;
        for (uint32_t t = wave; t < tiles; t += 8u) {
            const uint32_t col0 = t * 128u + lane * 4u;
            const float4 rotv = rx[ti];
            *reinterpret_cast<device uint32_t*>(out_i8 + col0) = hix2_metal::kir_metal_pack_i8x4(rotv.x, rotv.y, rotv.z, rotv.w, qinv);
            ti += 1u;
        }
        return;
    }

    float sq = 0.0f;
    for (uint32_t h = tid; h < hidden; h += 256u) {
        const float v = (a.in_is_f32 != 0u) ? x32[h] : hix2_h_bits2f(x16[h]);
        sq = fma(v, v, sq);
    }
    const float rms_inv = rsqrt(hix2_block_sum_256_f32(sq, s_red, tid) / float(hidden) + a.eps);
    float local_am = 0.0f;
    for (uint32_t t = wave; t < tiles; t += 8u) {
        const uint32_t col0 = t * 128u + lane * 4u;
        float f0, f1, f2, f3;
        for (uint32_t p = 0u; p < 4u; ++p) {
            const uint32_t c = col0 + p;
            const float xv = (a.in_is_f32 != 0u) ? x32[c] : hix2_h_bits2f(x16[c]);
            const float wv = (a.w_is_bf16 != 0u) ? hix2_bf16_bits2f(w[c]) : hix2_h_bits2f(w[c]);
            const half yh = half(xv * rms_inv * wv);
            if (o16 != nullptr) o16[c] = as_type<uint16_t>(yh);
            const float fv = float(yh) * hix2_metal::kir_metal_pw_sign_f32(a.col_off + c, a.seed);
            if (p == 0u) f0 = fv; else if (p == 1u) f1 = fv; else if (p == 2u) f2 = fv; else f3 = fv;
        }
        hix2_metal::kir_metal_fwht128_reg(lane, f0, f1, f2, f3);
        local_am = fmax(local_am, fmax(fmax(fabs(f0), fabs(f1)), fmax(fabs(f2), fabs(f3))) * fwht128_norm);
    }
    const float tok_am = hix2_metal::kir_metal_block_max_f32<256>(local_am, tid, s_red);
    const float qinv = (tok_am > 0.0f) ? (127.0f / tok_am) : 0.0f;
    if (tid == 0u) out_sc[m] = tok_am * (1.0f / 127.0f);
    for (uint32_t t = wave; t < tiles; t += 8u) {
        const uint32_t col0 = t * 128u + lane * 4u;
        float f0, f1, f2, f3;
        for (uint32_t p = 0u; p < 4u; ++p) {
            const uint32_t c = col0 + p;
            const float xv = (a.in_is_f32 != 0u) ? x32[c] : hix2_h_bits2f(x16[c]);
            const float wv = (a.w_is_bf16 != 0u) ? hix2_bf16_bits2f(w[c]) : hix2_h_bits2f(w[c]);
            const float fv = float(half(xv * rms_inv * wv)) * hix2_metal::kir_metal_pw_sign_f32(a.col_off + c, a.seed);
            if (p == 0u) f0 = fv; else if (p == 1u) f1 = fv; else if (p == 2u) f2 = fv; else f3 = fv;
        }
        hix2_metal::kir_metal_fwht128_reg(lane, f0, f1, f2, f3);
        *reinterpret_cast<device uint32_t*>(out_i8 + col0) = hix2_metal::kir_metal_pack_i8x4(
            f0 * fwht128_norm, f1 * fwht128_norm, f2 * fwht128_norm, f3 * fwht128_norm, qinv);
    }
}

// ---------------------------------------------------------------------------
// 2. SIMD32 Cooperative Decode GEMV (`hix2_v6_gemv_a8`)
//    Grid: (ceil(R/16), M, 1), Block: (64, 1, 1) -> 2 SIMDgroups share K!
// ---------------------------------------------------------------------------
kernel void hix2_v6_gemv_a8(
    constant Hix2V5GemvA8Args& a [[buffer(0)]],
    uint3 gid [[threadgroup_position_in_grid]],
    uint3 lid [[thread_position_in_threadgroup]]) {
    const uint32_t rt = gid.x;
    const uint32_t m_idx = gid.y;
    if (m_idx >= a.m_tokens) return;

    uint32_t eid = 0u;
    if (a.router_ids_va != 0ull) {
        const uint32_t raw_eid = reinterpret_cast<device const uint32_t*>(a.router_ids_va)[m_idx];
        if (raw_eid == HIX2_MOE_SKIP_EID) return;
        eid = raw_eid % a.expert_mod;
    } else if (a.expert_mod > 1u) {
        eid = m_idx % a.expert_mod;
    }

    device const Hix2Hi2V6Desc* desc = &reinterpret_cast<device const Hix2Hi2V6Desc*>(a.desc_va)[eid];
    const uint32_t R = desc->r_total;
    const uint32_t K = desc->k_cols;
    if (rt * 16u >= R) return;

    const uint32_t tid = lid.x;
    const uint32_t wave = tid >> 5;
    const uint32_t lane = tid & 31u;
    const uint32_t row_in_tile = lane >> 1;
    const uint32_t half_in_row = lane & 1u;
    const uint32_t r_abs = rt * 16u + row_in_tile;

    const uint32_t xrow = (a.x_src_div > 1u) ? (m_idx / a.x_src_div) : m_idx;
    device const uint32_t* x_u32 = reinterpret_cast<device const uint32_t*>(
        reinterpret_cast<device const int8_t*>(a.x_i8_va) + uint64_t(xrow) * K);
    const float x_sc = reinterpret_cast<device const float*>(a.x_sc_va)[xrow];

    const bool is_soa = (desc->flags & HIX2_HI2V6_FLAG_SOA) != 0u;
    const bool apply_rs = (desc->flags & HIX2_HI2V6_FLAG_APPLY_RS) != 0u;
    const bool has_blk = (desc->blk_scale_va != 0ull) && (desc->blk_k > 0u);
    const uint32_t n_kt = K >> 4;
    const uint32_t tiles_per_blk = has_blk ? (desc->blk_k >> 4) : 0u;
    const uint32_t n_blk = has_blk ? (K / desc->blk_k) : 0u;

    device const uint32_t* codes = reinterpret_cast<device const uint32_t*>(desc->codes_va);
    device const uint32_t* tile_off = reinterpret_cast<device const uint32_t*>(desc->tile_off_va);
    device const uint8_t* tile_cid = reinterpret_cast<device const uint8_t*>(desc->tile_cid_va);
    device const uint16_t* blk_sc = reinterpret_cast<device const uint16_t*>(desc->blk_scale_va);

    threadgroup float s_acc[2][16];
    float f_acc = 0.0f;
    int32_t blk_acc = 0;

    for (uint32_t kt = wave; kt < n_kt; kt += 2u) {
        const uint32_t x0 = x_u32[kt * 4u + half_in_row * 2u + 0u];
        const uint32_t x1 = x_u32[kt * 4u + half_in_row * 2u + 1u];

        const uint32_t tile_idx = rt * n_kt + kt;
        const int cid = is_soa ? desc->uniform_cid : static_cast<int>(tile_cid[tile_idx]);
        device const uint32_t* tile_ptr = is_soa
            ? (codes + (uint64_t(rt) * desc->n_words) * n_kt + kt)
            : (codes + tile_off[tile_idx]);
        const uint64_t stride = is_soa ? uint64_t(n_kt) : 1ull;

        uint32_t q0 = 0u, q1 = 0u;
        hix2_v6_decode_tile_coop_w32(desc, tile_ptr, stride, cid, lane, q0, q1);
        int32_t d = hix2_dot_i8x4(q0, x0, 0);
        d = hix2_dot_i8x4(q1, x1, d);
        if (has_blk) {
            const uint32_t blk_idx = kt / tiles_per_blk;
            const float bs = hix2_h_bits2f(blk_sc[uint64_t(r_abs) * n_blk + blk_idx]);
            f_acc = fma(float(d), bs, f_acc);
        } else {
            blk_acc += d;
        }
    }

    const float wave_val = has_blk ? f_acc : float(blk_acc);
    const float pair_sum = wave_val + simd_shuffle_xor(wave_val, 1u);
    if (half_in_row == 0u) s_acc[wave][row_in_tile] = pair_sum;
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (tid < 16u) {
        const uint32_t out_r = rt * 16u + tid;
        if (out_r < R) {
            const float rs = apply_rs ? reinterpret_cast<device const float*>(desc->row_scale_va)[out_r] : 1.0f;
            const float y = (s_acc[0][tid] + s_acc[1][tid]) * x_sc * rs;
            const uint64_t out_idx = uint64_t(m_idx) * a.out_stride + out_r;
            if (a.out_f32 != 0u) reinterpret_cast<device float*>(a.out_va)[out_idx] = y;
            else reinterpret_cast<device uint16_t*>(a.out_va)[out_idx] = hix2_f2h_bits(y);
        }
    }
}

// High-occupancy 8-SIMDgroup (256-thread) HI2 v6 GEMV with uint2 activation loads.
// Grid: (ceil(R/16), m_tokens, 1), Block: (256, 1, 1)
kernel void hix2_v6_gemv_a8_sk8(
    constant Hix2V5GemvA8Args& a [[buffer(0)]],
    uint3 gid [[threadgroup_position_in_grid]],
    uint3 lid [[thread_position_in_threadgroup]]) {
    const uint32_t rt = gid.x;
    const uint32_t m_idx = gid.y;
    if (m_idx >= a.m_tokens) return;

    uint32_t eid = 0u;
    if (a.router_ids_va != 0ull) {
        const uint32_t raw_eid = reinterpret_cast<device const uint32_t*>(a.router_ids_va)[m_idx];
        if (raw_eid == HIX2_MOE_SKIP_EID) return;
        eid = raw_eid % a.expert_mod;
    } else if (a.expert_mod > 1u) {
        eid = m_idx % a.expert_mod;
    }

    device const Hix2Hi2V6Desc* desc = &reinterpret_cast<device const Hix2Hi2V6Desc*>(a.desc_va)[eid];
    const uint32_t R = desc->r_total;
    const uint32_t K = desc->k_cols;
    if (rt * 16u >= R) return;

    const uint32_t tid = lid.x;
    const uint32_t wave = tid >> 5;
    const uint32_t lane = tid & 31u;
    const uint32_t row_in_tile = lane >> 1;
    const uint32_t half_in_row = lane & 1u;
    const uint32_t r_abs = rt * 16u + row_in_tile;

    const uint32_t xrow = (a.x_src_div > 1u) ? (m_idx / a.x_src_div) : m_idx;
    device const uint32_t* x_u32 = reinterpret_cast<device const uint32_t*>(
        reinterpret_cast<device const int8_t*>(a.x_i8_va) + uint64_t(xrow) * K);
    const float x_sc = reinterpret_cast<device const float*>(a.x_sc_va)[xrow];

    const bool is_soa = (desc->flags & HIX2_HI2V6_FLAG_SOA) != 0u;
    const bool apply_rs = (desc->flags & HIX2_HI2V6_FLAG_APPLY_RS) != 0u;
    const bool has_blk = (desc->blk_scale_va != 0ull) && (desc->blk_k > 0u);
    const uint32_t n_kt = K >> 4;
    const uint32_t tiles_per_blk = has_blk ? (desc->blk_k >> 4) : 0u;
    const uint32_t n_blk = has_blk ? (K / desc->blk_k) : 0u;

    device const uint32_t* codes = reinterpret_cast<device const uint32_t*>(desc->codes_va);
    device const uint32_t* tile_off = reinterpret_cast<device const uint32_t*>(desc->tile_off_va);
    device const uint8_t* tile_cid = reinterpret_cast<device const uint8_t*>(desc->tile_cid_va);
    device const uint16_t* blk_sc = reinterpret_cast<device const uint16_t*>(desc->blk_scale_va);

    threadgroup float s_acc[8][16];
    float f_acc = 0.0f;
    int32_t blk_acc = 0;

    for (uint32_t kt = wave; kt < n_kt; kt += 8u) {
        const uint2 x01 = *reinterpret_cast<device const uint2*>(x_u32 + kt * 4u + half_in_row * 2u);

        const uint32_t tile_idx = rt * n_kt + kt;
        const int cid = is_soa ? desc->uniform_cid : static_cast<int>(tile_cid[tile_idx]);
        device const uint32_t* tile_ptr = is_soa
            ? (codes + (uint64_t(rt) * desc->n_words) * n_kt + kt)
            : (codes + tile_off[tile_idx]);
        const uint64_t stride = is_soa ? uint64_t(n_kt) : 1ull;

        uint32_t q0 = 0u, q1 = 0u;
        hix2_v6_decode_tile_coop_w32(desc, tile_ptr, stride, cid, lane, q0, q1);
        int32_t d = hix2_dot_i8x4(q0, x01.x, 0);
        d = hix2_dot_i8x4(q1, x01.y, d);
        if (has_blk) {
            const uint32_t blk_idx = kt / tiles_per_blk;
            const float bs = hix2_h_bits2f(blk_sc[uint64_t(r_abs) * n_blk + blk_idx]);
            f_acc = fma(float(d), bs, f_acc);
        } else {
            blk_acc += d;
        }
    }

    const float wave_val = has_blk ? f_acc : float(blk_acc);
    const float pair_sum = wave_val + simd_shuffle_xor(wave_val, 1u);
    if (half_in_row == 0u) s_acc[wave][row_in_tile] = pair_sum;
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (tid < 16u) {
        const uint32_t out_r = rt * 16u + tid;
        if (out_r < R) {
            const float rs = apply_rs ? reinterpret_cast<device const float*>(desc->row_scale_va)[out_r] : 1.0f;
            float sum = 0.0f;
            #pragma unroll
            for (uint32_t w = 0u; w < 8u; ++w) sum += s_acc[w][tid];
            const float y = sum * x_sc * rs;
            const uint64_t out_idx = uint64_t(m_idx) * a.out_stride + out_r;
            if (a.out_f32 != 0u) reinterpret_cast<device float*>(a.out_va)[out_idx] = y;
            else reinterpret_cast<device uint16_t*>(a.out_va)[out_idx] = hix2_f2h_bits(y);
        }
    }
}

// 16-SIMDgroup (512-thread) HI2 v6 GEMV for high-latency K hiding on Apple Silicon.
// Grid: (ceil(R/16), m_tokens, 1), Block: (512, 1, 1)
kernel void hix2_v6_gemv_a8_sk16(
    constant Hix2V5GemvA8Args& a [[buffer(0)]],
    uint3 gid [[threadgroup_position_in_grid]],
    uint3 lid [[thread_position_in_threadgroup]]) {
    const uint32_t rt = gid.x;
    const uint32_t m_idx = gid.y;
    if (m_idx >= a.m_tokens) return;

    uint32_t eid = 0u;
    if (a.router_ids_va != 0ull) {
        const uint32_t raw_eid = reinterpret_cast<device const uint32_t*>(a.router_ids_va)[m_idx];
        if (raw_eid == HIX2_MOE_SKIP_EID) return;
        eid = raw_eid % a.expert_mod;
    } else if (a.expert_mod > 1u) {
        eid = m_idx % a.expert_mod;
    }

    device const Hix2Hi2V6Desc* desc = &reinterpret_cast<device const Hix2Hi2V6Desc*>(a.desc_va)[eid];
    const uint32_t R = desc->r_total;
    const uint32_t K = desc->k_cols;
    if (rt * 16u >= R) return;

    const uint32_t tid = lid.x;
    const uint32_t wave = tid >> 5;
    const uint32_t lane = tid & 31u;
    const uint32_t row_in_tile = lane >> 1;
    const uint32_t half_in_row = lane & 1u;
    const uint32_t r_abs = rt * 16u + row_in_tile;

    const uint32_t xrow = (a.x_src_div > 1u) ? (m_idx / a.x_src_div) : m_idx;
    device const uint32_t* x_u32 = reinterpret_cast<device const uint32_t*>(
        reinterpret_cast<device const int8_t*>(a.x_i8_va) + uint64_t(xrow) * K);
    const float x_sc = reinterpret_cast<device const float*>(a.x_sc_va)[xrow];

    const bool is_soa = (desc->flags & HIX2_HI2V6_FLAG_SOA) != 0u;
    const bool apply_rs = (desc->flags & HIX2_HI2V6_FLAG_APPLY_RS) != 0u;
    const bool has_blk = (desc->blk_scale_va != 0ull) && (desc->blk_k > 0u);
    const uint32_t n_kt = K >> 4;
    const uint32_t tiles_per_blk = has_blk ? (desc->blk_k >> 4) : 0u;
    const uint32_t n_blk = has_blk ? (K / desc->blk_k) : 0u;

    device const uint32_t* codes = reinterpret_cast<device const uint32_t*>(desc->codes_va);
    device const uint32_t* tile_off = reinterpret_cast<device const uint32_t*>(desc->tile_off_va);
    device const uint8_t* tile_cid = reinterpret_cast<device const uint8_t*>(desc->tile_cid_va);
    device const uint16_t* blk_sc = reinterpret_cast<device const uint16_t*>(desc->blk_scale_va);

    threadgroup float s_acc[16][16];
    float f_acc = 0.0f;
    int32_t blk_acc = 0;

    for (uint32_t kt = wave; kt < n_kt; kt += 16u) {
        const uint2 x01 = *reinterpret_cast<device const uint2*>(x_u32 + kt * 4u + half_in_row * 2u);
        const uint32_t tile_idx = rt * n_kt + kt;
        const int cid = is_soa ? desc->uniform_cid : static_cast<int>(tile_cid[tile_idx]);
        device const uint32_t* tile_ptr = is_soa
            ? (codes + (uint64_t(rt) * desc->n_words) * n_kt + kt)
            : (codes + tile_off[tile_idx]);
        const uint64_t stride = is_soa ? uint64_t(n_kt) : 1ull;

        uint32_t q0 = 0u, q1 = 0u;
        hix2_v6_decode_tile_coop_w32(desc, tile_ptr, stride, cid, lane, q0, q1);
        int32_t d = hix2_dot_i8x4(q0, x01.x, 0);
        d = hix2_dot_i8x4(q1, x01.y, d);
        if (has_blk) {
            const uint32_t blk_idx = kt / tiles_per_blk;
            const float bs = hix2_h_bits2f(blk_sc[uint64_t(r_abs) * n_blk + blk_idx]);
            f_acc = fma(float(d), bs, f_acc);
        } else {
            blk_acc += d;
        }
    }

    const float wave_val = has_blk ? f_acc : float(blk_acc);
    const float pair_sum = wave_val + simd_shuffle_xor(wave_val, 1u);
    if (half_in_row == 0u) s_acc[wave][row_in_tile] = pair_sum;
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (tid < 16u) {
        const uint32_t out_r = rt * 16u + tid;
        if (out_r < R) {
            const float rs = apply_rs ? reinterpret_cast<device const float*>(desc->row_scale_va)[out_r] : 1.0f;
            float sum = 0.0f;
            #pragma unroll
            for (uint32_t w = 0u; w < 16u; ++w) sum += s_acc[w][tid];
            const float y = sum * x_sc * rs;
            const uint64_t out_idx = uint64_t(m_idx) * a.out_stride + out_r;
            if (a.out_f32 != 0u) reinterpret_cast<device float*>(a.out_va)[out_idx] = y;
            else reinterpret_cast<device uint16_t*>(a.out_va)[out_idx] = hix2_f2h_bits(y);
        }
    }
}
// DSV41-specialized compact decode GEMV (cids {1,2,5,6,17,23,33,38}, low register pressure).
// Grid: (ceil(R/16), m_tokens, 1), Block: (512, 1, 1)
kernel void hix2_v6_gemv_a8_dsv41_sk16(
    constant Hix2V5GemvA8Args& a [[buffer(0)]],
    uint3 gid [[threadgroup_position_in_grid]],
    uint3 lid [[thread_position_in_threadgroup]]) {
    const uint32_t rt = gid.x;
    const uint32_t m_idx = gid.y;
    if (m_idx >= a.m_tokens) return;

    uint32_t eid = 0u;
    if (a.router_ids_va != 0ull) {
        const uint32_t raw_eid = reinterpret_cast<device const uint32_t*>(a.router_ids_va)[m_idx];
        if (raw_eid == HIX2_MOE_SKIP_EID) return;
        eid = raw_eid % a.expert_mod;
    } else if (a.expert_mod > 1u) {
        eid = m_idx % a.expert_mod;
    }

    device const Hix2Hi2V6Desc* desc = &reinterpret_cast<device const Hix2Hi2V6Desc*>(a.desc_va)[eid];
    const uint32_t R = desc->r_total;
    const uint32_t K = desc->k_cols;
    if (rt * 16u >= R) return;

    const uint32_t tid = lid.x;
    const uint32_t wave = tid >> 5;
    const uint32_t lane = tid & 31u;
    const uint32_t row_in_tile = lane >> 1;
    const uint32_t half_in_row = lane & 1u;
    const uint32_t r_abs = rt * 16u + row_in_tile;

    const uint32_t xrow = (a.x_src_div > 1u) ? (m_idx / a.x_src_div) : m_idx;
    device const uint32_t* x_u32 = reinterpret_cast<device const uint32_t*>(
        reinterpret_cast<device const int8_t*>(a.x_i8_va) + uint64_t(xrow) * K);
    const float x_sc = reinterpret_cast<device const float*>(a.x_sc_va)[xrow];

    const bool is_soa = (desc->flags & HIX2_HI2V6_FLAG_SOA) != 0u;
    const bool apply_rs = (desc->flags & HIX2_HI2V6_FLAG_APPLY_RS) != 0u;
    const bool has_blk = (desc->blk_scale_va != 0ull) && (desc->blk_k > 0u);
    const uint32_t n_kt = K >> 4;
    const uint32_t tiles_per_blk = has_blk ? (desc->blk_k >> 4) : 0u;
    const uint32_t n_blk = has_blk ? (K / desc->blk_k) : 0u;

    device const uint32_t* codes = reinterpret_cast<device const uint32_t*>(desc->codes_va);
    device const uint32_t* tile_off = reinterpret_cast<device const uint32_t*>(desc->tile_off_va);
    device const uint8_t* tile_cid = reinterpret_cast<device const uint8_t*>(desc->tile_cid_va);
    device const uint16_t* blk_sc = reinterpret_cast<device const uint16_t*>(desc->blk_scale_va);

    threadgroup uint8_t s_p3[128];
    threadgroup float s_acc[16][16];
    hix2_v6_init_p3_lds(tid, s_p3);
    threadgroup_barrier(mem_flags::mem_threadgroup);

    float f_acc = 0.0f;
    int32_t blk_acc = 0;

    for (uint32_t kt = wave; kt < n_kt; kt += 16u) {
        const uint2 x01 = *reinterpret_cast<device const uint2*>(x_u32 + kt * 4u + half_in_row * 2u);
        const uint32_t tile_idx = rt * n_kt + kt;
        const int cid = is_soa ? desc->uniform_cid : static_cast<int>(tile_cid[tile_idx]);
        device const uint32_t* tile_ptr = is_soa
            ? (codes + (uint64_t(rt) * desc->n_words) * n_kt + kt)
            : (codes + tile_off[tile_idx]);
        const uint64_t stride = is_soa ? uint64_t(n_kt) : 1ull;

        uint32_t q0 = 0u, q1 = 0u;
        hix2_v6_decode_tile_dsv41_w32_lds(tile_ptr, stride, cid, lane, s_p3, q0, q1);
        int32_t d = hix2_dot_i8x4_s16(q0, x01.x, 0);
        d = hix2_dot_i8x4_s16(q1, x01.y, d);
        if (has_blk) {
            const uint32_t blk_idx = kt / tiles_per_blk;
            const float bs = hix2_h_bits2f(blk_sc[uint64_t(r_abs) * n_blk + blk_idx]);
            f_acc = fma(float(d), bs, f_acc);
        } else {
            blk_acc += d;
        }
    }

    const float wave_val = has_blk ? f_acc : float(blk_acc);
    const float pair_sum = wave_val + simd_shuffle_xor(wave_val, 1u);
    if (half_in_row == 0u) s_acc[wave][row_in_tile] = pair_sum;
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (tid < 16u) {
        const uint32_t out_r = rt * 16u + tid;
        if (out_r < R) {
            const float rs = apply_rs ? reinterpret_cast<device const float*>(desc->row_scale_va)[out_r] : 1.0f;
            float sum = 0.0f;
            #pragma unroll
            for (uint32_t w = 0u; w < 16u; ++w) sum += s_acc[w][tid];
            const float y = sum * x_sc * rs;
            const uint64_t out_idx = uint64_t(m_idx) * a.out_stride + out_r;
            if (a.out_f32 != 0u) reinterpret_cast<device float*>(a.out_va)[out_idx] = y;
            else reinterpret_cast<device uint16_t*>(a.out_va)[out_idx] = hix2_f2h_bits(y);
        }
    }
}

// DSV41-specialized 16-SIMDgroup decode GEMV using FP16 half4 dot() + pow2 blk shift (zero inner barriers).
// Grid: (ceil(R/16), m_tokens, 1), Block: (512, 1, 1)
kernel void hix2_v6_gemv_a8_dsv41_sk16_h4(
    constant Hix2V5GemvA8Args& a [[buffer(0)]],
    uint3 gid [[threadgroup_position_in_grid]],
    uint3 lid [[thread_position_in_threadgroup]]) {
    const uint32_t rt = gid.x;
    const uint32_t m_idx = gid.y;
    if (m_idx >= a.m_tokens) return;

    uint32_t eid = 0u;
    if (a.router_ids_va != 0ull) {
        const uint32_t raw_eid = reinterpret_cast<device const uint32_t*>(a.router_ids_va)[m_idx];
        if (raw_eid == HIX2_MOE_SKIP_EID) return;
        eid = raw_eid % a.expert_mod;
    } else if (a.expert_mod > 1u) {
        eid = m_idx % a.expert_mod;
    }

    device const Hix2Hi2V6Desc* desc = &reinterpret_cast<device const Hix2Hi2V6Desc*>(a.desc_va)[eid];
    const uint32_t R = desc->r_total;
    const uint32_t K = desc->k_cols;
    if (rt * 16u >= R) return;

    const uint32_t tid = lid.x;
    const uint32_t wave = tid >> 5;
    const uint32_t lane = tid & 31u;
    const uint32_t row_in_tile = lane >> 1;
    const uint32_t half_in_row = lane & 1u;
    const uint32_t r_abs = rt * 16u + row_in_tile;

    const uint32_t xrow = (a.x_src_div > 1u) ? (m_idx / a.x_src_div) : m_idx;
    device const uint32_t* x_u32 = reinterpret_cast<device const uint32_t*>(
        reinterpret_cast<device const int8_t*>(a.x_i8_va) + uint64_t(xrow) * K);
    const float x_sc = reinterpret_cast<device const float*>(a.x_sc_va)[xrow];

    const bool is_soa = (desc->flags & HIX2_HI2V6_FLAG_SOA) != 0u;
    const bool apply_rs = (desc->flags & HIX2_HI2V6_FLAG_APPLY_RS) != 0u;
    const bool has_blk = (desc->blk_scale_va != 0ull) && (desc->blk_k > 0u);
    const uint32_t n_kt = K >> 4;
    const uint32_t tiles_per_blk = has_blk ? (desc->blk_k >> 4) : 1u;
    const uint32_t blk_shift = ctz(tiles_per_blk);
    const bool blk_pow2 = (tiles_per_blk & (tiles_per_blk - 1u)) == 0u;
    const uint32_t n_blk = has_blk ? (K / desc->blk_k) : 0u;

    device const uint32_t* codes = reinterpret_cast<device const uint32_t*>(desc->codes_va);
    device const uint32_t* tile_off = reinterpret_cast<device const uint32_t*>(desc->tile_off_va);
    device const uint8_t* tile_cid = reinterpret_cast<device const uint8_t*>(desc->tile_cid_va);
    device const uint16_t* blk_sc = reinterpret_cast<device const uint16_t*>(desc->blk_scale_va);

    threadgroup uint8_t s_p3[128];
    threadgroup float s_acc[16][16];
    hix2_v6_init_p3_lds(tid, s_p3);
    threadgroup_barrier(mem_flags::mem_threadgroup);

    float f_acc = 0.0f;

    for (uint32_t kt = wave; kt < n_kt; kt += 16u) {
        const uint2 x01 = *reinterpret_cast<device const uint2*>(x_u32 + kt * 4u + half_in_row * 2u);
        const half4 xh0 = half4(as_type<char4>(x01.x)) * half(0.5h);
        const half4 xh1 = half4(as_type<char4>(x01.y)) * half(0.5h);
        const uint32_t tile_idx = rt * n_kt + kt;
        const int cid = is_soa ? desc->uniform_cid : static_cast<int>(tile_cid[tile_idx]);
        device const uint32_t* tile_ptr = is_soa
            ? (codes + (uint64_t(rt) * desc->n_words) * n_kt + kt)
            : (codes + tile_off[tile_idx]);
        const uint64_t stride = is_soa ? uint64_t(n_kt) : 1ull;

        uint32_t q0 = 0u, q1 = 0u;
        hix2_v6_decode_tile_dsv41_w32_lds(tile_ptr, stride, cid, lane, s_p3, q0, q1);
        const float d = float(dot(half4(as_type<char4>(q0)), xh0)) +
                        float(dot(half4(as_type<char4>(q1)), xh1));
        if (has_blk) {
            const uint32_t blk_idx = blk_pow2 ? (kt >> blk_shift) : (kt / tiles_per_blk);
            const float bs = hix2_h_bits2f(blk_sc[uint64_t(r_abs) * n_blk + blk_idx]);
            f_acc = fma(d, bs, f_acc);
        } else {
            f_acc += d;
        }
    }

    const float pair_sum = f_acc + simd_shuffle_xor(f_acc, 1u);
    if (half_in_row == 0u) s_acc[wave][row_in_tile] = pair_sum;
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (tid < 16u) {
        const uint32_t out_r = rt * 16u + tid;
        if (out_r < R) {
            const float rs = apply_rs ? reinterpret_cast<device const float*>(desc->row_scale_va)[out_r] : 1.0f;
            float sum = 0.0f;
            #pragma unroll
            for (uint32_t w = 0u; w < 16u; ++w) sum += s_acc[w][tid];
            const float y = sum * (2.0f * x_sc * rs);
            const uint64_t out_idx = uint64_t(m_idx) * a.out_stride + out_r;
            if (a.out_f32 != 0u) reinterpret_cast<device float*>(a.out_va)[out_idx] = y;
            else reinterpret_cast<device uint16_t*>(a.out_va)[out_idx] = hix2_f2h_bits(y);
        }
    }
}

// DSV41-specialized 8-SIMDgroup SoA MLP decode GEMV (256t):
// zero-LDS plain8 fast-path + 4x hoisted w_lo prefetch hiding DRAM latency (<1.8 KB LDS).
// Grid: (ceil(R/16), m_tokens, 1), Block: (256, 1, 1)
kernel void hix2_v6_gemv_a8_dsv41_soa_mlp(
    constant Hix2V5GemvA8Args& a [[buffer(0)]],
    uint3 gid [[threadgroup_position_in_grid]],
    uint3 lid [[thread_position_in_threadgroup]]) {
    const uint32_t rt = gid.x;
    const uint32_t m_idx = gid.y;
    if (m_idx >= a.m_tokens) return;

    uint32_t eid = 0u;
    if (a.router_ids_va != 0ull) {
        const uint32_t raw_eid = reinterpret_cast<device const uint32_t*>(a.router_ids_va)[m_idx];
        if (raw_eid == HIX2_MOE_SKIP_EID) return;
        eid = raw_eid % a.expert_mod;
    } else if (a.expert_mod > 1u) {
        eid = m_idx % a.expert_mod;
    }

    device const Hix2Hi2V6Desc* desc = &reinterpret_cast<device const Hix2Hi2V6Desc*>(a.desc_va)[eid];
    const uint32_t R = desc->r_total;
    const uint32_t K = desc->k_cols;
    if (rt * 16u >= R) return;

    const uint32_t tid = lid.x;
    const uint32_t wave = tid >> 5;
    const uint32_t lane = tid & 31u;
    const uint32_t row_in_tile = lane >> 1;
    const uint32_t half_in_row = lane & 1u;
    const uint32_t r_abs = rt * 16u + row_in_tile;

    const uint32_t xrow = (a.x_src_div > 1u) ? (m_idx / a.x_src_div) : m_idx;
    device const uint32_t* x_u32 = reinterpret_cast<device const uint32_t*>(
        reinterpret_cast<device const int8_t*>(a.x_i8_va) + uint64_t(xrow) * K);
    const float x_sc = reinterpret_cast<device const float*>(a.x_sc_va)[xrow];

    const bool is_soa = (desc->flags & HIX2_HI2V6_FLAG_SOA) != 0u;
    const bool apply_rs = (desc->flags & HIX2_HI2V6_FLAG_APPLY_RS) != 0u;
    const bool has_blk = (desc->blk_scale_va != 0ull) && (desc->blk_k > 0u);
    const bool no_cb3 = (desc->flags & HIX2_HI2V6_FLAG_HAS_CB3) == 0u;
    const uint32_t n_kt = K >> 4;
    device const uint32_t* codes = reinterpret_cast<device const uint32_t*>(desc->codes_va);
    device const float* rs_ptr = apply_rs ? reinterpret_cast<device const float*>(desc->row_scale_va) : nullptr;

    if (is_soa && !has_blk && desc->uniform_cid == 23) {
        const bool u4_ok = ((n_kt & 3u) == 0u) && ((reinterpret_cast<uint64_t>(codes) & 15ull) == 0ull);
        const uint64_t rt_base = uint64_t(rt) * 64ull * n_kt;
        const half h_half = half(0.5h);
        #pragma unroll
        for (uint32_t pass = 0u; pass < 2u; ++pass) {
            const uint32_t r_loc = pass * 8u + wave;
            const uint32_t out_r = rt * 16u + r_loc;
            if (out_r < R) {
                device const uint32_t* p0 = codes + rt_base + uint64_t(4u * r_loc + 0u) * n_kt;
                device const uint32_t* p1 = codes + rt_base + uint64_t(4u * r_loc + 1u) * n_kt;
                device const uint32_t* p2 = codes + rt_base + uint64_t(4u * r_loc + 2u) * n_kt;
                device const uint32_t* p3 = codes + rt_base + uint64_t(4u * r_loc + 3u) * n_kt;
                float acc = 0.0f;
                if (u4_ok) {
                    const uint32_t n_kt4 = n_kt >> 2;
                    device const uint4* q0_4 = reinterpret_cast<device const uint4*>(p0);
                    device const uint4* q1_4 = reinterpret_cast<device const uint4*>(p1);
                    device const uint4* q2_4 = reinterpret_cast<device const uint4*>(p2);
                    device const uint4* q3_4 = reinterpret_cast<device const uint4*>(p3);
                    for (uint32_t k4 = lane; k4 < n_kt4; k4 += 32u) {
                        const uint4 wv0 = q0_4[k4];
                        const uint4 wv1 = q1_4[k4];
                        const uint4 wv2 = q2_4[k4];
                        const uint4 wv3 = q3_4[k4];
                        const uint32_t kt0 = k4 * 4u;
                        const uint4 x0 = *reinterpret_cast<device const uint4*>(x_u32 + (kt0 + 0u) * 4u);
                        const uint4 x1 = *reinterpret_cast<device const uint4*>(x_u32 + (kt0 + 1u) * 4u);
                        const uint4 x2 = *reinterpret_cast<device const uint4*>(x_u32 + (kt0 + 2u) * 4u);
                        const uint4 x3 = *reinterpret_cast<device const uint4*>(x_u32 + (kt0 + 3u) * 4u);
                        acc += float(dot(half4(as_type<char4>(wv0.x)), half4(as_type<char4>(x0.x)) * h_half));
                        acc += float(dot(half4(as_type<char4>(wv1.x)), half4(as_type<char4>(x0.y)) * h_half));
                        acc += float(dot(half4(as_type<char4>(wv2.x)), half4(as_type<char4>(x0.z)) * h_half));
                        acc += float(dot(half4(as_type<char4>(wv3.x)), half4(as_type<char4>(x0.w)) * h_half));
                        acc += float(dot(half4(as_type<char4>(wv0.y)), half4(as_type<char4>(x1.x)) * h_half));
                        acc += float(dot(half4(as_type<char4>(wv1.y)), half4(as_type<char4>(x1.y)) * h_half));
                        acc += float(dot(half4(as_type<char4>(wv2.y)), half4(as_type<char4>(x1.z)) * h_half));
                        acc += float(dot(half4(as_type<char4>(wv3.y)), half4(as_type<char4>(x1.w)) * h_half));
                        acc += float(dot(half4(as_type<char4>(wv0.z)), half4(as_type<char4>(x2.x)) * h_half));
                        acc += float(dot(half4(as_type<char4>(wv1.z)), half4(as_type<char4>(x2.y)) * h_half));
                        acc += float(dot(half4(as_type<char4>(wv2.z)), half4(as_type<char4>(x2.z)) * h_half));
                        acc += float(dot(half4(as_type<char4>(wv3.z)), half4(as_type<char4>(x2.w)) * h_half));
                        acc += float(dot(half4(as_type<char4>(wv0.w)), half4(as_type<char4>(x3.x)) * h_half));
                        acc += float(dot(half4(as_type<char4>(wv1.w)), half4(as_type<char4>(x3.y)) * h_half));
                        acc += float(dot(half4(as_type<char4>(wv2.w)), half4(as_type<char4>(x3.z)) * h_half));
                        acc += float(dot(half4(as_type<char4>(wv3.w)), half4(as_type<char4>(x3.w)) * h_half));
                    }
                } else {
                    for (uint32_t kt = lane; kt < n_kt; kt += 32u) {
                        const uint4 xv = *reinterpret_cast<device const uint4*>(x_u32 + kt * 4u);
                        acc += float(dot(half4(as_type<char4>(p0[kt])), half4(as_type<char4>(xv.x)) * h_half));
                        acc += float(dot(half4(as_type<char4>(p1[kt])), half4(as_type<char4>(xv.y)) * h_half));
                        acc += float(dot(half4(as_type<char4>(p2[kt])), half4(as_type<char4>(xv.z)) * h_half));
                        acc += float(dot(half4(as_type<char4>(p3[kt])), half4(as_type<char4>(xv.w)) * h_half));
                    }
                }
                const float sum = simd_sum(acc);
                if (lane == 0u) {
                    const float rs = apply_rs ? rs_ptr[out_r] : 1.0f;
                    const float y = sum * (2.0f * x_sc * rs);
                    const uint64_t out_idx = uint64_t(m_idx) * a.out_stride + out_r;
                    if (a.out_f32 != 0u) reinterpret_cast<device float*>(a.out_va)[out_idx] = y;
                    else reinterpret_cast<device uint16_t*>(a.out_va)[out_idx] = hix2_f2h_bits(y);
                }
            }
        }
        return;
    }

    threadgroup uint8_t s_p3[128];
    threadgroup half4 s_x_h4[128];
    threadgroup float s_acc[8][16];
    hix2_v6_init_p3_lds(tid, s_p3);
    threadgroup_barrier(mem_flags::mem_threadgroup);

    float f_acc = 0.0f;

    if (is_soa && !has_blk && no_cb3) {
        const int cid = desc->uniform_cid;
        const uint32_t slot = (cid >= 0 && cid < 39) ? static_cast<uint32_t>(kHix2V6Dsv41Slot[cid]) : 255u;
        if (slot < 8u) {
            const uint32_t pk = kHix2V6Dsv41LaneLut[slot][lane];
            const uint32_t nw = desc->n_words;
            const uint64_t lane_off = uint64_t(rt) * nw * n_kt + uint64_t(lane) * n_kt;
            const bool ln_in = (lane < nw);
            const uint32_t sh0 = (pk >> 10) & 0x3Fu;
            const uint32_t sh1 = (pk >> 16) & 0x3Fu;
            const bool has_f = (pk & (1u << 30)) != 0u;
            const bool is_p3 = (pk & (1u << 31)) != 0u;
            const uint32_t fsb = (pk >> 27) & 0x7u;
            const uint32_t h = lane & 1u;
            const uint32_t k0 = kHix2V6U24K0[h ? 2u : 0u];
            const uint32_t k1 = kHix2V6U24K0[h ? 3u : 1u];
            const uint32_t dl = static_cast<uint32_t>(kHix2V6Dsv41Delta[slot]);
            const uint32_t wi_a = pk & 0x1Fu;
            const uint32_t wi_b = (pk >> 5) & 0x1Fu;
            const uint32_t wi_f = (pk >> 22) & 0x1Fu;

            for (uint32_t kt_base = 0u; kt_base < n_kt; kt_base += 32u) {
                const uint32_t c_tiles = min(32u, n_kt - kt_base);
                if (tid < c_tiles * 4u) {
                    s_x_h4[tid] = half4(as_type<char4>(x_u32[kt_base * 4u + tid])) * half(0.5h);
                }
                threadgroup_barrier(mem_flags::mem_threadgroup);

                if (kt_base + 32u <= n_kt) {
                    const uint32_t t0 = wave;
                    const uint32_t t1 = 8u + wave;
                    const uint32_t t2 = 16u + wave;
                    const uint32_t t3 = 24u + wave;
                    // Hoist all 4 global word loads concurrently before shuffles (4x MLP)
                    const uint32_t wl0 = ln_in ? codes[lane_off + kt_base + t0] : 0u;
                    const uint32_t wl1 = ln_in ? codes[lane_off + kt_base + t1] : 0u;
                    const uint32_t wl2 = ln_in ? codes[lane_off + kt_base + t2] : 0u;
                    const uint32_t wl3 = ln_in ? codes[lane_off + kt_base + t3] : 0u;

                    uint32_t wl[4] = { wl0, wl1, wl2, wl3 };
                    #pragma unroll
                    for (uint32_t pass = 0u; pass < 4u; ++pass) {
                        const uint32_t t = pass * 8u + wave;
                        const uint32_t w_lo = wl[pass];
                        const uint32_t wa = hix2_v6_shfl_u32(w_lo, wi_a);
                        const uint32_t wb = hix2_v6_shfl_u32(w_lo, wi_b);
                        const uint32_t x0 = ((sh0 >= 32u) ? (wa >> (sh0 - 32u)) : hix2_metal_alignbit(wa, wb, sh0)) & 0xFFFFFFu;
                        const uint32_t x1 = ((sh1 >= 32u) ? (wa >> (sh1 - 32u)) : hix2_metal_alignbit(wa, wb, sh1)) & 0xFFFFFFu;
                        uint32_t fw0 = 0u, fw1 = 0u;
                        if (has_f) {
                            const uint32_t f_raw = hix2_v6_shfl_u32(w_lo, wi_f);
                            fw0 = (f_raw >> fsb) & 0x01010101u;
                            fw1 = (f_raw >> (fsb + 1u)) & 0x01010101u;
                        }
                        const uint32_t q0 = is_p3 ? hix2_v6_decode_p3_f1_k_lds(x0, fw0, k0, dl, s_p3) : hix2_v6_decode_tri_f1_k(x0, fw0, k0, dl);
                        const uint32_t q1 = is_p3 ? hix2_v6_decode_p3_f1_k_lds(x1, fw1, k1, dl, s_p3) : hix2_v6_decode_tri_f1_k(x1, fw1, k1, dl);
                        const uint32_t xo = t * 4u + half_in_row * 2u;
                        f_acc += float(dot(half4(as_type<char4>(q0)), s_x_h4[xo + 0u])) +
                                 float(dot(half4(as_type<char4>(q1)), s_x_h4[xo + 1u]));
                    }
                } else {
                    for (uint32_t pass = 0u; pass < 4u; ++pass) {
                        const uint32_t t = pass * 8u + wave;
                        if (t < c_tiles) {
                            uint32_t q0 = 0u, q1 = 0u;
                            device const uint32_t* tp = codes + (uint64_t(rt) * nw) * n_kt + (kt_base + t);
                            hix2_v6_decode_tile_dsv41_w32_lds(tp, uint64_t(n_kt), cid, lane, s_p3, q0, q1);
                            const uint32_t xo = t * 4u + half_in_row * 2u;
                            f_acc += float(dot(half4(as_type<char4>(q0)), s_x_h4[xo + 0u])) +
                                     float(dot(half4(as_type<char4>(q1)), s_x_h4[xo + 1u]));
                        }
                    }
                }
                threadgroup_barrier(mem_flags::mem_threadgroup);
            }
            const float pair_sum = f_acc + simd_shuffle_xor(f_acc, 1u);
            if (half_in_row == 0u) s_acc[wave][row_in_tile] = pair_sum;
            threadgroup_barrier(mem_flags::mem_threadgroup);
            if (tid < 16u) {
                const uint32_t out_r = rt * 16u + tid;
                if (out_r < R) {
                    const float rs = apply_rs ? rs_ptr[out_r] : 1.0f;
                    float sum = 0.0f;
                    #pragma unroll
                    for (uint32_t w = 0u; w < 8u; ++w) sum += s_acc[w][tid];
                    const float y = sum * (2.0f * x_sc * rs);
                    const uint64_t out_idx = uint64_t(m_idx) * a.out_stride + out_r;
                    if (a.out_f32 != 0u) reinterpret_cast<device float*>(a.out_va)[out_idx] = y;
                    else reinterpret_cast<device uint16_t*>(a.out_va)[out_idx] = hix2_f2h_bits(y);
                }
            }
            return;
        }
    }

    device const uint32_t* tile_off = reinterpret_cast<device const uint32_t*>(desc->tile_off_va);
    device const uint8_t* tile_cid = reinterpret_cast<device const uint8_t*>(desc->tile_cid_va);
    device const uint16_t* blk_sc = reinterpret_cast<device const uint16_t*>(desc->blk_scale_va);
    const uint32_t tiles_per_blk = has_blk ? (desc->blk_k >> 4) : 1u;
    const uint32_t blk_shift = ctz(tiles_per_blk);
    const bool blk_pow2 = (tiles_per_blk & (tiles_per_blk - 1u)) == 0u;
    const uint32_t n_blk = has_blk ? (K / desc->blk_k) : 0u;

    for (uint32_t kt = wave; kt < n_kt; kt += 8u) {
        const uint2 x01 = *reinterpret_cast<device const uint2*>(x_u32 + kt * 4u + half_in_row * 2u);
        const half4 xh0 = half4(as_type<char4>(x01.x)) * half(0.5h);
        const half4 xh1 = half4(as_type<char4>(x01.y)) * half(0.5h);
        const uint32_t tile_idx = rt * n_kt + kt;
        const int cid = is_soa ? desc->uniform_cid : static_cast<int>(tile_cid[tile_idx]);
        device const uint32_t* tile_ptr = is_soa
            ? (codes + (uint64_t(rt) * desc->n_words) * n_kt + kt)
            : (codes + tile_off[tile_idx]);
        const uint64_t stride = is_soa ? uint64_t(n_kt) : 1ull;
        uint32_t q0 = 0u, q1 = 0u;
        hix2_v6_decode_tile_dsv41_w32_lds(tile_ptr, stride, cid, lane, s_p3, q0, q1);
        const float d = float(dot(half4(as_type<char4>(q0)), xh0)) +
                        float(dot(half4(as_type<char4>(q1)), xh1));
        if (has_blk) {
            const uint32_t blk_idx = blk_pow2 ? (kt >> blk_shift) : (kt / tiles_per_blk);
            const float bs = hix2_h_bits2f(blk_sc[uint64_t(r_abs) * n_blk + blk_idx]);
            f_acc = fma(d, bs, f_acc);
        } else {
            f_acc += d;
        }
    }

    const float pair_sum = f_acc + simd_shuffle_xor(f_acc, 1u);
    if (half_in_row == 0u) s_acc[wave][row_in_tile] = pair_sum;
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (tid < 16u) {
        const uint32_t out_r = rt * 16u + tid;
        if (out_r < R) {
            const float rs = apply_rs ? rs_ptr[out_r] : 1.0f;
            float sum = 0.0f;
            #pragma unroll
            for (uint32_t w = 0u; w < 8u; ++w) sum += s_acc[w][tid];
            const float y = sum * (2.0f * x_sc * rs);
            const uint64_t out_idx = uint64_t(m_idx) * a.out_stride + out_r;
            if (a.out_f32 != 0u) reinterpret_cast<device float*>(a.out_va)[out_idx] = y;
            else reinterpret_cast<device uint16_t*>(a.out_va)[out_idx] = hix2_f2h_bits(y);
        }
    }
}

// DSV41-specialized 8-SIMDgroup decode GEMV (256t): zero-LDS uint4 plain8 fast-path + half4 dot() zero-inner-barrier HI2.
// Grid: (ceil(R/16), m_tokens, 1), Block: (256, 1, 1)
kernel void hix2_v6_gemv_a8_dsv41_sk8_h4(
    constant Hix2V5GemvA8Args& a [[buffer(0)]],
    uint3 gid [[threadgroup_position_in_grid]],
    uint3 lid [[thread_position_in_threadgroup]]) {
    const uint32_t rt = gid.x;
    const uint32_t m_idx = gid.y;
    if (m_idx >= a.m_tokens) return;

    uint32_t eid = 0u;
    if (a.router_ids_va != 0ull) {
        const uint32_t raw_eid = reinterpret_cast<device const uint32_t*>(a.router_ids_va)[m_idx];
        if (raw_eid == HIX2_MOE_SKIP_EID) return;
        eid = raw_eid % a.expert_mod;
    } else if (a.expert_mod > 1u) {
        eid = m_idx % a.expert_mod;
    }

    device const Hix2Hi2V6Desc* desc = &reinterpret_cast<device const Hix2Hi2V6Desc*>(a.desc_va)[eid];
    const uint32_t R = desc->r_total;
    const uint32_t K = desc->k_cols;
    if (rt * 16u >= R) return;

    const uint32_t tid = lid.x;
    const uint32_t wave = tid >> 5;
    const uint32_t lane = tid & 31u;
    const uint32_t row_in_tile = lane >> 1;
    const uint32_t half_in_row = lane & 1u;
    const uint32_t r_abs = rt * 16u + row_in_tile;

    const uint32_t xrow = (a.x_src_div > 1u) ? (m_idx / a.x_src_div) : m_idx;
    device const uint32_t* x_u32 = reinterpret_cast<device const uint32_t*>(
        reinterpret_cast<device const int8_t*>(a.x_i8_va) + uint64_t(xrow) * K);
    const float x_sc = reinterpret_cast<device const float*>(a.x_sc_va)[xrow];

    const bool is_soa = (desc->flags & HIX2_HI2V6_FLAG_SOA) != 0u;
    const bool apply_rs = (desc->flags & HIX2_HI2V6_FLAG_APPLY_RS) != 0u;
    const bool has_blk = (desc->blk_scale_va != 0ull) && (desc->blk_k > 0u);
    const uint32_t n_kt = K >> 4;
    const uint32_t tiles_per_blk = has_blk ? (desc->blk_k >> 4) : 1u;
    const uint32_t blk_shift = ctz(tiles_per_blk);
    const bool blk_pow2 = (tiles_per_blk & (tiles_per_blk - 1u)) == 0u;
    const uint32_t n_blk = has_blk ? (K / desc->blk_k) : 0u;

    device const uint32_t* codes = reinterpret_cast<device const uint32_t*>(desc->codes_va);
    device const uint32_t* tile_off = reinterpret_cast<device const uint32_t*>(desc->tile_off_va);
    device const uint8_t* tile_cid = reinterpret_cast<device const uint8_t*>(desc->tile_cid_va);
    device const uint16_t* blk_sc = reinterpret_cast<device const uint16_t*>(desc->blk_scale_va);

    // Zero-LDS, zero-barrier coalesced plain8 path (8 waves -> 2 passes of 8 rows).
    if (is_soa && !has_blk && desc->uniform_cid == 23) {
        const bool u4_ok = ((n_kt & 3u) == 0u) && ((reinterpret_cast<uint64_t>(codes) & 15ull) == 0ull);
        const uint64_t rt_base = uint64_t(rt) * 64ull * n_kt;
        const half h_half = half(0.5h);
        device const float* rs_ptr = apply_rs ? reinterpret_cast<device const float*>(desc->row_scale_va) : nullptr;
        #pragma unroll
        for (uint32_t pass = 0u; pass < 2u; ++pass) {
            const uint32_t r_loc = pass * 8u + wave;
            const uint32_t out_r = rt * 16u + r_loc;
            if (out_r < R) {
                device const uint32_t* p0 = codes + rt_base + uint64_t(4u * r_loc + 0u) * n_kt;
                device const uint32_t* p1 = codes + rt_base + uint64_t(4u * r_loc + 1u) * n_kt;
                device const uint32_t* p2 = codes + rt_base + uint64_t(4u * r_loc + 2u) * n_kt;
                device const uint32_t* p3 = codes + rt_base + uint64_t(4u * r_loc + 3u) * n_kt;
                float acc = 0.0f;
                if (u4_ok) {
                    const uint32_t n_kt4 = n_kt >> 2;
                    device const uint4* q0_4 = reinterpret_cast<device const uint4*>(p0);
                    device const uint4* q1_4 = reinterpret_cast<device const uint4*>(p1);
                    device const uint4* q2_4 = reinterpret_cast<device const uint4*>(p2);
                    device const uint4* q3_4 = reinterpret_cast<device const uint4*>(p3);
                    for (uint32_t k4 = lane; k4 < n_kt4; k4 += 32u) {
                        const uint4 wv0 = q0_4[k4];
                        const uint4 wv1 = q1_4[k4];
                        const uint4 wv2 = q2_4[k4];
                        const uint4 wv3 = q3_4[k4];
                        const uint32_t kt0 = k4 * 4u;
                        const uint4 x0 = *reinterpret_cast<device const uint4*>(x_u32 + (kt0 + 0u) * 4u);
                        const uint4 x1 = *reinterpret_cast<device const uint4*>(x_u32 + (kt0 + 1u) * 4u);
                        const uint4 x2 = *reinterpret_cast<device const uint4*>(x_u32 + (kt0 + 2u) * 4u);
                        const uint4 x3 = *reinterpret_cast<device const uint4*>(x_u32 + (kt0 + 3u) * 4u);
                        acc += float(dot(half4(as_type<char4>(wv0.x)), half4(as_type<char4>(x0.x)) * h_half));
                        acc += float(dot(half4(as_type<char4>(wv1.x)), half4(as_type<char4>(x0.y)) * h_half));
                        acc += float(dot(half4(as_type<char4>(wv2.x)), half4(as_type<char4>(x0.z)) * h_half));
                        acc += float(dot(half4(as_type<char4>(wv3.x)), half4(as_type<char4>(x0.w)) * h_half));
                        acc += float(dot(half4(as_type<char4>(wv0.y)), half4(as_type<char4>(x1.x)) * h_half));
                        acc += float(dot(half4(as_type<char4>(wv1.y)), half4(as_type<char4>(x1.y)) * h_half));
                        acc += float(dot(half4(as_type<char4>(wv2.y)), half4(as_type<char4>(x1.z)) * h_half));
                        acc += float(dot(half4(as_type<char4>(wv3.y)), half4(as_type<char4>(x1.w)) * h_half));
                        acc += float(dot(half4(as_type<char4>(wv0.z)), half4(as_type<char4>(x2.x)) * h_half));
                        acc += float(dot(half4(as_type<char4>(wv1.z)), half4(as_type<char4>(x2.y)) * h_half));
                        acc += float(dot(half4(as_type<char4>(wv2.z)), half4(as_type<char4>(x2.z)) * h_half));
                        acc += float(dot(half4(as_type<char4>(wv3.z)), half4(as_type<char4>(x2.w)) * h_half));
                        acc += float(dot(half4(as_type<char4>(wv0.w)), half4(as_type<char4>(x3.x)) * h_half));
                        acc += float(dot(half4(as_type<char4>(wv1.w)), half4(as_type<char4>(x3.y)) * h_half));
                        acc += float(dot(half4(as_type<char4>(wv2.w)), half4(as_type<char4>(x3.z)) * h_half));
                        acc += float(dot(half4(as_type<char4>(wv3.w)), half4(as_type<char4>(x3.w)) * h_half));
                    }
                } else {
                    for (uint32_t kt = lane; kt < n_kt; kt += 32u) {
                        const uint4 xv = *reinterpret_cast<device const uint4*>(x_u32 + kt * 4u);
                        acc += float(dot(half4(as_type<char4>(p0[kt])), half4(as_type<char4>(xv.x)) * h_half));
                        acc += float(dot(half4(as_type<char4>(p1[kt])), half4(as_type<char4>(xv.y)) * h_half));
                        acc += float(dot(half4(as_type<char4>(p2[kt])), half4(as_type<char4>(xv.z)) * h_half));
                        acc += float(dot(half4(as_type<char4>(p3[kt])), half4(as_type<char4>(xv.w)) * h_half));
                    }
                }
                const float sum = simd_sum(acc);
                if (lane == 0u) {
                    const float rs = apply_rs ? rs_ptr[out_r] : 1.0f;
                    const float y = sum * (2.0f * x_sc * rs);
                    const uint64_t out_idx = uint64_t(m_idx) * a.out_stride + out_r;
                    if (a.out_f32 != 0u) reinterpret_cast<device float*>(a.out_va)[out_idx] = y;
                    else reinterpret_cast<device uint16_t*>(a.out_va)[out_idx] = hix2_f2h_bits(y);
                }
            }
        }
        return;
    }

    threadgroup uint8_t s_p3[128];
    threadgroup float s_acc[8][16];
    hix2_v6_init_p3_lds(tid, s_p3);
    threadgroup_barrier(mem_flags::mem_threadgroup);

    float f_acc = 0.0f;

    for (uint32_t kt = wave; kt < n_kt; kt += 8u) {
        const uint2 x01 = *reinterpret_cast<device const uint2*>(x_u32 + kt * 4u + half_in_row * 2u);
        const half4 xh0 = half4(as_type<char4>(x01.x)) * half(0.5h);
        const half4 xh1 = half4(as_type<char4>(x01.y)) * half(0.5h);
        const uint32_t tile_idx = rt * n_kt + kt;
        const int cid = is_soa ? desc->uniform_cid : static_cast<int>(tile_cid[tile_idx]);
        device const uint32_t* tile_ptr = is_soa
            ? (codes + (uint64_t(rt) * desc->n_words) * n_kt + kt)
            : (codes + tile_off[tile_idx]);
        const uint64_t stride = is_soa ? uint64_t(n_kt) : 1ull;

        uint32_t q0 = 0u, q1 = 0u;
        hix2_v6_decode_tile_dsv41_w32_lds(tile_ptr, stride, cid, lane, s_p3, q0, q1);
        const float d = float(dot(half4(as_type<char4>(q0)), xh0)) +
                        float(dot(half4(as_type<char4>(q1)), xh1));
        if (has_blk) {
            const uint32_t blk_idx = blk_pow2 ? (kt >> blk_shift) : (kt / tiles_per_blk);
            const float bs = hix2_h_bits2f(blk_sc[uint64_t(r_abs) * n_blk + blk_idx]);
            f_acc = fma(d, bs, f_acc);
        } else {
            f_acc += d;
        }
    }

    const float pair_sum = f_acc + simd_shuffle_xor(f_acc, 1u);
    if (half_in_row == 0u) s_acc[wave][row_in_tile] = pair_sum;
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (tid < 16u) {
        const uint32_t out_r = rt * 16u + tid;
        if (out_r < R) {
            const float rs = apply_rs ? reinterpret_cast<device const float*>(desc->row_scale_va)[out_r] : 1.0f;
            float sum = 0.0f;
            #pragma unroll
            for (uint32_t w = 0u; w < 8u; ++w) sum += s_acc[w][tid];
            const float y = sum * (2.0f * x_sc * rs);
            const uint64_t out_idx = uint64_t(m_idx) * a.out_stride + out_r;
            if (a.out_f32 != 0u) reinterpret_cast<device float*>(a.out_va)[out_idx] = y;
            else reinterpret_cast<device uint16_t*>(a.out_va)[out_idx] = hix2_f2h_bits(y);
        }
    }
}

// DSV41-specialized 8-SIMDgroup multi-tile (2x rt per TG) compact decode GEMV (Grid: (ceil(R/32), m, 1), Block: (256, 1, 1))
kernel void hix2_v6_gemv_a8_dsv41_sk8_r2(
    constant Hix2V5GemvA8Args& a [[buffer(0)]],
    uint3 gid [[threadgroup_position_in_grid]],
    uint3 lid [[thread_position_in_threadgroup]]) {
    const uint32_t rt0 = gid.x * 2u;
    const uint32_t m_idx = gid.y;
    if (m_idx >= a.m_tokens) return;

    uint32_t eid = 0u;
    if (a.router_ids_va != 0ull) {
        const uint32_t raw_eid = reinterpret_cast<device const uint32_t*>(a.router_ids_va)[m_idx];
        if (raw_eid == HIX2_MOE_SKIP_EID) return;
        eid = raw_eid % a.expert_mod;
    } else if (a.expert_mod > 1u) {
        eid = m_idx % a.expert_mod;
    }

    device const Hix2Hi2V6Desc* desc = &reinterpret_cast<device const Hix2Hi2V6Desc*>(a.desc_va)[eid];
    const uint32_t R = desc->r_total;
    const uint32_t K = desc->k_cols;
    if (rt0 * 16u >= R) return;
    const bool has_r1 = ((rt0 + 1u) * 16u < R);

    const uint32_t tid = lid.x;
    const uint32_t wave = tid >> 5;
    const uint32_t lane = tid & 31u;
    const uint32_t row_in_tile = lane >> 1;
    const uint32_t half_in_row = lane & 1u;

    const uint32_t xrow = (a.x_src_div > 1u) ? (m_idx / a.x_src_div) : m_idx;
    device const uint32_t* x_u32 = reinterpret_cast<device const uint32_t*>(
        reinterpret_cast<device const int8_t*>(a.x_i8_va) + uint64_t(xrow) * K);
    const float x_sc = reinterpret_cast<device const float*>(a.x_sc_va)[xrow];

    const bool is_soa = (desc->flags & HIX2_HI2V6_FLAG_SOA) != 0u;
    const bool apply_rs = (desc->flags & HIX2_HI2V6_FLAG_APPLY_RS) != 0u;
    const bool has_blk = (desc->blk_scale_va != 0ull) && (desc->blk_k > 0u);
    const uint32_t n_kt = K >> 4;
    const uint32_t tiles_per_blk = has_blk ? (desc->blk_k >> 4) : 0u;
    const uint32_t n_blk = has_blk ? (K / desc->blk_k) : 0u;

    device const uint32_t* codes = reinterpret_cast<device const uint32_t*>(desc->codes_va);
    device const uint32_t* tile_off = reinterpret_cast<device const uint32_t*>(desc->tile_off_va);
    device const uint8_t* tile_cid = reinterpret_cast<device const uint8_t*>(desc->tile_cid_va);
    device const uint16_t* blk_sc = reinterpret_cast<device const uint16_t*>(desc->blk_scale_va);

    threadgroup float s_acc[8][32];
    float f_acc0 = 0.0f, f_acc1 = 0.0f;
    int32_t blk_acc0 = 0, blk_acc1 = 0;

    for (uint32_t kt = wave; kt < n_kt; kt += 8u) {
        const uint2 x01 = *reinterpret_cast<device const uint2*>(x_u32 + kt * 4u + half_in_row * 2u);
        {
            const uint32_t tile_idx = rt0 * n_kt + kt;
            const int cid = is_soa ? desc->uniform_cid : static_cast<int>(tile_cid[tile_idx]);
            device const uint32_t* tile_ptr = is_soa
                ? (codes + (uint64_t(rt0) * desc->n_words) * n_kt + kt)
                : (codes + tile_off[tile_idx]);
            const uint64_t stride = is_soa ? uint64_t(n_kt) : 1ull;
            uint32_t q0 = 0u, q1 = 0u;
            hix2_v6_decode_tile_dsv41_w32(desc, tile_ptr, stride, cid, lane, q0, q1);
            int32_t d = hix2_dot_i8x4(q0, x01.x, 0);
            d = hix2_dot_i8x4(q1, x01.y, d);
            if (has_blk) {
                const float bs = hix2_h_bits2f(blk_sc[uint64_t(rt0 * 16u + row_in_tile) * n_blk + (kt / tiles_per_blk)]);
                f_acc0 = fma(float(d), bs, f_acc0);
            } else {
                blk_acc0 += d;
            }
        }
        if (has_r1) {
            const uint32_t rt1 = rt0 + 1u;
            const uint32_t tile_idx = rt1 * n_kt + kt;
            const int cid = is_soa ? desc->uniform_cid : static_cast<int>(tile_cid[tile_idx]);
            device const uint32_t* tile_ptr = is_soa
                ? (codes + (uint64_t(rt1) * desc->n_words) * n_kt + kt)
                : (codes + tile_off[tile_idx]);
            const uint64_t stride = is_soa ? uint64_t(n_kt) : 1ull;
            uint32_t q0 = 0u, q1 = 0u;
            hix2_v6_decode_tile_dsv41_w32(desc, tile_ptr, stride, cid, lane, q0, q1);
            int32_t d = hix2_dot_i8x4(q0, x01.x, 0);
            d = hix2_dot_i8x4(q1, x01.y, d);
            if (has_blk) {
                const float bs = hix2_h_bits2f(blk_sc[uint64_t(rt1 * 16u + row_in_tile) * n_blk + (kt / tiles_per_blk)]);
                f_acc1 = fma(float(d), bs, f_acc1);
            } else {
                blk_acc1 += d;
            }
        }
    }

    const float wv0 = has_blk ? f_acc0 : float(blk_acc0);
    const float ps0 = wv0 + simd_shuffle_xor(wv0, 1u);
    if (half_in_row == 0u) s_acc[wave][row_in_tile] = ps0;
    if (has_r1) {
        const float wv1 = has_blk ? f_acc1 : float(blk_acc1);
        const float ps1 = wv1 + simd_shuffle_xor(wv1, 1u);
        if (half_in_row == 0u) s_acc[wave][16u + row_in_tile] = ps1;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (tid < 32u) {
        const uint32_t out_r = rt0 * 16u + tid;
        if (out_r < R) {
            const float rs = apply_rs ? reinterpret_cast<device const float*>(desc->row_scale_va)[out_r] : 1.0f;
            float sum = 0.0f;
            #pragma unroll
            for (uint32_t w = 0u; w < 8u; ++w) sum += s_acc[w][tid];
            const float y = sum * x_sc * rs;
            const uint64_t out_idx = uint64_t(m_idx) * a.out_stride + out_r;
            if (a.out_f32 != 0u) reinterpret_cast<device float*>(a.out_va)[out_idx] = y;
            else reinterpret_cast<device uint16_t*>(a.out_va)[out_idx] = hix2_f2h_bits(y);
        }
    }
}

kernel void hix2_v6_gemv_a8_dsv41_lds_u4_c32_h4(
    constant Hix2V5GemvA8Args& a [[buffer(0)]],
    uint3 gid [[threadgroup_position_in_grid]],
    uint3 lid [[thread_position_in_threadgroup]]) {
    const uint32_t rt = gid.x; const uint32_t m_idx = gid.y;
    if (m_idx >= a.m_tokens) return;
    uint32_t eid = 0u;
    if (a.router_ids_va != 0ull) {
        const uint32_t raw_eid = reinterpret_cast<device const uint32_t*>(a.router_ids_va)[m_idx];
        if (raw_eid == HIX2_MOE_SKIP_EID) return;
        eid = raw_eid % a.expert_mod;
    } else if (a.expert_mod > 1u) { eid = m_idx % a.expert_mod; }
    device const Hix2Hi2V6Desc* desc = &reinterpret_cast<device const Hix2Hi2V6Desc*>(a.desc_va)[eid];
    const uint32_t R = desc->r_total; const uint32_t K = desc->k_cols;
    if (rt * 16u >= R) return;
    const uint32_t tid = lid.x; const uint32_t wave = tid >> 5; const uint32_t lane = tid & 31u;
    const uint32_t row_in_tile = lane >> 1; const uint32_t half_in_row = lane & 1u;
    const uint32_t xrow = (a.x_src_div > 1u) ? (m_idx / a.x_src_div) : m_idx;
    device const uint32_t* x_u32 = reinterpret_cast<device const uint32_t*>(reinterpret_cast<device const int8_t*>(a.x_i8_va) + uint64_t(xrow) * K);
    const float x_sc = reinterpret_cast<device const float*>(a.x_sc_va)[xrow];
    const bool is_soa = (desc->flags & HIX2_HI2V6_FLAG_SOA) != 0u;
    const bool apply_rs = (desc->flags & HIX2_HI2V6_FLAG_APPLY_RS) != 0u;
    const bool has_blk = (desc->blk_scale_va != 0ull) && (desc->blk_k > 0u);
    const uint32_t n_kt = K >> 4;
    const uint32_t tiles_per_blk = has_blk ? (desc->blk_k >> 4) : 1u;
    const uint32_t blk_shift = ctz(tiles_per_blk);
    const bool blk_pow2 = (tiles_per_blk & (tiles_per_blk - 1u)) == 0u;
    const uint32_t n_blk = has_blk ? (K / desc->blk_k) : 0u;
    device const uint32_t* codes = reinterpret_cast<device const uint32_t*>(desc->codes_va);
    device const uint32_t* tile_off = reinterpret_cast<device const uint32_t*>(desc->tile_off_va);
    device const uint8_t* tile_cid = reinterpret_cast<device const uint8_t*>(desc->tile_cid_va);
    device const uint16_t* blk_sc = reinterpret_cast<device const uint16_t*>(desc->blk_scale_va);
    threadgroup uint8_t s_p3[128];
    threadgroup uint4 s_codes4[516];
    threadgroup uint32_t s_off[33];
    threadgroup uint8_t s_cid[32];
    threadgroup half4 s_x_h4[128];
    threadgroup float s_blk[16][32];
    threadgroup float s_acc[8][16];
    threadgroup uint32_t* s_codes = reinterpret_cast<threadgroup uint32_t*>(s_codes4);
    hix2_v6_init_p3_lds(tid, s_p3);
    float f_acc = 0.0f;
    for (uint32_t kt_base = 0u; kt_base < n_kt; kt_base += 32u) {
        const uint32_t c_tiles = min(32u, n_kt - kt_base);
        const uint32_t tidx0 = rt * n_kt + kt_base;
        if (!is_soa) {
            if (tid <= c_tiles) s_off[tid] = tile_off[tidx0 + tid];
            if (tid < c_tiles) s_cid[tid] = tile_cid[tidx0 + tid];
        }
        if (tid < c_tiles * 4u) s_x_h4[tid] = half4(as_type<char4>(x_u32[kt_base * 4u + tid])) * half(0.5h);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        uint32_t w_base = 0u;
        uint32_t align_pre = 0u;
        if (!is_soa) {
            w_base = s_off[0];
            align_pre = w_base & 3u;
            const uint32_t n_u4 = (align_pre + (s_off[c_tiles] - w_base) + 3u) >> 2;
            device const uint4* c4 = reinterpret_cast<device const uint4*>(codes + (w_base & ~3u));
            for (uint32_t i4 = tid; i4 < n_u4; i4 += 256u) {
                s_codes4[i4] = c4[i4];
            }
        }
        if (has_blk) {
            const uint32_t b0 = blk_pow2 ? (kt_base >> blk_shift) : (kt_base / tiles_per_blk);
            const uint32_t b_cnt = min(32u, n_blk - b0);
            const uint32_t row_l = tid & 15u;
            const uint32_t bl = tid >> 4;
            if (bl < b_cnt && (rt * 16u + row_l) < R) {
                s_blk[row_l][bl] = hix2_h_bits2f(blk_sc[uint64_t(rt * 16u + row_l) * n_blk + b0 + bl]);
            }
            if (bl + 16u < b_cnt && (rt * 16u + row_l) < R) {
                s_blk[row_l][bl + 16u] = hix2_h_bits2f(blk_sc[uint64_t(rt * 16u + row_l) * n_blk + b0 + bl + 16u]);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        const uint32_t b0 = has_blk ? (blk_pow2 ? (kt_base >> blk_shift) : (kt_base / tiles_per_blk)) : 0u;
        #pragma unroll
        for (uint32_t pass = 0u; pass < 4u; ++pass) {
            const uint32_t t = pass * 8u + wave;
            if (t < c_tiles) {
                uint32_t q0 = 0u, q1 = 0u;
                if (is_soa) {
                    device const uint32_t* tp = codes + (uint64_t(rt) * desc->n_words) * n_kt + (kt_base + t);
                    hix2_v6_decode_tile_dsv41_w32_lds(tp, uint64_t(n_kt), desc->uniform_cid, lane, s_p3, q0, q1);
                } else {
                    const uint32_t rel = s_off[t] - w_base + align_pre;
                    hix2_v6_decode_tile_dsv41_lds_chunk(s_codes + rel, static_cast<int>(s_cid[t]), lane, s_p3, q0, q1);
                }
                const uint32_t xo = t * 4u + half_in_row * 2u;
                const float d = float(dot(half4(as_type<char4>(q0)), s_x_h4[xo + 0u])) +
                                float(dot(half4(as_type<char4>(q1)), s_x_h4[xo + 1u]));
                if (has_blk) {
                    const uint32_t blk_rel = (blk_pow2 ? ((kt_base + t) >> blk_shift) : ((kt_base + t) / tiles_per_blk)) - b0;
                    f_acc = fma(d, s_blk[row_in_tile][blk_rel], f_acc);
                } else { f_acc += d; }
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    const float pair_sum = f_acc + simd_shuffle_xor(f_acc, 1u);
    if (half_in_row == 0u) s_acc[wave][row_in_tile] = pair_sum;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid < 16u && (rt * 16u + tid) < R) {
        const uint32_t out_r = rt * 16u + tid;
        const float rs = apply_rs ? reinterpret_cast<device const float*>(desc->row_scale_va)[out_r] : 1.0f;
        float sum = 0.0f; for (uint32_t w = 0u; w < 8u; ++w) sum += s_acc[w][tid];
        const float y = sum * (2.0f * x_sc * rs);
        const uint64_t out_idx = uint64_t(m_idx) * a.out_stride + out_r;
        if (a.out_f32 != 0u) reinterpret_cast<device float*>(a.out_va)[out_idx] = y;
        else reinterpret_cast<device uint16_t*>(a.out_va)[out_idx] = hix2_f2h_bits(y);
    }
}

// Bucketed DSV41 decode/verify GEMV sharing coalesced uint4 slab loads & half4 dot across <=4 active routes/expert.
// Grid: (ceil(R/16), max_active_u, 1), Block: (128, 1, 1)
kernel void hix2_v6_gemv_a8_dsv41_bucketed_lds_u4(
    constant Hix2V6BucketGemvArgs& a [[buffer(0)]],
    uint3 gid [[threadgroup_position_in_grid]],
    uint3 lid [[thread_position_in_threadgroup]]) {
    const uint32_t rt = gid.x;
    const uint32_t u = gid.y;
    if (u >= a.max_active_u) return;

    device const uint32_t* act_offs = reinterpret_cast<device const uint32_t*>(a.active_offs_va);
    const uint32_t start = act_offs[u * 2u + 0u];
    const uint32_t cnt = act_offs[u * 2u + 1u];
    if (cnt == 0u) return;

    const uint32_t eid = reinterpret_cast<device const uint32_t*>(a.active_eids_va)[u] % a.expert_mod;
    device const Hix2Hi2V6Desc* desc = &reinterpret_cast<device const Hix2Hi2V6Desc*>(a.desc_va)[eid];
    const uint32_t R = desc->r_total;
    const uint32_t K = desc->k_cols;
    if (rt * 16u >= R) return;

    const uint32_t tid = lid.x; const uint32_t wave = tid >> 5; const uint32_t lane = tid & 31u;
    const uint32_t row_in_tile = lane >> 1; const uint32_t half_in_row = lane & 1u;
    const bool is_soa = (desc->flags & HIX2_HI2V6_FLAG_SOA) != 0u;
    const bool apply_rs = (desc->flags & HIX2_HI2V6_FLAG_APPLY_RS) != 0u;
    const bool has_blk = (desc->blk_scale_va != 0ull) && (desc->blk_k > 0u);
    const uint32_t n_kt = K >> 4;
    const uint32_t tiles_per_blk = has_blk ? (desc->blk_k >> 4) : 1u;
    const uint32_t blk_shift = ctz(tiles_per_blk);
    const bool blk_pow2 = (tiles_per_blk & (tiles_per_blk - 1u)) == 0u;
    const uint32_t n_blk = has_blk ? (K / desc->blk_k) : 0u;
    device const uint32_t* codes = reinterpret_cast<device const uint32_t*>(desc->codes_va);
    device const uint32_t* tile_off = reinterpret_cast<device const uint32_t*>(desc->tile_off_va);
    device const uint8_t* tile_cid = reinterpret_cast<device const uint8_t*>(desc->tile_cid_va);
    device const uint16_t* blk_sc = reinterpret_cast<device const uint16_t*>(desc->blk_scale_va);
    device const uint32_t* sorted_pairs = reinterpret_cast<device const uint32_t*>(a.sorted_pairs_va);
    device const int8_t* x_i8_base = reinterpret_cast<device const int8_t*>(a.x_i8_va);
    device const float* x_scs = reinterpret_cast<device const float*>(a.x_sc_va);

    threadgroup uint8_t s_p3[128];
    threadgroup uint4 s_codes4[516];
    threadgroup uint32_t s_off[33];
    threadgroup uint8_t s_cid[32];
    threadgroup half4 s_x_h4[4][128];
    threadgroup float s_blk[16][32];
    threadgroup uint32_t s_pair[4];
    threadgroup uint32_t s_xrow[4];
    threadgroup float s_xsc[4];
    threadgroup float s_acc[4][16];
    threadgroup uint32_t* s_codes = reinterpret_cast<threadgroup uint32_t*>(s_codes4);
    hix2_v6_init_p3_lds(tid, s_p3);

    for (uint32_t m_b = 0u; m_b < cnt; m_b += 4u) {
        const uint32_t cm = min(4u, cnt - m_b);
        if (tid < cm) {
            const uint32_t p = sorted_pairs[start + m_b + tid];
            const uint32_t xrow = (a.x_src_div > 1u) ? (p / a.x_src_div) : p;
            s_pair[tid] = p;
            s_xrow[tid] = xrow;
            s_xsc[tid] = x_scs[xrow];
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        float f_acc0 = 0.0f, f_acc1 = 0.0f, f_acc2 = 0.0f, f_acc3 = 0.0f;
        for (uint32_t kt_base = 0u; kt_base < n_kt; kt_base += 32u) {
            const uint32_t c_tiles = min(32u, n_kt - kt_base);
            const uint32_t tidx0 = rt * n_kt + kt_base;
            if (!is_soa) {
                if (tid <= c_tiles) s_off[tid] = tile_off[tidx0 + tid];
                if (tid < c_tiles) s_cid[tid] = tile_cid[tidx0 + tid];
            }
            const uint32_t x_w = c_tiles * 4u;
            for (uint32_t ml = 0u; ml < cm; ++ml) {
                device const uint32_t* xr = reinterpret_cast<device const uint32_t*>(x_i8_base + uint64_t(s_xrow[ml]) * K);
                if (tid < x_w) s_x_h4[ml][tid] = half4(as_type<char4>(xr[kt_base * 4u + tid])) * half(0.5h);
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            uint32_t w_base = 0u;
            uint32_t align_pre = 0u;
            if (!is_soa) {
                w_base = s_off[0];
                align_pre = w_base & 3u;
                const uint32_t n_u4 = (align_pre + (s_off[c_tiles] - w_base) + 3u) >> 2;
                device const uint4* c4 = reinterpret_cast<device const uint4*>(codes + (w_base & ~3u));
                for (uint32_t i4 = tid; i4 < n_u4; i4 += 128u) s_codes4[i4] = c4[i4];
            }
            if (has_blk) {
                const uint32_t b0 = blk_pow2 ? (kt_base >> blk_shift) : (kt_base / tiles_per_blk);
                const uint32_t b_cnt = min(32u, n_blk - b0);
                const uint32_t row_l = tid & 15u;
                const uint32_t bl = tid >> 4;
                for (uint32_t b_off = bl; b_off < b_cnt; b_off += 8u) {
                    if ((rt * 16u + row_l) < R) {
                        s_blk[row_l][b_off] = hix2_h_bits2f(blk_sc[uint64_t(rt * 16u + row_l) * n_blk + b0 + b_off]);
                    }
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            const uint32_t b0 = has_blk ? (blk_pow2 ? (kt_base >> blk_shift) : (kt_base / tiles_per_blk)) : 0u;
            #pragma unroll
            for (uint32_t pass = 0u; pass < 8u; ++pass) {
                const uint32_t t = pass * 4u + wave;
                if (t < c_tiles) {
                    uint32_t q0 = 0u, q1 = 0u;
                    if (is_soa) {
                        device const uint32_t* tp = codes + (uint64_t(rt) * desc->n_words) * n_kt + (kt_base + t);
                        hix2_v6_decode_tile_dsv41_w32_lds(tp, uint64_t(n_kt), desc->uniform_cid, lane, s_p3, q0, q1);
                    } else {
                        const uint32_t rel = s_off[t] - w_base + align_pre;
                        hix2_v6_decode_tile_dsv41_lds_chunk(s_codes + rel, static_cast<int>(s_cid[t]), lane, s_p3, q0, q1);
                    }
                    const half4 hq0 = half4(as_type<char4>(q0));
                    const half4 hq1 = half4(as_type<char4>(q1));
                    const uint32_t xoff = t * 4u + half_in_row * 2u;
                    const float bs = has_blk ? s_blk[row_in_tile][(blk_pow2 ? ((kt_base + t) >> blk_shift) : ((kt_base + t) / tiles_per_blk)) - b0] : 1.0f;
                    f_acc0 = fma(float(dot(hq0, s_x_h4[0][xoff])) + float(dot(hq1, s_x_h4[0][xoff + 1u])), bs, f_acc0);
                    if (cm > 1u) f_acc1 = fma(float(dot(hq0, s_x_h4[1][xoff])) + float(dot(hq1, s_x_h4[1][xoff + 1u])), bs, f_acc1);
                    if (cm > 2u) f_acc2 = fma(float(dot(hq0, s_x_h4[2][xoff])) + float(dot(hq1, s_x_h4[2][xoff + 1u])), bs, f_acc2);
                    if (cm > 3u) f_acc3 = fma(float(dot(hq0, s_x_h4[3][xoff])) + float(dot(hq1, s_x_h4[3][xoff + 1u])), bs, f_acc3);
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
        const float rs = (tid < 16u && (rt * 16u + tid) < R && apply_rs)
            ? reinterpret_cast<device const float*>(desc->row_scale_va)[rt * 16u + tid] : 1.0f;
        for (uint32_t ml = 0u; ml < cm; ++ml) {
            const float fv = (ml == 0u) ? f_acc0 : ((ml == 1u) ? f_acc1 : ((ml == 2u) ? f_acc2 : f_acc3));
            const float ps = fv + simd_shuffle_xor(fv, 1u);
            if (half_in_row == 0u) s_acc[wave][row_in_tile] = ps;
            threadgroup_barrier(mem_flags::mem_threadgroup);
            if (tid < 16u && (rt * 16u + tid) < R) {
                float sum = 0.0f; for (uint32_t w = 0u; w < 4u; ++w) sum += s_acc[w][tid];
                const float y = sum * (2.0f * s_xsc[ml] * rs);
                const uint64_t out_idx = uint64_t(s_pair[ml]) * a.out_stride + (rt * 16u + tid);
                if (a.out_f32 != 0u) reinterpret_cast<device float*>(a.out_va)[out_idx] = y;
                else reinterpret_cast<device uint16_t*>(a.out_va)[out_idx] = hix2_f2h_bits(y);
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
    }
}

// Low-LDS compact DSV41 m=1..8 batched decode GEMV (1KB s_acc instead of 8KB)
kernel void hix2_v6_gemv_a8_dsv41_sk16_m8(
    constant Hix2V5GemvA8Args& a [[buffer(0)]],
    uint3 gid [[threadgroup_position_in_grid]],
    uint3 lid [[thread_position_in_threadgroup]]) {
    const uint32_t rt = gid.x;
    const uint32_t m_cnt = min(a.m_tokens, 8u);
    if (m_cnt == 0u) return;

    device const Hix2Hi2V6Desc* desc = &reinterpret_cast<device const Hix2Hi2V6Desc*>(a.desc_va)[0];
    const uint32_t R = desc->r_total;
    const uint32_t K = desc->k_cols;
    if (rt * 16u >= R) return;

    const uint32_t tid = lid.x;
    const uint32_t wave = tid >> 5;
    const uint32_t lane = tid & 31u;
    const uint32_t row_in_tile = lane >> 1;
    const uint32_t half_in_row = lane & 1u;
    const uint32_t r_abs = rt * 16u + row_in_tile;

    const bool is_soa = (desc->flags & HIX2_HI2V6_FLAG_SOA) != 0u;
    const bool apply_rs = (desc->flags & HIX2_HI2V6_FLAG_APPLY_RS) != 0u;
    const bool has_blk = (desc->blk_scale_va != 0ull) && (desc->blk_k > 0u);
    const uint32_t n_kt = K >> 4;
    const uint32_t tiles_per_blk = has_blk ? (desc->blk_k >> 4) : 0u;
    const uint32_t n_blk = has_blk ? (K / desc->blk_k) : 0u;

    device const uint32_t* codes = reinterpret_cast<device const uint32_t*>(desc->codes_va);
    device const uint32_t* tile_off = reinterpret_cast<device const uint32_t*>(desc->tile_off_va);
    device const uint8_t* tile_cid = reinterpret_cast<device const uint8_t*>(desc->tile_cid_va);
    device const uint16_t* blk_sc = reinterpret_cast<device const uint16_t*>(desc->blk_scale_va);
    device const int8_t* x_base = reinterpret_cast<device const int8_t*>(a.x_i8_va);
    device const float* x_scs = reinterpret_cast<device const float*>(a.x_sc_va);

    threadgroup uint8_t s_p3[128];
    threadgroup float s_acc[8][16][16];
    hix2_v6_init_p3_lds(tid, s_p3);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float f_acc[8] = { 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f };
    int32_t blk_acc[8] = { 0, 0, 0, 0, 0, 0, 0, 0 };

    for (uint32_t kt = wave; kt < n_kt; kt += 16u) {
        const uint32_t tile_idx = rt * n_kt + kt;
        const int cid = is_soa ? desc->uniform_cid : static_cast<int>(tile_cid[tile_idx]);
        device const uint32_t* tile_ptr = is_soa
            ? (codes + (uint64_t(rt) * desc->n_words) * n_kt + kt)
            : (codes + tile_off[tile_idx]);
        const uint64_t stride = is_soa ? uint64_t(n_kt) : 1ull;

        uint32_t q0 = 0u, q1 = 0u;
        hix2_v6_decode_tile_dsv41_w32_lds(tile_ptr, stride, cid, lane, s_p3, q0, q1);
        const float bs = (has_blk && r_abs < R)
            ? hix2_h_bits2f(blk_sc[uint64_t(r_abs) * n_blk + (kt / tiles_per_blk)])
            : 1.0f;

        const uint64_t x_k_off = (uint64_t(kt) * 4u + half_in_row * 2u) * 4ull;
        for (uint32_t m = 0u; m < m_cnt; ++m) {
            const uint2 x01 = *reinterpret_cast<device const uint2*>(x_base + uint64_t(m) * K + x_k_off);
            int32_t d = hix2_dot_i8x4_s16(q0, x01.x, 0);
            d = hix2_dot_i8x4_s16(q1, x01.y, d);
            if (has_blk) f_acc[m] = fma(float(d), bs, f_acc[m]);
            else blk_acc[m] += d;
        }
    }

    for (uint32_t m = 0u; m < m_cnt; ++m) {
        const float wave_val = has_blk ? f_acc[m] : float(blk_acc[m]);
        const float pair_sum = wave_val + simd_shuffle_xor(wave_val, 1u);
        if (half_in_row == 0u) s_acc[m][wave][row_in_tile] = pair_sum;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (tid < m_cnt * 16u) {
        const uint32_t m = tid >> 4;
        const uint32_t r = tid & 15u;
        const uint32_t out_r = rt * 16u + r;
        if (out_r < R) {
            const float rs = apply_rs ? reinterpret_cast<device const float*>(desc->row_scale_va)[out_r] : 1.0f;
            float sum = 0.0f;
            #pragma unroll
            for (uint32_t w = 0u; w < 16u; ++w) sum += s_acc[m][w][r];
            const float y = sum * x_scs[m] * rs;
            const uint64_t out_idx = uint64_t(m) * a.out_stride + out_r;
            if (a.out_f32 != 0u) reinterpret_cast<device float*>(a.out_va)[out_idx] = y;
            else reinterpret_cast<device uint16_t*>(a.out_va)[out_idx] = hix2_f2h_bits(y);
        }
    }
}

// Low-LDS / low-register bucketed verify GEMV for DSV41 (c_n <= 4 fast path + 1KB s_acc).
// Grid: (ceil(R/16), min(pairs, n_experts), 1), Block: (512, 1, 1)
kernel void hix2_v6_gemv_a8_dsv41_bucketed_sk16(
    constant Hix2V6BucketGemvArgs& a [[buffer(0)]],
    uint3 gid [[threadgroup_position_in_grid]],
    uint3 lid [[thread_position_in_threadgroup]]) {
    const uint32_t rt = gid.x;
    const uint32_t u = gid.y;
    if (u >= a.max_active_u) return;

    device const uint32_t* act_offs = reinterpret_cast<device const uint32_t*>(a.active_offs_va);
    const uint32_t start = act_offs[u * 2u + 0u];
    const uint32_t cnt = act_offs[u * 2u + 1u];
    if (cnt == 0u) return;

    const uint32_t eid = reinterpret_cast<device const uint32_t*>(a.active_eids_va)[u] % a.expert_mod;
    device const Hix2Hi2V6Desc* desc = &reinterpret_cast<device const Hix2Hi2V6Desc*>(a.desc_va)[eid];
    const uint32_t R = desc->r_total;
    const uint32_t K = desc->k_cols;
    if (rt * 16u >= R) return;

    const uint32_t tid = lid.x;
    const uint32_t wave = tid >> 5;
    const uint32_t lane = tid & 31u;
    const uint32_t row_in_tile = lane >> 1;
    const uint32_t half_in_row = lane & 1u;
    const uint32_t r_abs = rt * 16u + row_in_tile;

    const bool is_soa = (desc->flags & HIX2_HI2V6_FLAG_SOA) != 0u;
    const bool apply_rs = (desc->flags & HIX2_HI2V6_FLAG_APPLY_RS) != 0u;
    const bool has_blk = (desc->blk_scale_va != 0ull) && (desc->blk_k > 0u);
    const uint32_t n_kt = K >> 4;
    const uint32_t tiles_per_blk = has_blk ? (desc->blk_k >> 4) : 0u;
    const uint32_t n_blk = has_blk ? (K / desc->blk_k) : 0u;

    device const uint32_t* codes = reinterpret_cast<device const uint32_t*>(desc->codes_va);
    device const uint32_t* tile_off = reinterpret_cast<device const uint32_t*>(desc->tile_off_va);
    device const uint8_t* tile_cid = reinterpret_cast<device const uint8_t*>(desc->tile_cid_va);
    device const uint16_t* blk_sc = reinterpret_cast<device const uint16_t*>(desc->blk_scale_va);
    device const uint32_t* sorted_pairs = reinterpret_cast<device const uint32_t*>(a.sorted_pairs_va);
    device const int8_t* x_base = reinterpret_cast<device const int8_t*>(a.x_i8_va);
    device const float* x_scs = reinterpret_cast<device const float*>(a.x_sc_va);

    threadgroup uint8_t s_p3[128];
    threadgroup uint32_t s_pair[4];
    threadgroup uint64_t s_xrow[4];
    threadgroup float s_xsc[4];
    threadgroup float s_acc[4][16][16];
    hix2_v6_init_p3_lds(tid, s_p3);
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (uint32_t base_p = 0u; base_p < cnt; base_p += 4u) {
        const uint32_t c_n = min(4u, cnt - base_p);
        if (tid < c_n) {
            const uint32_t p = sorted_pairs[start + base_p + tid];
            const uint32_t xrow = (a.x_src_div > 1u) ? (p / a.x_src_div) : p;
            s_pair[tid] = p;
            s_xrow[tid] = uint64_t(xrow) * K;
            s_xsc[tid] = x_scs[xrow];
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        float acc[4] = { 0.0f, 0.0f, 0.0f, 0.0f };
        int32_t iacc[4] = { 0, 0, 0, 0 };
        for (uint32_t kt = wave; kt < n_kt; kt += 16u) {
            const uint32_t tile_idx = rt * n_kt + kt;
            const int cid = is_soa ? desc->uniform_cid : static_cast<int>(tile_cid[tile_idx]);
            device const uint32_t* tile_ptr = is_soa
                ? (codes + (uint64_t(rt) * desc->n_words) * n_kt + kt)
                : (codes + tile_off[tile_idx]);
            const uint64_t stride = is_soa ? uint64_t(n_kt) : 1ull;
            uint32_t q0 = 0u, q1 = 0u;
            hix2_v6_decode_tile_dsv41_w32_lds(tile_ptr, stride, cid, lane, s_p3, q0, q1);
            const uint64_t x_k_off = (uint64_t(kt) * 4u + half_in_row * 2u) * 4ull;
            if (!has_blk) {
                for (uint32_t c = 0u; c < c_n; ++c) {
                    const uint2 x01 = *reinterpret_cast<device const uint2*>(x_base + s_xrow[c] + x_k_off);
                    iacc[c] = hix2_dot_i8x4_s16(q0, x01.x, iacc[c]);
                    iacc[c] = hix2_dot_i8x4_s16(q1, x01.y, iacc[c]);
                }
            } else {
                const float bs = hix2_h_bits2f(blk_sc[uint64_t(r_abs) * n_blk + (kt / tiles_per_blk)]);
                for (uint32_t c = 0u; c < c_n; ++c) {
                    const uint2 x01 = *reinterpret_cast<device const uint2*>(x_base + s_xrow[c] + x_k_off);
                    int32_t d = hix2_dot_i8x4_s16(q0, x01.x, 0);
                    d = hix2_dot_i8x4_s16(q1, x01.y, d);
                    acc[c] = fma(float(d), bs, acc[c]);
                }
            }
        }
        for (uint32_t c = 0u; c < c_n; ++c) {
            const float wv = has_blk ? acc[c] : float(iacc[c]);
            const float ps = wv + simd_shuffle_xor(wv, 1u);
            if (half_in_row == 0u) s_acc[c][wave][row_in_tile] = ps;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (tid < c_n * 16u) {
            const uint32_t c = tid >> 4;
            const uint32_t r = tid & 15u;
            const uint32_t out_r = rt * 16u + r;
            if (out_r < R) {
                const float rs = apply_rs ? reinterpret_cast<device const float*>(desc->row_scale_va)[out_r] : 1.0f;
                float sum = 0.0f;
                #pragma unroll
                for (uint32_t w = 0u; w < 16u; ++w) sum += s_acc[c][w][r];
                const float y = sum * s_xsc[c] * rs;
                const uint64_t out_idx = uint64_t(s_pair[c]) * a.out_stride + out_r;
                if (a.out_f32 != 0u) reinterpret_cast<device float*>(a.out_va)[out_idx] = y;
                else reinterpret_cast<device uint16_t*>(a.out_va)[out_idx] = hix2_f2h_bits(y);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
}

// Batched multi-token (1 <= m_tokens <= 8) HI2 v6 A8 SK16 GEMV for speculative verification:
// reads & decodes compressed HI2 v6 tiles ONCE across up to 8 tokens! Grid: (ceil(R/16), 1, 1), Block: (512, 1, 1)
kernel void hix2_v6_gemv_a8_sk16_m8(
    constant Hix2V5GemvA8Args& a [[buffer(0)]],
    uint3 gid [[threadgroup_position_in_grid]],
    uint3 lid [[thread_position_in_threadgroup]]) {
    const uint32_t rt = gid.x;
    const uint32_t m_cnt = min(a.m_tokens, 8u);
    if (m_cnt == 0u) return;

    device const Hix2Hi2V6Desc* desc = &reinterpret_cast<device const Hix2Hi2V6Desc*>(a.desc_va)[0];
    const uint32_t R = desc->r_total;
    const uint32_t K = desc->k_cols;
    if (rt * 16u >= R) return;

    const uint32_t tid = lid.x;
    const uint32_t wave = tid >> 5;
    const uint32_t lane = tid & 31u;
    const uint32_t row_in_tile = lane >> 1;
    const uint32_t half_in_row = lane & 1u;
    const uint32_t r_abs = rt * 16u + row_in_tile;

    const bool is_soa = (desc->flags & HIX2_HI2V6_FLAG_SOA) != 0u;
    const bool apply_rs = (desc->flags & HIX2_HI2V6_FLAG_APPLY_RS) != 0u;
    const bool has_blk = (desc->blk_scale_va != 0ull) && (desc->blk_k > 0u);
    const uint32_t n_kt = K >> 4;
    const uint32_t tiles_per_blk = has_blk ? (desc->blk_k >> 4) : 0u;
    const uint32_t n_blk = has_blk ? (K / desc->blk_k) : 0u;

    device const uint32_t* codes = reinterpret_cast<device const uint32_t*>(desc->codes_va);
    device const uint32_t* tile_off = reinterpret_cast<device const uint32_t*>(desc->tile_off_va);
    device const uint8_t* tile_cid = reinterpret_cast<device const uint8_t*>(desc->tile_cid_va);
    device const uint16_t* blk_sc = reinterpret_cast<device const uint16_t*>(desc->blk_scale_va);
    device const int8_t* x_base = reinterpret_cast<device const int8_t*>(a.x_i8_va);
    device const float* x_scs = reinterpret_cast<device const float*>(a.x_sc_va);

    threadgroup float s_acc[8][16][16];
    float f_acc[8] = { 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f };
    int32_t blk_acc[8] = { 0, 0, 0, 0, 0, 0, 0, 0 };

    for (uint32_t kt = wave; kt < n_kt; kt += 16u) {
        const uint32_t tile_idx = rt * n_kt + kt;
        const int cid = is_soa ? desc->uniform_cid : static_cast<int>(tile_cid[tile_idx]);
        device const uint32_t* tile_ptr = is_soa
            ? (codes + (uint64_t(rt) * desc->n_words) * n_kt + kt)
            : (codes + tile_off[tile_idx]);
        const uint64_t stride = is_soa ? uint64_t(n_kt) : 1ull;

        uint32_t q0 = 0u, q1 = 0u;
        hix2_v6_decode_tile_coop_w32(desc, tile_ptr, stride, cid, lane, q0, q1);
        const float bs = (has_blk && r_abs < R)
            ? hix2_h_bits2f(blk_sc[uint64_t(r_abs) * n_blk + (kt / tiles_per_blk)])
            : 1.0f;

        for (uint32_t m = 0u; m < m_cnt; ++m) {
            device const uint32_t* x_u32 = reinterpret_cast<device const uint32_t*>(x_base + uint64_t(m) * K);
            const uint2 x01 = *reinterpret_cast<device const uint2*>(x_u32 + kt * 4u + half_in_row * 2u);
            int32_t d = hix2_dot_i8x4(q0, x01.x, 0);
            d = hix2_dot_i8x4(q1, x01.y, d);
            if (has_blk) f_acc[m] = fma(float(d), bs, f_acc[m]);
            else blk_acc[m] += d;
        }
    }

    for (uint32_t m = 0u; m < m_cnt; ++m) {
        const float wave_val = has_blk ? f_acc[m] : float(blk_acc[m]);
        const float pair_sum = wave_val + simd_shuffle_xor(wave_val, 1u);
        if (half_in_row == 0u) s_acc[m][wave][row_in_tile] = pair_sum;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (tid < 16u) {
        const uint32_t out_r = rt * 16u + tid;
        if (out_r < R) {
            const float rs = apply_rs ? reinterpret_cast<device const float*>(desc->row_scale_va)[out_r] : 1.0f;
            for (uint32_t m = 0u; m < m_cnt; ++m) {
                float sum = 0.0f;
                #pragma unroll
                for (uint32_t w = 0u; w < 16u; ++w) sum += s_acc[m][w][tid];
                const float y = sum * x_scs[m] * rs;
                const uint64_t out_idx = uint64_t(m) * a.out_stride + out_r;
                if (a.out_f32 != 0u) reinterpret_cast<device float*>(a.out_va)[out_idx] = y;
                else reinterpret_cast<device uint16_t*>(a.out_va)[out_idx] = hix2_f2h_bits(y);
            }
        }
    }
}

// Bucketed multi-token grouped MoE GEMV: decodes each active expert's weight tiles ONCE
// across chunks of up to 16 tokens assigned to that expert (`threadgroup` pointer cache).
// Grid: (ceil(R/16), min(pairs, n_experts), 1), Block: (256, 1, 1)
kernel void hix2_v6_gemv_a8_bucketed(
    constant Hix2V6BucketGemvArgs& a [[buffer(0)]],
    uint3 gid [[threadgroup_position_in_grid]],
    uint3 lid [[thread_position_in_threadgroup]]) {
    const uint32_t rt = gid.x;
    const uint32_t u = gid.y;
    if (u >= a.max_active_u) return;

    device const uint32_t* act_offs = reinterpret_cast<device const uint32_t*>(a.active_offs_va);
    const uint32_t start = act_offs[u * 2u + 0u];
    const uint32_t cnt = act_offs[u * 2u + 1u];
    if (cnt == 0u) return;

    const uint32_t eid = reinterpret_cast<device const uint32_t*>(a.active_eids_va)[u] % a.expert_mod;
    device const Hix2Hi2V6Desc* desc = &reinterpret_cast<device const Hix2Hi2V6Desc*>(a.desc_va)[eid];
    const uint32_t R = desc->r_total;
    const uint32_t K = desc->k_cols;
    if (rt * 16u >= R) return;

    const uint32_t tid = lid.x;
    const uint32_t wave = tid >> 5;
    const uint32_t lane = tid & 31u;
    const uint32_t row_in_tile = lane >> 1;
    const uint32_t half_in_row = lane & 1u;
    const uint32_t r_abs = rt * 16u + row_in_tile;

    const bool is_soa = (desc->flags & HIX2_HI2V6_FLAG_SOA) != 0u;
    const bool apply_rs = (desc->flags & HIX2_HI2V6_FLAG_APPLY_RS) != 0u;
    const bool has_blk = (desc->blk_scale_va != 0ull) && (desc->blk_k > 0u);
    const uint32_t n_kt = K >> 4;
    const uint32_t tiles_per_blk = has_blk ? (desc->blk_k >> 4) : 0u;
    const uint32_t n_blk = has_blk ? (K / desc->blk_k) : 0u;

    device const uint32_t* codes = reinterpret_cast<device const uint32_t*>(desc->codes_va);
    device const uint32_t* tile_off = reinterpret_cast<device const uint32_t*>(desc->tile_off_va);
    device const uint8_t* tile_cid = reinterpret_cast<device const uint8_t*>(desc->tile_cid_va);
    device const uint16_t* blk_sc = reinterpret_cast<device const uint16_t*>(desc->blk_scale_va);
    device const uint32_t* sorted_pairs = reinterpret_cast<device const uint32_t*>(a.sorted_pairs_va);
    device const int8_t* x_base = reinterpret_cast<device const int8_t*>(a.x_i8_va);
    device const float* x_scs = reinterpret_cast<device const float*>(a.x_sc_va);

    threadgroup uint32_t s_pair[16];
    threadgroup uint64_t s_xrow[16];
    threadgroup float s_xsc[16];
    threadgroup float s_acc[8][16][16];

    for (uint32_t base_p = 0u; base_p < cnt; base_p += 16u) {
        const uint32_t c_n = min(16u, cnt - base_p);
        if (tid < c_n) {
            const uint32_t p = sorted_pairs[start + base_p + tid];
            const uint32_t xrow = (a.x_src_div > 1u) ? (p / a.x_src_div) : p;
            s_pair[tid] = p;
            s_xrow[tid] = uint64_t(xrow) * K;
            s_xsc[tid] = x_scs[xrow];
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        if (!has_blk) {
            int32_t blk_acc[16];
            #pragma unroll
            for (uint32_t c = 0u; c < 16u; ++c) blk_acc[c] = 0;

            for (uint32_t kt = wave; kt < n_kt; kt += 8u) {
                const uint32_t tile_idx = rt * n_kt + kt;
                const int cid = is_soa ? desc->uniform_cid : static_cast<int>(tile_cid[tile_idx]);
                device const uint32_t* tile_ptr = is_soa
                    ? (codes + (uint64_t(rt) * desc->n_words) * n_kt + kt)
                    : (codes + tile_off[tile_idx]);
                const uint64_t stride = is_soa ? uint64_t(n_kt) : 1ull;

                uint32_t q0 = 0u, q1 = 0u;
                hix2_v6_decode_tile_coop_w32(desc, tile_ptr, stride, cid, lane, q0, q1);
                const uint64_t x_k_off = (uint64_t(kt) * 4u + half_in_row * 2u) * 4ull;
                for (uint32_t c = 0u; c < c_n; ++c) {
                    const uint2 x01 = *reinterpret_cast<device const uint2*>(x_base + s_xrow[c] + x_k_off);
                    blk_acc[c] = hix2_dot_i8x4(q0, x01.x, blk_acc[c]);
                    blk_acc[c] = hix2_dot_i8x4(q1, x01.y, blk_acc[c]);
                }
            }
            for (uint32_t c = 0u; c < c_n; ++c) {
                const float wv = float(blk_acc[c]);
                const float pair_sum = wv + simd_shuffle_xor(wv, 1u);
                if (half_in_row == 0u) s_acc[wave][c][row_in_tile] = pair_sum;
            }
        } else {
            float f_acc[16];
            #pragma unroll
            for (uint32_t c = 0u; c < 16u; ++c) f_acc[c] = 0.0f;

            for (uint32_t kt = wave; kt < n_kt; kt += 8u) {
                const uint32_t tile_idx = rt * n_kt + kt;
                const int cid = is_soa ? desc->uniform_cid : static_cast<int>(tile_cid[tile_idx]);
                device const uint32_t* tile_ptr = is_soa
                    ? (codes + (uint64_t(rt) * desc->n_words) * n_kt + kt)
                    : (codes + tile_off[tile_idx]);
                const uint64_t stride = is_soa ? uint64_t(n_kt) : 1ull;

                uint32_t q0 = 0u, q1 = 0u;
                hix2_v6_decode_tile_coop_w32(desc, tile_ptr, stride, cid, lane, q0, q1);
                const float bs = hix2_h_bits2f(blk_sc[uint64_t(r_abs) * n_blk + (kt / tiles_per_blk)]);
                const uint64_t x_k_off = (uint64_t(kt) * 4u + half_in_row * 2u) * 4ull;
                for (uint32_t c = 0u; c < c_n; ++c) {
                    const uint2 x01 = *reinterpret_cast<device const uint2*>(x_base + s_xrow[c] + x_k_off);
                    int32_t d = hix2_dot_i8x4(q0, x01.x, 0);
                    d = hix2_dot_i8x4(q1, x01.y, d);
                    f_acc[c] = fma(float(d), bs, f_acc[c]);
                }
            }
            for (uint32_t c = 0u; c < c_n; ++c) {
                const float wv = f_acc[c];
                const float pair_sum = wv + simd_shuffle_xor(wv, 1u);
                if (half_in_row == 0u) s_acc[wave][c][row_in_tile] = pair_sum;
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        if (tid < c_n * 16u) {
            const uint32_t c = tid >> 4;
            const uint32_t r_in = tid & 15u;
            const uint32_t out_r = rt * 16u + r_in;
            if (out_r < R) {
                const float rs = apply_rs ? reinterpret_cast<device const float*>(desc->row_scale_va)[out_r] : 1.0f;
                float sum = 0.0f;
                #pragma unroll
                for (uint32_t w = 0u; w < 8u; ++w) sum += s_acc[w][c][r_in];
                const float y = sum * s_xsc[c] * rs;
                const uint64_t out_idx = uint64_t(s_pair[c]) * a.out_stride + out_r;
                if (a.out_f32 != 0u) reinterpret_cast<device float*>(a.out_va)[out_idx] = y;
                else reinterpret_cast<device uint16_t*>(a.out_va)[out_idx] = hix2_f2h_bits(y);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
}

#if HIX2_HAS_NAX_TENSOR_OPS
// Single-pass fused HI2-v6 dequant + NAX `matmul2d(64, 64, 64)` in threadgroup SRAM (zero w_i8 DRAM!).
// Grid: (ceil(R/64), ceil(M/64), 1), Block: (256, 1, 1) (8 SIMDgroups)
kernel void hix2_v6_pf_tg_nax_64x64(
    constant Hix2V5GemvA8Args& a [[buffer(0)]],
    uint3 gid [[threadgroup_position_in_grid]],
    uint3 lid [[thread_position_in_threadgroup]]) {
    const uint32_t n0 = gid.x * 64u;
    const uint32_t m0 = gid.y * 64u;
    if (m0 >= a.m_tokens) return;

    device const Hix2Hi2V6Desc* desc = reinterpret_cast<device const Hix2Hi2V6Desc*>(a.desc_va);
    const uint32_t R = desc->r_total;
    const uint32_t K = desc->k_cols;
    if (n0 >= R) return;

    const bool is_soa = (desc->flags & HIX2_HI2V6_FLAG_SOA) != 0u;
    const bool apply_rs = (desc->flags & HIX2_HI2V6_FLAG_APPLY_RS) != 0u;
    const uint32_t n_kt = K >> 4;
    const uint32_t n_rt = R >> 4;
    const uint32_t tid = lid.x;
    const uint32_t wave = tid >> 5;
    const uint32_t lane = tid & 31u;

    device const uint32_t* codes = reinterpret_cast<device const uint32_t*>(desc->codes_va);
    device const uint32_t* tile_off = reinterpret_cast<device const uint32_t*>(desc->tile_off_va);
    device const uint8_t* tile_cid = reinterpret_cast<device const uint8_t*>(desc->tile_cid_va);
    device const int8_t* x_base = reinterpret_cast<device const int8_t*>(a.x_i8_va);

    threadgroup union {
        struct {
            int8_t X[64][64];
            int8_t W[64][64];
        } ab;
        int32_t C[64][64];
    } s_mem;

    constexpr auto mm_desc = matmul2d_descriptor(
        64, 64, 64, false, true, false,
        matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<mm_desc, execution_simdgroups<8>> op;
    tensor<threadgroup int8_t, dextents<int32_t, 2>, tensor_inline> tA(&s_mem.ab.X[0][0], dextents<int32_t, 2>(64, 64));
    tensor<threadgroup int8_t, dextents<int32_t, 2>, tensor_inline> tB(&s_mem.ab.W[0][0], dextents<int32_t, 2>(64, 64));
    auto cT = op.get_destination_cooperative_tensor<decltype(tA), decltype(tB), int32_t>();
    #pragma unroll
    for (uint16_t i = 0u; i < cT.get_capacity(); ++i) {
        if (cT.is_valid_element(i)) cT[i] = 0;
    }

    const uint32_t xr = tid >> 2;
    const uint32_t xc = (tid & 3u) * 16u;
    for (uint32_t kt0 = 0u; kt0 < n_kt; kt0 += 4u) {
        const uint32_t k_abs = kt0 * 16u + xc;
        uint4 xv = uint4(0u);
        if (m0 + xr < a.m_tokens && k_abs < K) {
            xv = *reinterpret_cast<device const uint4*>(x_base + uint64_t(m0 + xr) * K + k_abs);
        }
        *reinterpret_cast<threadgroup uint4*>(&s_mem.ab.X[xr][xc]) = xv;

        #pragma unroll
        for (uint32_t pass = 0u; pass < 2u; ++pass) {
            const uint32_t ti = pass * 8u + wave;
            const uint32_t rt_l = ti >> 2;
            const uint32_t kt_l = ti & 3u;
            const uint32_t rt = (n0 >> 4) + rt_l;
            const uint32_t kt = kt0 + kt_l;
            uint32_t q0 = 0u, q1 = 0u;
            if (rt < n_rt && kt < n_kt) {
                const uint32_t tile_idx = rt * n_kt + kt;
                const int cid = is_soa ? desc->uniform_cid : static_cast<int>(tile_cid[tile_idx]);
                device const uint32_t* tile_ptr = is_soa
                    ? (codes + (uint64_t(rt) * desc->n_words) * n_kt + kt)
                    : (codes + tile_off[tile_idx]);
                const uint64_t stride = is_soa ? uint64_t(n_kt) : 1ull;
                hix2_v6_decode_tile_coop_w32(desc, tile_ptr, stride, cid, lane, q0, q1);
            }
            const uint32_t wr = rt_l * 16u + (lane >> 1);
            const uint32_t wc = kt_l * 16u + (lane & 1u) * 8u;
            *reinterpret_cast<threadgroup uint2*>(&s_mem.ab.W[wr][wc]) = uint2(q0, q1);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        op.run(tA, tB, cT);
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    tensor<threadgroup int32_t, dextents<int32_t, 2>, tensor_inline> tC(&s_mem.C[0][0], dextents<int32_t, 2>(64, 64));
    cT.store(tC);
    threadgroup_barrier(mem_flags::mem_threadgroup);

    device const float* x_sc = reinterpret_cast<device const float*>(a.x_sc_va);
    device const float* rs = reinterpret_cast<device const float*>(desc->row_scale_va);
    for (uint32_t idx = tid; idx < 64u * 64u; idx += 256u) {
        const uint32_t mr = idx >> 6;
        const uint32_t nc = idx & 63u;
        const uint32_t gm = m0 + mr;
        const uint32_t gn = n0 + nc;
        if (gm < a.m_tokens && gn < R) {
            float y = float(s_mem.C[mr][nc]) * x_sc[gm];
            if (apply_rs) y *= rs[gn];
            const uint64_t oidx = uint64_t(gm) * a.out_stride + gn;
            if (a.out_f32 != 0u) reinterpret_cast<device float*>(a.out_va)[oidx] = y;
            else reinterpret_cast<device uint16_t*>(a.out_va)[oidx] = hix2_f2h_bits(y);
        }
    }
}

// 8-SIMDgroup (256t) NAX bucketed MoE with BK=128 (halves barriers & doubles NAX K-extent per op.run).
// Grid: (ceil(R/64), max_active_u, 1), Block: (256, 1, 1)
kernel void hix2_v6_moe_nax_bucketed_bm64_bk128(
    constant Hix2V6BucketGemvArgs& a [[buffer(0)]],
    uint3 gid [[threadgroup_position_in_grid]],
    uint3 lid [[thread_position_in_threadgroup]]) {
    const uint32_t n0 = gid.x * 64u;
    const uint32_t u = gid.y;
    if (u >= a.max_active_u) return;

    device const uint32_t* act_offs = reinterpret_cast<device const uint32_t*>(a.active_offs_va);
    const uint32_t start = act_offs[u * 2u + 0u];
    const uint32_t cnt = act_offs[u * 2u + 1u];
    if (cnt == 0u) return;

    const uint32_t eid = reinterpret_cast<device const uint32_t*>(a.active_eids_va)[u] % a.expert_mod;
    device const Hix2Hi2V6Desc* desc = &reinterpret_cast<device const Hix2Hi2V6Desc*>(a.desc_va)[eid];
    const uint32_t R = desc->r_total;
    const uint32_t K = desc->k_cols;
    if (n0 >= R) return;

    const bool is_soa = (desc->flags & HIX2_HI2V6_FLAG_SOA) != 0u;
    const bool apply_rs = (desc->flags & HIX2_HI2V6_FLAG_APPLY_RS) != 0u;
    const uint32_t n_kt = K >> 4;
    const uint32_t n_rt = R >> 4;
    const uint32_t tid = lid.x;
    const uint32_t wave = tid >> 5;
    const uint32_t lane = tid & 31u;

    device const uint32_t* codes = reinterpret_cast<device const uint32_t*>(desc->codes_va);
    device const uint32_t* tile_off = reinterpret_cast<device const uint32_t*>(desc->tile_off_va);
    device const uint8_t* tile_cid = reinterpret_cast<device const uint8_t*>(desc->tile_cid_va);
    device const float* rs = reinterpret_cast<device const float*>(desc->row_scale_va);
    device const uint32_t* sorted_pairs = reinterpret_cast<device const uint32_t*>(a.sorted_pairs_va);
    device const int8_t* x_base = reinterpret_cast<device const int8_t*>(a.x_i8_va);
    device const float* x_scs = reinterpret_cast<device const float*>(a.x_sc_va);

    threadgroup uint8_t s_p3[128];
    threadgroup uint32_t s_pair[64];
    threadgroup uint64_t s_xrow[64];
    threadgroup float s_xsc[64];
    hix2_v6_init_p3_lds(tid, s_p3);
    threadgroup union {
        struct {
            int8_t X[64][128];
            int8_t W[64][128];
        } ab;
        int32_t C[64][64];
    } s_mem;

    constexpr auto mm_desc = matmul2d_descriptor(
        64, 64, 128, false, true, false,
        matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<mm_desc, execution_simdgroups<8>> op;
    tensor<threadgroup int8_t, dextents<int32_t, 2>, tensor_inline> tA(&s_mem.ab.X[0][0], dextents<int32_t, 2>(128, 64));
    tensor<threadgroup int8_t, dextents<int32_t, 2>, tensor_inline> tB(&s_mem.ab.W[0][0], dextents<int32_t, 2>(128, 64));
    tensor<threadgroup int32_t, dextents<int32_t, 2>, tensor_inline> tC(&s_mem.C[0][0], dextents<int32_t, 2>(64, 64));

    const uint32_t xr = tid >> 3;           // 0..31
    const uint32_t xc = (tid & 7u) * 16u;   // 0, 16, ..., 112

    for (uint32_t base_p = 0u; base_p < cnt; base_p += 64u) {
        const uint32_t c_n = min(64u, cnt - base_p);
        if (tid < c_n) {
            const uint32_t p = sorted_pairs[start + base_p + tid];
            const uint32_t xrow = (a.x_src_div > 1u) ? (p / a.x_src_div) : p;
            s_pair[tid] = p;
            s_xrow[tid] = uint64_t(xrow) * K;
            s_xsc[tid] = x_scs[xrow];
        }
        auto cT = op.get_destination_cooperative_tensor<decltype(tA), decltype(tB), int32_t>();
        #pragma unroll
        for (uint16_t i = 0u; i < cT.get_capacity(); ++i) {
            if (cT.is_valid_element(i)) cT[i] = 0;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        for (uint32_t kt0 = 0u; kt0 < n_kt; kt0 += 8u) {
            const uint32_t k_abs = kt0 * 16u + xc;
            #pragma unroll
            for (uint32_t xp = 0u; xp < 2u; ++xp) {
                const uint32_t mr = xp * 32u + xr;
                uint4 xv = uint4(0u);
                if (mr < c_n && k_abs < K) {
                    xv = *reinterpret_cast<device const uint4*>(x_base + s_xrow[mr] + k_abs);
                }
                *reinterpret_cast<threadgroup uint4*>(&s_mem.ab.X[mr][xc]) = xv;
            }

            #pragma unroll
            for (uint32_t pass = 0u; pass < 4u; ++pass) {
                const uint32_t ti = pass * 8u + wave; // 0..31: 4 rt x 8 kt
                const uint32_t rt_l = ti >> 3;
                const uint32_t kt_l = ti & 7u;
                const uint32_t rt = (n0 >> 4) + rt_l;
                const uint32_t kt = kt0 + kt_l;
                uint32_t q0 = 0u, q1 = 0u;
                if (rt < n_rt && kt < n_kt) {
                    const uint32_t tile_idx = rt * n_kt + kt;
                    const int cid = is_soa ? desc->uniform_cid : static_cast<int>(tile_cid[tile_idx]);
                    device const uint32_t* tile_ptr = is_soa
                        ? (codes + (uint64_t(rt) * desc->n_words) * n_kt + kt)
                        : (codes + tile_off[tile_idx]);
                    const uint64_t stride = is_soa ? uint64_t(n_kt) : 1ull;
                    hix2_v6_decode_tile_dsv41_w32_lds(tile_ptr, stride, cid, lane, s_p3, q0, q1);
                }
                const uint32_t wr = rt_l * 16u + (lane >> 1);
                const uint32_t wc = kt_l * 16u + (lane & 1u) * 8u;
                *reinterpret_cast<threadgroup uint2*>(&s_mem.ab.W[wr][wc]) = uint2(q0, q1);
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            op.run(tA, tB, cT);
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }

        cT.store(tC);
        threadgroup_barrier(mem_flags::mem_threadgroup);

        for (uint32_t idx = tid; idx < c_n * 64u; idx += 256u) {
            const uint32_t mr = idx >> 6;
            const uint32_t nc = idx & 63u;
            const uint32_t out_r = n0 + nc;
            if (out_r < R) {
                float y = float(s_mem.C[mr][nc]) * s_xsc[mr];
                if (apply_rs) y *= rs[out_r];
                const uint64_t out_idx = uint64_t(s_pair[mr]) * a.out_stride + out_r;
                if (a.out_f32 != 0u) reinterpret_cast<device float*>(a.out_va)[out_idx] = y;
                else reinterpret_cast<device uint16_t*>(a.out_va)[out_idx] = hix2_f2h_bits(y);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
}

// 8-SIMDgroup (256t) NAX bucketed MoE with BN=128 (halves X reads & grid.x vs bm64).
// Grid: (ceil(R/128), max_active_u, 1), Block: (256, 1, 1)
kernel void hix2_v6_moe_nax_bucketed_bm64_bn128(
    constant Hix2V6BucketGemvArgs& a [[buffer(0)]],
    uint3 gid [[threadgroup_position_in_grid]],
    uint3 lid [[thread_position_in_threadgroup]]) {
    const uint32_t n0 = gid.x * 128u;
    const uint32_t u = gid.y;
    if (u >= a.max_active_u) return;

    device const uint32_t* act_offs = reinterpret_cast<device const uint32_t*>(a.active_offs_va);
    const uint32_t start = act_offs[u * 2u + 0u];
    const uint32_t cnt = act_offs[u * 2u + 1u];
    if (cnt == 0u) return;

    const uint32_t eid = reinterpret_cast<device const uint32_t*>(a.active_eids_va)[u] % a.expert_mod;
    device const Hix2Hi2V6Desc* desc = &reinterpret_cast<device const Hix2Hi2V6Desc*>(a.desc_va)[eid];
    const uint32_t R = desc->r_total;
    const uint32_t K = desc->k_cols;
    if (n0 >= R) return;

    const bool is_soa = (desc->flags & HIX2_HI2V6_FLAG_SOA) != 0u;
    const bool apply_rs = (desc->flags & HIX2_HI2V6_FLAG_APPLY_RS) != 0u;
    const uint32_t n_kt = K >> 4;
    const uint32_t n_rt = R >> 4;
    const uint32_t tid = lid.x;
    const uint32_t wave = tid >> 5;
    const uint32_t lane = tid & 31u;

    device const uint32_t* codes = reinterpret_cast<device const uint32_t*>(desc->codes_va);
    device const uint32_t* tile_off = reinterpret_cast<device const uint32_t*>(desc->tile_off_va);
    device const uint8_t* tile_cid = reinterpret_cast<device const uint8_t*>(desc->tile_cid_va);
    device const float* rs = reinterpret_cast<device const float*>(desc->row_scale_va);
    device const uint32_t* sorted_pairs = reinterpret_cast<device const uint32_t*>(a.sorted_pairs_va);
    device const int8_t* x_base = reinterpret_cast<device const int8_t*>(a.x_i8_va);
    device const float* x_scs = reinterpret_cast<device const float*>(a.x_sc_va);

    threadgroup uint8_t s_p3[128];
    threadgroup uint32_t s_pair[64];
    threadgroup uint64_t s_xrow[64];
    threadgroup float s_xsc[64];
    hix2_v6_init_p3_lds(tid, s_p3);
    threadgroup union {
        struct {
            int8_t X[64][64];
            int8_t W0[64][64];
            int8_t W1[64][64];
        } ab;
        int32_t C[64][64];
    } s_mem;

    constexpr auto mm_desc = matmul2d_descriptor(
        64, 64, 64, false, true, false,
        matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<mm_desc, execution_simdgroups<8>> op;
    tensor<threadgroup int8_t, dextents<int32_t, 2>, tensor_inline> tA(&s_mem.ab.X[0][0], dextents<int32_t, 2>(64, 64));
    tensor<threadgroup int8_t, dextents<int32_t, 2>, tensor_inline> tB0(&s_mem.ab.W0[0][0], dextents<int32_t, 2>(64, 64));
    tensor<threadgroup int8_t, dextents<int32_t, 2>, tensor_inline> tB1(&s_mem.ab.W1[0][0], dextents<int32_t, 2>(64, 64));
    tensor<threadgroup int32_t, dextents<int32_t, 2>, tensor_inline> tC(&s_mem.C[0][0], dextents<int32_t, 2>(64, 64));

    const uint32_t xr = tid >> 2;
    const uint32_t xc = (tid & 3u) * 16u;

    for (uint32_t base_p = 0u; base_p < cnt; base_p += 64u) {
        const uint32_t c_n = min(64u, cnt - base_p);
        if (tid < c_n) {
            const uint32_t p = sorted_pairs[start + base_p + tid];
            const uint32_t xrow = (a.x_src_div > 1u) ? (p / a.x_src_div) : p;
            s_pair[tid] = p;
            s_xrow[tid] = uint64_t(xrow) * K;
            s_xsc[tid] = x_scs[xrow];
        }
        auto cT0 = op.get_destination_cooperative_tensor<decltype(tA), decltype(tB0), int32_t>();
        auto cT1 = op.get_destination_cooperative_tensor<decltype(tA), decltype(tB1), int32_t>();
        #pragma unroll
        for (uint16_t i = 0u; i < cT0.get_capacity(); ++i) {
            if (cT0.is_valid_element(i)) cT0[i] = 0;
        }
        #pragma unroll
        for (uint16_t i = 0u; i < cT1.get_capacity(); ++i) {
            if (cT1.is_valid_element(i)) cT1[i] = 0;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        for (uint32_t kt0 = 0u; kt0 < n_kt; kt0 += 4u) {
            const uint32_t k_abs = kt0 * 16u + xc;
            uint4 xv = uint4(0u);
            if (xr < c_n && k_abs < K) {
                xv = *reinterpret_cast<device const uint4*>(x_base + s_xrow[xr] + k_abs);
            }
            *reinterpret_cast<threadgroup uint4*>(&s_mem.ab.X[xr][xc]) = xv;

            #pragma unroll
            for (uint32_t pass = 0u; pass < 4u; ++pass) {
                const uint32_t ti = pass * 8u + wave; // 0..31: 8 rt x 4 kt
                const uint32_t rt_l = ti >> 2;        // 0..7
                const uint32_t kt_l = ti & 3u;
                const uint32_t rt = (n0 >> 4) + rt_l;
                const uint32_t kt = kt0 + kt_l;
                uint32_t q0 = 0u, q1 = 0u;
                if (rt < n_rt && kt < n_kt) {
                    const uint32_t tile_idx = rt * n_kt + kt;
                    const int cid = is_soa ? desc->uniform_cid : static_cast<int>(tile_cid[tile_idx]);
                    device const uint32_t* tile_ptr = is_soa
                        ? (codes + (uint64_t(rt) * desc->n_words) * n_kt + kt)
                        : (codes + tile_off[tile_idx]);
                    const uint64_t stride = is_soa ? uint64_t(n_kt) : 1ull;
                    hix2_v6_decode_tile_dsv41_w32_lds(tile_ptr, stride, cid, lane, s_p3, q0, q1);
                }
                const uint32_t wr = (rt_l & 3u) * 16u + (lane >> 1);
                const uint32_t wc = kt_l * 16u + (lane & 1u) * 8u;
                if (rt_l < 4u) *reinterpret_cast<threadgroup uint2*>(&s_mem.ab.W0[wr][wc]) = uint2(q0, q1);
                else *reinterpret_cast<threadgroup uint2*>(&s_mem.ab.W1[wr][wc]) = uint2(q0, q1);
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            op.run(tA, tB0, cT0);
            op.run(tA, tB1, cT1);
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }

        cT0.store(tC);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (uint32_t idx = tid; idx < c_n * 64u; idx += 256u) {
            const uint32_t mr = idx >> 6;
            const uint32_t nc = idx & 63u;
            const uint32_t out_r = n0 + nc;
            if (out_r < R) {
                float y = float(s_mem.C[mr][nc]) * s_xsc[mr];
                if (apply_rs) y *= rs[out_r];
                const uint64_t out_idx = uint64_t(s_pair[mr]) * a.out_stride + out_r;
                if (a.out_f32 != 0u) reinterpret_cast<device float*>(a.out_va)[out_idx] = y;
                else reinterpret_cast<device uint16_t*>(a.out_va)[out_idx] = hix2_f2h_bits(y);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        if (n0 + 64u < R) {
            cT1.store(tC);
            threadgroup_barrier(mem_flags::mem_threadgroup);
            for (uint32_t idx = tid; idx < c_n * 64u; idx += 256u) {
                const uint32_t mr = idx >> 6;
                const uint32_t nc = idx & 63u;
                const uint32_t out_r = n0 + 64u + nc;
                if (out_r < R) {
                    float y = float(s_mem.C[mr][nc]) * s_xsc[mr];
                    if (apply_rs) y *= rs[out_r];
                    const uint64_t out_idx = uint64_t(s_pair[mr]) * a.out_stride + out_r;
                    if (a.out_f32 != 0u) reinterpret_cast<device float*>(a.out_va)[out_idx] = y;
                    else reinterpret_cast<device uint16_t*>(a.out_va)[out_idx] = hix2_f2h_bits(y);
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
    }
}

// BM=64 NAX bucketed MoE with 4 SIMDgroups (128 threads) + uint4 X loads + w32_lds
kernel void hix2_v6_moe_nax_bucketed_bm64(
    constant Hix2V6BucketGemvArgs& a [[buffer(0)]],
    uint3 gid [[threadgroup_position_in_grid]],
    uint3 lid [[thread_position_in_threadgroup]]) {
    const uint32_t n0 = gid.x * 64u;
    const uint32_t u = gid.y;
    if (u >= a.max_active_u) return;

    device const uint32_t* act_offs = reinterpret_cast<device const uint32_t*>(a.active_offs_va);
    const uint32_t start = act_offs[u * 2u + 0u];
    const uint32_t cnt = act_offs[u * 2u + 1u];
    if (cnt == 0u) return;

    const uint32_t eid = reinterpret_cast<device const uint32_t*>(a.active_eids_va)[u] % a.expert_mod;
    device const Hix2Hi2V6Desc* desc = &reinterpret_cast<device const Hix2Hi2V6Desc*>(a.desc_va)[eid];
    const uint32_t R = desc->r_total;
    const uint32_t K = desc->k_cols;
    if (n0 >= R) return;

    const bool is_soa = (desc->flags & HIX2_HI2V6_FLAG_SOA) != 0u;
    const bool apply_rs = (desc->flags & HIX2_HI2V6_FLAG_APPLY_RS) != 0u;
    const uint32_t n_kt = K >> 4;
    const uint32_t n_rt = R >> 4;
    const uint32_t tid = lid.x;
    const uint32_t wave = tid >> 5;
    const uint32_t lane = tid & 31u;

    device const uint32_t* codes = reinterpret_cast<device const uint32_t*>(desc->codes_va);
    device const uint32_t* tile_off = reinterpret_cast<device const uint32_t*>(desc->tile_off_va);
    device const uint8_t* tile_cid = reinterpret_cast<device const uint8_t*>(desc->tile_cid_va);
    device const float* rs = reinterpret_cast<device const float*>(desc->row_scale_va);
    device const uint32_t* sorted_pairs = reinterpret_cast<device const uint32_t*>(a.sorted_pairs_va);
    device const int8_t* x_base = reinterpret_cast<device const int8_t*>(a.x_i8_va);
    device const float* x_scs = reinterpret_cast<device const float*>(a.x_sc_va);

    threadgroup uint8_t s_p3[128];
    threadgroup uint32_t s_pair[64];
    threadgroup uint64_t s_xrow[64];
    threadgroup float s_xsc[64];
    hix2_v6_init_p3_lds(tid, s_p3);
    threadgroup union {
        struct {
            int8_t X[64][64];
            int8_t W[64][64];
        } ab;
        int32_t C[64][64];
    } s_mem;

    constexpr auto mm_desc = matmul2d_descriptor(
        64, 64, 64, false, true, false,
        matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<mm_desc, execution_simdgroups<4>> op;
    tensor<threadgroup int8_t, dextents<int32_t, 2>, tensor_inline> tA(&s_mem.ab.X[0][0], dextents<int32_t, 2>(64, 64));
    tensor<threadgroup int8_t, dextents<int32_t, 2>, tensor_inline> tB(&s_mem.ab.W[0][0], dextents<int32_t, 2>(64, 64));
    tensor<threadgroup int32_t, dextents<int32_t, 2>, tensor_inline> tC(&s_mem.C[0][0], dextents<int32_t, 2>(64, 64));

    const uint32_t xr0 = tid >> 2;
    const uint32_t xc = (tid & 3u) * 16u;

    for (uint32_t base_p = 0u; base_p < cnt; base_p += 64u) {
        const uint32_t c_n = min(64u, cnt - base_p);
        if (tid < c_n) {
            const uint32_t p = sorted_pairs[start + base_p + tid];
            const uint32_t xrow = (a.x_src_div > 1u) ? (p / a.x_src_div) : p;
            s_pair[tid] = p;
            s_xrow[tid] = uint64_t(xrow) * K;
            s_xsc[tid] = x_scs[xrow];
        }
        auto cT = op.get_destination_cooperative_tensor<decltype(tA), decltype(tB), int32_t>();
        #pragma unroll
        for (uint16_t i = 0u; i < cT.get_capacity(); ++i) {
            if (cT.is_valid_element(i)) cT[i] = 0;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        for (uint32_t kt0 = 0u; kt0 < n_kt; kt0 += 4u) {
            const uint32_t k_abs = kt0 * 16u + xc;
            #pragma unroll
            for (uint32_t xp = 0u; xp < 2u; ++xp) {
                const uint32_t xr = xp * 32u + xr0;
                uint4 xv = uint4(0u);
                if (xr < c_n && k_abs < K) {
                    xv = *reinterpret_cast<device const uint4*>(x_base + s_xrow[xr] + k_abs);
                }
                *reinterpret_cast<threadgroup uint4*>(&s_mem.ab.X[xr][xc]) = xv;
            }

            #pragma unroll
            for (uint32_t pass = 0u; pass < 4u; ++pass) {
                const uint32_t ti = pass * 4u + wave;
                const uint32_t rt_l = ti >> 2;
                const uint32_t kt_l = ti & 3u;
                const uint32_t rt = (n0 >> 4) + rt_l;
                const uint32_t kt = kt0 + kt_l;
                uint32_t q0 = 0u, q1 = 0u;
                if (rt < n_rt && kt < n_kt) {
                    const uint32_t tile_idx = rt * n_kt + kt;
                    const int cid = is_soa ? desc->uniform_cid : static_cast<int>(tile_cid[tile_idx]);
                    device const uint32_t* tile_ptr = is_soa
                        ? (codes + (uint64_t(rt) * desc->n_words) * n_kt + kt)
                        : (codes + tile_off[tile_idx]);
                    const uint64_t stride = is_soa ? uint64_t(n_kt) : 1ull;
                    hix2_v6_decode_tile_dsv41_w32_lds(tile_ptr, stride, cid, lane, s_p3, q0, q1);
                }
                const uint32_t wr = rt_l * 16u + (lane >> 1);
                const uint32_t wc = kt_l * 16u + (lane & 1u) * 8u;
                *reinterpret_cast<threadgroup uint2*>(&s_mem.ab.W[wr][wc]) = uint2(q0, q1);
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            op.run(tA, tB, cT);
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }

        cT.store(tC);
        threadgroup_barrier(mem_flags::mem_threadgroup);

        for (uint32_t idx = tid; idx < c_n * 64u; idx += 128u) {
            const uint32_t mr = idx >> 6;
            const uint32_t nc = idx & 63u;
            const uint32_t out_r = n0 + nc;
            if (out_r < R) {
                float y = float(s_mem.C[mr][nc]) * s_xsc[mr];
                if (apply_rs) y *= rs[out_r];
                const uint64_t out_idx = uint64_t(s_pair[mr]) * a.out_stride + out_r;
                if (a.out_f32 != 0u) reinterpret_cast<device float*>(a.out_va)[out_idx] = y;
                else reinterpret_cast<device uint16_t*>(a.out_va)[out_idx] = hix2_f2h_bits(y);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
}

// 4-SIMDgroup (128-thread) NAX bucketed MoE with uint4 X loads & w32_lds decode
// Grid: (ceil(R/64), max_active_u, 1), Block: (128, 1, 1)
kernel void hix2_v6_moe_nax_bucketed(
    constant Hix2V6BucketGemvArgs& a [[buffer(0)]],
    uint3 gid [[threadgroup_position_in_grid]],
    uint3 lid [[thread_position_in_threadgroup]]) {
    const uint32_t n0 = gid.x * 64u;
    const uint32_t u = gid.y;
    if (u >= a.max_active_u) return;

    device const uint32_t* act_offs = reinterpret_cast<device const uint32_t*>(a.active_offs_va);
    const uint32_t start = act_offs[u * 2u + 0u];
    const uint32_t cnt = act_offs[u * 2u + 1u];
    if (cnt == 0u) return;

    const uint32_t eid = reinterpret_cast<device const uint32_t*>(a.active_eids_va)[u] % a.expert_mod;
    device const Hix2Hi2V6Desc* desc = &reinterpret_cast<device const Hix2Hi2V6Desc*>(a.desc_va)[eid];
    const uint32_t R = desc->r_total;
    const uint32_t K = desc->k_cols;
    if (n0 >= R) return;

    const bool is_soa = (desc->flags & HIX2_HI2V6_FLAG_SOA) != 0u;
    const bool apply_rs = (desc->flags & HIX2_HI2V6_FLAG_APPLY_RS) != 0u;
    const uint32_t n_kt = K >> 4;
    const uint32_t n_rt = R >> 4;
    const uint32_t tid = lid.x;
    const uint32_t wave = tid >> 5;
    const uint32_t lane = tid & 31u;

    device const uint32_t* codes = reinterpret_cast<device const uint32_t*>(desc->codes_va);
    device const uint32_t* tile_off = reinterpret_cast<device const uint32_t*>(desc->tile_off_va);
    device const uint8_t* tile_cid = reinterpret_cast<device const uint8_t*>(desc->tile_cid_va);
    device const float* rs = reinterpret_cast<device float*>(desc->row_scale_va);
    device const uint32_t* sorted_pairs = reinterpret_cast<device const uint32_t*>(a.sorted_pairs_va);
    device const int8_t* x_base = reinterpret_cast<device const int8_t*>(a.x_i8_va);
    device const float* x_scs = reinterpret_cast<device const float*>(a.x_sc_va);

    threadgroup uint8_t s_p3[128];
    threadgroup uint32_t s_pair[32];
    threadgroup uint64_t s_xrow[32];
    threadgroup float s_xsc[32];
    hix2_v6_init_p3_lds(tid, s_p3);
    threadgroup union {
        struct {
            int8_t X[32][64];
            int8_t W[64][64];
        } ab;
        int32_t C[32][64];
    } s_mem;

    constexpr auto mm_desc = matmul2d_descriptor(
        32, 64, 64, false, true, false,
        matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<mm_desc, execution_simdgroups<4>> op;
    tensor<threadgroup int8_t, dextents<int32_t, 2>, tensor_inline> tA(&s_mem.ab.X[0][0], dextents<int32_t, 2>(64, 32));
    tensor<threadgroup int8_t, dextents<int32_t, 2>, tensor_inline> tB(&s_mem.ab.W[0][0], dextents<int32_t, 2>(64, 64));
    tensor<threadgroup int32_t, dextents<int32_t, 2>, tensor_inline> tC(&s_mem.C[0][0], dextents<int32_t, 2>(64, 32));

    const uint32_t xr = tid >> 2;
    const uint32_t xc = (tid & 3u) * 16u;

    for (uint32_t base_p = 0u; base_p < cnt; base_p += 32u) {
        const uint32_t c_n = min(32u, cnt - base_p);
        if (tid < c_n) {
            const uint32_t p = sorted_pairs[start + base_p + tid];
            const uint32_t xrow = (a.x_src_div > 1u) ? (p / a.x_src_div) : p;
            s_pair[tid] = p;
            s_xrow[tid] = uint64_t(xrow) * K;
            s_xsc[tid] = x_scs[xrow];
        }
        auto cT = op.get_destination_cooperative_tensor<decltype(tA), decltype(tB), int32_t>();
        #pragma unroll
        for (uint16_t i = 0u; i < cT.get_capacity(); ++i) {
            if (cT.is_valid_element(i)) cT[i] = 0;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        for (uint32_t kt0 = 0u; kt0 < n_kt; kt0 += 4u) {
            const uint32_t k_abs = kt0 * 16u + xc;
            uint4 xv = uint4(0u);
            if (xr < c_n && k_abs < K) {
                xv = *reinterpret_cast<device const uint4*>(x_base + s_xrow[xr] + k_abs);
            }
            *reinterpret_cast<threadgroup uint4*>(&s_mem.ab.X[xr][xc]) = xv;

            #pragma unroll
            for (uint32_t pass = 0u; pass < 4u; ++pass) {
                const uint32_t ti = pass * 4u + wave;
                const uint32_t rt_l = ti >> 2;
                const uint32_t kt_l = ti & 3u;
                const uint32_t rt = (n0 >> 4) + rt_l;
                const uint32_t kt = kt0 + kt_l;
                uint32_t q0 = 0u, q1 = 0u;
                if (rt < n_rt && kt < n_kt) {
                    const uint32_t tile_idx = rt * n_kt + kt;
                    const int cid = is_soa ? desc->uniform_cid : static_cast<int>(tile_cid[tile_idx]);
                    device const uint32_t* tile_ptr = is_soa
                        ? (codes + (uint64_t(rt) * desc->n_words) * n_kt + kt)
                        : (codes + tile_off[tile_idx]);
                    const uint64_t stride = is_soa ? uint64_t(n_kt) : 1ull;
                    hix2_v6_decode_tile_dsv41_w32_lds(tile_ptr, stride, cid, lane, s_p3, q0, q1);
                }
                const uint32_t wr = rt_l * 16u + (lane >> 1);
                const uint32_t wc = kt_l * 16u + (lane & 1u) * 8u;
                *reinterpret_cast<threadgroup uint2*>(&s_mem.ab.W[wr][wc]) = uint2(q0, q1);
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            op.run(tA, tB, cT);
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }

        cT.store(tC);
        threadgroup_barrier(mem_flags::mem_threadgroup);

        for (uint32_t idx = tid; idx < c_n * 64u; idx += 128u) {
            const uint32_t mr = idx >> 6;
            const uint32_t nc = idx & 63u;
            const uint32_t out_r = n0 + nc;
            if (out_r < R) {
                float y = float(s_mem.C[mr][nc]) * s_xsc[mr];
                if (apply_rs) y *= rs[out_r];
                const uint64_t out_idx = uint64_t(s_pair[mr]) * a.out_stride + out_r;
                if (a.out_f32 != 0u) reinterpret_cast<device float*>(a.out_va)[out_idx] = y;
                else reinterpret_cast<device uint16_t*>(a.out_va)[out_idx] = hix2_f2h_bits(y);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
}

// Batched grouped wo_a decode GEMV (m=1..8): eliminates strided_copy_2d + 8x dispatch!
// Grid: (ceil(R/16), o_groups, 1), Block: (512, 1, 1); expert_mod == o_groups; xrow = m * o_groups + gid.y.
kernel void hix2_v6_wo_a_dsv41_sk16_m8(
    constant Hix2V5GemvA8Args& a [[buffer(0)]],
    uint3 gid [[threadgroup_position_in_grid]],
    uint3 lid [[thread_position_in_threadgroup]]) {
    const uint32_t rt = gid.x;
    const uint32_t g = gid.y;
    const uint32_t groups = max(a.expert_mod, 1u);
    const uint32_t m_cnt = min(a.m_tokens, 8u);
    if (g >= groups || m_cnt == 0u) return;

    device const Hix2Hi2V6Desc* desc = &reinterpret_cast<device const Hix2Hi2V6Desc*>(a.desc_va)[g];
    const uint32_t R = desc->r_total;
    const uint32_t K = desc->k_cols;
    if (rt * 16u >= R) return;

    const uint32_t tid = lid.x;
    const uint32_t wave = tid >> 5;
    const uint32_t lane = tid & 31u;
    const uint32_t row_in_tile = lane >> 1;
    const uint32_t half_in_row = lane & 1u;
    const uint32_t r_abs = rt * 16u + row_in_tile;

    const bool is_soa = (desc->flags & HIX2_HI2V6_FLAG_SOA) != 0u;
    const bool apply_rs = (desc->flags & HIX2_HI2V6_FLAG_APPLY_RS) != 0u;
    const bool has_blk = (desc->blk_scale_va != 0ull) && (desc->blk_k > 0u);
    const uint32_t n_kt = K >> 4;
    const uint32_t tiles_per_blk = has_blk ? (desc->blk_k >> 4) : 0u;
    const uint32_t n_blk = has_blk ? (K / desc->blk_k) : 0u;

    device const uint32_t* codes = reinterpret_cast<device const uint32_t*>(desc->codes_va);
    device const uint32_t* tile_off = reinterpret_cast<device const uint32_t*>(desc->tile_off_va);
    device const uint8_t* tile_cid = reinterpret_cast<device const uint8_t*>(desc->tile_cid_va);
    device const uint16_t* blk_sc = reinterpret_cast<device const uint16_t*>(desc->blk_scale_va);
    device const int8_t* x_base = reinterpret_cast<device const int8_t*>(a.x_i8_va);
    device const float* x_scs = reinterpret_cast<device const float*>(a.x_sc_va);

    threadgroup uint8_t s_p3[128];
    threadgroup float s_acc[8][16][16];
    hix2_v6_init_p3_lds(tid, s_p3);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float f_acc[8] = { 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f };
    int32_t blk_acc[8] = { 0, 0, 0, 0, 0, 0, 0, 0 };

    for (uint32_t kt = wave; kt < n_kt; kt += 16u) {
        const uint32_t tile_idx = rt * n_kt + kt;
        const int cid = is_soa ? desc->uniform_cid : static_cast<int>(tile_cid[tile_idx]);
        device const uint32_t* tile_ptr = is_soa
            ? (codes + (uint64_t(rt) * desc->n_words) * n_kt + kt)
            : (codes + tile_off[tile_idx]);
        const uint64_t stride = is_soa ? uint64_t(n_kt) : 1ull;

        uint32_t q0 = 0u, q1 = 0u;
        hix2_v6_decode_tile_dsv41_w32_lds(tile_ptr, stride, cid, lane, s_p3, q0, q1);
        const float bs = (has_blk && r_abs < R)
            ? hix2_h_bits2f(blk_sc[uint64_t(r_abs) * n_blk + (kt / tiles_per_blk)])
            : 1.0f;

        const uint64_t x_k_off = (uint64_t(kt) * 4u + half_in_row * 2u) * 4ull;
        for (uint32_t m = 0u; m < m_cnt; ++m) {
            const uint32_t xrow = m * groups + g;
            const uint2 x01 = *reinterpret_cast<device const uint2*>(x_base + uint64_t(xrow) * K + x_k_off);
            int32_t d = hix2_dot_i8x4_s16(q0, x01.x, 0);
            d = hix2_dot_i8x4_s16(q1, x01.y, d);
            if (has_blk) f_acc[m] = fma(float(d), bs, f_acc[m]);
            else blk_acc[m] += d;
        }
    }

    for (uint32_t m = 0u; m < m_cnt; ++m) {
        const float wave_val = has_blk ? f_acc[m] : float(blk_acc[m]);
        const float pair_sum = wave_val + simd_shuffle_xor(wave_val, 1u);
        if (half_in_row == 0u) s_acc[m][wave][row_in_tile] = pair_sum;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (tid < m_cnt * 16u) {
        const uint32_t m = tid >> 4;
        const uint32_t r = tid & 15u;
        const uint32_t out_r = rt * 16u + r;
        if (out_r < R) {
            const float rs = apply_rs ? reinterpret_cast<device const float*>(desc->row_scale_va)[out_r] : 1.0f;
            float sum = 0.0f;
            #pragma unroll
            for (uint32_t w = 0u; w < 16u; ++w) sum += s_acc[m][w][r];
            const uint32_t xrow = m * groups + g;
            const float y = sum * x_scs[xrow] * rs;
            const uint64_t out_idx = uint64_t(xrow) * a.out_stride + out_r;
            if (a.out_f32 != 0u) reinterpret_cast<device float*>(a.out_va)[out_idx] = y;
            else reinterpret_cast<device uint16_t*>(a.out_va)[out_idx] = hix2_f2h_bits(y);
        }
    }
}

// Batched grouped wo_a prefill TG-NAX 64x64: Grid (ceil(R/64), ceil(M/64), o_groups), Block (256, 1, 1).
kernel void hix2_v6_wo_a_tg_nax_64x64(
    constant Hix2V5GemvA8Args& a [[buffer(0)]],
    uint3 gid [[threadgroup_position_in_grid]],
    uint3 lid [[thread_position_in_threadgroup]]) {
    const uint32_t n0 = gid.x * 64u;
    const uint32_t m0 = gid.y * 64u;
    const uint32_t g = gid.z;
    const uint32_t groups = max(a.expert_mod, 1u);
    if (m0 >= a.m_tokens || g >= groups) return;

    device const Hix2Hi2V6Desc* desc = &reinterpret_cast<device const Hix2Hi2V6Desc*>(a.desc_va)[g];
    const uint32_t R = desc->r_total;
    const uint32_t K = desc->k_cols;
    if (n0 >= R) return;

    const bool is_soa = (desc->flags & HIX2_HI2V6_FLAG_SOA) != 0u;
    const bool apply_rs = (desc->flags & HIX2_HI2V6_FLAG_APPLY_RS) != 0u;
    const uint32_t n_kt = K >> 4;
    const uint32_t n_rt = R >> 4;
    const uint32_t tid = lid.x;
    const uint32_t wave = tid >> 5;
    const uint32_t lane = tid & 31u;

    device const uint32_t* codes = reinterpret_cast<device const uint32_t*>(desc->codes_va);
    device const uint32_t* tile_off = reinterpret_cast<device const uint32_t*>(desc->tile_off_va);
    device const uint8_t* tile_cid = reinterpret_cast<device const uint8_t*>(desc->tile_cid_va);
    device const int8_t* x_base = reinterpret_cast<device const int8_t*>(a.x_i8_va);

    threadgroup uint8_t s_p3[128];
    hix2_v6_init_p3_lds(tid, s_p3);
    threadgroup union {
        struct {
            int8_t X[64][64];
            int8_t W[64][64];
        } ab;
        int32_t C[64][64];
    } s_mem;

    constexpr auto mm_desc = matmul2d_descriptor(
        64, 64, 64, false, true, false,
        matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<mm_desc, execution_simdgroups<8>> op;
    tensor<threadgroup int8_t, dextents<int32_t, 2>, tensor_inline> tA(&s_mem.ab.X[0][0], dextents<int32_t, 2>(64, 64));
    tensor<threadgroup int8_t, dextents<int32_t, 2>, tensor_inline> tB(&s_mem.ab.W[0][0], dextents<int32_t, 2>(64, 64));
    auto cT = op.get_destination_cooperative_tensor<decltype(tA), decltype(tB), int32_t>();
    #pragma unroll
    for (uint16_t i = 0u; i < cT.get_capacity(); ++i) {
        if (cT.is_valid_element(i)) cT[i] = 0;
    }

    const uint32_t xr = tid >> 2;
    const uint32_t xc = (tid & 3u) * 16u;
    for (uint32_t kt0 = 0u; kt0 < n_kt; kt0 += 4u) {
        const uint32_t k_abs = kt0 * 16u + xc;
        uint4 xv = uint4(0u);
        if (m0 + xr < a.m_tokens && k_abs < K) {
            const uint32_t xrow = (m0 + xr) * groups + g;
            xv = *reinterpret_cast<device const uint4*>(x_base + uint64_t(xrow) * K + k_abs);
        }
        *reinterpret_cast<threadgroup uint4*>(&s_mem.ab.X[xr][xc]) = xv;

        #pragma unroll
        for (uint32_t pass = 0u; pass < 2u; ++pass) {
            const uint32_t ti = pass * 8u + wave;
            const uint32_t rt_l = ti >> 2;
            const uint32_t kt_l = ti & 3u;
            const uint32_t rt = (n0 >> 4) + rt_l;
            const uint32_t kt = kt0 + kt_l;
            uint32_t q0 = 0u, q1 = 0u;
            if (rt < n_rt && kt < n_kt) {
                const uint32_t tile_idx = rt * n_kt + kt;
                const int cid = is_soa ? desc->uniform_cid : static_cast<int>(tile_cid[tile_idx]);
                device const uint32_t* tile_ptr = is_soa
                    ? (codes + (uint64_t(rt) * desc->n_words) * n_kt + kt)
                    : (codes + tile_off[tile_idx]);
                const uint64_t stride = is_soa ? uint64_t(n_kt) : 1ull;
                hix2_v6_decode_tile_dsv41_w32_lds(tile_ptr, stride, cid, lane, s_p3, q0, q1);
            }
            const uint32_t wr = rt_l * 16u + (lane >> 1);
            const uint32_t wc = kt_l * 16u + (lane & 1u) * 8u;
            *reinterpret_cast<threadgroup uint2*>(&s_mem.ab.W[wr][wc]) = uint2(q0, q1);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        op.run(tA, tB, cT);
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    tensor<threadgroup int32_t, dextents<int32_t, 2>, tensor_inline> tC(&s_mem.C[0][0], dextents<int32_t, 2>(64, 64));
    cT.store(tC);
    threadgroup_barrier(mem_flags::mem_threadgroup);

    device const float* x_sc = reinterpret_cast<device const float*>(a.x_sc_va);
    device const float* rs = reinterpret_cast<device const float*>(desc->row_scale_va);
    for (uint32_t idx = tid; idx < 64u * 64u; idx += 256u) {
        const uint32_t mr = idx >> 6;
        const uint32_t nc = idx & 63u;
        const uint32_t gm = m0 + mr;
        const uint32_t gn = n0 + nc;
        if (gm < a.m_tokens && gn < R) {
            const uint32_t xrow = gm * groups + g;
            float y = float(s_mem.C[mr][nc]) * x_sc[xrow];
            if (apply_rs) y *= rs[gn];
            const uint64_t oidx = uint64_t(xrow) * a.out_stride + gn;
            if (a.out_f32 != 0u) reinterpret_cast<device float*>(a.out_va)[oidx] = y;
            else reinterpret_cast<device uint16_t*>(a.out_va)[oidx] = hix2_f2h_bits(y);
        }
    }
}
#endif

// ---------------------------------------------------------------------------
// 3. Two-Pass Prefill: Pass 1 (Decode HI2 v6 tiles -> int8[ns, K])
//    Grid: (n_rt_chunk * n_kt, 1, 1), Block: (32, 1, 1) -> 1 SIMDgroup per tile!
//    Also supports 256-thread blocks from `decodeGridX` (8 SIMDgroups/CTA).
// ---------------------------------------------------------------------------
static inline void hix2_v6_decode_to_i8_impl(
    constant Hix2V6DecodeToI8Args& a,
    uint3 gid,
    uint3 lid,
    threadgroup const uint8_t* s_p3) {
    device const Hix2Hi2V6Desc* desc = reinterpret_cast<device const Hix2Hi2V6Desc*>(a.desc_va);
    const bool no_cb3 = (desc->flags & HIX2_HI2V6_FLAG_HAS_CB3) == 0u;
    const uint32_t tile_global = gid.x * 8u + (lid.x >> 5);
    const uint32_t n_kt = a.n_kt;
    const uint32_t n_rt = a.ns >> 4;
    if (tile_global >= n_rt * n_kt) return;

    const uint32_t rt_local = tile_global / n_kt;
    const uint32_t kt = tile_global % n_kt;
    const uint32_t rt = (a.r0 >> 4) + rt_local;
    const uint32_t lane = lid.x & 31u;
    const bool is_soa = (desc->flags & HIX2_HI2V6_FLAG_SOA) != 0u;

    device const uint32_t* codes = reinterpret_cast<device const uint32_t*>(desc->codes_va);
    device const uint32_t* tile_off = reinterpret_cast<device const uint32_t*>(desc->tile_off_va);
    device const uint8_t* tile_cid = reinterpret_cast<device const uint8_t*>(desc->tile_cid_va);

    const uint32_t tile_idx = rt * n_kt + kt;
    const int cid = is_soa ? desc->uniform_cid : static_cast<int>(tile_cid[tile_idx]);
    device const uint32_t* tile_ptr = is_soa
        ? (codes + (uint64_t(rt) * desc->n_words) * n_kt + kt)
        : (codes + tile_off[tile_idx]);
    const uint64_t stride = is_soa ? uint64_t(n_kt) : 1ull;

    const bool use_dsv41_tile = no_cb3 &&
        (cid == 1 || cid == 2 || cid == 5 || cid == 6 ||
         cid == 17 || cid == 23 || cid == 33 || cid == 38);
    uint32_t q0 = 0u, q1 = 0u;
    if (use_dsv41_tile) {
        hix2_v6_decode_tile_dsv41_w32_lds(tile_ptr, stride, cid, lane, s_p3, q0, q1);
    } else {
        hix2_v6_decode_tile_coop_w32(desc, tile_ptr, stride, cid, lane, q0, q1);
    }

    const uint32_t K = n_kt * 16u;
    const uint32_t row_l = rt_local * 16u + (lane >> 1);
    const uint32_t col_base = kt * 16u + (lane & 1u) * 8u;
    device uint32_t* out_u32 = reinterpret_cast<device uint32_t*>(
        reinterpret_cast<device int8_t*>(a.out_i8_va) + uint64_t(row_l) * K + col_base);
    *reinterpret_cast<device uint2*>(out_u32) = uint2(q0, q1);
}

kernel void hix2_v6_decode_to_i8_nosoa(
    constant Hix2V6DecodeToI8Args& a [[buffer(0)]],
    uint3 gid [[threadgroup_position_in_grid]],
    uint3 lid [[thread_position_in_threadgroup]]) {
    threadgroup uint8_t s_p3[128];
    hix2_v6_init_p3_lds(lid.x, s_p3);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    hix2_v6_decode_to_i8_impl(a, gid, lid, s_p3);
}

kernel void hix2_v6_decode_to_i8_soa(
    constant Hix2V6DecodeToI8Args& a [[buffer(0)]],
    uint3 gid [[threadgroup_position_in_grid]],
    uint3 lid [[thread_position_in_threadgroup]]) {
    threadgroup uint8_t s_p3[128];
    hix2_v6_init_p3_lds(lid.x, s_p3);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    hix2_v6_decode_to_i8_impl(a, gid, lid, s_p3);
}

// ---------------------------------------------------------------------------
// 4. Two-Pass Prefill Pass 2: NAX (`mpp::tensor_ops::matmul2d` int8*int8->int32)
//    with `simdgroup_half8x8` fallback for M3/M4/fallback paths.
//    Grid: (ceil(ns/32), ceil(M/64), 1), Block: (128, 1, 1) (4 SIMDgroups)
// ---------------------------------------------------------------------------
kernel void hix2_v6_pf_nax_64x32(
    constant Hix2V6PfDot4Args& a [[buffer(0)]],
    uint3 gid [[threadgroup_position_in_grid]],
    uint3 lid [[thread_position_in_threadgroup]]) {
    const uint32_t m0 = gid.y * 64u;
    const uint32_t n0 = gid.x * 32u;
    if (m0 >= a.M || n0 >= a.ns) return;

    const bool apply_rs = (a.flags & HIX2_V6_PF_FLAG_APPLY_RS) != 0u;
    const bool out_f32 = (a.flags & HIX2_V6_PF_FLAG_OUT_F32) != 0u;
    const bool has_blk = (a.blk_scale_va != 0ull) && (a.blk_k > 0u);
    const uint32_t K = a.K;

#if HIX2_HAS_NAX_TENSOR_OPS
    if (!has_blk && ((K & 31u) == 0u)) {
        // Fast NAX path: int8[M, K] * int8[ns, K]^T -> int32[64, 32] in cooperative_tensor
        device int8_t* x_q = reinterpret_cast<device int8_t*>(a.x_q_va);
        device int8_t* w_i8 = reinterpret_cast<device int8_t*>(a.w_i8_va);
        tensor<device int8_t, dextents<int32_t, 2>, tensor_inline> tA(x_q, dextents<int32_t, 2>(int(K), int(a.M)));
        tensor<device int8_t, dextents<int32_t, 2>, tensor_inline> tB(w_i8, dextents<int32_t, 2>(int(K), int(a.ns)));
        constexpr auto desc = matmul2d_descriptor(
            64, 32, static_cast<int>(dynamic_extent), false, true, false,
            matmul2d_descriptor::mode::multiply);
        matmul2d<desc, execution_simdgroups<4>> op;
        auto mA = tA.slice(0, int(m0));
        auto mB = tB.slice(0, int(n0));
        auto cT = op.get_destination_cooperative_tensor<decltype(mA), decltype(mB), int32_t>();
        #pragma unroll
        for (uint16_t i = 0u; i < cT.get_capacity(); ++i) {
            if (cT.is_valid_element(i)) cT[i] = 0;
        }
        op.run(mA, mB, cT);

        threadgroup int32_t s_c[64][32];
        tensor<threadgroup int32_t, dextents<int32_t, 2>, tensor_inline> tS(&s_c[0][0], dextents<int32_t, 2>(32, 64));
        cT.store(tS);
        threadgroup_barrier(mem_flags::mem_threadgroup);

        device const float* x_sc = reinterpret_cast<device const float*>(a.x_sc_va);
        device const float* rs = reinterpret_cast<device const float*>(a.row_scale_va);
        const uint32_t tid = lid.x;
        for (uint32_t idx = tid; idx < 64u * 32u; idx += 128u) {
            const uint32_t mr = idx >> 5;
            const uint32_t nc = idx & 31u;
            const uint32_t gm = m0 + mr;
            const uint32_t gn = n0 + nc;
            if (gm < a.M && gn < a.ns) {
                float y = float(s_c[mr][nc]);
                if (x_sc != nullptr) y *= x_sc[gm];
                if (apply_rs && rs != nullptr) y *= rs[gn];
                const uint64_t oidx = uint64_t(gm) * a.out_stride + gn;
                if (out_f32) reinterpret_cast<device float*>(a.out_va)[oidx] = y;
                else reinterpret_cast<device uint16_t*>(a.out_va)[oidx] = hix2_f2h_bits(y);
            }
        }
        return;
    }
#endif

    // Portable scalar/simd fallback (also handles sub-row blk_scale)
    device const int8_t* x_q = reinterpret_cast<device const int8_t*>(a.x_q_va);
    device const int8_t* w_i8 = reinterpret_cast<device const int8_t*>(a.w_i8_va);
    device const float* x_sc = reinterpret_cast<device const float*>(a.x_sc_va);
    device const float* rs = reinterpret_cast<device const float*>(a.row_scale_va);
    device const uint16_t* bs = reinterpret_cast<device const uint16_t*>(a.blk_scale_va);
    const uint32_t tid = lid.x;
    for (uint32_t idx = tid; idx < 64u * 32u; idx += 128u) {
        const uint32_t mr = idx >> 5;
        const uint32_t nc = idx & 31u;
        const uint32_t gm = m0 + mr;
        const uint32_t gn = n0 + nc;
        if (gm < a.M && gn < a.ns) {
            float acc_f = 0.0f;
            if (has_blk) {
                for (uint32_t b = 0u; b < a.n_blk; ++b) {
                    int32_t ba = 0;
                    const uint32_t k0 = b * a.blk_k;
                    for (uint32_t k = 0u; k < a.blk_k; ++k) {
                        ba += int32_t(x_q[uint64_t(gm) * K + k0 + k]) * int32_t(w_i8[uint64_t(gn) * K + k0 + k]);
                    }
                    acc_f = fma(float(ba), hix2_h_bits2f(bs[uint64_t(gn) * a.n_blk + b]), acc_f);
                }
            } else {
                device const uint32_t* xr = reinterpret_cast<device const uint32_t*>(x_q + uint64_t(gm) * K);
                device const uint32_t* wr = reinterpret_cast<device const uint32_t*>(w_i8 + uint64_t(gn) * K);
                int32_t ia = 0;
                for (uint32_t k4 = 0u; k4 < (K >> 2); ++k4) {
                    ia = hix2_dot_i8x4(wr[k4], xr[k4], ia);
                }
                acc_f = float(ia);
            }
            if (x_sc != nullptr) acc_f *= x_sc[gm];
            if (apply_rs && rs != nullptr) acc_f *= rs[gn];
            const uint64_t oidx = uint64_t(gm) * a.out_stride + gn;
            if (out_f32) reinterpret_cast<device float*>(a.out_va)[oidx] = acc_f;
            else reinterpret_cast<device uint16_t*>(a.out_va)[oidx] = hix2_f2h_bits(acc_f);
        }
    }
}

// 4b. Two-Pass Prefill Pass 2 (Wide 64x64 NAX tile):
//     Grid: (ceil(ns/64), ceil(M/64), 1), Block: (128, 1, 1) (4 SIMDgroups)
kernel void hix2_v6_pf_nax_64x64(
    constant Hix2V6PfDot4Args& a [[buffer(0)]],
    uint3 gid [[threadgroup_position_in_grid]],
    uint3 lid [[thread_position_in_threadgroup]]) {
    const uint32_t m0 = gid.y * 64u;
    const uint32_t n0 = gid.x * 64u;
    if (m0 >= a.M || n0 >= a.ns) return;

    const bool apply_rs = (a.flags & HIX2_V6_PF_FLAG_APPLY_RS) != 0u;
    const bool out_f32 = (a.flags & HIX2_V6_PF_FLAG_OUT_F32) != 0u;
    const bool has_blk = (a.blk_scale_va != 0ull) && (a.blk_k > 0u);
    const uint32_t K = a.K;

#if HIX2_HAS_NAX_TENSOR_OPS
    if (!has_blk && ((K & 31u) == 0u)) {
        device int8_t* x_q = reinterpret_cast<device int8_t*>(a.x_q_va);
        device int8_t* w_i8 = reinterpret_cast<device int8_t*>(a.w_i8_va);
        tensor<device int8_t, dextents<int32_t, 2>, tensor_inline> tA(x_q, dextents<int32_t, 2>(int(K), int(a.M)));
        tensor<device int8_t, dextents<int32_t, 2>, tensor_inline> tB(w_i8, dextents<int32_t, 2>(int(K), int(a.ns)));
        constexpr auto desc = matmul2d_descriptor(
            64, 64, static_cast<int>(dynamic_extent), false, true, false,
            matmul2d_descriptor::mode::multiply);
        matmul2d<desc, execution_simdgroups<4>> op;
        auto mA = tA.slice(0, int(m0));
        auto mB = tB.slice(0, int(n0));
        auto cT = op.get_destination_cooperative_tensor<decltype(mA), decltype(mB), int32_t>();
        #pragma unroll
        for (uint16_t i = 0u; i < cT.get_capacity(); ++i) {
            if (cT.is_valid_element(i)) cT[i] = 0;
        }
        op.run(mA, mB, cT);

        threadgroup int32_t s_c[64][64];
        tensor<threadgroup int32_t, dextents<int32_t, 2>, tensor_inline> tS(&s_c[0][0], dextents<int32_t, 2>(64, 64));
        cT.store(tS);
        threadgroup_barrier(mem_flags::mem_threadgroup);

        device const float* x_sc = reinterpret_cast<device const float*>(a.x_sc_va);
        device const float* rs = reinterpret_cast<device const float*>(a.row_scale_va);
        const uint32_t tid = lid.x;
        for (uint32_t idx = tid; idx < 64u * 64u; idx += 128u) {
            const uint32_t mr = idx >> 6;
            const uint32_t nc = idx & 63u;
            const uint32_t gm = m0 + mr;
            const uint32_t gn = n0 + nc;
            if (gm < a.M && gn < a.ns) {
                float y = float(s_c[mr][nc]);
                if (x_sc != nullptr) y *= x_sc[gm];
                if (apply_rs && rs != nullptr) y *= rs[gn];
                const uint64_t oidx = uint64_t(gm) * a.out_stride + gn;
                if (out_f32) reinterpret_cast<device float*>(a.out_va)[oidx] = y;
                else reinterpret_cast<device uint16_t*>(a.out_va)[oidx] = hix2_f2h_bits(y);
            }
        }
        return;
    }
#endif

    device const int8_t* x_q = reinterpret_cast<device const int8_t*>(a.x_q_va);
    device const int8_t* w_i8 = reinterpret_cast<device const int8_t*>(a.w_i8_va);
    device const float* x_sc = reinterpret_cast<device const float*>(a.x_sc_va);
    device const float* rs = reinterpret_cast<device const float*>(a.row_scale_va);
    device const uint16_t* bs = reinterpret_cast<device const uint16_t*>(a.blk_scale_va);
    const uint32_t tid = lid.x;
    for (uint32_t idx = tid; idx < 64u * 64u; idx += 128u) {
        const uint32_t mr = idx >> 6;
        const uint32_t nc = idx & 63u;
        const uint32_t gm = m0 + mr;
        const uint32_t gn = n0 + nc;
        if (gm < a.M && gn < a.ns) {
            float acc_f = 0.0f;
            if (has_blk) {
                for (uint32_t b = 0u; b < a.n_blk; ++b) {
                    int32_t ba = 0;
                    const uint32_t k0 = b * a.blk_k;
                    for (uint32_t k = 0u; k < a.blk_k; ++k) {
                        ba += int32_t(x_q[uint64_t(gm) * K + k0 + k]) * int32_t(w_i8[uint64_t(gn) * K + k0 + k]);
                    }
                    acc_f = fma(float(ba), hix2_h_bits2f(bs[uint64_t(gn) * a.n_blk + b]), acc_f);
                }
            } else {
                device const uint32_t* xr = reinterpret_cast<device const uint32_t*>(x_q + uint64_t(gm) * K);
                device const uint32_t* wr = reinterpret_cast<device const uint32_t*>(w_i8 + uint64_t(gn) * K);
                int32_t ia = 0;
                for (uint32_t k4 = 0u; k4 < (K >> 2); ++k4) {
                    ia = hix2_dot_i8x4(wr[k4], xr[k4], ia);
                }
                acc_f = float(ia);
            }
            if (x_sc != nullptr) acc_f *= x_sc[gm];
            if (apply_rs && rs != nullptr) acc_f *= rs[gn];
            const uint64_t oidx = uint64_t(gm) * a.out_stride + gn;
            if (out_f32) reinterpret_cast<device float*>(a.out_va)[oidx] = acc_f;
            else reinterpret_cast<device uint16_t*>(a.out_va)[oidx] = hix2_f2h_bits(acc_f);
        }
    }
}

// ---------------------------------------------------------------------------
// 5. Row-Scale & Outer-SVH Output Unrotation
// ---------------------------------------------------------------------------
kernel void hix2_v6_mul_row_scale(
    constant Hix2V6MulRowScaleArgs& a [[buffer(0)]],
    uint3 gid [[threadgroup_position_in_grid]],
    uint3 lid [[thread_position_in_threadgroup]]) {
    const uint32_t idx = gid.x * 256u + lid.x;
    const uint32_t total = a.m_tokens * a.n_cols;
    if (idx >= total) return;
    const uint32_t m = idx / a.n_cols;
    const uint32_t c = idx % a.n_cols;
    const float rs = reinterpret_cast<device const float*>(a.row_scale_va)[c];
    const uint64_t o = uint64_t(m) * a.out_stride + c;
    if (a.is_f32 != 0u) {
        device float* p = reinterpret_cast<device float*>(a.inout_va);
        p[o] *= rs;
    } else {
        device uint16_t* p = reinterpret_cast<device uint16_t*>(a.inout_va);
        p[o] = hix2_f2h_bits(hix2_h_bits2f(p[o]) * rs);
    }
}

struct Hix2V6UnrotOut128ArgsMetal {
    uint64_t in_va;
    uint64_t out_va;
    uint64_t row_scale_va;
    uint32_t m_tokens;
    uint32_t n_cols;
    uint32_t row_off;
    uint32_t seed;
    uint32_t is_f32;
    uint32_t out_stride;
};

kernel void hix2_v6_unrot_out_128(
    constant Hix2V6UnrotOut128ArgsMetal& a [[buffer(0)]],
    uint3 gid [[threadgroup_position_in_grid]],
    uint3 lid [[thread_position_in_threadgroup]]) {
    const uint32_t wave_idx = gid.x * 2u + (lid.x >> 5);
    const uint32_t tiles_per_tok = a.n_cols >> 7;
    if (wave_idx >= a.m_tokens * tiles_per_tok) return;

    const uint32_t m = wave_idx / tiles_per_tok;
    const uint32_t tile = wave_idx % tiles_per_tok;
    const uint32_t lane = lid.x & 31u;

    const uint32_t col0 = tile * 128u;
    const uint32_t stride = (a.out_stride > 0u) ? a.out_stride : a.n_cols;
    const uint64_t base = uint64_t(m) * stride + col0;
    const uint32_t i0 = lane * 4u;
    float fv[4];
    #pragma unroll
    for (uint32_t p = 0u; p < 4u; ++p) {
        fv[p] = (a.is_f32 != 0u)
            ? reinterpret_cast<device const float*>(a.in_va)[base + i0 + p]
            : hix2_h_bits2f(reinterpret_cast<device const uint16_t*>(a.in_va)[base + i0 + p]);
    }
    hix2_metal::kir_metal_fwht128_norm_reg(lane, fv[0], fv[1], fv[2], fv[3]);
    device const float* rs_ptr = reinterpret_cast<device const float*>(a.row_scale_va);
    #pragma unroll
    for (uint32_t p = 0u; p < 4u; ++p) {
        const uint32_t c = col0 + i0 + p;
        float v = fv[p] * hix2_metal::kir_metal_pw_sign_f32(a.row_off + c, a.seed);
        if (rs_ptr != nullptr) v *= rs_ptr[c];
        if (a.is_f32 != 0u) reinterpret_cast<device float*>(a.out_va)[base + i0 + p] = v;
        else reinterpret_cast<device uint16_t*>(a.out_va)[base + i0 + p] = hix2_f2h_bits(v);
    }
}

// Coalesced SoA HI2 v6.2 decode GEMV (Grid: (ceil(R/16), m_tokens, 1), Block: (128, 1, 1)).
// Zero LDS + zero barriers for plain8 (cid==23); 2 KB LDS uint4-coalesced + register-LUT for HI2 SoA.
kernel void hix2_v6_gemv_a8_dsv41_soa_u4(
    constant Hix2V5GemvA8Args& a [[buffer(0)]],
    uint3 gid [[threadgroup_position_in_grid]],
    uint3 lid [[thread_position_in_threadgroup]]) {
    const uint32_t rt = gid.x;
    const uint32_t m_idx = gid.y;
    if (m_idx >= a.m_tokens) return;

    uint32_t eid = 0u;
    if (a.router_ids_va != 0ull) {
        const uint32_t raw_eid = reinterpret_cast<device const uint32_t*>(a.router_ids_va)[m_idx];
        if (raw_eid == HIX2_MOE_SKIP_EID) return;
        eid = raw_eid % a.expert_mod;
    } else if (a.expert_mod > 1u) {
        eid = m_idx % a.expert_mod;
    }

    device const Hix2Hi2V6Desc* desc = &reinterpret_cast<device const Hix2Hi2V6Desc*>(a.desc_va)[eid];
    const uint32_t R = desc->r_total;
    const uint32_t K = desc->k_cols;
    if (rt * 16u >= R) return;

    const uint32_t tid = lid.x;
    const uint32_t wave = tid >> 5;
    const uint32_t lane = tid & 31u;
    const uint32_t row_in_tile = lane >> 1;
    const uint32_t half_in_row = lane & 1u;
    const uint32_t r_abs = rt * 16u + row_in_tile;

    const uint32_t xrow = (a.x_src_div > 1u) ? (m_idx / a.x_src_div) : m_idx;
    device const uint32_t* x_u32 = reinterpret_cast<device const uint32_t*>(
        reinterpret_cast<device const int8_t*>(a.x_i8_va) + uint64_t(xrow) * K);
    const float x_sc = reinterpret_cast<device const float*>(a.x_sc_va)[xrow];

    const bool is_soa = (desc->flags & HIX2_HI2V6_FLAG_SOA) != 0u;
    const bool apply_rs = (desc->flags & HIX2_HI2V6_FLAG_APPLY_RS) != 0u;
    const bool has_blk = (desc->blk_scale_va != 0ull) && (desc->blk_k > 0u);
    const bool no_cb3 = (desc->flags & HIX2_HI2V6_FLAG_HAS_CB3) == 0u;
    const uint32_t n_kt = K >> 4;

    device const uint32_t* codes = reinterpret_cast<device const uint32_t*>(desc->codes_va);
    device const float* rs_ptr = apply_rs ? reinterpret_cast<device const float*>(desc->row_scale_va) : nullptr;

    // Fast path 1: plain8 SoA (cid==23, no blk scale): zero LDS, zero barriers, 128B/512B coalesced along kt.
    if (is_soa && !has_blk && desc->uniform_cid == 23) {
        const bool u4_ok = ((n_kt & 3u) == 0u) && ((reinterpret_cast<uint64_t>(codes) & 15ull) == 0ull);
        const uint64_t rt_base = uint64_t(rt) * 64ull * n_kt;
        const half h_half = half(0.5h);
        #pragma unroll
        for (uint32_t pass = 0u; pass < 4u; ++pass) {
            const uint32_t r_loc = pass * 4u + wave;
            const uint32_t out_r = rt * 16u + r_loc;
            if (out_r < R) {
                device const uint32_t* p0 = codes + rt_base + uint64_t(4u * r_loc + 0u) * n_kt;
                device const uint32_t* p1 = codes + rt_base + uint64_t(4u * r_loc + 1u) * n_kt;
                device const uint32_t* p2 = codes + rt_base + uint64_t(4u * r_loc + 2u) * n_kt;
                device const uint32_t* p3 = codes + rt_base + uint64_t(4u * r_loc + 3u) * n_kt;
                float acc = 0.0f;
                if (u4_ok) {
                    const uint32_t n_kt4 = n_kt >> 2;
                    device const uint4* q0_4 = reinterpret_cast<device const uint4*>(p0);
                    device const uint4* q1_4 = reinterpret_cast<device const uint4*>(p1);
                    device const uint4* q2_4 = reinterpret_cast<device const uint4*>(p2);
                    device const uint4* q3_4 = reinterpret_cast<device const uint4*>(p3);
                    for (uint32_t k4 = lane; k4 < n_kt4; k4 += 32u) {
                        const uint4 wv0 = q0_4[k4];
                        const uint4 wv1 = q1_4[k4];
                        const uint4 wv2 = q2_4[k4];
                        const uint4 wv3 = q3_4[k4];
                        const uint32_t kt0 = k4 * 4u;
                        const uint4 x0 = *reinterpret_cast<device const uint4*>(x_u32 + (kt0 + 0u) * 4u);
                        const uint4 x1 = *reinterpret_cast<device const uint4*>(x_u32 + (kt0 + 1u) * 4u);
                        const uint4 x2 = *reinterpret_cast<device const uint4*>(x_u32 + (kt0 + 2u) * 4u);
                        const uint4 x3 = *reinterpret_cast<device const uint4*>(x_u32 + (kt0 + 3u) * 4u);
                        acc += float(dot(half4(as_type<char4>(wv0.x)), half4(as_type<char4>(x0.x)) * h_half));
                        acc += float(dot(half4(as_type<char4>(wv1.x)), half4(as_type<char4>(x0.y)) * h_half));
                        acc += float(dot(half4(as_type<char4>(wv2.x)), half4(as_type<char4>(x0.z)) * h_half));
                        acc += float(dot(half4(as_type<char4>(wv3.x)), half4(as_type<char4>(x0.w)) * h_half));
                        acc += float(dot(half4(as_type<char4>(wv0.y)), half4(as_type<char4>(x1.x)) * h_half));
                        acc += float(dot(half4(as_type<char4>(wv1.y)), half4(as_type<char4>(x1.y)) * h_half));
                        acc += float(dot(half4(as_type<char4>(wv2.y)), half4(as_type<char4>(x1.z)) * h_half));
                        acc += float(dot(half4(as_type<char4>(wv3.y)), half4(as_type<char4>(x1.w)) * h_half));
                        acc += float(dot(half4(as_type<char4>(wv0.z)), half4(as_type<char4>(x2.x)) * h_half));
                        acc += float(dot(half4(as_type<char4>(wv1.z)), half4(as_type<char4>(x2.y)) * h_half));
                        acc += float(dot(half4(as_type<char4>(wv2.z)), half4(as_type<char4>(x2.z)) * h_half));
                        acc += float(dot(half4(as_type<char4>(wv3.z)), half4(as_type<char4>(x2.w)) * h_half));
                        acc += float(dot(half4(as_type<char4>(wv0.w)), half4(as_type<char4>(x3.x)) * h_half));
                        acc += float(dot(half4(as_type<char4>(wv1.w)), half4(as_type<char4>(x3.y)) * h_half));
                        acc += float(dot(half4(as_type<char4>(wv2.w)), half4(as_type<char4>(x3.z)) * h_half));
                        acc += float(dot(half4(as_type<char4>(wv3.w)), half4(as_type<char4>(x3.w)) * h_half));
                    }
                } else {
                    for (uint32_t kt = lane; kt < n_kt; kt += 32u) {
                        const uint4 xv = *reinterpret_cast<device const uint4*>(x_u32 + kt * 4u);
                        acc += float(dot(half4(as_type<char4>(p0[kt])), half4(as_type<char4>(xv.x)) * h_half));
                        acc += float(dot(half4(as_type<char4>(p1[kt])), half4(as_type<char4>(xv.y)) * h_half));
                        acc += float(dot(half4(as_type<char4>(p2[kt])), half4(as_type<char4>(xv.z)) * h_half));
                        acc += float(dot(half4(as_type<char4>(p3[kt])), half4(as_type<char4>(xv.w)) * h_half));
                    }
                }
                const float sum = simd_sum(acc);
                if (lane == 0u) {
                    const float rs = apply_rs ? rs_ptr[out_r] : 1.0f;
                    const float y = sum * (2.0f * x_sc * rs);
                    const uint64_t out_idx = uint64_t(m_idx) * a.out_stride + out_r;
                    if (a.out_f32 != 0u) reinterpret_cast<device float*>(a.out_va)[out_idx] = y;
                    else reinterpret_cast<device uint16_t*>(a.out_va)[out_idx] = hix2_f2h_bits(y);
                }
            }
        }
        return;
    }

    threadgroup uint32_t s_w[16][32];
    threadgroup half4 s_x_h4[64];
    threadgroup float s_acc[4][16];

    float f_acc = 0.0f;

    // Fast path 2: uniform HI2 SoA without blk_scale & without cb3 -> 16-tile coalesced uint4 loads + register LUT.
    if (is_soa && !has_blk && no_cb3 && desc->n_words <= 32u) {
        const int cid = desc->uniform_cid;
        const uint32_t nw = desc->n_words;
        const uint32_t wi = tid >> 2;
        const uint32_t q4 = tid & 3u;
        const uint64_t rt_base = uint64_t(rt) * nw * n_kt;
        const bool base_aligned = ((n_kt & 3u) == 0u) && ((reinterpret_cast<uint64_t>(codes) & 15ull) == 0ull);

        for (uint32_t kt_base = 0u; kt_base < n_kt; kt_base += 16u) {
            const uint32_t c_tiles = min(16u, n_kt - kt_base);
            if (wi < nw) {
                const uint64_t row_off = rt_base + uint64_t(wi) * n_kt + kt_base;
                if (base_aligned && c_tiles == 16u) {
                    const uint4 v = *reinterpret_cast<device const uint4*>(codes + row_off + q4 * 4u);
                    s_w[q4 * 4u + 0u][wi] = v.x;
                    s_w[q4 * 4u + 1u][wi] = v.y;
                    s_w[q4 * 4u + 2u][wi] = v.z;
                    s_w[q4 * 4u + 3u][wi] = v.w;
                } else {
                    const uint32_t t0 = q4 * 4u;
                    #pragma unroll
                    for (uint32_t k = 0u; k < 4u; ++k) {
                        if (t0 + k < c_tiles) s_w[t0 + k][wi] = codes[row_off + t0 + k];
                    }
                }
            }
            if (tid < c_tiles * 4u) {
                s_x_h4[tid] = half4(as_type<char4>(x_u32[kt_base * 4u + tid])) * half(0.5h);
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);

            #pragma unroll
            for (uint32_t pass = 0u; pass < 4u; ++pass) {
                const uint32_t t = pass * 4u + wave;
                if (t < c_tiles) {
                    uint32_t q0 = 0u, q1 = 0u;
                    hix2_v6_decode_tile_dsv41_lds_reg(s_w[t], cid, lane, q0, q1);
                    const uint32_t xo = t * 4u + half_in_row * 2u;
                    f_acc += float(dot(half4(as_type<char4>(q0)), s_x_h4[xo + 0u])) +
                             float(dot(half4(as_type<char4>(q1)), s_x_h4[xo + 1u]));
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
    } else {
        device const uint32_t* tile_off = reinterpret_cast<device const uint32_t*>(desc->tile_off_va);
        device const uint8_t* tile_cid = reinterpret_cast<device const uint8_t*>(desc->tile_cid_va);
        device const uint16_t* blk_sc = reinterpret_cast<device const uint16_t*>(desc->blk_scale_va);
        const uint32_t tiles_per_blk = has_blk ? (desc->blk_k >> 4) : 1u;
        const uint32_t blk_shift = ctz(tiles_per_blk);
        const bool blk_pow2 = (tiles_per_blk & (tiles_per_blk - 1u)) == 0u;
        const uint32_t n_blk = has_blk ? (K / desc->blk_k) : 0u;

        for (uint32_t kt = wave; kt < n_kt; kt += 4u) {
            const uint2 x01 = *reinterpret_cast<device const uint2*>(x_u32 + kt * 4u + half_in_row * 2u);
            const uint32_t tile_idx = rt * n_kt + kt;
            const int cid = is_soa ? desc->uniform_cid : static_cast<int>(tile_cid[tile_idx]);
            device const uint32_t* tile_ptr = is_soa
                ? (codes + (uint64_t(rt) * desc->n_words) * n_kt + kt)
                : (codes + tile_off[tile_idx]);
            const uint64_t stride = is_soa ? uint64_t(n_kt) : 1ull;
            uint32_t q0 = 0u, q1 = 0u;
            hix2_v6_decode_tile_coop_w32(desc, tile_ptr, stride, cid, lane, q0, q1);
            const float d = float(dot(half4(as_type<char4>(q0)), half4(as_type<char4>(x01.x)) * half(0.5h))) +
                            float(dot(half4(as_type<char4>(q1)), half4(as_type<char4>(x01.y)) * half(0.5h)));
            if (has_blk) {
                const uint32_t blk_idx = blk_pow2 ? (kt >> blk_shift) : (kt / tiles_per_blk);
                const float bs = hix2_h_bits2f(blk_sc[uint64_t(r_abs) * n_blk + blk_idx]);
                f_acc = fma(d, bs, f_acc);
            } else {
                f_acc += d;
            }
        }
    }

    const float pair_sum = f_acc + simd_shuffle_xor(f_acc, 1u);
    if (half_in_row == 0u) s_acc[wave][row_in_tile] = pair_sum;
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (tid < 16u) {
        const uint32_t out_r = rt * 16u + tid;
        if (out_r < R) {
            const float rs = apply_rs ? rs_ptr[out_r] : 1.0f;
            float sum = s_acc[0][tid] + s_acc[1][tid] + s_acc[2][tid] + s_acc[3][tid];
            const float y = sum * (2.0f * x_sc * rs);
            const uint64_t out_idx = uint64_t(m_idx) * a.out_stride + out_r;
            if (a.out_f32 != 0u) reinterpret_cast<device float*>(a.out_va)[out_idx] = y;
            else reinterpret_cast<device uint16_t*>(a.out_va)[out_idx] = hix2_f2h_bits(y);
        }
    }
}

// Coalesced 16-tile SoA decode -> int8[ns, K] (shared implementation for single and batched experts).
// Grid: (ns / 16, ceil(n_kt / 16), 1 or u_cnt), Block: (128, 1, 1)
static inline void hix2_v6_decode_to_i8_soa_u4_impl(
    device const Hix2Hi2V6Desc* desc,
    device int8_t* out_base,
    uint32_t r0,
    uint32_t ns,
    uint32_t n_kt,
    uint32_t rt_local,
    uint32_t kt_base,
    uint32_t tid,
    threadgroup uint32_t (*s_w)[32]) {
    if (rt_local >= (ns >> 4) || kt_base >= n_kt) return;
    const uint32_t rt = (r0 >> 4) + rt_local;
    const uint32_t wave = tid >> 5;
    const uint32_t lane = tid & 31u;
    const uint32_t K = n_kt * 16u;
    const bool is_soa = (desc->flags & HIX2_HI2V6_FLAG_SOA) != 0u;
    const bool no_cb3 = (desc->flags & HIX2_HI2V6_FLAG_HAS_CB3) == 0u;
    device const uint32_t* codes = reinterpret_cast<device const uint32_t*>(desc->codes_va);

    if (is_soa && no_cb3 && desc->uniform_cid == 23) {
        const uint32_t c_tiles = min(16u, n_kt - kt_base);
        const uint64_t rt_base = uint64_t(rt) * 64ull * n_kt;
        for (uint32_t idx = tid; idx < 16u * c_tiles; idx += 128u) {
            const uint32_t r_loc = idx / c_tiles;
            const uint32_t t = idx % c_tiles;
            const uint32_t kt = kt_base + t;
            const uint32_t w0 = codes[rt_base + uint64_t(4u * r_loc + 0u) * n_kt + kt];
            const uint32_t w1 = codes[rt_base + uint64_t(4u * r_loc + 1u) * n_kt + kt];
            const uint32_t w2 = codes[rt_base + uint64_t(4u * r_loc + 2u) * n_kt + kt];
            const uint32_t w3 = codes[rt_base + uint64_t(4u * r_loc + 3u) * n_kt + kt];
            const uint32_t row_l = rt_local * 16u + r_loc;
            *reinterpret_cast<device uint4*>(out_base + uint64_t(row_l) * K + kt * 16u) = uint4(w0, w1, w2, w3);
        }
        return;
    }

    if (is_soa && no_cb3 && desc->n_words <= 32u) {
        const uint32_t c_tiles = min(16u, n_kt - kt_base);
        const int cid = desc->uniform_cid;
        const uint32_t nw = desc->n_words;
        const uint32_t wi = tid >> 2;
        const uint32_t q4 = tid & 3u;
        const uint64_t rt_base = uint64_t(rt) * nw * n_kt;
        const bool base_aligned = ((n_kt & 3u) == 0u) && ((reinterpret_cast<uint64_t>(codes) & 15ull) == 0ull);

        if (wi < nw) {
            const uint64_t row_off = rt_base + uint64_t(wi) * n_kt + kt_base;
            if (base_aligned && c_tiles == 16u) {
                const uint4 v = *reinterpret_cast<device const uint4*>(codes + row_off + q4 * 4u);
                s_w[q4 * 4u + 0u][wi] = v.x;
                s_w[q4 * 4u + 1u][wi] = v.y;
                s_w[q4 * 4u + 2u][wi] = v.z;
                s_w[q4 * 4u + 3u][wi] = v.w;
            } else {
                const uint32_t t0 = q4 * 4u;
                #pragma unroll
                for (uint32_t k = 0u; k < 4u; ++k) {
                    if (t0 + k < c_tiles) s_w[t0 + k][wi] = codes[row_off + t0 + k];
                }
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        const uint32_t row_l = rt_local * 16u + (lane >> 1);
        #pragma unroll
        for (uint32_t pass = 0u; pass < 4u; ++pass) {
            const uint32_t t = pass * 4u + wave;
            if (t < c_tiles) {
                uint32_t q0 = 0u, q1 = 0u;
                hix2_v6_decode_tile_dsv41_lds_reg(s_w[t], cid, lane, q0, q1);
                const uint32_t q0_o = simd_shuffle_xor(q0, 1u);
                const uint32_t q1_o = simd_shuffle_xor(q1, 1u);
                if ((lane & 1u) == 0u) {
                    *reinterpret_cast<device uint4*>(out_base + uint64_t(row_l) * K + (kt_base + t) * 16u) =
                        uint4(q0, q1, q0_o, q1_o);
                }
            }
        }
        return;
    }

    device const uint32_t* tile_off = reinterpret_cast<device const uint32_t*>(desc->tile_off_va);
    device const uint8_t* tile_cid = reinterpret_cast<device const uint8_t*>(desc->tile_cid_va);
    const uint32_t row_l = rt_local * 16u + (lane >> 1);
    const uint32_t col_off = (lane & 1u) * 8u;
    #pragma unroll
    for (uint32_t pass = 0u; pass < 4u; ++pass) {
        const uint32_t kt = kt_base + pass * 4u + wave;
        if (kt < n_kt) {
            const uint32_t tile_idx = rt * n_kt + kt;
            const int cid = is_soa ? desc->uniform_cid : static_cast<int>(tile_cid[tile_idx]);
            device const uint32_t* tile_ptr = is_soa
                ? (codes + (uint64_t(rt) * desc->n_words) * n_kt + kt)
                : (codes + tile_off[tile_idx]);
            const uint64_t stride = is_soa ? uint64_t(n_kt) : 1ull;
            uint32_t q0 = 0u, q1 = 0u;
            hix2_v6_decode_tile_coop_w32(desc, tile_ptr, stride, cid, lane, q0, q1);
            *reinterpret_cast<device uint2*>(out_base + uint64_t(row_l) * K + kt * 16u + col_off) = uint2(q0, q1);
        }
    }
}

kernel void hix2_v6_decode_to_i8_soa_u4(
    constant Hix2V6DecodeToI8Args& a [[buffer(0)]],
    uint3 gid [[threadgroup_position_in_grid]],
    uint3 lid [[thread_position_in_threadgroup]]) {
    threadgroup uint32_t s_w[16][32];
    device const Hix2Hi2V6Desc* desc = reinterpret_cast<device const Hix2Hi2V6Desc*>(a.desc_va);
    hix2_v6_decode_to_i8_soa_u4_impl(
        desc,
        reinterpret_cast<device int8_t*>(a.out_i8_va),
        a.r0,
        a.ns,
        a.n_kt,
        gid.x,
        gid.y * 16u,
        lid.x,
        s_w);
}

kernel void hix2_v6_decode_batch_to_i8_soa_u4(
    constant Hix2V6DecodeBatchI8Args& a [[buffer(0)]],
    uint3 gid [[threadgroup_position_in_grid]],
    uint3 lid [[thread_position_in_threadgroup]]) {
    threadgroup uint32_t s_w[16][32];
    const uint32_t u_loc = gid.z;
    if (u_loc >= a.u_cnt) return;
    const uint32_t eid = (a.active_eids_va != 0ull)
        ? (reinterpret_cast<device const uint32_t*>(a.active_eids_va)[a.u_off + u_loc] % a.expert_mod)
        : ((a.u_off + u_loc) % a.expert_mod);
    device const Hix2Hi2V6Desc* desc = &reinterpret_cast<device const Hix2Hi2V6Desc*>(a.desc_va)[eid];
    const uint64_t stride = uint64_t(a.r_total) * (a.n_kt * 16ull);
    hix2_v6_decode_to_i8_soa_u4_impl(
        desc,
        reinterpret_cast<device int8_t*>(a.out_i8_va) + uint64_t(u_loc) * stride,
        0u,
        a.r_total,
        a.n_kt,
        gid.x,
        gid.y * 16u,
        lid.x,
        s_w);
}

// Gather x_i8[sorted_pairs[p] / x_src_div] -> contiguous x_g_i8[p] for direct MoE NAX.
// Grid: (pairs, 1, 1), Block: (256, 1, 1)
kernel void hix2_ds41_moe_gather_x(
    constant Hix2V6BucketGemvArgs& a [[buffer(0)]],
    uint3 gid [[threadgroup_position_in_grid]],
    uint3 lid [[thread_position_in_threadgroup]]) {
    const uint32_t p_idx = gid.x;
    if (p_idx >= a.max_active_u) return;
    const uint32_t p = reinterpret_cast<device const uint32_t*>(a.sorted_pairs_va)[p_idx];
    const uint32_t xrow = (a.x_src_div > 1u) ? (p / a.x_src_div) : p;
    const uint32_t K = a.expert_mod; // K passed in expert_mod; x_g_sc passed in desc_va
    const uint32_t tid = lid.x;
    if (tid == 0u) {
        reinterpret_cast<device float*>(a.desc_va)[p_idx] = reinterpret_cast<device const float*>(a.x_sc_va)[xrow];
    }
    device const uint4* src4 = reinterpret_cast<device const uint4*>(
        reinterpret_cast<device const int8_t*>(a.x_i8_va) + uint64_t(xrow) * K);
    device uint4* dst4 = reinterpret_cast<device uint4*>(
        reinterpret_cast<device int8_t*>(a.out_va) + uint64_t(p_idx) * K);
    const uint32_t k_u4 = K >> 4;
    for (uint32_t i = tid; i < k_u4; i += 256u) {
        dst4[i] = src4[i];
    }
}

#if HIX2_HAS_NAX_TENSOR_OPS
// Two-pass MoE Pass 2: direct device matmul2d over contiguous gathered X + decoded batch W_i8.
// Grid: (ceil(R/64), max_m_blocks, u_cnt), Block: (128, 1, 1)
kernel void hix2_v6_moe_pf_direct_nax(
    constant Hix2V6MoeTwoPassArgs& a [[buffer(0)]],
    uint3 gid [[threadgroup_position_in_grid]],
    uint3 lid [[thread_position_in_threadgroup]]) {
    const uint32_t u_loc = gid.z;
    if (u_loc >= a.u_cnt) return;
    const uint32_t u = a.u_off + u_loc;

    device const uint32_t* act_offs = reinterpret_cast<device const uint32_t*>(a.active_offs_va);
    const uint32_t start = act_offs[u * 2u + 0u];
    const uint32_t cnt = act_offs[u * 2u + 1u];
    const uint32_t m0 = gid.y * 64u;
    if (m0 >= cnt) return;

    const uint32_t eid = reinterpret_cast<device const uint32_t*>(a.active_eids_va)[u] % a.expert_mod;
    device const Hix2Hi2V6Desc* desc = &reinterpret_cast<device const Hix2Hi2V6Desc*>(a.desc_va)[eid];
    const uint32_t R = desc->r_total;
    const uint32_t K = desc->k_cols;
    const uint32_t n0 = gid.x * 64u;
    if (n0 >= R || (K & 31u) != 0u) return;

    device int8_t* x_g = reinterpret_cast<device int8_t*>(a.x_g_i8_va) + uint64_t(start) * K;
    device int8_t* w_b = reinterpret_cast<device int8_t*>(a.w_batch_i8_va) + uint64_t(u_loc) * R * K;
    tensor<device int8_t, dextents<int32_t, 2>, tensor_inline> tA(x_g, dextents<int32_t, 2>(int(K), int(cnt)));
    tensor<device int8_t, dextents<int32_t, 2>, tensor_inline> tB(w_b, dextents<int32_t, 2>(int(K), int(R)));
    constexpr auto mm_desc = matmul2d_descriptor(
        64, 64, static_cast<int>(dynamic_extent), false, true, false,
        matmul2d_descriptor::mode::multiply);
    matmul2d<mm_desc, execution_simdgroups<4>> op;
    auto mA = tA.slice(0, int(m0));
    auto mB = tB.slice(0, int(n0));
    auto cT = op.get_destination_cooperative_tensor<decltype(mA), decltype(mB), int32_t>();
    #pragma unroll
    for (uint16_t i = 0u; i < cT.get_capacity(); ++i) {
        if (cT.is_valid_element(i)) cT[i] = 0;
    }
    op.run(mA, mB, cT);

    threadgroup int32_t s_c[64][64];
    threadgroup uint32_t s_pair[64];
    threadgroup float s_xsc[64];
    const uint32_t tid = lid.x;
    const uint32_t c_n = min(64u, cnt - m0);
    if (tid < c_n) {
        s_pair[tid] = reinterpret_cast<device const uint32_t*>(a.sorted_pairs_va)[start + m0 + tid];
        s_xsc[tid] = reinterpret_cast<device const float*>(a.x_g_sc_va)[start + m0 + tid];
    }
    tensor<threadgroup int32_t, dextents<int32_t, 2>, tensor_inline> tS(&s_c[0][0], dextents<int32_t, 2>(64, 64));
    cT.store(tS);
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const bool apply_rs = (desc->flags & HIX2_HI2V6_FLAG_APPLY_RS) != 0u;
    device const float* rs = reinterpret_cast<device const float*>(desc->row_scale_va);
    for (uint32_t idx = tid; idx < c_n * 64u; idx += 128u) {
        const uint32_t mr = idx >> 6;
        const uint32_t nc = idx & 63u;
        const uint32_t gn = n0 + nc;
        if (gn < R) {
            float y = float(s_c[mr][nc]) * s_xsc[mr];
            if (apply_rs) y *= rs[gn];
            const uint64_t oidx = uint64_t(s_pair[mr]) * a.out_stride + gn;
            if (a.out_f32 != 0u) reinterpret_cast<device float*>(a.out_va)[oidx] = y;
            else reinterpret_cast<device uint16_t*>(a.out_va)[oidx] = hix2_f2h_bits(y);
        }
    }
}

// Two-pass grouped wo_a Pass 2: direct device matmul2d over contiguous [g, M, K] X and decoded [g, R, K] W.
// Grid: (ceil(R/64), ceil(M/64), o_groups), Block: (128, 1, 1)
kernel void hix2_v6_wo_a_pf_nax_64x64_2p(
    constant Hix2V6MoeTwoPassArgs& a [[buffer(0)]],
    uint3 gid [[threadgroup_position_in_grid]],
    uint3 lid [[thread_position_in_threadgroup]]) {
    const uint32_t g = gid.z;
    const uint32_t groups = max(a.expert_mod, 1u);
    const uint32_t M = a.u_off;
    const uint32_t m0 = gid.y * 64u;
    const uint32_t n0 = gid.x * 64u;
    if (g >= groups || m0 >= M) return;

    device const Hix2Hi2V6Desc* desc = &reinterpret_cast<device const Hix2Hi2V6Desc*>(a.desc_va)[g];
    const uint32_t R = desc->r_total;
    const uint32_t K = desc->k_cols;
    if (n0 >= R || (K & 31u) != 0u) return;

    device int8_t* x_g = reinterpret_cast<device int8_t*>(a.x_g_i8_va) + uint64_t(g) * M * K;
    device int8_t* w_g = reinterpret_cast<device int8_t*>(a.w_batch_i8_va) + uint64_t(g) * R * K;
    tensor<device int8_t, dextents<int32_t, 2>, tensor_inline> tA(x_g, dextents<int32_t, 2>(int(K), int(M)));
    tensor<device int8_t, dextents<int32_t, 2>, tensor_inline> tB(w_g, dextents<int32_t, 2>(int(K), int(R)));
    constexpr auto mm_desc = matmul2d_descriptor(
        64, 64, static_cast<int>(dynamic_extent), false, true, false,
        matmul2d_descriptor::mode::multiply);
    matmul2d<mm_desc, execution_simdgroups<4>> op;
    auto mA = tA.slice(0, int(m0));
    auto mB = tB.slice(0, int(n0));
    auto cT = op.get_destination_cooperative_tensor<decltype(mA), decltype(mB), int32_t>();
    #pragma unroll
    for (uint16_t i = 0u; i < cT.get_capacity(); ++i) {
        if (cT.is_valid_element(i)) cT[i] = 0;
    }
    op.run(mA, mB, cT);

    threadgroup int32_t s_c[64][64];
    tensor<threadgroup int32_t, dextents<int32_t, 2>, tensor_inline> tS(&s_c[0][0], dextents<int32_t, 2>(64, 64));
    cT.store(tS);
    threadgroup_barrier(mem_flags::mem_threadgroup);

    device const float* x_sc = reinterpret_cast<device const float*>(a.x_g_sc_va) + uint64_t(g) * M;
    const bool apply_rs = (desc->flags & HIX2_HI2V6_FLAG_APPLY_RS) != 0u;
    device const float* rs = reinterpret_cast<device const float*>(desc->row_scale_va);
    const uint32_t tid = lid.x;
    for (uint32_t idx = tid; idx < 64u * 64u; idx += 128u) {
        const uint32_t mr = idx >> 6;
        const uint32_t nc = idx & 63u;
        const uint32_t gm = m0 + mr;
        const uint32_t gn = n0 + nc;
        if (gm < M && gn < R) {
            float y = float(s_c[mr][nc]) * x_sc[gm];
            if (apply_rs) y *= rs[gn];
            const uint64_t oidx = uint64_t(gm) * a.out_stride + uint64_t(g) * R + gn;
            if (a.out_f32 != 0u) reinterpret_cast<device float*>(a.out_va)[oidx] = y;
            else reinterpret_cast<device uint16_t*>(a.out_va)[oidx] = hix2_f2h_bits(y);
        }
    }
}

// Grid-z parallelized BK=128 NAX bucketed MoE with coalesced uint4 SoA weight preload (`s_w[4][8][32]`).
// Grid: (ceil(R/64), max_active_u, grid_z), Block: (256, 1, 1); set a._pad0 = grid_z (1 or 4).
kernel void hix2_v6_moe_nax_bucketed_bm64_bk128_z(
    constant Hix2V6BucketGemvArgs& a [[buffer(0)]],
    uint3 gid [[threadgroup_position_in_grid]],
    uint3 lid [[thread_position_in_threadgroup]]) {
    const uint32_t n0 = gid.x * 64u;
    const uint32_t u = gid.y;
    const uint32_t grid_z = max(a._pad0, 1u);
    if (u >= a.max_active_u || gid.z >= grid_z) return;

    device const uint32_t* act_offs = reinterpret_cast<device const uint32_t*>(a.active_offs_va);
    const uint32_t start = act_offs[u * 2u + 0u];
    const uint32_t cnt = act_offs[u * 2u + 1u];
    if (gid.z * 64u >= cnt) return;

    const uint32_t eid = reinterpret_cast<device const uint32_t*>(a.active_eids_va)[u] % a.expert_mod;
    device const Hix2Hi2V6Desc* desc = &reinterpret_cast<device const Hix2Hi2V6Desc*>(a.desc_va)[eid];
    const uint32_t R = desc->r_total;
    const uint32_t K = desc->k_cols;
    if (n0 >= R) return;

    const bool is_soa = (desc->flags & HIX2_HI2V6_FLAG_SOA) != 0u;
    const bool no_cb3 = (desc->flags & HIX2_HI2V6_FLAG_HAS_CB3) == 0u;
    const bool apply_rs = (desc->flags & HIX2_HI2V6_FLAG_APPLY_RS) != 0u;
    const uint32_t n_kt = K >> 4;
    const uint32_t n_rt = R >> 4;
    const uint32_t tid = lid.x;
    const uint32_t wave = tid >> 5;
    const uint32_t lane = tid & 31u;

    device const uint32_t* codes = reinterpret_cast<device const uint32_t*>(desc->codes_va);
    device const uint32_t* tile_off = reinterpret_cast<device const uint32_t*>(desc->tile_off_va);
    device const uint8_t* tile_cid = reinterpret_cast<device const uint8_t*>(desc->tile_cid_va);
    device const float* rs = reinterpret_cast<device const float*>(desc->row_scale_va);
    device const uint32_t* sorted_pairs = reinterpret_cast<device const uint32_t*>(a.sorted_pairs_va);
    device const int8_t* x_base = reinterpret_cast<device const int8_t*>(a.x_i8_va);
    device const float* x_scs = reinterpret_cast<device const float*>(a.x_sc_va);

    threadgroup uint8_t s_p3[128];
    threadgroup uint32_t s_pair[64];
    threadgroup uint64_t s_xrow[64];
    threadgroup float s_xsc[64];
    threadgroup uint32_t s_w[4][8][32];
    hix2_v6_init_p3_lds(tid, s_p3);
    threadgroup union {
        struct {
            int8_t X[64][128];
            int8_t W[64][128];
        } ab;
        int32_t C[64][64];
    } s_mem;

    constexpr auto mm_desc = matmul2d_descriptor(
        64, 64, 128, false, true, false,
        matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<mm_desc, execution_simdgroups<8>> op;
    tensor<threadgroup int8_t, dextents<int32_t, 2>, tensor_inline> tA(&s_mem.ab.X[0][0], dextents<int32_t, 2>(128, 64));
    tensor<threadgroup int8_t, dextents<int32_t, 2>, tensor_inline> tB(&s_mem.ab.W[0][0], dextents<int32_t, 2>(128, 64));
    tensor<threadgroup int32_t, dextents<int32_t, 2>, tensor_inline> tC(&s_mem.C[0][0], dextents<int32_t, 2>(64, 64));

    const uint32_t xr = tid >> 3;
    const uint32_t xc = (tid & 7u) * 16u;
    const bool use_u4_soa = is_soa && no_cb3 && (desc->uniform_cid != 23) && (desc->n_words <= 32u) &&
        ((n_kt & 3u) == 0u) && ((reinterpret_cast<uint64_t>(codes) & 15ull) == 0ull);
    const uint32_t nw = desc->n_words;
    const int ucid = desc->uniform_cid;

    for (uint32_t base_p = gid.z * 64u; base_p < cnt; base_p += grid_z * 64u) {
        const uint32_t c_n = min(64u, cnt - base_p);
        if (tid < c_n) {
            const uint32_t p = sorted_pairs[start + base_p + tid];
            const uint32_t xrow = (a.x_src_div > 1u) ? (p / a.x_src_div) : p;
            s_pair[tid] = p;
            s_xrow[tid] = uint64_t(xrow) * K;
            s_xsc[tid] = x_scs[xrow];
        }
        auto cT = op.get_destination_cooperative_tensor<decltype(tA), decltype(tB), int32_t>();
        #pragma unroll
        for (uint16_t i = 0u; i < cT.get_capacity(); ++i) {
            if (cT.is_valid_element(i)) cT[i] = 0;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        for (uint32_t kt0 = 0u; kt0 < n_kt; kt0 += 8u) {
            const uint32_t k_abs = kt0 * 16u + xc;
            #pragma unroll
            for (uint32_t xp = 0u; xp < 2u; ++xp) {
                const uint32_t mr = xp * 32u + xr;
                uint4 xv = uint4(0u);
                if (mr < c_n && k_abs < K) {
                    xv = *reinterpret_cast<device const uint4*>(x_base + s_xrow[mr] + k_abs);
                }
                *reinterpret_cast<threadgroup uint4*>(&s_mem.ab.X[mr][xc]) = xv;
            }

            if (use_u4_soa && kt0 + 8u <= n_kt) {
                const uint32_t ld_rt_l = tid >> 6;
                const uint32_t sub = tid & 63u;
                const uint32_t wi = sub >> 1;
                const uint32_t half_k = sub & 1u;
                const uint32_t ld_rt = (n0 >> 4) + ld_rt_l;
                if (ld_rt < n_rt && wi < nw) {
                    const uint64_t roff = (uint64_t(ld_rt) * nw + wi) * n_kt + kt0 + half_k * 4u;
                    const uint4 v = *reinterpret_cast<device const uint4*>(codes + roff);
                    s_w[ld_rt_l][half_k * 4u + 0u][wi] = v.x;
                    s_w[ld_rt_l][half_k * 4u + 1u][wi] = v.y;
                    s_w[ld_rt_l][half_k * 4u + 2u][wi] = v.z;
                    s_w[ld_rt_l][half_k * 4u + 3u][wi] = v.w;
                }
                threadgroup_barrier(mem_flags::mem_threadgroup);
                #pragma unroll
                for (uint32_t pass = 0u; pass < 4u; ++pass) {
                    const uint32_t ti = pass * 8u + wave;
                    const uint32_t rt_l = ti >> 3;
                    const uint32_t kt_l = ti & 7u;
                    const uint32_t rt = (n0 >> 4) + rt_l;
                    uint32_t q0 = 0u, q1 = 0u;
                    if (rt < n_rt) {
                        hix2_v6_decode_tile_dsv41_lds_reg(s_w[rt_l][kt_l], ucid, lane, q0, q1);
                    }
                    const uint32_t wr = rt_l * 16u + (lane >> 1);
                    const uint32_t wc = kt_l * 16u + (lane & 1u) * 8u;
                    *reinterpret_cast<threadgroup uint2*>(&s_mem.ab.W[wr][wc]) = uint2(q0, q1);
                }
            } else {
                #pragma unroll
                for (uint32_t pass = 0u; pass < 4u; ++pass) {
                    const uint32_t ti = pass * 8u + wave;
                    const uint32_t rt_l = ti >> 3;
                    const uint32_t kt_l = ti & 7u;
                    const uint32_t rt = (n0 >> 4) + rt_l;
                    const uint32_t kt = kt0 + kt_l;
                    uint32_t q0 = 0u, q1 = 0u;
                    if (rt < n_rt && kt < n_kt) {
                        const uint32_t tile_idx = rt * n_kt + kt;
                        const int cid = is_soa ? ucid : static_cast<int>(tile_cid[tile_idx]);
                        device const uint32_t* tile_ptr = is_soa
                            ? (codes + (uint64_t(rt) * nw) * n_kt + kt)
                            : (codes + tile_off[tile_idx]);
                        const uint64_t stride = is_soa ? uint64_t(n_kt) : 1ull;
                        hix2_v6_decode_tile_dsv41_w32_lds(tile_ptr, stride, cid, lane, s_p3, q0, q1);
                    }
                    const uint32_t wr = rt_l * 16u + (lane >> 1);
                    const uint32_t wc = kt_l * 16u + (lane & 1u) * 8u;
                    *reinterpret_cast<threadgroup uint2*>(&s_mem.ab.W[wr][wc]) = uint2(q0, q1);
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            op.run(tA, tB, cT);
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }

        cT.store(tC);
        threadgroup_barrier(mem_flags::mem_threadgroup);

        for (uint32_t idx = tid; idx < c_n * 64u; idx += 256u) {
            const uint32_t mr = idx >> 6;
            const uint32_t nc = idx & 63u;
            const uint32_t out_r = n0 + nc;
            if (out_r < R) {
                float y = float(s_mem.C[mr][nc]) * s_xsc[mr];
                if (apply_rs) y *= rs[out_r];
                const uint64_t out_idx = uint64_t(s_pair[mr]) * a.out_stride + out_r;
                if (a.out_f32 != 0u) reinterpret_cast<device float*>(a.out_va)[out_idx] = y;
                else reinterpret_cast<device uint16_t*>(a.out_va)[out_idx] = hix2_f2h_bits(y);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
}

// Skew-free chunk-scheduled BK=128 NAX MoE (1 chunk = 64 tokens of 1 active expert).
// Grid: (ceil(R/64), max_chunks, 1), Block: (256, 1, 1)
kernel void hix2_v6_moe_nax_bucketed_bm64_bk128_chunked(
    constant Hix2V6MoeChunkedArgs& a [[buffer(0)]],
    uint3 gid [[threadgroup_position_in_grid]],
    uint3 lid [[thread_position_in_threadgroup]]) {
    const uint32_t n0 = gid.x * 64u;
    if (gid.y >= a.max_chunks) return;
    const uint32_t tok = reinterpret_cast<device const uint32_t*>(a.chunks_va)[gid.y];
    if (tok == 0xFFFFFFFFu) return;
    const uint32_t u = tok >> 16;
    const uint32_t base_p = (tok & 0xFFFFu) << 6;

    device const uint32_t* act_offs = reinterpret_cast<device const uint32_t*>(a.active_offs_va);
    const uint32_t start = act_offs[u * 2u + 0u];
    const uint32_t cnt = act_offs[u * 2u + 1u];
    if (base_p >= cnt) return;
    const uint32_t c_n = min(64u, cnt - base_p);

    const uint32_t eid = reinterpret_cast<device const uint32_t*>(a.active_eids_va)[u] % a.expert_mod;
    device const Hix2Hi2V6Desc* desc = &reinterpret_cast<device const Hix2Hi2V6Desc*>(a.desc_va)[eid];
    const uint32_t R = desc->r_total;
    const uint32_t K = desc->k_cols;
    if (n0 >= R) return;

    const bool is_soa = (desc->flags & HIX2_HI2V6_FLAG_SOA) != 0u;
    const bool no_cb3 = (desc->flags & HIX2_HI2V6_FLAG_HAS_CB3) == 0u;
    const bool apply_rs = (desc->flags & HIX2_HI2V6_FLAG_APPLY_RS) != 0u;
    const uint32_t n_kt = K >> 4;
    const uint32_t n_rt = R >> 4;
    const uint32_t tid = lid.x;
    const uint32_t wave = tid >> 5;
    const uint32_t lane = tid & 31u;

    device const uint32_t* codes = reinterpret_cast<device const uint32_t*>(desc->codes_va);
    device const uint32_t* tile_off = reinterpret_cast<device const uint32_t*>(desc->tile_off_va);
    device const uint8_t* tile_cid = reinterpret_cast<device const uint8_t*>(desc->tile_cid_va);
    device const float* rs = reinterpret_cast<device const float*>(desc->row_scale_va);
    device const uint32_t* sorted_pairs = reinterpret_cast<device const uint32_t*>(a.sorted_pairs_va);
    device const int8_t* x_base = reinterpret_cast<device const int8_t*>(a.x_i8_va);
    device const float* x_scs = reinterpret_cast<device const float*>(a.x_sc_va);

    threadgroup uint8_t s_p3[128];
    threadgroup uint32_t s_pair[64];
    threadgroup uint64_t s_xrow[64];
    threadgroup float s_xsc[64];
    threadgroup uint32_t s_w[4][8][32];
    hix2_v6_init_p3_lds(tid, s_p3);
    threadgroup union {
        struct {
            int8_t X[64][128];
            int8_t W[64][128];
        } ab;
        int32_t C[64][64];
    } s_mem;

    if (tid < c_n) {
        const uint32_t p = sorted_pairs[start + base_p + tid];
        const uint32_t xrow = (a.x_src_div > 1u) ? (p / a.x_src_div) : p;
        s_pair[tid] = p;
        s_xrow[tid] = uint64_t(xrow) * K;
        s_xsc[tid] = x_scs[xrow];
    }

    constexpr auto mm_desc = matmul2d_descriptor(
        64, 64, 128, false, true, false,
        matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<mm_desc, execution_simdgroups<8>> op;
    tensor<threadgroup int8_t, dextents<int32_t, 2>, tensor_inline> tA(&s_mem.ab.X[0][0], dextents<int32_t, 2>(128, 64));
    tensor<threadgroup int8_t, dextents<int32_t, 2>, tensor_inline> tB(&s_mem.ab.W[0][0], dextents<int32_t, 2>(128, 64));
    tensor<threadgroup int32_t, dextents<int32_t, 2>, tensor_inline> tC(&s_mem.C[0][0], dextents<int32_t, 2>(64, 64));
    auto cT = op.get_destination_cooperative_tensor<decltype(tA), decltype(tB), int32_t>();
    #pragma unroll
    for (uint16_t i = 0u; i < cT.get_capacity(); ++i) {
        if (cT.is_valid_element(i)) cT[i] = 0;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const uint32_t xr = tid >> 3;
    const uint32_t xc = (tid & 7u) * 16u;
    const bool use_u4_soa = is_soa && no_cb3 && (desc->uniform_cid != 23) && (desc->n_words <= 32u) &&
        ((n_kt & 3u) == 0u) && ((reinterpret_cast<uint64_t>(codes) & 15ull) == 0ull);
    const uint32_t nw = desc->n_words;
    const int ucid = desc->uniform_cid;

    if (use_u4_soa && (n_kt & 7u) == 0u) {
        const uint32_t ld_rt_l = tid >> 6;
        const uint32_t sub = tid & 63u;
        const uint32_t wi = sub >> 1;
        const uint32_t half_k = sub & 1u;
        const uint32_t ld_rt = (n0 >> 4) + ld_rt_l;
        const bool ld_active = (ld_rt < n_rt) && (wi < nw);

        // Prologue: load X(0) and W(0) into s_mem.ab
        {
            const uint32_t k_abs = xc;
            uint4 xv0 = uint4(0u), xv1 = uint4(0u);
            if (xr < c_n && k_abs < K) xv0 = *reinterpret_cast<device const uint4*>(x_base + s_xrow[xr] + k_abs);
            if ((xr + 32u) < c_n && k_abs < K) xv1 = *reinterpret_cast<device const uint4*>(x_base + s_xrow[xr + 32u] + k_abs);
            *reinterpret_cast<threadgroup uint4*>(&s_mem.ab.X[xr][xc]) = xv0;
            *reinterpret_cast<threadgroup uint4*>(&s_mem.ab.X[xr + 32u][xc]) = xv1;
            if (ld_active) {
                const uint64_t roff = (uint64_t(ld_rt) * nw + wi) * n_kt + half_k * 4u;
                const uint4 v = *reinterpret_cast<device const uint4*>(codes + roff);
                s_w[ld_rt_l][half_k * 4u + 0u][wi] = v.x;
                s_w[ld_rt_l][half_k * 4u + 1u][wi] = v.y;
                s_w[ld_rt_l][half_k * 4u + 2u][wi] = v.z;
                s_w[ld_rt_l][half_k * 4u + 3u][wi] = v.w;
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            #pragma unroll
            for (uint32_t pass = 0u; pass < 4u; ++pass) {
                const uint32_t ti = pass * 8u + wave;
                const uint32_t rt_l = ti >> 3;
                const uint32_t kt_l = ti & 7u;
                const uint32_t rt = (n0 >> 4) + rt_l;
                uint32_t q0 = 0u, q1 = 0u;
                if (rt < n_rt) hix2_v6_decode_tile_dsv41_lds_reg(s_w[rt_l][kt_l], ucid, lane, q0, q1);
                *reinterpret_cast<threadgroup uint2*>(&s_mem.ab.W[rt_l * 16u + (lane >> 1)][kt_l * 16u + (lane & 1u) * 8u]) = uint2(q0, q1);
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }

        for (uint32_t kt0 = 0u; kt0 < n_kt; kt0 += 8u) {
            const uint32_t next_kt = kt0 + 8u;
            const bool has_next = (next_kt < n_kt);
            uint4 nx0 = uint4(0u), nx1 = uint4(0u);
            if (has_next) {
                const uint32_t k_abs = next_kt * 16u + xc;
                if (xr < c_n && k_abs < K) nx0 = *reinterpret_cast<device const uint4*>(x_base + s_xrow[xr] + k_abs);
                if ((xr + 32u) < c_n && k_abs < K) nx1 = *reinterpret_cast<device const uint4*>(x_base + s_xrow[xr + 32u] + k_abs);
                if (ld_active) {
                    const uint64_t roff = (uint64_t(ld_rt) * nw + wi) * n_kt + next_kt + half_k * 4u;
                    const uint4 v = *reinterpret_cast<device const uint4*>(codes + roff);
                    s_w[ld_rt_l][half_k * 4u + 0u][wi] = v.x;
                    s_w[ld_rt_l][half_k * 4u + 1u][wi] = v.y;
                    s_w[ld_rt_l][half_k * 4u + 2u][wi] = v.z;
                    s_w[ld_rt_l][half_k * 4u + 3u][wi] = v.w;
                }
            }
            op.run(tA, tB, cT);
            threadgroup_barrier(mem_flags::mem_threadgroup);
            if (has_next) {
                *reinterpret_cast<threadgroup uint4*>(&s_mem.ab.X[xr][xc]) = nx0;
                *reinterpret_cast<threadgroup uint4*>(&s_mem.ab.X[xr + 32u][xc]) = nx1;
                #pragma unroll
                for (uint32_t pass = 0u; pass < 4u; ++pass) {
                    const uint32_t ti = pass * 8u + wave;
                    const uint32_t rt_l = ti >> 3;
                    const uint32_t kt_l = ti & 7u;
                    const uint32_t rt = (n0 >> 4) + rt_l;
                    uint32_t q0 = 0u, q1 = 0u;
                    if (rt < n_rt) hix2_v6_decode_tile_dsv41_lds_reg(s_w[rt_l][kt_l], ucid, lane, q0, q1);
                    *reinterpret_cast<threadgroup uint2*>(&s_mem.ab.W[rt_l * 16u + (lane >> 1)][kt_l * 16u + (lane & 1u) * 8u]) = uint2(q0, q1);
                }
                threadgroup_barrier(mem_flags::mem_threadgroup);
            }
        }
    } else {
        for (uint32_t kt0 = 0u; kt0 < n_kt; kt0 += 8u) {
            const uint32_t k_abs = kt0 * 16u + xc;
            #pragma unroll
            for (uint32_t xp = 0u; xp < 2u; ++xp) {
                const uint32_t mr = xp * 32u + xr;
                uint4 xv = uint4(0u);
                if (mr < c_n && k_abs < K) {
                    xv = *reinterpret_cast<device const uint4*>(x_base + s_xrow[mr] + k_abs);
                }
                *reinterpret_cast<threadgroup uint4*>(&s_mem.ab.X[mr][xc]) = xv;
            }
            #pragma unroll
            for (uint32_t pass = 0u; pass < 4u; ++pass) {
                const uint32_t ti = pass * 8u + wave;
                const uint32_t rt_l = ti >> 3;
                const uint32_t kt_l = ti & 7u;
                const uint32_t rt = (n0 >> 4) + rt_l;
                const uint32_t kt = kt0 + kt_l;
                uint32_t q0 = 0u, q1 = 0u;
                if (rt < n_rt && kt < n_kt) {
                    const uint32_t tile_idx = rt * n_kt + kt;
                    const int cid = is_soa ? ucid : static_cast<int>(tile_cid[tile_idx]);
                    device const uint32_t* tile_ptr = is_soa
                        ? (codes + (uint64_t(rt) * nw) * n_kt + kt)
                        : (codes + tile_off[tile_idx]);
                    const uint64_t stride = is_soa ? uint64_t(n_kt) : 1ull;
                    hix2_v6_decode_tile_dsv41_w32_lds(tile_ptr, stride, cid, lane, s_p3, q0, q1);
                }
                const uint32_t wr = rt_l * 16u + (lane >> 1);
                const uint32_t wc = kt_l * 16u + (lane & 1u) * 8u;
                *reinterpret_cast<threadgroup uint2*>(&s_mem.ab.W[wr][wc]) = uint2(q0, q1);
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            op.run(tA, tB, cT);
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
    }

    cT.store(tC);
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (uint32_t idx = tid; idx < c_n * 64u; idx += 256u) {
        const uint32_t mr = idx >> 6;
        const uint32_t nc = idx & 63u;
        const uint32_t out_r = n0 + nc;
        if (out_r < R) {
            float y = float(s_mem.C[mr][nc]) * s_xsc[mr];
            if (apply_rs) y *= rs[out_r];
            const uint64_t out_idx = uint64_t(s_pair[mr]) * a.out_stride + out_r;
            if (a.out_f32 != 0u) reinterpret_cast<device float*>(a.out_va)[out_idx] = y;
            else reinterpret_cast<device uint16_t*>(a.out_va)[out_idx] = hix2_f2h_bits(y);
        }
    }
}

// Register-crossbar (simd_shuffle) BK=128 NAX chunked MoE:
// Eliminates s_w[4][8][32] LDS completely & decodes next_kt weights into registers BEFORE op.run(),
// so only register-to-LDS stores happen between op.run() barriers.
// Grid: (ceil(R/64), max_chunks, 1), Block: (256, 1, 1)
kernel void hix2_v6_moe_nax_bk128_shfl(
    constant Hix2V6MoeChunkedArgs& a [[buffer(0)]],
    uint3 gid [[threadgroup_position_in_grid]],
    uint3 lid [[thread_position_in_threadgroup]]) {
    const uint32_t n0 = gid.x * 64u;
    if (gid.y >= a.max_chunks) return;
    const uint32_t tok = reinterpret_cast<device const uint32_t*>(a.chunks_va)[gid.y];
    if (tok == 0xFFFFFFFFu) return;
    const uint32_t u = tok >> 16;
    const uint32_t base_p = (tok & 0xFFFFu) << 6;

    device const uint32_t* act_offs = reinterpret_cast<device const uint32_t*>(a.active_offs_va);
    const uint32_t start = act_offs[u * 2u + 0u];
    const uint32_t cnt = act_offs[u * 2u + 1u];
    if (base_p >= cnt) return;
    const uint32_t c_n = min(64u, cnt - base_p);

    const uint32_t eid = reinterpret_cast<device const uint32_t*>(a.active_eids_va)[u] % a.expert_mod;
    device const Hix2Hi2V6Desc* desc = &reinterpret_cast<device const Hix2Hi2V6Desc*>(a.desc_va)[eid];
    const uint32_t R = desc->r_total;
    const uint32_t K = desc->k_cols;
    if (n0 >= R) return;

    const bool is_soa = (desc->flags & HIX2_HI2V6_FLAG_SOA) != 0u;
    const bool no_cb3 = (desc->flags & HIX2_HI2V6_FLAG_HAS_CB3) == 0u;
    const bool apply_rs = (desc->flags & HIX2_HI2V6_FLAG_APPLY_RS) != 0u;
    const uint32_t n_kt = K >> 4;
    const uint32_t n_rt = R >> 4;
    const int ucid = desc->uniform_cid;
    const uint32_t slot = (ucid >= 0 && ucid < 39) ? static_cast<uint32_t>(kHix2V6Dsv41Slot[ucid]) : 255u;
    device const uint32_t* codes = reinterpret_cast<device const uint32_t*>(desc->codes_va);
    if (!is_soa || !no_cb3 || ucid == 23 || desc->n_words > 32u || slot >= 8u || (n_kt & 7u) != 0u ||
        (reinterpret_cast<uint64_t>(codes) & 15ull) != 0ull) return;

    const uint32_t tid = lid.x;
    const uint32_t wave = tid >> 5;
    const uint32_t lane = tid & 31u;

    device const float* rs = reinterpret_cast<device const float*>(desc->row_scale_va);
    device const uint32_t* sorted_pairs = reinterpret_cast<device const uint32_t*>(a.sorted_pairs_va);
    device const int8_t* x_base = reinterpret_cast<device const int8_t*>(a.x_i8_va);
    device const float* x_scs = reinterpret_cast<device const float*>(a.x_sc_va);

    threadgroup uint32_t s_pair[64];
    threadgroup uint64_t s_xrow[64];
    threadgroup float s_xsc[64];
    threadgroup union {
        struct {
            int8_t X[64][128];
            int8_t W[64][128];
        } ab;
        int32_t C[64][64];
    } s_mem;

    if (tid < c_n) {
        const uint32_t p = sorted_pairs[start + base_p + tid];
        const uint32_t xrow = (a.x_src_div > 1u) ? (p / a.x_src_div) : p;
        s_pair[tid] = p;
        s_xrow[tid] = uint64_t(xrow) * K;
        s_xsc[tid] = x_scs[xrow];
    }

    constexpr auto mm_desc = matmul2d_descriptor(
        64, 64, 128, false, true, false,
        matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<mm_desc, execution_simdgroups<8>> op;
    tensor<threadgroup int8_t, dextents<int32_t, 2>, tensor_inline> tA(&s_mem.ab.X[0][0], dextents<int32_t, 2>(128, 64));
    tensor<threadgroup int8_t, dextents<int32_t, 2>, tensor_inline> tB(&s_mem.ab.W[0][0], dextents<int32_t, 2>(128, 64));
    tensor<threadgroup int32_t, dextents<int32_t, 2>, tensor_inline> tC(&s_mem.C[0][0], dextents<int32_t, 2>(64, 64));
    auto cT = op.get_destination_cooperative_tensor<decltype(tA), decltype(tB), int32_t>();
    #pragma unroll
    for (uint16_t i = 0u; i < cT.get_capacity(); ++i) {
        if (cT.is_valid_element(i)) cT[i] = 0;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const uint32_t xr = tid >> 3;
    const uint32_t xc = (tid & 7u) * 16u;
    const uint32_t nw = desc->n_words;
    const uint32_t rt_l = wave >> 1;
    const uint32_t half_k = wave & 1u;
    const uint32_t ld_rt = (n0 >> 4) + rt_l;
    const bool w_ok = (ld_rt < n_rt);
    const uint64_t w_lane_base = (uint64_t(ld_rt) * nw + lane) * n_kt + half_k * 4u;

    const uint32_t pk = kHix2V6Dsv41LaneLut[slot][lane];
    const uint32_t idx_a = pk & 0x1Fu;
    const uint32_t idx_b = (pk >> 5) & 0x1Fu;
    const uint32_t sh0 = (pk >> 10) & 0x3Fu;
    const uint32_t sh1 = (pk >> 16) & 0x3Fu;
    const uint32_t idx_f = (pk >> 22) & 0x1Fu;
    const uint32_t fsb = (pk >> 27) & 0x7u;
    const bool has_f = (pk & (1u << 30)) != 0u;
    const bool is_p3 = (pk & (1u << 31)) != 0u;
    const uint32_t h = lane & 1u;
    const uint32_t k0 = kHix2V6U24K0[h ? 2u : 0u];
    const uint32_t k1 = kHix2V6U24K0[h ? 3u : 1u];
    const uint32_t dl = static_cast<uint32_t>(kHix2V6Dsv41Delta[slot]);

    const uint32_t wr = rt_l * 16u + (lane >> 1);
    const uint32_t wc_base = half_k * 64u + (lane & 1u) * 8u;

    // Prologue: load & decode tile 0
    {
        uint4 xv0 = uint4(0u), xv1 = uint4(0u);
        if (xr < c_n) xv0 = *reinterpret_cast<device const uint4*>(x_base + s_xrow[xr] + xc);
        if ((xr + 32u) < c_n) xv1 = *reinterpret_cast<device const uint4*>(x_base + s_xrow[xr + 32u] + xc);
        *reinterpret_cast<threadgroup uint4*>(&s_mem.ab.X[xr][xc]) = xv0;
        *reinterpret_cast<threadgroup uint4*>(&s_mem.ab.X[xr + 32u][xc]) = xv1;

        const uint4 w4 = (w_ok && lane < nw)
            ? *reinterpret_cast<device const uint4*>(codes + w_lane_base)
            : uint4(0u);
        #pragma unroll
        for (uint32_t t = 0u; t < 4u; ++t) {
            const uint32_t wt = (t == 0u) ? w4.x : (t == 1u) ? w4.y : (t == 2u) ? w4.z : w4.w;
            const uint32_t wa = simd_shuffle(wt, static_cast<ushort>(idx_a));
            const uint32_t wb = simd_shuffle(wt, static_cast<ushort>(idx_b));
            const uint32_t wf = has_f ? simd_shuffle(wt, static_cast<ushort>(idx_f)) : 0u;
            uint32_t q0 = 0u, q1 = 0u;
            if (w_ok) {
                const uint32_t x0 = ((sh0 >= 32u) ? (wa >> (sh0 - 32u)) : hix2_metal_alignbit(wa, wb, sh0)) & 0xFFFFFFu;
                const uint32_t x1 = ((sh1 >= 32u) ? (wa >> (sh1 - 32u)) : hix2_metal_alignbit(wa, wb, sh1)) & 0xFFFFFFu;
                const uint32_t fw0 = has_f ? ((wf >> fsb) & 0x01010101u) : 0u;
                const uint32_t fw1 = has_f ? ((wf >> (fsb + 1u)) & 0x01010101u) : 0u;
                if (is_p3) {
                    q0 = hix2_v6_decode_p3_f1_k(x0, fw0, k0, dl);
                    q1 = hix2_v6_decode_p3_f1_k(x1, fw1, k1, dl);
                } else {
                    q0 = hix2_v6_decode_tri_f1_k(x0, fw0, k0, dl);
                    q1 = hix2_v6_decode_tri_f1_k(x1, fw1, k1, dl);
                }
            }
            *reinterpret_cast<threadgroup uint2*>(&s_mem.ab.W[wr][wc_base + t * 16u]) = uint2(q0, q1);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    for (uint32_t kt0 = 0u; kt0 < n_kt; kt0 += 8u) {
        const uint32_t next_kt = kt0 + 8u;
        const bool has_next = (next_kt < n_kt);
        uint4 nx0 = uint4(0u), nx1 = uint4(0u);
        uint32_t nq0[4], nq1[4];
        if (has_next) {
            const uint32_t k_abs = next_kt * 16u + xc;
            if (xr < c_n) nx0 = *reinterpret_cast<device const uint4*>(x_base + s_xrow[xr] + k_abs);
            if ((xr + 32u) < c_n) nx1 = *reinterpret_cast<device const uint4*>(x_base + s_xrow[xr + 32u] + k_abs);
            const uint4 w4 = (w_ok && lane < nw)
                ? *reinterpret_cast<device const uint4*>(codes + w_lane_base + next_kt)
                : uint4(0u);
            #pragma unroll
            for (uint32_t t = 0u; t < 4u; ++t) {
                const uint32_t wt = (t == 0u) ? w4.x : (t == 1u) ? w4.y : (t == 2u) ? w4.z : w4.w;
                const uint32_t wa = simd_shuffle(wt, static_cast<ushort>(idx_a));
                const uint32_t wb = simd_shuffle(wt, static_cast<ushort>(idx_b));
                const uint32_t wf = has_f ? simd_shuffle(wt, static_cast<ushort>(idx_f)) : 0u;
                uint32_t q0 = 0u, q1 = 0u;
                if (w_ok) {
                    const uint32_t x0 = ((sh0 >= 32u) ? (wa >> (sh0 - 32u)) : hix2_metal_alignbit(wa, wb, sh0)) & 0xFFFFFFu;
                    const uint32_t x1 = ((sh1 >= 32u) ? (wa >> (sh1 - 32u)) : hix2_metal_alignbit(wa, wb, sh1)) & 0xFFFFFFu;
                    const uint32_t fw0 = has_f ? ((wf >> fsb) & 0x01010101u) : 0u;
                    const uint32_t fw1 = has_f ? ((wf >> (fsb + 1u)) & 0x01010101u) : 0u;
                    if (is_p3) {
                        q0 = hix2_v6_decode_p3_f1_k(x0, fw0, k0, dl);
                        q1 = hix2_v6_decode_p3_f1_k(x1, fw1, k1, dl);
                    } else {
                        q0 = hix2_v6_decode_tri_f1_k(x0, fw0, k0, dl);
                        q1 = hix2_v6_decode_tri_f1_k(x1, fw1, k1, dl);
                    }
                }
                nq0[t] = q0;
                nq1[t] = q1;
            }
        }
        op.run(tA, tB, cT);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (has_next) {
            *reinterpret_cast<threadgroup uint4*>(&s_mem.ab.X[xr][xc]) = nx0;
            *reinterpret_cast<threadgroup uint4*>(&s_mem.ab.X[xr + 32u][xc]) = nx1;
            #pragma unroll
            for (uint32_t t = 0u; t < 4u; ++t) {
                *reinterpret_cast<threadgroup uint2*>(&s_mem.ab.W[wr][wc_base + t * 16u]) = uint2(nq0[t], nq1[t]);
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
    }

    cT.store(tC);
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (uint32_t idx = tid; idx < c_n * 64u; idx += 256u) {
        const uint32_t mr = idx >> 6;
        const uint32_t nc = idx & 63u;
        const uint32_t out_r = n0 + nc;
        if (out_r < R) {
            float y = float(s_mem.C[mr][nc]) * s_xsc[mr];
            if (apply_rs) y *= rs[out_r];
            const uint64_t out_idx = uint64_t(s_pair[mr]) * a.out_stride + out_r;
            if (a.out_f32 != 0u) reinterpret_cast<device float*>(a.out_va)[out_idx] = y;
            else reinterpret_cast<device uint16_t*>(a.out_va)[out_idx] = hix2_f2h_bits(y);
        }
    }
}

#endif

// Coalesced 128B-cacheline uint4 SoA HI2 + plain8 decode GEMV (32 kt tiles/step, zero s_p3 LDS).
// Grid: (ceil(R/16), m_tokens, 1), Block: (256, 1, 1)
kernel void hix2_v6_gemv_a8_dsv41_soa_u4_c32(
    constant Hix2V5GemvA8Args& a [[buffer(0)]],
    uint3 gid [[threadgroup_position_in_grid]],
    uint3 lid [[thread_position_in_threadgroup]]) {
    const uint32_t rt = gid.x;
    const uint32_t m_idx = gid.y;
    if (m_idx >= a.m_tokens) return;

    uint32_t eid = 0u;
    if (a.router_ids_va != 0ull) {
        const uint32_t raw_eid = reinterpret_cast<device const uint32_t*>(a.router_ids_va)[m_idx];
        if (raw_eid == HIX2_MOE_SKIP_EID) return;
        eid = raw_eid % a.expert_mod;
    } else if (a.expert_mod > 1u) {
        eid = m_idx % a.expert_mod;
    }

    device const Hix2Hi2V6Desc* desc = &reinterpret_cast<device const Hix2Hi2V6Desc*>(a.desc_va)[eid];
    const uint32_t R = desc->r_total;
    const uint32_t K = desc->k_cols;
    if (rt * 16u >= R) return;

    const uint32_t tid = lid.x;
    const uint32_t wave = tid >> 5;
    const uint32_t lane = tid & 31u;
    const uint32_t row_in_tile = lane >> 1;
    const uint32_t half_in_row = lane & 1u;

    const uint32_t xrow = (a.x_src_div > 1u) ? (m_idx / a.x_src_div) : m_idx;
    device const uint32_t* x_u32 = reinterpret_cast<device const uint32_t*>(
        reinterpret_cast<device const int8_t*>(a.x_i8_va) + uint64_t(xrow) * K);
    const float x_sc = reinterpret_cast<device const float*>(a.x_sc_va)[xrow];

    const bool is_soa = (desc->flags & HIX2_HI2V6_FLAG_SOA) != 0u;
    const bool apply_rs = (desc->flags & HIX2_HI2V6_FLAG_APPLY_RS) != 0u;
    const bool has_blk = (desc->blk_scale_va != 0ull) && (desc->blk_k > 0u);
    const bool no_cb3 = (desc->flags & HIX2_HI2V6_FLAG_HAS_CB3) == 0u;
    const uint32_t n_kt = K >> 4;
    device const uint32_t* codes = reinterpret_cast<device const uint32_t*>(desc->codes_va);
    device const float* rs_ptr = apply_rs ? reinterpret_cast<device const float*>(desc->row_scale_va) : nullptr;

    if (is_soa && !has_blk && desc->uniform_cid == 23) {
        const bool u4_ok = ((n_kt & 3u) == 0u) && ((reinterpret_cast<uint64_t>(codes) & 15ull) == 0ull);
        const uint64_t rt_base = uint64_t(rt) * 64ull * n_kt;
        const half h_half = half(0.5h);
        #pragma unroll
        for (uint32_t pass = 0u; pass < 2u; ++pass) {
            const uint32_t r_loc = pass * 8u + wave;
            const uint32_t out_r = rt * 16u + r_loc;
            if (out_r < R) {
                device const uint32_t* p0 = codes + rt_base + uint64_t(4u * r_loc + 0u) * n_kt;
                device const uint32_t* p1 = codes + rt_base + uint64_t(4u * r_loc + 1u) * n_kt;
                device const uint32_t* p2 = codes + rt_base + uint64_t(4u * r_loc + 2u) * n_kt;
                device const uint32_t* p3 = codes + rt_base + uint64_t(4u * r_loc + 3u) * n_kt;
                float acc = 0.0f;
                if (u4_ok) {
                    const uint32_t n_kt4 = n_kt >> 2;
                    device const uint4* q0_4 = reinterpret_cast<device const uint4*>(p0);
                    device const uint4* q1_4 = reinterpret_cast<device const uint4*>(p1);
                    device const uint4* q2_4 = reinterpret_cast<device const uint4*>(p2);
                    device const uint4* q3_4 = reinterpret_cast<device const uint4*>(p3);
                    for (uint32_t k4 = lane; k4 < n_kt4; k4 += 32u) {
                        const uint4 wv0 = q0_4[k4];
                        const uint4 wv1 = q1_4[k4];
                        const uint4 wv2 = q2_4[k4];
                        const uint4 wv3 = q3_4[k4];
                        const uint32_t kt0 = k4 * 4u;
                        const uint4 x0 = *reinterpret_cast<device const uint4*>(x_u32 + (kt0 + 0u) * 4u);
                        const uint4 x1 = *reinterpret_cast<device const uint4*>(x_u32 + (kt0 + 1u) * 4u);
                        const uint4 x2 = *reinterpret_cast<device const uint4*>(x_u32 + (kt0 + 2u) * 4u);
                        const uint4 x3 = *reinterpret_cast<device const uint4*>(x_u32 + (kt0 + 3u) * 4u);
                        acc += float(dot(half4(as_type<char4>(wv0.x)), half4(as_type<char4>(x0.x)) * h_half));
                        acc += float(dot(half4(as_type<char4>(wv1.x)), half4(as_type<char4>(x0.y)) * h_half));
                        acc += float(dot(half4(as_type<char4>(wv2.x)), half4(as_type<char4>(x0.z)) * h_half));
                        acc += float(dot(half4(as_type<char4>(wv3.x)), half4(as_type<char4>(x0.w)) * h_half));
                        acc += float(dot(half4(as_type<char4>(wv0.y)), half4(as_type<char4>(x1.x)) * h_half));
                        acc += float(dot(half4(as_type<char4>(wv1.y)), half4(as_type<char4>(x1.y)) * h_half));
                        acc += float(dot(half4(as_type<char4>(wv2.y)), half4(as_type<char4>(x1.z)) * h_half));
                        acc += float(dot(half4(as_type<char4>(wv3.y)), half4(as_type<char4>(x1.w)) * h_half));
                        acc += float(dot(half4(as_type<char4>(wv0.z)), half4(as_type<char4>(x2.x)) * h_half));
                        acc += float(dot(half4(as_type<char4>(wv1.z)), half4(as_type<char4>(x2.y)) * h_half));
                        acc += float(dot(half4(as_type<char4>(wv2.z)), half4(as_type<char4>(x2.z)) * h_half));
                        acc += float(dot(half4(as_type<char4>(wv3.z)), half4(as_type<char4>(x2.w)) * h_half));
                        acc += float(dot(half4(as_type<char4>(wv0.w)), half4(as_type<char4>(x3.x)) * h_half));
                        acc += float(dot(half4(as_type<char4>(wv1.w)), half4(as_type<char4>(x3.y)) * h_half));
                        acc += float(dot(half4(as_type<char4>(wv2.w)), half4(as_type<char4>(x3.z)) * h_half));
                        acc += float(dot(half4(as_type<char4>(wv3.w)), half4(as_type<char4>(x3.w)) * h_half));
                    }
                } else {
                    for (uint32_t kt = lane; kt < n_kt; kt += 32u) {
                        const uint4 xv = *reinterpret_cast<device const uint4*>(x_u32 + kt * 4u);
                        acc += float(dot(half4(as_type<char4>(p0[kt])), half4(as_type<char4>(xv.x)) * h_half));
                        acc += float(dot(half4(as_type<char4>(p1[kt])), half4(as_type<char4>(xv.y)) * h_half));
                        acc += float(dot(half4(as_type<char4>(p2[kt])), half4(as_type<char4>(xv.z)) * h_half));
                        acc += float(dot(half4(as_type<char4>(p3[kt])), half4(as_type<char4>(xv.w)) * h_half));
                    }
                }
                const float sum = simd_sum(acc);
                if (lane == 0u) {
                    const float rs = apply_rs ? rs_ptr[out_r] : 1.0f;
                    const float y = sum * (2.0f * x_sc * rs);
                    const uint64_t out_idx = uint64_t(m_idx) * a.out_stride + out_r;
                    if (a.out_f32 != 0u) reinterpret_cast<device float*>(a.out_va)[out_idx] = y;
                    else reinterpret_cast<device uint16_t*>(a.out_va)[out_idx] = hix2_f2h_bits(y);
                }
            }
        }
        return;
    }

    threadgroup uint32_t s_w[32][33];
    threadgroup half4 s_x_h4[128];
    threadgroup float s_acc[8][16];

    float f_acc = 0.0f;
    if (is_soa && !has_blk && no_cb3 && desc->n_words <= 32u) {
        const int ucid = desc->uniform_cid;
        const uint32_t nw = desc->n_words;
        const uint32_t wi = tid >> 3;
        const uint32_t q8 = tid & 7u;
        const uint64_t w_base = (uint64_t(rt) * nw + wi) * n_kt;
        const bool base_aligned = ((n_kt & 3u) == 0u) && ((reinterpret_cast<uint64_t>(codes) & 15ull) == 0ull);

        for (uint32_t kt_base = 0u; kt_base < n_kt; kt_base += 32u) {
            const uint32_t c_tiles = min(32u, n_kt - kt_base);
            if (tid < c_tiles * 4u) {
                s_x_h4[tid] = half4(as_type<char4>(x_u32[kt_base * 4u + tid])) * half(0.5h);
            }
            if (wi < nw) {
                const uint64_t roff = w_base + kt_base + q8 * 4u;
                if (base_aligned && c_tiles == 32u) {
                    const uint4 v = *reinterpret_cast<device const uint4*>(codes + roff);
                    s_w[q8 * 4u + 0u][wi] = v.x;
                    s_w[q8 * 4u + 1u][wi] = v.y;
                    s_w[q8 * 4u + 2u][wi] = v.z;
                    s_w[q8 * 4u + 3u][wi] = v.w;
                } else {
                    const uint32_t t0 = q8 * 4u;
                    #pragma unroll
                    for (uint32_t k = 0u; k < 4u; ++k) {
                        if (t0 + k < c_tiles) s_w[t0 + k][wi] = codes[roff + k];
                    }
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);

            #pragma unroll
            for (uint32_t pass = 0u; pass < 4u; ++pass) {
                const uint32_t t = pass * 8u + wave;
                if (t < c_tiles) {
                    uint32_t q0 = 0u, q1 = 0u;
                    hix2_v6_decode_tile_dsv41_lds_reg(s_w[t], ucid, lane, q0, q1);
                    const uint32_t xo = t * 4u + half_in_row * 2u;
                    f_acc += float(dot(half4(as_type<char4>(q0)), s_x_h4[xo + 0u])) +
                             float(dot(half4(as_type<char4>(q1)), s_x_h4[xo + 1u]));
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
    } else {
        const uint32_t r_abs = rt * 16u + row_in_tile;
        const uint32_t tiles_per_blk = has_blk ? (desc->blk_k >> 4) : 1u;
        const uint32_t blk_shift = ctz(tiles_per_blk);
        const bool blk_pow2 = (tiles_per_blk & (tiles_per_blk - 1u)) == 0u;
        const uint32_t n_blk = has_blk ? (K / desc->blk_k) : 0u;
        device const uint32_t* tile_off = reinterpret_cast<device const uint32_t*>(desc->tile_off_va);
        device const uint8_t* tile_cid = reinterpret_cast<device const uint8_t*>(desc->tile_cid_va);
        device const uint16_t* blk_sc = reinterpret_cast<device const uint16_t*>(desc->blk_scale_va);
        for (uint32_t kt = wave; kt < n_kt; kt += 8u) {
            const uint2 x01 = *reinterpret_cast<device const uint2*>(x_u32 + kt * 4u + half_in_row * 2u);
            const half4 xh0 = half4(as_type<char4>(x01.x)) * half(0.5h);
            const half4 xh1 = half4(as_type<char4>(x01.y)) * half(0.5h);
            const uint32_t tile_idx = rt * n_kt + kt;
            const int cid = is_soa ? desc->uniform_cid : static_cast<int>(tile_cid[tile_idx]);
            device const uint32_t* tile_ptr = is_soa
                ? (codes + (uint64_t(rt) * desc->n_words) * n_kt + kt)
                : (codes + tile_off[tile_idx]);
            const uint64_t stride = is_soa ? uint64_t(n_kt) : 1ull;
            uint32_t q0 = 0u, q1 = 0u;
            hix2_v6_decode_tile_coop_w32(desc, tile_ptr, stride, cid, lane, q0, q1);
            const float d = float(dot(half4(as_type<char4>(q0)), xh0)) +
                            float(dot(half4(as_type<char4>(q1)), xh1));
            if (has_blk) {
                const uint32_t blk_idx = blk_pow2 ? (kt >> blk_shift) : (kt / tiles_per_blk);
                f_acc = fma(d, hix2_h_bits2f(blk_sc[uint64_t(r_abs) * n_blk + blk_idx]), f_acc);
            } else {
                f_acc += d;
            }
        }
    }

    const float pair_sum = f_acc + simd_shuffle_xor(f_acc, 1u);
    if (half_in_row == 0u) s_acc[wave][row_in_tile] = pair_sum;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid < 16u) {
        const uint32_t out_r = rt * 16u + tid;
        if (out_r < R) {
            const float rs = apply_rs ? rs_ptr[out_r] : 1.0f;
            float sum = 0.0f;
            #pragma unroll
            for (uint32_t w = 0u; w < 8u; ++w) sum += s_acc[w][tid];
            const float y = sum * (2.0f * x_sc * rs);
            const uint64_t out_idx = uint64_t(m_idx) * a.out_stride + out_r;
            if (a.out_f32 != 0u) reinterpret_cast<device float*>(a.out_va)[out_idx] = y;
            else reinterpret_cast<device uint16_t*>(a.out_va)[out_idx] = hix2_f2h_bits(y);
        }
    }
}

// Dual-rt (32 rows/TG) 128B coalesced SoA decode GEMV for nw <= 16 (halves TG count & doubles X reuse).
// Grid: (ceil(R/32), m_tokens, 1), Block: (256, 1, 1)
kernel void hix2_v6_gemv_a8_dsv41_soa_u4_c32_r2(
    constant Hix2V5GemvA8Args& a [[buffer(0)]],
    uint3 gid [[threadgroup_position_in_grid]],
    uint3 lid [[thread_position_in_threadgroup]]) {
    const uint32_t rt0 = gid.x * 2u;
    const uint32_t m_idx = gid.y;
    if (m_idx >= a.m_tokens) return;

    uint32_t eid = 0u;
    if (a.router_ids_va != 0ull) {
        const uint32_t raw_eid = reinterpret_cast<device const uint32_t*>(a.router_ids_va)[m_idx];
        if (raw_eid == HIX2_MOE_SKIP_EID) return;
        eid = raw_eid % a.expert_mod;
    } else if (a.expert_mod > 1u) {
        eid = m_idx % a.expert_mod;
    }

    device const Hix2Hi2V6Desc* desc = &reinterpret_cast<device const Hix2Hi2V6Desc*>(a.desc_va)[eid];
    const uint32_t R = desc->r_total;
    const uint32_t K = desc->k_cols;
    if (rt0 * 16u >= R) return;
    const uint32_t nw = desc->n_words;
    if ((desc->flags & HIX2_HI2V6_FLAG_SOA) == 0u ||
        (desc->flags & HIX2_HI2V6_FLAG_HAS_CB3) != 0u ||
        desc->blk_k != 0u || nw > 32u || desc->uniform_cid == 23) return;

    const uint32_t tid = lid.x;
    const uint32_t wave = tid >> 5;
    const uint32_t lane = tid & 31u;
    const uint32_t row_in_tile = lane >> 1;
    const uint32_t half_in_row = lane & 1u;
    const uint32_t n_kt = K >> 4;
    const bool apply_rs = (desc->flags & HIX2_HI2V6_FLAG_APPLY_RS) != 0u;
    const int ucid = desc->uniform_cid;

    const uint32_t xrow = (a.x_src_div > 1u) ? (m_idx / a.x_src_div) : m_idx;
    device const uint32_t* x_u32 = reinterpret_cast<device const uint32_t*>(
        reinterpret_cast<device const int8_t*>(a.x_i8_va) + uint64_t(xrow) * K);
    const float x_sc = reinterpret_cast<device const float*>(a.x_sc_va)[xrow];
    device const uint32_t* codes = reinterpret_cast<device const uint32_t*>(desc->codes_va);
    device const float* rs_ptr = apply_rs ? reinterpret_cast<device const float*>(desc->row_scale_va) : nullptr;

    threadgroup uint32_t s_w[2][32][32];
    threadgroup half4 s_x_h4[128];
    threadgroup float s_acc[2][8][16];

    const bool has_r1 = ((rt0 + 1u) * 16u < R);
    const uint32_t rt_l = tid >> 7;
    const uint32_t wi = (tid >> 2) & 31u;
    const uint32_t q4 = tid & 3u;
    const uint32_t ld_rt = rt0 + rt_l;
    const uint64_t w_base = (uint64_t(ld_rt) * nw + wi) * n_kt;
    const bool base_aligned = ((n_kt & 3u) == 0u) && ((reinterpret_cast<uint64_t>(codes) & 15ull) == 0ull);

    float f0 = 0.0f;
    float f1 = 0.0f;
    for (uint32_t kt_base = 0u; kt_base < n_kt; kt_base += 32u) {
        const uint32_t c_tiles = min(32u, n_kt - kt_base);
        if (tid < c_tiles * 4u) {
            s_x_h4[tid] = half4(as_type<char4>(x_u32[kt_base * 4u + tid])) * half(0.5h);
        }
        if ((ld_rt * 16u < R) && wi < nw) {
            const uint64_t roff = w_base + kt_base + q4 * 4u;
            if (base_aligned && c_tiles == 32u) {
                const uint4 v0 = *reinterpret_cast<device const uint4*>(codes + roff);
                const uint4 v1 = *reinterpret_cast<device const uint4*>(codes + roff + 16u);
                s_w[rt_l][q4 * 4u + 0u][wi] = v0.x;
                s_w[rt_l][q4 * 4u + 1u][wi] = v0.y;
                s_w[rt_l][q4 * 4u + 2u][wi] = v0.z;
                s_w[rt_l][q4 * 4u + 3u][wi] = v0.w;
                s_w[rt_l][16u + q4 * 4u + 0u][wi] = v1.x;
                s_w[rt_l][16u + q4 * 4u + 1u][wi] = v1.y;
                s_w[rt_l][16u + q4 * 4u + 2u][wi] = v1.z;
                s_w[rt_l][16u + q4 * 4u + 3u][wi] = v1.w;
            } else {
                const uint32_t t0 = q4 * 4u;
                #pragma unroll
                for (uint32_t k = 0u; k < 4u; ++k) {
                    if (t0 + k < c_tiles) s_w[rt_l][t0 + k][wi] = codes[roff + k];
                    if (16u + t0 + k < c_tiles) s_w[rt_l][16u + t0 + k][wi] = codes[roff + 16u + k];
                }
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        #pragma unroll
        for (uint32_t pass = 0u; pass < 4u; ++pass) {
            const uint32_t t = pass * 8u + wave;
            if (t < c_tiles) {
                const uint32_t xo = t * 4u + half_in_row * 2u;
                const half4 x0 = s_x_h4[xo + 0u];
                const half4 x1 = s_x_h4[xo + 1u];
                uint32_t qa0 = 0u, qa1 = 0u;
                hix2_v6_decode_tile_dsv41_lds_reg(s_w[0][t], ucid, lane, qa0, qa1);
                f0 += float(dot(half4(as_type<char4>(qa0)), x0)) + float(dot(half4(as_type<char4>(qa1)), x1));
                if (has_r1) {
                    uint32_t qb0 = 0u, qb1 = 0u;
                    hix2_v6_decode_tile_dsv41_lds_reg(s_w[1][t], ucid, lane, qb0, qb1);
                    f1 += float(dot(half4(as_type<char4>(qb0)), x0)) + float(dot(half4(as_type<char4>(qb1)), x1));
                }
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    const float ps0 = f0 + simd_shuffle_xor(f0, 1u);
    const float ps1 = f1 + simd_shuffle_xor(f1, 1u);
    if (half_in_row == 0u) {
        s_acc[0][wave][row_in_tile] = ps0;
        if (has_r1) s_acc[1][wave][row_in_tile] = ps1;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (tid < 32u) {
        const uint32_t out_r = rt0 * 16u + tid;
        if (out_r < R) {
            const uint32_t rblk = tid >> 4;
            const uint32_t rloc = tid & 15u;
            const float rs = apply_rs ? rs_ptr[out_r] : 1.0f;
            float sum = 0.0f;
            #pragma unroll
            for (uint32_t w = 0u; w < 8u; ++w) sum += s_acc[rblk][w][rloc];
            const float y = sum * (2.0f * x_sc * rs);
            const uint64_t out_idx = uint64_t(m_idx) * a.out_stride + out_r;
            if (a.out_f32 != 0u) reinterpret_cast<device float*>(a.out_va)[out_idx] = y;
            else reinterpret_cast<device uint16_t*>(a.out_va)[out_idx] = hix2_f2h_bits(y);
        }
    }
}

// Zero-branch tri+plain8 integer-s16 SoA decode GEMV (`slot < 5` / `cid == 23` fast path, fallback to c32).
// Grid: (ceil(R/16), m_tokens, 1), Block: (256, 1, 1)
kernel void hix2_v6_gemv_a8_dsv41_soa_u4_c32_s16(
    constant Hix2V5GemvA8Args& a [[buffer(0)]],
    uint3 gid [[threadgroup_position_in_grid]],
    uint3 lid [[thread_position_in_threadgroup]]) {
    const uint32_t rt = gid.x;
    const uint32_t m_idx = gid.y;
    if (m_idx >= a.m_tokens) return;

    uint32_t eid = 0u;
    if (a.router_ids_va != 0ull) {
        const uint32_t raw_eid = reinterpret_cast<device const uint32_t*>(a.router_ids_va)[m_idx];
        if (raw_eid == HIX2_MOE_SKIP_EID) return;
        eid = raw_eid % a.expert_mod;
    } else if (a.expert_mod > 1u) {
        eid = m_idx % a.expert_mod;
    }

    device const Hix2Hi2V6Desc* desc = &reinterpret_cast<device const Hix2Hi2V6Desc*>(a.desc_va)[eid];
    const uint32_t R = desc->r_total;
    const uint32_t K = desc->k_cols;
    if (rt * 16u >= R) return;

    const uint32_t tid = lid.x;
    const uint32_t wave = tid >> 5;
    const uint32_t lane = tid & 31u;
    const uint32_t row_in_tile = lane >> 1;
    const uint32_t half_in_row = lane & 1u;

    const uint32_t xrow = (a.x_src_div > 1u) ? (m_idx / a.x_src_div) : m_idx;
    device const uint32_t* x_u32 = reinterpret_cast<device const uint32_t*>(
        reinterpret_cast<device const int8_t*>(a.x_i8_va) + uint64_t(xrow) * K);
    const float x_sc = reinterpret_cast<device const float*>(a.x_sc_va)[xrow];

    const bool is_soa = (desc->flags & HIX2_HI2V6_FLAG_SOA) != 0u;
    const bool apply_rs = (desc->flags & HIX2_HI2V6_FLAG_APPLY_RS) != 0u;
    const bool has_blk = (desc->blk_scale_va != 0ull) && (desc->blk_k > 0u);
    const bool no_cb3 = (desc->flags & HIX2_HI2V6_FLAG_HAS_CB3) == 0u;
    const uint32_t n_kt = K >> 4;
    device const uint32_t* codes = reinterpret_cast<device const uint32_t*>(desc->codes_va);
    device const float* rs_ptr = apply_rs ? reinterpret_cast<device const float*>(desc->row_scale_va) : nullptr;

    if (is_soa && !has_blk && desc->uniform_cid == 23) {
        const bool u4_ok = ((n_kt & 3u) == 0u) && ((reinterpret_cast<uint64_t>(codes) & 15ull) == 0ull);
        const uint64_t rt_base = uint64_t(rt) * 64ull * n_kt;
        #pragma unroll
        for (uint32_t pass = 0u; pass < 2u; ++pass) {
            const uint32_t r_loc = pass * 8u + wave;
            const uint32_t out_r = rt * 16u + r_loc;
            if (out_r < R) {
                device const uint32_t* p0 = codes + rt_base + uint64_t(4u * r_loc + 0u) * n_kt;
                device const uint32_t* p1 = codes + rt_base + uint64_t(4u * r_loc + 1u) * n_kt;
                device const uint32_t* p2 = codes + rt_base + uint64_t(4u * r_loc + 2u) * n_kt;
                device const uint32_t* p3 = codes + rt_base + uint64_t(4u * r_loc + 3u) * n_kt;
                int32_t iacc = 0;
                if (u4_ok) {
                    const uint32_t n_kt4 = n_kt >> 2;
                    device const uint4* q0_4 = reinterpret_cast<device const uint4*>(p0);
                    device const uint4* q1_4 = reinterpret_cast<device const uint4*>(p1);
                    device const uint4* q2_4 = reinterpret_cast<device const uint4*>(p2);
                    device const uint4* q3_4 = reinterpret_cast<device const uint4*>(p3);
                    for (uint32_t k4 = lane; k4 < n_kt4; k4 += 32u) {
                        const uint4 wv0 = q0_4[k4]; const uint4 wv1 = q1_4[k4];
                        const uint4 wv2 = q2_4[k4]; const uint4 wv3 = q3_4[k4];
                        const uint32_t kt0 = k4 * 4u;
                        const uint4 x0 = *reinterpret_cast<device const uint4*>(x_u32 + (kt0 + 0u) * 4u);
                        const uint4 x1 = *reinterpret_cast<device const uint4*>(x_u32 + (kt0 + 1u) * 4u);
                        const uint4 x2 = *reinterpret_cast<device const uint4*>(x_u32 + (kt0 + 2u) * 4u);
                        const uint4 x3 = *reinterpret_cast<device const uint4*>(x_u32 + (kt0 + 3u) * 4u);
                        iacc = hix2_dot_i8x4_s16(wv0.x, x0.x, iacc); iacc = hix2_dot_i8x4_s16(wv1.x, x0.y, iacc);
                        iacc = hix2_dot_i8x4_s16(wv2.x, x0.z, iacc); iacc = hix2_dot_i8x4_s16(wv3.x, x0.w, iacc);
                        iacc = hix2_dot_i8x4_s16(wv0.y, x1.x, iacc); iacc = hix2_dot_i8x4_s16(wv1.y, x1.y, iacc);
                        iacc = hix2_dot_i8x4_s16(wv2.y, x1.z, iacc); iacc = hix2_dot_i8x4_s16(wv3.y, x1.w, iacc);
                        iacc = hix2_dot_i8x4_s16(wv0.z, x2.x, iacc); iacc = hix2_dot_i8x4_s16(wv1.z, x2.y, iacc);
                        iacc = hix2_dot_i8x4_s16(wv2.z, x2.z, iacc); iacc = hix2_dot_i8x4_s16(wv3.z, x2.w, iacc);
                        iacc = hix2_dot_i8x4_s16(wv0.w, x3.x, iacc); iacc = hix2_dot_i8x4_s16(wv1.w, x3.y, iacc);
                        iacc = hix2_dot_i8x4_s16(wv2.w, x3.z, iacc); iacc = hix2_dot_i8x4_s16(wv3.w, x3.w, iacc);
                    }
                } else {
                    for (uint32_t kt = lane; kt < n_kt; kt += 32u) {
                        const uint4 xv = *reinterpret_cast<device const uint4*>(x_u32 + kt * 4u);
                        iacc = hix2_dot_i8x4_s16(p0[kt], xv.x, iacc); iacc = hix2_dot_i8x4_s16(p1[kt], xv.y, iacc);
                        iacc = hix2_dot_i8x4_s16(p2[kt], xv.z, iacc); iacc = hix2_dot_i8x4_s16(p3[kt], xv.w, iacc);
                    }
                }
                const int32_t isum = simd_sum(iacc);
                if (lane == 0u) {
                    const float rs = apply_rs ? rs_ptr[out_r] : 1.0f;
                    const float y = float(isum) * (x_sc * rs);
                    const uint64_t out_idx = uint64_t(m_idx) * a.out_stride + out_r;
                    if (a.out_f32 != 0u) reinterpret_cast<device float*>(a.out_va)[out_idx] = y;
                    else reinterpret_cast<device uint16_t*>(a.out_va)[out_idx] = hix2_f2h_bits(y);
                }
            }
        }
        return;
    }

    const int ucid = desc->uniform_cid;
    const uint32_t slot = (ucid >= 0 && ucid < 39) ? static_cast<uint32_t>(kHix2V6Dsv41Slot[ucid]) : 255u;
    if (is_soa && !has_blk && no_cb3 && desc->n_words <= 32u && slot < 5u) {
        threadgroup uint32_t s_w[32][33];
        threadgroup uint32_t s_x[128];
        threadgroup int32_t s_acc[8][16];

        const uint32_t nw = desc->n_words;
        const uint32_t wi = tid >> 3;
        const uint32_t q8 = tid & 7u;
        const uint64_t w_base = (uint64_t(rt) * nw + wi) * n_kt;
        const bool base_aligned = ((n_kt & 3u) == 0u) && ((reinterpret_cast<uint64_t>(codes) & 15ull) == 0ull);

        const uint32_t pk = kHix2V6Dsv41LaneLut[slot][lane];
        const uint32_t idx_a = pk & 0x1Fu;
        const uint32_t idx_b = (pk >> 5) & 0x1Fu;
        const uint32_t sh0 = (pk >> 10) & 0x3Fu;
        const uint32_t sh1 = (pk >> 16) & 0x3Fu;
        const uint32_t idx_f = (pk >> 22) & 0x1Fu;
        const uint32_t fsb = (pk >> 27) & 0x7u;
        const bool has_f = (pk & (1u << 30)) != 0u;
        const uint32_t h = lane & 1u;
        const uint32_t k0 = kHix2V6U24K0[h ? 2u : 0u];
        const uint32_t k1 = kHix2V6U24K0[h ? 3u : 1u];
        const uint32_t dl = static_cast<uint32_t>(kHix2V6Dsv41Delta[slot]);

        int32_t i_acc = 0;
        for (uint32_t kt_base = 0u; kt_base < n_kt; kt_base += 32u) {
            const uint32_t c_tiles = min(32u, n_kt - kt_base);
            if (tid < c_tiles * 4u) s_x[tid] = x_u32[kt_base * 4u + tid];
            if (wi < nw) {
                const uint64_t roff = w_base + kt_base + q8 * 4u;
                if (base_aligned && c_tiles == 32u) {
                    const uint4 v = *reinterpret_cast<device const uint4*>(codes + roff);
                    s_w[q8 * 4u + 0u][wi] = v.x;
                    s_w[q8 * 4u + 1u][wi] = v.y;
                    s_w[q8 * 4u + 2u][wi] = v.z;
                    s_w[q8 * 4u + 3u][wi] = v.w;
                } else {
                    const uint32_t t0 = q8 * 4u;
                    #pragma unroll
                    for (uint32_t k = 0u; k < 4u; ++k) {
                        if (t0 + k < c_tiles) s_w[t0 + k][wi] = codes[roff + k];
                    }
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);

            #pragma unroll
            for (uint32_t pass = 0u; pass < 4u; ++pass) {
                const uint32_t t = pass * 8u + wave;
                if (t < c_tiles) {
                    const uint64_t pair = (static_cast<uint64_t>(s_w[t][idx_a]) << 32) | static_cast<uint64_t>(s_w[t][idx_b]);
                    const uint32_t x0 = static_cast<uint32_t>(pair >> sh0) & 0xFFFFFFu;
                    const uint32_t x1 = static_cast<uint32_t>(pair >> sh1) & 0xFFFFFFu;
                    uint32_t fw0 = 0u, fw1 = 0u;
                    if (has_f) {
                        const uint32_t f_raw = s_w[t][idx_f];
                        fw0 = (f_raw >> fsb) & 0x01010101u;
                        fw1 = (f_raw >> (fsb + 1u)) & 0x01010101u;
                    }
                    const uint32_t q0 = hix2_v6_decode_tri_f1_k(x0, fw0, k0, dl);
                    const uint32_t q1 = hix2_v6_decode_tri_f1_k(x1, fw1, k1, dl);
                    const uint32_t xo = t * 4u + half_in_row * 2u;
                    i_acc = hix2_dot_i8x4_s16(q0, s_x[xo + 0u], i_acc);
                    i_acc = hix2_dot_i8x4_s16(q1, s_x[xo + 1u], i_acc);
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }

        const int32_t pair_sum = i_acc + simd_shuffle_xor(i_acc, 1u);
        if (half_in_row == 0u) s_acc[wave][row_in_tile] = pair_sum;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (tid < 16u) {
            const uint32_t out_r = rt * 16u + tid;
            if (out_r < R) {
                const float rs = apply_rs ? rs_ptr[out_r] : 1.0f;
                int32_t sum = 0;
                #pragma unroll
                for (uint32_t w = 0u; w < 8u; ++w) sum += s_acc[w][tid];
                const float y = float(sum) * (x_sc * rs);
                const uint64_t out_idx = uint64_t(m_idx) * a.out_stride + out_r;
                if (a.out_f32 != 0u) reinterpret_cast<device float*>(a.out_va)[out_idx] = y;
                else reinterpret_cast<device uint16_t*>(a.out_va)[out_idx] = hix2_f2h_bits(y);
            }
        }
        return;
    }

    // General fallback (p3, AoS, blk_scale, or cb3)
    threadgroup uint32_t s_w[32][33];
    threadgroup half4 s_x_h4[128];
    threadgroup float s_acc[8][16];
    float f_acc = 0.0f;
    if (is_soa && !has_blk && no_cb3 && desc->n_words <= 32u) {
        const uint32_t nw = desc->n_words;
        const uint32_t wi = tid >> 3;
        const uint32_t q8 = tid & 7u;
        const uint64_t w_base = (uint64_t(rt) * nw + wi) * n_kt;
        for (uint32_t kt_base = 0u; kt_base < n_kt; kt_base += 32u) {
            const uint32_t c_tiles = min(32u, n_kt - kt_base);
            if (tid < c_tiles * 4u) s_x_h4[tid] = half4(as_type<char4>(x_u32[kt_base * 4u + tid])) * half(0.5h);
            if (wi < nw) {
                const uint64_t roff = w_base + kt_base + q8 * 4u;
                const uint32_t t0 = q8 * 4u;
                #pragma unroll
                for (uint32_t k = 0u; k < 4u; ++k) {
                    if (t0 + k < c_tiles) s_w[t0 + k][wi] = codes[roff + k];
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            #pragma unroll
            for (uint32_t pass = 0u; pass < 4u; ++pass) {
                const uint32_t t = pass * 8u + wave;
                if (t < c_tiles) {
                    uint32_t q0 = 0u, q1 = 0u;
                    hix2_v6_decode_tile_dsv41_lds_reg(s_w[t], ucid, lane, q0, q1);
                    const uint32_t xo = t * 4u + half_in_row * 2u;
                    f_acc += float(dot(half4(as_type<char4>(q0)), s_x_h4[xo + 0u])) +
                             float(dot(half4(as_type<char4>(q1)), s_x_h4[xo + 1u]));
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
    } else {
        const uint32_t r_abs = rt * 16u + row_in_tile;
        const uint32_t tiles_per_blk = has_blk ? (desc->blk_k >> 4) : 1u;
        const uint32_t blk_shift = ctz(tiles_per_blk);
        const bool blk_pow2 = (tiles_per_blk & (tiles_per_blk - 1u)) == 0u;
        const uint32_t n_blk = has_blk ? (K / desc->blk_k) : 0u;
        device const uint32_t* tile_off = reinterpret_cast<device const uint32_t*>(desc->tile_off_va);
        device const uint8_t* tile_cid = reinterpret_cast<device const uint8_t*>(desc->tile_cid_va);
        device const uint16_t* blk_sc = reinterpret_cast<device const uint16_t*>(desc->blk_scale_va);
        for (uint32_t kt = wave; kt < n_kt; kt += 8u) {
            const uint2 x01 = *reinterpret_cast<device const uint2*>(x_u32 + kt * 4u + half_in_row * 2u);
            const half4 xh0 = half4(as_type<char4>(x01.x)) * half(0.5h);
            const half4 xh1 = half4(as_type<char4>(x01.y)) * half(0.5h);
            const uint32_t tile_idx = rt * n_kt + kt;
            const int cid = is_soa ? ucid : static_cast<int>(tile_cid[tile_idx]);
            device const uint32_t* tile_ptr = is_soa
                ? (codes + (uint64_t(rt) * desc->n_words) * n_kt + kt)
                : (codes + tile_off[tile_idx]);
            const uint64_t stride = is_soa ? uint64_t(n_kt) : 1ull;
            uint32_t q0 = 0u, q1 = 0u;
            hix2_v6_decode_tile_coop_w32(desc, tile_ptr, stride, cid, lane, q0, q1);
            const float d = float(dot(half4(as_type<char4>(q0)), xh0)) +
                            float(dot(half4(as_type<char4>(q1)), xh1));
            if (has_blk) {
                const uint32_t blk_idx = blk_pow2 ? (kt >> blk_shift) : (kt / tiles_per_blk);
                f_acc = fma(d, hix2_h_bits2f(blk_sc[uint64_t(r_abs) * n_blk + blk_idx]), f_acc);
            } else {
                f_acc += d;
            }
        }
    }
    const float pair_sum = f_acc + simd_shuffle_xor(f_acc, 1u);
    if (half_in_row == 0u) s_acc[wave][row_in_tile] = pair_sum;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid < 16u) {
        const uint32_t out_r = rt * 16u + tid;
        if (out_r < R) {
            const float rs = apply_rs ? rs_ptr[out_r] : 1.0f;
            float sum = 0.0f;
            #pragma unroll
            for (uint32_t w = 0u; w < 8u; ++w) sum += s_acc[w][tid];
            const float y = sum * (2.0f * x_sc * rs);
            const uint64_t out_idx = uint64_t(m_idx) * a.out_stride + out_r;
            if (a.out_f32 != 0u) reinterpret_cast<device float*>(a.out_va)[out_idx] = y;
            else reinterpret_cast<device uint16_t*>(a.out_va)[out_idx] = hix2_f2h_bits(y);
        }
    }
}

// Register-crossbar (simd_shuffle) HI2 v6.2 SoA int8 GEMV for DSV4.1 (slots 0..4 + plain8):
// Eliminates s_w/s_x threadgroup arrays and all inner-loop barriers (1 barrier total vs 21).
// Grid: (ceil(R/16), m_tokens, 1), Block: (256, 1, 1)
kernel void hix2_v6_gemv_a8_dsv41_soa_shfl(
    constant Hix2V5GemvA8Args& a [[buffer(0)]],
    uint3 gid [[threadgroup_position_in_grid]],
    uint3 lid [[thread_position_in_threadgroup]]) {
    const uint32_t rt = gid.x;
    const uint32_t m_idx = gid.y;
    if (m_idx >= a.m_tokens) return;

    uint32_t eid = 0u;
    if (a.router_ids_va != 0ull) {
        const uint32_t raw_eid = reinterpret_cast<device const uint32_t*>(a.router_ids_va)[m_idx];
        if (raw_eid == HIX2_MOE_SKIP_EID) return;
        eid = raw_eid % a.expert_mod;
    } else if (a.expert_mod > 1u) {
        eid = m_idx % a.expert_mod;
    }

    device const Hix2Hi2V6Desc* desc = &reinterpret_cast<device const Hix2Hi2V6Desc*>(a.desc_va)[eid];
    const uint32_t R = desc->r_total;
    const uint32_t K = desc->k_cols;
    if (rt * 16u >= R) return;

    const uint32_t tid = lid.x;
    const uint32_t wave = tid >> 5;
    const uint32_t lane = tid & 31u;
    const uint32_t row_in_tile = lane >> 1;
    const uint32_t half_in_row = lane & 1u;

    const uint32_t xrow = (a.x_src_div > 1u) ? (m_idx / a.x_src_div) : m_idx;
    device const uint32_t* x_u32 = reinterpret_cast<device const uint32_t*>(
        reinterpret_cast<device const int8_t*>(a.x_i8_va) + uint64_t(xrow) * K);
    const float x_sc = reinterpret_cast<device const float*>(a.x_sc_va)[xrow];

    const bool is_soa = (desc->flags & HIX2_HI2V6_FLAG_SOA) != 0u;
    const bool apply_rs = (desc->flags & HIX2_HI2V6_FLAG_APPLY_RS) != 0u;
    const bool has_blk = (desc->blk_scale_va != 0ull) && (desc->blk_k > 0u);
    const bool no_cb3 = (desc->flags & HIX2_HI2V6_FLAG_HAS_CB3) == 0u;
    const uint32_t n_kt = K >> 4;
    device const uint32_t* codes = reinterpret_cast<device const uint32_t*>(desc->codes_va);
    device const float* rs_ptr = apply_rs ? reinterpret_cast<device const float*>(desc->row_scale_va) : nullptr;

    if (is_soa && !has_blk && desc->uniform_cid == 23) {
        const bool u4_ok = ((n_kt & 3u) == 0u) && ((reinterpret_cast<uint64_t>(codes) & 15ull) == 0ull);
        const uint64_t rt_base = uint64_t(rt) * 64ull * n_kt;
        #pragma unroll
        for (uint32_t pass = 0u; pass < 2u; ++pass) {
            const uint32_t r_loc = pass * 8u + wave;
            const uint32_t out_r = rt * 16u + r_loc;
            if (out_r < R) {
                device const uint32_t* p0 = codes + rt_base + uint64_t(4u * r_loc + 0u) * n_kt;
                device const uint32_t* p1 = codes + rt_base + uint64_t(4u * r_loc + 1u) * n_kt;
                device const uint32_t* p2 = codes + rt_base + uint64_t(4u * r_loc + 2u) * n_kt;
                device const uint32_t* p3 = codes + rt_base + uint64_t(4u * r_loc + 3u) * n_kt;
                int32_t iacc = 0;
                if (u4_ok) {
                    const uint32_t n_kt4 = n_kt >> 2;
                    device const uint4* q0_4 = reinterpret_cast<device const uint4*>(p0);
                    device const uint4* q1_4 = reinterpret_cast<device const uint4*>(p1);
                    device const uint4* q2_4 = reinterpret_cast<device const uint4*>(p2);
                    device const uint4* q3_4 = reinterpret_cast<device const uint4*>(p3);
                    for (uint32_t k4 = lane; k4 < n_kt4; k4 += 32u) {
                        const uint4 wv0 = q0_4[k4]; const uint4 wv1 = q1_4[k4];
                        const uint4 wv2 = q2_4[k4]; const uint4 wv3 = q3_4[k4];
                        const uint32_t kt0 = k4 * 4u;
                        const uint4 x0 = *reinterpret_cast<device const uint4*>(x_u32 + (kt0 + 0u) * 4u);
                        const uint4 x1 = *reinterpret_cast<device const uint4*>(x_u32 + (kt0 + 1u) * 4u);
                        const uint4 x2 = *reinterpret_cast<device const uint4*>(x_u32 + (kt0 + 2u) * 4u);
                        const uint4 x3 = *reinterpret_cast<device const uint4*>(x_u32 + (kt0 + 3u) * 4u);
                        iacc = hix2_dot_i8x4_s16(wv0.x, x0.x, iacc); iacc = hix2_dot_i8x4_s16(wv1.x, x0.y, iacc);
                        iacc = hix2_dot_i8x4_s16(wv2.x, x0.z, iacc); iacc = hix2_dot_i8x4_s16(wv3.x, x0.w, iacc);
                        iacc = hix2_dot_i8x4_s16(wv0.y, x1.x, iacc); iacc = hix2_dot_i8x4_s16(wv1.y, x1.y, iacc);
                        iacc = hix2_dot_i8x4_s16(wv2.y, x1.z, iacc); iacc = hix2_dot_i8x4_s16(wv3.y, x1.w, iacc);
                        iacc = hix2_dot_i8x4_s16(wv0.z, x2.x, iacc); iacc = hix2_dot_i8x4_s16(wv1.z, x2.y, iacc);
                        iacc = hix2_dot_i8x4_s16(wv2.z, x2.z, iacc); iacc = hix2_dot_i8x4_s16(wv3.z, x2.w, iacc);
                        iacc = hix2_dot_i8x4_s16(wv0.w, x3.x, iacc); iacc = hix2_dot_i8x4_s16(wv1.w, x3.y, iacc);
                        iacc = hix2_dot_i8x4_s16(wv2.w, x3.z, iacc); iacc = hix2_dot_i8x4_s16(wv3.w, x3.w, iacc);
                    }
                } else {
                    for (uint32_t kt = lane; kt < n_kt; kt += 32u) {
                        const uint4 xv = *reinterpret_cast<device const uint4*>(x_u32 + kt * 4u);
                        iacc = hix2_dot_i8x4_s16(p0[kt], xv.x, iacc); iacc = hix2_dot_i8x4_s16(p1[kt], xv.y, iacc);
                        iacc = hix2_dot_i8x4_s16(p2[kt], xv.z, iacc); iacc = hix2_dot_i8x4_s16(p3[kt], xv.w, iacc);
                    }
                }
                const int32_t isum = simd_sum(iacc);
                if (lane == 0u) {
                    const float rs = apply_rs ? rs_ptr[out_r] : 1.0f;
                    const float y = float(isum) * (x_sc * rs);
                    const uint64_t out_idx = uint64_t(m_idx) * a.out_stride + out_r;
                    if (a.out_f32 != 0u) reinterpret_cast<device float*>(a.out_va)[out_idx] = y;
                    else reinterpret_cast<device uint16_t*>(a.out_va)[out_idx] = hix2_f2h_bits(y);
                }
            }
        }
        return;
    }

    const int ucid = desc->uniform_cid;
    const uint32_t slot = (ucid >= 0 && ucid < 39) ? static_cast<uint32_t>(kHix2V6Dsv41Slot[ucid]) : 255u;
    if (is_soa && !has_blk && no_cb3 && desc->n_words <= 32u && slot < 5u) {
        const uint32_t nw = desc->n_words;
        const uint64_t w_lane_base = (uint64_t(rt) * nw + lane) * n_kt;
        const bool base_aligned = ((n_kt & 3u) == 0u) && ((reinterpret_cast<uint64_t>(codes) & 15ull) == 0ull);

        const uint32_t pk = kHix2V6Dsv41LaneLut[slot][lane];
        const uint32_t idx_a = pk & 0x1Fu;
        const uint32_t idx_b = (pk >> 5) & 0x1Fu;
        const uint32_t sh0 = (pk >> 10) & 0x3Fu;
        const uint32_t sh1 = (pk >> 16) & 0x3Fu;
        const uint32_t idx_f = (pk >> 22) & 0x1Fu;
        const uint32_t fsb = (pk >> 27) & 0x7u;
        const bool has_f = (pk & (1u << 30)) != 0u;
        const uint32_t h = lane & 1u;
        const uint32_t k0 = kHix2V6U24K0[h ? 2u : 0u];
        const uint32_t k1 = kHix2V6U24K0[h ? 3u : 1u];
        const uint32_t dl = static_cast<uint32_t>(kHix2V6Dsv41Delta[slot]);

        int32_t i_acc = 0;
        for (uint32_t kt0 = wave * 4u; kt0 < n_kt; kt0 += 32u) {
            if (base_aligned && (kt0 + 4u <= n_kt)) {
                const uint4 w4 = (lane < nw)
                    ? *reinterpret_cast<device const uint4*>(codes + w_lane_base + kt0)
                    : uint4(0u);
                const uint32_t xw = (lane < 16u) ? x_u32[kt0 * 4u + lane] : 0u;
                #pragma unroll
                for (uint32_t t = 0u; t < 4u; ++t) {
                    const uint32_t wt = (t == 0u) ? w4.x : (t == 1u) ? w4.y : (t == 2u) ? w4.z : w4.w;
                    const uint32_t wa = simd_shuffle(wt, static_cast<ushort>(idx_a));
                    const uint32_t wb = simd_shuffle(wt, static_cast<ushort>(idx_b));
                    const uint32_t wf = has_f ? simd_shuffle(wt, static_cast<ushort>(idx_f)) : 0u;
                    const uint64_t pair = (static_cast<uint64_t>(wa) << 32) | static_cast<uint64_t>(wb);
                    const uint32_t x0 = static_cast<uint32_t>(pair >> sh0) & 0xFFFFFFu;
                    const uint32_t x1 = static_cast<uint32_t>(pair >> sh1) & 0xFFFFFFu;
                    const uint32_t fw0 = has_f ? ((wf >> fsb) & 0x01010101u) : 0u;
                    const uint32_t fw1 = has_f ? ((wf >> (fsb + 1u)) & 0x01010101u) : 0u;
                    const uint32_t q0 = hix2_v6_decode_tri_f1_k(x0, fw0, k0, dl);
                    const uint32_t q1 = hix2_v6_decode_tri_f1_k(x1, fw1, k1, dl);
                    const uint32_t xo = t * 4u + half_in_row * 2u;
                    const uint32_t xv0 = simd_shuffle(xw, static_cast<ushort>(xo + 0u));
                    const uint32_t xv1 = simd_shuffle(xw, static_cast<ushort>(xo + 1u));
                    i_acc = hix2_dot_i8x4_s16(q0, xv0, i_acc);
                    i_acc = hix2_dot_i8x4_s16(q1, xv1, i_acc);
                }
            } else {
                const uint32_t rem = min(4u, n_kt - kt0);
                for (uint32_t t = 0u; t < rem; ++t) {
                    const uint32_t kt = kt0 + t;
                    const uint32_t wt = (lane < nw) ? codes[w_lane_base + kt] : 0u;
                    const uint32_t xw = (lane < 4u) ? x_u32[kt * 4u + lane] : 0u;
                    const uint32_t wa = simd_shuffle(wt, static_cast<ushort>(idx_a));
                    const uint32_t wb = simd_shuffle(wt, static_cast<ushort>(idx_b));
                    const uint32_t wf = has_f ? simd_shuffle(wt, static_cast<ushort>(idx_f)) : 0u;
                    const uint64_t pair = (static_cast<uint64_t>(wa) << 32) | static_cast<uint64_t>(wb);
                    const uint32_t x0 = static_cast<uint32_t>(pair >> sh0) & 0xFFFFFFu;
                    const uint32_t x1 = static_cast<uint32_t>(pair >> sh1) & 0xFFFFFFu;
                    const uint32_t fw0 = has_f ? ((wf >> fsb) & 0x01010101u) : 0u;
                    const uint32_t fw1 = has_f ? ((wf >> (fsb + 1u)) & 0x01010101u) : 0u;
                    const uint32_t q0 = hix2_v6_decode_tri_f1_k(x0, fw0, k0, dl);
                    const uint32_t q1 = hix2_v6_decode_tri_f1_k(x1, fw1, k1, dl);
                    const uint32_t xv0 = simd_shuffle(xw, static_cast<ushort>(half_in_row * 2u + 0u));
                    const uint32_t xv1 = simd_shuffle(xw, static_cast<ushort>(half_in_row * 2u + 1u));
                    i_acc = hix2_dot_i8x4_s16(q0, xv0, i_acc);
                    i_acc = hix2_dot_i8x4_s16(q1, xv1, i_acc);
                }
            }
        }

        threadgroup int32_t s_acc[8][16];
        const int32_t pair_sum = i_acc + simd_shuffle_xor(i_acc, 1u);
        if (half_in_row == 0u) s_acc[wave][row_in_tile] = pair_sum;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (tid < 16u) {
            const uint32_t out_r = rt * 16u + tid;
            if (out_r < R) {
                const float rs = apply_rs ? rs_ptr[out_r] : 1.0f;
                int32_t sum = 0;
                #pragma unroll
                for (uint32_t w = 0u; w < 8u; ++w) sum += s_acc[w][tid];
                const float y = float(sum) * (x_sc * rs);
                const uint64_t out_idx = uint64_t(m_idx) * a.out_stride + out_r;
                if (a.out_f32 != 0u) reinterpret_cast<device float*>(a.out_va)[out_idx] = y;
                else reinterpret_cast<device uint16_t*>(a.out_va)[out_idx] = hix2_f2h_bits(y);
            }
        }
        return;
    }

    // Fallback for non-slot<5 / AoS / cb3: delegate identically via scalar tile decode
    device const uint32_t* tile_off = reinterpret_cast<device const uint32_t*>(desc->tile_off_va);
    device const uint8_t* tile_cid = reinterpret_cast<device const uint8_t*>(desc->tile_cid_va);
    threadgroup uint8_t s_p3[128];
    hix2_v6_init_p3_lds(tid, s_p3);
    threadgroup half4 s_x_h4[128];
    threadgroup float s_acc[8][16];
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float f_acc = 0.0f;
    for (uint32_t kt_base = 0u; kt_base < n_kt; kt_base += 32u) {
        const uint32_t c_tiles = min(32u, n_kt - kt_base);
        if (tid < c_tiles * 4u) {
            const uint32_t xw = x_u32[kt_base * 4u + tid];
            const char4 xb = as_type<char4>(xw);
            s_x_h4[tid] = half4(float4(int4(xb)));
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (uint32_t pass = 0u; pass < 4u; ++pass) {
            const uint32_t kt = kt_base + pass * 8u + wave;
            if (kt < n_kt) {
                const uint32_t tile_idx = rt * n_kt + kt;
                const int cid = is_soa ? ucid : static_cast<int>(tile_cid[tile_idx]);
                device const uint32_t* tile_ptr = is_soa
                    ? (codes + (uint64_t(rt) * desc->n_words) * n_kt + kt)
                    : (codes + tile_off[tile_idx]);
                const uint64_t stride = is_soa ? uint64_t(n_kt) : 1ull;
                uint32_t q0 = 0u, q1 = 0u;
                hix2_v6_decode_tile_dsv41_w32_lds(tile_ptr, stride, cid, lane, s_p3, q0, q1);
                const char4 b0 = as_type<char4>(q0);
                const char4 b1 = as_type<char4>(q1);
                const uint32_t xo = (kt - kt_base) * 4u + half_in_row * 2u;
                f_acc += dot(half4(float4(int4(b0))), s_x_h4[xo + 0u]);
                f_acc += dot(half4(float4(int4(b1))), s_x_h4[xo + 1u]);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    const float pair_sum = f_acc + simd_shuffle_xor(f_acc, 1u);
    if (half_in_row == 0u) s_acc[wave][row_in_tile] = pair_sum;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid < 16u) {
        const uint32_t out_r = rt * 16u + tid;
        if (out_r < R) {
            const float rs = apply_rs ? rs_ptr[out_r] : 1.0f;
            float sum = 0.0f;
            #pragma unroll
            for (uint32_t w = 0u; w < 8u; ++w) sum += s_acc[w][tid];
            const float y = sum * (x_sc * rs);
            const uint64_t out_idx = uint64_t(m_idx) * a.out_stride + out_r;
            if (a.out_f32 != 0u) reinterpret_cast<device float*>(a.out_va)[out_idx] = y;
            else reinterpret_cast<device uint16_t*>(a.out_va)[out_idx] = hix2_f2h_bits(y);
        }
    }
}

// Fast Wave32 Shuffle + FP16-dot GEMV for all M5U-qad HI2 v6.2 SoA CIDs (slot < 8) + plain8.
// Uses 32-bit funnel shift (zero uint64_t shifts), L1 broadcast x loads (zero x shuffles),
// zero s_w / s_p3 LDS, zero inner barriers, and FP16 dot(half4, half4).
kernel void hix2_v6_gemv_a8_dsv41_soa_h4(
    constant Hix2V5GemvA8Args& a [[buffer(0)]],
    uint3 gid [[threadgroup_position_in_grid]],
    uint3 lid [[thread_position_in_threadgroup]]) {
    const uint32_t rt = gid.x;
    const uint32_t m_idx = gid.y;
    if (m_idx >= a.m_tokens) return;

    uint32_t eid = 0u;
    if (a.router_ids_va != 0ull) {
        const uint32_t raw_eid = reinterpret_cast<device const uint32_t*>(a.router_ids_va)[m_idx];
        if (raw_eid == HIX2_MOE_SKIP_EID) return;
        eid = raw_eid % a.expert_mod;
    } else if (a.expert_mod > 1u) {
        eid = m_idx % a.expert_mod;
    }

    device const Hix2Hi2V6Desc* desc = &reinterpret_cast<device const Hix2Hi2V6Desc*>(a.desc_va)[eid];
    const uint32_t R = desc->r_total;
    const uint32_t K = desc->k_cols;
    if (rt * 16u >= R) return;

    const uint32_t tid = lid.x;
    const uint32_t wave = tid >> 5;
    const uint32_t lane = tid & 31u;
    const uint32_t row_in_tile = lane >> 1;
    const uint32_t half_in_row = lane & 1u;

    const uint32_t xrow = (a.x_src_div > 1u) ? (m_idx / a.x_src_div) : m_idx;
    device const uint32_t* x_u32 = reinterpret_cast<device const uint32_t*>(
        reinterpret_cast<device const int8_t*>(a.x_i8_va) + uint64_t(xrow) * K);
    const float x_sc = reinterpret_cast<device const float*>(a.x_sc_va)[xrow];

    const bool is_soa = (desc->flags & HIX2_HI2V6_FLAG_SOA) != 0u;
    const bool apply_rs = (desc->flags & HIX2_HI2V6_FLAG_APPLY_RS) != 0u;
    const bool has_blk = (desc->blk_scale_va != 0ull) && (desc->blk_k > 0u);
    const bool no_cb3 = (desc->flags & HIX2_HI2V6_FLAG_HAS_CB3) == 0u;
    const uint32_t n_kt = K >> 4;
    device const uint32_t* codes = reinterpret_cast<device const uint32_t*>(desc->codes_va);
    device const float* rs_ptr = apply_rs ? reinterpret_cast<device const float*>(desc->row_scale_va) : nullptr;

    if (is_soa && !has_blk && desc->uniform_cid == 23) {
        const half h_half = half(0.5h);
        const bool u4_ok = ((n_kt & 3u) == 0u) && ((reinterpret_cast<uint64_t>(codes) & 15ull) == 0ull);
        const uint64_t rt_base = uint64_t(rt) * 64ull * n_kt;
        #pragma unroll
        for (uint32_t pass = 0u; pass < 2u; ++pass) {
            const uint32_t r_loc = pass * 8u + wave;
            const uint32_t out_r = rt * 16u + r_loc;
            if (out_r < R) {
                device const uint32_t* p0 = codes + rt_base + uint64_t(4u * r_loc + 0u) * n_kt;
                device const uint32_t* p1 = codes + rt_base + uint64_t(4u * r_loc + 1u) * n_kt;
                device const uint32_t* p2 = codes + rt_base + uint64_t(4u * r_loc + 2u) * n_kt;
                device const uint32_t* p3 = codes + rt_base + uint64_t(4u * r_loc + 3u) * n_kt;
                float acc = 0.0f;
                if (u4_ok) {
                    const uint32_t n_kt4 = n_kt >> 2;
                    device const uint4* q0_4 = reinterpret_cast<device const uint4*>(p0);
                    device const uint4* q1_4 = reinterpret_cast<device const uint4*>(p1);
                    device const uint4* q2_4 = reinterpret_cast<device const uint4*>(p2);
                    device const uint4* q3_4 = reinterpret_cast<device const uint4*>(p3);
                    for (uint32_t k4 = lane; k4 < n_kt4; k4 += 32u) {
                        const uint4 wv0 = q0_4[k4]; const uint4 wv1 = q1_4[k4];
                        const uint4 wv2 = q2_4[k4]; const uint4 wv3 = q3_4[k4];
                        const uint32_t kt0 = k4 * 4u;
                        const uint4 x0 = *reinterpret_cast<device const uint4*>(x_u32 + (kt0 + 0u) * 4u);
                        const uint4 x1 = *reinterpret_cast<device const uint4*>(x_u32 + (kt0 + 1u) * 4u);
                        const uint4 x2 = *reinterpret_cast<device const uint4*>(x_u32 + (kt0 + 2u) * 4u);
                        const uint4 x3 = *reinterpret_cast<device const uint4*>(x_u32 + (kt0 + 3u) * 4u);
                        const half4 x00 = half4(as_type<char4>(x0.x)) * h_half;
                        const half4 x01 = half4(as_type<char4>(x0.y)) * h_half;
                        const half4 x02 = half4(as_type<char4>(x0.z)) * h_half;
                        const half4 x03 = half4(as_type<char4>(x0.w)) * h_half;
                        acc += float(dot(half4(as_type<char4>(wv0.x)), x00));
                        acc += float(dot(half4(as_type<char4>(wv1.x)), x01));
                        acc += float(dot(half4(as_type<char4>(wv2.x)), x02));
                        acc += float(dot(half4(as_type<char4>(wv3.x)), x03));
                        const half4 x10 = half4(as_type<char4>(x1.x)) * h_half;
                        const half4 x11 = half4(as_type<char4>(x1.y)) * h_half;
                        const half4 x12 = half4(as_type<char4>(x1.z)) * h_half;
                        const half4 x13 = half4(as_type<char4>(x1.w)) * h_half;
                        acc += float(dot(half4(as_type<char4>(wv0.y)), x10));
                        acc += float(dot(half4(as_type<char4>(wv1.y)), x11));
                        acc += float(dot(half4(as_type<char4>(wv2.y)), x12));
                        acc += float(dot(half4(as_type<char4>(wv3.y)), x13));
                        const half4 x20 = half4(as_type<char4>(x2.x)) * h_half;
                        const half4 x21 = half4(as_type<char4>(x2.y)) * h_half;
                        const half4 x22 = half4(as_type<char4>(x2.z)) * h_half;
                        const half4 x23 = half4(as_type<char4>(x2.w)) * h_half;
                        acc += float(dot(half4(as_type<char4>(wv0.z)), x20));
                        acc += float(dot(half4(as_type<char4>(wv1.z)), x21));
                        acc += float(dot(half4(as_type<char4>(wv2.z)), x22));
                        acc += float(dot(half4(as_type<char4>(wv3.z)), x23));
                        const half4 x30 = half4(as_type<char4>(x3.x)) * h_half;
                        const half4 x31 = half4(as_type<char4>(x3.y)) * h_half;
                        const half4 x32 = half4(as_type<char4>(x3.z)) * h_half;
                        const half4 x33 = half4(as_type<char4>(x3.w)) * h_half;
                        acc += float(dot(half4(as_type<char4>(wv0.w)), x30));
                        acc += float(dot(half4(as_type<char4>(wv1.w)), x31));
                        acc += float(dot(half4(as_type<char4>(wv2.w)), x32));
                        acc += float(dot(half4(as_type<char4>(wv3.w)), x33));
                    }
                } else {
                    for (uint32_t kt = lane; kt < n_kt; kt += 32u) {
                        const uint4 xv = *reinterpret_cast<device const uint4*>(x_u32 + kt * 4u);
                        acc += float(dot(half4(as_type<char4>(p0[kt])), half4(as_type<char4>(xv.x)) * h_half));
                        acc += float(dot(half4(as_type<char4>(p1[kt])), half4(as_type<char4>(xv.y)) * h_half));
                        acc += float(dot(half4(as_type<char4>(p2[kt])), half4(as_type<char4>(xv.z)) * h_half));
                        acc += float(dot(half4(as_type<char4>(p3[kt])), half4(as_type<char4>(xv.w)) * h_half));
                    }
                }
                const float sum = simd_sum(acc);
                if (lane == 0u) {
                    const float rs = apply_rs ? rs_ptr[out_r] : 1.0f;
                    const float y = sum * (2.0f * x_sc * rs);
                    const uint64_t out_idx = uint64_t(m_idx) * a.out_stride + out_r;
                    if (a.out_f32 != 0u) reinterpret_cast<device float*>(a.out_va)[out_idx] = y;
                    else reinterpret_cast<device uint16_t*>(a.out_va)[out_idx] = hix2_f2h_bits(y);
                }
            }
        }
        return;
    }

    const int ucid = desc->uniform_cid;
    const uint32_t slot = (ucid >= 0 && ucid < 39) ? static_cast<uint32_t>(kHix2V6Dsv41Slot[ucid]) : 255u;
    if (is_soa && !has_blk && no_cb3 && desc->n_words <= 32u && slot < 8u) {
        const uint32_t nw = desc->n_words;
        const uint64_t w_lane_base = (uint64_t(rt) * nw + lane) * n_kt;
        const bool base_aligned = ((n_kt & 3u) == 0u) && ((reinterpret_cast<uint64_t>(codes) & 15ull) == 0ull);

        const uint32_t pk = kHix2V6Dsv41LaneLut[slot][lane];
        const uint32_t idx_a = pk & 0x1Fu;
        const uint32_t idx_b = (pk >> 5) & 0x1Fu;
        const uint32_t sh0 = (pk >> 10) & 0x3Fu;
        const uint32_t sh1 = (pk >> 16) & 0x3Fu;
        const uint32_t idx_f = (pk >> 22) & 0x1Fu;
        const uint32_t fsb = (pk >> 27) & 0x7u;
        const bool has_f = (pk & (1u << 30)) != 0u;
        const bool is_p3 = (pk & (1u << 31)) != 0u;
        const bool ge32_0 = (sh0 >= 32u);
        const uint32_t rsh0 = ge32_0 ? (sh0 - 32u) : sh0;
        const uint32_t lsh0 = 32u - rsh0;
        const bool ge32_1 = (sh1 >= 32u);
        const uint32_t rsh1 = ge32_1 ? (sh1 - 32u) : sh1;
        const uint32_t lsh1 = 32u - rsh1;
        const uint32_t h = lane & 1u;
        const uint32_t k0 = kHix2V6U24K0[h ? 2u : 0u];
        const uint32_t k1 = kHix2V6U24K0[h ? 3u : 1u];
        const uint32_t dl = static_cast<uint32_t>(kHix2V6Dsv41Delta[slot]);

        float f_acc = 0.0f;
        if (is_p3) {
            for (uint32_t kt0 = wave * 4u; kt0 < n_kt; kt0 += 32u) {
                if (base_aligned && (kt0 + 4u <= n_kt)) {
                    const uint4 w4 = (lane < nw)
                        ? *reinterpret_cast<device const uint4*>(codes + w_lane_base + kt0)
                        : uint4(0u);
                    const uint2 xv0 = *reinterpret_cast<device const uint2*>(x_u32 + (kt0 + 0u) * 4u + half_in_row * 2u);
                    const uint2 xv1 = *reinterpret_cast<device const uint2*>(x_u32 + (kt0 + 1u) * 4u + half_in_row * 2u);
                    const uint2 xv2 = *reinterpret_cast<device const uint2*>(x_u32 + (kt0 + 2u) * 4u + half_in_row * 2u);
                    const uint2 xv3 = *reinterpret_cast<device const uint2*>(x_u32 + (kt0 + 3u) * 4u + half_in_row * 2u);
                    #pragma unroll
                    for (uint32_t t = 0u; t < 4u; ++t) {
                        const uint32_t wt = (t == 0u) ? w4.x : (t == 1u) ? w4.y : (t == 2u) ? w4.z : w4.w;
                        const uint2 xv = (t == 0u) ? xv0 : (t == 1u) ? xv1 : (t == 2u) ? xv2 : xv3;
                        const uint32_t wa = simd_shuffle(wt, static_cast<ushort>(idx_a));
                        const uint32_t wb = simd_shuffle(wt, static_cast<ushort>(idx_b));
                        const uint32_t wf = simd_shuffle(wt, static_cast<ushort>(idx_f));
                        const uint32_t x0 = (ge32_0 ? (wa >> rsh0) : ((wa << lsh0) | (wb >> rsh0))) & 0xFFFFFFu;
                        const uint32_t x1 = (ge32_1 ? (wa >> rsh1) : ((wa << lsh1) | (wb >> rsh1))) & 0xFFFFFFu;
                        const uint32_t fw0 = (wf >> fsb) & 0x01010101u;
                        const uint32_t fw1 = (wf >> (fsb + 1u)) & 0x01010101u;
                        const uint32_t q0 = hix2_v6_decode_p3_f1_k(x0, fw0, k0, dl);
                        const uint32_t q1 = hix2_v6_decode_p3_f1_k(x1, fw1, k1, dl);
                        f_acc += float(dot(half4(as_type<char4>(q0)), half4(as_type<char4>(xv.x))));
                        f_acc += float(dot(half4(as_type<char4>(q1)), half4(as_type<char4>(xv.y))));
                    }
                } else {
                    const uint32_t rem = min(4u, n_kt - kt0);
                    for (uint32_t t = 0u; t < rem; ++t) {
                        const uint32_t kt = kt0 + t;
                        const uint32_t wt = (lane < nw) ? codes[w_lane_base + kt] : 0u;
                        const uint2 xv = *reinterpret_cast<device const uint2*>(x_u32 + kt * 4u + half_in_row * 2u);
                        const uint32_t wa = simd_shuffle(wt, static_cast<ushort>(idx_a));
                        const uint32_t wb = simd_shuffle(wt, static_cast<ushort>(idx_b));
                        const uint32_t wf = simd_shuffle(wt, static_cast<ushort>(idx_f));
                        const uint32_t x0 = (ge32_0 ? (wa >> rsh0) : ((wa << lsh0) | (wb >> rsh0))) & 0xFFFFFFu;
                        const uint32_t x1 = (ge32_1 ? (wa >> rsh1) : ((wa << lsh1) | (wb >> rsh1))) & 0xFFFFFFu;
                        const uint32_t fw0 = (wf >> fsb) & 0x01010101u;
                        const uint32_t fw1 = (wf >> (fsb + 1u)) & 0x01010101u;
                        const uint32_t q0 = hix2_v6_decode_p3_f1_k(x0, fw0, k0, dl);
                        const uint32_t q1 = hix2_v6_decode_p3_f1_k(x1, fw1, k1, dl);
                        f_acc += float(dot(half4(as_type<char4>(q0)), half4(as_type<char4>(xv.x))));
                        f_acc += float(dot(half4(as_type<char4>(q1)), half4(as_type<char4>(xv.y))));
                    }
                }
            }
        } else if (has_f) {
            for (uint32_t kt0 = wave * 4u; kt0 < n_kt; kt0 += 32u) {
                if (base_aligned && (kt0 + 4u <= n_kt)) {
                    const uint4 w4 = (lane < nw)
                        ? *reinterpret_cast<device const uint4*>(codes + w_lane_base + kt0)
                        : uint4(0u);
                    const uint2 xv0 = *reinterpret_cast<device const uint2*>(x_u32 + (kt0 + 0u) * 4u + half_in_row * 2u);
                    const uint2 xv1 = *reinterpret_cast<device const uint2*>(x_u32 + (kt0 + 1u) * 4u + half_in_row * 2u);
                    const uint2 xv2 = *reinterpret_cast<device const uint2*>(x_u32 + (kt0 + 2u) * 4u + half_in_row * 2u);
                    const uint2 xv3 = *reinterpret_cast<device const uint2*>(x_u32 + (kt0 + 3u) * 4u + half_in_row * 2u);
                    #pragma unroll
                    for (uint32_t t = 0u; t < 4u; ++t) {
                        const uint32_t wt = (t == 0u) ? w4.x : (t == 1u) ? w4.y : (t == 2u) ? w4.z : w4.w;
                        const uint2 xv = (t == 0u) ? xv0 : (t == 1u) ? xv1 : (t == 2u) ? xv2 : xv3;
                        const uint32_t wa = simd_shuffle(wt, static_cast<ushort>(idx_a));
                        const uint32_t wb = simd_shuffle(wt, static_cast<ushort>(idx_b));
                        const uint32_t wf = simd_shuffle(wt, static_cast<ushort>(idx_f));
                        const uint32_t x0 = (ge32_0 ? (wa >> rsh0) : ((wa << lsh0) | (wb >> rsh0))) & 0xFFFFFFu;
                        const uint32_t x1 = (ge32_1 ? (wa >> rsh1) : ((wa << lsh1) | (wb >> rsh1))) & 0xFFFFFFu;
                        const uint32_t fw0 = (wf >> fsb) & 0x01010101u;
                        const uint32_t fw1 = (wf >> (fsb + 1u)) & 0x01010101u;
                        const uint32_t q0 = hix2_v6_decode_tri_f1_k(x0, fw0, k0, dl);
                        const uint32_t q1 = hix2_v6_decode_tri_f1_k(x1, fw1, k1, dl);
                        f_acc += float(dot(half4(as_type<char4>(q0)), half4(as_type<char4>(xv.x))));
                        f_acc += float(dot(half4(as_type<char4>(q1)), half4(as_type<char4>(xv.y))));
                    }
                } else {
                    const uint32_t rem = min(4u, n_kt - kt0);
                    for (uint32_t t = 0u; t < rem; ++t) {
                        const uint32_t kt = kt0 + t;
                        const uint32_t wt = (lane < nw) ? codes[w_lane_base + kt] : 0u;
                        const uint2 xv = *reinterpret_cast<device const uint2*>(x_u32 + kt * 4u + half_in_row * 2u);
                        const uint32_t wa = simd_shuffle(wt, static_cast<ushort>(idx_a));
                        const uint32_t wb = simd_shuffle(wt, static_cast<ushort>(idx_b));
                        const uint32_t wf = simd_shuffle(wt, static_cast<ushort>(idx_f));
                        const uint32_t x0 = (ge32_0 ? (wa >> rsh0) : ((wa << lsh0) | (wb >> rsh0))) & 0xFFFFFFu;
                        const uint32_t x1 = (ge32_1 ? (wa >> rsh1) : ((wa << lsh1) | (wb >> rsh1))) & 0xFFFFFFu;
                        const uint32_t fw0 = (wf >> fsb) & 0x01010101u;
                        const uint32_t fw1 = (wf >> (fsb + 1u)) & 0x01010101u;
                        const uint32_t q0 = hix2_v6_decode_tri_f1_k(x0, fw0, k0, dl);
                        const uint32_t q1 = hix2_v6_decode_tri_f1_k(x1, fw1, k1, dl);
                        f_acc += float(dot(half4(as_type<char4>(q0)), half4(as_type<char4>(xv.x))));
                        f_acc += float(dot(half4(as_type<char4>(q1)), half4(as_type<char4>(xv.y))));
                    }
                }
            }
        } else {
            for (uint32_t kt0 = wave * 4u; kt0 < n_kt; kt0 += 32u) {
                if (base_aligned && (kt0 + 4u <= n_kt)) {
                    const uint4 w4 = (lane < nw)
                        ? *reinterpret_cast<device const uint4*>(codes + w_lane_base + kt0)
                        : uint4(0u);
                    const uint2 xv0 = *reinterpret_cast<device const uint2*>(x_u32 + (kt0 + 0u) * 4u + half_in_row * 2u);
                    const uint2 xv1 = *reinterpret_cast<device const uint2*>(x_u32 + (kt0 + 1u) * 4u + half_in_row * 2u);
                    const uint2 xv2 = *reinterpret_cast<device const uint2*>(x_u32 + (kt0 + 2u) * 4u + half_in_row * 2u);
                    const uint2 xv3 = *reinterpret_cast<device const uint2*>(x_u32 + (kt0 + 3u) * 4u + half_in_row * 2u);
                    #pragma unroll
                    for (uint32_t t = 0u; t < 4u; ++t) {
                        const uint32_t wt = (t == 0u) ? w4.x : (t == 1u) ? w4.y : (t == 2u) ? w4.z : w4.w;
                        const uint2 xv = (t == 0u) ? xv0 : (t == 1u) ? xv1 : (t == 2u) ? xv2 : xv3;
                        const uint32_t wa = simd_shuffle(wt, static_cast<ushort>(idx_a));
                        const uint32_t wb = simd_shuffle(wt, static_cast<ushort>(idx_b));
                        const uint32_t x0 = (ge32_0 ? (wa >> rsh0) : ((wa << lsh0) | (wb >> rsh0))) & 0xFFFFFFu;
                        const uint32_t x1 = (ge32_1 ? (wa >> rsh1) : ((wa << lsh1) | (wb >> rsh1))) & 0xFFFFFFu;
                        const uint32_t q0 = hix2_v6_decode_tri_f1_k(x0, 0u, k0, 0u);
                        const uint32_t q1 = hix2_v6_decode_tri_f1_k(x1, 0u, k1, 0u);
                        f_acc += float(dot(half4(as_type<char4>(q0)), half4(as_type<char4>(xv.x))));
                        f_acc += float(dot(half4(as_type<char4>(q1)), half4(as_type<char4>(xv.y))));
                    }
                } else {
                    const uint32_t rem = min(4u, n_kt - kt0);
                    for (uint32_t t = 0u; t < rem; ++t) {
                        const uint32_t kt = kt0 + t;
                        const uint32_t wt = (lane < nw) ? codes[w_lane_base + kt] : 0u;
                        const uint2 xv = *reinterpret_cast<device const uint2*>(x_u32 + kt * 4u + half_in_row * 2u);
                        const uint32_t wa = simd_shuffle(wt, static_cast<ushort>(idx_a));
                        const uint32_t wb = simd_shuffle(wt, static_cast<ushort>(idx_b));
                        const uint32_t x0 = (ge32_0 ? (wa >> rsh0) : ((wa << lsh0) | (wb >> rsh0))) & 0xFFFFFFu;
                        const uint32_t x1 = (ge32_1 ? (wa >> rsh1) : ((wa << lsh1) | (wb >> rsh1))) & 0xFFFFFFu;
                        const uint32_t q0 = hix2_v6_decode_tri_f1_k(x0, 0u, k0, 0u);
                        const uint32_t q1 = hix2_v6_decode_tri_f1_k(x1, 0u, k1, 0u);
                        f_acc += float(dot(half4(as_type<char4>(q0)), half4(as_type<char4>(xv.x))));
                        f_acc += float(dot(half4(as_type<char4>(q1)), half4(as_type<char4>(xv.y))));
                    }
                }
            }
        }

        threadgroup float s_acc[8][16];
        const float pair_sum = f_acc + simd_shuffle_xor(f_acc, 1u);
        if (half_in_row == 0u) s_acc[wave][row_in_tile] = pair_sum;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (tid < 16u) {
            const uint32_t out_r = rt * 16u + tid;
            if (out_r < R) {
                const float rs = apply_rs ? rs_ptr[out_r] : 1.0f;
                float sum = 0.0f;
                #pragma unroll
                for (uint32_t w = 0u; w < 8u; ++w) sum += s_acc[w][tid];
                const float y = sum * (x_sc * rs);
                const uint64_t out_idx = uint64_t(m_idx) * a.out_stride + out_r;
                if (a.out_f32 != 0u) reinterpret_cast<device float*>(a.out_va)[out_idx] = y;
                else reinterpret_cast<device uint16_t*>(a.out_va)[out_idx] = hix2_f2h_bits(y);
            }
        }
        return;
    }

    // Fallback for non-slot<8 / AoS / cb3: delegate identically via scalar tile decode
    const half h_half = half(0.5h);
    device const uint32_t* tile_off = reinterpret_cast<device const uint32_t*>(desc->tile_off_va);
    device const uint8_t* tile_cid = reinterpret_cast<device const uint8_t*>(desc->tile_cid_va);
    threadgroup uint8_t s_p3[128];
    hix2_v6_init_p3_lds(tid, s_p3);
    threadgroup half4 s_x_h4[128];
    threadgroup float s_acc[8][16];
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float f_acc = 0.0f;
    for (uint32_t kt_base = 0u; kt_base < n_kt; kt_base += 32u) {
        const uint32_t c_tiles = min(32u, n_kt - kt_base);
        if (tid < c_tiles * 4u) {
            s_x_h4[tid] = half4(as_type<char4>(x_u32[kt_base * 4u + tid])) * h_half;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (uint32_t pass = 0u; pass < 4u; ++pass) {
            const uint32_t kt = kt_base + pass * 8u + wave;
            if (kt < n_kt) {
                const uint32_t tile_idx = rt * n_kt + kt;
                const int cid = is_soa ? ucid : static_cast<int>(tile_cid[tile_idx]);
                device const uint32_t* tile_ptr = is_soa
                    ? (codes + (uint64_t(rt) * desc->n_words) * n_kt + kt)
                    : (codes + tile_off[tile_idx]);
                const uint64_t stride = is_soa ? uint64_t(n_kt) : 1ull;
                uint32_t q0 = 0u, q1 = 0u;
                hix2_v6_decode_tile_dsv41_w32_lds(tile_ptr, stride, cid, lane, s_p3, q0, q1);
                const uint32_t xo = (kt - kt_base) * 4u + half_in_row * 2u;
                f_acc += float(dot(half4(as_type<char4>(q0)), s_x_h4[xo + 0u]));
                f_acc += float(dot(half4(as_type<char4>(q1)), s_x_h4[xo + 1u]));
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    const float pair_sum = f_acc + simd_shuffle_xor(f_acc, 1u);
    if (half_in_row == 0u) s_acc[wave][row_in_tile] = pair_sum;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid < 16u) {
        const uint32_t out_r = rt * 16u + tid;
        if (out_r < R) {
            const float rs = apply_rs ? rs_ptr[out_r] : 1.0f;
            float sum = 0.0f;
            #pragma unroll
            for (uint32_t w = 0u; w < 8u; ++w) sum += s_acc[w][tid];
            const float y = sum * (2.0f * x_sc * rs);
            const uint64_t out_idx = uint64_t(m_idx) * a.out_stride + out_r;
            if (a.out_f32 != 0u) reinterpret_cast<device float*>(a.out_va)[out_idx] = y;
            else reinterpret_cast<device uint16_t*>(a.out_va)[out_idx] = hix2_f2h_bits(y);
        }
    }
}

// Plain8 (cid=23, SoA) 4-rows/TG GEMV: grid=(ceil(R/4), m_tokens, 1), block=(128, 1, 1) -> 4x grid for small-N projections.
kernel void hix2_v6_gemv_a8_dsv41_p8_r4(
    constant Hix2V5GemvA8Args& a [[buffer(0)]],
    uint3 gid [[threadgroup_position_in_grid]],
    uint3 lid [[thread_position_in_threadgroup]]) {
    const uint32_t r4 = gid.x;
    const uint32_t m_idx = gid.y;
    if (m_idx >= a.m_tokens) return;

    uint32_t eid = 0u;
    if (a.router_ids_va != 0ull) {
        const uint32_t raw_eid = reinterpret_cast<device const uint32_t*>(a.router_ids_va)[m_idx];
        if (raw_eid == HIX2_MOE_SKIP_EID) return;
        eid = raw_eid % a.expert_mod;
    } else if (a.expert_mod > 1u) {
        eid = m_idx % a.expert_mod;
    }

    device const Hix2Hi2V6Desc* desc = &reinterpret_cast<device const Hix2Hi2V6Desc*>(a.desc_va)[eid];
    const uint32_t R = desc->r_total;
    const uint32_t K = desc->k_cols;
    const uint32_t tid = lid.x;
    const uint32_t wave = tid >> 5;
    const uint32_t lane = tid & 31u;
    const uint32_t out_r = r4 * 4u + wave;
    if (out_r >= R) return;

    const uint32_t rt = out_r >> 4;
    const uint32_t r_loc = out_r & 15u;
    const uint32_t n_kt = K >> 4;
    const uint32_t xrow = (a.x_src_div > 1u) ? (m_idx / a.x_src_div) : m_idx;
    device const uint32_t* x_u32 = reinterpret_cast<device const uint32_t*>(
        reinterpret_cast<device const int8_t*>(a.x_i8_va) + uint64_t(xrow) * K);
    const float x_sc = reinterpret_cast<device const float*>(a.x_sc_va)[xrow];
    const bool apply_rs = (desc->flags & HIX2_HI2V6_FLAG_APPLY_RS) != 0u;
    device const uint32_t* codes = reinterpret_cast<device const uint32_t*>(desc->codes_va);
    device const float* rs_ptr = apply_rs ? reinterpret_cast<device const float*>(desc->row_scale_va) : nullptr;

    const uint64_t row_base = uint64_t(rt) * 64ull * n_kt + uint64_t(4u * r_loc) * n_kt;
    device const uint32_t* p0 = codes + row_base + uint64_t(0u) * n_kt;
    device const uint32_t* p1 = codes + row_base + uint64_t(1u) * n_kt;
    device const uint32_t* p2 = codes + row_base + uint64_t(2u) * n_kt;
    device const uint32_t* p3 = codes + row_base + uint64_t(3u) * n_kt;

    float acc = 0.0f;
    if (((n_kt & 3u) == 0u) && ((reinterpret_cast<uint64_t>(codes) & 15ull) == 0ull)) {
        const uint32_t n_kt4 = n_kt >> 2;
        device const uint4* q0_4 = reinterpret_cast<device const uint4*>(p0);
        device const uint4* q1_4 = reinterpret_cast<device const uint4*>(p1);
        device const uint4* q2_4 = reinterpret_cast<device const uint4*>(p2);
        device const uint4* q3_4 = reinterpret_cast<device const uint4*>(p3);
        for (uint32_t k4 = lane; k4 < n_kt4; k4 += 32u) {
            const uint4 wv0 = q0_4[k4]; const uint4 wv1 = q1_4[k4];
            const uint4 wv2 = q2_4[k4]; const uint4 wv3 = q3_4[k4];
            const uint32_t kt0 = k4 * 4u;
            const uint4 x0 = *reinterpret_cast<device const uint4*>(x_u32 + (kt0 + 0u) * 4u);
            const uint4 x1 = *reinterpret_cast<device const uint4*>(x_u32 + (kt0 + 1u) * 4u);
            const uint4 x2 = *reinterpret_cast<device const uint4*>(x_u32 + (kt0 + 2u) * 4u);
            const uint4 x3 = *reinterpret_cast<device const uint4*>(x_u32 + (kt0 + 3u) * 4u);
            acc += float(dot(half4(as_type<char4>(wv0.x)), half4(as_type<char4>(x0.x))));
            acc += float(dot(half4(as_type<char4>(wv1.x)), half4(as_type<char4>(x0.y))));
            acc += float(dot(half4(as_type<char4>(wv2.x)), half4(as_type<char4>(x0.z))));
            acc += float(dot(half4(as_type<char4>(wv3.x)), half4(as_type<char4>(x0.w))));
            acc += float(dot(half4(as_type<char4>(wv0.y)), half4(as_type<char4>(x1.x))));
            acc += float(dot(half4(as_type<char4>(wv1.y)), half4(as_type<char4>(x1.y))));
            acc += float(dot(half4(as_type<char4>(wv2.y)), half4(as_type<char4>(x1.z))));
            acc += float(dot(half4(as_type<char4>(wv3.y)), half4(as_type<char4>(x1.w))));
            acc += float(dot(half4(as_type<char4>(wv0.z)), half4(as_type<char4>(x2.x))));
            acc += float(dot(half4(as_type<char4>(wv1.z)), half4(as_type<char4>(x2.y))));
            acc += float(dot(half4(as_type<char4>(wv2.z)), half4(as_type<char4>(x2.z))));
            acc += float(dot(half4(as_type<char4>(wv3.z)), half4(as_type<char4>(x2.w))));
            acc += float(dot(half4(as_type<char4>(wv0.w)), half4(as_type<char4>(x3.x))));
            acc += float(dot(half4(as_type<char4>(wv1.w)), half4(as_type<char4>(x3.y))));
            acc += float(dot(half4(as_type<char4>(wv2.w)), half4(as_type<char4>(x3.z))));
            acc += float(dot(half4(as_type<char4>(wv3.w)), half4(as_type<char4>(x3.w))));
        }
    } else {
        for (uint32_t kt = lane; kt < n_kt; kt += 32u) {
            const uint4 xv = *reinterpret_cast<device const uint4*>(x_u32 + kt * 4u);
            acc += float(dot(half4(as_type<char4>(p0[kt])), half4(as_type<char4>(xv.x))));
            acc += float(dot(half4(as_type<char4>(p1[kt])), half4(as_type<char4>(xv.y))));
            acc += float(dot(half4(as_type<char4>(p2[kt])), half4(as_type<char4>(xv.z))));
            acc += float(dot(half4(as_type<char4>(p3[kt])), half4(as_type<char4>(xv.w))));
        }
    }
    const float sum = simd_sum(acc);
    if (lane == 0u) {
        const float rs = apply_rs ? rs_ptr[out_r] : 1.0f;
        const float y = sum * (x_sc * rs);
        const uint64_t out_idx = uint64_t(m_idx) * a.out_stride + out_r;
        if (a.out_f32 != 0u) reinterpret_cast<device float*>(a.out_va)[out_idx] = y;
        else reinterpret_cast<device uint16_t*>(a.out_va)[out_idx] = hix2_f2h_bits(y);
    }
}

// Helper: decode 1 SoA HI2 slot<8 tile word and accumulate FP16 dot against half4 x.
static inline float hix2_v6_soa_tile_dot_h4(
    uint32_t wt,
    uint32_t idx_a, uint32_t idx_b, uint32_t idx_f,
    uint32_t rsh0, uint32_t lsh0, bool ge32_0,
    uint32_t rsh1, uint32_t lsh1, bool ge32_1,
    uint32_t fsb, uint32_t k0, uint32_t k1, uint32_t dl,
    bool has_f, bool is_p3,
    half4 hx0, half4 hx1) {
    const uint32_t wa = simd_shuffle(wt, static_cast<ushort>(idx_a));
    const uint32_t wb = simd_shuffle(wt, static_cast<ushort>(idx_b));
    const uint32_t wf = has_f ? simd_shuffle(wt, static_cast<ushort>(idx_f)) : 0u;
    const uint32_t x0 = (ge32_0 ? (wa >> rsh0) : ((wa << lsh0) | (wb >> rsh0))) & 0xFFFFFFu;
    const uint32_t x1 = (ge32_1 ? (wa >> rsh1) : ((wa << lsh1) | (wb >> rsh1))) & 0xFFFFFFu;
    const uint32_t fw0 = has_f ? ((wf >> fsb) & 0x01010101u) : 0u;
    const uint32_t fw1 = has_f ? ((wf >> (fsb + 1u)) & 0x01010101u) : 0u;
    const uint32_t q0 = is_p3
        ? hix2_v6_decode_p3_f1_k(x0, fw0, k0, dl)
        : hix2_v6_decode_tri_f1_k(x0, fw0, k0, dl);
    const uint32_t q1 = is_p3
        ? hix2_v6_decode_p3_f1_k(x1, fw1, k1, dl)
        : hix2_v6_decode_tri_f1_k(x1, fw1, k1, dl);
    return dot(float4(as_type<char4>(q0)), float4(hx0)) +
           dot(float4(as_type<char4>(q1)), float4(hx1));
}

// Fused m=1 MoE w1 + w3 + clamped_swiglu (all routed experts SoA HI2 v6.2 slot < 8).
// Grid: (ceil(R/16), pairs, 1), Block: (256, 1, 1). Writes gate*up SwiGLU directly to out_va.
kernel void hix2_v6_moe_m1_w13_swiglu(
    constant Hix2V6MoeM1W13Args& a [[buffer(0)]],
    uint3 gid [[threadgroup_position_in_grid]],
    uint3 lid [[thread_position_in_threadgroup]]) {
    const uint32_t rt = gid.x;
    const uint32_t m_idx = gid.y;
    if (m_idx >= a.m_tokens) return;

    uint32_t eid = 0u;
    if (a.router_ids_va != 0ull) {
        const uint32_t raw_eid = reinterpret_cast<device const uint32_t*>(a.router_ids_va)[m_idx];
        if (raw_eid == HIX2_MOE_SKIP_EID) return;
        eid = raw_eid % a.expert_mod;
    } else if (a.expert_mod > 1u) {
        eid = m_idx % a.expert_mod;
    }

    device const Hix2Hi2V6Desc* d1 = &reinterpret_cast<device const Hix2Hi2V6Desc*>(a.w1_desc_va)[eid];
    device const Hix2Hi2V6Desc* d3 = &reinterpret_cast<device const Hix2Hi2V6Desc*>(a.w3_desc_va)[eid];
    const uint32_t R = d1->r_total;
    const uint32_t K = d1->k_cols;
    if (rt * 16u >= R) return;

    const uint32_t tid = lid.x;
    const uint32_t wave = tid >> 5;
    const uint32_t lane = tid & 31u;
    const uint32_t row_in_tile = lane >> 1;
    const uint32_t half_in_row = lane & 1u;

    const uint32_t xrow = (a.x_src_div > 1u) ? (m_idx / a.x_src_div) : m_idx;
    device const uint32_t* x_u32 = reinterpret_cast<device const uint32_t*>(
        reinterpret_cast<device const int8_t*>(a.x_i8_va) + uint64_t(xrow) * K);
    const float x_sc = reinterpret_cast<device const float*>(a.x_sc_va)[xrow];
    const uint32_t n_kt = K >> 4;

    const int ucid1 = d1->uniform_cid;
    const int ucid3 = d3->uniform_cid;
    const uint32_t slot1 = (ucid1 >= 0 && ucid1 < 39) ? static_cast<uint32_t>(kHix2V6Dsv41Slot[ucid1]) : 255u;
    const uint32_t slot3 = (ucid3 >= 0 && ucid3 < 39) ? static_cast<uint32_t>(kHix2V6Dsv41Slot[ucid3]) : 255u;

    const uint32_t nw1 = d1->n_words;
    const uint32_t nw3 = d3->n_words;
    device const uint32_t* c1 = reinterpret_cast<device const uint32_t*>(d1->codes_va);
    device const uint32_t* c3 = reinterpret_cast<device const uint32_t*>(d3->codes_va);
    const uint64_t base1 = (uint64_t(rt) * nw1 + lane) * n_kt;
    const uint64_t base3 = (uint64_t(rt) * nw3 + lane) * n_kt;

    const uint32_t pk1 = kHix2V6Dsv41LaneLut[slot1][lane];
    const uint32_t ia1 = pk1 & 0x1Fu, ib1 = (pk1 >> 5) & 0x1Fu;
    const uint32_t s10 = (pk1 >> 10) & 0x3Fu, s11 = (pk1 >> 16) & 0x3Fu;
    const uint32_t if1 = (pk1 >> 22) & 0x1Fu, fs1 = (pk1 >> 27) & 0x7u;
    const bool hf1 = (pk1 & (1u << 30)) != 0u, p3_1 = (pk1 & (1u << 31)) != 0u;
    const bool g10 = (s10 >= 32u), g11 = (s11 >= 32u);
    const uint32_t r10 = g10 ? (s10 - 32u) : s10, l10 = 32u - r10;
    const uint32_t r11 = g11 ? (s11 - 32u) : s11, l11 = 32u - r11;
    const uint32_t dl1 = static_cast<uint32_t>(kHix2V6Dsv41Delta[slot1]);

    const uint32_t pk3 = kHix2V6Dsv41LaneLut[slot3][lane];
    const uint32_t ia3 = pk3 & 0x1Fu, ib3 = (pk3 >> 5) & 0x1Fu;
    const uint32_t s30 = (pk3 >> 10) & 0x3Fu, s31 = (pk3 >> 16) & 0x3Fu;
    const uint32_t if3 = (pk3 >> 22) & 0x1Fu, fs3 = (pk3 >> 27) & 0x7u;
    const bool hf3 = (pk3 & (1u << 30)) != 0u, p3_3 = (pk3 & (1u << 31)) != 0u;
    const bool g30 = (s30 >= 32u), g31 = (s31 >= 32u);
    const uint32_t r30 = g30 ? (s30 - 32u) : s30, l30 = 32u - r30;
    const uint32_t r31 = g31 ? (s31 - 32u) : s31, l31 = 32u - r31;
    const uint32_t dl3 = static_cast<uint32_t>(kHix2V6Dsv41Delta[slot3]);

    const uint32_t h = lane & 1u;
    const uint32_t k0 = kHix2V6U24K0[h ? 2u : 0u];
    const uint32_t k1 = kHix2V6U24K0[h ? 3u : 1u];

    float acc1 = 0.0f;
    float acc3 = 0.0f;
    for (uint32_t kt0 = wave * 4u; kt0 < n_kt; kt0 += 32u) {
        const uint4 w4_1 = (lane < nw1) ? *reinterpret_cast<device const uint4*>(c1 + base1 + kt0) : uint4(0u);
        const uint4 w4_3 = (lane < nw3) ? *reinterpret_cast<device const uint4*>(c3 + base3 + kt0) : uint4(0u);
        const uint2 xv0 = *reinterpret_cast<device const uint2*>(x_u32 + (kt0 + 0u) * 4u + half_in_row * 2u);
        const uint2 xv1 = *reinterpret_cast<device const uint2*>(x_u32 + (kt0 + 1u) * 4u + half_in_row * 2u);
        const uint2 xv2 = *reinterpret_cast<device const uint2*>(x_u32 + (kt0 + 2u) * 4u + half_in_row * 2u);
        const uint2 xv3 = *reinterpret_cast<device const uint2*>(x_u32 + (kt0 + 3u) * 4u + half_in_row * 2u);
        #pragma unroll
        for (uint32_t t = 0u; t < 4u; ++t) {
            const uint2 xv = (t == 0u) ? xv0 : (t == 1u) ? xv1 : (t == 2u) ? xv2 : xv3;
            const half4 hx0 = half4(as_type<char4>(xv.x));
            const half4 hx1 = half4(as_type<char4>(xv.y));
            const uint32_t wt1 = (t == 0u) ? w4_1.x : (t == 1u) ? w4_1.y : (t == 2u) ? w4_1.z : w4_1.w;
            const uint32_t wt3 = (t == 0u) ? w4_3.x : (t == 1u) ? w4_3.y : (t == 2u) ? w4_3.z : w4_3.w;
            acc1 += hix2_v6_soa_tile_dot_h4(wt1, ia1, ib1, if1, r10, l10, g10, r11, l11, g11, fs1, k0, k1, dl1, hf1, p3_1, hx0, hx1);
            acc3 += hix2_v6_soa_tile_dot_h4(wt3, ia3, ib3, if3, r30, l30, g30, r31, l31, g31, fs3, k0, k1, dl3, hf3, p3_3, hx0, hx1);
        }
    }

    threadgroup float s_acc1[8][16];
    threadgroup float s_acc3[8][16];
    const float ps1 = acc1 + simd_shuffle_xor(acc1, 1u);
    const float ps3 = acc3 + simd_shuffle_xor(acc3, 1u);
    if (half_in_row == 0u) {
        s_acc1[wave][row_in_tile] = ps1;
        s_acc3[wave][row_in_tile] = ps3;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid < 16u) {
        const uint32_t out_r = rt * 16u + tid;
        if (out_r < R) {
            const float rs1 = ((d1->flags & HIX2_HI2V6_FLAG_APPLY_RS) != 0u)
                ? reinterpret_cast<device const float*>(d1->row_scale_va)[out_r] : 1.0f;
            const float rs3 = ((d3->flags & HIX2_HI2V6_FLAG_APPLY_RS) != 0u)
                ? reinterpret_cast<device const float*>(d3->row_scale_va)[out_r] : 1.0f;
            float sum1 = 0.0f, sum3 = 0.0f;
            #pragma unroll
            for (uint32_t w = 0u; w < 8u; ++w) {
                sum1 += s_acc1[w][tid];
                sum3 += s_acc3[w][tid];
            }
            float g = sum1 * (x_sc * rs1);
            float u = sum3 * (x_sc * rs3);
            if (a.limit > 0.0f) {
                g = min(g, a.limit);
                u = clamp(u, -a.limit, a.limit);
            }
            const float y = hix2_silu_f32(g) * u;
            const uint64_t out_idx = uint64_t(m_idx) * a.out_stride + out_r;
            if (a.out_f32 != 0u) reinterpret_cast<device float*>(a.out_va)[out_idx] = y;
            else reinterpret_cast<device uint16_t*>(a.out_va)[out_idx] = hix2_f2h_bits(y);
        }
    }
}

// Fused m=1 QKV+idx_w plain8 GEMV: grid=(ceil((r_q+r_kv+r_idx)/4), 1, 1), block=(128, 1, 1).
kernel void hix2_v6_gemv_qkv_p8_r4(
    constant Hix2V6QkvP8Args& a [[buffer(0)]],
    uint3 gid [[threadgroup_position_in_grid]],
    uint3 lid [[thread_position_in_threadgroup]]) {
    const uint32_t tid = lid.x;
    const uint32_t wave = tid >> 5;
    const uint32_t lane = tid & 31u;
    const uint32_t g_row = gid.x * 4u + wave;

    uint64_t desc_va = 0ull;
    uint64_t out_va = 0ull;
    uint32_t out_r = 0u;
    if (g_row < a.r_q) {
        desc_va = a.wq_desc_va;
        out_va = a.out_q_va;
        out_r = g_row;
    } else if (g_row < a.r_q + a.r_kv) {
        desc_va = a.wkv_desc_va;
        out_va = a.out_kv_va;
        out_r = g_row - a.r_q;
    } else if (g_row < a.r_q + a.r_kv + a.r_idx) {
        desc_va = a.widx_desc_va;
        out_va = a.out_idx_va;
        out_r = g_row - a.r_q - a.r_kv;
    } else {
        return;
    }

    device const Hix2Hi2V6Desc* desc = reinterpret_cast<device const Hix2Hi2V6Desc*>(desc_va);
    const uint32_t K = desc->k_cols;
    const uint32_t rt = out_r >> 4;
    const uint32_t r_loc = out_r & 15u;
    const uint32_t n_kt = K >> 4;
    device const uint32_t* x_u32 = reinterpret_cast<device const uint32_t*>(a.x_i8_va);
    const float x_sc = reinterpret_cast<device const float*>(a.x_sc_va)[0];
    const bool apply_rs = (desc->flags & HIX2_HI2V6_FLAG_APPLY_RS) != 0u;
    device const uint32_t* codes = reinterpret_cast<device const uint32_t*>(desc->codes_va);
    device const float* rs_ptr = apply_rs ? reinterpret_cast<device const float*>(desc->row_scale_va) : nullptr;

    const uint64_t row_base = uint64_t(rt) * 64ull * n_kt + uint64_t(4u * r_loc) * n_kt;
    device const uint32_t* p0 = codes + row_base + uint64_t(0u) * n_kt;
    device const uint32_t* p1 = codes + row_base + uint64_t(1u) * n_kt;
    device const uint32_t* p2 = codes + row_base + uint64_t(2u) * n_kt;
    device const uint32_t* p3 = codes + row_base + uint64_t(3u) * n_kt;

    float acc = 0.0f;
    if (((n_kt & 3u) == 0u) && ((reinterpret_cast<uint64_t>(codes) & 15ull) == 0ull)) {
        const uint32_t n_kt4 = n_kt >> 2;
        device const uint4* q0_4 = reinterpret_cast<device const uint4*>(p0);
        device const uint4* q1_4 = reinterpret_cast<device const uint4*>(p1);
        device const uint4* q2_4 = reinterpret_cast<device const uint4*>(p2);
        device const uint4* q3_4 = reinterpret_cast<device const uint4*>(p3);
        for (uint32_t k4 = lane; k4 < n_kt4; k4 += 32u) {
            const uint4 wv0 = q0_4[k4]; const uint4 wv1 = q1_4[k4];
            const uint4 wv2 = q2_4[k4]; const uint4 wv3 = q3_4[k4];
            const uint32_t kt0 = k4 * 4u;
            const uint4 x0 = *reinterpret_cast<device const uint4*>(x_u32 + (kt0 + 0u) * 4u);
            const uint4 x1 = *reinterpret_cast<device const uint4*>(x_u32 + (kt0 + 1u) * 4u);
            const uint4 x2 = *reinterpret_cast<device const uint4*>(x_u32 + (kt0 + 2u) * 4u);
            const uint4 x3 = *reinterpret_cast<device const uint4*>(x_u32 + (kt0 + 3u) * 4u);
            acc += float(dot(half4(as_type<char4>(wv0.x)), half4(as_type<char4>(x0.x))));
            acc += float(dot(half4(as_type<char4>(wv1.x)), half4(as_type<char4>(x0.y))));
            acc += float(dot(half4(as_type<char4>(wv2.x)), half4(as_type<char4>(x0.z))));
            acc += float(dot(half4(as_type<char4>(wv3.x)), half4(as_type<char4>(x0.w))));
            acc += float(dot(half4(as_type<char4>(wv0.y)), half4(as_type<char4>(x1.x))));
            acc += float(dot(half4(as_type<char4>(wv1.y)), half4(as_type<char4>(x1.y))));
            acc += float(dot(half4(as_type<char4>(wv2.y)), half4(as_type<char4>(x1.z))));
            acc += float(dot(half4(as_type<char4>(wv3.y)), half4(as_type<char4>(x1.w))));
            acc += float(dot(half4(as_type<char4>(wv0.z)), half4(as_type<char4>(x2.x))));
            acc += float(dot(half4(as_type<char4>(wv1.z)), half4(as_type<char4>(x2.y))));
            acc += float(dot(half4(as_type<char4>(wv2.z)), half4(as_type<char4>(x2.z))));
            acc += float(dot(half4(as_type<char4>(wv3.z)), half4(as_type<char4>(x2.w))));
            acc += float(dot(half4(as_type<char4>(wv0.w)), half4(as_type<char4>(x3.x))));
            acc += float(dot(half4(as_type<char4>(wv1.w)), half4(as_type<char4>(x3.y))));
            acc += float(dot(half4(as_type<char4>(wv2.w)), half4(as_type<char4>(x3.z))));
            acc += float(dot(half4(as_type<char4>(wv3.w)), half4(as_type<char4>(x3.w))));
        }
    } else {
        for (uint32_t kt = lane; kt < n_kt; kt += 32u) {
            const uint4 xv = *reinterpret_cast<device const uint4*>(x_u32 + kt * 4u);
            acc += float(dot(half4(as_type<char4>(p0[kt])), half4(as_type<char4>(xv.x))));
            acc += float(dot(half4(as_type<char4>(p1[kt])), half4(as_type<char4>(xv.y))));
            acc += float(dot(half4(as_type<char4>(p2[kt])), half4(as_type<char4>(xv.z))));
            acc += float(dot(half4(as_type<char4>(p3[kt])), half4(as_type<char4>(xv.w))));
        }
    }
    const float sum = simd_sum(acc);
    if (lane == 0u) {
        const float rs = apply_rs ? rs_ptr[out_r] : 1.0f;
        const float y = sum * (x_sc * rs);
        reinterpret_cast<device uint16_t*>(out_va)[out_r] = hix2_f2h_bits(y);
    }
}

// Fused m=1 QKV+idx_w SoA GEMV for slot<8 (incl. cid=6) and cid=23:
// grid=(ceil(r_q/16)+ceil(r_kv/16)+ceil(r_idx/16), 1, 1), block=(256, 1, 1).
kernel void hix2_v6_gemv_qkv_soa_h4(
    constant Hix2V6QkvP8Args& a [[buffer(0)]],
    uint3 gid [[threadgroup_position_in_grid]],
    uint3 lid [[thread_position_in_threadgroup]]) {
    const uint32_t rt_q = (a.r_q + 15u) >> 4;
    const uint32_t rt_kv = (a.r_kv + 15u) >> 4;
    const uint32_t rt_idx = (a.r_idx + 15u) >> 4;
    const uint32_t g_rt = gid.x;

    uint64_t desc_va = 0ull;
    uint64_t out_va = 0ull;
    uint32_t rt = 0u;
    if (g_rt < rt_q) {
        desc_va = a.wq_desc_va;
        out_va = a.out_q_va;
        rt = g_rt;
    } else if (g_rt < rt_q + rt_kv) {
        desc_va = a.wkv_desc_va;
        out_va = a.out_kv_va;
        rt = g_rt - rt_q;
    } else if (g_rt < rt_q + rt_kv + rt_idx) {
        desc_va = a.widx_desc_va;
        out_va = a.out_idx_va;
        rt = g_rt - rt_q - rt_kv;
    } else {
        return;
    }
    if (desc_va == 0ull || out_va == 0ull) return;

    device const Hix2Hi2V6Desc* desc = reinterpret_cast<device const Hix2Hi2V6Desc*>(desc_va);
    const uint32_t R = desc->r_total;
    const uint32_t K = desc->k_cols;
    if (rt * 16u >= R) return;

    const uint32_t tid = lid.x;
    const uint32_t wave = tid >> 5;
    const uint32_t lane = tid & 31u;
    const uint32_t row_in_tile = lane >> 1;
    const uint32_t half_in_row = lane & 1u;
    const uint32_t n_kt = K >> 4;

    device const uint32_t* x_u32 = reinterpret_cast<device const uint32_t*>(a.x_i8_va);
    const float x_sc = reinterpret_cast<device const float*>(a.x_sc_va)[0];
    const bool apply_rs = (desc->flags & HIX2_HI2V6_FLAG_APPLY_RS) != 0u;
    device const uint32_t* codes = reinterpret_cast<device const uint32_t*>(desc->codes_va);
    device const float* rs_ptr = apply_rs ? reinterpret_cast<device const float*>(desc->row_scale_va) : nullptr;
    const bool base_aligned = ((n_kt & 3u) == 0u) && ((reinterpret_cast<uint64_t>(codes) & 15ull) == 0ull);

    if (desc->uniform_cid == 23) {
        const uint64_t rt_base = uint64_t(rt) * 64ull * n_kt;
        #pragma unroll
        for (uint32_t pass = 0u; pass < 2u; ++pass) {
            const uint32_t r_loc = pass * 8u + wave;
            const uint32_t out_r = rt * 16u + r_loc;
            if (out_r < R) {
                device const uint32_t* p0 = codes + rt_base + uint64_t(4u * r_loc + 0u) * n_kt;
                device const uint32_t* p1 = codes + rt_base + uint64_t(4u * r_loc + 1u) * n_kt;
                device const uint32_t* p2 = codes + rt_base + uint64_t(4u * r_loc + 2u) * n_kt;
                device const uint32_t* p3 = codes + rt_base + uint64_t(4u * r_loc + 3u) * n_kt;
                float acc = 0.0f;
                if (base_aligned) {
                    const uint32_t n_kt4 = n_kt >> 2;
                    device const uint4* q0_4 = reinterpret_cast<device const uint4*>(p0);
                    device const uint4* q1_4 = reinterpret_cast<device const uint4*>(p1);
                    device const uint4* q2_4 = reinterpret_cast<device const uint4*>(p2);
                    device const uint4* q3_4 = reinterpret_cast<device const uint4*>(p3);
                    for (uint32_t k4 = lane; k4 < n_kt4; k4 += 32u) {
                        const uint4 wv0 = q0_4[k4]; const uint4 wv1 = q1_4[k4];
                        const uint4 wv2 = q2_4[k4]; const uint4 wv3 = q3_4[k4];
                        const uint32_t kt0 = k4 * 4u;
                        const uint4 x0 = *reinterpret_cast<device const uint4*>(x_u32 + (kt0 + 0u) * 4u);
                        const uint4 x1 = *reinterpret_cast<device const uint4*>(x_u32 + (kt0 + 1u) * 4u);
                        const uint4 x2 = *reinterpret_cast<device const uint4*>(x_u32 + (kt0 + 2u) * 4u);
                        const uint4 x3 = *reinterpret_cast<device const uint4*>(x_u32 + (kt0 + 3u) * 4u);
                        acc += dot(float4(as_type<char4>(wv0.x)), float4(as_type<char4>(x0.x)))
                             + dot(float4(as_type<char4>(wv1.x)), float4(as_type<char4>(x0.y)))
                             + dot(float4(as_type<char4>(wv2.x)), float4(as_type<char4>(x0.z)))
                             + dot(float4(as_type<char4>(wv3.x)), float4(as_type<char4>(x0.w)))
                             + dot(float4(as_type<char4>(wv0.y)), float4(as_type<char4>(x1.x)))
                             + dot(float4(as_type<char4>(wv1.y)), float4(as_type<char4>(x1.y)))
                             + dot(float4(as_type<char4>(wv2.y)), float4(as_type<char4>(x1.z)))
                             + dot(float4(as_type<char4>(wv3.y)), float4(as_type<char4>(x1.w)))
                             + dot(float4(as_type<char4>(wv0.z)), float4(as_type<char4>(x2.x)))
                             + dot(float4(as_type<char4>(wv1.z)), float4(as_type<char4>(x2.y)))
                             + dot(float4(as_type<char4>(wv2.z)), float4(as_type<char4>(x2.z)))
                             + dot(float4(as_type<char4>(wv3.z)), float4(as_type<char4>(x2.w)))
                             + dot(float4(as_type<char4>(wv0.w)), float4(as_type<char4>(x3.x)))
                             + dot(float4(as_type<char4>(wv1.w)), float4(as_type<char4>(x3.y)))
                             + dot(float4(as_type<char4>(wv2.w)), float4(as_type<char4>(x3.z)))
                             + dot(float4(as_type<char4>(wv3.w)), float4(as_type<char4>(x3.w)));
                    }
                } else {
                    for (uint32_t kt = lane; kt < n_kt; kt += 32u) {
                        const uint4 xv = *reinterpret_cast<device const uint4*>(x_u32 + kt * 4u);
                        acc += dot(float4(as_type<char4>(p0[kt])), float4(as_type<char4>(xv.x)))
                             + dot(float4(as_type<char4>(p1[kt])), float4(as_type<char4>(xv.y)))
                             + dot(float4(as_type<char4>(p2[kt])), float4(as_type<char4>(xv.z)))
                             + dot(float4(as_type<char4>(p3[kt])), float4(as_type<char4>(xv.w)));
                    }
                }
                const float sum = simd_sum(acc);
                if (lane == 0u) {
                    const float rs = apply_rs ? rs_ptr[out_r] : 1.0f;
                    reinterpret_cast<device uint16_t*>(out_va)[out_r] = hix2_f2h_bits(sum * (x_sc * rs));
                }
            }
        }
        return;
    }

    const int ucid = desc->uniform_cid;
    const uint32_t slot = (ucid >= 0 && ucid < 39) ? static_cast<uint32_t>(kHix2V6Dsv41Slot[ucid]) : 255u;
    const uint32_t nw = desc->n_words;
    const uint64_t w_lane_base = (uint64_t(rt) * nw + lane) * n_kt;
    const uint32_t pk = kHix2V6Dsv41LaneLut[slot][lane];
    const uint32_t idx_a = pk & 0x1Fu, idx_b = (pk >> 5) & 0x1Fu;
    const uint32_t sh0 = (pk >> 10) & 0x3Fu, sh1 = (pk >> 16) & 0x3Fu;
    const uint32_t idx_f = (pk >> 22) & 0x1Fu, fsb = (pk >> 27) & 0x7u;
    const bool has_f = (pk & (1u << 30)) != 0u, is_p3 = (pk & (1u << 31)) != 0u;
    const bool ge32_0 = (sh0 >= 32u), ge32_1 = (sh1 >= 32u);
    const uint32_t rsh0 = ge32_0 ? (sh0 - 32u) : sh0, lsh0 = 32u - rsh0;
    const uint32_t rsh1 = ge32_1 ? (sh1 - 32u) : sh1, lsh1 = 32u - rsh1;
    const uint32_t h = lane & 1u;
    const uint32_t k0 = kHix2V6U24K0[h ? 2u : 0u], k1 = kHix2V6U24K0[h ? 3u : 1u];
    const uint32_t dl = static_cast<uint32_t>(kHix2V6Dsv41Delta[slot]);

    float f_acc = 0.0f;
    for (uint32_t kt0 = wave * 4u; kt0 < n_kt; kt0 += 32u) {
        if (base_aligned && (kt0 + 4u <= n_kt)) {
            const uint4 w4 = (lane < nw) ? *reinterpret_cast<device const uint4*>(codes + w_lane_base + kt0) : uint4(0u);
            const uint2 xv0 = *reinterpret_cast<device const uint2*>(x_u32 + (kt0 + 0u) * 4u + half_in_row * 2u);
            const uint2 xv1 = *reinterpret_cast<device const uint2*>(x_u32 + (kt0 + 1u) * 4u + half_in_row * 2u);
            const uint2 xv2 = *reinterpret_cast<device const uint2*>(x_u32 + (kt0 + 2u) * 4u + half_in_row * 2u);
            const uint2 xv3 = *reinterpret_cast<device const uint2*>(x_u32 + (kt0 + 3u) * 4u + half_in_row * 2u);
            #pragma unroll
            for (uint32_t t = 0u; t < 4u; ++t) {
                const uint32_t wt = (t == 0u) ? w4.x : (t == 1u) ? w4.y : (t == 2u) ? w4.z : w4.w;
                const uint2 xv = (t == 0u) ? xv0 : (t == 1u) ? xv1 : (t == 2u) ? xv2 : xv3;
                f_acc += hix2_v6_soa_tile_dot_h4(
                    wt, idx_a, idx_b, idx_f, rsh0, lsh0, ge32_0, rsh1, lsh1, ge32_1, fsb, k0, k1, dl, has_f, is_p3,
                    half4(as_type<char4>(xv.x)), half4(as_type<char4>(xv.y)));
            }
        } else {
            const uint32_t rem = min(4u, n_kt - kt0);
            for (uint32_t t = 0u; t < rem; ++t) {
                const uint32_t kt = kt0 + t;
                const uint32_t wt = (lane < nw) ? codes[w_lane_base + kt] : 0u;
                const uint2 xv = *reinterpret_cast<device const uint2*>(x_u32 + kt * 4u + half_in_row * 2u);
                f_acc += hix2_v6_soa_tile_dot_h4(
                    wt, idx_a, idx_b, idx_f, rsh0, lsh0, ge32_0, rsh1, lsh1, ge32_1, fsb, k0, k1, dl, has_f, is_p3,
                    half4(as_type<char4>(xv.x)), half4(as_type<char4>(xv.y)));
            }
        }
    }

    threadgroup float s_acc[8][16];
    const float pair_sum = f_acc + simd_shuffle_xor(f_acc, 1u);
    if (half_in_row == 0u) s_acc[wave][row_in_tile] = pair_sum;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid < 16u) {
        const uint32_t out_r = rt * 16u + tid;
        if (out_r < R) {
            const float rs = apply_rs ? rs_ptr[out_r] : 1.0f;
            float sum = 0.0f;
            #pragma unroll
            for (uint32_t w = 0u; w < 8u; ++w) sum += s_acc[w][tid];
            reinterpret_cast<device uint16_t*>(out_va)[out_r] = hix2_f2h_bits(sum * (x_sc * rs));
        }
    }
}

#if HIX2_HAS_NAX_TENSOR_OPS
// Fused bucketed MoE W1 (gate) + W3 (up) + clamped SwiGLU at BK=128 (NAX 64x64).
// Reads X[64][128] once per kt0 step, pipelines W3 load during op1.run(), eliminates up_buf & swiglu launch.
// Grid: (ceil(inter/64), max_active_u, grid_z), Block: (256, 1, 1)
kernel void hix2_v6_moe_w13_swiglu_bm64_bk128(
    constant Hix2V6MoeW13Args& a [[buffer(0)]],
    uint3 gid [[threadgroup_position_in_grid]],
    uint3 lid [[thread_position_in_threadgroup]]) {
    const uint32_t n0 = gid.x * 64u;
    const uint32_t u = gid.y;
    const uint32_t grid_z = max(a.grid_z, 1u);
    if (u >= a.max_active_u || gid.z >= grid_z) return;

    device const uint32_t* act_offs = reinterpret_cast<device const uint32_t*>(a.active_offs_va);
    const uint32_t start = act_offs[u * 2u + 0u];
    const uint32_t cnt = act_offs[u * 2u + 1u];
    if (gid.z * 64u >= cnt) return;

    const uint32_t eid = reinterpret_cast<device const uint32_t*>(a.active_eids_va)[u] % a.expert_mod;
    device const Hix2Hi2V6Desc* d1 = &reinterpret_cast<device const Hix2Hi2V6Desc*>(a.w1_desc_va)[eid];
    device const Hix2Hi2V6Desc* d3 = &reinterpret_cast<device const Hix2Hi2V6Desc*>(a.w3_desc_va)[eid];
    const uint32_t R = d1->r_total;
    const uint32_t K = d1->k_cols;
    if (n0 >= R) return;

    const bool is_soa1 = (d1->flags & HIX2_HI2V6_FLAG_SOA) != 0u;
    const bool no_cb3_1 = (d1->flags & HIX2_HI2V6_FLAG_HAS_CB3) == 0u;
    const bool apply_rs1 = (d1->flags & HIX2_HI2V6_FLAG_APPLY_RS) != 0u;
    const bool is_soa3 = (d3->flags & HIX2_HI2V6_FLAG_SOA) != 0u;
    const bool no_cb3_3 = (d3->flags & HIX2_HI2V6_FLAG_HAS_CB3) == 0u;
    const bool apply_rs3 = (d3->flags & HIX2_HI2V6_FLAG_APPLY_RS) != 0u;
    const uint32_t n_kt = K >> 4;
    const uint32_t n_rt = R >> 4;
    const uint32_t tid = lid.x;
    const uint32_t wave = tid >> 5;
    const uint32_t lane = tid & 31u;

    device const uint32_t* c1 = reinterpret_cast<device const uint32_t*>(d1->codes_va);
    device const uint32_t* to1 = reinterpret_cast<device const uint32_t*>(d1->tile_off_va);
    device const uint8_t* tc1 = reinterpret_cast<device const uint8_t*>(d1->tile_cid_va);
    device const float* rs1 = reinterpret_cast<device const float*>(d1->row_scale_va);
    device const uint32_t* c3 = reinterpret_cast<device const uint32_t*>(d3->codes_va);
    device const uint32_t* to3 = reinterpret_cast<device const uint32_t*>(d3->tile_off_va);
    device const uint8_t* tc3 = reinterpret_cast<device const uint8_t*>(d3->tile_cid_va);
    device const float* rs3 = reinterpret_cast<device const float*>(d3->row_scale_va);
    device const uint32_t* sorted_pairs = reinterpret_cast<device const uint32_t*>(a.sorted_pairs_va);
    device const int8_t* x_base = reinterpret_cast<device const int8_t*>(a.x_i8_va);
    device const float* x_scs = reinterpret_cast<device const float*>(a.x_sc_va);

    threadgroup uint8_t s_p3[128];
    threadgroup uint32_t s_pair[64];
    threadgroup uint64_t s_xrow[64];
    threadgroup float s_xsc[64];
    threadgroup uint32_t s_w[4][8][32];
    hix2_v6_init_p3_lds(tid, s_p3);
    threadgroup union {
        struct {
            int8_t X[64][128];
            int8_t W[64][128];
        } ab;
        int32_t C[64][64];
    } s_mem;

    constexpr auto mm_desc = matmul2d_descriptor(
        64, 64, 128, false, true, false,
        matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<mm_desc, execution_simdgroups<8>> op;
    tensor<threadgroup int8_t, dextents<int32_t, 2>, tensor_inline> tA(&s_mem.ab.X[0][0], dextents<int32_t, 2>(128, 64));
    tensor<threadgroup int8_t, dextents<int32_t, 2>, tensor_inline> tB(&s_mem.ab.W[0][0], dextents<int32_t, 2>(128, 64));
    tensor<threadgroup int32_t, dextents<int32_t, 2>, tensor_inline> tC(&s_mem.C[0][0], dextents<int32_t, 2>(64, 64));

    const uint32_t xr = tid >> 3;
    const uint32_t xc = (tid & 7u) * 16u;
    const bool use_u4_1 = is_soa1 && no_cb3_1 && (d1->uniform_cid != 23) && (d1->n_words <= 32u) &&
        ((n_kt & 3u) == 0u) && ((reinterpret_cast<uint64_t>(c1) & 15ull) == 0ull);
    const bool use_u4_3 = is_soa3 && no_cb3_3 && (d3->uniform_cid != 23) && (d3->n_words <= 32u) &&
        ((n_kt & 3u) == 0u) && ((reinterpret_cast<uint64_t>(c3) & 15ull) == 0ull);
    const uint32_t nw1 = d1->n_words;
    const uint32_t nw3 = d3->n_words;
    const int ucid1 = d1->uniform_cid;
    const int ucid3 = d3->uniform_cid;
    const uint32_t ld_rt_l = tid >> 6;
    const uint32_t sub = tid & 63u;
    const uint32_t wi = sub >> 1;
    const uint32_t half_k = sub & 1u;
    const uint32_t ld_rt = (n0 >> 4) + ld_rt_l;

    for (uint32_t base_p = gid.z * 64u; base_p < cnt; base_p += grid_z * 64u) {
        const uint32_t c_n = min(64u, cnt - base_p);
        if (tid < c_n) {
            const uint32_t p = sorted_pairs[start + base_p + tid];
            const uint32_t xrow = (a.x_src_div > 1u) ? (p / a.x_src_div) : p;
            s_pair[tid] = p;
            s_xrow[tid] = uint64_t(xrow) * K;
            s_xsc[tid] = x_scs[xrow];
        }
        auto cT_g = op.get_destination_cooperative_tensor<decltype(tA), decltype(tB), int32_t>();
        auto cT_u = op.get_destination_cooperative_tensor<decltype(tA), decltype(tB), int32_t>();
        #pragma unroll
        for (uint16_t i = 0u; i < cT_g.get_capacity(); ++i) {
            if (cT_g.is_valid_element(i)) { cT_g[i] = 0; cT_u[i] = 0; }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        for (uint32_t kt0 = 0u; kt0 < n_kt; kt0 += 8u) {
            const uint32_t k_abs = kt0 * 16u + xc;
            #pragma unroll
            for (uint32_t xp = 0u; xp < 2u; ++xp) {
                const uint32_t mr = xp * 32u + xr;
                uint4 xv = uint4(0u);
                if (mr < c_n && k_abs < K) {
                    xv = *reinterpret_cast<device const uint4*>(x_base + s_xrow[mr] + k_abs);
                }
                *reinterpret_cast<threadgroup uint4*>(&s_mem.ab.X[mr][xc]) = xv;
            }

            // Step 1: Load W1 slab (if u4_soa)
            if (use_u4_1 && kt0 + 8u <= n_kt && ld_rt < n_rt && wi < nw1) {
                const uint64_t roff = (uint64_t(ld_rt) * nw1 + wi) * n_kt + kt0 + half_k * 4u;
                const uint4 v = *reinterpret_cast<device const uint4*>(c1 + roff);
                s_w[ld_rt_l][half_k * 4u + 0u][wi] = v.x;
                s_w[ld_rt_l][half_k * 4u + 1u][wi] = v.y;
                s_w[ld_rt_l][half_k * 4u + 2u][wi] = v.z;
                s_w[ld_rt_l][half_k * 4u + 3u][wi] = v.w;
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);

            // Step 2: Decode W1 into s_mem.ab.W
            #pragma unroll
            for (uint32_t pass = 0u; pass < 4u; ++pass) {
                const uint32_t ti = pass * 8u + wave;
                const uint32_t rt_l = ti >> 3;
                const uint32_t kt_l = ti & 7u;
                const uint32_t rt = (n0 >> 4) + rt_l;
                const uint32_t kt = kt0 + kt_l;
                uint32_t q0 = 0u, q1 = 0u;
                if (rt < n_rt && kt < n_kt) {
                    if (use_u4_1 && kt0 + 8u <= n_kt) {
                        hix2_v6_decode_tile_dsv41_lds_reg(s_w[rt_l][kt_l], ucid1, lane, q0, q1);
                    } else {
                        const uint32_t tile_idx = rt * n_kt + kt;
                        const int cid = is_soa1 ? ucid1 : static_cast<int>(tc1[tile_idx]);
                        device const uint32_t* tp = is_soa1 ? (c1 + (uint64_t(rt) * nw1) * n_kt + kt) : (c1 + to1[tile_idx]);
                        hix2_v6_decode_tile_dsv41_w32_lds(tp, is_soa1 ? uint64_t(n_kt) : 1ull, cid, lane, s_p3, q0, q1);
                    }
                }
                *reinterpret_cast<threadgroup uint2*>(&s_mem.ab.W[rt_l * 16u + (lane >> 1)][kt_l * 16u + (lane & 1u) * 8u]) = uint2(q0, q1);
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);

            // Step 3: Prefetch W3 slab while op1 runs (s_w is disjoint from s_mem.ab!)
            if (use_u4_3 && kt0 + 8u <= n_kt && ld_rt < n_rt && wi < nw3) {
                const uint64_t roff = (uint64_t(ld_rt) * nw3 + wi) * n_kt + kt0 + half_k * 4u;
                const uint4 v = *reinterpret_cast<device const uint4*>(c3 + roff);
                s_w[ld_rt_l][half_k * 4u + 0u][wi] = v.x;
                s_w[ld_rt_l][half_k * 4u + 1u][wi] = v.y;
                s_w[ld_rt_l][half_k * 4u + 2u][wi] = v.z;
                s_w[ld_rt_l][half_k * 4u + 3u][wi] = v.w;
            }
            op.run(tA, tB, cT_g);
            threadgroup_barrier(mem_flags::mem_threadgroup);

            // Step 4: Decode W3 into s_mem.ab.W (reusing X already in s_mem.ab.X!)
            #pragma unroll
            for (uint32_t pass = 0u; pass < 4u; ++pass) {
                const uint32_t ti = pass * 8u + wave;
                const uint32_t rt_l = ti >> 3;
                const uint32_t kt_l = ti & 7u;
                const uint32_t rt = (n0 >> 4) + rt_l;
                const uint32_t kt = kt0 + kt_l;
                uint32_t q0 = 0u, q1 = 0u;
                if (rt < n_rt && kt < n_kt) {
                    if (use_u4_3 && kt0 + 8u <= n_kt) {
                        hix2_v6_decode_tile_dsv41_lds_reg(s_w[rt_l][kt_l], ucid3, lane, q0, q1);
                    } else {
                        const uint32_t tile_idx = rt * n_kt + kt;
                        const int cid = is_soa3 ? ucid3 : static_cast<int>(tc3[tile_idx]);
                        device const uint32_t* tp = is_soa3 ? (c3 + (uint64_t(rt) * nw3) * n_kt + kt) : (c3 + to3[tile_idx]);
                        hix2_v6_decode_tile_dsv41_w32_lds(tp, is_soa3 ? uint64_t(n_kt) : 1ull, cid, lane, s_p3, q0, q1);
                    }
                }
                *reinterpret_cast<threadgroup uint2*>(&s_mem.ab.W[rt_l * 16u + (lane >> 1)][kt_l * 16u + (lane & 1u) * 8u]) = uint2(q0, q1);
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);

            // Step 5: op3 runs
            op.run(tA, tB, cT_u);
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }

        // Epilogue: fused gate + up + clamped_swiglu
        float g_reg[16];
        cT_g.store(tC);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        #pragma unroll
        for (uint32_t k = 0u; k < 16u; ++k) {
            const uint32_t idx = k * 256u + tid;
            const uint32_t mr = idx >> 6;
            const uint32_t nc = idx & 63u;
            const uint32_t out_r = n0 + nc;
            float g = 0.0f;
            if (mr < c_n && out_r < R) {
                g = float(s_mem.C[mr][nc]) * s_xsc[mr];
                if (apply_rs1) g *= rs1[out_r];
                if (a.swiglu_limit > 0.0f) g = min(g, a.swiglu_limit);
            }
            g_reg[k] = g;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        cT_u.store(tC);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        #pragma unroll
        for (uint32_t k = 0u; k < 16u; ++k) {
            const uint32_t idx = k * 256u + tid;
            const uint32_t mr = idx >> 6;
            const uint32_t nc = idx & 63u;
            const uint32_t out_r = n0 + nc;
            if (mr < c_n && out_r < R) {
                float u_val = float(s_mem.C[mr][nc]) * s_xsc[mr];
                if (apply_rs3) u_val *= rs3[out_r];
                if (a.swiglu_limit > 0.0f) u_val = clamp(u_val, -a.swiglu_limit, a.swiglu_limit);
                const float y = hix2_silu_f32(g_reg[k]) * u_val;
                const uint64_t out_idx = uint64_t(s_pair[mr]) * a.out_stride + out_r;
                if (a.out_f32 != 0u) reinterpret_cast<device float*>(a.out_va)[out_idx] = y;
                else reinterpret_cast<device uint16_t*>(a.out_va)[out_idx] = hix2_f2h_bits(y);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
}
#endif

static inline uint32_t hix2_v6_decode_tri_f1_fast(uint32_t x_win, uint32_t fw1, uint32_t k, uint32_t dl2, uint32_t bias_c) {
    const uint32_t a = x_win * k;
    const uint32_t hi = (a >> 4) & 0x0F0F0F0Fu;
    const uint32_t lo = a & 0x0F0F0F0Fu;
    return (((hi + fw1 * dl2) + bias_c) - lo) ^ 0x80808080u;
}

static inline uint32_t hix2_v6_decode_p3_f1_fast(uint32_t x_win, uint32_t fw1, uint32_t k, uint32_t dl) {
    const uint32_t a = x_win * k;
    const uint32_t ia = (a >> 5) & 0x07070707u;
    const uint32_t ib = (a >> 1) & 0x07070707u;
    const uint32_t va = hix2_metal_v_perm_lut(0x66544A43u, 0x3D362C1Au, ia);
    const uint32_t vb = hix2_metal_v_perm_lut(0x554B4541u, 0x3F3B352Bu, ib);
    const uint32_t sub_tot = (128u + dl) * 0x01010101u;
    const uint32_t hi_t = va + vb + fw1 * (2u * dl);
    return ((hi_t + 0x80808080u) - sub_tot) ^ 0x80808080u;
}

static inline uint2 hix2_v6_soa_decode_q01(
    uint32_t wt,
    uint32_t idx_a, uint32_t idx_b, uint32_t idx_f,
    bool ge32_0, uint32_t rsh0, uint32_t lsh0,
    bool ge32_1, uint32_t rsh1, uint32_t lsh1,
    uint32_t fsb, uint32_t k0, uint32_t k1, uint32_t dl,
    bool has_f, bool is_p3) {
    const uint32_t wa = simd_shuffle(wt, static_cast<ushort>(idx_a));
    const uint32_t wb = simd_shuffle(wt, static_cast<ushort>(idx_b));
    const uint32_t x0 = (ge32_0 ? (wa >> rsh0) : ((wa << lsh0) | (wb >> rsh0))) & 0xFFFFFFu;
    const uint32_t x1 = (ge32_1 ? (wa >> rsh1) : ((wa << lsh1) | (wb >> rsh1))) & 0xFFFFFFu;
    if (is_p3) {
        const uint32_t wf = simd_shuffle(wt, static_cast<ushort>(idx_f));
        const uint32_t fw0 = (wf >> fsb) & 0x01010101u;
        const uint32_t fw1 = (wf >> (fsb + 1u)) & 0x01010101u;
        return uint2(hix2_v6_decode_p3_f1_k(x0, fw0, k0, dl), hix2_v6_decode_p3_f1_k(x1, fw1, k1, dl));
    } else if (has_f) {
        const uint32_t wf = simd_shuffle(wt, static_cast<ushort>(idx_f));
        const uint32_t fw0 = (wf >> fsb) & 0x01010101u;
        const uint32_t fw1 = (wf >> (fsb + 1u)) & 0x01010101u;
        return uint2(hix2_v6_decode_tri_f1_k(x0, fw0, k0, dl), hix2_v6_decode_tri_f1_k(x1, fw1, k1, dl));
    }
    return uint2(hix2_v6_decode_tri_f1_k(x0, 0u, k0, 0u), hix2_v6_decode_tri_f1_k(x1, 0u, k1, 0u));
}

// Batched m=2..8 SoA Shuffle + FP16-dot GEMV reading weights ONCE across m_tokens <= 8.
// Grid: (ceil(R/16), 1, 1), Block: (256, 1, 1) -> 8 waves.
kernel void hix2_v6_gemv_a8_dsv41_soa_h4_m8(
    constant Hix2V5GemvA8Args& a [[buffer(0)]],
    uint3 gid [[threadgroup_position_in_grid]],
    uint3 lid [[thread_position_in_threadgroup]]) {
    const uint32_t rt = gid.x;
    const uint32_t m_cnt = min(a.m_tokens, 8u);
    if (m_cnt == 0u || a.router_ids_va != 0ull || a.expert_mod > 1u) return;

    device const Hix2Hi2V6Desc* desc = &reinterpret_cast<device const Hix2Hi2V6Desc*>(a.desc_va)[0];
    const uint32_t R = desc->r_total;
    const uint32_t K = desc->k_cols;
    if (rt * 16u >= R) return;

    const uint32_t tid = lid.x;
    const uint32_t wave = tid >> 5;
    const uint32_t lane = tid & 31u;
    const uint32_t row_in_tile = lane >> 1;
    const uint32_t half_in_row = lane & 1u;

    device const uint32_t* x_u32_base = reinterpret_cast<device const uint32_t*>(a.x_i8_va);
    device const float* x_scs = reinterpret_cast<device const float*>(a.x_sc_va);
    const uint32_t k_u32 = K >> 2;
    uint32_t x_k_offs[8];
    for (uint32_t m = 0u; m < m_cnt; ++m) {
        const uint32_t xr = (a.x_src_div > 1u) ? (m / a.x_src_div) : m;
        x_k_offs[m] = xr * k_u32;
    }

    const bool is_soa = (desc->flags & HIX2_HI2V6_FLAG_SOA) != 0u;
    const bool apply_rs = (desc->flags & HIX2_HI2V6_FLAG_APPLY_RS) != 0u;
    const bool has_blk = (desc->blk_scale_va != 0ull) && (desc->blk_k > 0u);
    const bool no_cb3 = (desc->flags & HIX2_HI2V6_FLAG_HAS_CB3) == 0u;
    const uint32_t n_kt = K >> 4;
    device const uint32_t* codes = reinterpret_cast<device const uint32_t*>(desc->codes_va);
    device const float* rs_ptr = apply_rs ? reinterpret_cast<device const float*>(desc->row_scale_va) : nullptr;

    if (is_soa && !has_blk && desc->uniform_cid == 23) {
        const bool u4_ok = ((n_kt & 3u) == 0u) && ((reinterpret_cast<uint64_t>(codes) & 15ull) == 0ull);
        const uint64_t rt_base = uint64_t(rt) * 64ull * n_kt;
        #pragma unroll
        for (uint32_t pass = 0u; pass < 2u; ++pass) {
            const uint32_t r_loc = pass * 8u + wave;
            const uint32_t out_r = rt * 16u + r_loc;
            if (out_r < R) {
                device const uint32_t* p0 = codes + rt_base + uint64_t(4u * r_loc + 0u) * n_kt;
                device const uint32_t* p1 = codes + rt_base + uint64_t(4u * r_loc + 1u) * n_kt;
                device const uint32_t* p2 = codes + rt_base + uint64_t(4u * r_loc + 2u) * n_kt;
                device const uint32_t* p3 = codes + rt_base + uint64_t(4u * r_loc + 3u) * n_kt;
                float acc[8] = { 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f };
                if (u4_ok) {
                    const uint32_t n_kt4 = n_kt >> 2;
                    device const uint4* q0_4 = reinterpret_cast<device const uint4*>(p0);
                    device const uint4* q1_4 = reinterpret_cast<device const uint4*>(p1);
                    device const uint4* q2_4 = reinterpret_cast<device const uint4*>(p2);
                    device const uint4* q3_4 = reinterpret_cast<device const uint4*>(p3);
                    for (uint32_t k4 = lane; k4 < n_kt4; k4 += 32u) {
                        const float4 w00 = float4(as_type<char4>(q0_4[k4].x));
                        const float4 w10 = float4(as_type<char4>(q1_4[k4].x));
                        const float4 w20 = float4(as_type<char4>(q2_4[k4].x));
                        const float4 w30 = float4(as_type<char4>(q3_4[k4].x));
                        const float4 w01 = float4(as_type<char4>(q0_4[k4].y));
                        const float4 w11 = float4(as_type<char4>(q1_4[k4].y));
                        const float4 w21 = float4(as_type<char4>(q2_4[k4].y));
                        const float4 w31 = float4(as_type<char4>(q3_4[k4].y));
                        const float4 w02 = float4(as_type<char4>(q0_4[k4].z));
                        const float4 w12 = float4(as_type<char4>(q1_4[k4].z));
                        const float4 w22 = float4(as_type<char4>(q2_4[k4].z));
                        const float4 w32 = float4(as_type<char4>(q3_4[k4].z));
                        const float4 w03 = float4(as_type<char4>(q0_4[k4].w));
                        const float4 w13 = float4(as_type<char4>(q1_4[k4].w));
                        const float4 w23 = float4(as_type<char4>(q2_4[k4].w));
                        const float4 w33 = float4(as_type<char4>(q3_4[k4].w));
                        const uint32_t kt0 = k4 * 4u;
                        for (uint32_t m = 0u; m < m_cnt; ++m) {
                            device const uint32_t* xu = x_u32_base + x_k_offs[m];
                            const uint4 x0 = *reinterpret_cast<device const uint4*>(xu + (kt0 + 0u) * 4u);
                            const uint4 x1 = *reinterpret_cast<device const uint4*>(xu + (kt0 + 1u) * 4u);
                            const uint4 x2 = *reinterpret_cast<device const uint4*>(xu + (kt0 + 2u) * 4u);
                            const uint4 x3 = *reinterpret_cast<device const uint4*>(xu + (kt0 + 3u) * 4u);
                            acc[m] += dot(w00, float4(as_type<char4>(x0.x)))
                                    + dot(w10, float4(as_type<char4>(x0.y)))
                                    + dot(w20, float4(as_type<char4>(x0.z)))
                                    + dot(w30, float4(as_type<char4>(x0.w)))
                                    + dot(w01, float4(as_type<char4>(x1.x)))
                                    + dot(w11, float4(as_type<char4>(x1.y)))
                                    + dot(w21, float4(as_type<char4>(x1.z)))
                                    + dot(w31, float4(as_type<char4>(x1.w)))
                                    + dot(w02, float4(as_type<char4>(x2.x)))
                                    + dot(w12, float4(as_type<char4>(x2.y)))
                                    + dot(w22, float4(as_type<char4>(x2.z)))
                                    + dot(w32, float4(as_type<char4>(x2.w)))
                                    + dot(w03, float4(as_type<char4>(x3.x)))
                                    + dot(w13, float4(as_type<char4>(x3.y)))
                                    + dot(w23, float4(as_type<char4>(x3.z)))
                                    + dot(w33, float4(as_type<char4>(x3.w)));
                        }
                    }
                } else {
                    for (uint32_t kt = lane; kt < n_kt; kt += 32u) {
                        const float4 w0 = float4(as_type<char4>(p0[kt]));
                        const float4 w1 = float4(as_type<char4>(p1[kt]));
                        const float4 w2 = float4(as_type<char4>(p2[kt]));
                        const float4 w3 = float4(as_type<char4>(p3[kt]));
                        for (uint32_t m = 0u; m < m_cnt; ++m) {
                            const uint4 xv = *reinterpret_cast<device const uint4*>(x_u32_base + x_k_offs[m] + kt * 4u);
                            acc[m] += dot(w0, float4(as_type<char4>(xv.x)))
                                    + dot(w1, float4(as_type<char4>(xv.y)))
                                    + dot(w2, float4(as_type<char4>(xv.z)))
                                    + dot(w3, float4(as_type<char4>(xv.w)));
                        }
                    }
                }
                const float rs = apply_rs ? rs_ptr[out_r] : 1.0f;
                for (uint32_t m = 0u; m < m_cnt; ++m) {
                    const float sum = simd_sum(acc[m]);
                    if (lane == 0u) {
                        const uint32_t xr = (a.x_src_div > 1u) ? (m / a.x_src_div) : m;
                        const float y = sum * (x_scs[xr] * rs);
                        const uint64_t out_idx = uint64_t(m) * a.out_stride + out_r;
                        if (a.out_f32 != 0u) reinterpret_cast<device float*>(a.out_va)[out_idx] = y;
                        else reinterpret_cast<device uint16_t*>(a.out_va)[out_idx] = hix2_f2h_bits(y);
                    }
                }
            }
        }
        return;
    }

    threadgroup float s_acc[8][16];
    float f_acc[8] = { 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f };

    const int ucid = desc->uniform_cid;
    const uint32_t slot = (ucid >= 0 && ucid < 39) ? static_cast<uint32_t>(kHix2V6Dsv41Slot[ucid]) : 255u;
    if (is_soa && !has_blk && no_cb3 && desc->n_words <= 32u && slot < 8u) {
        const uint32_t nw = desc->n_words;
        const uint64_t w_lane_base = (uint64_t(rt) * nw + lane) * n_kt;
        const bool base_aligned = ((n_kt & 3u) == 0u) && ((reinterpret_cast<uint64_t>(codes) & 15ull) == 0ull);
        const uint32_t pk = kHix2V6Dsv41LaneLut[slot][lane];
        const uint32_t idx_a = pk & 0x1Fu;
        const uint32_t idx_b = (pk >> 5) & 0x1Fu;
        const uint32_t sh0 = (pk >> 10) & 0x3Fu;
        const uint32_t sh1 = (pk >> 16) & 0x3Fu;
        const uint32_t idx_f = (pk >> 22) & 0x1Fu;
        const uint32_t fsb = (pk >> 27) & 0x7u;
        const bool has_f = (pk & (1u << 30)) != 0u;
        const bool is_p3 = (pk & (1u << 31)) != 0u;
        const bool ge32_0 = (sh0 >= 32u);
        const uint32_t rsh0 = ge32_0 ? (sh0 - 32u) : sh0;
        const uint32_t lsh0 = 32u - rsh0;
        const bool ge32_1 = (sh1 >= 32u);
        const uint32_t rsh1 = ge32_1 ? (sh1 - 32u) : sh1;
        const uint32_t lsh1 = 32u - rsh1;
        const uint32_t h = lane & 1u;
        const uint32_t k0 = kHix2V6U24K0[h ? 2u : 0u];
        const uint32_t k1 = kHix2V6U24K0[h ? 3u : 1u];
        const uint32_t dl = static_cast<uint32_t>(kHix2V6Dsv41Delta[slot]);
        const uint32_t dl2 = 2u * dl;
        const uint32_t bias_c = 0x80808080u - dl * 0x01010101u;

        if (!is_p3) {
            for (uint32_t kt0 = wave * 4u; kt0 < n_kt; kt0 += 32u) {
                if (base_aligned && (kt0 + 4u <= n_kt)) {
                    const uint4 w4 = (lane < nw)
                        ? *reinterpret_cast<device const uint4*>(codes + w_lane_base + kt0)
                        : uint4(0u);
                    #pragma unroll
                    for (uint32_t t = 0u; t < 4u; ++t) {
                        const uint32_t wt = (t == 0u) ? w4.x : (t == 1u) ? w4.y : (t == 2u) ? w4.z : w4.w;
                        const uint32_t wa = simd_shuffle(wt, static_cast<ushort>(idx_a));
                        const uint32_t wb = simd_shuffle(wt, static_cast<ushort>(idx_b));
                        const uint32_t wf = has_f ? simd_shuffle(wt, static_cast<ushort>(idx_f)) : 0u;
                        const uint32_t x0 = (ge32_0 ? (wa >> rsh0) : ((wa << lsh0) | (wb >> rsh0))) & 0xFFFFFFu;
                        const uint32_t x1 = (ge32_1 ? (wa >> rsh1) : ((wa << lsh1) | (wb >> rsh1))) & 0xFFFFFFu;
                        const uint32_t q0 = hix2_v6_decode_tri_f1_fast(x0, has_f ? ((wf >> fsb) & 0x01010101u) : 0u, k0, dl2, bias_c);
                        const uint32_t q1 = hix2_v6_decode_tri_f1_fast(x1, has_f ? ((wf >> (fsb + 1u)) & 0x01010101u) : 0u, k1, dl2, bias_c);
                        const float4 qf0 = float4(as_type<char4>(q0));
                        const float4 qf1 = float4(as_type<char4>(q1));
                        const uint32_t x_off = (kt0 + t) * 4u + half_in_row * 2u;
                        for (uint32_t m = 0u; m < m_cnt; ++m) {
                            const uint2 xv = *reinterpret_cast<device const uint2*>(x_u32_base + x_k_offs[m] + x_off);
                            f_acc[m] += dot(qf0, float4(as_type<char4>(xv.x))) + dot(qf1, float4(as_type<char4>(xv.y)));
                        }
                    }
                } else {
                    const uint32_t rem = min(4u, n_kt - kt0);
                    for (uint32_t t = 0u; t < rem; ++t) {
                        const uint32_t kt = kt0 + t;
                        const uint32_t wt = (lane < nw) ? codes[w_lane_base + kt] : 0u;
                        const uint32_t wa = simd_shuffle(wt, static_cast<ushort>(idx_a));
                        const uint32_t wb = simd_shuffle(wt, static_cast<ushort>(idx_b));
                        const uint32_t wf = has_f ? simd_shuffle(wt, static_cast<ushort>(idx_f)) : 0u;
                        const uint32_t x0 = (ge32_0 ? (wa >> rsh0) : ((wa << lsh0) | (wb >> rsh0))) & 0xFFFFFFu;
                        const uint32_t x1 = (ge32_1 ? (wa >> rsh1) : ((wa << lsh1) | (wb >> rsh1))) & 0xFFFFFFu;
                        const uint32_t q0 = hix2_v6_decode_tri_f1_fast(x0, has_f ? ((wf >> fsb) & 0x01010101u) : 0u, k0, dl2, bias_c);
                        const uint32_t q1 = hix2_v6_decode_tri_f1_fast(x1, has_f ? ((wf >> (fsb + 1u)) & 0x01010101u) : 0u, k1, dl2, bias_c);
                        const float4 qf0 = float4(as_type<char4>(q0));
                        const float4 qf1 = float4(as_type<char4>(q1));
                        const uint32_t x_off = kt * 4u + half_in_row * 2u;
                        for (uint32_t m = 0u; m < m_cnt; ++m) {
                            const uint2 xv = *reinterpret_cast<device const uint2*>(x_u32_base + x_k_offs[m] + x_off);
                            f_acc[m] += dot(qf0, float4(as_type<char4>(xv.x))) + dot(qf1, float4(as_type<char4>(xv.y)));
                        }
                    }
                }
            }
        } else {
            for (uint32_t kt0 = wave * 4u; kt0 < n_kt; kt0 += 32u) {
                if (base_aligned && (kt0 + 4u <= n_kt)) {
                    const uint4 w4 = (lane < nw)
                        ? *reinterpret_cast<device const uint4*>(codes + w_lane_base + kt0)
                        : uint4(0u);
                    #pragma unroll
                    for (uint32_t t = 0u; t < 4u; ++t) {
                        const uint32_t wt = (t == 0u) ? w4.x : (t == 1u) ? w4.y : (t == 2u) ? w4.z : w4.w;
                        const uint32_t wa = simd_shuffle(wt, static_cast<ushort>(idx_a));
                        const uint32_t wb = simd_shuffle(wt, static_cast<ushort>(idx_b));
                        const uint32_t wf = simd_shuffle(wt, static_cast<ushort>(idx_f));
                        const uint32_t x0 = (ge32_0 ? (wa >> rsh0) : ((wa << lsh0) | (wb >> rsh0))) & 0xFFFFFFu;
                        const uint32_t x1 = (ge32_1 ? (wa >> rsh1) : ((wa << lsh1) | (wb >> rsh1))) & 0xFFFFFFu;
                        const uint32_t q0 = hix2_v6_decode_p3_f1_fast(x0, (wf >> fsb) & 0x01010101u, k0, dl);
                        const uint32_t q1 = hix2_v6_decode_p3_f1_fast(x1, (wf >> (fsb + 1u)) & 0x01010101u, k1, dl);
                        const float4 qf0 = float4(as_type<char4>(q0));
                        const float4 qf1 = float4(as_type<char4>(q1));
                        const uint32_t x_off = (kt0 + t) * 4u + half_in_row * 2u;
                        for (uint32_t m = 0u; m < m_cnt; ++m) {
                            const uint2 xv = *reinterpret_cast<device const uint2*>(x_u32_base + x_k_offs[m] + x_off);
                            f_acc[m] += dot(qf0, float4(as_type<char4>(xv.x))) + dot(qf1, float4(as_type<char4>(xv.y)));
                        }
                    }
                } else {
                    const uint32_t rem = min(4u, n_kt - kt0);
                    for (uint32_t t = 0u; t < rem; ++t) {
                        const uint32_t kt = kt0 + t;
                        const uint32_t wt = (lane < nw) ? codes[w_lane_base + kt] : 0u;
                        const uint32_t wa = simd_shuffle(wt, static_cast<ushort>(idx_a));
                        const uint32_t wb = simd_shuffle(wt, static_cast<ushort>(idx_b));
                        const uint32_t wf = simd_shuffle(wt, static_cast<ushort>(idx_f));
                        const uint32_t x0 = (ge32_0 ? (wa >> rsh0) : ((wa << lsh0) | (wb >> rsh0))) & 0xFFFFFFu;
                        const uint32_t x1 = (ge32_1 ? (wa >> rsh1) : ((wa << lsh1) | (wb >> rsh1))) & 0xFFFFFFu;
                        const uint32_t q0 = hix2_v6_decode_p3_f1_fast(x0, (wf >> fsb) & 0x01010101u, k0, dl);
                        const uint32_t q1 = hix2_v6_decode_p3_f1_fast(x1, (wf >> (fsb + 1u)) & 0x01010101u, k1, dl);
                        const float4 qf0 = float4(as_type<char4>(q0));
                        const float4 qf1 = float4(as_type<char4>(q1));
                        const uint32_t x_off = kt * 4u + half_in_row * 2u;
                        for (uint32_t m = 0u; m < m_cnt; ++m) {
                            const uint2 xv = *reinterpret_cast<device const uint2*>(x_u32_base + x_k_offs[m] + x_off);
                            f_acc[m] += dot(qf0, float4(as_type<char4>(xv.x))) + dot(qf1, float4(as_type<char4>(xv.y)));
                        }
                    }
                }
            }
        }
    } else {
        device const uint32_t* tile_off = reinterpret_cast<device const uint32_t*>(desc->tile_off_va);
        device const uint8_t* tile_cid = reinterpret_cast<device const uint8_t*>(desc->tile_cid_va);
        device const uint16_t* blk_sc = reinterpret_cast<device const uint16_t*>(desc->blk_scale_va);
        const uint32_t tiles_per_blk = has_blk ? (desc->blk_k >> 4) : 0u;
        const uint32_t n_blk = has_blk ? (K / desc->blk_k) : 0u;
        const uint32_t r_abs = rt * 16u + row_in_tile;
        threadgroup uint8_t s_p3[128];
        hix2_v6_init_p3_lds(tid, s_p3);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (uint32_t kt = wave; kt < n_kt; kt += 8u) {
            const uint32_t tile_idx = rt * n_kt + kt;
            const int cid = is_soa ? ucid : static_cast<int>(tile_cid[tile_idx]);
            device const uint32_t* tile_ptr = is_soa
                ? (codes + (uint64_t(rt) * desc->n_words) * n_kt + kt)
                : (codes + tile_off[tile_idx]);
            const uint64_t stride = is_soa ? uint64_t(n_kt) : 1ull;
            uint32_t q0 = 0u, q1 = 0u;
            hix2_v6_decode_tile_dsv41_w32_lds(tile_ptr, stride, cid, lane, s_p3, q0, q1);
            const float bs = (has_blk && r_abs < R)
                ? hix2_h_bits2f(blk_sc[uint64_t(r_abs) * n_blk + (kt / tiles_per_blk)])
                : 1.0f;
            const uint32_t x_off = kt * 4u + half_in_row * 2u;
            for (uint32_t m = 0u; m < m_cnt; ++m) {
                const uint2 xv = *reinterpret_cast<device const uint2*>(x_u32_base + x_k_offs[m] + x_off);
                int32_t d = hix2_dot_i8x4_s16(q0, xv.x, 0);
                d = hix2_dot_i8x4_s16(q1, xv.y, d);
                f_acc[m] = fma(float(d), bs, f_acc[m]);
            }
        }
    }

    for (uint32_t m = 0u; m < m_cnt; ++m) {
        const float pair_sum = f_acc[m] + simd_shuffle_xor(f_acc[m], 1u);
        if (half_in_row == 0u) s_acc[wave][row_in_tile] = pair_sum;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (tid < 16u) {
            const uint32_t out_r = rt * 16u + tid;
            if (out_r < R) {
                const float rs = apply_rs ? rs_ptr[out_r] : 1.0f;
                float sum = 0.0f;
                #pragma unroll
                for (uint32_t w = 0u; w < 8u; ++w) sum += s_acc[w][tid];
                const uint32_t xr = (a.x_src_div > 1u) ? (m / a.x_src_div) : m;
                const float y = sum * x_scs[xr] * rs;
                const uint64_t out_idx = uint64_t(m) * a.out_stride + out_r;
                if (a.out_f32 != 0u) reinterpret_cast<device float*>(a.out_va)[out_idx] = y;
                else reinterpret_cast<device uint16_t*>(a.out_va)[out_idx] = hix2_f2h_bits(y);
            }
        }
        if (m + 1u < m_cnt) threadgroup_barrier(mem_flags::mem_threadgroup);
    }
}

// Bucketed SoA Shuffle + FP16-dot MoE GEMV for m=2..8 verify/decode.
// Grid: (ceil(R/16), max_active_u, 1), Block: (256, 1, 1) -> 8 waves.
kernel void hix2_v6_moe_bucketed_soa_h4(
    constant Hix2V6BucketGemvArgs& a [[buffer(0)]],
    uint3 gid [[threadgroup_position_in_grid]],
    uint3 lid [[thread_position_in_threadgroup]]) {
    const uint32_t rt = gid.x;
    const uint32_t u = gid.y;
    if (u >= a.max_active_u) return;

    device const uint32_t* act_offs = reinterpret_cast<device const uint32_t*>(a.active_offs_va);
    const uint32_t start = act_offs[u * 2u + 0u];
    const uint32_t cnt = act_offs[u * 2u + 1u];
    if (cnt == 0u) return;

    const uint32_t eid = reinterpret_cast<device const uint32_t*>(a.active_eids_va)[u] % a.expert_mod;
    device const Hix2Hi2V6Desc* desc = &reinterpret_cast<device const Hix2Hi2V6Desc*>(a.desc_va)[eid];
    const uint32_t R = desc->r_total;
    const uint32_t K = desc->k_cols;
    if (rt * 16u >= R) return;

    const uint32_t tid = lid.x;
    const uint32_t wave = tid >> 5;
    const uint32_t lane = tid & 31u;
    const uint32_t row_in_tile = lane >> 1;
    const uint32_t half_in_row = lane & 1u;

    const bool is_soa = (desc->flags & HIX2_HI2V6_FLAG_SOA) != 0u;
    const bool apply_rs = (desc->flags & HIX2_HI2V6_FLAG_APPLY_RS) != 0u;
    const bool has_blk = (desc->blk_scale_va != 0ull) && (desc->blk_k > 0u);
    const bool no_cb3 = (desc->flags & HIX2_HI2V6_FLAG_HAS_CB3) == 0u;
    const uint32_t n_kt = K >> 4;
    const int ucid = desc->uniform_cid;
    const uint32_t slot = (ucid >= 0 && ucid < 39) ? static_cast<uint32_t>(kHix2V6Dsv41Slot[ucid]) : 255u;
    const bool fast_shfl = is_soa && !has_blk && no_cb3 && (desc->n_words <= 32u) && (slot < 8u);

    device const uint32_t* codes = reinterpret_cast<device const uint32_t*>(desc->codes_va);
    device const float* rs_ptr = apply_rs ? reinterpret_cast<device const float*>(desc->row_scale_va) : nullptr;
    device const uint32_t* sorted_pairs = reinterpret_cast<device const uint32_t*>(a.sorted_pairs_va);
    device const uint32_t* x_u32_base = reinterpret_cast<device const uint32_t*>(a.x_i8_va);
    device const float* x_scs = reinterpret_cast<device const float*>(a.x_sc_va);
    const uint32_t k_u32 = K >> 2;

    threadgroup uint8_t s_p3[128];
    threadgroup float s_acc[8][16];
    if (!fast_shfl) {
        hix2_v6_init_p3_lds(tid, s_p3);
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    for (uint32_t b0 = 0u; b0 < cnt; b0 += 8u) {
        const uint32_t batch_cnt = min(8u, cnt - b0);
        uint32_t x_k_offs[8];
        for (uint32_t m = 0u; m < batch_cnt; ++m) {
            const uint32_t pair_idx = sorted_pairs[start + b0 + m];
            const uint32_t xr = (a.x_src_div > 1u) ? (pair_idx / a.x_src_div) : pair_idx;
            x_k_offs[m] = xr * k_u32;
        }

        float f_acc[8] = { 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f };
        if (fast_shfl) {
            const uint32_t nw = desc->n_words;
            const uint64_t w_lane_base = (uint64_t(rt) * nw + lane) * n_kt;
            const bool base_aligned = ((n_kt & 3u) == 0u) && ((reinterpret_cast<uint64_t>(codes) & 15ull) == 0ull);
            const uint32_t pk = kHix2V6Dsv41LaneLut[slot][lane];
            const uint32_t idx_a = pk & 0x1Fu;
            const uint32_t idx_b = (pk >> 5) & 0x1Fu;
            const uint32_t sh0 = (pk >> 10) & 0x3Fu;
            const uint32_t sh1 = (pk >> 16) & 0x3Fu;
            const uint32_t idx_f = (pk >> 22) & 0x1Fu;
            const uint32_t fsb = (pk >> 27) & 0x7u;
            const bool has_f = (pk & (1u << 30)) != 0u;
            const bool is_p3 = (pk & (1u << 31)) != 0u;
            const bool ge32_0 = (sh0 >= 32u);
            const uint32_t rsh0 = ge32_0 ? (sh0 - 32u) : sh0;
            const uint32_t lsh0 = 32u - rsh0;
            const bool ge32_1 = (sh1 >= 32u);
            const uint32_t rsh1 = ge32_1 ? (sh1 - 32u) : sh1;
            const uint32_t lsh1 = 32u - rsh1;
            const uint32_t h = lane & 1u;
            const uint32_t k0 = kHix2V6U24K0[h ? 2u : 0u];
            const uint32_t k1 = kHix2V6U24K0[h ? 3u : 1u];
            const uint32_t dl = static_cast<uint32_t>(kHix2V6Dsv41Delta[slot]);

            for (uint32_t kt0 = wave * 4u; kt0 < n_kt; kt0 += 32u) {
                if (base_aligned && (kt0 + 4u <= n_kt)) {
                    const uint4 w4 = (lane < nw)
                        ? *reinterpret_cast<device const uint4*>(codes + w_lane_base + kt0)
                        : uint4(0u);
                    #pragma unroll
                    for (uint32_t t = 0u; t < 4u; ++t) {
                        const uint32_t wt = (t == 0u) ? w4.x : (t == 1u) ? w4.y : (t == 2u) ? w4.z : w4.w;
                        const uint2 q = hix2_v6_soa_decode_q01(wt, idx_a, idx_b, idx_f, ge32_0, rsh0, lsh0, ge32_1, rsh1, lsh1, fsb, k0, k1, dl, has_f, is_p3);
                        const float4 qh0 = float4(as_type<char4>(q.x));
                        const float4 qh1 = float4(as_type<char4>(q.y));
                        const uint32_t x_off = (kt0 + t) * 4u + half_in_row * 2u;
                        for (uint32_t m = 0u; m < batch_cnt; ++m) {
                            const uint2 xv = *reinterpret_cast<device const uint2*>(x_u32_base + x_k_offs[m] + x_off);
                            f_acc[m] += dot(qh0, float4(as_type<char4>(xv.x))) + dot(qh1, float4(as_type<char4>(xv.y)));
                        }
                    }
                } else {
                    const uint32_t rem = min(4u, n_kt - kt0);
                    for (uint32_t t = 0u; t < rem; ++t) {
                        const uint32_t kt = kt0 + t;
                        const uint32_t wt = (lane < nw) ? codes[w_lane_base + kt] : 0u;
                        const uint2 q = hix2_v6_soa_decode_q01(wt, idx_a, idx_b, idx_f, ge32_0, rsh0, lsh0, ge32_1, rsh1, lsh1, fsb, k0, k1, dl, has_f, is_p3);
                        const float4 qh0 = float4(as_type<char4>(q.x));
                        const float4 qh1 = float4(as_type<char4>(q.y));
                        const uint32_t x_off = kt * 4u + half_in_row * 2u;
                        for (uint32_t m = 0u; m < batch_cnt; ++m) {
                            const uint2 xv = *reinterpret_cast<device const uint2*>(x_u32_base + x_k_offs[m] + x_off);
                            f_acc[m] += dot(qh0, float4(as_type<char4>(xv.x))) + dot(qh1, float4(as_type<char4>(xv.y)));
                        }
                    }
                }
            }
        } else {
            device const uint32_t* tile_off = reinterpret_cast<device const uint32_t*>(desc->tile_off_va);
            device const uint8_t* tile_cid = reinterpret_cast<device const uint8_t*>(desc->tile_cid_va);
            device const uint16_t* blk_sc = reinterpret_cast<device const uint16_t*>(desc->blk_scale_va);
            const uint32_t tiles_per_blk = has_blk ? (desc->blk_k >> 4) : 0u;
            const uint32_t n_blk = has_blk ? (K / desc->blk_k) : 0u;
            const uint32_t r_abs = rt * 16u + row_in_tile;
            for (uint32_t kt = wave; kt < n_kt; kt += 8u) {
                const uint32_t tile_idx = rt * n_kt + kt;
                const int cid = is_soa ? ucid : static_cast<int>(tile_cid[tile_idx]);
                device const uint32_t* tile_ptr = is_soa
                    ? (codes + (uint64_t(rt) * desc->n_words) * n_kt + kt)
                    : (codes + tile_off[tile_idx]);
                const uint64_t stride = is_soa ? uint64_t(n_kt) : 1ull;
                uint32_t q0 = 0u, q1 = 0u;
                hix2_v6_decode_tile_dsv41_w32_lds(tile_ptr, stride, cid, lane, s_p3, q0, q1);
                const float bs = (has_blk && r_abs < R)
                    ? hix2_h_bits2f(blk_sc[uint64_t(r_abs) * n_blk + (kt / tiles_per_blk)])
                    : 1.0f;
                const uint32_t x_off = kt * 4u + half_in_row * 2u;
                for (uint32_t m = 0u; m < batch_cnt; ++m) {
                    const uint2 xv = *reinterpret_cast<device const uint2*>(x_u32_base + x_k_offs[m] + x_off);
                    int32_t d = hix2_dot_i8x4_s16(q0, xv.x, 0);
                    d = hix2_dot_i8x4_s16(q1, xv.y, d);
                    f_acc[m] = fma(float(d), bs, f_acc[m]);
                }
            }
        }

        for (uint32_t m = 0u; m < batch_cnt; ++m) {
            const float pair_sum = f_acc[m] + simd_shuffle_xor(f_acc[m], 1u);
            if (half_in_row == 0u) s_acc[wave][row_in_tile] = pair_sum;
            threadgroup_barrier(mem_flags::mem_threadgroup);
            if (tid < 16u) {
                const uint32_t out_r = rt * 16u + tid;
                if (out_r < R) {
                    const float rs = apply_rs ? rs_ptr[out_r] : 1.0f;
                    float sum = 0.0f;
                    #pragma unroll
                    for (uint32_t w = 0u; w < 8u; ++w) sum += s_acc[w][tid];
                    const uint32_t pid = sorted_pairs[start + b0 + m];
                    const uint32_t xr = (a.x_src_div > 1u) ? (pid / a.x_src_div) : pid;
                    const float y = sum * x_scs[xr] * rs;
                    const uint64_t out_idx = uint64_t(pid) * a.out_stride + out_r;
                    if (a.out_f32 != 0u) reinterpret_cast<device float*>(a.out_va)[out_idx] = y;
                    else reinterpret_cast<device uint16_t*>(a.out_va)[out_idx] = hix2_f2h_bits(y);
                }
            }
            if ((m + 1u < batch_cnt) || (b0 + 8u < cnt)) threadgroup_barrier(mem_flags::mem_threadgroup);
        }
    }
}


// Fused bucketed W1 + W3 + clamped SwiGLU SoA Shuffle GEMV for m=2..8 verify/decode.
// Grid: (ceil(inter/16), max_active_u, 1), Block: (256, 1, 1) -> 8 waves.
kernel void hix2_v6_moe_bucketed_w13_soa_h4(
    constant Hix2V6MoeW13Args& a [[buffer(0)]],
    uint3 gid [[threadgroup_position_in_grid]],
    uint3 lid [[thread_position_in_threadgroup]]) {
    const uint32_t rt = gid.x;
    const uint32_t u = gid.y;
    if (u >= a.max_active_u) return;

    device const uint32_t* act_offs = reinterpret_cast<device const uint32_t*>(a.active_offs_va);
    const uint32_t start = act_offs[u * 2u + 0u];
    const uint32_t cnt = act_offs[u * 2u + 1u];
    if (cnt == 0u) return;

    const uint32_t eid = reinterpret_cast<device const uint32_t*>(a.active_eids_va)[u] % a.expert_mod;
    device const Hix2Hi2V6Desc* d1 = &reinterpret_cast<device const Hix2Hi2V6Desc*>(a.w1_desc_va)[eid];
    device const Hix2Hi2V6Desc* d3 = &reinterpret_cast<device const Hix2Hi2V6Desc*>(a.w3_desc_va)[eid];
    const uint32_t R = d1->r_total;
    const uint32_t K = d1->k_cols;
    if (rt * 16u >= R) return;

    const uint32_t tid = lid.x;
    const uint32_t wave = tid >> 5;
    const uint32_t lane = tid & 31u;
    const uint32_t row_in_tile = lane >> 1;
    const uint32_t half_in_row = lane & 1u;

    const bool is_soa1 = (d1->flags & HIX2_HI2V6_FLAG_SOA) != 0u;
    const bool apply_rs1 = (d1->flags & HIX2_HI2V6_FLAG_APPLY_RS) != 0u;
    const bool has_blk1 = (d1->blk_scale_va != 0ull) && (d1->blk_k > 0u);
    const bool no_cb3_1 = (d1->flags & HIX2_HI2V6_FLAG_HAS_CB3) == 0u;

    const bool is_soa3 = (d3->flags & HIX2_HI2V6_FLAG_SOA) != 0u;
    const bool apply_rs3 = (d3->flags & HIX2_HI2V6_FLAG_APPLY_RS) != 0u;
    const bool has_blk3 = (d3->blk_scale_va != 0ull) && (d3->blk_k > 0u);
    const bool no_cb3_3 = (d3->flags & HIX2_HI2V6_FLAG_HAS_CB3) == 0u;

    const uint32_t n_kt = K >> 4;
    const int ucid1 = d1->uniform_cid;
    const int ucid3 = d3->uniform_cid;
    const uint32_t slot1 = (ucid1 >= 0 && ucid1 < 39) ? static_cast<uint32_t>(kHix2V6Dsv41Slot[ucid1]) : 255u;
    const uint32_t slot3 = (ucid3 >= 0 && ucid3 < 39) ? static_cast<uint32_t>(kHix2V6Dsv41Slot[ucid3]) : 255u;
    const bool fast_shfl = is_soa1 && is_soa3 && !has_blk1 && !has_blk3 && no_cb3_1 && no_cb3_3 &&
        (d1->n_words <= 32u) && (d3->n_words <= 32u) && (slot1 < 8u) && (slot3 < 8u);

    device const uint32_t* codes1 = reinterpret_cast<device const uint32_t*>(d1->codes_va);
    device const uint32_t* codes3 = reinterpret_cast<device const uint32_t*>(d3->codes_va);
    device const float* rs1_ptr = apply_rs1 ? reinterpret_cast<device const float*>(d1->row_scale_va) : nullptr;
    device const float* rs3_ptr = apply_rs3 ? reinterpret_cast<device const float*>(d3->row_scale_va) : nullptr;
    device const uint32_t* sorted_pairs = reinterpret_cast<device const uint32_t*>(a.sorted_pairs_va);
    device const uint32_t* x_u32_base = reinterpret_cast<device const uint32_t*>(a.x_i8_va);
    device const float* x_scs = reinterpret_cast<device const float*>(a.x_sc_va);
    const uint32_t k_u32 = K >> 2;

    threadgroup uint8_t s_p3[128];
    threadgroup float s_acc1[8][16];
    threadgroup float s_acc3[8][16];
    if (!fast_shfl) {
        hix2_v6_init_p3_lds(tid, s_p3);
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    for (uint32_t b0 = 0u; b0 < cnt; b0 += 8u) {
        const uint32_t batch_cnt = min(8u, cnt - b0);
        uint32_t x_k_offs[8];
        for (uint32_t m = 0u; m < batch_cnt; ++m) {
            const uint32_t pair_idx = sorted_pairs[start + b0 + m];
            const uint32_t xr = (a.x_src_div > 1u) ? (pair_idx / a.x_src_div) : pair_idx;
            x_k_offs[m] = xr * k_u32;
        }

        float f_acc1[8] = { 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f };
        float f_acc3[8] = { 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f };
        if (fast_shfl) {
            const uint32_t nw1 = d1->n_words;
            const uint32_t nw3 = d3->n_words;
            const uint64_t w1_base = (uint64_t(rt) * nw1 + lane) * n_kt;
            const uint64_t w3_base = (uint64_t(rt) * nw3 + lane) * n_kt;
            const bool u4_ok = ((n_kt & 3u) == 0u) &&
                ((reinterpret_cast<uint64_t>(codes1) & 15ull) == 0ull) &&
                ((reinterpret_cast<uint64_t>(codes3) & 15ull) == 0ull);
            const uint32_t h = lane & 1u;
            const uint32_t k0 = kHix2V6U24K0[h ? 2u : 0u];
            const uint32_t k1 = kHix2V6U24K0[h ? 3u : 1u];

            const uint32_t pk1 = kHix2V6Dsv41LaneLut[slot1][lane];
            const uint32_t idx_a1 = pk1 & 0x1Fu, idx_b1 = (pk1 >> 5) & 0x1Fu;
            const uint32_t sh10 = (pk1 >> 10) & 0x3Fu, sh11 = (pk1 >> 16) & 0x3Fu;
            const uint32_t idx_f1 = (pk1 >> 22) & 0x1Fu, fsb1 = (pk1 >> 27) & 0x7u;
            const bool has_f1 = (pk1 & (1u << 30)) != 0u, is_p3_1 = (pk1 & (1u << 31)) != 0u;
            const bool ge32_10 = (sh10 >= 32u), ge32_11 = (sh11 >= 32u);
            const uint32_t rsh10 = ge32_10 ? (sh10 - 32u) : sh10, lsh10 = 32u - rsh10;
            const uint32_t rsh11 = ge32_11 ? (sh11 - 32u) : sh11, lsh11 = 32u - rsh11;
            const uint32_t dl1 = static_cast<uint32_t>(kHix2V6Dsv41Delta[slot1]);

            const uint32_t pk3 = kHix2V6Dsv41LaneLut[slot3][lane];
            const uint32_t idx_a3 = pk3 & 0x1Fu, idx_b3 = (pk3 >> 5) & 0x1Fu;
            const uint32_t sh30 = (pk3 >> 10) & 0x3Fu, sh31 = (pk3 >> 16) & 0x3Fu;
            const uint32_t idx_f3 = (pk3 >> 22) & 0x1Fu, fsb3 = (pk3 >> 27) & 0x7u;
            const bool has_f3 = (pk3 & (1u << 30)) != 0u, is_p3_3 = (pk3 & (1u << 31)) != 0u;
            const bool ge32_30 = (sh30 >= 32u), ge32_31 = (sh31 >= 32u);
            const uint32_t rsh30 = ge32_30 ? (sh30 - 32u) : sh30, lsh30 = 32u - rsh30;
            const uint32_t rsh31 = ge32_31 ? (sh31 - 32u) : sh31, lsh31 = 32u - rsh31;
            const uint32_t dl3 = static_cast<uint32_t>(kHix2V6Dsv41Delta[slot3]);

            for (uint32_t kt0 = wave * 4u; kt0 < n_kt; kt0 += 32u) {
                if (u4_ok && (kt0 + 4u <= n_kt)) {
                    const uint4 w4_1 = (lane < nw1) ? *reinterpret_cast<device const uint4*>(codes1 + w1_base + kt0) : uint4(0u);
                    const uint4 w4_3 = (lane < nw3) ? *reinterpret_cast<device const uint4*>(codes3 + w3_base + kt0) : uint4(0u);
                    #pragma unroll
                    for (uint32_t t = 0u; t < 4u; ++t) {
                        const uint32_t wt1 = (t == 0u) ? w4_1.x : (t == 1u) ? w4_1.y : (t == 2u) ? w4_1.z : w4_1.w;
                        const uint32_t wt3 = (t == 0u) ? w4_3.x : (t == 1u) ? w4_3.y : (t == 2u) ? w4_3.z : w4_3.w;
                        const uint2 q1 = hix2_v6_soa_decode_q01(wt1, idx_a1, idx_b1, idx_f1, ge32_10, rsh10, lsh10, ge32_11, rsh11, lsh11, fsb1, k0, k1, dl1, has_f1, is_p3_1);
                        const uint2 q3 = hix2_v6_soa_decode_q01(wt3, idx_a3, idx_b3, idx_f3, ge32_30, rsh30, lsh30, ge32_31, rsh31, lsh31, fsb3, k0, k1, dl3, has_f3, is_p3_3);
                        const float4 q1h0 = float4(as_type<char4>(q1.x)), q1h1 = float4(as_type<char4>(q1.y));
                        const float4 q3h0 = float4(as_type<char4>(q3.x)), q3h1 = float4(as_type<char4>(q3.y));
                        const uint32_t x_off = (kt0 + t) * 4u + half_in_row * 2u;
                        for (uint32_t m = 0u; m < batch_cnt; ++m) {
                            const uint2 xv = *reinterpret_cast<device const uint2*>(x_u32_base + x_k_offs[m] + x_off);
                            const float4 xh0 = float4(as_type<char4>(xv.x));
                            const float4 xh1 = float4(as_type<char4>(xv.y));
                            f_acc1[m] += dot(q1h0, xh0) + dot(q1h1, xh1);
                            f_acc3[m] += dot(q3h0, xh0) + dot(q3h1, xh1);
                        }
                    }
                } else {
                    const uint32_t rem = min(4u, n_kt - kt0);
                    for (uint32_t t = 0u; t < rem; ++t) {
                        const uint32_t kt = kt0 + t;
                        const uint32_t wt1 = (lane < nw1) ? codes1[w1_base + kt] : 0u;
                        const uint32_t wt3 = (lane < nw3) ? codes3[w3_base + kt] : 0u;
                        const uint2 q1 = hix2_v6_soa_decode_q01(wt1, idx_a1, idx_b1, idx_f1, ge32_10, rsh10, lsh10, ge32_11, rsh11, lsh11, fsb1, k0, k1, dl1, has_f1, is_p3_1);
                        const uint2 q3 = hix2_v6_soa_decode_q01(wt3, idx_a3, idx_b3, idx_f3, ge32_30, rsh30, lsh30, ge32_31, rsh31, lsh31, fsb3, k0, k1, dl3, has_f3, is_p3_3);
                        const float4 q1h0 = float4(as_type<char4>(q1.x)), q1h1 = float4(as_type<char4>(q1.y));
                        const float4 q3h0 = float4(as_type<char4>(q3.x)), q3h1 = float4(as_type<char4>(q3.y));
                        const uint32_t x_off = kt * 4u + half_in_row * 2u;
                        for (uint32_t m = 0u; m < batch_cnt; ++m) {
                            const uint2 xv = *reinterpret_cast<device const uint2*>(x_u32_base + x_k_offs[m] + x_off);
                            const float4 xh0 = float4(as_type<char4>(xv.x));
                            const float4 xh1 = float4(as_type<char4>(xv.y));
                            f_acc1[m] += dot(q1h0, xh0) + dot(q1h1, xh1);
                            f_acc3[m] += dot(q3h0, xh0) + dot(q3h1, xh1);
                        }
                    }
                }
            }
        } else {
            device const uint32_t* to1 = reinterpret_cast<device const uint32_t*>(d1->tile_off_va);
            device const uint8_t* tc1 = reinterpret_cast<device const uint8_t*>(d1->tile_cid_va);
            device const uint16_t* bs1_ptr = reinterpret_cast<device const uint16_t*>(d1->blk_scale_va);
            const uint32_t tpb1 = has_blk1 ? (d1->blk_k >> 4) : 0u;
            const uint32_t nblk1 = has_blk1 ? (K / d1->blk_k) : 0u;

            device const uint32_t* to3 = reinterpret_cast<device const uint32_t*>(d3->tile_off_va);
            device const uint8_t* tc3 = reinterpret_cast<device const uint8_t*>(d3->tile_cid_va);
            device const uint16_t* bs3_ptr = reinterpret_cast<device const uint16_t*>(d3->blk_scale_va);
            const uint32_t tpb3 = has_blk3 ? (d3->blk_k >> 4) : 0u;
            const uint32_t nblk3 = has_blk3 ? (K / d3->blk_k) : 0u;

            const uint32_t r_abs = rt * 16u + row_in_tile;
            for (uint32_t kt = wave; kt < n_kt; kt += 8u) {
                const uint32_t tile_idx = rt * n_kt + kt;
                const int c1 = is_soa1 ? ucid1 : static_cast<int>(tc1[tile_idx]);
                device const uint32_t* tp1 = is_soa1 ? (codes1 + (uint64_t(rt) * d1->n_words) * n_kt + kt) : (codes1 + to1[tile_idx]);
                const uint64_t st1 = is_soa1 ? uint64_t(n_kt) : 1ull;
                uint32_t q10 = 0u, q11 = 0u;
                hix2_v6_decode_tile_dsv41_w32_lds(tp1, st1, c1, lane, s_p3, q10, q11);
                const float bs1 = (has_blk1 && r_abs < R) ? hix2_h_bits2f(bs1_ptr[uint64_t(r_abs) * nblk1 + (kt / tpb1)]) : 1.0f;

                const int c3 = is_soa3 ? ucid3 : static_cast<int>(tc3[tile_idx]);
                device const uint32_t* tp3 = is_soa3 ? (codes3 + (uint64_t(rt) * d3->n_words) * n_kt + kt) : (codes3 + to3[tile_idx]);
                const uint64_t st3 = is_soa3 ? uint64_t(n_kt) : 1ull;
                uint32_t q30 = 0u, q31 = 0u;
                hix2_v6_decode_tile_dsv41_w32_lds(tp3, st3, c3, lane, s_p3, q30, q31);
                const float bs3 = (has_blk3 && r_abs < R) ? hix2_h_bits2f(bs3_ptr[uint64_t(r_abs) * nblk3 + (kt / tpb3)]) : 1.0f;

                const uint32_t x_off = kt * 4u + half_in_row * 2u;
                for (uint32_t m = 0u; m < batch_cnt; ++m) {
                    const uint2 xv = *reinterpret_cast<device const uint2*>(x_u32_base + x_k_offs[m] + x_off);
                    int32_t g1 = hix2_dot_i8x4_s16(q10, xv.x, 0);
                    g1 = hix2_dot_i8x4_s16(q11, xv.y, g1);
                    int32_t g3 = hix2_dot_i8x4_s16(q30, xv.x, 0);
                    g3 = hix2_dot_i8x4_s16(q31, xv.y, g3);
                    f_acc1[m] = fma(float(g1), bs1, f_acc1[m]);
                    f_acc3[m] = fma(float(g3), bs3, f_acc3[m]);
                }
            }
        }

        for (uint32_t m = 0u; m < batch_cnt; ++m) {
            const float ps1 = f_acc1[m] + simd_shuffle_xor(f_acc1[m], 1u);
            const float ps3 = f_acc3[m] + simd_shuffle_xor(f_acc3[m], 1u);
            if (half_in_row == 0u) {
                s_acc1[wave][row_in_tile] = ps1;
                s_acc3[wave][row_in_tile] = ps3;
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            if (tid < 16u) {
                const uint32_t out_r = rt * 16u + tid;
                if (out_r < R) {
                    const float rs1 = apply_rs1 ? rs1_ptr[out_r] : 1.0f;
                    const float rs3 = apply_rs3 ? rs3_ptr[out_r] : 1.0f;
                    float s1 = 0.0f, s3 = 0.0f;
                    #pragma unroll
                    for (uint32_t w = 0u; w < 8u; ++w) {
                        s1 += s_acc1[w][tid];
                        s3 += s_acc3[w][tid];
                    }
                    const uint32_t pid = sorted_pairs[start + b0 + m];
                    const uint32_t xr = (a.x_src_div > 1u) ? (pid / a.x_src_div) : pid;
                    const float xsc = x_scs[xr];
                    float g = s1 * xsc * rs1;
                    float u_val = s3 * xsc * rs3;
                    if (a.swiglu_limit > 0.0f) {
                        g = min(g, a.swiglu_limit);
                        u_val = clamp(u_val, -a.swiglu_limit, a.swiglu_limit);
                    }
                    const float y = hix2_silu_f32(g) * u_val;
                    const uint64_t out_idx = uint64_t(pid) * a.out_stride + out_r;
                    if (a.out_f32 != 0u) reinterpret_cast<device float*>(a.out_va)[out_idx] = y;
                    else reinterpret_cast<device uint16_t*>(a.out_va)[out_idx] = hix2_f2h_bits(y);
                }
            }
            if ((m + 1u < batch_cnt) || (b0 + 8u < cnt)) threadgroup_barrier(mem_flags::mem_threadgroup);
        }
    }
}


// ---------------------------------------------------------------------------
// Wave 5D: Fast plain8 (cid=23) m<=8 GEMV (dense & grouped wo_a) + s_x staged MoE m<=8
// ---------------------------------------------------------------------------

// Plain8 (cid=23) m<=8 GEMV (1 wave/row, handles both dense expert_mod=1 and grouped wo_a expert_mod>1).
// Grid: (ceil(R/4), max(expert_mod, 1), 1), Block: (128, 1, 1)
kernel void hix2_v6_gemv_a8_dsv41_p8_r4_m8(
    constant Hix2V5GemvA8Args& a [[buffer(0)]],
    uint3 gid [[threadgroup_position_in_grid]],
    uint3 lid [[thread_position_in_threadgroup]]) {
    const uint32_t g = gid.y;
    const uint32_t groups = max(a.expert_mod, 1u);
    const uint32_t m_cnt = min(a.m_tokens, 8u);
    if (g >= groups || m_cnt == 0u || a.router_ids_va != 0ull) return;

    device const Hix2Hi2V6Desc* desc = &reinterpret_cast<device const Hix2Hi2V6Desc*>(a.desc_va)[g];
    const uint32_t R = desc->r_total;
    const uint32_t K = desc->k_cols;
    const uint32_t wave = lid.x >> 5;
    const uint32_t lane = lid.x & 31u;
    const uint32_t out_r = gid.x * 4u + wave;
    if (out_r >= R) return;

    const uint32_t rt = out_r >> 4;
    const uint32_t r_loc = out_r & 15u;
    const uint32_t n_kt = K >> 4;
    const uint32_t k_u32 = K >> 2;
    const bool apply_rs = (desc->flags & HIX2_HI2V6_FLAG_APPLY_RS) != 0u;
    device const uint32_t* codes = reinterpret_cast<device const uint32_t*>(desc->codes_va);
    device const float* rs_ptr = apply_rs ? reinterpret_cast<device const float*>(desc->row_scale_va) : nullptr;
    device const uint32_t* x_u32_base = reinterpret_cast<device const uint32_t*>(a.x_i8_va);
    device const float* x_scs = reinterpret_cast<device const float*>(a.x_sc_va);

    const uint64_t row_base = uint64_t(rt) * 64ull * n_kt + uint64_t(4u * r_loc) * n_kt;
    device const uint32_t* p0 = codes + row_base + uint64_t(0u) * n_kt;
    device const uint32_t* p1 = codes + row_base + uint64_t(1u) * n_kt;
    device const uint32_t* p2 = codes + row_base + uint64_t(2u) * n_kt;
    device const uint32_t* p3 = codes + row_base + uint64_t(3u) * n_kt;

    uint32_t x_k_offs[8];
    uint32_t x_rows[8];
    for (uint32_t m = 0u; m < m_cnt; ++m) {
        const uint32_t xr = (a.x_src_div > 1u) ? (m / a.x_src_div) : (m * groups + g);
        x_rows[m] = xr;
        x_k_offs[m] = xr * k_u32;
    }

    float acc[8] = { 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f };
    if (((n_kt & 3u) == 0u) && ((reinterpret_cast<uint64_t>(codes) & 15ull) == 0ull)) {
        const uint32_t n_kt4 = n_kt >> 2;
        device const uint4* q0_4 = reinterpret_cast<device const uint4*>(p0);
        device const uint4* q1_4 = reinterpret_cast<device const uint4*>(p1);
        device const uint4* q2_4 = reinterpret_cast<device const uint4*>(p2);
        device const uint4* q3_4 = reinterpret_cast<device const uint4*>(p3);
        for (uint32_t k4 = lane; k4 < n_kt4; k4 += 32u) {
            const uint4 wv0 = q0_4[k4];
            const uint4 wv1 = q1_4[k4];
            const uint4 wv2 = q2_4[k4];
            const uint4 wv3 = q3_4[k4];
            const uint32_t kt0 = k4 * 4u;
            for (uint32_t m = 0u; m < m_cnt; ++m) {
                device const uint32_t* xu = x_u32_base + x_k_offs[m];
                const uint4 x0 = *reinterpret_cast<device const uint4*>(xu + (kt0 + 0u) * 4u);
                const uint4 x1 = *reinterpret_cast<device const uint4*>(xu + (kt0 + 1u) * 4u);
                const uint4 x2 = *reinterpret_cast<device const uint4*>(xu + (kt0 + 2u) * 4u);
                const uint4 x3 = *reinterpret_cast<device const uint4*>(xu + (kt0 + 3u) * 4u);
                acc[m] += dot(float4(as_type<char4>(wv0.x)), float4(as_type<char4>(x0.x)))
                        + dot(float4(as_type<char4>(wv1.x)), float4(as_type<char4>(x0.y)))
                        + dot(float4(as_type<char4>(wv2.x)), float4(as_type<char4>(x0.z)))
                        + dot(float4(as_type<char4>(wv3.x)), float4(as_type<char4>(x0.w)))
                        + dot(float4(as_type<char4>(wv0.y)), float4(as_type<char4>(x1.x)))
                        + dot(float4(as_type<char4>(wv1.y)), float4(as_type<char4>(x1.y)))
                        + dot(float4(as_type<char4>(wv2.y)), float4(as_type<char4>(x1.z)))
                        + dot(float4(as_type<char4>(wv3.y)), float4(as_type<char4>(x1.w)))
                        + dot(float4(as_type<char4>(wv0.z)), float4(as_type<char4>(x2.x)))
                        + dot(float4(as_type<char4>(wv1.z)), float4(as_type<char4>(x2.y)))
                        + dot(float4(as_type<char4>(wv2.z)), float4(as_type<char4>(x2.z)))
                        + dot(float4(as_type<char4>(wv3.z)), float4(as_type<char4>(x2.w)))
                        + dot(float4(as_type<char4>(wv0.w)), float4(as_type<char4>(x3.x)))
                        + dot(float4(as_type<char4>(wv1.w)), float4(as_type<char4>(x3.y)))
                        + dot(float4(as_type<char4>(wv2.w)), float4(as_type<char4>(x3.z)))
                        + dot(float4(as_type<char4>(wv3.w)), float4(as_type<char4>(x3.w)));
            }
        }
    } else {
        for (uint32_t kt = lane; kt < n_kt; kt += 32u) {
            const uint32_t w0 = p0[kt], w1 = p1[kt], w2 = p2[kt], w3 = p3[kt];
            for (uint32_t m = 0u; m < m_cnt; ++m) {
                const uint4 xv = *reinterpret_cast<device const uint4*>(x_u32_base + x_k_offs[m] + kt * 4u);
                acc[m] += dot(float4(as_type<char4>(w0)), float4(as_type<char4>(xv.x)))
                        + dot(float4(as_type<char4>(w1)), float4(as_type<char4>(xv.y)))
                        + dot(float4(as_type<char4>(w2)), float4(as_type<char4>(xv.z)))
                        + dot(float4(as_type<char4>(w3)), float4(as_type<char4>(xv.w)));
            }
        }
    }

    const float rs = apply_rs ? rs_ptr[out_r] : 1.0f;
    for (uint32_t m = 0u; m < m_cnt; ++m) {
        const float sum = simd_sum(acc[m]);
        if (lane == 0u) {
            const float y = sum * (x_scs[x_rows[m]] * rs);
            const uint64_t out_idx = uint64_t(m * groups + g) * a.out_stride + out_r;
            if (a.out_f32 != 0u) reinterpret_cast<device float*>(a.out_va)[out_idx] = y;
            else reinterpret_cast<device uint16_t*>(a.out_va)[out_idx] = hix2_f2h_bits(y);
        }
    }
}

// 4-wave (128 threads) bucketed SoA Shuffle + FP16-dot MoE GEMV for m=2..8 with cnt<=2 fast register-lean path.
// Grid: (ceil(R/16), max_active_u, 1), Block: (128, 1, 1) -> 4 waves.
kernel void hix2_v6_moe_bucketed_soa_h4_w4(
    constant Hix2V6BucketGemvArgs& a [[buffer(0)]],
    uint3 gid [[threadgroup_position_in_grid]],
    uint3 lid [[thread_position_in_threadgroup]]) {
    const uint32_t rt = gid.x;
    const uint32_t u = gid.y;
    if (u >= a.max_active_u) return;

    device const uint32_t* act_offs = reinterpret_cast<device const uint32_t*>(a.active_offs_va);
    const uint32_t start = act_offs[u * 2u + 0u];
    const uint32_t cnt = act_offs[u * 2u + 1u];
    if (cnt == 0u) return;

    const uint32_t eid = reinterpret_cast<device const uint32_t*>(a.active_eids_va)[u] % a.expert_mod;
    device const Hix2Hi2V6Desc* desc = &reinterpret_cast<device const Hix2Hi2V6Desc*>(a.desc_va)[eid];
    const uint32_t R = desc->r_total;
    const uint32_t K = desc->k_cols;
    if (rt * 16u >= R) return;

    const uint32_t tid = lid.x;
    const uint32_t wave = tid >> 5;
    const uint32_t lane = tid & 31u;
    const uint32_t row_in_tile = lane >> 1;
    const uint32_t half_in_row = lane & 1u;

    const bool is_soa = (desc->flags & HIX2_HI2V6_FLAG_SOA) != 0u;
    const bool apply_rs = (desc->flags & HIX2_HI2V6_FLAG_APPLY_RS) != 0u;
    const bool has_blk = (desc->blk_scale_va != 0ull) && (desc->blk_k > 0u);
    const bool no_cb3 = (desc->flags & HIX2_HI2V6_FLAG_HAS_CB3) == 0u;
    const uint32_t n_kt = K >> 4;
    const int ucid = desc->uniform_cid;
    const uint32_t slot = (ucid >= 0 && ucid < 39) ? static_cast<uint32_t>(kHix2V6Dsv41Slot[ucid]) : 255u;
    const bool fast_shfl = is_soa && !has_blk && no_cb3 && (desc->n_words <= 32u) && (slot < 8u);

    device const uint32_t* codes = reinterpret_cast<device const uint32_t*>(desc->codes_va);
    device const float* rs_ptr = apply_rs ? reinterpret_cast<device const float*>(desc->row_scale_va) : nullptr;
    device const uint32_t* sorted_pairs = reinterpret_cast<device const uint32_t*>(a.sorted_pairs_va);
    device const uint32_t* x_u32_base = reinterpret_cast<device const uint32_t*>(a.x_i8_va);
    device const float* x_scs = reinterpret_cast<device const float*>(a.x_sc_va);
    const uint32_t k_u32 = K >> 2;

    threadgroup float s_acc[4][16];
    if (fast_shfl && cnt <= 2u) {
        const uint32_t nw = desc->n_words;
        const uint64_t w_lane_base = (uint64_t(rt) * nw + lane) * n_kt;
        const bool base_aligned = ((n_kt & 3u) == 0u) && ((reinterpret_cast<uint64_t>(codes) & 15ull) == 0ull);
        const uint32_t pk = kHix2V6Dsv41LaneLut[slot][lane];
        const uint32_t idx_a = pk & 0x1Fu, idx_b = (pk >> 5) & 0x1Fu;
        const uint32_t sh0 = (pk >> 10) & 0x3Fu, sh1 = (pk >> 16) & 0x3Fu;
        const uint32_t idx_f = (pk >> 22) & 0x1Fu, fsb = (pk >> 27) & 0x7u;
        const bool has_f = (pk & (1u << 30)) != 0u, is_p3 = (pk & (1u << 31)) != 0u;
        const bool ge32_0 = (sh0 >= 32u), ge32_1 = (sh1 >= 32u);
        const uint32_t rsh0 = ge32_0 ? (sh0 - 32u) : sh0, lsh0 = 32u - rsh0;
        const uint32_t rsh1 = ge32_1 ? (sh1 - 32u) : sh1, lsh1 = 32u - rsh1;
        const uint32_t h = lane & 1u;
        const uint32_t k0 = kHix2V6U24K0[h ? 2u : 0u], k1 = kHix2V6U24K0[h ? 3u : 1u];
        const uint32_t dl = static_cast<uint32_t>(kHix2V6Dsv41Delta[slot]);
        const uint32_t dl2 = 2u * dl, bias_c = 0x80808080u - dl * 0x01010101u;

        const bool c2 = (cnt == 2u);
        const uint32_t pid0 = sorted_pairs[start + 0u];
        const uint32_t pid1 = c2 ? sorted_pairs[start + 1u] : pid0;
        const uint32_t xr0 = (a.x_src_div > 1u) ? (pid0 / a.x_src_div) : pid0;
        const uint32_t xr1 = (a.x_src_div > 1u) ? (pid1 / a.x_src_div) : pid1;
        const uint32_t x_off0 = xr0 * k_u32;
        const uint32_t x_off1 = xr1 * k_u32;
        float f0 = 0.0f, f1 = 0.0f;
        if (!is_p3) {
            for (uint32_t kt0 = wave * 4u; kt0 < n_kt; kt0 += 16u) {
                if (base_aligned && (kt0 + 4u <= n_kt)) {
                    const uint4 w4 = (lane < nw) ? *reinterpret_cast<device const uint4*>(codes + w_lane_base + kt0) : uint4(0u);
                    #pragma unroll
                    for (uint32_t t = 0u; t < 4u; ++t) {
                        const uint32_t wt = (t == 0u) ? w4.x : (t == 1u) ? w4.y : (t == 2u) ? w4.z : w4.w;
                        const uint32_t wa = simd_shuffle(wt, static_cast<ushort>(idx_a));
                        const uint32_t wb = simd_shuffle(wt, static_cast<ushort>(idx_b));
                        const uint32_t wf = has_f ? simd_shuffle(wt, static_cast<ushort>(idx_f)) : 0u;
                        const uint32_t x0 = (ge32_0 ? (wa >> rsh0) : ((wa << lsh0) | (wb >> rsh0))) & 0xFFFFFFu;
                        const uint32_t x1 = (ge32_1 ? (wa >> rsh1) : ((wa << lsh1) | (wb >> rsh1))) & 0xFFFFFFu;
                        const uint32_t q0 = hix2_v6_decode_tri_f1_fast(x0, has_f ? ((wf >> fsb) & 0x01010101u) : 0u, k0, dl2, bias_c);
                        const uint32_t q1 = hix2_v6_decode_tri_f1_fast(x1, has_f ? ((wf >> (fsb + 1u)) & 0x01010101u) : 0u, k1, dl2, bias_c);
                        const float4 qf0 = float4(as_type<char4>(q0)), qf1 = float4(as_type<char4>(q1));
                        const uint32_t x_off = (kt0 + t) * 4u + half_in_row * 2u;
                        const uint2 xv0 = *reinterpret_cast<device const uint2*>(x_u32_base + x_off0 + x_off);
                        f0 += dot(qf0, float4(as_type<char4>(xv0.x))) + dot(qf1, float4(as_type<char4>(xv0.y)));
                        if (c2) {
                            const uint2 xv1 = *reinterpret_cast<device const uint2*>(x_u32_base + x_off1 + x_off);
                            f1 += dot(qf0, float4(as_type<char4>(xv1.x))) + dot(qf1, float4(as_type<char4>(xv1.y)));
                        }
                    }
                } else {
                    const uint32_t rem = min(4u, n_kt - kt0);
                    for (uint32_t t = 0u; t < rem; ++t) {
                        const uint32_t kt = kt0 + t;
                        const uint32_t wt = (lane < nw) ? codes[w_lane_base + kt] : 0u;
                        const uint32_t wa = simd_shuffle(wt, static_cast<ushort>(idx_a));
                        const uint32_t wb = simd_shuffle(wt, static_cast<ushort>(idx_b));
                        const uint32_t wf = has_f ? simd_shuffle(wt, static_cast<ushort>(idx_f)) : 0u;
                        const uint32_t x0 = (ge32_0 ? (wa >> rsh0) : ((wa << lsh0) | (wb >> rsh0))) & 0xFFFFFFu;
                        const uint32_t x1 = (ge32_1 ? (wa >> rsh1) : ((wa << lsh1) | (wb >> rsh1))) & 0xFFFFFFu;
                        const uint32_t q0 = hix2_v6_decode_tri_f1_fast(x0, has_f ? ((wf >> fsb) & 0x01010101u) : 0u, k0, dl2, bias_c);
                        const uint32_t q1 = hix2_v6_decode_tri_f1_fast(x1, has_f ? ((wf >> (fsb + 1u)) & 0x01010101u) : 0u, k1, dl2, bias_c);
                        const float4 qf0 = float4(as_type<char4>(q0)), qf1 = float4(as_type<char4>(q1));
                        const uint32_t x_off = kt * 4u + half_in_row * 2u;
                        const uint2 xv0 = *reinterpret_cast<device const uint2*>(x_u32_base + x_off0 + x_off);
                        f0 += dot(qf0, float4(as_type<char4>(xv0.x))) + dot(qf1, float4(as_type<char4>(xv0.y)));
                        if (c2) {
                            const uint2 xv1 = *reinterpret_cast<device const uint2*>(x_u32_base + x_off1 + x_off);
                            f1 += dot(qf0, float4(as_type<char4>(xv1.x))) + dot(qf1, float4(as_type<char4>(xv1.y)));
                        }
                    }
                }
            }
        } else {
            for (uint32_t kt0 = wave * 4u; kt0 < n_kt; kt0 += 16u) {
                if (base_aligned && (kt0 + 4u <= n_kt)) {
                    const uint4 w4 = (lane < nw) ? *reinterpret_cast<device const uint4*>(codes + w_lane_base + kt0) : uint4(0u);
                    #pragma unroll
                    for (uint32_t t = 0u; t < 4u; ++t) {
                        const uint32_t wt = (t == 0u) ? w4.x : (t == 1u) ? w4.y : (t == 2u) ? w4.z : w4.w;
                        const uint32_t wa = simd_shuffle(wt, static_cast<ushort>(idx_a));
                        const uint32_t wb = simd_shuffle(wt, static_cast<ushort>(idx_b));
                        const uint32_t wf = simd_shuffle(wt, static_cast<ushort>(idx_f));
                        const uint32_t x0 = (ge32_0 ? (wa >> rsh0) : ((wa << lsh0) | (wb >> rsh0))) & 0xFFFFFFu;
                        const uint32_t x1 = (ge32_1 ? (wa >> rsh1) : ((wa << lsh1) | (wb >> rsh1))) & 0xFFFFFFu;
                        const uint32_t q0 = hix2_v6_decode_p3_f1_fast(x0, (wf >> fsb) & 0x01010101u, k0, dl);
                        const uint32_t q1 = hix2_v6_decode_p3_f1_fast(x1, (wf >> (fsb + 1u)) & 0x01010101u, k1, dl);
                        const float4 qf0 = float4(as_type<char4>(q0)), qf1 = float4(as_type<char4>(q1));
                        const uint32_t x_off = (kt0 + t) * 4u + half_in_row * 2u;
                        const uint2 xv0 = *reinterpret_cast<device const uint2*>(x_u32_base + x_off0 + x_off);
                        f0 += dot(qf0, float4(as_type<char4>(xv0.x))) + dot(qf1, float4(as_type<char4>(xv0.y)));
                        if (c2) {
                            const uint2 xv1 = *reinterpret_cast<device const uint2*>(x_u32_base + x_off1 + x_off);
                            f1 += dot(qf0, float4(as_type<char4>(xv1.x))) + dot(qf1, float4(as_type<char4>(xv1.y)));
                        }
                    }
                } else {
                    const uint32_t rem = min(4u, n_kt - kt0);
                    for (uint32_t t = 0u; t < rem; ++t) {
                        const uint32_t kt = kt0 + t;
                        const uint32_t wt = (lane < nw) ? codes[w_lane_base + kt] : 0u;
                        const uint32_t wa = simd_shuffle(wt, static_cast<ushort>(idx_a));
                        const uint32_t wb = simd_shuffle(wt, static_cast<ushort>(idx_b));
                        const uint32_t wf = simd_shuffle(wt, static_cast<ushort>(idx_f));
                        const uint32_t x0 = (ge32_0 ? (wa >> rsh0) : ((wa << lsh0) | (wb >> rsh0))) & 0xFFFFFFu;
                        const uint32_t x1 = (ge32_1 ? (wa >> rsh1) : ((wa << lsh1) | (wb >> rsh1))) & 0xFFFFFFu;
                        const uint32_t q0 = hix2_v6_decode_p3_f1_fast(x0, (wf >> fsb) & 0x01010101u, k0, dl);
                        const uint32_t q1 = hix2_v6_decode_p3_f1_fast(x1, (wf >> (fsb + 1u)) & 0x01010101u, k1, dl);
                        const float4 qf0 = float4(as_type<char4>(q0)), qf1 = float4(as_type<char4>(q1));
                        const uint32_t x_off = kt * 4u + half_in_row * 2u;
                        const uint2 xv0 = *reinterpret_cast<device const uint2*>(x_u32_base + x_off0 + x_off);
                        f0 += dot(qf0, float4(as_type<char4>(xv0.x))) + dot(qf1, float4(as_type<char4>(xv0.y)));
                        if (c2) {
                            const uint2 xv1 = *reinterpret_cast<device const uint2*>(x_u32_base + x_off1 + x_off);
                            f1 += dot(qf0, float4(as_type<char4>(xv1.x))) + dot(qf1, float4(as_type<char4>(xv1.y)));
                        }
                    }
                }
            }
        }
        const float p0 = f0 + simd_shuffle_xor(f0, 1u);
        if (half_in_row == 0u) s_acc[wave][row_in_tile] = p0;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (tid < 16u) {
            const uint32_t out_r = rt * 16u + tid;
            if (out_r < R) {
                const float rs = apply_rs ? rs_ptr[out_r] : 1.0f;
                const float sum = s_acc[0][tid] + s_acc[1][tid] + s_acc[2][tid] + s_acc[3][tid];
                const float y = sum * x_scs[xr0] * rs;
                const uint64_t out_idx = uint64_t(pid0) * a.out_stride + out_r;
                if (a.out_f32 != 0u) reinterpret_cast<device float*>(a.out_va)[out_idx] = y;
                else reinterpret_cast<device uint16_t*>(a.out_va)[out_idx] = hix2_f2h_bits(y);
            }
        }
        if (c2) {
            threadgroup_barrier(mem_flags::mem_threadgroup);
            const float p1 = f1 + simd_shuffle_xor(f1, 1u);
            if (half_in_row == 0u) s_acc[wave][row_in_tile] = p1;
            threadgroup_barrier(mem_flags::mem_threadgroup);
            if (tid < 16u) {
                const uint32_t out_r = rt * 16u + tid;
                if (out_r < R) {
                    const float rs = apply_rs ? rs_ptr[out_r] : 1.0f;
                    const float sum = s_acc[0][tid] + s_acc[1][tid] + s_acc[2][tid] + s_acc[3][tid];
                    const float y = sum * x_scs[xr1] * rs;
                    const uint64_t out_idx = uint64_t(pid1) * a.out_stride + out_r;
                    if (a.out_f32 != 0u) reinterpret_cast<device float*>(a.out_va)[out_idx] = y;
                    else reinterpret_cast<device uint16_t*>(a.out_va)[out_idx] = hix2_f2h_bits(y);
                }
            }
        }
        return;
    }

    threadgroup uint8_t s_p3[128];
    if (!fast_shfl) {
        hix2_v6_init_p3_lds(tid, s_p3);
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    for (uint32_t b0 = 0u; b0 < cnt; b0 += 8u) {
        const uint32_t batch_cnt = min(8u, cnt - b0);
        uint32_t x_k_offs[8];
        for (uint32_t m = 0u; m < batch_cnt; ++m) {
            const uint32_t pair_idx = sorted_pairs[start + b0 + m];
            const uint32_t xr = (a.x_src_div > 1u) ? (pair_idx / a.x_src_div) : pair_idx;
            x_k_offs[m] = xr * k_u32;
        }
        float f_acc[8] = { 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f };
        if (fast_shfl) {
            const uint32_t nw = desc->n_words;
            const uint64_t w_lane_base = (uint64_t(rt) * nw + lane) * n_kt;
            const bool base_aligned = ((n_kt & 3u) == 0u) && ((reinterpret_cast<uint64_t>(codes) & 15ull) == 0ull);
            const uint32_t pk = kHix2V6Dsv41LaneLut[slot][lane];
            const uint32_t idx_a = pk & 0x1Fu, idx_b = (pk >> 5) & 0x1Fu;
            const uint32_t sh0 = (pk >> 10) & 0x3Fu, sh1 = (pk >> 16) & 0x3Fu;
            const uint32_t idx_f = (pk >> 22) & 0x1Fu, fsb = (pk >> 27) & 0x7u;
            const bool has_f = (pk & (1u << 30)) != 0u, is_p3 = (pk & (1u << 31)) != 0u;
            const bool ge32_0 = (sh0 >= 32u), ge32_1 = (sh1 >= 32u);
            const uint32_t rsh0 = ge32_0 ? (sh0 - 32u) : sh0, lsh0 = 32u - rsh0;
            const uint32_t rsh1 = ge32_1 ? (sh1 - 32u) : sh1, lsh1 = 32u - rsh1;
            const uint32_t h = lane & 1u;
            const uint32_t k0 = kHix2V6U24K0[h ? 2u : 0u], k1 = kHix2V6U24K0[h ? 3u : 1u];
            const uint32_t dl = static_cast<uint32_t>(kHix2V6Dsv41Delta[slot]);
            for (uint32_t kt0 = wave * 4u; kt0 < n_kt; kt0 += 16u) {
                if (base_aligned && (kt0 + 4u <= n_kt)) {
                    const uint4 w4 = (lane < nw) ? *reinterpret_cast<device const uint4*>(codes + w_lane_base + kt0) : uint4(0u);
                    #pragma unroll
                    for (uint32_t t = 0u; t < 4u; ++t) {
                        const uint32_t wt = (t == 0u) ? w4.x : (t == 1u) ? w4.y : (t == 2u) ? w4.z : w4.w;
                        const uint2 q = hix2_v6_soa_decode_q01(wt, idx_a, idx_b, idx_f, ge32_0, rsh0, lsh0, ge32_1, rsh1, lsh1, fsb, k0, k1, dl, has_f, is_p3);
                        const float4 qh0 = float4(as_type<char4>(q.x)), qh1 = float4(as_type<char4>(q.y));
                        const uint32_t x_off = (kt0 + t) * 4u + half_in_row * 2u;
                        for (uint32_t m = 0u; m < batch_cnt; ++m) {
                            const uint2 xv = *reinterpret_cast<device const uint2*>(x_u32_base + x_k_offs[m] + x_off);
                            f_acc[m] += dot(qh0, float4(as_type<char4>(xv.x))) + dot(qh1, float4(as_type<char4>(xv.y)));
                        }
                    }
                } else {
                    const uint32_t rem = min(4u, n_kt - kt0);
                    for (uint32_t t = 0u; t < rem; ++t) {
                        const uint32_t kt = kt0 + t;
                        const uint32_t wt = (lane < nw) ? codes[w_lane_base + kt] : 0u;
                        const uint2 q = hix2_v6_soa_decode_q01(wt, idx_a, idx_b, idx_f, ge32_0, rsh0, lsh0, ge32_1, rsh1, lsh1, fsb, k0, k1, dl, has_f, is_p3);
                        const float4 qh0 = float4(as_type<char4>(q.x)), qh1 = float4(as_type<char4>(q.y));
                        const uint32_t x_off = kt * 4u + half_in_row * 2u;
                        for (uint32_t m = 0u; m < batch_cnt; ++m) {
                            const uint2 xv = *reinterpret_cast<device const uint2*>(x_u32_base + x_k_offs[m] + x_off);
                            f_acc[m] += dot(qh0, float4(as_type<char4>(xv.x))) + dot(qh1, float4(as_type<char4>(xv.y)));
                        }
                    }
                }
            }
        } else {
            device const uint32_t* tile_off = reinterpret_cast<device const uint32_t*>(desc->tile_off_va);
            device const uint8_t* tile_cid = reinterpret_cast<device const uint8_t*>(desc->tile_cid_va);
            device const uint16_t* blk_sc = reinterpret_cast<device const uint16_t*>(desc->blk_scale_va);
            const uint32_t tiles_per_blk = has_blk ? (desc->blk_k >> 4) : 0u;
            const uint32_t n_blk = has_blk ? (K / desc->blk_k) : 0u;
            const uint32_t r_abs = rt * 16u + row_in_tile;
            for (uint32_t kt = wave; kt < n_kt; kt += 4u) {
                const uint32_t tile_idx = rt * n_kt + kt;
                const int cid = is_soa ? ucid : static_cast<int>(tile_cid[tile_idx]);
                device const uint32_t* tile_ptr = is_soa
                    ? (codes + (uint64_t(rt) * desc->n_words) * n_kt + kt)
                    : (codes + tile_off[tile_idx]);
                const uint64_t stride = is_soa ? uint64_t(n_kt) : 1ull;
                uint32_t q0 = 0u, q1 = 0u;
                hix2_v6_decode_tile_dsv41_w32_lds(tile_ptr, stride, cid, lane, s_p3, q0, q1);
                const float bs = (has_blk && r_abs < R) ? hix2_h_bits2f(blk_sc[uint64_t(r_abs) * n_blk + (kt / tiles_per_blk)]) : 1.0f;
                const uint32_t x_off = kt * 4u + half_in_row * 2u;
                for (uint32_t m = 0u; m < batch_cnt; ++m) {
                    const uint2 xv = *reinterpret_cast<device const uint2*>(x_u32_base + x_k_offs[m] + x_off);
                    int32_t d = hix2_dot_i8x4_s16(q0, xv.x, 0);
                    d = hix2_dot_i8x4_s16(q1, xv.y, d);
                    f_acc[m] = fma(float(d), bs, f_acc[m]);
                }
            }
        }
        for (uint32_t m = 0u; m < batch_cnt; ++m) {
            const float pair_sum = f_acc[m] + simd_shuffle_xor(f_acc[m], 1u);
            if (half_in_row == 0u) s_acc[wave][row_in_tile] = pair_sum;
            threadgroup_barrier(mem_flags::mem_threadgroup);
            if (tid < 16u) {
                const uint32_t out_r = rt * 16u + tid;
                if (out_r < R) {
                    const float rs = apply_rs ? rs_ptr[out_r] : 1.0f;
                    const float sum = s_acc[0][tid] + s_acc[1][tid] + s_acc[2][tid] + s_acc[3][tid];
                    const uint32_t pid = sorted_pairs[start + b0 + m];
                    const uint32_t xr = (a.x_src_div > 1u) ? (pid / a.x_src_div) : pid;
                    const float y = sum * x_scs[xr] * rs;
                    const uint64_t out_idx = uint64_t(pid) * a.out_stride + out_r;
                    if (a.out_f32 != 0u) reinterpret_cast<device float*>(a.out_va)[out_idx] = y;
                    else reinterpret_cast<device uint16_t*>(a.out_va)[out_idx] = hix2_f2h_bits(y);
                }
            }
            if ((m + 1u < batch_cnt) || (b0 + 8u < cnt)) threadgroup_barrier(mem_flags::mem_threadgroup);
        }
    }
}

// 4-wave (128 threads) fused W13 + clamped SwiGLU MoE SoA kernel with sequential w1/w3 decode in cnt<=2 path.
// Grid: (ceil(R/16), max_active_u, 1), Block: (128, 1, 1) -> 4 waves.
kernel void hix2_v6_moe_bucketed_w13_soa_h4_opt(
    constant Hix2V6MoeW13Args& a [[buffer(0)]],
    uint3 gid [[threadgroup_position_in_grid]],
    uint3 lid [[thread_position_in_threadgroup]]) {
    const uint32_t rt = gid.x;
    const uint32_t u = gid.y;
    if (u >= a.max_active_u) return;

    device const uint32_t* act_offs = reinterpret_cast<device const uint32_t*>(a.active_offs_va);
    const uint32_t start = act_offs[u * 2u + 0u];
    const uint32_t cnt = act_offs[u * 2u + 1u];
    if (cnt == 0u) return;

    const uint32_t eid = reinterpret_cast<device const uint32_t*>(a.active_eids_va)[u] % a.expert_mod;
    device const Hix2Hi2V6Desc* d1 = &reinterpret_cast<device const Hix2Hi2V6Desc*>(a.w1_desc_va)[eid];
    device const Hix2Hi2V6Desc* d3 = &reinterpret_cast<device const Hix2Hi2V6Desc*>(a.w3_desc_va)[eid];
    const uint32_t R = d1->r_total;
    const uint32_t K = d1->k_cols;
    if (rt * 16u >= R) return;

    const uint32_t tid = lid.x;
    const uint32_t wave = tid >> 5;
    const uint32_t lane = tid & 31u;
    const uint32_t row_in_tile = lane >> 1;
    const uint32_t half_in_row = lane & 1u;

    const bool is_soa1 = (d1->flags & HIX2_HI2V6_FLAG_SOA) != 0u;
    const bool apply_rs1 = (d1->flags & HIX2_HI2V6_FLAG_APPLY_RS) != 0u;
    const bool has_blk1 = (d1->blk_scale_va != 0ull) && (d1->blk_k > 0u);
    const bool no_cb3_1 = (d1->flags & HIX2_HI2V6_FLAG_HAS_CB3) == 0u;

    const bool is_soa3 = (d3->flags & HIX2_HI2V6_FLAG_SOA) != 0u;
    const bool apply_rs3 = (d3->flags & HIX2_HI2V6_FLAG_APPLY_RS) != 0u;
    const bool has_blk3 = (d3->blk_scale_va != 0ull) && (d3->blk_k > 0u);
    const bool no_cb3_3 = (d3->flags & HIX2_HI2V6_FLAG_HAS_CB3) == 0u;

    const uint32_t n_kt = K >> 4;
    const int ucid1 = d1->uniform_cid, ucid3 = d3->uniform_cid;
    const uint32_t slot1 = (ucid1 >= 0 && ucid1 < 39) ? static_cast<uint32_t>(kHix2V6Dsv41Slot[ucid1]) : 255u;
    const uint32_t slot3 = (ucid3 >= 0 && ucid3 < 39) ? static_cast<uint32_t>(kHix2V6Dsv41Slot[ucid3]) : 255u;
    const bool fast_shfl = is_soa1 && is_soa3 && !has_blk1 && !has_blk3 && no_cb3_1 && no_cb3_3 &&
        (d1->n_words <= 32u) && (d3->n_words <= 32u) && (slot1 < 8u) && (slot3 < 8u);

    device const uint32_t* codes1 = reinterpret_cast<device const uint32_t*>(d1->codes_va);
    device const uint32_t* codes3 = reinterpret_cast<device const uint32_t*>(d3->codes_va);
    device const float* rs1_ptr = apply_rs1 ? reinterpret_cast<device const float*>(d1->row_scale_va) : nullptr;
    device const float* rs3_ptr = apply_rs3 ? reinterpret_cast<device const float*>(d3->row_scale_va) : nullptr;
    device const uint32_t* sorted_pairs = reinterpret_cast<device const uint32_t*>(a.sorted_pairs_va);
    device const uint32_t* x_u32_base = reinterpret_cast<device const uint32_t*>(a.x_i8_va);
    device const float* x_scs = reinterpret_cast<device const float*>(a.x_sc_va);
    const uint32_t k_u32 = K >> 2;

    threadgroup float s_acc1[4][16];
    threadgroup float s_acc3[4][16];
    if (fast_shfl && cnt <= 2u) {
        const uint32_t nw1 = d1->n_words, nw3 = d3->n_words;
        const uint64_t w1_base = (uint64_t(rt) * nw1 + lane) * n_kt;
        const uint64_t w3_base = (uint64_t(rt) * nw3 + lane) * n_kt;
        const bool u4_ok = ((n_kt & 3u) == 0u) &&
            ((reinterpret_cast<uint64_t>(codes1) & 15ull) == 0ull) &&
            ((reinterpret_cast<uint64_t>(codes3) & 15ull) == 0ull);
        const uint32_t h = lane & 1u;
        const uint32_t k0 = kHix2V6U24K0[h ? 2u : 0u], k1 = kHix2V6U24K0[h ? 3u : 1u];

        const uint32_t pk1 = kHix2V6Dsv41LaneLut[slot1][lane];
        const uint32_t idx_a1 = pk1 & 0x1Fu, idx_b1 = (pk1 >> 5) & 0x1Fu;
        const uint32_t sh10 = (pk1 >> 10) & 0x3Fu, sh11 = (pk1 >> 16) & 0x3Fu;
        const uint32_t idx_f1 = (pk1 >> 22) & 0x1Fu, fsb1 = (pk1 >> 27) & 0x7u;
        const bool has_f1 = (pk1 & (1u << 30)) != 0u, is_p3_1 = (pk1 & (1u << 31)) != 0u;
        const bool ge32_10 = (sh10 >= 32u), ge32_11 = (sh11 >= 32u);
        const uint32_t rsh10 = ge32_10 ? (sh10 - 32u) : sh10, lsh10 = 32u - rsh10;
        const uint32_t rsh11 = ge32_11 ? (sh11 - 32u) : sh11, lsh11 = 32u - rsh11;
        const uint32_t dl1 = static_cast<uint32_t>(kHix2V6Dsv41Delta[slot1]);

        const uint32_t pk3 = kHix2V6Dsv41LaneLut[slot3][lane];
        const uint32_t idx_a3 = pk3 & 0x1Fu, idx_b3 = (pk3 >> 5) & 0x1Fu;
        const uint32_t sh30 = (pk3 >> 10) & 0x3Fu, sh31 = (pk3 >> 16) & 0x3Fu;
        const uint32_t idx_f3 = (pk3 >> 22) & 0x1Fu, fsb3 = (pk3 >> 27) & 0x7u;
        const bool has_f3 = (pk3 & (1u << 30)) != 0u, is_p3_3 = (pk3 & (1u << 31)) != 0u;
        const bool ge32_30 = (sh30 >= 32u), ge32_31 = (sh31 >= 32u);
        const uint32_t rsh30 = ge32_30 ? (sh30 - 32u) : sh30, lsh30 = 32u - rsh30;
        const uint32_t rsh31 = ge32_31 ? (sh31 - 32u) : sh31, lsh31 = 32u - rsh31;
        const uint32_t dl3 = static_cast<uint32_t>(kHix2V6Dsv41Delta[slot3]);

        const bool c2 = (cnt == 2u);
        const uint32_t pid0 = sorted_pairs[start + 0u];
        const uint32_t pid1 = c2 ? sorted_pairs[start + 1u] : pid0;
        const uint32_t xr0 = (a.x_src_div > 1u) ? (pid0 / a.x_src_div) : pid0;
        const uint32_t xr1 = (a.x_src_div > 1u) ? (pid1 / a.x_src_div) : pid1;
        const uint32_t x_off0 = xr0 * k_u32;
        const uint32_t x_off1 = xr1 * k_u32;
        float f1_0 = 0.0f, f1_1 = 0.0f, f3_0 = 0.0f, f3_1 = 0.0f;

        for (uint32_t kt0 = wave * 4u; kt0 < n_kt; kt0 += 16u) {
            if (u4_ok && (kt0 + 4u <= n_kt)) {
                const uint4 w4_1 = (lane < nw1) ? *reinterpret_cast<device const uint4*>(codes1 + w1_base + kt0) : uint4(0u);
                const uint4 w4_3 = (lane < nw3) ? *reinterpret_cast<device const uint4*>(codes3 + w3_base + kt0) : uint4(0u);
                #pragma unroll
                for (uint32_t t = 0u; t < 4u; ++t) {
                    const uint32_t x_off = (kt0 + t) * 4u + half_in_row * 2u;
                    const uint2 xv0 = *reinterpret_cast<device const uint2*>(x_u32_base + x_off0 + x_off);
                    const uint2 xv1 = c2 ? *reinterpret_cast<device const uint2*>(x_u32_base + x_off1 + x_off) : uint2(0u);
                    const float4 xf00 = float4(as_type<char4>(xv0.x)), xf01 = float4(as_type<char4>(xv0.y));
                    const float4 xf10 = float4(as_type<char4>(xv1.x)), xf11 = float4(as_type<char4>(xv1.y));
                    {
                        const uint32_t wt1 = (t == 0u) ? w4_1.x : (t == 1u) ? w4_1.y : (t == 2u) ? w4_1.z : w4_1.w;
                        const uint2 q1 = hix2_v6_soa_decode_q01(wt1, idx_a1, idx_b1, idx_f1, ge32_10, rsh10, lsh10, ge32_11, rsh11, lsh11, fsb1, k0, k1, dl1, has_f1, is_p3_1);
                        const float4 q1f0 = float4(as_type<char4>(q1.x)), q1f1 = float4(as_type<char4>(q1.y));
                        f1_0 += dot(q1f0, xf00) + dot(q1f1, xf01);
                        if (c2) f1_1 += dot(q1f0, xf10) + dot(q1f1, xf11);
                    }
                    {
                        const uint32_t wt3 = (t == 0u) ? w4_3.x : (t == 1u) ? w4_3.y : (t == 2u) ? w4_3.z : w4_3.w;
                        const uint2 q3 = hix2_v6_soa_decode_q01(wt3, idx_a3, idx_b3, idx_f3, ge32_30, rsh30, lsh30, ge32_31, rsh31, lsh31, fsb3, k0, k1, dl3, has_f3, is_p3_3);
                        const float4 q3f0 = float4(as_type<char4>(q3.x)), q3f1 = float4(as_type<char4>(q3.y));
                        f3_0 += dot(q3f0, xf00) + dot(q3f1, xf01);
                        if (c2) f3_1 += dot(q3f0, xf10) + dot(q3f1, xf11);
                    }
                }
            } else {
                const uint32_t rem = min(4u, n_kt - kt0);
                for (uint32_t t = 0u; t < rem; ++t) {
                    const uint32_t kt = kt0 + t;
                    const uint32_t x_off = kt * 4u + half_in_row * 2u;
                    const uint2 xv0 = *reinterpret_cast<device const uint2*>(x_u32_base + x_off0 + x_off);
                    const uint2 xv1 = c2 ? *reinterpret_cast<device const uint2*>(x_u32_base + x_off1 + x_off) : uint2(0u);
                    const float4 xf00 = float4(as_type<char4>(xv0.x)), xf01 = float4(as_type<char4>(xv0.y));
                    const float4 xf10 = float4(as_type<char4>(xv1.x)), xf11 = float4(as_type<char4>(xv1.y));
                    {
                        const uint32_t wt1 = (lane < nw1) ? codes1[w1_base + kt] : 0u;
                        const uint2 q1 = hix2_v6_soa_decode_q01(wt1, idx_a1, idx_b1, idx_f1, ge32_10, rsh10, lsh10, ge32_11, rsh11, lsh11, fsb1, k0, k1, dl1, has_f1, is_p3_1);
                        const float4 q1f0 = float4(as_type<char4>(q1.x)), q1f1 = float4(as_type<char4>(q1.y));
                        f1_0 += dot(q1f0, xf00) + dot(q1f1, xf01);
                        if (c2) f1_1 += dot(q1f0, xf10) + dot(q1f1, xf11);
                    }
                    {
                        const uint32_t wt3 = (lane < nw3) ? codes3[w3_base + kt] : 0u;
                        const uint2 q3 = hix2_v6_soa_decode_q01(wt3, idx_a3, idx_b3, idx_f3, ge32_30, rsh30, lsh30, ge32_31, rsh31, lsh31, fsb3, k0, k1, dl3, has_f3, is_p3_3);
                        const float4 q3f0 = float4(as_type<char4>(q3.x)), q3f1 = float4(as_type<char4>(q3.y));
                        f3_0 += dot(q3f0, xf00) + dot(q3f1, xf01);
                        if (c2) f3_1 += dot(q3f0, xf10) + dot(q3f1, xf11);
                    }
                }
            }
        }
        const float ps10 = f1_0 + simd_shuffle_xor(f1_0, 1u);
        const float ps30 = f3_0 + simd_shuffle_xor(f3_0, 1u);
        if (half_in_row == 0u) {
            s_acc1[wave][row_in_tile] = ps10;
            s_acc3[wave][row_in_tile] = ps30;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (tid < 16u) {
            const uint32_t out_r = rt * 16u + tid;
            if (out_r < R) {
                const float rs1 = apply_rs1 ? rs1_ptr[out_r] : 1.0f;
                const float rs3 = apply_rs3 ? rs3_ptr[out_r] : 1.0f;
                const float s1 = s_acc1[0][tid] + s_acc1[1][tid] + s_acc1[2][tid] + s_acc1[3][tid];
                const float s3 = s_acc3[0][tid] + s_acc3[1][tid] + s_acc3[2][tid] + s_acc3[3][tid];
                const float xsc = x_scs[xr0];
                float g = s1 * xsc * rs1;
                float u_val = s3 * xsc * rs3;
                if (a.swiglu_limit > 0.0f) {
                    g = min(g, a.swiglu_limit);
                    u_val = clamp(u_val, -a.swiglu_limit, a.swiglu_limit);
                }
                const float y = hix2_silu_f32(g) * u_val;
                const uint64_t out_idx = uint64_t(pid0) * a.out_stride + out_r;
                if (a.out_f32 != 0u) reinterpret_cast<device float*>(a.out_va)[out_idx] = y;
                else reinterpret_cast<device uint16_t*>(a.out_va)[out_idx] = hix2_f2h_bits(y);
            }
        }
        if (c2) {
            threadgroup_barrier(mem_flags::mem_threadgroup);
            const float ps11 = f1_1 + simd_shuffle_xor(f1_1, 1u);
            const float ps31 = f3_1 + simd_shuffle_xor(f3_1, 1u);
            if (half_in_row == 0u) {
                s_acc1[wave][row_in_tile] = ps11;
                s_acc3[wave][row_in_tile] = ps31;
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            if (tid < 16u) {
                const uint32_t out_r = rt * 16u + tid;
                if (out_r < R) {
                    const float rs1 = apply_rs1 ? rs1_ptr[out_r] : 1.0f;
                    const float rs3 = apply_rs3 ? rs3_ptr[out_r] : 1.0f;
                    const float s1 = s_acc1[0][tid] + s_acc1[1][tid] + s_acc1[2][tid] + s_acc1[3][tid];
                    const float s3 = s_acc3[0][tid] + s_acc3[1][tid] + s_acc3[2][tid] + s_acc3[3][tid];
                    const float xsc = x_scs[xr1];
                    float g = s1 * xsc * rs1;
                    float u_val = s3 * xsc * rs3;
                    if (a.swiglu_limit > 0.0f) {
                        g = min(g, a.swiglu_limit);
                        u_val = clamp(u_val, -a.swiglu_limit, a.swiglu_limit);
                    }
                    const float y = hix2_silu_f32(g) * u_val;
                    const uint64_t out_idx = uint64_t(pid1) * a.out_stride + out_r;
                    if (a.out_f32 != 0u) reinterpret_cast<device float*>(a.out_va)[out_idx] = y;
                    else reinterpret_cast<device uint16_t*>(a.out_va)[out_idx] = hix2_f2h_bits(y);
                }
            }
        }
        return;
    }

    threadgroup uint8_t s_p3[128];
    if (!fast_shfl) {
        hix2_v6_init_p3_lds(tid, s_p3);
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    for (uint32_t b0 = 0u; b0 < cnt; b0 += 8u) {
        const uint32_t batch_cnt = min(8u, cnt - b0);
        uint32_t x_k_offs[8];
        for (uint32_t m = 0u; m < batch_cnt; ++m) {
            const uint32_t pair_idx = sorted_pairs[start + b0 + m];
            const uint32_t xr = (a.x_src_div > 1u) ? (pair_idx / a.x_src_div) : pair_idx;
            x_k_offs[m] = xr * k_u32;
        }
        float f_acc1[8] = { 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f };
        float f_acc3[8] = { 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f };
        if (fast_shfl) {
            const uint32_t nw1 = d1->n_words, nw3 = d3->n_words;
            const uint64_t w1_base = (uint64_t(rt) * nw1 + lane) * n_kt;
            const uint64_t w3_base = (uint64_t(rt) * nw3 + lane) * n_kt;
            const bool u4_ok = ((n_kt & 3u) == 0u) &&
                ((reinterpret_cast<uint64_t>(codes1) & 15ull) == 0ull) &&
                ((reinterpret_cast<uint64_t>(codes3) & 15ull) == 0ull);
            const uint32_t h = lane & 1u;
            const uint32_t k0 = kHix2V6U24K0[h ? 2u : 0u], k1 = kHix2V6U24K0[h ? 3u : 1u];

            const uint32_t pk1 = kHix2V6Dsv41LaneLut[slot1][lane];
            const uint32_t idx_a1 = pk1 & 0x1Fu, idx_b1 = (pk1 >> 5) & 0x1Fu;
            const uint32_t sh10 = (pk1 >> 10) & 0x3Fu, sh11 = (pk1 >> 16) & 0x3Fu;
            const uint32_t idx_f1 = (pk1 >> 22) & 0x1Fu, fsb1 = (pk1 >> 27) & 0x7u;
            const bool has_f1 = (pk1 & (1u << 30)) != 0u, is_p3_1 = (pk1 & (1u << 31)) != 0u;
            const bool ge32_10 = (sh10 >= 32u), ge32_11 = (sh11 >= 32u);
            const uint32_t rsh10 = ge32_10 ? (sh10 - 32u) : sh10, lsh10 = 32u - rsh10;
            const uint32_t rsh11 = ge32_11 ? (sh11 - 32u) : sh11, lsh11 = 32u - rsh11;
            const uint32_t dl1 = static_cast<uint32_t>(kHix2V6Dsv41Delta[slot1]);

            const uint32_t pk3 = kHix2V6Dsv41LaneLut[slot3][lane];
            const uint32_t idx_a3 = pk3 & 0x1Fu, idx_b3 = (pk3 >> 5) & 0x1Fu;
            const uint32_t sh30 = (pk3 >> 10) & 0x3Fu, sh31 = (pk3 >> 16) & 0x3Fu;
            const uint32_t idx_f3 = (pk3 >> 22) & 0x1Fu, fsb3 = (pk3 >> 27) & 0x7u;
            const bool has_f3 = (pk3 & (1u << 30)) != 0u, is_p3_3 = (pk3 & (1u << 31)) != 0u;
            const bool ge32_30 = (sh30 >= 32u), ge32_31 = (sh31 >= 32u);
            const uint32_t rsh30 = ge32_30 ? (sh30 - 32u) : sh30, lsh30 = 32u - rsh30;
            const uint32_t rsh31 = ge32_31 ? (sh31 - 32u) : sh31, lsh31 = 32u - rsh31;
            const uint32_t dl3 = static_cast<uint32_t>(kHix2V6Dsv41Delta[slot3]);

            for (uint32_t kt0 = wave * 4u; kt0 < n_kt; kt0 += 16u) {
                if (u4_ok && (kt0 + 4u <= n_kt)) {
                    const uint4 w4_1 = (lane < nw1) ? *reinterpret_cast<device const uint4*>(codes1 + w1_base + kt0) : uint4(0u);
                    const uint4 w4_3 = (lane < nw3) ? *reinterpret_cast<device const uint4*>(codes3 + w3_base + kt0) : uint4(0u);
                    #pragma unroll
                    for (uint32_t t = 0u; t < 4u; ++t) {
                        const uint32_t wt1 = (t == 0u) ? w4_1.x : (t == 1u) ? w4_1.y : (t == 2u) ? w4_1.z : w4_1.w;
                        const uint32_t wt3 = (t == 0u) ? w4_3.x : (t == 1u) ? w4_3.y : (t == 2u) ? w4_3.z : w4_3.w;
                        const uint2 q1 = hix2_v6_soa_decode_q01(wt1, idx_a1, idx_b1, idx_f1, ge32_10, rsh10, lsh10, ge32_11, rsh11, lsh11, fsb1, k0, k1, dl1, has_f1, is_p3_1);
                        const uint2 q3 = hix2_v6_soa_decode_q01(wt3, idx_a3, idx_b3, idx_f3, ge32_30, rsh30, lsh30, ge32_31, rsh31, lsh31, fsb3, k0, k1, dl3, has_f3, is_p3_3);
                        const float4 q1f0 = float4(as_type<char4>(q1.x)), q1f1 = float4(as_type<char4>(q1.y));
                        const float4 q3f0 = float4(as_type<char4>(q3.x)), q3f1 = float4(as_type<char4>(q3.y));
                        const uint32_t x_off = (kt0 + t) * 4u + half_in_row * 2u;
                        for (uint32_t m = 0u; m < batch_cnt; ++m) {
                            const uint2 xv = *reinterpret_cast<device const uint2*>(x_u32_base + x_k_offs[m] + x_off);
                            const float4 xf0 = float4(as_type<char4>(xv.x)), xf1 = float4(as_type<char4>(xv.y));
                            f_acc1[m] += dot(q1f0, xf0) + dot(q1f1, xf1);
                            f_acc3[m] += dot(q3f0, xf0) + dot(q3f1, xf1);
                        }
                    }
                } else {
                    const uint32_t rem = min(4u, n_kt - kt0);
                    for (uint32_t t = 0u; t < rem; ++t) {
                        const uint32_t kt = kt0 + t;
                        const uint32_t wt1 = (lane < nw1) ? codes1[w1_base + kt] : 0u;
                        const uint32_t wt3 = (lane < nw3) ? codes3[w3_base + kt] : 0u;
                        const uint2 q1 = hix2_v6_soa_decode_q01(wt1, idx_a1, idx_b1, idx_f1, ge32_10, rsh10, lsh10, ge32_11, rsh11, lsh11, fsb1, k0, k1, dl1, has_f1, is_p3_1);
                        const uint2 q3 = hix2_v6_soa_decode_q01(wt3, idx_a3, idx_b3, idx_f3, ge32_30, rsh30, lsh30, ge32_31, rsh31, lsh31, fsb3, k0, k1, dl3, has_f3, is_p3_3);
                        const float4 q1f0 = float4(as_type<char4>(q1.x)), q1f1 = float4(as_type<char4>(q1.y));
                        const float4 q3f0 = float4(as_type<char4>(q3.x)), q3f1 = float4(as_type<char4>(q3.y));
                        const uint32_t x_off = kt * 4u + half_in_row * 2u;
                        for (uint32_t m = 0u; m < batch_cnt; ++m) {
                            const uint2 xv = *reinterpret_cast<device const uint2*>(x_u32_base + x_k_offs[m] + x_off);
                            const float4 xf0 = float4(as_type<char4>(xv.x)), xf1 = float4(as_type<char4>(xv.y));
                            f_acc1[m] += dot(q1f0, xf0) + dot(q1f1, xf1);
                            f_acc3[m] += dot(q3f0, xf0) + dot(q3f1, xf1);
                        }
                    }
                }
            }
        } else {
            device const uint32_t* to1 = reinterpret_cast<device const uint32_t*>(d1->tile_off_va);
            device const uint8_t* tc1 = reinterpret_cast<device const uint8_t*>(d1->tile_cid_va);
            device const uint16_t* bs1_ptr = reinterpret_cast<device const uint16_t*>(d1->blk_scale_va);
            const uint32_t tpb1 = has_blk1 ? (d1->blk_k >> 4) : 0u;
            const uint32_t nblk1 = has_blk1 ? (K / d1->blk_k) : 0u;

            device const uint32_t* to3 = reinterpret_cast<device const uint32_t*>(d3->tile_off_va);
            device const uint8_t* tc3 = reinterpret_cast<device const uint8_t*>(d3->tile_cid_va);
            device const uint16_t* bs3_ptr = reinterpret_cast<device const uint16_t*>(d3->blk_scale_va);
            const uint32_t tpb3 = has_blk3 ? (d3->blk_k >> 4) : 0u;
            const uint32_t nblk3 = has_blk3 ? (K / d3->blk_k) : 0u;

            const uint32_t r_abs = rt * 16u + row_in_tile;
            for (uint32_t kt = wave; kt < n_kt; kt += 4u) {
                const uint32_t tile_idx = rt * n_kt + kt;
                const int c1 = is_soa1 ? ucid1 : static_cast<int>(tc1[tile_idx]);
                device const uint32_t* tp1 = is_soa1 ? (codes1 + (uint64_t(rt) * d1->n_words) * n_kt + kt) : (codes1 + to1[tile_idx]);
                const uint64_t st1 = is_soa1 ? uint64_t(n_kt) : 1ull;
                uint32_t q10 = 0u, q11 = 0u;
                hix2_v6_decode_tile_dsv41_w32_lds(tp1, st1, c1, lane, s_p3, q10, q11);
                const float bs1 = (has_blk1 && r_abs < R) ? hix2_h_bits2f(bs1_ptr[uint64_t(r_abs) * nblk1 + (kt / tpb1)]) : 1.0f;

                const int c3 = is_soa3 ? ucid3 : static_cast<int>(tc3[tile_idx]);
                device const uint32_t* tp3 = is_soa3 ? (codes3 + (uint64_t(rt) * d3->n_words) * n_kt + kt) : (codes3 + to3[tile_idx]);
                const uint64_t st3 = is_soa3 ? uint64_t(n_kt) : 1ull;
                uint32_t q30 = 0u, q31 = 0u;
                hix2_v6_decode_tile_dsv41_w32_lds(tp3, st3, c3, lane, s_p3, q30, q31);
                const float bs3 = (has_blk3 && r_abs < R) ? hix2_h_bits2f(bs3_ptr[uint64_t(r_abs) * nblk3 + (kt / tpb3)]) : 1.0f;

                const uint32_t x_off = kt * 4u + half_in_row * 2u;
                for (uint32_t m = 0u; m < batch_cnt; ++m) {
                    const uint2 xv = *reinterpret_cast<device const uint2*>(x_u32_base + x_k_offs[m] + x_off);
                    int32_t g1 = hix2_dot_i8x4_s16(q10, xv.x, 0);
                    g1 = hix2_dot_i8x4_s16(q11, xv.y, g1);
                    int32_t g3 = hix2_dot_i8x4_s16(q30, xv.x, 0);
                    g3 = hix2_dot_i8x4_s16(q31, xv.y, g3);
                    f_acc1[m] = fma(float(g1), bs1, f_acc1[m]);
                    f_acc3[m] = fma(float(g3), bs3, f_acc3[m]);
                }
            }
        }
        for (uint32_t m = 0u; m < batch_cnt; ++m) {
            const float ps1 = f_acc1[m] + simd_shuffle_xor(f_acc1[m], 1u);
            const float ps3 = f_acc3[m] + simd_shuffle_xor(f_acc3[m], 1u);
            if (half_in_row == 0u) {
                s_acc1[wave][row_in_tile] = ps1;
                s_acc3[wave][row_in_tile] = ps3;
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            if (tid < 16u) {
                const uint32_t out_r = rt * 16u + tid;
                if (out_r < R) {
                    const float rs1 = apply_rs1 ? rs1_ptr[out_r] : 1.0f;
                    const float rs3 = apply_rs3 ? rs3_ptr[out_r] : 1.0f;
                    const float s1 = s_acc1[0][tid] + s_acc1[1][tid] + s_acc1[2][tid] + s_acc1[3][tid];
                    const float s3 = s_acc3[0][tid] + s_acc3[1][tid] + s_acc3[2][tid] + s_acc3[3][tid];
                    const uint32_t pid = sorted_pairs[start + b0 + m];
                    const uint32_t xr = (a.x_src_div > 1u) ? (pid / a.x_src_div) : pid;
                    const float xsc = x_scs[xr];
                    float g = s1 * xsc * rs1;
                    float u_val = s3 * xsc * rs3;
                    if (a.swiglu_limit > 0.0f) {
                        g = min(g, a.swiglu_limit);
                        u_val = clamp(u_val, -a.swiglu_limit, a.swiglu_limit);
                    }
                    const float y = hix2_silu_f32(g) * u_val;
                    const uint64_t out_idx = uint64_t(pid) * a.out_stride + out_r;
                    if (a.out_f32 != 0u) reinterpret_cast<device float*>(a.out_va)[out_idx] = y;
                    else reinterpret_cast<device uint16_t*>(a.out_va)[out_idx] = hix2_f2h_bits(y);
                }
            }
            if ((m + 1u < batch_cnt) || (b0 + 8u < cnt)) threadgroup_barrier(mem_flags::mem_threadgroup);
        }
    }
}

#if defined(__METAL_VERSION__) && (__METAL_VERSION__ >= 400) && defined(__HAVE_TENSOR__)
// INT8 NAX 16x64x64 plain8 (cid=23) GEMM for m<=16 (handles dense expert_mod=1 and grouped wo_a expert_mod>1).
// Grid: (ceil(R/64), 1, max(expert_mod, 1)), Block: (128, 1, 1)
kernel void hix2_v6_p8_nax_16x64(
    constant Hix2V5GemvA8Args& a [[buffer(0)]],
    uint3 gid [[threadgroup_position_in_grid]],
    uint3 lid [[thread_position_in_threadgroup]]) {
    const uint32_t n0 = gid.x * 64u;
    const uint32_t g = gid.z;
    const uint32_t groups = max(a.expert_mod, 1u);
    const uint32_t m_cnt = min(a.m_tokens, 16u);
    if (g >= groups || m_cnt == 0u || a.router_ids_va != 0ull) return;

    device const Hix2Hi2V6Desc* desc = &reinterpret_cast<device const Hix2Hi2V6Desc*>(a.desc_va)[g];
    const uint32_t R = desc->r_total;
    const uint32_t K = desc->k_cols;
    if (n0 >= R || (K & 63u) != 0u || (R & 15u) != 0u) return;

    const uint32_t tid = lid.x;
    const uint32_t n_kt = K >> 4;
    const uint32_t rt0 = n0 >> 4;
    const bool apply_rs = (desc->flags & HIX2_HI2V6_FLAG_APPLY_RS) != 0u;
    device const uint32_t* codes = reinterpret_cast<device const uint32_t*>(desc->codes_va);
    device const float* rs_ptr = apply_rs ? reinterpret_cast<device const float*>(desc->row_scale_va) : nullptr;
    device const int8_t* x_base = reinterpret_cast<device const int8_t*>(a.x_i8_va);
    device const float* x_scs = reinterpret_cast<device const float*>(a.x_sc_va);

    threadgroup union {
        struct {
            int8_t X[16][64];
            int8_t W[64][64];
        } ab;
        int32_t C[16][64];
    } s_mem;

    constexpr auto mm_desc = matmul2d_descriptor(
        16, 64, 64, false, true, false,
        matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<mm_desc, execution_simdgroups<4>> op;
    tensor<threadgroup int8_t, dextents<int32_t, 2>, tensor_inline> tA(&s_mem.ab.X[0][0], dextents<int32_t, 2>(64, 16));
    tensor<threadgroup int8_t, dextents<int32_t, 2>, tensor_inline> tB(&s_mem.ab.W[0][0], dextents<int32_t, 2>(64, 64));
    tensor<threadgroup int32_t, dextents<int32_t, 2>, tensor_inline> tC(&s_mem.C[0][0], dextents<int32_t, 2>(64, 16));
    auto cT = op.get_destination_cooperative_tensor<decltype(tA), decltype(tB), int32_t>();
    #pragma unroll
    for (uint16_t i = 0u; i < cT.get_capacity(); ++i) {
        if (cT.is_valid_element(i)) cT[i] = 0;
    }

    const bool w_u4 = ((reinterpret_cast<uint64_t>(codes) & 15ull) == 0ull);
    const uint32_t xr = tid >> 3;         // 0..15
    const uint32_t xc = (tid & 7u) * 8u;  // 0..56
    for (uint32_t kt0 = 0u; kt0 < n_kt; kt0 += 4u) {
        const uint32_t k_abs = kt0 * 16u + xc;
        uint2 xv = uint2(0u);
        if (xr < m_cnt) {
            const uint32_t xrow = (a.x_src_div > 1u) ? (xr / a.x_src_div) : (xr * groups + g);
            xv = *reinterpret_cast<device const uint2*>(x_base + uint64_t(xrow) * K + k_abs);
        }
        *reinterpret_cast<threadgroup uint2*>(&s_mem.ab.X[xr][xc]) = xv;

        #pragma unroll
        for (uint32_t pass = 0u; pass < 2u; ++pass) {
            const uint32_t idx = pass * 128u + tid;
            const uint32_t row = idx >> 2;
            const uint32_t sub = idx & 3u;
            const uint32_t gr = n0 + row;
            uint4 wv = uint4(0u);
            if (gr < R) {
                const uint32_t rt = rt0 + (row >> 4);
                const uint32_t r_loc = row & 15u;
                device const uint32_t* p = codes + (uint64_t(rt) * 64ull + 4u * r_loc + sub) * n_kt + kt0;
                if (w_u4) wv = *reinterpret_cast<device const uint4*>(p);
                else wv = uint4(p[0], p[1], p[2], p[3]);
            }
            threadgroup uint32_t* wp = reinterpret_cast<threadgroup uint32_t*>(&s_mem.ab.W[row][sub * 4u]);
            wp[0] = wv.x;
            wp[4] = wv.y;
            wp[8] = wv.z;
            wp[12] = wv.w;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        op.run(tA, tB, cT);
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    cT.store(tC);
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (uint32_t idx = tid; idx < m_cnt * 64u; idx += 128u) {
        const uint32_t m = idx >> 6;
        const uint32_t nc = idx & 63u;
        const uint32_t gr = n0 + nc;
        if (gr < R) {
            const uint32_t xrow = (a.x_src_div > 1u) ? (m / a.x_src_div) : (m * groups + g);
            const float rs = apply_rs ? rs_ptr[gr] : 1.0f;
            const float y = float(s_mem.C[m][nc]) * (x_scs[xrow] * rs);
            const uint64_t out_idx = uint64_t(m * groups + g) * a.out_stride + gr;
            if (a.out_f32 != 0u) reinterpret_cast<device float*>(a.out_va)[out_idx] = y;
            else reinterpret_cast<device uint16_t*>(a.out_va)[out_idx] = hix2_f2h_bits(y);
        }
    }
}
#endif

// Shared coalesced-LDS m=1 GEMV body for slot < 8 (no blk_scale, no cb3, (n_kt & 3)==0, codes 16B aligned).
static inline float hix2_v6_soa_coal_m1_run(
    device const uint32_t* codes,
    device const uint32_t* x_u32,
    uint32_t rt,
    uint32_t nw,
    uint32_t n_kt,
    uint32_t slot,
    uint32_t tid,
    uint32_t wave,
    uint32_t lane,
    threadgroup uint32_t s_w[2][32][33],
    threadgroup half4 s_x[2][128]) {
    const uint32_t half_in_row = lane & 1u;
    const uint32_t pk = kHix2V6Dsv41LaneLut[slot][lane];
    const uint32_t idx_a = pk & 0x1Fu, idx_b = (pk >> 5) & 0x1Fu;
    const uint32_t sh0 = (pk >> 10) & 0x3Fu, sh1 = (pk >> 16) & 0x3Fu;
    const uint32_t idx_f = (pk >> 22) & 0x1Fu, fsb = (pk >> 27) & 0x7u;
    const bool has_f = (pk & (1u << 30)) != 0u, is_p3 = (pk & (1u << 31)) != 0u;
    const bool ge32_0 = (sh0 >= 32u), ge32_1 = (sh1 >= 32u);
    const uint32_t rsh0 = ge32_0 ? (sh0 - 32u) : sh0, lsh0 = 32u - rsh0;
    const uint32_t rsh1 = ge32_1 ? (sh1 - 32u) : sh1, lsh1 = 32u - rsh1;
    const uint32_t h = lane & 1u;
    const uint32_t k0 = kHix2V6U24K0[h ? 2u : 0u], k1 = kHix2V6U24K0[h ? 3u : 1u];
    const uint32_t dl = static_cast<uint32_t>(kHix2V6Dsv41Delta[slot]);
    const uint32_t dl2 = 2u * dl, bias_c = 0x80808080u - dl * 0x01010101u;

    const uint32_t wi = tid >> 3, q8 = tid & 7u;
    const uint64_t w_ptr_base = (uint64_t(rt) * nw + wi) * n_kt + q8 * 4u;
    const bool wi_ok = (wi < nw);

    uint32_t buf = 0u;
    {
        const uint32_t c0 = min(32u, n_kt);
        if (tid < c0 * 4u) s_x[0][tid] = half4(as_type<char4>(x_u32[tid]));
        if (wi_ok && (q8 * 4u) < c0) {
            const uint4 w4 = *reinterpret_cast<device const uint4*>(codes + w_ptr_base);
            const uint32_t t0 = q8 * 4u;
            s_w[0][t0 + 0u][wi] = w4.x; s_w[0][t0 + 1u][wi] = w4.y;
            s_w[0][t0 + 2u][wi] = w4.z; s_w[0][t0 + 3u][wi] = w4.w;
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    float4 f_acc_v = float4(0.0f);
    uint32_t kt_base = 0u;
    if (is_p3) {
        for (; kt_base + 32u <= n_kt; kt_base += 32u) {
            const uint32_t n_kt_base = kt_base + 32u;
            const bool has_next = (n_kt_base < n_kt);
            const uint32_t nbuf = buf ^ 1u;
            if (has_next) {
                const uint32_t nc = min(32u, n_kt - n_kt_base);
                if (tid < nc * 4u) s_x[nbuf][tid] = half4(as_type<char4>(x_u32[n_kt_base * 4u + tid]));
                if (wi_ok && (q8 * 4u) < nc) {
                    const uint4 w4 = *reinterpret_cast<device const uint4*>(codes + w_ptr_base + n_kt_base);
                    const uint32_t t0 = q8 * 4u;
                    s_w[nbuf][t0 + 0u][wi] = w4.x; s_w[nbuf][t0 + 1u][wi] = w4.y;
                    s_w[nbuf][t0 + 2u][wi] = w4.z; s_w[nbuf][t0 + 3u][wi] = w4.w;
                }
            }
            #pragma unroll
            for (uint32_t pass = 0u; pass < 4u; ++pass) {
                const uint32_t t = pass * 8u + wave;
                const uint32_t wa = s_w[buf][t][idx_a], wb = s_w[buf][t][idx_b], wf = s_w[buf][t][idx_f];
                const uint32_t x0 = (ge32_0 ? (wa >> rsh0) : ((wa << lsh0) | (wb >> rsh0))) & 0xFFFFFFu;
                const uint32_t x1 = (ge32_1 ? (wa >> rsh1) : ((wa << lsh1) | (wb >> rsh1))) & 0xFFFFFFu;
                const uint32_t q0 = hix2_v6_decode_p3_f1_fast(x0, (wf >> fsb) & 0x01010101u, k0, dl);
                const uint32_t q1 = hix2_v6_decode_p3_f1_fast(x1, (wf >> (fsb + 1u)) & 0x01010101u, k1, dl);
                const uint32_t xo = t * 4u + half_in_row * 2u;
                f_acc_v = fma(float4(as_type<char4>(q0)), float4(s_x[buf][xo + 0u]), f_acc_v);
                f_acc_v = fma(float4(as_type<char4>(q1)), float4(s_x[buf][xo + 1u]), f_acc_v);
            }
            if (has_next) { threadgroup_barrier(mem_flags::mem_threadgroup); buf = nbuf; }
        }
        if (kt_base < n_kt) {
            const uint32_t c_tiles = n_kt - kt_base;
            #pragma unroll
            for (uint32_t pass = 0u; pass < 4u; ++pass) {
                const uint32_t t = pass * 8u + wave;
                if (t < c_tiles) {
                    const uint32_t wa = s_w[buf][t][idx_a], wb = s_w[buf][t][idx_b], wf = s_w[buf][t][idx_f];
                    const uint32_t x0 = (ge32_0 ? (wa >> rsh0) : ((wa << lsh0) | (wb >> rsh0))) & 0xFFFFFFu;
                    const uint32_t x1 = (ge32_1 ? (wa >> rsh1) : ((wa << lsh1) | (wb >> rsh1))) & 0xFFFFFFu;
                    const uint32_t q0 = hix2_v6_decode_p3_f1_fast(x0, (wf >> fsb) & 0x01010101u, k0, dl);
                    const uint32_t q1 = hix2_v6_decode_p3_f1_fast(x1, (wf >> (fsb + 1u)) & 0x01010101u, k1, dl);
                    const uint32_t xo = t * 4u + half_in_row * 2u;
                    f_acc_v = fma(float4(as_type<char4>(q0)), float4(s_x[buf][xo + 0u]), f_acc_v);
                    f_acc_v = fma(float4(as_type<char4>(q1)), float4(s_x[buf][xo + 1u]), f_acc_v);
                }
            }
        }
    } else if (has_f) {
        for (; kt_base + 32u <= n_kt; kt_base += 32u) {
            const uint32_t n_kt_base = kt_base + 32u;
            const bool has_next = (n_kt_base < n_kt);
            const uint32_t nbuf = buf ^ 1u;
            if (has_next) {
                const uint32_t nc = min(32u, n_kt - n_kt_base);
                if (tid < nc * 4u) s_x[nbuf][tid] = half4(as_type<char4>(x_u32[n_kt_base * 4u + tid]));
                if (wi_ok && (q8 * 4u) < nc) {
                    const uint4 w4 = *reinterpret_cast<device const uint4*>(codes + w_ptr_base + n_kt_base);
                    const uint32_t t0 = q8 * 4u;
                    s_w[nbuf][t0 + 0u][wi] = w4.x; s_w[nbuf][t0 + 1u][wi] = w4.y;
                    s_w[nbuf][t0 + 2u][wi] = w4.z; s_w[nbuf][t0 + 3u][wi] = w4.w;
                }
            }
            #pragma unroll
            for (uint32_t pass = 0u; pass < 4u; ++pass) {
                const uint32_t t = pass * 8u + wave;
                const uint32_t wa = s_w[buf][t][idx_a], wb = s_w[buf][t][idx_b], wf = s_w[buf][t][idx_f];
                const uint32_t x0 = (ge32_0 ? (wa >> rsh0) : ((wa << lsh0) | (wb >> rsh0))) & 0xFFFFFFu;
                const uint32_t x1 = (ge32_1 ? (wa >> rsh1) : ((wa << lsh1) | (wb >> rsh1))) & 0xFFFFFFu;
                const uint32_t q0 = hix2_v6_decode_tri_f1_fast(x0, (wf >> fsb) & 0x01010101u, k0, dl2, bias_c);
                const uint32_t q1 = hix2_v6_decode_tri_f1_fast(x1, (wf >> (fsb + 1u)) & 0x01010101u, k1, dl2, bias_c);
                const uint32_t xo = t * 4u + half_in_row * 2u;
                f_acc_v = fma(float4(as_type<char4>(q0)), float4(s_x[buf][xo + 0u]), f_acc_v);
                f_acc_v = fma(float4(as_type<char4>(q1)), float4(s_x[buf][xo + 1u]), f_acc_v);
            }
            if (has_next) { threadgroup_barrier(mem_flags::mem_threadgroup); buf = nbuf; }
        }
        if (kt_base < n_kt) {
            const uint32_t c_tiles = n_kt - kt_base;
            #pragma unroll
            for (uint32_t pass = 0u; pass < 4u; ++pass) {
                const uint32_t t = pass * 8u + wave;
                if (t < c_tiles) {
                    const uint32_t wa = s_w[buf][t][idx_a], wb = s_w[buf][t][idx_b], wf = s_w[buf][t][idx_f];
                    const uint32_t x0 = (ge32_0 ? (wa >> rsh0) : ((wa << lsh0) | (wb >> rsh0))) & 0xFFFFFFu;
                    const uint32_t x1 = (ge32_1 ? (wa >> rsh1) : ((wa << lsh1) | (wb >> rsh1))) & 0xFFFFFFu;
                    const uint32_t q0 = hix2_v6_decode_tri_f1_fast(x0, (wf >> fsb) & 0x01010101u, k0, dl2, bias_c);
                    const uint32_t q1 = hix2_v6_decode_tri_f1_fast(x1, (wf >> (fsb + 1u)) & 0x01010101u, k1, dl2, bias_c);
                    const uint32_t xo = t * 4u + half_in_row * 2u;
                    f_acc_v = fma(float4(as_type<char4>(q0)), float4(s_x[buf][xo + 0u]), f_acc_v);
                    f_acc_v = fma(float4(as_type<char4>(q1)), float4(s_x[buf][xo + 1u]), f_acc_v);
                }
            }
        }
    } else {
        for (; kt_base + 32u <= n_kt; kt_base += 32u) {
            const uint32_t n_kt_base = kt_base + 32u;
            const bool has_next = (n_kt_base < n_kt);
            const uint32_t nbuf = buf ^ 1u;
            if (has_next) {
                const uint32_t nc = min(32u, n_kt - n_kt_base);
                if (tid < nc * 4u) s_x[nbuf][tid] = half4(as_type<char4>(x_u32[n_kt_base * 4u + tid]));
                if (wi_ok && (q8 * 4u) < nc) {
                    const uint4 w4 = *reinterpret_cast<device const uint4*>(codes + w_ptr_base + n_kt_base);
                    const uint32_t t0 = q8 * 4u;
                    s_w[nbuf][t0 + 0u][wi] = w4.x; s_w[nbuf][t0 + 1u][wi] = w4.y;
                    s_w[nbuf][t0 + 2u][wi] = w4.z; s_w[nbuf][t0 + 3u][wi] = w4.w;
                }
            }
            #pragma unroll
            for (uint32_t pass = 0u; pass < 4u; ++pass) {
                const uint32_t t = pass * 8u + wave;
                const uint32_t wa = s_w[buf][t][idx_a], wb = s_w[buf][t][idx_b];
                const uint32_t x0 = (ge32_0 ? (wa >> rsh0) : ((wa << lsh0) | (wb >> rsh0))) & 0xFFFFFFu;
                const uint32_t x1 = (ge32_1 ? (wa >> rsh1) : ((wa << lsh1) | (wb >> rsh1))) & 0xFFFFFFu;
                const uint32_t q0 = hix2_v6_decode_tri_f1_fast(x0, 0u, k0, 0u, 0x80808080u);
                const uint32_t q1 = hix2_v6_decode_tri_f1_fast(x1, 0u, k1, 0u, 0x80808080u);
                const uint32_t xo = t * 4u + half_in_row * 2u;
                f_acc_v = fma(float4(as_type<char4>(q0)), float4(s_x[buf][xo + 0u]), f_acc_v);
                f_acc_v = fma(float4(as_type<char4>(q1)), float4(s_x[buf][xo + 1u]), f_acc_v);
            }
            if (has_next) { threadgroup_barrier(mem_flags::mem_threadgroup); buf = nbuf; }
        }
        if (kt_base < n_kt) {
            const uint32_t c_tiles = n_kt - kt_base;
            #pragma unroll
            for (uint32_t pass = 0u; pass < 4u; ++pass) {
                const uint32_t t = pass * 8u + wave;
                if (t < c_tiles) {
                    const uint32_t wa = s_w[buf][t][idx_a], wb = s_w[buf][t][idx_b];
                    const uint32_t x0 = (ge32_0 ? (wa >> rsh0) : ((wa << lsh0) | (wb >> rsh0))) & 0xFFFFFFu;
                    const uint32_t x1 = (ge32_1 ? (wa >> rsh1) : ((wa << lsh1) | (wb >> rsh1))) & 0xFFFFFFu;
                    const uint32_t q0 = hix2_v6_decode_tri_f1_fast(x0, 0u, k0, 0u, 0x80808080u);
                    const uint32_t q1 = hix2_v6_decode_tri_f1_fast(x1, 0u, k1, 0u, 0x80808080u);
                    const uint32_t xo = t * 4u + half_in_row * 2u;
                    f_acc_v = fma(float4(as_type<char4>(q0)), float4(s_x[buf][xo + 0u]), f_acc_v);
                    f_acc_v = fma(float4(as_type<char4>(q1)), float4(s_x[buf][xo + 1u]), f_acc_v);
                }
            }
        }
    }
    return f_acc_v.x + f_acc_v.y + f_acc_v.z + f_acc_v.w;
}

// Production W6 coalesced m=1 GEMV (dense + MoE w2, slot < 8, no blk_scale, no cb3, (n_kt&3)==0).
// Grid: (ceil(R/16), m_tokens, 1), Block: (256, 1, 1) -> 8 waves.
kernel void hix2_v6_gemv_a8_dsv41_soa_coal(
    constant Hix2V5GemvA8Args& a [[buffer(0)]],
    uint3 gid [[threadgroup_position_in_grid]],
    uint3 lid [[thread_position_in_threadgroup]]) {
    const uint32_t rt = gid.x;
    const uint32_t m_idx = gid.y;
    if (m_idx >= a.m_tokens) return;

    uint32_t eid = 0u;
    if (a.router_ids_va != 0ull) {
        const uint32_t raw_eid = reinterpret_cast<device const uint32_t*>(a.router_ids_va)[m_idx];
        if (raw_eid == HIX2_MOE_SKIP_EID) return;
        eid = raw_eid % a.expert_mod;
    } else if (a.expert_mod > 1u) {
        eid = m_idx % a.expert_mod;
    }

    device const Hix2Hi2V6Desc* desc = &reinterpret_cast<device const Hix2Hi2V6Desc*>(a.desc_va)[eid];
    const uint32_t R = desc->r_total, K = desc->k_cols;
    if (rt * 16u >= R) return;
    const int ucid = desc->uniform_cid;
    const uint32_t slot = (ucid >= 0 && ucid < 39) ? static_cast<uint32_t>(kHix2V6Dsv41Slot[ucid]) : 255u;
    const uint32_t nw = desc->n_words, n_kt = K >> 4;
    if ((desc->flags & HIX2_HI2V6_FLAG_SOA) == 0u ||
        (desc->flags & HIX2_HI2V6_FLAG_HAS_CB3) != 0u ||
        desc->blk_scale_va != 0ull || desc->blk_k > 0u ||
        nw > 32u || slot >= 8u || ucid == 23 ||
        (n_kt & 3u) != 0u || (reinterpret_cast<uint64_t>(desc->codes_va) & 15ull) != 0ull) {
        return;
    }

    const uint32_t tid = lid.x, wave = tid >> 5, lane = tid & 31u;
    const uint32_t row_in_tile = lane >> 1, half_in_row = lane & 1u;
    const uint32_t xrow = (a.x_src_div > 1u) ? (m_idx / a.x_src_div) : m_idx;
    device const uint32_t* x_u32 = reinterpret_cast<device const uint32_t*>(
        reinterpret_cast<device const int8_t*>(a.x_i8_va) + uint64_t(xrow) * K);
    const float x_sc = reinterpret_cast<device const float*>(a.x_sc_va)[xrow];
    const bool apply_rs = (desc->flags & HIX2_HI2V6_FLAG_APPLY_RS) != 0u;
    device const uint32_t* codes = reinterpret_cast<device const uint32_t*>(desc->codes_va);
    device const float* rs_ptr = apply_rs ? reinterpret_cast<device const float*>(desc->row_scale_va) : nullptr;

    threadgroup uint32_t s_w[2][32][33];
    threadgroup half4 s_x[2][128];
    const float f_acc = hix2_v6_soa_coal_m1_run(codes, x_u32, rt, nw, n_kt, slot, tid, wave, lane, s_w, s_x);

    threadgroup float s_acc[8][16];
    const float pair_sum = f_acc + simd_shuffle_xor(f_acc, 1u);
    if (half_in_row == 0u) s_acc[wave][row_in_tile] = pair_sum;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid < 16u) {
        const uint32_t out_r = rt * 16u + tid;
        if (out_r < R) {
            const float rs = apply_rs ? rs_ptr[out_r] : 1.0f;
            float sum = 0.0f;
            #pragma unroll
            for (uint32_t w = 0u; w < 8u; ++w) sum += s_acc[w][tid];
            const float y = sum * (x_sc * rs);
            const uint64_t out_idx = uint64_t(m_idx) * a.out_stride + out_r;
            if (a.out_f32 != 0u) reinterpret_cast<device float*>(a.out_va)[out_idx] = y;
            else reinterpret_cast<device uint16_t*>(a.out_va)[out_idx] = hix2_f2h_bits(y);
        }
    }
}

// Production W6 fused QKV m=1 GEMV (coalesced ping-pong LDS, slot < 8).
// Grid: (ceil(r_q/16) + ceil(r_kv/16) + ceil(r_idx/16), 1, 1), Block: (256, 1, 1)
kernel void hix2_v6_gemv_qkv_soa_coal(
    constant Hix2V6QkvP8Args& a [[buffer(0)]],
    uint3 gid [[threadgroup_position_in_grid]],
    uint3 lid [[thread_position_in_threadgroup]]) {
    const uint32_t n_q = (a.r_q + 15u) >> 4;
    const uint32_t n_kv = (a.r_kv + 15u) >> 4;
    const uint32_t n_idx = (a.r_idx + 15u) >> 4;
    uint32_t g = gid.x;
    uint64_t desc_va = a.wq_desc_va;
    uint64_t out_va = a.out_q_va;
    uint32_t rt = g;
    if (g >= n_q) {
        g -= n_q;
        if (g < n_kv) {
            desc_va = a.wkv_desc_va;
            out_va = a.out_kv_va;
            rt = g;
        } else {
            g -= n_kv;
            if (g >= n_idx || a.widx_desc_va == 0ull) return;
            desc_va = a.widx_desc_va;
            out_va = a.out_idx_va;
            rt = g;
        }
    }
    device const Hix2Hi2V6Desc* desc = reinterpret_cast<device const Hix2Hi2V6Desc*>(desc_va);
    const uint32_t R = desc->r_total, K = desc->k_cols;
    if (rt * 16u >= R) return;
    const int ucid = desc->uniform_cid;
    const uint32_t slot = (ucid >= 0 && ucid < 39) ? static_cast<uint32_t>(kHix2V6Dsv41Slot[ucid]) : 255u;
    const uint32_t nw = desc->n_words, n_kt = K >> 4;
    if ((desc->flags & HIX2_HI2V6_FLAG_SOA) == 0u ||
        (desc->flags & HIX2_HI2V6_FLAG_HAS_CB3) != 0u ||
        desc->blk_scale_va != 0ull || desc->blk_k > 0u ||
        nw > 32u || slot >= 8u || ucid == 23 ||
        (n_kt & 3u) != 0u || (reinterpret_cast<uint64_t>(desc->codes_va) & 15ull) != 0ull) {
        return;
    }

    const uint32_t tid = lid.x, wave = tid >> 5, lane = tid & 31u;
    const uint32_t row_in_tile = lane >> 1, half_in_row = lane & 1u;
    device const uint32_t* x_u32 = reinterpret_cast<device const uint32_t*>(a.x_i8_va);
    const float x_sc = reinterpret_cast<device const float*>(a.x_sc_va)[0];
    const bool apply_rs = (desc->flags & HIX2_HI2V6_FLAG_APPLY_RS) != 0u;
    device const uint32_t* codes = reinterpret_cast<device const uint32_t*>(desc->codes_va);
    device const float* rs_ptr = apply_rs ? reinterpret_cast<device const float*>(desc->row_scale_va) : nullptr;

    threadgroup uint32_t s_w[2][32][33];
    threadgroup half4 s_x[2][128];
    const float f_acc = hix2_v6_soa_coal_m1_run(codes, x_u32, rt, nw, n_kt, slot, tid, wave, lane, s_w, s_x);

    threadgroup float s_acc[8][16];
    const float pair_sum = f_acc + simd_shuffle_xor(f_acc, 1u);
    if (half_in_row == 0u) s_acc[wave][row_in_tile] = pair_sum;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid < 16u) {
        const uint32_t out_r = rt * 16u + tid;
        if (out_r < R) {
            const float rs = apply_rs ? rs_ptr[out_r] : 1.0f;
            float sum = 0.0f;
            #pragma unroll
            for (uint32_t w = 0u; w < 8u; ++w) sum += s_acc[w][tid];
            reinterpret_cast<device uint16_t*>(out_va)[out_r] = hix2_f2h_bits(sum * (x_sc * rs));
        }
    }
}

// Production W6 fused m=1 MoE W1 + W3 + ClampedSwiGLU (coalesced ping-pong LDS, slot1/3 < 8, nw <= 28).
// Grid: (ceil(R/16), pairs, 1), Block: (256, 1, 1)
kernel void hix2_v6_moe_m1_w13_coal(
    constant Hix2V6MoeM1W13Args& a [[buffer(0)]],
    uint3 gid [[threadgroup_position_in_grid]],
    uint3 lid [[thread_position_in_threadgroup]]) {
    const uint32_t rt = gid.x;
    const uint32_t m_idx = gid.y;
    if (m_idx >= a.m_tokens) return;
    const uint32_t raw_eid = reinterpret_cast<device const uint32_t*>(a.router_ids_va)[m_idx];
    if (raw_eid == HIX2_MOE_SKIP_EID) return;
    const uint32_t eid = raw_eid % a.expert_mod;

    device const Hix2Hi2V6Desc* d1 = &reinterpret_cast<device const Hix2Hi2V6Desc*>(a.w1_desc_va)[eid];
    device const Hix2Hi2V6Desc* d3 = &reinterpret_cast<device const Hix2Hi2V6Desc*>(a.w3_desc_va)[eid];
    const uint32_t R = d1->r_total, K = d1->k_cols;
    if (rt * 16u >= R) return;
    const int uc1 = d1->uniform_cid, uc3 = d3->uniform_cid;
    const uint32_t sl1 = (uc1 >= 0 && uc1 < 39) ? static_cast<uint32_t>(kHix2V6Dsv41Slot[uc1]) : 255u;
    const uint32_t sl3 = (uc3 >= 0 && uc3 < 39) ? static_cast<uint32_t>(kHix2V6Dsv41Slot[uc3]) : 255u;
    const uint32_t nw1 = d1->n_words, nw3 = d3->n_words, n_kt = K >> 4;
    if (sl1 >= 8u || sl3 >= 8u || nw1 > 28u || nw3 > 28u || (n_kt & 3u) != 0u ||
        (reinterpret_cast<uint64_t>(d1->codes_va) & 15ull) != 0ull ||
        (reinterpret_cast<uint64_t>(d3->codes_va) & 15ull) != 0ull) {
        return;
    }

    const uint32_t tid = lid.x, wave = tid >> 5, lane = tid & 31u;
    const uint32_t row_in_tile = lane >> 1, half_in_row = lane & 1u;
    const uint32_t xrow = (a.x_src_div > 1u) ? (m_idx / a.x_src_div) : m_idx;
    device const uint32_t* x_u32 = reinterpret_cast<device const uint32_t*>(
        reinterpret_cast<device const int8_t*>(a.x_i8_va) + uint64_t(xrow) * K);
    const float x_sc = reinterpret_cast<device const float*>(a.x_sc_va)[xrow];
    const bool apply_rs1 = (d1->flags & HIX2_HI2V6_FLAG_APPLY_RS) != 0u;
    const bool apply_rs3 = (d3->flags & HIX2_HI2V6_FLAG_APPLY_RS) != 0u;
    device const uint32_t* c1 = reinterpret_cast<device const uint32_t*>(d1->codes_va);
    device const uint32_t* c3 = reinterpret_cast<device const uint32_t*>(d3->codes_va);
    device const float* rs1 = apply_rs1 ? reinterpret_cast<device const float*>(d1->row_scale_va) : nullptr;
    device const float* rs3 = apply_rs3 ? reinterpret_cast<device const float*>(d3->row_scale_va) : nullptr;

    const uint32_t pk1 = kHix2V6Dsv41LaneLut[sl1][lane];
    const uint32_t ia1 = pk1 & 0x1Fu, ib1 = (pk1 >> 5) & 0x1Fu, if1 = (pk1 >> 22) & 0x1Fu;
    const uint32_t sh10 = (pk1 >> 10) & 0x3Fu, sh11 = (pk1 >> 16) & 0x3Fu, fs1 = (pk1 >> 27) & 0x7u;
    const bool hf1 = (pk1 & (1u << 30)) != 0u, p3_1 = (pk1 & (1u << 31)) != 0u;
    const bool g10 = (sh10 >= 32u), g11 = (sh11 >= 32u);
    const uint32_t r10 = g10 ? (sh10 - 32u) : sh10, l10 = 32u - r10;
    const uint32_t r11 = g11 ? (sh11 - 32u) : sh11, l11 = 32u - r11;
    const uint32_t dl1 = static_cast<uint32_t>(kHix2V6Dsv41Delta[sl1]);
    const uint32_t dl1_2 = 2u * dl1, bc1 = 0x80808080u - dl1 * 0x01010101u;

    const uint32_t pk3 = kHix2V6Dsv41LaneLut[sl3][lane];
    const uint32_t ia3 = pk3 & 0x1Fu, ib3 = (pk3 >> 5) & 0x1Fu, if3 = (pk3 >> 22) & 0x1Fu;
    const uint32_t sh30 = (pk3 >> 10) & 0x3Fu, sh31 = (pk3 >> 16) & 0x3Fu, fs3 = (pk3 >> 27) & 0x7u;
    const bool hf3 = (pk3 & (1u << 30)) != 0u, p3_3 = (pk3 & (1u << 31)) != 0u;
    const bool g30 = (sh30 >= 32u), g31 = (sh31 >= 32u);
    const uint32_t r30 = g30 ? (sh30 - 32u) : sh30, l30 = 32u - r30;
    const uint32_t r31 = g31 ? (sh31 - 32u) : sh31, l31 = 32u - r31;
    const uint32_t dl3 = static_cast<uint32_t>(kHix2V6Dsv41Delta[sl3]);
    const uint32_t dl3_2 = 2u * dl3, bc3 = 0x80808080u - dl3 * 0x01010101u;

    const uint32_t h = lane & 1u;
    const uint32_t k0 = kHix2V6U24K0[h ? 2u : 0u], k1 = kHix2V6U24K0[h ? 3u : 1u];
    const uint32_t wi = tid >> 3, q8 = tid & 7u;
    const uint64_t wp1 = (uint64_t(rt) * nw1 + wi) * n_kt + q8 * 4u;
    const uint64_t wp3 = (uint64_t(rt) * nw3 + wi) * n_kt + q8 * 4u;
    const bool ok1 = (wi < nw1), ok3 = (wi < nw3);

    threadgroup uint32_t s_w1[2][32][29];
    threadgroup uint32_t s_w3[2][32][29];
    threadgroup half4 s_x[2][128];

    uint32_t buf = 0u;
    {
        const uint32_t c0 = min(32u, n_kt);
        if (tid < c0 * 4u) s_x[0][tid] = half4(as_type<char4>(x_u32[tid]));
        if ((q8 * 4u) < c0) {
            const uint32_t t0 = q8 * 4u;
            if (ok1) {
                const uint4 w4 = *reinterpret_cast<device const uint4*>(c1 + wp1);
                s_w1[0][t0 + 0u][wi] = w4.x; s_w1[0][t0 + 1u][wi] = w4.y;
                s_w1[0][t0 + 2u][wi] = w4.z; s_w1[0][t0 + 3u][wi] = w4.w;
            }
            if (ok3) {
                const uint4 w4 = *reinterpret_cast<device const uint4*>(c3 + wp3);
                s_w3[0][t0 + 0u][wi] = w4.x; s_w3[0][t0 + 1u][wi] = w4.y;
                s_w3[0][t0 + 2u][wi] = w4.z; s_w3[0][t0 + 3u][wi] = w4.w;
            }
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    float4 acc1_v = float4(0.0f), acc3_v = float4(0.0f);
    uint32_t kt_base = 0u;
    if (!p3_1 && !p3_3) {
        for (; kt_base + 32u <= n_kt; kt_base += 32u) {
            const uint32_t n_kt_base = kt_base + 32u;
            const bool has_next = (n_kt_base < n_kt);
            const uint32_t nbuf = buf ^ 1u;
            if (has_next) {
                const uint32_t nc = min(32u, n_kt - n_kt_base);
                if (tid < nc * 4u) s_x[nbuf][tid] = half4(as_type<char4>(x_u32[n_kt_base * 4u + tid]));
                if ((q8 * 4u) < nc) {
                    const uint32_t t0 = q8 * 4u;
                    if (ok1) {
                        const uint4 w4 = *reinterpret_cast<device const uint4*>(c1 + wp1 + n_kt_base);
                        s_w1[nbuf][t0 + 0u][wi] = w4.x; s_w1[nbuf][t0 + 1u][wi] = w4.y;
                        s_w1[nbuf][t0 + 2u][wi] = w4.z; s_w1[nbuf][t0 + 3u][wi] = w4.w;
                    }
                    if (ok3) {
                        const uint4 w4 = *reinterpret_cast<device const uint4*>(c3 + wp3 + n_kt_base);
                        s_w3[nbuf][t0 + 0u][wi] = w4.x; s_w3[nbuf][t0 + 1u][wi] = w4.y;
                        s_w3[nbuf][t0 + 2u][wi] = w4.z; s_w3[nbuf][t0 + 3u][wi] = w4.w;
                    }
                }
            }
            #pragma unroll
            for (uint32_t pass = 0u; pass < 4u; ++pass) {
                const uint32_t t = pass * 8u + wave;
                const uint32_t xo = t * 4u + half_in_row * 2u;
                const float4 fx0 = float4(s_x[buf][xo + 0u]), fx1 = float4(s_x[buf][xo + 1u]);
                const uint32_t wa1 = s_w1[buf][t][ia1], wb1 = s_w1[buf][t][ib1];
                const uint32_t wf1 = hf1 ? s_w1[buf][t][if1] : 0u;
                const uint32_t x10 = (g10 ? (wa1 >> r10) : ((wa1 << l10) | (wb1 >> r10))) & 0xFFFFFFu;
                const uint32_t x11 = (g11 ? (wa1 >> r11) : ((wa1 << l11) | (wb1 >> r11))) & 0xFFFFFFu;
                const uint32_t q10 = hix2_v6_decode_tri_f1_fast(x10, hf1 ? ((wf1 >> fs1) & 0x01010101u) : 0u, k0, dl1_2, bc1);
                const uint32_t q11 = hix2_v6_decode_tri_f1_fast(x11, hf1 ? ((wf1 >> (fs1 + 1u)) & 0x01010101u) : 0u, k1, dl1_2, bc1);
                acc1_v = fma(float4(as_type<char4>(q10)), fx0, acc1_v);
                acc1_v = fma(float4(as_type<char4>(q11)), fx1, acc1_v);

                const uint32_t wa3 = s_w3[buf][t][ia3], wb3 = s_w3[buf][t][ib3];
                const uint32_t wf3 = hf3 ? s_w3[buf][t][if3] : 0u;
                const uint32_t x30 = (g30 ? (wa3 >> r30) : ((wa3 << l30) | (wb3 >> r30))) & 0xFFFFFFu;
                const uint32_t x31 = (g31 ? (wa3 >> r31) : ((wa3 << l31) | (wb3 >> r31))) & 0xFFFFFFu;
                const uint32_t q30 = hix2_v6_decode_tri_f1_fast(x30, hf3 ? ((wf3 >> fs3) & 0x01010101u) : 0u, k0, dl3_2, bc3);
                const uint32_t q31 = hix2_v6_decode_tri_f1_fast(x31, hf3 ? ((wf3 >> (fs3 + 1u)) & 0x01010101u) : 0u, k1, dl3_2, bc3);
                acc3_v = fma(float4(as_type<char4>(q30)), fx0, acc3_v);
                acc3_v = fma(float4(as_type<char4>(q31)), fx1, acc3_v);
            }
            if (has_next) { threadgroup_barrier(mem_flags::mem_threadgroup); buf = nbuf; }
        }
    }
    for (; kt_base < n_kt; kt_base += 32u) {
        const uint32_t c_tiles = min(32u, n_kt - kt_base);
        const uint32_t n_kt_base = kt_base + 32u;
        const bool has_next = (n_kt_base < n_kt);
        const uint32_t nbuf = buf ^ 1u;
        if (has_next) {
            const uint32_t nc = min(32u, n_kt - n_kt_base);
            if (tid < nc * 4u) s_x[nbuf][tid] = half4(as_type<char4>(x_u32[n_kt_base * 4u + tid]));
            if ((q8 * 4u) < nc) {
                const uint32_t t0 = q8 * 4u;
                if (ok1) {
                    const uint4 w4 = *reinterpret_cast<device const uint4*>(c1 + wp1 + n_kt_base);
                    s_w1[nbuf][t0 + 0u][wi] = w4.x; s_w1[nbuf][t0 + 1u][wi] = w4.y;
                    s_w1[nbuf][t0 + 2u][wi] = w4.z; s_w1[nbuf][t0 + 3u][wi] = w4.w;
                }
                if (ok3) {
                    const uint4 w4 = *reinterpret_cast<device const uint4*>(c3 + wp3 + n_kt_base);
                    s_w3[nbuf][t0 + 0u][wi] = w4.x; s_w3[nbuf][t0 + 1u][wi] = w4.y;
                    s_w3[nbuf][t0 + 2u][wi] = w4.z; s_w3[nbuf][t0 + 3u][wi] = w4.w;
                }
            }
        }
        #pragma unroll
        for (uint32_t pass = 0u; pass < 4u; ++pass) {
            const uint32_t t = pass * 8u + wave;
            if (t < c_tiles) {
                const uint32_t xo = t * 4u + half_in_row * 2u;
                const float4 fx0 = float4(s_x[buf][xo + 0u]), fx1 = float4(s_x[buf][xo + 1u]);
                const uint32_t wa1 = s_w1[buf][t][ia1], wb1 = s_w1[buf][t][ib1];
                const uint32_t wf1 = hf1 ? s_w1[buf][t][if1] : 0u;
                const uint32_t x10 = (g10 ? (wa1 >> r10) : ((wa1 << l10) | (wb1 >> r10))) & 0xFFFFFFu;
                const uint32_t x11 = (g11 ? (wa1 >> r11) : ((wa1 << l11) | (wb1 >> r11))) & 0xFFFFFFu;
                const uint32_t fw10 = hf1 ? ((wf1 >> fs1) & 0x01010101u) : 0u;
                const uint32_t fw11 = hf1 ? ((wf1 >> (fs1 + 1u)) & 0x01010101u) : 0u;
                const uint32_t q10 = p3_1 ? hix2_v6_decode_p3_f1_fast(x10, fw10, k0, dl1) : hix2_v6_decode_tri_f1_fast(x10, fw10, k0, dl1_2, bc1);
                const uint32_t q11 = p3_1 ? hix2_v6_decode_p3_f1_fast(x11, fw11, k1, dl1) : hix2_v6_decode_tri_f1_fast(x11, fw11, k1, dl1_2, bc1);
                acc1_v = fma(float4(as_type<char4>(q10)), fx0, acc1_v);
                acc1_v = fma(float4(as_type<char4>(q11)), fx1, acc1_v);

                const uint32_t wa3 = s_w3[buf][t][ia3], wb3 = s_w3[buf][t][ib3];
                const uint32_t wf3 = hf3 ? s_w3[buf][t][if3] : 0u;
                const uint32_t x30 = (g30 ? (wa3 >> r30) : ((wa3 << l30) | (wb3 >> r30))) & 0xFFFFFFu;
                const uint32_t x31 = (g31 ? (wa3 >> r31) : ((wa3 << l31) | (wb3 >> r31))) & 0xFFFFFFu;
                const uint32_t fw30 = hf3 ? ((wf3 >> fs3) & 0x01010101u) : 0u;
                const uint32_t fw31 = hf3 ? ((wf3 >> (fs3 + 1u)) & 0x01010101u) : 0u;
                const uint32_t q30 = p3_3 ? hix2_v6_decode_p3_f1_fast(x30, fw30, k0, dl3) : hix2_v6_decode_tri_f1_fast(x30, fw30, k0, dl3_2, bc3);
                const uint32_t q31 = p3_3 ? hix2_v6_decode_p3_f1_fast(x31, fw31, k1, dl3) : hix2_v6_decode_tri_f1_fast(x31, fw31, k1, dl3_2, bc3);
                acc3_v = fma(float4(as_type<char4>(q30)), fx0, acc3_v);
                acc3_v = fma(float4(as_type<char4>(q31)), fx1, acc3_v);
            }
        }
        if (has_next) { threadgroup_barrier(mem_flags::mem_threadgroup); buf = nbuf; }
    }
    const float acc1 = acc1_v.x + acc1_v.y + acc1_v.z + acc1_v.w;
    const float acc3 = acc3_v.x + acc3_v.y + acc3_v.z + acc3_v.w;

    threadgroup float s_a1[8][16];
    threadgroup float s_a3[8][16];
    const float p1 = acc1 + simd_shuffle_xor(acc1, 1u);
    const float p3 = acc3 + simd_shuffle_xor(acc3, 1u);
    if (half_in_row == 0u) {
        s_a1[wave][row_in_tile] = p1;
        s_a3[wave][row_in_tile] = p3;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid < 16u) {
        const uint32_t out_r = rt * 16u + tid;
        if (out_r < R) {
            float sg = 0.0f, su = 0.0f;
            #pragma unroll
            for (uint32_t w = 0u; w < 8u; ++w) { sg += s_a1[w][tid]; su += s_a3[w][tid]; }
            const float rs_1 = apply_rs1 ? rs1[out_r] : 1.0f;
            const float rs_3 = apply_rs3 ? rs3[out_r] : 1.0f;
            float g = sg * (x_sc * rs_1);
            float u = su * (x_sc * rs_3);
            if (a.limit > 0.0f) {
                g = min(g, a.limit);
                u = clamp(u, -a.limit, a.limit);
            }
            const float y = hix2_silu_f32(g) * u;
            const uint64_t out_idx = uint64_t(m_idx) * a.out_stride + out_r;
            if (a.out_f32 != 0u) reinterpret_cast<device float*>(a.out_va)[out_idx] = y;
            else reinterpret_cast<device uint16_t*>(a.out_va)[out_idx] = hix2_f2h_bits(y);
        }
    }
}


