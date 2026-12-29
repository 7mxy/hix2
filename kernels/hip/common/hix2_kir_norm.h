#pragma once
// HIX2-KIR Header-Only RMSNorm, Block-Sum & RoPE Primitives.
// All global memory pointers use G_PTR / G_CPTR (address_space(1)) to guarantee zero flat_* ops.

#include "hix2_common.h"
#include "hix2_fwht.h"

namespace hix2_kir {

__device__ __forceinline__ float kir_block_sum_256_f32(float v, float* s_red) {
    v = hix2_wave_sum_f32(v);
    const uint32_t wave = threadIdx.x >> 5;
    if ((threadIdx.x & 31u) == 0u) s_red[wave] = v;
    __syncthreads();
    float sum = 0.0f;
    #pragma unroll
    for (int i = 0; i < 8; ++i) sum += s_red[i];
    __syncthreads();
    return sum;
}

// Gemma-style (1 + w) FP16 -> FP16 RMSNorm on a 256-thread CTA.
// MaxRegU4 controls the fast register-cached path (nv4 <= MaxRegU4 * 256):
//   0: always 2-pass uint4 (lowest VGPR footprint, e.g. megakernels),
//   1: 1x uint4 register cache for H <= 2048, scalar fallback above,
//   2: 2x uint4 register cache for H <= 4096, 2-pass uint4 above.
template <int MaxRegU4 = 1>
__device__ __forceinline__ void kir_gemma_rmsnorm_f16_256(
    G_CPTR(uint16_t) x,
    G_CPTR(uint16_t) w,
    G_PTR(uint16_t) out,
    uint32_t H,
    float eps,
    uint32_t tid,
    float* lds_red) {
    const bool aligned_u4 = ((H & 7u) == 0u) &&
        (((reinterpret_cast<uint64_t>(x) | reinterpret_cast<uint64_t>(w) | reinterpret_cast<uint64_t>(out)) & 15ull) == 0ull);
    if (aligned_u4) {
        const uint32_t nv4 = H >> 3;
        if constexpr (MaxRegU4 == 2) {
            if (nv4 <= 512u) {
                uint32_t xbw[2][4];
                float sq = 0.0f;
                #pragma unroll
                for (int p = 0; p < 2; ++p) {
                    const uint32_t idx = tid + static_cast<uint32_t>(p) * 256u;
                    if (idx < nv4) {
                        const uint4 x4 = reinterpret_cast<G_CPTR(uint4)>(x)[idx];
                        xbw[p][0] = x4.x;
                        xbw[p][1] = x4.y;
                        xbw[p][2] = x4.z;
                        xbw[p][3] = x4.w;
                        #pragma unroll
                        for (int k = 0; k < 4; ++k) {
                            float f0, f1;
                            hix2_unpack_h2_word(xbw[p][k], f0, f1);
                            sq += f0 * f0 + f1 * f1;
                        }
                    }
                }
                const float inv_rms = rsqrtf(hix2_block_sum_256_f32(sq, lds_red) / static_cast<float>(H) + eps);
                #pragma unroll
                for (int p = 0; p < 2; ++p) {
                    const uint32_t idx = tid + static_cast<uint32_t>(p) * 256u;
                    if (idx < nv4) {
                        const uint4 w4 = reinterpret_cast<G_CPTR(uint4)>(w)[idx];
                        const uint32_t ww[4] = { w4.x, w4.y, w4.z, w4.w };
                        uint32_t ow[4];
                        #pragma unroll
                        for (int k = 0; k < 4; ++k) {
                            float x0, x1, w0, w1;
                            hix2_unpack_h2_word(xbw[p][k], x0, x1);
                            hix2_unpack_h2_word(ww[k], w0, w1);
                            ow[k] = hix2_pack_h2_bits((x0 * inv_rms) * (1.0f + w0), (x1 * inv_rms) * (1.0f + w1));
                        }
                        reinterpret_cast<G_PTR(uint4)>(out)[idx] = make_uint4(ow[0], ow[1], ow[2], ow[3]);
                    }
                }
                return;
            }
        } else if constexpr (MaxRegU4 == 1) {
            if (nv4 <= 256u) {
                uint4 xv = make_uint4(0u, 0u, 0u, 0u);
                float sq = 0.0f;
                if (tid < nv4) {
                    xv = reinterpret_cast<G_CPTR(uint4)>(x)[tid];
                    const uint32_t words[4] = { xv.x, xv.y, xv.z, xv.w };
                    #pragma unroll
                    for (int k = 0; k < 4; ++k) {
                        float a, b;
                        hix2_unpack_h2_word(words[k], a, b);
                        sq += a * a + b * b;
                    }
                }
                const float inv_rms = rsqrtf(hix2_block_sum_256_f32(sq, lds_red) / static_cast<float>(H) + eps);
                if (tid < nv4) {
                    const uint4 wv = reinterpret_cast<G_CPTR(uint4)>(w)[tid];
                    const uint32_t xw[4] = { xv.x, xv.y, xv.z, xv.w };
                    const uint32_t ww[4] = { wv.x, wv.y, wv.z, wv.w };
                    uint32_t ow[4];
                    #pragma unroll
                    for (int k = 0; k < 4; ++k) {
                        float x0, x1, w0, w1;
                        hix2_unpack_h2_word(xw[k], x0, x1);
                        hix2_unpack_h2_word(ww[k], w0, w1);
                        ow[k] = hix2_pack_h2_bits((x0 * inv_rms) * (1.0f + w0), (x1 * inv_rms) * (1.0f + w1));
                    }
                    reinterpret_cast<G_PTR(uint4)>(out)[tid] = make_uint4(ow[0], ow[1], ow[2], ow[3]);
                }
                return;
            }
        }

        if constexpr (MaxRegU4 != 1) {
            float sq = 0.0f;
            G_CPTR(uint4) x4 = reinterpret_cast<G_CPTR(uint4)>(x);
            for (uint32_t idx = tid; idx < nv4; idx += 256u) {
                const uint4 xv = x4[idx];
                const uint32_t words[4] = { xv.x, xv.y, xv.z, xv.w };
                #pragma unroll
                for (int k = 0; k < 4; ++k) {
                    float f0, f1;
                    hix2_unpack_h2_word(words[k], f0, f1);
                    sq += f0 * f0 + f1 * f1;
                }
            }
            const float inv_rms = rsqrtf(hix2_block_sum_256_f32(sq, lds_red) / static_cast<float>(H) + eps);
            G_CPTR(uint4) w4 = reinterpret_cast<G_CPTR(uint4)>(w);
            G_PTR(uint4) o4 = reinterpret_cast<G_PTR(uint4)>(out);
            for (uint32_t idx = tid; idx < nv4; idx += 256u) {
                const uint4 xv = x4[idx];
                const uint4 wv = w4[idx];
                const uint32_t xw[4] = { xv.x, xv.y, xv.z, xv.w };
                const uint32_t ww[4] = { wv.x, wv.y, wv.z, wv.w };
                uint32_t ow[4];
                #pragma unroll
                for (int k = 0; k < 4; ++k) {
                    float x0, x1, w0, w1;
                    hix2_unpack_h2_word(xw[k], x0, x1);
                    hix2_unpack_h2_word(ww[k], w0, w1);
                    ow[k] = hix2_pack_h2_bits((x0 * inv_rms) * (1.0f + w0), (x1 * inv_rms) * (1.0f + w1));
                }
                o4[idx] = make_uint4(ow[0], ow[1], ow[2], ow[3]);
            }
            return;
        }
    }

    float sq = 0.0f;
    for (uint32_t i = tid; i < H; i += 256u) {
        const float v = hix2_h_bits2f(x[i]);
        sq += v * v;
    }
    const float inv_rms = rsqrtf(hix2_block_sum_256_f32(sq, lds_red) / static_cast<float>(H) + eps);
    for (uint32_t i = tid; i < H; i += 256u) {
        const float v = hix2_h_bits2f(x[i]);
        const float gw = 1.0f + hix2_h_bits2f(w[i]);
        out[i] = hix2_f2h_bits((v * inv_rms) * gw);
    }
}

// HF LFM vectorized uint4 RMSNorm (+ optional residual add), H <= 2048, 16-byte aligned.
// Normalizes in fp32, rounds to fp16, then multiplies by weight.
__device__ __forceinline__ void kir_lfm3_rmsnorm_vec_256(
    G_CPTR(uint16_t) __restrict__ x,
    G_CPTR(uint16_t) __restrict__ w,
    G_CPTR(uint16_t) __restrict__ resid,
    G_PTR(uint16_t) __restrict__ out,
    uint32_t hidden,
    float eps,
    uint32_t tid,
    float* s_red) {
    const uint32_t nv4 = hidden >> 3;
    const bool active = tid < nv4;
    float xv[8];
    float sq = 0.0f;
    if (active) {
        const uint4 x4 = reinterpret_cast<G_CPTR(uint4)>(x)[tid];
        const uint32_t words[4] = { x4.x, x4.y, x4.z, x4.w };
        #pragma unroll
        for (int k = 0; k < 4; ++k) {
            hix2_unpack_h2_word(words[k], xv[2 * k], xv[2 * k + 1]);
            sq += xv[2 * k] * xv[2 * k] + xv[2 * k + 1] * xv[2 * k + 1];
        }
    }
    const float inv = rsqrtf(kir_block_sum_256_f32(sq, s_red) / static_cast<float>(hidden) + eps);
    if (active) {
        const uint4 w4 = reinterpret_cast<G_CPTR(uint4)>(w)[tid];
        const uint32_t ww[4] = { w4.x, w4.y, w4.z, w4.w };
        uint4 r4 = make_uint4(0u, 0u, 0u, 0u);
        if (resid != nullptr) r4 = reinterpret_cast<G_CPTR(uint4)>(resid)[tid];
        const uint32_t rw[4] = { r4.x, r4.y, r4.z, r4.w };
        uint32_t ow[4];
        #pragma unroll
        for (int k = 0; k < 4; ++k) {
            float w0, w1;
            hix2_unpack_h2_word(ww[k], w0, w1);
            float y0 = hix2_round_f16_f(xv[2 * k] * inv) * w0;
            float y1 = hix2_round_f16_f(xv[2 * k + 1] * inv) * w1;
            if (resid != nullptr) {
                float r0, r1;
                hix2_unpack_h2_word(rw[k], r0, r1);
                y0 = hix2_round_f16_f(y0) + r0;
                y1 = hix2_round_f16_f(y1) + r1;
            }
            ow[k] = hix2_pack_h2_bits(y0, y1);
        }
        reinterpret_cast<G_PTR(uint4)>(out)[tid] = make_uint4(ow[0], ow[1], ow[2], ow[3]);
    }
}

// HF LFM vectorized uint4 fused sandwich boundary:
//   resid_out = round_f16(round_f16(x * inv1) * wp) + resid_in
//   out       = round_f16(resid_out * inv2) * wn
__device__ __forceinline__ void kir_lfm3_post_add_rmsnorm_vec_256(
    G_CPTR(uint16_t) __restrict__ x,
    G_CPTR(uint16_t) __restrict__ wp,
    G_CPTR(uint16_t) __restrict__ resid_in,
    G_PTR(uint16_t) __restrict__ resid_out,
    G_CPTR(uint16_t) __restrict__ wn,
    G_PTR(uint16_t) __restrict__ g_out,
    uint4* s_out,
    uint32_t hidden,
    float eps,
    uint32_t tid,
    float* s_red) {
    const uint32_t nv4 = hidden >> 3;
    const bool active = tid < nv4;
    float xv[8];
    float sq1 = 0.0f;
    if (active) {
        const uint4 x4 = reinterpret_cast<G_CPTR(uint4)>(x)[tid];
        const uint32_t words[4] = { x4.x, x4.y, x4.z, x4.w };
        #pragma unroll
        for (int k = 0; k < 4; ++k) {
            hix2_unpack_h2_word(words[k], xv[2 * k], xv[2 * k + 1]);
            sq1 += xv[2 * k] * xv[2 * k] + xv[2 * k + 1] * xv[2 * k + 1];
        }
    }
    const float inv1 = rsqrtf(kir_block_sum_256_f32(sq1, s_red) / static_cast<float>(hidden) + eps);
    float sq2 = 0.0f;
    if (active) {
        const uint4 wp4 = reinterpret_cast<G_CPTR(uint4)>(wp)[tid];
        const uint4 r4 = reinterpret_cast<G_CPTR(uint4)>(resid_in)[tid];
        const uint32_t wpw[4] = { wp4.x, wp4.y, wp4.z, wp4.w };
        const uint32_t rw[4] = { r4.x, r4.y, r4.z, r4.w };
        uint32_t hw[4];
        #pragma unroll
        for (int k = 0; k < 4; ++k) {
            float w0, w1, r0, r1;
            hix2_unpack_h2_word(wpw[k], w0, w1);
            hix2_unpack_h2_word(rw[k], r0, r1);
            const float y0 = hix2_round_f16_f(hix2_round_f16_f(xv[2 * k] * inv1) * w0) + r0;
            const float y1 = hix2_round_f16_f(hix2_round_f16_f(xv[2 * k + 1] * inv1) * w1) + r1;
            hw[k] = hix2_pack_h2_bits(y0, y1);
            hix2_unpack_h2_word(hw[k], xv[2 * k], xv[2 * k + 1]);
            sq2 += xv[2 * k] * xv[2 * k] + xv[2 * k + 1] * xv[2 * k + 1];
        }
        if (resid_out != nullptr) {
            reinterpret_cast<G_PTR(uint4)>(resid_out)[tid] = make_uint4(hw[0], hw[1], hw[2], hw[3]);
        }
    }
    const float inv2 = rsqrtf(kir_block_sum_256_f32(sq2, s_red) / static_cast<float>(hidden) + eps);
    if (active) {
        const uint4 wn4 = reinterpret_cast<G_CPTR(uint4)>(wn)[tid];
        const uint32_t wnw[4] = { wn4.x, wn4.y, wn4.z, wn4.w };
        uint32_t ow[4];
        #pragma unroll
        for (int k = 0; k < 4; ++k) {
            float w0, w1;
            hix2_unpack_h2_word(wnw[k], w0, w1);
            ow[k] = hix2_pack_h2_bits(hix2_round_f16_f(xv[2 * k] * inv2) * w0, hix2_round_f16_f(xv[2 * k + 1] * inv2) * w1);
        }
        const uint4 res = make_uint4(ow[0], ow[1], ow[2], ow[3]);
        if (s_out != nullptr) s_out[tid] = res;
        if (g_out != nullptr) reinterpret_cast<G_PTR(uint4)>(g_out)[tid] = res;
    }
    if (s_out != nullptr) __syncthreads();
}

// Plain RMSNorm reduction + store from fp32 source to saturated fp16 output on 256-thread CTA.
__device__ __forceinline__ void kir_rmsnorm_f32_store_f16_sat_256(
    G_CPTR(float) src,
    G_CPTR(uint16_t) nw,
    G_PTR(uint16_t) out,
    float sq,
    uint32_t H,
    float eps,
    uint32_t tid,
    float* lds_red) {
    const float inv_rms = rsqrtf(hix2_block_sum_256_f32(sq, lds_red) / static_cast<float>(H) + eps);
    for (uint32_t i = tid; i < H; i += 256u) {
        out[i] = hix2_f2h_sat_bits((src[i] * inv_rms) * hix2_h_bits2f(nw[i]));
    }
}

// 2D axial half-rotate RoPE on a single (tid, tid + half) pair in-place.
// UsePowf=true preserves exact 1/powf(theta, 2*k/32) used by LFM3 vision.
template <bool UsePowf = false>
__device__ __forceinline__ void kir_axial_2d_rope_f16(
    G_PTR(uint16_t) p,
    uint32_t tid,
    uint32_t half,
    float pos,
    float rope_theta,
    float x0,
    float x1) {
    const uint32_t qtr = half >> 1;
    const uint32_t k = (tid < qtr) ? tid : (tid - qtr);
    const float inv_freq = UsePowf
        ? (1.0f / powf(rope_theta, static_cast<float>(2u * k) / static_cast<float>(half)))
        : exp2f((-2.0f * static_cast<float>(k) / static_cast<float>(half)) * log2f(rope_theta));
    float sn = 0.0f, cs = 0.0f;
    sincosf(pos * inv_freq, &sn, &cs);
    p[tid] = hix2_f2h_bits(x0 * cs - x1 * sn);
    p[tid + half] = hix2_f2h_bits(x1 * cs + x0 * sn);
}

// Wave32 per-head Q/K RMSNorm + zero-tail partial half-rotate RoPE (LFM3 attention prep).
template <bool AllowUnalignedV = false>
__device__ __forceinline__ void kir_lfm3_qk_prep_head_w32(
    G_CPTR(uint16_t) __restrict__ q,
    G_CPTR(uint16_t) __restrict__ k,
    G_CPTR(uint16_t) __restrict__ v,
    G_CPTR(uint16_t) __restrict__ q_norm_w,
    G_CPTR(uint16_t) __restrict__ k_norm_w,
    G_PTR(uint16_t) __restrict__ q_out,
    G_PTR(uint16_t) __restrict__ k_cache,
    G_PTR(uint16_t) __restrict__ v_cache,
    G_CPTR(int32_t) __restrict__ block_table,
    uint32_t page_size,
    uint32_t pos,
    uint32_t sq,
    uint32_t h,
    uint32_t lane,
    uint32_t n_q,
    uint32_t n_kv,
    uint32_t head_dim,
    uint32_t rope_angles,
    float rope_theta,
    float eps,
    uint32_t page_mask = 0u) {
    using u32x4_t = uint32_t __attribute__((ext_vector_type(4)));
    const uint32_t kind = h < n_q ? 0u : (h < n_q + n_kv ? 1u : 2u);
    const uint32_t hh = kind == 0u ? h : (kind == 1u ? h - n_q : h - n_q - n_kv);
    G_CPTR(uint16_t) src = (kind == 0u ? q : (kind == 1u ? k : v)) +
        (static_cast<uint64_t>(sq) * (kind == 0u ? n_q : n_kv) + hh) * head_dim;
    const uint32_t pg = pos / page_size;
    const uint64_t blk_slot = static_cast<uint64_t>(
        block_table[page_mask ? (pg & page_mask) : pg] * static_cast<int32_t>(page_size) + static_cast<int32_t>(pos % page_size));
    const uint64_t slot = blk_slot * n_kv * head_dim + static_cast<uint64_t>(hh) * head_dim;

    if (kind == 2u) {
        if (!AllowUnalignedV ||
            ((head_dim & 7u) == 0u && ((reinterpret_cast<uint64_t>(src) | reinterpret_cast<uint64_t>(v_cache + slot)) & 15ull) == 0ull)) {
            const uint32_t nv4 = head_dim >> 3;
            for (uint32_t c = lane; c < nv4; c += 32u) {
                reinterpret_cast<G_PTR(u32x4_t)>(v_cache + slot)[c] = reinterpret_cast<G_CPTR(u32x4_t)>(src)[c];
            }
            return;
        }
        for (uint32_t d = lane; d < head_dim; d += 32u) v_cache[slot + d] = src[d];
        return;
    }

    G_CPTR(uint16_t) nw = kind == 0u ? q_norm_w : k_norm_w;
    const uint32_t half = head_dim / 2u;
    float a0[2] = {0.0f, 0.0f};
    float a1[2] = {0.0f, 0.0f};
    float sqv = 0.0f;
    #pragma unroll
    for (uint32_t j = 0; j < 2u; ++j) {
        const uint32_t i = lane + 32u * j;
        if (i < half) {
            a0[j] = hix2_h_bits2f(src[i]);
            a1[j] = hix2_h_bits2f(src[i + half]);
            sqv += a0[j] * a0[j] + a1[j] * a1[j];
        }
    }
    const float inv = rsqrtf(hix2_wave_sum_f32(sqv) / static_cast<float>(head_dim) + eps);
    const float neg2_log2_theta_over_hd = (-2.0f / static_cast<float>(head_dim)) * log2f(rope_theta);
    G_PTR(uint16_t) dst = kind == 0u ? (q_out + (static_cast<uint64_t>(sq) * n_q + hh) * head_dim) : (k_cache + slot);
    #pragma unroll
    for (uint32_t j = 0; j < 2u; ++j) {
        const uint32_t i = lane + 32u * j;
        if (i < half) {
            const float x0 = hix2_round_f16_f(hix2_round_f16_f(a0[j] * inv) * hix2_h_bits2f(nw[i]));
            const float x1 = hix2_round_f16_f(hix2_round_f16_f(a1[j] * inv) * hix2_h_bits2f(nw[i + half]));
            float cs = 1.0f, sn = 0.0f;
            if (i < rope_angles) {
                const float freq = exp2f(static_cast<float>(i) * neg2_log2_theta_over_hd);
                const float ang = static_cast<float>(pos) * freq;
                sincosf(ang, &sn, &cs);
                cs = hix2_round_f16_f(cs);
                sn = hix2_round_f16_f(sn);
            }
            dst[i] = hix2_f2h_bits(x0 * cs - x1 * sn);
            dst[i + half] = hix2_f2h_bits(x1 * cs + x0 * sn);
        }
    }
}

// Register-resident per-head RMSNorm + gate + Rademacher + FWHT-128 + INT8 quant
// for h_v <= 16 on a 256-thread Wave32 CTA (eliminates the 16 KiB LDS tile round-trip).
template <typename GateElemFn, typename PackI8x4Fn>
__device__ __forceinline__ void kir_norm_gate_fwht_h16_256(
    uint32_t t,
    uint32_t tid,
    uint32_t h_v,
    uint32_t col_off,
    uint32_t seed,
    float eps,
    const float (&nw4)[4],
    G_CPTR(float) y_raw_t,
    G_CPTR(uint16_t) z_t,
    G_CPTR(uint16_t) ics,
    G_PTR(int8_t) out_i8_t,
    G_PTR(float) out_sc,
    float* s_am,
    GateElemFn&& gate_elem_fn,
    PackI8x4Fn&& pack_i8x4_fn) {
    const uint32_t wave = tid >> 5;
    const uint32_t lane = tid & 31u;
    const bool has0 = (wave < h_v);
    const bool has1 = (wave + 8u < h_v);
    const uint32_t c0 = wave * 128u + lane * 4u;
    const uint32_t c1 = (wave + 8u) * 128u + lane * 4u;

    float4 y4_0 = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    uint2 z_u2_0 = make_uint2(0u, 0u);
    float4 y4_1 = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    uint2 z_u2_1 = make_uint2(0u, 0u);
    if (has0) {
        y4_0 = *reinterpret_cast<G_CPTR(float4)>(y_raw_t + c0);
        z_u2_0 = *reinterpret_cast<G_CPTR(uint2)>(z_t + c0);
    }
    if (has1) {
        y4_1 = *reinterpret_cast<G_CPTR(float4)>(y_raw_t + c1);
        z_u2_1 = *reinterpret_cast<G_CPTR(uint2)>(z_t + c1);
    }

    auto proc_head = [&](const float4& y4, const uint2& z_u2, uint32_t base_c, float (&out_r)[4], float& am) {
        const float sq = hix2_wave_sum_f32(y4.x * y4.x + y4.y * y4.y + y4.z * y4.z + y4.w * y4.w);
        const float inv_rms = rsqrtf(sq / 128.0f + eps);
        const uint16_t* z_h = reinterpret_cast<const uint16_t*>(&z_u2);
        const float y_arr[4] = { y4.x, y4.y, y4.z, y4.w };
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            const uint16_t out_h = gate_elem_fn(y_arr[i], inv_rms, nw4[i], hix2_h_bits2f(z_h[i]));
            float v = hix2_h_bits2f(out_h);
            const uint32_t c = base_c + static_cast<uint32_t>(i);
            if (ics != nullptr) v *= hix2_h_bits2f(ics[c]);
            out_r[i] = v * hix2_rademacher_sign(seed, col_off + c);
        }
        hix2_fwht128_wave32_regs(out_r, lane);
        #pragma unroll
        for (int i = 0; i < 4; ++i) am = fmaxf(am, fabsf(out_r[i]));
    };

    float am = 0.0f;
    float r0[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    float r1[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    if (has0) proc_head(y4_0, z_u2_0, c0, r0, am);
    if (has1) proc_head(y4_1, z_u2_1, c1, r1, am);

    am = hix2_wave_max_f32(am);
    if (lane == 0u) s_am[wave] = am;
    __syncthreads();

    float tok_am = s_am[0];
    #pragma unroll
    for (int i = 1; i < 8; ++i) tok_am = fmaxf(tok_am, s_am[i]);
    const float inv = (tok_am > 0.0f) ? (127.0f / tok_am) : 0.0f;
    if (has0) {
        *reinterpret_cast<G_PTR(uint32_t)>(out_i8_t + c0) = pack_i8x4_fn(r0[0], r0[1], r0[2], r0[3], inv);
    }
    if (has1) {
        *reinterpret_cast<G_PTR(uint32_t)>(out_i8_t + c1) = pack_i8x4_fn(r1[0], r1[1], r1[2], r1[3], inv);
    }
    if (tid == 0u) out_sc[t] = tok_am * (1.0f / 127.0f);
}

} // namespace hix2_kir
