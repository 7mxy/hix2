#pragma once

#include "hix2_common.h"

namespace hix2_kir {

// 32x32 block-lower-triangular unit-diagonal Schur inversion in LDS:
//   input:  s_m[32][LdM] strictly lower triangular (L)
//   output: s_m[32][LdM] = (I + L)^(-1) (unit lower triangular, FP32)
// Assumes 256 threads (8 waves x 32 lanes). Uses 4 waves for 8x8 diagonal
// blocks while waves 4..7 run `epilogue_fn(wave - 4u, lane)` concurrently.
template <uint32_t LdM, typename EpilogueFn>
__device__ __forceinline__ void gdn_chunk_schur_inv_32(
    float (*s_m)[LdM],
    uint32_t tid,
    uint32_t wave,
    uint32_t lane,
    EpilogueFn&& epilogue_fn) {
    if (wave < 4u) {
        const uint32_t row_off = wave * 8u;
        if (lane < 8u) s_m[row_off + lane][row_off + lane] = 1.0f;
        asm volatile("s_waitcnt lgkmcnt(0)" ::: "memory");
        for (uint32_t i = 1u; i < 8u; ++i) {
            if (lane < i) {
                const uint32_t r = row_off + i;
                const uint32_t c = row_off + lane;
                float acc = -s_m[r][c];
                for (uint32_t m = lane + 1u; m < i; ++m) {
                    acc -= s_m[r][row_off + m] * s_m[row_off + m][c];
                }
                s_m[r][c] = acc;
            }
            asm volatile("s_waitcnt lgkmcnt(0)" ::: "memory");
        }
    } else {
        epilogue_fn(wave - 4u, lane);
    }
    kir_lds_barrier();

    if (tid < 128u) {
        const uint32_t blk = tid >> 6;
        const uint32_t r = (tid >> 3) & 7u;
        const uint32_t c = tid & 7u;
        const uint32_t row_src = (blk == 0u) ? 8u : 24u;
        const uint32_t col_src = (blk == 0u) ? 0u : 16u;
        float x = 0.0f;
        #pragma unroll
        for (uint32_t k = 0u; k < 8u; ++k) {
            x += s_m[row_src + r][col_src + k] * s_m[col_src + k][col_src + c];
        }
        s_m[blk * 8u + r][16u + c] = x;
    }
    kir_lds_barrier();

    if (tid < 128u) {
        const uint32_t blk = tid >> 6;
        const uint32_t r = (tid >> 3) & 7u;
        const uint32_t c = tid & 7u;
        const uint32_t row_src = (blk == 0u) ? 8u : 24u;
        const uint32_t col_src = (blk == 0u) ? 0u : 16u;
        float t_val = 0.0f;
        #pragma unroll
        for (uint32_t k = 0u; k < 8u; ++k) {
            t_val -= s_m[row_src + r][row_src + k] * s_m[blk * 8u + k][16u + c];
        }
        s_m[row_src + r][col_src + c] = t_val;
    }
    kir_lds_barrier();

    {
        const uint32_t r = tid >> 4;
        const uint32_t c = tid & 15u;
        float x = 0.0f;
        #pragma unroll
        for (uint32_t k = 0u; k < 16u; ++k) {
            x += s_m[16u + r][k] * s_m[k][c];
        }
        s_m[r][16u + c] = x;
    }
    kir_lds_barrier();

    {
        const uint32_t r = tid >> 4;
        const uint32_t c = tid & 15u;
        float t_val = 0.0f;
        #pragma unroll
        for (uint32_t k = 0u; k < 16u; ++k) {
            t_val -= s_m[16u + r][16u + k] * s_m[k][16u + c];
        }
        s_m[16u + r][c] = t_val;
    }
    kir_lds_barrier();
}

// Pack a 32x32 FP32 lower-triangular matrix A[r][c] into half2 pairs
// s_a_h2[r][j/2] = half2(A[r][j]*inv_s, A[r][j+1]*inv_s) with a single
// block-wide amax scale so dynamic ranges outside FP16 stay exact.
// Split into reduce (before shared barrier) + pack (after shared barrier) so
// callers can fuse the barrier with `gdn_chunk_scale_reg32x128_reduce`.
template <uint32_t LdA>
__device__ __forceinline__ void gdn_chunk_pack_a32_reduce(
    const float (*s_a)[LdA],
    float* s_red8,
    uint32_t tid,
    uint32_t wave,
    uint32_t lane) {
    float amax = 0.0f;
    #pragma unroll
    for (uint32_t it = 0u; it < 4u; ++it) {
        const uint32_t idx = tid + it * 256u;
        const uint32_t r = idx >> 5;
        const uint32_t c = idx & 31u;
        const float v = (c <= r) ? fabsf(s_a[r][c]) : 0.0f;
        amax = fmaxf(amax, v);
    }
    amax = hix2_wave_max_f32(amax);
    if (lane == 0u) s_red8[wave] = amax;
}

template <uint32_t LdA>
__device__ __forceinline__ float gdn_chunk_pack_a32_finish(
    const float (*s_a)[LdA],
    uint32_t (*s_a_h2)[16],
    const float* s_red8,
    uint32_t tid) {
    float m_all = 0.0f;
    #pragma unroll
    for (uint32_t w = 0u; w < 8u; ++w) m_all = fmaxf(m_all, s_red8[w]);
    if (m_all == 0.0f) return 0.0f;
    if (!(m_all > 1.0e-30f && m_all < 1.0e30f)) return -1.0f;
    const float inv_s = 1.0f / m_all;
    #pragma unroll
    for (uint32_t it = 0u; it < 2u; ++it) {
        const uint32_t idx = tid + it * 256u;
        const uint32_t r = idx >> 4;
        const uint32_t jp = idx & 15u;
        const uint32_t j = jp * 2u;
        const float a0 = (j <= r) ? (s_a[r][j] * inv_s) : 0.0f;
        const float a1 = (j + 1u <= r) ? (s_a[r][j + 1u] * inv_s) : 0.0f;
        s_a_h2[r][jp] = hix2_pack_h2_bits(a0, a1);
    }
    return m_all;
}

// Lower-triangular 32x32 @ 32x128 matmul using v_dot2_f32_f16 (half2).
// Wave w owns adjacent row pairs:
//   row_a = {2*w, 2*w+1}      (0..15)  -> jp in [0, w]
//   row_b = {30-2*w, 31-2*w}  (16..31) -> jp in [0, 15-w]
// Total jp iterations per wave = (w+1) + (16-w) = 17, perfectly load-balanced
// across all 8 waves, with 128-bit ds_write_b128 packing into s_b_t!
__device__ __forceinline__ void gdn_chunk_mm32x128_dot2_adj(
    const uint32_t (*s_a_h2)[16],
    const uint32_t (*s_b_t)[32][4],
    uint32_t wave,
    uint32_t lane,
    uint32_t c_len,
    float unscale,
    f32x4 (&suma)[2],
    f32x4 (&sumb)[2]) {
    const uint32_t ra0 = wave * 2u;
    const uint32_t ra1 = ra0 + 1u;
    const uint32_t rb0 = 30u - wave * 2u;
    const uint32_t rb1 = rb0 + 1u;
    const uint32_t max_jp = (c_len > 0u) ? ((c_len - 1u) >> 1) : 0u;
    const uint32_t jp_a = (wave < max_jp) ? wave : max_jp;
    const uint32_t jp_b_raw = 15u - wave;
    const uint32_t jp_b = (jp_b_raw < max_jp) ? jp_b_raw : max_jp;
    const uint32_t jp_both = (ra0 < c_len) ? jp_a : 0u;
    const bool do_a = (ra0 < c_len);
    const bool do_b = (rb0 < c_len);
    if (do_a && do_b) {
        #pragma nounroll
        for (uint32_t jp = 0u; jp <= jp_both; ++jp) {
            const uint4 bv = *reinterpret_cast<const uint4*>(&s_b_t[jp][lane][0]);
            const uint32_t a00 = s_a_h2[ra0][jp];
            const uint32_t a01 = s_a_h2[ra1][jp];
            const uint32_t b00 = s_a_h2[rb0][jp];
            const uint32_t b01 = s_a_h2[rb1][jp];
            __builtin_amdgcn_sched_barrier(0);
            suma[0][0] = hix2_dot2_u32(a00, bv.x, suma[0][0]);
            suma[0][1] = hix2_dot2_u32(a00, bv.y, suma[0][1]);
            suma[0][2] = hix2_dot2_u32(a00, bv.z, suma[0][2]);
            suma[0][3] = hix2_dot2_u32(a00, bv.w, suma[0][3]);
            suma[1][0] = hix2_dot2_u32(a01, bv.x, suma[1][0]);
            suma[1][1] = hix2_dot2_u32(a01, bv.y, suma[1][1]);
            suma[1][2] = hix2_dot2_u32(a01, bv.z, suma[1][2]);
            suma[1][3] = hix2_dot2_u32(a01, bv.w, suma[1][3]);
            sumb[0][0] = hix2_dot2_u32(b00, bv.x, sumb[0][0]);
            sumb[0][1] = hix2_dot2_u32(b00, bv.y, sumb[0][1]);
            sumb[0][2] = hix2_dot2_u32(b00, bv.z, sumb[0][2]);
            sumb[0][3] = hix2_dot2_u32(b00, bv.w, sumb[0][3]);
            sumb[1][0] = hix2_dot2_u32(b01, bv.x, sumb[1][0]);
            sumb[1][1] = hix2_dot2_u32(b01, bv.y, sumb[1][1]);
            sumb[1][2] = hix2_dot2_u32(b01, bv.z, sumb[1][2]);
            sumb[1][3] = hix2_dot2_u32(b01, bv.w, sumb[1][3]);
        }
        #pragma nounroll
        for (uint32_t jp = jp_both + 1u; jp <= jp_b; ++jp) {
            const uint4 bv = *reinterpret_cast<const uint4*>(&s_b_t[jp][lane][0]);
            const uint32_t b00 = s_a_h2[rb0][jp];
            const uint32_t b01 = s_a_h2[rb1][jp];
            __builtin_amdgcn_sched_barrier(0);
            sumb[0][0] = hix2_dot2_u32(b00, bv.x, sumb[0][0]);
            sumb[0][1] = hix2_dot2_u32(b00, bv.y, sumb[0][1]);
            sumb[0][2] = hix2_dot2_u32(b00, bv.z, sumb[0][2]);
            sumb[0][3] = hix2_dot2_u32(b00, bv.w, sumb[0][3]);
            sumb[1][0] = hix2_dot2_u32(b01, bv.x, sumb[1][0]);
            sumb[1][1] = hix2_dot2_u32(b01, bv.y, sumb[1][1]);
            sumb[1][2] = hix2_dot2_u32(b01, bv.z, sumb[1][2]);
            sumb[1][3] = hix2_dot2_u32(b01, bv.w, sumb[1][3]);
        }
    } else if (do_a) {
        #pragma nounroll
        for (uint32_t jp = 0u; jp <= jp_a; ++jp) {
            const uint4 bv = *reinterpret_cast<const uint4*>(&s_b_t[jp][lane][0]);
            const uint32_t a00 = s_a_h2[ra0][jp];
            const uint32_t a01 = s_a_h2[ra1][jp];
            __builtin_amdgcn_sched_barrier(0);
            suma[0][0] = hix2_dot2_u32(a00, bv.x, suma[0][0]);
            suma[0][1] = hix2_dot2_u32(a00, bv.y, suma[0][1]);
            suma[0][2] = hix2_dot2_u32(a00, bv.z, suma[0][2]);
            suma[0][3] = hix2_dot2_u32(a00, bv.w, suma[0][3]);
            suma[1][0] = hix2_dot2_u32(a01, bv.x, suma[1][0]);
            suma[1][1] = hix2_dot2_u32(a01, bv.y, suma[1][1]);
            suma[1][2] = hix2_dot2_u32(a01, bv.z, suma[1][2]);
            suma[1][3] = hix2_dot2_u32(a01, bv.w, suma[1][3]);
        }
    }
    #pragma unroll
    for (uint32_t p = 0u; p < 2u; ++p) {
        suma[p] *= unscale;
        sumb[p] *= unscale;
    }
}

__device__ __forceinline__ void gdn_chunk_scale_reg_reduce(
    const f32x4 (&r0)[2],
    const f32x4 (&r1)[2],
    float* s_red8,
    uint32_t wave,
    uint32_t lane) {
    float am = 0.0f;
    #pragma unroll
    for (uint32_t p = 0u; p < 2u; ++p) {
        #pragma unroll
        for (uint32_t c = 0u; c < 4u; ++c) {
            am = fmaxf(am, fabsf(r0[p][c]));
            am = fmaxf(am, fabsf(r1[p][c]));
        }
    }
    am = hix2_wave_max_f32(am);
    if (lane == 0u) s_red8[wave] = am;
}

__device__ __forceinline__ float gdn_chunk_scale_reg_finish(const float* s_red8) {
    float m_all = 0.0f;
    #pragma unroll
    for (uint32_t w = 0u; w < 8u; ++w) m_all = fmaxf(m_all, s_red8[w]);
    if (m_all == 0.0f) return 0.0f;
    if (!(m_all > 1.0e-30f && m_all < 1.0e30f)) return -1.0f;
    return m_all;
}

__device__ __forceinline__ void gdn_chunk_scale_u2_reduce(
    const uint2 (&u)[4],
    float* s_red8,
    uint32_t wave,
    uint32_t lane) {
    float am = 0.0f;
    #pragma unroll
    for (uint32_t r = 0u; r < 4u; ++r) {
        float x0, x1, x2, x3;
        hix2_unpack_h2_word(u[r].x, x0, x1);
        hix2_unpack_h2_word(u[r].y, x2, x3);
        am = fmaxf(am, fmaxf(fabsf(x0), fabsf(x1)));
        am = fmaxf(am, fmaxf(fabsf(x2), fabsf(x3)));
    }
    am = hix2_wave_max_f32(am);
    if (lane == 0u) s_red8[wave] = am;
}

// Single 128-bit ds_write_b128 packing adjacent row pair (r0, r0+1) into s_b_t[jp][lane][0..3].
__device__ __forceinline__ void gdn_chunk_store_bt_pair_h2(
    uint32_t (*s_b_t)[32][4],
    uint32_t lane,
    uint32_t jp,
    bool act0,
    bool act1,
    const f32x4& v0,
    const f32x4& v1,
    float inv_s) {
    const f32x4 z{0.0f, 0.0f, 0.0f, 0.0f};
    const f32x4 a = act0 ? (v0 * inv_s) : z;
    const f32x4 b = act1 ? (v1 * inv_s) : z;
    *reinterpret_cast<uint4*>(&s_b_t[jp][lane][0]) = make_uint4(
        hix2_pack_h2_bits(a[0], b[0]),
        hix2_pack_h2_bits(a[1], b[1]),
        hix2_pack_h2_bits(a[2], b[2]),
        hix2_pack_h2_bits(a[3], b[3]));
}

__device__ __forceinline__ void gdn_chunk_store_bt_pair_u2(
    uint32_t (*s_b_t)[32][4],
    uint32_t lane,
    uint32_t jp,
    bool act0,
    bool act1,
    const uint2& u0,
    const uint2& u1,
    float inv_s) {
    float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
    float b0 = 0.0f, b1 = 0.0f, b2 = 0.0f, b3 = 0.0f;
    if (act0) {
        hix2_unpack_h2_word(u0.x, a0, a1);
        hix2_unpack_h2_word(u0.y, a2, a3);
        a0 *= inv_s; a1 *= inv_s; a2 *= inv_s; a3 *= inv_s;
    }
    if (act1) {
        hix2_unpack_h2_word(u1.x, b0, b1);
        hix2_unpack_h2_word(u1.y, b2, b3);
        b0 *= inv_s; b1 *= inv_s; b2 *= inv_s; b3 *= inv_s;
    }
    *reinterpret_cast<uint4*>(&s_b_t[jp][lane][0]) = make_uint4(
        hix2_pack_h2_bits(a0, b0),
        hix2_pack_h2_bits(a1, b1),
        hix2_pack_h2_bits(a2, b2),
        hix2_pack_h2_bits(a3, b3));
}

}  // namespace hix2_kir
