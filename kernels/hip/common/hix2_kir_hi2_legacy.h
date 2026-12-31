#pragma once
// HIX2-KIR Unified Legacy HI2 Engine (HI2 v4.1 + HI2 v5.0)
//
// Provides compile-time decode traits (`Hi2V4Fp16Trait`, `Hi2V4Int8Trait`,
// `Hi2V5Int8Trait`), zero-branch inner K-loops, shared FWHT+quantization,
// shared GEMV (`single`, `splitk`, `cta_sk`, `grouped`, `conv_silu`), and
// shared tiled prefill GEMM (`a8`, `a16`, `bm16`, `bm32`, `bm64`, `splitk`).

#include "hix2_abi.h"
#include "hix2_common.h"
#include "hix2_fwht.h"
#include "hix2_kir_quant.h"
#include "hix2_kir_sched.h"
#include "hix2_wmma.h"

namespace hix2_kir {

template <bool C, typename T, typename F>
struct KirCond {
    using type = T;
};
template <typename T, typename F>
struct KirCond<false, T, F> {
    using type = F;
};
template <bool C, typename T, typename F>
using kir_cond_t = typename KirCond<C, T, F>::type;

// ---------------------------------------------------------------------------
// 1. Shared Low-Level Codebook Unpackers, SLC Loads & FWHT Rotations
// ---------------------------------------------------------------------------

__device__ __forceinline__ uint32_t hi2_v4_decode_i3_pair(
    const uint32_t m2,
    const uint32_t s2,
    const uint32_t pos_lo,
    const uint32_t pos_hi,
    const uint32_t neg_lo,
    const uint32_t neg_hi) {
    const uint32_t m0 = m2 & 3u;
    const uint32_t m1 = (m2 >> 2) & 3u;
    const uint32_t m_sel = m0 | ((m0 + 4u) << 8) | (m1 << 16) | ((m1 + 4u) << 24);
    const uint32_t p = hix2_v_perm_u32(pos_hi, pos_lo, m_sel);
    const uint32_t n = hix2_v_perm_u32(neg_hi, neg_lo, m_sel);
    const uint32_t s_sel = 0x03020100u | ((s2 & 1u) * 0x0404u) |
                           ((s2 & 2u) << 17) | ((s2 & 2u) << 25);
    return hix2_v_perm_u32(n, p, s_sel);
}

__device__ __forceinline__ uint32_t hi2_v4_decode_i3_pair_sym(
    const uint32_t m2,
    const uint32_t s2,
    const uint32_t pos_lo,
    const uint32_t pos_hi) {
    const uint32_t m0 = m2 & 3u;
    const uint32_t m1 = (m2 >> 2) & 3u;
    const uint32_t m_sel = m0 | ((m0 + 4u) << 8) | (m1 << 16) | ((m1 + 4u) << 24);
    const uint32_t p = hix2_v_perm_u32(pos_hi, pos_lo, m_sel);
    const uint32_t sign_xor = ((s2 & 1u) << 15) | ((s2 & 2u) << 30);
    return p ^ sign_xor;
}

__device__ __forceinline__ void hi2_v4_decode8_i3(
    const uint32_t w,
    const uint32_t s16,
    const bool sym,
    const uint32_t pos_lo,
    const uint32_t pos_hi,
    const uint32_t neg_lo,
    const uint32_t neg_hi,
    uint32_t (&d)[8]) {
    if (sym) {
        #pragma unroll
        for (int i = 0; i < 8; ++i) {
            d[i] = hi2_v4_decode_i3_pair_sym(w >> (4 * i), s16 >> (2 * i), pos_lo, pos_hi);
        }
    } else {
        #pragma unroll
        for (int i = 0; i < 8; ++i) {
            d[i] = hi2_v4_decode_i3_pair(w >> (4 * i), s16 >> (2 * i), pos_lo, pos_hi, neg_lo, neg_hi);
        }
    }
}

__device__ __forceinline__ float hi2_v4_dot8_decoded(
    const uint32_t (&d)[8],
    const uint4 xa,
    const uint4 xb,
    float acc) {
    acc = hix2_dot2_u32(d[0], xa.x, acc);
    acc = hix2_dot2_u32(d[1], xa.y, acc);
    acc = hix2_dot2_u32(d[2], xa.z, acc);
    acc = hix2_dot2_u32(d[3], xa.w, acc);
    acc = hix2_dot2_u32(d[4], xb.x, acc);
    acc = hix2_dot2_u32(d[5], xb.y, acc);
    acc = hix2_dot2_u32(d[6], xb.z, acc);
    acc = hix2_dot2_u32(d[7], xb.w, acc);
    return acc;
}

__device__ __forceinline__ float hi2_v4_dot8_i3_perm(
    const uint32_t w,
    const uint32_t s16,
    const uint4 xa,
    const uint4 xb,
    const uint32_t pos_lo,
    const uint32_t pos_hi,
    const uint32_t neg_lo,
    const uint32_t neg_hi,
    float acc) {
    acc = hix2_dot2_u32(hi2_v4_decode_i3_pair(w, s16, pos_lo, pos_hi, neg_lo, neg_hi), xa.x, acc);
    acc = hix2_dot2_u32(hi2_v4_decode_i3_pair(w >> 4, s16 >> 2, pos_lo, pos_hi, neg_lo, neg_hi), xa.y, acc);
    acc = hix2_dot2_u32(hi2_v4_decode_i3_pair(w >> 8, s16 >> 4, pos_lo, pos_hi, neg_lo, neg_hi), xa.z, acc);
    acc = hix2_dot2_u32(hi2_v4_decode_i3_pair(w >> 12, s16 >> 6, pos_lo, pos_hi, neg_lo, neg_hi), xa.w, acc);
    __builtin_amdgcn_sched_barrier(0);
    acc = hix2_dot2_u32(hi2_v4_decode_i3_pair(w >> 16, s16 >> 8, pos_lo, pos_hi, neg_lo, neg_hi), xb.x, acc);
    acc = hix2_dot2_u32(hi2_v4_decode_i3_pair(w >> 20, s16 >> 10, pos_lo, pos_hi, neg_lo, neg_hi), xb.y, acc);
    acc = hix2_dot2_u32(hi2_v4_decode_i3_pair(w >> 24, s16 >> 12, pos_lo, pos_hi, neg_lo, neg_hi), xb.z, acc);
    acc = hix2_dot2_u32(hi2_v4_decode_i3_pair(w >> 28, s16 >> 14, pos_lo, pos_hi, neg_lo, neg_hi), xb.w, acc);
    return acc;
}

__device__ __forceinline__ float hi2_v4_dot8_i3_perm_sym(
    const uint32_t w,
    const uint32_t s16,
    const uint4 xa,
    const uint4 xb,
    const uint32_t pos_lo,
    const uint32_t pos_hi,
    float acc) {
    acc = hix2_dot2_u32(hi2_v4_decode_i3_pair_sym(w, s16, pos_lo, pos_hi), xa.x, acc);
    acc = hix2_dot2_u32(hi2_v4_decode_i3_pair_sym(w >> 4, s16 >> 2, pos_lo, pos_hi), xa.y, acc);
    acc = hix2_dot2_u32(hi2_v4_decode_i3_pair_sym(w >> 8, s16 >> 4, pos_lo, pos_hi), xa.z, acc);
    acc = hix2_dot2_u32(hi2_v4_decode_i3_pair_sym(w >> 12, s16 >> 6, pos_lo, pos_hi), xa.w, acc);
    __builtin_amdgcn_sched_barrier(0);
    acc = hix2_dot2_u32(hi2_v4_decode_i3_pair_sym(w >> 16, s16 >> 8, pos_lo, pos_hi), xb.x, acc);
    acc = hix2_dot2_u32(hi2_v4_decode_i3_pair_sym(w >> 20, s16 >> 10, pos_lo, pos_hi), xb.y, acc);
    acc = hix2_dot2_u32(hi2_v4_decode_i3_pair_sym(w >> 24, s16 >> 12, pos_lo, pos_hi), xb.z, acc);
    acc = hix2_dot2_u32(hi2_v4_decode_i3_pair_sym(w >> 28, s16 >> 14, pos_lo, pos_hi), xb.w, acc);
    return acc;
}

__device__ __forceinline__ uint32_t hi2_v4_unpack_i3_quad(
    uint32_t m8,
    uint32_t s4,
    uint32_t cb_pos,
    uint32_t cb_neg,
    const uint32_t* lds_m8) {
    const uint32_t sel = lds_m8[m8 & 0xFFu] | (((s4 & 0xFu) * 0x00810204u) & 0x04040404u);
    return hix2_v_perm_u32(cb_neg, cb_pos, sel);
}

__device__ __forceinline__ void hi2_v5_unpack_i2_4(
    const uint32_t w,
    const uint32_t cb2_i8,
    uint32_t (&q)[4]) {
    q[0] = hix2_v_perm_u32(cb2_i8, cb2_i8, w & 0x03030303u);
    q[1] = hix2_v_perm_u32(cb2_i8, cb2_i8, (w >> 2) & 0x03030303u);
    q[2] = hix2_v_perm_u32(cb2_i8, cb2_i8, (w >> 4) & 0x03030303u);
    q[3] = hix2_v_perm_u32(cb2_i8, cb2_i8, (w >> 6) & 0x03030303u);
}

__device__ __forceinline__ void hi2_v5_unpack_i3_4_lo(
    const uint32_t w0,
    const uint32_t w1,
    const uint32_t cb3_pos,
    const uint32_t cb3_neg,
    uint32_t (&q)[4]) {
    const uint32_t s0 = w0 & 0x07070707u;
    const uint32_t s1 = (w0 >> 3) & 0x07070707u;
    const uint32_t s2 = ((w0 >> 6) & 0x03030303u) | ((w1 & 0x01010101u) << 2);
    const uint32_t s3 = (w1 >> 1) & 0x07070707u;
    q[0] = hix2_v_perm_u32(cb3_neg, cb3_pos, s0);
    q[1] = hix2_v_perm_u32(cb3_neg, cb3_pos, s1);
    q[2] = hix2_v_perm_u32(cb3_neg, cb3_pos, s2);
    q[3] = hix2_v_perm_u32(cb3_neg, cb3_pos, s3);
}

__device__ __forceinline__ void hi2_v5_unpack_i3_4_hi(
    const uint32_t w1,
    const uint32_t w2,
    const uint32_t cb3_pos,
    const uint32_t cb3_neg,
    uint32_t (&q)[4]) {
    const uint32_t s4 = (w1 >> 4) & 0x07070707u;
    const uint32_t s5 = ((w1 >> 7) & 0x01010101u) | ((w2 & 0x03030303u) << 1);
    const uint32_t s6 = (w2 >> 2) & 0x07070707u;
    const uint32_t s7 = (w2 >> 5) & 0x07070707u;
    q[0] = hix2_v_perm_u32(cb3_neg, cb3_pos, s4);
    q[1] = hix2_v_perm_u32(cb3_neg, cb3_pos, s5);
    q[2] = hix2_v_perm_u32(cb3_neg, cb3_pos, s6);
    q[3] = hix2_v_perm_u32(cb3_neg, cb3_pos, s7);
}

__device__ __forceinline__ void hi2_v5_unpack_i3_8(
    const uint32_t w0,
    const uint32_t w1,
    const uint32_t w2,
    const uint32_t cb3_pos,
    const uint32_t cb3_neg,
    uint32_t (&q)[8]) {
    uint32_t lo[4], hi[4];
    hi2_v5_unpack_i3_4_lo(w0, w1, cb3_pos, cb3_neg, lo);
    hi2_v5_unpack_i3_4_hi(w1, w2, cb3_pos, cb3_neg, hi);
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        q[i] = lo[i];
        q[i + 4] = hi[i];
    }
}

__device__ __forceinline__ void hi2_v5_unpack_i4_2(
    const uint32_t w,
    const uint32_t cb0,
    const uint32_t cb1,
    const uint32_t cb2,
    const uint32_t cb3,
    uint32_t& q0,
    uint32_t& q1) {
    const uint32_t idx0 = w & 0x07070707u;
    const uint32_t lo0 = hix2_v_perm_u32(cb1, cb0, idx0);
    const uint32_t hi0 = hix2_v_perm_u32(cb3, cb2, idx0);
    const uint32_t sel0 = ((w >> 1) & 0x04040404u) | 0x03020100u;
    q0 = hix2_v_perm_u32(hi0, lo0, sel0);

    const uint32_t z1 = w >> 4;
    const uint32_t idx1 = z1 & 0x07070707u;
    const uint32_t lo1 = hix2_v_perm_u32(cb1, cb0, idx1);
    const uint32_t hi1 = hix2_v_perm_u32(cb3, cb2, idx1);
    const uint32_t sel1 = ((z1 >> 1) & 0x04040404u) | 0x03020100u;
    q1 = hix2_v_perm_u32(hi1, lo1, sel1);
}

__device__ __forceinline__ uint16_t hi2_v5_scale_to_f16(
    int32_t acc,
    float rs,
    float xs) {
    float prod = static_cast<float>(acc) * (rs * xs);
    // Optimization barrier prevents LLVM from contracting acc1..3 / GEMM into
    // single-rounded v_fma_mixlo_f16 while leaving hoisted acc0 double-rounded
    // (v_mul_f32 + v_cvt_f16_f32), guaranteeing bitwise-identical chunked prefill.
    asm volatile("" : "+v"(prod));
    return hix2_f2h_bits(prod);
}

template <bool UseSlc>
__device__ __forceinline__ uint32_t hi2_load_u32_slc(
    G_CPTR(uint32_t) __restrict__ p) {
    if constexpr (UseSlc) {
        return __builtin_nontemporal_load(p);
    } else {
        return *p;
    }
}

__device__ __forceinline__ uint32_t hi2_load_u32_slc(
    G_CPTR(uint32_t) __restrict__ p,
    uint32_t use_slc) {
    return ((use_slc & HIX2_V5_USE_SLC_BIT) != 0u) ? hi2_load_u32_slc<true>(p) : hi2_load_u32_slc<false>(p);
}

using hi2_u32x4 = uint32_t __attribute__((ext_vector_type(4)));
__device__ __forceinline__ uint4 hi2_load_u4_slc(G_CPTR(uint4) __restrict__ p) {
    const hi2_u32x4 v = __builtin_nontemporal_load(reinterpret_cast<G_CPTR(hi2_u32x4)>(p));
    return make_uint4(v[0], v[1], v[2], v[3]);
}

// ---------------------------------------------------------------------------
// 2. Shared Optional SwiGLU + INT8 Quantization (FWHT helpers in hix2_fwht.h)
// ---------------------------------------------------------------------------

__device__ __forceinline__ float kir_fwht_fast_sigmoid(float g) {
    if constexpr (HIX2_IS_RDNA) {
        const float e = hw_exp2_f32(-g * kLog2e);
        return hw_rcpf_f32(1.0f + e);
    }
    return 1.0f / (1.0f + expf(-g));
}

template <uint32_t SwMode>
__device__ __forceinline__ float kir_fwht_eval_swiglu(
    float g, float u, float gate_cap, float up_cap) {
    const float sig = kir_fwht_fast_sigmoid(g);
    if constexpr (SwMode == HIX2_ACT_SWIGLU_SOFTCAPPED) {
        return hix2_round_f16_f((tanhf(g / gate_cap) * gate_cap) * sig *
                                (tanhf(u / up_cap) * up_cap));
    } else {
        float prod = (g * sig) * u;
        // Prevent LLVM from fusing mul+cvt_f16 into single-rounded v_fma_mixlo_f16
        // when SwMode is specialized at compile time, keeping runtime-mode parity.
        asm volatile("" : "+v"(prod));
        return hix2_round_f16_f(prod);
    }
}

__device__ __forceinline__ void kir_unpack_h2x2(uint2 v, float (&f)[4]) {
    hix2_unpack_h2_word(v.x, f[0], f[1]);
    hix2_unpack_h2_word(v.y, f[2], f[3]);
}

__device__ __forceinline__ void kir_unpack_h2x4(uint4 v, float (&f)[8]) {
    hix2_unpack_h2_word(v.x, f[0], f[1]);
    hix2_unpack_h2_word(v.y, f[2], f[3]);
    hix2_unpack_h2_word(v.z, f[4], f[5]);
    hix2_unpack_h2_word(v.w, f[6], f[7]);
}

template <int N, uint32_t SwMode, typename VecT>
__device__ __forceinline__ void kir_fwht_decode_elems(
    VecT gv,
    VecT uv,
    bool has_ics,
    VecT iv,
    uint32_t base_c,
    uint32_t col_off,
    uint32_t seed,
    float gate_cap,
    float up_cap,
    float (&a)[N]) {
    static_assert(N == 4 || N == 8, "N must be 4 or 8");
    auto unpack = [&](VecT v, float (&out)[N]) {
        if constexpr (N == 4) kir_unpack_h2x2(v, out);
        else kir_unpack_h2x4(v, out);
    };
    if constexpr (SwMode == HIX2_ACT_SWIGLU_NONE) {
        unpack(gv, a);
    } else {
        float g[N], u[N];
        unpack(gv, g);
        unpack(uv, u);
        #pragma unroll
        for (int i = 0; i < N; ++i) {
            a[i] = kir_fwht_eval_swiglu<SwMode>(g[i], u[i], gate_cap, up_cap);
        }
    }
    if (has_ics) {
        float ic[N];
        unpack(iv, ic);
        #pragma unroll
        for (int i = 0; i < N; ++i) a[i] *= ic[i];
    }
    if constexpr (N == 8) {
        if (((col_off + base_c) & 7u) == 0u) {
            hix2_apply_rademacher8_aligned(a, seed, col_off + base_c);
        } else {
            #pragma unroll
            for (int i = 0; i < 8; ++i) {
                a[i] = hix2_xor_sign(a[i], hix2_pw_sbit(seed, col_off + base_c + static_cast<uint32_t>(i)));
            }
        }
    } else {
        #pragma unroll
        for (int i = 0; i < N; ++i) {
            a[i] = hix2_xor_sign(a[i], hix2_pw_sbit(seed, col_off + base_c + static_cast<uint32_t>(i)));
        }
    }
}

template <uint32_t SwMode>
__device__ __forceinline__ void kir_fwht_load_4_elems_vec(
    uint64_t x_va,
    G_CPTR(uint16_t) ics,
    uint32_t xrow,
    uint32_t base_c,
    uint32_t k_cols,
    uint32_t col_off,
    uint32_t seed,
    float gate_cap,
    float up_cap,
    float (&a)[4]) {
    uint2 gv, uv = make_uint2(0u, 0u), iv = make_uint2(0u, 0u);
    if constexpr (SwMode == HIX2_ACT_SWIGLU_NONE) {
        G_CPTR(uint16_t) xp = reinterpret_cast<G_CPTR(uint16_t)>(x_va) + static_cast<uint64_t>(xrow) * k_cols;
        gv = *reinterpret_cast<G_CPTR(uint2)>(xp + base_c);
    } else {
        G_CPTR(uint16_t) gp = reinterpret_cast<G_CPTR(uint16_t)>(x_va) + static_cast<uint64_t>(xrow) * (2u * k_cols);
        G_CPTR(uint16_t) up = gp + k_cols;
        gv = *reinterpret_cast<G_CPTR(uint2)>(gp + base_c);
        uv = *reinterpret_cast<G_CPTR(uint2)>(up + base_c);
    }
    const bool has_ics = (ics != nullptr);
    if (has_ics) iv = *reinterpret_cast<G_CPTR(uint2)>(ics + base_c);
    kir_fwht_decode_elems<4, SwMode>(gv, uv, has_ics, iv, base_c, col_off, seed, gate_cap, up_cap, a);
}

__device__ __forceinline__ void kir_fwht_load_4_elems_runtime(
    uint64_t x_va,
    G_CPTR(uint16_t) ics,
    uint32_t xrow,
    uint32_t base_c,
    uint32_t k_cols,
    uint32_t sw_mode,
    uint32_t col_off,
    uint32_t seed,
    float gate_cap,
    float up_cap,
    float (&a)[4]) {
    if (sw_mode == HIX2_ACT_SWIGLU_NONE) {
        kir_fwht_load_4_elems_vec<HIX2_ACT_SWIGLU_NONE>(
            x_va, ics, xrow, base_c, k_cols, col_off, seed, gate_cap, up_cap, a);
    } else if (sw_mode == HIX2_ACT_SWIGLU_PLAIN) {
        kir_fwht_load_4_elems_vec<HIX2_ACT_SWIGLU_PLAIN>(
            x_va, ics, xrow, base_c, k_cols, col_off, seed, gate_cap, up_cap, a);
    } else {
        kir_fwht_load_4_elems_vec<HIX2_ACT_SWIGLU_SOFTCAPPED>(
            x_va, ics, xrow, base_c, k_cols, col_off, seed, gate_cap, up_cap, a);
    }
}

__device__ __forceinline__ float kir_fwht_reduce_tok_am(
    float am,
    uint32_t wave,
    uint32_t lane,
    float* s_am) {
    am = hix2_wave_max_f32(am);
    if (lane == 0u) s_am[wave] = am;
    kir_lds_barrier();
    float tok_am = s_am[0];
    #pragma unroll
    for (int i = 1; i < 8; ++i) tok_am = fmaxf(tok_am, s_am[i]);
    return tok_am;
}

__device__ __forceinline__ void hi2_v5_fwht_load_and_rot_tile(
    uint64_t x_va,
    G_CPTR(uint16_t) ics,
    uint32_t xrow,
    uint32_t t,
    uint32_t tiles,
    uint32_t wave,
    uint32_t lane,
    uint32_t k_cols,
    uint32_t rot_in,
    uint32_t sw_mode,
    uint32_t col_off,
    uint32_t seed,
    float gate_cap,
    float up_cap,
    float* lds_fwht_flat,
    float (&a)[4]) {
    if (t < tiles) {
        const uint32_t base_c = t * 128u + lane * 4u;
        kir_fwht_load_4_elems_runtime(
            x_va, ics, xrow, base_c, k_cols, sw_mode, col_off, seed, gate_cap, up_cap, a);
    } else {
        a[0] = 0.0f; a[1] = 0.0f; a[2] = 0.0f; a[3] = 0.0f;
    }
    hix2_fwht_rot_in_256_512(a, wave, lane, rot_in, lds_fwht_flat);
}

template <bool CacheTiles = true>
__device__ __forceinline__ void hi2_v5_fwht_quant_row(
    uint64_t x_va,
    uint64_t inv_col_scale_va,
    uint64_t experts_desc_va,
    uint64_t router_ids_va,
    uint64_t out_i8_va,
    uint64_t out_sc_va,
    uint32_t pid,
    uint32_t x_src_div,
    uint32_t expert_mod,
    uint32_t k_cols,
    uint32_t rot_in,
    uint32_t sw_mode,
    uint32_t col_off,
    uint32_t seed,
    float gate_cap,
    float up_cap,
    float* lds_fwht_flat,
    float* s_am,
    float* lds_tiles = nullptr) {
    const uint32_t tid = static_cast<uint32_t>(threadIdx.x);
    const uint32_t wave = tid >> 5;
    const uint32_t lane = tid & 31u;
    const uint32_t xrow = (x_src_div > 1u) ? (pid / x_src_div) : pid;

    G_CPTR(uint16_t) ics = reinterpret_cast<G_CPTR(uint16_t)>(inv_col_scale_va);
    if (experts_desc_va != 0ull) {
        const uint32_t raw_eid = reinterpret_cast<G_CPTR(uint32_t)>(router_ids_va)[pid];
        if (raw_eid == HIX2_MOE_SKIP_EID) return;
        const uint32_t eid = raw_eid % expert_mod;
        G_CPTR(Hix2Hi2V5Desc) desc = &reinterpret_cast<G_CPTR(Hix2Hi2V5Desc)>(experts_desc_va)[eid];
        ics = reinterpret_cast<G_CPTR(uint16_t)>(desc->inv_col_scale_va);
        col_off = desc->col_off;
        rot_in = static_cast<uint32_t>(desc->rot_in);
    }

    const uint32_t tiles = k_cols >> 7;
    auto load_and_rot_tile = [&](uint32_t t, float (&a)[4]) {
        hi2_v5_fwht_load_and_rot_tile(
            x_va, ics, xrow, t, tiles, wave, lane, k_cols, rot_in,
            sw_mode, col_off, seed, gate_cap, up_cap, lds_fwht_flat, a);
    };

    G_PTR(int8_t) row_out = reinterpret_cast<G_PTR(int8_t)>(out_i8_va) + static_cast<uint64_t>(pid) * k_cols;
    G_PTR(float) sc_out = reinterpret_cast<G_PTR(float)>(out_sc_va);

    float am = 0.0f;
    if (CacheTiles && tiles <= 32u) {
        float regs[4][4];
        #pragma unroll
        for (uint32_t slot = 0u; slot < 4u; ++slot) {
            if (slot * 8u < tiles) {
                const uint32_t t = slot * 8u + wave;
                load_and_rot_tile(t, regs[slot]);
                if (t < tiles) {
                    #pragma unroll
                    for (int i = 0; i < 4; ++i) am = fmaxf(am, fabsf(regs[slot][i]));
                }
            }
        }
        const float tok_am = kir_fwht_reduce_tok_am(am, wave, lane, s_am);
        const float inv = (tok_am > 0.0f) ? (127.0f / tok_am) : 0.0f;
        #pragma unroll
        for (uint32_t slot = 0u; slot < 4u; ++slot) {
            if (slot * 8u < tiles) {
                const uint32_t t = slot * 8u + wave;
                if (t < tiles) {
                    const uint32_t base_c = t * 128u + lane * 4u;
                    *reinterpret_cast<G_PTR(uint32_t)>(row_out + base_c) =
                        hix2_pack_i8x4_from_f(regs[slot][0], regs[slot][1], regs[slot][2], regs[slot][3], inv);
                }
            }
        }
        if (tid == 0u) sc_out[pid] = tok_am * (1.0f / 127.0f);
    } else if (lds_tiles != nullptr && tiles <= 32u && rot_in == 128u) {
        for (uint32_t t_base = 0u; t_base < tiles; t_base += 8u) {
            const uint32_t t = t_base + wave;
            float tmp[4];
            load_and_rot_tile(t, tmp);
            if (t < tiles) {
                *reinterpret_cast<float4*>(lds_tiles + t * 128u + lane * 4u) =
                    make_float4(tmp[0], tmp[1], tmp[2], tmp[3]);
                #pragma unroll
                for (int i = 0; i < 4; ++i) am = fmaxf(am, fabsf(tmp[i]));
            }
        }
        const float tok_am = kir_fwht_reduce_tok_am(am, wave, lane, s_am);
        const float inv = (tok_am > 0.0f) ? (127.0f / tok_am) : 0.0f;
        for (uint32_t t_base = 0u; t_base < tiles; t_base += 8u) {
            const uint32_t t = t_base + wave;
            if (t < tiles) {
                const float4 v = *reinterpret_cast<const float4*>(lds_tiles + t * 128u + lane * 4u);
                const uint32_t base_c = t * 128u + lane * 4u;
                *reinterpret_cast<G_PTR(uint32_t)>(row_out + base_c) =
                    hix2_pack_i8x4_from_f(v.x, v.y, v.z, v.w, inv);
            }
        }
        if (tid == 0u) sc_out[pid] = tok_am * (1.0f / 127.0f);
    } else {
        for (uint32_t t_base = 0u; t_base < tiles; t_base += 8u) {
            const uint32_t t = t_base + wave;
            float tmp[4];
            load_and_rot_tile(t, tmp);
            if (t < tiles) {
                #pragma unroll
                for (int i = 0; i < 4; ++i) am = fmaxf(am, fabsf(tmp[i]));
            }
        }
        const float tok_am = kir_fwht_reduce_tok_am(am, wave, lane, s_am);
        const float inv = (tok_am > 0.0f) ? (127.0f / tok_am) : 0.0f;
        for (uint32_t t_base = 0u; t_base < tiles; t_base += 8u) {
            const uint32_t t = t_base + wave;
            float tmp[4];
            load_and_rot_tile(t, tmp);
            if (t < tiles) {
                const uint32_t base_c = t * 128u + lane * 4u;
                *reinterpret_cast<G_PTR(uint32_t)>(row_out + base_c) =
                    hix2_pack_i8x4_from_f(tmp[0], tmp[1], tmp[2], tmp[3], inv);
            }
        }
        if (tid == 0u) sc_out[pid] = tok_am * (1.0f / 127.0f);
    }
}

struct LegacyFwhtQuantSmem {
    union {
        __attribute__((aligned(16))) float lds_fwht[2][8][128];
        float s_am[8];
    };
    __attribute__((aligned(16))) float lds_extra[16][128];
};

template <uint32_t SwMode>
__device__ __forceinline__ void kir_v5_fwht_quant_rot128_fast(
    uint64_t x_va,
    G_CPTR(uint16_t) __restrict__ ics,
    uint32_t xrow,
    uint32_t pid,
    uint32_t wave,
    uint32_t lane,
    uint32_t tiles,
    uint32_t k_cols,
    uint32_t col_off,
    uint32_t seed,
    float gate_cap,
    float up_cap,
    G_PTR(int8_t) __restrict__ row_out,
    G_PTR(float) __restrict__ sc_out,
    LegacyFwhtQuantSmem& smem) {
    const bool has_ics = (ics != nullptr);
    const uint32_t half_w = lane >> 4;
    const uint32_t lane16 = lane & 15u;
    const uint32_t reg_pair_tiles = (tiles >= 32u) ? 32u : ((tiles >= 16u) ? 16u : 0u);
    const uint32_t n_pairs = reg_pair_tiles >> 4;

    float regs[4][4];
    float am = 0.0f;

    auto load_pair_raw = [&](uint32_t tile_base, uint4& gv, uint4& uv, uint4& iv, uint32_t& bc) {
        bc = (tile_base + wave * 2u + half_w) * 128u + lane16 * 8u;
        uv = make_uint4(0u, 0u, 0u, 0u);
        iv = make_uint4(0u, 0u, 0u, 0u);
        if constexpr (SwMode == HIX2_ACT_SWIGLU_NONE) {
            G_CPTR(uint16_t) __restrict__ xp = reinterpret_cast<G_CPTR(uint16_t)>(x_va) + static_cast<uint64_t>(xrow) * k_cols;
            gv = *reinterpret_cast<G_CPTR(uint4)>(xp + bc);
        } else {
            G_CPTR(uint16_t) __restrict__ gp = reinterpret_cast<G_CPTR(uint16_t)>(x_va) + static_cast<uint64_t>(xrow) * (2u * k_cols);
            G_CPTR(uint16_t) __restrict__ up = gp + k_cols;
            gv = *reinterpret_cast<G_CPTR(uint4)>(gp + bc);
            uv = *reinterpret_cast<G_CPTR(uint4)>(up + bc);
        }
        if (has_ics) iv = *reinterpret_cast<G_CPTR(uint4)>(ics + bc);
    };

    auto finish_pair = [&](uint32_t reg_base, uint4 gv, uint4 uv, uint4 iv, uint32_t bc) {
        float a[8];
        kir_fwht_decode_elems<8, SwMode>(gv, uv, has_ics, iv, bc, col_off, seed, gate_cap, up_cap, a);
        hix2_fwht128_dualtile_regs(a, lane);
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            regs[reg_base + 0u][i] = a[i];
            regs[reg_base + 1u][i] = a[i + 4];
            am = fmaxf(am, fmaxf(fabsf(a[i]), fabsf(a[i + 4])));
        }
    };

    if (n_pairs == 2u) {
        uint4 gv0, uv0, iv0, gv1, uv1, iv1;
        uint32_t bc0, bc1;
        load_pair_raw(0u, gv0, uv0, iv0, bc0);
        load_pair_raw(16u, gv1, uv1, iv1, bc1);
        finish_pair(0u, gv0, uv0, iv0, bc0);
        finish_pair(2u, gv1, uv1, iv1, bc1);
    } else if (n_pairs == 1u) {
        uint4 gv0, uv0, iv0;
        uint32_t bc0;
        load_pair_raw(0u, gv0, uv0, iv0, bc0);
        finish_pair(0u, gv0, uv0, iv0, bc0);
    }

    const uint32_t reg_rem_start = (n_pairs == 1u) ? 16u : 0u;
    const uint32_t reg_slot_off = (n_pairs == 1u) ? 2u : 0u;
    if (n_pairs < 2u) {
        #pragma unroll
        for (uint32_t s = 0u; s < 2u; ++s) {
            const uint32_t t = reg_rem_start + s * 8u + wave;
            if (t < tiles) {
                const uint32_t base_c = t * 128u + lane * 4u;
                float tmp[4];
                kir_fwht_load_4_elems_vec<SwMode>(
                    x_va, ics, xrow, base_c, k_cols, col_off, seed, gate_cap, up_cap, tmp);
                hix2_fwht128_wave32_regs(tmp, lane);
                #pragma unroll
                for (int i = 0; i < 4; ++i) {
                    if (s == 0u) regs[reg_slot_off + 0u][i] = tmp[i];
                    else         regs[reg_slot_off + 1u][i] = tmp[i];
                    am = fmaxf(am, fabsf(tmp[i]));
                }
            }
        }
    }

    if (tiles > 32u) {
        #pragma unroll
        for (uint32_t s = 0u; s < 2u; ++s) {
            const uint32_t t = 32u + s * 8u + wave;
            if (t < tiles) {
                const uint32_t base_c = t * 128u + lane * 4u;
                float tmp[4];
                kir_fwht_load_4_elems_vec<SwMode>(
                    x_va, ics, xrow, base_c, k_cols, col_off, seed, gate_cap, up_cap, tmp);
                hix2_fwht128_wave32_regs(tmp, lane);
                *reinterpret_cast<float4*>(&smem.lds_extra[t - 32u][lane * 4u]) =
                    make_float4(tmp[0], tmp[1], tmp[2], tmp[3]);
                #pragma unroll
                for (int i = 0; i < 4; ++i) am = fmaxf(am, fabsf(tmp[i]));
            }
        }
    }

    const float tok_am = kir_fwht_reduce_tok_am(am, wave, lane, smem.s_am);
    const float inv = (tok_am > 0.0f) ? (127.0f / tok_am) : 0.0f;

    if (n_pairs >= 1u) {
        const uint32_t bc0 = (wave * 2u + half_w) * 128u + lane16 * 8u;
        const uint32_t p0_lo = hix2_pack_i8x4_from_f(regs[0][0], regs[0][1], regs[0][2], regs[0][3], inv);
        const uint32_t p0_hi = hix2_pack_i8x4_from_f(regs[1][0], regs[1][1], regs[1][2], regs[1][3], inv);
        *reinterpret_cast<G_PTR(uint2)>(row_out + bc0) = make_uint2(p0_lo, p0_hi);
    }
    if (n_pairs == 2u) {
        const uint32_t bc1 = (16u + wave * 2u + half_w) * 128u + lane16 * 8u;
        const uint32_t p1_lo = hix2_pack_i8x4_from_f(regs[2][0], regs[2][1], regs[2][2], regs[2][3], inv);
        const uint32_t p1_hi = hix2_pack_i8x4_from_f(regs[3][0], regs[3][1], regs[3][2], regs[3][3], inv);
        *reinterpret_cast<G_PTR(uint2)>(row_out + bc1) = make_uint2(p1_lo, p1_hi);
    }
    if (n_pairs < 2u) {
        #pragma unroll
        for (uint32_t s = 0u; s < 2u; ++s) {
            const uint32_t t = reg_rem_start + s * 8u + wave;
            if (t < tiles) {
                const uint32_t base_c = t * 128u + lane * 4u;
                const uint32_t packed = (s == 0u)
                    ? hix2_pack_i8x4_from_f(regs[reg_slot_off + 0u][0], regs[reg_slot_off + 0u][1],
                                            regs[reg_slot_off + 0u][2], regs[reg_slot_off + 0u][3], inv)
                    : hix2_pack_i8x4_from_f(regs[reg_slot_off + 1u][0], regs[reg_slot_off + 1u][1],
                                            regs[reg_slot_off + 1u][2], regs[reg_slot_off + 1u][3], inv);
                *reinterpret_cast<G_PTR(uint32_t)>(row_out + base_c) = packed;
            }
        }
    }
    if (tiles > 32u) {
        #pragma unroll
        for (uint32_t s = 0u; s < 2u; ++s) {
            const uint32_t t = 32u + s * 8u + wave;
            if (t < tiles) {
                const float4 v = *reinterpret_cast<const float4*>(&smem.lds_extra[t - 32u][lane * 4u]);
                const uint32_t base_c = t * 128u + lane * 4u;
                *reinterpret_cast<G_PTR(uint32_t)>(row_out + base_c) =
                    hix2_pack_i8x4_from_f(v.x, v.y, v.z, v.w, inv);
            }
        }
    }
    if ((wave == 0u) && (lane == 0u)) sc_out[pid] = tok_am * (1.0f / 127.0f);
}

__device__ __forceinline__ void kir_v5_fwht_quant_general(
    uint64_t x_va,
    G_CPTR(uint16_t) ics,
    uint32_t xrow,
    uint32_t pid,
    uint32_t wave,
    uint32_t lane,
    uint32_t tiles,
    uint32_t k_cols,
    uint32_t rot_in,
    uint32_t sw_mode,
    uint32_t col_off,
    uint32_t seed,
    float gate_cap,
    float up_cap,
    G_PTR(int8_t) row_out,
    G_PTR(float) sc_out,
    LegacyFwhtQuantSmem& smem) {
    uint32_t lds_buf = 0u;
    float am = 0.0f;

    auto load_rot_vec = [&](uint32_t t, float (&dst)[4]) {
        if (t < tiles) {
            kir_fwht_load_4_elems_runtime(
                x_va, ics, xrow, t * 128u + lane * 4u, k_cols, sw_mode,
                col_off, seed, gate_cap, up_cap, dst);
        } else {
            dst[0] = 0.0f; dst[1] = 0.0f; dst[2] = 0.0f; dst[3] = 0.0f;
        }
        hix2_fwht_rot_256_512_vec(dst, wave, lane, rot_in, smem.lds_fwht, lds_buf);
    };

    if (tiles <= 48u) {
        float regs[4][4];
        #pragma unroll
        for (uint32_t slot = 0u; slot < 4u; ++slot) {
            if (slot * 8u < tiles) {
                const uint32_t t = slot * 8u + wave;
                load_rot_vec(t, regs[slot]);
                if (t < tiles) {
                    #pragma unroll
                    for (int i = 0; i < 4; ++i) am = fmaxf(am, fabsf(regs[slot][i]));
                }
            }
        }
        if (tiles > 32u) {
            #pragma unroll
            for (uint32_t slot = 4u; slot < 6u; ++slot) {
                if (slot * 8u < tiles) {
                    const uint32_t t = slot * 8u + wave;
                    float tmp[4];
                    load_rot_vec(t, tmp);
                    if (t < tiles) {
                        *reinterpret_cast<float4*>(&smem.lds_extra[t - 32u][lane * 4u]) =
                            make_float4(tmp[0], tmp[1], tmp[2], tmp[3]);
                        #pragma unroll
                        for (int i = 0; i < 4; ++i) am = fmaxf(am, fabsf(tmp[i]));
                    }
                }
            }
        }
        const float tok_am = kir_fwht_reduce_tok_am(am, wave, lane, smem.s_am);
        const float inv = (tok_am > 0.0f) ? (127.0f / tok_am) : 0.0f;

        #pragma unroll
        for (uint32_t slot = 0u; slot < 4u; ++slot) {
            if (slot * 8u < tiles) {
                const uint32_t t = slot * 8u + wave;
                if (t < tiles) {
                    *reinterpret_cast<G_PTR(uint32_t)>(row_out + t * 128u + lane * 4u) =
                        hix2_pack_i8x4_from_f(regs[slot][0], regs[slot][1], regs[slot][2], regs[slot][3], inv);
                }
            }
        }
        if (tiles > 32u) {
            #pragma unroll
            for (uint32_t slot = 4u; slot < 6u; ++slot) {
                if (slot * 8u < tiles) {
                    const uint32_t t = slot * 8u + wave;
                    if (t < tiles) {
                        const float4 v = *reinterpret_cast<const float4*>(&smem.lds_extra[t - 32u][lane * 4u]);
                        *reinterpret_cast<G_PTR(uint32_t)>(row_out + t * 128u + lane * 4u) =
                            hix2_pack_i8x4_from_f(v.x, v.y, v.z, v.w, inv);
                    }
                }
            }
        }
        if ((wave == 0u) && (lane == 0u)) sc_out[pid] = tok_am * (1.0f / 127.0f);
    } else {
        #pragma nounroll
        for (uint32_t t_base = 0u; t_base < tiles; t_base += 8u) {
            const uint32_t t = t_base + wave;
            float tmp[4];
            load_rot_vec(t, tmp);
            if (t < tiles) {
                #pragma unroll
                for (int i = 0; i < 4; ++i) am = fmaxf(am, fabsf(tmp[i]));
            }
        }
        const float tok_am = kir_fwht_reduce_tok_am(am, wave, lane, smem.s_am);
        const float inv = (tok_am > 0.0f) ? (127.0f / tok_am) : 0.0f;

        #pragma nounroll
        for (uint32_t t_base = 0u; t_base < tiles; t_base += 8u) {
            const uint32_t t = t_base + wave;
            float tmp[4];
            load_rot_vec(t, tmp);
            if (t < tiles) {
                *reinterpret_cast<G_PTR(uint32_t)>(row_out + t * 128u + lane * 4u) =
                    hix2_pack_i8x4_from_f(tmp[0], tmp[1], tmp[2], tmp[3], inv);
            }
        }
        if ((wave == 0u) && (lane == 0u)) sc_out[pid] = tok_am * (1.0f / 127.0f);
    }
}

template <uint32_t Block>
__device__ __forceinline__ void kir_hi2_v5_fwht_quant_i8_rot128_none_run(const Hix2FwhtQuantI8Args& args) {
    static_assert(Block == 128u || Block == 256u, "Block must be 128 or 256");
    constexpr uint32_t NW = Block >> 5;
    const uint32_t pid = static_cast<uint32_t>(blockIdx.x);
    if (pid >= args.n_rows) return;

    const uint32_t tid = static_cast<uint32_t>(threadIdx.x);
    const uint32_t wave = tid >> 5;
    const uint32_t lane = tid & 31u;
    const uint32_t hw = lane >> 4;
    const uint32_t l16 = lane & 15u;
    const uint32_t k_cols = args.k_cols;
    const uint32_t out_stride_16 = args.rot_in >> 16;
    const uint32_t out_stride = (out_stride_16 != 0u) ? (out_stride_16 << 4) : k_cols;
    const uint32_t tiles = k_cols >> 7;
    const uint32_t col_off = args.col_off;
    const uint32_t seed = args.seed;
    const uint32_t xrow = (args.x_src_div > 1u) ? (pid / args.x_src_div) : pid;

    G_CPTR(uint16_t) __restrict__ xp =
        reinterpret_cast<G_CPTR(uint16_t)>(args.x_va) + static_cast<uint64_t>(xrow) * k_cols;
    G_CPTR(uint16_t) __restrict__ ics = reinterpret_cast<G_CPTR(uint16_t)>(args.inv_col_scale_va);
    G_PTR(int8_t) __restrict__ op =
        reinterpret_cast<G_PTR(int8_t)>(args.out_i8_va) + static_cast<uint64_t>(pid) * out_stride;
    G_PTR(float) __restrict__ sc = reinterpret_cast<G_PTR(float)>(args.out_sc_va);
    const bool has_ics = (ics != nullptr);

    __shared__ float s_am[NW];
    float am = 0.0f;

    auto load_pair = [&](uint32_t tb, uint4& gv, uint4& iv, uint32_t& bc) {
        bc = (tb + wave * 2u + hw) * 128u + l16 * 8u;
        gv = *reinterpret_cast<G_CPTR(uint4)>(xp + bc);
        if (has_ics) {
            iv = *reinterpret_cast<G_CPTR(uint4)>(ics + bc);
        } else {
            iv = make_uint4(0u, 0u, 0u, 0u);
        }
    };
    auto finish_pair = [&](float (&r0)[4], float (&r1)[4], uint4 gv, uint4 iv, uint32_t bc) {
        float a[8];
        kir_unpack_h2x4(gv, a);
        if (has_ics) {
            float ic[8];
            kir_unpack_h2x4(iv, ic);
            #pragma unroll
            for (int i = 0; i < 8; ++i) a[i] *= ic[i];
        }
        hix2_apply_rademacher8_aligned(a, seed, col_off + bc);
        hix2_fwht128_dualtile_regs(a, lane);
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            r0[i] = a[i];
            r1[i] = a[i + 4];
            am = fmaxf(am, fmaxf(fabsf(a[i]), fabsf(a[i + 4])));
        }
    };
    auto store_pair = [&](uint32_t tb, const float (&r0)[4], const float (&r1)[4], float inv) {
        const uint32_t bc = (tb + wave * 2u + hw) * 128u + l16 * 8u;
        const uint32_t p0 = hix2_pack_i8x4_from_f(r0[0], r0[1], r0[2], r0[3], inv);
        const uint32_t p1 = hix2_pack_i8x4_from_f(r1[0], r1[1], r1[2], r1[3], inv);
        *reinterpret_cast<G_PTR(uint2)>(op + bc) = make_uint2(p0, p1);
    };

    if constexpr (Block == 128u) {
        // Supports tiles == 8 (K=1024, 1 pair) and tiles == 16 (K=2048, 2 pairs).
        float regs[4][4];
        uint4 gv0, iv0; uint32_t bc0;
        load_pair(0u, gv0, iv0, bc0);
        if (tiles == 16u) {
            uint4 gv1, iv1; uint32_t bc1;
            load_pair(8u, gv1, iv1, bc1);
            finish_pair(regs[0], regs[1], gv0, iv0, bc0);
            finish_pair(regs[2], regs[3], gv1, iv1, bc1);
        } else {
            finish_pair(regs[0], regs[1], gv0, iv0, bc0);
        }
        am = hix2_wave_max_f32(am);
        if (lane == 0u) s_am[wave] = am;
        kir_lds_barrier();
        float tok_am = s_am[0];
        #pragma unroll
        for (uint32_t w = 1u; w < NW; ++w) tok_am = fmaxf(tok_am, s_am[w]);
        const float inv = (tok_am > 0.0f) ? (127.0f * __builtin_amdgcn_rcpf(tok_am)) : 0.0f;
        store_pair(0u, regs[0], regs[1], inv);
        if (tiles == 16u) store_pair(8u, regs[2], regs[3], inv);
        if (tid == 0u) sc[pid] = tok_am * (1.0f / 127.0f);
    } else {
        // Supports tiles == 16 (K=2048), 32 (K=4096), 40 (K=5120), 48 (K=6144).
        float regs[6][4];
        uint4 gv0, iv0; uint32_t bc0;
        load_pair(0u, gv0, iv0, bc0);
        if (tiles >= 32u) {
            uint4 gv1, iv1; uint32_t bc1;
            load_pair(16u, gv1, iv1, bc1);
            finish_pair(regs[0], regs[1], gv0, iv0, bc0);
            finish_pair(regs[2], regs[3], gv1, iv1, bc1);
        } else {
            finish_pair(regs[0], regs[1], gv0, iv0, bc0);
        }
        if (tiles == 48u) {
            uint4 gv2, iv2; uint32_t bc2;
            load_pair(32u, gv2, iv2, bc2);
            finish_pair(regs[4], regs[5], gv2, iv2, bc2);
        } else if (tiles == 40u) {
            const uint32_t bc = (32u + wave) * 128u + lane * 4u;
            const uint2 gv = *reinterpret_cast<G_CPTR(uint2)>(xp + bc);
            float a[4];
            kir_unpack_h2x2(gv, a);
            if (has_ics) {
                const uint2 iv = *reinterpret_cast<G_CPTR(uint2)>(ics + bc);
                float ic[4];
                kir_unpack_h2x2(iv, ic);
                #pragma unroll
                for (int i = 0; i < 4; ++i) a[i] *= ic[i];
            }
            #pragma unroll
            for (int i = 0; i < 4; ++i) {
                a[i] = hix2_xor_sign(a[i], hix2_pw_sbit(seed, col_off + bc + static_cast<uint32_t>(i)));
            }
            hix2_fwht128_wave32_regs(a, lane);
            #pragma unroll
            for (int i = 0; i < 4; ++i) {
                regs[4][i] = a[i];
                am = fmaxf(am, fabsf(a[i]));
            }
        }
        am = hix2_wave_max_f32(am);
        if (lane == 0u) s_am[wave] = am;
        kir_lds_barrier();
        float tok_am = s_am[0];
        #pragma unroll
        for (uint32_t w = 1u; w < NW; ++w) tok_am = fmaxf(tok_am, s_am[w]);
        const float inv = (tok_am > 0.0f) ? (127.0f * __builtin_amdgcn_rcpf(tok_am)) : 0.0f;
        store_pair(0u, regs[0], regs[1], inv);
        if (tiles >= 32u) store_pair(16u, regs[2], regs[3], inv);
        if (tiles == 48u) {
            store_pair(32u, regs[4], regs[5], inv);
        } else if (tiles == 40u) {
            const uint32_t bc = (32u + wave) * 128u + lane * 4u;
            *reinterpret_cast<G_PTR(uint32_t)>(op + bc) =
                hix2_pack_i8x4_from_f(regs[4][0], regs[4][1], regs[4][2], regs[4][3], inv);
        }
        if (tid == 0u) sc[pid] = tok_am * (1.0f / 127.0f);
    }
}

__device__ __forceinline__ void kir_hi2_v5_fwht_quant_i8_run(const Hix2FwhtQuantI8Args& args) {
    const uint32_t pid = static_cast<uint32_t>(blockIdx.x);
    if (pid >= args.n_rows) return;

    __shared__ LegacyFwhtQuantSmem smem;
    const uint32_t tid = static_cast<uint32_t>(threadIdx.x);
    const uint32_t wave = tid >> 5;
    const uint32_t lane = tid & 31u;
    const uint32_t xrow = (args.x_src_div > 1u) ? (pid / args.x_src_div) : pid;

    G_CPTR(uint16_t) ics = reinterpret_cast<G_CPTR(uint16_t)>(args.inv_col_scale_va);
    uint32_t col_off = args.col_off;
    uint32_t rot_in = args.rot_in & 0xFFFFu;
    const uint32_t out_stride_16 = args.rot_in >> 16;
    const uint32_t out_stride = (out_stride_16 != 0u) ? (out_stride_16 << 4) : args.k_cols;
    if (args.experts_desc_va != 0ull) {
        const uint32_t raw_eid = hix2_readfirst_u32(
            reinterpret_cast<G_CPTR(uint32_t)>(args.router_ids_va)[pid]);
        if (raw_eid == HIX2_MOE_SKIP_EID) return;
        const uint32_t eid = raw_eid % args.expert_mod;
        G_CPTR(Hix2Hi2V5Desc) desc = &reinterpret_cast<G_CPTR(Hix2Hi2V5Desc)>(args.experts_desc_va)[eid];
        ics = reinterpret_cast<G_CPTR(uint16_t)>(desc->inv_col_scale_va);
        col_off = desc->col_off;
        rot_in = static_cast<uint32_t>(desc->rot_in);
    }

    const uint32_t tiles = args.k_cols >> 7;
    G_PTR(int8_t) row_out = reinterpret_cast<G_PTR(int8_t)>(args.out_i8_va) + static_cast<uint64_t>(pid) * out_stride;
    G_PTR(float) sc_out = reinterpret_cast<G_PTR(float)>(args.out_sc_va);

    if (rot_in == 128u && tiles <= 48u && args.swiglu_mode == HIX2_ACT_SWIGLU_NONE) {
        kir_v5_fwht_quant_rot128_fast<HIX2_ACT_SWIGLU_NONE>(
            args.x_va, ics, xrow, pid, wave, lane, tiles, args.k_cols,
            col_off, args.seed, args.gate_cap, args.up_cap, row_out, sc_out, smem);
    } else if (rot_in == 128u && tiles <= 48u && args.swiglu_mode == HIX2_ACT_SWIGLU_PLAIN) {
        kir_v5_fwht_quant_rot128_fast<HIX2_ACT_SWIGLU_PLAIN>(
            args.x_va, ics, xrow, pid, wave, lane, tiles, args.k_cols,
            col_off, args.seed, args.gate_cap, args.up_cap, row_out, sc_out, smem);
    } else {
        kir_v5_fwht_quant_general(
            args.x_va, ics, xrow, pid, wave, lane, tiles, args.k_cols, rot_in, args.swiglu_mode,
            col_off, args.seed, args.gate_cap, args.up_cap, row_out, sc_out, smem);
    }
}

__device__ __forceinline__ void kir_hi2_v5_fwht_quant_i8_multirow_run(const Hix2FwhtQuantI8Args& args) {
    const uint32_t tiles = args.k_cols >> 7;
    if (tiles == 0u || tiles > 4u) return;

    const uint32_t rows_per_cta = (tiles == 4u) ? 2u : ((tiles == 2u) ? 4u : ((tiles == 1u) ? 8u : 2u));
    const uint32_t row_base = static_cast<uint32_t>(blockIdx.x) * rows_per_cta;
    if (row_base >= args.n_rows) return;

    const uint32_t tid = static_cast<uint32_t>(threadIdx.x);
    const uint32_t wave = tid >> 5;
    const uint32_t lane = tid & 31u;
    uint32_t local_row, t;
    if (tiles == 4u) {
        local_row = wave >> 2;
        t = wave & 3u;
    } else if (tiles == 2u) {
        local_row = wave >> 1;
        t = wave & 1u;
    } else if (tiles == 1u) {
        local_row = wave;
        t = 0u;
    } else {
        local_row = wave / 3u;
        t = wave - local_row * 3u;
    }
    const uint32_t pid = hix2_readfirst_u32(row_base + local_row);
    bool active = (local_row < rows_per_cta) && (pid < args.n_rows);
    if (active && args.experts_desc_va != 0ull) {
        const uint32_t raw_eid = hix2_readfirst_u32(
            reinterpret_cast<G_CPTR(uint32_t)>(args.router_ids_va)[pid]);
        if (raw_eid == HIX2_MOE_SKIP_EID) active = false;
    }
    if (tiles == 1u && !active) return;

    __shared__ __attribute__((aligned(16))) float lds_fwht[2][8][128];
    __shared__ float s_am[8];

    const uint32_t xrow = active ? ((args.x_src_div > 1u) ? (pid / args.x_src_div) : pid) : 0u;
    G_CPTR(uint16_t) ics = reinterpret_cast<G_CPTR(uint16_t)>(args.inv_col_scale_va);
    uint32_t col_off = args.col_off;
    uint32_t rot_in = args.rot_in;
    if (active && args.experts_desc_va != 0ull) {
        const uint32_t eid = hix2_readfirst_u32(
            reinterpret_cast<G_CPTR(uint32_t)>(args.router_ids_va)[pid]) % args.expert_mod;
        G_CPTR(Hix2Hi2V5Desc) desc = &reinterpret_cast<G_CPTR(Hix2Hi2V5Desc)>(args.experts_desc_va)[eid];
        ics = reinterpret_cast<G_CPTR(uint16_t)>(desc->inv_col_scale_va);
        col_off = desc->col_off;
        rot_in = static_cast<uint32_t>(desc->rot_in);
    }

    float a[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    if (active) {
        kir_fwht_load_4_elems_runtime(
            args.x_va, ics, xrow, t * 128u + lane * 4u, args.k_cols, args.swiglu_mode,
            col_off, args.seed, args.gate_cap, args.up_cap, a);
    }

    if (tiles == 1u) {
        if (rot_in > 1u) hix2_fwht128_wave32_regs(a, lane);
        float am = 0.0f;
        #pragma unroll
        for (int i = 0; i < 4; ++i) am = fmaxf(am, fabsf(a[i]));
        const float tok_am = hix2_wave_max_f32(am);
        const float inv = (tok_am > 0.0f) ? (127.0f / tok_am) : 0.0f;
        G_PTR(int8_t) row_out = reinterpret_cast<G_PTR(int8_t)>(args.out_i8_va) + static_cast<uint64_t>(pid) * 128u;
        *reinterpret_cast<G_PTR(uint32_t)>(row_out + lane * 4u) =
            hix2_pack_i8x4_from_f(a[0], a[1], a[2], a[3], inv);
        if (lane == 0u) {
            reinterpret_cast<G_PTR(float)>(args.out_sc_va)[pid] = tok_am * (1.0f / 127.0f);
        }
        return;
    }

    if (rot_in <= 1u) {
        // No-op when rotation is disabled
    } else if (rot_in == 128u) {
        if (active) hix2_fwht128_wave32_regs(a, lane);
    } else {
        uint32_t lds_buf = 0u;
        hix2_fwht_rot_256_512_vec(a, wave, lane, rot_in, lds_fwht, lds_buf);
    }

    float am = 0.0f;
    if (active) {
        #pragma unroll
        for (int i = 0; i < 4; ++i) am = fmaxf(am, fabsf(a[i]));
    }
    am = hix2_wave_max_f32(am);
    if (lane == 0u) s_am[wave] = am;
    kir_lds_barrier();

    if (active) {
        const uint32_t base_w = local_row * tiles;
        float tok_am = s_am[base_w];
        if (tiles == 2u) {
            tok_am = fmaxf(tok_am, s_am[base_w + 1u]);
        } else if (tiles == 3u) {
            tok_am = fmaxf(tok_am, fmaxf(s_am[base_w + 1u], s_am[base_w + 2u]));
        } else {
            tok_am = fmaxf(fmaxf(tok_am, s_am[base_w + 1u]),
                           fmaxf(s_am[base_w + 2u], s_am[base_w + 3u]));
        }
        const float inv = (tok_am > 0.0f) ? (127.0f / tok_am) : 0.0f;
        const uint32_t base_c = t * 128u + lane * 4u;
        G_PTR(int8_t) row_out = reinterpret_cast<G_PTR(int8_t)>(args.out_i8_va) + static_cast<uint64_t>(pid) * args.k_cols;
        *reinterpret_cast<G_PTR(uint32_t)>(row_out + base_c) =
            hix2_pack_i8x4_from_f(a[0], a[1], a[2], a[3], inv);
        if (t == 0u && lane == 0u) {
            reinterpret_cast<G_PTR(float)>(args.out_sc_va)[pid] = tok_am * (1.0f / 127.0f);
        }
    }
}

__device__ __forceinline__ void kir_hi2_v5_unrot_out_128_run(const Hix2UnrotOut128Args& args) {
    const uint32_t wave_idx = static_cast<uint32_t>(blockIdx.x) * 2u + (static_cast<uint32_t>(threadIdx.x) >> 5);
    const uint32_t tiles_per_tok = args.n_cols >> 7;
    if (wave_idx >= args.m_tokens * tiles_per_tok) return;

    const uint32_t m = ((tiles_per_tok & (tiles_per_tok - 1u)) == 0u)
        ? (wave_idx >> (static_cast<uint32_t>(__ffs(static_cast<int>(tiles_per_tok))) - 1u))
        : (wave_idx / tiles_per_tok);
    const uint32_t t = ((tiles_per_tok & (tiles_per_tok - 1u)) == 0u)
        ? (wave_idx & (tiles_per_tok - 1u))
        : (wave_idx % tiles_per_tok);
    const uint32_t lane = static_cast<uint32_t>(threadIdx.x) & 31u;
    const uint32_t tile_col = t * 128u + lane * 4u;
    const uint32_t stride = (args.out_stride != 0u) ? args.out_stride : args.n_cols;
    const uint64_t off = static_cast<uint64_t>(m) * stride + tile_col;
    kir_unrot_out_128_tile<false>(
        args.in_va, args.out_va, nullptr, off, tile_col, args.row_off, args.seed, args.is_f32, lane);
}

__device__ __forceinline__ void kir_hi2_v4_fwht_i8_prefill_run(const Hix2MoeFwhtI8Args& args) {
    const uint32_t pid = static_cast<uint32_t>(blockIdx.x);
    if (pid >= args.pairs) return;

    const uint32_t tid = static_cast<uint32_t>(threadIdx.x);
    const uint32_t wave = tid >> 5;
    const uint32_t lane = tid & 31u;
    const uint32_t xrow = pid / args.x_src_div;
    const uint32_t raw_eid = reinterpret_cast<G_CPTR(uint32_t)>(args.router_ids_va)[pid];
    if (raw_eid == HIX2_MOE_SKIP_EID) return;
    const uint32_t eid = raw_eid % args.expert_mod;
    G_CPTR(Hix2Hi2ExpertDesc) desc = &reinterpret_cast<G_CPTR(Hix2Hi2ExpertDesc)>(args.experts_desc_va)[eid];
    G_CPTR(uint16_t) ics = reinterpret_cast<G_CPTR(uint16_t)>(desc->inv_col_scale_va);
    const uint32_t k_pad = args.k_pad;
    const uint32_t k_len = args.k_len;
    const uint32_t tiles = k_pad >> 7;
    G_PTR(int8_t) row_out = reinterpret_cast<G_PTR(int8_t)>(args.out_i8_va) + static_cast<uint64_t>(pid) * k_pad;
    G_PTR(float) sc_out = reinterpret_cast<G_PTR(float)>(args.out_sc_va);

    auto load_tile = [&](uint32_t t, float (&a)[4]) {
        const uint32_t base_c = t * 128u + lane * 4u;
        if (args.use_swiglu == 0u) {
            G_CPTR(uint16_t) xp = reinterpret_cast<G_CPTR(uint16_t)>(args.x_va) + static_cast<uint64_t>(xrow) * k_len;
            const uint2 xv = *reinterpret_cast<G_CPTR(uint2)>(xp + base_c);
            float xf[4];
            kir_unpack_h2x2(xv, xf);
            uint2 iv = make_uint2(0x3C003C00u, 0x3C003C00u);
            const bool vec_ics = (ics != nullptr) && ((base_c + 4u) <= k_len) && ((reinterpret_cast<uint64_t>(ics) & 7ull) == 0ull);
            if (vec_ics) iv = *reinterpret_cast<G_CPTR(uint2)>(ics + base_c);
            float icf[4];
            kir_unpack_h2x2(iv, icf);
            #pragma unroll
            for (int i = 0; i < 4; ++i) {
                float v = (base_c + static_cast<uint32_t>(i) < k_len) ? xf[i] : 0.0f;
                if (ics != nullptr) {
                    v *= vec_ics ? icf[i] : hix2_h_bits2f(ics[base_c + static_cast<uint32_t>(i)]);
                }
                a[i] = v * hix2_rademacher_sign(HIX2_SEED_COL, base_c + static_cast<uint32_t>(i));
            }
        } else {
            G_CPTR(uint16_t) gp = reinterpret_cast<G_CPTR(uint16_t)>(args.x_va) + static_cast<uint64_t>(xrow) * (2u * k_len);
            G_CPTR(uint16_t) up = gp + k_len;
            const uint32_t act_off = args.act_off;
            const uint32_t col_off = args.col_off;
            const bool fast_vec = (base_c >= act_off) && ((base_c + 4u) <= (act_off + k_len)) &&
                ((reinterpret_cast<uint64_t>(gp + (base_c - act_off)) & 7ull) == 0ull) &&
                ((reinterpret_cast<uint64_t>(up + (base_c - act_off)) & 7ull) == 0ull);
            if (fast_vec) {
                const uint32_t c_loc0 = base_c - act_off;
                const uint2 gv2 = *reinterpret_cast<G_CPTR(uint2)>(gp + c_loc0);
                const uint2 uv2 = *reinterpret_cast<G_CPTR(uint2)>(up + c_loc0);
                uint2 iv2 = make_uint2(0x3C003C00u, 0x3C003C00u);
                const bool vec_ics = (ics != nullptr) && ((reinterpret_cast<uint64_t>(ics + base_c) & 7ull) == 0ull);
                if (vec_ics) iv2 = *reinterpret_cast<G_CPTR(uint2)>(ics + base_c);
                float gf[4], uf[4], icf[4];
                kir_unpack_h2x2(gv2, gf);
                kir_unpack_h2x2(uv2, uf);
                kir_unpack_h2x2(iv2, icf);
                #pragma unroll
                for (int i = 0; i < 4; ++i) {
                    float v = kir_fwht_eval_swiglu<HIX2_ACT_SWIGLU_SOFTCAPPED>(gf[i], uf[i], args.gate_cap, args.up_cap);
                    if (ics != nullptr) v *= vec_ics ? icf[i] : hix2_h_bits2f(ics[base_c + static_cast<uint32_t>(i)]);
                    a[i] = v * hix2_rademacher_sign(HIX2_SEED_COL, col_off + base_c + static_cast<uint32_t>(i));
                }
            } else {
                #pragma unroll
                for (int i = 0; i < 4; ++i) {
                    const uint32_t c_pad = base_c + static_cast<uint32_t>(i);
                    float v = 0.0f;
                    if (c_pad >= act_off && c_pad < act_off + k_len) {
                        const uint32_t c_loc = c_pad - act_off;
                        const float g = hix2_h_bits2f(gp[c_loc]);
                        const float u = hix2_h_bits2f(up[c_loc]);
                        v = kir_fwht_eval_swiglu<HIX2_ACT_SWIGLU_SOFTCAPPED>(g, u, args.gate_cap, args.up_cap);
                        if (ics != nullptr) v *= hix2_h_bits2f(ics[c_pad]);
                        v *= hix2_rademacher_sign(HIX2_SEED_COL, col_off + c_pad);
                    }
                    a[i] = v;
                }
            }
        }
        hix2_fwht128_wave32_regs(a, lane);
    };

    __shared__ float s_am[8];
    float am = 0.0f;
    if (tiles <= 32u) {
        float regs[4][4];
        #pragma unroll
        for (uint32_t slot = 0u; slot < 4u; ++slot) {
            const uint32_t t = wave + slot * 8u;
            if (t < tiles) {
                load_tile(t, regs[slot]);
                #pragma unroll
                for (int i = 0; i < 4; ++i) am = fmaxf(am, fabsf(regs[slot][i]));
            }
        }
        const float tok_am = kir_fwht_reduce_tok_am(am, wave, lane, s_am);
        const float inv = (tok_am > 0.0f) ? (127.0f / tok_am) : 0.0f;
        #pragma unroll
        for (uint32_t slot = 0u; slot < 4u; ++slot) {
            const uint32_t t = wave + slot * 8u;
            if (t < tiles) {
                const uint32_t base_c = t * 128u + lane * 4u;
                *reinterpret_cast<G_PTR(uint32_t)>(row_out + base_c) =
                    hix2_pack_i8x4_from_f(regs[slot][0], regs[slot][1], regs[slot][2], regs[slot][3], inv);
            }
        }
        if (tid == 0u) sc_out[pid] = tok_am * (1.0f / 127.0f);
    } else {
        for (uint32_t t = wave; t < tiles; t += 8u) {
            float tmp[4];
            load_tile(t, tmp);
            #pragma unroll
            for (int i = 0; i < 4; ++i) am = fmaxf(am, fabsf(tmp[i]));
        }
        const float tok_am = kir_fwht_reduce_tok_am(am, wave, lane, s_am);
        const float inv = (tok_am > 0.0f) ? (127.0f / tok_am) : 0.0f;
        for (uint32_t t = wave; t < tiles; t += 8u) {
            float tmp[4];
            load_tile(t, tmp);
            const uint32_t base_c = t * 128u + lane * 4u;
            *reinterpret_cast<G_PTR(uint32_t)>(row_out + base_c) =
                hix2_pack_i8x4_from_f(tmp[0], tmp[1], tmp[2], tmp[3], inv);
        }
        if (tid == 0u) sc_out[pid] = tok_am * (1.0f / 127.0f);
    }
}

// ---------------------------------------------------------------------------
// 3. Compile-Time Decode Traits (`Hi2V4Fp16Trait`, `Hi2V4Int8Trait`, `Hi2V5Int8Trait`)
// ---------------------------------------------------------------------------

struct Hi2V4Fp16Trait {
    using AccT = float;
    using ActT = uint16_t;
    using DescT = Hix2Hi2ExpertDesc;

    static constexpr bool IS_V5 = false;
    static constexpr bool IS_A16 = true;
    static constexpr bool HAS_ROW_ID = true;
    static constexpr bool HAS_X_SC = false;
    static constexpr bool SWZ_A = false;
    static constexpr uint32_t BN = 256u;
    static constexpr uint32_t N_PER_WAVE = 64u;
    static constexpr uint32_t RDNA2_COLS_PER_T = 2u;
    static constexpr uint32_t RDNA3_WMMA_N = 4u;
    static constexpr uint32_t NBUF = 1u;
    static constexpr uint32_t LDS_PAD = 8u;
    static constexpr uint32_t LDS_STRIDE = 128u + LDS_PAD;
    static constexpr uint32_t CPR = 16u;

    union LutStorage {
        uint32_t i4_pair[256];
        uint2 i2_quad[256];
    };

    __device__ __forceinline__ static void load_lut(
        uint32_t mode,
        uint32_t tid,
        uint32_t threads,
        G_CPTR(uint16_t) cb4,
        G_CPTR(uint16_t) cb2,
        LutStorage& lut) {
        if (mode == 1u) {
            for (uint32_t t = tid; t < 256u; t += threads) {
                const uint32_t c0 = cb4[t & 0xFu];
                const uint32_t c1 = cb4[t >> 4];
                lut.i4_pair[t] = c0 | (c1 << 16);
            }
        } else if (mode == 2u) {
            for (uint32_t t = tid; t < 256u; t += threads) {
                const uint32_t e0 = cb2[t & 3u];
                const uint32_t e1 = cb2[(t >> 2) & 3u];
                const uint32_t e2 = cb2[(t >> 4) & 3u];
                const uint32_t e3 = cb2[(t >> 6) & 3u];
                lut.i2_quad[t] = make_uint2(e0 | (e1 << 16), e2 | (e3 << 16));
            }
        }
    }
};

struct Hi2V4Int8Trait {
    using AccT = int32_t;
    using ActT = int8_t;
    using DescT = Hix2Hi2ExpertDesc;

    static constexpr bool IS_V5 = false;
    static constexpr bool IS_A16 = false;
    static constexpr bool HAS_ROW_ID = true;
    static constexpr bool HAS_X_SC = true;
    static constexpr bool SWZ_A = false;
    static constexpr uint32_t BN = 512u;
    static constexpr uint32_t N_PER_WAVE = 128u;
    static constexpr uint32_t RDNA2_COLS_PER_T = 4u;
    static constexpr uint32_t RDNA3_WMMA_N = 8u;
    static constexpr uint32_t NBUF = 2u;
    static constexpr uint32_t LDS_PAD = 0u;
    static constexpr uint32_t LDS_STRIDE = 128u;
    static constexpr uint32_t CPR = 8u;

    union LutStorage {
        uint32_t i3_m8[256];
        uint16_t i4_pair[256];
        uint32_t i2_quad[256];
    };

    __device__ __forceinline__ static void load_lut(
        uint32_t mode,
        uint32_t tid,
        uint32_t threads,
        G_CPTR(Hix2Hi2ExpertDesc) desc,
        LutStorage& lut,
        uint32_t& cb0,
        uint32_t& cb1) {
        cb0 = 0u;
        cb1 = 0u;
        if (mode == 0u) {
            cb0 = desc->cb3_i8[1];
            cb1 = hix2_v_perm_u32(desc->cb3_i8[0], desc->cb3_i8[0], 0x00010203u);
            for (uint32_t t = tid; t < 256u; t += threads) {
                lut.i3_m8[t] = (t & 3u) | (((t >> 2) & 3u) << 8) | (((t >> 4) & 3u) << 16) | ((t >> 6) << 24);
            }
        } else if (mode == 1u) {
            const uint32_t cb4_w[4] = {desc->cb4_i8[0], desc->cb4_i8[1], desc->cb4_i8[2], desc->cb4_i8[3]};
            for (uint32_t t = tid; t < 256u; t += threads) {
                const uint32_t c0 = t & 0xFu;
                const uint32_t c1 = t >> 4;
                const uint32_t b0 = (cb4_w[c0 >> 2] >> ((c0 & 3u) * 8u)) & 0xFFu;
                const uint32_t b1 = (cb4_w[c1 >> 2] >> ((c1 & 3u) * 8u)) & 0xFFu;
                lut.i4_pair[t] = static_cast<uint16_t>(b0 | (b1 << 8));
            }
        } else {
            const uint32_t cb2 = desc->cb2_i8;
            for (uint32_t t = tid; t < 256u; t += threads) {
                const uint32_t sel = (t & 3u) | (((t >> 2) & 3u) << 8) | (((t >> 4) & 3u) << 16) | ((t >> 6) << 24);
                lut.i2_quad[t] = hix2_v_perm_u32(cb2, cb2, sel);
            }
        }
    }
};

struct Hi2V5Int8Trait {
    using AccT = int32_t;
    using ActT = int8_t;
    using DescT = Hix2Hi2V5Desc;

    static constexpr bool IS_V5 = true;
    static constexpr bool IS_A16 = false;
    static constexpr bool HAS_ROW_ID = false;
    static constexpr bool HAS_X_SC = true;
    static constexpr bool SWZ_A = true;
    static constexpr uint32_t BN = 256u;
    static constexpr uint32_t N_PER_WAVE = 64u;
    static constexpr uint32_t RDNA2_COLS_PER_T = 2u;
    static constexpr uint32_t RDNA3_WMMA_N = 4u;
    static constexpr uint32_t NBUF = 2u;
    static constexpr uint32_t LDS_PAD = 0u;
    static constexpr uint32_t LDS_STRIDE = 128u;
    static constexpr uint32_t CPR = 8u;

    struct LutStorage {};
};

// ---------------------------------------------------------------------------
// 4. Shared GEMV Primitives (HI2 v4 FP16 & HI2 v5 INT8)
// ---------------------------------------------------------------------------

// HI2 v4 bucket LUT loader (shared by hix2_hi2_gemv_f16 and hix2_batched_hi2_moe).
__device__ __forceinline__ bool kir_hi2_v4_load_lut(
    uint32_t bx,
    uint32_t tiles3,
    uint32_t tiles4,
    uint32_t c3,
    uint32_t c4,
    uint32_t c2,
    uint32_t tid,
    G_CPTR(uint16_t) cb4,
    G_CPTR(uint16_t) cb2,
    uint32_t* lds_i4,
    uint2* lds_i2,
    uint32_t& global_bucket_r) {
    if (bx < tiles3) {
        const uint32_t r = bx * 64u + tid;
        if (r >= c3) return false;
        global_bucket_r = r;
        return true;
    }
    if (bx < tiles3 + tiles4) {
        #pragma unroll
        for (uint32_t t = tid; t < 256u; t += 64u) {
            const uint32_t c0 = cb4[t & 0xFu];
            const uint32_t c1 = cb4[t >> 4];
            lds_i4[t] = c0 | (c1 << 16);
        }
        kir_lds_barrier();
        const uint32_t r = (bx - tiles3) * 64u + tid;
        if (r >= c4) return false;
        global_bucket_r = c3 + r;
        return true;
    }
    #pragma unroll
    for (uint32_t t = tid; t < 256u; t += 64u) {
        const uint32_t e0 = cb2[t & 3u];
        const uint32_t e1 = cb2[(t >> 2) & 3u];
        const uint32_t e2 = cb2[(t >> 4) & 3u];
        const uint32_t e3 = cb2[(t >> 6) & 3u];
        lds_i2[t] = make_uint2(e0 | (e1 << 16), e2 | (e3 << 16));
    }
    kir_lds_barrier();
    const uint32_t r = (bx - tiles3 - tiles4) * 64u + tid;
    if (r >= c2) return false;
    global_bucket_r = c3 + c4 + r;
    return true;
}

template <uint32_t Bits>
__device__ __forceinline__ void kir_hi2_v4_gemv_k_loop(
    G_CPTR(uint4) x_base,
    const uint32_t (&in_rows)[4],
    uint32_t n_m,
    uint32_t k_pad,
    bool sym,
    uint32_t cb3_pos_lo,
    uint32_t cb3_pos_hi,
    uint32_t cb3_neg_lo,
    uint32_t cb3_neg_hi,
    G_CPTR(uint32_t) w_ptr,
    uint32_t stride_p,
    uint32_t r,
    const uint32_t* lds_i4,
    const uint2* lds_i2,
    float (&acc)[4]) {
    const uint64_t k_v4 = static_cast<uint64_t>(k_pad >> 3);
    G_CPTR(uint4) x0 = x_base + static_cast<uint64_t>(in_rows[0]) * k_v4;

    if constexpr (Bits == 3u) {
        const uint32_t ng = k_pad / 32u;
        if (n_m == 1u) {
            if (sym) {
                for (uint32_t g = 0u; g < ng; ++g) {
                    const uint32_t w0 = __builtin_nontemporal_load(w_ptr + static_cast<uint64_t>(g * 3u + 0u) * stride_p + r);
                    const uint32_t w1 = __builtin_nontemporal_load(w_ptr + static_cast<uint64_t>(g * 3u + 1u) * stride_p + r);
                    const uint32_t s32 = __builtin_nontemporal_load(w_ptr + static_cast<uint64_t>(g * 3u + 2u) * stride_p + r);
                    acc[0] = hi2_v4_dot8_i3_perm_sym(w0, s32, x0[g * 4u + 0u], x0[g * 4u + 1u], cb3_pos_lo, cb3_pos_hi, acc[0]);
                    acc[0] = hi2_v4_dot8_i3_perm_sym(w1, s32 >> 16, x0[g * 4u + 2u], x0[g * 4u + 3u], cb3_pos_lo, cb3_pos_hi, acc[0]);
                }
            } else {
                for (uint32_t g = 0u; g < ng; ++g) {
                    const uint32_t w0 = __builtin_nontemporal_load(w_ptr + static_cast<uint64_t>(g * 3u + 0u) * stride_p + r);
                    const uint32_t w1 = __builtin_nontemporal_load(w_ptr + static_cast<uint64_t>(g * 3u + 1u) * stride_p + r);
                    const uint32_t s32 = __builtin_nontemporal_load(w_ptr + static_cast<uint64_t>(g * 3u + 2u) * stride_p + r);
                    acc[0] = hi2_v4_dot8_i3_perm(w0, s32, x0[g * 4u + 0u], x0[g * 4u + 1u], cb3_pos_lo, cb3_pos_hi, cb3_neg_lo, cb3_neg_hi, acc[0]);
                    acc[0] = hi2_v4_dot8_i3_perm(w1, s32 >> 16, x0[g * 4u + 2u], x0[g * 4u + 3u], cb3_pos_lo, cb3_pos_hi, cb3_neg_lo, cb3_neg_hi, acc[0]);
                }
            }
        } else {
            G_CPTR(uint4) x1 = x_base + static_cast<uint64_t>(in_rows[1]) * k_v4;
            G_CPTR(uint4) x2 = x_base + static_cast<uint64_t>(in_rows[2]) * k_v4;
            G_CPTR(uint4) x3 = x_base + static_cast<uint64_t>(in_rows[3]) * k_v4;
            for (uint32_t g = 0u; g < ng; ++g) {
                const uint32_t w0 = __builtin_nontemporal_load(w_ptr + static_cast<uint64_t>(g * 3u + 0u) * stride_p + r);
                const uint32_t w1 = __builtin_nontemporal_load(w_ptr + static_cast<uint64_t>(g * 3u + 1u) * stride_p + r);
                const uint32_t s32 = __builtin_nontemporal_load(w_ptr + static_cast<uint64_t>(g * 3u + 2u) * stride_p + r);
                uint32_t d[8];
                hi2_v4_decode8_i3(w0, s32, sym, cb3_pos_lo, cb3_pos_hi, cb3_neg_lo, cb3_neg_hi, d);
                acc[0] = hi2_v4_dot8_decoded(d, x0[g * 4u + 0u], x0[g * 4u + 1u], acc[0]);
                acc[1] = hi2_v4_dot8_decoded(d, x1[g * 4u + 0u], x1[g * 4u + 1u], acc[1]);
                if (n_m > 2u) acc[2] = hi2_v4_dot8_decoded(d, x2[g * 4u + 0u], x2[g * 4u + 1u], acc[2]);
                if (n_m > 3u) acc[3] = hi2_v4_dot8_decoded(d, x3[g * 4u + 0u], x3[g * 4u + 1u], acc[3]);
                hi2_v4_decode8_i3(w1, s32 >> 16, sym, cb3_pos_lo, cb3_pos_hi, cb3_neg_lo, cb3_neg_hi, d);
                acc[0] = hi2_v4_dot8_decoded(d, x0[g * 4u + 2u], x0[g * 4u + 3u], acc[0]);
                acc[1] = hi2_v4_dot8_decoded(d, x1[g * 4u + 2u], x1[g * 4u + 3u], acc[1]);
                if (n_m > 2u) acc[2] = hi2_v4_dot8_decoded(d, x2[g * 4u + 2u], x2[g * 4u + 3u], acc[2]);
                if (n_m > 3u) acc[3] = hi2_v4_dot8_decoded(d, x3[g * 4u + 2u], x3[g * 4u + 3u], acc[3]);
            }
        }
    } else if constexpr (Bits == 4u) {
        const uint32_t nw = k_pad / 8u;
        G_CPTR(uint4) x1 = x_base + static_cast<uint64_t>(in_rows[1]) * k_v4;
        G_CPTR(uint4) x2 = x_base + static_cast<uint64_t>(in_rows[2]) * k_v4;
        G_CPTR(uint4) x3 = x_base + static_cast<uint64_t>(in_rows[3]) * k_v4;
        for (uint32_t wi = 0u; wi < nw; ++wi) {
            const uint32_t w = __builtin_nontemporal_load(w_ptr + static_cast<uint64_t>(wi) * stride_p + r);
            const uint32_t d0 = lds_i4[w & 0xFFu];
            const uint32_t d1 = lds_i4[(w >> 8) & 0xFFu];
            const uint32_t d2 = lds_i4[(w >> 16) & 0xFFu];
            const uint32_t d3 = lds_i4[w >> 24];
            auto dot4 = [&](G_CPTR(uint4) xv, float a) -> float {
                const uint4 x = xv[wi];
                a = hix2_dot2_u32(d0, x.x, a);
                a = hix2_dot2_u32(d1, x.y, a);
                a = hix2_dot2_u32(d2, x.z, a);
                a = hix2_dot2_u32(d3, x.w, a);
                return a;
            };
            acc[0] = dot4(x0, acc[0]);
            if (n_m > 1u) acc[1] = dot4(x1, acc[1]);
            if (n_m > 2u) acc[2] = dot4(x2, acc[2]);
            if (n_m > 3u) acc[3] = dot4(x3, acc[3]);
        }
    } else {
        const uint32_t nw = k_pad / 16u;
        G_CPTR(uint4) x1 = x_base + static_cast<uint64_t>(in_rows[1]) * k_v4;
        G_CPTR(uint4) x2 = x_base + static_cast<uint64_t>(in_rows[2]) * k_v4;
        G_CPTR(uint4) x3 = x_base + static_cast<uint64_t>(in_rows[3]) * k_v4;
        for (uint32_t wi = 0u; wi < nw; ++wi) {
            const uint32_t w = __builtin_nontemporal_load(w_ptr + static_cast<uint64_t>(wi) * stride_p + r);
            const uint2 d0 = lds_i2[w & 0xFFu];
            const uint2 d1 = lds_i2[(w >> 8) & 0xFFu];
            const uint2 d2 = lds_i2[(w >> 16) & 0xFFu];
            const uint2 d3 = lds_i2[w >> 24];
            auto dot2 = [&](G_CPTR(uint4) xv, float a) -> float {
                const uint4 lo = xv[wi * 2u + 0u];
                const uint4 hi = xv[wi * 2u + 1u];
                a = hix2_dot2_u32(d0.x, lo.x, a); a = hix2_dot2_u32(d0.y, lo.y, a);
                a = hix2_dot2_u32(d1.x, lo.z, a); a = hix2_dot2_u32(d1.y, lo.w, a);
                a = hix2_dot2_u32(d2.x, hi.x, a); a = hix2_dot2_u32(d2.y, hi.y, a);
                a = hix2_dot2_u32(d3.x, hi.z, a); a = hix2_dot2_u32(d3.y, hi.w, a);
                return a;
            };
            acc[0] = dot2(x0, acc[0]);
            if (n_m > 1u) acc[1] = dot2(x1, acc[1]);
            if (n_m > 2u) acc[2] = dot2(x2, acc[2]);
            if (n_m > 3u) acc[3] = dot2(x3, acc[3]);
        }
    }
}

__device__ __forceinline__ void kir_hi2_v4_dot_rows(
    G_CPTR(uint4) x_base,
    const uint32_t (&in_rows)[4],
    uint32_t n_m,
    uint32_t bx,
    uint32_t tiles3,
    uint32_t tiles4,
    uint32_t c3,
    uint32_t c4,
    uint32_t c2,
    uint32_t k_pad,
    bool sym,
    uint32_t cb3_pos_lo,
    uint32_t cb3_pos_hi,
    uint32_t cb3_neg_lo,
    uint32_t cb3_neg_hi,
    G_CPTR(uint32_t) w_i3,
    G_CPTR(uint32_t) w_i4,
    G_CPTR(uint32_t) w_i2,
    G_CPTR(uint16_t) row_scale,
    G_CPTR(uint16_t) row_id,
    const uint32_t* lds_i4,
    const uint2* lds_i2,
    uint32_t global_bucket_r,
    G_PTR(uint16_t) out_base,
    uint32_t out_stride,
    const uint32_t (&out_rows)[4]) {
    float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    if (bx < tiles3) {
        kir_hi2_v4_gemv_k_loop<3u>(
            x_base, in_rows, n_m, k_pad, sym, cb3_pos_lo, cb3_pos_hi, cb3_neg_lo, cb3_neg_hi,
            w_i3, (c3 + 3u) & ~3u, global_bucket_r, lds_i4, lds_i2, acc);
    } else if (bx < tiles3 + tiles4) {
        kir_hi2_v4_gemv_k_loop<4u>(
            x_base, in_rows, n_m, k_pad, sym, cb3_pos_lo, cb3_pos_hi, cb3_neg_lo, cb3_neg_hi,
            w_i4, (c4 + 3u) & ~3u, global_bucket_r - c3, lds_i4, lds_i2, acc);
    } else {
        kir_hi2_v4_gemv_k_loop<2u>(
            x_base, in_rows, n_m, k_pad, sym, cb3_pos_lo, cb3_pos_hi, cb3_neg_lo, cb3_neg_hi,
            w_i2, (c2 + 3u) & ~3u, global_bucket_r - (c3 + c4), lds_i4, lds_i2, acc);
    }

    const float sc = hix2_h_bits2f(row_scale[global_bucket_r]);
    const uint32_t dst_row = static_cast<uint32_t>(row_id[global_bucket_r]);
    #pragma unroll
    for (uint32_t m = 0u; m < 4u; ++m) {
        if (m == 0u || m < n_m) {
            out_base[static_cast<uint64_t>(out_rows[m]) * out_stride + dst_row] = hix2_f2h_bits(acc[m] * sc);
        }
    }
}

__device__ __forceinline__ void kir_hi2_v4_gemv_f16_run(const Hix2GemvArgs& args) {
    __shared__ Hi2V4Fp16Trait::LutStorage lds;

    const uint32_t m_base = static_cast<uint32_t>(blockIdx.y) * 4u;
    if (m_base >= args.m_tokens) return;
    const uint32_t rem_m = args.m_tokens - m_base;
    const uint32_t n_m = (rem_m < 4u) ? rem_m : 4u;
    const bool sym = (args.cb3_pack[2] == args.cb3_pack[0]) &&
                     (args.cb3_pack[3] == (args.cb3_pack[1] ^ 0x80808080u));

    const uint32_t tid = static_cast<uint32_t>(threadIdx.x);
    const uint32_t bx = static_cast<uint32_t>(blockIdx.x);
    const uint32_t tiles3 = (args.c3 + 63u) / 64u;
    const uint32_t tiles4 = (args.c4 + 63u) / 64u;

    uint32_t global_bucket_r = 0u;
    if (!kir_hi2_v4_load_lut(
            bx, tiles3, tiles4, args.c3, args.c4, args.c2, tid,
            reinterpret_cast<G_CPTR(uint16_t)>(args.cb4_va),
            reinterpret_cast<G_CPTR(uint16_t)>(args.cb2_va),
            lds.i4_pair, lds.i2_quad, global_bucket_r)) {
        return;
    }

    const uint32_t in_rows[4] = {
        m_base + 0u,
        m_base + (n_m > 1u ? 1u : 0u),
        m_base + (n_m > 2u ? 2u : 0u),
        m_base + (n_m > 3u ? 3u : 0u),
    };
    const uint32_t out_rows[4] = {m_base + 0u, m_base + 1u, m_base + 2u, m_base + 3u};
    kir_hi2_v4_dot_rows(
        reinterpret_cast<G_CPTR(uint4)>(args.x_rot_va),
        in_rows, n_m, bx, tiles3, tiles4, args.c3, args.c4, args.c2, args.k_pad,
        sym, args.cb3_pack[0], args.cb3_pack[1], args.cb3_pack[2], args.cb3_pack[3],
        reinterpret_cast<G_CPTR(uint32_t)>(args.w_i3_va),
        reinterpret_cast<G_CPTR(uint32_t)>(args.w_i4_va),
        reinterpret_cast<G_CPTR(uint32_t)>(args.w_i2_va),
        reinterpret_cast<G_CPTR(uint16_t)>(args.row_scale_va),
        reinterpret_cast<G_CPTR(uint16_t)>(args.row_id_va),
        lds.i4_pair, lds.i2_quad, global_bucket_r,
        reinterpret_cast<G_PTR(uint16_t)>(args.out_va),
        args.r_total, out_rows);
}

// Unified HI2 v5 GEMV K-loop across nb={8,4,3,2} and both single (1..4) and multi8 (1..8).
template <uint32_t V>
struct Hi2NmTag {
    static constexpr uint32_t value = V;
};

template <uint32_t Bits, bool UseSlc, bool HasSplitK, uint32_t MaxM, bool IsPackedM8, bool RuntimeM = IsPackedM8>
__device__ __forceinline__ void kir_hi2_v5_gemv_k_loop_bits(
    G_CPTR(uint32_t) __restrict__ w_blk,
    G_CPTR(int8_t) __restrict__ x_i8_base,
    G_CPTR(Hix2Hi2V5Desc) desc,
    uint32_t k_cols,
    uint32_t sub_tid,
    uint32_t sk_idx,
    uint32_t split_k,
    uint32_t count,
    uint32_t x_lo,
    uint32_t x_hi,
    int32_t (&acc)[MaxM]) {
    auto get_xrow = [&](uint32_t m) __attribute__((always_inline)) -> uint32_t {
        if constexpr (IsPackedM8) {
            return (((m < 4u) ? x_lo : x_hi) >> ((m & 3u) * 8u)) & 0xffu;
        } else {
            return m;
        }
    };
    auto m_active = [&](uint32_t m) __attribute__((always_inline)) -> bool {
        if constexpr (RuntimeM) {
            return m < count;
        } else {
            return true;
        }
    };
    auto dot_u4_m = [&](uint32_t m, const uint32_t (&q)[4], uint4 xv) __attribute__((always_inline)) {
        acc[m] = sdot4_i8(static_cast<int32_t>(q[0]), static_cast<int32_t>(xv.x), acc[m]);
        acc[m] = sdot4_i8(static_cast<int32_t>(q[1]), static_cast<int32_t>(xv.y), acc[m]);
        acc[m] = sdot4_i8(static_cast<int32_t>(q[2]), static_cast<int32_t>(xv.z), acc[m]);
        acc[m] = sdot4_i8(static_cast<int32_t>(q[3]), static_cast<int32_t>(xv.w), acc[m]);
    };

    if constexpr (Bits == 8u) {
        const uint32_t n_it = k_cols >> 4;
        const uint32_t lo = HasSplitK ? (n_it * sk_idx) / split_k : 0u;
        const uint32_t hi = HasSplitK ? (n_it * (sk_idx + 1u)) / split_k : n_it;
        G_CPTR(uint4) __restrict__ x_v4 = reinterpret_cast<G_CPTR(uint4)>(x_i8_base);
        if constexpr (!IsPackedM8 && MaxM == 1u) {
            uint32_t wi = lo;
            for (; wi + 2u <= hi; wi += 2u) {
                const uint32_t bw0 = wi * 4u;
                const uint32_t bw1 = bw0 + 4u;
                const uint32_t q0[4] = {
                    hi2_load_u32_slc<UseSlc>(w_blk + static_cast<uint64_t>(bw0 + 0u) * 64u + sub_tid),
                    hi2_load_u32_slc<UseSlc>(w_blk + static_cast<uint64_t>(bw0 + 1u) * 64u + sub_tid),
                    hi2_load_u32_slc<UseSlc>(w_blk + static_cast<uint64_t>(bw0 + 2u) * 64u + sub_tid),
                    hi2_load_u32_slc<UseSlc>(w_blk + static_cast<uint64_t>(bw0 + 3u) * 64u + sub_tid),
                };
                const uint32_t q1[4] = {
                    hi2_load_u32_slc<UseSlc>(w_blk + static_cast<uint64_t>(bw1 + 0u) * 64u + sub_tid),
                    hi2_load_u32_slc<UseSlc>(w_blk + static_cast<uint64_t>(bw1 + 1u) * 64u + sub_tid),
                    hi2_load_u32_slc<UseSlc>(w_blk + static_cast<uint64_t>(bw1 + 2u) * 64u + sub_tid),
                    hi2_load_u32_slc<UseSlc>(w_blk + static_cast<uint64_t>(bw1 + 3u) * 64u + sub_tid),
                };
                dot_u4_m(0u, q0, x_v4[wi]);
                dot_u4_m(0u, q1, x_v4[wi + 1u]);
            }
            if (wi < hi) {
                const uint32_t bw = wi * 4u;
                const uint32_t q0[4] = {
                    hi2_load_u32_slc<UseSlc>(w_blk + static_cast<uint64_t>(bw + 0u) * 64u + sub_tid),
                    hi2_load_u32_slc<UseSlc>(w_blk + static_cast<uint64_t>(bw + 1u) * 64u + sub_tid),
                    hi2_load_u32_slc<UseSlc>(w_blk + static_cast<uint64_t>(bw + 2u) * 64u + sub_tid),
                    hi2_load_u32_slc<UseSlc>(w_blk + static_cast<uint64_t>(bw + 3u) * 64u + sub_tid),
                };
                dot_u4_m(0u, q0, x_v4[wi]);
            }
        } else {
            for (uint32_t wi = lo; wi < hi; ++wi) {
                const uint32_t base_w = wi * 4u;
                const uint32_t q[4] = {
                    hi2_load_u32_slc<UseSlc>(w_blk + static_cast<uint64_t>(base_w + 0u) * 64u + sub_tid),
                    hi2_load_u32_slc<UseSlc>(w_blk + static_cast<uint64_t>(base_w + 1u) * 64u + sub_tid),
                    hi2_load_u32_slc<UseSlc>(w_blk + static_cast<uint64_t>(base_w + 2u) * 64u + sub_tid),
                    hi2_load_u32_slc<UseSlc>(w_blk + static_cast<uint64_t>(base_w + 3u) * 64u + sub_tid),
                };
                if constexpr (IsPackedM8) {
                    #pragma unroll
                    for (uint32_t m = 0u; m < MaxM; ++m) {
                        if (m_active(m)) dot_u4_m(m, q, x_v4[get_xrow(m) * n_it + wi]);
                    }
                } else {
                    uint4 xs[MaxM];
                    #pragma unroll
                    for (uint32_t m = 0u; m < MaxM; ++m) xs[m] = x_v4[m * n_it + wi];
                    #pragma unroll
                    for (uint32_t m = 0u; m < MaxM; ++m) dot_u4_m(m, q, xs[m]);
                }
            }
        }
    } else if constexpr (Bits == 4u) {
        const uint32_t nw = k_cols >> 3;
        const uint32_t lo = HasSplitK ? (nw * sk_idx) / split_k : 0u;
        const uint32_t hi = HasSplitK ? (nw * (sk_idx + 1u)) / split_k : nw;
        const uint32_t cb0 = desc->cb4_i8[0];
        const uint32_t cb1 = desc->cb4_i8[1];
        const uint32_t cb2 = desc->cb4_i8[2];
        const uint32_t cb3 = desc->cb4_i8[3];
        G_CPTR(uint2) __restrict__ x_v2 = reinterpret_cast<G_CPTR(uint2)>(x_i8_base);
        uint32_t wi = lo;
        if constexpr (!RuntimeM) {
            for (; wi + 4u <= hi; wi += 4u) {
                const uint32_t ws[4] = {
                    hi2_load_u32_slc<UseSlc>(w_blk + static_cast<uint64_t>(wi + 0u) * 64u + sub_tid),
                    hi2_load_u32_slc<UseSlc>(w_blk + static_cast<uint64_t>(wi + 1u) * 64u + sub_tid),
                    hi2_load_u32_slc<UseSlc>(w_blk + static_cast<uint64_t>(wi + 2u) * 64u + sub_tid),
                    hi2_load_u32_slc<UseSlc>(w_blk + static_cast<uint64_t>(wi + 3u) * 64u + sub_tid),
                };
                uint2 xs[MaxM][4];
                #pragma unroll
                for (uint32_t m = 0u; m < MaxM; ++m) {
                    #pragma unroll
                    for (uint32_t j = 0u; j < 4u; ++j) xs[m][j] = x_v2[m * nw + wi + j];
                }
                #pragma unroll
                for (uint32_t j = 0u; j < 4u; ++j) {
                    uint32_t q0, q1;
                    hi2_v5_unpack_i4_2(ws[j], cb0, cb1, cb2, cb3, q0, q1);
                    #pragma unroll
                    for (uint32_t m = 0u; m < MaxM; ++m) {
                        acc[m] = sdot4_i8(static_cast<int32_t>(q0), static_cast<int32_t>(xs[m][j].x), acc[m]);
                        acc[m] = sdot4_i8(static_cast<int32_t>(q1), static_cast<int32_t>(xs[m][j].y), acc[m]);
                    }
                }
            }
        }
        for (; wi < hi; ++wi) {
            const uint32_t w = hi2_load_u32_slc<UseSlc>(w_blk + static_cast<uint64_t>(wi) * 64u + sub_tid);
            uint32_t q0, q1;
            hi2_v5_unpack_i4_2(w, cb0, cb1, cb2, cb3, q0, q1);
            #pragma unroll
            for (uint32_t m = 0u; m < MaxM; ++m) {
                if (m_active(m)) {
                    const uint2 xm = x_v2[get_xrow(m) * nw + wi];
                    acc[m] = sdot4_i8(static_cast<int32_t>(q0), static_cast<int32_t>(xm.x), acc[m]);
                    acc[m] = sdot4_i8(static_cast<int32_t>(q1), static_cast<int32_t>(xm.y), acc[m]);
                }
            }
        }
    } else if constexpr (Bits == 3u) {
        const uint32_t ng = k_cols >> 5;
        const uint32_t lo = HasSplitK ? (ng * sk_idx) / split_k : 0u;
        const uint32_t hi = HasSplitK ? (ng * (sk_idx + 1u)) / split_k : ng;
        const uint32_t cb3_pos = desc->cb3_i8_pos;
        const uint32_t cb3_neg = desc->cb3_i8_neg;
        G_CPTR(uint4) __restrict__ x_v4 = reinterpret_cast<G_CPTR(uint4)>(x_i8_base);
        const uint32_t x4_stride = k_cols >> 4;
        for (uint32_t gi = lo; gi < hi; ++gi) {
            const uint32_t w0 = hi2_load_u32_slc<UseSlc>(w_blk + static_cast<uint64_t>(gi * 3u + 0u) * 64u + sub_tid);
            const uint32_t w1 = hi2_load_u32_slc<UseSlc>(w_blk + static_cast<uint64_t>(gi * 3u + 1u) * 64u + sub_tid);
            const uint32_t w2 = hi2_load_u32_slc<UseSlc>(w_blk + static_cast<uint64_t>(gi * 3u + 2u) * 64u + sub_tid);
            uint32_t q[8];
            hi2_v5_unpack_i3_8(w0, w1, w2, cb3_pos, cb3_neg, q);
            const uint32_t q_lo[4] = {q[0], q[1], q[2], q[3]};
            const uint32_t q_hi[4] = {q[4], q[5], q[6], q[7]};
            #pragma unroll
            for (uint32_t m = 0u; m < MaxM; ++m) {
                if (m_active(m)) {
                    const uint32_t base_m = get_xrow(m) * x4_stride + gi * 2u;
                    dot_u4_m(m, q_lo, x_v4[base_m + 0u]);
                    dot_u4_m(m, q_hi, x_v4[base_m + 1u]);
                }
            }
        }
    } else {
        const uint32_t nw = k_cols >> 4;
        const uint32_t lo = HasSplitK ? (nw * sk_idx) / split_k : 0u;
        const uint32_t hi = HasSplitK ? (nw * (sk_idx + 1u)) / split_k : nw;
        const uint32_t cb2_i8 = desc->cb2_i8;
        G_CPTR(uint4) __restrict__ x_v4 = reinterpret_cast<G_CPTR(uint4)>(x_i8_base);
        uint32_t wi = lo;
        if constexpr (!IsPackedM8) {
            for (; wi + 4u <= hi; wi += 4u) {
                const uint32_t ws[4] = {
                    hi2_load_u32_slc<UseSlc>(w_blk + static_cast<uint64_t>(wi + 0u) * 64u + sub_tid),
                    hi2_load_u32_slc<UseSlc>(w_blk + static_cast<uint64_t>(wi + 1u) * 64u + sub_tid),
                    hi2_load_u32_slc<UseSlc>(w_blk + static_cast<uint64_t>(wi + 2u) * 64u + sub_tid),
                    hi2_load_u32_slc<UseSlc>(w_blk + static_cast<uint64_t>(wi + 3u) * 64u + sub_tid),
                };
                #pragma unroll
                for (uint32_t j = 0u; j < 4u; ++j) {
                    uint32_t q[4];
                    hi2_v5_unpack_i2_4(ws[j], cb2_i8, q);
                    #pragma unroll
                    for (uint32_t m = 0u; m < MaxM; ++m) {
                        if (m_active(m)) dot_u4_m(m, q, x_v4[get_xrow(m) * nw + wi + j]);
                    }
                }
            }
        }
        for (; wi < hi; ++wi) {
            const uint32_t w = hi2_load_u32_slc<UseSlc>(w_blk + static_cast<uint64_t>(wi) * 64u + sub_tid);
            uint32_t q[4];
            hi2_v5_unpack_i2_4(w, cb2_i8, q);
            #pragma unroll
            for (uint32_t m = 0u; m < MaxM; ++m) {
                if (m_active(m)) dot_u4_m(m, q, x_v4[get_xrow(m) * nw + wi]);
            }
        }
    }
}

template <uint32_t MaxM, bool IsPackedM8, bool ConvSilu, bool SplitK, uint32_t CtaSk, typename ArgsT>
__device__ __forceinline__ void kir_hi2_v5_gemv_epilogue(
    const ArgsT& args,
    G_CPTR(Hix2Hi2V5Desc) desc,
    G_CPTR(float) __restrict__ x_sc,
    uint32_t tid,
    uint32_t sub_tid,
    uint32_t sk_idx,
    uint32_t row,
    uint32_t r_total,
    uint32_t count,
    uint32_t m_base,
    uint32_t out_row_base,
    uint32_t x_lo,
    uint32_t x_hi,
    uint32_t op_lo,
    uint32_t op_hi,
    int32_t (&acc)[MaxM]) {
    const uint64_t out_stride = static_cast<uint64_t>(args.out_stride);

    if constexpr (SplitK) {
        G_PTR(int32_t) __restrict__ part = reinterpret_cast<G_PTR(int32_t)>(args.out_va) +
                                           static_cast<uint64_t>(sk_idx) * args.m_tokens * out_stride;
        #pragma unroll
        for (uint32_t m = 0u; m < MaxM; ++m) {
            if (m < count) part[static_cast<uint64_t>(m_base + m) * out_stride + row] = acc[m];
        }
        return;
    }

    if constexpr (CtaSk > 1u) {
        kir_v5_cta_sk_reduce_core<CtaSk, MaxM>(tid, sub_tid, sk_idx, count, acc);
        if (sk_idx != 0u || row >= r_total) return;
    }

    auto get_xrow = [&](uint32_t m) __attribute__((always_inline)) -> uint32_t {
        if constexpr (IsPackedM8) {
            return (((m < 4u) ? x_lo : x_hi) >> ((m & 3u) * 8u)) & 0xffu;
        } else {
            return m_base + m;
        }
    };
    auto get_orow = [&](uint32_t m) __attribute__((always_inline)) -> uint64_t {
        if constexpr (IsPackedM8) {
            return static_cast<uint64_t>((((m < 4u) ? op_lo : op_hi) >> ((m & 3u) * 8u)) & 0xffu);
        } else {
            return static_cast<uint64_t>(out_row_base) + m;
        }
    };

    const float rs = reinterpret_cast<G_CPTR(float)>(desc->row_scale_va)[row];
    if constexpr (ConvSilu) {
        if (args.kernel_size != 4u) return;
        G_CPTR(uint16_t) cw = reinterpret_cast<G_CPTR(uint16_t)>(args.conv_w_va) + static_cast<uint64_t>(row) * 4u;
        const float w0 = hix2_h_bits2f(cw[0]);
        const float w1 = hix2_h_bits2f(cw[1]);
        const float w2 = hix2_h_bits2f(cw[2]);
        const float w3 = hix2_h_bits2f(cw[3]);
        G_PTR(uint16_t) __restrict__ out16 = reinterpret_cast<G_PTR(uint16_t)>(args.out_va);
        if constexpr (!IsPackedM8) {
            if (args.batched_slots == 1u) {
                #pragma unroll
                for (uint32_t ti = 0u; ti < 4u; ++ti) {
                    if (ti < count) {
                        const uint16_t x_b = hi2_v5_scale_to_f16(acc[ti], rs, x_sc[m_base + ti]);
                        G_PTR(uint16_t) st = reinterpret_cast<G_PTR(uint16_t)>(args.conv_state_vas[ti]) + static_cast<uint64_t>(row) * 3u;
                        const uint16_t h0 = st[0], h1 = st[1], h2 = st[2];
                        const float y = w0 * hix2_h_bits2f(h0) + w1 * hix2_h_bits2f(h1) +
                                        w2 * hix2_h_bits2f(h2) + w3 * hix2_h_bits2f(x_b);
                        out16[(static_cast<uint64_t>(m_base) + ti) * out_stride + row] =
                            hix2_f2h_bits(y / (1.0f + expf(-y)));
                        if (args.update_state != 0u) {
                            st[0] = h1; st[1] = h2; st[2] = x_b;
                        }
                    }
                }
                return;
            }
            if (args.batched_slots == 2u) {
                G_CPTR(uint16_t) st_init = reinterpret_cast<G_CPTR(uint16_t)>(args.conv_state_vas[0]) + static_cast<uint64_t>(row) * 3u;
                uint16_t h0 = st_init[0], h1 = st_init[1], h2 = st_init[2];
                #pragma unroll
                for (uint32_t ti = 0u; ti < 4u; ++ti) {
                    if (ti < count) {
                        const uint16_t x_b = hi2_v5_scale_to_f16(acc[ti], rs, x_sc[m_base + ti]);
                        const float y = w0 * hix2_h_bits2f(h0) + w1 * hix2_h_bits2f(h1) +
                                        w2 * hix2_h_bits2f(h2) + w3 * hix2_h_bits2f(x_b);
                        h0 = h1; h1 = h2; h2 = x_b;
                        out16[(static_cast<uint64_t>(m_base) + ti) * out_stride + row] =
                            hix2_f2h_bits(y / (1.0f + expf(-y)));
                        if (args.update_state != 0u) {
                            G_PTR(uint16_t) st_w = reinterpret_cast<G_PTR(uint16_t)>(args.conv_state_vas[ti]) + static_cast<uint64_t>(row) * 3u;
                            st_w[0] = h0; st_w[1] = h1; st_w[2] = h2;
                        }
                    }
                }
                return;
            }
        }
        G_PTR(uint16_t) st = reinterpret_cast<G_PTR(uint16_t)>(args.conv_state_vas[0]) + static_cast<uint64_t>(row) * 3u;
        uint16_t h0 = st[0], h1 = st[1], h2 = st[2];
        #pragma unroll
        for (uint32_t ti = 0u; ti < MaxM; ++ti) {
            if (ti < count) {
                const uint16_t x_b = hi2_v5_scale_to_f16(acc[ti], rs, x_sc[get_xrow(ti)]);
                const float y = w0 * hix2_h_bits2f(h0) + w1 * hix2_h_bits2f(h1) +
                                w2 * hix2_h_bits2f(h2) + w3 * hix2_h_bits2f(x_b);
                h0 = h1; h1 = h2; h2 = x_b;
                out16[get_orow(ti) * out_stride + row] = hix2_f2h_bits(y / (1.0f + expf(-y)));
            }
        }
        if (args.update_state != 0u) {
            st[0] = h0; st[1] = h1; st[2] = h2;
        }
    } else {
        if ((args.out_f32 & HIX2_V5_GEMM_OUT_F32_BIT) != 0u) {
            G_PTR(float) __restrict__ out32 = reinterpret_cast<G_PTR(float)>(args.out_va);
            #pragma unroll
            for (uint32_t m = 0u; m < MaxM; ++m) {
                if (m < count) {
                    out32[get_orow(m) * out_stride + row] =
                        static_cast<float>(acc[m]) * (rs * x_sc[get_xrow(m)]);
                }
            }
        } else {
            G_PTR(uint16_t) __restrict__ out16 = reinterpret_cast<G_PTR(uint16_t)>(args.out_va);
            #pragma unroll
            for (uint32_t m = 0u; m < MaxM; ++m) {
                if (m < count) {
                    out16[get_orow(m) * out_stride + row] =
                        hi2_v5_scale_to_f16(acc[m], rs, x_sc[get_xrow(m)]);
                }
            }
        }
    }
}

template <bool UseSlc, bool SplitK = false, uint32_t CtaSk = 1u, bool ConvSilu = false, typename ArgsT = Hix2V5GemvA8Args>
__device__ __forceinline__ void kir_hi2_v5_gemv_single_run(const ArgsT& args) {
    const uint32_t tid = static_cast<uint32_t>(threadIdx.x);
    const uint32_t sub_tid = (CtaSk > 1u) ? (tid & 63u) : tid;
    const uint32_t g = static_cast<uint32_t>(blockIdx.x);
    bool is_routed = false;
    if constexpr (!ConvSilu) {
        is_routed = (args.router_ids_va != 0ull);
    }
    if constexpr (SplitK) {
        if (is_routed) return;
    }
    constexpr bool HasSplitK = SplitK || (CtaSk > 1u);
    const uint32_t split_k = (CtaSk > 1u) ? CtaSk : (SplitK ? static_cast<uint32_t>(gridDim.z) : 1u);
    const uint32_t sk_idx = (CtaSk > 1u) ? (tid >> 6) : (SplitK ? static_cast<uint32_t>(blockIdx.z) : 0u);

    uint32_t m_base = 0u;
    uint32_t n_m = 1u;
    uint32_t pid = 0u;
    G_CPTR(Hix2Hi2V5Desc) desc = reinterpret_cast<G_CPTR(Hix2Hi2V5Desc)>(args.desc_va);

    if constexpr (!ConvSilu) {
        if (is_routed) {
            pid = static_cast<uint32_t>(blockIdx.y);
            if (pid >= args.m_tokens) return;
            const uint32_t raw_eid = reinterpret_cast<G_CPTR(uint32_t)>(args.router_ids_va)[pid];
            if (raw_eid == HIX2_MOE_SKIP_EID) return;
            const uint32_t eid = raw_eid % args.expert_mod;
            desc = &desc[eid];
            m_base = (args.x_src_div > 1u) ? (pid / args.x_src_div) : pid;
            n_m = 1u;
        } else {
            m_base = static_cast<uint32_t>(blockIdx.y) * 4u;
            if (m_base >= args.m_tokens) return;
            const uint32_t rem_m = args.m_tokens - m_base;
            n_m = (rem_m < 4u) ? rem_m : 4u;
        }
    } else {
        m_base = static_cast<uint32_t>(blockIdx.y) * 4u;
        if (m_base >= args.m_tokens) return;
        const uint32_t rem_m = args.m_tokens - m_base;
        n_m = (rem_m < 4u) ? rem_m : 4u;
    }

    const uint32_t r_total = desc->r_total;
    const uint32_t row = g * 64u + sub_tid;
    if constexpr (CtaSk == 1u) {
        if (row >= r_total) return;
    }

    const uint32_t k_cols = desc->k_cols;
    const uint32_t nb = hix2_readfirst_u32(
        static_cast<uint32_t>(reinterpret_cast<G_CPTR(uint8_t)>(desc->block_nbits_va)[g]));
    const uint32_t blk_off = hix2_readfirst_u32(
        reinterpret_cast<G_CPTR(uint32_t)>(desc->block_off_va)[g]);
    G_CPTR(uint32_t) __restrict__ w_blk = reinterpret_cast<G_CPTR(uint32_t)>(desc->codes_va) + blk_off;
    G_CPTR(int8_t) __restrict__ x_i8 = reinterpret_cast<G_CPTR(int8_t)>(args.x_i8_va) + static_cast<uint64_t>(m_base) * k_cols;
    G_CPTR(float) __restrict__ x_sc = reinterpret_cast<G_CPTR(float)>(args.x_sc_va);

    int32_t acc[4] = {0, 0, 0, 0};

    auto dispatch_nm = [&](auto bits_tag) {
        constexpr uint32_t Bits = decltype(bits_tag)::value;
        auto run_nm = [&](auto nm_tag) {
            constexpr uint32_t kNm = decltype(nm_tag)::value;
            int32_t sub_acc[kNm] = {0};
            kir_hi2_v5_gemv_k_loop_bits<Bits, UseSlc, HasSplitK, kNm, false>(
                w_blk, x_i8, desc, k_cols, sub_tid, sk_idx, split_k, kNm, 0u, 0u, sub_acc);
            #pragma unroll
            for (uint32_t m = 0u; m < kNm; ++m) acc[m] = sub_acc[m];
        };
        if (n_m == 1u) run_nm(Hi2NmTag<1u>{});
        else if (n_m == 4u) run_nm(Hi2NmTag<4u>{});
        else if (n_m == 2u) run_nm(Hi2NmTag<2u>{});
        else run_nm(Hi2NmTag<3u>{});
    };

    if (nb == 8u) {
        if (n_m == 1u) {
            int32_t a1[1] = {0};
            kir_hi2_v5_gemv_k_loop_bits<8u, UseSlc, HasSplitK, 1u, false, false>(
                w_blk, x_i8, desc, k_cols, sub_tid, sk_idx, split_k, 1u, 0u, 0u, a1);
            acc[0] = a1[0];
        } else {
            dispatch_nm(Hi2NmTag<8u>{});
        }
    } else if (nb == 4u) {
        dispatch_nm(Hi2NmTag<4u>{});
    } else if (nb == 3u) {
        kir_hi2_v5_gemv_k_loop_bits<3u, UseSlc, HasSplitK, 4u, false, true>(
            w_blk, x_i8, desc, k_cols, sub_tid, sk_idx, split_k, n_m, 0u, 0u, acc);
    } else {
        kir_hi2_v5_gemv_k_loop_bits<2u, UseSlc, HasSplitK, 4u, false, true>(
            w_blk, x_i8, desc, k_cols, sub_tid, sk_idx, split_k, n_m, 0u, 0u, acc);
    }

    const uint32_t out_row_base = is_routed ? pid : m_base;
    kir_hi2_v5_gemv_epilogue<4u, false, ConvSilu, SplitK, CtaSk>(
        args, desc, x_sc, tid, sub_tid, sk_idx, row, r_total, n_m, m_base, out_row_base, 0u, 0u, 0u, 0u, acc);
}

template <bool UseSlc, uint32_t CtaSk, bool ConvSilu, typename ArgsT>
__device__ __forceinline__ void kir_hi2_v5_gemv_multi8_run(
    const ArgsT& args,
    G_CPTR(Hix2Hi2V5Desc) desc,
    uint32_t count,
    uint32_t x_lo,
    uint32_t x_hi,
    uint32_t op_lo,
    uint32_t op_hi) {
    if (count == 0u || count > 8u) return;
    const uint32_t tid = static_cast<uint32_t>(threadIdx.x);
    const uint32_t sub_tid = (CtaSk > 1u) ? (tid & 63u) : tid;
    const uint32_t g = static_cast<uint32_t>(blockIdx.x);
    const uint32_t sk_idx = (CtaSk > 1u) ? (tid >> 6) : 0u;

    const uint32_t r_total = desc->r_total;
    const uint32_t row = g * 64u + sub_tid;
    if constexpr (CtaSk == 1u) {
        if (row >= r_total) return;
    }

    const uint32_t k_cols = desc->k_cols;
    const uint32_t nb = hix2_readfirst_u32(
        static_cast<uint32_t>(reinterpret_cast<G_CPTR(uint8_t)>(desc->block_nbits_va)[g]));
    const uint32_t blk_off = hix2_readfirst_u32(
        reinterpret_cast<G_CPTR(uint32_t)>(desc->block_off_va)[g]);
    G_CPTR(uint32_t) __restrict__ w_blk = reinterpret_cast<G_CPTR(uint32_t)>(desc->codes_va) + blk_off;
    G_CPTR(int8_t) __restrict__ x_i8_base = reinterpret_cast<G_CPTR(int8_t)>(args.x_i8_va);
    G_CPTR(float) __restrict__ x_sc = reinterpret_cast<G_CPTR(float)>(args.x_sc_va);

    int32_t acc[8] = {0, 0, 0, 0, 0, 0, 0, 0};
    constexpr bool HasSk = (CtaSk > 1u);
    if (nb == 8u) {
        kir_hi2_v5_gemv_k_loop_bits<8u, UseSlc, HasSk, 8u, true>(
            w_blk, x_i8_base, desc, k_cols, sub_tid, sk_idx, CtaSk, count, x_lo, x_hi, acc);
    } else if (nb == 4u) {
        kir_hi2_v5_gemv_k_loop_bits<4u, UseSlc, HasSk, 8u, true>(
            w_blk, x_i8_base, desc, k_cols, sub_tid, sk_idx, CtaSk, count, x_lo, x_hi, acc);
    } else if (nb == 3u) {
        kir_hi2_v5_gemv_k_loop_bits<3u, UseSlc, HasSk, 8u, true>(
            w_blk, x_i8_base, desc, k_cols, sub_tid, sk_idx, CtaSk, count, x_lo, x_hi, acc);
    } else {
        kir_hi2_v5_gemv_k_loop_bits<2u, UseSlc, HasSk, 8u, true>(
            w_blk, x_i8_base, desc, k_cols, sub_tid, sk_idx, CtaSk, count, x_lo, x_hi, acc);
    }

    kir_hi2_v5_gemv_epilogue<8u, true, ConvSilu, false, CtaSk>(
        args, desc, x_sc, tid, sub_tid, sk_idx, row, r_total, count, 0u, 0u, x_lo, x_hi, op_lo, op_hi, acc);
}

template <bool UseSlc, uint32_t CtaSk>
__device__ __forceinline__ void kir_hi2_v5_gemv_grouped_entry(const Hix2V5GemvA8GroupedArgs& args) {
    const uint32_t uid = static_cast<uint32_t>(blockIdx.y);
    const uint32_t num_uniq = hix2_readfirst_u32(*reinterpret_cast<G_CPTR(uint32_t)>(args.num_uniq_va));
    if (uid >= num_uniq) return;

    G_CPTR(Hix2MoeUniqueGroup) grp = reinterpret_cast<G_CPTR(Hix2MoeUniqueGroup)>(args.groups_va) + uid;
    const uint32_t eid = hix2_readfirst_u32(grp->eid);
    const uint32_t count = hix2_readfirst_u32(grp->count);
    const uint32_t xr_lo = hix2_readfirst_u32(*reinterpret_cast<G_CPTR(uint32_t)>(&grp->xrow[0]));
    const uint32_t xr_hi = hix2_readfirst_u32(*reinterpret_cast<G_CPTR(uint32_t)>(&grp->xrow[4]));
    const uint32_t op_lo = hix2_readfirst_u32(*reinterpret_cast<G_CPTR(uint32_t)>(&grp->out_pid[0]));
    const uint32_t op_hi = hix2_readfirst_u32(*reinterpret_cast<G_CPTR(uint32_t)>(&grp->out_pid[4]));
    const uint32_t x_lo = (args.x_is_pid != 0u) ? op_lo : xr_lo;
    const uint32_t x_hi = (args.x_is_pid != 0u) ? op_hi : xr_hi;
    G_CPTR(Hix2Hi2V5Desc) desc = reinterpret_cast<G_CPTR(Hix2Hi2V5Desc)>(args.desc_va) + eid;
    kir_hi2_v5_gemv_multi8_run<UseSlc, CtaSk, false, Hix2V5GemvA8GroupedArgs>(
        args, desc, count, x_lo, x_hi, op_lo, op_hi);
}

// ---------------------------------------------------------------------------
// 5. Shared Prefill GEMM Engine (HI2 v4 A8/A16 + HI2 v5 A8)
// ---------------------------------------------------------------------------

template <typename Trait, int BM>
struct KirHi2GemmAcc {
#if defined(HIX2_RDNA3)
    using ElemT = kir_cond_t<Trait::IS_A16, hix2_f32x8, hix2_i32x8>;
    ElemT v[BM / 16][Trait::RDNA3_WMMA_N];

    __device__ __forceinline__ void zero() {
        #pragma unroll
        for (int mi = 0; mi < BM / 16; ++mi) {
            #pragma unroll
            for (uint32_t ni = 0u; ni < Trait::RDNA3_WMMA_N; ++ni) {
                if constexpr (Trait::IS_A16) {
                    v[mi][ni] = hix2_f32x8{0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
                } else {
                    v[mi][ni] = hix2_i32x8{0, 0, 0, 0, 0, 0, 0, 0};
                }
            }
        }
    }
#else
    using ElemT = kir_cond_t<Trait::IS_A16, float, int32_t>;
    ElemT v[BM][Trait::RDNA2_COLS_PER_T];

    __device__ __forceinline__ void zero() {
        #pragma unroll
        for (int m = 0; m < BM; ++m) {
            #pragma unroll
            for (uint32_t j = 0u; j < Trait::RDNA2_COLS_PER_T; ++j) {
                v[m][j] = static_cast<ElemT>(0);
            }
        }
    }
#endif
};

template <typename Trait, int BM, bool SPLIT_K, bool HasLut = !Trait::IS_V5, bool HasXsc = (Trait::HAS_X_SC && !SPLIT_K)>
struct KirHi2GemmLds;

template <typename Trait, int BM, bool SPLIT_K>
struct KirHi2GemmLds<Trait, BM, SPLIT_K, true, true> {
    __attribute__((aligned(16))) typename Trait::ActT a[Trait::NBUF][BM * Trait::LDS_STRIDE];
    int32_t sh_id[BM];
    int32_t sh_xrow[BM];
    float sh_xsc[BM];
    typename Trait::LutStorage lut;
    __device__ __forceinline__ float* xsc_ptr() { return sh_xsc; }
};

template <typename Trait, int BM, bool SPLIT_K>
struct KirHi2GemmLds<Trait, BM, SPLIT_K, true, false> {
    __attribute__((aligned(16))) typename Trait::ActT a[Trait::NBUF][BM * Trait::LDS_STRIDE];
    int32_t sh_id[BM];
    int32_t sh_xrow[BM];
    typename Trait::LutStorage lut;
    __device__ __forceinline__ float* xsc_ptr() { return nullptr; }
};

template <typename Trait, int BM, bool SPLIT_K>
struct KirHi2GemmLds<Trait, BM, SPLIT_K, false, true> {
    __attribute__((aligned(16))) typename Trait::ActT a[Trait::NBUF][BM * Trait::LDS_STRIDE];
    int32_t sh_id[BM];
    int32_t sh_xrow[BM];
    float sh_xsc[BM];
    __device__ __forceinline__ float* xsc_ptr() { return sh_xsc; }
};

template <typename Trait, int BM, bool SPLIT_K>
struct KirHi2GemmLds<Trait, BM, SPLIT_K, false, false> {
    __attribute__((aligned(16))) typename Trait::ActT a[Trait::NBUF][BM * Trait::LDS_STRIDE];
    int32_t sh_id[BM];
    int32_t sh_xrow[BM];
    __device__ __forceinline__ float* xsc_ptr() { return nullptr; }
};

// Unified INT8 MMA step (RDNA3 v_wmma_i32_16x16x16_iu8 / RDNA2 v_dot4c_i32_i8)
#if defined(HIX2_RDNA3)
template <typename Trait, int BM>
__device__ __forceinline__ void kir_hi2_gemm_step_mma_i8_col(
    const hix2_i32x4 (&a_vec)[BM / 16],
    uint32_t j,
    int n_m_tiles,
    uint32_t lane,
    const uint32_t (&q)[4],
    KirHi2GemmAcc<Trait, BM>& acc) {
    constexpr int kMTiles = BM / 16;
    hix2_i32x4 b_lo, b_hi;
    hix2_wmma_split32_i8(q, lane, b_lo, b_hi);
    #pragma unroll
    for (int mi = 0; mi < kMTiles; ++mi) {
        if (kMTiles == 1 || mi < n_m_tiles) {
            acc.v[mi][2u * j] = hix2_wmma_i32_s8(a_vec[mi], b_lo, acc.v[mi][2u * j]);
            acc.v[mi][2u * j + 1u] = hix2_wmma_i32_s8(a_vec[mi], b_hi, acc.v[mi][2u * j + 1u]);
        }
    }
}
#endif

template <typename Trait, int BM>
__device__ __forceinline__ void kir_hi2_gemm_step_mma_i8(
    const int8_t* lds_buf,
    int step,
    int nrg,
    int n_m_tiles,
    uint32_t lane,
    const uint32_t (&q)[Trait::RDNA2_COLS_PER_T][4],
    KirHi2GemmAcc<Trait, BM>& acc) {
    const uint32_t ustep = static_cast<uint32_t>(step);
#if defined(HIX2_RDNA3)
    constexpr int kMTiles = BM / 16;
    const uint32_t l16 = lane & 15u;
    const uint32_t col_off = Trait::SWZ_A ? ((ustep ^ (l16 & 7u)) * 16u) : (ustep * 16u);
    if constexpr (Trait::RDNA2_COLS_PER_T == 2u) {
        hix2_i32x4 b0, b1, b2, b3;
        hix2_wmma_split32_i8(q[0], lane, b0, b1);
        hix2_wmma_split32_i8(q[1], lane, b2, b3);
        #pragma unroll
        for (int mi = 0; mi < kMTiles; ++mi) {
            if (kMTiles == 1 || mi < n_m_tiles) {
                const uint4 av = *reinterpret_cast<const uint4*>(
                    lds_buf + (static_cast<uint32_t>(mi) * 16u + l16) * Trait::LDS_STRIDE + col_off);
                const hix2_i32x4 a_tile = hix2_i32x4{
                    static_cast<int>(av.x), static_cast<int>(av.y),
                    static_cast<int>(av.z), static_cast<int>(av.w)};
                acc.v[mi][0] = hix2_wmma_i32_s8(a_tile, b0, acc.v[mi][0]);
                acc.v[mi][1] = hix2_wmma_i32_s8(a_tile, b1, acc.v[mi][1]);
                acc.v[mi][2] = hix2_wmma_i32_s8(a_tile, b2, acc.v[mi][2]);
                acc.v[mi][3] = hix2_wmma_i32_s8(a_tile, b3, acc.v[mi][3]);
            }
        }
    } else {
        hix2_i32x4 a_vec[kMTiles];
        #pragma unroll
        for (int mi = 0; mi < kMTiles; ++mi) {
            if (kMTiles == 1 || mi < n_m_tiles) {
                const uint4 av = *reinterpret_cast<const uint4*>(
                    lds_buf + (static_cast<uint32_t>(mi) * 16u + l16) * Trait::LDS_STRIDE + col_off);
                a_vec[mi] = hix2_i32x4{
                    static_cast<int>(av.x), static_cast<int>(av.y),
                    static_cast<int>(av.z), static_cast<int>(av.w)};
            } else {
                a_vec[mi] = hix2_i32x4{0, 0, 0, 0};
            }
        }
        #pragma unroll
        for (uint32_t j = 0u; j < Trait::RDNA2_COLS_PER_T; ++j) {
            kir_hi2_gemm_step_mma_i8_col<Trait, BM>(a_vec, j, n_m_tiles, lane, q[j], acc);
        }
    }
#else
    (void)n_m_tiles;
    (void)lane;
    constexpr int kRGs = BM / 8;
    const int8_t* a_step = lds_buf + ustep * 16u;
    #pragma unroll
    for (int rg = 0; rg < kRGs; ++rg) {
        if (rg < nrg) {
            #pragma unroll
            for (int mi = 0; mi < 8; ++mi) {
                const int m = rg * 8 + mi;
                const uint4 av = *reinterpret_cast<const uint4*>(a_step + m * Trait::LDS_STRIDE);
                #pragma unroll
                for (uint32_t j = 0u; j < Trait::RDNA2_COLS_PER_T; ++j) {
                    int32_t c = acc.v[m][j];
                    c = sdot4_i8(static_cast<int32_t>(q[j][0]), static_cast<int32_t>(av.x), c);
                    c = sdot4_i8(static_cast<int32_t>(q[j][1]), static_cast<int32_t>(av.y), c);
                    c = sdot4_i8(static_cast<int32_t>(q[j][2]), static_cast<int32_t>(av.z), c);
                    c = sdot4_i8(static_cast<int32_t>(q[j][3]), static_cast<int32_t>(av.w), c);
                    acc.v[m][j] = c;
                }
            }
        }
    }
#endif
}

template <typename Trait, int BM, bool USE_SLC>
__device__ __forceinline__ void kir_hi2_v5_gemm_ck_steps(
    const typename Trait::ActT* lds_buf,
    G_CPTR(uint32_t) w_blk,
    uint32_t nb,
    uint32_t cb2_i8,
    uint32_t cb3_pos,
    uint32_t cb3_neg,
    uint32_t cb4_0,
    uint32_t cb4_1,
    uint32_t cb4_2,
    uint32_t cb4_3,
    int ck,
    int nrg,
    int n_m_tiles,
    uint32_t lane,
    KirHi2GemmAcc<Trait, BM>& acc) {
    uint32_t w1_r0_save = 0u, w2_r0_save = 0u;
    uint32_t w1_r1_save = 0u, w2_r1_save = 0u;
    uint32_t pf4_0 = 0u, pf4_1 = 0u, pf4_2 = 0u, pf4_3 = 0u;
    if (nb == 4u) {
        const uint64_t step0_off = static_cast<uint64_t>(ck * 8) * 2u * 64u;
        pf4_0 = hi2_load_u32_slc<USE_SLC>(w_blk + step0_off + 0u + lane);
        pf4_1 = hi2_load_u32_slc<USE_SLC>(w_blk + step0_off + 64u + lane);
        pf4_2 = hi2_load_u32_slc<USE_SLC>(w_blk + step0_off + 32u + lane);
        pf4_3 = hi2_load_u32_slc<USE_SLC>(w_blk + step0_off + 96u + lane);
#if defined(HIX2_RDNA3)
    } else if (nb == 3u) {
        const uint64_t goff = static_cast<uint64_t>(ck * 4) * 3u * 64u;
        pf4_0 = hi2_load_u32_slc<USE_SLC>(w_blk + goff + 0u + lane);
        pf4_1 = hi2_load_u32_slc<USE_SLC>(w_blk + goff + 64u + lane);
        pf4_2 = hi2_load_u32_slc<USE_SLC>(w_blk + goff + 128u + lane);
        pf4_3 = hi2_load_u32_slc<USE_SLC>(w_blk + goff + 32u + lane);
        w1_r1_save = hi2_load_u32_slc<USE_SLC>(w_blk + goff + 96u + lane);
        w2_r1_save = hi2_load_u32_slc<USE_SLC>(w_blk + goff + 160u + lane);
    } else if (nb == 2u) {
        const uint64_t step0_off = static_cast<uint64_t>(ck * 8) * 64u;
        pf4_0 = hi2_load_u32_slc<USE_SLC>(w_blk + step0_off + lane);
        pf4_1 = hi2_load_u32_slc<USE_SLC>(w_blk + step0_off + 32u + lane);
#endif
    }

    #pragma unroll 1
    for (int step = 0; step < 8; ++step) {
        uint32_t q[2][4];
        if (nb == 4u) {
            hi2_v5_unpack_i4_2(pf4_0, cb4_0, cb4_1, cb4_2, cb4_3, q[0][0], q[0][1]);
            hi2_v5_unpack_i4_2(pf4_1, cb4_0, cb4_1, cb4_2, cb4_3, q[0][2], q[0][3]);
            hi2_v5_unpack_i4_2(pf4_2, cb4_0, cb4_1, cb4_2, cb4_3, q[1][0], q[1][1]);
            hi2_v5_unpack_i4_2(pf4_3, cb4_0, cb4_1, cb4_2, cb4_3, q[1][2], q[1][3]);
            if (step + 1 < 8) {
                const uint64_t next_off = static_cast<uint64_t>(ck * 8 + step + 1) * 2u * 64u;
                pf4_0 = hi2_load_u32_slc<USE_SLC>(w_blk + next_off + 0u + lane);
                pf4_1 = hi2_load_u32_slc<USE_SLC>(w_blk + next_off + 64u + lane);
                pf4_2 = hi2_load_u32_slc<USE_SLC>(w_blk + next_off + 32u + lane);
                pf4_3 = hi2_load_u32_slc<USE_SLC>(w_blk + next_off + 96u + lane);
            }
        } else if (nb == 8u) {
            const uint64_t step_off = static_cast<uint64_t>(ck * 8 + step) * 4u * 64u;
            #pragma unroll
            for (int s = 0; s < 4; ++s) {
                q[0][s] = hi2_load_u32_slc<USE_SLC>(w_blk + step_off + static_cast<uint64_t>(s) * 64u + lane);
                q[1][s] = hi2_load_u32_slc<USE_SLC>(w_blk + step_off + static_cast<uint64_t>(s) * 64u + 32u + lane);
            }
        } else if (nb == 3u) {
#if defined(HIX2_RDNA3)
            if ((step & 1) == 0) {
                const uint32_t w0_r0 = pf4_0;
                w1_r0_save = pf4_1;
                w2_r0_save = pf4_2;
                const uint32_t w0_r1 = pf4_3;
                hi2_v5_unpack_i3_4_lo(w0_r0, w1_r0_save, cb3_pos, cb3_neg, q[0]);
                hi2_v5_unpack_i3_4_lo(w0_r1, w1_r1_save, cb3_pos, cb3_neg, q[1]);
            } else {
                hi2_v5_unpack_i3_4_hi(w1_r0_save, w2_r0_save, cb3_pos, cb3_neg, q[0]);
                hi2_v5_unpack_i3_4_hi(w1_r1_save, w2_r1_save, cb3_pos, cb3_neg, q[1]);
                if (step + 1 < 8) {
                    const uint32_t g3 = static_cast<uint32_t>(ck * 4 + ((step + 1) >> 1));
                    const uint64_t goff = static_cast<uint64_t>(g3 * 3u) * 64u;
                    pf4_0 = hi2_load_u32_slc<USE_SLC>(w_blk + goff + 0u + lane);
                    pf4_1 = hi2_load_u32_slc<USE_SLC>(w_blk + goff + 64u + lane);
                    pf4_2 = hi2_load_u32_slc<USE_SLC>(w_blk + goff + 128u + lane);
                    pf4_3 = hi2_load_u32_slc<USE_SLC>(w_blk + goff + 32u + lane);
                    w1_r1_save = hi2_load_u32_slc<USE_SLC>(w_blk + goff + 96u + lane);
                    w2_r1_save = hi2_load_u32_slc<USE_SLC>(w_blk + goff + 160u + lane);
                }
            }
#else
            if ((step & 1) == 0) {
                const uint32_t g3 = static_cast<uint32_t>(ck * 4 + (step >> 1));
                const uint64_t goff = static_cast<uint64_t>(g3 * 3u) * 64u;
                const uint32_t w0_r0 = hi2_load_u32_slc<USE_SLC>(w_blk + goff + 0u + lane);
                w1_r0_save = hi2_load_u32_slc<USE_SLC>(w_blk + goff + 64u + lane);
                w2_r0_save = hi2_load_u32_slc<USE_SLC>(w_blk + goff + 128u + lane);
                const uint32_t w0_r1 = hi2_load_u32_slc<USE_SLC>(w_blk + goff + 32u + lane);
                w1_r1_save = hi2_load_u32_slc<USE_SLC>(w_blk + goff + 96u + lane);
                w2_r1_save = hi2_load_u32_slc<USE_SLC>(w_blk + goff + 160u + lane);
                hi2_v5_unpack_i3_4_lo(w0_r0, w1_r0_save, cb3_pos, cb3_neg, q[0]);
                hi2_v5_unpack_i3_4_lo(w0_r1, w1_r1_save, cb3_pos, cb3_neg, q[1]);
            } else {
                hi2_v5_unpack_i3_4_hi(w1_r0_save, w2_r0_save, cb3_pos, cb3_neg, q[0]);
                hi2_v5_unpack_i3_4_hi(w1_r1_save, w2_r1_save, cb3_pos, cb3_neg, q[1]);
            }
#endif
        } else {
#if defined(HIX2_RDNA3)
            hi2_v5_unpack_i2_4(pf4_0, cb2_i8, q[0]);
            hi2_v5_unpack_i2_4(pf4_1, cb2_i8, q[1]);
            if (step + 1 < 8) {
                const uint64_t next_off = static_cast<uint64_t>(ck * 8 + step + 1) * 64u;
                pf4_0 = hi2_load_u32_slc<USE_SLC>(w_blk + next_off + lane);
                pf4_1 = hi2_load_u32_slc<USE_SLC>(w_blk + next_off + 32u + lane);
            }
#else
            const uint64_t step_off = static_cast<uint64_t>(ck * 8 + step) * 64u;
            const uint32_t w0_r0 = hi2_load_u32_slc<USE_SLC>(w_blk + step_off + lane);
            const uint32_t w0_r1 = hi2_load_u32_slc<USE_SLC>(w_blk + step_off + 32u + lane);
            hi2_v5_unpack_i2_4(w0_r0, cb2_i8, q[0]);
            hi2_v5_unpack_i2_4(w0_r1, cb2_i8, q[1]);
#endif
        }
        kir_hi2_gemm_step_mma_i8<Trait, BM>(lds_buf, step, nrg, n_m_tiles, lane, q, acc);
    }
}

template <typename Trait, int BM>
__device__ __forceinline__ void kir_hi2_v4_a8_gemm_ck_steps(
    const int8_t* lds_buf,
    G_CPTR(uint32_t)& bp,
    uint32_t mode,
    int b_pad,
    int b_count,
    const int (&row_j)[4],
    const bool (&valid_j)[4],
    bool active_r2,
    uint32_t cb0,
    uint32_t cb1,
    const Hi2V4Int8Trait::LutStorage& lds_lut,
    int nrg,
    int n_m_tiles,
    uint32_t lane,
    KirHi2GemmAcc<Trait, BM>& acc) {
#if defined(HIX2_RDNA3)
    (void)active_r2;
    (void)nrg;
    (void)b_count;
    constexpr int kMTiles = BM / 16;
    const uint32_t l16 = lane & 15u;
    uint32_t w1_save[4] = {0u, 0u, 0u, 0u};
    uint32_t w2_save[4] = {0u, 0u, 0u, 0u};
    #pragma unroll 1
    for (int step = 0; step < 8; ++step) {
        const uint32_t col_off = static_cast<uint32_t>(step) * 16u;
        hix2_i32x4 a_vec[kMTiles];
        #pragma unroll
        for (int mi = 0; mi < kMTiles; ++mi) {
            if (kMTiles == 1 || mi < n_m_tiles) {
                const uint4 av = *reinterpret_cast<const uint4*>(
                    lds_buf + (static_cast<uint32_t>(mi) * 16u + l16) * Trait::LDS_STRIDE + col_off);
                a_vec[mi] = hix2_i32x4{
                    static_cast<int>(av.x), static_cast<int>(av.y),
                    static_cast<int>(av.z), static_cast<int>(av.w)};
            } else {
                a_vec[mi] = hix2_i32x4{0, 0, 0, 0};
            }
        }
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            uint32_t q[4];
            const int r = row_j[j];
            const bool ok = valid_j[j];
            if (mode == 0u) {
                if ((step & 1) == 0) {
                    const uint32_t w0 = ok ? bp[r] : 0u;
                    w1_save[j] = ok ? bp[r + b_pad] : 0u;
                    w2_save[j] = ok ? bp[r + 2 * b_pad] : 0u;
                    q[0] = hi2_v4_unpack_i3_quad(w0, w2_save[j], cb0, cb1, lds_lut.i3_m8);
                    q[1] = hi2_v4_unpack_i3_quad(w0 >> 8, w2_save[j] >> 4, cb0, cb1, lds_lut.i3_m8);
                    q[2] = hi2_v4_unpack_i3_quad(w0 >> 16, w2_save[j] >> 8, cb0, cb1, lds_lut.i3_m8);
                    q[3] = hi2_v4_unpack_i3_quad(w0 >> 24, w2_save[j] >> 12, cb0, cb1, lds_lut.i3_m8);
                } else {
                    q[0] = hi2_v4_unpack_i3_quad(w1_save[j], w2_save[j] >> 16, cb0, cb1, lds_lut.i3_m8);
                    q[1] = hi2_v4_unpack_i3_quad(w1_save[j] >> 8, w2_save[j] >> 20, cb0, cb1, lds_lut.i3_m8);
                    q[2] = hi2_v4_unpack_i3_quad(w1_save[j] >> 16, w2_save[j] >> 24, cb0, cb1, lds_lut.i3_m8);
                    q[3] = hi2_v4_unpack_i3_quad(w1_save[j] >> 24, w2_save[j] >> 28, cb0, cb1, lds_lut.i3_m8);
                }
            } else if (mode == 1u) {
                const uint32_t w0 = ok ? bp[r] : 0u;
                const uint32_t w1 = ok ? bp[r + b_pad] : 0u;
                q[0] = static_cast<uint32_t>(lds_lut.i4_pair[w0 & 0xFFu]) | (static_cast<uint32_t>(lds_lut.i4_pair[(w0 >> 8) & 0xFFu]) << 16);
                q[1] = static_cast<uint32_t>(lds_lut.i4_pair[(w0 >> 16) & 0xFFu]) | (static_cast<uint32_t>(lds_lut.i4_pair[w0 >> 24]) << 16);
                q[2] = static_cast<uint32_t>(lds_lut.i4_pair[w1 & 0xFFu]) | (static_cast<uint32_t>(lds_lut.i4_pair[(w1 >> 8) & 0xFFu]) << 16);
                q[3] = static_cast<uint32_t>(lds_lut.i4_pair[(w1 >> 16) & 0xFFu]) | (static_cast<uint32_t>(lds_lut.i4_pair[w1 >> 24]) << 16);
            } else {
                const uint32_t w0 = ok ? bp[r] : 0u;
                q[0] = lds_lut.i2_quad[w0 & 0xFFu];
                q[1] = lds_lut.i2_quad[(w0 >> 8) & 0xFFu];
                q[2] = lds_lut.i2_quad[(w0 >> 16) & 0xFFu];
                q[3] = lds_lut.i2_quad[w0 >> 24];
            }
            kir_hi2_gemm_step_mma_i8_col<Trait, BM>(a_vec, static_cast<uint32_t>(j), n_m_tiles, lane, q, acc);
        }
        if (mode == 0u) {
            if ((step & 1) == 0) bp += 3 * b_pad;
        } else if (mode == 1u) {
            bp += 2 * b_pad;
        } else {
            bp += b_pad;
        }
    }
#else
    (void)row_j;
    (void)valid_j;
    (void)b_count;
    if (!active_r2) return;
    uint4 w1_save = make_uint4(0u, 0u, 0u, 0u);
    uint4 w2_save = make_uint4(0u, 0u, 0u, 0u);
    #pragma unroll 1
    for (int step = 0; step < 8; ++step) {
        uint32_t q[4][4];
        if (mode == 0u) {
            if ((step & 1) == 0) {
                const uint4 w0 = *reinterpret_cast<G_CPTR(uint4)>(bp);
                w1_save = *reinterpret_cast<G_CPTR(uint4)>(bp + b_pad);
                w2_save = *reinterpret_cast<G_CPTR(uint4)>(bp + 2 * b_pad);
                bp += 3 * b_pad;
                const uint32_t w0a[4] = {w0.x, w0.y, w0.z, w0.w};
                const uint32_t w2a[4] = {w2_save.x, w2_save.y, w2_save.z, w2_save.w};
                #pragma unroll
                for (int j = 0; j < 4; ++j) {
                    q[j][0] = hi2_v4_unpack_i3_quad(w0a[j], w2a[j], cb0, cb1, lds_lut.i3_m8);
                    q[j][1] = hi2_v4_unpack_i3_quad(w0a[j] >> 8, w2a[j] >> 4, cb0, cb1, lds_lut.i3_m8);
                    q[j][2] = hi2_v4_unpack_i3_quad(w0a[j] >> 16, w2a[j] >> 8, cb0, cb1, lds_lut.i3_m8);
                    q[j][3] = hi2_v4_unpack_i3_quad(w0a[j] >> 24, w2a[j] >> 12, cb0, cb1, lds_lut.i3_m8);
                }
            } else {
                const uint32_t w1a[4] = {w1_save.x, w1_save.y, w1_save.z, w1_save.w};
                const uint32_t w2a[4] = {w2_save.x, w2_save.y, w2_save.z, w2_save.w};
                #pragma unroll
                for (int j = 0; j < 4; ++j) {
                    q[j][0] = hi2_v4_unpack_i3_quad(w1a[j], w2a[j] >> 16, cb0, cb1, lds_lut.i3_m8);
                    q[j][1] = hi2_v4_unpack_i3_quad(w1a[j] >> 8, w2a[j] >> 20, cb0, cb1, lds_lut.i3_m8);
                    q[j][2] = hi2_v4_unpack_i3_quad(w1a[j] >> 16, w2a[j] >> 24, cb0, cb1, lds_lut.i3_m8);
                    q[j][3] = hi2_v4_unpack_i3_quad(w1a[j] >> 24, w2a[j] >> 28, cb0, cb1, lds_lut.i3_m8);
                }
            }
        } else if (mode == 1u) {
            const uint4 w0 = *reinterpret_cast<G_CPTR(uint4)>(bp);
            const uint4 w1 = *reinterpret_cast<G_CPTR(uint4)>(bp + b_pad);
            bp += 2 * b_pad;
            const uint32_t w0a[4] = {w0.x, w0.y, w0.z, w0.w};
            const uint32_t w1a[4] = {w1.x, w1.y, w1.z, w1.w};
            #pragma unroll
            for (int j = 0; j < 4; ++j) {
                q[j][0] = static_cast<uint32_t>(lds_lut.i4_pair[w0a[j] & 0xFFu]) | (static_cast<uint32_t>(lds_lut.i4_pair[(w0a[j] >> 8) & 0xFFu]) << 16);
                q[j][1] = static_cast<uint32_t>(lds_lut.i4_pair[(w0a[j] >> 16) & 0xFFu]) | (static_cast<uint32_t>(lds_lut.i4_pair[w0a[j] >> 24]) << 16);
                q[j][2] = static_cast<uint32_t>(lds_lut.i4_pair[w1a[j] & 0xFFu]) | (static_cast<uint32_t>(lds_lut.i4_pair[(w1a[j] >> 8) & 0xFFu]) << 16);
                q[j][3] = static_cast<uint32_t>(lds_lut.i4_pair[(w1a[j] >> 16) & 0xFFu]) | (static_cast<uint32_t>(lds_lut.i4_pair[w1a[j] >> 24]) << 16);
            }
        } else {
            const uint4 w0 = *reinterpret_cast<G_CPTR(uint4)>(bp);
            bp += b_pad;
            const uint32_t wa[4] = {w0.x, w0.y, w0.z, w0.w};
            #pragma unroll
            for (int j = 0; j < 4; ++j) {
                q[j][0] = lds_lut.i2_quad[wa[j] & 0xFFu];
                q[j][1] = lds_lut.i2_quad[(wa[j] >> 8) & 0xFFu];
                q[j][2] = lds_lut.i2_quad[(wa[j] >> 16) & 0xFFu];
                q[j][3] = lds_lut.i2_quad[wa[j] >> 24];
            }
        }
        kir_hi2_gemm_step_mma_i8<Trait, BM>(lds_buf, step, nrg, n_m_tiles, lane, q, acc);
    }
#endif
}

template <int BM>
__device__ __forceinline__ void kir_hi2_v4_a16_gemm_ck_steps(
    const uint16_t* lds_a,
    G_CPTR(uint32_t)& bp,
    uint32_t mode,
    int b_pad,
    int b_count,
    int wave_n0,
    bool active_r2,
    bool u_sym,
    uint32_t cb3_pos_lo,
    uint32_t cb3_pos_hi,
    uint32_t cb3_neg_lo,
    uint32_t cb3_neg_hi,
    const Hi2V4Fp16Trait::LutStorage& lds_lut,
    int nrg,
    uint32_t lane,
    KirHi2GemmAcc<Hi2V4Fp16Trait, BM>& acc) {
#if defined(HIX2_RDNA3)
    (void)active_r2;
    const uint32_t l16 = lane & 15u;
    const bool lo_half = (lane < 16u);
    uint32_t w1_save[2] = {0u, 0u};
    uint32_t w2_save[2] = {0u, 0u};
    #pragma unroll 1
    for (int step = 0; step < 8; ++step) {
        const uint16_t* a_step = lds_a + step * 16;
        const v4u32 a0_lo = *reinterpret_cast<const v4u32*>(a_step + l16 * Hi2V4Fp16Trait::LDS_STRIDE);
        const v4u32 a0_hi = *reinterpret_cast<const v4u32*>(a_step + l16 * Hi2V4Fp16Trait::LDS_STRIDE + 8u);
        const hix2_f16x16 a0 = hix2_wmma_pack_f16x16(a0_lo, a0_hi);
        hix2_f16x16 a1 = a0;
        if (nrg > 2) {
            const v4u32 a1_lo = *reinterpret_cast<const v4u32*>(a_step + (16u + l16) * Hi2V4Fp16Trait::LDS_STRIDE);
            const v4u32 a1_hi = *reinterpret_cast<const v4u32*>(a_step + (16u + l16) * Hi2V4Fp16Trait::LDS_STRIDE + 8u);
            a1 = hix2_wmma_pack_f16x16(a1_lo, a1_hi);
        }

        #pragma unroll
        for (int j = 0; j < 2; ++j) {
            uint32_t q[8];
            const int r = wave_n0 + j * 32 + static_cast<int>(lane);
            const bool ok = (r < b_count);
            if (mode == 0u) {
                if ((step & 1) == 0) {
                    const uint32_t w0 = ok ? bp[r] : 0u;
                    w1_save[j] = ok ? bp[r + b_pad] : 0u;
                    w2_save[j] = ok ? bp[r + 2 * b_pad] : 0u;
                    hi2_v4_decode8_i3(w0, w2_save[j], u_sym, cb3_pos_lo, cb3_pos_hi, cb3_neg_lo, cb3_neg_hi, q);
                } else {
                    hi2_v4_decode8_i3(w1_save[j], w2_save[j] >> 16, u_sym, cb3_pos_lo, cb3_pos_hi, cb3_neg_lo, cb3_neg_hi, q);
                }
            } else if (mode == 1u) {
                const uint32_t w0 = ok ? bp[r] : 0u;
                const uint32_t w1 = ok ? bp[r + b_pad] : 0u;
                q[0] = lds_lut.i4_pair[w0 & 0xFFu];
                q[1] = lds_lut.i4_pair[(w0 >> 8) & 0xFFu];
                q[2] = lds_lut.i4_pair[(w0 >> 16) & 0xFFu];
                q[3] = lds_lut.i4_pair[w0 >> 24];
                q[4] = lds_lut.i4_pair[w1 & 0xFFu];
                q[5] = lds_lut.i4_pair[(w1 >> 8) & 0xFFu];
                q[6] = lds_lut.i4_pair[(w1 >> 16) & 0xFFu];
                q[7] = lds_lut.i4_pair[w1 >> 24];
            } else {
                const uint32_t w0 = ok ? bp[r] : 0u;
                const uint2 d0 = lds_lut.i2_quad[w0 & 0xFFu];
                const uint2 d1 = lds_lut.i2_quad[(w0 >> 8) & 0xFFu];
                const uint2 d2 = lds_lut.i2_quad[(w0 >> 16) & 0xFFu];
                const uint2 d3 = lds_lut.i2_quad[w0 >> 24];
                q[0] = d0.x; q[1] = d0.y;
                q[2] = d1.x; q[3] = d1.y;
                q[4] = d2.x; q[5] = d2.y;
                q[6] = d3.x; q[7] = d3.y;
            }

            hix2_u32x8 b_lo_w, b_hi_w;
            #pragma unroll
            for (int s = 0; s < 8; ++s) {
                const uint32_t peer = hix2_shfl_xor_u32<16>(q[s]);
                b_lo_w[s] = lo_half ? q[s] : peer;
                b_hi_w[s] = lo_half ? peer : q[s];
            }
            const hix2_f16x16 b_lo = __builtin_bit_cast(hix2_f16x16, b_lo_w);
            const hix2_f16x16 b_hi = __builtin_bit_cast(hix2_f16x16, b_hi_w);
            acc.v[0][2 * j] = hix2_wmma_f32_f16(a0, b_lo, acc.v[0][2 * j]);
            acc.v[0][2 * j + 1] = hix2_wmma_f32_f16(a0, b_hi, acc.v[0][2 * j + 1]);
            if (nrg > 2) {
                acc.v[1][2 * j] = hix2_wmma_f32_f16(a1, b_lo, acc.v[1][2 * j]);
                acc.v[1][2 * j + 1] = hix2_wmma_f32_f16(a1, b_hi, acc.v[1][2 * j + 1]);
            }
            __builtin_amdgcn_sched_barrier(0);
        }

        if (mode == 0u) {
            if ((step & 1) == 0) bp += 3 * b_pad;
        } else if (mode == 1u) {
            bp += 2 * b_pad;
        } else {
            bp += b_pad;
        }
    }
#else
    (void)wave_n0;
    (void)b_count;
    (void)lane;
    if (!active_r2) return;
    uint2 w0_save = make_uint2(0u, 0u);
    uint2 w2_save = make_uint2(0u, 0u);
    #pragma unroll 1
    for (int step = 0; step < 8; ++step) {
        if (mode == 0u) {
            if ((step & 1) == 0) {
                w0_save = *reinterpret_cast<G_CPTR(uint2)>(bp);
                w2_save = *reinterpret_cast<G_CPTR(uint2)>(bp + 2 * b_pad);
            } else {
                w0_save = *reinterpret_cast<G_CPTR(uint2)>(bp + b_pad);
                bp += 3 * b_pad;
            }
        } else if (mode == 1u) {
            w0_save = *reinterpret_cast<G_CPTR(uint2)>(bp);
            w2_save = *reinterpret_cast<G_CPTR(uint2)>(bp + b_pad);
            bp += 2 * b_pad;
        } else {
            w0_save = *reinterpret_cast<G_CPTR(uint2)>(bp);
            bp += b_pad;
        }

        #pragma unroll 1
        for (int sub = 0; sub < 2; ++sub) {
            uint32_t q[2][4];
            if (mode == 0u) {
                const uint32_t s_shift = static_cast<uint32_t>(((step & 1) * 16) + (sub * 8));
                const uint32_t w_shift = static_cast<uint32_t>(sub * 16);
                const uint32_t wa[2] = {w0_save.x >> w_shift, w0_save.y >> w_shift};
                const uint32_t sa[2] = {w2_save.x >> s_shift, w2_save.y >> s_shift};
                #pragma unroll
                for (int j = 0; j < 2; ++j) {
                    if (u_sym) {
                        #pragma unroll
                        for (int i = 0; i < 4; ++i) {
                            q[j][i] = hi2_v4_decode_i3_pair_sym(wa[j] >> (4 * i), sa[j] >> (2 * i), cb3_pos_lo, cb3_pos_hi);
                        }
                    } else {
                        #pragma unroll
                        for (int i = 0; i < 4; ++i) {
                            q[j][i] = hi2_v4_decode_i3_pair(wa[j] >> (4 * i), sa[j] >> (2 * i), cb3_pos_lo, cb3_pos_hi, cb3_neg_lo, cb3_neg_hi);
                        }
                    }
                }
            } else if (mode == 1u) {
                const uint32_t wa[2] = {(sub == 0) ? w0_save.x : w2_save.x, (sub == 0) ? w0_save.y : w2_save.y};
                #pragma unroll
                for (int j = 0; j < 2; ++j) {
                    q[j][0] = lds_lut.i4_pair[wa[j] & 0xFFu];
                    q[j][1] = lds_lut.i4_pair[(wa[j] >> 8) & 0xFFu];
                    q[j][2] = lds_lut.i4_pair[(wa[j] >> 16) & 0xFFu];
                    q[j][3] = lds_lut.i4_pair[wa[j] >> 24];
                }
            } else {
                const uint32_t b_shift = static_cast<uint32_t>(sub * 16);
                const uint32_t wa[2] = {w0_save.x >> b_shift, w0_save.y >> b_shift};
                #pragma unroll
                for (int j = 0; j < 2; ++j) {
                    const uint2 d0 = lds_lut.i2_quad[wa[j] & 0xFFu];
                    const uint2 d1 = lds_lut.i2_quad[(wa[j] >> 8) & 0xFFu];
                    q[j][0] = d0.x;
                    q[j][1] = d0.y;
                    q[j][2] = d1.x;
                    q[j][3] = d1.y;
                }
            }

            const uint16_t* a_sub = lds_a + step * 16 + sub * 8;
            #pragma unroll
            for (int rg = 0; rg < 4; ++rg) {
                if (rg < nrg) {
                    #pragma unroll
                    for (int mi = 0; mi < 8; ++mi) {
                        const int m = rg * 8 + mi;
                        const uint4 av = *reinterpret_cast<const uint4*>(a_sub + m * Hi2V4Fp16Trait::LDS_STRIDE);
                        #pragma unroll
                        for (int j = 0; j < 2; ++j) {
                            float c = acc.v[m][j];
                            c = hix2_dot2_u32(q[j][0], av.x, c);
                            c = hix2_dot2_u32(q[j][1], av.y, c);
                            c = hix2_dot2_u32(q[j][2], av.z, c);
                            c = hix2_dot2_u32(q[j][3], av.w, c);
                            acc.v[m][j] = c;
                        }
                        if ((mi & 3) == 3) __builtin_amdgcn_sched_barrier(0);
                    }
                }
            }
        }
    }
#endif
}

template <typename Trait, int BM, bool SPLIT_K>
__device__ __forceinline__ void kir_hi2_legacy_gemm_epilogue(
    G_CPTR(typename Trait::DescT) desc,
    uint64_t out_va,
    uint32_t pairs,
    uint32_t out_stride,
    uint32_t out_f32,
    uint32_t g_or_tile,
    int b_start,
    int b_count,
    uint32_t wave,
    uint32_t lane,
    uint32_t tid,
    int nrg,
    int n_m_tiles,
    const int32_t (&sh_id)[BM],
    const float* sh_xsc,
    const KirHi2GemmAcc<Trait, BM>& acc) {
    const int64_t ldo = static_cast<int64_t>(out_stride);
    const int32_t r_lim = Trait::IS_V5 ? static_cast<int32_t>(desc->r_total) : b_count;

#if defined(HIX2_RDNA3)
    constexpr int kMTiles = BM / 16;
    const uint32_t col16 = static_cast<uint32_t>(hix2_wmma_col(static_cast<int>(lane)));
    const int base_n = Trait::IS_V5
        ? static_cast<int>(g_or_tile * 64u)
        : (static_cast<int>(g_or_tile * Trait::BN) + static_cast<int>(wave * Trait::N_PER_WAVE));

    bool valid[Trait::RDNA3_WMMA_N];
    #pragma unroll
    for (uint32_t ni = 0u; ni < Trait::RDNA3_WMMA_N; ++ni) {
        valid[ni] = (base_n + static_cast<int>(ni * 16u + col16) < r_lim);
    }

    if constexpr (SPLIT_K) {
        G_PTR(int32_t) part = reinterpret_cast<G_PTR(int32_t)>(out_va) +
            static_cast<int64_t>(blockIdx.z) * static_cast<int64_t>(pairs) * ldo;
        #pragma unroll
        for (int mi = 0; mi < kMTiles; ++mi) {
            if (kMTiles == 1 || mi < n_m_tiles) {
                #pragma unroll
                for (int i = 0; i < 8; ++i) {
                    const int m = mi * 16 + hix2_wmma_row(static_cast<int>(lane), i);
                    const int32_t pid = sh_id[m];
                    if (pid >= 0) {
                        const int64_t roff = static_cast<int64_t>(pid) * ldo;
                        #pragma unroll
                        for (uint32_t ni = 0u; ni < Trait::RDNA3_WMMA_N; ++ni) {
                            const int r = base_n + static_cast<int>(ni * 16u + col16);
                            if (valid[ni]) part[roff + r] = acc.v[mi][ni][i];
                        }
                    }
                }
            }
        }
        return;
    }

    float sc[Trait::RDNA3_WMMA_N];
    int32_t dst_col[Trait::RDNA3_WMMA_N];
    if constexpr (Trait::IS_A16) {
        G_CPTR(uint16_t) rsc = reinterpret_cast<G_CPTR(uint16_t)>(desc->row_scale_va);
        G_CPTR(uint16_t) row_id = reinterpret_cast<G_CPTR(uint16_t)>(desc->row_id_va);
        #pragma unroll
        for (uint32_t ni = 0u; ni < Trait::RDNA3_WMMA_N; ++ni) {
            const int r = base_n + static_cast<int>(ni * 16u + col16);
            if (valid[ni]) {
                const int grow = b_start + r;
                sc[ni] = hix2_h_bits2f(rsc[grow]);
                dst_col[ni] = static_cast<int32_t>(row_id[grow]);
            } else {
                sc[ni] = 0.0f;
                dst_col[ni] = 0;
            }
        }
    } else if constexpr (Trait::HAS_ROW_ID) {
        G_CPTR(float) rsc = reinterpret_cast<G_CPTR(float)>(desc->row_scale_i8_va);
        G_CPTR(uint16_t) row_id = reinterpret_cast<G_CPTR(uint16_t)>(desc->row_id_va);
        #pragma unroll
        for (uint32_t ni = 0u; ni < Trait::RDNA3_WMMA_N; ++ni) {
            const int r = base_n + static_cast<int>(ni * 16u + col16);
            if (valid[ni]) {
                const int grow = b_start + r;
                sc[ni] = rsc[grow];
                dst_col[ni] = static_cast<int32_t>(row_id[grow]);
            } else {
                sc[ni] = 0.0f;
                dst_col[ni] = 0;
            }
        }
    } else {
        G_CPTR(float) rsc = reinterpret_cast<G_CPTR(float)>(desc->row_scale_va);
        #pragma unroll
        for (uint32_t ni = 0u; ni < Trait::RDNA3_WMMA_N; ++ni) {
            const int r = base_n + static_cast<int>(ni * 16u + col16);
            sc[ni] = valid[ni] ? rsc[r] : 0.0f;
            dst_col[ni] = static_cast<int32_t>(r);
        }
    }

    auto store_elem = [&](int64_t off, auto acc_val, float row_sc, float xm) {
        if constexpr (Trait::IS_A16) {
            reinterpret_cast<G_PTR(uint16_t)>(out_va)[off] = hix2_f2h_bits(acc_val * row_sc);
        } else if ((out_f32 & HIX2_V5_GEMM_OUT_F32_BIT) != 0u) {
            reinterpret_cast<G_PTR(float)>(out_va)[off] = static_cast<float>(acc_val) * (row_sc * xm);
        } else if constexpr (Trait::IS_V5) {
            reinterpret_cast<G_PTR(uint16_t)>(out_va)[off] = hi2_v5_scale_to_f16(acc_val, row_sc, xm);
        } else {
            reinterpret_cast<G_PTR(uint16_t)>(out_va)[off] = hix2_f2h_bits(static_cast<float>(acc_val) * (row_sc * xm));
        }
    };

    #pragma unroll
    for (int mi = 0; mi < kMTiles; ++mi) {
        if (kMTiles == 1 || mi < n_m_tiles) {
            #pragma unroll
            for (int i = 0; i < 8; ++i) {
                const int m = mi * 16 + hix2_wmma_row(static_cast<int>(lane), i);
                const int32_t pid = sh_id[m];
                if (pid >= 0) {
                    const float xm = Trait::HAS_X_SC ? sh_xsc[m] : 1.0f;
                    const int64_t roff = static_cast<int64_t>(pid) * ldo;
                    #pragma unroll
                    for (uint32_t ni = 0u; ni < Trait::RDNA3_WMMA_N; ++ni) {
                        if (valid[ni]) store_elem(roff + static_cast<int64_t>(dst_col[ni]), acc.v[mi][ni][i], sc[ni], xm);
                    }
                }
            }
        }
    }
#else
    (void)wave;
    (void)n_m_tiles;
    constexpr int kRGs = BM / 8;
    int rows[Trait::RDNA2_COLS_PER_T];
    bool valid[Trait::RDNA2_COLS_PER_T];
    if constexpr (Trait::IS_V5) {
        rows[0] = static_cast<int>(g_or_tile * 64u + lane);
        rows[1] = static_cast<int>(g_or_tile * 64u + 32u + lane);
        valid[0] = (rows[0] < r_lim);
        valid[1] = (rows[1] < r_lim);
    } else {
        const int n_base = static_cast<int>(g_or_tile * Trait::BN) + static_cast<int>(tid * Trait::RDNA2_COLS_PER_T);
        #pragma unroll
        for (uint32_t j = 0u; j < Trait::RDNA2_COLS_PER_T; ++j) {
            rows[j] = n_base + static_cast<int>(j);
            valid[j] = (rows[j] < r_lim);
        }
    }

    if constexpr (SPLIT_K) {
        G_PTR(int32_t) part = reinterpret_cast<G_PTR(int32_t)>(out_va) +
            static_cast<int64_t>(blockIdx.z) * static_cast<int64_t>(pairs) * ldo;
        #pragma unroll
        for (int rg = 0; rg < kRGs; ++rg) {
            if (rg < nrg) {
                #pragma unroll
                for (int mi = 0; mi < 8; ++mi) {
                    const int m = rg * 8 + mi;
                    const int32_t pid = sh_id[m];
                    if (pid >= 0) {
                        const int64_t roff = static_cast<int64_t>(pid) * ldo;
                        #pragma unroll
                        for (uint32_t j = 0u; j < Trait::RDNA2_COLS_PER_T; ++j) {
                            if (valid[j]) part[roff + rows[j]] = acc.v[m][j];
                        }
                    }
                }
            }
        }
        return;
    }

    float sc[Trait::RDNA2_COLS_PER_T];
    int64_t dst_col[Trait::RDNA2_COLS_PER_T];
    if constexpr (Trait::IS_A16) {
        G_CPTR(uint16_t) rsc = reinterpret_cast<G_CPTR(uint16_t)>(desc->row_scale_va);
        G_CPTR(uint16_t) row_id = reinterpret_cast<G_CPTR(uint16_t)>(desc->row_id_va);
        #pragma unroll
        for (uint32_t j = 0u; j < Trait::RDNA2_COLS_PER_T; ++j) {
            if (valid[j]) {
                const int grow = b_start + rows[j];
                sc[j] = hix2_h_bits2f(rsc[grow]);
                dst_col[j] = static_cast<int64_t>(row_id[grow]);
            } else {
                sc[j] = 0.0f;
                dst_col[j] = -1;
            }
        }
    } else if constexpr (Trait::HAS_ROW_ID) {
        G_CPTR(float) rsc = reinterpret_cast<G_CPTR(float)>(desc->row_scale_i8_va);
        G_CPTR(uint16_t) row_id = reinterpret_cast<G_CPTR(uint16_t)>(desc->row_id_va);
        #pragma unroll
        for (uint32_t j = 0u; j < Trait::RDNA2_COLS_PER_T; ++j) {
            if (valid[j]) {
                const int grow = b_start + rows[j];
                sc[j] = rsc[grow];
                dst_col[j] = static_cast<int64_t>(row_id[grow]);
            } else {
                sc[j] = 0.0f;
                dst_col[j] = 0;
            }
        }
    } else {
        G_CPTR(float) rsc = reinterpret_cast<G_CPTR(float)>(desc->row_scale_va);
        #pragma unroll
        for (uint32_t j = 0u; j < Trait::RDNA2_COLS_PER_T; ++j) {
            sc[j] = valid[j] ? rsc[rows[j]] : 0.0f;
            dst_col[j] = static_cast<int64_t>(rows[j]);
        }
    }

    bool contig_a16 = false;
    if constexpr (Trait::IS_A16) {
        contig_a16 = valid[1] && ((ldo & 1) == 0) &&
            ((dst_col[0] & 1) == 0) && (dst_col[1] == dst_col[0] + 1);
    }
    bool contig_a8 = false;
    if constexpr (!Trait::IS_A16 && Trait::HAS_ROW_ID) {
        contig_a8 = valid[3] && ((ldo & 3) == 0) &&
            ((dst_col[0] & 3) == 0) && (dst_col[1] == dst_col[0] + 1) &&
            (dst_col[2] == dst_col[0] + 2) && (dst_col[3] == dst_col[0] + 3);
    }

    #pragma unroll
    for (int rg = 0; rg < kRGs; ++rg) {
        if (rg < nrg) {
            #pragma unroll
            for (int mi = 0; mi < 8; ++mi) {
                const int m = rg * 8 + mi;
                const int32_t pid = sh_id[m];
                if (pid >= 0) {
                    const float xm = Trait::HAS_X_SC ? sh_xsc[m] : 1.0f;
                    const int64_t roff = static_cast<int64_t>(pid) * ldo;
                    if constexpr (Trait::IS_A16) {
                        G_PTR(uint16_t) out16 = reinterpret_cast<G_PTR(uint16_t)>(out_va);
                        if (contig_a16) {
                            const uint32_t p01 = hix2_pack_h2_bits(acc.v[m][0] * sc[0], acc.v[m][1] * sc[1]);
                            *reinterpret_cast<G_PTR(uint32_t)>(out16 + roff + dst_col[0]) = p01;
                        } else {
                            if (dst_col[0] >= 0) out16[roff + dst_col[0]] = hix2_f2h_bits(acc.v[m][0] * sc[0]);
                            if (dst_col[1] >= 0) out16[roff + dst_col[1]] = hix2_f2h_bits(acc.v[m][1] * sc[1]);
                        }
                    } else if ((out_f32 & HIX2_V5_GEMM_OUT_F32_BIT) != 0u) {
                        G_PTR(float) out32 = reinterpret_cast<G_PTR(float)>(out_va);
                        #pragma unroll
                        for (uint32_t j = 0u; j < Trait::RDNA2_COLS_PER_T; ++j) {
                            if (valid[j]) out32[roff + dst_col[j]] = static_cast<float>(acc.v[m][j]) * (sc[j] * xm);
                        }
                    } else if constexpr (!Trait::IS_A16 && Trait::HAS_ROW_ID) {
                        G_PTR(uint16_t) out16 = reinterpret_cast<G_PTR(uint16_t)>(out_va);
                        if (contig_a8) {
                            const uint32_t p01 =
                                static_cast<uint32_t>(hix2_f2h_bits(static_cast<float>(acc.v[m][0]) * (sc[0] * xm))) |
                                (static_cast<uint32_t>(hix2_f2h_bits(static_cast<float>(acc.v[m][1]) * (sc[1] * xm))) << 16);
                            const uint32_t p23 =
                                static_cast<uint32_t>(hix2_f2h_bits(static_cast<float>(acc.v[m][2]) * (sc[2] * xm))) |
                                (static_cast<uint32_t>(hix2_f2h_bits(static_cast<float>(acc.v[m][3]) * (sc[3] * xm))) << 16);
                            *reinterpret_cast<G_PTR(uint2)>(out16 + roff + dst_col[0]) = make_uint2(p01, p23);
                        } else {
                            #pragma unroll
                            for (uint32_t j = 0u; j < Trait::RDNA2_COLS_PER_T; ++j) {
                                if (valid[j]) {
                                    out16[roff + dst_col[j]] = hix2_f2h_bits(static_cast<float>(acc.v[m][j]) * (sc[j] * xm));
                                }
                            }
                        }
                    } else {
                        G_PTR(uint16_t) out16 = reinterpret_cast<G_PTR(uint16_t)>(out_va);
                        #pragma unroll
                        for (uint32_t j = 0u; j < Trait::RDNA2_COLS_PER_T; ++j) {
                            if (valid[j]) {
                                out16[roff + dst_col[j]] = hi2_v5_scale_to_f16(acc.v[m][j], sc[j], xm);
                            }
                        }
                    }
                }
            }
        }
    }
#endif
}

template <typename Trait, int BM, bool SPLIT_K = false, bool USE_SLC = false, typename ArgsT>
__device__ __forceinline__ void kir_hi2_legacy_gemm_run(ArgsT args) {
    static_assert(BM == 16 || BM == 32 || BM == 64, "BM must be 16, 32, or 64");
    constexpr uint32_t kNT = 128u;
    constexpr uint32_t kBK = 128u;
    constexpr uint32_t kCPR = Trait::CPR;
    constexpr uint32_t kElemsPerU4 = Trait::IS_A16 ? 8u : 16u;
    constexpr uint32_t kNS = (static_cast<uint32_t>(BM) * kCPR) / kNT;

    uint32_t bx = static_cast<uint32_t>(blockIdx.x);
    uint32_t by = static_cast<uint32_t>(blockIdx.y);
    bool is_routed = true;
    if constexpr (Trait::IS_V5) {
        is_routed = (args.cta_info_va != 0ull);
#if defined(HIX2_RDNA3)
        if (!is_routed) {
            constexpr uint32_t kRastM = 4u;
            const uint32_t gx = static_cast<uint32_t>(gridDim.x);
            const uint32_t gy = static_cast<uint32_t>(gridDim.y);
            if (gx > kRastM && gy > 1u) {
                const uint32_t lin = by * gx + bx;
                const uint32_t per_grp = kRastM * gy;
                const uint32_t grp = lin / per_grp;
                const uint32_t in_grp = lin - grp * per_grp;
                const uint32_t m_grp = grp * kRastM;
                const uint32_t m_rem = gx - m_grp;
                const uint32_t m_width = (m_rem < kRastM) ? m_rem : kRastM;
                const uint32_t n_idx = in_grp / m_width;
                const uint32_t m_off = in_grp - n_idx * m_width;
                bx = m_grp + m_off;
                by = (grp & 1u) ? (gy - 1u - n_idx) : n_idx;
            }
        }
#endif
    }

    int32_t ci_start = 0;
    int32_t ci_count = 0;
    G_CPTR(typename Trait::DescT) desc = nullptr;
    if constexpr (Trait::IS_V5) {
        desc = reinterpret_cast<G_CPTR(typename Trait::DescT)>(args.descs_va);
    } else {
        desc = reinterpret_cast<G_CPTR(typename Trait::DescT)>(args.experts_desc_va);
    }

    if (is_routed) {
        const uint32_t num_ctas = *reinterpret_cast<G_CPTR(uint32_t)>(args.num_ctas_va);
        if (bx >= num_ctas) return;
        const Hix2MoeCtaInfo ci = reinterpret_cast<G_CPTR(Hix2MoeCtaInfo)>(args.cta_info_va)[bx];
        if (ci.count <= 0 || ci.eid < 0) return;
        ci_start = ci.start;
        ci_count = ci.count;
        const uint32_t eid = static_cast<uint32_t>(ci.eid) % args.expert_mod;
        desc = &desc[eid];
    } else {
        const uint32_t m_start = bx * static_cast<uint32_t>(BM);
        if (m_start >= args.pairs) return;
        const uint32_t rem = args.pairs - m_start;
        ci_start = static_cast<int32_t>(m_start);
        ci_count = static_cast<int32_t>((rem < static_cast<uint32_t>(BM)) ? rem : static_cast<uint32_t>(BM));
    }

    const uint32_t tid = static_cast<uint32_t>(threadIdx.x);
    const uint32_t wave = tid >> 5;
    const uint32_t lane = tid & 31u;

    __shared__ KirHi2GemmLds<Trait, BM, SPLIT_K> lds;

    uint32_t g_or_tile = by;
    uint32_t u_mode = 0u;
    int b_start = 0;
    int b_count = 0;
    G_CPTR(uint32_t) w_base_va = nullptr;
    uint32_t nb = 8u;
    bool wave_active = true;

    uint32_t v4_cb0 = 0u, v4_cb1 = 0u;
    uint32_t cb3_pos_lo = 0u, cb3_pos_hi = 0u, cb3_neg_lo = 0u, cb3_neg_hi = 0u;
    bool u_sym = false;

    if constexpr (Trait::IS_V5) {
        const uint32_t g_r = (desc->r_total + 63u) >> 6;
        if (by * 4u >= g_r) return;
        g_or_tile = by * 4u + wave;
        wave_active = (g_or_tile < g_r);
        if (wave_active) {
            nb = hix2_readfirst_u32(
                static_cast<uint32_t>(reinterpret_cast<G_CPTR(uint8_t)>(desc->block_nbits_va)[g_or_tile]));
            const uint32_t blk_off = hix2_readfirst_u32(
                reinterpret_cast<G_CPTR(uint32_t)>(desc->block_off_va)[g_or_tile]);
            w_base_va = reinterpret_cast<G_CPTR(uint32_t)>(desc->codes_va) + blk_off;
        }
    } else {
        const uint32_t shift = Trait::IS_A16 ? 8u : 9u;
        const uint32_t mask = Trait::BN - 1u;
        const uint32_t c3 = desc->c3;
        const uint32_t c4 = desc->c4;
        const uint32_t c2 = desc->c2;
        const uint32_t t3 = (c3 + mask) >> shift;
        const uint32_t t4 = (c4 + mask) >> shift;
        const uint32_t t2 = (c2 + mask) >> shift;
        if (by >= t3 + t4 + t2) return;

        if (by < t3) {
            u_mode = 0u;
            g_or_tile = by;
            b_start = 0;
            b_count = static_cast<int>(c3);
            w_base_va = reinterpret_cast<G_CPTR(uint32_t)>(desc->w_i3_va);
        } else if (by < t3 + t4) {
            u_mode = 1u;
            g_or_tile = by - t3;
            b_start = static_cast<int>(c3);
            b_count = static_cast<int>(c4);
            w_base_va = reinterpret_cast<G_CPTR(uint32_t)>(desc->w_i4_va);
        } else {
            u_mode = 2u;
            g_or_tile = by - t3 - t4;
            b_start = static_cast<int>(c3 + c4);
            b_count = static_cast<int>(c2);
            w_base_va = reinterpret_cast<G_CPTR(uint32_t)>(desc->w_i2_va);
        }
        u_mode = hix2_readfirst_u32(u_mode);
        g_or_tile = hix2_readfirst_u32(g_or_tile);
        b_start = static_cast<int>(hix2_readfirst_u32(static_cast<uint32_t>(b_start)));
        b_count = static_cast<int>(hix2_readfirst_u32(static_cast<uint32_t>(b_count)));

        if constexpr (Trait::IS_A16) {
            cb3_pos_lo = hix2_readfirst_u32(desc->cb3_pack[0]);
            cb3_pos_hi = hix2_readfirst_u32(desc->cb3_pack[1]);
            cb3_neg_lo = hix2_readfirst_u32(desc->cb3_pack[2]);
            cb3_neg_hi = hix2_readfirst_u32(desc->cb3_pack[3]);
            u_sym = (cb3_neg_lo == cb3_pos_lo) && (cb3_neg_hi == (cb3_pos_hi ^ 0x80808080u));
            Hi2V4Fp16Trait::load_lut(
                u_mode, tid, kNT,
                reinterpret_cast<G_CPTR(uint16_t)>(desc->cb4_va),
                reinterpret_cast<G_CPTR(uint16_t)>(desc->cb2_va),
                lds.lut);
        } else {
            Hi2V4Int8Trait::load_lut(u_mode, tid, kNT, desc, lds.lut, v4_cb0, v4_cb1);
        }
    }

    if (tid < static_cast<uint32_t>(BM)) {
        int32_t pid = -1;
        if (static_cast<int32_t>(tid) < ci_count) {
            pid = is_routed
                ? reinterpret_cast<G_CPTR(int32_t)>(args.sorted_ids_va)[ci_start + static_cast<int32_t>(tid)]
                : (ci_start + static_cast<int32_t>(tid));
        }
        const bool ok = (pid >= 0 && static_cast<uint32_t>(pid) < args.pairs);
        const int32_t xrow = ok
            ? (Trait::IS_V5
                ? static_cast<int32_t>((args.x_src_div > 1u) ? (static_cast<uint32_t>(pid) / args.x_src_div) : static_cast<uint32_t>(pid))
                : pid)
            : -1;
        lds.sh_id[tid] = ok ? pid : -1;
        lds.sh_xrow[tid] = xrow;
        if constexpr (Trait::HAS_X_SC && !SPLIT_K) {
            G_CPTR(float) x_sc = reinterpret_cast<G_CPTR(float)>(args.x_sc_va);
            lds.sh_xsc[tid] = ok ? x_sc[xrow] : 0.0f;
        }
    }
    kir_lds_barrier();

    const int nrg = static_cast<int>(hix2_readfirst_u32(static_cast<uint32_t>((ci_count + 7) >> 3)));
    const int n_m_tiles = static_cast<int>(hix2_readfirst_u32(static_cast<uint32_t>((ci_count + 15) >> 4)));
    const int nrows = (BM < (nrg * 8)) ? BM : (nrg * 8);
    uint32_t k_cols = 0u;
    if constexpr (Trait::IS_V5) {
        k_cols = desc->k_cols;
    } else {
        k_cols = hix2_readfirst_u32(desc->k_pad);
    }
    const int nchunks = static_cast<int>(k_cols / kBK);

    int ck_start = 0;
    int ck_end = nchunks;
    if constexpr (SPLIT_K) {
        const uint32_t bz = static_cast<uint32_t>(blockIdx.z);
        const uint32_t sk = args.split_k;
        const int ck_per = (nchunks + static_cast<int>(sk) - 1) / static_cast<int>(sk);
        ck_start = static_cast<int>(bz) * ck_per;
        const int cand = ck_start + ck_per;
        ck_end = (cand < nchunks) ? cand : nchunks;
    }

    KirHi2GemmAcc<Trait, BM> acc;
    acc.zero();

    G_CPTR(typename Trait::ActT) x_ptr = reinterpret_cast<G_CPTR(typename Trait::ActT)>(
        Trait::IS_V5 ? args.x_i8_va : args.x_i8_va);

    auto load_x_elem = [&](int ck_idx, uint32_t i) -> uint4 {
        const int64_t k0 = static_cast<int64_t>(ck_idx) * static_cast<int64_t>(kBK);
        const uint32_t idx = tid + i * kNT;
        const uint32_t r = idx / kCPR;
        const uint32_t ch = idx - r * kCPR;
        const int32_t xrow = lds.sh_xrow[r];
        if (xrow >= 0 && static_cast<int>(r) < nrows) {
            return *reinterpret_cast<G_CPTR(uint4)>(
                x_ptr + static_cast<int64_t>(xrow) * static_cast<int64_t>(k_cols) + k0 + ch * kElemsPerU4);
        }
        return make_uint4(0u, 0u, 0u, 0u);
    };
    auto store_x_elem = [&](uint4 v, int buf_idx, uint32_t i) {
        const uint32_t idx = tid + i * kNT;
        const uint32_t r = idx / kCPR;
        const uint32_t ch = idx - r * kCPR;
#if defined(HIX2_RDNA3)
        const uint32_t sw_ch = Trait::SWZ_A ? (ch ^ (r & 7u)) : ch;
#else
        const uint32_t sw_ch = ch;
#endif
        *reinterpret_cast<uint4*>(lds.a[buf_idx] + r * Trait::LDS_STRIDE + sw_ch * kElemsPerU4) = v;
    };
    auto load_and_store_x_tile = [&](int ck_idx, int buf_idx) {
        if constexpr (kNS == 1u) {
            store_x_elem(load_x_elem(ck_idx, 0u), buf_idx, 0u);
        } else if constexpr (kNS == 2u) {
            const uint4 v0 = load_x_elem(ck_idx, 0u);
            const uint4 v1 = load_x_elem(ck_idx, 1u);
            store_x_elem(v0, buf_idx, 0u);
            store_x_elem(v1, buf_idx, 1u);
        } else {
            static_assert(kNS == 4u, "Expected kNS == 1, 2, or 4");
            const uint4 v0 = load_x_elem(ck_idx, 0u);
            const uint4 v1 = load_x_elem(ck_idx, 1u);
            const uint4 v2 = load_x_elem(ck_idx, 2u);
            const uint4 v3 = load_x_elem(ck_idx, 3u);
            store_x_elem(v0, buf_idx, 0u);
            store_x_elem(v1, buf_idx, 1u);
            store_x_elem(v2, buf_idx, 2u);
            store_x_elem(v3, buf_idx, 3u);
        }
    };

    if constexpr (Trait::IS_V5) {
        const uint32_t cb2_i8 = desc->cb2_i8;
        const uint32_t cb3_pos = desc->cb3_i8_pos;
        const uint32_t cb3_neg = desc->cb3_i8_neg;
        const uint32_t cb4_0 = desc->cb4_i8[0];
        const uint32_t cb4_1 = desc->cb4_i8[1];
        const uint32_t cb4_2 = desc->cb4_i8[2];
        const uint32_t cb4_3 = desc->cb4_i8[3];

        if (ck_start < ck_end) {
            load_and_store_x_tile(ck_start, 0);
            kir_lds_barrier();
        }
        for (int ck = ck_start; ck < ck_end; ++ck) {
            const int buf = (ck - ck_start) & 1;
            const bool has_next_ck = (ck + 1 < ck_end);
            uint4 next_x0 = make_uint4(0u, 0u, 0u, 0u);
            if (has_next_ck) {
                if constexpr (BM == 16) {
                    next_x0 = load_x_elem(ck + 1, 0u);
                } else {
                    load_and_store_x_tile(ck + 1, buf ^ 1);
                }
            }
            if (wave_active) {
                kir_hi2_v5_gemm_ck_steps<Trait, BM, USE_SLC>(
                    lds.a[buf], w_base_va, nb, cb2_i8, cb3_pos, cb3_neg, cb4_0, cb4_1, cb4_2, cb4_3,
                    ck, nrg, n_m_tiles, lane, acc);
            }
            if (has_next_ck) {
                if constexpr (BM == 16) store_x_elem(next_x0, buf ^ 1, 0u);
                kir_lds_barrier();
            }
        }
    } else {
        const int b_pad = (b_count + 3) & ~3;
        const int wave_n0 = static_cast<int>(g_or_tile * Trait::BN + wave * Trait::N_PER_WAVE);
        wave_active = (wave_n0 < b_count);
        const int n_r2 = static_cast<int>(g_or_tile * Trait::BN + tid * Trait::RDNA2_COLS_PER_T);
        const bool active_r2 = (n_r2 < b_count);
#if defined(HIX2_RDNA3)
        const bool lane_active = wave_active;
        G_CPTR(uint32_t) bp = w_base_va;
#else
        const bool lane_active = active_r2;
        G_CPTR(uint32_t) bp = w_base_va + n_r2;
#endif
        int row_j[4] = {0, 0, 0, 0};
        bool valid_j[4] = {false, false, false, false};
        if constexpr (!Trait::IS_A16) {
            #pragma unroll
            for (int j = 0; j < 4; ++j) {
                row_j[j] = wave_n0 + j * 32 + static_cast<int>(lane);
                valid_j[j] = (row_j[j] < b_count);
            }
        }

        if constexpr (Trait::NBUF == 2u) {
            if (nchunks > 0) {
                load_and_store_x_tile(0, 0);
                kir_lds_barrier();
            }
            for (int ck = 0; ck < nchunks; ++ck) {
                const int buf = ck & 1;
                const bool has_next = (ck + 1) < nchunks;
                if (has_next) load_and_store_x_tile(ck + 1, buf ^ 1);
                if (lane_active) {
                    kir_hi2_v4_a8_gemm_ck_steps<Trait, BM>(
                        lds.a[buf], bp, u_mode, b_pad, b_count, row_j, valid_j, active_r2,
                        v4_cb0, v4_cb1, lds.lut, nrg, n_m_tiles, lane, acc);
                }
                if (has_next) kir_lds_barrier();
            }
        } else {
            for (int ck = 0; ck < nchunks; ++ck) {
                load_and_store_x_tile(ck, 0);
                kir_lds_barrier();
                if (lane_active) {
                    kir_hi2_v4_a16_gemm_ck_steps<BM>(
                        lds.a[0], bp, u_mode, b_pad, b_count, wave_n0, active_r2, u_sym,
                        cb3_pos_lo, cb3_pos_hi, cb3_neg_lo, cb3_neg_hi,
                        lds.lut, nrg, lane, acc);
                }
                kir_lds_barrier();
            }
        }
#if defined(HIX2_RDNA3)
        if (!wave_active) return;
#else
        if (!active_r2) return;
#endif
    }

    if constexpr (Trait::IS_V5) {
        if (!wave_active) return;
    }

    uint64_t out_va = 0ull;
    uint32_t out_f32 = 0u;
    if constexpr (Trait::IS_V5) {
        out_va = args.out_va;
        out_f32 = args.out_f32 & HIX2_V5_GEMM_OUT_F32_BIT;
    } else {
        out_va = args.out_f16_va;
        out_f32 = 0u;
    }
    kir_hi2_legacy_gemm_epilogue<Trait, BM, SPLIT_K>(
        desc, out_va, args.pairs, args.out_stride, out_f32,
        g_or_tile, b_start, b_count, wave, lane, tid, nrg, n_m_tiles,
        lds.sh_id, lds.xsc_ptr(), acc);
}

} // namespace hix2_kir
