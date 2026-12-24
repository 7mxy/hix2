#pragma once
// HIX2-KIR MXFP4 & MXFP8 Primitives and Tiled Kernels (RDNA2 gfx1030 & RDNA3 gfx1100).
//
// Formats:
//   - MXFP4: OCP E2M1 4-bit nibbles (2 per byte, low nibble = even K) +
//            UE8M0 shared exponent per 32-element block (`2^(e - 127)`).
//            RDNA2 path: branch-free E2M1 -> fp16*2^-14 bit-trick + v_pk_mul_f16(2^14)
//                        + v_dot2_f32_f16 + exact FP32 block scale.
//            RDNA3 path: W4A8 (`2*E2M1` via 3x v_perm_b32 register constants + sudot4/wmma_iu8)
//                        and W4A16 (`v_wmma_f32_16x16x16_f16`), with SLC streaming loads.
//   - MXFP8: OCP FP8 E4M3 (`e4m3fn`) + block scale:
//            * HIX2_MXFP_SCALE_UE8M0_32 (DeepSeek-V4.1 `e4m3_ue8m0_32`, gs=32)
//            * HIX2_MXFP_SCALE_E4M3_16  (DeepSeek-V4.1 `e4m3_e4m3_16`, gs=16)
//            * HIX2_MXFP_SCALE_F16_GRP  (fp16 per-group scale, gs >= 8)
//            Supports W8A16 (fp16 activations) and W8A8 (E4M3 activations).
//
// Constraints:
//   - Strictly Wave32, 0v/0s spills, 0B scratch, 0 flat_load_/flat_store_.
//   - All global accesses go through G_CPTR / G_PTR (address_space(1)).

#include "hix2_abi.h"
#include "hix2_common.h"
#include "hix2_kir_sched.h"
#include "hix2_rdna.h"
#include "hix2_wmma.h"

namespace hix2_kir {

// ---------------------------------------------------------------------------
// Address-space-safe global loads (zero flat_* instructions)
// ---------------------------------------------------------------------------

__device__ __forceinline__ uint32_t mxfp_load_u32(G_CPTR(uint32_t) p, uint32_t use_slc) {
#if defined(HIX2_RDNA)
    if (use_slc != 0u) {
        return __builtin_nontemporal_load(p);
    }
#else
    (void)use_slc;
#endif
    return *p;
}

__device__ __forceinline__ uint2 mxfp_load_u64(G_CPTR(uint2) p, uint32_t use_slc) {
    if (use_slc != 0u) {
        const uint64_t v = __builtin_nontemporal_load(reinterpret_cast<G_CPTR(uint64_t)>(p));
        return make_uint2(static_cast<uint32_t>(v), static_cast<uint32_t>(v >> 32));
    }
    return *p;
}

__device__ __forceinline__ uint4 mxfp_load_u128(G_CPTR(uint4) p, uint32_t use_slc) {
    return hix2_load_uint4_slc(p, use_slc);
}

__device__ __forceinline__ uint4 mxfp4_load_group_w(
    uint64_t b_q_va,
    uint32_t g,
    uint32_t n,
    uint32_t N,
    uint32_t groups,
    uint32_t use_slc,
    bool k_major
) {
    if (k_major) {
        G_CPTR(uint32_t) b_q32 = reinterpret_cast<G_CPTR(uint32_t)>(b_q_va);
        const uint64_t qb = static_cast<uint64_t>(g) * 4u * N + n;
        uint4 bw;
        bw.x = mxfp_load_u32(b_q32 + qb + 0ull * N, use_slc);
        bw.y = mxfp_load_u32(b_q32 + qb + 1ull * N, use_slc);
        bw.z = mxfp_load_u32(b_q32 + qb + 2ull * N, use_slc);
        bw.w = mxfp_load_u32(b_q32 + qb + 3ull * N, use_slc);
        return bw;
    }
    G_CPTR(uint4) b_q4 = reinterpret_cast<G_CPTR(uint4)>(b_q_va);
    return mxfp_load_u128(b_q4 + static_cast<uint64_t>(n) * groups + g, use_slc);
}

template <bool USE_SLC>
__device__ __forceinline__ uint32_t mxfp8_load_k4_u32_t(
    G_CPTR(uint8_t) b_q8, uint64_t k_base, uint32_t n, uint32_t N
) {
    uint64_t idx = k_base * N + n;
#if defined(HIX2_RDNA)
    if constexpr (USE_SLC) {
        uint32_t w = static_cast<uint32_t>(__builtin_nontemporal_load(b_q8 + idx));
        idx += N;
        w |= static_cast<uint32_t>(__builtin_nontemporal_load(b_q8 + idx)) << 8;
        idx += N;
        w |= static_cast<uint32_t>(__builtin_nontemporal_load(b_q8 + idx)) << 16;
        idx += N;
        w |= static_cast<uint32_t>(__builtin_nontemporal_load(b_q8 + idx)) << 24;
        return w;
    }
#endif
    uint32_t w = static_cast<uint32_t>(b_q8[idx]);
    idx += N;
    w |= static_cast<uint32_t>(b_q8[idx]) << 8;
    idx += N;
    w |= static_cast<uint32_t>(b_q8[idx]) << 16;
    idx += N;
    w |= static_cast<uint32_t>(b_q8[idx]) << 24;
    return w;
}

__device__ __forceinline__ uint32_t mxfp8_load_k4_u32(
    G_CPTR(uint8_t) b_q8, uint64_t k_base, uint32_t n, uint32_t N, uint32_t use_slc
) {
#if defined(HIX2_RDNA)
    if (use_slc != 0u) {
        G_CPTR(uint8_t) p_nt = b_q8;
        asm("" : "+s"(p_nt));
        return mxfp8_load_k4_u32_t<true>(p_nt, k_base, n, N);
    }
#else
    (void)use_slc;
#endif
    return mxfp8_load_k4_u32_t<false>(b_q8, k_base, n, N);
}

__device__ __forceinline__ uint4 mxfp8_load_chunk16_w(
    uint64_t b_q_va,
    uint32_t c,
    uint32_t chunks,
    uint32_t n,
    uint32_t N,
    uint32_t use_slc,
    bool k_major
) {
    if (k_major) {
        G_CPTR(uint8_t) b_q8 = reinterpret_cast<G_CPTR(uint8_t)>(b_q_va);
        const uint64_t k0 = static_cast<uint64_t>(c) << 4;
        return make_uint4(
            mxfp8_load_k4_u32(b_q8, k0 + 0u, n, N, use_slc),
            mxfp8_load_k4_u32(b_q8, k0 + 4u, n, N, use_slc),
            mxfp8_load_k4_u32(b_q8, k0 + 8u, n, N, use_slc),
            mxfp8_load_k4_u32(b_q8, k0 + 12u, n, N, use_slc));
    }
    G_CPTR(uint4) b_q4 = reinterpret_cast<G_CPTR(uint4)>(b_q_va);
    return mxfp_load_u128(b_q4 + static_cast<uint64_t>(n) * chunks + c, use_slc);
}

__device__ __forceinline__ void mxfp_store_out(
    uint64_t out_va, uint64_t idx, float val, uint32_t out_f32) {
    if (out_f32 != 0u) {
        reinterpret_cast<G_PTR(float)>(out_va)[idx] = val;
    } else {
        reinterpret_cast<G_PTR(uint16_t)>(out_va)[idx] = hix2_f2h_bits(val);
    }
}

__device__ __forceinline__ void mxfp_atomic_add_f32(G_PTR(float) addr, float val) {
#if defined(HIX2_RDNA3)
    __builtin_amdgcn_global_atomic_fadd_f32(addr, val);
#elif defined(HIX2_RDNA1) || defined(HIX2_RDNA2)
    G_PTR(uint32_t) uaddr = reinterpret_cast<G_PTR(uint32_t)>(addr);
    uint32_t expected = __atomic_load_n(uaddr, __ATOMIC_RELAXED);
    while (true) {
        const float sum = __uint_as_float(expected) + val;
        const uint32_t desired = __float_as_uint(sum);
        if (__atomic_compare_exchange_n(
                uaddr, &expected, desired, true, __ATOMIC_RELAXED, __ATOMIC_RELAXED)) {
            break;
        }
    }
#else
    *addr += val;
#endif
}

__device__ __forceinline__ void mxfp_store_moe_out(
    uint64_t out_va,
    int32_t tok_row,
    int32_t tok_id,
    uint32_t N,
    uint32_t col,
    float val,
    uint32_t out_f32,
    uint32_t output_topk
) {
    if (output_topk != 0u) {
        if (out_f32 != 0u) {
            const uint64_t idx = static_cast<uint64_t>(tok_row) * N + col;
            mxfp_atomic_add_f32(reinterpret_cast<G_PTR(float)>(out_va) + idx, val);
        }
        return;
    }
    const uint64_t idx = static_cast<uint64_t>(tok_id) * N + col;
    mxfp_store_out(out_va, idx, val, out_f32);
}

// ---------------------------------------------------------------------------
// OCP MXFP4 (E2M1) & UE8M0 / E4M3 Primitives
// ---------------------------------------------------------------------------

// Exact OCP UE8M0 -> f32:
//   0xFF -> NaN, 0x00 -> 2^-127 (or 0.0f when kv_zero_mode = true), 1..254 -> 2^(e-127).
template <bool KvZeroMode = false>
__device__ __forceinline__ float mxfp_ue8m0_to_f32(uint8_t e) {
    if (e == 0xFFu) return __uint_as_float(0x7FC00000u);
    if (e == 0u) {
        return KvZeroMode ? 0.0f : __uint_as_float(0x00400000u);
    }
    return __uint_as_float(static_cast<uint32_t>(e) << 23);
}

// Branch-free OCP FP8 E4M3 (e4m3fn) pair -> packed v2h scaled by 2^-8.
// Placing the 7 magnitude bits at fp16 bit 7 yields exact value * 2^-8 for both
// normals and subnormals; caller folds * 256.0f into the block f32 scale.
__device__ __forceinline__ uint32_t mxfp_e4m3x2_to_raw_h2(uint8_t b0, uint8_t b1) {
    const uint32_t u0 = static_cast<uint32_t>(b0);
    const uint32_t u1 = static_cast<uint32_t>(b1);
    return ((u0 & 0x80u) << 8) | ((u0 & 0x7Fu) << 7) |
           ((u1 & 0x80u) << 24) | ((u1 & 0x7Fu) << 23);
}

// Unpack 4 packed E4M3 bytes (byte 0..3) into 2 packed v2h words (scaled by 2^-8).
__device__ __forceinline__ void mxfp_e4m3x4_to_raw_h2(
    uint32_t packed, uint32_t& h2_01, uint32_t& h2_23) {
    const uint32_t lo = packed & 0x0000FFFFu;
    const uint32_t hi = packed >> 16;
    h2_01 = ((lo & 0x0080u) << 8) | ((lo & 0x007Fu) << 7) |
            ((lo & 0x8000u) << 16) | ((lo & 0x7F00u) << 15);
    h2_23 = ((hi & 0x0080u) << 8) | ((hi & 0x007Fu) << 7) |
            ((hi & 0x8000u) << 16) | ((hi & 0x7F00u) << 15);
}

// Exact OCP FP8 E4M3 -> f32 (NaN 0x7F/0xFF preserved, normals/subnormals exact).
__device__ __forceinline__ float mxfp_e4m3_to_f32(uint8_t b) {
    const uint32_t mag = static_cast<uint32_t>(b) & 0x7Fu;
    if (mag == 0x7Fu) {
        return __uint_as_float(0x7FC00000u | (static_cast<uint32_t>(b & 0x80u) << 24));
    }
    const uint16_t raw = static_cast<uint16_t>(((static_cast<uint32_t>(b) & 0x80u) << 8) | (mag << 7));
    return hix2_h_bits2f(raw) * 256.0f;
}

// Unified scale decoder (returns f32 scale; when fold_fp8_256=true, multiplies by 256.0f
// to cancel the 2^-8 embedded in raw E4M3->fp16 weight decoding).
template <bool FoldFp8_256>
__device__ __forceinline__ float mxfp_scale_to_f32(uint32_t scale_mode, uint32_t raw) {
    float s = 1.0f;
    if (scale_mode == HIX2_MXFP_SCALE_UE8M0_32) {
        s = mxfp_ue8m0_to_f32<false>(static_cast<uint8_t>(raw & 0xFFu));
    } else if (scale_mode == HIX2_MXFP_SCALE_E4M3_16) {
        s = mxfp_e4m3_to_f32(static_cast<uint8_t>(raw & 0xFFu));
    } else {
        s = hix2_h_bits2f(static_cast<uint16_t>(raw & 0xFFFFu));
    }
    return FoldFp8_256 ? (s * 256.0f) : s;
}

// Branch-free E2M1 8-nibble unpack -> 4 packed v2h pairs (exact E2M1 values in fp16).
// Places each nibble at bits 15 (sign) and 11..9 (val * 2^-14), then multiplies by
// 2^14 (0x74007400u in v2h) so the UE8M0 scale can be applied once in FP32.
__device__ __forceinline__ void mxfp4_dequant_8_f16(uint32_t qa, uint32_t (&dq)[4]) {
    const v2h k2p14 = hix2_as_v2h(0x74007400u);
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        const uint32_t b = (qa >> (8 * i)) & 0xFFu;
        const uint32_t h2 = ((b & 0x08u) << 12) | ((b & 0x07u) << 9) |
                            ((b & 0x80u) << 24) | ((b & 0x70u) << 21);
        dq[i] = __builtin_bit_cast(uint32_t, hix2_as_v2h(h2) * k2p14);
    }
}

// Register-only E2M1x2 unpack for W4A8 (`sdot4` / `sudot4`): maps 4 nibbles
// (even at bits 3..0, odd at bits 7..4, ..., from two packed bytes in low 16 bits
// of `two_bytes`) into one packed `int8x4` word holding `2 * E2M1`.
// Zero LDS / constant memory loads — 3x v_perm_b32 on compile-time literals.
__device__ __forceinline__ int32_t mxfp4_unpack4_i8x2(uint32_t lo16) {
    // 2 * E2M1 positive {0,1,2,3,4,6,8,12} and negative {0,-1,-2,-3,-4,-6,-8,-12}
    constexpr uint32_t kPosLo = 0x03020100u;
    constexpr uint32_t kPosHi = 0x0C080604u;
    constexpr uint32_t kNegLo = 0xFDFEFF00u;
    constexpr uint32_t kNegHi = 0xF4F8FAFCu;

    const uint32_t nibs =
        (lo16 & 0x000Fu) |
        ((lo16 & 0x00F0u) << 4) |
        ((lo16 & 0x0F00u) << 8) |
        ((lo16 & 0xF000u) << 12);
    const uint32_t mag3 = nibs & 0x07070707u;
    const uint32_t pos = hix2_v_perm_u32(kPosHi, kPosLo, mag3);
    const uint32_t neg = hix2_v_perm_u32(kNegHi, kNegLo, mag3);
    const uint32_t sel = ((nibs & 0x08080808u) >> 1) | 0x03020100u;
    return static_cast<int32_t>(hix2_v_perm_u32(neg, pos, sel));
}

// Unpack 8 E2M1 nibbles (one uint32 word) -> two int8x4 words (2 * E2M1).
__device__ __forceinline__ void mxfp4_unpack8_i8x2(
    uint32_t w, int32_t& q_lo, int32_t& q_hi) {
    q_lo = mxfp4_unpack4_i8x2(w & 0xFFFFu);
    q_hi = mxfp4_unpack4_i8x2(w >> 16);
}

// ---------------------------------------------------------------------------
// 1. MXFP4 Activation Quantizer (FP16 -> INT8 + FP32 per-32 scale for W4A8)
// ---------------------------------------------------------------------------
// Grid: (ceil(K/32 / 8), M, 1), Block: (256) -> 8 waves, 1 wave per 32-group.
__device__ __forceinline__ void kir_mxfp4_quant_act_i8_impl(Hix2Mxfp4QuantActArgs args) {
    const uint32_t tid = static_cast<uint32_t>(threadIdx.x);
    const uint32_t lane = tid & 31u;
    const uint32_t wave = tid >> 5;
    const uint32_t m = static_cast<uint32_t>(blockIdx.y);
    const uint32_t g = static_cast<uint32_t>(blockIdx.x) * 8u + wave;
    const uint32_t groups = args.k_cols >> 5;
    if (m >= args.m_tokens || g >= groups) return;

    G_CPTR(uint16_t) a = reinterpret_cast<G_CPTR(uint16_t)>(args.a_va);
    G_PTR(int8_t) aq = reinterpret_cast<G_PTR(int8_t)>(args.a_q_va);
    G_PTR(float) as = reinterpret_cast<G_PTR(float)>(args.a_s_va);

    const uint64_t off = static_cast<uint64_t>(m) * args.k_cols + static_cast<uint64_t>(g) * 32u + lane;
    const float v = hix2_h_bits2f(a[off]);
    const float amax = hix2_wave_max_f32(fabsf(v));
    const float scale = fmaxf(amax * (1.0f / 127.0f), 1.0e-12f);
    const float inv_scale = 1.0f / scale;
    int q = static_cast<int>(rintf(v * inv_scale));
    q = (q < -127) ? -127 : ((q > 127) ? 127 : q);
    aq[off] = static_cast<int8_t>(q);
    if (lane == 0u) {
        as[static_cast<uint64_t>(m) * groups + g] = scale;
    }
}

// ---------------------------------------------------------------------------
// 2. MXFP4 Dense GEMV (FP16 activations, v_dot2_f32_f16)
// ---------------------------------------------------------------------------
// Supports N-major [N, K/2] (Quark/OCP native, layout_flags = N_MAJOR) and
// K-major [K/8, N] (layout_flags = K_MAJOR).
// Grid: (ceil(N/2), ceil(M/4), 1), Block: (64) -> 2 waves, 1 wave per output row.
template <int M_TILE>
__device__ __forceinline__ void kir_mxfp4_gemv_f16_impl(Hix2Mxfp4GemmArgs args) {
    const uint32_t tid = static_cast<uint32_t>(threadIdx.x);
    const uint32_t wave = tid >> 5;
    const uint32_t lane = tid & 31u;
    const uint32_t n = static_cast<uint32_t>(blockIdx.x) * 2u + wave;
    const uint32_t m_base = static_cast<uint32_t>(blockIdx.y) * M_TILE;
    if (n >= args.n_rows || m_base >= args.m_tokens) return;

    const uint32_t K = args.k_cols;
    const uint32_t groups = K >> 5;
    const uint32_t use_slc = hix2_readfirst_u32(args.use_slc);

    G_CPTR(uint32_t) a_u32 = reinterpret_cast<G_CPTR(uint32_t)>(args.a_va);
    G_CPTR(uint8_t) b_sc = reinterpret_cast<G_CPTR(uint8_t)>(args.b_scale_va);

    float acc[M_TILE];
    #pragma unroll
    for (int m = 0; m < M_TILE; ++m) acc[m] = 0.0f;

    if (args.layout_flags == HIX2_MXFP_LAYOUT_N_MAJOR) {
        G_CPTR(uint4) b_q4 = reinterpret_cast<G_CPTR(uint4)>(args.b_q_va) +
                            static_cast<uint64_t>(n) * groups;
        G_CPTR(uint8_t) s_row = b_sc + static_cast<uint64_t>(n) * groups;

        for (uint32_t g = lane; g < groups; g += 32u) {
            const uint4 bw = mxfp_load_u128(b_q4 + g, use_slc);
            const float w_scale = mxfp_ue8m0_to_f32<false>(s_row[g]);
            const uint32_t bwords[4] = {bw.x, bw.y, bw.z, bw.w};
            float gdot[M_TILE];
            #pragma unroll
            for (int m = 0; m < M_TILE; ++m) gdot[m] = 0.0f;

            #pragma unroll
            for (int p = 0; p < 4; ++p) {
                uint32_t dq[4];
                mxfp4_dequant_8_f16(bwords[p], dq);
                #pragma unroll
                for (int m = 0; m < M_TILE; ++m) {
                    if (m_base + static_cast<uint32_t>(m) < args.m_tokens) {
                        const uint64_t a_off =
                            ((static_cast<uint64_t>(m_base + m) * K + static_cast<uint64_t>(g) * 32u) >> 1) +
                            static_cast<uint64_t>(p) * 4u;
                        const uint4 av = *reinterpret_cast<G_CPTR(uint4)>(a_u32 + a_off);
                        gdot[m] = hix2_dot2_u32(dq[0], av.x, gdot[m]);
                        gdot[m] = hix2_dot2_u32(dq[1], av.y, gdot[m]);
                        gdot[m] = hix2_dot2_u32(dq[2], av.z, gdot[m]);
                        gdot[m] = hix2_dot2_u32(dq[3], av.w, gdot[m]);
                    }
                }
            }
            #pragma unroll
            for (int m = 0; m < M_TILE; ++m) acc[m] += gdot[m] * w_scale;
        }
    } else {
        // K-major [K/8, N] uint32 + [K/32, N] uint8
        G_CPTR(uint32_t) b_q32 = reinterpret_cast<G_CPTR(uint32_t)>(args.b_q_va);
        for (uint32_t g = lane; g < groups; g += 32u) {
            const float w_scale = mxfp_ue8m0_to_f32<false>(
                b_sc[static_cast<uint64_t>(g) * args.n_rows + n]);
            const uint64_t qb = static_cast<uint64_t>(g) * 4u * args.n_rows + n;
            float gdot[M_TILE];
            #pragma unroll
            for (int m = 0; m < M_TILE; ++m) gdot[m] = 0.0f;

            #pragma unroll
            for (int p = 0; p < 4; ++p) {
                uint32_t dq[4];
                mxfp4_dequant_8_f16(
                    mxfp_load_u32(b_q32 + qb + static_cast<uint64_t>(p) * args.n_rows, use_slc), dq);
                #pragma unroll
                for (int m = 0; m < M_TILE; ++m) {
                    if (m_base + static_cast<uint32_t>(m) < args.m_tokens) {
                        const uint64_t a_off =
                            ((static_cast<uint64_t>(m_base + m) * K + static_cast<uint64_t>(g) * 32u) >> 1) +
                            static_cast<uint64_t>(p) * 4u;
                        const uint4 av = *reinterpret_cast<G_CPTR(uint4)>(a_u32 + a_off);
                        gdot[m] = hix2_dot2_u32(dq[0], av.x, gdot[m]);
                        gdot[m] = hix2_dot2_u32(dq[1], av.y, gdot[m]);
                        gdot[m] = hix2_dot2_u32(dq[2], av.z, gdot[m]);
                        gdot[m] = hix2_dot2_u32(dq[3], av.w, gdot[m]);
                    }
                }
            }
            #pragma unroll
            for (int m = 0; m < M_TILE; ++m) acc[m] += gdot[m] * w_scale;
        }
    }

    #pragma unroll
    for (int m = 0; m < M_TILE; ++m) {
        const float sum = hix2_wave_sum_f32(acc[m]);
        if (lane == 0u && m_base + static_cast<uint32_t>(m) < args.m_tokens) {
            mxfp_store_out(args.c_va, static_cast<uint64_t>(m_base + m) * args.ldc + n, sum, args.out_f32);
        }
    }
}

// Intra-CTA Split-K GEMV (256 threads = 8 waves: 4 waves cooperate in K per output row,
// 2 output rows per CTA; reduces via LDS with zero global atomics).
// Grid: (ceil(N/2), ceil(M/4), 1), Block: (256)
template <int M_TILE>
__device__ __forceinline__ void kir_mxfp4_gemv_cta_sk4_f16_impl(Hix2Mxfp4GemmArgs args) {
    __shared__ float s_red[2][4][M_TILE];
    const uint32_t tid = static_cast<uint32_t>(threadIdx.x);
    const uint32_t wave = tid >> 5;
    const uint32_t lane = tid & 31u;
    const uint32_t row_local = wave & 1u;
    const uint32_t sk_part = wave >> 1;
    const uint32_t n = static_cast<uint32_t>(blockIdx.x) * 2u + row_local;
    const uint32_t m_base = static_cast<uint32_t>(blockIdx.y) * M_TILE;

    const uint32_t K = args.k_cols;
    const uint32_t groups = K >> 5;
    const uint32_t use_slc = hix2_readfirst_u32(args.use_slc);

    float acc[M_TILE];
    #pragma unroll
    for (int m = 0; m < M_TILE; ++m) acc[m] = 0.0f;

    if (n < args.n_rows && m_base < args.m_tokens) {
        G_CPTR(uint32_t) a_u32 = reinterpret_cast<G_CPTR(uint32_t)>(args.a_va);
        G_CPTR(uint8_t) b_sc = reinterpret_cast<G_CPTR(uint8_t)>(args.b_scale_va);
        const uint32_t k_idx0 = sk_part * 32u + lane;

        if (args.layout_flags == HIX2_MXFP_LAYOUT_N_MAJOR) {
            G_CPTR(uint4) b_q4 = reinterpret_cast<G_CPTR(uint4)>(args.b_q_va) +
                                static_cast<uint64_t>(n) * groups;
            G_CPTR(uint8_t) s_row = b_sc + static_cast<uint64_t>(n) * groups;
            for (uint32_t g = k_idx0; g < groups; g += 128u) {
                const uint4 bw = mxfp_load_u128(b_q4 + g, use_slc);
                const float w_scale = mxfp_ue8m0_to_f32<false>(s_row[g]);
                const uint32_t bwords[4] = {bw.x, bw.y, bw.z, bw.w};
                float gdot[M_TILE];
                #pragma unroll
                for (int m = 0; m < M_TILE; ++m) gdot[m] = 0.0f;
                #pragma unroll
                for (int p = 0; p < 4; ++p) {
                    uint32_t dq[4];
                    mxfp4_dequant_8_f16(bwords[p], dq);
                    #pragma unroll
                    for (int m = 0; m < M_TILE; ++m) {
                        if (m_base + static_cast<uint32_t>(m) < args.m_tokens) {
                            const uint64_t a_off =
                                ((static_cast<uint64_t>(m_base + m) * K + static_cast<uint64_t>(g) * 32u) >> 1) +
                                static_cast<uint64_t>(p) * 4u;
                            const uint4 av = *reinterpret_cast<G_CPTR(uint4)>(a_u32 + a_off);
                            gdot[m] = hix2_dot2_u32(dq[0], av.x, gdot[m]);
                            gdot[m] = hix2_dot2_u32(dq[1], av.y, gdot[m]);
                            gdot[m] = hix2_dot2_u32(dq[2], av.z, gdot[m]);
                            gdot[m] = hix2_dot2_u32(dq[3], av.w, gdot[m]);
                        }
                    }
                }
                #pragma unroll
                for (int m = 0; m < M_TILE; ++m) acc[m] += gdot[m] * w_scale;
            }
        } else {
            G_CPTR(uint32_t) b_q32 = reinterpret_cast<G_CPTR(uint32_t)>(args.b_q_va);
            for (uint32_t g = k_idx0; g < groups; g += 128u) {
                const float w_scale = mxfp_ue8m0_to_f32<false>(
                    b_sc[static_cast<uint64_t>(g) * args.n_rows + n]);
                const uint64_t qb = static_cast<uint64_t>(g) * 4u * args.n_rows + n;
                float gdot[M_TILE];
                #pragma unroll
                for (int m = 0; m < M_TILE; ++m) gdot[m] = 0.0f;
                #pragma unroll
                for (int p = 0; p < 4; ++p) {
                    uint32_t dq[4];
                    mxfp4_dequant_8_f16(
                        mxfp_load_u32(b_q32 + qb + static_cast<uint64_t>(p) * args.n_rows, use_slc), dq);
                    #pragma unroll
                    for (int m = 0; m < M_TILE; ++m) {
                        if (m_base + static_cast<uint32_t>(m) < args.m_tokens) {
                            const uint64_t a_off =
                                ((static_cast<uint64_t>(m_base + m) * K + static_cast<uint64_t>(g) * 32u) >> 1) +
                                static_cast<uint64_t>(p) * 4u;
                            const uint4 av = *reinterpret_cast<G_CPTR(uint4)>(a_u32 + a_off);
                            gdot[m] = hix2_dot2_u32(dq[0], av.x, gdot[m]);
                            gdot[m] = hix2_dot2_u32(dq[1], av.y, gdot[m]);
                            gdot[m] = hix2_dot2_u32(dq[2], av.z, gdot[m]);
                            gdot[m] = hix2_dot2_u32(dq[3], av.w, gdot[m]);
                        }
                    }
                }
                #pragma unroll
                for (int m = 0; m < M_TILE; ++m) acc[m] += gdot[m] * w_scale;
            }
        }
    }

    #pragma unroll
    for (int m = 0; m < M_TILE; ++m) {
        const float ws = hix2_wave_sum_f32(acc[m]);
        if (lane == 0u) s_red[row_local][sk_part][m] = ws;
    }
    __syncthreads();

    if (sk_part == 0u && lane < M_TILE && n < args.n_rows && (m_base + lane) < args.m_tokens) {
        const float total = s_red[row_local][0][lane] + s_red[row_local][1][lane] +
                            s_red[row_local][2][lane] + s_red[row_local][3][lane];
        mxfp_store_out(args.c_va, static_cast<uint64_t>(m_base + lane) * args.ldc + n, total, args.out_f32);
    }
}

// ---------------------------------------------------------------------------
// 3. MXFP4 W4A8 GEMV (`2*E2M1` via v_perm_b32 + sdot4/sudot4 + SLC)
// ---------------------------------------------------------------------------
// Grid: (ceil(N/8), ceil(M/4), 1), Block: (256) -> 8 waves, 1 wave per row.
template <int M_TILE>
__device__ __forceinline__ void kir_mxfp4_w4a8_gemv_impl(Hix2Mxfp4GemmArgs args) {
    const uint32_t tid = static_cast<uint32_t>(threadIdx.x);
    const uint32_t wave = tid >> 5;
    const uint32_t lane = tid & 31u;
    const uint32_t n = static_cast<uint32_t>(blockIdx.x) * 8u + wave;
    const uint32_t m_base = static_cast<uint32_t>(blockIdx.y) * M_TILE;
    if (n >= args.n_rows || m_base >= args.m_tokens) return;
    if (args.layout_flags > HIX2_MXFP_LAYOUT_N_MAJOR) return;

    const uint32_t K = args.k_cols;
    const uint32_t groups = K >> 5;
    const uint32_t use_slc = hix2_readfirst_u32(args.use_slc);
    const bool k_major = (args.layout_flags == HIX2_MXFP_LAYOUT_K_MAJOR);

    G_CPTR(uint32_t) a_q32 = reinterpret_cast<G_CPTR(uint32_t)>(args.a_va);
    G_CPTR(float) a_s = reinterpret_cast<G_CPTR(float)>(args.a_scale_va);
    G_CPTR(uint8_t) b_sc = reinterpret_cast<G_CPTR(uint8_t)>(args.b_scale_va);

    float acc[M_TILE];
    #pragma unroll
    for (int m = 0; m < M_TILE; ++m) acc[m] = 0.0f;

    for (uint32_t g = lane; g < groups; g += 32u) {
        const uint4 bw = mxfp4_load_group_w(args.b_q_va, g, n, args.n_rows, groups, use_slc, k_major);
        int32_t isum[M_TILE];
        #pragma unroll
        for (int m = 0; m < M_TILE; ++m) isum[m] = 0;

        #pragma nounroll
        for (int h = 0; h < 2; ++h) {
            int32_t w0, w1, w2, w3;
            mxfp4_unpack8_i8x2((h == 0) ? bw.x : bw.z, w0, w1);
            mxfp4_unpack8_i8x2((h == 0) ? bw.y : bw.w, w2, w3);
            const uint64_t a_half_off = static_cast<uint64_t>(g) * 8u + static_cast<uint64_t>(h) * 4u;
            #pragma unroll
            for (int m = 0; m < M_TILE; ++m) {
                if (m_base + static_cast<uint32_t>(m) < args.m_tokens) {
                    const uint64_t a_off = static_cast<uint64_t>(m_base + m) * (K >> 2) + a_half_off;
                    const uint4 av = *reinterpret_cast<G_CPTR(uint4)>(a_q32 + a_off);
                    isum[m] = sdot4_i8(w0, static_cast<int32_t>(av.x), isum[m]);
                    isum[m] = sdot4_i8(w1, static_cast<int32_t>(av.y), isum[m]);
                    isum[m] = sdot4_i8(w2, static_cast<int32_t>(av.z), isum[m]);
                    isum[m] = sdot4_i8(w3, static_cast<int32_t>(av.w), isum[m]);
                }
            }
        }

        const uint64_t b_sc_idx = k_major
                                      ? (static_cast<uint64_t>(g) * args.n_rows + n)
                                      : (static_cast<uint64_t>(n) * groups + g);
        const float w_scale = mxfp_ue8m0_to_f32<false>(b_sc[b_sc_idx]) * 0.5f;
        #pragma unroll
        for (int m = 0; m < M_TILE; ++m) {
            if (m_base + static_cast<uint32_t>(m) < args.m_tokens) {
                const float asc = a_s[static_cast<uint64_t>(m_base + m) * groups + g];
                acc[m] += static_cast<float>(isum[m]) * (w_scale * asc);
            }
        }
    }

    #pragma unroll
    for (int m = 0; m < M_TILE; ++m) {
        const float sum = hix2_wave_sum_f32(acc[m]);
        if (lane == 0u && m_base + static_cast<uint32_t>(m) < args.m_tokens) {
            mxfp_store_out(args.c_va, static_cast<uint64_t>(m_base + m) * args.ldc + n, sum, args.out_f32);
        }
    }
}

// ---------------------------------------------------------------------------
// 4. MXFP4 Tiled Prefill GEMM (BM=32, BN=64, BK=32)
//    - RDNA3 (gfx1100): v_wmma_f32_16x16x16_f16 (W4A16) or v_wmma_i32_16x16x16_iu8 (W4A8)
//    - RDNA2 (gfx1030): v_dot2_f32_f16 (W4A16) or v_dot4_i32_i8 (W4A8)
//    Zero global atomics; scale applied once per BK=32 block in FP32.
//    Grid: (ceil(N/64), ceil(M/32), 1), Block: (128) = 4 waves (2x2 WMMA / 4x32-col).
// ---------------------------------------------------------------------------
template <bool W4A8>
__device__ __forceinline__ void kir_mxfp4_gemm_impl(Hix2Mxfp4GemmArgs args) {
    constexpr int BM = 32;
    constexpr int BN = 64;
    constexpr int BK = 32;
    constexpr int LDS_PAD = 8;

    const uint32_t tid = static_cast<uint32_t>(threadIdx.x);
    const uint32_t wave = tid >> 5;
    const uint32_t lane = tid & 31u;
    uint32_t bm = static_cast<uint32_t>(blockIdx.y);
    uint32_t bn = static_cast<uint32_t>(blockIdx.x);
    const uint32_t M = args.m_tokens;
    const uint32_t N = args.n_rows;
    const uint32_t K = args.k_cols;
    const uint32_t ntm = (M + static_cast<uint32_t>(BM) - 1u) / static_cast<uint32_t>(BM);
    const uint32_t ntn = (N + static_cast<uint32_t>(BN) - 1u) / static_cast<uint32_t>(BN);
    kir_rasterize_2d_serpentine<kTargetArch.default_rast_m(8, 4)>(bm, bn, ntm, ntn);
    const uint32_t m0 = bm * BM;
    const uint32_t n0 = bn * BN;
    if (m0 >= M || n0 >= N) return;
    if (args.layout_flags > HIX2_MXFP_LAYOUT_N_MAJOR) return;

    const uint32_t groups = K >> 5;
    const uint32_t use_slc = hix2_readfirst_u32(args.use_slc);
    const bool k_major = (args.layout_flags == HIX2_MXFP_LAYOUT_K_MAJOR);

    // LDS staging: union avoids allocating both f16 and i8 buffers simultaneously.
    __shared__ __attribute__((aligned(16))) union {
        struct {
            uint16_t a16[BM][BK + LDS_PAD];
            uint16_t b16[BN][BK + LDS_PAD];
        } f16;
        struct {
            int8_t a8[BM][BK + LDS_PAD];
            int8_t b8[BN][BK + LDS_PAD];
        } i8;
    } lds;
    __shared__ float s_bsc[BN];
    __shared__ float s_asc[BM];
    auto& s_a16 = lds.f16.a16;
    auto& s_b16 = lds.f16.b16;
    auto& s_a8 = lds.i8.a8;
    auto& s_b8 = lds.i8.b8;

#if defined(HIX2_RDNA3)
    const uint32_t wm = wave >> 1;      // 0..1 (16 rows each)
    const uint32_t wn = wave & 1u;      // 0..1 (32 cols = 2 x 16)
    const uint32_t l16 = lane & 15u;
    hix2_f32x8 acc_f[2];
    acc_f[0] = hix2_f32x8{0, 0, 0, 0, 0, 0, 0, 0};
    acc_f[1] = hix2_f32x8{0, 0, 0, 0, 0, 0, 0, 0};
#else
    // RDNA2: 128 threads = 16 (M) x 8 (N), each thread computes 2 M rows x 8 N cols = 16 accumulators.
    // Wait: keeping BM=32, BN=64 with 128 threads:
    //   tx = tid & 15 (16 N groups * 4 cols = 64 cols)
    //   ty = tid >> 4  (8 M groups * 4 rows = 32 rows)
    //   4x4 tile = 16 FP32 accumulators -> very low VGPR!
    const uint32_t tx = tid & 15u;
    const uint32_t ty = tid >> 4;
    float acc_r[4][4];
    #pragma unroll
    for (int i = 0; i < 4; ++i)
        #pragma unroll
        for (int j = 0; j < 4; ++j) acc_r[i][j] = 0.0f;
#endif

    G_CPTR(uint16_t) a16_g = reinterpret_cast<G_CPTR(uint16_t)>(args.a_va);
    G_CPTR(int8_t) a8_g = reinterpret_cast<G_CPTR(int8_t)>(args.a_va);
    G_CPTR(float) asc_g = reinterpret_cast<G_CPTR(float)>(args.a_scale_va);
    G_CPTR(uint8_t) bsc_g = reinterpret_cast<G_CPTR(uint8_t)>(args.b_scale_va);

    for (uint32_t g = 0u; g < groups; ++g) {
        const uint32_t k0 = g * BK;
        // Stage A[32, 32]: 128 threads * 8 elements = 1024 elements.
        for (uint32_t idx = tid; idx < BM * BK; idx += 128u) {
            const uint32_t mr = idx >> 5;
            const uint32_t kc = idx & 31u;
            const uint32_t gm = m0 + mr;
            if constexpr (W4A8) {
                s_a8[mr][kc] = (gm < M) ? a8_g[static_cast<uint64_t>(gm) * K + k0 + kc] : 0;
            } else {
                s_a16[mr][kc] = (gm < M) ? a16_g[static_cast<uint64_t>(gm) * K + k0 + kc] : 0u;
            }
        }
        if constexpr (W4A8) {
            if (tid < BM) {
                const uint32_t gm = m0 + tid;
                s_asc[tid] = (gm < M) ? asc_g[static_cast<uint64_t>(gm) * groups + g] : 0.0f;
            }
        }

        // Stage B[64, 32] (64 threads load 1 row each = 1 uint4 = 32 nibbles) & B scale.
        if (tid < BN) {
            const uint32_t gn = n0 + tid;
            if (gn < N) {
                const uint4 bw = mxfp4_load_group_w(args.b_q_va, g, gn, N, groups, use_slc, k_major);
                const uint64_t b_sc_idx = k_major
                                              ? (static_cast<uint64_t>(g) * N + gn)
                                              : (static_cast<uint64_t>(gn) * groups + g);
                s_bsc[tid] = mxfp_ue8m0_to_f32<false>(bsc_g[b_sc_idx]) *
                             (W4A8 ? 0.5f : 1.0f);
                if constexpr (W4A8) {
                    int32_t w8[8];
                    mxfp4_unpack8_i8x2(bw.x, w8[0], w8[1]);
                    mxfp4_unpack8_i8x2(bw.y, w8[2], w8[3]);
                    mxfp4_unpack8_i8x2(bw.z, w8[4], w8[5]);
                    mxfp4_unpack8_i8x2(bw.w, w8[6], w8[7]);
                    uint32_t* sb_u32 = reinterpret_cast<uint32_t*>(&s_b8[tid][0]);
                    #pragma unroll
                    for (int j = 0; j < 8; ++j) sb_u32[j] = static_cast<uint32_t>(w8[j]);
                } else {
                    uint32_t dq0[4], dq1[4], dq2[4], dq3[4];
                    mxfp4_dequant_8_f16(bw.x, dq0);
                    mxfp4_dequant_8_f16(bw.y, dq1);
                    mxfp4_dequant_8_f16(bw.z, dq2);
                    mxfp4_dequant_8_f16(bw.w, dq3);
                    uint32_t* sb_u32 = reinterpret_cast<uint32_t*>(&s_b16[tid][0]);
                    #pragma unroll
                    for (int j = 0; j < 4; ++j) {
                        sb_u32[0 + j] = dq0[j];
                        sb_u32[4 + j] = dq1[j];
                        sb_u32[8 + j] = dq2[j];
                        sb_u32[12 + j] = dq3[j];
                    }
                }
            } else {
                s_bsc[tid] = 0.0f;
            }
        }
        __syncthreads();

#if defined(HIX2_RDNA3)
        if constexpr (W4A8) {
            hix2_i32x8 t0 = {0, 0, 0, 0, 0, 0, 0, 0};
            hix2_i32x8 t1 = {0, 0, 0, 0, 0, 0, 0, 0};
            const uint32_t rm = wm * 16u + l16;
            const uint32_t rn0 = wn * 32u + l16;
            const uint32_t rn1 = wn * 32u + 16u + l16;
            #pragma unroll
            for (int kk = 0; kk < BK; kk += 16) {
                const uint4 av = *reinterpret_cast<const uint4*>(&s_a8[rm][kk]);
                const uint4 b0v = *reinterpret_cast<const uint4*>(&s_b8[rn0][kk]);
                const uint4 b1v = *reinterpret_cast<const uint4*>(&s_b8[rn1][kk]);
                const hix2_i32x4 af = {static_cast<int>(av.x), static_cast<int>(av.y), static_cast<int>(av.z), static_cast<int>(av.w)};
                const hix2_i32x4 b0f = {static_cast<int>(b0v.x), static_cast<int>(b0v.y), static_cast<int>(b0v.z), static_cast<int>(b0v.w)};
                const hix2_i32x4 b1f = {static_cast<int>(b1v.x), static_cast<int>(b1v.y), static_cast<int>(b1v.z), static_cast<int>(b1v.w)};
                t0 = hix2_wmma_i32_s8(af, b0f, t0);
                t1 = hix2_wmma_i32_s8(af, b1f, t1);
            }
            const uint32_t col0 = wn * 32u + static_cast<uint32_t>(hix2_wmma_col(lane));
            const uint32_t col1 = col0 + 16u;
            const float bs0 = s_bsc[col0];
            const float bs1 = s_bsc[col1];
            #pragma unroll
            for (int i = 0; i < 8; ++i) {
                const uint32_t r = wm * 16u + static_cast<uint32_t>(hix2_wmma_row(lane, i));
                const float asc_v = s_asc[r];
                acc_f[0][i] += static_cast<float>(t0[i]) * (bs0 * asc_v);
                acc_f[1][i] += static_cast<float>(t1[i]) * (bs1 * asc_v);
            }
        } else {
            hix2_f32x8 t0 = {0, 0, 0, 0, 0, 0, 0, 0};
            hix2_f32x8 t1 = {0, 0, 0, 0, 0, 0, 0, 0};
            const uint32_t rm = wm * 16u + l16;
            const uint32_t rn0 = wn * 32u + l16;
            const uint32_t rn1 = wn * 32u + 16u + l16;
            #pragma unroll
            for (int kk = 0; kk < BK; kk += 16) {
                const v4u32 alo = *reinterpret_cast<const v4u32*>(&s_a16[rm][kk]);
                const v4u32 ahi = *reinterpret_cast<const v4u32*>(&s_a16[rm][kk + 8]);
                const v4u32 b0lo = *reinterpret_cast<const v4u32*>(&s_b16[rn0][kk]);
                const v4u32 b0hi = *reinterpret_cast<const v4u32*>(&s_b16[rn0][kk + 8]);
                const v4u32 b1lo = *reinterpret_cast<const v4u32*>(&s_b16[rn1][kk]);
                const v4u32 b1hi = *reinterpret_cast<const v4u32*>(&s_b16[rn1][kk + 8]);
                const hix2_f16x16 af = hix2_wmma_pack_f16x16(alo, ahi);
                const hix2_f16x16 b0f = hix2_wmma_pack_f16x16(b0lo, b0hi);
                const hix2_f16x16 b1f = hix2_wmma_pack_f16x16(b1lo, b1hi);
                t0 = hix2_wmma_f32_f16(af, b0f, t0);
                t1 = hix2_wmma_f32_f16(af, b1f, t1);
            }
            const uint32_t col0 = wn * 32u + static_cast<uint32_t>(hix2_wmma_col(lane));
            const uint32_t col1 = col0 + 16u;
            const float bs0 = s_bsc[col0];
            const float bs1 = s_bsc[col1];
            #pragma unroll
            for (int i = 0; i < 8; ++i) {
                acc_f[0][i] += t0[i] * bs0;
                acc_f[1][i] += t1[i] * bs1;
            }
        }
#else
        if constexpr (W4A8) {
            #pragma unroll
            for (int i = 0; i < 4; ++i) {
                int32_t t[4] = {0, 0, 0, 0};
                #pragma nounroll
                for (int kk = 0; kk < BK; kk += 8) {
                    const uint2 av = *reinterpret_cast<const uint2*>(&s_a8[ty * 4u + i][kk]);
                    #pragma unroll
                    for (int j = 0; j < 4; ++j) {
                        const uint2 bv = *reinterpret_cast<const uint2*>(&s_b8[tx * 4u + j][kk]);
                        t[j] = sdot4_i8(static_cast<int32_t>(av.x), static_cast<int32_t>(bv.x), t[j]);
                        t[j] = sdot4_i8(static_cast<int32_t>(av.y), static_cast<int32_t>(bv.y), t[j]);
                    }
                }
                const float as_v = s_asc[ty * 4u + i];
                #pragma unroll
                for (int j = 0; j < 4; ++j) {
                    acc_r[i][j] += static_cast<float>(t[j]) * (as_v * s_bsc[tx * 4u + j]);
                }
            }
        } else {
            #pragma unroll
            for (int i = 0; i < 4; ++i) {
                float t[4] = {0.0f, 0.0f, 0.0f, 0.0f};
                #pragma unroll
                for (int kk = 0; kk < BK; kk += 4) {
                    const uint2 av = *reinterpret_cast<const uint2*>(&s_a16[ty * 4u + i][kk]);
                    #pragma unroll
                    for (int j = 0; j < 4; ++j) {
                        const uint2 bv = *reinterpret_cast<const uint2*>(&s_b16[tx * 4u + j][kk]);
                        t[j] = hix2_dot2_u32(av.x, bv.x, t[j]);
                        t[j] = hix2_dot2_u32(av.y, bv.y, t[j]);
                    }
                }
                #pragma unroll
                for (int j = 0; j < 4; ++j) {
                    acc_r[i][j] += t[j] * s_bsc[tx * 4u + j];
                }
            }
        }
#endif
        __syncthreads();
    }

#if defined(HIX2_RDNA3)
    const uint32_t c0 = n0 + wn * 32u + static_cast<uint32_t>(hix2_wmma_col(lane));
    const uint32_t c1 = c0 + 16u;
    #pragma unroll
    for (int i = 0; i < 8; ++i) {
        const uint32_t r = m0 + wm * 16u + static_cast<uint32_t>(hix2_wmma_row(lane, i));
        if (r < M) {
            if (c0 < N) mxfp_store_out(args.c_va, static_cast<uint64_t>(r) * args.ldc + c0, acc_f[0][i], args.out_f32);
            if (c1 < N) mxfp_store_out(args.c_va, static_cast<uint64_t>(r) * args.ldc + c1, acc_f[1][i], args.out_f32);
        }
    }
#else
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        const uint32_t r = m0 + ty * 4u + i;
        if (r < M) {
            #pragma unroll
            for (int j = 0; j < 4; ++j) {
                const uint32_t c = n0 + tx * 4u + j;
                if (c < N) {
                    mxfp_store_out(args.c_va, static_cast<uint64_t>(r) * args.ldc + c, acc_r[i][j], args.out_f32);
                }
            }
        }
    }
#endif
}

// ---------------------------------------------------------------------------
// 5. MXFP4 Grouped MoE Decode GEMV (F16 and W4A8)
// ---------------------------------------------------------------------------
// Grid: (ceil(N/2), num_token_blocks, 1), Block: (64) -> 2 waves, 1 wave per col.
// Each block processes BLOCK_SIZE_M tokens routed to `expert_ids[token_block]`.
template <int BLOCK_SIZE_M, bool W4A8>
__device__ __forceinline__ void kir_mxfp4_moe_gemv_impl(Hix2Mxfp4MoeArgs args) {
    const uint32_t tid = static_cast<uint32_t>(threadIdx.x);
    const uint32_t wave = tid >> 5;
    const uint32_t lane = tid & 31u;
    const uint32_t token_block = static_cast<uint32_t>(blockIdx.y);
    const uint32_t n = static_cast<uint32_t>(blockIdx.x) * 2u + wave;

    const int32_t num_pad = *reinterpret_cast<G_CPTR(int32_t)>(args.num_tokens_post_padded_va);
    if (static_cast<int32_t>(token_block * BLOCK_SIZE_M) >= num_pad) return;
    const int32_t eid = reinterpret_cast<G_CPTR(int32_t)>(args.expert_ids_va)[token_block];
    if (eid < 0 || n >= args.size_n) return;
    if (args.output_topk != 0u && args.out_f32 == 0u) return;

    const uint32_t K = args.size_k;
    const uint32_t groups = K >> 5;
    const uint32_t use_slc = hix2_readfirst_u32(args.use_slc);

    G_CPTR(uint4) b_q4 = reinterpret_cast<G_CPTR(uint4)>(args.b_q_va) +
                        static_cast<uint64_t>(eid) * (static_cast<uint64_t>(args.expert_weight_stride) >> 2) +
                        static_cast<uint64_t>(n) * groups;
    G_CPTR(uint8_t) s_row = reinterpret_cast<G_CPTR(uint8_t)>(args.b_scale_va) +
                             static_cast<uint64_t>(eid) * args.expert_scales_stride +
                             static_cast<uint64_t>(n) * groups;
    G_CPTR(int32_t) sorted_ids = reinterpret_cast<G_CPTR(int32_t)>(args.sorted_token_ids_va);

    int32_t tok_ids[BLOCK_SIZE_M];
    int32_t tok_rows[BLOCK_SIZE_M];
    #pragma unroll
    for (int m = 0; m < BLOCK_SIZE_M; ++m) {
        tok_ids[m] = sorted_ids[token_block * BLOCK_SIZE_M + m];
        tok_rows[m] = tok_ids[m] / static_cast<int32_t>(args.top_k);
    }

    float acc[BLOCK_SIZE_M];
    #pragma unroll
    for (int m = 0; m < BLOCK_SIZE_M; ++m) acc[m] = 0.0f;

    G_CPTR(uint32_t) a_u32 = reinterpret_cast<G_CPTR(uint32_t)>(args.a_va);
    G_CPTR(float) a_s = reinterpret_cast<G_CPTR(float)>(args.a_scale_va);

    for (uint32_t g = lane; g < groups; g += 32u) {
        const uint4 bw = mxfp_load_u128(b_q4 + g, use_slc);
        const float w_scale = mxfp_ue8m0_to_f32<false>(s_row[g]) * (W4A8 ? 0.5f : 1.0f);

        if constexpr (W4A8) {
            int32_t w8[8];
            mxfp4_unpack8_i8x2(bw.x, w8[0], w8[1]);
            mxfp4_unpack8_i8x2(bw.y, w8[2], w8[3]);
            mxfp4_unpack8_i8x2(bw.z, w8[4], w8[5]);
            mxfp4_unpack8_i8x2(bw.w, w8[6], w8[7]);
            #pragma unroll
            for (int m = 0; m < BLOCK_SIZE_M; ++m) {
                if (tok_rows[m] >= 0 && static_cast<uint32_t>(tok_rows[m]) < args.size_m) {
                    const uint64_t a_off =
                        static_cast<uint64_t>(tok_rows[m]) * (K >> 2) + static_cast<uint64_t>(g) * 8u;
                    const uint4 a0 = *reinterpret_cast<G_CPTR(uint4)>(a_u32 + a_off + 0u);
                    const uint4 a1 = *reinterpret_cast<G_CPTR(uint4)>(a_u32 + a_off + 4u);
                    int32_t isum = 0;
                    isum = sdot4_i8(w8[0], static_cast<int32_t>(a0.x), isum);
                    isum = sdot4_i8(w8[1], static_cast<int32_t>(a0.y), isum);
                    isum = sdot4_i8(w8[2], static_cast<int32_t>(a0.z), isum);
                    isum = sdot4_i8(w8[3], static_cast<int32_t>(a0.w), isum);
                    isum = sdot4_i8(w8[4], static_cast<int32_t>(a1.x), isum);
                    isum = sdot4_i8(w8[5], static_cast<int32_t>(a1.y), isum);
                    isum = sdot4_i8(w8[6], static_cast<int32_t>(a1.z), isum);
                    isum = sdot4_i8(w8[7], static_cast<int32_t>(a1.w), isum);
                    const float asc = a_s[static_cast<uint64_t>(tok_rows[m]) * groups + g];
                    acc[m] += static_cast<float>(isum) * (w_scale * asc);
                }
            }
        } else {
            uint32_t dq0[4], dq1[4], dq2[4], dq3[4];
            mxfp4_dequant_8_f16(bw.x, dq0);
            mxfp4_dequant_8_f16(bw.y, dq1);
            mxfp4_dequant_8_f16(bw.z, dq2);
            mxfp4_dequant_8_f16(bw.w, dq3);
            #pragma unroll
            for (int m = 0; m < BLOCK_SIZE_M; ++m) {
                if (tok_rows[m] >= 0 && static_cast<uint32_t>(tok_rows[m]) < args.size_m) {
                    const uint64_t a_off =
                        (static_cast<uint64_t>(tok_rows[m]) * K + static_cast<uint64_t>(g) * 32u) >> 1;
                    const uint4 a0 = *reinterpret_cast<G_CPTR(uint4)>(a_u32 + a_off + 0u);
                    const uint4 a1 = *reinterpret_cast<G_CPTR(uint4)>(a_u32 + a_off + 4u);
                    const uint4 a2 = *reinterpret_cast<G_CPTR(uint4)>(a_u32 + a_off + 8u);
                    const uint4 a3 = *reinterpret_cast<G_CPTR(uint4)>(a_u32 + a_off + 12u);
                    float gdot = 0.0f;
                    gdot = hix2_dot2_u32(dq0[0], a0.x, gdot);
                    gdot = hix2_dot2_u32(dq0[1], a0.y, gdot);
                    gdot = hix2_dot2_u32(dq0[2], a0.z, gdot);
                    gdot = hix2_dot2_u32(dq0[3], a0.w, gdot);
                    gdot = hix2_dot2_u32(dq1[0], a1.x, gdot);
                    gdot = hix2_dot2_u32(dq1[1], a1.y, gdot);
                    gdot = hix2_dot2_u32(dq1[2], a1.z, gdot);
                    gdot = hix2_dot2_u32(dq1[3], a1.w, gdot);
                    gdot = hix2_dot2_u32(dq2[0], a2.x, gdot);
                    gdot = hix2_dot2_u32(dq2[1], a2.y, gdot);
                    gdot = hix2_dot2_u32(dq2[2], a2.z, gdot);
                    gdot = hix2_dot2_u32(dq2[3], a2.w, gdot);
                    gdot = hix2_dot2_u32(dq3[0], a3.x, gdot);
                    gdot = hix2_dot2_u32(dq3[1], a3.y, gdot);
                    gdot = hix2_dot2_u32(dq3[2], a3.z, gdot);
                    gdot = hix2_dot2_u32(dq3[3], a3.w, gdot);
                    acc[m] += gdot * w_scale;
                }
            }
        }
    }

    G_CPTR(float) topk_w = reinterpret_cast<G_CPTR(float)>(args.topk_weights_va);
    #pragma unroll
    for (int m = 0; m < BLOCK_SIZE_M; ++m) {
        float sum = hix2_wave_sum_f32(acc[m]);
        if (lane == 0u && tok_rows[m] >= 0 && static_cast<uint32_t>(tok_rows[m]) < args.size_m) {
            if (args.mul_topk_weight != 0u && args.topk_weights_va != 0ull) {
                sum *= topk_w[tok_ids[m]];
            }
            mxfp_store_moe_out(
                args.c_va, tok_rows[m], tok_ids[m], args.size_n, n, sum, args.out_f32, args.output_topk);
        }
    }
}

// ---------------------------------------------------------------------------
// 6. MXFP4 Grouped MoE Prefill GEMM (BM=32, BN=64, BK=32, RDNA3 WMMA / RDNA2 DOT2)
// ---------------------------------------------------------------------------
// Grid: (ceil(N/64), num_token_blocks, 1), Block: (128)
__device__ __forceinline__ void kir_mxfp4_moe_gemm_impl(Hix2Mxfp4MoeArgs args) {
    constexpr int BM = 32;
    constexpr int BN = 64;
    constexpr int BK = 32;
    constexpr int LDS_PAD = 8;

    const uint32_t tid = static_cast<uint32_t>(threadIdx.x);
    const uint32_t wave = tid >> 5;
    const uint32_t lane = tid & 31u;
    const uint32_t token_block = static_cast<uint32_t>(blockIdx.y);
    const uint32_t n0 = static_cast<uint32_t>(blockIdx.x) * BN;

    const int32_t num_pad = *reinterpret_cast<G_CPTR(int32_t)>(args.num_tokens_post_padded_va);
    if (static_cast<int32_t>(token_block * BM) >= num_pad) return;
    const int32_t eid = reinterpret_cast<G_CPTR(int32_t)>(args.expert_ids_va)[token_block];
    if (eid < 0 || n0 >= args.size_n) return;
    if (args.output_topk != 0u && args.out_f32 == 0u) return;

    const uint32_t N = args.size_n;
    const uint32_t K = args.size_k;
    const uint32_t groups = K >> 5;
    const uint32_t use_slc = hix2_readfirst_u32(args.use_slc);

    __shared__ __attribute__((aligned(16))) uint16_t s_a16[BM][BK + LDS_PAD];
    __shared__ __attribute__((aligned(16))) uint16_t s_b16[BN][BK + LDS_PAD];
    __shared__ float s_bsc[BN];
    __shared__ int32_t s_tok_ids[BM];
    __shared__ int32_t s_tok_rows[BM];

    G_CPTR(int32_t) sorted_ids = reinterpret_cast<G_CPTR(int32_t)>(args.sorted_token_ids_va);
    if (tid < BM) {
        const int32_t id = sorted_ids[token_block * BM + tid];
        s_tok_ids[tid] = id;
        s_tok_rows[tid] = id / static_cast<int32_t>(args.top_k);
    }
    __syncthreads();

#if defined(HIX2_RDNA3)
    const uint32_t wm = wave >> 1;
    const uint32_t wn = wave & 1u;
    const uint32_t l16 = lane & 15u;
    hix2_f32x8 acc_f[2];
    acc_f[0] = hix2_f32x8{0, 0, 0, 0, 0, 0, 0, 0};
    acc_f[1] = hix2_f32x8{0, 0, 0, 0, 0, 0, 0, 0};
#else
    const uint32_t tx = tid & 15u;
    const uint32_t ty = tid >> 4;
    float acc_r[4][4];
    #pragma unroll
    for (int i = 0; i < 4; ++i)
        #pragma unroll
        for (int j = 0; j < 4; ++j) acc_r[i][j] = 0.0f;
#endif

    G_CPTR(uint16_t) a16_g = reinterpret_cast<G_CPTR(uint16_t)>(args.a_va);
    G_CPTR(uint4) bq_g = reinterpret_cast<G_CPTR(uint4)>(args.b_q_va) +
                         static_cast<uint64_t>(eid) * (static_cast<uint64_t>(args.expert_weight_stride) >> 2);
    G_CPTR(uint8_t) bsc_g = reinterpret_cast<G_CPTR(uint8_t)>(args.b_scale_va) +
                            static_cast<uint64_t>(eid) * args.expert_scales_stride;

    for (uint32_t g = 0u; g < groups; ++g) {
        const uint32_t k0 = g * BK;
        for (uint32_t idx = tid; idx < BM * BK; idx += 128u) {
            const uint32_t mr = idx >> 5;
            const uint32_t kc = idx & 31u;
            const int32_t tr = s_tok_rows[mr];
            s_a16[mr][kc] = (tr >= 0 && static_cast<uint32_t>(tr) < args.size_m)
                                ? a16_g[static_cast<uint64_t>(tr) * K + k0 + kc]
                                : 0u;
        }
        if (tid < BN) {
            const uint32_t gn = n0 + tid;
            if (gn < N) {
                const uint4 bw = mxfp_load_u128(
                    bq_g + static_cast<uint64_t>(gn) * groups + g, use_slc);
                s_bsc[tid] = mxfp_ue8m0_to_f32<false>(bsc_g[static_cast<uint64_t>(gn) * groups + g]);
                uint32_t dq0[4], dq1[4], dq2[4], dq3[4];
                mxfp4_dequant_8_f16(bw.x, dq0);
                mxfp4_dequant_8_f16(bw.y, dq1);
                mxfp4_dequant_8_f16(bw.z, dq2);
                mxfp4_dequant_8_f16(bw.w, dq3);
                uint32_t* sb_u32 = reinterpret_cast<uint32_t*>(&s_b16[tid][0]);
                #pragma unroll
                for (int j = 0; j < 4; ++j) {
                    sb_u32[0 + j] = dq0[j];
                    sb_u32[4 + j] = dq1[j];
                    sb_u32[8 + j] = dq2[j];
                    sb_u32[12 + j] = dq3[j];
                }
            } else {
                s_bsc[tid] = 0.0f;
            }
        }
        __syncthreads();

#if defined(HIX2_RDNA3)
        hix2_f32x8 t0 = {0, 0, 0, 0, 0, 0, 0, 0};
        hix2_f32x8 t1 = {0, 0, 0, 0, 0, 0, 0, 0};
        const uint32_t rm = wm * 16u + l16;
        const uint32_t rn0 = wn * 32u + l16;
        const uint32_t rn1 = wn * 32u + 16u + l16;
        #pragma unroll
        for (int kk = 0; kk < BK; kk += 16) {
            const v4u32 alo = *reinterpret_cast<const v4u32*>(&s_a16[rm][kk]);
            const v4u32 ahi = *reinterpret_cast<const v4u32*>(&s_a16[rm][kk + 8]);
            const v4u32 b0lo = *reinterpret_cast<const v4u32*>(&s_b16[rn0][kk]);
            const v4u32 b0hi = *reinterpret_cast<const v4u32*>(&s_b16[rn0][kk + 8]);
            const v4u32 b1lo = *reinterpret_cast<const v4u32*>(&s_b16[rn1][kk]);
            const v4u32 b1hi = *reinterpret_cast<const v4u32*>(&s_b16[rn1][kk + 8]);
            const hix2_f16x16 af = hix2_wmma_pack_f16x16(alo, ahi);
            const hix2_f16x16 b0f = hix2_wmma_pack_f16x16(b0lo, b0hi);
            const hix2_f16x16 b1f = hix2_wmma_pack_f16x16(b1lo, b1hi);
            t0 = hix2_wmma_f32_f16(af, b0f, t0);
            t1 = hix2_wmma_f32_f16(af, b1f, t1);
        }
        const uint32_t col0 = wn * 32u + static_cast<uint32_t>(hix2_wmma_col(lane));
        const uint32_t col1 = col0 + 16u;
        const float bs0 = s_bsc[col0];
        const float bs1 = s_bsc[col1];
        #pragma unroll
        for (int i = 0; i < 8; ++i) {
            acc_f[0][i] += t0[i] * bs0;
            acc_f[1][i] += t1[i] * bs1;
        }
#else
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            float t[4] = {0.0f, 0.0f, 0.0f, 0.0f};
            #pragma unroll
            for (int kk = 0; kk < BK; kk += 4) {
                const uint2 av = *reinterpret_cast<const uint2*>(&s_a16[ty * 4u + i][kk]);
                #pragma unroll
                for (int j = 0; j < 4; ++j) {
                    const uint2 bv = *reinterpret_cast<const uint2*>(&s_b16[tx * 4u + j][kk]);
                    t[j] = hix2_dot2_u32(av.x, bv.x, t[j]);
                    t[j] = hix2_dot2_u32(av.y, bv.y, t[j]);
                }
            }
            #pragma unroll
            for (int j = 0; j < 4; ++j) {
                acc_r[i][j] += t[j] * s_bsc[tx * 4u + j];
            }
        }
#endif
        __syncthreads();
    }

    G_CPTR(float) topk_w = reinterpret_cast<G_CPTR(float)>(args.topk_weights_va);
#if defined(HIX2_RDNA3)
    const uint32_t c0 = n0 + wn * 32u + static_cast<uint32_t>(hix2_wmma_col(lane));
    const uint32_t c1 = c0 + 16u;
    #pragma unroll
    for (int i = 0; i < 8; ++i) {
        const uint32_t mr = wm * 16u + static_cast<uint32_t>(hix2_wmma_row(lane, i));
        const int32_t tr = s_tok_rows[mr];
        if (tr >= 0 && static_cast<uint32_t>(tr) < args.size_m) {
            const int32_t tid_tok = s_tok_ids[mr];
            const float tw = (args.mul_topk_weight != 0u && args.topk_weights_va != 0ull) ? topk_w[tid_tok] : 1.0f;
            if (c0 < N) {
                mxfp_store_moe_out(
                    args.c_va, tr, tid_tok, N, c0, acc_f[0][i] * tw, args.out_f32, args.output_topk);
            }
            if (c1 < N) {
                mxfp_store_moe_out(
                    args.c_va, tr, tid_tok, N, c1, acc_f[1][i] * tw, args.out_f32, args.output_topk);
            }
        }
    }
#else
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        const uint32_t mr = ty * 4u + i;
        const int32_t tr = s_tok_rows[mr];
        if (tr >= 0 && static_cast<uint32_t>(tr) < args.size_m) {
            const int32_t tid_tok = s_tok_ids[mr];
            const float tw = (args.mul_topk_weight != 0u && args.topk_weights_va != 0ull) ? topk_w[tid_tok] : 1.0f;
            #pragma unroll
            for (int j = 0; j < 4; ++j) {
                const uint32_t c = n0 + tx * 4u + j;
                if (c < N) {
                    mxfp_store_moe_out(
                        args.c_va, tr, tid_tok, N, c, acc_r[i][j] * tw, args.out_f32, args.output_topk);
                }
            }
        }
    }
#endif
}

// ---------------------------------------------------------------------------
// 7. MXFP8 Dense GEMV (W8A16 & W8A8; supports UE8M0/32, E4M3/16, FP16_GRP)
// ---------------------------------------------------------------------------
// N-major layout: b_q [N, K] uint8 E4M3, b_scale [N, K/gs] u8/u16.
// Grid: (ceil(N/2), ceil(M/4), 1), Block: (64) -> 2 waves, 1 wave per row.
template <bool K_MAJOR, bool K_USE_SLC, int M_TILE, bool W8A8>
__device__ __forceinline__ void kir_mxfp8_gemv_loop(
    Hix2Mxfp8GemmArgs args,
    uint32_t n,
    uint32_t scale_n,
    uint32_t scale_n_stride,
    uint32_t m_base,
    uint32_t lane,
    uint32_t K,
    uint32_t gs,
    uint32_t a_gs,
    uint32_t groups,
    uint32_t chunks,
    uint32_t use_slc,
    float (&acc)[M_TILE]
) {
    G_CPTR(uint4) b_q4 = reinterpret_cast<G_CPTR(uint4)>(args.b_q_va) +
                        static_cast<uint64_t>(n) * chunks;
    G_CPTR(uint8_t) b_q8 = reinterpret_cast<G_CPTR(uint8_t)>(args.b_q_va);
    G_CPTR(uint8_t) b_sc8 = reinterpret_cast<G_CPTR(uint8_t)>(args.b_scale_va) +
                            (K_MAJOR ? 0ull : static_cast<uint64_t>(scale_n) * groups);
    G_CPTR(uint16_t) b_sc16 = reinterpret_cast<G_CPTR(uint16_t)>(args.b_scale_va) +
                              (K_MAJOR ? 0ull : static_cast<uint64_t>(scale_n) * groups);
    G_CPTR(uint4) a_u4 = reinterpret_cast<G_CPTR(uint4)>(args.a_va);
    G_CPTR(uint8_t) a_sc8 = reinterpret_cast<G_CPTR(uint8_t)>(args.a_scale_va);
    G_CPTR(uint16_t) a_sc16 = reinterpret_cast<G_CPTR(uint16_t)>(args.a_scale_va);

    for (uint32_t c = lane; c < chunks; c += 32u) {
        const uint4 bw_n = K_MAJOR ? make_uint4(0u, 0u, 0u, 0u) : mxfp_load_u128(b_q4 + c, use_slc);
        const uint32_t bwords[4] = {bw_n.x, bw_n.y, bw_n.z, bw_n.w};
        #pragma unroll
        for (int p = 0; p < 2; ++p) {
            const uint32_t k_pos = (c << 4) + static_cast<uint32_t>(p) * 8u;
            const uint32_t g = k_pos / gs;
            const uint64_t b_sc_idx = K_MAJOR
                                          ? (static_cast<uint64_t>(g) * scale_n_stride + scale_n)
                                          : static_cast<uint64_t>(g);
            const uint32_t b_raw = (args.scale_mode == HIX2_MXFP_SCALE_F16_GRP)
                                       ? static_cast<uint32_t>(b_sc16[b_sc_idx])
                                       : static_cast<uint32_t>(b_sc8[b_sc_idx]);
            // For W8A16: fold 2^8 into w_scale (weights are raw * 2^-8).
            // For W8A8: both A and B are raw * 2^-8, so fold 2^16 below.
            const float w_scale = mxfp_scale_to_f32<!W8A8>(args.scale_mode, b_raw);

            const uint32_t w0 = K_MAJOR
                                    ? mxfp8_load_k4_u32_t<K_USE_SLC>(b_q8, k_pos + 0u, n, args.n_rows)
                                    : bwords[p * 2 + 0];
            const uint32_t w1 = K_MAJOR
                                    ? mxfp8_load_k4_u32_t<K_USE_SLC>(b_q8, k_pos + 4u, n, args.n_rows)
                                    : bwords[p * 2 + 1];

            uint32_t bh[4];
            mxfp_e4m3x4_to_raw_h2(w0, bh[0], bh[1]);
            mxfp_e4m3x4_to_raw_h2(w1, bh[2], bh[3]);

            #pragma unroll
            for (int m = 0; m < M_TILE; ++m) {
                if (m_base + static_cast<uint32_t>(m) < args.m_tokens) {
                    if constexpr (W8A8) {
                        const uint64_t a_off =
                            static_cast<uint64_t>(m_base + m) * chunks + c;
                        const uint2 aw = *reinterpret_cast<G_CPTR(uint2)>(
                            reinterpret_cast<G_CPTR(uint32_t)>(a_u4 + a_off) + p * 2);
                        uint32_t ah[4];
                        mxfp_e4m3x4_to_raw_h2(aw.x, ah[0], ah[1]);
                        mxfp_e4m3x4_to_raw_h2(aw.y, ah[2], ah[3]);
                        float cdot = 0.0f;
                        #pragma unroll
                        for (int q = 0; q < 4; ++q) {
                            cdot = hix2_dot2_u32(bh[q], ah[q], cdot);
                        }
                        float a_sc_f = 1.0f;
                        if (args.a_scale_va != 0ull) {
                            const uint32_t ag = (args.a_scale_k_groups <= 1u)
                                                    ? 0u
                                                    : (k_pos / a_gs);
                            const uint64_t a_sc_idx =
                                (args.a_scale_k_groups <= 1u)
                                    ? static_cast<uint64_t>(m_base + m)
                                    : (static_cast<uint64_t>(m_base + m) * args.a_scale_k_groups + ag);
                            const uint32_t a_raw = (args.scale_mode == HIX2_MXFP_SCALE_F16_GRP)
                                                       ? static_cast<uint32_t>(a_sc16[a_sc_idx])
                                                       : static_cast<uint32_t>(a_sc8[a_sc_idx]);
                            a_sc_f = mxfp_scale_to_f32<false>(args.scale_mode, a_raw);
                        }
                        acc[m] += cdot * (w_scale * a_sc_f * 65536.0f);
                    } else {
                        const uint64_t a_off =
                            (static_cast<uint64_t>(m_base + m) * chunks + c) * 2ull + static_cast<uint64_t>(p);
                        const uint4 av = a_u4[a_off];
                        float cdot = 0.0f;
                        cdot = hix2_dot2_u32(bh[0], av.x, cdot);
                        cdot = hix2_dot2_u32(bh[1], av.y, cdot);
                        cdot = hix2_dot2_u32(bh[2], av.z, cdot);
                        cdot = hix2_dot2_u32(bh[3], av.w, cdot);
                        acc[m] += cdot * w_scale;
                    }
                }
            }
        }
    }
}

template <int M_TILE, bool W8A8>
__device__ __forceinline__ void kir_mxfp8_gemv_impl(Hix2Mxfp8GemmArgs args) {
    const uint32_t tid = static_cast<uint32_t>(threadIdx.x);
    const uint32_t wave = tid >> 5;
    const uint32_t lane = tid & 31u;
    const uint32_t n = static_cast<uint32_t>(blockIdx.x) * 2u + wave;
    const uint32_t m_base = static_cast<uint32_t>(blockIdx.y) * M_TILE;
    if (n >= args.n_rows || m_base >= args.m_tokens) return;
    const uint32_t major_layout = args.layout_flags & HIX2_MXFP_LAYOUT_MAJOR_MASK;
    if (major_layout > HIX2_MXFP_LAYOUT_N_MAJOR) return;
    const bool scale_2d32 = (args.layout_flags & HIX2_MXFP_LAYOUT_SCALE_2D32) != 0u;
    const uint32_t scale_n = scale_2d32 ? (n >> 5) : n;
    const uint32_t scale_n_stride = scale_2d32 ? ((args.n_rows + 31u) >> 5) : args.n_rows;

    const uint32_t K = args.k_cols;
    const uint32_t gs = (args.group_size > 0u) ? args.group_size : K;
    if (gs < 8u || (gs & 7u) != 0u || (K & 15u) != 0u || (K % gs) != 0u) return;
    const uint32_t a_gs =
        (W8A8 && args.a_scale_va != 0ull && args.a_scale_k_groups > 1u)
            ? (K / args.a_scale_k_groups)
            : K;
    if (W8A8 && args.a_scale_va != 0ull && args.a_scale_k_groups > 1u) {
        if (a_gs < 8u || (a_gs & 7u) != 0u || (K % a_gs) != 0u) return;
    }
    const uint32_t groups = K / gs;
    const uint32_t use_slc = hix2_readfirst_u32(args.use_slc);
    const uint32_t chunks = K >> 4;

    float acc[M_TILE];
    #pragma unroll
    for (int m = 0; m < M_TILE; ++m) acc[m] = 0.0f;

    if (major_layout == HIX2_MXFP_LAYOUT_K_MAJOR) {
        if (use_slc != 0u) {
            kir_mxfp8_gemv_loop<true, true, M_TILE, W8A8>(args, n, scale_n, scale_n_stride, m_base, lane, K, gs, a_gs, groups, chunks, use_slc, acc);
        } else {
            kir_mxfp8_gemv_loop<true, false, M_TILE, W8A8>(args, n, scale_n, scale_n_stride, m_base, lane, K, gs, a_gs, groups, chunks, use_slc, acc);
        }
    } else {
        kir_mxfp8_gemv_loop<false, false, M_TILE, W8A8>(args, n, scale_n, scale_n_stride, m_base, lane, K, gs, a_gs, groups, chunks, use_slc, acc);
    }

    #pragma unroll
    for (int m = 0; m < M_TILE; ++m) {
        const float sum = hix2_wave_sum_f32(acc[m]);
        if (lane == 0u && m_base + static_cast<uint32_t>(m) < args.m_tokens) {
            mxfp_store_out(args.c_va, static_cast<uint64_t>(m_base + m) * args.ldc + n, sum, args.out_f32);
        }
    }
}

// ---------------------------------------------------------------------------
// 8. MXFP8 Tiled Prefill GEMM (BM=32, BN=64, BK=16)
//    BK=16 matches e4m3_e4m3_16 (1 group/iter) and evenly divides e4m3_ue8m0_32;
//    when group_size is an odd multiple of 8 (e.g. F16_GRP gs=8), splits BK=16
//    into two 8-element scale-group halves cleanly on both RDNA2 and RDNA3.
//    Grid: (ceil(N/64), ceil(M/32), 1), Block: (128)
// ---------------------------------------------------------------------------
template <bool W8A8>
__device__ __forceinline__ void kir_mxfp8_gemm_impl(Hix2Mxfp8GemmArgs args) {
    constexpr int BM = 32;
    constexpr int BN = 64;
    constexpr int BK = 16;
    constexpr int LDS_PAD = 8;

    const uint32_t tid = static_cast<uint32_t>(threadIdx.x);
    const uint32_t wave = tid >> 5;
    const uint32_t lane = tid & 31u;
    uint32_t bm = static_cast<uint32_t>(blockIdx.y);
    uint32_t bn = static_cast<uint32_t>(blockIdx.x);
    const uint32_t M = args.m_tokens;
    const uint32_t N = args.n_rows;
    const uint32_t K = args.k_cols;
    const uint32_t ntm = (M + static_cast<uint32_t>(BM) - 1u) / static_cast<uint32_t>(BM);
    const uint32_t ntn = (N + static_cast<uint32_t>(BN) - 1u) / static_cast<uint32_t>(BN);
    kir_rasterize_2d_serpentine<kTargetArch.default_rast_m(8, 4)>(bm, bn, ntm, ntn);
    const uint32_t m0 = bm * BM;
    const uint32_t n0 = bn * BN;
    if (m0 >= M || n0 >= N) return;
    const uint32_t major_layout = args.layout_flags & HIX2_MXFP_LAYOUT_MAJOR_MASK;
    if (major_layout > HIX2_MXFP_LAYOUT_N_MAJOR) return;
    const bool scale_2d32 = (args.layout_flags & HIX2_MXFP_LAYOUT_SCALE_2D32) != 0u;
    const uint32_t n_sc_stride = scale_2d32 ? ((N + 31u) >> 5) : N;

    const uint32_t gs = (args.group_size > 0u) ? args.group_size : K;
    if (gs < 8u || (gs & 7u) != 0u || (K & 15u) != 0u || (K % gs) != 0u) return;
    const uint32_t a_gs =
        (W8A8 && args.a_scale_va != 0ull && args.a_scale_k_groups > 1u)
            ? (K / args.a_scale_k_groups)
            : K;
    if (W8A8 && args.a_scale_va != 0ull && args.a_scale_k_groups > 1u) {
        if (a_gs < 8u || (a_gs & 7u) != 0u || (K % a_gs) != 0u) return;
    }
    const bool b_split = ((gs & 15u) != 0u);
    const bool a_split = (W8A8 && args.a_scale_va != 0ull && args.a_scale_k_groups > 1u && ((a_gs & 15u) != 0u));
    const bool split_half = b_split || a_split;

    const uint32_t groups = K / gs;
    const uint32_t chunks = K >> 4;
    const uint32_t use_slc = hix2_readfirst_u32(args.use_slc);
    const bool k_major = (major_layout == HIX2_MXFP_LAYOUT_K_MAJOR);

    __shared__ __attribute__((aligned(16))) uint16_t s_a16[BM][BK + LDS_PAD];
    __shared__ __attribute__((aligned(16))) uint16_t s_b16[BN][BK + LDS_PAD];
    __shared__ float s_bsc[2][BN];
    __shared__ float s_asc[2][BM];

#if defined(HIX2_RDNA3)
    const uint32_t wm = wave >> 1;
    const uint32_t wn = wave & 1u;
    const uint32_t l16 = lane & 15u;
    hix2_f32x8 acc_f[2];
    acc_f[0] = hix2_f32x8{0, 0, 0, 0, 0, 0, 0, 0};
    acc_f[1] = hix2_f32x8{0, 0, 0, 0, 0, 0, 0, 0};
#else
    const uint32_t tx = tid & 15u;
    const uint32_t ty = tid >> 4;
    float acc_r[4][4];
    #pragma unroll
    for (int i = 0; i < 4; ++i)
        #pragma unroll
        for (int j = 0; j < 4; ++j) acc_r[i][j] = 0.0f;
#endif

    G_CPTR(uint16_t) a16_g = reinterpret_cast<G_CPTR(uint16_t)>(args.a_va);
    G_CPTR(uint8_t) a8_g = reinterpret_cast<G_CPTR(uint8_t)>(args.a_va);
    G_CPTR(uint8_t) asc8_g = reinterpret_cast<G_CPTR(uint8_t)>(args.a_scale_va);
    G_CPTR(uint16_t) asc16_g = reinterpret_cast<G_CPTR(uint16_t)>(args.a_scale_va);
    G_CPTR(uint8_t) bsc8_g = reinterpret_cast<G_CPTR(uint8_t)>(args.b_scale_va);
    G_CPTR(uint16_t) bsc16_g = reinterpret_cast<G_CPTR(uint16_t)>(args.b_scale_va);

    for (uint32_t c = 0u; c < chunks; ++c) {
        const uint32_t k0 = c * BK;
        const uint32_t g0 = k0 / gs;
        const uint32_t g1 = (k0 + 8u) / gs;

        for (uint32_t idx = tid; idx < BM * BK; idx += 128u) {
            const uint32_t mr = idx >> 4;
            const uint32_t kc = idx & 15u;
            const uint32_t gm = m0 + mr;
            if constexpr (W8A8) {
                const uint8_t b = (gm < M) ? a8_g[static_cast<uint64_t>(gm) * K + k0 + kc] : 0u;
                s_a16[mr][kc] = static_cast<uint16_t>(
                    ((static_cast<uint32_t>(b) & 0x80u) << 8) | ((static_cast<uint32_t>(b) & 0x7Fu) << 7));
            } else {
                s_a16[mr][kc] = (gm < M) ? a16_g[static_cast<uint64_t>(gm) * K + k0 + kc] : 0u;
            }
        }
        if constexpr (W8A8) {
            if (tid < BM) {
                const uint32_t gm = m0 + tid;
                if (gm < M && args.a_scale_va != 0ull) {
                    const uint32_t ag0 = (args.a_scale_k_groups <= 1u) ? 0u : (k0 / a_gs);
                    const uint64_t a_sc_idx0 =
                        (args.a_scale_k_groups <= 1u)
                            ? static_cast<uint64_t>(gm)
                            : (static_cast<uint64_t>(gm) * args.a_scale_k_groups + ag0);
                    const uint32_t a_raw0 = (args.scale_mode == HIX2_MXFP_SCALE_F16_GRP)
                                                ? static_cast<uint32_t>(asc16_g[a_sc_idx0])
                                                : static_cast<uint32_t>(asc8_g[a_sc_idx0]);
                    const float sc0 = mxfp_scale_to_f32<false>(args.scale_mode, a_raw0) * 256.0f;
                    s_asc[0][tid] = sc0;
                    if (a_split) {
                        const uint32_t ag1 = (k0 + 8u) / a_gs;
                        const uint64_t a_sc_idx1 = static_cast<uint64_t>(gm) * args.a_scale_k_groups + ag1;
                        const uint32_t a_raw1 = (args.scale_mode == HIX2_MXFP_SCALE_F16_GRP)
                                                    ? static_cast<uint32_t>(asc16_g[a_sc_idx1])
                                                    : static_cast<uint32_t>(asc8_g[a_sc_idx1]);
                        s_asc[1][tid] = mxfp_scale_to_f32<false>(args.scale_mode, a_raw1) * 256.0f;
                    } else {
                        s_asc[1][tid] = sc0;
                    }
                } else {
                    const float def_sc = (gm < M) ? 256.0f : 0.0f;
                    s_asc[0][tid] = def_sc;
                    s_asc[1][tid] = def_sc;
                }
            }
        }

        if (tid < BN) {
            const uint32_t gn = n0 + tid;
            if (gn < N) {
                const uint4 bw = mxfp8_load_chunk16_w(args.b_q_va, c, chunks, gn, N, use_slc, k_major);
                const uint32_t gn_sc = scale_2d32 ? (gn >> 5) : gn;
                const uint64_t b_sc_idx0 = k_major
                                               ? (static_cast<uint64_t>(g0) * n_sc_stride + gn_sc)
                                               : (static_cast<uint64_t>(gn_sc) * groups + g0);
                const uint32_t b_raw0 = (args.scale_mode == HIX2_MXFP_SCALE_F16_GRP)
                                            ? static_cast<uint32_t>(bsc16_g[b_sc_idx0])
                                            : static_cast<uint32_t>(bsc8_g[b_sc_idx0]);
                const float bs0 = mxfp_scale_to_f32<true>(args.scale_mode, b_raw0);
                s_bsc[0][tid] = bs0;
                if (b_split) {
                    const uint64_t b_sc_idx1 = k_major
                                                   ? (static_cast<uint64_t>(g1) * n_sc_stride + gn_sc)
                                                   : (static_cast<uint64_t>(gn_sc) * groups + g1);
                    const uint32_t b_raw1 = (args.scale_mode == HIX2_MXFP_SCALE_F16_GRP)
                                                ? static_cast<uint32_t>(bsc16_g[b_sc_idx1])
                                                : static_cast<uint32_t>(bsc8_g[b_sc_idx1]);
                    s_bsc[1][tid] = mxfp_scale_to_f32<true>(args.scale_mode, b_raw1);
                } else {
                    s_bsc[1][tid] = bs0;
                }

                uint32_t* sb_u32 = reinterpret_cast<uint32_t*>(&s_b16[tid][0]);
                mxfp_e4m3x4_to_raw_h2(bw.x, sb_u32[0], sb_u32[1]);
                mxfp_e4m3x4_to_raw_h2(bw.y, sb_u32[2], sb_u32[3]);
                mxfp_e4m3x4_to_raw_h2(bw.z, sb_u32[4], sb_u32[5]);
                mxfp_e4m3x4_to_raw_h2(bw.w, sb_u32[6], sb_u32[7]);
            } else {
                s_bsc[0][tid] = 0.0f;
                s_bsc[1][tid] = 0.0f;
            }
        }
        __syncthreads();

#if defined(HIX2_RDNA3)
        const uint32_t rm = wm * 16u + l16;
        const uint32_t rn0 = wn * 32u + l16;
        const uint32_t rn1 = wn * 32u + 16u + l16;
        const v4u32 alo = *reinterpret_cast<const v4u32*>(&s_a16[rm][0]);
        const v4u32 ahi = *reinterpret_cast<const v4u32*>(&s_a16[rm][8]);
        const v4u32 b0lo = *reinterpret_cast<const v4u32*>(&s_b16[rn0][0]);
        const v4u32 b0hi = *reinterpret_cast<const v4u32*>(&s_b16[rn0][8]);
        const v4u32 b1lo = *reinterpret_cast<const v4u32*>(&s_b16[rn1][0]);
        const v4u32 b1hi = *reinterpret_cast<const v4u32*>(&s_b16[rn1][8]);
        const hix2_f32x8 z0 = {0, 0, 0, 0, 0, 0, 0, 0};
        const uint32_t col0 = wn * 32u + static_cast<uint32_t>(hix2_wmma_col(lane));
        const uint32_t col1 = col0 + 16u;

        if (!split_half) {
            const hix2_f16x16 af = hix2_wmma_pack_f16x16(alo, ahi);
            const hix2_f16x16 b0f = hix2_wmma_pack_f16x16(b0lo, b0hi);
            const hix2_f16x16 b1f = hix2_wmma_pack_f16x16(b1lo, b1hi);
            const hix2_f32x8 t0 = hix2_wmma_f32_f16(af, b0f, z0);
            const hix2_f32x8 t1 = hix2_wmma_f32_f16(af, b1f, z0);
            const float bs0 = s_bsc[0][col0];
            const float bs1 = s_bsc[0][col1];
            #pragma unroll
            for (int i = 0; i < 8; ++i) {
                const float asc_v = W8A8 ? s_asc[0][wm * 16u + static_cast<uint32_t>(hix2_wmma_row(lane, i))] : 1.0f;
                acc_f[0][i] += t0[i] * (bs0 * asc_v);
                acc_f[1][i] += t1[i] * (bs1 * asc_v);
            }
        } else {
            const v4u32 zvec = {0, 0, 0, 0};
            const hix2_f16x16 af_lo = hix2_wmma_pack_f16x16(alo, zvec);
            const hix2_f16x16 b0_lo = hix2_wmma_pack_f16x16(b0lo, zvec);
            const hix2_f16x16 b1_lo = hix2_wmma_pack_f16x16(b1lo, zvec);
            const hix2_f32x8 t0_lo = hix2_wmma_f32_f16(af_lo, b0_lo, z0);
            const hix2_f32x8 t1_lo = hix2_wmma_f32_f16(af_lo, b1_lo, z0);

            const hix2_f16x16 af_hi = hix2_wmma_pack_f16x16(zvec, ahi);
            const hix2_f16x16 b0_hi = hix2_wmma_pack_f16x16(zvec, b0hi);
            const hix2_f16x16 b1_hi = hix2_wmma_pack_f16x16(zvec, b1hi);
            const hix2_f32x8 t0_hi = hix2_wmma_f32_f16(af_hi, b0_hi, z0);
            const hix2_f32x8 t1_hi = hix2_wmma_f32_f16(af_hi, b1_hi, z0);

            const float bs0_lo = s_bsc[0][col0];
            const float bs1_lo = s_bsc[0][col1];
            const float bs0_hi = s_bsc[1][col0];
            const float bs1_hi = s_bsc[1][col1];
            #pragma unroll
            for (int i = 0; i < 8; ++i) {
                const uint32_t row_idx = wm * 16u + static_cast<uint32_t>(hix2_wmma_row(lane, i));
                const float asc_lo = W8A8 ? s_asc[0][row_idx] : 1.0f;
                const float asc_hi = W8A8 ? s_asc[1][row_idx] : 1.0f;
                acc_f[0][i] += t0_lo[i] * (bs0_lo * asc_lo) + t0_hi[i] * (bs0_hi * asc_hi);
                acc_f[1][i] += t1_lo[i] * (bs1_lo * asc_lo) + t1_hi[i] * (bs1_hi * asc_hi);
            }
        }
#else
        if (!split_half) {
            #pragma unroll
            for (int i = 0; i < 4; ++i) {
                float t[4] = {0.0f, 0.0f, 0.0f, 0.0f};
                #pragma unroll
                for (int kk = 0; kk < BK; kk += 4) {
                    const uint2 av = *reinterpret_cast<const uint2*>(&s_a16[ty * 4u + i][kk]);
                    #pragma unroll
                    for (int j = 0; j < 4; ++j) {
                        const uint2 bv = *reinterpret_cast<const uint2*>(&s_b16[tx * 4u + j][kk]);
                        t[j] = hix2_dot2_u32(av.x, bv.x, t[j]);
                        t[j] = hix2_dot2_u32(av.y, bv.y, t[j]);
                    }
                }
                const float asc_v = W8A8 ? s_asc[0][ty * 4u + i] : 1.0f;
                #pragma unroll
                for (int j = 0; j < 4; ++j) {
                    acc_r[i][j] += t[j] * (s_bsc[0][tx * 4u + j] * asc_v);
                }
            }
        } else {
            #pragma unroll
            for (int i = 0; i < 4; ++i) {
                const float asc0 = W8A8 ? s_asc[0][ty * 4u + i] : 1.0f;
                const float asc1 = W8A8 ? s_asc[1][ty * 4u + i] : 1.0f;
                {
                    float t[4] = {0.0f, 0.0f, 0.0f, 0.0f};
                    #pragma unroll
                    for (int kk = 0; kk < 8; kk += 4) {
                        const uint2 av = *reinterpret_cast<const uint2*>(&s_a16[ty * 4u + i][kk]);
                        #pragma unroll
                        for (int j = 0; j < 4; ++j) {
                            const uint2 bv = *reinterpret_cast<const uint2*>(&s_b16[tx * 4u + j][kk]);
                            t[j] = hix2_dot2_u32(av.x, bv.x, t[j]);
                            t[j] = hix2_dot2_u32(av.y, bv.y, t[j]);
                        }
                    }
                    #pragma unroll
                    for (int j = 0; j < 4; ++j) {
                        acc_r[i][j] += t[j] * (s_bsc[0][tx * 4u + j] * asc0);
                    }
                }
                {
                    float t[4] = {0.0f, 0.0f, 0.0f, 0.0f};
                    #pragma unroll
                    for (int kk = 8; kk < BK; kk += 4) {
                        const uint2 av = *reinterpret_cast<const uint2*>(&s_a16[ty * 4u + i][kk]);
                        #pragma unroll
                        for (int j = 0; j < 4; ++j) {
                            const uint2 bv = *reinterpret_cast<const uint2*>(&s_b16[tx * 4u + j][kk]);
                            t[j] = hix2_dot2_u32(av.x, bv.x, t[j]);
                            t[j] = hix2_dot2_u32(av.y, bv.y, t[j]);
                        }
                    }
                    #pragma unroll
                    for (int j = 0; j < 4; ++j) {
                        acc_r[i][j] += t[j] * (s_bsc[1][tx * 4u + j] * asc1);
                    }
                }
            }
        }
#endif
        __syncthreads();
    }

#if defined(HIX2_RDNA3)
    const uint32_t c0 = n0 + wn * 32u + static_cast<uint32_t>(hix2_wmma_col(lane));
    const uint32_t c1 = c0 + 16u;
    #pragma unroll
    for (int i = 0; i < 8; ++i) {
        const uint32_t r = m0 + wm * 16u + static_cast<uint32_t>(hix2_wmma_row(lane, i));
        if (r < M) {
            if (c0 < N) mxfp_store_out(args.c_va, static_cast<uint64_t>(r) * args.ldc + c0, acc_f[0][i], args.out_f32);
            if (c1 < N) mxfp_store_out(args.c_va, static_cast<uint64_t>(r) * args.ldc + c1, acc_f[1][i], args.out_f32);
        }
    }
#else
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        const uint32_t r = m0 + ty * 4u + i;
        if (r < M) {
            #pragma unroll
            for (int j = 0; j < 4; ++j) {
                const uint32_t c = n0 + tx * 4u + j;
                if (c < N) {
                    mxfp_store_out(args.c_va, static_cast<uint64_t>(r) * args.ldc + c, acc_r[i][j], args.out_f32);
                }
            }
        }
    }
#endif
}

// ---------------------------------------------------------------------------
// 9. MXFP8 Grouped MoE Decode GEMV (W8A16 & W8A8) & Prefill GEMM (W8A16)
// ---------------------------------------------------------------------------
// Grid: (ceil(N/2), num_token_blocks, 1), Block: (64)
template <int BLOCK_SIZE_M, bool W8A8>
__device__ __forceinline__ void kir_mxfp8_moe_gemv_impl(Hix2Mxfp8MoeArgs args) {
    const uint32_t tid = static_cast<uint32_t>(threadIdx.x);
    const uint32_t wave = tid >> 5;
    const uint32_t lane = tid & 31u;
    const uint32_t token_block = static_cast<uint32_t>(blockIdx.y);
    const uint32_t n = static_cast<uint32_t>(blockIdx.x) * 2u + wave;

    const int32_t num_pad = *reinterpret_cast<G_CPTR(int32_t)>(args.num_tokens_post_padded_va);
    if (static_cast<int32_t>(token_block * BLOCK_SIZE_M) >= num_pad) return;
    const int32_t eid = reinterpret_cast<G_CPTR(int32_t)>(args.expert_ids_va)[token_block];
    if (eid < 0 || n >= args.size_n) return;
    if (args.output_topk != 0u && args.out_f32 == 0u) return;

    const uint32_t K = args.size_k;
    const uint32_t gs = (args.group_size > 0u) ? args.group_size : K;
    if (gs < 8u || (gs & 7u) != 0u || (K & 15u) != 0u || (K % gs) != 0u) return;
    const uint32_t a_gs =
        (W8A8 && args.a_scale_va != 0ull && args.a_scale_k_groups > 1u)
            ? (K / args.a_scale_k_groups)
            : K;
    if (W8A8 && args.a_scale_va != 0ull && args.a_scale_k_groups > 1u) {
        if (a_gs < 8u || (a_gs & 7u) != 0u || (K % a_gs) != 0u) return;
    }
    const uint32_t groups = K / gs;
    const uint32_t chunks = K >> 4;
    const uint32_t use_slc = hix2_readfirst_u32(args.use_slc);

    G_CPTR(uint4) b_q4 = reinterpret_cast<G_CPTR(uint4)>(args.b_q_va) +
                        static_cast<uint64_t>(eid) * (static_cast<uint64_t>(args.expert_weight_stride) >> 4) +
                        static_cast<uint64_t>(n) * chunks;
    G_CPTR(uint8_t) b_sc8 = reinterpret_cast<G_CPTR(uint8_t)>(args.b_scale_va) +
                            static_cast<uint64_t>(eid) * args.expert_scales_stride +
                            static_cast<uint64_t>(n) * groups;
    G_CPTR(uint16_t) b_sc16 = reinterpret_cast<G_CPTR(uint16_t)>(args.b_scale_va) +
                              static_cast<uint64_t>(eid) * args.expert_scales_stride +
                              static_cast<uint64_t>(n) * groups;
    G_CPTR(int32_t) sorted_ids = reinterpret_cast<G_CPTR(int32_t)>(args.sorted_token_ids_va);

    int32_t tok_ids[BLOCK_SIZE_M];
    int32_t tok_rows[BLOCK_SIZE_M];
    #pragma unroll
    for (int m = 0; m < BLOCK_SIZE_M; ++m) {
        tok_ids[m] = sorted_ids[token_block * BLOCK_SIZE_M + m];
        tok_rows[m] = tok_ids[m] / static_cast<int32_t>(args.top_k);
    }

    float acc[BLOCK_SIZE_M];
    #pragma unroll
    for (int m = 0; m < BLOCK_SIZE_M; ++m) acc[m] = 0.0f;

    G_CPTR(uint4) a_u4 = reinterpret_cast<G_CPTR(uint4)>(args.a_va);
    G_CPTR(uint8_t) a_sc8 = reinterpret_cast<G_CPTR(uint8_t)>(args.a_scale_va);
    G_CPTR(uint16_t) a_sc16 = reinterpret_cast<G_CPTR(uint16_t)>(args.a_scale_va);

    for (uint32_t c = lane; c < chunks; c += 32u) {
        const uint4 bw = mxfp_load_u128(b_q4 + c, use_slc);
        const uint32_t bwords[4] = {bw.x, bw.y, bw.z, bw.w};
        #pragma unroll
        for (int p = 0; p < 2; ++p) {
            const uint32_t k_pos = (c << 4) + static_cast<uint32_t>(p) * 8u;
            const uint32_t g = k_pos / gs;
            const uint32_t b_raw = (args.scale_mode == HIX2_MXFP_SCALE_F16_GRP)
                                       ? static_cast<uint32_t>(b_sc16[g])
                                       : static_cast<uint32_t>(b_sc8[g]);
            const float w_scale = mxfp_scale_to_f32<!W8A8>(args.scale_mode, b_raw);

            uint32_t bh[4];
            mxfp_e4m3x4_to_raw_h2(bwords[p * 2 + 0], bh[0], bh[1]);
            mxfp_e4m3x4_to_raw_h2(bwords[p * 2 + 1], bh[2], bh[3]);

            #pragma unroll
            for (int m = 0; m < BLOCK_SIZE_M; ++m) {
                if (tok_rows[m] >= 0 && static_cast<uint32_t>(tok_rows[m]) < args.size_m) {
                    if constexpr (W8A8) {
                        const uint64_t a_off = static_cast<uint64_t>(tok_rows[m]) * chunks + c;
                        const uint2 aw = *reinterpret_cast<G_CPTR(uint2)>(
                            reinterpret_cast<G_CPTR(uint32_t)>(a_u4 + a_off) + p * 2);
                        uint32_t ah[4];
                        mxfp_e4m3x4_to_raw_h2(aw.x, ah[0], ah[1]);
                        mxfp_e4m3x4_to_raw_h2(aw.y, ah[2], ah[3]);
                        float cdot = 0.0f;
                        #pragma unroll
                        for (int q = 0; q < 4; ++q) cdot = hix2_dot2_u32(bh[q], ah[q], cdot);

                        float a_sc_f = 1.0f;
                        if (args.a_scale_va != 0ull) {
                            const uint32_t ag = (args.a_scale_k_groups <= 1u)
                                                    ? 0u
                                                    : (k_pos / a_gs);
                            const uint64_t a_sc_idx =
                                (args.a_scale_k_groups <= 1u)
                                    ? static_cast<uint64_t>(tok_rows[m])
                                    : (static_cast<uint64_t>(tok_rows[m]) * args.a_scale_k_groups + ag);
                            const uint32_t a_raw = (args.scale_mode == HIX2_MXFP_SCALE_F16_GRP)
                                                       ? static_cast<uint32_t>(a_sc16[a_sc_idx])
                                                       : static_cast<uint32_t>(a_sc8[a_sc_idx]);
                            a_sc_f = mxfp_scale_to_f32<false>(args.scale_mode, a_raw);
                        }
                        acc[m] += cdot * (w_scale * a_sc_f * 65536.0f);
                    } else {
                        const uint64_t a_off =
                            (static_cast<uint64_t>(tok_rows[m]) * chunks + c) * 2ull + static_cast<uint64_t>(p);
                        const uint4 av = a_u4[a_off];
                        float cdot = 0.0f;
                        cdot = hix2_dot2_u32(bh[0], av.x, cdot);
                        cdot = hix2_dot2_u32(bh[1], av.y, cdot);
                        cdot = hix2_dot2_u32(bh[2], av.z, cdot);
                        cdot = hix2_dot2_u32(bh[3], av.w, cdot);
                        acc[m] += cdot * w_scale;
                    }
                }
            }
        }
    }

    G_CPTR(float) topk_w = reinterpret_cast<G_CPTR(float)>(args.topk_weights_va);
    #pragma unroll
    for (int m = 0; m < BLOCK_SIZE_M; ++m) {
        float sum = hix2_wave_sum_f32(acc[m]);
        if (lane == 0u && tok_rows[m] >= 0 && static_cast<uint32_t>(tok_rows[m]) < args.size_m) {
            if (args.mul_topk_weight != 0u && args.topk_weights_va != 0ull) {
                sum *= topk_w[tok_ids[m]];
            }
            mxfp_store_moe_out(
                args.c_va, tok_rows[m], tok_ids[m], args.size_n, n, sum, args.out_f32, args.output_topk);
        }
    }
}

// Grouped MoE W8A16 Prefill GEMM (BM=32, BN=64, BK=16, RDNA3 WMMA / RDNA2 DOT2).
// Grid: (ceil(N/64), num_token_blocks, 1), Block: (128)
__device__ __forceinline__ void kir_mxfp8_moe_gemm_impl(Hix2Mxfp8MoeArgs args) {
    constexpr int BM = 32;
    constexpr int BN = 64;
    constexpr int BK = 16;
    constexpr int LDS_PAD = 8;

    const uint32_t tid = static_cast<uint32_t>(threadIdx.x);
    const uint32_t wave = tid >> 5;
    const uint32_t lane = tid & 31u;
    const uint32_t token_block = static_cast<uint32_t>(blockIdx.y);
    const uint32_t n0 = static_cast<uint32_t>(blockIdx.x) * BN;

    const int32_t num_pad = *reinterpret_cast<G_CPTR(int32_t)>(args.num_tokens_post_padded_va);
    if (static_cast<int32_t>(token_block * BM) >= num_pad) return;
    const int32_t eid = reinterpret_cast<G_CPTR(int32_t)>(args.expert_ids_va)[token_block];
    if (eid < 0 || n0 >= args.size_n) return;
    if (args.output_topk != 0u && args.out_f32 == 0u) return;

    const uint32_t N = args.size_n;
    const uint32_t K = args.size_k;
    const uint32_t gs = (args.group_size > 0u) ? args.group_size : K;
    if (gs < 8u || (gs & 7u) != 0u || (K & 15u) != 0u || (K % gs) != 0u) return;
    const bool split_half = ((gs & 15u) != 0u);
    const uint32_t groups = K / gs;
    const uint32_t chunks = K >> 4;
    const uint32_t use_slc = hix2_readfirst_u32(args.use_slc);

    __shared__ __attribute__((aligned(16))) uint16_t s_a16[BM][BK + LDS_PAD];
    __shared__ __attribute__((aligned(16))) uint16_t s_b16[BN][BK + LDS_PAD];
    __shared__ float s_bsc[2][BN];
    __shared__ int32_t s_tok_ids[BM];
    __shared__ int32_t s_tok_rows[BM];

    G_CPTR(int32_t) sorted_ids = reinterpret_cast<G_CPTR(int32_t)>(args.sorted_token_ids_va);
    if (tid < BM) {
        const int32_t id = sorted_ids[token_block * BM + tid];
        s_tok_ids[tid] = id;
        s_tok_rows[tid] = id / static_cast<int32_t>(args.top_k);
    }
    __syncthreads();

#if defined(HIX2_RDNA3)
    const uint32_t wm = wave >> 1;
    const uint32_t wn = wave & 1u;
    const uint32_t l16 = lane & 15u;
    hix2_f32x8 acc_f[2];
    acc_f[0] = hix2_f32x8{0, 0, 0, 0, 0, 0, 0, 0};
    acc_f[1] = hix2_f32x8{0, 0, 0, 0, 0, 0, 0, 0};
#else
    const uint32_t tx = tid & 15u;
    const uint32_t ty = tid >> 4;
    float acc_r[4][4];
    #pragma unroll
    for (int i = 0; i < 4; ++i)
        #pragma unroll
        for (int j = 0; j < 4; ++j) acc_r[i][j] = 0.0f;
#endif

    G_CPTR(uint16_t) a16_g = reinterpret_cast<G_CPTR(uint16_t)>(args.a_va);
    G_CPTR(uint4) bq_g = reinterpret_cast<G_CPTR(uint4)>(args.b_q_va) +
                         static_cast<uint64_t>(eid) * (static_cast<uint64_t>(args.expert_weight_stride) >> 4);
    G_CPTR(uint8_t) bsc8_g = reinterpret_cast<G_CPTR(uint8_t)>(args.b_scale_va) +
                            static_cast<uint64_t>(eid) * args.expert_scales_stride;
    G_CPTR(uint16_t) bsc16_g = reinterpret_cast<G_CPTR(uint16_t)>(args.b_scale_va) +
                              static_cast<uint64_t>(eid) * args.expert_scales_stride;

    for (uint32_t c = 0u; c < chunks; ++c) {
        const uint32_t k0 = c * BK;
        const uint32_t g0 = k0 / gs;
        const uint32_t g1 = (k0 + 8u) / gs;

        for (uint32_t idx = tid; idx < BM * BK; idx += 128u) {
            const uint32_t mr = idx >> 4;
            const uint32_t kc = idx & 15u;
            const int32_t tr = s_tok_rows[mr];
            s_a16[mr][kc] = (tr >= 0 && static_cast<uint32_t>(tr) < args.size_m)
                                ? a16_g[static_cast<uint64_t>(tr) * K + k0 + kc]
                                : 0u;
        }
        if (tid < BN) {
            const uint32_t gn = n0 + tid;
            if (gn < N) {
                const uint4 bw = mxfp_load_u128(
                    bq_g + static_cast<uint64_t>(gn) * chunks + c, use_slc);
                const uint64_t b_sc_idx0 = static_cast<uint64_t>(gn) * groups + g0;
                const uint32_t b_raw0 = (args.scale_mode == HIX2_MXFP_SCALE_F16_GRP)
                                            ? static_cast<uint32_t>(bsc16_g[b_sc_idx0])
                                            : static_cast<uint32_t>(bsc8_g[b_sc_idx0]);
                const float bs0 = mxfp_scale_to_f32<true>(args.scale_mode, b_raw0);
                s_bsc[0][tid] = bs0;
                if (split_half) {
                    const uint64_t b_sc_idx1 = static_cast<uint64_t>(gn) * groups + g1;
                    const uint32_t b_raw1 = (args.scale_mode == HIX2_MXFP_SCALE_F16_GRP)
                                                ? static_cast<uint32_t>(bsc16_g[b_sc_idx1])
                                                : static_cast<uint32_t>(bsc8_g[b_sc_idx1]);
                    s_bsc[1][tid] = mxfp_scale_to_f32<true>(args.scale_mode, b_raw1);
                } else {
                    s_bsc[1][tid] = bs0;
                }

                uint32_t* sb_u32 = reinterpret_cast<uint32_t*>(&s_b16[tid][0]);
                mxfp_e4m3x4_to_raw_h2(bw.x, sb_u32[0], sb_u32[1]);
                mxfp_e4m3x4_to_raw_h2(bw.y, sb_u32[2], sb_u32[3]);
                mxfp_e4m3x4_to_raw_h2(bw.z, sb_u32[4], sb_u32[5]);
                mxfp_e4m3x4_to_raw_h2(bw.w, sb_u32[6], sb_u32[7]);
            } else {
                s_bsc[0][tid] = 0.0f;
                s_bsc[1][tid] = 0.0f;
            }
        }
        __syncthreads();

#if defined(HIX2_RDNA3)
        const uint32_t rm = wm * 16u + l16;
        const uint32_t rn0 = wn * 32u + l16;
        const uint32_t rn1 = wn * 32u + 16u + l16;
        const v4u32 alo = *reinterpret_cast<const v4u32*>(&s_a16[rm][0]);
        const v4u32 ahi = *reinterpret_cast<const v4u32*>(&s_a16[rm][8]);
        const v4u32 b0lo = *reinterpret_cast<const v4u32*>(&s_b16[rn0][0]);
        const v4u32 b0hi = *reinterpret_cast<const v4u32*>(&s_b16[rn0][8]);
        const v4u32 b1lo = *reinterpret_cast<const v4u32*>(&s_b16[rn1][0]);
        const v4u32 b1hi = *reinterpret_cast<const v4u32*>(&s_b16[rn1][8]);
        const hix2_f32x8 z0 = {0, 0, 0, 0, 0, 0, 0, 0};
        const uint32_t col0 = wn * 32u + static_cast<uint32_t>(hix2_wmma_col(lane));
        const uint32_t col1 = col0 + 16u;

        if (!split_half) {
            const hix2_f16x16 af = hix2_wmma_pack_f16x16(alo, ahi);
            const hix2_f16x16 b0f = hix2_wmma_pack_f16x16(b0lo, b0hi);
            const hix2_f16x16 b1f = hix2_wmma_pack_f16x16(b1lo, b1hi);
            const hix2_f32x8 t0 = hix2_wmma_f32_f16(af, b0f, z0);
            const hix2_f32x8 t1 = hix2_wmma_f32_f16(af, b1f, z0);
            const float bs0 = s_bsc[0][col0];
            const float bs1 = s_bsc[0][col1];
            #pragma unroll
            for (int i = 0; i < 8; ++i) {
                acc_f[0][i] += t0[i] * bs0;
                acc_f[1][i] += t1[i] * bs1;
            }
        } else {
            const v4u32 zvec = {0, 0, 0, 0};
            const hix2_f16x16 af_lo = hix2_wmma_pack_f16x16(alo, zvec);
            const hix2_f16x16 b0_lo = hix2_wmma_pack_f16x16(b0lo, zvec);
            const hix2_f16x16 b1_lo = hix2_wmma_pack_f16x16(b1lo, zvec);
            const hix2_f32x8 t0_lo = hix2_wmma_f32_f16(af_lo, b0_lo, z0);
            const hix2_f32x8 t1_lo = hix2_wmma_f32_f16(af_lo, b1_lo, z0);

            const hix2_f16x16 af_hi = hix2_wmma_pack_f16x16(zvec, ahi);
            const hix2_f16x16 b0_hi = hix2_wmma_pack_f16x16(zvec, b0hi);
            const hix2_f16x16 b1_hi = hix2_wmma_pack_f16x16(zvec, b1hi);
            const hix2_f32x8 t0_hi = hix2_wmma_f32_f16(af_hi, b0_hi, z0);
            const hix2_f32x8 t1_hi = hix2_wmma_f32_f16(af_hi, b1_hi, z0);

            const float bs0_lo = s_bsc[0][col0];
            const float bs1_lo = s_bsc[0][col1];
            const float bs0_hi = s_bsc[1][col0];
            const float bs1_hi = s_bsc[1][col1];
            #pragma unroll
            for (int i = 0; i < 8; ++i) {
                acc_f[0][i] += t0_lo[i] * bs0_lo + t0_hi[i] * bs0_hi;
                acc_f[1][i] += t1_lo[i] * bs1_lo + t1_hi[i] * bs1_hi;
            }
        }
#else
        if (!split_half) {
            #pragma unroll
            for (int i = 0; i < 4; ++i) {
                float t[4] = {0.0f, 0.0f, 0.0f, 0.0f};
                #pragma unroll
                for (int kk = 0; kk < BK; kk += 4) {
                    const uint2 av = *reinterpret_cast<const uint2*>(&s_a16[ty * 4u + i][kk]);
                    #pragma unroll
                    for (int j = 0; j < 4; ++j) {
                        const uint2 bv = *reinterpret_cast<const uint2*>(&s_b16[tx * 4u + j][kk]);
                        t[j] = hix2_dot2_u32(av.x, bv.x, t[j]);
                        t[j] = hix2_dot2_u32(av.y, bv.y, t[j]);
                    }
                }
                #pragma unroll
                for (int j = 0; j < 4; ++j) {
                    acc_r[i][j] += t[j] * s_bsc[0][tx * 4u + j];
                }
            }
        } else {
            #pragma unroll
            for (int i = 0; i < 4; ++i) {
                {
                    float t[4] = {0.0f, 0.0f, 0.0f, 0.0f};
                    #pragma unroll
                    for (int kk = 0; kk < 8; kk += 4) {
                        const uint2 av = *reinterpret_cast<const uint2*>(&s_a16[ty * 4u + i][kk]);
                        #pragma unroll
                        for (int j = 0; j < 4; ++j) {
                            const uint2 bv = *reinterpret_cast<const uint2*>(&s_b16[tx * 4u + j][kk]);
                            t[j] = hix2_dot2_u32(av.x, bv.x, t[j]);
                            t[j] = hix2_dot2_u32(av.y, bv.y, t[j]);
                        }
                    }
                    #pragma unroll
                    for (int j = 0; j < 4; ++j) {
                        acc_r[i][j] += t[j] * s_bsc[0][tx * 4u + j];
                    }
                }
                {
                    float t[4] = {0.0f, 0.0f, 0.0f, 0.0f};
                    #pragma unroll
                    for (int kk = 8; kk < BK; kk += 4) {
                        const uint2 av = *reinterpret_cast<const uint2*>(&s_a16[ty * 4u + i][kk]);
                        #pragma unroll
                        for (int j = 0; j < 4; ++j) {
                            const uint2 bv = *reinterpret_cast<const uint2*>(&s_b16[tx * 4u + j][kk]);
                            t[j] = hix2_dot2_u32(av.x, bv.x, t[j]);
                            t[j] = hix2_dot2_u32(av.y, bv.y, t[j]);
                        }
                    }
                    #pragma unroll
                    for (int j = 0; j < 4; ++j) {
                        acc_r[i][j] += t[j] * s_bsc[1][tx * 4u + j];
                    }
                }
            }
        }
#endif
        __syncthreads();
    }

    G_CPTR(float) topk_w = reinterpret_cast<G_CPTR(float)>(args.topk_weights_va);
#if defined(HIX2_RDNA3)
    const uint32_t c0 = n0 + wn * 32u + static_cast<uint32_t>(hix2_wmma_col(lane));
    const uint32_t c1 = c0 + 16u;
    #pragma unroll
    for (int i = 0; i < 8; ++i) {
        const uint32_t mr = wm * 16u + static_cast<uint32_t>(hix2_wmma_row(lane, i));
        const int32_t tr = s_tok_rows[mr];
        if (tr >= 0 && static_cast<uint32_t>(tr) < args.size_m) {
            const int32_t tid_tok = s_tok_ids[mr];
            const float tw = (args.mul_topk_weight != 0u && args.topk_weights_va != 0ull) ? topk_w[tid_tok] : 1.0f;
            if (c0 < N) {
                mxfp_store_moe_out(
                    args.c_va, tr, tid_tok, N, c0, acc_f[0][i] * tw, args.out_f32, args.output_topk);
            }
            if (c1 < N) {
                mxfp_store_moe_out(
                    args.c_va, tr, tid_tok, N, c1, acc_f[1][i] * tw, args.out_f32, args.output_topk);
            }
        }
    }
#else
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        const uint32_t mr = ty * 4u + i;
        const int32_t tr = s_tok_rows[mr];
        if (tr >= 0 && static_cast<uint32_t>(tr) < args.size_m) {
            const int32_t tid_tok = s_tok_ids[mr];
            const float tw = (args.mul_topk_weight != 0u && args.topk_weights_va != 0ull) ? topk_w[tid_tok] : 1.0f;
            #pragma unroll
            for (int j = 0; j < 4; ++j) {
                const uint32_t c = n0 + tx * 4u + j;
                if (c < N) {
                    mxfp_store_moe_out(
                        args.c_va, tr, tid_tok, N, c, acc_r[i][j] * tw, args.out_f32, args.output_topk);
                }
            }
        }
    }
#endif
}

// ---------------------------------------------------------------------------
// 10. High-Throughput Wave32 BN=128 Prefill GEMM & MoE GEMM (MXFP4 & MXFP8)
//     - 256 threads (8 waves): vectorized uint4 A loads + full-block B dequant.
//     - RDNA2: transposed LDS s_a[16][BM+4], s_b[16][BN+8] with ping-pong
//       uint4 ds_read_b128 + 8x4 / 4x4 outer-product v_dot2_f32_f16 (~14 KB LDS).
//     - RDNA3: multi-wave WMMA 16x16x16_f16 across BN=128.
// ---------------------------------------------------------------------------
template <bool IS_FP8, bool IS_MOE, int BM>
__device__ __forceinline__ void kir_mxfp_bn128_core_impl(
    uint64_t a_va,
    uint64_t b_q_va,
    uint64_t b_scale_va,
    uint64_t c_va,
    uint64_t sorted_token_ids_va,
    uint64_t topk_weights_va,
    uint32_t token_block_or_m0,
    uint32_t n0,
    uint32_t M,
    uint32_t N,
    uint32_t K,
    uint32_t ldc,
    uint32_t gs,
    uint32_t scale_mode,
    uint32_t top_k,
    uint32_t mul_topk_weight,
    uint32_t output_topk,
    uint32_t out_f32,
    uint32_t use_slc,
    bool k_major,
    bool scale_2d32
) {
    constexpr int BN = 128;
    constexpr int BK = 32;
    if ((K & 31u) != 0u) return;
    if constexpr (IS_FP8) {
        if (gs < 16u || (gs & 15u) != 0u || (K % gs) != 0u) return;
    }

    const uint32_t tid = static_cast<uint32_t>(threadIdx.x);
    const uint32_t wave = tid >> 5;
    const uint32_t lane = tid & 31u;
    const uint32_t groups32 = K >> 5;
    const uint32_t chunks16 = K >> 4;
    const uint32_t groups = IS_FP8 ? (K / gs) : groups32;
    const bool split_half = (IS_FP8 && ((gs & 31u) != 0u));
    const uint32_t n_sc_stride = scale_2d32 ? ((N + 31u) >> 5) : N;

    __shared__ __attribute__((aligned(16))) uint32_t s_a[16][BM + 4];
    __shared__ __attribute__((aligned(16))) uint32_t s_b[16][BN + 8];
    __shared__ float s_bsc[2][BN];
    __shared__ int32_t s_tok_ids[IS_MOE ? BM : 1];
    __shared__ int32_t s_tok_rows[IS_MOE ? BM : 1];

    if constexpr (IS_MOE) {
        if (tid < static_cast<uint32_t>(BM)) {
            const int32_t id = reinterpret_cast<G_CPTR(int32_t)>(sorted_token_ids_va)[
                static_cast<uint64_t>(token_block_or_m0) * BM + tid];
            s_tok_ids[tid] = id;
            s_tok_rows[tid] = id / static_cast<int32_t>(top_k);
        }
        __syncthreads();
    }

#if defined(HIX2_RDNA3)
    constexpr int WMMA_N_TILES = (BM == 64) ? 4 : ((BM == 32) ? 2 : 1);
    const uint32_t wm = (BM == 64) ? (wave >> 1) : ((BM == 32) ? (wave >> 2) : 0u);
    const uint32_t wn = (BM == 64) ? (wave & 1u) : ((BM == 32) ? (wave & 3u) : wave);
    const uint32_t l16 = lane & 15u;
    hix2_f32x8 acc_f[WMMA_N_TILES];
    #pragma unroll
    for (int nt = 0; nt < WMMA_N_TILES; ++nt) {
        acc_f[nt] = hix2_f32x8{0, 0, 0, 0, 0, 0, 0, 0};
    }
#else
    constexpr int ROWS_PER_WAVE = BM / 8;
    constexpr int ROWS_STEP = (ROWS_PER_WAVE < 4) ? ROWS_PER_WAVE : 4;
    float acc_r[ROWS_PER_WAVE][4];
    #pragma unroll
    for (int i = 0; i < ROWS_PER_WAVE; ++i)
        #pragma unroll
        for (int j = 0; j < 4; ++j) acc_r[i][j] = 0.0f;
#endif

    G_CPTR(uint16_t) a16_g = reinterpret_cast<G_CPTR(uint16_t)>(a_va);
    G_CPTR(uint8_t) bsc8_g = reinterpret_cast<G_CPTR(uint8_t)>(b_scale_va);
    G_CPTR(uint16_t) bsc16_g = reinterpret_cast<G_CPTR(uint16_t)>(b_scale_va);

    const uint32_t mr_a = tid >> 2;
    const uint32_t k_u4 = tid & 3u;
    const uint32_t k_a_off = k_u4 * 8u;
    int32_t a_row_idx = -1;
    if constexpr (!IS_MOE) {
        const uint32_t gm = token_block_or_m0 + mr_a;
        a_row_idx = (gm < M) ? static_cast<int32_t>(gm) : -1;
    } else if (tid < static_cast<uint32_t>(BM * 4)) {
        const int32_t tr = s_tok_rows[mr_a];
        a_row_idx = (tr >= 0 && static_cast<uint32_t>(tr) < M) ? tr : -1;
    }
    const bool a_active = (IS_MOE ? (tid < static_cast<uint32_t>(BM * 4)) : true);
    G_CPTR(uint16_t) a_ptr_base = (a_active && a_row_idx >= 0)
        ? (a16_g + static_cast<uint64_t>(a_row_idx) * K + k_a_off)
        : nullptr;

    const uint32_t n_loc = tid >> 1;
    const uint32_t half_k = tid & 1u;
    const uint32_t gn = n0 + n_loc;
    const bool b_valid = (gn < N);
    const uint32_t gn_sc = scale_2d32 ? (gn >> 5) : gn;

    for (uint32_t g32 = 0u; g32 < groups32; ++g32) {
        const uint32_t k0 = g32 * BK;
        if (a_active) {
            uint4 av = make_uint4(0u, 0u, 0u, 0u);
            if (a_ptr_base != nullptr) {
                av = *reinterpret_cast<G_CPTR(uint4)>(a_ptr_base + k0);
            }
            s_a[k_u4 * 4u + 0u][mr_a] = av.x;
            s_a[k_u4 * 4u + 1u][mr_a] = av.y;
            s_a[k_u4 * 4u + 2u][mr_a] = av.z;
            s_a[k_u4 * 4u + 3u][mr_a] = av.w;
        }

        if (b_valid) {
            if constexpr (IS_FP8) {
                const uint4 bw = mxfp8_load_chunk16_w(
                    b_q_va, g32 * 2u + half_k, chunks16, gn, N, use_slc, k_major);
                uint32_t h2[8];
                mxfp_e4m3x4_to_raw_h2(bw.x, h2[0], h2[1]);
                mxfp_e4m3x4_to_raw_h2(bw.y, h2[2], h2[3]);
                mxfp_e4m3x4_to_raw_h2(bw.z, h2[4], h2[5]);
                mxfp_e4m3x4_to_raw_h2(bw.w, h2[6], h2[7]);
                #pragma unroll
                for (int i = 0; i < 8; ++i) {
                    s_b[half_k * 8u + static_cast<uint32_t>(i)][n_loc] = h2[i];
                }
                if (half_k == 0u || split_half) {
                    const uint32_t kg = (k0 + half_k * 16u) / gs;
                    const uint64_t b_sc_idx = k_major
                        ? (static_cast<uint64_t>(kg) * n_sc_stride + gn_sc)
                        : (static_cast<uint64_t>(gn_sc) * groups + kg);
                    const uint32_t b_raw = (scale_mode == HIX2_MXFP_SCALE_F16_GRP)
                        ? static_cast<uint32_t>(bsc16_g[b_sc_idx])
                        : static_cast<uint32_t>(bsc8_g[b_sc_idx]);
                    s_bsc[half_k][n_loc] = mxfp_scale_to_f32<true>(scale_mode, b_raw);
                }
            } else {
                uint2 bw2;
                if (!IS_MOE && k_major) {
                    G_CPTR(uint32_t) b_q32 = reinterpret_cast<G_CPTR(uint32_t)>(b_q_va);
                    const uint64_t qb = static_cast<uint64_t>(g32) * 4u * N + gn;
                    bw2.x = mxfp_load_u32(b_q32 + qb + static_cast<uint64_t>(half_k * 2u + 0u) * N, use_slc);
                    bw2.y = mxfp_load_u32(b_q32 + qb + static_cast<uint64_t>(half_k * 2u + 1u) * N, use_slc);
                } else {
                    G_CPTR(uint2) b_q2 = reinterpret_cast<G_CPTR(uint2)>(b_q_va);
                    bw2 = mxfp_load_u64(
                        b_q2 + (static_cast<uint64_t>(gn) * groups32 + g32) * 2ull + half_k, use_slc);
                }
                uint32_t dq0[4], dq1[4];
                mxfp4_dequant_8_f16(bw2.x, dq0);
                mxfp4_dequant_8_f16(bw2.y, dq1);
                #pragma unroll
                for (int i = 0; i < 4; ++i) {
                    s_b[half_k * 8u + static_cast<uint32_t>(i)][n_loc] = dq0[i];
                    s_b[half_k * 8u + static_cast<uint32_t>(i + 4)][n_loc] = dq1[i];
                }
                if (half_k == 0u) {
                    const uint64_t b_sc_idx = (!IS_MOE && k_major)
                        ? (static_cast<uint64_t>(g32) * N + gn)
                        : (static_cast<uint64_t>(gn) * groups32 + g32);
                    s_bsc[0][n_loc] = mxfp_ue8m0_to_f32<false>(bsc8_g[b_sc_idx]);
                }
            }
        } else {
            #pragma unroll
            for (int i = 0; i < 8; ++i) {
                s_b[half_k * 8u + static_cast<uint32_t>(i)][n_loc] = 0u;
            }
            if (half_k == 0u || split_half) s_bsc[half_k][n_loc] = 0.0f;
        }
        __syncthreads();

#if defined(HIX2_RDNA3)
        const uint32_t rm = wm * 16u + l16;
        const hix2_f32x8 z0 = {0, 0, 0, 0, 0, 0, 0, 0};
        const uint32_t n_off = wn * (WMMA_N_TILES * 16u);
        #pragma unroll
        for (int h16 = 0; h16 < 2; ++h16) {
            const int kb = h16 * 8;
            const v4u32 alo = {s_a[kb + 0][rm], s_a[kb + 1][rm], s_a[kb + 2][rm], s_a[kb + 3][rm]};
            const v4u32 ahi = {s_a[kb + 4][rm], s_a[kb + 5][rm], s_a[kb + 6][rm], s_a[kb + 7][rm]};
            const hix2_f16x16 af = hix2_wmma_pack_f16x16(alo, ahi);
            const uint32_t bsc_half = split_half ? static_cast<uint32_t>(h16) : 0u;
            #pragma unroll
            for (int nt = 0; nt < WMMA_N_TILES; ++nt) {
                const uint32_t rn = n_off + static_cast<uint32_t>(nt) * 16u + l16;
                const v4u32 blo = {s_b[kb + 0][rn], s_b[kb + 1][rn], s_b[kb + 2][rn], s_b[kb + 3][rn]};
                const v4u32 bhi = {s_b[kb + 4][rn], s_b[kb + 5][rn], s_b[kb + 6][rn], s_b[kb + 7][rn]};
                const hix2_f16x16 bf = hix2_wmma_pack_f16x16(blo, bhi);
                const hix2_f32x8 t = hix2_wmma_f32_f16(af, bf, z0);
                const float bs = s_bsc[bsc_half][n_off + static_cast<uint32_t>(nt) * 16u + static_cast<uint32_t>(hix2_wmma_col(lane))];
                #pragma unroll
                for (int i = 0; i < 8; ++i) acc_f[nt][i] += t[i] * bs;
            }
        }
#else
        const uint32_t m_w = wave * static_cast<uint32_t>(ROWS_PER_WAVE);
        const uint32_t n_l = lane * 4u;
        auto load_a_vec = [&](uint32_t kb, uint32_t r_off) __attribute__((always_inline)) -> uint4 {
            if constexpr (ROWS_PER_WAVE == 2) {
                const uint2 v2 = *reinterpret_cast<const uint2*>(&s_a[kb][r_off]);
                return make_uint4(v2.x, v2.y, 0u, 0u);
            } else {
                return *reinterpret_cast<const uint4*>(&s_a[kb][r_off]);
            }
        };
        auto dot2_4x4 = [&](float (&dst)[ROWS_PER_WAVE][4], int r_off, uint4 av, uint4 bv) __attribute__((always_inline)) {
            #pragma unroll
            for (int mi = 0; mi < ROWS_STEP; ++mi) {
                const uint32_t aw = (mi == 0) ? av.x : ((mi == 1) ? av.y : ((mi == 2) ? av.z : av.w));
                dst[r_off + mi][0] = hix2_dot2_u32(aw, bv.x, dst[r_off + mi][0]);
                dst[r_off + mi][1] = hix2_dot2_u32(aw, bv.y, dst[r_off + mi][1]);
                dst[r_off + mi][2] = hix2_dot2_u32(aw, bv.z, dst[r_off + mi][2]);
                dst[r_off + mi][3] = hix2_dot2_u32(aw, bv.w, dst[r_off + mi][3]);
            }
        };
        auto accum_k_range = [&](int k_beg, uint32_t bsc_half, bool do_scale, float (&t)[ROWS_PER_WAVE][4]) __attribute__((always_inline)) {
            uint4 bv0 = *reinterpret_cast<const uint4*>(&s_b[k_beg][n_l]);
            uint4 av0_0 = load_a_vec(static_cast<uint32_t>(k_beg), m_w);
            uint4 av1_0 = (ROWS_PER_WAVE == 8) ? load_a_vec(static_cast<uint32_t>(k_beg), m_w + 4u) : make_uint4(0u, 0u, 0u, 0u);
            #pragma unroll
            for (int kk = 0; kk < 8; ++kk) {
                uint4 bv1, av0_1, av1_1;
                if (kk + 1 < 8) {
                    const uint32_t kn = static_cast<uint32_t>(k_beg + kk + 1);
                    bv1 = *reinterpret_cast<const uint4*>(&s_b[kn][n_l]);
                    av0_1 = load_a_vec(kn, m_w);
                    if constexpr (ROWS_PER_WAVE == 8) {
                        av1_1 = load_a_vec(kn, m_w + 4u);
                    }
                }
                __builtin_amdgcn_sched_barrier(0);
                dot2_4x4(t, 0, av0_0, bv0);
                if constexpr (ROWS_PER_WAVE == 8) dot2_4x4(t, 4, av1_0, bv0);
                __builtin_amdgcn_sched_barrier(0);
                if (kk + 1 < 8) {
                    bv0 = bv1;
                    av0_0 = av0_1;
                    if constexpr (ROWS_PER_WAVE == 8) av1_0 = av1_1;
                }
            }
            if (do_scale) {
                const float bs0 = s_bsc[bsc_half][n_l + 0u];
                const float bs1 = s_bsc[bsc_half][n_l + 1u];
                const float bs2 = s_bsc[bsc_half][n_l + 2u];
                const float bs3 = s_bsc[bsc_half][n_l + 3u];
                #pragma unroll
                for (int i = 0; i < ROWS_PER_WAVE; ++i) {
                    acc_r[i][0] += t[i][0] * bs0;
                    acc_r[i][1] += t[i][1] * bs1;
                    acc_r[i][2] += t[i][2] * bs2;
                    acc_r[i][3] += t[i][3] * bs3;
                }
            }
        };

        float t[ROWS_PER_WAVE][4];
        #pragma unroll
        for (int i = 0; i < ROWS_PER_WAVE; ++i)
            #pragma unroll
            for (int j = 0; j < 4; ++j) t[i][j] = 0.0f;

        accum_k_range(0, 0u, split_half, t);
        if (split_half) {
            #pragma unroll
            for (int i = 0; i < ROWS_PER_WAVE; ++i)
                #pragma unroll
                for (int j = 0; j < 4; ++j) t[i][j] = 0.0f;
        }
        accum_k_range(8, split_half ? 1u : 0u, true, t);
#endif
        __syncthreads();
    }

    G_CPTR(float) topk_w = reinterpret_cast<G_CPTR(float)>(topk_weights_va);
#if defined(HIX2_RDNA3)
    const uint32_t col_base = n0 + wn * (WMMA_N_TILES * 16u) + static_cast<uint32_t>(hix2_wmma_col(lane));
    #pragma unroll
    for (int i = 0; i < 8; ++i) {
        const uint32_t mr = wm * 16u + static_cast<uint32_t>(hix2_wmma_row(lane, i));
        if constexpr (IS_MOE) {
            const int32_t tr = s_tok_rows[mr];
            if (tr >= 0 && static_cast<uint32_t>(tr) < M) {
                const int32_t tid_tok = s_tok_ids[mr];
                const float tw = (mul_topk_weight != 0u && topk_weights_va != 0ull) ? topk_w[tid_tok] : 1.0f;
                #pragma unroll
                for (int nt = 0; nt < WMMA_N_TILES; ++nt) {
                    const uint32_t c = col_base + static_cast<uint32_t>(nt) * 16u;
                    if (c < N) {
                        mxfp_store_moe_out(c_va, tr, tid_tok, N, c, acc_f[nt][i] * tw, out_f32, output_topk);
                    }
                }
            }
        } else {
            const uint32_t r = token_block_or_m0 + mr;
            if (r < M) {
                #pragma unroll
                for (int nt = 0; nt < WMMA_N_TILES; ++nt) {
                    const uint32_t c = col_base + static_cast<uint32_t>(nt) * 16u;
                    if (c < N) {
                        mxfp_store_out(c_va, static_cast<uint64_t>(r) * ldc + c, acc_f[nt][i], out_f32);
                    }
                }
            }
        }
    }
#else
    #pragma unroll
    for (int i = 0; i < ROWS_PER_WAVE; ++i) {
        const uint32_t mr = wave * static_cast<uint32_t>(ROWS_PER_WAVE) + static_cast<uint32_t>(i);
        if constexpr (IS_MOE) {
            const int32_t tr = s_tok_rows[mr];
            if (tr >= 0 && static_cast<uint32_t>(tr) < M) {
                const int32_t tid_tok = s_tok_ids[mr];
                const float tw = (mul_topk_weight != 0u && topk_weights_va != 0ull) ? topk_w[tid_tok] : 1.0f;
                #pragma unroll
                for (int j = 0; j < 4; ++j) {
                    const uint32_t c = n0 + lane * 4u + static_cast<uint32_t>(j);
                    if (c < N) {
                        mxfp_store_moe_out(c_va, tr, tid_tok, N, c, acc_r[i][j] * tw, out_f32, output_topk);
                    }
                }
            }
        } else {
            const uint32_t r = token_block_or_m0 + mr;
            if (r < M) {
                #pragma unroll
                for (int j = 0; j < 4; ++j) {
                    const uint32_t c = n0 + lane * 4u + static_cast<uint32_t>(j);
                    if (c < N) {
                        mxfp_store_out(c_va, static_cast<uint64_t>(r) * ldc + c, acc_r[i][j], out_f32);
                    }
                }
            }
        }
    }
#endif
}

template <bool IS_FP8, typename ArgsT>
__device__ __forceinline__ void kir_mxfp_gemm_64x128_impl(ArgsT args) {
    constexpr int BM = 64;
    constexpr int BN = 128;
    const uint32_t M = args.m_tokens;
    const uint32_t N = args.n_rows;
    const uint32_t K = args.k_cols;
    uint32_t bm = static_cast<uint32_t>(blockIdx.y);
    uint32_t bn = static_cast<uint32_t>(blockIdx.x);
    const uint32_t ntm = (M + static_cast<uint32_t>(BM) - 1u) / static_cast<uint32_t>(BM);
    const uint32_t ntn = (N + static_cast<uint32_t>(BN) - 1u) / static_cast<uint32_t>(BN);
    kir_rasterize_2d_serpentine<kTargetArch.default_rast_m(8, 4)>(bm, bn, ntm, ntn);
    const uint32_t m0 = bm * static_cast<uint32_t>(BM);
    const uint32_t n0 = bn * static_cast<uint32_t>(BN);
    if (m0 >= M || n0 >= N) return;

    uint32_t gs = 32u;
    uint32_t scale_mode = HIX2_MXFP_SCALE_UE8M0_32;
    bool k_major = false;
    bool scale_2d32 = false;
    if constexpr (IS_FP8) {
        const uint32_t major_layout = args.layout_flags & HIX2_MXFP_LAYOUT_MAJOR_MASK;
        if (major_layout > HIX2_MXFP_LAYOUT_N_MAJOR) return;
        k_major = (major_layout == HIX2_MXFP_LAYOUT_K_MAJOR);
        scale_2d32 = (args.layout_flags & HIX2_MXFP_LAYOUT_SCALE_2D32) != 0u;
        gs = (args.group_size > 0u) ? args.group_size : K;
        scale_mode = args.scale_mode;
    } else {
        if (args.layout_flags > HIX2_MXFP_LAYOUT_N_MAJOR) return;
        k_major = (args.layout_flags == HIX2_MXFP_LAYOUT_K_MAJOR);
    }

    kir_mxfp_bn128_core_impl<IS_FP8, false, BM>(
        args.a_va, args.b_q_va, args.b_scale_va, args.c_va, 0ull, 0ull,
        m0, n0, M, N, K, args.ldc, gs, scale_mode, 1u, 0u, 0u, args.out_f32,
        hix2_readfirst_u32(args.use_slc), k_major, scale_2d32);
}

template <bool IS_FP8, int BM, typename ArgsT>
__device__ __forceinline__ void kir_mxfp_moe_bn128_impl(ArgsT args) {
    constexpr int BN = 128;
    const uint32_t token_block = static_cast<uint32_t>(blockIdx.y);
    const uint32_t n0 = static_cast<uint32_t>(blockIdx.x) * static_cast<uint32_t>(BN);
    const int32_t num_pad = *reinterpret_cast<G_CPTR(int32_t)>(args.num_tokens_post_padded_va);
    if (static_cast<int32_t>(token_block * static_cast<uint32_t>(BM)) >= num_pad) return;
    const int32_t eid = reinterpret_cast<G_CPTR(int32_t)>(args.expert_ids_va)[token_block];
    if (eid < 0 || n0 >= args.size_n) return;
    if (args.output_topk != 0u && args.out_f32 == 0u) return;

    const uint32_t N = args.size_n;
    const uint32_t K = args.size_k;
    const uint64_t bq_off = static_cast<uint64_t>(eid) * (static_cast<uint64_t>(args.expert_weight_stride) >> (IS_FP8 ? 4 : 2));
    const uint64_t b_q_va = args.b_q_va + bq_off * 16ull;
    const uint64_t b_scale_va = args.b_scale_va + static_cast<uint64_t>(eid) * args.expert_scales_stride;
    uint32_t gs = 32u;
    uint32_t scale_mode = HIX2_MXFP_SCALE_UE8M0_32;
    if constexpr (IS_FP8) {
        gs = (args.group_size > 0u) ? args.group_size : K;
        scale_mode = args.scale_mode;
    }

    kir_mxfp_bn128_core_impl<IS_FP8, true, BM>(
        args.a_va, b_q_va, b_scale_va, args.c_va, args.sorted_token_ids_va, args.topk_weights_va,
        token_block, n0, args.size_m, N, K, N, gs, scale_mode, args.top_k,
        args.mul_topk_weight, args.output_topk, args.out_f32, hix2_readfirst_u32(args.use_slc), false, false);
}

template <bool IS_FP8, typename ArgsT>
__device__ __forceinline__ void kir_mxfp_moe_32x128_impl(ArgsT args) {
    kir_mxfp_moe_bn128_impl<IS_FP8, 32>(args);
}

template <bool IS_FP8, typename ArgsT>
__device__ __forceinline__ void kir_mxfp_moe_16x128_impl(ArgsT args) {
    kir_mxfp_moe_bn128_impl<IS_FP8, 16>(args);
}

// ---------------------------------------------------------------------------
// 11. Wave32 64x128 MXFP8 W8A8 sdot4_i8 GEMM (RDNA1/2/3)
//     Consumes raw OCP E4M3 + per-K32 scale activations (e.g. NVMe Engram rows)
//     and N-major OCP E4M3 + UE8M0/32 (1D or SCALE_2D32) weights directly,
//     avoiding any FP16 materialization pass.
//     Uses integer E4M3 magnitude max (bit-exact; 1 FP16->FP32 conversion per 32
//     elements instead of 32), split-phase double-buffered XOR-swizzled LDS
//     (13.5 KiB total, 1 __syncthreads()/g32), 2x4 register micro-tiles (8 tmp
//     VGPRs vs 32) with preload regs dying before the second half-tile, and
//     vectorized aligned FP16 (uint2) / FP32 (float4) epilogue stores.
// ---------------------------------------------------------------------------
__device__ __forceinline__ float mxfp_e4m3_to_raw_f32_safe(uint8_t b) {
    const uint32_t mag = static_cast<uint32_t>(b) & 0x7Fu;
    const uint16_t raw = (mag == 0x7Fu)
        ? static_cast<uint16_t>(0u)
        : static_cast<uint16_t>(((static_cast<uint32_t>(b) & 0x80u) << 8) | (mag << 7));
    return hix2_h_bits2f(raw);
}

// Bit-exact unsigned E4M3 magnitude max (skips 0x7F NaN). Non-negative IEEE-754
// FP16 encodings (mag << 7) are strictly monotonic, including subnormals.
__device__ __forceinline__ uint32_t mxfp_e4m3_u4_max_mag(uint4 w) {
    auto wd_max = [](uint32_t wd) __attribute__((always_inline)) -> uint32_t {
        const uint32_t b0 = wd & 0x7Fu;
        const uint32_t b1 = (wd >> 8) & 0x7Fu;
        const uint32_t b2 = (wd >> 16) & 0x7Fu;
        const uint32_t b3 = (wd >> 24) & 0x7Fu;
        const uint32_t m0 = (b0 != 0x7Fu) ? b0 : 0u;
        const uint32_t m1 = (b1 != 0x7Fu) ? b1 : 0u;
        const uint32_t m2 = (b2 != 0x7Fu) ? b2 : 0u;
        const uint32_t m3 = (b3 != 0x7Fu) ? b3 : 0u;
        const uint32_t m01 = (m0 > m1) ? m0 : m1;
        const uint32_t m23 = (m2 > m3) ? m2 : m3;
        return (m01 > m23) ? m01 : m23;
    };
    const uint32_t x0 = wd_max(w.x);
    const uint32_t x1 = wd_max(w.y);
    const uint32_t x2 = wd_max(w.z);
    const uint32_t x3 = wd_max(w.w);
    const uint32_t x01 = (x0 > x1) ? x0 : x1;
    const uint32_t x23 = (x2 > x3) ? x2 : x3;
    return (x01 > x23) ? x01 : x23;
}

__device__ __forceinline__ void mxfp_e4m3_u4_amax(uint4 w, float& amax) {
    const float w_am = hix2_h_bits2f(static_cast<uint16_t>(mxfp_e4m3_u4_max_mag(w) << 7));
    amax = fmaxf(amax, w_am);
}

__device__ __forceinline__ uint32_t mxfp_e4m3x4_to_i8x4(uint32_t wd, float inv) {
    return hix2_pack_i8x4_from_f(
        mxfp_e4m3_to_raw_f32_safe(static_cast<uint8_t>(wd & 0xFFu)),
        mxfp_e4m3_to_raw_f32_safe(static_cast<uint8_t>((wd >> 8) & 0xFFu)),
        mxfp_e4m3_to_raw_f32_safe(static_cast<uint8_t>((wd >> 16) & 0xFFu)),
        mxfp_e4m3_to_raw_f32_safe(static_cast<uint8_t>(wd >> 24)),
        inv);
}

__device__ __forceinline__ void kir_mxfp8_w8a8_sdot4_gemm_64x128_impl(Hix2Mxfp8GemmArgs args) {
    constexpr uint32_t BM = 64u;
    constexpr uint32_t BN = 128u;
    const uint32_t M = args.m_tokens;
    const uint32_t N = args.n_rows;
    const uint32_t K = args.k_cols;
    if ((K & 31u) != 0u) return;
    const uint32_t gs = (args.group_size > 0u) ? args.group_size : 32u;
    if (gs != 32u) return;
    const uint32_t major_layout = args.layout_flags & HIX2_MXFP_LAYOUT_MAJOR_MASK;
    if (major_layout != HIX2_MXFP_LAYOUT_N_MAJOR) return;
    const bool scale_2d32 = (args.layout_flags & HIX2_MXFP_LAYOUT_SCALE_2D32) != 0u;
    const uint32_t groups32 = K >> 5;
    if (args.a_scale_va != 0ull && args.a_scale_k_groups > 1u && args.a_scale_k_groups != groups32) return;

    uint32_t bm = static_cast<uint32_t>(blockIdx.y);
    uint32_t bn = static_cast<uint32_t>(blockIdx.x);
    const uint32_t ntm = (M + BM - 1u) / BM;
    const uint32_t ntn = (N + BN - 1u) / BN;
    kir_rasterize_2d_serpentine<kTargetArch.default_rast_m(8, 4)>(bm, bn, ntm, ntn);
    const uint32_t m0 = bm * BM;
    const uint32_t n0 = bn * BN;
    if (m0 >= M || n0 >= N) return;

    const uint32_t tid = static_cast<uint32_t>(threadIdx.x);
    const uint32_t wave = tid >> 5;
    const uint32_t lane = tid & 31u;
    const uint32_t use_slc = hix2_readfirst_u32(args.use_slc);
    const uint32_t k_u4 = K >> 4;

    alignas(16) __shared__ uint32_t s_a[2][8][BM];
    alignas(16) __shared__ uint32_t s_b[2][8][BN];
    alignas(16) __shared__ float s_asc[2][BM];
    alignas(16) __shared__ float s_bsc[2][BN];

    auto swz_idx = [](uint32_t kk, uint32_t idx) __attribute__((always_inline)) -> uint32_t {
        return (((idx >> 2) ^ ((kk >> 2) << 1)) << 2) | (idx & 3u);
    };

    const uint32_t wm = wave >> 2;  // 0..1
    const uint32_t wn = wave & 3u;  // 0..3
    const uint32_t lm = lane & 7u;  // 0..7
    const uint32_t ln = lane >> 3;  // 0..3
    const uint32_t m_lds = wm * 32u + lm * 4u;
    const uint32_t n_lds0 = wn * 32u + ln * 8u;
    const uint32_t n_lds1 = n_lds0 + 4u;

    float acc[4][8];
    #pragma unroll
    for (int r = 0; r < 4; ++r)
        #pragma unroll
        for (int c = 0; c < 8; ++c) acc[r][c] = 0.0f;

    G_CPTR(uint4) a_u4 = reinterpret_cast<G_CPTR(uint4)>(args.a_va);
    G_CPTR(uint4) b_u4 = reinterpret_cast<G_CPTR(uint4)>(args.b_q_va);
    G_CPTR(uint8_t) asc8_g = reinterpret_cast<G_CPTR(uint8_t)>(args.a_scale_va);
    G_CPTR(uint16_t) asc16_g = reinterpret_cast<G_CPTR(uint16_t)>(args.a_scale_va);
    G_CPTR(uint8_t) bsc8_g = reinterpret_cast<G_CPTR(uint8_t)>(args.b_scale_va);
    G_CPTR(uint16_t) bsc16_g = reinterpret_cast<G_CPTR(uint16_t)>(args.b_scale_va);

    const uint32_t b_row = tid >> 1;  // 0..127
    const uint32_t b_hlf = tid & 1u;  // 0..1
    const uint32_t gb = n0 + b_row;
    const uint32_t b_kw = b_hlf * 4u;
    const uint32_t b_swz = swz_idx(b_kw, b_row);
    const uint32_t b_sc_row = scale_2d32 ? (gb >> 5) : gb;

    const uint32_t a_row = tid >> 1;  // 0..63 for tid < 128
    const uint32_t a_hlf = tid & 1u;
    const uint32_t ga = m0 + a_row;
    const uint32_t a_kw = a_hlf * 4u;
    const uint32_t a_swz = swz_idx(a_kw, a_row);
    const bool b_sc_lane = (b_hlf == 0u) && (gb < N);
    const bool a_sc_lane = (tid < 128u) && (a_hlf == 0u) && (ga < M) && (args.a_scale_va != 0ull);
    const bool a_sc_per_k = (args.a_scale_k_groups > 1u);

    auto load_raw_tile = [&](uint32_t g_i, uint4& bw_o, uint32_t& sraw_b_o, uint4& aw_o, uint32_t& sraw_a_o) __attribute__((always_inline)) {
        const uint32_t cu_i = g_i * 2u;
        bw_o = make_uint4(0u, 0u, 0u, 0u);
        sraw_b_o = 0u;
        if (gb < N) {
            bw_o = hix2_load_uint4_slc(b_u4 + static_cast<uint64_t>(gb) * k_u4 + cu_i + b_hlf, use_slc);
            if (b_sc_lane) {
                const uint64_t sidx = static_cast<uint64_t>(b_sc_row) * groups32 + g_i;
                sraw_b_o = (args.scale_mode == HIX2_MXFP_SCALE_F16_GRP)
                    ? static_cast<uint32_t>(bsc16_g[sidx])
                    : static_cast<uint32_t>(bsc8_g[sidx]);
            }
        }
        aw_o = make_uint4(0u, 0u, 0u, 0u);
        sraw_a_o = 0u;
        if (tid < 128u && ga < M) {
            aw_o = a_u4[static_cast<uint64_t>(ga) * k_u4 + cu_i + a_hlf];
            if (a_sc_lane) {
                const uint64_t sidx = a_sc_per_k
                    ? (static_cast<uint64_t>(ga) * args.a_scale_k_groups + g_i)
                    : static_cast<uint64_t>(ga);
                sraw_a_o = (args.scale_mode == HIX2_MXFP_SCALE_F16_GRP)
                    ? static_cast<uint32_t>(asc16_g[sidx])
                    : static_cast<uint32_t>(asc8_g[sidx]);
            }
        }
    };

    auto store_tile = [&](uint32_t buf, uint4 bw, uint32_t sraw_b, uint4 aw, uint32_t sraw_a) __attribute__((always_inline)) {
        {
            uint32_t b_mm = mxfp_e4m3_u4_max_mag(bw);
            const uint32_t b_mm_p = hix2_shfl_xor_u32<1>(b_mm);
            b_mm = (b_mm_p > b_mm) ? b_mm_p : b_mm;
            const float b_am = hix2_h_bits2f(static_cast<uint16_t>(b_mm << 7));
            const float b_inv = (b_am > 0.0f) ? (127.0f / b_am) : 0.0f;
            s_b[buf][b_kw + 0u][b_swz] = mxfp_e4m3x4_to_i8x4(bw.x, b_inv);
            s_b[buf][b_kw + 1u][b_swz] = mxfp_e4m3x4_to_i8x4(bw.y, b_inv);
            s_b[buf][b_kw + 2u][b_swz] = mxfp_e4m3x4_to_i8x4(bw.z, b_inv);
            s_b[buf][b_kw + 3u][b_swz] = mxfp_e4m3x4_to_i8x4(bw.w, b_inv);
            if (b_hlf == 0u) {
                s_bsc[buf][b_row] = (gb < N)
                    ? (mxfp_scale_to_f32<true>(args.scale_mode, sraw_b) * (b_am * (1.0f / 127.0f)))
                    : 0.0f;
            }
        }
        if (tid < 128u) {
            uint32_t a_mm = mxfp_e4m3_u4_max_mag(aw);
            const uint32_t a_mm_p = hix2_shfl_xor_u32<1>(a_mm);
            a_mm = (a_mm_p > a_mm) ? a_mm_p : a_mm;
            const float a_am = hix2_h_bits2f(static_cast<uint16_t>(a_mm << 7));
            const float a_inv = (a_am > 0.0f) ? (127.0f / a_am) : 0.0f;
            s_a[buf][a_kw + 0u][a_swz] = mxfp_e4m3x4_to_i8x4(aw.x, a_inv);
            s_a[buf][a_kw + 1u][a_swz] = mxfp_e4m3x4_to_i8x4(aw.y, a_inv);
            s_a[buf][a_kw + 2u][a_swz] = mxfp_e4m3x4_to_i8x4(aw.z, a_inv);
            s_a[buf][a_kw + 3u][a_swz] = mxfp_e4m3x4_to_i8x4(aw.w, a_inv);
            if (a_hlf == 0u) {
                if (ga < M) {
                    const float asc_base = (args.a_scale_va != 0ull)
                        ? mxfp_scale_to_f32<true>(args.scale_mode, sraw_a)
                        : 256.0f;
                    s_asc[buf][a_row] = asc_base * (a_am * (1.0f / 127.0f));
                } else {
                    s_asc[buf][a_row] = 0.0f;
                }
            }
        }
    };

    // 2x4 scalar micro-tile: only 8 tmp VGPRs (+2 ar +4 br) instead of 32 (+12) so LLVM
    // stays cleanly below 128 VGPRs (8w/SIMD, 0 spills) with g32+1 prefetch overlapping.
    auto dot_2x4 = [&](uint32_t cur_buf, uint32_t r_off, uint32_t n_lds_h,
                       float& o00, float& o01, float& o02, float& o03,
                       float& o10, float& o11, float& o12, float& o13) __attribute__((always_inline)) {
        int32_t t00 = 0, t01 = 0, t02 = 0, t03 = 0;
        int32_t t10 = 0, t11 = 0, t12 = 0, t13 = 0;
        #pragma unroll 1
        for (uint32_t kk = 0u; kk < 8u; ++kk) {
            const uint2 ar = *reinterpret_cast<const uint2*>(&s_a[cur_buf][kk][swz_idx(kk, m_lds) + r_off]);
            const uint4 br = *reinterpret_cast<const uint4*>(&s_b[cur_buf][kk][swz_idx(kk, n_lds_h)]);
            kir_sched_group<kir_sched_mask::kDsRead, 2, 1>();
            const int32_t av0 = static_cast<int32_t>(ar.x);
            const int32_t av1 = static_cast<int32_t>(ar.y);
            t00 = sdot4_i8(static_cast<int32_t>(br.x), av0, t00);
            t01 = sdot4_i8(static_cast<int32_t>(br.y), av0, t01);
            t02 = sdot4_i8(static_cast<int32_t>(br.z), av0, t02);
            t03 = sdot4_i8(static_cast<int32_t>(br.w), av0, t03);
            t10 = sdot4_i8(static_cast<int32_t>(br.x), av1, t10);
            t11 = sdot4_i8(static_cast<int32_t>(br.y), av1, t11);
            t12 = sdot4_i8(static_cast<int32_t>(br.z), av1, t12);
            t13 = sdot4_i8(static_cast<int32_t>(br.w), av1, t13);
            kir_sched_group<kir_sched_mask::kValu, 8, 1>();
        }
        const float2 as2 = *reinterpret_cast<const float2*>(&s_asc[cur_buf][m_lds + r_off]);
        const float4 bs4 = *reinterpret_cast<const float4*>(&s_bsc[cur_buf][n_lds_h]);
        o00 = fmaf(static_cast<float>(t00), as2.x * bs4.x, o00);
        o01 = fmaf(static_cast<float>(t01), as2.x * bs4.y, o01);
        o02 = fmaf(static_cast<float>(t02), as2.x * bs4.z, o02);
        o03 = fmaf(static_cast<float>(t03), as2.x * bs4.w, o03);
        o10 = fmaf(static_cast<float>(t10), as2.y * bs4.x, o10);
        o11 = fmaf(static_cast<float>(t11), as2.y * bs4.y, o11);
        o12 = fmaf(static_cast<float>(t12), as2.y * bs4.z, o12);
        o13 = fmaf(static_cast<float>(t13), as2.y * bs4.w, o13);
    };

    if (groups32 > 0u) {
        {
            uint4 bw0, aw0;
            uint32_t sb0, sa0;
            load_raw_tile(0u, bw0, sb0, aw0, sa0);
            store_tile(0u, bw0, sb0, aw0, sa0);
        }
        __syncthreads();

        for (uint32_t g32 = 0u; g32 < groups32; ++g32) {
            const uint32_t cur = g32 & 1u;
            const uint32_t nxt = cur ^ 1u;
            const bool has_nxt = (g32 + 1u < groups32);

            // Split-phase double buffering: preload g32+1 raw tiles -> compute half-tile 0
            // (overlaps HBM/SLC latency) -> commit g32+1 into s_*[nxt] (frees preload regs!)
            // -> compute half-tile 1 -> single __syncthreads() per g32.
            uint4 bw_pref = make_uint4(0u, 0u, 0u, 0u);
            uint4 aw_pref = make_uint4(0u, 0u, 0u, 0u);
            uint32_t sraw_b_pref = 0u;
            uint32_t sraw_a_pref = 0u;
            if (has_nxt) {
                load_raw_tile(g32 + 1u, bw_pref, sraw_b_pref, aw_pref, sraw_a_pref);
            }
            {
                KirSetPrioScope<1> prio_h0;
                dot_2x4(cur, 0u, n_lds0,
                        acc[0][0], acc[0][1], acc[0][2], acc[0][3],
                        acc[1][0], acc[1][1], acc[1][2], acc[1][3]);
                dot_2x4(cur, 2u, n_lds0,
                        acc[2][0], acc[2][1], acc[2][2], acc[2][3],
                        acc[3][0], acc[3][1], acc[3][2], acc[3][3]);
            }
            if (has_nxt) {
                store_tile(nxt, bw_pref, sraw_b_pref, aw_pref, sraw_a_pref);
            }
            {
                KirSetPrioScope<1> prio_h1;
                dot_2x4(cur, 0u, n_lds1,
                        acc[0][4], acc[0][5], acc[0][6], acc[0][7],
                        acc[1][4], acc[1][5], acc[1][6], acc[1][7]);
                dot_2x4(cur, 2u, n_lds1,
                        acc[2][4], acc[2][5], acc[2][6], acc[2][7],
                        acc[3][4], acc[3][5], acc[3][6], acc[3][7]);
            }
            if (has_nxt) {
                __syncthreads();
            }
        }
    }

    const bool vec_aligned = ((args.ldc & 3u) == 0u);
    const uint32_t gn0 = n0 + n_lds0;
    const uint32_t gn1 = n0 + n_lds1;
    if (args.out_f32 != 0u) {
        const bool vec_f32 = vec_aligned && ((args.c_va & 15ull) == 0ull);
        G_PTR(float4) c_f4 = reinterpret_cast<G_PTR(float4)>(args.c_va);
        #pragma unroll
        for (int r = 0; r < 4; ++r) {
            const uint32_t gm = m0 + m_lds + static_cast<uint32_t>(r);
            if (gm < M) {
                const uint64_t row_off = static_cast<uint64_t>(gm) * args.ldc;
                if (vec_f32 && gn0 + 4u <= N) {
                    c_f4[(row_off + gn0) >> 2] = make_float4(acc[r][0], acc[r][1], acc[r][2], acc[r][3]);
                } else {
                    #pragma unroll
                    for (int c = 0; c < 4; ++c) {
                        if (gn0 + static_cast<uint32_t>(c) < N) mxfp_store_out(args.c_va, row_off + gn0 + static_cast<uint32_t>(c), acc[r][c], 1u);
                    }
                }
                if (vec_f32 && gn1 + 4u <= N) {
                    c_f4[(row_off + gn1) >> 2] = make_float4(acc[r][4], acc[r][5], acc[r][6], acc[r][7]);
                } else {
                    #pragma unroll
                    for (int c = 0; c < 4; ++c) {
                        if (gn1 + static_cast<uint32_t>(c) < N) mxfp_store_out(args.c_va, row_off + gn1 + static_cast<uint32_t>(c), acc[r][c + 4], 1u);
                    }
                }
            }
        }
    } else {
        const bool vec_f16 = vec_aligned && ((args.c_va & 7ull) == 0ull);
        G_PTR(uint2) c_h2 = reinterpret_cast<G_PTR(uint2)>(args.c_va);
        #pragma unroll
        for (int r = 0; r < 4; ++r) {
            const uint32_t gm = m0 + m_lds + static_cast<uint32_t>(r);
            if (gm < M) {
                const uint64_t row_off = static_cast<uint64_t>(gm) * args.ldc;
                if (vec_f16 && gn0 + 4u <= N) {
                    c_h2[(row_off + gn0) >> 2] = make_uint2(
                        hix2_pack_h2_bits(acc[r][0], acc[r][1]),
                        hix2_pack_h2_bits(acc[r][2], acc[r][3]));
                } else {
                    #pragma unroll
                    for (int c = 0; c < 4; ++c) {
                        if (gn0 + static_cast<uint32_t>(c) < N) mxfp_store_out(args.c_va, row_off + gn0 + static_cast<uint32_t>(c), acc[r][c], 0u);
                    }
                }
                if (vec_f16 && gn1 + 4u <= N) {
                    c_h2[(row_off + gn1) >> 2] = make_uint2(
                        hix2_pack_h2_bits(acc[r][4], acc[r][5]),
                        hix2_pack_h2_bits(acc[r][6], acc[r][7]));
                } else {
                    #pragma unroll
                    for (int c = 0; c < 4; ++c) {
                        if (gn1 + static_cast<uint32_t>(c) < N) mxfp_store_out(args.c_va, row_off + gn1 + static_cast<uint32_t>(c), acc[r][c + 4], 0u);
                    }
                }
            }
        }
    }
}

// ---------------------------------------------------------------------------
// 12. Batched m<=8 MXFP4 / MXFP8 GEMV, Fused w1+w3+Clamped-SwiGLU & wo_a
//     VGPR-tight HIP ports for DSpark draft decoding on RDNA2/RDNA3.
//     Decodes one uint32 weight word at a time per m loop so register
//     pressure stays <= 64 VGPRs (16w/simd on gfx1030) with 0v/0s spills.
// ---------------------------------------------------------------------------

__device__ __forceinline__ float mxfp_silu_f32(float x) {
    return x / (1.0f + exp2f(-x * HIX2_LOG2E));
}

__device__ __forceinline__ float mxfp_subwarp16_sum_f32(float v) {
    v = hix2_dpp_add_step<1>(v);
    v = hix2_dpp_add_step<2>(v);
    v = hix2_dpp_add_step<4>(v);
    v = hix2_dpp_add_step<8>(v);
    return v;
}

template <uint32_t SUB_LANES>
__device__ __forceinline__ void kir_mxfp8_gemv_m8_row(
    Hix2Mxfp8GemmArgs args, uint32_t k_lane, uint32_t n) {
    const uint32_t m_lim = hix2_readfirst_u32((args.m_tokens < 8u) ? args.m_tokens : 8u);
    if (n >= args.n_rows || m_lim == 0u) return;

    const uint32_t K = args.k_cols;
    const uint32_t gs = (args.group_size > 0u) ? args.group_size : K;
    if (gs == 0u || (K % gs) != 0u) return;
    const uint32_t groups = K / gs;
    const bool k_major = (args.layout_flags & HIX2_MXFP_LAYOUT_N_MAJOR) == 0u;
    const bool scale_2d32 = (args.layout_flags & HIX2_MXFP_LAYOUT_SCALE_2D32) != 0u;
    const uint32_t n_sc = scale_2d32 ? (n >> 5) : n;
    const uint32_t n_sc_stride = scale_2d32 ? ((args.n_rows + 31u) >> 5) : args.n_rows;
    const uint32_t use_slc = hix2_readfirst_u32(args.use_slc);

    G_CPTR(uint16_t) a16 = reinterpret_cast<G_CPTR(uint16_t)>(args.a_va);
    G_CPTR(uint8_t) b_q = reinterpret_cast<G_CPTR(uint8_t)>(args.b_q_va);
    G_CPTR(uint8_t) b_sc8 = reinterpret_cast<G_CPTR(uint8_t)>(args.b_scale_va);
    G_CPTR(uint16_t) b_sc16 = reinterpret_cast<G_CPTR(uint16_t)>(args.b_scale_va);

    float acc[8];
    #pragma unroll
    for (int m = 0; m < 8; ++m) acc[m] = 0.0f;

    const bool fast_nm32 = !k_major && (gs == 32u) && ((K & 31u) == 0u) &&
        ((args.b_q_va & 15ull) == 0ull) && ((args.a_va & 15ull) == 0ull);
    const bool fast_nm = !k_major && ((K & 15u) == 0u) && ((gs & 15u) == 0u) &&
        ((args.b_q_va & 15ull) == 0ull) && ((args.a_va & 15ull) == 0ull);

    if (fast_nm32) {
        G_CPTR(uint4) b_q4 = reinterpret_cast<G_CPTR(uint4)>(b_q + static_cast<uint64_t>(n) * K);
        for (uint32_t g = k_lane; g < groups; g += SUB_LANES) {
            const uint64_t sidx = static_cast<uint64_t>(n_sc) * groups + g;
            const uint32_t sraw = (args.scale_mode == HIX2_MXFP_SCALE_F16_GRP)
                ? static_cast<uint32_t>(b_sc16[sidx])
                : static_cast<uint32_t>(b_sc8[sidx]);
            const float w_scale = mxfp_scale_to_f32<true>(args.scale_mode, sraw);
            #pragma unroll
            for (uint32_t h = 0u; h < 2u; ++h) {
                const uint4 bw = mxfp_load_u128(b_q4 + static_cast<uint64_t>(g) * 2u + h, use_slc);
                const uint32_t k_off = g * 32u + h * 16u;
                #pragma unroll
                for (uint32_t m = 0u; m < 8u; ++m) {
                    if (m < m_lim) {
                        G_CPTR(uint4) ar4 = reinterpret_cast<G_CPTR(uint4)>(a16 + static_cast<uint64_t>(m) * K + k_off);
                        const uint4 a0 = ar4[0];
                        const uint4 a1 = ar4[1];
                        float cdot = 0.0f;
                        uint32_t h0, h1;
                        mxfp_e4m3x4_to_raw_h2(bw.x, h0, h1);
                        cdot = hix2_dot2_u32(h0, a0.x, cdot);
                        cdot = hix2_dot2_u32(h1, a0.y, cdot);
                        mxfp_e4m3x4_to_raw_h2(bw.y, h0, h1);
                        cdot = hix2_dot2_u32(h0, a0.z, cdot);
                        cdot = hix2_dot2_u32(h1, a0.w, cdot);
                        mxfp_e4m3x4_to_raw_h2(bw.z, h0, h1);
                        cdot = hix2_dot2_u32(h0, a1.x, cdot);
                        cdot = hix2_dot2_u32(h1, a1.y, cdot);
                        mxfp_e4m3x4_to_raw_h2(bw.w, h0, h1);
                        cdot = hix2_dot2_u32(h0, a1.z, cdot);
                        cdot = hix2_dot2_u32(h1, a1.w, cdot);
                        acc[m] = fmaf(cdot, w_scale, acc[m]);
                    }
                }
            }
        }
    } else if (fast_nm) {
        G_CPTR(uint4) b_q4 = reinterpret_cast<G_CPTR(uint4)>(b_q + static_cast<uint64_t>(n) * K);
        const uint32_t k_chunks = K >> 4;
        const uint32_t c_per_g = gs >> 4;
        for (uint32_t c = k_lane; c < k_chunks; c += SUB_LANES) {
            const uint4 bw = mxfp_load_u128(b_q4 + c, use_slc);
            const uint32_t g = c / c_per_g;
            const uint64_t sidx = static_cast<uint64_t>(n_sc) * groups + g;
            const uint32_t sraw = (args.scale_mode == HIX2_MXFP_SCALE_F16_GRP)
                ? static_cast<uint32_t>(b_sc16[sidx])
                : static_cast<uint32_t>(b_sc8[sidx]);
            const float w_scale = mxfp_scale_to_f32<true>(args.scale_mode, sraw);
            const uint32_t k_off = c * 16u;
            #pragma unroll
            for (uint32_t m = 0u; m < 8u; ++m) {
                if (m < m_lim) {
                    G_CPTR(uint4) ar4 = reinterpret_cast<G_CPTR(uint4)>(a16 + static_cast<uint64_t>(m) * K + k_off);
                    const uint4 a0 = ar4[0];
                    const uint4 a1 = ar4[1];
                    float cdot = 0.0f;
                    uint32_t h0, h1;
                    mxfp_e4m3x4_to_raw_h2(bw.x, h0, h1);
                    cdot = hix2_dot2_u32(h0, a0.x, cdot);
                    cdot = hix2_dot2_u32(h1, a0.y, cdot);
                    mxfp_e4m3x4_to_raw_h2(bw.y, h0, h1);
                    cdot = hix2_dot2_u32(h0, a0.z, cdot);
                    cdot = hix2_dot2_u32(h1, a0.w, cdot);
                    mxfp_e4m3x4_to_raw_h2(bw.z, h0, h1);
                    cdot = hix2_dot2_u32(h0, a1.x, cdot);
                    cdot = hix2_dot2_u32(h1, a1.y, cdot);
                    mxfp_e4m3x4_to_raw_h2(bw.w, h0, h1);
                    cdot = hix2_dot2_u32(h0, a1.z, cdot);
                    cdot = hix2_dot2_u32(h1, a1.w, cdot);
                    acc[m] = fmaf(cdot, w_scale, acc[m]);
                }
            }
        }
    } else {
        for (uint32_t k = k_lane; k < K; k += SUB_LANES) {
            const uint32_t g = k / gs;
            const uint64_t sidx = k_major
                ? (static_cast<uint64_t>(g) * n_sc_stride + n_sc)
                : (static_cast<uint64_t>(n_sc) * groups + g);
            const uint32_t sraw = (args.scale_mode == HIX2_MXFP_SCALE_F16_GRP)
                ? static_cast<uint32_t>(b_sc16[sidx])
                : static_cast<uint32_t>(b_sc8[sidx]);
            const float w_scale = mxfp_scale_to_f32<false>(args.scale_mode, sraw);
            const uint64_t qidx = k_major
                ? (static_cast<uint64_t>(k) * args.n_rows + n)
                : (static_cast<uint64_t>(n) * K + k);
            const float wv = mxfp_e4m3_to_f32(b_q[qidx]) * w_scale;
            #pragma unroll
            for (uint32_t m = 0u; m < 8u; ++m) {
                if (m < m_lim) {
                    acc[m] = fmaf(hix2_h_bits2f(a16[static_cast<uint64_t>(m) * K + k]), wv, acc[m]);
                }
            }
        }
    }

    #pragma unroll
    for (uint32_t m = 0u; m < 8u; ++m) {
        if (m < m_lim) {
            const float s = (SUB_LANES == 16u) ? mxfp_subwarp16_sum_f32(acc[m]) : hix2_wave_sum_f32(acc[m]);
            if (k_lane == 0u) {
                mxfp_store_out(args.c_va, static_cast<uint64_t>(m) * args.ldc + n, s, args.out_f32);
            }
        }
    }
}

// Mode 0: 4 waves/WG (1 row/wave, grid ceil(N/4), block 128)
// Mode 1: 1 wave/WG  (1 row/wave, grid N,         block 32)
// Mode 2: 16-lane sub-warp (8 rows/WG, grid ceil(N/8), block 128)
template <int MODE>
__device__ __forceinline__ void kir_mxfp8_gemv_m8_impl(Hix2Mxfp8GemmArgs args) {
    const uint32_t tid = static_cast<uint32_t>(threadIdx.x);
    if constexpr (MODE == 2) {
        const uint32_t sub = tid >> 4;
        const uint32_t k_lane = tid & 15u;
        kir_mxfp8_gemv_m8_row<16u>(args, k_lane, static_cast<uint32_t>(blockIdx.x) * 8u + sub);
    } else if constexpr (MODE == 1) {
        kir_mxfp8_gemv_m8_row<32u>(args, tid & 31u, static_cast<uint32_t>(blockIdx.x));
    } else {
        kir_mxfp8_gemv_m8_row<32u>(args, tid & 31u, static_cast<uint32_t>(blockIdx.x) * 4u + (tid >> 5));
    }
}

template <bool SingleWave>
__device__ __forceinline__ void kir_mxfp8_w13_swiglu_m8_impl(Hix2Mxfp8W13SwigluArgs args) {
    const uint32_t tid = static_cast<uint32_t>(threadIdx.x);
    const uint32_t lane = tid & 31u;
    const uint32_t n = SingleWave
        ? static_cast<uint32_t>(blockIdx.x)
        : (static_cast<uint32_t>(blockIdx.x) * 4u + (tid >> 5));
    const uint32_t m_lim = hix2_readfirst_u32((args.m_tokens < 8u) ? args.m_tokens : 8u);
    if (n >= args.n_rows || m_lim == 0u) return;

    const uint32_t K = args.k_cols;
    const uint32_t gs = (args.group_size > 0u) ? args.group_size : K;
    if (gs == 0u || (K % gs) != 0u) return;
    const uint32_t groups = K / gs;
    const bool k_major = (args.layout_flags & HIX2_MXFP_LAYOUT_N_MAJOR) == 0u;
    const bool scale_2d32 = (args.layout_flags & HIX2_MXFP_LAYOUT_SCALE_2D32) != 0u;
    const uint32_t n_sc = scale_2d32 ? (n >> 5) : n;
    const uint32_t n_sc_stride = scale_2d32 ? ((args.n_rows + 31u) >> 5) : args.n_rows;

    G_CPTR(uint16_t) a16 = reinterpret_cast<G_CPTR(uint16_t)>(args.a_va);
    G_CPTR(uint8_t) w1_q = reinterpret_cast<G_CPTR(uint8_t)>(args.w1_q_va);
    G_CPTR(uint8_t) w3_q = reinterpret_cast<G_CPTR(uint8_t)>(args.w3_q_va);
    G_CPTR(uint8_t) w1_sc8 = reinterpret_cast<G_CPTR(uint8_t)>(args.w1_scale_va);
    G_CPTR(uint16_t) w1_sc16 = reinterpret_cast<G_CPTR(uint16_t)>(args.w1_scale_va);
    G_CPTR(uint8_t) w3_sc8 = reinterpret_cast<G_CPTR(uint8_t)>(args.w3_scale_va);
    G_CPTR(uint16_t) w3_sc16 = reinterpret_cast<G_CPTR(uint16_t)>(args.w3_scale_va);

    float acc1[8];
    float acc3[8];
    #pragma unroll
    for (int m = 0; m < 8; ++m) {
        acc1[m] = 0.0f;
        acc3[m] = 0.0f;
    }

    const bool fast_nm32 = !k_major && (gs == 32u) && ((K & 31u) == 0u) &&
        ((args.w1_q_va & 15ull) == 0ull) &&
        ((args.w3_q_va & 15ull) == 0ull) &&
        ((args.a_va & 15ull) == 0ull);

    if (fast_nm32) {
        G_CPTR(uint4) b1_q4 = reinterpret_cast<G_CPTR(uint4)>(w1_q + static_cast<uint64_t>(n) * K);
        G_CPTR(uint4) b3_q4 = reinterpret_cast<G_CPTR(uint4)>(w3_q + static_cast<uint64_t>(n) * K);
        for (uint32_t g = lane; g < groups; g += 32u) {
            const uint64_t sidx = static_cast<uint64_t>(n_sc) * groups + g;
            const uint32_t sr1 = (args.scale_mode == HIX2_MXFP_SCALE_F16_GRP)
                ? static_cast<uint32_t>(w1_sc16[sidx])
                : static_cast<uint32_t>(w1_sc8[sidx]);
            const float ws1 = mxfp_scale_to_f32<true>(args.scale_mode, sr1);
            #pragma unroll
            for (uint32_t h = 0u; h < 2u; ++h) {
                const uint4 bw1 = mxfp_load_u128(b1_q4 + static_cast<uint64_t>(g) * 2u + h, 0u);
                const uint32_t k_off = g * 32u + h * 16u;
                #pragma unroll
                for (uint32_t m = 0u; m < 8u; ++m) {
                    if (m < m_lim) {
                        G_CPTR(uint4) ar4 = reinterpret_cast<G_CPTR(uint4)>(a16 + static_cast<uint64_t>(m) * K + k_off);
                        const uint4 a0 = ar4[0];
                        const uint4 a1 = ar4[1];
                        float c1 = 0.0f;
                        uint32_t h0, h1;
                        mxfp_e4m3x4_to_raw_h2(bw1.x, h0, h1);
                        c1 = hix2_dot2_u32(h0, a0.x, c1);
                        c1 = hix2_dot2_u32(h1, a0.y, c1);
                        mxfp_e4m3x4_to_raw_h2(bw1.y, h0, h1);
                        c1 = hix2_dot2_u32(h0, a0.z, c1);
                        c1 = hix2_dot2_u32(h1, a0.w, c1);
                        mxfp_e4m3x4_to_raw_h2(bw1.z, h0, h1);
                        c1 = hix2_dot2_u32(h0, a1.x, c1);
                        c1 = hix2_dot2_u32(h1, a1.y, c1);
                        mxfp_e4m3x4_to_raw_h2(bw1.w, h0, h1);
                        c1 = hix2_dot2_u32(h0, a1.z, c1);
                        c1 = hix2_dot2_u32(h1, a1.w, c1);
                        acc1[m] = fmaf(c1, ws1, acc1[m]);
                    }
                }
            }
            const uint32_t sr3 = (args.scale_mode == HIX2_MXFP_SCALE_F16_GRP)
                ? static_cast<uint32_t>(w3_sc16[sidx])
                : static_cast<uint32_t>(w3_sc8[sidx]);
            const float ws3 = mxfp_scale_to_f32<true>(args.scale_mode, sr3);
            #pragma unroll
            for (uint32_t h = 0u; h < 2u; ++h) {
                const uint4 bw3 = mxfp_load_u128(b3_q4 + static_cast<uint64_t>(g) * 2u + h, 0u);
                const uint32_t k_off = g * 32u + h * 16u;
                #pragma unroll
                for (uint32_t m = 0u; m < 8u; ++m) {
                    if (m < m_lim) {
                        G_CPTR(uint4) ar4 = reinterpret_cast<G_CPTR(uint4)>(a16 + static_cast<uint64_t>(m) * K + k_off);
                        const uint4 a0 = ar4[0];
                        const uint4 a1 = ar4[1];
                        float c3 = 0.0f;
                        uint32_t h0, h1;
                        mxfp_e4m3x4_to_raw_h2(bw3.x, h0, h1);
                        c3 = hix2_dot2_u32(h0, a0.x, c3);
                        c3 = hix2_dot2_u32(h1, a0.y, c3);
                        mxfp_e4m3x4_to_raw_h2(bw3.y, h0, h1);
                        c3 = hix2_dot2_u32(h0, a0.z, c3);
                        c3 = hix2_dot2_u32(h1, a0.w, c3);
                        mxfp_e4m3x4_to_raw_h2(bw3.z, h0, h1);
                        c3 = hix2_dot2_u32(h0, a1.x, c3);
                        c3 = hix2_dot2_u32(h1, a1.y, c3);
                        mxfp_e4m3x4_to_raw_h2(bw3.w, h0, h1);
                        c3 = hix2_dot2_u32(h0, a1.z, c3);
                        c3 = hix2_dot2_u32(h1, a1.w, c3);
                        acc3[m] = fmaf(c3, ws3, acc3[m]);
                    }
                }
            }
        }
    } else {
        for (uint32_t k = lane; k < K; k += 32u) {
            const uint32_t g = k / gs;
            const uint64_t sidx = k_major
                ? (static_cast<uint64_t>(g) * n_sc_stride + n_sc)
                : (static_cast<uint64_t>(n_sc) * groups + g);
            const uint32_t sr1 = (args.scale_mode == HIX2_MXFP_SCALE_F16_GRP)
                ? static_cast<uint32_t>(w1_sc16[sidx])
                : static_cast<uint32_t>(w1_sc8[sidx]);
            const uint32_t sr3 = (args.scale_mode == HIX2_MXFP_SCALE_F16_GRP)
                ? static_cast<uint32_t>(w3_sc16[sidx])
                : static_cast<uint32_t>(w3_sc8[sidx]);
            const uint64_t qidx = k_major
                ? (static_cast<uint64_t>(k) * args.n_rows + n)
                : (static_cast<uint64_t>(n) * K + k);
            const float w1v = mxfp_e4m3_to_f32(w1_q[qidx]) * mxfp_scale_to_f32<false>(args.scale_mode, sr1);
            const float w3v = mxfp_e4m3_to_f32(w3_q[qidx]) * mxfp_scale_to_f32<false>(args.scale_mode, sr3);
            #pragma unroll
            for (uint32_t m = 0u; m < 8u; ++m) {
                if (m < m_lim) {
                    const float av = hix2_h_bits2f(a16[static_cast<uint64_t>(m) * K + k]);
                    acc1[m] = fmaf(av, w1v, acc1[m]);
                    acc3[m] = fmaf(av, w3v, acc3[m]);
                }
            }
        }
    }

    G_PTR(uint16_t) c16 = reinterpret_cast<G_PTR(uint16_t)>(args.c_va);
    #pragma unroll
    for (uint32_t m = 0u; m < 8u; ++m) {
        if (m < m_lim) {
            const float g_v = hix2_wave_sum_f32(acc1[m]);
            const float u_v = hix2_wave_sum_f32(acc3[m]);
            if (lane == 0u) {
                // Round intermediates to f16 to match separate w1/w3 + clamped_swiglu numerically.
                float g = hix2_h_bits2f(hix2_f2h_bits(g_v));
                float u = hix2_h_bits2f(hix2_f2h_bits(u_v));
                if (args.limit > 0.0f) {
                    g = fminf(g, args.limit);
                    u = fmaxf(-args.limit, fminf(u, args.limit));
                }
                c16[static_cast<uint64_t>(m) * args.ldc + n] = hix2_f2h_bits(mxfp_silu_f32(g) * u);
            }
        }
    }
}

// Reads MXFP4 weights once across m_tokens <= 8.
// Grid: (ceil(N/4), 1, 1), Block: (128).
__device__ __forceinline__ void kir_mxfp4_gemv_f16_m8_impl(Hix2Mxfp4GemmArgs args) {
    const uint32_t tid = static_cast<uint32_t>(threadIdx.x);
    const uint32_t wave = tid >> 5;
    const uint32_t lane = tid & 31u;
    const uint32_t n = static_cast<uint32_t>(blockIdx.x) * 4u + wave;
    const uint32_t m_lim = hix2_readfirst_u32((args.m_tokens < 8u) ? args.m_tokens : 8u);
    if (n >= args.n_rows || m_lim == 0u) return;

    const uint32_t K = args.k_cols;
    const uint32_t groups = K >> 5;
    const bool k_major = (args.layout_flags & HIX2_MXFP_LAYOUT_N_MAJOR) == 0u;
    const uint32_t use_slc = hix2_readfirst_u32(args.use_slc);
    const bool fast_nm = !k_major && ((args.a_va & 15ull) == 0ull) && ((args.b_q_va & 15ull) == 0ull);

    G_CPTR(uint16_t) a16 = reinterpret_cast<G_CPTR(uint16_t)>(args.a_va);
    G_CPTR(uint8_t) b_sc = reinterpret_cast<G_CPTR(uint8_t)>(args.b_scale_va);

    float acc[8];
    #pragma unroll
    for (int m = 0; m < 8; ++m) acc[m] = 0.0f;

    if (fast_nm) {
        G_CPTR(uint4) b_q4 = reinterpret_cast<G_CPTR(uint4)>(args.b_q_va) + static_cast<uint64_t>(n) * groups;
        G_CPTR(uint8_t) s_row = b_sc + static_cast<uint64_t>(n) * groups;
        G_CPTR(uint32_t) a_u32 = reinterpret_cast<G_CPTR(uint32_t)>(args.a_va);
        const uint32_t a_stride_u32 = K >> 1;
        for (uint32_t g = lane; g < groups; g += 32u) {
            const uint4 bw = mxfp_load_u128(b_q4 + g, use_slc);
            const float w_scale = mxfp_ue8m0_to_f32<false>(s_row[g]);
            auto step_p = [&](uint32_t wp, uint32_t p_idx) __attribute__((always_inline)) {
                uint32_t dq[4];
                mxfp4_dequant_8_f16(wp, dq);
                G_CPTR(uint32_t) ar = a_u32 + static_cast<uint64_t>(g) * 16u + p_idx * 4u;
                #pragma unroll
                for (uint32_t m = 0u; m < 8u; ++m) {
                    if (m < m_lim) {
                        const uint4 av = *reinterpret_cast<G_CPTR(uint4)>(ar);
                        float d = 0.0f;
                        d = hix2_dot2_u32(dq[0], av.x, d);
                        d = hix2_dot2_u32(dq[1], av.y, d);
                        d = hix2_dot2_u32(dq[2], av.z, d);
                        d = hix2_dot2_u32(dq[3], av.w, d);
                        acc[m] = fmaf(d, w_scale, acc[m]);
                        asm volatile("" : "+v"(acc[m]));
                    }
                    ar += a_stride_u32;
                }
            };
            step_p(bw.x, 0u);
            step_p(bw.y, 1u);
            step_p(bw.z, 2u);
            step_p(bw.w, 3u);
        }
    } else {
        G_CPTR(uint8_t) b_q8 = reinterpret_cast<G_CPTR(uint8_t)>(args.b_q_va);
        for (uint32_t g = lane; g < groups; g += 32u) {
            const uint64_t sidx = k_major
                ? (static_cast<uint64_t>(g) * args.n_rows + n)
                : (static_cast<uint64_t>(n) * groups + g);
            const float w_scale = mxfp_ue8m0_to_f32<false>(b_sc[sidx]);
            for (uint32_t p = 0u; p < 4u; ++p) {
                uint32_t w = 0u;
                if (k_major) {
                    const uint64_t kb = static_cast<uint64_t>(g) * 16u + p * 4u;
                    #pragma unroll
                    for (uint32_t b = 0u; b < 4u; ++b) {
                        const uint8_t vb = (use_slc != 0u)
                            ? __builtin_nontemporal_load(b_q8 + (kb + b) * args.n_rows + n)
                            : b_q8[(kb + b) * args.n_rows + n];
                        w |= static_cast<uint32_t>(vb) << (b * 8u);
                    }
                } else {
                    const uint64_t kb = static_cast<uint64_t>(n) * (K >> 1) + static_cast<uint64_t>(g) * 16u + p * 4u;
                    #pragma unroll
                    for (uint32_t b = 0u; b < 4u; ++b) {
                        const uint8_t vb = (use_slc != 0u)
                            ? __builtin_nontemporal_load(b_q8 + kb + b)
                            : b_q8[kb + b];
                        w |= static_cast<uint32_t>(vb) << (b * 8u);
                    }
                }
                uint32_t dq[4];
                mxfp4_dequant_8_f16(w, dq);
                G_CPTR(uint16_t) ar = a16 + static_cast<uint64_t>(g) * 32u + p * 8u;
                #pragma unroll
                for (uint32_t m = 0u; m < 8u; ++m) {
                    if (m < m_lim) {
                        float d = 0.0f;
                        #pragma unroll
                        for (int i = 0; i < 4; ++i) {
                            const uint32_t aw = static_cast<uint32_t>(ar[i * 2 + 0]) |
                                                (static_cast<uint32_t>(ar[i * 2 + 1]) << 16);
                            d = hix2_dot2_u32(dq[i], aw, d);
                        }
                        acc[m] = fmaf(d, w_scale, acc[m]);
                        asm volatile("" : "+v"(acc[m]));
                    }
                    ar += K;
                }
            }
        }
    }

    #pragma unroll
    for (uint32_t m = 0u; m < 8u; ++m) {
        if (m < m_lim) {
            const float s = hix2_wave_sum_f32(acc[m]);
            if (lane == 0u) {
                mxfp_store_out(args.c_va, static_cast<uint64_t>(m) * args.ldc + n, s, args.out_f32);
            }
        }
    }
}

// Batched contiguous o_groups MXFP8 wo_a GEMV.
// Grid: (ceil(group_n/4), o_groups, 1), Block: (128).
__device__ __forceinline__ void kir_mxfp8_wo_a_gemv_impl(Hix2Ds41Mxfp8WoAArgs args) {
    const uint32_t tid = static_cast<uint32_t>(threadIdx.x);
    const uint32_t wave = tid >> 5;
    const uint32_t lane = tid & 31u;
    const uint32_t g = static_cast<uint32_t>(blockIdx.y);
    const uint32_t n = static_cast<uint32_t>(blockIdx.x) * 4u + wave;
    if (g >= args.o_groups || n >= args.group_n || args.m_tokens == 0u) return;

    const uint32_t K = args.group_k;
    const uint32_t gs = 32u;
    const uint32_t groups = K / gs;
    const uint32_t a_stride = args.o_groups * K;
    const uint32_t c_stride = args.o_groups * args.group_n;
    const uint32_t a_col_off = g * K;
    const uint32_t c_col_off = g * args.group_n + n;
    const bool k_major = (args.layout_flags & HIX2_MXFP_LAYOUT_N_MAJOR) == 0u;
    const bool scale_2d32 = (args.layout_flags & HIX2_MXFP_LAYOUT_SCALE_2D32) != 0u;
    const uint32_t n_sc = scale_2d32 ? (n >> 5) : n;
    const uint32_t n_sc_stride = scale_2d32 ? ((args.group_n + 31u) >> 5) : args.group_n;

    G_CPTR(uint16_t) a16 = reinterpret_cast<G_CPTR(uint16_t)>(args.a_va) + a_col_off;
    G_CPTR(uint8_t) b_q = reinterpret_cast<G_CPTR(uint8_t)>(args.b_q_va) + static_cast<uint64_t>(g) * args.q_stride;
    G_CPTR(uint8_t) b_sc8 = reinterpret_cast<G_CPTR(uint8_t)>(args.b_scale_va) + static_cast<uint64_t>(g) * args.sc_stride;
    G_CPTR(uint16_t) b_sc16 = reinterpret_cast<G_CPTR(uint16_t)>(args.b_scale_va) + static_cast<uint64_t>(g) * (args.sc_stride >> 1);
    G_PTR(uint16_t) c16 = reinterpret_cast<G_PTR(uint16_t)>(args.c_va) + c_col_off;

    const bool fast_nm = !k_major && ((K & 15u) == 0u) &&
        ((reinterpret_cast<uint64_t>(b_q) & 15ull) == 0ull) &&
        ((reinterpret_cast<uint64_t>(a16) & 15ull) == 0ull);

    for (uint32_t b0 = 0u; b0 < args.m_tokens; b0 += 8u) {
        const uint32_t m_lim = hix2_readfirst_u32((args.m_tokens - b0 < 8u) ? (args.m_tokens - b0) : 8u);
        float acc[8];
        #pragma unroll
        for (int m = 0; m < 8; ++m) acc[m] = 0.0f;

        if (fast_nm) {
            G_CPTR(uint4) b_q4 = reinterpret_cast<G_CPTR(uint4)>(b_q + static_cast<uint64_t>(n) * K);
            const uint32_t k_chunks = K >> 4;
            for (uint32_t c = lane; c < k_chunks; c += 32u) {
                const uint4 bw = mxfp_load_u128(b_q4 + c, 0u);
                const uint32_t grp = c >> 1;
                const uint64_t sidx = static_cast<uint64_t>(n_sc) * groups + grp;
                const uint32_t sraw = (args.scale_mode == HIX2_MXFP_SCALE_F16_GRP)
                    ? static_cast<uint32_t>(b_sc16[sidx])
                    : static_cast<uint32_t>(b_sc8[sidx]);
                const float w_scale = mxfp_scale_to_f32<true>(args.scale_mode, sraw);
                const uint32_t k_off = c * 16u;
                #pragma unroll
                for (uint32_t m = 0u; m < 8u; ++m) {
                    if (m < m_lim) {
                        G_CPTR(uint4) ar4 = reinterpret_cast<G_CPTR(uint4)>(
                            a16 + static_cast<uint64_t>(b0 + m) * a_stride + k_off);
                        const uint4 a0 = ar4[0];
                        const uint4 a1 = ar4[1];
                        float cdot = 0.0f;
                        uint32_t h0, h1;
                        mxfp_e4m3x4_to_raw_h2(bw.x, h0, h1);
                        cdot = hix2_dot2_u32(h0, a0.x, cdot);
                        cdot = hix2_dot2_u32(h1, a0.y, cdot);
                        mxfp_e4m3x4_to_raw_h2(bw.y, h0, h1);
                        cdot = hix2_dot2_u32(h0, a0.z, cdot);
                        cdot = hix2_dot2_u32(h1, a0.w, cdot);
                        mxfp_e4m3x4_to_raw_h2(bw.z, h0, h1);
                        cdot = hix2_dot2_u32(h0, a1.x, cdot);
                        cdot = hix2_dot2_u32(h1, a1.y, cdot);
                        mxfp_e4m3x4_to_raw_h2(bw.w, h0, h1);
                        cdot = hix2_dot2_u32(h0, a1.z, cdot);
                        cdot = hix2_dot2_u32(h1, a1.w, cdot);
                        acc[m] = fmaf(cdot, w_scale, acc[m]);
                    }
                }
            }
        } else {
            for (uint32_t k = lane; k < K; k += 32u) {
                const uint32_t grp = k / gs;
                const uint64_t sidx = k_major
                    ? (static_cast<uint64_t>(grp) * n_sc_stride + n_sc)
                    : (static_cast<uint64_t>(n_sc) * groups + grp);
                const uint32_t sraw = (args.scale_mode == HIX2_MXFP_SCALE_F16_GRP)
                    ? static_cast<uint32_t>(b_sc16[sidx])
                    : static_cast<uint32_t>(b_sc8[sidx]);
                const float w_scale = mxfp_scale_to_f32<false>(args.scale_mode, sraw);
                const uint64_t qidx = k_major
                    ? (static_cast<uint64_t>(k) * args.group_n + n)
                    : (static_cast<uint64_t>(n) * K + k);
                const float wv = mxfp_e4m3_to_f32(b_q[qidx]) * w_scale;
                #pragma unroll
                for (uint32_t m = 0u; m < 8u; ++m) {
                    if (m < m_lim) {
                        acc[m] = fmaf(hix2_h_bits2f(a16[static_cast<uint64_t>(b0 + m) * a_stride + k]), wv, acc[m]);
                    }
                }
            }
        }

        #pragma unroll
        for (uint32_t m = 0u; m < 8u; ++m) {
            if (m < m_lim) {
                const float s = hix2_wave_sum_f32(acc[m]);
                if (lane == 0u) c16[static_cast<uint64_t>(b0 + m) * c_stride] = hix2_f2h_bits(s);
            }
        }
    }
}

} // namespace hix2_kir
