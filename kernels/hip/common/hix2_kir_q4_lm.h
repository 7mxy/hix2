#pragma once
// HIX2-KIR Wave32 Draft-Only Q4 Shadow LM Head + Fused Greedy Argmax.
//
// Strictly address_space(1) global pointers (zero flat_* ops), zero raw arch
// #ifdefs, zero raw sdot4 intrinsics (uses hix2_kir::kir_dot4_i8), zero scratch,
// and DPP/permlanex16 wave reductions via hix2_kir_reduce.h.
//
// Each row's 128-element group is packed as 16 uint32_t words:
//   byte b of word w holds ((q[b+4] + 8) << 4) | (q[b] + 8), q in [-7, +7].

#include "hix2_arch_spec.h"
#include "hix2_common.h"
#include "hix2_fwht.h"
#include "hix2_hi2_v5.h"
#include "hix2_kir_math.h"
#include "hix2_kir_mma.h"
#include "hix2_kir_reduce.h"
#include "qwen4/hix2_qwen4_abi.h"

namespace hix2_kir {

static_assert(kTargetArch.wave_size == 32, "hix2_kir_q4_lm.h requires Wave32 targets");

typedef uint32_t q4_lm_u32x2 __attribute__((ext_vector_type(2)));

// Shared implementation for draft-only Q4 shadow LM head + fused greedy argmax.
// H8K=false: H <= 4096 (4 KiB LDS, caches rotated activations in regs[4][4]).
// H8K=true : H <= 8192 (8 KiB LDS, recomputes optional Rademacher+FWHT-128 in pass 2).
template <bool H8K>
__device__ __forceinline__ void q4_lm_argmax_part_impl(const Hix2Qwen4MtpQ4LmArgmaxArgs& args) {
    constexpr uint32_t kMaxH = H8K ? 8192u : 4096u;
    constexpr uint32_t kSmemU32 = H8K ? 2048u : 1024u;
    const uint32_t H = args.hidden_size;
    if (H == 0u || H > kMaxH || (H & 127u) != 0u || args.vocab_local == 0u) return;

    __shared__ uint32_t s_x_u32[kSmemU32];
    __shared__ float s_am[8];
    __shared__ float s_val[8];
    __shared__ uint32_t s_idx[8];

    const uint32_t cta = static_cast<uint32_t>(blockIdx.x);
    const uint32_t grid_x = static_cast<uint32_t>(gridDim.x);
    const uint32_t tid = static_cast<uint32_t>(threadIdx.x);
    const uint32_t wave = tid >> 5;
    const uint32_t lane = tid & 31u;

    const uint32_t tiles = H >> 7;
    G_CPTR(uint16_t) x_ptr = reinterpret_cast<G_CPTR(uint16_t)>(args.x_va);

    auto load_tile = [&](uint32_t t, float (&r)[4]) {
        const uint32_t base_c = t * 128u + lane * 4u;
        const uint2 xv = *reinterpret_cast<G_CPTR(uint2)>(x_ptr + base_c);
        hix2_unpack_h2_word(xv.x, r[0], r[1]);
        hix2_unpack_h2_word(xv.y, r[2], r[3]);
        if (args.rot_in == 128u) {
            #pragma unroll
            for (int i = 0; i < 4; ++i) {
                r[i] *= hix2_rademacher_sign(args.seed, args.col_off + base_c + static_cast<uint32_t>(i));
            }
            hix2_fwht128_wave32_regs(r, lane);
        }
    };

    // 1. Optional Rademacher + FWHT-128 + per-token sym int8 quant into s_x_u32.
    float am = 0.0f;
    float regs[4][4];
    for (uint32_t slot = 0u; slot < (H8K ? 8u : 4u); ++slot) {
        const uint32_t t = slot * 8u + wave;
        if (t < tiles) {
            if constexpr (H8K) {
                float r[4];
                load_tile(t, r);
                #pragma unroll
                for (int i = 0; i < 4; ++i) am = fmaxf(am, fabsf(r[i]));
            } else {
                load_tile(t, regs[slot]);
                #pragma unroll
                for (int i = 0; i < 4; ++i) am = fmaxf(am, fabsf(regs[slot][i]));
            }
        }
    }
    am = wave_max_f32<true>(am);
    if (lane == 0u) s_am[wave] = am;
    __syncthreads();

    float tok_am = s_am[0];
    #pragma unroll
    for (int i = 1; i < 8; ++i) tok_am = fmaxf(tok_am, s_am[i]);
    const float inv = (tok_am > 0.0f) ? (127.0f / tok_am) : 0.0f;
    const float x_sc = tok_am * (1.0f / 127.0f);

    for (uint32_t slot = 0u; slot < (H8K ? 8u : 4u); ++slot) {
        const uint32_t t = slot * 8u + wave;
        if (t < tiles) {
            if constexpr (H8K) {
                float r[4];
                load_tile(t, r);
                s_x_u32[t * 32u + lane] = hix2_pack_i8x4_from_f(r[0], r[1], r[2], r[3], inv);
            } else {
                s_x_u32[t * 32u + lane] = hix2_pack_i8x4_from_f(
                    regs[slot][0], regs[slot][1], regs[slot][2], regs[slot][3], inv);
            }
        }
    }
    __syncthreads();

    // 2. Fused Q4 GEMV + Wave32 argmax across vocab_local.
    constexpr uint32_t cb0 = 0xFBFAF9F8u; // [-8, -7, -6, -5]
    constexpr uint32_t cb1 = 0xFFFEFDFCu; // [-4, -3, -2, -1]
    constexpr uint32_t cb2 = 0x03020100u; // [ 0,  1,  2,  3]
    constexpr uint32_t cb3 = 0x07060504u; // [ 4,  5,  6,  7]

    const uint32_t k_u2 = H >> 4;
    const uint32_t n_groups = H >> 7;
    G_CPTR(uint2) w_base = reinterpret_cast<G_CPTR(uint2)>(args.w_q4_va);
    G_CPTR(uint16_t) sc_base = reinterpret_cast<G_CPTR(uint16_t)>(args.w_scale_va);

    const uint32_t global_wave = cta * 8u + wave;
    const uint32_t total_waves = grid_x * 8u;
    float best_val = -1.0e30f;
    uint32_t best_idx = 0xFFFFFFFFu;

    for (uint32_t row = global_wave; row < args.vocab_local; row += total_waves) {
        G_CPTR(uint2) w_row = w_base + static_cast<uint64_t>(row) * k_u2;
        G_CPTR(uint16_t) sc_row = sc_base + static_cast<uint64_t>(row) * n_groups;
        const uint32_t sc_lo = (lane < n_groups) ? static_cast<uint32_t>(sc_row[lane]) : 0u;
        const uint32_t sc_hi = (H8K && (lane + 32u) < n_groups) ? static_cast<uint32_t>(sc_row[lane + 32u]) : 0u;
        auto shfl_scale = [&](uint32_t grp) -> float {
            const uint32_t src = (H8K && grp >= 32u) ? sc_hi : sc_lo;
            const uint16_t g_bits = static_cast<uint16_t>(__shfl(static_cast<int>(src), static_cast<int>(grp & 31u), 32));
            return f16_bits_to_f32(g_bits);
        };
        float row_acc = 0.0f;
        #pragma nounroll
        for (uint32_t k_base = 0u; k_base < k_u2; k_base += 64u) {
            const uint32_t idx0 = k_base + lane;
            const uint32_t idx1 = k_base + 32u + lane;
            if (idx1 < k_u2) {
                const q4_lm_u32x2 wv0 = __builtin_nontemporal_load(reinterpret_cast<G_CPTR(q4_lm_u32x2)>(w_row + idx0));
                const q4_lm_u32x2 wv1 = __builtin_nontemporal_load(reinterpret_cast<G_CPTR(q4_lm_u32x2)>(w_row + idx1));
                {
                    const uint4 xv = *reinterpret_cast<const uint4*>(&s_x_u32[idx0 * 4u]);
                    uint32_t q0, q1, q2, q3;
                    hix2_v5_unpack_i4_2(wv0[0], cb0, cb1, cb2, cb3, q0, q1);
                    hix2_v5_unpack_i4_2(wv0[1], cb0, cb1, cb2, cb3, q2, q3);
                    int32_t d = kir_dot4_i8(q0, xv.x, 0);
                    d = kir_dot4_i8(q1, xv.y, d);
                    d = kir_dot4_i8(q2, xv.z, d);
                    d = kir_dot4_i8(q3, xv.w, d);
                    row_acc += static_cast<float>(d) * shfl_scale(idx0 >> 3);
                }
                {
                    const uint4 xv = *reinterpret_cast<const uint4*>(&s_x_u32[idx1 * 4u]);
                    uint32_t q0, q1, q2, q3;
                    hix2_v5_unpack_i4_2(wv1[0], cb0, cb1, cb2, cb3, q0, q1);
                    hix2_v5_unpack_i4_2(wv1[1], cb0, cb1, cb2, cb3, q2, q3);
                    int32_t d = kir_dot4_i8(q0, xv.x, 0);
                    d = kir_dot4_i8(q1, xv.y, d);
                    d = kir_dot4_i8(q2, xv.z, d);
                    d = kir_dot4_i8(q3, xv.w, d);
                    row_acc += static_cast<float>(d) * shfl_scale(idx1 >> 3);
                }
            } else if (idx0 < k_u2) {
                const q4_lm_u32x2 wv = __builtin_nontemporal_load(reinterpret_cast<G_CPTR(q4_lm_u32x2)>(w_row + idx0));
                const uint4 xv = *reinterpret_cast<const uint4*>(&s_x_u32[idx0 * 4u]);
                uint32_t q0, q1, q2, q3;
                hix2_v5_unpack_i4_2(wv[0], cb0, cb1, cb2, cb3, q0, q1);
                hix2_v5_unpack_i4_2(wv[1], cb0, cb1, cb2, cb3, q2, q3);
                int32_t d = kir_dot4_i8(q0, xv.x, 0);
                d = kir_dot4_i8(q1, xv.y, d);
                d = kir_dot4_i8(q2, xv.z, d);
                d = kir_dot4_i8(q3, xv.w, d);
                row_acc += static_cast<float>(d) * shfl_scale(idx0 >> 3);
            }
        }
        float logit = wave_sum_f32<true>(row_acc) * x_sc;
        if (isnan(logit)) logit = -1.0e30f;
        if (lane == 0u) {
            if (logit > best_val || (logit == best_val && row < best_idx)) {
                best_val = logit;
                best_idx = row;
            }
        }
    }

    if (lane == 0u) {
        s_val[wave] = best_val;
        s_idx[wave] = best_idx;
    }
    __syncthreads();

    if (tid == 0u) {
        float c_val = s_val[0];
        uint32_t c_idx = s_idx[0];
        for (uint32_t w = 1u; w < 8u; ++w) {
            if (s_val[w] > c_val || (s_val[w] == c_val && s_idx[w] < c_idx)) {
                c_val = s_val[w];
                c_idx = s_idx[w];
            }
        }
        reinterpret_cast<G_PTR(float)>(args.part_val_va)[cta] = c_val;
        reinterpret_cast<G_PTR(uint32_t)>(args.part_idx_va)[cta] = c_idx;
    }
}

} // namespace hix2_kir
