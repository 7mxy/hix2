#pragma once
// HIX2-KIR split-K FlashAttention online-softmax reduction primitive (D=256, 8<=S<=64).

#include "hix2_common.h"
#include "hix2_kir_reduce.h"

namespace hix2_kir {

__device__ __forceinline__ void kir_attn_split_reduce_d256_s64(
    uint32_t S,
    uint32_t tid,
    G_CPTR(float) ml_base,
    G_CPTR(float) acc_base,
    uint64_t gate_row_va,
    uint64_t out_row_va) {
    __shared__ float s_w[64];
    __shared__ f32x4 s_acc[64];
    __shared__ float s_tot_l;
    if (tid < 32u) {
        const uint32_t sp0 = tid;
        const uint32_t sp1 = tid + 32u;
        const float m0 = (sp0 < S) ? ml_base[sp0 * 2u] : -1.0e30f;
        const float l0 = (sp0 < S) ? ml_base[sp0 * 2u + 1u] : 0.0f;
        const float m1 = (sp1 < S) ? ml_base[sp1 * 2u] : -1.0e30f;
        const float l1 = (sp1 < S) ? ml_base[sp1 * 2u + 1u] : 0.0f;
        const float mv0 = (l0 > 0.0f) ? m0 : -1.0e30f;
        const float mv1 = (l1 > 0.0f) ? m1 : -1.0e30f;
        const float g_m = wave_max_f32(fmaxf(mv0, mv1));
        const float w0 = (l0 > 0.0f) ? hw_exp2_f32((m0 - g_m) * HIX2_LOG2E) : 0.0f;
        const float w1 = (l1 > 0.0f) ? hw_exp2_f32((m1 - g_m) * HIX2_LOG2E) : 0.0f;
        const float tot_l = wave_sum_f32(w0 * l0 + w1 * l1);
        const float inv_l = (tot_l > 0.0f) ? __builtin_amdgcn_rcpf(tot_l) : 0.0f;
        if (sp0 < S) s_w[sp0] = w0 * inv_l;
        if (sp1 < S) s_w[sp1] = w1 * inv_l;
        if (tid == 0u) s_tot_l = tot_l;
    }
    __syncthreads();

    const uint32_t half = tid >> 6;
    const uint32_t d4 = tid & 63u;
    if (s_tot_l <= 0.0f) {
        if (half == 0u) {
            reinterpret_cast<G_PTR(uint2)>(out_row_va)[d4] = make_uint2(0u, 0u);
        }
        return;
    }

    G_CPTR(f32x4) pacc4 = reinterpret_cast<G_CPTR(f32x4)>(acc_base) + d4;
    float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
    uint32_t sp = half;
    for (; sp + 6u < S; sp += 8u) {
        const float w0 = s_w[sp];
        const float w1 = s_w[sp + 2u];
        const float w2 = s_w[sp + 4u];
        const float w3 = s_w[sp + 6u];
        const f32x4 v0 = pacc4[static_cast<uint64_t>(sp) * 64u];
        const f32x4 v1 = pacc4[static_cast<uint64_t>(sp + 2u) * 64u];
        const f32x4 v2 = pacc4[static_cast<uint64_t>(sp + 4u) * 64u];
        const f32x4 v3 = pacc4[static_cast<uint64_t>(sp + 6u) * 64u];
        a0 = fmaf(w0, v0.x, a0); a1 = fmaf(w0, v0.y, a1); a2 = fmaf(w0, v0.z, a2); a3 = fmaf(w0, v0.w, a3);
        a0 = fmaf(w1, v1.x, a0); a1 = fmaf(w1, v1.y, a1); a2 = fmaf(w1, v1.z, a2); a3 = fmaf(w1, v1.w, a3);
        a0 = fmaf(w2, v2.x, a0); a1 = fmaf(w2, v2.y, a1); a2 = fmaf(w2, v2.z, a2); a3 = fmaf(w2, v2.w, a3);
        a0 = fmaf(w3, v3.x, a0); a1 = fmaf(w3, v3.y, a1); a2 = fmaf(w3, v3.z, a2); a3 = fmaf(w3, v3.w, a3);
    }
    for (; sp < S; sp += 2u) {
        const float w = s_w[sp];
        if (w != 0.0f) {
            const f32x4 v = pacc4[static_cast<uint64_t>(sp) * 64u];
            a0 = fmaf(w, v.x, a0); a1 = fmaf(w, v.y, a1); a2 = fmaf(w, v.z, a2); a3 = fmaf(w, v.w, a3);
        }
    }
    if (half != 0u) {
        s_acc[d4] = f32x4{a0, a1, a2, a3};
    }
    __syncthreads();
    if (half == 0u) {
        const f32x4 o = s_acc[d4];
        a0 += o.x; a1 += o.y; a2 += o.z; a3 += o.w;
        const uint2 g_u2 = reinterpret_cast<G_CPTR(uint2)>(gate_row_va)[d4];
        const float g0 = hix2_h_bits2f(static_cast<uint16_t>(g_u2.x & 0xFFFFu));
        const float g1 = hix2_h_bits2f(static_cast<uint16_t>(g_u2.x >> 16));
        const float g2 = hix2_h_bits2f(static_cast<uint16_t>(g_u2.y & 0xFFFFu));
        const float g3 = hix2_h_bits2f(static_cast<uint16_t>(g_u2.y >> 16));
        const float sig0 = __builtin_amdgcn_rcpf(1.0f + expf(-g0));
        const float sig1 = __builtin_amdgcn_rcpf(1.0f + expf(-g1));
        const float sig2 = __builtin_amdgcn_rcpf(1.0f + expf(-g2));
        const float sig3 = __builtin_amdgcn_rcpf(1.0f + expf(-g3));
        const uint32_t o0 = static_cast<uint32_t>(hix2_f2h_bits(a0 * sig0));
        const uint32_t o1 = static_cast<uint32_t>(hix2_f2h_bits(a1 * sig1));
        const uint32_t o2 = static_cast<uint32_t>(hix2_f2h_bits(a2 * sig2));
        const uint32_t o3 = static_cast<uint32_t>(hix2_f2h_bits(a3 * sig3));
        reinterpret_cast<G_PTR(uint2)>(out_row_va)[d4] = make_uint2(o0 | (o1 << 16), o2 | (o3 << 16));
    }
}

}  // namespace hix2_kir
