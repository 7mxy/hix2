// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the hix2 project
//
// HIX2-KIR-METAL: Reusable pure-FP32 signed-char8 W8A16 dot-product and
// routed MoE gate+up+SwiGLU Wave32 primitives for MTP layers on Apple Silicon.
// Preserves full FP32 multiply-accumulate precision (zero FP16 partial rounding).
#pragma once

#include <metal_stdlib>
using namespace metal;

namespace hix2_metal {

static inline float4 kir_metal_mtp_dot_w8_s8_f4(
    uint4 wv,
    half4 x0,
    half4 x1,
    half4 x2,
    half4 x3,
    float4 acc) {
    acc = fma(float4(x0), float4(as_type<char4>(wv.x ^ 0x80808080u)), acc);
    acc = fma(float4(x1), float4(as_type<char4>(wv.y ^ 0x80808080u)), acc);
    acc = fma(float4(x2), float4(as_type<char4>(wv.z ^ 0x80808080u)), acc);
    acc = fma(float4(x3), float4(as_type<char4>(wv.w ^ 0x80808080u)), acc);
    return acc;
}

static inline void kir_metal_mtp_moe_gate_up_swiglu_w8_r2w4(
    uint64_t x_va,
    uint64_t w13_u8_va,
    uint64_t w13_scale_va,
    uint64_t router_ids_va,
    uint64_t out_va,
    uint32_t m_tokens,
    uint32_t top_k,
    uint32_t hidden_size,
    uint32_t inter_size,
    uint3 bg,
    uint tid) {
    const uint pair = bg.y;
    if (pair >= m_tokens * top_k) return;
    const uint wave = tid >> 5;
    const uint lane = tid & 31u;
    const uint row0 = bg.x * 8u + wave * 2u;
    if (row0 >= inter_size) return;

    const bool has_r1 = (row0 + 1u < inter_size);
    const uint tok = pair / top_k;
    const uint eid = reinterpret_cast<const device uint32_t*>(router_ids_va)[pair];
    const uint64_t H = hidden_size;
    const uint64_t inter = inter_size;
    const device uint16_t* x_row = reinterpret_cast<const device uint16_t*>(x_va) + uint64_t(tok) * H;
    const device uint8_t* wbase = reinterpret_cast<const device uint8_t*>(w13_u8_va) + uint64_t(eid) * (2ull * inter) * H;
    const bool vec_ok = ((hidden_size & 15u) == 0u) &&
        (((x_va | uint64_t(wbase)) & 15ull) == 0ull);
    float sg0 = 0.0f, su0 = 0.0f, sg1 = 0.0f, su1 = 0.0f;
    if (vec_ok) {
        const device uint4* x4 = reinterpret_cast<const device uint4*>(x_row);
        const device uint4* wg0 = reinterpret_cast<const device uint4*>(wbase + uint64_t(row0) * H);
        const device uint4* wu0 = reinterpret_cast<const device uint4*>(wbase + uint64_t(inter + row0) * H);
        const device uint4* wg1 = has_r1 ? reinterpret_cast<const device uint4*>(wbase + uint64_t(row0 + 1u) * H) : wg0;
        const device uint4* wu1 = has_r1 ? reinterpret_cast<const device uint4*>(wbase + uint64_t(inter + row0 + 1u) * H) : wu0;
        float4 ag0 = float4(0.0f), au0 = float4(0.0f), ag1 = float4(0.0f), au1 = float4(0.0f);
        const uint n_v4_w = hidden_size >> 4;
        for (uint kw = lane; kw < n_v4_w; kw += 32u) {
            const uint4 xa = x4[kw * 2u + 0u];
            const uint4 xb = x4[kw * 2u + 1u];
            const half4 x0 = as_type<half4>(xa.xy), x1 = as_type<half4>(xa.zw);
            const half4 x2 = as_type<half4>(xb.xy), x3 = as_type<half4>(xb.zw);
            ag0 = kir_metal_mtp_dot_w8_s8_f4(wg0[kw], x0, x1, x2, x3, ag0);
            au0 = kir_metal_mtp_dot_w8_s8_f4(wu0[kw], x0, x1, x2, x3, au0);
            if (has_r1) {
                ag1 = kir_metal_mtp_dot_w8_s8_f4(wg1[kw], x0, x1, x2, x3, ag1);
                au1 = kir_metal_mtp_dot_w8_s8_f4(wu1[kw], x0, x1, x2, x3, au1);
            }
        }
        sg0 = simd_sum((ag0.x + ag0.y) + (ag0.z + ag0.w));
        su0 = simd_sum((au0.x + au0.y) + (au0.z + au0.w));
        if (has_r1) {
            sg1 = simd_sum((ag1.x + ag1.y) + (ag1.z + ag1.w));
            su1 = simd_sum((au1.x + au1.y) + (au1.z + au1.w));
        }
    } else {
        for (uint k = lane; k < hidden_size; k += 32u) {
            const float xv = float(as_type<half>(x_row[k]));
            sg0 = fma(xv, float(int(wbase[uint64_t(row0) * H + k]) - 128), sg0);
            su0 = fma(xv, float(int(wbase[uint64_t(inter + row0) * H + k]) - 128), su0);
            if (has_r1) {
                sg1 = fma(xv, float(int(wbase[uint64_t(row0 + 1u) * H + k]) - 128), sg1);
                su1 = fma(xv, float(int(wbase[uint64_t(inter + row0 + 1u) * H + k]) - 128), su1);
            }
        }
        sg0 = simd_sum(sg0);
        su0 = simd_sum(su0);
        if (has_r1) {
            sg1 = simd_sum(sg1);
            su1 = simd_sum(su1);
        }
    }
    if (lane == 0u) {
        const device float* sc_base = reinterpret_cast<const device float*>(w13_scale_va) + uint64_t(eid) * (2ull * inter);
        device uint16_t* outp = reinterpret_cast<device uint16_t*>(out_va) + uint64_t(pair) * inter;
        const float g0 = sg0 * sc_base[row0];
        const float u0 = su0 * sc_base[inter + row0];
        outp[row0] = as_type<uint16_t>(half((g0 / (1.0f + exp2(-g0 * 1.4426950408889634f))) * u0));
        if (has_r1) {
            const float g1 = sg1 * sc_base[row0 + 1u];
            const float u1 = su1 * sc_base[inter + row0 + 1u];
            outp[row0 + 1u] = as_type<uint16_t>(half((g1 / (1.0f + exp2(-g1 * 1.4426950408889634f))) * u1));
        }
    }
}

} // namespace hix2_metal
