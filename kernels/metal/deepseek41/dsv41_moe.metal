// HIX2-KIR-METAL: DeepSeek-V4.1 MoE Router (sqrtsoftplus + noaux_tc), Clamped SwiGLU, Accum, and BF16 Dense LM Head
#include "../common/hix2_metal_common.h"

#if defined(__METAL_VERSION__) && (__METAL_VERSION__ >= 400) && defined(__HAVE_TENSOR__)
#include <metal_tensor>
#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>
using namespace mpp::tensor_ops;
#define HIX2_DS41_MOE_HAS_NAX 1
#else
#define HIX2_DS41_MOE_HAS_NAX 0
#endif

static inline float ds41_softplus(float x) {
    if (x > 20.0f) return x;
    if (x < -12.0f) return exp(x);
    return log(1.0f + exp(x));
}

// Grid: (m_tokens, 1, 1), Block: (256, 1, 1) (8 SIMDgroups)
kernel void hix2_ds41_router(
    constant Hix2Ds41RouterArgs& a [[buffer(0)]],
    uint3 gid [[threadgroup_position_in_grid]],
    uint3 lid [[thread_position_in_threadgroup]]) {
    const uint32_t m = gid.x;
    if (m >= a.m_tokens || a.n_experts > 512u) return;
    const uint32_t tid = lid.x;
    const uint32_t wave = tid >> 5;
    const uint32_t lane = tid & 31u;

    device const uint16_t* x = reinterpret_cast<device const uint16_t*>(a.x_va) + uint64_t(m) * a.hidden;
    device const uint16_t* gw = reinterpret_cast<device const uint16_t*>(a.gate_w_va);
    device const float* bias = reinterpret_cast<device const float*>(a.gate_bias_va);

    threadgroup float s_score[512];
    threadgroup float s_choice[512];
    threadgroup float s_val[8];
    threadgroup uint32_t s_idx[8];

    // Each wave computes 1 expert per step across 32 lanes
    for (uint32_t e = wave; e < a.n_experts; e += 8u) {
        device const uint16_t* wr = gw + uint64_t(e) * a.hidden;
        float dot = 0.0f;
        for (uint32_t k = lane; k < a.hidden; k += 32u) {
            const float wv = (a.w_is_bf16 != 0u) ? hix2_bf16_bits2f(wr[k]) : hix2_h_bits2f(wr[k]);
            dot = fma(hix2_h_bits2f(x[k]), wv, dot);
        }
        dot = simd_sum(dot);
        if (lane == 0u) {
            const float sc = (a.scoring_sqrtsoftplus != 0u)
                ? sqrt(fmax(ds41_softplus(dot), 1.0e-30f))
                : (1.0f / (1.0f + exp(-dot)));
            s_score[e] = sc;
            const float bv = (bias != nullptr) ? bias[e] : 0.0f;
            s_choice[e] = sc + bv;
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    device int32_t* out_eids = reinterpret_cast<device int32_t*>(a.out_eids_va) + uint64_t(m) * a.top_k;
    device float* out_w = reinterpret_cast<device float*>(a.out_weights_va) + uint64_t(m) * a.top_k;

    float sel_sum = 0.0f;
    for (uint32_t slot = 0u; slot < a.top_k; ++slot) {
        float bv = -INFINITY;
        uint32_t bi = 0xFFFFFFFFu;
        for (uint32_t e = tid; e < a.n_experts; e += 256u) {
            const float cv = s_choice[e];
            if (cv > bv || (cv == bv && e < bi)) {
                bv = cv;
                bi = e;
            }
        }
        hix2_block_argmax_256(bv, bi, tid, s_val, s_idx);
        const uint32_t best = s_idx[0];
        if (tid == 0u) {
            const float w = s_score[best];
            out_eids[slot] = int32_t(best);
            out_w[slot] = w;
            sel_sum += w;
            s_choice[best] = -INFINITY;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    if (tid == 0u) {
        const float mul = (a.norm_topk_prob != 0u && sel_sum > 0.0f)
            ? (a.routed_scaling_factor / sel_sum)
            : a.routed_scaling_factor;
        for (uint32_t slot = 0u; slot < a.top_k; ++slot) {
            out_w[slot] *= mul;
        }
    }
}

// High-occupancy parallel MoE Router:
//   p1: Grid (ceil(n_experts/8), m_tokens, 1), Block (256, 1, 1) -> 1 wave per expert with uint4 loads
//   p2: Grid (m_tokens, 1, 1), Block (256, 1, 1) -> fast top-k selection + normalization
kernel void hix2_ds41_router_p1(
    constant Hix2Ds41RouterSplitArgs& a [[buffer(0)]],
    uint3 gid [[threadgroup_position_in_grid]],
    uint3 lid [[thread_position_in_threadgroup]]) {
    const uint32_t m = gid.y;
    const uint32_t wave = lid.x >> 5;
    const uint32_t lane = lid.x & 31u;
    const uint32_t e = gid.x * 8u + wave;
    if (m >= a.m_tokens || e >= a.n_experts) return;

    device const uint16_t* x = reinterpret_cast<device const uint16_t*>(a.x_va) + uint64_t(m) * a.hidden;
    device const uint16_t* wr = reinterpret_cast<device const uint16_t*>(a.gate_w_va) + uint64_t(e) * a.hidden;
    float dot = 0.0f;
    const uint32_t k_vec = a.hidden & ~7u;
    for (uint32_t k = lane * 8u; k < k_vec; k += 256u) {
        const uint4 x4 = *reinterpret_cast<device const uint4*>(x + k);
        const uint4 w4 = *reinterpret_cast<device const uint4*>(wr + k);
        const uint32_t xp[4] = { x4.x, x4.y, x4.z, x4.w };
        const uint32_t wp[4] = { w4.x, w4.y, w4.z, w4.w };
        #pragma unroll
        for (uint32_t j = 0u; j < 4u; ++j) {
            const half2 hx = as_type<half2>(xp[j]);
            if (a.w_is_bf16 != 0u) {
                const uint32_t wu = wp[j];
                dot = fma(float(hx.x), hix2_bf16_bits2f(static_cast<uint16_t>(wu & 0xFFFFu)), dot);
                dot = fma(float(hx.y), hix2_bf16_bits2f(static_cast<uint16_t>(wu >> 16)), dot);
            } else {
                const half2 hw = as_type<half2>(wp[j]);
                dot = fma(float(hx.x), float(hw.x), dot);
                dot = fma(float(hx.y), float(hw.y), dot);
            }
        }
    }
    for (uint32_t k = k_vec + lane; k < a.hidden; k += 32u) {
        const float wv = (a.w_is_bf16 != 0u) ? hix2_bf16_bits2f(wr[k]) : hix2_h_bits2f(wr[k]);
        dot = fma(hix2_h_bits2f(x[k]), wv, dot);
    }
    dot = simd_sum(dot);
    if (lane == 0u) {
        const float sc = (a.scoring_sqrtsoftplus != 0u)
            ? sqrt(fmax(ds41_softplus(dot), 1.0e-30f))
            : (1.0f / (1.0f + exp(-dot)));
        device const float* bias = reinterpret_cast<device const float*>(a.gate_bias_va);
        const float bv = (bias != nullptr) ? bias[e] : 0.0f;
        const uint64_t idx = uint64_t(m) * a.n_experts + e;
        reinterpret_cast<device float*>(a.scores_va)[idx] = sc;
        reinterpret_cast<device float*>(a.choices_va)[idx] = sc + bv;
    }
}

// Register-resident top-k selector for n_experts <= 512 (2 experts/thread):
// Uses double-buffered s_val[2][8]/s_idx[2][8] (128B TG mem) + 1 barrier per slot
// (25 -> 8 barriers for top_k=8) with exact lower-index tie-breaking.
static inline void ds41_router_topk_reg_step(
    thread float& c0,
    thread float& c1,
    uint32_t e0,
    uint32_t e1,
    uint32_t n_experts,
    uint32_t tid,
    uint32_t slot,
    threadgroup float s_val[2][8],
    threadgroup uint32_t s_idx[2][8],
    thread uint32_t& best_out) {
    const uint32_t wave = tid >> 5;
    const uint32_t lane = tid & 31u;
    float bv = -INFINITY;
    uint32_t bi = 0xFFFFFFFFu;
    if (e0 < n_experts) {
        bv = c0;
        bi = e0;
    }
    if (e1 < n_experts && c1 > bv) {
        bv = c1;
        bi = e1;
    }
    hix2_wave_argmax_32(bv, bi);
    const uint32_t buf = slot & 1u;
    if (lane == 0u) {
        s_val[buf][wave] = bv;
        s_idx[buf][wave] = bi;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    float gv = s_val[buf][0];
    uint32_t gi = s_idx[buf][0];
    #pragma unroll
    for (uint32_t w = 1u; w < 8u; ++w) {
        const float wv = s_val[buf][w];
        const uint32_t wi = s_idx[buf][w];
        if (wv > gv || (wv == gv && wi < gi)) {
            gv = wv;
            gi = wi;
        }
    }
    if (e0 == gi) c0 = -INFINITY;
    if (e1 == gi) c1 = -INFINITY;
    best_out = gi;
}

kernel void hix2_ds41_router_p2(
    constant Hix2Ds41RouterSplitArgs& a [[buffer(0)]],
    uint3 gid [[threadgroup_position_in_grid]],
    uint3 lid [[thread_position_in_threadgroup]]) {
    const uint32_t m = gid.x;
    if (m >= a.m_tokens || a.n_experts > 512u) return;
    const uint32_t tid = lid.x;
    const uint32_t e0 = tid;
    const uint32_t e1 = tid + 256u;

    device const float* sc_row = reinterpret_cast<device const float*>(a.scores_va) + uint64_t(m) * a.n_experts;
    device const float* ch_row = reinterpret_cast<device const float*>(a.choices_va) + uint64_t(m) * a.n_experts;
    device int32_t* out_eids = reinterpret_cast<device int32_t*>(a.out_eids_va) + uint64_t(m) * a.top_k;
    device float* out_w = reinterpret_cast<device float*>(a.out_weights_va) + uint64_t(m) * a.top_k;

    float c0 = (e0 < a.n_experts) ? ch_row[e0] : -INFINITY;
    float c1 = (e1 < a.n_experts) ? ch_row[e1] : -INFINITY;
    threadgroup float s_val[2][8];
    threadgroup uint32_t s_idx[2][8];

    float sel_sum = 0.0f;
    for (uint32_t slot = 0u; slot < a.top_k; ++slot) {
        uint32_t best = 0xFFFFFFFFu;
        ds41_router_topk_reg_step(c0, c1, e0, e1, a.n_experts, tid, slot, s_val, s_idx, best);
        if (tid == 0u && best < a.n_experts) {
            const float w = sc_row[best];
            out_eids[slot] = int32_t(best);
            out_w[slot] = w;
            sel_sum += w;
        }
    }
    if (tid == 0u) {
        const float mul = (a.norm_topk_prob != 0u && sel_sum > 0.0f)
            ? (a.routed_scaling_factor / sel_sum)
            : a.routed_scaling_factor;
        for (uint32_t slot = 0u; slot < a.top_k; ++slot) {
            out_w[slot] *= mul;
        }
    }
}

#if HIX2_DS41_MOE_HAS_NAX
// Direct device NAX router Pass 1: X_f16[M, K] @ gate_w_bf16/f16[E, K]^T -> scores_va[M, E] (raw dots)
// Grid: (ceil(n_experts/64), ceil(m_tokens/64), 1), Block: (128, 1, 1)
kernel void hix2_ds41_router_pf_nax(
    constant Hix2Ds41RouterSplitArgs& a [[buffer(0)]],
    uint3 gid [[threadgroup_position_in_grid]],
    uint3 lid [[thread_position_in_threadgroup]]) {
    const uint32_t n0 = gid.x * 64u;
    const uint32_t m0 = gid.y * 64u;
    if (m0 >= a.m_tokens || n0 >= a.n_experts) return;
    const uint32_t tid = lid.x;

    device half* x16 = reinterpret_cast<device half*>(a.x_va);
    tensor<device half, dextents<int32_t, 2>, tensor_inline> tA(x16, dextents<int32_t, 2>(int(a.hidden), int(a.m_tokens)));
    constexpr auto desc = matmul2d_descriptor(
        64, 64, static_cast<int>(dynamic_extent), false, true, false,
        matmul2d_descriptor::mode::multiply);
    matmul2d<desc, execution_simdgroups<4>> op;
    auto mA = tA.slice(0, int(m0));

    threadgroup float s_c[64][64];
    tensor<threadgroup float, dextents<int32_t, 2>, tensor_inline> tS(&s_c[0][0], dextents<int32_t, 2>(64, 64));

    if (a.w_is_bf16 != 0u) {
        device bfloat* wbf = reinterpret_cast<device bfloat*>(a.gate_w_va);
        tensor<device bfloat, dextents<int32_t, 2>, tensor_inline> tB(wbf, dextents<int32_t, 2>(int(a.hidden), int(a.n_experts)));
        auto mB = tB.slice(0, int(n0));
        auto cT = op.get_destination_cooperative_tensor<decltype(mA), decltype(mB), float>();
        #pragma unroll
        for (uint16_t i = 0u; i < cT.get_capacity(); ++i) {
            if (cT.is_valid_element(i)) cT[i] = 0.0f;
        }
        op.run(mA, mB, cT);
        cT.store(tS);
    } else {
        device half* wh = reinterpret_cast<device half*>(a.gate_w_va);
        tensor<device half, dextents<int32_t, 2>, tensor_inline> tB(wh, dextents<int32_t, 2>(int(a.hidden), int(a.n_experts)));
        auto mB = tB.slice(0, int(n0));
        auto cT = op.get_destination_cooperative_tensor<decltype(mA), decltype(mB), float>();
        #pragma unroll
        for (uint16_t i = 0u; i < cT.get_capacity(); ++i) {
            if (cT.is_valid_element(i)) cT[i] = 0.0f;
        }
        op.run(mA, mB, cT);
        cT.store(tS);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    device float* sc_out = reinterpret_cast<device float*>(a.scores_va);
    for (uint32_t idx = tid; idx < 64u * 64u; idx += 128u) {
        const uint32_t mr = idx >> 6;
        const uint32_t nc = idx & 63u;
        const uint32_t gm = m0 + mr;
        const uint32_t gn = n0 + nc;
        if (gm < a.m_tokens && gn < a.n_experts) {
            sc_out[uint64_t(gm) * a.n_experts + gn] = s_c[mr][nc];
        }
    }
}
#endif

// Router Pass 2 from raw logits in scores_va: computes activation + bias + top-k in one TG per token.
// Grid: (m_tokens, 1, 1), Block: (256, 1, 1)
kernel void hix2_ds41_router_p2_raw(
    constant Hix2Ds41RouterSplitArgs& a [[buffer(0)]],
    uint3 gid [[threadgroup_position_in_grid]],
    uint3 lid [[thread_position_in_threadgroup]]) {
    const uint32_t m = gid.x;
    if (m >= a.m_tokens || a.n_experts > 512u) return;
    const uint32_t tid = lid.x;
    const uint32_t e0 = tid;
    const uint32_t e1 = tid + 256u;

    device const float* raw_row = reinterpret_cast<device const float*>(a.scores_va) + uint64_t(m) * a.n_experts;
    device const float* bias = reinterpret_cast<device const float*>(a.gate_bias_va);
    device int32_t* out_eids = reinterpret_cast<device int32_t*>(a.out_eids_va) + uint64_t(m) * a.top_k;
    device float* out_w = reinterpret_cast<device float*>(a.out_weights_va) + uint64_t(m) * a.top_k;

    float c0 = -INFINITY;
    float c1 = -INFINITY;
    if (e0 < a.n_experts) {
        const float dot = raw_row[e0];
        const float sc = (a.scoring_sqrtsoftplus != 0u)
            ? sqrt(fmax(ds41_softplus(dot), 1.0e-30f))
            : (1.0f / (1.0f + exp(-dot)));
        c0 = sc + ((bias != nullptr) ? bias[e0] : 0.0f);
    }
    if (e1 < a.n_experts) {
        const float dot = raw_row[e1];
        const float sc = (a.scoring_sqrtsoftplus != 0u)
            ? sqrt(fmax(ds41_softplus(dot), 1.0e-30f))
            : (1.0f / (1.0f + exp(-dot)));
        c1 = sc + ((bias != nullptr) ? bias[e1] : 0.0f);
    }
    threadgroup float s_val[2][8];
    threadgroup uint32_t s_idx[2][8];

    float sel_sum = 0.0f;
    for (uint32_t slot = 0u; slot < a.top_k; ++slot) {
        uint32_t best = 0xFFFFFFFFu;
        ds41_router_topk_reg_step(c0, c1, e0, e1, a.n_experts, tid, slot, s_val, s_idx, best);
        if (tid == 0u && best < a.n_experts) {
            const float dot = raw_row[best];
            const float w = (a.scoring_sqrtsoftplus != 0u)
                ? sqrt(fmax(ds41_softplus(dot), 1.0e-30f))
                : (1.0f / (1.0f + exp(-dot)));
            out_eids[slot] = int32_t(best);
            out_w[slot] = w;
            sel_sum += w;
        }
    }
    if (tid == 0u) {
        const float mul = (a.norm_topk_prob != 0u && sel_sum > 0.0f)
            ? (a.routed_scaling_factor / sel_sum)
            : a.routed_scaling_factor;
        for (uint32_t slot = 0u; slot < a.top_k; ++slot) {
            out_w[slot] *= mul;
        }
    }
}

kernel void hix2_ds41_clamped_swiglu(
    constant Hix2Ds41ClampedSwigluArgs& a [[buffer(0)]],
    uint3 gid [[threadgroup_position_in_grid]],
    uint3 lid [[thread_position_in_threadgroup]]) {
    const uint32_t idx = gid.x * 256u + lid.x;
    const uint32_t total = a.n_rows * a.inter_dim;
    if (idx >= total) return;
    const uint32_t r = idx / a.inter_dim;
    const uint32_t c = idx % a.inter_dim;
    const uint32_t in_st = (a.in_stride > 0u) ? a.in_stride : a.inter_dim;
    const uint32_t out_st = (a.out_stride > 0u) ? a.out_stride : a.inter_dim;

    float g = hix2_h_bits2f(reinterpret_cast<device const uint16_t*>(a.gate_va)[uint64_t(r) * in_st + c]);
    float u = hix2_h_bits2f(reinterpret_cast<device const uint16_t*>(a.up_va)[uint64_t(r) * in_st + c]);
    if (a.limit > 0.0f) {
        g = min(g, a.limit);
        u = clamp(u, -a.limit, a.limit);
    }
    reinterpret_cast<device uint16_t*>(a.out_va)[uint64_t(r) * out_st + c] = hix2_f2h_bits(hix2_silu_f32(g) * u);
}

kernel void hix2_ds41_moe_accum(
    constant Hix2Ds41MoeAccumArgs& a [[buffer(0)]],
    uint3 gid [[threadgroup_position_in_grid]],
    uint3 lid [[thread_position_in_threadgroup]]) {
    const uint32_t m = gid.x;
    const uint32_t d = gid.y * 256u + lid.x;
    if (m >= a.m_tokens || d >= a.hidden) return;
    device const uint16_t* routed = reinterpret_cast<device const uint16_t*>(a.routed_va);
    device const float* weights = reinterpret_cast<device const float*>(a.weights_va) + uint64_t(m) * a.top_k;
    float acc = 0.0f;
    for (uint32_t s = 0u; s < a.top_k; ++s) {
        const float w = weights[s];
        if (w == 0.0f) continue;
        const float v = hix2_h_bits2f(routed[uint64_t(m * a.top_k + s) * a.hidden + d]);
        acc = fma(w, v, acc);
    }
    if (a.has_shared != 0u && a.shared_va != 0ull) {
        acc += hix2_h_bits2f(reinterpret_cast<device const uint16_t*>(a.shared_va)[uint64_t(m) * a.hidden + d]);
    }
    reinterpret_cast<device uint16_t*>(a.out_va)[uint64_t(m) * a.hidden + d] = hix2_f2h_bits(acc);
}

// Vectorized uint4 (8x f16 per thread, 2048 elements/CTA) MoE output accumulator.
// Reduces grid count by 8x vs scalar moe_accum, broadcasts weights[0..top_k-1] via
// threadgroup memory, and uniformly skips zero-weight EP slots.
// Grid: (m_tokens, (hidden + 2047) / 2048, 1), Block: (256, 1, 1)
kernel void hix2_ds41_moe_accum_vec8(
    constant Hix2Ds41MoeAccumArgs& a [[buffer(0)]],
    uint3 gid [[threadgroup_position_in_grid]],
    uint3 lid [[thread_position_in_threadgroup]]) {
    const uint32_t m = gid.x;
    const uint32_t tid = lid.x;
    const uint32_t d0 = (gid.y * 256u + tid) * 8u;
    if (m >= a.m_tokens || a.top_k > 16u || (a.hidden & 7u) != 0u) return;

    device const float* weights = reinterpret_cast<device const float*>(a.weights_va) + uint64_t(m) * a.top_k;
    const bool vec_ok = ((a.routed_va | a.shared_va | a.out_va) & 15ull) == 0ull;
    if (!vec_ok) {
        device const uint16_t* routed = reinterpret_cast<device const uint16_t*>(a.routed_va);
        for (uint32_t i = 0u; i < 8u; ++i) {
            const uint32_t d = d0 + i;
            if (d >= a.hidden) break;
            float acc = 0.0f;
            for (uint32_t s = 0u; s < a.top_k; ++s) {
                const float w = weights[s];
                if (w != 0.0f) {
                    acc = fma(w, hix2_h_bits2f(routed[uint64_t(m * a.top_k + s) * a.hidden + d]), acc);
                }
            }
            if (a.has_shared != 0u && a.shared_va != 0ull) {
                acc += hix2_h_bits2f(reinterpret_cast<device const uint16_t*>(a.shared_va)[uint64_t(m) * a.hidden + d]);
            }
            reinterpret_cast<device uint16_t*>(a.out_va)[uint64_t(m) * a.hidden + d] = hix2_f2h_bits(acc);
        }
        return;
    }

    threadgroup float s_w[16];
    if (tid < a.top_k) s_w[tid] = weights[tid];
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (d0 >= a.hidden) return;
    device const uint16_t* routed = reinterpret_cast<device const uint16_t*>(a.routed_va);
    float4 acc_lo = float4(0.0f);
    float4 acc_hi = float4(0.0f);
    for (uint32_t s = 0u; s < a.top_k; ++s) {
        const float w = s_w[s];
        if (w == 0.0f) continue;
        const uint4 v4 = *reinterpret_cast<device const uint4*>(
            routed + uint64_t(m * a.top_k + s) * a.hidden + d0);
        acc_lo = fma(float4(w), float4(as_type<half4>(uint2(v4.x, v4.y))), acc_lo);
        acc_hi = fma(float4(w), float4(as_type<half4>(uint2(v4.z, v4.w))), acc_hi);
    }
    if (a.has_shared != 0u && a.shared_va != 0ull) {
        const uint4 sh4 = *reinterpret_cast<device const uint4*>(
            reinterpret_cast<device const uint16_t*>(a.shared_va) + uint64_t(m) * a.hidden + d0);
        acc_lo += float4(as_type<half4>(uint2(sh4.x, sh4.y)));
        acc_hi += float4(as_type<half4>(uint2(sh4.z, sh4.w)));
    }
    const uint2 o_lo = as_type<uint2>(half4(acc_lo));
    const uint2 o_hi = as_type<uint2>(half4(acc_hi));
    *reinterpret_cast<device uint4*>(
        reinterpret_cast<device uint16_t*>(a.out_va) + uint64_t(m) * a.hidden + d0) =
        uint4(o_lo.x, o_lo.y, o_hi.x, o_hi.y);
}

template <uint32_t M_LIM>
static inline void ds41_dense_bf16_gemv_batch_u4(
    constant Hix2Ds41Bf16GemvArgs& a,
    uint32_t n,
    uint32_t lane) {
    device const uint16_t* w = reinterpret_cast<device const uint16_t*>(a.w_va) + uint64_t(n) * a.k_cols;
    device const uint16_t* x_base = reinterpret_cast<device const uint16_t*>(a.x_va);
    float acc[M_LIM];
    #pragma unroll
    for (uint32_t m = 0u; m < M_LIM; ++m) acc[m] = 0.0f;

    for (uint32_t k = lane * 8u; k < a.k_cols; k += 256u) {
        const uint4 w4 = *reinterpret_cast<device const uint4*>(w + k);
        float4 w_lo, w_hi;
        if (a.w_is_bf16 != 0u) {
            w_lo = as_type<float4>(uint4((w4.x & 0xFFFFu) << 16, (w4.x >> 16) << 16, (w4.y & 0xFFFFu) << 16, (w4.y >> 16) << 16));
            w_hi = as_type<float4>(uint4((w4.z & 0xFFFFu) << 16, (w4.z >> 16) << 16, (w4.w & 0xFFFFu) << 16, (w4.w >> 16) << 16));
        } else {
            w_lo = float4(as_type<half4>(uint2(w4.x, w4.y)));
            w_hi = float4(as_type<half4>(uint2(w4.z, w4.w)));
        }
        #pragma unroll
        for (uint32_t m = 0u; m < M_LIM; ++m) {
            const uint4 x4 = *reinterpret_cast<device const uint4*>(x_base + uint64_t(m) * a.k_cols + k);
            const float4 x_lo = float4(as_type<half4>(uint2(x4.x, x4.y)));
            const float4 x_hi = float4(as_type<half4>(uint2(x4.z, x4.w)));
            acc[m] += dot(w_lo, x_lo) + dot(w_hi, x_hi);
        }
    }
    #pragma unroll
    for (uint32_t m = 0u; m < M_LIM; ++m) {
        const float s = simd_sum(acc[m]);
        if (lane == 0u) {
            const uint64_t o = uint64_t(m) * a.n_rows + n;
            if (a.out_f32 != 0u) reinterpret_cast<device float*>(a.out_va)[o] = s;
            else reinterpret_cast<device uint16_t*>(a.out_va)[o] = hix2_f2h_bits(s);
        }
    }
}

// Grid: (ceil(n_rows/4), (pad0 == 1 ? 1 : m_tokens), 1), Block: (128, 1, 1) -> 4 waves, 1 row per wave
// When a.pad0 == 1u and a.m_tokens <= 8u, reads each weight vector ONCE across all active m rows.
kernel void hix2_ds41_dense_bf16_gemv(
    constant Hix2Ds41Bf16GemvArgs& a [[buffer(0)]],
    uint3 gid [[threadgroup_position_in_grid]],
    uint3 lid [[thread_position_in_threadgroup]]) {
    const uint32_t tid = lid.x;
    const uint32_t wave = tid >> 5;
    const uint32_t lane = tid & 31u;
    const uint32_t n = gid.x * 4u + wave;

    if (a.pad0 == 1u && a.m_tokens >= 1u && a.m_tokens <= 8u && (a.k_cols & 7u) == 0u &&
        ((reinterpret_cast<uint64_t>(a.w_va) & 15ull) == 0ull) &&
        ((reinterpret_cast<uint64_t>(a.x_va) & 15ull) == 0ull)) {
        if (n >= a.n_rows) return;
        switch (a.m_tokens) {
            case 1u: ds41_dense_bf16_gemv_batch_u4<1u>(a, n, lane); break;
            case 2u: ds41_dense_bf16_gemv_batch_u4<2u>(a, n, lane); break;
            case 3u: ds41_dense_bf16_gemv_batch_u4<3u>(a, n, lane); break;
            case 4u: ds41_dense_bf16_gemv_batch_u4<4u>(a, n, lane); break;
            case 5u: ds41_dense_bf16_gemv_batch_u4<5u>(a, n, lane); break;
            case 6u: ds41_dense_bf16_gemv_batch_u4<6u>(a, n, lane); break;
            case 7u: ds41_dense_bf16_gemv_batch_u4<7u>(a, n, lane); break;
            default: ds41_dense_bf16_gemv_batch_u4<8u>(a, n, lane); break;
        }
        return;
    }

    if (n >= a.n_rows) return;
    device const uint16_t* w = reinterpret_cast<device const uint16_t*>(a.w_va) + uint64_t(n) * a.k_cols;

    if (a.pad0 == 1u && a.m_tokens <= 8u && (a.k_cols & 3u) == 0u) {
        const uint32_t m_lim = a.m_tokens;
        float acc[8] = { 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f };
        device const uint16_t* x_base = reinterpret_cast<device const uint16_t*>(a.x_va);
        for (uint32_t k = lane * 4u; k < a.k_cols; k += 128u) {
            const uint2 wp = *reinterpret_cast<device const uint2*>(w + k);
            const float w0 = (a.w_is_bf16 != 0u) ? hix2_bf16_bits2f(static_cast<uint16_t>(wp.x & 0xFFFFu)) : hix2_h_bits2f(static_cast<uint16_t>(wp.x & 0xFFFFu));
            const float w1 = (a.w_is_bf16 != 0u) ? hix2_bf16_bits2f(static_cast<uint16_t>(wp.x >> 16))      : hix2_h_bits2f(static_cast<uint16_t>(wp.x >> 16));
            const float w2 = (a.w_is_bf16 != 0u) ? hix2_bf16_bits2f(static_cast<uint16_t>(wp.y & 0xFFFFu)) : hix2_h_bits2f(static_cast<uint16_t>(wp.y & 0xFFFFu));
            const float w3 = (a.w_is_bf16 != 0u) ? hix2_bf16_bits2f(static_cast<uint16_t>(wp.y >> 16))      : hix2_h_bits2f(static_cast<uint16_t>(wp.y >> 16));
            for (uint32_t m = 0u; m < m_lim; ++m) {
                const uint2 xp = *reinterpret_cast<device const uint2*>(x_base + uint64_t(m) * a.k_cols + k);
                acc[m] = fma(hix2_h_bits2f(static_cast<uint16_t>(xp.x & 0xFFFFu)), w0, acc[m]);
                acc[m] = fma(hix2_h_bits2f(static_cast<uint16_t>(xp.x >> 16)),      w1, acc[m]);
                acc[m] = fma(hix2_h_bits2f(static_cast<uint16_t>(xp.y & 0xFFFFu)), w2, acc[m]);
                acc[m] = fma(hix2_h_bits2f(static_cast<uint16_t>(xp.y >> 16)),      w3, acc[m]);
            }
        }
        for (uint32_t m = 0u; m < m_lim; ++m) {
            const float s = simd_sum(acc[m]);
            if (lane == 0u) {
                const uint64_t o = uint64_t(m) * a.n_rows + n;
                if (a.out_f32 != 0u) reinterpret_cast<device float*>(a.out_va)[o] = s;
                else reinterpret_cast<device uint16_t*>(a.out_va)[o] = hix2_f2h_bits(s);
            }
        }
        return;
    }

    const uint32_t m = gid.y;
    if (m >= a.m_tokens) return;
    device const uint16_t* x = reinterpret_cast<device const uint16_t*>(a.x_va) + uint64_t(m) * a.k_cols;
    float acc = 0.0f;
    if ((a.k_cols & 7u) == 0u && ((reinterpret_cast<uint64_t>(x) & 15ull) == 0ull) && ((reinterpret_cast<uint64_t>(w) & 15ull) == 0ull)) {
        const uint32_t k8 = a.k_cols >> 3;
        device const uint4* x4 = reinterpret_cast<device const uint4*>(x);
        device const uint4* w4 = reinterpret_cast<device const uint4*>(w);
        for (uint32_t idx = lane; idx < k8; idx += 32u) {
            const uint4 xv = x4[idx];
            const uint4 wv = w4[idx];
            const half2 x0 = as_type<half2>(xv.x), x1 = as_type<half2>(xv.y);
            const half2 x2 = as_type<half2>(xv.z), x3 = as_type<half2>(xv.w);
            if (a.w_is_bf16 != 0u) {
                const float2 w0 = as_type<float2>(uint2(wv.x << 16, wv.x & 0xFFFF0000u));
                const float2 w1 = as_type<float2>(uint2(wv.y << 16, wv.y & 0xFFFF0000u));
                const float2 w2 = as_type<float2>(uint2(wv.z << 16, wv.z & 0xFFFF0000u));
                const float2 w3 = as_type<float2>(uint2(wv.w << 16, wv.w & 0xFFFF0000u));
                acc = fma(float(x0.x), w0.x, acc); acc = fma(float(x0.y), w0.y, acc);
                acc = fma(float(x1.x), w1.x, acc); acc = fma(float(x1.y), w1.y, acc);
                acc = fma(float(x2.x), w2.x, acc); acc = fma(float(x2.y), w2.y, acc);
                acc = fma(float(x3.x), w3.x, acc); acc = fma(float(x3.y), w3.y, acc);
            } else {
                const half2 w0 = as_type<half2>(wv.x), w1 = as_type<half2>(wv.y);
                const half2 w2 = as_type<half2>(wv.z), w3 = as_type<half2>(wv.w);
                acc = fma(float(x0.x), float(w0.x), acc); acc = fma(float(x0.y), float(w0.y), acc);
                acc = fma(float(x1.x), float(w1.x), acc); acc = fma(float(x1.y), float(w1.y), acc);
                acc = fma(float(x2.x), float(w2.x), acc); acc = fma(float(x2.y), float(w2.y), acc);
                acc = fma(float(x3.x), float(w3.x), acc); acc = fma(float(x3.y), float(w3.y), acc);
            }
        }
    } else {
        for (uint32_t k = lane * 4u; k < a.k_cols; k += 128u) {
            for (uint32_t j = 0u; j < 4u; ++j) {
                const float xv = hix2_h_bits2f(x[k + j]);
                const float wv = (a.w_is_bf16 != 0u) ? hix2_bf16_bits2f(w[k + j]) : hix2_h_bits2f(w[k + j]);
                acc = fma(xv, wv, acc);
            }
        }
    }
    acc = simd_sum(acc);
    if (lane == 0u) {
        const uint64_t o = uint64_t(m) * a.n_rows + n;
        if (a.out_f32 != 0u) reinterpret_cast<device float*>(a.out_va)[o] = acc;
        else reinterpret_cast<device uint16_t*>(a.out_va)[o] = hix2_f2h_bits(acc);
    }
}

// Grid: (ceil(n_rows/64), ceil(m_tokens/64), 1), Block: (128, 1, 1)
kernel void hix2_ds41_dense_bf16_gemm(
    constant Hix2Ds41Bf16GemvArgs& a [[buffer(0)]],
    uint3 gid [[threadgroup_position_in_grid]],
    uint3 lid [[thread_position_in_threadgroup]]) {
    constexpr uint32_t BM = 64u;
    constexpr uint32_t BN = 64u;
    const uint32_t m0 = gid.y * BM;
    const uint32_t n0 = gid.x * BN;
    if (m0 >= a.m_tokens || n0 >= a.n_rows) return;
    const uint32_t tid = lid.x;

    device const uint16_t* x16 = reinterpret_cast<device const uint16_t*>(a.x_va);
    device const uint16_t* w16 = reinterpret_cast<device const uint16_t*>(a.w_va);

#if HIX2_DS41_MOE_HAS_NAX
    constexpr uint32_t BK = 32u;
    threadgroup union {
        struct {
            half a[BM][BK];
            half b[BN][BK];
        } ab;
        float c[BM][BN];
    } s_mem;

    constexpr auto mm_desc = matmul2d_descriptor(
        int(BM), int(BN), int(BK), false, true, false,
        matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<mm_desc, execution_simdgroups<4>> op;
    tensor<threadgroup half, dextents<int32_t, 2>, tensor_inline> tA(&s_mem.ab.a[0][0], dextents<int32_t, 2>(int(BK), int(BM)));
    tensor<threadgroup half, dextents<int32_t, 2>, tensor_inline> tB(&s_mem.ab.b[0][0], dextents<int32_t, 2>(int(BK), int(BN)));
    tensor<threadgroup float, dextents<int32_t, 2>, tensor_inline> tC(&s_mem.c[0][0], dextents<int32_t, 2>(int(BN), int(BM)));

    auto cT = op.get_destination_cooperative_tensor<decltype(tA), decltype(tB), float>();
    #pragma unroll
    for (uint16_t i = 0u; i < cT.get_capacity(); ++i) {
        if (cT.is_valid_element(i)) cT[i] = 0.0f;
    }

    for (uint32_t k0 = 0u; k0 < a.k_cols; k0 += BK) {
        for (uint32_t idx = tid; idx < BM * BK; idx += 128u) {
            const uint32_t mr = idx >> 5;
            const uint32_t kc = idx & 31u;
            const uint32_t gm = m0 + mr;
            const uint32_t gk = k0 + kc;
            s_mem.ab.a[mr][kc] = (gm < a.m_tokens && gk < a.k_cols)
                ? as_type<half>(x16[uint64_t(gm) * a.k_cols + gk]) : half(0.0f);
        }
        for (uint32_t idx = tid; idx < BN * BK; idx += 128u) {
            const uint32_t nr = idx >> 5;
            const uint32_t kc = idx & 31u;
            const uint32_t gn = n0 + nr;
            const uint32_t gk = k0 + kc;
            half hv = half(0.0f);
            if (gn < a.n_rows && gk < a.k_cols) {
                const uint16_t raw = w16[uint64_t(gn) * a.k_cols + gk];
                hv = (a.w_is_bf16 != 0u) ? half(hix2_bf16_bits2f(raw)) : as_type<half>(raw);
            }
            s_mem.ab.b[nr][kc] = hv;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        op.run(tA, tB, cT);
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    cT.store(tC);
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (uint32_t idx = tid; idx < BM * BN; idx += 128u) {
        const uint32_t mr = idx >> 6;
        const uint32_t nc = idx & 63u;
        const uint32_t gm = m0 + mr;
        const uint32_t gn = n0 + nc;
        if (gm < a.m_tokens && gn < a.n_rows) {
            const float val = s_mem.c[mr][nc];
            const uint64_t o = uint64_t(gm) * a.n_rows + gn;
            if (a.out_f32 != 0u) reinterpret_cast<device float*>(a.out_va)[o] = val;
            else reinterpret_cast<device uint16_t*>(a.out_va)[o] = hix2_f2h_bits(val);
        }
    }
#else
    for (uint32_t idx = tid; idx < BM * BN; idx += 128u) {
        const uint32_t gm = m0 + (idx >> 6);
        const uint32_t gn = n0 + (idx & 63u);
        if (gm < a.m_tokens && gn < a.n_rows) {
            device const uint16_t* xr = x16 + uint64_t(gm) * a.k_cols;
            device const uint16_t* wr = w16 + uint64_t(gn) * a.k_cols;
            float acc = 0.0f;
            for (uint32_t k = 0u; k < a.k_cols; ++k) {
                const float wv = (a.w_is_bf16 != 0u) ? hix2_bf16_bits2f(wr[k]) : hix2_h_bits2f(wr[k]);
                acc = fma(hix2_h_bits2f(xr[k]), wv, acc);
            }
            const uint64_t o = uint64_t(gm) * a.n_rows + gn;
            if (a.out_f32 != 0u) reinterpret_cast<device float*>(a.out_va)[o] = acc;
            else reinterpret_cast<device uint16_t*>(a.out_va)[o] = hix2_f2h_bits(acc);
        }
    }
#endif
}

// Grid: (m_tokens, 1, 1), Block: (256, 1, 1)
kernel void hix2_ds41_argmax_f32(
    constant Hix2Ds41ArgmaxArgs& a [[buffer(0)]],
    uint3 gid [[threadgroup_position_in_grid]],
    uint3 lid [[thread_position_in_threadgroup]]) {
    const uint32_t m = gid.x;
    if (m >= a.m_tokens) return;
    const uint32_t tid = lid.x;
    device const float* logits = reinterpret_cast<device const float*>(a.logits_va) + uint64_t(m) * a.vocab;

    float bv = -INFINITY;
    uint32_t bi = 0xFFFFFFFFu;
    for (uint32_t v = tid; v < a.vocab; v += 256u) {
        const float lv = logits[v];
        if (lv > bv || (lv == bv && v < bi)) {
            bv = lv;
            bi = v;
        }
    }
    threadgroup float s_val[8];
    threadgroup uint32_t s_idx[8];
    hix2_block_argmax_256(bv, bi, tid, s_val, s_idx);
    if (tid == 0u) reinterpret_cast<device uint32_t*>(a.out_ids_va)[m] = s_idx[0];
}

// Group routed expert pairs [0..pairs-1] by expert id (n_experts <= 512).
// Grid: (1, 1, 1), Block: (256, 1, 1)
kernel void hix2_ds41_moe_bucket(
    constant Hix2Ds41MoeBucketArgs& a [[buffer(0)]],
    uint3 lid [[thread_position_in_threadgroup]]) {
    const uint32_t tid = lid.x;
    if (a.n_experts > 512u) return;
    threadgroup atomic_uint s_cnt[512];
    threadgroup uint32_t s_start[512];
    threadgroup atomic_uint s_pos[512];

    device const int32_t* eids = reinterpret_cast<device const int32_t*>(a.eids_va);
    device uint32_t* act_eids = reinterpret_cast<device uint32_t*>(a.active_eids_va);
    device uint32_t* act_offs = reinterpret_cast<device uint32_t*>(a.active_offs_va);
    device uint32_t* sorted_pairs = reinterpret_cast<device uint32_t*>(a.sorted_pairs_va);

    for (uint32_t e = tid; e < a.n_experts; e += 256u) {
        atomic_store_explicit(&s_cnt[e], 0u, memory_order_relaxed);
        atomic_store_explicit(&s_pos[e], 0u, memory_order_relaxed);
        act_offs[e * 2u + 0u] = 0u;
        act_offs[e * 2u + 1u] = 0u;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (uint32_t p = tid; p < a.pairs; p += 256u) {
        const uint32_t eid = static_cast<uint32_t>(eids[p]) % a.n_experts;
        atomic_fetch_add_explicit(&s_cnt[eid], 1u, memory_order_relaxed);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (tid == 0u) {
        uint32_t off = 0u;
        uint32_t n_act = 0u;
        for (uint32_t e = 0u; e < a.n_experts; ++e) {
            const uint32_t cnt = atomic_load_explicit(&s_cnt[e], memory_order_relaxed);
            if (cnt > 0u) {
                act_eids[n_act] = e;
                act_offs[n_act * 2u + 0u] = off;
                act_offs[n_act * 2u + 1u] = cnt;
                s_start[e] = off;
                off += cnt;
                n_act += 1u;
            }
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (uint32_t p = tid; p < a.pairs; p += 256u) {
        const uint32_t eid = static_cast<uint32_t>(eids[p]) % a.n_experts;
        const uint32_t slot = atomic_fetch_add_explicit(&s_pos[eid], 1u, memory_order_relaxed);
        sorted_pairs[s_start[eid] + slot] = p;
    }
}

// Emits flat (u << 16) | (base_p >> 6) chunks for skew-free MoE NAX scheduling.
// Uses Hix2Ds41MoeBucketArgs: active_offs_va (in), active_eids_va -> out_chunks, pairs -> max_u, n_experts -> max_chunks.
kernel void hix2_ds41_moe_make_chunks(
    constant Hix2Ds41MoeBucketArgs& a [[buffer(0)]],
    uint3 lid [[thread_position_in_threadgroup]]) {
    if (lid.x != 0u) return;
    device const uint32_t* act_offs = reinterpret_cast<device const uint32_t*>(a.active_offs_va);
    device uint32_t* chunks = reinterpret_cast<device uint32_t*>(a.active_eids_va);
    const uint32_t max_u = a.pairs;
    const uint32_t max_c = a.n_experts;
    uint32_t c = 0u;
    for (uint32_t u = 0u; u < max_u && c < max_c; ++u) {
        const uint32_t cnt = act_offs[u * 2u + 1u];
        for (uint32_t p0 = 0u; p0 < cnt && c < max_c; p0 += 64u) {
            chunks[c++] = (u << 16) | (p0 >> 6);
        }
    }
    for (uint32_t i = c; i < max_c; ++i) {
        chunks[i] = 0xFFFFFFFFu;
    }
}

// Fused MoE weighted sum + mHC combine: Grid (m_tokens, ceil(hidden/256), 1), Block (256, 1, 1).
kernel void hix2_ds41_moe_accum_mhc_combine(
    constant Hix2Ds41MoeAccumMhcArgs& a [[buffer(0)]],
    uint3 gid [[threadgroup_position_in_grid]],
    uint3 lid [[thread_position_in_threadgroup]]) {
    const uint32_t m = gid.x;
    const uint32_t d = gid.y * 256u + lid.x;
    if (m >= a.m_tokens || d >= a.hidden) return;
    device const uint16_t* routed = reinterpret_cast<device const uint16_t*>(a.routed_va);
    device const float* weights = reinterpret_cast<device const float*>(a.weights_va) + uint64_t(m) * a.top_k;
    float acc = 0.0f;
    for (uint32_t s = 0u; s < a.top_k; ++s) {
        const float v = hix2_h_bits2f(routed[uint64_t(m * a.top_k + s) * a.hidden + d]);
        acc = fma(weights[s], v, acc);
    }
    if (a.has_shared != 0u && a.shared_va != 0ull) {
        acc += hix2_h_bits2f(reinterpret_cast<device const uint16_t*>(a.shared_va)[uint64_t(m) * a.hidden + d]);
    }
    const float dv = float(half(acc));

    device uint16_t* res16 = reinterpret_cast<device uint16_t*>(a.res_va) + uint64_t(m) * 4u * a.hidden;
    device float* res32 = reinterpret_cast<device float*>(a.res_va) + uint64_t(m) * 4u * a.hidden;
    device const float* g = reinterpret_cast<device const float*>(a.gates_va) + uint64_t(m) * 24u;
    float old_r[4];
    for (uint32_t i = 0u; i < 4u; ++i) {
        old_r[i] = (a.res_is_f32 != 0u) ? res32[uint64_t(i) * a.hidden + d] : hix2_h_bits2f(res16[uint64_t(i) * a.hidden + d]);
    }
    for (uint32_t j = 0u; j < 4u; ++j) {
        float cacc = g[4u + j] * dv;
        for (uint32_t i = 0u; i < 4u; ++i) {
            cacc = fma(g[8u + i * 4u + j], old_r[i], cacc);
        }
        if (a.res_is_f32 != 0u) res32[uint64_t(j) * a.hidden + d] = cacc;
        else res16[uint64_t(j) * a.hidden + d] = hix2_f2h_bits(cacc);
    }
}
