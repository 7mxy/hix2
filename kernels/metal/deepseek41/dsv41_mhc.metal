// HIX2-KIR-METAL: DeepSeek-V4.1 Embed Gather, RMSNorm (1e-20), and Delayed mHC (Sinkhorn-20)
#include "../common/hix2_metal_common.h"

#if defined(__METAL_VERSION__) && (__METAL_VERSION__ >= 400) && defined(__HAVE_TENSOR__)
#include <metal_tensor>
#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>
using namespace mpp::tensor_ops;
#define HIX2_DS41_MHC_HAS_NAX 1
#else
#define HIX2_DS41_MHC_HAS_NAX 0
#endif

kernel void hix2_ds41_embed_gather(
    constant Hix2Ds41EmbedArgs& a [[buffer(0)]],
    uint3 gid [[threadgroup_position_in_grid]],
    uint3 lid [[thread_position_in_threadgroup]]) {
    const uint32_t m = gid.x;
    if (m >= a.m_tokens) return;
    const uint32_t tok = reinterpret_cast<device const uint32_t*>(a.ids_va)[m];
    device const uint16_t* emb = reinterpret_cast<device const uint16_t*>(a.embed_va) + uint64_t(tok) * a.hidden;
    device uint16_t* out16 = reinterpret_cast<device uint16_t*>(a.out_va) + uint64_t(m) * a.stream_count * a.hidden;
    device float* out32 = reinterpret_cast<device float*>(a.out_va) + uint64_t(m) * a.stream_count * a.hidden;
    for (uint32_t h = lid.x; h < a.hidden; h += 256u) {
        const uint16_t raw = emb[h];
        if (a.out_is_f32 != 0u) {
            const float fv = (a.embed_is_bf16 != 0u) ? hix2_bf16_bits2f(raw) : hix2_h_bits2f(raw);
            for (uint32_t s = 0u; s < a.stream_count; ++s) {
                out32[uint64_t(s) * a.hidden + h] = fv;
            }
        } else {
            const uint16_t f16v = (a.embed_is_bf16 != 0u) ? hix2_f2h_bits(hix2_bf16_bits2f(raw)) : raw;
            for (uint32_t s = 0u; s < a.stream_count; ++s) {
                out16[uint64_t(s) * a.hidden + h] = f16v;
            }
        }
    }
}

kernel void hix2_ds41_rmsnorm(
    constant Hix2Ds41RmsNormArgs& a [[buffer(0)]],
    uint3 gid [[threadgroup_position_in_grid]],
    uint3 lid [[thread_position_in_threadgroup]]) {
    const uint32_t m = gid.x;
    if (m >= a.m_tokens) return;
    const uint32_t tid = lid.x;
    const uint32_t in_stride = (a.in_stride > 0u) ? a.in_stride : a.hidden;
    const uint32_t out_stride = (a.out_stride > 0u) ? a.out_stride : a.hidden;
    threadgroup float s_red[8];

    device const uint16_t* x16 = reinterpret_cast<device const uint16_t*>(a.x_va) + uint64_t(m) * in_stride;
    device const float* x32 = reinterpret_cast<device const float*>(a.x_va) + uint64_t(m) * in_stride;
    device const uint16_t* w = reinterpret_cast<device const uint16_t*>(a.w_va);

    float sq = 0.0f;
    for (uint32_t h = tid; h < a.hidden; h += 256u) {
        const float v = (a.in_is_f32 != 0u) ? x32[h] : hix2_h_bits2f(x16[h]);
        sq = fma(v, v, sq);
    }
    const float inv = rsqrt(hix2_block_sum_256_f32(sq, s_red, tid) / float(a.hidden) + a.eps);

    device uint16_t* o16 = reinterpret_cast<device uint16_t*>(a.out_va) + uint64_t(m) * out_stride;
    device float* o32 = reinterpret_cast<device float*>(a.out_va) + uint64_t(m) * out_stride;
    for (uint32_t h = tid; h < a.hidden; h += 256u) {
        const float xv = (a.in_is_f32 != 0u) ? x32[h] : hix2_h_bits2f(x16[h]);
        const float wv = (a.w_is_bf16 != 0u) ? hix2_bf16_bits2f(w[h]) : hix2_h_bits2f(w[h]);
        const float y = xv * inv * wv;
        if (a.out_is_f32 != 0u) o32[h] = y;
        else o16[h] = hix2_f2h_bits(y);
    }
}

// Compute Delayed mHC gates [pre(4), post(4), comb(16)] via RMS(4*H) + 24x(4*H) linear + Sinkhorn-20.
// Grid: (m_tokens, 1, 1), Block: (256, 1, 1)
kernel void hix2_ds41_mhc_gates(
    constant Hix2Ds41MhcGatesArgs& a [[buffer(0)]],
    uint3 gid [[threadgroup_position_in_grid]],
    uint3 lid [[thread_position_in_threadgroup]]) {
    const uint32_t m = gid.x;
    if (m >= a.m_tokens) return;

    const uint32_t tid = lid.x;
    const uint32_t lane = tid & 31u;
    const uint32_t wave = tid >> 5;
    const uint32_t dim4 = a.hidden * 4u;

    device const uint16_t* res16 = reinterpret_cast<device const uint16_t*>(a.res_va) + uint64_t(m) * dim4;
    device const float* res32 = reinterpret_cast<device const float*>(a.res_va) + uint64_t(m) * dim4;
    device const float* fn = reinterpret_cast<device const float*>(a.fn_va);
    device const float* base = reinterpret_cast<device const float*>(a.base_va);
    device const float* scale = reinterpret_cast<device const float*>(a.scale_va);

    threadgroup float s_red[8][25];
    threadgroup float s_proj[24];
    threadgroup float s_inv;

    float sq = 0.0f;
    float p[24];
    for (int i = 0; i < 24; ++i) p[i] = 0.0f;

    for (uint32_t c = tid; c < dim4; c += 256u) {
        const float v = (a.res_is_f32 != 0u) ? res32[c] : hix2_h_bits2f(res16[c]);
        sq = fma(v, v, sq);
        for (int r = 0; r < 24; ++r) {
            p[r] = fma(v, fn[uint64_t(r) * dim4 + c], p[r]);
        }
    }

    sq = simd_sum(sq);
    if (lane == 0u) s_red[wave][24] = sq;
    for (int r = 0; r < 24; ++r) {
        const float s = simd_sum(p[r]);
        if (lane == 0u) s_red[wave][r] = s;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (tid < 25u) {
        float tot = 0.0f;
        for (uint32_t w = 0u; w < 8u; ++w) tot += s_red[w][tid];
        if (tid == 24u) s_inv = rsqrt(tot / float(dim4) + a.rms_eps);
        else s_proj[tid] = tot;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (tid == 0u) {
        const float r_inv = s_inv;
        const float s0 = scale[0], s1 = scale[1], s2 = scale[2];
        device float* out_g = reinterpret_cast<device float*>(a.out_gates_va) + uint64_t(m) * 24u;
        for (int i = 0; i < 4; ++i) {
            const float x0 = fma(s_proj[i] * r_inv, s0, base[i]);
            out_g[i] = (1.0f / (1.0f + exp(-x0))) + a.hc_eps;
            const float x1 = fma(s_proj[i + 4] * r_inv, s1, base[i + 4]);
            out_g[i + 4] = 2.0f / (1.0f + exp(-x1));
        }
        float comb[16];
        for (int i = 0; i < 4; ++i) {
            float hi = -INFINITY;
            for (int j = 0; j < 4; ++j) {
                const int at = i * 4 + j;
                const float v = fma(s_proj[at + 8] * r_inv, s2, base[at + 8]);
                comb[at] = v;
                hi = fmax(hi, v);
            }
            float denom = 0.0f;
            for (int j = 0; j < 4; ++j) {
                comb[i * 4 + j] = exp(comb[i * 4 + j] - hi);
                denom += comb[i * 4 + j];
            }
            for (int j = 0; j < 4; ++j) {
                comb[i * 4 + j] = comb[i * 4 + j] / denom + a.hc_eps;
            }
        }
        for (uint32_t it = 0u; it < a.sinkhorn_iters; ++it) {
            if (it != 0u) {
                for (int i = 0; i < 4; ++i) {
                    const float den = (comb[i * 4] + comb[i * 4 + 2]) + (comb[i * 4 + 1] + comb[i * 4 + 3]) + a.hc_eps;
                    for (int j = 0; j < 4; ++j) comb[i * 4 + j] /= den;
                }
            }
            for (int j = 0; j < 4; ++j) {
                const float den = (comb[j] + comb[8 + j]) + (comb[4 + j] + comb[12 + j]) + a.hc_eps;
                for (int i = 0; i < 4; ++i) comb[i * 4 + j] /= den;
            }
        }
        for (int k = 0; k < 16; ++k) out_g[8 + k] = comb[k];
    }
}

// Two-pass high-occupancy Delayed mHC gates across all GPU cores:
//   p1: Grid (m_tokens, n_chunks, 1), Block (128, 1, 1) -> coalesced 64-way split of fn[24, 4*H]
//   p2: Grid (m_tokens, 1, 1), Block (32, 1, 1) -> 1 SIMDgroup reduce + Sinkhorn-20
kernel void hix2_ds41_mhc_gates_p1(
    constant Hix2Ds41MhcGatesSplitArgs& a [[buffer(0)]],
    uint3 gid [[threadgroup_position_in_grid]],
    uint3 lid [[thread_position_in_threadgroup]]) {
    const uint32_t m = gid.x;
    const uint32_t ch = gid.y;
    if (m >= a.m_tokens || ch >= a.n_chunks) return;

    const uint32_t tid = lid.x;
    const uint32_t lane = tid & 31u;
    const uint32_t wave = tid >> 5;
    const uint32_t dim4 = a.hidden * 4u;
    const uint32_t c0 = static_cast<uint32_t>((uint64_t(dim4) * ch) / a.n_chunks);
    const uint32_t c1 = static_cast<uint32_t>((uint64_t(dim4) * (ch + 1u)) / a.n_chunks);

    device const uint16_t* res16 = reinterpret_cast<device const uint16_t*>(a.res_va) + uint64_t(m) * dim4;
    device const float* res32 = reinterpret_cast<device const float*>(a.res_va) + uint64_t(m) * dim4;
    device const float* fn = reinterpret_cast<device const float*>(a.fn_va);

    threadgroup float s_red[4][25];
    float sq = 0.0f;
    float p[24];
    for (int i = 0; i < 24; ++i) p[i] = 0.0f;

    for (uint32_t c = c0 + tid; c < c1; c += 128u) {
        const float v = (a.res_is_f32 != 0u) ? res32[c] : hix2_h_bits2f(res16[c]);
        sq = fma(v, v, sq);
        for (int r = 0; r < 24; ++r) {
            p[r] = fma(v, fn[uint64_t(r) * dim4 + c], p[r]);
        }
    }

    sq = simd_sum(sq);
    if (lane == 0u) s_red[wave][24] = sq;
    for (int r = 0; r < 24; ++r) {
        const float s = simd_sum(p[r]);
        if (lane == 0u) s_red[wave][r] = s;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (tid < 25u) {
        const float tot = (s_red[0][tid] + s_red[1][tid]) + (s_red[2][tid] + s_red[3][tid]);
        reinterpret_cast<device float*>(a.part_va)[(uint64_t(m) * a.n_chunks + ch) * 25u + tid] = tot;
    }
}

kernel void hix2_ds41_mhc_gates_p2(
    constant Hix2Ds41MhcGatesSplitArgs& a [[buffer(0)]],
    uint3 gid [[threadgroup_position_in_grid]],
    uint3 lid [[thread_position_in_threadgroup]]) {
    const uint32_t m = gid.x;
    if (m >= a.m_tokens) return;
    const uint32_t tid = lid.x;
    const uint32_t dim4 = a.hidden * 4u;

    device const float* part = reinterpret_cast<device const float*>(a.part_va) + uint64_t(m) * a.n_chunks * 25u;
    threadgroup float s_proj[24];
    threadgroup float s_inv;

    if (tid < 25u) {
        float tot = 0.0f;
        for (uint32_t ch = 0u; ch < a.n_chunks; ++ch) {
            tot += part[ch * 25u + tid];
        }
        if (tid == 24u) s_inv = rsqrt(tot / float(dim4) + a.rms_eps);
        else s_proj[tid] = tot;
    }
    simdgroup_barrier(mem_flags::mem_threadgroup);

    if (tid == 0u) {
        device const float* base = reinterpret_cast<device const float*>(a.base_va);
        device const float* scale = reinterpret_cast<device const float*>(a.scale_va);
        const float r_inv = s_inv;
        const float s0 = scale[0], s1 = scale[1], s2 = scale[2];
        device float* out_g = reinterpret_cast<device float*>(a.out_gates_va) + uint64_t(m) * 24u;
        for (int i = 0; i < 4; ++i) {
            const float x0 = fma(s_proj[i] * r_inv, s0, base[i]);
            out_g[i] = (1.0f / (1.0f + exp(-x0))) + a.hc_eps;
            const float x1 = fma(s_proj[i + 4] * r_inv, s1, base[i + 4]);
            out_g[i + 4] = 2.0f / (1.0f + exp(-x1));
        }
        float comb[16];
        for (int i = 0; i < 4; ++i) {
            float hi = -INFINITY;
            for (int j = 0; j < 4; ++j) {
                const int at = i * 4 + j;
                const float v = fma(s_proj[at + 8] * r_inv, s2, base[at + 8]);
                comb[at] = v;
                hi = fmax(hi, v);
            }
            float denom = 0.0f;
            for (int j = 0; j < 4; ++j) {
                comb[i * 4 + j] = exp(comb[i * 4 + j] - hi);
                denom += comb[i * 4 + j];
            }
            for (int j = 0; j < 4; ++j) {
                comb[i * 4 + j] = comb[i * 4 + j] / denom + a.hc_eps;
            }
        }
        for (uint32_t it = 0u; it < a.sinkhorn_iters; ++it) {
            if (it != 0u) {
                for (int i = 0; i < 4; ++i) {
                    const float den = (comb[i * 4] + comb[i * 4 + 2]) + (comb[i * 4 + 1] + comb[i * 4 + 3]) + a.hc_eps;
                    for (int j = 0; j < 4; ++j) comb[i * 4 + j] /= den;
                }
            }
            for (int j = 0; j < 4; ++j) {
                const float den = (comb[j] + comb[8 + j]) + (comb[4 + j] + comb[12 + j]) + a.hc_eps;
                for (int i = 0; i < 4; ++i) comb[i * 4 + j] /= den;
            }
        }
        for (int k = 0; k < 16; ++k) out_g[8 + k] = comb[k];
    }
}

kernel void hix2_ds41_mhc_pre_mix(
    constant Hix2Ds41MhcPreMixArgs& a [[buffer(0)]],
    uint3 gid [[threadgroup_position_in_grid]],
    uint3 lid [[thread_position_in_threadgroup]]) {
    const uint32_t m = gid.x;
    const uint32_t d = gid.y * 256u + lid.x;
    if (m >= a.m_tokens || d >= a.hidden) return;
    const bool res_f32 = (a.io_flags & 1u) != 0u;
    const bool out_f32 = (a.io_flags & 2u) != 0u;
    device const uint16_t* res16 = reinterpret_cast<device const uint16_t*>(a.res_va) + uint64_t(m) * 4u * a.hidden;
    device const float* res32 = reinterpret_cast<device const float*>(a.res_va) + uint64_t(m) * 4u * a.hidden;
    device uint16_t* out16 = reinterpret_cast<device uint16_t*>(a.out_va) + uint64_t(m) * a.hidden;
    device float* out32 = reinterpret_cast<device float*>(a.out_va) + uint64_t(m) * a.hidden;
    float sum = 0.0f;
    if (a.has_prev == 0u || a.prev_gates_va == 0ull) {
        sum = res_f32 ? res32[d] : hix2_h_bits2f(res16[d]);
    } else {
        device const float* g = reinterpret_cast<device const float*>(a.prev_gates_va) + uint64_t(m) * 24u;
        for (uint32_t i = 0u; i < 4u; ++i) {
            const float rv = res_f32 ? res32[uint64_t(i) * a.hidden + d] : hix2_h_bits2f(res16[uint64_t(i) * a.hidden + d]);
            sum = fma(g[i], rv, sum);
        }
    }
    if (out_f32) out32[d] = sum;
    else out16[d] = hix2_f2h_bits(sum);
}

kernel void hix2_ds41_mhc_combine(
    constant Hix2Ds41MhcCombineArgs& a [[buffer(0)]],
    uint3 gid [[threadgroup_position_in_grid]],
    uint3 lid [[thread_position_in_threadgroup]]) {
    const uint32_t m = gid.x;
    const uint32_t d = gid.y * 256u + lid.x;
    if (m >= a.m_tokens || d >= a.hidden) return;
    device uint16_t* res16 = reinterpret_cast<device uint16_t*>(a.res_va) + uint64_t(m) * 4u * a.hidden;
    device float* res32 = reinterpret_cast<device float*>(a.res_va) + uint64_t(m) * 4u * a.hidden;
    const float dv = hix2_h_bits2f(reinterpret_cast<device const uint16_t*>(a.delta_va)[uint64_t(m) * a.hidden + d]);
    device const float* g = reinterpret_cast<device const float*>(a.gates_va) + uint64_t(m) * 24u;

    float old_r[4];
    for (uint32_t i = 0u; i < 4u; ++i) {
        old_r[i] = (a.res_is_f32 != 0u) ? res32[uint64_t(i) * a.hidden + d] : hix2_h_bits2f(res16[uint64_t(i) * a.hidden + d]);
    }

    for (uint32_t j = 0u; j < 4u; ++j) {
        float acc = g[4u + j] * dv;
        for (uint32_t i = 0u; i < 4u; ++i) {
            acc = fma(g[8u + i * 4u + j], old_r[i], acc);
        }
        if (a.res_is_f32 != 0u) res32[uint64_t(j) * a.hidden + d] = acc;
        else res16[uint64_t(j) * a.hidden + d] = hix2_f2h_bits(acc);
    }
}

kernel void hix2_ds41_mhc_collapse(
    constant Hix2Ds41MhcCollapseArgs& a [[buffer(0)]],
    uint3 gid [[threadgroup_position_in_grid]],
    uint3 lid [[thread_position_in_threadgroup]]) {
    const uint32_t m = gid.x;
    if (m >= a.m_tokens) return;
    const uint32_t tid = lid.x;
    threadgroup float s_red[8];

    device const uint16_t* res16 = reinterpret_cast<device const uint16_t*>(a.res_va) + uint64_t(m) * 4u * a.hidden;
    device const float* res32 = reinterpret_cast<device const float*>(a.res_va) + uint64_t(m) * 4u * a.hidden;
    device const float* g = (a.has_prev != 0u && a.prev_gates_va != 0ull)
        ? (reinterpret_cast<device const float*>(a.prev_gates_va) + uint64_t(m) * 24u) : nullptr;
    device uint16_t* out = reinterpret_cast<device uint16_t*>(a.out_va) + uint64_t(m) * a.hidden;

    float sq = 0.0f;
    for (uint32_t d = tid; d < a.hidden; d += 256u) {
        float v = 0.0f;
        if (g != nullptr) {
            for (uint32_t i = 0u; i < 4u; ++i) {
                const float rv = (a.res_is_f32 != 0u) ? res32[uint64_t(i) * a.hidden + d] : hix2_h_bits2f(res16[uint64_t(i) * a.hidden + d]);
                v = fma(g[i], rv, v);
            }
        } else {
            v = (a.res_is_f32 != 0u) ? res32[d] : hix2_h_bits2f(res16[d]);
        }
        if (a.norm_w_va == 0ull) out[d] = hix2_f2h_bits(v);
        sq = fma(v, v, sq);
    }
    if (a.norm_w_va == 0ull) return;
    const float inv = rsqrt(hix2_block_sum_256_f32(sq, s_red, tid) / float(a.hidden) + a.rms_eps);
    device const uint16_t* nw = reinterpret_cast<device const uint16_t*>(a.norm_w_va);
    for (uint32_t d = tid; d < a.hidden; d += 256u) {
        float v = 0.0f;
        if (g != nullptr) {
            for (uint32_t i = 0u; i < 4u; ++i) {
                const float rv = (a.res_is_f32 != 0u) ? res32[uint64_t(i) * a.hidden + d] : hix2_h_bits2f(res16[uint64_t(i) * a.hidden + d]);
                v = fma(g[i], rv, v);
            }
        } else {
            v = (a.res_is_f32 != 0u) ? res32[d] : hix2_h_bits2f(res16[d]);
        }
        const float wv = (a.w_is_bf16 != 0u) ? hix2_bf16_bits2f(nw[d]) : hix2_h_bits2f(nw[d]);
        out[d] = hix2_f2h_bits(v * inv * wv);
    }
}

#if HIX2_DS41_MHC_HAS_NAX
// Prefill NAX mHC Pass 1: direct device matmul2d(res[M, dim4], fn[24, dim4]^T) -> part_va[M, 24]
// Grid: (1, ceil(m_tokens/16), 1), Block: (128, 1, 1)
kernel void hix2_ds41_mhc_gates_pf_nax(
    constant Hix2Ds41MhcGatesSplitArgs& a [[buffer(0)]],
    uint3 gid [[threadgroup_position_in_grid]],
    uint3 lid [[thread_position_in_threadgroup]]) {
    const uint32_t m0 = gid.y * 16u;
    if (m0 >= a.m_tokens || a.res_is_f32 == 0u) return;
    const uint32_t tid = lid.x;
    const uint32_t dim4 = a.hidden * 4u;

    device float* res32 = reinterpret_cast<device float*>(a.res_va);
    device float* fn = reinterpret_cast<device float*>(a.fn_va);
    tensor<device float, dextents<int32_t, 2>, tensor_inline> tA(res32, dextents<int32_t, 2>(int(dim4), int(a.m_tokens)));
    tensor<device float, dextents<int32_t, 2>, tensor_inline> tB(fn, dextents<int32_t, 2>(int(dim4), 24));
    constexpr auto desc = matmul2d_descriptor(
        16, 32, static_cast<int>(dynamic_extent), false, true, false,
        matmul2d_descriptor::mode::multiply);
    matmul2d<desc, execution_simdgroups<4>> op;
    auto mA = tA.slice(0, int(m0));
    auto cT = op.get_destination_cooperative_tensor<decltype(mA), decltype(tB), float>();
    #pragma unroll
    for (uint16_t i = 0u; i < cT.get_capacity(); ++i) {
        if (cT.is_valid_element(i)) cT[i] = 0.0f;
    }
    op.run(mA, tB, cT);

    threadgroup float s_c[16][32];
    tensor<threadgroup float, dextents<int32_t, 2>, tensor_inline> tS(&s_c[0][0], dextents<int32_t, 2>(32, 16));
    cT.store(tS);
    threadgroup_barrier(mem_flags::mem_threadgroup);

    device float* part = reinterpret_cast<device float*>(a.part_va);
    for (uint32_t idx = tid; idx < 16u * 32u; idx += 128u) {
        const uint32_t mr = idx >> 5;
        const uint32_t nc = idx & 31u;
        const uint32_t gm = m0 + mr;
        if (gm < a.m_tokens && nc < 24u) {
            part[uint64_t(gm) * 24u + nc] = s_c[mr][nc];
        }
    }
}
#endif

// Prefill mHC Pass 2: vectorized float4 sum(res^2) + normalize part_va[m*24] + Sinkhorn-20.
// Grid: (m_tokens, 1, 1), Block: (256, 1, 1)
kernel void hix2_ds41_mhc_gates_pf_sq_p2(
    constant Hix2Ds41MhcGatesSplitArgs& a [[buffer(0)]],
    uint3 gid [[threadgroup_position_in_grid]],
    uint3 lid [[thread_position_in_threadgroup]]) {
    const uint32_t m = gid.x;
    if (m >= a.m_tokens) return;
    const uint32_t tid = lid.x;
    const uint32_t dim4 = a.hidden * 4u;

    float sq = 0.0f;
    if (a.res_is_f32 != 0u) {
        device const float* res32 = reinterpret_cast<device const float*>(a.res_va) + uint64_t(m) * dim4;
        const uint32_t n4 = dim4 >> 2;
        device const float4* r4 = reinterpret_cast<device const float4*>(res32);
        for (uint32_t i = tid; i < n4; i += 256u) {
            const float4 v = r4[i];
            sq = fma(v.x, v.x, sq);
            sq = fma(v.y, v.y, sq);
            sq = fma(v.z, v.z, sq);
            sq = fma(v.w, v.w, sq);
        }
        for (uint32_t c = (n4 << 2) + tid; c < dim4; c += 256u) {
            const float v = res32[c];
            sq = fma(v, v, sq);
        }
    } else {
        device const uint16_t* res16 = reinterpret_cast<device const uint16_t*>(a.res_va) + uint64_t(m) * dim4;
        for (uint32_t c = tid; c < dim4; c += 256u) {
            const float v = hix2_h_bits2f(res16[c]);
            sq = fma(v, v, sq);
        }
    }

    threadgroup float s_red[8];
    const float sq_tot = hix2_block_sum_256_f32(sq, s_red, tid);
    if (tid == 0u) {
        device const float* proj = reinterpret_cast<device const float*>(a.part_va) + uint64_t(m) * 24u;
        device const float* base = reinterpret_cast<device const float*>(a.base_va);
        device const float* scale = reinterpret_cast<device const float*>(a.scale_va);
        const float r_inv = rsqrt(sq_tot / float(dim4) + a.rms_eps);
        const float s0 = scale[0], s1 = scale[1], s2 = scale[2];
        device float* out_g = reinterpret_cast<device float*>(a.out_gates_va) + uint64_t(m) * 24u;
        for (int i = 0; i < 4; ++i) {
            const float x0 = fma(proj[i] * r_inv, s0, base[i]);
            out_g[i] = (1.0f / (1.0f + exp(-x0))) + a.hc_eps;
            const float x1 = fma(proj[i + 4] * r_inv, s1, base[i + 4]);
            out_g[i + 4] = 2.0f / (1.0f + exp(-x1));
        }
        float comb[16];
        for (int i = 0; i < 4; ++i) {
            float hi = -INFINITY;
            for (int j = 0; j < 4; ++j) {
                const int at = i * 4 + j;
                const float v = fma(proj[at + 8] * r_inv, s2, base[at + 8]);
                comb[at] = v;
                hi = fmax(hi, v);
            }
            float denom = 0.0f;
            for (int j = 0; j < 4; ++j) {
                comb[i * 4 + j] = exp(comb[i * 4 + j] - hi);
                denom += comb[i * 4 + j];
            }
            for (int j = 0; j < 4; ++j) {
                comb[i * 4 + j] = comb[i * 4 + j] / denom + a.hc_eps;
            }
        }
        for (uint32_t it = 0u; it < a.sinkhorn_iters; ++it) {
            if (it != 0u) {
                for (int i = 0; i < 4; ++i) {
                    const float den = (comb[i * 4] + comb[i * 4 + 2]) + (comb[i * 4 + 1] + comb[i * 4 + 3]) + a.hc_eps;
                    for (int j = 0; j < 4; ++j) comb[i * 4 + j] /= den;
                }
            }
            for (int j = 0; j < 4; ++j) {
                const float den = (comb[j] + comb[8 + j]) + (comb[4 + j] + comb[12 + j]) + a.hc_eps;
                for (int i = 0; i < 4; ++i) comb[i * 4 + j] /= den;
            }
        }
        for (int k = 0; k < 16; ++k) out_g[8 + k] = comb[k];
    }
}

// Fast coalesced m=1..8 Delayed mHC p1: Grid (m_tokens, 25, n_chunks), Block (128, 1, 1).
// Each TG handles 1 row (r < 24: dot(res, fn[r]); r == 24: sum(res^2)) across 1 chunk.
kernel void hix2_ds41_mhc_gates_p1_r25(
    constant Hix2Ds41MhcGatesSplitArgs& a [[buffer(0)]],
    uint3 gid [[threadgroup_position_in_grid]],
    uint3 lid [[thread_position_in_threadgroup]]) {
    const uint32_t m = gid.x;
    const uint32_t r = gid.y;
    const uint32_t ch = gid.z;
    if (m >= a.m_tokens || r >= 25u || ch >= a.n_chunks) return;

    const uint32_t tid = lid.x;
    const uint32_t lane = tid & 31u;
    const uint32_t wave = tid >> 5;
    const uint32_t dim4 = a.hidden * 4u;
    const uint32_t c0 = static_cast<uint32_t>((uint64_t(dim4) * ch) / a.n_chunks);
    const uint32_t c1 = static_cast<uint32_t>((uint64_t(dim4) * (ch + 1u)) / a.n_chunks);

    device const uint16_t* res16 = reinterpret_cast<device const uint16_t*>(a.res_va) + uint64_t(m) * dim4;
    device const float* res32 = reinterpret_cast<device const float*>(a.res_va) + uint64_t(m) * dim4;
    device const float* fn_row = (r < 24u)
        ? (reinterpret_cast<device const float*>(a.fn_va) + uint64_t(r) * dim4)
        : nullptr;

    float acc = 0.0f;
    if (((c0 | c1) & 3u) == 0u) {
        const uint32_t v0 = c0 >> 2;
        const uint32_t v1 = c1 >> 2;
        if (r == 24u) {
            if (a.res_is_f32 != 0u) {
                device const float4* r4 = reinterpret_cast<device const float4*>(res32);
                for (uint32_t i = v0 + tid; i < v1; i += 128u) {
                    const float4 v = r4[i];
                    acc += dot(v, v);
                }
            } else {
                device const uint2* r2 = reinterpret_cast<device const uint2*>(res16);
                for (uint32_t i = v0 + tid; i < v1; i += 128u) {
                    const uint2 pk = r2[i];
                    float f0, f1, f2, f3;
                    hix2_unpack_h2_word(pk.x, f0, f1);
                    hix2_unpack_h2_word(pk.y, f2, f3);
                    const float4 v = float4(f0, f1, f2, f3);
                    acc += dot(v, v);
                }
            }
        } else {
            device const float4* f4 = reinterpret_cast<device const float4*>(fn_row);
            if (a.res_is_f32 != 0u) {
                device const float4* r4 = reinterpret_cast<device const float4*>(res32);
                for (uint32_t i = v0 + tid; i < v1; i += 128u) {
                    acc += dot(r4[i], f4[i]);
                }
            } else {
                device const uint2* r2 = reinterpret_cast<device const uint2*>(res16);
                for (uint32_t i = v0 + tid; i < v1; i += 128u) {
                    const uint2 pk = r2[i];
                    float f0, f1, f2, f3;
                    hix2_unpack_h2_word(pk.x, f0, f1);
                    hix2_unpack_h2_word(pk.y, f2, f3);
                    acc += dot(float4(f0, f1, f2, f3), f4[i]);
                }
            }
        }
    } else {
        for (uint32_t c = c0 + tid; c < c1; c += 128u) {
            const float v = (a.res_is_f32 != 0u) ? res32[c] : hix2_h_bits2f(res16[c]);
            acc = fma(v, (r == 24u) ? v : fn_row[c], acc);
        }
    }

    threadgroup float s_red[4];
    const float wsum = simd_sum(acc);
    if (lane == 0u) s_red[wave] = wsum;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid == 0u) {
        const float tot = (s_red[0] + s_red[1]) + (s_red[2] + s_red[3]);
        reinterpret_cast<device float*>(a.part_va)[(uint64_t(m) * a.n_chunks + ch) * 25u + r] = tot;
    }
}
