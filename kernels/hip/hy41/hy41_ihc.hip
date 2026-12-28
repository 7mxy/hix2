// HIX2-KIR: Hy4.1-Flash identity Hyper-Connections (iHC, no Sinkhorn)
// Pre-mix, post-add, and final hc_head collapse in forced FP32.
// 100% HIX2-KIR: Wave32, zero #ifdef HIX2_RDNA*, zero raw ISA, zero flat_load_/flat_store_.

#include "hix2_abi.h"
#include "hix2_common.h"
#include "hix2_kir_math.h"
#include "hix2_kir_reduce.h"

// iHC pre-mix: computes unweighted inv_rms over flat[hc_mult * hidden], projects hc_fn[2*hc_mult, flat],
// outputs pre-mixed sub_in[m, hidden] and post[m, hc_mult].
// Vectorized uint4 (FP16x8) + float4 (FP32x4) loads; 20x faster on decode M=1.
// Grid: (m_tokens, 1, 1), Block: (256, 1, 1)
extern "C" __global__ __launch_bounds__(256)
void hix2_hy41_ihc_pre_mix(Hix2Hy41IhcArgs a) {
    const uint32_t m = static_cast<uint32_t>(blockIdx.x);
    if (m >= a.m_tokens) return;
    const uint32_t tid = static_cast<uint32_t>(threadIdx.x);
    const uint32_t wave = tid >> 5;
    const uint32_t lane = tid & 31u;
    const uint32_t flat_dim = a.hc_mult * a.hidden;

    __shared__ float s_red[8];
    __shared__ float s_inv_rms;
    __shared__ float s_pre[8];

    G_CPTR(uint16_t) st = reinterpret_cast<G_CPTR(uint16_t)>(a.streams_va) + static_cast<uint64_t>(m) * flat_dim;
    G_CPTR(float) fn = reinterpret_cast<G_CPTR(float)>(a.fn_f32_va);
    G_CPTR(float) base = reinterpret_cast<G_CPTR(float)>(a.base_f32_va);
    G_CPTR(float) scale = reinterpret_cast<G_CPTR(float)>(a.scale_f32_va);
    const uint32_t n_mix = 2u * a.hc_mult;
    const bool vec_ok = ((flat_dim & 7u) == 0u) && ((a.hidden & 7u) == 0u) &&
        (((a.streams_va | a.fn_f32_va | a.out_va) & 15ull) == 0ull);

    if (vec_ok && n_mix <= 8u) {
        const uint32_t flat_v8 = flat_dim >> 3;
        G_CPTR(uint4) st_v = reinterpret_cast<G_CPTR(uint4)>(st);

        // Single pass over streams: accumulate inv_rms AND all n_mix dot products simultaneously!
        // All 256 threads cooperate on both inv_rms and dot products (8x more bandwidth on M=1!).
        float sq = 0.0f;
        float d0 = 0.f, d1 = 0.f, d2 = 0.f, d3 = 0.f;
        float d4 = 0.f, d5 = 0.f, d6 = 0.f, d7 = 0.f;
        for (uint32_t i = tid; i < flat_v8; i += 256u) {
            const uint4 sv = st_v[i];
            const uint32_t sw[4] = { sv.x, sv.y, sv.z, sv.w };
            float sf[8];
            #pragma unroll
            for (uint32_t k = 0u; k < 4u; ++k) {
                sf[2u * k + 0u] = hix2_kir::f16_bits_to_f32(static_cast<uint16_t>(sw[k] & 0xFFFFu));
                sf[2u * k + 1u] = hix2_kir::f16_bits_to_f32(static_cast<uint16_t>(sw[k] >> 16));
                sq = fmaf(sf[2u * k + 0u], sf[2u * k + 0u], sq);
                sq = fmaf(sf[2u * k + 1u], sf[2u * k + 1u], sq);
            }
            const uint32_t f4_idx = i << 1;
            auto dot_row = [&](uint32_t r, float& acc) {
                G_CPTR(float4) fn_v = reinterpret_cast<G_CPTR(float4)>(fn + static_cast<uint64_t>(r) * flat_dim);
                const float4 f0 = fn_v[f4_idx + 0u];
                const float4 f1 = fn_v[f4_idx + 1u];
                acc = fmaf(sf[0], f0.x, acc); acc = fmaf(sf[1], f0.y, acc);
                acc = fmaf(sf[2], f0.z, acc); acc = fmaf(sf[3], f0.w, acc);
                acc = fmaf(sf[4], f1.x, acc); acc = fmaf(sf[5], f1.y, acc);
                acc = fmaf(sf[6], f1.z, acc); acc = fmaf(sf[7], f1.w, acc);
            };
            if (0u < n_mix) dot_row(0u, d0);
            if (1u < n_mix) dot_row(1u, d1);
            if (2u < n_mix) dot_row(2u, d2);
            if (3u < n_mix) dot_row(3u, d3);
            if (4u < n_mix) dot_row(4u, d4);
            if (5u < n_mix) dot_row(5u, d5);
            if (6u < n_mix) dot_row(6u, d6);
            if (7u < n_mix) dot_row(7u, d7);
        }

        const float w_sq = hix2_kir::wave_sum_f32(sq);
        if (lane == 0u) s_red[wave] = w_sq;
        __syncthreads();
        if (tid == 0u) {
            float tot = 0.0f;
            #pragma unroll
            for (uint32_t w = 0u; w < 8u; ++w) tot += s_red[w];
            s_inv_rms = rsqrtf(tot / static_cast<float>(flat_dim) + a.rms_eps);
        }
        __syncthreads();

        const float inv_rms = s_inv_rms;
        auto finish_row = [&](uint32_t r, float d_val) {
            const float wd = hix2_kir::wave_sum_f32(d_val);
            if (lane == 0u) s_red[wave] = wd;
            __syncthreads();
            if (tid == 0u) {
                float tot = 0.0f;
                #pragma unroll
                for (uint32_t w = 0u; w < 8u; ++w) tot += s_red[w];
                const float dot = tot * inv_rms;
                if (r < a.hc_mult) {
                    s_pre[r] = hix2_kir::sigmoid_f32(dot * scale[0] + base[r]) + a.hc_eps;
                } else {
                    const float pv = a.hc_magnitude * hix2_kir::sigmoid_f32(dot * scale[1] + base[r]) + a.hc_eps;
                    reinterpret_cast<G_PTR(float)>(a.post_f32_va)[static_cast<uint64_t>(m) * a.hc_mult + (r - a.hc_mult)] = pv;
                }
            }
            __syncthreads();
        };
        if (0u < n_mix) finish_row(0u, d0);
        if (1u < n_mix) finish_row(1u, d1);
        if (2u < n_mix) finish_row(2u, d2);
        if (3u < n_mix) finish_row(3u, d3);
        if (4u < n_mix) finish_row(4u, d4);
        if (5u < n_mix) finish_row(5u, d5);
        if (6u < n_mix) finish_row(6u, d6);
        if (7u < n_mix) finish_row(7u, d7);

        // Vectorized weighted stream sum -> out[m, hidden].
        const uint32_t hid_v8 = a.hidden >> 3;
        G_PTR(uint4) out_v = reinterpret_cast<G_PTR(uint4)>(
            reinterpret_cast<G_PTR(uint16_t)>(a.out_va) + static_cast<uint64_t>(m) * a.hidden);
        for (uint32_t i = tid; i < hid_v8; i += 256u) {
            float acc[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
            for (uint32_t c = 0u; c < a.hc_mult; ++c) {
                const float pc = s_pre[c];
                const uint4 sv = st_v[c * hid_v8 + i];
                const uint32_t sw[4] = { sv.x, sv.y, sv.z, sv.w };
                #pragma unroll
                for (uint32_t k = 0u; k < 4u; ++k) {
                    acc[2u * k + 0u] = fmaf(pc, hix2_kir::f16_bits_to_f32(static_cast<uint16_t>(sw[k] & 0xFFFFu)), acc[2u * k + 0u]);
                    acc[2u * k + 1u] = fmaf(pc, hix2_kir::f16_bits_to_f32(static_cast<uint16_t>(sw[k] >> 16)), acc[2u * k + 1u]);
                }
            }
            out_v[i] = make_uint4(
                hix2_kir::pack_h2_bits_rn(acc[0], acc[1]),
                hix2_kir::pack_h2_bits_rn(acc[2], acc[3]),
                hix2_kir::pack_h2_bits_rn(acc[4], acc[5]),
                hix2_kir::pack_h2_bits_rn(acc[6], acc[7]));
        }
        return;
    }

    // 1. Generic fallback: unweighted inv_rms over flattened streams.
    float sq = 0.0f;
    for (uint32_t d = tid; d < flat_dim; d += 256u) {
        const float v = hix2_kir::f16_bits_to_f32(st[d]);
        sq = fmaf(v, v, sq);
    }
    const float w_sq = hix2_kir::wave_sum_f32(sq);
    if (lane == 0u) s_red[wave] = w_sq;
    __syncthreads();
    if (tid == 0u) {
        float tot = 0.0f;
        #pragma unroll
        for (uint32_t w = 0u; w < 8u; ++w) tot += s_red[w];
        s_inv_rms = rsqrtf(tot / static_cast<float>(flat_dim) + a.rms_eps);
    }
    __syncthreads();

    // 2. One wave per mix row (2 * hc_mult <= 8).
    const float inv_rms = s_inv_rms;
    if (wave < n_mix) {
        G_CPTR(float) fn_row = fn + static_cast<uint64_t>(wave) * flat_dim;
        float dot = 0.0f;
        for (uint32_t d = lane; d < flat_dim; d += 32u) {
            dot = fmaf(hix2_kir::f16_bits_to_f32(st[d]), fn_row[d], dot);
        }
        dot = hix2_kir::wave_sum_f32(dot) * inv_rms;
        if (lane == 0u) {
            if (wave < a.hc_mult) {
                s_pre[wave] = hix2_kir::sigmoid_f32(dot * scale[0] + base[wave]) + a.hc_eps;
            } else {
                const float pv = a.hc_magnitude * hix2_kir::sigmoid_f32(dot * scale[1] + base[wave]) + a.hc_eps;
                reinterpret_cast<G_PTR(float)>(a.post_f32_va)[static_cast<uint64_t>(m) * a.hc_mult + (wave - a.hc_mult)] = pv;
            }
        }
    }
    __syncthreads();

    // 3. Weighted stream sum -> out[m, hidden].
    G_PTR(uint16_t) out = reinterpret_cast<G_PTR(uint16_t)>(a.out_va) + static_cast<uint64_t>(m) * a.hidden;
    for (uint32_t d = tid; d < a.hidden; d += 256u) {
        float acc = 0.0f;
        for (uint32_t c = 0u; c < a.hc_mult; ++c) {
            acc = fmaf(s_pre[c], hix2_kir::f16_bits_to_f32(st[static_cast<uint64_t>(c) * a.hidden + d]), acc);
        }
        out[d] = hix2_kir::f32_to_f16_bits_rn(acc);
    }
}

// iHC post-add: streams[m, c, d] = post[m, c] * sub_out[m, d] + streams[m, c, d]
// Vectorized uint4 (FP16x8) path when hidden % 8 == 0 and 16B-aligned.
// Grid: (((hidden / 8) + 255) / 256, m_tokens, 1) when aligned, else ((hidden + 255) / 256, m_tokens, 1); Block: (256, 1, 1)
extern "C" __global__ __launch_bounds__(256)
void hix2_hy41_ihc_post_add(Hix2Hy41IhcArgs a) {
    const uint32_t m = static_cast<uint32_t>(blockIdx.y);
    if (m >= a.m_tokens) return;
    const uint32_t d = static_cast<uint32_t>(blockIdx.x) * 256u + static_cast<uint32_t>(threadIdx.x);
    G_CPTR(float) post = reinterpret_cast<G_CPTR(float)>(a.post_f32_va) + static_cast<uint64_t>(m) * a.hc_mult;
    if (((a.hidden & 7u) == 0u) && (((a.out_va | a.streams_va) & 15ull) == 0ull)) {
        const uint32_t hid_v8 = a.hidden >> 3;
        if (d >= hid_v8) return;
        const uint4 sub_q = reinterpret_cast<G_CPTR(uint4)>(a.out_va)[static_cast<uint64_t>(m) * hid_v8 + d];
        const uint32_t sw[4] = { sub_q.x, sub_q.y, sub_q.z, sub_q.w };
        float sf[8];
        #pragma unroll
        for (uint32_t k = 0u; k < 4u; ++k) {
            sf[2u * k + 0u] = hix2_kir::f16_bits_to_f32(static_cast<uint16_t>(sw[k] & 0xFFFFu));
            sf[2u * k + 1u] = hix2_kir::f16_bits_to_f32(static_cast<uint16_t>(sw[k] >> 16));
        }
        G_PTR(uint4) st_v = reinterpret_cast<G_PTR(uint4)>(a.streams_va) +
            static_cast<uint64_t>(m) * a.hc_mult * hid_v8;
        for (uint32_t c = 0u; c < a.hc_mult; ++c) {
            const float pc = post[c];
            const uint64_t idx = static_cast<uint64_t>(c) * hid_v8 + d;
            const uint4 rq = st_v[idx];
            const uint32_t rw[4] = { rq.x, rq.y, rq.z, rq.w };
            uint32_t ow[4];
            #pragma unroll
            for (uint32_t k = 0u; k < 4u; ++k) {
                const float r0 = hix2_kir::f16_bits_to_f32(static_cast<uint16_t>(rw[k] & 0xFFFFu));
                const float r1 = hix2_kir::f16_bits_to_f32(static_cast<uint16_t>(rw[k] >> 16));
                ow[k] = hix2_kir::pack_h2_bits_rn(fmaf(pc, sf[2u * k + 0u], r0), fmaf(pc, sf[2u * k + 1u], r1));
            }
            st_v[idx] = make_uint4(ow[0], ow[1], ow[2], ow[3]);
        }
        return;
    }
    if (d >= a.hidden) return;
    const float sub_v = hix2_kir::f16_bits_to_f32(
        reinterpret_cast<G_CPTR(uint16_t)>(a.out_va)[static_cast<uint64_t>(m) * a.hidden + d]);
    G_PTR(uint16_t) st = reinterpret_cast<G_PTR(uint16_t)>(a.streams_va) +
        static_cast<uint64_t>(m) * a.hc_mult * a.hidden;

    for (uint32_t c = 0u; c < a.hc_mult; ++c) {
        const uint64_t idx = static_cast<uint64_t>(c) * a.hidden + d;
        const float res = hix2_kir::f16_bits_to_f32(st[idx]);
        st[idx] = hix2_kir::f32_to_f16_bits_rn(fmaf(post[c], sub_v, res));
    }
}

// Final hc_head collapse: pre = sigmoid(mixes * scale[0] + base) + hc_eps, out = sum_c pre[c] * streams[c].
// Grid: (m_tokens, 1, 1), Block: (256, 1, 1)
extern "C" __global__ __launch_bounds__(256)
void hix2_hy41_ihc_head_collapse(Hix2Hy41IhcArgs a) {
    const uint32_t m = static_cast<uint32_t>(blockIdx.x);
    if (m >= a.m_tokens) return;
    const uint32_t tid = static_cast<uint32_t>(threadIdx.x);
    const uint32_t wave = tid >> 5;
    const uint32_t lane = tid & 31u;
    const uint32_t flat_dim = a.hc_mult * a.hidden;

    __shared__ float s_red[8];
    __shared__ float s_inv_rms;
    __shared__ float s_pre[8];

    G_CPTR(uint16_t) st = reinterpret_cast<G_CPTR(uint16_t)>(a.streams_va) + static_cast<uint64_t>(m) * flat_dim;
    G_CPTR(float) fn = reinterpret_cast<G_CPTR(float)>(a.fn_f32_va);
    G_CPTR(float) base = reinterpret_cast<G_CPTR(float)>(a.base_f32_va);
    const float sc0 = reinterpret_cast<G_CPTR(float)>(a.scale_f32_va)[0];

    float sq = 0.0f;
    for (uint32_t d = tid; d < flat_dim; d += 256u) {
        const float v = hix2_kir::f16_bits_to_f32(st[d]);
        sq = fmaf(v, v, sq);
    }
    const float w_sq = hix2_kir::wave_sum_f32(sq);
    if (lane == 0u) s_red[wave] = w_sq;
    __syncthreads();
    if (tid == 0u) {
        float tot = 0.0f;
        #pragma unroll
        for (uint32_t w = 0u; w < 8u; ++w) tot += s_red[w];
        s_inv_rms = rsqrtf(tot / static_cast<float>(flat_dim) + a.rms_eps);
    }
    __syncthreads();

    if (wave < a.hc_mult) {
        G_CPTR(float) fn_row = fn + static_cast<uint64_t>(wave) * flat_dim;
        float dot = 0.0f;
        for (uint32_t d = lane; d < flat_dim; d += 32u) {
            dot = fmaf(hix2_kir::f16_bits_to_f32(st[d]), fn_row[d], dot);
        }
        dot = hix2_kir::wave_sum_f32(dot) * s_inv_rms;
        if (lane == 0u) s_pre[wave] = hix2_kir::sigmoid_f32(dot * sc0 + base[wave]) + a.hc_eps;
    }
    __syncthreads();

    G_PTR(uint16_t) out = reinterpret_cast<G_PTR(uint16_t)>(a.out_va) + static_cast<uint64_t>(m) * a.hidden;
    for (uint32_t d = tid; d < a.hidden; d += 256u) {
        float acc = 0.0f;
        for (uint32_t c = 0u; c < a.hc_mult; ++c) {
            acc = fmaf(s_pre[c], hix2_kir::f16_bits_to_f32(st[static_cast<uint64_t>(c) * a.hidden + d]), acc);
        }
        out[d] = hix2_kir::f32_to_f16_bits_rn(acc);
    }
}
