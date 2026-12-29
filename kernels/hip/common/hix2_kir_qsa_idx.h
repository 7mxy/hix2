#pragma once
// HIX2-KIR compressed-key indexer Q/K prep + optional single-token ring commit (D=128).

#include "hix2_common.h"

namespace hix2_kir {

template <bool CommitRing, typename RopeFn>
__device__ __forceinline__ void kir_qsa_idx_prep_d128(
    uint64_t qk_idx_va,
    uint64_t q_ln_w_va,
    uint64_t k_ln_w_va,
    uint64_t q_out_va,
    uint64_t k_raw_ring_va,
    uint64_t k_comp_va,
    uint32_t m_tokens,
    uint32_t pos_start,
    uint32_t idx_n_heads,
    uint32_t compress_ratio,
    uint32_t rotary_dim,
    float eps,
    RopeFn rope_fn) {
    const uint32_t t = static_cast<uint32_t>(blockIdx.x);
    const uint32_t by = static_cast<uint32_t>(blockIdx.y);
    if (t >= m_tokens || by > idx_n_heads || rotary_dim > 128u || (rotary_dim & 1u) != 0u) return;

    const uint32_t tid = static_cast<uint32_t>(threadIdx.x);
    const int wave = static_cast<int>(tid >> 5);
    const int lane = static_cast<int>(tid & 31u);
    const uint32_t pos = pos_start + t;
    const uint32_t R = compress_ratio;
    const uint64_t in_row_stride = static_cast<uint64_t>(idx_n_heads + 1u) * 128u;
    const uint32_t half = rotary_dim >> 1;
    const bool a0 = (tid < half) || (tid >= rotary_dim);
    const bool a1 = (tid < half);
    const uint32_t idx0 = tid;
    const uint32_t idx1 = tid + half;

    __shared__ float s_red[4];

    if (by < idx_n_heads) {
        G_CPTR(uint16_t) q_ptr = reinterpret_cast<G_CPTR(uint16_t)>(qk_idx_va) +
                                 static_cast<uint64_t>(t) * in_row_stride + static_cast<uint64_t>(by) * 128u;
        G_CPTR(uint16_t) nw = reinterpret_cast<G_CPTR(uint16_t)>(q_ln_w_va);
        G_PTR(uint16_t) q_out = reinterpret_cast<G_PTR(uint16_t)>(q_out_va) +
                                (static_cast<uint64_t>(t) * idx_n_heads + by) * 128u;

        const float x0 = a0 ? hix2_h_bits2f(q_ptr[idx0]) : 0.0f;
        const float x1 = a1 ? hix2_h_bits2f(q_ptr[idx1]) : 0.0f;
        const float inv_rms = rsqrtf(hix2_block_sum_128_f32(x0 * x0 + x1 * x1, wave, lane, s_red) / 128.0f + eps);
        float r0 = a0 ? hix2_round_f16_f((x0 * inv_rms) * (1.0f + hix2_h_bits2f(nw[idx0]))) : 0.0f;
        float r1 = a1 ? hix2_round_f16_f((x1 * inv_rms) * (1.0f + hix2_h_bits2f(nw[idx1]))) : 0.0f;
        rope_fn(tid, pos, r0, r1);
        if (a0) q_out[idx0] = hix2_f2h_bits(r0);
        if (a1) q_out[idx1] = hix2_f2h_bits(r1);
    } else {
        G_CPTR(uint16_t) qk_base = reinterpret_cast<G_CPTR(uint16_t)>(qk_idx_va) + static_cast<uint64_t>(idx_n_heads) * 128u;
        G_PTR(uint16_t) ring_base = reinterpret_cast<G_PTR(uint16_t)>(k_raw_ring_va);
        if ((pos % R) != (R - 1u)) {
            if constexpr (CommitRing) {
                if (m_tokens == 1u) {
                    ring_base[static_cast<uint64_t>(pos % R) * 128u + tid] = qk_base[tid];
                }
            }
            return;
        }
        const uint32_t blk = pos / R;
        const uint32_t blk_start_pos = blk * R;
        G_CPTR(uint16_t) kw = reinterpret_cast<G_CPTR(uint16_t)>(k_ln_w_va);
        G_PTR(uint16_t) k_comp = reinterpret_cast<G_PTR(uint16_t)>(k_comp_va) + static_cast<uint64_t>(blk) * 128u;

        float mean0 = 0.0f;
        float mean1 = 0.0f;
        for (uint32_t u = 0u; u < R; ++u) {
            const uint32_t pu = blk_start_pos + u;
            if (pu >= pos_start) {
                G_CPTR(uint16_t) row = qk_base + static_cast<uint64_t>(pu - pos_start) * in_row_stride;
                if (a0) mean0 += hix2_h_bits2f(row[idx0]);
                if (a1) mean1 += hix2_h_bits2f(row[idx1]);
            } else {
                G_CPTR(uint16_t) row = ring_base + static_cast<uint64_t>(u) * 128u;
                if (a0) mean0 += hix2_h_bits2f(row[idx0]);
                if (a1) mean1 += hix2_h_bits2f(row[idx1]);
            }
        }
        const float k0 = a0 ? hix2_round_f16_f(mean0 / static_cast<float>(R)) : 0.0f;
        const float k1 = a1 ? hix2_round_f16_f(mean1 / static_cast<float>(R)) : 0.0f;
        const float inv_rms = rsqrtf(hix2_block_sum_128_f32(k0 * k0 + k1 * k1, wave, lane, s_red) / 128.0f + eps);
        float r0 = a0 ? hix2_round_f16_f((k0 * inv_rms) * (1.0f + hix2_h_bits2f(kw[idx0]))) : 0.0f;
        float r1 = a1 ? hix2_round_f16_f((k1 * inv_rms) * (1.0f + hix2_h_bits2f(kw[idx1]))) : 0.0f;
        // CRITICAL: RoPE uses the FIRST token position of the compressed block.
        rope_fn(tid, blk_start_pos, r0, r1);
        if (a0) k_comp[idx0] = hix2_f2h_bits(r0);
        if (a1) k_comp[idx1] = hix2_f2h_bits(r1);
    }
}

}  // namespace hix2_kir
