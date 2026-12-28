// HIX2-KIR: Hy4.1-Flash Gated MLA, Learnable Sink, Interleaved 3D MRoPE, and RMSNorm
// 100% HIX2-KIR: Wave32, zero #ifdef HIX2_RDNA*, zero raw ISA, zero flat_load_/flat_store_.

#include "hix2_abi.h"
#include "hix2_common.h"
#include "hix2_kir_mall.h"
#include "hix2_kir_math.h"
#include "hix2_kir_mma.h"
#include "hix2_kir_reduce.h"

// Interleaved 3D MRoPE (adjacent-pair GLM-style) on trailing `rope_dim` (64) channels.
// pos3d layout: [3, m_tokens] (T, H, W).
// Grid: (m_tokens * n_heads, 1, 1), Block: (32, 1, 1)  (1 lane per pair for rope_dim=64)
extern "C" __global__ __launch_bounds__(32)
void hix2_hy41_mrope_interleaved_tail64(Hix2Hy41MropeArgs a) {
    const uint32_t row = static_cast<uint32_t>(blockIdx.x);
    const uint32_t total = a.m_tokens * a.n_heads;
    if (row >= total) return;
    const uint32_t m = row / a.n_heads;
    const uint32_t pair = static_cast<uint32_t>(threadIdx.x);
    const uint32_t half_r = a.rope_dim >> 1;
    if (pair >= half_r) return;

    G_CPTR(int32_t) pos3d = reinterpret_cast<G_CPTR(int32_t)>(a.pos3d_i32_va);
    int32_t pos = pos3d[m];
    if ((pair % 3u) == 1u && pair < a.sec_h * 3u) {
        pos = pos3d[a.m_tokens + m];
    } else if ((pair % 3u) == 2u && pair < a.sec_w * 3u) {
        pos = pos3d[2u * a.m_tokens + m];
    }

    const float freq = static_cast<float>(pos) * reinterpret_cast<G_CPTR(float)>(a.inv_freq_f32_va)[pair];
    const float c = cosf(freq);
    const float s = sinf(freq);

    const uint32_t nope = a.head_dim - a.rope_dim;
    G_PTR(uint16_t) x = reinterpret_cast<G_PTR(uint16_t)>(a.x_va) + static_cast<uint64_t>(row) * a.head_dim + nope;
    const float x0 = hix2_kir::f16_bits_to_f32(x[2u * pair + 0u]);
    const float x1 = hix2_kir::f16_bits_to_f32(x[2u * pair + 1u]);
    x[2u * pair + 0u] = hix2_kir::f32_to_f16_bits_rn(fmaf(x0, c, -x1 * s));
    x[2u * pair + 1u] = hix2_kir::f32_to_f16_bits_rn(fmaf(x1, c, x0 * s));
}

// Absorbed Q projection (M-tiled + split-K_out across CUs, 100% coalesced 256B loads):
//   q_abs[m, h, l] = sum_d q_nope[m, h, d] * W_kc[h, d, l].
// kv_b layout: [n_heads, qk_nope + v_dim, kv_lora].
// Grid: (n_heads * ((kv_lora + 127) / 128), (m_tokens + 7) / 8, 1), Block: (128, 1, 1)
extern "C" __global__ __launch_bounds__(128)
void hix2_hy41_mla_absorb_q(Hix2Hy41MlaArgs a) {
    const uint32_t kv_splits = (a.kv_lora + 127u) >> 7;
    const uint32_t hx = static_cast<uint32_t>(blockIdx.x);
    const uint32_t h = hx / kv_splits;
    const uint32_t ks = hx - h * kv_splits;
    const uint32_t m0 = static_cast<uint32_t>(blockIdx.y) * 8u;
    if (h >= a.n_heads || m0 >= a.m_tokens) return;
    const uint32_t tid = static_cast<uint32_t>(threadIdx.x);
    const uint32_t col = ks * 128u + tid;

    const uint32_t n_m = ((a.m_tokens - m0) < 8u) ? (a.m_tokens - m0) : 8u;
    G_CPTR(uint16_t) wkc = reinterpret_cast<G_CPTR(uint16_t)>(a.kv_b_va) +
        static_cast<uint64_t>(h) * (a.qk_nope + a.v_dim) * a.kv_lora;

    float acc[8] = { 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f };

    __shared__ float s_qn[8][193];
    const uint32_t total_qn = n_m * a.qk_nope;
    G_CPTR(uint16_t) qn_base = reinterpret_cast<G_CPTR(uint16_t)>(a.q_nope_va);
    for (uint32_t i = tid; i < total_qn; i += 128u) {
        const uint32_t rm = i / a.qk_nope;
        const uint32_t kd = i % a.qk_nope;
        const uint32_t mh = (m0 + rm) * a.n_heads + h;
        s_qn[rm][kd] = hix2_kir::f16_bits_to_f32(qn_base[static_cast<uint64_t>(mh) * a.qk_nope + kd]);
    }
    __syncthreads();

    if (col < a.kv_lora) {
        for (uint32_t d = 0u; d < a.qk_nope; ++d) {
            const float w = hix2_bf16_bits2f(wkc[static_cast<uint64_t>(d) * a.kv_lora + col]);
            #pragma unroll
            for (uint32_t rm = 0u; rm < 8u; ++rm) {
                if (rm < n_m) {
                    acc[rm] = fmaf(s_qn[rm][d], w, acc[rm]);
                }
            }
        }
        G_PTR(uint16_t) qabs_base = reinterpret_cast<G_PTR(uint16_t)>(a.q_abs_va);
        #pragma unroll
        for (uint32_t rm = 0u; rm < 8u; ++rm) {
            if (rm < n_m) {
                const uint32_t mh = (m0 + rm) * a.n_heads + h;
                qabs_base[static_cast<uint64_t>(mh) * a.kv_lora + col] = hix2_kir::f32_to_f16_bits_rn(acc[rm]);
            }
        }
    }
}

// Shared 8-wave online softmax MLA attention body for both single-CTA sparse_attn
// and multi-CTA sparse_attn_split (zero duplicated math between FP16, coalesced INT8,
// and generic fallback paths).
static constexpr uint32_t kHy41MlaSplitStride = 514u;  // [m_s, l_s, acc_s[0..511]]

static __device__ __forceinline__ int32_t hy41_mla_resolve_phys(
    uint32_t ki,
    G_CPTR(int32_t) idx_row,
    bool causal_ring_auto,
    uint32_t ring_cap,
    uint32_t ring_start_pos,
    uint32_t ring_base,
    uint32_t is_ring,
    uint32_t k_len) {
    if (idx_row != nullptr) {
        return idx_row[ki];
    }
    if (causal_ring_auto) {
        return static_cast<int32_t>((ring_start_pos + ki) % ring_cap);
    }
    if (is_ring != 0u && k_len > 0u) {
        const uint32_t off = ring_base + ki;
        return static_cast<int32_t>((off >= k_len) ? (off - k_len) : off);
    }
    return static_cast<int32_t>(ki);
}

static __device__ __forceinline__ void hy41_mla_attn_core(
    uint64_t q_abs_va,
    uint64_t q_rope_va,
    uint64_t kv_cache_va,
    uint64_t indices_i32_va,
    uint64_t sink_f32_va,
    uint64_t out_va,
    uint64_t kv_scale_va,
    uint32_t m_tokens,
    uint32_t n_heads,
    uint32_t k_len,
    uint32_t kv_lora,
    uint32_t qk_rope,
    float scale,
    uint32_t is_ring,
    uint32_t ring_start,
    uint32_t kv_is_int8,
    uint32_t pad0,
    uint32_t h,
    uint32_t m,
    uint32_t ki_start,
    uint32_t ki_stride,
    G_PTR(float) partial_out) {
    (void)m_tokens;
    const uint32_t tid = static_cast<uint32_t>(threadIdx.x);
    const uint32_t wave = tid >> 5;
    const uint32_t lane = tid & 31u;
    const uint32_t kv_stride = kv_lora + qk_rope;
    const uint32_t mh = m * n_heads + h;

    const bool is_i8 = (kv_is_int8 != 0u) && (kv_scale_va != 0ull);
    const bool fast_512_f16 = (!is_i8) && (kv_lora == 512u) && (qk_rope == 64u) &&
        ((kv_cache_va & 15ull) == 0ull);
    const bool fast_512_i8 = is_i8 && (kv_lora == 512u) && (qk_rope == 64u) &&
        ((kv_cache_va & 15ull) == 0ull);

    G_CPTR(uint16_t) q_abs = reinterpret_cast<G_CPTR(uint16_t)>(q_abs_va) + static_cast<uint64_t>(mh) * kv_lora;
    G_CPTR(uint16_t) q_rope = reinterpret_cast<G_CPTR(uint16_t)>(q_rope_va) + static_cast<uint64_t>(mh) * qk_rope;
    G_CPTR(uint16_t) kv_cache_f16 = reinterpret_cast<G_CPTR(uint16_t)>(kv_cache_va);
    G_CPTR(int8_t) kv_cache_i8 = reinterpret_cast<G_CPTR(int8_t)>(kv_cache_va);
    G_CPTR(uint16_t) kv_scales = reinterpret_cast<G_CPTR(uint16_t)>(kv_scale_va);
    G_CPTR(int32_t) idx_row = (indices_i32_va != 0ull)
        ? (reinterpret_cast<G_CPTR(int32_t)>(indices_i32_va) + static_cast<uint64_t>(m) * k_len)
        : nullptr;

    const bool causal_ring_auto = (idx_row == nullptr && is_ring != 0u && pad0 > 0u);
    const uint32_t ring_cap = causal_ring_auto ? pad0 : k_len;
    const uint32_t ring_cur_pos = causal_ring_auto ? (ring_start + m) : 0u;
    const uint32_t ring_avail = causal_ring_auto
        ? (((ring_cur_pos + 1u) < k_len) ? (ring_cur_pos + 1u) : k_len)
        : k_len;
    const uint32_t ring_start_pos = causal_ring_auto ? ((ring_cur_pos + 1u) - ring_avail) : 0u;
    const uint32_t ring_base = (!causal_ring_auto && idx_row == nullptr && is_ring != 0u && k_len > 0u)
        ? ((ring_start < k_len) ? ring_start : (ring_start % k_len))
        : 0u;

    __shared__ float s_m_w[8];
    __shared__ float s_l_w[8];
    __shared__ float s_acc[8][513];

    float m_w = -3.402823466e+38f;
    float l_w = 0.0f;

    if (fast_512_f16) {
        // Coalesced lane layout: k0 -> d in [0, 256) at lane*8, k1 -> d in [256, 512) at 256+lane*8.
        uint32_t qr_h2[8];
        float acc[16];
        #pragma unroll
        for (uint32_t i = 0u; i < 16u; ++i) acc[i] = 0.0f;
        #pragma unroll
        for (uint32_t p = 0u; p < 4u; ++p) {
            const uint32_t d0 = lane * 8u + p * 2u;
            const uint32_t d1 = 256u + lane * 8u + p * 2u;
            qr_h2[p] = static_cast<uint32_t>(q_abs[d0]) | (static_cast<uint32_t>(q_abs[d0 + 1u]) << 16);
            qr_h2[4u + p] = static_cast<uint32_t>(q_abs[d1]) | (static_cast<uint32_t>(q_abs[d1 + 1u]) << 16);
        }
        const uint32_t r0 = lane * 2u;
        const uint32_t qrope_h2 = static_cast<uint32_t>(q_rope[r0]) | (static_cast<uint32_t>(q_rope[r0 + 1u]) << 16);

        for (uint32_t ki = ki_start; ki < ring_avail; ki += ki_stride) {
            const int32_t phys = hy41_mla_resolve_phys(
                ki, idx_row, causal_ring_auto, ring_cap, ring_start_pos, ring_base, is_ring, k_len);
            if (phys < 0) continue;
            const uint64_t row_off = static_cast<uint64_t>(static_cast<uint32_t>(phys)) * kv_stride;
            // L3-cached coalesced loads: all 8/16 heads share the same KV rows in the 128 MiB MALL.
            G_CPTR(hix2_kir::kir_u32x4) kv_v4 = reinterpret_cast<G_CPTR(hix2_kir::kir_u32x4)>(kv_cache_f16 + row_off);
            const hix2_kir::kir_u32x4 k0 = kv_v4[lane];
            const hix2_kir::kir_u32x4 k1 = kv_v4[lane + 32u];
            const uint32_t kr = reinterpret_cast<G_CPTR(uint32_t)>(kv_cache_f16 + row_off + 512u)[lane];

            float dot = 0.0f;
            dot = hix2_kir::kir_dot2_f16(qr_h2[0], k0[0], dot);
            dot = hix2_kir::kir_dot2_f16(qr_h2[1], k0[1], dot);
            dot = hix2_kir::kir_dot2_f16(qr_h2[2], k0[2], dot);
            dot = hix2_kir::kir_dot2_f16(qr_h2[3], k0[3], dot);
            dot = hix2_kir::kir_dot2_f16(qr_h2[4], k1[0], dot);
            dot = hix2_kir::kir_dot2_f16(qr_h2[5], k1[1], dot);
            dot = hix2_kir::kir_dot2_f16(qr_h2[6], k1[2], dot);
            dot = hix2_kir::kir_dot2_f16(qr_h2[7], k1[3], dot);
            dot = hix2_kir::kir_dot2_f16(qrope_h2, kr, dot);

            const float logit = hix2_kir::wave_sum_f32(dot) * scale;
            const float m_new = fmaxf(m_w, logit);
            const float alpha = hw_exp2_f32((m_w - m_new) * hix2_kir::kLog2e);
            const float w_cur = hw_exp2_f32((logit - m_new) * hix2_kir::kLog2e);
            m_w = m_new;
            l_w = fmaf(l_w, alpha, w_cur);
            #pragma unroll
            for (uint32_t p = 0u; p < 4u; ++p) {
                acc[2u * p + 0u] = fmaf(w_cur, hix2_kir::f16_bits_to_f32(static_cast<uint16_t>(k0[p] & 0xFFFFu)), acc[2u * p + 0u] * alpha);
                acc[2u * p + 1u] = fmaf(w_cur, hix2_kir::f16_bits_to_f32(static_cast<uint16_t>(k0[p] >> 16)), acc[2u * p + 1u] * alpha);
                acc[8u + 2u * p + 0u] = fmaf(w_cur, hix2_kir::f16_bits_to_f32(static_cast<uint16_t>(k1[p] & 0xFFFFu)), acc[8u + 2u * p + 0u] * alpha);
                acc[8u + 2u * p + 1u] = fmaf(w_cur, hix2_kir::f16_bits_to_f32(static_cast<uint16_t>(k1[p] >> 16)), acc[8u + 2u * p + 1u] * alpha);
            }
        }
        #pragma unroll
        for (uint32_t i = 0u; i < 8u; ++i) {
            s_acc[wave][lane * 8u + i] = acc[i];
            s_acc[wave][256u + lane * 8u + i] = acc[8u + i];
        }
    } else if (fast_512_i8) {
        // Coalesced INT8 KV path (kv_stride = 576B, always 16B-aligned per row):
        // ONE 16B kir_u32x4 load + ONE uint16_t RoPE load per lane per row, register-cached
        // across QK and PV (eliminates 32x uncoalesced 1-byte global loads per row).
        float q_f32[16];
        float acc[16];
        #pragma unroll
        for (uint32_t i = 0u; i < 16u; ++i) {
            q_f32[i] = hix2_kir::f16_bits_to_f32(q_abs[lane * 16u + i]);
            acc[i] = 0.0f;
        }
        const uint32_t r0 = lane * 2u;
        const float qrope0 = hix2_kir::f16_bits_to_f32(q_rope[r0]);
        const float qrope1 = hix2_kir::f16_bits_to_f32(q_rope[r0 + 1u]);

        for (uint32_t ki = ki_start; ki < ring_avail; ki += ki_stride) {
            const int32_t phys = hy41_mla_resolve_phys(
                ki, idx_row, causal_ring_auto, ring_cap, ring_start_pos, ring_base, is_ring, k_len);
            if (phys < 0) continue;
            const uint64_t row_off = static_cast<uint64_t>(static_cast<uint32_t>(phys)) * 576ull;
            const float row_sc = hix2_kir::f16_bits_to_f32(kv_scales[static_cast<uint32_t>(phys)]);
            G_CPTR(hix2_kir::kir_u32x4) kv_v4 = reinterpret_cast<G_CPTR(hix2_kir::kir_u32x4)>(kv_cache_i8 + row_off);
            const hix2_kir::kir_u32x4 k_raw = kv_v4[lane];
            const uint16_t kr_u16 = *reinterpret_cast<G_CPTR(uint16_t)>(kv_cache_i8 + row_off + 512ull + r0);

            float dot = 0.0f;
            #pragma unroll
            for (uint32_t w = 0u; w < 4u; ++w) {
                const uint32_t word = k_raw[w];
                dot = fmaf(q_f32[w * 4u + 0u], static_cast<float>(static_cast<int8_t>(word & 0xFFu)), dot);
                dot = fmaf(q_f32[w * 4u + 1u], static_cast<float>(static_cast<int8_t>((word >> 8) & 0xFFu)), dot);
                dot = fmaf(q_f32[w * 4u + 2u], static_cast<float>(static_cast<int8_t>((word >> 16) & 0xFFu)), dot);
                dot = fmaf(q_f32[w * 4u + 3u], static_cast<float>(static_cast<int8_t>((word >> 24) & 0xFFu)), dot);
            }
            dot = fmaf(qrope0, static_cast<float>(static_cast<int8_t>(kr_u16 & 0xFFu)), dot);
            dot = fmaf(qrope1, static_cast<float>(static_cast<int8_t>((kr_u16 >> 8) & 0xFFu)), dot);

            const float logit = hix2_kir::wave_sum_f32(dot * row_sc) * scale;
            const float m_new = fmaxf(m_w, logit);
            const float alpha = hw_exp2_f32((m_w - m_new) * hix2_kir::kLog2e);
            const float w_cur = hw_exp2_f32((logit - m_new) * hix2_kir::kLog2e);
            m_w = m_new;
            l_w = fmaf(l_w, alpha, w_cur);
            const float w_sc = w_cur * row_sc;
            #pragma unroll
            for (uint32_t w = 0u; w < 4u; ++w) {
                const uint32_t word = k_raw[w];
                acc[w * 4u + 0u] = fmaf(w_sc, static_cast<float>(static_cast<int8_t>(word & 0xFFu)), acc[w * 4u + 0u] * alpha);
                acc[w * 4u + 1u] = fmaf(w_sc, static_cast<float>(static_cast<int8_t>((word >> 8) & 0xFFu)), acc[w * 4u + 1u] * alpha);
                acc[w * 4u + 2u] = fmaf(w_sc, static_cast<float>(static_cast<int8_t>((word >> 16) & 0xFFu)), acc[w * 4u + 2u] * alpha);
                acc[w * 4u + 3u] = fmaf(w_sc, static_cast<float>(static_cast<int8_t>((word >> 24) & 0xFFu)), acc[w * 4u + 3u] * alpha);
            }
        }
        #pragma unroll
        for (uint32_t i = 0u; i < 16u; ++i) {
            s_acc[wave][lane * 16u + i] = acc[i];
        }
    } else {
        float q_f32[16];
        float acc[16];
        #pragma unroll
        for (uint32_t i = 0u; i < 16u; ++i) {
            const uint32_t d = lane * 16u + i;
            q_f32[i] = (d < kv_lora) ? hix2_kir::f16_bits_to_f32(q_abs[d]) : 0.0f;
            acc[i] = 0.0f;
        }
        float qrope0 = 0.0f, qrope1 = 0.0f;
        if (lane * 2u < qk_rope) {
            const uint32_t r0 = lane * 2u;
            qrope0 = hix2_kir::f16_bits_to_f32(q_rope[r0]);
            qrope1 = (r0 + 1u < qk_rope) ? hix2_kir::f16_bits_to_f32(q_rope[r0 + 1u]) : 0.0f;
        }

        for (uint32_t ki = ki_start; ki < ring_avail; ki += ki_stride) {
            const int32_t phys = hy41_mla_resolve_phys(
                ki, idx_row, causal_ring_auto, ring_cap, ring_start_pos, ring_base, is_ring, k_len);
            if (phys < 0) continue;
            const uint64_t row_off = static_cast<uint64_t>(static_cast<uint32_t>(phys)) * kv_stride;
            float dot = 0.0f;

            if (is_i8) {
                const float row_sc = hix2_kir::f16_bits_to_f32(kv_scales[static_cast<uint32_t>(phys)]);
                G_CPTR(int8_t) kv_row_i8 = kv_cache_i8 + row_off;
                #pragma unroll
                for (uint32_t i = 0u; i < 16u; ++i) {
                    const uint32_t d = lane * 16u + i;
                    if (d < kv_lora) dot = fmaf(q_f32[i], static_cast<float>(kv_row_i8[d]), dot);
                }
                if (lane * 2u < qk_rope) {
                    const uint32_t r0 = lane * 2u;
                    dot = fmaf(qrope0, static_cast<float>(kv_row_i8[kv_lora + r0]), dot);
                    if (r0 + 1u < qk_rope) dot = fmaf(qrope1, static_cast<float>(kv_row_i8[kv_lora + r0 + 1u]), dot);
                }
                const float logit = hix2_kir::wave_sum_f32(dot * row_sc) * scale;
                const float m_new = fmaxf(m_w, logit);
                const float alpha = hw_exp2_f32((m_w - m_new) * hix2_kir::kLog2e);
                const float w_cur = hw_exp2_f32((logit - m_new) * hix2_kir::kLog2e);
                m_w = m_new;
                l_w = fmaf(l_w, alpha, w_cur);
                const float w_sc = w_cur * row_sc;
                #pragma unroll
                for (uint32_t i = 0u; i < 16u; ++i) {
                    const uint32_t d = lane * 16u + i;
                    if (d < kv_lora) acc[i] = fmaf(w_sc, static_cast<float>(kv_row_i8[d]), acc[i] * alpha);
                }
            } else {
                G_CPTR(uint16_t) kv_row = kv_cache_f16 + row_off;
                #pragma unroll
                for (uint32_t i = 0u; i < 16u; ++i) {
                    const uint32_t d = lane * 16u + i;
                    if (d < kv_lora) dot = fmaf(q_f32[i], hix2_kir::f16_bits_to_f32(kv_row[d]), dot);
                }
                if (lane * 2u < qk_rope) {
                    const uint32_t r0 = lane * 2u;
                    dot = fmaf(qrope0, hix2_kir::f16_bits_to_f32(kv_row[kv_lora + r0]), dot);
                    if (r0 + 1u < qk_rope) dot = fmaf(qrope1, hix2_kir::f16_bits_to_f32(kv_row[kv_lora + r0 + 1u]), dot);
                }
                const float logit = hix2_kir::wave_sum_f32(dot) * scale;
                const float m_new = fmaxf(m_w, logit);
                const float alpha = hw_exp2_f32((m_w - m_new) * hix2_kir::kLog2e);
                const float w_cur = hw_exp2_f32((logit - m_new) * hix2_kir::kLog2e);
                m_w = m_new;
                l_w = fmaf(l_w, alpha, w_cur);
                #pragma unroll
                for (uint32_t i = 0u; i < 16u; ++i) {
                    const uint32_t d = lane * 16u + i;
                    if (d < kv_lora) acc[i] = fmaf(w_cur, hix2_kir::f16_bits_to_f32(kv_row[d]), acc[i] * alpha);
                }
            }
        }
        #pragma unroll
        for (uint32_t i = 0u; i < 16u; ++i) {
            const uint32_t d = lane * 16u + i;
            if (d < 512u) s_acc[wave][d] = acc[i];
        }
    }

    if (lane == 0u) {
        s_m_w[wave] = m_w;
        s_l_w[wave] = l_w;
    }
    __syncthreads();

    if (partial_out != nullptr) {
        float g_m = -3.402823466e+38f;
        #pragma unroll
        for (uint32_t w = 0u; w < 8u; ++w) {
            if (s_l_w[w] > 0.0f) g_m = fmaxf(g_m, s_m_w[w]);
        }
        float g_l = 0.0f;
        float w_scale[8];
        #pragma unroll
        for (uint32_t w = 0u; w < 8u; ++w) {
            if (s_l_w[w] > 0.0f) {
                w_scale[w] = hw_exp2_f32((s_m_w[w] - g_m) * hix2_kir::kLog2e);
                g_l = fmaf(s_l_w[w], w_scale[w], g_l);
            } else {
                w_scale[w] = 0.0f;
            }
        }
        if (tid == 0u) {
            partial_out[0] = g_m;
            partial_out[1] = g_l;
        }
        for (uint32_t d = tid; d < kv_lora && d < 512u; d += 256u) {
            float sum = 0.0f;
            #pragma unroll
            for (uint32_t w = 0u; w < 8u; ++w) {
                sum = fmaf(s_acc[w][d], w_scale[w], sum);
            }
            partial_out[2u + d] = sum;
        }
        return;
    }

    const bool has_sink = (sink_f32_va != 0ull);
    const float sink_v = has_sink ? reinterpret_cast<G_CPTR(float)>(sink_f32_va)[h] : -3.402823466e+38f;
    float g_m = sink_v;
    #pragma unroll
    for (uint32_t w = 0u; w < 8u; ++w) {
        if (s_l_w[w] > 0.0f) g_m = fmaxf(g_m, s_m_w[w]);
    }
    float g_l = has_sink ? hw_exp2_f32((sink_v - g_m) * hix2_kir::kLog2e) : 0.0f;
    float w_scale[8];
    #pragma unroll
    for (uint32_t w = 0u; w < 8u; ++w) {
        if (s_l_w[w] > 0.0f) {
            w_scale[w] = hw_exp2_f32((s_m_w[w] - g_m) * hix2_kir::kLog2e);
            g_l = fmaf(s_l_w[w], w_scale[w], g_l);
        } else {
            w_scale[w] = 0.0f;
        }
    }
    const float inv_l = (g_l > 0.0f) ? (1.0f / g_l) : 0.0f;
    G_PTR(uint16_t) out = reinterpret_cast<G_PTR(uint16_t)>(out_va) + static_cast<uint64_t>(mh) * kv_lora;
    for (uint32_t d = tid; d < kv_lora && d < 512u; d += 256u) {
        float sum = 0.0f;
        #pragma unroll
        for (uint32_t w = 0u; w < 8u; ++w) {
            sum = fmaf(s_acc[w][d], w_scale[w], sum);
        }
        out[d] = hix2_kir::f32_to_f16_bits_rn(sum * inv_l);
    }
}

// Absorbed Gated-MLA online softmax attention with learnable sink s_aux in LSE.
// Zero-barrier 8-wave split-K: each wave runs independent online softmax over
// ki = wave, wave + 8, ... using register-cached q_abs + uint4 coalesced KV loads,
// then ONE __syncthreads() merges the 8 waves + sink.
// Grid: (n_heads, m_tokens, 1), Block: (256, 1, 1)
extern "C" __global__ __launch_bounds__(256)
void hix2_hy41_mla_sparse_attn(Hix2Hy41MlaArgs a) {
    const uint32_t h = static_cast<uint32_t>(blockIdx.x);
    const uint32_t m = static_cast<uint32_t>(blockIdx.y);
    if (h >= a.n_heads || m >= a.m_tokens) return;
    const uint32_t wave = static_cast<uint32_t>(threadIdx.x) >> 5;
    hy41_mla_attn_core(
        a.q_abs_va, a.q_rope_va, a.kv_cache_va, a.indices_i32_va, a.sink_f32_va,
        a.out_va, a.kv_scale_va, a.m_tokens, a.n_heads, a.k_len, a.kv_lora, a.qk_rope,
        a.scale, a.is_ring, a.ring_start, a.kv_is_int8, a.pad0,
        h, m, wave, 8u, nullptr);
}

// Multi-CTA split-K MLA attention pass (saturates CUs on TP=2/4 long-context decode).
// Partial layout per (m, h, split): [m_s, l_s, acc_s[0..511]] (514 floats).
// Grid: (n_heads, n_splits, m_tokens), Block: (256, 1, 1)
extern "C" __global__ __launch_bounds__(256)
void hix2_hy41_mla_sparse_attn_split(Hix2Hy41MlaSplitArgs a) {
    const uint32_t h = static_cast<uint32_t>(blockIdx.x);
    const uint32_t sp = static_cast<uint32_t>(blockIdx.y);
    const uint32_t m = static_cast<uint32_t>(blockIdx.z);
    if (h >= a.n_heads || sp >= a.n_splits || m >= a.m_tokens || a.n_splits == 0u) return;
    const uint32_t wave = static_cast<uint32_t>(threadIdx.x) >> 5;
    const uint64_t slot = (static_cast<uint64_t>(m) * a.n_heads + h) * a.n_splits + sp;
    G_PTR(float) partial_out = reinterpret_cast<G_PTR(float)>(a.partial_va) + slot * kHy41MlaSplitStride;
    hy41_mla_attn_core(
        a.q_abs_va, a.q_rope_va, a.kv_cache_va, a.indices_i32_va, 0ull,
        0ull, a.kv_scale_va, a.m_tokens, a.n_heads, a.k_len, a.kv_lora, a.qk_rope,
        a.scale, a.is_ring, a.ring_start, a.kv_is_int8, a.pad0,
        h, m, sp * 8u + wave, a.n_splits * 8u, partial_out);
}

// Multi-CTA split-K MLA attention reduction + learnable sink LSE merge.
// Grid: (n_heads, m_tokens, 1), Block: (256, 1, 1)
extern "C" __global__ __launch_bounds__(256)
void hix2_hy41_mla_sparse_attn_reduce(Hix2Hy41MlaSplitArgs a) {
    const uint32_t h = static_cast<uint32_t>(blockIdx.x);
    const uint32_t m = static_cast<uint32_t>(blockIdx.y);
    if (h >= a.n_heads || m >= a.m_tokens || a.n_splits == 0u || a.n_splits > 16u) return;
    const uint32_t tid = static_cast<uint32_t>(threadIdx.x);
    const uint32_t mh = m * a.n_heads + h;
    G_CPTR(float) part_base = reinterpret_cast<G_CPTR(float)>(a.partial_va) +
        static_cast<uint64_t>(mh) * a.n_splits * kHy41MlaSplitStride;

    __shared__ float s_wscale[16];
    __shared__ float s_inv_l;

    if (tid == 0u) {
        const bool has_sink = (a.sink_f32_va != 0ull);
        const float sink_v = has_sink ? reinterpret_cast<G_CPTR(float)>(a.sink_f32_va)[h] : -3.402823466e+38f;
        float g_m = sink_v;
        for (uint32_t sp = 0u; sp < a.n_splits; ++sp) {
            const float l_s = part_base[sp * kHy41MlaSplitStride + 1u];
            if (l_s > 0.0f) {
                g_m = fmaxf(g_m, part_base[sp * kHy41MlaSplitStride + 0u]);
            }
        }
        float g_l = has_sink ? hw_exp2_f32((sink_v - g_m) * hix2_kir::kLog2e) : 0.0f;
        for (uint32_t sp = 0u; sp < a.n_splits; ++sp) {
            const float l_s = part_base[sp * kHy41MlaSplitStride + 1u];
            if (l_s > 0.0f) {
                const float m_s = part_base[sp * kHy41MlaSplitStride + 0u];
                const float ws = hw_exp2_f32((m_s - g_m) * hix2_kir::kLog2e);
                s_wscale[sp] = ws;
                g_l = fmaf(l_s, ws, g_l);
            } else {
                s_wscale[sp] = 0.0f;
            }
        }
        s_inv_l = (g_l > 0.0f) ? (1.0f / g_l) : 0.0f;
    }
    __syncthreads();

    const float inv_l = s_inv_l;
    G_PTR(uint16_t) out = reinterpret_cast<G_PTR(uint16_t)>(a.out_va) + static_cast<uint64_t>(mh) * a.kv_lora;
    for (uint32_t d = tid; d < a.kv_lora && d < 512u; d += 256u) {
        float sum = 0.0f;
        for (uint32_t sp = 0u; sp < a.n_splits; ++sp) {
            const float ws = s_wscale[sp];
            if (ws != 0.0f) {
                sum = fmaf(part_base[sp * kHy41MlaSplitStride + 2u + d], ws, sum);
            }
        }
        out[d] = hix2_kir::f32_to_f16_bits_rn(sum * inv_l);
    }
}

// Absorbed value projection + elementwise sigmoid gate: out = (read @ W_vc^T) * sigmoid(gate).
// Vectorized 16B loads along kv_lora=512 (8 elems/lane/load).
// Grid: ((v_dim + 3) / 4, m_tokens * n_heads, 1), Block: (128, 1, 1)
extern "C" __global__ __launch_bounds__(128)
void hix2_hy41_mla_proj_gate(Hix2Hy41MlaArgs a) {
    const uint32_t tid = static_cast<uint32_t>(threadIdx.x);
    const uint32_t wave = tid >> 5;
    const uint32_t lane = tid & 31u;
    const uint32_t v = static_cast<uint32_t>(blockIdx.x) * 4u + wave;
    const uint32_t mh = static_cast<uint32_t>(blockIdx.y);
    if (v >= a.v_dim || mh >= a.m_tokens * a.n_heads) return;
    const uint32_t h = mh % a.n_heads;

    G_CPTR(uint16_t) read_row = reinterpret_cast<G_CPTR(uint16_t)>(a.q_abs_va) + static_cast<uint64_t>(mh) * a.kv_lora;
    G_CPTR(uint16_t) wvc_row = reinterpret_cast<G_CPTR(uint16_t)>(a.kv_b_va) +
        (static_cast<uint64_t>(h) * (a.qk_nope + a.v_dim) + a.qk_nope + v) * a.kv_lora;

    float acc = 0.0f;
    if ((a.kv_lora & 7u) == 0u && (((reinterpret_cast<uint64_t>(read_row) | reinterpret_cast<uint64_t>(wvc_row)) & 15ull) == 0ull)) {
        const uint32_t kv = a.kv_lora >> 3;
        G_CPTR(hix2_kir::kir_u32x4) rv = reinterpret_cast<G_CPTR(hix2_kir::kir_u32x4)>(read_row);
        G_CPTR(hix2_kir::kir_u32x4) wv = reinterpret_cast<G_CPTR(hix2_kir::kir_u32x4)>(wvc_row);
        for (uint32_t i = lane; i < kv; i += 32u) {
            const hix2_kir::kir_u32x4 xq = rv[i];
            const hix2_kir::kir_u32x4 wq = hix2_kir::kir_load_u32x4_slc(wv + i);
            #pragma unroll
            for (uint32_t j = 0u; j < 4u; ++j) {
                acc = fmaf(hix2_kir::f16_bits_to_f32(static_cast<uint16_t>(xq[j] & 0xFFFFu)),
                           hix2_bf16_bits2f(static_cast<uint16_t>(wq[j] & 0xFFFFu)), acc);
                acc = fmaf(hix2_kir::f16_bits_to_f32(static_cast<uint16_t>(xq[j] >> 16)),
                           hix2_bf16_bits2f(static_cast<uint16_t>(wq[j] >> 16)), acc);
            }
        }
    } else {
        for (uint32_t l = lane; l < a.kv_lora; l += 32u) {
            acc = fmaf(hix2_kir::f16_bits_to_f32(read_row[l]), hix2_bf16_bits2f(wvc_row[l]), acc);
        }
    }
    acc = hix2_kir::wave_sum_f32(acc);
    if (lane == 0u) {
        const float g = hix2_kir::f16_bits_to_f32(
            reinterpret_cast<G_CPTR(uint16_t)>(a.gate_va)[static_cast<uint64_t>(mh) * a.v_dim + v]);
        reinterpret_cast<G_PTR(uint16_t)>(a.out_va)[static_cast<uint64_t>(mh) * a.v_dim + v] =
            hix2_kir::f32_to_f16_bits_rn(acc * hix2_kir::sigmoid_f32(g));
    }
}

// Configurable-eps FP32-accum RMSNorm (1e-5 backbone / FLT_EPSILON Engram).
// Grid: (n_rows, 1, 1), Block: (256, 1, 1)
extern "C" __global__ __launch_bounds__(256)
void hix2_hy41_rmsnorm(Hix2Hy41RmsNormArgs a) {
    const uint32_t r = static_cast<uint32_t>(blockIdx.x);
    if (r >= a.n_rows) return;
    const uint32_t tid = static_cast<uint32_t>(threadIdx.x);
    const uint32_t wave = tid >> 5;
    const uint32_t lane = tid & 31u;
    const bool bf16 = (a.io_is_bf16 & 1u) != 0u;
    const bool w_bf16 = bf16 || ((a.io_is_bf16 & 2u) != 0u);

    __shared__ float s_red[8];
    __shared__ float s_rstd;

    G_CPTR(uint16_t) x = reinterpret_cast<G_CPTR(uint16_t)>(a.x_va) + static_cast<uint64_t>(r) * a.dim;
    G_CPTR(uint16_t) w = reinterpret_cast<G_CPTR(uint16_t)>(a.w_va);
    G_PTR(uint16_t) out = reinterpret_cast<G_PTR(uint16_t)>(a.out_va) + static_cast<uint64_t>(r) * a.dim;

    float sq = 0.0f;
    for (uint32_t d = tid; d < a.dim; d += 256u) {
        const float v = bf16 ? hix2_bf16_bits2f(x[d]) : hix2_kir::f16_bits_to_f32(x[d]);
        sq = fmaf(v, v, sq);
    }
    const float ws = hix2_kir::wave_sum_f32(sq);
    if (lane == 0u) s_red[wave] = ws;
    __syncthreads();
    if (tid == 0u) {
        float tot = 0.0f;
        #pragma unroll
        for (uint32_t ww = 0u; ww < 8u; ++ww) tot += s_red[ww];
        s_rstd = rsqrtf(tot / static_cast<float>(a.dim) + a.eps);
    }
    __syncthreads();

    const float rstd = s_rstd;
    for (uint32_t d = tid; d < a.dim; d += 256u) {
        const float xv = bf16 ? hix2_bf16_bits2f(x[d]) : hix2_kir::f16_bits_to_f32(x[d]);
        const float wv = (a.w_va != 0ull) ? (w_bf16 ? hix2_bf16_bits2f(w[d]) : hix2_kir::f16_bits_to_f32(w[d])) : 1.0f;
        const float y = xv * rstd * wv;
        out[d] = bf16 ? hix2_f2bf16_rtne_bits(y) : hix2_kir::f32_to_f16_bits_rn(y);
    }
}
