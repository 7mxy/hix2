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
        // across QK and PV. Quantizes Q once per head -> Wave32 sdot4 (kir_dot4_i8) for Q@K^T!
        float q_f32[16];
        float acc[16];
        float qmax = 0.0f;
        #pragma unroll
        for (uint32_t i = 0u; i < 16u; ++i) {
            const float qv = hix2_kir::f16_bits_to_f32(q_abs[lane * 16u + i]);
            q_f32[i] = qv;
            qmax = fmaxf(qmax, fabsf(qv));
            acc[i] = 0.0f;
        }
        const uint32_t r0 = lane * 2u;
        const float qrope0 = hix2_kir::f16_bits_to_f32(q_rope[r0]);
        const float qrope1 = hix2_kir::f16_bits_to_f32(q_rope[r0 + 1u]);
        qmax = fmaxf(qmax, fmaxf(fabsf(qrope0), fabsf(qrope1)));
        qmax = hix2_kir::wave_max_f32(qmax);
        const float q_sc = (qmax > 0.0f) ? (qmax * (1.0f / 127.0f)) : 0.0f;
        const float q_inv = (q_sc > 0.0f) ? (1.0f / q_sc) : 0.0f;
        const float q_scale_tot = q_sc * scale;

        uint32_t q_i8[4];
        #pragma unroll
        for (uint32_t w = 0u; w < 4u; ++w) {
            const int32_t b0 = static_cast<int32_t>(fminf(fmaxf(rintf(q_f32[w * 4u + 0u] * q_inv), -127.0f), 127.0f));
            const int32_t b1 = static_cast<int32_t>(fminf(fmaxf(rintf(q_f32[w * 4u + 1u] * q_inv), -127.0f), 127.0f));
            const int32_t b2 = static_cast<int32_t>(fminf(fmaxf(rintf(q_f32[w * 4u + 2u] * q_inv), -127.0f), 127.0f));
            const int32_t b3 = static_cast<int32_t>(fminf(fmaxf(rintf(q_f32[w * 4u + 3u] * q_inv), -127.0f), 127.0f));
            q_i8[w] = (static_cast<uint32_t>(b0) & 0xFFu) |
                      ((static_cast<uint32_t>(b1) & 0xFFu) << 8) |
                      ((static_cast<uint32_t>(b2) & 0xFFu) << 16) |
                      ((static_cast<uint32_t>(b3) & 0xFFu) << 24);
        }
        const int32_t qr0 = static_cast<int32_t>(fminf(fmaxf(rintf(qrope0 * q_inv), -127.0f), 127.0f));
        const int32_t qr1 = static_cast<int32_t>(fminf(fmaxf(rintf(qrope1 * q_inv), -127.0f), 127.0f));
        const uint32_t qrope_i8 = (static_cast<uint32_t>(qr0) & 0xFFu) | ((static_cast<uint32_t>(qr1) & 0xFFu) << 8);

        for (uint32_t ki = ki_start; ki < ring_avail; ki += ki_stride) {
            const int32_t phys = hy41_mla_resolve_phys(
                ki, idx_row, causal_ring_auto, ring_cap, ring_start_pos, ring_base, is_ring, k_len);
            if (phys < 0) continue;
            const uint64_t row_off = static_cast<uint64_t>(static_cast<uint32_t>(phys)) * 576ull;
            const float row_sc = hix2_kir::f16_bits_to_f32(kv_scales[static_cast<uint32_t>(phys)]);
            G_CPTR(hix2_kir::kir_u32x4) kv_v4 = reinterpret_cast<G_CPTR(hix2_kir::kir_u32x4)>(kv_cache_i8 + row_off);
            const hix2_kir::kir_u32x4 k_raw = kv_v4[lane];
            const uint32_t kr_u16 = static_cast<uint32_t>(*reinterpret_cast<G_CPTR(uint16_t)>(kv_cache_i8 + row_off + 512ull + r0));

            int32_t dot_i = hix2_kir::kir_dot4_i8(q_i8[0], k_raw[0], 0);
            dot_i = hix2_kir::kir_dot4_i8(q_i8[1], k_raw[1], dot_i);
            dot_i = hix2_kir::kir_dot4_i8(q_i8[2], k_raw[2], dot_i);
            dot_i = hix2_kir::kir_dot4_i8(q_i8[3], k_raw[3], dot_i);
            dot_i = hix2_kir::kir_dot4_i8(qrope_i8, kr_u16, dot_i);

            const float logit = hix2_kir::wave_sum_f32(static_cast<float>(dot_i) * row_sc) * q_scale_tot;
            float w_cur;
            if (logit > m_w) {
                const float alpha = hw_exp2_f32((m_w - logit) * hix2_kir::kLog2e);
                m_w = logit;
                l_w = fmaf(l_w, alpha, 1.0f);
                w_cur = 1.0f;
                #pragma unroll
                for (uint32_t i = 0u; i < 16u; ++i) acc[i] *= alpha;
            } else {
                w_cur = hw_exp2_f32((logit - m_w) * hix2_kir::kLog2e);
                l_w += w_cur;
            }
            const float w_sc = w_cur * row_sc;
            if (w_sc > 1.0e-7f) {
                #pragma unroll
                for (uint32_t w = 0u; w < 4u; ++w) {
                    const uint32_t word = k_raw[w];
                    acc[w * 4u + 0u] = fmaf(w_sc, static_cast<float>(static_cast<int8_t>(word & 0xFFu)), acc[w * 4u + 0u]);
                    acc[w * 4u + 1u] = fmaf(w_sc, static_cast<float>(static_cast<int8_t>((word >> 8) & 0xFFu)), acc[w * 4u + 1u]);
                    acc[w * 4u + 2u] = fmaf(w_sc, static_cast<float>(static_cast<int8_t>((word >> 16) & 0xFFu)), acc[w * 4u + 2u]);
                    acc[w * 4u + 3u] = fmaf(w_sc, static_cast<float>(static_cast<int8_t>((word >> 24) & 0xFFu)), acc[w * 4u + 3u]);
                }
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

// 2D Tiled absorbed Q projection (BM=64 x BN=64, Wave32 kir_dot2_f16, ds_read_b128).
// q_abs[m, h, l] = sum_d q_nope[m, h, d] * W_kc[h, d, l].
// Grid: ((kv_lora + 63) / 64, (m_tokens + 63) / 64, n_heads), Block: (256, 1, 1)
extern "C" __global__ __launch_bounds__(256)
void hix2_hy41_mla_absorb_q_bm64n64(Hix2Hy41MlaArgs a) {
    const uint32_t tid = static_cast<uint32_t>(threadIdx.x);
    const uint32_t tm = tid >> 4;
    const uint32_t tn = tid & 15u;
    const uint32_t l0 = static_cast<uint32_t>(blockIdx.x) * 64u;
    const uint32_t m0 = static_cast<uint32_t>(blockIdx.y) * 64u;
    const uint32_t h = static_cast<uint32_t>(blockIdx.z);
    if (h >= a.n_heads) return;

    __shared__ __attribute__((aligned(16))) uint32_t s_q[16][64];
    __shared__ __attribute__((aligned(16))) uint32_t s_w[16][64];
    float acc[4][4];
    #pragma unroll
    for (uint32_t i = 0u; i < 4u; ++i) {
        #pragma unroll
        for (uint32_t j = 0u; j < 4u; ++j) acc[i][j] = 0.0f;
    }

    G_CPTR(uint16_t) qn_base = reinterpret_cast<G_CPTR(uint16_t)>(a.q_nope_va);
    G_CPTR(uint16_t) wkc_base = reinterpret_cast<G_CPTR(uint16_t)>(a.kv_b_va) +
        static_cast<uint64_t>(h) * (a.qk_nope + a.v_dim) * a.kv_lora;
    const uint32_t d_tiles = (a.qk_nope + 31u) >> 5;
    const uint32_t r_ld = tid >> 2;
    const uint32_t kq_ld = tid & 3u;
    const uint32_t gm_ld = m0 + r_ld;

    #pragma unroll 1
    for (uint32_t dt = 0u; dt < d_tiles; ++dt) {
        const uint32_t d_base = dt << 5;
        const uint32_t d_q = d_base + (kq_ld << 3);
        uint32_t qh0 = 0u, qh1 = 0u, qh2 = 0u, qh3 = 0u;
        if (gm_ld < a.m_tokens && d_q + 8u <= a.qk_nope) {
            const uint32_t mh = gm_ld * a.n_heads + h;
            const uint4 qv = *reinterpret_cast<G_CPTR(uint4)>(qn_base + static_cast<uint64_t>(mh) * a.qk_nope + d_q);
            qh0 = qv.x; qh1 = qv.y; qh2 = qv.z; qh3 = qv.w;
        }
        s_q[kq_ld * 4u + 0u][r_ld] = qh0;
        s_q[kq_ld * 4u + 1u][r_ld] = qh1;
        s_q[kq_ld * 4u + 2u][r_ld] = qh2;
        s_q[kq_ld * 4u + 3u][r_ld] = qh3;

        const uint32_t wp_d = tid >> 4;
        const uint32_t wp_l = (tid & 15u) << 2;
        const uint32_t gd0 = d_base + (wp_d << 1);
        const uint32_t gd1 = gd0 + 1u;
        const uint32_t gl = l0 + wp_l;
        if (gd0 < a.qk_nope && gl + 4u <= a.kv_lora) {
            const uint2 r0 = *reinterpret_cast<G_CPTR(uint2)>(wkc_base + static_cast<uint64_t>(gd0) * a.kv_lora + gl);
            uint2 r1 = make_uint2(0u, 0u);
            if (gd1 < a.qk_nope) {
                r1 = *reinterpret_cast<G_CPTR(uint2)>(wkc_base + static_cast<uint64_t>(gd1) * a.kv_lora + gl);
            }
            s_w[wp_d][wp_l + 0u] = hix2_kir::pack_h2_bits_rn(hix2_bf16_bits2f(static_cast<uint16_t>(r0.x & 0xFFFFu)), hix2_bf16_bits2f(static_cast<uint16_t>(r1.x & 0xFFFFu)));
            s_w[wp_d][wp_l + 1u] = hix2_kir::pack_h2_bits_rn(hix2_bf16_bits2f(static_cast<uint16_t>(r0.x >> 16)), hix2_bf16_bits2f(static_cast<uint16_t>(r1.x >> 16)));
            s_w[wp_d][wp_l + 2u] = hix2_kir::pack_h2_bits_rn(hix2_bf16_bits2f(static_cast<uint16_t>(r0.y & 0xFFFFu)), hix2_bf16_bits2f(static_cast<uint16_t>(r1.y & 0xFFFFu)));
            s_w[wp_d][wp_l + 3u] = hix2_kir::pack_h2_bits_rn(hix2_bf16_bits2f(static_cast<uint16_t>(r0.y >> 16)), hix2_bf16_bits2f(static_cast<uint16_t>(r1.y >> 16)));
        } else {
            s_w[wp_d][wp_l + 0u] = 0u; s_w[wp_d][wp_l + 1u] = 0u;
            s_w[wp_d][wp_l + 2u] = 0u; s_w[wp_d][wp_l + 3u] = 0u;
        }
        __syncthreads();

        #pragma unroll
        for (uint32_t kp = 0u; kp < 16u; ++kp) {
            const uint4 qv = *reinterpret_cast<const uint4*>(&s_q[kp][tm * 4u]);
            const uint4 wv = *reinterpret_cast<const uint4*>(&s_w[kp][tn * 4u]);
            acc[0][0] = hix2_kir::kir_dot2_f16(qv.x, wv.x, acc[0][0]);
            acc[0][1] = hix2_kir::kir_dot2_f16(qv.x, wv.y, acc[0][1]);
            acc[0][2] = hix2_kir::kir_dot2_f16(qv.x, wv.z, acc[0][2]);
            acc[0][3] = hix2_kir::kir_dot2_f16(qv.x, wv.w, acc[0][3]);
            acc[1][0] = hix2_kir::kir_dot2_f16(qv.y, wv.x, acc[1][0]);
            acc[1][1] = hix2_kir::kir_dot2_f16(qv.y, wv.y, acc[1][1]);
            acc[1][2] = hix2_kir::kir_dot2_f16(qv.y, wv.z, acc[1][2]);
            acc[1][3] = hix2_kir::kir_dot2_f16(qv.y, wv.w, acc[1][3]);
            acc[2][0] = hix2_kir::kir_dot2_f16(qv.z, wv.x, acc[2][0]);
            acc[2][1] = hix2_kir::kir_dot2_f16(qv.z, wv.y, acc[2][1]);
            acc[2][2] = hix2_kir::kir_dot2_f16(qv.z, wv.z, acc[2][2]);
            acc[2][3] = hix2_kir::kir_dot2_f16(qv.z, wv.w, acc[2][3]);
            acc[3][0] = hix2_kir::kir_dot2_f16(qv.w, wv.x, acc[3][0]);
            acc[3][1] = hix2_kir::kir_dot2_f16(qv.w, wv.y, acc[3][1]);
            acc[3][2] = hix2_kir::kir_dot2_f16(qv.w, wv.z, acc[3][2]);
            acc[3][3] = hix2_kir::kir_dot2_f16(qv.w, wv.w, acc[3][3]);
        }
        __syncthreads();
    }

    G_PTR(uint16_t) qabs_base = reinterpret_cast<G_PTR(uint16_t)>(a.q_abs_va);
    #pragma unroll
    for (uint32_t i = 0u; i < 4u; ++i) {
        const uint32_t gm = m0 + tm * 4u + i;
        if (gm >= a.m_tokens) continue;
        const uint64_t row_o = static_cast<uint64_t>(gm * a.n_heads + h) * a.kv_lora;
        #pragma unroll
        for (uint32_t j = 0u; j < 4u; ++j) {
            const uint32_t gl = l0 + tn * 4u + j;
            if (gl < a.kv_lora) qabs_base[row_o + gl] = hix2_kir::f32_to_f16_bits_rn(acc[i][j]);
        }
    }
}

// 2D Tiled absorbed value projection + sigmoid gate (BM=64 x BN=64, K_TILE=64, Wave32 sdot4, ds_read_b128).
// In-tile warp-4 dynamic INT8 quantization; zero extra launches, zero scratch.
// Grid: ((v_dim + 63) / 64, (m_tokens + 63) / 64, n_heads), Block: (256, 1, 1)
extern "C" __global__ __launch_bounds__(256)
void hix2_hy41_mla_proj_gate_bm64n64(Hix2Hy41MlaArgs a) {
    const uint32_t tid = static_cast<uint32_t>(threadIdx.x);
    const uint32_t tm = tid >> 4;
    const uint32_t tn = tid & 15u;
    const uint32_t v0 = static_cast<uint32_t>(blockIdx.x) * 64u;
    const uint32_t m0 = static_cast<uint32_t>(blockIdx.y) * 64u;
    const uint32_t h = static_cast<uint32_t>(blockIdx.z);
    if (h >= a.n_heads) return;

    __shared__ __attribute__((aligned(16))) uint32_t s_r[16][64];
    __shared__ __attribute__((aligned(16))) uint32_t s_w[16][64];
    __shared__ float s_rsc[64];
    __shared__ float s_wsc[64];
    float acc[4][4];
    #pragma unroll
    for (uint32_t i = 0u; i < 4u; ++i) {
        #pragma unroll
        for (uint32_t j = 0u; j < 4u; ++j) acc[i][j] = 0.0f;
    }

    auto pack_i8x4 = [](float v0, float v1, float v2, float v3, float inv_sc) -> uint32_t {
        const int32_t q0 = static_cast<int32_t>(fminf(fmaxf(rintf(v0 * inv_sc), -127.0f), 127.0f));
        const int32_t q1 = static_cast<int32_t>(fminf(fmaxf(rintf(v1 * inv_sc), -127.0f), 127.0f));
        const int32_t q2 = static_cast<int32_t>(fminf(fmaxf(rintf(v2 * inv_sc), -127.0f), 127.0f));
        const int32_t q3 = static_cast<int32_t>(fminf(fmaxf(rintf(v3 * inv_sc), -127.0f), 127.0f));
        return (static_cast<uint32_t>(q0) & 0xFFu) |
               ((static_cast<uint32_t>(q1) & 0xFFu) << 8) |
               ((static_cast<uint32_t>(q2) & 0xFFu) << 16) |
               ((static_cast<uint32_t>(q3) & 0xFFu) << 24);
    };

    G_CPTR(uint16_t) read_base = reinterpret_cast<G_CPTR(uint16_t)>(a.q_abs_va);
    G_CPTR(uint16_t) wvc_base = reinterpret_cast<G_CPTR(uint16_t)>(a.kv_b_va) +
        (static_cast<uint64_t>(h) * (a.qk_nope + a.v_dim) + a.qk_nope) * a.kv_lora;
    const uint32_t l_tiles = (a.kv_lora + 63u) >> 6;
    const uint32_t r_ld = tid >> 2;
    const uint32_t kq_ld = tid & 3u;
    const uint32_t gm_ld = m0 + r_ld;
    const uint32_t gv_ld = v0 + r_ld;
    const bool fast_l = ((a.kv_lora & 63u) == 0u) && (((a.q_abs_va | a.kv_b_va) & 15ull) == 0ull);
    const uint32_t l_vec8 = a.kv_lora >> 3;
    G_CPTR(uint4) r_v4 = reinterpret_cast<G_CPTR(uint4)>(read_base);
    G_CPTR(hix2_kir::kir_u32x4) w_v4 = reinterpret_cast<G_CPTR(hix2_kir::kir_u32x4)>(wvc_base);

    #pragma unroll 1
    for (uint32_t lt = 0u; lt < l_tiles; ++lt) {
        if (fast_l) {
            const uint32_t kv0 = (lt << 3) + kq_ld;
            uint4 q0 = make_uint4(0u, 0u, 0u, 0u), q1 = make_uint4(0u, 0u, 0u, 0u);
            hix2_kir::kir_u32x4 w0 = { 0u, 0u, 0u, 0u }, w1 = { 0u, 0u, 0u, 0u };
            if (gm_ld < a.m_tokens) {
                const uint64_t row_v = static_cast<uint64_t>(gm_ld * a.n_heads + h) * l_vec8;
                q0 = r_v4[row_v + kv0];
                q1 = r_v4[row_v + kv0 + 4u];
            }
            if (gv_ld < a.v_dim) {
                const uint64_t row_v = static_cast<uint64_t>(gv_ld) * l_vec8;
                w0 = hix2_kir::kir_load_u32x4_slc(w_v4 + row_v + kv0);
                w1 = hix2_kir::kir_load_u32x4_slc(w_v4 + row_v + kv0 + 4u);
            }
            {
                float rf[16];
                float rmax = 0.0f;
                const uint32_t rw0[4] = { q0.x, q0.y, q0.z, q0.w };
                const uint32_t rw1[4] = { q1.x, q1.y, q1.z, q1.w };
                #pragma unroll
                for (uint32_t i = 0u; i < 4u; ++i) {
                    rf[2u * i + 0u] = hix2_kir::f16_bits_to_f32(static_cast<uint16_t>(rw0[i] & 0xFFFFu));
                    rf[2u * i + 1u] = hix2_kir::f16_bits_to_f32(static_cast<uint16_t>(rw0[i] >> 16));
                    rf[8u + 2u * i + 0u] = hix2_kir::f16_bits_to_f32(static_cast<uint16_t>(rw1[i] & 0xFFFFu));
                    rf[8u + 2u * i + 1u] = hix2_kir::f16_bits_to_f32(static_cast<uint16_t>(rw1[i] >> 16));
                    rmax = fmaxf(rmax, fmaxf(
                        fmaxf(fabsf(rf[2u * i + 0u]), fabsf(rf[2u * i + 1u])),
                        fmaxf(fabsf(rf[8u + 2u * i + 0u]), fabsf(rf[8u + 2u * i + 1u]))));
                }
                rmax = fmaxf(rmax, hix2_shfl_xor_f32<2>(rmax));
                rmax = fmaxf(rmax, hix2_shfl_xor_f32<1>(rmax));
                const float rsc = (rmax > 0.0f) ? (rmax * (1.0f / 127.0f)) : 0.0f;
                const float rinv = (rsc > 0.0f) ? (1.0f / rsc) : 0.0f;
                s_r[kq_ld * 2u + 0u][r_ld] = (rinv > 0.0f) ? pack_i8x4(rf[0], rf[1], rf[2], rf[3], rinv) : 0u;
                s_r[kq_ld * 2u + 1u][r_ld] = (rinv > 0.0f) ? pack_i8x4(rf[4], rf[5], rf[6], rf[7], rinv) : 0u;
                s_r[8u + kq_ld * 2u + 0u][r_ld] = (rinv > 0.0f) ? pack_i8x4(rf[8], rf[9], rf[10], rf[11], rinv) : 0u;
                s_r[8u + kq_ld * 2u + 1u][r_ld] = (rinv > 0.0f) ? pack_i8x4(rf[12], rf[13], rf[14], rf[15], rinv) : 0u;
                if (kq_ld == 0u) s_rsc[r_ld] = rsc;
            }
            {
                float wf[16];
                float wmax = 0.0f;
                #pragma unroll
                for (uint32_t i = 0u; i < 4u; ++i) {
                    wf[2u * i + 0u] = hix2_bf16_bits2f(static_cast<uint16_t>(w0[i] & 0xFFFFu));
                    wf[2u * i + 1u] = hix2_bf16_bits2f(static_cast<uint16_t>(w0[i] >> 16));
                    wf[8u + 2u * i + 0u] = hix2_bf16_bits2f(static_cast<uint16_t>(w1[i] & 0xFFFFu));
                    wf[8u + 2u * i + 1u] = hix2_bf16_bits2f(static_cast<uint16_t>(w1[i] >> 16));
                    wmax = fmaxf(wmax, fmaxf(
                        fmaxf(fabsf(wf[2u * i + 0u]), fabsf(wf[2u * i + 1u])),
                        fmaxf(fabsf(wf[8u + 2u * i + 0u]), fabsf(wf[8u + 2u * i + 1u]))));
                }
                wmax = fmaxf(wmax, hix2_shfl_xor_f32<2>(wmax));
                wmax = fmaxf(wmax, hix2_shfl_xor_f32<1>(wmax));
                const float wsc = (wmax > 0.0f) ? (wmax * (1.0f / 127.0f)) : 0.0f;
                const float winv = (wsc > 0.0f) ? (1.0f / wsc) : 0.0f;
                s_w[kq_ld * 2u + 0u][r_ld] = (winv > 0.0f) ? pack_i8x4(wf[0], wf[1], wf[2], wf[3], winv) : 0u;
                s_w[kq_ld * 2u + 1u][r_ld] = (winv > 0.0f) ? pack_i8x4(wf[4], wf[5], wf[6], wf[7], winv) : 0u;
                s_w[8u + kq_ld * 2u + 0u][r_ld] = (winv > 0.0f) ? pack_i8x4(wf[8], wf[9], wf[10], wf[11], winv) : 0u;
                s_w[8u + kq_ld * 2u + 1u][r_ld] = (winv > 0.0f) ? pack_i8x4(wf[12], wf[13], wf[14], wf[15], winv) : 0u;
                if (kq_ld == 0u) s_wsc[r_ld] = wsc;
            }
        } else {
            const uint32_t lb = (lt << 6) + (kq_ld << 3);
            float rf[16] = {}, wf[16] = {};
            float rmax = 0.0f, wmax = 0.0f;
            if (gm_ld < a.m_tokens) {
                G_CPTR(uint16_t) rr = read_base + static_cast<uint64_t>(gm_ld * a.n_heads + h) * a.kv_lora;
                #pragma unroll
                for (uint32_t i = 0u; i < 8u; ++i) {
                    if (lb + i < a.kv_lora) { rf[i] = hix2_kir::f16_bits_to_f32(rr[lb + i]); rmax = fmaxf(rmax, fabsf(rf[i])); }
                    if (lb + 32u + i < a.kv_lora) { rf[8u + i] = hix2_kir::f16_bits_to_f32(rr[lb + 32u + i]); rmax = fmaxf(rmax, fabsf(rf[8u + i])); }
                }
            }
            if (gv_ld < a.v_dim) {
                G_CPTR(uint16_t) wr = wvc_base + static_cast<uint64_t>(gv_ld) * a.kv_lora;
                #pragma unroll
                for (uint32_t i = 0u; i < 8u; ++i) {
                    if (lb + i < a.kv_lora) { wf[i] = hix2_bf16_bits2f(wr[lb + i]); wmax = fmaxf(wmax, fabsf(wf[i])); }
                    if (lb + 32u + i < a.kv_lora) { wf[8u + i] = hix2_bf16_bits2f(wr[lb + 32u + i]); wmax = fmaxf(wmax, fabsf(wf[8u + i])); }
                }
            }
            rmax = fmaxf(rmax, hix2_shfl_xor_f32<2>(rmax)); rmax = fmaxf(rmax, hix2_shfl_xor_f32<1>(rmax));
            wmax = fmaxf(wmax, hix2_shfl_xor_f32<2>(wmax)); wmax = fmaxf(wmax, hix2_shfl_xor_f32<1>(wmax));
            const float rsc = (rmax > 0.0f) ? (rmax * (1.0f / 127.0f)) : 0.0f;
            const float wsc = (wmax > 0.0f) ? (wmax * (1.0f / 127.0f)) : 0.0f;
            const float rinv = (rsc > 0.0f) ? (1.0f / rsc) : 0.0f;
            const float winv = (wsc > 0.0f) ? (1.0f / wsc) : 0.0f;
            s_r[kq_ld * 2u + 0u][r_ld] = (rinv > 0.0f) ? pack_i8x4(rf[0], rf[1], rf[2], rf[3], rinv) : 0u;
            s_r[kq_ld * 2u + 1u][r_ld] = (rinv > 0.0f) ? pack_i8x4(rf[4], rf[5], rf[6], rf[7], rinv) : 0u;
            s_r[8u + kq_ld * 2u + 0u][r_ld] = (rinv > 0.0f) ? pack_i8x4(rf[8], rf[9], rf[10], rf[11], rinv) : 0u;
            s_r[8u + kq_ld * 2u + 1u][r_ld] = (rinv > 0.0f) ? pack_i8x4(rf[12], rf[13], rf[14], rf[15], rinv) : 0u;
            s_w[kq_ld * 2u + 0u][r_ld] = (winv > 0.0f) ? pack_i8x4(wf[0], wf[1], wf[2], wf[3], winv) : 0u;
            s_w[kq_ld * 2u + 1u][r_ld] = (winv > 0.0f) ? pack_i8x4(wf[4], wf[5], wf[6], wf[7], winv) : 0u;
            s_w[8u + kq_ld * 2u + 0u][r_ld] = (winv > 0.0f) ? pack_i8x4(wf[8], wf[9], wf[10], wf[11], winv) : 0u;
            s_w[8u + kq_ld * 2u + 1u][r_ld] = (winv > 0.0f) ? pack_i8x4(wf[12], wf[13], wf[14], wf[15], winv) : 0u;
            if (kq_ld == 0u) { s_rsc[r_ld] = rsc; s_wsc[r_ld] = wsc; }
        }
        __syncthreads();

        int32_t t_acc[4][4];
        #pragma unroll
        for (uint32_t i = 0u; i < 4u; ++i) {
            #pragma unroll
            for (uint32_t j = 0u; j < 4u; ++j) t_acc[i][j] = 0;
        }
        #pragma unroll
        for (uint32_t kp = 0u; kp < 16u; ++kp) {
            const uint4 rv = *reinterpret_cast<const uint4*>(&s_r[kp][tm * 4u]);
            const uint4 wv = *reinterpret_cast<const uint4*>(&s_w[kp][tn * 4u]);
            t_acc[0][0] = hix2_kir::kir_dot4_i8(rv.x, wv.x, t_acc[0][0]);
            t_acc[0][1] = hix2_kir::kir_dot4_i8(rv.x, wv.y, t_acc[0][1]);
            t_acc[0][2] = hix2_kir::kir_dot4_i8(rv.x, wv.z, t_acc[0][2]);
            t_acc[0][3] = hix2_kir::kir_dot4_i8(rv.x, wv.w, t_acc[0][3]);
            t_acc[1][0] = hix2_kir::kir_dot4_i8(rv.y, wv.x, t_acc[1][0]);
            t_acc[1][1] = hix2_kir::kir_dot4_i8(rv.y, wv.y, t_acc[1][1]);
            t_acc[1][2] = hix2_kir::kir_dot4_i8(rv.y, wv.z, t_acc[1][2]);
            t_acc[1][3] = hix2_kir::kir_dot4_i8(rv.y, wv.w, t_acc[1][3]);
            t_acc[2][0] = hix2_kir::kir_dot4_i8(rv.z, wv.x, t_acc[2][0]);
            t_acc[2][1] = hix2_kir::kir_dot4_i8(rv.z, wv.y, t_acc[2][1]);
            t_acc[2][2] = hix2_kir::kir_dot4_i8(rv.z, wv.z, t_acc[2][2]);
            t_acc[2][3] = hix2_kir::kir_dot4_i8(rv.z, wv.w, t_acc[2][3]);
            t_acc[3][0] = hix2_kir::kir_dot4_i8(rv.w, wv.x, t_acc[3][0]);
            t_acc[3][1] = hix2_kir::kir_dot4_i8(rv.w, wv.y, t_acc[3][1]);
            t_acc[3][2] = hix2_kir::kir_dot4_i8(rv.w, wv.z, t_acc[3][2]);
            t_acc[3][3] = hix2_kir::kir_dot4_i8(rv.w, wv.w, t_acc[3][3]);
        }
        #pragma unroll
        for (uint32_t i = 0u; i < 4u; ++i) {
            const float sr = s_rsc[tm * 4u + i];
            #pragma unroll
            for (uint32_t j = 0u; j < 4u; ++j) {
                acc[i][j] = fmaf(static_cast<float>(t_acc[i][j]), sr * s_wsc[tn * 4u + j], acc[i][j]);
            }
        }
        __syncthreads();
    }

    G_CPTR(uint16_t) gate_base = reinterpret_cast<G_CPTR(uint16_t)>(a.gate_va);
    G_PTR(uint16_t) out_base = reinterpret_cast<G_PTR(uint16_t)>(a.out_va);
    #pragma unroll
    for (uint32_t i = 0u; i < 4u; ++i) {
        const uint32_t gm = m0 + tm * 4u + i;
        if (gm >= a.m_tokens) continue;
        const uint64_t row_o = static_cast<uint64_t>(gm * a.n_heads + h) * a.v_dim;
        #pragma unroll
        for (uint32_t j = 0u; j < 4u; ++j) {
            const uint32_t gv = v0 + tn * 4u + j;
            if (gv < a.v_dim) {
                const float g = hix2_kir::f16_bits_to_f32(gate_base[row_o + gv]);
                out_base[row_o + gv] = hix2_kir::f32_to_f16_bits_rn(acc[i][j] * hix2_kir::sigmoid_f32(g));
            }
        }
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

    if (!bf16 && ((a.dim & 7u) == 0u) && (((a.x_va | a.out_va) & 15ull) == 0ull) &&
        (a.w_va == 0ull || (a.w_va & 15ull) == 0ull)) {
        const uint32_t dv8 = a.dim >> 3;
        G_CPTR(uint4) xv = reinterpret_cast<G_CPTR(uint4)>(x);
        G_CPTR(uint4) wv = reinterpret_cast<G_CPTR(uint4)>(w);
        G_PTR(uint4) ov = reinterpret_cast<G_PTR(uint4)>(out);
        float sq = 0.0f;
        for (uint32_t i = tid; i < dv8; i += 256u) {
            const uint4 q = xv[i];
            const uint32_t uw[4] = { q.x, q.y, q.z, q.w };
            #pragma unroll
            for (uint32_t j = 0u; j < 4u; ++j) {
                const float f0 = hix2_kir::f16_bits_to_f32(static_cast<uint16_t>(uw[j] & 0xFFFFu));
                const float f1 = hix2_kir::f16_bits_to_f32(static_cast<uint16_t>(uw[j] >> 16));
                sq = fmaf(f0, f0, sq);
                sq = fmaf(f1, f1, sq);
            }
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
        for (uint32_t i = tid; i < dv8; i += 256u) {
            const uint4 q = xv[i];
            uint4 ww = make_uint4(0u, 0u, 0u, 0u);
            if (a.w_va != 0ull) ww = wv[i];
            const uint32_t xw[4] = { q.x, q.y, q.z, q.w };
            const uint32_t ws4[4] = { ww.x, ww.y, ww.z, ww.w };
            uint32_t ow[4];
            #pragma unroll
            for (uint32_t j = 0u; j < 4u; ++j) {
                const float x0 = hix2_kir::f16_bits_to_f32(static_cast<uint16_t>(xw[j] & 0xFFFFu));
                const float x1 = hix2_kir::f16_bits_to_f32(static_cast<uint16_t>(xw[j] >> 16));
                const float g0 = (a.w_va != 0ull)
                    ? (w_bf16 ? hix2_bf16_bits2f(static_cast<uint16_t>(ws4[j] & 0xFFFFu))
                              : hix2_kir::f16_bits_to_f32(static_cast<uint16_t>(ws4[j] & 0xFFFFu)))
                    : 1.0f;
                const float g1 = (a.w_va != 0ull)
                    ? (w_bf16 ? hix2_bf16_bits2f(static_cast<uint16_t>(ws4[j] >> 16))
                              : hix2_kir::f16_bits_to_f32(static_cast<uint16_t>(ws4[j] >> 16)))
                    : 1.0f;
                ow[j] = hix2_kir::pack_h2_bits_rn(x0 * rstd * g0, x1 * rstd * g1);
            }
            ov[i] = make_uint4(ow[0], ow[1], ow[2], ow[3]);
        }
        return;
    }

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

namespace {

__device__ __forceinline__ uint4 hy41_transpose4x4_i8(uint32_t r0, uint32_t r1, uint32_t r2, uint32_t r3) {
    const uint32_t t0 = (r0 & 0x00FF00FFu) | ((r1 & 0x00FF00FFu) << 8);
    const uint32_t t1 = ((r0 >> 8) & 0x00FF00FFu) | (r1 & 0xFF00FF00u);
    const uint32_t t2 = (r2 & 0x00FF00FFu) | ((r3 & 0x00FF00FFu) << 8);
    const uint32_t t3 = ((r2 >> 8) & 0x00FF00FFu) | (r3 & 0xFF00FF00u);
    return make_uint4(
        (t0 & 0x0000FFFFu) | ((t2 & 0x0000FFFFu) << 16),
        (t1 & 0x0000FFFFu) | ((t3 & 0x0000FFFFu) << 16),
        (t0 >> 16)         | (t2 & 0xFFFF0000u),
        (t1 >> 16)         | (t3 & 0xFFFF0000u));
}

__device__ __forceinline__ int32_t hy41_half16_sum_i32_mla(int32_t v) {
    v += static_cast<int32_t>(hix2_shfl_xor_u32<8>(static_cast<uint32_t>(v)));
    v += static_cast<int32_t>(hix2_shfl_xor_u32<4>(static_cast<uint32_t>(v)));
    v += static_cast<int32_t>(hix2_shfl_xor_u32<2>(static_cast<uint32_t>(v)));
    v += static_cast<int32_t>(hix2_shfl_xor_u32<1>(static_cast<uint32_t>(v)));
    return v;
}

__device__ __forceinline__ float hy41_half16_sum_f32_mla(float v) {
    v += hix2_shfl_xor_f32<8>(v);
    v += hix2_shfl_xor_f32<4>(v);
    v += hix2_shfl_xor_f32<2>(v);
    v += hix2_shfl_xor_f32<1>(v);
    return v;
}

__device__ __forceinline__ float hy41_half16_max_f32_mla(float v) {
    v = fmaxf(v, hix2_shfl_xor_f32<8>(v));
    v = fmaxf(v, hix2_shfl_xor_f32<4>(v));
    v = fmaxf(v, hix2_shfl_xor_f32<2>(v));
    v = fmaxf(v, hix2_shfl_xor_f32<1>(v));
    return v;
}

__device__ __forceinline__ uint32_t hy41_mla_pack_i8x4(float v0, float v1, float v2, float v3, float inv) {
    const int32_t b0 = static_cast<int32_t>(fminf(fmaxf(rintf(v0 * inv), -127.0f), 127.0f));
    const int32_t b1 = static_cast<int32_t>(fminf(fmaxf(rintf(v1 * inv), -127.0f), 127.0f));
    const int32_t b2 = static_cast<int32_t>(fminf(fmaxf(rintf(v2 * inv), -127.0f), 127.0f));
    const int32_t b3 = static_cast<int32_t>(fminf(fmaxf(rintf(v3 * inv), -127.0f), 127.0f));
    return (static_cast<uint32_t>(b0) & 0xFFu) |
           ((static_cast<uint32_t>(b1) & 0xFFu) << 8) |
           ((static_cast<uint32_t>(b2) & 0xFFu) << 16) |
           ((static_cast<uint32_t>(b3) & 0xFFu) << 24);
}

// Unified FlashMLA-INT8 BK=16 sdot4-QK + sdot4-PV kernel body.
//   IsSwa = false: fuses 8 heads (h0..h0+7) of 1 token m sharing indices_i32[m, 0..k_len-1].
//   IsSwa = true : fuses 8 tokens (m0..m0+7) of 1 head h sharing causal ring [win_lo, win_hi).
// Block: (256, 1, 1) (8 Wave32 waves).
template <bool IsSwa>
__device__ __forceinline__ void hy41_mla_attn_tile8_i8(Hix2Hy41MlaArgs a) {
    if (a.kv_lora != 512u || a.qk_rope != 64u || a.kv_is_int8 == 0u) return;
    const uint32_t tid = static_cast<uint32_t>(threadIdx.x);
    const uint32_t wave = tid >> 5;
    const uint32_t lane = tid & 31u;

    uint32_t m_fixed = 0u, h_base = 0u, m_base = 0u, h_fixed = 0u, n_r = 0u;
    uint32_t win_lo = 0u, win_hi = a.k_len, ring_cap = a.pad0;
    G_CPTR(int32_t) idx_row = nullptr;

    if constexpr (IsSwa) {
        h_fixed = static_cast<uint32_t>(blockIdx.x);
        m_base = static_cast<uint32_t>(blockIdx.y) * 8u;
        if (h_fixed >= a.n_heads || m_base >= a.m_tokens || ring_cap == 0u) return;
        n_r = ((a.m_tokens - m_base) < 8u) ? (a.m_tokens - m_base) : 8u;
        const uint32_t min_pos = a.ring_start + m_base;
        const uint32_t max_pos = a.ring_start + m_base + n_r - 1u;
        win_lo = (min_pos + 1u > a.k_len) ? (min_pos + 1u - a.k_len) : 0u;
        win_hi = max_pos + 1u;
    } else {
        m_fixed = static_cast<uint32_t>(blockIdx.x);
        h_base = static_cast<uint32_t>(blockIdx.y) * 8u;
        if (m_fixed >= a.m_tokens || h_base >= a.n_heads) return;
        n_r = ((a.n_heads - h_base) < 8u) ? (a.n_heads - h_base) : 8u;
        if (a.indices_i32_va != 0ull) {
            idx_row = reinterpret_cast<G_CPTR(int32_t)>(a.indices_i32_va) + static_cast<uint64_t>(m_fixed) * a.k_len;
        }
    }

    __shared__ __attribute__((aligned(16))) uint32_t s_q[8][128];   // 4 KB
    __shared__ __attribute__((aligned(16))) uint32_t s_qr[8][16];   // 0.5 KB
    __shared__ __attribute__((aligned(16))) uint32_t s_kv[16][128]; // 8 KB
    __shared__ __attribute__((aligned(16))) uint32_t s_kr[16][16];  // 1 KB
    __shared__ float s_qsc[8];
    __shared__ float s_ksc[16];
    __shared__ int32_t s_kpos[16];
    __shared__ float s_logits[8][16];
    __shared__ __attribute__((aligned(4))) uint8_t s_p8[8][16];
    __shared__ float s_alpha[8];
    __shared__ float s_psc[8];
    __shared__ float s_m[8];
    __shared__ float s_l[8];

    // Phase 0: 8 waves quantize 8 Q rows (1 row per wave!) into LDS once.
    G_CPTR(uint16_t) q_abs_base = reinterpret_cast<G_CPTR(uint16_t)>(a.q_abs_va);
    G_CPTR(uint16_t) q_rope_base = reinterpret_cast<G_CPTR(uint16_t)>(a.q_rope_va);
    {
        float qf[16];
        float qmax = 0.0f;
        float qr0 = 0.0f, qr1 = 0.0f;
        if (wave < n_r) {
            const uint32_t mh = IsSwa ? ((m_base + wave) * a.n_heads + h_fixed) : (m_fixed * a.n_heads + (h_base + wave));
            const uint4 q0 = *reinterpret_cast<G_CPTR(uint4)>(q_abs_base + static_cast<uint64_t>(mh) * 512ull + lane * 16u);
            const uint4 q1 = *reinterpret_cast<G_CPTR(uint4)>(q_abs_base + static_cast<uint64_t>(mh) * 512ull + lane * 16u + 8u);
            const uint32_t w8[8] = { q0.x, q0.y, q0.z, q0.w, q1.x, q1.y, q1.z, q1.w };
            #pragma unroll
            for (uint32_t p = 0u; p < 8u; ++p) {
                qf[2u * p + 0u] = hix2_kir::f16_bits_to_f32(static_cast<uint16_t>(w8[p] & 0xFFFFu));
                qf[2u * p + 1u] = hix2_kir::f16_bits_to_f32(static_cast<uint16_t>(w8[p] >> 16));
                qmax = fmaxf(qmax, fmaxf(fabsf(qf[2u * p + 0u]), fabsf(qf[2u * p + 1u])));
            }
            const uint32_t rp = *reinterpret_cast<G_CPTR(uint32_t)>(q_rope_base + static_cast<uint64_t>(mh) * 64ull + lane * 2u);
            qr0 = hix2_kir::f16_bits_to_f32(static_cast<uint16_t>(rp & 0xFFFFu));
            qr1 = hix2_kir::f16_bits_to_f32(static_cast<uint16_t>(rp >> 16));
            qmax = fmaxf(qmax, fmaxf(fabsf(qr0), fabsf(qr1)));
        }
        qmax = hix2_kir::wave_max_f32(qmax);
        const float qsc = (qmax > 0.0f) ? (qmax * (1.0f / 127.0f)) : 0.0f;
        const float qinv = (qsc > 0.0f) ? (1.0f / qsc) : 0.0f;
        if (lane == 0u) {
            s_qsc[wave] = qsc * a.scale;
            s_m[wave] = -3.402823466e+38f;
            s_l[wave] = 0.0f;
        }
        uint4 qpk = make_uint4(0u, 0u, 0u, 0u);
        if (qinv > 0.0f) {
            qpk.x = hy41_mla_pack_i8x4(qf[0], qf[1], qf[2], qf[3], qinv);
            qpk.y = hy41_mla_pack_i8x4(qf[4], qf[5], qf[6], qf[7], qinv);
            qpk.z = hy41_mla_pack_i8x4(qf[8], qf[9], qf[10], qf[11], qinv);
            qpk.w = hy41_mla_pack_i8x4(qf[12], qf[13], qf[14], qf[15], qinv);
        }
        *reinterpret_cast<uint4*>(&s_q[wave][lane * 4u]) = qpk;
        const uint32_t qrpk = (qinv > 0.0f) ? (
            (static_cast<uint32_t>(static_cast<int32_t>(fminf(fmaxf(rintf(qr0 * qinv), -127.0f), 127.0f))) & 0xFFu) |
            ((static_cast<uint32_t>(static_cast<int32_t>(fminf(fmaxf(rintf(qr1 * qinv), -127.0f), 127.0f))) & 0xFFu) << 8)) : 0u;
        reinterpret_cast<uint16_t*>(&s_qr[wave][0])[lane] = static_cast<uint16_t>(qrpk);
    }

    // Thread mapping for Phase 2 (Q@K^T):
    const uint32_t k_sub = tid & 15u;       // 0..15 split-K over 576 dims
    const uint32_t hw = tid >> 4;           // 0..15
    const uint32_t r_grp = hw >> 3;         // 0..1 (4 rows each)
    const uint32_t k_grp = hw & 7u;         // 0..7 (2 keys each)

    // Thread mapping for Phase 4 (P@V):
    const uint32_t d_grp = tid & 127u;      // 0..127 (4 consecutive dims each -> 512)
    const uint32_t r_half = tid >> 7;       // 0..1 (4 rows each)

    float acc[4][4];
    #pragma unroll
    for (uint32_t i = 0u; i < 4u; ++i) {
        #pragma unroll
        for (uint32_t j = 0u; j < 4u; ++j) acc[i][j] = 0.0f;
    }

    // Cache this thread's Q slice for Phase 2? That would take 8 * 9 = 72 VGPRs — keep in LDS (fast broadcast)!
    const uint32_t ld_row = tid >> 4;       // 0..15
    const uint32_t ld_col = tid & 15u;      // 0..15 (32 bytes = 8 uint32 each -> 512B!)
    G_CPTR(int8_t) kv_base = reinterpret_cast<G_CPTR(int8_t)>(a.kv_cache_va);
    G_CPTR(uint16_t) kvs = reinterpret_cast<G_CPTR(uint16_t)>(a.kv_scale_va);

    for (uint32_t k0 = win_lo; k0 < win_hi; k0 += 16u) {
        // Phase 1: Cooperative load 16 KV rows (256 threads x 32B = 8 KB + 1 KB rope).
        const uint32_t kp = k0 + ld_row;
        int32_t phys = -1;
        if (kp < win_hi) {
            if constexpr (IsSwa) {
                phys = static_cast<int32_t>(kp % ring_cap);
            } else {
                phys = (idx_row != nullptr) ? idx_row[kp] : static_cast<int32_t>(kp);
            }
        }
        if (phys >= 0) {
            const uint64_t row_off = static_cast<uint64_t>(static_cast<uint32_t>(phys)) * 576ull;
            const uint4 v0 = *reinterpret_cast<G_CPTR(uint4)>(kv_base + row_off + ld_col * 32u);
            const uint4 v1 = *reinterpret_cast<G_CPTR(uint4)>(kv_base + row_off + ld_col * 32u + 16u);
            *reinterpret_cast<uint4*>(&s_kv[ld_row][ld_col * 8u]) = v0;
            *reinterpret_cast<uint4*>(&s_kv[ld_row][ld_col * 8u + 4u]) = v1;
            s_kr[ld_row][ld_col] = *reinterpret_cast<G_CPTR(uint32_t)>(kv_base + row_off + 512ull + ld_col * 4u);
            if (ld_col == 0u) {
                s_ksc[ld_row] = hix2_kir::f16_bits_to_f32(kvs[static_cast<uint32_t>(phys)]);
                s_kpos[ld_row] = static_cast<int32_t>(kp);
            }
        } else if (ld_col == 0u) {
            s_ksc[ld_row] = 0.0f;
            s_kpos[ld_row] = -1;
        }
        __syncthreads();

        // Phase 2: Q@K^T via sdot4 (4 rows x 2 keys per thread, split-K=16, ZERO bank conflict, ZERO LDS red!).
        {
            const uint32_t k_a = k_grp * 2u;
            const uint32_t k_b = k_a + 1u;
            int32_t dot_i[4][2];
            #pragma unroll
            for (uint32_t i = 0u; i < 4u; ++i) { dot_i[i][0] = 0; dot_i[i][1] = 0; }

            // Latent part: 2 uint4 chunks per thread (k_sub*4 and 64+k_sub*4 -> 8 words = 32 dims/thread x 16 = 512).
            #pragma unroll
            for (uint32_t c = 0u; c < 2u; ++c) {
                const uint32_t woff = c * 64u + k_sub * 4u;
                const uint4 ka = *reinterpret_cast<const uint4*>(&s_kv[k_a][woff]);
                const uint4 kb = *reinterpret_cast<const uint4*>(&s_kv[k_b][woff]);
                #pragma unroll
                for (uint32_t i = 0u; i < 4u; ++i) {
                    const uint4 qr = *reinterpret_cast<const uint4*>(&s_q[r_grp * 4u + i][woff]);
                    dot_i[i][0] = hix2_kir::kir_dot4_i8(qr.x, ka.x, dot_i[i][0]);
                    dot_i[i][0] = hix2_kir::kir_dot4_i8(qr.y, ka.y, dot_i[i][0]);
                    dot_i[i][0] = hix2_kir::kir_dot4_i8(qr.z, ka.z, dot_i[i][0]);
                    dot_i[i][0] = hix2_kir::kir_dot4_i8(qr.w, ka.w, dot_i[i][0]);
                    dot_i[i][1] = hix2_kir::kir_dot4_i8(qr.x, kb.x, dot_i[i][1]);
                    dot_i[i][1] = hix2_kir::kir_dot4_i8(qr.y, kb.y, dot_i[i][1]);
                    dot_i[i][1] = hix2_kir::kir_dot4_i8(qr.z, kb.z, dot_i[i][1]);
                    dot_i[i][1] = hix2_kir::kir_dot4_i8(qr.w, kb.w, dot_i[i][1]);
                }
            }
            // RoPE part: 1 uint32 word per thread (16 words = 64 dims).
            const uint32_t kra = s_kr[k_a][k_sub];
            const uint32_t krb = s_kr[k_b][k_sub];
            #pragma unroll
            for (uint32_t i = 0u; i < 4u; ++i) {
                const uint32_t qrr = s_qr[r_grp * 4u + i][k_sub];
                dot_i[i][0] = hix2_kir::kir_dot4_i8(qrr, kra, dot_i[i][0]);
                dot_i[i][1] = hix2_kir::kir_dot4_i8(qrr, krb, dot_i[i][1]);
            }
            #pragma unroll
            for (uint32_t i = 0u; i < 4u; ++i) {
                const int32_t s0 = hy41_half16_sum_i32_mla(dot_i[i][0]);
                const int32_t s1 = hy41_half16_sum_i32_mla(dot_i[i][1]);
                if (k_sub == 0u) {
                    const uint32_t r = r_grp * 4u + i;
                    const float qsc = s_qsc[r];
                    s_logits[r][k_a] = static_cast<float>(s0) * qsc * s_ksc[k_a];
                    s_logits[r][k_b] = static_cast<float>(s1) * qsc * s_ksc[k_b];
                }
            }
        }
        __syncthreads();

        // Phase 3: Online softmax + P quantization into signed [0..127] int8 (tid < 128, 100% half-wave).
        if (tid < 128u) {
            const uint32_t r = tid >> 4;
            const uint32_t j = tid & 15u;
            const int32_t kp_j = s_kpos[j];
            bool valid = (r < n_r) && (kp_j >= 0);
            if constexpr (IsSwa) {
                const uint32_t pos_r = a.ring_start + m_base + r;
                const uint32_t lo_r = (pos_r + 1u > a.k_len) ? (pos_r + 1u - a.k_len) : 0u;
                valid = valid && (static_cast<uint32_t>(kp_j) >= lo_r) && (static_cast<uint32_t>(kp_j) <= pos_r);
            }
            const float logit = valid ? s_logits[r][j] : -3.402823466e+38f;
            const float m_tile = hy41_half16_max_f32_mla(logit);
            const float m_cur = s_m[r];
            float alpha = 1.0f;
            float psc = 0.0f;
            uint8_t pq = 0u;
            if (m_tile > -3.0e38f) {
                const float m_new = fmaxf(m_cur, m_tile);
                alpha = (m_cur > -3.0e38f) ? hw_exp2_f32((m_cur - m_new) * hix2_kir::kLog2e) : 0.0f;
                const float p = valid ? hw_exp2_f32((logit - m_new) * hix2_kir::kLog2e) : 0.0f;
                const float l_tile = hy41_half16_sum_f32_mla(p);
                const float pk = p * s_ksc[j];
                const float pk_max = hy41_half16_max_f32_mla(pk);
                psc = (pk_max > 0.0f) ? (pk_max * (1.0f / 127.0f)) : 0.0f;
                const float p_inv = (psc > 0.0f) ? (1.0f / psc) : 0.0f;
                if (p_inv > 0.0f) {
                    pq = static_cast<uint8_t>(static_cast<int32_t>(fminf(fmaxf(rintf(pk * p_inv), 0.0f), 127.0f)));
                }
                if (j == 0u) {
                    s_m[r] = m_new;
                    s_l[r] = fmaf(s_l[r], alpha, l_tile);
                }
            }
            s_p8[r][j] = pq;
            if (j == 0u) {
                s_alpha[r] = alpha;
                s_psc[r] = psc;
            }
        }
        __syncthreads();

        // Phase 4: P@V via native Wave32 sdot4 (4 rows x 4 dims per thread, 4x V reuse across rows!).
        {
            float al[4], ps[4];
            bool any_p = false;
            #pragma unroll
            for (uint32_t i = 0u; i < 4u; ++i) {
                const uint32_t r = r_half * 4u + i;
                al[i] = s_alpha[r];
                ps[i] = s_psc[r];
                if (al[i] != 1.0f) {
                    #pragma unroll
                    for (uint32_t j = 0u; j < 4u; ++j) acc[i][j] *= al[i];
                }
                if (ps[i] > 0.0f) any_p = true;
            }
            if (any_p) {
                int32_t dpv[4][4];
                #pragma unroll
                for (uint32_t i = 0u; i < 4u; ++i) {
                    #pragma unroll
                    for (uint32_t j = 0u; j < 4u; ++j) dpv[i][j] = 0;
                }
                #pragma unroll 1
                for (uint32_t k4 = 0u; k4 < 4u; ++k4) {
                    const uint32_t kb = k4 << 2;
                    const uint4 vt = hy41_transpose4x4_i8(
                        s_kv[kb + 0u][d_grp], s_kv[kb + 1u][d_grp],
                        s_kv[kb + 2u][d_grp], s_kv[kb + 3u][d_grp]);
                    #pragma unroll
                    for (uint32_t i = 0u; i < 4u; ++i) {
                        const uint32_t pw = *reinterpret_cast<const uint32_t*>(&s_p8[r_half * 4u + i][kb]);
                        dpv[i][0] = hix2_kir::kir_dot4_i8(pw, vt.x, dpv[i][0]);
                        dpv[i][1] = hix2_kir::kir_dot4_i8(pw, vt.y, dpv[i][1]);
                        dpv[i][2] = hix2_kir::kir_dot4_i8(pw, vt.z, dpv[i][2]);
                        dpv[i][3] = hix2_kir::kir_dot4_i8(pw, vt.w, dpv[i][3]);
                    }
                }
                #pragma unroll
                for (uint32_t i = 0u; i < 4u; ++i) {
                    const float psc_i = ps[i];
                    if (psc_i > 0.0f) {
                        #pragma unroll
                        for (uint32_t j = 0u; j < 4u; ++j) {
                            acc[i][j] = fmaf(static_cast<float>(dpv[i][j]), psc_i, acc[i][j]);
                        }
                    }
                }
            }
        }
        __syncthreads();
    }

    // Final sink LSE normalization + coalesced uint2 FP16x4 store.
    const bool has_sink = (a.sink_f32_va != 0ull);
    G_CPTR(float) sink_ptr = reinterpret_cast<G_CPTR(float)>(a.sink_f32_va);
    G_PTR(uint16_t) out_base = reinterpret_cast<G_PTR(uint16_t)>(a.out_va);
    #pragma unroll
    for (uint32_t i = 0u; i < 4u; ++i) {
        const uint32_t r = r_half * 4u + i;
        if (r >= n_r) continue;
        const uint32_t h = IsSwa ? h_fixed : (h_base + r);
        const uint32_t m = IsSwa ? (m_base + r) : m_fixed;
        const float sink_v = has_sink ? sink_ptr[h] : -3.402823466e+38f;
        const float mr = s_m[r];
        const float lr = s_l[r];
        const float gm = has_sink ? fmaxf(mr, sink_v) : mr;
        const float scr = (mr > -3.0e38f) ? hw_exp2_f32((mr - gm) * hix2_kir::kLog2e) : 0.0f;
        const float gl = (has_sink ? hw_exp2_f32((sink_v - gm) * hix2_kir::kLog2e) : 0.0f) + lr * scr;
        const float inv = (gl > 0.0f) ? (scr / gl) : 0.0f;
        const uint32_t mh = m * a.n_heads + h;
        const uint2 pk = make_uint2(
            hix2_kir::pack_h2_bits_rn(acc[i][0] * inv, acc[i][1] * inv),
            hix2_kir::pack_h2_bits_rn(acc[i][2] * inv, acc[i][3] * inv));
        *reinterpret_cast<G_PTR(uint2)>(out_base + static_cast<uint64_t>(mh) * 512ull + d_grp * 4u) = pk;
    }
}

}  // namespace

// Fused 8-head Sparse FlashMLA-INT8 (BK=16, native Wave32 sdot4 Q@K^T + sdot4 P@V, 8x KV reuse).
// Grid: (m_tokens, (n_heads + 7) / 8, 1), Block: (256, 1, 1)
extern "C" __global__ __launch_bounds__(256)
void hix2_hy41_mla_sparse_attn_h8_i8(Hix2Hy41MlaArgs a) {
    hy41_mla_attn_tile8_i8<false>(a);
}

// Fused 8-query SWA-512 ring FlashMLA-INT8 (BK=16, native Wave32 sdot4 Q@K^T + sdot4 P@V, 8x KV reuse).
// Grid: (n_heads, (m_tokens + 7) / 8, 1), Block: (256, 1, 1)
extern "C" __global__ __launch_bounds__(256)
void hix2_hy41_mla_swa_attn_bm8_i8(Hix2Hy41MlaArgs a) {
    hy41_mla_attn_tile8_i8<true>(a);
}

// ===========================================================================
// High-throughput 64 TOP/s SWA-512 ring attention (BM=128 x BN=128 sdot4)
// Reuses caller-provided dead scratch `gate_va` (rc.moe_gu, 201 MiB >= 161 MiB):
//   q_i8[H, M, 576] + q_sc[H, M] + k_i8[win, 576] + k_sc[win] +
//   v_i8_t[512, win_pad] + s_f16[H, M, 640] + p_i8[H, M, 640] + p_sc[H, M].
// ===========================================================================
namespace {
__device__ __forceinline__ uint64_t hy41_swa_align256(uint64_t x) { return (x + 255ull) & ~255ull; }
__device__ __forceinline__ uint32_t hy41_swa_align128_u32(uint32_t x) { return (x + 127u) & ~127u; }

struct Hy41SwaLayout {
    uint32_t win_len;
    uint32_t win_pad;
    uint64_t q_i8_off;
    uint64_t q_sc_off;
    uint64_t k_i8_off;
    uint64_t k_sc_off;
    uint64_t vt_off;
    uint64_t s_f16_off;
    uint64_t p_i8_off;
    uint64_t p_sc_off;
};

__device__ __forceinline__ Hy41SwaLayout hy41_swa_layout(uint32_t M, uint32_t H, uint32_t k_len) {
    Hy41SwaLayout L{};
    L.win_len = k_len + M;
    L.win_pad = hy41_swa_align128_u32(L.win_len);
    L.q_i8_off = 0ull;
    L.q_sc_off = hy41_swa_align256(static_cast<uint64_t>(H) * M * 576ull);
    L.k_i8_off = L.q_sc_off + hy41_swa_align256(static_cast<uint64_t>(H) * M * 4ull);
    L.k_sc_off = L.k_i8_off + hy41_swa_align256(static_cast<uint64_t>(L.win_len) * 576ull);
    L.vt_off = L.k_sc_off + hy41_swa_align256(static_cast<uint64_t>(L.win_len) * 4ull);
    L.s_f16_off = L.vt_off + hy41_swa_align256(512ull * L.win_pad);
    L.p_i8_off = L.s_f16_off + hy41_swa_align256(static_cast<uint64_t>(H) * M * 640ull * 2ull);
    L.p_sc_off = L.p_i8_off + hy41_swa_align256(static_cast<uint64_t>(H) * M * 640ull);
    return L;
}
}  // namespace

// Prep Q INT8 [H, M, 576] + contiguous ring K INT8 [win_len, 576] + transposed V INT8 [512, win_pad].
// Grid: (M + ceil(win_len / 16), H_or_1, 1) -> launch with grid = (max(M*H, win_len), 1, 1), Block = 256.
// Better: grid.x = M, grid.y = H + 1 (y < H: quant Q[m, h]; y == H: gather K/V ring rows for idx m*16..).
extern "C" __global__ __launch_bounds__(256)
void hix2_hy41_mla_swa_prep_q_i8(Hix2Hy41MlaArgs a) {
    const uint32_t m = static_cast<uint32_t>(blockIdx.x);
    const uint32_t h = static_cast<uint32_t>(blockIdx.y);
    if (m >= a.m_tokens || h >= a.n_heads) return;
    const uint32_t tid = static_cast<uint32_t>(threadIdx.x);
    const uint32_t wave = tid >> 5;
    const uint32_t lane = tid & 31u;
    const Hy41SwaLayout L = hy41_swa_layout(a.m_tokens, a.n_heads, a.k_len);
    const uint32_t mh = m * a.n_heads + h;

    // 1 wave handles 1 row cleanly (tid < 32 active) — pack 8 rows per CTA via grid.x = (M+7)/8!
    const uint32_t m_row = m * 8u + wave;
    if (m_row >= a.m_tokens) return;
    const uint32_t mh_row = m_row * a.n_heads + h;

    G_CPTR(uint16_t) qa = reinterpret_cast<G_CPTR(uint16_t)>(a.q_abs_va) + static_cast<uint64_t>(mh_row) * 512ull;
    G_CPTR(uint16_t) qr = reinterpret_cast<G_CPTR(uint16_t)>(a.q_rope_va) + static_cast<uint64_t>(mh_row) * 64ull;
    const uint4 q0 = *reinterpret_cast<G_CPTR(uint4)>(qa + lane * 16u);
    const uint4 q1 = *reinterpret_cast<G_CPTR(uint4)>(qa + lane * 16u + 8u);
    const uint32_t w8[8] = { q0.x, q0.y, q0.z, q0.w, q1.x, q1.y, q1.z, q1.w };
    float qf[16];
    float qmax = 0.0f;
    #pragma unroll
    for (uint32_t p = 0u; p < 8u; ++p) {
        qf[2u * p + 0u] = hix2_kir::f16_bits_to_f32(static_cast<uint16_t>(w8[p] & 0xFFFFu));
        qf[2u * p + 1u] = hix2_kir::f16_bits_to_f32(static_cast<uint16_t>(w8[p] >> 16));
        qmax = fmaxf(qmax, fmaxf(fabsf(qf[2u * p + 0u]), fabsf(qf[2u * p + 1u])));
    }
    const uint32_t rp = *reinterpret_cast<G_CPTR(uint32_t)>(qr + lane * 2u);
    const float qr0 = hix2_kir::f16_bits_to_f32(static_cast<uint16_t>(rp & 0xFFFFu));
    const float qr1 = hix2_kir::f16_bits_to_f32(static_cast<uint16_t>(rp >> 16));
    qmax = fmaxf(qmax, fmaxf(fabsf(qr0), fabsf(qr1)));
    qmax = hix2_kir::wave_max_f32(qmax);
    const float qsc = (qmax > 0.0f) ? (qmax * (1.0f / 127.0f)) : 0.0f;
    const float qinv = (qsc > 0.0f) ? (1.0f / qsc) : 0.0f;

    G_PTR(uint8_t) dst = reinterpret_cast<G_PTR(uint8_t)>(a.gate_va + L.q_i8_off) +
        (static_cast<uint64_t>(h) * a.m_tokens + m_row) * 576ull;
    uint4 pk = make_uint4(0u, 0u, 0u, 0u);
    if (qinv > 0.0f) {
        pk.x = hy41_mla_pack_i8x4(qf[0], qf[1], qf[2], qf[3], qinv);
        pk.y = hy41_mla_pack_i8x4(qf[4], qf[5], qf[6], qf[7], qinv);
        pk.z = hy41_mla_pack_i8x4(qf[8], qf[9], qf[10], qf[11], qinv);
        pk.w = hy41_mla_pack_i8x4(qf[12], qf[13], qf[14], qf[15], qinv);
    }
    *reinterpret_cast<G_PTR(uint4)>(dst + lane * 16u) = pk;
    const uint16_t qrpk = (qinv > 0.0f) ? static_cast<uint16_t>(
        (static_cast<uint32_t>(static_cast<int32_t>(fminf(fmaxf(rintf(qr0 * qinv), -127.0f), 127.0f))) & 0xFFu) |
        ((static_cast<uint32_t>(static_cast<int32_t>(fminf(fmaxf(rintf(qr1 * qinv), -127.0f), 127.0f))) & 0xFFu) << 8)) : 0u;
    *reinterpret_cast<G_PTR(uint16_t)>(dst + 512ull + lane * 2u) = qrpk;
    if (lane == 0u) {
        reinterpret_cast<G_PTR(float)>(a.gate_va + L.q_sc_off)[static_cast<uint64_t>(h) * a.m_tokens + m_row] = qsc * a.scale;
    }
    (void)mh;
}

// Gather contiguous ring K INT8 [win_len, 576] + transposed V INT8 [512, win_pad].
// Grid: ((win_pad + 31) / 32, 1, 1), Block: (256, 1, 1)
extern "C" __global__ __launch_bounds__(256)
void hix2_hy41_mla_swa_prep_kv_i8(Hix2Hy41MlaArgs a) {
    const uint32_t j0 = static_cast<uint32_t>(blockIdx.x) * 32u;
    const uint32_t tid = static_cast<uint32_t>(threadIdx.x);
    const Hy41SwaLayout L = hy41_swa_layout(a.m_tokens, a.n_heads, a.k_len);
    const uint32_t ring_cap = a.pad0;
    if (ring_cap == 0u) return;

    __shared__ __attribute__((aligned(16))) uint32_t s_v[32][128]; // 16 KB (32 keys x 512 bytes)

    G_CPTR(int8_t) kv_base = reinterpret_cast<G_CPTR(int8_t)>(a.kv_cache_va);
    G_CPTR(uint16_t) kvs = reinterpret_cast<G_CPTR(uint16_t)>(a.kv_scale_va);
    G_PTR(int8_t) k_dst = reinterpret_cast<G_PTR(int8_t)>(a.gate_va + L.k_i8_off);
    G_PTR(float) ksc_dst = reinterpret_cast<G_PTR(float)>(a.gate_va + L.k_sc_off);
    G_PTR(uint32_t) vt_dst = reinterpret_cast<G_PTR(uint32_t)>(a.gate_va + L.vt_off);

    // 256 threads load 32 rows x 16B per step (4 steps for 512B + 1 step for 64B rope).
    const uint32_t lr = tid >> 3;   // 0..31
    const uint32_t lc = tid & 7u;   // 0..7 (16B each -> 128B per row per step)
    const uint32_t j = j0 + lr;
    const bool valid = (j < L.win_len) && (a.ring_start + j >= a.k_len);
    const uint32_t phys = valid ? ((a.ring_start + j - a.k_len) % ring_cap) : 0u;
    const uint64_t src_off = static_cast<uint64_t>(phys) * 576ull;
    const uint64_t dst_off = static_cast<uint64_t>(j) * 576ull;

    #pragma unroll
    for (uint32_t s = 0u; s < 4u; ++s) {
        const uint32_t off = s * 128u + lc * 16u;
        uint4 v = make_uint4(0u, 0u, 0u, 0u);
        if (valid) v = *reinterpret_cast<G_CPTR(uint4)>(kv_base + src_off + off);
        if (j < L.win_len) *reinterpret_cast<G_PTR(uint4)>(k_dst + dst_off + off) = v;
        *reinterpret_cast<uint4*>(&s_v[lr][s * 32u + lc * 4u]) = v;
    }
    if (j < L.win_len && lc < 4u) {
        uint4 rv = make_uint4(0u, 0u, 0u, 0u);
        if (valid) rv = *reinterpret_cast<G_CPTR(uint4)>(kv_base + src_off + 512ull + lc * 16u);
        *reinterpret_cast<G_PTR(uint4)>(k_dst + dst_off + 512ull + lc * 16u) = rv;
    }
    if (j < L.win_len && lc == 0u) {
        ksc_dst[j] = valid ? hix2_kir::f16_bits_to_f32(kvs[phys]) : 0.0f;
    }
    __syncthreads();

    // Transpose 32 keys x 512 dims -> vt_dst[d, j0..j0+31] (8 uint32 words along k per d).
    // 256 threads = 32 d-groups? Use 2 passes of 256 dims x 8 k4-words = 2048 -> 8 iters/thread.
    const uint32_t k4 = tid & 7u;      // 0..7 (4 keys per word)
    const uint32_t d_sub = tid >> 3;   // 0..31 (4 dims per thread -> 128 dims per pass)
    const uint32_t k_base = k4 << 2;
    #pragma unroll
    for (uint32_t p = 0u; p < 4u; ++p) {
        const uint32_t dw = p * 32u + d_sub;
        const uint4 vt = hy41_transpose4x4_i8(
            s_v[k_base + 0u][dw], s_v[k_base + 1u][dw],
            s_v[k_base + 2u][dw], s_v[k_base + 3u][dw]);
        const uint32_t d0 = dw << 2;
        const uint32_t kw_stride = L.win_pad >> 2;
        vt_dst[static_cast<uint64_t>(d0 + 0u) * kw_stride + (j0 >> 2) + k4] = vt.x;
        vt_dst[static_cast<uint64_t>(d0 + 1u) * kw_stride + (j0 >> 2) + k4] = vt.y;
        vt_dst[static_cast<uint64_t>(d0 + 2u) * kw_stride + (j0 >> 2) + k4] = vt.z;
        vt_dst[static_cast<uint64_t>(d0 + 3u) * kw_stride + (j0 >> 2) + k4] = vt.w;
    }
}

// Banded BM=128 x BN=128 SWA Q@K^T (K=576 = 9x64, Wave32 sdot4, ~60 TOP/s) -> s_f16[H, M, 640].
// Grid: (5, (M + 127) / 128, H), Block: (256, 1, 1)
extern "C" __global__ __launch_bounds__(256)
void hix2_hy41_mla_swa_qk_sdot4(Hix2Hy41MlaArgs a) {
    const uint32_t tid = static_cast<uint32_t>(threadIdx.x);
    const uint32_t tm = tid >> 4;
    const uint32_t tn = tid & 15u;
    const uint32_t kt_blk = static_cast<uint32_t>(blockIdx.x); // 0..4 (128 keys each -> 640)
    const uint32_t m0 = static_cast<uint32_t>(blockIdx.y) * 128u;
    const uint32_t h = static_cast<uint32_t>(blockIdx.z);
    if (h >= a.n_heads || kt_blk >= 5u || m0 >= a.m_tokens) return;

    const Hy41SwaLayout L = hy41_swa_layout(a.m_tokens, a.n_heads, a.k_len);
    const uint32_t M = a.m_tokens;
    const uint32_t k_off_blk = m0 + kt_blk * 128u;
    const uint32_t k_win = L.win_len;
    constexpr uint32_t kv = 576u >> 4; // 36 uint4 per row

    __shared__ __attribute__((aligned(16))) uint32_t s_x[16][128];
    __shared__ __attribute__((aligned(16))) uint32_t s_w[16][128];

    int32_t acc[8][8];
    #pragma unroll
    for (int i = 0; i < 8; ++i)
        #pragma unroll
        for (int j = 0; j < 8; ++j) acc[i][j] = 0;

    G_CPTR(uint4) Q = reinterpret_cast<G_CPTR(uint4)>(a.gate_va + L.q_i8_off) + static_cast<uint64_t>(h) * M * kv;
    G_CPTR(uint4) K = reinterpret_cast<G_CPTR(uint4)>(a.gate_va + L.k_i8_off);
    const uint32_t r_ld = tid >> 2;
    const uint32_t kq = tid & 3u;
    const uint32_t gm0 = m0 + r_ld, gm1 = m0 + 64u + r_ld;
    const uint32_t gk0 = k_off_blk + r_ld, gk1 = k_off_blk + 64u + r_ld;
    const bool full_tile = (m0 + 128u <= M) && (k_off_blk + 128u <= k_win);

    if (full_tile) {
        #pragma unroll 1
        for (uint32_t g = 0u; g < 9u; ++g) {
            const uint32_t kq_off = (g << 2) + kq;
            const uint4 q0 = Q[static_cast<uint64_t>(gm0) * kv + kq_off];
            const uint4 q1 = Q[static_cast<uint64_t>(gm1) * kv + kq_off];
            const uint4 k0 = K[static_cast<uint64_t>(gk0) * kv + kq_off];
            const uint4 k1 = K[static_cast<uint64_t>(gk1) * kv + kq_off];
            s_x[kq * 4u + 0u][r_ld] = q0.x; s_x[kq * 4u + 1u][r_ld] = q0.y;
            s_x[kq * 4u + 2u][r_ld] = q0.z; s_x[kq * 4u + 3u][r_ld] = q0.w;
            s_x[kq * 4u + 0u][64u + r_ld] = q1.x; s_x[kq * 4u + 1u][64u + r_ld] = q1.y;
            s_x[kq * 4u + 2u][64u + r_ld] = q1.z; s_x[kq * 4u + 3u][64u + r_ld] = q1.w;
            s_w[kq * 4u + 0u][r_ld] = k0.x; s_w[kq * 4u + 1u][r_ld] = k0.y;
            s_w[kq * 4u + 2u][r_ld] = k0.z; s_w[kq * 4u + 3u][r_ld] = k0.w;
            s_w[kq * 4u + 0u][64u + r_ld] = k1.x; s_w[kq * 4u + 1u][64u + r_ld] = k1.y;
            s_w[kq * 4u + 2u][64u + r_ld] = k1.z; s_w[kq * 4u + 3u][64u + r_ld] = k1.w;
            __syncthreads();
            #pragma unroll
            for (uint32_t kp = 0u; kp < 16u; ++kp) {
                const uint4 x0 = *reinterpret_cast<const uint4*>(&s_x[kp][tm * 4u]);
                const uint4 x1 = *reinterpret_cast<const uint4*>(&s_x[kp][64u + tm * 4u]);
                const uint4 w0 = *reinterpret_cast<const uint4*>(&s_w[kp][tn * 4u]);
                const uint4 w1 = *reinterpret_cast<const uint4*>(&s_w[kp][64u + tn * 4u]);
                const uint32_t xa[8] = { x0.x, x0.y, x0.z, x0.w, x1.x, x1.y, x1.z, x1.w };
                const uint32_t wa[8] = { w0.x, w0.y, w0.z, w0.w, w1.x, w1.y, w1.z, w1.w };
                #pragma unroll
                for (int i = 0; i < 8; ++i)
                    #pragma unroll
                    for (int j = 0; j < 8; ++j)
                        acc[i][j] = hix2_kir::kir_dot4_i8(xa[i], wa[j], acc[i][j]);
            }
            __syncthreads();
        }
    } else {
        #pragma unroll 1
        for (uint32_t g = 0u; g < 9u; ++g) {
            const uint32_t kq_off = (g << 2) + kq;
            uint4 q0 = make_uint4(0u, 0u, 0u, 0u), q1 = make_uint4(0u, 0u, 0u, 0u);
            uint4 k0 = make_uint4(0u, 0u, 0u, 0u), k1 = make_uint4(0u, 0u, 0u, 0u);
            if (gm0 < M) q0 = Q[static_cast<uint64_t>(gm0) * kv + kq_off];
            if (gm1 < M) q1 = Q[static_cast<uint64_t>(gm1) * kv + kq_off];
            if (gk0 < k_win) k0 = K[static_cast<uint64_t>(gk0) * kv + kq_off];
            if (gk1 < k_win) k1 = K[static_cast<uint64_t>(gk1) * kv + kq_off];
            s_x[kq * 4u + 0u][r_ld] = q0.x; s_x[kq * 4u + 1u][r_ld] = q0.y;
            s_x[kq * 4u + 2u][r_ld] = q0.z; s_x[kq * 4u + 3u][r_ld] = q0.w;
            s_x[kq * 4u + 0u][64u + r_ld] = q1.x; s_x[kq * 4u + 1u][64u + r_ld] = q1.y;
            s_x[kq * 4u + 2u][64u + r_ld] = q1.z; s_x[kq * 4u + 3u][64u + r_ld] = q1.w;
            s_w[kq * 4u + 0u][r_ld] = k0.x; s_w[kq * 4u + 1u][r_ld] = k0.y;
            s_w[kq * 4u + 2u][r_ld] = k0.z; s_w[kq * 4u + 3u][r_ld] = k0.w;
            s_w[kq * 4u + 0u][64u + r_ld] = k1.x; s_w[kq * 4u + 1u][64u + r_ld] = k1.y;
            s_w[kq * 4u + 2u][64u + r_ld] = k1.z; s_w[kq * 4u + 3u][64u + r_ld] = k1.w;
            __syncthreads();
            #pragma unroll
            for (uint32_t kp = 0u; kp < 16u; ++kp) {
                const uint4 x0 = *reinterpret_cast<const uint4*>(&s_x[kp][tm * 4u]);
                const uint4 x1 = *reinterpret_cast<const uint4*>(&s_x[kp][64u + tm * 4u]);
                const uint4 w0 = *reinterpret_cast<const uint4*>(&s_w[kp][tn * 4u]);
                const uint4 w1 = *reinterpret_cast<const uint4*>(&s_w[kp][64u + tn * 4u]);
                const uint32_t xa[8] = { x0.x, x0.y, x0.z, x0.w, x1.x, x1.y, x1.z, x1.w };
                const uint32_t wa[8] = { w0.x, w0.y, w0.z, w0.w, w1.x, w1.y, w1.z, w1.w };
                #pragma unroll
                for (int i = 0; i < 8; ++i)
                    #pragma unroll
                    for (int j = 0; j < 8; ++j)
                        acc[i][j] = hix2_kir::kir_dot4_i8(xa[i], wa[j], acc[i][j]);
            }
            __syncthreads();
        }
    }

    G_CPTR(float) qsc = reinterpret_cast<G_CPTR(float)>(a.gate_va + L.q_sc_off) + static_cast<uint64_t>(h) * M;
    G_CPTR(float) ksc = reinterpret_cast<G_CPTR(float)>(a.gate_va + L.k_sc_off);
    G_PTR(uint16_t) S = reinterpret_cast<G_PTR(uint16_t)>(a.gate_va + L.s_f16_off) + static_cast<uint64_t>(h) * M * 640ull;
    const uint32_t nbase = kt_blk * 128u;
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        const uint32_t om0 = m0 + tm * 4u + static_cast<uint32_t>(i);
        const uint32_t om1 = om0 + 64u;
        const float sq0 = (om0 < M) ? qsc[om0] : 0.0f;
        const float sq1 = (om1 < M) ? qsc[om1] : 0.0f;
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            const uint32_t gk_a = k_off_blk + tn * 4u + static_cast<uint32_t>(j);
            const uint32_t gk_b = gk_a + 64u;
            const float sk0 = (gk_a < k_win) ? ksc[gk_a] : 0.0f;
            const float sk1 = (gk_b < k_win) ? ksc[gk_b] : 0.0f;
            if (om0 < M) {
                S[static_cast<uint64_t>(om0) * 640ull + nbase + tn * 4u + j] =
                    hix2_kir::f32_to_f16_bits_rn(static_cast<float>(acc[i][j]) * (sq0 * sk0));
                S[static_cast<uint64_t>(om0) * 640ull + nbase + 64u + tn * 4u + j] =
                    hix2_kir::f32_to_f16_bits_rn(static_cast<float>(acc[i][4 + j]) * (sq0 * sk1));
            }
            if (om1 < M) {
                S[static_cast<uint64_t>(om1) * 640ull + nbase + tn * 4u + j] =
                    hix2_kir::f32_to_f16_bits_rn(static_cast<float>(acc[4 + i][j]) * (sq1 * sk0));
                S[static_cast<uint64_t>(om1) * 640ull + nbase + 64u + tn * 4u + j] =
                    hix2_kir::f32_to_f16_bits_rn(static_cast<float>(acc[4 + i][4 + j]) * (sq1 * sk1));
            }
        }
    }
}

// Causal SWA softmax + learnable sink + P_i8 quantization (reads s_f16[h, m, 0..639], writes p_i8 + p_sc).
// Grid: ((M + 3) / 4, H, 1), Block: (128, 1, 1) -> 1 Wave32 per row, 20 keys/lane!
extern "C" __global__ __launch_bounds__(128)
void hix2_hy41_mla_swa_softmax_p8(Hix2Hy41MlaArgs a) {
    const uint32_t tid = static_cast<uint32_t>(threadIdx.x);
    const uint32_t wave = tid >> 5;
    const uint32_t lane = tid & 31u;
    const uint32_t gm = static_cast<uint32_t>(blockIdx.x) * 4u + wave;
    const uint32_t h = static_cast<uint32_t>(blockIdx.y);
    if (gm >= a.m_tokens || h >= a.n_heads) return;
    const Hy41SwaLayout L = hy41_swa_layout(a.m_tokens, a.n_heads, a.k_len);
    const uint32_t m0 = gm & ~127u;
    const uint32_t r = gm - m0; // 0..127
    const uint32_t j_lo = r + 1u;
    const uint32_t j_hi = r + a.k_len; // inclusive (512 keys max)

    G_CPTR(uint16_t) s_row = reinterpret_cast<G_CPTR(uint16_t)>(a.gate_va + L.s_f16_off) +
        (static_cast<uint64_t>(h) * a.m_tokens + gm) * 640ull;
    G_CPTR(float) ksc = reinterpret_cast<G_CPTR(float)>(a.gate_va + L.k_sc_off) + m0;
    G_PTR(uint8_t) p_row = reinterpret_cast<G_PTR(uint8_t)>(a.gate_va + L.p_i8_off) +
        (static_cast<uint64_t>(h) * a.m_tokens + gm) * 640ull;
    const bool has_sink = (a.sink_f32_va != 0ull);
    const float sink_v = has_sink ? reinterpret_cast<G_CPTR(float)>(a.sink_f32_va)[h] : -3.402823466e+38f;

    float vals[20];
    bool vld[20];
    float mx = sink_v;
    #pragma unroll
    for (uint32_t t = 0u; t < 20u; ++t) {
        const uint32_t j = t * 32u + lane;
        const bool ok = (j >= j_lo) && (j <= j_hi) && (a.ring_start + m0 + j >= a.k_len);
        vld[t] = ok;
        const float sv = ok ? hix2_kir::f16_bits_to_f32(s_row[j]) : -3.402823466e+38f;
        vals[t] = sv;
        mx = fmaxf(mx, sv);
    }
    mx = hix2_kir::wave_max_f32(mx);
    float lsum = 0.0f;
    float pks[20];
    float pk_mx = 0.0f;
    #pragma unroll
    for (uint32_t t = 0u; t < 20u; ++t) {
        const uint32_t j = t * 32u + lane;
        const float p = vld[t] ? hw_exp2_f32((vals[t] - mx) * hix2_kir::kLog2e) : 0.0f;
        lsum += p;
        const float pk = vld[t] ? (p * ksc[j]) : 0.0f;
        pks[t] = pk;
        pk_mx = fmaxf(pk_mx, pk);
    }
    lsum = hix2_kir::wave_sum_f32(lsum) + (has_sink ? hw_exp2_f32((sink_v - mx) * hix2_kir::kLog2e) : 0.0f);
    pk_mx = hix2_kir::wave_max_f32(pk_mx);
    const float inv_l = (lsum > 0.0f) ? (1.0f / lsum) : 0.0f;
    const float p_sc = (pk_mx > 0.0f) ? (pk_mx * inv_l * (1.0f / 127.0f)) : 0.0f;
    const float p_inv = (pk_mx > 0.0f) ? (127.0f / pk_mx) : 0.0f;
    #pragma unroll
    for (uint32_t t = 0u; t < 20u; ++t) {
        const uint32_t j = t * 32u + lane;
        const uint8_t pq = (vld[t] && p_inv > 0.0f)
            ? static_cast<uint8_t>(static_cast<int32_t>(fminf(fmaxf(rintf(pks[t] * p_inv), 0.0f), 127.0f)))
            : 0u;
        p_row[j] = pq;
    }
    if (lane == 0u) {
        reinterpret_cast<G_PTR(float)>(a.gate_va + L.p_sc_off)[static_cast<uint64_t>(h) * a.m_tokens + gm] = p_sc;
    }
}

// Banded BM=128 x BN=128 SWA P@V (K=640 = 10x64, N=512, Wave32 sdot4, ~60 TOP/s) -> out_f16[M, H, 512].
// Grid: (4, (M + 127) / 128, H), Block: (256, 1, 1)
extern "C" __global__ __launch_bounds__(256)
void hix2_hy41_mla_swa_pv_sdot4(Hix2Hy41MlaArgs a) {
    const uint32_t tid = static_cast<uint32_t>(threadIdx.x);
    const uint32_t tm = tid >> 4;
    const uint32_t tn = tid & 15u;
    const uint32_t d0 = static_cast<uint32_t>(blockIdx.x) * 128u;
    const uint32_t m0 = static_cast<uint32_t>(blockIdx.y) * 128u;
    const uint32_t h = static_cast<uint32_t>(blockIdx.z);
    if (h >= a.n_heads || d0 >= 512u || m0 >= a.m_tokens) return;

    const Hy41SwaLayout L = hy41_swa_layout(a.m_tokens, a.n_heads, a.k_len);
    const uint32_t M = a.m_tokens;
    const uint32_t p_kv = 640u >> 4;       // 40 uint4 per row
    const uint32_t v_kv = L.win_pad >> 4;  // uint4 per row of vt[512, win_pad]
    const uint32_t vk_off = m0 >> 4;       // 128-aligned!

    __shared__ __attribute__((aligned(16))) uint32_t s_x[16][128];
    __shared__ __attribute__((aligned(16))) uint32_t s_w[16][128];

    int32_t acc[8][8];
    #pragma unroll
    for (int i = 0; i < 8; ++i)
        #pragma unroll
        for (int j = 0; j < 8; ++j) acc[i][j] = 0;

    G_CPTR(uint4) P = reinterpret_cast<G_CPTR(uint4)>(a.gate_va + L.p_i8_off) + static_cast<uint64_t>(h) * M * p_kv;
    G_CPTR(uint4) VT = reinterpret_cast<G_CPTR(uint4)>(a.gate_va + L.vt_off);
    const uint32_t r_ld = tid >> 2;
    const uint32_t kq = tid & 3u;
    const uint32_t gm0 = m0 + r_ld, gm1 = m0 + 64u + r_ld;
    const uint32_t gd0 = d0 + r_ld, gd1 = d0 + 64u + r_ld;

    #pragma unroll 1
    for (uint32_t g = 0u; g < 10u; ++g) {
        const uint32_t pk_off = (g << 2) + kq;
        uint4 p0 = make_uint4(0u, 0u, 0u, 0u), p1 = make_uint4(0u, 0u, 0u, 0u);
        if (gm0 < M) p0 = P[static_cast<uint64_t>(gm0) * p_kv + pk_off];
        if (gm1 < M) p1 = P[static_cast<uint64_t>(gm1) * p_kv + pk_off];
        const uint4 v0 = VT[static_cast<uint64_t>(gd0) * v_kv + vk_off + pk_off];
        const uint4 v1 = VT[static_cast<uint64_t>(gd1) * v_kv + vk_off + pk_off];
        s_x[kq * 4u + 0u][r_ld] = p0.x; s_x[kq * 4u + 1u][r_ld] = p0.y;
        s_x[kq * 4u + 2u][r_ld] = p0.z; s_x[kq * 4u + 3u][r_ld] = p0.w;
        s_x[kq * 4u + 0u][64u + r_ld] = p1.x; s_x[kq * 4u + 1u][64u + r_ld] = p1.y;
        s_x[kq * 4u + 2u][64u + r_ld] = p1.z; s_x[kq * 4u + 3u][64u + r_ld] = p1.w;
        s_w[kq * 4u + 0u][r_ld] = v0.x; s_w[kq * 4u + 1u][r_ld] = v0.y;
        s_w[kq * 4u + 2u][r_ld] = v0.z; s_w[kq * 4u + 3u][r_ld] = v0.w;
        s_w[kq * 4u + 0u][64u + r_ld] = v1.x; s_w[kq * 4u + 1u][64u + r_ld] = v1.y;
        s_w[kq * 4u + 2u][64u + r_ld] = v1.z; s_w[kq * 4u + 3u][64u + r_ld] = v1.w;
        __syncthreads();
        #pragma unroll
        for (uint32_t kp = 0u; kp < 16u; ++kp) {
            const uint4 x0 = *reinterpret_cast<const uint4*>(&s_x[kp][tm * 4u]);
            const uint4 x1 = *reinterpret_cast<const uint4*>(&s_x[kp][64u + tm * 4u]);
            const uint4 w0 = *reinterpret_cast<const uint4*>(&s_w[kp][tn * 4u]);
            const uint4 w1 = *reinterpret_cast<const uint4*>(&s_w[kp][64u + tn * 4u]);
            const uint32_t xa[8] = { x0.x, x0.y, x0.z, x0.w, x1.x, x1.y, x1.z, x1.w };
            const uint32_t wa[8] = { w0.x, w0.y, w0.z, w0.w, w1.x, w1.y, w1.z, w1.w };
            #pragma unroll
            for (int i = 0; i < 8; ++i)
                #pragma unroll
                for (int j = 0; j < 8; ++j)
                    acc[i][j] = hix2_kir::kir_dot4_i8(xa[i], wa[j], acc[i][j]);
        }
        __syncthreads();
    }

    G_CPTR(float) psc = reinterpret_cast<G_CPTR(float)>(a.gate_va + L.p_sc_off) + static_cast<uint64_t>(h) * M;
    G_PTR(uint16_t) out_base = reinterpret_cast<G_PTR(uint16_t)>(a.out_va);
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        const uint32_t om0 = m0 + tm * 4u + static_cast<uint32_t>(i);
        const uint32_t om1 = om0 + 64u;
        const float sp0 = (om0 < M) ? psc[om0] : 0.0f;
        const float sp1 = (om1 < M) ? psc[om1] : 0.0f;
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            const uint32_t od0 = d0 + tn * 4u + static_cast<uint32_t>(j);
            const uint32_t od1 = od0 + 64u;
            if (om0 < M) {
                const uint64_t ro = static_cast<uint64_t>(om0 * a.n_heads + h) * 512ull;
                out_base[ro + od0] = hix2_kir::f32_to_f16_bits_rn(static_cast<float>(acc[i][j]) * sp0);
                out_base[ro + od1] = hix2_kir::f32_to_f16_bits_rn(static_cast<float>(acc[i][4 + j]) * sp0);
            }
            if (om1 < M) {
                const uint64_t ro = static_cast<uint64_t>(om1 * a.n_heads + h) * 512ull;
                out_base[ro + od0] = hix2_kir::f32_to_f16_bits_rn(static_cast<float>(acc[4 + i][j]) * sp1);
                out_base[ro + od1] = hix2_kir::f32_to_f16_bits_rn(static_cast<float>(acc[4 + i][4 + j]) * sp1);
            }
        }
    }
}
