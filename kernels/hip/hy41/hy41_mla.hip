// HIX2-KIR: Hy4.1-Flash Gated MLA, Learnable Sink, Interleaved 3D MRoPE, and RMSNorm
// 100% HIX2-KIR: Wave32, zero #ifdef HIX2_RDNA*, zero raw ISA, zero flat_load_/flat_store_.

#include "hix2_abi.h"
#include "hix2_common.h"
#include "hix2_kir_math.h"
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

// Absorbed Q projection: q_abs[m, h, l] = sum_d q_nope[m, h, d] * W_kc[h, d, l].
// kv_b layout: [n_heads, qk_nope + v_dim, kv_lora].
// Grid: ((kv_lora + 3) / 4, m_tokens * n_heads, 1), Block: (128, 1, 1)
extern "C" __global__ __launch_bounds__(128)
void hix2_hy41_mla_absorb_q(Hix2Hy41MlaArgs a) {
    const uint32_t tid = static_cast<uint32_t>(threadIdx.x);
    const uint32_t wave = tid >> 5;
    const uint32_t lane = tid & 31u;
    const uint32_t l = static_cast<uint32_t>(blockIdx.x) * 4u + wave;
    const uint32_t mh = static_cast<uint32_t>(blockIdx.y);
    if (l >= a.kv_lora || mh >= a.m_tokens * a.n_heads) return;
    const uint32_t h = mh % a.n_heads;

    G_CPTR(uint16_t) qn = reinterpret_cast<G_CPTR(uint16_t)>(a.q_nope_va) + static_cast<uint64_t>(mh) * a.qk_nope;
    G_CPTR(uint16_t) wkc = reinterpret_cast<G_CPTR(uint16_t)>(a.kv_b_va) +
        static_cast<uint64_t>(h) * (a.qk_nope + a.v_dim) * a.kv_lora;

    float acc = 0.0f;
    for (uint32_t d = lane; d < a.qk_nope; d += 32u) {
        acc = fmaf(hix2_kir::f16_bits_to_f32(qn[d]), hix2_bf16_bits2f(wkc[static_cast<uint64_t>(d) * a.kv_lora + l]), acc);
    }
    acc = hix2_kir::wave_sum_f32(acc);
    if (lane == 0u) {
        reinterpret_cast<G_PTR(uint16_t)>(a.q_abs_va)[static_cast<uint64_t>(mh) * a.kv_lora + l] =
            hix2_kir::f32_to_f16_bits_rn(acc);
    }
}

// Absorbed Gated-MLA online softmax attention with learnable sink s_aux in LSE.
// Supports both sparse indexed (indices_i32_va != 0, -1 masked) and SWA-512 ring (is_ring=1).
// Output: latent read[m, h, kv_lora] stored in FP16 at out_va.
// Grid: (n_heads, m_tokens, 1), Block: (256, 1, 1)
extern "C" __global__ __launch_bounds__(256)
void hix2_hy41_mla_sparse_attn(Hix2Hy41MlaArgs a) {
    const uint32_t h = static_cast<uint32_t>(blockIdx.x);
    const uint32_t m = static_cast<uint32_t>(blockIdx.y);
    if (h >= a.n_heads || m >= a.m_tokens) return;
    const uint32_t tid = static_cast<uint32_t>(threadIdx.x);
    const uint32_t wave = tid >> 5;
    const uint32_t lane = tid & 31u;
    const uint32_t kv_stride = a.kv_lora + a.qk_rope;
    const uint32_t mh = m * a.n_heads + h;

    __shared__ float s_red[8];
    __shared__ float s_q_abs[512];
    __shared__ float s_q_rope[64];
    __shared__ float s_m;
    __shared__ float s_l;
    __shared__ float s_alpha;
    __shared__ float s_w;

    G_CPTR(uint16_t) q_abs = reinterpret_cast<G_CPTR(uint16_t)>(a.q_abs_va) + static_cast<uint64_t>(mh) * a.kv_lora;
    G_CPTR(uint16_t) q_rope = reinterpret_cast<G_CPTR(uint16_t)>(a.q_rope_va) + static_cast<uint64_t>(mh) * a.qk_rope;
    for (uint32_t d = tid; d < a.kv_lora && d < 512u; d += 256u) s_q_abs[d] = hix2_kir::f16_bits_to_f32(q_abs[d]);
    for (uint32_t d = tid; d < a.qk_rope && d < 64u; d += 256u) s_q_rope[d] = hix2_kir::f16_bits_to_f32(q_rope[d]);
    __syncthreads();

    const bool is_i8 = (a.kv_is_int8 != 0u) && (a.kv_scale_va != 0ull);
    G_CPTR(uint16_t) kv_cache_f16 = reinterpret_cast<G_CPTR(uint16_t)>(a.kv_cache_va);
    G_CPTR(int8_t) kv_cache_i8 = reinterpret_cast<G_CPTR(int8_t)>(a.kv_cache_va);
    G_CPTR(uint16_t) kv_scales = reinterpret_cast<G_CPTR(uint16_t)>(a.kv_scale_va);
    G_CPTR(int32_t) idx_row = (a.indices_i32_va != 0ull)
        ? (reinterpret_cast<G_CPTR(int32_t)>(a.indices_i32_va) + static_cast<uint64_t>(m) * a.k_len)
        : nullptr;

    // Initialize online softmax with learnable sink logit (dropped from V sum).
    const float sink = (a.sink_f32_va != 0ull)
        ? reinterpret_cast<G_CPTR(float)>(a.sink_f32_va)[h]
        : -3.402823466e+38f;
    if (tid == 0u) {
        s_m = sink;
        s_l = (a.sink_f32_va != 0ull) ? 1.0f : 0.0f;
    }
    __syncthreads();

    // Each thread owns 2 latent output dims (kv_lora=512 = 256 * 2) — zero dynamic indexing!
    float acc0 = 0.0f;
    float acc1 = 0.0f;
    const uint32_t d0 = tid;
    const uint32_t d1 = tid + 256u;

    // When is_ring=1 and indices_i32_va==0, map logical ki through circular SWA ring
    // starting at ring_start (physical slot of logical key 0; exact for pre-wrap and full wrapped rings).
    const uint32_t ring_base = (idx_row == nullptr && a.is_ring != 0u && a.k_len > 0u)
        ? ((a.ring_start < a.k_len) ? a.ring_start : (a.ring_start % a.k_len))
        : 0u;

    for (uint32_t ki = 0u; ki < a.k_len; ++ki) {
        int32_t phys = static_cast<int32_t>(ki);
        if (idx_row != nullptr) {
            phys = idx_row[ki];
            if (phys < 0) continue;
        } else if (a.is_ring != 0u && a.k_len > 0u) {
            const uint32_t off = ring_base + ki;
            phys = static_cast<int32_t>((off >= a.k_len) ? (off - a.k_len) : off);
        }
        const uint64_t row_off = static_cast<uint64_t>(static_cast<uint32_t>(phys)) * kv_stride;
        const float row_sc = is_i8 ? hix2_kir::f16_bits_to_f32(kv_scales[static_cast<uint32_t>(phys)]) : 1.0f;

        float dot = 0.0f;
        if (is_i8) {
            G_CPTR(int8_t) kv_row_i8 = kv_cache_i8 + row_off;
            for (uint32_t d = tid; d < a.kv_lora && d < 512u; d += 256u) {
                dot = fmaf(s_q_abs[d], static_cast<float>(kv_row_i8[d]), dot);
            }
            if (tid < a.qk_rope && tid < 64u) {
                dot = fmaf(s_q_rope[tid], static_cast<float>(kv_row_i8[a.kv_lora + tid]), dot);
            }
            dot *= row_sc;
        } else {
            G_CPTR(uint16_t) kv_row = kv_cache_f16 + row_off;
            for (uint32_t d = tid; d < a.kv_lora && d < 512u; d += 256u) {
                dot = fmaf(s_q_abs[d], hix2_kir::f16_bits_to_f32(kv_row[d]), dot);
            }
            if (tid < a.qk_rope && tid < 64u) {
                dot = fmaf(s_q_rope[tid], hix2_kir::f16_bits_to_f32(kv_row[a.kv_lora + tid]), dot);
            }
        }
        const float w_dot = hix2_kir::wave_sum_f32(dot);
        if (lane == 0u) s_red[wave] = w_dot;
        __syncthreads();
        if (tid == 0u) {
            float s = 0.0f;
            #pragma unroll
            for (uint32_t w = 0u; w < 8u; ++w) s += s_red[w];
            const float logit = s * a.scale;
            const float m_old = s_m;
            const float m_new = fmaxf(m_old, logit);
            const float alpha = hw_exp2_f32((m_old - m_new) * hix2_kir::kLog2e);
            const float w_cur = hw_exp2_f32((logit - m_new) * hix2_kir::kLog2e);
            s_m = m_new;
            s_l = fmaf(s_l, alpha, w_cur);
            s_alpha = alpha;
            s_w = w_cur;
        }
        __syncthreads();

        const float alpha = s_alpha;
        const float w_cur = s_w;
        if (is_i8) {
            G_CPTR(int8_t) kv_row_i8 = kv_cache_i8 + row_off;
            const float w_sc = w_cur * row_sc;
            if (d0 < a.kv_lora) acc0 = fmaf(w_sc, static_cast<float>(kv_row_i8[d0]), acc0 * alpha);
            if (d1 < a.kv_lora) acc1 = fmaf(w_sc, static_cast<float>(kv_row_i8[d1]), acc1 * alpha);
        } else {
            G_CPTR(uint16_t) kv_row = kv_cache_f16 + row_off;
            if (d0 < a.kv_lora) acc0 = fmaf(w_cur, hix2_kir::f16_bits_to_f32(kv_row[d0]), acc0 * alpha);
            if (d1 < a.kv_lora) acc1 = fmaf(w_cur, hix2_kir::f16_bits_to_f32(kv_row[d1]), acc1 * alpha);
        }
        __syncthreads();
    }

    const float inv_l = (s_l > 0.0f) ? (1.0f / s_l) : 0.0f;
    G_PTR(uint16_t) out = reinterpret_cast<G_PTR(uint16_t)>(a.out_va) + static_cast<uint64_t>(mh) * a.kv_lora;
    if (d0 < a.kv_lora) out[d0] = hix2_kir::f32_to_f16_bits_rn(acc0 * inv_l);
    if (d1 < a.kv_lora) out[d1] = hix2_kir::f32_to_f16_bits_rn(acc1 * inv_l);
}

// Absorbed value projection + elementwise sigmoid gate: out = (read @ W_vc^T) * sigmoid(gate).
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
    for (uint32_t l = lane; l < a.kv_lora; l += 32u) {
        acc = fmaf(hix2_kir::f16_bits_to_f32(read_row[l]), hix2_bf16_bits2f(wvc_row[l]), acc);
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
