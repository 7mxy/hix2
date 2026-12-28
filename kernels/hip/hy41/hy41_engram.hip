// HIX2-KIR: Hy4.1-Flash Engram / PLE per-head RMSNorm & gated hyper-connection update
// Matches vllm-project/vllm engram_ops.py exactly (eps = FLT_EPSILON = 1.1920929e-7f,
// zero FP8 round-trip on BF16 tables, update = (sigmoid(g) + hc_scale) * pre_gamma * rmsnorm(value)).
// 100% HIX2-KIR: Wave32, zero #ifdef HIX2_RDNA*, zero raw ISA, zero flat_load_/flat_store_.

#include "hix2_abi.h"
#include "hix2_common.h"
#include "hix2_kir_math.h"
#include "hix2_kir_reduce.h"

// Per-head RMSNorm over disk-gathered BF16 Engram rows [m_tokens, n_heads, head_dim].
// Negative bucket id zeroes that head's output slice.
// Grid: (m_tokens * n_heads, 1, 1), Block: (128, 1, 1)
extern "C" __global__ __launch_bounds__(128)
void hix2_hy41_engram_head_norm_f32(Hix2Hy41EngramArgs a) {
    const uint32_t row = static_cast<uint32_t>(blockIdx.x);
    const uint32_t total = a.m_tokens * a.n_heads;
    if (row >= total) return;
    const uint32_t head = row % a.n_heads;
    const uint32_t tid = static_cast<uint32_t>(threadIdx.x);
    const uint32_t wave = tid >> 5;
    const uint32_t lane = tid & 31u;

    const int32_t bucket = reinterpret_cast<G_CPTR(int32_t)>(a.hashes_i32_va)[row];
    G_PTR(uint16_t) out = reinterpret_cast<G_PTR(uint16_t)>(a.out_va) + static_cast<uint64_t>(row) * a.head_dim;
    if (bucket < 0) {
        for (uint32_t d = tid; d < a.head_dim; d += 128u) out[d] = 0u;
        return;
    }

    __shared__ float s_red[4];
    __shared__ float s_rstd;

    G_CPTR(uint16_t) src = reinterpret_cast<G_CPTR(uint16_t)>(a.rows_va) + static_cast<uint64_t>(row) * a.head_dim;
    G_CPTR(uint16_t) gamma = reinterpret_cast<G_CPTR(uint16_t)>(a.norm_w_va) + static_cast<uint64_t>(head) * a.head_dim;

    float sq = 0.0f;
    for (uint32_t d = tid; d < a.head_dim; d += 128u) {
        const float v = hix2_bf16_bits2f(src[d]);
        sq = fmaf(v, v, sq);
    }
    const float w_sq = hix2_kir::wave_sum_f32(sq);
    if (lane == 0u) s_red[wave] = w_sq;
    __syncthreads();
    if (tid == 0u) {
        const float tot = s_red[0] + s_red[1] + s_red[2] + s_red[3];
        s_rstd = rsqrtf(tot / static_cast<float>(a.head_dim) + a.eps);
    }
    __syncthreads();

    const float rstd = s_rstd;
    for (uint32_t d = tid; d < a.head_dim; d += 128u) {
        const float v = hix2_bf16_bits2f(src[d]) * rstd * hix2_bf16_bits2f(gamma[d]);
        out[d] = hix2_kir::f32_to_f16_bits_rn(v);
    }
}

// Gated Engram update across all hc_mult streams (matches vLLM `_gated_update_kernel`):
//   gate = sigmoid(sqrt(max(|dot(knorm(k), qnorm(h)) * inv_sqrt_d|, 1e-6)) * sign(dot))
//   signal = pre_gamma * rmsnorm_no_affine(value)
//   out = h + (gate + hc_scale[c]) * signal   (masked to h when all hash cols < 0)
// Grid: (m_tokens, hc_mult, 1), Block: (256, 1, 1)
extern "C" __global__ __launch_bounds__(256)
void hix2_hy41_engram_gated_update(Hix2Hy41EngramArgs a) {
    const uint32_t m = static_cast<uint32_t>(blockIdx.x);
    const uint32_t c = static_cast<uint32_t>(blockIdx.y);
    if (m >= a.m_tokens || c >= a.hc_mult) return;
    const uint32_t tid = static_cast<uint32_t>(threadIdx.x);
    const uint32_t wave = tid >> 5;
    const uint32_t lane = tid & 31u;

    G_CPTR(int32_t) h_cols = reinterpret_cast<G_CPTR(int32_t)>(a.hashes_i32_va) + static_cast<uint64_t>(m) * a.n_hash_cols;
    bool live = false;
    for (uint32_t i = 0u; i < a.n_hash_cols; ++i) {
        if (h_cols[i] >= 0) { live = true; break; }
    }

    const uint64_t h_off = (static_cast<uint64_t>(m) * a.hc_mult + c) * a.dim;
    G_CPTR(uint16_t) hidden = reinterpret_cast<G_CPTR(uint16_t)>(a.hidden_va) + h_off;
    G_PTR(uint16_t) out = reinterpret_cast<G_PTR(uint16_t)>(a.out_va) + h_off;
    if (!live) {
        for (uint32_t d = tid; d < a.dim; d += 256u) out[d] = hidden[d];
        return;
    }

    const uint64_t p_base = static_cast<uint64_t>(m) * (a.hc_mult + 1u) * a.dim;
    G_CPTR(uint16_t) key = reinterpret_cast<G_CPTR(uint16_t)>(a.proj_va) + p_base + static_cast<uint64_t>(c) * a.dim;
    G_CPTR(uint16_t) val = reinterpret_cast<G_CPTR(uint16_t)>(a.proj_va) + p_base + static_cast<uint64_t>(a.hc_mult) * a.dim;
    G_CPTR(uint16_t) k_w = reinterpret_cast<G_CPTR(uint16_t)>(a.norm_w_va) + static_cast<uint64_t>(c) * a.dim;
    G_CPTR(uint16_t) q_w = reinterpret_cast<G_CPTR(uint16_t)>(a.q_norm_w_va) + static_cast<uint64_t>(c) * a.dim;
    G_CPTR(uint16_t) pre_g = reinterpret_cast<G_CPTR(uint16_t)>(a.pre_gamma_va);
    G_CPTR(uint16_t) hc_sc = reinterpret_cast<G_CPTR(uint16_t)>(a.hc_scales_va) + static_cast<uint64_t>(c) * a.dim;

    __shared__ float s_red[8][3];
    __shared__ float s_kr;
    __shared__ float s_qr;
    __shared__ float s_vr;
    __shared__ float s_gate;

    float k_sq = 0.0f, q_sq = 0.0f, v_sq = 0.0f;
    for (uint32_t d = tid; d < a.dim; d += 256u) {
        const float kv = hix2_kir::f16_bits_to_f32(key[d]);
        const float qv = hix2_kir::f16_bits_to_f32(hidden[d]);
        const float vv = hix2_kir::f16_bits_to_f32(val[d]);
        k_sq = fmaf(kv, kv, k_sq);
        q_sq = fmaf(qv, qv, q_sq);
        v_sq = fmaf(vv, vv, v_sq);
    }
    const float sk = hix2_kir::wave_sum_f32(k_sq);
    const float sq = hix2_kir::wave_sum_f32(q_sq);
    const float sv = hix2_kir::wave_sum_f32(v_sq);
    if (lane == 0u) { s_red[wave][0] = sk; s_red[wave][1] = sq; s_red[wave][2] = sv; }
    __syncthreads();
    if (tid == 0u) {
        float tk = 0.0f, tq = 0.0f, tv = 0.0f;
        #pragma unroll
        for (uint32_t w = 0u; w < 8u; ++w) { tk += s_red[w][0]; tq += s_red[w][1]; tv += s_red[w][2]; }
        const float inv_d = 1.0f / static_cast<float>(a.dim);
        s_kr = rsqrtf(tk * inv_d + a.eps);
        s_qr = rsqrtf(tq * inv_d + a.eps);
        s_vr = rsqrtf(tv * inv_d + a.eps);
    }
    __syncthreads();

    const float kr = s_kr, qr = s_qr, vr = s_vr;
    float dot = 0.0f;
    for (uint32_t d = tid; d < a.dim; d += 256u) {
        const float kn = hix2_kir::f16_bits_to_f32(key[d]) * kr * hix2_bf16_bits2f(k_w[d]);
        const float qn = hix2_kir::f16_bits_to_f32(hidden[d]) * qr * hix2_bf16_bits2f(q_w[d]);
        dot = fmaf(kn, qn, dot);
    }
    const float sd = hix2_kir::wave_sum_f32(dot);
    if (lane == 0u) s_red[wave][0] = sd;
    __syncthreads();
    if (tid == 0u) {
        float td = 0.0f;
        #pragma unroll
        for (uint32_t w = 0u; w < 8u; ++w) td += s_red[w][0];
        const float dnorm = td * rsqrtf(static_cast<float>(a.dim));
        const float mag = sqrtf(fmaxf(fabsf(dnorm), 1.0e-6f));
        const float ssq = (dnorm > 0.0f) ? mag : ((dnorm < 0.0f) ? -mag : 0.0f);
        s_gate = hix2_kir::sigmoid_f32(ssq);
    }
    __syncthreads();

    const float gate = s_gate;
    for (uint32_t d = tid; d < a.dim; d += 256u) {
        const float hv = hix2_kir::f16_bits_to_f32(hidden[d]);
        const float sig = hix2_bf16_bits2f(pre_g[d]) * hix2_kir::f16_bits_to_f32(val[d]) * vr;
        const float upd = (gate + hix2_bf16_bits2f(hc_sc[d])) * sig;
        out[d] = hix2_kir::f32_to_f16_bits_rn(hv + upd);
    }
}

// Contiguous uint4 GTT->VRAM multicast broadcast for disk-gathered Engram rows/hashes.
// Reads `dim` uint4 vectors (16B each) ONCE from host_pinned `rows_va` and writes to up to
// 4 peer-mapped VRAM buffers (`out_va`, `proj_va`, `hidden_va`, `norm_w_va`; 0 = skip).
// Grid: (min(256, (n_vec16 + 255) / 256), 1, 1), Block: (256, 1, 1)
extern "C" __global__ __launch_bounds__(256)
void hix2_hy41_engram_bcast4_u4(Hix2Hy41EngramArgs a) {
    const uint32_t n = a.dim;
    G_CPTR(uint4) src = reinterpret_cast<G_CPTR(uint4)>(a.rows_va);
    G_PTR(uint4) d0 = reinterpret_cast<G_PTR(uint4)>(a.out_va);
    G_PTR(uint4) d1 = reinterpret_cast<G_PTR(uint4)>(a.proj_va);
    G_PTR(uint4) d2 = reinterpret_cast<G_PTR(uint4)>(a.hidden_va);
    G_PTR(uint4) d3 = reinterpret_cast<G_PTR(uint4)>(a.norm_w_va);
    const uint32_t stride = static_cast<uint32_t>(gridDim.x) * 256u;
    for (uint32_t i = static_cast<uint32_t>(blockIdx.x) * 256u + static_cast<uint32_t>(threadIdx.x);
         i < n;
         i += stride) {
        const uint4 v = src[i];
        if (d0 != nullptr) d0[i] = v;
        if (d1 != nullptr) d1[i] = v;
        if (d2 != nullptr) d2[i] = v;
        if (d3 != nullptr) d3[i] = v;
    }
}
