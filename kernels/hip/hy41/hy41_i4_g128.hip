// HIX2-KIR: Hy4.1-Flash compressed-tensors pack-quantized INT4 group-128 (sym zp=8)
// LatentMoE (asymmetric SwiGLU clamp min(g,10)*clamp(u,-10,10)) & sigmoid top-16 router.
// 100% HIX2-KIR: Wave32, zero #ifdef HIX2_RDNA*, zero raw ISA, zero flat_load_/flat_store_.

#include "hix2_abi.h"
#include "hix2_common.h"
#include "hix2_kir_mall.h"
#include "hix2_kir_math.h"
#include "hix2_kir_mma.h"
#include "hix2_kir_reduce.h"

namespace {

// Unpack 8 LSB-first unsigned 4-bit nibbles from one int32, subtract zp=8 -> [-8..+7],
// dot against 8 FP16 activations via kir_dot2_f16.
__device__ __forceinline__ float hy41_i4_word_dot8(
    uint32_t word,
    G_CPTR(uint16_t) x_f16,
    uint32_t k_off) {
    const float w0 = static_cast<float>(static_cast<int32_t>((word >> 0) & 0xFu) - 8);
    const float w1 = static_cast<float>(static_cast<int32_t>((word >> 4) & 0xFu) - 8);
    const float w2 = static_cast<float>(static_cast<int32_t>((word >> 8) & 0xFu) - 8);
    const float w3 = static_cast<float>(static_cast<int32_t>((word >> 12) & 0xFu) - 8);
    const float w4 = static_cast<float>(static_cast<int32_t>((word >> 16) & 0xFu) - 8);
    const float w5 = static_cast<float>(static_cast<int32_t>((word >> 20) & 0xFu) - 8);
    const float w6 = static_cast<float>(static_cast<int32_t>((word >> 24) & 0xFu) - 8);
    const float w7 = static_cast<float>(static_cast<int32_t>((word >> 28) & 0xFu) - 8);

    const uint32_t x01 = static_cast<uint32_t>(x_f16[k_off + 0u]) | (static_cast<uint32_t>(x_f16[k_off + 1u]) << 16);
    const uint32_t x23 = static_cast<uint32_t>(x_f16[k_off + 2u]) | (static_cast<uint32_t>(x_f16[k_off + 3u]) << 16);
    const uint32_t x45 = static_cast<uint32_t>(x_f16[k_off + 4u]) | (static_cast<uint32_t>(x_f16[k_off + 5u]) << 16);
    const uint32_t x67 = static_cast<uint32_t>(x_f16[k_off + 6u]) | (static_cast<uint32_t>(x_f16[k_off + 7u]) << 16);

    float acc = 0.0f;
    acc = hix2_kir::kir_dot2_f16(hix2_kir::pack_h2_bits_rn(w0, w1), x01, acc);
    acc = hix2_kir::kir_dot2_f16(hix2_kir::pack_h2_bits_rn(w2, w3), x23, acc);
    acc = hix2_kir::kir_dot2_f16(hix2_kir::pack_h2_bits_rn(w4, w5), x45, acc);
    acc = hix2_kir::kir_dot2_f16(hix2_kir::pack_h2_bits_rn(w6, w7), x67, acc);
    return acc;
}

__device__ __forceinline__ float hy41_i4_g128_row_dot_wave(
    G_CPTR(uint32_t) w_packed_row,
    G_CPTR(uint16_t) w_scale_row,
    G_CPTR(uint16_t) x_f16_row,
    uint32_t k_in,
    uint32_t lane) {
    const uint32_t n_groups = (k_in + 127u) >> 7;
    const uint32_t n_words = (k_in + 7u) >> 3;
    float total = 0.0f;
    for (uint32_t g = 0u; g < n_groups; ++g) {
        const float sc = hix2_bf16_bits2f(w_scale_row[g]);
        const uint32_t w_base = g << 4;  // 16 uint32 words = 128 INT4 weights
        float g_acc = 0.0f;
        if (lane < 16u && (w_base + lane) < n_words) {
            const uint32_t word = hix2_kir::kir_load_u32_slc(w_packed_row + w_base + lane);
            g_acc = hy41_i4_word_dot8(word, x_f16_row, (w_base + lane) << 3);
        }
        total = fmaf(g_acc, sc, total);
    }
    return hix2_kir::wave_sum_f32(total);
}

}  // namespace

// Generic compressed-tensors INT4 g128 GEMV: out[m, n] = w[n, :] @ x[m, :]
// Grid: ((n_out + 3) / 4, m_tokens, 1), Block: (128, 1, 1)
extern "C" __global__ __launch_bounds__(128)
void hix2_hy41_i4_g128_gemv(Hix2Hy41I4G128Args a) {
    const uint32_t tid = static_cast<uint32_t>(threadIdx.x);
    const uint32_t wave = tid >> 5;
    const uint32_t lane = tid & 31u;
    const uint32_t n = static_cast<uint32_t>(blockIdx.x) * 4u + wave;
    const uint32_t m = static_cast<uint32_t>(blockIdx.y);
    if (n >= a.n_out || m >= a.m_tokens) return;

    const uint32_t n_words = (a.k_in + 7u) >> 3;
    const uint32_t n_groups = (a.k_in + 127u) >> 7;
    G_CPTR(uint32_t) w_row = reinterpret_cast<G_CPTR(uint32_t)>(a.w_packed_va) + static_cast<uint64_t>(n) * n_words;
    G_CPTR(uint16_t) sc_row = reinterpret_cast<G_CPTR(uint16_t)>(a.w_scale_bf16_va) + static_cast<uint64_t>(n) * n_groups;
    G_CPTR(uint16_t) x_row = reinterpret_cast<G_CPTR(uint16_t)>(a.x_va) + static_cast<uint64_t>(m) * a.k_in;

    const float val = hy41_i4_g128_row_dot_wave(w_row, sc_row, x_row, a.k_in, lane);
    if (lane == 0u) {
        G_PTR(uint16_t) out = reinterpret_cast<G_PTR(uint16_t)>(a.out_va);
        out[static_cast<uint64_t>(m) * a.n_out + n] = hix2_kir::f32_to_f16_bits_rn(val);
    }
}

// LatentMoE expert-indexed gate_up + asymmetric SwiGLU clamp (min(g,10)*clamp(u,-10,10)).
// `n_out` = moe_intermediate_size (1536); gate rows [0..n_out-1], up rows [n_out..2*n_out-1].
// Grid: ((n_out + 3) / 4, m_tokens * top_k, 1), Block: (128, 1, 1)
extern "C" __global__ __launch_bounds__(128)
void hix2_hy41_i4_g128_moe_gate_up_swiglu(Hix2Hy41I4G128Args a) {
    constexpr float kSwigluLimit = 10.0f;
    const uint32_t tid = static_cast<uint32_t>(threadIdx.x);
    const uint32_t wave = tid >> 5;
    const uint32_t lane = tid & 31u;
    const uint32_t n = static_cast<uint32_t>(blockIdx.x) * 4u + wave;
    const uint32_t slot = static_cast<uint32_t>(blockIdx.y);
    const uint32_t m = slot / a.top_k;
    if (n >= a.n_out || m >= a.m_tokens) return;

    const uint32_t exp_global = reinterpret_cast<G_CPTR(uint32_t)>(a.topk_idx_va)[slot];
    if (exp_global < a.ep_expert_start || exp_global >= a.ep_expert_start + a.ep_expert_count) {
        if (lane == 0u) {
            reinterpret_cast<G_PTR(uint16_t)>(a.out_va)[static_cast<uint64_t>(slot) * a.n_out + n] = 0u;
        }
        return;
    }
    const uint32_t e_local = exp_global - a.ep_expert_start;
    const uint32_t n_words = (a.k_in + 7u) >> 3;
    const uint32_t n_groups = (a.k_in + 127u) >> 7;
    const uint64_t gu_stride_w = static_cast<uint64_t>(2u * a.n_out) * n_words;
    const uint64_t gu_stride_s = static_cast<uint64_t>(2u * a.n_out) * n_groups;
    G_CPTR(uint32_t) w_e = reinterpret_cast<G_CPTR(uint32_t)>(a.w_packed_va) + static_cast<uint64_t>(e_local) * gu_stride_w;
    G_CPTR(uint16_t) s_e = reinterpret_cast<G_CPTR(uint16_t)>(a.w_scale_bf16_va) + static_cast<uint64_t>(e_local) * gu_stride_s;
    G_CPTR(uint16_t) x_row = reinterpret_cast<G_CPTR(uint16_t)>(a.x_va) + static_cast<uint64_t>(m) * a.k_in;

    const float g = hy41_i4_g128_row_dot_wave(w_e + static_cast<uint64_t>(n) * n_words, s_e + static_cast<uint64_t>(n) * n_groups, x_row, a.k_in, lane);
    const float u = hy41_i4_g128_row_dot_wave(w_e + static_cast<uint64_t>(n + a.n_out) * n_words, s_e + static_cast<uint64_t>(n + a.n_out) * n_groups, x_row, a.k_in, lane);
    if (lane == 0u) {
        const float gc = fminf(g, kSwigluLimit);
        const float uc = fminf(fmaxf(u, -kSwigluLimit), kSwigluLimit);
        const float y = hix2_kir::silu_f32(gc) * uc;
        reinterpret_cast<G_PTR(uint16_t)>(a.out_va)[static_cast<uint64_t>(slot) * a.n_out + n] = hix2_kir::f32_to_f16_bits_rn(y);
    }
}

// LatentMoE expert-indexed down_proj with weighted accumulation into FP32 out[m, n_out].
// Grid: ((n_out + 3) / 4, m_tokens, 1), Block: (128, 1, 1)
extern "C" __global__ __launch_bounds__(128)
void hix2_hy41_i4_g128_moe_down_accum(Hix2Hy41I4G128Args a) {
    const uint32_t tid = static_cast<uint32_t>(threadIdx.x);
    const uint32_t wave = tid >> 5;
    const uint32_t lane = tid & 31u;
    const uint32_t n = static_cast<uint32_t>(blockIdx.x) * 4u + wave;
    const uint32_t m = static_cast<uint32_t>(blockIdx.y);
    if (n >= a.n_out || m >= a.m_tokens) return;

    const uint32_t n_words = (a.k_in + 7u) >> 3;
    const uint32_t n_groups = (a.k_in + 127u) >> 7;
    const uint64_t e_stride_w = static_cast<uint64_t>(a.n_out) * n_words;
    const uint64_t e_stride_s = static_cast<uint64_t>(a.n_out) * n_groups;
    G_CPTR(uint32_t) w_base = reinterpret_cast<G_CPTR(uint32_t)>(a.w_packed_va);
    G_CPTR(uint16_t) s_base = reinterpret_cast<G_CPTR(uint16_t)>(a.w_scale_bf16_va);
    G_CPTR(uint16_t) x_base = reinterpret_cast<G_CPTR(uint16_t)>(a.x_va);
    G_CPTR(uint32_t) idx_base = reinterpret_cast<G_CPTR(uint32_t)>(a.topk_idx_va);
    G_CPTR(float) wt_base = reinterpret_cast<G_CPTR(float)>(a.topk_weight_va);

    float accum = 0.0f;
    for (uint32_t k = 0u; k < a.top_k; ++k) {
        const uint32_t slot = m * a.top_k + k;
        const uint32_t exp_global = idx_base[slot];
        if (exp_global < a.ep_expert_start || exp_global >= a.ep_expert_start + a.ep_expert_count) continue;
        const uint32_t e_local = exp_global - a.ep_expert_start;
        const float wt = wt_base[slot];
        const float val = hy41_i4_g128_row_dot_wave(
            w_base + static_cast<uint64_t>(e_local) * e_stride_w + static_cast<uint64_t>(n) * n_words,
            s_base + static_cast<uint64_t>(e_local) * e_stride_s + static_cast<uint64_t>(n) * n_groups,
            x_base + static_cast<uint64_t>(slot) * a.k_in,
            a.k_in,
            lane);
        accum = fmaf(val, wt, accum);
    }
    if (lane == 0u) {
        reinterpret_cast<G_PTR(float)>(a.out_va)[static_cast<uint64_t>(m) * a.n_out + n] = accum;
    }
}

// FP32 sigmoid router + e_score_correction_bias + top-16 selection (n_group=1).
// Grid: (m_tokens, 1, 1), Block: (256, 1, 1)
extern "C" __global__ __launch_bounds__(256)
void hix2_hy41_moe_router_topk16(Hix2Hy41MoeRouterArgs a) {
    const uint32_t m = static_cast<uint32_t>(blockIdx.x);
    if (m >= a.m_tokens) return;
    const uint32_t tid = static_cast<uint32_t>(threadIdx.x);
    const uint32_t wave = tid >> 5;
    const uint32_t lane = tid & 31u;
    const uint32_t n_exp = a.n_experts;

    __shared__ float s_scores[512];
    __shared__ float s_choice[512];
    __shared__ float s_max_v[8];
    __shared__ uint32_t s_max_i[8];

    G_CPTR(uint16_t) x_row = reinterpret_cast<G_CPTR(uint16_t)>(a.x_va) + static_cast<uint64_t>(m) * a.hidden;
    G_CPTR(uint16_t) w_all = reinterpret_cast<G_CPTR(uint16_t)>(a.w_bf16_va);
    G_CPTR(float) bias = reinterpret_cast<G_CPTR(float)>(a.bias_f32_va);

    // 8 waves cooperatively score up to 512 experts.
    for (uint32_t e = wave; e < n_exp; e += 8u) {
        G_CPTR(uint16_t) w_row = w_all + static_cast<uint64_t>(e) * a.hidden;
        float dot = 0.0f;
        for (uint32_t d = lane; d < a.hidden; d += 32u) {
            dot = fmaf(hix2_kir::f16_bits_to_f32(x_row[d]), hix2_bf16_bits2f(w_row[d]), dot);
        }
        dot = hix2_kir::wave_sum_f32(dot);
        if (lane == 0u && e < 512u) {
            const float sc = hix2_kir::sigmoid_f32(dot);
            s_scores[e] = sc;
            s_choice[e] = sc + bias[e];
        }
    }
    __syncthreads();

    G_PTR(uint32_t) out_idx = reinterpret_cast<G_PTR(uint32_t)>(a.out_idx_va) + static_cast<uint64_t>(m) * a.top_k;
    G_PTR(float) out_w = reinterpret_cast<G_PTR(float)>(a.out_w_va) + static_cast<uint64_t>(m) * a.top_k;

    float w_sum = 0.0f;
    for (uint32_t k = 0u; k < a.top_k; ++k) {
        float best_v = -3.402823466e+38f;
        uint32_t best_i = 0u;
        for (uint32_t e = tid; e < n_exp && e < 512u; e += 256u) {
            const float cv = s_choice[e];
            if (cv > best_v) {
                best_v = cv;
                best_i = e;
            }
        }
        // Wave argmax using exact compile-time masks via hix2_shfl_xor_f32/u32.
        float ov16 = hix2_shfl_xor_f32<16>(best_v); uint32_t oi16 = hix2_shfl_xor_u32<16>(best_i);
        if (ov16 > best_v || (ov16 == best_v && oi16 < best_i)) { best_v = ov16; best_i = oi16; }
        float ov8 = hix2_shfl_xor_f32<8>(best_v); uint32_t oi8 = hix2_shfl_xor_u32<8>(best_i);
        if (ov8 > best_v || (ov8 == best_v && oi8 < best_i)) { best_v = ov8; best_i = oi8; }
        float ov4 = hix2_shfl_xor_f32<4>(best_v); uint32_t oi4 = hix2_shfl_xor_u32<4>(best_i);
        if (ov4 > best_v || (ov4 == best_v && oi4 < best_i)) { best_v = ov4; best_i = oi4; }
        float ov2 = hix2_shfl_xor_f32<2>(best_v); uint32_t oi2 = hix2_shfl_xor_u32<2>(best_i);
        if (ov2 > best_v || (ov2 == best_v && oi2 < best_i)) { best_v = ov2; best_i = oi2; }
        float ov1 = hix2_shfl_xor_f32<1>(best_v); uint32_t oi1 = hix2_shfl_xor_u32<1>(best_i);
        if (ov1 > best_v || (ov1 == best_v && oi1 < best_i)) { best_v = ov1; best_i = oi1; }
        if (lane == 0u) { s_max_v[wave] = best_v; s_max_i[wave] = best_i; }
        __syncthreads();
        if (tid == 0u) {
            float gv = s_max_v[0];
            uint32_t gi = s_max_i[0];
            #pragma unroll
            for (uint32_t w = 1u; w < 8u; ++w) {
                if (s_max_v[w] > gv || (s_max_v[w] == gv && s_max_i[w] < gi)) {
                    gv = s_max_v[w];
                    gi = s_max_i[w];
                }
            }
            const float raw_sc = s_scores[gi];
            out_idx[k] = gi;
            out_w[k] = raw_sc;
            w_sum += raw_sc;
            s_choice[gi] = -3.402823466e+38f;
        }
        __syncthreads();
    }
    if (tid == 0u) {
        const float denom = (a.norm_topk != 0u) ? (w_sum + 1.0e-20f) : 1.0f;
        const float mult = a.scaling_factor / denom;
        for (uint32_t k = 0u; k < a.top_k; ++k) out_w[k] *= mult;
    }
}
