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
// dot against 8 FP16 activations via vectorized 16B load + kir_dot2_f16.
__device__ __forceinline__ float hy41_i4_word_dot8(
    uint32_t word,
    G_CPTR(uint16_t) x_f16,
    uint32_t k_off) {
    const hix2_kir::kir_u32x4 xv = *reinterpret_cast<G_CPTR(hix2_kir::kir_u32x4)>(x_f16 + k_off);
    const float w0 = static_cast<float>(static_cast<int32_t>((word >> 0) & 0xFu) - 8);
    const float w1 = static_cast<float>(static_cast<int32_t>((word >> 4) & 0xFu) - 8);
    const float w2 = static_cast<float>(static_cast<int32_t>((word >> 8) & 0xFu) - 8);
    const float w3 = static_cast<float>(static_cast<int32_t>((word >> 12) & 0xFu) - 8);
    const float w4 = static_cast<float>(static_cast<int32_t>((word >> 16) & 0xFu) - 8);
    const float w5 = static_cast<float>(static_cast<int32_t>((word >> 20) & 0xFu) - 8);
    const float w6 = static_cast<float>(static_cast<int32_t>((word >> 24) & 0xFu) - 8);
    const float w7 = static_cast<float>(static_cast<int32_t>((word >> 28) & 0xFu) - 8);

    float acc = 0.0f;
    acc = hix2_kir::kir_dot2_f16(hix2_kir::pack_h2_bits_rn(w0, w1), xv[0], acc);
    acc = hix2_kir::kir_dot2_f16(hix2_kir::pack_h2_bits_rn(w2, w3), xv[1], acc);
    acc = hix2_kir::kir_dot2_f16(hix2_kir::pack_h2_bits_rn(w4, w5), xv[2], acc);
    acc = hix2_kir::kir_dot2_f16(hix2_kir::pack_h2_bits_rn(w6, w7), xv[3], acc);
    return acc;
}

// 100% Wave32 utilization: lane 0..15 handles group g, lane 16..31 handles group g + 1.
__device__ __forceinline__ float hy41_i4_g128_row_dot_wave(
    G_CPTR(uint32_t) w_packed_row,
    G_CPTR(uint16_t) w_scale_row,
    G_CPTR(uint16_t) x_f16_row,
    uint32_t k_in,
    uint32_t lane) {
    const uint32_t n_groups = (k_in + 127u) >> 7;
    const uint32_t n_words = (k_in + 7u) >> 3;
    const uint32_t g_half = lane >> 4;   // 0 or 1
    const uint32_t w_in_g = lane & 15u;  // 0..15
    float total = 0.0f;
    for (uint32_t g0 = 0u; g0 < n_groups; g0 += 2u) {
        const uint32_t g = g0 + g_half;
        if (g < n_groups) {
            const uint32_t wi = (g << 4) + w_in_g;
            if (wi < n_words) {
                const float sc = hix2_bf16_bits2f(w_scale_row[g]);
                const uint32_t word = hix2_kir::kir_load_u32_slc(w_packed_row + wi);
                total = fmaf(hy41_i4_word_dot8(word, x_f16_row, wi << 3), sc, total);
            }
        }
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

// ---------- Wave 2: Grouped Active-Expert LatentMoE INT4 (TM=16, zero-bank-conflict LDS) ----------
// group_meta layout (at topk_weight_va for grouped kernels, out_va for group_local):
//   [0 .. E_local-1]             : uint32_t counts[e_local]
//   [E_local .. 2*E_local-1]     : uint32_t offsets[e_local]
//   [2*E_local .. 2*E_local+S-1] : uint32_t sorted_slot[pos]  (S = m_tokens * top_k)

// Build CSR expert buckets for local EP experts [ep_expert_start, ep_expert_start + ep_expert_count).
// Grid: (1, 1, 1), Block: (256, 1, 1)
extern "C" __global__ __launch_bounds__(256)
void hix2_hy41_moe_group_local(Hix2Hy41I4G128Args a) {
    const uint32_t tid = static_cast<uint32_t>(threadIdx.x);
    const uint32_t e_cnt = a.ep_expert_count;
    const uint32_t total_slots = a.m_tokens * a.top_k;
    if (e_cnt == 0u || e_cnt > 512u) return;

    __shared__ uint32_t s_cnt[512];
    __shared__ uint32_t s_off[512];
    __shared__ uint32_t s_cur[512];

    for (uint32_t e = tid; e < e_cnt; e += 256u) s_cnt[e] = 0u;
    __syncthreads();

    G_CPTR(uint32_t) idx = reinterpret_cast<G_CPTR(uint32_t)>(a.topk_idx_va);
    for (uint32_t slot = tid; slot < total_slots; slot += 256u) {
        const uint32_t eg = idx[slot];
        if (eg >= a.ep_expert_start && eg < a.ep_expert_start + e_cnt) {
            atomicAdd(&s_cnt[eg - a.ep_expert_start], 1u);
        }
    }
    __syncthreads();

    G_PTR(uint32_t) meta = reinterpret_cast<G_PTR(uint32_t)>(a.out_va);
    G_PTR(uint32_t) counts = meta;
    G_PTR(uint32_t) offsets = meta + e_cnt;
    G_PTR(uint32_t) sorted_slot = meta + 2u * e_cnt;

    if (tid == 0u) {
        uint32_t running = 0u;
        for (uint32_t e = 0u; e < e_cnt; ++e) {
            const uint32_t c = s_cnt[e];
            s_off[e] = running;
            s_cur[e] = running;
            counts[e] = c;
            offsets[e] = running;
            running += c;
        }
    }
    __syncthreads();

    for (uint32_t slot = tid; slot < total_slots; slot += 256u) {
        const uint32_t eg = idx[slot];
        if (eg >= a.ep_expert_start && eg < a.ep_expert_start + e_cnt) {
            const uint32_t pos = atomicAdd(&s_cur[eg - a.ep_expert_start], 1u);
            sorted_slot[pos] = slot;
        }
    }
}

namespace {

// Unpack 8 LSB-first unsigned INT4 nibbles (zp=8) into 4 packed fp16x2 words.
__device__ __forceinline__ void hy41_i4_unpack_h2x4(
    uint32_t word,
    uint32_t &w01,
    uint32_t &w23,
    uint32_t &w45,
    uint32_t &w67) {
    const float f0 = static_cast<float>(static_cast<int32_t>((word >> 0) & 0xFu) - 8);
    const float f1 = static_cast<float>(static_cast<int32_t>((word >> 4) & 0xFu) - 8);
    const float f2 = static_cast<float>(static_cast<int32_t>((word >> 8) & 0xFu) - 8);
    const float f3 = static_cast<float>(static_cast<int32_t>((word >> 12) & 0xFu) - 8);
    const float f4 = static_cast<float>(static_cast<int32_t>((word >> 16) & 0xFu) - 8);
    const float f5 = static_cast<float>(static_cast<int32_t>((word >> 20) & 0xFu) - 8);
    const float f6 = static_cast<float>(static_cast<int32_t>((word >> 24) & 0xFu) - 8);
    const float f7 = static_cast<float>(static_cast<int32_t>((word >> 28) & 0xFu) - 8);
    w01 = hix2_kir::pack_h2_bits_rn(f0, f1);
    w23 = hix2_kir::pack_h2_bits_rn(f2, f3);
    w45 = hix2_kir::pack_h2_bits_rn(f4, f5);
    w67 = hix2_kir::pack_h2_bits_rn(f6, f7);
}

// True 2D register-tiled grouped MoE INT4 dot2_f16 outer-product (TM=16 x BN=128, 4x4/thread, K_SUB=32).
// Zero wave_sum_f32! 4x fewer barriers, 4x less LDS traffic, full dot2_f16 throughput.
__device__ __forceinline__ void hy41_i4_g128_grouped_2d(
    G_CPTR(uint32_t) w_e,
    G_CPTR(uint16_t) s_e,
    uint32_t row_off,
    G_CPTR(uint16_t) x_base,
    uint32_t n_out,
    uint32_t k_in,
    uint32_t n0,
    uint32_t tn,
    uint32_t tid,
    const uint32_t s_tok[16],
    uint32_t s_x_h2[16][17],
    uint32_t s_w_h2[16][129],
    float out_acc[4][4]) {
    const uint32_t tm = tid >> 5;   // 0..3 (tokens tm*4..tm*4+3)
    const uint32_t tc = tid & 31u;  // 0..31 (cols n0 + tc*4..tc*4+3)
    const uint32_t n_words = (k_in + 7u) >> 3;
    const uint32_t n_groups = (k_in + 127u) >> 7;

    #pragma unroll
    for (uint32_t i = 0u; i < 4u; ++i) {
        #pragma unroll
        for (uint32_t j = 0u; j < 4u; ++j) out_acc[i][j] = 0.0f;
    }

    float sc_reg[4];
    #pragma unroll
    for (uint32_t g = 0u; g < n_groups; ++g) {
        #pragma unroll
        for (uint32_t j = 0u; j < 4u; ++j) {
            const uint32_t gn = n0 + tc * 4u + j;
            sc_reg[j] = (gn < n_out) ? hix2_bf16_bits2f(s_e[static_cast<uint64_t>(row_off + gn) * n_groups + g]) : 0.0f;
        }
        float g_acc[4][4];
        #pragma unroll
        for (uint32_t i = 0u; i < 4u; ++i) {
            #pragma unroll
            for (uint32_t j = 0u; j < 4u; ++j) g_acc[i][j] = 0.0f;
        }
        const uint32_t k_grp_base = g << 7;
        const uint32_t k_grp_end = (k_grp_base + 128u < k_in) ? (k_grp_base + 128u) : k_in;

        #pragma unroll
        for (uint32_t sub = 0u; sub < 4u; ++sub) {
            const uint32_t k_base = k_grp_base + (sub << 5);
            if (k_base >= k_grp_end) break;

            // Load X: tn x 16 h2 pairs across 128 threads.
            const uint32_t nx = tn << 4;
            for (uint32_t idx = tid; idx < nx; idx += 128u) {
                const uint32_t t = idx >> 4;
                const uint32_t kp = idx & 15u;
                const uint32_t k = k_base + (kp << 1);
                uint32_t xh2 = 0u;
                if (k < k_grp_end) {
                    G_CPTR(uint16_t) xr = x_base + static_cast<uint64_t>(s_tok[t]) * k_in;
                    const uint32_t lo = static_cast<uint32_t>(xr[k]);
                    const uint32_t hi = (k + 1u < k_grp_end) ? static_cast<uint32_t>(xr[k + 1u]) : 0u;
                    xh2 = lo | (hi << 16);
                }
                s_x_h2[kp][t] = xh2;
            }
            // Load W: 128 rows x 4 uint32 (32 INT4) -> 1 row per thread!
            const uint32_t gn_w = n0 + tid;
            if (gn_w < n_out) {
                G_CPTR(uint32_t) wr = w_e + static_cast<uint64_t>(row_off + gn_w) * n_words + (k_base >> 3);
                const hix2_kir::kir_u32x4 wv = hix2_kir::kir_load_u32x4_slc(reinterpret_cast<G_CPTR(hix2_kir::kir_u32x4)>(wr));
                #pragma unroll
                for (uint32_t ww = 0u; ww < 4u; ++ww) {
                    uint32_t a0, a1, a2, a3;
                    hy41_i4_unpack_h2x4(wv[ww], a0, a1, a2, a3);
                    s_w_h2[ww * 4u + 0u][tid] = a0;
                    s_w_h2[ww * 4u + 1u][tid] = a1;
                    s_w_h2[ww * 4u + 2u][tid] = a2;
                    s_w_h2[ww * 4u + 3u][tid] = a3;
                }
            }
            __syncthreads();

            if (tm * 4u < tn) {
                #pragma unroll
                for (uint32_t kp = 0u; kp < 16u; ++kp) {
                    const uint32_t x0 = s_x_h2[kp][tm * 4u + 0u];
                    const uint32_t x1 = s_x_h2[kp][tm * 4u + 1u];
                    const uint32_t x2 = s_x_h2[kp][tm * 4u + 2u];
                    const uint32_t x3 = s_x_h2[kp][tm * 4u + 3u];
                    const uint32_t w0 = s_w_h2[kp][tc * 4u + 0u];
                    const uint32_t w1 = s_w_h2[kp][tc * 4u + 1u];
                    const uint32_t w2 = s_w_h2[kp][tc * 4u + 2u];
                    const uint32_t w3 = s_w_h2[kp][tc * 4u + 3u];
                    g_acc[0][0] = hix2_kir::kir_dot2_f16(x0, w0, g_acc[0][0]); g_acc[0][1] = hix2_kir::kir_dot2_f16(x0, w1, g_acc[0][1]);
                    g_acc[0][2] = hix2_kir::kir_dot2_f16(x0, w2, g_acc[0][2]); g_acc[0][3] = hix2_kir::kir_dot2_f16(x0, w3, g_acc[0][3]);
                    g_acc[1][0] = hix2_kir::kir_dot2_f16(x1, w0, g_acc[1][0]); g_acc[1][1] = hix2_kir::kir_dot2_f16(x1, w1, g_acc[1][1]);
                    g_acc[1][2] = hix2_kir::kir_dot2_f16(x1, w2, g_acc[1][2]); g_acc[1][3] = hix2_kir::kir_dot2_f16(x1, w3, g_acc[1][3]);
                    g_acc[2][0] = hix2_kir::kir_dot2_f16(x2, w0, g_acc[2][0]); g_acc[2][1] = hix2_kir::kir_dot2_f16(x2, w1, g_acc[2][1]);
                    g_acc[2][2] = hix2_kir::kir_dot2_f16(x2, w2, g_acc[2][2]); g_acc[2][3] = hix2_kir::kir_dot2_f16(x2, w3, g_acc[2][3]);
                    g_acc[3][0] = hix2_kir::kir_dot2_f16(x3, w0, g_acc[3][0]); g_acc[3][1] = hix2_kir::kir_dot2_f16(x3, w1, g_acc[3][1]);
                    g_acc[3][2] = hix2_kir::kir_dot2_f16(x3, w2, g_acc[3][2]); g_acc[3][3] = hix2_kir::kir_dot2_f16(x3, w3, g_acc[3][3]);
                }
            }
            __syncthreads();
        }
        #pragma unroll
        for (uint32_t i = 0u; i < 4u; ++i) {
            #pragma unroll
            for (uint32_t j = 0u; j < 4u; ++j) out_acc[i][j] = fmaf(g_acc[i][j], sc_reg[j], out_acc[i][j]);
        }
    }
}

}  // namespace

// Grouped active-expert gate_up + asymmetric SwiGLU (min(g,10)*clamp(u,-10,10)), TM=16 x BN=128.
// Reads group_meta from topk_weight_va.
// Grid: ((n_out + 127) / 128, ep_expert_count, 1), Block: (128, 1, 1)
extern "C" __global__ __launch_bounds__(128)
void hix2_hy41_i4_g128_moe_gate_up_grouped(Hix2Hy41I4G128Args a) {
    constexpr float kSwigluLimit = 10.0f;
    const uint32_t e_local = static_cast<uint32_t>(blockIdx.y);
    if (e_local >= a.ep_expert_count) return;

    G_CPTR(uint32_t) meta = reinterpret_cast<G_CPTR(uint32_t)>(a.topk_weight_va);
    const uint32_t cnt = meta[e_local];
    if (cnt == 0u) return;
    const uint32_t off = meta[a.ep_expert_count + e_local];
    G_CPTR(uint32_t) sorted_slot = meta + 2u * a.ep_expert_count + off;

    const uint32_t tid = static_cast<uint32_t>(threadIdx.x);
    const uint32_t tm = tid >> 5;
    const uint32_t tc = tid & 31u;
    const uint32_t n0 = static_cast<uint32_t>(blockIdx.x) * 128u;
    const uint32_t n_words = (a.k_in + 7u) >> 3;
    const uint32_t n_groups = (a.k_in + 127u) >> 7;
    G_CPTR(uint32_t) w_e = reinterpret_cast<G_CPTR(uint32_t)>(a.w_packed_va) +
        static_cast<uint64_t>(e_local) * (2u * a.n_out) * n_words;
    G_CPTR(uint16_t) s_e = reinterpret_cast<G_CPTR(uint16_t)>(a.w_scale_bf16_va) +
        static_cast<uint64_t>(e_local) * (2u * a.n_out) * n_groups;
    G_CPTR(uint16_t) x_base = reinterpret_cast<G_CPTR(uint16_t)>(a.x_va);
    G_PTR(uint16_t) out = reinterpret_cast<G_PTR(uint16_t)>(a.out_va);

    __shared__ uint32_t s_slot[16];
    __shared__ uint32_t s_tok[16];
    __shared__ uint32_t s_x_h2[16][17];
    __shared__ uint32_t s_w_h2[16][129];
    __shared__ float s_g[16][129];

    for (uint32_t t0 = 0u; t0 < cnt; t0 += 16u) {
        const uint32_t tn = ((cnt - t0) < 16u) ? (cnt - t0) : 16u;
        if (tid < tn) {
            const uint32_t sl = sorted_slot[t0 + tid];
            s_slot[tid] = sl;
            s_tok[tid] = sl / a.top_k;
        }
        __syncthreads();

        float acc[4][4];
        hy41_i4_g128_grouped_2d(w_e, s_e, 0u, x_base, a.n_out, a.k_in, n0, tn, tid, s_tok, s_x_h2, s_w_h2, acc);
        #pragma unroll
        for (uint32_t i = 0u; i < 4u; ++i) {
            const uint32_t t = tm * 4u + i;
            if (t < tn) {
                #pragma unroll
                for (uint32_t j = 0u; j < 4u; ++j) s_g[t][tc * 4u + j] = acc[i][j];
            }
        }
        __syncthreads();

        hy41_i4_g128_grouped_2d(w_e, s_e, a.n_out, x_base, a.n_out, a.k_in, n0, tn, tid, s_tok, s_x_h2, s_w_h2, acc);
        #pragma unroll
        for (uint32_t i = 0u; i < 4u; ++i) {
            const uint32_t t = tm * 4u + i;
            if (t >= tn) continue;
            const uint64_t row_o = static_cast<uint64_t>(s_slot[t]) * a.n_out;
            #pragma unroll
            for (uint32_t j = 0u; j < 4u; ++j) {
                const uint32_t gn = n0 + tc * 4u + j;
                if (gn < a.n_out) {
                    const float gc = fminf(s_g[t][tc * 4u + j], kSwigluLimit);
                    const float uc = fminf(fmaxf(acc[i][j], -kSwigluLimit), kSwigluLimit);
                    out[row_o + gn] = hix2_kir::f32_to_f16_bits_rn(hix2_kir::silu_f32(gc) * uc);
                }
            }
        }
        __syncthreads();
    }
}

// Grouped active-expert down_proj writing FP32 per-slot output [m*top_k, n_out], TM=16 x BN=128.
// Preserves full FP32 precision into moe_down_reduce (matches moe_down_accum).
// Reads group_meta from topk_weight_va.
// Grid: ((n_out + 127) / 128, ep_expert_count, 1), Block: (128, 1, 1)
extern "C" __global__ __launch_bounds__(128)
void hix2_hy41_i4_g128_moe_down_grouped(Hix2Hy41I4G128Args a) {
    const uint32_t e_local = static_cast<uint32_t>(blockIdx.y);
    if (e_local >= a.ep_expert_count) return;

    G_CPTR(uint32_t) meta = reinterpret_cast<G_CPTR(uint32_t)>(a.topk_weight_va);
    const uint32_t cnt = meta[e_local];
    if (cnt == 0u) return;
    const uint32_t off = meta[a.ep_expert_count + e_local];
    G_CPTR(uint32_t) sorted_slot = meta + 2u * a.ep_expert_count + off;

    const uint32_t tid = static_cast<uint32_t>(threadIdx.x);
    const uint32_t tm = tid >> 5;
    const uint32_t tc = tid & 31u;
    const uint32_t n0 = static_cast<uint32_t>(blockIdx.x) * 128u;
    const uint32_t n_words = (a.k_in + 7u) >> 3;
    const uint32_t n_groups = (a.k_in + 127u) >> 7;
    G_CPTR(uint32_t) w_e = reinterpret_cast<G_CPTR(uint32_t)>(a.w_packed_va) +
        static_cast<uint64_t>(e_local) * a.n_out * n_words;
    G_CPTR(uint16_t) s_e = reinterpret_cast<G_CPTR(uint16_t)>(a.w_scale_bf16_va) +
        static_cast<uint64_t>(e_local) * a.n_out * n_groups;
    G_CPTR(uint16_t) x_base = reinterpret_cast<G_CPTR(uint16_t)>(a.x_va);
    G_PTR(float) out = reinterpret_cast<G_PTR(float)>(a.out_va);

    __shared__ uint32_t s_slot[16];
    __shared__ uint32_t s_x_h2[16][17];
    __shared__ uint32_t s_w_h2[16][129];

    for (uint32_t t0 = 0u; t0 < cnt; t0 += 16u) {
        const uint32_t tn = ((cnt - t0) < 16u) ? (cnt - t0) : 16u;
        if (tid < tn) s_slot[tid] = sorted_slot[t0 + tid];
        __syncthreads();

        float acc[4][4];
        hy41_i4_g128_grouped_2d(w_e, s_e, 0u, x_base, a.n_out, a.k_in, n0, tn, tid, s_slot, s_x_h2, s_w_h2, acc);
        #pragma unroll
        for (uint32_t i = 0u; i < 4u; ++i) {
            const uint32_t t = tm * 4u + i;
            if (t >= tn) continue;
            const uint64_t row_o = static_cast<uint64_t>(s_slot[t]) * a.n_out;
            #pragma unroll
            for (uint32_t j = 0u; j < 4u; ++j) {
                const uint32_t gn = n0 + tc * 4u + j;
                if (gn < a.n_out) out[row_o + gn] = acc[i][j];
            }
        }
        __syncthreads();
    }
}

// Deterministic ascending-k weighted reduction of local per-slot FP32 down outputs into FP32 [m, n_out].
// Grid: ((n_out + 255) / 256, m_tokens, 1), Block: (256, 1, 1)
extern "C" __global__ __launch_bounds__(256)
void hix2_hy41_i4_g128_moe_down_reduce(Hix2Hy41I4G128Args a) {
    const uint32_t n = static_cast<uint32_t>(blockIdx.x) * 256u + static_cast<uint32_t>(threadIdx.x);
    const uint32_t m = static_cast<uint32_t>(blockIdx.y);
    if (n >= a.n_out || m >= a.m_tokens) return;

    G_CPTR(float) x_slot = reinterpret_cast<G_CPTR(float)>(a.x_va);
    G_CPTR(uint32_t) idx = reinterpret_cast<G_CPTR(uint32_t)>(a.topk_idx_va);
    G_CPTR(float) wt = reinterpret_cast<G_CPTR(float)>(a.topk_weight_va);

    float accum = 0.0f;
    const uint32_t base_slot = m * a.top_k;
    for (uint32_t k = 0u; k < a.top_k; ++k) {
        const uint32_t slot = base_slot + k;
        const uint32_t eg = idx[slot];
        if (eg >= a.ep_expert_start && eg < a.ep_expert_start + a.ep_expert_count) {
            accum = fmaf(x_slot[static_cast<uint64_t>(slot) * a.n_out + n], wt[slot], accum);
        }
    }
    reinterpret_cast<G_PTR(float)>(a.out_va)[static_cast<uint64_t>(m) * a.n_out + n] = accum;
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

    // Fast 2-stage mode: when w_bf16_va == 0, x_va points to precomputed FP32 router logits
    // [m_tokens, n_experts] (computed by bf16_gemv/bf16_gemm across all CUs: 50x+ faster!).
    if (a.w_bf16_va == 0ull) {
        G_CPTR(float) logits_row = reinterpret_cast<G_CPTR(float)>(a.x_va) + static_cast<uint64_t>(m) * n_exp;
        for (uint32_t e = tid; e < n_exp && e < 512u; e += 256u) {
            const float sc = hix2_kir::sigmoid_f32(logits_row[e]);
            s_scores[e] = sc;
            s_choice[e] = sc + bias[e];
        }
    } else {
        // Legacy fused fallback: 8 waves cooperatively score up to 512 experts.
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
