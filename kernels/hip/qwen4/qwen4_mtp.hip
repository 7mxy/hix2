#include "hix2_common.h"
#include "hix2_hi2_v5.h"
#include "hix2_kir_q4_lm.h"
#include "hix2_kir_w8.h"
#include "qwen4/hix2_qwen4_abi.h"

namespace {

typedef uint32_t mtp_u32x2 __attribute__((ext_vector_type(2)));

template <bool IsW8>
__device__ __forceinline__ void mtp_moe_gate_up_swiglu_impl(
    uint32_t m_tokens,
    uint32_t top_k,
    uint32_t hidden_size,
    uint32_t inter_size,
    uint64_t x_va,
    uint64_t w13_va,
    uint64_t w13_scale_va,
    uint64_t router_ids_va,
    uint64_t out_va) {
    const uint32_t pair = static_cast<uint32_t>(blockIdx.y);
    const uint32_t total_pairs = m_tokens * top_k;
    if (pair >= total_pairs) return;

    const uint32_t tid = static_cast<uint32_t>(threadIdx.x);
    const uint32_t wave = tid >> 5;
    const uint32_t lane = tid & 31u;
    const uint32_t row = hix2_readfirst_u32(static_cast<uint32_t>(blockIdx.x) * 2u + wave);
    if (row >= inter_size) return;

    const uint32_t tok = pair / top_k;
    const uint32_t eid = hix2_readfirst_u32(reinterpret_cast<G_CPTR(uint32_t)>(router_ids_va)[pair]);
    const uint64_t H = hidden_size;
    const uint64_t inter = inter_size;
    G_CPTR(uint16_t) x_row = reinterpret_cast<G_CPTR(uint16_t)>(x_va) + static_cast<uint64_t>(tok) * H;
    const uint64_t exp_base = static_cast<uint64_t>(eid) * (2ull * inter) * H;
    constexpr uint64_t kElemBytes = IsW8 ? 1ull : 2ull;
    const uint64_t wg_va = w13_va + (exp_base + static_cast<uint64_t>(row) * H) * kElemBytes;
    const uint64_t wu_va = w13_va + (exp_base + static_cast<uint64_t>(inter + row) * H) * kElemBytes;

    float acc_g = 0.0f;
    float acc_u = 0.0f;
    constexpr uint32_t kAlignMask = IsW8 ? 15u : 7u;
    if ((hidden_size & kAlignMask) == 0u &&
        ((reinterpret_cast<uint64_t>(x_row) | wg_va | wu_va) & 15ull) == 0ull) {
        G_CPTR(uint4) x4 = reinterpret_cast<G_CPTR(uint4)>(x_row);
        G_CPTR(uint4) wg4 = reinterpret_cast<G_CPTR(uint4)>(wg_va);
        G_CPTR(uint4) wu4 = reinterpret_cast<G_CPTR(uint4)>(wu_va);
        if constexpr (IsW8) {
            const uint32_t n_v4_w = hidden_size >> 4;
            uint32_t kw = lane;
            for (; kw + 32u < n_v4_w; kw += 64u) {
                const uint4 gv0 = hix2_kir_w8::load_u4_slc(wg4 + kw);
                const uint4 uv0 = hix2_kir_w8::load_u4_slc(wu4 + kw);
                const uint4 xa0 = x4[kw * 2u + 0u];
                const uint4 xb0 = x4[kw * 2u + 1u];
                acc_g = hix2_kir_w8::dot_w8_u4_x2(gv0, xa0, xb0, acc_g);
                acc_u = hix2_kir_w8::dot_w8_u4_x2(uv0, xa0, xb0, acc_u);
                __builtin_amdgcn_sched_barrier(0);
                const uint4 gv1 = hix2_kir_w8::load_u4_slc(wg4 + kw + 32u);
                const uint4 uv1 = hix2_kir_w8::load_u4_slc(wu4 + kw + 32u);
                const uint4 xa1 = x4[(kw + 32u) * 2u + 0u];
                const uint4 xb1 = x4[(kw + 32u) * 2u + 1u];
                acc_g = hix2_kir_w8::dot_w8_u4_x2(gv1, xa1, xb1, acc_g);
                acc_u = hix2_kir_w8::dot_w8_u4_x2(uv1, xa1, xb1, acc_u);
            }
            for (; kw < n_v4_w; kw += 32u) {
                const uint4 xa = x4[kw * 2u + 0u];
                const uint4 xb = x4[kw * 2u + 1u];
                const uint4 gv = hix2_kir_w8::load_u4_slc(wg4 + kw);
                const uint4 uv = hix2_kir_w8::load_u4_slc(wu4 + kw);
                acc_g = hix2_kir_w8::dot_w8_u4_x2(gv, xa, xb, acc_g);
                acc_u = hix2_kir_w8::dot_w8_u4_x2(uv, xa, xb, acc_u);
            }
        } else {
            const uint32_t nv4 = hidden_size >> 3;
            for (uint32_t k = lane; k < nv4; k += 32u) {
                const uint4 xv = x4[k];
                const uint4 gv = hix2_kir_w8::load_u4_slc(wg4 + k);
                const uint4 uv = hix2_kir_w8::load_u4_slc(wu4 + k);
                acc_g = hix2_kir_w8::dot_f16_u4(gv, xv, acc_g);
                acc_u = hix2_kir_w8::dot_f16_u4(uv, xv, acc_u);
            }
        }
    } else {
        if constexpr (IsW8) {
            G_CPTR(uint8_t) wg_u8 = reinterpret_cast<G_CPTR(uint8_t)>(wg_va);
            G_CPTR(uint8_t) wu_u8 = reinterpret_cast<G_CPTR(uint8_t)>(wu_va);
            for (uint32_t k = lane; k < hidden_size; k += 32u) {
                const float xv = hix2_h_bits2f(x_row[k]);
                acc_g += xv * static_cast<float>(static_cast<int32_t>(wg_u8[k]) - 128);
                acc_u += xv * static_cast<float>(static_cast<int32_t>(wu_u8[k]) - 128);
            }
        } else {
            G_CPTR(uint16_t) wg_f16 = reinterpret_cast<G_CPTR(uint16_t)>(wg_va);
            G_CPTR(uint16_t) wu_f16 = reinterpret_cast<G_CPTR(uint16_t)>(wu_va);
            for (uint32_t k = lane; k < hidden_size; k += 32u) {
                const float xv = hix2_h_bits2f(x_row[k]);
                acc_g += xv * hix2_h_bits2f(wg_f16[k]);
                acc_u += xv * hix2_h_bits2f(wu_f16[k]);
            }
        }
    }

    hix2_wave_sum2_f32(acc_g, acc_u);
    if (lane == 0u) {
        float sc_g = 1.0f;
        float sc_u = 1.0f;
        if constexpr (IsW8) {
            G_CPTR(float) sc_base = reinterpret_cast<G_CPTR(float)>(w13_scale_va) + static_cast<uint64_t>(eid) * (2ull * inter);
            sc_g = sc_base[row];
            sc_u = sc_base[inter + row];
        }
        const float g = IsW8 ? (acc_g * sc_g) : acc_g;
        const float u = IsW8 ? (acc_u * sc_u) : acc_u;
        reinterpret_cast<G_PTR(uint16_t)>(out_va)[static_cast<uint64_t>(pair) * inter + row] =
            hix2_f2h_bits(hix2_kir_w8::silu_f32(g) * u);
    }
}

template <bool IsW8>
__device__ __forceinline__ void mtp_moe_down_impl(
    uint32_t m_tokens,
    uint32_t top_k,
    uint32_t hidden_size,
    uint32_t inter_size,
    uint64_t x_va,
    uint64_t w2_va,
    uint64_t w2_scale_va,
    uint64_t router_ids_va,
    uint64_t out_va) {
    const uint32_t pair = static_cast<uint32_t>(blockIdx.y);
    const uint32_t total_pairs = m_tokens * top_k;
    if (pair >= total_pairs) return;

    const uint32_t tid = static_cast<uint32_t>(threadIdx.x);
    const uint32_t wave = tid >> 5;
    const uint32_t lane = tid & 31u;
    const uint32_t row = static_cast<uint32_t>(blockIdx.x) * 2u + wave;
    if (row >= hidden_size) return;

    const uint32_t eid = reinterpret_cast<G_CPTR(uint32_t)>(router_ids_va)[pair];
    const uint64_t H = hidden_size;
    const uint64_t inter = inter_size;
    G_CPTR(uint16_t) x_row = reinterpret_cast<G_CPTR(uint16_t)>(x_va) + static_cast<uint64_t>(pair) * inter;
    constexpr uint64_t kElemBytes = IsW8 ? 1ull : 2ull;
    const uint64_t w_row_va = w2_va + ((static_cast<uint64_t>(eid) * H + row) * inter) * kElemBytes;
    const float sc = IsW8
        ? reinterpret_cast<G_CPTR(float)>(w2_scale_va)[static_cast<uint64_t>(eid) * H + row]
        : 1.0f;

    float acc = 0.0f;
    constexpr uint32_t kAlignMask = IsW8 ? 15u : 7u;
    if ((inter_size & kAlignMask) == 0u &&
        ((reinterpret_cast<uint64_t>(x_row) | w_row_va) & 15ull) == 0ull) {
        G_CPTR(uint4) x4 = reinterpret_cast<G_CPTR(uint4)>(x_row);
        G_CPTR(uint4) w4 = reinterpret_cast<G_CPTR(uint4)>(w_row_va);
        if constexpr (IsW8) {
            const uint32_t n_v4_w = inter_size >> 4;
            for (uint32_t kw = lane; kw < n_v4_w; kw += 32u) {
                acc = hix2_kir_w8::dot_w8_u4_x2(
                    hix2_kir_w8::load_u4_slc(w4 + kw), x4[kw * 2u + 0u], x4[kw * 2u + 1u], acc);
            }
        } else {
            const uint32_t nv4 = inter_size >> 3;
            for (uint32_t k = lane; k < nv4; k += 32u) {
                acc = hix2_kir_w8::dot_f16_u4(hix2_kir_w8::load_u4_slc(w4 + k), x4[k], acc);
            }
        }
    } else {
        for (uint32_t k = lane; k < inter_size; k += 32u) {
            if constexpr (IsW8) {
                G_CPTR(uint8_t) w_u8 = reinterpret_cast<G_CPTR(uint8_t)>(w_row_va);
                acc += hix2_h_bits2f(x_row[k]) * static_cast<float>(static_cast<int32_t>(w_u8[k]) - 128);
            } else {
                G_CPTR(uint16_t) w_f16 = reinterpret_cast<G_CPTR(uint16_t)>(w_row_va);
                acc += hix2_h_bits2f(x_row[k]) * hix2_h_bits2f(w_f16[k]);
            }
        }
    }

    acc = hix2_wave_sum_f32(acc);
    if constexpr (IsW8) acc *= sc;
    if (lane == 0u) {
        reinterpret_cast<G_PTR(uint16_t)>(out_va)[static_cast<uint64_t>(pair) * H + row] = hix2_f2h_bits(acc);
    }
}

}  // namespace

// Full-dimension GemmaRMSNorm: y = (x / rms(x)) * (1 + w) over `dim` elements per token.
// Grid: (m_tokens, 1, 1), Block: (256, 1, 1).
extern "C" __global__ __launch_bounds__(256)
void hix2_qwen4_mtp_gemma_rmsnorm_f16(Hix2Qwen4MtpGemmaNormArgs args) {
    const uint32_t t = static_cast<uint32_t>(blockIdx.x);
    if (t >= args.m_tokens || args.dim == 0u) return;

    const uint32_t tid = static_cast<uint32_t>(threadIdx.x);
    const uint32_t wave = tid >> 5;
    const uint32_t lane = tid & 31u;
    const uint32_t dim = args.dim;

    G_CPTR(uint16_t) x_row = reinterpret_cast<G_CPTR(uint16_t)>(args.x_va) + static_cast<uint64_t>(t) * dim;
    G_CPTR(uint16_t) w_ptr = reinterpret_cast<G_CPTR(uint16_t)>(args.weight_va);
    G_PTR(uint16_t) out_row = reinterpret_cast<G_PTR(uint16_t)>(args.out_va) + static_cast<uint64_t>(t) * dim;

    const bool vec_ok = ((dim & 7u) == 0u) &&
        (((reinterpret_cast<uint64_t>(x_row) | reinterpret_cast<uint64_t>(w_ptr) | reinterpret_cast<uint64_t>(out_row)) & 15ull) == 0ull);

    float ss = 0.0f;
    if (vec_ok) {
        G_CPTR(uint4) x4 = reinterpret_cast<G_CPTR(uint4)>(x_row);
        const uint32_t nv4 = dim >> 3;
        for (uint32_t i = tid; i < nv4; i += 256u) {
            const uint4 xv = x4[i];
            const uint32_t xw[4] = { xv.x, xv.y, xv.z, xv.w };
            #pragma unroll
            for (int p = 0; p < 4; ++p) {
                float a, b;
                hix2_unpack_h2_word(xw[p], a, b);
                ss += a * a + b * b;
            }
        }
    } else {
        for (uint32_t i = tid; i < dim; i += 256u) {
            const float x = hix2_h_bits2f(x_row[i]);
            ss += x * x;
        }
    }

    const float w_ss = hix2_wave_sum_f32(ss);
    __shared__ float s_red[8];
    if (lane == 0u) s_red[wave] = w_ss;
    __syncthreads();

    float tot_ss = (tid < 8u) ? s_red[tid] : 0.0f;
    if (wave == 0u) {
        tot_ss = hix2_wave_sum_f32(tot_ss);
        if (lane == 0u) s_red[0] = rsqrtf(tot_ss / static_cast<float>(dim) + args.eps);
    }
    __syncthreads();
    const float inv_rms = s_red[0];

    if (vec_ok) {
        G_CPTR(uint4) x4 = reinterpret_cast<G_CPTR(uint4)>(x_row);
        G_CPTR(uint4) w4 = reinterpret_cast<G_CPTR(uint4)>(w_ptr);
        G_PTR(uint4) o4 = reinterpret_cast<G_PTR(uint4)>(out_row);
        const uint32_t nv4 = dim >> 3;
        for (uint32_t i = tid; i < nv4; i += 256u) {
            const uint4 xv = x4[i];
            const uint4 wv = w4[i];
            const uint32_t xw[4] = { xv.x, xv.y, xv.z, xv.w };
            const uint32_t ww[4] = { wv.x, wv.y, wv.z, wv.w };
            uint32_t ow[4];
            #pragma unroll
            for (int p = 0; p < 4; ++p) {
                float x0, x1, w0, w1;
                hix2_unpack_h2_word(xw[p], x0, x1);
                hix2_unpack_h2_word(ww[p], w0, w1);
                ow[p] = hix2_pack_h2_bits((x0 * inv_rms) * (1.0f + w0), (x1 * inv_rms) * (1.0f + w1));
            }
            o4[i] = uint4{ ow[0], ow[1], ow[2], ow[3] };
        }
    } else {
        for (uint32_t i = tid; i < dim; i += 256u) {
            const float x = hix2_h_bits2f(x_row[i]);
            const float w = hix2_h_bits2f(w_ptr[i]);
            out_row[i] = hix2_f2h_bits((x * inv_rms) * (1.0f + w));
        }
    }
}

// Combines fc_hidden([m_tokens, hc_count, H]) + broadcast(fc_embedding([m_tokens, H])).
// Grid: ((m_tokens * hc_count * H / 8 + 255) / 256, 1, 1) when aligned, else elementwise, Block: (256, 1, 1).
extern "C" __global__ __launch_bounds__(256)
void hix2_qwen4_mtp_broadcast_add_f16(Hix2Qwen4MtpBroadcastAddArgs args) {
    const uint32_t H = args.hidden_size;
    const uint32_t HC = args.hc_count;
    if (H == 0u || HC == 0u || args.m_tokens == 0u) return;
    const uint64_t total = static_cast<uint64_t>(args.m_tokens) * HC * H;

    G_CPTR(uint16_t) hp = reinterpret_cast<G_CPTR(uint16_t)>(args.hidden_proj_va);
    G_CPTR(uint16_t) ep = reinterpret_cast<G_CPTR(uint16_t)>(args.embed_proj_va);
    G_PTR(uint16_t) out = reinterpret_cast<G_PTR(uint16_t)>(args.out_va);

    const uint64_t gid = static_cast<uint64_t>(blockIdx.x) * 256ull + threadIdx.x;
    const bool vec_ok = ((H & 7u) == 0u) &&
        (((args.hidden_proj_va | args.embed_proj_va | args.out_va) & 15ull) == 0ull);
    if (vec_ok) {
        const uint64_t total_v4 = total >> 3;
        if (gid >= total_v4) return;
        const uint32_t hv4 = H >> 3;
        const uint64_t stream_v4 = static_cast<uint64_t>(HC) * hv4;
        const uint64_t t = gid / stream_v4;
        const uint32_t rem = static_cast<uint32_t>(gid - t * stream_v4);
        const uint32_t col_v4 = rem % hv4;
        const uint4 hv = reinterpret_cast<G_CPTR(uint4)>(hp)[gid];
        const uint4 ev = reinterpret_cast<G_CPTR(uint4)>(ep)[t * hv4 + col_v4];
        const uint32_t hw[4] = { hv.x, hv.y, hv.z, hv.w };
        const uint32_t ew[4] = { ev.x, ev.y, ev.z, ev.w };
        uint32_t ow[4];
        #pragma unroll
        for (int p = 0; p < 4; ++p) {
            float a0, a1, b0, b1;
            hix2_unpack_h2_word(hw[p], a0, a1);
            hix2_unpack_h2_word(ew[p], b0, b1);
            ow[p] = hix2_pack_h2_bits(a0 + b0, a1 + b1);
        }
        reinterpret_cast<G_PTR(uint4)>(out)[gid] = make_uint4(ow[0], ow[1], ow[2], ow[3]);
        return;
    }

    if (gid >= total) return;
    const uint64_t stream_stride = static_cast<uint64_t>(HC) * H;
    const uint64_t t = gid / stream_stride;
    const uint32_t col = static_cast<uint32_t>(gid % H);
    out[gid] = hix2_f2h_bits(hix2_h_bits2f(hp[gid]) + hix2_h_bits2f(ep[t * H + col]));
}

// Elementwise FP16 SwiGLU: out[i] = silu(gate[i]) * up[i].
// Grid: ((n_elems / 4 + 255) / 256, 1, 1) when aligned, else elementwise, Block: (256, 1, 1).
extern "C" __global__ __launch_bounds__(256)
void hix2_qwen4_mtp_swiglu_f16(Hix2Qwen4MtpSwigluArgs args) {
    const uint32_t idx = static_cast<uint32_t>(blockIdx.x) * 256u + static_cast<uint32_t>(threadIdx.x);
    G_CPTR(uint16_t) g_ptr = reinterpret_cast<G_CPTR(uint16_t)>(args.gate_va);
    G_CPTR(uint16_t) u_ptr = reinterpret_cast<G_CPTR(uint16_t)>(args.up_va);
    G_PTR(uint16_t) out_ptr = reinterpret_cast<G_PTR(uint16_t)>(args.out_va);

    const bool vec_ok = ((args.n_elems & 3u) == 0u) &&
        (((args.gate_va | args.up_va | args.out_va) & 7ull) == 0ull);
    if (vec_ok) {
        const uint32_t n_v2 = args.n_elems >> 2;
        if (idx >= n_v2) return;
        const uint2 gv = reinterpret_cast<G_CPTR(uint2)>(g_ptr)[idx];
        const uint2 uv = reinterpret_cast<G_CPTR(uint2)>(u_ptr)[idx];
        float g0, g1, u0, u1;
        hix2_unpack_h2_word(gv.x, g0, g1);
        hix2_unpack_h2_word(uv.x, u0, u1);
        const uint32_t o0 = hix2_pack_h2_bits(hix2_kir_w8::silu_f32(g0) * u0, hix2_kir_w8::silu_f32(g1) * u1);
        hix2_unpack_h2_word(gv.y, g0, g1);
        hix2_unpack_h2_word(uv.y, u0, u1);
        const uint32_t o1 = hix2_pack_h2_bits(hix2_kir_w8::silu_f32(g0) * u0, hix2_kir_w8::silu_f32(g1) * u1);
        reinterpret_cast<G_PTR(uint2)>(out_ptr)[idx] = make_uint2(o0, o1);
        return;
    }

    if (idx >= args.n_elems) return;
    const float g = hix2_h_bits2f(g_ptr[idx]);
    const float u = hix2_h_bits2f(u_ptr[idx]);
    out_ptr[idx] = hix2_f2h_bits(hix2_kir_w8::silu_f32(g) * u);
}

// Wave32 FP16 MoE gate+up+SwiGLU for MTP layer-0 BF16->FP16 experts.
// w13 layout: [num_experts, 2 * inter_size, hidden_size] FP16.
// Grid: ((inter_size + 1) / 2, m_tokens * top_k, 1), Block: (64, 1, 1).
extern "C" __global__ __launch_bounds__(64)
void hix2_qwen4_mtp_moe_gate_up_swiglu_f16(Hix2Qwen4MtpMoeGateUpArgs args) {
    mtp_moe_gate_up_swiglu_impl<false>(
        args.m_tokens, args.top_k, args.hidden_size, args.inter_size,
        args.x_va, args.w13_va, 0ull, args.router_ids_va, args.out_va);
}

// Wave32 FP16 MoE down projection for MTP layer-0 BF16->FP16 experts.
// w2 layout: [num_experts, hidden_size, inter_size] FP16.
// Grid: ((hidden_size + 1) / 2, m_tokens * top_k, 1), Block: (64, 1, 1).
extern "C" __global__ __launch_bounds__(64)
void hix2_qwen4_mtp_moe_down_f16(Hix2Qwen4MtpMoeDownArgs args) {
    mtp_moe_down_impl<false>(
        args.m_tokens, args.top_k, args.hidden_size, args.inter_size,
        args.x_va, args.w2_va, 0ull, args.router_ids_va, args.out_va);
}

// W8A16 dense projection for MTP: weights u8 = int8 + 128, per-row f32 scale.
// Grid: ((n_rows + 3) / 4, (m_tokens + 3) / 4, 1), Block: (128, 1, 1).
extern "C" __global__ __launch_bounds__(128)
void hix2_qwen4_mtp_dense_w8a16(Hix2Qwen4MtpDenseW8Args args) {
    hix2_kir_w8::dense_w8_small_m<false>(
        args.m_tokens, args.n_rows, args.k_cols, args.x_va,
        args.w_u8_va, args.w_scale_va, 0ull, 0ull, args.out_va);
}

// Prefill tiled W8A16 dense projection for MTP (`m_tokens >= 32`): BM=64, BN=64, BK=32.
// Weights u8 = int8 + 128, per-row f32 scale. Block: (256, 1, 1) = 8 Wave32 waves.
// Grid: ((n_rows + 63) / 64, (m_tokens + 63) / 64, 1).
extern "C" __global__ __launch_bounds__(256)
void hix2_qwen4_mtp_dense_w8a16_prefill(Hix2Qwen4MtpDenseW8Args args) {
    const uint32_t n_base = static_cast<uint32_t>(blockIdx.x) * 64u;
    const uint32_t m_base = static_cast<uint32_t>(blockIdx.y) * 64u;
    if (m_base >= args.m_tokens || n_base >= args.n_rows || args.k_cols == 0u) return;

    const uint32_t M = args.m_tokens;
    const uint32_t N = args.n_rows;
    const uint32_t K = args.k_cols;

    const uint32_t tid = static_cast<uint32_t>(threadIdx.x);
    const uint32_t wave = tid >> 5;
    const uint32_t lane = tid & 31u;
    const uint32_t wm = wave >> 1;
    const uint32_t wn = wave & 1u;
    const uint32_t lm = lane >> 3;
    const uint32_t ln = lane & 7u;

    constexpr uint32_t LDS_STRIDE = 20u;
    __shared__ uint32_t s_x[64][LDS_STRIDE];
    __shared__ uint32_t s_w[64][LDS_STRIDE];
    __shared__ float s_scale[64];

    G_CPTR(float) w_scales = reinterpret_cast<G_CPTR(float)>(args.w_scale_va);
    if (tid < 64u) {
        const uint32_t gn = n_base + tid;
        s_scale[tid] = (gn < N) ? w_scales[gn] : 0.0f;
    }

    const bool vec_ok = ((K & 15u) == 0u) && (((args.x_va | args.w_u8_va) & 15ull) == 0ull);
    G_CPTR(uint16_t) x_ptr = reinterpret_cast<G_CPTR(uint16_t)>(args.x_va);
    G_CPTR(uint8_t) w_ptr = reinterpret_cast<G_CPTR(uint8_t)>(args.w_u8_va);
    G_PTR(uint16_t) out_ptr = reinterpret_cast<G_PTR(uint16_t)>(args.out_va);

    float acc[4][4] = {
        { 0.0f, 0.0f, 0.0f, 0.0f },
        { 0.0f, 0.0f, 0.0f, 0.0f },
        { 0.0f, 0.0f, 0.0f, 0.0f },
        { 0.0f, 0.0f, 0.0f, 0.0f },
    };

    const uint32_t ld_x_row = tid >> 2;
    const uint32_t ld_x_h2 = (tid & 3u) * 4u;
    const uint32_t ld_x_k = ld_x_h2 * 2u;

    const uint32_t ld_w_row = tid >> 1;
    const uint32_t ld_w_k16 = (tid & 1u) * 16u;
    const uint32_t ld_w_h2 = (tid & 1u) * 8u;

    #pragma nounroll
    for (uint32_t k_base = 0u; k_base < K; k_base += 32u) {
        const uint32_t gm_ld = m_base + ld_x_row;
        const uint32_t gk_x = k_base + ld_x_k;
        uint4 xv = make_uint4(0u, 0u, 0u, 0u);
        if (gm_ld < M && gk_x < K) {
            if (vec_ok && gk_x + 8u <= K) {
                xv = *reinterpret_cast<G_CPTR(uint4)>(x_ptr + static_cast<uint64_t>(gm_ld) * K + gk_x);
            } else {
                uint32_t tmp[4] = { 0u, 0u, 0u, 0u };
                G_CPTR(uint16_t) xr = x_ptr + static_cast<uint64_t>(gm_ld) * K + gk_x;
                #pragma unroll
                for (uint32_t p = 0u; p < 4u; ++p) {
                    const uint32_t k0 = gk_x + p * 2u;
                    const uint32_t k1 = k0 + 1u;
                    const uint32_t a = (k0 < K) ? static_cast<uint32_t>(xr[p * 2u + 0u]) : 0u;
                    const uint32_t b = (k1 < K) ? static_cast<uint32_t>(xr[p * 2u + 1u]) : 0u;
                    tmp[p] = a | (b << 16);
                }
                xv = make_uint4(tmp[0], tmp[1], tmp[2], tmp[3]);
            }
        }
        *reinterpret_cast<uint4*>(&s_x[ld_x_row][ld_x_h2]) = xv;

        if (tid < 128u) {
            const uint32_t gn_ld = n_base + ld_w_row;
            const uint32_t gk_w = k_base + ld_w_k16;
            uint4 d_lo = make_uint4(0u, 0u, 0u, 0u);
            uint4 d_hi = make_uint4(0u, 0u, 0u, 0u);
            if (gn_ld < N && gk_w < K) {
                if (vec_ok && gk_w + 16u <= K) {
                    const uint4 wv = hix2_kir_w8::load_u4_slc(
                        reinterpret_cast<G_CPTR(uint4)>(w_ptr + static_cast<uint64_t>(gn_ld) * K + gk_w));
                    uint32_t d[8];
                    hix2_kir_w8::dec_u8_u4_f16x8(wv, d);
                    d_lo = make_uint4(d[0], d[1], d[2], d[3]);
                    d_hi = make_uint4(d[4], d[5], d[6], d[7]);
                } else {
                    uint32_t tmp[8] = { 0u, 0u, 0u, 0u, 0u, 0u, 0u, 0u };
                    G_CPTR(uint8_t) wr = w_ptr + static_cast<uint64_t>(gn_ld) * K + gk_w;
                    #pragma unroll
                    for (uint32_t p = 0u; p < 8u; ++p) {
                        const uint32_t k0 = gk_w + p * 2u;
                        const uint32_t k1 = k0 + 1u;
                        const uint32_t a = (k0 < K)
                            ? static_cast<uint32_t>(hix2_f2h_bits(static_cast<float>(static_cast<int32_t>(wr[p * 2u + 0u]) - 128)))
                            : 0u;
                        const uint32_t b = (k1 < K)
                            ? static_cast<uint32_t>(hix2_f2h_bits(static_cast<float>(static_cast<int32_t>(wr[p * 2u + 1u]) - 128)))
                            : 0u;
                        tmp[p] = a | (b << 16);
                    }
                    d_lo = make_uint4(tmp[0], tmp[1], tmp[2], tmp[3]);
                    d_hi = make_uint4(tmp[4], tmp[5], tmp[6], tmp[7]);
                }
            }
            *reinterpret_cast<uint4*>(&s_w[ld_w_row][ld_w_h2 + 0u]) = d_lo;
            *reinterpret_cast<uint4*>(&s_w[ld_w_row][ld_w_h2 + 4u]) = d_hi;
        }

        __syncthreads();

        #pragma nounroll
        for (uint32_t kk = 0u; kk < 16u; kk += 2u) {
            uint2 x_frag[4];
            #pragma unroll
            for (uint32_t mi = 0u; mi < 4u; ++mi) {
                x_frag[mi] = *reinterpret_cast<const uint2*>(&s_x[wm * 16u + mi * 4u + lm][kk]);
            }
            #pragma unroll
            for (uint32_t ni = 0u; ni < 4u; ++ni) {
                const uint2 w_frag = *reinterpret_cast<const uint2*>(&s_w[wn * 32u + ni * 8u + ln][kk]);
                #pragma unroll
                for (uint32_t mi = 0u; mi < 4u; ++mi) {
                    acc[mi][ni] = hix2_dot2_u32(x_frag[mi].x, w_frag.x, acc[mi][ni]);
                    acc[mi][ni] = hix2_dot2_u32(x_frag[mi].y, w_frag.y, acc[mi][ni]);
                }
            }
        }

        if (k_base + 32u < K) __syncthreads();
    }

    #pragma unroll
    for (uint32_t ni = 0u; ni < 4u; ++ni) {
        const uint32_t ln_local = wn * 32u + ni * 8u + ln;
        const uint32_t gn = n_base + ln_local;
        if (gn < N) {
            const float sc = s_scale[ln_local];
            #pragma unroll
            for (uint32_t mi = 0u; mi < 4u; ++mi) {
                const uint32_t gm = m_base + wm * 16u + mi * 4u + lm;
                if (gm < M) {
                    out_ptr[static_cast<uint64_t>(gm) * N + gn] = hix2_f2h_bits(acc[mi][ni] * sc);
                }
            }
        }
    }
}

// Wave32 W8A16 MoE gate+up+SwiGLU for MTP layer-0 experts.
// Grid: ((inter_size + 1) / 2, m_tokens * top_k, 1), Block: (64, 1, 1).
extern "C" __global__ __launch_bounds__(64)
void hix2_qwen4_mtp_moe_gate_up_swiglu_w8a16(Hix2Qwen4MtpMoeGateUpW8Args args) {
    mtp_moe_gate_up_swiglu_impl<true>(
        args.m_tokens, args.top_k, args.hidden_size, args.inter_size,
        args.x_va, args.w13_u8_va, args.w13_scale_va, args.router_ids_va, args.out_va);
}

// Wave32 W8A16 MoE down projection for MTP layer-0 experts.
// Grid: ((hidden_size + 1) / 2, m_tokens * top_k, 1), Block: (64, 1, 1).
extern "C" __global__ __launch_bounds__(64)
void hix2_qwen4_mtp_moe_down_w8a16(Hix2Qwen4MtpMoeDownW8Args args) {
    mtp_moe_down_impl<true>(
        args.m_tokens, args.top_k, args.hidden_size, args.inter_size,
        args.x_va, args.w2_u8_va, args.w2_scale_va, args.router_ids_va, args.out_va);
}

// Draft-only Q4 shadow LM head + fused greedy argmax (zero logit buffer write/read).
// Implementation lives in hix2_kir_q4_lm.h (strict hix2-kir Wave32 path).
// Grid: (n_ctas, 1, 1), Block: (256, 1, 1).
extern "C" __global__ __launch_bounds__(256)
void hix2_qwen4_mtp_q4_lm_argmax_part(Hix2Qwen4MtpQ4LmArgmaxArgs args) {
    hix2_kir::q4_lm_argmax_part_impl<false>(args);
}

// H <= 8192 variant for DeepSeek-V4.1 FITQ 2.0 (H=7168, n_groups=56, 8 KiB s_x_u32).
// Grid: (n_ctas, 1, 1), Block: (256, 1, 1).
extern "C" __global__ __launch_bounds__(256)
void hix2_qwen4_mtp_q4_lm_argmax_part_h8k(Hix2Qwen4MtpQ4LmArgmaxArgs args) {
    hix2_kir::q4_lm_argmax_part_impl<true>(args);
}

// Fused int8 embedding dequant + GemmaRMSNorm: y = (rmsnorm(int8 * row_scale)) * (1 + norm_w).
// Grid: (m_tokens, 1, 1), Block: (256, 1, 1).
extern "C" __global__ __launch_bounds__(256)
void hix2_qwen4_mtp_embed_gemma_norm_f16(Hix2Qwen4MtpEmbedGemmaNormArgs args) {
    const uint32_t t = static_cast<uint32_t>(blockIdx.x);
    const uint32_t H = args.hidden_size;
    if (t >= args.m_tokens || H == 0u) return;

    const uint32_t tok = reinterpret_cast<G_CPTR(uint32_t)>(args.tok_ids_va)[t];
    if (tok >= args.vocab_size) return;

    const uint32_t tid = static_cast<uint32_t>(threadIdx.x);
    const uint32_t wave = tid >> 5;
    const uint32_t lane = tid & 31u;

    const float sc = hix2_h_bits2f(reinterpret_cast<G_CPTR(uint16_t)>(args.row_scale_va)[tok]);
    G_CPTR(int8_t) q_row = reinterpret_cast<G_CPTR(int8_t)>(args.row_i8_va) + static_cast<uint64_t>(tok) * H;
    G_CPTR(uint16_t) w_ptr = reinterpret_cast<G_CPTR(uint16_t)>(args.norm_w_va);
    G_PTR(uint16_t) out_row = reinterpret_cast<G_PTR(uint16_t)>(args.out_va) + static_cast<uint64_t>(t) * H;

    const bool vec_ok = ((H & 7u) == 0u) &&
        ((reinterpret_cast<uint64_t>(q_row) & 7ull) == 0ull) &&
        (((reinterpret_cast<uint64_t>(w_ptr) | reinterpret_cast<uint64_t>(out_row)) & 15ull) == 0ull);

    float ss = 0.0f;
    if (vec_ok) {
        G_CPTR(uint2) q2 = reinterpret_cast<G_CPTR(uint2)>(q_row);
        const uint32_t nv = H >> 3;
        for (uint32_t i = tid; i < nv; i += 256u) {
            const uint2 qv = q2[i];
            const uint32_t qw[2] = { qv.x, qv.y };
            #pragma unroll
            for (int w = 0; w < 2; ++w) {
                #pragma unroll
                for (int b = 0; b < 4; ++b) {
                    const int8_t qi = static_cast<int8_t>((qw[w] >> (b * 8)) & 0xFFu);
                    const float x = hix2_h_bits2f(hix2_f2h_bits(static_cast<float>(qi) * sc));
                    ss += x * x;
                }
            }
        }
    } else {
        for (uint32_t i = tid; i < H; i += 256u) {
            const float x = hix2_h_bits2f(hix2_f2h_bits(static_cast<float>(q_row[i]) * sc));
            ss += x * x;
        }
    }

    const float w_ss = hix2_wave_sum_f32(ss);
    __shared__ float s_red[8];
    if (lane == 0u) s_red[wave] = w_ss;
    __syncthreads();

    float tot_ss = (tid < 8u) ? s_red[tid] : 0.0f;
    if (wave == 0u) {
        tot_ss = hix2_wave_sum_f32(tot_ss);
        if (lane == 0u) s_red[0] = rsqrtf(tot_ss / static_cast<float>(H) + args.eps);
    }
    __syncthreads();
    const float inv_rms = s_red[0];

    if (vec_ok) {
        G_CPTR(uint2) q2 = reinterpret_cast<G_CPTR(uint2)>(q_row);
        G_CPTR(uint4) w4 = reinterpret_cast<G_CPTR(uint4)>(w_ptr);
        G_PTR(uint4) o4 = reinterpret_cast<G_PTR(uint4)>(out_row);
        const uint32_t nv = H >> 3;
        for (uint32_t i = tid; i < nv; i += 256u) {
            const uint2 qv = q2[i];
            const uint4 wv = w4[i];
            const uint32_t qw[2] = { qv.x, qv.y };
            const uint32_t ww[4] = { wv.x, wv.y, wv.z, wv.w };
            uint32_t ow[4];
            #pragma unroll
            for (int p = 0; p < 4; ++p) {
                const uint32_t qw_word = qw[p >> 1];
                const int shift0 = (p & 1) * 16;
                const int8_t q0 = static_cast<int8_t>((qw_word >> shift0) & 0xFFu);
                const int8_t q1 = static_cast<int8_t>((qw_word >> (shift0 + 8)) & 0xFFu);
                const float x0 = hix2_h_bits2f(hix2_f2h_bits(static_cast<float>(q0) * sc));
                const float x1 = hix2_h_bits2f(hix2_f2h_bits(static_cast<float>(q1) * sc));
                float w0, w1;
                hix2_unpack_h2_word(ww[p], w0, w1);
                ow[p] = hix2_pack_h2_bits((x0 * inv_rms) * (1.0f + w0), (x1 * inv_rms) * (1.0f + w1));
            }
            o4[i] = make_uint4(ow[0], ow[1], ow[2], ow[3]);
        }
    } else {
        for (uint32_t i = tid; i < H; i += 256u) {
            const float x = hix2_h_bits2f(hix2_f2h_bits(static_cast<float>(q_row[i]) * sc));
            const float w = hix2_h_bits2f(w_ptr[i]);
            out_row[i] = hix2_f2h_bits((x * inv_rms) * (1.0f + w));
        }
    }
}

// Fused shared-expert dense gate + up + SwiGLU (W8A16, small m < 32).
// Grid: ((n_rows + 3) / 4, (m_tokens + 3) / 4, 1), Block: (128, 1, 1).
extern "C" __global__ __launch_bounds__(128)
void hix2_qwen4_mtp_dense_gate_up_swiglu_w8a16(Hix2Qwen4MtpDenseGateUpSwigluW8Args args) {
    hix2_kir_w8::dense_w8_small_m<true>(
        args.m_tokens, args.n_rows, args.k_cols, args.x_va,
        args.w_gate_u8_va, args.w_gate_scale_va,
        args.w_up_u8_va, args.w_up_scale_va, args.out_va);
}
