// LFM block primitives shared by every LFM3-Omni stack (backbone, audio encoder,
// depthformer, vision tower, codec decoder). FP16 activations, FP32 accumulation.
#include "hix2_abi.h"
#include "hix2_common.h"
#include "hix2_kir_mma.h"
#include "hix2_kir_norm.h"
#include "hix2_wmma.h"
#include "hix2_dense_gemm.h"
#include "hix2_mega_sync.h"
#include "hix2_hi4_codec.h"
#include "hix2_kir_hi4.h"

// out[t,:] = embed[ids[t],:]      grid=(M), block=(256); hidden even.
extern "C" __global__ __launch_bounds__(256)
void hix2_lfm3_embed_gather_f16(Hix2Lfm3EmbedArgs a) {
    G_CPTR(uint32_t) __restrict__ ids = reinterpret_cast<G_CPTR(uint32_t)>(a.ids_va);
    const uint32_t id = ids[blockIdx.x];
    if ((a.hidden & 7u) == 0u && ((a.embed_va | a.out_va) & 15u) == 0u) {
        G_CPTR(uint4) __restrict__ src4 = reinterpret_cast<G_CPTR(uint4)>(a.embed_va);
        G_PTR(uint4) __restrict__ dst4 = reinterpret_cast<G_PTR(uint4)>(a.out_va);
        const uint32_t v4s = a.hidden >> 3;
        const uint64_t row = static_cast<uint64_t>(id) * v4s;
        const uint64_t o = static_cast<uint64_t>(blockIdx.x) * v4s;
        for (uint32_t i = threadIdx.x; i < v4s; i += 256u) dst4[o + i] = src4[row + i];
        return;
    }
    G_CPTR(uint32_t) __restrict__ src = reinterpret_cast<G_CPTR(uint32_t)>(a.embed_va);
    G_PTR(uint32_t) __restrict__ dst = reinterpret_cast<G_PTR(uint32_t)>(a.out_va);
    const uint32_t words = a.hidden / 2u;
    const uint64_t row = static_cast<uint64_t>(id) * words;
    const uint64_t o = static_cast<uint64_t>(blockIdx.x) * words;
    for (uint32_t i = threadIdx.x; i < words; i += 256u) dst[o + i] = src[row + i];
}

// out[t,:] = (resid ? resid[t,:] : 0) + rmsnorm(x[t,:]) * w      grid=(M), block=(256)
// resid may alias out (in-place residual add). Sandwich norms use resid != null.
extern "C" __global__ __launch_bounds__(256)
void hix2_lfm3_rmsnorm_f16(Hix2Lfm3RmsNormArgs a) {
    G_CPTR(uint16_t) x = reinterpret_cast<G_CPTR(uint16_t)>(a.x_va);
    G_CPTR(uint16_t) w = reinterpret_cast<G_CPTR(uint16_t)>(a.w_va);
    G_CPTR(uint16_t) resid = reinterpret_cast<G_CPTR(uint16_t)>(a.resid_va);
    G_PTR(uint16_t) out = reinterpret_cast<G_PTR(uint16_t)>(a.out_va);
    const uint32_t hidden = a.hidden;
    const float eps = a.eps;
    __shared__ float s_red[8];
    const uint64_t off = static_cast<uint64_t>(blockIdx.x) * hidden;

    if (hidden <= 2048u && (hidden & 7u) == 0u &&
        ((a.x_va | a.w_va | a.out_va | a.resid_va) & 15u) == 0u) {
        const G_CPTR(uint16_t) resid_row = (resid != nullptr) ? (resid + off) : static_cast<G_CPTR(uint16_t)>(nullptr);
        hix2_kir::kir_lfm3_rmsnorm_vec_256(x + off, w, resid_row, out + off, hidden, eps, threadIdx.x, s_red);
        return;
    }

    float sq = 0.0f;
    for (uint32_t h = threadIdx.x; h < hidden; h += 256u) {
        const float v = hix2_h_bits2f(x[off + h]);
        sq += v * v;
    }
    const float inv = rsqrtf(hix2_kir::kir_block_sum_256_f32(sq, s_red) / static_cast<float>(hidden) + eps);
    for (uint32_t h = threadIdx.x; h < hidden; h += 256u) {
        // HF Lfm RMSNorm: normalize in fp32, round to fp16, then scale by weight.
        float y = hix2_round_f16_f(hix2_h_bits2f(x[off + h]) * inv) * hix2_h_bits2f(w[h]);
        if (resid != nullptr) y = hix2_round_f16_f(y) + hix2_h_bits2f(resid[off + h]);
        out[off + h] = hix2_f2h_bits(y);
    }
}

// Fused sandwich boundary: resid += rmsnorm(x) * w_post; out_next = rmsnorm(resid) * w_next.
// Eliminates an AQL drain and hidden-state round-trip between post_norm and next op/ffn norm.
extern "C" __global__ __launch_bounds__(256)
void hix2_lfm3_post_add_rmsnorm_f16(Hix2Lfm3PostAddRmsNormArgs a) {
    G_CPTR(uint16_t) __restrict__ x = reinterpret_cast<G_CPTR(uint16_t)>(a.x_va);
    G_CPTR(uint16_t) __restrict__ wp = reinterpret_cast<G_CPTR(uint16_t)>(a.w_post_va);
    G_PTR(uint16_t) __restrict__ resid = reinterpret_cast<G_PTR(uint16_t)>(a.resid_va);
    G_CPTR(uint16_t) __restrict__ wn = reinterpret_cast<G_CPTR(uint16_t)>(a.w_next_va);
    G_PTR(uint16_t) __restrict__ out_next = reinterpret_cast<G_PTR(uint16_t)>(a.out_next_va);
    const uint32_t hidden = a.hidden;
    const float eps = a.eps;
    __shared__ float s_red[8];
    const uint64_t off = static_cast<uint64_t>(blockIdx.x) * hidden;

    if (hidden <= 2048u && (hidden & 7u) == 0u &&
        ((a.x_va | a.w_post_va | a.resid_va | a.w_next_va | a.out_next_va) & 15u) == 0u) {
        hix2_kir::kir_lfm3_post_add_rmsnorm_vec_256(
            x + off, wp, resid + off, resid + off, wn, out_next + off, nullptr, hidden, eps, threadIdx.x, s_red);
        return;
    }

    float sq1 = 0.0f;
    for (uint32_t h = threadIdx.x; h < hidden; h += 256u) {
        const float v = hix2_h_bits2f(x[off + h]);
        sq1 += v * v;
    }
    const float inv1 = rsqrtf(hix2_kir::kir_block_sum_256_f32(sq1, s_red) / static_cast<float>(hidden) + eps);
    float sq2 = 0.0f;
    for (uint32_t h = threadIdx.x; h < hidden; h += 256u) {
        const float y = hix2_round_f16_f(hix2_round_f16_f(hix2_h_bits2f(x[off + h]) * inv1) * hix2_h_bits2f(wp[h])) + hix2_h_bits2f(resid[off + h]);
        const uint16_t hb = hix2_f2h_bits(y);
        resid[off + h] = hb;
        const float hf = hix2_h_bits2f(hb);
        sq2 += hf * hf;
    }
    const float inv2 = rsqrtf(hix2_kir::kir_block_sum_256_f32(sq2, s_red) / static_cast<float>(hidden) + eps);
    for (uint32_t h = threadIdx.x; h < hidden; h += 256u) {
        const float n = hix2_round_f16_f(hix2_h_bits2f(resid[off + h]) * inv2) * hix2_h_bits2f(wn[h]);
        out_next[off + h] = hix2_f2h_bits(n);
    }
}

// out[i] = a[i] + b[i]            grid=(ceil(n/256)), block=(256)
extern "C" __global__ __launch_bounds__(256)
void hix2_lfm3_add_f16(Hix2Lfm3AddArgs a) {
    G_CPTR(uint16_t) __restrict__ pa = reinterpret_cast<G_CPTR(uint16_t)>(a.a_va);
    G_CPTR(uint16_t) __restrict__ pb = reinterpret_cast<G_CPTR(uint16_t)>(a.b_va);
    G_PTR(uint16_t) out = reinterpret_cast<G_PTR(uint16_t)>(a.out_va);
    const uint64_t i = static_cast<uint64_t>(blockIdx.x) * 256u + threadIdx.x;
    if (i >= a.n) return;
    out[i] = hix2_f2h_bits(hix2_h_bits2f(pa[i]) + hix2_h_bits2f(pb[i]));
}

// out[r,:] = LayerNorm(x[r,:]) * w + b (fp32 statistics)   grid=(rows), block=(256)
extern "C" __global__ __launch_bounds__(256)
void hix2_lfm3_layernorm_f16(Hix2Lfm3LayerNormArgs a) {
    G_CPTR(uint16_t) __restrict__ x = reinterpret_cast<G_CPTR(uint16_t)>(a.x_va);
    G_CPTR(uint16_t) __restrict__ w = reinterpret_cast<G_CPTR(uint16_t)>(a.w_va);
    G_CPTR(uint16_t) __restrict__ b = reinterpret_cast<G_CPTR(uint16_t)>(a.b_va);
    G_PTR(uint16_t) __restrict__ out = reinterpret_cast<G_PTR(uint16_t)>(a.out_va);
    const uint32_t width = a.width;
    __shared__ float s_red[8];
    const uint64_t off = static_cast<uint64_t>(blockIdx.x) * width;

    if (width <= 2048u && (width & 7u) == 0u &&
        ((a.x_va | a.w_va | a.b_va | a.out_va) & 15u) == 0u) {
        const uint32_t nv4 = width >> 3;
        const bool active = threadIdx.x < nv4;
        float xv[8];
        float sum = 0.0f;
        if (active) {
            const uint4 x4 = reinterpret_cast<G_CPTR(uint4)>(x + off)[threadIdx.x];
            const uint32_t words[4] = { x4.x, x4.y, x4.z, x4.w };
#pragma unroll
            for (int k = 0; k < 4; ++k) {
                hix2_unpack_h2_word(words[k], xv[2 * k], xv[2 * k + 1]);
                sum += xv[2 * k] + xv[2 * k + 1];
            }
        }
        const float inv_w = 1.0f / static_cast<float>(width);
        const float mean = hix2_kir::kir_block_sum_256_f32(sum, s_red) * inv_w;
        float sq = 0.0f;
        if (active) {
#pragma unroll
            for (int k = 0; k < 8; ++k) {
                const float d = xv[k] - mean;
                xv[k] = d;
                sq += d * d;
            }
        }
        const float inv = rsqrtf(hix2_kir::kir_block_sum_256_f32(sq, s_red) * inv_w + a.eps);
        if (active) {
            const uint4 w4 = reinterpret_cast<G_CPTR(uint4)>(w)[threadIdx.x];
            const uint4 b4 = reinterpret_cast<G_CPTR(uint4)>(b)[threadIdx.x];
            const uint32_t ww[4] = { w4.x, w4.y, w4.z, w4.w };
            const uint32_t bw[4] = { b4.x, b4.y, b4.z, b4.w };
            uint32_t ow[4];
#pragma unroll
            for (int k = 0; k < 4; ++k) {
                float w0, w1, b0, b1;
                hix2_unpack_h2_word(ww[k], w0, w1);
                hix2_unpack_h2_word(bw[k], b0, b1);
                ow[k] = hix2_pack_h2_rtz_bits(
                    xv[2 * k] * inv * w0 + b0,
                    xv[2 * k + 1] * inv * w1 + b1);
            }
            reinterpret_cast<G_PTR(uint4)>(out + off)[threadIdx.x] = make_uint4(ow[0], ow[1], ow[2], ow[3]);
        }
        return;
    }

    float sum = 0.0f;
    for (uint32_t h = threadIdx.x; h < width; h += 256u) sum += hix2_h_bits2f(x[off + h]);
    const float mean = hix2_kir::kir_block_sum_256_f32(sum, s_red) / static_cast<float>(width);
    float sq = 0.0f;
    for (uint32_t h = threadIdx.x; h < width; h += 256u) {
        const float d = hix2_h_bits2f(x[off + h]) - mean;
        sq += d * d;
    }
    const float inv = rsqrtf(hix2_kir::kir_block_sum_256_f32(sq, s_red) / static_cast<float>(width) + a.eps);
    for (uint32_t h = threadIdx.x; h < width; h += 256u) {
        out[off + h] = hix2_f2h_bits((hix2_h_bits2f(x[off + h]) - mean) * inv * hix2_h_bits2f(w[h]) + hix2_h_bits2f(b[h]));
    }
}

// out[i] = act(x[i] + bias[i % width])   grid=(ceil(n/256)), block=(256); act 0 = none, 1 = GELU (erf)
extern "C" __global__ __launch_bounds__(256)
void hix2_lfm3_bias_act_f16(Hix2Lfm3BiasActArgs a) {
    G_CPTR(uint16_t) __restrict__ x = reinterpret_cast<G_CPTR(uint16_t)>(a.x_va);
    G_CPTR(uint16_t) __restrict__ bias = reinterpret_cast<G_CPTR(uint16_t)>(a.bias_va);
    G_PTR(uint16_t) out = reinterpret_cast<G_PTR(uint16_t)>(a.out_va);
    const uint64_t i = static_cast<uint64_t>(blockIdx.x) * 256u + threadIdx.x;
    if (i >= a.n) return;
    const uint32_t col = (a.n <= 0xFFFFFFFFull)
        ? (static_cast<uint32_t>(i) % a.width)
        : static_cast<uint32_t>(i % a.width);
    float v = hix2_round_f16_f(hix2_h_bits2f(x[i]) + hix2_h_bits2f(bias[col]));
    if (a.act == 1u) v = 0.5f * v * (1.0f + erff(v * 0.70710678118654752f));
    else if (a.act == 2u) v = v / (1.0f + hw_exp2_f32(-v * HIX2_LOG2E));
    out[i] = hix2_f2h_bits(v);
}

// out[i] = silu(a[i]) * b[i]       grid=(ceil(n/256)), block=(256)
extern "C" __global__ __launch_bounds__(256)
void hix2_lfm3_swiglu_f16(Hix2Lfm3SwigluArgs a) {
    G_CPTR(uint16_t) __restrict__ pa = reinterpret_cast<G_CPTR(uint16_t)>(a.a_va);
    G_CPTR(uint16_t) __restrict__ b = reinterpret_cast<G_CPTR(uint16_t)>(a.b_va);
    G_PTR(uint16_t) __restrict__ out = reinterpret_cast<G_PTR(uint16_t)>(a.out_va);
    const uint64_t n = a.n;
    const uint64_t i = static_cast<uint64_t>(blockIdx.x) * 256u + threadIdx.x;
    if (i >= n) return;
    const float g = hix2_h_bits2f(pa[i]);
    out[i] = hix2_f2h_bits((g / (1.0f + hw_exp2_f32(-g * HIX2_LOG2E))) * hix2_h_bits2f(b[i]));
}

namespace {

template <uint32_t KSize>
__device__ __forceinline__ void lfm3_short_conv_run(
    G_CPTR(uint16_t) __restrict__ bcx,
    G_CPTR(uint16_t) __restrict__ w,
    G_PTR(uint16_t) state,
    G_PTR(uint16_t) __restrict__ out,
    uint32_t hidden, uint32_t m_tokens, uint32_t t0, uint32_t t1, uint32_t update_state, uint32_t c) {
    constexpr uint32_t kHist = KSize - 1u;
    const uint64_t row = 3ull * hidden;
    if (update_state == 2u) {
        if (m_tokens == 0u || t0 != 0u) return;
        const uint32_t keep = (m_tokens < kHist) ? (kHist - m_tokens) : 0u;
        uint16_t h_new[kHist];
#pragma unroll
        for (uint32_t k = 0u; k < kHist; ++k) {
            if (k < keep) {
                h_new[k] = state[static_cast<uint64_t>(c) * kHist + (k + m_tokens)];
            } else {
                const uint32_t src_t = m_tokens - (kHist - k);
                const uint64_t base = static_cast<uint64_t>(src_t) * row;
                const float bv = hix2_h_bits2f(bcx[base + c]);
                const float xv = hix2_h_bits2f(bcx[base + 2ull * hidden + c]);
                h_new[k] = hix2_f2h_bits(hix2_round_f16_f(bv * xv));
            }
        }
#pragma unroll
        for (uint32_t k = 0u; k < kHist; ++k) {
            state[static_cast<uint64_t>(c) * kHist + k] = h_new[k];
        }
        return;
    }
    float wk[KSize];
    float h[kHist];
#pragma unroll
    for (uint32_t k = 0; k < KSize; ++k) wk[k] = hix2_h_bits2f(w[static_cast<uint64_t>(c) * KSize + k]);
    if (t0 == 0u) {
#pragma unroll
        for (uint32_t k = 0; k < kHist; ++k) h[k] = hix2_h_bits2f(state[static_cast<uint64_t>(c) * kHist + k]);
    } else {
        // Prefill tile boundary (t0 >= 64 >= kHist): seed ring directly from preceding bcx tokens.
#pragma unroll
        for (uint32_t k = 0; k < kHist; ++k) {
            const uint64_t base = static_cast<uint64_t>(t0 - kHist + k) * row;
            const float bv = hix2_h_bits2f(bcx[base + c]);
            const float xv = hix2_h_bits2f(bcx[base + 2ull * hidden + c]);
            h[k] = hix2_round_f16_f(bv * xv);
        }
    }

    for (uint32_t t = t0; t < t1; ++t) {
        const uint64_t base = static_cast<uint64_t>(t) * row;
        const float bv = hix2_h_bits2f(bcx[base + c]);
        const float cv = hix2_h_bits2f(bcx[base + hidden + c]);
        const float xv = hix2_h_bits2f(bcx[base + 2ull * hidden + c]);
        const float u = hix2_round_f16_f(bv * xv);
        float acc = wk[kHist] * u;
#pragma unroll
        for (uint32_t k = 0; k < kHist; ++k) acc += wk[k] * h[k];
#pragma unroll
        for (uint32_t k = 0; k + 1u < kHist; ++k) h[k] = h[k + 1u];
        h[kHist - 1u] = u;
        out[static_cast<uint64_t>(t) * hidden + c] = hix2_f2h_bits(cv * hix2_round_f16_f(acc));
    }
    if (update_state != 0u && t1 == m_tokens) {
#pragma unroll
        for (uint32_t k = 0; k < kHist; ++k) state[static_cast<uint64_t>(c) * kHist + k] = hix2_f2h_bits(h[k]);
    }
}

} // namespace

// Gated short conv (LFM2 ShortConv core), kernel size K <= 8, one thread per channel:
//   bcx[t] = [B | C | x] (3H wide);  u = B*x;  y = C * sum_k w[c,k] * u[t-(K-1)+k]
// state is a per-sequence ring of the last K-1 values of u, laid out [H][K-1].
// grid=(ceil(H/128), tile_y), block=(128). When desc_va==0 && gridDim.y > 1, blockIdx.y tiles M in 64-token chunks.
extern "C" __global__ __launch_bounds__(128)
void hix2_lfm3_short_conv_f16(Hix2Lfm3ShortConvArgs a) {
    const bool bd = a.desc_va != 0u;
    const uint32_t sq = bd ? blockIdx.y : 0u;
    G_CPTR(uint16_t) __restrict__ bcx = reinterpret_cast<G_CPTR(uint16_t)>(a.bcx_va) + static_cast<uint64_t>(sq) * 3u * a.hidden;
    G_CPTR(uint16_t) __restrict__ w = reinterpret_cast<G_CPTR(uint16_t)>(a.w_va);
    G_PTR(uint16_t) state = reinterpret_cast<G_PTR(uint16_t)>(bd ? reinterpret_cast<G_CPTR(Hix2Lfm3SeqDesc)>(a.desc_va)[sq].conv_state[a.layer] : a.state_va);
    G_PTR(uint16_t) __restrict__ out = reinterpret_cast<G_PTR(uint16_t)>(a.out_va) + static_cast<uint64_t>(sq) * a.hidden;
    const uint32_t hidden = a.hidden, m_tokens = a.m_tokens, ksize = a.ksize, update_state = a.update_state;
    const uint32_t c = blockIdx.x * 128u + threadIdx.x;
    if (c >= hidden || ksize > 8u || ksize < 2u) return;
    uint32_t t0 = 0u;
    uint32_t t1 = m_tokens;
    if (!bd && gridDim.y > 1u) {
        t0 = blockIdx.y * 64u;
        if (t0 >= m_tokens) return;
        t1 = (t0 + 64u < m_tokens) ? (t0 + 64u) : m_tokens;
    }
    switch (ksize) {
        case 2u: lfm3_short_conv_run<2u>(bcx, w, state, out, hidden, m_tokens, t0, t1, update_state, c); break;
        case 3u: lfm3_short_conv_run<3u>(bcx, w, state, out, hidden, m_tokens, t0, t1, update_state, c); break;
        case 4u: lfm3_short_conv_run<4u>(bcx, w, state, out, hidden, m_tokens, t0, t1, update_state, c); break;
        case 5u: lfm3_short_conv_run<5u>(bcx, w, state, out, hidden, m_tokens, t0, t1, update_state, c); break;
        case 6u: lfm3_short_conv_run<6u>(bcx, w, state, out, hidden, m_tokens, t0, t1, update_state, c); break;
        case 7u: lfm3_short_conv_run<7u>(bcx, w, state, out, hidden, m_tokens, t0, t1, update_state, c); break;
        default: lfm3_short_conv_run<8u>(bcx, w, state, out, hidden, m_tokens, t0, t1, update_state, c); break;
    }
}

// ---------------------------------------------------------------------------
// Gated GQA attention (LFM3 Attention): per-head Q/K RMSNorm, zero-tail partial RoPE
// (rotate_half pairing over the full head dim, only the first `rope_angles` pairs rotate),
// paged K/V cache, optional sliding window, per-head sigmoid output gate.
// One wave (32 lanes) per (token, head); head_dim in {32,64,96,128}.
// ---------------------------------------------------------------------------
namespace {

typedef uint32_t lfm3_u32x4 __attribute__((ext_vector_type(4)));

__device__ __forceinline__ int32_t lfm3_slot(
    G_CPTR(int32_t) __restrict__ block_table,
    uint32_t pos,
    uint32_t page_size,
    uint32_t page_mask = 0u) {
    const uint32_t pg = pos / page_size;
    return block_table[page_mask ? (pg & page_mask) : pg] * static_cast<int32_t>(page_size) +
           static_cast<int32_t>(pos % page_size);
}

} // namespace

// grid=(M, n_q + 2*n_kv), block=(32). y < n_q: Q head -> q_out; next n_kv: K head -> cache; rest: V -> cache.
// q/k/v are the raw projection outputs [M, n*hd]; positions are start_pos + t.
extern "C" __global__ __launch_bounds__(32)
void hix2_lfm3_qk_prep_f16(Hix2Lfm3QkPrepArgs a) {
    const bool bd = a.desc_va != 0u;
    G_CPTR(Hix2Lfm3SeqDesc) dsc = reinterpret_cast<G_CPTR(Hix2Lfm3SeqDesc)>(a.desc_va) + (bd ? blockIdx.x : 0u);
    G_CPTR(uint16_t) __restrict__ q = reinterpret_cast<G_CPTR(uint16_t)>(a.q_va);
    G_CPTR(uint16_t) __restrict__ k = reinterpret_cast<G_CPTR(uint16_t)>(a.k_va);
    G_CPTR(uint16_t) __restrict__ v = reinterpret_cast<G_CPTR(uint16_t)>(a.v_va);
    G_CPTR(uint16_t) __restrict__ q_norm_w = reinterpret_cast<G_CPTR(uint16_t)>(a.q_norm_w_va);
    G_CPTR(uint16_t) __restrict__ k_norm_w = reinterpret_cast<G_CPTR(uint16_t)>(a.k_norm_w_va);
    G_PTR(uint16_t) __restrict__ q_out = reinterpret_cast<G_PTR(uint16_t)>(a.q_out_va);
    G_PTR(uint16_t) __restrict__ k_cache = reinterpret_cast<G_PTR(uint16_t)>(bd ? dsc->k_cache[a.layer] : a.k_cache_va);
    G_PTR(uint16_t) __restrict__ v_cache = reinterpret_cast<G_PTR(uint16_t)>(bd ? dsc->v_cache[a.layer] : a.v_cache_va);
    G_CPTR(int32_t) __restrict__ block_table = reinterpret_cast<G_CPTR(int32_t)>(bd ? dsc->block_table : a.block_table_va);
    const uint32_t page_size = a.page_size, start_pos = bd ? dsc->start_pos : a.start_pos, n_q = a.n_q, n_kv = a.n_kv;
    const uint32_t head_dim = a.head_dim, rope_angles = a.rope_angles;
    const float rope_theta = a.rope_theta, eps = a.eps;
    const uint32_t t = blockIdx.x;
    const uint32_t h = blockIdx.y;
    const uint32_t lane = threadIdx.x;
    const uint32_t pos = bd ? start_pos : start_pos + t; // batched: token t is sequence t, at its own position
    hix2_kir::kir_lfm3_qk_prep_head_w32<true>(
        q, k, v, q_norm_w, k_norm_w, q_out, k_cache, v_cache, block_table,
        page_size, pos, t, h, lane, n_q, n_kv, head_dim, rope_angles, rope_theta, eps, a.pad);
}

// Decode / small-batch attention, split over the key axis. Pass 1: grid=(n_splits, n_kv, M), block=(32*G),
// G = n_q/n_kv <= 8: one wave per q head, lane = key within a 32-key tile staged in LDS (scores via V_DOT2,
// one wave max/sum per tile instead of per key). Each block writes {max, sum, acc[hd]} for its key chunk to
// `partial`; pass 2 (hix2_lfm3_attn_combine_f16) merges the chunks and applies the sigmoid gate.
// head_dim in {32, 64, 128}. window==0 -> full causal. gate is [M, n_q] raw gate_proj logits.
extern "C" __global__ __launch_bounds__(256)
void hix2_lfm3_attn_split_f16(Hix2Lfm3AttnArgs a) {
    const uint32_t t = blockIdx.z, kvh = blockIdx.y, split = blockIdx.x;
    const bool bd = a.desc_va != 0u;
    G_CPTR(Hix2Lfm3SeqDesc) dsc = reinterpret_cast<G_CPTR(Hix2Lfm3SeqDesc)>(a.desc_va) + (bd ? t : 0u);
    G_CPTR(uint16_t) __restrict__ q = reinterpret_cast<G_CPTR(uint16_t)>(a.q_va);
    G_CPTR(uint16_t) __restrict__ k_cache = reinterpret_cast<G_CPTR(uint16_t)>(bd ? dsc->k_cache[a.layer] : a.k_cache_va);
    G_CPTR(uint16_t) __restrict__ v_cache = reinterpret_cast<G_CPTR(uint16_t)>(bd ? dsc->v_cache[a.layer] : a.v_cache_va);
    G_PTR(float) __restrict__ partial = reinterpret_cast<G_PTR(float)>(a.partial_va);
    G_CPTR(int32_t) __restrict__ block_table = reinterpret_cast<G_CPTR(int32_t)>(bd ? dsc->block_table : a.block_table_va);
    const uint32_t page_size = a.page_size, n_q = a.n_q, n_kv = a.n_kv, hd = a.head_dim, window = a.window;
    const uint32_t G = n_q / n_kv;
    const uint32_t tid = threadIdx.x, wave = tid >> 5, lane = tid & 31u;
    const uint32_t nthr = 32u * G;
    const uint32_t h = kvh * G + wave;
    const uint32_t pos = bd ? dsc->start_pos : a.start_pos + t;
    const uint32_t lo = (window != 0u && pos + 1u > window) ? pos + 1u - window : 0u;
    const uint32_t len = pos + 1u - lo;
    uint32_t chunk = (len + a.n_splits - 1u) / a.n_splits;
    chunk = (chunk + 31u) & ~31u;
    const uint32_t c0 = lo + split * chunk;
    const uint32_t c1 = min(pos + 1u, c0 + chunk);
    const uint32_t epl = hd / 32u;
    const uint32_t cpr = hd / 8u; // 16-byte chunks per row
    const float scale = rsqrtf(static_cast<float>(hd));
    G_PTR(float) po = partial + ((static_cast<uint64_t>(t) * n_q + h) * a.n_splits + split) * (hd + 2u);

    __shared__ __attribute__((aligned(16))) uint16_t Qs[8 * 136];
    __shared__ __attribute__((aligned(16))) uint16_t Ks[32 * 136];
    __shared__ __attribute__((aligned(16))) uint16_t Vs[32 * 128];

    for (uint32_t i = tid; i < G * cpr; i += nthr) {
        const uint32_t row = i / cpr, ch = i % cpr;
        *reinterpret_cast<lfm3_u32x4*>(&Qs[row * 136u + ch * 8u]) =
            *reinterpret_cast<G_CPTR(lfm3_u32x4)>(q + (static_cast<uint64_t>(t) * n_q + kvh * G + row) * hd + ch * 8u);
    }
    float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    float m_run = -INFINITY, l_run = 0.0f;
    for (uint32_t tile0 = c0; tile0 < c1; tile0 += 32u) {
        hix2_kir::kir_lds_barrier();
        for (uint32_t i = tid; i < 32u * cpr; i += nthr) {
            const uint32_t key = i / cpr, ch = i % cpr;
            lfm3_u32x4 kv = {0u, 0u, 0u, 0u}, vv = {0u, 0u, 0u, 0u};
            if (tile0 + key < c1) {
                const uint64_t base = (static_cast<uint64_t>(lfm3_slot(block_table, tile0 + key, page_size, a.pad)) * n_kv + kvh) * hd + ch * 8u;
                kv = *reinterpret_cast<G_CPTR(lfm3_u32x4)>(k_cache + base);
                vv = *reinterpret_cast<G_CPTR(lfm3_u32x4)>(v_cache + base);
            }
            *reinterpret_cast<lfm3_u32x4*>(&Ks[key * 136u + ch * 8u]) = kv;
            *reinterpret_cast<lfm3_u32x4*>(&Vs[key * hd + ch * 8u]) = vv;
        }
        hix2_kir::kir_lds_barrier();
        float s = 0.0f;
        for (uint32_t c = 0; c < cpr; ++c) {
            const lfm3_u32x4 qv = *reinterpret_cast<const lfm3_u32x4*>(&Qs[wave * 136u + c * 8u]);
            const lfm3_u32x4 kv = *reinterpret_cast<const lfm3_u32x4*>(&Ks[lane * 136u + c * 8u]);
            s = hix2_dot_u4_split_f16(
                make_uint4(qv[0], qv[1], qv[2], qv[3]),
                make_uint4(kv[0], kv[1], kv[2], kv[3]),
                s);
        }
        const bool valid = tile0 + lane < c1;
        s = valid ? s * scale : -INFINITY;
        const float m_new = fmaxf(m_run, hix2_wave_max_f32(s));
        const float corr = hw_exp2_f32((m_run - m_new) * HIX2_LOG2E); // m_new is finite: every tile holds >= 1 valid key
        const float p = valid ? hw_exp2_f32((s - m_new) * HIX2_LOG2E) : 0.0f;
        l_run = l_run * corr + hix2_wave_sum_f32(p);
        m_run = m_new;
#pragma unroll
        for (uint32_t j = 0; j < 4u; ++j) acc[j] *= corr;
        const uint32_t p_u32 = __float_as_uint(p);
        for (uint32_t key = 0; key < 32u; ++key) {
            const float pk = __uint_as_float(__builtin_amdgcn_readlane(p_u32, key));
#pragma unroll
            for (uint32_t j = 0; j < 4u; ++j) {
                if (j < epl) acc[j] += pk * hix2_h_bits2f(Vs[key * hd + lane + 32u * j]);
            }
        }
    }
    if (a.n_splits == 1u && a.partial_va == 0u) {
        const float g = hix2_h_bits2f(reinterpret_cast<G_CPTR(uint16_t)>(a.gate_va)[static_cast<uint64_t>(t) * n_q + h]);
        const float sg = hix2_round_f16_f(1.0f / (1.0f + hw_exp2_f32(-g * HIX2_LOG2E)));
        G_PTR(uint16_t) op = reinterpret_cast<G_PTR(uint16_t)>(a.out_va) + (static_cast<uint64_t>(t) * n_q + h) * hd;
#pragma unroll
        for (uint32_t j = 0; j < 4u; ++j) {
            if (j < epl) op[lane + 32u * j] = hix2_f2h_bits(hix2_round_f16_f(acc[j] / l_run) * sg);
        }
        return;
    }
    if (lane == 0u) {
        po[0] = m_run;
        po[1] = l_run;
    }
#pragma unroll
    for (uint32_t j = 0; j < 4u; ++j) {
        if (j < epl) po[2u + lane + 32u * j] = acc[j];
    }
}

// grid=(M, n_q), block=(32). Merges the split-K chunks, applies sigmoid(gate): out = round_f16(acc/l) * sigmoid.
extern "C" __global__ __launch_bounds__(32)
void hix2_lfm3_attn_combine_f16(Hix2Lfm3AttnArgs a) {
    G_CPTR(float) __restrict__ partial = reinterpret_cast<G_CPTR(float)>(a.partial_va);
    G_CPTR(uint16_t) __restrict__ gate = reinterpret_cast<G_CPTR(uint16_t)>(a.gate_va);
    G_PTR(uint16_t) __restrict__ out = reinterpret_cast<G_PTR(uint16_t)>(a.out_va);
    const uint32_t n_q = a.n_q, hd = a.head_dim, ns = a.n_splits;
    const uint32_t t = blockIdx.x, h = blockIdx.y, lane = threadIdx.x;
    const uint32_t epl = hd / 32u;
    G_CPTR(float) ps = partial + (static_cast<uint64_t>(t) * n_q + h) * ns * (hd + 2u);
    float mx = -INFINITY;
    for (uint32_t s = 0; s < ns; ++s) mx = fmaxf(mx, ps[s * (hd + 2u)]);
    float l = 0.0f, acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    for (uint32_t s = 0; s < ns; ++s) {
        const float ms = ps[s * (hd + 2u)];
        if (ms == -INFINITY) continue;
        const float w = hw_exp2_f32((ms - mx) * HIX2_LOG2E);
        l += w * ps[s * (hd + 2u) + 1u];
#pragma unroll
        for (uint32_t j = 0; j < 4u; ++j) {
            if (j < epl) acc[j] += w * ps[s * (hd + 2u) + 2u + lane + 32u * j];
        }
    }
    const float g = hix2_h_bits2f(gate[static_cast<uint64_t>(t) * n_q + h]);
    const float sg = hix2_round_f16_f(1.0f / (1.0f + hw_exp2_f32(-g * HIX2_LOG2E)));
    G_PTR(uint16_t) op = out + (static_cast<uint64_t>(t) * n_q + h) * hd;
#pragma unroll
    for (uint32_t j = 0; j < 4u; ++j) {
        if (j < epl) op[lane + 32u * j] = hix2_f2h_bits(hix2_round_f16_f(acc[j] / l) * sg);
    }
}

// ---------------------------------------------------------------------------------------------------
// Tiled prefill attention. grid=(ceil(M/BQ), n_kv), block=(128), head_dim == 128, BQ = 32 / (n_q/n_kv).
// One block = BQ tokens x the G heads of one KV head = 32 "rows"; K/V tiles of 32 keys are staged once in
// LDS and shared by all rows. Thread (r = tid/4, g = tid%4): scores for row r, keys g+4j (V_DOT2 over LDS),
// then PV for row r, dims g+4j (V_DOT2 over key pairs, V staged transposed, P rounded to f16).
// Same math as hix2_lfm3_attn_f16 up to the f16 rounding of P (l accumulates the rounded values).
// ---------------------------------------------------------------------------------------------------
namespace {

constexpr uint32_t kTRows = 32u;   // rows per block
constexpr uint32_t kTKeys = 32u;   // keys per tile
constexpr uint32_t kTHd = 128u;
constexpr uint32_t kQKStride = kTHd + 8u;   // halves; 272 B keeps b128 alignment and spreads banks
constexpr uint32_t kVtStride = hix2_kir::kTargetArch.has_wmma_f16 ? (kTKeys + 8u) : (kTKeys + 2u);
constexpr uint32_t kPStride = hix2_kir::kTargetArch.has_wmma_f16 ? (kTKeys + 8u) : (kTKeys + 2u);

} // namespace

template <bool SplitK, bool D1Mask = false, typename ArgsT = Hix2Lfm3AttnArgs>
__device__ __forceinline__ void lfm3_attn_tiled_core(ArgsT a) {
    G_CPTR(uint16_t) __restrict__ q = reinterpret_cast<G_CPTR(uint16_t)>(a.q_va);
    G_CPTR(uint16_t) __restrict__ k_cache = reinterpret_cast<G_CPTR(uint16_t)>(a.k_cache_va);
    G_CPTR(uint16_t) __restrict__ v_cache = reinterpret_cast<G_CPTR(uint16_t)>(a.v_cache_va);
    G_CPTR(uint16_t) __restrict__ gate = reinterpret_cast<G_CPTR(uint16_t)>(a.gate_va);
    G_PTR(uint16_t) __restrict__ out = reinterpret_cast<G_PTR(uint16_t)>(a.out_va);
    G_CPTR(int32_t) __restrict__ block_table = reinterpret_cast<G_CPTR(int32_t)>(a.block_table_va);
    const uint32_t page_size = a.page_size, start_pos = a.start_pos, n_q = a.n_q, n_kv = a.n_kv;
    const uint32_t window = a.window, M = a.m_tokens;
    const uint32_t G = n_q / n_kv;
    const uint32_t BQ = kTRows / G;
    const uint32_t t0 = blockIdx.x * BQ;
    const uint32_t kvh = blockIdx.y;
    const uint32_t tid = threadIdx.x;
    const uint32_t r = tid >> 2, g = tid & 3u;
    const uint32_t tok = t0 + r / G;
    const uint32_t head = kvh * G + r % G;
    const bool row_ok = tok < M;
    const uint32_t pos = start_pos + tok;
    const uint32_t row_lo = (window != 0u && pos + 1u > window) ? pos + 1u - window : 0u;
    const float scale = rsqrtf(static_cast<float>(kTHd));

    __shared__ __attribute__((aligned(16))) uint16_t Qs[kTRows * kQKStride];
    __shared__ __attribute__((aligned(16))) uint16_t Ks[kTKeys * kQKStride];
    __shared__ __attribute__((aligned(16))) uint16_t Vt[kTHd * kVtStride];
    __shared__ __attribute__((aligned(16))) uint16_t Ps[kTRows * kPStride];
    __shared__ int32_t Qgrp[D1Mask ? kTRows : 1];
    __shared__ int32_t Kgrp[D1Mask ? kTKeys : 1];
    __shared__ float s_mx[hix2_kir::kTargetArch.has_wmma_f16 ? kTRows : 1][hix2_kir::kTargetArch.has_wmma_f16 ? 2 : 1];
    __shared__ float s_lsum[hix2_kir::kTargetArch.has_wmma_f16 ? kTRows : 1][hix2_kir::kTargetArch.has_wmma_f16 ? 2 : 1];

    for (uint32_t c = tid; c < kTRows * 16u; c += 128u) {
        const uint32_t row = c >> 4, ch = c & 15u;
        const uint32_t tk = t0 + row / G;
        const uint32_t hd = kvh * G + row % G;
        lfm3_u32x4 v = {0u, 0u, 0u, 0u};
        if (tk < M) v = *reinterpret_cast<G_CPTR(lfm3_u32x4)>(q + (static_cast<uint64_t>(tk) * n_q + hd) * kTHd + ch * 8u);
        *reinterpret_cast<lfm3_u32x4*>(&Qs[row * kQKStride + ch * 8u]) = v;
    }
    if constexpr (D1Mask) {
        if (a.mode == HIX2_LFM3_D1_MASK_SET && tid < kTRows) {
            G_CPTR(int32_t) __restrict__ groups = reinterpret_cast<G_CPTR(int32_t)>(a.groups_va);
            const uint32_t tk = t0 + tid / G;
            const uint32_t p_tok = start_pos + tk;
            Qgrp[tid] = (tk < M && p_tok >= a.state_len) ? groups[p_tok] : 0;
        }
    }

    const uint32_t first_pos = start_pos + t0;
    const uint32_t last_tok = (t0 + BQ < M ? t0 + BQ : M) - 1u;
    const uint32_t kv_hi = D1Mask ? (start_pos + M - 1u) : (start_pos + last_tok);
    const uint32_t kv_lo = D1Mask ? 0u : ((window != 0u && first_pos + 1u > window) ? first_pos + 1u - window : 0u);
    const uint32_t ns = SplitK ? (a.n_splits > 0u ? a.n_splits : 1u) : 1u;
    const uint32_t split = SplitK ? blockIdx.z : 0u;
    const uint32_t total_keys = kv_hi + 1u - kv_lo;
    const uint32_t c0 = SplitK ? (kv_lo + static_cast<uint32_t>((static_cast<uint64_t>(total_keys) * split) / ns)) : kv_lo;
    const uint32_t c1 = SplitK ? (kv_lo + static_cast<uint32_t>((static_cast<uint64_t>(total_keys) * (split + 1u)) / ns)) : (kv_hi + 1u);

#if defined(HIX2_RDNA3)
    const int wave = static_cast<int>(tid >> 5);
    const int lane = static_cast<int>(tid & 31u);
    const int wg_m = wave >> 1;      // 0..1 -> 16 Q rows each
    const int wg_kn = wave & 1;      // QK^T key tile (0..1) and PV N-half (0..1)
    const uint32_t row_base = static_cast<uint32_t>(wg_m) * 16u;
    const uint32_t key_base = static_cast<uint32_t>(wg_kn) * 16u;
    const int lane_rc = lane & 15;

    hix2_f32x8 o_acc[4];
#pragma unroll
    for (int ni = 0; ni < 4; ++ni) {
        o_acc[ni] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
    }
    float m_run[8], l_run[8];
#pragma unroll
    for (int i = 0; i < 8; ++i) {
        m_run[i] = -INFINITY;
        l_run[i] = 0.0f;
    }

    for (uint32_t tile0 = c0; tile0 < c1; tile0 += kTKeys) {
        hix2_kir::kir_lds_barrier();
        for (uint32_t c = tid; c < kTKeys * 16u; c += 128u) {
            const uint32_t key = c >> 4, ch = c & 15u;
            const uint32_t kp = tile0 + key;
            lfm3_u32x4 kv = {0u, 0u, 0u, 0u}, vv = {0u, 0u, 0u, 0u};
            if (kp < c1) {
                const uint64_t base = (static_cast<uint64_t>(lfm3_slot(block_table, kp, page_size, a.pad)) * n_kv + kvh) * kTHd + ch * 8u;
                kv = *reinterpret_cast<G_CPTR(lfm3_u32x4)>(k_cache + base);
                vv = *reinterpret_cast<G_CPTR(lfm3_u32x4)>(v_cache + base);
            }
            *reinterpret_cast<lfm3_u32x4*>(&Ks[key * kQKStride + ch * 8u]) = kv;
#pragma unroll
            for (uint32_t i = 0; i < 4u; ++i) {
                const uint32_t w = vv[i];
                Vt[(ch * 8u + 2u * i) * kVtStride + key] = static_cast<uint16_t>(w & 0xFFFFu);
                Vt[(ch * 8u + 2u * i + 1u) * kVtStride + key] = static_cast<uint16_t>(w >> 16);
            }
        }
        if constexpr (D1Mask) {
            if (a.mode == HIX2_LFM3_D1_MASK_SET && tid < kTKeys) {
                G_CPTR(int32_t) __restrict__ groups = reinterpret_cast<G_CPTR(int32_t)>(a.groups_va);
                const uint32_t kp_g = tile0 + tid;
                Kgrp[tid] = (kp_g < c1 && kp_g >= a.state_len) ? groups[kp_g] : 0;
            }
        }
        hix2_kir::kir_lds_barrier();

        // QK^T via Wave32 WMMA: each wave computes one 16x16 tile of S.
        hix2_f32x8 s_acc = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
        const uint32_t q_row = row_base + static_cast<uint32_t>(lane_rc);
        const uint32_t k_row = key_base + static_cast<uint32_t>(lane_rc);
#pragma unroll 1
        for (uint32_t kt = 0; kt < kTHd; kt += 16u) {
            const v4u32 q_lo = *reinterpret_cast<const v4u32*>(&Qs[q_row * kQKStride + kt]);
            const v4u32 q_hi = *reinterpret_cast<const v4u32*>(&Qs[q_row * kQKStride + kt + 8u]);
            const v4u32 k_lo = *reinterpret_cast<const v4u32*>(&Ks[k_row * kQKStride + kt]);
            const v4u32 k_hi = *reinterpret_cast<const v4u32*>(&Ks[k_row * kQKStride + kt + 8u]);
            s_acc = hix2_wmma_f32_f16(hix2_wmma_pack_f16x16(q_lo, q_hi),
                                      hix2_wmma_pack_f16x16(k_lo, k_hi),
                                      s_acc);
        }

        const uint32_t k_tile_idx = key_base + static_cast<uint32_t>(hix2_wmma_col(lane));
        const uint32_t kp = tile0 + k_tile_idx;
        float row_mx[8];
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            const uint32_t rr = row_base + static_cast<uint32_t>(hix2_wmma_row(lane, i));
            const uint32_t r_tok = t0 + rr / G;
            const uint32_t r_pos = start_pos + r_tok;
            bool mask_ok;
            if constexpr (D1Mask) {
                if (a.mode == HIX2_LFM3_D1_MASK_PROMPT) {
                    mask_ok = true;
                } else if (a.mode == HIX2_LFM3_D1_MASK_SET) {
                    mask_ok = (r_pos < a.state_len) || (kp < a.state_len) ||
                              (Qgrp[rr] > 0 && Qgrp[rr] == Kgrp[k_tile_idx]);
                } else {
                    mask_ok = (kp <= r_pos) || (r_pos < a.state_len && kp < a.state_len);
                }
            } else {
                const uint32_t r_lo = (window != 0u && r_pos + 1u > window) ? r_pos + 1u - window : 0u;
                mask_ok = (kp <= r_pos) && (kp >= r_lo);
            }
            const bool valid = (r_tok < M) && (kp < c1) && mask_ok;
            s_acc[i] = valid ? (s_acc[i] * scale) : -INFINITY;
            float mx = s_acc[i];
            mx = fmaxf(mx, hix2_shfl_xor_f32<1>(mx));
            mx = fmaxf(mx, hix2_shfl_xor_f32<2>(mx));
            mx = fmaxf(mx, hix2_shfl_xor_f32<4>(mx));
            mx = fmaxf(mx, hix2_shfl_xor_f32<8>(mx));
            row_mx[i] = mx;
            if (lane_rc == 0) s_mx[rr][wg_kn] = mx;
        }
        hix2_kir::kir_lds_barrier();

#pragma unroll
        for (int i = 0; i < 8; ++i) {
            const uint32_t rr = row_base + static_cast<uint32_t>(hix2_wmma_row(lane, i));
            const float mx = fmaxf(s_mx[rr][0], s_mx[rr][1]);
            const float m_new = fmaxf(m_run[i], mx);
            const bool live = m_new != -INFINITY;
            const float corr = (live && m_run[i] != -INFINITY) ? hw_exp2_f32((m_run[i] - m_new) * HIX2_LOG2E) : (live ? 0.0f : 1.0f);
            const float p = (live && s_acc[i] != -INFINITY) ? hw_exp2_f32((s_acc[i] - m_new) * HIX2_LOG2E) : 0.0f;
            const uint16_t ph = hix2_f2h_bits(p);
            Ps[rr * kPStride + key_base + static_cast<uint32_t>(hix2_wmma_col(lane))] = ph;

            float ls = hix2_h_bits2f(ph);
            ls += hix2_shfl_xor_f32<1>(ls);
            ls += hix2_shfl_xor_f32<2>(ls);
            ls += hix2_shfl_xor_f32<4>(ls);
            ls += hix2_shfl_xor_f32<8>(ls);
            if (lane_rc == 0) s_lsum[rr][wg_kn] = ls;

            row_mx[i] = corr;
            m_run[i] = m_new;
#pragma unroll
            for (int ni = 0; ni < 4; ++ni) o_acc[ni][i] *= corr;
        }
        hix2_kir::kir_lds_barrier();

#pragma unroll
        for (int i = 0; i < 8; ++i) {
            const uint32_t rr = row_base + static_cast<uint32_t>(hix2_wmma_row(lane, i));
            l_run[i] = l_run[i] * row_mx[i] + s_lsum[rr][0] + s_lsum[rr][1];
        }

        // PV via Wave32 WMMA: each wave computes 4 N-tiles (64 output dims) over K=32 keys.
        const v4u32 p0_lo = *reinterpret_cast<const v4u32*>(&Ps[q_row * kPStride + 0u]);
        const v4u32 p0_hi = *reinterpret_cast<const v4u32*>(&Ps[q_row * kPStride + 8u]);
        const v4u32 p1_lo = *reinterpret_cast<const v4u32*>(&Ps[q_row * kPStride + 16u]);
        const v4u32 p1_hi = *reinterpret_cast<const v4u32*>(&Ps[q_row * kPStride + 24u]);
        const hix2_f16x16 a0 = hix2_wmma_pack_f16x16(p0_lo, p0_hi);
        const hix2_f16x16 a1 = hix2_wmma_pack_f16x16(p1_lo, p1_hi);
#pragma unroll
        for (int ni = 0; ni < 4; ++ni) {
            const uint32_t d_row = (static_cast<uint32_t>(wg_kn) * 4u + static_cast<uint32_t>(ni)) * 16u
                                   + static_cast<uint32_t>(lane_rc);
            const v4u32 v0_lo = *reinterpret_cast<const v4u32*>(&Vt[d_row * kVtStride + 0u]);
            const v4u32 v0_hi = *reinterpret_cast<const v4u32*>(&Vt[d_row * kVtStride + 8u]);
            const v4u32 v1_lo = *reinterpret_cast<const v4u32*>(&Vt[d_row * kVtStride + 16u]);
            const v4u32 v1_hi = *reinterpret_cast<const v4u32*>(&Vt[d_row * kVtStride + 24u]);
            o_acc[ni] = hix2_wmma_f32_f16(a0, hix2_wmma_pack_f16x16(v0_lo, v0_hi), o_acc[ni]);
            o_acc[ni] = hix2_wmma_f32_f16(a1, hix2_wmma_pack_f16x16(v1_lo, v1_hi), o_acc[ni]);
        }
    }

    const uint32_t d_col = static_cast<uint32_t>(hix2_wmma_col(lane));
    G_PTR(float) partial = SplitK ? reinterpret_cast<G_PTR(float)>(a.partial_va) : static_cast<G_PTR(float)>(nullptr);
#pragma unroll
    for (int i = 0; i < 8; ++i) {
        const uint32_t rr = row_base + static_cast<uint32_t>(hix2_wmma_row(lane, i));
        const uint32_t r_tok = t0 + rr / G;
        if (r_tok >= M) continue;
        const uint32_t r_head = kvh * G + rr % G;
        if constexpr (SplitK) {
            G_PTR(float) po = partial + ((static_cast<uint64_t>(r_tok) * n_q + r_head) * ns + split) * (kTHd + 2u);
            if (wg_kn == 0 && d_col == 0u) {
                po[0] = m_run[i];
                po[1] = l_run[i];
            }
#pragma unroll
            for (int ni = 0; ni < 4; ++ni) {
                const uint32_t d = (static_cast<uint32_t>(wg_kn) * 4u + static_cast<uint32_t>(ni)) * 16u + d_col;
                po[2u + d] = o_acc[ni][i];
            }
        } else {
            const float gl = hix2_h_bits2f(gate[static_cast<uint64_t>(r_tok) * n_q + r_head]);
            const float sg = hix2_round_f16_f(1.0f / (1.0f + hw_exp2_f32(-gl * HIX2_LOG2E)));
            const float inv_l = (l_run[i] > 0.0f) ? (1.0f / l_run[i]) : 0.0f;
            G_PTR(uint16_t) op = out + (static_cast<uint64_t>(r_tok) * n_q + r_head) * kTHd;
#pragma unroll
            for (int ni = 0; ni < 4; ++ni) {
                const uint32_t d = (static_cast<uint32_t>(wg_kn) * 4u + static_cast<uint32_t>(ni)) * 16u + d_col;
                op[d] = hix2_f2h_bits(hix2_round_f16_f(o_acc[ni][i] * inv_l) * sg);
            }
        }
    }
#else
    float acc[32];
#pragma unroll
    for (int j = 0; j < 32; ++j) acc[j] = 0.0f;
    float m_run = -INFINITY, l_run = 0.0f;

    for (uint32_t tile0 = c0; tile0 < c1; tile0 += kTKeys) {
        hix2_kir::kir_lds_barrier();
        for (uint32_t c = tid; c < kTKeys * 16u; c += 128u) {
            const uint32_t key = c >> 4, ch = c & 15u;
            const uint32_t kp = tile0 + key;
            lfm3_u32x4 kv = {0u, 0u, 0u, 0u}, vv = {0u, 0u, 0u, 0u};
            if (kp < c1) {
                const uint64_t base = (static_cast<uint64_t>(lfm3_slot(block_table, kp, page_size, a.pad)) * n_kv + kvh) * kTHd + ch * 8u;
                kv = *reinterpret_cast<G_CPTR(lfm3_u32x4)>(k_cache + base);
                vv = *reinterpret_cast<G_CPTR(lfm3_u32x4)>(v_cache + base);
            }
            *reinterpret_cast<lfm3_u32x4*>(&Ks[key * kQKStride + ch * 8u]) = kv;
#pragma unroll
            for (uint32_t i = 0; i < 4u; ++i) {
                const uint32_t w = vv[i];
                Vt[(ch * 8u + 2u * i) * kVtStride + key] = static_cast<uint16_t>(w & 0xFFFFu);
                Vt[(ch * 8u + 2u * i + 1u) * kVtStride + key] = static_cast<uint16_t>(w >> 16);
            }
        }
        if constexpr (D1Mask) {
            if (a.mode == HIX2_LFM3_D1_MASK_SET && tid < kTKeys) {
                G_CPTR(int32_t) __restrict__ groups = reinterpret_cast<G_CPTR(int32_t)>(a.groups_va);
                const uint32_t kp_g = tile0 + tid;
                Kgrp[tid] = (kp_g < c1 && kp_g >= a.state_len) ? groups[kp_g] : 0;
            }
        }
        hix2_kir::kir_lds_barrier();

        float s[8];
#pragma unroll
        for (int j = 0; j < 8; ++j) s[j] = 0.0f;
#pragma unroll 1
        for (uint32_t c = 0; c < 16u; ++c) {
            const lfm3_u32x4 qv = *reinterpret_cast<const lfm3_u32x4*>(&Qs[r * kQKStride + c * 8u]);
            const uint4 qv4 = make_uint4(qv[0], qv[1], qv[2], qv[3]);
            const lfm3_u32x4 k0 = *reinterpret_cast<const lfm3_u32x4*>(&Ks[(g + 0u) * kQKStride + c * 8u]);
            const lfm3_u32x4 k1 = *reinterpret_cast<const lfm3_u32x4*>(&Ks[(g + 4u) * kQKStride + c * 8u]);
            const lfm3_u32x4 k2 = *reinterpret_cast<const lfm3_u32x4*>(&Ks[(g + 8u) * kQKStride + c * 8u]);
            const lfm3_u32x4 k3 = *reinterpret_cast<const lfm3_u32x4*>(&Ks[(g + 12u) * kQKStride + c * 8u]);
            hix2_kir::kir_dot_u4_quad_f16(
                qv4,
                make_uint4(k0[0], k0[1], k0[2], k0[3]),
                make_uint4(k1[0], k1[1], k1[2], k1[3]),
                make_uint4(k2[0], k2[1], k2[2], k2[3]),
                make_uint4(k3[0], k3[1], k3[2], k3[3]),
                s[0], s[1], s[2], s[3]);
            const lfm3_u32x4 k4 = *reinterpret_cast<const lfm3_u32x4*>(&Ks[(g + 16u) * kQKStride + c * 8u]);
            const lfm3_u32x4 k5 = *reinterpret_cast<const lfm3_u32x4*>(&Ks[(g + 20u) * kQKStride + c * 8u]);
            const lfm3_u32x4 k6 = *reinterpret_cast<const lfm3_u32x4*>(&Ks[(g + 24u) * kQKStride + c * 8u]);
            const lfm3_u32x4 k7 = *reinterpret_cast<const lfm3_u32x4*>(&Ks[(g + 28u) * kQKStride + c * 8u]);
            hix2_kir::kir_dot_u4_quad_f16(
                qv4,
                make_uint4(k4[0], k4[1], k4[2], k4[3]),
                make_uint4(k5[0], k5[1], k5[2], k5[3]),
                make_uint4(k6[0], k6[1], k6[2], k6[3]),
                make_uint4(k7[0], k7[1], k7[2], k7[3]),
                s[4], s[5], s[6], s[7]);
        }
        float mx = -INFINITY;
#pragma unroll
        for (uint32_t j = 0; j < 8u; ++j) {
            const uint32_t k_idx = g + 4u * j;
            const uint32_t kp = tile0 + k_idx;
            bool mask_ok;
            if constexpr (D1Mask) {
                if (a.mode == HIX2_LFM3_D1_MASK_PROMPT) {
                    mask_ok = true;
                } else if (a.mode == HIX2_LFM3_D1_MASK_SET) {
                    mask_ok = (pos < a.state_len) || (kp < a.state_len) ||
                              (Qgrp[r] > 0 && Qgrp[r] == Kgrp[k_idx]);
                } else {
                    mask_ok = (kp <= pos) || (pos < a.state_len && kp < a.state_len);
                }
            } else {
                mask_ok = (kp <= pos) && (kp >= row_lo);
            }
            const bool valid = row_ok && kp < c1 && mask_ok;
            s[j] = valid ? s[j] * scale : -INFINITY;
            mx = fmaxf(mx, s[j]);
        }
        mx = fmaxf(mx, hix2_shfl_xor_f32<1>(mx));
        mx = fmaxf(mx, hix2_shfl_xor_f32<2>(mx));
        const float m_new = fmaxf(m_run, mx);
        const bool live = m_new != -INFINITY;
        const float corr = (live && m_run != -INFINITY) ? hw_exp2_f32((m_run - m_new) * HIX2_LOG2E) : (live ? 0.0f : 1.0f);
        float lsum = 0.0f;
#pragma unroll
        for (uint32_t j = 0; j < 8u; ++j) {
            const uint16_t ph = hix2_f2h_bits((live && s[j] != -INFINITY) ? hw_exp2_f32((s[j] - m_new) * HIX2_LOG2E) : 0.0f);
            lsum += hix2_h_bits2f(ph);
            Ps[r * kPStride + g + 4u * j] = ph;
        }
        lsum += hix2_shfl_xor_f32<1>(lsum);
        lsum += hix2_shfl_xor_f32<2>(lsum);
        l_run = l_run * corr + lsum;
        m_run = m_new;
#pragma unroll
        for (int j = 0; j < 32; ++j) acc[j] *= corr;
        hix2_kir::kir_lds_barrier();

#pragma unroll 1
        for (uint32_t i = 0; i < kTKeys / 2u; ++i) {
            const uint32_t pp = *reinterpret_cast<const uint32_t*>(&Ps[r * kPStride + 2u * i]);
#pragma unroll
            for (uint32_t j = 0; j < 32u; ++j) {
                const uint32_t vv = *reinterpret_cast<const uint32_t*>(&Vt[(g + 4u * j) * kVtStride + 2u * i]);
                acc[j] = hix2_dot2_u32(pp, vv, acc[j]);
            }
        }
    }

    if (!row_ok) return;
    if constexpr (SplitK) {
        G_PTR(float) partial = reinterpret_cast<G_PTR(float)>(a.partial_va);
        G_PTR(float) po = partial + ((static_cast<uint64_t>(tok) * n_q + head) * ns + split) * (kTHd + 2u);
        if (g == 0u) {
            po[0] = m_run;
            po[1] = l_run;
        }
#pragma unroll
        for (uint32_t j = 0u; j < 32u; ++j) po[2u + g + 4u * j] = acc[j];
    } else {
        const float inv_l = (l_run > 0.0f) ? (1.0f / l_run) : 0.0f;
        const float gl = hix2_h_bits2f(gate[static_cast<uint64_t>(tok) * n_q + head]);
        const float sg = hix2_round_f16_f(1.0f / (1.0f + hw_exp2_f32(-gl * HIX2_LOG2E)));
        G_PTR(uint16_t) op = out + (static_cast<uint64_t>(tok) * n_q + head) * kTHd;
#pragma unroll
        for (uint32_t j = 0u; j < 32u; ++j) op[g + 4u * j] = hix2_f2h_bits(hix2_round_f16_f(acc[j] * inv_l) * sg);
    }
#endif
}

extern "C" __global__ __launch_bounds__(128)
void hix2_lfm3_attn_tiled_f16(Hix2Lfm3AttnArgs a) {
    lfm3_attn_tiled_core<false, false>(a);
}

extern "C" __global__ __launch_bounds__(128)
void hix2_lfm3_attn_tiled_split_f16(Hix2Lfm3AttnArgs a) {
    lfm3_attn_tiled_core<true, false>(a);
}

extern "C" __global__ __launch_bounds__(128)
void hix2_lfm3_attn_d1_f16(Hix2Lfm3D1AttnArgs a) {
    lfm3_attn_tiled_core<false, true>(a);
}

extern "C" __global__ __launch_bounds__(128)
void hix2_lfm3_attn_d1_split_f16(Hix2Lfm3D1AttnArgs a) {
    lfm3_attn_tiled_core<true, true>(a);
}

#if !defined(HIX2_RDNA3)
namespace {

__device__ __forceinline__ uint32_t lfm3_shfl16_u32(uint32_t v, uint32_t src16) {
    const uint32_t lid = threadIdx.x & 31u;
    const uint32_t addr = ((lid & 16u) | (src16 & 15u)) << 2;
    return static_cast<uint32_t>(__builtin_amdgcn_ds_bpermute(static_cast<int>(addr), static_cast<int>(v)));
}

template <int M>
__device__ __forceinline__ float lfm3_dpp_row_xor(float v) {
    return __builtin_bit_cast(
        float,
        __builtin_amdgcn_update_dpp(0, __builtin_bit_cast(int, v), 0x160 + M, 0xF, 0xF, false));
}

} // namespace

// Fast RDNA1/RDNA2 64-key prefill attention (G == 4, head_dim == 128, BQ == 8 tokens/CTA).
// Each 16-lane half-wave owns 1 token (all 4 GQA heads in registers), 32 KiB zero-conflict LDS,
// runtime-rolled QK^T & PV via ds_bpermute (zero LICM/VGPR bloat), coalesced uint4 Q/K/V/O I/O.
extern "C" __global__ __launch_bounds__(128)
void hix2_lfm3_attn_tiled_fast_f16(Hix2Lfm3AttnArgs a) {
    G_CPTR(uint16_t) __restrict__ q = reinterpret_cast<G_CPTR(uint16_t)>(a.q_va);
    G_CPTR(uint16_t) __restrict__ k_cache = reinterpret_cast<G_CPTR(uint16_t)>(a.k_cache_va);
    G_CPTR(uint16_t) __restrict__ v_cache = reinterpret_cast<G_CPTR(uint16_t)>(a.v_cache_va);
    G_CPTR(uint16_t) __restrict__ gate = reinterpret_cast<G_CPTR(uint16_t)>(a.gate_va);
    G_PTR(uint16_t) __restrict__ out = reinterpret_cast<G_PTR(uint16_t)>(a.out_va);
    G_CPTR(int32_t) __restrict__ block_table = reinterpret_cast<G_CPTR(int32_t)>(a.block_table_va);
    const uint32_t page_size = a.page_size, start_pos = a.start_pos, n_q = a.n_q, n_kv = a.n_kv;
    const uint32_t window = a.window, M = a.m_tokens, page_mask = a.pad;
    constexpr uint32_t G = 4u;
    constexpr uint32_t BQ = 8u;
    const uint32_t tm = gridDim.x - 1u - blockIdx.x;
    const uint32_t t0 = tm * BQ;
    const uint32_t kvh = blockIdx.y;
    const uint32_t tid = threadIdx.x;
    const uint32_t grp = tid >> 4;   // 0..7 (half-wave = 1 token)
    const uint32_t kg = tid & 15u;   // 0..15 (8 dims / lane)
    const uint32_t tok = t0 + grp;
    const bool row_ok = tok < M;
    const uint32_t pos = start_pos + tok;
    const uint32_t row_lo = (window != 0u && pos + 1u > window) ? pos + 1u - window : 0u;
    const float scale_l2 = rsqrtf(128.0f) * HIX2_LOG2E;

    __shared__ __attribute__((aligned(16))) uint16_t sK[64][128];
    __shared__ __attribute__((aligned(16))) uint32_t sV[32][2][16][4];

    lfm3_u32x4 q_reg[4];
#pragma unroll
    for (int ri = 0; ri < 4; ++ri) {
        if (row_ok) {
            q_reg[ri] = *reinterpret_cast<G_CPTR(lfm3_u32x4)>(
                q + (static_cast<uint64_t>(tok) * n_q + (kvh * G + static_cast<uint32_t>(ri))) * 128u + kg * 8u);
        } else {
            q_reg[ri] = {0u, 0u, 0u, 0u};
        }
    }

    float o_acc[4][8];
#pragma unroll
    for (int ri = 0; ri < 4; ++ri) {
#pragma unroll
        for (int d = 0; d < 8; ++d) o_acc[ri][d] = 0.0f;
    }
    float m_run[4] = {-INFINITY, -INFINITY, -INFINITY, -INFINITY};
    float l_run[4] = {0.0f, 0.0f, 0.0f, 0.0f};

    const uint32_t first_pos = start_pos + t0;
    const uint32_t last_tok = (t0 + BQ < M ? t0 + BQ : M) - 1u;
    const uint32_t kv_hi = start_pos + last_tok;
    const uint32_t kv_lo = (window != 0u && first_pos + 1u > window) ? first_pos + 1u - window : 0u;

    for (uint32_t tile0 = kv_lo; tile0 <= kv_hi; tile0 += 64u) {
        if (tile0 > kv_lo) hix2_kir::kir_lds_barrier();
#pragma unroll 1
        for (uint32_t i = 0; i < 8u; ++i) {
            const uint32_t key = i * 8u + grp;
            const uint32_t kp_pair = i * 4u + (grp >> 1);
            const uint32_t kp = tile0 + key;
            lfm3_u32x4 kv = {0u, 0u, 0u, 0u}, vv = {0u, 0u, 0u, 0u};
            if (kp <= kv_hi) {
                const uint64_t base = (static_cast<uint64_t>(lfm3_slot(block_table, kp, page_size, page_mask)) * n_kv + kvh) * 128u + kg * 8u;
                kv = *reinterpret_cast<G_CPTR(lfm3_u32x4)>(k_cache + base);
                vv = *reinterpret_cast<G_CPTR(lfm3_u32x4)>(v_cache + base);
            }
            *reinterpret_cast<lfm3_u32x4*>(&sK[key][(kg ^ (key >> 2)) * 8u]) = kv;
            const uint32_t m0 = hix2_shfl_xor_u32<16>(vv[0]);
            const uint32_t m1 = hix2_shfl_xor_u32<16>(vv[1]);
            const uint32_t m2 = hix2_shfl_xor_u32<16>(vv[2]);
            const uint32_t m3 = hix2_shfl_xor_u32<16>(vv[3]);
            if ((grp & 1u) == 0u) {
                sV[kp_pair][0][kg][0] = hix2_v_perm_u32(m0, vv[0], 0x05040100u);
                sV[kp_pair][0][kg][1] = hix2_v_perm_u32(m0, vv[0], 0x07060302u);
                sV[kp_pair][0][kg][2] = hix2_v_perm_u32(m1, vv[1], 0x05040100u);
                sV[kp_pair][0][kg][3] = hix2_v_perm_u32(m1, vv[1], 0x07060302u);
            } else {
                sV[kp_pair][1][kg][0] = hix2_v_perm_u32(vv[2], m2, 0x05040100u);
                sV[kp_pair][1][kg][1] = hix2_v_perm_u32(vv[2], m2, 0x07060302u);
                sV[kp_pair][1][kg][2] = hix2_v_perm_u32(vv[3], m3, 0x05040100u);
                sV[kp_pair][1][kg][3] = hix2_v_perm_u32(vv[3], m3, 0x07060302u);
            }
        }
        hix2_kir::kir_lds_barrier();

        float s[4][4];
#pragma unroll
        for (int ri = 0; ri < 4; ++ri) {
            s[ri][0] = 0.0f; s[ri][1] = 0.0f; s[ri][2] = 0.0f; s[ri][3] = 0.0f;
        }
#pragma unroll 1
        for (uint32_t c = 0; c < 16u; ++c) {
            const uint32_t col = (c ^ kg) * 8u;
            const lfm3_u32x4 k0 = *reinterpret_cast<const lfm3_u32x4*>(&sK[4u * kg + 0u][col]);
            const lfm3_u32x4 k1 = *reinterpret_cast<const lfm3_u32x4*>(&sK[4u * kg + 1u][col]);
            const lfm3_u32x4 k2 = *reinterpret_cast<const lfm3_u32x4*>(&sK[4u * kg + 2u][col]);
            const lfm3_u32x4 k3 = *reinterpret_cast<const lfm3_u32x4*>(&sK[4u * kg + 3u][col]);
#pragma unroll
            for (int ri = 0; ri < 4; ++ri) {
                const uint32_t q0 = lfm3_shfl16_u32(q_reg[ri][0], c);
                const uint32_t q1 = lfm3_shfl16_u32(q_reg[ri][1], c);
                const uint32_t q2 = lfm3_shfl16_u32(q_reg[ri][2], c);
                const uint32_t q3 = lfm3_shfl16_u32(q_reg[ri][3], c);
                hix2_kir::kir_dot_u4_quad_f16(
                    make_uint4(q0, q1, q2, q3),
                    make_uint4(k0[0], k0[1], k0[2], k0[3]),
                    make_uint4(k1[0], k1[1], k1[2], k1[3]),
                    make_uint4(k2[0], k2[1], k2[2], k2[3]),
                    make_uint4(k3[0], k3[1], k3[2], k3[3]),
                    s[ri][0], s[ri][1], s[ri][2], s[ri][3]);
            }
        }

        uint32_t p_pack[4][2];
#pragma unroll
        for (int ri = 0; ri < 4; ++ri) {
            float sv[4];
            float mx = -INFINITY;
#pragma unroll
            for (int kj = 0; kj < 4; ++kj) {
                const uint32_t kp = tile0 + 4u * kg + static_cast<uint32_t>(kj);
                const bool valid = row_ok && (kp <= pos) && (kp >= row_lo);
                sv[kj] = valid ? (s[ri][kj] * scale_l2) : -INFINITY;
                mx = fmaxf(mx, sv[kj]);
            }
            mx = fmaxf(mx, lfm3_dpp_row_xor<1>(mx));
            mx = fmaxf(mx, lfm3_dpp_row_xor<2>(mx));
            mx = fmaxf(mx, lfm3_dpp_row_xor<4>(mx));
            mx = fmaxf(mx, lfm3_dpp_row_xor<8>(mx));
            const float m_new = fmaxf(m_run[ri], mx);
            const bool live = (m_new != -INFINITY);
            const float corr = live ? hw_exp2_f32(m_run[ri] - m_new) : 1.0f;
            const uint32_t p0 = hix2_pack_h2_rtz_bits(live ? hw_exp2_f32(sv[0] - m_new) : 0.0f, live ? hw_exp2_f32(sv[1] - m_new) : 0.0f);
            const uint32_t p1 = hix2_pack_h2_rtz_bits(live ? hw_exp2_f32(sv[2] - m_new) : 0.0f, live ? hw_exp2_f32(sv[3] - m_new) : 0.0f);
            float ph0_f, ph1_f, ph2_f, ph3_f;
            hix2_unpack_h2_word(p0, ph0_f, ph1_f);
            hix2_unpack_h2_word(p1, ph2_f, ph3_f);
            float lsum = ph0_f + ph1_f + ph2_f + ph3_f;
            lsum += lfm3_dpp_row_xor<1>(lsum);
            lsum += lfm3_dpp_row_xor<2>(lsum);
            lsum += lfm3_dpp_row_xor<4>(lsum);
            lsum += lfm3_dpp_row_xor<8>(lsum);
            l_run[ri] = l_run[ri] * corr + lsum;
            m_run[ri] = m_new;
#pragma unroll
            for (int d = 0; d < 8; ++d) o_acc[ri][d] *= corr;
            p_pack[ri][0] = p0;
            p_pack[ri][1] = p1;
        }

#pragma unroll 1
        for (uint32_t k_blk = 0; k_blk < 16u; ++k_blk) {
            const lfm3_u32x4 v0 = *reinterpret_cast<const lfm3_u32x4*>(&sV[2u * k_blk][0][kg][0]);
            const lfm3_u32x4 v1 = *reinterpret_cast<const lfm3_u32x4*>(&sV[2u * k_blk][1][kg][0]);
            const lfm3_u32x4 v2 = *reinterpret_cast<const lfm3_u32x4*>(&sV[2u * k_blk + 1u][0][kg][0]);
            const lfm3_u32x4 v3 = *reinterpret_cast<const lfm3_u32x4*>(&sV[2u * k_blk + 1u][1][kg][0]);
#pragma unroll
            for (int ri = 0; ri < 4; ++ri) {
                const uint32_t pp0 = lfm3_shfl16_u32(p_pack[ri][0], k_blk);
                const uint32_t pp1 = lfm3_shfl16_u32(p_pack[ri][1], k_blk);
                o_acc[ri][0] = hix2_dot2_u32(pp0, v0[0], o_acc[ri][0]);
                o_acc[ri][1] = hix2_dot2_u32(pp0, v0[1], o_acc[ri][1]);
                o_acc[ri][2] = hix2_dot2_u32(pp0, v0[2], o_acc[ri][2]);
                o_acc[ri][3] = hix2_dot2_u32(pp0, v0[3], o_acc[ri][3]);
                o_acc[ri][4] = hix2_dot2_u32(pp0, v1[0], o_acc[ri][4]);
                o_acc[ri][5] = hix2_dot2_u32(pp0, v1[1], o_acc[ri][5]);
                o_acc[ri][6] = hix2_dot2_u32(pp0, v1[2], o_acc[ri][6]);
                o_acc[ri][7] = hix2_dot2_u32(pp0, v1[3], o_acc[ri][7]);
                o_acc[ri][0] = hix2_dot2_u32(pp1, v2[0], o_acc[ri][0]);
                o_acc[ri][1] = hix2_dot2_u32(pp1, v2[1], o_acc[ri][1]);
                o_acc[ri][2] = hix2_dot2_u32(pp1, v2[2], o_acc[ri][2]);
                o_acc[ri][3] = hix2_dot2_u32(pp1, v2[3], o_acc[ri][3]);
                o_acc[ri][4] = hix2_dot2_u32(pp1, v3[0], o_acc[ri][4]);
                o_acc[ri][5] = hix2_dot2_u32(pp1, v3[1], o_acc[ri][5]);
                o_acc[ri][6] = hix2_dot2_u32(pp1, v3[2], o_acc[ri][6]);
                o_acc[ri][7] = hix2_dot2_u32(pp1, v3[3], o_acc[ri][7]);
            }
        }
    }

    if (!row_ok) return;
#pragma unroll
    for (int ri = 0; ri < 4; ++ri) {
        const uint32_t head = kvh * G + static_cast<uint32_t>(ri);
        const float gl = hix2_h_bits2f(gate[static_cast<uint64_t>(tok) * n_q + head]);
        const float sg = hix2_round_f16_f(1.0f / (1.0f + hw_exp2_f32(-gl * HIX2_LOG2E)));
        const float inv_l = 1.0f / l_run[ri];
        lfm3_u32x4 out4;
#pragma unroll
        for (int w = 0; w < 4; ++w) {
            const float f0 = hix2_round_f16_f(o_acc[ri][2 * w] * inv_l) * sg;
            const float f1 = hix2_round_f16_f(o_acc[ri][2 * w + 1] * inv_l) * sg;
            out4[w] = hix2_pack_h2_rtz_bits(f0, f1);
        }
        *reinterpret_cast<G_PTR(lfm3_u32x4)>(
            out + (static_cast<uint64_t>(tok) * n_q + head) * 128u + kg * 8u) = out4;
    }
}
#endif

// ---------------------------------------------------------------------------
// Fused LFM3 Prefill MLP Up+Gate+SwiGLU GEMM:
//   out[M, N] = silu(round_f16(x[M, K] * W1^T)) * round_f16(x[M, K] * W3^T)
// Loads A (x) once into LDS per K-tile alongside W1 and W3 (double-buffered, 24 KiB LDS).
// grid=(ceil(M/64)*ceil(N/64)), block=(128).
// ---------------------------------------------------------------------------
namespace {

using Lfm3MlpP = hix2_gemm_detail::GemmDesign<64, 64, 32, 8, 4, 2, 0, hix2_kir::kTargetArch.default_rast_m(8, 4), true, 0, 1>;

} // namespace

extern "C" __global__ __launch_bounds__(Lfm3MlpP::T)
void hix2_lfm3_mlp_swiglu_gemm_64x64(Hix2Lfm3MlpSwigluGemmArgs p) {
    using P = Lfm3MlpP;
    using u32x4 = hix2_kir::u32x4;
    constexpr int kStageAbb = P::A_LDS + 2 * P::B_LDS;

    const int M = static_cast<int>(p.m_tokens);
    const int N = static_cast<int>(p.n_rows);
    const int K = static_cast<int>(p.k_cols);
    if (M <= 0 || N <= 0 || K <= 0) return;

    const int ntm = (M + P::BM - 1) / P::BM;
    const int ntn = (N + P::BN - 1) / P::BN;
    const int lb = static_cast<int>(blockIdx.x);
    if (lb >= ntm * ntn) return;

    int tm = 0, tn = 0;
    hix2_kir::kir_rasterize_tile<P::RAST>(lb, ntm, ntn, tm, tn);
    const int m0 = tm * P::BM;
    const int n0 = tn * P::BN;

    __shared__ __attribute__((aligned(16))) char lds[P::NBUF * kStageAbb * 2];

    const int tid = static_cast<int>(threadIdx.x);
    const int tx = tid % P::TX;
    const int ty = tid / P::TX;
    const int swa = P::SWZ ? ((ty / P::SRP) & (P::CPR - 1)) : 0;
    const int swb = P::SWZ ? ((tx / P::SRP) & (P::CPR - 1)) : 0;
    const int wave = tid >> 5;
    const int lane = tid & 31;
    const int l16 = lane & 15;
    const int wm = wave / P::NWAVES;
    const int wn = wave % P::NWAVES;
    const int w0 = __builtin_amdgcn_readfirstlane(tid) & ~31;
    const bool wave_live = hix2_kir::kTargetArch.has_wmma_f16
        ? ((m0 + wm * (P::BM / P::MWAVES) < M) && (n0 + wn * (P::BN / P::NWAVES) < N))
        : ((m0 + w0 / P::TX < M) && (n0 + ((P::TX >= 32) ? (w0 % P::TX) : 0) < N));

    const int nk = (K + P::BK - 1) / P::BK;
    const bool k_tail = (K & (P::BK - 1)) != 0;

    uint32_t aoff[P::A_PER_T], boff[P::B_PER_T];
#pragma unroll
    for (int v = 0; v < P::A_PER_T; ++v) {
        const int c = tid + v * P::T;
        const int row = ((c / P::CPR) < (P::BM - 1)) ? (c / P::CPR) : (P::BM - 1);
        const int grow = ((m0 + row) < (M - 1)) ? (m0 + row) : (M - 1);
        aoff[v] = static_cast<uint32_t>((grow * K + (c % P::CPR) * P::CH) * 2);
    }
#pragma unroll
    for (int v = 0; v < P::B_PER_T; ++v) {
        const int c = tid + v * P::T;
        const int row = ((c / P::CPR) < (P::BN - 1)) ? (c / P::CPR) : (P::BN - 1);
        const int grow = ((n0 + row) < (N - 1)) ? (n0 + row) : (N - 1);
        boff[v] = static_cast<uint32_t>((grow * K + (c % P::CPR) * P::CH) * 2);
    }

    const auto rsa = hix2_kir::kir_make_buffer_rsrc(p.x_va, static_cast<uint32_t>(M) * static_cast<uint32_t>(K) * 2u);
    const auto rsw1 = hix2_kir::kir_make_buffer_rsrc(p.w1_va, static_cast<uint32_t>(N) * static_cast<uint32_t>(K) * 2u);
    const auto rsw3 = hix2_kir::kir_make_buffer_rsrc(p.w3_va, static_cast<uint32_t>(N) * static_cast<uint32_t>(K) * 2u);

    u32x4 ra[P::A_PER_T], rb1[P::B_PER_T], rb3[P::B_PER_T];
    hix2_kir::KirMmaTile<P, true> acc1;
    hix2_kir::KirMmaTile<P, true> acc3;
    acc1.zero();
    acc3.zero();

    hix2_kir::kir_run_k_loop<P::BM, P::NBUF>(
        0,
        nk,
        [&](int kt) {
            hix2_kir::kir_load_tile_abb<P, 0, 0, 0, true>(rsa, rsw1, rsw3, aoff, boff, ra, rb1, rb3, tid, kt, K, k_tail);
        },
        [&](int buf) { hix2_kir::kir_store_tile_abb_lds<P>(lds, buf, ra, rb1, rb3, tid); },
        [&](int buf) {
            if (!wave_live) return;
            const char* as = lds + buf * kStageAbb * 2;
            const char* b1s = as + P::A_LDS * 2;
            const char* b3s = b1s + P::B_LDS * 2;
            acc1.compute_stage(as, b1s, wm, wn, l16, ty, tx, swa, swb);
            acc3.compute_stage(as, b3s, wm, wn, l16, ty, tx, swa, swb);
        });

    G_PTR(uint16_t) out_p = reinterpret_cast<G_PTR(uint16_t)>(p.out_va);
    acc1.for_each_with(acc3, M, N, m0, n0, wm, wn, lane, tx, ty,
        [&](int row, int col, float g1, float g3) -> float {
            const float a = hix2_round_f16_f(g1);
            const float b = hix2_round_f16_f(g3);
            const float v = (a / (1.0f + hw_exp2_f32(-a * HIX2_LOG2E))) * b;
            out_p[static_cast<size_t>(row) * N + col] = hix2_f2h_bits(v);
            return g3;
        });
}

// ---------------------------------------------------------------------------
// Persistent Decode Megakernel Helpers & Kernels (B=1 and B=2..16)
// Eliminates ~218 AQL barriers + host blits, fuses embed + norms + w1/w3/swiglu
// + lm_head/argmax across all 24 layers in a single launch.
// ---------------------------------------------------------------------------
namespace {

__device__ __forceinline__ uint4 lfm3_mega_load_u4_slc(G_CPTR(uint4) p) {
    const v4u32 v = __builtin_nontemporal_load(reinterpret_cast<G_CPTR(v4u32)>(p));
    return make_uint4(v[0], v[1], v[2], v[3]);
}

__device__ __forceinline__ float lfm3_mega_dot_u4(uint4 a, uint4 b, float s) {
    s = hix2_dot2_u32(a.x, b.x, s);
    s = hix2_dot2_u32(a.y, b.y, s);
    s = hix2_dot2_u32(a.z, b.z, s);
    return hix2_dot2_u32(a.w, b.w, s);
}

__device__ __forceinline__ void lfm3_mega_clear_barrier_slot(
    uint64_t ctr_va,
    uint64_t gen_va,
    uint32_t other_slot,
    uint32_t tid) {
    const uint64_t off = static_cast<uint64_t>(other_slot & 1u) * HIX2_MEGA_SYNC_BYTES;
    G_PTR(uint32_t) oc = reinterpret_cast<G_PTR(uint32_t)>(ctr_va + off);
    G_PTR(uint32_t) og = reinterpret_cast<G_PTR(uint32_t)>(gen_va + off);
    for (uint32_t i = tid; i < HIX2_MEGA_SYNC_WORDS; i += 256u) {
        hix2_store_u32_glc(oc + i, 0u);
        hix2_store_u32_glc(og + i, 0u);
    }
}

__device__ __forceinline__ void lfm3_mega_rmsnorm_row(
    G_CPTR(uint16_t) __restrict__ x,
    G_CPTR(uint16_t) __restrict__ w,
    G_CPTR(uint16_t) __restrict__ resid,
    G_PTR(uint16_t) __restrict__ out,
    uint32_t hidden,
    float eps,
    uint32_t tid,
    float* s_red) {
    hix2_kir::kir_lfm3_rmsnorm_vec_256(x, w, resid, out, hidden, eps, tid, s_red);
}

__device__ __forceinline__ void lfm3_mega_embed_rmsnorm_row(
    G_CPTR(uint16_t) __restrict__ embed_row,
    G_CPTR(uint16_t) __restrict__ w,
    G_PTR(uint16_t) __restrict__ h_out,
    G_PTR(uint16_t) __restrict__ n_out,
    uint32_t hidden,
    float eps,
    uint32_t tid,
    float* s_red) {
    const uint32_t nv4 = hidden >> 3;
    const bool active = tid < nv4;
    float xv[8];
    float sq = 0.0f;
    if (active) {
        const uint4 x4 = reinterpret_cast<G_CPTR(uint4)>(embed_row)[tid];
        reinterpret_cast<G_PTR(uint4)>(h_out)[tid] = x4;
        const uint32_t words[4] = { x4.x, x4.y, x4.z, x4.w };
#pragma unroll
        for (int k = 0; k < 4; ++k) {
            hix2_unpack_h2_word(words[k], xv[2 * k], xv[2 * k + 1]);
            sq += xv[2 * k] * xv[2 * k] + xv[2 * k + 1] * xv[2 * k + 1];
        }
    }
    const float inv = rsqrtf(hix2_kir::kir_block_sum_256_f32(sq, s_red) / static_cast<float>(hidden) + eps);
    if (active) {
        const uint4 w4 = reinterpret_cast<G_CPTR(uint4)>(w)[tid];
        const uint32_t ww[4] = { w4.x, w4.y, w4.z, w4.w };
        uint32_t ow[4];
#pragma unroll
        for (int k = 0; k < 4; ++k) {
            float w0, w1;
            hix2_unpack_h2_word(ww[k], w0, w1);
            ow[k] = hix2_pack_h2_rtz_bits(hix2_round_f16_f(xv[2 * k] * inv) * w0, hix2_round_f16_f(xv[2 * k + 1] * inv) * w1);
        }
        reinterpret_cast<G_PTR(uint4)>(n_out)[tid] = make_uint4(ow[0], ow[1], ow[2], ow[3]);
    }
}

__device__ __forceinline__ void lfm3_mega_post_add_rmsnorm_impl(
    G_CPTR(uint16_t) __restrict__ x,
    G_CPTR(uint16_t) __restrict__ wp,
    G_CPTR(uint16_t) __restrict__ resid_in,
    G_PTR(uint16_t) __restrict__ resid_out,
    G_CPTR(uint16_t) __restrict__ wn,
    G_PTR(uint16_t) __restrict__ g_out,
    uint4* s_out,
    uint32_t hidden,
    float eps,
    uint32_t tid,
    float* s_red) {
    hix2_kir::kir_lfm3_post_add_rmsnorm_vec_256(
        x, wp, resid_in, resid_out, wn, g_out, s_out, hidden, eps, tid, s_red);
}

__device__ __forceinline__ void lfm3_mega_post_add_rmsnorm_row(
    G_CPTR(uint16_t) __restrict__ x,
    G_CPTR(uint16_t) __restrict__ wp,
    G_PTR(uint16_t) __restrict__ resid,
    G_CPTR(uint16_t) __restrict__ wn,
    G_PTR(uint16_t) __restrict__ out_next,
    uint32_t hidden,
    float eps,
    uint32_t tid,
    float* s_red) {
    lfm3_mega_post_add_rmsnorm_impl(x, wp, resid, resid, wn, out_next, nullptr, hidden, eps, tid, s_red);
}

__device__ __forceinline__ void lfm3_mega_post_add_rmsnorm_sx(
    G_CPTR(uint16_t) __restrict__ x,
    G_CPTR(uint16_t) __restrict__ wp,
    G_CPTR(uint16_t) __restrict__ resid_in,
    G_PTR(uint16_t) __restrict__ resid_out,
    G_CPTR(uint16_t) __restrict__ wn,
    uint4* s_out,
    uint32_t hidden,
    float eps,
    uint32_t tid,
    float* s_red) {
    lfm3_mega_post_add_rmsnorm_impl(x, wp, resid_in, resid_out, wn, nullptr, s_out, hidden, eps, tid, s_red);
}

__device__ __forceinline__ void lfm3_mega_qk_prep_head(
    G_CPTR(uint16_t) __restrict__ q,
    G_CPTR(uint16_t) __restrict__ k,
    G_CPTR(uint16_t) __restrict__ v,
    G_CPTR(uint16_t) __restrict__ q_norm_w,
    G_CPTR(uint16_t) __restrict__ k_norm_w,
    G_PTR(uint16_t) __restrict__ q_out,
    G_PTR(uint16_t) __restrict__ k_cache,
    G_PTR(uint16_t) __restrict__ v_cache,
    G_CPTR(int32_t) __restrict__ block_table,
    uint32_t page_size,
    uint32_t pos,
    uint32_t sq,
    uint32_t h,
    uint32_t lane,
    uint32_t n_q,
    uint32_t n_kv,
    uint32_t head_dim,
    uint32_t rope_angles,
    float rope_theta,
    float eps,
    uint32_t page_mask) {
    hix2_kir::kir_lfm3_qk_prep_head_w32<false>(
        q, k, v, q_norm_w, k_norm_w, q_out, k_cache, v_cache, block_table,
        page_size, pos, sq, h, lane, n_q, n_kv, head_dim, rope_angles, rope_theta, eps, page_mask);
}

// Streaming register-based GQA split over keys: each lane holds 4 dims (hd=128 = 32*4).
__device__ __forceinline__ void lfm3_mega_attn_split_wave(
    G_CPTR(uint16_t) __restrict__ q,
    G_CPTR(uint16_t) __restrict__ k_cache,
    G_CPTR(uint16_t) __restrict__ v_cache,
    G_CPTR(int32_t) __restrict__ block_table,
    G_PTR(float) __restrict__ partial,
    uint32_t page_size,
    uint32_t pos,
    uint32_t window,
    uint32_t page_mask,
    uint32_t sq,
    uint32_t kvh,
    uint32_t q_local,
    uint32_t split,
    uint32_t n_splits,
    uint32_t lane,
    uint32_t n_q,
    uint32_t n_kv) {
    const uint32_t G = n_q / n_kv;
    const uint32_t h = kvh * G + q_local;
    const uint32_t hd = 128u;
    const uint32_t lo = (window != 0u && pos + 1u > window) ? pos + 1u - window : 0u;
    const uint32_t len = pos + 1u - lo;
    const uint32_t chunk = (len + n_splits - 1u) / n_splits;
    const uint32_t c0 = lo + split * chunk;
    const uint32_t c1 = (c0 + chunk < pos + 1u) ? (c0 + chunk) : (pos + 1u);
    const float scale_l2 = rsqrtf(128.0f) * HIX2_LOG2E;

    G_PTR(float) po = partial + ((static_cast<uint64_t>(sq) * n_q + h) * n_splits + split) * (hd + 2u);
    if (c0 >= c1) {
        if (lane == 0u) {
            po[0] = -INFINITY;
            po[1] = 0.0f;
        }
#pragma unroll
        for (uint32_t j = 0; j < 4u; ++j) po[2u + lane * 4u + j] = 0.0f;
        return;
    }

    const uint2 q_u2 = reinterpret_cast<G_CPTR(uint2)>(q + (static_cast<uint64_t>(sq) * n_q + h) * hd)[lane];
    float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    float m_run = -INFINITY;
    float l_run = 0.0f;

    uint32_t kp = c0;
    for (; kp + 1u < c1; kp += 2u) {
        const uint64_t b0 = (static_cast<uint64_t>(lfm3_slot(block_table, kp, page_size, page_mask)) * n_kv + kvh) * hd;
        const uint64_t b1 = (static_cast<uint64_t>(lfm3_slot(block_table, kp + 1u, page_size, page_mask)) * n_kv + kvh) * hd;
        const uint2 k0_u2 = reinterpret_cast<G_CPTR(uint2)>(k_cache + b0)[lane];
        const uint2 v0_u2 = reinterpret_cast<G_CPTR(uint2)>(v_cache + b0)[lane];
        const uint2 k1_u2 = reinterpret_cast<G_CPTR(uint2)>(k_cache + b1)[lane];
        const uint2 v1_u2 = reinterpret_cast<G_CPTR(uint2)>(v_cache + b1)[lane];

        float s0 = hix2_kir::kir_dot2_f16(q_u2.x, k0_u2.x, 0.0f);
        float s1 = hix2_kir::kir_dot2_f16(q_u2.y, k1_u2.y, 0.0f);
        s0 = hix2_kir::kir_dot2_f16(q_u2.y, k0_u2.y, s0);
        s1 = hix2_kir::kir_dot2_f16(q_u2.x, k1_u2.x, s1);
        hix2_wave_sum2_f32(s0, s1);
        s0 *= scale_l2;
        s1 *= scale_l2;

        const float m_new = fmaxf(m_run, fmaxf(s0, s1));
        const float corr = hw_exp2_f32(m_run - m_new);
        const float p0 = hw_exp2_f32(s0 - m_new);
        const float p1 = hw_exp2_f32(s1 - m_new);
        l_run = l_run * corr + p0 + p1;
        m_run = m_new;
        float v00, v01, v02, v03;
        float v10, v11, v12, v13;
        hix2_unpack_h2_word(v0_u2.x, v00, v01);
        hix2_unpack_h2_word(v0_u2.y, v02, v03);
        hix2_unpack_h2_word(v1_u2.x, v10, v11);
        hix2_unpack_h2_word(v1_u2.y, v12, v13);
        acc[0] = fmaf(p1, v10, fmaf(p0, v00, acc[0] * corr));
        acc[1] = fmaf(p1, v11, fmaf(p0, v01, acc[1] * corr));
        acc[2] = fmaf(p1, v12, fmaf(p0, v02, acc[2] * corr));
        acc[3] = fmaf(p1, v13, fmaf(p0, v03, acc[3] * corr));
    }
    if (kp < c1) {
        const uint64_t base = (static_cast<uint64_t>(lfm3_slot(block_table, kp, page_size, page_mask)) * n_kv + kvh) * hd;
        const uint2 k_u2 = reinterpret_cast<G_CPTR(uint2)>(k_cache + base)[lane];
        const uint2 v_u2 = reinterpret_cast<G_CPTR(uint2)>(v_cache + base)[lane];
        float s = hix2_dot2_u32(q_u2.x, k_u2.x, 0.0f);
        s = hix2_dot2_u32(q_u2.y, k_u2.y, s);
        s = hix2_wave_sum_f32(s) * scale_l2;
        const float m_new = fmaxf(m_run, s);
        const float corr = hw_exp2_f32(m_run - m_new);
        const float p = hw_exp2_f32(s - m_new);
        l_run = l_run * corr + p;
        m_run = m_new;
        float v0, v1, v2, v3;
        hix2_unpack_h2_word(v_u2.x, v0, v1);
        hix2_unpack_h2_word(v_u2.y, v2, v3);
        acc[0] = fmaf(p, v0, acc[0] * corr);
        acc[1] = fmaf(p, v1, acc[1] * corr);
        acc[2] = fmaf(p, v2, acc[2] * corr);
        acc[3] = fmaf(p, v3, acc[3] * corr);
    }
    if (lane == 0u) {
        po[0] = (m_run == -INFINITY) ? -INFINITY : (m_run * 0.6931471805599453f);
        po[1] = l_run;
    }
#pragma unroll
    for (uint32_t j = 0; j < 4u; ++j) po[2u + lane * 4u + j] = acc[j];
}

__device__ __forceinline__ void lfm3_mega_attn_combine_wave(
    G_CPTR(float) __restrict__ partial,
    G_CPTR(uint16_t) __restrict__ gate,
    G_PTR(uint16_t) __restrict__ out,
    uint32_t sq,
    uint32_t h,
    uint32_t n_splits,
    uint32_t lane,
    uint32_t n_q) {
    const uint32_t hd = 128u;
    G_CPTR(float) ps = partial + (static_cast<uint64_t>(sq) * n_q + h) * n_splits * (hd + 2u);
    float mx = -INFINITY;
    for (uint32_t s = 0u; s < n_splits; ++s) mx = fmaxf(mx, ps[s * (hd + 2u)]);
    float l = 0.0f;
    float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    for (uint32_t s = 0u; s < n_splits; ++s) {
        const float ms = ps[s * (hd + 2u)];
        if (ms == -INFINITY) continue;
        const float w = expf(ms - mx);
        l += w * ps[s * (hd + 2u) + 1u];
        const float4 pv = *reinterpret_cast<G_CPTR(float4)>(&ps[s * (hd + 2u) + 2u + lane * 4u]);
        acc[0] += w * pv.x;
        acc[1] += w * pv.y;
        acc[2] += w * pv.z;
        acc[3] += w * pv.w;
    }
    const float g = hix2_h_bits2f(gate[static_cast<uint64_t>(sq) * n_q + h]);
    const float sg = hix2_round_f16_f(1.0f / (1.0f + expf(-g)));
    const uint32_t p0 = hix2_pack_h2_rtz_bits(hix2_round_f16_f(acc[0] / l) * sg, hix2_round_f16_f(acc[1] / l) * sg);
    const uint32_t p1 = hix2_pack_h2_rtz_bits(hix2_round_f16_f(acc[2] / l) * sg, hix2_round_f16_f(acc[3] / l) * sg);
    reinterpret_cast<G_PTR(uint2)>(out + (static_cast<uint64_t>(sq) * n_q + h) * hd)[lane] = make_uint2(p0, p1);
}

// B=1 GEMV reading x from LDS `xs4`, templated on WavesPerRow (1, 2, 4, or 8 within CTA).
template <uint32_t WavesPerRow>
__device__ __forceinline__ void lfm3_mega_b1_gemv_f16(
    const uint4* xs4,
    uint64_t w_va,
    uint64_t out_va,
    uint32_t n_rows,
    uint32_t k_cols,
    uint32_t cta,
    uint32_t mega_ctas,
    uint32_t wave,
    uint32_t lane,
    float* s_red) {
    const uint32_t n_v4 = k_cols >> 3;
    G_PTR(uint16_t) out_p = reinterpret_cast<G_PTR(uint16_t)>(out_va);
    if constexpr (WavesPerRow == 1u) {
        const uint32_t gw = cta * 8u + wave;
        const uint32_t tw = mega_ctas * 8u;
        for (uint32_t r = gw; r < n_rows; r += tw) {
            G_CPTR(uint4) w4 = reinterpret_cast<G_CPTR(uint4)>(w_va) + static_cast<uint64_t>(r) * n_v4;
            float s0 = 0.0f, s1 = 0.0f;
            uint32_t p = 0u;
            for (; p + 128u <= n_v4; p += 128u) {
                const uint4 wv0 = lfm3_mega_load_u4_slc(&w4[p + lane]);
                const uint4 wv1 = lfm3_mega_load_u4_slc(&w4[p + lane + 32u]);
                const uint4 wv2 = lfm3_mega_load_u4_slc(&w4[p + lane + 64u]);
                const uint4 wv3 = lfm3_mega_load_u4_slc(&w4[p + lane + 96u]);
                const uint4 x0 = xs4[p + lane];
                const uint4 x1 = xs4[p + lane + 32u];
                const uint4 x2 = xs4[p + lane + 64u];
                const uint4 x3 = xs4[p + lane + 96u];
                hix2_dot_u4_pair_f16(x0, wv0, s0, x1, wv1, s1);
                hix2_dot_u4_pair_f16(x2, wv2, s0, x3, wv3, s1);
            }
            for (; p + lane < n_v4; p += 32u) {
                s0 = lfm3_mega_dot_u4(xs4[p + lane], lfm3_mega_load_u4_slc(&w4[p + lane]), s0);
            }
            const float tot = hix2_wave_sum_f32(s0 + s1);
            if (lane == 0u) out_p[r] = hix2_f2h_bits(tot);
        }
    } else if constexpr (WavesPerRow == 2u) {
        const uint32_t pair = wave >> 1;
        const uint32_t w_in = wave & 1u;
        const uint32_t th = mega_ctas * 4u;
        const uint32_t half_v4 = n_v4 >> 1;
        for (uint32_t r_base = cta * 4u; r_base < n_rows; r_base += th) {
            const uint32_t r = r_base + pair;
            const bool valid = (r < n_rows);
            float ws = 0.0f;
            if (valid) {
                G_CPTR(uint4) w4 = reinterpret_cast<G_CPTR(uint4)>(w_va) + static_cast<uint64_t>(r) * n_v4;
                const uint32_t p0 = w_in * half_v4;
                const uint32_t p1 = (w_in == 0u) ? half_v4 : n_v4;
                float s0 = 0.0f;
                for (uint32_t p = p0; p + lane < p1; p += 32u) {
                    s0 = lfm3_mega_dot_u4(xs4[p + lane], lfm3_mega_load_u4_slc(&w4[p + lane]), s0);
                }
                ws = hix2_wave_sum_f32(s0);
            }
            if (lane == 0u) s_red[wave] = ws;
            hix2_kir::kir_lds_barrier();
            if (valid && w_in == 0u && lane == 0u) {
                const uint32_t b = pair * 2u;
                out_p[r] = hix2_f2h_bits(s_red[b] + s_red[b + 1u]);
            }
            hix2_kir::kir_lds_barrier();
        }
    } else if constexpr (WavesPerRow == 4u) {
        const uint32_t half_cta = wave >> 2;
        const uint32_t w_in = wave & 3u;
        const uint32_t th = mega_ctas * 2u;
        const uint32_t chunk = (n_v4 / 4u);
        for (uint32_t r_base = cta * 2u; r_base < n_rows; r_base += th) {
            const uint32_t r = r_base + half_cta;
            const bool valid = (r < n_rows);
            float ws = 0.0f;
            if (valid) {
                G_CPTR(uint4) w4 = reinterpret_cast<G_CPTR(uint4)>(w_va) + static_cast<uint64_t>(r) * n_v4;
                const uint32_t p0 = w_in * chunk;
                const uint32_t p1 = (w_in == 3u) ? n_v4 : (p0 + chunk);
                float s0 = 0.0f;
                for (uint32_t p = p0; p + lane < p1; p += 32u) {
                    s0 = lfm3_mega_dot_u4(xs4[p + lane], lfm3_mega_load_u4_slc(&w4[p + lane]), s0);
                }
                ws = hix2_wave_sum_f32(s0);
            }
            if (lane == 0u) s_red[wave] = ws;
            hix2_kir::kir_lds_barrier();
            if (valid && w_in == 0u && lane == 0u) {
                const uint32_t b = half_cta * 4u;
                out_p[r] = hix2_f2h_bits(s_red[b] + s_red[b + 1u] + s_red[b + 2u] + s_red[b + 3u]);
            }
            hix2_kir::kir_lds_barrier();
        }
    } else {
        // WavesPerRow == 8: 1 row per CTA
        const uint32_t chunk = n_v4 / 8u;
        for (uint32_t r = cta; r < n_rows; r += mega_ctas) {
            G_CPTR(uint4) w4 = reinterpret_cast<G_CPTR(uint4)>(w_va) + static_cast<uint64_t>(r) * n_v4;
            const uint32_t p0 = wave * chunk;
            const uint32_t p1 = (wave == 7u) ? n_v4 : (p0 + chunk);
            float s0 = 0.0f, s1 = 0.0f;
            uint32_t p = p0;
            for (; p + 64u <= p1; p += 64u) {
                const uint4 wv0 = lfm3_mega_load_u4_slc(&w4[p + lane]);
                const uint4 wv1 = lfm3_mega_load_u4_slc(&w4[p + lane + 32u]);
                const uint4 x0 = xs4[p + lane];
                const uint4 x1 = xs4[p + lane + 32u];
                hix2_dot_u4_pair_f16(x0, wv0, s0, x1, wv1, s1);
            }
            for (; p + lane < p1; p += 32u) {
                s0 = lfm3_mega_dot_u4(xs4[p + lane], lfm3_mega_load_u4_slc(&w4[p + lane]), s0);
            }
            const float ws = hix2_wave_sum_f32(s0 + s1);
            if (lane == 0u) s_red[wave] = ws;
            hix2_kir::kir_lds_barrier();
            if (wave == 0u && lane == 0u) {
                float tot = 0.0f;
#pragma unroll
                for (uint32_t i = 0u; i < 8u; ++i) tot += s_red[i];
                out_p[r] = hix2_f2h_bits(tot);
            }
            hix2_kir::kir_lds_barrier();
        }
    }
}

} // namespace

// Persistent B=1 Decode Megakernel: grid=(mega_ctas, 1, 1), block=(256, 1, 1).
extern "C" __global__ __launch_bounds__(256)
void hix2_lfm3_decode_mega_b1_f16(Hix2Lfm3DecodeMegaArgs a) {
    G_CPTR(Hix2Lfm3MegaState) st = reinterpret_cast<G_CPTR(Hix2Lfm3MegaState)>(hix2_uniform_u64<false>(a.state_va));
    G_CPTR(Hix2Lfm3MegaLayerDesc) layers = reinterpret_cast<G_CPTR(Hix2Lfm3MegaLayerDesc)>(st->layers_va);
    G_CPTR(Hix2Lfm3SeqDesc) dsc = reinterpret_cast<G_CPTR(Hix2Lfm3SeqDesc)>(a.seq_desc_va);

    const uint32_t cta = hix2_uniform_u32(static_cast<uint32_t>(blockIdx.x));
    const uint32_t tid = hix2_phase_u32(static_cast<uint32_t>(threadIdx.x));
    const uint32_t wave = tid >> 5;
    const uint32_t lane = tid & 31u;
    const uint32_t mega_ctas = hix2_uniform_u32(st->mega_ctas);
    const uint32_t global_wave = cta * 8u + wave;
    const uint32_t total_waves = mega_ctas * 8u;
    const uint32_t hidden = st->hidden;
    const uint32_t inter = st->inter;
    const float eps = st->eps;

    __shared__ __attribute__((aligned(16))) uint4 s_x[960]; // 15,360 B (up to K=7680)
    __shared__ float s_red[32];
    __shared__ float s_amax_v[8];
    __shared__ uint32_t s_amax_i[8];
    __shared__ uint32_t s_gen;

    if (tid == 0u) s_gen = 0u;
    hix2_kir::kir_lds_barrier();

    const uint64_t slot_off = static_cast<uint64_t>(a.barrier_slot & 1u) * HIX2_MEGA_SYNC_BYTES;
    G_PTR(uint32_t) b_ctr = reinterpret_cast<G_PTR(uint32_t)>(st->barrier_ctr_va + slot_off);
    G_PTR(uint32_t) b_gen = reinterpret_cast<G_PTR(uint32_t)>(st->barrier_gen_va + slot_off);
    auto mega_sync = [&]() {
        hix2_mega_barrier_sync_striped<true, true, false>(b_ctr, b_gen, cta, mega_ctas, &s_gen);
    };

    if (cta == 0u) {
        lfm3_mega_clear_barrier_slot(st->barrier_ctr_va, st->barrier_gen_va, 1u - (a.barrier_slot & 1u), tid);
        if ((a.embed_mask & 1u) != 0u) {
            G_CPTR(uint16_t) emb_row = reinterpret_cast<G_CPTR(uint16_t)>(st->embed_va) + static_cast<uint64_t>(a.in_tok[0]) * hidden;
            lfm3_mega_embed_rmsnorm_row(emb_row, reinterpret_cast<G_CPTR(uint16_t)>(layers[0].op_norm),
                                        reinterpret_cast<G_PTR(uint16_t)>(a.h_va), reinterpret_cast<G_PTR(uint16_t)>(st->n_va),
                                        hidden, eps, tid, s_red);
        } else {
            lfm3_mega_rmsnorm_row(reinterpret_cast<G_CPTR(uint16_t)>(a.h_va), reinterpret_cast<G_CPTR(uint16_t)>(layers[0].op_norm),
                                  nullptr, reinterpret_cast<G_PTR(uint16_t)>(st->n_va), hidden, eps, tid, s_red);
        }
    }
    mega_sync();

    const uint32_t nv4_h = hidden >> 3;
    const uint32_t nv4_i = inter >> 3;
    const uint32_t pos = a.start_pos[0];

    for (uint32_t li = 0u; li < HIX2_LFM3_DESC_LAYERS; ++li) {
        if (hix2_mega_sync_aborted(s_gen)) return;
        const Hix2Lfm3MegaLayerDesc& l = layers[li];

        // Load n[hidden] into s_x on layer 0 only (subsequent layers populate s_x in post_ffn_norm)
        if (li == 0u) {
            G_CPTR(uint4) n4 = reinterpret_cast<G_CPTR(uint4)>(st->n_va);
            if (tid < nv4_h) s_x[tid] = n4[tid];
            hix2_kir::kir_lds_barrier();
        }

        if (l.kind == 0u) {
            // Conv layer: in_proj (3H x H)
            lfm3_mega_b1_gemv_f16<1u>(s_x, l.in_proj, st->bcx_va, 3u * hidden, hidden, cta, mega_ctas, wave, lane, s_red);
            mega_sync();
            if (hix2_mega_sync_aborted(s_gen)) return;

            const uint32_t c = cta * 256u + tid;
            if (c < hidden) {
                lfm3_short_conv_run<7u>(
                    reinterpret_cast<G_CPTR(uint16_t)>(st->bcx_va),
                    reinterpret_cast<G_CPTR(uint16_t)>(l.conv_w),
                    reinterpret_cast<G_PTR(uint16_t)>(dsc[0].conv_state[li]),
                    reinterpret_cast<G_PTR(uint16_t)>(st->t1_va),
                    hidden, 1u, 0u, 1u, a.update_state, c);
            }
            mega_sync();
            if (hix2_mega_sync_aborted(s_gen)) return;

            {
                G_CPTR(uint4) t4 = reinterpret_cast<G_CPTR(uint4)>(st->t1_va);
                if (tid < nv4_h) s_x[tid] = t4[tid];
                hix2_kir::kir_lds_barrier();
            }
            lfm3_mega_b1_gemv_f16<8u>(s_x, l.out_proj, st->ao_va, hidden, hidden, cta, mega_ctas, wave, lane, s_red);
            mega_sync();
            if (hix2_mega_sync_aborted(s_gen)) return;

            lfm3_mega_post_add_rmsnorm_sx(
                reinterpret_cast<G_CPTR(uint16_t)>(st->ao_va),
                reinterpret_cast<G_CPTR(uint16_t)>(l.post_op_norm),
                reinterpret_cast<G_CPTR(uint16_t)>(a.h_va),
                (cta == 0u) ? reinterpret_cast<G_PTR(uint16_t)>(st->n_va) : nullptr,
                reinterpret_cast<G_CPTR(uint16_t)>(l.ffn_norm),
                s_x,
                hidden, eps, tid, s_red);
        } else {
            // Attention layer: fused q, k, v, gate projections sharing n in s_x
            const uint32_t qd = st->n_q * st->head_dim;
            const uint32_t kd = st->n_kv * st->head_dim;
            const uint32_t tot_rows = qd + 2u * kd + st->n_q;
            // Use 4 waves per row (2 rows/CTA) with uniform CTA loop bounds for barrier safety
            {
                const uint32_t half_cta = wave >> 2;
                const uint32_t w_in = wave & 3u;
                const uint32_t th = mega_ctas * 2u;
                const uint32_t chunk = nv4_h / 4u;
                for (uint32_t r_base = cta * 2u; r_base < tot_rows; r_base += th) {
                    const uint32_t r = r_base + half_cta;
                    const bool valid = (r < tot_rows);
                    uint64_t w_base = l.q_proj;
                    uint64_t o_base = st->qb_va;
                    uint32_t rr = r;
                    if (valid) {
                        if (rr >= qd + 2u * kd) {
                            w_base = l.gate_proj;
                            o_base = st->gate_va;
                            rr -= (qd + 2u * kd);
                        } else if (rr >= qd + kd) {
                            w_base = l.v_proj;
                            o_base = st->vb_va;
                            rr -= (qd + kd);
                        } else if (rr >= qd) {
                            w_base = l.k_proj;
                            o_base = st->kb_va;
                            rr -= qd;
                        }
                    }
                    float ws = 0.0f;
                    if (valid) {
                        G_CPTR(uint4) w4 = reinterpret_cast<G_CPTR(uint4)>(w_base) + static_cast<uint64_t>(rr) * nv4_h;
                        const uint32_t p0 = w_in * chunk;
                        const uint32_t p1 = (w_in == 3u) ? nv4_h : (p0 + chunk);
                        float s0 = 0.0f, s1 = 0.0f;
                        uint32_t p = p0;
                        for (; p + 64u <= p1; p += 64u) {
                            const uint4 wv0 = lfm3_mega_load_u4_slc(&w4[p + lane]);
                            const uint4 wv1 = lfm3_mega_load_u4_slc(&w4[p + lane + 32u]);
                            hix2_dot_u4_pair_f16(s_x[p + lane], wv0, s0, s_x[p + lane + 32u], wv1, s1);
                        }
                        for (; p + lane < p1; p += 32u) {
                            s0 = lfm3_mega_dot_u4(s_x[p + lane], lfm3_mega_load_u4_slc(&w4[p + lane]), s0);
                        }
                        ws = hix2_wave_sum_f32(s0 + s1);
                    }
                    if (lane == 0u) s_red[wave] = ws;
                    hix2_kir::kir_lds_barrier();
                    if (valid && w_in == 0u && lane == 0u) {
                        const uint32_t b = half_cta * 4u;
                        reinterpret_cast<G_PTR(uint16_t)>(o_base)[rr] = hix2_f2h_bits(s_red[b] + s_red[b + 1u] + s_red[b + 2u] + s_red[b + 3u]);
                    }
                    hix2_kir::kir_lds_barrier();
                }
            }
            mega_sync();
            if (hix2_mega_sync_aborted(s_gen)) return;

            if (global_wave < st->n_q + 2u * st->n_kv) {
                lfm3_mega_qk_prep_head(
                    reinterpret_cast<G_CPTR(uint16_t)>(st->qb_va),
                    reinterpret_cast<G_CPTR(uint16_t)>(st->kb_va),
                    reinterpret_cast<G_CPTR(uint16_t)>(st->vb_va),
                    reinterpret_cast<G_CPTR(uint16_t)>(l.q_norm),
                    reinterpret_cast<G_CPTR(uint16_t)>(l.k_norm),
                    reinterpret_cast<G_PTR(uint16_t)>(st->qo_va),
                    reinterpret_cast<G_PTR(uint16_t)>(dsc[0].k_cache[li]),
                    reinterpret_cast<G_PTR(uint16_t)>(dsc[0].v_cache[li]),
                    reinterpret_cast<G_CPTR(int32_t)>(dsc[0].block_table),
                    st->page_size, pos, 0u, global_wave, lane,
                    st->n_q, st->n_kv, st->head_dim, l.rope_angles, l.rope_theta, eps, (l.window != 0u) ? st->pad : 0u);
            }
            mega_sync();
            if (hix2_mega_sync_aborted(s_gen)) return;

            const uint32_t lo = (l.window != 0u && pos + 1u > l.window) ? pos + 1u - l.window : 0u;
            const uint32_t len = pos + 1u - lo;
            const uint32_t avail_splits = (mega_ctas >> 2) * 2u;
            const uint32_t max_sp = st->max_attn_splits;
            const uint32_t cap_sp = (avail_splits < max_sp) ? avail_splits : max_sp;
            const uint32_t need_sp = (len + 15u) / 16u;
            uint32_t n_splits = (need_sp < cap_sp) ? need_sp : cap_sp;
            if (n_splits == 0u) n_splits = 1u;

            if (cta < (mega_ctas & ~3u)) {
                const uint32_t kvh = cta & 3u;
                const uint32_t split = (cta >> 2) * 2u + (wave >> 2);
                const uint32_t q_local = wave & 3u;
                if (split < n_splits) {
                    lfm3_mega_attn_split_wave(
                        reinterpret_cast<G_CPTR(uint16_t)>(st->qo_va),
                        reinterpret_cast<G_CPTR(uint16_t)>(dsc[0].k_cache[li]),
                        reinterpret_cast<G_CPTR(uint16_t)>(dsc[0].v_cache[li]),
                        reinterpret_cast<G_CPTR(int32_t)>(dsc[0].block_table),
                        reinterpret_cast<G_PTR(float)>(st->attn_partial_va),
                        st->page_size, pos, l.window, (l.window != 0u) ? st->pad : 0u, 0u, kvh, q_local, split, n_splits, lane, st->n_q, st->n_kv);
                }
            }
            mega_sync();
            if (hix2_mega_sync_aborted(s_gen)) return;

            if (global_wave < st->n_q) {
                lfm3_mega_attn_combine_wave(
                    reinterpret_cast<G_CPTR(float)>(st->attn_partial_va),
                    reinterpret_cast<G_CPTR(uint16_t)>(st->gate_va),
                    reinterpret_cast<G_PTR(uint16_t)>(st->ao_va),
                    0u, global_wave, n_splits, lane, st->n_q);
            }
            mega_sync();
            if (hix2_mega_sync_aborted(s_gen)) return;

            {
                G_CPTR(uint4) a4 = reinterpret_cast<G_CPTR(uint4)>(st->ao_va);
                if (tid < nv4_h) s_x[tid] = a4[tid];
                hix2_kir::kir_lds_barrier();
            }
            lfm3_mega_b1_gemv_f16<8u>(s_x, l.o_proj, st->t1_va, hidden, hidden, cta, mega_ctas, wave, lane, s_red);
            mega_sync();
            if (hix2_mega_sync_aborted(s_gen)) return;

            lfm3_mega_post_add_rmsnorm_sx(
                reinterpret_cast<G_CPTR(uint16_t)>(st->t1_va),
                reinterpret_cast<G_CPTR(uint16_t)>(l.post_op_norm),
                reinterpret_cast<G_CPTR(uint16_t)>(a.h_va),
                (cta == 0u) ? reinterpret_cast<G_PTR(uint16_t)>(st->n_va) : nullptr,
                reinterpret_cast<G_CPTR(uint16_t)>(l.ffn_norm),
                s_x,
                hidden, eps, tid, s_red);
        }
        if (hix2_mega_sync_aborted(s_gen)) return;

        // Fused MLP: w1 + w3 + SwiGLU in registers -> ms[inter] (s_x already populated above)
        {
            G_PTR(uint16_t) ms_p = reinterpret_cast<G_PTR(uint16_t)>(st->ms_va);
            for (uint32_t r = global_wave; r < inter; r += total_waves) {
                G_CPTR(uint4) w1_row = reinterpret_cast<G_CPTR(uint4)>(l.w1) + static_cast<uint64_t>(r) * nv4_h;
                G_CPTR(uint4) w3_row = reinterpret_cast<G_CPTR(uint4)>(l.w3) + static_cast<uint64_t>(r) * nv4_h;
                float a0 = 0.0f, a1 = 0.0f, b0 = 0.0f, b1 = 0.0f;
                for (uint32_t p = 0u; p + 64u <= nv4_h; p += 64u) {
                    const uint4 x0 = s_x[p + lane];
                    const uint4 x1 = s_x[p + lane + 32u];
                    const uint4 w1_0 = lfm3_mega_load_u4_slc(&w1_row[p + lane]);
                    const uint4 w3_0 = lfm3_mega_load_u4_slc(&w3_row[p + lane]);
                    const uint4 w1_1 = lfm3_mega_load_u4_slc(&w1_row[p + lane + 32u]);
                    const uint4 w3_1 = lfm3_mega_load_u4_slc(&w3_row[p + lane + 32u]);
                    hix2_dot_u4_pair_f16(x0, w1_0, a0, x1, w3_1, b1);
                    hix2_dot_u4_pair_f16(x0, w3_0, b0, x1, w1_1, a1);
                }
                float sa = a0 + a1;
                float sb = b0 + b1;
                hix2_wave_sum2_f32(sa, sb);
                if (lane == 0u) {
                    const float ga = hix2_round_f16_f(sa);
                    const float gb = hix2_round_f16_f(sb);
                    ms_p[r] = hix2_f2h_bits((ga / (1.0f + hw_exp2_f32(-ga * HIX2_LOG2E))) * gb);
                }
            }
        }
        mega_sync();
        if (hix2_mega_sync_aborted(s_gen)) return;

        // w2: [hidden, inter]
        {
            G_CPTR(uint4) ms4 = reinterpret_cast<G_CPTR(uint4)>(st->ms_va);
            for (uint32_t i = tid; i < nv4_i; i += 256u) s_x[i] = ms4[i];
            hix2_kir::kir_lds_barrier();
        }
        lfm3_mega_b1_gemv_f16<8u>(s_x, l.w2, st->t1_va, hidden, inter, cta, mega_ctas, wave, lane, s_red);
        mega_sync();
        if (hix2_mega_sync_aborted(s_gen)) return;

        if (li + 1u < HIX2_LFM3_DESC_LAYERS) {
            lfm3_mega_post_add_rmsnorm_sx(
                reinterpret_cast<G_CPTR(uint16_t)>(st->t1_va),
                reinterpret_cast<G_CPTR(uint16_t)>(l.post_ffn_norm),
                reinterpret_cast<G_CPTR(uint16_t)>(st->n_va),
                (cta == 0u) ? reinterpret_cast<G_PTR(uint16_t)>(a.h_va) : nullptr,
                reinterpret_cast<G_CPTR(uint16_t)>(layers[li + 1u].op_norm),
                s_x,
                hidden, eps, tid, s_red);
        } else if (a.do_head != 0u) {
            lfm3_mega_post_add_rmsnorm_sx(
                reinterpret_cast<G_CPTR(uint16_t)>(st->t1_va),
                reinterpret_cast<G_CPTR(uint16_t)>(l.post_ffn_norm),
                reinterpret_cast<G_CPTR(uint16_t)>(st->n_va),
                (cta == 0u) ? reinterpret_cast<G_PTR(uint16_t)>(a.h_va) : nullptr,
                reinterpret_cast<G_CPTR(uint16_t)>(st->embed_norm_va),
                s_x,
                hidden, eps, tid, s_red);
        } else if (cta == 0u) {
            lfm3_mega_rmsnorm_row(
                reinterpret_cast<G_CPTR(uint16_t)>(st->t1_va),
                reinterpret_cast<G_CPTR(uint16_t)>(l.post_ffn_norm),
                reinterpret_cast<G_CPTR(uint16_t)>(st->n_va),
                reinterpret_cast<G_PTR(uint16_t)>(a.h_va),
                hidden, eps, tid, s_red);
        }
    }

    if (a.do_head == 0u || hix2_mega_sync_aborted(s_gen)) return;

    // lm_head + argmax (s_x already holds embed_norm(h) from final post_ffn_norm)
    const uint32_t vocab = st->vocab_size;
    G_PTR(float) logits_p = (a.do_head == 2u) ? reinterpret_cast<G_PTR(float)>(st->logits_va) : nullptr;
    float bv = -1.0e30f;
    uint32_t bi = 0xFFFFFFFFu;
    for (uint32_t r = global_wave; r < vocab; r += total_waves) {
        G_CPTR(uint4) w4 = reinterpret_cast<G_CPTR(uint4)>(st->embed_va) + static_cast<uint64_t>(r) * nv4_h;
        float s0 = 0.0f, s1 = 0.0f;
        uint32_t p = 0u;
        for (; p + 128u <= nv4_h; p += 128u) {
            const uint4 wv0 = lfm3_mega_load_u4_slc(&w4[p + lane]);
            const uint4 wv1 = lfm3_mega_load_u4_slc(&w4[p + lane + 32u]);
            const uint4 wv2 = lfm3_mega_load_u4_slc(&w4[p + lane + 64u]);
            const uint4 wv3 = lfm3_mega_load_u4_slc(&w4[p + lane + 96u]);
            const uint4 x0 = s_x[p + lane];
            const uint4 x1 = s_x[p + lane + 32u];
            const uint4 x2 = s_x[p + lane + 64u];
            const uint4 x3 = s_x[p + lane + 96u];
            hix2_dot_u4_pair_f16(x0, wv0, s0, x1, wv1, s1);
            hix2_dot_u4_pair_f16(x2, wv2, s0, x3, wv3, s1);
        }
        for (; p + 64u <= nv4_h; p += 64u) {
            hix2_dot_u4_pair_f16(
                s_x[p + lane], lfm3_mega_load_u4_slc(&w4[p + lane]), s0,
                s_x[p + lane + 32u], lfm3_mega_load_u4_slc(&w4[p + lane + 32u]), s1);
        }
        const float tot = hix2_wave_sum_f32(s0 + s1);
        if (lane == 0u) {
            if (logits_p != nullptr) logits_p[r] = tot;
            if (tot > bv || (tot == bv && r < bi)) {
                bv = tot;
                bi = r;
            }
        }
    }
    if (lane == 0u) {
        s_amax_v[wave] = bv;
        s_amax_i[wave] = bi;
    }
    hix2_kir::kir_lds_barrier();
    if (wave == 0u) {
        float wv = (lane < 8u) ? s_amax_v[lane] : -1.0e30f;
        uint32_t wi = (lane < 8u) ? s_amax_i[lane] : 0xFFFFFFFFu;
        hix2_argmax_step<4>(wv, wi);
        hix2_argmax_step<2>(wv, wi);
        hix2_argmax_step<1>(wv, wi);
        if (lane == 0u) {
            reinterpret_cast<G_PTR(float)>(st->argmax_val_va)[cta] = wv;
            reinterpret_cast<G_PTR(uint32_t)>(st->argmax_idx_va)[cta] = wi;
        }
    }
    mega_sync();
    if (hix2_mega_sync_aborted(s_gen)) return;
    if (cta == 0u && wave == 0u) {
        G_CPTR(float) av = reinterpret_cast<G_CPTR(float)>(st->argmax_val_va);
        G_CPTR(uint32_t) ai = reinterpret_cast<G_CPTR(uint32_t)>(st->argmax_idx_va);
        float gb = -1.0e30f;
        uint32_t gi = 0xFFFFFFFFu;
        for (uint32_t c = lane; c < mega_ctas; c += 32u) {
            const float v = av[c];
            const uint32_t idx = ai[c];
            if (v > gb || (v == gb && idx < gi)) { gb = v; gi = idx; }
        }
        hix2_argmax_step<16>(gb, gi);
        hix2_argmax_step<8>(gb, gi);
        hix2_argmax_step<4>(gb, gi);
        hix2_argmax_step<2>(gb, gi);
        hix2_argmax_step<1>(gb, gi);
        if (lane == 0u) {
            reinterpret_cast<G_PTR(uint32_t)>(st->out_tok_va)[0] = gi;
        }
    }
}

// Persistent Batched Decode Megakernel (B = 2..16): grid=(mega_ctas, 1, 1), block=(256, 1, 1).
namespace {

template <uint32_t StripB, bool PreloadK>
__device__ __forceinline__ void lfm3_mega_batch_gemv(
    uint4* s_xb,
    uint64_t x_va,
    uint32_t ldx,
    uint64_t w_va,
    uint64_t out_va,
    uint32_t ldo,
    uint32_t B,
    uint32_t n_rows,
    uint32_t k_cols,
    uint32_t cta,
    uint32_t tid,
    uint32_t wave,
    uint32_t total_waves,
    uint32_t lane) {
    const uint32_t n_v4 = k_cols >> 3;
    G_CPTR(uint16_t) x_base = reinterpret_cast<G_CPTR(uint16_t)>(x_va);
    G_PTR(uint16_t) out_base = reinterpret_cast<G_PTR(uint16_t)>(out_va);
    if constexpr (PreloadK) {
        const uint32_t total_items = B * n_v4;
        for (uint32_t idx = tid; idx < total_items; idx += 256u) {
            const uint32_t b = idx >> 8;
            const uint32_t lv = idx & 255u;
            s_xb[b * 256u + lv] = reinterpret_cast<G_CPTR(uint4)>(x_base + static_cast<uint64_t>(b) * ldx)[lv];
        }
        hix2_kir::kir_lds_barrier();
        for (uint32_t r0 = cta * 8u; r0 < n_rows; r0 += total_waves) {
            const uint32_t r = r0 + wave;
            if (r < n_rows) {
                G_CPTR(uint4) w4 = reinterpret_cast<G_CPTR(uint4)>(w_va) + static_cast<uint64_t>(r) * n_v4;
                float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
                uint32_t p = lane;
                for (; p + 32u < n_v4; p += 64u) {
                    const uint4 wv0 = lfm3_mega_load_u4_slc(&w4[p]);
                    const uint4 wv1 = lfm3_mega_load_u4_slc(&w4[p + 32u]);
#pragma unroll
                    for (uint32_t b = 0u; b < 4u; ++b) {
                        if (b < B) {
                            acc[b] = lfm3_mega_dot_u4(s_xb[b * 256u + p], wv0, acc[b]);
                            acc[b] = lfm3_mega_dot_u4(s_xb[b * 256u + p + 32u], wv1, acc[b]);
                        }
                    }
                }
                for (; p < n_v4; p += 32u) {
                    const uint4 wv = lfm3_mega_load_u4_slc(&w4[p]);
#pragma unroll
                    for (uint32_t b = 0u; b < 4u; ++b) {
                        if (b < B) acc[b] = lfm3_mega_dot_u4(s_xb[b * 256u + p], wv, acc[b]);
                    }
                }
#pragma unroll
                for (uint32_t b = 0u; b < 4u; ++b) {
                    if (b < B) {
                        const float tot = hix2_wave_sum_f32(acc[b]);
                        if (lane == 0u) out_base[static_cast<uint64_t>(b) * ldo + r] = hix2_f2h_bits(tot);
                    }
                }
            }
        }
        hix2_kir::kir_lds_barrier();
        return;
    } else {
        constexpr uint32_t ChkV4 = (StripB == 4u) ? 256u : 128u;
        for (uint32_t b0 = 0u; b0 < B; b0 += StripB) {
            const uint32_t bc = (B - b0 > StripB) ? StripB : (B - b0);
            for (uint32_t r0 = cta * 8u; r0 < n_rows; r0 += total_waves) {
                const uint32_t r = r0 + wave;
                const bool valid = (r < n_rows);
                G_CPTR(uint4) w4 = reinterpret_cast<G_CPTR(uint4)>(w_va) + static_cast<uint64_t>(r) * n_v4;
                float acc[StripB];
#pragma unroll
                for (uint32_t b = 0u; b < StripB; ++b) acc[b] = 0.0f;
                for (uint32_t k_off = 0u; k_off < n_v4; k_off += ChkV4) {
                    const uint32_t chk_v4 = (n_v4 - k_off > ChkV4) ? ChkV4 : (n_v4 - k_off);
                    const uint32_t items = bc * chk_v4;
                    for (uint32_t idx = tid; idx < items; idx += 256u) {
                        const uint32_t b = idx / chk_v4;
                        const uint32_t lv = idx % chk_v4;
                        s_xb[b * ChkV4 + lv] = reinterpret_cast<G_CPTR(uint4)>(x_base + static_cast<uint64_t>(b0 + b) * ldx)[k_off + lv];
                    }
                    hix2_kir::kir_lds_barrier();
                    if (valid) {
                        for (uint32_t j = 0u; j < chk_v4; j += 32u) {
                            const uint4 wv = lfm3_mega_load_u4_slc(&w4[k_off + j + lane]);
#pragma unroll
                            for (uint32_t b = 0u; b < StripB; b += 2u) {
                                const bool ok0 = (b < bc);
                                const bool ok1 = (b + 1u < StripB) && (b + 1u < bc);
                                if (ok0 && ok1) {
                                    hix2_dot_u4_pair_f16(
                                        s_xb[b * ChkV4 + j + lane], wv, acc[b],
                                        s_xb[(b + 1u) * ChkV4 + j + lane], wv, acc[b + 1u]);
                                } else if (ok0) {
                                    acc[b] = lfm3_mega_dot_u4(s_xb[b * ChkV4 + j + lane], wv, acc[b]);
                                }
                            }
                        }
                    }
                    hix2_kir::kir_lds_barrier();
                }
                if (valid) {
#pragma unroll
                    for (uint32_t b = 0u; b < StripB; ++b) {
                        if (b < bc) {
                            const float tot = hix2_wave_sum_f32(acc[b]);
                            if (lane == 0u) out_base[static_cast<uint64_t>(b0 + b) * ldo + r] = hix2_f2h_bits(tot);
                        }
                    }
                }
            }
        }
    }
}

template <uint32_t StripB>
__device__ __forceinline__ void lfm3_decode_mega_batch_impl(Hix2Lfm3DecodeMegaArgs a) {
    G_CPTR(Hix2Lfm3MegaState) st = reinterpret_cast<G_CPTR(Hix2Lfm3MegaState)>(hix2_uniform_u64<false>(a.state_va));
    G_CPTR(Hix2Lfm3MegaLayerDesc) layers = reinterpret_cast<G_CPTR(Hix2Lfm3MegaLayerDesc)>(st->layers_va);
    G_CPTR(Hix2Lfm3SeqDesc) dsc = reinterpret_cast<G_CPTR(Hix2Lfm3SeqDesc)>(a.seq_desc_va);

    const uint32_t B = hix2_uniform_u32(a.batch_n);
    if (B == 0u || B > HIX2_LFM3_MEGA_MAX_B) return;
    const uint32_t cta = hix2_uniform_u32(static_cast<uint32_t>(blockIdx.x));
    const uint32_t tid = hix2_phase_u32(static_cast<uint32_t>(threadIdx.x));
    const uint32_t wave = tid >> 5;
    const uint32_t lane = tid & 31u;
    const uint32_t mega_ctas = hix2_uniform_u32(st->mega_ctas);
    const uint32_t global_wave = cta * 8u + wave;
    const uint32_t total_waves = mega_ctas * 8u;
    const uint32_t hidden = st->hidden;
    const uint32_t inter = st->inter;
    const float eps = st->eps;

    __shared__ __attribute__((aligned(16))) uint4 s_xb[1024]; // 16,384 B (4x2048 f16 or 8x1024 f16)
    __shared__ uint32_t s_in_tok[16];
    __shared__ uint32_t s_pos[16];
    __shared__ float s_red[32];
    __shared__ float s_amax_v[8];
    __shared__ uint32_t s_amax_i[8];
    __shared__ uint32_t s_gen;

    if (tid == 0u) s_gen = 0u;
    if (tid < 16u) {
        s_in_tok[tid] = a.in_tok[tid];
        s_pos[tid] = a.start_pos[tid];
    }
    hix2_kir::kir_lds_barrier();

    const uint64_t slot_off = static_cast<uint64_t>(a.barrier_slot & 1u) * HIX2_MEGA_SYNC_BYTES;
    G_PTR(uint32_t) b_ctr = reinterpret_cast<G_PTR(uint32_t)>(st->barrier_ctr_va + slot_off);
    G_PTR(uint32_t) b_gen = reinterpret_cast<G_PTR(uint32_t)>(st->barrier_gen_va + slot_off);
    auto mega_sync = [&]() {
        hix2_mega_barrier_sync_striped<true, true, false>(b_ctr, b_gen, cta, mega_ctas, &s_gen);
    };

    if (cta == 0u) {
        lfm3_mega_clear_barrier_slot(st->barrier_ctr_va, st->barrier_gen_va, 1u - (a.barrier_slot & 1u), tid);
    }
    for (uint32_t sq = cta; sq < B; sq += mega_ctas) {
        G_PTR(uint16_t) h_row = reinterpret_cast<G_PTR(uint16_t)>(a.h_va) + static_cast<uint64_t>(sq) * hidden;
        G_PTR(uint16_t) n_row = reinterpret_cast<G_PTR(uint16_t)>(st->n_va) + static_cast<uint64_t>(sq) * hidden;
        if ((a.embed_mask & (1u << sq)) != 0u) {
            G_CPTR(uint16_t) emb_row = reinterpret_cast<G_CPTR(uint16_t)>(st->embed_va) + static_cast<uint64_t>(s_in_tok[sq]) * hidden;
            lfm3_mega_embed_rmsnorm_row(emb_row, reinterpret_cast<G_CPTR(uint16_t)>(layers[0].op_norm), h_row, n_row, hidden, eps, tid, s_red);
        } else {
            lfm3_mega_rmsnorm_row(h_row, reinterpret_cast<G_CPTR(uint16_t)>(layers[0].op_norm), nullptr, n_row, hidden, eps, tid, s_red);
        }
    }
    mega_sync();

    const uint32_t nv4_h = hidden >> 3;
    const uint32_t nv4_i = inter >> 3;
    // RDNA1 has fewer physical SGPRs per wave than RDNA2/RDNA3; avoid preloading all 4 StripB rows
    // simultaneously on L3-less targets to keep hix2_lfm3_decode_mega_b4_f16 at 0 SGPR spills.
    constexpr bool kPreloadAllB = (StripB == 4u) && hix2_kir::kTargetArch.has_mall();

    for (uint32_t li = 0u; li < HIX2_LFM3_DESC_LAYERS; ++li) {
        if (hix2_mega_sync_aborted(s_gen)) return;
        const Hix2Lfm3MegaLayerDesc& l = layers[li];

        if (l.kind == 0u) {
            lfm3_mega_batch_gemv<StripB, kPreloadAllB>(s_xb, st->n_va, hidden, l.in_proj, st->bcx_va, 3u * hidden, B, 3u * hidden, hidden, cta, tid, wave, total_waves, lane);
            mega_sync();
            if (hix2_mega_sync_aborted(s_gen)) return;

            for (uint32_t idx = cta * 256u + tid; idx < B * hidden; idx += mega_ctas * 256u) {
                const uint32_t sq = idx / hidden;
                const uint32_t c = idx % hidden;
                lfm3_short_conv_run<7u>(
                    reinterpret_cast<G_CPTR(uint16_t)>(st->bcx_va) + static_cast<uint64_t>(sq) * 3u * hidden,
                    reinterpret_cast<G_CPTR(uint16_t)>(l.conv_w),
                    reinterpret_cast<G_PTR(uint16_t)>(dsc[sq].conv_state[li]),
                    reinterpret_cast<G_PTR(uint16_t)>(st->t1_va) + static_cast<uint64_t>(sq) * hidden,
                    hidden, 1u, 0u, 1u, a.update_state, c);
            }
            mega_sync();
            if (hix2_mega_sync_aborted(s_gen)) return;

            lfm3_mega_batch_gemv<StripB, kPreloadAllB>(s_xb, st->t1_va, hidden, l.out_proj, st->ao_va, hidden, B, hidden, hidden, cta, tid, wave, total_waves, lane);
            mega_sync();
            if (hix2_mega_sync_aborted(s_gen)) return;

            for (uint32_t sq = cta; sq < B; sq += mega_ctas) {
                lfm3_mega_post_add_rmsnorm_row(
                    reinterpret_cast<G_CPTR(uint16_t)>(st->ao_va) + static_cast<uint64_t>(sq) * hidden,
                    reinterpret_cast<G_CPTR(uint16_t)>(l.post_op_norm),
                    reinterpret_cast<G_PTR(uint16_t)>(a.h_va) + static_cast<uint64_t>(sq) * hidden,
                    reinterpret_cast<G_CPTR(uint16_t)>(l.ffn_norm),
                    reinterpret_cast<G_PTR(uint16_t)>(st->n_va) + static_cast<uint64_t>(sq) * hidden,
                    hidden, eps, tid, s_red);
            }
            mega_sync();
        } else {
            const uint32_t qd = st->n_q * st->head_dim;
            const uint32_t kd = st->n_kv * st->head_dim;
            const uint32_t tot_rows = qd + 2u * kd + st->n_q;
            G_CPTR(uint16_t) n_base = reinterpret_cast<G_CPTR(uint16_t)>(st->n_va);
            if constexpr (kPreloadAllB) {
                const uint32_t total_items = B * nv4_h;
                for (uint32_t idx = tid; idx < total_items; idx += 256u) {
                    const uint32_t b = idx >> 8;
                    const uint32_t lv = idx & 255u;
                    s_xb[b * 256u + lv] = reinterpret_cast<G_CPTR(uint4)>(n_base + static_cast<uint64_t>(b) * hidden)[lv];
                }
                hix2_kir::kir_lds_barrier();
                for (uint32_t r0 = cta * 8u; r0 < tot_rows; r0 += total_waves) {
                    const uint32_t r = r0 + wave;
                    if (r < tot_rows) {
                        uint64_t w_base = l.q_proj;
                        uint64_t o_base = st->qb_va;
                        uint32_t ldo = qd;
                        uint32_t rr = r;
                        if (rr >= qd + 2u * kd) {
                            w_base = l.gate_proj; o_base = st->gate_va; ldo = st->n_q; rr -= (qd + 2u * kd);
                        } else if (rr >= qd + kd) {
                            w_base = l.v_proj; o_base = st->vb_va; ldo = kd; rr -= (qd + kd);
                        } else if (rr >= qd) {
                            w_base = l.k_proj; o_base = st->kb_va; ldo = kd; rr -= qd;
                        }
                        G_CPTR(uint4) w4 = reinterpret_cast<G_CPTR(uint4)>(w_base) + static_cast<uint64_t>(rr) * nv4_h;
                        float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
                        for (uint32_t p = lane; p < nv4_h; p += 32u) {
                            const uint4 wv = lfm3_mega_load_u4_slc(&w4[p]);
#pragma unroll
                            for (uint32_t b = 0u; b < 4u; ++b) {
                                if (b < B) acc[b] = lfm3_mega_dot_u4(s_xb[b * 256u + p], wv, acc[b]);
                            }
                        }
                        G_PTR(uint16_t) out_p = reinterpret_cast<G_PTR(uint16_t)>(o_base);
#pragma unroll
                        for (uint32_t b = 0u; b < 4u; ++b) {
                            if (b < B) {
                                const float tot = hix2_wave_sum_f32(acc[b]);
                                if (lane == 0u) out_p[static_cast<uint64_t>(b) * ldo + rr] = hix2_f2h_bits(tot);
                            }
                        }
                    }
                }
                hix2_kir::kir_lds_barrier();
            } else {
                for (uint32_t b0 = 0u; b0 < B; b0 += 8u) {
                    const uint32_t bc = (B - b0 > 8u) ? 8u : (B - b0);
                    for (uint32_t r0 = cta * 8u; r0 < tot_rows; r0 += total_waves) {
                        const uint32_t r = r0 + wave;
                        const bool valid = (r < tot_rows);
                        uint64_t w_base = l.q_proj;
                        uint64_t o_base = st->qb_va;
                        uint32_t ldo = qd;
                        uint32_t rr = r;
                        if (valid) {
                            if (rr >= qd + 2u * kd) {
                                w_base = l.gate_proj; o_base = st->gate_va; ldo = st->n_q; rr -= (qd + 2u * kd);
                            } else if (rr >= qd + kd) {
                                w_base = l.v_proj; o_base = st->vb_va; ldo = kd; rr -= (qd + kd);
                            } else if (rr >= qd) {
                                w_base = l.k_proj; o_base = st->kb_va; ldo = kd; rr -= qd;
                            }
                        }
                        G_CPTR(uint4) w4 = reinterpret_cast<G_CPTR(uint4)>(w_base) + static_cast<uint64_t>(rr) * nv4_h;
                        float acc[8];
#pragma unroll
                        for (uint32_t b = 0u; b < 8u; ++b) acc[b] = 0.0f;
                        for (uint32_t k_off = 0u; k_off < nv4_h; k_off += 128u) {
                            const uint32_t sub_items = bc * 128u;
                            for (uint32_t idx = tid; idx < sub_items; idx += 256u) {
                                const uint32_t b = idx >> 7;
                                const uint32_t lv = idx & 127u;
                                s_xb[b * 128u + lv] = reinterpret_cast<G_CPTR(uint4)>(n_base + static_cast<uint64_t>(b0 + b) * hidden)[k_off + lv];
                            }
                            hix2_kir::kir_lds_barrier();
                            if (valid) {
                                for (uint32_t j = 0u; j < 128u; j += 32u) {
                                    const uint4 wv = lfm3_mega_load_u4_slc(&w4[k_off + j + lane]);
#pragma unroll
                                    for (uint32_t b = 0u; b < 8u; ++b) {
                                        if (b < bc) acc[b] = lfm3_mega_dot_u4(s_xb[b * 128u + j + lane], wv, acc[b]);
                                    }
                                }
                            }
                            hix2_kir::kir_lds_barrier();
                        }
                        if (valid) {
                            G_PTR(uint16_t) out_p = reinterpret_cast<G_PTR(uint16_t)>(o_base);
#pragma unroll
                            for (uint32_t b = 0u; b < 8u; ++b) {
                                if (b < bc) {
                                    const float tot = hix2_wave_sum_f32(acc[b]);
                                    if (lane == 0u) out_p[static_cast<uint64_t>(b0 + b) * ldo + rr] = hix2_f2h_bits(tot);
                                }
                            }
                        }
                    }
                }
            }
            mega_sync();
            if (hix2_mega_sync_aborted(s_gen)) return;

            const uint32_t heads_per_seq = st->n_q + 2u * st->n_kv;
            for (uint32_t gw = global_wave; gw < B * heads_per_seq; gw += total_waves) {
                const uint32_t sq = gw / heads_per_seq;
                const uint32_t hh = gw % heads_per_seq;
                lfm3_mega_qk_prep_head(
                    reinterpret_cast<G_CPTR(uint16_t)>(st->qb_va),
                    reinterpret_cast<G_CPTR(uint16_t)>(st->kb_va),
                    reinterpret_cast<G_CPTR(uint16_t)>(st->vb_va),
                    reinterpret_cast<G_CPTR(uint16_t)>(l.q_norm),
                    reinterpret_cast<G_CPTR(uint16_t)>(l.k_norm),
                    reinterpret_cast<G_PTR(uint16_t)>(st->qo_va),
                    reinterpret_cast<G_PTR(uint16_t)>(dsc[sq].k_cache[li]),
                    reinterpret_cast<G_PTR(uint16_t)>(dsc[sq].v_cache[li]),
                    reinterpret_cast<G_CPTR(int32_t)>(dsc[sq].block_table),
                    st->page_size, s_pos[sq], sq, hh, lane,
                    st->n_q, st->n_kv, st->head_dim, l.rope_angles, l.rope_theta, eps, (l.window != 0u) ? st->pad : 0u);
            }
            mega_sync();
            if (hix2_mega_sync_aborted(s_gen)) return;

            const uint32_t n_pairs = B * st->n_kv;
            uint32_t splits_per_pair = (mega_ctas * 2u) / n_pairs;
            if (splits_per_pair == 0u) splits_per_pair = 1u;
            if (splits_per_pair > st->max_attn_splits) splits_per_pair = st->max_attn_splits;
            const uint32_t total_tasks = n_pairs * splits_per_pair;
            for (uint32_t task = cta * 2u + (wave >> 2); task < total_tasks; task += mega_ctas * 2u) {
                const uint32_t pair = task / splits_per_pair;
                const uint32_t split = task % splits_per_pair;
                const uint32_t sq = pair / st->n_kv;
                const uint32_t kvh = pair % st->n_kv;
                const uint32_t q_local = wave & 3u;
                lfm3_mega_attn_split_wave(
                    reinterpret_cast<G_CPTR(uint16_t)>(st->qo_va),
                    reinterpret_cast<G_CPTR(uint16_t)>(dsc[sq].k_cache[li]),
                    reinterpret_cast<G_CPTR(uint16_t)>(dsc[sq].v_cache[li]),
                    reinterpret_cast<G_CPTR(int32_t)>(dsc[sq].block_table),
                    reinterpret_cast<G_PTR(float)>(st->attn_partial_va),
                    st->page_size, s_pos[sq], l.window, (l.window != 0u) ? st->pad : 0u, sq, kvh, q_local, split, splits_per_pair, lane, st->n_q, st->n_kv);
            }
            mega_sync();
            if (hix2_mega_sync_aborted(s_gen)) return;

            for (uint32_t gw = global_wave; gw < B * st->n_q; gw += total_waves) {
                const uint32_t sq = gw / st->n_q;
                const uint32_t h_idx = gw % st->n_q;
                lfm3_mega_attn_combine_wave(
                    reinterpret_cast<G_CPTR(float)>(st->attn_partial_va),
                    reinterpret_cast<G_CPTR(uint16_t)>(st->gate_va),
                    reinterpret_cast<G_PTR(uint16_t)>(st->ao_va),
                    sq, h_idx, splits_per_pair, lane, st->n_q);
            }
            mega_sync();
            if (hix2_mega_sync_aborted(s_gen)) return;

            lfm3_mega_batch_gemv<StripB, kPreloadAllB>(s_xb, st->ao_va, hidden, l.o_proj, st->t1_va, hidden, B, hidden, hidden, cta, tid, wave, total_waves, lane);
            mega_sync();
            if (hix2_mega_sync_aborted(s_gen)) return;

            for (uint32_t sq = cta; sq < B; sq += mega_ctas) {
                lfm3_mega_post_add_rmsnorm_row(
                    reinterpret_cast<G_CPTR(uint16_t)>(st->t1_va) + static_cast<uint64_t>(sq) * hidden,
                    reinterpret_cast<G_CPTR(uint16_t)>(l.post_op_norm),
                    reinterpret_cast<G_PTR(uint16_t)>(a.h_va) + static_cast<uint64_t>(sq) * hidden,
                    reinterpret_cast<G_CPTR(uint16_t)>(l.ffn_norm),
                    reinterpret_cast<G_PTR(uint16_t)>(st->n_va) + static_cast<uint64_t>(sq) * hidden,
                    hidden, eps, tid, s_red);
            }
            mega_sync();
        }
        if (hix2_mega_sync_aborted(s_gen)) return;

        // Fused batched w1 + w3 + SwiGLU
        {
            G_CPTR(uint16_t) n_base = reinterpret_cast<G_CPTR(uint16_t)>(st->n_va);
            G_PTR(uint16_t) ms_base = reinterpret_cast<G_PTR(uint16_t)>(st->ms_va);
            if constexpr (kPreloadAllB) {
                const uint32_t total_items = B * nv4_h;
                for (uint32_t idx = tid; idx < total_items; idx += 256u) {
                    const uint32_t b = idx >> 8;
                    const uint32_t lv = idx & 255u;
                    s_xb[b * 256u + lv] = reinterpret_cast<G_CPTR(uint4)>(n_base + static_cast<uint64_t>(b) * hidden)[lv];
                }
                hix2_kir::kir_lds_barrier();
                for (uint32_t r0 = cta * 8u; r0 < inter; r0 += total_waves) {
                    const uint32_t r = r0 + wave;
                    if (r < inter) {
                        G_CPTR(uint4) w1_row = reinterpret_cast<G_CPTR(uint4)>(l.w1) + static_cast<uint64_t>(r) * nv4_h;
                        G_CPTR(uint4) w3_row = reinterpret_cast<G_CPTR(uint4)>(l.w3) + static_cast<uint64_t>(r) * nv4_h;
                        float a_acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
                        float b_acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
                        for (uint32_t p = lane; p < nv4_h; p += 32u) {
                            const uint4 wv1 = lfm3_mega_load_u4_slc(&w1_row[p]);
                            const uint4 wv3 = lfm3_mega_load_u4_slc(&w3_row[p]);
#pragma unroll
                            for (uint32_t b = 0u; b < 4u; ++b) {
                                if (b < B) {
                                    const uint4 xv = s_xb[b * 256u + p];
                                    hix2_kir::kir_dot_u4_pair_f16(xv, wv1, a_acc[b], xv, wv3, b_acc[b]);
                                }
                            }
                        }
#pragma unroll
                        for (uint32_t b = 0u; b < 4u; ++b) {
                            if (b < B) {
                                const float sa = hix2_wave_sum_f32(a_acc[b]);
                                const float sb = hix2_wave_sum_f32(b_acc[b]);
                                if (lane == 0u) {
                                    const float ga = hix2_round_f16_f(sa);
                                    const float gb = hix2_round_f16_f(sb);
                                    ms_base[static_cast<uint64_t>(b) * inter + r] = hix2_f2h_bits((ga / (1.0f + hw_exp2_f32(-ga * HIX2_LOG2E))) * gb);
                                }
                            }
                        }
                    }
                }
                hix2_kir::kir_lds_barrier();
            } else {
                for (uint32_t b0 = 0u; b0 < B; b0 += 8u) {
                    const uint32_t bc = (B - b0 > 8u) ? 8u : (B - b0);
                    for (uint32_t r0 = cta * 8u; r0 < inter; r0 += total_waves) {
                        const uint32_t r = r0 + wave;
                        const bool valid = (r < inter);
                        G_CPTR(uint4) w1_row = reinterpret_cast<G_CPTR(uint4)>(l.w1) + static_cast<uint64_t>(r) * nv4_h;
                        G_CPTR(uint4) w3_row = reinterpret_cast<G_CPTR(uint4)>(l.w3) + static_cast<uint64_t>(r) * nv4_h;
                        float a_acc[8], b_acc[8];
#pragma unroll
                        for (uint32_t b = 0u; b < 8u; ++b) { a_acc[b] = 0.0f; b_acc[b] = 0.0f; }
                        for (uint32_t k_off = 0u; k_off < nv4_h; k_off += 128u) {
                            const uint32_t sub_items = bc * 128u;
                            for (uint32_t idx = tid; idx < sub_items; idx += 256u) {
                                const uint32_t b = idx >> 7;
                                const uint32_t lv = idx & 127u;
                                s_xb[b * 128u + lv] = reinterpret_cast<G_CPTR(uint4)>(n_base + static_cast<uint64_t>(b0 + b) * hidden)[k_off + lv];
                            }
                            hix2_kir::kir_lds_barrier();
                            if (valid) {
                                for (uint32_t j = 0u; j < 128u; j += 32u) {
                                    const uint4 wv1 = lfm3_mega_load_u4_slc(&w1_row[k_off + j + lane]);
                                    const uint4 wv3 = lfm3_mega_load_u4_slc(&w3_row[k_off + j + lane]);
#pragma unroll
                                    for (uint32_t b = 0u; b < 8u; ++b) {
                                        if (b < bc) {
                                            const uint4 xv = s_xb[b * 128u + j + lane];
                                            hix2_kir::kir_dot_u4_pair_f16(xv, wv1, a_acc[b], xv, wv3, b_acc[b]);
                                        }
                                    }
                                }
                            }
                            hix2_kir::kir_lds_barrier();
                        }
                        if (valid) {
#pragma unroll
                            for (uint32_t b = 0u; b < 8u; ++b) {
                                if (b < bc) {
                                    const float sa = hix2_wave_sum_f32(a_acc[b]);
                                    const float sb = hix2_wave_sum_f32(b_acc[b]);
                                    if (lane == 0u) {
                                        const float ga = hix2_round_f16_f(sa);
                                        const float gb = hix2_round_f16_f(sb);
                                        ms_base[static_cast<uint64_t>(b0 + b) * inter + r] = hix2_f2h_bits((ga / (1.0f + hw_exp2_f32(-ga * HIX2_LOG2E))) * gb);
                                    }
                                }
                            }
                        }
                    }
                }
            }
        }
        mega_sync();
        if (hix2_mega_sync_aborted(s_gen)) return;

        lfm3_mega_batch_gemv<StripB, false>(s_xb, st->ms_va, inter, l.w2, st->t1_va, hidden, B, hidden, inter, cta, tid, wave, total_waves, lane);
        mega_sync();
        if (hix2_mega_sync_aborted(s_gen)) return;

        for (uint32_t sq = cta; sq < B; sq += mega_ctas) {
            G_CPTR(uint16_t) t_row = reinterpret_cast<G_CPTR(uint16_t)>(st->t1_va) + static_cast<uint64_t>(sq) * hidden;
            G_PTR(uint16_t) h_row = reinterpret_cast<G_PTR(uint16_t)>(a.h_va) + static_cast<uint64_t>(sq) * hidden;
            G_PTR(uint16_t) n_row = reinterpret_cast<G_PTR(uint16_t)>(st->n_va) + static_cast<uint64_t>(sq) * hidden;
            if (li + 1u < HIX2_LFM3_DESC_LAYERS) {
                lfm3_mega_post_add_rmsnorm_row(t_row, reinterpret_cast<G_CPTR(uint16_t)>(l.post_ffn_norm), h_row, reinterpret_cast<G_CPTR(uint16_t)>(layers[li + 1u].op_norm), n_row, hidden, eps, tid, s_red);
            } else if (a.do_head != 0u) {
                lfm3_mega_post_add_rmsnorm_row(t_row, reinterpret_cast<G_CPTR(uint16_t)>(l.post_ffn_norm), h_row, reinterpret_cast<G_CPTR(uint16_t)>(st->embed_norm_va), n_row, hidden, eps, tid, s_red);
            } else {
                lfm3_mega_rmsnorm_row(t_row, reinterpret_cast<G_CPTR(uint16_t)>(l.post_ffn_norm), h_row, h_row, hidden, eps, tid, s_red);
            }
        }
        if (li + 1u < HIX2_LFM3_DESC_LAYERS || a.do_head != 0u) {
            mega_sync();
        }
    }

    if (a.do_head == 0u || hix2_mega_sync_aborted(s_gen)) return;

    const uint32_t vocab = st->vocab_size;
    G_CPTR(uint16_t) n_base = reinterpret_cast<G_CPTR(uint16_t)>(st->n_va);
    G_PTR(float) logits_base = (a.do_head == 2u) ? reinterpret_cast<G_PTR(float)>(st->logits_va) : nullptr;
    if constexpr (kPreloadAllB) {
        const uint32_t total_items = B * nv4_h;
        for (uint32_t idx = tid; idx < total_items; idx += 256u) {
            const uint32_t b = idx >> 8;
            const uint32_t lv = idx & 255u;
            s_xb[b * 256u + lv] = reinterpret_cast<G_CPTR(uint4)>(n_base + static_cast<uint64_t>(b) * hidden)[lv];
        }
        hix2_kir::kir_lds_barrier();
        float bv[4] = {-1.0e30f, -1.0e30f, -1.0e30f, -1.0e30f};
        uint32_t bi[4] = {0xFFFFFFFFu, 0xFFFFFFFFu, 0xFFFFFFFFu, 0xFFFFFFFFu};
        for (uint32_t r0 = cta * 8u; r0 < vocab; r0 += total_waves) {
            const uint32_t r = r0 + wave;
            if (r < vocab) {
                G_CPTR(uint4) w4 = reinterpret_cast<G_CPTR(uint4)>(st->embed_va) + static_cast<uint64_t>(r) * nv4_h;
                float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
                for (uint32_t p = lane; p < nv4_h; p += 32u) {
                    const uint4 wv = lfm3_mega_load_u4_slc(&w4[p]);
#pragma unroll
                    for (uint32_t b = 0u; b < 4u; ++b) {
                        if (b < B) acc[b] = lfm3_mega_dot_u4(s_xb[b * 256u + p], wv, acc[b]);
                    }
                }
#pragma unroll
                for (uint32_t b = 0u; b < 4u; ++b) {
                    if (b < B) {
                        const float tot = hix2_wave_sum_f32(acc[b]);
                        if (lane == 0u) {
                            if (logits_base != nullptr) logits_base[static_cast<uint64_t>(b) * vocab + r] = tot;
                            if (tot > bv[b] || (tot == bv[b] && r < bi[b])) { bv[b] = tot; bi[b] = r; }
                        }
                    }
                }
            }
        }
#pragma unroll
        for (uint32_t b = 0u; b < 4u; ++b) {
            if (b < B) {
                if (lane == 0u) { s_amax_v[wave] = bv[b]; s_amax_i[wave] = bi[b]; }
                hix2_kir::kir_lds_barrier();
                if (wave == 0u) {
                    float wv = (lane < 8u) ? s_amax_v[lane] : -1.0e30f;
                    uint32_t wi = (lane < 8u) ? s_amax_i[lane] : 0xFFFFFFFFu;
                    hix2_argmax_step<4>(wv, wi);
                    hix2_argmax_step<2>(wv, wi);
                    hix2_argmax_step<1>(wv, wi);
                    if (lane == 0u) {
                        reinterpret_cast<G_PTR(float)>(st->argmax_val_va)[static_cast<uint64_t>(b) * mega_ctas + cta] = wv;
                        reinterpret_cast<G_PTR(uint32_t)>(st->argmax_idx_va)[static_cast<uint64_t>(b) * mega_ctas + cta] = wi;
                    }
                }
                hix2_kir::kir_lds_barrier();
            }
        }
    } else {
        for (uint32_t b0 = 0u; b0 < B; b0 += 8u) {
            const uint32_t bc = (B - b0 > 8u) ? 8u : (B - b0);
            float bv[8];
            uint32_t bi[8];
#pragma unroll
            for (uint32_t b = 0u; b < 8u; ++b) { bv[b] = -1.0e30f; bi[b] = 0xFFFFFFFFu; }
            for (uint32_t r0 = cta * 8u; r0 < vocab; r0 += total_waves) {
                const uint32_t r = r0 + wave;
                const bool valid = (r < vocab);
                G_CPTR(uint4) w4 = reinterpret_cast<G_CPTR(uint4)>(st->embed_va) + static_cast<uint64_t>(r) * nv4_h;
                float acc[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
                for (uint32_t k_off = 0u; k_off < nv4_h; k_off += 128u) {
                    const uint32_t sub_items = bc * 128u;
                    for (uint32_t idx = tid; idx < sub_items; idx += 256u) {
                        const uint32_t b = idx >> 7;
                        const uint32_t lv = idx & 127u;
                        s_xb[b * 128u + lv] = reinterpret_cast<G_CPTR(uint4)>(n_base + static_cast<uint64_t>(b0 + b) * hidden)[k_off + lv];
                    }
                    hix2_kir::kir_lds_barrier();
                    if (valid) {
                        for (uint32_t j = 0u; j < 128u; j += 32u) {
                            const uint4 wv = lfm3_mega_load_u4_slc(&w4[k_off + j + lane]);
#pragma unroll
                            for (uint32_t b = 0u; b < 8u; ++b) {
                                if (b < bc) acc[b] = lfm3_mega_dot_u4(s_xb[b * 128u + j + lane], wv, acc[b]);
                            }
                        }
                    }
                    hix2_kir::kir_lds_barrier();
                }
                if (valid) {
#pragma unroll
                    for (uint32_t b = 0u; b < 8u; ++b) {
                        if (b < bc) {
                            const float tot = hix2_wave_sum_f32(acc[b]);
                            if (lane == 0u) {
                                if (logits_base != nullptr) logits_base[static_cast<uint64_t>(b0 + b) * vocab + r] = tot;
                                if (tot > bv[b] || (tot == bv[b] && r < bi[b])) { bv[b] = tot; bi[b] = r; }
                            }
                        }
                    }
                }
            }
#pragma unroll
            for (uint32_t b = 0u; b < 8u; ++b) {
                if (b < bc) {
                    if (lane == 0u) { s_amax_v[wave] = bv[b]; s_amax_i[wave] = bi[b]; }
                    hix2_kir::kir_lds_barrier();
                    if (wave == 0u) {
                        float wv = (lane < 8u) ? s_amax_v[lane] : -1.0e30f;
                        uint32_t wi = (lane < 8u) ? s_amax_i[lane] : 0xFFFFFFFFu;
                        hix2_argmax_step<4>(wv, wi);
                        hix2_argmax_step<2>(wv, wi);
                        hix2_argmax_step<1>(wv, wi);
                        if (lane == 0u) {
                            reinterpret_cast<G_PTR(float)>(st->argmax_val_va)[static_cast<uint64_t>(b0 + b) * mega_ctas + cta] = wv;
                            reinterpret_cast<G_PTR(uint32_t)>(st->argmax_idx_va)[static_cast<uint64_t>(b0 + b) * mega_ctas + cta] = wi;
                        }
                    }
                    hix2_kir::kir_lds_barrier();
                }
            }
        }
    }
    mega_sync();
    if (hix2_mega_sync_aborted(s_gen)) return;

    for (uint32_t b = cta; b < B; b += mega_ctas) {
        if (wave == 0u) {
            G_CPTR(float) av = reinterpret_cast<G_CPTR(float)>(st->argmax_val_va) + static_cast<uint64_t>(b) * mega_ctas;
            G_CPTR(uint32_t) ai = reinterpret_cast<G_CPTR(uint32_t)>(st->argmax_idx_va) + static_cast<uint64_t>(b) * mega_ctas;
            float gb = -1.0e30f;
            uint32_t gi = 0xFFFFFFFFu;
            for (uint32_t c = lane; c < mega_ctas; c += 32u) {
                const float v = av[c];
                const uint32_t idx = ai[c];
                if (v > gb || (v == gb && idx < gi)) { gb = v; gi = idx; }
            }
            hix2_argmax_step<16>(gb, gi);
            hix2_argmax_step<8>(gb, gi);
            hix2_argmax_step<4>(gb, gi);
            hix2_argmax_step<2>(gb, gi);
            hix2_argmax_step<1>(gb, gi);
            if (lane == 0u) reinterpret_cast<G_PTR(uint32_t)>(st->out_tok_va)[b] = gi;
        }
    }
}

} // namespace

extern "C" __global__ __launch_bounds__(256)
void hix2_lfm3_decode_mega_b4_f16(Hix2Lfm3DecodeMegaArgs a) {
    lfm3_decode_mega_batch_impl<4u>(a);
}

extern "C" __global__ __launch_bounds__(256)
void hix2_lfm3_decode_mega_batch_f16(Hix2Lfm3DecodeMegaArgs a) {
    lfm3_decode_mega_batch_impl<8u>(a);
}

// ---------------------------------------------------------------------------
// Spotlight Prefill-Only Attention Score Extraction (Wave32, 0 decode tokens)
// ---------------------------------------------------------------------------

// Compute causal log-sum-exp lse[qi, h] over full KV prefix [0 .. q_pos_start + qi].
// grid = (q_m, n_q, 1), block = (32, 1, 1).
extern "C" __global__ __launch_bounds__(32)
void hix2_lfm3_spotlight_lse_f16(Hix2Lfm3SpotlightArgs a) {
    const uint32_t qi = blockIdx.x;
    const uint32_t h = blockIdx.y;
    const uint32_t lane = threadIdx.x;
    const uint32_t hd = a.head_dim;
    if (qi >= a.q_m || h >= a.n_q || hd == 0u || hd > 128u) return;

    const uint32_t n_q = a.n_q;
    const uint32_t n_kv = a.n_kv;
    const uint32_t kvh = h / (n_q / n_kv);
    const uint32_t cpr = hd >> 3;
    const uint32_t kv_len = a.q_pos_start + qi + 1u;
    const float inv_temp = (a.head_inv_temps_va != 0u)
        ? reinterpret_cast<G_CPTR(float)>(a.head_inv_temps_va)[h]
        : 1.0f;
    const float scale = rsqrtf(static_cast<float>(hd)) * inv_temp;

    G_CPTR(uint16_t) __restrict__ q = reinterpret_cast<G_CPTR(uint16_t)>(a.q_va);
    G_CPTR(uint16_t) __restrict__ k_cache = reinterpret_cast<G_CPTR(uint16_t)>(a.k_cache_va);
    G_CPTR(int32_t) __restrict__ block_table = reinterpret_cast<G_CPTR(int32_t)>(a.block_table_va);
    G_PTR(float) __restrict__ lse = reinterpret_cast<G_PTR(float)>(a.lse_va);

    __shared__ __attribute__((aligned(16))) uint16_t Qs[128];
    __shared__ __attribute__((aligned(16))) uint16_t Ks[32 * 136];

    if (lane < cpr) {
        *reinterpret_cast<lfm3_u32x4*>(&Qs[lane * 8u]) =
            *reinterpret_cast<G_CPTR(lfm3_u32x4)>(q + (static_cast<uint64_t>(qi) * n_q + h) * hd + lane * 8u);
    }
    hix2_kir::kir_lds_barrier();

    float m_run = -INFINITY;
    float l_run = 0.0f;
    for (uint32_t tile0 = 0u; tile0 < kv_len; tile0 += 32u) {
        hix2_kir::kir_lds_barrier();
        for (uint32_t i = lane; i < 32u * cpr; i += 32u) {
            const uint32_t key = i / cpr;
            const uint32_t ch = i % cpr;
            lfm3_u32x4 kv = {0u, 0u, 0u, 0u};
            if (tile0 + key < kv_len) {
                const int32_t slot = lfm3_slot(block_table, tile0 + key, a.page_size);
                const uint64_t base = (static_cast<uint64_t>(slot) * n_kv + kvh) * hd + ch * 8u;
                kv = *reinterpret_cast<G_CPTR(lfm3_u32x4)>(k_cache + base);
            }
            *reinterpret_cast<lfm3_u32x4*>(&Ks[key * 136u + ch * 8u]) = kv;
        }
        hix2_kir::kir_lds_barrier();

        float s = 0.0f;
        for (uint32_t c = 0u; c < cpr; ++c) {
            const lfm3_u32x4 qv = *reinterpret_cast<const lfm3_u32x4*>(&Qs[c * 8u]);
            const lfm3_u32x4 kv = *reinterpret_cast<const lfm3_u32x4*>(&Ks[lane * 136u + c * 8u]);
            s = hix2_dot2_u32(qv[0], kv[0], s);
            s = hix2_dot2_u32(qv[1], kv[1], s);
            s = hix2_dot2_u32(qv[2], kv[2], s);
            s = hix2_dot2_u32(qv[3], kv[3], s);
        }
        const bool valid = (tile0 + lane) < kv_len;
        s = valid ? (s * scale) : -INFINITY;
        const float m_new = fmaxf(m_run, hix2_wave_max_f32(s));
        const float corr = (m_run == -INFINITY) ? 0.0f : hw_exp2_f32((m_run - m_new) * HIX2_LOG2E);
        const float p = valid ? hw_exp2_f32((s - m_new) * HIX2_LOG2E) : 0.0f;
        l_run = l_run * corr + hix2_wave_sum_f32(p);
        m_run = m_new;
    }

    if (lane == 0u) {
        lse[static_cast<uint64_t>(qi) * n_q + h] = m_run + logf(fmaxf(l_run, 1.0e-30f));
    }
}

// Accumulate query->context attention mass into out_scores without atomics.
// If head_weights_va != 0: grid = (ceil(ctx_len/32), 1, 1), accumulates weighted sum across all heads into out_scores[ctx_len].
// If head_weights_va == 0: grid = (ceil(ctx_len/32), n_q, 1), accumulates per-head mass into out_scores[h * ctx_len + kp].
// ---------------------------------------------------------------------------
// Persistent B=1 HI4 v2 Decode Megakernel + Load-Time INT8 lm_head Quantizer
// Eliminates unfused AQL launches/barriers and global DRAM round-trips for
// aq/sa/x_out by running zero-LDS Wave32 FWHT + int4 quant directly from s_x.
// ---------------------------------------------------------------------------
namespace {

__device__ __forceinline__ int lfm3_hi4_clamp_i4(int q, int lo, int hi) {
    return (q < lo) ? lo : ((q > hi) ? hi : q);
}

__device__ __forceinline__ int lfm3_hi4_wave_sum_i32(int v) {
    v += hix2_kir::shfl_xor_i32<16>(v);
    v += hix2_kir::shfl_xor_i32<8>(v);
    v += hix2_kir::shfl_xor_i32<4>(v);
    v += hix2_kir::shfl_xor_i32<2>(v);
    v += hix2_kir::shfl_xor_i32<1>(v);
    return v;
}

__device__ __forceinline__ float lfm3_hi4_block_max_256(float v, float* s_red) {
    v = fmaxf(v, hix2_kir::shfl_xor_f32<16>(v));
    v = fmaxf(v, hix2_kir::shfl_xor_f32<8>(v));
    v = fmaxf(v, hix2_kir::shfl_xor_f32<4>(v));
    v = fmaxf(v, hix2_kir::shfl_xor_f32<2>(v));
    v = fmaxf(v, hix2_kir::shfl_xor_f32<1>(v));
    const uint32_t tid = static_cast<uint32_t>(threadIdx.x);
    if ((tid & 31u) == 0u) s_red[tid >> 5] = v;
    hix2_kir::kir_lds_barrier();
    if (tid < 32u) {
        float w = (tid < 8u) ? s_red[tid] : 0.0f;
        w = fmaxf(w, hix2_kir::shfl_xor_f32<4>(w));
        w = fmaxf(w, hix2_kir::shfl_xor_f32<2>(w));
        w = fmaxf(w, hix2_kir::shfl_xor_f32<1>(w));
        if (tid == 0u) s_red[0] = w;
    }
    hix2_kir::kir_lds_barrier();
    return s_red[0];
}

__device__ __forceinline__ float lfm3_hi4_group_max(float v, uint32_t g) {
    v = fmaxf(v, hix2_kir::shfl_xor_f32<1>(v));
    v = fmaxf(v, hix2_kir::shfl_xor_f32<2>(v));
    if (g >= 128u) {
        v = fmaxf(v, hix2_kir::shfl_xor_f32<4>(v));
        v = fmaxf(v, hix2_kir::shfl_xor_f32<8>(v));
    }
    return v;
}

__device__ __forceinline__ int lfm3_hi4_group_sum(int v, uint32_t g) {
    v += hix2_kir::shfl_xor_i32<1>(v);
    v += hix2_kir::shfl_xor_i32<2>(v);
    if (g >= 128u) {
        v += hix2_kir::shfl_xor_i32<4>(v);
        v += hix2_kir::shfl_xor_i32<8>(v);
    }
    return v;
}

__device__ __forceinline__ uint32_t lfm3_hi4_sext_i4x4(uint32_t u) {
    return u | ((u & 0x08080808u) * 0x1Eu);
}

__device__ __forceinline__ int lfm3_hi4_dot8_portable(uint32_t a, uint32_t b, int acc) {
    if constexpr (hix2_kir::kTargetArch.has_dot8_i4) {
        return hix2_kir::kir_dot8_i4(a, b, acc);
    } else {
        const uint32_t ae = lfm3_hi4_sext_i4x4(a & 0x0F0F0F0Fu);
        const uint32_t be = lfm3_hi4_sext_i4x4(b & 0x0F0F0F0Fu);
        const uint32_t ao = lfm3_hi4_sext_i4x4((a >> 4) & 0x0F0F0F0Fu);
        const uint32_t bo = lfm3_hi4_sext_i4x4((b >> 4) & 0x0F0F0F0Fu);
        acc = hix2_kir::kir_dot4_i8(ae, be, acc);
        acc = hix2_kir::kir_dot4_i8(ao, bo, acc);
        return acc;
    }
}

__device__ __forceinline__ void lfm3_hi4_act_prep_lds(
    const uint4* s_x,
    G_CPTR(Hix2Lfm3Hi4ProjDesc) p,
    uint32_t K,
    uint32_t tid,
    uint32_t wave,
    uint32_t lane,
    uint32_t* s_aq,
    uint32_t* s_sa,
    uint16_t* s_zp,
    uint16_t* s_xout,
    float* s_esc_cs) {
    const uint32_t k_out = p->k_out;
    G_CPTR(int32_t) esc_cols_g = reinterpret_cast<G_CPTR(int32_t)>(p->esc_cols);
    if (k_out > 0u && tid < k_out) {
        s_esc_cs[tid] = hix2_h_bits2f(reinterpret_cast<G_CPTR(uint16_t)>(p->esc_cs)[tid]);
    }

    const uint32_t flags = p->flags;
    const bool midrise16 = (flags & HIX2_LFM3_HI4_PROJ_MIDRISE16) != 0u;
    const bool use_asym = (flags & HIX2_LFM3_HI4_PROJ_ASYM_ZP) != 0u;
    const uint32_t G = p->group;
    const uint32_t n_waves_k = K >> 8;
    const uint32_t groups = (G >= 128u) ? (K >> 7) : (K >> 5);
    const uint32_t g_mask = (G >= 128u) ? 15u : 3u;
    const int32_t esc_lo = (k_out > 0u) ? esc_cols_g[0] : 0;
    const int32_t esc_hi = (k_out > 0u) ? esc_cols_g[k_out - 1u] : -1;
    const uint64_t signs_va = p->signs;
    const uint32_t had_block = p->had_block;

    for (uint32_t wk = wave; wk < n_waves_k; wk += 8u) {
        const uint32_t k0 = wk * 256u;
        const uint32_t c_base = k0 + lane * 8u;
        const uint4 raw_u4 = s_x[c_base >> 3];
        uint16_t raw_h[8];
        raw_h[0] = static_cast<uint16_t>(raw_u4.x & 0xFFFFu);
        raw_h[1] = static_cast<uint16_t>(raw_u4.x >> 16);
        raw_h[2] = static_cast<uint16_t>(raw_u4.y & 0xFFFFu);
        raw_h[3] = static_cast<uint16_t>(raw_u4.y >> 16);
        raw_h[4] = static_cast<uint16_t>(raw_u4.z & 0xFFFFu);
        raw_h[5] = static_cast<uint16_t>(raw_u4.z >> 16);
        raw_h[6] = static_cast<uint16_t>(raw_u4.w & 0xFFFFu);
        raw_h[7] = static_cast<uint16_t>(raw_u4.w >> 16);

        float v[8];
#pragma unroll
        for (int i = 0; i < 8; ++i) v[i] = hix2_h_bits2f(raw_h[i]);

        if (k_out > 0u && esc_hi >= static_cast<int32_t>(k0) && esc_lo < static_cast<int32_t>(k0 + 256u)) {
            for (uint32_t j = 0u; j < k_out; ++j) {
                const int32_t col = esc_cols_g[j];
                if (col >= static_cast<int32_t>(c_base) && col < static_cast<int32_t>(c_base + 8u)) {
                    const uint32_t idx = static_cast<uint32_t>(col) - c_base;
#pragma unroll
                    for (int i = 0; i < 8; ++i) {
                        if (idx == static_cast<uint32_t>(i)) {
                            s_xout[j] = raw_h[i];
                            v[i] = 0.0f;
                        }
                    }
                }
            }
        }

        if (signs_va != 0ull) {
            const uint2 sb = reinterpret_cast<G_CPTR(uint2)>(signs_va)[c_base >> 3];
#pragma unroll
            for (int i = 0; i < 4; ++i) {
                v[i] *= static_cast<float>(static_cast<int8_t>((sb.x >> (i * 8)) & 0xFFu));
                v[i + 4] *= static_cast<float>(static_cast<int8_t>((sb.y >> (i * 8)) & 0xFFu));
            }
            hix2_kir::hi4_fwht8_wave32(v, had_block);
        }

        float sa_f = 0.0f, zp_f = 0.0f, inv = 0.0f;
        int q_lo = -7;
        if (use_asym) {
            float lmax = v[0], lmin = v[0];
#pragma unroll
            for (int i = 1; i < 8; ++i) {
                lmax = fmaxf(lmax, v[i]);
                lmin = fminf(lmin, v[i]);
            }
            const float vmax = lfm3_hi4_group_max(lmax, G);
            const float vmin = -lfm3_hi4_group_max(-lmin, G);
            const float span = vmax - vmin;
            if (span > 0.0f && isfinite(span)) {
                sa_f = hix2_h_bits2f(hix2_f2h_bits(fminf(span * (1.0f / 15.0f), 65504.0f)));
                if (sa_f > 0.0f && isfinite(sa_f)) {
                    zp_f = hix2_h_bits2f(hix2_f2h_bits(vmin + 8.0f * sa_f));
                    inv = 1.0f / sa_f;
                }
            }
            q_lo = -8;
        } else {
            float amax = fabsf(v[0]);
#pragma unroll
            for (int i = 1; i < 8; ++i) amax = fmaxf(amax, fabsf(v[i]));
            amax = lfm3_hi4_group_max(amax, G);
            if (amax > 0.0f && isfinite(amax)) {
                sa_f = hix2_h_bits2f(hix2_f2h_bits(fminf(amax * (1.0f / 7.0f), 65504.0f)));
                if (sa_f > 0.0f && isfinite(sa_f)) inv = 1.0f / sa_f;
                else sa_f = 0.0f;
            }
        }

        uint32_t packed = 0u;
        int sum_a = 0;
        if (inv > 0.0f) {
#pragma unroll
            for (int i = 0; i < 8; ++i) {
                const float shifted = use_asym ? (v[i] - zp_f) : v[i];
                const int q = lfm3_hi4_clamp_i4(static_cast<int>(rintf(shifted * inv)), q_lo, 7);
                sum_a += q;
                packed |= (static_cast<uint32_t>(q) & 0xFu) << (i * 4);
            }
        }
        const int g_sum_a = lfm3_hi4_group_sum(sum_a, G);
        s_aq[c_base >> 3] = packed;
        if ((lane & g_mask) == 0u) {
            const uint32_t g_idx = (G >= 128u) ? (c_base >> 7) : (c_base >> 5);
            if (g_idx < groups) {
                const float sa_sum = midrise16 ? hix2_kir::hi4_sa_sum(sa_f, g_sum_a) : 0.0f;
                s_sa[g_idx] = hix2_kir::hi4_pack_half2(sa_f, sa_sum);
                if (use_asym) s_zp[g_idx] = hix2_f2h_bits(zp_f);
            }
        }
    }
    hix2_kir::kir_lds_barrier();
}

template <bool FuseSwiglu>
__device__ __forceinline__ void lfm3_hi4_gemv_lds(
    G_CPTR(Hix2Lfm3Hi4ProjDesc) p,
    const uint4* s_aq4,
    const uint32_t* s_sa,
    const uint16_t* s_zp,
    const uint16_t* s_xout,
    const float* s_esc_cs,
    uint64_t out_va,
    uint64_t gate_va,
    uint32_t N,
    uint32_t K,
    uint32_t global_wave,
    uint32_t total_waves,
    uint32_t lane) {
    const uint32_t k_v4 = K >> 5;
    const uint32_t G = p->group;
    const bool is_g128 = (G >= 128u);
    const uint32_t groups = is_g128 ? (K >> 7) : (K >> 5);
    const uint32_t flags = p->flags;
    const bool midrise16 = (flags & HIX2_LFM3_HI4_PROJ_MIDRISE16) != 0u;
    const bool use_asym = (flags & HIX2_LFM3_HI4_PROJ_ASYM_ZP) != 0u;
    const float mid_bias = midrise16 ? (0.5f * static_cast<float>(G)) : 0.0f;
    const uint32_t k_out = p->k_out;
    const uint64_t wq_va = p->wq;
    const uint64_t s2_va = p->s2;
    const uint64_t sumq_va = p->sumq;

    G_CPTR(uint16_t) s1_g = reinterpret_cast<G_CPTR(uint16_t)>(p->s1);
    G_CPTR(int8_t) esc_cw_g = reinterpret_cast<G_CPTR(int8_t)>(p->esc_cw8);
    G_PTR(uint16_t) out_p = reinterpret_cast<G_PTR(uint16_t)>(out_va);
    G_CPTR(uint16_t) gate_p = FuseSwiglu ? reinterpret_cast<G_CPTR(uint16_t)>(gate_va) : nullptr;

    for (uint32_t r = global_wave; r < N; r += total_waves) {
        G_CPTR(uint4) wq4_row = reinterpret_cast<G_CPTR(uint4)>(wq_va) + static_cast<uint64_t>(r) * k_v4;
        G_CPTR(uint8_t) s2_row = reinterpret_cast<G_CPTR(uint8_t)>(s2_va) + static_cast<uint64_t>(r) * groups;
        G_CPTR(int32_t) sumq_row = use_asym ? (reinterpret_cast<G_CPTR(int32_t)>(sumq_va) + static_cast<uint64_t>(r) * groups) : nullptr;
        float acc = 0.0f;

        auto step_one = [&](uint32_t gv, uint4 wv, float s2) {
            const uint32_t gi = is_g128 ? (gv >> 2) : gv;
            const bool add_bias = is_g128 ? ((gv & 3u) == 0u) : true;
            const uint4 av = s_aq4[gv];
            int d = lfm3_hi4_dot8_portable(av.x, wv.x, 0);
            d = lfm3_hi4_dot8_portable(av.y, wv.y, d);
            d = lfm3_hi4_dot8_portable(av.z, wv.z, d);
            d = lfm3_hi4_dot8_portable(av.w, wv.w, d);
            const uint32_t hp = s_sa[gi];
            const float as = hix2_h_bits2f(static_cast<uint16_t>(hp & 0xFFFFu));
            const float asum = add_bias ? hix2_h_bits2f(static_cast<uint16_t>(hp >> 16)) : 0.0f;
            float term = fmaf(as, static_cast<float>(d), asum);
            if (use_asym && add_bias && sumq_row != nullptr) {
                term = fmaf(hix2_h_bits2f(s_zp[gi]), static_cast<float>(sumq_row[gi]) + mid_bias, term);
            }
            acc = fmaf(s2, term, acc);
        };

        uint32_t pv = 0u;
        for (; pv + 64u <= k_v4; pv += 64u) {
            const uint32_t gv0 = pv + lane;
            const uint32_t gv1 = gv0 + 32u;
            const uint4 w0 = lfm3_mega_load_u4_slc(&wq4_row[gv0]);
            const uint4 w1 = lfm3_mega_load_u4_slc(&wq4_row[gv1]);
            const uint8_t s2b0 = s2_row[is_g128 ? (gv0 >> 2) : gv0];
            const uint8_t s2b1 = s2_row[is_g128 ? (gv1 >> 2) : gv1];
            const float s2_0 = hix2_kir::hi4_e4m3_to_f32(s2b0);
            const float s2_1 = hix2_kir::hi4_e4m3_to_f32(s2b1);
            step_one(gv0, w0, s2_0);
            __builtin_amdgcn_sched_barrier(0);
            step_one(gv1, w1, s2_1);
        }
        for (; pv + lane < k_v4; pv += 32u) {
            const uint32_t gv = pv + lane;
            const uint4 w0 = lfm3_mega_load_u4_slc(&wq4_row[gv]);
            const float s2_0 = hix2_kir::hi4_e4m3_to_f32(s2_row[is_g128 ? (gv >> 2) : gv]);
            step_one(gv, w0, s2_0);
        }

        acc = hix2_wave_sum_f32(acc);
        if (lane == 0u) {
            float v = acc * ((s1_g != nullptr) ? hix2_h_bits2f(s1_g[r]) : 1.0f);
            if (k_out > 0u && esc_cw_g != nullptr) {
                const size_t w_base = static_cast<size_t>(r) * k_out;
                for (uint32_t j = 0u; j < k_out; ++j) {
                    const float ew = static_cast<float>(esc_cw_g[w_base + j]) * s_esc_cs[j];
                    v = fmaf(hix2_h_bits2f(s_xout[j]), ew, v);
                }
            }
            if constexpr (FuseSwiglu) {
                const float ga = hix2_h_bits2f(gate_p[r]);
                const float gb = hix2_round_f16_f(v);
                out_p[r] = hix2_f2h_bits((ga / (1.0f + hw_exp2_f32(-ga * HIX2_LOG2E))) * gb);
            } else {
                out_p[r] = hix2_f2h_bits(v);
            }
        }
    }
}

} // namespace

// One-time load-time per-row symmetric INT8 quantizer for lm_head shadow copy.
// Grid: (vocab_size, 1, 1), Block: (256, 1, 1).
extern "C" __global__ __launch_bounds__(256)
void hix2_lfm3_quant_rows_i8(
    uint64_t src_f16_va,
    uint64_t dst_i8_va,
    uint64_t dst_sc_f16_va,
    uint32_t rows,
    uint32_t cols) {
    const uint32_t r = static_cast<uint32_t>(blockIdx.x);
    const uint32_t tid = static_cast<uint32_t>(threadIdx.x);
    if (r >= rows || (cols & 7u) != 0u) return;

    __shared__ float s_red[8];
    const uint32_t nv4 = cols >> 3;
    G_CPTR(uint4) src4 = reinterpret_cast<G_CPTR(uint4)>(src_f16_va) + static_cast<uint64_t>(r) * nv4;
    G_PTR(uint2) dst2 = reinterpret_cast<G_PTR(uint2)>(dst_i8_va) + static_cast<uint64_t>(r) * nv4;

    float amax = 0.0f;
    for (uint32_t i = tid; i < nv4; i += 256u) {
        const uint4 x = src4[i];
        const uint32_t w[4] = { x.x, x.y, x.z, x.w };
#pragma unroll
        for (int k = 0; k < 4; ++k) {
            float a, b;
            hix2_unpack_h2_word(w[k], a, b);
            amax = fmaxf(amax, fmaxf(fabsf(a), fabsf(b)));
        }
    }
    const float wmax = lfm3_hi4_block_max_256(amax, s_red);
    const float raw_sc = (wmax > 0.0f && isfinite(wmax)) ? fminf(wmax * (1.0f / 127.0f), 65504.0f) : 0.0f;
    const uint16_t sc_h = hix2_f2h_bits(raw_sc);
    const float sc = hix2_h_bits2f(sc_h);
    const float inv = (sc > 0.0f && isfinite(sc)) ? (1.0f / sc) : 0.0f;
    if (tid == 0u) reinterpret_cast<G_PTR(uint16_t)>(dst_sc_f16_va)[r] = sc_h;

    for (uint32_t i = tid; i < nv4; i += 256u) {
        const uint4 x = src4[i];
        const uint32_t w[4] = { x.x, x.y, x.z, x.w };
        uint32_t lo = 0u, hi = 0u;
#pragma unroll
        for (int k = 0; k < 4; ++k) {
            float a, b;
            hix2_unpack_h2_word(w[k], a, b);
            int qa = static_cast<int>(rintf(a * inv));
            int qb = static_cast<int>(rintf(b * inv));
            qa = (qa < -127) ? -127 : ((qa > 127) ? 127 : qa);
            qb = (qb < -127) ? -127 : ((qb > 127) ? 127 : qb);
            const uint32_t pk = (static_cast<uint32_t>(static_cast<uint8_t>(qa))) |
                                (static_cast<uint32_t>(static_cast<uint8_t>(qb)) << 8);
            if (k < 2) lo |= pk << (k * 16);
            else hi |= pk << ((k - 2) * 16);
        }
        dst2[i] = make_uint2(lo, hi);
    }
}

// Persistent B=1 HI4 v2 Decode Megakernel: grid=(mega_ctas, 1, 1), block=(256, 1, 1).
extern "C" __global__ __launch_bounds__(256)
void hix2_lfm3_decode_mega_b1_hi4v2(Hix2Lfm3DecodeMegaArgs a) {
    const uint32_t cta = hix2_uniform_u32(static_cast<uint32_t>(blockIdx.x));
    const uint32_t tid = hix2_phase_u32(static_cast<uint32_t>(threadIdx.x));
    const uint32_t wave = tid >> 5;
    const uint32_t lane = tid & 31u;

    __shared__ __attribute__((aligned(16))) uint4 s_x[960];     // 15,360 B (up to K=7680 f16)
    __shared__ __attribute__((aligned(16))) uint32_t s_aq[960];  // 3,840 B (packed int4 or int8 lm_head)
    __shared__ uint32_t s_sa[240];                               // 960 B (half2 sa, sa_sum)
    __shared__ uint16_t s_zp[240];                               // 480 B (optional asym zp)
    __shared__ uint16_t s_xout[16];                              // 32 B
    __shared__ float s_esc_cs[16];                               // 64 B
    __shared__ float s_red[32];                                  // 128 B
    __shared__ float s_amax_v[8];                                // 32 B
    __shared__ uint32_t s_amax_i[8];                             // 32 B
    __shared__ uint32_t s_gen;                                   // 4 B

    if (tid == 0u) s_gen = 0u;
    hix2_kir::kir_lds_barrier();

    auto get_st = [&]() -> G_CPTR(Hix2Lfm3Hi4MegaState) {
        return reinterpret_cast<G_CPTR(Hix2Lfm3Hi4MegaState)>(hix2_uniform_u64<false>(a.state_va));
    };
    auto mega_sync = [&]() {
        G_CPTR(Hix2Lfm3Hi4MegaState) st = get_st();
        const uint64_t slot_off = static_cast<uint64_t>(a.barrier_slot & 1u) * HIX2_MEGA_SYNC_BYTES;
        G_PTR(uint32_t) b_ctr = reinterpret_cast<G_PTR(uint32_t)>(st->barrier_ctr_va + slot_off);
        G_PTR(uint32_t) b_gen = reinterpret_cast<G_PTR(uint32_t)>(st->barrier_gen_va + slot_off);
        hix2_mega_barrier_sync_striped<true, true, false>(b_ctr, b_gen, cta, st->mega_ctas, &s_gen);
    };

    if (cta == 0u) {
        G_CPTR(Hix2Lfm3Hi4MegaState) st = get_st();
        G_CPTR(Hix2Lfm3Hi4LayerDesc) layers = reinterpret_cast<G_CPTR(Hix2Lfm3Hi4LayerDesc)>(st->layers_va);
        lfm3_mega_clear_barrier_slot(st->barrier_ctr_va, st->barrier_gen_va, 1u - (a.barrier_slot & 1u), tid);
        if ((a.embed_mask & 1u) != 0u) {
            G_CPTR(uint16_t) emb_row = reinterpret_cast<G_CPTR(uint16_t)>(st->embed_va) + static_cast<uint64_t>(a.in_tok[0]) * st->hidden;
            lfm3_mega_embed_rmsnorm_row(emb_row, reinterpret_cast<G_CPTR(uint16_t)>(layers[0].op_norm),
                                        reinterpret_cast<G_PTR(uint16_t)>(a.h_va), reinterpret_cast<G_PTR(uint16_t)>(st->n_va),
                                        st->hidden, st->eps, tid, s_red);
        } else {
            lfm3_mega_rmsnorm_row(reinterpret_cast<G_CPTR(uint16_t)>(a.h_va), reinterpret_cast<G_CPTR(uint16_t)>(layers[0].op_norm),
                                  nullptr, reinterpret_cast<G_PTR(uint16_t)>(st->n_va), st->hidden, st->eps, tid, s_red);
        }
    }
    mega_sync();

    const uint4* s_aq4 = reinterpret_cast<const uint4*>(s_aq);

    auto run_proj_sw = [&](G_CPTR(Hix2Lfm3Hi4ProjDesc) p, uint64_t out_va, uint64_t gate_va, uint32_t N, uint32_t K, bool fuse_swiglu) {
        const uint32_t mc = get_st()->mega_ctas;
        lfm3_hi4_act_prep_lds(s_x, p, K, tid, wave, lane, s_aq, s_sa, s_zp, s_xout, s_esc_cs);
        if (fuse_swiglu) {
            lfm3_hi4_gemv_lds<true>(p, s_aq4, s_sa, s_zp, s_xout, s_esc_cs, out_va, gate_va, N, K, cta * 8u + wave, mc * 8u, lane);
        } else {
            lfm3_hi4_gemv_lds<false>(p, s_aq4, s_sa, s_zp, s_xout, s_esc_cs, out_va, 0ull, N, K, cta * 8u + wave, mc * 8u, lane);
        }
    };

    for (uint32_t li = 0u; li < HIX2_LFM3_DESC_LAYERS; ++li) {
        if (hix2_mega_sync_aborted(s_gen)) return;
        G_CPTR(Hix2Lfm3Hi4MegaState) st = get_st();
        G_CPTR(Hix2Lfm3Hi4LayerDesc) layers = reinterpret_cast<G_CPTR(Hix2Lfm3Hi4LayerDesc)>(st->layers_va);
        G_CPTR(Hix2Lfm3SeqDesc) dsc = reinterpret_cast<G_CPTR(Hix2Lfm3SeqDesc)>(a.seq_desc_va);
        const uint32_t hidden = st->hidden;
        const uint32_t inter = st->inter;
        const uint32_t nv4_h = hidden >> 3;
        const uint32_t nv4_i = inter >> 3;
        const uint32_t pos = a.start_pos[0];
        const float eps = st->eps;

        if (li == 0u) {
            G_CPTR(uint4) n4 = reinterpret_cast<G_CPTR(uint4)>(st->n_va);
            if (tid < nv4_h) s_x[tid] = n4[tid];
            hix2_kir::kir_lds_barrier();
        }

        if (layers[li].kind == 0u) {
            run_proj_sw(&layers[li].in_proj, st->bcx_va, 0ull, 3u * hidden, hidden, false);
            mega_sync();
            if (hix2_mega_sync_aborted(s_gen)) return;

            const uint32_t c = cta * 256u + tid;
            if (c < hidden) {
                lfm3_short_conv_run<7u>(
                    reinterpret_cast<G_CPTR(uint16_t)>(st->bcx_va),
                    reinterpret_cast<G_CPTR(uint16_t)>(layers[li].conv_w),
                    reinterpret_cast<G_PTR(uint16_t)>(dsc[0].conv_state[li]),
                    reinterpret_cast<G_PTR(uint16_t)>(st->t1_va),
                    hidden, 1u, 0u, 1u, a.update_state, c);
            }
            mega_sync();
            if (hix2_mega_sync_aborted(s_gen)) return;

            {
                G_CPTR(uint4) t4 = reinterpret_cast<G_CPTR(uint4)>(st->t1_va);
                if (tid < nv4_h) s_x[tid] = t4[tid];
                hix2_kir::kir_lds_barrier();
            }
            run_proj_sw(&layers[li].out_proj, st->ao_va, 0ull, hidden, hidden, false);
            mega_sync();
            if (hix2_mega_sync_aborted(s_gen)) return;

            lfm3_mega_post_add_rmsnorm_sx(
                reinterpret_cast<G_CPTR(uint16_t)>(st->ao_va),
                reinterpret_cast<G_CPTR(uint16_t)>(layers[li].post_op_norm),
                reinterpret_cast<G_CPTR(uint16_t)>(a.h_va),
                (cta == 0u) ? reinterpret_cast<G_PTR(uint16_t)>(st->n_va) : nullptr,
                reinterpret_cast<G_CPTR(uint16_t)>(layers[li].ffn_norm),
                s_x,
                hidden, eps, tid, s_red);
        } else {
            const uint32_t qd = st->n_q * st->head_dim;
            const uint32_t kd = st->n_kv * st->head_dim;
            const uint32_t global_wave = cta * 8u + wave;

            #pragma unroll 1
            for (uint32_t pj = 0u; pj < 3u; ++pj) {
                if (pj > 0u) hix2_kir::kir_lds_barrier();
                G_CPTR(Hix2Lfm3Hi4LayerDesc) lp = &layers[li];
                G_CPTR(Hix2Lfm3Hi4ProjDesc) pp = (pj == 0u) ? &lp->q_proj : ((pj == 1u) ? &lp->k_proj : &lp->v_proj);
                const uint64_t dst = (pj == 0u) ? st->qb_va : ((pj == 1u) ? st->kb_va : st->vb_va);
                const uint32_t nr = (pj == 0u) ? qd : kd;
                run_proj_sw(pp, dst, 0ull, nr, hidden, false);
            }

            if (global_wave < st->n_q) {
                G_CPTR(uint4) w4 = reinterpret_cast<G_CPTR(uint4)>(layers[li].gate_proj) + static_cast<uint64_t>(global_wave) * nv4_h;
                float s0 = 0.0f, s1 = 0.0f;
                for (uint32_t p = 0u; p + 64u <= nv4_h; p += 64u) {
                    hix2_dot_u4_pair_f16(
                        s_x[p + lane], lfm3_mega_load_u4_slc(&w4[p + lane]), s0,
                        s_x[p + lane + 32u], lfm3_mega_load_u4_slc(&w4[p + lane + 32u]), s1);
                }
                const float tot = hix2_wave_sum_f32(s0 + s1);
                if (lane == 0u) reinterpret_cast<G_PTR(uint16_t)>(st->gate_va)[global_wave] = hix2_f2h_bits(tot);
            }
            mega_sync();
            if (hix2_mega_sync_aborted(s_gen)) return;

            if (global_wave < st->n_q + 2u * st->n_kv) {
                lfm3_mega_qk_prep_head(
                    reinterpret_cast<G_CPTR(uint16_t)>(st->qb_va),
                    reinterpret_cast<G_CPTR(uint16_t)>(st->kb_va),
                    reinterpret_cast<G_CPTR(uint16_t)>(st->vb_va),
                    reinterpret_cast<G_CPTR(uint16_t)>(layers[li].q_norm),
                    reinterpret_cast<G_CPTR(uint16_t)>(layers[li].k_norm),
                    reinterpret_cast<G_PTR(uint16_t)>(st->qo_va),
                    reinterpret_cast<G_PTR(uint16_t)>(dsc[0].k_cache[li]),
                    reinterpret_cast<G_PTR(uint16_t)>(dsc[0].v_cache[li]),
                    reinterpret_cast<G_CPTR(int32_t)>(dsc[0].block_table),
                    st->page_size, pos, 0u, global_wave, lane,
                    st->n_q, st->n_kv, st->head_dim, layers[li].rope_angles, layers[li].rope_theta, eps, (layers[li].window != 0u) ? st->pad : 0u);
            }
            mega_sync();
            if (hix2_mega_sync_aborted(s_gen)) return;

            const uint32_t mega_ctas = st->mega_ctas;
            const uint32_t win = layers[li].window;
            const uint32_t lo = (win != 0u && pos + 1u > win) ? pos + 1u - win : 0u;
            const uint32_t len = pos + 1u - lo;
            const uint32_t avail_splits = (mega_ctas >> 2) * 2u;
            const uint32_t max_sp = st->max_attn_splits;
            const uint32_t cap_sp = (avail_splits < max_sp) ? avail_splits : max_sp;
            const uint32_t need_sp = (len + 15u) / 16u;
            uint32_t n_splits = (need_sp < cap_sp) ? need_sp : cap_sp;
            if (n_splits == 0u) n_splits = 1u;

            if (cta < (mega_ctas & ~3u)) {
                const uint32_t kvh = cta & 3u;
                const uint32_t split = (cta >> 2) * 2u + (wave >> 2);
                const uint32_t q_local = wave & 3u;
                if (split < n_splits) {
                    lfm3_mega_attn_split_wave(
                        reinterpret_cast<G_CPTR(uint16_t)>(st->qo_va),
                        reinterpret_cast<G_CPTR(uint16_t)>(dsc[0].k_cache[li]),
                        reinterpret_cast<G_CPTR(uint16_t)>(dsc[0].v_cache[li]),
                        reinterpret_cast<G_CPTR(int32_t)>(dsc[0].block_table),
                        reinterpret_cast<G_PTR(float)>(st->attn_partial_va),
                        st->page_size, pos, win, (win != 0u) ? st->pad : 0u, 0u, kvh, q_local, split, n_splits, lane, st->n_q, st->n_kv);
                }
            }
            mega_sync();
            if (hix2_mega_sync_aborted(s_gen)) return;

            if (global_wave < st->n_q) {
                lfm3_mega_attn_combine_wave(
                    reinterpret_cast<G_CPTR(float)>(st->attn_partial_va),
                    reinterpret_cast<G_CPTR(uint16_t)>(st->gate_va),
                    reinterpret_cast<G_PTR(uint16_t)>(st->ao_va),
                    0u, global_wave, n_splits, lane, st->n_q);
            }
            mega_sync();
            if (hix2_mega_sync_aborted(s_gen)) return;

            {
                G_CPTR(uint4) a4 = reinterpret_cast<G_CPTR(uint4)>(st->ao_va);
                if (tid < nv4_h) s_x[tid] = a4[tid];
                hix2_kir::kir_lds_barrier();
            }
            run_proj_sw(&layers[li].o_proj, st->t1_va, 0ull, hidden, qd, false);
            mega_sync();
            if (hix2_mega_sync_aborted(s_gen)) return;

            lfm3_mega_post_add_rmsnorm_sx(
                reinterpret_cast<G_CPTR(uint16_t)>(st->t1_va),
                reinterpret_cast<G_CPTR(uint16_t)>(layers[li].post_op_norm),
                reinterpret_cast<G_CPTR(uint16_t)>(a.h_va),
                (cta == 0u) ? reinterpret_cast<G_PTR(uint16_t)>(st->n_va) : nullptr,
                reinterpret_cast<G_CPTR(uint16_t)>(layers[li].ffn_norm),
                s_x,
                hidden, eps, tid, s_red);
        }
        if (hix2_mega_sync_aborted(s_gen)) return;

        #pragma unroll 1
        for (uint32_t pj = 0u; pj < 2u; ++pj) {
            if (pj > 0u) hix2_kir::kir_lds_barrier();
            G_CPTR(Hix2Lfm3Hi4LayerDesc) lp = &layers[li];
            G_CPTR(Hix2Lfm3Hi4ProjDesc) pp = (pj == 0u) ? &lp->w1 : &lp->w3;
            const uint64_t dst = (pj == 0u) ? st->ma_va : st->ms_va;
            run_proj_sw(pp, dst, st->ma_va, inter, hidden, pj == 1u);
        }
        mega_sync();
        if (hix2_mega_sync_aborted(s_gen)) return;

        {
            G_CPTR(uint4) ms4 = reinterpret_cast<G_CPTR(uint4)>(st->ms_va);
            for (uint32_t i = tid; i < nv4_i; i += 256u) s_x[i] = ms4[i];
            hix2_kir::kir_lds_barrier();
        }
        run_proj_sw(&layers[li].w2, st->t1_va, 0ull, hidden, inter, false);
        mega_sync();
        if (hix2_mega_sync_aborted(s_gen)) return;

        if (li + 1u < HIX2_LFM3_DESC_LAYERS) {
            lfm3_mega_post_add_rmsnorm_sx(
                reinterpret_cast<G_CPTR(uint16_t)>(st->t1_va),
                reinterpret_cast<G_CPTR(uint16_t)>(layers[li].post_ffn_norm),
                reinterpret_cast<G_CPTR(uint16_t)>(st->n_va),
                (cta == 0u) ? reinterpret_cast<G_PTR(uint16_t)>(a.h_va) : nullptr,
                reinterpret_cast<G_CPTR(uint16_t)>(layers[li + 1u].op_norm),
                s_x,
                hidden, eps, tid, s_red);
        } else if (a.do_head != 0u) {
            lfm3_mega_post_add_rmsnorm_sx(
                reinterpret_cast<G_CPTR(uint16_t)>(st->t1_va),
                reinterpret_cast<G_CPTR(uint16_t)>(layers[li].post_ffn_norm),
                reinterpret_cast<G_CPTR(uint16_t)>(st->n_va),
                (cta == 0u) ? reinterpret_cast<G_PTR(uint16_t)>(a.h_va) : nullptr,
                reinterpret_cast<G_CPTR(uint16_t)>(st->embed_norm_va),
                s_x,
                hidden, eps, tid, s_red);
        } else if (cta == 0u) {
            lfm3_mega_rmsnorm_row(
                reinterpret_cast<G_CPTR(uint16_t)>(st->t1_va),
                reinterpret_cast<G_CPTR(uint16_t)>(layers[li].post_ffn_norm),
                reinterpret_cast<G_CPTR(uint16_t)>(st->n_va),
                reinterpret_cast<G_PTR(uint16_t)>(a.h_va),
                hidden, eps, tid, s_red);
        }
    }

    if (a.do_head == 0u || hix2_mega_sync_aborted(s_gen)) return;

    G_CPTR(Hix2Lfm3Hi4MegaState) st = get_st();
    const uint32_t mega_ctas = st->mega_ctas;
    const uint32_t global_wave = cta * 8u + wave;
    const uint32_t total_waves = mega_ctas * 8u;
    const uint32_t hidden = st->hidden;
    const uint32_t nv4_h = hidden >> 3;
    const uint32_t vocab = st->vocab_size;
    G_PTR(float) logits_p = (a.do_head == 2u) ? reinterpret_cast<G_PTR(float)>(st->logits_va) : nullptr;
    float bv = -1.0e30f;
    uint32_t bi = 0xFFFFFFFFu;

    if (st->lm_head_i8_va != 0ull && st->lm_head_i8_sc_va != 0ull) {
        float amax = 0.0f;
        uint4 my_x = make_uint4(0u, 0u, 0u, 0u);
        if (tid < nv4_h) {
            my_x = s_x[tid];
            const uint32_t w[4] = { my_x.x, my_x.y, my_x.z, my_x.w };
#pragma unroll
            for (int k = 0; k < 4; ++k) {
                float x0, x1;
                hix2_unpack_h2_word(w[k], x0, x1);
                amax = fmaxf(amax, fmaxf(fabsf(x0), fabsf(x1)));
            }
        }
        const float wmax = lfm3_hi4_block_max_256(amax, s_red);
        const float x_sc = (wmax > 0.0f && isfinite(wmax)) ? (wmax * (1.0f / 127.0f)) : 0.0f;
        const float x_inv = (x_sc > 0.0f) ? (1.0f / x_sc) : 0.0f;
        if (tid < nv4_h) {
            const uint32_t w[4] = { my_x.x, my_x.y, my_x.z, my_x.w };
            uint32_t lo = 0u, hi = 0u;
#pragma unroll
            for (int k = 0; k < 4; ++k) {
                float x0, x1;
                hix2_unpack_h2_word(w[k], x0, x1);
                int q0 = static_cast<int>(rintf(x0 * x_inv));
                int q1 = static_cast<int>(rintf(x1 * x_inv));
                q0 = (q0 < -127) ? -127 : ((q0 > 127) ? 127 : q0);
                q1 = (q1 < -127) ? -127 : ((q1 > 127) ? 127 : q1);
                const uint32_t pk = (static_cast<uint32_t>(static_cast<uint8_t>(q0))) |
                                    (static_cast<uint32_t>(static_cast<uint8_t>(q1)) << 8);
                if (k < 2) lo |= pk << (k * 16);
                else hi |= pk << ((k - 2) * 16);
            }
            s_aq[tid * 2u + 0u] = lo;
            s_aq[tid * 2u + 1u] = hi;
        }
        hix2_kir::kir_lds_barrier();

        const uint32_t nv4_i8 = hidden >> 4;
        G_CPTR(uint16_t) w_sc_p = reinterpret_cast<G_CPTR(uint16_t)>(st->lm_head_i8_sc_va);
        for (uint32_t r = global_wave; r < vocab; r += total_waves) {
            G_CPTR(uint4) w4 = reinterpret_cast<G_CPTR(uint4)>(st->lm_head_i8_va) + static_cast<uint64_t>(r) * nv4_i8;
            int acc_i = 0;
            uint32_t p = 0u;
            for (; p + 64u <= nv4_i8; p += 64u) {
                const uint4 w0 = lfm3_mega_load_u4_slc(&w4[p + lane]);
                const uint4 w1 = lfm3_mega_load_u4_slc(&w4[p + lane + 32u]);
                const uint4 x0 = s_aq4[p + lane];
                const uint4 x1 = s_aq4[p + lane + 32u];
                acc_i = hix2_kir::kir_dot4_i8(x0.x, w0.x, acc_i);
                acc_i = hix2_kir::kir_dot4_i8(x0.y, w0.y, acc_i);
                acc_i = hix2_kir::kir_dot4_i8(x0.z, w0.z, acc_i);
                acc_i = hix2_kir::kir_dot4_i8(x0.w, w0.w, acc_i);
                acc_i = hix2_kir::kir_dot4_i8(x1.x, w1.x, acc_i);
                acc_i = hix2_kir::kir_dot4_i8(x1.y, w1.y, acc_i);
                acc_i = hix2_kir::kir_dot4_i8(x1.z, w1.z, acc_i);
                acc_i = hix2_kir::kir_dot4_i8(x1.w, w1.w, acc_i);
            }
            for (; p + lane < nv4_i8; p += 32u) {
                const uint4 w0 = lfm3_mega_load_u4_slc(&w4[p + lane]);
                const uint4 x0 = s_aq4[p + lane];
                acc_i = hix2_kir::kir_dot4_i8(x0.x, w0.x, acc_i);
                acc_i = hix2_kir::kir_dot4_i8(x0.y, w0.y, acc_i);
                acc_i = hix2_kir::kir_dot4_i8(x0.z, w0.z, acc_i);
                acc_i = hix2_kir::kir_dot4_i8(x0.w, w0.w, acc_i);
            }
            const float tot = static_cast<float>(lfm3_hi4_wave_sum_i32(acc_i)) * (x_sc * hix2_h_bits2f(w_sc_p[r]));
            if (lane == 0u) {
                if (logits_p != nullptr) logits_p[r] = tot;
                if (tot > bv || (tot == bv && r < bi)) { bv = tot; bi = r; }
            }
        }
    } else {
        for (uint32_t r = global_wave; r < vocab; r += total_waves) {
            G_CPTR(uint4) w4 = reinterpret_cast<G_CPTR(uint4)>(st->embed_va) + static_cast<uint64_t>(r) * nv4_h;
            float s0 = 0.0f, s1 = 0.0f;
            uint32_t p = 0u;
            for (; p + 128u <= nv4_h; p += 128u) {
                const uint4 wv0 = lfm3_mega_load_u4_slc(&w4[p + lane]);
                const uint4 wv1 = lfm3_mega_load_u4_slc(&w4[p + lane + 32u]);
                const uint4 wv2 = lfm3_mega_load_u4_slc(&w4[p + lane + 64u]);
                const uint4 wv3 = lfm3_mega_load_u4_slc(&w4[p + lane + 96u]);
                const uint4 x0 = s_x[p + lane];
                const uint4 x1 = s_x[p + lane + 32u];
                const uint4 x2 = s_x[p + lane + 64u];
                const uint4 x3 = s_x[p + lane + 96u];
                hix2_dot_u4_pair_f16(x0, wv0, s0, x1, wv1, s1);
                hix2_dot_u4_pair_f16(x2, wv2, s0, x3, wv3, s1);
            }
            for (; p + 64u <= nv4_h; p += 64u) {
                hix2_dot_u4_pair_f16(
                    s_x[p + lane], lfm3_mega_load_u4_slc(&w4[p + lane]), s0,
                    s_x[p + lane + 32u], lfm3_mega_load_u4_slc(&w4[p + lane + 32u]), s1);
            }
            const float tot = hix2_wave_sum_f32(s0 + s1);
            if (lane == 0u) {
                if (logits_p != nullptr) logits_p[r] = tot;
                if (tot > bv || (tot == bv && r < bi)) { bv = tot; bi = r; }
            }
        }
    }

    if (lane == 0u) {
        s_amax_v[wave] = bv;
        s_amax_i[wave] = bi;
    }
    hix2_kir::kir_lds_barrier();
    if (wave == 0u) {
        float wv = (lane < 8u) ? s_amax_v[lane] : -1.0e30f;
        uint32_t wi = (lane < 8u) ? s_amax_i[lane] : 0xFFFFFFFFu;
        hix2_argmax_step<4>(wv, wi);
        hix2_argmax_step<2>(wv, wi);
        hix2_argmax_step<1>(wv, wi);
        if (lane == 0u) {
            reinterpret_cast<G_PTR(float)>(st->argmax_val_va)[cta] = wv;
            reinterpret_cast<G_PTR(uint32_t)>(st->argmax_idx_va)[cta] = wi;
        }
    }
    mega_sync();
    if (hix2_mega_sync_aborted(s_gen)) return;
    if (cta == 0u && wave == 0u) {
        G_CPTR(float) av = reinterpret_cast<G_CPTR(float)>(st->argmax_val_va);
        G_CPTR(uint32_t) ai = reinterpret_cast<G_CPTR(uint32_t)>(st->argmax_idx_va);
        float gb = -1.0e30f;
        uint32_t gi = 0xFFFFFFFFu;
        for (uint32_t c = lane; c < mega_ctas; c += 32u) {
            const float v = av[c];
            const uint32_t idx = ai[c];
            if (v > gb || (v == gb && idx < gi)) { gb = v; gi = idx; }
        }
        hix2_argmax_step<16>(gb, gi);
        hix2_argmax_step<8>(gb, gi);
        hix2_argmax_step<4>(gb, gi);
        hix2_argmax_step<2>(gb, gi);
        hix2_argmax_step<1>(gb, gi);
        if (lane == 0u) {
            reinterpret_cast<G_PTR(uint32_t)>(st->out_tok_va)[0] = gi;
        }
    }
}

extern "C" __global__ __launch_bounds__(32)
void hix2_lfm3_spotlight_accum_f16(Hix2Lfm3SpotlightArgs a) {
    const uint32_t lane = threadIdx.x;
    const uint32_t kp = blockIdx.x * 32u + lane;
    const uint32_t hd = a.head_dim;
    if (hd == 0u || hd > 128u || a.ctx_len == 0u || a.q_m == 0u) return;

    const bool weighted = (a.head_weights_va != 0u);
    const uint32_t n_q = a.n_q;
    const uint32_t n_kv = a.n_kv;
    const uint32_t G = n_q / n_kv;
    const uint32_t cpr = hd >> 3;
    const float scale = rsqrtf(static_cast<float>(hd));
    const bool valid_k = kp < a.ctx_len;
    const uint32_t k_pos = a.ctx_start + kp;

    G_CPTR(uint16_t) __restrict__ q = reinterpret_cast<G_CPTR(uint16_t)>(a.q_va);
    G_CPTR(uint16_t) __restrict__ k_cache = reinterpret_cast<G_CPTR(uint16_t)>(a.k_cache_va);
    G_CPTR(int32_t) __restrict__ block_table = reinterpret_cast<G_CPTR(int32_t)>(a.block_table_va);
    G_CPTR(float) __restrict__ lse = reinterpret_cast<G_CPTR(float)>(a.lse_va);
    G_CPTR(float) __restrict__ head_w = reinterpret_cast<G_CPTR(float)>(a.head_weights_va);
    G_CPTR(float) __restrict__ head_inv_t = reinterpret_cast<G_CPTR(float)>(a.head_inv_temps_va);
    G_PTR(float) __restrict__ out_scores = reinterpret_cast<G_PTR(float)>(a.out_scores_va);

    __shared__ __attribute__((aligned(16))) uint16_t Qs[128];
    __shared__ __attribute__((aligned(16))) uint16_t Ks[32 * 136];

    const uint32_t kvh0 = weighted ? 0u : (blockIdx.y / G);
    const uint32_t kvh1 = weighted ? n_kv : (kvh0 + 1u);
    const uint32_t h_single = blockIdx.y;
    const int32_t slot = valid_k ? lfm3_slot(block_table, k_pos, a.page_size) : 0;

    float acc = 0.0f;
    for (uint32_t kvh = kvh0; kvh < kvh1; ++kvh) {
        const uint64_t k_base = (static_cast<uint64_t>(slot) * n_kv + kvh) * hd;
        for (uint32_t c = 0u; c < cpr; ++c) {
            lfm3_u32x4 kv = {0u, 0u, 0u, 0u};
            if (valid_k) {
                kv = *reinterpret_cast<G_CPTR(lfm3_u32x4)>(k_cache + k_base + c * 8u);
            }
            *reinterpret_cast<lfm3_u32x4*>(&Ks[lane * 136u + c * 8u]) = kv;
        }
        hix2_kir::kir_lds_barrier();

        const uint32_t h0 = weighted ? (kvh * G) : h_single;
        const uint32_t h1 = weighted ? ((kvh + 1u) * G) : (h_single + 1u);
        for (uint32_t h = h0; h < h1; ++h) {
            const float w = weighted ? head_w[h] : 1.0f;
            if (w == 0.0f) continue;
            const float eff_scale = (head_inv_t != nullptr) ? (scale * head_inv_t[h]) : scale;

            for (uint32_t qi = 0u; qi < a.q_m; ++qi) {
                if (lane < cpr) {
                    *reinterpret_cast<lfm3_u32x4*>(&Qs[lane * 8u]) =
                        *reinterpret_cast<G_CPTR(lfm3_u32x4)>(q + (static_cast<uint64_t>(qi) * n_q + h) * hd + lane * 8u);
                }
                hix2_kir::kir_lds_barrier();

                float s = 0.0f;
                for (uint32_t c = 0u; c < cpr; ++c) {
                    const lfm3_u32x4 qv = *reinterpret_cast<const lfm3_u32x4*>(&Qs[c * 8u]);
                    const lfm3_u32x4 kv = *reinterpret_cast<const lfm3_u32x4*>(&Ks[lane * 136u + c * 8u]);
                    s = hix2_dot2_u32(qv[0], kv[0], s);
                    s = hix2_dot2_u32(qv[1], kv[1], s);
                    s = hix2_dot2_u32(qv[2], kv[2], s);
                    s = hix2_dot2_u32(qv[3], kv[3], s);
                }
                if (valid_k && k_pos <= (a.q_pos_start + qi)) {
                    const float lse_val = lse[static_cast<uint64_t>(qi) * n_q + h];
                    const float p = hw_exp2_f32((s * eff_scale - lse_val) * HIX2_LOG2E);
                    acc += p * w;
                }
                hix2_kir::kir_lds_barrier();
            }
        }
    }

    if (valid_k) {
        const uint64_t out_off = weighted ? static_cast<uint64_t>(kp) : (static_cast<uint64_t>(h_single) * a.ctx_len + kp);
        out_scores[out_off] += acc * a.inv_q_total;
    }
}
