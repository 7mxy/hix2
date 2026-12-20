#include "hix2_abi.h"
#include "hix2_common.h"

namespace {

__device__ __forceinline__ float m5_sigmoid_f32(float x) {
    return 1.0f / (1.0f + expf(-x));
}

__device__ __forceinline__ float m5_softplus_f32(float x) {
    if (x > 20.0f) return x;
    return log1pf(expf(x));
}

__device__ __forceinline__ float m5_silu_f32(float x) {
    return x * m5_sigmoid_f32(x);
}

__device__ __forceinline__ float m5_block_sum_256(float v, int tid, float* s_red) {
    const int wave = tid >> 5;
    const int lane = tid & 31;
    const float wv = hix2_wave_sum_f32(v);
    if (lane == 0) s_red[wave] = wv;
    __syncthreads();
    if (wave == 0) {
        float tot = (lane < 8) ? s_red[lane] : 0.0f;
        tot += hix2_shfl_xor_f32<4>(tot);
        tot += hix2_shfl_xor_f32<2>(tot);
        tot += hix2_shfl_xor_f32<1>(tot);
        if (lane == 0) s_red[0] = tot;
    }
    __syncthreads();
    return s_red[0];
}

__device__ __forceinline__ float m5_block_sum_128(float v, int tid, float* s_red) {
    const int wave = tid >> 5;
    const int lane = tid & 31;
    const float wv = hix2_wave_sum_f32(v);
    if (lane == 0) s_red[wave] = wv;
    __syncthreads();
    if (wave == 0) {
        float tot = (lane < 4) ? s_red[lane] : 0.0f;
        tot += hix2_shfl_xor_f32<2>(tot);
        tot += hix2_shfl_xor_f32<1>(tot);
        if (lane == 0) s_red[0] = tot;
    }
    __syncthreads();
    return s_red[0];
}

__device__ __forceinline__ float m5_block_sum_64(float v, int tid, float* s_red) {
    const int wave = tid >> 5;
    const int lane = tid & 31;
    const float wv = hix2_wave_sum_f32(v);
    if (lane == 0) s_red[wave] = wv;
    __syncthreads();
    const float tot = s_red[0] + s_red[1];
    __syncthreads();
    return tot;
}

__device__ __forceinline__ uint32_t m5_float_to_ord(float f) {
    const uint32_t u = __float_as_uint(f);
    return (u & 0x80000000u) ? ~u : (u | 0x80000000u);
}

__device__ __forceinline__ uint16_t m5_gdp_conv4_step(
    float w0, float w1, float w2, float w3,
    uint16_t& h0, uint16_t& h1, uint16_t& h2, uint16_t x_b
) {
    const float y = w0 * hix2_h_bits2f(h0) + w1 * hix2_h_bits2f(h1) +
                    w2 * hix2_h_bits2f(h2) + w3 * hix2_h_bits2f(x_b);
    h0 = h1;
    h1 = h2;
    h2 = x_b;
    return hix2_f2h_bits(m5_silu_f32(y));
}

}  // namespace

// ---------------------------------------------------------------------------
// 1. Wide Residual: Embedding Init, Fused Read+RMSNorm, Fused Write
// ---------------------------------------------------------------------------

// Grid: (m_tokens, ceil(hidden_size / 256), 1), Block: (256)
extern "C" __global__ __launch_bounds__(256)
void hix2_mistral5_wide_embed_init_f16(Hix2Mistral5WideEmbedArgs args) {
    const uint32_t t = static_cast<uint32_t>(blockIdx.x);
    const uint32_t d = static_cast<uint32_t>(blockIdx.y) * 256u + static_cast<uint32_t>(threadIdx.x);
    if (t >= args.m_tokens || d >= args.hidden_size) return;

    const uint32_t tok = reinterpret_cast<G_CPTR(uint32_t)>(args.tokens_va)[t];
    const uint16_t v = reinterpret_cast<G_CPTR(uint16_t)>(args.emb_va)[
        static_cast<uint64_t>(tok) * args.hidden_size + d];
    G_PTR(uint16_t) dst = reinterpret_cast<G_PTR(uint16_t)>(args.streams_va) +
                          static_cast<uint64_t>(t) * args.num_streams * args.hidden_size;
    for (uint32_t s = 0u; s < args.num_streams; ++s) {
        dst[static_cast<uint64_t>(s) * args.hidden_size + d] = v;
    }
}

// Grid: (m_tokens, 1, 1), Block: (256)
extern "C" __global__ __launch_bounds__(256)
void hix2_mistral5_wide_read_rmsnorm_f16(Hix2Mistral5WideReadNormArgs args) {
    const uint32_t t = static_cast<uint32_t>(blockIdx.x);
    if (t >= args.m_tokens) return;

    const int tid = static_cast<int>(threadIdx.x);
    __shared__ float s_w[8];
    __shared__ float s_red[8];

    G_CPTR(float) rlog = reinterpret_cast<G_CPTR(float)>(args.read_logit_va);
    const uint32_t S = args.num_streams;
    if (static_cast<uint32_t>(tid) < S && static_cast<uint32_t>(tid) < 8u) {
        s_w[tid] = m5_sigmoid_f32(rlog[tid]);
    }
    __syncthreads();

    const uint32_t H = args.hidden_size;
    G_CPTR(uint16_t) st_row = reinterpret_cast<G_CPTR(uint16_t)>(args.streams_va) +
                              static_cast<uint64_t>(t) * S * H;
    G_PTR(uint16_t) out_row = reinterpret_cast<G_PTR(uint16_t)>(args.out_va) +
                              static_cast<uint64_t>(t) * H;

    float sq = 0.0f;
    for (uint32_t d = static_cast<uint32_t>(tid); d < H; d += 256u) {
        float acc = 0.0f;
        for (uint32_t s = 0u; s < S; ++s) {
            acc += s_w[s] * hix2_h_bits2f(st_row[static_cast<uint64_t>(s) * H + d]);
        }
        sq += acc * acc;
        if (args.norm_w_va == 0ull) {
            out_row[d] = hix2_f2h_bits(acc);
        }
    }
    if (args.norm_w_va == 0ull) return;

    const float tot_sq = m5_block_sum_256(sq, tid, s_red);
    const float inv_rms = rsqrtf(tot_sq / static_cast<float>(H) + args.eps);
    G_CPTR(uint16_t) nw = reinterpret_cast<G_CPTR(uint16_t)>(args.norm_w_va);

    for (uint32_t d = static_cast<uint32_t>(tid); d < H; d += 256u) {
        float acc = 0.0f;
        for (uint32_t s = 0u; s < S; ++s) {
            acc += s_w[s] * hix2_h_bits2f(st_row[static_cast<uint64_t>(s) * H + d]);
        }
        out_row[d] = hix2_f2h_bits((acc * inv_rms) * hix2_h_bits2f(nw[d]));
    }
}

// Grid: (m_tokens, ceil(hidden_size / 256), 1), Block: (256)
extern "C" __global__ __launch_bounds__(256)
void hix2_mistral5_wide_write_f16(Hix2Mistral5WideWriteArgs args) {
    const uint32_t t = static_cast<uint32_t>(blockIdx.x);
    const uint32_t d = static_cast<uint32_t>(blockIdx.y) * 256u + static_cast<uint32_t>(threadIdx.x);
    if (t >= args.m_tokens || d >= args.hidden_size) return;

    const uint32_t H = args.hidden_size;
    const uint32_t S = args.num_streams;
    const uint64_t y_idx = static_cast<uint64_t>(t) * H + d;
    float y = hix2_h_bits2f(reinterpret_cast<G_CPTR(uint16_t)>(args.y0_va)[y_idx]);
    if (args.y1_va != 0ull) {
        y += hix2_h_bits2f(reinterpret_cast<G_CPTR(uint16_t)>(args.y1_va)[y_idx]);
    }

    G_CPTR(float) ret_l = reinterpret_cast<G_CPTR(float)>(args.ret_logit_va);
    G_CPTR(float) wrt_l = reinterpret_cast<G_CPTR(float)>(args.write_logit_va);
    G_PTR(uint16_t) st_row = reinterpret_cast<G_PTR(uint16_t)>(args.streams_va) +
                             static_cast<uint64_t>(t) * S * H;

    for (uint32_t s = 0u; s < S; ++s) {
        const float r_fac = 1.0f - args.max_forget * m5_sigmoid_f32(-ret_l[s]);
        const float w_fac = 2.0f * m5_sigmoid_f32(wrt_l[s]);
        const uint64_t idx = static_cast<uint64_t>(s) * H + d;
        const float prev = hix2_h_bits2f(st_row[idx]);
        st_row[idx] = hix2_f2h_bits(r_fac * prev + w_fac * y);
    }
}

// ---------------------------------------------------------------------------
// 2. Clamped ReLU^2, LayerNorm, RMSNorm+Residual, MTP Concat Prep
// ---------------------------------------------------------------------------

// Grid: (ceil(n_elems / 256), 1, 1), Block: (256)
extern "C" __global__ __launch_bounds__(256)
void hix2_mistral5_clamped_relu2_f16(Hix2Mistral5ActArgs args) {
    const uint32_t idx = static_cast<uint32_t>(blockIdx.x) * 256u + static_cast<uint32_t>(threadIdx.x);
    if (idx >= args.n_elems) return;

    float v = hix2_h_bits2f(reinterpret_cast<G_CPTR(uint16_t)>(args.x_va)[idx]);
    if (v <= 0.0f) {
        v = 0.0f;
    } else {
        const float z = (args.clamp_scale > 0.0f)
            ? (args.clamp_scale * tanhf(v / args.clamp_scale))
            : v;
        v = z * z;
    }
    reinterpret_cast<G_PTR(uint16_t)>(args.out_va)[idx] = hix2_f2h_bits(v);
}

// Grid: (m_tokens, 1, 1), Block: (256)
extern "C" __global__ __launch_bounds__(256)
void hix2_mistral5_layernorm_f16(Hix2Mistral5LayerNormArgs args) {
    const uint32_t t = static_cast<uint32_t>(blockIdx.x);
    if (t >= args.m_tokens) return;

    const int tid = static_cast<int>(threadIdx.x);
    __shared__ float s_red[8];
    const uint32_t H = args.hidden_size;
    G_CPTR(uint16_t) x_row = reinterpret_cast<G_CPTR(uint16_t)>(args.x_va) + static_cast<uint64_t>(t) * H;
    G_CPTR(uint16_t) w_p = reinterpret_cast<G_CPTR(uint16_t)>(args.w_va);
    G_CPTR(uint16_t) b_p = (args.b_va != 0ull) ? reinterpret_cast<G_CPTR(uint16_t)>(args.b_va) : nullptr;
    G_PTR(uint16_t) out_row = reinterpret_cast<G_PTR(uint16_t)>(args.out_va) + static_cast<uint64_t>(t) * H;

    float sum = 0.0f;
    for (uint32_t d = static_cast<uint32_t>(tid); d < H; d += 256u) {
        sum += hix2_h_bits2f(x_row[d]);
    }
    const float mean = m5_block_sum_256(sum, tid, s_red) / static_cast<float>(H);

    float var_sum = 0.0f;
    for (uint32_t d = static_cast<uint32_t>(tid); d < H; d += 256u) {
        const float df = hix2_h_bits2f(x_row[d]) - mean;
        var_sum += df * df;
    }
    const float inv_std = rsqrtf(m5_block_sum_256(var_sum, tid, s_red) / static_cast<float>(H) + args.eps);

    for (uint32_t d = static_cast<uint32_t>(tid); d < H; d += 256u) {
        const float norm = (hix2_h_bits2f(x_row[d]) - mean) * inv_std;
        const float bias = (b_p != nullptr) ? hix2_h_bits2f(b_p[d]) : 0.0f;
        out_row[d] = hix2_f2h_bits(norm * hix2_h_bits2f(w_p[d]) + bias);
    }
}

// Grid: (m_tokens, 1, 1), Block: (256)
extern "C" __global__ __launch_bounds__(256)
void hix2_mistral5_rmsnorm_add_f16(Hix2Mistral5RmsNormAddArgs args) {
    const uint32_t t = static_cast<uint32_t>(blockIdx.x);
    if (t >= args.m_tokens) return;

    const int tid = static_cast<int>(threadIdx.x);
    __shared__ float s_red[8];
    const uint32_t H = args.hidden_size;
    const uint64_t row_off = static_cast<uint64_t>(t) * H;
    G_CPTR(uint16_t) x_row = reinterpret_cast<G_CPTR(uint16_t)>(args.x_va) + row_off;
    G_CPTR(uint16_t) a0_row = (args.add0_va != 0ull) ? (reinterpret_cast<G_CPTR(uint16_t)>(args.add0_va) + row_off) : nullptr;
    G_CPTR(uint16_t) a1_row = (args.add1_va != 0ull) ? (reinterpret_cast<G_CPTR(uint16_t)>(args.add1_va) + row_off) : nullptr;
    G_CPTR(uint16_t) nw = reinterpret_cast<G_CPTR(uint16_t)>(args.norm_w_va);
    G_PTR(uint16_t) out_res = (args.out_res_va != 0ull) ? (reinterpret_cast<G_PTR(uint16_t)>(args.out_res_va) + row_off) : nullptr;
    G_PTR(uint16_t) out_norm = (args.out_norm_va != 0ull) ? (reinterpret_cast<G_PTR(uint16_t)>(args.out_norm_va) + row_off) : nullptr;

    float sq = 0.0f;
    for (uint32_t d = static_cast<uint32_t>(tid); d < H; d += 256u) {
        float v = hix2_h_bits2f(x_row[d]);
        if (a0_row != nullptr) v += hix2_h_bits2f(a0_row[d]);
        if (a1_row != nullptr) v += hix2_h_bits2f(a1_row[d]);
        sq += v * v;
        if (out_res != nullptr) out_res[d] = hix2_f2h_bits(v);
    }
    if (out_norm == nullptr) return;
    const float inv_rms = rsqrtf(m5_block_sum_256(sq, tid, s_red) / static_cast<float>(H) + args.eps);
    for (uint32_t d = static_cast<uint32_t>(tid); d < H; d += 256u) {
        float v;
        if (out_res != nullptr) {
            v = hix2_h_bits2f(out_res[d]);
        } else {
            v = hix2_h_bits2f(x_row[d]);
            if (a0_row != nullptr) v += hix2_h_bits2f(a0_row[d]);
            if (a1_row != nullptr) v += hix2_h_bits2f(a1_row[d]);
        }
        out_norm[d] = hix2_f2h_bits((v * inv_rms) * hix2_h_bits2f(nw[d]));
    }
}

// Grid: (m_tokens, 2, 1), Block: (256)
// blockIdx.y == 0 normalizes hidden, blockIdx.y == 1 normalizes embed into out[m, 2*H]
extern "C" __global__ __launch_bounds__(256)
void hix2_mistral5_mtp_prep_f16(Hix2Mistral5MtpPrepArgs args) {
    const uint32_t t = static_cast<uint32_t>(blockIdx.x);
    const uint32_t which = static_cast<uint32_t>(blockIdx.y);
    if (t >= args.m_tokens || which >= 2u) return;

    const int tid = static_cast<int>(threadIdx.x);
    __shared__ float s_red[8];
    const uint32_t H = args.hidden_size;
    const uint64_t src_va = (which == 0u) ? args.hidden_va : args.embed_va;
    const uint64_t nw_va = (which == 0u) ? args.norm_h_va : args.norm_e_va;
    const uint32_t dst_slot = (args.swap_order != 0u) ? (1u - which) : which;

    G_CPTR(uint16_t) src_row = reinterpret_cast<G_CPTR(uint16_t)>(src_va) + static_cast<uint64_t>(t) * H;
    G_CPTR(uint16_t) nw = reinterpret_cast<G_CPTR(uint16_t)>(nw_va);
    G_PTR(uint16_t) out_row = reinterpret_cast<G_PTR(uint16_t)>(args.out_va) +
                              static_cast<uint64_t>(t) * (2u * H) + static_cast<uint64_t>(dst_slot) * H;

    float sq = 0.0f;
    for (uint32_t d = static_cast<uint32_t>(tid); d < H; d += 256u) {
        const float v = hix2_h_bits2f(src_row[d]);
        sq += v * v;
    }
    const float inv_rms = rsqrtf(m5_block_sum_256(sq, tid, s_red) / static_cast<float>(H) + args.eps);
    for (uint32_t d = static_cast<uint32_t>(tid); d < H; d += 256u) {
        out_row[d] = hix2_f2h_bits((hix2_h_bits2f(src_row[d]) * inv_rms) * hix2_h_bits2f(nw[d]));
    }
}

// ---------------------------------------------------------------------------
// 3. Gated Delta Product (GDP): Causal Conv4+SiLU & 3-Householder Recurrence
// ---------------------------------------------------------------------------

// Grid: (ceil(channels / 256), 1, 1), Block: (256)
extern "C" __global__ __launch_bounds__(256)
void hix2_mistral5_gdp_conv4_silu_f16(Hix2Mistral5GdpConvArgs args) {
    const uint32_t c = static_cast<uint32_t>(blockIdx.x) * 256u + static_cast<uint32_t>(threadIdx.x);
    if (c >= args.channels) return;

    const uint32_t C = args.channels;
    G_PTR(uint16_t) qkv = reinterpret_cast<G_PTR(uint16_t)>(args.qkv_io_va);
    G_CPTR(uint16_t) cw = reinterpret_cast<G_CPTR(uint16_t)>(args.conv_w_va) + static_cast<uint64_t>(c) * 4u;
    G_PTR(uint16_t) st = reinterpret_cast<G_PTR(uint16_t)>(args.conv_state_io_va) + static_cast<uint64_t>(c) * 3u;

    const float w0 = hix2_h_bits2f(cw[0]);
    const float w1 = hix2_h_bits2f(cw[1]);
    const float w2 = hix2_h_bits2f(cw[2]);
    const float w3 = hix2_h_bits2f(cw[3]);

    uint16_t h0 = st[0], h1 = st[1], h2 = st[2];
    for (uint32_t t = 0u; t < args.m_tokens; ++t) {
        const uint64_t idx = static_cast<uint64_t>(t) * C + c;
        qkv[idx] = m5_gdp_conv4_step(w0, w1, w2, w3, h0, h1, h2, qkv[idx]);
    }
    if (args.update_state != 0u) {
        st[0] = h0; st[1] = h1; st[2] = h2;
    }
}

// Grid: (ceil(channels / 256), 1, 1), Block: (256)
extern "C" __global__ __launch_bounds__(256)
void hix2_mistral5_gdp_conv4_silu_banked_f16(Hix2Mistral5GdpConvBankedArgs args) {
    const uint32_t c = static_cast<uint32_t>(blockIdx.x) * 256u + static_cast<uint32_t>(threadIdx.x);
    if (c >= args.channels || args.num_banks == 0u) return;

    const uint32_t C = args.channels;
    G_PTR(uint16_t) qkv = reinterpret_cast<G_PTR(uint16_t)>(args.qkv_io_va);
    G_CPTR(uint16_t) cw = reinterpret_cast<G_CPTR(uint16_t)>(args.conv_w_va) + static_cast<uint64_t>(c) * 4u;
    G_CPTR(uint16_t) st_init = reinterpret_cast<G_CPTR(uint16_t)>(args.conv_state_bank_vas[args.base_bank]) +
                               static_cast<uint64_t>(c) * 3u;

    const float w0 = hix2_h_bits2f(cw[0]);
    const float w1 = hix2_h_bits2f(cw[1]);
    const float w2 = hix2_h_bits2f(cw[2]);
    const float w3 = hix2_h_bits2f(cw[3]);

    uint16_t h0 = st_init[0], h1 = st_init[1], h2 = st_init[2];
    for (uint32_t t = 0u; t < args.m_tokens; ++t) {
        const uint64_t idx = static_cast<uint64_t>(t) * C + c;
        qkv[idx] = m5_gdp_conv4_step(w0, w1, w2, w3, h0, h1, h2, qkv[idx]);
        const uint32_t dst_bank = (args.base_bank + t) % args.num_banks;
        G_PTR(uint16_t) st_dst = reinterpret_cast<G_PTR(uint16_t)>(args.conv_state_bank_vas[dst_bank]) +
                                 static_cast<uint64_t>(c) * 3u;
        st_dst[0] = h0; st_dst[1] = h1; st_dst[2] = h2;
    }
}

namespace {

template <bool BANKED, typename ArgsT>
__device__ __forceinline__ void m5_gdp_step_impl(const ArgsT& args) {
    const uint32_t hv = static_cast<uint32_t>(blockIdx.x);
    if (hv >= args.num_heads) return;

    const int tid = static_cast<int>(threadIdx.x);
    const int wave = tid >> 5;
    const int lane = tid & 31;

    // 32 KB state tile + vectors in LDS -> zero VGPR spills for d_v=64, d_k=128
    __shared__ float s_S[64 * 128];
    __shared__ float s_vec[128];
    __shared__ float s_dot[64];
    __shared__ float s_red[4];

    const uint64_t head_state_elems = 64u * 128u;
    G_CPTR(float) st_src = nullptr;
    if constexpr (BANKED) {
        st_src = reinterpret_cast<G_CPTR(float)>(args.state_bank_vas[args.base_bank]) +
                 static_cast<uint64_t>(hv) * head_state_elems;
    } else {
        st_src = reinterpret_cast<G_CPTR(float)>(args.state_io_va) +
                 static_cast<uint64_t>(hv) * head_state_elems;
    }

#pragma unroll 4
    for (uint32_t dv = 0u; dv < 64u; ++dv) {
        s_S[dv * 128u + static_cast<uint32_t>(tid)] = st_src[static_cast<uint64_t>(dv) * 128u + tid];
    }
    __syncthreads();

    G_CPTR(uint16_t) q_p = reinterpret_cast<G_CPTR(uint16_t)>(args.q_va);
    G_CPTR(uint16_t) k_p = reinterpret_cast<G_CPTR(uint16_t)>(args.k_va);
    G_CPTR(uint16_t) v_p = reinterpret_cast<G_CPTR(uint16_t)>(args.v_va);
    G_CPTR(uint16_t) a_p = reinterpret_cast<G_CPTR(uint16_t)>(args.a_va);
    G_CPTR(uint16_t) b_p = reinterpret_cast<G_CPTR(uint16_t)>(args.b_va);
    G_CPTR(uint16_t) z_p = reinterpret_cast<G_CPTR(uint16_t)>(args.z_va);
    G_CPTR(uint16_t) nw_p = reinterpret_cast<G_CPTR(uint16_t)>(args.norm_w_va) + static_cast<uint64_t>(hv) * 64u;
    G_PTR(uint16_t) out_p = reinterpret_cast<G_PTR(uint16_t)>(args.out_va);

    const float exp_a = expf(reinterpret_cast<G_CPTR(float)>(args.a_log_va)[hv]);
    const float dt_b = reinterpret_cast<G_CPTR(float)>(args.dt_bias_va)[hv];
    const float nw_val = (tid < 64) ? hix2_h_bits2f(nw_p[tid]) : 0.0f;

    for (uint32_t t = 0u; t < args.m_tokens; ++t) {
        const float a_raw = hix2_h_bits2f(a_p[static_cast<uint64_t>(t) * args.num_heads + hv]);
        const float decay_t = expf(-exp_a * m5_softplus_f32(a_raw + dt_b));

        // 3 Householder delta-rule updates: k is [T, n_h, 3, 128], v is [T, n_h, 3, 64]
#pragma unroll 1
        for (uint32_t hh = 0u; hh < 3u; ++hh) {
            const float kf = hix2_h_bits2f(k_p[((static_cast<uint64_t>(t) * args.num_heads + hv) * 3u + hh) * 128u + tid]);
            const float k_sq = m5_block_sum_128(kf * kf, tid, s_red);
            const float kn = kf * rsqrtf(k_sq + args.l2_eps);
            s_vec[tid] = kn;
            __syncthreads();

            const float beta = m5_sigmoid_f32(hix2_h_bits2f(b_p[(static_cast<uint64_t>(t) * args.num_heads + hv) * 3u + hh]));
            const float decay = (hh == 0u) ? decay_t : 1.0f;

            // Compute s_dot[dv] = sum_{dk=0..127} s_S[dv, dk] * s_vec[dk] across 4 warps (4 rows/step)
#pragma unroll 2
            for (int r0 = 0; r0 < 64; r0 += 4) {
                const int dv = r0 + wave;
                float dsum = s_S[dv * 128 + lane] * s_vec[lane]
                           + s_S[dv * 128 + 32 + lane] * s_vec[32 + lane]
                           + s_S[dv * 128 + 64 + lane] * s_vec[64 + lane]
                           + s_S[dv * 128 + 96 + lane] * s_vec[96 + lane];
                dsum = hix2_wave_sum_f32(dsum);
                if (lane == 0) s_dot[dv] = dsum;
            }
            __syncthreads();

            const float kv_scale_kn = s_vec[tid] * beta;
            const uint64_t v_base = ((static_cast<uint64_t>(t) * args.num_heads + hv) * 3u + hh) * 64u;
#pragma unroll 4
            for (uint32_t dv = 0u; dv < 64u; ++dv) {
                const float vf = hix2_h_bits2f(v_p[v_base + dv]);
                const float delta = vf - decay * s_dot[dv];
                s_S[dv * 128u + static_cast<uint32_t>(tid)] = decay * s_S[dv * 128u + static_cast<uint32_t>(tid)] + kv_scale_kn * delta;
            }
            __syncthreads();
        }

        // Readout y = S @ qn, then per-head RMSNorm + SiLU(z) gate
        const float qf = hix2_h_bits2f(q_p[(static_cast<uint64_t>(t) * args.num_heads + hv) * 128u + tid]);
        const float q_sq = m5_block_sum_128(qf * qf, tid, s_red);
        s_vec[tid] = qf * rsqrtf(q_sq + args.l2_eps) * args.q_scale;
        __syncthreads();

#pragma unroll 2
        for (int r0 = 0; r0 < 64; r0 += 4) {
            const int dv = r0 + wave;
            float ysum = s_S[dv * 128 + lane] * s_vec[lane]
                       + s_S[dv * 128 + 32 + lane] * s_vec[32 + lane]
                       + s_S[dv * 128 + 64 + lane] * s_vec[64 + lane]
                       + s_S[dv * 128 + 96 + lane] * s_vec[96 + lane];
            ysum = hix2_wave_sum_f32(ysum);
            if (lane == 0) s_dot[dv] = ysum;
        }
        __syncthreads();

        const float yg = (tid < 64) ? (s_dot[tid] * m5_silu_f32(hix2_h_bits2f(z_p[(static_cast<uint64_t>(t) * args.num_heads + hv) * 64u + tid]))) : 0.0f;
        const float y_sq = m5_block_sum_128(yg * yg, tid, s_red);
        if (tid < 64) {
            const float inv_rms = rsqrtf(y_sq / 64.0f + args.norm_eps);
            const uint64_t o_idx = (static_cast<uint64_t>(t) * args.num_heads + hv) * 64u + tid;
            out_p[o_idx] = hix2_f2h_bits((yg * inv_rms) * nw_val);
        }
        __syncthreads();

        if constexpr (BANKED) {
            const uint32_t dst_bank = (args.base_bank + t) % args.num_banks;
            G_PTR(float) st_dst = reinterpret_cast<G_PTR(float)>(args.state_bank_vas[dst_bank]) +
                                  static_cast<uint64_t>(hv) * head_state_elems;
#pragma unroll 4
            for (uint32_t dv = 0u; dv < 64u; ++dv) {
                st_dst[static_cast<uint64_t>(dv) * 128u + tid] = s_S[dv * 128u + static_cast<uint32_t>(tid)];
            }
            __syncthreads();
        }
    }

    if constexpr (!BANKED) {
        if (args.update_state != 0u) {
            G_PTR(float) st_dst = reinterpret_cast<G_PTR(float)>(args.state_io_va) +
                                  static_cast<uint64_t>(hv) * head_state_elems;
#pragma unroll 4
            for (uint32_t dv = 0u; dv < 64u; ++dv) {
                st_dst[static_cast<uint64_t>(dv) * 128u + tid] = s_S[dv * 128u + static_cast<uint32_t>(tid)];
            }
        }
    }
}

}  // namespace

// Grid: (num_heads, 1, 1), Block: (128)
extern "C" __global__ __launch_bounds__(128)
void hix2_mistral5_gdp_step_f32(Hix2Mistral5GdpStepArgs args) {
    m5_gdp_step_impl<false>(args);
}

// Grid: (num_heads, 1, 1), Block: (128)
extern "C" __global__ __launch_bounds__(128)
void hix2_mistral5_gdp_step_banked_f32(Hix2Mistral5GdpStepBankedArgs args) {
    if (args.num_banks == 0u) return;
    m5_gdp_step_impl<true>(args);
}

// ---------------------------------------------------------------------------
// 4. DSA Sparse MQA (NoPE, hd=256, n_kv=1) + Indexer Top-K Selection
// ---------------------------------------------------------------------------

// Grid: (m_tokens, ceil(max(head_dim, idx_dim) / 256), 1), Block: (256)
extern "C" __global__ __launch_bounds__(256)
void hix2_mistral5_dsa_kv_commit_f16(Hix2Mistral5DsaKvCommitArgs args) {
    const uint32_t t = static_cast<uint32_t>(blockIdx.x);
    const uint32_t d = static_cast<uint32_t>(blockIdx.y) * 256u + static_cast<uint32_t>(threadIdx.x);
    if (t >= args.m_tokens) return;

    const uint32_t pos0 = (args.pos_ptr_va != 0ull) ? *reinterpret_cast<G_CPTR(uint32_t)>(args.pos_ptr_va) : 0u;
    const uint32_t pos = pos0 + t;
    if (pos >= args.max_seq_len) return;

    if (d < args.head_dim) {
        const uint64_t src_off = static_cast<uint64_t>(t) * args.head_dim + d;
        const uint64_t dst_off = static_cast<uint64_t>(pos) * args.head_dim + d;
        reinterpret_cast<G_PTR(uint16_t)>(args.k_cache_va)[dst_off] = reinterpret_cast<G_CPTR(uint16_t)>(args.k_in_va)[src_off];
        reinterpret_cast<G_PTR(uint16_t)>(args.v_cache_va)[dst_off] = reinterpret_cast<G_CPTR(uint16_t)>(args.v_in_va)[src_off];
    }
    if (args.idx_k_cache_va != 0ull && d < args.idx_dim) {
        const uint64_t isrc = static_cast<uint64_t>(t) * args.idx_dim + d;
        const uint64_t idst = static_cast<uint64_t>(pos) * args.idx_dim + d;
        reinterpret_cast<G_PTR(uint16_t)>(args.idx_k_cache_va)[idst] = reinterpret_cast<G_CPTR(uint16_t)>(args.idx_k_in_va)[isrc];
    }
}

// Grid: (ceil(scores_stride / 32), m_tokens, 1), Block: (128) -> 1 wave per key position
extern "C" __global__ __launch_bounds__(128)
void hix2_mistral5_dsa_idx_scores_f16(Hix2Mistral5DsaIdxScoresArgs args) {
    const uint32_t m = static_cast<uint32_t>(blockIdx.y);
    const uint32_t wave = static_cast<uint32_t>(threadIdx.x) >> 5;
    const uint32_t lane = static_cast<uint32_t>(threadIdx.x) & 31u;
    const uint32_t k_pos = static_cast<uint32_t>(blockIdx.x) * 4u + wave;
    if (m >= args.m_tokens || k_pos >= args.scores_stride) return;

    const uint32_t q_start = (args.q_start_ptr_va != 0ull)
        ? *reinterpret_cast<G_CPTR(uint32_t)>(args.q_start_ptr_va)
        : args.q_start_imm;
    const uint32_t q_abs = q_start + m;

    G_PTR(float) sc_out = reinterpret_cast<G_PTR(float)>(args.scores_out_va) +
                          static_cast<uint64_t>(m) * args.scores_stride;
    if (k_pos > q_abs) {
        if (lane == 0u) sc_out[k_pos] = -1.0e30f;
        return;
    }

    const uint32_t H = args.n_heads;
    const uint32_t D = args.head_dim; // 128
    G_CPTR(uint16_t) q_m = reinterpret_cast<G_CPTR(uint16_t)>(args.q_idx_va) + static_cast<uint64_t>(m) * H * D;
    G_CPTR(uint16_t) w_m = reinterpret_cast<G_CPTR(uint16_t)>(args.w_proj_va) + static_cast<uint64_t>(m) * H;
    G_CPTR(uint16_t) k_row = reinterpret_cast<G_CPTR(uint16_t)>(args.k_idx_cache_va) + static_cast<uint64_t>(k_pos) * D;

    float kv[4];
    for (uint32_t i = 0u; i < 4u; ++i) {
        const uint32_t d = lane + i * 32u;
        kv[i] = (d < D) ? hix2_h_bits2f(k_row[d]) : 0.0f;
    }

    float total = 0.0f;
    for (uint32_t h = 0u; h < H; ++h) {
        float dot = 0.0f;
        for (uint32_t i = 0u; i < 4u; ++i) {
            const uint32_t d = lane + i * 32u;
            if (d < D) dot += kv[i] * hix2_h_bits2f(q_m[static_cast<uint64_t>(h) * D + d]);
        }
        dot = hix2_wave_sum_f32(dot);
        if (lane == 0u && dot > 0.0f) {
            total += dot * (hix2_h_bits2f(w_m[h]) * args.scale);
        }
    }
    if (lane == 0u) {
        sc_out[k_pos] = total;
    }
}

// Grid: (m_tokens, 1, 1), Block: (256)
extern "C" __global__ __launch_bounds__(256)
void hix2_mistral5_dsa_idx_topk_select(Hix2Mistral5DsaIdxTopkArgs args) {
    const uint32_t m = static_cast<uint32_t>(blockIdx.x);
    if (m >= args.m_tokens || args.topk == 0u) return;

    const uint32_t tid = static_cast<uint32_t>(threadIdx.x);
    const uint32_t q_start = (args.q_start_ptr_va != 0ull)
        ? *reinterpret_cast<G_CPTR(uint32_t)>(args.q_start_ptr_va)
        : args.q_start_imm;
    const uint32_t n_valid = q_start + m + 1u;

    G_PTR(int32_t) out_ids = reinterpret_cast<G_PTR(int32_t)>(args.topk_ids_va) + static_cast<uint64_t>(m) * args.topk;
    if (n_valid <= args.topk) {
        for (uint32_t i = tid; i < args.topk; i += 256u) {
            out_ids[i] = (i < n_valid) ? static_cast<int32_t>(i) : -1;
        }
        return;
    }

    __shared__ uint32_t s_hist[256];
    __shared__ uint32_t s_prefix;
    __shared__ uint32_t s_mask;
    __shared__ uint32_t s_need;
    __shared__ uint32_t s_out_gt;

    G_CPTR(float) sc_row = reinterpret_cast<G_CPTR(float)>(args.scores_va) + static_cast<uint64_t>(m) * args.scores_stride;
    if (tid == 0u) {
        s_prefix = 0u;
        s_mask = 0u;
        s_need = args.topk;
    }
    __syncthreads();

    for (int pass = 0; pass < 4; ++pass) {
        const uint32_t shift = static_cast<uint32_t>(24 - pass * 8);
        s_hist[tid] = 0u;
        __syncthreads();

        const uint32_t pfx = s_prefix;
        const uint32_t msk = s_mask;
        for (uint32_t i = tid; i < n_valid; i += 256u) {
            const uint32_t ord = m5_float_to_ord(sc_row[i]);
            if ((ord & msk) == pfx) {
                const uint32_t bucket = (ord >> shift) & 0xFFu;
                atomicAdd(&s_hist[bucket], 1u);
            }
        }
        __syncthreads();

        if (tid == 0u) {
            uint32_t need = s_need;
            uint32_t cum = 0u;
            uint32_t picked = 0u;
            for (int b = 255; b >= 0; --b) {
                const uint32_t c = s_hist[b];
                if (cum + c >= need) {
                    picked = static_cast<uint32_t>(b);
                    s_need = need - cum;
                    break;
                }
                cum += c;
            }
            s_prefix = pfx | (picked << shift);
            s_mask = msk | (0xFFu << shift);
        }
        __syncthreads();
    }

    const uint32_t thresh = s_prefix;
    if (tid == 0u) s_out_gt = 0u;
    __syncthreads();

    for (uint32_t i = tid; i < n_valid; i += 256u) {
        const uint32_t ord = m5_float_to_ord(sc_row[i]);
        if (ord > thresh) {
            const uint32_t slot = atomicAdd(&s_out_gt, 1u);
            if (slot < args.topk) out_ids[slot] = static_cast<int32_t>(i);
        }
    }
    __syncthreads();

    if (s_out_gt < args.topk) {
        for (uint32_t i = tid; i < n_valid; i += 256u) {
            const uint32_t ord = m5_float_to_ord(sc_row[i]);
            if (ord == thresh) {
                const uint32_t slot = atomicAdd(&s_out_gt, 1u);
                if (slot < args.topk) out_ids[slot] = static_cast<int32_t>(i);
            }
        }
    }
}

// Grid: (n_q_heads, num_splits, m_tokens), Block: (64) -> d = lane*4 + 0..3 (or 2 waves covering 64*4=256)
extern "C" __global__ __launch_bounds__(64)
void hix2_mistral5_dsa_mqa_decode_splitk_f16(Hix2Mistral5DsaMqaDecodeArgs args) {
    const uint32_t h = static_cast<uint32_t>(blockIdx.x);
    const uint32_t sp = static_cast<uint32_t>(blockIdx.y);
    const uint32_t m = static_cast<uint32_t>(blockIdx.z);
    if (h >= args.n_q_heads || sp >= args.num_splits || m >= args.m_tokens || args.head_dim != 256u) return;

    const int tid = static_cast<int>(threadIdx.x);
    __shared__ float s_red[2];

    const uint32_t cur_pos = (args.pos_ptr_va != 0ull) ? *reinterpret_cast<G_CPTR(uint32_t)>(args.pos_ptr_va) : args.pos_imm;
    const uint32_t n_valid = cur_pos + 1u + m;
    const bool use_topk = (args.topk_ids_va != 0ull && n_valid > args.topk);
    const uint32_t eff_len = use_topk ? args.topk : n_valid;

    const uint32_t chunk = (eff_len + args.num_splits - 1u) / args.num_splits;
    const uint32_t k0 = sp * chunk;
    const uint32_t k1 = (k0 + chunk < eff_len) ? (k0 + chunk) : eff_len;

    const uint64_t lse_idx = (static_cast<uint64_t>(m) * args.n_q_heads + h) * args.num_splits + sp;
    G_PTR(float) partial = reinterpret_cast<G_PTR(float)>(args.partial_va) + lse_idx * 256u;
    G_PTR(float) lse_out = reinterpret_cast<G_PTR(float)>(args.lse_va);

    if (k0 >= k1) {
        if (tid == 0) lse_out[lse_idx] = -1.0e30f;
        for (int i = 0; i < 4; ++i) partial[tid * 4 + i] = 0.0f;
        return;
    }

    G_CPTR(uint16_t) q_row = reinterpret_cast<G_CPTR(uint16_t)>(args.q_va) +
                             (static_cast<uint64_t>(m) * args.n_q_heads + h) * 256u;
    float qv[4];
    for (int i = 0; i < 4; ++i) {
        qv[i] = hix2_h_bits2f(q_row[tid * 4 + i]) * args.scale;
    }

    G_CPTR(uint16_t) kc = reinterpret_cast<G_CPTR(uint16_t)>(args.k_cache_va);
    G_CPTR(uint16_t) vc = reinterpret_cast<G_CPTR(uint16_t)>(args.v_cache_va);
    G_CPTR(int32_t) tk_ids = use_topk
        ? (reinterpret_cast<G_CPTR(int32_t)>(args.topk_ids_va) + static_cast<uint64_t>(m) * args.topk)
        : nullptr;

    float max_l = -1.0e30f;
    float sum_exp = 0.0f;
    float acc[4] = { 0.0f, 0.0f, 0.0f, 0.0f };

    for (uint32_t idx = k0; idx < k1; ++idx) {
        const int32_t kp = use_topk ? tk_ids[idx] : static_cast<int32_t>(idx);
        if (kp < 0 || static_cast<uint32_t>(kp) >= n_valid) continue;
        const uint64_t kv_off = static_cast<uint64_t>(kp) * 256u + static_cast<uint32_t>(tid) * 4u;

        float dot = 0.0f;
        for (int i = 0; i < 4; ++i) dot += qv[i] * hix2_h_bits2f(kc[kv_off + i]);
        const float score = m5_block_sum_64(dot, tid, s_red);

        const float new_max = (score > max_l) ? score : max_l;
        const float rescale = (max_l > -1.0e20f) ? expf(max_l - new_max) : 0.0f;
        const float w = expf(score - new_max);
        sum_exp = sum_exp * rescale + w;
        for (int i = 0; i < 4; ++i) {
            acc[i] = acc[i] * rescale + w * hix2_h_bits2f(vc[kv_off + i]);
        }
        max_l = new_max;
    }

    const float inv_s = (sum_exp > 0.0f) ? (1.0f / sum_exp) : 0.0f;
    for (int i = 0; i < 4; ++i) partial[tid * 4 + i] = acc[i] * inv_s;
    if (tid == 0) {
        lse_out[lse_idx] = (sum_exp > 0.0f) ? (max_l + logf(sum_exp)) : -1.0e30f;
    }
}

// Grid: (n_q_heads, m_tokens, 1), Block: (256)
extern "C" __global__ __launch_bounds__(256)
void hix2_mistral5_dsa_mqa_reduce_f16(Hix2Mistral5DsaMqaReduceArgs args) {
    const uint32_t h = static_cast<uint32_t>(blockIdx.x);
    const uint32_t m = static_cast<uint32_t>(blockIdx.y);
    const uint32_t d = static_cast<uint32_t>(threadIdx.x);
    if (h >= args.n_q_heads || m >= args.m_tokens || d >= args.head_dim) return;

    const uint64_t base_sp = (static_cast<uint64_t>(m) * args.n_q_heads + h) * args.num_splits;
    G_CPTR(float) lse = reinterpret_cast<G_CPTR(float)>(args.lse_va) + base_sp;
    G_CPTR(float) partial = reinterpret_cast<G_CPTR(float)>(args.partial_va) + base_sp * args.head_dim;

    float max_l = -1.0e30f;
    for (uint32_t s = 0u; s < args.num_splits; ++s) {
        const float l = lse[s];
        if (l > max_l) max_l = l;
    }
    float w_sum = 0.0f;
    float acc = 0.0f;
    for (uint32_t s = 0u; s < args.num_splits; ++s) {
        const float l = lse[s];
        if (l > -1.0e20f) {
            const float w = expf(l - max_l);
            w_sum += w;
            acc += w * partial[static_cast<uint64_t>(s) * args.head_dim + d];
        }
    }
    const uint64_t out_idx = (static_cast<uint64_t>(m) * args.n_q_heads + h) * args.head_dim + d;
    reinterpret_cast<G_PTR(uint16_t)>(args.out_va)[out_idx] = hix2_f2h_bits((w_sum > 0.0f) ? (acc / w_sum) : 0.0f);
}

// Grid: (n_q_heads, m_tokens, 1), Block: (64)
extern "C" __global__ __launch_bounds__(64)
void hix2_mistral5_dsa_mqa_prefill_f16(Hix2Mistral5DsaMqaPrefillArgs args) {
    const uint32_t h = static_cast<uint32_t>(blockIdx.x);
    const uint32_t m = static_cast<uint32_t>(blockIdx.y);
    if (h >= args.n_q_heads || m >= args.m_tokens || args.head_dim != 256u) return;

    const int tid = static_cast<int>(threadIdx.x);
    __shared__ float s_red[2];

    const uint32_t n_valid = args.q_start_pos + m + 1u;
    const bool use_topk = (args.topk_ids_va != 0ull && n_valid > args.topk);
    const uint32_t eff_len = use_topk ? args.topk : n_valid;

    G_CPTR(uint16_t) q_row = reinterpret_cast<G_CPTR(uint16_t)>(args.q_va) +
                             (static_cast<uint64_t>(m) * args.n_q_heads + h) * 256u;
    float qv[4];
    for (int i = 0; i < 4; ++i) qv[i] = hix2_h_bits2f(q_row[tid * 4 + i]) * args.scale;

    G_CPTR(uint16_t) kc = reinterpret_cast<G_CPTR(uint16_t)>(args.k_cache_va);
    G_CPTR(uint16_t) vc = reinterpret_cast<G_CPTR(uint16_t)>(args.v_cache_va);
    G_CPTR(int32_t) tk_ids = use_topk
        ? (reinterpret_cast<G_CPTR(int32_t)>(args.topk_ids_va) + static_cast<uint64_t>(m) * args.topk)
        : nullptr;

    float max_l = -1.0e30f;
    float sum_exp = 0.0f;
    float acc[4] = { 0.0f, 0.0f, 0.0f, 0.0f };

    for (uint32_t idx = 0u; idx < eff_len; ++idx) {
        const int32_t kp = use_topk ? tk_ids[idx] : static_cast<int32_t>(idx);
        if (kp < 0 || static_cast<uint32_t>(kp) >= n_valid) continue;
        const uint64_t kv_off = static_cast<uint64_t>(kp) * 256u + static_cast<uint32_t>(tid) * 4u;

        float dot = 0.0f;
        for (int i = 0; i < 4; ++i) dot += qv[i] * hix2_h_bits2f(kc[kv_off + i]);
        const float score = m5_block_sum_64(dot, tid, s_red);

        const float new_max = (score > max_l) ? score : max_l;
        const float rescale = (max_l > -1.0e20f) ? expf(max_l - new_max) : 0.0f;
        const float w = expf(score - new_max);
        sum_exp = sum_exp * rescale + w;
        for (int i = 0; i < 4; ++i) acc[i] = acc[i] * rescale + w * hix2_h_bits2f(vc[kv_off + i]);
        max_l = new_max;
    }

    const float inv_s = (sum_exp > 0.0f) ? (1.0f / sum_exp) : 0.0f;
    G_PTR(uint16_t) out_row = reinterpret_cast<G_PTR(uint16_t)>(args.out_va) +
                              (static_cast<uint64_t>(m) * args.n_q_heads + h) * 256u;
    for (int i = 0; i < 4; ++i) out_row[tid * 4 + i] = hix2_f2h_bits(acc[i] * inv_s);
}

// ---------------------------------------------------------------------------
// 5. Shortcut MoE: Sigmoid Top-K Router, MXFP Sort, Weighted Slot Reduce
// ---------------------------------------------------------------------------

// Grid: (m_tokens, 1, 1), Block: (256)
extern "C" __global__ __launch_bounds__(256)
void hix2_mistral5_sigmoid_topk_route(Hix2Mistral5RouterArgs args) {
    const uint32_t t = static_cast<uint32_t>(blockIdx.x);
    if (t >= args.m_tokens || args.num_experts > 512u || args.top_k > 16u) return;

    const uint32_t tid = static_cast<uint32_t>(threadIdx.x);
    const uint32_t wave = tid >> 5;
    const uint32_t lane = tid & 31u;

    __shared__ float s_wval[8];
    __shared__ uint32_t s_wid[8];
    __shared__ float s_raw[16];

    G_CPTR(uint16_t) l_row = reinterpret_cast<G_CPTR(uint16_t)>(args.logits_va) +
                             static_cast<uint64_t>(t) * args.num_experts;
    G_CPTR(float) b_p = (args.biases_va != 0ull) ? reinterpret_cast<G_CPTR(float)>(args.biases_va) : nullptr;
    G_PTR(uint32_t) id_out = reinterpret_cast<G_PTR(uint32_t)>(args.ids_va) + static_cast<uint64_t>(t) * args.top_k;
    G_PTR(float) wt_out = reinterpret_cast<G_PTR(float)>(args.weights_va) + static_cast<uint64_t>(t) * args.top_k;

    const uint32_t e0 = tid;
    const uint32_t e1 = tid + 256u;
    float sc0 = (e0 < args.num_experts) ? m5_sigmoid_f32(hix2_h_bits2f(l_row[e0])) : 0.0f;
    float sc1 = (e1 < args.num_experts) ? m5_sigmoid_f32(hix2_h_bits2f(l_row[e1])) : 0.0f;
    float sel0 = (e0 < args.num_experts) ? (sc0 + ((b_p != nullptr) ? b_p[e0] : 0.0f)) : -1.0e30f;
    float sel1 = (e1 < args.num_experts) ? (sc1 + ((b_p != nullptr) ? b_p[e1] : 0.0f)) : -1.0e30f;

    float sum_sel = 0.0f;
    for (uint32_t ki = 0u; ki < args.top_k; ++ki) {
        float best_v = (sel0 >= sel1) ? sel0 : sel1;
        uint32_t best_id = (sel0 >= sel1) ? e0 : e1;

        {
            const float ov = hix2_shfl_xor_f32<16>(best_v);
            const uint32_t oid = hix2_shfl_xor_u32<16>(best_id);
            if (ov > best_v || (ov == best_v && oid < best_id)) { best_v = ov; best_id = oid; }
        }
        {
            const float ov = hix2_shfl_xor_f32<8>(best_v);
            const uint32_t oid = hix2_shfl_xor_u32<8>(best_id);
            if (ov > best_v || (ov == best_v && oid < best_id)) { best_v = ov; best_id = oid; }
        }
        {
            const float ov = hix2_shfl_xor_f32<4>(best_v);
            const uint32_t oid = hix2_shfl_xor_u32<4>(best_id);
            if (ov > best_v || (ov == best_v && oid < best_id)) { best_v = ov; best_id = oid; }
        }
        {
            const float ov = hix2_shfl_xor_f32<2>(best_v);
            const uint32_t oid = hix2_shfl_xor_u32<2>(best_id);
            if (ov > best_v || (ov == best_v && oid < best_id)) { best_v = ov; best_id = oid; }
        }
        {
            const float ov = hix2_shfl_xor_f32<1>(best_v);
            const uint32_t oid = hix2_shfl_xor_u32<1>(best_id);
            if (ov > best_v || (ov == best_v && oid < best_id)) { best_v = ov; best_id = oid; }
        }
        if (lane == 0u) {
            s_wval[wave] = best_v;
            s_wid[wave] = best_id;
        }
        __syncthreads();

        if (tid == 0u) {
            float gv = s_wval[0];
            uint32_t gid = s_wid[0];
            for (int w = 1; w < 8; ++w) {
                if (s_wval[w] > gv || (s_wval[w] == gv && s_wid[w] < gid)) {
                    gv = s_wval[w]; gid = s_wid[w];
                }
            }
            s_wid[0] = gid;
        }
        __syncthreads();

        const uint32_t win = s_wid[0];
        if (e0 == win) {
            s_raw[ki] = sc0;
            id_out[ki] = win;
            sel0 = -1.0e30f;
        }
        if (e1 == win) {
            s_raw[ki] = sc1;
            id_out[ki] = win;
            sel1 = -1.0e30f;
        }
        __syncthreads();
        if (tid == 0u) sum_sel += s_raw[ki];
    }

    if (tid == 0u) {
        const float inv = (sum_sel > 0.0f) ? (args.routed_scale / sum_sel) : 0.0f;
        for (uint32_t ki = 0u; ki < args.top_k; ++ki) {
            wt_out[ki] = s_raw[ki] * inv;
        }
    }
}

// Grid: (1, 1, 1), Block: (256)
extern "C" __global__ __launch_bounds__(256)
void hix2_mistral5_mxfp_moe_sort_1cta(Hix2Mistral5MoeSortArgs args) {
    if (blockIdx.x != 0u || args.num_experts == 0u || args.num_experts > 512u || args.tile_bm == 0u) return;

    const uint32_t tid = static_cast<uint32_t>(threadIdx.x);
    const uint32_t E = args.num_experts;
    const uint32_t bm = args.tile_bm;
    const uint32_t pairs = args.m_tokens * args.top_k;

    __shared__ uint32_t s_counts[512];
    __shared__ uint32_t s_blk_off[512];
    __shared__ uint32_t s_offsets[512];
    __shared__ uint32_t s_total_blocks;

    for (uint32_t i = tid; i < E; i += 256u) {
        s_counts[i] = 0u;
        s_offsets[i] = 0u;
    }
    __syncthreads();

    G_CPTR(uint32_t) rids = reinterpret_cast<G_CPTR(uint32_t)>(args.router_ids_va);
    for (uint32_t p = tid; p < pairs; p += 256u) {
        const uint32_t eid = rids[p];
        if (eid < E) atomicAdd(&s_counts[eid], 1u);
    }
    __syncthreads();

    if (tid == 0u) {
        uint32_t blk_cur = 0u;
        for (uint32_t e = 0u; e < E; ++e) {
            s_blk_off[e] = blk_cur;
            const uint32_t c = s_counts[e];
            if (c > 0u) blk_cur += (c + bm - 1u) / bm;
        }
        s_total_blocks = blk_cur;
        *reinterpret_cast<G_PTR(int32_t)>(args.num_tokens_post_padded_va) = static_cast<int32_t>(blk_cur * bm);
    }
    __syncthreads();

    const uint32_t tot_blks = s_total_blocks;
    G_PTR(int32_t) sorted_ids = reinterpret_cast<G_PTR(int32_t)>(args.sorted_ids_va);
    G_PTR(int32_t) exp_ids = reinterpret_cast<G_PTR(int32_t)>(args.expert_ids_va);

    // Fill expert_ids and pad sorted_ids with -100000 (< -top_k so tok_id / top_k < 0!)
    const uint32_t tot_pad = tot_blks * bm;
    for (uint32_t i = tid; i < tot_pad; i += 256u) {
        sorted_ids[i] = -100000;
    }
    for (uint32_t e = tid; e < E; e += 256u) {
        const uint32_t c = s_counts[e];
        if (c > 0u) {
            const uint32_t nb = (c + bm - 1u) / bm;
            const uint32_t b0 = s_blk_off[e];
            for (uint32_t b = 0u; b < nb; ++b) {
                exp_ids[b0 + b] = static_cast<int32_t>(e);
            }
        }
    }
    __syncthreads();

    for (uint32_t p = tid; p < pairs; p += 256u) {
        const uint32_t eid = rids[p];
        if (eid < E) {
            const uint32_t slot = atomicAdd(&s_offsets[eid], 1u);
            sorted_ids[s_blk_off[eid] * bm + slot] = static_cast<int32_t>(p);
        }
    }
}

// Grid: (m_tokens, ceil(dim / 256), 1), Block: (256)
extern "C" __global__ __launch_bounds__(256)
void hix2_mistral5_moe_weighted_reduce_f16(Hix2Mistral5MoeReduceArgs args) {
    const uint32_t t = static_cast<uint32_t>(blockIdx.x);
    const uint32_t d = static_cast<uint32_t>(blockIdx.y) * 256u + static_cast<uint32_t>(threadIdx.x);
    if (t >= args.m_tokens || d >= args.dim) return;

    G_CPTR(uint16_t) src = reinterpret_cast<G_CPTR(uint16_t)>(args.slot_out_va);
    G_CPTR(float) wts = (args.mul_weights != 0u && args.weights_va != 0ull)
        ? (reinterpret_cast<G_CPTR(float)>(args.weights_va) + static_cast<uint64_t>(t) * args.top_k)
        : nullptr;

    float acc = 0.0f;
    for (uint32_t k = 0u; k < args.top_k; ++k) {
        const uint64_t p = static_cast<uint64_t>(t) * args.top_k + k;
        const float v = hix2_h_bits2f(src[p * args.dim + d]);
        acc += (wts != nullptr) ? (v * wts[k]) : v;
    }
    reinterpret_cast<G_PTR(uint16_t)>(args.out_va)[static_cast<uint64_t>(t) * args.dim + d] = hix2_f2h_bits(acc);
}
