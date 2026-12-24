#include "hix2_abi.h"
#include "hix2_common.h"
#include "hix2_conv2d.h"
#include "hix2_fwht.h"
#include "hix2_kv_ring.h"

#ifndef HIX2_MOE_SKIP_EID
#define HIX2_MOE_SKIP_EID 0xFFFFFFFFu
#endif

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

    uint16_t v = 0u;
    if (args.tokens_va == 0ull) {
        // Broadcast [m_tokens, hidden_size] buffer into S residual streams
        v = reinterpret_cast<G_CPTR(uint16_t)>(args.emb_va)[
            static_cast<uint64_t>(t) * args.hidden_size + d];
    } else {
        const uint32_t tok = reinterpret_cast<G_CPTR(uint32_t)>(args.tokens_va)[t];
        if (args.vocab_count == 0u) {
            v = reinterpret_cast<G_CPTR(uint16_t)>(args.emb_va)[
                static_cast<uint64_t>(tok) * args.hidden_size + d];
        } else if (tok >= args.vocab_start && (tok - args.vocab_start) < args.vocab_count) {
            v = reinterpret_cast<G_CPTR(uint16_t)>(args.emb_va)[
                static_cast<uint64_t>(tok - args.vocab_start) * args.hidden_size + d];
        }
    }
    G_PTR(uint16_t) dst = reinterpret_cast<G_PTR(uint16_t)>(args.streams_va) +
                          static_cast<uint64_t>(t) * args.num_streams * args.hidden_size;
    for (uint32_t s = 0u; s < args.num_streams; ++s) {
        dst[static_cast<uint64_t>(s) * args.hidden_size + d] = v;
    }
}

// Grid: (m_tokens, ceil(hidden_size / 256), 1), Block: (256)
extern "C" __global__ __launch_bounds__(256)
void hix2_mistral5_wide_embed_init_i8(Hix2Mistral5WideEmbedI8Args args) {
    const uint32_t t = static_cast<uint32_t>(blockIdx.x);
    const uint32_t d = static_cast<uint32_t>(blockIdx.y) * 256u + static_cast<uint32_t>(threadIdx.x);
    if (t >= args.m_tokens || d >= args.hidden_size) return;

    uint16_t v = 0u;
    const uint32_t tok = reinterpret_cast<G_CPTR(uint32_t)>(args.tokens_va)[t];
    const uint32_t local_tok = (args.vocab_count == 0u) ? tok : (tok - args.vocab_start);
    const bool in_shard = (args.vocab_count == 0u) || (tok >= args.vocab_start && local_tok < args.vocab_count);
    if (in_shard) {
        const float sc = hix2_h_bits2f(reinterpret_cast<G_CPTR(uint16_t)>(args.row_scale_va)[local_tok]);
        const float q = static_cast<float>(reinterpret_cast<G_CPTR(int8_t)>(args.row_i8_va)[
            static_cast<uint64_t>(local_tok) * args.hidden_size + d]);
        v = hix2_f2h_bits(q * sc);
    }
    G_PTR(uint16_t) dst = reinterpret_cast<G_PTR(uint16_t)>(args.streams_va) +
                          static_cast<uint64_t>(t) * args.num_streams * args.hidden_size;
    for (uint32_t s = 0u; s < args.num_streams; ++s) {
        dst[static_cast<uint64_t>(s) * args.hidden_size + d] = v;
    }
}

// Grid: (n_vis, (hidden_size + 255) / 256, 1), Block: (256)
extern "C" __global__ __launch_bounds__(256)
void hix2_mistral5_embed_inject_f16(Hix2Mistral5EmbedInjectArgs args) {
    const uint32_t i = static_cast<uint32_t>(blockIdx.x);
    const uint32_t d = static_cast<uint32_t>(blockIdx.y) * 256u + static_cast<uint32_t>(threadIdx.x);
    if (i >= args.n_vis || d >= args.hidden_size) return;

    const uint32_t t = reinterpret_cast<G_CPTR(uint32_t)>(args.vis_pos_va)[i];
    if (t >= args.m_tokens) return;

    const uint16_t v = reinterpret_cast<G_CPTR(uint16_t)>(args.vis_emb_va)[
        static_cast<uint64_t>(i) * args.hidden_size + d];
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

    if ((H & 7u) == 0u && H <= 4096u && S <= 8u &&
        ((args.streams_va | args.out_va) & 15ull) == 0ull &&
        (args.norm_w_va == 0ull || (args.norm_w_va & 15ull) == 0ull)) {
        const uint32_t n_vec = H >> 3;
        float acc0[8] = {};
        float acc1[8] = {};
        float sq = 0.0f;
        const uint32_t v0 = static_cast<uint32_t>(tid);
        const uint32_t v1 = v0 + 256u;

        auto load_vec = [&](uint32_t v_idx, float (&acc)[8]) __attribute__((always_inline)) {
            const uint32_t d8 = v_idx * 8u;
            for (uint32_t s = 0u; s < S; ++s) {
                const float sw = s_w[s];
                const uint4 vec = *reinterpret_cast<G_CPTR(uint4)>(st_row + static_cast<uint64_t>(s) * H + d8);
                float a0, a1, a2, a3, a4, a5, a6, a7;
                hix2_unpack_h2_word(vec.x, a0, a1);
                hix2_unpack_h2_word(vec.y, a2, a3);
                hix2_unpack_h2_word(vec.z, a4, a5);
                hix2_unpack_h2_word(vec.w, a6, a7);
                acc[0] += sw * a0; acc[1] += sw * a1; acc[2] += sw * a2; acc[3] += sw * a3;
                acc[4] += sw * a4; acc[5] += sw * a5; acc[6] += sw * a6; acc[7] += sw * a7;
            }
            #pragma unroll
            for (int i = 0; i < 8; ++i) sq += acc[i] * acc[i];
        };
        if (v0 < n_vec) load_vec(v0, acc0);
        if (v1 < n_vec) load_vec(v1, acc1);

        if (args.norm_w_va == 0ull) {
            if (v0 < n_vec) {
                *reinterpret_cast<G_PTR(uint4)>(out_row + v0 * 8u) = make_uint4(
                    hix2_pack_h2_bits(acc0[0], acc0[1]), hix2_pack_h2_bits(acc0[2], acc0[3]),
                    hix2_pack_h2_bits(acc0[4], acc0[5]), hix2_pack_h2_bits(acc0[6], acc0[7]));
            }
            if (v1 < n_vec) {
                *reinterpret_cast<G_PTR(uint4)>(out_row + v1 * 8u) = make_uint4(
                    hix2_pack_h2_bits(acc1[0], acc1[1]), hix2_pack_h2_bits(acc1[2], acc1[3]),
                    hix2_pack_h2_bits(acc1[4], acc1[5]), hix2_pack_h2_bits(acc1[6], acc1[7]));
            }
            return;
        }
        const float tot_sq = m5_block_sum_256(sq, tid, s_red);
        const float inv_rms = rsqrtf(tot_sq / static_cast<float>(H) + args.eps);
        G_CPTR(uint16_t) nw = reinterpret_cast<G_CPTR(uint16_t)>(args.norm_w_va);
        auto store_norm = [&](uint32_t v_idx, const float (&acc)[8]) __attribute__((always_inline)) {
            const uint32_t d8 = v_idx * 8u;
            const uint4 wv = *reinterpret_cast<G_CPTR(uint4)>(nw + d8);
            float w0, w1, w2, w3, w4, w5, w6, w7;
            hix2_unpack_h2_word(wv.x, w0, w1);
            hix2_unpack_h2_word(wv.y, w2, w3);
            hix2_unpack_h2_word(wv.z, w4, w5);
            hix2_unpack_h2_word(wv.w, w6, w7);
            *reinterpret_cast<G_PTR(uint4)>(out_row + d8) = make_uint4(
                hix2_pack_h2_bits((acc[0] * inv_rms) * w0, (acc[1] * inv_rms) * w1),
                hix2_pack_h2_bits((acc[2] * inv_rms) * w2, (acc[3] * inv_rms) * w3),
                hix2_pack_h2_bits((acc[4] * inv_rms) * w4, (acc[5] * inv_rms) * w5),
                hix2_pack_h2_bits((acc[6] * inv_rms) * w6, (acc[7] * inv_rms) * w7));
        };
        if (v0 < n_vec) store_norm(v0, acc0);
        if (v1 < n_vec) store_norm(v1, acc1);
        return;
    }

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

// Fused clampedReLU^2 + FWHT128 + per-row dynamic int8 quant (k_cols <= 3072, k_cols % 128 == 0)
// Grid: (n_rows, 1, 1), Block: (256)
extern "C" __global__ __launch_bounds__(256)
void hix2_mistral5_clamped_relu2_fwht_i8(Hix2FwhtQuantI8Args args) {
    const uint32_t pid = static_cast<uint32_t>(blockIdx.x);
    const uint32_t tiles = args.k_cols >> 7;
    if (pid >= args.n_rows || tiles == 0u || tiles > 24u) return;
    if (args.router_ids_va != 0ull) {
        const uint32_t raw_eid = reinterpret_cast<G_CPTR(uint32_t)>(args.router_ids_va)[pid];
        if (raw_eid == HIX2_MOE_SKIP_EID) return;
    }

    const uint32_t tid = static_cast<uint32_t>(threadIdx.x);
    const uint32_t wave = tid >> 5;
    const uint32_t lane = tid & 31u;
    const uint32_t xrow = (args.x_src_div > 1u) ? (pid / args.x_src_div) : pid;
    const float clamp_scale = args.gate_cap;

    __shared__ float s_am[8];

    G_CPTR(uint16_t) x_row = reinterpret_cast<G_CPTR(uint16_t)>(args.x_va) +
                             static_cast<uint64_t>(xrow) * args.k_cols;
    G_PTR(int8_t) out_row = reinterpret_cast<G_PTR(int8_t)>(args.out_i8_va) +
                            static_cast<uint64_t>(pid) * args.k_cols;
    G_PTR(float) sc_out = reinterpret_cast<G_PTR(float)>(args.out_sc_va);

    auto eval_act = [&](float v) __attribute__((always_inline)) -> float {
        if (v <= 0.0f) return 0.0f;
        const float z = (clamp_scale > 0.0f) ? (clamp_scale * tanhf(v / clamp_scale)) : v;
        return hix2_h_bits2f(hix2_f2h_bits(z * z));
    };

    float r0[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    float r1[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    float r2[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    float am = 0.0f;

    auto load_rot_slot = [&](uint32_t t_idx, float (&dst)[4]) __attribute__((always_inline)) {
        if (t_idx >= tiles) return;
        const uint32_t base_c = t_idx * 128u + lane * 4u;
        const uint2 v2 = *reinterpret_cast<G_CPTR(uint2)>(x_row + base_c);
        float a0, a1, a2, a3;
        hix2_unpack_h2_word(v2.x, a0, a1);
        hix2_unpack_h2_word(v2.y, a2, a3);
        dst[0] = eval_act(a0) * hix2_rademacher_sign(args.seed, args.col_off + base_c + 0u);
        dst[1] = eval_act(a1) * hix2_rademacher_sign(args.seed, args.col_off + base_c + 1u);
        dst[2] = eval_act(a2) * hix2_rademacher_sign(args.seed, args.col_off + base_c + 2u);
        dst[3] = eval_act(a3) * hix2_rademacher_sign(args.seed, args.col_off + base_c + 3u);
        hix2_fwht128_wave32_regs(dst, lane);
        am = fmaxf(am, fmaxf(fmaxf(fabsf(dst[0]), fabsf(dst[1])), fmaxf(fabsf(dst[2]), fabsf(dst[3]))));
    };

    load_rot_slot(wave, r0);
    if (tiles > 8u) load_rot_slot(wave + 8u, r1);
    if (tiles > 16u) load_rot_slot(wave + 16u, r2);

    am = hix2_wave_max_f32(am);
    if (lane == 0u) s_am[wave] = am;
    __syncthreads();

    float tok_am = s_am[0];
    #pragma unroll
    for (int i = 1; i < 8; ++i) tok_am = fmaxf(tok_am, s_am[i]);
    const float inv = (tok_am > 0.0f) ? (127.0f / tok_am) : 0.0f;

    auto store_slot = [&](uint32_t t_idx, const float (&src)[4]) __attribute__((always_inline)) {
        if (t_idx >= tiles) return;
        const uint32_t base_c = t_idx * 128u + lane * 4u;
        *reinterpret_cast<G_PTR(uint32_t)>(out_row + base_c) =
            hix2_pack_i8x4_from_f(src[0], src[1], src[2], src[3], inv);
    };

    store_slot(wave, r0);
    if (tiles > 8u) store_slot(wave + 8u, r1);
    if (tiles > 16u) store_slot(wave + 16u, r2);
    if (tid == 0u) sc_out[pid] = tok_am * (1.0f / 127.0f);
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

// Grid: (ceil(max_ch / 512), ceil(m_tokens / chunk_t), 3), Block: (256)
extern "C" __global__ __launch_bounds__(256)
void hix2_mistral5_gdp_conv4_silu_2d_f16(Hix2Mistral5GdpConv3Args args) {
    if (args.chunk_t == 0u) return;
    const uint32_t seg = static_cast<uint32_t>(blockIdx.z);
    if (seg == 0u) {
        hix2_conv2d_causal_silu_f16_k4(args.q_in_va, args.q_out_va, args.q_w_va, args.q_state_va, args.m_tokens, args.q_channels, args.chunk_t);
    } else if (seg == 1u) {
        hix2_conv2d_causal_silu_f16_k4(args.k_in_va, args.k_out_va, args.k_w_va, args.k_state_va, args.m_tokens, args.k_channels, args.chunk_t);
    } else if (seg == 2u) {
        hix2_conv2d_causal_silu_f16_k4(args.v_in_va, args.v_out_va, args.v_w_va, args.v_state_va, args.m_tokens, args.v_channels, args.chunk_t);
    }
}

// Grid: (ceil(max_ch / 512), 1, 3), Block: (256)
extern "C" __global__ __launch_bounds__(256)
void hix2_mistral5_gdp_conv_state_commit_f16(Hix2Mistral5GdpConv3Args args) {
    if (args.update_state == 0u || args.m_tokens == 0u) return;
    const uint32_t seg = static_cast<uint32_t>(blockIdx.z);
    if (seg == 0u) {
        hix2_conv2d_state_commit_f16(args.q_in_va, args.q_state_va, args.m_tokens, args.q_channels, 4u, 1u);
    } else if (seg == 1u) {
        hix2_conv2d_state_commit_f16(args.k_in_va, args.k_state_va, args.m_tokens, args.k_channels, 4u, 1u);
    } else if (seg == 2u) {
        hix2_conv2d_state_commit_f16(args.v_in_va, args.v_state_va, args.m_tokens, args.v_channels, 4u, 1u);
    }
}

// Grid: (m_tokens, num_heads, 1), Block: (128)
extern "C" __global__ __launch_bounds__(128)
void hix2_mistral5_gdp_prefill_prep_f32(Hix2Mistral5GdpPrepArgs args) {
    const uint32_t t = static_cast<uint32_t>(blockIdx.x);
    const uint32_t hv = static_cast<uint32_t>(blockIdx.y);
    if (t >= args.m_tokens || hv >= args.num_heads) return;

    const uint32_t tid = static_cast<uint32_t>(threadIdx.x);
    const uint32_t wave = tid >> 5; // 0=q, 1=k0, 2=k1, 3=k2
    const uint32_t lane = tid & 31u;
    const uint32_t d0 = lane * 4u;

    __shared__ float s_vec[4][128];
    __shared__ float s_meta[10];

    G_CPTR(uint16_t) q_p = reinterpret_cast<G_CPTR(uint16_t)>(args.q_conv_va);
    G_CPTR(uint16_t) k_p = reinterpret_cast<G_CPTR(uint16_t)>(args.k_conv_va);

    uint2 raw_u2;
    if (wave == 0u) {
        raw_u2 = *reinterpret_cast<G_CPTR(uint2)>(
            q_p + (static_cast<uint64_t>(t) * args.num_heads + hv) * 128u + d0);
    } else {
        raw_u2 = *reinterpret_cast<G_CPTR(uint2)>(
            k_p + ((static_cast<uint64_t>(t) * args.num_heads + hv) * 3u + (wave - 1u)) * 128u + d0);
    }

    float x0, x1, x2, x3;
    hix2_unpack_h2_word(raw_u2.x, x0, x1);
    hix2_unpack_h2_word(raw_u2.y, x2, x3);
    const float sq = hix2_wave_sum_f32(x0 * x0 + x1 * x1 + x2 * x2 + x3 * x3);
    const float inv = rsqrtf(sq + args.l2_eps) * ((wave == 0u) ? args.q_scale : 1.0f);
    const f32x4 nv = f32x4{x0 * inv, x1 * inv, x2 * inv, x3 * inv};

    *reinterpret_cast<f32x4*>(&s_vec[wave][d0]) = nv;
    G_PTR(f32x4) qk_out = reinterpret_cast<G_PTR(f32x4)>(args.qk_norm_out_va) +
                          ((static_cast<uint64_t>(hv) * args.m_tokens + t) * 4u + wave) * 32u;
    qk_out[lane] = nv;

    if (wave == 3u && lane == 0u) {
        const float exp_a = expf(reinterpret_cast<G_CPTR(float)>(args.a_log_va)[hv]);
        const float dt_b = reinterpret_cast<G_CPTR(float)>(args.dt_bias_va)[hv];
        const float a_raw = hix2_h_bits2f(
            reinterpret_cast<G_CPTR(uint16_t)>(args.a_va)[static_cast<uint64_t>(t) * args.num_heads + hv]);
        s_meta[0] = expf(-exp_a * m5_softplus_f32(a_raw + dt_b));
        G_CPTR(uint16_t) bp = reinterpret_cast<G_CPTR(uint16_t)>(args.b_va) +
                              (static_cast<uint64_t>(t) * args.num_heads + hv) * 3u;
        s_meta[1] = m5_sigmoid_f32(hix2_h_bits2f(bp[0]));
        s_meta[2] = m5_sigmoid_f32(hix2_h_bits2f(bp[1]));
        s_meta[3] = m5_sigmoid_f32(hix2_h_bits2f(bp[2]));
    }
    __syncthreads();

    if (wave < 3u) {
        const f32x4 vq = *reinterpret_cast<const f32x4*>(&s_vec[0][d0]);
        const f32x4 vk0 = *reinterpret_cast<const f32x4*>(&s_vec[1][d0]);
        const f32x4 vk1 = *reinterpret_cast<const f32x4*>(&s_vec[2][d0]);
        const f32x4 vk2 = *reinterpret_cast<const f32x4*>(&s_vec[3][d0]);
        auto dot4 = [](f32x4 a, f32x4 b) __attribute__((always_inline)) -> float {
            return a[0] * b[0] + a[1] * b[1] + a[2] * b[2] + a[3] * b[3];
        };
        if (wave == 0u) {
            float qk0 = dot4(vq, vk0);
            float qk1 = dot4(vq, vk1);
            hix2_wave_sum2_f32(qk0, qk1);
            if (lane == 0u) {
                s_meta[7] = qk0;
                s_meta[8] = qk1;
            }
        } else if (wave == 1u) {
            float qk2 = dot4(vq, vk2);
            float d01 = dot4(vk0, vk1);
            hix2_wave_sum2_f32(qk2, d01);
            if (lane == 0u) {
                s_meta[9] = qk2;
                s_meta[4] = s_meta[2] * d01;
            }
        } else {
            float d02 = dot4(vk0, vk2);
            float d12 = dot4(vk1, vk2);
            hix2_wave_sum2_f32(d02, d12);
            if (lane == 0u) {
                s_meta[5] = s_meta[3] * d02;
                s_meta[6] = s_meta[3] * d12;
            }
        }
    }
    __syncthreads();

    if (tid < 10u) {
        G_PTR(float) m_out = reinterpret_cast<G_PTR(float)>(args.meta_out_va) +
                             (static_cast<uint64_t>(hv) * args.m_tokens + t) * 16u;
        m_out[tid] = s_meta[tid];
    }
}

namespace {

template <uint32_t DV_ROWS>
__device__ __forceinline__ void m5_gdp_step_prefill_impl(Hix2Mistral5GdpStepPrefillArgs args) {
    const uint32_t hv = static_cast<uint32_t>(blockIdx.x);
    const uint32_t dv0 = static_cast<uint32_t>(blockIdx.y) * DV_ROWS;
    if (hv >= args.num_heads || dv0 >= 64u) return;

    const uint32_t lane = static_cast<uint32_t>(threadIdx.x) & 31u;
    G_PTR(f32x4) state_base = reinterpret_cast<G_PTR(f32x4)>(args.state_io_va) +
                              (static_cast<uint64_t>(hv) * 64u + dv0) * 32u;

    f32x4 s_reg[DV_ROWS];
    #pragma unroll
    for (uint32_t r = 0u; r < DV_ROWS; ++r) {
        s_reg[r] = state_base[static_cast<uint64_t>(r) * 32u + lane];
    }

    G_CPTR(f32x4) qk_base = reinterpret_cast<G_CPTR(f32x4)>(args.qk_norm_va) +
                            static_cast<uint64_t>(hv) * args.m_tokens * 128u;
    G_CPTR(float) meta_base = reinterpret_cast<G_CPTR(float)>(args.meta_va) +
                              static_cast<uint64_t>(hv) * args.m_tokens * 16u;
    G_CPTR(uint16_t) v_base = reinterpret_cast<G_CPTR(uint16_t)>(args.v_va) +
                                 static_cast<uint64_t>(hv) * 192u + dv0;
    const uint32_t v_tok_stride = args.num_heads * 192u;
    G_PTR(float) y_base = reinterpret_cast<G_PTR(float)>(args.y_raw_va) +
                          static_cast<uint64_t>(hv) * 64u + dv0;
    const uint32_t y_tok_stride = args.num_heads * 64u;

    for (uint32_t t = 0u; t < args.m_tokens; ++t) {
        G_CPTR(float) mp = meta_base + static_cast<uint64_t>(t) * 16u;
        const float decay = mp[0];
        const float b0 = mp[1];
        const float b1 = mp[2];
        const float b2 = mp[3];
        const float c01 = mp[4];
        const float c02 = mp[5];
        const float c12 = mp[6];
        const float qk0 = mp[7];
        const float qk1 = mp[8];
        const float qk2 = mp[9];

        G_CPTR(f32x4) qkp = qk_base + static_cast<uint64_t>(t) * 128u;
        const f32x4 vq = qkp[0u * 32u + lane];
        const f32x4 vk0 = qkp[1u * 32u + lane];
        const f32x4 vk1 = qkp[2u * 32u + lane];
        const f32x4 vk2 = qkp[3u * 32u + lane];

        auto dot4 = [](f32x4 a, f32x4 b) __attribute__((always_inline)) -> float {
            return a[0] * b[0] + a[1] * b[1] + a[2] * b[2] + a[3] * b[3];
        };

        float p0[DV_ROWS], p1[DV_ROWS], p2[DV_ROWS], pq[DV_ROWS];
        #pragma unroll
        for (uint32_t r = 0u; r < DV_ROWS; ++r) {
            p0[r] = dot4(s_reg[r], vk0);
            p1[r] = dot4(s_reg[r], vk1);
            p2[r] = dot4(s_reg[r], vk2);
            pq[r] = dot4(s_reg[r], vq);
        }

        if constexpr (DV_ROWS == 2u) {
            p0[0] += hix2_shfl_xor_f32<16>(p0[0]); p1[0] += hix2_shfl_xor_f32<16>(p1[0]);
            p2[0] += hix2_shfl_xor_f32<16>(p2[0]); pq[0] += hix2_shfl_xor_f32<16>(pq[0]);
            p0[1] += hix2_shfl_xor_f32<16>(p0[1]); p1[1] += hix2_shfl_xor_f32<16>(p1[1]);
            p2[1] += hix2_shfl_xor_f32<16>(p2[1]); pq[1] += hix2_shfl_xor_f32<16>(pq[1]);
            p0[0] += hix2_shfl_xor_f32<8>(p0[0]);  p1[0] += hix2_shfl_xor_f32<8>(p1[0]);
            p2[0] += hix2_shfl_xor_f32<8>(p2[0]);  pq[0] += hix2_shfl_xor_f32<8>(pq[0]);
            p0[1] += hix2_shfl_xor_f32<8>(p0[1]);  p1[1] += hix2_shfl_xor_f32<8>(p1[1]);
            p2[1] += hix2_shfl_xor_f32<8>(p2[1]);  pq[1] += hix2_shfl_xor_f32<8>(pq[1]);
            p0[0] += hix2_shfl_xor_f32<4>(p0[0]);  p1[0] += hix2_shfl_xor_f32<4>(p1[0]);
            p2[0] += hix2_shfl_xor_f32<4>(p2[0]);  pq[0] += hix2_shfl_xor_f32<4>(pq[0]);
            p0[1] += hix2_shfl_xor_f32<4>(p0[1]);  p1[1] += hix2_shfl_xor_f32<4>(p1[1]);
            p2[1] += hix2_shfl_xor_f32<4>(p2[1]);  pq[1] += hix2_shfl_xor_f32<4>(pq[1]);
            p0[0] += hix2_shfl_xor_f32<2>(p0[0]);  p1[0] += hix2_shfl_xor_f32<2>(p1[0]);
            p2[0] += hix2_shfl_xor_f32<2>(p2[0]);  pq[0] += hix2_shfl_xor_f32<2>(pq[0]);
            p0[1] += hix2_shfl_xor_f32<2>(p0[1]);  p1[1] += hix2_shfl_xor_f32<2>(p1[1]);
            p2[1] += hix2_shfl_xor_f32<2>(p2[1]);  pq[1] += hix2_shfl_xor_f32<2>(pq[1]);
            p0[0] += hix2_shfl_xor_f32<1>(p0[0]);  p1[0] += hix2_shfl_xor_f32<1>(p1[0]);
            p2[0] += hix2_shfl_xor_f32<1>(p2[0]);  pq[0] += hix2_shfl_xor_f32<1>(pq[0]);
            p0[1] += hix2_shfl_xor_f32<1>(p0[1]);  p1[1] += hix2_shfl_xor_f32<1>(p1[1]);
            p2[1] += hix2_shfl_xor_f32<1>(p2[1]);  pq[1] += hix2_shfl_xor_f32<1>(pq[1]);
        } else {
            #pragma unroll
            for (uint32_t r = 0u; r < DV_ROWS; ++r) {
                hix2_wave_sum4_f32(p0[r], p1[r], p2[r], pq[r]);
            }
        }

        G_CPTR(uint16_t) vp = v_base + static_cast<uint64_t>(t) * v_tok_stride;
        G_PTR(float) yp = y_base + static_cast<uint64_t>(t) * y_tok_stride;

        #pragma unroll
        for (uint32_t r = 0u; r < DV_ROWS; ++r) {
            const float v0 = hix2_h_bits2f(vp[0u * 64u + r]);
            const float v1 = hix2_h_bits2f(vp[1u * 64u + r]);
            const float v2 = hix2_h_bits2f(vp[2u * 64u + r]);
            const float e0 = b0 * (v0 - decay * p0[r]);
            const float e1 = b1 * (v1 - decay * p1[r]) - c01 * e0;
            const float e2 = b2 * (v2 - decay * p2[r]) - c02 * e0 - c12 * e1;
            const float yr = decay * pq[r] + qk0 * e0 + qk1 * e1 + qk2 * e2;
            if (lane == 0u) yp[r] = yr;

            s_reg[r][0] = decay * s_reg[r][0] + e0 * vk0[0] + e1 * vk1[0] + e2 * vk2[0];
            s_reg[r][1] = decay * s_reg[r][1] + e0 * vk0[1] + e1 * vk1[1] + e2 * vk2[1];
            s_reg[r][2] = decay * s_reg[r][2] + e0 * vk0[2] + e1 * vk1[2] + e2 * vk2[2];
            s_reg[r][3] = decay * s_reg[r][3] + e0 * vk0[3] + e1 * vk1[3] + e2 * vk2[3];
        }
    }

    if (args.update_state != 0u) {
        #pragma unroll
        for (uint32_t r = 0u; r < DV_ROWS; ++r) {
            state_base[static_cast<uint64_t>(r) * 32u + lane] = s_reg[r];
        }
    }
}

}  // namespace

// Grid: (num_heads, 64, 1), Block: (32)
extern "C" __global__ __launch_bounds__(32)
void hix2_mistral5_gdp_step_prefill_f32(Hix2Mistral5GdpStepPrefillArgs args) {
    m5_gdp_step_prefill_impl<1u>(args);
}

// Grid: (ceil(m_tokens / 4), num_heads, 1), Block: (128)
extern "C" __global__ __launch_bounds__(128)
void hix2_mistral5_gdp_norm_gate_f16(Hix2Mistral5GdpNormGateArgs args) {
    const uint32_t tid = static_cast<uint32_t>(threadIdx.x);
    const uint32_t wave = tid >> 5;
    const uint32_t lane = tid & 31u;
    const uint32_t t = static_cast<uint32_t>(blockIdx.x) * 4u + wave;
    const uint32_t hv = static_cast<uint32_t>(blockIdx.y);
    if (t >= args.m_tokens || hv >= args.num_heads) return;

    const uint64_t row_off = (static_cast<uint64_t>(t) * args.num_heads + hv) * 64u;
    const float2 yv = reinterpret_cast<G_CPTR(float2)>(args.y_raw_va + row_off * 4u)[lane];
    const uint32_t zw = reinterpret_cast<G_CPTR(uint32_t)>(args.z_va + row_off * 2u)[lane];
    const uint32_t nw = reinterpret_cast<G_CPTR(uint32_t)>(args.norm_w_va + static_cast<uint64_t>(hv) * 128u)[lane];

    float z0, z1, n0, n1;
    hix2_unpack_h2_word(zw, z0, z1);
    hix2_unpack_h2_word(nw, n0, n1);

    const float yg0 = yv.x * m5_silu_f32(z0);
    const float yg1 = yv.y * m5_silu_f32(z1);
    const float sq = hix2_wave_sum_f32(yg0 * yg0 + yg1 * yg1);
    const float inv_rms = rsqrtf(sq / 64.0f + args.norm_eps);

    reinterpret_cast<G_PTR(uint32_t)>(args.out_va + row_off * 2u)[lane] =
        hix2_pack_h2_bits((yg0 * inv_rms) * n0, (yg1 * inv_rms) * n1);
}

// ---------------------------------------------------------------------------
// 4. DSA Sparse MQA (NoPE, hd=256, n_kv=1) + Indexer Top-K Selection
// ---------------------------------------------------------------------------

__device__ __forceinline__ void m5_kv_blk_pos(
    uint64_t block_table_va,
    uint32_t pos,
    uint32_t& blk,
    uint32_t& off) {
    blk = (block_table_va != 0ull)
        ? reinterpret_cast<G_CPTR(uint32_t)>(block_table_va)[pos >> 4]
        : (pos >> 4);
    off = pos & 15u;
}

__device__ __forceinline__ uint64_t m5_kv_i8_blk_stride(uint32_t dim) {
    return static_cast<uint64_t>(dim) * 17ull;
}

__device__ __forceinline__ uint64_t m5_kv_blk_bytes(uint32_t head_dim, bool int8_kv) {
    return int8_kv ? m5_kv_i8_blk_stride(head_dim) : (static_cast<uint64_t>(head_dim) * 32ull);
}

template <bool INT8_KV>
__device__ __forceinline__ void m5_kv_read_blk_addrs(
    uint64_t k_cache_va,
    uint64_t v_cache_va,
    uint64_t host_kv_va,
    uint64_t res_va,
    uint32_t head_dim,
    uint32_t blk,
    uint64_t& k_blk_va,
    uint64_t& v_blk_va) {
    const uint64_t kv_blk_b = m5_kv_blk_bytes(head_dim, INT8_KV);
    if (res_va == 0ull) {
        const uint64_t off_b = static_cast<uint64_t>(blk) * kv_blk_b;
        k_blk_va = k_cache_va + off_b;
        v_blk_va = v_cache_va + off_b;
        return;
    }
    const int32_t slot = __hip_atomic_load(
        &reinterpret_cast<G_CPTR(int32_t)>(res_va)[blk],
        __ATOMIC_RELAXED,
        __HIP_MEMORY_SCOPE_AGENT);
    const uint64_t base = (slot >= 0)
        ? (k_cache_va + static_cast<uint64_t>(slot) * (kv_blk_b * 2ull))
        : (host_kv_va + static_cast<uint64_t>(blk) * (kv_blk_b * 2ull));
    k_blk_va = base;
    v_blk_va = base + kv_blk_b;
}

__device__ __forceinline__ void m5_i8x4_to_h2_u32(
    uint32_t w4,
    uint16_t sc_h,
    uint32_t& lo_h2,
    uint32_t& hi_h2) {
    const v2h bias = {static_cast<__fp16>(1152.0f), static_cast<__fp16>(1152.0f)};
    const uint32_t sc_u32 = static_cast<uint32_t>(sc_h) | (static_cast<uint32_t>(sc_h) << 16);
    const v2h sc2 = __builtin_bit_cast(v2h, sc_u32);
    const uint32_t u = w4 ^ 0x80808080u;
    const v2h h0 = (__builtin_bit_cast(v2h, __builtin_amdgcn_perm(0x64006400u, u, 0x05010500u)) - bias) * sc2;
    const v2h h1 = (__builtin_bit_cast(v2h, __builtin_amdgcn_perm(0x64006400u, u, 0x05030502u)) - bias) * sc2;
    lo_h2 = __builtin_bit_cast(uint32_t, h0);
    hi_h2 = __builtin_bit_cast(uint32_t, h1);
}

template <bool INT8_KV>
__device__ __forceinline__ void m5_dsa_kv_commit_impl(Hix2Mistral5DsaKvCommitArgs args) {
    const uint32_t t = static_cast<uint32_t>(blockIdx.x);
    const uint32_t tid = static_cast<uint32_t>(threadIdx.x);
    const uint32_t d = static_cast<uint32_t>(blockIdx.y) * 256u + tid;
    if (t >= args.m_tokens) return;

    const uint32_t pos0 = (args.pos_ptr_va != 0ull)
        ? *reinterpret_cast<G_CPTR(uint32_t)>(args.pos_ptr_va)
        : args.pos_imm;
    const uint32_t pos = pos0 + t;
    if (pos >= args.max_seq_len) return;

    uint32_t blk, off;
    m5_kv_blk_pos(args.block_table_va, pos, blk, off);

    const uint64_t kv_blk_b = m5_kv_blk_bytes(args.head_dim, INT8_KV);
    const bool streaming = (args.res_va != 0ull);
    const uint64_t dst0_k_va = streaming
        ? (args.k_cache_va + static_cast<uint64_t>(blk) * (kv_blk_b * 2ull))
        : (args.k_cache_va + static_cast<uint64_t>(blk) * kv_blk_b);
    const uint64_t dst0_v_va = streaming
        ? (dst0_k_va + kv_blk_b)
        : (args.v_cache_va + static_cast<uint64_t>(blk) * kv_blk_b);
    int32_t ring_slot = -1;
    if (streaming && args.ring_kv_va != 0ull) {
        ring_slot = __hip_atomic_load(
            &reinterpret_cast<G_CPTR(int32_t)>(args.res_va)[blk],
            __ATOMIC_RELAXED,
            __HIP_MEMORY_SCOPE_AGENT);
    }
    const bool has_ring = (ring_slot >= 0);
    const uint64_t dst1_k_va = has_ring
        ? (args.ring_kv_va + static_cast<uint64_t>(ring_slot) * (kv_blk_b * 2ull))
        : 0ull;
    const uint64_t dst1_v_va = has_ring ? (dst1_k_va + kv_blk_b) : 0ull;

    if (!INT8_KV) {
        if (d < args.head_dim) {
            const uint64_t src_off = static_cast<uint64_t>(t) * args.head_dim + d;
            const uint64_t dst_off = static_cast<uint64_t>(off) * args.head_dim + d;
            const uint16_t kv_h = reinterpret_cast<G_CPTR(uint16_t)>(args.k_in_va)[src_off];
            const uint16_t vv_h = reinterpret_cast<G_CPTR(uint16_t)>(args.v_in_va)[src_off];
            reinterpret_cast<G_PTR(uint16_t)>(dst0_k_va)[dst_off] = kv_h;
            reinterpret_cast<G_PTR(uint16_t)>(dst0_v_va)[dst_off] = vv_h;
            if (has_ring) {
                reinterpret_cast<G_PTR(uint16_t)>(dst1_k_va)[dst_off] = kv_h;
                reinterpret_cast<G_PTR(uint16_t)>(dst1_v_va)[dst_off] = vv_h;
            }
        }
        if (args.idx_k_cache_va != 0ull && d < args.idx_dim) {
            const uint64_t phys_pos = static_cast<uint64_t>(blk) * 16ull + off;
            const uint64_t isrc = static_cast<uint64_t>(t) * args.idx_dim + d;
            const uint64_t idst = phys_pos * args.idx_dim + d;
            reinterpret_cast<G_PTR(uint16_t)>(args.idx_k_cache_va)[idst] =
                reinterpret_cast<G_CPTR(uint16_t)>(args.idx_k_in_va)[isrc];
        }
        return;
    }

    const uint32_t lane = tid & 31u;
    const uint32_t grp = d >> 5;
    if (d < args.head_dim) {
        const uint64_t src_off = static_cast<uint64_t>(t) * args.head_dim + d;
        const uint64_t data_bytes = static_cast<uint64_t>(args.head_dim) * 16ull;
        const uint32_t groups_per_tok = args.head_dim >> 5;
        const uint64_t tok_elem_off = static_cast<uint64_t>(off) * args.head_dim + d;
        const uint64_t sc_elem_off = static_cast<uint64_t>(off) * groups_per_tok + grp;

        const float kv = hix2_h_bits2f(reinterpret_cast<G_CPTR(uint16_t)>(args.k_in_va)[src_off]);
        const float k_amax = hix2_wave_max_f32(fabsf(kv));
        const uint16_t k_sc_h = hix2_f2h_bits(k_amax * (1.0f / 127.0f));
        const float k_sc_f = hix2_h_bits2f(k_sc_h);
        const float k_inv = (k_sc_f > 0.0f) ? (1.0f / k_sc_f) : 0.0f;
        int32_t kq = __float2int_rn(kv * k_inv);
        kq = (kq > 127) ? 127 : ((kq < -127) ? -127 : kq);
        reinterpret_cast<G_PTR(int8_t)>(dst0_k_va)[tok_elem_off] = static_cast<int8_t>(kq);
        if (lane == 0u) {
            reinterpret_cast<G_PTR(uint16_t)>(dst0_k_va + data_bytes)[sc_elem_off] = k_sc_h;
        }
        if (has_ring) {
            reinterpret_cast<G_PTR(int8_t)>(dst1_k_va)[tok_elem_off] = static_cast<int8_t>(kq);
            if (lane == 0u) {
                reinterpret_cast<G_PTR(uint16_t)>(dst1_k_va + data_bytes)[sc_elem_off] = k_sc_h;
            }
        }

        const float vv = hix2_h_bits2f(reinterpret_cast<G_CPTR(uint16_t)>(args.v_in_va)[src_off]);
        const float v_amax = hix2_wave_max_f32(fabsf(vv));
        const uint16_t v_sc_h = hix2_f2h_bits(v_amax * (1.0f / 127.0f));
        const float v_sc_f = hix2_h_bits2f(v_sc_h);
        const float v_inv = (v_sc_f > 0.0f) ? (1.0f / v_sc_f) : 0.0f;
        int32_t vq = __float2int_rn(vv * v_inv);
        vq = (vq > 127) ? 127 : ((vq < -127) ? -127 : vq);
        reinterpret_cast<G_PTR(int8_t)>(dst0_v_va)[tok_elem_off] = static_cast<int8_t>(vq);
        if (lane == 0u) {
            reinterpret_cast<G_PTR(uint16_t)>(dst0_v_va + data_bytes)[sc_elem_off] = v_sc_h;
        }
        if (has_ring) {
            reinterpret_cast<G_PTR(int8_t)>(dst1_v_va)[tok_elem_off] = static_cast<int8_t>(vq);
            if (lane == 0u) {
                reinterpret_cast<G_PTR(uint16_t)>(dst1_v_va + data_bytes)[sc_elem_off] = v_sc_h;
            }
        }
    }
    if (args.idx_k_cache_va != 0ull && d < args.idx_dim) {
        const uint64_t isrc = static_cast<uint64_t>(t) * args.idx_dim + d;
        const uint64_t iblk_off = static_cast<uint64_t>(blk) * m5_kv_i8_blk_stride(args.idx_dim);
        const uint64_t idata_bytes = static_cast<uint64_t>(args.idx_dim) * 16ull;
        const uint32_t igroups = args.idx_dim >> 5;

        const float ikv = hix2_h_bits2f(reinterpret_cast<G_CPTR(uint16_t)>(args.idx_k_in_va)[isrc]);
        const float ik_amax = hix2_wave_max_f32(fabsf(ikv));
        const uint16_t ik_sc_h = hix2_f2h_bits(ik_amax * (1.0f / 127.0f));
        const float ik_sc_f = hix2_h_bits2f(ik_sc_h);
        const float ik_inv = (ik_sc_f > 0.0f) ? (1.0f / ik_sc_f) : 0.0f;
        int32_t ikq = __float2int_rn(ikv * ik_inv);
        ikq = (ikq > 127) ? 127 : ((ikq < -127) ? -127 : ikq);
        reinterpret_cast<G_PTR(int8_t)>(args.idx_k_cache_va + iblk_off)[static_cast<uint64_t>(off) * args.idx_dim + d] =
            static_cast<int8_t>(ikq);
        if (lane == 0u) {
            reinterpret_cast<G_PTR(uint16_t)>(args.idx_k_cache_va + iblk_off + idata_bytes)[
                static_cast<uint64_t>(off) * igroups + grp] = ik_sc_h;
        }
    }
}

// Grid: (m_tokens, ceil(max(head_dim, idx_dim) / 256), 1), Block: (256)
extern "C" __global__ __launch_bounds__(256)
void hix2_mistral5_dsa_kv_commit_f16(Hix2Mistral5DsaKvCommitArgs args) {
    m5_dsa_kv_commit_impl<false>(args);
}

// Grid: (m_tokens, ceil(max(head_dim, idx_dim) / 256), 1), Block: (256)
extern "C" __global__ __launch_bounds__(256)
void hix2_mistral5_dsa_kv_commit_i8(Hix2Mistral5DsaKvCommitArgs args) {
    m5_dsa_kv_commit_impl<true>(args);
}

template <bool INT8_KV>
__device__ __forceinline__ void m5_dsa_idx_scores_impl(Hix2Mistral5DsaIdxScoresArgs args) {
    const uint32_t k0 = static_cast<uint32_t>(blockIdx.x) * 64u;
    const uint32_t t0 = static_cast<uint32_t>(blockIdx.y) * 32u;
    if (t0 >= args.m_tokens || k0 >= args.scores_stride) return;

    const uint32_t tid = static_cast<uint32_t>(threadIdx.x);
    const uint32_t wave = tid >> 5;
    const uint32_t lane = tid & 31u;
    const uint32_t m_rem = (args.m_tokens - t0 < 32u) ? (args.m_tokens - t0) : 32u;
    const uint32_t H = args.n_heads;
    const uint32_t D = args.head_dim;

    const uint32_t q_start = (args.q_start_ptr_va != 0ull)
        ? *reinterpret_cast<G_CPTR(uint32_t)>(args.q_start_ptr_va)
        : args.q_start_imm;
    const uint32_t q_abs_max = q_start + t0 + m_rem - 1u;

    G_CPTR(uint16_t) q_idx = reinterpret_cast<G_CPTR(uint16_t)>(args.q_idx_va);
    G_CPTR(uint16_t) w_proj = reinterpret_cast<G_CPTR(uint16_t)>(args.w_proj_va);
    G_CPTR(uint16_t) k_cache = reinterpret_cast<G_CPTR(uint16_t)>(args.k_idx_cache_va);
    G_PTR(float) sc_out = reinterpret_cast<G_PTR(float)>(args.scores_out_va);

    // Causal tile early-out: topk_select only inspects [0 .. q_start + m].
    if (k0 > q_abs_max) return;

    // Tiled prefill & decode path: BM=32 x BN=64, D=128 (64 uint32_t words), H<=8.
    // Row-major [row][word] tiles with a 68-word (272 B, 16 B-aligned) pitch so the inner loop can use
    // ds_read_b128 (K: one row per lane, bank-conflict-free per 8-lane phase; Q: wave-uniform broadcast)
    // instead of one scalar LDS load per dot2 pair.
    // sK[64][68] (17 KiB) + sQ[32][68] (8.5 KiB) + sW[32][8] (1 KiB) + sBlk[4] (16 B) < 32 KiB -> 2 CTAs/CU.
    __shared__ alignas(16) uint32_t sK[64][68];
    __shared__ alignas(16) uint32_t sQ[32][68];
    __shared__ float sW[32][8];
    __shared__ uint32_t sBlk[4];

    // Decode fast path (m_rem == 1, D == 128, H <= 4): 8 keys/wave, Q in sQ, 1 barrier.
    if (m_rem == 1u && D == 128u && H <= 4u) {
        const uint32_t q_abs = q_start + t0;
        const uint64_t q_base = static_cast<uint64_t>(t0) * H * 128u;
        const uint64_t w_base = static_cast<uint64_t>(t0) * H;
        if (tid < H * 32u) {
            const uint32_t hi = tid >> 5;
            const uint32_t l = tid & 31u;
            const uint2 qv = reinterpret_cast<G_CPTR(uint2)>(q_idx + q_base + static_cast<uint64_t>(hi) * 128u)[l];
            sQ[hi][l * 2u + 0u] = qv.x;
            sQ[hi][l * 2u + 1u] = qv.y;
        }
        if (tid < H) {
            sW[0][tid] = hix2_h_bits2f(w_proj[w_base + tid]) * args.scale;
        }
        __syncthreads();
        G_PTR(float) out_row = sc_out + static_cast<uint64_t>(t0) * args.scores_stride;
        #pragma unroll 1
        for (uint32_t ki = 0u; ki < 8u; ++ki) {
            const uint32_t kp = k0 + wave * 8u + ki;
            if (kp >= args.scores_stride) break;
            if (kp > q_abs) {
                if (lane == 0u) out_row[kp] = -1.0e30f;
                continue;
            }
            uint32_t blk, off;
            m5_kv_blk_pos(args.block_table_va, kp, blk, off);
            uint2 kv;
            if (!INT8_KV) {
                const uint64_t phys_pos = static_cast<uint64_t>(blk) * 16ull + off;
                kv = reinterpret_cast<G_CPTR(uint2)>(k_cache + phys_pos * 128u)[lane];
            } else {
                const uint64_t blk_off = static_cast<uint64_t>(blk) * (128ull * 17ull);
                const uint32_t w4 = reinterpret_cast<G_CPTR(uint32_t)>(
                    args.k_idx_cache_va + blk_off + static_cast<uint64_t>(off) * 128u)[lane];
                const uint16_t sc_h = reinterpret_cast<G_CPTR(uint16_t)>(
                    args.k_idx_cache_va + blk_off + 2048ull)[static_cast<uint64_t>(off) * 4u + (lane >> 3)];
                m5_i8x4_to_h2_u32(w4, sc_h, kv.x, kv.y);
            }
            float tot = 0.0f;
            for (uint32_t hi = 0u; hi < H; ++hi) {
                const uint2 qv = *reinterpret_cast<const uint2*>(&sQ[hi][lane * 2u]);
                float d = hix2_dot2_u32(qv.x, kv.x, hix2_dot2_u32(qv.y, kv.y, 0.0f));
                d = hix2_wave_sum_f32(d);
                if (d > 0.0f) tot += d * sW[0][hi];
            }
            if (lane == 0u) out_row[kp] = tot;
        }
        return;
    }

    // Generic fallback for non-128 head_dim or H > 8
    if (D != 128u || H > 8u) {
        const uint32_t k_pos = k0 + wave * 8u;
        for (uint32_t m_off = 0u; m_off < m_rem; ++m_off) {
            const uint32_t m = t0 + m_off;
            const uint32_t q_abs = q_start + m;
            G_PTR(float) out_row = sc_out + static_cast<uint64_t>(m) * args.scores_stride;
            for (uint32_t ki = 0u; ki < 8u; ++ki) {
                const uint32_t kp = k_pos + ki;
                if (kp >= args.scores_stride) break;
                if (kp > q_abs) {
                    if (lane == 0u) out_row[kp] = -1.0e30f;
                    continue;
                }
                uint32_t blk, off;
                m5_kv_blk_pos(args.block_table_va, kp, blk, off);
                G_CPTR(uint16_t) q_m = q_idx + static_cast<uint64_t>(m) * H * D;
                G_CPTR(uint16_t) w_m = w_proj + static_cast<uint64_t>(m) * H;
                float total = 0.0f;
                if (!INT8_KV) {
                    const uint64_t phys_pos = static_cast<uint64_t>(blk) * 16ull + off;
                    G_CPTR(uint16_t) k_row = k_cache + phys_pos * D;
                    for (uint32_t h = 0u; h < H; ++h) {
                        float dot = 0.0f;
                        for (uint32_t d = lane; d < D; d += 32u) {
                            dot += hix2_h_bits2f(k_row[d]) * hix2_h_bits2f(q_m[static_cast<uint64_t>(h) * D + d]);
                        }
                        dot = hix2_wave_sum_f32(dot);
                        if (lane == 0u && dot > 0.0f) {
                            total += dot * (hix2_h_bits2f(w_m[h]) * args.scale);
                        }
                    }
                } else {
                    const uint64_t blk_off = static_cast<uint64_t>(blk) * m5_kv_i8_blk_stride(D);
                    G_CPTR(int8_t) k_row = reinterpret_cast<G_CPTR(int8_t)>(
                        args.k_idx_cache_va + blk_off + static_cast<uint64_t>(off) * D);
                    G_CPTR(uint16_t) k_sc = reinterpret_cast<G_CPTR(uint16_t)>(
                        args.k_idx_cache_va + blk_off + static_cast<uint64_t>(D) * 16ull +
                        static_cast<uint64_t>(off) * (D >> 5) * 2ull);
                    for (uint32_t h = 0u; h < H; ++h) {
                        float dot = 0.0f;
                        for (uint32_t d = lane; d < D; d += 32u) {
                            const float kv = static_cast<float>(k_row[d]) * hix2_h_bits2f(k_sc[d >> 5]);
                            dot += kv * hix2_h_bits2f(q_m[static_cast<uint64_t>(h) * D + d]);
                        }
                        dot = hix2_wave_sum_f32(dot);
                        if (lane == 0u && dot > 0.0f) {
                            total += dot * (hix2_h_bits2f(w_m[h]) * args.scale);
                        }
                    }
                }
                if (lane == 0u) out_row[kp] = total;
            }
        }
        return;
    }

    if (tid < 4u) {
        const uint32_t k_blk_start = k0 + tid * 16u;
        if (k_blk_start <= q_abs_max && k_blk_start < args.scores_stride) {
            sBlk[tid] = (args.block_table_va != 0ull)
                ? reinterpret_cast<G_CPTR(uint32_t)>(args.block_table_va)[k_blk_start >> 4]
                : (k_blk_start >> 4);
        } else {
            sBlk[tid] = 0u;
        }
    }
    __syncthreads();

    if (!INT8_KV) {
        // Load 64 keys x 128 fp16s (1024 uint4s) into sK[kb][word] (b128 stores)
        for (uint32_t idx = tid; idx < 64u * 16u; idx += 256u) {
            const uint32_t kb = idx >> 4;
            const uint32_t c = idx & 15u;
            const uint32_t kp = k0 + kb;
            uint4 kv = make_uint4(0u, 0u, 0u, 0u);
            if (kp <= q_abs_max && kp < args.scores_stride) {
                const uint64_t phys_pos = static_cast<uint64_t>(sBlk[kb >> 4]) * 16ull + (kb & 15u);
                kv = reinterpret_cast<G_CPTR(uint4)>(k_cache + phys_pos * 128u)[c];
            }
            *reinterpret_cast<uint4*>(&sK[kb][c * 4u]) = kv;
        }
    } else {
        // Load 64 keys x 128 int8s (512 uint4s) + f16 scales and dequantize into sK[kb][word] (b128 stores)
        for (uint32_t idx = tid; idx < 64u * 8u; idx += 256u) {
            const uint32_t kb = idx >> 3;
            const uint32_t c = idx & 7u;
            const uint32_t kp = k0 + kb;
            uint32_t h0 = 0u, h1 = 0u, h2 = 0u, h3 = 0u, h4 = 0u, h5 = 0u, h6 = 0u, h7 = 0u;
            if (kp <= q_abs_max && kp < args.scores_stride) {
                const uint64_t blk_off = static_cast<uint64_t>(sBlk[kb >> 4]) * (128ull * 17ull);
                const uint32_t off = kb & 15u;
                const uint4 w4 = reinterpret_cast<G_CPTR(uint4)>(
                    args.k_idx_cache_va + blk_off + static_cast<uint64_t>(off) * 128u)[c];
                const uint16_t sc_h = reinterpret_cast<G_CPTR(uint16_t)>(
                    args.k_idx_cache_va + blk_off + 2048ull)[static_cast<uint64_t>(off) * 4u + (c >> 1)];
                m5_i8x4_to_h2_u32(w4.x, sc_h, h0, h1);
                m5_i8x4_to_h2_u32(w4.y, sc_h, h2, h3);
                m5_i8x4_to_h2_u32(w4.z, sc_h, h4, h5);
                m5_i8x4_to_h2_u32(w4.w, sc_h, h6, h7);
            }
            *reinterpret_cast<uint4*>(&sK[kb][c * 8u]) = make_uint4(h0, h1, h2, h3);
            *reinterpret_cast<uint4*>(&sK[kb][c * 8u + 4u]) = make_uint4(h4, h5, h6, h7);
        }
    }
    for (uint32_t idx = tid; idx < m_rem * H; idx += 256u) {
        const uint32_t mi = idx / H;
        const uint32_t hi = idx - mi * H;
        sW[mi][hi] = hix2_h_bits2f(w_proj[static_cast<uint64_t>(t0 + mi) * H + hi]) * args.scale;
    }

    // 8 waves, each owning 4 rows (R=4) x 2 keys per lane (C=2: keys `lane` and `lane+32` of the 64-key tile).
    // Per 4-word chunk a thread issues 2 K + 4 Q ds_read_b128 for 32 dot2 (vs 1 + 8 for 8 rows x 1 key), cutting
    // LDS instructions per dot2 by 1.5x. Out-of-range keys are zero-filled in sK, so their dot is 0 and the
    // final store masks them exactly as before.
    const uint32_t m_base = wave * 4u;
    const uint32_t kl0 = lane;
    const uint32_t kl1 = lane + 32u;
    const uint32_t kp0 = k0 + kl0;
    const uint32_t kp1 = k0 + kl1;

    float total0[4];
    float total1[4];
    #pragma unroll
    for (uint32_t r = 0u; r < 4u; ++r) {
        total0[r] = 0.0f;
        total1[r] = 0.0f;
    }

    #pragma unroll 1
    for (uint32_t h = 0u; h < H; ++h) {
        // Load head h of Q[t0..t0+m_rem-1, h, 0..127] (512 uint4s = 2 uint4s/thread)
        for (uint32_t idx = tid; idx < 32u * 16u; idx += 256u) {
            const uint32_t mi = idx >> 4;
            const uint32_t c = idx & 15u;
            uint4 qv = make_uint4(0u, 0u, 0u, 0u);
            if (mi < m_rem) {
                qv = reinterpret_cast<G_CPTR(uint4)>(
                    q_idx + (static_cast<uint64_t>(t0 + mi) * H + h) * 128u)[c];
            }
            *reinterpret_cast<uint4*>(&sQ[mi][c * 4u]) = qv;
        }
        __syncthreads();

        float dot0[4];
        float dot1[4];
        #pragma unroll
        for (uint32_t r = 0u; r < 4u; ++r) {
            dot0[r] = 0.0f;
            dot1[r] = 0.0f;
        }

        const bool k0_live = (kp0 < args.scores_stride) && (kp0 <= q_abs_max);
        const bool k1_live = (kp1 < args.scores_stride) && (kp1 <= q_abs_max);
        if (m_base < m_rem && (k0_live || k1_live)) {
            // Per (row, key, head) the dot2 chain stays strictly ascending in the word index.
            #pragma unroll 1
            for (uint32_t c4 = 0u; c4 < 16u; ++c4) {
                const uint4 ka = *reinterpret_cast<const uint4*>(&sK[kl0][c4 * 4u]);
                const uint4 kb = *reinterpret_cast<const uint4*>(&sK[kl1][c4 * 4u]);
                #pragma unroll
                for (uint32_t r = 0u; r < 4u; ++r) {
                    const uint4 qw4 = *reinterpret_cast<const uint4*>(&sQ[m_base + r][c4 * 4u]);
                    float a = dot0[r];
                    a = hix2_dot2_u32(qw4.x, ka.x, a);
                    a = hix2_dot2_u32(qw4.y, ka.y, a);
                    a = hix2_dot2_u32(qw4.z, ka.z, a);
                    a = hix2_dot2_u32(qw4.w, ka.w, a);
                    dot0[r] = a;
                    float b = dot1[r];
                    b = hix2_dot2_u32(qw4.x, kb.x, b);
                    b = hix2_dot2_u32(qw4.y, kb.y, b);
                    b = hix2_dot2_u32(qw4.z, kb.z, b);
                    b = hix2_dot2_u32(qw4.w, kb.w, b);
                    dot1[r] = b;
                }
            }
            #pragma unroll
            for (uint32_t r = 0u; r < 4u; ++r) {
                if (dot0[r] > 0.0f) total0[r] += dot0[r] * sW[m_base + r][h];
                if (dot1[r] > 0.0f) total1[r] += dot1[r] * sW[m_base + r][h];
            }
        }
        __syncthreads();
    }

    #pragma unroll
    for (uint32_t r = 0u; r < 4u; ++r) {
        const uint32_t m_off = m_base + r;
        if (m_off < m_rem) {
            const uint32_t q_abs = q_start + t0 + m_off;
            G_PTR(float) row = sc_out + static_cast<uint64_t>(t0 + m_off) * args.scores_stride;
            if (kp0 < args.scores_stride) row[kp0] = (kp0 <= q_abs) ? total0[r] : -1.0e30f;
            if (kp1 < args.scores_stride) row[kp1] = (kp1 <= q_abs) ? total1[r] : -1.0e30f;
        }
    }
}

// Grid: (ceil(scores_stride / 64), ceil(m_tokens / 32), 1), Block: (256)
extern "C" __global__ __launch_bounds__(256)
void hix2_mistral5_dsa_idx_scores_f16(Hix2Mistral5DsaIdxScoresArgs args) {
    m5_dsa_idx_scores_impl<false>(args);
}

// Grid: (ceil(scores_stride / 64), ceil(m_tokens / 32), 1), Block: (256)
extern "C" __global__ __launch_bounds__(256)
void hix2_mistral5_dsa_idx_scores_i8(Hix2Mistral5DsaIdxScoresArgs args) {
    m5_dsa_idx_scores_impl<true>(args);
}

// Grid: (m_tokens, 1, 1), Block: (256)
extern "C" __global__ __launch_bounds__(256)
void hix2_mistral5_dsa_idx_topk_select(Hix2Mistral5DsaIdxTopkArgs args) {
    const uint32_t m = static_cast<uint32_t>(blockIdx.x);
    if (m >= args.m_tokens || args.topk == 0u) return;

    const uint32_t tid = static_cast<uint32_t>(threadIdx.x);
    const uint32_t lane = tid & 31u;
    const uint32_t w_half = tid >> 7;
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

    constexpr uint32_t kCandCap = 2048u;
    __shared__ union {
        uint32_t hist_p1[2][2048];
        struct {
            uint32_t cand_idx[kCandCap];
            uint32_t cand_ord[kCandCap];
        } c;
    } s_u;
    __shared__ uint32_t s_hist_small[256];
    __shared__ uint32_t s_wave_sum[8];
    __shared__ uint32_t s_bkt0;
    __shared__ uint32_t s_gt0_tot;
    __shared__ uint32_t s_cand0_tot;
    __shared__ uint32_t s_out_gt;
    __shared__ uint32_t s_cand_n;
    __shared__ uint32_t s_prefix;
    __shared__ uint32_t s_mask;
    __shared__ uint32_t s_need;

    G_CPTR(float) sc_row = reinterpret_cast<G_CPTR(float)>(args.scores_va) + static_cast<uint64_t>(m) * args.scores_stride;
    const uint32_t align_u32 = static_cast<uint32_t>((reinterpret_cast<uint64_t>(sc_row) >> 2) & 3ull);
    const uint32_t head_raw = (4u - align_u32) & 3u;
    const uint32_t lead = (head_raw < n_valid) ? head_raw : n_valid;
    const uint32_t n_vec4 = (n_valid - lead) >> 2;
    const uint32_t tail0 = lead + (n_vec4 << 2);
    G_CPTR(uint4) sc_v4 = reinterpret_cast<G_CPTR(uint4)>(sc_row + lead);

    for (uint32_t b = tid; b < 4096u; b += 256u) s_u.hist_p1[b >> 11][b & 2047u] = 0u;
    __syncthreads();

    // Pass 1: 11-bit MSB histogram (bits [31..21]) with vectorized uint4 loads
    if (tid < lead) {
        const uint32_t ord = m5_float_to_ord(sc_row[tid]);
        atomicAdd(&s_u.hist_p1[w_half][ord >> 21], 1u);
    }
    const uint32_t n_vec_full2 = n_vec4 & ~511u;
    for (uint32_t vi = tid; vi < n_vec_full2; vi += 512u) {
        const uint4 v0 = sc_v4[vi];
        const uint4 v1 = sc_v4[vi + 256u];
        atomicAdd(&s_u.hist_p1[w_half][m5_float_to_ord(__uint_as_float(v0.x)) >> 21], 1u);
        atomicAdd(&s_u.hist_p1[w_half][m5_float_to_ord(__uint_as_float(v0.y)) >> 21], 1u);
        atomicAdd(&s_u.hist_p1[w_half][m5_float_to_ord(__uint_as_float(v0.z)) >> 21], 1u);
        atomicAdd(&s_u.hist_p1[w_half][m5_float_to_ord(__uint_as_float(v0.w)) >> 21], 1u);
        atomicAdd(&s_u.hist_p1[w_half][m5_float_to_ord(__uint_as_float(v1.x)) >> 21], 1u);
        atomicAdd(&s_u.hist_p1[w_half][m5_float_to_ord(__uint_as_float(v1.y)) >> 21], 1u);
        atomicAdd(&s_u.hist_p1[w_half][m5_float_to_ord(__uint_as_float(v1.z)) >> 21], 1u);
        atomicAdd(&s_u.hist_p1[w_half][m5_float_to_ord(__uint_as_float(v1.w)) >> 21], 1u);
    }
    for (uint32_t vi = n_vec_full2 + tid; vi < n_vec4; vi += 256u) {
        const uint4 v = sc_v4[vi];
        atomicAdd(&s_u.hist_p1[w_half][m5_float_to_ord(__uint_as_float(v.x)) >> 21], 1u);
        atomicAdd(&s_u.hist_p1[w_half][m5_float_to_ord(__uint_as_float(v.y)) >> 21], 1u);
        atomicAdd(&s_u.hist_p1[w_half][m5_float_to_ord(__uint_as_float(v.z)) >> 21], 1u);
        atomicAdd(&s_u.hist_p1[w_half][m5_float_to_ord(__uint_as_float(v.w)) >> 21], 1u);
    }
    if (tail0 + tid < n_valid) {
        const uint32_t ord = m5_float_to_ord(sc_row[tail0 + tid]);
        atomicAdd(&s_u.hist_p1[w_half][ord >> 21], 1u);
    }
    __syncthreads();

    // Parallel block scan over 2048 MSB buckets descending
    uint32_t grp_sum = 0u;
    #pragma unroll
    for (uint32_t k = 0u; k < 8u; ++k) {
        const uint32_t b = 2047u - (tid * 8u + k);
        const uint32_t c = s_u.hist_p1[0][b] + s_u.hist_p1[1][b];
        s_u.hist_p1[0][b] = c;
        grp_sum += c;
    }
    uint32_t w_inc = grp_sum;
    #pragma unroll
    for (int off = 1; off < 32; off <<= 1) {
        const uint32_t up = static_cast<uint32_t>(__shfl_up(static_cast<int>(w_inc), off, 32));
        if (lane >= static_cast<uint32_t>(off)) w_inc += up;
    }
    if (lane == 31u) s_wave_sum[tid >> 5] = w_inc;
    __syncthreads();
    uint32_t w_base = 0u;
    const uint32_t my_wave = tid >> 5;
    for (uint32_t w = 0u; w < my_wave; ++w) w_base += s_wave_sum[w];
    const uint32_t grp_exc = w_base + w_inc - grp_sum;

    if (grp_exc < args.topk && grp_exc + grp_sum >= args.topk) {
        uint32_t cur = grp_exc;
        #pragma unroll
        for (uint32_t k = 0u; k < 8u; ++k) {
            const uint32_t b = 2047u - (tid * 8u + k);
            const uint32_t c = s_u.hist_p1[0][b];
            if (cur < args.topk && cur + c >= args.topk) {
                s_bkt0 = b;
                s_gt0_tot = cur;
                s_cand0_tot = c;
                break;
            }
            cur += c;
        }
    }
    if (tid == 0u) {
        s_out_gt = 0u;
        s_cand_n = 0u;
    }
    __syncthreads();

    const uint32_t bkt0 = s_bkt0;
    const uint32_t gt0_tot = s_gt0_tot;
    const uint32_t cand0_tot = s_cand0_tot;

    // Pass 2: emit > bkt0 directly, and either buffer == bkt0 in LDS (fast path) or refine via 3 passes
    if (cand0_tot <= kCandCap) {
        auto emit_p2 = [&](uint32_t idx, uint32_t ord) __attribute__((always_inline)) {
            const uint32_t bkt = ord >> 21;
            if (bkt > bkt0) {
                const uint32_t slot = atomicAdd(&s_out_gt, 1u);
                if (slot < args.topk) out_ids[slot] = static_cast<int32_t>(idx);
            } else if (bkt == bkt0) {
                const uint32_t cslot = atomicAdd(&s_cand_n, 1u);
                if (cslot < kCandCap) {
                    s_u.c.cand_idx[cslot] = idx;
                    s_u.c.cand_ord[cslot] = ord;
                }
            }
        };
        if (tid < lead) {
            emit_p2(tid, m5_float_to_ord(sc_row[tid]));
        }
        for (uint32_t vi = tid; vi < n_vec4; vi += 256u) {
            const uint4 v = sc_v4[vi];
            const uint32_t base_i = lead + (vi << 2);
            emit_p2(base_i + 0u, m5_float_to_ord(__uint_as_float(v.x)));
            emit_p2(base_i + 1u, m5_float_to_ord(__uint_as_float(v.y)));
            emit_p2(base_i + 2u, m5_float_to_ord(__uint_as_float(v.z)));
            emit_p2(base_i + 3u, m5_float_to_ord(__uint_as_float(v.w)));
        }
        if (tail0 + tid < n_valid) {
            emit_p2(tail0 + tid, m5_float_to_ord(sc_row[tail0 + tid]));
        }
        __syncthreads();

        const uint32_t need_rem = args.topk - gt0_tot;
        const uint32_t nc = (s_cand_n < kCandCap) ? s_cand_n : kCandCap;
        if (nc <= need_rem) {
            for (uint32_t i = tid; i < nc; i += 256u) {
                const uint32_t slot = atomicAdd(&s_out_gt, 1u);
                if (slot < args.topk) out_ids[slot] = static_cast<int32_t>(s_u.c.cand_idx[i]);
            }
            return;
        }

        if (tid == 0u) {
            s_prefix = bkt0 << 21;
            s_mask = 0xFFE00000u;
            s_need = need_rem;
        }
        __syncthreads();

        // 3 passes x 7 bits in LDS over <= 2048 candidates (bits 20..14, 13..7, 6..0)
        for (int pass = 0; pass < 3; ++pass) {
            const uint32_t shift = static_cast<uint32_t>(14 - pass * 7);
            if (tid < 128u) s_hist_small[tid] = 0u;
            __syncthreads();

            const uint32_t pfx = s_prefix;
            const uint32_t msk = s_mask;
            for (uint32_t i = tid; i < nc; i += 256u) {
                const uint32_t ord = s_u.c.cand_ord[i];
                if ((ord & msk) == pfx) {
                    atomicAdd(&s_hist_small[(ord >> shift) & 0x7Fu], 1u);
                }
            }
            __syncthreads();

            if (tid == 0u) {
                uint32_t need = s_need;
                uint32_t cum = 0u;
                uint32_t picked = 0u;
                for (int b = 127; b >= 0; --b) {
                    const uint32_t c = s_hist_small[b];
                    if (cum + c >= need) {
                        picked = static_cast<uint32_t>(b);
                        s_need = need - cum;
                        break;
                    }
                    cum += c;
                }
                s_prefix = pfx | (picked << shift);
                s_mask = msk | (0x7Fu << shift);
            }
            __syncthreads();
        }

        const uint32_t thresh = s_prefix;
        for (uint32_t i = tid; i < nc; i += 256u) {
            if (s_u.c.cand_ord[i] > thresh) {
                const uint32_t slot = atomicAdd(&s_out_gt, 1u);
                if (slot < args.topk) out_ids[slot] = static_cast<int32_t>(s_u.c.cand_idx[i]);
            }
        }
        __syncthreads();
        if (s_out_gt < args.topk) {
            for (uint32_t i = tid; i < nc; i += 256u) {
                if (s_u.c.cand_ord[i] == thresh) {
                    const uint32_t slot = atomicAdd(&s_out_gt, 1u);
                    if (slot < args.topk) out_ids[slot] = static_cast<int32_t>(s_u.c.cand_idx[i]);
                }
            }
        }
        return;
    }

    // Fallback when > 2048 items tie in the boundary 11-bit bucket
    if (tid == 0u) {
        s_prefix = bkt0 << 21;
        s_mask = 0xFFE00000u;
        s_need = args.topk - gt0_tot;
    }
    __syncthreads();

    for (int pass = 0; pass < 3; ++pass) {
        const uint32_t shift = static_cast<uint32_t>(14 - pass * 7);
        if (tid < 128u) s_hist_small[tid] = 0u;
        __syncthreads();

        const uint32_t pfx = s_prefix;
        const uint32_t msk = s_mask;
        auto hist_fb = [&](uint32_t ord) __attribute__((always_inline)) {
            if ((ord & msk) == pfx) atomicAdd(&s_hist_small[(ord >> shift) & 0x7Fu], 1u);
        };
        if (tid < lead) hist_fb(m5_float_to_ord(sc_row[tid]));
        for (uint32_t vi = tid; vi < n_vec4; vi += 256u) {
            const uint4 v = sc_v4[vi];
            hist_fb(m5_float_to_ord(__uint_as_float(v.x)));
            hist_fb(m5_float_to_ord(__uint_as_float(v.y)));
            hist_fb(m5_float_to_ord(__uint_as_float(v.z)));
            hist_fb(m5_float_to_ord(__uint_as_float(v.w)));
        }
        if (tail0 + tid < n_valid) hist_fb(m5_float_to_ord(sc_row[tail0 + tid]));
        __syncthreads();

        if (tid == 0u) {
            uint32_t need = s_need;
            uint32_t cum = 0u;
            uint32_t picked = 0u;
            for (int b = 127; b >= 0; --b) {
                const uint32_t c = s_hist_small[b];
                if (cum + c >= need) {
                    picked = static_cast<uint32_t>(b);
                    s_need = need - cum;
                    break;
                }
                cum += c;
            }
            s_prefix = pfx | (picked << shift);
            s_mask = msk | (0x7Fu << shift);
        }
        __syncthreads();
    }

    const uint32_t thresh = s_prefix;
    auto emit_gt = [&](uint32_t idx, uint32_t ord) __attribute__((always_inline)) {
        if (ord > thresh) {
            const uint32_t slot = atomicAdd(&s_out_gt, 1u);
            if (slot < args.topk) out_ids[slot] = static_cast<int32_t>(idx);
        }
    };
    if (tid < lead) emit_gt(tid, m5_float_to_ord(sc_row[tid]));
    for (uint32_t vi = tid; vi < n_vec4; vi += 256u) {
        const uint4 v = sc_v4[vi];
        const uint32_t base_i = lead + (vi << 2);
        emit_gt(base_i + 0u, m5_float_to_ord(__uint_as_float(v.x)));
        emit_gt(base_i + 1u, m5_float_to_ord(__uint_as_float(v.y)));
        emit_gt(base_i + 2u, m5_float_to_ord(__uint_as_float(v.z)));
        emit_gt(base_i + 3u, m5_float_to_ord(__uint_as_float(v.w)));
    }
    if (tail0 + tid < n_valid) emit_gt(tail0 + tid, m5_float_to_ord(sc_row[tail0 + tid]));
    __syncthreads();

    if (s_out_gt < args.topk) {
        auto emit_eq = [&](uint32_t idx, uint32_t ord) __attribute__((always_inline)) {
            if (ord == thresh) {
                const uint32_t slot = atomicAdd(&s_out_gt, 1u);
                if (slot < args.topk) out_ids[slot] = static_cast<int32_t>(idx);
            }
        };
        if (tid < lead) emit_eq(tid, m5_float_to_ord(sc_row[tid]));
        for (uint32_t vi = tid; vi < n_vec4; vi += 256u) {
            const uint4 v = sc_v4[vi];
            const uint32_t base_i = lead + (vi << 2);
            emit_eq(base_i + 0u, m5_float_to_ord(__uint_as_float(v.x)));
            emit_eq(base_i + 1u, m5_float_to_ord(__uint_as_float(v.y)));
            emit_eq(base_i + 2u, m5_float_to_ord(__uint_as_float(v.z)));
            emit_eq(base_i + 3u, m5_float_to_ord(__uint_as_float(v.w)));
        }
        if (tail0 + tid < n_valid) emit_eq(tail0 + tid, m5_float_to_ord(sc_row[tail0 + tid]));
    }
}

template <bool INT8_KV>
__device__ __forceinline__ void m5_dsa_mqa_decode_splitk_impl(Hix2Mistral5DsaMqaDecodeArgs args) {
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
    const uint32_t grp = static_cast<uint32_t>(tid) >> 3;

    for (uint32_t idx = k0; idx < k1; ++idx) {
        const int32_t kp = use_topk ? tk_ids[idx] : static_cast<int32_t>(idx);
        if (kp < 0 || static_cast<uint32_t>(kp) >= n_valid) continue;

        uint32_t blk, off;
        m5_kv_blk_pos(args.block_table_va, static_cast<uint32_t>(kp), blk, off);
        uint64_t k_blk_va = 0ull;
        uint64_t v_blk_va = 0ull;
        m5_kv_read_blk_addrs<INT8_KV>(args.k_cache_va, args.v_cache_va, args.host_kv_va, args.res_va, 256u, blk, k_blk_va, v_blk_va);

        float dot = 0.0f;
        uint64_t tok_off = 0ull;
        if (!INT8_KV) {
            tok_off = static_cast<uint64_t>(off) * 256u + static_cast<uint32_t>(tid) * 4u;
            G_CPTR(uint16_t) kp_ptr = reinterpret_cast<G_CPTR(uint16_t)>(k_blk_va) + tok_off;
            for (int i = 0; i < 4; ++i) dot += qv[i] * hix2_h_bits2f(kp_ptr[i]);
        } else {
            const uint32_t kw = reinterpret_cast<G_CPTR(uint32_t)>(
                k_blk_va + static_cast<uint64_t>(off) * 256u)[tid];
            const float k_sc = hix2_h_bits2f(reinterpret_cast<G_CPTR(uint16_t)>(
                k_blk_va + 4096ull)[static_cast<uint64_t>(off) * 8u + grp]);
            dot = (qv[0] * static_cast<float>(static_cast<int8_t>(kw & 0xFFu)) +
                   qv[1] * static_cast<float>(static_cast<int8_t>((kw >> 8) & 0xFFu)) +
                   qv[2] * static_cast<float>(static_cast<int8_t>((kw >> 16) & 0xFFu)) +
                   qv[3] * static_cast<float>(static_cast<int8_t>(kw >> 24))) * k_sc;
        }
        const float score = m5_block_sum_64(dot, tid, s_red);

        const float new_max = (score > max_l) ? score : max_l;
        const float rescale = (max_l > -1.0e20f) ? expf(max_l - new_max) : 0.0f;
        const float w = expf(score - new_max);
        sum_exp = sum_exp * rescale + w;
        if (!INT8_KV) {
            G_CPTR(uint16_t) vp_ptr = reinterpret_cast<G_CPTR(uint16_t)>(v_blk_va) + tok_off;
            for (int i = 0; i < 4; ++i) {
                acc[i] = acc[i] * rescale + w * hix2_h_bits2f(vp_ptr[i]);
            }
        } else {
            const uint32_t vw = reinterpret_cast<G_CPTR(uint32_t)>(
                v_blk_va + static_cast<uint64_t>(off) * 256u)[tid];
            const float v_sc = hix2_h_bits2f(reinterpret_cast<G_CPTR(uint16_t)>(
                v_blk_va + 4096ull)[static_cast<uint64_t>(off) * 8u + grp]);
            const float w_v = w * v_sc;
            acc[0] = acc[0] * rescale + w_v * static_cast<float>(static_cast<int8_t>(vw & 0xFFu));
            acc[1] = acc[1] * rescale + w_v * static_cast<float>(static_cast<int8_t>((vw >> 8) & 0xFFu));
            acc[2] = acc[2] * rescale + w_v * static_cast<float>(static_cast<int8_t>((vw >> 16) & 0xFFu));
            acc[3] = acc[3] * rescale + w_v * static_cast<float>(static_cast<int8_t>(vw >> 24));
        }
        max_l = new_max;
    }

    const float inv_s = (sum_exp > 0.0f) ? (1.0f / sum_exp) : 0.0f;
    for (int i = 0; i < 4; ++i) partial[tid * 4 + i] = acc[i] * inv_s;
    if (tid == 0) {
        lse_out[lse_idx] = (sum_exp > 0.0f) ? (max_l + logf(sum_exp)) : -1.0e30f;
    }
}

// Grid: (n_q_heads, num_splits, m_tokens), Block: (64) -> d = lane*4 + 0..3 (or 2 waves covering 64*4=256)
extern "C" __global__ __launch_bounds__(64)
void hix2_mistral5_dsa_mqa_decode_splitk_f16(Hix2Mistral5DsaMqaDecodeArgs args) {
    m5_dsa_mqa_decode_splitk_impl<false>(args);
}

// Grid: (n_q_heads, num_splits, m_tokens), Block: (64) -> d = lane*4 + 0..3 (or 2 waves covering 64*4=256)
extern "C" __global__ __launch_bounds__(64)
void hix2_mistral5_dsa_mqa_decode_splitk_i8(Hix2Mistral5DsaMqaDecodeArgs args) {
    m5_dsa_mqa_decode_splitk_impl<true>(args);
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

template <bool INT8_KV>
__device__ __forceinline__ void m5_dsa_mqa_prefill_impl(Hix2Mistral5DsaMqaPrefillArgs args) {
    const uint32_t tid = static_cast<uint32_t>(threadIdx.x);
    const uint32_t wave = tid >> 5;
    const uint32_t lane = tid & 31u;
    const uint32_t h = static_cast<uint32_t>(blockIdx.x) * 4u + wave;
    const uint32_t m = static_cast<uint32_t>(blockIdx.y);
    if (m >= args.m_tokens || args.head_dim != 256u || args.n_q_heads == 0u) return;

    const uint32_t n_valid = args.q_start_pos + m + 1u;
    const bool use_topk = (args.topk_ids_va != 0ull && n_valid > args.topk);
    const uint32_t eff_len = use_topk ? args.topk : n_valid;
    const bool h_act = (h < args.n_q_heads);

    if (eff_len == 0u) {
        if (h_act) {
            reinterpret_cast<G_PTR(uint4)>(
                args.out_va + (static_cast<uint64_t>(m) * args.n_q_heads + h) * 512ull)[lane] = make_uint4(0u, 0u, 0u, 0u);
        }
        return;
    }

    uint4 q_u4 = make_uint4(0u, 0u, 0u, 0u);
    if (h_act) {
        q_u4 = reinterpret_cast<G_CPTR(uint4)>(
            args.q_va + (static_cast<uint64_t>(m) * args.n_q_heads + h) * 512ull)[lane];
    }

    G_CPTR(uint16_t) kc = reinterpret_cast<G_CPTR(uint16_t)>(args.k_cache_va);
    G_CPTR(uint16_t) vc = reinterpret_cast<G_CPTR(uint16_t)>(args.v_cache_va);
    G_CPTR(int32_t) tk_ids = use_topk
        ? (reinterpret_cast<G_CPTR(int32_t)>(args.topk_ids_va) + static_cast<uint64_t>(m) * args.topk)
        : nullptr;

    __shared__ alignas(16) uint32_t sK[8][128];
    __shared__ alignas(16) uint32_t sV[8][128];
    __shared__ int32_t s_ids[8];

    float max_l = -1.0e30f;
    float sum_exp = 0.0f;
    float acc0 = 0.0f, acc1 = 0.0f, acc2 = 0.0f, acc3 = 0.0f;
    float acc4 = 0.0f, acc5 = 0.0f, acc6 = 0.0f, acc7 = 0.0f;
    const uint32_t grp = lane >> 2;

    for (uint32_t k0 = 0u; k0 < eff_len; k0 += 8u) {
        int32_t kp_self = -1;
        if (lane < 8u && (k0 + lane) < eff_len) {
            const int32_t raw_kp = use_topk ? tk_ids[k0 + lane] : static_cast<int32_t>(k0 + lane);
            kp_self = (raw_kp >= 0 && static_cast<uint32_t>(raw_kp) < n_valid) ? raw_kp : -1;
        }
        const int32_t kp0 = __shfl(kp_self, static_cast<int>(wave));
        const int32_t kp1 = __shfl(kp_self, static_cast<int>(wave + 4u));
        if (wave == 0u && lane < 8u) s_ids[lane] = kp_self;

        uint32_t blk0 = 0u, off0 = 0u, blk1 = 0u, off1 = 0u;
        uint64_t k0_blk_va = 0ull, v0_blk_va = 0ull;
        uint64_t k1_blk_va = 0ull, v1_blk_va = 0ull;
        if (kp0 >= 0) {
            m5_kv_blk_pos(args.block_table_va, static_cast<uint32_t>(kp0), blk0, off0);
            m5_kv_read_blk_addrs<INT8_KV>(args.k_cache_va, args.v_cache_va, args.host_kv_va, args.res_va, 256u, blk0, k0_blk_va, v0_blk_va);
        }
        if (kp1 >= 0) {
            m5_kv_blk_pos(args.block_table_va, static_cast<uint32_t>(kp1), blk1, off1);
            m5_kv_read_blk_addrs<INT8_KV>(args.k_cache_va, args.v_cache_va, args.host_kv_va, args.res_va, 256u, blk1, k1_blk_va, v1_blk_va);
        }

        {
            uint4 k_r0 = make_uint4(0u, 0u, 0u, 0u);
            uint4 k_r1 = make_uint4(0u, 0u, 0u, 0u);
            if (!INT8_KV) {
                if (kp0 >= 0) k_r0 = reinterpret_cast<G_CPTR(uint4)>(k0_blk_va + static_cast<uint64_t>(off0) * 512ull)[lane];
                if (kp1 >= 0) k_r1 = reinterpret_cast<G_CPTR(uint4)>(k1_blk_va + static_cast<uint64_t>(off1) * 512ull)[lane];
            } else {
                if (kp0 >= 0) {
                    const uint2 kw0 = reinterpret_cast<G_CPTR(uint2)>(
                        k0_blk_va + static_cast<uint64_t>(off0) * 256u)[lane];
                    const uint16_t sc0 = reinterpret_cast<G_CPTR(uint16_t)>(
                        k0_blk_va + 4096ull)[static_cast<uint64_t>(off0) * 8u + grp];
                    m5_i8x4_to_h2_u32(kw0.x, sc0, k_r0.x, k_r0.y);
                    m5_i8x4_to_h2_u32(kw0.y, sc0, k_r0.z, k_r0.w);
                }
                if (kp1 >= 0) {
                    const uint2 kw1 = reinterpret_cast<G_CPTR(uint2)>(
                        k1_blk_va + static_cast<uint64_t>(off1) * 256u)[lane];
                    const uint16_t sc1 = reinterpret_cast<G_CPTR(uint16_t)>(
                        k1_blk_va + 4096ull)[static_cast<uint64_t>(off1) * 8u + grp];
                    m5_i8x4_to_h2_u32(kw1.x, sc1, k_r1.x, k_r1.y);
                    m5_i8x4_to_h2_u32(kw1.y, sc1, k_r1.z, k_r1.w);
                }
            }
            *reinterpret_cast<uint4*>(&sK[wave][lane * 4u]) = k_r0;
            *reinterpret_cast<uint4*>(&sK[wave + 4u][lane * 4u]) = k_r1;
        }
        {
            uint4 v_r0 = make_uint4(0u, 0u, 0u, 0u);
            uint4 v_r1 = make_uint4(0u, 0u, 0u, 0u);
            if (!INT8_KV) {
                if (kp0 >= 0) v_r0 = reinterpret_cast<G_CPTR(uint4)>(v0_blk_va + static_cast<uint64_t>(off0) * 512ull)[lane];
                if (kp1 >= 0) v_r1 = reinterpret_cast<G_CPTR(uint4)>(v1_blk_va + static_cast<uint64_t>(off1) * 512ull)[lane];
            } else {
                if (kp0 >= 0) {
                    const uint2 vw0 = reinterpret_cast<G_CPTR(uint2)>(
                        v0_blk_va + static_cast<uint64_t>(off0) * 256u)[lane];
                    const uint16_t sc0 = reinterpret_cast<G_CPTR(uint16_t)>(
                        v0_blk_va + 4096ull)[static_cast<uint64_t>(off0) * 8u + grp];
                    m5_i8x4_to_h2_u32(vw0.x, sc0, v_r0.x, v_r0.y);
                    m5_i8x4_to_h2_u32(vw0.y, sc0, v_r0.z, v_r0.w);
                }
                if (kp1 >= 0) {
                    const uint2 vw1 = reinterpret_cast<G_CPTR(uint2)>(
                        v1_blk_va + static_cast<uint64_t>(off1) * 256u)[lane];
                    const uint16_t sc1 = reinterpret_cast<G_CPTR(uint16_t)>(
                        v1_blk_va + 4096ull)[static_cast<uint64_t>(off1) * 8u + grp];
                    m5_i8x4_to_h2_u32(vw1.x, sc1, v_r1.x, v_r1.y);
                    m5_i8x4_to_h2_u32(vw1.y, sc1, v_r1.z, v_r1.w);
                }
            }
            *reinterpret_cast<uint4*>(&sV[wave][lane * 4u]) = v_r0;
            *reinterpret_cast<uint4*>(&sV[wave + 4u][lane * 4u]) = v_r1;
        }
        __syncthreads();

        if (h_act) {
            auto step4 = [&](uint32_t base_r) __attribute__((always_inline)) {
                const int32_t id0 = s_ids[base_r + 0u];
                const int32_t id1 = s_ids[base_r + 1u];
                const int32_t id2 = s_ids[base_r + 2u];
                const int32_t id3 = s_ids[base_r + 3u];
                auto dot_key = [&](uint32_t r) __attribute__((always_inline)) -> float {
                    const uint4 kv = *reinterpret_cast<const uint4*>(&sK[r][lane * 4u]);
                    float d = hix2_dot2_u32(q_u4.x, kv.x, 0.0f);
                    d = hix2_dot2_u32(q_u4.y, kv.y, d);
                    d = hix2_dot2_u32(q_u4.z, kv.z, d);
                    return hix2_dot2_u32(q_u4.w, kv.w, d);
                };
                float d0 = dot_key(base_r + 0u);
                float d1 = dot_key(base_r + 1u);
                float d2 = dot_key(base_r + 2u);
                float d3 = dot_key(base_r + 3u);
                hix2_wave_sum4_f32(d0, d1, d2, d3);

                const float sc0 = (id0 >= 0) ? (d0 * args.scale) : -1.0e30f;
                const float sc1 = (id1 >= 0) ? (d1 * args.scale) : -1.0e30f;
                const float sc2 = (id2 >= 0) ? (d2 * args.scale) : -1.0e30f;
                const float sc3 = (id3 >= 0) ? (d3 * args.scale) : -1.0e30f;
                const float bmax = fmaxf(fmaxf(sc0, sc1), fmaxf(sc2, sc3));
                if (bmax > -1.0e20f) {
                    const float new_max = (bmax > max_l) ? bmax : max_l;
                    const float rescale = (max_l > -1.0e20f) ? expf(max_l - new_max) : 0.0f;
                    sum_exp *= rescale;
                    acc0 *= rescale; acc1 *= rescale; acc2 *= rescale; acc3 *= rescale;
                    acc4 *= rescale; acc5 *= rescale; acc6 *= rescale; acc7 *= rescale;
                    auto acc_v = [&](uint32_t r, int32_t idr, float scr) __attribute__((always_inline)) {
                        if (idr < 0) return;
                        const float w = expf(scr - new_max);
                        sum_exp += w;
                        const uint4 vv = *reinterpret_cast<const uint4*>(&sV[r][lane * 4u]);
                        float v0, v1, v2, v3, v4, v5, v6, v7;
                        hix2_unpack_h2_word(vv.x, v0, v1);
                        hix2_unpack_h2_word(vv.y, v2, v3);
                        hix2_unpack_h2_word(vv.z, v4, v5);
                        hix2_unpack_h2_word(vv.w, v6, v7);
                        acc0 += w * v0; acc1 += w * v1; acc2 += w * v2; acc3 += w * v3;
                        acc4 += w * v4; acc5 += w * v5; acc6 += w * v6; acc7 += w * v7;
                    };
                    acc_v(base_r + 0u, id0, sc0);
                    acc_v(base_r + 1u, id1, sc1);
                    acc_v(base_r + 2u, id2, sc2);
                    acc_v(base_r + 3u, id3, sc3);
                    max_l = new_max;
                }
            };
            step4(0u);
            step4(4u);
        }
        if (k0 + 8u < eff_len) __syncthreads();
    }

    if (h_act) {
        const float inv_s = (sum_exp > 0.0f) ? (1.0f / sum_exp) : 0.0f;
        uint4 out_u4;
        out_u4.x = hix2_pack_h2_bits(acc0 * inv_s, acc1 * inv_s);
        out_u4.y = hix2_pack_h2_bits(acc2 * inv_s, acc3 * inv_s);
        out_u4.z = hix2_pack_h2_bits(acc4 * inv_s, acc5 * inv_s);
        out_u4.w = hix2_pack_h2_bits(acc6 * inv_s, acc7 * inv_s);
        reinterpret_cast<G_PTR(uint4)>(
            args.out_va + (static_cast<uint64_t>(m) * args.n_q_heads + h) * 512ull)[lane] = out_u4;
    }
}

// Grid: (ceil(n_q_heads / 4), m_tokens, 1), Block: (128) -> 4 waves share K/V & topk_ids per token
extern "C" __global__ __launch_bounds__(128)
void hix2_mistral5_dsa_mqa_prefill_f16(Hix2Mistral5DsaMqaPrefillArgs args) {
    m5_dsa_mqa_prefill_impl<false>(args);
}

// Grid: (ceil(n_q_heads / 4), m_tokens, 1), Block: (128) -> 4 waves share K/V & topk_ids per token
extern "C" __global__ __launch_bounds__(128)
void hix2_mistral5_dsa_mqa_prefill_i8(Hix2Mistral5DsaMqaPrefillArgs args) {
    m5_dsa_mqa_prefill_impl<true>(args);
}

// Grid: (1, 1, 1), Block: (1024, 1, 1)
extern "C" __global__ __launch_bounds__(1024)
void hix2_mistral5_dsa_kv_resolve_meta(Hix2Mistral5DsaKvResolveArgs args) {
    constexpr int kThreads = 1024;
    constexpr int kClaimCap = 4096;
    const int tid = static_cast<int>(threadIdx.x);
    const int blocks = static_cast<int>(args.n_blocks);
    const int slots = static_cast<int>(args.n_slots);
    if (blocks <= 0 || slots <= 0 || args.n_items == 0u) return;

    G_CPTR(Hix2Mistral5DsaKvResolveItem) items = reinterpret_cast<G_CPTR(Hix2Mistral5DsaKvResolveItem)>(args.items_va);
    G_PTR(int32_t) res = reinterpret_cast<G_PTR(int32_t)>(args.res_va);
    G_PTR(int32_t) slot_block = reinterpret_cast<G_PTR(int32_t)>(args.slot_block_va);
    G_PTR(int32_t) slot_state = reinterpret_cast<G_PTR(int32_t)>(args.slot_state_va);
    G_PTR(int32_t) ctl = reinterpret_cast<G_PTR(int32_t)>(args.ctl_va);
    G_PTR(int32_t) miss_block = reinterpret_cast<G_PTR(int32_t)>(args.miss_block_va);
    G_PTR(int32_t) miss_slot = reinterpret_cast<G_PTR(int32_t)>(args.miss_slot_va);

    __shared__ Hix2KvResolveSmem<kThreads, kClaimCap> sm;
    if (tid == 0) {
        int e = ctl[0] + 1;
        if (e <= 0) e = 1;
        sm.s_epoch = e;
        int h = ctl[1];
        if (h < 0 || h >= slots) h = 0;
        sm.s_hand = h;
        sm.s_claims = 0;
        sm.s_hits = 0;
        sm.s_lookups = 0;
        sm.s_placed = 0;
        sm.s_overflow = 0;
    }
    __syncthreads();

    const int epoch = sm.s_epoch;
    int lookups = 0;
    int hits = 0;

    for (uint32_t bi = 0u; bi < args.n_items; ++bi) {
        const Hix2Mistral5DsaKvResolveItem it = items[bi];
        if (it.m_tokens == 0u || it.block_table_va == 0ull) continue;
        const uint32_t pos0 = (it.pos_ptr_va != 0ull)
            ? *reinterpret_cast<G_CPTR(uint32_t)>(it.pos_ptr_va)
            : it.pos_start;
        const uint32_t n_valid = pos0 + it.m_tokens;
        if (n_valid == 0u) continue;
        G_CPTR(uint32_t) blk_tbl = reinterpret_cast<G_CPTR(uint32_t)>(it.block_table_va);
        const bool use_topk = (it.topk_ids_va != 0ull && n_valid > it.topk && it.topk > 0u);
        if (use_topk) {
            G_CPTR(int32_t) tk = reinterpret_cast<G_CPTR(int32_t)>(it.topk_ids_va);
            const uint32_t total = it.m_tokens * it.topk;
            for (uint32_t idx = static_cast<uint32_t>(tid); idx < total; idx += static_cast<uint32_t>(kThreads)) {
                const int32_t kp = tk[idx];
                if (kp >= 0 && static_cast<uint32_t>(kp) < n_valid) {
                    const uint32_t p = static_cast<uint32_t>(kp);
                    const int32_t b = static_cast<int32_t>(blk_tbl[p >> 4]);
                    hix2_kv_probe_and_claim(
                        b, blocks, slots, epoch, kClaimCap,
                        res, slot_state, &sm.s_claims, sm.s_list, lookups, hits);
                }
            }
        } else {
            const uint32_t n_lb = (n_valid + 15u) >> 4;
            for (uint32_t lb = static_cast<uint32_t>(tid); lb < n_lb; lb += static_cast<uint32_t>(kThreads)) {
                const int32_t b = static_cast<int32_t>(blk_tbl[lb]);
                hix2_kv_probe_and_claim(
                    b, blocks, slots, epoch, kClaimCap,
                    res, slot_state, &sm.s_claims, sm.s_list, lookups, hits);
            }
        }
    }
    __syncthreads();

    hix2_kv_clock_finish_claims<kThreads, kClaimCap, false>(
        res, slot_block, slot_state, ctl, miss_block, miss_slot,
        blocks, slots, epoch, lookups, hits, sm);
}

// Grid: (min(n_slots, 64), 1, 1), Block: (256, 1, 1)
extern "C" __global__ __launch_bounds__(256)
void hix2_mistral5_dsa_kv_copy_misses(Hix2Mistral5DsaKvCopyMissesArgs args) {
    hix2_kv_copy_misses_grid<256, 2>(
        static_cast<uint32_t>(blockIdx.x),
        static_cast<uint32_t>(gridDim.x),
        static_cast<uint32_t>(threadIdx.x),
        args.ctl_va,
        args.miss_block_va,
        args.miss_slot_va,
        args.host_kv_va,
        args.ring_kv_va,
        args.kv_block_bytes * 2u,
        args.n_blocks,
        args.n_slots);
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

// Grid: (m_tokens, ceil(hidden_size / 256), 1), Block: (256)
// Computes y0 + y1 in FP32 so shortcut-MoE pre-residual GLP runs without F16 quantization.
extern "C" __global__ __launch_bounds__(256)
void hix2_mistral5_vec_add_f32(Hix2Mistral5WideWriteGlpArgs args) {
    const uint32_t t = static_cast<uint32_t>(blockIdx.x);
    const uint32_t d = static_cast<uint32_t>(blockIdx.y) * 256u + static_cast<uint32_t>(threadIdx.x);
    if (t >= args.m_tokens || d >= args.hidden_size) return;

    const uint64_t idx = static_cast<uint64_t>(t) * args.hidden_size + d;
    const float a = hix2_h_bits2f(reinterpret_cast<G_CPTR(uint16_t)>(args.y0_va)[idx]);
    const float b = hix2_h_bits2f(reinterpret_cast<G_CPTR(uint16_t)>(args.y1_va)[idx]);
    reinterpret_cast<G_PTR(float)>(args.steer_y_va)[idx] = a + b;
}

// Grid: (m_tokens, ceil(hidden_size / 256), 1), Block: (256)
// Reads FP32 steered sum from steer_y_va when steered, or exact FP32 (y0 + y1) when alpha_eff == 0 or masked.
extern "C" __global__ __launch_bounds__(256)
void hix2_mistral5_wide_write_steered_f16(Hix2Mistral5WideWriteGlpArgs args) {
    const uint32_t t = static_cast<uint32_t>(blockIdx.x);
    const uint32_t d = static_cast<uint32_t>(blockIdx.y) * 256u + static_cast<uint32_t>(threadIdx.x);
    if (t >= args.m_tokens || d >= args.hidden_size) return;

    bool steered = true;
    if (args.tok_layer_masks_va != 0ull && args.layer_idx < 128u) {
        G_CPTR(uint64_t) mp = reinterpret_cast<G_CPTR(uint64_t)>(args.tok_layer_masks_va) +
                              static_cast<uint64_t>(t) * 2ull + (args.layer_idx >> 6u);
        if (((*mp >> (args.layer_idx & 63u)) & 1ull) == 0ull) steered = false;
    }
    const float alpha_t = (args.tok_alphas_va != 0ull)
        ? reinterpret_cast<G_CPTR(float)>(args.tok_alphas_va)[t]
        : args.alpha_default;
    if (alpha_t == 0.0f) steered = false;

    const uint32_t H = args.hidden_size;
    const uint32_t S = args.num_streams;
    const uint64_t y_idx = static_cast<uint64_t>(t) * H + d;
    const float y = steered
        ? reinterpret_cast<G_CPTR(float)>(args.steer_y_va)[y_idx]
        : (hix2_h_bits2f(reinterpret_cast<G_CPTR(uint16_t)>(args.y0_va)[y_idx]) +
           hix2_h_bits2f(reinterpret_cast<G_CPTR(uint16_t)>(args.y1_va)[y_idx]));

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
// 7. Wave 1B Optimized Decode Kernels
// ---------------------------------------------------------------------------

// Fused wide_read_rmsnorm + FWHT128 + dynamic int8 quant (optional F16 norm output)
// Grid: (m_tokens, 1, 1), Block: (256)
extern "C" __global__ __launch_bounds__(256)
void hix2_mistral5_wide_read_rmsnorm_fwht_i8(Hix2Mistral5WideReadNormFwhtArgs args) {
    const uint32_t t = static_cast<uint32_t>(blockIdx.x);
    const uint32_t H = args.hidden_size;
    const uint32_t tiles = H >> 7;
    if (t >= args.m_tokens || tiles == 0u || tiles > 24u || (H & 127u) != 0u) return;

    const int tid = static_cast<int>(threadIdx.x);
    const uint32_t wave = static_cast<uint32_t>(tid) >> 5;
    const uint32_t lane = static_cast<uint32_t>(tid) & 31u;
    const uint32_t S = args.num_streams;

    __shared__ float s_w[8];
    __shared__ float s_red[8];
    __shared__ float s_am[8];

    G_CPTR(float) rlog = reinterpret_cast<G_CPTR(float)>(args.read_logit_va);
    if (static_cast<uint32_t>(tid) < S && static_cast<uint32_t>(tid) < 8u) {
        s_w[tid] = m5_sigmoid_f32(rlog[tid]);
    }
    __syncthreads();

    G_CPTR(uint16_t) st_row = reinterpret_cast<G_CPTR(uint16_t)>(args.streams_va) +
                              static_cast<uint64_t>(t) * S * H;
    G_CPTR(uint16_t) nw = (args.norm_w_va != 0ull) ? reinterpret_cast<G_CPTR(uint16_t)>(args.norm_w_va) : nullptr;
    G_PTR(uint16_t) out_f16 = (args.out_f16_va != 0ull)
        ? (reinterpret_cast<G_PTR(uint16_t)>(args.out_f16_va) + static_cast<uint64_t>(t) * H)
        : nullptr;
    G_PTR(int8_t) out_i8 = reinterpret_cast<G_PTR(int8_t)>(args.out_i8_va) + static_cast<uint64_t>(t) * H;
    G_PTR(float) sc_out = reinterpret_cast<G_PTR(float)>(args.out_sc_va);

    float r0[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    float r1[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    float r2[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    float sq = 0.0f;

    auto read_slot = [&](uint32_t t_idx, float (&dst)[4]) __attribute__((always_inline)) {
        if (t_idx >= tiles) return;
        const uint32_t base_c = t_idx * 128u + lane * 4u;
        for (uint32_t s = 0u; s < S; ++s) {
            const float sw = s_w[s];
            const uint2 v2 = *reinterpret_cast<G_CPTR(uint2)>(st_row + static_cast<uint64_t>(s) * H + base_c);
            float a0, a1, a2, a3;
            hix2_unpack_h2_word(v2.x, a0, a1);
            hix2_unpack_h2_word(v2.y, a2, a3);
            dst[0] += sw * a0; dst[1] += sw * a1; dst[2] += sw * a2; dst[3] += sw * a3;
        }
        sq += dst[0] * dst[0] + dst[1] * dst[1] + dst[2] * dst[2] + dst[3] * dst[3];
    };
    read_slot(wave, r0);
    if (tiles > 8u) read_slot(wave + 8u, r1);
    if (tiles > 16u) read_slot(wave + 16u, r2);

    const float tot_sq = m5_block_sum_256(sq, tid, s_red);
    const float inv_rms = (nw != nullptr) ? rsqrtf(tot_sq / static_cast<float>(H) + args.eps) : 1.0f;

    float am = 0.0f;
    auto norm_rot_slot = [&](uint32_t t_idx, float (&dst)[4]) __attribute__((always_inline)) {
        if (t_idx >= tiles) return;
        const uint32_t base_c = t_idx * 128u + lane * 4u;
        if (nw != nullptr) {
            const uint2 wv = *reinterpret_cast<G_CPTR(uint2)>(nw + base_c);
            float w0, w1, w2, w3;
            hix2_unpack_h2_word(wv.x, w0, w1);
            hix2_unpack_h2_word(wv.y, w2, w3);
            dst[0] = (dst[0] * inv_rms) * w0;
            dst[1] = (dst[1] * inv_rms) * w1;
            dst[2] = (dst[2] * inv_rms) * w2;
            dst[3] = (dst[3] * inv_rms) * w3;
        }
        const uint32_t h0 = hix2_pack_h2_bits(dst[0], dst[1]);
        const uint32_t h1 = hix2_pack_h2_bits(dst[2], dst[3]);
        if (out_f16 != nullptr) {
            *reinterpret_cast<G_PTR(uint2)>(out_f16 + base_c) = make_uint2(h0, h1);
        }
        hix2_unpack_h2_word(h0, dst[0], dst[1]);
        hix2_unpack_h2_word(h1, dst[2], dst[3]);
        dst[0] *= hix2_rademacher_sign(args.seed, args.col_off + base_c + 0u);
        dst[1] *= hix2_rademacher_sign(args.seed, args.col_off + base_c + 1u);
        dst[2] *= hix2_rademacher_sign(args.seed, args.col_off + base_c + 2u);
        dst[3] *= hix2_rademacher_sign(args.seed, args.col_off + base_c + 3u);
        hix2_fwht128_wave32_regs(dst, lane);
        am = fmaxf(am, fmaxf(fmaxf(fabsf(dst[0]), fabsf(dst[1])), fmaxf(fabsf(dst[2]), fabsf(dst[3]))));
    };
    norm_rot_slot(wave, r0);
    if (tiles > 8u) norm_rot_slot(wave + 8u, r1);
    if (tiles > 16u) norm_rot_slot(wave + 16u, r2);

    am = hix2_wave_max_f32(am);
    if (lane == 0u) s_am[wave] = am;
    __syncthreads();

    float tok_am = s_am[0];
    #pragma unroll
    for (int i = 1; i < 8; ++i) tok_am = fmaxf(tok_am, s_am[i]);
    const float inv = (tok_am > 0.0f) ? (127.0f / tok_am) : 0.0f;

    auto store_i8_slot = [&](uint32_t t_idx, const float (&src)[4]) __attribute__((always_inline)) {
        if (t_idx >= tiles) return;
        const uint32_t base_c = t_idx * 128u + lane * 4u;
        *reinterpret_cast<G_PTR(uint32_t)>(out_i8 + base_c) =
            hix2_pack_i8x4_from_f(src[0], src[1], src[2], src[3], inv);
    };
    store_i8_slot(wave, r0);
    if (tiles > 8u) store_i8_slot(wave + 8u, r1);
    if (tiles > 16u) store_i8_slot(wave + 16u, r2);

    if (tid == 0) {
        sc_out[t] = (tok_am > 0.0f) ? (tok_am / 127.0f) : 0.0f;
    }
}

// Vectorized wide residual write: Grid (m_tokens, ceil(H / 2048), 1), Block (256)
extern "C" __global__ __launch_bounds__(256)
void hix2_mistral5_wide_write_v4_f16(Hix2Mistral5WideWriteArgs args) {
    const uint32_t t = static_cast<uint32_t>(blockIdx.x);
    const uint32_t tid = static_cast<uint32_t>(threadIdx.x);
    const uint32_t d8 = (static_cast<uint32_t>(blockIdx.y) * 256u + tid) * 8u;
    const uint32_t H = args.hidden_size;
    const uint32_t S = args.num_streams;
    if (t >= args.m_tokens || d8 + 8u > H || S > 8u) return;

    __shared__ float s_rfac[8];
    __shared__ float s_wfac[8];
    if (tid < S) {
        const float rl = reinterpret_cast<G_CPTR(float)>(args.ret_logit_va)[tid];
        const float wl = reinterpret_cast<G_CPTR(float)>(args.write_logit_va)[tid];
        s_rfac[tid] = 1.0f - args.max_forget * m5_sigmoid_f32(-rl);
        s_wfac[tid] = 2.0f * m5_sigmoid_f32(wl);
    }
    __syncthreads();

    const uint64_t y_idx = static_cast<uint64_t>(t) * H + d8;
    const uint4 yv0 = *reinterpret_cast<G_CPTR(uint4)>(reinterpret_cast<G_CPTR(uint16_t)>(args.y0_va) + y_idx);
    float y[8];
    hix2_unpack_h2_word(yv0.x, y[0], y[1]);
    hix2_unpack_h2_word(yv0.y, y[2], y[3]);
    hix2_unpack_h2_word(yv0.z, y[4], y[5]);
    hix2_unpack_h2_word(yv0.w, y[6], y[7]);
    if (args.y1_va != 0ull) {
        const uint4 yv1 = *reinterpret_cast<G_CPTR(uint4)>(reinterpret_cast<G_CPTR(uint16_t)>(args.y1_va) + y_idx);
        float b[8];
        hix2_unpack_h2_word(yv1.x, b[0], b[1]);
        hix2_unpack_h2_word(yv1.y, b[2], b[3]);
        hix2_unpack_h2_word(yv1.z, b[4], b[5]);
        hix2_unpack_h2_word(yv1.w, b[6], b[7]);
        #pragma unroll
        for (int i = 0; i < 8; ++i) y[i] += b[i];
    }

    G_PTR(uint16_t) st_row = reinterpret_cast<G_PTR(uint16_t)>(args.streams_va) +
                             static_cast<uint64_t>(t) * S * H + d8;
    for (uint32_t s = 0u; s < S; ++s) {
        const float r_fac = s_rfac[s];
        const float w_fac = s_wfac[s];
        G_PTR(uint4) st_ptr = reinterpret_cast<G_PTR(uint4)>(st_row + static_cast<uint64_t>(s) * H);
        const uint4 pv = *st_ptr;
        float p[8];
        hix2_unpack_h2_word(pv.x, p[0], p[1]);
        hix2_unpack_h2_word(pv.y, p[2], p[3]);
        hix2_unpack_h2_word(pv.z, p[4], p[5]);
        hix2_unpack_h2_word(pv.w, p[6], p[7]);
        *st_ptr = make_uint4(
            hix2_pack_h2_bits(r_fac * p[0] + w_fac * y[0], r_fac * p[1] + w_fac * y[1]),
            hix2_pack_h2_bits(r_fac * p[2] + w_fac * y[2], r_fac * p[3] + w_fac * y[3]),
            hix2_pack_h2_bits(r_fac * p[4] + w_fac * y[4], r_fac * p[5] + w_fac * y[5]),
            hix2_pack_h2_bits(r_fac * p[6] + w_fac * y[6], r_fac * p[7] + w_fac * y[7]));
    }
}

// Batched multi-sequence GDP conv4+SiLU (Q+K+V combined in 1 dispatch)
// Grid: (ceil(max_ch / 256), 3, n_seqs), Block: (256)
extern "C" __global__ __launch_bounds__(256)
void hix2_mistral5_gdp_conv4_silu_batch_f16(Hix2Mistral5GdpConvBatchArgs args) {
    const uint32_t kind = static_cast<uint32_t>(blockIdx.y);
    const uint32_t seq_i = static_cast<uint32_t>(blockIdx.z);
    if (kind >= 3u || seq_i >= args.n_seqs || seq_i >= 8u) return;

    const uint32_t C = (kind == 0u) ? args.q_channels : ((kind == 1u) ? args.k_channels : args.v_channels);
    const uint32_t c = static_cast<uint32_t>(blockIdx.x) * 256u + static_cast<uint32_t>(threadIdx.x);
    if (c >= C) return;

    const uint64_t io_va = (kind == 0u) ? args.q_io_va : ((kind == 1u) ? args.k_io_va : args.v_io_va);
    const uint64_t w_va = (kind == 0u) ? args.q_w_va : ((kind == 1u) ? args.k_w_va : args.v_w_va);
    const uint64_t st_va = (kind == 0u) ? args.q_state_vas[seq_i] : ((kind == 1u) ? args.k_state_vas[seq_i] : args.v_state_vas[seq_i]);

    G_PTR(uint16_t) qkv = reinterpret_cast<G_PTR(uint16_t)>(io_va);
    G_CPTR(uint16_t) cw = reinterpret_cast<G_CPTR(uint16_t)>(w_va) + static_cast<uint64_t>(c) * 4u;
    G_PTR(uint16_t) st = reinterpret_cast<G_PTR(uint16_t)>(st_va) + static_cast<uint64_t>(c) * 3u;

    const float w0 = hix2_h_bits2f(cw[0]);
    const float w1 = hix2_h_bits2f(cw[1]);
    const float w2 = hix2_h_bits2f(cw[2]);
    const float w3 = hix2_h_bits2f(cw[3]);

    uint16_t h0 = st[0], h1 = st[1], h2 = st[2];
    const uint32_t tok0 = args.tok_offs[seq_i];
    const uint32_t m_seq = args.seq_ms[seq_i];
    if (args.banked_mode != 0u) {
        const uint64_t st1_va = (kind == 0u)
            ? args.q_state1_vas[seq_i]
            : ((kind == 1u) ? args.k_state1_vas[seq_i] : args.v_state1_vas[seq_i]);
        const uint64_t st2_va = (kind == 0u)
            ? args.q_state2_vas[seq_i]
            : ((kind == 1u) ? args.k_state2_vas[seq_i] : args.v_state2_vas[seq_i]);
        const uint64_t st3_va = (kind == 0u)
            ? args.q_state3_vas[seq_i]
            : ((kind == 1u) ? args.k_state3_vas[seq_i] : args.v_state3_vas[seq_i]);
        const uint32_t banked_m = (m_seq <= 4u) ? m_seq : 4u;
        for (uint32_t t = 0u; t < banked_m; ++t) {
            const uint64_t idx = static_cast<uint64_t>(tok0 + t) * C + c;
            qkv[idx] = m5_gdp_conv4_step(w0, w1, w2, w3, h0, h1, h2, qkv[idx]);
            if (args.update_state != 0u) {
                const uint64_t raw_dst = (t == 0u) ? st_va : ((t == 1u) ? st1_va : ((t == 2u) ? st2_va : st3_va));
                const uint64_t dst_va = (raw_dst != 0ull) ? raw_dst : st_va;
                G_PTR(uint16_t) dst = reinterpret_cast<G_PTR(uint16_t)>(dst_va) + static_cast<uint64_t>(c) * 3u;
                dst[0] = h0; dst[1] = h1; dst[2] = h2;
            }
        }
        return;
    }
    for (uint32_t t = 0u; t < m_seq; ++t) {
        const uint64_t idx = static_cast<uint64_t>(tok0 + t) * C + c;
        qkv[idx] = m5_gdp_conv4_step(w0, w1, w2, w3, h0, h1, h2, qkv[idx]);
    }
    if (args.update_state != 0u) {
        st[0] = h0; st[1] = h1; st[2] = h2;
    }
}

// Parallel split-dv, register-resident, batched GDP step (outputs y_raw for gdp_norm_gate)
// Grid: (num_heads, 16, n_seqs), Block: (128) -> 4 waves/CTA, 1 Wave32 per dv row (64 dv rows = 16 * 4)
extern "C" __global__ __launch_bounds__(128)
void hix2_mistral5_gdp_step_split_f32(Hix2Mistral5GdpStepSplitArgs args) {
    const uint32_t hv = static_cast<uint32_t>(blockIdx.x);
    const uint32_t tid = static_cast<uint32_t>(threadIdx.x);
    const uint32_t wave = tid >> 5;
    const uint32_t lane = tid & 31u;
    const uint32_t dv = static_cast<uint32_t>(blockIdx.y) * 4u + wave;
    const uint32_t seq_i = static_cast<uint32_t>(blockIdx.z);
    if (hv >= args.num_heads || dv >= 64u || seq_i >= args.n_seqs || seq_i >= 8u) return;

    const uint64_t head_state_elems = 64ull * 128ull;
    const uint64_t row_off = static_cast<uint64_t>(hv) * head_state_elems +
                             static_cast<uint64_t>(dv) * 128ull +
                             static_cast<uint64_t>(lane) * 4ull;
    G_CPTR(float4) st_src = reinterpret_cast<G_CPTR(float4)>(args.state_src_vas[seq_i] + row_off * 4ull);
    float4 sv = *st_src;

    G_CPTR(uint16_t) q_p = reinterpret_cast<G_CPTR(uint16_t)>(args.q_va);
    G_CPTR(uint16_t) k_p = reinterpret_cast<G_CPTR(uint16_t)>(args.k_va);
    G_CPTR(uint16_t) v_p = reinterpret_cast<G_CPTR(uint16_t)>(args.v_va);
    G_CPTR(uint16_t) a_p = reinterpret_cast<G_CPTR(uint16_t)>(args.a_va);
    G_CPTR(uint16_t) b_p = reinterpret_cast<G_CPTR(uint16_t)>(args.b_va);
    G_PTR(float) y_raw_p = reinterpret_cast<G_PTR(float)>(args.y_raw_va);

    const float exp_a = expf(reinterpret_cast<G_CPTR(float)>(args.a_log_va)[hv]);
    const float dt_b = reinterpret_cast<G_CPTR(float)>(args.dt_bias_va)[hv];
    const uint32_t tok0 = args.tok_offs[seq_i];
    const uint32_t m_seq = args.seq_ms[seq_i];

    for (uint32_t t = 0u; t < m_seq; ++t) {
        const uint64_t gt = static_cast<uint64_t>(tok0 + t);
        const float a_raw = hix2_h_bits2f(a_p[gt * args.num_heads + hv]);
        const float decay_t = expf(-exp_a * m5_softplus_f32(a_raw + dt_b));

        #pragma unroll 1
        for (uint32_t hh = 0u; hh < 3u; ++hh) {
            const uint64_t k_off = ((gt * args.num_heads + hv) * 3ull + hh) * 128ull + static_cast<uint64_t>(lane) * 4ull;
            const uint2 kv2 = *reinterpret_cast<G_CPTR(uint2)>(k_p + k_off);
            float kf0, kf1, kf2, kf3;
            hix2_unpack_h2_word(kv2.x, kf0, kf1);
            hix2_unpack_h2_word(kv2.y, kf2, kf3);
            const float k_sq = hix2_wave_sum_f32(kf0 * kf0 + kf1 * kf1 + kf2 * kf2 + kf3 * kf3);
            const float k_inv = rsqrtf(k_sq + args.l2_eps);
            const float kn0 = kf0 * k_inv;
            const float kn1 = kf1 * k_inv;
            const float kn2 = kf2 * k_inv;
            const float kn3 = kf3 * k_inv;

            const float dsum = hix2_wave_sum_f32(sv.x * kn0 + sv.y * kn1 + sv.z * kn2 + sv.w * kn3);
            const float beta = m5_sigmoid_f32(hix2_h_bits2f(b_p[(gt * args.num_heads + hv) * 3ull + hh]));
            const float decay = (hh == 0u) ? decay_t : 1.0f;
            const uint64_t v_idx = ((gt * args.num_heads + hv) * 3ull + hh) * 64ull + dv;
            const float vf = hix2_h_bits2f(v_p[v_idx]);
            const float scale = beta * (vf - decay * dsum);
            sv.x = decay * sv.x + kn0 * scale;
            sv.y = decay * sv.y + kn1 * scale;
            sv.z = decay * sv.z + kn2 * scale;
            sv.w = decay * sv.w + kn3 * scale;
        }

        const uint64_t q_off = (gt * args.num_heads + hv) * 128ull + static_cast<uint64_t>(lane) * 4ull;
        const uint2 qv2 = *reinterpret_cast<G_CPTR(uint2)>(q_p + q_off);
        float qf0, qf1, qf2, qf3;
        hix2_unpack_h2_word(qv2.x, qf0, qf1);
        hix2_unpack_h2_word(qv2.y, qf2, qf3);
        const float q_sq = hix2_wave_sum_f32(qf0 * qf0 + qf1 * qf1 + qf2 * qf2 + qf3 * qf3);
        const float q_inv = rsqrtf(q_sq + args.l2_eps) * args.q_scale;
        const float ysum = hix2_wave_sum_f32(
            sv.x * (qf0 * q_inv) + sv.y * (qf1 * q_inv) + sv.z * (qf2 * q_inv) + sv.w * (qf3 * q_inv));
        if (lane == 0u) {
            y_raw_p[(gt * args.num_heads + hv) * 64ull + dv] = ysum;
        }

        if (args.banked_mode == 1u) {
            if (t < 16u && args.state_dst_vas[t] != 0ull) {
                *reinterpret_cast<G_PTR(float4)>(args.state_dst_vas[t] + row_off * 4ull) = sv;
            }
        } else if (args.banked_mode == 2u) {
            const uint32_t dst_idx = tok0 + t;
            if (dst_idx < 16u && args.state_dst_vas[dst_idx] != 0ull) {
                *reinterpret_cast<G_PTR(float4)>(args.state_dst_vas[dst_idx] + row_off * 4ull) = sv;
            }
        }
    }

    if (args.banked_mode == 0u && args.update_state != 0u) {
        *reinterpret_cast<G_PTR(float4)>(args.state_dst_vas[seq_i * 2u] + row_off * 4ull) = sv;
    }
}

// 4-head shared-KV Wave32 DSA MQA Decode SplitK (hd=256, 8 dims/lane, zero barriers in K loop)
// Grid: (ceil(n_q_heads / 4), num_splits, m_tokens), Block: (32)
template <bool INT8_KV>
__device__ __forceinline__ void m5_dsa_mqa_decode_4h_impl(Hix2Mistral5DsaMqaDecodeArgs args) {
    const uint32_t qh_base = static_cast<uint32_t>(blockIdx.x) * 4u;
    const uint32_t sp = static_cast<uint32_t>(blockIdx.y);
    const uint32_t m = static_cast<uint32_t>(blockIdx.z);
    if (qh_base >= args.n_q_heads || sp >= args.num_splits || m >= args.m_tokens || args.head_dim != 256u) return;

    const uint32_t lane = static_cast<uint32_t>(threadIdx.x) & 31u;
    const uint32_t n_qh_loc = (args.n_q_heads - qh_base < 4u) ? (args.n_q_heads - qh_base) : 4u;

    const uint32_t cur_pos = (args.pos_ptr_va != 0ull) ? *reinterpret_cast<G_CPTR(uint32_t)>(args.pos_ptr_va) : args.pos_imm;
    const uint32_t n_valid = cur_pos + 1u + m;
    const bool use_topk = (args.topk_ids_va != 0ull && n_valid > args.topk);
    const uint32_t eff_len = use_topk ? args.topk : n_valid;

    const uint32_t chunk = (eff_len + args.num_splits - 1u) / args.num_splits;
    const uint32_t k0 = sp * chunk;
    const uint32_t k1 = (k0 + chunk < eff_len) ? (k0 + chunk) : eff_len;

    G_PTR(float) lse_out = reinterpret_cast<G_PTR(float)>(args.lse_va);
    if (k0 >= k1) {
        #pragma unroll
        for (uint32_t hi = 0u; hi < 4u; ++hi) {
            if (hi < n_qh_loc) {
                const uint64_t lse_idx = (static_cast<uint64_t>(m) * args.n_q_heads + qh_base + hi) * args.num_splits + sp;
                if (lane == 0u) lse_out[lse_idx] = -1.0e30f;
                G_PTR(float) p_out = reinterpret_cast<G_PTR(float)>(args.partial_va) + lse_idx * 256u + lane * 8u;
                *reinterpret_cast<G_PTR(float4)>(p_out + 0u) = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
                *reinterpret_cast<G_PTR(float4)>(p_out + 4u) = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
            }
        }
        return;
    }

    __shared__ uint32_t s_q[4][4][32];
    #pragma unroll
    for (uint32_t hi = 0u; hi < 4u; ++hi) {
        if (hi < n_qh_loc) {
            const uint4 q4 = reinterpret_cast<G_CPTR(uint4)>(
                args.q_va + (static_cast<uint64_t>(m) * args.n_q_heads + qh_base + hi) * 512ull)[lane];
            s_q[hi][0][lane] = q4.x;
            s_q[hi][1][lane] = q4.y;
            s_q[hi][2][lane] = q4.z;
            s_q[hi][3][lane] = q4.w;
        }
    }

    G_CPTR(int32_t) tk_ids = use_topk
        ? (reinterpret_cast<G_CPTR(int32_t)>(args.topk_ids_va) + static_cast<uint64_t>(m) * args.topk)
        : nullptr;

    float max_l[4] = { -1.0e30f, -1.0e30f, -1.0e30f, -1.0e30f };
    float sum_exp[4] = { 0.0f, 0.0f, 0.0f, 0.0f };
    float acc[4][8] = {};
    const uint32_t grp = lane >> 2;

    for (uint32_t idx = k0; idx < k1; ++idx) {
        const int32_t kp = use_topk ? tk_ids[idx] : static_cast<int32_t>(idx);
        if (kp < 0 || static_cast<uint32_t>(kp) >= n_valid) continue;

        uint32_t blk, off;
        m5_kv_blk_pos(args.block_table_va, static_cast<uint32_t>(kp), blk, off);
        uint64_t k_blk_va = 0ull;
        uint64_t v_blk_va = 0ull;
        m5_kv_read_blk_addrs<INT8_KV>(args.k_cache_va, args.v_cache_va, args.host_kv_va, args.res_va, 256u, blk, k_blk_va, v_blk_va);

        float dot[4] = { 0.0f, 0.0f, 0.0f, 0.0f };
        if (!INT8_KV) {
            const uint4 k4 = reinterpret_cast<G_CPTR(uint4)>(
                k_blk_va + static_cast<uint64_t>(off) * 512ull)[lane];
            #pragma unroll
            for (uint32_t hi = 0u; hi < 4u; ++hi) {
                if (hi < n_qh_loc) {
                    float d = hix2_dot2_u32(k4.x, s_q[hi][0][lane], 0.0f);
                    d = hix2_dot2_u32(k4.y, s_q[hi][1][lane], d);
                    d = hix2_dot2_u32(k4.z, s_q[hi][2][lane], d);
                    dot[hi] = hix2_dot2_u32(k4.w, s_q[hi][3][lane], d);
                }
            }
        } else {
            const uint2 kw2 = reinterpret_cast<G_CPTR(uint2)>(
                k_blk_va + static_cast<uint64_t>(off) * 256ull)[lane];
            const float k_sc = hix2_h_bits2f(reinterpret_cast<G_CPTR(uint16_t)>(
                k_blk_va + 4096ull)[static_cast<uint64_t>(off) * 8u + grp]);
            float kf[8];
            kf[0] = static_cast<float>(static_cast<int8_t>(kw2.x & 0xFFu));
            kf[1] = static_cast<float>(static_cast<int8_t>((kw2.x >> 8) & 0xFFu));
            kf[2] = static_cast<float>(static_cast<int8_t>((kw2.x >> 16) & 0xFFu));
            kf[3] = static_cast<float>(static_cast<int8_t>(kw2.x >> 24));
            kf[4] = static_cast<float>(static_cast<int8_t>(kw2.y & 0xFFu));
            kf[5] = static_cast<float>(static_cast<int8_t>((kw2.y >> 8) & 0xFFu));
            kf[6] = static_cast<float>(static_cast<int8_t>((kw2.y >> 16) & 0xFFu));
            kf[7] = static_cast<float>(static_cast<int8_t>(kw2.y >> 24));
            #pragma unroll
            for (uint32_t hi = 0u; hi < 4u; ++hi) {
                if (hi < n_qh_loc) {
                    float qf[8];
                    hix2_unpack_h2_word(s_q[hi][0][lane], qf[0], qf[1]);
                    hix2_unpack_h2_word(s_q[hi][1][lane], qf[2], qf[3]);
                    hix2_unpack_h2_word(s_q[hi][2][lane], qf[4], qf[5]);
                    hix2_unpack_h2_word(s_q[hi][3][lane], qf[6], qf[7]);
                    float d = 0.0f;
                    #pragma unroll
                    for (int i = 0; i < 8; ++i) d += qf[i] * kf[i];
                    dot[hi] = d * k_sc;
                }
            }
        }

        hix2_wave_sum4_f32(dot[0], dot[1], dot[2], dot[3]);

        float w[4] = { 0.0f, 0.0f, 0.0f, 0.0f };
        float rescale[4] = { 0.0f, 0.0f, 0.0f, 0.0f };
        #pragma unroll
        for (uint32_t hi = 0u; hi < 4u; ++hi) {
            if (hi < n_qh_loc) {
                const float sc = dot[hi] * args.scale;
                const float nm = (sc > max_l[hi]) ? sc : max_l[hi];
                const float rs = (max_l[hi] > -1.0e20f) ? expf(max_l[hi] - nm) : 0.0f;
                const float wt = expf(sc - nm);
                sum_exp[hi] = sum_exp[hi] * rs + wt;
                max_l[hi] = nm;
                rescale[hi] = rs;
                w[hi] = wt;
            }
        }

        if (!INT8_KV) {
            const uint4 v4 = reinterpret_cast<G_CPTR(uint4)>(
                v_blk_va + static_cast<uint64_t>(off) * 512ull)[lane];
            float vf[8];
            hix2_unpack_h2_word(v4.x, vf[0], vf[1]);
            hix2_unpack_h2_word(v4.y, vf[2], vf[3]);
            hix2_unpack_h2_word(v4.z, vf[4], vf[5]);
            hix2_unpack_h2_word(v4.w, vf[6], vf[7]);
            #pragma unroll
            for (uint32_t hi = 0u; hi < 4u; ++hi) {
                if (hi < n_qh_loc) {
                    const float rs = rescale[hi];
                    const float wt = w[hi];
                    #pragma unroll
                    for (int i = 0; i < 8; ++i) acc[hi][i] = acc[hi][i] * rs + wt * vf[i];
                }
            }
        } else {
            const uint2 vw2 = reinterpret_cast<G_CPTR(uint2)>(
                v_blk_va + static_cast<uint64_t>(off) * 256ull)[lane];
            const float v_sc = hix2_h_bits2f(reinterpret_cast<G_CPTR(uint16_t)>(
                v_blk_va + 4096ull)[static_cast<uint64_t>(off) * 8u + grp]);
            float vf[8];
            vf[0] = static_cast<float>(static_cast<int8_t>(vw2.x & 0xFFu));
            vf[1] = static_cast<float>(static_cast<int8_t>((vw2.x >> 8) & 0xFFu));
            vf[2] = static_cast<float>(static_cast<int8_t>((vw2.x >> 16) & 0xFFu));
            vf[3] = static_cast<float>(static_cast<int8_t>(vw2.x >> 24));
            vf[4] = static_cast<float>(static_cast<int8_t>(vw2.y & 0xFFu));
            vf[5] = static_cast<float>(static_cast<int8_t>((vw2.y >> 8) & 0xFFu));
            vf[6] = static_cast<float>(static_cast<int8_t>((vw2.y >> 16) & 0xFFu));
            vf[7] = static_cast<float>(static_cast<int8_t>(vw2.y >> 24));
            #pragma unroll
            for (uint32_t hi = 0u; hi < 4u; ++hi) {
                if (hi < n_qh_loc) {
                    const float rs = rescale[hi];
                    const float wv = w[hi] * v_sc;
                    #pragma unroll
                    for (int i = 0; i < 8; ++i) acc[hi][i] = acc[hi][i] * rs + wv * vf[i];
                }
            }
        }
    }

    #pragma unroll
    for (uint32_t hi = 0u; hi < 4u; ++hi) {
        if (hi < n_qh_loc) {
            const uint64_t lse_idx = (static_cast<uint64_t>(m) * args.n_q_heads + qh_base + hi) * args.num_splits + sp;
            const float inv_s = (sum_exp[hi] > 0.0f) ? (1.0f / sum_exp[hi]) : 0.0f;
            G_PTR(float) p_out = reinterpret_cast<G_PTR(float)>(args.partial_va) + lse_idx * 256u + lane * 8u;
            *reinterpret_cast<G_PTR(float4)>(p_out + 0u) = make_float4(
                acc[hi][0] * inv_s, acc[hi][1] * inv_s, acc[hi][2] * inv_s, acc[hi][3] * inv_s);
            *reinterpret_cast<G_PTR(float4)>(p_out + 4u) = make_float4(
                acc[hi][4] * inv_s, acc[hi][5] * inv_s, acc[hi][6] * inv_s, acc[hi][7] * inv_s);
            if (lane == 0u) {
                lse_out[lse_idx] = (sum_exp[hi] > 0.0f) ? (max_l[hi] + logf(sum_exp[hi])) : -1.0e30f;
            }
        }
    }
}

extern "C" __global__ __launch_bounds__(32)
void hix2_mistral5_dsa_mqa_decode_4h_f16(Hix2Mistral5DsaMqaDecodeArgs args) {
    m5_dsa_mqa_decode_4h_impl<false>(args);
}

extern "C" __global__ __launch_bounds__(32)
void hix2_mistral5_dsa_mqa_decode_4h_i8(Hix2Mistral5DsaMqaDecodeArgs args) {
    m5_dsa_mqa_decode_4h_impl<true>(args);
}
