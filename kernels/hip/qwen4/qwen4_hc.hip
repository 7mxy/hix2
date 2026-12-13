#include "hix2_abi.h"
#include "hix2_hi2_v5.h"
#include "hix2_dense_gemm.h"

extern "C" __global__ __launch_bounds__(256)
void hix2_qwen4_hc_expand_f16(Hix2Qwen4HcExpandArgs args) {
    const uint32_t t = static_cast<uint32_t>(blockIdx.x);
    const uint32_t c = static_cast<uint32_t>(blockIdx.y);
    if (t >= args.m_tokens || c >= args.hc_count) return;

    const uint32_t tid = static_cast<uint32_t>(threadIdx.x);
    const uint32_t H = args.hidden_size;
    if ((H & 7u) == 0u && ((args.x_va | args.out_va) & 15ull) == 0ull) {
        const uint32_t nv4 = H >> 3;
        G_CPTR(uint4) src4 = reinterpret_cast<G_CPTR(uint4)>(
            reinterpret_cast<G_CPTR(uint16_t)>(args.x_va) + static_cast<uint64_t>(t) * H);
        G_PTR(uint4) dst4 = reinterpret_cast<G_PTR(uint4)>(
            reinterpret_cast<G_PTR(uint16_t)>(args.out_va) + (static_cast<uint64_t>(t) * args.hc_count + c) * H);
        for (uint32_t i = tid; i < nv4; i += 256u) {
            dst4[i] = src4[i];
        }
        return;
    }
    G_CPTR(uint16_t) src = reinterpret_cast<G_CPTR(uint16_t)>(args.x_va) + static_cast<uint64_t>(t) * H;
    G_PTR(uint16_t) dst = reinterpret_cast<G_PTR(uint16_t)>(args.out_va) +
                          (static_cast<uint64_t>(t) * args.hc_count + c) * H;
    for (uint32_t i = tid; i < H; i += 256u) {
        dst[i] = src[i];
    }
}

extern "C" __global__ __launch_bounds__(256)
void hix2_qwen4_hc_norm_f16(Hix2Qwen4HcNormArgs args) {
    __shared__ float lds_red[8];
    const uint32_t t = static_cast<uint32_t>(blockIdx.x);
    const uint32_t c = static_cast<uint32_t>(blockIdx.y);
    if (t >= args.m_tokens || c >= args.hc_count) return;

    const uint32_t tid = static_cast<uint32_t>(threadIdx.x);
    const uint32_t H = args.hidden_size;
    const uint64_t stream_off = (static_cast<uint64_t>(t) * args.hc_count + c) * H;
    const uint64_t w_off = static_cast<uint64_t>(c) * H;

    G_CPTR(uint16_t) x = reinterpret_cast<G_CPTR(uint16_t)>(args.x_va) + stream_off;
    G_CPTR(uint16_t) w = reinterpret_cast<G_CPTR(uint16_t)>(args.weight_va) + w_off;
    G_PTR(uint16_t) out = reinterpret_cast<G_PTR(uint16_t)>(args.out_va) + stream_off;

    if ((H & 7u) == 0u && ((args.x_va | args.weight_va | args.out_va) & 15ull) == 0ull) {
        const uint32_t nv4 = H >> 3;
        if (nv4 <= 512u) {
            uint32_t xbw[2][4];
            float sq = 0.0f;
            #pragma unroll
            for (int p = 0; p < 2; ++p) {
                const uint32_t idx = tid + static_cast<uint32_t>(p) * 256u;
                if (idx < nv4) {
                    const uint4 x4 = reinterpret_cast<G_CPTR(uint4)>(x)[idx];
                    xbw[p][0] = x4.x;
                    xbw[p][1] = x4.y;
                    xbw[p][2] = x4.z;
                    xbw[p][3] = x4.w;
                    #pragma unroll
                    for (int k = 0; k < 4; ++k) {
                        float f0, f1;
                        hix2_unpack_h2_word(xbw[p][k], f0, f1);
                        sq += f0 * f0 + f1 * f1;
                    }
                }
            }
            const float inv_rms = rsqrtf(hix2_block_sum_256_f32(sq, lds_red) / static_cast<float>(H) + args.eps);
            #pragma unroll
            for (int p = 0; p < 2; ++p) {
                const uint32_t idx = tid + static_cast<uint32_t>(p) * 256u;
                if (idx < nv4) {
                    const uint4 w4 = reinterpret_cast<G_CPTR(uint4)>(w)[idx];
                    const uint32_t ww[4] = { w4.x, w4.y, w4.z, w4.w };
                    uint32_t ow[4];
                    #pragma unroll
                    for (int k = 0; k < 4; ++k) {
                        float x0, x1, w0, w1;
                        hix2_unpack_h2_word(xbw[p][k], x0, x1);
                        hix2_unpack_h2_word(ww[k], w0, w1);
                        ow[k] = hix2_pack_h2_bits(
                            (x0 * inv_rms) * (1.0f + w0),
                            (x1 * inv_rms) * (1.0f + w1));
                    }
                    reinterpret_cast<G_PTR(uint4)>(out)[idx] = make_uint4(ow[0], ow[1], ow[2], ow[3]);
                }
            }
            return;
        }
        float sq = 0.0f;
        for (uint32_t idx = tid; idx < nv4; idx += 256u) {
            const uint4 x4 = reinterpret_cast<G_CPTR(uint4)>(x)[idx];
            const uint32_t words[4] = { x4.x, x4.y, x4.z, x4.w };
            #pragma unroll
            for (int k = 0; k < 4; ++k) {
                float f0, f1;
                hix2_unpack_h2_word(words[k], f0, f1);
                sq += f0 * f0 + f1 * f1;
            }
        }
        const float inv_rms = rsqrtf(hix2_block_sum_256_f32(sq, lds_red) / static_cast<float>(H) + args.eps);
        for (uint32_t idx = tid; idx < nv4; idx += 256u) {
            const uint4 x4 = reinterpret_cast<G_CPTR(uint4)>(x)[idx];
            const uint4 w4 = reinterpret_cast<G_CPTR(uint4)>(w)[idx];
            const uint32_t xw[4] = { x4.x, x4.y, x4.z, x4.w };
            const uint32_t ww[4] = { w4.x, w4.y, w4.z, w4.w };
            uint32_t ow[4];
            #pragma unroll
            for (int k = 0; k < 4; ++k) {
                float x0, x1, w0, w1;
                hix2_unpack_h2_word(xw[k], x0, x1);
                hix2_unpack_h2_word(ww[k], w0, w1);
                ow[k] = hix2_pack_h2_bits(
                    (x0 * inv_rms) * (1.0f + w0),
                    (x1 * inv_rms) * (1.0f + w1));
            }
            reinterpret_cast<G_PTR(uint4)>(out)[idx] = make_uint4(ow[0], ow[1], ow[2], ow[3]);
        }
        return;
    }

    float sq = 0.0f;
    for (uint32_t i = tid; i < H; i += 256u) {
        const float v = hix2_h_bits2f(x[i]);
        sq += v * v;
    }
    const float inv_rms = rsqrtf(hix2_block_sum_256_f32(sq, lds_red) / static_cast<float>(H) + args.eps);

    for (uint32_t i = tid; i < H; i += 256u) {
        const float v = hix2_h_bits2f(x[i]);
        const float gw = 1.0f + hix2_h_bits2f(w[i]);
        out[i] = hix2_f2h_bits((v * inv_rms) * gw);
    }
}

__device__ __forceinline__ float qwen4_hc_silu_f32(float v) {
    return v / (1.0f + hw_exp2_f32(-v * HIX2_LOG2E));
}

__device__ __forceinline__ uint32_t qwen4_hc_silu_div_h2(uint32_t word, float inv_scale) {
    float v0, v1;
    hix2_unpack_h2_word(word, v0, v1);
    const float s0 = qwen4_hc_silu_f32(v0 * inv_scale);
    __builtin_amdgcn_sched_barrier(0);
    const float s1 = qwen4_hc_silu_f32(v1 * inv_scale);
    return hix2_pack_h2_bits(s0, s1);
}

extern "C" __global__ __launch_bounds__(256)
void hix2_qwen4_hc_silu_div_f16(Hix2Qwen4HcSiluDivArgs args) {
    const uint32_t tid = static_cast<uint32_t>(threadIdx.x);
    const uint32_t D = args.dim;
    const float inv_sc = args.inv_scale;
    if (args.pad == 1u && (D & 7u) == 0u && (args.x_io_va & 15ull) == 0ull) {
        const uint64_t nv4 = (static_cast<uint64_t>(args.m_tokens) * D) >> 3;
        const uint64_t gid = static_cast<uint64_t>(blockIdx.x) * 256ull + tid;
        if (gid < nv4) {
            G_PTR(uint4) x4_io = reinterpret_cast<G_PTR(uint4)>(args.x_io_va);
            uint4 xv = x4_io[gid];
            xv.x = qwen4_hc_silu_div_h2(xv.x, inv_sc);
            xv.y = qwen4_hc_silu_div_h2(xv.y, inv_sc);
            xv.z = qwen4_hc_silu_div_h2(xv.z, inv_sc);
            xv.w = qwen4_hc_silu_div_h2(xv.w, inv_sc);
            x4_io[gid] = xv;
        }
        return;
    }

    const uint32_t t = static_cast<uint32_t>(blockIdx.x);
    if (t >= args.m_tokens) return;

    G_PTR(uint16_t) x_io = reinterpret_cast<G_PTR(uint16_t)>(args.x_io_va) + static_cast<uint64_t>(t) * D;
    if ((D & 7u) == 0u && (args.x_io_va & 15ull) == 0ull) {
        G_PTR(uint4) x4_io = reinterpret_cast<G_PTR(uint4)>(x_io);
        const uint32_t nv4 = D >> 3;
        #pragma unroll 1
        for (uint32_t i = tid; i < nv4; i += 256u) {
            uint4 xv = x4_io[i];
            xv.x = qwen4_hc_silu_div_h2(xv.x, inv_sc);
            __builtin_amdgcn_sched_barrier(0);
            xv.y = qwen4_hc_silu_div_h2(xv.y, inv_sc);
            __builtin_amdgcn_sched_barrier(0);
            xv.z = qwen4_hc_silu_div_h2(xv.z, inv_sc);
            __builtin_amdgcn_sched_barrier(0);
            xv.w = qwen4_hc_silu_div_h2(xv.w, inv_sc);
            x4_io[i] = xv;
        }
        return;
    }
    #pragma unroll 1
    for (uint32_t i = tid; i < D; i += 256u) {
        const float v = hix2_h_bits2f(x_io[i]) * inv_sc;
        x_io[i] = hix2_f2h_bits(qwen4_hc_silu_f32(v));
    }
}

extern "C" __global__ __launch_bounds__(256)
void hix2_qwen4_hc_gate_mix_f16(Hix2Qwen4HcGateMixArgs args) {
    const uint32_t t = static_cast<uint32_t>(blockIdx.x);
    if (t >= args.m_tokens) return;

    const uint32_t tid = static_cast<uint32_t>(threadIdx.x);
    const uint32_t H = args.hidden_size;
    const uint32_t HC = args.hc_count;
    const uint32_t s_stride = (args.s_hat_h_stride != 0u) ? args.s_hat_h_stride : H;

    const bool can_v2 = ((H & 3u) == 0u) && ((s_stride & 3u) == 0u) &&
                        ((args.s_hat_va & 7ull) == 0ull) &&
                        ((args.g_logits_va & 7ull) == 0ull) &&
                        ((args.out_va & 7ull) == 0ull);
    if (can_v2) {
        const uint32_t n_v2 = H >> 2;
        const uint32_t s_stride_v2 = s_stride >> 2;
        const uint32_t v2_idx = static_cast<uint32_t>(blockIdx.y) * 256u + tid;
        if (v2_idx >= n_v2) return;

        G_CPTR(uint2) s_hat2 = reinterpret_cast<G_CPTR(uint2)>(args.s_hat_va) + static_cast<uint64_t>(t) * HC * s_stride_v2 + v2_idx;
        G_CPTR(uint2) g_log2 = reinterpret_cast<G_CPTR(uint2)>(args.g_logits_va) + static_cast<uint64_t>(t) * HC * n_v2 + v2_idx;
        G_PTR(uint2) out2 = reinterpret_cast<G_PTR(uint2)>(args.out_va) + static_cast<uint64_t>(t) * n_v2 + v2_idx;

        float acc0 = 0.f, acc1 = 0.f, acc2 = 0.f, acc3 = 0.f;
        #pragma nounroll
        for (uint32_t c = 0u; c < HC; ++c) {
            const uint2 gv = g_log2[static_cast<uint64_t>(c) * n_v2];
            const uint2 sv = s_hat2[static_cast<uint64_t>(c) * s_stride_v2];
            const float gl0 = hix2_h_bits2f(static_cast<uint16_t>(gv.x & 0xFFFFu));
            const float gl1 = hix2_h_bits2f(static_cast<uint16_t>(gv.x >> 16));
            const float gl2 = hix2_h_bits2f(static_cast<uint16_t>(gv.y & 0xFFFFu));
            const float gl3 = hix2_h_bits2f(static_cast<uint16_t>(gv.y >> 16));
            const float sig0 = 1.0f / (1.0f + hw_exp2_f32(-gl0 * HIX2_LOG2E));
            const float sig1 = 1.0f / (1.0f + hw_exp2_f32(-gl1 * HIX2_LOG2E));
            const float sig2 = 1.0f / (1.0f + hw_exp2_f32(-gl2 * HIX2_LOG2E));
            const float sig3 = 1.0f / (1.0f + hw_exp2_f32(-gl3 * HIX2_LOG2E));
            acc0 += sig0 * hix2_h_bits2f(static_cast<uint16_t>(sv.x & 0xFFFFu));
            acc1 += sig1 * hix2_h_bits2f(static_cast<uint16_t>(sv.x >> 16));
            acc2 += sig2 * hix2_h_bits2f(static_cast<uint16_t>(sv.y & 0xFFFFu));
            acc3 += sig3 * hix2_h_bits2f(static_cast<uint16_t>(sv.y >> 16));
        }
        const uint32_t w0 = static_cast<uint32_t>(hix2_f2h_bits(acc0 * args.inv_hc)) |
                            (static_cast<uint32_t>(hix2_f2h_bits(acc1 * args.inv_hc)) << 16);
        const uint32_t w1 = static_cast<uint32_t>(hix2_f2h_bits(acc2 * args.inv_hc)) |
                            (static_cast<uint32_t>(hix2_f2h_bits(acc3 * args.inv_hc)) << 16);
        *out2 = make_uint2(w0, w1);
        return;
    }

    const uint32_t i_base = (static_cast<uint32_t>(blockIdx.y) * 256u + tid) * 4u;
    for (uint32_t k = 0u; k < 4u; ++k) {
        const uint32_t i = i_base + k;
        if (i >= H) break;
        G_CPTR(uint16_t) s_hat = reinterpret_cast<G_CPTR(uint16_t)>(args.s_hat_va) + static_cast<uint64_t>(t) * HC * s_stride + i;
        G_CPTR(uint16_t) g_log = reinterpret_cast<G_CPTR(uint16_t)>(args.g_logits_va) + static_cast<uint64_t>(t) * HC * H + i;
        G_PTR(uint16_t) out = reinterpret_cast<G_PTR(uint16_t)>(args.out_va) + static_cast<uint64_t>(t) * H + i;

        float acc = 0.0f;
        #pragma nounroll
        for (uint32_t c = 0u; c < HC; ++c) {
            const float gl = hix2_h_bits2f(g_log[static_cast<uint64_t>(c) * H]);
            const float sig = 1.0f / (1.0f + hw_exp2_f32(-gl * HIX2_LOG2E));
            acc += sig * hix2_h_bits2f(s_hat[static_cast<uint64_t>(c) * s_stride]);
        }
        *out = hix2_f2h_bits(acc * args.inv_hc);
    }
}

extern "C" __global__ __launch_bounds__(256)
void hix2_qwen4_hc_combine_f16(Hix2Qwen4HcCombineArgs args) {
    const uint32_t t = static_cast<uint32_t>(blockIdx.x);
    const uint32_t c = static_cast<uint32_t>(blockIdx.y);
    if (t >= args.m_tokens || c >= args.hc_count) return;

    const uint32_t tid = static_cast<uint32_t>(threadIdx.x);
    const uint32_t H = args.hidden_size;
    const uint32_t HC = args.hc_count;

    G_CPTR(uint16_t) inj = reinterpret_cast<G_CPTR(uint16_t)>(args.inj_logits_va) + static_cast<uint64_t>(t) * HC + c;
    const float inj_v = hix2_h_bits2f(*inj) * args.inv_hc;
    constexpr float kLog2E = 1.4426950408889634f;
    const float alpha = 2.0f / (1.0f + hw_exp2_f32(-inj_v * kLog2E));

    G_PTR(uint16_t) s_io = reinterpret_cast<G_PTR(uint16_t)>(args.s_io_va) +
                           (static_cast<uint64_t>(t) * HC + c) * H;
    G_CPTR(uint16_t) sub = reinterpret_cast<G_CPTR(uint16_t)>(args.sublayer_out_va) + static_cast<uint64_t>(t) * H;

    if ((H & 7u) == 0u && ((args.s_io_va | args.sublayer_out_va) & 15ull) == 0ull) {
        G_PTR(uint4) s4_io = reinterpret_cast<G_PTR(uint4)>(s_io);
        G_CPTR(uint4) sub4 = reinterpret_cast<G_CPTR(uint4)>(sub);
        const uint32_t nv4 = H >> 3;
        for (uint32_t i = tid; i < nv4; i += 256u) {
            const uint4 sv = s4_io[i];
            const uint4 av = sub4[i];
            const uint32_t sw[4] = { sv.x, sv.y, sv.z, sv.w };
            const uint32_t aw[4] = { av.x, av.y, av.z, av.w };
            uint32_t ow[4];
            #pragma unroll
            for (int k = 0; k < 4; ++k) {
                float c0, c1, a0, a1;
                hix2_unpack_h2_word(sw[k], c0, c1);
                hix2_unpack_h2_word(aw[k], a0, a1);
                ow[k] = hix2_pack_h2_bits(c0 + alpha * a0, c1 + alpha * a1);
            }
            s4_io[i] = make_uint4(ow[0], ow[1], ow[2], ow[3]);
        }
        return;
    }

    for (uint32_t i = tid; i < H; i += 256u) {
        const float cur = hix2_h_bits2f(s_io[i]);
        const float add = hix2_h_bits2f(sub[i]);
        s_io[i] = hix2_f2h_bits(cur + alpha * add);
    }
}

extern "C" __global__ __launch_bounds__(256)
void hix2_qwen4_hc_combine_norm_f16(Hix2Qwen4HcCombineNormArgs args) {
    __shared__ float lds_red[8];
    const uint32_t t = static_cast<uint32_t>(blockIdx.x);
    const uint32_t c = static_cast<uint32_t>(blockIdx.y);
    if (t >= args.m_tokens || c >= args.hc_count) return;

    const uint32_t tid = static_cast<uint32_t>(threadIdx.x);
    const uint32_t H = args.hidden_size;
    const uint32_t HC = args.hc_count;

    G_CPTR(uint16_t) inj = reinterpret_cast<G_CPTR(uint16_t)>(args.inj_logits_va) + static_cast<uint64_t>(t) * HC + c;
    const float inj_v = hix2_h_bits2f(*inj) * args.inv_hc;
    const float alpha = 2.0f / (1.0f + hw_exp2_f32(-inj_v * HIX2_LOG2E));

    const uint64_t stream_off = (static_cast<uint64_t>(t) * HC + c) * H;
    const uint64_t w_off = static_cast<uint64_t>(c) * H;
    G_PTR(uint16_t) s_io = reinterpret_cast<G_PTR(uint16_t)>(args.s_io_va) + stream_off;
    G_CPTR(uint16_t) sub = reinterpret_cast<G_CPTR(uint16_t)>(args.sublayer_out_va) + static_cast<uint64_t>(t) * H;
    G_CPTR(uint16_t) nw = reinterpret_cast<G_CPTR(uint16_t)>(args.norm_w_va) + w_off;
    G_PTR(uint16_t) s_hat = reinterpret_cast<G_PTR(uint16_t)>(args.s_hat_out_va) + stream_off;

    if ((H & 7u) == 0u &&
        ((args.s_io_va | args.sublayer_out_va | args.norm_w_va | args.s_hat_out_va) & 15ull) == 0ull) {
        const uint32_t nv4 = H >> 3;
        if (nv4 <= 512u) {
            uint32_t vbw[2][4];
            float sq = 0.0f;
            #pragma unroll
            for (int p = 0; p < 2; ++p) {
                const uint32_t idx = tid + static_cast<uint32_t>(p) * 256u;
                if (idx < nv4) {
                    const uint4 sv = reinterpret_cast<G_CPTR(uint4)>(s_io)[idx];
                    const uint4 av = reinterpret_cast<G_CPTR(uint4)>(sub)[idx];
                    const uint32_t sw[4] = { sv.x, sv.y, sv.z, sv.w };
                    const uint32_t aw[4] = { av.x, av.y, av.z, av.w };
                    #pragma unroll
                    for (int k = 0; k < 4; ++k) {
                        float c0, c1, a0, a1;
                        hix2_unpack_h2_word(sw[k], c0, c1);
                        hix2_unpack_h2_word(aw[k], a0, a1);
                        vbw[p][k] = hix2_pack_h2_bits(c0 + alpha * a0, c1 + alpha * a1);
                        float f0, f1;
                        hix2_unpack_h2_word(vbw[p][k], f0, f1);
                        sq += f0 * f0 + f1 * f1;
                    }
                    reinterpret_cast<G_PTR(uint4)>(s_io)[idx] = make_uint4(vbw[p][0], vbw[p][1], vbw[p][2], vbw[p][3]);
                }
            }
            const float inv_rms = rsqrtf(hix2_block_sum_256_f32(sq, lds_red) / static_cast<float>(H) + args.eps);
            #pragma unroll
            for (int p = 0; p < 2; ++p) {
                const uint32_t idx = tid + static_cast<uint32_t>(p) * 256u;
                if (idx < nv4) {
                    const uint4 nw4 = reinterpret_cast<G_CPTR(uint4)>(nw)[idx];
                    const uint32_t nww[4] = { nw4.x, nw4.y, nw4.z, nw4.w };
                    uint32_t ow[4];
                    #pragma unroll
                    for (int k = 0; k < 4; ++k) {
                        float f0, f1, w0, w1;
                        hix2_unpack_h2_word(vbw[p][k], f0, f1);
                        hix2_unpack_h2_word(nww[k], w0, w1);
                        ow[k] = hix2_pack_h2_bits((f0 * inv_rms) * (1.0f + w0), (f1 * inv_rms) * (1.0f + w1));
                    }
                    reinterpret_cast<G_PTR(uint4)>(s_hat)[idx] = make_uint4(ow[0], ow[1], ow[2], ow[3]);
                }
            }
            return;
        }
        float sq = 0.0f;
        for (uint32_t idx = tid; idx < nv4; idx += 256u) {
            const uint4 sv = reinterpret_cast<G_CPTR(uint4)>(s_io)[idx];
            const uint4 av = reinterpret_cast<G_CPTR(uint4)>(sub)[idx];
            const uint32_t sw[4] = { sv.x, sv.y, sv.z, sv.w };
            const uint32_t aw[4] = { av.x, av.y, av.z, av.w };
            uint32_t vw[4];
            #pragma unroll
            for (int k = 0; k < 4; ++k) {
                float c0, c1, a0, a1;
                hix2_unpack_h2_word(sw[k], c0, c1);
                hix2_unpack_h2_word(aw[k], a0, a1);
                vw[k] = hix2_pack_h2_bits(c0 + alpha * a0, c1 + alpha * a1);
                float f0, f1;
                hix2_unpack_h2_word(vw[k], f0, f1);
                sq += f0 * f0 + f1 * f1;
            }
            reinterpret_cast<G_PTR(uint4)>(s_io)[idx] = make_uint4(vw[0], vw[1], vw[2], vw[3]);
        }
        const float inv_rms = rsqrtf(hix2_block_sum_256_f32(sq, lds_red) / static_cast<float>(H) + args.eps);
        for (uint32_t idx = tid; idx < nv4; idx += 256u) {
            const uint4 sv = reinterpret_cast<G_CPTR(uint4)>(s_io)[idx];
            const uint4 nw4 = reinterpret_cast<G_CPTR(uint4)>(nw)[idx];
            const uint32_t sw[4] = { sv.x, sv.y, sv.z, sv.w };
            const uint32_t nww[4] = { nw4.x, nw4.y, nw4.z, nw4.w };
            uint32_t ow[4];
            #pragma unroll
            for (int k = 0; k < 4; ++k) {
                float f0, f1, w0, w1;
                hix2_unpack_h2_word(sw[k], f0, f1);
                hix2_unpack_h2_word(nww[k], w0, w1);
                ow[k] = hix2_pack_h2_bits((f0 * inv_rms) * (1.0f + w0), (f1 * inv_rms) * (1.0f + w1));
            }
            reinterpret_cast<G_PTR(uint4)>(s_hat)[idx] = make_uint4(ow[0], ow[1], ow[2], ow[3]);
        }
        return;
    }

    float sq = 0.0f;
    for (uint32_t i = tid; i < H; i += 256u) {
        const uint16_t vb = hix2_f2h_bits(hix2_h_bits2f(s_io[i]) + alpha * hix2_h_bits2f(sub[i]));
        s_io[i] = vb;
        const float v = hix2_h_bits2f(vb);
        sq += v * v;
    }
    const float inv_rms = rsqrtf(hix2_block_sum_256_f32(sq, lds_red) / static_cast<float>(H) + args.eps);
    for (uint32_t i = tid; i < H; i += 256u) {
        const float v = hix2_h_bits2f(s_io[i]);
        s_hat[i] = hix2_f2h_bits((v * inv_rms) * (1.0f + hix2_h_bits2f(nw[i])));
    }
}

template <int NM>
__device__ __forceinline__ void qwen4_hc_down_silu_inj_v4(
    const Hix2Qwen4HcDownSiluInjArgs& args,
    uint32_t m_base,
    uint32_t row,
    uint32_t half,
    uint32_t htid,
    uint32_t hwave,
    uint32_t hlane,
    bool active,
    uint32_t use_slc,
    float (&lds_red)[2][4][6]) {
    const uint32_t K = args.hch_cols;
    const uint32_t n_v4 = K >> 3;
    G_CPTR(uint16_t) x_f16 = reinterpret_cast<G_CPTR(uint16_t)>(args.s_hat_va) + static_cast<uint64_t>(m_base) * K;
    float acc[6] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
    if (active) {
        const bool is_inj = (row >= args.r_hc);
        const uint32_t w_row_idx = is_inj ? (row - args.r_hc) : row;
        G_CPTR(uint4) w_u4 = reinterpret_cast<G_CPTR(uint4)>(
            reinterpret_cast<G_CPTR(uint16_t)>(is_inj ? args.inj_w_va : args.down_w_va) +
            static_cast<uint64_t>(w_row_idx) * K);
        G_CPTR(uint4) x_u4 = reinterpret_cast<G_CPTR(uint4)>(x_f16);

        uint32_t p = htid;
        for (; p + 128u < n_v4; p += 256u) {
            const uint4 wv0 = hix2_load_uint4_slc(&w_u4[p], use_slc);
            const uint4 wv1 = hix2_load_uint4_slc(&w_u4[p + 128u], use_slc);
            #pragma unroll
            for (int ti = 0; ti < NM; ++ti) {
                const uint4 xa = x_u4[static_cast<uint64_t>(ti) * n_v4 + p];
                acc[ti] = hix2_dot2_u32(xa.x, wv0.x, acc[ti]);
                acc[ti] = hix2_dot2_u32(xa.y, wv0.y, acc[ti]);
                acc[ti] = hix2_dot2_u32(xa.z, wv0.z, acc[ti]);
                acc[ti] = hix2_dot2_u32(xa.w, wv0.w, acc[ti]);
            }
            __builtin_amdgcn_sched_barrier(0);
            #pragma unroll
            for (int ti = 0; ti < NM; ++ti) {
                const uint4 xb = x_u4[static_cast<uint64_t>(ti) * n_v4 + (p + 128u)];
                acc[ti] = hix2_dot2_u32(xb.x, wv1.x, acc[ti]);
                acc[ti] = hix2_dot2_u32(xb.y, wv1.y, acc[ti]);
                acc[ti] = hix2_dot2_u32(xb.z, wv1.z, acc[ti]);
                acc[ti] = hix2_dot2_u32(xb.w, wv1.w, acc[ti]);
            }
        }
        if (p < n_v4) {
            const uint4 wv = hix2_load_uint4_slc(&w_u4[p], use_slc);
            #pragma unroll
            for (int ti = 0; ti < NM; ++ti) {
                const uint4 xv = x_u4[static_cast<uint64_t>(ti) * n_v4 + p];
                acc[ti] = hix2_dot2_u32(xv.x, wv.x, acc[ti]);
                acc[ti] = hix2_dot2_u32(xv.y, wv.y, acc[ti]);
                acc[ti] = hix2_dot2_u32(xv.z, wv.z, acc[ti]);
                acc[ti] = hix2_dot2_u32(xv.w, wv.w, acc[ti]);
            }
        }
    }

    if constexpr (NM == 1) {
        acc[0] = hix2_wave_sum_f32(acc[0]);
    } else if constexpr (NM == 2) {
        hix2_wave_sum2_f32(acc[0], acc[1]);
    } else if constexpr (NM == 3 || NM == 4) {
        hix2_wave_sum4_f32(acc[0], acc[1], acc[2], acc[3]);
    } else if constexpr (NM == 5) {
        hix2_wave_sum4_f32(acc[0], acc[1], acc[2], acc[3]);
        acc[4] = hix2_wave_sum_f32(acc[4]);
    } else {
        hix2_wave_sum4_f32(acc[0], acc[1], acc[2], acc[3]);
        hix2_wave_sum2_f32(acc[4], acc[5]);
    }
    if (hlane == 0u) {
        #pragma unroll
        for (int ti = 0; ti < NM; ++ti) lds_red[half][hwave][ti] = acc[ti];
    }
    __syncthreads();
    if (active && htid < static_cast<uint32_t>(NM)) {
        const uint32_t ti = htid;
        const float sum = lds_red[half][0][ti] + lds_red[half][1][ti] + lds_red[half][2][ti] + lds_red[half][3][ti];
        const float gemv_f16 = hix2_round_f16_f(sum);
        const uint32_t t = m_base + ti;
        if (row >= args.r_hc) {
            reinterpret_cast<G_PTR(uint16_t)>(args.hc_inj_out_va)[static_cast<uint64_t>(t) * args.hc_count + (row - args.r_hc)] =
                hix2_f2h_bits(gemv_f16);
        } else {
            const float v = gemv_f16 * args.inv_hc;
            reinterpret_cast<G_PTR(uint16_t)>(args.hc_u_out_va)[static_cast<uint64_t>(t) * args.r_hc + row] =
                hix2_f2h_bits(qwen4_hc_silu_f32(v));
        }
    }
}

extern "C" __global__ __launch_bounds__(256)
void hix2_qwen4_hc_down_silu_inj_f16(Hix2Qwen4HcDownSiluInjArgs args) {
    __shared__ float lds_red[2][4][6];

    const uint32_t m_base = static_cast<uint32_t>(blockIdx.y) * 6u;
    if (m_base >= args.m_tokens) return;
    const uint32_t rem_m = args.m_tokens - m_base;
    const uint32_t n_m = (rem_m < 6u) ? rem_m : 6u;

    const uint32_t tid = static_cast<uint32_t>(threadIdx.x);
    const uint32_t half = tid >> 7;
    const uint32_t htid = tid & 127u;
    const uint32_t hwave = htid >> 5;
    const uint32_t hlane = htid & 31u;
    const uint32_t row = static_cast<uint32_t>(blockIdx.x) * 2u + half;
    const uint32_t total_rows = args.r_hc + ((args.inj_w_va != 0ull) ? args.hc_count : 0u);
    const bool active = (row < total_rows);

    const uint32_t K = args.hch_cols;
    G_CPTR(uint16_t) x_f16 = reinterpret_cast<G_CPTR(uint16_t)>(args.s_hat_va) + static_cast<uint64_t>(m_base) * K;
    const bool can_v4 = ((K & 7u) == 0u) &&
                        ((reinterpret_cast<uint64_t>(x_f16) | args.down_w_va) & 15ull) == 0ull &&
                        (args.inj_w_va == 0ull || (args.inj_w_va & 15ull) == 0ull);

    if (can_v4) {
        const uint32_t use_slc = (static_cast<uint32_t>(gridDim.y) == 1u) ? 1u : 0u;
        if (n_m == 1u) {
            qwen4_hc_down_silu_inj_v4<1>(args, m_base, row, half, htid, hwave, hlane, active, use_slc, lds_red);
        } else if (n_m == 2u) {
            qwen4_hc_down_silu_inj_v4<2>(args, m_base, row, half, htid, hwave, hlane, active, use_slc, lds_red);
        } else if (n_m == 3u) {
            qwen4_hc_down_silu_inj_v4<3>(args, m_base, row, half, htid, hwave, hlane, active, use_slc, lds_red);
        } else if (n_m == 4u) {
            qwen4_hc_down_silu_inj_v4<4>(args, m_base, row, half, htid, hwave, hlane, active, use_slc, lds_red);
        } else if (n_m == 5u) {
            qwen4_hc_down_silu_inj_v4<5>(args, m_base, row, half, htid, hwave, hlane, active, use_slc, lds_red);
        } else {
            qwen4_hc_down_silu_inj_v4<6>(args, m_base, row, half, htid, hwave, hlane, active, use_slc, lds_red);
        }
        return;
    }

    if (!active || hwave != 0u) return;
    const uint32_t lane = hlane;
    const bool is_inj = (row >= args.r_hc);
    const uint32_t w_row_idx = is_inj ? (row - args.r_hc) : row;
    G_CPTR(uint16_t) w_f16 = reinterpret_cast<G_CPTR(uint16_t)>(is_inj ? args.inj_w_va : args.down_w_va) +
                             static_cast<uint64_t>(w_row_idx) * K;
    for (uint32_t ti = 0u; ti < n_m; ++ti) {
        const uint32_t t = m_base + ti;
        G_CPTR(uint16_t) x_t = x_f16 + static_cast<uint64_t>(ti) * K;
        float acc = 0.0f;
        if ((K & 1u) == 0u && ((reinterpret_cast<uint64_t>(x_t) | reinterpret_cast<uint64_t>(w_f16)) & 3ull) == 0ull) {
            G_CPTR(uint32_t) x_u32 = reinterpret_cast<G_CPTR(uint32_t)>(x_t);
            G_CPTR(uint32_t) w_u32 = reinterpret_cast<G_CPTR(uint32_t)>(w_f16);
            const uint32_t n_pairs = K >> 1;
            for (uint32_t p = lane; p < n_pairs; p += 32u) {
                acc = hix2_dot2_u32(x_u32[p], w_u32[p], acc);
            }
        } else {
            for (uint32_t p = lane; p < K; p += 32u) {
                acc += hix2_h_bits2f(x_t[p]) * hix2_h_bits2f(w_f16[p]);
            }
        }
        acc = hix2_wave_sum_f32(acc);
        if (lane == 0u) {
            const float gemv_f16 = hix2_round_f16_f(acc);
            if (is_inj) {
                reinterpret_cast<G_PTR(uint16_t)>(args.hc_inj_out_va)[static_cast<uint64_t>(t) * args.hc_count + w_row_idx] =
                    hix2_f2h_bits(gemv_f16);
            } else {
                const float v = gemv_f16 * args.inv_hc;
                reinterpret_cast<G_PTR(uint16_t)>(args.hc_u_out_va)[static_cast<uint64_t>(t) * args.r_hc + w_row_idx] =
                    hix2_f2h_bits(qwen4_hc_silu_f32(v));
            }
        }
    }
}

template <int NM>
__device__ __forceinline__ void qwen4_hc_down_silu_inj_w1_v4(
    const Hix2Qwen4HcDownSiluInjArgs& args,
    uint32_t m_base,
    uint32_t row,
    uint32_t lane,
    bool active,
    uint32_t use_slc) {
    const uint32_t K = args.hch_cols;
    const uint32_t n_v4 = K >> 3;
    G_CPTR(uint16_t) x_f16 = reinterpret_cast<G_CPTR(uint16_t)>(args.s_hat_va) + static_cast<uint64_t>(m_base) * K;
    float acc[6] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
    if (active) {
        const bool is_inj = (row >= args.r_hc);
        const uint32_t w_row_idx = is_inj ? (row - args.r_hc) : row;
        G_CPTR(uint4) w_u4 = reinterpret_cast<G_CPTR(uint4)>(
            reinterpret_cast<G_CPTR(uint16_t)>(is_inj ? args.inj_w_va : args.down_w_va) +
            static_cast<uint64_t>(w_row_idx) * K);
        G_CPTR(uint4) x_u4 = reinterpret_cast<G_CPTR(uint4)>(x_f16);

        uint32_t p = lane;
        for (; p + 32u < n_v4; p += 64u) {
            const uint4 wv0 = hix2_load_uint4_slc(&w_u4[p], use_slc);
            const uint4 wv1 = hix2_load_uint4_slc(&w_u4[p + 32u], use_slc);
            #pragma unroll
            for (int ti = 0; ti < NM; ++ti) {
                const uint4 xa = x_u4[static_cast<uint64_t>(ti) * n_v4 + p];
                acc[ti] = hix2_dot2_u32(xa.x, wv0.x, acc[ti]);
                acc[ti] = hix2_dot2_u32(xa.y, wv0.y, acc[ti]);
                acc[ti] = hix2_dot2_u32(xa.z, wv0.z, acc[ti]);
                acc[ti] = hix2_dot2_u32(xa.w, wv0.w, acc[ti]);
            }
            __builtin_amdgcn_sched_barrier(0);
            #pragma unroll
            for (int ti = 0; ti < NM; ++ti) {
                const uint4 xb = x_u4[static_cast<uint64_t>(ti) * n_v4 + (p + 32u)];
                acc[ti] = hix2_dot2_u32(xb.x, wv1.x, acc[ti]);
                acc[ti] = hix2_dot2_u32(xb.y, wv1.y, acc[ti]);
                acc[ti] = hix2_dot2_u32(xb.z, wv1.z, acc[ti]);
                acc[ti] = hix2_dot2_u32(xb.w, wv1.w, acc[ti]);
            }
        }
        if (p < n_v4) {
            const uint4 wv = hix2_load_uint4_slc(&w_u4[p], use_slc);
            #pragma unroll
            for (int ti = 0; ti < NM; ++ti) {
                const uint4 xv = x_u4[static_cast<uint64_t>(ti) * n_v4 + p];
                acc[ti] = hix2_dot2_u32(xv.x, wv.x, acc[ti]);
                acc[ti] = hix2_dot2_u32(xv.y, wv.y, acc[ti]);
                acc[ti] = hix2_dot2_u32(xv.z, wv.z, acc[ti]);
                acc[ti] = hix2_dot2_u32(xv.w, wv.w, acc[ti]);
            }
        }
    }

    if constexpr (NM == 1) {
        acc[0] = hix2_wave_sum_f32(acc[0]);
    } else if constexpr (NM == 2) {
        hix2_wave_sum2_f32(acc[0], acc[1]);
    } else if constexpr (NM == 3 || NM == 4) {
        hix2_wave_sum4_f32(acc[0], acc[1], acc[2], acc[3]);
    } else if constexpr (NM == 5) {
        hix2_wave_sum5_f32(acc[0], acc[1], acc[2], acc[3], acc[4]);
    } else {
        hix2_wave_sum4_f32(acc[0], acc[1], acc[2], acc[3]);
        hix2_wave_sum2_f32(acc[4], acc[5]);
    }
    if (active && lane == 0u) {
        #pragma unroll
        for (int ti = 0; ti < NM; ++ti) {
            const float gemv_f16 = hix2_round_f16_f(acc[ti]);
            const uint32_t t = m_base + static_cast<uint32_t>(ti);
            if (row >= args.r_hc) {
                reinterpret_cast<G_PTR(uint16_t)>(args.hc_inj_out_va)[static_cast<uint64_t>(t) * args.hc_count + (row - args.r_hc)] =
                    hix2_f2h_bits(gemv_f16);
            } else {
                const float v = gemv_f16 * args.inv_hc;
                reinterpret_cast<G_PTR(uint16_t)>(args.hc_u_out_va)[static_cast<uint64_t>(t) * args.r_hc + row] =
                    hix2_f2h_bits(qwen4_hc_silu_f32(v));
            }
        }
    }
}

extern "C" __global__ __launch_bounds__(64, 16)
void hix2_qwen4_hc_down_silu_inj_w1_f16(Hix2Qwen4HcDownSiluInjArgs args) {
    const uint32_t m_base = static_cast<uint32_t>(blockIdx.y) * 6u;
    if (m_base >= args.m_tokens) return;
    const uint32_t rem_m = args.m_tokens - m_base;
    const uint32_t n_m = (rem_m < 6u) ? rem_m : 6u;

    const uint32_t tid = static_cast<uint32_t>(threadIdx.x);
    const uint32_t wave = tid >> 5;
    const uint32_t lane = tid & 31u;
    const uint32_t row = static_cast<uint32_t>(blockIdx.x) * 2u + wave;
    const uint32_t total_rows = args.r_hc + ((args.inj_w_va != 0ull) ? args.hc_count : 0u);
    const bool active = (row < total_rows);

    const uint32_t K = args.hch_cols;
    G_CPTR(uint16_t) x_f16 = reinterpret_cast<G_CPTR(uint16_t)>(args.s_hat_va) + static_cast<uint64_t>(m_base) * K;
    const bool can_v4 = ((K & 7u) == 0u) &&
                        ((reinterpret_cast<uint64_t>(x_f16) | args.down_w_va) & 15ull) == 0ull &&
                        (args.inj_w_va == 0ull || (args.inj_w_va & 15ull) == 0ull);
    if (can_v4) {
        const uint32_t use_slc = (static_cast<uint32_t>(gridDim.y) == 1u) ? 1u : 0u;
        if (n_m == 1u) {
            qwen4_hc_down_silu_inj_w1_v4<1>(args, m_base, row, lane, active, use_slc);
        } else if (n_m == 2u) {
            qwen4_hc_down_silu_inj_w1_v4<2>(args, m_base, row, lane, active, use_slc);
        } else if (n_m == 3u) {
            qwen4_hc_down_silu_inj_w1_v4<3>(args, m_base, row, lane, active, use_slc);
        } else if (n_m == 4u) {
            qwen4_hc_down_silu_inj_w1_v4<4>(args, m_base, row, lane, active, use_slc);
        } else if (n_m == 5u) {
            qwen4_hc_down_silu_inj_w1_v4<5>(args, m_base, row, lane, active, use_slc);
        } else {
            qwen4_hc_down_silu_inj_w1_v4<6>(args, m_base, row, lane, active, use_slc);
        }
        return;
    }

    if (!active) return;
    const bool is_inj = (row >= args.r_hc);
    const uint32_t w_row_idx = is_inj ? (row - args.r_hc) : row;
    G_CPTR(uint16_t) w_f16 = reinterpret_cast<G_CPTR(uint16_t)>(is_inj ? args.inj_w_va : args.down_w_va) +
                             static_cast<uint64_t>(w_row_idx) * K;
    for (uint32_t ti = 0u; ti < n_m; ++ti) {
        const uint32_t t = m_base + ti;
        G_CPTR(uint16_t) x_t = x_f16 + static_cast<uint64_t>(ti) * K;
        float acc = 0.0f;
        if ((K & 1u) == 0u && ((reinterpret_cast<uint64_t>(x_t) | reinterpret_cast<uint64_t>(w_f16)) & 3ull) == 0ull) {
            G_CPTR(uint32_t) x_u32 = reinterpret_cast<G_CPTR(uint32_t)>(x_t);
            G_CPTR(uint32_t) w_u32 = reinterpret_cast<G_CPTR(uint32_t)>(w_f16);
            const uint32_t n_pairs = K >> 1;
            for (uint32_t p = lane; p < n_pairs; p += 32u) {
                acc = hix2_dot2_u32(x_u32[p], w_u32[p], acc);
            }
        } else {
            for (uint32_t p = lane; p < K; p += 32u) {
                acc += hix2_h_bits2f(x_t[p]) * hix2_h_bits2f(w_f16[p]);
            }
        }
        acc = hix2_wave_sum_f32(acc);
        if (lane == 0u) {
            const float gemv_f16 = hix2_round_f16_f(acc);
            if (is_inj) {
                reinterpret_cast<G_PTR(uint16_t)>(args.hc_inj_out_va)[static_cast<uint64_t>(t) * args.hc_count + w_row_idx] =
                    hix2_f2h_bits(gemv_f16);
            } else {
                const float v = gemv_f16 * args.inv_hc;
                reinterpret_cast<G_PTR(uint16_t)>(args.hc_u_out_va)[static_cast<uint64_t>(t) * args.r_hc + w_row_idx] =
                    hix2_f2h_bits(qwen4_hc_silu_f32(v));
            }
        }
    }
}

struct Qwen4M6 {
    float m0;
    float m1;
    float m2;
    float m3;
    float m4;
    float m5;
};

__device__ __forceinline__ float qwen4_m6_pick(Qwen4M6 x, uint32_t idx) {
    switch (idx) {
    case 0u: return x.m0;
    case 1u: return x.m1;
    case 2u: return x.m2;
    case 3u: return x.m3;
    case 4u: return x.m4;
    default: return x.m5;
    }
}

__device__ __forceinline__ float qwen4_dot2_u4(uint4 a, uint4 b, float acc) {
    acc = hix2_dot2_u32(a.x, b.x, acc);
    acc = hix2_dot2_u32(a.y, b.y, acc);
    acc = hix2_dot2_u32(a.z, b.z, acc);
    acc = hix2_dot2_u32(a.w, b.w, acc);
    return acc;
}

template <int NM>
__device__ __forceinline__ void qwen4_accum_m6(
    Qwen4M6& d,
    uint32_t n_m,
    uint4 w,
    uint4 hx0,
    uint4 hx1,
    uint4 hx2,
    uint4 hx3,
    uint4 hx4,
    uint4 hx5) {
    d.m0 = qwen4_dot2_u4(hx0, w, d.m0);
    if constexpr (NM > 1) {
        if (n_m > 1u) d.m1 = qwen4_dot2_u4(hx1, w, d.m1);
        if constexpr (NM > 2) {
            if (n_m > 2u) d.m2 = qwen4_dot2_u4(hx2, w, d.m2);
        }
        if constexpr (NM > 3) {
            if (n_m > 3u) d.m3 = qwen4_dot2_u4(hx3, w, d.m3);
        }
        if constexpr (NM > 4) {
            if (n_m > 4u) d.m4 = qwen4_dot2_u4(hx4, w, d.m4);
        }
        if constexpr (NM > 5) {
            if (n_m > 5u) d.m5 = qwen4_dot2_u4(hx5, w, d.m5);
        }
    }
}

template <bool USE_SLC>
__device__ __forceinline__ uint4 qwen4_hc_load_u4(G_CPTR(uint4) __restrict__ p) {
    if constexpr (USE_SLC) {
        return hix2_load_u4_slc(p);
    } else {
        return *p;
    }
}

template <int NM, bool USE_LDS, bool USE_SLC>
__device__ __forceinline__ void qwen4_hc_up_gate_mix_v4(
    const Hix2Qwen4HcUpGateMixArgs& args,
    uint32_t n_m_arg,
    uint32_t global_wave,
    uint32_t total_waves,
    uint32_t lane,
    uint32_t H_full,
    uint32_t up_H,
    uint16_t (&s_u16)[3072],
    G_CPTR(uint4) u_g4,
    G_CPTR(uint16_t) up_base,
    G_CPTR(uint16_t) s_hat_base,
    G_PTR(uint16_t) out_base) {
    const uint32_t n_m = USE_LDS ? static_cast<uint32_t>(NM) : n_m_arg;
    const uint32_t H = args.hidden_size;
    const uint32_t HC = args.hc_count;
    const uint32_t R = args.r_hc;
    const uint32_t r_v4 = R >> 3;

    if constexpr (USE_LDS) {
        if (HC == 4u && (r_v4 & 7u) == 0u && (r_v4 & 31u) != 0u && r_v4 > 0u) {
            const uint32_t sub_lane = lane & 7u;
            const uint32_t sub_row = lane >> 3;
            const uint32_t i_step = total_waves * 4u;
            for (uint32_t i_base = global_wave * 4u; i_base < H; i_base += i_step) {
                const uint32_t i = i_base + sub_row;
                const bool row_ok = (i < H);
                float d0[NM] = {};
                float d1[NM] = {};
                float d2[NM] = {};
                float d3[NM] = {};
                if (row_ok) {
                    G_CPTR(uint4) up_r0 = reinterpret_cast<G_CPTR(uint4)>(up_base + (0ull * up_H + i) * R);
                    G_CPTR(uint4) up_r1 = reinterpret_cast<G_CPTR(uint4)>(up_base + (1ull * up_H + i) * R);
                    G_CPTR(uint4) up_r2 = reinterpret_cast<G_CPTR(uint4)>(up_base + (2ull * up_H + i) * R);
                    G_CPTR(uint4) up_r3 = reinterpret_cast<G_CPTR(uint4)>(up_base + (3ull * up_H + i) * R);
                    for (uint32_t k0 = 0u; k0 < r_v4; k0 += 8u) {
                        const uint32_t k_off = k0 + sub_lane;
                        const uint4 w0 = qwen4_hc_load_u4<USE_SLC>(up_r0 + k_off);
                        const uint4 w1 = qwen4_hc_load_u4<USE_SLC>(up_r1 + k_off);
                        const uint4 w2 = qwen4_hc_load_u4<USE_SLC>(up_r2 + k_off);
                        const uint4 w3 = qwen4_hc_load_u4<USE_SLC>(up_r3 + k_off);
                        #pragma unroll
                        for (int ti = 0; ti < NM; ++ti) {
                            const uint4 hx = reinterpret_cast<const uint4*>(s_u16)[static_cast<uint32_t>(ti) * r_v4 + k_off];
                            d0[ti] = qwen4_dot2_u4(hx, w0, d0[ti]);
                            d1[ti] = qwen4_dot2_u4(hx, w1, d1[ti]);
                            d2[ti] = qwen4_dot2_u4(hx, w2, d2[ti]);
                            d3[ti] = qwen4_dot2_u4(hx, w3, d3[ti]);
                        }
                    }
                }
                #pragma unroll
                for (int ti = 0; ti < NM; ++ti) {
                    d0[ti] += hix2_shfl_xor_f32<4>(d0[ti]);
                    d0[ti] += hix2_shfl_xor_f32<2>(d0[ti]);
                    d0[ti] += hix2_shfl_xor_f32<1>(d0[ti]);

                    d1[ti] += hix2_shfl_xor_f32<4>(d1[ti]);
                    d1[ti] += hix2_shfl_xor_f32<2>(d1[ti]);
                    d1[ti] += hix2_shfl_xor_f32<1>(d1[ti]);

                    d2[ti] += hix2_shfl_xor_f32<4>(d2[ti]);
                    d2[ti] += hix2_shfl_xor_f32<2>(d2[ti]);
                    d2[ti] += hix2_shfl_xor_f32<1>(d2[ti]);

                    d3[ti] += hix2_shfl_xor_f32<4>(d3[ti]);
                    d3[ti] += hix2_shfl_xor_f32<2>(d3[ti]);
                    d3[ti] += hix2_shfl_xor_f32<1>(d3[ti]);
                }
                if (row_ok && sub_lane == 0u) {
                    #pragma unroll
                    for (int ti = 0; ti < NM; ++ti) {
                        const float g0 = hix2_round_f16_f(d0[ti]);
                        const float g1 = hix2_round_f16_f(d1[ti]);
                        const float g2 = hix2_round_f16_f(d2[ti]);
                        const float g3 = hix2_round_f16_f(d3[ti]);
                        const float sig0 = 1.0f / (1.0f + hw_exp2_f32(-g0 * HIX2_LOG2E));
                        const float sig1 = 1.0f / (1.0f + hw_exp2_f32(-g1 * HIX2_LOG2E));
                        const float sig2 = 1.0f / (1.0f + hw_exp2_f32(-g2 * HIX2_LOG2E));
                        const float sig3 = 1.0f / (1.0f + hw_exp2_f32(-g3 * HIX2_LOG2E));
                        const uint64_t sh_base = static_cast<uint64_t>(ti) * 4ull * H_full + i;
                        const float s0 = hix2_h_bits2f(s_hat_base[sh_base + 0ull * H_full]);
                        const float s1 = hix2_h_bits2f(s_hat_base[sh_base + 1ull * H_full]);
                        const float s2 = hix2_h_bits2f(s_hat_base[sh_base + 2ull * H_full]);
                        const float s3 = hix2_h_bits2f(s_hat_base[sh_base + 3ull * H_full]);
                        const float mix = (sig0 * s0 + sig1 * s1) + (sig2 * s2 + sig3 * s3);
                        out_base[static_cast<uint64_t>(ti) * H + i] = hix2_f2h_bits(mix * args.inv_hc);
                    }
                }
            }
            return;
        }
    }

    auto load_hx = [&](uint32_t ti, uint32_t k_off) -> uint4 {
        if constexpr (USE_LDS) {
            return reinterpret_cast<const uint4*>(s_u16)[ti * r_v4 + k_off];
        } else {
            return u_g4[static_cast<uint64_t>(ti) * r_v4 + k_off];
        }
    };

    const bool lane_act0 = (lane < r_v4);
    uint4 xv0 = make_uint4(0u, 0u, 0u, 0u);
    if constexpr (NM == 1) {
        if (lane_act0) {
            xv0 = load_hx(0u, lane);
        }
    }

    const uint32_t sh_ti = lane >> 2;
    const uint32_t sh_c = lane & 3u;
    const uint32_t sh_active_lanes = static_cast<uint32_t>(NM) * 4u;

    const bool prefetch_next = (NM == 1) && (HC <= 4u);
    uint4 pw0 = make_uint4(0u, 0u, 0u, 0u);
    uint4 pw1 = make_uint4(0u, 0u, 0u, 0u);
    uint4 pw2 = make_uint4(0u, 0u, 0u, 0u);
    uint4 pw3 = make_uint4(0u, 0u, 0u, 0u);
    if constexpr (NM == 1) {
        if (prefetch_next && global_wave < H && lane_act0) {
            pw0 = qwen4_hc_load_u4<USE_SLC>(reinterpret_cast<G_CPTR(uint4)>(up_base + (0ull * up_H + global_wave) * R) + lane);
            if (HC > 1u) pw1 = qwen4_hc_load_u4<USE_SLC>(reinterpret_cast<G_CPTR(uint4)>(up_base + (1ull * up_H + global_wave) * R) + lane);
            if (HC > 2u) pw2 = qwen4_hc_load_u4<USE_SLC>(reinterpret_cast<G_CPTR(uint4)>(up_base + (2ull * up_H + global_wave) * R) + lane);
            if (HC > 3u) pw3 = qwen4_hc_load_u4<USE_SLC>(reinterpret_cast<G_CPTR(uint4)>(up_base + (3ull * up_H + global_wave) * R) + lane);
        }
    }

    for (uint32_t i_raw = global_wave; i_raw < H; i_raw += total_waves) {
        const uint32_t i = hix2_readfirst_u32(i_raw);
        float lane_mix_acc = 0.0f;
        for (uint32_t c0 = 0u; c0 < HC; c0 += 4u) {
            const uint32_t c_rem = ((HC - c0) < 4u) ? (HC - c0) : 4u;
            auto make_up_row = [&](uint32_t ci) -> G_CPTR(uint4) {
                const uint64_t va = reinterpret_cast<uint64_t>(
                    up_base + (static_cast<uint64_t>(c0 + ci) * up_H + i) * R);
                const uint32_t lo = hix2_readfirst_u32(static_cast<uint32_t>(va));
                const uint32_t hi = hix2_readfirst_u32(static_cast<uint32_t>(va >> 32));
                return reinterpret_cast<G_CPTR(uint4)>(static_cast<uint64_t>(lo) | (static_cast<uint64_t>(hi) << 32));
            };
            G_CPTR(uint4) up_row0 = make_up_row(0u);
            G_CPTR(uint4) up_row1 = make_up_row((c_rem > 1u) ? 1u : 0u);
            G_CPTR(uint4) up_row2 = make_up_row((c_rem > 2u) ? 2u : 0u);
            G_CPTR(uint4) up_row3 = make_up_row((c_rem > 3u) ? 3u : 0u);
            Qwen4M6 d0 = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
            Qwen4M6 d1 = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
            Qwen4M6 d2 = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
            Qwen4M6 d3 = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};

            if constexpr (NM == 1) {
                uint4 wv0 = make_uint4(0u, 0u, 0u, 0u);
                uint4 wv1 = make_uint4(0u, 0u, 0u, 0u);
                uint4 wv2 = make_uint4(0u, 0u, 0u, 0u);
                uint4 wv3 = make_uint4(0u, 0u, 0u, 0u);
                if (prefetch_next) {
                    wv0 = pw0;
                    wv1 = pw1;
                    wv2 = pw2;
                    wv3 = pw3;
                } else if (lane_act0) {
                    wv0 = qwen4_hc_load_u4<USE_SLC>(up_row0 + lane);
                    if (c_rem > 1u) wv1 = qwen4_hc_load_u4<USE_SLC>(up_row1 + lane);
                    if (c_rem > 2u) wv2 = qwen4_hc_load_u4<USE_SLC>(up_row2 + lane);
                    if (c_rem > 3u) wv3 = qwen4_hc_load_u4<USE_SLC>(up_row3 + lane);
                }
                if (lane_act0) {
                    d0.m0 = qwen4_dot2_u4(xv0, wv0, d0.m0);
                    if (c_rem > 1u) d1.m0 = qwen4_dot2_u4(xv0, wv1, d1.m0);
                    if (c_rem > 2u) d2.m0 = qwen4_dot2_u4(xv0, wv2, d2.m0);
                    if (c_rem > 3u) d3.m0 = qwen4_dot2_u4(xv0, wv3, d3.m0);
                }
            }

            const uint32_t k_start = (NM == 1) ? 32u : 0u;
            if (c_rem == 4u) {
                for (uint32_t k_base = k_start; k_base < r_v4; k_base += 32u) {
                    const uint32_t k_off = k_base + lane;
                    if (k_off < r_v4) {
                        const uint4 hx0 = load_hx(0u, k_off);
                        uint4 hx1 = make_uint4(0u, 0u, 0u, 0u);
                        uint4 hx2 = make_uint4(0u, 0u, 0u, 0u);
                        uint4 hx3 = make_uint4(0u, 0u, 0u, 0u);
                        uint4 hx4 = make_uint4(0u, 0u, 0u, 0u);
                        uint4 hx5 = make_uint4(0u, 0u, 0u, 0u);
                        if constexpr (NM > 1) {
                            if (n_m > 1u) hx1 = load_hx(1u, k_off);
                            if constexpr (NM > 2) {
                                if (n_m > 2u) hx2 = load_hx(2u, k_off);
                            }
                            if constexpr (NM > 3) {
                                if (n_m > 3u) hx3 = load_hx(3u, k_off);
                            }
                            if constexpr (NM > 4) {
                                if (n_m > 4u) hx4 = load_hx(4u, k_off);
                            }
                            if constexpr (NM > 5) {
                                if (n_m > 5u) hx5 = load_hx(5u, k_off);
                            }
                        }
                        const uint4 w0 = qwen4_hc_load_u4<USE_SLC>(up_row0 + k_off);
                        const uint4 w1 = qwen4_hc_load_u4<USE_SLC>(up_row1 + k_off);
                        const uint4 w2 = qwen4_hc_load_u4<USE_SLC>(up_row2 + k_off);
                        const uint4 w3 = qwen4_hc_load_u4<USE_SLC>(up_row3 + k_off);
                        qwen4_accum_m6<NM>(d0, n_m, w0, hx0, hx1, hx2, hx3, hx4, hx5);
                        qwen4_accum_m6<NM>(d1, n_m, w1, hx0, hx1, hx2, hx3, hx4, hx5);
                        qwen4_accum_m6<NM>(d2, n_m, w2, hx0, hx1, hx2, hx3, hx4, hx5);
                        qwen4_accum_m6<NM>(d3, n_m, w3, hx0, hx1, hx2, hx3, hx4, hx5);
                    }
                }
            } else {
                for (uint32_t k_base = k_start; k_base < r_v4; k_base += 32u) {
                    const uint32_t k_off = k_base + lane;
                    if (k_off < r_v4) {
                        const uint4 hx0 = load_hx(0u, k_off);
                        uint4 hx1 = make_uint4(0u, 0u, 0u, 0u);
                        uint4 hx2 = make_uint4(0u, 0u, 0u, 0u);
                        uint4 hx3 = make_uint4(0u, 0u, 0u, 0u);
                        uint4 hx4 = make_uint4(0u, 0u, 0u, 0u);
                        uint4 hx5 = make_uint4(0u, 0u, 0u, 0u);
                        if constexpr (NM > 1) {
                            if (n_m > 1u) hx1 = load_hx(1u, k_off);
                            if constexpr (NM > 2) {
                                if (n_m > 2u) hx2 = load_hx(2u, k_off);
                            }
                            if constexpr (NM > 3) {
                                if (n_m > 3u) hx3 = load_hx(3u, k_off);
                            }
                            if constexpr (NM > 4) {
                                if (n_m > 4u) hx4 = load_hx(4u, k_off);
                            }
                            if constexpr (NM > 5) {
                                if (n_m > 5u) hx5 = load_hx(5u, k_off);
                            }
                        }
                        const uint4 w0 = qwen4_hc_load_u4<USE_SLC>(up_row0 + k_off);
                        const uint4 w1 = (c_rem > 1u) ? qwen4_hc_load_u4<USE_SLC>(up_row1 + k_off) : make_uint4(0u, 0u, 0u, 0u);
                        const uint4 w2 = (c_rem > 2u) ? qwen4_hc_load_u4<USE_SLC>(up_row2 + k_off) : make_uint4(0u, 0u, 0u, 0u);
                        qwen4_accum_m6<NM>(d0, n_m, w0, hx0, hx1, hx2, hx3, hx4, hx5);
                        if (c_rem > 1u) qwen4_accum_m6<NM>(d1, n_m, w1, hx0, hx1, hx2, hx3, hx4, hx5);
                        if (c_rem > 2u) qwen4_accum_m6<NM>(d2, n_m, w2, hx0, hx1, hx2, hx3, hx4, hx5);
                    }
                }
            }

            if constexpr (NM == 1) {
                if (prefetch_next) {
                    const uint32_t next_i = i + total_waves;
                    if (next_i < H && lane_act0) {
                        pw0 = qwen4_hc_load_u4<USE_SLC>(reinterpret_cast<G_CPTR(uint4)>(up_base + (0ull * up_H + next_i) * R) + lane);
                        if (HC > 1u) pw1 = qwen4_hc_load_u4<USE_SLC>(reinterpret_cast<G_CPTR(uint4)>(up_base + (1ull * up_H + next_i) * R) + lane);
                        if (HC > 2u) pw2 = qwen4_hc_load_u4<USE_SLC>(reinterpret_cast<G_CPTR(uint4)>(up_base + (2ull * up_H + next_i) * R) + lane);
                        if (HC > 3u) pw3 = qwen4_hc_load_u4<USE_SLC>(reinterpret_cast<G_CPTR(uint4)>(up_base + (3ull * up_H + next_i) * R) + lane);
                    }
                }
            }

            hix2_wave_sum4_f32(d0.m0, d1.m0, d2.m0, d3.m0);
            if constexpr (NM > 1) {
                if (n_m > 1u) hix2_wave_sum4_f32(d0.m1, d1.m1, d2.m1, d3.m1);
                if constexpr (NM > 2) {
                    if (n_m > 2u) hix2_wave_sum4_f32(d0.m2, d1.m2, d2.m2, d3.m2);
                }
                if constexpr (NM > 3) {
                    if (n_m > 3u) hix2_wave_sum4_f32(d0.m3, d1.m3, d2.m3, d3.m3);
                }
                if constexpr (NM > 4) {
                    if (n_m > 4u) hix2_wave_sum4_f32(d0.m4, d1.m4, d2.m4, d3.m4);
                }
                if constexpr (NM > 5) {
                    if (n_m > 5u) hix2_wave_sum4_f32(d0.m5, d1.m5, d2.m5, d3.m5);
                }
            }

            if (lane < sh_active_lanes && sh_ti < n_m) {
                const float d0_t = (NM == 1) ? d0.m0 : qwen4_m6_pick(d0, sh_ti);
                const float d1_t = (NM == 1) ? d1.m0 : qwen4_m6_pick(d1, sh_ti);
                const float d2_t = (NM == 1) ? d2.m0 : qwen4_m6_pick(d2, sh_ti);
                const float d3_t = (NM == 1) ? d3.m0 : qwen4_m6_pick(d3, sh_ti);
                const float ds_c = (sh_c == 0u) ? d0_t : ((sh_c == 1u) ? d1_t : ((sh_c == 2u) ? d2_t : d3_t));
                const uint32_t c_idx = c0 + sh_c;
                float term = 0.0f;
                if (c_idx < HC) {
                    const float gl = hix2_round_f16_f(ds_c);
                    const float sig = 1.0f / (1.0f + hw_exp2_f32(-gl * HIX2_LOG2E));
                    const float sh_val = hix2_h_bits2f(s_hat_base[(static_cast<uint64_t>(sh_ti) * HC + c_idx) * H_full + i]);
                    term = sig * sh_val;
                }
                const float sum_q = (term + hix2_shfl_xor_f32<1>(term)) +
                                    hix2_shfl_xor_f32<2>(term + hix2_shfl_xor_f32<1>(term));
                if (sh_c == 0u) {
                    lane_mix_acc += sum_q;
                }
            }
        }
        if (lane < sh_active_lanes && sh_ti < n_m && sh_c == 0u) {
            out_base[static_cast<uint64_t>(sh_ti) * H + i] = hix2_f2h_bits(lane_mix_acc * args.inv_hc);
        }
    }
}

template <bool USE_LDS>
__device__ __forceinline__ void qwen4_hc_up_gate_mix_scalar(
    const Hix2Qwen4HcUpGateMixArgs& args,
    uint32_t n_m,
    uint32_t global_wave,
    uint32_t total_waves,
    uint32_t lane,
    uint32_t H_full,
    uint32_t up_H,
    bool can_u32,
    uint16_t (&s_u16)[3072],
    G_CPTR(uint16_t) u_base,
    G_CPTR(uint16_t) up_base,
    G_CPTR(uint16_t) s_hat_base,
    G_PTR(uint16_t) out_base) {
    const uint32_t R = args.r_hc;
    const uint32_t H = args.hidden_size;
    const uint32_t HC = args.hc_count;
    const uint32_t r_pairs = R >> 1;
    const uint32_t* su_u32 = reinterpret_cast<const uint32_t*>(s_u16);
    G_CPTR(uint32_t) u_g32 = reinterpret_cast<G_CPTR(uint32_t)>(u_base);

    auto load_u32 = [&](uint32_t ti, uint32_t p) -> uint32_t {
        if constexpr (USE_LDS) {
            return su_u32[ti * r_pairs + p];
        } else {
            return u_g32[static_cast<uint64_t>(ti) * r_pairs + p];
        }
    };
    auto load_u16 = [&](uint32_t ti, uint32_t p) -> uint16_t {
        if constexpr (USE_LDS) {
            return s_u16[ti * R + p];
        } else {
            return u_base[static_cast<uint64_t>(ti) * R + p];
        }
    };

    for (uint32_t i = global_wave; i < H; i += total_waves) {
        Qwen4M6 mix_acc = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
        for (uint32_t c = 0u; c < HC; ++c) {
            const uint64_t row_idx = static_cast<uint64_t>(c) * up_H + i;
            G_CPTR(uint16_t) up_row = up_base + row_idx * R;
            Qwen4M6 dot_g = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
            if (can_u32 && ((reinterpret_cast<uint64_t>(up_row) & 3ull) == 0ull)) {
                G_CPTR(uint32_t) w_u32 = reinterpret_cast<G_CPTR(uint32_t)>(up_row);
                for (uint32_t p = lane; p < r_pairs; p += 32u) {
                    const uint32_t wv = w_u32[p];
                    dot_g.m0 = hix2_dot2_u32(load_u32(0u, p), wv, dot_g.m0);
                    if (n_m > 1u) dot_g.m1 = hix2_dot2_u32(load_u32(1u, p), wv, dot_g.m1);
                    if (n_m > 2u) dot_g.m2 = hix2_dot2_u32(load_u32(2u, p), wv, dot_g.m2);
                    if (n_m > 3u) dot_g.m3 = hix2_dot2_u32(load_u32(3u, p), wv, dot_g.m3);
                    if (n_m > 4u) dot_g.m4 = hix2_dot2_u32(load_u32(4u, p), wv, dot_g.m4);
                    if (n_m > 5u) dot_g.m5 = hix2_dot2_u32(load_u32(5u, p), wv, dot_g.m5);
                }
            } else {
                for (uint32_t p = lane; p < R; p += 32u) {
                    const float wv = hix2_h_bits2f(up_row[p]);
                    dot_g.m0 += hix2_h_bits2f(load_u16(0u, p)) * wv;
                    if (n_m > 1u) dot_g.m1 += hix2_h_bits2f(load_u16(1u, p)) * wv;
                    if (n_m > 2u) dot_g.m2 += hix2_h_bits2f(load_u16(2u, p)) * wv;
                    if (n_m > 3u) dot_g.m3 += hix2_h_bits2f(load_u16(3u, p)) * wv;
                    if (n_m > 4u) dot_g.m4 += hix2_h_bits2f(load_u16(4u, p)) * wv;
                    if (n_m > 5u) dot_g.m5 += hix2_h_bits2f(load_u16(5u, p)) * wv;
                }
            }
            auto reduce_term = [&](uint32_t ti, float dg_raw, float& acc_out) {
                const float dg = hix2_wave_sum_f32(dg_raw);
                if (lane == 0u) {
                    const float gl = hix2_round_f16_f(dg);
                    const float sig = 1.0f / (1.0f + hw_exp2_f32(-gl * HIX2_LOG2E));
                    const uint64_t sh_off = (static_cast<uint64_t>(ti) * HC + c) * H_full + i;
                    acc_out += sig * hix2_h_bits2f(s_hat_base[sh_off]);
                }
            };
            reduce_term(0u, dot_g.m0, mix_acc.m0);
            if (n_m > 1u) reduce_term(1u, dot_g.m1, mix_acc.m1);
            if (n_m > 2u) reduce_term(2u, dot_g.m2, mix_acc.m2);
            if (n_m > 3u) reduce_term(3u, dot_g.m3, mix_acc.m3);
            if (n_m > 4u) reduce_term(4u, dot_g.m4, mix_acc.m4);
            if (n_m > 5u) reduce_term(5u, dot_g.m5, mix_acc.m5);
        }
        if (lane == 0u) {
            out_base[0ull * H + i] = hix2_f2h_bits(mix_acc.m0 * args.inv_hc);
            if (n_m > 1u) out_base[1ull * H + i] = hix2_f2h_bits(mix_acc.m1 * args.inv_hc);
            if (n_m > 2u) out_base[2ull * H + i] = hix2_f2h_bits(mix_acc.m2 * args.inv_hc);
            if (n_m > 3u) out_base[3ull * H + i] = hix2_f2h_bits(mix_acc.m3 * args.inv_hc);
            if (n_m > 4u) out_base[4ull * H + i] = hix2_f2h_bits(mix_acc.m4 * args.inv_hc);
            if (n_m > 5u) out_base[5ull * H + i] = hix2_f2h_bits(mix_acc.m5 * args.inv_hc);
        }
    }
}

template <bool USE_LDS, bool USE_SLC>
__device__ __forceinline__ void qwen4_hc_up_gate_mix_dispatch_slc(
    const Hix2Qwen4HcUpGateMixArgs& args,
    uint32_t n_m,
    uint32_t global_wave,
    uint32_t total_waves,
    uint32_t lane,
    uint32_t H_full,
    uint32_t up_H,
    uint16_t (&s_u16)[3072],
    G_CPTR(uint4) u_g4,
    G_CPTR(uint16_t) up_base,
    G_CPTR(uint16_t) s_hat_base,
    G_PTR(uint16_t) out_base) {
    if constexpr (USE_LDS) {
        if (n_m == 1u) {
            qwen4_hc_up_gate_mix_v4<1, true, USE_SLC>(args, 1u, global_wave, total_waves, lane, H_full, up_H, s_u16, u_g4, up_base, s_hat_base, out_base);
        } else if (n_m == 2u) {
            qwen4_hc_up_gate_mix_v4<2, true, USE_SLC>(args, 2u, global_wave, total_waves, lane, H_full, up_H, s_u16, u_g4, up_base, s_hat_base, out_base);
        } else if (n_m == 3u) {
            qwen4_hc_up_gate_mix_v4<3, true, USE_SLC>(args, 3u, global_wave, total_waves, lane, H_full, up_H, s_u16, u_g4, up_base, s_hat_base, out_base);
        } else if (n_m == 4u) {
            qwen4_hc_up_gate_mix_v4<4, true, USE_SLC>(args, 4u, global_wave, total_waves, lane, H_full, up_H, s_u16, u_g4, up_base, s_hat_base, out_base);
        } else if (n_m == 5u) {
            qwen4_hc_up_gate_mix_v4<5, true, USE_SLC>(args, 5u, global_wave, total_waves, lane, H_full, up_H, s_u16, u_g4, up_base, s_hat_base, out_base);
        } else {
            qwen4_hc_up_gate_mix_v4<6, true, USE_SLC>(args, 6u, global_wave, total_waves, lane, H_full, up_H, s_u16, u_g4, up_base, s_hat_base, out_base);
        }
    } else {
        if (n_m == 1u) {
            qwen4_hc_up_gate_mix_v4<1, false, USE_SLC>(args, 1u, global_wave, total_waves, lane, H_full, up_H, s_u16, u_g4, up_base, s_hat_base, out_base);
        } else {
            qwen4_hc_up_gate_mix_v4<6, false, USE_SLC>(args, n_m, global_wave, total_waves, lane, H_full, up_H, s_u16, u_g4, up_base, s_hat_base, out_base);
        }
    }
}

template <bool USE_LDS>
__device__ __forceinline__ void qwen4_hc_up_gate_mix_dispatch(
    const Hix2Qwen4HcUpGateMixArgs& args,
    uint32_t n_m,
    uint32_t global_wave,
    uint32_t total_waves,
    uint32_t lane,
    uint32_t H_full,
    uint32_t up_H,
    bool can_v4,
    bool can_u32,
    bool use_slc,
    uint16_t (&s_u16)[3072],
    G_CPTR(uint16_t) u_base,
    G_CPTR(uint4) u_g4,
    G_CPTR(uint16_t) up_base,
    G_CPTR(uint16_t) s_hat_base,
    G_PTR(uint16_t) out_base) {
    if (can_v4) {
        if (use_slc) {
            qwen4_hc_up_gate_mix_dispatch_slc<USE_LDS, true>(args, n_m, global_wave, total_waves, lane, H_full, up_H, s_u16, u_g4, up_base, s_hat_base, out_base);
        } else {
            qwen4_hc_up_gate_mix_dispatch_slc<USE_LDS, false>(args, n_m, global_wave, total_waves, lane, H_full, up_H, s_u16, u_g4, up_base, s_hat_base, out_base);
        }
    } else {
        qwen4_hc_up_gate_mix_scalar<USE_LDS>(args, n_m, global_wave, total_waves, lane, H_full, up_H, can_u32, s_u16, u_base, up_base, s_hat_base, out_base);
    }
}

#if defined(HIX2_RDNA3)
#pragma clang diagnostic push
#pragma clang diagnostic ignored "-Wdeprecated-declarations"
extern "C" __global__ __launch_bounds__(128, 16) __attribute__((amdgpu_num_vgpr(80)))
#pragma clang diagnostic pop
#else
extern "C" __global__ __launch_bounds__(128, 12)
#endif
void hix2_qwen4_hc_up_gate_mix_f16(Hix2Qwen4HcUpGateMixArgs args) {
    alignas(16) __shared__ uint16_t s_u16[3072];
    const uint32_t tid = static_cast<uint32_t>(threadIdx.x);
    const uint32_t wave = tid >> 5;
    const uint32_t lane = tid & 31u;
    const uint32_t m_base = static_cast<uint32_t>(blockIdx.y) * 6u;
    if (m_base >= args.m_tokens) return;
    const uint32_t rem_m = args.m_tokens - m_base;
    const uint32_t n_m = (rem_m < 6u) ? rem_m : 6u;
    const uint32_t global_wave = static_cast<uint32_t>(blockIdx.x) * 4u + wave;
    const uint32_t total_waves = static_cast<uint32_t>(gridDim.x) * 4u;

    const uint32_t R = args.r_hc;
    const uint32_t H = args.hidden_size;
    const bool up_w_is_full = (args.pad & 0x80000000u) != 0u;
    const uint32_t H_full = ((args.pad & 0xFFFFu) != 0u) ? (args.pad & 0xFFFFu) : H;
    const uint32_t h_off = (args.pad >> 16) & 0x7FFFu;
    const uint32_t up_H = up_w_is_full ? H_full : H;
    const uint32_t HC = args.hc_count;
    G_CPTR(uint16_t) u_base = reinterpret_cast<G_CPTR(uint16_t)>(args.hc_u_va) + static_cast<uint64_t>(m_base) * R;
    const bool use_lds = (n_m * R <= 3072u);
    if (use_lds) {
        const uint32_t tot_u = n_m * R;
        for (uint32_t p = tid; p < tot_u; p += 128u) {
            s_u16[p] = u_base[p];
        }
        __syncthreads();
    }

    const bool can_v4 = ((R & 7u) == 0u) && ((args.up_w_va & 15ull) == 0ull) &&
                        (use_lds || ((reinterpret_cast<uint64_t>(u_base) & 15ull) == 0ull));
    const bool can_u32 = ((R & 1u) == 0u) && ((args.up_w_va & 3ull) == 0ull) &&
                         (use_lds || ((reinterpret_cast<uint64_t>(u_base) & 3ull) == 0ull));
    const bool use_slc = (static_cast<uint32_t>(gridDim.y) == 1u);
    G_CPTR(uint4) u_g4 = reinterpret_cast<G_CPTR(uint4)>(u_base);
    G_CPTR(uint16_t) up_base = reinterpret_cast<G_CPTR(uint16_t)>(args.up_w_va) +
                               (up_w_is_full ? static_cast<uint64_t>(h_off) * R : 0ull);
    G_CPTR(uint16_t) s_hat_base = reinterpret_cast<G_CPTR(uint16_t)>(args.s_hat_va) +
                                   static_cast<uint64_t>(m_base) * HC * H_full + h_off;
    G_PTR(uint16_t) out_base = reinterpret_cast<G_PTR(uint16_t)>(args.out_va) +
                               static_cast<uint64_t>(m_base) * H;

    if (use_lds) {
        qwen4_hc_up_gate_mix_dispatch<true>(args, n_m, global_wave, total_waves, lane, H_full, up_H, can_v4, can_u32, use_slc, s_u16, u_base, u_g4, up_base, s_hat_base, out_base);
    } else {
        qwen4_hc_up_gate_mix_dispatch<false>(args, n_m, global_wave, total_waves, lane, H_full, up_H, can_v4, can_u32, use_slc, s_u16, u_base, u_g4, up_base, s_hat_base, out_base);
    }
}

extern "C" __global__ __launch_bounds__(256)
void hix2_qwen4_hc_inj_f16(Hix2Qwen4HcDownSiluInjArgs args) {
    __shared__ float lds_red[4][8];
    __shared__ float lds_one[8];
    const uint32_t t = static_cast<uint32_t>(blockIdx.x);
    if (t >= args.m_tokens || args.inj_w_va == 0ull || args.hc_inj_out_va == 0ull) return;

    const uint32_t tid = static_cast<uint32_t>(threadIdx.x);
    const uint32_t wave = tid >> 5;
    const uint32_t lane = tid & 31u;
    const uint32_t K = args.hch_cols;
    const uint32_t HC = args.hc_count;
    G_CPTR(uint16_t) x_f16 = reinterpret_cast<G_CPTR(uint16_t)>(args.s_hat_va) + static_cast<uint64_t>(t) * K;
    G_PTR(uint16_t) out_f16 = reinterpret_cast<G_PTR(uint16_t)>(args.hc_inj_out_va) + static_cast<uint64_t>(t) * HC;

    if ((K & 7u) == 0u && ((reinterpret_cast<uint64_t>(x_f16) | args.inj_w_va) & 15ull) == 0ull) {
        const uint32_t nv4 = K >> 3;
        G_CPTR(uint4) x4 = reinterpret_cast<G_CPTR(uint4)>(x_f16);
        for (uint32_t c0 = 0u; c0 < HC; c0 += 4u) {
            const uint32_t c_rem = ((HC - c0) < 4u) ? (HC - c0) : 4u;
            G_CPTR(uint4) w0 = reinterpret_cast<G_CPTR(uint4)>(args.inj_w_va) + static_cast<uint64_t>(c0 + 0u) * nv4;
            G_CPTR(uint4) w1 = reinterpret_cast<G_CPTR(uint4)>(args.inj_w_va) + static_cast<uint64_t>(c0 + ((c_rem > 1u) ? 1u : 0u)) * nv4;
            G_CPTR(uint4) w2 = reinterpret_cast<G_CPTR(uint4)>(args.inj_w_va) + static_cast<uint64_t>(c0 + ((c_rem > 2u) ? 2u : 0u)) * nv4;
            G_CPTR(uint4) w3 = reinterpret_cast<G_CPTR(uint4)>(args.inj_w_va) + static_cast<uint64_t>(c0 + ((c_rem > 3u) ? 3u : 0u)) * nv4;
            float d0 = 0.0f, d1 = 0.0f, d2 = 0.0f, d3 = 0.0f;
            for (uint32_t p = tid; p < nv4; p += 256u) {
                const uint4 xv = x4[p];
                const uint4 v0 = w0[p];
                const uint4 v1 = w1[p];
                const uint4 v2 = w2[p];
                const uint4 v3 = w3[p];
                d0 = hix2_dot2_u32(xv.x, v0.x, d0); d0 = hix2_dot2_u32(xv.y, v0.y, d0);
                d0 = hix2_dot2_u32(xv.z, v0.z, d0); d0 = hix2_dot2_u32(xv.w, v0.w, d0);
                d1 = hix2_dot2_u32(xv.x, v1.x, d1); d1 = hix2_dot2_u32(xv.y, v1.y, d1);
                d1 = hix2_dot2_u32(xv.z, v1.z, d1); d1 = hix2_dot2_u32(xv.w, v1.w, d1);
                d2 = hix2_dot2_u32(xv.x, v2.x, d2); d2 = hix2_dot2_u32(xv.y, v2.y, d2);
                d2 = hix2_dot2_u32(xv.z, v2.z, d2); d2 = hix2_dot2_u32(xv.w, v2.w, d2);
                d3 = hix2_dot2_u32(xv.x, v3.x, d3); d3 = hix2_dot2_u32(xv.y, v3.y, d3);
                d3 = hix2_dot2_u32(xv.z, v3.z, d3); d3 = hix2_dot2_u32(xv.w, v3.w, d3);
            }
            hix2_wave_sum4_f32(d0, d1, d2, d3);
            if (lane == 0u) {
                lds_red[0][wave] = d0;
                lds_red[1][wave] = d1;
                lds_red[2][wave] = d2;
                lds_red[3][wave] = d3;
            }
            __syncthreads();
            if (tid < c_rem) {
                float sum = 0.0f;
                #pragma unroll
                for (int w = 0; w < 8; ++w) sum += lds_red[tid][w];
                out_f16[c0 + tid] = hix2_f2h_bits(sum);
            }
            if (c0 + 4u < HC) __syncthreads();
        }
        return;
    }

    for (uint32_t c = 0u; c < HC; ++c) {
        G_CPTR(uint16_t) w_f16 = reinterpret_cast<G_CPTR(uint16_t)>(args.inj_w_va) + static_cast<uint64_t>(c) * K;
        float acc = 0.0f;
        for (uint32_t i = tid; i < K; i += 256u) {
            acc += hix2_h_bits2f(x_f16[i]) * hix2_h_bits2f(w_f16[i]);
        }
        const float sum = hix2_block_sum_256_f32(acc, lds_one);
        if (tid == 0u) out_f16[c] = hix2_f2h_bits(sum);
    }
}

__device__ __forceinline__ hix2_gemm_detail::u32x4 qwen4_mask_f16x8(hix2_gemm_detail::u32x4 v, int rem) {
    if (rem >= 8) return v;
    if (rem <= 0) return hix2_gemm_detail::u32x4{0u, 0u, 0u, 0u};
    #pragma unroll
    for (int w = 0; w < 4; ++w) {
        const int lo = w * 2;
        if (rem <= lo) {
            v[w] = 0u;
        } else if (rem == lo + 1) {
            v[w] &= 0x0000FFFFu;
        }
    }
    return v;
}

__device__ __forceinline__ hix2_gemm_detail::u32x4 qwen4_load_f16x8_byte_off(
    uint64_t base_va,
    uint32_t byte_off,
    int rem) {
    hix2_gemm_detail::u32x4 out{0u, 0u, 0u, 0u};
    G_CPTR(uint16_t) p = reinterpret_cast<G_CPTR(uint16_t)>(base_va + byte_off);
    #pragma unroll
    for (int w = 0; w < 4; ++w) {
        const uint32_t lo = (w * 2 < rem) ? static_cast<uint32_t>(p[w * 2]) : 0u;
        const uint32_t hi = (w * 2 + 1 < rem) ? static_cast<uint32_t>(p[w * 2 + 1]) : 0u;
        out[w] = lo | (hi << 16);
    }
    return out;
}

template <class P>
__device__ __forceinline__ void qwen4_hc_up_gate_mix_tiled_run(
    const Hix2Qwen4HcUpGateMixArgs& args) {
    const int M = static_cast<int>(args.m_tokens);
    const int H = static_cast<int>(args.hidden_size);
    const bool up_w_is_full = (args.pad & 0x80000000u) != 0u;
    const int h_off = static_cast<int>((args.pad >> 16) & 0x7FFFu);
    const int h_full = ((args.pad & 0xFFFFu) != 0u) ? static_cast<int>(args.pad & 0xFFFFu) : H;
    const int HC = static_cast<int>(args.hc_count);
    const int K = static_cast<int>(args.r_hc);
    if (M <= 0 || H <= 0 || HC <= 0 || K <= 0) return;

    const int m0 = static_cast<int>(blockIdx.x) * P::BM;
    const int n0 = static_cast<int>(blockIdx.y) * P::BN;
    if (m0 >= M || n0 >= H) return;

    const int nk = (K + P::BK - 1) / P::BK;
    const bool k_tail = (K & (P::BK - 1)) != 0;
    const bool k_sub8 = (K & 7) != 0;
    const bool can_buf = ((K & 1) == 0) && (((args.hc_u_va | args.up_w_va) & 3ull) == 0ull);
    __shared__ __attribute__((aligned(16))) char lds[P::LDS_BYTES];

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
#if defined(HIX2_RDNA3)
    const bool wave_live = (m0 + wm * (P::BM / P::MWAVES) < M) && (n0 + wn * (P::BN / P::NWAVES) < H);
#else
    const int w0 = __builtin_amdgcn_readfirstlane(tid) & ~31;
    const bool wave_live = (m0 + w0 / P::TX < M) && (n0 + ((P::TX >= 32) ? (w0 % P::TX) : 0) < H);
#endif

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
        const int grow = ((n0 + row) < (H - 1)) ? (n0 + row) : (H - 1);
        boff[v] = static_cast<uint32_t>((grow * K + (c % P::CPR) * P::CH) * 2);
    }

    const auto rsa = hix2_kir::kir_make_buffer_rsrc(
        args.hc_u_va, static_cast<uint32_t>(M) * static_cast<uint32_t>(K) * 2u);
    hix2_gemm_detail::u32x4 ra[P::A_PER_T], rb[P::B_PER_T];

    hix2_kir::KirMmaTile<P, true> acc;
    hix2_kir::KirMmaTile<P, true> mix_acc;
    mix_acc.zero();

    G_CPTR(uint16_t) s_hat_base = reinterpret_cast<G_CPTR(uint16_t)>(args.s_hat_va) + h_off;
    G_PTR(uint16_t) out_base = reinterpret_cast<G_PTR(uint16_t)>(args.out_va);

    for (int hc = 0; hc < HC; ++hc) {
        acc.zero();
        const uint64_t up_c_va = args.up_w_va +
            (static_cast<uint64_t>(hc) * static_cast<uint64_t>(up_w_is_full ? h_full : H) +
             (up_w_is_full ? static_cast<uint64_t>(h_off) : 0ull)) *
            static_cast<uint64_t>(K) * 2ull;
        const auto rsw = hix2_kir::kir_make_buffer_rsrc(
            up_c_va, static_cast<uint32_t>(H) * static_cast<uint32_t>(K) * 2u);

        hix2_kir::kir_run_k_loop<64, P::NBUF>(
            0,
            nk,
            [&](int kt) {
                if (can_buf) {
                    hix2_kir::kir_load_tile_ab<P, 0, 0, true>(rsa, rsw, aoff, boff, ra, rb, tid, kt, K, k_tail);
                    if (k_sub8 && kt + 1 == nk) {
                        #pragma unroll
                        for (int v = 0; v < P::A_PER_T; ++v) {
                            const int kc = ((tid + v * P::T) % P::CPR) * P::CH;
                            ra[v] = qwen4_mask_f16x8(ra[v], K - (kt * P::BK + kc));
                        }
                        #pragma unroll
                        for (int v = 0; v < P::B_PER_T; ++v) {
                            const int kc = ((tid + v * P::T) % P::CPR) * P::CH;
                            rb[v] = qwen4_mask_f16x8(rb[v], K - (kt * P::BK + kc));
                        }
                    }
                } else {
                    const uint32_t kb = static_cast<uint32_t>(kt * P::BK * 2);
                    #pragma unroll
                    for (int v = 0; v < P::A_PER_T; ++v) {
                        if (P::A_PER_T * P::T == P::A_CHUNKS || tid + v * P::T < P::A_CHUNKS) {
                            const int kc = ((tid + v * P::T) % P::CPR) * P::CH;
                            ra[v] = qwen4_load_f16x8_byte_off(args.hc_u_va, aoff[v] + kb, K - (kt * P::BK + kc));
                        }
                    }
                    #pragma unroll
                    for (int v = 0; v < P::B_PER_T; ++v) {
                        if (P::B_PER_T * P::T == P::B_CHUNKS || tid + v * P::T < P::B_CHUNKS) {
                            const int kc = ((tid + v * P::T) % P::CPR) * P::CH;
                            rb[v] = qwen4_load_f16x8_byte_off(up_c_va, boff[v] + kb, K - (kt * P::BK + kc));
                        }
                    }
                }
            },
            [&](int buf) { hix2_kir::kir_store_tile_ab_lds<P>(lds, buf, ra, rb, tid); },
            [&](int buf) {
                if (!wave_live) return;
                const char* as = lds + buf * P::STAGE * 2;
                const char* bs = as + P::A_LDS * 2;
                acc.compute_stage(as, bs, wm, wn, l16, ty, tx, swa, swb);
            });

        acc.for_each_with(mix_acc, M, H, m0, n0, wm, wn, lane, tx, ty,
            [&](int row, int col, float g, float m_acc) -> float {
                const float gl = hix2_round_f16_f(g);
                const float sig = 1.0f / (1.0f + hw_exp2_f32(-gl * HIX2_LOG2E));
                const uint64_t sh_off = (static_cast<uint64_t>(row) * HC + hc) * h_full + col;
                return m_acc + sig * hix2_h_bits2f(s_hat_base[sh_off]);
            });
        if (hc + 1 < HC) __syncthreads();
    }

    mix_acc.for_each_elem(M, H, m0, n0, wm, wn, lane, tx, ty, [&](int row, int col, float v) {
        out_base[static_cast<uint64_t>(row) * H + col] = hix2_f2h_bits(v * args.inv_hc);
    });
}

using HcUp32x64 = hix2_gemm_detail::GemmDesign<32, 64, 32, 4, 4, 2, 0, 0, true, 1, 2>;
using HcUp64x64 = hix2_gemm_detail::GemmDesign<64, 64, 32, 8, 4, 2, 0, 0, true, 1, 2>;

#if defined(HIX2_RDNA3)
extern "C" __global__ __launch_bounds__(HcUp32x64::T, 4)
#else
extern "C" __global__ __launch_bounds__(HcUp32x64::T, 8)
#endif
void hix2_qwen4_hc_up_gate_mix_32x64_f16(Hix2Qwen4HcUpGateMixArgs args) {
    qwen4_hc_up_gate_mix_tiled_run<HcUp32x64>(args);
}

extern "C" __global__ __launch_bounds__(HcUp64x64::T)
void hix2_qwen4_hc_up_gate_mix_64x64_f16(Hix2Qwen4HcUpGateMixArgs args) {
    qwen4_hc_up_gate_mix_tiled_run<HcUp64x64>(args);
}
