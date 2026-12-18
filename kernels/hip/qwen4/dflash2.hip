#include "hix2_abi.h"
#include "hix2_common.h"
#include "hix2_kir_chain.h"
#include "hix2_kir_w8.h"
#include "hix2_p2p_common.h"
#include "hix2_qwen4.h"

namespace {

__device__ __forceinline__ float dflash2_silu_f32(float x) {
    return hix2_kir_w8::silu_f32(x);
}

__device__ __forceinline__ float dflash2_tanh_f32(float x) {
    if (x > 10.0f) return 1.0f;
    if (x < -10.0f) return -1.0f;
    return 1.0f - 2.0f / (hw_exp2_f32((2.0f * HIX2_LOG2E) * x) + 1.0f);
}

__device__ __forceinline__ float dflash2_block_sum_64_f32(float v, int wave, int lane, float* s_red) {
    v = hix2_wave_sum_f32(v);
    if (lane == 0) s_red[wave] = v;
    __syncthreads();
    const float tot = s_red[0] + s_red[1];
    __syncthreads();
    return tot;
}

}  // namespace

// ---------------------------------------------------------------------------
// 1. Target HC stream mean capture: out[t, aux_slot, h] = mean_c(s[t, c, h])
//    Grid: (m_tokens, 1, 1), Block: (256, 1, 1)
// ---------------------------------------------------------------------------
static __device__ __forceinline__ void hix2_dflash2_hc_mean_f16_body(
    Hix2Dflash2HcMeanArgs args) {
    const uint32_t t = static_cast<uint32_t>(blockIdx.x);
    if (t < args.m_tokens && args.hidden_size != 0u && args.hc_count != 0u) {
        const uint32_t tid = static_cast<uint32_t>(threadIdx.x);
        const uint32_t H = args.hidden_size;
        const uint32_t HC = args.hc_count;
        const float inv_hc = 1.0f / static_cast<float>(HC);

        G_CPTR(uint16_t) s_tok = reinterpret_cast<G_CPTR(uint16_t)>(args.s_va) +
                                 static_cast<uint64_t>(t) * HC * H;
        G_PTR(uint16_t) out_tok = reinterpret_cast<G_PTR(uint16_t)>(args.out_va) +
                                  (static_cast<uint64_t>(t) * args.num_aux + args.aux_slot) * H;

        if ((H & 7u) == 0u &&
            (((reinterpret_cast<uint64_t>(s_tok) | reinterpret_cast<uint64_t>(out_tok)) & 15ull) == 0ull)) {
            const uint32_t nv4 = H >> 3;
            G_PTR(uint4) o4 = reinterpret_cast<G_PTR(uint4)>(out_tok);
            for (uint32_t i = tid; i < nv4; i += 256u) {
                float acc[8] = { 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f };
                for (uint32_t c = 0u; c < HC; ++c) {
                    const uint4 v4 = reinterpret_cast<G_CPTR(uint4)>(s_tok + static_cast<uint64_t>(c) * H)[i];
                    const uint32_t w[4] = { v4.x, v4.y, v4.z, v4.w };
                    #pragma unroll
                    for (int p = 0; p < 4; ++p) {
                        float a, b;
                        hix2_unpack_h2_word(w[p], a, b);
                        acc[2 * p + 0] += a;
                        acc[2 * p + 1] += b;
                    }
                }
                uint32_t ow[4];
                #pragma unroll
                for (int p = 0; p < 4; ++p) {
                    ow[p] = hix2_pack_h2_sat_bits(acc[2 * p + 0] * inv_hc, acc[2 * p + 1] * inv_hc);
                }
                o4[i] = make_uint4(ow[0], ow[1], ow[2], ow[3]);
            }
        } else {
            for (uint32_t i = tid; i < H; i += 256u) {
                float acc = 0.0f;
                for (uint32_t c = 0u; c < HC; ++c) {
                    acc += hix2_h_bits2f(s_tok[static_cast<uint64_t>(c) * H + i]);
                }
                out_tok[i] = hix2_f2h_sat_bits(acc * inv_hc);
            }
        }
    }
}
HIX2_KIR_CHAIN_KERNEL(hix2_dflash2_hc_mean_f16, 256, Hix2Dflash2HcMeanArgs, hix2_dflash2_hc_mean_f16_body)

// ---------------------------------------------------------------------------
// 2. Embed -> FP32 residual + standard RMSNorm FP16 out
//    Grid: (m_tokens, 1, 1), Block: (256, 1, 1)
// ---------------------------------------------------------------------------
static __device__ __forceinline__ void hix2_dflash2_embed_rmsnorm_f16_body(
    Hix2Dflash2EmbedRmsNormArgs args) {
    __shared__ float lds_red[8];
    const uint32_t t = static_cast<uint32_t>(blockIdx.x);
    const uint32_t tid = static_cast<uint32_t>(threadIdx.x);
    const uint32_t H = args.hidden_size;
    if (t < args.m_tokens && H != 0u) {
        G_CPTR(uint16_t) emb = reinterpret_cast<G_CPTR(uint16_t)>(args.embed_va) + static_cast<uint64_t>(t) * H;
        G_CPTR(uint16_t) nw = reinterpret_cast<G_CPTR(uint16_t)>(args.norm_w_va);
        G_PTR(float) resid = reinterpret_cast<G_PTR(float)>(args.resid_f32_va) + static_cast<uint64_t>(t) * H;
        G_PTR(uint16_t) out = reinterpret_cast<G_PTR(uint16_t)>(args.out_f16_va) + static_cast<uint64_t>(t) * H;

        float sq = 0.0f;
        for (uint32_t i = tid; i < H; i += 256u) {
            const float r = hix2_h_bits2f(emb[i]) * args.scale;
            resid[i] = r;
            sq += r * r;
        }
        const float inv_rms = rsqrtf(hix2_block_sum_256_f32(sq, lds_red) / static_cast<float>(H) + args.eps);
        for (uint32_t i = tid; i < H; i += 256u) {
            const float r = resid[i];
            out[i] = hix2_f2h_sat_bits((r * inv_rms) * hix2_h_bits2f(nw[i]));
        }
    }
}
HIX2_KIR_CHAIN_KERNEL(hix2_dflash2_embed_rmsnorm_f16, 256, Hix2Dflash2EmbedRmsNormArgs, hix2_dflash2_embed_rmsnorm_f16_body)

// ---------------------------------------------------------------------------
// 3. Standard RMSNorm (FP16 or FP32 in -> FP16 out): y = (x / rms(x)) * w
//    Grid: (m_tokens, 1, 1), Block: (256, 1, 1)
// ---------------------------------------------------------------------------
static __device__ __forceinline__ void hix2_dflash2_rmsnorm_f16_body(
    Hix2Dflash2RmsNormArgs args) {
    __shared__ float lds_red[8];
    const uint32_t t = static_cast<uint32_t>(blockIdx.x);
    const uint32_t tid = static_cast<uint32_t>(threadIdx.x);
    const uint32_t H = args.hidden_size;
    if (t < args.m_tokens && H != 0u) {
        G_CPTR(uint16_t) nw = reinterpret_cast<G_CPTR(uint16_t)>(args.norm_w_va);
        G_PTR(uint16_t) out = reinterpret_cast<G_PTR(uint16_t)>(args.out_f16_va) + static_cast<uint64_t>(t) * H;

        float sq = 0.0f;
        if (args.x_is_f32 != 0u) {
            G_CPTR(float) xf = reinterpret_cast<G_CPTR(float)>(args.x_va) + static_cast<uint64_t>(t) * H;
            for (uint32_t i = tid; i < H; i += 256u) {
                const float v = xf[i];
                sq += v * v;
            }
            const float inv_rms = rsqrtf(hix2_block_sum_256_f32(sq, lds_red) / static_cast<float>(H) + args.eps);
            for (uint32_t i = tid; i < H; i += 256u) {
                out[i] = hix2_f2h_sat_bits((xf[i] * inv_rms) * hix2_h_bits2f(nw[i]));
            }
        } else {
            G_CPTR(uint16_t) xh = reinterpret_cast<G_CPTR(uint16_t)>(args.x_va) + static_cast<uint64_t>(t) * H;
            for (uint32_t i = tid; i < H; i += 256u) {
                const float v = hix2_h_bits2f(xh[i]);
                sq += v * v;
            }
            const float inv_rms = rsqrtf(hix2_block_sum_256_f32(sq, lds_red) / static_cast<float>(H) + args.eps);
            for (uint32_t i = tid; i < H; i += 256u) {
                out[i] = hix2_f2h_sat_bits((hix2_h_bits2f(xh[i]) * inv_rms) * hix2_h_bits2f(nw[i]));
            }
        }
    }
}
HIX2_KIR_CHAIN_KERNEL(hix2_dflash2_rmsnorm_f16, 256, Hix2Dflash2RmsNormArgs, hix2_dflash2_rmsnorm_f16_body)

// ---------------------------------------------------------------------------
// 4. Fused FP32 residual add + standard RMSNorm -> FP16 out
//    Grid: (m_tokens, 1, 1), Block: (256, 1, 1)
// ---------------------------------------------------------------------------
static __device__ __forceinline__ void hix2_dflash2_add_rmsnorm_f32_to_f16_body(
    Hix2Dflash2AddRmsNormArgs args) {
    __shared__ float lds_red[8];
    const uint32_t t = static_cast<uint32_t>(blockIdx.x);
    const uint32_t tid = static_cast<uint32_t>(threadIdx.x);
    const uint32_t H = args.hidden_size;
    if (t < args.m_tokens && H != 0u) {
        G_CPTR(float) delta = reinterpret_cast<G_CPTR(float)>(args.delta_f32_va) + static_cast<uint64_t>(t) * H;
        G_PTR(float) resid = reinterpret_cast<G_PTR(float)>(args.resid_f32_va) + static_cast<uint64_t>(t) * H;
        G_CPTR(uint16_t) nw = reinterpret_cast<G_CPTR(uint16_t)>(args.norm_w_va);
        G_PTR(uint16_t) out = reinterpret_cast<G_PTR(uint16_t)>(args.out_f16_va) + static_cast<uint64_t>(t) * H;

        float sq = 0.0f;
        for (uint32_t i = tid; i < H; i += 256u) {
            const float r = resid[i] + delta[i];
            resid[i] = r;
            sq += r * r;
        }
        const float inv_rms = rsqrtf(hix2_block_sum_256_f32(sq, lds_red) / static_cast<float>(H) + args.eps);
        for (uint32_t i = tid; i < H; i += 256u) {
            const float r = resid[i];
            out[i] = hix2_f2h_sat_bits((r * inv_rms) * hix2_h_bits2f(nw[i]));
        }
    }
}
HIX2_KIR_CHAIN_KERNEL(hix2_dflash2_add_rmsnorm_f32_to_f16, 256, Hix2Dflash2AddRmsNormArgs, hix2_dflash2_add_rmsnorm_f32_to_f16_body)

// ---------------------------------------------------------------------------
// 5. Wave32 W8A16 Dense GEMM (M tiled by 8, SLC streaming W)
//    Grid: ((n_rows + 3)/4, (m_tokens + 7)/8, 1), Block: (128, 1, 1)
// ---------------------------------------------------------------------------
static __device__ __forceinline__ void hix2_dflash2_w8_gemm_body(
    Hix2Dflash2W8GemmArgs args) {
    const uint32_t tid = static_cast<uint32_t>(threadIdx.x);
    const uint32_t wave = tid >> 5;
    const uint32_t lane = tid & 31u;
    const uint32_t r = static_cast<uint32_t>(blockIdx.x) * 4u + wave;
    const uint32_t m_base = static_cast<uint32_t>(blockIdx.y) * 8u;
    if (r < args.n_rows && m_base < args.m_tokens) {
        const uint32_t rem_m = args.m_tokens - m_base;
        const uint32_t m_cnt = (rem_m < 8u) ? rem_m : 8u;

        G_CPTR(uint16_t) x_ptr = reinterpret_cast<G_CPTR(uint16_t)>(args.x_va) + static_cast<uint64_t>(m_base) * args.ldx;
        G_CPTR(uint8_t) w_row = reinterpret_cast<G_CPTR(uint8_t)>(args.w_u8_va) + static_cast<uint64_t>(r) * args.k_cols;
        const float scale = reinterpret_cast<G_CPTR(float)>(args.w_scale_va)[r];

        float acc[8] = { 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f };
        uint4 w4_cur = make_uint4(0u, 0u, 0u, 0u);
        if (lane * 16u + 16u <= args.k_cols) {
            w4_cur = hix2_load_uint4_slc(reinterpret_cast<G_CPTR(uint4)>(w_row + lane * 16u), 1u);
        }
        for (uint32_t c = 0u; c < args.k_cols; c += 512u) {
            const uint32_t col = c + lane * 16u;
            const uint32_t col_nxt = col + 512u;
            if (col + 16u <= args.k_cols) {
                uint4 w4_nxt = make_uint4(0u, 0u, 0u, 0u);
                if (col_nxt + 16u <= args.k_cols) {
                    w4_nxt = hix2_load_uint4_slc(reinterpret_cast<G_CPTR(uint4)>(w_row + col_nxt), 1u);
                }
                #pragma unroll
                for (uint32_t m = 0u; m < 8u; ++m) {
                    if (m < m_cnt) {
                        G_CPTR(uint4) x4 = reinterpret_cast<G_CPTR(uint4)>(x_ptr + static_cast<uint64_t>(m) * args.ldx + col);
                        acc[m] = hix2_kir_w8::dot_w8_u4_x2(w4_cur, x4[0], x4[1], acc[m]);
                    }
                }
                w4_cur = w4_nxt;
            } else if (col < args.k_cols) {
                for (uint32_t k = col; k < args.k_cols; ++k) {
                    const float wv = static_cast<float>(static_cast<int32_t>(w_row[k]) - 128);
                    #pragma unroll
                    for (uint32_t m = 0u; m < 8u; ++m) {
                        if (m < m_cnt) {
                            acc[m] += wv * hix2_h_bits2f(x_ptr[static_cast<uint64_t>(m) * args.ldx + k]);
                        }
                    }
                }
            }
        }

        #pragma unroll
        for (uint32_t m = 0u; m < 8u; ++m) {
            if (m < m_cnt) {
                const float sum = hix2_wave_sum_f32(acc[m]) * scale;
                if (lane == 0u) {
                    const uint64_t idx = static_cast<uint64_t>(m_base + m) * args.ldo + r;
                    if (args.out_is_f32 != 0u) {
                        reinterpret_cast<G_PTR(float)>(args.out_va)[idx] = sum;
                    } else {
                        reinterpret_cast<G_PTR(uint16_t)>(args.out_va)[idx] = hix2_f2h_sat_bits(sum);
                    }
                }
            }
        }
    }
}
HIX2_KIR_CHAIN_KERNEL(hix2_dflash2_w8_gemm, 128, Hix2Dflash2W8GemmArgs, hix2_dflash2_w8_gemm_body)

// ---------------------------------------------------------------------------
// 6. Wave32 FP16 Dense GEMM (M tiled by 8, SLC streaming W)
//    Grid: ((n_rows + 3)/4, (m_tokens + 7)/8, 1), Block: (128, 1, 1)
// ---------------------------------------------------------------------------
static __device__ __forceinline__ void hix2_dflash2_f16_gemm_body(
    Hix2Dflash2F16GemmArgs args) {
    const uint32_t tid = static_cast<uint32_t>(threadIdx.x);
    const uint32_t wave = tid >> 5;
    const uint32_t lane = tid & 31u;
    const uint32_t r = static_cast<uint32_t>(blockIdx.x) * 4u + wave;
    const uint32_t m_base = static_cast<uint32_t>(blockIdx.y) * 8u;
    if (r < args.n_rows && m_base < args.m_tokens) {
        const uint32_t rem_m = args.m_tokens - m_base;
        const uint32_t m_cnt = (rem_m < 8u) ? rem_m : 8u;

        G_CPTR(uint16_t) x_ptr = reinterpret_cast<G_CPTR(uint16_t)>(args.x_va) + static_cast<uint64_t>(m_base) * args.ldx;
        G_CPTR(uint16_t) w_row = reinterpret_cast<G_CPTR(uint16_t)>(args.w_va) + static_cast<uint64_t>(r) * args.k_cols;

        float acc[8] = { 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f };
        for (uint32_t c = 0u; c < args.k_cols; c += 256u) {
            const uint32_t col = c + lane * 8u;
            if (col + 8u <= args.k_cols) {
                const uint4 w4 = hix2_load_uint4_slc(reinterpret_cast<G_CPTR(uint4)>(w_row + col), 1u);
                #pragma unroll
                for (uint32_t m = 0u; m < 8u; ++m) {
                    if (m < m_cnt) {
                        const uint4 x4 = *reinterpret_cast<G_CPTR(uint4)>(x_ptr + static_cast<uint64_t>(m) * args.ldx + col);
                        acc[m] = hix2_kir_w8::dot_f16_u4(w4, x4, acc[m]);
                    }
                }
            } else if (col < args.k_cols) {
                for (uint32_t k = col; k < args.k_cols; ++k) {
                    const float wv = hix2_h_bits2f(w_row[k]);
                    #pragma unroll
                    for (uint32_t m = 0u; m < 8u; ++m) {
                        if (m < m_cnt) {
                            acc[m] += wv * hix2_h_bits2f(x_ptr[static_cast<uint64_t>(m) * args.ldx + k]);
                        }
                    }
                }
            }
        }

        #pragma unroll
        for (uint32_t m = 0u; m < 8u; ++m) {
            if (m < m_cnt) {
                const float sum = hix2_wave_sum_f32(acc[m]);
                if (lane == 0u) {
                    const uint64_t idx = static_cast<uint64_t>(m_base + m) * args.ldo + r;
                    if (args.out_is_f32 != 0u) {
                        reinterpret_cast<G_PTR(float)>(args.out_va)[idx] = sum;
                    } else {
                        reinterpret_cast<G_PTR(uint16_t)>(args.out_va)[idx] = hix2_f2h_sat_bits(sum);
                    }
                }
            }
        }
    }
}
HIX2_KIR_CHAIN_KERNEL(hix2_dflash2_f16_gemm, 128, Hix2Dflash2F16GemmArgs, hix2_dflash2_f16_gemm_body)

// ---------------------------------------------------------------------------
// 7. Two-Tap Grouped Dynamic Conv (causal within block_size=8, FP32 accum)
//    Grid: (m_tokens, 1, 1), Block: (256, 1, 1)
// ---------------------------------------------------------------------------
static __device__ __forceinline__ void hix2_dflash2_grouped_conv_f16_body(
    Hix2Dflash2GroupedConvArgs args) {
    const uint32_t row = static_cast<uint32_t>(blockIdx.x);
    if (row < args.m_tokens && args.hidden_size != 0u && args.group_size != 0u) {
        const uint32_t tid = static_cast<uint32_t>(threadIdx.x);
        const uint32_t H = args.hidden_size;
        const uint32_t num_groups = H / args.group_size;
        const uint32_t pos = row % args.block_size;

        G_CPTR(uint16_t) x_cur = reinterpret_cast<G_CPTR(uint16_t)>(args.x_va) + static_cast<uint64_t>(row) * H;
        G_CPTR(uint16_t) x_prev = (pos >= 1u)
            ? (reinterpret_cast<G_CPTR(uint16_t)>(args.x_va) + static_cast<uint64_t>(row - 1u) * H)
            : x_cur;
        G_CPTR(uint16_t) delta_row = reinterpret_cast<G_CPTR(uint16_t)>(args.delta_va) +
                                     static_cast<uint64_t>(row) * args.delta_stride + args.delta_side_off;
        G_CPTR(uint16_t) base0 = reinterpret_cast<G_CPTR(uint16_t)>(args.base_va);
        G_CPTR(uint16_t) base1 = base0 + H;

        for (uint32_t ch = tid; ch < H; ch += 256u) {
            const uint32_t grp = ch / args.group_size;
            const float c0 = hix2_h_bits2f(base0[ch]) + hix2_h_bits2f(delta_row[grp]);
            float acc = c0 * hix2_h_bits2f(x_cur[ch]);
            if (pos >= 1u) {
                const float c1 = hix2_h_bits2f(base1[ch]) + hix2_h_bits2f(delta_row[num_groups + grp]);
                acc += c1 * hix2_h_bits2f(x_prev[ch]);
            }
            const uint64_t out_idx = static_cast<uint64_t>(row) * H + ch;
            if (args.out_is_f32 != 0u) {
                reinterpret_cast<G_PTR(float)>(args.out_va)[out_idx] = acc;
            } else {
                reinterpret_cast<G_PTR(uint16_t)>(args.out_va)[out_idx] = hix2_f2h_sat_bits(acc);
            }
        }
    }
}
HIX2_KIR_CHAIN_KERNEL(hix2_dflash2_grouped_conv_f16, 256, Hix2Dflash2GroupedConvArgs, hix2_dflash2_grouped_conv_f16_body)

__device__ __forceinline__ uint32_t dflash2_pack_h2_sat(float lo, float hi) {
    return static_cast<uint32_t>(hix2_f2h_sat_bits(lo)) |
           (static_cast<uint32_t>(hix2_f2h_sat_bits(hi)) << 16);
}

__device__ __forceinline__ uint32_t dflash2_eval_conv_h2_fast(
    uint32_t xc,
    uint32_t xp,
    uint32_t b0,
    uint32_t b1,
    float d0,
    float d1,
    bool has_prev) {
    float x0, x1, w0_0, w0_1;
    hix2_unpack_h2_word(xc, x0, x1);
    hix2_unpack_h2_word(b0, w0_0, w0_1);
    float a0 = (w0_0 + d0) * x0;
    float a1 = (w0_1 + d0) * x1;
    if (has_prev) {
        float p0, p1, w1_0, w1_1;
        hix2_unpack_h2_word(xp, p0, p1);
        hix2_unpack_h2_word(b1, w1_0, w1_1);
        a0 += (w1_0 + d1) * p0;
        a1 += (w1_1 + d1) * p1;
    }
    return dflash2_pack_h2_sat(a0, a1);
}

__device__ __forceinline__ uint32_t dflash2_eval_conv_h2_slow(
    uint32_t xc,
    uint32_t xp,
    uint32_t b0,
    uint32_t b1,
    G_CPTR(uint16_t) delta_row,
    uint32_t ch0,
    uint32_t group_size,
    uint32_t num_groups,
    bool has_prev) {
    const uint32_t g0 = ch0 / group_size;
    const uint32_t g1 = (ch0 + 1u) / group_size;
    float x0, x1, w0_0, w0_1;
    hix2_unpack_h2_word(xc, x0, x1);
    hix2_unpack_h2_word(b0, w0_0, w0_1);
    float a0 = (w0_0 + hix2_h_bits2f(delta_row[g0])) * x0;
    float a1 = (w0_1 + hix2_h_bits2f(delta_row[g1])) * x1;
    if (has_prev) {
        float p0, p1, w1_0, w1_1;
        hix2_unpack_h2_word(xp, p0, p1);
        hix2_unpack_h2_word(b1, w1_0, w1_1);
        a0 += (w1_0 + hix2_h_bits2f(delta_row[num_groups + g0])) * p0;
        a1 += (w1_1 + hix2_h_bits2f(delta_row[num_groups + g1])) * p1;
    }
    return dflash2_pack_h2_sat(a0, a1);
}

__device__ __forceinline__ uint2 dflash2_load_uint2_slc(G_CPTR(uint2) __restrict__ p) {
    using v2u32 = uint32_t __attribute__((ext_vector_type(2)));
    const v2u32 v = __builtin_nontemporal_load(reinterpret_cast<G_CPTR(v2u32)>(p));
    return make_uint2(v[0], v[1]);
}

__device__ __forceinline__ void dflash2_eval_conv_row_to_lds(
    uint32_t m_idx,
    uint32_t row,
    uint32_t lane,
    uint32_t col,
    uint32_t block_size,
    uint32_t group_size,
    uint32_t num_groups,
    uint32_t ldx,
    uint32_t delta_stride,
    bool fast_grp,
    uint4 b0,
    uint4 b1,
    G_CPTR(uint16_t) x_ptr,
    G_CPTR(uint16_t) delta_base,
    uint32_t s_conv[8][128]) {
    const uint32_t lds_off = lane * 4u;
    const bool has_prev = ((row % block_size) >= 1u);
    const uint4 xc = *reinterpret_cast<G_CPTR(uint4)>(x_ptr + static_cast<uint64_t>(row) * ldx + col);
    uint4 xp = make_uint4(0u, 0u, 0u, 0u);
    if (has_prev) {
        xp = *reinterpret_cast<G_CPTR(uint4)>(x_ptr + static_cast<uint64_t>(row - 1u) * ldx + col);
    }
    G_CPTR(uint16_t) delta_row = delta_base + static_cast<uint64_t>(row) * delta_stride;
    const uint32_t xc_w[4] = { xc.x, xc.y, xc.z, xc.w };
    const uint32_t xp_w[4] = { xp.x, xp.y, xp.z, xp.w };
    const uint32_t b0_w[4] = { b0.x, b0.y, b0.z, b0.w };
    const uint32_t b1_w[4] = { b1.x, b1.y, b1.z, b1.w };
    if (fast_grp) {
        const uint32_t grp = col / group_size;
        const float d0 = hix2_h_bits2f(delta_row[grp]);
        const float d1 = has_prev ? hix2_h_bits2f(delta_row[num_groups + grp]) : 0.0f;
        #pragma unroll
        for (uint32_t j = 0u; j < 4u; ++j) {
            s_conv[m_idx][lds_off + j] = dflash2_eval_conv_h2_fast(
                xc_w[j], xp_w[j], b0_w[j], b1_w[j], d0, d1, has_prev);
        }
    } else {
        #pragma unroll
        for (uint32_t j = 0u; j < 4u; ++j) {
            s_conv[m_idx][lds_off + j] = dflash2_eval_conv_h2_slow(
                xc_w[j], xp_w[j], b0_w[j], b1_w[j], delta_row, col + 2u * j, group_size, num_groups, has_prev);
        }
    }
}

__device__ __forceinline__ void dflash2_fill_conv_lds(
    uint32_t wave,
    uint32_t lane,
    uint32_t m_base,
    uint32_t m_cnt,
    uint32_t block_size,
    uint32_t group_size,
    uint32_t num_groups,
    uint32_t c,
    uint32_t ldx,
    uint32_t delta_stride,
    bool fast_grp,
    G_CPTR(uint16_t) x_ptr,
    G_CPTR(uint16_t) delta_base,
    G_CPTR(uint16_t) base0,
    G_CPTR(uint16_t) base1,
    uint32_t s_conv[8][128]) {
    const uint32_t col = c + lane * 8u;
    const uint4 b0 = *reinterpret_cast<G_CPTR(uint4)>(base0 + col);
    const uint4 b1 = *reinterpret_cast<G_CPTR(uint4)>(base1 + col);
    if (wave < m_cnt) {
        dflash2_eval_conv_row_to_lds(
            wave, m_base + wave, lane, col, block_size, group_size, num_groups,
            ldx, delta_stride, fast_grp, b0, b1, x_ptr, delta_base, s_conv);
    }
    if (wave + 4u < m_cnt) {
        dflash2_eval_conv_row_to_lds(
            wave + 4u, m_base + wave + 4u, lane, col, block_size, group_size, num_groups,
            ldx, delta_stride, fast_grp, b0, b1, x_ptr, delta_base, s_conv);
    }
    __syncthreads();
}

// ---------------------------------------------------------------------------
// 7b. Fused 2-Tap Grouped Conv + FP32 Residual Add + RMSNorm -> FP16
//     Grid: (m_tokens, 1, 1), Block: (256, 1, 1)
// ---------------------------------------------------------------------------
extern "C" __global__ __launch_bounds__(256)
void hix2_dflash2_conv_add_rmsnorm_f32_to_f16(Hix2Dflash2ConvAddRmsNormArgs args) {
    __shared__ float lds_red[8];
    const uint32_t row = static_cast<uint32_t>(blockIdx.x);
    const uint32_t tid = static_cast<uint32_t>(threadIdx.x);
    const uint32_t H = args.hidden_size;
    if (row >= args.m_tokens || H == 0u || args.group_size == 0u || args.block_size == 0u) return;

    const uint32_t num_groups = H / args.group_size;
    const uint32_t pos = row % args.block_size;
    const bool has_prev = (pos >= 1u);

    G_CPTR(uint16_t) x_cur = reinterpret_cast<G_CPTR(uint16_t)>(args.x_va) + static_cast<uint64_t>(row) * H;
    G_CPTR(uint16_t) x_prev = has_prev
        ? (reinterpret_cast<G_CPTR(uint16_t)>(args.x_va) + static_cast<uint64_t>(row - 1u) * H)
        : x_cur;
    G_CPTR(uint16_t) delta_row = reinterpret_cast<G_CPTR(uint16_t)>(args.delta_va) +
                                 static_cast<uint64_t>(row) * args.delta_stride + args.delta_side_off;
    G_CPTR(uint16_t) base0 = reinterpret_cast<G_CPTR(uint16_t)>(args.base_va);
    G_CPTR(uint16_t) base1 = base0 + H;
    G_PTR(float) resid = reinterpret_cast<G_PTR(float)>(args.resid_f32_va) + static_cast<uint64_t>(row) * H;
    G_CPTR(uint16_t) nw = reinterpret_cast<G_CPTR(uint16_t)>(args.norm_w_va);
    G_PTR(uint16_t) out = reinterpret_cast<G_PTR(uint16_t)>(args.out_f16_va) + static_cast<uint64_t>(row) * H;

    float sq = 0.0f;
    for (uint32_t ch = tid; ch < H; ch += 256u) {
        const uint32_t grp = ch / args.group_size;
        const float c0 = hix2_h_bits2f(base0[ch]) + hix2_h_bits2f(delta_row[grp]);
        float acc = c0 * hix2_h_bits2f(x_cur[ch]);
        if (has_prev) {
            const float c1 = hix2_h_bits2f(base1[ch]) + hix2_h_bits2f(delta_row[num_groups + grp]);
            acc += c1 * hix2_h_bits2f(x_prev[ch]);
        }
        const float r = resid[ch] + acc;
        resid[ch] = r;
        sq += r * r;
    }

    const float inv_rms = rsqrtf(hix2_block_sum_256_f32(sq, lds_red) / static_cast<float>(H) + args.eps);
    for (uint32_t ch = tid; ch < H; ch += 256u) {
        out[ch] = hix2_f2h_sat_bits((resid[ch] * inv_rms) * hix2_h_bits2f(nw[ch]));
    }
}

// ---------------------------------------------------------------------------
// 7c. Fused 2-Tap Grouped Conv + Wave32 W8A16 Dense GEMM (M tiled by 8)
//     Grid: ((n_rows + 3)/4, (m_tokens + 7)/8, 1), Block: (128, 1, 1)
// ---------------------------------------------------------------------------
extern "C" __global__ __launch_bounds__(128)
void hix2_dflash2_conv_w8_gemm(Hix2Dflash2ConvW8GemmArgs args) {
    __shared__ uint32_t s_conv[8][128];
    const uint32_t m_base = static_cast<uint32_t>(blockIdx.y) * 8u;
    if (m_base >= args.m_tokens || args.group_size == 0u || args.block_size == 0u) return;

    const uint32_t tid = static_cast<uint32_t>(threadIdx.x);
    const uint32_t wave = tid >> 5;
    const uint32_t lane = tid & 31u;
    const uint32_t r = static_cast<uint32_t>(blockIdx.x) * 4u + wave;
    const bool active_row = (r < args.n_rows);

    const uint32_t rem_m = args.m_tokens - m_base;
    const uint32_t m_cnt = (rem_m < 8u) ? rem_m : 8u;
    const uint32_t num_groups = args.k_cols / args.group_size;
    const bool fast_grp = (args.group_size >= 8u && (args.group_size & 7u) == 0u);

    G_CPTR(uint16_t) x_ptr = reinterpret_cast<G_CPTR(uint16_t)>(args.x_va);
    G_CPTR(uint16_t) delta_base = reinterpret_cast<G_CPTR(uint16_t)>(args.delta_va) + args.delta_side_off;
    G_CPTR(uint16_t) base0 = reinterpret_cast<G_CPTR(uint16_t)>(args.base_va);
    G_CPTR(uint16_t) base1 = base0 + args.k_cols;
    G_CPTR(uint8_t) w_row = active_row
        ? (reinterpret_cast<G_CPTR(uint8_t)>(args.w_u8_va) + static_cast<uint64_t>(r) * args.k_cols)
        : nullptr;
    const float scale = active_row ? reinterpret_cast<G_CPTR(float)>(args.w_scale_va)[r] : 0.0f;

    float acc[8] = { 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f };
    for (uint32_t c = 0u; c < args.k_cols; c += 256u) {
        if (c + 256u <= args.k_cols) {
            dflash2_fill_conv_lds(
                wave, lane, m_base, m_cnt, args.block_size, args.group_size, num_groups,
                c, args.ldx, args.delta_stride, fast_grp, x_ptr, delta_base, base0, base1, s_conv);
            if (active_row) {
                const uint32_t col = c + lane * 8u;
                const uint2 w2 = dflash2_load_uint2_slc(reinterpret_cast<G_CPTR(uint2)>(w_row + col));
                const uint32_t w_dec[4] = {
                    hix2_kir_w8::dec_u8_pair_f16(w2.x, 0x04010400u),
                    hix2_kir_w8::dec_u8_pair_f16(w2.x, 0x04030402u),
                    hix2_kir_w8::dec_u8_pair_f16(w2.y, 0x04010400u),
                    hix2_kir_w8::dec_u8_pair_f16(w2.y, 0x04030402u),
                };
                const uint32_t lds_off = lane * 4u;
                #pragma unroll
                for (uint32_t m = 0u; m < 8u; ++m) {
                    if (m < m_cnt) {
                        acc[m] = hix2_dot2_u32(s_conv[m][lds_off + 0u], w_dec[0], acc[m]);
                        acc[m] = hix2_dot2_u32(s_conv[m][lds_off + 1u], w_dec[1], acc[m]);
                        acc[m] = hix2_dot2_u32(s_conv[m][lds_off + 2u], w_dec[2], acc[m]);
                        acc[m] = hix2_dot2_u32(s_conv[m][lds_off + 3u], w_dec[3], acc[m]);
                    }
                }
            }
            __syncthreads();
        } else if (active_row) {
            for (uint32_t k = c + lane; k < args.k_cols; k += 32u) {
                const float wv = static_cast<float>(static_cast<int32_t>(w_row[k]) - 128);
                const uint32_t grp = k / args.group_size;
                const float b0k = hix2_h_bits2f(base0[k]);
                const float b1k = hix2_h_bits2f(base1[k]);
                #pragma unroll
                for (uint32_t m = 0u; m < 8u; ++m) {
                    if (m < m_cnt) {
                        const uint32_t row = m_base + m;
                        G_CPTR(uint16_t) delta_row = delta_base + static_cast<uint64_t>(row) * args.delta_stride;
                        float cv = (b0k + hix2_h_bits2f(delta_row[grp])) *
                                   hix2_h_bits2f(x_ptr[static_cast<uint64_t>(row) * args.ldx + k]);
                        if ((row % args.block_size) >= 1u) {
                            cv += (b1k + hix2_h_bits2f(delta_row[num_groups + grp])) *
                                  hix2_h_bits2f(x_ptr[static_cast<uint64_t>(row - 1u) * args.ldx + k]);
                        }
                        acc[m] += wv * hix2_h_bits2f(hix2_f2h_sat_bits(cv));
                    }
                }
            }
        }
    }

    if (active_row) {
        #pragma unroll
        for (uint32_t m = 0u; m < 8u; ++m) {
            if (m < m_cnt) {
                const float sum = hix2_wave_sum_f32(acc[m]) * scale;
                if (lane == 0u) {
                    const uint64_t idx = static_cast<uint64_t>(m_base + m) * args.ldo + r;
                    if (args.out_is_f32 != 0u) {
                        reinterpret_cast<G_PTR(float)>(args.out_va)[idx] = sum;
                    } else {
                        reinterpret_cast<G_PTR(uint16_t)>(args.out_va)[idx] = hix2_f2h_sat_bits(sum);
                    }
                }
            }
        }
    }
}

// ---------------------------------------------------------------------------
// 7d. Fused 2-Tap Grouped Conv + Wave32 FP16 Dense GEMM (M tiled by 8)
//     Grid: ((n_rows + 3)/4, (m_tokens + 7)/8, 1), Block: (128, 1, 1)
// ---------------------------------------------------------------------------
extern "C" __global__ __launch_bounds__(128)
void hix2_dflash2_conv_f16_gemm(Hix2Dflash2ConvF16GemmArgs args) {
    __shared__ uint32_t s_conv[8][128];
    const uint32_t m_base = static_cast<uint32_t>(blockIdx.y) * 8u;
    if (m_base >= args.m_tokens || args.group_size == 0u || args.block_size == 0u) return;

    const uint32_t tid = static_cast<uint32_t>(threadIdx.x);
    const uint32_t wave = tid >> 5;
    const uint32_t lane = tid & 31u;
    const uint32_t r = static_cast<uint32_t>(blockIdx.x) * 4u + wave;
    const bool active_row = (r < args.n_rows);

    const uint32_t rem_m = args.m_tokens - m_base;
    const uint32_t m_cnt = (rem_m < 8u) ? rem_m : 8u;
    const uint32_t num_groups = args.k_cols / args.group_size;
    const bool fast_grp = (args.group_size >= 8u && (args.group_size & 7u) == 0u);

    G_CPTR(uint16_t) x_ptr = reinterpret_cast<G_CPTR(uint16_t)>(args.x_va);
    G_CPTR(uint16_t) delta_base = reinterpret_cast<G_CPTR(uint16_t)>(args.delta_va) + args.delta_side_off;
    G_CPTR(uint16_t) base0 = reinterpret_cast<G_CPTR(uint16_t)>(args.base_va);
    G_CPTR(uint16_t) base1 = base0 + args.k_cols;
    G_CPTR(uint16_t) w_row = active_row
        ? (reinterpret_cast<G_CPTR(uint16_t)>(args.w_va) + static_cast<uint64_t>(r) * args.k_cols)
        : nullptr;

    float acc[8] = { 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f };
    for (uint32_t c = 0u; c < args.k_cols; c += 256u) {
        if (c + 256u <= args.k_cols) {
            dflash2_fill_conv_lds(
                wave, lane, m_base, m_cnt, args.block_size, args.group_size, num_groups,
                c, args.ldx, args.delta_stride, fast_grp, x_ptr, delta_base, base0, base1, s_conv);
            if (active_row) {
                const uint32_t col = c + lane * 8u;
                const uint4 w4 = hix2_load_uint4_slc(reinterpret_cast<G_CPTR(uint4)>(w_row + col), 1u);
                const uint32_t lds_off = lane * 4u;
                #pragma unroll
                for (uint32_t m = 0u; m < 8u; ++m) {
                    if (m < m_cnt) {
                        acc[m] = hix2_dot2_u32(s_conv[m][lds_off + 0u], w4.x, acc[m]);
                        acc[m] = hix2_dot2_u32(s_conv[m][lds_off + 1u], w4.y, acc[m]);
                        acc[m] = hix2_dot2_u32(s_conv[m][lds_off + 2u], w4.z, acc[m]);
                        acc[m] = hix2_dot2_u32(s_conv[m][lds_off + 3u], w4.w, acc[m]);
                    }
                }
            }
            __syncthreads();
        } else if (active_row) {
            for (uint32_t k = c + lane; k < args.k_cols; k += 32u) {
                const float wv = hix2_h_bits2f(w_row[k]);
                const uint32_t grp = k / args.group_size;
                const float b0k = hix2_h_bits2f(base0[k]);
                const float b1k = hix2_h_bits2f(base1[k]);
                #pragma unroll
                for (uint32_t m = 0u; m < 8u; ++m) {
                    if (m < m_cnt) {
                        const uint32_t row = m_base + m;
                        G_CPTR(uint16_t) delta_row = delta_base + static_cast<uint64_t>(row) * args.delta_stride;
                        float cv = (b0k + hix2_h_bits2f(delta_row[grp])) *
                                   hix2_h_bits2f(x_ptr[static_cast<uint64_t>(row) * args.ldx + k]);
                        if ((row % args.block_size) >= 1u) {
                            cv += (b1k + hix2_h_bits2f(delta_row[num_groups + grp])) *
                                  hix2_h_bits2f(x_ptr[static_cast<uint64_t>(row - 1u) * args.ldx + k]);
                        }
                        acc[m] += wv * hix2_h_bits2f(hix2_f2h_sat_bits(cv));
                    }
                }
            }
        }
    }

    if (active_row) {
        #pragma unroll
        for (uint32_t m = 0u; m < 8u; ++m) {
            if (m < m_cnt) {
                const float sum = hix2_wave_sum_f32(acc[m]);
                if (lane == 0u) {
                    const uint64_t idx = static_cast<uint64_t>(m_base + m) * args.ldo + r;
                    if (args.out_is_f32 != 0u) {
                        reinterpret_cast<G_PTR(float)>(args.out_va)[idx] = sum;
                    } else {
                        reinterpret_cast<G_PTR(uint16_t)>(args.out_va)[idx] = hix2_f2h_sat_bits(sum);
                    }
                }
            }
        }
    }
}

// ---------------------------------------------------------------------------
// 8. Context K/V Prep: k_norm -> NeoX RoPE(128) -> paged sliding-window KV
//    Grid: (m_tokens, num_kv_heads, 1), Block: (64, 1, 1)
// ---------------------------------------------------------------------------
static __device__ __forceinline__ void hix2_dflash2_ctx_kv_prep_f16_body(
    Hix2Dflash2CtxKvPrepArgs args) {
    __shared__ float s_red[2];
    const uint32_t t = static_cast<uint32_t>(blockIdx.x);
    const uint32_t kh = static_cast<uint32_t>(blockIdx.y);
    if (t < args.m_tokens && kh < args.num_kv_heads && args.head_dim == 128u) {
        const uint32_t tid = static_cast<uint32_t>(threadIdx.x);
        const int wave = static_cast<int>(tid >> 5);
        const int lane = static_cast<int>(tid & 31u);
        const uint32_t pos = args.pos_start + t;
        const uint32_t idx0 = tid;
        const uint32_t idx1 = tid + 64u;

        const uint64_t kv_in_off = (static_cast<uint64_t>(t) * args.num_kv_heads + kh) * 128u;
        G_CPTR(uint16_t) k_ptr = reinterpret_cast<G_CPTR(uint16_t)>(args.k_in_va) + kv_in_off;
        G_CPTR(uint16_t) v_ptr = reinterpret_cast<G_CPTR(uint16_t)>(args.v_in_va) + kv_in_off;
        G_CPTR(uint16_t) nw = reinterpret_cast<G_CPTR(uint16_t)>(args.k_norm_w_va);
        G_CPTR(uint32_t) blk_tbl = reinterpret_cast<G_CPTR(uint32_t)>(args.block_table_va);

        const float x0 = hix2_h_bits2f(k_ptr[idx0]);
        const float x1 = hix2_h_bits2f(k_ptr[idx1]);
        const float inv_rms = rsqrtf(dflash2_block_sum_64_f32(x0 * x0 + x1 * x1, wave, lane, s_red) / 128.0f + args.eps);
        float r0 = hix2_round_f16_f((x0 * inv_rms) * hix2_h_bits2f(nw[idx0]));
        float r1 = hix2_round_f16_f((x1 * inv_rms) * hix2_h_bits2f(nw[idx1]));
        hix2_apply_partial_neox_rope_128(tid, pos, 128u, args.rope_theta, r0, r1);

        const uint32_t eff_pos = (args.window_size > 0u) ? (pos & (args.window_size - 1u)) : pos;
        const uint32_t blk = blk_tbl[eff_pos / args.block_size];
        const uint32_t slot = eff_pos % args.block_size;
        const uint64_t pool_stride = static_cast<uint64_t>(args.num_kv_heads) * args.block_size * 128u;
        const uint64_t dst_off = static_cast<uint64_t>(blk) * 2u * pool_stride +
                                 (static_cast<uint64_t>(kh) * args.block_size + slot) * 128u;
        G_PTR(uint16_t) k_dst = reinterpret_cast<G_PTR(uint16_t)>(args.kv_pool_va) + dst_off;
        G_PTR(uint16_t) v_dst = k_dst + pool_stride;

        k_dst[idx0] = hix2_f2h_sat_bits(r0);
        k_dst[idx1] = hix2_f2h_sat_bits(r1);
        v_dst[idx0] = v_ptr[idx0];
        v_dst[idx1] = v_ptr[idx1];
    }
}
HIX2_KIR_CHAIN_KERNEL(hix2_dflash2_ctx_kv_prep_f16, 64, Hix2Dflash2CtxKvPrepArgs, hix2_dflash2_ctx_kv_prep_f16_body)

// ---------------------------------------------------------------------------
// 9. Query Q/K/V Prep: q_norm/k_norm -> NeoX RoPE(128) -> q_out + paged KV
//    Grid: (m_tokens, num_q_heads + num_kv_heads, 1), Block: (64, 1, 1)
// ---------------------------------------------------------------------------
static __device__ __forceinline__ void hix2_dflash2_qk_prep_f16_body(
    Hix2Dflash2QkPrepArgs args) {
    __shared__ float s_red[2];
    const uint32_t t = static_cast<uint32_t>(blockIdx.x);
    const uint32_t by = static_cast<uint32_t>(blockIdx.y);
    if (t < args.m_tokens && by < (args.num_q_heads + args.num_kv_heads) && args.head_dim == 128u) {
        const uint32_t tid = static_cast<uint32_t>(threadIdx.x);
        const int wave = static_cast<int>(tid >> 5);
        const int lane = static_cast<int>(tid & 31u);
        const uint32_t pos = args.pos_start + t;
        const uint32_t idx0 = tid;
        const uint32_t idx1 = tid + 64u;

        if (by < args.num_q_heads) {
            const uint32_t h = by;
            const uint64_t q_off = (static_cast<uint64_t>(t) * args.num_q_heads + h) * 128u;
            G_CPTR(uint16_t) q_ptr = reinterpret_cast<G_CPTR(uint16_t)>(args.q_in_va) + q_off;
            G_CPTR(uint16_t) nw = reinterpret_cast<G_CPTR(uint16_t)>(args.q_norm_w_va);
            G_PTR(uint16_t) q_out = reinterpret_cast<G_PTR(uint16_t)>(args.q_out_va) + q_off;

            const float x0 = hix2_h_bits2f(q_ptr[idx0]);
            const float x1 = hix2_h_bits2f(q_ptr[idx1]);
            const float inv_rms = rsqrtf(dflash2_block_sum_64_f32(x0 * x0 + x1 * x1, wave, lane, s_red) / 128.0f + args.eps);
            float r0 = hix2_round_f16_f((x0 * inv_rms) * hix2_h_bits2f(nw[idx0]));
            float r1 = hix2_round_f16_f((x1 * inv_rms) * hix2_h_bits2f(nw[idx1]));
            hix2_apply_partial_neox_rope_128(tid, pos, 128u, args.rope_theta, r0, r1);
            q_out[idx0] = hix2_f2h_sat_bits(r0);
            q_out[idx1] = hix2_f2h_sat_bits(r1);
        } else {
            const uint32_t kh = by - args.num_q_heads;
            const uint64_t kv_in_off = (static_cast<uint64_t>(t) * args.num_kv_heads + kh) * 128u;
            G_CPTR(uint16_t) k_ptr = reinterpret_cast<G_CPTR(uint16_t)>(args.k_in_va) + kv_in_off;
            G_CPTR(uint16_t) v_ptr = reinterpret_cast<G_CPTR(uint16_t)>(args.v_in_va) + kv_in_off;
            G_CPTR(uint16_t) nw = reinterpret_cast<G_CPTR(uint16_t)>(args.k_norm_w_va);
            G_CPTR(uint32_t) blk_tbl = reinterpret_cast<G_CPTR(uint32_t)>(args.block_table_va);

            const float x0 = hix2_h_bits2f(k_ptr[idx0]);
            const float x1 = hix2_h_bits2f(k_ptr[idx1]);
            const float inv_rms = rsqrtf(dflash2_block_sum_64_f32(x0 * x0 + x1 * x1, wave, lane, s_red) / 128.0f + args.eps);
            float r0 = hix2_round_f16_f((x0 * inv_rms) * hix2_h_bits2f(nw[idx0]));
            float r1 = hix2_round_f16_f((x1 * inv_rms) * hix2_h_bits2f(nw[idx1]));
            hix2_apply_partial_neox_rope_128(tid, pos, 128u, args.rope_theta, r0, r1);

            const uint32_t eff_pos = (args.window_size > 0u) ? (pos & (args.window_size - 1u)) : pos;
            const uint32_t blk = blk_tbl[eff_pos / args.block_size];
            const uint32_t slot = eff_pos % args.block_size;
            const uint64_t pool_stride = static_cast<uint64_t>(args.num_kv_heads) * args.block_size * 128u;
            const uint64_t dst_off = static_cast<uint64_t>(blk) * 2u * pool_stride +
                                     (static_cast<uint64_t>(kh) * args.block_size + slot) * 128u;
            G_PTR(uint16_t) k_dst = reinterpret_cast<G_PTR(uint16_t)>(args.kv_pool_va) + dst_off;
            G_PTR(uint16_t) v_dst = k_dst + pool_stride;

            k_dst[idx0] = hix2_f2h_sat_bits(r0);
            k_dst[idx1] = hix2_f2h_sat_bits(r1);
            v_dst[idx0] = v_ptr[idx0];
            v_dst[idx1] = v_ptr[idx1];
        }
    }
}
HIX2_KIR_CHAIN_KERNEL(hix2_dflash2_qk_prep_f16, 64, Hix2Dflash2QkPrepArgs, hix2_dflash2_qk_prep_f16_body)

// ---------------------------------------------------------------------------
// 10. Wave32 GQA Paged Attention (sliding window, causal/non-causal, D=128)
//     Grid: (m_tokens, num_q_heads, 1), Block: (256, 1, 1) — 8 Wave32s split sliding_window KV
// ---------------------------------------------------------------------------
static __device__ __forceinline__ void hix2_dflash2_attn_f16_body(
    Hix2Dflash2AttnArgs args) {
    __shared__ float s_m[8];
    __shared__ float s_l[8];
    __shared__ float s_o[8][4][32];
    const uint32_t t = static_cast<uint32_t>(blockIdx.x);
    const uint32_t h = static_cast<uint32_t>(blockIdx.y);
    if (t < args.m_tokens && h < args.num_q_heads && args.head_dim == 128u) {
        const uint32_t tid = static_cast<uint32_t>(threadIdx.x);
        const uint32_t wave = tid >> 5;
        const uint32_t lane = tid & 31u;
        const uint32_t gqa_ratio = args.num_q_heads / args.num_kv_heads;
        const uint32_t kh = h / gqa_ratio;
        const uint32_t q_pos = args.pos_start + t;
        const uint32_t kp_end = (args.is_causal != 0u) ? (q_pos + 1u) : (args.pos_start + args.m_tokens);
        const uint32_t kp_start = (args.window_size > 0u && kp_end > args.window_size)
            ? (kp_end - args.window_size)
            : 0u;

        const uint64_t q_off = (static_cast<uint64_t>(t) * args.num_q_heads + h) * 128u + lane * 4u;
        const uint2 q2 = *reinterpret_cast<G_CPTR(uint2)>(reinterpret_cast<G_CPTR(uint16_t)>(args.q_va) + q_off);
        G_CPTR(uint32_t) blk_tbl = reinterpret_cast<G_CPTR(uint32_t)>(args.block_table_va);
        G_CPTR(uint16_t) kv_pool = reinterpret_cast<G_CPTR(uint16_t)>(args.kv_pool_va);
        const uint64_t pool_stride = static_cast<uint64_t>(args.num_kv_heads) * args.block_size * 128u;

        float m_i_log2 = -1.0e30f;
        float l_i = 0.0f;
        float acc[4] = { 0.0f, 0.0f, 0.0f, 0.0f };

        auto load_kv_step = [&](uint32_t kp, uint2& k2_out, uint2& v2_out) __attribute__((always_inline)) {
            const uint32_t eff_kp = (args.window_size > 0u) ? (kp & (args.window_size - 1u)) : kp;
            const uint32_t blk = blk_tbl[eff_kp / args.block_size];
            const uint32_t slot = eff_kp % args.block_size;
            const uint64_t kv_off = static_cast<uint64_t>(blk) * 2u * pool_stride +
                                    (static_cast<uint64_t>(kh) * args.block_size + slot) * 128u + lane * 4u;
            k2_out = *reinterpret_cast<G_CPTR(uint2)>(kv_pool + kv_off);
            v2_out = *reinterpret_cast<G_CPTR(uint2)>(kv_pool + kv_off + pool_stride);
        };

        const uint32_t kp0 = kp_start + wave;
        uint2 k2_cur = make_uint2(0u, 0u);
        uint2 v2_cur = make_uint2(0u, 0u);
        if (kp0 < kp_end) {
            load_kv_step(kp0, k2_cur, v2_cur);
        }

        for (uint32_t kp = kp0; kp < kp_end; kp += 8u) {
            uint2 k2_nxt = make_uint2(0u, 0u);
            uint2 v2_nxt = make_uint2(0u, 0u);
            const uint32_t kp_nxt = kp + 8u;
            if (kp_nxt < kp_end) {
                load_kv_step(kp_nxt, k2_nxt, v2_nxt);
            }

            float dot = hix2_dot2_u32(q2.x, k2_cur.x, 0.0f);
            dot = hix2_dot2_u32(q2.y, k2_cur.y, dot);
            const float score_l2 = (hix2_wave_sum_f32(dot) * args.attn_scale) * HIX2_LOG2E;

            const float new_m = fmaxf(m_i_log2, score_l2);
            const float alpha = hw_exp2_f32(m_i_log2 - new_m);
            const float w = hw_exp2_f32(score_l2 - new_m);
            float v0, v1, v2f, v3;
            hix2_unpack_h2_word(v2_cur.x, v0, v1);
            hix2_unpack_h2_word(v2_cur.y, v2f, v3);
            acc[0] = acc[0] * alpha + w * v0;
            acc[1] = acc[1] * alpha + w * v1;
            acc[2] = acc[2] * alpha + w * v2f;
            acc[3] = acc[3] * alpha + w * v3;
            l_i = l_i * alpha + w;
            m_i_log2 = new_m;

            k2_cur = k2_nxt;
            v2_cur = v2_nxt;
        }

        if (lane == 0u) {
            s_m[wave] = m_i_log2;
            s_l[wave] = l_i;
        }
        s_o[wave][0][lane] = acc[0];
        s_o[wave][1][lane] = acc[1];
        s_o[wave][2][lane] = acc[2];
        s_o[wave][3][lane] = acc[3];
        __syncthreads();

        if (wave == 0u) {
            float m_max = -1.0e30f;
            #pragma unroll
            for (uint32_t w_i = 0u; w_i < 8u; ++w_i) {
                if (s_l[w_i] > 0.0f) m_max = fmaxf(m_max, s_m[w_i]);
            }
            float l_tot = 0.0f;
            float o_tot[4] = { 0.0f, 0.0f, 0.0f, 0.0f };
            #pragma unroll
            for (uint32_t w_i = 0u; w_i < 8u; ++w_i) {
                const float lw = s_l[w_i];
                if (lw > 0.0f) {
                    const float sc = hw_exp2_f32(s_m[w_i] - m_max);
                    l_tot += lw * sc;
                    o_tot[0] += s_o[w_i][0][lane] * sc;
                    o_tot[1] += s_o[w_i][1][lane] * sc;
                    o_tot[2] += s_o[w_i][2][lane] * sc;
                    o_tot[3] += s_o[w_i][3][lane] * sc;
                }
            }
            const float inv_l = (l_tot > 0.0f) ? (1.0f / l_tot) : 0.0f;
            uint2 out2;
            out2.x = hix2_pack_h2_sat_bits(o_tot[0] * inv_l, o_tot[1] * inv_l);
            out2.y = hix2_pack_h2_sat_bits(o_tot[2] * inv_l, o_tot[3] * inv_l);
            *reinterpret_cast<G_PTR(uint2)>(reinterpret_cast<G_PTR(uint16_t)>(args.out_va) + q_off) = out2;
        }
    }
}
HIX2_KIR_CHAIN_KERNEL(hix2_dflash2_attn_f16, 256, Hix2Dflash2AttnArgs, hix2_dflash2_attn_f16_body)

// ---------------------------------------------------------------------------
// 11. SwiGLU: out[i] = silu(gate[i]) * up[i]
// ---------------------------------------------------------------------------
static __device__ __forceinline__ void hix2_dflash2_swiglu_f16_body(
    Hix2Dflash2SwigluArgs args) {
    const uint32_t i = static_cast<uint32_t>(blockIdx.x) * 256u + static_cast<uint32_t>(threadIdx.x);
    if (i < args.n_elems) {
        const float g = hix2_h_bits2f(reinterpret_cast<G_CPTR(uint16_t)>(args.gate_va)[i]);
        const float u = hix2_h_bits2f(reinterpret_cast<G_CPTR(uint16_t)>(args.up_va)[i]);
        reinterpret_cast<G_PTR(uint16_t)>(args.out_va)[i] = hix2_f2h_sat_bits(dflash2_silu_f32(g) * u);
    }
}
HIX2_KIR_CHAIN_KERNEL(hix2_dflash2_swiglu_f16, 256, Hix2Dflash2SwigluArgs, hix2_dflash2_swiglu_f16_body)

// ---------------------------------------------------------------------------
// 12a. Top-K (K <= 16) Part Reduction over f32 logits
//      Grid: (num_parts, num_steps, 1), Block: (256, 1, 1)
//      Requires chunk_size = ceil(vocab_size / num_parts) <= 2048.
// ---------------------------------------------------------------------------
static __device__ __forceinline__ void hix2_dflash2_topk16_part_f32_body(
    Hix2Dflash2TopkArgs args) {
    __shared__ float s_val[2048];
    __shared__ float s_red_v[8];
    __shared__ uint32_t s_red_i[8];

    const uint32_t part = static_cast<uint32_t>(blockIdx.x);
    const uint32_t step = static_cast<uint32_t>(blockIdx.y);
    if (part < args.num_parts && step < args.num_steps) {
        const uint32_t tid = static_cast<uint32_t>(threadIdx.x);
        const uint32_t wave = tid >> 5;
        const uint32_t lane = tid & 31u;
        const uint32_t chunk = (args.vocab_size + args.num_parts - 1u) / args.num_parts;
        const uint32_t lo = part * chunk;
        const uint32_t hi = (lo + chunk < args.vocab_size) ? (lo + chunk) : args.vocab_size;
        const uint32_t len = (hi > lo) ? (hi - lo) : 0u;
        if (len <= 2048u) {
            G_CPTR(float) row = reinterpret_cast<G_CPTR(float)>(args.logits_va) + static_cast<uint64_t>(step) * args.vocab_size;
            for (uint32_t i = tid; i < 2048u; i += 256u) {
                float v = -1.0e38f;
                if (i < len) {
                    v = row[lo + i] * args.output_multiplier;
                    if (args.softcap > 0.0f) {
                        v = args.softcap * dflash2_tanh_f32(v / args.softcap);
                    }
                }
                s_val[i] = v;
            }
            __syncthreads();

            const uint64_t out_base = (static_cast<uint64_t>(step) * args.num_parts + part) * args.top_k;
            G_PTR(float) p_val = reinterpret_cast<G_PTR(float)>(args.part_val_va) + out_base;
            G_PTR(uint32_t) p_idx = reinterpret_cast<G_PTR(uint32_t)>(args.part_idx_va) + out_base;

            for (uint32_t k = 0u; k < args.top_k; ++k) {
                float best_v = -1.0e38f;
                uint32_t best_li = 0u;
                for (uint32_t i = tid; i < len; i += 256u) {
                    const float v = s_val[i];
                    if (v > best_v) {
                        best_v = v;
                        best_li = i;
                    }
                }
                const float wmax = hix2_wave_max_f32(best_v);
                const bool is_cand = (best_v == wmax);
                uint32_t win_li = 0xFFFFFFFFu;
                if (is_cand) win_li = best_li;
                win_li = min(win_li, hix2_shfl_xor_u32<16>(win_li));
                win_li = min(win_li, hix2_shfl_xor_u32<8>(win_li));
                win_li = min(win_li, hix2_shfl_xor_u32<4>(win_li));
                win_li = min(win_li, hix2_shfl_xor_u32<2>(win_li));
                win_li = min(win_li, hix2_shfl_xor_u32<1>(win_li));
                if (lane == 0u) {
                    s_red_v[wave] = wmax;
                    s_red_i[wave] = win_li;
                }
                __syncthreads();
                if (tid == 0u) {
                    float gv = s_red_v[0];
                    uint32_t gli = s_red_i[0];
                    for (int w = 1; w < 8; ++w) {
                        if (s_red_v[w] > gv || (s_red_v[w] == gv && s_red_i[w] < gli)) {
                            gv = s_red_v[w];
                            gli = s_red_i[w];
                        }
                    }
                    if (gli < len) {
                        p_val[k] = gv;
                        p_idx[k] = lo + gli;
                        s_val[gli] = -1.0e38f;
                    } else {
                        p_val[k] = -1.0e38f;
                        p_idx[k] = 0u;
                    }
                }
                __syncthreads();
            }
        }
    }
}
HIX2_KIR_CHAIN_KERNEL(hix2_dflash2_topk16_part_f32, 256, Hix2Dflash2TopkArgs, hix2_dflash2_topk16_part_f32_body)

// ---------------------------------------------------------------------------
// 12b. Top-K Final Merge (num_parts * top_k <= 4096)
//      Grid: (1, num_steps, 1), Block: (256, 1, 1)
// ---------------------------------------------------------------------------
static __device__ __forceinline__ void hix2_dflash2_topk16_final_f32_body(
    Hix2Dflash2TopkArgs args) {
    __shared__ float s_val[4096];
    __shared__ uint32_t s_idx[4096];
    __shared__ float s_red_v[8];
    __shared__ uint32_t s_red_i[8];

    const uint32_t step = static_cast<uint32_t>(blockIdx.y);
    if (step < args.num_steps) {
        const uint32_t tid = static_cast<uint32_t>(threadIdx.x);
        const uint32_t wave = tid >> 5;
        const uint32_t lane = tid & 31u;
        const uint32_t total = args.num_parts * args.top_k;
        if (total <= 4096u) {
            const uint64_t in_base = static_cast<uint64_t>(step) * total;
            G_CPTR(float) p_val = reinterpret_cast<G_CPTR(float)>(args.part_val_va) + in_base;
            G_CPTR(uint32_t) p_idx = reinterpret_cast<G_CPTR(uint32_t)>(args.part_idx_va) + in_base;
            for (uint32_t i = tid; i < total; i += 256u) {
                s_val[i] = p_val[i];
                s_idx[i] = p_idx[i];
            }
            __syncthreads();

            const uint64_t out_base = static_cast<uint64_t>(step) * args.top_k;
            G_PTR(uint32_t) o_ids = reinterpret_cast<G_PTR(uint32_t)>(args.out_ids_va) + out_base;
            G_PTR(float) o_vals = reinterpret_cast<G_PTR(float)>(args.out_vals_va) + out_base;

            for (uint32_t k = 0u; k < args.top_k; ++k) {
                float best_v = -1.0e38f;
                uint32_t best_pos = 0xFFFFFFFFu;
                uint32_t best_tok = 0xFFFFFFFFu;
                for (uint32_t i = tid; i < total; i += 256u) {
                    const float v = s_val[i];
                    const uint32_t tk = s_idx[i];
                    if (v > best_v || (v == best_v && tk < best_tok)) {
                        best_v = v;
                        best_pos = i;
                        best_tok = tk;
                    }
                }
                const float wmax = hix2_wave_max_f32(best_v);
                uint32_t cand_tok = (best_v == wmax) ? best_tok : 0xFFFFFFFFu;
                uint32_t win_tok = cand_tok;
                win_tok = min(win_tok, hix2_shfl_xor_u32<16>(win_tok));
                win_tok = min(win_tok, hix2_shfl_xor_u32<8>(win_tok));
                win_tok = min(win_tok, hix2_shfl_xor_u32<4>(win_tok));
                win_tok = min(win_tok, hix2_shfl_xor_u32<2>(win_tok));
                win_tok = min(win_tok, hix2_shfl_xor_u32<1>(win_tok));
                uint32_t win_pos = (cand_tok == win_tok && best_v == wmax) ? best_pos : 0xFFFFFFFFu;
                win_pos = min(win_pos, hix2_shfl_xor_u32<16>(win_pos));
                win_pos = min(win_pos, hix2_shfl_xor_u32<8>(win_pos));
                win_pos = min(win_pos, hix2_shfl_xor_u32<4>(win_pos));
                win_pos = min(win_pos, hix2_shfl_xor_u32<2>(win_pos));
                win_pos = min(win_pos, hix2_shfl_xor_u32<1>(win_pos));
                if (lane == 0u) {
                    s_red_v[wave] = wmax;
                    s_red_i[wave] = win_pos;
                }
                __syncthreads();
                if (tid == 0u) {
                    float gv = s_red_v[0];
                    uint32_t gpos = s_red_i[0];
                    uint32_t gtok = (gpos < total) ? s_idx[gpos] : 0xFFFFFFFFu;
                    for (int w = 1; w < 8; ++w) {
                        const uint32_t wp = s_red_i[w];
                        const uint32_t wt = (wp < total) ? s_idx[wp] : 0xFFFFFFFFu;
                        if (s_red_v[w] > gv || (s_red_v[w] == gv && wt < gtok)) {
                            gv = s_red_v[w];
                            gpos = wp;
                            gtok = wt;
                        }
                    }
                    if (gpos < total) {
                        o_vals[k] = gv;
                        o_ids[k] = gtok;
                        s_val[gpos] = -1.0e38f;
                    } else {
                        o_vals[k] = -1.0e38f;
                        o_ids[k] = 0u;
                    }
                }
                __syncthreads();
            }
        }
    }
}
HIX2_KIR_CHAIN_KERNEL(hix2_dflash2_topk16_final_f32, 256, Hix2Dflash2TopkArgs, hix2_dflash2_topk16_final_f32_body)

// ---------------------------------------------------------------------------
// 13. Candidate Selector Edge Scoring (FP32 accumulation, FP16 or W8 codebooks)
//     Grid: (num_steps, 1, 1), Block: (256, 1, 1)
//     Supports top_k <= 16, rank <= 256.
// ---------------------------------------------------------------------------
static __device__ __forceinline__ void hix2_dflash2_score_edges_f32_body(
    Hix2Dflash2ScoreEdgesArgs args) {
    __shared__ float s_pred_w[16][260];
    __shared__ float s_succ[16][260];
    __shared__ float s_h[256];
    __shared__ float s_unary[16];
    __shared__ uint32_t s_prev[16];
    __shared__ uint32_t s_cand[16];

    const uint32_t step = static_cast<uint32_t>(blockIdx.x);
    const uint32_t tid = static_cast<uint32_t>(threadIdx.x);
    if (step < args.num_steps && args.top_k <= 16u && args.rank <= 256u) {
        G_CPTR(uint32_t) cand_ids = reinterpret_cast<G_CPTR(uint32_t)>(args.cand_ids_va);
        G_CPTR(float) unary = reinterpret_cast<G_CPTR(float)>(args.unary_va);
        G_CPTR(uint16_t) hidden = reinterpret_cast<G_CPTR(uint16_t)>(args.hidden_va) + static_cast<uint64_t>(step) * args.rank;

        if (tid < args.rank) {
            s_h[tid] = hix2_h_bits2f(hidden[tid]);
        }
        if (tid < args.top_k) {
            const uint64_t pos = static_cast<uint64_t>(step) * args.top_k + tid;
            s_cand[tid] = cand_ids[pos];
            s_unary[tid] = unary[pos];
            if (step == 0u) {
                const uint32_t anc = (args.anchor_tok < args.vocab_size) ? args.anchor_tok : (args.vocab_size - 1u);
                s_prev[tid] = anc;
            } else {
                s_prev[tid] = cand_ids[static_cast<uint64_t>(step - 1u) * args.top_k + tid];
            }
        }
        __syncthreads();

        const uint32_t r = tid;
        if (r < args.rank) {
            const float hr = s_h[r];
            if (args.pred_scale_va != 0ull) {
                G_CPTR(uint8_t) pcb = reinterpret_cast<G_CPTR(uint8_t)>(args.pred_cb_va);
                G_CPTR(float) psc = reinterpret_cast<G_CPTR(float)>(args.pred_scale_va);
                G_CPTR(uint8_t) scb = reinterpret_cast<G_CPTR(uint8_t)>(args.succ_cb_va);
                G_CPTR(float) ssc = reinterpret_cast<G_CPTR(float)>(args.succ_scale_va);
                for (uint32_t i = 0u; i < args.top_k; ++i) {
                    const uint32_t pid = (s_prev[i] < args.vocab_size) ? s_prev[i] : (args.vocab_size - 1u);
                    const uint32_t cid = (s_cand[i] < args.vocab_size) ? s_cand[i] : (args.vocab_size - 1u);
                    const float pv = (static_cast<float>(static_cast<int32_t>(pcb[static_cast<uint64_t>(pid) * args.rank + r]) - 128)) * psc[pid];
                    const float sv = (static_cast<float>(static_cast<int32_t>(scb[static_cast<uint64_t>(cid) * args.rank + r]) - 128)) * ssc[cid];
                    s_pred_w[i][r] = pv * hr;
                    s_succ[i][r] = sv;
                }
            } else {
                G_CPTR(uint16_t) pcb = reinterpret_cast<G_CPTR(uint16_t)>(args.pred_cb_va);
                G_CPTR(uint16_t) scb = reinterpret_cast<G_CPTR(uint16_t)>(args.succ_cb_va);
                for (uint32_t i = 0u; i < args.top_k; ++i) {
                    const uint32_t pid = (s_prev[i] < args.vocab_size) ? s_prev[i] : (args.vocab_size - 1u);
                    const uint32_t cid = (s_cand[i] < args.vocab_size) ? s_cand[i] : (args.vocab_size - 1u);
                    const float pv = hix2_h_bits2f(pcb[static_cast<uint64_t>(pid) * args.rank + r]);
                    const float sv = hix2_h_bits2f(scb[static_cast<uint64_t>(cid) * args.rank + r]);
                    s_pred_w[i][r] = pv * hr;
                    s_succ[i][r] = sv;
                }
            }
        }
        __syncthreads();

        const uint32_t p = tid >> 4;
        const uint32_t c = tid & 15u;
        if (p < args.top_k && c < args.top_k) {
            float acc = s_unary[c];
            for (uint32_t k = 0u; k < args.rank; ++k) {
                acc = fmaf(s_pred_w[p][k], s_succ[c][k], acc);
            }
            reinterpret_cast<G_PTR(float)>(args.out_scores_va)[
                (static_cast<uint64_t>(step) * args.top_k + p) * args.top_k + c] = acc;
        }
    }
}
HIX2_KIR_CHAIN_KERNEL(hix2_dflash2_score_edges_f32, 256, Hix2Dflash2ScoreEdgesArgs, hix2_dflash2_score_edges_f32_body)

// ---------------------------------------------------------------------------
// 14. Greedy Selector Path Walk (Wave32)
//     Grid: (1, 1, 1), Block: (32, 1, 1)
// ---------------------------------------------------------------------------
static __device__ __forceinline__ void hix2_dflash2_selector_walk_body(
    Hix2Dflash2SelectorWalkArgs args) {
    const uint32_t lane = static_cast<uint32_t>(threadIdx.x);
    G_CPTR(float) scores = reinterpret_cast<G_CPTR(float)>(args.scores_va);
    G_CPTR(uint32_t) cand_ids = reinterpret_cast<G_CPTR(uint32_t)>(args.cand_ids_va);
    G_PTR(uint32_t) out_tokens = reinterpret_cast<G_PTR(uint32_t)>(args.out_tokens_va);
    G_PTR(float) out_realized = reinterpret_cast<G_PTR(float)>(args.out_realized_va);

    uint32_t prev = 0u;
    for (uint32_t step = 0u; step < args.num_steps; ++step) {
        const uint64_t sbase = (static_cast<uint64_t>(step) * args.top_k + prev) * args.top_k;
        const float sv = (lane < args.top_k) ? scores[sbase + lane] : -1.0e38f;
        if (lane < args.top_k && args.out_realized_va != 0ull) {
            out_realized[static_cast<uint64_t>(step) * args.top_k + lane] = sv;
        }
        const float wmax = hix2_wave_max_f32(sv);
        uint32_t cand_i = (lane < args.top_k && sv == wmax) ? lane : 0xFFFFFFFFu;
        cand_i = min(cand_i, hix2_shfl_xor_u32<16>(cand_i));
        cand_i = min(cand_i, hix2_shfl_xor_u32<8>(cand_i));
        cand_i = min(cand_i, hix2_shfl_xor_u32<4>(cand_i));
        cand_i = min(cand_i, hix2_shfl_xor_u32<2>(cand_i));
        cand_i = min(cand_i, hix2_shfl_xor_u32<1>(cand_i));
        if (cand_i >= args.top_k) cand_i = 0u;
        if (lane == 0u) {
            out_tokens[step] = cand_ids[static_cast<uint64_t>(step) * args.top_k + cand_i];
        }
        prev = cand_i;
    }
}
HIX2_KIR_CHAIN_KERNEL(hix2_dflash2_selector_walk, 32, Hix2Dflash2SelectorWalkArgs, hix2_dflash2_selector_walk_body)

// ---------------------------------------------------------------------------
// 15. TP Broadcast FP16 / Raw Bytes from Rank 0 to All Peers (P2P Uncached)
//     Grid: (1, 1, 1), Block: (256, 1, 1)
// ---------------------------------------------------------------------------
extern "C" __global__ __launch_bounds__(256)
void hix2_dflash2_tp_bcast_f16(Hix2Dflash2TpBcastArgs args) {
    G_CPTR(Hix2P2pState) ps = reinterpret_cast<G_CPTR(Hix2P2pState)>(args.p2p_state_va);
    const uint32_t tid = static_cast<uint32_t>(threadIdx.x);
    const uint32_t rank = ps->rank;
    const uint32_t world = ps->world;
    if (world <= 1u || args.n_bytes == 0u) return;

    __shared__ uint32_t s_aborted;
    const uint32_t max_chunk = static_cast<uint32_t>(ps->max_bytes);
    for (uint32_t off = 0u; off < args.n_bytes; off += max_chunk) {
        const uint32_t rem = args.n_bytes - off;
        const uint32_t chunk = (rem < max_chunk) ? rem : max_chunk;
        const uint32_t seq = hix2_p2p_next_seq(ps);
        const uint32_t slot = seq & 1u;

        if (rank == 0u) {
            const uint64_t src_addr = args.src_va + off;
            if ((src_addr & 15ull) == 0ull && (chunk & 15u) == 0u) {
                const uint32_t n4 = chunk >> 4;
                const uint64_t slot_off4 = (static_cast<uint64_t>(slot) * world) * (ps->max_bytes >> 4);
                G_CPTR(uint4) src4 = reinterpret_cast<G_CPTR(uint4)>(src_addr);
                for (uint32_t i = tid; i < n4; i += 256u) {
                    const uint4 v = src4[i];
                    for (uint32_t j = 1u; j < world; ++j) {
                        reinterpret_cast<G_PTR(uint4)>(ps->peer_stage_va[j])[slot_off4 + i] = v;
                    }
                }
            } else {
                const uint64_t slot_off1 = (static_cast<uint64_t>(slot) * world) * ps->max_bytes;
                G_CPTR(uint8_t) src1 = reinterpret_cast<G_CPTR(uint8_t)>(src_addr);
                for (uint32_t i = tid; i < chunk; i += 256u) {
                    const uint8_t v = src1[i];
                    for (uint32_t j = 1u; j < world; ++j) {
                        reinterpret_cast<G_PTR(uint8_t)>(ps->peer_stage_va[j])[slot_off1 + i] = v;
                    }
                }
            }
            asm volatile("s_waitcnt_vscnt null, 0" ::: "memory");
        }
        __syncthreads();
        if (tid == 0u) {
            s_aborted = hix2_p2p_cta0_sync_seq(ps, seq) ? 1u : 0u;
        }
        __syncthreads();
        if (s_aborted != 0u) return;

        if (rank != 0u) {
            const uint64_t dst_addr = args.dst_va + off;
            if ((dst_addr & 15ull) == 0ull && (chunk & 15u) == 0u) {
                const uint32_t n4 = chunk >> 4;
                const uint64_t slot_off4 = (static_cast<uint64_t>(slot) * world) * (ps->max_bytes >> 4);
                G_CPTR(uint4) stg4 = reinterpret_cast<G_CPTR(uint4)>(ps->peer_stage_va[rank]) + slot_off4;
                G_PTR(uint4) dst4 = reinterpret_cast<G_PTR(uint4)>(dst_addr);
                for (uint32_t i = tid; i < n4; i += 256u) {
                    dst4[i] = stg4[i];
                }
            } else {
                const uint64_t slot_off1 = (static_cast<uint64_t>(slot) * world) * ps->max_bytes;
                G_CPTR(uint8_t) stg1 = reinterpret_cast<G_CPTR(uint8_t)>(ps->peer_stage_va[rank]) + slot_off1;
                G_PTR(uint8_t) dst1 = reinterpret_cast<G_PTR(uint8_t)>(dst_addr);
                for (uint32_t i = tid; i < chunk; i += 256u) {
                    dst1[i] = stg1[i];
                }
            }
        }
        __syncthreads();
    }
}

// ---------------------------------------------------------------------------
// 16. TP Top-K Candidate Push + Merge on Rank 0 (No Host Round-Trip)
//     Grid: (1, 1, 1), Block: (256, 1, 1)
// ---------------------------------------------------------------------------
extern "C" __global__ __launch_bounds__(256)
void hix2_dflash2_tp_topk16_merge_f32(Hix2Dflash2TpTopkMergeArgs args) {
    G_CPTR(Hix2P2pState) ps = reinterpret_cast<G_CPTR(Hix2P2pState)>(args.p2p_state_va);
    const uint32_t tid = static_cast<uint32_t>(threadIdx.x);
    const uint32_t rank = ps->rank;
    const uint32_t world = ps->world;
    if (world <= 1u || world > HIX2_TP_MAX_WORLD || args.num_steps == 0u || args.top_k == 0u) return;

    const uint32_t seq = hix2_p2p_next_seq(ps);
    const uint32_t slot = seq & 1u;
    const uint32_t n_items = args.num_steps * args.top_k;
    const uint64_t max_pairs = ps->max_bytes / sizeof(Hix2P2pValIdxPair);
    const uint64_t dst_off = (static_cast<uint64_t>(slot) * world + rank) * max_pairs;

    if (tid < n_items) {
        const uint32_t lid = reinterpret_cast<G_CPTR(uint32_t)>(args.in_ids_va)[tid];
        const uint32_t gid = args.vocab_start + lid;
        const bool valid = (gid < args.vocab_size);
        const Hix2P2pValIdxPair pr = {
            valid ? reinterpret_cast<G_CPTR(float)>(args.in_vals_va)[tid] : -1.0e38f,
            valid ? gid : 0xFFFFFFFFu
        };
        reinterpret_cast<G_PTR(Hix2P2pValIdxPair)>(ps->peer_stage_va[0])[dst_off + tid] = pr;
    }
    asm volatile("s_waitcnt_vscnt null, 0" ::: "memory");
    __syncthreads();

    __shared__ uint32_t s_aborted;
    if (tid == 0u) {
        s_aborted = hix2_p2p_cta0_sync_seq(ps, seq) ? 1u : 0u;
    }
    __syncthreads();
    if (s_aborted != 0u) return;

    __shared__ uint32_t s_pos_r[32][HIX2_TP_MAX_WORLD];
    if (rank == 0u && tid < args.num_steps && tid < 32u) {
        const uint32_t s = tid;
        G_CPTR(Hix2P2pValIdxPair) stg = reinterpret_cast<G_CPTR(Hix2P2pValIdxPair)>(ps->peer_stage_va[0]) +
            (static_cast<uint64_t>(slot) * world) * max_pairs;
        #pragma unroll
        for (uint32_t r = 0u; r < HIX2_TP_MAX_WORLD; ++r) s_pos_r[s][r] = 0u;

        G_PTR(uint32_t) out_ids = reinterpret_cast<G_PTR(uint32_t)>(args.out_ids_va) + static_cast<uint64_t>(s) * args.top_k;
        G_PTR(float) out_vals = reinterpret_cast<G_PTR(float)>(args.out_vals_va) + static_cast<uint64_t>(s) * args.top_k;
        for (uint32_t ki = 0u; ki < args.top_k; ++ki) {
            uint32_t best_r = 0u;
            float best_v = -1.0e38f;
            uint32_t best_id = 0xFFFFFFFFu;
            for (uint32_t r = 0u; r < world; ++r) {
                const uint32_t pr_idx = s_pos_r[s][r];
                if (pr_idx >= args.top_k) continue;
                const Hix2P2pValIdxPair pr = stg[
                    static_cast<uint64_t>(r) * max_pairs + static_cast<uint64_t>(s) * args.top_k + pr_idx];
                if (pr.v > best_v || (pr.v == best_v && pr.idx < best_id)) {
                    best_v = pr.v;
                    best_id = pr.idx;
                    best_r = r;
                }
            }
            out_ids[ki] = best_id;
            out_vals[ki] = best_v;
            s_pos_r[s][best_r] += 1u;
        }
    }
}
