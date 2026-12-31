// HIX2-KIR-METAL: DFlash-2 Speculative Drafter Kernels (Apple Silicon SIMD32 / Metal 4).
// Mirrors `kernels/hip/qwen4/dflash2.hip` (single-GPU core set, 18 kernels; exact ABI
// from `abi/qwen4/hix2_qwen4_abi.h`). Reuses `hix2_metal_common.h` and `hix2_metal_reduce.h`.
//
// Threadgroup memory caps (all well under Metal's 32 KiB limit):
// - topk16_part_f32 : s_val[2048] + red = 8,256 B
// - topk16_final_f32: s_used[128] + red =   576 B (zero 32 KiB overflow for total <= 4096)
// - score_edges_f32 : tiled rank=128 -> s_pred_w[16][128] + s_succ[16][128] + aux = 17,600 B

#include "../common/hix2_metal_common.h"
#include "qwen4/hix2_qwen4_abi.h"

namespace {

static inline float df2_silu_f32(float x) {
    return hix2_silu_f32(x);
}

static inline float df2_tanh_f32(float x) {
    if (x > 10.0f) return 1.0f;
    if (x < -10.0f) return -1.0f;
    return 1.0f - 2.0f / (exp2((2.0f * HIX2_LOG2E) * x) + 1.0f);
}

static inline uint16_t df2_f2h_sat_bits(float v) {
    v = clamp(v, -65504.0f, 65504.0f);
    return hix2_f2h_bits(v);
}

static inline uint32_t df2_pack_h2_sat_bits(float lo, float hi) {
    return uint32_t(df2_f2h_sat_bits(lo)) | (uint32_t(df2_f2h_sat_bits(hi)) << 16);
}

static inline float df2_block_sum_64_f32(float v, uint32_t tid, threadgroup float* s_red) {
    return hix2_metal::kir_metal_block_sum_f32<64>(v, tid, s_red);
}

static inline void df2_apply_neox_rope_128(
    uint32_t tid,
    uint32_t pos,
    float rope_theta,
    thread float& r0,
    thread float& r1) {
    const float inv_freq = exp2(-(float(tid) / 64.0f) * log2(rope_theta));
    const float ang = float(pos) * inv_freq;
    const float c = cos(ang);
    const float s = sin(ang);
    const float x0 = r0;
    const float x1 = r1;
    r0 = x0 * c - x1 * s;
    r1 = x1 * c + x0 * s;
}

static inline float df2_dot_w8_u4_x2(uint4 w4, uint4 x0, uint4 x1, float acc) {
    const uint32_t w_words[4] = { w4.x, w4.y, w4.z, w4.w };
    const uint32_t x_words[8] = { x0.x, x0.y, x0.z, x0.w, x1.x, x1.y, x1.z, x1.w };
    #pragma unroll
    for (uint32_t i = 0u; i < 4u; ++i) {
        const uchar4 wb = as_type<uchar4>(w_words[i]);
        const half2 hx0 = as_type<half2>(x_words[2u * i + 0u]);
        const half2 hx1 = as_type<half2>(x_words[2u * i + 1u]);
        acc = fma(float(int32_t(wb.x) - 128), float(hx0.x), acc);
        acc = fma(float(int32_t(wb.y) - 128), float(hx0.y), acc);
        acc = fma(float(int32_t(wb.z) - 128), float(hx1.x), acc);
        acc = fma(float(int32_t(wb.w) - 128), float(hx1.y), acc);
    }
    return acc;
}

static inline uint32_t df2_dec_u8_pair_f16(uint32_t w, uint32_t shift_lo, uint32_t shift_hi) {
    const float a = float(int32_t((w >> shift_lo) & 0xFFu) - 128);
    const float b = float(int32_t((w >> shift_hi) & 0xFFu) - 128);
    return hix2_pack_h2_bits(a, b);
}

static inline void df2_rmsnorm_f32_store_f16_sat_256(
    device const float* x,
    device const uint16_t* nw,
    device uint16_t* out,
    float sq,
    uint32_t H,
    float eps,
    uint32_t tid,
    threadgroup float* lds_red) {
    const float inv_rms = rsqrt(hix2_block_sum_256_f32(sq, lds_red, tid) / float(H) + eps);
    for (uint32_t i = tid; i < H; i += 256u) {
        out[i] = df2_f2h_sat_bits((x[i] * inv_rms) * hix2_h_bits2f(nw[i]));
    }
}

static inline void df2_kv_prep_head_w64(
    uint64_t k_in_va,
    uint64_t v_in_va,
    uint64_t k_norm_w_va,
    uint64_t block_table_va,
    uint64_t kv_pool_va,
    uint32_t t,
    uint32_t kh,
    uint32_t pos,
    uint32_t num_kv_heads,
    uint32_t block_size,
    uint32_t window_size,
    float rope_theta,
    float eps,
    uint32_t tid,
    threadgroup float* s_red) {
    const uint32_t idx0 = tid;
    const uint32_t idx1 = tid + 64u;
    const uint64_t kv_in_off = (uint64_t(t) * num_kv_heads + kh) * 128u;
    device const uint16_t* k_ptr = reinterpret_cast<device const uint16_t*>(k_in_va) + kv_in_off;
    device const uint16_t* v_ptr = reinterpret_cast<device const uint16_t*>(v_in_va) + kv_in_off;
    device const uint16_t* nw = reinterpret_cast<device const uint16_t*>(k_norm_w_va);
    device const uint32_t* blk_tbl = reinterpret_cast<device const uint32_t*>(block_table_va);

    const float x0 = hix2_h_bits2f(k_ptr[idx0]);
    const float x1 = hix2_h_bits2f(k_ptr[idx1]);
    const float inv_rms = rsqrt(df2_block_sum_64_f32(x0 * x0 + x1 * x1, tid, s_red) / 128.0f + eps);
    float r0 = hix2_round_f16_f((x0 * inv_rms) * hix2_h_bits2f(nw[idx0]));
    float r1 = hix2_round_f16_f((x1 * inv_rms) * hix2_h_bits2f(nw[idx1]));
    df2_apply_neox_rope_128(tid, pos, rope_theta, r0, r1);

    const uint32_t eff_pos = (window_size > 0u) ? (pos & (window_size - 1u)) : pos;
    const uint32_t blk = blk_tbl[eff_pos / block_size];
    const uint32_t slot = eff_pos % block_size;
    const uint64_t pool_stride = uint64_t(num_kv_heads) * block_size * 128u;
    const uint64_t dst_off = uint64_t(blk) * 2u * pool_stride +
                             (uint64_t(kh) * block_size + slot) * 128u;
    device uint16_t* k_dst = reinterpret_cast<device uint16_t*>(kv_pool_va) + dst_off;
    device uint16_t* v_dst = k_dst + pool_stride;

    k_dst[idx0] = df2_f2h_sat_bits(r0);
    k_dst[idx1] = df2_f2h_sat_bits(r1);
    if (tid < 16u) {
        reinterpret_cast<device uint4*>(v_dst)[tid] = reinterpret_cast<device const uint4*>(v_ptr)[tid];
    }
}

static inline uint32_t df2_eval_conv_h2_fast(
    uint32_t xc, uint32_t xp, uint32_t b0, uint32_t b1, float d0, float d1, bool has_prev) {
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
    return df2_pack_h2_sat_bits(a0, a1);
}

static inline uint32_t df2_eval_conv_h2_slow(
    uint32_t xc, uint32_t xp, uint32_t b0, uint32_t b1,
    device const uint16_t* delta_row, uint32_t ch0,
    uint32_t group_size, uint32_t num_groups, bool has_prev) {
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
    return df2_pack_h2_sat_bits(a0, a1);
}

static inline void df2_eval_conv_row_to_tg(
    uint32_t m_idx, uint32_t row, uint32_t lane, uint32_t col,
    uint32_t block_size, uint32_t group_size, uint32_t num_groups,
    uint32_t ldx, uint32_t delta_stride, bool fast_grp,
    uint4 b0, uint4 b1,
    device const uint16_t* x_ptr, device const uint16_t* delta_base,
    threadgroup uint32_t s_conv[8][128]) {
    const uint32_t tg_off = lane * 4u;
    const bool has_prev = ((row % block_size) >= 1u);
    const uint4 xc = *reinterpret_cast<device const uint4*>(x_ptr + uint64_t(row) * ldx + col);
    uint4 xp = uint4(0u);
    if (has_prev) {
        xp = *reinterpret_cast<device const uint4*>(x_ptr + uint64_t(row - 1u) * ldx + col);
    }
    device const uint16_t* delta_row = delta_base + uint64_t(row) * delta_stride;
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
            s_conv[m_idx][tg_off + j] = df2_eval_conv_h2_fast(
                xc_w[j], xp_w[j], b0_w[j], b1_w[j], d0, d1, has_prev);
        }
    } else {
        #pragma unroll
        for (uint32_t j = 0u; j < 4u; ++j) {
            s_conv[m_idx][tg_off + j] = df2_eval_conv_h2_slow(
                xc_w[j], xp_w[j], b0_w[j], b1_w[j], delta_row, col + 2u * j, group_size, num_groups, has_prev);
        }
    }
}

static inline void df2_fill_conv_tg(
    uint32_t wave, uint32_t lane, uint32_t m_base, uint32_t m_cnt,
    uint32_t block_size, uint32_t group_size, uint32_t num_groups,
    uint32_t c, uint32_t ldx, uint32_t delta_stride, bool fast_grp,
    device const uint16_t* x_ptr, device const uint16_t* delta_base,
    device const uint16_t* base0, device const uint16_t* base1,
    threadgroup uint32_t s_conv[8][128]) {
    const uint32_t col = c + lane * 8u;
    const uint4 b0 = *reinterpret_cast<device const uint4*>(base0 + col);
    const uint4 b1 = *reinterpret_cast<device const uint4*>(base1 + col);
    if (wave < m_cnt) {
        df2_eval_conv_row_to_tg(
            wave, m_base + wave, lane, col, block_size, group_size, num_groups,
            ldx, delta_stride, fast_grp, b0, b1, x_ptr, delta_base, s_conv);
    }
    if (wave + 4u < m_cnt) {
        df2_eval_conv_row_to_tg(
            wave + 4u, m_base + wave + 4u, lane, col, block_size, group_size, num_groups,
            ldx, delta_stride, fast_grp, b0, b1, x_ptr, delta_base, s_conv);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
}

static inline void df2_store_gemm_out(
    uint64_t out_va, uint32_t out_is_f32, uint64_t idx, float sum) {
    if (out_is_f32 != 0u) {
        reinterpret_cast<device float*>(out_va)[idx] = sum;
    } else {
        reinterpret_cast<device uint16_t*>(out_va)[idx] = df2_f2h_sat_bits(sum);
    }
}

static inline bool df2_bit_get(threadgroup const uint32_t* bits, uint32_t i) {
    return ((bits[i >> 5] >> (i & 31u)) & 1u) != 0u;
}

static inline void df2_bit_set(threadgroup uint32_t* bits, uint32_t i) {
    bits[i >> 5] |= (1u << (i & 31u));
}

}  // namespace

// ---------------------------------------------------------------------------
// 1. Target HC stream mean capture: out[t, aux_slot, h] = mean_c(s[t, c, h])
// ---------------------------------------------------------------------------
kernel void hix2_dflash2_hc_mean_f16(
    constant Hix2Dflash2HcMeanArgs& args [[buffer(0)]],
    uint3 tg [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]]) {
    const uint32_t t = tg.x;
    if (t >= args.m_tokens || args.hidden_size == 0u || args.hc_count == 0u) return;
    const uint32_t H = args.hidden_size;
    const uint32_t HC = args.hc_count;
    const float inv_hc = 1.0f / float(HC);

    device const uint16_t* s_tok = reinterpret_cast<device const uint16_t*>(args.s_va) + uint64_t(t) * HC * H;
    device uint16_t* out_tok = reinterpret_cast<device uint16_t*>(args.out_va) +
                               (uint64_t(t) * args.num_aux + args.aux_slot) * H;

    if ((H & 7u) == 0u &&
        (((reinterpret_cast<uint64_t>(s_tok) | reinterpret_cast<uint64_t>(out_tok)) & 15ull) == 0ull)) {
        const uint32_t nv4 = H >> 3;
        device uint4* o4 = reinterpret_cast<device uint4*>(out_tok);
        for (uint32_t i = tid; i < nv4; i += 256u) {
            float acc[8] = { 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f };
            for (uint32_t c = 0u; c < HC; ++c) {
                const uint4 v4 = reinterpret_cast<device const uint4*>(s_tok + uint64_t(c) * H)[i];
                const uint32_t w[4] = { v4.x, v4.y, v4.z, v4.w };
                #pragma unroll
                for (int p = 0; p < 4; ++p) {
                    float a, b;
                    hix2_unpack_h2_word(w[p], a, b);
                    acc[2 * p + 0] += a;
                    acc[2 * p + 1] += b;
                }
            }
            o4[i] = uint4(
                df2_pack_h2_sat_bits(acc[0] * inv_hc, acc[1] * inv_hc),
                df2_pack_h2_sat_bits(acc[2] * inv_hc, acc[3] * inv_hc),
                df2_pack_h2_sat_bits(acc[4] * inv_hc, acc[5] * inv_hc),
                df2_pack_h2_sat_bits(acc[6] * inv_hc, acc[7] * inv_hc));
        }
    } else {
        for (uint32_t i = tid; i < H; i += 256u) {
            float acc = 0.0f;
            for (uint32_t c = 0u; c < HC; ++c) {
                acc += hix2_h_bits2f(s_tok[uint64_t(c) * H + i]);
            }
            out_tok[i] = df2_f2h_sat_bits(acc * inv_hc);
        }
    }
}

// ---------------------------------------------------------------------------
// 2. Embed -> FP32 residual + standard RMSNorm FP16 out
// ---------------------------------------------------------------------------
kernel void hix2_dflash2_embed_rmsnorm_f16(
    constant Hix2Dflash2EmbedRmsNormArgs& args [[buffer(0)]],
    uint3 tg [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]]) {
    threadgroup float lds_red[8];
    const uint32_t t = tg.x;
    const uint32_t H = args.hidden_size;
    if (t >= args.m_tokens || H == 0u) return;
    device const uint16_t* emb = reinterpret_cast<device const uint16_t*>(args.embed_va) + uint64_t(t) * H;
    device const uint16_t* nw = reinterpret_cast<device const uint16_t*>(args.norm_w_va);
    device float* resid = reinterpret_cast<device float*>(args.resid_f32_va) + uint64_t(t) * H;
    device uint16_t* out = reinterpret_cast<device uint16_t*>(args.out_f16_va) + uint64_t(t) * H;

    float sq = 0.0f;
    for (uint32_t i = tid; i < H; i += 256u) {
        const float r = hix2_h_bits2f(emb[i]) * args.scale;
        resid[i] = r;
        sq += r * r;
    }
    df2_rmsnorm_f32_store_f16_sat_256(resid, nw, out, sq, H, args.eps, tid, lds_red);
}

// ---------------------------------------------------------------------------
// 3. Standard RMSNorm (FP16 or FP32 in -> FP16 out)
// ---------------------------------------------------------------------------
kernel void hix2_dflash2_rmsnorm_f16(
    constant Hix2Dflash2RmsNormArgs& args [[buffer(0)]],
    uint3 tg [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]]) {
    threadgroup float lds_red[8];
    const uint32_t t = tg.x;
    const uint32_t H = args.hidden_size;
    if (t >= args.m_tokens || H == 0u) return;
    device const uint16_t* nw = reinterpret_cast<device const uint16_t*>(args.norm_w_va);
    device uint16_t* out = reinterpret_cast<device uint16_t*>(args.out_f16_va) + uint64_t(t) * H;

    float sq = 0.0f;
    if (args.x_is_f32 != 0u) {
        device const float* xf = reinterpret_cast<device const float*>(args.x_va) + uint64_t(t) * H;
        for (uint32_t i = tid; i < H; i += 256u) {
            const float v = xf[i];
            sq += v * v;
        }
        df2_rmsnorm_f32_store_f16_sat_256(xf, nw, out, sq, H, args.eps, tid, lds_red);
    } else {
        device const uint16_t* xh = reinterpret_cast<device const uint16_t*>(args.x_va) + uint64_t(t) * H;
        for (uint32_t i = tid; i < H; i += 256u) {
            const float v = hix2_h_bits2f(xh[i]);
            sq += v * v;
        }
        const float inv_rms = rsqrt(hix2_block_sum_256_f32(sq, lds_red, tid) / float(H) + args.eps);
        for (uint32_t i = tid; i < H; i += 256u) {
            out[i] = df2_f2h_sat_bits((hix2_h_bits2f(xh[i]) * inv_rms) * hix2_h_bits2f(nw[i]));
        }
    }
}

// ---------------------------------------------------------------------------
// 4. Fused FP32 residual add + standard RMSNorm -> FP16 out
// ---------------------------------------------------------------------------
kernel void hix2_dflash2_add_rmsnorm_f32_to_f16(
    constant Hix2Dflash2AddRmsNormArgs& args [[buffer(0)]],
    uint3 tg [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]]) {
    threadgroup float lds_red[8];
    const uint32_t t = tg.x;
    const uint32_t H = args.hidden_size;
    if (t >= args.m_tokens || H == 0u) return;
    device const float* delta = reinterpret_cast<device const float*>(args.delta_f32_va) + uint64_t(t) * H;
    device float* resid = reinterpret_cast<device float*>(args.resid_f32_va) + uint64_t(t) * H;
    device const uint16_t* nw = reinterpret_cast<device const uint16_t*>(args.norm_w_va);
    device uint16_t* out = reinterpret_cast<device uint16_t*>(args.out_f16_va) + uint64_t(t) * H;

    float sq = 0.0f;
    for (uint32_t i = tid; i < H; i += 256u) {
        const float r = resid[i] + delta[i];
        resid[i] = r;
        sq += r * r;
    }
    df2_rmsnorm_f32_store_f16_sat_256(resid, nw, out, sq, H, args.eps, tid, lds_red);
}

// ---------------------------------------------------------------------------
// 5. SIMD32 W8A16 Dense GEMM (M tiled by 8)
// ---------------------------------------------------------------------------
kernel void hix2_dflash2_w8_gemm(
    constant Hix2Dflash2W8GemmArgs& args [[buffer(0)]],
    uint3 tg [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]]) {
    const uint32_t wave = tid >> 5;
    const uint32_t lane = tid & 31u;
    const uint32_t r = tg.x * 4u + wave;
    const uint32_t m_base = tg.y * 8u;
    if (r >= args.n_rows || m_base >= args.m_tokens) return;
    const uint32_t rem_m = args.m_tokens - m_base;
    const uint32_t m_cnt = (rem_m < 8u) ? rem_m : 8u;

    device const uint16_t* x_ptr = reinterpret_cast<device const uint16_t*>(args.x_va) + uint64_t(m_base) * args.ldx;
    device const uint8_t* w_row = reinterpret_cast<device const uint8_t*>(args.w_u8_va) + uint64_t(r) * args.k_cols;
    const float scale = reinterpret_cast<device const float*>(args.w_scale_va)[r];

    float acc[8] = { 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f };
    for (uint32_t c = 0u; c < args.k_cols; c += 512u) {
        const uint32_t col = c + lane * 16u;
        if (col + 16u <= args.k_cols) {
            const uint4 w4 = *reinterpret_cast<device const uint4*>(w_row + col);
            #pragma unroll
            for (uint32_t m = 0u; m < 8u; ++m) {
                if (m < m_cnt) {
                    device const uint4* x4 = reinterpret_cast<device const uint4*>(x_ptr + uint64_t(m) * args.ldx + col);
                    acc[m] = df2_dot_w8_u4_x2(w4, x4[0], x4[1], acc[m]);
                }
            }
        } else if (col < args.k_cols) {
            for (uint32_t k = col; k < args.k_cols; ++k) {
                const float wv = float(int32_t(w_row[k]) - 128);
                #pragma unroll
                for (uint32_t m = 0u; m < 8u; ++m) {
                    if (m < m_cnt) {
                        acc[m] = fma(wv, hix2_h_bits2f(x_ptr[uint64_t(m) * args.ldx + k]), acc[m]);
                    }
                }
            }
        }
    }

    #pragma unroll
    for (uint32_t m = 0u; m < 8u; ++m) {
        if (m < m_cnt) {
            const float sum = hix2_metal::kir_metal_wave_sum_f32(acc[m]) * scale;
            if (lane == 0u) {
                df2_store_gemm_out(args.out_va, args.out_is_f32, uint64_t(m_base + m) * args.ldo + r, sum);
            }
        }
    }
}

// ---------------------------------------------------------------------------
// 6. SIMD32 FP16 Dense GEMM (M tiled by 8)
// ---------------------------------------------------------------------------
kernel void hix2_dflash2_f16_gemm(
    constant Hix2Dflash2F16GemmArgs& args [[buffer(0)]],
    uint3 tg [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]]) {
    const uint32_t wave = tid >> 5;
    const uint32_t lane = tid & 31u;
    const uint32_t r = tg.x * 4u + wave;
    const uint32_t m_base = tg.y * 8u;
    if (r >= args.n_rows || m_base >= args.m_tokens) return;
    const uint32_t rem_m = args.m_tokens - m_base;
    const uint32_t m_cnt = (rem_m < 8u) ? rem_m : 8u;

    device const uint16_t* x_ptr = reinterpret_cast<device const uint16_t*>(args.x_va) + uint64_t(m_base) * args.ldx;
    device const uint16_t* w_row = reinterpret_cast<device const uint16_t*>(args.w_va) + uint64_t(r) * args.k_cols;

    float acc[8] = { 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f };
    for (uint32_t c = 0u; c < args.k_cols; c += 256u) {
        const uint32_t col = c + lane * 8u;
        if (col + 8u <= args.k_cols) {
            const uint4 w4 = *reinterpret_cast<device const uint4*>(w_row + col);
            #pragma unroll
            for (uint32_t m = 0u; m < 8u; ++m) {
                if (m < m_cnt) {
                    const uint4 x4 = *reinterpret_cast<device const uint4*>(x_ptr + uint64_t(m) * args.ldx + col);
                    acc[m] = hix2_dot_u4_f16(w4, x4, acc[m]);
                }
            }
        } else if (col < args.k_cols) {
            for (uint32_t k = col; k < args.k_cols; ++k) {
                const float wv = hix2_h_bits2f(w_row[k]);
                #pragma unroll
                for (uint32_t m = 0u; m < 8u; ++m) {
                    if (m < m_cnt) {
                        acc[m] = fma(wv, hix2_h_bits2f(x_ptr[uint64_t(m) * args.ldx + k]), acc[m]);
                    }
                }
            }
        }
    }

    #pragma unroll
    for (uint32_t m = 0u; m < 8u; ++m) {
        if (m < m_cnt) {
            const float sum = hix2_metal::kir_metal_wave_sum_f32(acc[m]);
            if (lane == 0u) {
                df2_store_gemm_out(args.out_va, args.out_is_f32, uint64_t(m_base + m) * args.ldo + r, sum);
            }
        }
    }
}

// ---------------------------------------------------------------------------
// 7. Two-Tap Grouped Dynamic Conv (causal within block_size, FP32 accum)
// ---------------------------------------------------------------------------
kernel void hix2_dflash2_grouped_conv_f16(
    constant Hix2Dflash2GroupedConvArgs& args [[buffer(0)]],
    uint3 tg [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]]) {
    const uint32_t row = tg.x;
    if (row >= args.m_tokens || args.hidden_size == 0u || args.group_size == 0u || args.block_size == 0u) return;
    const uint32_t H = args.hidden_size;
    const uint32_t num_groups = H / args.group_size;
    const uint32_t pos = row % args.block_size;

    device const uint16_t* x_cur = reinterpret_cast<device const uint16_t*>(args.x_va) + uint64_t(row) * H;
    device const uint16_t* x_prev = (pos >= 1u)
        ? (reinterpret_cast<device const uint16_t*>(args.x_va) + uint64_t(row - 1u) * H)
        : x_cur;
    device const uint16_t* delta_row = reinterpret_cast<device const uint16_t*>(args.delta_va) +
                                       uint64_t(row) * args.delta_stride + args.delta_side_off;
    device const uint16_t* base0 = reinterpret_cast<device const uint16_t*>(args.base_va);
    device const uint16_t* base1 = base0 + H;

    for (uint32_t ch = tid; ch < H; ch += 256u) {
        const uint32_t grp = ch / args.group_size;
        const float c0 = hix2_h_bits2f(base0[ch]) + hix2_h_bits2f(delta_row[grp]);
        float acc = c0 * hix2_h_bits2f(x_cur[ch]);
        if (pos >= 1u) {
            const float c1 = hix2_h_bits2f(base1[ch]) + hix2_h_bits2f(delta_row[num_groups + grp]);
            acc += c1 * hix2_h_bits2f(x_prev[ch]);
        }
        df2_store_gemm_out(args.out_va, args.out_is_f32, uint64_t(row) * H + ch, acc);
    }
}

// ---------------------------------------------------------------------------
// 7b. Fused 2-Tap Grouped Conv + FP32 Residual Add + RMSNorm -> FP16
// ---------------------------------------------------------------------------
kernel void hix2_dflash2_conv_add_rmsnorm_f32_to_f16(
    constant Hix2Dflash2ConvAddRmsNormArgs& args [[buffer(0)]],
    uint3 tg [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]]) {
    threadgroup float lds_red[8];
    const uint32_t row = tg.x;
    const uint32_t H = args.hidden_size;
    if (row >= args.m_tokens || H == 0u || args.group_size == 0u || args.block_size == 0u) return;

    const uint32_t num_groups = H / args.group_size;
    const bool has_prev = ((row % args.block_size) >= 1u);

    device const uint16_t* x_cur = reinterpret_cast<device const uint16_t*>(args.x_va) + uint64_t(row) * H;
    device const uint16_t* x_prev = has_prev
        ? (reinterpret_cast<device const uint16_t*>(args.x_va) + uint64_t(row - 1u) * H)
        : x_cur;
    device const uint16_t* delta_row = reinterpret_cast<device const uint16_t*>(args.delta_va) +
                                       uint64_t(row) * args.delta_stride + args.delta_side_off;
    device const uint16_t* base0 = reinterpret_cast<device const uint16_t*>(args.base_va);
    device const uint16_t* base1 = base0 + H;
    device float* resid = reinterpret_cast<device float*>(args.resid_f32_va) + uint64_t(row) * H;
    device const uint16_t* nw = reinterpret_cast<device const uint16_t*>(args.norm_w_va);
    device uint16_t* out = reinterpret_cast<device uint16_t*>(args.out_f16_va) + uint64_t(row) * H;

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
    df2_rmsnorm_f32_store_f16_sat_256(resid, nw, out, sq, H, args.eps, tid, lds_red);
}

// ---------------------------------------------------------------------------
// 7c. Fused 2-Tap Grouped Conv + SIMD32 W8A16 Dense GEMM (M tiled by 8)
// ---------------------------------------------------------------------------
kernel void hix2_dflash2_conv_w8_gemm(
    constant Hix2Dflash2ConvW8GemmArgs& args [[buffer(0)]],
    uint3 tg [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]]) {
    threadgroup uint32_t s_conv[8][128];
    const uint32_t m_base = tg.y * 8u;
    if (m_base >= args.m_tokens || args.group_size == 0u || args.block_size == 0u) return;

    const uint32_t wave = tid >> 5;
    const uint32_t lane = tid & 31u;
    const uint32_t r = tg.x * 4u + wave;
    const bool active_row = (r < args.n_rows);

    const uint32_t rem_m = args.m_tokens - m_base;
    const uint32_t m_cnt = (rem_m < 8u) ? rem_m : 8u;
    const uint32_t num_groups = args.k_cols / args.group_size;
    const bool fast_grp = (args.group_size >= 8u && (args.group_size & 7u) == 0u);

    device const uint16_t* x_ptr = reinterpret_cast<device const uint16_t*>(args.x_va);
    device const uint16_t* delta_base = reinterpret_cast<device const uint16_t*>(args.delta_va) + args.delta_side_off;
    device const uint16_t* base0 = reinterpret_cast<device const uint16_t*>(args.base_va);
    device const uint16_t* base1 = base0 + args.k_cols;
    device const uint8_t* w_row = active_row
        ? (reinterpret_cast<device const uint8_t*>(args.w_u8_va) + uint64_t(r) * args.k_cols)
        : nullptr;
    const float scale = active_row ? reinterpret_cast<device const float*>(args.w_scale_va)[r] : 0.0f;

    float acc[8] = { 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f };
    for (uint32_t c = 0u; c < args.k_cols; c += 256u) {
        if (c + 256u <= args.k_cols) {
            df2_fill_conv_tg(
                wave, lane, m_base, m_cnt, args.block_size, args.group_size, num_groups,
                c, args.ldx, args.delta_stride, fast_grp, x_ptr, delta_base, base0, base1, s_conv);
            if (active_row) {
                const uint32_t col = c + lane * 8u;
                const uint2 w2 = *reinterpret_cast<device const uint2*>(w_row + col);
                const uint32_t w_dec[4] = {
                    df2_dec_u8_pair_f16(w2.x, 0u, 8u),
                    df2_dec_u8_pair_f16(w2.x, 16u, 24u),
                    df2_dec_u8_pair_f16(w2.y, 0u, 8u),
                    df2_dec_u8_pair_f16(w2.y, 16u, 24u),
                };
                const uint32_t tg_off = lane * 4u;
                #pragma unroll
                for (uint32_t m = 0u; m < 8u; ++m) {
                    if (m < m_cnt) {
                        acc[m] = hix2_dot2_u32(s_conv[m][tg_off + 0u], w_dec[0], acc[m]);
                        acc[m] = hix2_dot2_u32(s_conv[m][tg_off + 1u], w_dec[1], acc[m]);
                        acc[m] = hix2_dot2_u32(s_conv[m][tg_off + 2u], w_dec[2], acc[m]);
                        acc[m] = hix2_dot2_u32(s_conv[m][tg_off + 3u], w_dec[3], acc[m]);
                    }
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        } else if (active_row) {
            for (uint32_t k = c + lane; k < args.k_cols; k += 32u) {
                const float wv = float(int32_t(w_row[k]) - 128);
                const uint32_t grp = k / args.group_size;
                const float b0k = hix2_h_bits2f(base0[k]);
                const float b1k = hix2_h_bits2f(base1[k]);
                #pragma unroll
                for (uint32_t m = 0u; m < 8u; ++m) {
                    if (m < m_cnt) {
                        const uint32_t row = m_base + m;
                        device const uint16_t* delta_row = delta_base + uint64_t(row) * args.delta_stride;
                        float cv = (b0k + hix2_h_bits2f(delta_row[grp])) *
                                   hix2_h_bits2f(x_ptr[uint64_t(row) * args.ldx + k]);
                        if ((row % args.block_size) >= 1u) {
                            cv += (b1k + hix2_h_bits2f(delta_row[num_groups + grp])) *
                                  hix2_h_bits2f(x_ptr[uint64_t(row - 1u) * args.ldx + k]);
                        }
                        acc[m] = fma(wv, hix2_h_bits2f(df2_f2h_sat_bits(cv)), acc[m]);
                    }
                }
            }
        }
    }

    if (active_row) {
        #pragma unroll
        for (uint32_t m = 0u; m < 8u; ++m) {
            if (m < m_cnt) {
                const float sum = hix2_metal::kir_metal_wave_sum_f32(acc[m]) * scale;
                if (lane == 0u) {
                    df2_store_gemm_out(args.out_va, args.out_is_f32, uint64_t(m_base + m) * args.ldo + r, sum);
                }
            }
        }
    }
}

// ---------------------------------------------------------------------------
// 7d. Fused 2-Tap Grouped Conv + SIMD32 FP16 Dense GEMM (M tiled by 8)
// ---------------------------------------------------------------------------
kernel void hix2_dflash2_conv_f16_gemm(
    constant Hix2Dflash2ConvF16GemmArgs& args [[buffer(0)]],
    uint3 tg [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]]) {
    threadgroup uint32_t s_conv[8][128];
    const uint32_t m_base = tg.y * 8u;
    if (m_base >= args.m_tokens || args.group_size == 0u || args.block_size == 0u) return;

    const uint32_t wave = tid >> 5;
    const uint32_t lane = tid & 31u;
    const uint32_t r = tg.x * 4u + wave;
    const bool active_row = (r < args.n_rows);

    const uint32_t rem_m = args.m_tokens - m_base;
    const uint32_t m_cnt = (rem_m < 8u) ? rem_m : 8u;
    const uint32_t num_groups = args.k_cols / args.group_size;
    const bool fast_grp = (args.group_size >= 8u && (args.group_size & 7u) == 0u);

    device const uint16_t* x_ptr = reinterpret_cast<device const uint16_t*>(args.x_va);
    device const uint16_t* delta_base = reinterpret_cast<device const uint16_t*>(args.delta_va) + args.delta_side_off;
    device const uint16_t* base0 = reinterpret_cast<device const uint16_t*>(args.base_va);
    device const uint16_t* base1 = base0 + args.k_cols;
    device const uint16_t* w_row = active_row
        ? (reinterpret_cast<device const uint16_t*>(args.w_va) + uint64_t(r) * args.k_cols)
        : nullptr;

    float acc[8] = { 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f };
    for (uint32_t c = 0u; c < args.k_cols; c += 256u) {
        if (c + 256u <= args.k_cols) {
            df2_fill_conv_tg(
                wave, lane, m_base, m_cnt, args.block_size, args.group_size, num_groups,
                c, args.ldx, args.delta_stride, fast_grp, x_ptr, delta_base, base0, base1, s_conv);
            if (active_row) {
                const uint32_t col = c + lane * 8u;
                const uint4 w4 = *reinterpret_cast<device const uint4*>(w_row + col);
                const uint32_t tg_off = lane * 4u;
                #pragma unroll
                for (uint32_t m = 0u; m < 8u; ++m) {
                    if (m < m_cnt) {
                        acc[m] = hix2_dot2_u32(s_conv[m][tg_off + 0u], w4.x, acc[m]);
                        acc[m] = hix2_dot2_u32(s_conv[m][tg_off + 1u], w4.y, acc[m]);
                        acc[m] = hix2_dot2_u32(s_conv[m][tg_off + 2u], w4.z, acc[m]);
                        acc[m] = hix2_dot2_u32(s_conv[m][tg_off + 3u], w4.w, acc[m]);
                    }
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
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
                        device const uint16_t* delta_row = delta_base + uint64_t(row) * args.delta_stride;
                        float cv = (b0k + hix2_h_bits2f(delta_row[grp])) *
                                   hix2_h_bits2f(x_ptr[uint64_t(row) * args.ldx + k]);
                        if ((row % args.block_size) >= 1u) {
                            cv += (b1k + hix2_h_bits2f(delta_row[num_groups + grp])) *
                                  hix2_h_bits2f(x_ptr[uint64_t(row - 1u) * args.ldx + k]);
                        }
                        acc[m] = fma(wv, hix2_h_bits2f(df2_f2h_sat_bits(cv)), acc[m]);
                    }
                }
            }
        }
    }

    if (active_row) {
        #pragma unroll
        for (uint32_t m = 0u; m < 8u; ++m) {
            if (m < m_cnt) {
                const float sum = hix2_metal::kir_metal_wave_sum_f32(acc[m]);
                if (lane == 0u) {
                    df2_store_gemm_out(args.out_va, args.out_is_f32, uint64_t(m_base + m) * args.ldo + r, sum);
                }
            }
        }
    }
}

// ---------------------------------------------------------------------------
// 8. Context K/V Prep: k_norm -> NeoX RoPE(128) -> paged sliding-window KV
// ---------------------------------------------------------------------------
kernel void hix2_dflash2_ctx_kv_prep_f16(
    constant Hix2Dflash2CtxKvPrepArgs& args [[buffer(0)]],
    uint3 tg [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]]) {
    threadgroup float s_red[2];
    const uint32_t t = tg.x;
    const uint32_t kh = tg.y;
    if (t >= args.m_tokens || kh >= args.num_kv_heads || args.head_dim != 128u) return;
    df2_kv_prep_head_w64(
        args.k_in_va, args.v_in_va, args.k_norm_w_va, args.block_table_va, args.kv_pool_va,
        t, kh, args.pos_start + t, args.num_kv_heads, args.block_size, args.window_size,
        args.rope_theta, args.eps, tid, s_red);
}

// ---------------------------------------------------------------------------
// 9. Query Q/K/V Prep: q_norm/k_norm -> NeoX RoPE(128) -> q_out + paged KV
// ---------------------------------------------------------------------------
kernel void hix2_dflash2_qk_prep_f16(
    constant Hix2Dflash2QkPrepArgs& args [[buffer(0)]],
    uint3 tg [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]]) {
    threadgroup float s_red[2];
    const uint32_t t = tg.x;
    const uint32_t by = tg.y;
    if (t >= args.m_tokens || by >= (args.num_q_heads + args.num_kv_heads) || args.head_dim != 128u) return;
    const uint32_t pos = args.pos_start + t;
    if (by < args.num_q_heads) {
        const uint32_t idx0 = tid;
        const uint32_t idx1 = tid + 64u;
        const uint64_t q_off = (uint64_t(t) * args.num_q_heads + by) * 128u;
        device const uint16_t* q_ptr = reinterpret_cast<device const uint16_t*>(args.q_in_va) + q_off;
        device const uint16_t* nw = reinterpret_cast<device const uint16_t*>(args.q_norm_w_va);
        device uint16_t* q_out = reinterpret_cast<device uint16_t*>(args.q_out_va) + q_off;

        const float x0 = hix2_h_bits2f(q_ptr[idx0]);
        const float x1 = hix2_h_bits2f(q_ptr[idx1]);
        const float inv_rms = rsqrt(df2_block_sum_64_f32(x0 * x0 + x1 * x1, tid, s_red) / 128.0f + args.eps);
        float r0 = hix2_round_f16_f((x0 * inv_rms) * hix2_h_bits2f(nw[idx0]));
        float r1 = hix2_round_f16_f((x1 * inv_rms) * hix2_h_bits2f(nw[idx1]));
        df2_apply_neox_rope_128(tid, pos, args.rope_theta, r0, r1);
        q_out[idx0] = df2_f2h_sat_bits(r0);
        q_out[idx1] = df2_f2h_sat_bits(r1);
    } else {
        df2_kv_prep_head_w64(
            args.k_in_va, args.v_in_va, args.k_norm_w_va, args.block_table_va, args.kv_pool_va,
            t, by - args.num_q_heads, pos, args.num_kv_heads, args.block_size, args.window_size,
            args.rope_theta, args.eps, tid, s_red);
    }
}

// ---------------------------------------------------------------------------
// 10. SIMD32 GQA Paged Attention (sliding window, causal/non-causal, D=128)
// ---------------------------------------------------------------------------
kernel void hix2_dflash2_attn_f16(
    constant Hix2Dflash2AttnArgs& args [[buffer(0)]],
    uint3 tg [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]]) {
    threadgroup float s_m[8];
    threadgroup float s_l[8];
    threadgroup float s_o[8][4][32];
    const uint32_t t = tg.x;
    const uint32_t h = tg.y;
    if (t >= args.m_tokens || h >= args.num_q_heads || args.head_dim != 128u) return;

    const uint32_t wave = tid >> 5;
    const uint32_t lane = tid & 31u;
    const uint32_t gqa_ratio = args.num_q_heads / args.num_kv_heads;
    const uint32_t kh = h / gqa_ratio;
    const uint32_t q_pos = args.pos_start + t;
    const uint32_t kp_end = (args.is_causal != 0u) ? (q_pos + 1u) : (args.pos_start + args.m_tokens);
    const uint32_t kp_start = (args.window_size > 0u && kp_end > args.window_size)
        ? (kp_end - args.window_size)
        : 0u;

    const uint64_t q_off = (uint64_t(t) * args.num_q_heads + h) * 128u + lane * 4u;
    const uint2 q2 = *reinterpret_cast<device const uint2*>(reinterpret_cast<device const uint16_t*>(args.q_va) + q_off);
    device const uint32_t* blk_tbl = reinterpret_cast<device const uint32_t*>(args.block_table_va);
    device const uint16_t* kv_pool = reinterpret_cast<device const uint16_t*>(args.kv_pool_va);
    const uint64_t pool_stride = uint64_t(args.num_kv_heads) * args.block_size * 128u;

    float m_i_log2 = -1.0e30f;
    float l_i = 0.0f;
    float acc[4] = { 0.0f, 0.0f, 0.0f, 0.0f };

    for (uint32_t kp = kp_start + wave; kp < kp_end; kp += 8u) {
        const uint32_t eff_kp = (args.window_size > 0u) ? (kp & (args.window_size - 1u)) : kp;
        const uint32_t blk = blk_tbl[eff_kp / args.block_size];
        const uint32_t slot = eff_kp % args.block_size;
        const uint64_t kv_off = uint64_t(blk) * 2u * pool_stride +
                                (uint64_t(kh) * args.block_size + slot) * 128u + lane * 4u;
        const uint2 k2 = *reinterpret_cast<device const uint2*>(kv_pool + kv_off);
        const uint2 v2 = *reinterpret_cast<device const uint2*>(kv_pool + kv_off + pool_stride);

        float dot = hix2_dot2_u32(q2.x, k2.x, 0.0f);
        dot = hix2_dot2_u32(q2.y, k2.y, dot);
        const float score_l2 = (hix2_metal::kir_metal_wave_sum_f32(dot) * args.attn_scale) * HIX2_LOG2E;

        const float new_m = fmax(m_i_log2, score_l2);
        const float alpha = exp2(m_i_log2 - new_m);
        const float w = exp2(score_l2 - new_m);
        float v0, v1, v2f, v3;
        hix2_unpack_h2_word(v2.x, v0, v1);
        hix2_unpack_h2_word(v2.y, v2f, v3);
        acc[0] = fma(w, v0, acc[0] * alpha);
        acc[1] = fma(w, v1, acc[1] * alpha);
        acc[2] = fma(w, v2f, acc[2] * alpha);
        acc[3] = fma(w, v3, acc[3] * alpha);
        l_i = l_i * alpha + w;
        m_i_log2 = new_m;
    }

    if (lane == 0u) {
        s_m[wave] = m_i_log2;
        s_l[wave] = l_i;
    }
    s_o[wave][0][lane] = acc[0];
    s_o[wave][1][lane] = acc[1];
    s_o[wave][2][lane] = acc[2];
    s_o[wave][3][lane] = acc[3];
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (wave == 0u) {
        float m_max = -1.0e30f;
        #pragma unroll
        for (uint32_t w_i = 0u; w_i < 8u; ++w_i) {
            if (s_l[w_i] > 0.0f) m_max = fmax(m_max, s_m[w_i]);
        }
        float l_tot = 0.0f;
        float o_tot[4] = { 0.0f, 0.0f, 0.0f, 0.0f };
        #pragma unroll
        for (uint32_t w_i = 0u; w_i < 8u; ++w_i) {
            const float lw = s_l[w_i];
            if (lw > 0.0f) {
                const float sc = exp2(s_m[w_i] - m_max);
                l_tot += lw * sc;
                o_tot[0] = fma(s_o[w_i][0][lane], sc, o_tot[0]);
                o_tot[1] = fma(s_o[w_i][1][lane], sc, o_tot[1]);
                o_tot[2] = fma(s_o[w_i][2][lane], sc, o_tot[2]);
                o_tot[3] = fma(s_o[w_i][3][lane], sc, o_tot[3]);
            }
        }
        const float inv_l = (l_tot > 0.0f) ? (1.0f / l_tot) : 0.0f;
        uint2 out2;
        out2.x = df2_pack_h2_sat_bits(o_tot[0] * inv_l, o_tot[1] * inv_l);
        out2.y = df2_pack_h2_sat_bits(o_tot[2] * inv_l, o_tot[3] * inv_l);
        *reinterpret_cast<device uint2*>(reinterpret_cast<device uint16_t*>(args.out_va) + q_off) = out2;
    }
}

// ---------------------------------------------------------------------------
// 11. SwiGLU: out[i] = silu(gate[i]) * up[i]
// ---------------------------------------------------------------------------
kernel void hix2_dflash2_swiglu_f16(
    constant Hix2Dflash2SwigluArgs& args [[buffer(0)]],
    uint3 tg [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]]) {
    const uint32_t i = tg.x * 256u + tid;
    if (i >= args.n_elems) return;
    const float g = hix2_h_bits2f(reinterpret_cast<device const uint16_t*>(args.gate_va)[i]);
    const float u = hix2_h_bits2f(reinterpret_cast<device const uint16_t*>(args.up_va)[i]);
    reinterpret_cast<device uint16_t*>(args.out_va)[i] = df2_f2h_sat_bits(df2_silu_f32(g) * u);
}

// ---------------------------------------------------------------------------
// 12a. Top-K (K <= 16) Part Reduction over f32 logits (chunk <= 2048)
// ---------------------------------------------------------------------------
kernel void hix2_dflash2_topk16_part_f32(
    constant Hix2Dflash2TopkArgs& args [[buffer(0)]],
    uint3 tg [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]]) {
    threadgroup float s_val[2048];
    threadgroup float s_red_v[8];
    threadgroup uint32_t s_red_i[8];

    const uint32_t part = tg.x;
    const uint32_t step = tg.y;
    if (part >= args.num_parts || step >= args.num_steps) return;
    const uint32_t wave = tid >> 5;
    const uint32_t lane = tid & 31u;
    const uint32_t chunk = (args.vocab_size + args.num_parts - 1u) / args.num_parts;
    const uint32_t lo = part * chunk;
    const uint32_t hi = (lo + chunk < args.vocab_size) ? (lo + chunk) : args.vocab_size;
    const uint32_t len = (hi > lo) ? (hi - lo) : 0u;
    if (len > 2048u) return;

    device const float* row = reinterpret_cast<device const float*>(args.logits_va) + uint64_t(step) * args.vocab_size;
    for (uint32_t i = tid; i < 2048u; i += 256u) {
        float v = -1.0e38f;
        if (i < len) {
            v = row[lo + i] * args.output_multiplier;
            if (args.softcap > 0.0f) {
                v = args.softcap * df2_tanh_f32(v / args.softcap);
            }
        }
        s_val[i] = v;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const uint64_t out_base = (uint64_t(step) * args.num_parts + part) * args.top_k;
    device float* p_val = reinterpret_cast<device float*>(args.part_val_va) + out_base;
    device uint32_t* p_idx = reinterpret_cast<device uint32_t*>(args.part_idx_va) + out_base;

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
        const float wmax = hix2_metal::kir_metal_wave_max_f32(best_v);
        uint32_t win_li = (best_v == wmax) ? best_li : 0xFFFFFFFFu;
        win_li = min(win_li, hix2_metal::kir_metal_shfl_xor_u32<16>(win_li));
        win_li = min(win_li, hix2_metal::kir_metal_shfl_xor_u32<8>(win_li));
        win_li = min(win_li, hix2_metal::kir_metal_shfl_xor_u32<4>(win_li));
        win_li = min(win_li, hix2_metal::kir_metal_shfl_xor_u32<2>(win_li));
        win_li = min(win_li, hix2_metal::kir_metal_shfl_xor_u32<1>(win_li));
        if (lane == 0u) {
            s_red_v[wave] = wmax;
            s_red_i[wave] = win_li;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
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
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
}

// ---------------------------------------------------------------------------
// 12b. Top-K Final Merge (num_parts * top_k <= 4096, 576 B TG bitmask)
// ---------------------------------------------------------------------------
kernel void hix2_dflash2_topk16_final_f32(
    constant Hix2Dflash2TopkArgs& args [[buffer(0)]],
    uint3 tg [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]]) {
    threadgroup uint32_t s_used[128];
    threadgroup float s_red_v[8];
    threadgroup uint32_t s_red_i[8];

    const uint32_t step = tg.y;
    if (step >= args.num_steps) return;
    const uint32_t wave = tid >> 5;
    const uint32_t lane = tid & 31u;
    const uint32_t total = args.num_parts * args.top_k;
    if (total > 4096u) return;

    if (tid < 128u) s_used[tid] = 0u;
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const uint64_t in_base = uint64_t(step) * total;
    device const float* p_val = reinterpret_cast<device const float*>(args.part_val_va) + in_base;
    device const uint32_t* p_idx = reinterpret_cast<device const uint32_t*>(args.part_idx_va) + in_base;
    const uint64_t out_base = uint64_t(step) * args.top_k;
    device uint32_t* o_ids = reinterpret_cast<device uint32_t*>(args.out_ids_va) + out_base;
    device float* o_vals = reinterpret_cast<device float*>(args.out_vals_va) + out_base;

    for (uint32_t k = 0u; k < args.top_k; ++k) {
        float best_v = -1.0e38f;
        uint32_t best_pos = 0xFFFFFFFFu;
        uint32_t best_tok = 0xFFFFFFFFu;
        for (uint32_t i = tid; i < total; i += 256u) {
            if (df2_bit_get(s_used, i)) continue;
            const float v = p_val[i];
            const uint32_t tk = p_idx[i];
            if (v > best_v || (v == best_v && tk < best_tok)) {
                best_v = v;
                best_pos = i;
                best_tok = tk;
            }
        }
        const float wmax = hix2_metal::kir_metal_wave_max_f32(best_v);
        uint32_t cand_tok = (best_v == wmax) ? best_tok : 0xFFFFFFFFu;
        uint32_t win_tok = cand_tok;
        win_tok = min(win_tok, hix2_metal::kir_metal_shfl_xor_u32<16>(win_tok));
        win_tok = min(win_tok, hix2_metal::kir_metal_shfl_xor_u32<8>(win_tok));
        win_tok = min(win_tok, hix2_metal::kir_metal_shfl_xor_u32<4>(win_tok));
        win_tok = min(win_tok, hix2_metal::kir_metal_shfl_xor_u32<2>(win_tok));
        win_tok = min(win_tok, hix2_metal::kir_metal_shfl_xor_u32<1>(win_tok));
        uint32_t win_pos = (cand_tok == win_tok && best_v == wmax) ? best_pos : 0xFFFFFFFFu;
        win_pos = min(win_pos, hix2_metal::kir_metal_shfl_xor_u32<16>(win_pos));
        win_pos = min(win_pos, hix2_metal::kir_metal_shfl_xor_u32<8>(win_pos));
        win_pos = min(win_pos, hix2_metal::kir_metal_shfl_xor_u32<4>(win_pos));
        win_pos = min(win_pos, hix2_metal::kir_metal_shfl_xor_u32<2>(win_pos));
        win_pos = min(win_pos, hix2_metal::kir_metal_shfl_xor_u32<1>(win_pos));
        if (lane == 0u) {
            s_red_v[wave] = wmax;
            s_red_i[wave] = win_pos;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (tid == 0u) {
            float gv = s_red_v[0];
            uint32_t gpos = s_red_i[0];
            uint32_t gtok = (gpos < total) ? p_idx[gpos] : 0xFFFFFFFFu;
            for (int w = 1; w < 8; ++w) {
                const uint32_t wp = s_red_i[w];
                const uint32_t wt = (wp < total) ? p_idx[wp] : 0xFFFFFFFFu;
                if (s_red_v[w] > gv || (s_red_v[w] == gv && wt < gtok)) {
                    gv = s_red_v[w];
                    gpos = wp;
                    gtok = wt;
                }
            }
            if (gpos < total) {
                o_vals[k] = gv;
                o_ids[k] = gtok;
                df2_bit_set(s_used, gpos);
            } else {
                o_vals[k] = -1.0e38f;
                o_ids[k] = 0u;
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
}

// ---------------------------------------------------------------------------
// 13. Candidate Selector Edge Scoring (rank tiled by 128 to stay <= 17.6 KiB)
// ---------------------------------------------------------------------------
kernel void hix2_dflash2_score_edges_f32(
    constant Hix2Dflash2ScoreEdgesArgs& args [[buffer(0)]],
    uint3 tg [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]]) {
    threadgroup float s_pred_w[16][128];
    threadgroup float s_succ[16][128];
    threadgroup float s_h[256];
    threadgroup float s_unary[16];
    threadgroup uint32_t s_prev[16];
    threadgroup uint32_t s_cand[16];

    const uint32_t step = tg.x;
    if (step >= args.num_steps || args.top_k > 16u || args.rank > 256u) return;

    device const uint32_t* cand_ids = reinterpret_cast<device const uint32_t*>(args.cand_ids_va);
    device const float* unary = reinterpret_cast<device const float*>(args.unary_va);
    device const uint16_t* hidden = reinterpret_cast<device const uint16_t*>(args.hidden_va) + uint64_t(step) * args.rank;

    if (tid < args.rank) s_h[tid] = hix2_h_bits2f(hidden[tid]);
    if (tid < args.top_k) {
        const uint64_t pos = uint64_t(step) * args.top_k + tid;
        s_cand[tid] = cand_ids[pos];
        s_unary[tid] = unary[pos];
        if (step == 0u) {
            s_prev[tid] = (args.anchor_tok < args.vocab_size) ? args.anchor_tok : (args.vocab_size - 1u);
        } else {
            s_prev[tid] = cand_ids[uint64_t(step - 1u) * args.top_k + tid];
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const uint32_t p = tid >> 4;
    const uint32_t c = tid & 15u;
    const bool valid_pc = (p < args.top_k && c < args.top_k);
    float acc = valid_pc ? s_unary[c] : 0.0f;

    for (uint32_t r0 = 0u; r0 < args.rank; r0 += 128u) {
        const uint32_t r_len = min(128u, args.rank - r0);
        if (tid < r_len) {
            const uint32_t r = r0 + tid;
            const float hr = s_h[r];
            if (args.pred_scale_va != 0ull) {
                device const uint8_t* pcb = reinterpret_cast<device const uint8_t*>(args.pred_cb_va);
                device const float* psc = reinterpret_cast<device const float*>(args.pred_scale_va);
                device const uint8_t* scb = reinterpret_cast<device const uint8_t*>(args.succ_cb_va);
                device const float* ssc = reinterpret_cast<device const float*>(args.succ_scale_va);
                for (uint32_t i = 0u; i < args.top_k; ++i) {
                    const uint32_t pid = (s_prev[i] < args.vocab_size) ? s_prev[i] : (args.vocab_size - 1u);
                    const uint32_t cid = (s_cand[i] < args.vocab_size) ? s_cand[i] : (args.vocab_size - 1u);
                    const float pv = float(int32_t(pcb[uint64_t(pid) * args.rank + r]) - 128) * psc[pid];
                    const float sv = float(int32_t(scb[uint64_t(cid) * args.rank + r]) - 128) * ssc[cid];
                    s_pred_w[i][tid] = pv * hr;
                    s_succ[i][tid] = sv;
                }
            } else {
                device const uint16_t* pcb = reinterpret_cast<device const uint16_t*>(args.pred_cb_va);
                device const uint16_t* scb = reinterpret_cast<device const uint16_t*>(args.succ_cb_va);
                for (uint32_t i = 0u; i < args.top_k; ++i) {
                    const uint32_t pid = (s_prev[i] < args.vocab_size) ? s_prev[i] : (args.vocab_size - 1u);
                    const uint32_t cid = (s_cand[i] < args.vocab_size) ? s_cand[i] : (args.vocab_size - 1u);
                    s_pred_w[i][tid] = hix2_h_bits2f(pcb[uint64_t(pid) * args.rank + r]) * hr;
                    s_succ[i][tid] = hix2_h_bits2f(scb[uint64_t(cid) * args.rank + r]);
                }
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (valid_pc) {
            for (uint32_t k = 0u; k < r_len; ++k) {
                acc = fma(s_pred_w[p][k], s_succ[c][k], acc);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    if (valid_pc) {
        reinterpret_cast<device float*>(args.out_scores_va)[
            (uint64_t(step) * args.top_k + p) * args.top_k + c] = acc;
    }
}

// ---------------------------------------------------------------------------
// 14. Greedy Selector Path Walk (SIMD32)
// ---------------------------------------------------------------------------
kernel void hix2_dflash2_selector_walk(
    constant Hix2Dflash2SelectorWalkArgs& args [[buffer(0)]],
    uint tid [[thread_index_in_threadgroup]]) {
    const uint32_t lane = tid;
    device const float* scores = reinterpret_cast<device const float*>(args.scores_va);
    device const uint32_t* cand_ids = reinterpret_cast<device const uint32_t*>(args.cand_ids_va);
    device uint32_t* out_tokens = reinterpret_cast<device uint32_t*>(args.out_tokens_va);
    device float* out_realized = reinterpret_cast<device float*>(args.out_realized_va);

    uint32_t prev = 0u;
    for (uint32_t step = 0u; step < args.num_steps; ++step) {
        const uint64_t sbase = (uint64_t(step) * args.top_k + prev) * args.top_k;
        const float sv = (lane < args.top_k) ? scores[sbase + lane] : -1.0e38f;
        if (lane < args.top_k && args.out_realized_va != 0ull) {
            out_realized[uint64_t(step) * args.top_k + lane] = sv;
        }
        const float wmax = hix2_metal::kir_metal_wave_max_f32(sv);
        uint32_t cand_i = (lane < args.top_k && sv == wmax) ? lane : 0xFFFFFFFFu;
        cand_i = min(cand_i, hix2_metal::kir_metal_shfl_xor_u32<16>(cand_i));
        cand_i = min(cand_i, hix2_metal::kir_metal_shfl_xor_u32<8>(cand_i));
        cand_i = min(cand_i, hix2_metal::kir_metal_shfl_xor_u32<4>(cand_i));
        cand_i = min(cand_i, hix2_metal::kir_metal_shfl_xor_u32<2>(cand_i));
        cand_i = min(cand_i, hix2_metal::kir_metal_shfl_xor_u32<1>(cand_i));
        if (cand_i >= args.top_k) cand_i = 0u;
        if (lane == 0u) {
            out_tokens[step] = cand_ids[uint64_t(step) * args.top_k + cand_i];
        }
        prev = cand_i;
    }
}
