// HIX2-KIR: DeepSeek-V4.1 Engram & DSpark/MTP Kernels (RDNA1/RDNA2/RDNA3 Wave32)
// Strict Wave32, zero scratch, zero flat_load_/flat_store_, all global pointers via G_CPTR/G_PTR.

#include "hix2_abi.h"
#include "hix2_common.h"

static __device__ __forceinline__ float ds41_e4m3_to_f32(uint8_t b) {
    const uint32_t mag = static_cast<uint32_t>(b) & 0x7Fu;
    if (mag == 0x7Fu) {
        return __uint_as_float(0x7FC00000u | (static_cast<uint32_t>(b & 0x80u) << 24));
    }
    const uint16_t raw = static_cast<uint16_t>(((static_cast<uint32_t>(b) & 0x80u) << 8) | (mag << 7));
    return hix2_h_bits2f(raw) * 256.0f;
}

static __device__ __forceinline__ float ds41_ue8m0_to_f32(uint8_t e) {
    if (e == 0xFFu) return __uint_as_float(0x7FC00000u);
    if (e == 0u) return __uint_as_float(0x00400000u);
    return __uint_as_float(static_cast<uint32_t>(e) << 23);
}

// 1. Dequantize gathered NVMe MXFP8 Engram rows [m_tokens * n_hash_cols, head_dim] -> f16
// Grid: (m_tokens * n_hash_cols, 1, 1), Block: (256, 1, 1)
extern "C" __global__ __launch_bounds__(256)
void hix2_ds41_engram_dequant_f8_to_f16(Hix2Ds41EngramDequantArgs a) {
    const uint32_t row = static_cast<uint32_t>(blockIdx.x);
    const uint32_t total_rows = a.m_tokens * a.n_hash_cols;
    if (row >= total_rows) return;
    const uint32_t m = row / a.n_hash_cols;
    const bool active = (a.token_mask_va == 0ull) ||
        (reinterpret_cast<G_CPTR(uint8_t)>(a.token_mask_va)[m] != 0u);
    const uint32_t n_sc = a.head_dim >> 5;
    G_CPTR(uint8_t) raw_q = reinterpret_cast<G_CPTR(uint8_t)>(a.raw_q_va) + static_cast<uint64_t>(row) * a.head_dim;
    G_CPTR(uint8_t) raw_sc = reinterpret_cast<G_CPTR(uint8_t)>(a.raw_sc_va) + static_cast<uint64_t>(row) * n_sc;
    G_PTR(uint16_t) out = reinterpret_cast<G_PTR(uint16_t)>(a.out_f16_va) + static_cast<uint64_t>(row) * a.head_dim;

    for (uint32_t d = static_cast<uint32_t>(threadIdx.x); d < a.head_dim; d += 256u) {
        if (!active) {
            out[d] = 0u;
        } else {
            const float sc = ds41_ue8m0_to_f32(raw_sc[d >> 5]);
            const float qv = ds41_e4m3_to_f32(raw_q[d]);
            out[d] = hix2_f2h_bits(qv * sc);
        }
    }
}

// 2. Engram normalized key-stream gate and residual add
// Grid: (m_tokens, hc_mult, 1), Block: (256, 1, 1)
extern "C" __global__ __launch_bounds__(256)
void hix2_ds41_engram_gate_add(Hix2Ds41EngramGateArgs a) {
    const uint32_t m = static_cast<uint32_t>(blockIdx.x);
    const uint32_t c = static_cast<uint32_t>(blockIdx.y);
    if (m >= a.m_tokens || c >= a.hc_mult) return;
    const bool active = (a.token_mask_va == 0ull) ||
        (reinterpret_cast<G_CPTR(uint8_t)>(a.token_mask_va)[m] != 0u);

    const uint32_t tid = static_cast<uint32_t>(threadIdx.x);
    const uint32_t wave = tid >> 5;
    const uint32_t lane = tid & 31u;
    const uint32_t kv_stride = (a.hc_mult + 1u) * a.hidden;

    G_PTR(uint16_t) res16 = reinterpret_cast<G_PTR(uint16_t)>(a.res_va) +
        (static_cast<uint64_t>(m) * a.hc_mult + c) * a.hidden;
    G_PTR(float) res32 = reinterpret_cast<G_PTR(float)>(a.res_va) +
        (static_cast<uint64_t>(m) * a.hc_mult + c) * a.hidden;
    G_CPTR(uint16_t) key_row = reinterpret_cast<G_CPTR(uint16_t)>(a.kv_va) +
        static_cast<uint64_t>(m) * kv_stride + static_cast<uint64_t>(c) * a.hidden;
    G_CPTR(uint16_t) val_row = reinterpret_cast<G_CPTR(uint16_t)>(a.kv_va) +
        static_cast<uint64_t>(m) * kv_stride + static_cast<uint64_t>(a.hc_mult) * a.hidden;
    G_CPTR(float) qkw = reinterpret_cast<G_CPTR(float)>(a.qk_weight_va) +
        static_cast<uint64_t>(c) * a.hidden;

    __shared__ float s_red[8][3];
    __shared__ float s_gate;

    if (active) {
        float h_sq = 0.0f;
        float k_sq = 0.0f;
        float dot = 0.0f;
        for (uint32_t d = tid; d < a.hidden; d += 256u) {
            const float hv = (a.res_is_f32 != 0u) ? res32[d] : hix2_h_bits2f(res16[d]);
            const float kv = hix2_h_bits2f(key_row[d]);
            const float wv = qkw[d];
            h_sq = fmaf(hv, hv, h_sq);
            k_sq = fmaf(kv, kv, k_sq);
            dot = fmaf(hv * kv, wv, dot);
        }
        const float sh = hix2_wave_sum_f32(h_sq);
        const float sk = hix2_wave_sum_f32(k_sq);
        const float sd = hix2_wave_sum_f32(dot);
        if (lane == 0u) {
            s_red[wave][0] = sh;
            s_red[wave][1] = sk;
            s_red[wave][2] = sd;
        }
        __syncthreads();
        if (tid == 0u) {
            float th = 0.0f, tk = 0.0f, td = 0.0f;
            #pragma unroll
            for (uint32_t w = 0u; w < 8u; ++w) {
                th += s_red[w][0];
                tk += s_red[w][1];
                td += s_red[w][2];
            }
            const float inv_d = 1.0f / static_cast<float>(a.hidden);
            const float rstd = rsqrtf(th * inv_d + a.rms_eps) * rsqrtf(tk * inv_d + a.rms_eps);
            const float dnorm = td * rstd * a.inv_sqrt_dim;
            const float mag = sqrtf(fmaxf(fabsf(dnorm), a.clamp_value));
            const float ssq = (dnorm < 0.0f) ? -mag : mag;
            s_gate = 1.0f / (1.0f + hw_exp2_f32(-ssq * HIX2_LOG2E));
        }
    } else if (tid == 0u) {
        s_gate = 0.0f;
    }
    __syncthreads();

    const float gate = s_gate;
    if (gate == 0.0f) return;
    for (uint32_t d = tid; d < a.hidden; d += 256u) {
        const float hv = (a.res_is_f32 != 0u) ? res32[d] : hix2_h_bits2f(res16[d]);
        const float vv = hix2_h_bits2f(val_row[d]);
        const float outv = fmaf(gate, vv, hv);
        if (a.res_is_f32 != 0u) res32[d] = outv;
        else res16[d] = hix2_f2h_bits(outv);
    }
}

// 3. Collapse HC residual copies via mean(dim=2) into target tap slot
// Grid: (m_tokens, ceil(hidden / 256), 1), Block: (256, 1, 1)
extern "C" __global__ __launch_bounds__(256)
void hix2_ds41_dspark_concat_taps(Hix2Ds41DsparkTapsArgs a) {
    const uint32_t m = static_cast<uint32_t>(blockIdx.x);
    if (m >= a.m_tokens) return;
    const bool res_f32 = (a.io_flags & 1u) != 0u;
    const bool out_f32 = (a.io_flags & 2u) != 0u;
    const float inv_hc = 1.0f / static_cast<float>(a.hc_mult);
    const uint32_t base_d = static_cast<uint32_t>(blockIdx.y) * 256u + static_cast<uint32_t>(threadIdx.x);
    if (res_f32 && out_f32 && ((a.hidden & 3u) == 0u) && (((a.res_va | a.out_va) & 15ull) == 0ull)) {
        const uint32_t d4 = base_d * 4u;
        if (d4 + 3u < a.hidden) {
            G_CPTR(float4) res4 = reinterpret_cast<G_CPTR(float4)>(
                reinterpret_cast<G_CPTR(float)>(a.res_va) + static_cast<uint64_t>(m) * a.hc_mult * a.hidden);
            const uint32_t stride4 = a.hidden >> 2;
            const uint32_t idx4 = base_d;
            float4 s = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
            for (uint32_t c = 0u; c < a.hc_mult; ++c) {
                const float4 v = res4[static_cast<uint64_t>(c) * stride4 + idx4];
                s.x += v.x;
                s.y += v.y;
                s.z += v.z;
                s.w += v.w;
            }
            G_PTR(float4) out4 = reinterpret_cast<G_PTR(float4)>(
                reinterpret_cast<G_PTR(float)>(a.out_va) + (static_cast<uint64_t>(m) * a.n_taps + a.tap_idx) * a.hidden);
            out4[idx4] = make_float4(s.x * inv_hc, s.y * inv_hc, s.z * inv_hc, s.w * inv_hc);
        }
        return;
    }
    const uint32_t d = base_d;
    if (d >= a.hidden) return;
    G_CPTR(uint16_t) res16 = reinterpret_cast<G_CPTR(uint16_t)>(a.res_va) +
        static_cast<uint64_t>(m) * a.hc_mult * a.hidden;
    G_CPTR(float) res32 = reinterpret_cast<G_CPTR(float)>(a.res_va) +
        static_cast<uint64_t>(m) * a.hc_mult * a.hidden;
    float sum = 0.0f;
    for (uint32_t c = 0u; c < a.hc_mult; ++c) {
        const uint64_t off = static_cast<uint64_t>(c) * a.hidden + d;
        sum += res_f32 ? res32[off] : hix2_h_bits2f(res16[off]);
    }
    const float avg = sum * inv_hc;
    if (out_f32) {
        G_PTR(float) out32 = reinterpret_cast<G_PTR(float)>(a.out_va) +
            (static_cast<uint64_t>(m) * a.n_taps + a.tap_idx) * a.hidden;
        out32[d] = avg;
    } else {
        G_PTR(uint16_t) out16 = reinterpret_cast<G_PTR(uint16_t)>(a.out_va) +
            (static_cast<uint64_t>(m) * a.n_taps + a.tap_idx) * a.hidden;
        out16[d] = hix2_f2h_bits(avg);
    }
}

// 4. Commit main_kv into DSpark SWA ring window_va[window_cap, head_dim]
// Grid: (min(m_tokens, window_cap), ceil(head_dim / 256), 1), Block: (256, 1, 1)
extern "C" __global__ __launch_bounds__(256)
void hix2_ds41_dspark_kv_commit(Hix2Ds41DsparkKvCommitArgs a) {
    const uint32_t win_rows = (a.m_tokens < a.window_cap) ? a.m_tokens : a.window_cap;
    const uint32_t rm = static_cast<uint32_t>(blockIdx.x);
    const uint32_t d = static_cast<uint32_t>(blockIdx.y) * 256u + static_cast<uint32_t>(threadIdx.x);
    if (rm >= win_rows || d >= a.head_dim) return;
    const uint32_t m_idx = (a.m_tokens > a.window_cap) ? (a.m_tokens - a.window_cap + rm) : rm;
    const uint32_t slot = (a.start_pos + m_idx) % a.window_cap;
    G_CPTR(uint16_t) src = reinterpret_cast<G_CPTR(uint16_t)>(a.kv_va) + static_cast<uint64_t>(m_idx) * a.head_dim;
    G_PTR(uint16_t) dst = reinterpret_cast<G_PTR(uint16_t)>(a.window_va) + static_cast<uint64_t>(slot) * a.head_dim;
    dst[d] = src[d];
}

// 5. DSpark bidirectional draft attention (LDS-cached Q keeps VGPRs low and 0 spills on all RDNA)
// Grid: (n_heads, block_size, 1), Block: (128, 1, 1)
extern "C" __global__ __launch_bounds__(128)
void hix2_ds41_dspark_sparse_attn(Hix2Ds41DsparkSparseAttnArgs a) {
    const uint32_t head = static_cast<uint32_t>(blockIdx.x);
    const uint32_t m = static_cast<uint32_t>(blockIdx.y);
    if (head >= a.n_heads || m >= a.block_size) return;

    const uint32_t tid = static_cast<uint32_t>(threadIdx.x);
    const uint32_t wave = tid >> 5;
    const uint32_t lane = tid & 31u;

    __shared__ uint16_t s_q[512];
    __shared__ float s_high[4];
    __shared__ float s_denom[4];
    __shared__ float s_acc[4][512];

    G_CPTR(uint16_t) q_ptr = reinterpret_cast<G_CPTR(uint16_t)>(a.q_va) +
        (static_cast<uint64_t>(m) * a.n_heads + head) * a.head_dim;
    for (uint32_t d = tid; d < a.head_dim && d < 512u; d += 128u) {
        s_q[d] = q_ptr[d];
    }
    __syncthreads();

    float acc[16];
    #pragma unroll
    for (int j = 0; j < 16; ++j) acc[j] = 0.0f;
    float high = -1.0e30f;
    float denom = 0.0f;

    const uint32_t win_count = (a.window_cap < (a.start_pos + 1u)) ? a.window_cap : (a.start_pos + 1u);
    const uint32_t total_keys = win_count + a.block_size;
    G_CPTR(uint16_t) win_ptr = reinterpret_cast<G_CPTR(uint16_t)>(a.window_va);
    G_CPTR(uint16_t) draft_ptr = reinterpret_cast<G_CPTR(uint16_t)>(a.draft_kv_va);

    for (uint32_t k_idx = wave; k_idx < total_keys; k_idx += 4u) {
        G_CPTR(uint16_t) key_row = (k_idx < win_count)
            ? (win_ptr + static_cast<uint64_t>(k_idx) * a.head_dim)
            : (draft_ptr + static_cast<uint64_t>(k_idx - win_count) * a.head_dim);
        uint32_t kp_x[4];
        uint32_t kp_y[4];
        float dot = 0.0f;
        #pragma unroll
        for (int b = 0; b < 4; ++b) {
            const uint32_t d = static_cast<uint32_t>(b) * 128u + lane * 4u;
            if (d + 3u < a.head_dim) {
                const uint2 kp = *reinterpret_cast<G_CPTR(uint2)>(key_row + d);
                const uint2 qp = *reinterpret_cast<const uint2*>(&s_q[d]);
                kp_x[b] = kp.x;
                kp_y[b] = kp.y;
                dot = hix2_dot2_u32(qp.x, kp.x, dot);
                dot = hix2_dot2_u32(qp.y, kp.y, dot);
            } else {
                kp_x[b] = 0u;
                kp_y[b] = 0u;
            }
        }
        const float score = hix2_wave_sum_f32(dot) * a.scale;
        const float next_high = fmaxf(high, score);
        const float corr = hw_exp2_f32((high - next_high) * HIX2_LOG2E);
        const float p = hw_exp2_f32((score - next_high) * HIX2_LOG2E);
        denom = denom * corr + p;
        high = next_high;
        #pragma unroll
        for (int b = 0; b < 4; ++b) {
            float k0, k1, k2, k3;
            hix2_unpack_h2_word(kp_x[b], k0, k1);
            hix2_unpack_h2_word(kp_y[b], k2, k3);
            acc[b * 4 + 0] = fmaf(p, k0, acc[b * 4 + 0] * corr);
            acc[b * 4 + 1] = fmaf(p, k1, acc[b * 4 + 1] * corr);
            acc[b * 4 + 2] = fmaf(p, k2, acc[b * 4 + 2] * corr);
            acc[b * 4 + 3] = fmaf(p, k3, acc[b * 4 + 3] * corr);
        }
    }

    if (lane == 0u) {
        s_high[wave] = high;
        s_denom[wave] = denom;
    }
    __syncthreads();

    const float sink_val = reinterpret_cast<G_CPTR(float)>(a.sink_va)[head];
    const float max_high = fmaxf(fmaxf(s_high[0], s_high[1]), fmaxf(fmaxf(s_high[2], s_high[3]), sink_val));
    const float corr_w = (denom > 0.0f) ? hw_exp2_f32((high - max_high) * HIX2_LOG2E) : 0.0f;
    #pragma unroll
    for (int b = 0; b < 4; ++b) {
        const uint32_t d = static_cast<uint32_t>(b) * 128u + lane * 4u;
        if (d + 3u < a.head_dim) {
            s_acc[wave][d + 0u] = acc[b * 4 + 0] * corr_w;
            s_acc[wave][d + 1u] = acc[b * 4 + 1] * corr_w;
            s_acc[wave][d + 2u] = acc[b * 4 + 2] * corr_w;
            s_acc[wave][d + 3u] = acc[b * 4 + 3] * corr_w;
        }
    }
    __syncthreads();

    float tot_denom = hw_exp2_f32((sink_val - max_high) * HIX2_LOG2E);
    #pragma unroll
    for (uint32_t w = 0u; w < 4u; ++w) {
        if (s_denom[w] > 0.0f) tot_denom += s_denom[w] * hw_exp2_f32((s_high[w] - max_high) * HIX2_LOG2E);
    }
    const float inv_denom = 1.0f / tot_denom;
    G_PTR(uint16_t) out_row = reinterpret_cast<G_PTR(uint16_t)>(a.out_va) +
        (static_cast<uint64_t>(m) * a.n_heads + head) * a.head_dim;
    const uint32_t d0 = tid * 4u;
    if (d0 + 3u < a.head_dim) {
        #pragma unroll
        for (uint32_t j = 0u; j < 4u; ++j) {
            const float sum_v = (s_acc[0][d0 + j] + s_acc[1][d0 + j]) + (s_acc[2][d0 + j] + s_acc[3][d0 + j]);
            out_row[d0 + j] = hix2_f2h_bits(sum_v * inv_denom);
        }
    }
}

// 6. DSpark Markov Head logits += markov_head @ markov_embed[token_id] + copy markov_embed
// Grid: (ceil(vocab / 4), 1, 1), Block: (128, 1, 1)
extern "C" __global__ __launch_bounds__(128)
void hix2_ds41_dspark_markov_bias(Hix2Ds41DsparkMarkovArgs a) {
    const uint32_t tid = static_cast<uint32_t>(threadIdx.x);
    const uint32_t wave = tid >> 5;
    const uint32_t lane = tid & 31u;
    const uint32_t v_row = static_cast<uint32_t>(blockIdx.x) * 4u + wave;

    G_CPTR(uint16_t) emb_row = reinterpret_cast<G_CPTR(uint16_t)>(a.markov_embed_va) +
        static_cast<uint64_t>(a.token_id) * a.rank;
    if (static_cast<uint32_t>(blockIdx.x) == 0u && a.out_embed_va != 0ull) {
        for (uint32_t r = tid; r < a.rank; r += 128u) {
            const float ev = (a.w_is_bf16 != 0u) ? hix2_bf16_bits2f(emb_row[r]) : hix2_h_bits2f(emb_row[r]);
            if (a.out_embed_f16 != 0u) reinterpret_cast<G_PTR(uint16_t)>(a.out_embed_va)[r] = hix2_f2h_bits(ev);
            else reinterpret_cast<G_PTR(float)>(a.out_embed_va)[r] = ev;
        }
    }
    if (v_row >= a.vocab) return;

    G_CPTR(uint16_t) w_row = reinterpret_cast<G_CPTR(uint16_t)>(a.markov_head_va) +
        static_cast<uint64_t>(v_row) * a.rank;
    float acc = 0.0f;
    for (uint32_t r = lane; r < a.rank; r += 32u) {
        const float ev = (a.w_is_bf16 != 0u) ? hix2_bf16_bits2f(emb_row[r]) : hix2_h_bits2f(emb_row[r]);
        const float wv = (a.w_is_bf16 != 0u) ? hix2_bf16_bits2f(w_row[r]) : hix2_h_bits2f(w_row[r]);
        acc = fmaf(ev, wv, acc);
    }
    acc = hix2_wave_sum_f32(acc);
    if (lane == 0u) {
        reinterpret_cast<G_PTR(float)>(a.logits_va)[v_row] += acc;
    }
}

// 6b. Indirect DSpark Markov step: reads token_id from tok_ids_va[tok_idx], caches embedding in LDS, 4 rows/wave.
// Supports head_sharded vocab slices via pad0 = full_vocab_size (0 => pad0 defaults to a.vocab).
// Grid: (ceil(vocab / 16), 1, 1), Block: (128, 1, 1)
extern "C" __global__ __launch_bounds__(128)
void hix2_ds41_dspark_markov_bias_step(Hix2Ds41DsparkMarkovStepArgs a) {
    const uint32_t tid = static_cast<uint32_t>(threadIdx.x);
    const uint32_t wave = tid >> 5;
    const uint32_t lane = tid & 31u;
    const uint32_t tok_id = reinterpret_cast<G_CPTR(uint32_t)>(a.tok_ids_va)[a.tok_idx];
    const uint32_t emb_vocab = (a.pad0 != 0u) ? a.pad0 : a.vocab;
    const uint64_t tok_off = (tok_id < emb_vocab) ? static_cast<uint64_t>(tok_id) * a.rank : 0ull;
    G_CPTR(uint16_t) emb_row = reinterpret_cast<G_CPTR(uint16_t)>(a.markov_embed_va) + tok_off;

    __shared__ float s_emb[256];
    if (a.rank <= 256u) {
        for (uint32_t r = tid; r < a.rank; r += 128u) {
            const float ev = (tok_id < emb_vocab)
                ? ((a.w_is_bf16 != 0u) ? hix2_bf16_bits2f(emb_row[r]) : hix2_h_bits2f(emb_row[r]))
                : 0.0f;
            s_emb[r] = ev;
            if (static_cast<uint32_t>(blockIdx.x) == 0u && a.out_embed_va != 0ull) {
                if (a.out_embed_f16 != 0u) reinterpret_cast<G_PTR(uint16_t)>(a.out_embed_va)[r] = hix2_f2h_bits(ev);
                else reinterpret_cast<G_PTR(float)>(a.out_embed_va)[r] = ev;
            }
        }
        __syncthreads();
    } else if (static_cast<uint32_t>(blockIdx.x) == 0u && a.out_embed_va != 0ull) {
        for (uint32_t r = tid; r < a.rank; r += 128u) {
            const float ev = (tok_id < emb_vocab)
                ? ((a.w_is_bf16 != 0u) ? hix2_bf16_bits2f(emb_row[r]) : hix2_h_bits2f(emb_row[r]))
                : 0.0f;
            if (a.out_embed_f16 != 0u) reinterpret_cast<G_PTR(uint16_t)>(a.out_embed_va)[r] = hix2_f2h_bits(ev);
            else reinterpret_cast<G_PTR(float)>(a.out_embed_va)[r] = ev;
        }
    }

    const uint32_t v_base = static_cast<uint32_t>(blockIdx.x) * 16u + wave * 4u;
    if (v_base >= a.vocab) return;

    G_CPTR(uint16_t) h_base = reinterpret_cast<G_CPTR(uint16_t)>(a.markov_head_va);
    G_PTR(float) logits = reinterpret_cast<G_PTR(float)>(a.logits_va);
    const bool fast4 = (v_base + 3u < a.vocab) && (a.rank <= 256u) && ((a.rank & 7u) == 0u) &&
        ((reinterpret_cast<uint64_t>(h_base) & 15ull) == 0ull);

    if (fast4) {
        for (uint32_t i = 0u; i < 4u; ++i) {
            const uint32_t v = v_base + i;
            G_CPTR(uint16_t) hr = h_base + static_cast<uint64_t>(v) * a.rank;
            float acc = 0.0f;
            for (uint32_t r = lane * 8u; r < a.rank; r += 256u) {
                const uint4 w = *reinterpret_cast<G_CPTR(uint4)>(hr + r);
                const uint32_t words[4] = { w.x, w.y, w.z, w.w };
                #pragma unroll
                for (uint32_t j = 0u; j < 4u; ++j) {
                    const uint16_t lo = static_cast<uint16_t>(words[j] & 0xFFFFu);
                    const uint16_t hi = static_cast<uint16_t>(words[j] >> 16);
                    const float w0 = (a.w_is_bf16 != 0u) ? hix2_bf16_bits2f(lo) : hix2_h_bits2f(lo);
                    const float w1 = (a.w_is_bf16 != 0u) ? hix2_bf16_bits2f(hi) : hix2_h_bits2f(hi);
                    acc = fmaf(s_emb[r + j * 2u + 0u], w0, acc);
                    acc = fmaf(s_emb[r + j * 2u + 1u], w1, acc);
                }
            }
            const float s = hix2_wave_sum_f32(acc);
            if (lane == 0u) logits[v] += s;
        }
        return;
    }

    for (uint32_t i = 0u; i < 4u; ++i) {
        const uint32_t v = v_base + i;
        if (v >= a.vocab) break;
        G_CPTR(uint16_t) hr = h_base + static_cast<uint64_t>(v) * a.rank;
        float acc = 0.0f;
        for (uint32_t r = lane; r < a.rank; r += 32u) {
            const float ev = (a.rank <= 256u)
                ? s_emb[r]
                : ((tok_id < emb_vocab) ? ((a.w_is_bf16 != 0u) ? hix2_bf16_bits2f(emb_row[r]) : hix2_h_bits2f(emb_row[r])) : 0.0f);
            const float hv = (a.w_is_bf16 != 0u) ? hix2_bf16_bits2f(hr[r]) : hix2_h_bits2f(hr[r]);
            acc = fmaf(ev, hv, acc);
        }
        const float s = hix2_wave_sum_f32(acc);
        if (lane == 0u) logits[v] += s;
    }
}

// 7. DSpark Confidence Head
// Grid: (block_size, 1, 1), Block: (256, 1, 1)
extern "C" __global__ __launch_bounds__(256)
void hix2_ds41_dspark_confidence(Hix2Ds41DsparkConfidenceArgs a) {
    const uint32_t b = static_cast<uint32_t>(blockIdx.x);
    if (b >= a.block_size) return;
    const uint32_t tid = static_cast<uint32_t>(threadIdx.x);
    const uint32_t wave = tid >> 5;
    const uint32_t lane = tid & 31u;
    const uint32_t tot_dim = a.hidden + a.rank;

    G_CPTR(uint16_t) hid = reinterpret_cast<G_CPTR(uint16_t)>(a.hidden_va) + static_cast<uint64_t>(b) * a.hidden;
    G_CPTR(uint16_t) emb = reinterpret_cast<G_CPTR(uint16_t)>(a.markov_embed_va) + static_cast<uint64_t>(b) * a.rank;
    G_CPTR(uint16_t) pw16 = reinterpret_cast<G_CPTR(uint16_t)>(a.proj_w_va);
    G_CPTR(float) pw32 = reinterpret_cast<G_CPTR(float)>(a.proj_w_va);

    float acc = 0.0f;
    for (uint32_t i = tid; i < tot_dim; i += 256u) {
        const float xv = (i < a.hidden) ? hix2_h_bits2f(hid[i]) : hix2_h_bits2f(emb[i - a.hidden]);
        const float wv = (a.w_dtype == 2u) ? pw32[i] : ((a.w_dtype == 1u) ? hix2_bf16_bits2f(pw16[i]) : hix2_h_bits2f(pw16[i]));
        acc = fmaf(xv, wv, acc);
    }
    const float wsum = hix2_wave_sum_f32(acc);
    __shared__ float s_red[8];
    if (lane == 0u) s_red[wave] = wsum;
    __syncthreads();
    if (tid == 0u) {
        float tot = 0.0f;
        #pragma unroll
        for (uint32_t w = 0u; w < 8u; ++w) tot += s_red[w];
        reinterpret_cast<G_PTR(float)>(a.out_conf_va)[b] = tot;
    }
}

// 8. Sort routed expert IDs into padded blocks for `hix2_mxfp4_moe_gemv_f16` / `gemm_f16`
// Grid: (1, 1, 1), Block: (256, 1, 1)
extern "C" __global__ __launch_bounds__(256)
void hix2_ds41_mxfp_moe_sort(Hix2Ds41MxfpMoeSortArgs a) {
    const uint32_t tid = static_cast<uint32_t>(threadIdx.x);
    if (a.n_experts > 512u || a.block_m == 0u) return;
    __shared__ uint32_t s_cnt[512];
    __shared__ uint32_t s_start[512];
    __shared__ uint32_t s_pos[512];

    const uint32_t pairs = a.size_m * a.top_k;
    G_CPTR(int32_t) eids = reinterpret_cast<G_CPTR(int32_t)>(a.eids_va);
    G_PTR(int32_t) sorted_ids = reinterpret_cast<G_PTR(int32_t)>(a.sorted_token_ids_va);
    G_PTR(int32_t) expert_ids = reinterpret_cast<G_PTR(int32_t)>(a.expert_ids_va);
    G_PTR(int32_t) num_pad = reinterpret_cast<G_PTR(int32_t)>(a.num_tokens_post_padded_va);

    for (uint32_t e = tid; e < a.n_experts; e += 256u) {
        s_cnt[e] = 0u;
        s_pos[e] = 0u;
    }
    __syncthreads();

    for (uint32_t p = tid; p < pairs; p += 256u) {
        const int32_t raw_id = eids[p];
        if (raw_id < 0 || static_cast<uint32_t>(raw_id) >= a.n_experts) continue;
        atomicAdd(&s_cnt[static_cast<uint32_t>(raw_id)], 1u);
    }
    __syncthreads();

    if (tid == 0u) {
        uint32_t pos = 0u;
        for (uint32_t e = 0u; e < a.n_experts; ++e) {
            const uint32_t cnt = s_cnt[e];
            if (cnt > 0u) {
                s_start[e] = pos;
                const uint32_t padded = ((cnt + a.block_m - 1u) / a.block_m) * a.block_m;
                const uint32_t b0 = pos / a.block_m;
                const uint32_t nb = padded / a.block_m;
                for (uint32_t bi = 0u; bi < nb; ++bi) expert_ids[b0 + bi] = static_cast<int32_t>(e);
                for (uint32_t pi = cnt; pi < padded; ++pi) sorted_ids[pos + pi] = static_cast<int32_t>(pairs);
                pos += padded;
            }
        }
        *num_pad = static_cast<int32_t>(pos);
    }
    __syncthreads();

    for (uint32_t p = tid; p < pairs; p += 256u) {
        const int32_t raw_id = eids[p];
        if (raw_id < 0 || static_cast<uint32_t>(raw_id) >= a.n_experts) continue;
        const uint32_t eid = static_cast<uint32_t>(raw_id);
        const uint32_t slot = atomicAdd(&s_pos[eid], 1u);
        sorted_ids[s_start[eid] + slot] = static_cast<int32_t>(p);
    }
}

// 9. Per-row safe f32 -> f16 scaling before pure-linear + RMSNorm.
// Grid: (m_tokens, 1, 1), Block: (256, 1, 1)
extern "C" __global__ __launch_bounds__(256)
void hix2_ds41_safe_scale_f32_to_f16(Hix2Ds41SafeScaleF32ToF16Args a) {
    const uint32_t m = static_cast<uint32_t>(blockIdx.x);
    if (m >= a.m_tokens) return;
    const uint32_t tid = static_cast<uint32_t>(threadIdx.x);
    const uint32_t wave = tid >> 5;
    const uint32_t lane = tid & 31u;

    G_CPTR(float) src = reinterpret_cast<G_CPTR(float)>(a.src_va) + static_cast<uint64_t>(m) * a.row_elems;
    G_PTR(uint16_t) dst = reinterpret_cast<G_PTR(uint16_t)>(a.dst_va) + static_cast<uint64_t>(m) * a.row_elems;

    float local_max = 0.0f;
    for (uint32_t d = tid; d < a.row_elems; d += 256u) {
        local_max = fmaxf(local_max, fabsf(src[d]));
    }
    const float wmax = hix2_wave_max_f32(local_max);
    __shared__ float s_max[8];
    if (lane == 0u) s_max[wave] = wmax;
    __syncthreads();
    if (tid == 0u) {
        float rmax = 0.0f;
        for (uint32_t w = 0u; w < 8u; ++w) rmax = fmaxf(rmax, s_max[w]);
        s_max[0] = (rmax > a.max_abs_target) ? (a.max_abs_target / rmax) : 1.0f;
    }
    __syncthreads();

    const float sc = s_max[0];
    for (uint32_t d = tid; d < a.row_elems; d += 256u) {
        dst[d] = hix2_f2h_bits(src[d] * sc);
    }
}
