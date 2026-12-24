// HIX2-KIR-METAL: DeepSeek-V4.1 Engram & DSpark/MTP Kernels
#include "../common/hix2_metal_common.h"

static inline float ds41_e4m3_to_f32(uint8_t b) {
    const uint32_t mag = static_cast<uint32_t>(b) & 0x7Fu;
    if (mag == 0x7Fu) return as_type<float>(0x7FC00000u | (static_cast<uint32_t>(b & 0x80u) << 24));
    const uint16_t raw = static_cast<uint16_t>(((static_cast<uint32_t>(b) & 0x80u) << 8) | (mag << 7));
    return hix2_h_bits2f(raw) * 256.0f;
}

static inline float ds41_ue8m0_to_f32(uint8_t e) {
    if (e == 0xFFu) return as_type<float>(0x7FC00000u);
    if (e == 0u) return as_type<float>(0x00400000u);
    return as_type<float>(static_cast<uint32_t>(e) << 23);
}

// 1. Dequantize gathered NVMe MXFP8 Engram rows [m_tokens * n_hash_cols, head_dim] -> f16
// Grid: (m_tokens * n_hash_cols, 1, 1), Block: (256, 1, 1)
kernel void hix2_ds41_engram_dequant_f8_to_f16(
    constant Hix2Ds41EngramDequantArgs& a [[buffer(0)]],
    uint3 gid [[threadgroup_position_in_grid]],
    uint3 lid [[thread_position_in_threadgroup]]) {
    const uint32_t row = gid.x;
    const uint32_t total_rows = a.m_tokens * a.n_hash_cols;
    if (row >= total_rows) return;
    const uint32_t m = row / a.n_hash_cols;
    const bool active = (a.token_mask_va == 0ull) ||
        (reinterpret_cast<device const uint8_t*>(a.token_mask_va)[m] != 0u);
    const uint32_t n_sc = a.head_dim >> 5;
    device const uint8_t* raw_q = reinterpret_cast<device const uint8_t*>(a.raw_q_va) + uint64_t(row) * a.head_dim;
    device const uint8_t* raw_sc = reinterpret_cast<device const uint8_t*>(a.raw_sc_va) + uint64_t(row) * n_sc;
    device uint16_t* out = reinterpret_cast<device uint16_t*>(a.out_f16_va) + uint64_t(row) * a.head_dim;

    for (uint32_t d = lid.x; d < a.head_dim; d += 256u) {
        if (!active) {
            out[d] = 0u;
        } else {
            const float sc = ds41_ue8m0_to_f32(raw_sc[d >> 5]);
            const float qv = ds41_e4m3_to_f32(raw_q[d]);
            out[d] = hix2_f2h_bits(qv * sc);
        }
    }
}

// 2. Engram normalized key-stream gate and residual add (per token, per hc copy)
// Grid: (m_tokens, hc_mult, 1), Block: (256, 1, 1)
kernel void hix2_ds41_engram_gate_add(
    constant Hix2Ds41EngramGateArgs& a [[buffer(0)]],
    uint3 gid [[threadgroup_position_in_grid]],
    uint3 lid [[thread_position_in_threadgroup]]) {
    const uint32_t m = gid.x;
    const uint32_t c = gid.y;
    if (m >= a.m_tokens || c >= a.hc_mult) return;
    const bool active = (a.token_mask_va == 0ull) ||
        (reinterpret_cast<device const uint8_t*>(a.token_mask_va)[m] != 0u);

    const uint32_t tid = lid.x;
    const uint32_t wave = tid >> 5;
    const uint32_t lane = tid & 31u;
    const uint32_t kv_stride = (a.hc_mult + 1u) * a.hidden;

    device uint16_t* res16 = reinterpret_cast<device uint16_t*>(a.res_va) +
        (uint64_t(m) * a.hc_mult + c) * a.hidden;
    device float* res32 = reinterpret_cast<device float*>(a.res_va) +
        (uint64_t(m) * a.hc_mult + c) * a.hidden;
    device const uint16_t* key_row = reinterpret_cast<device const uint16_t*>(a.kv_va) +
        uint64_t(m) * kv_stride + uint64_t(c) * a.hidden;
    device const uint16_t* val_row = reinterpret_cast<device const uint16_t*>(a.kv_va) +
        uint64_t(m) * kv_stride + uint64_t(a.hc_mult) * a.hidden;
    device const float* qkw = reinterpret_cast<device const float*>(a.qk_weight_va) +
        uint64_t(c) * a.hidden;

    threadgroup float s_red[8][4];
    if (tid == 0u) s_red[0][3] = 0.0f;

    const bool vec4 = ((a.hidden & 3u) == 0u) &&
        ((reinterpret_cast<uint64_t>(res16) & 7ull) == 0ull) &&
        ((reinterpret_cast<uint64_t>(key_row) & 7ull) == 0ull) &&
        ((reinterpret_cast<uint64_t>(val_row) & 7ull) == 0ull) &&
        ((reinterpret_cast<uint64_t>(qkw) & 15ull) == 0ull);

    if (active) {
        float h_sq = 0.0f;
        float k_sq = 0.0f;
        float qk_dot = 0.0f;
        if (vec4) {
            const uint32_t h4 = a.hidden >> 2;
            device const uint2* res16_v = reinterpret_cast<device const uint2*>(res16);
            device const float4* res32_v = reinterpret_cast<device const float4*>(res32);
            device const uint2* key_v = reinterpret_cast<device const uint2*>(key_row);
            device const float4* qkw_v = reinterpret_cast<device const float4*>(qkw);
            for (uint32_t d4 = tid; d4 < h4; d4 += 256u) {
                const float4 hv = (a.res_is_f32 != 0u) ? res32_v[d4] : float4(as_type<half4>(res16_v[d4]));
                const float4 kv = float4(as_type<half4>(key_v[d4]));
                const float4 wv = qkw_v[d4];
                h_sq += metal::dot(hv, hv);
                k_sq += metal::dot(kv, kv);
                qk_dot += metal::dot(hv * kv, wv);
            }
        } else {
            for (uint32_t d = tid; d < a.hidden; d += 256u) {
                const float hv = (a.res_is_f32 != 0u) ? res32[d] : hix2_h_bits2f(res16[d]);
                const float kv = hix2_h_bits2f(key_row[d]);
                const float wv = qkw[d];
                h_sq = fma(hv, hv, h_sq);
                k_sq = fma(kv, kv, k_sq);
                qk_dot = fma(hv * kv, wv, qk_dot);
            }
        }
        const float sh = simd_sum(h_sq);
        const float sk = simd_sum(k_sq);
        const float sd = simd_sum(qk_dot);
        if (lane == 0u) {
            s_red[wave][0] = sh;
            s_red[wave][1] = sk;
            s_red[wave][2] = sd;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (tid == 0u) {
            float th = 0.0f, tk = 0.0f, td = 0.0f;
            for (uint32_t w = 0u; w < 8u; ++w) {
                th += s_red[w][0];
                tk += s_red[w][1];
                td += s_red[w][2];
            }
            const float inv_d = 1.0f / float(a.hidden);
            const float rstd = rsqrt(th * inv_d + a.rms_eps) * rsqrt(tk * inv_d + a.rms_eps);
            const float dnorm = td * rstd * a.inv_sqrt_dim;
            const float mag = sqrt(fmax(fabs(dnorm), a.clamp_value));
            const float ssq = (dnorm < 0.0f) ? -mag : mag;
            s_red[0][3] = 1.0f / (1.0f + exp(-ssq));
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const float gate = s_red[0][3];
    if (gate == 0.0f) return;
    if (vec4) {
        const uint32_t h4 = a.hidden >> 2;
        device uint2* res16_v = reinterpret_cast<device uint2*>(res16);
        device float4* res32_v = reinterpret_cast<device float4*>(res32);
        device const uint2* val_v = reinterpret_cast<device const uint2*>(val_row);
        for (uint32_t d4 = tid; d4 < h4; d4 += 256u) {
            const float4 hv = (a.res_is_f32 != 0u) ? res32_v[d4] : float4(as_type<half4>(res16_v[d4]));
            const float4 vv = float4(as_type<half4>(val_v[d4]));
            const float4 outv = fma(float4(gate), vv, hv);
            if (a.res_is_f32 != 0u) res32_v[d4] = outv;
            else res16_v[d4] = as_type<uint2>(half4(outv));
        }
    } else {
        for (uint32_t d = tid; d < a.hidden; d += 256u) {
            const float hv = (a.res_is_f32 != 0u) ? res32[d] : hix2_h_bits2f(res16[d]);
            const float vv = hix2_h_bits2f(val_row[d]);
            const float outv = fma(gate, vv, hv);
            if (a.res_is_f32 != 0u) res32[d] = outv;
            else res16[d] = hix2_f2h_bits(outv);
        }
    }
}

// 3. Collapse HC residual copies via mean(dim=2) into target tap slot
// Grid: (m_tokens, ceil(hidden / 256), 1), Block: (256, 1, 1)
kernel void hix2_ds41_dspark_concat_taps(
    constant Hix2Ds41DsparkTapsArgs& a [[buffer(0)]],
    uint3 gid [[threadgroup_position_in_grid]],
    uint3 lid [[thread_position_in_threadgroup]]) {
    const uint32_t m = gid.x;
    const uint32_t d = gid.y * 256u + lid.x;
    if (m >= a.m_tokens || d >= a.hidden) return;
    const bool res_f32 = (a.io_flags & 1u) != 0u;
    const bool out_f32 = (a.io_flags & 2u) != 0u;
    device const uint16_t* res16 = reinterpret_cast<device const uint16_t*>(a.res_va) +
        uint64_t(m) * a.hc_mult * a.hidden;
    device const float* res32 = reinterpret_cast<device const float*>(a.res_va) +
        uint64_t(m) * a.hc_mult * a.hidden;
    float sum = 0.0f;
    for (uint32_t c = 0u; c < a.hc_mult; ++c) {
        const uint64_t off = uint64_t(c) * a.hidden + d;
        sum += res_f32 ? res32[off] : hix2_h_bits2f(res16[off]);
    }
    const float avg = sum / float(a.hc_mult);
    if (out_f32) {
        device float* out32 = reinterpret_cast<device float*>(a.out_va) +
            (uint64_t(m) * a.n_taps + a.tap_idx) * a.hidden;
        out32[d] = avg;
    } else {
        device uint16_t* out16 = reinterpret_cast<device uint16_t*>(a.out_va) +
            (uint64_t(m) * a.n_taps + a.tap_idx) * a.hidden;
        out16[d] = hix2_f2h_bits(avg);
    }
}

// 4. Commit main_kv into DSpark SWA ring window_va[window_cap, head_dim]
// Grid: (min(m_tokens, window_cap), ceil(head_dim / 256), 1), Block: (256, 1, 1)
kernel void hix2_ds41_dspark_kv_commit(
    constant Hix2Ds41DsparkKvCommitArgs& a [[buffer(0)]],
    uint3 gid [[threadgroup_position_in_grid]],
    uint3 lid [[thread_position_in_threadgroup]]) {
    const uint32_t win_rows = min(a.m_tokens, a.window_cap);
    const uint32_t rm = gid.x;
    const uint32_t d = gid.y * 256u + lid.x;
    if (rm >= win_rows || d >= a.head_dim) return;
    const uint32_t m_idx = (a.m_tokens > a.window_cap) ? (a.m_tokens - a.window_cap + rm) : rm;
    const uint32_t slot = (a.start_pos + m_idx) % a.window_cap;
    device const uint16_t* src = reinterpret_cast<device const uint16_t*>(a.kv_va) + uint64_t(m_idx) * a.head_dim;
    device uint16_t* dst = reinterpret_cast<device uint16_t*>(a.window_va) + uint64_t(slot) * a.head_dim;
    dst[d] = src[d];
}

// 5. DSpark bidirectional draft attention over window[0..min(win, start_pos+1)] + draft_kv[0..block_size]
// Grid: (n_heads, block_size, 1), Block: (128, 1, 1)
kernel void hix2_ds41_dspark_sparse_attn(
    constant Hix2Ds41DsparkSparseAttnArgs& a [[buffer(0)]],
    uint3 gid [[threadgroup_position_in_grid]],
    uint3 lid [[thread_position_in_threadgroup]]) {
    const uint32_t head = gid.x;
    const uint32_t m = gid.y;
    if (head >= a.n_heads || m >= a.block_size) return;

    const uint32_t tid = lid.x;
    const uint32_t wave = tid >> 5;
    const uint32_t lane = tid & 31u;

    device const uint16_t* q_ptr = reinterpret_cast<device const uint16_t*>(a.q_va) +
        (uint64_t(m) * a.n_heads + head) * a.head_dim;
    float qv[16];
    float acc[16];
    for (int b = 0; b < 4; ++b) {
        const uint32_t d = uint32_t(b) * 128u + lane * 4u;
        acc[b * 4 + 0] = 0.0f; acc[b * 4 + 1] = 0.0f; acc[b * 4 + 2] = 0.0f; acc[b * 4 + 3] = 0.0f;
        if (d + 3u < a.head_dim) {
            const uint2 qp = *reinterpret_cast<device const uint2*>(q_ptr + d);
            hix2_unpack_h2_word(qp.x, qv[b * 4 + 0], qv[b * 4 + 1]);
            hix2_unpack_h2_word(qp.y, qv[b * 4 + 2], qv[b * 4 + 3]);
        } else {
            qv[b * 4 + 0] = 0.0f; qv[b * 4 + 1] = 0.0f; qv[b * 4 + 2] = 0.0f; qv[b * 4 + 3] = 0.0f;
        }
    }

    float high = -1.0e30f;
    float denom = 0.0f;
    const uint32_t win_count = min(a.window_cap, a.start_pos + 1u);
    const uint32_t total_keys = win_count + a.block_size;
    device const uint16_t* win_ptr = reinterpret_cast<device const uint16_t*>(a.window_va);
    device const uint16_t* draft_ptr = reinterpret_cast<device const uint16_t*>(a.draft_kv_va);

    for (uint32_t k_idx = wave; k_idx < total_keys; k_idx += 4u) {
        device const uint16_t* key_row = (k_idx < win_count)
            ? (win_ptr + uint64_t(k_idx) * a.head_dim)
            : (draft_ptr + uint64_t(k_idx - win_count) * a.head_dim);
        float kv[16];
        float dot = 0.0f;
        for (int b = 0; b < 4; ++b) {
            const uint32_t d = uint32_t(b) * 128u + lane * 4u;
            if (d + 3u < a.head_dim) {
                const uint2 kp = *reinterpret_cast<device const uint2*>(key_row + d);
                float k0, k1, k2, k3;
                hix2_unpack_h2_word(kp.x, k0, k1);
                hix2_unpack_h2_word(kp.y, k2, k3);
                kv[b * 4 + 0] = k0; kv[b * 4 + 1] = k1; kv[b * 4 + 2] = k2; kv[b * 4 + 3] = k3;
                dot = fma(qv[b * 4 + 0], k0, fma(qv[b * 4 + 1], k1, fma(qv[b * 4 + 2], k2, fma(qv[b * 4 + 3], k3, dot))));
            } else {
                kv[b * 4 + 0] = 0.0f; kv[b * 4 + 1] = 0.0f; kv[b * 4 + 2] = 0.0f; kv[b * 4 + 3] = 0.0f;
            }
        }
        const float score = simd_sum(dot) * a.scale;
        const float next_high = fmax(high, score);
        const float corr = exp(high - next_high);
        const float p = exp(score - next_high);
        denom = denom * corr + p;
        high = next_high;
        for (int j = 0; j < 16; ++j) acc[j] = fma(p, kv[j], acc[j] * corr);
    }

    threadgroup float s_high[4];
    threadgroup float s_denom[4];
    threadgroup float s_acc[4][512];
    if (lane == 0u) {
        s_high[wave] = high;
        s_denom[wave] = denom;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const float sink_val = reinterpret_cast<device const float*>(a.sink_va)[head];
    const float max_high = fmax(fmax(s_high[0], s_high[1]), fmax(fmax(s_high[2], s_high[3]), sink_val));
    const float corr_w = (denom > 0.0f) ? exp(high - max_high) : 0.0f;
    for (int b = 0; b < 4; ++b) {
        const uint32_t d = uint32_t(b) * 128u + lane * 4u;
        if (d + 3u < a.head_dim) {
            s_acc[wave][d + 0u] = acc[b * 4 + 0] * corr_w;
            s_acc[wave][d + 1u] = acc[b * 4 + 1] * corr_w;
            s_acc[wave][d + 2u] = acc[b * 4 + 2] * corr_w;
            s_acc[wave][d + 3u] = acc[b * 4 + 3] * corr_w;
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    float tot_denom = exp(sink_val - max_high);
    for (uint32_t w = 0u; w < 4u; ++w) {
        if (s_denom[w] > 0.0f) tot_denom += s_denom[w] * exp(s_high[w] - max_high);
    }
    const float inv_denom = 1.0f / tot_denom;
    device uint16_t* out_row = reinterpret_cast<device uint16_t*>(a.out_va) +
        (uint64_t(m) * a.n_heads + head) * a.head_dim;
    const uint32_t d0 = tid * 4u;
    if (d0 + 3u < a.head_dim) {
        for (uint32_t j = 0u; j < 4u; ++j) {
            const float sum_v = (s_acc[0][d0 + j] + s_acc[1][d0 + j]) + (s_acc[2][d0 + j] + s_acc[3][d0 + j]);
            out_row[d0 + j] = hix2_f2h_bits(sum_v * inv_denom);
        }
    }
}

// 6. DSpark Markov Head logits += markov_head @ markov_embed[token_id] + copy markov_embed
// Grid: (ceil(vocab / 4), 1, 1), Block: (128, 1, 1)
kernel void hix2_ds41_dspark_markov_bias(
    constant Hix2Ds41DsparkMarkovArgs& a [[buffer(0)]],
    uint3 gid [[threadgroup_position_in_grid]],
    uint3 lid [[thread_position_in_threadgroup]]) {
    const uint32_t tid = lid.x;
    const uint32_t wave = tid >> 5;
    const uint32_t lane = tid & 31u;
    const uint32_t v_row = gid.x * 4u + wave;

    device const uint16_t* emb_row = reinterpret_cast<device const uint16_t*>(a.markov_embed_va) +
        uint64_t(a.token_id) * a.rank;
    if (gid.x == 0u && a.out_embed_va != 0ull) {
        for (uint32_t r = tid; r < a.rank; r += 128u) {
            const float ev = (a.w_is_bf16 != 0u) ? hix2_bf16_bits2f(emb_row[r]) : hix2_h_bits2f(emb_row[r]);
            if (a.out_embed_f16 != 0u) reinterpret_cast<device uint16_t*>(a.out_embed_va)[r] = hix2_f2h_bits(ev);
            else reinterpret_cast<device float*>(a.out_embed_va)[r] = ev;
        }
    }
    if (v_row >= a.vocab) return;

    device const uint16_t* w_row = reinterpret_cast<device const uint16_t*>(a.markov_head_va) +
        uint64_t(v_row) * a.rank;
    float acc = 0.0f;
    if ((a.rank & 7u) == 0u &&
        ((reinterpret_cast<uint64_t>(emb_row) & 15ull) == 0ull) &&
        ((reinterpret_cast<uint64_t>(w_row) & 15ull) == 0ull)) {
        float4 acc4 = float4(0.0f);
        for (uint32_t r = lane * 8u; r < a.rank; r += 256u) {
            const uint4 ev4 = *reinterpret_cast<device const uint4*>(emb_row + r);
            const uint4 wv4 = *reinterpret_cast<device const uint4*>(w_row + r);
            float4 e_lo, e_hi, w_lo, w_hi;
            if (a.w_is_bf16 != 0u) {
                e_lo = as_type<float4>(uint4((ev4.x & 0xFFFFu) << 16, (ev4.x >> 16) << 16, (ev4.y & 0xFFFFu) << 16, (ev4.y >> 16) << 16));
                e_hi = as_type<float4>(uint4((ev4.z & 0xFFFFu) << 16, (ev4.z >> 16) << 16, (ev4.w & 0xFFFFu) << 16, (ev4.w >> 16) << 16));
                w_lo = as_type<float4>(uint4((wv4.x & 0xFFFFu) << 16, (wv4.x >> 16) << 16, (wv4.y & 0xFFFFu) << 16, (wv4.y >> 16) << 16));
                w_hi = as_type<float4>(uint4((wv4.z & 0xFFFFu) << 16, (wv4.z >> 16) << 16, (wv4.w & 0xFFFFu) << 16, (wv4.w >> 16) << 16));
            } else {
                const half2 he0 = as_type<half2>(ev4.x), he1 = as_type<half2>(ev4.y), he2 = as_type<half2>(ev4.z), he3 = as_type<half2>(ev4.w);
                const half2 hw0 = as_type<half2>(wv4.x), hw1 = as_type<half2>(wv4.y), hw2 = as_type<half2>(wv4.z), hw3 = as_type<half2>(wv4.w);
                e_lo = float4(float(he0.x), float(he0.y), float(he1.x), float(he1.y));
                e_hi = float4(float(he2.x), float(he2.y), float(he3.x), float(he3.y));
                w_lo = float4(float(hw0.x), float(hw0.y), float(hw1.x), float(hw1.y));
                w_hi = float4(float(hw2.x), float(hw2.y), float(hw3.x), float(hw3.y));
            }
            acc4 = fma(e_lo, w_lo, fma(e_hi, w_hi, acc4));
        }
        acc = (acc4.x + acc4.y) + (acc4.z + acc4.w);
    } else {
        for (uint32_t r = lane; r < a.rank; r += 32u) {
            const float ev = (a.w_is_bf16 != 0u) ? hix2_bf16_bits2f(emb_row[r]) : hix2_h_bits2f(emb_row[r]);
            const float wv = (a.w_is_bf16 != 0u) ? hix2_bf16_bits2f(w_row[r]) : hix2_h_bits2f(w_row[r]);
            acc = fma(ev, wv, acc);
        }
    }
    acc = simd_sum(acc);
    if (lane == 0u) {
        reinterpret_cast<device float*>(a.logits_va)[v_row] += acc;
    }
}

// 7. DSpark Confidence Head: proj(cat[hidden, markov_embed]) -> float[block_size]
// Grid: (block_size, 1, 1), Block: (256, 1, 1)
kernel void hix2_ds41_dspark_confidence(
    constant Hix2Ds41DsparkConfidenceArgs& a [[buffer(0)]],
    uint3 gid [[threadgroup_position_in_grid]],
    uint3 lid [[thread_position_in_threadgroup]]) {
    const uint32_t b = gid.x;
    if (b >= a.block_size) return;
    const uint32_t tid = lid.x;
    const uint32_t tot_dim = a.hidden + a.rank;
    device const uint16_t* hid = reinterpret_cast<device const uint16_t*>(a.hidden_va) + uint64_t(b) * a.hidden;
    device const uint16_t* emb = reinterpret_cast<device const uint16_t*>(a.markov_embed_va) + uint64_t(b) * a.rank;
    device const uint16_t* pw16 = reinterpret_cast<device const uint16_t*>(a.proj_w_va);
    device const float* pw32 = reinterpret_cast<device const float*>(a.proj_w_va);

    float acc = 0.0f;
    for (uint32_t i = tid; i < tot_dim; i += 256u) {
        const float xv = (i < a.hidden) ? hix2_h_bits2f(hid[i]) : hix2_h_bits2f(emb[i - a.hidden]);
        const float wv = (a.w_dtype == 2u) ? pw32[i] : ((a.w_dtype == 1u) ? hix2_bf16_bits2f(pw16[i]) : hix2_h_bits2f(pw16[i]));
        acc = fma(xv, wv, acc);
    }
    threadgroup float s_red[8];
    const float sum = hix2_block_sum_256_f32(acc, s_red, tid);
    if (tid == 0u) reinterpret_cast<device float*>(a.out_conf_va)[b] = sum;
}

// 8. Sort routed expert IDs into padded blocks for `hix2_mxfp4_moe_gemv_f16` / `gemm_f16`
// Grid: (1, 1, 1), Block: (256, 1, 1)
kernel void hix2_ds41_mxfp_moe_sort(
    constant Hix2Ds41MxfpMoeSortArgs& a [[buffer(0)]],
    uint3 lid [[thread_position_in_threadgroup]]) {
    const uint32_t tid = lid.x;
    if (a.n_experts > 512u || a.block_m == 0u) return;
    threadgroup atomic_uint s_cnt[512];
    threadgroup uint32_t s_start[512];
    threadgroup atomic_uint s_pos[512];

    const uint32_t pairs = a.size_m * a.top_k;
    device const int32_t* eids = reinterpret_cast<device const int32_t*>(a.eids_va);
    device int32_t* sorted_ids = reinterpret_cast<device int32_t*>(a.sorted_token_ids_va);
    device int32_t* expert_ids = reinterpret_cast<device int32_t*>(a.expert_ids_va);
    device int32_t* num_pad = reinterpret_cast<device int32_t*>(a.num_tokens_post_padded_va);

    for (uint32_t e = tid; e < a.n_experts; e += 256u) {
        atomic_store_explicit(&s_cnt[e], 0u, memory_order_relaxed);
        atomic_store_explicit(&s_pos[e], 0u, memory_order_relaxed);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (uint32_t p = tid; p < pairs; p += 256u) {
        const uint32_t eid = static_cast<uint32_t>(eids[p]) % a.n_experts;
        atomic_fetch_add_explicit(&s_cnt[eid], 1u, memory_order_relaxed);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (tid == 0u) {
        uint32_t pos = 0u;
        for (uint32_t e = 0u; e < a.n_experts; ++e) {
            const uint32_t cnt = atomic_load_explicit(&s_cnt[e], memory_order_relaxed);
            if (cnt > 0u) {
                s_start[e] = pos;
                const uint32_t padded = ((cnt + a.block_m - 1u) / a.block_m) * a.block_m;
                const uint32_t b0 = pos / a.block_m;
                const uint32_t nb = padded / a.block_m;
                for (uint32_t bi = 0u; bi < nb; ++bi) expert_ids[b0 + bi] = int32_t(e);
                for (uint32_t pi = cnt; pi < padded; ++pi) sorted_ids[pos + pi] = int32_t(pairs);
                pos += padded;
            }
        }
        *num_pad = int32_t(pos);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (uint32_t p = tid; p < pairs; p += 256u) {
        const uint32_t eid = static_cast<uint32_t>(eids[p]) % a.n_experts;
        const uint32_t slot = atomic_fetch_add_explicit(&s_pos[eid], 1u, memory_order_relaxed);
        sorted_ids[s_start[eid] + slot] = int32_t(p);
    }
}

// 9. Per-row safe f32 -> f16 scaling (preserves exact values when max_abs <= max_abs_target;
//    scales down uniformly before pure-linear + RMSNorm when residual channels > 65504).
// Grid: (m_tokens, 1, 1), Block: (256, 1, 1)
kernel void hix2_ds41_safe_scale_f32_to_f16(
    constant Hix2Ds41SafeScaleF32ToF16Args& a [[buffer(0)]],
    uint3 gid [[threadgroup_position_in_grid]],
    uint3 lid [[thread_position_in_threadgroup]]) {
    const uint32_t m = gid.x;
    if (m >= a.m_tokens) return;
    const uint32_t tid = lid.x;
    const uint32_t wave = tid >> 5;
    const uint32_t lane = tid & 31u;

    device const float* src = reinterpret_cast<device const float*>(a.src_va) + uint64_t(m) * a.row_elems;
    device uint16_t* dst = reinterpret_cast<device uint16_t*>(a.dst_va) + uint64_t(m) * a.row_elems;

    float local_max = 0.0f;
    for (uint32_t d = tid; d < a.row_elems; d += 256u) {
        local_max = fmax(local_max, fabs(src[d]));
    }
    const float wmax = simd_max(local_max);
    threadgroup float s_max[8];
    if (lane == 0u) s_max[wave] = wmax;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid == 0u) {
        float rmax = 0.0f;
        for (uint32_t w = 0u; w < 8u; ++w) rmax = fmax(rmax, s_max[w]);
        s_max[0] = (rmax > a.max_abs_target) ? (a.max_abs_target / rmax) : 1.0f;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const float sc = s_max[0];
    for (uint32_t d = tid; d < a.row_elems; d += 256u) {
        dst[d] = hix2_f2h_bits(src[d] * sc);
    }
}

kernel void hix2_ds41_remap_i32(
    constant Hix2Ds41RemapI32Args& a [[buffer(0)]],
    uint gid [[thread_position_in_grid]]) {
    if (gid >= a.n_elems) return;
    device const int32_t* map = reinterpret_cast<device const int32_t*>(a.map_va);
    device int32_t* vals = reinterpret_cast<device int32_t*>(a.vals_va);
    const int32_t v = vals[gid];
    if (v >= 0 && uint32_t(v) < a.map_len) vals[gid] = map[v];
}

// 9. Indirect Markov step: reads token_id from tok_ids_va[tok_idx], caches embedding in LDS, 4 rows/wave.
// Grid: (ceil(vocab / 16), 1, 1), Block: (128, 1, 1)
kernel void hix2_ds41_dspark_markov_bias_step(
    constant Hix2Ds41DsparkMarkovStepArgs& a [[buffer(0)]],
    uint3 gid [[threadgroup_position_in_grid]],
    uint3 lid [[thread_position_in_threadgroup]]) {
    const uint32_t tid = lid.x;
    const uint32_t wave = tid >> 5;
    const uint32_t lane = tid & 31u;
    const uint32_t tok_id = reinterpret_cast<device const uint32_t*>(a.tok_ids_va)[a.tok_idx];
    const uint32_t emb_vocab = (a.pad0 != 0u) ? a.pad0 : a.vocab;
    const uint64_t tok_off = (tok_id < emb_vocab) ? uint64_t(tok_id) * a.rank : 0ull;
    device const uint16_t* emb_row = reinterpret_cast<device const uint16_t*>(a.markov_embed_va) + tok_off;

    threadgroup float s_emb[256];
    if (a.rank <= 256u) {
        for (uint32_t r = tid; r < a.rank; r += 128u) {
            const float ev = (tok_id < emb_vocab) ? ((a.w_is_bf16 != 0u) ? hix2_bf16_bits2f(emb_row[r]) : hix2_h_bits2f(emb_row[r])) : 0.0f;
            s_emb[r] = ev;
            if (gid.x == 0u && a.out_embed_va != 0ull) {
                if (a.out_embed_f16 != 0u) reinterpret_cast<device uint16_t*>(a.out_embed_va)[r] = hix2_f2h_bits(ev);
                else reinterpret_cast<device float*>(a.out_embed_va)[r] = ev;
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    } else if (gid.x == 0u && a.out_embed_va != 0ull) {
        for (uint32_t r = tid; r < a.rank; r += 128u) {
            const float ev = (tok_id < emb_vocab) ? ((a.w_is_bf16 != 0u) ? hix2_bf16_bits2f(emb_row[r]) : hix2_h_bits2f(emb_row[r])) : 0.0f;
            if (a.out_embed_f16 != 0u) reinterpret_cast<device uint16_t*>(a.out_embed_va)[r] = hix2_f2h_bits(ev);
            else reinterpret_cast<device float*>(a.out_embed_va)[r] = ev;
        }
    }

    const uint32_t v_base = gid.x * 16u + wave * 4u;
    if (v_base >= a.vocab) return;

    device const uint16_t* h_base = reinterpret_cast<device const uint16_t*>(a.markov_head_va);
    device float* logits = reinterpret_cast<device float*>(a.logits_va);
    const bool fast4 = (v_base + 3u < a.vocab) && (a.rank <= 256u) && ((a.rank & 7u) == 0u) &&
        ((reinterpret_cast<uint64_t>(h_base) & 15ull) == 0ull);

    if (fast4) {
        device const uint16_t* hr0 = h_base + uint64_t(v_base + 0u) * a.rank;
        device const uint16_t* hr1 = h_base + uint64_t(v_base + 1u) * a.rank;
        device const uint16_t* hr2 = h_base + uint64_t(v_base + 2u) * a.rank;
        device const uint16_t* hr3 = h_base + uint64_t(v_base + 3u) * a.rank;
        float acc0 = 0.0f, acc1 = 0.0f, acc2 = 0.0f, acc3 = 0.0f;
        for (uint32_t r = lane * 8u; r < a.rank; r += 256u) {
            const float4 el = *reinterpret_cast<threadgroup const float4*>(&s_emb[r]);
            const float4 eh = *reinterpret_cast<threadgroup const float4*>(&s_emb[r + 4u]);
            const uint4 w0 = *reinterpret_cast<device const uint4*>(hr0 + r);
            const uint4 w1 = *reinterpret_cast<device const uint4*>(hr1 + r);
            const uint4 w2 = *reinterpret_cast<device const uint4*>(hr2 + r);
            const uint4 w3 = *reinterpret_cast<device const uint4*>(hr3 + r);
            if (a.w_is_bf16 != 0u) {
                acc0 += dot(el, as_type<float4>(uint4((w0.x & 0xFFFFu) << 16, (w0.x >> 16) << 16, (w0.y & 0xFFFFu) << 16, (w0.y >> 16) << 16)))
                      + dot(eh, as_type<float4>(uint4((w0.z & 0xFFFFu) << 16, (w0.z >> 16) << 16, (w0.w & 0xFFFFu) << 16, (w0.w >> 16) << 16)));
                acc1 += dot(el, as_type<float4>(uint4((w1.x & 0xFFFFu) << 16, (w1.x >> 16) << 16, (w1.y & 0xFFFFu) << 16, (w1.y >> 16) << 16)))
                      + dot(eh, as_type<float4>(uint4((w1.z & 0xFFFFu) << 16, (w1.z >> 16) << 16, (w1.w & 0xFFFFu) << 16, (w1.w >> 16) << 16)));
                acc2 += dot(el, as_type<float4>(uint4((w2.x & 0xFFFFu) << 16, (w2.x >> 16) << 16, (w2.y & 0xFFFFu) << 16, (w2.y >> 16) << 16)))
                      + dot(eh, as_type<float4>(uint4((w2.z & 0xFFFFu) << 16, (w2.z >> 16) << 16, (w2.w & 0xFFFFu) << 16, (w2.w >> 16) << 16)));
                acc3 += dot(el, as_type<float4>(uint4((w3.x & 0xFFFFu) << 16, (w3.x >> 16) << 16, (w3.y & 0xFFFFu) << 16, (w3.y >> 16) << 16)))
                      + dot(eh, as_type<float4>(uint4((w3.z & 0xFFFFu) << 16, (w3.z >> 16) << 16, (w3.w & 0xFFFFu) << 16, (w3.w >> 16) << 16)));
            } else {
                acc0 += dot(el, float4(as_type<half4>(uint2(w0.x, w0.y)))) + dot(eh, float4(as_type<half4>(uint2(w0.z, w0.w))));
                acc1 += dot(el, float4(as_type<half4>(uint2(w1.x, w1.y)))) + dot(eh, float4(as_type<half4>(uint2(w1.z, w1.w))));
                acc2 += dot(el, float4(as_type<half4>(uint2(w2.x, w2.y)))) + dot(eh, float4(as_type<half4>(uint2(w2.z, w2.w))));
                acc3 += dot(el, float4(as_type<half4>(uint2(w3.x, w3.y)))) + dot(eh, float4(as_type<half4>(uint2(w3.z, w3.w))));
            }
        }
        const float s0 = simd_sum(acc0), s1 = simd_sum(acc1), s2 = simd_sum(acc2), s3 = simd_sum(acc3);
        if (lane == 0u) {
            logits[v_base + 0u] += s0;
            logits[v_base + 1u] += s1;
            logits[v_base + 2u] += s2;
            logits[v_base + 3u] += s3;
        }
        return;
    }

    for (uint32_t i = 0u; i < 4u; ++i) {
        const uint32_t v = v_base + i;
        if (v >= a.vocab) break;
        device const uint16_t* hr = h_base + uint64_t(v) * a.rank;
        float acc = 0.0f;
        for (uint32_t r = lane; r < a.rank; r += 32u) {
            const float ev = (a.rank <= 256u)
                ? s_emb[r]
                : ((tok_id < emb_vocab) ? ((a.w_is_bf16 != 0u) ? hix2_bf16_bits2f(emb_row[r]) : hix2_h_bits2f(emb_row[r])) : 0.0f);
            const float hv = (a.w_is_bf16 != 0u) ? hix2_bf16_bits2f(hr[r]) : hix2_h_bits2f(hr[r]);
            acc = fma(ev, hv, acc);
        }
        const float s = simd_sum(acc);
        if (lane == 0u) logits[v] += s;
    }
}

// 10. MQA-fused DSpark Sparse Attention: 8 Q heads per TG share cooperative KV tile loads in LDS.
// Grid: (ceil(n_heads / 8), block_size, 1), Block: (256, 1, 1)
kernel void hix2_ds41_dspark_sparse_attn_mqa(
    constant Hix2Ds41DsparkSparseAttnArgs& a [[buffer(0)]],
    uint3 gid [[threadgroup_position_in_grid]],
    uint3 lid [[thread_position_in_threadgroup]]) {
    if (a.head_dim == 0u || a.head_dim > 512u || a.block_size == 0u) return;
    const uint32_t tid = lid.x;
    const uint32_t wave = tid >> 5;
    const uint32_t lane = tid & 31u;
    const uint32_t bi = gid.y;
    const uint32_t hi = gid.x * 8u + wave;
    if (bi >= a.block_size) return;

    const uint32_t win_cnt = min(a.start_pos + 1u, a.window_cap);
    const uint32_t base_pos = (a.start_pos + 1u) - win_cnt;
    const uint32_t tot_keys = win_cnt + a.block_size;
    const uint32_t n_elem = (a.head_dim - lane + 31u) / 32u;

    device const uint16_t* q_ptr = reinterpret_cast<device const uint16_t*>(a.q_va) +
        uint64_t(bi * a.n_heads + min(hi, a.n_heads - 1u)) * a.head_dim;
    float q_reg[16];
    float o_acc[16];
    for (uint32_t i = 0u; i < 16u; ++i) {
        q_reg[i] = 0.0f;
        o_acc[i] = 0.0f;
    }
    if (hi < a.n_heads) {
        for (uint32_t i = 0u; i < n_elem; ++i) {
            q_reg[i] = hix2_h_bits2f(q_ptr[lane + i * 32u]);
        }
    }

    device const uint16_t* win_ptr = reinterpret_cast<device const uint16_t*>(a.window_va);
    device const uint16_t* dkv_ptr = reinterpret_cast<device const uint16_t*>(a.draft_kv_va);
    threadgroup uint16_t s_kv[8][512];
    const bool u4_kv = ((a.head_dim & 7u) == 0u) &&
        ((reinterpret_cast<uint64_t>(a.window_va) & 15ull) == 0ull) &&
        ((reinterpret_cast<uint64_t>(a.draft_kv_va) & 15ull) == 0ull);

    float m_i = -1.0e30f;
    float l_i = 0.0f;
    for (uint32_t k0 = 0u; k0 < tot_keys; k0 += 8u) {
        const uint32_t tile_cnt = min(8u, tot_keys - k0);
        if (wave < tile_cnt) {
            const uint32_t ki = k0 + wave;
            device const uint16_t* src_row = (ki < win_cnt)
                ? (win_ptr + uint64_t((base_pos + ki) % a.window_cap) * a.head_dim)
                : (dkv_ptr + uint64_t(ki - win_cnt) * a.head_dim);
            if (u4_kv) {
                for (uint32_t d = lane * 8u; d < a.head_dim; d += 256u) {
                    *reinterpret_cast<threadgroup uint4*>(&s_kv[wave][d]) = *reinterpret_cast<device const uint4*>(src_row + d);
                }
            } else {
                for (uint32_t d = lane; d < a.head_dim; d += 32u) s_kv[wave][d] = src_row[d];
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        if (hi < a.n_heads) {
            for (uint32_t j = 0u; j < tile_cnt; ++j) {
                float dot_q = 0.0f;
                for (uint32_t i = 0u; i < n_elem; ++i) {
                    dot_q = fma(q_reg[i], hix2_h_bits2f(s_kv[j][lane + i * 32u]), dot_q);
                }
                const float sc = simd_sum(dot_q) * a.scale;
                const float m_new = max(m_i, sc);
                const float alpha = exp(m_i - m_new);
                const float p = exp(sc - m_new);
                l_i = fma(l_i, alpha, p);
                for (uint32_t i = 0u; i < n_elem; ++i) {
                    o_acc[i] = fma(o_acc[i], alpha, p * hix2_h_bits2f(s_kv[j][lane + i * 32u]));
                }
                m_i = m_new;
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    if (hi < a.n_heads) {
        const float sink = reinterpret_cast<device const float*>(a.sink_va)[hi];
        const float m_new = max(m_i, sink);
        const float alpha = exp(m_i - m_new);
        const float l_tot = l_i * alpha + exp(sink - m_new);
        const float inv_l = (l_tot > 0.0f) ? (alpha / l_tot) : 0.0f;
        device uint16_t* out_ptr = reinterpret_cast<device uint16_t*>(a.out_va) + uint64_t(bi * a.n_heads + hi) * a.head_dim;
        for (uint32_t i = 0u; i < n_elem; ++i) {
            out_ptr[lane + i * 32u] = hix2_f2h_bits(o_acc[i] * inv_l);
        }
    }
}
