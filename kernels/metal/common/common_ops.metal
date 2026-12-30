#include "hix2_metal_common.h"

// ---------------------------------------------------------------------------
// 1. RMSNorm (FP32 -> FP16 / optional FP32): grid=(m_tokens), block=(256)
// ---------------------------------------------------------------------------
kernel void hix2_rms_norm_f32_to_f16(
    constant Hix2RmsNormArgs& args [[buffer(0)]],
    uint3 gid [[threadgroup_position_in_grid]],
    uint3 lid [[thread_position_in_threadgroup]]) {
    threadgroup float lds_red[8];
    const uint32_t t = gid.x;
    if (t >= args.m_tokens) return;
    const uint32_t tid = lid.x;
    const uint64_t off = uint64_t(t) * args.hidden_size;

    device const float* x0 = reinterpret_cast<device const float*>(args.x0_va);
    device const float* x1 = reinterpret_cast<device const float*>(args.x1_va);
    device const float* w = reinterpret_cast<device const float*>(args.weight_va);
    device uint16_t* out16 = reinterpret_cast<device uint16_t*>(args.out_f16_va);
    device float* out32 = reinterpret_cast<device float*>(args.out_f32_va);

    float sq = 0.0f;
    for (uint32_t h = tid; h < args.hidden_size; h += 256u) {
        float v = x0[off + h];
        if (x1 != nullptr) v += x1[off + h];
        sq += v * v;
    }
    const float mean_sq = hix2_block_sum_256_f32(sq, lds_red, tid) / float(args.hidden_size);
    const float inv_rms = rsqrt(mean_sq + args.eps);

    for (uint32_t h = tid; h < args.hidden_size; h += 256u) {
        float v = x0[off + h];
        if (x1 != nullptr) v += x1[off + h];
        float y = v * inv_rms;
        if (w != nullptr) y *= w[h];
        if (out32 != nullptr) out32[off + h] = y;
        if (out16 != nullptr) out16[off + h] = hix2_f2h_bits(y);
    }
}

// ---------------------------------------------------------------------------
// 2. Dense FP16 GEMV: grid=((n_rows + 1)/2, m_tokens, 1), block=(64, 1, 1)
// ---------------------------------------------------------------------------
kernel void hix2_dense_gemv_f16(
    constant Hix2DenseGemvArgs& args [[buffer(0)]],
    uint3 gid [[threadgroup_position_in_grid]],
    uint3 lid [[thread_position_in_threadgroup]]) {
    const uint32_t t = gid.y;
    if (t >= args.m_tokens) return;
    const uint32_t tid = lid.x;
    const uint32_t wave = tid >> 5;
    const uint32_t lane = tid & 31u;
    const uint32_t row = gid.x * 2u + wave;
    if (row >= args.n_rows) return;

    device const uint16_t* x_row = reinterpret_cast<device const uint16_t*>(args.x_va) + uint64_t(t) * args.k_cols;
    device const uint16_t* w_row = reinterpret_cast<device const uint16_t*>(args.w_va) + uint64_t(row) * args.k_cols;
    float acc = 0.0f;

    const bool aligned_u4 = ((args.k_cols & 7u) == 0u) &&
        (((args.x_va + uint64_t(t) * args.k_cols * 2ull) | (args.w_va + uint64_t(row) * args.k_cols * 2ull)) & 15ull) == 0ull;
    if (aligned_u4) {
        const uint32_t nv4 = args.k_cols >> 3;
        device const uint4* x4 = reinterpret_cast<device const uint4*>(x_row);
        device const uint4* w4 = reinterpret_cast<device const uint4*>(w_row);
        for (uint32_t i = lane; i < nv4; i += 32u) {
            acc = hix2_dot_u4_f16(x4[i], w4[i], acc);
        }
    } else if ((args.k_cols & 1u) == 0u && (((uint64_t(x_row) | uint64_t(w_row)) & 3ull) == 0ull)) {
        const uint32_t n2 = args.k_cols >> 1;
        device const uint32_t* x2 = reinterpret_cast<device const uint32_t*>(x_row);
        device const uint32_t* w2 = reinterpret_cast<device const uint32_t*>(w_row);
        for (uint32_t i = lane; i < n2; i += 32u) {
            acc = hix2_dot2_u32(x2[i], w2[i], acc);
        }
    } else {
        for (uint32_t i = lane; i < args.k_cols; i += 32u) {
            acc = fma(hix2_h_bits2f(x_row[i]), hix2_h_bits2f(w_row[i]), acc);
        }
    }

    acc = simd_sum(acc);
    if (lane == 0u) {
        const uint64_t idx = uint64_t(t) * args.n_rows + row;
        if (args.out_f32_va != 0ull) {
            reinterpret_cast<device float*>(args.out_f32_va)[idx] = acc;
        }
        if (args.out_f16_va != 0ull) {
            reinterpret_cast<device uint16_t*>(args.out_f16_va)[idx] = hix2_f2h_bits(acc);
        }
    }
}

// Multi-M FP16 GEMV: grid=((n_rows+3)/4, (m_tokens+7)/8, 1), block=(128, 1, 1)
kernel void hix2_dense_gemv_f16_m8(
    constant Hix2DenseGemvArgs& args [[buffer(0)]],
    uint3 gid [[threadgroup_position_in_grid]],
    uint3 lid [[thread_position_in_threadgroup]]) {
    const uint32_t m_base = gid.y * 8u;
    if (m_base >= args.m_tokens || args.n_rows == 0u || args.k_cols == 0u) return;
    const uint32_t rem_raw = args.m_tokens - m_base;
    const uint32_t rem_m = (rem_raw > 8u) ? 8u : rem_raw;

    const uint32_t tid = lid.x;
    const uint32_t wave = tid >> 5;
    const uint32_t lane = tid & 31u;
    const uint32_t row = gid.x * 4u + wave;
    if (row >= args.n_rows) return;

    device const uint16_t* x_base = reinterpret_cast<device const uint16_t*>(args.x_va) + uint64_t(m_base) * args.k_cols;
    device const uint16_t* w_row = reinterpret_cast<device const uint16_t*>(args.w_va) + uint64_t(row) * args.k_cols;
    float acc[8];
    for (uint32_t m = 0u; m < 8u; ++m) acc[m] = 0.0f;

    const bool can_u4 = ((args.k_cols & 7u) == 0u) && (((uint64_t(x_base) | uint64_t(w_row)) & 15ull) == 0ull);
    if (can_u4) {
        const uint32_t nv4 = args.k_cols >> 3;
        device const uint4* w4 = reinterpret_cast<device const uint4*>(w_row);
        for (uint32_t i = lane; i < nv4; i += 32u) {
            const uint4 wv = w4[i];
            for (uint32_t m = 0u; m < rem_m; ++m) {
                device const uint4* xm = reinterpret_cast<device const uint4*>(x_base + uint64_t(m) * args.k_cols);
                acc[m] = hix2_dot_u4_f16(xm[i], wv, acc[m]);
            }
        }
    } else {
        for (uint32_t i = lane; i < args.k_cols; i += 32u) {
            const float wv = hix2_h_bits2f(w_row[i]);
            for (uint32_t m = 0u; m < rem_m; ++m) {
                acc[m] = fma(hix2_h_bits2f(x_base[uint64_t(m) * args.k_cols + i]), wv, acc[m]);
            }
        }
    }

    for (uint32_t m = 0u; m < rem_m; ++m) {
        const float tot = simd_sum(acc[m]);
        if (lane == 0u) {
            const uint64_t idx = uint64_t(m_base + m) * args.n_rows + row;
            if (args.out_f32_va != 0ull) reinterpret_cast<device float*>(args.out_f32_va)[idx] = tot;
            if (args.out_f16_va != 0ull) reinterpret_cast<device uint16_t*>(args.out_f16_va)[idx] = hix2_f2h_bits(tot);
        }
    }
}

// Fused dual-matrix FP16 GEMV (e.g. GDN in_proj_a + in_proj_b, m_tokens in 1..8).
// 1 row/TG, 8 waves splitting K -> 64 TGs on M5U (100% cores), 7.33x faster than 2x dense_gemv_f16_m8!
// Grid: (n_a + n_b, 1, 1), Threadgroup: (256, 1, 1).
struct Hix2DenseGemvPairArgs {
    uint64_t x_va;
    uint64_t w_a_va;
    uint64_t w_b_va;
    uint64_t out_a_va;
    uint64_t out_b_va;
    uint32_t m_tokens;
    uint32_t n_a;
    uint32_t n_b;
    uint32_t k_cols;
    uint32_t use_slc;
};

kernel void hix2_dense_gemv_pair_f16(
    constant Hix2DenseGemvPairArgs& args [[buffer(0)]],
    uint3 bg [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]]) {
    const uint32_t M = args.m_tokens;
    if (M == 0u || M > 8u || bg.x >= (args.n_a + args.n_b)) return;
    const bool is_b = (bg.x >= args.n_a);
    const uint32_t row = is_b ? (bg.x - args.n_a) : bg.x;
    const uint32_t N = is_b ? args.n_b : args.n_a;
    const uint32_t K = args.k_cols;
    const uint32_t wave = tid >> 5;
    const uint32_t lane = tid & 31u;
    threadgroup float s_red[8 * 8];

    device const uint16_t* x_base = reinterpret_cast<device const uint16_t*>(args.x_va);
    device const uint16_t* w_row = reinterpret_cast<device const uint16_t*>(is_b ? args.w_b_va : args.w_a_va) + uint64_t(row) * K;
    float acc[8] = { 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f };

    if ((K & 7u) == 0u && (((uint64_t(x_base) | uint64_t(w_row)) & 15ull) == 0ull)) {
        const uint32_t nv4 = K >> 3;
        device const uint4* w4 = reinterpret_cast<device const uint4*>(w_row);
        device const uint4* xb = reinterpret_cast<device const uint4*>(x_base);
        for (uint32_t i = tid; i < nv4; i += 256u) {
            const uint4 wv = w4[i];
            #pragma unroll
            for (uint32_t m = 0u; m < 8u; ++m) {
                if (m < M) acc[m] = hix2_dot_u4_f16(xb[uint64_t(m) * nv4 + i], wv, acc[m]);
            }
        }
    } else {
        for (uint32_t i = tid; i < K; i += 256u) {
            const float wv = hix2_h_bits2f(w_row[i]);
            for (uint32_t m = 0u; m < M; ++m) {
                acc[m] = fma(hix2_h_bits2f(x_base[uint64_t(m) * K + i]), wv, acc[m]);
            }
        }
    }
    #pragma unroll
    for (uint32_t m = 0u; m < 8u; ++m) {
        if (m < M) {
            const float ws = simd_sum(acc[m]);
            if (lane == 0u) s_red[m * 8u + wave] = ws;
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid == 0u) {
        device uint16_t* dst = reinterpret_cast<device uint16_t*>(is_b ? args.out_b_va : args.out_a_va);
        for (uint32_t m = 0u; m < M; ++m) {
            float tot = 0.0f;
            #pragma unroll
            for (uint32_t k = 0u; k < 8u; ++k) tot += s_red[m * 8u + k];
            dst[uint64_t(m) * N + row] = hix2_f2h_bits(tot);
        }
    }
}

// 2-row-per-wave FP16 GEMV sharing x loads across 2 rows (M in 1..8, aligned u4, n_rows % 8 == 0).
// Grid: (n_rows / 8, 1, 1), Threadgroup: (128, 1, 1). 1.88x-3.03x faster on idx_qk/ple_k/ple_v!
kernel void hix2_dense_gemv_f16_m8_r2(
    constant Hix2DenseGemvArgs& args [[buffer(0)]],
    uint3 bg [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]]) {
    const uint32_t M = args.m_tokens;
    const uint32_t wave = tid >> 5;
    const uint32_t lane = tid & 31u;
    const uint32_t row0 = (bg.x * 4u + wave) * 2u;
    if (M == 0u || M > 8u || row0 + 1u >= args.n_rows || (args.k_cols & 7u) != 0u) return;

    const uint32_t nv4 = args.k_cols >> 3;
    device const uint4* w0 = reinterpret_cast<device const uint4*>(args.w_va) + uint64_t(row0) * nv4;
    device const uint4* w1 = w0 + nv4;
    device const uint4* xb = reinterpret_cast<device const uint4*>(args.x_va);
    float a0[8] = { 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f };
    float a1[8] = { 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f };
    for (uint32_t i = lane; i < nv4; i += 32u) {
        const uint4 wv0 = w0[i];
        const uint4 wv1 = w1[i];
        #pragma unroll
        for (uint32_t m = 0u; m < 8u; ++m) {
            if (m < M) {
                const uint4 xv = xb[uint64_t(m) * nv4 + i];
                a0[m] = hix2_dot_u4_f16(xv, wv0, a0[m]);
                a1[m] = hix2_dot_u4_f16(xv, wv1, a1[m]);
            }
        }
    }
    for (uint32_t m = 0u; m < M; ++m) {
        const float s0 = simd_sum(a0[m]);
        const float s1 = simd_sum(a1[m]);
        if (lane == 0u) {
            const uint64_t idx = uint64_t(m) * args.n_rows + row0;
            if (args.out_f32_va != 0ull) {
                reinterpret_cast<device float*>(args.out_f32_va)[idx + 0u] = s0;
                reinterpret_cast<device float*>(args.out_f32_va)[idx + 1u] = s1;
            }
            if (args.out_f16_va != 0ull) {
                reinterpret_cast<device uint16_t*>(args.out_f16_va)[idx + 0u] = hix2_f2h_bits(s0);
                reinterpret_cast<device uint16_t*>(args.out_f16_va)[idx + 1u] = hix2_f2h_bits(s1);
            }
        }
    }
}

// ---------------------------------------------------------------------------
// 3. Multi-Segment Decode GEMV / Batched Dense Multi (FP16 & W8A16)
// ---------------------------------------------------------------------------
static inline uint32_t hix2_locate_dense_seg(constant Hix2BatchedDenseMultiArgs& args, thread uint32_t& tile_idx) {
    uint32_t seg_i = 0u;
    for (; seg_i < args.num_segs; ++seg_i) {
        const uint32_t seg_tiles = (args.segs[seg_i].n_rows + 3u) >> 2;
        if (tile_idx < seg_tiles) break;
        tile_idx -= seg_tiles;
    }
    return seg_i;
}

static inline void hix2_store_seg_out(const Hix2BatchedDenseSeg seg, uint32_t b, uint32_t row, float val) {
    const uint64_t off = uint64_t(b) * seg.ldo + row;
    if (seg.out_f32 != 0u) {
        reinterpret_cast<device float*>(seg.out_va)[off] = val;
    } else {
        reinterpret_cast<device uint16_t*>(seg.out_va)[off] = hix2_f2h_bits(val);
    }
}

static inline float hix2_dot_w8_u4_x2(uint4 w4, uint4 xa, uint4 xb, float acc) {
    const uchar4 b0 = as_type<uchar4>(w4.x);
    const uchar4 b1 = as_type<uchar4>(w4.y);
    const uchar4 b2 = as_type<uchar4>(w4.z);
    const uchar4 b3 = as_type<uchar4>(w4.w);
    const half2 w00 = half2(half(int(b0.x) - 128), half(int(b0.y) - 128));
    const half2 w01 = half2(half(int(b0.z) - 128), half(int(b0.w) - 128));
    const half2 w10 = half2(half(int(b1.x) - 128), half(int(b1.y) - 128));
    const half2 w11 = half2(half(int(b1.z) - 128), half(int(b1.w) - 128));
    const half2 w20 = half2(half(int(b2.x) - 128), half(int(b2.y) - 128));
    const half2 w21 = half2(half(int(b2.z) - 128), half(int(b2.w) - 128));
    const half2 w30 = half2(half(int(b3.x) - 128), half(int(b3.y) - 128));
    const half2 w31 = half2(half(int(b3.z) - 128), half(int(b3.w) - 128));
    acc = hix2_dot2_u32(xa.x, as_type<uint32_t>(w00), acc);
    acc = hix2_dot2_u32(xa.y, as_type<uint32_t>(w01), acc);
    acc = hix2_dot2_u32(xa.z, as_type<uint32_t>(w10), acc);
    acc = hix2_dot2_u32(xa.w, as_type<uint32_t>(w11), acc);
    acc = hix2_dot2_u32(xb.x, as_type<uint32_t>(w20), acc);
    acc = hix2_dot2_u32(xb.y, as_type<uint32_t>(w21), acc);
    acc = hix2_dot2_u32(xb.z, as_type<uint32_t>(w30), acc);
    acc = hix2_dot2_u32(xb.w, as_type<uint32_t>(w31), acc);
    return acc;
}

kernel void hix2_gemv_f16_multi(
    constant Hix2BatchedDenseMultiArgs& args [[buffer(0)]],
    uint3 gid [[threadgroup_position_in_grid]],
    uint3 lid [[thread_position_in_threadgroup]]) {
    if (args.m_batch == 0u || args.num_segs == 0u) return;
    uint32_t tile_idx = gid.x;
    const uint32_t seg_i = hix2_locate_dense_seg(args, tile_idx);
    if (seg_i >= args.num_segs) return;
    const Hix2BatchedDenseSeg seg = args.segs[seg_i];
    const uint32_t tid = lid.x;
    const uint32_t wave = tid >> 5;
    const uint32_t lane = tid & 31u;
    const uint32_t row = tile_idx * 4u + wave;
    if (row >= seg.n_rows) return;

    const uint32_t k_cols = args.k_cols;
    device const uint16_t* x_base = reinterpret_cast<device const uint16_t*>(seg.x_va);
    if (seg.w_scale_va == 0ull) {
        device const uint16_t* w_row = reinterpret_cast<device const uint16_t*>(seg.w_va) + uint64_t(row) * k_cols;
        const bool can_u4 = ((k_cols & 7u) == 0u) && (((uint64_t(x_base) | uint64_t(w_row)) & 15ull) == 0ull) && ((seg.ldx & 7u) == 0u);
        for (uint32_t b = 0u; b < args.m_batch; ++b) {
            float acc = 0.0f;
            if (can_u4) {
                const uint32_t nv4 = k_cols >> 3;
                device const uint4* xv4 = reinterpret_cast<device const uint4*>(x_base + uint64_t(b) * seg.ldx);
                device const uint4* wv4 = reinterpret_cast<device const uint4*>(w_row);
                uint32_t i = lane;
                for (; i + 32u < nv4; i += 64u) {
                    acc = hix2_dot_u4_f16(xv4[i], wv4[i], acc);
                    acc = hix2_dot_u4_f16(xv4[i + 32u], wv4[i + 32u], acc);
                }
                if (i < nv4) acc = hix2_dot_u4_f16(xv4[i], wv4[i], acc);
            } else {
                device const uint16_t* xb = x_base + uint64_t(b) * seg.ldx;
                for (uint32_t i = lane; i < k_cols; i += 32u) {
                    acc = fma(hix2_h_bits2f(xb[i]), hix2_h_bits2f(w_row[i]), acc);
                }
            }
            const float tot = simd_sum(acc);
            if (lane == 0u) hix2_store_seg_out(seg, b, row, tot);
        }
    } else {
        device const uint8_t* w_row = reinterpret_cast<device const uint8_t*>(seg.w_va) + uint64_t(row) * k_cols;
        const float row_sc = reinterpret_cast<device const float*>(seg.w_scale_va)[row];
        const uint32_t nw4 = (k_cols + 15u) >> 4;
        for (uint32_t b = 0u; b < args.m_batch; ++b) {
            device const uint4* xv4 = reinterpret_cast<device const uint4*>(x_base + uint64_t(b) * seg.ldx);
            device const uint4* wv4 = reinterpret_cast<device const uint4*>(w_row);
            float acc = 0.0f;
            for (uint32_t i = lane; i < nw4; i += 32u) {
                acc = hix2_dot_w8_u4_x2(wv4[i], xv4[2u * i], xv4[2u * i + 1u], acc);
            }
            const float tot = simd_sum(acc) * row_sc;
            if (lane == 0u) hix2_store_seg_out(seg, b, row, tot);
        }
    }
}

kernel void hix2_batched_dense_multi(
    constant Hix2BatchedDenseMultiArgs& args [[buffer(0)]],
    uint3 gid [[threadgroup_position_in_grid]],
    uint3 lid [[thread_position_in_threadgroup]]) {
    threadgroup uint4 x_lds[HIX2_MAX_BATCH_DECODE][64];

    const uint32_t b_base = gid.y * HIX2_MAX_BATCH_DECODE;
    if (args.m_batch == 0u || b_base >= args.m_batch) return;
    const uint32_t B_rem = args.m_batch - b_base;
    const uint32_t B = (B_rem > HIX2_MAX_BATCH_DECODE) ? HIX2_MAX_BATCH_DECODE : B_rem;

    uint32_t tile_idx = gid.x;
    const uint32_t seg_i = hix2_locate_dense_seg(args, tile_idx);
    if (seg_i >= args.num_segs) return;
    const Hix2BatchedDenseSeg seg = args.segs[seg_i];
    const uint32_t tid = lid.x;
    const uint32_t wave = tid >> 5;
    const uint32_t lane = tid & 31u;
    const uint32_t row = tile_idx * 4u + wave;
    const bool row_valid = (row < seg.n_rows);
    const uint32_t k_cols = args.k_cols;

    float acc[HIX2_MAX_BATCH_DECODE];
    for (uint32_t b = 0u; b < HIX2_MAX_BATCH_DECODE; ++b) acc[b] = 0.0f;

    device const uint16_t* x_base = reinterpret_cast<device const uint16_t*>(seg.x_va) + uint64_t(b_base) * seg.ldx;

    if (seg.w_scale_va == 0ull) {
        const uint32_t n_v4_tot = (k_cols + 7u) >> 3;
        device const uint4* w_row = reinterpret_cast<device const uint4*>(
            reinterpret_cast<device const uint16_t*>(seg.w_va) + uint64_t(row) * k_cols);
        for (uint32_t k_v4_base = 0u; k_v4_base < n_v4_tot; k_v4_base += 64u) {
            const uint32_t total_items = B * 64u;
            for (uint32_t idx = tid; idx < total_items; idx += 128u) {
                const uint32_t b = idx >> 6;
                const uint32_t lv4 = idx & 63u;
                const uint32_t gv4 = k_v4_base + lv4;
                x_lds[b][lv4] = (gv4 < n_v4_tot)
                    ? reinterpret_cast<device const uint4*>(x_base + uint64_t(b) * seg.ldx)[gv4]
                    : uint4(0u);
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);

            const uint32_t g0 = k_v4_base + lane;
            const uint32_t g1 = g0 + 32u;
            const bool ok0 = row_valid && (g0 < n_v4_tot);
            const bool ok1 = row_valid && (g1 < n_v4_tot);
            const uint4 w0 = ok0 ? w_row[g0] : uint4(0u);
            const uint4 w1 = ok1 ? w_row[g1] : uint4(0u);
            if (ok0) {
                for (uint32_t b = 0u; b < B; ++b) {
                    float s = hix2_dot_u4_f16(x_lds[b][lane], w0, acc[b]);
                    if (ok1) s = hix2_dot_u4_f16(x_lds[b][lane + 32u], w1, s);
                    acc[b] = s;
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
        if (row_valid) {
            for (uint32_t b = 0u; b < B; ++b) {
                const float tot = simd_sum(acc[b]);
                if (lane == 0u) hix2_store_seg_out(seg, b_base + b, row, tot);
            }
        }
    } else {
        const uint32_t n_v4_w = (k_cols + 15u) >> 4;
        const uint32_t n_v4_x = (k_cols + 7u) >> 3;
        device const uint4* w_row = reinterpret_cast<device const uint4*>(
            reinterpret_cast<device const uint8_t*>(seg.w_va) + uint64_t(row) * k_cols);
        for (uint32_t k_v4_base = 0u; k_v4_base < n_v4_w; k_v4_base += 32u) {
            const uint32_t x_v4_base = k_v4_base * 2u;
            const uint32_t total_items = B * 64u;
            for (uint32_t idx = tid; idx < total_items; idx += 128u) {
                const uint32_t b = idx >> 6;
                const uint32_t lv4 = idx & 63u;
                const uint32_t gxv4 = x_v4_base + lv4;
                x_lds[b][lv4] = (gxv4 < n_v4_x)
                    ? reinterpret_cast<device const uint4*>(x_base + uint64_t(b) * seg.ldx)[gxv4]
                    : uint4(0u);
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);

            const uint32_t gv4_w = k_v4_base + lane;
            if (row_valid && gv4_w < n_v4_w) {
                const uint4 w4 = w_row[gv4_w];
                for (uint32_t b = 0u; b < B; ++b) {
                    acc[b] = hix2_dot_w8_u4_x2(w4, x_lds[b][lane * 2u], x_lds[b][lane * 2u + 1u], acc[b]);
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
        if (row_valid) {
            const float row_sc = reinterpret_cast<device const float*>(seg.w_scale_va)[row];
            for (uint32_t b = 0u; b < B; ++b) {
                const float tot = simd_sum(acc[b]) * row_sc;
                if (lane == 0u) hix2_store_seg_out(seg, b_base + b, row, tot);
            }
        }
    }
}

// ---------------------------------------------------------------------------
// 4. MoE Weighted Accumulation Helpers
// ---------------------------------------------------------------------------
kernel void hix2_moe_weighted_accum_f32(
    constant Hix2MoeAccumArgs& args [[buffer(0)]],
    uint3 gid [[threadgroup_position_in_grid]],
    uint3 lid [[thread_position_in_threadgroup]]) {
    const uint64_t idx = uint64_t(gid.x) * 256ull + lid.x;
    const uint64_t total = uint64_t(args.m_tokens) * args.hidden_size;
    if (idx >= total) return;
    device const uint16_t* eo = reinterpret_cast<device const uint16_t*>(args.expert_outs_va);
    device const float* wts = reinterpret_cast<device const float*>(args.topk_weights_va);
    device float* dst = reinterpret_cast<device float*>(args.out_f32_va);
    const uint64_t t = idx / args.hidden_size;
    const uint64_t h = idx - t * args.hidden_size;
    const uint64_t p_base = t * args.top_k;
    float acc = 0.0f;
    for (uint32_t k = 0u; k < args.top_k; ++k) {
        acc = fma(wts[p_base + k], hix2_h_bits2f(eo[(p_base + k) * args.hidden_size + h]), acc);
    }
    dst[idx] = acc;
}

kernel void hix2_moe_weighted_sum_f32(
    constant Hix2MoeWeightedSumF32Args& args [[buffer(0)]],
    uint3 gid [[threadgroup_position_in_grid]],
    uint3 lid [[thread_position_in_threadgroup]]) {
    const uint32_t c = gid.x * 256u + lid.x;
    const uint32_t m_base = gid.y * 32u;
    if (m_base >= args.m_tokens) return;
    const uint32_t m_end = min(m_base + 32u, args.m_tokens);
    device const uint16_t* eo = reinterpret_cast<device const uint16_t*>(args.expert_outs_va);
    device const float* wts = reinterpret_cast<device const float*>(args.router_wts_va);
    device float* dst = reinterpret_cast<device float*>(args.out_f32_va);
    const uint32_t m_cnt = m_end - m_base;
    if (args.top_k <= 16u) {
        threadgroup float s_wts[32u * 16u];
        const uint32_t tot_w = m_cnt * args.top_k;
        for (uint32_t i = lid.x; i < tot_w; i += 256u) {
            s_wts[i] = wts[uint64_t(m_base) * args.top_k + i];
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (c >= args.hidden_size) return;
        for (uint32_t dm = 0u; dm < m_cnt; ++dm) {
            const uint32_t m = m_base + dm;
            const uint64_t p_base = uint64_t(m) * args.top_k;
            const uint32_t s_base = dm * args.top_k;
            float s = 0.0f;
            for (uint32_t k = 0u; k < args.top_k; ++k) {
                s = fma(s_wts[s_base + k], hix2_h_bits2f(eo[(p_base + k) * args.hidden_size + c]), s);
            }
            dst[uint64_t(m) * args.hidden_size + c] = s;
        }
        return;
    }
    if (c >= args.hidden_size) return;
    for (uint32_t m = m_base; m < m_end; ++m) {
        const uint64_t p_base = uint64_t(m) * args.top_k;
        float s = 0.0f;
        for (uint32_t k = 0u; k < args.top_k; ++k) {
            s = fma(wts[p_base + k], hix2_h_bits2f(eo[(p_base + k) * args.hidden_size + c]), s);
        }
        dst[uint64_t(m) * args.hidden_size + c] = s;
    }
}

// ---------------------------------------------------------------------------
// 5. Device Copy Helpers
// ---------------------------------------------------------------------------
kernel void hix2_copy_f32(
    constant Hix2CopyF32Args& args [[buffer(0)]],
    uint3 gid [[threadgroup_position_in_grid]],
    uint3 lid [[thread_position_in_threadgroup]]) {
    const uint32_t i = gid.x * 256u + lid.x;
    if (i < args.count) {
        reinterpret_cast<device float*>(args.dst_va)[i] = reinterpret_cast<device const float*>(args.src_va)[i];
    }
}

kernel void hix2_copy_bytes_u32(
    constant Hix2CopyBytesU32Args& args [[buffer(0)]],
    uint3 grid_dim [[threadgroups_per_grid]],
    uint3 gid [[threadgroup_position_in_grid]],
    uint3 lid [[thread_position_in_threadgroup]]) {
    const uint32_t tid_g = gid.x * 256u + lid.x;
    const uint32_t stride_g = grid_dim.x * 256u;
    const uint32_t count = args.count_u32;
    const uint32_t vec_cnt = (((args.src_va | args.dst_va) & 15ull) == 0ull) ? (count >> 2) : 0u;
    device const uint4* src4 = reinterpret_cast<device const uint4*>(args.src_va);
    device uint4* dst4 = reinterpret_cast<device uint4*>(args.dst_va);
    for (uint32_t i = tid_g; i < vec_cnt; i += stride_g) dst4[i] = src4[i];
    device const uint32_t* src1 = reinterpret_cast<device const uint32_t*>(args.src_va);
    device uint32_t* dst1 = reinterpret_cast<device uint32_t*>(args.dst_va);
    for (uint32_t i = (vec_cnt << 2) + tid_g; i < count; i += stride_g) dst1[i] = src1[i];
}

kernel void hix2_batch_copy_u32(
    constant Hix2BatchCopyArgs& args [[buffer(0)]],
    uint3 gid [[threadgroup_position_in_grid]],
    uint3 lid [[thread_position_in_threadgroup]]) {
    const uint32_t bid = gid.x;
    if (bid >= args.num_descs) return;
    const Hix2BatchCopyDesc d = reinterpret_cast<device const Hix2BatchCopyDesc*>(args.descs_va)[bid];
    const uint32_t tid = lid.x;
    const uint32_t count = d.count_u32;
    const uint32_t vec_cnt = (((d.dst_va | d.src_va) & 15ull) == 0ull) ? (count >> 2) : 0u;
    device uint4* dst4 = reinterpret_cast<device uint4*>(d.dst_va);
    device uint32_t* dst1 = reinterpret_cast<device uint32_t*>(d.dst_va);
    if (d.src_va == 0ull) {
        const uint4 zero4 = uint4(0u);
        for (uint32_t i = tid; i < vec_cnt; i += 256u) dst4[i] = zero4;
        for (uint32_t i = (vec_cnt << 2) + tid; i < count; i += 256u) dst1[i] = 0u;
    } else {
        device const uint4* src4 = reinterpret_cast<device const uint4*>(d.src_va);
        device const uint32_t* src1 = reinterpret_cast<device const uint32_t*>(d.src_va);
        for (uint32_t i = tid; i < vec_cnt; i += 256u) dst4[i] = src4[i];
        for (uint32_t i = (vec_cnt << 2) + tid; i < count; i += 256u) dst1[i] = src1[i];
    }
}

// ---------------------------------------------------------------------------
// 6. Softcap + Deterministic Argmax & Seeded Top-K/Top-P Logit Samplers
// ---------------------------------------------------------------------------
static inline void softcap_argmax_impl(
    device float* logits,
    uint32_t n,
    float softcap,
    device float* out_val,
    device uint32_t* out_idx,
    uint32_t tid,
    threadgroup float* s_val,
    threadgroup uint32_t* s_idx) {
    float bv = -1.0e30f;
    uint32_t bi = 0xFFFFFFFFu;
    for (uint32_t i = tid; i < n; i += 256u) {
        float v = logits[i];
        if (softcap > 0.0f) {
            v = tanh(v / softcap) * softcap;
            logits[i] = v;
        }
        if (v > bv || (v == bv && i < bi)) {
            bv = v;
            bi = i;
        }
    }
    hix2_block_argmax_256(bv, bi, tid, s_val, s_idx);
    if (tid == 0u) {
        if (out_val != nullptr) *out_val = s_val[0];
        if (out_idx != nullptr) *out_idx = s_idx[0];
    }
}

kernel void hix2_softcap_argmax_f32(
    constant Hix2SoftcapArgmaxArgs& args [[buffer(0)]],
    uint3 lid [[thread_position_in_threadgroup]]) {
    threadgroup float s_val[8];
    threadgroup uint32_t s_idx[8];
    softcap_argmax_impl(
        reinterpret_cast<device float*>(args.logits_va),
        args.vocab_size,
        args.softcap,
        nullptr,
        reinterpret_cast<device uint32_t*>(args.out_tok_va),
        lid.x,
        s_val,
        s_idx);
}

kernel void hix2_softcap_argmax_val_f32(
    constant Hix2SoftcapArgmaxValArgs& args [[buffer(0)]],
    uint3 lid [[thread_position_in_threadgroup]]) {
    threadgroup float s_val[8];
    threadgroup uint32_t s_idx[8];
    softcap_argmax_impl(
        reinterpret_cast<device float*>(args.logits_va),
        args.vocab_size,
        args.softcap,
        reinterpret_cast<device float*>(args.out_val_va),
        reinterpret_cast<device uint32_t*>(args.out_idx_va),
        lid.x,
        s_val,
        s_idx);
}

kernel void hix2_batched_softcap_argmax(
    constant Hix2BatchedSoftcapArgmaxArgs& args [[buffer(0)]],
    uint3 gid [[threadgroup_position_in_grid]],
    uint3 lid [[thread_position_in_threadgroup]]) {
    threadgroup float s_val[8];
    threadgroup uint32_t s_idx[8];
    const uint32_t b = gid.x;
    if (b < args.m_batch) {
        device float* logits = reinterpret_cast<device float*>(args.logits_va) + uint64_t(b) * args.vocab_size;
        device uint32_t* out_tok = reinterpret_cast<device uint32_t*>(args.out_tok_va) + b;
        softcap_argmax_impl(logits, args.vocab_size, args.softcap, nullptr, out_tok, lid.x, s_val, s_idx);
    }
}

kernel void hix2_softcap_argmax_part_f32(
    constant Hix2SoftcapArgmaxPartArgs& args [[buffer(0)]],
    uint3 grid_dim [[threadgroups_per_grid]],
    uint3 gid [[threadgroup_position_in_grid]],
    uint3 lid [[thread_position_in_threadgroup]]) {
    threadgroup float s_val[8];
    threadgroup uint32_t s_idx[8];
    const uint32_t bid = gid.x;
    const uint32_t tid = lid.x;
    const uint32_t stride_g = grid_dim.x * 256u;
    const uint32_t n = args.vocab_size;
    device float* logits = reinterpret_cast<device float*>(args.logits_va);

    float bv = -1.0e30f;
    uint32_t bi = 0xFFFFFFFFu;
    for (uint32_t i = bid * 256u + tid; i < n; i += stride_g) {
        float v = logits[i];
        if (args.softcap > 0.0f) {
            v = tanh(v / args.softcap) * args.softcap;
            logits[i] = v;
        }
        if (v > bv || (v == bv && i < bi)) {
            bv = v;
            bi = i;
        }
    }
    hix2_block_argmax_256(bv, bi, tid, s_val, s_idx);
    if (tid == 0u) {
        reinterpret_cast<device float*>(args.part_val_va)[bid] = s_val[0];
        reinterpret_cast<device uint32_t*>(args.part_idx_va)[bid] = s_idx[0];
    }
}

kernel void hix2_softcap_argmax_final_f32(
    constant Hix2SoftcapArgmaxFinalArgs& args [[buffer(0)]],
    uint3 lid [[thread_position_in_threadgroup]]) {
    threadgroup float s_val[8];
    threadgroup uint32_t s_idx[8];
    const uint32_t tid = lid.x;
    device const float* part_val = reinterpret_cast<device const float*>(args.part_val_va);
    device const uint32_t* part_idx = reinterpret_cast<device const uint32_t*>(args.part_idx_va);

    float bv = -1.0e30f;
    uint32_t bi = 0xFFFFFFFFu;
    for (uint32_t i = tid; i < args.num_parts; i += 256u) {
        const float v = part_val[i];
        const uint32_t idx = part_idx[i];
        if (v > bv || (v == bv && idx < bi)) {
            bv = v;
            bi = idx;
        }
    }
    hix2_block_argmax_256(bv, bi, tid, s_val, s_idx);
    if (tid == 0u) {
        *reinterpret_cast<device uint32_t*>(args.out_tok_va) = s_idx[0];
        if (args.out_val_va != 0ull) {
            *reinterpret_cast<device float*>(args.out_val_va) = s_val[0];
        }
    }
}

struct Hix2MetalSampleSmem {
    uint32_t s_cnt[256];
    float s_wval[8];
    uint32_t s_widx[8];
    float s_cand_v[1024];
    uint32_t s_cand_i[1024];
    atomic_uint s_cand_n;
    uint32_t s_prefix_ok;
    uint32_t s_thresh;
    uint32_t s_win_tid;
    uint32_t s_out_tok;
    float s_thr;
};

static inline uint32_t hix2_float_to_ordered_u32(float f) {
    if (f == 0.0f) f = 0.0f;
    const uint32_t u = as_type<uint32_t>(f);
    return (u & 0x80000000u) ? ~u : (u | 0x80000000u);
}

static inline float hix2_ordered_u32_to_float(uint32_t u) {
    const uint32_t raw = (u & 0x80000000u) ? (u & 0x7FFFFFFFu) : ~u;
    return as_type<float>(raw);
}

static inline uint32_t hix2_radix_select_logits_256(
    device const float* logits,
    uint32_t n,
    uint32_t top_k,
    uint32_t tid,
    threadgroup Hix2MetalSampleSmem& sm) {
    threadgroup atomic_uint* cnt = reinterpret_cast<threadgroup atomic_uint*>(sm.s_cnt);
    uint32_t prefix = 0u;
    uint32_t rem = top_k;
    for (int shift = 24; shift >= 0; shift -= 8) {
        atomic_store_explicit(&cnt[tid], 0u, memory_order_relaxed);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        const uint32_t mask = (shift < 24) ? (~0u << (shift + 8)) : 0u;
        for (uint32_t i = tid; i < n; i += 256u) {
            const uint32_t key = hix2_float_to_ordered_u32(logits[i]);
            if ((key & mask) == prefix) {
                const uint32_t b = (key >> uint32_t(shift)) & 255u;
                atomic_fetch_add_explicit(&cnt[b], 1u, memory_order_relaxed);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (tid == 0u) {
            uint32_t acc = 0u;
            uint32_t picked = 0u;
            for (int b = 255; b >= 0; --b) {
                const uint32_t c = atomic_load_explicit(&cnt[b], memory_order_relaxed);
                if (acc + c >= rem) {
                    picked = uint32_t(b);
                    rem -= acc;
                    break;
                }
                acc += c;
            }
            sm.s_thresh = prefix | (picked << uint32_t(shift));
            sm.s_prefix_ok = rem;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        prefix = sm.s_thresh;
        rem = sm.s_prefix_ok;
    }
    return prefix;
}

kernel void hix2_sample_logits_f32(
    constant Hix2SampleLogitsArgs& args [[buffer(0)]],
    uint3 lid [[thread_position_in_threadgroup]]) {
    threadgroup Hix2MetalSampleSmem sm;
    const uint32_t tid = lid.x;
    const uint32_t n = args.vocab_size;
    if (n == 0u) return;

    device float* logits = reinterpret_cast<device float*>(args.logits_va);
    const uint32_t wave = tid >> 5;
    const uint32_t lane = tid & 31u;

    float bv = -1.0e30f;
    float mv = 1.0e30f;
    uint32_t bi = 0xFFFFFFFFu;
    for (uint32_t i = tid; i < n; i += 256u) {
        float v = logits[i];
        if (isnan(v)) {
            v = -1.0e30f;
            logits[i] = v;
        } else if (args.softcap > 0.0f) {
            v = tanh(v / args.softcap) * args.softcap;
            logits[i] = v;
        }
        if (v < mv) mv = v;
        if (v > bv || (v == bv && i < bi)) {
            bv = v;
            bi = i;
        }
    }
    hix2_wave_argmax_32(bv, bi);
    mv = simd_min(mv);
    if (lane == 0u) {
        sm.s_wval[wave] = bv;
        sm.s_widx[wave] = bi;
        sm.s_cnt[wave] = as_type<uint32_t>(mv);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid == 0u) {
        float gb = sm.s_wval[0];
        uint32_t gi = sm.s_widx[0];
        float gm = as_type<float>(sm.s_cnt[0]);
        for (uint32_t w = 1u; w < 8u; ++w) {
            const float ov = sm.s_wval[w];
            const uint32_t oi = sm.s_widx[w];
            if (ov > gb || (ov == gb && oi < gi)) {
                gb = ov;
                gi = oi;
            }
            gm = min(gm, as_type<float>(sm.s_cnt[w]));
        }
        sm.s_wval[0] = gb;
        sm.s_widx[0] = gi;
        sm.s_cnt[0] = as_type<uint32_t>(gm);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const float g_max = sm.s_wval[0];
    const uint32_t argmax_i = sm.s_widx[0];
    if (args.temperature <= 0.0f || args.top_k == 1u) {
        if (tid == 0u) *reinterpret_cast<device uint32_t*>(args.out_tok_va) = argmax_i;
        return;
    }

    const float g_min = as_type<float>(sm.s_cnt[0]);
    const float inv_t = 1.0f / args.temperature;
    const float u = clamp(args.rand_u01, 0.0f, 0.99999994f);
    const bool has_top_p = (args.top_p > 0.0f && args.top_p < 1.0f);

    float tot_all = 0.0f;
    if (args.top_k == 0u) {
        float sum_all = 0.0f;
        for (uint32_t i = tid; i < n; i += 256u) {
            sum_all += exp((logits[i] - g_max) * inv_t);
        }
        tot_all = hix2_block_sum_256_f32(sum_all, sm.s_wval, tid);
        if (!(tot_all > 0.0f)) {
            if (tid == 0u) *reinterpret_cast<device uint32_t*>(args.out_tok_va) = argmax_i;
            return;
        }
    }

    const bool try_lds = (args.top_k > 0u && args.top_k <= 1024u) || (args.top_k == 0u && has_top_p);
    const uint32_t probe_k = (args.top_k > 0u) ? args.top_k : min(n, 1024u);
    float l_thr = g_min - 1.0f;
    if ((args.top_k > 0u && args.top_k < n) || (args.top_k == 0u && has_top_p)) {
        l_thr = hix2_ordered_u32_to_float(hix2_radix_select_logits_256(logits, n, probe_k, tid, sm));
    }

    if (try_lds) {
        if (tid == 0u) atomic_store_explicit(&sm.s_cand_n, 0u, memory_order_relaxed);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (uint32_t i = tid; i < n; i += 256u) {
            const float v = logits[i];
            if (v >= l_thr) {
                const uint32_t pos = atomic_fetch_add_explicit(&sm.s_cand_n, 1u, memory_order_relaxed);
                if (pos < 1024u) {
                    sm.s_cand_v[pos] = v;
                    sm.s_cand_i[pos] = i;
                }
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        const uint32_t m_cand = atomic_load_explicit(&sm.s_cand_n, memory_order_relaxed);
        if (m_cand > 0u && m_cand <= 1024u) {
            if (m_cand == 1u && args.top_k > 0u) {
                if (tid == 0u) *reinterpret_cast<device uint32_t*>(args.out_tok_va) = sm.s_cand_i[0];
                return;
            }
            uint32_t n_pad = 1u;
            while (n_pad < m_cand) n_pad <<= 1;
            for (uint32_t p = m_cand + tid; p < n_pad; p += 256u) {
                sm.s_cand_v[p] = -1.0e30f;
                sm.s_cand_i[p] = 0xFFFFFFFFu;
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);

            for (uint32_t k = 2u; k <= n_pad; k <<= 1) {
                for (uint32_t j = k >> 1; j > 0u; j >>= 1) {
                    for (uint32_t pair = tid; pair < (n_pad >> 1); pair += 256u) {
                        const uint32_t ix = (pair & ~(j - 1u)) * 2u + (pair & (j - 1u));
                        const uint32_t iy = ix ^ j;
                        const float vx = sm.s_cand_v[ix];
                        const float vy = sm.s_cand_v[iy];
                        const uint32_t idx_x = sm.s_cand_i[ix];
                        const uint32_t idx_y = sm.s_cand_i[iy];
                        const bool asc_order = ((ix & k) == 0u);
                        const bool x_better = (vx > vy) || (vx == vy && idx_x < idx_y);
                        if (asc_order ? !x_better : x_better) {
                            sm.s_cand_v[ix] = vy;
                            sm.s_cand_i[ix] = idx_y;
                            sm.s_cand_v[iy] = vx;
                            sm.s_cand_i[iy] = idx_x;
                        }
                    }
                    threadgroup_barrier(mem_flags::mem_threadgroup);
                }
            }

            const uint32_t k_lim = (args.top_k > 0u && args.top_k < m_cand) ? args.top_k : m_cand;
            for (uint32_t c = tid; c < k_lim; c += 256u) {
                sm.s_cand_v[c] = exp((sm.s_cand_v[c] - g_max) * inv_t);
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            if (tid == 0u) {
                float cand_sum = 0.0f;
                for (uint32_t c = 0u; c < k_lim; ++c) cand_sum += sm.s_cand_v[c];
                const float tot_k = (args.top_k > 0u) ? cand_sum : tot_all;
                const bool nucleus_fits = (args.top_k > 0u) || (cand_sum >= args.top_p * tot_k);
                sm.s_win_tid = nucleus_fits ? 1u : 0u;
                if (nucleus_fits) {
                    float tot_f = (args.top_k > 0u) ? cand_sum : 0.0f;
                    uint32_t p_end = k_lim;
                    if (has_top_p && tot_k > 0.0f) {
                        const float target = args.top_p * tot_k;
                        float psum = 0.0f;
                        p_end = 0u;
                        while (p_end < k_lim) {
                            psum += sm.s_cand_v[p_end];
                            ++p_end;
                            if (psum >= target) break;
                        }
                        tot_f = psum;
                    }
                    if (!(tot_f > 0.0f)) {
                        sm.s_out_tok = sm.s_cand_i[0];
                    } else {
                        const float tgt = u * tot_f;
                        float cdf = 0.0f;
                        uint32_t picked = sm.s_cand_i[0];
                        for (uint32_t c = 0u; c < p_end; ++c) {
                            cdf += sm.s_cand_v[c];
                            picked = sm.s_cand_i[c];
                            if (cdf >= tgt) break;
                        }
                        sm.s_out_tok = picked;
                    }
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            if (sm.s_win_tid != 0u) {
                if (tid == 0u) *reinterpret_cast<device uint32_t*>(args.out_tok_va) = sm.s_out_tok;
                return;
            }
        }
    }

    float tot_k = tot_all;
    float lo = g_min - 1.0f;
    float hi = g_max;
    if (args.top_k > 0u) {
        float sum_k = 0.0f;
        for (uint32_t i = tid; i < n; i += 256u) {
            const float v = logits[i];
            if (v >= l_thr) sum_k += exp((v - g_max) * inv_t);
        }
        tot_k = hix2_block_sum_256_f32(sum_k, sm.s_wval, tid);
        lo = l_thr;
    }

    if (has_top_p && tot_k > 0.0f) {
        const float target_sum = args.top_p * tot_k;
        for (int it = 0; it < 24; ++it) {
            const float mid = 0.5f * (lo + hi);
            float partial = 0.0f;
            for (uint32_t i = tid; i < n; i += 256u) {
                const float v = logits[i];
                if (v >= mid) partial += exp((v - g_max) * inv_t);
            }
            const float psum = hix2_block_sum_256_f32(partial, sm.s_wval, tid);
            if (psum >= target_sum) lo = mid;
            else hi = mid;
        }
        l_thr = lo;
    } else if (args.top_k == 0u) {
        l_thr = g_min - 1.0f;
    }
    if (tid == 0u) sm.s_thr = l_thr;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const float final_thr = sm.s_thr;

    float my_w = 0.0f;
    for (uint32_t i = tid; i < n; i += 256u) {
        const float v = logits[i];
        if (v >= final_thr) my_w += exp((v - g_max) * inv_t);
    }
    threadgroup float* ps_arr = reinterpret_cast<threadgroup float*>(sm.s_cnt);
    ps_arr[tid] = my_w;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid == 0u) {
        float acc = 0.0f;
        for (uint32_t t = 0u; t < 256u; ++t) {
            acc += ps_arr[t];
            ps_arr[t] = acc;
        }
        const float tgt = u * acc;
        uint32_t wtid = 255u;
        for (uint32_t t = 0u; t < 256u; ++t) {
            if (ps_arr[t] >= tgt && (ps_arr[t] > (t == 0u ? 0.0f : ps_arr[t - 1u]))) {
                wtid = t;
                break;
            }
        }
        sm.s_win_tid = wtid;
        sm.s_out_tok = argmax_i;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (tid == sm.s_win_tid) {
        const float tot_f = ps_arr[255];
        if (tot_f > 0.0f) {
            const float tgt = u * tot_f;
            float cdf = (tid == 0u) ? 0.0f : ps_arr[tid - 1u];
            uint32_t picked = argmax_i;
            for (uint32_t i = tid; i < n; i += 256u) {
                const float v = logits[i];
                if (v >= final_thr) {
                    cdf += exp((v - g_max) * inv_t);
                    picked = i;
                    if (cdf >= tgt) break;
                }
            }
            sm.s_out_tok = picked;
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid == 0u) *reinterpret_cast<device uint32_t*>(args.out_tok_va) = sm.s_out_tok;
}
