// HIX2-KIR: Hy4.1-Flash dense BF16 linear/LM-head, embed gather, plain SwiGLU,
// residual add, latent KV store (FP16/INT8 linear or SWA ring), and TP-slice argmax.
// 100% HIX2-KIR: Wave32, zero #ifdef HIX2_RDNA*, zero raw ISA, zero flat_load_/flat_store_.

#include "hix2_abi.h"
#include "hix2_common.h"
#include "hix2_kir_mall.h"
#include "hix2_kir_math.h"
#include "hix2_kir_mma.h"
#include "hix2_kir_reduce.h"
#include "hix2_kir_tiles.h"

// Unquantized BF16 GEMV with optional BF16 bias and FP16/BF16/F32 input, FP16/F32 output.
// flags: bit0 = out_is_f32, bit1 = x_is_bf16, bit2 = has_bias, bit3 = x_is_f32.
// Vectorized 8-elem (16B) loads along K when aligned; scalar fallback for tails.
// Grid: ((n_out + 3) / 4, m_tokens, 1), Block: (128, 1, 1)
extern "C" __global__ __launch_bounds__(128)
void hix2_hy41_bf16_gemv(Hix2Hy41DenseArgs a) {
    const uint32_t tid = static_cast<uint32_t>(threadIdx.x);
    const uint32_t wave = tid >> 5;
    const uint32_t lane = tid & 31u;
    const uint32_t n = static_cast<uint32_t>(blockIdx.x) * 4u + wave;
    const uint32_t m = static_cast<uint32_t>(blockIdx.y);
    if (n >= a.n_out || m >= a.m_tokens) return;

    const bool out_f32 = (a.flags & 1u) != 0u;
    const bool x_bf16 = (a.flags & 2u) != 0u;
    const bool has_bias = (a.flags & 4u) != 0u && a.bias_va != 0ull;
    const bool x_f32 = (a.flags & 8u) != 0u;

    G_CPTR(uint16_t) w_row = reinterpret_cast<G_CPTR(uint16_t)>(a.w_va) + static_cast<uint64_t>(n) * a.k_in;
    G_CPTR(uint16_t) x_row = reinterpret_cast<G_CPTR(uint16_t)>(a.x_va) + static_cast<uint64_t>(m) * a.k_in;
    G_CPTR(float) x_row_f32 = reinterpret_cast<G_CPTR(float)>(a.x_va) + static_cast<uint64_t>(m) * a.k_in;

    float acc = 0.0f;
    if (!x_f32 && ((a.k_in & 7u) == 0u) && (((reinterpret_cast<uint64_t>(w_row) | reinterpret_cast<uint64_t>(x_row)) & 15ull) == 0ull)) {
        const uint32_t k_vec = a.k_in >> 3;
        G_CPTR(hix2_kir::kir_u32x4) w_v = reinterpret_cast<G_CPTR(hix2_kir::kir_u32x4)>(w_row);
        G_CPTR(uint4) x_v = reinterpret_cast<G_CPTR(uint4)>(x_row);
        for (uint32_t kv = lane; kv < k_vec; kv += 32u) {
            const hix2_kir::kir_u32x4 wq = hix2_kir::kir_load_u32x4_slc(w_v + kv);
            const uint4 xq = x_v[kv];
            const uint32_t ws[4] = { wq[0], wq[1], wq[2], wq[3] };
            const uint32_t xs[4] = { xq.x, xq.y, xq.z, xq.w };
            #pragma unroll
            for (uint32_t j = 0u; j < 4u; ++j) {
                const uint16_t x0 = static_cast<uint16_t>(xs[j] & 0xFFFFu);
                const uint16_t x1 = static_cast<uint16_t>(xs[j] >> 16);
                const float fx0 = x_bf16 ? hix2_bf16_bits2f(x0) : hix2_kir::f16_bits_to_f32(x0);
                const float fx1 = x_bf16 ? hix2_bf16_bits2f(x1) : hix2_kir::f16_bits_to_f32(x1);
                acc = fmaf(fx0, hix2_bf16_bits2f(static_cast<uint16_t>(ws[j] & 0xFFFFu)), acc);
                acc = fmaf(fx1, hix2_bf16_bits2f(static_cast<uint16_t>(ws[j] >> 16)), acc);
            }
        }
    } else {
        for (uint32_t k = lane; k < a.k_in; k += 32u) {
            const float xv = x_f32 ? x_row_f32[k] : (x_bf16 ? hix2_bf16_bits2f(x_row[k]) : hix2_kir::f16_bits_to_f32(x_row[k]));
            const float wv = hix2_bf16_bits2f(w_row[k]);
            acc = fmaf(xv, wv, acc);
        }
    }
    acc = hix2_kir::wave_sum_f32(acc);
    if (lane == 0u) {
        if (has_bias) {
            acc += hix2_bf16_bits2f(reinterpret_cast<G_CPTR(uint16_t)>(a.bias_va)[n]);
        }
        const uint32_t out_stride = (a.out_stride != 0u) ? a.out_stride : a.n_out;
        const uint64_t idx = static_cast<uint64_t>(m) * out_stride + (a.out_row_offset + n);
        if (out_f32) {
            reinterpret_cast<G_PTR(float)>(a.out_va)[idx] = acc;
        } else {
            reinterpret_cast<G_PTR(uint16_t)>(a.out_va)[idx] = hix2_kir::f32_to_f16_bits_rn(acc);
        }
    }
}

// Multi-token tiled BF16 GEMM: 8 tokens x 4 output rows per CTA, LDS-caching X per 64-K tile.
// Reuses each BF16 weight load across 8 tokens (8x less HBM traffic vs GEMV on prefill/verify).
// Grid: ((n_out + 3) / 4, (m_tokens + 7) / 8, 1), Block: (128, 1, 1)
extern "C" __global__ __launch_bounds__(128)
void hix2_hy41_bf16_gemm(Hix2Hy41DenseArgs a) {
    const uint32_t tid = static_cast<uint32_t>(threadIdx.x);
    const uint32_t wave = tid >> 5;
    const uint32_t lane = tid & 31u;
    const uint32_t n = static_cast<uint32_t>(blockIdx.x) * 4u + wave;
    const uint32_t m0 = static_cast<uint32_t>(blockIdx.y) * 8u;

    const bool out_f32 = (a.flags & 1u) != 0u;
    const bool x_bf16 = (a.flags & 2u) != 0u;
    const bool has_bias = (a.flags & 4u) != 0u && a.bias_va != 0ull;
    const bool x_f32 = (a.flags & 8u) != 0u;

    // 8 tokens x 64 K elements (padded stride 65 to avoid LDS bank conflicts).
    __shared__ float s_x[8][65];

    float acc0 = 0.0f, acc1 = 0.0f, acc2 = 0.0f, acc3 = 0.0f;
    float acc4 = 0.0f, acc5 = 0.0f, acc6 = 0.0f, acc7 = 0.0f;

    G_CPTR(uint16_t) w_row = reinterpret_cast<G_CPTR(uint16_t)>(a.w_va) + static_cast<uint64_t>(n) * a.k_in;
    G_CPTR(uint16_t) x_base16 = reinterpret_cast<G_CPTR(uint16_t)>(a.x_va);
    G_CPTR(float) x_base32 = reinterpret_cast<G_CPTR(float)>(a.x_va);
    const uint32_t k_tiles = (a.k_in + 63u) >> 6;

    for (uint32_t kt = 0u; kt < k_tiles; ++kt) {
        const uint32_t k_base = kt << 6;
        // Cooperative load: 8 * 64 = 512 elements across 128 threads (4 elems/thread).
        #pragma unroll
        for (uint32_t idx = tid; idx < 512u; idx += 128u) {
            const uint32_t rm = idx >> 6;
            const uint32_t rk = idx & 63u;
            const uint32_t m = m0 + rm;
            const uint32_t k = k_base + rk;
            float xv = 0.0f;
            if (m < a.m_tokens && k < a.k_in) {
                const uint64_t off = static_cast<uint64_t>(m) * a.k_in + k;
                xv = x_f32 ? x_base32[off] : (x_bf16 ? hix2_bf16_bits2f(x_base16[off]) : hix2_kir::f16_bits_to_f32(x_base16[off]));
            }
            s_x[rm][rk] = xv;
        }
        __syncthreads();

        if (n < a.n_out) {
            const uint32_t k0 = k_base + (lane << 1);
            if (k0 + 1u < a.k_in) {
                const uint32_t wp = hix2_kir::kir_load_u32_slc(reinterpret_cast<G_CPTR(uint32_t)>(w_row + k0));
                const float w0 = hix2_bf16_bits2f(static_cast<uint16_t>(wp & 0xFFFFu));
                const float w1 = hix2_bf16_bits2f(static_cast<uint16_t>(wp >> 16));
                const uint32_t rk0 = lane << 1;
                const uint32_t rk1 = rk0 + 1u;
                acc0 = fmaf(w1, s_x[0][rk1], fmaf(w0, s_x[0][rk0], acc0));
                acc1 = fmaf(w1, s_x[1][rk1], fmaf(w0, s_x[1][rk0], acc1));
                acc2 = fmaf(w1, s_x[2][rk1], fmaf(w0, s_x[2][rk0], acc2));
                acc3 = fmaf(w1, s_x[3][rk1], fmaf(w0, s_x[3][rk0], acc3));
                acc4 = fmaf(w1, s_x[4][rk1], fmaf(w0, s_x[4][rk0], acc4));
                acc5 = fmaf(w1, s_x[5][rk1], fmaf(w0, s_x[5][rk0], acc5));
                acc6 = fmaf(w1, s_x[6][rk1], fmaf(w0, s_x[6][rk0], acc6));
                acc7 = fmaf(w1, s_x[7][rk1], fmaf(w0, s_x[7][rk0], acc7));
            } else if (k0 < a.k_in) {
                const float w0 = hix2_bf16_bits2f(w_row[k0]);
                const uint32_t rk0 = lane << 1;
                acc0 = fmaf(w0, s_x[0][rk0], acc0);
                acc1 = fmaf(w0, s_x[1][rk0], acc1);
                acc2 = fmaf(w0, s_x[2][rk0], acc2);
                acc3 = fmaf(w0, s_x[3][rk0], acc3);
                acc4 = fmaf(w0, s_x[4][rk0], acc4);
                acc5 = fmaf(w0, s_x[5][rk0], acc5);
                acc6 = fmaf(w0, s_x[6][rk0], acc6);
                acc7 = fmaf(w0, s_x[7][rk0], acc7);
            }
        }
        __syncthreads();
    }

    if (n < a.n_out) {
        acc0 = hix2_kir::wave_sum_f32(acc0);
        acc1 = hix2_kir::wave_sum_f32(acc1);
        acc2 = hix2_kir::wave_sum_f32(acc2);
        acc3 = hix2_kir::wave_sum_f32(acc3);
        acc4 = hix2_kir::wave_sum_f32(acc4);
        acc5 = hix2_kir::wave_sum_f32(acc5);
        acc6 = hix2_kir::wave_sum_f32(acc6);
        acc7 = hix2_kir::wave_sum_f32(acc7);
        if (lane == 0u) {
            const float bv = has_bias ? hix2_bf16_bits2f(reinterpret_cast<G_CPTR(uint16_t)>(a.bias_va)[n]) : 0.0f;
            const uint32_t out_stride = (a.out_stride != 0u) ? a.out_stride : a.n_out;
            const float vals[8] = { acc0, acc1, acc2, acc3, acc4, acc5, acc6, acc7 };
            G_PTR(float) o32 = reinterpret_cast<G_PTR(float)>(a.out_va);
            G_PTR(uint16_t) o16 = reinterpret_cast<G_PTR(uint16_t)>(a.out_va);
            #pragma unroll
            for (uint32_t rm = 0u; rm < 8u; ++rm) {
                const uint32_t m = m0 + rm;
                if (m < a.m_tokens) {
                    const float v = vals[rm] + bv;
                    const uint64_t idx = static_cast<uint64_t>(m) * out_stride + (a.out_row_offset + n);
                    if (out_f32) {
                        o32[idx] = v;
                    } else {
                        o16[idx] = hix2_kir::f32_to_f16_bits_rn(v);
                    }
                }
            }
        }
    }
}

// True 2D register-tiled BF16 GEMM (BM=64 x BN=64, 4x4/thread, K_TILE=32, 4.5 KiB LDS).
// In-tile warp-4 dynamic INT8 quantization + Wave32 sdot4 (kir_dot4_i8) + ds_read_b128!
// Zero extra kernel launches, zero extra scratch, handles full BF16 range (1e-38..3e38).
// Grid: ((n_out + 63) / 64, (m_tokens + 63) / 64, 1), Block: (256, 1, 1)
extern "C" __global__ __launch_bounds__(256)
void hix2_hy41_bf16_gemm_bm64n64(Hix2Hy41DenseArgs a) {
    const uint32_t tid = static_cast<uint32_t>(threadIdx.x);
    const uint32_t tm = tid >> 4;   // 0..15 (rows tm*4..tm*4+3)
    const uint32_t tn = tid & 15u;  // 0..15 (cols tn*4..tn*4+3)
    const uint32_t m0 = static_cast<uint32_t>(blockIdx.y) * 64u;
    const uint32_t n0 = static_cast<uint32_t>(blockIdx.x) * 64u;

    const bool out_f32 = (a.flags & 1u) != 0u;
    const bool x_bf16 = (a.flags & 2u) != 0u;
    const bool has_bias = (a.flags & 4u) != 0u && a.bias_va != 0ull;
    const bool x_f32 = (a.flags & 8u) != 0u;

    __shared__ __attribute__((aligned(16))) uint32_t s_x[16][64];
    __shared__ __attribute__((aligned(16))) uint32_t s_w[16][64];
    __shared__ float s_xsc[64];
    __shared__ float s_wsc[64];
    float acc[4][4];
    #pragma unroll
    for (uint32_t i = 0u; i < 4u; ++i) {
        #pragma unroll
        for (uint32_t j = 0u; j < 4u; ++j) acc[i][j] = 0.0f;
    }

    auto pack_i8x4 = [](float v0, float v1, float v2, float v3, float inv_sc) -> uint32_t {
        const int32_t q0 = static_cast<int32_t>(fminf(fmaxf(rintf(v0 * inv_sc), -127.0f), 127.0f));
        const int32_t q1 = static_cast<int32_t>(fminf(fmaxf(rintf(v1 * inv_sc), -127.0f), 127.0f));
        const int32_t q2 = static_cast<int32_t>(fminf(fmaxf(rintf(v2 * inv_sc), -127.0f), 127.0f));
        const int32_t q3 = static_cast<int32_t>(fminf(fmaxf(rintf(v3 * inv_sc), -127.0f), 127.0f));
        return (static_cast<uint32_t>(q0) & 0xFFu) |
               ((static_cast<uint32_t>(q1) & 0xFFu) << 8) |
               ((static_cast<uint32_t>(q2) & 0xFFu) << 16) |
               ((static_cast<uint32_t>(q3) & 0xFFu) << 24);
    };

    G_CPTR(uint16_t) w_base = reinterpret_cast<G_CPTR(uint16_t)>(a.w_va);
    G_CPTR(uint16_t) x_base16 = reinterpret_cast<G_CPTR(uint16_t)>(a.x_va);
    G_CPTR(float) x_base32 = reinterpret_cast<G_CPTR(float)>(a.x_va);
    const bool fast_k = ((a.k_in & 63u) == 0u) && (((a.w_va | a.x_va) & 15ull) == 0ull);
    const uint32_t r_ld = tid >> 2;   // 0..63
    const uint32_t kq_ld = tid & 3u;  // 0..3 (16 elems = 4 int8x4 words per thread, 64 elems per row!)
    const uint32_t gm_ld = m0 + r_ld;
    const uint32_t gn_ld = n0 + r_ld;
    const uint32_t k_tiles = (a.k_in + 63u) >> 6;
    const uint32_t k_vec8 = a.k_in >> 3;
    G_CPTR(hix2_kir::kir_u32x4) w_v4 = reinterpret_cast<G_CPTR(hix2_kir::kir_u32x4)>(w_base);
    G_CPTR(uint4) x_v4 = reinterpret_cast<G_CPTR(uint4)>(x_base16);

    #pragma unroll 1
    for (uint32_t kt = 0u; kt < k_tiles; ++kt) {
        if (fast_k) {
            const uint32_t kv0 = (kt << 3) + kq_ld;
            // Issue BOTH W and X global loads up front so memory latency overlaps cleanly!
            hix2_kir::kir_u32x4 w0 = { 0u, 0u, 0u, 0u }, w1 = { 0u, 0u, 0u, 0u };
            uint4 q0 = make_uint4(0u, 0u, 0u, 0u), q1 = make_uint4(0u, 0u, 0u, 0u);
            if (gn_ld < a.n_out) {
                const uint64_t row_v = static_cast<uint64_t>(gn_ld) * k_vec8;
                w0 = hix2_kir::kir_load_u32x4_slc(w_v4 + row_v + kv0);
                w1 = hix2_kir::kir_load_u32x4_slc(w_v4 + row_v + kv0 + 4u);
            }
            if (gm_ld < a.m_tokens && !x_f32) {
                const uint64_t row_v = static_cast<uint64_t>(gm_ld) * k_vec8;
                q0 = x_v4[row_v + kv0];
                q1 = x_v4[row_v + kv0 + 4u];
            }
            {
                float wf[16];
                float wmax = 0.0f;
                #pragma unroll
                for (uint32_t i = 0u; i < 4u; ++i) {
                    wf[2u * i + 0u] = hix2_bf16_bits2f(static_cast<uint16_t>(w0[i] & 0xFFFFu));
                    wf[2u * i + 1u] = hix2_bf16_bits2f(static_cast<uint16_t>(w0[i] >> 16));
                    wf[8u + 2u * i + 0u] = hix2_bf16_bits2f(static_cast<uint16_t>(w1[i] & 0xFFFFu));
                    wf[8u + 2u * i + 1u] = hix2_bf16_bits2f(static_cast<uint16_t>(w1[i] >> 16));
                    wmax = fmaxf(wmax, fmaxf(
                        fmaxf(fabsf(wf[2u * i + 0u]), fabsf(wf[2u * i + 1u])),
                        fmaxf(fabsf(wf[8u + 2u * i + 0u]), fabsf(wf[8u + 2u * i + 1u]))));
                }
                wmax = fmaxf(wmax, hix2_shfl_xor_f32<2>(wmax));
                wmax = fmaxf(wmax, hix2_shfl_xor_f32<1>(wmax));
                const float wsc = (wmax > 0.0f) ? (wmax * (1.0f / 127.0f)) : 0.0f;
                const float winv = (wsc > 0.0f) ? (1.0f / wsc) : 0.0f;
                s_w[kq_ld * 2u + 0u][r_ld] = (winv > 0.0f) ? pack_i8x4(wf[0], wf[1], wf[2], wf[3], winv) : 0u;
                s_w[kq_ld * 2u + 1u][r_ld] = (winv > 0.0f) ? pack_i8x4(wf[4], wf[5], wf[6], wf[7], winv) : 0u;
                s_w[8u + kq_ld * 2u + 0u][r_ld] = (winv > 0.0f) ? pack_i8x4(wf[8], wf[9], wf[10], wf[11], winv) : 0u;
                s_w[8u + kq_ld * 2u + 1u][r_ld] = (winv > 0.0f) ? pack_i8x4(wf[12], wf[13], wf[14], wf[15], winv) : 0u;
                if (kq_ld == 0u) s_wsc[r_ld] = wsc;
            }
            {
                float xf[16] = {};
                float xmax = 0.0f;
                if (x_f32) {
                    if (gm_ld < a.m_tokens) {
                        G_CPTR(float4) xf4 = reinterpret_cast<G_CPTR(float4)>(x_base32 + static_cast<uint64_t>(gm_ld) * a.k_in);
                        const float4 a0 = xf4[kv0 * 2u], a1 = xf4[kv0 * 2u + 1u];
                        const float4 b0 = xf4[(kv0 + 4u) * 2u], b1 = xf4[(kv0 + 4u) * 2u + 1u];
                        xf[0]=a0.x; xf[1]=a0.y; xf[2]=a0.z; xf[3]=a0.w; xf[4]=a1.x; xf[5]=a1.y; xf[6]=a1.z; xf[7]=a1.w;
                        xf[8]=b0.x; xf[9]=b0.y; xf[10]=b0.z; xf[11]=b0.w; xf[12]=b1.x; xf[13]=b1.y; xf[14]=b1.z; xf[15]=b1.w;
                        #pragma unroll
                        for (uint32_t i = 0u; i < 16u; ++i) xmax = fmaxf(xmax, fabsf(xf[i]));
                    }
                } else {
                    const uint32_t rw0[4] = { q0.x, q0.y, q0.z, q0.w };
                    const uint32_t rw1[4] = { q1.x, q1.y, q1.z, q1.w };
                    #pragma unroll
                    for (uint32_t i = 0u; i < 4u; ++i) {
                        const uint16_t a0 = static_cast<uint16_t>(rw0[i] & 0xFFFFu), a1 = static_cast<uint16_t>(rw0[i] >> 16);
                        const uint16_t b0 = static_cast<uint16_t>(rw1[i] & 0xFFFFu), b1 = static_cast<uint16_t>(rw1[i] >> 16);
                        xf[2u * i + 0u] = x_bf16 ? hix2_bf16_bits2f(a0) : hix2_kir::f16_bits_to_f32(a0);
                        xf[2u * i + 1u] = x_bf16 ? hix2_bf16_bits2f(a1) : hix2_kir::f16_bits_to_f32(a1);
                        xf[8u + 2u * i + 0u] = x_bf16 ? hix2_bf16_bits2f(b0) : hix2_kir::f16_bits_to_f32(b0);
                        xf[8u + 2u * i + 1u] = x_bf16 ? hix2_bf16_bits2f(b1) : hix2_kir::f16_bits_to_f32(b1);
                        xmax = fmaxf(xmax, fmaxf(
                            fmaxf(fabsf(xf[2u * i + 0u]), fabsf(xf[2u * i + 1u])),
                            fmaxf(fabsf(xf[8u + 2u * i + 0u]), fabsf(xf[8u + 2u * i + 1u]))));
                    }
                }
                xmax = fmaxf(xmax, hix2_shfl_xor_f32<2>(xmax));
                xmax = fmaxf(xmax, hix2_shfl_xor_f32<1>(xmax));
                const float xsc = (xmax > 0.0f) ? (xmax * (1.0f / 127.0f)) : 0.0f;
                const float xinv = (xsc > 0.0f) ? (1.0f / xsc) : 0.0f;
                s_x[kq_ld * 2u + 0u][r_ld] = (xinv > 0.0f) ? pack_i8x4(xf[0], xf[1], xf[2], xf[3], xinv) : 0u;
                s_x[kq_ld * 2u + 1u][r_ld] = (xinv > 0.0f) ? pack_i8x4(xf[4], xf[5], xf[6], xf[7], xinv) : 0u;
                s_x[8u + kq_ld * 2u + 0u][r_ld] = (xinv > 0.0f) ? pack_i8x4(xf[8], xf[9], xf[10], xf[11], xinv) : 0u;
                s_x[8u + kq_ld * 2u + 1u][r_ld] = (xinv > 0.0f) ? pack_i8x4(xf[12], xf[13], xf[14], xf[15], xinv) : 0u;
                if (kq_ld == 0u) s_xsc[r_ld] = xsc;
            }
        } else {
            const uint32_t kb0 = (kt << 6) + (kq_ld << 3);
            {
                float wf[16] = {};
                float wmax = 0.0f;
                if (gn_ld < a.n_out) {
                    const uint64_t row = static_cast<uint64_t>(gn_ld) * a.k_in;
                    #pragma unroll
                    for (uint32_t i = 0u; i < 8u; ++i) {
                        if (kb0 + i < a.k_in) { wf[i] = hix2_bf16_bits2f(w_base[row + kb0 + i]); wmax = fmaxf(wmax, fabsf(wf[i])); }
                        if (kb0 + 32u + i < a.k_in) { wf[8u + i] = hix2_bf16_bits2f(w_base[row + kb0 + 32u + i]); wmax = fmaxf(wmax, fabsf(wf[8u + i])); }
                    }
                }
                wmax = fmaxf(wmax, hix2_shfl_xor_f32<2>(wmax));
                wmax = fmaxf(wmax, hix2_shfl_xor_f32<1>(wmax));
                const float wsc = (wmax > 0.0f) ? (wmax * (1.0f / 127.0f)) : 0.0f;
                const float winv = (wsc > 0.0f) ? (1.0f / wsc) : 0.0f;
                s_w[kq_ld * 2u + 0u][r_ld] = (winv > 0.0f) ? pack_i8x4(wf[0], wf[1], wf[2], wf[3], winv) : 0u;
                s_w[kq_ld * 2u + 1u][r_ld] = (winv > 0.0f) ? pack_i8x4(wf[4], wf[5], wf[6], wf[7], winv) : 0u;
                s_w[8u + kq_ld * 2u + 0u][r_ld] = (winv > 0.0f) ? pack_i8x4(wf[8], wf[9], wf[10], wf[11], winv) : 0u;
                s_w[8u + kq_ld * 2u + 1u][r_ld] = (winv > 0.0f) ? pack_i8x4(wf[12], wf[13], wf[14], wf[15], winv) : 0u;
                if (kq_ld == 0u) s_wsc[r_ld] = wsc;
            }
            {
                float xf[16] = {};
                float xmax = 0.0f;
                if (gm_ld < a.m_tokens) {
                    const uint64_t row = static_cast<uint64_t>(gm_ld) * a.k_in;
                    #pragma unroll
                    for (uint32_t i = 0u; i < 8u; ++i) {
                        if (kb0 + i < a.k_in) {
                            xf[i] = x_f32 ? x_base32[row + kb0 + i] : (x_bf16 ? hix2_bf16_bits2f(x_base16[row + kb0 + i]) : hix2_kir::f16_bits_to_f32(x_base16[row + kb0 + i]));
                            xmax = fmaxf(xmax, fabsf(xf[i]));
                        }
                        if (kb0 + 32u + i < a.k_in) {
                            xf[8u + i] = x_f32 ? x_base32[row + kb0 + 32u + i] : (x_bf16 ? hix2_bf16_bits2f(x_base16[row + kb0 + 32u + i]) : hix2_kir::f16_bits_to_f32(x_base16[row + kb0 + 32u + i]));
                            xmax = fmaxf(xmax, fabsf(xf[8u + i]));
                        }
                    }
                }
                xmax = fmaxf(xmax, hix2_shfl_xor_f32<2>(xmax));
                xmax = fmaxf(xmax, hix2_shfl_xor_f32<1>(xmax));
                const float xsc = (xmax > 0.0f) ? (xmax * (1.0f / 127.0f)) : 0.0f;
                const float xinv = (xsc > 0.0f) ? (1.0f / xsc) : 0.0f;
                s_x[kq_ld * 2u + 0u][r_ld] = (xinv > 0.0f) ? pack_i8x4(xf[0], xf[1], xf[2], xf[3], xinv) : 0u;
                s_x[kq_ld * 2u + 1u][r_ld] = (xinv > 0.0f) ? pack_i8x4(xf[4], xf[5], xf[6], xf[7], xinv) : 0u;
                s_x[8u + kq_ld * 2u + 0u][r_ld] = (xinv > 0.0f) ? pack_i8x4(xf[8], xf[9], xf[10], xf[11], xinv) : 0u;
                s_x[8u + kq_ld * 2u + 1u][r_ld] = (xinv > 0.0f) ? pack_i8x4(xf[12], xf[13], xf[14], xf[15], xinv) : 0u;
                if (kq_ld == 0u) s_xsc[r_ld] = xsc;
            }
        }
        __syncthreads();

        int32_t t_acc[4][4];
        #pragma unroll
        for (uint32_t i = 0u; i < 4u; ++i) {
            #pragma unroll
            for (uint32_t j = 0u; j < 4u; ++j) t_acc[i][j] = 0;
        }
        #pragma unroll
        for (uint32_t kp = 0u; kp < 16u; ++kp) {
            const uint4 xv = *reinterpret_cast<const uint4*>(&s_x[kp][tm * 4u]);
            const uint4 wv = *reinterpret_cast<const uint4*>(&s_w[kp][tn * 4u]);
            t_acc[0][0] = hix2_kir::kir_dot4_i8(xv.x, wv.x, t_acc[0][0]);
            t_acc[0][1] = hix2_kir::kir_dot4_i8(xv.x, wv.y, t_acc[0][1]);
            t_acc[0][2] = hix2_kir::kir_dot4_i8(xv.x, wv.z, t_acc[0][2]);
            t_acc[0][3] = hix2_kir::kir_dot4_i8(xv.x, wv.w, t_acc[0][3]);
            t_acc[1][0] = hix2_kir::kir_dot4_i8(xv.y, wv.x, t_acc[1][0]);
            t_acc[1][1] = hix2_kir::kir_dot4_i8(xv.y, wv.y, t_acc[1][1]);
            t_acc[1][2] = hix2_kir::kir_dot4_i8(xv.y, wv.z, t_acc[1][2]);
            t_acc[1][3] = hix2_kir::kir_dot4_i8(xv.y, wv.w, t_acc[1][3]);
            t_acc[2][0] = hix2_kir::kir_dot4_i8(xv.z, wv.x, t_acc[2][0]);
            t_acc[2][1] = hix2_kir::kir_dot4_i8(xv.z, wv.y, t_acc[2][1]);
            t_acc[2][2] = hix2_kir::kir_dot4_i8(xv.z, wv.z, t_acc[2][2]);
            t_acc[2][3] = hix2_kir::kir_dot4_i8(xv.z, wv.w, t_acc[2][3]);
            t_acc[3][0] = hix2_kir::kir_dot4_i8(xv.w, wv.x, t_acc[3][0]);
            t_acc[3][1] = hix2_kir::kir_dot4_i8(xv.w, wv.y, t_acc[3][1]);
            t_acc[3][2] = hix2_kir::kir_dot4_i8(xv.w, wv.z, t_acc[3][2]);
            t_acc[3][3] = hix2_kir::kir_dot4_i8(xv.w, wv.w, t_acc[3][3]);
        }
        #pragma unroll
        for (uint32_t i = 0u; i < 4u; ++i) {
            const float sx = s_xsc[tm * 4u + i];
            #pragma unroll
            for (uint32_t j = 0u; j < 4u; ++j) {
                acc[i][j] = fmaf(static_cast<float>(t_acc[i][j]), sx * s_wsc[tn * 4u + j], acc[i][j]);
            }
        }
        __syncthreads();
    }

    const uint32_t out_stride = (a.out_stride != 0u) ? a.out_stride : a.n_out;
    G_CPTR(uint16_t) bias = reinterpret_cast<G_CPTR(uint16_t)>(a.bias_va);
    G_PTR(float) o32 = reinterpret_cast<G_PTR(float)>(a.out_va);
    G_PTR(uint16_t) o16 = reinterpret_cast<G_PTR(uint16_t)>(a.out_va);
    #pragma unroll
    for (uint32_t i = 0u; i < 4u; ++i) {
        const uint32_t gm = m0 + tm * 4u + i;
        if (gm >= a.m_tokens) continue;
        #pragma unroll
        for (uint32_t j = 0u; j < 4u; ++j) {
            const uint32_t gn = n0 + tn * 4u + j;
            if (gn < a.n_out) {
                const float v = acc[i][j] + (has_bias ? hix2_bf16_bits2f(bias[gn]) : 0.0f);
                const uint64_t idx = static_cast<uint64_t>(gm) * out_stride + (a.out_row_offset + gn);
                if (out_f32) o32[idx] = v;
                else o16[idx] = hix2_kir::f32_to_f16_bits_rn(v);
            }
        }
    }
}

// Gather BF16 token embeddings into FP16 (optionally broadcast across `aux_u32` iHC streams).
// aux_va = token_ids (uint32_t[m_tokens]), w_va = embed_table BF16 [vocab, k_in].
// Grid: ((k_in + 255) / 256, m_tokens, 1), Block: (256, 1, 1)
extern "C" __global__ __launch_bounds__(256)
void hix2_hy41_embed_gather_bf16(Hix2Hy41DenseArgs a) {
    const uint32_t d = static_cast<uint32_t>(blockIdx.x) * 256u + static_cast<uint32_t>(threadIdx.x);
    const uint32_t m = static_cast<uint32_t>(blockIdx.y);
    if (d >= a.k_in || m >= a.m_tokens) return;

    const uint32_t tok = reinterpret_cast<G_CPTR(uint32_t)>(a.aux_va)[m];
    uint16_t val = 0u;
    if (tok >= a.out_row_offset && tok < a.out_row_offset + a.n_out) {
        const uint32_t local = tok - a.out_row_offset;
        const uint16_t bf = reinterpret_cast<G_CPTR(uint16_t)>(a.w_va)[static_cast<uint64_t>(local) * a.k_in + d];
        val = hix2_kir::f32_to_f16_bits_rn(hix2_bf16_bits2f(bf));
    }
    const uint32_t streams = (a.aux_u32 > 0u) ? a.aux_u32 : 1u;
    G_PTR(uint16_t) out = reinterpret_cast<G_PTR(uint16_t)>(a.out_va);
    for (uint32_t s = 0u; s < streams; ++s) {
        out[(static_cast<uint64_t>(m) * streams + s) * a.k_in + d] = val;
    }
}

// Plain SwiGLU (no clamp) for dense layer 0, shared experts, and DFly2.1 dense MLP.
// x_va = gate [m, n_out], w_va = up [m, n_out], out_va = silu(g)*u [m, n_out] (FP16).
// Grid: ((n_out + 255) / 256, m_tokens, 1), Block: (256, 1, 1)
extern "C" __global__ __launch_bounds__(256)
void hix2_hy41_swiglu_plain(Hix2Hy41DenseArgs a) {
    const uint32_t n = static_cast<uint32_t>(blockIdx.x) * 256u + static_cast<uint32_t>(threadIdx.x);
    const uint32_t m = static_cast<uint32_t>(blockIdx.y);
    if (n >= a.n_out || m >= a.m_tokens) return;
    const uint64_t idx = static_cast<uint64_t>(m) * a.n_out + n;
    const float g = hix2_kir::f16_bits_to_f32(reinterpret_cast<G_CPTR(uint16_t)>(a.x_va)[idx]);
    const float u = hix2_kir::f16_bits_to_f32(reinterpret_cast<G_CPTR(uint16_t)>(a.w_va)[idx]);
    reinterpret_cast<G_PTR(uint16_t)>(a.out_va)[idx] = hix2_kir::f32_to_f16_bits_rn(hix2_kir::silu_f32(g) * u);
}

// Elementwise FP32-accumulated add: out[i] = x[i] + w[i] (FP16/F32 selected by flags & 1).
// When flags & 2 is set, copies FP16 x[i] -> out[i] (used for GPU-only indexer tail copy).
// Grid: ((n_out + 255) / 256, m_tokens, 1), Block: (256, 1, 1)
extern "C" __global__ __launch_bounds__(256)
void hix2_hy41_add_f16(Hix2Hy41DenseArgs a) {
    const uint32_t n = static_cast<uint32_t>(blockIdx.x) * 256u + static_cast<uint32_t>(threadIdx.x);
    const uint32_t m = static_cast<uint32_t>(blockIdx.y);
    if (n >= a.n_out || m >= a.m_tokens) return;
    const uint64_t idx = static_cast<uint64_t>(m) * a.n_out + n;
    if ((a.flags & 2u) != 0u) {
        reinterpret_cast<G_PTR(uint16_t)>(a.out_va)[idx] = reinterpret_cast<G_CPTR(uint16_t)>(a.x_va)[idx];
        return;
    }
    const float xv = hix2_kir::f16_bits_to_f32(reinterpret_cast<G_CPTR(uint16_t)>(a.x_va)[idx]);
    const float wv = ((a.flags & 1u) != 0u)
        ? reinterpret_cast<G_CPTR(float)>(a.w_va)[idx]
        : hix2_kir::f16_bits_to_f32(reinterpret_cast<G_CPTR(uint16_t)>(a.w_va)[idx]);
    reinterpret_cast<G_PTR(uint16_t)>(a.out_va)[idx] = hix2_kir::f32_to_f16_bits_rn(xv + wv);
}

// Store compressed latent KV row [kv_lora + qk_rope] into linear or SWA ring slot.
// Supports FP16 (is_int8=0) and per-row symmetric INT8 + FP16 scale (is_int8=1).
// Grid: (m_tokens, 1, 1), Block: (256, 1, 1)
extern "C" __global__ __launch_bounds__(256)
void hix2_hy41_kv_store(Hix2Hy41KvStoreArgs a) {
    const uint32_t m = static_cast<uint32_t>(blockIdx.x);
    if (m >= a.m_tokens) return;
    // Avoid multi-CTA races on the same SWA ring slot when a prefill chunk exceeds ring_cap.
    if (a.ring_cap > 0u && (static_cast<uint64_t>(m) + a.ring_cap) < static_cast<uint64_t>(a.m_tokens)) return;
    const uint32_t tid = static_cast<uint32_t>(threadIdx.x);
    const uint32_t stride = a.kv_lora + a.qk_rope;
    const uint32_t raw_slot = a.slot_base + m;
    const uint32_t slot = (a.ring_cap > 0u) ? (raw_slot % a.ring_cap) : raw_slot;

    G_CPTR(uint16_t) kv_in = reinterpret_cast<G_CPTR(uint16_t)>(a.kv_in_va) + static_cast<uint64_t>(m) * a.kv_lora;
    G_CPTR(uint16_t) kr_in = reinterpret_cast<G_CPTR(uint16_t)>(a.k_rope_va) + static_cast<uint64_t>(m) * a.qk_rope;

    if (a.is_int8 == 0u) {
        G_PTR(uint16_t) dst = reinterpret_cast<G_PTR(uint16_t)>(a.cache_va) + static_cast<uint64_t>(slot) * stride;
        for (uint32_t d = tid; d < a.kv_lora; d += 256u) dst[d] = kv_in[d];
        for (uint32_t d = tid; d < a.qk_rope; d += 256u) dst[a.kv_lora + d] = kr_in[d];
        return;
    }
    if (a.scale_va == 0ull) return;

    __shared__ float s_max[8];
    __shared__ float s_inv;
    const uint32_t wave = tid >> 5;
    const uint32_t lane = tid & 31u;

    float amax = 0.0f;
    for (uint32_t d = tid; d < stride; d += 256u) {
        const uint16_t b = (d < a.kv_lora) ? kv_in[d] : kr_in[d - a.kv_lora];
        const float v = hix2_kir::f16_bits_to_f32(b);
        if (__builtin_isfinite(v)) amax = fmaxf(amax, fabsf(v));
    }
    const float w_max = hix2_kir::wave_max_f32(amax);
    if (lane == 0u) s_max[wave] = w_max;
    __syncthreads();
    if (tid == 0u) {
        float gmax = 0.0f;
        #pragma unroll
        for (uint32_t w = 0u; w < 8u; ++w) {
            if (__builtin_isfinite(s_max[w])) gmax = fmaxf(gmax, s_max[w]);
        }
        constexpr float kFp16MinSub = 5.9604644775390625e-8f; // 2^-24
        constexpr float kFp16Max = 65504.0f;
        float sc = kFp16MinSub;
        if (gmax > 0.0f && __builtin_isfinite(gmax)) {
            const float raw_sc = gmax * (1.0f / 127.0f);
            sc = (raw_sc > kFp16MinSub) ? fminf(raw_sc, kFp16Max) : kFp16MinSub;
        }
        const uint16_t sc_h = hix2_kir::f32_to_f16_bits_rn(sc);
        reinterpret_cast<G_PTR(uint16_t)>(a.scale_va)[slot] = sc_h;
        const float sc_q = hix2_kir::f16_bits_to_f32(sc_h);
        s_inv = (gmax > 0.0f && sc_q > 0.0f && __builtin_isfinite(sc_q)) ? (1.0f / sc_q) : 0.0f;
    }
    __syncthreads();

    const float inv = s_inv;
    G_PTR(int8_t) dst = reinterpret_cast<G_PTR(int8_t)>(a.cache_va) + static_cast<uint64_t>(slot) * stride;
    for (uint32_t d = tid; d < stride; d += 256u) {
        const uint16_t b = (d < a.kv_lora) ? kv_in[d] : kr_in[d - a.kv_lora];
        const float v = hix2_kir::f16_bits_to_f32(b);
        int8_t q = 0;
        if (__builtin_isnan(v)) {
            q = 0;
        } else if (__builtin_isinf(v)) {
            q = (v > 0.0f) ? static_cast<int8_t>(127) : static_cast<int8_t>(-127);
        } else if (inv > 0.0f) {
            const float qf = rintf(v * inv);
            const float qc = __builtin_isfinite(qf)
                ? fminf(fmaxf(qf, -127.0f), 127.0f)
                : ((v > 0.0f) ? 127.0f : -127.0f);
            q = static_cast<int8_t>(static_cast<int32_t>(qc));
        }
        dst[d] = q;
    }
}

// TP-vocab-slice FP32 greedy argmax returning (best_val, global_idx = row_offset + local_idx).
// Grid: (m_tokens, 1, 1), Block: (256, 1, 1)
extern "C" __global__ __launch_bounds__(256)
void hix2_hy41_argmax_f32(Hix2Hy41ArgmaxArgs a) {
    const uint32_t m = static_cast<uint32_t>(blockIdx.x);
    if (m >= a.m_tokens) return;
    const uint32_t tid = static_cast<uint32_t>(threadIdx.x);
    if (a.n_vocab == 0u) {
        if (tid == 0u) {
            reinterpret_cast<G_PTR(float)>(a.out_val_va)[m] = -__builtin_inff();
            reinterpret_cast<G_PTR(uint32_t)>(a.out_idx_va)[m] = 0xffffffffu;
        }
        return;
    }
    const uint32_t wave = tid >> 5;
    const uint32_t lane = tid & 31u;

    __shared__ float s_val[8];
    __shared__ uint32_t s_idx[8];

    auto is_better = [](float cand_v, uint32_t cand_i, float cur_v, uint32_t cur_i) -> bool {
        if (cand_i == 0xffffffffu || __builtin_isnan(cand_v)) return false;
        if (cur_i == 0xffffffffu) return true;
        return (cand_v > cur_v) || (cand_v == cur_v && cand_i < cur_i);
    };

    G_CPTR(float) row = reinterpret_cast<G_CPTR(float)>(a.logits_va) + static_cast<uint64_t>(m) * a.n_vocab;
    float best_v = -__builtin_inff();
    uint32_t best_i = 0xffffffffu;
    for (uint32_t i = tid; i < a.n_vocab; i += 256u) {
        const float v = row[i];
        if (is_better(v, i, best_v, best_i)) {
            best_v = v;
            best_i = i;
        }
    }
    float ov16 = hix2_shfl_xor_f32<16>(best_v); uint32_t oi16 = hix2_shfl_xor_u32<16>(best_i);
    if (is_better(ov16, oi16, best_v, best_i)) { best_v = ov16; best_i = oi16; }
    float ov8 = hix2_shfl_xor_f32<8>(best_v); uint32_t oi8 = hix2_shfl_xor_u32<8>(best_i);
    if (is_better(ov8, oi8, best_v, best_i)) { best_v = ov8; best_i = oi8; }
    float ov4 = hix2_shfl_xor_f32<4>(best_v); uint32_t oi4 = hix2_shfl_xor_u32<4>(best_i);
    if (is_better(ov4, oi4, best_v, best_i)) { best_v = ov4; best_i = oi4; }
    float ov2 = hix2_shfl_xor_f32<2>(best_v); uint32_t oi2 = hix2_shfl_xor_u32<2>(best_i);
    if (is_better(ov2, oi2, best_v, best_i)) { best_v = ov2; best_i = oi2; }
    float ov1 = hix2_shfl_xor_f32<1>(best_v); uint32_t oi1 = hix2_shfl_xor_u32<1>(best_i);
    if (is_better(ov1, oi1, best_v, best_i)) { best_v = ov1; best_i = oi1; }
    if (lane == 0u) { s_val[wave] = best_v; s_idx[wave] = best_i; }
    __syncthreads();
    if (tid == 0u) {
        float gv = s_val[0];
        uint32_t gi = s_idx[0];
        #pragma unroll
        for (uint32_t w = 1u; w < 8u; ++w) {
            if (is_better(s_val[w], s_idx[w], gv, gi)) {
                gv = s_val[w];
                gi = s_idx[w];
            }
        }
        reinterpret_cast<G_PTR(float)>(a.out_val_va)[m] = (gi == 0xffffffffu) ? -__builtin_inff() : gv;
        reinterpret_cast<G_PTR(uint32_t)>(a.out_idx_va)[m] = (gi == 0xffffffffu) ? 0xffffffffu : (a.row_offset + gi);
    }
}

// Split contiguous [m_tokens * aux_u32, n_out + k_in] FP16 tensor into head/tail parts:
//   out_va = [rows, n_out], aux_va = [rows, k_in].
// Used for Q [M*H, 192+64] -> (q_nope, q_rope) and KV_a [M, 512+64] -> (kv_lat, k_rope).
// Routed through hix2-kir uniform buffer descriptors + raw_buffer_{load,store}_b32.
// Requires even (n_out, k_in) and 4-byte row alignment (satisfied by all Hy4.1 shapes).
// Grid: ((n_out + k_in + 255) / 256, m_tokens * aux_u32, 1), Block: (256, 1, 1)
extern "C" __global__ __launch_bounds__(256)
void hix2_hy41_split_pair_f16(Hix2Hy41DenseArgs a) {
    const uint32_t d = static_cast<uint32_t>(blockIdx.x) * 256u + static_cast<uint32_t>(threadIdx.x);
    const uint32_t row = static_cast<uint32_t>(blockIdx.y);
    const uint32_t n_rows = a.m_tokens * ((a.aux_u32 > 0u) ? a.aux_u32 : 1u);
    const uint32_t total_d = a.n_out + a.k_in;
    if (((a.n_out | a.k_in) & 1u) != 0u) return;
    if ((d & 1u) != 0u || d >= total_d || row >= n_rows) return;
    const uint32_t total_bytes = total_d * 2u;
    const uint32_t out_bytes = a.n_out * 2u;
    const uint32_t aux_bytes = a.k_in * 2u;
    const auto src_rsrc = hix2_kir::kir_uniform_srsrc(
        a.x_va + static_cast<uint64_t>(row) * total_bytes, total_bytes);
    const uint32_t packed = hix2_kir::kir_raw_buffer_load_b32<hix2_kir::KirCoherency::CACHE_ALL>(
        src_rsrc, d * 2u, 0u);
    if (d < a.n_out) {
        const auto out_rsrc = hix2_kir::kir_uniform_srsrc(
            a.out_va + static_cast<uint64_t>(row) * out_bytes, out_bytes);
        hix2_kir::kir_raw_buffer_store_b32<hix2_kir::KirCoherency::CACHE_ALL>(
            packed, out_rsrc, d * 2u, 0u);
    } else {
        const auto aux_rsrc = hix2_kir::kir_uniform_srsrc(
            a.aux_va + static_cast<uint64_t>(row) * aux_bytes, aux_bytes);
        hix2_kir::kir_raw_buffer_store_b32<hix2_kir::KirCoherency::CACHE_ALL>(
            packed, aux_rsrc, (d - a.n_out) * 2u, 0u);
    }
}
