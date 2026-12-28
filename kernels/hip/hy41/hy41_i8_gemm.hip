// HIX2-KIR: Hy4.1-Flash per-row INT8 pre-quantization + pure Wave32 sdot4
// BM=128 x BN=128 x K_TILE=64 (8x8/thread, 16 KiB LDS, 0 spills, ~64 TOP/s on gfx1030 175W).
// Packed row-INT8 buffer layout (zero extra ABI struct changes):
//   [0 .. align256(rows * k_in) - 1] : int8_t q[rows, k_in]
//   [align256(rows * k_in) .. ]      : float  sc[rows]
// 100% HIX2-KIR: Wave32, zero #ifdef HIX2_RDNA*, zero raw ISA, zero flat_load_/flat_store_.

#include "hix2_abi.h"
#include "hix2_common.h"
#include "hix2_kir_mall.h"
#include "hix2_kir_math.h"
#include "hix2_kir_mma.h"
#include "hix2_kir_reduce.h"

namespace {

__device__ __forceinline__ uint64_t hy41_i8_align256(uint64_t n) {
    return (n + 255ull) & ~255ull;
}

__device__ __forceinline__ int32_t hy41_i8_q_rn(float v, float inv_sc) {
    return static_cast<int32_t>(fminf(fmaxf(rintf(v * inv_sc), -127.0f), 127.0f));
}

__device__ __forceinline__ uint32_t hy41_i8_pack4(int32_t q0, int32_t q1, int32_t q2, int32_t q3) {
    return (static_cast<uint32_t>(q0) & 0xFFu) |
           ((static_cast<uint32_t>(q1) & 0xFFu) << 8) |
           ((static_cast<uint32_t>(q2) & 0xFFu) << 16) |
           ((static_cast<uint32_t>(q3) & 0xFFu) << 24);
}

__device__ __forceinline__ float hy41_i8_block_max(float v, uint32_t tid, float* s_max) {
    const uint32_t wave = tid >> 5;
    const uint32_t lane = tid & 31u;
    v = fmaxf(v, hix2_shfl_xor_f32<16>(v));
    v = fmaxf(v, hix2_shfl_xor_f32<8>(v));
    v = fmaxf(v, hix2_shfl_xor_f32<4>(v));
    v = fmaxf(v, hix2_shfl_xor_f32<2>(v));
    v = fmaxf(v, hix2_shfl_xor_f32<1>(v));
    if (lane == 0u) s_max[wave] = v;
    __syncthreads();
    float g = s_max[0];
    #pragma unroll
    for (uint32_t w = 1u; w < 8u; ++w) g = fmaxf(g, s_max[w]);
    return g;
}

}  // namespace

// Quantize activation matrix [m_tokens, k_in] -> packed per-row INT8 + fp32 scale.
// flags: bit1 = x_is_bf16, bit3 = x_is_f32 (default FP16).
// Grid: (m_tokens, 1, 1), Block: (256, 1, 1)
extern "C" __global__ __launch_bounds__(256)
void hix2_hy41_quant_x_row(Hix2Hy41DenseArgs a) {
    const uint32_t r = static_cast<uint32_t>(blockIdx.x);
    if (r >= a.m_tokens) return;
    const uint32_t tid = static_cast<uint32_t>(threadIdx.x);
    const bool x_bf16 = (a.flags & 2u) != 0u;
    const bool x_f32 = (a.flags & 8u) != 0u;
    const uint32_t K = a.k_in;
    const uint64_t off_sc = hy41_i8_align256(static_cast<uint64_t>(a.m_tokens) * K);

    __shared__ float s_max[8];
    float amax = 0.0f;

    if (!x_f32 && ((K & 7u) == 0u) && (((a.x_va) & 15ull) == 0ull)) {
        const uint32_t kv8 = K >> 3;
        G_CPTR(uint4) xr = reinterpret_cast<G_CPTR(uint4)>(a.x_va) + static_cast<uint64_t>(r) * kv8;
        for (uint32_t i = tid; i < kv8; i += 256u) {
            const uint4 q = xr[i];
            const uint32_t w[4] = { q.x, q.y, q.z, q.w };
            #pragma unroll
            for (uint32_t j = 0u; j < 4u; ++j) {
                const uint16_t h0 = static_cast<uint16_t>(w[j] & 0xFFFFu);
                const uint16_t h1 = static_cast<uint16_t>(w[j] >> 16);
                const float f0 = x_bf16 ? hix2_bf16_bits2f(h0) : hix2_kir::f16_bits_to_f32(h0);
                const float f1 = x_bf16 ? hix2_bf16_bits2f(h1) : hix2_kir::f16_bits_to_f32(h1);
                amax = fmaxf(amax, fmaxf(fabsf(f0), fabsf(f1)));
            }
        }
        const float rmax = hy41_i8_block_max(amax, tid, s_max);
        const float sc = (rmax > 0.0f) ? (rmax * (1.0f / 127.0f)) : 0.0f;
        const float inv = (sc > 0.0f) ? (1.0f / sc) : 0.0f;
        G_PTR(uint2) qdst = reinterpret_cast<G_PTR(uint2)>(a.out_va) + static_cast<uint64_t>(r) * kv8;
        for (uint32_t i = tid; i < kv8; i += 256u) {
            const uint4 q = xr[i];
            const uint32_t w[4] = { q.x, q.y, q.z, q.w };
            int32_t qs[8];
            #pragma unroll
            for (uint32_t j = 0u; j < 4u; ++j) {
                const uint16_t h0 = static_cast<uint16_t>(w[j] & 0xFFFFu);
                const uint16_t h1 = static_cast<uint16_t>(w[j] >> 16);
                const float f0 = x_bf16 ? hix2_bf16_bits2f(h0) : hix2_kir::f16_bits_to_f32(h0);
                const float f1 = x_bf16 ? hix2_bf16_bits2f(h1) : hix2_kir::f16_bits_to_f32(h1);
                qs[2u * j + 0u] = (inv > 0.0f) ? hy41_i8_q_rn(f0, inv) : 0;
                qs[2u * j + 1u] = (inv > 0.0f) ? hy41_i8_q_rn(f1, inv) : 0;
            }
            qdst[i] = make_uint2(
                hy41_i8_pack4(qs[0], qs[1], qs[2], qs[3]),
                hy41_i8_pack4(qs[4], qs[5], qs[6], qs[7]));
        }
        if (tid == 0u) reinterpret_cast<G_PTR(float)>(a.out_va + off_sc)[r] = sc;
    } else if (x_f32 && ((K & 3u) == 0u)) {
        const uint32_t kv4 = K >> 2;
        G_CPTR(float4) xr = reinterpret_cast<G_CPTR(float4)>(a.x_va) + static_cast<uint64_t>(r) * kv4;
        for (uint32_t i = tid; i < kv4; i += 256u) {
            const float4 v = xr[i];
            amax = fmaxf(amax, fmaxf(fmaxf(fabsf(v.x), fabsf(v.y)), fmaxf(fabsf(v.z), fabsf(v.w))));
        }
        const float rmax = hy41_i8_block_max(amax, tid, s_max);
        const float sc = (rmax > 0.0f) ? (rmax * (1.0f / 127.0f)) : 0.0f;
        const float inv = (sc > 0.0f) ? (1.0f / sc) : 0.0f;
        G_PTR(uint32_t) qdst = reinterpret_cast<G_PTR(uint32_t)>(a.out_va) + static_cast<uint64_t>(r) * kv4;
        for (uint32_t i = tid; i < kv4; i += 256u) {
            const float4 v = xr[i];
            qdst[i] = (inv > 0.0f)
                ? hy41_i8_pack4(hy41_i8_q_rn(v.x, inv), hy41_i8_q_rn(v.y, inv), hy41_i8_q_rn(v.z, inv), hy41_i8_q_rn(v.w, inv))
                : 0u;
        }
        if (tid == 0u) reinterpret_cast<G_PTR(float)>(a.out_va + off_sc)[r] = sc;
    } else {
        G_CPTR(uint16_t) x16 = reinterpret_cast<G_CPTR(uint16_t)>(a.x_va) + static_cast<uint64_t>(r) * K;
        G_CPTR(float) x32 = reinterpret_cast<G_CPTR(float)>(a.x_va) + static_cast<uint64_t>(r) * K;
        for (uint32_t k = tid; k < K; k += 256u) {
            const float f = x_f32 ? x32[k] : (x_bf16 ? hix2_bf16_bits2f(x16[k]) : hix2_kir::f16_bits_to_f32(x16[k]));
            amax = fmaxf(amax, fabsf(f));
        }
        const float rmax = hy41_i8_block_max(amax, tid, s_max);
        const float sc = (rmax > 0.0f) ? (rmax * (1.0f / 127.0f)) : 0.0f;
        const float inv = (sc > 0.0f) ? (1.0f / sc) : 0.0f;
        G_PTR(int8_t) qdst = reinterpret_cast<G_PTR(int8_t)>(a.out_va) + static_cast<uint64_t>(r) * K;
        for (uint32_t k = tid; k < K; k += 256u) {
            const float f = x_f32 ? x32[k] : (x_bf16 ? hix2_bf16_bits2f(x16[k]) : hix2_kir::f16_bits_to_f32(x16[k]));
            qdst[k] = static_cast<int8_t>((inv > 0.0f) ? hy41_i8_q_rn(f, inv) : 0);
        }
        if (tid == 0u) reinterpret_cast<G_PTR(float)>(a.out_va + off_sc)[r] = sc;
    }
}

// Quantize BF16 weight matrix [n_out, k_in] -> packed per-row INT8 + fp32 scale.
// Grid: (n_out, 1, 1), Block: (256, 1, 1)
extern "C" __global__ __launch_bounds__(256)
void hix2_hy41_quant_w_bf16_row(Hix2Hy41DenseArgs a) {
    const uint32_t r = static_cast<uint32_t>(blockIdx.x);
    if (r >= a.n_out) return;
    const uint32_t tid = static_cast<uint32_t>(threadIdx.x);
    const uint32_t K = a.k_in;
    const uint64_t off_sc = hy41_i8_align256(static_cast<uint64_t>(a.n_out) * K);

    __shared__ float s_max[8];
    float amax = 0.0f;
    if (((K & 7u) == 0u) && ((a.w_va & 15ull) == 0ull)) {
        const uint32_t kv8 = K >> 3;
        G_CPTR(hix2_kir::kir_u32x4) wr = reinterpret_cast<G_CPTR(hix2_kir::kir_u32x4)>(a.w_va) + static_cast<uint64_t>(r) * kv8;
        for (uint32_t i = tid; i < kv8; i += 256u) {
            const hix2_kir::kir_u32x4 q = hix2_kir::kir_load_u32x4_slc(wr + i);
            #pragma unroll
            for (uint32_t j = 0u; j < 4u; ++j) {
                amax = fmaxf(amax, fmaxf(
                    fabsf(hix2_bf16_bits2f(static_cast<uint16_t>(q[j] & 0xFFFFu))),
                    fabsf(hix2_bf16_bits2f(static_cast<uint16_t>(q[j] >> 16)))));
            }
        }
        const float rmax = hy41_i8_block_max(amax, tid, s_max);
        const float sc = (rmax > 0.0f) ? (rmax * (1.0f / 127.0f)) : 0.0f;
        const float inv = (sc > 0.0f) ? (1.0f / sc) : 0.0f;
        G_PTR(uint2) qdst = reinterpret_cast<G_PTR(uint2)>(a.out_va) + static_cast<uint64_t>(r) * kv8;
        for (uint32_t i = tid; i < kv8; i += 256u) {
            const hix2_kir::kir_u32x4 q = wr[i];
            int32_t qs[8];
            #pragma unroll
            for (uint32_t j = 0u; j < 4u; ++j) {
                qs[2u * j + 0u] = (inv > 0.0f) ? hy41_i8_q_rn(hix2_bf16_bits2f(static_cast<uint16_t>(q[j] & 0xFFFFu)), inv) : 0;
                qs[2u * j + 1u] = (inv > 0.0f) ? hy41_i8_q_rn(hix2_bf16_bits2f(static_cast<uint16_t>(q[j] >> 16)), inv) : 0;
            }
            qdst[i] = make_uint2(
                hy41_i8_pack4(qs[0], qs[1], qs[2], qs[3]),
                hy41_i8_pack4(qs[4], qs[5], qs[6], qs[7]));
        }
        if (tid == 0u) reinterpret_cast<G_PTR(float)>(a.out_va + off_sc)[r] = sc;
    } else {
        G_CPTR(uint16_t) wr = reinterpret_cast<G_CPTR(uint16_t)>(a.w_va) + static_cast<uint64_t>(r) * K;
        for (uint32_t k = tid; k < K; k += 256u) amax = fmaxf(amax, fabsf(hix2_bf16_bits2f(wr[k])));
        const float rmax = hy41_i8_block_max(amax, tid, s_max);
        const float sc = (rmax > 0.0f) ? (rmax * (1.0f / 127.0f)) : 0.0f;
        const float inv = (sc > 0.0f) ? (1.0f / sc) : 0.0f;
        G_PTR(int8_t) qdst = reinterpret_cast<G_PTR(int8_t)>(a.out_va) + static_cast<uint64_t>(r) * K;
        for (uint32_t k = tid; k < K; k += 256u) {
            qdst[k] = static_cast<int8_t>((inv > 0.0f) ? hy41_i8_q_rn(hix2_bf16_bits2f(wr[k]), inv) : 0);
        }
        if (tid == 0u) reinterpret_cast<G_PTR(float)>(a.out_va + off_sc)[r] = sc;
    }
}

// Quantize FP8 E4M3FN 128x128 block-scaled weight matrix [n_out, k_in] -> packed per-row INT8 + fp32 scale.
// Grid: (n_out, 1, 1), Block: (256, 1, 1)
extern "C" __global__ __launch_bounds__(256)
void hix2_hy41_quant_w_fp8_b128_row(Hix2Hy41Fp8B128Args a) {
    constexpr float kE4m3RawScale = 256.0f;
    const uint32_t r = static_cast<uint32_t>(blockIdx.x);
    if (r >= a.n_out) return;
    const uint32_t tid = static_cast<uint32_t>(threadIdx.x);
    const uint32_t K = a.k_in;
    const uint32_t k_blocks = (K + 127u) >> 7;
    const uint32_t kv4 = K >> 2;
    const uint64_t off_sc = hy41_i8_align256(static_cast<uint64_t>(a.n_out) * K);

    G_CPTR(uint32_t) wr = reinterpret_cast<G_CPTR(uint32_t)>(a.w_e4m3_va) + static_cast<uint64_t>(r) * kv4;
    G_CPTR(uint16_t) scr = reinterpret_cast<G_CPTR(uint16_t)>(a.w_scale_bf16_va) + static_cast<uint64_t>(r >> 7) * k_blocks;
    __shared__ float s_max[8];

    float amax = 0.0f;
    for (uint32_t i = tid; i < kv4; i += 256u) {
        const uint32_t kb = i >> 5;
        const float bsc = hix2_bf16_bits2f(scr[kb]) * kE4m3RawScale;
        const uint32_t wp = wr[i];
        uint32_t h01 = 0u, h23 = 0u;
        hix2_kir::e4m3x4_to_raw_h2(wp, h01, h23);
        const float f0 = hix2_kir::f16_bits_to_f32(static_cast<uint16_t>(h01 & 0xFFFFu));
        const float f1 = hix2_kir::f16_bits_to_f32(static_cast<uint16_t>(h01 >> 16));
        const float f2 = hix2_kir::f16_bits_to_f32(static_cast<uint16_t>(h23 & 0xFFFFu));
        const float f3 = hix2_kir::f16_bits_to_f32(static_cast<uint16_t>(h23 >> 16));
        const float lm = fmaxf(fmaxf(fabsf(f0), fabsf(f1)), fmaxf(fabsf(f2), fabsf(f3))) * fabsf(bsc);
        amax = fmaxf(amax, lm);
    }
    const float rmax = hy41_i8_block_max(amax, tid, s_max);
    const float sc = (rmax > 0.0f) ? (rmax * (1.0f / 127.0f)) : 0.0f;
    const float inv = (sc > 0.0f) ? (1.0f / sc) : 0.0f;
    G_PTR(uint32_t) qdst = reinterpret_cast<G_PTR(uint32_t)>(a.out_va) + static_cast<uint64_t>(r) * kv4;
    for (uint32_t i = tid; i < kv4; i += 256u) {
        const uint32_t kb = i >> 5;
        const float bsc_inv = hix2_bf16_bits2f(scr[kb]) * kE4m3RawScale * inv;
        const uint32_t wp = wr[i];
        uint32_t h01 = 0u, h23 = 0u;
        hix2_kir::e4m3x4_to_raw_h2(wp, h01, h23);
        const float f0 = hix2_kir::f16_bits_to_f32(static_cast<uint16_t>(h01 & 0xFFFFu));
        const float f1 = hix2_kir::f16_bits_to_f32(static_cast<uint16_t>(h01 >> 16));
        const float f2 = hix2_kir::f16_bits_to_f32(static_cast<uint16_t>(h23 & 0xFFFFu));
        const float f3 = hix2_kir::f16_bits_to_f32(static_cast<uint16_t>(h23 >> 16));
        qdst[i] = (inv > 0.0f)
            ? hy41_i8_pack4(hy41_i8_q_rn(f0, bsc_inv), hy41_i8_q_rn(f1, bsc_inv), hy41_i8_q_rn(f2, bsc_inv), hy41_i8_q_rn(f3, bsc_inv))
            : 0u;
    }
    if (tid == 0u) reinterpret_cast<G_PTR(float)>(a.out_va + off_sc)[r] = sc;
}

// Pure Wave32 sdot4 GEMM: BM=128 x BN=128 x K_TILE=64 (8x8/thread, 16 KiB LDS, ~64 TOP/s on gfx1030).
// Reads packed per-row INT8 + fp32 scales from x_va and w_va.
// flags: bit0 = out_is_f32, bit2 = has_bias (BF16 bias_va).
// Grid: ((n_out + 127) / 128, (m_tokens + 127) / 128, 1), Block: (256, 1, 1)
extern "C" __global__ __launch_bounds__(256)
void hix2_hy41_i8_row_gemm_128x128(Hix2Hy41DenseArgs a) {
    const uint32_t tid = static_cast<uint32_t>(threadIdx.x);
    const uint32_t tm = tid >> 4;   // 0..15 (rows tm*4..+3 and 64+tm*4..+3)
    const uint32_t tn = tid & 15u;  // 0..15 (cols tn*4..+3 and 64+tn*4..+3)
    const uint32_t m0 = static_cast<uint32_t>(blockIdx.y) * 128u;
    const uint32_t n0 = static_cast<uint32_t>(blockIdx.x) * 128u;
    const uint32_t M = a.m_tokens;
    const uint32_t N = a.n_out;
    const uint32_t K = a.k_in;
    const uint32_t kv = K >> 4;
    const uint32_t ng = K >> 6;
    const bool out_f32 = (a.flags & 1u) != 0u;
    const bool has_bias = (a.flags & 4u) != 0u && a.bias_va != 0ull;

    __shared__ __attribute__((aligned(16))) uint32_t s_x[16][128];
    __shared__ __attribute__((aligned(16))) uint32_t s_w[16][128];

    int32_t acc[8][8];
    #pragma unroll
    for (int i = 0; i < 8; ++i)
        #pragma unroll
        for (int j = 0; j < 8; ++j) acc[i][j] = 0;

    G_CPTR(uint4) X = reinterpret_cast<G_CPTR(uint4)>(a.x_va);
    G_CPTR(uint4) W = reinterpret_cast<G_CPTR(uint4)>(a.w_va);
    const uint32_t r_ld = tid >> 2;
    const uint32_t kq = tid & 3u;
    const uint32_t gm0 = m0 + r_ld, gm1 = m0 + 64u + r_ld;
    const uint32_t gn0 = n0 + r_ld, gn1 = n0 + 64u + r_ld;
    const bool full_tile = (m0 + 128u <= M) && (n0 + 128u <= N);

    if (full_tile) {
        #pragma unroll 1
        for (uint32_t g = 0u; g < ng; ++g) {
            const uint32_t kq_off = (g << 2) + kq;
            const uint4 xq0 = X[static_cast<uint64_t>(gm0) * kv + kq_off];
            const uint4 xq1 = X[static_cast<uint64_t>(gm1) * kv + kq_off];
            const uint4 wq0 = W[static_cast<uint64_t>(gn0) * kv + kq_off];
            const uint4 wq1 = W[static_cast<uint64_t>(gn1) * kv + kq_off];
            s_x[kq * 4u + 0u][r_ld] = xq0.x; s_x[kq * 4u + 1u][r_ld] = xq0.y;
            s_x[kq * 4u + 2u][r_ld] = xq0.z; s_x[kq * 4u + 3u][r_ld] = xq0.w;
            s_x[kq * 4u + 0u][64u + r_ld] = xq1.x; s_x[kq * 4u + 1u][64u + r_ld] = xq1.y;
            s_x[kq * 4u + 2u][64u + r_ld] = xq1.z; s_x[kq * 4u + 3u][64u + r_ld] = xq1.w;
            s_w[kq * 4u + 0u][r_ld] = wq0.x; s_w[kq * 4u + 1u][r_ld] = wq0.y;
            s_w[kq * 4u + 2u][r_ld] = wq0.z; s_w[kq * 4u + 3u][r_ld] = wq0.w;
            s_w[kq * 4u + 0u][64u + r_ld] = wq1.x; s_w[kq * 4u + 1u][64u + r_ld] = wq1.y;
            s_w[kq * 4u + 2u][64u + r_ld] = wq1.z; s_w[kq * 4u + 3u][64u + r_ld] = wq1.w;
            __syncthreads();

            #pragma unroll
            for (uint32_t kp = 0u; kp < 16u; ++kp) {
                const uint4 x0 = *reinterpret_cast<const uint4*>(&s_x[kp][tm * 4u]);
                const uint4 x1 = *reinterpret_cast<const uint4*>(&s_x[kp][64u + tm * 4u]);
                const uint4 w0 = *reinterpret_cast<const uint4*>(&s_w[kp][tn * 4u]);
                const uint4 w1 = *reinterpret_cast<const uint4*>(&s_w[kp][64u + tn * 4u]);
                const uint32_t xa[8] = { x0.x, x0.y, x0.z, x0.w, x1.x, x1.y, x1.z, x1.w };
                const uint32_t wa[8] = { w0.x, w0.y, w0.z, w0.w, w1.x, w1.y, w1.z, w1.w };
                #pragma unroll
                for (int i = 0; i < 8; ++i)
                    #pragma unroll
                    for (int j = 0; j < 8; ++j)
                        acc[i][j] = hix2_kir::kir_dot4_i8(xa[i], wa[j], acc[i][j]);
            }
            __syncthreads();
        }
    } else {
        #pragma unroll 1
        for (uint32_t g = 0u; g < ng; ++g) {
            const uint32_t kq_off = (g << 2) + kq;
            uint4 xq0 = make_uint4(0u, 0u, 0u, 0u);
            uint4 xq1 = make_uint4(0u, 0u, 0u, 0u);
            uint4 wq0 = make_uint4(0u, 0u, 0u, 0u);
            uint4 wq1 = make_uint4(0u, 0u, 0u, 0u);
            if (gm0 < M) xq0 = X[static_cast<uint64_t>(gm0) * kv + kq_off];
            if (gm1 < M) xq1 = X[static_cast<uint64_t>(gm1) * kv + kq_off];
            if (gn0 < N) wq0 = W[static_cast<uint64_t>(gn0) * kv + kq_off];
            if (gn1 < N) wq1 = W[static_cast<uint64_t>(gn1) * kv + kq_off];
            s_x[kq * 4u + 0u][r_ld] = xq0.x; s_x[kq * 4u + 1u][r_ld] = xq0.y;
            s_x[kq * 4u + 2u][r_ld] = xq0.z; s_x[kq * 4u + 3u][r_ld] = xq0.w;
            s_x[kq * 4u + 0u][64u + r_ld] = xq1.x; s_x[kq * 4u + 1u][64u + r_ld] = xq1.y;
            s_x[kq * 4u + 2u][64u + r_ld] = xq1.z; s_x[kq * 4u + 3u][64u + r_ld] = xq1.w;
            s_w[kq * 4u + 0u][r_ld] = wq0.x; s_w[kq * 4u + 1u][r_ld] = wq0.y;
            s_w[kq * 4u + 2u][r_ld] = wq0.z; s_w[kq * 4u + 3u][r_ld] = wq0.w;
            s_w[kq * 4u + 0u][64u + r_ld] = wq1.x; s_w[kq * 4u + 1u][64u + r_ld] = wq1.y;
            s_w[kq * 4u + 2u][64u + r_ld] = wq1.z; s_w[kq * 4u + 3u][64u + r_ld] = wq1.w;
            __syncthreads();

            #pragma unroll
            for (uint32_t kp = 0u; kp < 16u; ++kp) {
                const uint4 x0 = *reinterpret_cast<const uint4*>(&s_x[kp][tm * 4u]);
                const uint4 x1 = *reinterpret_cast<const uint4*>(&s_x[kp][64u + tm * 4u]);
                const uint4 w0 = *reinterpret_cast<const uint4*>(&s_w[kp][tn * 4u]);
                const uint4 w1 = *reinterpret_cast<const uint4*>(&s_w[kp][64u + tn * 4u]);
                const uint32_t xa[8] = { x0.x, x0.y, x0.z, x0.w, x1.x, x1.y, x1.z, x1.w };
                const uint32_t wa[8] = { w0.x, w0.y, w0.z, w0.w, w1.x, w1.y, w1.z, w1.w };
                #pragma unroll
                for (int i = 0; i < 8; ++i)
                    #pragma unroll
                    for (int j = 0; j < 8; ++j)
                        acc[i][j] = hix2_kir::kir_dot4_i8(xa[i], wa[j], acc[i][j]);
            }
            __syncthreads();
        }
    }

    const uint64_t x_sc_off = hy41_i8_align256(static_cast<uint64_t>(M) * K);
    const uint64_t w_sc_off = hy41_i8_align256(static_cast<uint64_t>(N) * K);
    G_CPTR(float) Xsc = reinterpret_cast<G_CPTR(float)>(a.x_va + x_sc_off);
    G_CPTR(float) Wsc = reinterpret_cast<G_CPTR(float)>(a.w_va + w_sc_off);
    G_CPTR(uint16_t) bias = reinterpret_cast<G_CPTR(uint16_t)>(a.bias_va);
    G_PTR(float) o32 = reinterpret_cast<G_PTR(float)>(a.out_va);
    G_PTR(uint16_t) o16 = reinterpret_cast<G_PTR(uint16_t)>(a.out_va);
    const uint32_t out_stride = (a.out_stride != 0u) ? a.out_stride : N;

    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        const uint32_t om0 = m0 + tm * 4u + static_cast<uint32_t>(i);
        const uint32_t om1 = om0 + 64u;
        const float sx0 = (om0 < M) ? Xsc[om0] : 0.0f;
        const float sx1 = (om1 < M) ? Xsc[om1] : 0.0f;
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            const uint32_t on0 = n0 + tn * 4u + static_cast<uint32_t>(j);
            const uint32_t on1 = on0 + 64u;
            const float sw0 = (on0 < N) ? Wsc[on0] : 0.0f;
            const float sw1 = (on1 < N) ? Wsc[on1] : 0.0f;
            const float b0 = (has_bias && on0 < N) ? hix2_bf16_bits2f(bias[on0]) : 0.0f;
            const float b1 = (has_bias && on1 < N) ? hix2_bf16_bits2f(bias[on1]) : 0.0f;
            if (om0 < M) {
                if (on0 < N) {
                    const float v = static_cast<float>(acc[i][j]) * (sx0 * sw0) + b0;
                    const uint64_t idx = static_cast<uint64_t>(om0) * out_stride + (a.out_row_offset + on0);
                    if (out_f32) o32[idx] = v; else o16[idx] = hix2_kir::f32_to_f16_bits_rn(v);
                }
                if (on1 < N) {
                    const float v = static_cast<float>(acc[i][4 + j]) * (sx0 * sw1) + b1;
                    const uint64_t idx = static_cast<uint64_t>(om0) * out_stride + (a.out_row_offset + on1);
                    if (out_f32) o32[idx] = v; else o16[idx] = hix2_kir::f32_to_f16_bits_rn(v);
                }
            }
            if (om1 < M) {
                if (on0 < N) {
                    const float v = static_cast<float>(acc[4 + i][j]) * (sx1 * sw0) + b0;
                    const uint64_t idx = static_cast<uint64_t>(om1) * out_stride + (a.out_row_offset + on0);
                    if (out_f32) o32[idx] = v; else o16[idx] = hix2_kir::f32_to_f16_bits_rn(v);
                }
                if (on1 < N) {
                    const float v = static_cast<float>(acc[4 + i][4 + j]) * (sx1 * sw1) + b1;
                    const uint64_t idx = static_cast<uint64_t>(om1) * out_stride + (a.out_row_offset + on1);
                    if (out_f32) o32[idx] = v; else o16[idx] = hix2_kir::f32_to_f16_bits_rn(v);
                }
            }
        }
    }
}
