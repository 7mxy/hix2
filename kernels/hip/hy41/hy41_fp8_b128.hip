// HIX2-KIR: Hy4.1-Flash FP8 E4M3FN 128x128 Block-Scaled GEMV / GEMM / DFly2.1 LM Head
// 100% HIX2-KIR: Wave32, zero #ifdef HIX2_RDNA*, zero raw ISA, zero flat_load_/flat_store_.

#include "hix2_abi.h"
#include "hix2_common.h"
#include "hix2_kir_epilogue.h"
#include "hix2_kir_mall.h"
#include "hix2_kir_math.h"
#include "hix2_kir_mma.h"
#include "hix2_kir_reduce.h"

namespace {

__device__ __forceinline__ float hy41_load_x_f32(
    G_CPTR(uint16_t) x,
    uint32_t idx,
    bool is_bf16) {
    const uint16_t bits = x[idx];
    return is_bf16 ? hix2_bf16_bits2f(bits) : hix2_kir::f16_bits_to_f32(bits);
}

__device__ __forceinline__ void hy41_store_out(
    G_PTR(uint16_t) out16,
    G_PTR(float) out32,
    uint64_t idx,
    float v,
    bool out_is_f32,
    bool out_is_bf16) {
    if (out_is_f32) {
        out32[idx] = v;
    } else if (out_is_bf16) {
        out16[idx] = hix2_f2bf16_rtne_bits(v);
    } else {
        out16[idx] = hix2_kir::f32_to_f16_bits_rn(v);
    }
}

// Compute dot product of one row of FP8 E4M3FN [k_in] (128x128 block-scaled BF16)
// with one row of FP16/BF16 activation [k_in], folding 256.0f * scale[mb, kb] once
// per 128-element K-tile using Wave32 kir_dot2_f16.
__device__ __forceinline__ float hy41_fp8_b128_row_dot_wave(
    G_CPTR(uint32_t) w_u32,
    G_CPTR(uint16_t) w_scale_row,
    G_CPTR(uint16_t) x_row,
    uint32_t k_in,
    uint32_t lane,
    bool x_is_bf16) {
    constexpr float kE4m3RawScale = 256.0f;
    const uint32_t n_blocks = (k_in + 127u) >> 7;
    float total = 0.0f;

    for (uint32_t kb = 0u; kb < n_blocks; ++kb) {
        const float blk_scale = hix2_bf16_bits2f(w_scale_row[kb]) * kE4m3RawScale;
        const uint32_t k_base = kb << 7;
        const uint32_t k_end = (k_base + 128u < k_in) ? (k_base + 128u) : k_in;
        const uint32_t k_off = k_base + (lane << 2);

        float tile_acc = 0.0f;
        if (k_off + 4u <= k_end) {
            const uint32_t packed = hix2_kir::kir_load_u32_slc(w_u32 + (k_off >> 2));
            uint32_t w_h2_01 = 0u, w_h2_23 = 0u;
            hix2_kir::e4m3x4_to_raw_h2(packed, w_h2_01, w_h2_23);

            const float x0 = hy41_load_x_f32(x_row, k_off + 0u, x_is_bf16);
            const float x1 = hy41_load_x_f32(x_row, k_off + 1u, x_is_bf16);
            const float x2 = hy41_load_x_f32(x_row, k_off + 2u, x_is_bf16);
            const float x3 = hy41_load_x_f32(x_row, k_off + 3u, x_is_bf16);

            const uint32_t x_h2_01 = hix2_kir::pack_h2_bits_rn(x0, x1);
            const uint32_t x_h2_23 = hix2_kir::pack_h2_bits_rn(x2, x3);
            tile_acc = hix2_kir::kir_dot2_f16(w_h2_01, x_h2_01, tile_acc);
            tile_acc = hix2_kir::kir_dot2_f16(w_h2_23, x_h2_23, tile_acc);
        } else {
            G_CPTR(uint8_t) w_u8 = reinterpret_cast<G_CPTR(uint8_t)>(w_u32);
            for (uint32_t d = 0u; d < 4u; ++d) {
                const uint32_t k = k_off + d;
                if (k < k_end) {
                    const uint32_t wh = hix2_kir::e4m3_to_raw_h16(w_u8[k]);
                    const uint32_t xh = hix2_kir::f32_to_f16_bits_rn(hy41_load_x_f32(x_row, k, x_is_bf16));
                    tile_acc = hix2_kir::kir_dot2_f16(wh, xh, tile_acc);
                }
            }
        }
        total = fmaf(tile_acc, blk_scale, total);
    }
    return hix2_kir::wave_sum_f32(total);
}

}  // namespace

// Decode GEMV: 1 wave per output row, 4 waves (128 threads) per block.
// Grid: ((n_out + 3) / 4, m_tokens, 1), Block: (128, 1, 1)
extern "C" __global__ __launch_bounds__(128)
void hix2_hy41_fp8_b128_gemv(Hix2Hy41Fp8B128Args a) {
    const uint32_t tid = static_cast<uint32_t>(threadIdx.x);
    const uint32_t wave = tid >> 5;
    const uint32_t lane = tid & 31u;
    const uint32_t n = static_cast<uint32_t>(blockIdx.x) * 4u + wave;
    const uint32_t m = static_cast<uint32_t>(blockIdx.y);
    if (n >= a.n_out || m >= a.m_tokens) return;

    const uint32_t k_blocks = (a.k_in + 127u) >> 7;
    const uint32_t k_words = a.k_in >> 2;
    G_CPTR(uint32_t) w_row = reinterpret_cast<G_CPTR(uint32_t)>(a.w_e4m3_va) +
        static_cast<uint64_t>(n) * k_words;
    G_CPTR(uint16_t) sc_row = reinterpret_cast<G_CPTR(uint16_t)>(a.w_scale_bf16_va) +
        static_cast<uint64_t>(n >> 7) * k_blocks;
    G_CPTR(uint16_t) x_row = reinterpret_cast<G_CPTR(uint16_t)>(a.x_f16_va) +
        static_cast<uint64_t>(m) * a.k_in;

    const float val = hy41_fp8_b128_row_dot_wave(w_row, sc_row, x_row, a.k_in, lane, a.x_is_bf16 != 0u);
    if (lane == 0u) {
        const uint32_t out_stride = (a.out_stride != 0u) ? a.out_stride : a.n_out;
        const uint64_t out_idx = static_cast<uint64_t>(m) * out_stride + (a.out_row_offset + n);
        hy41_store_out(
            reinterpret_cast<G_PTR(uint16_t)>(a.out_va),
            reinterpret_cast<G_PTR(float)>(a.out_va),
            out_idx,
            val,
            a.out_is_f32 != 0u,
            a.x_is_bf16 != 0u);
    }
}

// Multi-token GEMM: tiles 8 tokens x 4 output rows per block, caching X in LDS per 128-K tile.
// Cuts HBM weight traffic 8x vs GEMV on prefill (M=64) and DFly2.1 draft/verify (M=7..8).
// Grid: ((n_out + 3) / 4, (m_tokens + 7) / 8, 1), Block: (128, 1, 1)
extern "C" __global__ __launch_bounds__(128)
void hix2_hy41_fp8_b128_gemm(Hix2Hy41Fp8B128Args a) {
    constexpr float kE4m3RawScale = 256.0f;
    const uint32_t tid = static_cast<uint32_t>(threadIdx.x);
    const uint32_t wave = tid >> 5;
    const uint32_t lane = tid & 31u;
    const uint32_t n = static_cast<uint32_t>(blockIdx.x) * 4u + wave;
    const uint32_t m0 = static_cast<uint32_t>(blockIdx.y) * 8u;
    const uint32_t k_blocks = (a.k_in + 127u) >> 7;
    const bool x_bf16 = (a.x_is_bf16 != 0u);

    __shared__ uint32_t s_x_h2[8][65];

    float acc0 = 0.0f, acc1 = 0.0f, acc2 = 0.0f, acc3 = 0.0f;
    float acc4 = 0.0f, acc5 = 0.0f, acc6 = 0.0f, acc7 = 0.0f;
    const uint32_t k_words = a.k_in >> 2;
    G_CPTR(uint32_t) w_row = reinterpret_cast<G_CPTR(uint32_t)>(a.w_e4m3_va) +
        static_cast<uint64_t>(n) * k_words;
    G_CPTR(uint16_t) sc_row = reinterpret_cast<G_CPTR(uint16_t)>(a.w_scale_bf16_va) +
        static_cast<uint64_t>(n >> 7) * k_blocks;
    G_CPTR(uint16_t) x_base = reinterpret_cast<G_CPTR(uint16_t)>(a.x_f16_va);

    for (uint32_t kb = 0u; kb < k_blocks; ++kb) {
        const uint32_t k_base = kb << 7;
        const uint32_t k_end = (k_base + 128u < a.k_in) ? (k_base + 128u) : a.k_in;

        // Cooperative LDS load: 8 rows x 64 fp16x2 = 512 words across 128 threads.
        #pragma unroll
        for (uint32_t idx = tid; idx < 512u; idx += 128u) {
            const uint32_t rm = idx >> 6;
            const uint32_t pair = idx & 63u;
            const uint32_t k0 = k_base + (pair << 1);
            const uint32_t m = m0 + rm;
            if (m < a.m_tokens && k0 < k_end) {
                const uint64_t rbase = static_cast<uint64_t>(m) * a.k_in;
                const float v0 = hy41_load_x_f32(x_base, static_cast<uint32_t>(rbase) + k0, x_bf16);
                const float v1 = (k0 + 1u < k_end)
                    ? hy41_load_x_f32(x_base, static_cast<uint32_t>(rbase) + k0 + 1u, x_bf16)
                    : 0.0f;
                s_x_h2[rm][pair] = hix2_kir::pack_h2_bits_rn(v0, v1);
            } else {
                s_x_h2[rm][pair] = 0u;
            }
        }
        __syncthreads();

        if (n < a.n_out) {
            const float blk_scale = hix2_bf16_bits2f(sc_row[kb]) * kE4m3RawScale;
            const uint32_t k_off = k_base + (lane << 2);
            if (k_off + 4u <= k_end) {
                const uint32_t packed = hix2_kir::kir_load_u32_slc(w_row + (k_off >> 2));
                uint32_t w01 = 0u, w23 = 0u;
                hix2_kir::e4m3x4_to_raw_h2(packed, w01, w23);
                const uint32_t p0 = lane << 1;
                const uint32_t p1 = p0 + 1u;
                acc0 = fmaf(hix2_kir::kir_dot2_f16(w23, s_x_h2[0][p1], hix2_kir::kir_dot2_f16(w01, s_x_h2[0][p0], 0.0f)), blk_scale, acc0);
                acc1 = fmaf(hix2_kir::kir_dot2_f16(w23, s_x_h2[1][p1], hix2_kir::kir_dot2_f16(w01, s_x_h2[1][p0], 0.0f)), blk_scale, acc1);
                acc2 = fmaf(hix2_kir::kir_dot2_f16(w23, s_x_h2[2][p1], hix2_kir::kir_dot2_f16(w01, s_x_h2[2][p0], 0.0f)), blk_scale, acc2);
                acc3 = fmaf(hix2_kir::kir_dot2_f16(w23, s_x_h2[3][p1], hix2_kir::kir_dot2_f16(w01, s_x_h2[3][p0], 0.0f)), blk_scale, acc3);
                acc4 = fmaf(hix2_kir::kir_dot2_f16(w23, s_x_h2[4][p1], hix2_kir::kir_dot2_f16(w01, s_x_h2[4][p0], 0.0f)), blk_scale, acc4);
                acc5 = fmaf(hix2_kir::kir_dot2_f16(w23, s_x_h2[5][p1], hix2_kir::kir_dot2_f16(w01, s_x_h2[5][p0], 0.0f)), blk_scale, acc5);
                acc6 = fmaf(hix2_kir::kir_dot2_f16(w23, s_x_h2[6][p1], hix2_kir::kir_dot2_f16(w01, s_x_h2[6][p0], 0.0f)), blk_scale, acc6);
                acc7 = fmaf(hix2_kir::kir_dot2_f16(w23, s_x_h2[7][p1], hix2_kir::kir_dot2_f16(w01, s_x_h2[7][p0], 0.0f)), blk_scale, acc7);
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
            G_PTR(uint16_t) o16 = reinterpret_cast<G_PTR(uint16_t)>(a.out_va);
            G_PTR(float) o32 = reinterpret_cast<G_PTR(float)>(a.out_va);
            const bool f32_out = (a.out_is_f32 != 0u);
            const uint32_t out_stride = (a.out_stride != 0u) ? a.out_stride : a.n_out;
            const float vals[8] = { acc0, acc1, acc2, acc3, acc4, acc5, acc6, acc7 };
            #pragma unroll
            for (uint32_t rm = 0u; rm < 8u; ++rm) {
                const uint32_t m = m0 + rm;
                if (m < a.m_tokens) {
                    hy41_store_out(o16, o32, static_cast<uint64_t>(m) * out_stride + (a.out_row_offset + n), vals[rm], f32_out, x_bf16);
                }
            }
        }
    }
}

// Private DFly2.1 FP8 128x128 LM head (supports TP vocab slice via out_row_offset).
// Grid: ((n_out + 7) / 8, m_tokens, 1), Block: (256, 1, 1)
extern "C" __global__ __launch_bounds__(256)
void hix2_hy41_fp8_b128_lmhead(Hix2Hy41Fp8B128Args a) {
    const uint32_t tid = static_cast<uint32_t>(threadIdx.x);
    const uint32_t wave = tid >> 5;
    const uint32_t lane = tid & 31u;
    const uint32_t n = static_cast<uint32_t>(blockIdx.x) * 8u + wave;
    const uint32_t m = static_cast<uint32_t>(blockIdx.y);
    if (n >= a.n_out || m >= a.m_tokens) return;

    const uint32_t k_blocks = (a.k_in + 127u) >> 7;
    const uint32_t k_words = a.k_in >> 2;
    const uint32_t row_global = a.out_row_offset + n;
    G_CPTR(uint32_t) w_row = reinterpret_cast<G_CPTR(uint32_t)>(a.w_e4m3_va) +
        static_cast<uint64_t>(n) * k_words;
    G_CPTR(uint16_t) sc_row = reinterpret_cast<G_CPTR(uint16_t)>(a.w_scale_bf16_va) +
        static_cast<uint64_t>(n >> 7) * k_blocks;
    G_CPTR(uint16_t) x_row = reinterpret_cast<G_CPTR(uint16_t)>(a.x_f16_va) +
        static_cast<uint64_t>(m) * a.k_in;

    const float val = hy41_fp8_b128_row_dot_wave(w_row, sc_row, x_row, a.k_in, lane, a.x_is_bf16 != 0u);
    if (lane == 0u) {
        G_PTR(float) out32 = reinterpret_cast<G_PTR(float)>(a.out_va);
        G_PTR(uint16_t) out16 = reinterpret_cast<G_PTR(uint16_t)>(a.out_va);
        const uint32_t out_stride = (a.out_stride != 0u) ? a.out_stride : a.n_out;
        const uint64_t idx = static_cast<uint64_t>(m) * out_stride + row_global;
        hy41_store_out(out16, out32, idx, val, a.out_is_f32 != 0u, a.x_is_bf16 != 0u);
    }
}
