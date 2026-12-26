// HIX2-KIR: Hy4.1-Flash DFly2.1 kernels (fuse012 MTP fusion, INT4 g128 logit_correction
// with split hidden/embed + slot_scale[7], confidence head [3200]->1).
// 100% HIX2-KIR: Wave32, zero #ifdef HIX2_RDNA*, zero raw ISA, zero flat_load_/flat_store_.

#include "hix2_abi.h"
#include "hix2_common.h"
#include "hix2_kir_mall.h"
#include "hix2_kir_math.h"
#include "hix2_kir_mma.h"
#include "hix2_kir_reduce.h"

namespace {

__device__ __forceinline__ float hy41_dfly_i4_dot8(
    uint32_t word,
    G_CPTR(uint16_t) x_f16,
    uint32_t x_off) {
    const float w0 = static_cast<float>(static_cast<int32_t>((word >> 0) & 0xFu) - 8);
    const float w1 = static_cast<float>(static_cast<int32_t>((word >> 4) & 0xFu) - 8);
    const float w2 = static_cast<float>(static_cast<int32_t>((word >> 8) & 0xFu) - 8);
    const float w3 = static_cast<float>(static_cast<int32_t>((word >> 12) & 0xFu) - 8);
    const float w4 = static_cast<float>(static_cast<int32_t>((word >> 16) & 0xFu) - 8);
    const float w5 = static_cast<float>(static_cast<int32_t>((word >> 20) & 0xFu) - 8);
    const float w6 = static_cast<float>(static_cast<int32_t>((word >> 24) & 0xFu) - 8);
    const float w7 = static_cast<float>(static_cast<int32_t>((word >> 28) & 0xFu) - 8);
    const uint32_t x01 = static_cast<uint32_t>(x_f16[x_off + 0u]) | (static_cast<uint32_t>(x_f16[x_off + 1u]) << 16);
    const uint32_t x23 = static_cast<uint32_t>(x_f16[x_off + 2u]) | (static_cast<uint32_t>(x_f16[x_off + 3u]) << 16);
    const uint32_t x45 = static_cast<uint32_t>(x_f16[x_off + 4u]) | (static_cast<uint32_t>(x_f16[x_off + 5u]) << 16);
    const uint32_t x67 = static_cast<uint32_t>(x_f16[x_off + 6u]) | (static_cast<uint32_t>(x_f16[x_off + 7u]) << 16);
    float acc = 0.0f;
    acc = hix2_kir::kir_dot2_f16(hix2_kir::pack_h2_bits_rn(w0, w1), x01, acc);
    acc = hix2_kir::kir_dot2_f16(hix2_kir::pack_h2_bits_rn(w2, w3), x23, acc);
    acc = hix2_kir::kir_dot2_f16(hix2_kir::pack_h2_bits_rn(w4, w5), x45, acc);
    acc = hix2_kir::kir_dot2_f16(hix2_kir::pack_h2_bits_rn(w6, w7), x67, acc);
    return acc;
}

__device__ __forceinline__ float hy41_dfly_i4_split_dot_wave(
    G_CPTR(uint32_t) w_packed_row,
    G_CPTR(uint16_t) w_scale_row,
    G_CPTR(uint16_t) h_row,
    G_CPTR(uint16_t) e_row,
    uint32_t half_dim,
    uint32_t lane) {
    const uint32_t total_k = 2u * half_dim;
    const uint32_t n_groups = (total_k + 127u) >> 7;
    const uint32_t n_words = (total_k + 7u) >> 3;
    float total = 0.0f;
    for (uint32_t g = 0u; g < n_groups; ++g) {
        const float sc = hix2_bf16_bits2f(w_scale_row[g]);
        const uint32_t w_base = g << 4;
        float ga = 0.0f;
        if (lane < 16u && (w_base + lane) < n_words) {
            const uint32_t word = hix2_kir::kir_load_u32_slc(w_packed_row + w_base + lane);
            const uint32_t k0 = (w_base + lane) << 3;
            if (k0 < half_dim) {
                ga = hy41_dfly_i4_dot8(word, h_row, k0);
            } else {
                ga = hy41_dfly_i4_dot8(word, e_row, k0 - half_dim);
            }
        }
        total = fmaf(ga, sc, total);
    }
    return hix2_kir::wave_sum_f32(total);
}

}  // namespace

// DFly2.1 `fuse012`: adds gate[s] * fused to block slots 0, 1, 2 (slots 3..block_size-1 untouched).
// Grid: ((hidden + 255) / 256, batch_size, 1), Block: (256, 1, 1)
extern "C" __global__ __launch_bounds__(256)
void hix2_hy41_dfly_fuse012(Hix2Hy41DflyFuseArgs a) {
    const uint32_t d = static_cast<uint32_t>(blockIdx.x) * 256u + static_cast<uint32_t>(threadIdx.x);
    const uint32_t b = static_cast<uint32_t>(blockIdx.y);
    if (d >= a.hidden || b >= a.batch_size) return;

    const float f = hix2_kir::f16_bits_to_f32(
        reinterpret_cast<G_CPTR(uint16_t)>(a.fused_va)[static_cast<uint64_t>(b) * a.hidden + d]);
    G_PTR(uint16_t) blk = reinterpret_cast<G_PTR(uint16_t)>(a.blocks_va) +
        static_cast<uint64_t>(b) * a.block_size * a.hidden;

    if (a.block_size > 0u) {
        const float g0 = hix2_bf16_bits2f(reinterpret_cast<G_CPTR(uint16_t)>(a.gate0_va)[d]);
        blk[d] = hix2_kir::f32_to_f16_bits_rn(fmaf(g0, f, hix2_kir::f16_bits_to_f32(blk[d])));
    }
    if (a.block_size > 1u) {
        const float g1 = hix2_bf16_bits2f(reinterpret_cast<G_CPTR(uint16_t)>(a.gate1_va)[d]);
        const uint64_t o1 = static_cast<uint64_t>(a.hidden) + d;
        blk[o1] = hix2_kir::f32_to_f16_bits_rn(fmaf(g1, f, hix2_kir::f16_bits_to_f32(blk[o1])));
    }
    if (a.block_size > 2u) {
        const float g2 = hix2_bf16_bits2f(reinterpret_cast<G_CPTR(uint16_t)>(a.gate2_va)[d]);
        const uint64_t o2 = static_cast<uint64_t>(2u) * a.hidden + d;
        blk[o2] = hix2_kir::f32_to_f16_bits_rn(fmaf(g2, f, hix2_kir::f16_bits_to_f32(blk[o2])));
    }
}

// DFly2.1 logit_correction stage 1: computes unscaled silu(gate_proj(h::e)) * up_proj(h::e)
// into `low_va` (slot_scale[slot_id] is applied exactly once in stage 2 so `confidence` reads unscaled `low`).
// Caller invokes for gate/up packed INT4 [in_dim = 2*half_dim -> out_dim = 3072], splitting h_va / e_va cleanly.
// Grid: ((out_dim + 3) / 4, batch_size, 1), Block: (128, 1, 1)
extern "C" __global__ __launch_bounds__(128)
void hix2_hy41_dfly_lc_swiglu_i4(Hix2Hy41DflyLcArgs a) {
    const uint32_t tid = static_cast<uint32_t>(threadIdx.x);
    const uint32_t wave = tid >> 5;
    const uint32_t lane = tid & 31u;
    const uint32_t n = static_cast<uint32_t>(blockIdx.x) * 4u + wave;
    const uint32_t b = static_cast<uint32_t>(blockIdx.y);
    if (n >= a.out_dim || b >= a.batch_size) return;

    const uint32_t half_dim = a.in_dim >> 1;
    const uint32_t n_words = (a.in_dim + 7u) >> 3;
    const uint32_t n_groups = (a.in_dim + 127u) >> 7;
    G_CPTR(uint16_t) h_row = reinterpret_cast<G_CPTR(uint16_t)>(a.h_va) + static_cast<uint64_t>(b) * half_dim;
    G_CPTR(uint16_t) e_row = reinterpret_cast<G_CPTR(uint16_t)>(a.e_va) + static_cast<uint64_t>(b) * half_dim;
    G_CPTR(uint32_t) wg = reinterpret_cast<G_CPTR(uint32_t)>(a.w_packed_va);
    G_CPTR(uint16_t) sg = reinterpret_cast<G_CPTR(uint16_t)>(a.w_scale_bf16_va);
    const uint64_t up_off_w = static_cast<uint64_t>(a.out_dim) * n_words;
    const uint64_t up_off_s = static_cast<uint64_t>(a.out_dim) * n_groups;

    const float g = hy41_dfly_i4_split_dot_wave(
        wg + static_cast<uint64_t>(n) * n_words,
        sg + static_cast<uint64_t>(n) * n_groups,
        h_row, e_row, half_dim, lane);
    const float u = hy41_dfly_i4_split_dot_wave(
        wg + up_off_w + static_cast<uint64_t>(n) * n_words,
        sg + up_off_s + static_cast<uint64_t>(n) * n_groups,
        h_row, e_row, half_dim, lane);
    if (lane == 0u) {
        const float y = hix2_kir::silu_f32(g) * u;
        reinterpret_cast<G_PTR(uint16_t)>(a.low_va)[static_cast<uint64_t>(b) * a.out_dim + n] =
            hix2_kir::f32_to_f16_bits_rn(y);
    }
}

// DFly2.1 logit_correction stage 2: logits[b, vocab] += (out_proj_i4 @ (low[b] * slot_scale[slot]))
// Supports TP vocab slice via out_row_offset.
// Grid: ((out_dim + 7) / 8, batch_size, 1), Block: (256, 1, 1)
extern "C" __global__ __launch_bounds__(256)
void hix2_hy41_dfly_lc_add_logits_i4(Hix2Hy41DflyLcArgs a) {
    const uint32_t tid = static_cast<uint32_t>(threadIdx.x);
    const uint32_t wave = tid >> 5;
    const uint32_t lane = tid & 31u;
    const uint32_t n = static_cast<uint32_t>(blockIdx.x) * 8u + wave;
    const uint32_t b = static_cast<uint32_t>(blockIdx.y);
    if (n >= a.out_dim || b >= a.batch_size) return;

    const uint32_t n_words = (a.rank + 7u) >> 3;
    const uint32_t n_groups = (a.rank + 127u) >> 7;
    G_CPTR(uint32_t) w_row = reinterpret_cast<G_CPTR(uint32_t)>(a.w_packed_va) + static_cast<uint64_t>(n) * n_words;
    G_CPTR(uint16_t) s_row = reinterpret_cast<G_CPTR(uint16_t)>(a.w_scale_bf16_va) + static_cast<uint64_t>(n) * n_groups;
    G_CPTR(uint16_t) low_row = reinterpret_cast<G_CPTR(uint16_t)>(a.low_va) + static_cast<uint64_t>(b) * a.rank;

    float total = 0.0f;
    for (uint32_t g = 0u; g < n_groups; ++g) {
        const float sc = hix2_bf16_bits2f(s_row[g]);
        const uint32_t wb = g << 4;
        float ga = 0.0f;
        if (lane < 16u && (wb + lane) < n_words) {
            const uint32_t word = hix2_kir::kir_load_u32_slc(w_row + wb + lane);
            ga = hy41_dfly_i4_dot8(word, low_row, (wb + lane) << 3);
        }
        total = fmaf(ga, sc, total);
    }
    const float delta = hix2_kir::wave_sum_f32(total);
    if (lane == 0u) {
        const float s_mult = (a.slot_scale_va != 0ull)
            ? hix2_bf16_bits2f(reinterpret_cast<G_CPTR(uint16_t)>(a.slot_scale_va)[a.slot_id])
            : 1.0f;
        G_PTR(float) logits = reinterpret_cast<G_PTR(float)>(a.logits_va);
        const uint32_t out_stride = (a.out_stride != 0u) ? a.out_stride : a.out_dim;
        const uint64_t idx = static_cast<uint64_t>(b) * out_stride + (a.out_row_offset + n);
        logits[idx] = fmaf(delta, s_mult, logits[idx]);
    }
}

// DFly2.1 confidence head: out[b] = dot([h_draft[b, 3072], low[b, 128]], w[3200]) + bias
// Grid: (batch_size, 1, 1), Block: (256, 1, 1)
extern "C" __global__ __launch_bounds__(256)
void hix2_hy41_dfly_confidence(Hix2Hy41DflyFuseArgs a) {
    const uint32_t b = static_cast<uint32_t>(blockIdx.x);
    if (b >= a.batch_size) return;
    const uint32_t tid = static_cast<uint32_t>(threadIdx.x);
    const uint32_t wave = tid >> 5;
    const uint32_t lane = tid & 31u;
    const uint32_t h_dim = a.hidden;
    const uint32_t lc_dim = a.block_size;  // reuses block_size for logit_correction_rank (128)
    const uint32_t tot = h_dim + lc_dim;

    __shared__ float s_red[8];

    G_CPTR(uint16_t) h_row = reinterpret_cast<G_CPTR(uint16_t)>(a.blocks_va) + static_cast<uint64_t>(b) * h_dim;
    G_CPTR(uint16_t) lc_row = reinterpret_cast<G_CPTR(uint16_t)>(a.fused_va) + static_cast<uint64_t>(b) * lc_dim;
    G_CPTR(uint16_t) w = reinterpret_cast<G_CPTR(uint16_t)>(a.gate0_va);

    float dot = 0.0f;
    for (uint32_t d = tid; d < tot; d += 256u) {
        const float xv = (d < h_dim)
            ? hix2_kir::f16_bits_to_f32(h_row[d])
            : hix2_kir::f16_bits_to_f32(lc_row[d - h_dim]);
        dot = fmaf(xv, hix2_bf16_bits2f(w[d]), dot);
    }
    const float ws = hix2_kir::wave_sum_f32(dot);
    if (lane == 0u) s_red[wave] = ws;
    __syncthreads();
    if (tid == 0u) {
        float acc = a.bias_f32;
        #pragma unroll
        for (uint32_t ww = 0u; ww < 8u; ++ww) acc += s_red[ww];
        reinterpret_cast<G_PTR(float)>(a.out_va)[b] = acc;
    }
}
