#pragma once
// HIX2-KIR Shared Dynamic Activation Quantization & FWHT-Quant Drivers
//
// Consolidates per-row and per-128-column activation quantization helpers
// shared across FITQ 1.0, FITQ 2.0, and fused epilogue quantizers:
//   - Block reductions (amax / int32 sum)
//   - LDS chunk quantization & Wave32 blk128 quantization (kir_dot4_i8)
//   - Wave-cross (rot_in in {256, 512, 1024}) and 16 KiB LDS Kronecker drivers
//   - Generic kir_quant_a8_blk128_run dispatch driver

#include "hix2_fwht.h"
#include "hix2_kir_mma.h"
#include "hix2_kir_quant.h"
#include "hix2_kir_reduce.h"
#include "hix2_kir_sched.h"

namespace hix2_kir {

template <uint32_t NWaves>
__device__ __forceinline__ float kir_block_reduce_amax(float v, float* red, uint32_t tid) {
    v = fmaxf(v, hix2_shfl_xor_f32<16>(v));
    v = fmaxf(v, hix2_shfl_xor_f32<8>(v));
    v = fmaxf(v, hix2_shfl_xor_f32<4>(v));
    v = fmaxf(v, hix2_shfl_xor_f32<2>(v));
    v = fmaxf(v, hix2_shfl_xor_f32<1>(v));
    if ((tid & 31u) == 0u) red[tid >> 5] = v;
    kir_lds_barrier();
    if (tid == 0u) {
        float m = red[0];
        #pragma unroll
        for (uint32_t w = 1u; w < NWaves; ++w) m = fmaxf(m, red[w]);
        red[0] = m;
    }
    kir_lds_barrier();
    return red[0];
}

template <uint32_t NWaves>
__device__ __forceinline__ int32_t kir_block_reduce_i32(int32_t v, int32_t* red, uint32_t tid) {
    v += hix2_shfl_xor_i32<16>(v);
    v += hix2_shfl_xor_i32<8>(v);
    v += hix2_shfl_xor_i32<4>(v);
    v += hix2_shfl_xor_i32<2>(v);
    v += hix2_shfl_xor_i32<1>(v);
    if ((tid & 31u) == 0u) red[tid >> 5] = v;
    kir_lds_barrier();
    if (tid == 0u) {
        int32_t s = red[0];
        #pragma unroll
        for (uint32_t w = 1u; w < NWaves; ++w) s += red[w];
        red[0] = s;
    }
    kir_lds_barrier();
    return red[0];
}

__device__ __forceinline__ int32_t kir_quantize_lds_chunk(
    const float* lds_buf,
    G_PTR(uint32_t) out_i8_row,
    uint32_t col_off,
    uint32_t chunk_elems,
    float inv_sc,
    uint32_t tid) {
    int32_t s_loc = 0;
    const uint32_t n_words = chunk_elems >> 2;
    const uint32_t word_base = col_off >> 2;
    for (uint32_t w = tid; w < n_words; w += 256u) {
        const uint32_t b = w * 4u;
        const uint32_t q4 = hix2_pack_i8x4_from_f(
            lds_buf[b + 0u], lds_buf[b + 1u], lds_buf[b + 2u], lds_buf[b + 3u], inv_sc);
        out_i8_row[word_base + w] = q4;
        s_loc = kir_dot4_i8(q4, 0x01010101u, s_loc);
    }
    return s_loc;
}

__device__ __forceinline__ void kir_quantize_blk128_wave32(
    float (&v)[4],
    G_PTR(uint32_t) out_w,
    G_PTR(float) out_sc_row,
    G_PTR(int32_t) out_sum_row,
    uint32_t kb,
    uint32_t col,
    uint32_t k_cols,
    uint32_t lane) {
    float amax = fmaxf(fmaxf(fabsf(v[0]), fabsf(v[1])), fmaxf(fabsf(v[2]), fabsf(v[3])));
    amax = wave_max_f32_dpp_asm(amax);

    const float sc = (amax > 0.0f) ? (amax / 127.0f) : 0.0f;
    const float inv = (amax > 0.0f) ? (127.0f / amax) : 0.0f;

    int32_t sum_loc = 0;
    if (col < k_cols) {
        const uint32_t q4 = hix2_pack_i8x4_from_f(v[0], v[1], v[2], v[3], inv);
        out_w[col >> 2] = q4;
        sum_loc = kir_dot4_i8(q4, 0x01010101u, 0);
    }
    sum_loc = wave_sum_i32<true>(sum_loc);

    if (lane == 0u) {
        out_sc_row[kb] = sc;
        out_sum_row[kb] = sum_loc;
    }
}

__device__ __forceinline__ void kir_lds_quant_blk128_chunk(
    const float* lds_buf,
    G_PTR(uint32_t) out_w,
    G_PTR(float) out_sc_row,
    G_PTR(int32_t) out_sum_row,
    uint32_t c0,
    uint32_t chunk,
    uint32_t k_cols,
    uint32_t tid) {
    const uint32_t wave = tid >> 5;
    const uint32_t lane = tid & 31u;
    const uint32_t n_blk_chunk = (chunk + 127u) >> 7;
    const uint32_t kb0 = c0 >> 7;
    for (uint32_t b = wave; b < n_blk_chunk; b += 8u) {
        const uint32_t loc = b * 128u + lane * 4u;
        const uint32_t col = c0 + loc;
        float v[4] = {0.0f, 0.0f, 0.0f, 0.0f};
        if (loc + 3u < chunk) {
            const float4 fv = *reinterpret_cast<const float4*>(lds_buf + loc);
            v[0] = fv.x; v[1] = fv.y; v[2] = fv.z; v[3] = fv.w;
        }
        kir_quantize_blk128_wave32(v, out_w, out_sc_row, out_sum_row, kb0 + b, col, k_cols, lane);
    }
}

__device__ __forceinline__ void kir_kronecker_combine_pair(
    float (&acc)[4], const float (&rhs)[4], bool sub) {
    #pragma unroll
    for (uint32_t i = 0u; i < 4u; ++i) {
        acc[i] = sub ? (acc[i] - rhs[i]) : (acc[i] + rhs[i]);
    }
}

template <typename Load4096Fn, typename Load4Fn>
__device__ __forceinline__ void kir_fwht_quant_blk128_driver(
    Load4096Fn&& load_4096_fn,
    Load4Fn&& load4_fn,
    float* lds_buf,
    G_PTR(uint32_t) out_w,
    G_PTR(float) out_sc_row,
    G_PTR(int32_t) out_sum_row,
    uint32_t k_cols,
    uint32_t rot_in,
    bool do_fwht_small,
    uint32_t tid) {
    if (rot_in <= 4096u) {
        for (uint32_t c0 = 0u; c0 < k_cols; c0 += 4096u) {
            const uint32_t rem = k_cols - c0;
            const uint32_t chunk = (rem < 4096u) ? rem : 4096u;
            load_4096_fn(c0, chunk, lds_buf);
            if (do_fwht_small) {
                hix2_lds_fwht_chunk(lds_buf, chunk, rot_in, tid);
            } else {
                kir_lds_barrier();
            }
            kir_lds_quant_blk128_chunk(lds_buf, out_w, out_sc_row, out_sum_row, c0, chunk, k_cols, tid);
            kir_lds_barrier();
        }
        return;
    }
    const uint32_t b_sub = rot_in >> 12;
    const uint32_t wave = tid >> 5;
    const uint32_t lane = tid & 31u;
    for (uint32_t r0 = 0u; r0 < k_cols; r0 += rot_in) {
        for (uint32_t b = 0u; b < b_sub; ++b) {
            const uint32_t c0 = r0 + b * 4096u;
            for (uint32_t tile = wave; tile < 32u; tile += 8u) {
                const uint32_t loc = tile * 128u + lane * 4u;
                float x0[4], x1[4];
                load4_fn(r0 + loc, lane, x0);
                load4_fn(r0 + 4096u + loc, lane, x1);
                if (b_sub == 2u) {
                    constexpr float inv_s2 = 0.7071067811865475f;
                    kir_kronecker_combine_pair(x0, x1, b != 0u);
                    #pragma unroll
                    for (uint32_t i = 0u; i < 4u; ++i) lds_buf[loc + i] = x0[i] * inv_s2;
                } else {
                    kir_kronecker_combine_pair(x0, x1, (b & 1u) != 0u);
                    load4_fn(r0 + 8192u + loc, lane, x1);
                    kir_kronecker_combine_pair(x0, x1, b >= 2u);
                    load4_fn(r0 + 12288u + loc, lane, x1);
                    kir_kronecker_combine_pair(x0, x1, (b == 1u || b == 2u));
                    #pragma unroll
                    for (uint32_t i = 0u; i < 4u; ++i) lds_buf[loc + i] = x0[i] * 0.5f;
                }
            }
            hix2_lds_fwht_chunk(lds_buf, 4096u, 4096u, tid);
            kir_lds_quant_blk128_chunk(lds_buf, out_w, out_sc_row, out_sum_row, c0, 4096u, k_cols, tid);
            kir_lds_barrier();
        }
    }
}

__device__ __forceinline__ void kir_load_unpacked_signed4(
    G_CPTR(uint16_t) xp,
    G_CPTR(uint32_t) sig,
    uint32_t col,
    uint32_t k_cols,
    bool apply_sign,
    float (&v)[4]) {
    if (col + 3u < k_cols) {
        const uint2 xv = kir_load_h4_bits(xp + col);
        hix2_unpack_h2_word(xv.x, v[0], v[1]);
        hix2_unpack_h2_word(xv.y, v[2], v[3]);
        if (apply_sign && sig != nullptr) {
            const uint32_t sw = sig[col >> 5];
            #pragma unroll
            for (uint32_t i = 0u; i < 4u; ++i) v[i] = hix2_apply_sign_word(v[i], sw, col + i);
        }
    } else {
        #pragma unroll
        for (uint32_t i = 0u; i < 4u; ++i) v[i] = 0.0f;
    }
}

template <typename Load4Fn>
__device__ __forceinline__ void kir_fwht_quant_blk128_wave_cross(
    Load4Fn&& load4_fn,
    G_PTR(uint32_t) out_w,
    G_PTR(float) out_sc_row,
    G_PTR(int32_t) out_sum_row,
    uint32_t k_cols,
    uint32_t k_blk,
    uint32_t rot_in,
    uint32_t tid) {
    __shared__ __attribute__((aligned(16))) float cross_lds[8][128];
    const uint32_t wave = tid >> 5;
    const uint32_t lane = tid & 31u;
    const uint32_t n_w = rot_in >> 7;
    const uint32_t g_base = wave & ~(n_w - 1u);
    const uint32_t w_in_g = wave & (n_w - 1u);

    for (uint32_t c0 = 0u; c0 < k_cols; c0 += 1024u) {
        const uint32_t kb = (c0 >> 7) + wave;
        const bool w_active = (kb < k_blk);
        float v[4] = {0.0f, 0.0f, 0.0f, 0.0f};
        if (w_active) {
            load4_fn(c0 + wave * 128u, lane, v);
            hix2_fwht_block_wave32_regs(v, lane, 128u);
            *reinterpret_cast<float4*>(&cross_lds[wave][lane * 4u]) =
                make_float4(v[0], v[1], v[2], v[3]);
        }
        kir_lds_barrier();
        if (w_active) {
            if (rot_in == 256u) {
                const float4 q = *reinterpret_cast<const float4*>(&cross_lds[wave ^ 1u][lane * 4u]);
                constexpr float inv_s2 = 0.7071067811865475f;
                const bool is_hi = (w_in_g != 0u);
                v[0] = (is_hi ? (q.x - v[0]) : (v[0] + q.x)) * inv_s2;
                v[1] = (is_hi ? (q.y - v[1]) : (v[1] + q.y)) * inv_s2;
                v[2] = (is_hi ? (q.z - v[2]) : (v[2] + q.z)) * inv_s2;
                v[3] = (is_hi ? (q.w - v[3]) : (v[3] + q.w)) * inv_s2;
            } else {
                float res[4] = {0.0f, 0.0f, 0.0f, 0.0f};
                const uint32_t j_lim = (rot_in == 512u) ? 4u : 8u;
                const float scale = (rot_in == 512u) ? 0.5f : 0.3535533905932738f;
                for (uint32_t j = 0u; j < j_lim; ++j) {
                    const float4 qj = *reinterpret_cast<const float4*>(&cross_lds[g_base | j][lane * 4u]);
                    const float sgn = ((__popc(w_in_g & j) & 1u) != 0u) ? -1.0f : 1.0f;
                    res[0] += sgn * qj.x;
                    res[1] += sgn * qj.y;
                    res[2] += sgn * qj.z;
                    res[3] += sgn * qj.w;
                }
                #pragma unroll
                for (uint32_t i = 0u; i < 4u; ++i) v[i] = res[i] * scale;
            }
            kir_quantize_blk128_wave32(v, out_w, out_sc_row, out_sum_row, kb, kb * 128u + lane * 4u, k_cols, lane);
        }
        if (c0 + 1024u < k_cols) kir_lds_barrier();
    }
}

template <typename ArgsT, typename LoadSigned4Fn, typename LoadElemFn>
__device__ __forceinline__ void kir_quant_a8_blk128_run(
    const ArgsT& args,
    LoadSigned4Fn&& load_signed4_fn,
    LoadElemFn&& load_elem_fn) {
    const uint32_t row = static_cast<uint32_t>(blockIdx.x);
    if (row >= args.n_rows) return;
    const uint32_t tid = static_cast<uint32_t>(threadIdx.x);
    const uint32_t wave = tid >> 5;
    const uint32_t lane = tid & 31u;
    const uint32_t k_cols = args.k_cols;
    const uint32_t k_blk = (k_cols + 127u) >> 7;
    const uint32_t stride = (args.x_stride != 0u) ? args.x_stride : k_cols;
    const uint32_t rot_in = (args.rot_in > 1u) ? args.rot_in : 1u;

    G_CPTR(uint16_t) xp = reinterpret_cast<G_CPTR(uint16_t)>(args.x_va) + static_cast<uint64_t>(row) * stride;
    G_CPTR(uint32_t) sig = (rot_in > 1u && args.sign_in_va != 0ull)
        ? reinterpret_cast<G_CPTR(uint32_t)>(args.sign_in_va)
        : nullptr;
    G_PTR(uint32_t) out_w = reinterpret_cast<G_PTR(uint32_t)>(args.out_i8_va) +
        (static_cast<uint64_t>(row) * k_cols >> 2);
    G_PTR(float) out_sc_row = reinterpret_cast<G_PTR(float)>(args.out_sc_va) +
        static_cast<uint64_t>(row) * k_blk;
    G_PTR(int32_t) out_sum_row = reinterpret_cast<G_PTR(int32_t)>(args.out_sum_va) +
        static_cast<uint64_t>(row) * k_blk;

    if (rot_in == 1u || rot_in == 128u) {
        for (uint32_t kb = wave; kb < k_blk; kb += 8u) {
            const uint32_t col = kb * 128u + lane * 4u;
            float v[4];
            load_signed4_fn(xp, sig, col, k_cols, rot_in == 128u, v);
            if (rot_in == 128u) hix2_fwht_block_wave32_regs(v, lane, 128u);
            kir_quantize_blk128_wave32(v, out_w, out_sc_row, out_sum_row, kb, col, k_cols, lane);
        }
        return;
    }

    if ((rot_in == 256u || rot_in == 512u || rot_in == 1024u) && (k_cols & (rot_in - 1u)) == 0u) {
        kir_fwht_quant_blk128_wave_cross(
            [&](uint32_t col_base, uint32_t lane_idx, float (&out4)[4]) {
                load_signed4_fn(xp, sig, col_base + lane_idx * 4u, k_cols, true, out4);
            },
            out_w, out_sc_row, out_sum_row, k_cols, k_blk, rot_in, tid);
        return;
    }

    extern __shared__ float dyn_lds[];
    kir_fwht_quant_blk128_driver(
        [&](uint32_t c0, uint32_t chunk, float* lds_buf) {
            for (uint32_t i = tid; i < chunk; i += 256u) {
                lds_buf[i] = load_elem_fn(xp, sig, c0 + i, k_cols);
            }
        },
        [&](uint32_t col_base, uint32_t, float (&out4)[4]) {
            #pragma unroll
            for (uint32_t i = 0u; i < 4u; ++i) {
                out4[i] = load_elem_fn(xp, sig, col_base + i, k_cols);
            }
        },
        dyn_lds, out_w, out_sc_row, out_sum_row, k_cols, rot_in, true, tid);
}

// Fast blk128 quantization with 1-NR reciprocal (exact to <1 ULP across f16 range;
// exact IEEE fallback outside [1e-20, 1e20]) and fused zero-LDS DPP16 reductions.
__device__ __forceinline__ void kir_quantize_blk128_wave32_fast(
    float (&v)[4],
    G_PTR(uint32_t) out_w,
    G_PTR(float) out_sc_row,
    G_PTR(int32_t) out_sum_row,
    uint32_t kb,
    uint32_t col,
    uint32_t k_cols,
    uint32_t lane) {
    float amax = fmaxf(fmaxf(fabsf(v[0]), fabsf(v[1])), fmaxf(fabsf(v[2]), fabsf(v[3])));
    amax = wave_max_f32_dpp_asm(amax);

    const float sc = (amax > 0.0f) ? (amax / 127.0f) : 0.0f;
    float inv = 0.0f;
    if (amax > 1.0e-20f && amax < 1.0e20f) {
#if defined(HIX2_RDNA)
        float r = __builtin_amdgcn_rcpf(amax);
        r = r * fmaf(-amax, r, 2.0f);
        inv = 127.0f * r;
#else
        inv = 127.0f / amax;
#endif
    } else if (amax > 0.0f) {
        inv = 127.0f / amax;
    }

    int32_t sum_loc = 0;
    if (col < k_cols) {
        const uint32_t q4 = hix2_pack_i8x4_from_f(v[0], v[1], v[2], v[3], inv);
        out_w[col >> 2] = q4;
        sum_loc = kir_dot4_i8(q4, 0x01010101u, 0);
    }
    sum_loc = wave_sum_i32<true>(sum_loc);

    if (lane == 0u) {
        out_sc_row[kb] = sc;
        out_sum_row[kb] = sum_loc;
    }
}

// Dedicated zero-LDS fast path for rot_in in {1, 128}.
// Grid2D=false: grid=(n_rows, 1), block=256 (8 waves/CTA stride over k_blk).
// Grid2D=true:  grid=(ceil(k_blk/4), n_rows), block=128 (4 waves/CTA, low-M decode).
template <bool Grid2D, typename ArgsT>
__device__ __forceinline__ void kir_quant_a8_blk128_rot128_fast_run(const ArgsT& args) {
    const uint32_t row = Grid2D ? static_cast<uint32_t>(blockIdx.y) : static_cast<uint32_t>(blockIdx.x);
    if (row >= args.n_rows) return;
    const uint32_t tid = static_cast<uint32_t>(threadIdx.x);
    const uint32_t wave = tid >> 5;
    const uint32_t lane = tid & 31u;
    const uint32_t k_cols = args.k_cols;
    const uint32_t k_blk = (k_cols + 127u) >> 7;
    const uint32_t stride = (args.x_stride != 0u) ? args.x_stride : k_cols;
    const bool apply_rot = (args.rot_in == 128u);

    G_CPTR(uint16_t) xp = reinterpret_cast<G_CPTR(uint16_t)>(args.x_va) + static_cast<uint64_t>(row) * stride;
    G_CPTR(uint32_t) sig = (apply_rot && args.sign_in_va != 0ull)
        ? reinterpret_cast<G_CPTR(uint32_t)>(args.sign_in_va)
        : nullptr;
    G_PTR(uint32_t) out_w = reinterpret_cast<G_PTR(uint32_t)>(args.out_i8_va) +
        (static_cast<uint64_t>(row) * k_cols >> 2);
    G_PTR(float) out_sc_row = reinterpret_cast<G_PTR(float)>(args.out_sc_va) +
        static_cast<uint64_t>(row) * k_blk;
    G_PTR(int32_t) out_sum_row = reinterpret_cast<G_PTR(int32_t)>(args.out_sum_va) +
        static_cast<uint64_t>(row) * k_blk;

    if constexpr (Grid2D) {
        const uint32_t kb = static_cast<uint32_t>(blockIdx.x) * 4u + wave;
        if (kb >= k_blk) return;
        const uint32_t col = kb * 128u + lane * 4u;
        float v[4];
        kir_load_unpacked_signed4(xp, sig, col, k_cols, apply_rot, v);
        if (apply_rot) hix2_fwht_block_wave32_regs(v, lane, 128u);
        kir_quantize_blk128_wave32_fast(v, out_w, out_sc_row, out_sum_row, kb, col, k_cols, lane);
    } else {
        for (uint32_t kb = wave; kb < k_blk; kb += 8u) {
            const uint32_t col = kb * 128u + lane * 4u;
            float v[4];
            kir_load_unpacked_signed4(xp, sig, col, k_cols, apply_rot, v);
            if (apply_rot) hix2_fwht_block_wave32_regs(v, lane, 128u);
            kir_quantize_blk128_wave32_fast(v, out_w, out_sc_row, out_sum_row, kb, col, k_cols, lane);
        }
    }
}

// Fused zero-LDS unrot_out (rot_out in [1..128]) + exact f16 round-trip + quant_a8_blk128 (rot_in in {1, 128}).
// Eliminates one launch, one global barrier, and one f16 VRAM round-trip when write_unrot == 0.
template <bool Grid2D, typename ArgsT>
__device__ __forceinline__ void kir_unrot_quant_a8_blk128_rot128_tile(
    const ArgsT& args,
    uint32_t row,
    uint32_t kb,
    uint32_t k_cols,
    uint32_t k_blk,
    uint32_t stride,
    uint32_t lane) {
    const uint32_t col = kb * 128u + lane * 4u;
    const bool valid = (col + 3u < k_cols);
    G_PTR(uint16_t) yp = reinterpret_cast<G_PTR(uint16_t)>(args.y_va) + static_cast<uint64_t>(row) * stride;
    float v[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    if (valid) {
        const uint2 yv = kir_load_h4_bits(yp + col);
        hix2_unpack_h2_word(yv.x, v[0], v[1]);
        hix2_unpack_h2_word(yv.y, v[2], v[3]);
    }
    if (args.rot_out > 1u) {
        hix2_fwht_block_wave32_regs(v, lane, args.rot_out);
        if (args.out_signs_va != 0ull && valid) {
            const uint32_t sw = reinterpret_cast<G_CPTR(uint32_t)>(args.out_signs_va)[col >> 5];
            #pragma unroll
            for (uint32_t i = 0u; i < 4u; ++i) v[i] = hix2_apply_sign_word(v[i], sw, col + i);
        }
    }
    // Exact f16 round-trip matches standalone unrot_out -> quant_a8_blk128 bit-for-bit.
    uint16_t h[4] = {0u, 0u, 0u, 0u};
    if (valid) {
        #pragma unroll
        for (uint32_t i = 0u; i < 4u; ++i) h[i] = hix2_f2h_bits(v[i]);
        if (args.write_unrot != 0u) {
            uint2 pv;
            pv.x = static_cast<uint32_t>(h[0]) | (static_cast<uint32_t>(h[1]) << 16);
            pv.y = static_cast<uint32_t>(h[2]) | (static_cast<uint32_t>(h[3]) << 16);
            *reinterpret_cast<G_PTR(uint2)>(yp + col) = pv;
        }
        #pragma unroll
        for (uint32_t i = 0u; i < 4u; ++i) v[i] = hix2_h_bits2f(h[i]);
    } else {
        #pragma unroll
        for (uint32_t i = 0u; i < 4u; ++i) v[i] = 0.0f;
    }

    const bool apply_rot_in = (args.rot_in == 128u);
    if (apply_rot_in) {
        if (args.sign_in_va != 0ull && valid) {
            const uint32_t sw = reinterpret_cast<G_CPTR(uint32_t)>(args.sign_in_va)[col >> 5];
            #pragma unroll
            for (uint32_t i = 0u; i < 4u; ++i) v[i] = hix2_apply_sign_word(v[i], sw, col + i);
        }
        hix2_fwht_block_wave32_regs(v, lane, 128u);
    }

    const uint32_t out_stride = (args.out_k_stride != 0u) ? args.out_k_stride : k_cols;
    const uint32_t out_k_blk = (out_stride + 127u) >> 7;
    G_PTR(uint32_t) out_w = reinterpret_cast<G_PTR(uint32_t)>(args.out_i8_va) +
        (static_cast<uint64_t>(row) * out_stride >> 2);
    G_PTR(float) out_sc_row = reinterpret_cast<G_PTR(float)>(args.out_sc_va) +
        static_cast<uint64_t>(row) * out_k_blk;
    G_PTR(int32_t) out_sum_row = reinterpret_cast<G_PTR(int32_t)>(args.out_sum_va) +
        static_cast<uint64_t>(row) * out_k_blk;
    kir_quantize_blk128_wave32_fast(v, out_w, out_sc_row, out_sum_row, kb, col, k_cols, lane);
}

template <bool Grid2D, typename ArgsT>
__device__ __forceinline__ void kir_unrot_quant_a8_blk128_rot128_run(const ArgsT& args) {
    const uint32_t row = Grid2D ? static_cast<uint32_t>(blockIdx.y) : static_cast<uint32_t>(blockIdx.x);
    if (row >= args.n_rows) return;
    const uint32_t tid = static_cast<uint32_t>(threadIdx.x);
    const uint32_t wave = tid >> 5;
    const uint32_t lane = tid & 31u;
    const uint32_t k_cols = args.k_cols;
    const uint32_t k_blk = (k_cols + 127u) >> 7;
    const uint32_t stride = (args.y_stride != 0u) ? args.y_stride : k_cols;

    if constexpr (Grid2D) {
        const uint32_t kb = static_cast<uint32_t>(blockIdx.x) * 4u + wave;
        if (kb >= k_blk) return;
        kir_unrot_quant_a8_blk128_rot128_tile<true>(args, row, kb, k_cols, k_blk, stride, lane);
    } else {
        for (uint32_t kb = wave; kb < k_blk; kb += 8u) {
            kir_unrot_quant_a8_blk128_rot128_tile<false>(args, row, kb, k_cols, k_blk, stride, lane);
        }
    }
}

} // namespace hix2_kir
