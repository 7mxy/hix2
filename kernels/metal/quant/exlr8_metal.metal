// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the hix2 project
//
// HIX2-KIR-METAL: EXLR8 v5 Apple Silicon Metal 4 / NAX Compute Kernels.
// Mirrors kernels/hip/quant/hix2_kir_exlr8.h & abi/common/hix2_exlr8_abi.h.

#include "hix2_metal_common.h"
#include "hix2_metal_nax.h"
#include "common/hix2_exlr8_abi.h"

static_assert(sizeof(Hix2Exlr8SparseEntry) == 16, "Hix2Exlr8SparseEntry size mismatch");
static_assert(sizeof(Hix2Exlr8QhealOverlayDesc) == 64, "Hix2Exlr8QhealOverlayDesc size mismatch");
static_assert(sizeof(Hix2Exlr8Desc) == 64, "Hix2Exlr8Desc size mismatch");
static_assert(sizeof(Hix2Exlr8DequantArgs) == 32, "Hix2Exlr8DequantArgs size mismatch");
static_assert(sizeof(Hix2Exlr8MatmulArgs) == 64, "Hix2Exlr8MatmulArgs size mismatch");
static_assert(sizeof(Hix2Exlr8QhealApplyArgs) == 64, "Hix2Exlr8QhealApplyArgs size mismatch");

constant constexpr uint32_t kExlr8GemmTileM = 8u;
constant constexpr uint32_t kExlr8GemmThreads = 128u;
constant constexpr float kExlr8InvSqrt128 = 0.08838834764831844055f;

static inline bool exlr8_valid_k(uint32_t cb, uint32_t k_x4, bool f16_mode) {
    if (cb == HIX2_EXLR8_CB_MCG || cb == HIX2_EXLR8_CB_MUL1) {
        if (k_x4 == 0u || (k_x4 & 3u) != 0u) return false;
        const uint32_t k = k_x4 >> 2;
        const uint32_t max_k = f16_mode ? 6u : 5u;
        return k >= 1u && k <= max_k;
    }
    if (cb == HIX2_EXLR8_CB_PMCGX || cb == HIX2_EXLR8_CB_PMUL1X) {
        if (k_x4 == 0u || (k_x4 & 1u) != 0u) return false;
        const uint32_t max_x4 = f16_mode ? 24u : 20u;
        return k_x4 >= 2u && k_x4 <= max_x4;
    }
    if (cb == HIX2_EXLR8_CB_Q7X) {
        if (f16_mode) return false;
        return k_x4 == 3u || k_x4 == 4u || k_x4 == 5u;
    }
    return false;
}

static inline uint16_t exlr8_hadd_bits(uint16_t a, uint16_t b) {
    return as_type<uint16_t>(as_type<half>(a) + as_type<half>(b));
}

static inline uint16_t exlr8_hfma_bits(uint16_t a, uint16_t b, uint16_t c) {
    return as_type<uint16_t>(fma(as_type<half>(a), as_type<half>(b), as_type<half>(c)));
}

static inline float exlr8_round_f16_via_e4m3_f32(uint16_t h_bits) {
    const uint32_t sign = static_cast<uint32_t>(h_bits) & 0x8000u;
    const uint32_t mag = static_cast<uint32_t>(h_bits) & 0x7FFFu;
    if (mag > 0x7C00u) {
        return as_type<float>(0x7FC00000u);
    }
    if (mag >= 0x5F00u) {
        return hix2_h_bits2f(static_cast<uint16_t>(sign | 0x5F00u));
    }
    if (mag < 0x2400u) {
        const float mag_f = hix2_h_bits2f(static_cast<uint16_t>(mag));
        const float q = rint(mag_f * 512.0f) * (1.0f / 512.0f);
        return (sign != 0u) ? -q : q;
    }
    const uint32_t rounded = (mag + 0x003Fu + ((mag >> 7) & 1u)) & 0xFF80u;
    return hix2_h_bits2f(static_cast<uint16_t>(sign | rounded));
}

static inline uint32_t exlr8_sum_bytes_u32(uint32_t x) {
    return (x & 0xFFu) + ((x >> 8) & 0xFFu) + ((x >> 16) & 0xFFu) + ((x >> 24) & 0xFFu);
}

static inline uint32_t exlr8_inv_placement(uint32_t r, uint32_t c) {
    const uint32_t t = ((c & 7u) << 2) | ((r >> 1) & 3u);
    const uint32_t i = (r & 1u) | ((r >> 2) & 2u) | ((c >> 1) & 4u);
    return (t << 3) | i;
}

static inline void exlr8_placement_rc(uint32_t j, thread uint32_t& r, thread uint32_t& c) {
    const uint32_t t = j >> 3;
    const uint32_t i = j & 7u;
    const uint32_t r0 = (t & 3u) << 1;
    const uint32_t c0 = t >> 2;
    const uint32_t dr = (i & 1u) + ((i & 2u) << 2);
    const uint32_t dc = (i & 4u) << 1;
    r = r0 + dr;
    c = c0 + dc;
}

static inline uint32_t exlr8_ring_read_bits(
    device const uint32_t* tile_ptr,
    uint32_t n_words,
    uint32_t end_bit,
    uint32_t width) {
    const uint32_t total_bits = n_words << 5;
    uint32_t start_bit = end_bit + total_bits - width;
    if (start_bit >= total_bits) start_bit -= total_bits;
    const uint32_t w0_idx = start_bit >> 5;
    const uint32_t bit_off = start_bit & 31u;
    const uint32_t w0 = tile_ptr[w0_idx];
    const uint32_t mask = (1u << width) - 1u;
    if (bit_off + width <= 32u) {
        return (w0 >> (32u - bit_off - width)) & mask;
    }
    const uint32_t w1_idx = (w0_idx + 1u == n_words) ? 0u : (w0_idx + 1u);
    const uint32_t w1 = tile_ptr[w1_idx];
    const uint32_t hi_bits = 32u - bit_off;
    const uint32_t lo_bits = width - hi_bits;
    const uint32_t hi = (w0 & ((1u << hi_bits) - 1u)) << lo_bits;
    const uint32_t lo = w1 >> (32u - lo_bits);
    return hi | lo;
}

static inline float exlr8_decode_mcg_f32(uint32_t s, bool f16_mode) {
    const uint32_t x = (((s & 0xFFFFu) * HIX2_EXLR8_MCG_MUL) & HIX2_EXLR8_MCG_MASK) ^ HIX2_EXLR8_MCG_XOR;
    const uint16_t sum_bits = exlr8_hadd_bits(static_cast<uint16_t>(x), static_cast<uint16_t>(x >> 16));
    return f16_mode ? hix2_h_bits2f(sum_bits) : exlr8_round_f16_via_e4m3_f32(sum_bits);
}

static inline float exlr8_decode_mul1_f32(uint32_t s, bool f16_mode) {
    const uint32_t x = (s & 0xFFFFu) * HIX2_EXLR8_MUL1_MUL;
    const uint32_t sb = exlr8_sum_bytes_u32(x);
    if (f16_mode) {
        return static_cast<float>(static_cast<int32_t>(sb) - 510) *
               hix2_h_bits2f(static_cast<uint16_t>(HIX2_EXLR8_C_MUL1_BITS));
    }
    const uint16_t base_bits = hix2_f2h_bits(static_cast<float>(1024u + sb));
    const uint16_t v_bits = exlr8_hfma_bits(
        base_bits,
        static_cast<uint16_t>(HIX2_EXLR8_C_MUL1_BITS),
        static_cast<uint16_t>(HIX2_EXLR8_D_MUL1_BITS));
    return exlr8_round_f16_via_e4m3_f32(v_bits);
}

static inline void exlr8_decode_pmcgx_f32(
    uint32_t w_in,
    bool f16_mode,
    thread float& v0,
    thread float& v1) {
    const uint32_t w = w_in & 0x000FFFFFu;
    const uint32_t x1 = ((w * HIX2_EXLR8_MCG_MUL) & HIX2_EXLR8_MCG_MASK) ^ HIX2_EXLR8_MCG_XOR;
    const uint32_t x2 = ((w * HIX2_EXLR8_PMCGX_MUL2) & HIX2_EXLR8_MCG_MASK) ^ HIX2_EXLR8_MCG_XOR;
    const uint16_t b0 = exlr8_hadd_bits(static_cast<uint16_t>(x1), static_cast<uint16_t>(x2 >> 16));
    const uint16_t b1 = exlr8_hadd_bits(static_cast<uint16_t>(x1 >> 16), static_cast<uint16_t>(x2));
    v0 = f16_mode ? hix2_h_bits2f(b0) : exlr8_round_f16_via_e4m3_f32(b0);
    v1 = f16_mode ? hix2_h_bits2f(b1) : exlr8_round_f16_via_e4m3_f32(b1);
}

static inline void exlr8_decode_pmul1x_f32(
    uint32_t w_in,
    bool f16_mode,
    thread float& v0,
    thread float& v1) {
    const uint32_t w = w_in & 0x000FFFFFu;
    const uint32_t x1 = w * HIX2_EXLR8_PMUL1X_MUL1;
    const uint32_t x2 = w * HIX2_EXLR8_PMUL1X_MUL2;
    const uint32_t s0 = (x1 & 0xFFu) + ((x1 >> 8) & 0xFFu) + ((x2 >> 16) & 0xFFu) + ((x2 >> 24) & 0xFFu);
    const uint32_t s1 = ((x1 >> 16) & 0xFFu) + ((x1 >> 24) & 0xFFu) + (x2 & 0xFFu) + ((x2 >> 8) & 0xFFu);
    if (f16_mode) {
        const float c = hix2_h_bits2f(static_cast<uint16_t>(HIX2_EXLR8_C_MUL1_BITS));
        v0 = static_cast<float>(static_cast<int32_t>(s0) - 510) * c;
        v1 = static_cast<float>(static_cast<int32_t>(s1) - 510) * c;
        return;
    }
    const uint16_t b0 = exlr8_hfma_bits(
        hix2_f2h_bits(static_cast<float>(1024u + s0)),
        static_cast<uint16_t>(HIX2_EXLR8_C_MUL1_BITS),
        static_cast<uint16_t>(HIX2_EXLR8_D_MUL1_BITS));
    const uint16_t b1 = exlr8_hfma_bits(
        hix2_f2h_bits(static_cast<float>(1024u + s1)),
        static_cast<uint16_t>(HIX2_EXLR8_C_MUL1_BITS),
        static_cast<uint16_t>(HIX2_EXLR8_D_MUL1_BITS));
    v0 = exlr8_round_f16_via_e4m3_f32(b0);
    v1 = exlr8_round_f16_via_e4m3_f32(b1);
}

static inline int32_t exlr8_decode_q7x_lane(uint32_t w_in, uint32_t m) {
    const uint32_t x = (w_in & 0x000FFFFFu) << 12;
    const uint64_t mul = static_cast<uint64_t>(x) *
                         static_cast<uint64_t>((m < 2u) ? HIX2_EXLR8_PMUL1X_MUL1 : HIX2_EXLR8_PMUL1X_MUL2);
    const uint32_t h = static_cast<uint32_t>(mul >> 32);
    const uint32_t shifted = ((m & 1u) != 0u) ? (h >> 8) : h;
    return static_cast<int32_t>(popcount(shifted & 0x3Fu)) - 3;
}

static inline float exlr8_decode_elem_f32(
    device const uint32_t* tile_ptr,
    uint32_t cb,
    bool f16_mode,
    uint32_t k_x4,
    uint32_t j) {
    const uint32_t n_words = k_x4 << 1;
    if (cb == HIX2_EXLR8_CB_MCG) {
        const uint32_t step = k_x4 >> 2;
        const uint32_t s = exlr8_ring_read_bits(tile_ptr, n_words, (j + 1u) * step, 16u);
        return exlr8_decode_mcg_f32(s, f16_mode);
    }
    if (cb == HIX2_EXLR8_CB_MUL1) {
        const uint32_t step = k_x4 >> 2;
        const uint32_t s = exlr8_ring_read_bits(tile_ptr, n_words, (j + 1u) * step, 16u);
        return exlr8_decode_mul1_f32(s, f16_mode);
    }
    if (cb == HIX2_EXLR8_CB_PMCGX) {
        const uint32_t step = k_x4 >> 1;
        const uint32_t p = j >> 1;
        const uint32_t w = exlr8_ring_read_bits(tile_ptr, n_words, (p + 1u) * step, 20u);
        float v0, v1;
        exlr8_decode_pmcgx_f32(w, f16_mode, v0, v1);
        return ((j & 1u) == 0u) ? v0 : v1;
    }
    if (cb == HIX2_EXLR8_CB_PMUL1X) {
        const uint32_t step = k_x4 >> 1;
        const uint32_t p = j >> 1;
        const uint32_t w = exlr8_ring_read_bits(tile_ptr, n_words, (p + 1u) * step, 20u);
        float v0, v1;
        exlr8_decode_pmul1x_f32(w, f16_mode, v0, v1);
        return ((j & 1u) == 0u) ? v0 : v1;
    }
    const uint32_t q = j >> 2;
    const uint32_t w = exlr8_ring_read_bits(tile_ptr, n_words, (q + 1u) * k_x4, 20u);
    return static_cast<float>(exlr8_decode_q7x_lane(w, j & 3u));
}

static inline float exlr8_load_f16_or_f32(uint64_t base_va, uint64_t idx, bool is_f32) {
    if (is_f32) {
        return reinterpret_cast<device const float*>(base_va)[idx];
    }
    return hix2_h_bits2f(reinterpret_cast<device const uint16_t*>(base_va)[idx]);
}

static inline void exlr8_store_f16_or_f32(uint64_t base_va, uint64_t idx, bool is_f32, float v) {
    if (is_f32) {
        reinterpret_cast<device float*>(base_va)[idx] = v;
    } else {
        reinterpret_cast<device uint16_t*>(base_va)[idx] = hix2_f2h_bits(v);
    }
}

static inline float exlr8_load_scale_opt(uint64_t scale_va, uint64_t idx) {
    if (scale_va == 0ull) return 1.0f;
    return hix2_h_bits2f(reinterpret_cast<device const uint16_t*>(scale_va)[idx]);
}

static inline uint64_t exlr8_tile_index(
    uint32_t rt,
    uint32_t kt,
    uint32_t n_rt,
    uint32_t n_kt,
    uint32_t layout) {
    return (layout == HIX2_EXLR8_LAYOUT_INPUT_MAJOR_TILES)
        ? (static_cast<uint64_t>(kt) * n_rt + rt)
        : (static_cast<uint64_t>(rt) * n_kt + kt);
}

static inline void exlr8_fwht128_simd32(
    thread float& v0,
    thread float& v1,
    thread float& v2,
    thread float& v3,
    uint32_t lane) {
    for (ushort stride = 1u; stride <= 16u; stride <<= 1) {
        const bool hi = (lane & static_cast<uint32_t>(stride)) != 0u;
        const float o0 = simd_shuffle_xor(v0, stride);
        const float o1 = simd_shuffle_xor(v1, stride);
        const float o2 = simd_shuffle_xor(v2, stride);
        const float o3 = simd_shuffle_xor(v3, stride);
        v0 = hi ? (o0 - v0) : (v0 + o0);
        v1 = hi ? (o1 - v1) : (v1 + o1);
        v2 = hi ? (o2 - v2) : (v2 + o2);
        v3 = hi ? (o3 - v3) : (v3 + o3);
    }
    const float t0 = v0 + v1;
    const float t1 = v0 - v1;
    const float t2 = v2 + v3;
    const float t3 = v2 - v3;
    v0 = (t0 + t2) * kExlr8InvSqrt128;
    v1 = (t1 + t3) * kExlr8InvSqrt128;
    v2 = (t0 - t2) * kExlr8InvSqrt128;
    v3 = (t1 - t3) * kExlr8InvSqrt128;
}

static inline uint32_t exlr8_sparse_lower_bound(
    device const Hix2Exlr8SparseEntry* entries,
    uint32_t count,
    uint32_t target_row) {
    uint32_t lo = 0u;
    uint32_t hi = count;
    while (lo < hi) {
        const uint32_t mid = lo + ((hi - lo) >> 1);
        if (entries[mid].row < target_row) {
            lo = mid + 1u;
        } else {
            hi = mid;
        }
    }
    return lo;
}

static inline uint32_t exlr8_sparse_find_col(
    device const Hix2Exlr8SparseEntry* entries,
    uint32_t lo_init,
    uint32_t hi_init,
    uint32_t row,
    uint32_t col) {
    uint32_t lo = lo_init;
    uint32_t hi = hi_init;
    while (lo < hi) {
        const uint32_t mid = lo + ((hi - lo) >> 1);
        const Hix2Exlr8SparseEntry e = entries[mid];
        if (e.row < row || (e.row == row && e.col < col)) {
            lo = mid + 1u;
        } else if (e.row > row || e.col > col) {
            hi = mid;
        } else {
            return mid;
        }
    }
    return 0xFFFFFFFFu;
}

static inline float exlr8_lora_elem_f32(
    thread const Hix2Exlr8QhealOverlayDesc& ov,
    uint32_t r,
    uint32_t c) {
    if (ov.lora_rank == 0u || ov.lora_a_va == 0ull || ov.lora_b_va == 0ull) return 0.0f;
    const bool q_f16 = (ov.flags & HIX2_EXLR8_FLAG_QHEAL_F16) != 0u;
    const uint64_t b_row_off = static_cast<uint64_t>(r) * ov.lora_rank;
    float sum = 0.0f;
    for (uint32_t p = 0u; p < ov.lora_rank; ++p) {
        const float bp = exlr8_load_f16_or_f32(ov.lora_b_va, b_row_off + p, !q_f16);
        const float ap = exlr8_load_f16_or_f32(ov.lora_a_va, static_cast<uint64_t>(p) * ov.k_cols + c, !q_f16);
        sum = fma(bp, ap, sum);
    }
    return ov.lora_alpha * sum;
}

static inline float exlr8_apply_sparse_to_weight(
    device const Hix2Exlr8SparseEntry* sp_entries,
    uint32_t sp_lo,
    uint32_t sp_hi,
    bool sp_replace,
    thread const Hix2Exlr8QhealOverlayDesc& ov,
    uint32_t r,
    uint32_t c,
    float w_eff) {
    if (sp_lo >= sp_hi) return w_eff;
    const uint32_t hit = exlr8_sparse_find_col(sp_entries, sp_lo, sp_hi, r, c);
    if (hit == 0xFFFFFFFFu) return w_eff;
    const float sv = sp_entries[hit].value;
    if (!sp_replace) return w_eff + sv;
    return sv - exlr8_lora_elem_f32(ov, r, c);
}

static inline float exlr8_lora_dot_row_f32(
    thread const Hix2Exlr8QhealOverlayDesc& ov,
    uint32_t r,
    uint32_t m,
    uint64_t x_va,
    uint32_t x_stride,
    bool x_f32,
    bool apply_fwht,
    uint32_t lane) {
    if (ov.lora_rank == 0u || ov.lora_a_va == 0ull || ov.lora_b_va == 0ull) return 0.0f;
    const bool q_f16 = (ov.flags & HIX2_EXLR8_FLAG_QHEAL_F16) != 0u;
    const uint64_t x_row_off = static_cast<uint64_t>(m) * x_stride;
    const uint64_t b_row_off = static_cast<uint64_t>(r) * ov.lora_rank;
    float total = 0.0f;
    for (uint32_t p = 0u; p < ov.lora_rank; ++p) {
        const uint64_t a_row_off = static_cast<uint64_t>(p) * ov.k_cols;
        float ax = 0.0f;
        uint32_t kb = 0u;
        if (apply_fwht) {
            for (; kb + 128u <= ov.k_cols; kb += 128u) {
                float x0 = exlr8_load_f16_or_f32(x_va, x_row_off + kb + lane, x_f32);
                float x1 = exlr8_load_f16_or_f32(x_va, x_row_off + kb + lane + 32u, x_f32);
                float x2 = exlr8_load_f16_or_f32(x_va, x_row_off + kb + lane + 64u, x_f32);
                float x3 = exlr8_load_f16_or_f32(x_va, x_row_off + kb + lane + 96u, x_f32);
                exlr8_fwht128_simd32(x0, x1, x2, x3, lane);
                ax = fma(exlr8_load_f16_or_f32(ov.lora_a_va, a_row_off + kb + lane, !q_f16), x0, ax);
                ax = fma(exlr8_load_f16_or_f32(ov.lora_a_va, a_row_off + kb + lane + 32u, !q_f16), x1, ax);
                ax = fma(exlr8_load_f16_or_f32(ov.lora_a_va, a_row_off + kb + lane + 64u, !q_f16), x2, ax);
                ax = fma(exlr8_load_f16_or_f32(ov.lora_a_va, a_row_off + kb + lane + 96u, !q_f16), x3, ax);
            }
        }
        for (uint32_t c = kb + lane; c < ov.k_cols; c += 32u) {
            ax = fma(
                exlr8_load_f16_or_f32(ov.lora_a_va, a_row_off + c, !q_f16),
                exlr8_load_f16_or_f32(x_va, x_row_off + c, x_f32),
                ax);
        }
        ax = simd_sum(ax);
        const float bp = exlr8_load_f16_or_f32(ov.lora_b_va, b_row_off + p, !q_f16);
        total = fma(bp, ax, total);
    }
    return ov.lora_alpha * total;
}

kernel void hix2_exlr8_dequant(
    constant Hix2Exlr8DequantArgs& args [[buffer(0)]],
    uint3 tgpig [[threadgroup_position_in_grid]],
    uint3 tpitg [[thread_position_in_threadgroup]]) {
    if (args.desc_va == 0ull || args.out_va == 0ull) return;
    const Hix2Exlr8Desc d = *reinterpret_cast<device const Hix2Exlr8Desc*>(args.desc_va);
    const uint32_t flags = d.flags | args.flags;
    const bool f16_mode = (flags & HIX2_EXLR8_FLAG_F16_MODE) != 0u;
    const bool out_f32 = (flags & HIX2_EXLR8_FLAG_OUT_F32) != 0u;

    if (d.tiles_va == 0ull || d.n_rows == 0u || d.k_cols == 0u ||
        (d.n_rows & 15u) != 0u || (d.k_cols & 15u) != 0u ||
        !exlr8_valid_k(d.codebook, d.k_x4, f16_mode)) {
        return;
    }

    const uint32_t n_rt = d.n_rows >> 4;
    const uint32_t n_kt = d.k_cols >> 4;
    const uint32_t wave = tpitg.x >> 5;
    const uint32_t lane = tpitg.x & 31u;
    const uint32_t tile_linear = tgpig.x * 4u + wave;
    if (tile_linear >= n_rt * n_kt) return;

    const uint32_t rt = tile_linear / n_kt;
    const uint32_t kt = tile_linear - rt * n_kt;
    const uint32_t n_words = d.k_x4 << 1;
    const uint64_t t_idx = exlr8_tile_index(rt, kt, n_rt, n_kt, d.layout);
    device const uint32_t* tile_ptr = reinterpret_cast<device const uint32_t*>(d.tiles_va) + t_idx * n_words;

    const uint32_t out_stride = (args.out_stride >= d.k_cols) ? args.out_stride : d.k_cols;
    const float tile_sc = exlr8_load_scale_opt(d.tile_scale_va, static_cast<uint64_t>(rt) * n_kt + kt) * d.scalar_scale;
    const uint32_t r_base = rt << 4;
    const uint32_t c_base = kt << 4;

    if (d.codebook == HIX2_EXLR8_CB_MCG || d.codebook == HIX2_EXLR8_CB_MUL1) {
        const uint32_t step = d.k_x4 >> 2;
        for (uint32_t j = lane; j < HIX2_EXLR8_TILE_ELEMS; j += 32u) {
            const uint32_t s = exlr8_ring_read_bits(tile_ptr, n_words, (j + 1u) * step, 16u);
            const float v = (d.codebook == HIX2_EXLR8_CB_MCG)
                ? exlr8_decode_mcg_f32(s, f16_mode)
                : exlr8_decode_mul1_f32(s, f16_mode);
            uint32_t lr, lc;
            exlr8_placement_rc(j, lr, lc);
            const uint32_t gr = r_base + lr;
            const uint32_t gc = c_base + lc;
            const float val = v * tile_sc * exlr8_load_scale_opt(d.row_scale_va, gr) * exlr8_load_scale_opt(d.col_scale_va, gc);
            exlr8_store_f16_or_f32(args.out_va, static_cast<uint64_t>(gr) * out_stride + gc, out_f32, val);
        }
    } else if (d.codebook == HIX2_EXLR8_CB_PMCGX || d.codebook == HIX2_EXLR8_CB_PMUL1X) {
        const uint32_t step = d.k_x4 >> 1;
        for (uint32_t p = lane; p < (HIX2_EXLR8_TILE_ELEMS >> 1); p += 32u) {
            const uint32_t w = exlr8_ring_read_bits(tile_ptr, n_words, (p + 1u) * step, 20u);
            float v0, v1;
            if (d.codebook == HIX2_EXLR8_CB_PMCGX) {
                exlr8_decode_pmcgx_f32(w, f16_mode, v0, v1);
            } else {
                exlr8_decode_pmul1x_f32(w, f16_mode, v0, v1);
            }
            uint32_t lr0, lc0, lr1, lc1;
            exlr8_placement_rc(p << 1, lr0, lc0);
            exlr8_placement_rc((p << 1) | 1u, lr1, lc1);
            const uint32_t gr0 = r_base + lr0, gc0 = c_base + lc0;
            const uint32_t gr1 = r_base + lr1, gc1 = c_base + lc1;
            const float out0 = v0 * tile_sc * exlr8_load_scale_opt(d.row_scale_va, gr0) * exlr8_load_scale_opt(d.col_scale_va, gc0);
            const float out1 = v1 * tile_sc * exlr8_load_scale_opt(d.row_scale_va, gr1) * exlr8_load_scale_opt(d.col_scale_va, gc1);
            exlr8_store_f16_or_f32(args.out_va, static_cast<uint64_t>(gr0) * out_stride + gc0, out_f32, out0);
            exlr8_store_f16_or_f32(args.out_va, static_cast<uint64_t>(gr1) * out_stride + gc1, out_f32, out1);
        }
    } else {
        for (uint32_t q = lane; q < (HIX2_EXLR8_TILE_ELEMS >> 2); q += 32u) {
            const uint32_t w = exlr8_ring_read_bits(tile_ptr, n_words, (q + 1u) * d.k_x4, 20u);
            for (uint32_t m = 0u; m < 4u; ++m) {
                uint32_t lr, lc;
                exlr8_placement_rc((q << 2) | m, lr, lc);
                const uint32_t gr = r_base + lr;
                const uint32_t gc = c_base + lc;
                const float v = static_cast<float>(exlr8_decode_q7x_lane(w, m));
                const float val = v * tile_sc * exlr8_load_scale_opt(d.row_scale_va, gr) * exlr8_load_scale_opt(d.col_scale_va, gc);
                exlr8_store_f16_or_f32(args.out_va, static_cast<uint64_t>(gr) * out_stride + gc, out_f32, val);
            }
        }
    }
}

kernel void hix2_exlr8_gemv(
    constant Hix2Exlr8MatmulArgs& args [[buffer(0)]],
    uint3 tgpig [[threadgroup_position_in_grid]],
    uint3 tpitg [[thread_position_in_threadgroup]]) {
    if (args.desc_va == 0ull || args.x_va == 0ull || args.out_va == 0ull) return;
    const Hix2Exlr8Desc d = *reinterpret_cast<device const Hix2Exlr8Desc*>(args.desc_va);
    const uint32_t flags = d.flags | args.flags;
    const bool f16_mode = (flags & HIX2_EXLR8_FLAG_F16_MODE) != 0u;
    const bool out_f32 = (flags & HIX2_EXLR8_FLAG_OUT_F32) != 0u;
    const bool x_f32 = (flags & HIX2_EXLR8_FLAG_X_F32) != 0u;
    const bool apply_fwht = (flags & HIX2_EXLR8_FLAG_APPLY_FWHT_IN) != 0u;

    if (d.tiles_va == 0ull || d.n_rows == 0u || d.k_cols == 0u ||
        (d.n_rows & 15u) != 0u || (d.k_cols & 15u) != 0u ||
        !exlr8_valid_k(d.codebook, d.k_x4, f16_mode)) {
        return;
    }

    const uint32_t wave = tpitg.x >> 5;
    const uint32_t lane = tpitg.x & 31u;
    const uint32_t r = tgpig.x * 4u + wave;
    const uint32_t m = tgpig.y;
    if (r >= d.n_rows || m >= args.m_tokens) return;

    const uint32_t n_rt = d.n_rows >> 4;
    const uint32_t n_kt = d.k_cols >> 4;
    const uint32_t rt = r >> 4;
    const uint32_t lr = r & 15u;
    const uint32_t n_words = d.k_x4 << 1;
    const uint32_t x_stride = (args.x_stride >= d.k_cols) ? args.x_stride : d.k_cols;
    const uint32_t out_stride = (args.out_stride >= d.n_rows) ? args.out_stride : d.n_rows;
    device const uint32_t* tiles_base = reinterpret_cast<device const uint32_t*>(d.tiles_va);

    const float row_scalar = exlr8_load_scale_opt(d.row_scale_va, r) * d.scalar_scale;
    const uint64_t x_row_off = static_cast<uint64_t>(m) * x_stride;

    Hix2Exlr8QhealOverlayDesc ov = {};
    bool has_ov = false;
    bool sp_replace = false;
    uint32_t sp_lo = 0u;
    uint32_t sp_hi = 0u;
    device const Hix2Exlr8SparseEntry* sp_entries = nullptr;
    if (args.overlay_va != 0ull) {
        ov = *reinterpret_cast<device const Hix2Exlr8QhealOverlayDesc*>(args.overlay_va);
        has_ov = (ov.n_rows == d.n_rows && ov.k_cols == d.k_cols);
        if (has_ov && ov.sparse_count > 0u && ov.sparse_va != 0ull) {
            sp_entries = reinterpret_cast<device const Hix2Exlr8SparseEntry*>(ov.sparse_va);
            sp_replace = ((ov.flags | flags) & HIX2_EXLR8_FLAG_QHEAL_REPLACE) != 0u;
            sp_lo = exlr8_sparse_lower_bound(sp_entries, ov.sparse_count, r);
            sp_hi = exlr8_sparse_lower_bound(sp_entries, ov.sparse_count, r + 1u);
        }
    }

    float acc = 0.0f;
    uint32_t kb = 0u;
    if (apply_fwht) {
        for (; kb + 128u <= d.k_cols; kb += 128u) {
            float x0 = exlr8_load_f16_or_f32(args.x_va, x_row_off + kb + lane, x_f32);
            float x1 = exlr8_load_f16_or_f32(args.x_va, x_row_off + kb + lane + 32u, x_f32);
            float x2 = exlr8_load_f16_or_f32(args.x_va, x_row_off + kb + lane + 64u, x_f32);
            float x3 = exlr8_load_f16_or_f32(args.x_va, x_row_off + kb + lane + 96u, x_f32);
            exlr8_fwht128_simd32(x0, x1, x2, x3, lane);

            const float xs[4] = { x0, x1, x2, x3 };
            for (uint32_t ch = 0u; ch < 4u; ++ch) {
                const uint32_t c = kb + ch * 32u + lane;
                const uint32_t kt = c >> 4;
                const uint32_t lc = c & 15u;
                const uint64_t t_idx = exlr8_tile_index(rt, kt, n_rt, n_kt, d.layout);
                const float w_cb = exlr8_decode_elem_f32(
                    tiles_base + t_idx * n_words, d.codebook, f16_mode, d.k_x4, exlr8_inv_placement(lr, lc));
                const float tile_sc = exlr8_load_scale_opt(d.tile_scale_va, static_cast<uint64_t>(rt) * n_kt + kt);
                float w_eff = w_cb * tile_sc * exlr8_load_scale_opt(d.col_scale_va, c) * row_scalar;
                w_eff = exlr8_apply_sparse_to_weight(sp_entries, sp_lo, sp_hi, sp_replace, ov, r, c, w_eff);
                acc = fma(w_eff, xs[ch], acc);
            }
        }
    }
    for (uint32_t c = kb + lane; c < d.k_cols; c += 32u) {
        const uint32_t kt = c >> 4;
        const uint32_t lc = c & 15u;
        const uint64_t t_idx = exlr8_tile_index(rt, kt, n_rt, n_kt, d.layout);
        const float w_cb = exlr8_decode_elem_f32(
            tiles_base + t_idx * n_words, d.codebook, f16_mode, d.k_x4, exlr8_inv_placement(lr, lc));
        const float tile_sc = exlr8_load_scale_opt(d.tile_scale_va, static_cast<uint64_t>(rt) * n_kt + kt);
        float w_eff = w_cb * tile_sc * exlr8_load_scale_opt(d.col_scale_va, c) * row_scalar;
        w_eff = exlr8_apply_sparse_to_weight(sp_entries, sp_lo, sp_hi, sp_replace, ov, r, c, w_eff);
        const float xv = exlr8_load_f16_or_f32(args.x_va, x_row_off + c, x_f32);
        acc = fma(w_eff, xv, acc);
    }

    float out_v = simd_sum(acc);
    if (has_ov && ov.lora_rank > 0u) {
        out_v += exlr8_lora_dot_row_f32(ov, r, m, args.x_va, x_stride, x_f32, apply_fwht, lane);
    }
    if (lane == 0u) {
        exlr8_store_f16_or_f32(args.out_va, static_cast<uint64_t>(m) * out_stride + r, out_f32, out_v);
    }
}

kernel void hix2_exlr8_gemm(
    constant Hix2Exlr8MatmulArgs& args [[buffer(0)]],
    uint3 tgpig [[threadgroup_position_in_grid]],
    uint3 tpitg [[thread_position_in_threadgroup]]) {
    if (args.desc_va == 0ull || args.x_va == 0ull || args.out_va == 0ull) return;
    const Hix2Exlr8Desc d = *reinterpret_cast<device const Hix2Exlr8Desc*>(args.desc_va);
    const uint32_t flags = d.flags | args.flags;
    const bool f16_mode = (flags & HIX2_EXLR8_FLAG_F16_MODE) != 0u;
    const bool out_f32 = (flags & HIX2_EXLR8_FLAG_OUT_F32) != 0u;
    const bool x_f32 = (flags & HIX2_EXLR8_FLAG_X_F32) != 0u;
    const bool apply_fwht = (flags & HIX2_EXLR8_FLAG_APPLY_FWHT_IN) != 0u;

    if (d.tiles_va == 0ull || d.n_rows == 0u || d.k_cols == 0u ||
        (d.n_rows & 15u) != 0u || (d.k_cols & 15u) != 0u ||
        !exlr8_valid_k(d.codebook, d.k_x4, f16_mode)) {
        return;
    }

    const uint32_t tid = tpitg.x;
    const uint32_t wave = tid >> 5;
    const uint32_t lane = tid & 31u;
    const uint32_t n_rt = d.n_rows >> 4;
    const uint32_t n_kt = d.k_cols >> 4;
    const uint32_t n_words = d.k_x4 << 1;
    const uint32_t x_stride = (args.x_stride >= d.k_cols) ? args.x_stride : d.k_cols;
    const uint32_t out_stride = (args.out_stride >= d.n_rows) ? args.out_stride : d.n_rows;
    device const uint32_t* tiles_base = reinterpret_cast<device const uint32_t*>(d.tiles_va);

    Hix2Exlr8QhealOverlayDesc ov = {};
    bool has_ov = false;
    bool sp_replace = false;
    device const Hix2Exlr8SparseEntry* sp_entries = nullptr;
    if (args.overlay_va != 0ull) {
        ov = *reinterpret_cast<device const Hix2Exlr8QhealOverlayDesc*>(args.overlay_va);
        has_ov = (ov.n_rows == d.n_rows && ov.k_cols == d.k_cols);
        if (has_ov && ov.sparse_count > 0u && ov.sparse_va != 0ull) {
            sp_entries = reinterpret_cast<device const Hix2Exlr8SparseEntry*>(ov.sparse_va);
            sp_replace = ((ov.flags | flags) & HIX2_EXLR8_FLAG_QHEAL_REPLACE) != 0u;
        }
    }

#if HIX2_METAL_HAS_NAX
    // Metal 4 NAX tensor_ops::matmul2d tile (BM=8, BN=32, BK=32, 4 simdgroups = 128 threads).
    // Threadgroup budget: 8*32*2 + 32*32*2 + 8*32*4 = 3,584 B (well within 32 KiB).
    using NaxSpec = hix2_metal::KirMetalNaxTileSpec<
        8, 32, 32, 4, half, half, float, false, true, true, 1, 0, true>;
    threadgroup float s_x_blk[kExlr8GemmTileM * HIX2_EXLR8_BLOCK_ELEMS];
    threadgroup half tg_a[8 * 32];
    threadgroup half tg_b[32 * 32];
    threadgroup float tg_c[8 * 32];

    const uint32_t m_base = tgpig.y * kExlr8GemmTileM;
    const uint32_t r_base = tgpig.x * 32u;

    typename NaxSpec::op_type mm_op;
    auto cT = mm_op.get_destination_cooperative_tensor<
        typename NaxSpec::tg_tensor_a,
        typename NaxSpec::tg_tensor_b,
        float>();
    NaxSpec::zero_coop_tensor(cT);

    for (uint32_t kb = 0u; kb < d.k_cols; kb += HIX2_EXLR8_BLOCK_ELEMS) {
        const uint32_t chunk_len = min(HIX2_EXLR8_BLOCK_ELEMS, d.k_cols - kb);
        for (uint32_t idx = tid; idx < kExlr8GemmTileM * HIX2_EXLR8_BLOCK_ELEMS; idx += kExlr8GemmThreads) {
            const uint32_t tm = idx >> 7;
            const uint32_t tc = idx & 127u;
            const uint32_t gm = m_base + tm;
            float xv = 0.0f;
            if (gm < args.m_tokens && tc < chunk_len) {
                xv = exlr8_load_f16_or_f32(args.x_va, static_cast<uint64_t>(gm) * x_stride + kb + tc, x_f32);
            }
            s_x_blk[tm * HIX2_EXLR8_BLOCK_ELEMS + tc] = xv;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        if (apply_fwht && chunk_len == HIX2_EXLR8_BLOCK_ELEMS) {
            for (uint32_t ri = 0u; ri < 2u; ++ri) {
                const uint32_t tm = wave * 2u + ri;
                if (m_base + tm < args.m_tokens) {
                    const uint32_t base_off = tm * HIX2_EXLR8_BLOCK_ELEMS;
                    float v0 = s_x_blk[base_off + lane];
                    float v1 = s_x_blk[base_off + lane + 32u];
                    float v2 = s_x_blk[base_off + lane + 64u];
                    float v3 = s_x_blk[base_off + lane + 96u];
                    exlr8_fwht128_simd32(v0, v1, v2, v3, lane);
                    s_x_blk[base_off + lane] = v0;
                    s_x_blk[base_off + lane + 32u] = v1;
                    s_x_blk[base_off + lane + 64u] = v2;
                    s_x_blk[base_off + lane + 96u] = v3;
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }

        for (uint32_t ksub = 0u; ksub < chunk_len; ksub += 32u) {
            const uint32_t sub_len = min(32u, chunk_len - ksub);
            for (uint32_t idx = tid; idx < 8u * 32u; idx += kExlr8GemmThreads) {
                const uint32_t tm = idx >> 5;
                const uint32_t tk = idx & 31u;
                tg_a[idx] = (tk < sub_len) ? half(s_x_blk[tm * HIX2_EXLR8_BLOCK_ELEMS + ksub + tk]) : half(0.0f);
            }
            for (uint32_t idx = tid; idx < 32u * 32u; idx += kExlr8GemmThreads) {
                const uint32_t tn = idx >> 5;
                const uint32_t tk = idx & 31u;
                const uint32_t gr = r_base + tn;
                const uint32_t gc = kb + ksub + tk;
                float w_eff = 0.0f;
                if (gr < d.n_rows && tk < sub_len) {
                    const uint32_t rt = gr >> 4;
                    const uint32_t lr = gr & 15u;
                    const uint32_t kt = gc >> 4;
                    const uint32_t lc = gc & 15u;
                    const uint64_t t_idx = exlr8_tile_index(rt, kt, n_rt, n_kt, d.layout);
                    const float w_cb = exlr8_decode_elem_f32(
                        tiles_base + t_idx * n_words, d.codebook, f16_mode, d.k_x4, exlr8_inv_placement(lr, lc));
                    const float tile_sc = exlr8_load_scale_opt(d.tile_scale_va, static_cast<uint64_t>(rt) * n_kt + kt);
                    w_eff = w_cb * tile_sc * exlr8_load_scale_opt(d.col_scale_va, gc) *
                            exlr8_load_scale_opt(d.row_scale_va, gr) * d.scalar_scale;
                    if (sp_entries != nullptr) {
                        const uint32_t sp_lo = exlr8_sparse_lower_bound(sp_entries, ov.sparse_count, gr);
                        const uint32_t sp_hi = exlr8_sparse_lower_bound(sp_entries, ov.sparse_count, gr + 1u);
                        w_eff = exlr8_apply_sparse_to_weight(sp_entries, sp_lo, sp_hi, sp_replace, ov, gr, gc, w_eff);
                    }
                }
                tg_b[idx] = half(w_eff);
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            NaxSpec::run_tg(mm_op, tg_a, tg_b, cT);
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
    }

    NaxSpec::store_tg(cT, tg_c);
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (has_ov && ov.lora_rank > 0u) {
        // 4 waves iterate over the 32 output rows (8 rows per wave) and 8 tokens.
        for (uint32_t rn = wave; rn < 32u; rn += 4u) {
            const uint32_t gr = r_base + rn;
            if (gr >= d.n_rows) continue;
            for (uint32_t tm = 0u; tm < kExlr8GemmTileM; ++tm) {
                const uint32_t gm = m_base + tm;
                if (gm >= args.m_tokens) continue;
                const float ldelta = exlr8_lora_dot_row_f32(ov, gr, gm, args.x_va, x_stride, x_f32, apply_fwht, lane);
                if (lane == 0u) tg_c[tm * 32u + rn] += ldelta;
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    for (uint32_t idx = tid; idx < 8u * 32u; idx += kExlr8GemmThreads) {
        const uint32_t tm = idx >> 5;
        const uint32_t tn = idx & 31u;
        const uint32_t gm = m_base + tm;
        const uint32_t gr = r_base + tn;
        if (gm < args.m_tokens && gr < d.n_rows) {
            exlr8_store_f16_or_f32(args.out_va, static_cast<uint64_t>(gm) * out_stride + gr, out_f32, tg_c[idx]);
        }
    }
#else
    threadgroup float s_x[kExlr8GemmTileM][HIX2_EXLR8_BLOCK_ELEMS];

    const uint32_t m_base = tgpig.y * kExlr8GemmTileM;
    const uint32_t r = tgpig.x * 4u + wave;
    const bool r_valid = (r < d.n_rows);
    const uint32_t rt = r_valid ? (r >> 4) : 0u;
    const uint32_t lr = r & 15u;
    const float row_scalar = r_valid ? (exlr8_load_scale_opt(d.row_scale_va, r) * d.scalar_scale) : 0.0f;

    uint32_t sp_lo = 0u;
    uint32_t sp_hi = 0u;
    if (r_valid && sp_entries != nullptr) {
        sp_lo = exlr8_sparse_lower_bound(sp_entries, ov.sparse_count, r);
        sp_hi = exlr8_sparse_lower_bound(sp_entries, ov.sparse_count, r + 1u);
    }

    float acc0 = 0.0f, acc1 = 0.0f, acc2 = 0.0f, acc3 = 0.0f;
    float acc4 = 0.0f, acc5 = 0.0f, acc6 = 0.0f, acc7 = 0.0f;

    for (uint32_t kb = 0u; kb < d.k_cols; kb += HIX2_EXLR8_BLOCK_ELEMS) {
        const uint32_t chunk_len = min(HIX2_EXLR8_BLOCK_ELEMS, d.k_cols - kb);
        for (uint32_t idx = tid; idx < kExlr8GemmTileM * HIX2_EXLR8_BLOCK_ELEMS; idx += kExlr8GemmThreads) {
            const uint32_t tm = idx >> 7;
            const uint32_t tc = idx & 127u;
            const uint32_t gm = m_base + tm;
            float xv = 0.0f;
            if (gm < args.m_tokens && tc < chunk_len) {
                xv = exlr8_load_f16_or_f32(args.x_va, static_cast<uint64_t>(gm) * x_stride + kb + tc, x_f32);
            }
            s_x[tm][tc] = xv;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        if (apply_fwht && chunk_len == HIX2_EXLR8_BLOCK_ELEMS) {
            for (uint32_t ri = 0u; ri < 2u; ++ri) {
                const uint32_t tm = wave * 2u + ri;
                if (m_base + tm < args.m_tokens) {
                    float v0 = s_x[tm][lane];
                    float v1 = s_x[tm][lane + 32u];
                    float v2 = s_x[tm][lane + 64u];
                    float v3 = s_x[tm][lane + 96u];
                    exlr8_fwht128_simd32(v0, v1, v2, v3, lane);
                    s_x[tm][lane] = v0;
                    s_x[tm][lane + 32u] = v1;
                    s_x[tm][lane + 64u] = v2;
                    s_x[tm][lane + 96u] = v3;
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }

        if (r_valid) {
            for (uint32_t tc = lane; tc < chunk_len; tc += 32u) {
                const uint32_t c = kb + tc;
                const uint32_t kt = c >> 4;
                const uint32_t lc = c & 15u;
                const uint64_t t_idx = exlr8_tile_index(rt, kt, n_rt, n_kt, d.layout);
                const float w_cb = exlr8_decode_elem_f32(
                    tiles_base + t_idx * n_words, d.codebook, f16_mode, d.k_x4, exlr8_inv_placement(lr, lc));
                const float tile_sc = exlr8_load_scale_opt(d.tile_scale_va, static_cast<uint64_t>(rt) * n_kt + kt);
                float w_eff = w_cb * tile_sc * exlr8_load_scale_opt(d.col_scale_va, c) * row_scalar;
                w_eff = exlr8_apply_sparse_to_weight(sp_entries, sp_lo, sp_hi, sp_replace, ov, r, c, w_eff);

                acc0 = fma(w_eff, s_x[0][tc], acc0);
                acc1 = fma(w_eff, s_x[1][tc], acc1);
                acc2 = fma(w_eff, s_x[2][tc], acc2);
                acc3 = fma(w_eff, s_x[3][tc], acc3);
                acc4 = fma(w_eff, s_x[4][tc], acc4);
                acc5 = fma(w_eff, s_x[5][tc], acc5);
                acc6 = fma(w_eff, s_x[6][tc], acc6);
                acc7 = fma(w_eff, s_x[7][tc], acc7);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    if (!r_valid) return;

    float vals[kExlr8GemmTileM] = {
        simd_sum(acc0), simd_sum(acc1), simd_sum(acc2), simd_sum(acc3),
        simd_sum(acc4), simd_sum(acc5), simd_sum(acc6), simd_sum(acc7),
    };
    for (uint32_t tm = 0u; tm < kExlr8GemmTileM; ++tm) {
        const uint32_t gm = m_base + tm;
        if (gm < args.m_tokens) {
            float out_v = vals[tm];
            if (has_ov && ov.lora_rank > 0u) {
                out_v += exlr8_lora_dot_row_f32(ov, r, gm, args.x_va, x_stride, x_f32, apply_fwht, lane);
            }
            if (lane == 0u) {
                exlr8_store_f16_or_f32(args.out_va, static_cast<uint64_t>(gm) * out_stride + r, out_f32, out_v);
            }
        }
    }
#endif
}

kernel void hix2_exlr8_qheal_apply(
    constant Hix2Exlr8QhealApplyArgs& args [[buffer(0)]],
    uint3 tgpig [[threadgroup_position_in_grid]],
    uint3 tpitg [[thread_position_in_threadgroup]]) {
    if (args.overlay_va == 0ull || args.dst_va == 0ull) return;
    const Hix2Exlr8QhealOverlayDesc ov = *reinterpret_cast<device const Hix2Exlr8QhealOverlayDesc*>(args.overlay_va);
    if (ov.n_rows == 0u || ov.k_cols == 0u) return;

    const uint32_t flags = ov.flags | args.flags;
    const bool out_f32 = (flags & HIX2_EXLR8_FLAG_OUT_F32) != 0u;
    const bool sp_replace = (flags & HIX2_EXLR8_FLAG_QHEAL_REPLACE) != 0u;
    const bool has_sp = (ov.sparse_count > 0u && ov.sparse_va != 0ull);
    const bool has_lora = (ov.lora_rank > 0u && ov.lora_a_va != 0ull && ov.lora_b_va != 0ull);
    device const Hix2Exlr8SparseEntry* sp_entries = reinterpret_cast<device const Hix2Exlr8SparseEntry*>(ov.sparse_va);

    if (args.x_va == 0ull) {
        const uint32_t c = tgpig.x * 256u + tpitg.x;
        const uint32_t r = tgpig.y;
        if (r >= ov.n_rows || c >= ov.k_cols) return;

        const uint32_t dst_stride = (args.dst_stride >= ov.k_cols) ? args.dst_stride : ov.k_cols;
        const uint64_t dst_idx = static_cast<uint64_t>(r) * dst_stride + c;
        float w = exlr8_load_f16_or_f32(args.dst_va, dst_idx, out_f32);

        float lora_delta = has_lora ? exlr8_lora_elem_f32(ov, r, c) : 0.0f;

        if (has_sp) {
            const uint32_t sp_lo = exlr8_sparse_lower_bound(sp_entries, ov.sparse_count, r);
            const uint32_t sp_hi = exlr8_sparse_lower_bound(sp_entries, ov.sparse_count, r + 1u);
            const uint32_t hit = exlr8_sparse_find_col(sp_entries, sp_lo, sp_hi, r, c);
            if (hit != 0xFFFFFFFFu) {
                const float sv = sp_entries[hit].value;
                w = sp_replace ? sv : (w + lora_delta + sv);
            } else {
                w += lora_delta;
            }
        } else {
            w += lora_delta;
        }
        exlr8_store_f16_or_f32(args.dst_va, dst_idx, out_f32, w);
        return;
    }

    if (sp_replace) return;
    const uint32_t wave = tpitg.x >> 5;
    const uint32_t lane = tpitg.x & 31u;
    const uint32_t r = tgpig.x * 4u + wave;
    const uint32_t m = tgpig.y;
    if (r >= ov.n_rows || m >= args.m_tokens) return;

    const bool x_f32 = (flags & HIX2_EXLR8_FLAG_X_F32) != 0u;
    const bool apply_fwht = (flags & HIX2_EXLR8_FLAG_APPLY_FWHT_IN) != 0u;
    const uint32_t x_stride = (args.x_stride >= ov.k_cols) ? args.x_stride : ov.k_cols;
    const uint32_t dst_stride = (args.dst_stride >= ov.n_rows) ? args.dst_stride : ov.n_rows;
    const uint64_t x_row_off = static_cast<uint64_t>(m) * x_stride;

    float delta = 0.0f;
    if (has_sp) {
        const uint32_t sp_lo = exlr8_sparse_lower_bound(sp_entries, ov.sparse_count, r);
        const uint32_t sp_hi = exlr8_sparse_lower_bound(sp_entries, ov.sparse_count, r + 1u);
        float sp_acc = 0.0f;
        if (apply_fwht) {
            uint32_t p = sp_lo;
            while (p < sp_hi) {
                const uint32_t col = sp_entries[p].col;
                const uint32_t kb = col & ~127u;
                if (kb + 128u <= ov.k_cols) {
                    float x0 = exlr8_load_f16_or_f32(args.x_va, x_row_off + kb + lane, x_f32);
                    float x1 = exlr8_load_f16_or_f32(args.x_va, x_row_off + kb + lane + 32u, x_f32);
                    float x2 = exlr8_load_f16_or_f32(args.x_va, x_row_off + kb + lane + 64u, x_f32);
                    float x3 = exlr8_load_f16_or_f32(args.x_va, x_row_off + kb + lane + 96u, x_f32);
                    exlr8_fwht128_simd32(x0, x1, x2, x3, lane);
                    while (p < sp_hi && (sp_entries[p].col & ~127u) == kb) {
                        const uint32_t tc = sp_entries[p].col & 127u;
                        const uint32_t q = tc >> 5;
                        const uint32_t match_lane = tc & 31u;
                        const float cand = (q == 0u) ? x0 : ((q == 1u) ? x1 : ((q == 2u) ? x2 : x3));
                        if (lane == match_lane) {
                            sp_acc = fma(sp_entries[p].value, cand, sp_acc);
                        }
                        ++p;
                    }
                } else {
                    if (lane == 0u) {
                        sp_acc = fma(
                            sp_entries[p].value,
                            exlr8_load_f16_or_f32(args.x_va, x_row_off + col, x_f32),
                            sp_acc);
                    }
                    ++p;
                }
            }
        } else {
            for (uint32_t p = sp_lo + lane; p < sp_hi; p += 32u) {
                const Hix2Exlr8SparseEntry e = sp_entries[p];
                sp_acc = fma(e.value, exlr8_load_f16_or_f32(args.x_va, x_row_off + e.col, x_f32), sp_acc);
            }
        }
        delta += simd_sum(sp_acc);
    }

    if (has_lora) {
        delta += exlr8_lora_dot_row_f32(ov, r, m, args.x_va, x_stride, x_f32, apply_fwht, lane);
    }

    if (lane == 0u) {
        const uint64_t dst_idx = static_cast<uint64_t>(m) * dst_stride + r;
        const float prev = exlr8_load_f16_or_f32(args.dst_va, dst_idx, out_f32);
        exlr8_store_f16_or_f32(args.dst_va, dst_idx, out_f32, prev + delta);
    }
}
