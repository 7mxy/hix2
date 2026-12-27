// HIX2-KIR-METAL: HI2 v6.0 / v6.1 / v6.2 Wave32 Decoder Primitives (all 33 codebooks)
#pragma once

#include "../common/hix2_metal_common.h"

struct Hix2V6CodeMeta {
    int n_words;
    int ks_c;
    int f_bits;
    int fam;
    int delta;
    int cb_idx;
};

#define HIX2_V6_META(nw, ks, fb, fam, dl, cbi) \
    (static_cast<uint32_t>(nw) | (static_cast<uint32_t>(ks) << 8) | \
     (static_cast<uint32_t>(fb) << 12) | (static_cast<uint32_t>(fam) << 15) | \
     (static_cast<uint32_t>(dl) << 18) | (static_cast<uint32_t>(cbi) << 23))

constant uint32_t kHix2V6CodeMetaPacked[39] = {
    HIX2_V6_META(12, 6, 0, 0, 0, 0),
    HIX2_V6_META(16, 8, 0, 0, 0, 0),
    HIX2_V6_META(20, 10, 0, 0, 0, 0),
    HIX2_V6_META(20, 6, 1, 0, 4, 0),
    HIX2_V6_META(20, 6, 1, 0, 6, 0),
    HIX2_V6_META(22, 7, 1, 0, 4, 0),
    HIX2_V6_META(24, 8, 1, 0, 3, 0),
    HIX2_V6_META(24, 8, 1, 0, 6, 0),
    HIX2_V6_META(24, 12, 0, 0, 0, 0),
    HIX2_V6_META(32, 8, 2, 0, 2, 0),
    HIX2_V6_META(34, 9, 2, 0, 2, 0),
    HIX2_V6_META(28, 6, 2, 1, 3, 0),
    HIX2_V6_META(28, 6, 2, 1, 4, 0),
    HIX2_V6_META(32, 8, 2, 2, 4, 0),
    HIX2_V6_META(16, 8, 0, 3, 0, 0),
    HIX2_V6_META(22, 7, 1, 3, 16, 0),
    HIX2_V6_META(24, 8, 1, 3, 20, 0),
    HIX2_V6_META(26, 9, 1, 3, 16, 0),
    HIX2_V6_META(30, 7, 2, 3, 10, 0),
    HIX2_V6_META(24, 8, 1, 4, 20, 0),
    HIX2_V6_META(26, 9, 1, 4, 16, 0),
    HIX2_V6_META(34, 9, 2, 4, 10, 0),
    HIX2_V6_META(48, 0, 0, 5, 0, 0),
    HIX2_V6_META(64, 0, 0, 6, 0, 0),
    HIX2_V6_META(40, 8, 3, 3, 6, 0),
    HIX2_V6_META(40, 8, 3, 4, 8, 0),
    HIX2_V6_META(42, 9, 3, 3, 6, 1),
    HIX2_V6_META(42, 9, 3, 4, 8, 0),
    HIX2_V6_META(48, 8, 4, 3, 3, 0),
    HIX2_V6_META(48, 8, 4, 4, 4, 0),
    HIX2_V6_META(56, 8, 5, 3, 2, 2),
    HIX2_V6_META(56, 8, 5, 4, 2, 0),
    HIX2_V6_META(56, 0, 0, 7, 0, 0),
    HIX2_V6_META(18, 9, 0, 0, 0, 0),
    HIX2_V6_META(36, 10, 2, 0, 2, 0),
    HIX2_V6_META(38, 11, 2, 0, 2, 0),
    HIX2_V6_META(44, 10, 3, 4, 8, 0),
    HIX2_V6_META(46, 11, 3, 4, 8, 0),
    HIX2_V6_META(28, 10, 1, 3, 12, 0),
};
#undef HIX2_V6_META

#include "../common/hix2_metal_u24_k0.h"

constant uint32_t kHix2V6U24K0[4] = HIX2_U24_K0_INIT;
constant uint32_t kHix2V6U24K1[4] = HIX2_U24_K1_INIT;

constant uint32_t kHix2V6P3Lut[12] = {
    0x3D362C1Au, 0x66544A43u, 0x3F3B352Bu, 0x554B4541u,
    0x3C342710u, 0x70594C44u, 0x3F3A3226u, 0x5A4E4641u,
    0x3C312207u, 0x795E4F44u, 0x3E383020u, 0x60504842u,
};

constant uint32_t kHix2V6Cid18Lut[4] = {
    0x2E271D0Bu, 0x57453B34u, 0x302C261Cu, 0x463C3632u,
};

constant uint32_t kHix2V6Cid20Lut[8] = {
    0x2922180Au, 0x3E39342Fu, 0x514C4742u, 0x76685E57u,
    0x26221E16u, 0x2F2D2B29u, 0x37353331u, 0x4A423E3Au,
};

static inline Hix2V6CodeMeta hix2_v6_code_meta(int cid) {
    const uint32_t p = (cid >= 0 && cid < 39) ? kHix2V6CodeMetaPacked[cid] : 0x00030040u;
    return {
        static_cast<int>(p & 0xFFu),
        static_cast<int>((p >> 8) & 0xFu),
        static_cast<int>((p >> 12) & 0x7u),
        static_cast<int>((p >> 15) & 0x7u),
        static_cast<int>((p >> 18) & 0x1Fu),
        static_cast<int>((p >> 23) & 0x3u),
    };
}

static inline uint32_t hix2_v6_umul24(uint32_t x, uint32_t k) {
    return mul24(x & 0xFFFFFFu, k & 0xFFFFFFu);
}

static inline uint32_t hix2_v6_swar_sub_bias_lt128(uint32_t u, uint32_t bias) {
    return (u + (0x80808080u - bias)) ^ 0x80808080u;
}

static inline int hix2_v6_clamp_i8(int v) {
    return (v < -127) ? -127 : ((v > 127) ? 127 : v);
}

constant uint8_t kHix2V6P3A_u8[8] = { 26u, 44u, 54u, 61u, 67u, 74u, 84u, 102u };
constant uint8_t kHix2V6P3B_u8[8] = { 43u, 53u, 59u, 63u, 65u, 69u, 75u, 85u };

// Pre-added 8x8 constant-cache LUTs for p3sum & cid18: index = (a >> 1) & 0x77777777u.
#define HIX2_LUT_B(w, i) uint8_t(((w) >> ((i) * 8)) & 0xFFu)
#define HIX2_SUM128_ROW(w0, w1, b0, b1, ia) \
    uint8_t(HIX2_LUT_B((ia) < 4 ? (w0) : (w1), (ia) & 3) + HIX2_LUT_B(b0, 0)), \
    uint8_t(HIX2_LUT_B((ia) < 4 ? (w0) : (w1), (ia) & 3) + HIX2_LUT_B(b0, 1)), \
    uint8_t(HIX2_LUT_B((ia) < 4 ? (w0) : (w1), (ia) & 3) + HIX2_LUT_B(b0, 2)), \
    uint8_t(HIX2_LUT_B((ia) < 4 ? (w0) : (w1), (ia) & 3) + HIX2_LUT_B(b0, 3)), \
    uint8_t(HIX2_LUT_B((ia) < 4 ? (w0) : (w1), (ia) & 3) + HIX2_LUT_B(b1, 0)), \
    uint8_t(HIX2_LUT_B((ia) < 4 ? (w0) : (w1), (ia) & 3) + HIX2_LUT_B(b1, 1)), \
    uint8_t(HIX2_LUT_B((ia) < 4 ? (w0) : (w1), (ia) & 3) + HIX2_LUT_B(b1, 2)), \
    uint8_t(HIX2_LUT_B((ia) < 4 ? (w0) : (w1), (ia) & 3) + HIX2_LUT_B(b1, 3)), \
    0u, 0u, 0u, 0u, 0u, 0u, 0u, 0u

constant uint8_t kHix2V6P3Sum128[128] = {
    HIX2_SUM128_ROW(0x3D362C1Au, 0x66544A43u, 0x3F3B352Bu, 0x554B4541u, 0),
    HIX2_SUM128_ROW(0x3D362C1Au, 0x66544A43u, 0x3F3B352Bu, 0x554B4541u, 1),
    HIX2_SUM128_ROW(0x3D362C1Au, 0x66544A43u, 0x3F3B352Bu, 0x554B4541u, 2),
    HIX2_SUM128_ROW(0x3D362C1Au, 0x66544A43u, 0x3F3B352Bu, 0x554B4541u, 3),
    HIX2_SUM128_ROW(0x3D362C1Au, 0x66544A43u, 0x3F3B352Bu, 0x554B4541u, 4),
    HIX2_SUM128_ROW(0x3D362C1Au, 0x66544A43u, 0x3F3B352Bu, 0x554B4541u, 5),
    HIX2_SUM128_ROW(0x3D362C1Au, 0x66544A43u, 0x3F3B352Bu, 0x554B4541u, 6),
    HIX2_SUM128_ROW(0x3D362C1Au, 0x66544A43u, 0x3F3B352Bu, 0x554B4541u, 7)
};

constant uint8_t kHix2V6Cid18Sum128[128] = {
    HIX2_SUM128_ROW(0x2E271D0Bu, 0x57453B34u, 0x302C261Cu, 0x463C3632u, 0),
    HIX2_SUM128_ROW(0x2E271D0Bu, 0x57453B34u, 0x302C261Cu, 0x463C3632u, 1),
    HIX2_SUM128_ROW(0x2E271D0Bu, 0x57453B34u, 0x302C261Cu, 0x463C3632u, 2),
    HIX2_SUM128_ROW(0x2E271D0Bu, 0x57453B34u, 0x302C261Cu, 0x463C3632u, 3),
    HIX2_SUM128_ROW(0x2E271D0Bu, 0x57453B34u, 0x302C261Cu, 0x463C3632u, 4),
    HIX2_SUM128_ROW(0x2E271D0Bu, 0x57453B34u, 0x302C261Cu, 0x463C3632u, 5),
    HIX2_SUM128_ROW(0x2E271D0Bu, 0x57453B34u, 0x302C261Cu, 0x463C3632u, 6),
    HIX2_SUM128_ROW(0x2E271D0Bu, 0x57453B34u, 0x302C261Cu, 0x463C3632u, 7)
};
#undef HIX2_SUM128_ROW
#undef HIX2_LUT_B

static inline uint32_t hix2_v6_decode_p3_f1_k(uint32_t x_win, uint32_t fw1, uint32_t k, uint32_t delta) {
    const uint32_t a = hix2_v6_umul24(x_win, k);
    const uint32_t vsum = hix2_metal_lut_u8x4(kHix2V6P3Sum128, (a >> 1) & 0x77777777u);
    const uint32_t sub_tot = (128u + delta) * 0x01010101u;
    const uint32_t hi_t = vsum + fw1 * (2u * delta);
    return ((hi_t + 0x80808080u) - sub_tot) ^ 0x80808080u;
}

static inline uint32_t hix2_v6_decode_tri_f0_k(uint32_t x_win, uint32_t k) {
    const uint32_t a = hix2_v6_umul24(x_win, k);
    const uint32_t hi = (a >> 4) & 0x0F0F0F0Fu;
    const uint32_t lo = a & 0x0F0F0F0Fu;
    return ((hi + 0x80808080u) - lo) ^ 0x80808080u;
}

static inline uint32_t hix2_v6_decode_tri_f1_k(uint32_t x_win, uint32_t fw1, uint32_t k, uint32_t delta) {
    const uint32_t a = hix2_v6_umul24(x_win, k);
    const uint32_t hi = (a >> 4) & 0x0F0F0F0Fu;
    const uint32_t lo = a & 0x0F0F0F0Fu;
    const uint32_t bias_c = 0x80808080u - delta * 0x01010101u;
    const uint32_t hi_t = hi + fw1 * (2u * delta);
    return ((hi_t + bias_c) - lo) ^ 0x80808080u;
}

static inline uint32_t hix2_v6_shfl_u32(uint32_t v, uint32_t src_lane) {
    return simd_shuffle(v, static_cast<ushort>(src_lane & 31u));
}

static inline uint32_t hix2_v6_shfl_w64(uint32_t w_lo, uint32_t w_hi, uint32_t idx) {
    const uint32_t a = hix2_v6_shfl_u32(w_lo, idx);
    const uint32_t b = hix2_v6_shfl_u32(w_hi, idx);
    return (idx < 32u) ? a : b;
}

static inline uint32_t hix2_v6_decode_cid9_k(uint32_t x_win, uint32_t fw4, uint32_t k) {
    const uint32_t a = hix2_v6_umul24(x_win, k);
    const uint32_t hi = (a >> 4) & 0x0F0F0F0Fu;
    const uint32_t lo = a & 0x0F0F0F0Fu;
    return ((hi + fw4 + 0x7A7A7A7Au) - lo) ^ 0x80808080u;
}

static inline uint32_t hix2_v6_decode_cid18_k_luts_fw4(
    uint32_t x_win, uint32_t fw4, uint32_t k, uint32_t a1, uint32_t b1) {
    const uint32_t a = hix2_v6_umul24(x_win, k);
    const uint32_t vsum = (a1 == kHix2V6Cid18Lut[1] && b1 == kHix2V6Cid18Lut[3])
        ? hix2_metal_lut_u8x4(kHix2V6Cid18Sum128, (a >> 1) & 0x77777777u)
        : (hix2_metal_v_perm_lut(a1, kHix2V6Cid18Lut[0], (a >> 5) & 0x07070707u) +
           hix2_metal_v_perm_lut(b1, kHix2V6Cid18Lut[2], (a >> 1) & 0x07070707u));
    const uint32_t fw20 = (fw4 << 2) + fw4;
    return (fw20 + vsum) ^ 0x80808080u;
}

static inline void hix2_v6_decode_p4sum_luts_raw(
    uint32_t x_win, uint32_t k,
    uint32_t l1, uint32_t l3, uint32_t l5, uint32_t l7,
    thread uint32_t& va_out, thread uint32_t& vb_out) {
    const uint32_t a = hix2_v6_umul24(x_win, k);
    const uint32_t ia = (a >> 4) & 0x07070707u;
    const uint32_t ib = a & 0x07070707u;
    const uint32_t va_lo = hix2_metal_v_perm_lut(l1, kHix2V6Cid20Lut[0], ia);
    const uint32_t va_hi = hix2_metal_v_perm_lut(l3, kHix2V6Cid20Lut[2], ia);
    const uint32_t msa = a & 0x80808080u;
    const uint32_t ma = msa - (msa >> 7);
    va_out = (va_hi & ma) | (va_lo & ~ma);
    const uint32_t vb_lo = hix2_metal_v_perm_lut(l5, kHix2V6Cid20Lut[4], ib);
    const uint32_t vb_hi = hix2_metal_v_perm_lut(l7, kHix2V6Cid20Lut[6], ib);
    const uint32_t msb = (a << 4) & 0x80808080u;
    const uint32_t mb = msb - (msb >> 7);
    vb_out = (vb_hi & mb) | (vb_lo & ~mb);
}

static inline uint32_t hix2_v6_decode_cid20_k_luts_fw5(
    uint32_t x_win, uint32_t fw5, uint32_t k,
    uint32_t l1, uint32_t l3, uint32_t l5, uint32_t l7) {
    uint32_t va = 0u, vb = 0u;
    hix2_v6_decode_p4sum_luts_raw(x_win, k, l1, l3, l5, l7, va, vb);
    return (va + vb + fw5) ^ 0x80808080u;
}

static inline uint32_t hix2_v6_decode_p4sum_f3_k_luts(
    uint32_t x_win, uint32_t fw, uint32_t k,
    uint32_t l1, uint32_t l3, uint32_t l5, uint32_t l7) {
    uint32_t va = 0u, vb = 0u;
    hix2_v6_decode_p4sum_luts_raw(x_win, k, l1, l3, l5, l7, va, vb);
    return ((va + vb + (fw << 3)) - 0x10101010u) ^ 0x80808080u;
}

static inline uint32_t hix2_v6_decode_u24_step_generic(
    Hix2V6CodeMeta meta,
    uint32_t x_win,
    uint32_t fw,
    int phase,
    bool has_cb3,
    uint32_t cb3_a0, uint32_t cb3_a1, uint32_t cb3_b0, uint32_t cb3_b1) {
    const uint32_t a = hix2_v6_umul24(x_win, kHix2V6U24K0[phase]);
    if (meta.fam == 0) {
        const uint32_t hi = (a >> 4) & 0x0F0F0F0Fu;
        const uint32_t lo = a & 0x0F0F0F0Fu;
        const uint32_t sym = (1u << static_cast<uint32_t>(meta.f_bits)) - 1u;
        const uint32_t bias_c = 0x80808080u - (static_cast<uint32_t>(meta.delta) * sym) * 0x01010101u;
        const uint32_t hi_t = hi + fw * (2u * static_cast<uint32_t>(meta.delta));
        return ((hi_t + bias_c) - lo) ^ 0x80808080u;
    }
    if (meta.fam == 1) {
        const uint32_t b = hix2_v6_umul24(x_win, kHix2V6U24K1[phase]);
        const uint32_t pos = (a & 0x0F0F0F0Fu) + ((a >> 4) & 0x0F0F0F0Fu);
        const uint32_t neg = (b & 0x0F0F0F0Fu) + ((b >> 4) & 0x0F0F0F0Fu);
        const uint32_t sym = (1u << static_cast<uint32_t>(meta.f_bits)) - 1u;
        const uint32_t bias_c = 0x80808080u - (static_cast<uint32_t>(meta.delta) * sym) * 0x01010101u;
        const uint32_t hi_t = pos + fw * (2u * static_cast<uint32_t>(meta.delta));
        return ((hi_t + bias_c) - neg) ^ 0x80808080u;
    }
    if (meta.fam == 2) {
        const uint32_t c = (a & 0x0F0F0F0Fu) + ((a >> 4) & 0x0F0F0F0Fu);
        return hix2_v6_swar_sub_bias_lt128(c + (fw << 2), 0x15151515u);
    }

    uint32_t va_pk = 0u, vb_pk = 0u;
    int bias_sub = 0;
    if (meta.fam == 3) {
        const uint32_t ia = (a >> 5) & 0x07070707u;
        const uint32_t ib = (a >> 1) & 0x07070707u;
        if (has_cb3) {
            va_pk = hix2_metal_v_perm_lut(cb3_a1 ^ 0x80808080u, cb3_a0 ^ 0x80808080u, ia);
            vb_pk = hix2_metal_v_perm_lut(cb3_b1 ^ 0x80808080u, cb3_b0 ^ 0x80808080u, ib);
            bias_sub = 256;
        } else {
            const int p3_base = (meta.cb_idx == 1) ? 4 : ((meta.cb_idx == 2) ? 8 : 0);
            va_pk = hix2_metal_v_perm_lut(kHix2V6P3Lut[p3_base + 1], kHix2V6P3Lut[p3_base + 0], ia);
            vb_pk = hix2_metal_v_perm_lut(kHix2V6P3Lut[p3_base + 3], kHix2V6P3Lut[p3_base + 2], ib);
            bias_sub = 128;
        }
    } else {
        const uint32_t ia = (a >> 4) & 0x07070707u;
        const uint32_t ib = a & 0x07070707u;
        const uint32_t va_lo = hix2_metal_v_perm_lut(kHix2V6Cid20Lut[1], kHix2V6Cid20Lut[0], ia);
        const uint32_t va_hi = hix2_metal_v_perm_lut(kHix2V6Cid20Lut[3], kHix2V6Cid20Lut[2], ia);
        const uint32_t ma = (0x80808080u - ((a >> 7) & 0x01010101u)) ^ 0x80808080u;
        va_pk = (va_hi & ma) | (va_lo & ~ma);
        const uint32_t vb_lo = hix2_metal_v_perm_lut(kHix2V6Cid20Lut[5], kHix2V6Cid20Lut[4], ib);
        const uint32_t vb_hi = hix2_metal_v_perm_lut(kHix2V6Cid20Lut[7], kHix2V6Cid20Lut[6], ib);
        const uint32_t mb = (0x80808080u - ((a >> 3) & 0x01010101u)) ^ 0x80808080u;
        vb_pk = (vb_hi & mb) | (vb_lo & ~mb);
        bias_sub = 112;
    }

    uint32_t out = 0u;
    const int fb = meta.f_bits;
    const int sym = (1 << fb) - 1;
    if (fb == 1 && !has_cb3 && meta.fam >= 3) {
        const uint32_t bias_c = (meta.fam == 3) ? 128u : 112u;
        const uint32_t sub_tot = (bias_c + static_cast<uint32_t>(meta.delta)) * 0x01010101u;
        const uint32_t hi_t = va_pk + vb_pk + fw * (2u * static_cast<uint32_t>(meta.delta));
        return ((hi_t + 0x80808080u) - sub_tot) ^ 0x80808080u;
    }
    const int bias_asym = (fb >= 3) ? (1 << (fb - 1)) : 0;
    #pragma unroll
    for (int lane = 0; lane < 4; ++lane) {
        const int sh = 8 * lane;
        const int a_val = static_cast<int>((va_pk >> sh) & 0xFFu);
        const int b_val = static_cast<int>((vb_pk >> sh) & 0xFFu);
        int val = a_val + b_val - bias_sub;
        const int f_lane = static_cast<int>((fw >> sh) & 0xFFu);
        if (fb >= 3) {
            val += meta.delta * (f_lane - bias_asym);
        } else if (fb > 0) {
            val += meta.delta * (2 * f_lane - sym);
        }
        const uint8_t b = static_cast<uint8_t>(static_cast<int8_t>(hix2_v6_clamp_i8(val)));
        out |= static_cast<uint32_t>(b) << sh;
    }
    return out;
}

static inline void hix2_v6_extract_ksc8_pair(
    uint32_t w_lo, uint32_t ln, thread uint32_t& x0, thread uint32_t& x1) {
    const uint32_t r = ln >> 1;
    const uint32_t h = ln & 1u;
    const uint32_t cur = hix2_v6_shfl_u32(w_lo, r);
    const uint32_t prev = hix2_v6_shfl_u32(w_lo, (r == 0u) ? 15u : (r - 1u));
    x0 = h ? (cur >> 8) : static_cast<uint32_t>(((static_cast<uint64_t>(prev) << 32) | cur) >> 24);
    x1 = h ? cur : static_cast<uint32_t>(((static_cast<uint64_t>(prev) << 32) | cur) >> 16);
}

static inline void hix2_v6_extract_ksc9_pair(
    uint32_t w_lo, uint32_t ln, thread uint32_t& x0, thread uint32_t& x1) {
    int s0 = static_cast<int>(2u * ln + 1u) * 9 - 24;
    if (s0 < 0) s0 += 576;
    const uint32_t wi0 = static_cast<uint32_t>(s0 >> 5);
    const uint32_t sb0 = static_cast<uint32_t>(s0 & 31);
    const uint32_t wi1 = (wi0 + 1u < 18u) ? (wi0 + 1u) : 0u;
    const uint32_t wa = hix2_v6_shfl_u32(w_lo, wi0);
    const uint32_t wb = hix2_v6_shfl_u32(w_lo, wi1);
    x1 = hix2_metal_alignbit(wa, wb, 31u - sb0) & 0xFFFFFFu;
    x0 = ((sb0 < 9u) ? (wa >> (8u - sb0)) : hix2_metal_alignbit(wa, wb, 40u - sb0)) & 0xFFFFFFu;
}

static inline void hix2_v6_extract_ksc10_pair(
    uint32_t w_lo, uint32_t ln, thread uint32_t& x0, thread uint32_t& x1) {
    int s0 = static_cast<int>(2u * ln + 1u) * 10 - 24;
    if (s0 < 0) s0 += 640;
    const uint32_t wi0 = static_cast<uint32_t>(s0 >> 5);
    const uint32_t sb0 = static_cast<uint32_t>(s0 & 31);
    const uint32_t wi1 = (wi0 + 1u < 20u) ? (wi0 + 1u) : 0u;
    const uint32_t wa = hix2_v6_shfl_u32(w_lo, wi0);
    const uint32_t wb = hix2_v6_shfl_u32(w_lo, wi1);
    const uint64_t pair = (static_cast<uint64_t>(wa) << 32) | static_cast<uint64_t>(wb);
    x0 = static_cast<uint32_t>(pair >> (40u - sb0)) & 0xFFFFFFu;
    x1 = static_cast<uint32_t>(pair >> (30u - sb0)) & 0xFFFFFFu;
}

static inline void hix2_v6_extract_ksc7_pair(
    uint32_t w_lo, uint32_t ln, thread uint32_t& x0, thread uint32_t& x1) {
    int s0 = static_cast<int>(2u * ln + 1u) * 7 - 24;
    if (s0 < 0) s0 += 448;
    const uint32_t wi0 = static_cast<uint32_t>(s0 >> 5);
    const uint32_t sb0 = static_cast<uint32_t>(s0 & 31);
    const uint32_t wi1 = (wi0 + 1u < 14u) ? (wi0 + 1u) : 0u;
    const uint32_t wa = hix2_v6_shfl_u32(w_lo, wi0);
    const uint32_t wb = hix2_v6_shfl_u32(w_lo, wi1);
    const uint32_t w31 = (sb0 >= 2u)
        ? hix2_metal_alignbit(wa, wb, 33u - sb0)
        : ((sb0 == 1u) ? wa : (wa >> 1));
    x0 = (w31 >> 7) & 0xFFFFFFu;
    x1 = w31 & 0xFFFFFFu;
}

static inline void hix2_v6_init_p3_lds(uint32_t tid, threadgroup uint8_t* s_p3) {
    if (tid < 128u) {
        const uint32_t ia = (tid >> 4) & 7u;
        const uint32_t ib = tid & 7u;
        s_p3[tid] = static_cast<uint8_t>(kHix2V6P3A_u8[ia] + kHix2V6P3B_u8[ib]);
    }
}

static inline uint32_t hix2_v6_decode_p3_f1_k_lds(
    uint32_t x_win,
    uint32_t fw1,
    uint32_t k,
    uint32_t delta,
    threadgroup const uint8_t* s_p3) {
    const uint32_t a = hix2_v6_umul24(x_win, k);
    const uint32_t idx = (a >> 1) & 0x77777777u;
    const uint32_t vsum =
        static_cast<uint32_t>(s_p3[idx & 0x77u]) |
        (static_cast<uint32_t>(s_p3[(idx >> 8) & 0x77u]) << 8) |
        (static_cast<uint32_t>(s_p3[(idx >> 16) & 0x77u]) << 16) |
        (static_cast<uint32_t>(s_p3[(idx >> 24) & 0x77u]) << 24);
    return ((vsum + fw1 * (2u * delta)) - delta * 0x01010101u) ^ 0x80808080u;
}

static inline void hix2_v6_decode_tile_dsv41_w32(
    device const Hix2Hi2V6Desc* desc,
    device const uint32_t* tile_ptr,
    uint64_t stride,
    int cid,
    uint32_t ln,
    thread uint32_t& q0_out,
    thread uint32_t& q1_out) {
    if (cid == 23) {
        q0_out = tile_ptr[uint64_t(2u * ln) * stride];
        q1_out = tile_ptr[uint64_t(2u * ln + 1u) * stride];
        return;
    }
    const Hix2V6CodeMeta meta = hix2_v6_code_meta(cid);
    const uint32_t w_lo = (ln < static_cast<uint32_t>(meta.n_words)) ? tile_ptr[uint64_t(ln) * stride] : 0u;
    const uint32_t ks = static_cast<uint32_t>(meta.ks_c);
    const int wc = (64 * meta.ks_c + 31) >> 5;
    int s0 = static_cast<int>((2u * ln + 1u) * ks) - 24;
    if (s0 < 0) s0 += 64 * meta.ks_c;
    const uint32_t wi0 = static_cast<uint32_t>(s0 >> 5);
    const uint32_t sb0 = static_cast<uint32_t>(s0 & 31);
    const uint32_t wi1 = (wi0 + 1u < static_cast<uint32_t>(wc)) ? (wi0 + 1u) : 0u;
    const uint32_t wa = hix2_v6_shfl_u32(w_lo, wi0);
    const uint32_t wb = hix2_v6_shfl_u32(w_lo, wi1);
    const uint32_t sh0 = 40u - sb0;
    const uint32_t sh1 = sh0 - ks;
    const uint32_t x0 = ((sh0 >= 32u) ? (wa >> (sh0 - 32u)) : hix2_metal_alignbit(wa, wb, sh0)) & 0xFFFFFFu;
    const uint32_t x1 = ((sh1 >= 32u) ? (wa >> (sh1 - 32u)) : hix2_metal_alignbit(wa, wb, sh1)) & 0xFFFFFFu;
    uint32_t fw0 = 0u, fw1 = 0u;
    if (meta.f_bits != 0) {
        const uint32_t f_raw = hix2_v6_shfl_u32(w_lo, static_cast<uint32_t>(wc) + (ln >> 2));
        const uint32_t fsb = (ln & 3u) * 2u;
        fw0 = (f_raw >> fsb) & 0x01010101u;
        fw1 = (f_raw >> (fsb + 1u)) & 0x01010101u;
    }
    const uint32_t h = ln & 1u;
    const uint32_t k0 = kHix2V6U24K0[h ? 2u : 0u];
    const uint32_t k1 = kHix2V6U24K0[h ? 3u : 1u];
    const uint32_t dl = static_cast<uint32_t>(meta.delta);
    if (meta.fam == 3) {
        q0_out = hix2_v6_decode_p3_f1_k(x0, fw0, k0, dl);
        q1_out = hix2_v6_decode_p3_f1_k(x1, fw1, k1, dl);
    } else {
        q0_out = hix2_v6_decode_tri_f1_k(x0, fw0, k0, dl);
        q1_out = hix2_v6_decode_tri_f1_k(x1, fw1, k1, dl);
    }
}

static inline void hix2_v6_decode_tile_dsv41_w32_lds(
    device const uint32_t* tile_ptr,
    uint64_t stride,
    int cid,
    uint32_t ln,
    threadgroup const uint8_t* s_p3,
    thread uint32_t& q0_out,
    thread uint32_t& q1_out) {
    if (cid == 23) {
        q0_out = tile_ptr[uint64_t(2u * ln) * stride];
        q1_out = tile_ptr[uint64_t(2u * ln + 1u) * stride];
        return;
    }
    const Hix2V6CodeMeta meta = hix2_v6_code_meta(cid);
    const uint32_t w_lo = (ln < static_cast<uint32_t>(meta.n_words)) ? tile_ptr[uint64_t(ln) * stride] : 0u;
    const uint32_t ks = static_cast<uint32_t>(meta.ks_c);
    const int wc = (64 * meta.ks_c + 31) >> 5;
    int s0 = static_cast<int>((2u * ln + 1u) * ks) - 24;
    if (s0 < 0) s0 += 64 * meta.ks_c;
    const uint32_t wi0 = static_cast<uint32_t>(s0 >> 5);
    const uint32_t sb0 = static_cast<uint32_t>(s0 & 31);
    const uint32_t wi1 = (wi0 + 1u < static_cast<uint32_t>(wc)) ? (wi0 + 1u) : 0u;
    const uint32_t wa = hix2_v6_shfl_u32(w_lo, wi0);
    const uint32_t wb = hix2_v6_shfl_u32(w_lo, wi1);
    const uint32_t sh0 = 40u - sb0;
    const uint32_t sh1 = sh0 - ks;
    const uint32_t x0 = ((sh0 >= 32u) ? (wa >> (sh0 - 32u)) : hix2_metal_alignbit(wa, wb, sh0)) & 0xFFFFFFu;
    const uint32_t x1 = ((sh1 >= 32u) ? (wa >> (sh1 - 32u)) : hix2_metal_alignbit(wa, wb, sh1)) & 0xFFFFFFu;
    uint32_t fw0 = 0u, fw1 = 0u;
    if (meta.f_bits != 0) {
        const uint32_t f_raw = hix2_v6_shfl_u32(w_lo, static_cast<uint32_t>(wc) + (ln >> 2));
        const uint32_t fsb = (ln & 3u) * 2u;
        fw0 = (f_raw >> fsb) & 0x01010101u;
        fw1 = (f_raw >> (fsb + 1u)) & 0x01010101u;
    }
    const uint32_t h = ln & 1u;
    const uint32_t k0 = kHix2V6U24K0[h ? 2u : 0u];
    const uint32_t k1 = kHix2V6U24K0[h ? 3u : 1u];
    const uint32_t dl = static_cast<uint32_t>(meta.delta);
    if (meta.fam == 3) {
        q0_out = hix2_v6_decode_p3_f1_k_lds(x0, fw0, k0, dl, s_p3);
        q1_out = hix2_v6_decode_p3_f1_k_lds(x1, fw1, k1, dl, s_p3);
    } else {
        q0_out = hix2_v6_decode_tri_f1_k(x0, fw0, k0, dl);
        q1_out = hix2_v6_decode_tri_f1_k(x1, fw1, k1, dl);
    }
}

constant uint8_t kHix2V6Dsv41Slot[39] = {
    255u, 0u, 1u, 255u, 255u, 2u, 3u, 255u, 255u, 255u,
    255u, 255u, 255u, 255u, 255u, 255u, 255u, 4u, 255u, 255u,
    255u, 255u, 255u, 5u, 255u, 255u, 255u, 255u, 255u, 255u,
    255u, 255u, 255u, 6u, 255u, 255u, 255u, 255u, 7u
};
constant uint8_t kHix2V6Dsv41Delta[8] = { 0u, 0u, 4u, 3u, 16u, 0u, 0u, 12u };
constant uint32_t kHix2V6Dsv41LaneLut[8][32] = {
    { // cid=1
        0x0010600Fu, 0x0020A020u, 0x00106020u, 0x0020A041u, 0x00106041u, 0x0020A062u, 0x00106062u, 0x0020A083u,
        0x00106083u, 0x0020A0A4u, 0x001060A4u, 0x0020A0C5u, 0x001060C5u, 0x0020A0E6u, 0x001060E6u, 0x0020A107u,
        0x00106107u, 0x0020A128u, 0x00106128u, 0x0020A149u, 0x00106149u, 0x0020A16Au, 0x0010616Au, 0x0020A18Bu,
        0x0010618Bu, 0x0020A1ACu, 0x001061ACu, 0x0020A1CDu, 0x001061CDu, 0x0020A1EEu, 0x001061EEu, 0x0020A00Fu
    },
    { // cid=2
        0x000C5813u, 0x00188820u, 0x00043820u, 0x00106841u, 0x001C9862u, 0x00084862u, 0x00147883u, 0x00002883u,
        0x000C58A4u, 0x001888C5u, 0x000438C5u, 0x001068E6u, 0x001C9907u, 0x00084907u, 0x00147928u, 0x00002928u,
        0x000C5949u, 0x0018896Au, 0x0004396Au, 0x0010698Bu, 0x001C99ACu, 0x000849ACu, 0x001479CDu, 0x000029CDu,
        0x000C59EEu, 0x00188A0Fu, 0x00043A0Fu, 0x00106A30u, 0x001C9A51u, 0x00084A51u, 0x00147A72u, 0x00002A72u
    },
    { // cid=5
        0x4392640Du, 0x53842C0Du, 0x63967420u, 0x73883C20u, 0x43DA8441u, 0x53CC4C41u, 0x63DE9462u, 0x73D05C62u,
        0x44022462u, 0x54146C83u, 0x64063483u, 0x74187CA4u, 0x444A44A4u, 0x545C8CC5u, 0x644E54C5u, 0x74609CE6u,
        0x449264E6u, 0x54842CE6u, 0x64967507u, 0x74883D07u, 0x44DA8528u, 0x54CC4D28u, 0x64DE9549u, 0x74D05D49u,
        0x45022549u, 0x55146D6Au, 0x6506356Au, 0x75187D8Bu, 0x454A458Bu, 0x555C8DACu, 0x654E55ACu, 0x75609C0Du
    },
    { // cid=6
        0x4410600Fu, 0x5420A020u, 0x64106020u, 0x7420A041u, 0x44506041u, 0x5460A062u, 0x64506062u, 0x7460A083u,
        0x44906083u, 0x54A0A0A4u, 0x649060A4u, 0x74A0A0C5u, 0x44D060C5u, 0x54E0A0E6u, 0x64D060E6u, 0x74E0A107u,
        0x45106107u, 0x5520A128u, 0x65106128u, 0x7520A149u, 0x45506149u, 0x5560A16Au, 0x6550616Au, 0x7560A18Bu,
        0x4590618Bu, 0x55A0A1ACu, 0x659061ACu, 0x75A0A1CDu, 0x45D061CDu, 0x55E0A1EEu, 0x65D061EEu, 0x75E0A00Fu
    },
    { // cid=17
        0xC48E5C11u, 0xD49C9420u, 0xE48A4C20u, 0xF4988441u, 0xC4C63C41u, 0xD4D47462u, 0xE4C22C62u, 0xF4D06483u,
        0xC51E9CA4u, 0xD50C54A4u, 0xE51A8CC5u, 0xF50844C5u, 0xC5567CE6u, 0xD54434E6u, 0xE5526D07u, 0xF5402507u,
        0xC58E5D28u, 0xD59C9549u, 0xE58A4D49u, 0xF598856Au, 0xC5C63D6Au, 0xD5D4758Bu, 0xE5C22D8Bu, 0xF5D065ACu,
        0xC61E9DCDu, 0xD60C55CDu, 0xE61A8DEEu, 0xF60845EEu, 0xC6567E0Fu, 0xD644360Fu, 0xE6526E30u, 0xF6402630u
    },
    { // cid=23
        0x00000000u, 0x00000000u, 0x00000000u, 0x00000000u, 0x00000000u, 0x00000000u, 0x00000000u, 0x00000000u,
        0x00000000u, 0x00000000u, 0x00000000u, 0x00000000u, 0x00000000u, 0x00000000u, 0x00000000u, 0x00000000u,
        0x00000000u, 0x00000000u, 0x00000000u, 0x00000000u, 0x00000000u, 0x00000000u, 0x00000000u, 0x00000000u,
        0x00000000u, 0x00000000u, 0x00000000u, 0x00000000u, 0x00000000u, 0x00000000u, 0x00000000u, 0x00000000u
    },
    { // cid=33
        0x000E5C11u, 0x001C9420u, 0x000A4C20u, 0x00188441u, 0x00063C41u, 0x00147462u, 0x00022C62u, 0x00106483u,
        0x001E9CA4u, 0x000C54A4u, 0x001A8CC5u, 0x000844C5u, 0x00167CE6u, 0x000434E6u, 0x00126D07u, 0x00002507u,
        0x000E5D28u, 0x001C9549u, 0x000A4D49u, 0x0018856Au, 0x00063D6Au, 0x0014758Bu, 0x00022D8Bu, 0x001065ACu,
        0x001E9DCDu, 0x000C55CDu, 0x001A8DEEu, 0x000845EEu, 0x00167E0Fu, 0x0004360Fu, 0x00126E30u, 0x00002630u
    },
    { // cid=38
        0xC50C5813u, 0xD5188820u, 0xE5043820u, 0xF5106841u, 0xC55C9862u, 0xD5484862u, 0xE5547883u, 0xF5402883u,
        0xC58C58A4u, 0xD59888C5u, 0xE58438C5u, 0xF59068E6u, 0xC5DC9907u, 0xD5C84907u, 0xE5D47928u, 0xF5C02928u,
        0xC60C5949u, 0xD618896Au, 0xE604396Au, 0xF610698Bu, 0xC65C99ACu, 0xD64849ACu, 0xE65479CDu, 0xF64029CDu,
        0xC68C59EEu, 0xD6988A0Fu, 0xE6843A0Fu, 0xF6906A30u, 0xC6DC9A51u, 0xD6C84A51u, 0xE6D47A72u, 0xF6C02A72u
    }
};

static inline void hix2_v6_decode_tile_dsv41_lds_chunk(
    threadgroup const uint32_t* tile_lds,
    int cid,
    uint32_t ln,
    threadgroup const uint8_t* s_p3,
    thread uint32_t& q0_out,
    thread uint32_t& q1_out) {
    if (cid == 23) {
        q0_out = tile_lds[2u * ln];
        q1_out = tile_lds[2u * ln + 1u];
        return;
    }
    const Hix2V6CodeMeta meta = hix2_v6_code_meta(cid);
    const uint32_t ks = static_cast<uint32_t>(meta.ks_c);
    const int wc = (64 * meta.ks_c + 31) >> 5;
    int s0 = static_cast<int>((2u * ln + 1u) * ks) - 24;
    if (s0 < 0) s0 += 64 * meta.ks_c;
    const uint32_t wi0 = static_cast<uint32_t>(s0 >> 5);
    const uint32_t sb0 = static_cast<uint32_t>(s0 & 31);
    const uint32_t wi1 = (wi0 + 1u < static_cast<uint32_t>(wc)) ? (wi0 + 1u) : 0u;
    const uint32_t wa = tile_lds[wi0];
    const uint32_t wb = tile_lds[wi1];
    const uint32_t sh0 = 40u - sb0;
    const uint32_t sh1 = sh0 - ks;
    const uint32_t x0 = ((sh0 >= 32u) ? (wa >> (sh0 - 32u)) : hix2_metal_alignbit(wa, wb, sh0)) & 0xFFFFFFu;
    const uint32_t x1 = ((sh1 >= 32u) ? (wa >> (sh1 - 32u)) : hix2_metal_alignbit(wa, wb, sh1)) & 0xFFFFFFu;
    uint32_t fw0 = 0u, fw1 = 0u;
    if (meta.f_bits != 0) {
        const uint32_t f_raw = tile_lds[static_cast<uint32_t>(wc) + (ln >> 2)];
        const uint32_t fsb = (ln & 3u) * 2u;
        fw0 = (f_raw >> fsb) & 0x01010101u;
        fw1 = (f_raw >> (fsb + 1u)) & 0x01010101u;
    }
    const uint32_t h = ln & 1u;
    const uint32_t k0 = kHix2V6U24K0[h ? 2u : 0u];
    const uint32_t k1 = kHix2V6U24K0[h ? 3u : 1u];
    const uint32_t dl = static_cast<uint32_t>(meta.delta);
    if (meta.fam == 3) {
        q0_out = hix2_v6_decode_p3_f1_k_lds(x0, fw0, k0, dl, s_p3);
        q1_out = hix2_v6_decode_p3_f1_k_lds(x1, fw1, k1, dl, s_p3);
    } else {
        q0_out = hix2_v6_decode_tri_f1_k(x0, fw0, k0, dl);
        q1_out = hix2_v6_decode_tri_f1_k(x1, fw1, k1, dl);
    }
}

static inline void hix2_v6_decode_tile_dsv41_lds_lut(
    threadgroup const uint32_t* tile_lds,
    int cid,
    uint32_t ln,
    threadgroup const uint8_t* s_p3,
    thread uint32_t& q0_out,
    thread uint32_t& q1_out) {
    if (cid == 23) {
        q0_out = tile_lds[2u * ln];
        q1_out = tile_lds[2u * ln + 1u];
        return;
    }
    const uint32_t slot = (cid >= 0 && cid < 39) ? static_cast<uint32_t>(kHix2V6Dsv41Slot[cid]) : 255u;
    if (slot >= 8u) {
        hix2_v6_decode_tile_dsv41_lds_chunk(tile_lds, cid, ln, s_p3, q0_out, q1_out);
        return;
    }
    const uint32_t pk = kHix2V6Dsv41LaneLut[slot][ln];
    const uint32_t wa = tile_lds[pk & 0x1Fu];
    const uint32_t wb = tile_lds[(pk >> 5) & 0x1Fu];
    const uint32_t sh0 = (pk >> 10) & 0x3Fu;
    const uint32_t sh1 = (pk >> 16) & 0x3Fu;
    const uint32_t x0 = ((sh0 >= 32u) ? (wa >> (sh0 - 32u)) : hix2_metal_alignbit(wa, wb, sh0)) & 0xFFFFFFu;
    const uint32_t x1 = ((sh1 >= 32u) ? (wa >> (sh1 - 32u)) : hix2_metal_alignbit(wa, wb, sh1)) & 0xFFFFFFu;
    uint32_t fw0 = 0u, fw1 = 0u;
    if ((pk & (1u << 30)) != 0u) {
        const uint32_t f_raw = tile_lds[(pk >> 22) & 0x1Fu];
        const uint32_t fsb = (pk >> 27) & 0x7u;
        fw0 = (f_raw >> fsb) & 0x01010101u;
        fw1 = (f_raw >> (fsb + 1u)) & 0x01010101u;
    }
    const uint32_t h = ln & 1u;
    const uint32_t k0 = kHix2V6U24K0[h ? 2u : 0u];
    const uint32_t k1 = kHix2V6U24K0[h ? 3u : 1u];
    const uint32_t dl = static_cast<uint32_t>(kHix2V6Dsv41Delta[slot]);
    if ((pk & (1u << 31)) != 0u) {
        q0_out = hix2_v6_decode_p3_f1_k_lds(x0, fw0, k0, dl, s_p3);
        q1_out = hix2_v6_decode_p3_f1_k_lds(x1, fw1, k1, dl, s_p3);
    } else {
        q0_out = hix2_v6_decode_tri_f1_k(x0, fw0, k0, dl);
        q1_out = hix2_v6_decode_tri_f1_k(x1, fw1, k1, dl);
    }
}

// Register-LUT variant of hix2_v6_decode_tile_dsv41_lds_lut: zero s_p3 LDS reads/barriers.
static inline void hix2_v6_decode_tile_dsv41_lds_reg(
    threadgroup const uint32_t* tile_lds,
    int cid,
    uint32_t ln,
    thread uint32_t& q0_out,
    thread uint32_t& q1_out) {
    if (cid == 23) {
        q0_out = tile_lds[2u * ln];
        q1_out = tile_lds[2u * ln + 1u];
        return;
    }
    const uint32_t slot = (cid >= 0 && cid < 39) ? static_cast<uint32_t>(kHix2V6Dsv41Slot[cid]) : 255u;
    if (slot < 8u) {
        const uint32_t pk = kHix2V6Dsv41LaneLut[slot][ln];
        const uint32_t wa = tile_lds[pk & 0x1Fu];
        const uint32_t wb = tile_lds[(pk >> 5) & 0x1Fu];
        const uint32_t sh0 = (pk >> 10) & 0x3Fu;
        const uint32_t sh1 = (pk >> 16) & 0x3Fu;
        const uint32_t x0 = ((sh0 >= 32u) ? (wa >> (sh0 - 32u)) : hix2_metal_alignbit(wa, wb, sh0)) & 0xFFFFFFu;
        const uint32_t x1 = ((sh1 >= 32u) ? (wa >> (sh1 - 32u)) : hix2_metal_alignbit(wa, wb, sh1)) & 0xFFFFFFu;
        uint32_t fw0 = 0u, fw1 = 0u;
        if ((pk & (1u << 30)) != 0u) {
            const uint32_t f_raw = tile_lds[(pk >> 22) & 0x1Fu];
            const uint32_t fsb = (pk >> 27) & 0x7u;
            fw0 = (f_raw >> fsb) & 0x01010101u;
            fw1 = (f_raw >> (fsb + 1u)) & 0x01010101u;
        }
        const uint32_t h = ln & 1u;
        const uint32_t k0 = kHix2V6U24K0[h ? 2u : 0u];
        const uint32_t k1 = kHix2V6U24K0[h ? 3u : 1u];
        const uint32_t dl = static_cast<uint32_t>(kHix2V6Dsv41Delta[slot]);
        if ((pk & (1u << 31)) != 0u) {
            q0_out = hix2_v6_decode_p3_f1_k(x0, fw0, k0, dl);
            q1_out = hix2_v6_decode_p3_f1_k(x1, fw1, k1, dl);
        } else {
            q0_out = hix2_v6_decode_tri_f1_k(x0, fw0, k0, dl);
            q1_out = hix2_v6_decode_tri_f1_k(x1, fw1, k1, dl);
        }
        return;
    }
    const Hix2V6CodeMeta meta = hix2_v6_code_meta(cid);
    const uint32_t ks = static_cast<uint32_t>(meta.ks_c);
    const int wc = (64 * meta.ks_c + 31) >> 5;
    int s0 = static_cast<int>((2u * ln + 1u) * ks) - 24;
    if (s0 < 0) s0 += 64 * meta.ks_c;
    const uint32_t wi0 = static_cast<uint32_t>(s0 >> 5);
    const uint32_t sb0 = static_cast<uint32_t>(s0 & 31);
    const uint32_t wi1 = (wi0 + 1u < static_cast<uint32_t>(wc)) ? (wi0 + 1u) : 0u;
    const uint32_t wa = tile_lds[wi0];
    const uint32_t wb = tile_lds[wi1];
    const uint32_t sh0 = 40u - sb0;
    const uint32_t sh1 = sh0 - ks;
    const uint32_t x0 = ((sh0 >= 32u) ? (wa >> (sh0 - 32u)) : hix2_metal_alignbit(wa, wb, sh0)) & 0xFFFFFFu;
    const uint32_t x1 = ((sh1 >= 32u) ? (wa >> (sh1 - 32u)) : hix2_metal_alignbit(wa, wb, sh1)) & 0xFFFFFFu;
    uint32_t fw0 = 0u, fw1 = 0u;
    if (meta.f_bits != 0) {
        const uint32_t f_raw = tile_lds[static_cast<uint32_t>(wc) + (ln >> 2)];
        const uint32_t fsb = (ln & 3u) * 2u;
        fw0 = (f_raw >> fsb) & 0x01010101u;
        fw1 = (f_raw >> (fsb + 1u)) & 0x01010101u;
    }
    const uint32_t h = ln & 1u;
    const uint32_t k0 = kHix2V6U24K0[h ? 2u : 0u];
    const uint32_t k1 = kHix2V6U24K0[h ? 3u : 1u];
    const uint32_t dl = static_cast<uint32_t>(meta.delta);
    if (meta.fam == 3) {
        q0_out = hix2_v6_decode_p3_f1_k(x0, fw0, k0, dl);
        q1_out = hix2_v6_decode_p3_f1_k(x1, fw1, k1, dl);
    } else {
        q0_out = hix2_v6_decode_tri_f1_k(x0, fw0, k0, dl);
        q1_out = hix2_v6_decode_tri_f1_k(x1, fw1, k1, dl);
    }
}

// Wave32-cooperative 16x16 tile decoder supporting both AoS (stride==1) and SoA (stride==n_kt).
// Each lane 0..31 decodes row r = lane >> 1 (0..15), half h = lane & 1:
// q0_out = cols 0..3 (h==0) or 8..11 (h==1); q1_out = cols 4..7 or 12..15.
static inline void hix2_v6_decode_tile_coop_w32(
    device const Hix2Hi2V6Desc* desc,
    device const uint32_t* tile_ptr,
    uint64_t stride,
    int cid,
    uint32_t ln,
    thread uint32_t& q0_out,
    thread uint32_t& q1_out) {
    const bool has_cb3 = (desc->flags & HIX2_HI2V6_FLAG_HAS_CB3) != 0u;
    // Fast path first: DeepSeek-V4.1 HI2 v6.2 codecs (cids 1,2,5,6,33 and 17,38) and plain8 (cid 23).
    if ((cid == 1 || cid == 2 || cid == 5 || cid == 6 || cid == 33) ||
        ((cid == 17 || cid == 38) && !has_cb3)) {
        const Hix2V6CodeMeta meta = hix2_v6_code_meta(cid);
        const uint32_t w_lo = (ln < static_cast<uint32_t>(meta.n_words)) ? tile_ptr[uint64_t(ln) * stride] : 0u;
        const uint32_t ks = static_cast<uint32_t>(meta.ks_c);
        const int wc = (64 * meta.ks_c + 31) >> 5;
        int s0 = static_cast<int>((2u * ln + 1u) * ks) - 24;
        if (s0 < 0) s0 += 64 * meta.ks_c;
        const uint32_t wi0 = static_cast<uint32_t>(s0 >> 5);
        const uint32_t sb0 = static_cast<uint32_t>(s0 & 31);
        const uint32_t wi1 = (wi0 + 1u < static_cast<uint32_t>(wc)) ? (wi0 + 1u) : 0u;
        const uint64_t pair = (static_cast<uint64_t>(hix2_v6_shfl_u32(w_lo, wi0)) << 32) |
                              static_cast<uint64_t>(hix2_v6_shfl_u32(w_lo, wi1));
        const uint32_t x0 = static_cast<uint32_t>(pair >> (40u - sb0)) & 0xFFFFFFu;
        const uint32_t x1 = static_cast<uint32_t>(pair >> (40u - ks - sb0)) & 0xFFFFFFu;
        uint32_t fw0 = 0u, fw1 = 0u;
        if (meta.f_bits != 0) {
            const uint32_t f_raw = hix2_v6_shfl_u32(w_lo, static_cast<uint32_t>(wc) + (ln >> 2));
            const uint32_t fsb = (ln & 3u) * 2u;
            fw0 = (f_raw >> fsb) & 0x01010101u;
            fw1 = (f_raw >> (fsb + 1u)) & 0x01010101u;
        }
        const uint32_t h = ln & 1u;
        const uint32_t k0 = kHix2V6U24K0[h ? 2u : 0u];
        const uint32_t k1 = kHix2V6U24K0[h ? 3u : 1u];
        const uint32_t dl = static_cast<uint32_t>(meta.delta);
        if (meta.fam == 3) {
            q0_out = hix2_v6_decode_p3_f1_k(x0, fw0, k0, dl);
            q1_out = hix2_v6_decode_p3_f1_k(x1, fw1, k1, dl);
        } else {
            q0_out = hix2_v6_decode_tri_f1_k(x0, fw0, k0, dl);
            q1_out = hix2_v6_decode_tri_f1_k(x1, fw1, k1, dl);
        }
        return;
    }
    if (cid == 23) {
        q0_out = tile_ptr[uint64_t(2u * ln) * stride];
        q1_out = tile_ptr[uint64_t(2u * ln + 1u) * stride];
        return;
    }
    if (cid == 20) {
        const uint32_t w_lo = (ln < 26u) ? tile_ptr[uint64_t(ln) * stride] : 0u;
        uint32_t x0 = 0u, x1 = 0u;
        hix2_v6_extract_ksc9_pair(w_lo, ln, x0, x1);
        const uint32_t f_raw = hix2_v6_shfl_u32(w_lo, 18u + (ln >> 2));
        const uint32_t f_sh = f_raw >> ((ln & 3u) * 2u);
        const uint32_t h = ln & 1u;
        const uint32_t k0 = h ? kHix2V6U24K0[2] : kHix2V6U24K0[0];
        const uint32_t k1 = h ? kHix2V6U24K0[3] : kHix2V6U24K0[1];
        q0_out = hix2_v6_decode_cid20_k_luts_fw5(
            x0, (f_sh << 5) & 0x20202020u, k0,
            kHix2V6Cid20Lut[1], kHix2V6Cid20Lut[3], kHix2V6Cid20Lut[5], kHix2V6Cid20Lut[7]);
        q1_out = hix2_v6_decode_cid20_k_luts_fw5(
            x1, (f_sh << 4) & 0x20202020u, k1,
            kHix2V6Cid20Lut[1], kHix2V6Cid20Lut[3], kHix2V6Cid20Lut[5], kHix2V6Cid20Lut[7]);
        return;
    }
    if (cid == 18 && !has_cb3) {
        const uint32_t w_lo = (ln < 30u) ? tile_ptr[uint64_t(ln) * stride] : 0u;
        uint32_t x0 = 0u, x1 = 0u;
        hix2_v6_extract_ksc7_pair(w_lo, ln, x0, x1);
        const uint32_t f_raw = hix2_v6_shfl_u32(w_lo, 14u + (ln >> 1));
        const uint32_t h = ln & 1u;
        const uint32_t f_sh = f_raw >> (h * 4u);
        const uint32_t k0 = h ? kHix2V6U24K0[2] : kHix2V6U24K0[0];
        const uint32_t k1 = h ? kHix2V6U24K0[3] : kHix2V6U24K0[1];
        q0_out = hix2_v6_decode_cid18_k_luts_fw4(x0, (f_sh << 2) & 0x0C0C0C0Cu, k0, kHix2V6Cid18Lut[1], kHix2V6Cid18Lut[3]);
        q1_out = hix2_v6_decode_cid18_k_luts_fw4(x1, f_sh & 0x0C0C0C0Cu, k1, kHix2V6Cid18Lut[1], kHix2V6Cid18Lut[3]);
        return;
    }
    if (cid == 9) {
        const uint32_t w_lo = tile_ptr[uint64_t(ln) * stride];
        uint32_t x0 = 0u, x1 = 0u;
        hix2_v6_extract_ksc8_pair(w_lo, ln, x0, x1);
        const uint32_t r = ln >> 1;
        const uint32_t h = ln & 1u;
        const uint32_t fw = hix2_v6_shfl_u32(w_lo, 16u + r);
        const uint32_t f0 = (h ? (fw >> 2) : (fw << 2)) & 0x0C0C0C0Cu;
        const uint32_t f1 = (h ? (fw >> 4) : fw) & 0x0C0C0C0Cu;
        const uint32_t k0 = h ? kHix2V6U24K0[2] : kHix2V6U24K0[0];
        const uint32_t k1 = h ? kHix2V6U24K0[3] : kHix2V6U24K0[1];
        q0_out = hix2_v6_decode_cid9_k(x0, f0, k0);
        q1_out = hix2_v6_decode_cid9_k(x1, f1, k1);
        return;
    }
    if (cid == 10) {
        const uint32_t w_lo = tile_ptr[uint64_t(ln) * stride];
        const uint32_t w_hi = (ln < 2u) ? tile_ptr[uint64_t(32u + ln) * stride] : 0u;
        uint32_t x0 = 0u, x1 = 0u;
        hix2_v6_extract_ksc9_pair(w_lo, ln, x0, x1);
        const uint32_t f_raw = hix2_v6_shfl_w64(w_lo, w_hi, 18u + (ln >> 1));
        const uint32_t h = ln & 1u;
        const uint32_t f_sh = f_raw >> (h * 4u);
        const uint32_t k0 = h ? kHix2V6U24K0[2] : kHix2V6U24K0[0];
        const uint32_t k1 = h ? kHix2V6U24K0[3] : kHix2V6U24K0[1];
        q0_out = hix2_v6_decode_cid9_k(x0, (f_sh << 2) & 0x0C0C0C0Cu, k0);
        q1_out = hix2_v6_decode_cid9_k(x1, f_sh & 0x0C0C0C0Cu, k1);
        return;
    }
    if (cid == 25 || cid == 27) {
        const bool is_27 = (cid == 27);
        const uint32_t nw_f3 = is_27 ? 42u : 40u;
        const uint32_t w_lo = tile_ptr[uint64_t(ln) * stride];
        const uint32_t w_hi = (32u + ln < nw_f3) ? tile_ptr[uint64_t(32u + ln) * stride] : 0u;
        uint32_t x0 = 0u, x1 = 0u;
        if (is_27) hix2_v6_extract_ksc9_pair(w_lo, ln, x0, x1);
        else hix2_v6_extract_ksc8_pair(w_lo, ln, x0, x1);
        const uint32_t f_base = is_27 ? 18u : 16u;
        const uint32_t q = ln >> 2;
        const uint32_t m4 = ln & 3u;
        const uint32_t f_idx0 = f_base + 3u * q + (m4 - ((m4 > 0u) ? 1u : 0u));
        const uint32_t f_idx1 = (f_idx0 + 1u < nw_f3) ? (f_idx0 + 1u) : f_idx0;
        const uint32_t fa = hix2_v6_shfl_w64(w_lo, w_hi, f_idx0);
        const uint32_t fb = hix2_v6_shfl_w64(w_lo, w_hi, f_idx1);
        const uint32_t sb0 = (m4 == 0u) ? 0u : (8u - 2u * m4);
        const uint32_t lo_m0 = (m4 == 1u) ? 0x03030303u : 0x07070707u;
        const uint32_t fw0 = ((fa >> sb0) & lo_m0) | ((m4 == 1u) ? ((fb << 2) & 0x04040404u) : 0u);
        const uint32_t f1_src = (m4 == 1u) ? fb : fa;
        const uint32_t sb1 = (m4 == 0u) ? 3u : ((m4 == 1u) ? 1u : ((m4 == 2u) ? 7u : 5u));
        const uint32_t lo_m1 = (m4 == 2u) ? 0x01010101u : 0x07070707u;
        const uint32_t fw1 = ((f1_src >> sb1) & lo_m1) | ((m4 == 2u) ? ((fb << 1) & 0x06060606u) : 0u);
        const uint32_t h = ln & 1u;
        const uint32_t k0 = h ? kHix2V6U24K0[2] : kHix2V6U24K0[0];
        const uint32_t k1 = h ? kHix2V6U24K0[3] : kHix2V6U24K0[1];
        q0_out = hix2_v6_decode_p4sum_f3_k_luts(x0, fw0, k0, kHix2V6Cid20Lut[1], kHix2V6Cid20Lut[3], kHix2V6Cid20Lut[5], kHix2V6Cid20Lut[7]);
        q1_out = hix2_v6_decode_p4sum_f3_k_luts(x1, fw1, k1, kHix2V6Cid20Lut[1], kHix2V6Cid20Lut[3], kHix2V6Cid20Lut[5], kHix2V6Cid20Lut[7]);
        return;
    }

    const Hix2V6CodeMeta meta = hix2_v6_code_meta(cid);
    const uint32_t nw = static_cast<uint32_t>(meta.n_words);
    const uint32_t w_lo = (ln < nw) ? tile_ptr[uint64_t(ln) * stride] : 0u;
    const uint32_t w_hi = (32u + ln < nw) ? tile_ptr[uint64_t(32u + ln) * stride] : 0u;
    if (meta.fam == 6) {
        const uint32_t idx0 = (ln & 15u) * 2u;
        const uint32_t a0 = hix2_v6_shfl_u32(w_lo, idx0);
        const uint32_t b0 = hix2_v6_shfl_u32(w_hi, idx0);
        const uint32_t a1 = hix2_v6_shfl_u32(w_lo, idx0 + 1u);
        const uint32_t b1 = hix2_v6_shfl_u32(w_hi, idx0 + 1u);
        q0_out = (ln < 16u) ? a0 : b0;
        q1_out = (ln < 16u) ? a1 : b1;
        return;
    }
    if (meta.fam == 5) {
        const uint32_t r = ln >> 1;
        const uint32_t h = ln & 1u;
        const uint32_t wa = hix2_v6_shfl_w64(w_lo, w_hi, 3u * r + h);
        const uint32_t wb = hix2_v6_shfl_w64(w_lo, w_hi, 3u * r + h + 1u);
        const uint32_t u0 = h
            ? (((wa >> 4) & 0x0F0F0F0Fu) | ((wb & 0x03030303u) << 4))
            : (wa & 0x3F3F3F3Fu);
        const uint32_t u1 = h
            ? ((wb >> 2) & 0x3F3F3F3Fu)
            : (((wa >> 6) & 0x03030303u) | ((wb & 0x0F0F0F0Fu) << 2));
        q0_out = hix2_v6_swar_sub_bias_lt128(u0, 0x20202020u);
        q1_out = hix2_v6_swar_sub_bias_lt128(u1, 0x20202020u);
        return;
    }
    if (meta.fam == 7) {
        const uint32_t g = ln >> 2;
        const uint32_t m4 = ln & 3u;
        const uint32_t off = (m4 == 0u) ? 0u : ((m4 == 1u) ? 1u : ((m4 == 2u) ? 3u : 5u));
        const uint32_t base = 7u * g + off;
        const uint32_t wa = hix2_v6_shfl_w64(w_lo, w_hi, base);
        const uint32_t wb = hix2_v6_shfl_w64(w_lo, w_hi, base + 1u);
        const uint32_t wc = hix2_v6_shfl_w64(w_lo, w_hi, (base + 2u < 56u) ? (base + 2u) : 55u);
        uint32_t u0 = 0u, u1 = 0u;
        if (m4 == 0u) {
            u0 = wa & 0x7F7F7F7Fu;
            u1 = ((wa >> 7) & 0x01010101u) | ((wb & 0x3F3F3F3Fu) << 1);
        } else if (m4 == 1u) {
            u0 = ((wa >> 6) & 0x03030303u) | ((wb & 0x1F1F1F1Fu) << 2);
            u1 = ((wb >> 5) & 0x07070707u) | ((wc & 0x0F0F0F0Fu) << 3);
        } else if (m4 == 2u) {
            u0 = ((wa >> 4) & 0x0F0F0F0Fu) | ((wb & 0x07070707u) << 4);
            u1 = ((wb >> 3) & 0x1F1F1F1Fu) | ((wc & 0x03030303u) << 5);
        } else {
            u0 = ((wa >> 2) & 0x3F3F3F3Fu) | ((wb & 0x01010101u) << 6);
            u1 = (wb >> 1) & 0x7F7F7F7Fu;
        }
        q0_out = hix2_v6_swar_sub_bias_lt128(u0, 0x40404040u);
        q1_out = hix2_v6_swar_sub_bias_lt128(u1, 0x40404040u);
        return;
    }

    const int wc = (64 * meta.ks_c + 31) >> 5;
    const int bc = 64 * meta.ks_c;
    const uint32_t cb3_a0 = has_cb3 ? desc->cb3_a_words[0] : 0u;
    const uint32_t cb3_a1 = has_cb3 ? desc->cb3_a_words[1] : 0u;
    const uint32_t cb3_b0 = has_cb3 ? desc->cb3_b_words[0] : 0u;
    const uint32_t cb3_b1 = has_cb3 ? desc->cb3_b_words[1] : 0u;
    if (meta.n_words <= 32) {
        for (int half_idx = 0; half_idx < 2; ++half_idx) {
            const int t = static_cast<int>(2u * ln) + half_idx;
            const int phase = static_cast<int>((ln & 1u) * 2u) + half_idx;
            int s = (t + 1) * meta.ks_c - 24;
            if (s < 0) s += bc;
            const int wi = s >> 5;
            const int sb = s & 31;
            const uint32_t w_top = hix2_v6_shfl_u32(w_lo, static_cast<uint32_t>(wi));
            const int wi_n = (wi + 1 < wc) ? (wi + 1) : 0;
            const uint32_t w_bot = hix2_v6_shfl_u32(w_lo, static_cast<uint32_t>(wi_n));
            const uint64_t pair = (static_cast<uint64_t>(w_top) << 32) | static_cast<uint64_t>(w_bot);
            const uint32_t x_win = static_cast<uint32_t>(pair >> (40 - sb)) & 0xFFFFFFu;
            uint32_t fw = 0u;
            if (meta.f_bits > 0) {
                const int bit_pos = t * meta.f_bits;
                const int fi = bit_pos >> 3;
                const int fsb = bit_pos & 7;
                const int lo_b = (meta.f_bits < (8 - fsb)) ? meta.f_bits : (8 - fsb);
                const uint32_t lo_m = ((1u << lo_b) - 1u) * 0x01010101u;
                const uint32_t f_lo = hix2_v6_shfl_u32(w_lo, static_cast<uint32_t>(wc + fi));
                fw = (f_lo >> fsb) & lo_m;
                if (lo_b < meta.f_bits) {
                    const uint32_t f_hi_idx = (wc + fi + 1 < meta.n_words) ? static_cast<uint32_t>(wc + fi + 1) : 0u;
                    const uint32_t f_hi = hix2_v6_shfl_u32(w_lo, f_hi_idx);
                    const uint32_t hi_m = (((1u << (meta.f_bits - lo_b)) - 1u) << lo_b) * 0x01010101u;
                    fw |= (f_hi << lo_b) & hi_m;
                }
            }
            const uint32_t qw = hix2_v6_decode_u24_step_generic(
                meta, x_win, fw, phase, has_cb3, cb3_a0, cb3_a1, cb3_b0, cb3_b1);
            if (half_idx == 0) q0_out = qw;
            else q1_out = qw;
        }
        return;
    }
    for (int half_idx = 0; half_idx < 2; ++half_idx) {
        const int t = static_cast<int>(2u * ln) + half_idx;
        const int phase = static_cast<int>((ln & 1u) * 2u) + half_idx;
        int s = (t + 1) * meta.ks_c - 24;
        if (s < 0) s += bc;
        const int wi = s >> 5;
        const int sb = s & 31;
        const uint32_t w_top = hix2_v6_shfl_w64(w_lo, w_hi, static_cast<uint32_t>(wi));
        const int wi_n = (wi + 1 < wc) ? (wi + 1) : 0;
        const uint32_t w_bot = hix2_v6_shfl_w64(w_lo, w_hi, static_cast<uint32_t>(wi_n));
        const uint64_t pair = (static_cast<uint64_t>(w_top) << 32) | static_cast<uint64_t>(w_bot);
        const uint32_t x_win = static_cast<uint32_t>(pair >> (40 - sb)) & 0xFFFFFFu;
        uint32_t fw = 0u;
        if (meta.f_bits > 0) {
            const int bit_pos = t * meta.f_bits;
            const int fi = bit_pos >> 3;
            const int fsb = bit_pos & 7;
            const int lo_b = (meta.f_bits < (8 - fsb)) ? meta.f_bits : (8 - fsb);
            const uint32_t lo_m = ((1u << lo_b) - 1u) * 0x01010101u;
            const uint32_t f_lo = hix2_v6_shfl_w64(w_lo, w_hi, static_cast<uint32_t>(wc + fi));
            const uint32_t f_hi_idx = (wc + fi + 1 < meta.n_words) ? static_cast<uint32_t>(wc + fi + 1) : 0u;
            const uint32_t f_hi = hix2_v6_shfl_w64(w_lo, w_hi, f_hi_idx);
            fw = (f_lo >> fsb) & lo_m;
            if (lo_b < meta.f_bits) {
                const uint32_t hi_m = (((1u << (meta.f_bits - lo_b)) - 1u) << lo_b) * 0x01010101u;
                fw |= (f_hi << lo_b) & hi_m;
            }
        }
        const uint32_t qw = hix2_v6_decode_u24_step_generic(
            meta, x_win, fw, phase, has_cb3, cb3_a0, cb3_a1, cb3_b0, cb3_b1);
        if (half_idx == 0) q0_out = qw;
        else q1_out = qw;
    }
}
