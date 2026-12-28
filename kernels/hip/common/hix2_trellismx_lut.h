#pragma once

#include "hix2_arch_spec.h"
#include "hix2_common.h"
#include "hix2_kir_sched.h"
#include "hix2_abi.h"

namespace hix2_trellismx {

static_assert(hix2_kir::kTargetArch.l1_bytes() >= 32768ull,
              "TrellisMX 32 KiB E2M1 LUT expects >= 32 KiB L1 cache");

inline constexpr float kSqrt512 = 22.627416610717773f; // 0x41b504f3
inline constexpr float kSqrt128 = 11.313708305358887f; // 0x413504f3

// Pure-ALU NPK MCG parameters (matches trellismx.zig buildTrellisMxLuts bit-exact on all 65,536 states).
inline constexpr uint32_t kNpkMcg = 0xCBAC1FEDu;
inline constexpr uint32_t kNpkMask = 0x8FFF8FFFu;
inline constexpr uint32_t kNpkOr = 0x3B603B60u;

// Doubled E2M1 magnitude LUT (even positive values in {0,1,2,3,4,6,8,12}):
// low pack  [0..3] = 0x03020100u, high pack [4..7] = 0x0C080604u
inline constexpr uint32_t kE2M1DoubledPosLo = 0x03020100u;
inline constexpr uint32_t kE2M1DoubledPosHi = 0x0C080604u;

__device__ __forceinline__ uint16_t npk_comb_h_bits(uint32_t state16) {
    const uint32_t s = state16 & 0xFFFFu;
    // Split 16x32 into two full-rate 24-bit muls to avoid 1/4-rate v_mul_lo_u32 on RDNA2.
    const uint32_t w = __umul24(s, 0x1FEDu) + (__umul24(s, 0xCBACu) << 16);
    const uint32_t x = (w & kNpkMask) ^ kNpkOr;
    const __half lo_h = __builtin_bit_cast(__half, static_cast<uint16_t>(x));
    const __half hi_h = __builtin_bit_cast(__half, static_cast<uint16_t>(x >> 16));
    return __builtin_bit_cast(uint16_t, __hadd(lo_h, hi_h));
}

// Pure-ALU NPK MCG -> signed 2x E2M1 int8 in [-12, +12]; zero global LUT loads.
// Collapsed hi_t arithmetic + single-op v_perm_b32 verified 0/65536 mismatches vs buildTrellisMxLuts().
__device__ __forceinline__ int32_t npk_e2m1_x2(uint32_t state16) {
    const uint32_t ch = static_cast<uint32_t>(npk_comb_h_bits(state16));
    const uint32_t ac = ch & 0x7FFFu;
    const uint32_t q = static_cast<uint32_t>(ac > 0x3D00u);
    const uint32_t b1 = static_cast<uint32_t>(ac > (q ? 0x4100u : 0x3849u));
    const uint32_t qb = (q << 1) | b1;
    const uint32_t hi_t = (qb == 0u) ? 0x31B6u : (0x3724u + (qb << 10));
    const uint32_t b0 = static_cast<uint32_t>(ac > hi_t);
    const uint32_t idx = (qb << 1) | b0;
    // Upper bytes of idx are 0, picking byte 0 of kE2M1DoubledPosLo (0x00) -> zero-extended mag.
    const int32_t mag = static_cast<int32_t>(hix2_v_perm_u32(kE2M1DoubledPosHi, kE2M1DoubledPosLo, idx));
    return ((ch & 0x8000u) != 0u) ? -mag : mag;
}

// Pure-ALU NPK MCG -> exact E4M3FN value directly in f16 bits (|val| <= 7.8984375, lossless in f16).
// Avoids __half2float / rintf / f32->f16; verified 0/65536 bit-exact mismatches vs buildTrellisMxLuts().
__device__ __forceinline__ uint16_t npk_e4m3_h_bits(uint32_t state16) {
    const __half comb_h = __builtin_bit_cast(__half, npk_comb_h_bits(state16));
    const __half comp_h = __hadd(comb_h, comb_h);
    const uint32_t bits = static_cast<uint32_t>(__builtin_bit_cast(uint16_t, comp_h));
    const uint32_t sign = bits & 0x8000u;
    const uint32_t ab = bits & 0x7FFFu;
    uint32_t out_ab;
    if (ab < 0x2400u) {
        const __half abs_h = __builtin_bit_cast(__half, static_cast<uint16_t>(ab));
        const __half r = __hadd(
            __hadd(abs_h, __builtin_bit_cast(__half, static_cast<uint16_t>(0x4000u))),
            __builtin_bit_cast(__half, static_cast<uint16_t>(0xC000u)));
        out_ab = static_cast<uint32_t>(__builtin_bit_cast(uint16_t, r)) & 0x7FFFu;
    } else {
        const uint32_t mant_lsb = (ab >> 7) & 1u;
        out_ab = (ab + 0x3Fu + mant_lsb) & 0xFF80u;
    }
    return static_cast<uint16_t>((out_ab == 0u) ? 0u : (out_ab | sign));
}

// Pure-ALU NPK MCG -> exact E4M3FN value in f32 (|val| <= 7.8984375, lossless in f16 too).
__device__ __forceinline__ float npk_e4m3_f32(uint32_t state16) {
    return hix2_h_bits2f(npk_e4m3_h_bits(state16));
}

__device__ __forceinline__ uint32_t npk_e4m3_h2_bits(uint32_t s_lo, uint32_t s_hi) {
    return static_cast<uint32_t>(npk_e4m3_h_bits(s_lo)) |
           (static_cast<uint32_t>(npk_e4m3_h_bits(s_hi)) << 16);
}

__device__ __forceinline__ int32_t decode_e2m1_nib_x2(uint32_t nib) {
    const uint32_t mag_idx = nib & 7u;
    const uint32_t word = (mag_idx < 4u) ? kE2M1DoubledPosLo : kE2M1DoubledPosHi;
    const int32_t mag = static_cast<int32_t>((word >> ((mag_idx & 3u) * 8u)) & 0xFFu);
    return ((nib & 8u) != 0u) ? -mag : mag;
}

__device__ __forceinline__ int32_t lut_e2m1_x2(
    G_CPTR(uint32_t) lut_e2m1,
    uint32_t state16) {
    const uint32_t word = lut_e2m1[state16 >> 3];
    const uint32_t nib = (word >> ((state16 & 7u) * 4u)) & 0xFu;
    return decode_e2m1_nib_x2(nib);
}

__device__ __forceinline__ float e4m3_byte_to_f32(uint8_t b) {
    const uint32_t mag = static_cast<uint32_t>(b) & 0x7Fu;
    if (mag == 0x7Fu) return 0.0f;
    const uint16_t raw_h = static_cast<uint16_t>(((static_cast<uint32_t>(b) & 0x80u) << 8) | (mag << 7));
    return hix2_h_bits2f(raw_h) * 256.0f;
}

__device__ __forceinline__ float lut_e4m3_f32(
    G_CPTR(uint8_t) lut_e4m3,
    uint32_t state16) {
    return e4m3_byte_to_f32(lut_e4m3[state16]);
}

__device__ __forceinline__ float ue8m0_to_f32(uint32_t exp_u8) {
    if (exp_u8 >= 255u) return 0.0f;
    if (exp_u8 == 0u) return __builtin_bit_cast(float, 0x00400000u);
    return __builtin_bit_cast(float, exp_u8 << 23);
}

// Extracts all 8 16-bit cyclic trellis windows for one Wave32 lane (0..31) inside
// a 16x16 tile packed as [8 * bits] uint32_t words (MSB-first stream matching
// trellismx_moe._unpack_native_tiles + _cyclic_states for bits in {2, 3, 4}).
template <bool UseNtView>
__device__ __forceinline__ void ring3_extract_lane_impl(
    G_CPTR(uint32_t) tile_u32,
    uint32_t lane,
    uint32_t bits,
    uint32_t wins[8],
    const hix2_kir::KirRawBufferView* view,
    uint32_t use_slc) {
    auto load_w = [&](uint32_t idx) __attribute__((always_inline)) -> uint32_t {
        if constexpr (UseNtView) {
            return hix2_kir::kir_load_u32_nt_view(tile_u32 + idx, *view, use_slc);
        } else {
            return tile_u32[idx];
        }
    };
    const uint32_t ring_sz = 8u * bits;
    const uint32_t b1 = (8u * lane + 257u) * bits;
    const uint32_t b0 = b1 - 16u;
    const uint32_t b2 = b1 + 7u * bits;
    const uint32_t i0 = b0 >> 5;
    const uint32_t i2 = (b2 - 1u) >> 5;
    const uint32_t span = i2 - i0;
    const uint32_t ia = (i0 >= ring_sz) ? (i0 - ring_sz) : i0;
    const uint32_t ib = (i2 >= ring_sz) ? (i2 - ring_sz) : i2;
    const uint32_t s2 = (i2 + 1u) * 32u - b2;

    if (span == 0u) {
        const uint32_t w = load_w(ia);
        #pragma unroll
        for (uint32_t j = 0u; j < 8u; ++j) {
            wins[j] = (w >> (s2 + (7u - j) * bits)) & 0xFFFFu;
        }
    } else if (span == 1u) {
        const uint64_t pair = (static_cast<uint64_t>(load_w(ia)) << 32) |
                              static_cast<uint64_t>(load_w(ib));
        #pragma unroll
        for (uint32_t j = 0u; j < 8u; ++j) {
            wins[j] = static_cast<uint32_t>(pair >> (s2 + (7u - j) * bits)) & 0xFFFFu;
        }
    } else {
        const uint32_t im_raw = i0 + 1u;
        const uint32_t im = (im_raw >= ring_sz) ? (im_raw - ring_sz) : im_raw;
        const uint64_t w_ia = static_cast<uint64_t>(load_w(ia));
        const uint64_t w_im = static_cast<uint64_t>(load_w(im));
        const uint64_t w_ib = static_cast<uint64_t>(load_w(ib));
        const uint64_t pair_hi = (w_im << 32) | w_ib;
        const uint64_t pair_lo = (w_ia << 32) | w_im;
        const uint32_t s2_lo = s2 + 4u * bits - 32u;
        #pragma unroll
        for (uint32_t j = 0u; j < 4u; ++j) {
            wins[j] = static_cast<uint32_t>(pair_lo >> (s2_lo + (3u - j) * bits)) & 0xFFFFu;
        }
        #pragma unroll
        for (uint32_t j = 4u; j < 8u; ++j) {
            wins[j] = static_cast<uint32_t>(pair_hi >> (s2 + (7u - j) * bits)) & 0xFFFFu;
        }
    }
}

__device__ __forceinline__ void ring3_extract_lane(
    G_CPTR(uint32_t) tile_u32,
    uint32_t lane,
    uint32_t bits,
    uint32_t wins[8]) {
    ring3_extract_lane_impl<false>(tile_u32, lane, bits, wins, nullptr, 0u);
}

__device__ __forceinline__ void ring3_extract_words_32(
    uint32_t w_ia,
    uint32_t w_im,
    uint32_t w_ib,
    uint32_t span,
    uint32_t s2,
    uint32_t bits,
    uint32_t wins[8]) {
    if (bits == 2u) {
        const uint32_t p32 = (span == 0u)
            ? (w_ia >> s2)
            : ((s2 == 0u) ? w_ib : ((w_ia << (32u - s2)) | (w_ib >> s2)));
        #pragma unroll
        for (uint32_t j = 0u; j < 8u; ++j) {
            wins[j] = (p32 >> ((7u - j) * 2u)) & 0xFFFFu;
        }
    } else if (bits == 3u) {
        uint32_t p_lo, p_hi;
        if (span == 0u) {
            p_lo = w_ia >> s2;
            p_hi = 0u;
        } else if (span == 1u) {
            p_lo = (s2 == 0u) ? w_ib : ((w_ia << (32u - s2)) | (w_ib >> s2));
            p_hi = w_ia >> s2;
        } else {
            p_lo = (s2 == 0u) ? w_ib : ((w_im << (32u - s2)) | (w_ib >> s2));
            p_hi = (s2 == 0u) ? w_im : ((w_ia << (32u - s2)) | (w_im >> s2));
        }
        wins[0] = ((p_lo >> 21u) | (p_hi << 11u)) & 0xFFFFu;
        wins[1] = ((p_lo >> 18u) | (p_hi << 14u)) & 0xFFFFu;
        wins[2] = (p_lo >> 15u) & 0xFFFFu;
        wins[3] = (p_lo >> 12u) & 0xFFFFu;
        wins[4] = (p_lo >> 9u) & 0xFFFFu;
        wins[5] = (p_lo >> 6u) & 0xFFFFu;
        wins[6] = (p_lo >> 3u) & 0xFFFFu;
        wins[7] = p_lo & 0xFFFFu;
    } else {
        if (span == 0u) {
            #pragma unroll
            for (uint32_t j = 0u; j < 8u; ++j) {
                wins[j] = (w_ia >> (s2 + (7u - j) * bits)) & 0xFFFFu;
            }
        } else if (span == 1u) {
            const uint64_t pair = (static_cast<uint64_t>(w_ia) << 32) | static_cast<uint64_t>(w_ib);
            #pragma unroll
            for (uint32_t j = 0u; j < 8u; ++j) {
                wins[j] = static_cast<uint32_t>(pair >> (s2 + (7u - j) * bits)) & 0xFFFFu;
            }
        } else {
            const uint64_t pair_hi = (static_cast<uint64_t>(w_im) << 32) | static_cast<uint64_t>(w_ib);
            const uint64_t pair_lo = (static_cast<uint64_t>(w_ia) << 32) | static_cast<uint64_t>(w_im);
            const uint32_t s2_lo = s2 + 4u * bits - 32u;
            #pragma unroll
            for (uint32_t j = 0u; j < 4u; ++j) {
                wins[j] = static_cast<uint32_t>(pair_lo >> (s2_lo + (3u - j) * bits)) & 0xFFFFu;
            }
            #pragma unroll
            for (uint32_t j = 4u; j < 8u; ++j) {
                wins[j] = static_cast<uint32_t>(pair_hi >> (s2 + (7u - j) * bits)) & 0xFFFFu;
            }
        }
    }
}

// Precomputed lane-only ring3 geometry (invariant across all K tiles).
struct Ring3LaneGeom {
    uint32_t ring_sz;
    uint32_t span;
    uint32_t ia;
    uint32_t im;
    uint32_t ib;
    uint32_t s2;
};

__device__ __forceinline__ Ring3LaneGeom ring3_lane_geom(uint32_t lane, uint32_t bits) {
    Ring3LaneGeom g;
    g.ring_sz = 8u * bits;
    const uint32_t b1 = (8u * lane + 257u) * bits;
    const uint32_t b0 = b1 - 16u;
    const uint32_t b2 = b1 + 7u * bits;
    const uint32_t i0 = b0 >> 5;
    const uint32_t i2 = (b2 - 1u) >> 5;
    g.span = i2 - i0;
    g.ia = (i0 >= g.ring_sz) ? (i0 - g.ring_sz) : i0;
    g.ib = (i2 >= g.ring_sz) ? (i2 - g.ring_sz) : i2;
    const uint32_t im_raw = i0 + 1u;
    g.im = (im_raw >= g.ring_sz) ? (im_raw - g.ring_sz) : im_raw;
    g.s2 = (i2 + 1u) * 32u - b2;
    return g;
}

// Packed lane-only ring3 geometry (1 VGPR instead of 5 across inner K-loops):
// bits 0..6: ia<<2, 7..13: im<<2, 14..20: ib<<2, 21..25: s2, 26..27: span.
__device__ __forceinline__ uint32_t ring3_lane_geom_pk(uint32_t lane, uint32_t bits) {
    const Ring3LaneGeom g = ring3_lane_geom(lane, bits);
    return (g.ia << 2) | (g.im << 9) | (g.ib << 16) | (g.s2 << 21) | (g.span << 26);
}

__device__ __forceinline__ uint32_t ring3_load_tw_nt(
    G_CPTR(uint32_t) tile_u32,
    uint32_t lane,
    uint32_t ring_sz,
    const hix2_kir::KirRawBufferView& view,
    uint32_t use_slc) {
    if (lane < ring_sz) {
        return hix2_kir::kir_load_u32_nt_view(tile_u32 + lane, view, use_slc);
    }
    return 0u;
}

__device__ __forceinline__ void ring3_extract_from_tw_pk(
    uint32_t tw,
    G_CPTR(uint32_t) tile_u32,
    uint32_t r3pk,
    uint32_t bits,
    uint32_t wins[8]) {
    const uint32_t ia_b = r3pk & 0x7Cu;
    const uint32_t im_b = (r3pk >> 7) & 0x7Cu;
    const uint32_t ib_b = (r3pk >> 14) & 0x7Cu;
    const uint32_t s2 = (r3pk >> 21) & 31u;
    const uint32_t span = r3pk >> 26;
#if defined(HIX2_RDNA)
    (void)tile_u32;
    const uint32_t w_ia = static_cast<uint32_t>(__builtin_amdgcn_ds_bpermute(static_cast<int>(ia_b), static_cast<int>(tw)));
    const uint32_t w_im = static_cast<uint32_t>(__builtin_amdgcn_ds_bpermute(static_cast<int>(im_b), static_cast<int>(tw)));
    const uint32_t w_ib = static_cast<uint32_t>(__builtin_amdgcn_ds_bpermute(static_cast<int>(ib_b), static_cast<int>(tw)));
#else
    (void)tw;
    const uint32_t w_ia = tile_u32[ia_b >> 2];
    const uint32_t w_im = tile_u32[im_b >> 2];
    const uint32_t w_ib = tile_u32[ib_b >> 2];
#endif
    ring3_extract_words_32(w_ia, w_im, w_ib, span, s2, bits, wins);
}

__device__ __forceinline__ void ring3_extract_from_tw(
    uint32_t tw,
    G_CPTR(uint32_t) tile_u32,
    const Ring3LaneGeom& g,
    uint32_t bits,
    uint32_t wins[8]) {
#if defined(HIX2_RDNA)
    (void)tile_u32;
    const uint32_t w_ia = static_cast<uint32_t>(__builtin_amdgcn_ds_bpermute(static_cast<int>(g.ia << 2), static_cast<int>(tw)));
    const uint32_t w_im = static_cast<uint32_t>(__builtin_amdgcn_ds_bpermute(static_cast<int>(g.im << 2), static_cast<int>(tw)));
    const uint32_t w_ib = static_cast<uint32_t>(__builtin_amdgcn_ds_bpermute(static_cast<int>(g.ib << 2), static_cast<int>(tw)));
#else
    (void)tw;
    const uint32_t w_ia = tile_u32[g.ia];
    const uint32_t w_im = tile_u32[g.im];
    const uint32_t w_ib = tile_u32[g.ib];
#endif
    ring3_extract_words_32(w_ia, w_im, w_ib, g.span, g.s2, bits, wins);
}

__device__ __forceinline__ void ring3_extract_lane_nt_pk(
    G_CPTR(uint32_t) tile_u32,
    uint32_t lane,
    uint32_t r3pk,
    uint32_t bits,
    uint32_t wins[8],
    const hix2_kir::KirRawBufferView& view,
    uint32_t use_slc) {
    const uint32_t tw = ring3_load_tw_nt(tile_u32, lane, bits << 3, view, use_slc);
    ring3_extract_from_tw_pk(tw, tile_u32, r3pk, bits, wins);
}

// Coalesced Wave32 tile load (1 uint32_t/lane for lanes 0..8*bits-1) + ds_bpermute broadcast.
// Eliminates 32-lane redundant uncoalesced tile fetches while preserving KirRawBufferView NT hints.
template <bool UseNtView>
__device__ __forceinline__ void ring3_extract_lane_shfl_impl(
    G_CPTR(uint32_t) tile_u32,
    uint32_t lane,
    uint32_t bits,
    uint32_t wins[8],
    const hix2_kir::KirRawBufferView* view,
    uint32_t use_slc) {
    const Ring3LaneGeom g = ring3_lane_geom(lane, bits);
    uint32_t tw = 0u;
    if constexpr (UseNtView) {
        tw = ring3_load_tw_nt(tile_u32, lane, g.ring_sz, *view, use_slc);
    } else if (lane < g.ring_sz) {
        tw = tile_u32[lane];
    }
    ring3_extract_from_tw(tw, tile_u32, g, bits, wins);
}

__device__ __forceinline__ void ring3_extract_lane_nt(
    G_CPTR(uint32_t) tile_u32,
    uint32_t lane,
    uint32_t bits,
    uint32_t wins[8],
    const hix2_kir::KirRawBufferView& view,
    uint32_t use_slc) {
    ring3_extract_lane_shfl_impl<true>(tile_u32, lane, bits, wins, &view, use_slc);
}

__device__ __forceinline__ void ring3_extract_lane_shfl(
    G_CPTR(uint32_t) tile_u32,
    uint32_t lane,
    uint32_t bits,
    uint32_t wins[8]) {
    ring3_extract_lane_shfl_impl<false>(tile_u32, lane, bits, wins, nullptr, 0u);
}

// Compact per-row CSF metadata (3 VGPRs instead of 9 across inner K-loops):
// info bits 0..7: base, 8..9: base_shift, 10: has_exc, 11: is_flat.
struct CsfRowMeta {
    uint32_t info;
    union {
        G_CPTR(uint32_t) bp_row;
        G_CPTR(uint8_t) flat_row;
    } ptr;

    __device__ __forceinline__ uint32_t base() const { return info & 0xFFu; }
    __device__ __forceinline__ uint32_t base_shift() const { return (info >> 8) & 3u; }
    __device__ __forceinline__ bool has_exc() const { return (info & (1u << 10)) != 0u; }
    __device__ __forceinline__ bool is_flat() const { return (info & (1u << 11)) != 0u; }
};

__device__ __forceinline__ CsfRowMeta csf_load_row_meta(
    const Hix2Ds41TrellisDesc& desc,
    uint32_t row) {
    CsfRowMeta m{};
    G_CPTR(uint8_t) bases = reinterpret_cast<G_CPTR(uint8_t)>(desc.scale_base_va);
    const uint32_t base = static_cast<uint32_t>(bases[row]);
    if ((desc.flags & HIX2_TRELLIS_FLAG_CSF) == 0u) {
        m.info = base | (1u << 11);
        m.ptr.flat_row = reinterpret_cast<G_CPTR(uint8_t)>(desc.scale_meta_va) +
                         static_cast<uint64_t>(row) * (desc.k_cols >> 5);
        return m;
    }
    G_CPTR(uint8_t) metas = reinterpret_cast<G_CPTR(uint8_t)>(desc.scale_meta_va);
    const uint32_t meta = (metas != nullptr) ? static_cast<uint32_t>(metas[row]) : 0u;
    const uint32_t has_exc_bit = ((meta & 0x80u) != 0u && desc.exc_row_off_va != 0ull) ? (1u << 10) : 0u;
    m.info = base | ((meta & 3u) << 8) | has_exc_bit;
    m.ptr.bp_row = reinterpret_cast<G_CPTR(uint32_t)>(desc.scale_bp_va) +
                   static_cast<uint64_t>(row) * desc.bp_words;
    return m;
}

__device__ __forceinline__ uint32_t csf_load_bp_word(const CsfRowMeta& m, uint32_t wi) {
    return m.is_flat() ? 0u : m.ptr.bp_row[wi];
}

__device__ __forceinline__ uint32_t csf_block_shift_meta_cached(
    const Hix2Ds41TrellisDesc& desc,
    const CsfRowMeta& m,
    uint32_t row,
    uint32_t col32,
    uint32_t bp_word) {
    if (m.is_flat()) {
        const uint32_t exp_v = static_cast<uint32_t>(m.ptr.flat_row[col32]);
        return (exp_v >= m.base()) ? (exp_v - m.base()) : 0u;
    }
    if (m.has_exc()) {
        G_CPTR(uint32_t) exc_off = reinterpret_cast<G_CPTR(uint32_t)>(desc.exc_row_off_va);
        G_CPTR(uint16_t) exc_col = reinterpret_cast<G_CPTR(uint16_t)>(desc.exc_col_va);
        uint32_t lo = exc_off[row];
        uint32_t hi = exc_off[row + 1u];
        while (lo < hi) {
            const uint32_t mid = (lo + hi) >> 1;
            const uint32_t c = static_cast<uint32_t>(exc_col[mid]);
            if (c == col32) {
                const uint32_t exp_v = static_cast<uint32_t>(reinterpret_cast<G_CPTR(uint8_t)>(desc.exc_exp_va)[mid]);
                return (exp_v >= m.base()) ? (exp_v - m.base()) : 0u;
            }
            if (c < col32) lo = mid + 1u;
            else hi = mid;
        }
    }
    return m.base_shift() + ((bp_word >> (col32 & 31u)) & 1u);
}

__device__ __forceinline__ uint32_t csf_block_shift_meta_bp(
    const Hix2Ds41TrellisDesc& desc,
    const CsfRowMeta& m,
    uint32_t row,
    uint32_t col32,
    uint32_t& bp_idx,
    uint32_t& bp_word) {
    if (!m.is_flat()) {
        const uint32_t wi = col32 >> 5;
        if (wi != bp_idx) {
            bp_idx = wi;
            bp_word = m.ptr.bp_row[wi];
        }
    }
    return csf_block_shift_meta_cached(desc, m, row, col32, bp_word);
}

__device__ __forceinline__ uint32_t csf_block_shift_meta(
    const Hix2Ds41TrellisDesc& desc,
    const CsfRowMeta& m,
    uint32_t row,
    uint32_t col32) {
    const uint32_t bp_word = m.is_flat() ? 0u : m.ptr.bp_row[col32 >> 5];
    return csf_block_shift_meta_cached(desc, m, row, col32, bp_word);
}

// Look up CSF shift (exp[r, col32] - eff_base[r]) for k2/k3; falls back to rare CSR exception table only if meta bit 7 is set.
__device__ __forceinline__ uint32_t csf_block_exp(
    const Hix2Ds41TrellisDesc& desc,
    uint32_t row,
    uint32_t col32) {
    if ((desc.flags & HIX2_TRELLIS_FLAG_CSF) == 0u) {
        G_CPTR(uint8_t) sc = reinterpret_cast<G_CPTR(uint8_t)>(desc.scale_meta_va);
        return static_cast<uint32_t>(sc[static_cast<uint64_t>(row) * (desc.k_cols >> 5) + col32]);
    }
    G_CPTR(uint8_t) bases = reinterpret_cast<G_CPTR(uint8_t)>(desc.scale_base_va);
    G_CPTR(uint8_t) metas = reinterpret_cast<G_CPTR(uint8_t)>(desc.scale_meta_va);
    G_CPTR(uint32_t) bps = reinterpret_cast<G_CPTR(uint32_t)>(desc.scale_bp_va);
    const uint32_t base = static_cast<uint32_t>(bases[row]);
    const uint32_t meta = (metas != nullptr) ? static_cast<uint32_t>(metas[row]) : 0u;
    if ((meta & 0x80u) != 0u && desc.exc_row_off_va != 0ull) {
        G_CPTR(uint32_t) exc_off = reinterpret_cast<G_CPTR(uint32_t)>(desc.exc_row_off_va);
        G_CPTR(uint16_t) exc_col = reinterpret_cast<G_CPTR(uint16_t)>(desc.exc_col_va);
        G_CPTR(uint8_t) exc_exp = reinterpret_cast<G_CPTR(uint8_t)>(desc.exc_exp_va);
        const uint32_t e0 = exc_off[row];
        const uint32_t e1 = exc_off[row + 1u];
        for (uint32_t i = e0; i < e1; ++i) {
            if (static_cast<uint32_t>(exc_col[i]) == col32) {
                return static_cast<uint32_t>(exc_exp[i]);
            }
        }
    }
    const uint32_t bp_word = bps[static_cast<uint64_t>(row) * desc.bp_words + (col32 >> 5)];
    const uint32_t bit = (bp_word >> (col32 & 31u)) & 1u;
    return base + (meta & 3u) + bit;
}

__device__ __forceinline__ uint32_t csf_block_shift(
    const Hix2Ds41TrellisDesc& desc,
    uint32_t row,
    uint32_t col32) {
    G_CPTR(uint8_t) bases = reinterpret_cast<G_CPTR(uint8_t)>(desc.scale_base_va);
    const uint32_t base = static_cast<uint32_t>(bases[row]);
    const uint32_t exp_v = csf_block_exp(desc, row, col32);
    return (exp_v >= base) ? (exp_v - base) : 0u;
}

// Pure Wave32 register H128/sqrt(128): lane (0..31) owns consecutive 4 floats [4*lane .. +3].
__device__ __forceinline__ void h128_wave_inplace(float v[4], uint32_t lane) {
    const float a0 = v[0] + v[1];
    const float a1 = v[0] - v[1];
    const float a2 = v[2] + v[3];
    const float a3 = v[2] - v[3];
    v[0] = a0 + a2;
    v[1] = a1 + a3;
    v[2] = a0 - a2;
    v[3] = a1 - a3;

    auto step = [&](int mask, bool is_hi) __attribute__((always_inline)) {
        const float s_sgn = is_hi ? -1.0f : 1.0f;
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            float p = 0.0f;
            if (mask == 1) p = hix2_shfl_xor_f32<1>(v[i]);
            else if (mask == 2) p = hix2_shfl_xor_f32<2>(v[i]);
            else if (mask == 4) p = hix2_shfl_xor_f32<4>(v[i]);
            else if (mask == 8) p = hix2_shfl_xor_f32<8>(v[i]);
            else p = hix2_shfl_xor_f32<16>(v[i]);
            v[i] = is_hi ? (p - v[i]) : (v[i] + p);
            (void)s_sgn;
        }
    };
    step(1, (lane & 1u) != 0u);
    step(2, (lane & 2u) != 0u);
    step(4, (lane & 4u) != 0u);
    step(8, (lane & 8u) != 0u);
    step(16, (lane & 16u) != 0u);

    const float inv = 1.0f / kSqrt128;
    #pragma unroll
    for (int i = 0; i < 4; ++i) v[i] *= inv;
}

// CTA-wide H512/sqrt(512) using 256 threads, each holding 2 consecutive floats [2*tid, 2*tid+1].
// Uses 2 KiB shared buffer s512[512]. Leaves transformed elements in s512[0..511].
__device__ __forceinline__ void h512_block_to_lds(
    float v0,
    float v1,
    float* s512,
    uint32_t tid) {
    const float t0 = v0 + v1;
    const float t1 = v0 - v1;
    float q0 = t0;
    float q1 = t1;
    const uint32_t lane = tid & 31u;

    auto wstep = [&](int mask, bool is_hi) __attribute__((always_inline)) {
        float p0 = 0.0f, p1 = 0.0f;
        if (mask == 1) { p0 = hix2_shfl_xor_f32<1>(q0); p1 = hix2_shfl_xor_f32<1>(q1); }
        else if (mask == 2) { p0 = hix2_shfl_xor_f32<2>(q0); p1 = hix2_shfl_xor_f32<2>(q1); }
        else if (mask == 4) { p0 = hix2_shfl_xor_f32<4>(q0); p1 = hix2_shfl_xor_f32<4>(q1); }
        else if (mask == 8) { p0 = hix2_shfl_xor_f32<8>(q0); p1 = hix2_shfl_xor_f32<8>(q1); }
        else { p0 = hix2_shfl_xor_f32<16>(q0); p1 = hix2_shfl_xor_f32<16>(q1); }
        q0 = is_hi ? (p0 - q0) : (q0 + p0);
        q1 = is_hi ? (p1 - q1) : (q1 + p1);
    };
    wstep(1, (lane & 1u) != 0u);
    wstep(2, (lane & 2u) != 0u);
    wstep(4, (lane & 4u) != 0u);
    wstep(8, (lane & 8u) != 0u);
    wstep(16, (lane & 16u) != 0u);

    s512[tid * 2u + 0u] = q0;
    s512[tid * 2u + 1u] = q1;
    __syncthreads();

    #pragma unroll
    for (uint32_t stride = 64u; stride <= 256u; stride <<= 1) {
        const uint32_t blk = stride << 1;
        const uint32_t idx = (tid / stride) * blk + (tid % stride);
        const float a = s512[idx];
        const float b = s512[idx + stride];
        s512[idx] = a + b;
        s512[idx + stride] = a - b;
        __syncthreads();
    }

    const float inv = 1.0f / kSqrt512;
    s512[tid * 2u + 0u] *= inv;
    s512[tid * 2u + 1u] *= inv;
    __syncthreads();
}

} // namespace hix2_trellismx
