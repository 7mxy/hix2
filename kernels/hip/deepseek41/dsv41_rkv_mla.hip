// DeepSeek-V4.1 Sparse MLA with HI2-KV Rotated Compressed KV Cache
// (hi2-8b, hi2-6b, hi2-5b u5, hi2-4b, and hi4-kv Q8xK4 via 2x dot8 on RDNA2 / sdot4 fallback).
//
// Strictly address_space(1) global pointers (zero flat_* ops), zero raw arch #ifdefs,
// double-buffered 8-key LDS tile (<= 10 KiB LDS, 1 barrier/tile), zero scratch,
// 1 Wave32/head (8 heads/CTA, 16 dims/lane = 4 blocks x 4 contiguous elems/lane).
//
// 6-fix speed architecture:
//   1. 1 Wave32/head (8 heads/CTA) — 2x less HBM KV traffic, zero cross-wave dot barrier.
//   2. Single-pass decode per key — decoded k stays in registers from Q.K through P.V.
//   3. Double-buffered LDS + software-pipelined uint4 register prefetch — 1 barrier/8 keys.
//   4. Vectorized uint16/uint32 LDS loads + v_dot2_f32_f16 (hi2-*), plus for hi4-kv:
//      exact Q8xK4 via 2x v_dot8_i32_i4 (has_dot8_i4: RDNA2 gfx1030/gfx1031, zero K unpack)
//      and v_dot4_i32_i8 fallback (RDNA1 gfx101x / RDNA3 gfx1100; RDNA3/4 use wmma_i4 elsewhere).
//   5. S4 sink_rows <= 4 hoisted into exact FP16 Phase 1 before the single FWHT-32 basis change.
//   6. Q packed as half2 (8 VGPRs) -> <= 64 VGPRs (16w/simd on gfx1030/gfx1100).

#include "deepseek41/hix2_deepseek41_abi.h"
#include "hix2_kir_mall.h"
#include "hix2_kir_rkv.h"

namespace {

constexpr uint32_t kRkvTileKeys = 8u;
constexpr uint32_t kRkvMaxSinkRows = 4u;
constexpr uint32_t kRkvF16RowU32 = 256u; // 1024 B/row for Phase 1 SWA (head_dim <= 512)

constexpr float kRkvLog2e = 1.4426950408889634f;
constexpr float kRkvLn2 = 0.6931471805599453f;

__device__ __forceinline__ float rkv_exp2_f32(float x) {
#if defined(__HIP_DEVICE_COMPILE__)
    return __builtin_amdgcn_exp2f(x);
#else
    return exp2f(x);
#endif
}

__device__ __forceinline__ float rkv_exp_f32(float x) {
    return rkv_exp2_f32(x * kRkvLog2e);
}

__device__ __forceinline__ uint32_t rkv_mla_k_pe_off(uint32_t kv_mode, uint32_t c_dim) {
    const uint32_t c_bytes = hix2_kir::rkv_record_bytes(kv_mode, c_dim);
    return (c_bytes + 15u) & ~15u;
}

__device__ __forceinline__ bool rkv_mla_valid_geom(uint32_t head_dim, uint32_t rope_dim, uint32_t kv_mode) {
    if (head_dim == 0u || head_dim > 512u || rope_dim >= head_dim) return false;
    const uint32_t c_dim = head_dim - rope_dim;
    if ((c_dim & 63u) != 0u || (rope_dim & 31u) != 0u) return false;
    const uint32_t bits = hix2_kir::rkv_mode_bits(kv_mode);
    return (bits == 8u || bits == 6u || bits == 5u || bits == 4u);
}

template <uint32_t Bits>
__device__ __forceinline__ constexpr uint32_t rkv_mode_for_bits() {
    return (Bits == 8u) ? HIX2_KV_MODE_HI2_8B
         : (Bits == 6u) ? HIX2_KV_MODE_HI2_6B
         : (Bits == 5u) ? HIX2_KV_MODE_HI2_5B
                        : HIX2_KV_MODE_HI2_4B;
}

// Compile-time LDS row stride in uint32 words for head_dim=512, rope_dim=64 (c_dim=448):
//   8b -> 608 B (152 u32), 6b -> 496 B (124 u32), 5b -> 448 B (112 u32), 4b -> 384 B (96 u32).
template <uint32_t Bits>
__device__ __forceinline__ constexpr uint32_t rkv_lds_row_u32() {
    return (Bits == 8u) ? 152u : (Bits == 6u) ? 124u : (Bits == 5u) ? 112u : 96u;
}

__device__ __forceinline__ uint32_t rkv_pack_h2(float a, float b) {
    return static_cast<uint32_t>(hix2_f2h_bits(a)) |
           (static_cast<uint32_t>(hix2_f2h_bits(b)) << 16);
}

__device__ __forceinline__ uint32_t rkv_pack_i8x4_raw(int32_t k0, int32_t k1, int32_t k2, int32_t k3) {
    return (static_cast<uint32_t>(k0) & 0xFFu) |
           ((static_cast<uint32_t>(k1) & 0xFFu) << 8) |
           ((static_cast<uint32_t>(k2) & 0xFFu) << 16) |
           ((static_cast<uint32_t>(k3) & 0xFFu) << 24);
}

__device__ __forceinline__ float rkv_dot2_h2(uint32_t a, uint32_t b, float acc) {
    return hix2_dot2_u32(a, b, acc);
}

// Exact bit-identical FWHT-32 for 4 contiguous elements/lane (8 lanes/group, 3 shuffles).
// Matches hix2_kir::rkv_fwht32_fwd / rkv_fwht32_inv bit-for-bit.
__device__ __forceinline__ void rkv_fwht32_b4(float& x0, float& x1, float& x2, float& x3, uint32_t lane) {
    float a0 = x0 + x1, a1 = x0 - x1;
    float a2 = x2 + x3, a3 = x2 - x3;
    x0 = a0 + a2; x1 = a1 + a3;
    x2 = a0 - a2; x3 = a1 - a3;

    float p0 = hix2_kir::shfl_xor_f32<1>(x0), p1 = hix2_kir::shfl_xor_f32<1>(x1);
    float p2 = hix2_kir::shfl_xor_f32<1>(x2), p3 = hix2_kir::shfl_xor_f32<1>(x3);
    const bool s4 = (lane & 1u) != 0u;
    x0 = s4 ? (p0 - x0) : (x0 + p0); x1 = s4 ? (p1 - x1) : (x1 + p1);
    x2 = s4 ? (p2 - x2) : (x2 + p2); x3 = s4 ? (p3 - x3) : (x3 + p3);

    p0 = hix2_kir::shfl_xor_f32<2>(x0); p1 = hix2_kir::shfl_xor_f32<2>(x1);
    p2 = hix2_kir::shfl_xor_f32<2>(x2); p3 = hix2_kir::shfl_xor_f32<2>(x3);
    const bool s8 = (lane & 2u) != 0u;
    x0 = s8 ? (p0 - x0) : (x0 + p0); x1 = s8 ? (p1 - x1) : (x1 + p1);
    x2 = s8 ? (p2 - x2) : (x2 + p2); x3 = s8 ? (p3 - x3) : (x3 + p3);

    p0 = hix2_kir::shfl_xor_f32<4>(x0); p1 = hix2_kir::shfl_xor_f32<4>(x1);
    p2 = hix2_kir::shfl_xor_f32<4>(x2); p3 = hix2_kir::shfl_xor_f32<4>(x3);
    const bool s16 = (lane & 4u) != 0u;
    x0 = (s16 ? (p0 - x0) : (x0 + p0)) * hix2_kir::kRkvInvSqrt32;
    x1 = (s16 ? (p1 - x1) : (x1 + p1)) * hix2_kir::kRkvInvSqrt32;
    x2 = (s16 ? (p2 - x2) : (x2 + p2)) * hix2_kir::kRkvInvSqrt32;
    x3 = (s16 ? (p3 - x3) : (x3 + p3)) * hix2_kir::kRkvInvSqrt32;
}

__device__ __forceinline__ void rkv_flip_signs_b4(float& x0, float& x1, float& x2, float& x3, uint32_t g, uint32_t lane) {
    const uint32_t w = hix2_kir::rkv_sign_word(g) >> ((lane & 7u) * 4u);
    x0 = __uint_as_float(__float_as_uint(x0) ^ (((w >> 0) & 1u) << 31));
    x1 = __uint_as_float(__float_as_uint(x1) ^ (((w >> 1) & 1u) << 31));
    x2 = __uint_as_float(__float_as_uint(x2) ^ (((w >> 2) & 1u) << 31));
    x3 = __uint_as_float(__float_as_uint(x3) ^ (((w >> 3) & 1u) << 31));
}

__device__ __forceinline__ void rkv_fwht32_fwd_b4(float& x0, float& x1, float& x2, float& x3, uint32_t g, uint32_t lane) {
    rkv_flip_signs_b4(x0, x1, x2, x3, g, lane);
    rkv_fwht32_b4(x0, x1, x2, x3, lane);
}

__device__ __forceinline__ void rkv_fwht32_inv_b4(float& x0, float& x1, float& x2, float& x3, uint32_t g, uint32_t lane) {
    rkv_fwht32_b4(x0, x1, x2, x3, lane);
    rkv_flip_signs_b4(x0, x1, x2, x3, g, lane);
}

// Decode 4 contiguous elements (t = lane & 7, e = 4*t + {0..3}) in group `g` from LDS row buffer
// as signed int8x4 (for dot4/ubyte P.V) + f32 scale `k_sc`.
template <uint32_t Bits>
__device__ __forceinline__ void rkv_decode_x4_i8_lds(
    const uint8_t* rec, uint32_t g, uint32_t t, uint32_t c_dim,
    uint32_t& out_i8x4, float& out_sc) {
    if constexpr (Bits == 8u) {
        out_i8x4 = *reinterpret_cast<const uint32_t*>(rec + g * 32u + t * 4u);
        out_sc = hix2_h_bits2f(reinterpret_cast<const uint16_t*>(rec + c_dim)[g]);
        return;
    }
    const uint32_t lo_bytes = c_dim >> 1;
    const uint16_t pk = *reinterpret_cast<const uint16_t*>(rec + g * 16u + t * 2u);
    uint32_t u0 = pk & 15u;
    uint32_t u1 = (pk >> 4) & 15u;
    uint32_t u2 = (pk >> 8) & 15u;
    uint32_t u3 = (pk >> 12) & 15u;
    int32_t q0, q1, q2, q3;
    uint32_t scale_off = lo_bytes;
    if constexpr (Bits == 6u) {
        const uint32_t hw = reinterpret_cast<const uint32_t*>(rec + lo_bytes)[g * 2u + (t >> 2)];
        const uint32_t hi16 = ((t & 1u) != 0u) ? (hw >> 16) : (hw & 0xFFFFu);
        const uint32_t sh = ((t >> 1) & 1u) * 4u;
        u0 |= ((hi16 >> (sh + 0u)) & 3u) << 4;
        u1 |= ((hi16 >> (sh + 2u)) & 3u) << 4;
        u2 |= ((hi16 >> (sh + 8u)) & 3u) << 4;
        u3 |= ((hi16 >> (sh + 10u)) & 3u) << 4;
        q0 = (u0 >= 32u) ? (static_cast<int32_t>(u0) - 64) : static_cast<int32_t>(u0);
        q1 = (u1 >= 32u) ? (static_cast<int32_t>(u1) - 64) : static_cast<int32_t>(u1);
        q2 = (u2 >= 32u) ? (static_cast<int32_t>(u2) - 64) : static_cast<int32_t>(u2);
        q3 = (u3 >= 32u) ? (static_cast<int32_t>(u3) - 64) : static_cast<int32_t>(u3);
        scale_off = lo_bytes + (c_dim >> 2);
    } else if constexpr (Bits == 5u) {
        const uint32_t m4 = (reinterpret_cast<const uint32_t*>(rec + lo_bytes)[g] >> (t * 4u)) & 15u;
        u0 |= ((m4 >> 0) & 1u) << 4;
        u1 |= ((m4 >> 1) & 1u) << 4;
        u2 |= ((m4 >> 2) & 1u) << 4;
        u3 |= ((m4 >> 3) & 1u) << 4;
        q0 = (u0 >= 16u) ? (static_cast<int32_t>(u0) - 32) : static_cast<int32_t>(u0);
        q1 = (u1 >= 16u) ? (static_cast<int32_t>(u1) - 32) : static_cast<int32_t>(u1);
        q2 = (u2 >= 16u) ? (static_cast<int32_t>(u2) - 32) : static_cast<int32_t>(u2);
        q3 = (u3 >= 16u) ? (static_cast<int32_t>(u3) - 32) : static_cast<int32_t>(u3);
        scale_off = lo_bytes + (c_dim >> 3);
    } else {
        q0 = (u0 >= 8u) ? (static_cast<int32_t>(u0) - 16) : static_cast<int32_t>(u0);
        q1 = (u1 >= 8u) ? (static_cast<int32_t>(u1) - 16) : static_cast<int32_t>(u1);
        q2 = (u2 >= 8u) ? (static_cast<int32_t>(u2) - 16) : static_cast<int32_t>(u2);
        q3 = (u3 >= 8u) ? (static_cast<int32_t>(u3) - 16) : static_cast<int32_t>(u3);
    }
    out_i8x4 = rkv_pack_i8x4_raw(q0, q1, q2, q3);
    out_sc = hix2_h_bits2f(reinterpret_cast<const uint16_t*>(rec + scale_off)[g]);
}

// Convert decoded signed int8x4 + midrise bias + scale into packed half2 pair (uint2) for exact dot2/P.V.
template <uint32_t Bits>
__device__ __forceinline__ uint2 rkv_i8x4_to_h2_pair(uint32_t kw, float sc) {
    constexpr float kBias = (Bits == 8u) ? 0.0f : 0.5f;
    const uint32_t kwu = kw ^ 0x80808080u;
    const float b_off = kBias - 128.0f;
    const float v0 = (static_cast<float>(kwu & 0xFFu) + b_off) * sc;
    const float v1 = (static_cast<float>((kwu >> 8) & 0xFFu) + b_off) * sc;
    const float v2 = (static_cast<float>((kwu >> 16) & 0xFFu) + b_off) * sc;
    const float v3 = (static_cast<float>(kwu >> 24) + b_off) * sc;
    return make_uint2(rkv_pack_h2(v0, v1), rkv_pack_h2(v2, v3));
}

} // namespace

// Quantize compressed FP16 MLA rows into HI2-KV records (keeping k_pe exact FP16)
// and copy rows [0..3] verbatim into sink_f16_va (S4 exact FP16 protection).
// Grid: (n_rows, ceil((head_dim / 32) / 8), 1), Block: (256, 1, 1) (8 Wave32 groups/CTA).
extern "C" __global__ __launch_bounds__(256)
void hix2_ds41_kv_quant_rkv(Hix2Ds41KvQuantRkvArgs a) {
    const uint32_t row = blockIdx.x;
    const uint32_t wave = threadIdx.x >> 5;
    const uint32_t lane = threadIdx.x & 31u;
    const uint32_t g = blockIdx.y * 8u + wave;

    if (row >= a.n_rows || !rkv_mla_valid_geom(a.head_dim, a.rope_dim, a.kv_mode)) return;
    const uint32_t c_dim = a.head_dim - a.rope_dim;
    const uint32_t c_grp = c_dim >> 5;
    const uint32_t pe_grp = a.rope_dim >> 5;
    const uint32_t n_grp = c_grp + pe_grp;
    if (g >= n_grp) return;

    const uint32_t src_stride = (a.src_stride > 0u) ? a.src_stride : a.head_dim;
    const uint32_t k_pe_off = rkv_mla_k_pe_off(a.kv_mode, c_dim);
    const uint32_t min_rb = k_pe_off + a.rope_dim * 2u;
    const uint32_t row_bytes = (a.row_bytes >= min_rb) ? a.row_bytes : min_rb;

    const uint64_t src_off = static_cast<uint64_t>(row) * src_stride + g * 32u + lane;
    const uint16_t x_bits = reinterpret_cast<G_CPTR(uint16_t)>(a.src_f16_va)[src_off];

    const uint32_t logical_row = a.row_start + row;
    if (a.sink_f16_va != 0ull && logical_row < kRkvMaxSinkRows) {
        reinterpret_cast<G_PTR(uint16_t)>(a.sink_f16_va)[
            static_cast<uint64_t>(logical_row) * a.head_dim + g * 32u + lane] = x_bits;
    }

    G_PTR(uint8_t) dst_rec = reinterpret_cast<G_PTR(uint8_t)>(a.dst_rkv_va) +
        static_cast<uint64_t>(row) * row_bytes;
    if (g < c_grp) {
        const float x = hix2_h_bits2f(x_bits);
        const float y = hix2_kir::rkv_fwht32_fwd(x, lane, g);
        hix2_kir::rkv_encode_group32(y, lane, g, c_dim, a.kv_mode, dst_rec);
    } else {
        const uint32_t pe_off_elems = (g - c_grp) * 32u + lane;
        reinterpret_cast<G_PTR(uint16_t)>(dst_rec + k_pe_off)[pe_off_elems] = x_bits;
    }
}

// Vectorized 1-row/CTA encoder for hi2-8b MLA (head_dim=512, rope_dim=64, c_dim=448, 608 B/row).
// 4 Wave32/CTA (16 groups = 512 dims), 4 elems/lane uint2 coalesced load, 3-shuffle FWHT-32 b4,
// coalesced uint32_t store, 0 B LDS, 0 barriers. Bit-identical to hix2_ds41_kv_quant_rkv.
// Grid: (n_rows, 1, 1), Block: (128, 1, 1).
extern "C" __global__ __launch_bounds__(128)
void hix2_ds41_kv_quant_rkv_8b(Hix2Ds41KvQuantRkvArgs a) {
    constexpr uint32_t kHeadDim = 512u;
    constexpr uint32_t kRopeDim = 64u;
    constexpr uint32_t kCDim = 448u;
    constexpr uint32_t kCGrp = 14u;
    constexpr uint32_t kPeOff = 480u;
    constexpr uint32_t kRowBytes = 608u;

    const uint32_t row = blockIdx.x;
    if (row >= a.n_rows || a.head_dim != kHeadDim || a.rope_dim != kRopeDim) return;
    if (a.kv_mode != HIX2_KV_MODE_HI2_8B || (a.row_bytes != 0u && a.row_bytes != kRowBytes)) return;

    const uint32_t wave = threadIdx.x >> 5;
    const uint32_t lane = threadIdx.x & 31u;
    const uint32_t g_in_w = lane >> 3;
    const uint32_t t = lane & 7u;
    const uint32_t g = wave * 4u + g_in_w;
    const uint32_t elem = g * 32u + t * 4u;

    const uint32_t src_stride = (a.src_stride > 0u) ? a.src_stride : kHeadDim;
    const uint2 v = *reinterpret_cast<G_CPTR(uint2)>(
        reinterpret_cast<G_CPTR(uint16_t)>(a.src_f16_va) + static_cast<uint64_t>(row) * src_stride + elem);

    const uint32_t logical_row = a.row_start + row;
    if (a.sink_f16_va != 0ull && logical_row < kRkvMaxSinkRows) {
        *reinterpret_cast<G_PTR(uint2)>(
            reinterpret_cast<G_PTR(uint16_t)>(a.sink_f16_va) + static_cast<uint64_t>(logical_row) * kHeadDim + elem) = v;
    }

    G_PTR(uint8_t) dst_rec = reinterpret_cast<G_PTR(uint8_t)>(a.dst_rkv_va) + static_cast<uint64_t>(row) * kRowBytes;
    if (g < kCGrp) {
        float x0, x1, x2, x3;
        hix2_unpack_h2_word(v.x, x0, x1);
        hix2_unpack_h2_word(v.y, x2, x3);
        rkv_fwht32_fwd_b4(x0, x1, x2, x3, g, lane);
        float am = fmaxf(fmaxf(fabsf(x0), fabsf(x1)), fmaxf(fabsf(x2), fabsf(x3)));
        am = fmaxf(am, hix2_kir::shfl_xor_f32<1>(am));
        am = fmaxf(am, hix2_kir::shfl_xor_f32<2>(am));
        am = fmaxf(am, hix2_kir::shfl_xor_f32<4>(am));
        const float sf = fminf(fmaxf(am * (1.0f / 127.0f), 1.0e-8f), 65504.0f / 127.0f);
        const uint16_t sh = hix2_f2h_bits(sf);
        const float s = hix2_h_bits2f(sh);
        const float inv = (s > 0.0f) ? (1.0f / s) : 0.0f;
        const int32_t q0 = min(127, max(-127, static_cast<int32_t>(rintf(x0 * inv))));
        const int32_t q1 = min(127, max(-127, static_cast<int32_t>(rintf(x1 * inv))));
        const int32_t q2 = min(127, max(-127, static_cast<int32_t>(rintf(x2 * inv))));
        const int32_t q3 = min(127, max(-127, static_cast<int32_t>(rintf(x3 * inv))));
        *reinterpret_cast<G_PTR(uint32_t)>(dst_rec + elem) = rkv_pack_i8x4_raw(q0, q1, q2, q3);
        if (t == 0u) {
            reinterpret_cast<G_PTR(uint16_t)>(dst_rec + kCDim)[g] = sh;
        }
    } else {
        *reinterpret_cast<G_PTR(uint2)>(dst_rec + kPeOff + ((g - kCGrp) * 32u + t * 4u) * 2u) = v;
    }
}

// 1-Wave32/head, 8-head/CTA double-buffered Split-K Sparse MLA reader for HI2-KV / HI4-KV.
// UseSdot4 = false -> exact v_dot2_f32_f16 (hi2-8b/6b/5b/4b).
// UseSdot4 = true  -> exact Q8 x K4 via 2x kir_dot8_i4 when has_dot8_i4 (RDNA2 gfx1030/gfx1031),
//                     else v_dot4_i32_i8 fallback (gfx1011/gfx1100), both with hi4_sa_sum bias.
// Grid: (ceil(n_heads / 8), m_tokens, split_k), Block: (256, 1, 1).
template <uint32_t Bits, bool UseSdot4>
__device__ __forceinline__ void rkv_sparse_mla_mqa8_impl(const Hix2Ds41SparseMlaRkvArgs& a) {
    constexpr uint32_t kMode = rkv_mode_for_bits<Bits>();
    constexpr uint32_t kRowU32 = rkv_lds_row_u32<Bits>();
    constexpr bool kUseDot8Q8K4 = (UseSdot4 && Bits == 4u && hix2_kir::kTargetArch.has_dot8_i4);
    constexpr float kMidBias = (Bits == 8u) ? 0.0f : 0.5f;
    constexpr float kPVBias = kUseDot8Q8K4 ? (kMidBias - 8.0f) : (kMidBias - 128.0f);

    const uint32_t wave = threadIdx.x >> 5;
    const uint32_t lane = threadIdx.x & 31u;
    const uint32_t g_in_b = lane >> 3;
    const uint32_t t = lane & 7u;
    const uint32_t head = blockIdx.x * 8u + wave;
    const uint32_t m = blockIdx.y;
    const uint32_t sp = blockIdx.z;
    const uint32_t split_k = (a.split_k > 0u) ? a.split_k : 1u;

    if (m >= a.m_tokens || sp >= split_k) return;
    const bool active = (head < a.n_heads);

    const uint32_t c_dim = a.head_dim - a.rope_dim;
    const uint32_t c_grp = c_dim >> 5;
    const uint32_t k_pe_off = rkv_mla_k_pe_off(kMode, c_dim);
    const uint32_t min_rb = k_pe_off + a.rope_dim * 2u;
    const uint32_t row_bytes = (a.row_bytes >= min_rb) ? a.row_bytes : min_rb;
    const uint32_t row_u4 = row_bytes >> 4;
    const uint32_t fp16_u4 = a.head_dim >> 3;
    const bool fast_rkv_lds = (row_u4 <= (kRowU32 >> 2)) && ((a.main_kv_va & 15ull) == 0ull);

    const uint32_t cur_pos = a.start_pos + m;
    const uint32_t swa_count = ((cur_pos + 1u) < a.window_cap) ? (cur_pos + 1u) : a.window_cap;
    const uint32_t swa_first = cur_pos + 1u - swa_count;

    G_CPTR(int32_t) sel_ptr = (a.selected_va != 0ull)
        ? (reinterpret_cast<G_CPTR(int32_t)>(a.selected_va) + static_cast<uint64_t>(m) * a.selected_stride)
        : nullptr;
    const uint32_t sel_avail = (a.ratio > 0u && sel_ptr != nullptr) ? ((cur_pos + 1u) / a.ratio) : 0u;
    const uint32_t sel_count = (sel_avail < a.selected_k) ? sel_avail : a.selected_k;
    const uint32_t total_keys = swa_count + sel_count;

    const uint32_t chunk = (total_keys + split_k - 1u) / split_k;
    const uint32_t k_start = sp * chunk;
    const uint32_t k_end = ((k_start + chunk) < total_keys) ? (k_start + chunk) : total_keys;

    // Single shared LDS union: Phase 1 uses single-buffered f16 (8 KiB);
    // Phase 2 uses double-buffered packed RKV (<= 9.5 KiB).
    __shared__ union {
        uint2 k_f16[kRkvTileKeys][128];
        uint32_t k_rkv[2][kRkvTileKeys][kRowU32];
    } s_m;
    __shared__ uint8_t s_valid[2][kRkvTileKeys];
    __shared__ uint32_t s_sink_cnt[kRkvMaxSinkRows];

    uint2 qp[4];
    float acc[16];
    G_CPTR(uint16_t) q_ptr = active
        ? (reinterpret_cast<G_CPTR(uint16_t)>(a.q_va) + (static_cast<uint64_t>(m) * a.n_heads + head) * a.head_dim)
        : nullptr;
    #pragma unroll
    for (int b = 0; b < 4; ++b) {
        const uint32_t d = static_cast<uint32_t>(b) * 128u + lane * 4u;
        acc[b * 4 + 0] = 0.0f; acc[b * 4 + 1] = 0.0f;
        acc[b * 4 + 2] = 0.0f; acc[b * 4 + 3] = 0.0f;
        if (active && d + 3u < a.head_dim) {
            qp[b] = *reinterpret_cast<G_CPTR(uint2)>(q_ptr + d);
        } else {
            qp[b] = make_uint2(0u, 0u);
        }
    }

    float high = -1.0e30f;
    float denom = 0.0f;

    auto attend_f16_tile = [&](uint32_t n_kt) __attribute__((always_inline)) {
        if (!active) return;
        for (uint32_t kt = 0u; kt < n_kt; ++kt) {
            if (s_valid[0][kt] == 0u) continue;
            float dot = 0.0f;
            #pragma unroll
            for (int b = 0; b < 4; ++b) {
                const uint2 kv = s_m.k_f16[kt][static_cast<uint32_t>(b) * 32u + lane];
                dot = rkv_dot2_h2(qp[b].x, kv.x, dot);
                dot = rkv_dot2_h2(qp[b].y, kv.y, dot);
            }
            const float score = hix2_kir::rkv_wave_sum_asc_f32(dot) * a.scale;
            float p;
            if (score > high) {
                const float corr = rkv_exp_f32(high - score);
                denom *= corr;
                #pragma unroll
                for (int i = 0; i < 16; ++i) acc[i] *= corr;
                high = score;
                p = 1.0f;
            } else {
                p = rkv_exp_f32(score - high);
            }
            denom += p;
            #pragma unroll
            for (int b = 0; b < 4; ++b) {
                const uint2 kv = s_m.k_f16[kt][static_cast<uint32_t>(b) * 32u + lane];
                float k0, k1, k2, k3;
                hix2_unpack_h2_word(kv.x, k0, k1);
                hix2_unpack_h2_word(kv.y, k2, k3);
                acc[b * 4 + 0] = fmaf(p, k0, acc[b * 4 + 0]);
                acc[b * 4 + 1] = fmaf(p, k1, acc[b * 4 + 1]);
                acc[b * 4 + 2] = fmaf(p, k2, acc[b * 4 + 2]);
                acc[b * 4 + 3] = fmaf(p, k3, acc[b * 4 + 3]);
            }
        }
    };

    // Phase 1a: Exact FP16 sliding window (>= 32 recent tokens).
    const uint32_t swa_lo = (k_start < swa_count) ? k_start : swa_count;
    const uint32_t swa_hi = (k_end < swa_count) ? k_end : swa_count;
    if (swa_lo < swa_hi) {
        G_CPTR(uint16_t) win_ptr = reinterpret_cast<G_CPTR(uint16_t)>(a.window_va);
        G_CPTR(uint16_t) rec_ptr = reinterpret_cast<G_CPTR(uint16_t)>(a.recent_kv_va);
        for (uint32_t k_base = swa_lo; k_base < swa_hi; k_base += kRkvTileKeys) {
            const uint32_t rem = swa_hi - k_base;
            const uint32_t n_kt = (rem < kRkvTileKeys) ? rem : kRkvTileKeys;
            if (wave < n_kt) {
                const uint32_t kpos = swa_first + k_base + wave;
                G_CPTR(uint16_t) k_row = (a.prefill_kv_len > 0u && kpos >= a.start_pos)
                    ? (rec_ptr + static_cast<uint64_t>(kpos - a.start_pos) * a.head_dim)
                    : (win_ptr + static_cast<uint64_t>(kpos % a.window_cap) * a.head_dim);
                for (uint32_t ui = lane; ui < fp16_u4; ui += 32u) {
                    *reinterpret_cast<uint4*>(&s_m.k_f16[wave][ui * 2u]) = reinterpret_cast<G_CPTR(uint4)>(k_row)[ui];
                }
                if (lane == 0u) s_valid[0][wave] = 1u;
            } else if (lane == 0u) {
                s_valid[0][wave] = 0u;
            }
            hix2_kir::kir_lds_barrier();
            attend_f16_tile(n_kt);
            hix2_kir::kir_lds_barrier();
        }
    }

    // Phase 1b: Hoist rare S4 exact FP16 sink rows (< sink_rows) BEFORE FWHT-32 basis change.
    const uint32_t sel_lo = (k_start > swa_count) ? (k_start - swa_count) : 0u;
    const uint32_t sel_hi = (k_end > swa_count) ? (k_end - swa_count) : 0u;
    G_CPTR(uint16_t) sink_kv_ptr = (a.sink_kv_va != 0ull && a.sink_rows > 0u)
        ? reinterpret_cast<G_CPTR(uint16_t)>(a.sink_kv_va)
        : nullptr;
    if (sel_lo < sel_hi && sink_kv_ptr != nullptr && sel_ptr != nullptr) {
        // Fast scalar scan for sink rows in this split's range; zero per-key branches in Phase 2!
        for (uint32_t s_idx = sel_lo; s_idx < sel_hi; ++s_idx) {
            const int32_t crow = sel_ptr[s_idx];
            if (crow >= 0 && static_cast<uint32_t>(crow) < a.sink_rows) {
                G_CPTR(uint16_t) srow = sink_kv_ptr + static_cast<uint64_t>(static_cast<uint32_t>(crow)) * a.head_dim;
                if (active) {
                    float dot = 0.0f;
                    uint2 kv_reg[4];
                    #pragma unroll
                    for (int b = 0; b < 4; ++b) {
                        const uint32_t d = static_cast<uint32_t>(b) * 128u + lane * 4u;
                        if (d + 3u < a.head_dim) {
                            kv_reg[b] = *reinterpret_cast<G_CPTR(uint2)>(srow + d);
                        } else {
                            kv_reg[b] = make_uint2(0u, 0u);
                        }
                        dot = rkv_dot2_h2(qp[b].x, kv_reg[b].x, dot);
                        dot = rkv_dot2_h2(qp[b].y, kv_reg[b].y, dot);
                    }
                    const float score = hix2_kir::rkv_wave_sum_asc_f32(dot) * a.scale;
                    float p;
                    if (score > high) {
                        const float corr = rkv_exp_f32(high - score);
                        denom *= corr;
                        #pragma unroll
                        for (int i = 0; i < 16; ++i) acc[i] *= corr;
                        high = score;
                        p = 1.0f;
                    } else {
                        p = rkv_exp_f32(score - high);
                    }
                    denom += p;
                    #pragma unroll
                    for (int b = 0; b < 4; ++b) {
                        float k0, k1, k2, k3;
                        hix2_unpack_h2_word(kv_reg[b].x, k0, k1);
                        hix2_unpack_h2_word(kv_reg[b].y, k2, k3);
                        acc[b * 4 + 0] = fmaf(p, k0, acc[b * 4 + 0]);
                        acc[b * 4 + 1] = fmaf(p, k1, acc[b * 4 + 1]);
                        acc[b * 4 + 2] = fmaf(p, k2, acc[b * 4 + 2]);
                        acc[b * 4 + 3] = fmaf(p, k3, acc[b * 4 + 3]);
                    }
                }
            }
        }
    }

    // Phase 2: Double-buffered compressed HI2-KV/HI4-KV rows in rotated FWHT-32 basis.
    if (sel_lo < sel_hi && a.main_kv_va != 0ull && sel_ptr != nullptr) {
        // One-time forward FWHT-32 on Q and acc for c_kv groups only; k_pe stays untouched.
        if (active) {
            #pragma unroll
            for (int b = 0; b < 4; ++b) {
                const uint32_t g = static_cast<uint32_t>(b) * 4u + g_in_b;
                if (g < c_grp) {
                    float q0, q1, q2, q3;
                    hix2_unpack_h2_word(qp[b].x, q0, q1);
                    hix2_unpack_h2_word(qp[b].y, q2, q3);
                    rkv_fwht32_fwd_b4(q0, q1, q2, q3, g, lane);
                    qp[b] = make_uint2(rkv_pack_h2(q0, q1), rkv_pack_h2(q2, q3));
                    rkv_fwht32_fwd_b4(acc[b * 4 + 0], acc[b * 4 + 1], acc[b * 4 + 2], acc[b * 4 + 3], g, lane);
                }
            }
        }

        // Optional Q8 quantization for hi4-kv (2x kir_dot8_i4 on RDNA2, sdot4 fallback elsewhere).
        int32_t q_i8[4] = { 0, 0, 0, 0 };
        uint32_t q_hi_u32[4] = { 0u, 0u, 0u, 0u };
        uint32_t q_lo_u32[4] = { 0u, 0u, 0u, 0u };
        float q_sc[4] = { 0.0f, 0.0f, 0.0f, 0.0f };
        float q_bias[4] = { 0.0f, 0.0f, 0.0f, 0.0f };
        float zp_acc[4] = { 0.0f, 0.0f, 0.0f, 0.0f };
        uint2 qp_pe = make_uint2(0u, 0u);
        if constexpr (UseSdot4) {
            qp_pe = qp[3];
            if (active) {
                #pragma unroll
                for (int b = 0; b < 4; ++b) {
                    const uint32_t g = static_cast<uint32_t>(b) * 4u + g_in_b;
                    if (g < c_grp) {
                        float q0, q1, q2, q3;
                        hix2_unpack_h2_word(qp[b].x, q0, q1);
                        hix2_unpack_h2_word(qp[b].y, q2, q3);
                        float fsum_unused = 0.0f;
                        const float amax = __builtin_bit_cast(float, hix2_group8_absmax_and_sum(q0, q1, q2, q3, fsum_unused));
                        if constexpr (kUseDot8Q8K4) {
                            // Exact split of signed q in [-120, 119] = 16*q_hi + q_lo with
                            // q_lo in [-8, 7], q_hi in [-7, 7]; paired across lane^1 so even
                            // lanes hold 8 packed nibbles matching raw LDS uint32_t K words.
                            q_sc[b] = amax * (1.0f / 119.0f) * a.scale;
                            const float inv = (amax > 0.0f) ? (119.0f / amax) : 0.0f;
                            const int32_t qi0 = max(-120, min(119, static_cast<int32_t>(rintf(q0 * inv))));
                            const int32_t qi1 = max(-120, min(119, static_cast<int32_t>(rintf(q1 * inv))));
                            const int32_t qi2 = max(-120, min(119, static_cast<int32_t>(rintf(q2 * inv))));
                            const int32_t qi3 = max(-120, min(119, static_cast<int32_t>(rintf(q3 * inv))));
                            const int32_t lo0 = ((qi0 + 8) & 15) - 8;
                            const int32_t lo1 = ((qi1 + 8) & 15) - 8;
                            const int32_t lo2 = ((qi2 + 8) & 15) - 8;
                            const int32_t lo3 = ((qi3 + 8) & 15) - 8;
                            const int32_t hi0 = (qi0 - lo0) >> 4;
                            const int32_t hi1 = (qi1 - lo1) >> 4;
                            const int32_t hi2 = (qi2 - lo2) >> 4;
                            const int32_t hi3 = (qi3 - lo3) >> 4;
                            const uint32_t lo16 = (static_cast<uint32_t>(lo0) & 15u) |
                                                  ((static_cast<uint32_t>(lo1) & 15u) << 4) |
                                                  ((static_cast<uint32_t>(lo2) & 15u) << 8) |
                                                  ((static_cast<uint32_t>(lo3) & 15u) << 12);
                            const uint32_t hi16 = (static_cast<uint32_t>(hi0) & 15u) |
                                                  ((static_cast<uint32_t>(hi1) & 15u) << 4) |
                                                  ((static_cast<uint32_t>(hi2) & 15u) << 8) |
                                                  ((static_cast<uint32_t>(hi3) & 15u) << 12);
                            const uint32_t lo_peer = hix2_kir::shfl_xor_u32<1>(lo16);
                            const uint32_t hi_peer = hix2_kir::shfl_xor_u32<1>(hi16);
                            q_lo_u32[b] = lo16 | (lo_peer << 16);
                            q_hi_u32[b] = hi16 | (hi_peer << 16);
                            const float qb_self = kMidBias * ((q0 + q1) + (q2 + q3)) * a.scale;
                            q_bias[b] = qb_self + hix2_kir::shfl_xor_f32<1>(qb_self);
                        } else {
                            q_sc[b] = amax * (1.0f / 127.0f) * a.scale;
                            if constexpr (Bits != 8u) {
                                q_bias[b] = kMidBias * ((q0 + q1) + (q2 + q3)) * a.scale;
                            }
                            const float inv = (amax > 0.0f) ? (127.0f / amax) : 0.0f;
                            q_i8[b] = static_cast<int32_t>(hix2_pack_i8x4_from_f(q0, q1, q2, q3, inv));
                        }
                    } else if constexpr (kUseDot8Q8K4) {
                        // Keep shfl_xor lane pairing uniform even when b==3 spans c_grp.
                        (void)hix2_kir::shfl_xor_u32<1>(0u);
                        (void)hix2_kir::shfl_xor_u32<1>(0u);
                        (void)hix2_kir::shfl_xor_f32<1>(0.0f);
                    }
                }
            }
        }

        G_CPTR(uint8_t) main_ptr = reinterpret_cast<G_CPTR(uint8_t)>(a.main_kv_va);
        const uint32_t skip_sink = (sink_kv_ptr != nullptr) ? a.sink_rows : 0u;

        auto prefetch_rkv_regs = [&](uint32_t buf, uint32_t s_idx, uint4& p0, uint32_t& pv) __attribute__((always_inline)) {
            p0 = make_uint4(0u, 0u, 0u, 0u);
            pv = 0u;
            if (s_idx >= sel_hi) return;
            const int32_t crow = sel_ptr[s_idx];
            if (crow < 0 || static_cast<uint32_t>(crow) < skip_sink) return;
            pv = 1u;
            G_CPTR(uint8_t) rec = main_ptr + static_cast<uint64_t>(static_cast<uint32_t>(crow)) * row_bytes;
            if (fast_rkv_lds) {
                if (lane < row_u4) p0 = reinterpret_cast<G_CPTR(uint4)>(rec)[lane];
                if constexpr (Bits == 8u) {
                    // Tail 6 uint4s (bytes 512..608) written directly into disjoint nxt_buf LDS (saves 4 VGPRs).
                    if (lane + 32u < row_u4) {
                        *reinterpret_cast<uint4*>(&s_m.k_rkv[buf][wave][(lane + 32u) * 4u]) =
                            reinterpret_cast<G_CPTR(uint4)>(rec)[lane + 32u];
                    }
                }
            } else {
                const uint32_t n_u32 = row_bytes >> 2;
                for (uint32_t wi = lane; wi < n_u32; wi += 32u) {
                    s_m.k_rkv[buf][wave][wi] = reinterpret_cast<G_CPTR(uint32_t)>(rec)[wi];
                }
            }
        };
        auto store_rkv_regs_to_lds = [&](uint32_t buf, const uint4& p0, uint32_t pv) __attribute__((always_inline)) {
            if (lane == 0u) s_valid[buf][wave] = static_cast<uint8_t>(pv);
            if (pv != 0u && fast_rkv_lds && lane < row_u4) {
                *reinterpret_cast<uint4*>(&s_m.k_rkv[buf][wave][lane * 4u]) = p0;
            }
        };

        // Prologue
        uint4 p0;
        uint32_t pv = 0u;
        prefetch_rkv_regs(0u, sel_lo + wave, p0, pv);
        store_rkv_regs_to_lds(0u, p0, pv);
        hix2_kir::kir_lds_barrier();

        uint32_t cur_buf = 0u;
        for (uint32_t s_base = sel_lo; s_base < sel_hi; s_base += kRkvTileKeys) {
            const uint32_t nxt_buf = cur_buf ^ 1u;
            const bool has_next = (s_base + kRkvTileKeys < sel_hi);
            if (has_next) {
                prefetch_rkv_regs(nxt_buf, s_base + kRkvTileKeys + wave, p0, pv);
            }

            if (active) {
                const uint32_t rem = sel_hi - s_base;
                const uint32_t n_kt = (rem < kRkvTileKeys) ? rem : kRkvTileKeys;
                for (uint32_t kt = 0u; kt < n_kt; ++kt) {
                    if (s_valid[cur_buf][kt] == 0u) continue;
                    const uint8_t* rec = reinterpret_cast<const uint8_t*>(&s_m.k_rkv[cur_buf][kt][0]);
                    const uint16_t* pe_ptr = reinterpret_cast<const uint16_t*>(rec + k_pe_off);

                    if constexpr (UseSdot4) {
                        float d_acc = 0.0f;
                        float d_pe = 0.0f;
                        #pragma unroll
                        for (int b = 0; b < 4; ++b) {
                            const uint32_t g = static_cast<uint32_t>(b) * 4u + g_in_b;
                            if (g < c_grp) {
                                if constexpr (kUseDot8Q8K4) {
                                    if ((t & 1u) == 0u) {
                                        const uint32_t k_u32 = *reinterpret_cast<const uint32_t*>(rec + g * 16u + (t >> 1) * 4u);
                                        const float ksc = hix2_h_bits2f(reinterpret_cast<const uint16_t*>(rec + (c_dim >> 1))[g]);
                                        const int32_t gd = hix2_kir::kir_dot8_i4(q_hi_u32[b], k_u32, 0) * 16 +
                                                           hix2_kir::kir_dot8_i4(q_lo_u32[b], k_u32, 0);
                                        d_acc = fmaf(ksc, fmaf(q_sc[b], static_cast<float>(gd), q_bias[b]), d_acc);
                                    }
                                } else {
                                    uint32_t kw = 0u;
                                    float ksc = 0.0f;
                                    rkv_decode_x4_i8_lds<Bits>(rec, g, t, c_dim, kw, ksc);
                                    const int32_t gd = hix2_kir::kir_dot4_i8(q_i8[b], static_cast<int32_t>(kw), 0);
                                    if constexpr (Bits == 8u) {
                                        d_acc = fmaf(ksc * q_sc[b], static_cast<float>(gd), d_acc);
                                    } else {
                                        d_acc = fmaf(ksc, fmaf(q_sc[b], static_cast<float>(gd), q_bias[b]), d_acc);
                                    }
                                }
                            } else {
                                const uint32_t pe_d = (g - c_grp) * 32u + t * 4u;
                                const uint2 kpe = (pe_d + 3u < a.rope_dim)
                                    ? *reinterpret_cast<const uint2*>(pe_ptr + pe_d)
                                    : make_uint2(0u, 0u);
                                d_pe = rkv_dot2_h2(qp_pe.x, kpe.x, d_pe);
                                d_pe = rkv_dot2_h2(qp_pe.y, kpe.y, d_pe);
                            }
                        }
                        const float score = hix2_kir::rkv_wave_sum_asc_f32(fmaf(d_pe, a.scale, d_acc));
                        float p;
                        if (score > high) {
                            const float corr = rkv_exp_f32(high - score);
                            denom *= corr;
                            #pragma unroll
                            for (int i = 0; i < 16; ++i) acc[i] *= corr;
                            #pragma unroll
                            for (int b = 0; b < 4; ++b) zp_acc[b] *= corr;
                            high = score;
                            p = 1.0f;
                        } else {
                            p = rkv_exp_f32(score - high);
                        }
                        denom += p;
                        // Re-read packed bytes from hot LDS (saves 10 VGPRs -> 0 spills at 16w/simd).
                        #pragma unroll
                        for (int b = 0; b < 4; ++b) {
                            const uint32_t g = static_cast<uint32_t>(b) * 4u + g_in_b;
                            if (g < c_grp) {
                                if constexpr (kUseDot8Q8K4) {
                                    const uint16_t pk = *reinterpret_cast<const uint16_t*>(rec + g * 16u + t * 2u);
                                    const float ksc = hix2_h_bits2f(reinterpret_cast<const uint16_t*>(rec + (c_dim >> 1))[g]);
                                    const float p_sc = p * ksc;
                                    zp_acc[b] = fmaf(p_sc, kPVBias, zp_acc[b]);
                                    const uint32_t ku = static_cast<uint32_t>(pk) ^ 0x8888u;
                                    acc[b * 4 + 0] = fmaf(p_sc, static_cast<float>(ku & 15u), acc[b * 4 + 0]);
                                    acc[b * 4 + 1] = fmaf(p_sc, static_cast<float>((ku >> 4) & 15u), acc[b * 4 + 1]);
                                    acc[b * 4 + 2] = fmaf(p_sc, static_cast<float>((ku >> 8) & 15u), acc[b * 4 + 2]);
                                    acc[b * 4 + 3] = fmaf(p_sc, static_cast<float>((ku >> 12) & 15u), acc[b * 4 + 3]);
                                } else {
                                    uint32_t kw = 0u;
                                    float ksc = 0.0f;
                                    rkv_decode_x4_i8_lds<Bits>(rec, g, t, c_dim, kw, ksc);
                                    const float p_sc = p * ksc;
                                    zp_acc[b] = fmaf(p_sc, kPVBias, zp_acc[b]);
                                    const uint32_t kwu = kw ^ 0x80808080u;
                                    acc[b * 4 + 0] = fmaf(p_sc, static_cast<float>(kwu & 0xFFu), acc[b * 4 + 0]);
                                    acc[b * 4 + 1] = fmaf(p_sc, static_cast<float>((kwu >> 8) & 0xFFu), acc[b * 4 + 1]);
                                    acc[b * 4 + 2] = fmaf(p_sc, static_cast<float>((kwu >> 16) & 0xFFu), acc[b * 4 + 2]);
                                    acc[b * 4 + 3] = fmaf(p_sc, static_cast<float>(kwu >> 24), acc[b * 4 + 3]);
                                }
                            } else {
                                const uint32_t pe_d = (g - c_grp) * 32u + t * 4u;
                                const uint2 kpe = (pe_d + 3u < a.rope_dim)
                                    ? *reinterpret_cast<const uint2*>(pe_ptr + pe_d)
                                    : make_uint2(0u, 0u);
                                float k0, k1, k2, k3;
                                hix2_unpack_h2_word(kpe.x, k0, k1);
                                hix2_unpack_h2_word(kpe.y, k2, k3);
                                acc[b * 4 + 0] = fmaf(p, k0, acc[b * 4 + 0]);
                                acc[b * 4 + 1] = fmaf(p, k1, acc[b * 4 + 1]);
                                acc[b * 4 + 2] = fmaf(p, k2, acc[b * 4 + 2]);
                                acc[b * 4 + 3] = fmaf(p, k3, acc[b * 4 + 3]);
                            }
                        }
                    } else {
                        // Exact v_dot2_f32_f16 single-pass decode: decoded k stays in uint2[4] (8 VGPRs).
                        uint2 kh2[4];
                        float dot = 0.0f;
                        #pragma unroll
                        for (int b = 0; b < 4; ++b) {
                            const uint32_t g = static_cast<uint32_t>(b) * 4u + g_in_b;
                            if (g < c_grp) {
                                uint32_t kw = 0u;
                                float sc = 0.0f;
                                rkv_decode_x4_i8_lds<Bits>(rec, g, t, c_dim, kw, sc);
                                kh2[b] = rkv_i8x4_to_h2_pair<Bits>(kw, sc);
                            } else {
                                const uint32_t pe_d = (g - c_grp) * 32u + t * 4u;
                                kh2[b] = (pe_d + 3u < a.rope_dim)
                                    ? *reinterpret_cast<const uint2*>(pe_ptr + pe_d)
                                    : make_uint2(0u, 0u);
                            }
                            dot = rkv_dot2_h2(qp[b].x, kh2[b].x, dot);
                            dot = rkv_dot2_h2(qp[b].y, kh2[b].y, dot);
                        }
                        const float score = hix2_kir::rkv_wave_sum_asc_f32(dot) * a.scale;
                        float p;
                        if (score > high) {
                            const float corr = rkv_exp_f32(high - score);
                            denom *= corr;
                            #pragma unroll
                            for (int i = 0; i < 16; ++i) acc[i] *= corr;
                            high = score;
                            p = 1.0f;
                        } else {
                            p = rkv_exp_f32(score - high);
                        }
                        denom += p;
                        #pragma unroll
                        for (int b = 0; b < 4; ++b) {
                            float k0, k1, k2, k3;
                            hix2_unpack_h2_word(kh2[b].x, k0, k1);
                            hix2_unpack_h2_word(kh2[b].y, k2, k3);
                            acc[b * 4 + 0] = fmaf(p, k0, acc[b * 4 + 0]);
                            acc[b * 4 + 1] = fmaf(p, k1, acc[b * 4 + 1]);
                            acc[b * 4 + 2] = fmaf(p, k2, acc[b * 4 + 2]);
                            acc[b * 4 + 3] = fmaf(p, k3, acc[b * 4 + 3]);
                        }
                    }
                }
            }
            if (has_next) {
                store_rkv_regs_to_lds(nxt_buf, p0, pv);
                hix2_kir::kir_lds_barrier();
            }
            cur_buf = nxt_buf;
        }

        if constexpr (UseSdot4) {
            if (active) {
                #pragma unroll
                for (int b = 0; b < 4; ++b) {
                    const uint32_t g = static_cast<uint32_t>(b) * 4u + g_in_b;
                    if (g < c_grp) {
                        const float zb = zp_acc[b];
                        acc[b * 4 + 0] += zb;
                        acc[b * 4 + 1] += zb;
                        acc[b * 4 + 2] += zb;
                        acc[b * 4 + 3] += zb;
                    }
                }
            }
        }

        // One-time inverse FWHT-32 back to standard space for c_kv groups.
        if (active) {
            #pragma unroll
            for (int b = 0; b < 4; ++b) {
                const uint32_t g = static_cast<uint32_t>(b) * 4u + g_in_b;
                if (g < c_grp) {
                    rkv_fwht32_inv_b4(acc[b * 4 + 0], acc[b * 4 + 1], acc[b * 4 + 2], acc[b * 4 + 3], g, lane);
                }
            }
        }
    }

    if (!active) return;

    if (split_k > 1u) {
        const uint64_t lse_idx = (static_cast<uint64_t>(m) * split_k + sp) * a.n_heads + head;
        reinterpret_cast<G_PTR(float2)>(a.partial_lse_va)[lse_idx] = (denom > 0.0f)
            ? make_float2(high, denom)
            : make_float2(-1.0e30f, 0.0f);
        if (denom > 0.0f) {
            G_PTR(float) po_row = reinterpret_cast<G_PTR(float)>(a.partial_o_va) +
                lse_idx * static_cast<uint64_t>(a.head_dim);
            #pragma unroll
            for (int b = 0; b < 4; ++b) {
                const uint32_t d = static_cast<uint32_t>(b) * 128u + lane * 4u;
                if (d + 3u < a.head_dim) {
                    *reinterpret_cast<G_PTR(float4)>(po_row + d) = make_float4(
                        acc[b * 4 + 0], acc[b * 4 + 1], acc[b * 4 + 2], acc[b * 4 + 3]);
                }
            }
        }
        return;
    }

    const float sink_val = reinterpret_cast<G_CPTR(float)>(a.sink_va)[head];
    const float max_high = fmaxf(high, sink_val);
    const float corr_w = (denom > 0.0f) ? rkv_exp_f32(high - max_high) : 0.0f;
    const float tot_denom = rkv_exp_f32(sink_val - max_high) + ((denom > 0.0f) ? (denom * corr_w) : 0.0f);
    const float scale_out = (tot_denom > 0.0f) ? (corr_w / tot_denom) : 0.0f;

    G_PTR(uint16_t) out_row = reinterpret_cast<G_PTR(uint16_t)>(a.out_va) +
        (static_cast<uint64_t>(m) * a.n_heads + head) * a.head_dim;
    #pragma unroll
    for (int b = 0; b < 4; ++b) {
        const uint32_t d = static_cast<uint32_t>(b) * 128u + lane * 4u;
        if (d + 3u < a.head_dim) {
            *reinterpret_cast<G_PTR(uint2)>(out_row + d) = make_uint2(
                rkv_pack_h2(acc[b * 4 + 0] * scale_out, acc[b * 4 + 1] * scale_out),
                rkv_pack_h2(acc[b * 4 + 2] * scale_out, acc[b * 4 + 3] * scale_out));
        }
    }
}

// Cooperative Phase 1b sink scan: BlockThreads threads scan sel_ptr[sel_lo..sel_hi) ONCE in parallel
// instead of each wave running a serial global-memory loop.
// Handles duplicate sink entries with exact multiplicity via s_sink_cnt[4].
template <uint32_t BlockThreads = 256u>
__device__ __forceinline__ void rkv_phase1b_attend_sinks(
    uint32_t sel_lo, uint32_t sel_hi, uint32_t sink_rows,
    G_CPTR(int32_t) sel_ptr, G_CPTR(uint16_t) sink_kv_ptr,
    uint32_t (&s_sink_cnt)[kRkvMaxSinkRows], bool active,
    uint32_t lane, float scale, const uint2 (&qp)[4],
    float (&acc)[16], float& high, float& denom) {
    if (sel_lo >= sel_hi || sink_kv_ptr == nullptr || sel_ptr == nullptr) return;
    const uint32_t tid = threadIdx.x;
    if (sink_rows <= kRkvMaxSinkRows) {
        if (tid < kRkvMaxSinkRows) s_sink_cnt[tid] = 0u;
        hix2_kir::kir_lds_barrier();
        for (uint32_t s_idx = sel_lo + tid; s_idx < sel_hi; s_idx += BlockThreads) {
            const int32_t crow = sel_ptr[s_idx];
            if (crow >= 0 && static_cast<uint32_t>(crow) < sink_rows) {
                atomicAdd(&s_sink_cnt[static_cast<uint32_t>(crow)], 1u);
            }
        }
        hix2_kir::kir_lds_barrier();
        if (!active) return;
        for (uint32_t r = 0u; r < sink_rows; ++r) {
            const uint32_t cnt = s_sink_cnt[r];
            if (cnt == 0u) continue;
            G_CPTR(uint16_t) srow = sink_kv_ptr + static_cast<uint64_t>(r) * 512u;
            float dot = 0.0f;
            uint2 kv_reg[4];
            #pragma unroll
            for (int b = 0; b < 4; ++b) {
                const uint32_t d = static_cast<uint32_t>(b) * 128u + lane * 4u;
                kv_reg[b] = *reinterpret_cast<G_CPTR(uint2)>(srow + d);
                dot = rkv_dot2_h2(qp[b].x, kv_reg[b].x, dot);
                dot = rkv_dot2_h2(qp[b].y, kv_reg[b].y, dot);
            }
            const float score = hix2_kir::rkv_wave_sum_asc_f32(dot) * scale;
            for (uint32_t ci = 0u; ci < cnt; ++ci) {
                float p;
                if (score > high) {
                    const float corr = rkv_exp_f32(high - score);
                    denom *= corr;
                    #pragma unroll
                    for (int i = 0; i < 16; ++i) acc[i] *= corr;
                    high = score;
                    p = 1.0f;
                } else {
                    p = rkv_exp_f32(score - high);
                }
                denom += p;
                #pragma unroll
                for (int b = 0; b < 4; ++b) {
                    float k0, k1, k2, k3;
                    hix2_unpack_h2_word(kv_reg[b].x, k0, k1);
                    hix2_unpack_h2_word(kv_reg[b].y, k2, k3);
                    acc[b * 4 + 0] = fmaf(p, k0, acc[b * 4 + 0]);
                    acc[b * 4 + 1] = fmaf(p, k1, acc[b * 4 + 1]);
                    acc[b * 4 + 2] = fmaf(p, k2, acc[b * 4 + 2]);
                    acc[b * 4 + 3] = fmaf(p, k3, acc[b * 4 + 3]);
                }
            }
        }
        return;
    }
    for (uint32_t s_idx = sel_lo; s_idx < sel_hi; ++s_idx) {
        const int32_t crow = sel_ptr[s_idx];
        if (crow >= 0 && static_cast<uint32_t>(crow) < sink_rows && active) {
            G_CPTR(uint16_t) srow = sink_kv_ptr + static_cast<uint64_t>(static_cast<uint32_t>(crow)) * 512u;
            float dot = 0.0f;
            uint2 kv_reg[4];
            #pragma unroll
            for (int b = 0; b < 4; ++b) {
                const uint32_t d = static_cast<uint32_t>(b) * 128u + lane * 4u;
                kv_reg[b] = *reinterpret_cast<G_CPTR(uint2)>(srow + d);
                dot = rkv_dot2_h2(qp[b].x, kv_reg[b].x, dot);
                dot = rkv_dot2_h2(qp[b].y, kv_reg[b].y, dot);
            }
            const float score = hix2_kir::rkv_wave_sum_asc_f32(dot) * scale;
            float p;
            if (score > high) {
                const float corr = rkv_exp_f32(high - score);
                denom *= corr;
                #pragma unroll
                for (int i = 0; i < 16; ++i) acc[i] *= corr;
                high = score;
                p = 1.0f;
            } else {
                p = rkv_exp_f32(score - high);
            }
            denom += p;
            #pragma unroll
            for (int b = 0; b < 4; ++b) {
                float k0, k1, k2, k3;
                hix2_unpack_h2_word(kv_reg[b].x, k0, k1);
                hix2_unpack_h2_word(kv_reg[b].y, k2, k3);
                acc[b * 4 + 0] = fmaf(p, k0, acc[b * 4 + 0]);
                acc[b * 4 + 1] = fmaf(p, k1, acc[b * 4 + 1]);
                acc[b * 4 + 2] = fmaf(p, k2, acc[b * 4 + 2]);
                acc[b * 4 + 3] = fmaf(p, k3, acc[b * 4 + 3]);
            }
        }
    }
}

// Specialized 12w/SIMD fast path for hi2-8b (head_dim=512, rope_dim=64, c_dim=448, 608 B/row):
// pre-unpacks all 14 float k_sc scales once into disjoint nxt_buf LDS during cooperative load
// and writes tail 96 B (bytes 512..608) directly into nxt_buf LDS. Keeps exact FP16 Q (63.37 dB,
// max_abs 0.0020), 0v/0s spills, 0B scratch, 10,768 B LDS (-15.1% latency vs uncached scales).
__device__ __forceinline__ void rkv_8b_dot2_lb12_512_64_impl(const Hix2Ds41SparseMlaRkvArgs& a) {
    constexpr uint32_t kHeadDim = 512u;
    constexpr uint32_t kRopeDim = 64u;
    constexpr uint32_t kCDim = 448u;
    constexpr uint32_t kCGrp = 14u;
    constexpr uint32_t kPeOff = 480u;
    constexpr uint32_t kRowBytes = 608u;
    constexpr uint32_t kRowU32 = 152u;
    constexpr uint32_t kRowU4 = 38u;
    constexpr uint32_t kFp16U4 = 64u;

    const uint32_t wave = threadIdx.x >> 5;
    const uint32_t lane = threadIdx.x & 31u;
    const uint32_t g_in_b = lane >> 3;
    const uint32_t t = lane & 7u;
    const uint32_t head = blockIdx.x * 8u + wave;
    const uint32_t m = blockIdx.y;
    const uint32_t sp = blockIdx.z;
    const uint32_t split_k = (a.split_k > 0u) ? a.split_k : 1u;

    if (m >= a.m_tokens || sp >= split_k) return;
    const bool active = (head < a.n_heads);

    const uint32_t cur_pos = a.start_pos + m;
    const uint32_t swa_count = ((cur_pos + 1u) < a.window_cap) ? (cur_pos + 1u) : a.window_cap;
    const uint32_t swa_first = cur_pos + 1u - swa_count;

    G_CPTR(int32_t) sel_ptr = (a.selected_va != 0ull)
        ? (reinterpret_cast<G_CPTR(int32_t)>(a.selected_va) + static_cast<uint64_t>(m) * a.selected_stride)
        : nullptr;
    const uint32_t sel_avail = (a.ratio > 0u && sel_ptr != nullptr) ? ((cur_pos + 1u) / a.ratio) : 0u;
    const uint32_t sel_count = (sel_avail < a.selected_k) ? sel_avail : a.selected_k;
    const uint32_t total_keys = swa_count + sel_count;

    const uint32_t chunk = (total_keys + split_k - 1u) / split_k;
    const uint32_t k_start = sp * chunk;
    const uint32_t k_end = ((k_start + chunk) < total_keys) ? (k_start + chunk) : total_keys;

    __shared__ union {
        uint2 k_f16[kRkvTileKeys][128];
        struct {
            uint32_t k_rkv[2][kRkvTileKeys][kRowU32];
            float k_sc[2][kRkvTileKeys][16];
        } p2;
    } s_m;
    __shared__ uint8_t s_valid[2][kRkvTileKeys];
    __shared__ uint32_t s_sink_cnt[kRkvMaxSinkRows];

    uint2 qp[4];
    float acc[16];
    G_CPTR(uint16_t) q_ptr = active
        ? (reinterpret_cast<G_CPTR(uint16_t)>(a.q_va) + (static_cast<uint64_t>(m) * a.n_heads + head) * kHeadDim)
        : nullptr;
    #pragma unroll
    for (int b = 0; b < 4; ++b) {
        const uint32_t d = static_cast<uint32_t>(b) * 128u + lane * 4u;
        acc[b * 4 + 0] = 0.0f; acc[b * 4 + 1] = 0.0f;
        acc[b * 4 + 2] = 0.0f; acc[b * 4 + 3] = 0.0f;
        if (active) {
            qp[b] = *reinterpret_cast<G_CPTR(uint2)>(q_ptr + d);
        } else {
            qp[b] = make_uint2(0u, 0u);
        }
    }

    float high = -1.0e30f;
    float denom = 0.0f;

    // Phase 1a: Exact FP16 sliding window.
    const uint32_t swa_lo = (k_start < swa_count) ? k_start : swa_count;
    const uint32_t swa_hi = (k_end < swa_count) ? k_end : swa_count;
    if (swa_lo < swa_hi) {
        G_CPTR(uint16_t) win_ptr = reinterpret_cast<G_CPTR(uint16_t)>(a.window_va);
        G_CPTR(uint16_t) rec_ptr = reinterpret_cast<G_CPTR(uint16_t)>(a.recent_kv_va);
        for (uint32_t k_base = swa_lo; k_base < swa_hi; k_base += kRkvTileKeys) {
            const uint32_t rem = swa_hi - k_base;
            const uint32_t n_kt = (rem < kRkvTileKeys) ? rem : kRkvTileKeys;
            if (wave < n_kt) {
                const uint32_t kpos = swa_first + k_base + wave;
                G_CPTR(uint16_t) k_row = (a.prefill_kv_len > 0u && kpos >= a.start_pos)
                    ? (rec_ptr + static_cast<uint64_t>(kpos - a.start_pos) * kHeadDim)
                    : (win_ptr + static_cast<uint64_t>(kpos % a.window_cap) * kHeadDim);
                for (uint32_t ui = lane; ui < kFp16U4; ui += 32u) {
                    *reinterpret_cast<uint4*>(&s_m.k_f16[wave][ui * 2u]) = reinterpret_cast<G_CPTR(uint4)>(k_row)[ui];
                }
                if (lane == 0u) s_valid[0][wave] = 1u;
            } else if (lane == 0u) {
                s_valid[0][wave] = 0u;
            }
            hix2_kir::kir_lds_barrier();
            if (active) {
                for (uint32_t kt = 0u; kt < n_kt; ++kt) {
                    if (s_valid[0][kt] == 0u) continue;
                    float dot = 0.0f;
                    #pragma unroll
                    for (int b = 0; b < 4; ++b) {
                        const uint2 kv = s_m.k_f16[kt][static_cast<uint32_t>(b) * 32u + lane];
                        dot = rkv_dot2_h2(qp[b].x, kv.x, dot);
                        dot = rkv_dot2_h2(qp[b].y, kv.y, dot);
                    }
                    const float score = hix2_kir::rkv_wave_sum_asc_f32(dot) * a.scale;
                    float p;
                    if (score > high) {
                        const float corr = rkv_exp_f32(high - score);
                        denom *= corr;
                        #pragma unroll
                        for (int i = 0; i < 16; ++i) acc[i] *= corr;
                        high = score;
                        p = 1.0f;
                    } else {
                        p = rkv_exp_f32(score - high);
                    }
                    denom += p;
                    #pragma unroll
                    for (int b = 0; b < 4; ++b) {
                        const uint2 kv = s_m.k_f16[kt][static_cast<uint32_t>(b) * 32u + lane];
                        float k0, k1, k2, k3;
                        hix2_unpack_h2_word(kv.x, k0, k1);
                        hix2_unpack_h2_word(kv.y, k2, k3);
                        acc[b * 4 + 0] = fmaf(p, k0, acc[b * 4 + 0]);
                        acc[b * 4 + 1] = fmaf(p, k1, acc[b * 4 + 1]);
                        acc[b * 4 + 2] = fmaf(p, k2, acc[b * 4 + 2]);
                        acc[b * 4 + 3] = fmaf(p, k3, acc[b * 4 + 3]);
                    }
                }
            }
            hix2_kir::kir_lds_barrier();
        }
    }

    // Phase 1b: Exact FP16 sink rows hoisted before FWHT-32 basis change (cooperative scan).
    const uint32_t sel_lo = (k_start > swa_count) ? (k_start - swa_count) : 0u;
    const uint32_t sel_hi = (k_end > swa_count) ? (k_end - swa_count) : 0u;
    G_CPTR(uint16_t) sink_kv_ptr = (a.sink_kv_va != 0ull && a.sink_rows > 0u)
        ? reinterpret_cast<G_CPTR(uint16_t)>(a.sink_kv_va)
        : nullptr;
    rkv_phase1b_attend_sinks(sel_lo, sel_hi, a.sink_rows, sel_ptr, sink_kv_ptr, s_sink_cnt, active, lane, a.scale, qp, acc, high, denom);

    // Phase 2: Double-buffered hi2-8b with LDS-cached float k_sc and single-pass kh2[4] decode.
    if (sel_lo < sel_hi && a.main_kv_va != 0ull && sel_ptr != nullptr) {
        if (active) {
            #pragma unroll
            for (int b = 0; b < 4; ++b) {
                const uint32_t g = static_cast<uint32_t>(b) * 4u + g_in_b;
                if (g < kCGrp) {
                    float q0, q1, q2, q3;
                    hix2_unpack_h2_word(qp[b].x, q0, q1);
                    hix2_unpack_h2_word(qp[b].y, q2, q3);
                    rkv_fwht32_fwd_b4(q0, q1, q2, q3, g, lane);
                    qp[b] = make_uint2(rkv_pack_h2(q0, q1), rkv_pack_h2(q2, q3));
                    rkv_fwht32_fwd_b4(acc[b * 4 + 0], acc[b * 4 + 1], acc[b * 4 + 2], acc[b * 4 + 3], g, lane);
                }
            }
        }

        G_CPTR(uint8_t) main_ptr = reinterpret_cast<G_CPTR(uint8_t)>(a.main_kv_va);
        const uint32_t skip_sink = (sink_kv_ptr != nullptr) ? a.sink_rows : 0u;

        auto prefetch_regs = [&](uint32_t buf, uint32_t s_idx, uint4& p0, uint32_t& pv) __attribute__((always_inline)) {
            p0 = make_uint4(0u, 0u, 0u, 0u);
            pv = 0u;
            if (s_idx >= sel_hi) return;
            const int32_t crow = sel_ptr[s_idx];
            if (crow < 0 || static_cast<uint32_t>(crow) < skip_sink) return;
            pv = 1u;
            G_CPTR(uint8_t) rec = main_ptr + static_cast<uint64_t>(static_cast<uint32_t>(crow)) * kRowBytes;
            p0 = reinterpret_cast<G_CPTR(uint4)>(rec)[lane];
            if (lane + 32u < kRowU4) {
                *reinterpret_cast<uint4*>(&s_m.p2.k_rkv[buf][wave][(lane + 32u) * 4u]) =
                    reinterpret_cast<G_CPTR(uint4)>(rec)[lane + 32u];
            }
            if (lane < kCGrp) {
                s_m.p2.k_sc[buf][wave][lane] = hix2_h_bits2f(reinterpret_cast<G_CPTR(uint16_t)>(rec + kCDim)[lane]);
            }
        };
        auto store_regs = [&](uint32_t buf, const uint4& p0, uint32_t pv) __attribute__((always_inline)) {
            if (lane == 0u) s_valid[buf][wave] = static_cast<uint8_t>(pv);
            if (pv != 0u) {
                *reinterpret_cast<uint4*>(&s_m.p2.k_rkv[buf][wave][lane * 4u]) = p0;
            }
        };

        uint4 p0;
        uint32_t pv = 0u;
        prefetch_regs(0u, sel_lo + wave, p0, pv);
        store_regs(0u, p0, pv);
        hix2_kir::kir_lds_barrier();

        uint32_t cur_buf = 0u;
        for (uint32_t s_base = sel_lo; s_base < sel_hi; s_base += kRkvTileKeys) {
            const uint32_t nxt_buf = cur_buf ^ 1u;
            const bool has_next = (s_base + kRkvTileKeys < sel_hi);
            if (has_next) prefetch_regs(nxt_buf, s_base + kRkvTileKeys + wave, p0, pv);

            if (active) {
                const uint32_t rem = sel_hi - s_base;
                const uint32_t n_kt = (rem < kRkvTileKeys) ? rem : kRkvTileKeys;
                for (uint32_t kt = 0u; kt < n_kt; ++kt) {
                    if (s_valid[cur_buf][kt] == 0u) continue;
                    const uint8_t* rec = reinterpret_cast<const uint8_t*>(&s_m.p2.k_rkv[cur_buf][kt][0]);
                    const uint16_t* pe_ptr = reinterpret_cast<const uint16_t*>(rec + kPeOff);
                    uint2 kh2[4];
                    float dot = 0.0f;
                    #pragma unroll
                    for (int b = 0; b < 4; ++b) {
                        const uint32_t g = static_cast<uint32_t>(b) * 4u + g_in_b;
                        if (g < kCGrp) {
                            const uint32_t kw = *reinterpret_cast<const uint32_t*>(rec + g * 32u + t * 4u);
                            kh2[b] = rkv_i8x4_to_h2_pair<8u>(kw, s_m.p2.k_sc[cur_buf][kt][g]);
                        } else {
                            const uint32_t pe_d = (g - kCGrp) * 32u + t * 4u;
                            kh2[b] = *reinterpret_cast<const uint2*>(pe_ptr + pe_d);
                        }
                        dot = rkv_dot2_h2(qp[b].x, kh2[b].x, dot);
                        dot = rkv_dot2_h2(qp[b].y, kh2[b].y, dot);
                    }
                    const float score = hix2_kir::rkv_wave_sum_asc_f32(dot) * a.scale;
                    float p;
                    if (score > high) {
                        const float corr = rkv_exp_f32(high - score);
                        denom *= corr;
                        #pragma unroll
                        for (int i = 0; i < 16; ++i) acc[i] *= corr;
                        high = score;
                        p = 1.0f;
                    } else {
                        p = rkv_exp_f32(score - high);
                    }
                    denom += p;
                    #pragma unroll
                    for (int b = 0; b < 4; ++b) {
                        float k0, k1, k2, k3;
                        hix2_unpack_h2_word(kh2[b].x, k0, k1);
                        hix2_unpack_h2_word(kh2[b].y, k2, k3);
                        acc[b * 4 + 0] = fmaf(p, k0, acc[b * 4 + 0]);
                        acc[b * 4 + 1] = fmaf(p, k1, acc[b * 4 + 1]);
                        acc[b * 4 + 2] = fmaf(p, k2, acc[b * 4 + 2]);
                        acc[b * 4 + 3] = fmaf(p, k3, acc[b * 4 + 3]);
                    }
                }
            }
            if (has_next) {
                store_regs(nxt_buf, p0, pv);
                hix2_kir::kir_lds_barrier();
            }
            cur_buf = nxt_buf;
        }

        if (active) {
            #pragma unroll
            for (int b = 0; b < 4; ++b) {
                const uint32_t g = static_cast<uint32_t>(b) * 4u + g_in_b;
                if (g < kCGrp) {
                    rkv_fwht32_inv_b4(acc[b * 4 + 0], acc[b * 4 + 1], acc[b * 4 + 2], acc[b * 4 + 3], g, lane);
                }
            }
        }
    }

    if (!active) return;

    if (split_k > 1u) {
        const uint64_t lse_idx = (static_cast<uint64_t>(m) * split_k + sp) * a.n_heads + head;
        reinterpret_cast<G_PTR(float2)>(a.partial_lse_va)[lse_idx] = (denom > 0.0f)
            ? make_float2(high, denom)
            : make_float2(-1.0e30f, 0.0f);
        if (denom > 0.0f) {
            G_PTR(float) po_row = reinterpret_cast<G_PTR(float)>(a.partial_o_va) + lse_idx * kHeadDim;
            #pragma unroll
            for (int b = 0; b < 4; ++b) {
                const uint32_t d = static_cast<uint32_t>(b) * 128u + lane * 4u;
                *reinterpret_cast<G_PTR(float4)>(po_row + d) = make_float4(
                    acc[b * 4 + 0], acc[b * 4 + 1], acc[b * 4 + 2], acc[b * 4 + 3]);
            }
        }
        return;
    }

    const float sink_val = reinterpret_cast<G_CPTR(float)>(a.sink_va)[head];
    const float max_high = fmaxf(high, sink_val);
    const float corr_w = (denom > 0.0f) ? rkv_exp_f32(high - max_high) : 0.0f;
    const float tot_denom = rkv_exp_f32(sink_val - max_high) + ((denom > 0.0f) ? (denom * corr_w) : 0.0f);
    const float scale_out = (tot_denom > 0.0f) ? (corr_w / tot_denom) : 0.0f;

    G_PTR(uint16_t) out_row = reinterpret_cast<G_PTR(uint16_t)>(a.out_va) +
        (static_cast<uint64_t>(m) * a.n_heads + head) * kHeadDim;
    #pragma unroll
    for (int b = 0; b < 4; ++b) {
        const uint32_t d = static_cast<uint32_t>(b) * 128u + lane * 4u;
        *reinterpret_cast<G_PTR(uint2)>(out_row + d) = make_uint2(
            rkv_pack_h2(acc[b * 4 + 0] * scale_out, acc[b * 4 + 1] * scale_out),
            rkv_pack_h2(acc[b * 4 + 2] * scale_out, acc[b * 4 + 3] * scale_out));
    }
}

extern "C" __global__ KIR_LAUNCH_BOUNDS_W32(256, 12)
void hix2_ds41_sparse_mla_rkv_8b(Hix2Ds41SparseMlaRkvArgs a) {
    if (!rkv_mla_valid_geom(a.head_dim, a.rope_dim, HIX2_KV_MODE_HI2_8B)) return;
    if (a.head_dim != 512u || a.rope_dim != 64u || (a.row_bytes != 0u && a.row_bytes != 608u)) return;
    if (((a.main_kv_va | a.q_va | a.sink_kv_va) & 15ull) != 0ull) return;
    rkv_8b_dot2_lb12_512_64_impl(a);
}

extern "C" __global__ KIR_LAUNCH_BOUNDS_W32(256, 12)
void hix2_ds41_sparse_mla_rkv_8b_gen(Hix2Ds41SparseMlaRkvArgs a) {
    if (!rkv_mla_valid_geom(a.head_dim, a.rope_dim, HIX2_KV_MODE_HI2_8B)) return;
    rkv_sparse_mla_mqa8_impl<8u, false>(a);
}

// Prefill FA2-MLA INT8-P sdot4 fast path for hi2-8b (slot_m > 8, head_dim=512, rope_dim=64, 608 B/row).
// 16 Wave32s/CTA (16 heads x 16 keys x 16 FWHT-32 groups, 29,792 B union LDS, launch grid (ceil(h/16), m, split_k)):
// - Q.K: 16 waves share each loaded key row across 16 query heads via v_dot4_i32_i8 (c_kv) + exact FP16 dot2 (k_pe).
// - P.V: waves 0..13 quantize p_q[h] = p*k_sc[kt][g] ONCE in lanes 0..15 (32x reuse across group dims) via v_dot4_i32_i8;
//        waves 14..15 run exact FP16 v_dot2_f32_f16 on k_pe (49.0-50.6 dB SQNR, cos=0.999995).
// - No-hoist tid barriers on load_sync / Q.K keep RDNA2 at 64 VGPRs / 49 SGPRs (0v/0s spills, 16w/SIMD).
// - Never used on lossless --kv-cache fp16; decode (slot_m <= 8) stays on exact 63.37 dB lb12 dot2.
extern "C" __global__ KIR_LAUNCH_BOUNDS_W32(512, 16)
void hix2_ds41_sparse_mla_rkv_8b_pf_sdot4(Hix2Ds41SparseMlaRkvArgs a) {
    constexpr uint32_t kHeadDim = 512u;
    constexpr uint32_t kRopeDim = 64u;
    constexpr uint32_t kCDim = 448u;
    constexpr uint32_t kCGrp = 14u;
    constexpr uint32_t kPeOff = 480u;
    constexpr uint32_t kRowBytes = 608u;

    if (!rkv_mla_valid_geom(a.head_dim, a.rope_dim, HIX2_KV_MODE_HI2_8B)) return;
    if (a.head_dim != kHeadDim || a.rope_dim != kRopeDim || (a.row_bytes != 0u && a.row_bytes != kRowBytes)) return;
    if (((a.main_kv_va | a.q_va | a.sink_kv_va) & 15ull) != 0ull) return;

    const uint32_t tid = threadIdx.x;
    const uint32_t wave = tid >> 5;
    const uint32_t lane = tid & 31u;
    const uint32_t g_in_b = lane >> 3;
    const uint32_t t = lane & 7u;
    const uint32_t m = blockIdx.y;
    const uint32_t sp = blockIdx.z;
    const uint32_t split_k = (a.split_k > 0u) ? a.split_k : 1u;
    if (m >= a.m_tokens || sp >= split_k) return;
    const uint32_t h_base = blockIdx.x * 16u;

    const uint32_t cur_pos = a.start_pos + m;
    const uint32_t swa_count = ((cur_pos + 1u) < a.window_cap) ? (cur_pos + 1u) : a.window_cap;
    const uint32_t swa_first = cur_pos + 1u - swa_count;

    G_CPTR(int32_t) sel_ptr = (a.selected_va != 0ull)
        ? (reinterpret_cast<G_CPTR(int32_t)>(a.selected_va) + static_cast<uint64_t>(m) * a.selected_stride)
        : nullptr;
    const uint32_t sel_avail = (a.ratio > 0u && sel_ptr != nullptr) ? ((cur_pos + 1u) / a.ratio) : 0u;
    const uint32_t sel_count = (sel_avail < a.selected_k) ? sel_avail : a.selected_k;
    const uint32_t total_keys = swa_count + sel_count;
    const uint32_t chunk = (total_keys + split_k - 1u) / split_k;
    const uint32_t k_start = sp * chunk;
    const uint32_t k_end = ((k_start + chunk) < total_keys) ? (k_start + chunk) : total_keys;

    __shared__ struct {
        alignas(16) uint8_t s_k_i8[16][448];
        alignas(16) uint32_t s_kvt[4][448];
        alignas(16) uint4 s_q[16][32];
        alignas(16) float4 s_qsc[16][4];
        alignas(8)  uint2 s_qpe[16][16];
        float s_sc[16][16];
        float s_ksc[16][14];
        alignas(8)  uint2 s_kpe[16][16];
        float s_high[16];
        float s_denom[16];
        float s_corr[16];
        uint8_t s_valid[16];
    } s_p2;
    __shared__ uint32_t s_sink_cnt[kRkvMaxSinkRows];

    const uint32_t head = h_base + wave;
    const bool active = (head < a.n_heads);
    uint2 qp[4];
    float p1_acc[16];
    G_CPTR(uint16_t) q_ptr = active
        ? (reinterpret_cast<G_CPTR(uint16_t)>(a.q_va) + (static_cast<uint64_t>(m) * a.n_heads + head) * kHeadDim)
        : nullptr;
    #pragma unroll
    for (int b = 0; b < 4; ++b) {
        p1_acc[b * 4 + 0] = 0.0f; p1_acc[b * 4 + 1] = 0.0f;
        p1_acc[b * 4 + 2] = 0.0f; p1_acc[b * 4 + 3] = 0.0f;
        if (active) {
            qp[b] = *reinterpret_cast<G_CPTR(uint2)>(q_ptr + static_cast<uint32_t>(b) * 128u + lane * 4u);
        } else {
            qp[b] = make_uint2(0u, 0u);
        }
    }
    float high = -1.0e30f;
    float denom = 0.0f;

    uint16_t* s_p1_f16 = reinterpret_cast<uint16_t*>(&s_p2);
    uint2* s_k_f16 = reinterpret_cast<uint2*>(s_p1_f16 + 16u * 512u);

    // Phase 1a: Exact FP16 sliding window.
    const uint32_t swa_lo = (k_start < swa_count) ? k_start : swa_count;
    const uint32_t swa_hi = (k_end < swa_count) ? k_end : swa_count;
    if (swa_lo < swa_hi) {
        G_CPTR(uint16_t) win_ptr = reinterpret_cast<G_CPTR(uint16_t)>(a.window_va);
        G_CPTR(uint16_t) rec_ptr = reinterpret_cast<G_CPTR(uint16_t)>(a.recent_kv_va);
        for (uint32_t k_base = swa_lo; k_base < swa_hi; k_base += kRkvTileKeys) {
            const uint32_t rem = swa_hi - k_base;
            const uint32_t n_kt = (rem < kRkvTileKeys) ? rem : kRkvTileKeys;
            if (wave < n_kt) {
                const uint32_t kpos = swa_first + k_base + wave;
                G_CPTR(uint16_t) k_row = (a.prefill_kv_len > 0u && kpos >= a.start_pos)
                    ? (rec_ptr + static_cast<uint64_t>(kpos - a.start_pos) * kHeadDim)
                    : (win_ptr + static_cast<uint64_t>(kpos % a.window_cap) * kHeadDim);
                for (uint32_t ui = lane; ui < 64u; ui += 32u) {
                    *reinterpret_cast<uint4*>(&s_k_f16[wave * 128u + ui * 2u]) = reinterpret_cast<G_CPTR(uint4)>(k_row)[ui];
                }
                if (lane == 0u) s_p2.s_valid[wave] = 1u;
            } else if (wave < kRkvTileKeys && lane == 0u) {
                s_p2.s_valid[wave] = 0u;
            }
            hix2_kir::kir_lds_barrier();
            if (active) {
                for (uint32_t kt = 0u; kt < n_kt; ++kt) {
                    if (s_p2.s_valid[kt] == 0u) continue;
                    float dot = 0.0f;
                    #pragma unroll
                    for (int b = 0; b < 4; ++b) {
                        const uint2 kv = s_k_f16[kt * 128u + static_cast<uint32_t>(b) * 32u + lane];
                        dot = rkv_dot2_h2(qp[b].x, kv.x, dot);
                        dot = rkv_dot2_h2(qp[b].y, kv.y, dot);
                    }
                    const float score = hix2_kir::rkv_wave_sum_asc_f32(dot) * a.scale;
                    float p;
                    if (score > high) {
                        const float c = rkv_exp_f32(high - score);
                        denom *= c;
                        #pragma unroll
                        for (int i = 0; i < 16; ++i) p1_acc[i] *= c;
                        high = score;
                        p = 1.0f;
                    } else {
                        p = rkv_exp_f32(score - high);
                    }
                    denom += p;
                    #pragma unroll
                    for (int b = 0; b < 4; ++b) {
                        const uint2 kv = s_k_f16[kt * 128u + static_cast<uint32_t>(b) * 32u + lane];
                        float k0, k1, k2, k3;
                        hix2_unpack_h2_word(kv.x, k0, k1);
                        hix2_unpack_h2_word(kv.y, k2, k3);
                        p1_acc[b * 4 + 0] = fmaf(p, k0, p1_acc[b * 4 + 0]);
                        p1_acc[b * 4 + 1] = fmaf(p, k1, p1_acc[b * 4 + 1]);
                        p1_acc[b * 4 + 2] = fmaf(p, k2, p1_acc[b * 4 + 2]);
                        p1_acc[b * 4 + 3] = fmaf(p, k3, p1_acc[b * 4 + 3]);
                    }
                }
            }
            hix2_kir::kir_lds_barrier();
        }
    }

    // Phase 1b: Exact FP16 sink rows hoisted before FWHT-32 basis change (512-thread cooperative scan).
    const uint32_t sel_lo = (k_start > swa_count) ? (k_start - swa_count) : 0u;
    const uint32_t sel_hi = (k_end > swa_count) ? (k_end - swa_count) : 0u;
    G_CPTR(uint16_t) sink_kv_ptr = (a.sink_kv_va != 0ull && a.sink_rows > 0u)
        ? reinterpret_cast<G_CPTR(uint16_t)>(a.sink_kv_va)
        : nullptr;
    rkv_phase1b_attend_sinks<512u>(sel_lo, sel_hi, a.sink_rows, sel_ptr, sink_kv_ptr, s_sink_cnt, active, lane, a.scale, qp, p1_acc, high, denom);

    // Transpose Phase 1 accumulator from (head=wave, dim=lane) to (dim=wave*32+lane, head=0..15).
    if (active) {
        #pragma unroll
        for (int b = 0; b < 4; ++b) {
            const uint32_t g = static_cast<uint32_t>(b) * 4u + g_in_b;
            if (g < kCGrp) rkv_fwht32_fwd_b4(p1_acc[b * 4 + 0], p1_acc[b * 4 + 1], p1_acc[b * 4 + 2], p1_acc[b * 4 + 3], g, lane);
            *reinterpret_cast<uint2*>(&s_p1_f16[wave * 512u + static_cast<uint32_t>(b) * 128u + lane * 4u]) = make_uint2(
                rkv_pack_h2(p1_acc[b * 4 + 0], p1_acc[b * 4 + 1]),
                rkv_pack_h2(p1_acc[b * 4 + 2], p1_acc[b * 4 + 3]));
        }
    }
    hix2_kir::kir_lds_barrier();
    float acc[16];
    #pragma unroll
    for (uint32_t h = 0u; h < 16u; ++h) {
        acc[h] = hix2_h_bits2f(s_p1_f16[h * 512u + wave * 32u + lane]);
    }
    hix2_kir::kir_lds_barrier();

    if (active) {
        if (lane == 0u) {
            s_p2.s_high[wave] = high * kRkvLog2e;
            s_p2.s_denom[wave] = denom;
        }
    } else if (lane == 0u) {
        s_p2.s_high[wave] = -1.0e30f;
        s_p2.s_denom[wave] = 0.0f;
    }

    // Phase 2: FA2-MLA 16x16x16 sdot4 Q.K + quantized sdot4 P.V (c_kv) + exact FP16 dot2 (k_pe).
    if (sel_lo < sel_hi && a.main_kv_va != 0ull && sel_ptr != nullptr) {
        if (active) {
            uint32_t qw[4] = { 0u, 0u, 0u, 0u };
            float qsv[4] = { 0.0f, 0.0f, 0.0f, 0.0f };
            #pragma unroll
            for (int b = 0; b < 4; ++b) {
                const uint32_t g = static_cast<uint32_t>(b) * 4u + g_in_b;
                if (g < kCGrp) {
                    float q0, q1, q2, q3;
                    hix2_unpack_h2_word(qp[b].x, q0, q1);
                    hix2_unpack_h2_word(qp[b].y, q2, q3);
                    rkv_fwht32_fwd_b4(q0, q1, q2, q3, g, lane);
                    float fu = 0.0f;
                    const float am = __builtin_bit_cast(float, hix2_group8_absmax_and_sum(q0, q1, q2, q3, fu));
                    qsv[b] = am * (1.0f / 127.0f) * a.scale * kRkvLog2e;
                    const float inv = (am > 0.0f) ? (127.0f / am) : 0.0f;
                    qw[b] = hix2_pack_i8x4_from_f(q0, q1, q2, q3, inv);
                } else {
                    s_p2.s_qpe[wave][(g - kCGrp) * 8u + t] = qp[b];
                }
            }
            s_p2.s_q[wave][lane] = make_uint4(qw[0], qw[1], qw[2], qw[3]);
            if (t == 0u) s_p2.s_qsc[wave][g_in_b] = make_float4(qsv[0], qsv[1], qsv[2], qsv[3]);
        }

        const float scale_l2 = a.scale * kRkvLog2e;
        const uint32_t skip_sink = (sink_kv_ptr != nullptr) ? a.sink_rows : 0u;
        G_CPTR(uint8_t) main_ptr = reinterpret_cast<G_CPTR(uint8_t)>(a.main_kv_va);

        auto load_sync = [&](uint32_t s_idx) __attribute__((always_inline)) {
            uint32_t t_ls = tid;
#if defined(__AMDGCN__)
            // Prevent LICM from hoisting 3 LDS write offsets across the outer loop (keeps RDNA2 at 64v/0 spill).
            asm volatile("" : "+v"(t_ls));
#endif
            const uint32_t w_ls = t_ls >> 5;
            const uint32_t l_ls = t_ls & 31u;
            uint8_t vld = 0u;
            if (s_idx < sel_hi) {
                const int32_t crow = sel_ptr[s_idx];
                if (crow >= 0 && static_cast<uint32_t>(crow) >= skip_sink) {
                    vld = 1u;
                    G_CPTR(uint8_t) rec = main_ptr + static_cast<uint64_t>(static_cast<uint32_t>(crow)) * kRowBytes;
                    if (lane < 28u) *reinterpret_cast<uint4*>(&s_p2.s_k_i8[w_ls][l_ls * 16u]) = reinterpret_cast<G_CPTR(uint4)>(rec)[lane];
                    if (lane < kCGrp) s_p2.s_ksc[w_ls][l_ls] = hix2_h_bits2f(reinterpret_cast<G_CPTR(uint16_t)>(rec + kCDim)[lane]);
                    if (lane < 16u) s_p2.s_kpe[w_ls][l_ls] = reinterpret_cast<G_CPTR(uint2)>(rec + kPeOff)[lane];
                }
            }
            if (vld == 0u) {
                if (lane < 28u) *reinterpret_cast<uint4*>(&s_p2.s_k_i8[w_ls][l_ls * 16u]) = make_uint4(0u, 0u, 0u, 0u);
                if (lane < kCGrp) s_p2.s_ksc[w_ls][l_ls] = 0.0f;
                if (lane < 16u) s_p2.s_kpe[w_ls][l_ls] = make_uint2(0u, 0u);
            }
            if (lane == 0u) s_p2.s_valid[wave] = vld;
        };

        for (uint32_t s_base = sel_lo; s_base < sel_hi; s_base += 16u) {
            load_sync(s_base + wave);
            hix2_kir::kir_lds_barrier();

            {
                uint32_t t_qk = tid;
#if defined(__AMDGCN__)
                // Keep Q.K LDS offsets local to stay at 64v/49s with 0v/0s spills on gfx1011/gfx1030.
                asm volatile("" : "+v"(t_qk));
#endif
                const uint32_t w_qk = t_qk >> 5;
                const uint32_t l_qk = t_qk & 31u;
                const uint32_t gb_qk = l_qk >> 3;
                const uint32_t tq_qk = l_qk & 7u;
                const uint32_t g0 = gb_qk;
                const uint32_t g1 = 4u + gb_qk;
                const uint32_t g2 = 8u + gb_qk;
                const uint32_t g3 = 12u + gb_qk;
                const bool is_c3 = (g3 < kCGrp);
                const int32_t kw0 = static_cast<int32_t>(*reinterpret_cast<const uint32_t*>(&s_p2.s_k_i8[w_qk][g0 * 32u + tq_qk * 4u]));
                const int32_t kw1 = static_cast<int32_t>(*reinterpret_cast<const uint32_t*>(&s_p2.s_k_i8[w_qk][g1 * 32u + tq_qk * 4u]));
                const int32_t kw2 = static_cast<int32_t>(*reinterpret_cast<const uint32_t*>(&s_p2.s_k_i8[w_qk][g2 * 32u + tq_qk * 4u]));
                const int32_t kw3 = is_c3 ? static_cast<int32_t>(*reinterpret_cast<const uint32_t*>(&s_p2.s_k_i8[w_qk][g3 * 32u + tq_qk * 4u])) : 0;
                const float ks0 = s_p2.s_ksc[w_qk][g0];
                const float ks1 = s_p2.s_ksc[w_qk][g1];
                const float ks2 = s_p2.s_ksc[w_qk][g2];
                const float ks3 = is_c3 ? s_p2.s_ksc[w_qk][g3] : scale_l2;
                const uint2 kpe = is_c3 ? make_uint2(0u, 0u) : s_p2.s_kpe[w_qk][(g3 - kCGrp) * 8u + tq_qk];
                const uint32_t qpe_idx = is_c3 ? 0u : ((g3 - kCGrp) * 8u + tq_qk);
                #pragma unroll
                for (uint32_t hb = 0u; hb < 16u; hb += 4u) {
                    float d[4];
                    #pragma unroll
                    for (uint32_t j = 0u; j < 4u; ++j) {
                        const uint32_t h = hb + j;
                        const uint4 qv = s_p2.s_q[h][lane];
                        const float4 qsv = s_p2.s_qsc[h][g_in_b];
                        const uint2 qpe_h = s_p2.s_qpe[h][qpe_idx];
                        float ad = fmaf(ks0 * qsv.x, static_cast<float>(hix2_kir::kir_dot4_i8(static_cast<int32_t>(qv.x), kw0, 0)), 0.0f);
                        ad = fmaf(ks1 * qsv.y, static_cast<float>(hix2_kir::kir_dot4_i8(static_cast<int32_t>(qv.y), kw1, 0)), ad);
                        ad = fmaf(ks2 * qsv.z, static_cast<float>(hix2_kir::kir_dot4_i8(static_cast<int32_t>(qv.z), kw2, 0)), ad);
                        float dp = rkv_dot2_h2(qpe_h.x, kpe.x, 0.0f);
                        dp = rkv_dot2_h2(qpe_h.y, kpe.y, dp);
                        const float term3 = is_c3 ? (qsv.w * static_cast<float>(hix2_kir::kir_dot4_i8(static_cast<int32_t>(qv.w), kw3, 0))) : dp;
                        d[j] = fmaf(ks3, term3, ad);
                    }
                    hix2_wave_sum4_f32(d[0], d[1], d[2], d[3]);
                    if (lane == 0u) {
                        s_p2.s_sc[hb + 0u][wave] = d[0];
                        s_p2.s_sc[hb + 1u][wave] = d[1];
                        s_p2.s_sc[hb + 2u][wave] = d[2];
                        s_p2.s_sc[hb + 3u][wave] = d[3];
                    }
                }
            }

            // Cooperative 4x4 byte transpose of s_k_i8[16][448] -> s_kvt[4][448] for sdot4 P.V.
            if (tid < 448u) {
                const uint32_t blk = tid / 112u;
                const uint32_t col = tid - blk * 112u;
                const uint32_t k0 = blk * 4u;
                const uint32_t w0 = *reinterpret_cast<const uint32_t*>(&s_p2.s_k_i8[k0 + 0u][col * 4u]);
                const uint32_t w1 = *reinterpret_cast<const uint32_t*>(&s_p2.s_k_i8[k0 + 1u][col * 4u]);
                const uint32_t w2 = *reinterpret_cast<const uint32_t*>(&s_p2.s_k_i8[k0 + 2u][col * 4u]);
                const uint32_t w3 = *reinterpret_cast<const uint32_t*>(&s_p2.s_k_i8[k0 + 3u][col * 4u]);
                const uint32_t p01 = __builtin_amdgcn_perm(w1, w0, 0x05010400u);
                const uint32_t p23 = __builtin_amdgcn_perm(w3, w2, 0x05010400u);
                const uint32_t q01 = __builtin_amdgcn_perm(w1, w0, 0x07030602u);
                const uint32_t q23 = __builtin_amdgcn_perm(w3, w2, 0x07030602u);
                *reinterpret_cast<uint4*>(&s_p2.s_kvt[blk][col * 4u]) = make_uint4(
                    __builtin_amdgcn_perm(p23, p01, 0x05040100u),
                    __builtin_amdgcn_perm(p23, p01, 0x07060302u),
                    __builtin_amdgcn_perm(q23, q01, 0x05040100u),
                    __builtin_amdgcn_perm(q23, q01, 0x07060302u));
            }
            hix2_kir::kir_lds_barrier();

            // Per-head online softmax across the 16 keys in this tile.
            {
                const uint32_t h = wave;
                const float sc_l = (lane < 16u && s_p2.s_valid[lane] != 0u) ? s_p2.s_sc[h][lane] : -1.0e30f;
                const float mx = hix2_kir::rkv_wave_max_f32(sc_l);
                float hi = s_p2.s_high[h];
                float dn = s_p2.s_denom[h];
                float corr = 1.0f;
                if (mx > hi) {
                    corr = rkv_exp2_f32(hi - mx);
                    dn *= corr;
                    hi = mx;
                }
                const float p_l = (lane < 16u && s_p2.s_valid[lane] != 0u) ? rkv_exp2_f32(sc_l - hi) : 0.0f;
                const float psum = hix2_kir::rkv_wave_sum_asc_f32(p_l);
                if (lane < 16u) s_p2.s_sc[h][lane] = p_l;
                if (lane == 0u) {
                    s_p2.s_high[h] = hi;
                    s_p2.s_denom[h] = dn + psum;
                    s_p2.s_corr[h] = corr;
                }
            }
            hix2_kir::kir_lds_barrier();
            #pragma unroll
            for (uint32_t h = 0u; h < 16u; ++h) acc[h] *= s_p2.s_corr[h];

            if (wave < kCGrp) {
                const uint32_t g = wave;
                const uint32_t d_base = g * 32u + lane;
                #pragma unroll 1
                for (uint32_t sb = 0u; sb < 2u; ++sb) {
                    const uint32_t k0 = sb * 8u;
                    float g_ksc[8];
                    #pragma unroll
                    for (uint32_t k = 0u; k < 8u; ++k) g_ksc[k] = s_p2.s_ksc[k0 + k][g];
                    int32_t pq0 = 0, pq1 = 0;
                    float psc_mine = 0.0f;
                    if (lane < 16u) {
                        const uint32_t h = lane;
                        float pg[8];
                        float mx = 0.0f;
                        #pragma unroll
                        for (uint32_t k = 0u; k < 8u; ++k) {
                            const float v = s_p2.s_sc[h][k0 + k] * g_ksc[k];
                            pg[k] = v;
                            mx = fmaxf(mx, v);
                        }
                        const float iv = 127.0f * __builtin_amdgcn_rcpf(fmaxf(mx, 1.0e-30f));
                        psc_mine = mx * (1.0f / 127.0f);
                        pq0 = static_cast<int32_t>(fmaf(pg[0], iv, 0.5f))
                            | (static_cast<int32_t>(fmaf(pg[1], iv, 0.5f)) << 8)
                            | (static_cast<int32_t>(fmaf(pg[2], iv, 0.5f)) << 16)
                            | (static_cast<int32_t>(fmaf(pg[3], iv, 0.5f)) << 24);
                        pq1 = static_cast<int32_t>(fmaf(pg[4], iv, 0.5f))
                            | (static_cast<int32_t>(fmaf(pg[5], iv, 0.5f)) << 8)
                            | (static_cast<int32_t>(fmaf(pg[6], iv, 0.5f)) << 16)
                            | (static_cast<int32_t>(fmaf(pg[7], iv, 0.5f)) << 24);
                    }
                    const uint32_t vt0 = s_p2.s_kvt[sb * 2u + 0u][d_base];
                    const uint32_t vt1 = s_p2.s_kvt[sb * 2u + 1u][d_base];
                    #pragma unroll
                    for (uint32_t h = 0u; h < 16u; ++h) {
                        const float psc_h = __builtin_bit_cast(float, __builtin_amdgcn_readlane(__builtin_bit_cast(int32_t, psc_mine), h));
                        int32_t ai = hix2_kir::kir_dot4_i8(__builtin_amdgcn_readlane(pq0, h), static_cast<int32_t>(vt0), 0);
                        ai = hix2_kir::kir_dot4_i8(__builtin_amdgcn_readlane(pq1, h), static_cast<int32_t>(vt1), ai);
                        acc[h] = fmaf(psc_h, static_cast<float>(ai), acc[h]);
                    }
                }
            } else {
                const uint32_t pe_d = (wave - kCGrp) * 32u + lane;
                #pragma unroll 1
                for (uint32_t sb = 0u; sb < 4u; ++sb) {
                    const uint32_t kbase = sb * 4u;
                    const uint32_t kv0 = static_cast<uint32_t>(reinterpret_cast<const uint16_t*>(s_p2.s_kpe[kbase + 0u])[pe_d])
                                       | (static_cast<uint32_t>(reinterpret_cast<const uint16_t*>(s_p2.s_kpe[kbase + 1u])[pe_d]) << 16);
                    const uint32_t kv1 = static_cast<uint32_t>(reinterpret_cast<const uint16_t*>(s_p2.s_kpe[kbase + 2u])[pe_d])
                                       | (static_cast<uint32_t>(reinterpret_cast<const uint16_t*>(s_p2.s_kpe[kbase + 3u])[pe_d]) << 16);
                    uint32_t pm0 = 0u, pm1 = 0u;
                    if (lane < 16u) {
                        pm0 = rkv_pack_h2(s_p2.s_sc[lane][kbase + 0u], s_p2.s_sc[lane][kbase + 1u]);
                        pm1 = rkv_pack_h2(s_p2.s_sc[lane][kbase + 2u], s_p2.s_sc[lane][kbase + 3u]);
                    }
                    #pragma unroll
                    for (uint32_t h = 0u; h < 16u; ++h) {
                        const float a0 = rkv_dot2_h2(static_cast<uint32_t>(__builtin_amdgcn_readlane(static_cast<int32_t>(pm0), h)), kv0, acc[h]);
                        acc[h] = rkv_dot2_h2(static_cast<uint32_t>(__builtin_amdgcn_readlane(static_cast<int32_t>(pm1), h)), kv1, a0);
                    }
                }
            }
            hix2_kir::kir_lds_barrier();
        }
    } else {
        // Ensure every wave's s_p2.s_high/s_denom write is visible before cross-wave epilogue reads.
        hix2_kir::kir_lds_barrier();
    }

    #pragma unroll
    for (uint32_t h = 0u; h < 16u; ++h) {
        const uint32_t hd = h_base + h;
        if (hd >= a.n_heads) continue;
        float v = acc[h];
        if (wave < kCGrp) v = hix2_kir::rkv_fwht32_inv(v, lane, wave);
        const float hi = s_p2.s_high[h] * kRkvLn2;
        const float dn = s_p2.s_denom[h];
        if (split_k > 1u) {
            const uint64_t lse_idx = (static_cast<uint64_t>(m) * split_k + sp) * a.n_heads + hd;
            if (wave == 0u && lane == 0u) {
                reinterpret_cast<G_PTR(float2)>(a.partial_lse_va)[lse_idx] = (dn > 0.0f)
                    ? make_float2(hi, dn)
                    : make_float2(-1.0e30f, 0.0f);
            }
            if (dn > 0.0f) {
                reinterpret_cast<G_PTR(float)>(a.partial_o_va)[lse_idx * kHeadDim + wave * 32u + lane] = v;
            }
        } else {
            const float sv = reinterpret_cast<G_CPTR(float)>(a.sink_va)[hd];
            const float mh = fmaxf(hi, sv);
            const float cw = (dn > 0.0f) ? rkv_exp_f32(hi - mh) : 0.0f;
            const float td = rkv_exp_f32(sv - mh) + ((dn > 0.0f) ? (dn * cw) : 0.0f);
            const float so = (td > 0.0f) ? (cw / td) : 0.0f;
            reinterpret_cast<G_PTR(uint16_t)>(a.out_va)[(static_cast<uint64_t>(m) * a.n_heads + hd) * kHeadDim + wave * 32u + lane] =
                hix2_f2h_bits(v * so);
        }
    }
}

extern "C" __global__ KIR_LAUNCH_BOUNDS_W32(256, 12)
void hix2_ds41_sparse_mla_rkv_6b(Hix2Ds41SparseMlaRkvArgs a) {
    if (!rkv_mla_valid_geom(a.head_dim, a.rope_dim, HIX2_KV_MODE_HI2_6B)) return;
    rkv_sparse_mla_mqa8_impl<6u, false>(a);
}

extern "C" __global__ KIR_LAUNCH_BOUNDS_W32(256, 12)
void hix2_ds41_sparse_mla_rkv_5b(Hix2Ds41SparseMlaRkvArgs a) {
    if (!rkv_mla_valid_geom(a.head_dim, a.rope_dim, HIX2_KV_MODE_HI2_5B)) return;
    rkv_sparse_mla_mqa8_impl<5u, false>(a);
}

extern "C" __global__ KIR_LAUNCH_BOUNDS_W32(256, 12)
void hix2_ds41_sparse_mla_rkv_4b(Hix2Ds41SparseMlaRkvArgs a) {
    if (!rkv_mla_valid_geom(a.head_dim, a.rope_dim, HIX2_KV_MODE_HI2_4B)) return;
    rkv_sparse_mla_mqa8_impl<4u, false>(a);
}

extern "C" __global__ KIR_LAUNCH_BOUNDS_W32(256, 12)
void hix2_ds41_sparse_mla_rkv_hi4(Hix2Ds41SparseMlaRkvArgs a) {
    if (!rkv_mla_valid_geom(a.head_dim, a.rope_dim, HIX2_KV_MODE_HI4_KV)) return;
    // UseSdot4 keeps only qp[3] live for the k_pe tail (c_dim >= 384 => only b==3 has g >= c_grp).
    if ((a.head_dim - a.rope_dim) < 384u) return;
    rkv_sparse_mla_mqa8_impl<4u, true>(a);
}

namespace {

constexpr uint32_t kFp8HeadDim = 512u;
constexpr uint32_t kFp8RopeDim = 64u;
constexpr uint32_t kFp8CDim = 448u;
constexpr uint32_t kFp8CGrp = 14u;

__device__ __forceinline__ uint8_t rkv_f32_to_e5m2_rne(float x) {
    const uint16_t h = hix2_f2h_bits(x);
    const uint32_t sign = (h >> 8) & 0x80u;
    const uint32_t mag = h & 0x7FFFu;
    if (mag > 0x7C00u) return static_cast<uint8_t>(sign | 0x7Fu);
    if (mag == 0x7C00u) return static_cast<uint8_t>(sign | 0x7Bu);
    const uint32_t round_bit = 0x7Fu + ((mag >> 8) & 1u);
    uint32_t q = (mag + round_bit) >> 8;
    if (q > 0x7Bu) q = 0x7Bu; // clamp overflow to max finite E5M2 (57344.0) to avoid Inf-Inf NaN
    return static_cast<uint8_t>(sign | q);
}

__device__ __forceinline__ uint8_t rkv_f32_to_e4m3fn_rne(float x) {
    const uint32_t bits = __float_as_uint(x);
    const uint32_t sign = (bits >> 24) & 0x80u;
    const float ax = fabsf(x);
    if (!(ax > 0.0f)) return static_cast<uint8_t>(sign);
    const float clamped = (ax > 448.0f) ? 448.0f : ax;
    const uint32_t cb = __float_as_uint(clamped);
    const int32_t exp_unb = static_cast<int32_t>((cb >> 23) & 0xFFu) - 127;
    if (exp_unb < -6) {
        const uint32_t man = static_cast<uint32_t>(rintf(clamped * 512.0f));
        return static_cast<uint8_t>(sign | ((man > 8u) ? 8u : man));
    }
    const int32_t e = exp_unb + 7;
    const uint32_t frac23 = cb & 0x7FFFFFu;
    const uint32_t round_add = 0x07FFFFu + ((frac23 >> 20) & 1u);
    uint32_t q = (static_cast<uint32_t>(e) << 3) | (frac23 >> 20);
    if ((frac23 & 0x0FFFFFu) > (0x0FFFFFu - round_add)) {
        q += 1u;
    }
    if (q > 0x7Eu) q = 0x7Eu;
    return static_cast<uint8_t>(sign | q);
}

// 1x v_perm_b32 per half2: IEEE E5M2 shares FP16's exponent bias (15).
__device__ __forceinline__ uint2 rkv_e5m2x4_to_h2_pair(uint32_t w) {
    return make_uint2(
        __builtin_amdgcn_perm(0u, w, 0x01040004u),
        __builtin_amdgcn_perm(0u, w, 0x03040204u));
}

// Bit-exact E4M3FN -> half2 * 2^-8 (normals, subnormals, +-0.0); x256 folded into row scale.
__device__ __forceinline__ uint2 rkv_e4m3x4_to_h2_pair_scaled(uint32_t w) {
    const uint32_t p0 = __builtin_amdgcn_perm(0u, w, 0x01040004u);
    const uint32_t p1 = __builtin_amdgcn_perm(0u, w, 0x03040204u);
    return make_uint2(
        (p0 & 0x80008000u) | ((p0 & 0x7F007F00u) >> 1),
        (p1 & 0x80008000u) | ((p1 & 0x7F007F00u) >> 1));
}

// Quantize DSv4.1 MLA FP16 rows into FP8 (E4M3FN + FWHT-32 + 1 fp16 row scale = 528 B,
// or raw E5M2 with 0 scales = 512 B) and copy sink rows [0..3] verbatim into sink_f16_va.
// Grid: (n_rows, 1, 1), Block: (256, 1, 1).
template <bool IsE4M3, bool IsRot>
__device__ __forceinline__ void rkv_fp8_quant_512_64_impl(Hix2Ds41KvQuantRkvArgs a) {
    const uint32_t row = blockIdx.x;
    const uint32_t tid = threadIdx.x;
    if (row >= a.n_rows || tid >= 256u) return;
    if (a.head_dim != kFp8HeadDim || a.rope_dim != kFp8RopeDim) return;

    const uint32_t wave = tid >> 5;
    const uint32_t lane = tid & 31u;
    const uint32_t min_rb = IsE4M3 ? 528u : 512u;
    const uint32_t row_bytes = (a.row_bytes >= min_rb) ? a.row_bytes : min_rb;
    const uint32_t src_stride = (a.src_stride > 0u) ? a.src_stride : kFp8HeadDim;

    G_CPTR(uint16_t) src = reinterpret_cast<G_CPTR(uint16_t)>(a.src_f16_va) + static_cast<uint64_t>(row) * src_stride;
    G_PTR(uint8_t) dst = reinterpret_cast<G_PTR(uint8_t)>(a.dst_rkv_va) + static_cast<uint64_t>(row) * row_bytes;

    const uint32_t d0 = tid * 2u;
    const uint16_t h0 = src[d0 + 0u];
    const uint16_t h1 = src[d0 + 1u];

    const uint32_t logical_row = a.row_start + row;
    if (a.sink_f16_va != 0ull && logical_row < kRkvMaxSinkRows) {
        G_PTR(uint16_t) srow = reinterpret_cast<G_PTR(uint16_t)>(a.sink_f16_va) +
            static_cast<uint64_t>(logical_row) * kFp8HeadDim;
        srow[d0 + 0u] = h0;
        srow[d0 + 1u] = h1;
    }

    float v0 = hix2_h_bits2f(h0);
    float v1 = hix2_h_bits2f(h1);

    if constexpr (IsRot) {
        __shared__ float s_x[kFp8HeadDim];
        s_x[d0 + 0u] = v0;
        s_x[d0 + 1u] = v1;
        hix2_kir::kir_lds_barrier();
        const uint32_t g0 = wave;
        if (g0 < kFp8CGrp) {
            s_x[g0 * 32u + lane] = hix2_kir::rkv_fwht32_fwd(s_x[g0 * 32u + lane], lane, g0);
        }
        const uint32_t g1 = wave + 8u;
        if (g1 < kFp8CGrp) {
            s_x[g1 * 32u + lane] = hix2_kir::rkv_fwht32_fwd(s_x[g1 * 32u + lane], lane, g1);
        }
        hix2_kir::kir_lds_barrier();
        v0 = s_x[d0 + 0u];
        v1 = s_x[d0 + 1u];
    }

    if constexpr (IsE4M3) {
        __shared__ float s_max[8];
        float am = fmaxf(fabsf(v0), fabsf(v1));
        am = hix2_kir::rkv_wave_max_f32(am);
        if (lane == 0u) s_max[wave] = am;
        hix2_kir::kir_lds_barrier();
        if (tid == 0u) {
            float m = s_max[0];
            #pragma unroll
            for (int w = 1; w < 8; ++w) m = fmaxf(m, s_max[w]);
            const float sc = (m > 0.0f) ? (m * (1.0f / 448.0f)) : 1.0f;
            uint16_t sc_h = hix2_f2h_bits(sc);
            if (m > 0.0f && (sc_h & 0x7FFFu) == 0u) sc_h = 0x0001u; // smallest positive FP16 subnormal (2^-24)
            reinterpret_cast<G_PTR(uint16_t)>(dst + 512u)[0] = sc_h;
            const float sc_f = hix2_h_bits2f(sc_h);
            s_max[0] = (m > 0.0f && sc_f > 0.0f) ? (1.0f / sc_f) : 0.0f;
        }
        hix2_kir::kir_lds_barrier();
        const float inv = s_max[0];
        dst[d0 + 0u] = rkv_f32_to_e4m3fn_rne(v0 * inv);
        dst[d0 + 1u] = rkv_f32_to_e4m3fn_rne(v1 * inv);
    } else {
        dst[d0 + 0u] = rkv_f32_to_e5m2_rne(v0);
        dst[d0 + 1u] = rkv_f32_to_e5m2_rne(v1);
    }
}

template <bool IsE4M3, bool IsRot>
__device__ __forceinline__ void rkv_fp8_mla_512_64_impl(const Hix2Ds41SparseMlaRkvArgs& a) {
    constexpr uint32_t kMinRowBytes = IsE4M3 ? 528u : 512u;
    const uint32_t row_bytes = (a.row_bytes >= kMinRowBytes) ? a.row_bytes : kMinRowBytes;
    const uint32_t wave = threadIdx.x >> 5;
    const uint32_t lane = threadIdx.x & 31u;
    const uint32_t g_in_b = lane >> 3;
    const uint32_t head = blockIdx.x * 8u + wave;
    const uint32_t m = blockIdx.y;
    const uint32_t sp = blockIdx.z;
    const uint32_t split_k = (a.split_k > 0u) ? a.split_k : 1u;

    if (m >= a.m_tokens || sp >= split_k) return;
    const bool active = (head < a.n_heads);

    const uint32_t cur_pos = a.start_pos + m;
    const uint32_t swa_count = ((cur_pos + 1u) < a.window_cap) ? (cur_pos + 1u) : a.window_cap;
    const uint32_t swa_first = cur_pos + 1u - swa_count;

    G_CPTR(int32_t) sel_ptr = (a.selected_va != 0ull)
        ? (reinterpret_cast<G_CPTR(int32_t)>(a.selected_va) + static_cast<uint64_t>(m) * a.selected_stride)
        : nullptr;
    const uint32_t sel_avail = (a.ratio > 0u && sel_ptr != nullptr) ? ((cur_pos + 1u) / a.ratio) : 0u;
    const uint32_t sel_count = (sel_avail < a.selected_k) ? sel_avail : a.selected_k;
    const uint32_t total_keys = swa_count + sel_count;

    const uint32_t chunk = (total_keys + split_k - 1u) / split_k;
    const uint32_t k_start = sp * chunk;
    const uint32_t k_end = ((k_start + chunk) < total_keys) ? (k_start + chunk) : total_keys;

    __shared__ union {
        uint2 k_f16[kRkvTileKeys][128];
        uint32_t k_fp8[2][kRkvTileKeys][128];
    } s_m;
    __shared__ float s_row_sc[2][kRkvTileKeys];
    __shared__ uint8_t s_valid[2][kRkvTileKeys];
    __shared__ uint32_t s_sink_cnt[kRkvMaxSinkRows];

    uint2 qp[4];
    float acc[16];
    G_CPTR(uint16_t) q_ptr = active
        ? (reinterpret_cast<G_CPTR(uint16_t)>(a.q_va) + (static_cast<uint64_t>(m) * a.n_heads + head) * kFp8HeadDim)
        : nullptr;
    #pragma unroll
    for (int b = 0; b < 4; ++b) {
        const uint32_t d = static_cast<uint32_t>(b) * 128u + lane * 4u;
        acc[b * 4 + 0] = 0.0f; acc[b * 4 + 1] = 0.0f;
        acc[b * 4 + 2] = 0.0f; acc[b * 4 + 3] = 0.0f;
        if (active) {
            qp[b] = *reinterpret_cast<G_CPTR(uint2)>(q_ptr + d);
        } else {
            qp[b] = make_uint2(0u, 0u);
        }
    }

    float high = -1.0e30f;
    float denom = 0.0f;

    // Phase 1a: Exact FP16 sliding window.
    const uint32_t swa_lo = (k_start < swa_count) ? k_start : swa_count;
    const uint32_t swa_hi = (k_end < swa_count) ? k_end : swa_count;
    if (swa_lo < swa_hi) {
        G_CPTR(uint16_t) win_ptr = reinterpret_cast<G_CPTR(uint16_t)>(a.window_va);
        G_CPTR(uint16_t) rec_ptr = reinterpret_cast<G_CPTR(uint16_t)>(a.recent_kv_va);
        for (uint32_t k_base = swa_lo; k_base < swa_hi; k_base += kRkvTileKeys) {
            const uint32_t rem = swa_hi - k_base;
            const uint32_t n_kt = (rem < kRkvTileKeys) ? rem : kRkvTileKeys;
            if (wave < n_kt) {
                const uint32_t kpos = swa_first + k_base + wave;
                G_CPTR(uint16_t) k_row = (a.prefill_kv_len > 0u && kpos >= a.start_pos)
                    ? (rec_ptr + static_cast<uint64_t>(kpos - a.start_pos) * kFp8HeadDim)
                    : (win_ptr + static_cast<uint64_t>(kpos % a.window_cap) * kFp8HeadDim);
                for (uint32_t ui = lane; ui < 64u; ui += 32u) {
                    *reinterpret_cast<uint4*>(&s_m.k_f16[wave][ui * 2u]) = reinterpret_cast<G_CPTR(uint4)>(k_row)[ui];
                }
                if (lane == 0u) s_valid[0][wave] = 1u;
            } else if (lane == 0u) {
                s_valid[0][wave] = 0u;
            }
            hix2_kir::kir_lds_barrier();
            if (active) {
                for (uint32_t kt = 0u; kt < n_kt; ++kt) {
                    if (s_valid[0][kt] == 0u) continue;
                    float dot = 0.0f;
                    #pragma unroll
                    for (int b = 0; b < 4; ++b) {
                        const uint2 kv = s_m.k_f16[kt][static_cast<uint32_t>(b) * 32u + lane];
                        dot = rkv_dot2_h2(qp[b].x, kv.x, dot);
                        dot = rkv_dot2_h2(qp[b].y, kv.y, dot);
                    }
                    const float score = hix2_kir::rkv_wave_sum_asc_f32(dot) * a.scale;
                    float p;
                    if (score > high) {
                        const float corr = rkv_exp_f32(high - score);
                        denom *= corr;
                        #pragma unroll
                        for (int i = 0; i < 16; ++i) acc[i] *= corr;
                        high = score;
                        p = 1.0f;
                    } else {
                        p = rkv_exp_f32(score - high);
                    }
                    denom += p;
                    #pragma unroll
                    for (int b = 0; b < 4; ++b) {
                        const uint2 kv = s_m.k_f16[kt][static_cast<uint32_t>(b) * 32u + lane];
                        float k0, k1, k2, k3;
                        hix2_unpack_h2_word(kv.x, k0, k1);
                        hix2_unpack_h2_word(kv.y, k2, k3);
                        acc[b * 4 + 0] = fmaf(p, k0, acc[b * 4 + 0]);
                        acc[b * 4 + 1] = fmaf(p, k1, acc[b * 4 + 1]);
                        acc[b * 4 + 2] = fmaf(p, k2, acc[b * 4 + 2]);
                        acc[b * 4 + 3] = fmaf(p, k3, acc[b * 4 + 3]);
                    }
                }
            }
            hix2_kir::kir_lds_barrier();
        }
    }

    // Phase 1b: Exact FP16 sink rows hoisted before FWHT-32 basis change (cooperative scan).
    const uint32_t sel_lo = (k_start > swa_count) ? (k_start - swa_count) : 0u;
    const uint32_t sel_hi = (k_end > swa_count) ? (k_end - swa_count) : 0u;
    G_CPTR(uint16_t) sink_kv_ptr = (a.sink_kv_va != 0ull && a.sink_rows > 0u)
        ? reinterpret_cast<G_CPTR(uint16_t)>(a.sink_kv_va)
        : nullptr;
    rkv_phase1b_attend_sinks(sel_lo, sel_hi, a.sink_rows, sel_ptr, sink_kv_ptr, s_sink_cnt, active, lane, a.scale, qp, acc, high, denom);

    // Phase 2: Double-buffered FP8 (512 B exact -> 1x uint4/lane, zero tail load).
    if (sel_lo < sel_hi && a.main_kv_va != 0ull && sel_ptr != nullptr) {
        if constexpr (IsRot) {
            if (active) {
                #pragma unroll
                for (int b = 0; b < 4; ++b) {
                    const uint32_t g = static_cast<uint32_t>(b) * 4u + g_in_b;
                    if (g < kFp8CGrp) {
                        float q0, q1, q2, q3;
                        hix2_unpack_h2_word(qp[b].x, q0, q1);
                        hix2_unpack_h2_word(qp[b].y, q2, q3);
                        rkv_fwht32_fwd_b4(q0, q1, q2, q3, g, lane);
                        qp[b] = make_uint2(rkv_pack_h2(q0, q1), rkv_pack_h2(q2, q3));
                        rkv_fwht32_fwd_b4(acc[b * 4 + 0], acc[b * 4 + 1], acc[b * 4 + 2], acc[b * 4 + 3], g, lane);
                    }
                }
            }
        }

        G_CPTR(uint8_t) main_ptr = reinterpret_cast<G_CPTR(uint8_t)>(a.main_kv_va);
        const uint32_t skip_sink = (sink_kv_ptr != nullptr) ? a.sink_rows : 0u;

        auto prefetch_fp8 = [&](uint32_t buf, uint32_t s_idx) __attribute__((always_inline)) {
            if (s_idx >= sel_hi) {
                if (lane == 0u) s_valid[buf][wave] = 0u;
                return;
            }
            const int32_t crow = sel_ptr[s_idx];
            if (crow < 0 || static_cast<uint32_t>(crow) < skip_sink) {
                if (lane == 0u) s_valid[buf][wave] = 0u;
                return;
            }
            G_CPTR(uint8_t) rec = main_ptr + static_cast<uint64_t>(static_cast<uint32_t>(crow)) * row_bytes;
            *reinterpret_cast<uint4*>(&s_m.k_fp8[buf][wave][lane * 4u]) =
                reinterpret_cast<G_CPTR(uint4)>(rec)[lane];
            if (lane == 0u) {
                s_valid[buf][wave] = 1u;
                if constexpr (IsE4M3) {
                    s_row_sc[buf][wave] = hix2_h_bits2f(reinterpret_cast<G_CPTR(uint16_t)>(rec + 512u)[0]) * 256.0f;
                }
            }
        };

        prefetch_fp8(0u, sel_lo + wave);
        hix2_kir::kir_lds_barrier();

        uint32_t cur_buf = 0u;
        for (uint32_t s_base = sel_lo; s_base < sel_hi; s_base += kRkvTileKeys) {
            const uint32_t nxt_buf = cur_buf ^ 1u;
            const bool has_next = (s_base + kRkvTileKeys < sel_hi);
            if (has_next) prefetch_fp8(nxt_buf, s_base + kRkvTileKeys + wave);

            if (active) {
                const uint32_t rem = sel_hi - s_base;
                const uint32_t n_kt = (rem < kRkvTileKeys) ? rem : kRkvTileKeys;
                for (uint32_t kt = 0u; kt < n_kt; ++kt) {
                    if (s_valid[cur_buf][kt] == 0u) continue;
                    const uint32_t* rec_u32 = &s_m.k_fp8[cur_buf][kt][0];
                    const float row_sc = IsE4M3 ? s_row_sc[cur_buf][kt] : 1.0f;
                    uint2 kh2[4];
                    float dot = 0.0f;
                    #pragma unroll
                    for (int b = 0; b < 4; ++b) {
                        const uint32_t kw = rec_u32[static_cast<uint32_t>(b) * 32u + lane];
                        kh2[b] = IsE4M3 ? rkv_e4m3x4_to_h2_pair_scaled(kw) : rkv_e5m2x4_to_h2_pair(kw);
                        dot = rkv_dot2_h2(qp[b].x, kh2[b].x, dot);
                        dot = rkv_dot2_h2(qp[b].y, kh2[b].y, dot);
                    }
                    const float score = hix2_kir::rkv_wave_sum_asc_f32(dot) * (IsE4M3 ? (row_sc * a.scale) : a.scale);
                    float p;
                    if (score > high) {
                        const float corr = rkv_exp_f32(high - score);
                        denom *= corr;
                        #pragma unroll
                        for (int i = 0; i < 16; ++i) acc[i] *= corr;
                        high = score;
                        p = 1.0f;
                    } else {
                        p = rkv_exp_f32(score - high);
                    }
                    denom += p;
                    const float p_pv = IsE4M3 ? (p * row_sc) : p;
                    #pragma unroll
                    for (int b = 0; b < 4; ++b) {
                        float k0, k1, k2, k3;
                        hix2_unpack_h2_word(kh2[b].x, k0, k1);
                        hix2_unpack_h2_word(kh2[b].y, k2, k3);
                        acc[b * 4 + 0] = fmaf(p_pv, k0, acc[b * 4 + 0]);
                        acc[b * 4 + 1] = fmaf(p_pv, k1, acc[b * 4 + 1]);
                        acc[b * 4 + 2] = fmaf(p_pv, k2, acc[b * 4 + 2]);
                        acc[b * 4 + 3] = fmaf(p_pv, k3, acc[b * 4 + 3]);
                    }
                }
            }
            if (has_next) hix2_kir::kir_lds_barrier();
            cur_buf = nxt_buf;
        }

        if constexpr (IsRot) {
            if (active) {
                #pragma unroll
                for (int b = 0; b < 4; ++b) {
                    const uint32_t g = static_cast<uint32_t>(b) * 4u + g_in_b;
                    if (g < kFp8CGrp) {
                        rkv_fwht32_inv_b4(acc[b * 4 + 0], acc[b * 4 + 1], acc[b * 4 + 2], acc[b * 4 + 3], g, lane);
                    }
                }
            }
        }
    }

    if (!active) return;

    if (split_k > 1u) {
        const uint64_t lse_idx = (static_cast<uint64_t>(m) * split_k + sp) * a.n_heads + head;
        reinterpret_cast<G_PTR(float2)>(a.partial_lse_va)[lse_idx] = (denom > 0.0f)
            ? make_float2(high, denom)
            : make_float2(-1.0e30f, 0.0f);
        if (denom > 0.0f) {
            G_PTR(float) po_row = reinterpret_cast<G_PTR(float)>(a.partial_o_va) + lse_idx * kFp8HeadDim;
            #pragma unroll
            for (int b = 0; b < 4; ++b) {
                const uint32_t d = static_cast<uint32_t>(b) * 128u + lane * 4u;
                *reinterpret_cast<G_PTR(float4)>(po_row + d) = make_float4(
                    acc[b * 4 + 0], acc[b * 4 + 1], acc[b * 4 + 2], acc[b * 4 + 3]);
            }
        }
        return;
    }

    const float sink_val = reinterpret_cast<G_CPTR(float)>(a.sink_va)[head];
    const float max_high = fmaxf(high, sink_val);
    const float corr_w = (denom > 0.0f) ? rkv_exp_f32(high - max_high) : 0.0f;
    const float tot_denom = rkv_exp_f32(sink_val - max_high) + ((denom > 0.0f) ? (denom * corr_w) : 0.0f);
    const float scale_out = (tot_denom > 0.0f) ? (corr_w / tot_denom) : 0.0f;

    G_PTR(uint16_t) out_row = reinterpret_cast<G_PTR(uint16_t)>(a.out_va) +
        (static_cast<uint64_t>(m) * a.n_heads + head) * kFp8HeadDim;
    #pragma unroll
    for (int b = 0; b < 4; ++b) {
        const uint32_t d = static_cast<uint32_t>(b) * 128u + lane * 4u;
        *reinterpret_cast<G_PTR(uint2)>(out_row + d) = make_uint2(
            rkv_pack_h2(acc[b * 4 + 0] * scale_out, acc[b * 4 + 1] * scale_out),
            rkv_pack_h2(acc[b * 4 + 2] * scale_out, acc[b * 4 + 3] * scale_out));
    }
}

} // namespace

extern "C" __global__ __launch_bounds__(256)
void hix2_ds41_kv_quant_fp8_e4m3(Hix2Ds41KvQuantRkvArgs a) {
    rkv_fp8_quant_512_64_impl<true, true>(a);
}

extern "C" __global__ __launch_bounds__(256)
void hix2_ds41_kv_quant_fp8_e5m2(Hix2Ds41KvQuantRkvArgs a) {
    rkv_fp8_quant_512_64_impl<false, false>(a);
}

extern "C" __global__ KIR_LAUNCH_BOUNDS_W32(256, 16)
void hix2_ds41_sparse_mla_rkv_fp8_e4m3(Hix2Ds41SparseMlaRkvArgs a) {
    if (a.head_dim != kFp8HeadDim || a.rope_dim != kFp8RopeDim) return;
    rkv_fp8_mla_512_64_impl<true, true>(a);
}

extern "C" __global__ KIR_LAUNCH_BOUNDS_W32(256, 16)
void hix2_ds41_sparse_mla_rkv_fp8_e5m2(Hix2Ds41SparseMlaRkvArgs a) {
    if (a.head_dim != kFp8HeadDim || a.rope_dim != kFp8RopeDim) return;
    rkv_fp8_mla_512_64_impl<false, false>(a);
}
