#pragma once
// HIX2-KIR Unified Wave32 DPP / v_permlanex16_b32 / ds_swizzle Reduction Primitives.
//
// Design baseline: HIX2-KIR Roadmap 10K Phase 1 (zero-conflict shared header).
// Replaces per-model block_sum_* and duplicated ds_swizzle helpers:
//   - wave_sum_f32_dpp / wave_max_f32_dpp: zero-LDS intra-row DPP + cross-row permlanex16
//     (requires active full Wave32 / uniform exec).
//   - wave_sum_f32_swz / wave_max_f32_swz: exact ds_swizzle butterfly fallback.
//   - block_sum_f32<BlockThreads> / block_max_f32<BlockThreads> / block_argmax<BlockThreads>.

#include "hix2_rdna.h"
#include "hix2_kir_swz.h"

#include <stdint.h>

namespace hix2_kir {

// AMDGPU DPP16 control codes (verified GFX10/11 ISA).
namespace dpp_ctrl {
inline constexpr int kQuadPerm1032 = 0xB1;    // lane ^ 1
inline constexpr int kQuadPerm2301 = 0x4E;    // lane ^ 2
inline constexpr int kRowMirror = 0x140;      // 15 - (lane % 16)
inline constexpr int kRowHalfMirror = 0x141;  // 7 - (lane % 8)
inline constexpr int kRowMaskAll = 0xF;
inline constexpr int kBankMaskAll = 0xF;
// dpp8:[4,5,6,7,0,1,2,3] -> lane ^ 4 within each 8-lane segment.
inline constexpr uint32_t kDpp8Xor4 =
    (4u << 0) | (5u << 3) | (6u << 6) | (7u << 9) |
    (0u << 12) | (1u << 15) | (2u << 18) | (3u << 21);
// v_permlanex16_b32 identity selectors across the opposite 16-lane half -> lane ^ 16.
inline constexpr uint32_t kPermLaneX16SelLo = 0x76543210u;
inline constexpr uint32_t kPermLaneX16SelHi = 0xFEDCBA98u;
// dpp8:[n,n,n,n,n,n,n,n] broadcast selector inside each 8-lane DPP8 segment.
inline constexpr uint32_t kDpp8Bcast(int n) {
    return 0x00249249u * static_cast<uint32_t>(n & 7);
}
} // namespace dpp_ctrl

// ---------------------------------------------------------------------------
// Full-Rate DPP8 Row-Share Replacement (gfx1030; radiance PR #57, Apache-2.0)
// ---------------------------------------------------------------------------
// On gfx1030, DPP16 row_share (0x150+N) issues at half rate. Placing lanes
// 0..7 (or 8..15 when HiHalf==true) into both 8-lane segments of each 16-lane
// row via v_permlane16_b32 allows every subsequent broadcast to use full-rate
// dpp8:[n8,...,n8]. Bit-identical to row_share<N> with all 32 lanes active.
template <bool HiHalf>
__device__ __forceinline__ uint32_t dpp_place_half_u32(uint32_t v) {
#if defined(HIX2_RDNA)
    constexpr uint32_t sel = HiHalf ? dpp_ctrl::kPermLaneX16SelHi : dpp_ctrl::kPermLaneX16SelLo;
    return static_cast<uint32_t>(
        __builtin_amdgcn_permlane16(static_cast<int>(v), static_cast<int>(v), sel, sel, false, false));
#else
    return v;
#endif
}

template <int LaneIn8>
__device__ __forceinline__ uint32_t dpp8_bcast_u32(uint32_t placed) {
    static_assert(LaneIn8 >= 0 && LaneIn8 < 8, "LaneIn8 must be in 0..7");
#if defined(HIX2_RDNA)
    return __builtin_amdgcn_mov_dpp8(placed, dpp_ctrl::kDpp8Bcast(LaneIn8));
#else
    return placed;
#endif
}

template <int N>
__device__ __forceinline__ uint32_t dpp_row_share_dpp8(uint32_t v) {
    static_assert(N >= 0 && N < 16, "row_share lane must be in 0..15");
#if defined(HIX2_RDNA)
    return dpp8_bcast_u32<N & 7>(dpp_place_half_u32<(N >= 8)>(v));
#else
    return v;
#endif
}

// Dispatches to full-rate permlane16+dpp8 on RDNA2 (gfx1030) while preserving
// existing row_share DPP16 on RDNA1/RDNA3.
template <int N>
__device__ __forceinline__ uint32_t dpp_row_share_fast(uint32_t v) {
    static_assert(N >= 0 && N < 16, "row_share lane must be in 0..15");
#if defined(HIX2_RDNA2)
    return dpp_row_share_dpp8<N>(v);
#elif defined(HIX2_RDNA)
    return static_cast<uint32_t>(
        __builtin_amdgcn_update_dpp(0, static_cast<int>(v), 0x150 + N, dpp_ctrl::kRowMaskAll, dpp_ctrl::kBankMaskAll, false));
#else
    return v;
#endif
}

// ---------------------------------------------------------------------------
// Exact Lane-XOR Shuffle (ds_swizzle in hix2_kir_swz.h / permlanex16 / DPP)
// ---------------------------------------------------------------------------

// Fast exact xor-16 across Wave32 half-waves via v_permlanex16_b32 (zero LDS).
__device__ __forceinline__ int shfl_xor16_i32_permlane(int v) {
#if defined(HIX2_RDNA)
    return __builtin_amdgcn_permlanex16(
        v, v,
        dpp_ctrl::kPermLaneX16SelLo,
        dpp_ctrl::kPermLaneX16SelHi,
        false,
        false);
#else
    return v;
#endif
}

__device__ __forceinline__ float shfl_xor16_f32_permlane(float v) {
    return __builtin_bit_cast(float, shfl_xor16_i32_permlane(__builtin_bit_cast(int, v)));
}

// Zero-LDS exact XOR shuffle picking DPP16 / DPP8 / permlanex16 when possible, else ds_swizzle.
template <int Mask>
__device__ __forceinline__ int shfl_xor_i32(int v) {
    static_assert(Mask >= 1 && Mask < kWaveSize && ((Mask & (Mask - 1)) == 0), "Mask must be pow2 < 32");
#if defined(HIX2_RDNA)
    if constexpr (Mask == 1) {
        return __builtin_amdgcn_update_dpp(
            v, v, dpp_ctrl::kQuadPerm1032, dpp_ctrl::kRowMaskAll, dpp_ctrl::kBankMaskAll, false);
    } else if constexpr (Mask == 2) {
        return __builtin_amdgcn_update_dpp(
            v, v, dpp_ctrl::kQuadPerm2301, dpp_ctrl::kRowMaskAll, dpp_ctrl::kBankMaskAll, false);
    } else if constexpr (Mask == 4) {
        return static_cast<int>(__builtin_amdgcn_mov_dpp8(
            static_cast<uint32_t>(v), dpp_ctrl::kDpp8Xor4));
    } else if constexpr (Mask == 16) {
        return shfl_xor16_i32_permlane(v);
    } else {
        // Mask == 8 crosses 8-lane DPP8 boundaries inside a 16-lane row; use exact ds_swizzle.
        return shfl_xor_i32_swz<Mask>(v);
    }
#else
    return v;
#endif
}

template <int Mask>
__device__ __forceinline__ uint32_t shfl_xor_u32(uint32_t v) {
    return static_cast<uint32_t>(shfl_xor_i32<Mask>(static_cast<int>(v)));
}

template <int Mask>
__device__ __forceinline__ float shfl_xor_f32(float v) {
    return __builtin_bit_cast(float, shfl_xor_i32<Mask>(__builtin_bit_cast(int, v)));
}

// Exact Wave32 arbitrary lane read via ds_bpermute_b32 (byte_addr = src_lane * 4).
__device__ __forceinline__ uint32_t kir_bpermute_b32(uint32_t byte_addr, uint32_t val) {
#if defined(HIX2_RDNA)
    return static_cast<uint32_t>(
        __builtin_amdgcn_ds_bpermute(static_cast<int>(byte_addr), static_cast<int>(val)));
#else
    (void)byte_addr;
    return val;
#endif
}

__device__ __forceinline__ uint32_t kir_bpermute_lane(uint32_t src_lane, uint32_t val) {
    return kir_bpermute_b32((src_lane & 31u) << 2, val);
}

// ---------------------------------------------------------------------------
// Wave32 Butterfly Reductions (SWZ & zero-LDS DPP + permlanex16)
// ---------------------------------------------------------------------------
__device__ __forceinline__ float wave_sum_f32_swz(float v) {
    v += shfl_xor_f32_swz<16>(v);
    v += shfl_xor_f32_swz<8>(v);
    v += shfl_xor_f32_swz<4>(v);
    v += shfl_xor_f32_swz<2>(v);
    v += shfl_xor_f32_swz<1>(v);
    return v;
}

__device__ __forceinline__ float wave_sum_f32_dpp(float v) {
#if defined(HIX2_RDNA)
    // Commutative Wave32 butterfly using zero LDS:
    //   1) quad_perm:[1,0,3,2] -> 2-lane sum
    //   2) quad_perm:[2,3,0,1] -> 4-lane sum
    //   3) row_half_mirror     -> 8-lane sum
    //   4) row_mirror          -> 16-lane sum
    //   5) v_permlanex16_b32   -> 32-lane sum on all lanes
    // Pass old=0 so LLVM natively folds update_dpp into v_add_f32_dpp (bound_ctrl:1)
    // instead of v_mov_b32 + v_mov_b32_dpp + v_add_f32, without blocking regalloc.
    int b = __builtin_bit_cast(int, v);
    v += __builtin_bit_cast(float, __builtin_amdgcn_update_dpp(
        0, b, dpp_ctrl::kQuadPerm1032, dpp_ctrl::kRowMaskAll, dpp_ctrl::kBankMaskAll, false));
    b = __builtin_bit_cast(int, v);
    v += __builtin_bit_cast(float, __builtin_amdgcn_update_dpp(
        0, b, dpp_ctrl::kQuadPerm2301, dpp_ctrl::kRowMaskAll, dpp_ctrl::kBankMaskAll, false));
    b = __builtin_bit_cast(int, v);
    v += __builtin_bit_cast(float, __builtin_amdgcn_update_dpp(
        0, b, dpp_ctrl::kRowHalfMirror, dpp_ctrl::kRowMaskAll, dpp_ctrl::kBankMaskAll, false));
    b = __builtin_bit_cast(int, v);
    v += __builtin_bit_cast(float, __builtin_amdgcn_update_dpp(
        0, b, dpp_ctrl::kRowMirror, dpp_ctrl::kRowMaskAll, dpp_ctrl::kBankMaskAll, false));
    v += shfl_xor16_f32_permlane(v);
    return v;
#else
    return wave_sum_f32_swz(v);
#endif
}

template <bool UseDpp = true>
__device__ __forceinline__ float wave_sum_f32(float v) {
    if constexpr (UseDpp) {
        return wave_sum_f32_dpp(v);
    } else {
        return wave_sum_f32_swz(v);
    }
}

__device__ __forceinline__ int32_t wave_sum_i32_swz(int32_t v) {
    v += static_cast<int32_t>(shfl_xor_i32_swz<16>(v));
    v += static_cast<int32_t>(shfl_xor_i32_swz<8>(v));
    v += static_cast<int32_t>(shfl_xor_i32_swz<4>(v));
    v += static_cast<int32_t>(shfl_xor_i32_swz<2>(v));
    v += static_cast<int32_t>(shfl_xor_i32_swz<1>(v));
    return v;
}

template <bool UseDpp = true>
__device__ __forceinline__ int32_t wave_sum_i32(int32_t v) {
#if defined(HIX2_RDNA)
    if constexpr (UseDpp) {
        // Pass old=0 so LLVM natively folds update_dpp into v_add_nc_u32_dpp (bound_ctrl:1).
        v += __builtin_amdgcn_update_dpp(
            0, v, dpp_ctrl::kQuadPerm1032, dpp_ctrl::kRowMaskAll, dpp_ctrl::kBankMaskAll, false);
        v += __builtin_amdgcn_update_dpp(
            0, v, dpp_ctrl::kQuadPerm2301, dpp_ctrl::kRowMaskAll, dpp_ctrl::kBankMaskAll, false);
        v += __builtin_amdgcn_update_dpp(
            0, v, dpp_ctrl::kRowHalfMirror, dpp_ctrl::kRowMaskAll, dpp_ctrl::kBankMaskAll, false);
        v += __builtin_amdgcn_update_dpp(
            0, v, dpp_ctrl::kRowMirror, dpp_ctrl::kRowMaskAll, dpp_ctrl::kBankMaskAll, false);
        v += shfl_xor16_i32_permlane(v);
        return v;
    }
#endif
    return wave_sum_i32_swz(v);
}

template <bool UseDpp = true>
__device__ __forceinline__ void wave_sum2_f32(float& a, float& b) {
    a = wave_sum_f32<UseDpp>(a);
    b = wave_sum_f32<UseDpp>(b);
}

template <bool UseDpp = true>
__device__ __forceinline__ void wave_sum4_f32(float& a0, float& a1, float& a2, float& a3) {
    a0 = wave_sum_f32<UseDpp>(a0);
    a1 = wave_sum_f32<UseDpp>(a1);
    a2 = wave_sum_f32<UseDpp>(a2);
    a3 = wave_sum_f32<UseDpp>(a3);
}

__device__ __forceinline__ float wave_max_f32_swz(float v) {
    v = fmaxf(v, shfl_xor_f32_swz<16>(v));
    v = fmaxf(v, shfl_xor_f32_swz<8>(v));
    v = fmaxf(v, shfl_xor_f32_swz<4>(v));
    v = fmaxf(v, shfl_xor_f32_swz<2>(v));
    v = fmaxf(v, shfl_xor_f32_swz<1>(v));
    return v;
}

__device__ __forceinline__ float wave_max_f32_dpp_asm(float v) {
#if defined(HIX2_RDNA)
    // Direct DPP16 ALU asm avoids clang emitting v_mov_b32_dpp + v_max_f32 v,v,v + v_max_f32
    // for fmaxf NaN canonicalization. Use only in kernels with VGPR headroom; default
    // wave_max_f32_dpp keeps LLVM-schedulable intrinsics to avoid blocking regalloc.
    asm("v_max_f32_dpp %0, %0, %0 quad_perm:[1,0,3,2] row_mask:0xf bank_mask:0xf" : "+v"(v));
    asm("v_max_f32_dpp %0, %0, %0 quad_perm:[2,3,0,1] row_mask:0xf bank_mask:0xf" : "+v"(v));
    asm("v_max_f32_dpp %0, %0, %0 row_half_mirror row_mask:0xf bank_mask:0xf" : "+v"(v));
    asm("v_max_f32_dpp %0, %0, %0 row_mirror row_mask:0xf bank_mask:0xf" : "+v"(v));
    return fmaxf(v, shfl_xor16_f32_permlane(v));
#else
    return wave_max_f32_swz(v);
#endif
}

__device__ __forceinline__ float wave_max_f32_dpp(float v) {
#if defined(HIX2_RDNA)
    // Pass old=0 to eliminate the redundant v_mov_b32 copy while preserving LLVM regalloc.
    int b = __builtin_bit_cast(int, v);
    v = fmaxf(v, __builtin_bit_cast(float, __builtin_amdgcn_update_dpp(
        0, b, dpp_ctrl::kQuadPerm1032, dpp_ctrl::kRowMaskAll, dpp_ctrl::kBankMaskAll, false)));
    b = __builtin_bit_cast(int, v);
    v = fmaxf(v, __builtin_bit_cast(float, __builtin_amdgcn_update_dpp(
        0, b, dpp_ctrl::kQuadPerm2301, dpp_ctrl::kRowMaskAll, dpp_ctrl::kBankMaskAll, false)));
    b = __builtin_bit_cast(int, v);
    v = fmaxf(v, __builtin_bit_cast(float, __builtin_amdgcn_update_dpp(
        0, b, dpp_ctrl::kRowHalfMirror, dpp_ctrl::kRowMaskAll, dpp_ctrl::kBankMaskAll, false)));
    b = __builtin_bit_cast(int, v);
    v = fmaxf(v, __builtin_bit_cast(float, __builtin_amdgcn_update_dpp(
        0, b, dpp_ctrl::kRowMirror, dpp_ctrl::kRowMaskAll, dpp_ctrl::kBankMaskAll, false)));
    return fmaxf(v, shfl_xor16_f32_permlane(v));
#else
    return wave_max_f32_swz(v);
#endif
}

template <bool UseDpp = true>
__device__ __forceinline__ float wave_max_f32(float v) {
    if constexpr (UseDpp) {
        return wave_max_f32_dpp(v);
    } else {
        return wave_max_f32_swz(v);
    }
}

__device__ __forceinline__ void wave_argmax_32(float& best_val, uint32_t& best_idx) {
    #pragma unroll
    for (int step = 0; step < 5; ++step) {
        const float ov = (step == 0) ? shfl_xor_f32<16>(best_val) :
                         (step == 1) ? shfl_xor_f32<8>(best_val) :
                         (step == 2) ? shfl_xor_f32<4>(best_val) :
                         (step == 3) ? shfl_xor_f32<2>(best_val) :
                                       shfl_xor_f32<1>(best_val);
        const uint32_t oi = (step == 0) ? shfl_xor_u32<16>(best_idx) :
                            (step == 1) ? shfl_xor_u32<8>(best_idx) :
                            (step == 2) ? shfl_xor_u32<4>(best_idx) :
                            (step == 3) ? shfl_xor_u32<2>(best_idx) :
                                          shfl_xor_u32<1>(best_idx);
        if (ov > best_val || (ov == best_val && oi < best_idx)) {
            best_val = ov;
            best_idx = oi;
        }
    }
}

// ---------------------------------------------------------------------------
// Unified Block Reductions (replaces 12 ad-hoc block_sum_* definitions)
//   s_red must hold at least BlockThreads / 32 floats.
// ---------------------------------------------------------------------------
template <int BlockThreads, bool UseDpp = true>
__device__ __forceinline__ float block_sum_f32(float v, uint32_t tid, float* s_red) {
    static_assert(
        BlockThreads >= kWaveSize && BlockThreads <= 1024 && (BlockThreads % kWaveSize == 0),
        "BlockThreads must be a multiple of Wave32 in [32, 1024]");
    constexpr int kNumWaves = BlockThreads / kWaveSize;
    v = wave_sum_f32<UseDpp>(v);
    if constexpr (kNumWaves == 1) {
        (void)tid;
        (void)s_red;
        return v;
    }
    const uint32_t wave = tid >> 5;
    const uint32_t lane = tid & 31u;
    if (lane == 0u) {
        s_red[wave] = v;
    }
    kir_lds_barrier();
    float sum = 0.0f;
    #pragma unroll
    for (int w = 0; w < kNumWaves; ++w) {
        sum += s_red[w];
    }
    kir_lds_barrier();
    return sum;
}

template <int BlockThreads, bool UseDpp = true>
__device__ __forceinline__ float block_max_f32(float v, uint32_t tid, float* s_red) {
    static_assert(
        BlockThreads >= kWaveSize && BlockThreads <= 1024 && (BlockThreads % kWaveSize == 0),
        "BlockThreads must be a multiple of Wave32 in [32, 1024]");
    constexpr int kNumWaves = BlockThreads / kWaveSize;
    v = wave_max_f32<UseDpp>(v);
    if constexpr (kNumWaves == 1) {
        (void)tid;
        (void)s_red;
        return v;
    }
    const uint32_t wave = tid >> 5;
    const uint32_t lane = tid & 31u;
    if (lane == 0u) {
        s_red[wave] = v;
    }
    kir_lds_barrier();
    float best = s_red[0];
    #pragma unroll
    for (int w = 1; w < kNumWaves; ++w) {
        best = fmaxf(best, s_red[w]);
    }
    kir_lds_barrier();
    return best;
}

template <int BlockThreads>
__device__ __forceinline__ void block_argmax(
    float& best_val,
    uint32_t& best_idx,
    uint32_t tid,
    float* s_val,
    uint32_t* s_idx) {
    static_assert(
        BlockThreads >= kWaveSize && BlockThreads <= 1024 && (BlockThreads % kWaveSize == 0),
        "BlockThreads must be a multiple of Wave32 in [32, 1024]");
    constexpr int kNumWaves = BlockThreads / kWaveSize;
    wave_argmax_32(best_val, best_idx);
    if constexpr (kNumWaves == 1) {
        (void)tid;
        (void)s_val;
        (void)s_idx;
        return;
    }
    const uint32_t wave = tid >> 5;
    const uint32_t lane = tid & 31u;
    if (lane == 0u) {
        s_val[wave] = best_val;
        s_idx[wave] = best_idx;
    }
    kir_lds_barrier();
    float gb = s_val[0];
    uint32_t gi = s_idx[0];
    #pragma unroll
    for (int w = 1; w < kNumWaves; ++w) {
        const float ov = s_val[w];
        const uint32_t oi = s_idx[w];
        if (ov > gb || (ov == gb && oi < gi)) {
            gb = ov;
            gi = oi;
        }
    }
    kir_lds_barrier();
    best_val = gb;
    best_idx = gi;
}

} // namespace hix2_kir
