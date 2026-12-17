#pragma once
// Shared HIX2-KIR RDNA2/RDNA3 vision & VCN NV12 preprocessing primitives.
// All global memory dereferences use G_PTR / G_CPTR (address_space(1)) so LLVM emits
// global_/buffer_ instructions rather than flat memory ops.

#include "hix2_arch_spec.h"
#include "hix2_common.h"
#include "hix2_rdna.h"

namespace hix2_kir_vision {

static_assert(hix2_kir::kTargetArch.vcn.has_hw_jpeg, "Target must expose hardware VCN JPEG spec");
static_assert(hix2_kir::kTargetArch.vcn.y_pitch_align_bytes == 256, "VCN NV12 luma pitch alignment must be 256B");
static_assert(hix2_kir::kTargetArch.vcn.height_align_px == 16, "VCN NV12 height alignment must be 16px");
static_assert(hix2_kir::kTargetArch.vcn.max_surface_dim == 16384, "VCN max surface dimension mismatch");

// Token index `t` -> (y, x) on a `grid_w`-wide frame laid out in 2x2 merge blocks.
__device__ __forceinline__ void merge_block_yx_2x2(uint32_t t, uint32_t grid_w, uint32_t& y, uint32_t& x) {
    const uint32_t blk = t >> 2;
    const uint32_t r = t & 3u;
    const uint32_t bw = grid_w >> 1;
    y = ((blk / bw) << 1) + (r >> 1);
    x = ((blk % bw) << 1) + (r & 1u);
}

// (y, x) -> 2x2 merge-block token index `t`.
__device__ __forceinline__ uint32_t merge_block_token_2x2(uint32_t y, uint32_t x, uint32_t grid_w) {
    return ((((y >> 1) * (grid_w >> 1)) + (x >> 1)) << 2) + ((y & 1u) << 1) + (x & 1u);
}

// General `merge x merge` merge-block layout (fast shift path for merge == 2).
__device__ __forceinline__ void merge_block_yx(uint32_t t, uint32_t grid_w, uint32_t merge, uint32_t& y, uint32_t& x) {
    if (merge == 2u) {
        merge_block_yx_2x2(t, grid_w, y, x);
        return;
    }
    const uint32_t unit = merge * merge;
    const uint32_t blk = t / unit;
    const uint32_t r = t - blk * unit;
    const uint32_t bw = grid_w / merge;
    y = (blk / bw) * merge + (r / merge);
    x = (blk % bw) * merge + (r % merge);
}

__device__ __forceinline__ uint32_t clamp_u8_f32(float v) {
    return static_cast<uint32_t>(fminf(fmaxf(rintf(v), 0.0f), 255.0f));
}

__device__ __forceinline__ uint32_t clamp_u8_f64(double v) {
    return static_cast<uint32_t>(fmin(fmax(rint(v), 0.0), 255.0));
}

__device__ __forceinline__ uint16_t f16_bits(_Float16 v) {
    return __builtin_bit_cast(uint16_t, v);
}

__device__ __forceinline__ uint16_t clamp_u8_f16_bits(float v) {
    return f16_bits(static_cast<_Float16>(rintf(fminf(fmaxf(v, 0.0f), 255.0f))));
}

__device__ __forceinline__ void bt601_ycbcr_to_rgb_u8(float yy, float cb, float cr, uint8_t& r, uint8_t& g, uint8_t& b) {
    r = static_cast<uint8_t>(clamp_u8_f32(yy + 1.402f * cr));
    g = static_cast<uint8_t>(clamp_u8_f32(yy - 0.344136f * cb - 0.714136f * cr));
    b = static_cast<uint8_t>(clamp_u8_f32(yy + 1.772f * cb));
}

__device__ __forceinline__ void nv12_to_rgb_u8_run(
    uint64_t y_va,
    uint64_t uv_va,
    uint64_t rgb_va,
    uint32_t width,
    uint32_t height,
    uint32_t y_pitch,
    uint32_t uv_pitch,
    uint32_t is_gray
) {
    const uint32_t i = blockIdx.x * 256u + threadIdx.x;
    if (i >= width * height) return;
    const uint32_t y = i / width;
    const uint32_t x = i - y * width;
    G_CPTR(uint8_t) yp = reinterpret_cast<G_CPTR(uint8_t)>(y_va);
    G_PTR(uint8_t) out = reinterpret_cast<G_PTR(uint8_t)>(rgb_va) + static_cast<size_t>(i) * 3u;
    const float yy = static_cast<float>(yp[static_cast<size_t>(y) * y_pitch + x]);
    if (is_gray != 0u) {
        const uint8_t g = static_cast<uint8_t>(clamp_u8_f32(yy));
        out[0] = g;
        out[1] = g;
        out[2] = g;
        return;
    }
    G_CPTR(uint8_t) uvp = reinterpret_cast<G_CPTR(uint8_t)>(uv_va) + static_cast<size_t>(y >> 1) * uv_pitch + (x & ~1u);
    const float cb = static_cast<float>(uvp[0]) - 128.0f;
    const float cr = static_cast<float>(uvp[1]) - 128.0f;
    uint8_t r = 0, g = 0, b = 0;
    bt601_ycbcr_to_rgb_u8(yy, cb, cr, r, g, b);
    out[0] = r;
    out[1] = g;
    out[2] = b;
}

template <int kCellPixels, int kCellElems>
__device__ __forceinline__ void vit_pack_rgb_u8_to_cells_run(
    uint64_t rgb_va,
    uint64_t cells_va,
    uint32_t width,
    uint32_t height,
    uint32_t stride_px,
    uint32_t cell_base,
    uint32_t rows,
    uint32_t cols
) {
    const uint32_t cell_idx = blockIdx.x;
    const uint32_t total_cells = rows * cols;
    if (cell_idx >= total_cells || cols == 0u) return;

    const uint32_t cr = cell_idx / cols;
    const uint32_t cc = cell_idx - cr * cols;
    const auto rgb = reinterpret_cast<G_CPTR(uint8_t)>(rgb_va);
    const auto dst_u32 = reinterpret_cast<G_PTR(uint32_t)>(
        reinterpret_cast<G_PTR(_Float16)>(cells_va) +
        static_cast<size_t>(cell_base + cell_idx) * kCellElems);
    const uint16_t neg1_u = f16_bits(static_cast<_Float16>(-1.0f));
    const uint32_t neg1_pair = static_cast<uint32_t>(neg1_u) | (static_cast<uint32_t>(neg1_u) << 16);

    constexpr uint32_t kPairsPerRow = kCellPixels / 2u;
    constexpr uint32_t kPairsPerCell = kCellPixels * kPairsPerRow;

    for (uint32_t pair = threadIdx.x; pair < kPairsPerCell; pair += blockDim.x) {
        const uint32_t ly = pair / kPairsPerRow;
        const uint32_t lx0 = (pair - ly * kPairsPerRow) << 1u;
        const uint32_t py = cr * static_cast<uint32_t>(kCellPixels) + ly;
        const uint32_t px0 = cc * static_cast<uint32_t>(kCellPixels) + lx0;

        uint16_t r0 = neg1_u, g0 = neg1_u, b0 = neg1_u;
        uint16_t r1 = neg1_u, g1 = neg1_u, b1 = neg1_u;
        const size_t d3 = static_cast<size_t>(pair) * 3u;
        if (py < height && px0 < width) {
            const size_t s0 = (static_cast<size_t>(py) * stride_px + px0) * 3u;
            r0 = f16_bits(static_cast<_Float16>(static_cast<float>(rgb[s0 + 0u])));
            g0 = f16_bits(static_cast<_Float16>(static_cast<float>(rgb[s0 + 1u])));
            b0 = f16_bits(static_cast<_Float16>(static_cast<float>(rgb[s0 + 2u])));
            if (px0 + 1u < width) {
                r1 = f16_bits(static_cast<_Float16>(static_cast<float>(rgb[s0 + 3u])));
                g1 = f16_bits(static_cast<_Float16>(static_cast<float>(rgb[s0 + 4u])));
                b1 = f16_bits(static_cast<_Float16>(static_cast<float>(rgb[s0 + 5u])));
            }
            dst_u32[d3 + 0u] = static_cast<uint32_t>(r0) | (static_cast<uint32_t>(g0) << 16);
            dst_u32[d3 + 1u] = static_cast<uint32_t>(b0) | (static_cast<uint32_t>(r1) << 16);
            dst_u32[d3 + 2u] = static_cast<uint32_t>(g1) | (static_cast<uint32_t>(b1) << 16);
        } else {
            dst_u32[d3 + 0u] = neg1_pair;
            dst_u32[d3 + 1u] = neg1_pair;
            dst_u32[d3 + 2u] = neg1_pair;
        }
    }
}

template <int kCellPixels, int kCellElems>
__device__ __forceinline__ void vit_pack_nv12_to_cells_run(
    uint64_t y_va,
    uint64_t uv_va,
    uint64_t cells_va,
    uint32_t width,
    uint32_t height,
    uint32_t y_pitch,
    uint32_t uv_pitch,
    uint32_t cell_base,
    uint32_t rows,
    uint32_t cols,
    uint32_t is_gray
) {
    const uint32_t cell_idx = blockIdx.x;
    const uint32_t total_cells = rows * cols;
    if (cell_idx >= total_cells || cols == 0u) return;

    const uint32_t cr = cell_idx / cols;
    const uint32_t cc = cell_idx - cr * cols;
    const auto y_ptr = reinterpret_cast<G_CPTR(uint8_t)>(y_va);
    const auto uv_ptr = reinterpret_cast<G_CPTR(uint8_t)>(uv_va);
    const auto dst_u32 = reinterpret_cast<G_PTR(uint32_t)>(
        reinterpret_cast<G_PTR(_Float16)>(cells_va) +
        static_cast<size_t>(cell_base + cell_idx) * kCellElems);
    const uint16_t neg1_u = f16_bits(static_cast<_Float16>(-1.0f));
    const uint32_t neg1_pair = static_cast<uint32_t>(neg1_u) | (static_cast<uint32_t>(neg1_u) << 16);

    constexpr uint32_t kPairsPerRow = kCellPixels / 2u;
    constexpr uint32_t kPairsPerCell = kCellPixels * kPairsPerRow;

    for (uint32_t pair = threadIdx.x; pair < kPairsPerCell; pair += blockDim.x) {
        const uint32_t ly = pair / kPairsPerRow;
        const uint32_t lx0 = (pair - ly * kPairsPerRow) << 1u;
        const uint32_t py = cr * static_cast<uint32_t>(kCellPixels) + ly;
        const uint32_t px0 = cc * static_cast<uint32_t>(kCellPixels) + lx0;
        const size_t d3 = static_cast<size_t>(pair) * 3u;

        if (py >= height || px0 >= width) {
            dst_u32[d3 + 0u] = neg1_pair;
            dst_u32[d3 + 1u] = neg1_pair;
            dst_u32[d3 + 2u] = neg1_pair;
            continue;
        }

        const bool has_p1 = (px0 + 1u) < width;
        const size_t y_off = static_cast<size_t>(py) * y_pitch + px0;
        float y0 = 0.0f;
        float y1 = 0.0f;
        if (has_p1) {
            const uint16_t y_pair = *reinterpret_cast<G_CPTR(uint16_t)>(y_ptr + y_off);
            y0 = static_cast<float>(y_pair & 0xFFu);
            y1 = static_cast<float>(y_pair >> 8);
        } else {
            y0 = static_cast<float>(y_ptr[y_off]);
        }

        uint16_t r0 = 0, g0 = 0, b0 = 0;
        uint16_t r1 = neg1_u, g1 = neg1_u, b1 = neg1_u;
        if (is_gray != 0u) {
            const uint16_t g0_u = f16_bits(static_cast<_Float16>(y0));
            r0 = g0_u;
            g0 = g0_u;
            b0 = g0_u;
            if (has_p1) {
                const uint16_t g1_u = f16_bits(static_cast<_Float16>(y1));
                r1 = g1_u;
                g1 = g1_u;
                b1 = g1_u;
            }
        } else {
            const size_t uv_idx = static_cast<size_t>(py >> 1) * uv_pitch + px0;
            const uint16_t uv_pair = *reinterpret_cast<G_CPTR(uint16_t)>(uv_ptr + uv_idx);
            const float cb = static_cast<float>(uv_pair & 0xFFu) - 128.0f;
            const float cr_f = static_cast<float>(uv_pair >> 8) - 128.0f;
            const float r_c = 1.40200f * cr_f;
            const float g_c = -0.344136f * cb - 0.714136f * cr_f;
            const float b_c = 1.77200f * cb;

            r0 = clamp_u8_f16_bits(y0 + r_c);
            g0 = clamp_u8_f16_bits(y0 + g_c);
            b0 = clamp_u8_f16_bits(y0 + b_c);
            if (has_p1) {
                r1 = clamp_u8_f16_bits(y1 + r_c);
                g1 = clamp_u8_f16_bits(y1 + g_c);
                b1 = clamp_u8_f16_bits(y1 + b_c);
            }
        }

        dst_u32[d3 + 0u] = static_cast<uint32_t>(r0) | (static_cast<uint32_t>(g0) << 16);
        dst_u32[d3 + 1u] = static_cast<uint32_t>(b0) | (static_cast<uint32_t>(r1) << 16);
        dst_u32[d3 + 2u] = static_cast<uint32_t>(g1) | (static_cast<uint32_t>(b1) << 16);
    }
}

} // namespace hix2_kir_vision
