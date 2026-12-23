// Hardware Texture-Sampler (TMU) Vision Preprocess for Apple Silicon Metal Media Engine.
// Samples zero-copy IOSurface/CVMetalTexture textures (NV12 Full BT.601, NV12 Video BT.709,
// or BGRA8) directly via Metal's bilinear sampler and fuses CSC + dynamic resize +
// normalization + ViT merge-block patchification into a single compute dispatch.

#include "hix2_metal_common.h"

namespace {

constexpr sampler s_lin(
    coord::normalized,
    address::clamp_to_edge,
    filter::linear
);

inline float3 sample_surface_rgb_at(
    float2 uv_coord,
    uint32_t pixel_format,
    texture2d<float, access::sample> tex0,
    texture2d<float, access::sample> tex1
) {
    if (pixel_format == HIX2_METAL_PIXEL_BGRA8) {
        return clamp(tex0.sample(s_lin, uv_coord).rgb, 0.0f, 1.0f);
    }
    const float y_raw = tex0.sample(s_lin, uv_coord).r;
    const float2 uv_raw = tex1.sample(s_lin, uv_coord).rg;
    const bool is_video = (pixel_format == HIX2_METAL_PIXEL_NV12_VIDEO_709 || pixel_format == HIX2_METAL_PIXEL_NV12_VIDEO_601);
    const bool is_709 = (pixel_format == HIX2_METAL_PIXEL_NV12_VIDEO_709 || pixel_format == HIX2_METAL_PIXEL_NV12_FULL_709);
    const float y = is_video ? ((y_raw - 16.0f / 255.0f) * (255.0f / 219.0f)) : y_raw;
    const float cb = is_video ? ((uv_raw.x - 128.0f / 255.0f) * (255.0f / 224.0f)) : (uv_raw.x - 128.0f / 255.0f);
    const float cr = is_video ? ((uv_raw.y - 128.0f / 255.0f) * (255.0f / 224.0f)) : (uv_raw.y - 128.0f / 255.0f);
    if (is_709) {
        return clamp(float3(
            y + 1.5748f * cr,
            y - 0.187324f * cb - 0.468124f * cr,
            y + 1.8556f * cb
        ), 0.0f, 1.0f);
    }
    return clamp(float3(
        y + 1.402f * cr,
        y - 0.344136f * cb - 0.714136f * cr,
        y + 1.772f * cb
    ), 0.0f, 1.0f);
}

inline float3 sample_filtered_rgb(
    uint32_t x,
    uint32_t y,
    constant Hix2MetalVisionPrepArgs& a,
    texture2d<float, access::sample> tex0,
    texture2d<float, access::sample> tex1
) {
    const float inv_w = 1.0f / float(a.dst_w);
    const float inv_h = 1.0f / float(a.dst_h);
    const float2 c = float2((float(x) + 0.5f) * inv_w, (float(y) + 0.5f) * inv_h);
    if (a.filter_mode == HIX2_METAL_FILTER_BILINEAR) {
        return sample_surface_rgb_at(c, a.pixel_format, tex0, tex1);
    }
    // Scale-aware antialiased area integration using hardware bilinear TMU taps.
    // Each bilinear tap covers up to 2x2 source texels, so subdividing the output
    // pixel footprint into nx x ny subcells with nx = max(2, ceil(scale_x * 0.5))
    // covers the entire support without aliasing gaps at any shrink ratio.
    const float sx = float(a.src_w) * inv_w;
    const float sy = float(a.src_h) * inv_h;
    const uint32_t nx = max(2u, (uint32_t)ceil(sx * 0.5f));
    const uint32_t ny = max(2u, (uint32_t)ceil(sy * 0.5f));
    const float step_u = inv_w / float(nx);
    const float step_v = inv_h / float(ny);
    const float u0 = float(x) * inv_w + 0.5f * step_u;
    const float v0 = float(y) * inv_h + 0.5f * step_v;
    float3 acc = float3(0.0f);
    for (uint32_t j = 0; j < ny; j++) {
        const float v = v0 + float(j) * step_v;
        for (uint32_t i = 0; i < nx; i++) {
            const float u = u0 + float(i) * step_u;
            acc += sample_surface_rgb_at(float2(u, v), a.pixel_format, tex0, tex1);
        }
    }
    return acc / float(nx * ny);
}

} // namespace

// Grid: { dst_w / 16, dst_h / 16, 1 }, Block: { 16, 16, 1 }
kernel void hix2_metal_media_to_lfm3_patches(
    constant Hix2MetalVisionPrepArgs& a [[buffer(0)]],
    texture2d<float, access::sample> tex0 [[texture(0)]],
    texture2d<float, access::sample> tex1 [[texture(1)]],
    uint2 gid [[threadgroup_position_in_grid]],
    uint2 lid [[thread_position_in_threadgroup]]
) {
    const uint32_t gx = gid.x;
    const uint32_t gy = gid.y;
    const uint32_t gw = a.dst_w >> 4;
    const uint32_t gh = a.dst_h >> 4;
    if (gx >= gw || gy >= gh || lid.x >= 16u || lid.y >= 16u) return;

    const uint32_t x = gx * 16u + lid.x;
    const uint32_t y = gy * 16u + lid.y;
    const float3 rgb = sample_filtered_rgb(x, y, a, tex0, tex1);

    const uint16_t nr = hix2_f2h_bits((rgb.x - a.mean[0]) * a.inv_std[0]);
    const uint16_t ng = hix2_f2h_bits((rgb.y - a.mean[1]) * a.inv_std[1]);
    const uint16_t nb = hix2_f2h_bits((rgb.z - a.mean[2]) * a.inv_std[2]);

    const uint32_t mb_w = gw >> 1;
    const uint32_t by = gy >> 1;
    const uint32_t my = gy & 1u;
    const uint32_t bx = gx >> 1;
    const uint32_t mx = gx & 1u;
    const uint64_t t = uint64_t(((by * mb_w + bx) * 2u + my) * 2u + mx);

    device uint16_t* row = (device uint16_t*)a.dst_va + t * 1536ul;
    const uint32_t pix = lid.y * 16u + lid.x;
    if (a.t_mode != 2u) {
        row[0u + pix] = nr;
        row[512u + pix] = ng;
        row[1024u + pix] = nb;
    }
    if (a.t_mode != 1u) {
        row[256u + pix] = nr;
        row[768u + pix] = ng;
        row[1280u + pix] = nb;
    }
}

// Grid: { (dst_w + 15) / 16, (dst_h + 15) / 16, 1 }, Block: { 16, 16, 1 }
kernel void hix2_metal_media_to_rgb_u8(
    constant Hix2MetalVisionPrepArgs& a [[buffer(0)]],
    texture2d<float, access::sample> tex0 [[texture(0)]],
    texture2d<float, access::sample> tex1 [[texture(1)]],
    uint2 tid [[thread_position_in_grid]]
) {
    if (tid.x >= a.dst_w || tid.y >= a.dst_h) return;
    const float3 rgb = sample_filtered_rgb(tid.x, tid.y, a, tex0, tex1);
    device uint8_t* dst = (device uint8_t*)a.dst_va + (uint64_t(tid.y) * a.dst_w + tid.x) * 3ul;
    dst[0] = (uint8_t)clamp(rint(rgb.x * 255.0f), 0.0f, 255.0f);
    dst[1] = (uint8_t)clamp(rint(rgb.y * 255.0f), 0.0f, 255.0f);
    dst[2] = (uint8_t)clamp(rint(rgb.z * 255.0f), 0.0f, 255.0f);
}
