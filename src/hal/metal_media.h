#ifndef HIX2_METAL_MEDIA_H
#define HIX2_METAL_MEDIA_H

#include <stdint.h>
#include <stddef.h>

#ifdef __cplusplus
extern "C" {
#endif

typedef struct Hix2MetalMediaCtx Hix2MetalMediaCtx;
typedef struct Hix2MetalSurface Hix2MetalSurface;

enum {
    HIX2_MM_FMT_NV12_FULL_601 = 0,
    HIX2_MM_FMT_NV12_VIDEO_709 = 1,
    HIX2_MM_FMT_BGRA8 = 2,
};

enum {
    HIX2_MM_CODEC_H264 = 0,
    HIX2_MM_CODEC_HEVC = 1,
    HIX2_MM_CODEC_AV1 = 2,
    HIX2_MM_CODEC_JPEG = 3,
};

enum {
    HIX2_MM_FLAG_HW_REQUIRED = 1u << 0,
    HIX2_MM_FLAG_ALLOW_VT_JPEG = 1u << 1,
    HIX2_MM_FLAG_BGR_AS_BGRA = 1u << 2,
};

typedef struct Hix2MetalSurfaceInfo {
    void* mtl_tex0;      /* id<MTLTexture> unretained */
    void* mtl_tex1;      /* id<MTLTexture> unretained (NULL for BGRA8) */
    void* retain_ref0;   /* CVMetalTextureRef or CVPixelBufferRef for async lifetime */
    void* retain_ref1;   /* CVMetalTextureRef (NULL for BGRA8) */
    uint32_t width;
    uint32_t height;
    uint32_t pixel_format;
    uint32_t num_textures;
    int64_t pts_ns;
    uint32_t hw_decoded;
    uint32_t reserved;
} Hix2MetalSurfaceInfo;

typedef struct Hix2MetalVideoPacket {
    const uint8_t* data;
    size_t size;
    int64_t pts_ns;
    uint8_t is_keyframe;
    uint8_t keep_output;
    uint8_t reserved[6];
} Hix2MetalVideoPacket;

Hix2MetalMediaCtx* hix2_metal_media_create(void* mtl_device_ref);
void hix2_metal_media_destroy(Hix2MetalMediaCtx* ctx);
void hix2_metal_media_flush_cache(Hix2MetalMediaCtx* ctx);

/* Decode image bytes (JPEG, HEIC/HEIF, PNG, WebP, etc.) into an IOSurface-backed
   CVPixelBuffer + zero-copy Metal textures. Returns 0 on success, <0 on error. */
int32_t hix2_metal_media_decode_image(
    Hix2MetalMediaCtx* ctx,
    const uint8_t* data,
    size_t len,
    uint32_t flags,
    Hix2MetalSurface** out_surface
);

/* Decode compressed video packets (MP4 length-prefixed avcC/hvcC/av1C, or JPEG)
   via VideoToolbox using a reused VTDecompressionSession.
   out_surfaces[k] receives a surface iff packets[k].keep_output != 0 (in presentation order
   when sort_by_pts != 0, otherwise packet order); non-kept slots remain NULL.
   out_hw_used (optional) is set to 1 if VideoToolbox hardware accelerated decode was active. */
int32_t hix2_metal_media_decode_video_packets(
    Hix2MetalMediaCtx* ctx,
    uint32_t codec,
    uint32_t width,
    uint32_t height,
    const uint8_t* extradata,
    size_t extradata_len,
    uint8_t extradata_is_annexb,
    const Hix2MetalVideoPacket* packets,
    size_t num_packets,
    uint32_t flags,
    uint8_t sort_by_pts,
    Hix2MetalSurface** out_surfaces,
    uint32_t* out_hw_used
);

/* Hardware resize / pixel-format conversion via VTPixelTransferSession into a new
   IOSurface-backed surface. target_fmt is HIX2_MM_FMT_NV12_FULL_601 or HIX2_MM_FMT_BGRA8. */
int32_t hix2_metal_media_transfer_surface(
    Hix2MetalMediaCtx* ctx,
    const Hix2MetalSurface* src,
    uint32_t dst_w,
    uint32_t dst_h,
    uint32_t target_fmt,
    Hix2MetalSurface** out_surface
);

/* Lightweight VTCompressionSession foundation: encode a single surface as an intra frame
   (H264 or HEVC) into caller-provided dst buffer. Sets *out_len on success. */
int32_t hix2_metal_media_encode_intra(
    Hix2MetalMediaCtx* ctx,
    const Hix2MetalSurface* src,
    uint32_t codec,
    uint8_t* dst,
    size_t dst_cap,
    size_t* out_len
);

/* Query unretained Metal texture handles & retain refs for zero-copy dispatch. */
int32_t hix2_metal_surface_info(const Hix2MetalSurface* surf, Hix2MetalSurfaceInfo* out_info);

/* Direct unified-memory readback of BGRA8/NV12 surface to tight RGB24 [h * w * 3] bytes. */
int32_t hix2_metal_surface_to_rgb(Hix2MetalMediaCtx* ctx, const Hix2MetalSurface* surf, uint8_t* dst_rgb, size_t dst_cap);

/* Create an IOSurface-backed BGRA8 surface from tight CPU RGB24 bytes (testing / fallback). */
int32_t hix2_metal_surface_from_rgb(Hix2MetalMediaCtx* ctx, const uint8_t* src_rgb, uint32_t width, uint32_t height, Hix2MetalSurface** out_surface);

/* Encode a surface into JPEG ("public.jpeg") or HEIC ("public.heic") via ImageIO hardware encoder.
   Caller owns *out_bytes and frees via free(). */
int32_t hix2_metal_surface_encode_image(
    Hix2MetalMediaCtx* ctx,
    const Hix2MetalSurface* src,
    const char* uti_cstr,
    float quality,
    uint8_t** out_bytes,
    size_t* out_len
);

void hix2_metal_media_free_bytes(void* p);

void hix2_metal_surface_release(Hix2MetalSurface* surf);

#ifdef __cplusplus
}
#endif

#endif
