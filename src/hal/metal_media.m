#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#import <VideoToolbox/VideoToolbox.h>
#import <CoreMedia/CoreMedia.h>
#import <CoreVideo/CoreVideo.h>
#import <ImageIO/ImageIO.h>
#import <CoreGraphics/CoreGraphics.h>
#import <IOSurface/IOSurface.h>

#include "metal_media.h"
#include <math.h>
#include <pthread.h>
#include <stdlib.h>
#include <string.h>

struct Hix2MetalSurface {
    CVPixelBufferRef pixel_buffer;
    CVMetalTextureRef tex_ref0;
    CVMetalTextureRef tex_ref1;
    void* mtl_tex0;
    void* mtl_tex1;
    uint32_t width;
    uint32_t height;
    uint32_t pixel_format;
    uint32_t num_textures;
    int64_t pts_ns;
    uint32_t hw_decoded;
};

typedef struct DecodedFrameItem {
    CVPixelBufferRef pb;
    int64_t pts_ns;
    uintptr_t pkt_idx;
} DecodedFrameItem;

typedef struct DecodeBatchState {
    DecodedFrameItem* items;
    size_t count;
    size_t cap;
    const uint8_t* keep_mask;
    size_t num_packets;
    int32_t error_code;
} DecodeBatchState;

struct Hix2MetalMediaCtx {
    void* device_ref; // retained id<MTLDevice>
    CVMetalTextureCacheRef tex_cache;
    VTPixelTransferSessionRef transfer_session;
    VTDecompressionSessionRef vt_session;
    CMFormatDescriptionRef vt_fmt_desc;
    uint32_t vt_codec;
    uint32_t vt_width;
    uint32_t vt_height;
    uint8_t* vt_extradata;
    size_t vt_extradata_len;
    uint8_t vt_extradata_is_annexb;
    uint32_t vt_hw_active;
    DecodeBatchState* active_batch;
    pthread_mutex_t lock;
};

static uint32_t classify_cv_format(CVPixelBufferRef pb, uint32_t fallback_fmt) {
    OSType ost = CVPixelBufferGetPixelFormatType(pb);
    if (ost == kCVPixelFormatType_32BGRA) return HIX2_MM_FMT_BGRA8;
    if (ost == kCVPixelFormatType_420YpCbCr8BiPlanarFullRange || ost == kCVPixelFormatType_420YpCbCr8BiPlanarVideoRange) {
        bool full = (ost == kCVPixelFormatType_420YpCbCr8BiPlanarFullRange);
        bool is_709 = !full;
        CFTypeRef matrix = CVBufferGetAttachment(pb, kCVImageBufferYCbCrMatrixKey, NULL);
        if (matrix) {
            if (CFEqual(matrix, kCVImageBufferYCbCrMatrix_ITU_R_709_2)) {
                is_709 = true;
            } else if (CFEqual(matrix, kCVImageBufferYCbCrMatrix_ITU_R_601_4)) {
                is_709 = false;
            }
        }
        if (full) return is_709 ? 3u : HIX2_MM_FMT_NV12_FULL_601;
        return is_709 ? HIX2_MM_FMT_NV12_VIDEO_709 : 4u;
    }
    return fallback_fmt;
}

static CVPixelBufferRef create_iosurface_pixel_buffer(uint32_t w, uint32_t h, OSType pixel_fmt) {
    NSDictionary* attrs = @{
        (id)kCVPixelBufferIOSurfacePropertiesKey : @{},
        (id)kCVPixelBufferMetalCompatibilityKey : @YES,
    };
    CVPixelBufferRef pb = NULL;
    CVReturn cr = CVPixelBufferCreate(
        kCFAllocatorDefault,
        (size_t)w,
        (size_t)h,
        pixel_fmt,
        (__bridge CFDictionaryRef)attrs,
        &pb
    );
    if (cr != kCVReturnSuccess) return NULL;
    return pb;
}

static int wrap_pixel_buffer_locked(
    Hix2MetalMediaCtx* ctx,
    CVPixelBufferRef pb,
    int64_t pts_ns,
    uint32_t hw_decoded,
    uint32_t fallback_fmt,
    Hix2MetalSurface** out_surf
) {
    if (!ctx || !pb || !out_surf) return -1;
    *out_surf = NULL;

    uint32_t w = (uint32_t)CVPixelBufferGetWidth(pb);
    uint32_t h = (uint32_t)CVPixelBufferGetHeight(pb);
    if (w == 0 || h == 0) return -2;

    OSType ost = CVPixelBufferGetPixelFormatType(pb);
    if (ost != kCVPixelFormatType_32BGRA &&
        ost != kCVPixelFormatType_420YpCbCr8BiPlanarFullRange &&
        ost != kCVPixelFormatType_420YpCbCr8BiPlanarVideoRange) {
        CVPixelBufferRef conv = create_iosurface_pixel_buffer(w, h, kCVPixelFormatType_420YpCbCr8BiPlanarFullRange);
        if (!conv) return -3;
        OSStatus ts = VTPixelTransferSessionTransferImage(ctx->transfer_session, pb, conv);
        if (ts != noErr) {
            CVPixelBufferRelease(conv);
            return -4;
        }
        int rc = wrap_pixel_buffer_locked(ctx, conv, pts_ns, hw_decoded, HIX2_MM_FMT_NV12_FULL_601, out_surf);
        CVPixelBufferRelease(conv);
        return rc;
    }

    uint32_t fmt = classify_cv_format(pb, fallback_fmt);
    size_t planes = CVPixelBufferGetPlaneCount(pb);
    CVMetalTextureRef tr0 = NULL;
    CVMetalTextureRef tr1 = NULL;
    CVReturn cr = kCVReturnSuccess;

    if (fmt == HIX2_MM_FMT_BGRA8 || planes < 2) {
        cr = CVMetalTextureCacheCreateTextureFromImage(
            kCFAllocatorDefault, ctx->tex_cache, pb, NULL, MTLPixelFormatBGRA8Unorm, w, h, 0, &tr0
        );
        if (cr != kCVReturnSuccess || tr0 == NULL) return -5;
    } else {
        size_t w0 = CVPixelBufferGetWidthOfPlane(pb, 0);
        size_t h0 = CVPixelBufferGetHeightOfPlane(pb, 0);
        size_t w1 = CVPixelBufferGetWidthOfPlane(pb, 1);
        size_t h1 = CVPixelBufferGetHeightOfPlane(pb, 1);
        cr = CVMetalTextureCacheCreateTextureFromImage(
            kCFAllocatorDefault, ctx->tex_cache, pb, NULL, MTLPixelFormatR8Unorm, w0, h0, 0, &tr0
        );
        if (cr != kCVReturnSuccess || tr0 == NULL) return -6;
        cr = CVMetalTextureCacheCreateTextureFromImage(
            kCFAllocatorDefault, ctx->tex_cache, pb, NULL, MTLPixelFormatRG8Unorm, w1, h1, 1, &tr1
        );
        if (cr != kCVReturnSuccess || tr1 == NULL) {
            CFRelease(tr0);
            return -7;
        }
    }

    Hix2MetalSurface* surf = (Hix2MetalSurface*)calloc(1, sizeof(Hix2MetalSurface));
    if (!surf) {
        if (tr0) CFRelease(tr0);
        if (tr1) CFRelease(tr1);
        return -8;
    }
    surf->pixel_buffer = (CVPixelBufferRef)CFRetain(pb);
    surf->tex_ref0 = tr0;
    surf->tex_ref1 = tr1;
    surf->mtl_tex0 = tr0 ? (__bridge void*)CVMetalTextureGetTexture(tr0) : NULL;
    surf->mtl_tex1 = tr1 ? (__bridge void*)CVMetalTextureGetTexture(tr1) : NULL;
    surf->width = w;
    surf->height = h;
    surf->pixel_format = fmt;
    surf->num_textures = tr1 ? 2u : 1u;
    surf->pts_ns = pts_ns;
    surf->hw_decoded = hw_decoded;
    *out_surf = surf;
    return 0;
}

Hix2MetalMediaCtx* hix2_metal_media_create(void* mtl_device_ref) {
    @autoreleasepool {
        id<MTLDevice> dev = mtl_device_ref ? (__bridge id<MTLDevice>)mtl_device_ref : MTLCreateSystemDefaultDevice();
        if (dev == nil) return NULL;
        CVMetalTextureCacheRef cache = NULL;
        if (CVMetalTextureCacheCreate(kCFAllocatorDefault, NULL, dev, NULL, &cache) != kCVReturnSuccess || cache == NULL) {
            return NULL;
        }
        VTPixelTransferSessionRef xfer = NULL;
        if (VTPixelTransferSessionCreate(kCFAllocatorDefault, &xfer) != noErr || xfer == NULL) {
            CFRelease(cache);
            return NULL;
        }
        VTSessionSetProperty(xfer, kVTPixelTransferPropertyKey_ScalingMode, kVTScalingMode_Trim);

        Hix2MetalMediaCtx* ctx = (Hix2MetalMediaCtx*)calloc(1, sizeof(Hix2MetalMediaCtx));
        if (!ctx) {
            CFRelease(xfer);
            CFRelease(cache);
            return NULL;
        }
        ctx->device_ref = (void*)CFBridgingRetain(dev);
        ctx->tex_cache = cache;
        ctx->transfer_session = xfer;
        pthread_mutex_init(&ctx->lock, NULL);
        return ctx;
    }
}

void hix2_metal_media_flush_cache(Hix2MetalMediaCtx* ctx) {
    if (!ctx) return;
    pthread_mutex_lock(&ctx->lock);
    if (ctx->tex_cache) CVMetalTextureCacheFlush(ctx->tex_cache, 0);
    pthread_mutex_unlock(&ctx->lock);
}

static void reset_vt_session_locked(Hix2MetalMediaCtx* ctx) {
    if (ctx->vt_session) {
        VTDecompressionSessionWaitForAsynchronousFrames(ctx->vt_session);
        VTDecompressionSessionInvalidate(ctx->vt_session);
        CFRelease(ctx->vt_session);
        ctx->vt_session = NULL;
    }
    if (ctx->vt_fmt_desc) {
        CFRelease(ctx->vt_fmt_desc);
        ctx->vt_fmt_desc = NULL;
    }
    free(ctx->vt_extradata);
    ctx->vt_extradata = NULL;
    ctx->vt_extradata_len = 0;
    ctx->vt_codec = 0;
    ctx->vt_width = 0;
    ctx->vt_height = 0;
    ctx->vt_hw_active = 0;
}

void hix2_metal_media_destroy(Hix2MetalMediaCtx* ctx) {
    if (!ctx) return;
    @autoreleasepool {
        pthread_mutex_lock(&ctx->lock);
        reset_vt_session_locked(ctx);
        if (ctx->transfer_session) {
            VTPixelTransferSessionInvalidate(ctx->transfer_session);
            CFRelease(ctx->transfer_session);
            ctx->transfer_session = NULL;
        }
        if (ctx->tex_cache) {
            CVMetalTextureCacheFlush(ctx->tex_cache, 0);
            CFRelease(ctx->tex_cache);
            ctx->tex_cache = NULL;
        }
        if (ctx->device_ref) {
            CFBridgingRelease(ctx->device_ref);
            ctx->device_ref = NULL;
        }
        pthread_mutex_unlock(&ctx->lock);
        pthread_mutex_destroy(&ctx->lock);
        free(ctx);
    }
}

static int jpeg_parse_baseline_dims(const uint8_t* data, size_t len, uint32_t* out_w, uint32_t* out_h) {
    if (!data || len < 16 || data[0] != 0xFF || data[1] != 0xD8) return -1;
    size_t i = 2;
    while (i + 3 < len) {
        while (i < len && data[i] != 0xFF) i++;
        while (i < len && data[i] == 0xFF) i++;
        if (i >= len) break;
        uint8_t marker = data[i++];
        if (marker == 0xD8 || marker == 0xD9 || marker == 0x00 || (marker >= 0xD0 && marker <= 0xD7)) continue;
        if (i + 1 >= len) break;
        uint16_t seg_len = (uint16_t)((data[i] << 8) | data[i + 1]);
        if (seg_len < 2 || i + seg_len > len) break;
        if (marker == 0xE1 && seg_len >= 8 && memcmp(data + i + 2, "Exif\0\0", 6) == 0) {
            return -1;
        }
        if (marker == 0xC2) {
            return -1;
        }
        if (marker == 0xC0 && seg_len >= 9) {
            uint8_t precision = data[i + 2];
            uint16_t h = (uint16_t)((data[i + 3] << 8) | data[i + 4]);
            uint16_t w = (uint16_t)((data[i + 5] << 8) | data[i + 6]);
            uint8_t ncomp = data[i + 7];
            if (precision == 8 && ncomp == 3 && w > 0 && h > 0) {
                *out_w = w;
                *out_h = h;
                return 0;
            }
            return -1;
        }
        i += seg_len;
    }
    return -1;
}

int32_t hix2_metal_media_decode_image(
    Hix2MetalMediaCtx* ctx,
    const uint8_t* data,
    size_t len,
    uint32_t flags,
    Hix2MetalSurface** out_surface
) {
    if (!ctx || !data || len == 0 || !out_surface) return -1;
    *out_surface = NULL;

    if ((flags & HIX2_MM_FLAG_ALLOW_VT_JPEG) != 0) {
        uint32_t jw = 0, jh = 0;
        if (jpeg_parse_baseline_dims(data, len, &jw, &jh) == 0) {
            Hix2MetalVideoPacket pkt = {
                .data = data,
                .size = len,
                .pts_ns = 0,
                .is_keyframe = 1,
                .keep_output = 1,
            };
            uint32_t hw_used = 0;
            Hix2MetalSurface* surf = NULL;
            if (hix2_metal_media_decode_video_packets(
                    ctx, HIX2_MM_CODEC_JPEG, jw, jh, NULL, 0, 0, &pkt, 1, flags, 0, &surf, &hw_used) == 0 && surf != NULL) {
                *out_surface = surf;
                return 0;
            }
        }
    }

    @autoreleasepool {
        CFDataRef cf_data = CFDataCreateWithBytesNoCopy(kCFAllocatorDefault, data, (CFIndex)len, kCFAllocatorNull);
        if (!cf_data) return -2;
        CGImageSourceRef src = CGImageSourceCreateWithData(cf_data, NULL);
        CFRelease(cf_data);
        if (!src) return -3;

        CGImageRef img = CGImageSourceCreateImageAtIndex(src, 0, NULL);
        if (!img) {
            CFRelease(src);
            return -4;
        }

        int orient = 1;
        CFDictionaryRef props = CGImageSourceCopyPropertiesAtIndex(src, 0, NULL);
        if (props) {
            CFTypeRef ov = CFDictionaryGetValue(props, kCGImagePropertyOrientation);
            if (ov && CFGetTypeID(ov) == CFNumberGetTypeID()) {
                CFNumberGetValue((CFNumberRef)ov, kCFNumberIntType, &orient);
            }
            CFRelease(props);
        }
        CFRelease(src);

        uint32_t raw_w = (uint32_t)CGImageGetWidth(img);
        uint32_t raw_h = (uint32_t)CGImageGetHeight(img);
        if (raw_w == 0 || raw_h == 0) {
            CGImageRelease(img);
            return -5;
        }
        uint32_t w = (orient >= 5 && orient <= 8) ? raw_h : raw_w;
        uint32_t h = (orient >= 5 && orient <= 8) ? raw_w : raw_h;

        CVPixelBufferRef pb = create_iosurface_pixel_buffer(w, h, kCVPixelFormatType_32BGRA);
        if (!pb) {
            CGImageRelease(img);
            return -6;
        }

        CVPixelBufferLockBaseAddress(pb, 0);
        void* base = CVPixelBufferGetBaseAddress(pb);
        size_t stride = CVPixelBufferGetBytesPerRow(pb);
        CGColorSpaceRef cs = CGColorSpaceCreateWithName(kCGColorSpaceSRGB);
        if (!cs) cs = CGColorSpaceCreateDeviceRGB();
        CGImageAlphaInfo ai = CGImageGetAlphaInfo(img);
        bool opaque = (ai == kCGImageAlphaNone || ai == kCGImageAlphaNoneSkipFirst || ai == kCGImageAlphaNoneSkipLast);
        if (!opaque) {
            uint8_t* px_base = (uint8_t*)base;
            for (uint32_t y = 0; y < h; y++) {
                uint8_t* row = px_base + (size_t)y * stride;
                uint32_t yb = y >> 3;
                for (uint32_t x = 0; x < w; x++) {
                    uint8_t bg = (uint8_t)((((x >> 3) + yb) & 1u) ? 153u : 204u);
                    row[x * 4 + 0] = bg;
                    row[x * 4 + 1] = bg;
                    row[x * 4 + 2] = bg;
                    row[x * 4 + 3] = 255u;
                }
            }
        }
        CGBitmapInfo bmi = kCGBitmapByteOrder32Little | (opaque ? kCGImageAlphaNoneSkipFirst : kCGImageAlphaPremultipliedFirst);
        CGContextRef cg = CGBitmapContextCreate(base, w, h, 8, stride, cs, bmi);
        CGColorSpaceRelease(cs);
        if (!cg) {
            CVPixelBufferUnlockBaseAddress(pb, 0);
            CVPixelBufferRelease(pb);
            CGImageRelease(img);
            return -7;
        }

        switch (orient) {
            case 2:
                CGContextTranslateCTM(cg, (CGFloat)w, 0);
                CGContextScaleCTM(cg, -1, 1);
                break;
            case 3:
                CGContextTranslateCTM(cg, (CGFloat)w, (CGFloat)h);
                CGContextRotateCTM(cg, M_PI);
                break;
            case 4:
                CGContextTranslateCTM(cg, 0, (CGFloat)h);
                CGContextScaleCTM(cg, 1, -1);
                break;
            case 5:
                CGContextTranslateCTM(cg, (CGFloat)w, (CGFloat)h);
                CGContextRotateCTM(cg, -M_PI_2);
                CGContextScaleCTM(cg, 1, -1);
                break;
            case 6:
                CGContextTranslateCTM(cg, 0, (CGFloat)h);
                CGContextRotateCTM(cg, -M_PI_2);
                break;
            case 7:
                CGContextTranslateCTM(cg, 0, (CGFloat)h);
                CGContextRotateCTM(cg, -M_PI_2);
                CGContextTranslateCTM(cg, (CGFloat)raw_w, 0);
                CGContextScaleCTM(cg, -1, 1);
                break;
            case 8:
                CGContextTranslateCTM(cg, (CGFloat)w, 0);
                CGContextRotateCTM(cg, M_PI_2);
                break;
            default:
                break;
        }

        CGContextSetBlendMode(cg, opaque ? kCGBlendModeCopy : kCGBlendModeNormal);
        CGContextDrawImage(cg, CGRectMake(0, 0, (CGFloat)raw_w, (CGFloat)raw_h), img);
        CGContextRelease(cg);
        CVPixelBufferUnlockBaseAddress(pb, 0);
        CGImageRelease(img);

        pthread_mutex_lock(&ctx->lock);
        int rc = wrap_pixel_buffer_locked(ctx, pb, 0, 0, HIX2_MM_FMT_BGRA8, out_surface);
        pthread_mutex_unlock(&ctx->lock);
        CVPixelBufferRelease(pb);
        return rc;
    }
}

static void vt_decode_callback(
    void* decompressionOutputRefCon,
    void* sourceFrameRefCon,
    OSStatus status,
    VTDecodeInfoFlags infoFlags,
    CVImageBufferRef imageBuffer,
    CMTime presentationTimeStamp,
    CMTime presentationDuration
) {
    (void)infoFlags;
    (void)presentationDuration;
    Hix2MetalMediaCtx* ctx = (Hix2MetalMediaCtx*)decompressionOutputRefCon;
    if (!ctx) return;
    DecodeBatchState* st = ctx->active_batch;
    if (!st) return;
    if (status != noErr) {
        if (st->error_code == 0) st->error_code = (int32_t)status;
        return;
    }
    if (!imageBuffer) return;

    uintptr_t idx = (uintptr_t)sourceFrameRefCon;
    if (st->keep_mask && idx < st->num_packets && st->keep_mask[idx] == 0) {
        return;
    }
    if (st->count == st->cap) {
        size_t nc = st->cap ? st->cap * 2 : 32;
        DecodedFrameItem* tmp = (DecodedFrameItem*)realloc(st->items, nc * sizeof(DecodedFrameItem));
        if (!tmp) {
            st->error_code = -12;
            return;
        }
        st->items = tmp;
        st->cap = nc;
    }
    int64_t pts_ns = 0;
    if (CMTIME_IS_VALID(presentationTimeStamp) && presentationTimeStamp.timescale > 0) {
        pts_ns = (int64_t)((double)presentationTimeStamp.value * 1e9 / (double)presentationTimeStamp.timescale);
    }
    st->items[st->count++] = (DecodedFrameItem){
        .pb = (CVPixelBufferRef)CFRetain(imageBuffer),
        .pts_ns = pts_ns,
        .pkt_idx = idx,
    };
}

static int cmp_decoded_pts(const void* a, const void* b) {
    const DecodedFrameItem* da = (const DecodedFrameItem*)a;
    const DecodedFrameItem* db = (const DecodedFrameItem*)b;
    if (da->pts_ns < db->pts_ns) return -1;
    if (da->pts_ns > db->pts_ns) return 1;
    if (da->pkt_idx < db->pkt_idx) return -1;
    if (da->pkt_idx > db->pkt_idx) return 1;
    return 0;
}

static int find_start_code(const uint8_t* p, size_t n, size_t from, size_t* out_pos, size_t* out_sc_len) {
    for (size_t i = from; i + 2 < n; i++) {
        if (p[i] == 0 && p[i + 1] == 0) {
            if (p[i + 2] == 1) {
                *out_pos = i;
                *out_sc_len = 3;
                return 1;
            }
            if (i + 3 < n && p[i + 2] == 0 && p[i + 3] == 1) {
                *out_pos = i;
                *out_sc_len = 4;
                return 1;
            }
        }
    }
    return 0;
}

static CMFormatDescriptionRef create_format_desc_from_extradata(
    uint32_t codec,
    uint32_t width,
    uint32_t height,
    const uint8_t* extradata,
    size_t extradata_len,
    uint8_t is_annexb
) {
    CMFormatDescriptionRef fmt = NULL;
    if (codec == HIX2_MM_CODEC_JPEG) {
        if (CMVideoFormatDescriptionCreate(
                kCFAllocatorDefault, kCMVideoCodecType_JPEG, (int32_t)width, (int32_t)height, NULL, &fmt) == noErr) {
            return fmt;
        }
        return NULL;
    }

    if (!is_annexb && extradata && extradata_len > 0) {
        CFStringRef atom_key = NULL;
        CMVideoCodecType vt_codec = 0;
        if (codec == HIX2_MM_CODEC_H264) {
            atom_key = CFSTR("avcC");
            vt_codec = kCMVideoCodecType_H264;
        } else if (codec == HIX2_MM_CODEC_HEVC) {
            atom_key = CFSTR("hvcC");
            vt_codec = kCMVideoCodecType_HEVC;
        } else if (codec == HIX2_MM_CODEC_AV1) {
            atom_key = CFSTR("av1C");
            vt_codec = kCMVideoCodecType_AV1;
        }
        if (atom_key != NULL) {
            NSData* box = [NSData dataWithBytes:extradata length:extradata_len];
            NSDictionary* ext = @{ (__bridge id)kCMFormatDescriptionExtension_SampleDescriptionExtensionAtoms : @{ (__bridge id)atom_key : box } };
            if (CMVideoFormatDescriptionCreate(
                    kCFAllocatorDefault,
                    vt_codec,
                    (int32_t)(width ? width : 16),
                    (int32_t)(height ? height : 16),
                    (__bridge CFDictionaryRef)ext,
                    &fmt) == noErr) {
                return fmt;
            }
        }
        return NULL;
    }

    if (is_annexb && extradata && extradata_len > 4) {
        if (codec == HIX2_MM_CODEC_H264) {
            const uint8_t* ptrs[8];
            size_t sizes[8];
            size_t n_params = 0;
            size_t pos = 0, sc_len = 0;
            while (find_start_code(extradata, extradata_len, pos, &pos, &sc_len) && n_params < 8) {
                size_t nal_start = pos + sc_len;
                size_t next_pos = 0, next_sc = 0;
                size_t nal_end = find_start_code(extradata, extradata_len, nal_start, &next_pos, &next_sc) ? next_pos : extradata_len;
                if (nal_end > nal_start) {
                    uint8_t ntype = extradata[nal_start] & 0x1F;
                    if (ntype == 7 || ntype == 8) {
                        ptrs[n_params] = extradata + nal_start;
                        sizes[n_params] = nal_end - nal_start;
                        n_params++;
                    }
                }
                pos = nal_end;
            }
            if (n_params >= 2) {
                if (CMVideoFormatDescriptionCreateFromH264ParameterSets(
                        kCFAllocatorDefault, n_params, ptrs, sizes, 4, &fmt) == noErr) {
                    return fmt;
                }
            }
        } else if (codec == HIX2_MM_CODEC_HEVC) {
            const uint8_t* ptrs[8];
            size_t sizes[8];
            size_t n_params = 0;
            size_t pos = 0, sc_len = 0;
            while (find_start_code(extradata, extradata_len, pos, &pos, &sc_len) && n_params < 8) {
                size_t nal_start = pos + sc_len;
                size_t next_pos = 0, next_sc = 0;
                size_t nal_end = find_start_code(extradata, extradata_len, nal_start, &next_pos, &next_sc) ? next_pos : extradata_len;
                if (nal_end > nal_start) {
                    uint8_t ntype = (extradata[nal_start] >> 1) & 0x3F;
                    if (ntype == 32 || ntype == 33 || ntype == 34) {
                        ptrs[n_params] = extradata + nal_start;
                        sizes[n_params] = nal_end - nal_start;
                        n_params++;
                    }
                }
                pos = nal_end;
            }
            if (n_params >= 2) {
                if (CMVideoFormatDescriptionCreateFromHEVCParameterSets(
                        kCFAllocatorDefault, n_params, ptrs, sizes, 4, NULL, &fmt) == noErr) {
                    return fmt;
                }
            }
        }
    }
    return NULL;
}

static uint8_t* annexb_to_avcc_alloc(const uint8_t* data, size_t len, uint32_t codec, size_t* out_len) {
    size_t total = 0;
    size_t pos = 0, sc_len = 0;
    while (find_start_code(data, len, pos, &pos, &sc_len)) {
        size_t nal_start = pos + sc_len;
        size_t next_pos = 0, next_sc = 0;
        size_t nal_end = find_start_code(data, len, nal_start, &next_pos, &next_sc) ? next_pos : len;
        if (nal_end > nal_start) {
            int keep_nal = 1;
            if (codec == HIX2_MM_CODEC_H264) {
                uint8_t t = data[nal_start] & 0x1F;
                if (t == 7 || t == 8) keep_nal = 0;
            } else if (codec == HIX2_MM_CODEC_HEVC) {
                uint8_t t = (data[nal_start] >> 1) & 0x3F;
                if (t == 32 || t == 33 || t == 34) keep_nal = 0;
            }
            if (keep_nal) total += 4 + (nal_end - nal_start);
        }
        pos = nal_end;
    }
    if (total == 0) return NULL;
    uint8_t* out = (uint8_t*)malloc(total);
    if (!out) return NULL;
    size_t off = 0;
    pos = 0;
    while (find_start_code(data, len, pos, &pos, &sc_len)) {
        size_t nal_start = pos + sc_len;
        size_t next_pos = 0, next_sc = 0;
        size_t nal_end = find_start_code(data, len, nal_start, &next_pos, &next_sc) ? next_pos : len;
        if (nal_end > nal_start) {
            int keep_nal = 1;
            if (codec == HIX2_MM_CODEC_H264) {
                uint8_t t = data[nal_start] & 0x1F;
                if (t == 7 || t == 8) keep_nal = 0;
            } else if (codec == HIX2_MM_CODEC_HEVC) {
                uint8_t t = (data[nal_start] >> 1) & 0x3F;
                if (t == 32 || t == 33 || t == 34) keep_nal = 0;
            }
            if (keep_nal) {
                uint32_t nlen = (uint32_t)(nal_end - nal_start);
                out[off + 0] = (uint8_t)(nlen >> 24);
                out[off + 1] = (uint8_t)(nlen >> 16);
                out[off + 2] = (uint8_t)(nlen >> 8);
                out[off + 3] = (uint8_t)(nlen);
                memcpy(out + off + 4, data + nal_start, nlen);
                off += 4 + nlen;
            }
        }
        pos = nal_end;
    }
    *out_len = off;
    return out;
}

static int ensure_vt_session_locked(
    Hix2MetalMediaCtx* ctx,
    uint32_t codec,
    uint32_t width,
    uint32_t height,
    const uint8_t* extradata,
    size_t extradata_len,
    uint8_t is_annexb,
    uint32_t flags
) {
    int same_extra = (extradata_len == ctx->vt_extradata_len) &&
        (extradata_len == 0 || (extradata && ctx->vt_extradata && memcmp(extradata, ctx->vt_extradata, extradata_len) == 0));
    if (ctx->vt_session != NULL &&
        ctx->vt_codec == codec &&
        ctx->vt_width == width &&
        ctx->vt_height == height &&
        ctx->vt_extradata_is_annexb == is_annexb &&
        same_extra) {
        return 0;
    }

    reset_vt_session_locked(ctx);

    CMFormatDescriptionRef fmt = create_format_desc_from_extradata(codec, width, height, extradata, extradata_len, is_annexb);
    if (!fmt) return -20;

    NSDictionary* dec_spec = (flags & HIX2_MM_FLAG_HW_REQUIRED)
        ? @{ (id)kVTVideoDecoderSpecification_RequireHardwareAcceleratedVideoDecoder : @YES }
        : @{ (id)kVTVideoDecoderSpecification_EnableHardwareAcceleratedVideoDecoder : @YES };

    NSDictionary* dst_attrs = @{
        (id)kCVPixelBufferPixelFormatTypeKey : @(kCVPixelFormatType_420YpCbCr8BiPlanarFullRange),
        (id)kCVPixelBufferIOSurfacePropertiesKey : @{},
        (id)kCVPixelBufferMetalCompatibilityKey : @YES,
    };

    VTDecompressionOutputCallbackRecord cb = {
        .decompressionOutputCallback = vt_decode_callback,
        .decompressionOutputRefCon = ctx,
    };

    VTDecompressionSessionRef sess = NULL;
    OSStatus st = VTDecompressionSessionCreate(
        kCFAllocatorDefault,
        fmt,
        (__bridge CFDictionaryRef)dec_spec,
        (__bridge CFDictionaryRef)dst_attrs,
        &cb,
        &sess
    );
    if (st != noErr || sess == NULL) {
        CFRelease(fmt);
        return -21;
    }

    CFBooleanRef hw_prop = NULL;
    uint32_t hw_active = 0;
    if (VTSessionCopyProperty(sess, kVTDecompressionPropertyKey_UsingHardwareAcceleratedVideoDecoder, kCFAllocatorDefault, &hw_prop) == noErr && hw_prop) {
        if (CFGetTypeID(hw_prop) == CFBooleanGetTypeID()) {
            hw_active = CFBooleanGetValue(hw_prop) ? 1u : 0u;
        }
        CFRelease(hw_prop);
    }

    ctx->vt_session = sess;
    ctx->vt_fmt_desc = fmt;
    ctx->vt_codec = codec;
    ctx->vt_width = width;
    ctx->vt_height = height;
    ctx->vt_extradata_is_annexb = is_annexb;
    ctx->vt_hw_active = hw_active;
    if (extradata_len > 0 && extradata) {
        ctx->vt_extradata = (uint8_t*)malloc(extradata_len);
        if (ctx->vt_extradata) {
            memcpy(ctx->vt_extradata, extradata, extradata_len);
            ctx->vt_extradata_len = extradata_len;
        }
    }
    return 0;
}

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
) {
    if (!ctx || !packets || num_packets == 0 || !out_surfaces) return -1;
    for (size_t i = 0; i < num_packets; i++) out_surfaces[i] = NULL;
    if (out_hw_used) *out_hw_used = 0;

    @autoreleasepool {
        pthread_mutex_lock(&ctx->lock);

        const uint8_t* eff_extra = extradata;
        size_t eff_extra_len = extradata_len;
        if (extradata_is_annexb && (!eff_extra || eff_extra_len == 0) && codec != HIX2_MM_CODEC_JPEG && codec != HIX2_MM_CODEC_AV1) {
            eff_extra = packets[0].data;
            eff_extra_len = packets[0].size;
        }

        if (ensure_vt_session_locked(ctx, codec, width, height, eff_extra, eff_extra_len, extradata_is_annexb, flags) != 0) {
            pthread_mutex_unlock(&ctx->lock);
            return -20;
        }
        uint32_t hw_used = ctx->vt_hw_active;

        uint8_t* keep_mask = (uint8_t*)malloc(num_packets);
        if (!keep_mask) {
            pthread_mutex_unlock(&ctx->lock);
            return -12;
        }
        for (size_t i = 0; i < num_packets; i++) keep_mask[i] = packets[i].keep_output;

        DecodeBatchState st = {
            .items = NULL,
            .count = 0,
            .cap = 0,
            .keep_mask = keep_mask,
            .num_packets = num_packets,
            .error_code = 0,
        };
        ctx->active_batch = &st;

        uint8_t** owned_pkts = NULL;
        if (extradata_is_annexb && (codec == HIX2_MM_CODEC_H264 || codec == HIX2_MM_CODEC_HEVC)) {
            owned_pkts = (uint8_t**)calloc(num_packets, sizeof(uint8_t*));
        }

        for (size_t i = 0; i < num_packets; i++) {
            const uint8_t* pkt_data = packets[i].data;
            size_t pkt_size = packets[i].size;
            if (!pkt_data || pkt_size == 0) continue;

            if (owned_pkts) {
                size_t conv_len = 0;
                uint8_t* conv = annexb_to_avcc_alloc(pkt_data, pkt_size, codec, &conv_len);
                if (!conv) continue;
                owned_pkts[i] = conv;
                pkt_data = conv;
                pkt_size = conv_len;
            }

            CMBlockBufferRef bb = NULL;
            OSStatus bs = CMBlockBufferCreateWithMemoryBlock(
                kCFAllocatorDefault,
                (void*)pkt_data,
                pkt_size,
                kCFAllocatorNull,
                NULL,
                0,
                pkt_size,
                0,
                &bb
            );
            if (bs != noErr || bb == NULL) {
                if (st.error_code == 0) st.error_code = -22;
                break;
            }

            CMSampleTimingInfo timing = {
                .duration = kCMTimeInvalid,
                .presentationTimeStamp = CMTimeMake(packets[i].pts_ns, 1000000000),
                .decodeTimeStamp = kCMTimeInvalid,
            };
            CMSampleBufferRef sb = NULL;
            OSStatus ss = CMSampleBufferCreateReady(
                kCFAllocatorDefault,
                bb,
                ctx->vt_fmt_desc,
                1,
                1,
                &timing,
                1,
                &pkt_size,
                &sb
            );
            CFRelease(bb);
            if (ss != noErr || sb == NULL) {
                if (st.error_code == 0) st.error_code = -23;
                break;
            }

            VTDecodeFrameFlags dflags = kVTDecodeFrame_EnableAsynchronousDecompression;
            if (packets[i].keep_output == 0 && (codec == HIX2_MM_CODEC_JPEG || codec == HIX2_MM_CODEC_AV1)) {
                dflags |= kVTDecodeFrame_DoNotOutputFrame;
            }
            VTDecodeInfoFlags info_out = 0;
            OSStatus ds = VTDecompressionSessionDecodeFrame(
                ctx->vt_session,
                sb,
                dflags,
                (void*)(uintptr_t)i,
                &info_out
            );
            CFRelease(sb);
            if (ds != noErr) {
                if (st.error_code == 0) st.error_code = (int32_t)ds;
                break;
            }
        }

        VTDecompressionSessionWaitForAsynchronousFrames(ctx->vt_session);
        ctx->active_batch = NULL;

        if (owned_pkts) {
            for (size_t i = 0; i < num_packets; i++) free(owned_pkts[i]);
            free(owned_pkts);
        }
        free(keep_mask);

        if (st.count > 1 && sort_by_pts != 0) {
            qsort(st.items, st.count, sizeof(DecodedFrameItem), cmp_decoded_pts);
        }

        size_t out_written = 0;
        for (size_t i = 0; i < st.count; i++) {
            Hix2MetalSurface* surf = NULL;
            int wrc = wrap_pixel_buffer_locked(ctx, st.items[i].pb, st.items[i].pts_ns, hw_used, HIX2_MM_FMT_NV12_FULL_601, &surf);
            CVPixelBufferRelease(st.items[i].pb);
            if (wrc != 0) {
                if (st.error_code == 0) st.error_code = wrc;
                continue;
            }
            if (sort_by_pts == 0 && st.items[i].pkt_idx < num_packets && out_surfaces[st.items[i].pkt_idx] == NULL) {
                out_surfaces[st.items[i].pkt_idx] = surf;
            } else {
                while (out_written < num_packets && (packets[out_written].keep_output == 0 || out_surfaces[out_written] != NULL)) out_written++;
                if (out_written < num_packets) {
                    out_surfaces[out_written++] = surf;
                } else {
                    hix2_metal_surface_release(surf);
                }
            }
        }
        free(st.items);
        pthread_mutex_unlock(&ctx->lock);

        if (out_hw_used) *out_hw_used = hw_used;
        return st.error_code;
    }
}

int32_t hix2_metal_media_transfer_surface(
    Hix2MetalMediaCtx* ctx,
    const Hix2MetalSurface* src,
    uint32_t dst_w,
    uint32_t dst_h,
    uint32_t target_fmt,
    Hix2MetalSurface** out_surface
) {
    if (!ctx || !src || !src->pixel_buffer || dst_w == 0 || dst_h == 0 || !out_surface) return -1;
    *out_surface = NULL;
    OSType ost = (target_fmt == HIX2_MM_FMT_BGRA8)
        ? kCVPixelFormatType_32BGRA
        : (target_fmt == HIX2_MM_FMT_NV12_VIDEO_709
            ? kCVPixelFormatType_420YpCbCr8BiPlanarVideoRange
            : kCVPixelFormatType_420YpCbCr8BiPlanarFullRange);

    CVPixelBufferRef dst_pb = create_iosurface_pixel_buffer(dst_w, dst_h, ost);
    if (!dst_pb) return -2;

    pthread_mutex_lock(&ctx->lock);
    OSStatus st = VTPixelTransferSessionTransferImage(ctx->transfer_session, src->pixel_buffer, dst_pb);
    int rc = 0;
    if (st != noErr) {
        rc = (int)st;
    } else {
        rc = wrap_pixel_buffer_locked(ctx, dst_pb, src->pts_ns, src->hw_decoded, target_fmt, out_surface);
    }
    pthread_mutex_unlock(&ctx->lock);
    CVPixelBufferRelease(dst_pb);
    return rc;
}

typedef struct EncodeIntraState {
    uint8_t* dst;
    size_t cap;
    size_t len;
    int32_t error_code;
} EncodeIntraState;

static size_t append_annexb_buf(uint8_t* dst, size_t cap, size_t off, const uint8_t* src, size_t len) {
    static const uint8_t sc[4] = { 0, 0, 0, 1 };
    if (off + 4 + len > cap) return (size_t)-1;
    memcpy(dst + off, sc, 4);
    memcpy(dst + off + 4, src, len);
    return off + 4 + len;
}

static void vt_encode_callback(
    void* outputCallbackRefCon,
    void* sourceFrameRefCon,
    OSStatus status,
    VTEncodeInfoFlags infoFlags,
    CMSampleBufferRef sampleBuffer
) {
    (void)sourceFrameRefCon;
    (void)infoFlags;
    EncodeIntraState* st = (EncodeIntraState*)outputCallbackRefCon;
    if (!st) return;
    if (status != noErr || !sampleBuffer) {
        if (st->error_code == 0) st->error_code = status ? (int32_t)status : -30;
        return;
    }

    CMFormatDescriptionRef fmt = CMSampleBufferGetFormatDescription(sampleBuffer);
    CMVideoCodecType ctype = fmt ? CMFormatDescriptionGetMediaSubType(fmt) : 0;
    size_t off = 0;
    if (ctype == kCMVideoCodecType_H264) {
        size_t pcount = 0;
        CMVideoFormatDescriptionGetH264ParameterSetAtIndex(fmt, 0, NULL, NULL, &pcount, NULL);
        for (size_t pi = 0; pi < pcount; pi++) {
            const uint8_t* p = NULL;
            size_t plen = 0;
            if (CMVideoFormatDescriptionGetH264ParameterSetAtIndex(fmt, pi, &p, &plen, NULL, NULL) == noErr && p && plen > 0) {
                off = append_annexb_buf(st->dst, st->cap, off, p, plen);
                if (off == (size_t)-1) { st->error_code = -31; return; }
            }
        }
    } else if (ctype == kCMVideoCodecType_HEVC) {
        size_t pcount = 0;
        CMVideoFormatDescriptionGetHEVCParameterSetAtIndex(fmt, 0, NULL, NULL, &pcount, NULL);
        for (size_t pi = 0; pi < pcount; pi++) {
            const uint8_t* p = NULL;
            size_t plen = 0;
            if (CMVideoFormatDescriptionGetHEVCParameterSetAtIndex(fmt, pi, &p, &plen, NULL, NULL) == noErr && p && plen > 0) {
                off = append_annexb_buf(st->dst, st->cap, off, p, plen);
                if (off == (size_t)-1) { st->error_code = -31; return; }
            }
        }
    }

    CMBlockBufferRef bb = CMSampleBufferGetDataBuffer(sampleBuffer);
    if (!bb) { st->error_code = -32; return; }
    size_t total = 0;
    char* ptr = NULL;
    if (CMBlockBufferGetDataPointer(bb, 0, NULL, &total, &ptr) != noErr || !ptr) {
        st->error_code = -33;
        return;
    }
    size_t pos = 0;
    while (pos + 4 <= total) {
        uint32_t nlen = ((uint32_t)(uint8_t)ptr[pos] << 24) |
                        ((uint32_t)(uint8_t)ptr[pos + 1] << 16) |
                        ((uint32_t)(uint8_t)ptr[pos + 2] << 8) |
                        ((uint32_t)(uint8_t)ptr[pos + 3]);
        pos += 4;
        if (pos + nlen > total) { st->error_code = -34; return; }
        off = append_annexb_buf(st->dst, st->cap, off, (const uint8_t*)(ptr + pos), nlen);
        if (off == (size_t)-1) { st->error_code = -31; return; }
        pos += nlen;
    }
    st->len = off;
}

int32_t hix2_metal_media_encode_intra(
    Hix2MetalMediaCtx* ctx,
    const Hix2MetalSurface* src,
    uint32_t codec,
    uint8_t* dst,
    size_t dst_cap,
    size_t* out_len
) {
    if (!ctx || !src || !src->pixel_buffer || !dst || dst_cap == 0 || !out_len) return -1;
    *out_len = 0;
    CMVideoCodecType ctype = (codec == HIX2_MM_CODEC_HEVC) ? kCMVideoCodecType_HEVC : kCMVideoCodecType_H264;
    EncodeIntraState st = {
        .dst = dst,
        .cap = dst_cap,
        .len = 0,
        .error_code = 0,
    };
    @autoreleasepool {
        NSDictionary* enc_spec = @{ (id)kVTVideoEncoderSpecification_EnableHardwareAcceleratedVideoEncoder : @YES };
        VTCompressionSessionRef comp = NULL;
        OSStatus cs = VTCompressionSessionCreate(
            kCFAllocatorDefault,
            (int32_t)src->width,
            (int32_t)src->height,
            ctype,
            (__bridge CFDictionaryRef)enc_spec,
            NULL,
            kCFAllocatorDefault,
            vt_encode_callback,
            &st,
            &comp
        );
        if (cs != noErr || comp == NULL) return -35;
        VTSessionSetProperty(comp, kVTCompressionPropertyKey_RealTime, kCFBooleanTrue);
        VTSessionSetProperty(comp, kVTCompressionPropertyKey_AllowFrameReordering, kCFBooleanFalse);
        VTSessionSetProperty(comp, kVTCompressionPropertyKey_AverageBitRate, (__bridge CFNumberRef)@(40 * 1000 * 1000));
        NSDictionary* fopts = @{ (id)kVTEncodeFrameOptionKey_ForceKeyFrame : @YES };
        OSStatus es = VTCompressionSessionEncodeFrame(
            comp,
            src->pixel_buffer,
            CMTimeMake(0, 30),
            CMTimeMake(1, 30),
            (__bridge CFDictionaryRef)fopts,
            NULL,
            NULL
        );
        VTCompressionSessionCompleteFrames(comp, kCMTimeInvalid);
        VTCompressionSessionInvalidate(comp);
        CFRelease(comp);
        if (es != noErr) return (int32_t)es;
        if (st.error_code != 0) return st.error_code;
        *out_len = st.len;
        return 0;
    }
}

int32_t hix2_metal_surface_info(const Hix2MetalSurface* surf, Hix2MetalSurfaceInfo* out_info) {
    if (!surf || !out_info) return -1;
    out_info->mtl_tex0 = surf->mtl_tex0;
    out_info->mtl_tex1 = surf->mtl_tex1;
    out_info->retain_ref0 = surf->tex_ref0 ? (void*)surf->tex_ref0 : (void*)surf->pixel_buffer;
    out_info->retain_ref1 = (void*)surf->tex_ref1;
    out_info->width = surf->width;
    out_info->height = surf->height;
    out_info->pixel_format = surf->pixel_format;
    out_info->num_textures = surf->num_textures;
    out_info->pts_ns = surf->pts_ns;
    out_info->hw_decoded = surf->hw_decoded;
    out_info->reserved = 0;
    return 0;
}

static inline uint8_t clamp_u8_f(float x) {
    if (x <= 0.0f) return 0;
    if (x >= 255.0f) return 255;
    return (uint8_t)lroundf(x);
}

int32_t hix2_metal_surface_to_rgb(Hix2MetalMediaCtx* ctx, const Hix2MetalSurface* surf, uint8_t* dst_rgb, size_t dst_cap) {
    if (!surf || !surf->pixel_buffer || !dst_rgb) return -1;
    size_t need = (size_t)surf->width * (size_t)surf->height * 3u;
    if (dst_cap < need) return -2;

    CVPixelBufferRef pb = surf->pixel_buffer;
    OSType ost = CVPixelBufferGetPixelFormatType(pb);
    if (ost == kCVPixelFormatType_32BGRA) {
        CVPixelBufferLockBaseAddress(pb, kCVPixelBufferLock_ReadOnly);
        const uint8_t* base = (const uint8_t*)CVPixelBufferGetBaseAddress(pb);
        size_t stride = CVPixelBufferGetBytesPerRow(pb);
        for (uint32_t y = 0; y < surf->height; y++) {
            const uint8_t* row = base + (size_t)y * stride;
            uint8_t* out = dst_rgb + (size_t)y * surf->width * 3u;
            for (uint32_t x = 0; x < surf->width; x++) {
                out[x * 3 + 0] = row[x * 4 + 2];
                out[x * 3 + 1] = row[x * 4 + 1];
                out[x * 3 + 2] = row[x * 4 + 0];
            }
        }
        CVPixelBufferUnlockBaseAddress(pb, kCVPixelBufferLock_ReadOnly);
        return 0;
    }

    if ((ost == kCVPixelFormatType_420YpCbCr8BiPlanarFullRange ||
         ost == kCVPixelFormatType_420YpCbCr8BiPlanarVideoRange) &&
        CVPixelBufferGetPlaneCount(pb) >= 2) {
        uint32_t fmt = classify_cv_format(pb, HIX2_MM_FMT_NV12_FULL_601);
        int full_range = (fmt == HIX2_MM_FMT_NV12_FULL_601 || fmt == 3u);
        int is_709 = (fmt == HIX2_MM_FMT_NV12_VIDEO_709 || fmt == 3u);
        CVPixelBufferLockBaseAddress(pb, kCVPixelBufferLock_ReadOnly);
        const uint8_t* y_plane = (const uint8_t*)CVPixelBufferGetBaseAddressOfPlane(pb, 0);
        const uint8_t* uv_plane = (const uint8_t*)CVPixelBufferGetBaseAddressOfPlane(pb, 1);
        size_t y_stride = CVPixelBufferGetBytesPerRowOfPlane(pb, 0);
        size_t uv_stride = CVPixelBufferGetBytesPerRowOfPlane(pb, 1);
        for (uint32_t py = 0; py < surf->height; py++) {
            const uint8_t* yr = y_plane + (size_t)py * y_stride;
            const uint8_t* uvr = uv_plane + (size_t)(py >> 1) * uv_stride;
            uint8_t* out = dst_rgb + (size_t)py * surf->width * 3u;
            for (uint32_t px = 0; px < surf->width; px++) {
                size_t cx = (size_t)(px >> 1) * 2u;
                float yv = (float)yr[px];
                float cb = (float)uvr[cx + 0] - 128.0f;
                float cr = (float)uvr[cx + 1] - 128.0f;
                if (!full_range) {
                    yv = (yv - 16.0f) * (255.0f / 219.0f);
                    cb = cb * (255.0f / 224.0f);
                    cr = cr * (255.0f / 224.0f);
                }
                if (is_709) {
                    out[px * 3 + 0] = clamp_u8_f(yv + 1.5748f * cr);
                    out[px * 3 + 1] = clamp_u8_f(yv - 0.187324f * cb - 0.468124f * cr);
                    out[px * 3 + 2] = clamp_u8_f(yv + 1.8556f * cb);
                } else {
                    out[px * 3 + 0] = clamp_u8_f(yv + 1.402f * cr);
                    out[px * 3 + 1] = clamp_u8_f(yv - 0.344136f * cb - 0.714136f * cr);
                    out[px * 3 + 2] = clamp_u8_f(yv + 1.772f * cb);
                }
            }
        }
        CVPixelBufferUnlockBaseAddress(pb, kCVPixelBufferLock_ReadOnly);
        return 0;
    }

    if (ctx && ctx->transfer_session) {
        Hix2MetalSurface* bgra = NULL;
        int rc = hix2_metal_media_transfer_surface(ctx, surf, surf->width, surf->height, HIX2_MM_FMT_BGRA8, &bgra);
        if (rc != 0 || !bgra) return rc ? rc : -3;
        int rr = hix2_metal_surface_to_rgb(ctx, bgra, dst_rgb, dst_cap);
        hix2_metal_surface_release(bgra);
        return rr;
    }
    return -4;
}

int32_t hix2_metal_surface_from_rgb(Hix2MetalMediaCtx* ctx, const uint8_t* src_rgb, uint32_t width, uint32_t height, Hix2MetalSurface** out_surface) {
    if (!ctx || !src_rgb || width == 0 || height == 0 || !out_surface) return -1;
    CVPixelBufferRef pb = create_iosurface_pixel_buffer(width, height, kCVPixelFormatType_32BGRA);
    if (!pb) return -2;
    CVPixelBufferLockBaseAddress(pb, 0);
    uint8_t* base = (uint8_t*)CVPixelBufferGetBaseAddress(pb);
    size_t stride = CVPixelBufferGetBytesPerRow(pb);
    for (uint32_t y = 0; y < height; y++) {
        const uint8_t* in = src_rgb + (size_t)y * width * 3u;
        uint8_t* out = base + (size_t)y * stride;
        for (uint32_t x = 0; x < width; x++) {
            out[x * 4 + 0] = in[x * 3 + 2];
            out[x * 4 + 1] = in[x * 3 + 1];
            out[x * 4 + 2] = in[x * 3 + 0];
            out[x * 4 + 3] = 255;
        }
    }
    CVPixelBufferUnlockBaseAddress(pb, 0);

    pthread_mutex_lock(&ctx->lock);
    int rc = wrap_pixel_buffer_locked(ctx, pb, 0, 0, HIX2_MM_FMT_BGRA8, out_surface);
    pthread_mutex_unlock(&ctx->lock);
    CVPixelBufferRelease(pb);
    return rc;
}

void hix2_metal_surface_release(Hix2MetalSurface* surf) {
    if (!surf) return;
    if (surf->tex_ref0) CFRelease(surf->tex_ref0);
    if (surf->tex_ref1) CFRelease(surf->tex_ref1);
    if (surf->pixel_buffer) CFRelease(surf->pixel_buffer);
    free(surf);
}

void hix2_metal_media_free_bytes(void* p) {
    free(p);
}

int32_t hix2_metal_surface_encode_image(
    Hix2MetalMediaCtx* ctx,
    const Hix2MetalSurface* src,
    const char* uti_cstr,
    float quality,
    uint8_t** out_bytes,
    size_t* out_len
) {
    if (!ctx || !src || !src->pixel_buffer || !uti_cstr || !out_bytes || !out_len) return -1;
    *out_bytes = NULL;
    *out_len = 0;

    @autoreleasepool {
        Hix2MetalSurface* bgra_owned = NULL;
        const Hix2MetalSurface* use_src = src;
        if (src->pixel_format != HIX2_MM_FMT_BGRA8) {
            if (hix2_metal_media_transfer_surface(ctx, src, src->width, src->height, HIX2_MM_FMT_BGRA8, &bgra_owned) != 0 || !bgra_owned) {
                return -2;
            }
            use_src = bgra_owned;
        }

        CVPixelBufferRef pb = use_src->pixel_buffer;
        CVPixelBufferLockBaseAddress(pb, kCVPixelBufferLock_ReadOnly);
        void* base = CVPixelBufferGetBaseAddress(pb);
        size_t stride = CVPixelBufferGetBytesPerRow(pb);
        CGColorSpaceRef cs = CGColorSpaceCreateWithName(kCGColorSpaceSRGB);
        if (!cs) cs = CGColorSpaceCreateDeviceRGB();
        CGBitmapInfo bmi = kCGBitmapByteOrder32Little | kCGImageAlphaPremultipliedFirst;
        CGContextRef cg = CGBitmapContextCreate(base, use_src->width, use_src->height, 8, stride, cs, bmi);
        CGColorSpaceRelease(cs);
        CGImageRef cg_img = cg ? CGBitmapContextCreateImage(cg) : NULL;
        if (cg) CGContextRelease(cg);
        CVPixelBufferUnlockBaseAddress(pb, kCVPixelBufferLock_ReadOnly);
        if (bgra_owned) hix2_metal_surface_release(bgra_owned);
        if (!cg_img) return -3;

        CFStringRef uti = CFStringCreateWithCString(kCFAllocatorDefault, uti_cstr, kCFStringEncodingUTF8);
        CFMutableDataRef mdata = CFDataCreateMutable(kCFAllocatorDefault, 0);
        CGImageDestinationRef dest = (uti && mdata) ? CGImageDestinationCreateWithData(mdata, uti, 1, NULL) : NULL;
        if (uti) CFRelease(uti);
        if (!dest) {
            if (mdata) CFRelease(mdata);
            CGImageRelease(cg_img);
            return -4;
        }
        NSDictionary* opts = @{ (id)kCGImageDestinationLossyCompressionQuality : @(quality) };
        CGImageDestinationAddImage(dest, cg_img, (__bridge CFDictionaryRef)opts);
        BOOL ok = CGImageDestinationFinalize(dest);
        CFRelease(dest);
        CGImageRelease(cg_img);
        if (!ok) {
            CFRelease(mdata);
            return -5;
        }
        CFIndex len = CFDataGetLength(mdata);
        uint8_t* buf = (uint8_t*)malloc((size_t)len);
        if (!buf) {
            CFRelease(mdata);
            return -6;
        }
        memcpy(buf, CFDataGetBytePtr(mdata), (size_t)len);
        CFRelease(mdata);
        *out_bytes = buf;
        *out_len = (size_t)len;
        return 0;
    }
}
