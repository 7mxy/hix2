// HIX2-KIR-METAL batch Viterbi ABI for the Zig quantizer (no Python runtime).
// C/Objective-C only: compiles the u24 MSL once per (ks,nw), dispatches one
// threadgroup per 16x16 tile, and copies q/words back to shared host buffers.
//
// int kir_metal_encode_batch(const char *msl_path,
//                            const float *src,      // n_tiles*256
//                            uint32_t n_tiles,
//                            uint32_t ks,           // 7, 10 or 12
//                            uint32_t nw,           // 22, 20 or 24
//                            int8_t *q,             // n_tiles*256
//                            uint32_t *words,       // n_tiles*nw
//                            char *error_buf,
//                            size_t error_cap);
#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#import <QuartzCore/QuartzCore.h>

#include <stdint.h>
#include <stddef.h>
#include <string.h>

static void set_error(char *buf, size_t cap, NSString *msg) {
    if (buf == NULL || cap == 0) return;
    const char *s = msg != nil ? [msg UTF8String] : "unknown Metal error";
    if (s == NULL) s = "unknown Metal error";
    size_t n = strlen(s);
    if (n >= cap) n = cap - 1;
    memcpy(buf, s, n);
    buf[n] = 0;
}

typedef struct {
    id<MTLDevice> device;
    id<MTLComputePipelineState> pipeline;
    uint32_t ks;
    uint32_t nw;
} BatchCache;

static BatchCache g_cache[8];
static size_t g_cache_count = 0;

static BatchCache *cache_get(const char *path, uint32_t ks, uint32_t nw,
                             char *err, size_t err_cap) {
    for (size_t i = 0; i < g_cache_count; i++) {
        if (g_cache[i].ks == ks && g_cache[i].nw == nw) return &g_cache[i];
    }
    if (g_cache_count >= sizeof(g_cache) / sizeof(g_cache[0])) {
        set_error(err, err_cap, @"Metal batch cache is full");
        return NULL;
    }

    id<MTLDevice> dev = MTLCreateSystemDefaultDevice();
    if (dev == nil) {
        set_error(err, err_cap, @"no Metal device");
        return NULL;
    }

    NSError *e = nil;
    NSString *p = [NSString stringWithUTF8String:path];
    NSString *body = [NSString stringWithContentsOfFile:p encoding:NSUTF8StringEncoding error:&e];
    if (body == nil) {
        set_error(err, err_cap, e != nil ? e.localizedDescription : @"failed to read MSL");
        return NULL;
    }
    NSString *source = [NSString stringWithFormat:
        @"#define KIR_KS %uu\n#define KIR_NW %uu\n%@", ks, nw, body];
    id<MTLLibrary> lib = [dev newLibraryWithSource:source options:nil error:&e];
    if (lib == nil) {
        set_error(err, err_cap, e != nil ? e.localizedDescription : @"failed to compile MSL");
        return NULL;
    }
    const char *kernel_name = (ks == 7u)
        ? "kir_metal_viterbi_u24_f1_k2p75"
        : "kir_metal_viterbi_u24_k2p5";
    id<MTLFunction> fn = [lib newFunctionWithName:[NSString stringWithUTF8String:kernel_name]];
    if (fn == nil) {
        set_error(err, err_cap, [NSString stringWithFormat:@"kernel %s not found", kernel_name]);
        return NULL;
    }
    id<MTLComputePipelineState> ps = [dev newComputePipelineStateWithFunction:fn error:&e];
    if (ps == nil) {
        set_error(err, err_cap, e != nil ? e.localizedDescription : @"failed to create pipeline");
        return NULL;
    }
    BatchCache *c = &g_cache[g_cache_count++];
    c->device = dev;
    c->pipeline = ps;
    c->ks = ks;
    c->nw = nw;
    return c;
}

static id<MTLBuffer> shared_buffer(id<MTLDevice> dev, size_t bytes,
                                   const void *src, char *err, size_t err_cap) {
    id<MTLBuffer> b = [dev newBufferWithLength:bytes options:MTLResourceStorageModeShared];
    if (b == nil) {
        set_error(err, err_cap, @"failed to allocate shared Metal buffer");
        return nil;
    }
    void *dst = [b contents];
    if (dst == NULL) {
        set_error(err, err_cap, @"shared Metal buffer has no host pointer");
        return nil;
    }
    if (src != NULL) memcpy(dst, src, bytes);
    else memset(dst, 0, bytes);
    return b;
}

int kir_metal_encode_batch(const char *msl_path,
                           const float *src, uint32_t n_tiles,
                           uint32_t ks, uint32_t nw,
                           int8_t *q, uint32_t *words,
                           char *err, size_t err_cap) {
    const int codec_ok =
        (ks == 10u && nw == 20u) ||
        (ks == 12u && nw == 24u) ||
        (ks == 7u && nw == 22u);
    if (msl_path == NULL || src == NULL || q == NULL || words == NULL ||
        n_tiles == 0 || !codec_ok) {
        set_error(err, err_cap, @"invalid batch arguments");
        return 1;
    }
    @autoreleasepool {
        BatchCache *c = cache_get(msl_path, ks, nw, err, err_cap);
        if (c == NULL) return 2;

        const size_t src_bytes = (size_t)n_tiles * 256u * sizeof(float);
        const size_t q_bytes = (size_t)n_tiles * 256u;
        const size_t w_bytes = (size_t)n_tiles * nw * sizeof(uint32_t);

        id<MTLBuffer> bs = shared_buffer(c->device, src_bytes, src, err, err_cap);
        if (bs == nil) return 3;
        id<MTLBuffer> bq = shared_buffer(c->device, q_bytes, NULL, err, err_cap);
        if (bq == nil) return 3;
        id<MTLBuffer> bw = shared_buffer(c->device, w_bytes, NULL, err, err_cap);
        if (bw == nil) return 3;

        id<MTLCommandQueue> queue = [c->device newCommandQueue];
        if (queue == nil) {
            set_error(err, err_cap, @"failed to create command queue");
            return 4;
        }
        id<MTLCommandBuffer> cb = [queue commandBuffer];
        id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
        [enc setComputePipelineState:c->pipeline];
        [enc setBuffer:bs offset:0 atIndex:0];
        [enc setBuffer:bq offset:0 atIndex:1];
        [enc setBuffer:bw offset:0 atIndex:2];
        [enc dispatchThreadgroups:MTLSizeMake(n_tiles, 1, 1)
             threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
        [enc endEncoding];
        [cb commit];
        [cb waitUntilCompleted];
        if (cb.status != MTLCommandBufferStatusCompleted) {
            set_error(err, err_cap, cb.error != nil ? cb.error.localizedDescription : @"command buffer failed");
            return 5;
        }
        memcpy(q, [bq contents], q_bytes);
        memcpy(words, [bw contents], w_bytes);
    }
    return 0;
}
