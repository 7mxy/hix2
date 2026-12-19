#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#include "metal_bridge.h"

#include <dispatch/dispatch.h>
#include <pthread.h>
#include <stdatomic.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

typedef struct Hix2MetalSignalObj {
    atomic_int pending;
    pthread_mutex_t mu;
    pthread_cond_t cv;
    uint32_t active;
} Hix2MetalSignalObj;

typedef struct Hix2MetalQueueObj {
    void* cmd_queue_ref; // retained id<MTLCommandQueue>
    void* open_cmd_ref;  // retained id<MTLCommandBuffer>
    void* open_enc_ref;  // retained id<MTLComputeCommandEncoder>
    void* bound_pso_ref; // unretained borrow matching active pso
    void* last_cmd_ref;  // retained id<MTLCommandBuffer>
    uint32_t active;
} Hix2MetalQueueObj;

typedef struct Hix2MetalBufEntry {
    void* buf_ref; // retained id<MTLBuffer>
    uint64_t gpu_va;
    uint64_t size;
    void* host_ptr;
} Hix2MetalBufEntry;

struct Hix2MetalContext {
    void* device_ref; // retained id<MTLDevice>
    Hix2MetalBufEntry* bufs;
    size_t num_bufs;
    size_t cap_bufs;
    __unsafe_unretained id<MTLResource>* res_cache;
    size_t cap_res;

    void** lib_refs; // retained id<MTLLibrary>
    size_t num_libs;
    size_t cap_libs;

    void** pso_refs; // retained id<MTLComputePipelineState>
    size_t num_psos;
    size_t cap_psos;

    Hix2MetalQueueObj* queues;
    size_t num_queues;
    size_t cap_queues;

    Hix2MetalSignalObj* signals;
    size_t num_signals;
    size_t cap_signals;
    pthread_mutex_t lock;
};

static uint32_t infer_cores_from_name(const char* name) {
    if (strstr(name, "M4 Max")) return 40;
    if (strstr(name, "M4 Pro")) return 20;
    if (strstr(name, "M4")) return 10;
    if (strstr(name, "M5 Max")) return 40;
    if (strstr(name, "M5 Ultra")) return 80;
    if (strstr(name, "M3 Max")) return 40;
    if (strstr(name, "M3 Pro")) return 18;
    if (strstr(name, "M2 Max")) return 38;
    if (strstr(name, "M2 Pro")) return 19;
    if (strstr(name, "M1 Max")) return 32;
    if (strstr(name, "M1 Pro")) return 16;
    return 16;
}

static inline void release_cf_slot(void** slot) {
    if (*slot != NULL) {
        CFBridgingRelease(*slot);
        *slot = NULL;
    }
}

static void mark_all_buffers_resident(Hix2MetalContext* ctx, id<MTLComputeCommandEncoder> enc) {
    if (ctx->num_bufs == 0) return;
    if (ctx->num_bufs > ctx->cap_res) {
        size_t new_cap = ctx->num_bufs * 2;
        __unsafe_unretained id<MTLResource>* tmp =
            (__unsafe_unretained id<MTLResource>*)calloc(new_cap, sizeof(__unsafe_unretained id<MTLResource>));
        if (!tmp) return;
        free((void*)ctx->res_cache);
        ctx->res_cache = tmp;
        ctx->cap_res = new_cap;
    }
    size_t cnt = 0;
    for (size_t i = 0; i < ctx->num_bufs; i++) {
        if (ctx->bufs[i].buf_ref != NULL) {
            ctx->res_cache[cnt++] = (__bridge id<MTLResource>)ctx->bufs[i].buf_ref;
        }
    }
    if (cnt > 0) {
        [enc useResources:ctx->res_cache
                    count:(NSUInteger)cnt
                    usage:(MTLResourceUsageRead | MTLResourceUsageWrite)];
    }
}

static int resolve_host_ptr(Hix2MetalContext* ctx, uint64_t va, uint64_t nbytes, void** out_ptr) {
    for (size_t i = 0; i < ctx->num_bufs; i++) {
        if (ctx->bufs[i].buf_ref == NULL) continue;
        uint64_t base = ctx->bufs[i].gpu_va;
        uint64_t sz = ctx->bufs[i].size;
        if (va >= base && va + nbytes <= base + sz) {
            *out_ptr = (uint8_t*)ctx->bufs[i].host_ptr + (size_t)(va - base);
            return 0;
        }
    }
    return -1;
}

static int resolve_mtl_buf(Hix2MetalContext* ctx, uint64_t va, uint64_t nbytes, id<MTLBuffer>* out_buf, NSUInteger* out_off) {
    for (size_t i = 0; i < ctx->num_bufs; i++) {
        if (ctx->bufs[i].buf_ref == NULL) continue;
        uint64_t base = ctx->bufs[i].gpu_va;
        uint64_t sz = ctx->bufs[i].size;
        if (va >= base && va + nbytes <= base + sz) {
            *out_buf = (__bridge id<MTLBuffer>)ctx->bufs[i].buf_ref;
            *out_off = (NSUInteger)(va - base);
            return 0;
        }
    }
    return -1;
}

static void attach_signal_handler(Hix2MetalContext* ctx, id<MTLCommandBuffer> cmd, uint64_t sig_handle) {
    if (sig_handle == 0 || sig_handle > ctx->num_signals) return;
    Hix2MetalSignalObj* s = &ctx->signals[sig_handle - 1];
    if (!s->active) return;
    atomic_store_explicit(&s->pending, 1, memory_order_release);
    [cmd addCompletedHandler:^(id<MTLCommandBuffer> _Nonnull completed) {
        (void)completed;
        pthread_mutex_lock(&s->mu);
        atomic_store_explicit(&s->pending, 0, memory_order_release);
        pthread_cond_broadcast(&s->cv);
        pthread_mutex_unlock(&s->mu);
    }];
}

static int commit_open_queue_locked(Hix2MetalContext* ctx, Hix2MetalQueueObj* q, uint64_t sig_handle) {
    if (q->open_enc_ref != NULL) {
        id<MTLComputeCommandEncoder> enc = (__bridge id<MTLComputeCommandEncoder>)q->open_enc_ref;
        [enc endEncoding];
        release_cf_slot(&q->open_enc_ref);
        q->bound_pso_ref = NULL;
    }
    if (q->open_cmd_ref != NULL) {
        id<MTLCommandBuffer> cmd = (__bridge id<MTLCommandBuffer>)q->open_cmd_ref;
        attach_signal_handler(ctx, cmd, sig_handle);
        [cmd commit];
        release_cf_slot(&q->last_cmd_ref);
        q->last_cmd_ref = q->open_cmd_ref;
        q->open_cmd_ref = NULL;
        return 0;
    }
    if (sig_handle != 0) {
        id<MTLCommandBuffer> last_cmd = q->last_cmd_ref ? (__bridge id<MTLCommandBuffer>)q->last_cmd_ref : nil;
        if (last_cmd != nil && last_cmd.status < MTLCommandBufferStatusCompleted) {
            id<MTLCommandQueue> cq = (__bridge id<MTLCommandQueue>)q->cmd_queue_ref;
            id<MTLCommandBuffer> marker = [cq commandBuffer];
            if (!marker) return -1;
            attach_signal_handler(ctx, marker, sig_handle);
            [marker commit];
            release_cf_slot(&q->last_cmd_ref);
            q->last_cmd_ref = (void*)CFBridgingRetain(marker);
        } else if (sig_handle <= ctx->num_signals) {
            Hix2MetalSignalObj* s = &ctx->signals[sig_handle - 1];
            atomic_store_explicit(&s->pending, 0, memory_order_release);
        }
    }
    return 0;
}

static int ensure_open_encoder_locked(Hix2MetalContext* ctx, Hix2MetalQueueObj* q) {
    if (q->open_cmd_ref == NULL) {
        id<MTLCommandQueue> cq = (__bridge id<MTLCommandQueue>)q->cmd_queue_ref;
        id<MTLCommandBuffer> cmd = [cq commandBuffer];
        if (cmd == nil) return -1;
        q->open_cmd_ref = (void*)CFBridgingRetain(cmd);
    }
    if (q->open_enc_ref == NULL) {
        id<MTLCommandBuffer> cmd = (__bridge id<MTLCommandBuffer>)q->open_cmd_ref;
        id<MTLComputeCommandEncoder> enc = [cmd computeCommandEncoder];
        if (enc == nil) return -1;
        q->open_enc_ref = (void*)CFBridgingRetain(enc);
        q->bound_pso_ref = NULL;
        mark_all_buffers_resident(ctx, enc);
    }
    return 0;
}

Hix2MetalContext* hix2_metal_create(Hix2MetalDeviceInfo* out_info) {
    @autoreleasepool {
        id<MTLDevice> dev = MTLCreateSystemDefaultDevice();
        if (dev == nil) return NULL;
        Hix2MetalContext* ctx = (Hix2MetalContext*)calloc(1, sizeof(Hix2MetalContext));
        if (!ctx) return NULL;
        ctx->device_ref = (void*)CFBridgingRetain(dev);
        pthread_mutex_init(&ctx->lock, NULL);

        if (out_info) {
            memset(out_info, 0, sizeof(*out_info));
            const char* cname = dev.name ? dev.name.UTF8String : "Apple GPU";
            snprintf(out_info->name, sizeof(out_info->name), "%s", cname);
            out_info->recommended_working_set_bytes = (uint64_t)dev.recommendedMaxWorkingSetSize;
            out_info->physical_memory_bytes = (uint64_t)[NSProcessInfo processInfo].physicalMemory;
            out_info->max_buffer_length = (uint64_t)dev.maxBufferLength;
            out_info->max_tg_memory_bytes = (uint32_t)dev.maxThreadgroupMemoryLength;
            MTLSize max_t = dev.maxThreadsPerThreadgroup;
            out_info->max_tg_threads = (uint32_t)max_t.width;
            out_info->gpu_cores = infer_cores_from_name(cname);
            out_info->has_unified_memory = dev.hasUnifiedMemory ? 1u : 0u;
#ifdef MTLGPUFamilyApple9
            out_info->has_apple9 = [dev supportsFamily:MTLGPUFamilyApple9] ? 1u : 0u;
#endif
#ifdef MTLGPUFamilyMetal4
            out_info->has_metal4 = [dev supportsFamily:MTLGPUFamilyMetal4] ? 1u : 0u;
#endif
        }
        return ctx;
    }
}

void hix2_metal_destroy(Hix2MetalContext* ctx) {
    if (!ctx) return;
    @autoreleasepool {
        for (size_t i = 0; i < ctx->num_queues; i++) {
            if (ctx->queues[i].active) {
                commit_open_queue_locked(ctx, &ctx->queues[i], 0);
                if (ctx->queues[i].last_cmd_ref != NULL) {
                    id<MTLCommandBuffer> lc = (__bridge id<MTLCommandBuffer>)ctx->queues[i].last_cmd_ref;
                    [lc waitUntilCompleted];
                    release_cf_slot(&ctx->queues[i].last_cmd_ref);
                }
                release_cf_slot(&ctx->queues[i].cmd_queue_ref);
                ctx->queues[i].active = 0;
            }
        }
        for (size_t i = 0; i < ctx->num_signals; i++) {
            if (ctx->signals[i].active) {
                pthread_cond_destroy(&ctx->signals[i].cv);
                pthread_mutex_destroy(&ctx->signals[i].mu);
            }
        }
        for (size_t i = 0; i < ctx->num_psos; i++) release_cf_slot(&ctx->pso_refs[i]);
        for (size_t i = 0; i < ctx->num_libs; i++) release_cf_slot(&ctx->lib_refs[i]);
        for (size_t i = 0; i < ctx->num_bufs; i++) release_cf_slot(&ctx->bufs[i].buf_ref);
        free((void*)ctx->res_cache);
        free(ctx->bufs);
        free(ctx->lib_refs);
        free(ctx->pso_refs);
        free(ctx->queues);
        free(ctx->signals);
        release_cf_slot(&ctx->device_ref);
        pthread_mutex_destroy(&ctx->lock);
        free(ctx);
    }
}

int32_t hix2_metal_alloc_buffer(Hix2MetalContext* ctx, uint64_t bytes, Hix2MetalBuffer* out_buf) {
    if (!ctx || !out_buf) return -1;
    uint64_t alloc_bytes = bytes > 0 ? bytes : 64;
    @autoreleasepool {
        id<MTLDevice> dev = (__bridge id<MTLDevice>)ctx->device_ref;
        id<MTLBuffer> buf = [dev newBufferWithLength:(NSUInteger)alloc_bytes
                                            options:MTLResourceStorageModeShared];
        if (buf == nil) return -2;

        pthread_mutex_lock(&ctx->lock);
        size_t slot = ctx->num_bufs;
        for (size_t i = 0; i < ctx->num_bufs; i++) {
            if (ctx->bufs[i].buf_ref == NULL) {
                slot = i;
                break;
            }
        }
        if (slot == ctx->num_bufs) {
            if (ctx->num_bufs == ctx->cap_bufs) {
                size_t nc = ctx->cap_bufs ? ctx->cap_bufs * 2 : 32;
                Hix2MetalBufEntry* tmp = (Hix2MetalBufEntry*)realloc(ctx->bufs, nc * sizeof(Hix2MetalBufEntry));
                if (!tmp) {
                    pthread_mutex_unlock(&ctx->lock);
                    return -3;
                }
                memset(tmp + ctx->cap_bufs, 0, (nc - ctx->cap_bufs) * sizeof(Hix2MetalBufEntry));
                ctx->bufs = tmp;
                ctx->cap_bufs = nc;
            }
            ctx->num_bufs++;
        }
        ctx->bufs[slot].buf_ref = (void*)CFBridgingRetain(buf);
        ctx->bufs[slot].gpu_va = (uint64_t)buf.gpuAddress;
        ctx->bufs[slot].size = alloc_bytes;
        ctx->bufs[slot].host_ptr = buf.contents;

        for (size_t qi = 0; qi < ctx->num_queues; qi++) {
            if (ctx->queues[qi].active && ctx->queues[qi].open_enc_ref != NULL) {
                id<MTLComputeCommandEncoder> enc = (__bridge id<MTLComputeCommandEncoder>)ctx->queues[qi].open_enc_ref;
                [enc useResource:buf usage:(MTLResourceUsageRead | MTLResourceUsageWrite)];
            }
        }
        pthread_mutex_unlock(&ctx->lock);

        out_buf->gpu_va = (uint64_t)buf.gpuAddress;
        out_buf->size = alloc_bytes;
        out_buf->handle = (uint64_t)(slot + 1);
        out_buf->host_ptr = buf.contents;
        return 0;
    }
}

void hix2_metal_free_buffer(Hix2MetalContext* ctx, uint64_t handle) {
    if (!ctx || handle == 0) return;
    @autoreleasepool {
        pthread_mutex_lock(&ctx->lock);
        size_t idx = (size_t)(handle - 1);
        if (idx < ctx->num_bufs) {
            release_cf_slot(&ctx->bufs[idx].buf_ref);
            ctx->bufs[idx].gpu_va = 0;
            ctx->bufs[idx].size = 0;
            ctx->bufs[idx].host_ptr = NULL;
        }
        pthread_mutex_unlock(&ctx->lock);
    }
}

int32_t hix2_metal_load_library(Hix2MetalContext* ctx, const void* data, size_t len, uint64_t* out_mod_handle) {
    if (!ctx || !data || len == 0 || !out_mod_handle) return -1;
    @autoreleasepool {
        NSError* err = nil;
        id<MTLDevice> dev = (__bridge id<MTLDevice>)ctx->device_ref;
        dispatch_data_t ddata = dispatch_data_create(data, len, dispatch_get_global_queue(0, 0), DISPATCH_DATA_DESTRUCTOR_DEFAULT);
        id<MTLLibrary> lib = [dev newLibraryWithData:ddata error:&err];
        if (lib == nil) {
            NSLog(@"[hix2-metal] newLibraryWithData failed: %@", err);
            return -2;
        }
        pthread_mutex_lock(&ctx->lock);
        if (ctx->num_libs == ctx->cap_libs) {
            size_t nc = ctx->cap_libs ? ctx->cap_libs * 2 : 16;
            void** tmp = (void**)realloc(ctx->lib_refs, nc * sizeof(void*));
            if (!tmp) {
                pthread_mutex_unlock(&ctx->lock);
                return -3;
            }
            memset(tmp + ctx->cap_libs, 0, (nc - ctx->cap_libs) * sizeof(void*));
            ctx->lib_refs = tmp;
            ctx->cap_libs = nc;
        }
        size_t idx = ctx->num_libs++;
        ctx->lib_refs[idx] = (void*)CFBridgingRetain(lib);
        pthread_mutex_unlock(&ctx->lock);
        *out_mod_handle = (uint64_t)(idx + 1);
        return 0;
    }
}

int32_t hix2_metal_get_kernel(Hix2MetalContext* ctx, uint64_t mod_handle, const char* name, Hix2MetalKernelInfo* out_kern) {
    if (!ctx || mod_handle == 0 || !name || !out_kern) return -1;
    @autoreleasepool {
        pthread_mutex_lock(&ctx->lock);
        if (mod_handle > ctx->num_libs || ctx->lib_refs[mod_handle - 1] == NULL) {
            pthread_mutex_unlock(&ctx->lock);
            return -2;
        }
        id<MTLLibrary> lib = (__bridge id<MTLLibrary>)ctx->lib_refs[mod_handle - 1];
        id<MTLDevice> dev = (__bridge id<MTLDevice>)ctx->device_ref;
        pthread_mutex_unlock(&ctx->lock);

        NSString* fn_name = [NSString stringWithUTF8String:name];
        id<MTLFunction> fn = [lib newFunctionWithName:fn_name];
        if (fn == nil) return -3;

        NSError* err = nil;
        id<MTLComputePipelineState> pso = [dev newComputePipelineStateWithFunction:fn error:&err];
        if (pso == nil) {
            NSLog(@"[hix2-metal] PSO failed for %s: %@", name, err);
            return -4;
        }

        pthread_mutex_lock(&ctx->lock);
        if (ctx->num_psos == ctx->cap_psos) {
            size_t nc = ctx->cap_psos ? ctx->cap_psos * 2 : 64;
            void** tmp = (void**)realloc(ctx->pso_refs, nc * sizeof(void*));
            if (!tmp) {
                pthread_mutex_unlock(&ctx->lock);
                return -5;
            }
            memset(tmp + ctx->cap_psos, 0, (nc - ctx->cap_psos) * sizeof(void*));
            ctx->pso_refs = tmp;
            ctx->cap_psos = nc;
        }
        size_t idx = ctx->num_psos++;
        ctx->pso_refs[idx] = (void*)CFBridgingRetain(pso);
        pthread_mutex_unlock(&ctx->lock);

        out_kern->handle = (uint64_t)(idx + 1);
        out_kern->max_tg_threads = (uint32_t)pso.maxTotalThreadsPerThreadgroup;
        out_kern->simd_width = (uint32_t)pso.threadExecutionWidth;
        return 0;
    }
}

int32_t hix2_metal_create_queue(Hix2MetalContext* ctx, uint32_t priority, uint64_t* out_q_handle) {
    (void)priority;
    if (!ctx || !out_q_handle) return -1;
    @autoreleasepool {
        id<MTLDevice> dev = (__bridge id<MTLDevice>)ctx->device_ref;
        id<MTLCommandQueue> cq = [dev newCommandQueueWithMaxCommandBufferCount:128];
        if (cq == nil) return -2;
        pthread_mutex_lock(&ctx->lock);
        size_t slot = ctx->num_queues;
        for (size_t i = 0; i < ctx->num_queues; i++) {
            if (!ctx->queues[i].active) {
                slot = i;
                break;
            }
        }
        if (slot == ctx->num_queues) {
            if (ctx->num_queues == ctx->cap_queues) {
                size_t nc = ctx->cap_queues ? ctx->cap_queues * 2 : 8;
                Hix2MetalQueueObj* tmp = (Hix2MetalQueueObj*)realloc(ctx->queues, nc * sizeof(Hix2MetalQueueObj));
                if (!tmp) {
                    pthread_mutex_unlock(&ctx->lock);
                    return -3;
                }
                memset(tmp + ctx->cap_queues, 0, (nc - ctx->cap_queues) * sizeof(Hix2MetalQueueObj));
                ctx->queues = tmp;
                ctx->cap_queues = nc;
            }
            ctx->num_queues++;
        }
        memset(&ctx->queues[slot], 0, sizeof(Hix2MetalQueueObj));
        ctx->queues[slot].cmd_queue_ref = (void*)CFBridgingRetain(cq);
        ctx->queues[slot].active = 1;
        pthread_mutex_unlock(&ctx->lock);
        *out_q_handle = (uint64_t)(slot + 1);
        return 0;
    }
}

void hix2_metal_destroy_queue(Hix2MetalContext* ctx, uint64_t q_handle) {
    if (!ctx || q_handle == 0) return;
    @autoreleasepool {
        pthread_mutex_lock(&ctx->lock);
        size_t idx = (size_t)(q_handle - 1);
        if (idx < ctx->num_queues && ctx->queues[idx].active) {
            commit_open_queue_locked(ctx, &ctx->queues[idx], 0);
            void* wait_ref = ctx->queues[idx].last_cmd_ref;
            ctx->queues[idx].last_cmd_ref = NULL;
            release_cf_slot(&ctx->queues[idx].cmd_queue_ref);
            ctx->queues[idx].active = 0;
            pthread_mutex_unlock(&ctx->lock);
            if (wait_ref != NULL) {
                id<MTLCommandBuffer> lc = CFBridgingRelease(wait_ref);
                [lc waitUntilCompleted];
            }
            return;
        }
        pthread_mutex_unlock(&ctx->lock);
    }
}

int32_t hix2_metal_alloc_signal(Hix2MetalContext* ctx, uint64_t* out_sig_handle) {
    if (!ctx || !out_sig_handle) return -1;
    pthread_mutex_lock(&ctx->lock);
    size_t slot = ctx->num_signals;
    for (size_t i = 0; i < ctx->num_signals; i++) {
        if (!ctx->signals[i].active) {
            slot = i;
            break;
        }
    }
    if (slot == ctx->num_signals) {
        if (ctx->num_signals == ctx->cap_signals) {
            size_t nc = ctx->cap_signals ? ctx->cap_signals * 2 : 32;
            Hix2MetalSignalObj* tmp = (Hix2MetalSignalObj*)realloc(ctx->signals, nc * sizeof(Hix2MetalSignalObj));
            if (!tmp) {
                pthread_mutex_unlock(&ctx->lock);
                return -2;
            }
            memset(tmp + ctx->cap_signals, 0, (nc - ctx->cap_signals) * sizeof(Hix2MetalSignalObj));
            ctx->signals = tmp;
            ctx->cap_signals = nc;
        }
        ctx->num_signals++;
    }
    pthread_mutex_init(&ctx->signals[slot].mu, NULL);
    pthread_cond_init(&ctx->signals[slot].cv, NULL);
    atomic_store(&ctx->signals[slot].pending, 0);
    ctx->signals[slot].active = 1;
    pthread_mutex_unlock(&ctx->lock);
    *out_sig_handle = (uint64_t)(slot + 1);
    return 0;
}

void hix2_metal_free_signal(Hix2MetalContext* ctx, uint64_t sig_handle) {
    if (!ctx || sig_handle == 0) return;
    pthread_mutex_lock(&ctx->lock);
    size_t idx = (size_t)(sig_handle - 1);
    if (idx < ctx->num_signals && ctx->signals[idx].active) {
        ctx->signals[idx].active = 0;
        pthread_cond_destroy(&ctx->signals[idx].cv);
        pthread_mutex_destroy(&ctx->signals[idx].mu);
    }
    pthread_mutex_unlock(&ctx->lock);
}

int32_t hix2_metal_poll_signal(Hix2MetalContext* ctx, uint64_t sig_handle) {
    if (!ctx || sig_handle == 0 || sig_handle > ctx->num_signals) return 1;
    Hix2MetalSignalObj* s = &ctx->signals[sig_handle - 1];
    if (!s->active) return 1;
    return atomic_load_explicit(&s->pending, memory_order_acquire) == 0 ? 1 : 0;
}

int32_t hix2_metal_wait_signal(Hix2MetalContext* ctx, uint64_t q_handle, uint64_t sig_handle, uint64_t timeout_ns) {
    (void)timeout_ns;
    if (!ctx) return -1;
    @autoreleasepool {
        pthread_mutex_lock(&ctx->lock);
        if (q_handle > 0 && q_handle <= ctx->num_queues && ctx->queues[q_handle - 1].active) {
            Hix2MetalQueueObj* q = &ctx->queues[q_handle - 1];
            if (q->open_cmd_ref != NULL) {
                commit_open_queue_locked(ctx, q, 0);
            }
            if (sig_handle == 0) {
                id<MTLCommandBuffer> wait_cmd = q->last_cmd_ref ? (__bridge id<MTLCommandBuffer>)q->last_cmd_ref : nil;
                pthread_mutex_unlock(&ctx->lock);
                if (wait_cmd != nil) {
                    [wait_cmd waitUntilCompleted];
                    if (wait_cmd.status == MTLCommandBufferStatusError) {
                        NSLog(@"[hix2-metal] command buffer error: %@", wait_cmd.error);
                        return -2;
                    }
                }
                return 0;
            }
        }
        pthread_mutex_unlock(&ctx->lock);

        if (sig_handle > 0 && sig_handle <= ctx->num_signals) {
            Hix2MetalSignalObj* s = &ctx->signals[sig_handle - 1];
            if (!s->active) return 0;
            pthread_mutex_lock(&s->mu);
            while (atomic_load_explicit(&s->pending, memory_order_acquire) != 0) {
                pthread_cond_wait(&s->cv, &s->mu);
            }
            pthread_mutex_unlock(&s->mu);
        }
        return 0;
    }
}

int32_t hix2_metal_submit_kernel(
    Hix2MetalContext* ctx,
    uint64_t q_handle,
    uint64_t kern_handle,
    const uint32_t grid[3],
    const uint32_t block[3],
    uint32_t lds_bytes,
    const void* kernargs,
    size_t kernarg_len,
    uint64_t sig_handle
) {
    if (!ctx || q_handle == 0 || kern_handle == 0) return -1;
    if (grid[0] == 0 || grid[1] == 0 || grid[2] == 0) {
        if (sig_handle != 0) return hix2_metal_flush_queue(ctx, q_handle, sig_handle);
        return 0;
    }
    @autoreleasepool {
        pthread_mutex_lock(&ctx->lock);
        if (q_handle > ctx->num_queues || kern_handle > ctx->num_psos) {
            pthread_mutex_unlock(&ctx->lock);
            return -2;
        }
        Hix2MetalQueueObj* q = &ctx->queues[q_handle - 1];
        void* pso_ref = ctx->pso_refs[kern_handle - 1];
        if (!q->active || pso_ref == NULL) {
            pthread_mutex_unlock(&ctx->lock);
            return -2;
        }
        if (ensure_open_encoder_locked(ctx, q) != 0) {
            pthread_mutex_unlock(&ctx->lock);
            return -3;
        }
        id<MTLComputeCommandEncoder> enc = (__bridge id<MTLComputeCommandEncoder>)q->open_enc_ref;
        if (q->bound_pso_ref != pso_ref) {
            id<MTLComputePipelineState> pso = (__bridge id<MTLComputePipelineState>)pso_ref;
            [enc setComputePipelineState:pso];
            q->bound_pso_ref = pso_ref;
        }
        if (kernargs && kernarg_len > 0) {
            [enc setBytes:kernargs length:(NSUInteger)kernarg_len atIndex:0];
        }
        if (lds_bytes > 0) {
            [enc setThreadgroupMemoryLength:(NSUInteger)lds_bytes atIndex:0];
        }
        [enc dispatchThreadgroups:MTLSizeMake(grid[0], grid[1], grid[2])
            threadsPerThreadgroup:MTLSizeMake(block[0], block[1], block[2])];
        int rc = 0;
        if (sig_handle != 0) {
            rc = commit_open_queue_locked(ctx, q, sig_handle);
        }
        pthread_mutex_unlock(&ctx->lock);
        return rc;
    }
}

int32_t hix2_metal_submit_copy(
    Hix2MetalContext* ctx,
    uint64_t q_handle,
    uint64_t dst_va,
    uint64_t src_va,
    uint64_t nbytes,
    uint64_t sig_handle
) {
    if (!ctx || q_handle == 0) return -1;
    if (nbytes == 0) {
        if (sig_handle != 0) return hix2_metal_flush_queue(ctx, q_handle, sig_handle);
        return 0;
    }
    @autoreleasepool {
        pthread_mutex_lock(&ctx->lock);
        if (q_handle > ctx->num_queues || !ctx->queues[q_handle - 1].active) {
            pthread_mutex_unlock(&ctx->lock);
            return -2;
        }
        Hix2MetalQueueObj* q = &ctx->queues[q_handle - 1];
        id<MTLBuffer> dst_buf = nil;
        id<MTLBuffer> src_buf = nil;
        NSUInteger dst_off = 0, src_off = 0;
        if (resolve_mtl_buf(ctx, dst_va, nbytes, &dst_buf, &dst_off) != 0 ||
            resolve_mtl_buf(ctx, src_va, nbytes, &src_buf, &src_off) != 0) {
            void* dst_p = NULL;
            void* src_p = NULL;
            if (resolve_host_ptr(ctx, dst_va, nbytes, &dst_p) != 0 ||
                resolve_host_ptr(ctx, src_va, nbytes, &src_p) != 0) {
                pthread_mutex_unlock(&ctx->lock);
                return -3;
            }
            commit_open_queue_locked(ctx, q, 0);
            id<MTLCommandBuffer> wait_cmd = q->last_cmd_ref ? (__bridge id<MTLCommandBuffer>)q->last_cmd_ref : nil;
            pthread_mutex_unlock(&ctx->lock);
            if (wait_cmd != nil) [wait_cmd waitUntilCompleted];
            memcpy(dst_p, src_p, (size_t)nbytes);
            if (sig_handle != 0) return hix2_metal_flush_queue(ctx, q_handle, sig_handle);
            return 0;
        }

        if (q->open_enc_ref != NULL) {
            id<MTLComputeCommandEncoder> enc = (__bridge id<MTLComputeCommandEncoder>)q->open_enc_ref;
            [enc endEncoding];
            release_cf_slot(&q->open_enc_ref);
            q->bound_pso_ref = NULL;
        }
        if (q->open_cmd_ref == NULL) {
            id<MTLCommandQueue> cq = (__bridge id<MTLCommandQueue>)q->cmd_queue_ref;
            id<MTLCommandBuffer> cmd = [cq commandBuffer];
            if (cmd == nil) {
                pthread_mutex_unlock(&ctx->lock);
                return -4;
            }
            q->open_cmd_ref = (void*)CFBridgingRetain(cmd);
        }
        id<MTLCommandBuffer> cmd = (__bridge id<MTLCommandBuffer>)q->open_cmd_ref;
        id<MTLBlitCommandEncoder> blit = [cmd blitCommandEncoder];
        if (blit == nil) {
            pthread_mutex_unlock(&ctx->lock);
            return -4;
        }
        [blit copyFromBuffer:src_buf
                sourceOffset:src_off
                    toBuffer:dst_buf
           destinationOffset:dst_off
                        size:(NSUInteger)nbytes];
        [blit endEncoding];
        int rc = 0;
        if (sig_handle != 0) {
            rc = commit_open_queue_locked(ctx, q, sig_handle);
        }
        pthread_mutex_unlock(&ctx->lock);
        return rc;
    }
}

int32_t hix2_metal_flush_queue(Hix2MetalContext* ctx, uint64_t q_handle, uint64_t sig_handle) {
    if (!ctx || q_handle == 0) return -1;
    @autoreleasepool {
        pthread_mutex_lock(&ctx->lock);
        if (q_handle > ctx->num_queues || !ctx->queues[q_handle - 1].active) {
            pthread_mutex_unlock(&ctx->lock);
            return -2;
        }
        int rc = commit_open_queue_locked(ctx, &ctx->queues[q_handle - 1], sig_handle);
        pthread_mutex_unlock(&ctx->lock);
        return rc;
    }
}

int32_t hix2_metal_sync_all(Hix2MetalContext* ctx, uint64_t q_handle) {
    return hix2_metal_wait_signal(ctx, q_handle, 0, 0);
}

int32_t hix2_metal_replay_ops(
    Hix2MetalContext* ctx,
    uint64_t q_handle,
    const uint8_t* kernarg_base,
    const Hix2MetalReplayOp* ops,
    size_t num_ops,
    uint64_t sig_handle
) {
    if (!ctx || q_handle == 0) return -1;
    if (num_ops == 0) {
        return hix2_metal_flush_queue(ctx, q_handle, sig_handle);
    }
    @autoreleasepool {
        pthread_mutex_lock(&ctx->lock);
        if (q_handle > ctx->num_queues || !ctx->queues[q_handle - 1].active) {
            pthread_mutex_unlock(&ctx->lock);
            return -2;
        }
        Hix2MetalQueueObj* q = &ctx->queues[q_handle - 1];
        if (ensure_open_encoder_locked(ctx, q) != 0) {
            pthread_mutex_unlock(&ctx->lock);
            return -3;
        }

        for (size_t i = 0; i < num_ops; i++) {
            const Hix2MetalReplayOp* op = &ops[i];
            if (op->kind == 0) {
                if (op->grid[0] == 0 || op->grid[1] == 0 || op->grid[2] == 0) continue;
                if (op->kernel_handle == 0 || op->kernel_handle > ctx->num_psos) {
                    pthread_mutex_unlock(&ctx->lock);
                    return -4;
                }
                void* pso_ref = ctx->pso_refs[op->kernel_handle - 1];
                id<MTLComputeCommandEncoder> enc = (__bridge id<MTLComputeCommandEncoder>)q->open_enc_ref;
                if (q->bound_pso_ref != pso_ref) {
                    id<MTLComputePipelineState> pso = (__bridge id<MTLComputePipelineState>)pso_ref;
                    [enc setComputePipelineState:pso];
                    q->bound_pso_ref = pso_ref;
                }
                if (op->ka_len > 0) {
                    [enc setBytes:(kernarg_base + op->ka_off)
                           length:(NSUInteger)op->ka_len
                          atIndex:0];
                }
                if (op->lds_bytes > 0) {
                    [enc setThreadgroupMemoryLength:(NSUInteger)op->lds_bytes atIndex:0];
                }
                [enc dispatchThreadgroups:MTLSizeMake(op->grid[0], op->grid[1], op->grid[2])
                    threadsPerThreadgroup:MTLSizeMake(op->block[0], op->block[1], op->block[2])];
            } else if (op->kind == 1 && op->copy_bytes > 0) {
                id<MTLBuffer> dst_buf = nil;
                id<MTLBuffer> src_buf = nil;
                NSUInteger dst_off = 0, src_off = 0;
                if (resolve_mtl_buf(ctx, op->dst_va, op->copy_bytes, &dst_buf, &dst_off) != 0 ||
                    resolve_mtl_buf(ctx, op->src_va, op->copy_bytes, &src_buf, &src_off) != 0) {
                    pthread_mutex_unlock(&ctx->lock);
                    return -5;
                }
                id<MTLComputeCommandEncoder> enc = (__bridge id<MTLComputeCommandEncoder>)q->open_enc_ref;
                [enc endEncoding];
                release_cf_slot(&q->open_enc_ref);
                q->bound_pso_ref = NULL;

                id<MTLCommandBuffer> cmd = (__bridge id<MTLCommandBuffer>)q->open_cmd_ref;
                id<MTLBlitCommandEncoder> blit = [cmd blitCommandEncoder];
                if (blit == nil) {
                    pthread_mutex_unlock(&ctx->lock);
                    return -6;
                }
                [blit copyFromBuffer:src_buf
                        sourceOffset:src_off
                            toBuffer:dst_buf
                   destinationOffset:dst_off
                                size:(NSUInteger)op->copy_bytes];
                [blit endEncoding];
                id<MTLComputeCommandEncoder> next_enc = [cmd computeCommandEncoder];
                if (next_enc == nil) {
                    pthread_mutex_unlock(&ctx->lock);
                    return -6;
                }
                q->open_enc_ref = (void*)CFBridgingRetain(next_enc);
                mark_all_buffers_resident(ctx, next_enc);
            }
        }

        int rc = commit_open_queue_locked(ctx, q, sig_handle);
        pthread_mutex_unlock(&ctx->lock);
        return rc;
    }
}
