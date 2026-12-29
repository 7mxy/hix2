#import <Foundation/Foundation.h>
#import <IOKit/IOKitLib.h>
#import <Metal/Metal.h>
#include "metal_bridge.h"

#include <dispatch/dispatch.h>
#include <errno.h>
#include <pthread.h>
#include <stdatomic.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

typedef struct Hix2MetalSignalObj {
    atomic_int pending;
    atomic_int err;
    pthread_mutex_t mu;
    pthread_cond_t cv;
    uint32_t active;
} Hix2MetalSignalObj;

typedef struct Hix2MetalQueueObj {
    void* cmd_queue_ref;    // retained id<MTLCommandQueue>
    void* open_cmd_ref;     // retained id<MTLCommandBuffer>
    void* open_enc_ref;     // retained id<MTLComputeCommandEncoder>
    void* bound_pso_ref;    // unretained borrow matching active pso
    void* last_cmd_ref;     // retained id<MTLCommandBuffer>
    void* pending_refs_ref; // retained NSMutableArray* held until open_cmd completes
    void* mtl4_queue_ref;   // retained id<MTL4CommandQueue>
    void* mtl4_alloc_ref;   // retained id<MTL4CommandAllocator>
    void* mtl4_cb_ref;      // retained id<MTL4CommandBuffer>
    void* mtl4_arg_tbl_ref; // retained id<MTL4ArgumentTable>
    void* mtl4_ev_ref;      // retained id<MTLSharedEvent>
    uint64_t mtl4_ev_val;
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
    uint32_t has_metal4;
    void* res_set_ref;     // retained id<MTLResidencySet>
    uint32_t res_set_dirty;
    void* ev_listener_ref; // retained MTLSharedEventListener*
    dispatch_queue_t ev_queue;
    dispatch_group_t ev_group;
    Hix2MetalBufEntry* bufs;
    size_t num_bufs;
    size_t cap_bufs;
    __unsafe_unretained id<MTLResource>* res_cache;
    size_t cap_res;

    void** lib_refs; // retained id<MTLLibrary>
    size_t num_libs;
    size_t cap_libs;

    void** pso_refs; // retained id<MTLComputePipelineState>
    char** pso_names;
    size_t num_psos;
    size_t cap_psos;

    Hix2MetalQueueObj* queues;
    size_t num_queues;
    size_t cap_queues;

    Hix2MetalSignalObj** signals;
    size_t num_signals;
    size_t cap_signals;
    pthread_mutex_t lock;
};

static uint32_t infer_cores_from_name(const char* name) {
    if (strstr(name, "M5 Ultra")) return 64;
    if (strstr(name, "M5 Max")) return 40;
    if (strstr(name, "M5 Pro")) return 20;
    if (strstr(name, "M5")) return 10;
    if (strstr(name, "M4 Max")) return 40;
    if (strstr(name, "M4 Pro")) return 20;
    if (strstr(name, "M4")) return 10;
    if (strstr(name, "M3 Max")) return 40;
    if (strstr(name, "M3 Pro")) return 18;
    if (strstr(name, "M2 Max")) return 38;
    if (strstr(name, "M2 Pro")) return 19;
    if (strstr(name, "M1 Max")) return 32;
    if (strstr(name, "M1 Pro")) return 16;
    return 16;
}

static void query_iokit_agx_info(uint32_t* out_cores, char* out_plugin, size_t plugin_cap) {
    *out_cores = 0;
    if (out_plugin && plugin_cap > 0) out_plugin[0] = '\0';
    io_iterator_t iter = IO_OBJECT_NULL;
    CFMutableDictionaryRef match = IOServiceMatching("AGXAccelerator");
    if (!match) return;
    if (IOServiceGetMatchingServices(kIOMainPortDefault, match, &iter) != KERN_SUCCESS) return;
    io_service_t svc = IO_OBJECT_NULL;
    while ((svc = IOIteratorNext(iter)) != IO_OBJECT_NULL) {
        CFTypeRef core_ref = IORegistryEntryCreateCFProperty(svc, CFSTR("gpu-core-count"), kCFAllocatorDefault, 0);
        if (core_ref) {
            if (CFGetTypeID(core_ref) == CFNumberGetTypeID()) {
                int32_t c = 0;
                if (CFNumberGetValue((CFNumberRef)core_ref, kCFNumberSInt32Type, &c) && c > 0) {
                    *out_cores = (uint32_t)c;
                }
            }
            CFRelease(core_ref);
        }
        CFTypeRef plug_ref = IORegistryEntryCreateCFProperty(svc, CFSTR("MetalPluginName"), kCFAllocatorDefault, 0);
        if (plug_ref) {
            if (CFGetTypeID(plug_ref) == CFStringGetTypeID() && out_plugin && plugin_cap > 0) {
                CFStringGetCString((CFStringRef)plug_ref, out_plugin, (CFIndex)plugin_cap, kCFStringEncodingUTF8);
            }
            CFRelease(plug_ref);
        }
        IOObjectRelease(svc);
        if (*out_cores > 0) break;
    }
    IOObjectRelease(iter);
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

static int resolve_host_gpu_va(Hix2MetalContext* ctx, const uint8_t* ptr, uint64_t* out_va) {
    if (!ptr) return -1;
    uintptr_t p = (uintptr_t)ptr;
    for (size_t i = 0; i < ctx->num_bufs; i++) {
        if (ctx->bufs[i].buf_ref == NULL || ctx->bufs[i].host_ptr == NULL) continue;
        uintptr_t base = (uintptr_t)ctx->bufs[i].host_ptr;
        uint64_t sz = ctx->bufs[i].size;
        if (p >= base && (uint64_t)(p - base) < sz) {
            *out_va = ctx->bufs[i].gpu_va + (uint64_t)(p - base);
            return 0;
        }
    }
    return -1;
}

static void wait_mtl4_idle_locked(Hix2MetalQueueObj* q) {
    if (!q || q->mtl4_ev_ref == NULL || q->mtl4_ev_val == 0) return;
    id<MTLSharedEvent> ev = (__bridge id<MTLSharedEvent>)q->mtl4_ev_ref;
    uint64_t target = q->mtl4_ev_val;
    uint32_t spins = 0;
    while (ev.signaledValue < target) {
#if defined(__aarch64__) || defined(__arm64__)
        __builtin_arm_yield();
#endif
        if (++spins > 4096) {
            struct timespec sl = { .tv_sec = 0, .tv_nsec = 10000 };
            nanosleep(&sl, NULL);
        }
    }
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

static void attach_signal_handler_with_prev(Hix2MetalContext* ctx, id<MTLCommandBuffer> cmd, id<MTLCommandBuffer> prev_cmd, uint64_t sig_handle) {
    if (sig_handle == 0 || sig_handle > ctx->num_signals) return;
    Hix2MetalSignalObj* s = ctx->signals[sig_handle - 1];
    if (!s || !s->active) return;
    atomic_store_explicit(&s->err, 0, memory_order_release);
    atomic_store_explicit(&s->pending, 1, memory_order_release);
    [cmd addCompletedHandler:^(id<MTLCommandBuffer> _Nonnull completed) {
        if (completed.status == MTLCommandBufferStatusError ||
            (prev_cmd != nil && prev_cmd.status == MTLCommandBufferStatusError)) {
            atomic_store_explicit(&s->err, 1, memory_order_release);
        }
        pthread_mutex_lock(&s->mu);
        atomic_store_explicit(&s->pending, 0, memory_order_release);
        pthread_cond_broadcast(&s->cv);
        pthread_mutex_unlock(&s->mu);
    }];
}

static void attach_signal_handler(Hix2MetalContext* ctx, id<MTLCommandBuffer> cmd, uint64_t sig_handle) {
    attach_signal_handler_with_prev(ctx, cmd, nil, sig_handle);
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
        if (q->pending_refs_ref != NULL) {
            NSArray* keep = CFBridgingRelease(q->pending_refs_ref);
            q->pending_refs_ref = NULL;
            [cmd addCompletedHandler:^(id<MTLCommandBuffer> _Nonnull completed) {
                (void)completed;
                (void)keep;
            }];
        }
        attach_signal_handler(ctx, cmd, sig_handle);
        [cmd commit];
        release_cf_slot(&q->last_cmd_ref);
        q->last_cmd_ref = q->open_cmd_ref;
        q->open_cmd_ref = NULL;
        return 0;
    }
    if (sig_handle != 0) {
        id<MTLCommandBuffer> last_cmd = q->last_cmd_ref ? (__bridge id<MTLCommandBuffer>)q->last_cmd_ref : nil;
        if (last_cmd != nil && last_cmd.status == MTLCommandBufferStatusError) {
            if (sig_handle <= ctx->num_signals && ctx->signals[sig_handle - 1]) {
                Hix2MetalSignalObj* s = ctx->signals[sig_handle - 1];
                atomic_store_explicit(&s->err, 1, memory_order_release);
                atomic_store_explicit(&s->pending, 0, memory_order_release);
            }
            return -2;
        }
        if (last_cmd != nil && last_cmd.status < MTLCommandBufferStatusCompleted) {
            id<MTLCommandQueue> cq = (__bridge id<MTLCommandQueue>)q->cmd_queue_ref;
            id<MTLCommandBuffer> marker = [cq commandBuffer];
            if (!marker) return -1;
            attach_signal_handler_with_prev(ctx, marker, last_cmd, sig_handle);
            [marker commit];
            release_cf_slot(&q->last_cmd_ref);
            q->last_cmd_ref = (void*)CFBridgingRetain(marker);
        } else if (q->mtl4_ev_ref != NULL && q->mtl4_ev_val > 0 &&
                   ((__bridge id<MTLSharedEvent>)q->mtl4_ev_ref).signaledValue < q->mtl4_ev_val) {
            Hix2MetalSignalObj* s = (sig_handle <= ctx->num_signals) ? ctx->signals[sig_handle - 1] : NULL;
            if (s && s->active) {
                id<MTLSharedEvent> ev4 = (__bridge id<MTLSharedEvent>)q->mtl4_ev_ref;
                uint64_t target = q->mtl4_ev_val;
                if (ctx->ev_listener_ref != NULL) {
                    pthread_mutex_lock(&s->mu);
                    atomic_store_explicit(&s->err, 0, memory_order_release);
                    atomic_store_explicit(&s->pending, 1, memory_order_release);
                    pthread_mutex_unlock(&s->mu);
                    MTLSharedEventListener* listener = (__bridge MTLSharedEventListener*)ctx->ev_listener_ref;
                    dispatch_group_t ev_grp = ctx->ev_group;
                    if (ev_grp != nil) dispatch_group_enter(ev_grp);
                    [ev4 notifyListener:listener atValue:target block:^(id<MTLSharedEvent> _Nonnull e, uint64_t v) {
                        (void)e; (void)v;
                        pthread_mutex_lock(&s->mu);
                        atomic_store_explicit(&s->pending, 0, memory_order_release);
                        pthread_cond_broadcast(&s->cv);
                        pthread_mutex_unlock(&s->mu);
                        if (ev_grp != nil) dispatch_group_leave(ev_grp);
                    }];
                } else {
                    wait_mtl4_idle_locked(q);
                    pthread_mutex_lock(&s->mu);
                    atomic_store_explicit(&s->err, 0, memory_order_release);
                    atomic_store_explicit(&s->pending, 0, memory_order_release);
                    pthread_cond_broadcast(&s->cv);
                    pthread_mutex_unlock(&s->mu);
                }
            }
        } else if (sig_handle <= ctx->num_signals) {
            Hix2MetalSignalObj* s = ctx->signals[sig_handle - 1];
            if (s) {
                atomic_store_explicit(&s->err, 0, memory_order_release);
                atomic_store_explicit(&s->pending, 0, memory_order_release);
            }
        }
    }
    return 0;
}

static int ensure_open_encoder_mode_locked(Hix2MetalContext* ctx, Hix2MetalQueueObj* q, int concurrent) {
    wait_mtl4_idle_locked(q);
    if (q->open_cmd_ref == NULL) {
        id<MTLCommandQueue> cq = (__bridge id<MTLCommandQueue>)q->cmd_queue_ref;
        id<MTLCommandBuffer> cmd = [cq commandBuffer];
        if (cmd == nil) return -1;
        q->open_cmd_ref = (void*)CFBridgingRetain(cmd);
    }
    if (q->open_enc_ref == NULL) {
        id<MTLCommandBuffer> cmd = (__bridge id<MTLCommandBuffer>)q->open_cmd_ref;
        id<MTLComputeCommandEncoder> enc = concurrent
            ? [cmd computeCommandEncoderWithDispatchType:MTLDispatchTypeConcurrent]
            : [cmd computeCommandEncoder];
        if (enc == nil) return -1;
        q->open_enc_ref = (void*)CFBridgingRetain(enc);
        q->bound_pso_ref = NULL;
        mark_all_buffers_resident(ctx, enc);
    }
    return 0;
}

static int ensure_open_encoder_locked(Hix2MetalContext* ctx, Hix2MetalQueueObj* q) {
    return ensure_open_encoder_mode_locked(ctx, q, 0);
}

Hix2MetalContext* hix2_metal_create(Hix2MetalDeviceInfo* out_info) {
    @autoreleasepool {
        id<MTLDevice> dev = MTLCreateSystemDefaultDevice();
        if (dev == nil) return NULL;
        Hix2MetalContext* ctx = (Hix2MetalContext*)calloc(1, sizeof(Hix2MetalContext));
        if (!ctx) return NULL;
        ctx->device_ref = (void*)CFBridgingRetain(dev);
        pthread_mutex_init(&ctx->lock, NULL);

        uint32_t m4 = [dev supportsFamily:(MTLGPUFamily)5002] ? 1u : 0u;
        if (m4 && [dev respondsToSelector:@selector(newMTL4CommandQueue)]) {
            if (@available(macOS 26.0, *)) {
                NSError* rerr = nil;
                MTLResidencySetDescriptor* rsd = [[MTLResidencySetDescriptor alloc] init];
                rsd.initialCapacity = 64;
                id<MTLResidencySet> rs = [dev newResidencySetWithDescriptor:rsd error:&rerr];
                if (rs != nil) {
                    ctx->res_set_ref = (void*)CFBridgingRetain(rs);
                    ctx->res_set_dirty = 0;
                    ctx->ev_queue = dispatch_queue_create("hix2.metal4.ev", DISPATCH_QUEUE_SERIAL);
                    ctx->ev_group = dispatch_group_create();
                    MTLSharedEventListener* listener = [[MTLSharedEventListener alloc] initWithDispatchQueue:ctx->ev_queue];
                    ctx->ev_listener_ref = (void*)CFBridgingRetain(listener);
                    ctx->has_metal4 = 1u;
                }
            }
        }

        if (out_info) {
            memset(out_info, 0, sizeof(*out_info));
            const char* cname = dev.name ? dev.name.UTF8String : "Apple GPU";
            snprintf(out_info->name, sizeof(out_info->name), "%s", cname);
            uint32_t iokit_cores = 0;
            char plugin_name[64];
            query_iokit_agx_info(&iokit_cores, plugin_name, sizeof(plugin_name));
            if (plugin_name[0] != '\0') {
                snprintf(out_info->arch_name, sizeof(out_info->arch_name), "%s", plugin_name);
            } else if ([dev respondsToSelector:@selector(architecture)] && dev.architecture && dev.architecture.name) {
                snprintf(out_info->arch_name, sizeof(out_info->arch_name), "%s", dev.architecture.name.UTF8String);
            }
            out_info->recommended_working_set_bytes = (uint64_t)dev.recommendedMaxWorkingSetSize;
            out_info->physical_memory_bytes = (uint64_t)[NSProcessInfo processInfo].physicalMemory;
            out_info->max_buffer_length = (uint64_t)dev.maxBufferLength;
            out_info->max_tg_memory_bytes = (uint32_t)dev.maxThreadgroupMemoryLength;
            MTLSize max_t = dev.maxThreadsPerThreadgroup;
            out_info->max_tg_threads = (uint32_t)max_t.width;
            out_info->gpu_cores = iokit_cores > 0 ? iokit_cores : infer_cores_from_name(cname);
            out_info->has_unified_memory = dev.hasUnifiedMemory ? 1u : 0u;
            out_info->has_apple9 = [dev supportsFamily:(MTLGPUFamily)1009] ? 1u : 0u;
            out_info->has_apple10 = [dev supportsFamily:(MTLGPUFamily)1010] ? 1u : 0u;
            out_info->has_metal4 = [dev supportsFamily:(MTLGPUFamily)5002] ? 1u : 0u;
            if (out_info->has_apple10 == 0 && (strstr(cname, "M5") != NULL || strstr(out_info->arch_name, "G17") != NULL)) {
                out_info->has_apple10 = 1u;
            }
            out_info->has_nax = (out_info->has_metal4 != 0 && out_info->has_apple10 != 0) ? 1u : 0u;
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
                wait_mtl4_idle_locked(&ctx->queues[i]);
                release_cf_slot(&ctx->queues[i].mtl4_arg_tbl_ref);
                release_cf_slot(&ctx->queues[i].mtl4_cb_ref);
                release_cf_slot(&ctx->queues[i].mtl4_alloc_ref);
                release_cf_slot(&ctx->queues[i].mtl4_ev_ref);
                release_cf_slot(&ctx->queues[i].mtl4_queue_ref);
                release_cf_slot(&ctx->queues[i].cmd_queue_ref);
                ctx->queues[i].active = 0;
            }
        }
        if (ctx->ev_group != nil) {
            dispatch_group_wait(ctx->ev_group, DISPATCH_TIME_FOREVER);
            ctx->ev_group = nil;
        }
        release_cf_slot(&ctx->res_set_ref);
        release_cf_slot(&ctx->ev_listener_ref);
        ctx->ev_queue = nil;
        for (size_t i = 0; i < ctx->num_signals; i++) {
            Hix2MetalSignalObj* s = ctx->signals[i];
            if (s) {
                pthread_cond_destroy(&s->cv);
                pthread_mutex_destroy(&s->mu);
                free(s);
            }
        }
        for (size_t i = 0; i < ctx->num_psos; i++) {
            release_cf_slot(&ctx->pso_refs[i]);
            free(ctx->pso_names ? ctx->pso_names[i] : NULL);
        }
        for (size_t i = 0; i < ctx->num_libs; i++) release_cf_slot(&ctx->lib_refs[i]);
        for (size_t i = 0; i < ctx->num_bufs; i++) release_cf_slot(&ctx->bufs[i].buf_ref);
        free((void*)ctx->res_cache);
        free(ctx->bufs);
        free(ctx->lib_refs);
        free(ctx->pso_refs);
        free(ctx->pso_names);
        free(ctx->queues);
        free(ctx->signals);
        release_cf_slot(&ctx->device_ref);
        pthread_mutex_destroy(&ctx->lock);
        free(ctx);
    }
}

void* hix2_metal_get_device(Hix2MetalContext* ctx) {
    if (!ctx) return NULL;
    return ctx->device_ref;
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

        if (ctx->has_metal4 && ctx->res_set_ref != NULL) {
            if (@available(macOS 26.0, *)) {
                id<MTLResidencySet> rs = (__bridge id<MTLResidencySet>)ctx->res_set_ref;
                [rs addAllocation:buf];
                ctx->res_set_dirty = 1;
            }
        }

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
            if (ctx->has_metal4 && ctx->res_set_ref != NULL && ctx->bufs[idx].buf_ref != NULL) {
                if (@available(macOS 26.0, *)) {
                    id<MTLResidencySet> rs = (__bridge id<MTLResidencySet>)ctx->res_set_ref;
                    id<MTLBuffer> buf = (__bridge id<MTLBuffer>)ctx->bufs[idx].buf_ref;
                    [rs removeAllocation:buf];
                    ctx->res_set_dirty = 1;
                }
            }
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
            char** ntmp = (char**)realloc(ctx->pso_names, nc * sizeof(char*));
            if (!ntmp) {
                ctx->pso_refs = tmp;
                pthread_mutex_unlock(&ctx->lock);
                return -5;
            }
            memset(tmp + ctx->cap_psos, 0, (nc - ctx->cap_psos) * sizeof(void*));
            memset(ntmp + ctx->cap_psos, 0, (nc - ctx->cap_psos) * sizeof(char*));
            ctx->pso_refs = tmp;
            ctx->pso_names = ntmp;
            ctx->cap_psos = nc;
        }
        size_t idx = ctx->num_psos++;
        ctx->pso_refs[idx] = (void*)CFBridgingRetain(pso);
        ctx->pso_names[idx] = strdup(name);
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
        if (ctx->has_metal4) {
            if (@available(macOS 26.0, *)) {
                NSError* m4err = nil;
                id<MTL4CommandQueue> q4 = [dev newMTL4CommandQueue];
                id<MTL4CommandAllocator> al4 = [dev newCommandAllocator];
                id<MTL4CommandBuffer> cb4 = [dev newCommandBuffer];
                MTL4ArgumentTableDescriptor* atd = [[MTL4ArgumentTableDescriptor alloc] init];
                atd.maxBufferBindCount = 4;
                id<MTL4ArgumentTable> at4 = [dev newArgumentTableWithDescriptor:atd error:&m4err];
                id<MTLSharedEvent> ev4 = [dev newSharedEvent];
                if (q4 && al4 && cb4 && at4 && ev4) {
                    if (ctx->res_set_ref != NULL) {
                        [q4 addResidencySet:(__bridge id<MTLResidencySet>)ctx->res_set_ref];
                    }
                    ctx->queues[slot].mtl4_queue_ref = (void*)CFBridgingRetain(q4);
                    ctx->queues[slot].mtl4_alloc_ref = (void*)CFBridgingRetain(al4);
                    ctx->queues[slot].mtl4_cb_ref = (void*)CFBridgingRetain(cb4);
                    ctx->queues[slot].mtl4_arg_tbl_ref = (void*)CFBridgingRetain(at4);
                    ctx->queues[slot].mtl4_ev_ref = (void*)CFBridgingRetain(ev4);
                    ctx->queues[slot].mtl4_ev_val = 0;
                }
            }
        }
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
            wait_mtl4_idle_locked(&ctx->queues[idx]);
            commit_open_queue_locked(ctx, &ctx->queues[idx], 0);
            void* wait_ref = ctx->queues[idx].last_cmd_ref;
            ctx->queues[idx].last_cmd_ref = NULL;
            release_cf_slot(&ctx->queues[idx].mtl4_arg_tbl_ref);
            release_cf_slot(&ctx->queues[idx].mtl4_cb_ref);
            release_cf_slot(&ctx->queues[idx].mtl4_alloc_ref);
            release_cf_slot(&ctx->queues[idx].mtl4_ev_ref);
            release_cf_slot(&ctx->queues[idx].mtl4_queue_ref);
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
        Hix2MetalSignalObj* cur = ctx->signals[i];
        if (cur && !cur->active && atomic_load_explicit(&cur->pending, memory_order_acquire) == 0) {
            slot = i;
            break;
        }
    }
    if (slot == ctx->num_signals) {
        if (ctx->num_signals == ctx->cap_signals) {
            size_t nc = ctx->cap_signals ? ctx->cap_signals * 2 : 32;
            Hix2MetalSignalObj** tmp = (Hix2MetalSignalObj**)realloc(ctx->signals, nc * sizeof(Hix2MetalSignalObj*));
            if (!tmp) {
                pthread_mutex_unlock(&ctx->lock);
                return -2;
            }
            memset(tmp + ctx->cap_signals, 0, (nc - ctx->cap_signals) * sizeof(Hix2MetalSignalObj*));
            ctx->signals = tmp;
            ctx->cap_signals = nc;
        }
        Hix2MetalSignalObj* obj = (Hix2MetalSignalObj*)calloc(1, sizeof(Hix2MetalSignalObj));
        if (!obj) {
            pthread_mutex_unlock(&ctx->lock);
            return -2;
        }
        pthread_mutex_init(&obj->mu, NULL);
        pthread_cond_init(&obj->cv, NULL);
        ctx->signals[slot] = obj;
        ctx->num_signals++;
    }
    Hix2MetalSignalObj* s = ctx->signals[slot];
    atomic_store(&s->pending, 0);
    atomic_store(&s->err, 0);
    s->active = 1;
    pthread_mutex_unlock(&ctx->lock);
    *out_sig_handle = (uint64_t)(slot + 1);
    return 0;
}

void hix2_metal_free_signal(Hix2MetalContext* ctx, uint64_t sig_handle) {
    if (!ctx || sig_handle == 0) return;
    pthread_mutex_lock(&ctx->lock);
    size_t idx = (size_t)(sig_handle - 1);
    if (idx < ctx->num_signals && ctx->signals[idx]) {
        ctx->signals[idx]->active = 0;
    }
    pthread_mutex_unlock(&ctx->lock);
}

int32_t hix2_metal_poll_signal(Hix2MetalContext* ctx, uint64_t sig_handle) {
    if (!ctx || sig_handle == 0 || sig_handle > ctx->num_signals) return 1;
    Hix2MetalSignalObj* s = ctx->signals[sig_handle - 1];
    if (!s || !s->active) return 1;
    return atomic_load_explicit(&s->pending, memory_order_acquire) == 0 ? 1 : 0;
}

static void add_ns_to_timespec(struct timespec* ts, uint64_t timeout_ns) {
    uint64_t add_sec = timeout_ns / 1000000000ull;
    uint64_t add_nsec = timeout_ns % 1000000000ull;
    uint64_t total_nsec = (uint64_t)ts->tv_nsec + add_nsec;
    add_sec += total_nsec / 1000000000ull;
    ts->tv_nsec = (long)(total_nsec % 1000000000ull);
    if (add_sec > (uint64_t)(INT64_MAX - ts->tv_sec)) {
        ts->tv_sec = INT64_MAX;
    } else {
        ts->tv_sec += (time_t)add_sec;
    }
}

static int timespec_reached(const struct timespec* now, const struct timespec* deadline) {
    if (now->tv_sec > deadline->tv_sec) return 1;
    if (now->tv_sec < deadline->tv_sec) return 0;
    return now->tv_nsec >= deadline->tv_nsec;
}

int32_t hix2_metal_wait_signal(Hix2MetalContext* ctx, uint64_t q_handle, uint64_t sig_handle, uint64_t timeout_ns) {
    if (!ctx) return -1;
    @autoreleasepool {
        pthread_mutex_lock(&ctx->lock);
        if (q_handle > 0 && q_handle <= ctx->num_queues && ctx->queues[q_handle - 1].active) {
            Hix2MetalQueueObj* q = &ctx->queues[q_handle - 1];
            if (q->open_cmd_ref != NULL) {
                commit_open_queue_locked(ctx, q, 0);
            }
            if (sig_handle == 0) {
                struct timespec deadline = { .tv_sec = 0, .tv_nsec = 0 };
                if (timeout_ns > 0) {
                    clock_gettime(CLOCK_MONOTONIC, &deadline);
                    add_ns_to_timespec(&deadline, timeout_ns);
                }
                id<MTLSharedEvent> wait_ev = (q->mtl4_ev_ref != NULL && q->mtl4_ev_val > 0) ? (__bridge id<MTLSharedEvent>)q->mtl4_ev_ref : nil;
                uint64_t wait_target = q->mtl4_ev_val;
                id<MTLCommandBuffer> wait_cmd = q->last_cmd_ref ? (__bridge id<MTLCommandBuffer>)q->last_cmd_ref : nil;
                if (timeout_ns == 0) {
                    wait_mtl4_idle_locked(q);
                    wait_ev = nil;
                }
                pthread_mutex_unlock(&ctx->lock);
                if (wait_ev != nil) {
                    while (wait_ev.signaledValue < wait_target) {
                        struct timespec now;
                        clock_gettime(CLOCK_MONOTONIC, &now);
                        if (timespec_reached(&now, &deadline)) return -3;
                        struct timespec sl = { .tv_sec = 0, .tv_nsec = 50000 };
                        nanosleep(&sl, NULL);
                    }
                }
                if (wait_cmd != nil) {
                    if (timeout_ns == 0) {
                        [wait_cmd waitUntilCompleted];
                    } else {
                        while (wait_cmd.status < MTLCommandBufferStatusCompleted) {
                            struct timespec now;
                            clock_gettime(CLOCK_MONOTONIC, &now);
                            if (timespec_reached(&now, &deadline)) return -3;
                            struct timespec sl = { .tv_sec = 0, .tv_nsec = 50000 };
                            nanosleep(&sl, NULL);
                        }
                    }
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
            Hix2MetalSignalObj* s = ctx->signals[sig_handle - 1];
            if (!s || !s->active) return 0;
            struct timespec deadline;
            if (timeout_ns > 0) {
                clock_gettime(CLOCK_REALTIME, &deadline);
                add_ns_to_timespec(&deadline, timeout_ns);
            }
            pthread_mutex_lock(&s->mu);
            while (atomic_load_explicit(&s->pending, memory_order_acquire) != 0) {
                if (timeout_ns == 0) {
                    pthread_cond_wait(&s->cv, &s->mu);
                } else {
                    int rc = pthread_cond_timedwait(&s->cv, &s->mu, &deadline);
                    if (rc == ETIMEDOUT) break;
                }
            }
            int still_pending = atomic_load_explicit(&s->pending, memory_order_acquire);
            pthread_mutex_unlock(&s->mu);
            if (still_pending != 0) return -3;
            if (atomic_load_explicit(&s->err, memory_order_acquire) != 0) return -2;
        }
        return 0;
    }
}

int32_t hix2_metal_submit_kernel_textures(
    Hix2MetalContext* ctx,
    uint64_t q_handle,
    uint64_t kern_handle,
    const uint32_t grid[3],
    const uint32_t block[3],
    uint32_t lds_bytes,
    const void* kernargs,
    size_t kernarg_len,
    const void* const* tex_refs,
    uint32_t num_textures,
    const void* const* retain_refs,
    uint32_t num_retains,
    uint64_t sig_handle
) {
    if (!ctx || q_handle == 0 || kern_handle == 0) {
        NSLog(@"[hix2-metal] submit_kernel invalid handle: ctx=%p q=%llu kern=%llu grid=(%u,%u,%u) block=(%u,%u,%u) args=%zu",
              (void*)ctx, (unsigned long long)q_handle, (unsigned long long)kern_handle,
              grid[0], grid[1], grid[2], block[0], block[1], block[2], kernarg_len);
        return -1;
    }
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
        for (uint32_t ti = 0; ti < num_textures; ti++) {
            id<MTLTexture> tex = (tex_refs && tex_refs[ti] != NULL) ? (__bridge id<MTLTexture>)tex_refs[ti] : nil;
            [enc setTexture:tex atIndex:(NSUInteger)ti];
        }
        if (retain_refs && num_retains > 0) {
            NSMutableArray* pending = q->pending_refs_ref ? (__bridge NSMutableArray*)q->pending_refs_ref : nil;
            if (pending == nil) {
                pending = [NSMutableArray arrayWithCapacity:num_retains];
                q->pending_refs_ref = (void*)CFBridgingRetain(pending);
            }
            for (uint32_t ri = 0; ri < num_retains; ri++) {
                if (retain_refs[ri] != NULL) {
                    [pending addObject:(__bridge id)retain_refs[ri]];
                }
            }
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
    return hix2_metal_submit_kernel_textures(
        ctx, q_handle, kern_handle, grid, block, lds_bytes, kernargs, kernarg_len, NULL, 0, NULL, 0, sig_handle
    );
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
            wait_mtl4_idle_locked(q);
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

int32_t hix2_metal_submit_copy_batch(
    Hix2MetalContext* ctx,
    uint64_t q_handle,
    uint64_t descs_va,
    uint64_t count_va,
    uint32_t max_descs,
    uint64_t sig_handle
) {
    if (!ctx || q_handle == 0) return -1;
    if (max_descs == 0 || descs_va == 0) {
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
        wait_mtl4_idle_locked(q);
        if (count_va != 0 || q->open_cmd_ref != NULL) {
            commit_open_queue_locked(ctx, q, 0);
        }
        id<MTLCommandBuffer> wait_cmd = q->last_cmd_ref ? (__bridge id<MTLCommandBuffer>)q->last_cmd_ref : nil;
        if (wait_cmd != nil) {
            if (wait_cmd.status == MTLCommandBufferStatusError) {
                NSLog(@"[hix2-metal] command buffer error before copy batch: %@", wait_cmd.error);
                pthread_mutex_unlock(&ctx->lock);
                return -2;
            }
            if (wait_cmd.status < MTLCommandBufferStatusCompleted) {
                pthread_mutex_unlock(&ctx->lock);
                [wait_cmd waitUntilCompleted];
                if (wait_cmd.status == MTLCommandBufferStatusError) {
                    NSLog(@"[hix2-metal] command buffer error before copy batch: %@", wait_cmd.error);
                    return -2;
                }
                pthread_mutex_lock(&ctx->lock);
                if (q_handle > ctx->num_queues || !ctx->queues[q_handle - 1].active) {
                    pthread_mutex_unlock(&ctx->lock);
                    return -2;
                }
                q = &ctx->queues[q_handle - 1];
            }
        }

        uint32_t count = max_descs;
        if (count_va != 0) {
            void* cnt_p = NULL;
            if (resolve_host_ptr(ctx, count_va, sizeof(uint32_t), &cnt_p) != 0) {
                pthread_mutex_unlock(&ctx->lock);
                return -3;
            }
            uint32_t dev_cnt = *(const uint32_t*)cnt_p;
            if (dev_cnt < count) count = dev_cnt;
        }
        if (count == 0) {
            int rc = sig_handle != 0 ? commit_open_queue_locked(ctx, q, sig_handle) : 0;
            pthread_mutex_unlock(&ctx->lock);
            return rc;
        }

        void* descs_p = NULL;
        uint64_t descs_bytes = (uint64_t)count * (uint64_t)sizeof(Hix2MetalBlitDesc);
        if (resolve_host_ptr(ctx, descs_va, descs_bytes, &descs_p) != 0) {
            pthread_mutex_unlock(&ctx->lock);
            return -3;
        }
        Hix2MetalBlitDesc* local_descs = (Hix2MetalBlitDesc*)malloc((size_t)descs_bytes);
        if (!local_descs) {
            pthread_mutex_unlock(&ctx->lock);
            return -4;
        }
        memcpy(local_descs, descs_p, (size_t)descs_bytes);

        if (q->open_enc_ref != NULL) {
            id<MTLComputeCommandEncoder> enc = (__bridge id<MTLComputeCommandEncoder>)q->open_enc_ref;
            [enc endEncoding];
            release_cf_slot(&q->open_enc_ref);
            q->bound_pso_ref = NULL;
        }
        if (q->open_cmd_ref == NULL) {
            wait_mtl4_idle_locked(q);
            id<MTLCommandQueue> cq = (__bridge id<MTLCommandQueue>)q->cmd_queue_ref;
            id<MTLCommandBuffer> cmd = [cq commandBuffer];
            if (cmd == nil) {
                free(local_descs);
                pthread_mutex_unlock(&ctx->lock);
                return -4;
            }
            q->open_cmd_ref = (void*)CFBridgingRetain(cmd);
        }
        id<MTLCommandBuffer> cmd = (__bridge id<MTLCommandBuffer>)q->open_cmd_ref;
        id<MTLBlitCommandEncoder> blit = [cmd blitCommandEncoder];
        if (blit == nil) {
            free(local_descs);
            pthread_mutex_unlock(&ctx->lock);
            return -4;
        }
        for (uint32_t i = 0; i < count; i++) {
            const Hix2MetalBlitDesc d = local_descs[i];
            if (d.nbytes == 0) continue;
            id<MTLBuffer> dst_buf = nil;
            id<MTLBuffer> src_buf = nil;
            NSUInteger dst_off = 0, src_off = 0;
            if (resolve_mtl_buf(ctx, d.dst_va, d.nbytes, &dst_buf, &dst_off) != 0 ||
                resolve_mtl_buf(ctx, d.src_va, d.nbytes, &src_buf, &src_off) != 0) {
                [blit endEncoding];
                free(local_descs);
                pthread_mutex_unlock(&ctx->lock);
                return -3;
            }
            [blit copyFromBuffer:src_buf
                    sourceOffset:src_off
                        toBuffer:dst_buf
               destinationOffset:dst_off
                            size:(NSUInteger)d.nbytes];
        }
        [blit endEncoding];
        free(local_descs);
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

static int metal_prof_full_enabled(void) {
    static int cached = -1;
    if (cached < 0) {
        const char* v = getenv("HIX2_PROF");
        cached = (v != NULL && strcmp(v, "full") == 0) ? 1 : 0;
    }
    return cached;
}

static uint64_t metal_now_ns(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (uint64_t)ts.tv_sec * 1000000000ull + (uint64_t)ts.tv_nsec;
}

typedef struct MetalProfAgg {
    uint64_t kh;
    uint32_t calls;
    double total_us;
} MetalProfAgg;

static int cmp_prof_agg_desc(const void* a, const void* b) {
    const MetalProfAgg* x = (const MetalProfAgg*)a;
    const MetalProfAgg* y = (const MetalProfAgg*)b;
    if (x->total_us < y->total_us) return 1;
    if (x->total_us > y->total_us) return -1;
    return 0;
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
        const int prof = metal_prof_full_enabled();
        static uint64_t s_replay_cnt = 0;
        static int s_dumped_detail = 0;
        if (prof && !s_dumped_detail && s_replay_cnt >= 20 && num_ops >= 200 && q->open_enc_ref == NULL && q->open_cmd_ref == NULL) {
            s_dumped_detail = 1;
            id<MTLDevice> dev = (__bridge id<MTLDevice>)ctx->device_ref;
            id<MTLCommandQueue> cq = (__bridge id<MTLCommandQueue>)q->cmd_queue_ref;
            id<MTLCounterSet> ts_set = nil;
            for (id<MTLCounterSet> cs in dev.counterSets) {
                if ([cs.name isEqualToString:MTLCommonCounterSetTimestamp]) { ts_set = cs; break; }
            }
            if (ts_set != nil && [dev supportsCounterSampling:MTLCounterSamplingPointAtStageBoundary]) {
                // First measure normal single-encoder GPU time? Actually run exact instrumented pass using stage timestamps.
                MTLCounterSampleBufferDescriptor* csd = [[MTLCounterSampleBufferDescriptor alloc] init];
                csd.counterSet = ts_set;
                csd.sampleCount = (NSUInteger)(num_ops * 2);
                csd.storageMode = MTLStorageModeShared;
                NSError* cerr = nil;
                id<MTLCounterSampleBuffer> csb = [dev newCounterSampleBufferWithDescriptor:csd error:&cerr];
                if (csb != nil) {
                    wait_mtl4_idle_locked(q);
                    uint64_t t_enc0 = metal_now_ns();
                    id<MTLCommandBuffer> pcmd = [cq commandBuffer];
                    uint32_t n_kern = 0, n_blit = 0, n_bar = 0, n_pso_sw = 0;
                    uint64_t last_kh = 0;
                    uint64_t* op_kh = (uint64_t*)calloc(num_ops, sizeof(uint64_t));
                    size_t sample_idx = 0;
                    size_t* op_sidx = (size_t*)calloc(num_ops, sizeof(size_t));
                    for (size_t i = 0; i < num_ops; i++) {
                        const Hix2MetalReplayOp* op = &ops[i];
                        if (op->kind == 0) {
                            if (op->grid[0] == 0 || op->grid[1] == 0 || op->grid[2] == 0) continue;
                            if (op->kernel_handle == 0 || op->kernel_handle > ctx->num_psos) {
                                free(op_kh); free(op_sidx);
                                pthread_mutex_unlock(&ctx->lock);
                                return -4;
                            }
                            if (op->kernel_handle != last_kh) { n_pso_sw++; last_kh = op->kernel_handle; }
                            n_kern++;
                            MTLComputePassDescriptor* cpd = [MTLComputePassDescriptor computePassDescriptor];
                            cpd.sampleBufferAttachments[0].sampleBuffer = csb;
                            cpd.sampleBufferAttachments[0].startOfEncoderSampleIndex = (NSUInteger)sample_idx;
                            cpd.sampleBufferAttachments[0].endOfEncoderSampleIndex = (NSUInteger)(sample_idx + 1);
                            id<MTLComputeCommandEncoder> enc = [pcmd computeCommandEncoderWithDescriptor:cpd];
                            mark_all_buffers_resident(ctx, enc);
                            id<MTLComputePipelineState> pso = (__bridge id<MTLComputePipelineState>)ctx->pso_refs[op->kernel_handle - 1];
                            [enc setComputePipelineState:pso];
                            if (op->ka_len > 0) [enc setBytes:(kernarg_base + op->ka_off) length:(NSUInteger)op->ka_len atIndex:0];
                            if (op->lds_bytes > 0) [enc setThreadgroupMemoryLength:(NSUInteger)op->lds_bytes atIndex:0];
                            [enc dispatchThreadgroups:MTLSizeMake(op->grid[0], op->grid[1], op->grid[2])
                                threadsPerThreadgroup:MTLSizeMake(op->block[0], op->block[1], op->block[2])];
                            [enc endEncoding];
                            op_kh[i] = op->kernel_handle;
                            op_sidx[i] = sample_idx;
                            sample_idx += 2;
                        } else if (op->kind == 1 && op->copy_bytes > 0) {
                            n_blit++;
                            id<MTLBuffer> dst_buf = nil, src_buf = nil;
                            NSUInteger dst_off = 0, src_off = 0;
                            if (resolve_mtl_buf(ctx, op->dst_va, op->copy_bytes, &dst_buf, &dst_off) != 0 ||
                                resolve_mtl_buf(ctx, op->src_va, op->copy_bytes, &src_buf, &src_off) != 0) {
                                free(op_kh); free(op_sidx);
                                pthread_mutex_unlock(&ctx->lock);
                                return -5;
                            }
                            id<MTLBlitCommandEncoder> blit = [pcmd blitCommandEncoder];
                            [blit copyFromBuffer:src_buf sourceOffset:src_off toBuffer:dst_buf destinationOffset:dst_off size:(NSUInteger)op->copy_bytes];
                            [blit endEncoding];
                        } else if (op->kind == 2) {
                            n_bar++;
                        }
                    }
                    uint64_t t_sub = metal_now_ns();
                    [pcmd commit];
                    [pcmd waitUntilCompleted];
                    uint64_t t_done = metal_now_ns();
                    double cb_gpu_us = (pcmd.GPUEndTime - pcmd.GPUStartTime) * 1e6;
                    NSData* sdata = [csb resolveCounterRange:NSMakeRange(0, sample_idx)];
                    const MTLCounterResultTimestamp* ts = (const MTLCounterResultTimestamp*)sdata.bytes;
                    // Calibrate counter ticks to microseconds via cb GPU span vs [ts[0], ts[last]]
                    uint64_t t_min = 0, t_max = 0;
                    if (ts && sample_idx >= 2) {
                        t_min = ts[0].timestamp;
                        t_max = ts[sample_idx - 1].timestamp;
                    }
                    double tick_to_us = (t_max > t_min && cb_gpu_us > 0.0) ? (cb_gpu_us / (double)(t_max - t_min)) : 0.001;
                    // Note: calibrate via Metal sampleTimestamps if available
                    MTLTimestamp cpu_ts0 = 0, gpu_ts0 = 0;
                    if ([dev respondsToSelector:@selector(sampleTimestamps:gpuTimestamp:)]) {
                        [dev sampleTimestamps:&cpu_ts0 gpuTimestamp:&gpu_ts0];
                    }
                    // Aggregate by kernel handle
                    MetalProfAgg* agg = (MetalProfAgg*)calloc(ctx->num_psos + 1, sizeof(MetalProfAgg));
                    double sum_k_us = 0.0;
                    for (size_t i = 0; i < num_ops; i++) {
                        if (op_kh[i] == 0) continue;
                        size_t si = op_sidx[i];
                        uint64_t t0 = ts ? ts[si].timestamp : 0;
                        uint64_t t1 = ts ? ts[si + 1].timestamp : 0;
                        double dus = (t1 > t0) ? (double)(t1 - t0) * tick_to_us : 0.0;
                        sum_k_us += dus;
                        agg[op_kh[i]].kh = op_kh[i];
                        agg[op_kh[i]].calls++;
                        agg[op_kh[i]].total_us += dus;
                    }
                    MetalProfAgg* sorted = (MetalProfAgg*)calloc(ctx->num_psos + 1, sizeof(MetalProfAgg));
                    size_t n_agg = 0;
                    for (size_t k = 1; k <= ctx->num_psos; k++) {
                        if (agg[k].calls > 0) sorted[n_agg++] = agg[k];
                    }
                    qsort(sorted, n_agg, sizeof(MetalProfAgg), cmp_prof_agg_desc);
                    fprintf(stderr, "\n[metal-prof] replay#%llu ops=%zu kern=%u blit=%u bar=%u pso_sw=%u | enc=%.1fus cb_gpu=%.1fus sum_k=%.1fus wall=%.1fus (tick->us=%.6f)\n",
                            (unsigned long long)s_replay_cnt, num_ops, n_kern, n_blit, n_bar, n_pso_sw,
                            (double)(t_sub - t_enc0) / 1000.0, cb_gpu_us, sum_k_us, (double)(t_done - t_enc0) / 1000.0, tick_to_us);
                    for (size_t i = 0; i < n_agg; i++) {
                        uint64_t kh = sorted[i].kh;
                        uint32_t nb = 0;
                        for (size_t j = 0; j < num_ops; j++) {
                            if (op_kh[j] == kh && (ops[j].pad0 & 1u) != 0u) nb++;
                        }
                        const char* nm = (ctx->pso_names && kh > 0 && kh <= ctx->num_psos && ctx->pso_names[kh - 1]) ? ctx->pso_names[kh - 1] : "?";
                        fprintf(stderr, "  %7.1f us (%5.1f%%) | %4u calls | %4u bar | %6.2f us/call | %s\n",
                                sorted[i].total_us, (sum_k_us > 0.0 ? (100.0 * sorted[i].total_us / sum_k_us) : 0.0),
                                sorted[i].calls, nb, sorted[i].total_us / (double)sorted[i].calls, nm);
                    }
                    fprintf(stderr, "[metal-prof] end\n");
                    free(agg); free(sorted); free(op_kh); free(op_sidx);
                    int32_t prof_rc = 0;
                    int32_t prof_err = (pcmd.status == MTLCommandBufferStatusError) ? 1 : 0;
                    if (prof_err) {
                        NSLog(@"[hix2-metal] prof replay command buffer error: %@", pcmd.error);
                        prof_rc = -2;
                    }
                    if (sig_handle != 0) {
                        if (sig_handle <= ctx->num_signals && ctx->signals[sig_handle - 1]) {
                            Hix2MetalSignalObj* s = ctx->signals[sig_handle - 1];
                            pthread_mutex_lock(&s->mu);
                            atomic_store_explicit(&s->err, prof_err, memory_order_release);
                            atomic_store_explicit(&s->pending, 0, memory_order_release);
                            pthread_cond_broadcast(&s->cv);
                            pthread_mutex_unlock(&s->mu);
                        }
                    }
                    s_replay_cnt++;
                    pthread_mutex_unlock(&ctx->lock);
                    return prof_rc;
                }
            }
        }
        uint64_t prof_t0 = prof ? metal_now_ns() : 0;
        uint32_t prof_kern = 0, prof_blit = 0, prof_bar = 0, prof_bar_emit = 0, prof_bar_skip = 0, prof_pso_sw = 0;
        uint64_t prof_last_kh = 0;

        // Metal 4 fast path: MTL4ComputeCommandEncoder + MTL4ArgumentTable + MTLResidencySet
        // (zero per-encoder useResources, zero per-dispatch setBytes memcpy, faster barrier encode).
        uint64_t ka_gpu_va = 0;
        int has_blit = 0;
        if (ctx->has_metal4 && q->mtl4_queue_ref != NULL && q->open_enc_ref == NULL && q->open_cmd_ref == NULL &&
            kernarg_base != NULL && resolve_host_gpu_va(ctx, kernarg_base, &ka_gpu_va) == 0) {
            for (size_t i = 0; i < num_ops; i++) {
                if (ops[i].kind == 1 && ops[i].copy_bytes > 0) { has_blit = 1; break; }
            }
            if (!has_blit) {
                if (@available(macOS 26.0, *)) {
                    // Drain any prior Metal 3 or Metal 4 command buffer before reusing allocator/cb4.
                    wait_mtl4_idle_locked(q);
                    if (q->last_cmd_ref != NULL) {
                        id<MTLCommandBuffer> lc = (__bridge id<MTLCommandBuffer>)q->last_cmd_ref;
                        if (lc.status < MTLCommandBufferStatusCompleted) [lc waitUntilCompleted];
                    }
                    if (ctx->res_set_dirty && ctx->res_set_ref != NULL) {
                        id<MTLResidencySet> rs = (__bridge id<MTLResidencySet>)ctx->res_set_ref;
                        [rs commit];
                        ctx->res_set_dirty = 0;
                    }
                    id<MTL4CommandQueue> q4 = (__bridge id<MTL4CommandQueue>)q->mtl4_queue_ref;
                    id<MTL4CommandAllocator> al4 = (__bridge id<MTL4CommandAllocator>)q->mtl4_alloc_ref;
                    id<MTL4CommandBuffer> cb4 = (__bridge id<MTL4CommandBuffer>)q->mtl4_cb_ref;
                    id<MTL4ArgumentTable> at4 = (__bridge id<MTL4ArgumentTable>)q->mtl4_arg_tbl_ref;
                    id<MTLSharedEvent> ev4 = (__bridge id<MTLSharedEvent>)q->mtl4_ev_ref;

                    [al4 reset];
                    [cb4 beginCommandBufferWithAllocator:al4];
                    id<MTL4ComputeCommandEncoder> e4 = [cb4 computeCommandEncoder];
                    [e4 setArgumentTable:at4];
                    void* bound_pso = NULL;
                    int dispatched_since_bar = 0;
                    for (size_t i = 0; i < num_ops; i++) {
                        const Hix2MetalReplayOp* op = &ops[i];
                        if (op->kind == 0) {
                            if (op->grid[0] == 0 || op->grid[1] == 0 || op->grid[2] == 0) continue;
                            if (op->kernel_handle == 0 || op->kernel_handle > ctx->num_psos) {
                                [e4 endEncoding];
                                [cb4 endCommandBuffer];
                                pthread_mutex_unlock(&ctx->lock);
                                return -4;
                            }
                            if ((op->pad0 & 1u) != 0u && dispatched_since_bar) {
                                [e4 barrierAfterEncoderStages:MTLStageDispatch
                                          beforeEncoderStages:MTLStageDispatch
                                            visibilityOptions:MTL4VisibilityOptionDevice];
                                dispatched_since_bar = 0;
                                if (prof) prof_bar_emit++;
                            } else if (prof && dispatched_since_bar) {
                                prof_bar_skip++;
                            }
                            if (prof) {
                                prof_kern++;
                                if (op->kernel_handle != prof_last_kh) { prof_pso_sw++; prof_last_kh = op->kernel_handle; }
                            }
                            void* pso_ref = ctx->pso_refs[op->kernel_handle - 1];
                            if (bound_pso != pso_ref) {
                                [e4 setComputePipelineState:(__bridge id<MTLComputePipelineState>)pso_ref];
                                bound_pso = pso_ref;
                            }
                            if (op->ka_len > 0) {
                                [at4 setAddress:(ka_gpu_va + (uint64_t)op->ka_off) atIndex:0];
                            }
                            if (op->lds_bytes > 0) {
                                [e4 setThreadgroupMemoryLength:(NSUInteger)op->lds_bytes atIndex:0];
                            }
                            [e4 dispatchThreadgroups:MTLSizeMake(op->grid[0], op->grid[1], op->grid[2])
                               threadsPerThreadgroup:MTLSizeMake(op->block[0], op->block[1], op->block[2])];
                            dispatched_since_bar = 1;
                        } else if (op->kind == 2) {
                            if (prof) prof_bar++;
                            if (dispatched_since_bar) {
                                [e4 barrierAfterEncoderStages:MTLStageDispatch
                                          beforeEncoderStages:MTLStageDispatch
                                            visibilityOptions:MTL4VisibilityOptionDevice];
                                dispatched_since_bar = 0;
                                if (prof) prof_bar_emit++;
                            }
                        }
                    }
                    [e4 endEncoding];
                    [cb4 endCommandBuffer];
                    uint64_t prof_t1 = prof ? metal_now_ns() : 0;
                    uint64_t next_ev = ++q->mtl4_ev_val;
                    Hix2MetalSignalObj* sig = (sig_handle != 0 && sig_handle <= ctx->num_signals) ? ctx->signals[sig_handle - 1] : NULL;
                    if (sig && sig->active && ctx->ev_listener_ref != NULL) {
                        atomic_store_explicit(&sig->err, 0, memory_order_release);
                        atomic_store_explicit(&sig->pending, 1, memory_order_release);
                        MTLSharedEventListener* listener = (__bridge MTLSharedEventListener*)ctx->ev_listener_ref;
                        dispatch_group_t ev_grp = ctx->ev_group;
                        if (ev_grp != nil) dispatch_group_enter(ev_grp);
                        [ev4 notifyListener:listener atValue:next_ev block:^(id<MTLSharedEvent> _Nonnull e, uint64_t v) {
                            (void)e; (void)v;
                            pthread_mutex_lock(&sig->mu);
                            atomic_store_explicit(&sig->pending, 0, memory_order_release);
                            pthread_cond_broadcast(&sig->cv);
                            pthread_mutex_unlock(&sig->mu);
                            if (ev_grp != nil) dispatch_group_leave(ev_grp);
                        }];
                    }
                    id<MTL4CommandBuffer> cbs[1] = { cb4 };
                    [q4 commit:cbs count:1];
                    [q4 signalEvent:ev4 value:next_ev];
                    if (prof) {
                        if (s_replay_cnt < 5 || (s_replay_cnt >= 21 && s_replay_cnt <= 24) || (s_replay_cnt % 64 == 0)) {
                            wait_mtl4_idle_locked(q);
                            uint64_t prof_t2 = metal_now_ns();
                            fprintf(stderr, "[metal-prof] step#%llu ops=%zu kern=%u blit=0 bar=%u bar_emit=%u bar_skip=%u pso_sw=%u mtl4=1 | enc=%.1fus gpu=%.1fus wall=%.1fus\n",
                                    (unsigned long long)s_replay_cnt, num_ops, prof_kern, prof_bar, prof_bar_emit, prof_bar_skip, prof_pso_sw,
                                    (double)(prof_t1 - prof_t0) / 1000.0,
                                    (double)(prof_t2 - prof_t1) / 1000.0,
                                    (double)(prof_t2 - prof_t0) / 1000.0);
                        }
                        s_replay_cnt++;
                    }
                    pthread_mutex_unlock(&ctx->lock);
                    return 0;
                }
            }
        }

        const int use_concurrent = (q->open_enc_ref == NULL);
        if (ensure_open_encoder_mode_locked(ctx, q, use_concurrent) != 0) {
            pthread_mutex_unlock(&ctx->lock);
            return -3;
        }
        int dispatched_since_barrier = 0;

        for (size_t i = 0; i < num_ops; i++) {
            const Hix2MetalReplayOp* op = &ops[i];
            if (op->kind == 0) {
                if (op->grid[0] == 0 || op->grid[1] == 0 || op->grid[2] == 0) continue;
                if (op->kernel_handle == 0 || op->kernel_handle > ctx->num_psos) {
                    pthread_mutex_unlock(&ctx->lock);
                    return -4;
                }
                id<MTLComputeCommandEncoder> enc = (__bridge id<MTLComputeCommandEncoder>)q->open_enc_ref;
                if (use_concurrent) {
                    if ((op->pad0 & 1u) != 0u && dispatched_since_barrier) {
                        [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];
                        dispatched_since_barrier = 0;
                        if (prof) prof_bar_emit++;
                    } else if (prof && dispatched_since_barrier) {
                        prof_bar_skip++;
                    }
                }
                if (prof) {
                    prof_kern++;
                    if (op->kernel_handle != prof_last_kh) { prof_pso_sw++; prof_last_kh = op->kernel_handle; }
                }
                void* pso_ref = ctx->pso_refs[op->kernel_handle - 1];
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
                dispatched_since_barrier = 1;
            } else if (op->kind == 1 && op->copy_bytes > 0) {
                if (prof) prof_blit++;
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
                id<MTLComputeCommandEncoder> next_enc = use_concurrent
                    ? [cmd computeCommandEncoderWithDispatchType:MTLDispatchTypeConcurrent]
                    : [cmd computeCommandEncoder];
                if (next_enc == nil) {
                    pthread_mutex_unlock(&ctx->lock);
                    return -6;
                }
                q->open_enc_ref = (void*)CFBridgingRetain(next_enc);
                mark_all_buffers_resident(ctx, next_enc);
                dispatched_since_barrier = 0;
            } else if (op->kind == 2) {
                if (prof) prof_bar++;
                if (use_concurrent && dispatched_since_barrier) {
                    id<MTLComputeCommandEncoder> enc = (__bridge id<MTLComputeCommandEncoder>)q->open_enc_ref;
                    [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];
                    dispatched_since_barrier = 0;
                    if (prof) prof_bar_emit++;
                }
            }
        }

        uint64_t prof_t1 = prof ? metal_now_ns() : 0;
        id<MTLCommandBuffer> prof_cmd = prof ? (__bridge id<MTLCommandBuffer>)q->open_cmd_ref : nil;
        int rc = commit_open_queue_locked(ctx, q, sig_handle);
        if (prof) {
            if (s_replay_cnt < 5 || (s_replay_cnt >= 21 && s_replay_cnt <= 24) || (s_replay_cnt % 64 == 0)) {
                [prof_cmd waitUntilCompleted];
                uint64_t prof_t2 = metal_now_ns();
                fprintf(stderr, "[metal-prof] step#%llu ops=%zu kern=%u blit=%u bar=%u bar_emit=%u bar_skip=%u pso_sw=%u conc=%d | enc=%.1fus gpu=%.1fus wall=%.1fus\n",
                        (unsigned long long)s_replay_cnt, num_ops, prof_kern, prof_blit, prof_bar, prof_bar_emit, prof_bar_skip, prof_pso_sw, use_concurrent,
                        (double)(prof_t1 - prof_t0) / 1000.0,
                        (prof_cmd.GPUEndTime - prof_cmd.GPUStartTime) * 1e6,
                        (double)(prof_t2 - prof_t0) / 1000.0);
            }
            s_replay_cnt++;
        }
        pthread_mutex_unlock(&ctx->lock);
        return rc;
    }
}
