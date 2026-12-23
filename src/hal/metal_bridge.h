#ifndef HIX2_METAL_BRIDGE_H
#define HIX2_METAL_BRIDGE_H

#include <stdint.h>
#include <stddef.h>

#ifdef __cplusplus
extern "C" {
#endif

typedef struct Hix2MetalContext Hix2MetalContext;

typedef struct Hix2MetalDeviceInfo {
    char name[128];
    char arch_name[64];
    uint64_t recommended_working_set_bytes;
    uint64_t physical_memory_bytes;
    uint64_t max_buffer_length;
    uint32_t max_tg_memory_bytes;
    uint32_t max_tg_threads;
    uint32_t gpu_cores;
    uint32_t has_unified_memory;
    uint32_t has_apple9;
    uint32_t has_apple10;
    uint32_t has_metal4;
    uint32_t has_nax;
} Hix2MetalDeviceInfo;

typedef struct Hix2MetalBuffer {
    uint64_t gpu_va;
    uint64_t size;
    uint64_t handle;
    void* host_ptr;
} Hix2MetalBuffer;

typedef struct Hix2MetalKernelInfo {
    uint64_t handle;
    uint32_t max_tg_threads;
    uint32_t simd_width;
} Hix2MetalKernelInfo;

typedef struct Hix2MetalReplayOp {
    uint32_t kind; // 0 = kernel, 1 = blit copy, 2 = barrier (no-op inside serial encoder)
    uint32_t pad0;
    uint64_t kernel_handle;
    uint32_t grid[3];
    uint32_t block[3];
    uint32_t lds_bytes;
    uint32_t ka_len;
    uint64_t ka_off;
    uint64_t dst_va;
    uint64_t src_va;
    uint64_t copy_bytes;
} Hix2MetalReplayOp;

Hix2MetalContext* hix2_metal_create(Hix2MetalDeviceInfo* out_info);
void hix2_metal_destroy(Hix2MetalContext* ctx);
void* hix2_metal_get_device(Hix2MetalContext* ctx);

int32_t hix2_metal_alloc_buffer(Hix2MetalContext* ctx, uint64_t bytes, Hix2MetalBuffer* out_buf);
void hix2_metal_free_buffer(Hix2MetalContext* ctx, uint64_t handle);

int32_t hix2_metal_load_library(Hix2MetalContext* ctx, const void* data, size_t len, uint64_t* out_mod_handle);
int32_t hix2_metal_get_kernel(Hix2MetalContext* ctx, uint64_t mod_handle, const char* name, Hix2MetalKernelInfo* out_kern);

int32_t hix2_metal_create_queue(Hix2MetalContext* ctx, uint32_t priority, uint64_t* out_q_handle);
void hix2_metal_destroy_queue(Hix2MetalContext* ctx, uint64_t q_handle);

int32_t hix2_metal_alloc_signal(Hix2MetalContext* ctx, uint64_t* out_sig_handle);
void hix2_metal_free_signal(Hix2MetalContext* ctx, uint64_t sig_handle);
int32_t hix2_metal_poll_signal(Hix2MetalContext* ctx, uint64_t sig_handle);
int32_t hix2_metal_wait_signal(Hix2MetalContext* ctx, uint64_t q_handle, uint64_t sig_handle, uint64_t timeout_ns);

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
);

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
);

int32_t hix2_metal_submit_copy(
    Hix2MetalContext* ctx,
    uint64_t q_handle,
    uint64_t dst_va,
    uint64_t src_va,
    uint64_t nbytes,
    uint64_t sig_handle
);

typedef struct Hix2MetalBlitDesc {
    uint64_t dst_va;
    uint64_t src_va;
    uint64_t nbytes;
    uint32_t flags;
    uint32_t pad;
} Hix2MetalBlitDesc;

int32_t hix2_metal_submit_copy_batch(
    Hix2MetalContext* ctx,
    uint64_t q_handle,
    uint64_t descs_va,
    uint64_t count_va,
    uint32_t max_descs,
    uint64_t sig_handle
);

int32_t hix2_metal_flush_queue(Hix2MetalContext* ctx, uint64_t q_handle, uint64_t sig_handle);
int32_t hix2_metal_sync_all(Hix2MetalContext* ctx, uint64_t q_handle);

int32_t hix2_metal_replay_ops(
    Hix2MetalContext* ctx,
    uint64_t q_handle,
    const uint8_t* kernarg_base,
    const Hix2MetalReplayOp* ops,
    size_t num_ops,
    uint64_t sig_handle
);

#ifdef __cplusplus
}
#endif

#endif
