#include "hix2_metal_common.h"

kernel void hix2_blit_copy(
    constant Hix2BlitCopyArgs& args [[buffer(0)]],
    uint3 grid_dim [[threadgroups_per_grid]],
    uint3 gid [[threadgroup_position_in_grid]],
    uint3 lid [[thread_position_in_threadgroup]]) {
    const uint64_t tid = uint64_t(gid.x) * 256ull + uint64_t(lid.x);
    const uint64_t stride = uint64_t(grid_dim.x) * 256ull;
    const uint64_t n = args.nbytes;
    uint64_t pos = 0ull;
    if (((args.dst_va | args.src_va) & 15ull) == 0ull) {
        const uint64_t n16 = n >> 4;
        device const uint4* s4 = reinterpret_cast<device const uint4*>(args.src_va);
        device uint4* d4 = reinterpret_cast<device uint4*>(args.dst_va);
        for (uint64_t i = tid; i < n16; i += stride) d4[i] = s4[i];
        pos = n16 << 4;
    }
    device const uint8_t* s1 = reinterpret_cast<device const uint8_t*>(args.src_va);
    device uint8_t* d1 = reinterpret_cast<device uint8_t*>(args.dst_va);
    for (uint64_t i = pos + tid; i < n; i += stride) d1[i] = s1[i];
}

kernel void hix2_blit_batch(
    constant Hix2BlitBatchArgs& args [[buffer(0)]],
    uint3 grid_dim [[threadgroups_per_grid]],
    uint3 gid [[threadgroup_position_in_grid]],
    uint3 lid [[thread_position_in_threadgroup]]) {
    uint32_t count = args.max_descs;
    if (args.count_va != 0ull) {
        const uint32_t c = *reinterpret_cast<device const uint32_t*>(args.count_va);
        if (c < count) count = c;
    }
    if (count == 0u || args.descs_va == 0ull) return;

    device const Hix2BlitDesc* descs = reinterpret_cast<device const Hix2BlitDesc*>(args.descs_va);
    const uint64_t tid = uint64_t(gid.y) * 256ull + uint64_t(lid.x);
    const uint64_t stride = uint64_t(grid_dim.y) * 256ull;
    for (uint32_t bi = gid.x; bi < count; bi += grid_dim.x) {
        const Hix2BlitDesc d = descs[bi];
        const uint64_t n = d.nbytes;
        if (n == 0ull) continue;
        uint64_t pos = 0ull;
        if (((d.dst_va | d.src_va) & 15ull) == 0ull) {
            const uint64_t n16 = n >> 4;
            device const uint4* s4 = reinterpret_cast<device const uint4*>(d.src_va);
            device uint4* d4 = reinterpret_cast<device uint4*>(d.dst_va);
            for (uint64_t i = tid; i < n16; i += stride) d4[i] = s4[i];
            pos = n16 << 4;
        }
        device const uint8_t* s1 = reinterpret_cast<device const uint8_t*>(d.src_va);
        device uint8_t* d1 = reinterpret_cast<device uint8_t*>(d.dst_va);
        for (uint64_t i = pos + tid; i < n; i += stride) d1[i] = s1[i];
    }
}
