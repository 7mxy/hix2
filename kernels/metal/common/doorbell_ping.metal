#include "hix2_metal_common.h"

kernel void hix2_doorbell_ping(
    constant Hix2PingArgs& args [[buffer(0)]],
    uint3 gid [[threadgroup_position_in_grid]],
    uint3 tid [[thread_position_in_threadgroup]]) {
    if (gid.x != 0u || tid.x != 0u) return;
    device volatile uint64_t* out = reinterpret_cast<device volatile uint64_t*>(args.out_va);
    *out = args.val + 1ull;
}
