#pragma once

#include "../common/hix2_common.h"

namespace hix2_kir {

__device__ __forceinline__ void fq4_unpack_8_f16(uint4 xv, float out_v[8]) {
    const uint32_t w[4] = {xv.x, xv.y, xv.z, xv.w};
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        hix2_unpack_h2_word(w[i], out_v[i * 2], out_v[i * 2 + 1]);
    }
}

__device__ __forceinline__ uint32_t fq4_pack4_i8(float v0, float v1, float v2, float v3, float inv_sc) {
    auto qc = [&](float v) __attribute__((always_inline)) -> uint32_t {
        int32_t qi = static_cast<int32_t>(rintf(v * inv_sc));
        if (qi < -127) qi = -127;
        else if (qi > 127) qi = 127;
        return static_cast<uint32_t>(static_cast<uint8_t>(static_cast<int8_t>(qi)));
    };
    return qc(v0) | (qc(v1) << 8) | (qc(v2) << 16) | (qc(v3) << 24);
}

__device__ __forceinline__ void fq4_emit_group256_wave32(
    const float v[8],
    float inv_sc,
    uint32_t g,
    uint32_t lane,
    G_PTR(uint8_t) out_i8,
    G_PTR(float) out_gsum) {
    const float lsum = (v[0] + v[1]) + (v[2] + v[3]) + (v[4] + v[5]) + (v[6] + v[7]);
    const float gsum = hix2_wave_sum_f32(lsum);
    if (lane == 0u) {
        out_gsum[g] = gsum;
    }
    const uint32_t w0 = fq4_pack4_i8(v[0], v[1], v[2], v[3], inv_sc);
    const uint32_t w1 = fq4_pack4_i8(v[4], v[5], v[6], v[7], inv_sc);
    reinterpret_cast<G_PTR(uint2)>(out_i8 + static_cast<uint64_t>(g) * 256u)[lane] = make_uint2(w0, w1);
}

} // namespace hix2_kir
