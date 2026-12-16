// Weightle.ss GLP (spec_version = 3) Activation Steering Kernels for RDNA2/RDNA3 (Wave32)
// Attribution: GLP specification & weightle.ss reference design by Matt Suiche (@msuiche)
// — https://github.com/msuiche/weightless

#include "hix2_abi.h"
#include "hix2_common.h"

namespace {

__device__ __forceinline__ float qwen4_steer_row_alpha(const Hix2Qwen4SteerArgs& args, uint32_t row) {
    if (args.tok_alphas_va == 0ull) return args.alpha;
    const uint32_t div = (args.hc_stride > 1u) ? args.hc_stride : 1u;
    const uint32_t tok_idx = (div == 1u) ? row : (row / div);
    return reinterpret_cast<G_CPTR(float)>(args.tok_alphas_va)[tok_idx];
}

template <bool IS_F32>
__device__ __forceinline__ void qwen4_steer_add_impl(const Hix2Qwen4SteerArgs& args) {
    __shared__ float s_scales[64];
    const uint32_t row = static_cast<uint32_t>(blockIdx.x);
    const uint32_t tid = static_cast<uint32_t>(threadIdx.x);
    const uint32_t d = static_cast<uint32_t>(blockIdx.y) * 256u + tid;
    const uint32_t rank = args.rank;
    if (row >= args.m_rows || rank == 0u || rank > 64u) return;

    const float alpha_r = qwen4_steer_row_alpha(args, row);
    if (alpha_r == 0.0f) return;

    G_CPTR(float) scales = reinterpret_cast<G_CPTR(float)>(args.scales_va);
    if (tid < rank) {
        s_scales[tid] = alpha_r * scales[tid];
    }
    __syncthreads();

    const uint32_t H = args.hidden_size;
    if (d >= H) return;

    G_CPTR(float) dirs = reinterpret_cast<G_CPTR(float)>(args.dirs_va);
    float delta = 0.0f;
    for (uint32_t j = 0u; j < rank; ++j) {
        const float sc = s_scales[j];
        if (sc != 0.0f) {
            delta += sc * dirs[static_cast<uint64_t>(j) * H + d];
        }
    }
    if (delta == 0.0f) return;

    const uint64_t off = static_cast<uint64_t>(row) * H + d;
    if constexpr (IS_F32) {
        G_PTR(float) x_io = reinterpret_cast<G_PTR(float)>(args.x_io_va);
        x_io[off] += delta;
    } else {
        G_PTR(uint16_t) x_io = reinterpret_cast<G_PTR(uint16_t)>(args.x_io_va);
        x_io[off] = hix2_f2h_bits(hix2_h_bits2f(x_io[off]) + delta);
    }
}

template <bool IS_F32>
__device__ __forceinline__ void qwen4_steer_project_impl(const Hix2Qwen4SteerArgs& args) {
    __shared__ float s_red[8];
    __shared__ float s_coeff[64];
    const uint32_t tok = static_cast<uint32_t>(blockIdx.x);
    const uint32_t tid = static_cast<uint32_t>(threadIdx.x);
    const uint32_t rank = args.rank;
    const uint32_t H = args.hidden_size;
    const uint32_t hc = (args.hc_stride > 1u) ? args.hc_stride : 1u;
    const uint64_t row0 = static_cast<uint64_t>(tok) * hc;
    if (row0 + hc > args.m_rows || rank == 0u || rank > 64u || H == 0u) return;

    const float alpha_t = (args.tok_alphas_va == 0ull)
                              ? args.alpha
                              : reinterpret_cast<G_CPTR(float)>(args.tok_alphas_va)[tok];
    if (alpha_t == 0.0f) return;

    G_CPTR(float) dirs = reinterpret_cast<G_CPTR(float)>(args.dirs_va);
    G_CPTR(float) scales = reinterpret_cast<G_CPTR(float)>(args.scales_va);

    const uint64_t elem_bytes = IS_F32 ? 4ull : 2ull;
    const uint64_t x_base_va = args.x_io_va + row0 * H * elem_bytes;
    const uint64_t row_bytes = static_cast<uint64_t>(H) * elem_bytes;
    const bool can_vec4 = ((H & 3u) == 0u) &&
                          ((x_base_va & (IS_F32 ? 15ull : 7ull)) == 0ull) &&
                          ((args.dirs_va & 15ull) == 0ull);
    const float inv_hc = 1.0f / static_cast<float>(hc);

    for (uint32_t j = 0u; j < rank; ++j) {
        const float sc = scales[j];
        if (sc == 0.0f) {
            if (tid == 0u) s_coeff[j] = 0.0f;
            continue;
        }
        G_CPTR(float) u_j = dirs + static_cast<uint64_t>(j) * H;
        float dot = 0.0f;
        if (can_vec4) {
            const uint32_t nv4 = H >> 2;
            G_CPTR(float4) u4 = reinterpret_cast<G_CPTR(float4)>(u_j);
            if constexpr (IS_F32) {
                for (uint32_t i = tid; i < nv4; i += 256u) {
                    float m0 = 0.0f, m1 = 0.0f, m2 = 0.0f, m3 = 0.0f;
                    for (uint32_t c = 0u; c < hc; ++c) {
                        G_CPTR(float4) x4 = reinterpret_cast<G_CPTR(float4)>(x_base_va + static_cast<uint64_t>(c) * row_bytes);
                        const float4 xv = x4[i];
                        m0 += xv.x;
                        m1 += xv.y;
                        m2 += xv.z;
                        m3 += xv.w;
                    }
                    const float4 uv = u4[i];
                    dot += inv_hc * (m0 * uv.x + m1 * uv.y + m2 * uv.z + m3 * uv.w);
                }
            } else {
                for (uint32_t i = tid; i < nv4; i += 256u) {
                    float m0 = 0.0f, m1 = 0.0f, m2 = 0.0f, m3 = 0.0f;
                    for (uint32_t c = 0u; c < hc; ++c) {
                        G_CPTR(uint2) x2 = reinterpret_cast<G_CPTR(uint2)>(x_base_va + static_cast<uint64_t>(c) * row_bytes);
                        const uint2 xv = x2[i];
                        float x0, x1, x2f, x3;
                        hix2_unpack_h2_word(xv.x, x0, x1);
                        hix2_unpack_h2_word(xv.y, x2f, x3);
                        m0 += x0;
                        m1 += x1;
                        m2 += x2f;
                        m3 += x3;
                    }
                    const float4 uv = u4[i];
                    dot += inv_hc * (m0 * uv.x + m1 * uv.y + m2 * uv.z + m3 * uv.w);
                }
            }
        } else {
            if constexpr (IS_F32) {
                for (uint32_t i = tid; i < H; i += 256u) {
                    float ms = 0.0f;
                    for (uint32_t c = 0u; c < hc; ++c) {
                        G_CPTR(float) x_f = reinterpret_cast<G_CPTR(float)>(x_base_va + static_cast<uint64_t>(c) * row_bytes);
                        ms += x_f[i];
                    }
                    dot += (inv_hc * ms) * u_j[i];
                }
            } else {
                for (uint32_t i = tid; i < H; i += 256u) {
                    float ms = 0.0f;
                    for (uint32_t c = 0u; c < hc; ++c) {
                        G_CPTR(uint16_t) x_h = reinterpret_cast<G_CPTR(uint16_t)>(x_base_va + static_cast<uint64_t>(c) * row_bytes);
                        ms += hix2_h_bits2f(x_h[i]);
                    }
                    dot += (inv_hc * ms) * u_j[i];
                }
            }
        }
        const float total_dot = hix2_block_sum_256_f32(dot, s_red);
        if (tid == 0u) {
            s_coeff[j] = alpha_t * sc * total_dot;
        }
    }
    __syncthreads();

    if (can_vec4) {
        const uint32_t nv4 = H >> 2;
        if constexpr (IS_F32) {
            for (uint32_t i = tid; i < nv4; i += 256u) {
                float s0 = 0.0f, s1 = 0.0f, s2 = 0.0f, s3 = 0.0f;
                for (uint32_t j = 0u; j < rank; ++j) {
                    const float coeff = s_coeff[j];
                    if (coeff != 0.0f) {
                        const float4 uv = reinterpret_cast<G_CPTR(float4)>(dirs + static_cast<uint64_t>(j) * H)[i];
                        s0 += coeff * uv.x;
                        s1 += coeff * uv.y;
                        s2 += coeff * uv.z;
                        s3 += coeff * uv.w;
                    }
                }
                for (uint32_t c = 0u; c < hc; ++c) {
                    G_PTR(float4) x4 = reinterpret_cast<G_PTR(float4)>(x_base_va + static_cast<uint64_t>(c) * row_bytes);
                    const float4 xv = x4[i];
                    x4[i] = make_float4(xv.x - s0, xv.y - s1, xv.z - s2, xv.w - s3);
                }
            }
        } else {
            for (uint32_t i = tid; i < nv4; i += 256u) {
                float s0 = 0.0f, s1 = 0.0f, s2 = 0.0f, s3 = 0.0f;
                for (uint32_t j = 0u; j < rank; ++j) {
                    const float coeff = s_coeff[j];
                    if (coeff != 0.0f) {
                        const float4 uv = reinterpret_cast<G_CPTR(float4)>(dirs + static_cast<uint64_t>(j) * H)[i];
                        s0 += coeff * uv.x;
                        s1 += coeff * uv.y;
                        s2 += coeff * uv.z;
                        s3 += coeff * uv.w;
                    }
                }
                for (uint32_t c = 0u; c < hc; ++c) {
                    G_PTR(uint2) x2 = reinterpret_cast<G_PTR(uint2)>(x_base_va + static_cast<uint64_t>(c) * row_bytes);
                    const uint2 xv = x2[i];
                    float x0, x1, x2f, x3;
                    hix2_unpack_h2_word(xv.x, x0, x1);
                    hix2_unpack_h2_word(xv.y, x2f, x3);
                    x2[i] = make_uint2(
                        hix2_pack_h2_bits(x0 - s0, x1 - s1),
                        hix2_pack_h2_bits(x2f - s2, x3 - s3));
                }
            }
        }
    } else {
        if constexpr (IS_F32) {
            for (uint32_t i = tid; i < H; i += 256u) {
                float sub = 0.0f;
                for (uint32_t j = 0u; j < rank; ++j) {
                    const float coeff = s_coeff[j];
                    if (coeff != 0.0f) {
                        sub += coeff * dirs[static_cast<uint64_t>(j) * H + i];
                    }
                }
                for (uint32_t c = 0u; c < hc; ++c) {
                    G_PTR(float) x_f = reinterpret_cast<G_PTR(float)>(x_base_va + static_cast<uint64_t>(c) * row_bytes);
                    x_f[i] -= sub;
                }
            }
        } else {
            for (uint32_t i = tid; i < H; i += 256u) {
                float sub = 0.0f;
                for (uint32_t j = 0u; j < rank; ++j) {
                    const float coeff = s_coeff[j];
                    if (coeff != 0.0f) {
                        sub += coeff * dirs[static_cast<uint64_t>(j) * H + i];
                    }
                }
                for (uint32_t c = 0u; c < hc; ++c) {
                    G_PTR(uint16_t) x_h = reinterpret_cast<G_PTR(uint16_t)>(x_base_va + static_cast<uint64_t>(c) * row_bytes);
                    x_h[i] = hix2_f2h_bits(hix2_h_bits2f(x_h[i]) - sub);
                }
            }
        }
    }
}

}  // namespace

extern "C" __global__ __launch_bounds__(256)
void hix2_qwen4_steer_add_f16(Hix2Qwen4SteerArgs args) {
    qwen4_steer_add_impl<false>(args);
}

extern "C" __global__ __launch_bounds__(256)
void hix2_qwen4_steer_add_f32(Hix2Qwen4SteerArgs args) {
    qwen4_steer_add_impl<true>(args);
}

extern "C" __global__ __launch_bounds__(256)
void hix2_qwen4_steer_project_f16(Hix2Qwen4SteerArgs args) {
    qwen4_steer_project_impl<false>(args);
}

extern "C" __global__ __launch_bounds__(256)
void hix2_qwen4_steer_project_f32(Hix2Qwen4SteerArgs args) {
    qwen4_steer_project_impl<true>(args);
}
