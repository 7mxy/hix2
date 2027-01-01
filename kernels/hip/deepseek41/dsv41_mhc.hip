// HIX2-KIR: DeepSeek-V4.1 Embed Gather, RMSNorm (1e-20), and Delayed mHC (Sinkhorn-20)
#include "hix2_abi.h"
#include "hix2_common.h"
#include "hix2_kir_math.h"
#include "hix2_kir_reduce.h"
#include "hix2_kir_sched.h"
#include "hix2_kir_ds41_gate_norm.h"

__device__ __forceinline__ float ds41_exp_f32(float x) {
    return (x < -88.0f) ? 0.0f : hw_exp2_f32(x * HIX2_LOG2E);
}

__device__ __forceinline__ float ds41_sigmoid_f32(float x) {
    return 1.0f / (1.0f + ds41_exp_f32(-x));
}

__device__ __forceinline__ void ds41_mhc_finish_gates(
    const float* s_proj,
    float r_inv,
    G_CPTR(float) base,
    G_CPTR(float) scale,
    uint32_t sinkhorn_iters,
    float hc_eps,
    G_PTR(float) out_g) {
    const float s0 = scale[0];
    const float s1 = scale[1];
    const float s2 = scale[2];

    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        const float x0 = fmaf(s_proj[i] * r_inv, s0, base[i]);
        out_g[i] = ds41_sigmoid_f32(x0) + hc_eps;
        const float x1 = fmaf(s_proj[i + 4] * r_inv, s1, base[i + 4]);
        out_g[i + 4] = 2.0f * ds41_sigmoid_f32(x1);
    }

    float comb[16];
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        float hi = -__builtin_huge_valf();
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            const int at = i * 4 + j;
            const float v = fmaf(s_proj[at + 8] * r_inv, s2, base[at + 8]);
            comb[at] = v;
            hi = fmaxf(hi, v);
        }
        float denom = 0.0f;
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            const float e = ds41_exp_f32(comb[i * 4 + j] - hi);
            comb[i * 4 + j] = e;
            denom += e;
        }
        const float inv_d = 1.0f / denom;
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            comb[i * 4 + j] = comb[i * 4 + j] * inv_d + hc_eps;
        }
    }

    for (uint32_t it = 0u; it < sinkhorn_iters; ++it) {
        if (it != 0u) {
            #pragma unroll
            for (int i = 0; i < 4; ++i) {
                const float inv_den = 1.0f / ((comb[i * 4] + comb[i * 4 + 2]) + (comb[i * 4 + 1] + comb[i * 4 + 3]) + hc_eps);
                #pragma unroll
                for (int j = 0; j < 4; ++j) comb[i * 4 + j] *= inv_den;
            }
        }
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            const float inv_den = 1.0f / ((comb[j] + comb[8 + j]) + (comb[4 + j] + comb[12 + j]) + hc_eps);
            #pragma unroll
            for (int i = 0; i < 4; ++i) comb[i * 4 + j] *= inv_den;
        }
    }
    #pragma unroll
    for (int k = 0; k < 16; ++k) out_g[8 + k] = comb[k];
}

extern "C" __global__ __launch_bounds__(256)
void hix2_ds41_embed_gather(Hix2Ds41EmbedArgs a) {
    const uint32_t m = blockIdx.x;
    if (m >= a.m_tokens) return;
    const uint32_t tok = reinterpret_cast<G_CPTR(uint32_t)>(a.ids_va)[m];
    G_CPTR(uint16_t) emb = reinterpret_cast<G_CPTR(uint16_t)>(a.embed_va) + static_cast<uint64_t>(tok) * a.hidden;
    G_PTR(uint16_t) out16 = reinterpret_cast<G_PTR(uint16_t)>(a.out_va) + static_cast<uint64_t>(m) * a.stream_count * a.hidden;
    G_PTR(float) out32 = reinterpret_cast<G_PTR(float)>(a.out_va) + static_cast<uint64_t>(m) * a.stream_count * a.hidden;
    for (uint32_t h = threadIdx.x; h < a.hidden; h += 256u) {
        const uint16_t raw = emb[h];
        const float fv = (a.embed_is_bf16 != 0u) ? hix2_bf16_bits2f(raw) : hix2_h_bits2f(raw);
        if (a.out_is_f32 != 0u) {
            for (uint32_t s = 0u; s < a.stream_count; ++s) {
                out32[static_cast<uint64_t>(s) * a.hidden + h] = fv;
            }
        } else {
            const uint16_t f16v = (a.embed_is_bf16 != 0u) ? hix2_f2h_bits(fv) : raw;
            for (uint32_t s = 0u; s < a.stream_count; ++s) {
                out16[static_cast<uint64_t>(s) * a.hidden + h] = f16v;
            }
        }
    }
}

extern "C" __global__ __launch_bounds__(256)
void hix2_ds41_rmsnorm_ordered(Hix2Ds41RmsNormArgs a) {
    hix2_kir::ds41_rmsnorm(a);
}

extern "C" __global__ __launch_bounds__(256)
void hix2_ds41_rmsnorm(Hix2Ds41RmsNormArgs a) {
    const uint32_t m = hix2_readfirst_u32(blockIdx.x);
    if (m >= a.m_tokens) return;
    const uint32_t tid = threadIdx.x;
    const uint32_t h_len = a.hidden;
    const uint32_t in_stride = (a.in_stride > 0u) ? a.in_stride : h_len;
    const uint32_t out_stride = (a.out_stride > 0u) ? a.out_stride : h_len;
    __shared__ float s_red[9];

    G_CPTR(uint16_t) x16 = reinterpret_cast<G_CPTR(uint16_t)>(a.x_va) + static_cast<uint64_t>(m) * in_stride;
    G_CPTR(float) x32 = reinterpret_cast<G_CPTR(float)>(a.x_va) + static_cast<uint64_t>(m) * in_stride;
    G_CPTR(uint16_t) w = reinterpret_cast<G_CPTR(uint16_t)>(a.w_va);
    G_PTR(uint16_t) o16 = reinterpret_cast<G_PTR(uint16_t)>(a.out_va) + static_cast<uint64_t>(m) * out_stride;
    G_PTR(float) o32 = reinterpret_cast<G_PTR(float)>(a.out_va) + static_cast<uint64_t>(m) * out_stride;

    const bool in_aligned = (a.in_is_f32 != 0u)
        ? (((a.x_va & 15ull) == 0ull) && ((in_stride & 3u) == 0u))
        : (((a.x_va & 7ull) == 0ull) && ((in_stride & 3u) == 0u));
    const bool out_aligned = (a.out_is_f32 != 0u)
        ? (((a.out_va & 15ull) == 0ull) && ((out_stride & 3u) == 0u))
        : (((a.out_va & 7ull) == 0ull) && ((out_stride & 3u) == 0u));
    const bool vec4_1pass_ok = ((h_len & 3u) == 0u) && (h_len <= 2048u) &&
                               in_aligned && out_aligned && ((a.w_va & 7ull) == 0ull);
    if (h_len == 5120u && a.in_is_f32 == 0u && a.out_is_f32 == 0u &&
        in_aligned && out_aligned && ((a.w_va & 7ull) == 0ull)) {
        hix2_kir::ds41_rmsnorm_f16_5120(a, m, tid, s_red);
        return;
    }
    if (vec4_1pass_ok) {
        const uint32_t hv = h_len >> 2;
        float4 xreg[2] = { make_float4(0.0f, 0.0f, 0.0f, 0.0f), make_float4(0.0f, 0.0f, 0.0f, 0.0f) };
        float sq = 0.0f;
        #pragma unroll
        for (uint32_t k = 0u; k < 2u; ++k) {
            const uint32_t dv = k * 256u + tid;
            if (dv < hv) {
                float v0, v1, v2, v3;
                if (a.in_is_f32 != 0u) {
                    const float4 xv = reinterpret_cast<G_CPTR(float4)>(x32)[dv];
                    v0 = xv.x; v1 = xv.y; v2 = xv.z; v3 = xv.w;
                } else {
                    const uint2 xp = reinterpret_cast<G_CPTR(uint2)>(x16)[dv];
                    hix2_kir::unpack_h2_word(xp.x, v0, v1);
                    hix2_kir::unpack_h2_word(xp.y, v2, v3);
                }
                xreg[k] = make_float4(v0, v1, v2, v3);
                sq = fmaf(v0, v0, sq);
                sq = fmaf(v1, v1, sq);
                sq = fmaf(v2, v2, sq);
                sq = fmaf(v3, v3, sq);
            }
        }
        const float inv = rsqrtf(hix2_kir::block_sum_f32<256>(sq, tid, s_red) / static_cast<float>(h_len) + a.eps);
        G_CPTR(uint2) w4 = reinterpret_cast<G_CPTR(uint2)>(w);
        #pragma unroll
        for (uint32_t k = 0u; k < 2u; ++k) {
            const uint32_t dv = k * 256u + tid;
            if (dv < hv) {
                const uint2 wp = w4[dv];
                float w0, w1, w2, w3;
                if (a.w_is_bf16 != 0u) {
                    w0 = hix2_bf16_bits2f(static_cast<uint16_t>(wp.x));
                    w1 = hix2_bf16_bits2f(static_cast<uint16_t>(wp.x >> 16));
                    w2 = hix2_bf16_bits2f(static_cast<uint16_t>(wp.y));
                    w3 = hix2_bf16_bits2f(static_cast<uint16_t>(wp.y >> 16));
                } else {
                    hix2_kir::unpack_h2_word(wp.x, w0, w1);
                    hix2_kir::unpack_h2_word(wp.y, w2, w3);
                }
                const float y0 = xreg[k].x * inv * w0;
                const float y1 = xreg[k].y * inv * w1;
                const float y2 = xreg[k].z * inv * w2;
                const float y3 = xreg[k].w * inv * w3;
                if (a.out_is_f32 != 0u) {
                    reinterpret_cast<G_PTR(float4)>(o32)[dv] = make_float4(y0, y1, y2, y3);
                } else {
                    reinterpret_cast<G_PTR(uint2)>(o16)[dv] = make_uint2(
                        hix2_kir::pack_h2_bits_rn(y0, y1),
                        hix2_kir::pack_h2_bits_rn(y2, y3));
                }
            }
        }
        return;
    }

    float sq = 0.0f;
    for (uint32_t h = tid; h < h_len; h += 256u) {
        const float v = (a.in_is_f32 != 0u) ? x32[h] : hix2_h_bits2f(x16[h]);
        sq = fmaf(v, v, sq);
    }
    const float inv = rsqrtf(hix2_kir::block_sum_f32<256>(sq, tid, s_red) / static_cast<float>(h_len) + a.eps);

    for (uint32_t h = tid; h < h_len; h += 256u) {
        const float xv = (a.in_is_f32 != 0u) ? x32[h] : hix2_h_bits2f(x16[h]);
        const float wv = (a.w_is_bf16 != 0u) ? hix2_bf16_bits2f(w[h]) : hix2_h_bits2f(w[h]);
        const float y = xv * inv * wv;
        if (a.out_is_f32 != 0u) o32[h] = y;
        else o16[h] = hix2_f2h_bits(y);
    }
}

extern "C" __global__ __launch_bounds__(256)
void hix2_ds41_mhc_gates(Hix2Ds41MhcGatesArgs a) {
    const uint32_t m = blockIdx.x;
    if (m >= a.m_tokens) return;
    const uint32_t tid = threadIdx.x;
    const uint32_t lane = tid & 31u;
    const uint32_t wave = tid >> 5;
    const uint32_t dim4 = a.hidden * 4u;

    G_CPTR(uint16_t) res16 = reinterpret_cast<G_CPTR(uint16_t)>(a.res_va) + static_cast<uint64_t>(m) * dim4;
    G_CPTR(float) res32 = reinterpret_cast<G_CPTR(float)>(a.res_va) + static_cast<uint64_t>(m) * dim4;
    G_CPTR(float) fn = reinterpret_cast<G_CPTR(float)>(a.fn_va);
    G_CPTR(float) base = reinterpret_cast<G_CPTR(float)>(a.base_va);
    G_CPTR(float) scale = reinterpret_cast<G_CPTR(float)>(a.scale_va);

    __shared__ float s_red[8][25];
    __shared__ float s_proj[24];
    __shared__ float s_inv;

    float sq = 0.0f;
    float p[24];
    #pragma unroll
    for (int i = 0; i < 24; ++i) p[i] = 0.0f;

    for (uint32_t c = tid; c < dim4; c += 256u) {
        const float v = (a.res_is_f32 != 0u) ? res32[c] : hix2_h_bits2f(res16[c]);
        sq = fmaf(v, v, sq);
        #pragma unroll
        for (int r = 0; r < 24; ++r) {
            p[r] = fmaf(v, fn[static_cast<uint64_t>(r) * dim4 + c], p[r]);
        }
    }

    sq = hix2_kir::wave_sum_f32(sq);
    if (lane == 0u) s_red[wave][24] = sq;
    #pragma unroll
    for (int r = 0; r < 24; ++r) {
        const float s = hix2_kir::wave_sum_f32(p[r]);
        if (lane == 0u) s_red[wave][r] = s;
    }
    __syncthreads();

    if (tid < 25u) {
        float tot = 0.0f;
        #pragma unroll
        for (uint32_t w = 0u; w < 8u; ++w) tot += s_red[w][tid];
        if (tid == 24u) s_inv = rsqrtf(tot / static_cast<float>(dim4) + a.rms_eps);
        else s_proj[tid] = tot;
    }
    __syncthreads();

    if (tid == 0u) {
        G_PTR(float) out_g = reinterpret_cast<G_PTR(float)>(a.out_gates_va) + static_cast<uint64_t>(m) * 24u;
        ds41_mhc_finish_gates(s_proj, s_inv, base, scale, a.sinkhorn_iters, a.hc_eps, out_g);
    }
}

// Parallel Wave32 Sinkhorn-20 finisher: all 32 lanes stay active during ds_swizzle;
// lanes 0..15 hold the 4x4 routing matrix (row i = tid >> 2, col j = tid & 3),
// lanes 0..7 compute pre/post sigmoid gates before the Sinkhorn loop.
__device__ __forceinline__ void ds41_mhc_finish_gates_wave32(
    uint32_t tid,
    float proj_lane,
    float r_inv,
    G_CPTR(float) base,
    G_CPTR(float) scale,
    uint32_t sinkhorn_iters,
    float hc_eps,
    G_PTR(float) out_g) {
    const float s0 = scale[0];
    const float s1 = scale[1];
    const float s2 = scale[2];

    if (tid < 8u) {
        const float sc_g = (tid < 4u) ? s0 : s1;
        const float x = fmaf(proj_lane * r_inv, sc_g, base[tid]);
        const float sig = ds41_sigmoid_f32(x);
        out_g[tid] = (tid < 4u) ? (sig + hc_eps) : (2.0f * sig);
    }

    const float p_comb = __shfl(proj_lane, static_cast<int>((tid < 16u) ? (8u + tid) : 8u), 32);
    const float b_comb = (tid < 16u) ? base[8u + tid] : 0.0f;
    float v = fmaf(p_comb * r_inv, s2, b_comb);

    // Initial row-wise softmax across 4-lane rows (xor 1, xor 2).
    float hi = fmaxf(v, hix2_kir::shfl_xor_f32<1>(v));
    hi = fmaxf(hi, hix2_kir::shfl_xor_f32<2>(hi));
    float e = ds41_exp_f32(v - hi);
    float rsum = e + hix2_kir::shfl_xor_f32<1>(e);
    rsum += hix2_kir::shfl_xor_f32<2>(rsum);
    v = e * (1.0f / rsum) + hc_eps;

    for (uint32_t it = 0u; it < sinkhorn_iters; ++it) {
        if (it != 0u) {
            float rs = v + hix2_kir::shfl_xor_f32<1>(v);
            rs += hix2_kir::shfl_xor_f32<2>(rs);
            v *= (1.0f / (rs + hc_eps));
        }
        float cs = v + hix2_kir::shfl_xor_f32<4>(v);
        cs += hix2_kir::shfl_xor_f32<8>(cs);
        v *= (1.0f / (cs + hc_eps));
    }
    if (tid < 16u) {
        out_g[8u + tid] = v;
    }
}

__device__ __forceinline__ void ds41_mhc_p1_vec4_loop(
    G_CPTR(uint16_t) res16,
    G_CPTR(float) res32,
    G_CPTR(float) fn,
    uint32_t dim4,
    uint32_t dim4_v,
    uint32_t cv0,
    uint32_t cv1,
    uint32_t tid,
    uint32_t res_is_f32,
    uint32_t use_slc_fn,
    float& sq,
    float (&p)[24]) {
    for (uint32_t cv = cv0 + tid; cv < cv1; cv += 128u) {
        float v0, v1, v2, v3;
        if (res_is_f32 != 0u) {
            const uint4 rv = *reinterpret_cast<G_CPTR(uint4)>(res32 + static_cast<uint64_t>(cv) * 4u);
            v0 = __uint_as_float(rv.x);
            v1 = __uint_as_float(rv.y);
            v2 = __uint_as_float(rv.z);
            v3 = __uint_as_float(rv.w);
        } else {
            const uint2 rp = *reinterpret_cast<G_CPTR(uint2)>(res16 + static_cast<uint64_t>(cv) * 4u);
            hix2_kir::unpack_h2_word(rp.x, v0, v1);
            hix2_kir::unpack_h2_word(rp.y, v2, v3);
        }
        sq = fmaf(v0, v0, fmaf(v1, v1, fmaf(v2, v2, fmaf(v3, v3, sq))));
        G_CPTR(uint4) fn_p = reinterpret_cast<G_CPTR(uint4)>(fn + static_cast<uint64_t>(cv) * 4u);
        // Batch 4 row loads at a time so LLVM keeps ~16 VGPRs in flight (<=64 total VGPRs, 4x MLP).
        #pragma unroll
        for (int grp = 0; grp < 6; ++grp) {
            uint4 fv[4];
            #pragma unroll
            for (int j = 0; j < 4; ++j) {
                fv[j] = hix2_load_uint4_slc(fn_p, use_slc_fn);
                fn_p += dim4_v;
            }
            #pragma unroll
            for (int j = 0; j < 4; ++j) {
                const int r = grp * 4 + j;
                p[r] = fmaf(v0, __uint_as_float(fv[j].x),
                       fmaf(v1, __uint_as_float(fv[j].y),
                       fmaf(v2, __uint_as_float(fv[j].z),
                       fmaf(v3, __uint_as_float(fv[j].w), p[r]))));
                asm volatile("" : "+v"(p[r]));
            }
        }
    }
}

extern "C" __global__ __launch_bounds__(128)
void hix2_ds41_mhc_gates_p1(Hix2Ds41MhcGatesSplitArgs a) {
    const uint32_t m = blockIdx.x;
    const uint32_t ch = blockIdx.y;
    if (m >= a.m_tokens || ch >= a.n_chunks) return;

    const uint32_t tid = threadIdx.x;
    const uint32_t lane = tid & 31u;
    const uint32_t wave = tid >> 5;
    const uint32_t dim4 = a.hidden * 4u;

    G_CPTR(uint16_t) res16 = reinterpret_cast<G_CPTR(uint16_t)>(a.res_va) + static_cast<uint64_t>(m) * dim4;
    G_CPTR(float) res32 = reinterpret_cast<G_CPTR(float)>(a.res_va) + static_cast<uint64_t>(m) * dim4;
    G_CPTR(float) fn = reinterpret_cast<G_CPTR(float)>(a.fn_va);

    __shared__ float s_red[4][25];
    float sq = 0.0f;
    float p[24];
    #pragma unroll
    for (int i = 0; i < 24; ++i) p[i] = 0.0f;

    const bool res_aligned = (a.res_is_f32 != 0u)
        ? ((a.res_va & 15ull) == 0ull)
        : ((a.res_va & 7ull) == 0ull);
    const bool vec4_ok = ((dim4 & 3u) == 0u) && ((a.fn_va & 15ull) == 0ull) && res_aligned;
    if (vec4_ok) {
        const uint32_t dim4_v = dim4 >> 2;
        const uint32_t q = dim4_v / a.n_chunks;
        const uint32_t rem = dim4_v % a.n_chunks;
        const uint32_t cv0 = ch * q + ((ch < rem) ? ch : rem);
        const uint32_t cv1 = cv0 + q + ((ch < rem) ? 1u : 0u);
        const uint32_t use_slc_fn = (a.m_tokens <= 1u) ? 1u : 0u;
        ds41_mhc_p1_vec4_loop(res16, res32, fn, dim4, dim4_v, cv0, cv1, tid, a.res_is_f32, use_slc_fn, sq, p);
    } else {
        const uint32_t q = dim4 / a.n_chunks;
        const uint32_t rem = dim4 % a.n_chunks;
        const uint32_t c0 = ch * q + ((ch < rem) ? ch : rem);
        const uint32_t c1 = c0 + q + ((ch < rem) ? 1u : 0u);
        for (uint32_t c = c0 + tid; c < c1; c += 128u) {
            const float v = (a.res_is_f32 != 0u) ? res32[c] : hix2_h_bits2f(res16[c]);
            sq = fmaf(v, v, sq);
            G_CPTR(float) fn_p = fn + c;
            #pragma unroll
            for (int r = 0; r < 24; ++r) {
                p[r] = fmaf(v, *fn_p, p[r]);
                fn_p += dim4;
            }
        }
    }

    sq = hix2_kir::wave_sum_f32(sq);
    if (lane == 0u) s_red[wave][24] = sq;
    #pragma unroll
    for (int r = 0; r < 24; ++r) {
        const float s = hix2_kir::wave_sum_f32(p[r]);
        if (lane == 0u) s_red[wave][r] = s;
    }
    __syncthreads();

    if (tid < 25u) {
        const float tot = (s_red[0][tid] + s_red[1][tid]) + (s_red[2][tid] + s_red[3][tid]);
        reinterpret_cast<G_PTR(float)>(a.part_va)[(static_cast<uint64_t>(m) * a.n_chunks + ch) * 25u + tid] = tot;
    }
}

// Tiled M=Tm rows/CTA split-K phase 1 for mHC gates: reads each fn row ONCE per Tm tokens
// and writes the exact existing part_va[m, n_chunks, 25] layout (so p2 stays unchanged).
// Grid: (3, n_chunks, ceil(m_tokens / Tm)), Block: (128, 1, 1).
// blockIdx.x = row-group (0..2, 8 fn rows per CTA) keeps all 3 row-groups co-scheduled on the same L2 res slice.
template <uint32_t Tm>
__device__ __forceinline__ void ds41_mhc_p1_tile_impl(Hix2Ds41MhcGatesSplitArgs a) {
    const uint32_t r_grp = blockIdx.x;
    const uint32_t ch = blockIdx.y;
    const uint32_t m_base = blockIdx.z * Tm;
    if (r_grp >= 3u || ch >= a.n_chunks || m_base >= a.m_tokens) return;

    const uint32_t tid = threadIdx.x;
    const uint32_t lane = tid & 31u;
    const uint32_t wave = tid >> 5;
    const uint32_t dim4 = a.hidden * 4u;
    const uint32_t r_base = r_grp * 8u;
    const uint32_t m_cnt = (a.m_tokens - m_base < Tm) ? (a.m_tokens - m_base) : Tm;

    G_CPTR(uint16_t) res16_b = reinterpret_cast<G_CPTR(uint16_t)>(a.res_va) + static_cast<uint64_t>(m_base) * dim4;
    G_CPTR(float) res32_b = reinterpret_cast<G_CPTR(float)>(a.res_va) + static_cast<uint64_t>(m_base) * dim4;
    G_CPTR(float) fn = reinterpret_cast<G_CPTR(float)>(a.fn_va);

    __shared__ float s_red[4][Tm][9];
    float sq[Tm];
    float p[Tm][8];
    #pragma unroll
    for (uint32_t t = 0u; t < Tm; ++t) {
        sq[t] = 0.0f;
        #pragma unroll
        for (int r = 0; r < 8; ++r) p[t][r] = 0.0f;
    }

    const bool res_aligned = (a.res_is_f32 != 0u)
        ? ((a.res_va & 15ull) == 0ull)
        : ((a.res_va & 7ull) == 0ull);
    const bool vec4_ok = ((dim4 & 3u) == 0u) && ((a.fn_va & 15ull) == 0ull) && res_aligned;
    if (vec4_ok) {
        const uint32_t dim4_v = dim4 >> 2;
        const uint32_t q = dim4_v / a.n_chunks;
        const uint32_t rem = dim4_v % a.n_chunks;
        const uint32_t cv0 = ch * q + ((ch < rem) ? ch : rem);
        const uint32_t cv1 = cv0 + q + ((ch < rem) ? 1u : 0u);
        for (uint32_t cv = cv0 + tid; cv < cv1; cv += 128u) {
            // Process fn in four 2-row groups with per-row sched fences so LLVM keeps 1 rv + 2 fv
            // live at a time (~96-112 VGPRs for Tm=8, ~64 for Tm=4) with zero spills or v_movrel.
            #pragma unroll
            for (int grp = 0; grp < 4; ++grp) {
                uint4 fv[2];
                G_CPTR(uint4) fn_p = reinterpret_cast<G_CPTR(uint4)>(
                    fn + (static_cast<uint64_t>(r_base + static_cast<uint32_t>(grp * 2)) * dim4) +
                    static_cast<uint64_t>(cv) * 4u);
                #pragma unroll
                for (int j = 0; j < 2; ++j) {
                    fv[j] = *fn_p;
                    fn_p += dim4_v;
                }
                #pragma unroll
                for (uint32_t t = 0u; t < Tm; ++t) {
                    if (t >= m_cnt) break;
                    float v0, v1, v2, v3;
                    if (a.res_is_f32 != 0u) {
                        const uint4 rv = *reinterpret_cast<G_CPTR(uint4)>(res32_b + static_cast<uint64_t>(t) * dim4 + static_cast<uint64_t>(cv) * 4u);
                        v0 = __uint_as_float(rv.x);
                        v1 = __uint_as_float(rv.y);
                        v2 = __uint_as_float(rv.z);
                        v3 = __uint_as_float(rv.w);
                    } else {
                        const uint2 rp = *reinterpret_cast<G_CPTR(uint2)>(res16_b + static_cast<uint64_t>(t) * dim4 + static_cast<uint64_t>(cv) * 4u);
                        hix2_kir::unpack_h2_word(rp.x, v0, v1);
                        hix2_kir::unpack_h2_word(rp.y, v2, v3);
                    }
                    if (grp == 0 && r_grp == 0u) {
                        sq[t] = fmaf(v0, v0, fmaf(v1, v1, fmaf(v2, v2, fmaf(v3, v3, sq[t]))));
                    }
                    #pragma unroll
                    for (int j = 0; j < 2; ++j) {
                        const int r = grp * 2 + j;
                        p[t][r] = fmaf(v0, __uint_as_float(fv[j].x),
                                  fmaf(v1, __uint_as_float(fv[j].y),
                                  fmaf(v2, __uint_as_float(fv[j].z),
                                  fmaf(v3, __uint_as_float(fv[j].w), p[t][r]))));
                        asm volatile("" : "+v"(p[t][r]));
                    }
                }
            }
        }
    } else {
        const uint32_t q = dim4 / a.n_chunks;
        const uint32_t rem = dim4 % a.n_chunks;
        const uint32_t c0 = ch * q + ((ch < rem) ? ch : rem);
        const uint32_t c1 = c0 + q + ((ch < rem) ? 1u : 0u);
        for (uint32_t c = c0 + tid; c < c1; c += 128u) {
            float fv[8];
            #pragma unroll
            for (int r = 0; r < 8; ++r) {
                fv[r] = fn[static_cast<uint64_t>(r_base + static_cast<uint32_t>(r)) * dim4 + c];
            }
            #pragma unroll
            for (uint32_t t = 0u; t < Tm; ++t) {
                if (t >= m_cnt) break;
                const float v = (a.res_is_f32 != 0u)
                    ? res32_b[static_cast<uint64_t>(t) * dim4 + c]
                    : hix2_h_bits2f(res16_b[static_cast<uint64_t>(t) * dim4 + c]);
                if (r_grp == 0u) sq[t] = fmaf(v, v, sq[t]);
                #pragma unroll
                for (int r = 0; r < 8; ++r) p[t][r] = fmaf(v, fv[r], p[t][r]);
            }
        }
    }

    #pragma unroll
    for (uint32_t t = 0u; t < Tm; ++t) {
        if (t >= m_cnt) break;
        if (r_grp == 0u) {
            const float s = hix2_kir::wave_sum_f32(sq[t]);
            if (lane == 0u) s_red[wave][t][8] = s;
        }
        #pragma unroll
        for (int r = 0; r < 8; ++r) {
            const float s = hix2_kir::wave_sum_f32(p[t][r]);
            if (lane == 0u) s_red[wave][t][r] = s;
        }
    }
    __syncthreads();
    if (tid < m_cnt * 8u) {
        const uint32_t t = tid >> 3;
        const uint32_t r = tid & 7u;
        const uint32_t m = m_base + t;
        G_PTR(float) dst = reinterpret_cast<G_PTR(float)>(a.part_va) + (static_cast<uint64_t>(m) * a.n_chunks + ch) * 25u;
        dst[r_base + r] = (s_red[0][t][r] + s_red[1][t][r]) + (s_red[2][t][r] + s_red[3][t][r]);
    } else if (r_grp == 0u && tid < m_cnt * 8u + m_cnt) {
        const uint32_t t = tid - m_cnt * 8u;
        const uint32_t m = m_base + t;
        G_PTR(float) dst = reinterpret_cast<G_PTR(float)>(a.part_va) + (static_cast<uint64_t>(m) * a.n_chunks + ch) * 25u;
        dst[24u] = (s_red[0][t][8] + s_red[1][t][8]) + (s_red[2][t][8] + s_red[3][t][8]);
    }
}

extern "C" __global__ __launch_bounds__(128)
void hix2_ds41_mhc_gates_p1_m4(Hix2Ds41MhcGatesSplitArgs a) {
    ds41_mhc_p1_tile_impl<4u>(a);
}

extern "C" __global__ __launch_bounds__(128)
void hix2_ds41_mhc_gates_p1_m8(Hix2Ds41MhcGatesSplitArgs a) {
    ds41_mhc_p1_tile_impl<8u>(a);
}

__device__ __forceinline__ uint2 ds41_load_u2_slc(G_CPTR(uint2) __restrict__ p, uint32_t use_slc) {
    if (use_slc != 0u) {
        using v2u32 = uint32_t __attribute__((ext_vector_type(2)));
        const v2u32 v = __builtin_nontemporal_load(reinterpret_cast<G_CPTR(v2u32)>(p));
        return make_uint2(v[0], v[1]);
    }
    return *p;
}

// Single-pass res_va-read-once LDS-tiled FP32 GEMM for all 24 mHC projection rows + sq.
// Grid: (1, n_chunks, ceil(m_tokens / 32)), Block: (256, 1, 1) -> BM=32 tokens/CTA, BK=32 floats.
// Thread mapping: m_l = tid >> 3 (0..31), r_grp = tid & 7 (0..7) owning rows {r_grp, r_grp+8, r_grp+16}.
// Zero wasted lanes, res_va loaded strictly 1x per chunk (12x cut vs p1_m8), fn reused 32x in LDS,
// and sq accumulated in store_lds (after k4=0..7 completes) so both global loads overlap the FMA loop.
// `a.pad0 & 1u`: stream res_va with SLC/DLC when res_bytes exceeds LLC so fn stays pinned in L2/L3.
// Writes exact part_va[m, n_chunks, 25] layout (drop-in compatible with hix2_ds41_mhc_gates_p2).
static constexpr int kDs41MhcP1MinWaves = hix2_kir::kTargetArch.has_wmma_f16 ? 1 : 12;
extern "C" __global__ __launch_bounds__(256) __attribute__((amdgpu_waves_per_eu(kDs41MhcP1MinWaves, 16)))
void hix2_ds41_mhc_gates_p1_gemm(Hix2Ds41MhcGatesSplitArgs a) {
    const uint32_t ch = blockIdx.y;
    const uint32_t m_base = blockIdx.z * 32u;
    if (ch >= a.n_chunks || m_base >= a.m_tokens) return;

    const uint32_t tid = threadIdx.x;
    const uint32_t m_l = tid >> 3;    // 0..31 (4 tokens per Wave32)
    const uint32_t r_grp = tid & 7u;  // 0..7  (8 threads per token, 3 fn rows/thread)
    const uint32_t m_g = m_base + m_l;
    const uint32_t dim4 = a.hidden * 4u;
    const uint32_t use_slc_res = a.pad0 & 1u;

    // 7,680 B total LDS (16w/SIMD on gfx1030):
    // - sRes[32][9]: stride 36 words (4 mod 32) avoids 4-way bank conflicts across Wave32 tokens.
    // - sFn[8][24]:  8 contiguous float4s across r_grp=0..7 hit all 32 banks exactly once.
    __shared__ float4 sRes[32][9];
    __shared__ float4 sFn[8][24];

    G_CPTR(uint16_t) res16 = reinterpret_cast<G_CPTR(uint16_t)>(a.res_va) + static_cast<uint64_t>(m_g) * dim4;
    G_CPTR(float) res32 = reinterpret_cast<G_CPTR(float)>(a.res_va) + static_cast<uint64_t>(m_g) * dim4;
    G_CPTR(float) fn = reinterpret_cast<G_CPTR(float)>(a.fn_va);

    const bool m_valid = (m_g < a.m_tokens);
    const bool fn_loader = (tid < 192u);
    const uint32_t f_r = tid >> 3;   // 0..23
    const uint32_t f_k4 = tid & 7u;  // 0..7

    float acc0 = 0.0f;
    float acc1 = 0.0f;
    float acc2 = 0.0f;
    float sq_acc = 0.0f;

    const bool res_aligned = (a.res_is_f32 != 0u)
        ? ((a.res_va & 15ull) == 0ull)
        : ((a.res_va & 7ull) == 0ull);
    const bool vec4_ok = ((dim4 & 3u) == 0u) && ((a.fn_va & 15ull) == 0ull) && res_aligned;

    if (vec4_ok) {
        const uint32_t dim4_v = dim4 >> 2;
        const uint32_t q = dim4_v / a.n_chunks;
        const uint32_t rem = dim4_v % a.n_chunks;
        const uint32_t cv_start = ch * q + ((ch < rem) ? ch : rem);
        const uint32_t cv_end = cv_start + q + ((ch < rem) ? 1u : 0u);
        G_CPTR(uint4) fn_v = reinterpret_cast<G_CPTR(uint4)>(fn) + static_cast<uint64_t>(f_r) * dim4_v;

        // Raw uint4 prefetch: zero dependent ALU (no f16 unpack, no sq_acc FMA) before both global
        // loads issue, so res32 and fn_v fully overlap the k4=0..7 FMA loop without vmcnt(0) stalls.
        auto prefetch_step = [&](uint32_t cv0, uint4& rv_out, uint4& fv_out) __attribute__((always_inline)) {
            const uint32_t cv_r = cv0 + r_grp;
            if (m_valid && cv_r < cv_end) {
                if (a.res_is_f32 != 0u) {
                    rv_out = hix2_load_uint4_slc(
                        reinterpret_cast<G_CPTR(uint4)>(res32) + cv_r, use_slc_res);
                } else {
                    const uint2 rp = ds41_load_u2_slc(
                        reinterpret_cast<G_CPTR(uint2)>(res16) + cv_r, use_slc_res);
                    rv_out = make_uint4(rp.x, rp.y, 0u, 0u);
                }
            } else {
                rv_out = make_uint4(0u, 0u, 0u, 0u);
            }
            const uint32_t cv_f = cv0 + f_k4;
            if (fn_loader && cv_f < cv_end) {
                fv_out = fn_v[cv_f];
            } else {
                fv_out = make_uint4(0u, 0u, 0u, 0u);
            }
        };

        auto store_lds = [&](const uint4& rv_in, const uint4& fv_in) __attribute__((always_inline)) {
            float4 rv_f;
            if (a.res_is_f32 != 0u) {
                rv_f = make_float4(
                    __uint_as_float(rv_in.x), __uint_as_float(rv_in.y),
                    __uint_as_float(rv_in.z), __uint_as_float(rv_in.w));
            } else {
                float v0, v1, v2, v3;
                hix2_kir::unpack_h2_word(rv_in.x, v0, v1);
                hix2_kir::unpack_h2_word(rv_in.y, v2, v3);
                rv_f = make_float4(v0, v1, v2, v3);
            }
            sRes[m_l][r_grp] = rv_f;
            if (fn_loader) {
                sFn[f_k4][f_r] = make_float4(
                    __uint_as_float(fv_in.x), __uint_as_float(fv_in.y),
                    __uint_as_float(fv_in.z), __uint_as_float(fv_in.w));
            }
            sq_acc = fmaf(rv_f.x, rv_f.x,
                     fmaf(rv_f.y, rv_f.y,
                     fmaf(rv_f.z, rv_f.z,
                     fmaf(rv_f.w, rv_f.w, sq_acc))));
        };

        if (cv_start < cv_end) {
            uint4 rv_pref, fv_pref;
            prefetch_step(cv_start, rv_pref, fv_pref);
            store_lds(rv_pref, fv_pref);
            __syncthreads();

            for (uint32_t cv0 = cv_start; cv0 < cv_end; cv0 += 8u) {
                const bool has_next = (cv0 + 8u < cv_end);
                if (has_next) {
                    prefetch_step(cv0 + 8u, rv_pref, fv_pref);
                }
                #pragma unroll 2
                for (int k4 = 0; k4 < 8; ++k4) {
                    const float4 xv = sRes[m_l][k4];
                    const float4 f0 = sFn[k4][r_grp];
                    const float4 f1 = sFn[k4][r_grp + 8u];
                    const float4 f2 = sFn[k4][r_grp + 16u];
                    acc0 = fmaf(xv.x, f0.x, fmaf(xv.y, f0.y, fmaf(xv.z, f0.z, fmaf(xv.w, f0.w, acc0))));
                    acc1 = fmaf(xv.x, f1.x, fmaf(xv.y, f1.y, fmaf(xv.z, f1.z, fmaf(xv.w, f1.w, acc1))));
                    acc2 = fmaf(xv.x, f2.x, fmaf(xv.y, f2.y, fmaf(xv.z, f2.z, fmaf(xv.w, f2.w, acc2))));
                }
                if (has_next) {
                    __syncthreads();
                    store_lds(rv_pref, fv_pref);
                    __syncthreads();
                }
            }
        }
    } else {
        const uint32_t q = dim4 / a.n_chunks;
        const uint32_t rem = dim4 % a.n_chunks;
        const uint32_t c_start = ch * q + ((ch < rem) ? ch : rem);
        const uint32_t c_end = c_start + q + ((ch < rem) ? 1u : 0u);
        for (uint32_t c0 = c_start; c0 < c_end; c0 += 32u) {
            const uint32_t cr = c0 + r_grp * 4u;
            float rv[4] = { 0.0f, 0.0f, 0.0f, 0.0f };
            if (m_valid) {
                #pragma unroll
                for (uint32_t j = 0u; j < 4u; ++j) {
                    const uint32_t cc = cr + j;
                    if (cc < c_end) {
                        const float v = (a.res_is_f32 != 0u) ? res32[cc] : hix2_h_bits2f(res16[cc]);
                        rv[j] = v;
                        sq_acc = fmaf(v, v, sq_acc);
                    }
                }
            }
            sRes[m_l][r_grp] = make_float4(rv[0], rv[1], rv[2], rv[3]);
            if (fn_loader) {
                const uint32_t cf = c0 + f_k4 * 4u;
                float fv[4] = { 0.0f, 0.0f, 0.0f, 0.0f };
                G_CPTR(float) frow = fn + static_cast<uint64_t>(f_r) * dim4;
                #pragma unroll
                for (uint32_t j = 0u; j < 4u; ++j) {
                    const uint32_t cc = cf + j;
                    if (cc < c_end) fv[j] = frow[cc];
                }
                sFn[f_k4][f_r] = make_float4(fv[0], fv[1], fv[2], fv[3]);
            }
            __syncthreads();
            #pragma unroll 2
            for (int k4 = 0; k4 < 8; ++k4) {
                const float4 xv = sRes[m_l][k4];
                const float4 f0 = sFn[k4][r_grp];
                const float4 f1 = sFn[k4][r_grp + 8u];
                const float4 f2 = sFn[k4][r_grp + 16u];
                acc0 = fmaf(xv.x, f0.x, fmaf(xv.y, f0.y, fmaf(xv.z, f0.z, fmaf(xv.w, f0.w, acc0))));
                acc1 = fmaf(xv.x, f1.x, fmaf(xv.y, f1.y, fmaf(xv.z, f1.z, fmaf(xv.w, f1.w, acc1))));
                acc2 = fmaf(xv.x, f2.x, fmaf(xv.y, f2.y, fmaf(xv.z, f2.z, fmaf(xv.w, f2.w, acc2))));
            }
            __syncthreads();
        }
    }

    // Reduce sq_acc across the 8 lanes belonging to token m_l (zero LDS, zero barriers).
    sq_acc += hix2_kir::shfl_xor_f32<1>(sq_acc);
    sq_acc += hix2_kir::shfl_xor_f32<2>(sq_acc);
    sq_acc += hix2_kir::shfl_xor_f32<4>(sq_acc);

    if (m_valid) {
        G_PTR(float) dst = reinterpret_cast<G_PTR(float)>(a.part_va) +
                           (static_cast<uint64_t>(m_g) * a.n_chunks + ch) * 25u;
        dst[r_grp] = acc0;
        dst[r_grp + 8u] = acc1;
        dst[r_grp + 16u] = acc2;
        if (r_grp == 0u) dst[24u] = sq_acc;
    }
}

// Single-pass fused mHC gate projection partial (p1) + pre_mix: partitions `n_chunks` along
// `hidden` (instead of `4*hidden`) so each CTA reads all 4 residual streams `[m, 0..3, d]`
// exactly once, producing both `part_va[m, ch, 0..24]` (compatible with `hix2_ds41_mhc_gates_p2`)
// and `out_va[m, d]`. Eliminates the separate `mhc_pre_mix` kernel and halves `res_va` HBM reads.
extern "C" __global__ __launch_bounds__(128)
void hix2_ds41_mhc_gates_p1_pre_mix(Hix2Ds41MhcGatesPreMixArgs a) {
    const uint32_t m = blockIdx.x;
    const uint32_t ch = blockIdx.y;
    if (m >= a.m_tokens || ch >= a.n_chunks) return;

    const uint32_t tid = threadIdx.x;
    const uint32_t lane = tid & 31u;
    const uint32_t wave = tid >> 5;
    const uint32_t h = a.hidden;
    const uint32_t dim4 = h * 4u;
    const bool res_f32 = (a.io_flags & 1u) != 0u;
    const bool out_f32 = (a.io_flags & 2u) != 0u;
    const bool use_prev = (a.has_prev != 0u) && (a.prev_gates_va != 0ull);

    G_CPTR(uint16_t) res16 = reinterpret_cast<G_CPTR(uint16_t)>(a.res_va) + static_cast<uint64_t>(m) * dim4;
    G_CPTR(float) res32 = reinterpret_cast<G_CPTR(float)>(a.res_va) + static_cast<uint64_t>(m) * dim4;
    G_CPTR(float) fn = reinterpret_cast<G_CPTR(float)>(a.fn_va);
    G_CPTR(float) prev_g = use_prev
        ? (reinterpret_cast<G_CPTR(float)>(a.prev_gates_va) + static_cast<uint64_t>(m) * 24u)
        : nullptr;
    G_PTR(uint16_t) out16 = reinterpret_cast<G_PTR(uint16_t)>(a.out_va) + static_cast<uint64_t>(m) * h;
    G_PTR(float) out32 = reinterpret_cast<G_PTR(float)>(a.out_va) + static_cast<uint64_t>(m) * h;

    __shared__ float s_red[4][25];
    float sq = 0.0f;
    float p[24];
    #pragma unroll
    for (int i = 0; i < 24; ++i) p[i] = 0.0f;

    const bool res_aligned = res_f32 ? ((a.res_va & 15ull) == 0ull) : ((a.res_va & 7ull) == 0ull);
    const bool out_aligned = out_f32 ? ((a.out_va & 15ull) == 0ull) : ((a.out_va & 7ull) == 0ull);
    const bool vec4_ok = ((h & 3u) == 0u) && ((a.fn_va & 15ull) == 0ull) && res_aligned && out_aligned;

    if (vec4_ok) {
        const uint32_t h_v = h >> 2;
        const uint32_t dim4_v = dim4 >> 2;
        const uint32_t q = h_v / a.n_chunks;
        const uint32_t rem = h_v % a.n_chunks;
        const uint32_t dv0 = ch * q + ((ch < rem) ? ch : rem);
        const uint32_t dv1 = dv0 + q + ((ch < rem) ? 1u : 0u);
        const uint32_t use_slc_fn = (a.m_tokens <= 1u) ? 1u : 0u;

        const uint32_t span = dv1 - dv0;
        if (span <= 32u) {
            // Stream-parallel across all 4 waves (avoids 3/4 dead waves when H/4/n_chunks <= 32, e.g. 5120/4/64=20).
            __shared__ float4 s_mix[4][32];
            const uint32_t s = wave;
            const bool active = (lane < span);
            if (active) {
                const uint32_t dv = dv0 + lane;
                const uint32_t cv = s * h_v + dv;
                float v0, v1, v2, v3;
                if (res_f32) {
                    const uint4 rv = *reinterpret_cast<G_CPTR(uint4)>(res32 + static_cast<uint64_t>(cv) * 4u);
                    v0 = __uint_as_float(rv.x);
                    v1 = __uint_as_float(rv.y);
                    v2 = __uint_as_float(rv.z);
                    v3 = __uint_as_float(rv.w);
                } else {
                    const uint2 rp = *reinterpret_cast<G_CPTR(uint2)>(res16 + static_cast<uint64_t>(cv) * 4u);
                    hix2_kir::unpack_h2_word(rp.x, v0, v1);
                    hix2_kir::unpack_h2_word(rp.y, v2, v3);
                }
                sq = fmaf(v0, v0, fmaf(v1, v1, fmaf(v2, v2, fmaf(v3, v3, 0.0f))));
                const float gs = use_prev ? prev_g[s] : ((s == 0u) ? 1.0f : 0.0f);
                s_mix[s][lane] = make_float4(gs * v0, gs * v1, gs * v2, gs * v3);

                G_CPTR(uint4) fn_p = reinterpret_cast<G_CPTR(uint4)>(fn + static_cast<uint64_t>(cv) * 4u);
                #pragma unroll
                for (int grp = 0; grp < 12; ++grp) {
                    uint4 fv[2];
                    #pragma unroll
                    for (int j = 0; j < 2; ++j) {
                        fv[j] = hix2_load_uint4_slc(fn_p, use_slc_fn);
                        fn_p += dim4_v;
                    }
                    #pragma unroll
                    for (int j = 0; j < 2; ++j) {
                        const int r = grp * 2 + j;
                        p[r] = fmaf(v0, __uint_as_float(fv[j].x),
                               fmaf(v1, __uint_as_float(fv[j].y),
                               fmaf(v2, __uint_as_float(fv[j].z),
                               fmaf(v3, __uint_as_float(fv[j].w), p[r]))));
                        asm volatile("" : "+v"(p[r]));
                    }
                }
            }
            sq = hix2_kir::wave_sum_f32(sq);
            if (lane == 0u) s_red[wave][24] = sq;
            #pragma unroll
            for (int r = 0; r < 24; ++r) {
                const float sm = hix2_kir::wave_sum_f32(p[r]);
                if (lane == 0u) s_red[wave][r] = sm;
            }
            __syncthreads();
            if (wave == 0u && active) {
                const float4 m0 = s_mix[0][lane];
                const float4 m1 = s_mix[1][lane];
                const float4 m2 = s_mix[2][lane];
                const float4 m3 = s_mix[3][lane];
                const float mix0 = ((m0.x + m1.x) + m2.x) + m3.x;
                const float mix1 = ((m0.y + m1.y) + m2.y) + m3.y;
                const float mix2 = ((m0.z + m1.z) + m2.z) + m3.z;
                const float mix3 = ((m0.w + m1.w) + m2.w) + m3.w;
                const uint32_t dv = dv0 + lane;
                if (out_f32) {
                    reinterpret_cast<G_PTR(float4)>(out32)[dv] = make_float4(mix0, mix1, mix2, mix3);
                } else {
                    reinterpret_cast<G_PTR(uint2)>(out16)[dv] = make_uint2(
                        hix2_kir::pack_h2_bits_rn(mix0, mix1),
                        hix2_kir::pack_h2_bits_rn(mix2, mix3));
                }
            }
            if (tid < 25u) {
                const float tot = (s_red[0][tid] + s_red[1][tid]) + (s_red[2][tid] + s_red[3][tid]);
                reinterpret_cast<G_PTR(float)>(a.part_va)[(static_cast<uint64_t>(m) * a.n_chunks + ch) * 25u + tid] = tot;
            }
            return;
        }
        for (uint32_t dv = dv0 + tid; dv < dv1; dv += 128u) {
            float mix0 = 0.0f, mix1 = 0.0f, mix2 = 0.0f, mix3 = 0.0f;
            #pragma nounroll
            for (uint32_t s = 0u; s < 4u; ++s) {
                const uint32_t cv = s * h_v + dv;
                float v0, v1, v2, v3;
                if (res_f32) {
                    const uint4 rv = *reinterpret_cast<G_CPTR(uint4)>(res32 + static_cast<uint64_t>(cv) * 4u);
                    v0 = __uint_as_float(rv.x);
                    v1 = __uint_as_float(rv.y);
                    v2 = __uint_as_float(rv.z);
                    v3 = __uint_as_float(rv.w);
                } else {
                    const uint2 rp = *reinterpret_cast<G_CPTR(uint2)>(res16 + static_cast<uint64_t>(cv) * 4u);
                    hix2_kir::unpack_h2_word(rp.x, v0, v1);
                    hix2_kir::unpack_h2_word(rp.y, v2, v3);
                }
                sq = fmaf(v0, v0, fmaf(v1, v1, fmaf(v2, v2, fmaf(v3, v3, sq))));
                const float gs = use_prev ? prev_g[s] : ((s == 0u) ? 1.0f : 0.0f);
                mix0 = fmaf(gs, v0, mix0);
                mix1 = fmaf(gs, v1, mix1);
                mix2 = fmaf(gs, v2, mix2);
                mix3 = fmaf(gs, v3, mix3);

                G_CPTR(uint4) fn_p = reinterpret_cast<G_CPTR(uint4)>(fn + static_cast<uint64_t>(cv) * 4u);
                #pragma unroll
                for (int grp = 0; grp < 12; ++grp) {
                    uint4 fv[2];
                    #pragma unroll
                    for (int j = 0; j < 2; ++j) {
                        fv[j] = hix2_load_uint4_slc(fn_p, use_slc_fn);
                        fn_p += dim4_v;
                    }
                    #pragma unroll
                    for (int j = 0; j < 2; ++j) {
                        const int r = grp * 2 + j;
                        p[r] = fmaf(v0, __uint_as_float(fv[j].x),
                               fmaf(v1, __uint_as_float(fv[j].y),
                               fmaf(v2, __uint_as_float(fv[j].z),
                               fmaf(v3, __uint_as_float(fv[j].w), p[r]))));
                        asm volatile("" : "+v"(p[r]));
                    }
                }
            }
            if (out_f32) {
                reinterpret_cast<G_PTR(float4)>(out32)[dv] = make_float4(mix0, mix1, mix2, mix3);
            } else {
                reinterpret_cast<G_PTR(uint2)>(out16)[dv] = make_uint2(
                    hix2_kir::pack_h2_bits_rn(mix0, mix1),
                    hix2_kir::pack_h2_bits_rn(mix2, mix3));
            }
        }
    } else {
        const uint32_t q = h / a.n_chunks;
        const uint32_t rem = h % a.n_chunks;
        const uint32_t d0 = ch * q + ((ch < rem) ? ch : rem);
        const uint32_t d1 = d0 + q + ((ch < rem) ? 1u : 0u);
        for (uint32_t d = d0 + tid; d < d1; d += 128u) {
            float mix = 0.0f;
            #pragma nounroll
            for (uint32_t s = 0u; s < 4u; ++s) {
                const uint32_t c = s * h + d;
                const float v = res_f32 ? res32[c] : hix2_h_bits2f(res16[c]);
                sq = fmaf(v, v, sq);
                const float gs = use_prev ? prev_g[s] : ((s == 0u) ? 1.0f : 0.0f);
                mix = fmaf(gs, v, mix);
                G_CPTR(float) fn_p = fn + c;
                #pragma unroll
                for (int r = 0; r < 24; ++r) {
                    p[r] = fmaf(v, *fn_p, p[r]);
                    fn_p += dim4;
                }
            }
            if (out_f32) out32[d] = mix;
            else out16[d] = hix2_f2h_bits(mix);
        }
    }

    sq = hix2_kir::wave_sum_f32(sq);
    if (lane == 0u) s_red[wave][24] = sq;
    #pragma unroll
    for (int r = 0; r < 24; ++r) {
        const float s = hix2_kir::wave_sum_f32(p[r]);
        if (lane == 0u) s_red[wave][r] = s;
    }
    __syncthreads();

    if (tid < 25u) {
        const float tot = (s_red[0][tid] + s_red[1][tid]) + (s_red[2][tid] + s_red[3][tid]);
        reinterpret_cast<G_PTR(float)>(a.part_va)[(static_cast<uint64_t>(m) * a.n_chunks + ch) * 25u + tid] = tot;
    }
}

extern "C" __global__ __launch_bounds__(32)
void hix2_ds41_mhc_gates_p2(Hix2Ds41MhcGatesSplitArgs a) {
    const uint32_t m = blockIdx.x;
    if (m >= a.m_tokens) return;
    const uint32_t tid = threadIdx.x;
    const uint32_t dim4 = a.hidden * 4u;

    G_CPTR(float) part = reinterpret_cast<G_CPTR(float)>(a.part_va) + static_cast<uint64_t>(m) * a.n_chunks * 25u;
    float tot = 0.0f;
    if (tid < 25u) {
        uint32_t ch = 0u;
        float t0 = 0.0f, t1 = 0.0f, t2 = 0.0f, t3 = 0.0f;
        const uint32_t n4 = a.n_chunks & ~3u;
        for (; ch < n4; ch += 4u) {
            t0 += part[(ch + 0u) * 25u + tid];
            t1 += part[(ch + 1u) * 25u + tid];
            t2 += part[(ch + 2u) * 25u + tid];
            t3 += part[(ch + 3u) * 25u + tid];
        }
        tot = (t0 + t1) + (t2 + t3);
        for (; ch < a.n_chunks; ++ch) {
            tot += part[ch * 25u + tid];
        }
    }
    const float tot_sq = __shfl(tot, 24, 32);
    const float r_inv = rsqrtf(tot_sq / static_cast<float>(dim4) + a.rms_eps);

    G_CPTR(float) base = reinterpret_cast<G_CPTR(float)>(a.base_va);
    G_CPTR(float) scale = reinterpret_cast<G_CPTR(float)>(a.scale_va);
    G_PTR(float) out_g = reinterpret_cast<G_PTR(float)>(a.out_gates_va) + static_cast<uint64_t>(m) * 24u;
    ds41_mhc_finish_gates_wave32(tid, tot, r_inv, base, scale, a.sinkhorn_iters, a.hc_eps, out_g);
}

extern "C" __global__ __launch_bounds__(256)
void hix2_ds41_mhc_pre_mix(Hix2Ds41MhcPreMixArgs a) {
    const uint32_t m = hix2_readfirst_u32(blockIdx.x);
    if (m >= a.m_tokens) return;
    const uint32_t h = a.hidden;
    const bool res_f32 = (a.io_flags & 1u) != 0u;
    const bool out_f32 = (a.io_flags & 2u) != 0u;
    const bool use_prev = (a.has_prev != 0u) && (a.prev_gates_va != 0ull);
    const uint64_t row_res = static_cast<uint64_t>(m) * 4u * h;
    const uint64_t row_out = static_cast<uint64_t>(m) * h;
    G_CPTR(uint16_t) res16 = reinterpret_cast<G_CPTR(uint16_t)>(a.res_va) + row_res;
    G_CPTR(float) res32 = reinterpret_cast<G_CPTR(float)>(a.res_va) + row_res;
    G_PTR(uint16_t) out16 = reinterpret_cast<G_PTR(uint16_t)>(a.out_va) + row_out;
    G_PTR(float) out32 = reinterpret_cast<G_PTR(float)>(a.out_va) + row_out;

    const bool res_aligned = res_f32 ? ((a.res_va & 15ull) == 0ull) : ((a.res_va & 7ull) == 0ull);
    const bool out_aligned = out_f32 ? ((a.out_va & 15ull) == 0ull) : ((a.out_va & 7ull) == 0ull);
    const bool g_aligned = !use_prev || ((a.prev_gates_va & 15ull) == 0ull);
    const bool vec4_ok = ((h & 3u) == 0u) && res_aligned && out_aligned && g_aligned;

    if (vec4_ok) {
        const uint32_t h_v = h >> 2;
        const uint32_t stride_v = gridDim.y * 256u;
        float g0 = 1.0f, g1 = 0.0f, g2 = 0.0f, g3 = 0.0f;
        if (use_prev) {
            const float4 gv = *reinterpret_cast<G_CPTR(float4)>(
                reinterpret_cast<G_CPTR(float)>(a.prev_gates_va) + static_cast<uint64_t>(m) * 24u);
            g0 = gv.x;
            g1 = gv.y;
            g2 = gv.z;
            g3 = gv.w;
        }
        for (uint32_t dv = blockIdx.y * 256u + threadIdx.x; dv < h_v; dv += stride_v) {
            float s0 = 0.0f, s1 = 0.0f, s2 = 0.0f, s3 = 0.0f;
            if (!use_prev) {
                if (res_f32) {
                    const float4 rv = *reinterpret_cast<G_CPTR(float4)>(res32 + static_cast<uint64_t>(dv) * 4u);
                    s0 = rv.x; s1 = rv.y; s2 = rv.z; s3 = rv.w;
                } else {
                    const uint2 rp = *reinterpret_cast<G_CPTR(uint2)>(res16 + static_cast<uint64_t>(dv) * 4u);
                    hix2_kir::unpack_h2_word(rp.x, s0, s1);
                    hix2_kir::unpack_h2_word(rp.y, s2, s3);
                }
            } else {
                const float gs[4] = { g0, g1, g2, g3 };
                #pragma unroll
                for (uint32_t i = 0u; i < 4u; ++i) {
                    const uint64_t cv = static_cast<uint64_t>(i) * h_v + dv;
                    float v0, v1, v2, v3;
                    if (res_f32) {
                        const float4 rv = *reinterpret_cast<G_CPTR(float4)>(res32 + cv * 4u);
                        v0 = rv.x; v1 = rv.y; v2 = rv.z; v3 = rv.w;
                    } else {
                        const uint2 rp = *reinterpret_cast<G_CPTR(uint2)>(res16 + cv * 4u);
                        hix2_kir::unpack_h2_word(rp.x, v0, v1);
                        hix2_kir::unpack_h2_word(rp.y, v2, v3);
                    }
                    s0 = fmaf(gs[i], v0, s0);
                    s1 = fmaf(gs[i], v1, s1);
                    s2 = fmaf(gs[i], v2, s2);
                    s3 = fmaf(gs[i], v3, s3);
                }
            }
            if (out_f32) {
                reinterpret_cast<G_PTR(float4)>(out32)[dv] = make_float4(s0, s1, s2, s3);
            } else {
                reinterpret_cast<G_PTR(uint2)>(out16)[dv] = make_uint2(
                    hix2_kir::pack_h2_bits_rn(s0, s1),
                    hix2_kir::pack_h2_bits_rn(s2, s3));
            }
        }
        return;
    }

    const uint32_t stride = gridDim.y * 256u;
    for (uint32_t d = blockIdx.y * 256u + threadIdx.x; d < h; d += stride) {
        float sum = 0.0f;
        if (!use_prev) {
            sum = res_f32 ? res32[d] : hix2_h_bits2f(res16[d]);
        } else {
            G_CPTR(float) g = reinterpret_cast<G_CPTR(float)>(a.prev_gates_va) + static_cast<uint64_t>(m) * 24u;
            #pragma unroll
            for (uint32_t i = 0u; i < 4u; ++i) {
                const float rv = res_f32 ? res32[static_cast<uint64_t>(i) * h + d]
                                         : hix2_h_bits2f(res16[static_cast<uint64_t>(i) * h + d]);
                sum = fmaf(g[i], rv, sum);
            }
        }
        if (out_f32) out32[d] = sum;
        else out16[d] = hix2_f2h_bits(sum);
    }
}

extern "C" __global__ __launch_bounds__(256, 8)
void hix2_ds41_mhc_combine(Hix2Ds41MhcCombineArgs a) {
    const uint32_t m = hix2_readfirst_u32(blockIdx.x);
    if (m >= a.m_tokens) return;
    const uint32_t h = a.hidden;
    const bool res_f32 = (a.res_is_f32 != 0u);
    const uint64_t row_res = static_cast<uint64_t>(m) * 4u * h;
    const uint64_t row_d = static_cast<uint64_t>(m) * h;
    G_PTR(uint16_t) res16 = reinterpret_cast<G_PTR(uint16_t)>(a.res_va) + row_res;
    G_PTR(float) res32 = reinterpret_cast<G_PTR(float)>(a.res_va) + row_res;
    G_CPTR(uint16_t) del16 = reinterpret_cast<G_CPTR(uint16_t)>(a.delta_va) + row_d;
    G_CPTR(float) g = reinterpret_cast<G_CPTR(float)>(a.gates_va) + static_cast<uint64_t>(m) * 24u;

    const bool res_aligned = (a.res_va & 15ull) == 0ull;
    const bool vec4_f32_ok = res_f32 && ((h & 3u) == 0u) && res_aligned && ((a.delta_va & 7ull) == 0ull) && ((a.gates_va & 15ull) == 0ull);
    const bool vec8_f16_ok = !res_f32 && ((h & 7u) == 0u) && res_aligned && ((a.delta_va & 15ull) == 0ull) && ((a.gates_va & 15ull) == 0ull);
    const bool res_aligned2 = res_f32 ? ((a.res_va & 7ull) == 0ull) : ((a.res_va & 3ull) == 0ull);
    const bool vec2_ok = ((h & 1u) == 0u) && res_aligned2 && ((a.delta_va & 3ull) == 0ull) && ((a.gates_va & 15ull) == 0ull);

    if (vec4_f32_ok || vec8_f16_ok || vec2_ok) {
        const uint32_t stride_tid = gridDim.y * 256u;
        // Hoist all 20 post+comb gates into uniform SGPRs (one float4 at a time -> <= 4 temp VGPRs).
        const auto rf_f32 = [](float x) __attribute__((always_inline)) -> float {
            return __builtin_bit_cast(float, hix2_readfirst_u32(__builtin_bit_cast(uint32_t, x)));
        };
        float gpj[4], c0j[4], c1j[4], c2j[4], c3j[4];
        {
            const float4 gp = *reinterpret_cast<G_CPTR(float4)>(g + 4u);
            gpj[0] = rf_f32(gp.x); gpj[1] = rf_f32(gp.y); gpj[2] = rf_f32(gp.z); gpj[3] = rf_f32(gp.w);
        }
        {
            const float4 gc = *reinterpret_cast<G_CPTR(float4)>(g + 8u);
            c0j[0] = rf_f32(gc.x); c0j[1] = rf_f32(gc.y); c0j[2] = rf_f32(gc.z); c0j[3] = rf_f32(gc.w);
        }
        {
            const float4 gc = *reinterpret_cast<G_CPTR(float4)>(g + 12u);
            c1j[0] = rf_f32(gc.x); c1j[1] = rf_f32(gc.y); c1j[2] = rf_f32(gc.z); c1j[3] = rf_f32(gc.w);
        }
        {
            const float4 gc = *reinterpret_cast<G_CPTR(float4)>(g + 16u);
            c2j[0] = rf_f32(gc.x); c2j[1] = rf_f32(gc.y); c2j[2] = rf_f32(gc.z); c2j[3] = rf_f32(gc.w);
        }
        {
            const float4 gc = *reinterpret_cast<G_CPTR(float4)>(g + 20u);
            c3j[0] = rf_f32(gc.x); c3j[1] = rf_f32(gc.y); c3j[2] = rf_f32(gc.z); c3j[3] = rf_f32(gc.w);
        }

        if (vec4_f32_ok) {
            const uint32_t h_v = h >> 2;
            G_CPTR(uint2) dp_ptr = reinterpret_cast<G_CPTR(uint2)>(del16);
            G_PTR(float4) rp_base = reinterpret_cast<G_PTR(float4)>(res32);
            for (uint32_t dv = blockIdx.y * 256u + threadIdx.x; dv < h_v; dv += stride_tid) {
                const uint2 dp = dp_ptr[dv];
                G_PTR(float4) rp = rp_base + dv;
                const float4 v0 = rp[0u * h_v];
                const float4 v1 = rp[1u * h_v];
                const float4 v2 = rp[2u * h_v];
                const float4 v3 = rp[3u * h_v];
                float d0, d1, d2, d3;
                hix2_kir::unpack_h2_word(dp.x, d0, d1);
                hix2_kir::unpack_h2_word(dp.y, d2, d3);
                #pragma unroll
                for (uint32_t j = 0u; j < 4u; ++j) {
                    const float o0 = fmaf(c3j[j], v3.x, fmaf(c2j[j], v2.x, fmaf(c1j[j], v1.x, fmaf(c0j[j], v0.x, gpj[j] * d0))));
                    const float o1 = fmaf(c3j[j], v3.y, fmaf(c2j[j], v2.y, fmaf(c1j[j], v1.y, fmaf(c0j[j], v0.y, gpj[j] * d1))));
                    const float o2 = fmaf(c3j[j], v3.z, fmaf(c2j[j], v2.z, fmaf(c1j[j], v1.z, fmaf(c0j[j], v0.z, gpj[j] * d2))));
                    const float o3 = fmaf(c3j[j], v3.w, fmaf(c2j[j], v2.w, fmaf(c1j[j], v1.w, fmaf(c0j[j], v0.w, gpj[j] * d3))));
                    rp[j * h_v] = make_float4(o0, o1, o2, o3);
                }
            }
            return;
        }
        if (vec8_f16_ok) {
            const uint32_t h_v = h >> 3;
            G_CPTR(uint4) dp_ptr = reinterpret_cast<G_CPTR(uint4)>(del16);
            G_PTR(uint4) rp_base = reinterpret_cast<G_PTR(uint4)>(res16);
            for (uint32_t dv = blockIdx.y * 256u + threadIdx.x; dv < h_v; dv += stride_tid) {
                const uint4 dp = dp_ptr[dv];
                G_PTR(uint4) rp = rp_base + dv;
                const uint4 v0 = rp[0u * h_v];
                const uint4 v1 = rp[1u * h_v];
                const uint4 v2 = rp[2u * h_v];
                const uint4 v3 = rp[3u * h_v];
                const auto comb_h2 = [&](uint32_t r0w, uint32_t r1w, uint32_t r2w, uint32_t r3w, uint32_t dw, uint32_t j) __attribute__((always_inline)) -> uint32_t {
                    float a0, a1, b0, b1, e0, e1, f0, f1, dd0, dd1;
                    hix2_kir::unpack_h2_word(r0w, a0, a1);
                    hix2_kir::unpack_h2_word(r1w, b0, b1);
                    hix2_kir::unpack_h2_word(r2w, e0, e1);
                    hix2_kir::unpack_h2_word(r3w, f0, f1);
                    hix2_kir::unpack_h2_word(dw, dd0, dd1);
                    const float o0 = fmaf(c3j[j], f0, fmaf(c2j[j], e0, fmaf(c1j[j], b0, fmaf(c0j[j], a0, gpj[j] * dd0))));
                    const float o1 = fmaf(c3j[j], f1, fmaf(c2j[j], e1, fmaf(c1j[j], b1, fmaf(c0j[j], a1, gpj[j] * dd1))));
                    return hix2_kir::pack_h2_bits_rn(o0, o1);
                };
                #pragma unroll
                for (uint32_t j = 0u; j < 4u; ++j) {
                    const uint4 out = make_uint4(
                        comb_h2(v0.x, v1.x, v2.x, v3.x, dp.x, j),
                        comb_h2(v0.y, v1.y, v2.y, v3.y, dp.y, j),
                        comb_h2(v0.z, v1.z, v2.z, v3.z, dp.z, j),
                        comb_h2(v0.w, v1.w, v2.w, v3.w, dp.w, j));
                    rp[j * h_v] = out;
                }
            }
            return;
        }

        const uint32_t h_v = h >> 1;
        for (uint32_t dv = blockIdx.y * 256u + threadIdx.x; dv < h_v; dv += stride_tid) {
            const uint32_t dp = reinterpret_cast<G_CPTR(uint32_t)>(del16)[dv];
            float d0, d1;
            hix2_kir::unpack_h2_word(dp, d0, d1);
            if (res_f32) {
                G_PTR(float2) rp = reinterpret_cast<G_PTR(float2)>(res32) + dv;
                const float2 v0 = rp[0u * h_v];
                const float2 v1 = rp[1u * h_v];
                const float2 v2 = rp[2u * h_v];
                const float2 v3 = rp[3u * h_v];
                #pragma unroll
                for (uint32_t j = 0u; j < 4u; ++j) {
                    const float o0 = fmaf(c3j[j], v3.x, fmaf(c2j[j], v2.x, fmaf(c1j[j], v1.x, fmaf(c0j[j], v0.x, gpj[j] * d0))));
                    const float o1 = fmaf(c3j[j], v3.y, fmaf(c2j[j], v2.y, fmaf(c1j[j], v1.y, fmaf(c0j[j], v0.y, gpj[j] * d1))));
                    rp[j * h_v] = make_float2(o0, o1);
                }
            } else {
                G_PTR(uint32_t) rp = reinterpret_cast<G_PTR(uint32_t)>(res16) + dv;
                float r0[2], r1[2], r2[2], r3[2];
                hix2_kir::unpack_h2_word(rp[0u * h_v], r0[0], r0[1]);
                hix2_kir::unpack_h2_word(rp[1u * h_v], r1[0], r1[1]);
                hix2_kir::unpack_h2_word(rp[2u * h_v], r2[0], r2[1]);
                hix2_kir::unpack_h2_word(rp[3u * h_v], r3[0], r3[1]);
                #pragma unroll
                for (uint32_t j = 0u; j < 4u; ++j) {
                    const float a0 = fmaf(c3j[j], r3[0], fmaf(c2j[j], r2[0], fmaf(c1j[j], r1[0], fmaf(c0j[j], r0[0], gpj[j] * d0))));
                    const float a1 = fmaf(c3j[j], r3[1], fmaf(c2j[j], r2[1], fmaf(c1j[j], r1[1], fmaf(c0j[j], r0[1], gpj[j] * d1))));
                    rp[j * h_v] = hix2_kir::pack_h2_bits_rn(a0, a1);
                }
            }
        }
        return;
    }

    const uint32_t stride = gridDim.y * 256u;
    for (uint32_t d = blockIdx.y * 256u + threadIdx.x; d < h; d += stride) {
        const float dv = hix2_h_bits2f(del16[d]);
        float old_r[4];
        #pragma unroll
        for (uint32_t i = 0u; i < 4u; ++i) {
            old_r[i] = res_f32 ? res32[static_cast<uint64_t>(i) * h + d]
                               : hix2_h_bits2f(res16[static_cast<uint64_t>(i) * h + d]);
        }
        #pragma unroll
        for (uint32_t j = 0u; j < 4u; ++j) {
            float acc = g[4u + j] * dv;
            #pragma unroll
            for (uint32_t i = 0u; i < 4u; ++i) {
                acc = fmaf(g[8u + i * 4u + j], old_r[i], acc);
            }
            if (res_f32) res32[static_cast<uint64_t>(j) * h + d] = acc;
            else res16[static_cast<uint64_t>(j) * h + d] = hix2_f2h_bits(acc);
        }
    }
}

extern "C" __global__ __launch_bounds__(256)
void hix2_ds41_mhc_collapse(Hix2Ds41MhcCollapseArgs a) {
    const uint32_t m = hix2_readfirst_u32(blockIdx.x);
    if (m >= a.m_tokens) return;
    const uint32_t tid = threadIdx.x;
    const uint32_t h = a.hidden;
    const bool res_f32 = (a.res_is_f32 != 0u);
    const bool use_prev = (a.has_prev != 0u) && (a.prev_gates_va != 0ull);
    __shared__ float s_red[9];

    G_CPTR(uint16_t) res16 = reinterpret_cast<G_CPTR(uint16_t)>(a.res_va) + static_cast<uint64_t>(m) * 4u * h;
    G_CPTR(float) res32 = reinterpret_cast<G_CPTR(float)>(a.res_va) + static_cast<uint64_t>(m) * 4u * h;
    G_CPTR(float) g = use_prev
        ? (reinterpret_cast<G_CPTR(float)>(a.prev_gates_va) + static_cast<uint64_t>(m) * 24u)
        : nullptr;
    G_PTR(uint16_t) out = reinterpret_cast<G_PTR(uint16_t)>(a.out_va) + static_cast<uint64_t>(m) * h;

    // Fast path: fused mhc_pre_mix + rmsnorm in one pass over res_va (h == 5120 -> 5x float4 per thread).
    const bool res_aligned = res_f32 ? ((a.res_va & 15ull) == 0ull) : ((a.res_va & 7ull) == 0ull);
    const bool g_aligned = !use_prev || ((a.prev_gates_va & 15ull) == 0ull);
    if (h == 5120u && a.norm_w_va != 0ull && res_aligned && g_aligned &&
        ((a.norm_w_va & 7ull) == 0ull) && ((a.out_va & 7ull) == 0ull)) {
        constexpr uint32_t kHv = 5120u / 4u; // 1280 = 5 * 256
        float g0 = 1.0f, g1 = 0.0f, g2 = 0.0f, g3 = 0.0f;
        if (use_prev) {
            const auto rf_f32 = [](float x) __attribute__((always_inline)) -> float {
                return __builtin_bit_cast(float, hix2_readfirst_u32(__builtin_bit_cast(uint32_t, x)));
            };
            const float4 gv = *reinterpret_cast<G_CPTR(float4)>(g);
            g0 = rf_f32(gv.x);
            g1 = rf_f32(gv.y);
            g2 = rf_f32(gv.z);
            g3 = rf_f32(gv.w);
        }
        const float gs[4] = { g0, g1, g2, g3 };
        float4 x[5];
        float sq = 0.0f;
        #pragma unroll
        for (uint32_t k = 0u; k < 5u; ++k) {
            const uint32_t dv = k * 256u + tid;
            float s0 = 0.0f, s1 = 0.0f, s2 = 0.0f, s3 = 0.0f;
            if (!use_prev) {
                if (res_f32) {
                    const float4 rv = reinterpret_cast<G_CPTR(float4)>(res32)[dv];
                    s0 = rv.x; s1 = rv.y; s2 = rv.z; s3 = rv.w;
                } else {
                    const uint2 rp = reinterpret_cast<G_CPTR(uint2)>(res16)[dv];
                    hix2_kir::unpack_h2_word(rp.x, s0, s1);
                    hix2_kir::unpack_h2_word(rp.y, s2, s3);
                }
            } else {
                #pragma unroll
                for (uint32_t i = 0u; i < 4u; ++i) {
                    const uint32_t cv = i * kHv + dv;
                    float v0, v1, v2, v3;
                    if (res_f32) {
                        const float4 rv = reinterpret_cast<G_CPTR(float4)>(res32)[cv];
                        v0 = rv.x; v1 = rv.y; v2 = rv.z; v3 = rv.w;
                    } else {
                        const uint2 rp = reinterpret_cast<G_CPTR(uint2)>(res16)[cv];
                        hix2_kir::unpack_h2_word(rp.x, v0, v1);
                        hix2_kir::unpack_h2_word(rp.y, v2, v3);
                    }
                    s0 = fmaf(gs[i], v0, s0);
                    s1 = fmaf(gs[i], v1, s1);
                    s2 = fmaf(gs[i], v2, s2);
                    s3 = fmaf(gs[i], v3, s3);
                }
            }
            x[k] = make_float4(s0, s1, s2, s3);
            sq = fmaf(s0, s0, sq);
            sq = fmaf(s1, s1, sq);
            sq = fmaf(s2, s2, sq);
            sq = fmaf(s3, s3, sq);
        }
        const float inv = rsqrtf(hix2_kir::block_sum_f32<256>(sq, tid, s_red) / 5120.0f + a.rms_eps);
        G_CPTR(uint2) nw4 = reinterpret_cast<G_CPTR(uint2)>(a.norm_w_va);
        G_PTR(uint2) out4 = reinterpret_cast<G_PTR(uint2)>(out);
        #pragma unroll
        for (uint32_t k = 0u; k < 5u; ++k) {
            const uint32_t dv = k * 256u + tid;
            const uint2 wp = nw4[dv];
            float w0, w1, w2, w3;
            if (a.w_is_bf16 != 0u) {
                w0 = hix2_bf16_bits2f(static_cast<uint16_t>(wp.x));
                w1 = hix2_bf16_bits2f(static_cast<uint16_t>(wp.x >> 16));
                w2 = hix2_bf16_bits2f(static_cast<uint16_t>(wp.y));
                w3 = hix2_bf16_bits2f(static_cast<uint16_t>(wp.y >> 16));
            } else {
                hix2_kir::unpack_h2_word(wp.x, w0, w1);
                hix2_kir::unpack_h2_word(wp.y, w2, w3);
            }
            out4[dv] = make_uint2(
                hix2_kir::pack_h2_bits_rn(x[k].x * inv * w0, x[k].y * inv * w1),
                hix2_kir::pack_h2_bits_rn(x[k].z * inv * w2, x[k].w * inv * w3));
        }
        return;
    }

    float sq = 0.0f;
    for (uint32_t d = tid; d < h; d += 256u) {
        float v = 0.0f;
        if (g != nullptr) {
            #pragma unroll
            for (uint32_t i = 0u; i < 4u; ++i) {
                const float rv = res_f32 ? res32[static_cast<uint64_t>(i) * h + d]
                                         : hix2_h_bits2f(res16[static_cast<uint64_t>(i) * h + d]);
                v = fmaf(g[i], rv, v);
            }
        } else {
            v = res_f32 ? res32[d] : hix2_h_bits2f(res16[d]);
        }
        if (a.norm_w_va == 0ull) out[d] = hix2_f2h_bits(v);
        sq = fmaf(v, v, sq);
    }
    if (a.norm_w_va == 0ull) return;
    const float inv = rsqrtf(hix2_kir::block_sum_f32<256>(sq, tid, s_red) / static_cast<float>(h) + a.rms_eps);
    G_CPTR(uint16_t) nw = reinterpret_cast<G_CPTR(uint16_t)>(a.norm_w_va);
    for (uint32_t d = tid; d < h; d += 256u) {
        float v = 0.0f;
        if (g != nullptr) {
            #pragma unroll
            for (uint32_t i = 0u; i < 4u; ++i) {
                const float rv = res_f32 ? res32[static_cast<uint64_t>(i) * h + d]
                                         : hix2_h_bits2f(res16[static_cast<uint64_t>(i) * h + d]);
                v = fmaf(g[i], rv, v);
            }
        } else {
            v = res_f32 ? res32[d] : hix2_h_bits2f(res16[d]);
        }
        const float wv = (a.w_is_bf16 != 0u) ? hix2_bf16_bits2f(nw[d]) : hix2_h_bits2f(nw[d]);
        out[d] = hix2_f2h_bits(v * inv * wv);
    }
}

// After the pre-mix pass, gate finalization and normalization are independent.
using hix2_kir::Ds41GateNorm;
extern "C" __global__ __launch_bounds__(256)
void hix2_ds41_gate_norm(Ds41GateNorm args) {
    hix2_kir::ds41_gate_norm(args, ds41_mhc_finish_gates_wave32);
}

// Fused mhc_combine + mhc_collapse for h == 5120, res_is_f32 == 1.
// Reads `res_va` (4 * 5120 * f32) and `delta_va` (5120 * f16) once, updates `res_va`
// in-place, and writes RMS-normalized `out_va` using the same `gates_va[0..3]`.
// Eliminates the redundant `res_va` read (-80 KiB/tok, -30.8% HBM traffic vs unfused).
extern "C" __global__ __launch_bounds__(256)
void hix2_ds41_mhc_combine_collapse(Hix2Ds41MhcCombineCollapseArgs a) {
    const uint32_t m = hix2_readfirst_u32(blockIdx.x);
    if (m >= a.m_tokens || a.hidden != 5120u || a.res_is_f32 == 0u || a.norm_w_va == 0ull) return;
    const uint32_t tid = threadIdx.x;
    constexpr uint32_t kH = 5120u;
    constexpr uint32_t kHv = kH / 4u; // 1280 = 5 * 256
    __shared__ float s_red[9];

    G_PTR(float4) rp = reinterpret_cast<G_PTR(float4)>(
        reinterpret_cast<G_PTR(float)>(a.res_va) + static_cast<uint64_t>(m) * 4u * kH);
    G_CPTR(uint2) dp4 = reinterpret_cast<G_CPTR(uint2)>(
        reinterpret_cast<G_CPTR(uint16_t)>(a.delta_va) + static_cast<uint64_t>(m) * kH);
    G_CPTR(float) g = reinterpret_cast<G_CPTR(float)>(a.gates_va) + static_cast<uint64_t>(m) * 24u;
    G_CPTR(uint2) nw4 = reinterpret_cast<G_CPTR(uint2)>(a.norm_w_va);
    G_PTR(uint2) out4 = reinterpret_cast<G_PTR(uint2)>(
        reinterpret_cast<G_PTR(uint16_t)>(a.out_va) + static_cast<uint64_t>(m) * kH);

    const auto rf_f32 = [](float x) __attribute__((always_inline)) -> float {
        return __builtin_bit_cast(float, hix2_readfirst_u32(__builtin_bit_cast(uint32_t, x)));
    };
    float gpre[4], gp[4], c0j[4], c1j[4], c2j[4], c3j[4];
    {
        const float4 gv = *reinterpret_cast<G_CPTR(float4)>(g);
        gpre[0] = rf_f32(gv.x); gpre[1] = rf_f32(gv.y); gpre[2] = rf_f32(gv.z); gpre[3] = rf_f32(gv.w);
    }
    {
        const float4 pv = *reinterpret_cast<G_CPTR(float4)>(g + 4u);
        gp[0] = rf_f32(pv.x); gp[1] = rf_f32(pv.y); gp[2] = rf_f32(pv.z); gp[3] = rf_f32(pv.w);
    }
    {
        const float4 vc = *reinterpret_cast<G_CPTR(float4)>(g + 8u);
        c0j[0] = rf_f32(vc.x); c0j[1] = rf_f32(vc.y); c0j[2] = rf_f32(vc.z); c0j[3] = rf_f32(vc.w);
    }
    {
        const float4 vc = *reinterpret_cast<G_CPTR(float4)>(g + 12u);
        c1j[0] = rf_f32(vc.x); c1j[1] = rf_f32(vc.y); c1j[2] = rf_f32(vc.z); c1j[3] = rf_f32(vc.w);
    }
    {
        const float4 vc = *reinterpret_cast<G_CPTR(float4)>(g + 16u);
        c2j[0] = rf_f32(vc.x); c2j[1] = rf_f32(vc.y); c2j[2] = rf_f32(vc.z); c2j[3] = rf_f32(vc.w);
    }
    {
        const float4 vc = *reinterpret_cast<G_CPTR(float4)>(g + 20u);
        c3j[0] = rf_f32(vc.x); c3j[1] = rf_f32(vc.y); c3j[2] = rf_f32(vc.z); c3j[3] = rf_f32(vc.w);
    }

    float4 x[5];
    float sq = 0.0f;
    #pragma unroll
    for (uint32_t k = 0u; k < 5u; ++k) {
        const uint32_t dv = k * 256u + tid;
        const uint2 dp = dp4[dv];
        float d0, d1, d2, d3;
        hix2_kir::unpack_h2_word(dp.x, d0, d1);
        hix2_kir::unpack_h2_word(dp.y, d2, d3);
        const float4 r0 = rp[0u * kHv + dv];
        const float4 r1 = rp[1u * kHv + dv];
        const float4 r2 = rp[2u * kHv + dv];
        const float4 r3 = rp[3u * kHv + dv];
        float s0 = 0.0f, s1 = 0.0f, s2 = 0.0f, s3 = 0.0f;
        #pragma unroll
        for (uint32_t j = 0u; j < 4u; ++j) {
            const float o0 = fmaf(c3j[j], r3.x, fmaf(c2j[j], r2.x, fmaf(c1j[j], r1.x, fmaf(c0j[j], r0.x, gp[j] * d0))));
            const float o1 = fmaf(c3j[j], r3.y, fmaf(c2j[j], r2.y, fmaf(c1j[j], r1.y, fmaf(c0j[j], r0.y, gp[j] * d1))));
            const float o2 = fmaf(c3j[j], r3.z, fmaf(c2j[j], r2.z, fmaf(c1j[j], r1.z, fmaf(c0j[j], r0.z, gp[j] * d2))));
            const float o3 = fmaf(c3j[j], r3.w, fmaf(c2j[j], r2.w, fmaf(c1j[j], r1.w, fmaf(c0j[j], r0.w, gp[j] * d3))));
            rp[j * kHv + dv] = make_float4(o0, o1, o2, o3);
            s0 = fmaf(gpre[j], o0, s0);
            s1 = fmaf(gpre[j], o1, s1);
            s2 = fmaf(gpre[j], o2, s2);
            s3 = fmaf(gpre[j], o3, s3);
            __builtin_amdgcn_sched_barrier(0);
        }
        x[k] = make_float4(s0, s1, s2, s3);
        sq = fmaf(s0, s0, sq);
        sq = fmaf(s1, s1, sq);
        sq = fmaf(s2, s2, sq);
        sq = fmaf(s3, s3, sq);
    }

    const float inv = rsqrtf(hix2_kir::block_sum_f32<256>(sq, tid, s_red) / 5120.0f + a.rms_eps);
    #pragma unroll
    for (uint32_t k = 0u; k < 5u; ++k) {
        const uint32_t dv = k * 256u + tid;
        const uint2 wp = nw4[dv];
        float w0, w1, w2, w3;
        if (a.w_is_bf16 != 0u) {
            w0 = hix2_bf16_bits2f(static_cast<uint16_t>(wp.x));
            w1 = hix2_bf16_bits2f(static_cast<uint16_t>(wp.x >> 16));
            w2 = hix2_bf16_bits2f(static_cast<uint16_t>(wp.y));
            w3 = hix2_bf16_bits2f(static_cast<uint16_t>(wp.y >> 16));
        } else {
            hix2_kir::unpack_h2_word(wp.x, w0, w1);
            hix2_kir::unpack_h2_word(wp.y, w2, w3);
        }
        out4[dv] = make_uint2(
            hix2_kir::pack_h2_bits_rn(x[k].x * inv * w0, x[k].y * inv * w1),
            hix2_kir::pack_h2_bits_rn(x[k].z * inv * w2, x[k].w * inv * w3));
    }
}
