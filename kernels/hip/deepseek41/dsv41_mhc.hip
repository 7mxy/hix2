// HIX2-KIR: DeepSeek-V4.1 Embed Gather, RMSNorm (1e-20), and Delayed mHC (Sinkhorn-20)
#include "hix2_abi.h"
#include "hix2_common.h"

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
void hix2_ds41_rmsnorm(Hix2Ds41RmsNormArgs a) {
    const uint32_t m = blockIdx.x;
    if (m >= a.m_tokens) return;
    const uint32_t tid = threadIdx.x;
    const uint32_t in_stride = (a.in_stride > 0u) ? a.in_stride : a.hidden;
    const uint32_t out_stride = (a.out_stride > 0u) ? a.out_stride : a.hidden;
    __shared__ float s_red[9];

    G_CPTR(uint16_t) x16 = reinterpret_cast<G_CPTR(uint16_t)>(a.x_va) + static_cast<uint64_t>(m) * in_stride;
    G_CPTR(float) x32 = reinterpret_cast<G_CPTR(float)>(a.x_va) + static_cast<uint64_t>(m) * in_stride;
    G_CPTR(uint16_t) w = reinterpret_cast<G_CPTR(uint16_t)>(a.w_va);

    float sq = 0.0f;
    for (uint32_t h = tid; h < a.hidden; h += 256u) {
        const float v = (a.in_is_f32 != 0u) ? x32[h] : hix2_h_bits2f(x16[h]);
        sq = fmaf(v, v, sq);
    }
    const float inv = rsqrtf(hix2_block_sum_256_f32(sq, s_red) / static_cast<float>(a.hidden) + a.eps);

    G_PTR(uint16_t) o16 = reinterpret_cast<G_PTR(uint16_t)>(a.out_va) + static_cast<uint64_t>(m) * out_stride;
    G_PTR(float) o32 = reinterpret_cast<G_PTR(float)>(a.out_va) + static_cast<uint64_t>(m) * out_stride;
    for (uint32_t h = tid; h < a.hidden; h += 256u) {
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

    sq = hix2_wave_sum_f32(sq);
    if (lane == 0u) s_red[wave][24] = sq;
    #pragma unroll
    for (int r = 0; r < 24; ++r) {
        const float s = hix2_wave_sum_f32(p[r]);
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
    float hi = fmaxf(v, hix2_shfl_xor_f32<1>(v));
    hi = fmaxf(hi, hix2_shfl_xor_f32<2>(hi));
    float e = ds41_exp_f32(v - hi);
    float rsum = e + hix2_shfl_xor_f32<1>(e);
    rsum += hix2_shfl_xor_f32<2>(rsum);
    v = e * (1.0f / rsum) + hc_eps;

    for (uint32_t it = 0u; it < sinkhorn_iters; ++it) {
        if (it != 0u) {
            float rs = v + hix2_shfl_xor_f32<1>(v);
            rs += hix2_shfl_xor_f32<2>(rs);
            v *= (1.0f / (rs + hc_eps));
        }
        float cs = v + hix2_shfl_xor_f32<4>(v);
        cs += hix2_shfl_xor_f32<8>(cs);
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
            hix2_unpack_h2_word(rp.x, v0, v1);
            hix2_unpack_h2_word(rp.y, v2, v3);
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

    sq = hix2_wave_sum_f32(sq);
    if (lane == 0u) s_red[wave][24] = sq;
    #pragma unroll
    for (int r = 0; r < 24; ++r) {
        const float s = hix2_wave_sum_f32(p[r]);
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

    __shared__ float s_red[4][9];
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
                        hix2_unpack_h2_word(rp.x, v0, v1);
                        hix2_unpack_h2_word(rp.y, v2, v3);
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
            const float s = hix2_wave_sum_f32(sq[t]);
            if (lane == 0u) s_red[wave][8] = s;
        }
        #pragma unroll
        for (int r = 0; r < 8; ++r) {
            const float s = hix2_wave_sum_f32(p[t][r]);
            if (lane == 0u) s_red[wave][r] = s;
        }
        __syncthreads();
        const uint32_t m = m_base + t;
        G_PTR(float) dst = reinterpret_cast<G_PTR(float)>(a.part_va) + (static_cast<uint64_t>(m) * a.n_chunks + ch) * 25u;
        if (tid < 8u) {
            dst[r_base + tid] = (s_red[0][tid] + s_red[1][tid]) + (s_red[2][tid] + s_red[3][tid]);
        } else if (r_grp == 0u && tid == 8u) {
            dst[24u] = (s_red[0][8] + s_red[1][8]) + (s_red[2][8] + s_red[3][8]);
        }
        __syncthreads();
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
    const uint32_t m = blockIdx.x;
    const uint32_t d = blockIdx.y * 256u + threadIdx.x;
    if (m >= a.m_tokens || d >= a.hidden) return;
    const bool res_f32 = (a.io_flags & 1u) != 0u;
    const bool out_f32 = (a.io_flags & 2u) != 0u;
    G_CPTR(uint16_t) res16 = reinterpret_cast<G_CPTR(uint16_t)>(a.res_va) + static_cast<uint64_t>(m) * 4u * a.hidden;
    G_CPTR(float) res32 = reinterpret_cast<G_CPTR(float)>(a.res_va) + static_cast<uint64_t>(m) * 4u * a.hidden;
    G_PTR(uint16_t) out16 = reinterpret_cast<G_PTR(uint16_t)>(a.out_va) + static_cast<uint64_t>(m) * a.hidden;
    G_PTR(float) out32 = reinterpret_cast<G_PTR(float)>(a.out_va) + static_cast<uint64_t>(m) * a.hidden;
    float sum = 0.0f;
    if (a.has_prev == 0u || a.prev_gates_va == 0ull) {
        sum = res_f32 ? res32[d] : hix2_h_bits2f(res16[d]);
    } else {
        G_CPTR(float) g = reinterpret_cast<G_CPTR(float)>(a.prev_gates_va) + static_cast<uint64_t>(m) * 24u;
        #pragma unroll
        for (uint32_t i = 0u; i < 4u; ++i) {
            const float rv = res_f32 ? res32[static_cast<uint64_t>(i) * a.hidden + d]
                                     : hix2_h_bits2f(res16[static_cast<uint64_t>(i) * a.hidden + d]);
            sum = fmaf(g[i], rv, sum);
        }
    }
    if (out_f32) out32[d] = sum;
    else out16[d] = hix2_f2h_bits(sum);
}

extern "C" __global__ __launch_bounds__(256)
void hix2_ds41_mhc_combine(Hix2Ds41MhcCombineArgs a) {
    const uint32_t m = blockIdx.x;
    const uint32_t d = blockIdx.y * 256u + threadIdx.x;
    if (m >= a.m_tokens || d >= a.hidden) return;
    G_PTR(uint16_t) res16 = reinterpret_cast<G_PTR(uint16_t)>(a.res_va) + static_cast<uint64_t>(m) * 4u * a.hidden;
    G_PTR(float) res32 = reinterpret_cast<G_PTR(float)>(a.res_va) + static_cast<uint64_t>(m) * 4u * a.hidden;
    const float dv = hix2_h_bits2f(reinterpret_cast<G_CPTR(uint16_t)>(a.delta_va)[static_cast<uint64_t>(m) * a.hidden + d]);
    G_CPTR(float) g = reinterpret_cast<G_CPTR(float)>(a.gates_va) + static_cast<uint64_t>(m) * 24u;

    float old_r[4];
    #pragma unroll
    for (uint32_t i = 0u; i < 4u; ++i) {
        old_r[i] = (a.res_is_f32 != 0u) ? res32[static_cast<uint64_t>(i) * a.hidden + d]
                                        : hix2_h_bits2f(res16[static_cast<uint64_t>(i) * a.hidden + d]);
    }

    #pragma unroll
    for (uint32_t j = 0u; j < 4u; ++j) {
        float acc = g[4u + j] * dv;
        #pragma unroll
        for (uint32_t i = 0u; i < 4u; ++i) {
            acc = fmaf(g[8u + i * 4u + j], old_r[i], acc);
        }
        if (a.res_is_f32 != 0u) res32[static_cast<uint64_t>(j) * a.hidden + d] = acc;
        else res16[static_cast<uint64_t>(j) * a.hidden + d] = hix2_f2h_bits(acc);
    }
}

extern "C" __global__ __launch_bounds__(256)
void hix2_ds41_mhc_collapse(Hix2Ds41MhcCollapseArgs a) {
    const uint32_t m = blockIdx.x;
    if (m >= a.m_tokens) return;
    const uint32_t tid = threadIdx.x;
    __shared__ float s_red[9];

    G_CPTR(uint16_t) res16 = reinterpret_cast<G_CPTR(uint16_t)>(a.res_va) + static_cast<uint64_t>(m) * 4u * a.hidden;
    G_CPTR(float) res32 = reinterpret_cast<G_CPTR(float)>(a.res_va) + static_cast<uint64_t>(m) * 4u * a.hidden;
    G_CPTR(float) g = (a.has_prev != 0u && a.prev_gates_va != 0ull)
        ? (reinterpret_cast<G_CPTR(float)>(a.prev_gates_va) + static_cast<uint64_t>(m) * 24u)
        : nullptr;
    G_PTR(uint16_t) out = reinterpret_cast<G_PTR(uint16_t)>(a.out_va) + static_cast<uint64_t>(m) * a.hidden;

    float sq = 0.0f;
    for (uint32_t d = tid; d < a.hidden; d += 256u) {
        float v = 0.0f;
        if (g != nullptr) {
            #pragma unroll
            for (uint32_t i = 0u; i < 4u; ++i) {
                const float rv = (a.res_is_f32 != 0u) ? res32[static_cast<uint64_t>(i) * a.hidden + d]
                                                : hix2_h_bits2f(res16[static_cast<uint64_t>(i) * a.hidden + d]);
                v = fmaf(g[i], rv, v);
            }
        } else {
            v = (a.res_is_f32 != 0u) ? res32[d] : hix2_h_bits2f(res16[d]);
        }
        if (a.norm_w_va == 0ull) out[d] = hix2_f2h_bits(v);
        sq = fmaf(v, v, sq);
    }
    if (a.norm_w_va == 0ull) return;
    const float inv = rsqrtf(hix2_block_sum_256_f32(sq, s_red) / static_cast<float>(a.hidden) + a.rms_eps);
    G_CPTR(uint16_t) nw = reinterpret_cast<G_CPTR(uint16_t)>(a.norm_w_va);
    for (uint32_t d = tid; d < a.hidden; d += 256u) {
        float v = 0.0f;
        if (g != nullptr) {
            #pragma unroll
            for (uint32_t i = 0u; i < 4u; ++i) {
                const float rv = (a.res_is_f32 != 0u) ? res32[static_cast<uint64_t>(i) * a.hidden + d]
                                                : hix2_h_bits2f(res16[static_cast<uint64_t>(i) * a.hidden + d]);
                v = fmaf(g[i], rv, v);
            }
        } else {
            v = (a.res_is_f32 != 0u) ? res32[d] : hix2_h_bits2f(res16[d]);
        }
        const float wv = (a.w_is_bf16 != 0u) ? hix2_bf16_bits2f(nw[d]) : hix2_h_bits2f(nw[d]);
        out[d] = hix2_f2h_bits(v * inv * wv);
    }
}
