#include "hix2_abi.h"
#include "hix2_fwht.h"
#include "hix2_moe_sort.h"
#include "hix2_wmma.h"

static constexpr int kWave = 32;
static constexpr int kPrefillA8BM = 32;
static constexpr int kPrefillA8BN = 512;
static constexpr int kPrefillA8BK = 128;
static constexpr int kPrefillA8NT = 128;

#define as_v2h hix2_as_v2h
#define f2h_bits hix2_f2h_bits
#define h_bits2f hix2_h_bits2f
#define round_f16_f hix2_round_f16_f
#define shfl_xor_f32 hix2_shfl_xor_f32
#define shfl_xor_u32 hix2_shfl_xor_u32
#define wave_sum hix2_wave_sum_f32
#define wave_max hix2_wave_max_f32
#define v_perm_u32 hix2_v_perm_u32
#define fwht128_wave32_regs hix2_fwht128_wave32_regs

__device__ __forceinline__ float rademacher_sign(uint32_t col_idx) {
    return hix2_rademacher_sign(HIX2_SEED_COL, col_idx);
}

#define pack_i8x4_from_f hix2_pack_i8x4_from_f
__device__ __forceinline__ void hix2_router_topk_select_row(
    float* s_sc,
    G_CPTR(float) bias,
    G_PTR(uint32_t) out_ids,
    G_PTR(float) out_wts,
    uint32_t ne,
    uint32_t tk,
    uint32_t lane,
    float route_scale) {
    uint32_t used_mask = 0u;
    float sum_w = 0.0f;
    const uint32_t n_chunks = (ne + 31u) >> 5;
    for (uint32_t k = 0u; k < tk; ++k) {
        float bv = -1.0e30f;
        uint32_t be = 0xFFFFFFFFu;
        for (uint32_t j = 0u; j < n_chunks; ++j) {
            const uint32_t e = j * 32u + lane;
            if (e < ne && ((used_mask >> j) & 1u) == 0u) {
                const float sb = s_sc[e] + bias[e];
                if (sb > bv || (sb == bv && e < be)) {
                    bv = sb;
                    be = e;
                }
            }
        }
        #pragma unroll
        for (int mask = 16; mask >= 1; mask >>= 1) {
            const float ob = (mask == 16) ? shfl_xor_f32<16>(bv) : ((mask == 8) ? shfl_xor_f32<8>(bv) : ((mask == 4) ? shfl_xor_f32<4>(bv) : ((mask == 2) ? shfl_xor_f32<2>(bv) : shfl_xor_f32<1>(bv))));
            const uint32_t oe = (mask == 16) ? shfl_xor_u32<16>(be) : ((mask == 8) ? shfl_xor_u32<8>(be) : ((mask == 4) ? shfl_xor_u32<4>(be) : ((mask == 2) ? shfl_xor_u32<2>(be) : shfl_xor_u32<1>(be))));
            if (ob > bv || (ob == bv && oe < be)) {
                bv = ob;
                be = oe;
            }
        }
        if ((be & 31u) == lane && (be >> 5) < 16u) {
            used_mask |= (1u << (be >> 5));
        }
        if (lane == 0u) {
            out_ids[k] = be;
            const float csc = s_sc[be];
            out_wts[k] = csc;
            sum_w += csc;
        }
    }
    if (lane == 0u) {
        const float inv_s = route_scale / (sum_w + 1.0e-20f);
        for (uint32_t k = 0u; k < tk; ++k) out_wts[k] *= inv_s;
    }
}
// ---------------------------------------------------------------------------
// 1. Batched Router TopK-8 Prefill: grid=(m_tokens, 1, 1), block=(128, 1, 1)
// ---------------------------------------------------------------------------
extern "C" __global__ __launch_bounds__(128)
void hix2_moe_router_topk8_prefill(Hix2RouterPrefillArgs args) {
    const uint32_t tok = static_cast<uint32_t>(blockIdx.x);
    if (tok >= args.m_tokens) return;

    __shared__ __attribute__((aligned(16))) uint16_t sx[4096];
    __shared__ float s_sc[512];

    const uint32_t tid = static_cast<uint32_t>(threadIdx.x);
    const uint32_t wave = tid >> 5;
    const uint32_t lane = tid & 31u;
    const uint32_t H = args.hidden_size;
    const uint32_t ne = args.num_experts;
    if (ne > 512u) return;

    G_CPTR(uint16_t) x_tok = reinterpret_cast<G_CPTR(uint16_t)>(args.x_va) + static_cast<uint64_t>(tok) * H;
    if ((H & 7u) == 0u && (reinterpret_cast<uint64_t>(x_tok) & 15ull) == 0ull) {
        const uint32_t h8 = H >> 3;
        G_CPTR(uint4) x4 = reinterpret_cast<G_CPTR(uint4)>(x_tok);
        uint4* sx4 = reinterpret_cast<uint4*>(sx);
        for (uint32_t i = tid; i < h8; i += 128u) sx4[i] = x4[i];
    } else {
        for (uint32_t h = tid; h < H; h += 128u) sx[h] = x_tok[h];
    }
    __syncthreads();

    const bool can_w4 = ((H & 3u) == 0u) && ((args.w_router_va & 15ull) == 0ull);
    for (uint32_t e = wave; e < ne; e += 4u) {
        G_CPTR(float4) w_row = reinterpret_cast<G_CPTR(float4)>(
            reinterpret_cast<G_CPTR(float)>(args.w_router_va) + static_cast<uint64_t>(e) * H);
        float dot = 0.0f;
        if (can_w4) {
            const uint2* sx2 = reinterpret_cast<const uint2*>(sx);
            for (uint32_t h4 = lane; h4 < (H >> 2); h4 += kWave) {
                const float4 w4 = w_row[h4];
                const uint2 xv = sx2[h4];
                float x0, x1, x2, x3;
                hix2_unpack_h2_word(xv.x, x0, x1);
                hix2_unpack_h2_word(xv.y, x2, x3);
                dot += x0 * w4.x + x1 * w4.y + x2 * w4.z + x3 * w4.w;
            }
        } else {
            G_CPTR(float) wr = reinterpret_cast<G_CPTR(float)>(args.w_router_va) + static_cast<uint64_t>(e) * H;
            for (uint32_t h = lane; h < H; h += kWave) dot += h_bits2f(sx[h]) * wr[h];
        }
        dot = wave_sum(dot);
        if (lane == 0u) s_sc[e] = 1.0f / (1.0f + expf(-dot));
    }
    __syncthreads();

    if (wave == 0u) {
        G_CPTR(float) bias = reinterpret_cast<G_CPTR(float)>(args.bias_va);
        G_PTR(uint32_t) out_ids = reinterpret_cast<G_PTR(uint32_t)>(args.out_ids_va) + static_cast<uint64_t>(tok) * args.top_k;
        G_PTR(float) out_wts = reinterpret_cast<G_PTR(float)>(args.out_weights_va) + static_cast<uint64_t>(tok) * args.top_k;
        hix2_router_topk_select_row(s_sc, bias, out_ids, out_wts, ne, args.top_k, lane, args.route_scale);
    }
}

// 1a. Multi-CTA Tiled Router Logits (BN=8, BM=32/64, K_TILE=64, shuffle-free): grid=(ceil(E/8), ceil(M/BM), 1), block=(256)
template <int BM>
__device__ __forceinline__ void moe_router_logits_impl(Hix2RouterLogitsArgs args) {
    const uint32_t e0 = static_cast<uint32_t>(blockIdx.x) * 8u;
    const uint32_t m0 = static_cast<uint32_t>(blockIdx.y) * static_cast<uint32_t>(BM);
    const uint32_t M = args.m_tokens;
    const uint32_t H = args.hidden_size;
    const uint32_t E = args.num_experts;
    if (e0 >= E || m0 >= M) return;

    __shared__ __attribute__((aligned(16))) uint32_t s_x[BM][33];
    __shared__ __attribute__((aligned(16))) float2 s_w[8][33];

    const uint32_t tid = static_cast<uint32_t>(threadIdx.x);
    const uint32_t wave = tid >> 5;
    const uint32_t lane = tid & 31u;
    const uint32_t m_cnt = ((M - m0) < static_cast<uint32_t>(BM)) ? (M - m0) : static_cast<uint32_t>(BM);
    const uint32_t e_cnt = ((E - e0) < 8u) ? (E - e0) : 8u;

    G_CPTR(uint16_t) x_base = reinterpret_cast<G_CPTR(uint16_t)>(args.x_va);
    G_CPTR(float) w_base = reinterpret_cast<G_CPTR(float)>(args.w_router_va);

    const bool aligned_x = ((H & 7u) == 0u) && ((args.x_va & 15ull) == 0ull);
    const bool aligned_w = ((H & 1u) == 0u) && ((args.w_router_va & 7ull) == 0ull);

    constexpr int kMPerLane = BM / 32;
    float dot[kMPerLane];
    #pragma unroll
    for (int mp = 0; mp < kMPerLane; ++mp) dot[mp] = 0.0f;

    for (uint32_t k0 = 0u; k0 < H; k0 += 64u) {
        const uint32_t k_rem = ((H - k0) < 64u) ? (H - k0) : 64u;
        if (aligned_x && k_rem == 64u) {
            #pragma unroll
            for (int pass = 0; pass < kMPerLane; ++pass) {
                const uint32_t idx = tid + static_cast<uint32_t>(pass) * 256u;
                const uint32_t r = idx >> 3;
                const uint32_t kc = (idx & 7u) * 8u;
                uint4 xv = make_uint4(0u, 0u, 0u, 0u);
                if (r < m_cnt) {
                    xv = *reinterpret_cast<G_CPTR(uint4)>(x_base + static_cast<uint64_t>(m0 + r) * H + k0 + kc);
                }
                uint32_t* dst = &s_x[r][kc >> 1];
                dst[0] = xv.x;
                dst[1] = xv.y;
                dst[2] = xv.z;
                dst[3] = xv.w;
            }
        } else {
            #pragma unroll
            for (int pass = 0; pass < kMPerLane; ++pass) {
                const uint32_t idx = tid + static_cast<uint32_t>(pass) * 256u;
                const uint32_t r = idx >> 3;
                const uint32_t kc = (idx & 7u) * 8u;
                uint16_t tmp[8];
                #pragma unroll
                for (int i = 0; i < 8; ++i) {
                    const uint32_t c = kc + static_cast<uint32_t>(i);
                    tmp[i] = (r < m_cnt && c < k_rem) ? x_base[static_cast<uint64_t>(m0 + r) * H + k0 + c] : 0u;
                }
                uint32_t* dst = &s_x[r][kc >> 1];
                #pragma unroll
                for (int w = 0; w < 4; ++w) {
                    dst[w] = static_cast<uint32_t>(tmp[w * 2]) | (static_cast<uint32_t>(tmp[w * 2 + 1]) << 16);
                }
            }
        }

        if (aligned_w && k_rem == 64u) {
            float2 wv = make_float2(0.0f, 0.0f);
            if (wave < e_cnt) {
                wv = *reinterpret_cast<G_CPTR(float2)>(w_base + static_cast<uint64_t>(e0 + wave) * H + k0 + lane * 2u);
            }
            s_w[wave][lane] = wv;
        } else {
            const uint32_t kc = lane * 2u;
            float w0 = (wave < e_cnt && kc < k_rem) ? w_base[static_cast<uint64_t>(e0 + wave) * H + k0 + kc] : 0.0f;
            float w1 = (wave < e_cnt && kc + 1u < k_rem) ? w_base[static_cast<uint64_t>(e0 + wave) * H + k0 + kc + 1u] : 0.0f;
            s_w[wave][lane] = make_float2(w0, w1);
        }
        __syncthreads();

        if (wave < e_cnt) {
            const uint32_t k2_lim = (k_rem == 64u) ? 32u : ((k_rem + 1u) >> 1);
            if (k_rem == 64u) {
                #pragma unroll 2
                for (uint32_t k2 = 0u; k2 < 32u; ++k2) {
                    const float2 wv = s_w[wave][k2];
                    #pragma unroll
                    for (int mp = 0; mp < kMPerLane; ++mp) {
                        const uint32_t xv = s_x[static_cast<uint32_t>(mp) * 32u + lane][k2];
                        float x0, x1;
                        hix2_unpack_h2_word(xv, x0, x1);
                        dot[mp] += x0 * wv.x + x1 * wv.y;
                    }
                }
            } else {
                for (uint32_t k2 = 0u; k2 < k2_lim; ++k2) {
                    const float2 wv = s_w[wave][k2];
                    #pragma unroll
                    for (int mp = 0; mp < kMPerLane; ++mp) {
                        const uint32_t xv = s_x[static_cast<uint32_t>(mp) * 32u + lane][k2];
                        float x0, x1;
                        hix2_unpack_h2_word(xv, x0, x1);
                        dot[mp] += x0 * wv.x + x1 * wv.y;
                    }
                }
            }
        }
        if (k0 + 64u < H) __syncthreads();
    }

    if (wave < e_cnt) {
        G_PTR(float) out_sc = reinterpret_cast<G_PTR(float)>(args.out_scores_va);
        #pragma unroll
        for (int mp = 0; mp < kMPerLane; ++mp) {
            const uint32_t ml = static_cast<uint32_t>(mp) * 32u + lane;
            if (ml < m_cnt) {
                out_sc[static_cast<uint64_t>(m0 + ml) * E + (e0 + wave)] = 1.0f / (1.0f + expf(-dot[mp]));
            }
        }
    }
}

extern "C" __global__ __launch_bounds__(256)
void hix2_moe_router_logits_prefill(Hix2RouterLogitsArgs args) {
    moe_router_logits_impl<32>(args);
}

extern "C" __global__ __launch_bounds__(256)
void hix2_moe_router_logits_bm64_prefill(Hix2RouterLogitsArgs args) {
    moe_router_logits_impl<64>(args);
}

// 1b. Multi-Token Router TopK-8 Select (4 waves = 4 tokens/CTA): grid=(ceil(M/4), 1, 1), block=(128)
extern "C" __global__ __launch_bounds__(128)
void hix2_moe_router_select_prefill(Hix2RouterSelectArgs args) {
    const uint32_t tid = static_cast<uint32_t>(threadIdx.x);
    const uint32_t wave = tid >> 5;
    const uint32_t lane = tid & 31u;
    const uint32_t tok = static_cast<uint32_t>(blockIdx.x) * 4u + wave;
    const uint32_t ne = args.num_experts;
    const uint32_t tk = args.top_k;
    if (tok >= args.m_tokens || ne == 0u || ne > 512u) return;

    G_CPTR(float) scores = reinterpret_cast<G_CPTR(float)>(args.scores_va) + static_cast<uint64_t>(tok) * ne;
    G_CPTR(float) bias = reinterpret_cast<G_CPTR(float)>(args.bias_va);
    G_PTR(uint32_t) out_ids = reinterpret_cast<G_PTR(uint32_t)>(args.out_ids_va) + static_cast<uint64_t>(tok) * tk;
    G_PTR(float) out_wts = reinterpret_cast<G_PTR(float)>(args.out_weights_va) + static_cast<uint64_t>(tok) * tk;

    __shared__ float s_sc[4][512];
    const uint32_t n_chunks = (ne + 31u) >> 5;
    for (uint32_t j = 0u; j < n_chunks; ++j) {
        const uint32_t e = j * 32u + lane;
        if (e < ne) s_sc[wave][e] = scores[e];
    }

    hix2_router_topk_select_row(s_sc[wave], bias, out_ids, out_wts, ne, tk, lane, args.route_scale);
}

// ---------------------------------------------------------------------------
// 2. Deterministic Bitonic+Scan Sort + CTA Tile Schedule: grid=(1), block=(256)
// ---------------------------------------------------------------------------
extern "C" __global__ __launch_bounds__(256)
void hix2_moe_sort_tiles_prefill(Hix2MoeSortTilesArgs args) {
    hix2_moe_sort_tiles_1cta_impl(args);
}


#include "hix2_kir_hi2_legacy.h"

#define HIX2_HI2_V4_UNIT_PREFILL_A8
#include "hi2_v4_emit.hip"
