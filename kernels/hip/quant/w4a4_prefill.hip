// HIX2-KIR Opt-in W4A4 Prefill GEMM (HIX2_W4A4_PREFILL=1, default OFF).
//
// Targets:
//   gfx103x (RDNA2): v_dot8_i32_i4 (hix2_kir::hi4_dot8)
//   gfx11xx (RDNA3): v_wmma_i32_16x16x16_iu4_w32 (hix2_wmma_i32_s4)
//   gfx101x (RDNA1): widened v_dot4_i32_i8 (sdot4)
//
// Wire layout per 32-element K group:
//   aq[M, K/8] uint32  8 LE signed int4 codes per word (asym: sa * q + zp)
//   sa[M, K/32] float  per-(token, g32) activation scale
//   zp[M, K/32] float  per-(token, g32) activation zero-point
//   wq[N, K/8] uint32  8 LE signed int4 codes per word (sym: ws * q)
//   ws[N, K/32] f16    per-(row, g32) weight scale
//   sumq[N, K/32] i16  sum of the 32 signed int4 weight codes in [-256, 224]

#include "hix2_abi.h"
#include "hix2_common.h"
#include "hix2_hi4_codec.h"
#include "hix2_kir_mma.h"
#include "hix2_wmma.h"

namespace {

__device__ __forceinline__ int w4a4_clamp_i4(int q) {
    return (q < -8) ? -8 : ((q > 7) ? 7 : q);
}

__device__ __forceinline__ int w4a4_wave_sum_i32(int v) {
    v += hix2_shfl_xor_i32<16>(v);
    v += hix2_shfl_xor_i32<8>(v);
    v += hix2_shfl_xor_i32<4>(v);
    v += hix2_shfl_xor_i32<2>(v);
    v += hix2_shfl_xor_i32<1>(v);
    return v;
}

__device__ __forceinline__ uint32_t w4a4_pack8_nibbles(int q, uint32_t lane) {
    uint32_t p = static_cast<uint32_t>(q) & 0xFu;
    p |= hix2_shfl_xor_u32<1>(p) << 4;
    p |= hix2_shfl_xor_u32<2>(p) << 8;
    p |= hix2_shfl_xor_u32<4>(p) << 16;
    const uint32_t w0 = static_cast<uint32_t>(__shfl(static_cast<int>(p), 0, HIX2_WAVE_SIZE));
    (void)lane;
    return w0;
}

__device__ __forceinline__ void w4a4_store_group32(
    G_PTR(uint32_t) dst_words,
    int q,
    uint32_t lane) {
    uint32_t p = static_cast<uint32_t>(q) & 0xFu;
    p |= hix2_shfl_xor_u32<1>(p) << 4;
    p |= hix2_shfl_xor_u32<2>(p) << 8;
    p |= hix2_shfl_xor_u32<4>(p) << 16;
    const uint32_t u0 = static_cast<uint32_t>(__shfl(static_cast<int>(p), 0, HIX2_WAVE_SIZE));
    const uint32_t u1 = static_cast<uint32_t>(__shfl(static_cast<int>(p), 8, HIX2_WAVE_SIZE));
    const uint32_t u2 = static_cast<uint32_t>(__shfl(static_cast<int>(p), 16, HIX2_WAVE_SIZE));
    const uint32_t u3 = static_cast<uint32_t>(__shfl(static_cast<int>(p), 24, HIX2_WAVE_SIZE));
    if (lane == 0u) {
        *reinterpret_cast<G_PTR(uint4)>(dst_words) = make_uint4(u0, u1, u2, u3);
    }
    (void)w4a4_pack8_nibbles;
}

__device__ __forceinline__ int w4a4_dot8_portable(uint32_t a, uint32_t b, int acc) {
    if constexpr (hix2_kir::kTargetArch.has_dot8_i4) {
        return hix2_kir::kir_dot8_i4(a, b, acc);
    } else {
        acc = hix2_kir::kir_dot4_i8(
            hix2_kir::hi4_widen_i4_lo(a), hix2_kir::hi4_widen_i4_lo(b), acc);
        acc = hix2_kir::kir_dot4_i8(
            hix2_kir::hi4_widen_i4_hi(a), hix2_kir::hi4_widen_i4_hi(b), acc);
        return acc;
    }
}

__device__ __forceinline__ float w4a4_e2m1_to_f32(uint32_t nib) {
    const uint32_t mag = nib & 7u;
    float v = 0.0f;
    switch (mag) {
        case 0u: v = 0.0f; break;
        case 1u: v = 0.5f; break;
        case 2u: v = 1.0f; break;
        case 3u: v = 1.5f; break;
        case 4u: v = 2.0f; break;
        case 5u: v = 3.0f; break;
        case 6u: v = 4.0f; break;
        default: v = 6.0f; break;
    }
    return ((nib & 8u) != 0u) ? -v : v;
}

template <bool EnableWmma = hix2_kir::kTargetArch.has_wmma_i4>
struct W4a4Tile64x128 {
    static constexpr uint32_t CG = 4u;
    static constexpr uint32_t WPAD = 17u;
    static constexpr uint32_t APAD = 17u;
    float acc[8][4];

    __device__ __forceinline__ void init(uint32_t, uint32_t) {
        #pragma unroll
        for (uint32_t t = 0u; t < 8u; ++t)
            #pragma unroll
            for (uint32_t i = 0u; i < 4u; ++i) acc[t][i] = 0.0f;
    }

    __device__ __forceinline__ void compute(
        uint32_t ng,
        uint32_t wave,
        uint32_t lane,
        uint32_t row0,
        uint32_t ns,
        const uint32_t (&sw)[128 * WPAD],
        const uint32_t (&sa)[64 * APAD],
        const float (&sws)[128 * CG],
        const int16_t (&ssq)[128 * CG],
        const float (&sas)[64 * CG],
        const float (&szp)[64 * CG]) {
        for (uint32_t gl = 0u; gl < ng; ++gl) {
            const uint32_t aw = gl * 4u;
            float as[8], az[8];
            #pragma unroll
            for (uint32_t t = 0u; t < 8u; ++t) {
                const uint32_t lt = wave * 8u + t;
                as[t] = sas[lt * CG + gl];
                az[t] = szp[lt * CG + gl];
            }
            #pragma unroll
            for (uint32_t i = 0u; i < 4u; ++i) {
                const uint32_t lr = lane + i * 32u;
                if (row0 + lr >= ns) continue;
                const uint32_t wb = lr * WPAD + aw;
                const uint32_t w0 = sw[wb + 0u];
                const uint32_t w1 = sw[wb + 1u];
                const uint32_t w2 = sw[wb + 2u];
                const uint32_t w3 = sw[wb + 3u];
                const float ws = sws[lr * CG + gl];
                const float sq = static_cast<float>(ssq[lr * CG + gl]);
                #pragma unroll
                for (uint32_t t = 0u; t < 8u; ++t) {
                    const uint32_t ab = (wave * 8u + t) * APAD + aw;
                    int d = 0;
                    d = w4a4_dot8_portable(sa[ab + 0u], w0, d);
                    d = w4a4_dot8_portable(sa[ab + 1u], w1, d);
                    d = w4a4_dot8_portable(sa[ab + 2u], w2, d);
                    d = w4a4_dot8_portable(sa[ab + 3u], w3, d);
                    acc[t][i] = fmaf(ws * as[t], static_cast<float>(d), fmaf(ws * az[t], sq, acc[t][i]));
                }
            }
        }
    }

    __device__ __forceinline__ void store(
        const Hix2W4a4GemmArgs& p,
        uint32_t wave,
        uint32_t lane,
        uint32_t row0,
        uint32_t tok0,
        bool apply_rs,
        bool out_f32,
        G_CPTR(float) rs_g) const {
        #pragma unroll
        for (uint32_t i = 0u; i < 4u; ++i) {
            const uint32_t row = row0 + lane + i * 32u;
            if (row >= p.ns) continue;
            const float rs = apply_rs ? rs_g[row] : 1.0f;
            #pragma unroll
            for (uint32_t t = 0u; t < 8u; ++t) {
                const uint32_t tok = tok0 + wave * 8u + t;
                if (tok >= p.M) continue;
                const float v = acc[t][i] * rs;
                const uint64_t off = static_cast<uint64_t>(tok) * p.out_stride + row;
                if (out_f32) reinterpret_cast<G_PTR(float)>(p.out_va)[off] = v;
                else reinterpret_cast<G_PTR(uint16_t)>(p.out_va)[off] = hix2_f2h_bits(v);
            }
        }
    }
};

#if defined(HIX2_RDNA3)
template <>
struct W4a4Tile64x128<true> {
    static constexpr uint32_t CG = 4u;
    static constexpr uint32_t WPAD = 17u;
    static constexpr uint32_t APAD = 17u;
    uint32_t wm;
    uint32_t wn;
    float acc[2][2][8];

    __device__ __forceinline__ void init(uint32_t wave, uint32_t) {
        wm = wave >> 2;
        wn = wave & 3u;
        #pragma unroll
        for (uint32_t tm = 0u; tm < 2u; ++tm)
            #pragma unroll
            for (uint32_t tn = 0u; tn < 2u; ++tn)
                #pragma unroll
                for (int i = 0; i < 8; ++i) acc[tm][tn][i] = 0.0f;
    }

    __device__ __forceinline__ void compute(
        uint32_t ng,
        uint32_t,
        uint32_t lane,
        uint32_t,
        uint32_t,
        const uint32_t (&sw)[128 * WPAD],
        const uint32_t (&sa)[64 * APAD],
        const float (&sws)[128 * CG],
        const int16_t (&ssq)[128 * CG],
        const float (&sas)[64 * CG],
        const float (&szp)[64 * CG]) {
        const hix2_i32x8 z8 = {0, 0, 0, 0, 0, 0, 0, 0};
        const uint32_t l16 = lane & 15u;
        for (uint32_t gl = 0u; gl < ng; ++gl) {
            const uint32_t aw = gl * 4u;
            #pragma unroll
            for (uint32_t tm = 0u; tm < 2u; ++tm) {
                const uint32_t ab = (wm * 32u + tm * 16u + l16) * APAD + aw;
                const hix2_i32x2 a0 = { static_cast<int>(sa[ab + 0u]), static_cast<int>(sa[ab + 1u]) };
                const hix2_i32x2 a1 = { static_cast<int>(sa[ab + 2u]), static_cast<int>(sa[ab + 3u]) };
                #pragma unroll
                for (uint32_t tn = 0u; tn < 2u; ++tn) {
                    const uint32_t lr = wn * 32u + tn * 16u + l16;
                    const uint32_t wb = lr * WPAD + aw;
                    const hix2_i32x2 b0 = { static_cast<int>(sw[wb + 0u]), static_cast<int>(sw[wb + 1u]) };
                    const hix2_i32x2 b1 = { static_cast<int>(sw[wb + 2u]), static_cast<int>(sw[wb + 3u]) };
                    const hix2_i32x8 d = hix2_wmma_i32_s4(a1, b1, hix2_wmma_i32_s4(a0, b0, z8));
                    const float ws = sws[lr * CG + gl];
                    const float sq = static_cast<float>(ssq[lr * CG + gl]);
                    #pragma unroll
                    for (int i = 0; i < 8; ++i) {
                        const uint32_t lm = wm * 32u + tm * 16u + static_cast<uint32_t>(hix2_wmma_row(static_cast<int>(lane), i));
                        const float as = sas[lm * CG + gl];
                        const float az = szp[lm * CG + gl];
                        acc[tm][tn][i] = fmaf(ws * as, static_cast<float>(d[i]), fmaf(ws * az, sq, acc[tm][tn][i]));
                    }
                }
            }
        }
    }

    __device__ __forceinline__ void store(
        const Hix2W4a4GemmArgs& p,
        uint32_t,
        uint32_t lane,
        uint32_t row0,
        uint32_t tok0,
        bool apply_rs,
        bool out_f32,
        G_CPTR(float) rs_g) const {
        const uint32_t l16 = lane & 15u;
        #pragma unroll
        for (uint32_t tn = 0u; tn < 2u; ++tn) {
            const uint32_t row = row0 + wn * 32u + tn * 16u + l16;
            if (row >= p.ns) continue;
            const float rs = apply_rs ? rs_g[row] : 1.0f;
            #pragma unroll
            for (uint32_t tm = 0u; tm < 2u; ++tm) {
                #pragma unroll
                for (int i = 0; i < 8; ++i) {
                    const uint32_t tok = tok0 + wm * 32u + tm * 16u + static_cast<uint32_t>(hix2_wmma_row(static_cast<int>(lane), i));
                    if (tok >= p.M) continue;
                    const float v = acc[tm][tn][i] * rs;
                    const uint64_t off = static_cast<uint64_t>(tok) * p.out_stride + row;
                    if (out_f32) reinterpret_cast<G_PTR(float)>(p.out_va)[off] = v;
                    else reinterpret_cast<G_PTR(uint16_t)>(p.out_va)[off] = hix2_f2h_bits(v);
                }
            }
        }
    }
};
#endif

} // namespace

// Pack FWHT-rotated INT8 activations [M, K] -> per-group-32 asymmetric INT4 [M, K/8].
// Grid: (m_tokens, ceil(k_cols / 256), 1), Block: (256, 1, 1) (8 Wave32 groups/CTA).
extern "C" __global__ __launch_bounds__(256)
void hix2_w4a4_pack_act_i8_to_i4(Hix2W4a4PackActArgs a) {
    const uint32_t m = blockIdx.x;
    const uint32_t g = blockIdx.y * 8u + (threadIdx.x >> 5);
    const uint32_t lane = threadIdx.x & 31u;
    if (m >= a.m_tokens || g * 32u >= a.k_cols || (a.k_cols & 31u) != 0u) return;

    const uint32_t groups = a.k_cols >> 5;
    const float x_sc = (a.x_sc_va != 0ull) ? reinterpret_cast<G_CPTR(float)>(a.x_sc_va)[m] : 1.0f;
    const int8_t xi = reinterpret_cast<G_CPTR(int8_t)>(a.x_i8_va)[static_cast<uint64_t>(m) * a.k_cols + g * 32u + lane];
    const float val = static_cast<float>(xi) * x_sc;

    const float vmax = hix2_wave_max_f32(val);
    const float vmin = -hix2_wave_max_f32(-val);
    const float span = vmax - vmin;
    const float sa = (span > 0.0f && isfinite(span)) ? (span * (1.0f / 15.0f)) : 0.0f;
    const float zp = (sa > 0.0f) ? (vmin + 8.0f * sa) : 0.0f;
    const float inv = (sa > 0.0f) ? (1.0f / sa) : 0.0f;
    const int q = (sa > 0.0f) ? w4a4_clamp_i4(static_cast<int>(rintf((val - zp) * inv))) : 0;

    w4a4_store_group32(
        reinterpret_cast<G_PTR(uint32_t)>(a.aq_va) + static_cast<uint64_t>(m) * (groups * 4u) + g * 4u,
        q, lane);
    if (lane == 0u) {
        const uint64_t gi = static_cast<uint64_t>(m) * groups + g;
        reinterpret_cast<G_PTR(float)>(a.sa_va)[gi] = sa;
        reinterpret_cast<G_PTR(float)>(a.zp_va)[gi] = zp;
    }
}

// Pack decoded INT8 weights [ns, K] (+ optional fp16 blk_scale) -> per-group-32 sym INT4 [ns, K/8].
// Grid: (ns, ceil(k_cols / 256), 1), Block: (256, 1, 1).
extern "C" __global__ __launch_bounds__(256)
void hix2_w4a4_pack_w_i8_to_i4(Hix2W4a4PackWArgs a) {
    const uint32_t r = blockIdx.x;
    const uint32_t g = blockIdx.y * 8u + (threadIdx.x >> 5);
    const uint32_t lane = threadIdx.x & 31u;
    if (r >= a.ns || g * 32u >= a.k_cols || (a.k_cols & 31u) != 0u) return;

    const uint32_t groups = a.k_cols >> 5;
    float bsc = 1.0f;
    if (a.blk_scale_va != 0ull && a.blk_k >= 32u && a.n_blk > 0u) {
        const uint32_t bi = (g * 32u) / a.blk_k;
        bsc = hix2_h_bits2f(reinterpret_cast<G_CPTR(uint16_t)>(a.blk_scale_va)[static_cast<uint64_t>(r) * a.n_blk + bi]);
    }
    const int8_t wi = reinterpret_cast<G_CPTR(int8_t)>(a.w_i8_va)[static_cast<uint64_t>(r) * a.k_cols + g * 32u + lane];
    const float val = static_cast<float>(wi) * bsc;
    const float amax = hix2_wave_max_f32(fabsf(val));

    uint16_t ws_h = 0u;
    float inv = 0.0f;
    if (amax > 0.0f && isfinite(amax)) {
        float ws_f = amax * (1.0f / 7.0f);
        if (ws_f > 65504.0f) ws_f = 65504.0f;
        ws_h = hix2_f2h_bits(ws_f);
        const float s_q = hix2_h_bits2f(ws_h);
        if (s_q > 0.0f && isfinite(s_q)) inv = 1.0f / s_q;
        else ws_h = 0u;
    }
    const int q = (inv > 0.0f) ? w4a4_clamp_i4(static_cast<int>(rintf(val * inv))) : 0;
    const int sq = w4a4_wave_sum_i32(q);

    w4a4_store_group32(
        reinterpret_cast<G_PTR(uint32_t)>(a.wq_va) + static_cast<uint64_t>(r) * (groups * 4u) + g * 4u,
        q, lane);
    if (lane == 0u) {
        const uint64_t gi = static_cast<uint64_t>(r) * groups + g;
        reinterpret_cast<G_PTR(uint16_t)>(a.ws_va)[gi] = ws_h;
        reinterpret_cast<G_PTR(int16_t)>(a.sumq_va)[gi] = static_cast<int16_t>(sq);
    }
}

// Convert MXFP4 E2M1 + UE8M0/32 weights [ns, K/2] -> per-group-32 sym INT4 [ns, K/8].
// Grid: (ns, ceil(k_cols / 256), 1), Block: (256, 1, 1).
extern "C" __global__ __launch_bounds__(256)
void hix2_w4a4_pack_w_mxfp4_to_i4(Hix2W4a4PackWArgs a) {
    const uint32_t r = blockIdx.x;
    const uint32_t g = blockIdx.y * 8u + (threadIdx.x >> 5);
    const uint32_t lane = threadIdx.x & 31u;
    if (r >= a.ns || g * 32u >= a.k_cols || (a.k_cols & 31u) != 0u) return;

    const uint32_t groups = a.k_cols >> 5;
    const uint8_t e8 = reinterpret_cast<G_CPTR(uint8_t)>(a.blk_scale_va)[static_cast<uint64_t>(r) * groups + g];
    const float esc = (e8 == 255u) ? 0.0f : ldexpf(1.0f, static_cast<int>(e8) - 127);
    const uint8_t packed = reinterpret_cast<G_CPTR(uint8_t)>(a.w_i8_va)[static_cast<uint64_t>(r) * (a.k_cols >> 1) + g * 16u + (lane >> 1)];
    const uint32_t nib = ((lane & 1u) == 0u) ? (packed & 0xFu) : (packed >> 4);
    const float val = w4a4_e2m1_to_f32(nib) * esc;
    const float amax = hix2_wave_max_f32(fabsf(val));

    uint16_t ws_h = 0u;
    float inv = 0.0f;
    if (amax > 0.0f && isfinite(amax)) {
        float ws_f = amax * (1.0f / 7.0f);
        if (ws_f > 65504.0f) ws_f = 65504.0f;
        ws_h = hix2_f2h_bits(ws_f);
        const float s_q = hix2_h_bits2f(ws_h);
        if (s_q > 0.0f && isfinite(s_q)) inv = 1.0f / s_q;
        else ws_h = 0u;
    }
    const int q = (inv > 0.0f) ? w4a4_clamp_i4(static_cast<int>(rintf(val * inv))) : 0;
    const int sq = w4a4_wave_sum_i32(q);

    w4a4_store_group32(
        reinterpret_cast<G_PTR(uint32_t)>(a.wq_va) + static_cast<uint64_t>(r) * (groups * 4u) + g * 4u,
        q, lane);
    if (lane == 0u) {
        const uint64_t gi = static_cast<uint64_t>(r) * groups + g;
        reinterpret_cast<G_PTR(uint16_t)>(a.ws_va)[gi] = ws_h;
        reinterpret_cast<G_PTR(int16_t)>(a.sumq_va)[gi] = static_cast<int16_t>(sq);
    }
}

// Opt-in W4A4 tiled GEMM: BM=64 x BN=128, CH=16 words (4 g32 groups = 128 K/tile).
// Grid: (ceil(ns / 128), ceil(M / 64), 1), Block: (256, 1, 1).
extern "C" __global__ __launch_bounds__(256)
void hix2_w4a4_gemm_64x128(Hix2W4a4GemmArgs p) {
    constexpr uint32_t BM = 64u;
    constexpr uint32_t BN = 128u;
    constexpr uint32_t CH = 16u;
    constexpr uint32_t CG = 4u;
    constexpr uint32_t WPAD = 17u;
    constexpr uint32_t APAD = 17u;

    __shared__ uint32_t sw[BN * WPAD];
    __shared__ uint32_t sa[BM * APAD];
    __shared__ float sws[BN * CG];
    __shared__ int16_t ssq[BN * CG];
    __shared__ float sas[BM * CG];
    __shared__ float szp[BM * CG];

    const uint32_t tid = static_cast<uint32_t>(threadIdx.x);
    const uint32_t lane = tid & 31u;
    const uint32_t wave = tid >> 5u;
    const uint32_t row0 = static_cast<uint32_t>(blockIdx.x) * BN;
    const uint32_t tok0 = static_cast<uint32_t>(blockIdx.y) * BM;
    if (tok0 >= p.M || row0 >= p.ns || (p.K & 31u) != 0u) return;

    const uint32_t groups = p.K >> 5;
    const uint32_t k_words = p.K >> 3;
    G_CPTR(uint32_t) wq = reinterpret_cast<G_CPTR(uint32_t)>(p.wq_va);
    G_CPTR(uint32_t) aq = reinterpret_cast<G_CPTR(uint32_t)>(p.aq_va);
    G_CPTR(uint16_t) ws_g = reinterpret_cast<G_CPTR(uint16_t)>(p.ws_va);
    G_CPTR(int16_t) sumq_g = reinterpret_cast<G_CPTR(int16_t)>(p.sumq_va);
    G_CPTR(float) sa_g = reinterpret_cast<G_CPTR(float)>(p.sa_va);
    G_CPTR(float) zp_g = reinterpret_cast<G_CPTR(float)>(p.zp_va);
    G_CPTR(float) rs_g = reinterpret_cast<G_CPTR(float)>(p.row_scale_va);
    const bool apply_rs = ((p.flags & HIX2_W4A4_FLAG_APPLY_RS) != 0u) && (rs_g != nullptr);
    const bool out_f32 = (p.flags & HIX2_W4A4_FLAG_OUT_F32) != 0u;

    W4a4Tile64x128<> tile;
    tile.init(wave, lane);

    for (uint32_t k0 = 0u; k0 < k_words; k0 += CH) {
        for (uint32_t idx = tid; idx < BN * CH; idx += 256u) {
            const uint32_t lr = idx >> 4;
            const uint32_t cw = idx & 15u;
            const uint32_t row = row0 + lr;
            sw[lr * WPAD + cw] = (row < p.ns && k0 + cw < k_words) ? wq[static_cast<uint64_t>(row) * k_words + k0 + cw] : 0u;
        }
        for (uint32_t idx = tid; idx < BM * CH; idx += 256u) {
            const uint32_t lt = idx >> 4;
            const uint32_t cw = idx & 15u;
            const uint32_t tok = tok0 + lt;
            sa[lt * APAD + cw] = (tok < p.M && k0 + cw < k_words) ? aq[static_cast<uint64_t>(tok) * k_words + k0 + cw] : 0u;
        }
        for (uint32_t idx = tid; idx < BN * CG; idx += 256u) {
            const uint32_t lr = idx >> 2;
            const uint32_t gg = idx & 3u;
            const uint32_t row = row0 + lr;
            const uint32_t g = (k0 >> 2) + gg;
            float ws = 0.0f;
            int16_t sq = 0;
            if (row < p.ns && g < groups) {
                const uint64_t gi = static_cast<uint64_t>(row) * groups + g;
                ws = hix2_h_bits2f(ws_g[gi]);
                sq = sumq_g[gi];
            }
            sws[lr * CG + gg] = ws;
            ssq[lr * CG + gg] = sq;
        }
        for (uint32_t idx = tid; idx < BM * CG; idx += 256u) {
            const uint32_t lt = idx >> 2;
            const uint32_t gg = idx & 3u;
            const uint32_t tok = tok0 + lt;
            const uint32_t g = (k0 >> 2) + gg;
            float as = 0.0f, az = 0.0f;
            if (tok < p.M && g < groups) {
                const uint64_t gi = static_cast<uint64_t>(tok) * groups + g;
                as = sa_g[gi];
                az = zp_g[gi];
            }
            sas[lt * CG + gg] = as;
            szp[lt * CG + gg] = az;
        }
        __syncthreads();

        const uint32_t ng = (k_words - k0 >= CH) ? CG : ((k_words - k0) >> 2);
        tile.compute(ng, wave, lane, row0, p.ns, sw, sa, sws, ssq, sas, szp);
        __syncthreads();
    }

    tile.store(p, wave, lane, row0, tok0, apply_rs, out_f32, rs_g);
}
