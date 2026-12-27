// HIX2-KIR Unified HI4 Fused 2-Kernel RDNA3/RDNA2 Runtime Pipeline.
//
// Canonical HI4 contract (single version):
//   - midrise16 (q in [-8, 7] represents q + 0.5) x sym15 (q_a in [-7, 7])
//   - sa_sum = 0.5 * sum_a * sa packed as half2(sa, sa_sum) (4 B/group, zero extra weight bytes)
//   - had_block in {32, 64, 128}, group_size in {32, 128}, K_out in 0..16
//   - SignRot (hi4_rot_signs), opt-in use_asym_zp (FC2/down_proj)
//
// Kernel 1: hix2_hi4_fused_act_prep
//   Single coalesced uint4 (8 x f16) load -> in-reg K_out gather+zero (wave-range skipped)
//   -> SignRot -> zero-LDS Wave32 FWHT (H_32/H_64/H_128) -> in-reg amax/sum_a/quant
//   -> zero-shuffle 8-nibble pack -> coalesced uint32 store + half2(sa, sa_sum) store.
//
// Kernel 2: hix2_hi4_gemm_{g32,g128}[_asym][_128x128]_fused_epilogue
//   Double-buffered 16B-aligned uint4 loads -> LDS -> ds_load_b128 into
//   v_wmma_i32_16x16x16_iu4 (RDNA3) / v_dot8_i32_i4 (RDNA2) / widened sdot4 (RDNA1)
//   -> exact per-group 0.5*sum_a (+ optional zp*(sum_w + 0.5*G)) epilogue
//   -> hoisted s1[r] multiply -> fused K_out outlier residual -> coalesced store.

#include "hix2_common.h"
#include "hix2_hi4_codec.h"
#include "hix2_kir_hi4.h"
#include "hix2_kir_mall.h"
#include "hix2_kir_mma.h"

namespace {

__device__ __forceinline__ int hi4_clamp_i4(int q, int lo, int hi) {
    return (q < lo) ? lo : ((q > hi) ? hi : q);
}

__device__ __forceinline__ float hi4_group_max(float v, uint32_t g) {
    v = fmaxf(v, hix2_kir::shfl_xor_f32<1>(v));
    v = fmaxf(v, hix2_kir::shfl_xor_f32<2>(v));
    if (g >= 128u) {
        v = fmaxf(v, hix2_kir::shfl_xor_f32<4>(v));
        v = fmaxf(v, hix2_kir::shfl_xor_f32<8>(v));
    }
    return v;
}

__device__ __forceinline__ int hi4_group_sum(int v, uint32_t g) {
    v += hix2_kir::shfl_xor_i32<1>(v);
    v += hix2_kir::shfl_xor_i32<2>(v);
    if (g >= 128u) {
        v += hix2_kir::shfl_xor_i32<4>(v);
        v += hix2_kir::shfl_xor_i32<8>(v);
    }
    return v;
}

__device__ __forceinline__ uint32_t hi4_sext_i4x4_to_i8x4(uint32_t u) {
    // Sign-extend 4 low-nibble values in each byte without carry/borrow (0x08 * 0x1E == 0xF0).
    return u | ((u & 0x08080808u) * 0x1Eu);
}

__device__ __forceinline__ int hi4_dot8_portable(uint32_t a, uint32_t b, int acc) {
    if constexpr (hix2_kir::kTargetArch.has_dot8_i4) {
        return hix2_kir::kir_dot8_i4(a, b, acc);
    } else {
        const uint32_t ae = hi4_sext_i4x4_to_i8x4(a & 0x0F0F0F0Fu);
        const uint32_t be = hi4_sext_i4x4_to_i8x4(b & 0x0F0F0F0Fu);
        const uint32_t ao = hi4_sext_i4x4_to_i8x4((a >> 4) & 0x0F0F0F0Fu);
        const uint32_t bo = hi4_sext_i4x4_to_i8x4((b >> 4) & 0x0F0F0F0Fu);
        acc = hix2_kir::kir_dot4_i8(ae, be, acc);
        acc = hix2_kir::kir_dot4_i8(ao, bo, acc);
        return acc;
    }
}

__device__ __forceinline__ uint4 hi4_load_u4_nt(G_CPTR(uint4) p) {
    const v4u32 v = __builtin_nontemporal_load(reinterpret_cast<G_CPTR(v4u32)>(p));
    return make_uint4(v[0], v[1], v[2], v[3]);
}

__device__ __forceinline__ float hi4_unpack_f16_lo(uint32_t p) {
    return hix2_h_bits2f(static_cast<uint16_t>(p & 0xFFFFu));
}
__device__ __forceinline__ float hi4_unpack_f16_hi(uint32_t p) {
    return hix2_h_bits2f(static_cast<uint16_t>(p >> 16));
}

// ---------------------------------------------------------------------------
// Kernel 1: Fused Activation Prep (`hix2_hi4_fused_act_prep`)
// Grid: (ceil(K / 2048), M, 1), Block: (256, 1, 1) (8 Wave32s, 256 elems/wave)
// ---------------------------------------------------------------------------
__device__ __forceinline__ void hi4_act_prep_impl(const hix2_kir::Hix2Hi4ActPrepArgs& a) {
    const uint32_t tid = static_cast<uint32_t>(threadIdx.x);
    const uint32_t lane = tid & 31u;
    const uint32_t wave_k = static_cast<uint32_t>(blockIdx.x) * 8u + (tid >> 5);
    const uint32_t m = static_cast<uint32_t>(blockIdx.y);
    const uint32_t k0 = wave_k * 256u;
    if (m >= a.M || k0 >= a.K) return;

    const uint32_t c_base = k0 + lane * 8u;
    const uint32_t k_v4 = a.K >> 3;
    const uint4 raw_u4 = reinterpret_cast<G_CPTR(uint4)>(a.x_va)[static_cast<uint64_t>(m) * k_v4 + (c_base >> 3)];

    uint16_t raw_h[8];
    raw_h[0] = static_cast<uint16_t>(raw_u4.x & 0xFFFFu);
    raw_h[1] = static_cast<uint16_t>(raw_u4.x >> 16);
    raw_h[2] = static_cast<uint16_t>(raw_u4.y & 0xFFFFu);
    raw_h[3] = static_cast<uint16_t>(raw_u4.y >> 16);
    raw_h[4] = static_cast<uint16_t>(raw_u4.z & 0xFFFFu);
    raw_h[5] = static_cast<uint16_t>(raw_u4.z >> 16);
    raw_h[6] = static_cast<uint16_t>(raw_u4.w & 0xFFFFu);
    raw_h[7] = static_cast<uint16_t>(raw_u4.w >> 16);

    float v[8];
    #pragma unroll
    for (int i = 0; i < 8; ++i) v[i] = hix2_h_bits2f(raw_h[i]);

    // Pre-FWHT K_out outlier gather + zero (wave-range skipped when no outlier overlaps [k0, k0+255]).
    if (a.k_out > 0u && a.esc_cols_va != 0ull) {
        G_CPTR(int32_t) esc = reinterpret_cast<G_CPTR(int32_t)>(a.esc_cols_va);
        const int32_t esc_lo = esc[0];
        const int32_t esc_hi = esc[a.k_out - 1u];
        if (esc_hi >= static_cast<int32_t>(k0) && esc_lo < static_cast<int32_t>(k0 + 256u)) {
            G_PTR(uint16_t) x_out = reinterpret_cast<G_PTR(uint16_t)>(a.x_out_va);
            for (uint32_t j = 0u; j < a.k_out; ++j) {
                const int32_t col = esc[j];
                if (col >= static_cast<int32_t>(c_base) && col < static_cast<int32_t>(c_base + 8u)) {
                    const uint32_t idx = static_cast<uint32_t>(col) - c_base;
                    if (x_out != nullptr) {
                        x_out[static_cast<uint64_t>(m) * a.k_out + j] = raw_h[idx];
                    }
                    #pragma unroll
                    for (int i = 0; i < 8; ++i) {
                        if (idx == static_cast<uint32_t>(i)) v[i] = 0.0f;
                    }
                }
            }
        }
    }

    // Apply SignRot (+/-1 int8_t) + zero-LDS Wave32 orthonormal Sylvester FWHT (H_32 / H_64 / H_128).
    // When rotation == "none" (rot_signs_va == 0), skip both SignRot and FWHT while keeping
    // pre-FWHT K_out outlier gather/zero and activation quantization intact.
    if (a.rot_signs_va != 0ull) {
        const uint2 sb = reinterpret_cast<G_CPTR(uint2)>(a.rot_signs_va)[c_base >> 3];
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            const int8_t s0 = static_cast<int8_t>((sb.x >> (i * 8)) & 0xFFu);
            const int8_t s1 = static_cast<int8_t>((sb.y >> (i * 8)) & 0xFFu);
            v[i] *= static_cast<float>(s0);
            v[i + 4] *= static_cast<float>(s1);
        }
        hix2_kir::hi4_fwht8_wave32(v, a.had_block);
    }

    const bool use_asym = (a.flags & HIX2_HI4_FLAG_ASYM_ZP) != 0u;
    const uint32_t G = a.group_size;

    float sa_f = 0.0f;
    float zp_f = 0.0f;
    float inv = 0.0f;
    int q_lo = -7;
    if (use_asym) {
        float lmax = v[0], lmin = v[0];
        #pragma unroll
        for (int i = 1; i < 8; ++i) {
            lmax = fmaxf(lmax, v[i]);
            lmin = fminf(lmin, v[i]);
        }
        const float vmax = hi4_group_max(lmax, G);
        const float vmin = -hi4_group_max(-lmin, G);
        const float span = vmax - vmin;
        if (span > 0.0f && isfinite(span)) {
            const float raw_sa = fminf(span * (1.0f / 15.0f), 65504.0f);
            sa_f = hix2_h_bits2f(hix2_f2h_bits(raw_sa));
            if (sa_f > 0.0f && isfinite(sa_f)) {
                zp_f = hix2_h_bits2f(hix2_f2h_bits(vmin + 8.0f * sa_f));
                inv = 1.0f / sa_f;
            }
        }
        q_lo = -8;
    } else {
        float amax = fabsf(v[0]);
        #pragma unroll
        for (int i = 1; i < 8; ++i) amax = fmaxf(amax, fabsf(v[i]));
        amax = hi4_group_max(amax, G);
        if (amax > 0.0f && isfinite(amax)) {
            const float raw_sa = fminf(amax * (1.0f / 7.0f), 65504.0f);
            sa_f = hix2_h_bits2f(hix2_f2h_bits(raw_sa));
            if (sa_f > 0.0f && isfinite(sa_f)) inv = 1.0f / sa_f;
            else sa_f = 0.0f;
        }
    }

    // Zero-shuffle local 8-nibble pack -> coalesced global_store_b32!
    uint32_t packed = 0u;
    int sum_a = 0;
    if (inv > 0.0f) {
        #pragma unroll
        for (int i = 0; i < 8; ++i) {
            const float shifted = use_asym ? (v[i] - zp_f) : v[i];
            const int q = hi4_clamp_i4(static_cast<int>(rintf(shifted * inv)), q_lo, 7);
            sum_a += q;
            packed |= (static_cast<uint32_t>(q) & 0xFu) << (i * 4);
        }
    }
    const int g_sum_a = hi4_group_sum(sum_a, G);

    reinterpret_cast<G_PTR(uint32_t)>(a.aq_va)[static_cast<uint64_t>(m) * k_v4 + (c_base >> 3)] = packed;

    const uint32_t g_mask = (G >= 128u) ? 15u : 3u;
    if ((lane & g_mask) == 0u) {
        const uint32_t groups = (G >= 128u) ? (a.K >> 7) : (a.K >> 5);
        const uint32_t g_idx = (G >= 128u) ? (c_base >> 7) : (c_base >> 5);
        const uint64_t out_gi = static_cast<uint64_t>(m) * groups + g_idx;
        const float sa_sum = hix2_kir::hi4_sa_sum(sa_f, g_sum_a);
        reinterpret_cast<G_PTR(uint32_t)>(a.sa_sum_va)[out_gi] = hix2_kir::hi4_pack_half2(sa_f, sa_sum);
        if (use_asym && a.zp_va != 0ull) {
            reinterpret_cast<G_PTR(uint16_t)>(a.zp_va)[out_gi] = hix2_f2h_bits(zp_f);
        }
    }
}

// ---------------------------------------------------------------------------
// Kernel 2: Double-Buffered Fused HI4 GEMM + K_out Epilogue
//   - RDNA3 (gfx11xx): v_wmma_i32_16x16x16_iu4_w32, 16B uint4 -> LDS -> ds_load_b128
//   - RDNA2 (gfx103x): v_dot8_i32_i4
//   - RDNA1 (gfx101x): widened sdot4
//   - CH = 16 words = 128 K elements per double-buffered LDS stage
//   - G = 32 (CG = 4 groups/chunk) or G = 128 (APEX4, CG = 1 group/chunk, 8 back-to-back WMMAs in int32!)
// ---------------------------------------------------------------------------
template <uint32_t BM, uint32_t BN, uint32_t G, bool ASYM, bool HasWmma = hix2_kir::kTargetArch.has_wmma_i4>
struct Hi4GemmTile {
    static constexpr uint32_t CH = 16u;
    static constexpr uint32_t CG = 128u / G; // 4 (g32) or 1 (g128)
    static constexpr uint32_t WPAD = 17u;
    static constexpr uint32_t APAD = 17u;
    static constexpr bool kVec16 = false;

    static constexpr uint32_t kThreads = 256u;
    static constexpr bool kHasAsyncPf = false;

    struct PfRegs {};

    struct ScaleBuf {
        float s2[BN * CG];
        float sw_eff[ASYM ? (BN * CG) : 1u]; // only used when ASYM
        float sa[BM * CG];
        float sa_sum[BM * CG];
        float zp[ASYM ? (BM * CG) : 1u];     // only used when ASYM
    };

    float acc[8][4];

    __device__ __forceinline__ void init(uint32_t, uint32_t) {
        #pragma unroll
        for (uint32_t t = 0u; t < 8u; ++t)
            #pragma unroll
            for (uint32_t i = 0u; i < 4u; ++i) acc[t][i] = 0.0f;
    }

    __device__ __forceinline__ static void load_tiles_to_lds(
        const hix2_kir::Hix2Hi4GemmArgs& p,
        uint32_t tid,
        uint32_t row0,
        uint32_t tok0,
        uint32_t k0,
        uint32_t k_words,
        uint32_t groups,
        float mid_bias,
        uint32_t (&sw)[BN * WPAD],
        uint32_t (&sa)[BM * APAD],
        ScaleBuf& sc) {
        G_CPTR(uint32_t) wq = reinterpret_cast<G_CPTR(uint32_t)>(p.wq_va);
        G_CPTR(uint32_t) aq = reinterpret_cast<G_CPTR(uint32_t)>(p.aq_va);
        G_CPTR(uint8_t) s2_g = reinterpret_cast<G_CPTR(uint8_t)>(p.s2_va);
        G_CPTR(uint32_t) ss_g = reinterpret_cast<G_CPTR(uint32_t)>(p.sa_sum_va);
        G_CPTR(int32_t) sumq_g = reinterpret_cast<G_CPTR(int32_t)>(p.sumq_va);
        G_CPTR(uint16_t) zp_g = reinterpret_cast<G_CPTR(uint16_t)>(p.zp_va);

        for (uint32_t idx = tid; idx < BN * CH; idx += 256u) {
            const uint32_t lr = idx >> 4;
            const uint32_t cw = idx & 15u;
            const uint32_t row = row0 + lr;
            sw[lr * WPAD + cw] = (row < p.N && k0 + cw < k_words) ? wq[static_cast<uint64_t>(row) * k_words + k0 + cw] : 0u;
        }
        for (uint32_t idx = tid; idx < BM * CH; idx += 256u) {
            const uint32_t lt = idx >> 4;
            const uint32_t cw = idx & 15u;
            const uint32_t tok = tok0 + lt;
            sa[lt * APAD + cw] = (tok < p.M && k0 + cw < k_words) ? aq[static_cast<uint64_t>(tok) * k_words + k0 + cw] : 0u;
        }
        const uint32_t g0 = (G == 128u) ? (k0 >> 4) : (k0 >> 2);
        for (uint32_t idx = tid; idx < BN * CG; idx += 256u) {
            const uint32_t lr = (CG == 1u) ? idx : (idx >> 2);
            const uint32_t gg = (CG == 1u) ? 0u : (idx & 3u);
            const uint32_t row = row0 + lr;
            const uint32_t g = g0 + gg;
            float s2 = 0.0f, swe = 0.0f;
            if (row < p.N && g < groups) {
                const uint64_t gi = static_cast<uint64_t>(row) * groups + g;
                s2 = hix2_kir::hi4_e4m3_to_f32(s2_g[gi]);
                if constexpr (ASYM) {
                    const float sw = (sumq_g != nullptr) ? static_cast<float>(sumq_g[gi]) : 0.0f;
                    swe = sw + mid_bias;
                }
            }
            sc.s2[lr * CG + gg] = s2;
            if constexpr (ASYM) sc.sw_eff[lr * CG + gg] = swe;
        }
        for (uint32_t idx = tid; idx < BM * CG; idx += 256u) {
            const uint32_t lt = (CG == 1u) ? idx : (idx >> 2);
            const uint32_t gg = (CG == 1u) ? 0u : (idx & 3u);
            const uint32_t tok = tok0 + lt;
            const uint32_t g = g0 + gg;
            float as = 0.0f, asum = 0.0f, az = 0.0f;
            if (tok < p.M && g < groups) {
                const uint64_t gi = static_cast<uint64_t>(tok) * groups + g;
                const uint32_t hp = ss_g[gi];
                as = hi4_unpack_f16_lo(hp);
                asum = hi4_unpack_f16_hi(hp);
                if constexpr (ASYM) az = (zp_g != nullptr) ? hix2_h_bits2f(zp_g[gi]) : 0.0f;
            }
            sc.sa[lt * CG + gg] = as;
            sc.sa_sum[lt * CG + gg] = asum;
            if constexpr (ASYM) sc.zp[lt * CG + gg] = az;
        }
    }

    __device__ __forceinline__ void compute(
        uint32_t ng,
        uint32_t wave,
        uint32_t lane,
        uint32_t row0,
        uint32_t N,
        const uint32_t (&sw)[BN * WPAD],
        const uint32_t (&sa)[BM * APAD],
        const ScaleBuf& sc) {
        constexpr uint32_t GW = G / 8u; // 4 (g32) or 16 (g128)
        for (uint32_t gl = 0u; gl < ng; ++gl) {
            const uint32_t aw = gl * GW;
            #pragma unroll
            for (uint32_t i = 0u; i < 4u; ++i) {
                const uint32_t lr = lane + i * 32u;
                if (row0 + lr >= N) continue;
                const uint32_t wb = lr * WPAD + aw;
                #pragma unroll
                for (uint32_t t = 0u; t < 8u; ++t) {
                    const uint32_t lt = wave * 8u + t;
                    const uint32_t ab = lt * APAD + aw;
                    int d = 0;
                    #pragma unroll 4
                    for (uint32_t kw = 0u; kw < GW; ++kw) {
                        d = hi4_dot8_portable(sa[ab + kw], sw[wb + kw], d);
                    }
                    const float s2 = sc.s2[lr * CG + gl];
                    const float as = sc.sa[lt * CG + gl];
                    const float asum = sc.sa_sum[lt * CG + gl];
                    float term = fmaf(as, static_cast<float>(d), asum);
                    if constexpr (ASYM) term = fmaf(sc.zp[lt * CG + gl], sc.sw_eff[lr * CG + gl], term);
                    acc[t][i] = fmaf(s2, term, acc[t][i]);
                }
                __builtin_amdgcn_sched_barrier(0);
            }
        }
    }

    __device__ __forceinline__ void store(
        const hix2_kir::Hix2Hi4GemmArgs& p,
        uint32_t wave,
        uint32_t lane,
        uint32_t row0,
        uint32_t tok0,
        uint32_t* = nullptr) const {
        G_CPTR(uint16_t) s1_g = reinterpret_cast<G_CPTR(uint16_t)>(p.s1_va);
        G_CPTR(uint16_t) x_out_g = reinterpret_cast<G_CPTR(uint16_t)>(p.x_out_va);
        G_CPTR(int8_t) esc_cw_g = reinterpret_cast<G_CPTR(int8_t)>(p.esc_cw8_va);
        G_CPTR(uint16_t) esc_cs_g = reinterpret_cast<G_CPTR(uint16_t)>(p.esc_cs_va);
        const bool out_f32 = (p.flags & HIX2_HI4_FLAG_OUT_F32) != 0u;
        const bool has_out = (p.k_out > 0u && x_out_g != nullptr && esc_cw_g != nullptr && esc_cs_g != nullptr);

        #pragma unroll
        for (uint32_t i = 0u; i < 4u; ++i) {
            const uint32_t row = row0 + lane + i * 32u;
            if (row >= p.N) continue;
            const float s1 = (s1_g != nullptr) ? hix2_h_bits2f(s1_g[row]) : 1.0f;
            #pragma unroll
            for (uint32_t t = 0u; t < 8u; ++t) {
                const uint32_t tok = tok0 + wave * 8u + t;
                if (tok >= p.M) continue;
                float v = acc[t][i] * s1;
                if (has_out) {
                    const size_t x_base = static_cast<size_t>(tok) * p.k_out;
                    const size_t w_base = static_cast<size_t>(row) * p.k_out;
                    for (uint32_t j = 0u; j < p.k_out; ++j) {
                        const float xo = hix2_h_bits2f(x_out_g[x_base + j]);
                        const float ew = static_cast<float>(esc_cw_g[w_base + j]) * hix2_h_bits2f(esc_cs_g[j]);
                        v = fmaf(xo, ew, v);
                    }
                }
                const uint64_t off = static_cast<uint64_t>(tok) * p.out_stride + row;
                if (out_f32) reinterpret_cast<G_PTR(float)>(p.out_va)[off] = v;
                else reinterpret_cast<G_PTR(uint16_t)>(p.out_va)[off] = hix2_f2h_bits(v);
            }
        }
    }
};

template <uint32_t BM, uint32_t BN, uint32_t G, bool ASYM>
struct Hi4GemmTile<BM, BN, G, ASYM, true> {
    static constexpr uint32_t CH = 16u;       // 16 u32 words = 128 K elements
    static constexpr uint32_t CG = 128u / G;  // 4 (g32) or 1 (g128)
    static constexpr bool kPad20 = (G == 128u); // bank-conflict-free 16B-aligned stride: +20% measured WMMA on RX 7900 XTX
    static constexpr uint32_t WPAD = kPad20 ? 20u : 16u;
    static constexpr uint32_t APAD = kPad20 ? 20u : 16u;
    static constexpr bool kVec16 = true;
    static constexpr uint32_t kThreads = (BM == 128u && BN == 128u) ? 512u : 256u;
    static constexpr uint32_t MT = 2u;   // 2x2 = 4 tiles/wave (32 accum VGPRs!) for both 64x128(256t) and 128x128(512t)
    static constexpr uint32_t NT = 2u;
    static constexpr bool kHasAsyncPf = (G == 128u) && (hix2_kir::kTargetArch.vgprs_per_simd >= 1536u); // +30% DRAM/WMMA overlap on 1536-VGPR RDNA3; 0 spills on 1024-VGPR gfx1102
    static constexpr uint32_t kWSteps = (BN * 4u) / kThreads;
    static constexpr uint32_t kASteps = (BM * 4u) / kThreads;

    struct PfRegs {
        uint4 w[kWSteps];
        uint4 a[kASteps];
    };

    struct ScaleBuf {
        float s2[CG][BN];
        float sw_eff[ASYM ? CG : 1u][ASYM ? BN : 1u];
        uint32_t ss_pk[CG][BM]; // packed half2(sa, sa_sum): 2x smaller LDS & 2x fewer ds_loads
        float zp[ASYM ? CG : 1u][ASYM ? BM : 1u];
    };

    uint32_t wm;
    uint32_t wn;
    float acc[MT][NT][8];

    __device__ __forceinline__ static uint32_t swz_off(uint32_t row, uint32_t cg) {
        if constexpr (kPad20) return row * 20u + (cg << 2);
        else return row * 16u + ((cg ^ (row & 3u)) << 2);
    }

    __device__ __forceinline__ void init(uint32_t wave, uint32_t) {
        if constexpr (BM == 128u && BN == 128u) {
            wm = wave >> 2;  // 512 threads = 16 waves = 4x4 grid -> 2x2 tiles/wave (32 accum VGPRs!)
            wn = wave & 3u;
        } else {
            wm = wave >> 2;  // 256 threads = 8 waves = 2x4 grid -> 2x2 tiles/wave
            wn = wave & 3u;
        }
        #pragma unroll
        for (uint32_t tm = 0u; tm < MT; ++tm)
            #pragma unroll
            for (uint32_t tn = 0u; tn < NT; ++tn)
                #pragma unroll
                for (int i = 0; i < 8; ++i) acc[tm][tn][i] = 0.0f;
    }

    __device__ __forceinline__ static void prefetch_global_wa(
        const hix2_kir::Hix2Hi4GemmArgs& p,
        uint32_t tid,
        uint32_t row0,
        uint32_t tok0,
        uint32_t k0,
        uint32_t k_words,
        PfRegs& pf) {
        const uint32_t k_v4 = k_words >> 2;
        const uint32_t kv0 = k0 >> 2;
        G_CPTR(uint4) wq4 = reinterpret_cast<G_CPTR(uint4)>(p.wq_va);
        G_CPTR(uint4) aq4 = reinterpret_cast<G_CPTR(uint4)>(p.aq_va);
        #pragma unroll
        for (uint32_t st = 0u; st < kWSteps; ++st) {
            const uint32_t idx = tid + st * kThreads;
            const uint32_t lr = idx >> 2;
            const uint32_t cg = idx & 3u;
            const uint32_t row = row0 + lr;
            uint4 v = make_uint4(0u, 0u, 0u, 0u);
            if (row < p.N && kv0 + cg < k_v4) v = wq4[static_cast<uint64_t>(row) * k_v4 + kv0 + cg];
            pf.w[st] = v;
        }
        #pragma unroll
        for (uint32_t st = 0u; st < kASteps; ++st) {
            const uint32_t idx = tid + st * kThreads;
            const uint32_t lt = idx >> 2;
            const uint32_t cg = idx & 3u;
            const uint32_t tok = tok0 + lt;
            uint4 v = make_uint4(0u, 0u, 0u, 0u);
            if (tok < p.M && kv0 + cg < k_v4) v = aq4[static_cast<uint64_t>(tok) * k_v4 + kv0 + cg];
            pf.a[st] = v;
        }
    }

    __device__ __forceinline__ static void commit_scales_to_lds(
        const hix2_kir::Hix2Hi4GemmArgs& p,
        uint32_t tid,
        uint32_t row0,
        uint32_t tok0,
        uint32_t k0,
        uint32_t groups,
        float mid_bias,
        ScaleBuf& sc) {
        G_CPTR(uint8_t) s2_g = reinterpret_cast<G_CPTR(uint8_t)>(p.s2_va);
        G_CPTR(uint32_t) ss_g = reinterpret_cast<G_CPTR(uint32_t)>(p.sa_sum_va);
        G_CPTR(int32_t) sumq_g = reinterpret_cast<G_CPTR(int32_t)>(p.sumq_va);
        G_CPTR(uint16_t) zp_g = reinterpret_cast<G_CPTR(uint16_t)>(p.zp_va);
        const uint32_t g0 = (G == 128u) ? (k0 >> 4) : (k0 >> 2);

        if constexpr (BN * CG <= kThreads) {
            if (tid < BN * CG) {
                const uint32_t lr = (CG == 1u) ? tid : (tid >> 2);
                const uint32_t gg = (CG == 1u) ? 0u : (tid & 3u);
                const uint32_t row = row0 + lr;
                const uint32_t g = g0 + gg;
                float s2 = 0.0f, swe = 0.0f;
                if (row < p.N && g < groups) {
                    const uint64_t gi = static_cast<uint64_t>(row) * groups + g;
                    s2 = hix2_kir::hi4_e4m3_to_f32(s2_g[gi]);
                    if constexpr (ASYM) {
                        const float swv = (sumq_g != nullptr) ? static_cast<float>(sumq_g[gi]) : 0.0f;
                        swe = swv + mid_bias;
                    }
                }
                sc.s2[gg][lr] = s2;
                if constexpr (ASYM) sc.sw_eff[gg][lr] = swe;
            }
        } else {
            for (uint32_t idx = tid; idx < BN * CG; idx += kThreads) {
                const uint32_t lr = (CG == 1u) ? idx : (idx >> 2);
                const uint32_t gg = (CG == 1u) ? 0u : (idx & 3u);
                const uint32_t row = row0 + lr;
                const uint32_t g = g0 + gg;
                float s2 = 0.0f, swe = 0.0f;
                if (row < p.N && g < groups) {
                    const uint64_t gi = static_cast<uint64_t>(row) * groups + g;
                    s2 = hix2_kir::hi4_e4m3_to_f32(s2_g[gi]);
                    if constexpr (ASYM) {
                        const float swv = (sumq_g != nullptr) ? static_cast<float>(sumq_g[gi]) : 0.0f;
                        swe = swv + mid_bias;
                    }
                }
                sc.s2[gg][lr] = s2;
                if constexpr (ASYM) sc.sw_eff[gg][lr] = swe;
            }
        }

        if constexpr (BM * CG <= kThreads) {
            if (tid < BM * CG) {
                const uint32_t lt = (CG == 1u) ? tid : (tid >> 2);
                const uint32_t gg = (CG == 1u) ? 0u : (tid & 3u);
                const uint32_t tok = tok0 + lt;
                const uint32_t g = g0 + gg;
                uint32_t hp = 0u;
                float az = 0.0f;
                if (tok < p.M && g < groups) {
                    const uint64_t gi = static_cast<uint64_t>(tok) * groups + g;
                    hp = ss_g[gi];
                    if constexpr (ASYM) az = (zp_g != nullptr) ? hix2_h_bits2f(zp_g[gi]) : 0.0f;
                }
                sc.ss_pk[gg][lt] = hp;
                if constexpr (ASYM) sc.zp[gg][lt] = az;
            }
        } else {
            for (uint32_t idx = tid; idx < BM * CG; idx += kThreads) {
                const uint32_t lt = (CG == 1u) ? idx : (idx >> 2);
                const uint32_t gg = (CG == 1u) ? 0u : (idx & 3u);
                const uint32_t tok = tok0 + lt;
                const uint32_t g = g0 + gg;
                uint32_t hp = 0u;
                float az = 0.0f;
                if (tok < p.M && g < groups) {
                    const uint64_t gi = static_cast<uint64_t>(tok) * groups + g;
                    hp = ss_g[gi];
                    if constexpr (ASYM) az = (zp_g != nullptr) ? hix2_h_bits2f(zp_g[gi]) : 0.0f;
                }
                sc.ss_pk[gg][lt] = hp;
                if constexpr (ASYM) sc.zp[gg][lt] = az;
            }
        }
    }

    __device__ __forceinline__ static void commit_wa_to_lds(
        uint32_t tid,
        const PfRegs& pf,
        uint32_t (&sw)[BN * WPAD],
        uint32_t (&sa)[BM * APAD]) {
        #pragma unroll
        for (uint32_t st = 0u; st < kWSteps; ++st) {
            const uint32_t idx = tid + st * kThreads;
            *reinterpret_cast<uint4*>(&sw[swz_off(idx >> 2, idx & 3u)]) = pf.w[st];
        }
        #pragma unroll
        for (uint32_t st = 0u; st < kASteps; ++st) {
            const uint32_t idx = tid + st * kThreads;
            *reinterpret_cast<uint4*>(&sa[swz_off(idx >> 2, idx & 3u)]) = pf.a[st];
        }
    }

    __device__ __forceinline__ static void load_tiles_to_lds(
        const hix2_kir::Hix2Hi4GemmArgs& p,
        uint32_t tid,
        uint32_t row0,
        uint32_t tok0,
        uint32_t k0,
        uint32_t k_words,
        uint32_t groups,
        float mid_bias,
        uint32_t (&sw)[BN * WPAD],
        uint32_t (&sa)[BM * APAD],
        ScaleBuf& sc) {
        PfRegs pf;
        prefetch_global_wa(p, tid, row0, tok0, k0, k_words, pf);
        commit_wa_to_lds(tid, pf, sw, sa);
        commit_scales_to_lds(p, tid, row0, tok0, k0, groups, mid_bias, sc);
    }

    __device__ __forceinline__ void compute(
        uint32_t ng,
        uint32_t,
        uint32_t lane,
        uint32_t,
        uint32_t,
        const uint32_t (&sw)[BN * WPAD],
        const uint32_t (&sa)[BM * APAD],
        const ScaleBuf& sc) {
        const hix2_kir::hi4_i32x8 z8 = {0, 0, 0, 0, 0, 0, 0, 0};
        const uint32_t l16 = lane & 15u;
        const uint32_t row_hi = lane >> 4u;
        const uint32_t lr0 = wn * (NT * 16u) + l16;
        const uint32_t lr1 = lr0 + 16u;

        if constexpr (G == 128u) {
            // APEX4 fast path: ALL 128 K elements = 8 back-to-back WMMAs in PURE int32 per M-tile
            // with ping-pong ds_load_b128 overlap before a SINGLE packed-half2 FP32 epilogue!
            (void)ng;
            #pragma unroll
            for (uint32_t tm = 0u; tm < MT; ++tm) {
                const uint32_t lt = wm * (MT * 16u) + tm * 16u + l16;
                hix2_kir::hi4_i32x8 d0 = z8;
                hix2_kir::hi4_i32x8 d1 = z8;
                if constexpr (!ASYM) {
                    uint4 av_c  = *reinterpret_cast<const uint4*>(&sa[swz_off(lt, 0u)]);
                    uint4 bv0_c = *reinterpret_cast<const uint4*>(&sw[swz_off(lr0, 0u)]);
                    uint4 bv1_c = *reinterpret_cast<const uint4*>(&sw[swz_off(lr1, 0u)]);
                    #pragma unroll
                    for (uint32_t cg = 0u; cg < 4u; ++cg) {
                        uint4 av_n, bv0_n, bv1_n;
                        if (cg + 1u < 4u) {
                            av_n  = *reinterpret_cast<const uint4*>(&sa[swz_off(lt, cg + 1u)]);
                            bv0_n = *reinterpret_cast<const uint4*>(&sw[swz_off(lr0, cg + 1u)]);
                            bv1_n = *reinterpret_cast<const uint4*>(&sw[swz_off(lr1, cg + 1u)]);
                        }
                        const hix2_kir::hi4_i32x2 a0 = { static_cast<int>(av_c.x), static_cast<int>(av_c.y) };
                        const hix2_kir::hi4_i32x2 a1 = { static_cast<int>(av_c.z), static_cast<int>(av_c.w) };
                        const hix2_kir::hi4_i32x2 b00 = { static_cast<int>(bv0_c.x), static_cast<int>(bv0_c.y) };
                        const hix2_kir::hi4_i32x2 b01 = { static_cast<int>(bv0_c.z), static_cast<int>(bv0_c.w) };
                        const hix2_kir::hi4_i32x2 b10 = { static_cast<int>(bv1_c.x), static_cast<int>(bv1_c.y) };
                        const hix2_kir::hi4_i32x2 b11 = { static_cast<int>(bv1_c.z), static_cast<int>(bv1_c.w) };
                        d0 = hix2_kir::hi4_wmma_i32_s4(a0, b00, d0);
                        d1 = hix2_kir::hi4_wmma_i32_s4(a0, b10, d1);
                        d0 = hix2_kir::hi4_wmma_i32_s4(a1, b01, d0);
                        d1 = hix2_kir::hi4_wmma_i32_s4(a1, b11, d1);
                        if (cg + 1u < 4u) {
                            av_c = av_n;
                            bv0_c = bv0_n;
                            bv1_c = bv1_n;
                        }
                    }
                } else {
                    #pragma unroll 1
                    for (uint32_t cg = 0u; cg < 4u; ++cg) {
                        const uint4 av  = *reinterpret_cast<const uint4*>(&sa[swz_off(lt, cg)]);
                        const uint4 bv0 = *reinterpret_cast<const uint4*>(&sw[swz_off(lr0, cg)]);
                        const uint4 bv1 = *reinterpret_cast<const uint4*>(&sw[swz_off(lr1, cg)]);
                        const hix2_kir::hi4_i32x2 a0 = { static_cast<int>(av.x), static_cast<int>(av.y) };
                        const hix2_kir::hi4_i32x2 a1 = { static_cast<int>(av.z), static_cast<int>(av.w) };
                        const hix2_kir::hi4_i32x2 b00 = { static_cast<int>(bv0.x), static_cast<int>(bv0.y) };
                        const hix2_kir::hi4_i32x2 b01 = { static_cast<int>(bv0.z), static_cast<int>(bv0.w) };
                        const hix2_kir::hi4_i32x2 b10 = { static_cast<int>(bv1.x), static_cast<int>(bv1.y) };
                        const hix2_kir::hi4_i32x2 b11 = { static_cast<int>(bv1.z), static_cast<int>(bv1.w) };
                        d0 = hix2_kir::hi4_wmma_i32_s4(a0, b00, d0);
                        d1 = hix2_kir::hi4_wmma_i32_s4(a0, b10, d1);
                        d0 = hix2_kir::hi4_wmma_i32_s4(a1, b01, d0);
                        d1 = hix2_kir::hi4_wmma_i32_s4(a1, b11, d1);
                        __builtin_amdgcn_sched_barrier(0);
                    }
                }
                #pragma unroll
                for (int i = 0; i < 8; ++i) {
                    const uint32_t lm = wm * (MT * 16u) + tm * 16u + (static_cast<uint32_t>(i) << 1) + row_hi;
                    const uint32_t hp = sc.ss_pk[0][lm];
                    const float as = hi4_unpack_f16_lo(hp);
                    const float asum = hi4_unpack_f16_hi(hp);
                    float t0 = fmaf(as, static_cast<float>(d0[i]), asum);
                    float t1 = fmaf(as, static_cast<float>(d1[i]), asum);
                    if constexpr (ASYM) {
                        const float az = sc.zp[0][lm];
                        t0 = fmaf(az, sc.sw_eff[0][lr0], t0);
                        t1 = fmaf(az, sc.sw_eff[0][lr1], t1);
                    }
                    acc[tm][0][i] = fmaf(sc.s2[0][lr0], t0, acc[tm][0][i]);
                    acc[tm][1][i] = fmaf(sc.s2[0][lr1], t1, acc[tm][1][i]);
                }
                __builtin_amdgcn_sched_barrier(0);
            }
        } else {
            // G=32: 4 groups per chunk; batch 4 WMMAs per M-tile before single fused FP32 epilogue.
            #pragma unroll 2
            for (uint32_t gl = 0u; gl < ng; ++gl) {
                const uint4 bv0 = *reinterpret_cast<const uint4*>(&sw[swz_off(lr0, gl)]);
                const uint4 bv1 = *reinterpret_cast<const uint4*>(&sw[swz_off(lr1, gl)]);
                const hix2_kir::hi4_i32x2 b00 = { static_cast<int>(bv0.x), static_cast<int>(bv0.y) };
                const hix2_kir::hi4_i32x2 b01 = { static_cast<int>(bv0.z), static_cast<int>(bv0.w) };
                const hix2_kir::hi4_i32x2 b10 = { static_cast<int>(bv1.x), static_cast<int>(bv1.y) };
                const hix2_kir::hi4_i32x2 b11 = { static_cast<int>(bv1.z), static_cast<int>(bv1.w) };
                const float s2_0 = sc.s2[gl][lr0];
                const float s2_1 = sc.s2[gl][lr1];
                const float swe0 = ASYM ? sc.sw_eff[gl][lr0] : 0.0f;
                const float swe1 = ASYM ? sc.sw_eff[gl][lr1] : 0.0f;

                #pragma unroll
                for (uint32_t tm = 0u; tm < MT; ++tm) {
                    const uint32_t lt = wm * (MT * 16u) + tm * 16u + l16;
                    const uint4 av = *reinterpret_cast<const uint4*>(&sa[swz_off(lt, gl)]);
                    const hix2_kir::hi4_i32x2 a0 = { static_cast<int>(av.x), static_cast<int>(av.y) };
                    const hix2_kir::hi4_i32x2 a1 = { static_cast<int>(av.z), static_cast<int>(av.w) };
                    hix2_kir::hi4_i32x8 d0 = hix2_kir::hi4_wmma_i32_s4(a0, b00, z8);
                    hix2_kir::hi4_i32x8 d1 = hix2_kir::hi4_wmma_i32_s4(a0, b10, z8);
                    d0 = hix2_kir::hi4_wmma_i32_s4(a1, b01, d0);
                    d1 = hix2_kir::hi4_wmma_i32_s4(a1, b11, d1);
                    #pragma unroll
                    for (int i = 0; i < 8; ++i) {
                        const uint32_t lm = wm * (MT * 16u) + tm * 16u + (static_cast<uint32_t>(i) << 1) + row_hi;
                        const uint32_t hp = sc.ss_pk[gl][lm];
                        const float as = hi4_unpack_f16_lo(hp);
                        const float asum = hi4_unpack_f16_hi(hp);
                        const float az = ASYM ? sc.zp[gl][lm] : 0.0f;
                        float t0 = fmaf(as, static_cast<float>(d0[i]), asum);
                        float t1 = fmaf(as, static_cast<float>(d1[i]), asum);
                        if constexpr (ASYM) {
                            t0 = fmaf(az, swe0, t0);
                            t1 = fmaf(az, swe1, t1);
                        }
                        acc[tm][0][i] = fmaf(s2_0, t0, acc[tm][0][i]);
                        acc[tm][1][i] = fmaf(s2_1, t1, acc[tm][1][i]);
                    }
                    __builtin_amdgcn_sched_barrier(0);
                }
            }
        }
    }

    __device__ __forceinline__ void store(
        const hix2_kir::Hix2Hi4GemmArgs& p,
        uint32_t,
        uint32_t lane,
        uint32_t row0,
        uint32_t tok0,
        uint32_t* lds_scratch = nullptr) const {
        const uint32_t l16 = lane & 15u;
        const uint32_t tid = static_cast<uint32_t>(threadIdx.x);
        G_CPTR(uint16_t) s1_g = reinterpret_cast<G_CPTR(uint16_t)>(p.s1_va);
        G_CPTR(uint16_t) x_out_g = reinterpret_cast<G_CPTR(uint16_t)>(p.x_out_va);
        G_CPTR(int8_t) esc_cw_g = reinterpret_cast<G_CPTR(int8_t)>(p.esc_cw8_va);
        G_CPTR(uint16_t) esc_cs_g = reinterpret_cast<G_CPTR(uint16_t)>(p.esc_cs_va);
        const bool out_f32 = (p.flags & HIX2_HI4_FLAG_OUT_F32) != 0u;
        const bool has_out = (p.k_out > 0u && p.k_out <= 16u && x_out_g != nullptr && esc_cw_g != nullptr && esc_cs_g != nullptr);

        // Stage x_out[BM, k_out] and esc_cs[k_out] once into reused LDS (0 extra VGPRs, zero redundant DRAM loads!)
        uint16_t* xo_lds = reinterpret_cast<uint16_t*>(lds_scratch);
        float* ecs_lds = reinterpret_cast<float*>(lds_scratch + (BM * 16u + 1u) / 2u);
        if (has_out && lds_scratch != nullptr) {
            __syncthreads();
            const uint32_t total_xo = BM * p.k_out;
            for (uint32_t idx = tid; idx < total_xo; idx += kThreads) {
                const uint32_t lt = idx / p.k_out;
                const uint32_t j = idx - lt * p.k_out;
                const uint32_t tok = tok0 + lt;
                xo_lds[lt * 16u + j] = (tok < p.M) ? x_out_g[static_cast<size_t>(tok) * p.k_out + j] : 0u;
            }
            if (tid < p.k_out) {
                ecs_lds[tid] = hix2_h_bits2f(esc_cs_g[tid]);
            }
            __syncthreads();
        }

        #pragma unroll
        for (uint32_t tn = 0u; tn < NT; ++tn) {
            const uint32_t row = row0 + wn * (NT * 16u) + tn * 16u + l16;
            if (row >= p.N) continue;
            const float s1 = (s1_g != nullptr) ? hix2_h_bits2f(s1_g[row]) : 1.0f;

            // Hoist esc_cw8[row, 0..k_out-1] ONCE per row (saves 16x redundant global loads!).
            uint32_t ew_pk[4] = {0u, 0u, 0u, 0u};
            if (has_out) {
                const size_t w_base = static_cast<size_t>(row) * p.k_out;
                if (p.k_out == 16u) {
                    const uint4 v = *reinterpret_cast<G_CPTR(uint4)>(esc_cw_g + w_base);
                    ew_pk[0] = v.x; ew_pk[1] = v.y; ew_pk[2] = v.z; ew_pk[3] = v.w;
                } else if (p.k_out == 8u) {
                    const uint2 v = *reinterpret_cast<G_CPTR(uint2)>(esc_cw_g + w_base);
                    ew_pk[0] = v.x; ew_pk[1] = v.y;
                } else if (p.k_out == 4u) {
                    ew_pk[0] = *reinterpret_cast<G_CPTR(uint32_t)>(esc_cw_g + w_base);
                } else {
                    for (uint32_t j = 0u; j < p.k_out; ++j) {
                        const uint32_t b = static_cast<uint8_t>(esc_cw_g[w_base + j]);
                        ew_pk[j >> 2] |= b << ((j & 3u) * 8u);
                    }
                }
            }

            if (!ASYM && has_out && p.k_out == 16u && lds_scratch != nullptr) {
                float ew[16];
                #pragma unroll
                for (uint32_t w = 0u; w < 4u; ++w) {
                    const uint32_t ep = ew_pk[w];
                    const uint32_t j0 = w * 4u;
                    ew[j0 + 0u] = static_cast<float>(static_cast<int8_t>(ep & 0xFFu)) * ecs_lds[j0 + 0u];
                    ew[j0 + 1u] = static_cast<float>(static_cast<int8_t>((ep >> 8) & 0xFFu)) * ecs_lds[j0 + 1u];
                    ew[j0 + 2u] = static_cast<float>(static_cast<int8_t>((ep >> 16) & 0xFFu)) * ecs_lds[j0 + 2u];
                    ew[j0 + 3u] = static_cast<float>(static_cast<int8_t>((ep >> 24) & 0xFFu)) * ecs_lds[j0 + 3u];
                }
                #pragma unroll
                for (uint32_t tm = 0u; tm < MT; ++tm) {
                    #pragma unroll
                    for (int i = 0; i < 8; ++i) {
                        const uint32_t lt = wm * (MT * 16u) + tm * 16u +
                                            static_cast<uint32_t>(hix2_kir::hi4_wmma_row(static_cast<int>(lane), i));
                        const uint32_t tok = tok0 + lt;
                        if (tok >= p.M) continue;
                        float v = acc[tm][tn][i] * s1;
                        const uint4* xo4 = reinterpret_cast<const uint4*>(&xo_lds[lt * 16u]);
                        const uint4 x0 = xo4[0];
                        const uint4 x1 = xo4[1];
                        v = fmaf(hi4_unpack_f16_lo(x0.x), ew[0], v);
                        v = fmaf(hi4_unpack_f16_hi(x0.x), ew[1], v);
                        v = fmaf(hi4_unpack_f16_lo(x0.y), ew[2], v);
                        v = fmaf(hi4_unpack_f16_hi(x0.y), ew[3], v);
                        v = fmaf(hi4_unpack_f16_lo(x0.z), ew[4], v);
                        v = fmaf(hi4_unpack_f16_hi(x0.z), ew[5], v);
                        v = fmaf(hi4_unpack_f16_lo(x0.w), ew[6], v);
                        v = fmaf(hi4_unpack_f16_hi(x0.w), ew[7], v);
                        v = fmaf(hi4_unpack_f16_lo(x1.x), ew[8], v);
                        v = fmaf(hi4_unpack_f16_hi(x1.x), ew[9], v);
                        v = fmaf(hi4_unpack_f16_lo(x1.y), ew[10], v);
                        v = fmaf(hi4_unpack_f16_hi(x1.y), ew[11], v);
                        v = fmaf(hi4_unpack_f16_lo(x1.z), ew[12], v);
                        v = fmaf(hi4_unpack_f16_hi(x1.z), ew[13], v);
                        v = fmaf(hi4_unpack_f16_lo(x1.w), ew[14], v);
                        v = fmaf(hi4_unpack_f16_hi(x1.w), ew[15], v);
                        const uint64_t off = static_cast<uint64_t>(tok) * p.out_stride + row;
                        if (out_f32) reinterpret_cast<G_PTR(float)>(p.out_va)[off] = v;
                        else reinterpret_cast<G_PTR(uint16_t)>(p.out_va)[off] = hix2_f2h_bits(v);
                    }
                }
            } else {
                #pragma unroll
                for (uint32_t tm = 0u; tm < MT; ++tm) {
                    #pragma unroll
                    for (int i = 0; i < 8; ++i) {
                        const uint32_t lt = wm * (MT * 16u) + tm * 16u +
                                            static_cast<uint32_t>(hix2_kir::hi4_wmma_row(static_cast<int>(lane), i));
                        const uint32_t tok = tok0 + lt;
                        if (tok >= p.M) continue;
                        float v = acc[tm][tn][i] * s1;
                        if (has_out) {
                            const uint32_t* xo_row = (lds_scratch != nullptr)
                                ? reinterpret_cast<const uint32_t*>(&xo_lds[lt * 16u])
                                : nullptr;
                            if (xo_row != nullptr) {
                                const uint32_t n_words = (p.k_out + 3u) >> 2;
                                for (uint32_t w = 0u; w < n_words; ++w) {
                                    const uint32_t ep = ew_pk[w];
                                    const uint32_t j0 = w * 4u;
                                    const uint32_t xp0 = xo_row[w * 2u + 0u];
                                    const uint32_t xp1 = xo_row[w * 2u + 1u];
                                    const float w0 = static_cast<float>(static_cast<int8_t>(ep & 0xFFu)) * ecs_lds[j0 + 0u];
                                    const float w1 = static_cast<float>(static_cast<int8_t>((ep >> 8) & 0xFFu)) * ecs_lds[j0 + 1u];
                                    const float w2 = static_cast<float>(static_cast<int8_t>((ep >> 16) & 0xFFu)) * ecs_lds[j0 + 2u];
                                    const float w3 = static_cast<float>(static_cast<int8_t>((ep >> 24) & 0xFFu)) * ecs_lds[j0 + 3u];
                                    if (j0 + 0u < p.k_out) v = fmaf(hi4_unpack_f16_lo(xp0), w0, v);
                                    if (j0 + 1u < p.k_out) v = fmaf(hi4_unpack_f16_hi(xp0), w1, v);
                                    if (j0 + 2u < p.k_out) v = fmaf(hi4_unpack_f16_lo(xp1), w2, v);
                                    if (j0 + 3u < p.k_out) v = fmaf(hi4_unpack_f16_hi(xp1), w3, v);
                                }
                            } else {
                                const size_t x_base = static_cast<size_t>(tok) * p.k_out;
                                for (uint32_t j = 0u; j < p.k_out; ++j) {
                                    const float xo = hix2_h_bits2f(x_out_g[x_base + j]);
                                    const int8_t ewb = static_cast<int8_t>((ew_pk[j >> 2] >> ((j & 3u) * 8u)) & 0xFFu);
                                    v = fmaf(xo, static_cast<float>(ewb) * hix2_h_bits2f(esc_cs_g[j]), v);
                                }
                            }
                        }
                        const uint64_t off = static_cast<uint64_t>(tok) * p.out_stride + row;
                        if (out_f32) reinterpret_cast<G_PTR(float)>(p.out_va)[off] = v;
                        else reinterpret_cast<G_PTR(uint16_t)>(p.out_va)[off] = hix2_f2h_bits(v);
                    }
                }
            }
        }
    }
};

template <uint32_t BM, uint32_t BN, uint32_t G, bool ASYM>
__device__ __forceinline__ void hi4_gemm_db_impl(const hix2_kir::Hix2Hi4GemmArgs& p) {
    using Tile = Hi4GemmTile<BM, BN, G, ASYM>;
    constexpr uint32_t CH = Tile::CH;
    constexpr uint32_t CG = Tile::CG;

    __shared__ __attribute__((aligned(16))) uint32_t sw[2][BN * Tile::WPAD];
    __shared__ __attribute__((aligned(16))) uint32_t sa[2][BM * Tile::APAD];
    __shared__ typename Tile::ScaleBuf sc[2];

    const uint32_t tid = static_cast<uint32_t>(threadIdx.x);
    const uint32_t lane = tid & 31u;
    const uint32_t wave = tid >> 5u;
    // L2/L3-friendly CTA swizzle (group_m=8): keeps A and W hot across neighboring CTAs.
    const uint32_t gdx = static_cast<uint32_t>(gridDim.x);
    const uint32_t gdy = static_cast<uint32_t>(gridDim.y);
    const uint32_t pid = static_cast<uint32_t>(blockIdx.y) * gdx + static_cast<uint32_t>(blockIdx.x);
    constexpr uint32_t kGroupM = 8u;
    const uint32_t group_id = pid / (kGroupM * gdx);
    const uint32_t first_m = group_id * kGroupM;
    const uint32_t in_grp = pid - group_id * (kGroupM * gdx);
    const uint32_t rem_m = gdy - first_m;
    const uint32_t gsz = (rem_m < kGroupM) ? rem_m : kGroupM;
    const uint32_t by = first_m + (in_grp % gsz);
    const uint32_t bx = in_grp / gsz;
    const uint32_t row0 = bx * BN;
    const uint32_t tok0 = by * BM;
    if (tok0 >= p.M || row0 >= p.N || (p.K & 127u) != 0u) return;

    const uint32_t k_words = p.K >> 3;
    const uint32_t groups = (G == 128u) ? (p.K >> 7) : (p.K >> 5);
    const float mid_bias = 0.5f * static_cast<float>(G);

    Tile tile;
    tile.init(wave, lane);

    // Prologue: load chunk 0 into stage 0.
    Tile::load_tiles_to_lds(p, tid, row0, tok0, 0u, k_words, groups, mid_bias, sw[0], sa[0], sc[0]);
    __syncthreads();

    uint32_t cur = 0u;
    if constexpr (Tile::kHasAsyncPf) {
        typename Tile::PfRegs pf;
        for (uint32_t k0 = 0u; k0 < k_words; k0 += CH) {
            const uint32_t next_k0 = k0 + CH;
            const uint32_t nxt = cur ^ 1u;
            if (next_k0 < k_words) {
                Tile::prefetch_global_wa(p, tid, row0, tok0, next_k0, k_words, pf);
                __builtin_amdgcn_sched_barrier(0);
            }
            const uint32_t ng = (G == 128u) ? 1u : ((k_words - k0 >= CH) ? CG : ((k_words - k0) >> 2));
            tile.compute(ng, wave, lane, row0, p.N, sw[cur], sa[cur], sc[cur]);
            if (next_k0 < k_words) {
                Tile::commit_wa_to_lds(tid, pf, sw[nxt], sa[nxt]);
                Tile::commit_scales_to_lds(p, tid, row0, tok0, next_k0, groups, mid_bias, sc[nxt]);
                __syncthreads();
                cur = nxt;
            }
        }
        tile.store(p, wave, lane, row0, tok0, sw[0]);
    } else {
        for (uint32_t k0 = 0u; k0 < k_words; k0 += CH) {
            const uint32_t next_k0 = k0 + CH;
            const uint32_t nxt = cur ^ 1u;
            if (next_k0 < k_words) {
                Tile::load_tiles_to_lds(p, tid, row0, tok0, next_k0, k_words, groups, mid_bias, sw[nxt], sa[nxt], sc[nxt]);
                __builtin_amdgcn_sched_barrier(0);
            }
            const uint32_t ng = (G == 128u) ? 1u : ((k_words - k0 >= CH) ? CG : ((k_words - k0) >> 2));
            tile.compute(ng, wave, lane, row0, p.N, sw[cur], sa[cur], sc[cur]);
            if (next_k0 < k_words) {
                __syncthreads();
                cur = nxt;
            }
        }
        tile.store(p, wave, lane, row0, tok0, sw[0]);
    }
}

// ---------------------------------------------------------------------------
// Kernel 3: Zero-LDS Wave32 HI4 GEMV (M = 1..8)
//   Grid: (ceil(N / 4), ceil(M / 4), 1), Block: (128, 1, 1) (4 Wave32s = 4 rows/CTA)
//   Each lane loads 1 uint4 (16B = 32 int4 elems = 1 full g=32 group; 4 lanes = 1 g=128 group).
//   Weight rows are 100% coalesced (512B/wave), 2x unrolled for DRAM latency hiding,
//   and shared across up to 4 tokens in registers.
// ---------------------------------------------------------------------------
template <uint32_t G, bool ASYM>
__device__ __forceinline__ void hi4_gemv_impl(const hix2_kir::Hix2Hi4GemmArgs& p) {
    const uint32_t tid = static_cast<uint32_t>(threadIdx.x);
    const uint32_t lane = tid & 31u;
    const uint32_t wave = tid >> 5;
    const uint32_t r = static_cast<uint32_t>(blockIdx.x) * 4u + wave;
    const uint32_t m0 = static_cast<uint32_t>(blockIdx.y) * 4u;
    if (r >= p.N || m0 >= p.M || (p.K & 127u) != 0u) return;

    const uint32_t mb = (p.M - m0 < 4u) ? (p.M - m0) : 4u;
    const uint32_t k_v4 = p.K >> 5;
    const uint32_t groups = (G == 128u) ? (p.K >> 7) : (p.K >> 5);
    const bool midrise16 = (p.flags & HIX2_HI4_FLAG_MIDRISE16) != 0u;
    const float mid_bias = midrise16 ? (0.5f * static_cast<float>(G)) : 0.0f;

    G_CPTR(uint4) wq4_row = reinterpret_cast<G_CPTR(uint4)>(p.wq_va) + static_cast<uint64_t>(r) * k_v4;
    G_CPTR(uint8_t) s2_row = reinterpret_cast<G_CPTR(uint8_t)>(p.s2_va) + static_cast<uint64_t>(r) * groups;
    G_CPTR(int32_t) sumq_row = ASYM ? (reinterpret_cast<G_CPTR(int32_t)>(p.sumq_va) + static_cast<uint64_t>(r) * groups) : nullptr;
    G_CPTR(uint4) aq4 = reinterpret_cast<G_CPTR(uint4)>(p.aq_va) + static_cast<uint64_t>(m0) * k_v4;
    G_CPTR(uint32_t) ss_g = reinterpret_cast<G_CPTR(uint32_t)>(p.sa_sum_va) + static_cast<uint64_t>(m0) * groups;
    G_CPTR(uint16_t) zp_g = ASYM ? (reinterpret_cast<G_CPTR(uint16_t)>(p.zp_va) + static_cast<uint64_t>(m0) * groups) : nullptr;

    float acc0 = 0.0f, acc1 = 0.0f, acc2 = 0.0f, acc3 = 0.0f;

    auto accum_one = [&](uint32_t gv, uint32_t gi, bool add_bias, uint4 wv, float s2, float swe, uint32_t m, float& a_dst) {
        const uint4 av = aq4[static_cast<uint64_t>(m) * k_v4 + gv];
        int d = hi4_dot8_portable(av.x, wv.x, 0);
        d = hi4_dot8_portable(av.y, wv.y, d);
        d = hi4_dot8_portable(av.z, wv.z, d);
        d = hi4_dot8_portable(av.w, wv.w, d);
        const uint64_t mgi = static_cast<uint64_t>(m) * groups + gi;
        const uint32_t hp = ss_g[mgi];
        const float as = hi4_unpack_f16_lo(hp);
        const float asum = add_bias ? hi4_unpack_f16_hi(hp) : 0.0f;
        float term = fmaf(as, static_cast<float>(d), asum);
        if constexpr (ASYM) {
            if (add_bias) term = fmaf(hix2_h_bits2f(zp_g[mgi]), swe, term);
        }
        a_dst = fmaf(s2, term, a_dst);
    };

    auto body = [&](uint32_t gv, uint4 wv, float s2) {
        const uint32_t gi = (G == 128u) ? (gv >> 2) : gv;
        const bool add_bias = (G == 128u) ? ((gv & 3u) == 0u) : true;
        const float swe = (ASYM && add_bias && sumq_row != nullptr)
            ? (static_cast<float>(sumq_row[gi]) + mid_bias)
            : 0.0f;
        accum_one(gv, gi, add_bias, wv, s2, swe, 0u, acc0);
        if (mb > 1u) accum_one(gv, gi, add_bias, wv, s2, swe, 1u, acc1);
        if (mb > 2u) accum_one(gv, gi, add_bias, wv, s2, swe, 2u, acc2);
        if (mb > 3u) accum_one(gv, gi, add_bias, wv, s2, swe, 3u, acc3);
    };

    uint32_t pv = 0u;
    if constexpr (!ASYM && G == 32u) {
        for (; pv + 64u <= k_v4; pv += 64u) {
            const uint32_t gv0 = pv + lane;
            const uint32_t gv1 = gv0 + 32u;
            const uint4 w0 = hi4_load_u4_nt(&wq4_row[gv0]);
            const uint4 w1 = hi4_load_u4_nt(&wq4_row[gv1]);
            const float s2_0 = hix2_kir::hi4_e4m3_to_f32(s2_row[gv0]);
            const float s2_1 = hix2_kir::hi4_e4m3_to_f32(s2_row[gv1]);
            body(gv0, w0, s2_0);
            __builtin_amdgcn_sched_barrier(0);
            body(gv1, w1, s2_1);
        }
    }
    for (; pv + lane < k_v4; pv += 32u) {
        const uint32_t gv = pv + lane;
        const uint4 w0 = hi4_load_u4_nt(&wq4_row[gv]);
        const uint32_t gi0 = (G == 128u) ? (gv >> 2) : gv;
        const float s2_0 = hix2_kir::hi4_e4m3_to_f32(s2_row[gi0]);
        body(gv, w0, s2_0);
    }

    acc0 = hix2_wave_sum_f32(acc0);
    if (mb > 1u) acc1 = hix2_wave_sum_f32(acc1);
    if (mb > 2u) acc2 = hix2_wave_sum_f32(acc2);
    if (mb > 3u) acc3 = hix2_wave_sum_f32(acc3);

    if (lane == 0u) {
        G_CPTR(uint16_t) s1_g = reinterpret_cast<G_CPTR(uint16_t)>(p.s1_va);
        G_CPTR(uint16_t) x_out_g = reinterpret_cast<G_CPTR(uint16_t)>(p.x_out_va);
        G_CPTR(int8_t) esc_cw_g = reinterpret_cast<G_CPTR(int8_t)>(p.esc_cw8_va);
        G_CPTR(uint16_t) esc_cs_g = reinterpret_cast<G_CPTR(uint16_t)>(p.esc_cs_va);
        const bool out_f32 = (p.flags & HIX2_HI4_FLAG_OUT_F32) != 0u;
        const bool has_out = (p.k_out > 0u && p.k_out <= 16u && x_out_g != nullptr && esc_cw_g != nullptr && esc_cs_g != nullptr);
        const float s1 = (s1_g != nullptr) ? hix2_h_bits2f(s1_g[r]) : 1.0f;
        const size_t w_base = static_cast<size_t>(r) * p.k_out;

        auto finish_one = [&](uint32_t m, float v_acc) {
            float v = v_acc * s1;
            if (has_out) {
                const size_t x_base = static_cast<size_t>(m0 + m) * p.k_out;
                for (uint32_t j = 0u; j < p.k_out; ++j) {
                    const float ew = static_cast<float>(esc_cw_g[w_base + j]) * hix2_h_bits2f(esc_cs_g[j]);
                    v = fmaf(hix2_h_bits2f(x_out_g[x_base + j]), ew, v);
                }
            }
            const uint64_t off = static_cast<uint64_t>(m0 + m) * p.out_stride + r;
            if (out_f32) reinterpret_cast<G_PTR(float)>(p.out_va)[off] = v;
            else reinterpret_cast<G_PTR(uint16_t)>(p.out_va)[off] = hix2_f2h_bits(v);
        };
        finish_one(0u, acc0);
        if (mb > 1u) finish_one(1u, acc1);
        if (mb > 2u) finish_one(2u, acc2);
        if (mb > 3u) finish_one(3u, acc3);
    }
}

} // namespace

// ---------------------------------------------------------------------------
// Exported Kernels
// ---------------------------------------------------------------------------
extern "C" __global__ __launch_bounds__(128)
void hix2_hi4_gemv_g32_fused_epilogue(hix2_kir::Hix2Hi4GemmArgs p) {
    hi4_gemv_impl<32u, false>(p);
}

extern "C" __global__ __launch_bounds__(128)
void hix2_hi4_gemv_g32_asym_fused_epilogue(hix2_kir::Hix2Hi4GemmArgs p) {
    hi4_gemv_impl<32u, true>(p);
}

extern "C" __global__ __launch_bounds__(128)
void hix2_hi4_gemv_g128_fused_epilogue(hix2_kir::Hix2Hi4GemmArgs p) {
    hi4_gemv_impl<128u, false>(p);
}

extern "C" __global__ __launch_bounds__(128)
void hix2_hi4_gemv_g128_asym_fused_epilogue(hix2_kir::Hix2Hi4GemmArgs p) {
    hi4_gemv_impl<128u, true>(p);
}

extern "C" __global__ __launch_bounds__(256)
void hix2_hi4_fused_act_prep(hix2_kir::Hix2Hi4ActPrepArgs a) {
    hi4_act_prep_impl(a);
}

extern "C" __global__ __launch_bounds__(256)
__attribute__((amdgpu_waves_per_eu(::hix2_kir::kKirDefaultMinWavesPerSimd, 16)))
void hix2_hi4_gemm_g32_fused_epilogue(hix2_kir::Hix2Hi4GemmArgs p) {
    hi4_gemm_db_impl<64u, 128u, 32u, false>(p);
}

extern "C" __global__ __launch_bounds__(256)
__attribute__((amdgpu_waves_per_eu(::hix2_kir::kKirDefaultMinWavesPerSimd, 16)))
void hix2_hi4_gemm_g32_asym_fused_epilogue(hix2_kir::Hix2Hi4GemmArgs p) {
    hi4_gemm_db_impl<64u, 128u, 32u, true>(p);
}

extern "C" __global__ __launch_bounds__(hix2_kir::kTargetArch.has_wmma_i4 ? 512 : 256)
__attribute__((amdgpu_waves_per_eu(::hix2_kir::kKirDefaultMinWavesPerSimd, 16)))
void hix2_hi4_gemm_g128_fused_epilogue(hix2_kir::Hix2Hi4GemmArgs p) {
    constexpr uint32_t kBm = hix2_kir::kTargetArch.has_wmma_i4 ? 128u : 64u;
    hi4_gemm_db_impl<kBm, 128u, 128u, false>(p);
}

extern "C" __global__ __launch_bounds__(hix2_kir::kTargetArch.has_wmma_i4 ? 512 : 256)
__attribute__((amdgpu_waves_per_eu(::hix2_kir::kKirDefaultMinWavesPerSimd, 16)))
void hix2_hi4_gemm_g128_asym_fused_epilogue(hix2_kir::Hix2Hi4GemmArgs p) {
    constexpr uint32_t kBm = hix2_kir::kTargetArch.has_wmma_i4 ? 128u : 64u;
    hi4_gemm_db_impl<kBm, 128u, 128u, true>(p);
}

// Higher-reuse BM=128xBN=128 APEX4 (g=128) variant: 512 threads (16 waves = 4x4 grid, 2x2 tiles/wave) on RDNA3.
extern "C" __global__ __launch_bounds__(hix2_kir::kTargetArch.has_wmma_i4 ? 512 : 256)
__attribute__((amdgpu_waves_per_eu(::hix2_kir::kKirDefaultMinWavesPerSimd, 16)))
void hix2_hi4_gemm_g128_128x128_fused_epilogue(hix2_kir::Hix2Hi4GemmArgs p) {
    constexpr uint32_t kBm = hix2_kir::kTargetArch.has_wmma_i4 ? 128u : 64u;
    hi4_gemm_db_impl<kBm, 128u, 128u, false>(p);
}
