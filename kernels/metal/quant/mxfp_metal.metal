// HIX2-KIR-METAL: OCP MXFP4 (E2M1 + UE8M0/32) & MXFP8 (E4M3 + UE8M0/32, E4M3/16, FP16) Kernels
#include "../common/hix2_metal_common.h"

#if defined(__METAL_VERSION__) && (__METAL_VERSION__ >= 400) && defined(__HAVE_TENSOR__)
#include <metal_tensor>
#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>
using namespace mpp::tensor_ops;
#define HIX2_MXFP_HAS_NAX 1
#else
#define HIX2_MXFP_HAS_NAX 0
#endif

static inline float mxfp_ue8m0_to_f32(uint8_t e) {
    if (e == 0xFFu) return as_type<float>(0x7FC00000u);
    if (e == 0u) return as_type<float>(0x00400000u);
    return as_type<float>(static_cast<uint32_t>(e) << 23);
}

static inline float mxfp_e4m3_to_f32(uint8_t b) {
    const uint32_t mag = static_cast<uint32_t>(b) & 0x7Fu;
    if (mag == 0x7Fu) return as_type<float>(0x7FC00000u | (static_cast<uint32_t>(b & 0x80u) << 24));
    const uint16_t raw = static_cast<uint16_t>(((static_cast<uint32_t>(b) & 0x80u) << 8) | (mag << 7));
    return hix2_h_bits2f(raw) * 256.0f;
}

static inline float mxfp_e2m1_to_f32(uint8_t nib) {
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

constant int8_t kMxfpE2M1I8x2Tab[8] = { 0, 1, 2, 3, 4, 6, 8, 12 };

static inline int mxfp_e2m1_to_i8x2(uint8_t nib) {
    const int v = kMxfpE2M1I8x2Tab[nib & 7u];
    return ((nib & 8u) != 0u) ? -v : v;
}

constant uint16_t kMxfp4NibF16[16] = {
    0x0000u, 0x3800u, 0x3C00u, 0x3E00u, 0x4000u, 0x4200u, 0x4400u, 0x4600u,
    0x8000u, 0xB800u, 0xBC00u, 0xBE00u, 0xC000u, 0xC200u, 0xC400u, 0xC600u,
};

static inline void mxfp4_u32_to_h2x4(uint32_t pk, thread uint32_t* out_h2) {
    out_h2[0] = uint32_t(kMxfp4NibF16[pk & 0xFu]) | (uint32_t(kMxfp4NibF16[(pk >> 4) & 0xFu]) << 16);
    out_h2[1] = uint32_t(kMxfp4NibF16[(pk >> 8) & 0xFu]) | (uint32_t(kMxfp4NibF16[(pk >> 12) & 0xFu]) << 16);
    out_h2[2] = uint32_t(kMxfp4NibF16[(pk >> 16) & 0xFu]) | (uint32_t(kMxfp4NibF16[(pk >> 20) & 0xFu]) << 16);
    out_h2[3] = uint32_t(kMxfp4NibF16[(pk >> 24) & 0xFu]) | (uint32_t(kMxfp4NibF16[pk >> 28]) << 16);
}

static inline float mxfp_scale_to_f32(uint32_t scale_mode, uint32_t raw) {
    if (scale_mode == HIX2_MXFP_SCALE_UE8M0_32) return mxfp_ue8m0_to_f32(static_cast<uint8_t>(raw & 0xFFu));
    if (scale_mode == HIX2_MXFP_SCALE_E4M3_16) return mxfp_e4m3_to_f32(static_cast<uint8_t>(raw & 0xFFu));
    return hix2_h_bits2f(static_cast<uint16_t>(raw & 0xFFFFu));
}

// ---------------------------------------------------------------------------
// 1. MXFP4 Activation Quantizer (FP16 -> int8 + float[M, K/32])
// ---------------------------------------------------------------------------
kernel void hix2_mxfp4_quant_act_i8(
    constant Hix2Mxfp4QuantActArgs& a [[buffer(0)]],
    uint3 gid [[threadgroup_position_in_grid]],
    uint3 lid [[thread_position_in_threadgroup]]) {
    const uint32_t g = gid.x * 8u + (lid.x >> 5);
    const uint32_t m = gid.y;
    const uint32_t groups = (a.k_cols + 31u) >> 5;
    if (m >= a.m_tokens || g >= groups) return;
    const uint32_t lane = lid.x & 31u;
    const uint32_t col = g * 32u + lane;
    const uint64_t idx = uint64_t(m) * a.k_cols + col;
    const float v = (col < a.k_cols) ? hix2_h_bits2f(reinterpret_cast<device const uint16_t*>(a.a_va)[idx]) : 0.0f;
    const float am = simd_max(fabs(v));
    const float sc = fmax(am * (1.0f / 127.0f), 1.0e-12f);
    if (col < a.k_cols) {
        reinterpret_cast<device int8_t*>(a.a_q_va)[idx] = int8_t(clamp(int(rint(v / sc)), -127, 127));
    }
    if (lane == 0u) reinterpret_cast<device float*>(a.a_s_va)[uint64_t(m) * groups + g] = sc;
}

// ---------------------------------------------------------------------------
// 2. MXFP4 W4A16 & W4A8 GEMV/GEMM (`N-major` & `K-major` supported)
//    Grid: (ceil(N/2), ceil(M/4), 1) with Block(64) for GEMV,
//          or (ceil(N/64), ceil(M/32), 1) with Block(128) for GEMM.
// ---------------------------------------------------------------------------
static inline void mxfp4_eval_tile(
    constant Hix2Mxfp4GemmArgs& a,
    bool is_w4a8,
    uint32_t m,
    uint32_t n) {
    if (m >= a.m_tokens || n >= a.n_rows) return;
    const bool k_major = (a.layout_flags & HIX2_MXFP_LAYOUT_N_MAJOR) == 0u;
    const uint32_t groups = a.k_cols >> 5;

    device const uint16_t* a_f16 = reinterpret_cast<device const uint16_t*>(a.a_va);
    device const int8_t* a_i8 = reinterpret_cast<device const int8_t*>(a.a_va);
    device const float* a_sc = reinterpret_cast<device const float*>(a.a_scale_va);
    device const uint8_t* b_q = reinterpret_cast<device const uint8_t*>(a.b_q_va);
    device const uint8_t* b_sc = reinterpret_cast<device const uint8_t*>(a.b_scale_va);

    float acc = 0.0f;
    for (uint32_t g = 0u; g < groups; ++g) {
        const float w_s = mxfp_ue8m0_to_f32(
            b_sc[k_major ? (uint64_t(g) * a.n_rows + n) : (uint64_t(n) * groups + g)]);
        float grp = 0.0f;
        if (is_w4a8) {
            int32_t isum = 0;
            for (uint32_t byte_i = 0u; byte_i < 16u; ++byte_i) {
                const uint8_t pb = k_major
                    ? b_q[(uint64_t(g) * 16u + byte_i) * a.n_rows + n]
                    : b_q[uint64_t(n) * (a.k_cols >> 1) + g * 16u + byte_i];
                const uint32_t k0 = g * 32u + byte_i * 2u;
                isum += mxfp_e2m1_to_i8x2(pb & 0x0Fu) * int32_t(a_i8[uint64_t(m) * a.k_cols + k0 + 0u]);
                isum += mxfp_e2m1_to_i8x2(pb >> 4)     * int32_t(a_i8[uint64_t(m) * a.k_cols + k0 + 1u]);
            }
            const float x_s = a_sc[uint64_t(m) * groups + g] * 0.5f;
            grp = float(isum) * x_s;
        } else {
            for (uint32_t byte_i = 0u; byte_i < 16u; ++byte_i) {
                const uint8_t pb = k_major
                    ? b_q[(uint64_t(g) * 16u + byte_i) * a.n_rows + n]
                    : b_q[uint64_t(n) * (a.k_cols >> 1) + g * 16u + byte_i];
                const uint32_t k0 = g * 32u + byte_i * 2u;
                const float x0 = hix2_h_bits2f(a_f16[uint64_t(m) * a.k_cols + k0 + 0u]);
                const float x1 = hix2_h_bits2f(a_f16[uint64_t(m) * a.k_cols + k0 + 1u]);
                grp = fma(x0, mxfp_e2m1_to_f32(pb & 0x0Fu), grp);
                grp = fma(x1, mxfp_e2m1_to_f32(pb >> 4), grp);
            }
        }
        acc = fma(grp, w_s, acc);
    }

    const uint64_t oidx = uint64_t(m) * a.ldc + n;
    if (a.out_f32 != 0u) reinterpret_cast<device float*>(a.c_va)[oidx] = acc;
    else reinterpret_cast<device uint16_t*>(a.c_va)[oidx] = hix2_f2h_bits(acc);
}

kernel void hix2_mxfp4_gemv_f16(
    constant Hix2Mxfp4GemmArgs& a [[buffer(0)]],
    uint3 gid [[threadgroup_position_in_grid]],
    uint3 lid [[thread_position_in_threadgroup]]) {
    const uint32_t wave = lid.x >> 5;
    const uint32_t lane = lid.x & 31u;
    const uint32_t n = gid.x * 2u + wave;
    const uint32_t m_base = gid.y * 4u;
    if (n >= a.n_rows || m_base >= a.m_tokens) return;

    const bool k_major = (a.layout_flags & HIX2_MXFP_LAYOUT_N_MAJOR) == 0u;
    const uint32_t groups = a.k_cols >> 5;
    device const uint4* a_u4 = reinterpret_cast<device const uint4*>(a.a_va);
    device const uint4* b_q4 = reinterpret_cast<device const uint4*>(a.b_q_va) + uint64_t(n) * groups;
    device const uint8_t* b_q8 = reinterpret_cast<device const uint8_t*>(a.b_q_va);
    device const uint8_t* b_sc = reinterpret_cast<device const uint8_t*>(a.b_scale_va);

    float acc[4] = { 0.0f, 0.0f, 0.0f, 0.0f };
    for (uint32_t g = lane; g < groups; g += 32u) {
        const float w_s = mxfp_ue8m0_to_f32(
            b_sc[k_major ? (uint64_t(g) * a.n_rows + n) : (uint64_t(n) * groups + g)]);
        uint32_t bwords[4];
        if (k_major) {
            for (int wi = 0; wi < 4; ++wi) {
                const uint32_t kb = g * 16u + uint32_t(wi) * 4u;
                bwords[wi] = uint32_t(b_q8[(kb + 0u) * a.n_rows + n]) |
                             (uint32_t(b_q8[(kb + 1u) * a.n_rows + n]) << 8) |
                             (uint32_t(b_q8[(kb + 2u) * a.n_rows + n]) << 16) |
                             (uint32_t(b_q8[(kb + 3u) * a.n_rows + n]) << 24);
            }
        } else {
            const uint4 bw = b_q4[g];
            bwords[0] = bw.x; bwords[1] = bw.y; bwords[2] = bw.z; bwords[3] = bw.w;
        }
        uint32_t wh[16];
        for (int wi = 0; wi < 4; ++wi) mxfp4_u32_to_h2x4(bwords[wi], &wh[wi * 4]);
        for (int m = 0; m < 4; ++m) {
            if (m_base + uint32_t(m) < a.m_tokens) {
                device const uint4* ar = a_u4 + (uint64_t(m_base + uint32_t(m)) * groups + g) * 4ull;
                float gdot = 0.0f;
                for (int wi = 0; wi < 4; ++wi) {
                    const uint4 av = ar[wi];
                    gdot = hix2_dot2_u32(wh[wi * 4 + 0], av.x, gdot);
                    gdot = hix2_dot2_u32(wh[wi * 4 + 1], av.y, gdot);
                    gdot = hix2_dot2_u32(wh[wi * 4 + 2], av.z, gdot);
                    gdot = hix2_dot2_u32(wh[wi * 4 + 3], av.w, gdot);
                }
                acc[m] = fma(gdot, w_s, acc[m]);
            }
        }
    }
    for (int m = 0; m < 4; ++m) {
        const float sum = simd_sum(acc[m]);
        if (lane == 0u && m_base + uint32_t(m) < a.m_tokens) {
            const uint64_t oidx = uint64_t(m_base + uint32_t(m)) * a.ldc + n;
            if (a.out_f32 != 0u) reinterpret_cast<device float*>(a.c_va)[oidx] = sum;
            else reinterpret_cast<device uint16_t*>(a.c_va)[oidx] = hix2_f2h_bits(sum);
        }
    }
}

template <uint32_t BM, uint32_t BN>
union MxfpNaxTile {
    struct {
        half a[BM][32u];
        half b[BN][32u];
    } ab;
    float c[BM][BN];
};

template <uint32_t BM, uint32_t BN>
static inline void mxfp4_gemm_f16_tiled(
    constant Hix2Mxfp4GemmArgs& a,
    uint3 gid,
    uint3 lid,
    threadgroup MxfpNaxTile<BM, BN>* s_mem) {
    const uint32_t m0 = gid.y * BM;
    const uint32_t n0 = gid.x * BN;
    if (m0 >= a.m_tokens || n0 >= a.n_rows) return;
#if HIX2_MXFP_HAS_NAX
    constexpr uint32_t BK = 32u;
    const uint32_t tid = lid.x;
    const uint32_t groups = a.k_cols >> 5;
    const bool k_major = (a.layout_flags & HIX2_MXFP_LAYOUT_N_MAJOR) == 0u;
    device const uint16_t* a16 = reinterpret_cast<device const uint16_t*>(a.a_va);
    device const uint8_t* b_q8 = reinterpret_cast<device const uint8_t*>(a.b_q_va);
    device const uint2* b_q2 = reinterpret_cast<device const uint2*>(a.b_q_va);
    device const uint8_t* b_sc = reinterpret_cast<device const uint8_t*>(a.b_scale_va);

    constexpr auto mm_desc = matmul2d_descriptor(
        int(BM), int(BN), int(BK), false, true, false,
        matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<mm_desc, execution_simdgroups<4>> op;
    tensor<threadgroup half, dextents<int32_t, 2>, tensor_inline> tA(&s_mem->ab.a[0][0], dextents<int32_t, 2>(int(BK), int(BM)));
    tensor<threadgroup half, dextents<int32_t, 2>, tensor_inline> tB(&s_mem->ab.b[0][0], dextents<int32_t, 2>(int(BK), int(BN)));
    tensor<threadgroup float, dextents<int32_t, 2>, tensor_inline> tC(&s_mem->c[0][0], dextents<int32_t, 2>(int(BN), int(BM)));

    auto cT = op.template get_destination_cooperative_tensor<decltype(tA), decltype(tB), float>();
    #pragma unroll
    for (uint16_t i = 0u; i < cT.get_capacity(); ++i) {
        if (cT.is_valid_element(i)) cT[i] = 0.0f;
    }

    for (uint32_t g = 0u; g < groups; ++g) {
        const uint32_t k0 = g * BK;
        for (uint32_t idx = tid; idx < (BM * BK) / 8u; idx += 128u) {
            const uint32_t mr = idx >> 2;
            const uint32_t kc = (idx & 3u) * 8u;
            const uint32_t gm = m0 + mr;
            uint4 av = uint4(0u);
            if (gm < a.m_tokens) {
                av = *reinterpret_cast<device const uint4*>(a16 + uint64_t(gm) * a.k_cols + k0 + kc);
            }
            *reinterpret_cast<threadgroup uint4*>(&s_mem->ab.a[mr][kc]) = av;
        }
        // BN=64 rows, 2 halves per row => 128 threads load 8 bytes (16 nibbles) each
        const uint32_t nr = tid >> 1;
        const uint32_t kh = tid & 1u;
        const uint32_t gn = n0 + nr;
        if (gn < a.n_rows) {
            const float ws = mxfp_ue8m0_to_f32(
                b_sc[k_major ? (uint64_t(g) * a.n_rows + gn) : (uint64_t(gn) * groups + g)]);
            uint2 bv;
            if (k_major) {
                const uint32_t kb = g * 16u + kh * 8u;
                bv.x = uint32_t(b_q8[(kb + 0u) * a.n_rows + gn]) |
                       (uint32_t(b_q8[(kb + 1u) * a.n_rows + gn]) << 8) |
                       (uint32_t(b_q8[(kb + 2u) * a.n_rows + gn]) << 16) |
                       (uint32_t(b_q8[(kb + 3u) * a.n_rows + gn]) << 24);
                bv.y = uint32_t(b_q8[(kb + 4u) * a.n_rows + gn]) |
                       (uint32_t(b_q8[(kb + 5u) * a.n_rows + gn]) << 8) |
                       (uint32_t(b_q8[(kb + 6u) * a.n_rows + gn]) << 16) |
                       (uint32_t(b_q8[(kb + 7u) * a.n_rows + gn]) << 24);
            } else {
                bv = b_q2[(uint64_t(gn) * groups + g) * 2ull + kh];
            }
            uint32_t wh0[4], wh1[4];
            mxfp4_u32_to_h2x4(bv.x, wh0);
            mxfp4_u32_to_h2x4(bv.y, wh1);
            const float2 ws2 = float2(ws, ws);
            for (int i = 0; i < 4; ++i) {
                *reinterpret_cast<threadgroup half2*>(&s_mem->ab.b[nr][kh * 16u + i * 2]) =
                    half2(float2(as_type<half2>(wh0[i])) * ws2);
                *reinterpret_cast<threadgroup half2*>(&s_mem->ab.b[nr][kh * 16u + 8u + i * 2]) =
                    half2(float2(as_type<half2>(wh1[i])) * ws2);
            }
        } else {
            for (uint32_t k = 0u; k < 16u; k += 2u) {
                *reinterpret_cast<threadgroup half2*>(&s_mem->ab.b[nr][kh * 16u + k]) = half2(0.0f);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        op.run(tA, tB, cT);
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    cT.store(tC);
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (uint32_t idx = tid; idx < BM * BN; idx += 128u) {
        const uint32_t mr = idx >> 6;
        const uint32_t nc = idx & 63u;
        const uint32_t gm = m0 + mr;
        const uint32_t gn = n0 + nc;
        if (gm < a.m_tokens && gn < a.n_rows) {
            const float val = s_mem->c[mr][nc];
            const uint64_t oidx = uint64_t(gm) * a.ldc + gn;
            if (a.out_f32 != 0u) reinterpret_cast<device float*>(a.c_va)[oidx] = val;
            else reinterpret_cast<device uint16_t*>(a.c_va)[oidx] = hix2_f2h_bits(val);
        }
    }
#else
    (void)s_mem;
    for (uint32_t idx = lid.x; idx < BM * BN; idx += 128u) {
        mxfp4_eval_tile(a, false, m0 + (idx >> 6), n0 + (idx & 63u));
    }
#endif
}

kernel void hix2_mxfp4_gemm_f16(
    constant Hix2Mxfp4GemmArgs& a [[buffer(0)]],
    uint3 gid [[threadgroup_position_in_grid]],
    uint3 lid [[thread_position_in_threadgroup]]) {
    threadgroup MxfpNaxTile<32u, 64u> s_mem;
    mxfp4_gemm_f16_tiled<32u, 64u>(a, gid, lid, &s_mem);
}

kernel void hix2_mxfp4_gemm_64x64(
    constant Hix2Mxfp4GemmArgs& a [[buffer(0)]],
    uint3 gid [[threadgroup_position_in_grid]],
    uint3 lid [[thread_position_in_threadgroup]]) {
    threadgroup MxfpNaxTile<64u, 64u> s_mem;
    mxfp4_gemm_f16_tiled<64u, 64u>(a, gid, lid, &s_mem);
}

kernel void hix2_mxfp4_w4a8_gemm(
    constant Hix2Mxfp4GemmArgs& a [[buffer(0)]],
    uint3 gid [[threadgroup_position_in_grid]],
    uint3 lid [[thread_position_in_threadgroup]]) {
    const uint32_t n0 = gid.x * 64u;
    const uint32_t m0 = gid.y * 32u;
    for (uint32_t idx = lid.x; idx < 32u * 64u; idx += 128u) {
        mxfp4_eval_tile(a, true, m0 + (idx >> 6), n0 + (idx & 63u));
    }
}

// ---------------------------------------------------------------------------
// 3. MXFP8 W8A16 GEMV & GEMM (supports HIX2_MXFP_LAYOUT_SCALE_2D32 + SIMD32)
// ---------------------------------------------------------------------------
static inline void mxfp8_e4m3x4_to_raw_h2(uint32_t packed, thread uint32_t& h2_01, thread uint32_t& h2_23) {
    const uint32_t lo = packed & 0x0000FFFFu;
    const uint32_t hi = packed >> 16;
    h2_01 = ((lo & 0x0080u) << 8) | ((lo & 0x007Fu) << 7) |
            ((lo & 0x8000u) << 16) | ((lo & 0x7F00u) << 15);
    h2_23 = ((hi & 0x0080u) << 8) | ((hi & 0x007Fu) << 7) |
            ((hi & 0x8000u) << 16) | ((hi & 0x7F00u) << 15);
}

static inline float mxfp_scale_w8a16_f32(uint32_t scale_mode, uint32_t raw) {
    return mxfp_scale_to_f32(scale_mode, raw) * 256.0f;
}

kernel void hix2_mxfp8_w8a16_gemv(
    constant Hix2Mxfp8GemmArgs& a [[buffer(0)]],
    uint3 gid [[threadgroup_position_in_grid]],
    uint3 lid [[thread_position_in_threadgroup]]) {
    const uint32_t wave = lid.x >> 5;
    const uint32_t lane = lid.x & 31u;
    const uint32_t n = gid.x * 2u + wave;
    const uint32_t m_base = gid.y * 4u;
    if (n >= a.n_rows || m_base >= a.m_tokens) return;

    const uint32_t major_layout = a.layout_flags & HIX2_MXFP_LAYOUT_MAJOR_MASK;
    const bool k_major = (major_layout == HIX2_MXFP_LAYOUT_K_MAJOR);
    const bool scale_2d32 = (a.layout_flags & HIX2_MXFP_LAYOUT_SCALE_2D32) != 0u;
    const uint32_t scale_n = scale_2d32 ? (n >> 5) : n;
    const uint32_t scale_n_stride = scale_2d32 ? ((a.n_rows + 31u) >> 5) : a.n_rows;

    const uint32_t gs = (a.group_size > 0u) ? a.group_size : a.k_cols;
    const uint32_t groups = (a.k_cols + gs - 1u) / gs;
    const uint32_t chunks = a.k_cols >> 4;

    device const uint4* a_u4 = reinterpret_cast<device const uint4*>(a.a_va);
    device const uint4* b_q4 = reinterpret_cast<device const uint4*>(a.b_q_va) + uint64_t(n) * chunks;
    device const uint8_t* b_q8 = reinterpret_cast<device const uint8_t*>(a.b_q_va);
    device const uint8_t* b_sc8 = reinterpret_cast<device const uint8_t*>(a.b_scale_va) +
        (k_major ? 0ull : uint64_t(scale_n) * groups);
    device const uint16_t* b_sc16 = reinterpret_cast<device const uint16_t*>(a.b_scale_va) +
        (k_major ? 0ull : uint64_t(scale_n) * groups);

    float acc[4] = { 0.0f, 0.0f, 0.0f, 0.0f };
    for (uint32_t c = lane; c < chunks; c += 32u) {
        uint32_t bwords[4];
        if (k_major) {
            const uint32_t k_base = c << 4;
            for (int w = 0; w < 4; ++w) {
                const uint64_t kb = k_base + uint32_t(w) * 4u;
                bwords[w] = uint32_t(b_q8[(kb + 0u) * a.n_rows + n]) |
                            (uint32_t(b_q8[(kb + 1u) * a.n_rows + n]) << 8) |
                            (uint32_t(b_q8[(kb + 2u) * a.n_rows + n]) << 16) |
                            (uint32_t(b_q8[(kb + 3u) * a.n_rows + n]) << 24);
            }
        } else {
            const uint4 bw = b_q4[c];
            bwords[0] = bw.x; bwords[1] = bw.y; bwords[2] = bw.z; bwords[3] = bw.w;
        }
        for (int p = 0; p < 2; ++p) {
            const uint32_t k_pos = (c << 4) + uint32_t(p) * 8u;
            const uint32_t g = k_pos / gs;
            const uint64_t sidx = k_major ? (uint64_t(g) * scale_n_stride + scale_n) : uint64_t(g);
            const uint32_t sraw = (a.scale_mode == HIX2_MXFP_SCALE_F16_GRP) ? uint32_t(b_sc16[sidx]) : uint32_t(b_sc8[sidx]);
            const float w_scale = mxfp_scale_w8a16_f32(a.scale_mode, sraw);

            uint32_t bh[4];
            mxfp8_e4m3x4_to_raw_h2(bwords[p * 2 + 0], bh[0], bh[1]);
            mxfp8_e4m3x4_to_raw_h2(bwords[p * 2 + 1], bh[2], bh[3]);

            for (int m = 0; m < 4; ++m) {
                if (m_base + uint32_t(m) < a.m_tokens) {
                    const uint64_t a_off = (uint64_t(m_base + uint32_t(m)) * chunks + c) * 2ull + uint64_t(p);
                    const uint4 av = a_u4[a_off];
                    float cdot = 0.0f;
                    cdot = hix2_dot2_u32(bh[0], av.x, cdot);
                    cdot = hix2_dot2_u32(bh[1], av.y, cdot);
                    cdot = hix2_dot2_u32(bh[2], av.z, cdot);
                    cdot = hix2_dot2_u32(bh[3], av.w, cdot);
                    acc[m] += cdot * w_scale;
                }
            }
        }
    }

    for (int m = 0; m < 4; ++m) {
        const float sum = simd_sum(acc[m]);
        if (lane == 0u && m_base + uint32_t(m) < a.m_tokens) {
            const uint64_t oidx = uint64_t(m_base + uint32_t(m)) * a.ldc + n;
            if (a.out_f32 != 0u) reinterpret_cast<device float*>(a.c_va)[oidx] = sum;
            else reinterpret_cast<device uint16_t*>(a.c_va)[oidx] = hix2_f2h_bits(sum);
        }
    }
}

// Fast m=1 MXFP8 W8A16 GEMV (4 waves = 128 threads, 2 rows/wave sharing activation reads, 32 weights/lane per group).
// Grid: (ceil(n_rows/8), 1, 1), Block: (128, 1, 1)
template <uint32_t kWaves>
static inline void mxfp8_w8a16_gemv_fast_body(
    constant Hix2Mxfp8GemmArgs& a,
    uint3 gid,
    uint3 lid) {
    const uint32_t wave = lid.x >> 5;
    const uint32_t lane = lid.x & 31u;
    const uint32_t n0 = gid.x * (kWaves * 2u) + wave * 2u;
    const uint32_t n1 = n0 + 1u;
    if (n0 >= a.n_rows || a.m_tokens == 0u) return;

    const uint32_t major_layout = a.layout_flags & HIX2_MXFP_LAYOUT_MAJOR_MASK;
    const bool k_major = (major_layout == HIX2_MXFP_LAYOUT_K_MAJOR);
    const bool scale_2d32 = (a.layout_flags & HIX2_MXFP_LAYOUT_SCALE_2D32) != 0u;
    const uint32_t gs = (a.group_size > 0u) ? a.group_size : a.k_cols;
    const uint32_t groups = (a.k_cols + gs - 1u) / gs;
    const bool fast_m1 = (a.m_tokens == 1u) && !k_major && (gs == 32u) && ((a.k_cols & 31u) == 0u) &&
        ((reinterpret_cast<uint64_t>(a.b_q_va) & 15ull) == 0ull) &&
        ((reinterpret_cast<uint64_t>(a.a_va) & 15ull) == 0ull);

    if (fast_m1) {
        const bool has_n1 = (n1 < a.n_rows);
        const uint32_t chunks = a.k_cols >> 4;
        const uint32_t sn0 = scale_2d32 ? (n0 >> 5) : n0;
        const uint32_t sn1 = scale_2d32 ? (n1 >> 5) : n1;
        device const uint4* a_u4 = reinterpret_cast<device const uint4*>(a.a_va);
        device const uint4* b_q4_0 = reinterpret_cast<device const uint4*>(a.b_q_va) + uint64_t(n0) * chunks;
        device const uint4* b_q4_1 = reinterpret_cast<device const uint4*>(a.b_q_va) + uint64_t(n1) * chunks;
        device const uint8_t* b_sc8_0 = reinterpret_cast<device const uint8_t*>(a.b_scale_va) + uint64_t(sn0) * groups;
        device const uint8_t* b_sc8_1 = reinterpret_cast<device const uint8_t*>(a.b_scale_va) + uint64_t(sn1) * groups;
        device const uint16_t* b_sc16_0 = reinterpret_cast<device const uint16_t*>(a.b_scale_va) + uint64_t(sn0) * groups;
        device const uint16_t* b_sc16_1 = reinterpret_cast<device const uint16_t*>(a.b_scale_va) + uint64_t(sn1) * groups;

        float acc0 = 0.0f;
        float acc1 = 0.0f;
        for (uint32_t g = lane; g < groups; g += 32u) {
            const uint4 a0 = a_u4[g * 4u + 0u];
            const uint4 a1 = a_u4[g * 4u + 1u];
            const uint4 a2 = a_u4[g * 4u + 2u];
            const uint4 a3 = a_u4[g * 4u + 3u];

            {
                const uint4 bw0 = b_q4_0[g * 2u + 0u];
                const uint4 bw1 = b_q4_0[g * 2u + 1u];
                const uint32_t sraw0 = (a.scale_mode == HIX2_MXFP_SCALE_F16_GRP) ? uint32_t(b_sc16_0[g]) : uint32_t(b_sc8_0[g]);
                const float ws0 = mxfp_scale_w8a16_f32(a.scale_mode, sraw0);
                uint32_t bh0, bh1, bh2, bh3, bh4, bh5, bh6, bh7;
                mxfp8_e4m3x4_to_raw_h2(bw0.x, bh0, bh1);
                mxfp8_e4m3x4_to_raw_h2(bw0.y, bh2, bh3);
                mxfp8_e4m3x4_to_raw_h2(bw0.z, bh4, bh5);
                mxfp8_e4m3x4_to_raw_h2(bw0.w, bh6, bh7);
                float cd0 = 0.0f;
                cd0 = hix2_dot2_u32(bh0, a0.x, cd0);
                cd0 = hix2_dot2_u32(bh1, a0.y, cd0);
                cd0 = hix2_dot2_u32(bh2, a0.z, cd0);
                cd0 = hix2_dot2_u32(bh3, a0.w, cd0);
                cd0 = hix2_dot2_u32(bh4, a1.x, cd0);
                cd0 = hix2_dot2_u32(bh5, a1.y, cd0);
                cd0 = hix2_dot2_u32(bh6, a1.z, cd0);
                cd0 = hix2_dot2_u32(bh7, a1.w, cd0);
                mxfp8_e4m3x4_to_raw_h2(bw1.x, bh0, bh1);
                mxfp8_e4m3x4_to_raw_h2(bw1.y, bh2, bh3);
                mxfp8_e4m3x4_to_raw_h2(bw1.z, bh4, bh5);
                mxfp8_e4m3x4_to_raw_h2(bw1.w, bh6, bh7);
                cd0 = hix2_dot2_u32(bh0, a2.x, cd0);
                cd0 = hix2_dot2_u32(bh1, a2.y, cd0);
                cd0 = hix2_dot2_u32(bh2, a2.z, cd0);
                cd0 = hix2_dot2_u32(bh3, a2.w, cd0);
                cd0 = hix2_dot2_u32(bh4, a3.x, cd0);
                cd0 = hix2_dot2_u32(bh5, a3.y, cd0);
                cd0 = hix2_dot2_u32(bh6, a3.z, cd0);
                cd0 = hix2_dot2_u32(bh7, a3.w, cd0);
                acc0 = fma(cd0, ws0, acc0);
            }
            if (has_n1) {
                const uint4 bw0 = b_q4_1[g * 2u + 0u];
                const uint4 bw1 = b_q4_1[g * 2u + 1u];
                const uint32_t sraw1 = (a.scale_mode == HIX2_MXFP_SCALE_F16_GRP) ? uint32_t(b_sc16_1[g]) : uint32_t(b_sc8_1[g]);
                const float ws1 = mxfp_scale_w8a16_f32(a.scale_mode, sraw1);
                uint32_t bh0, bh1, bh2, bh3, bh4, bh5, bh6, bh7;
                mxfp8_e4m3x4_to_raw_h2(bw0.x, bh0, bh1);
                mxfp8_e4m3x4_to_raw_h2(bw0.y, bh2, bh3);
                mxfp8_e4m3x4_to_raw_h2(bw0.z, bh4, bh5);
                mxfp8_e4m3x4_to_raw_h2(bw0.w, bh6, bh7);
                float cd1 = 0.0f;
                cd1 = hix2_dot2_u32(bh0, a0.x, cd1);
                cd1 = hix2_dot2_u32(bh1, a0.y, cd1);
                cd1 = hix2_dot2_u32(bh2, a0.z, cd1);
                cd1 = hix2_dot2_u32(bh3, a0.w, cd1);
                cd1 = hix2_dot2_u32(bh4, a1.x, cd1);
                cd1 = hix2_dot2_u32(bh5, a1.y, cd1);
                cd1 = hix2_dot2_u32(bh6, a1.z, cd1);
                cd1 = hix2_dot2_u32(bh7, a1.w, cd1);
                mxfp8_e4m3x4_to_raw_h2(bw1.x, bh0, bh1);
                mxfp8_e4m3x4_to_raw_h2(bw1.y, bh2, bh3);
                mxfp8_e4m3x4_to_raw_h2(bw1.z, bh4, bh5);
                mxfp8_e4m3x4_to_raw_h2(bw1.w, bh6, bh7);
                cd1 = hix2_dot2_u32(bh0, a2.x, cd1);
                cd1 = hix2_dot2_u32(bh1, a2.y, cd1);
                cd1 = hix2_dot2_u32(bh2, a2.z, cd1);
                cd1 = hix2_dot2_u32(bh3, a2.w, cd1);
                cd1 = hix2_dot2_u32(bh4, a3.x, cd1);
                cd1 = hix2_dot2_u32(bh5, a3.y, cd1);
                cd1 = hix2_dot2_u32(bh6, a3.z, cd1);
                cd1 = hix2_dot2_u32(bh7, a3.w, cd1);
                acc1 = fma(cd1, ws1, acc1);
            }
        }
        const float sum0 = simd_sum(acc0);
        const float sum1 = has_n1 ? simd_sum(acc1) : 0.0f;
        if (lane == 0u) {
            if (a.out_f32 != 0u) {
                reinterpret_cast<device float*>(a.c_va)[n0] = sum0;
                if (has_n1) reinterpret_cast<device float*>(a.c_va)[n1] = sum1;
            } else {
                reinterpret_cast<device uint16_t*>(a.c_va)[n0] = hix2_f2h_bits(sum0);
                if (has_n1) reinterpret_cast<device uint16_t*>(a.c_va)[n1] = hix2_f2h_bits(sum1);
            }
        }
        return;
    }

    const uint32_t scale_n_stride = scale_2d32 ? ((a.n_rows + 31u) >> 5) : a.n_rows;
    device const uint16_t* a16 = reinterpret_cast<device const uint16_t*>(a.a_va);
    device const uint8_t* b_q8 = reinterpret_cast<device const uint8_t*>(a.b_q_va);
    device const uint8_t* b_sc8 = reinterpret_cast<device const uint8_t*>(a.b_scale_va);
    device const uint16_t* b_sc16 = reinterpret_cast<device const uint16_t*>(a.b_scale_va);
    for (uint32_t r = 0u; r < 2u; ++r) {
        const uint32_t n = n0 + r;
        if (n >= a.n_rows) break;
        const uint32_t sn = scale_2d32 ? (n >> 5) : n;
        for (uint32_t m = 0u; m < a.m_tokens; ++m) {
            float acc = 0.0f;
            for (uint32_t k = lane; k < a.k_cols; k += 32u) {
                const uint32_t g = k / gs;
                const uint64_t sidx = k_major ? (uint64_t(g) * scale_n_stride + sn) : (uint64_t(sn) * groups + g);
                const uint32_t sraw = (a.scale_mode == HIX2_MXFP_SCALE_F16_GRP) ? uint32_t(b_sc16[sidx]) : uint32_t(b_sc8[sidx]);
                const float w_scale = mxfp_scale_to_f32(a.scale_mode, sraw);
                const uint64_t qidx = k_major ? (uint64_t(k) * a.n_rows + n) : (uint64_t(n) * a.k_cols + k);
                acc = fma(hix2_h_bits2f(a16[uint64_t(m) * a.k_cols + k]), mxfp_e4m3_to_f32(b_q8[qidx]) * w_scale, acc);
            }
            const float sum = simd_sum(acc);
            if (lane == 0u) {
                const uint64_t oidx = uint64_t(m) * a.ldc + n;
                if (a.out_f32 != 0u) reinterpret_cast<device float*>(a.c_va)[oidx] = sum;
                else reinterpret_cast<device uint16_t*>(a.c_va)[oidx] = hix2_f2h_bits(sum);
            }
        }
    }
}

kernel void hix2_mxfp8_w8a16_gemv_fast(
    constant Hix2Mxfp8GemmArgs& a [[buffer(0)]],
    uint3 gid [[threadgroup_position_in_grid]],
    uint3 lid [[thread_position_in_threadgroup]]) {
    mxfp8_w8a16_gemv_fast_body<4u>(a, gid, lid);
}

kernel void hix2_mxfp8_w8a16_gemv_fast_w1(
    constant Hix2Mxfp8GemmArgs& a [[buffer(0)]],
    uint3 gid [[threadgroup_position_in_grid]],
    uint3 lid [[thread_position_in_threadgroup]]) {
    mxfp8_w8a16_gemv_fast_body<1u>(a, gid, lid);
}

#if HIX2_MXFP_HAS_NAX
template <uint32_t BM, uint32_t BN>
static inline void mxfp8_gemm_w8a16_tiled(
    constant Hix2Mxfp8GemmArgs& a,
    uint3 gid,
    uint3 lid,
    threadgroup MxfpNaxTile<BM, BN>* s_mem) {
    const uint32_t m0 = gid.y * BM;
    const uint32_t n0 = gid.x * BN;
    if (m0 >= a.m_tokens || n0 >= a.n_rows) return;

    const uint32_t tid = lid.x;
    const uint32_t major_layout = a.layout_flags & HIX2_MXFP_LAYOUT_MAJOR_MASK;
    const bool k_major = (major_layout == HIX2_MXFP_LAYOUT_K_MAJOR);
    const bool scale_2d32 = (a.layout_flags & HIX2_MXFP_LAYOUT_SCALE_2D32) != 0u;
    const uint32_t n_sc_stride = scale_2d32 ? ((a.n_rows + 31u) >> 5) : a.n_rows;
    const uint32_t gs = (a.group_size > 0u) ? a.group_size : a.k_cols;
    const uint32_t groups = (a.k_cols + gs - 1u) / gs;
    const uint32_t chunks = a.k_cols >> 4;

    device const uint16_t* a16 = reinterpret_cast<device const uint16_t*>(a.a_va);
    device const uint4* b_q4 = reinterpret_cast<device const uint4*>(a.b_q_va);
    device const uint8_t* b_q8 = reinterpret_cast<device const uint8_t*>(a.b_q_va);
    device const uint8_t* b_sc8 = reinterpret_cast<device const uint8_t*>(a.b_scale_va);
    device const uint16_t* b_sc16 = reinterpret_cast<device const uint16_t*>(a.b_scale_va);

    constexpr uint32_t BK = 32u;
    constexpr auto mm_desc = matmul2d_descriptor(
        int(BM), int(BN), int(BK), false, true, false,
        matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<mm_desc, execution_simdgroups<4>> op;
    tensor<threadgroup half, dextents<int32_t, 2>, tensor_inline> tA(&s_mem->ab.a[0][0], dextents<int32_t, 2>(int(BK), int(BM)));
    tensor<threadgroup half, dextents<int32_t, 2>, tensor_inline> tB(&s_mem->ab.b[0][0], dextents<int32_t, 2>(int(BK), int(BN)));
    tensor<threadgroup float, dextents<int32_t, 2>, tensor_inline> tC(&s_mem->c[0][0], dextents<int32_t, 2>(int(BN), int(BM)));

    auto cT = op.template get_destination_cooperative_tensor<decltype(tA), decltype(tB), float>();
    #pragma unroll
    for (uint16_t i = 0u; i < cT.get_capacity(); ++i) {
        if (cT.is_valid_element(i)) cT[i] = 0.0f;
    }

    for (uint32_t k0 = 0u; k0 < a.k_cols; k0 += BK) {
        for (uint32_t idx = tid; idx < (BM * BK) / 8u; idx += 128u) {
            const uint32_t mr = idx >> 2;
            const uint32_t kc = (idx & 3u) * 8u;
            const uint32_t gm = m0 + mr;
            uint4 av = uint4(0u);
            if (gm < a.m_tokens && (k0 + kc) < a.k_cols) {
                av = *reinterpret_cast<device const uint4*>(a16 + uint64_t(gm) * a.k_cols + k0 + kc);
            }
            *reinterpret_cast<threadgroup uint4*>(&s_mem->ab.a[mr][kc]) = av;
        }

        // BN=64 rows, 2 halves of 16B E4M3 per row => 128 threads load 16 E4M3 weights each
        const uint32_t nr = tid >> 1;
        const uint32_t kh = tid & 1u;
        const uint32_t gn = n0 + nr;
        const uint32_t kc_base = kh * 16u;
        const uint32_t k_abs = k0 + kc_base;
        if (gn < a.n_rows && k_abs < a.k_cols) {
            const uint32_t gn_sc = scale_2d32 ? (gn >> 5) : gn;
            const uint32_t g0 = k_abs / gs;
            const uint32_t g1 = (k_abs + 8u) / gs;
            const uint64_t sidx0 = k_major ? (uint64_t(g0) * n_sc_stride + gn_sc) : (uint64_t(gn_sc) * groups + g0);
            const uint32_t sraw0 = (a.scale_mode == HIX2_MXFP_SCALE_F16_GRP) ? uint32_t(b_sc16[sidx0]) : uint32_t(b_sc8[sidx0]);
            const float sc0 = mxfp_scale_w8a16_f32(a.scale_mode, sraw0);
            float sc1 = sc0;
            if (g1 != g0) {
                const uint64_t sidx1 = k_major ? (uint64_t(g1) * n_sc_stride + gn_sc) : (uint64_t(gn_sc) * groups + g1);
                const uint32_t sraw1 = (a.scale_mode == HIX2_MXFP_SCALE_F16_GRP) ? uint32_t(b_sc16[sidx1]) : uint32_t(b_sc8[sidx1]);
                sc1 = mxfp_scale_w8a16_f32(a.scale_mode, sraw1);
            }
            uint32_t bw[4];
            if (k_major) {
                for (int w = 0; w < 4; ++w) {
                    const uint64_t kb = k_abs + uint32_t(w) * 4u;
                    bw[w] = uint32_t(b_q8[(kb + 0u) * a.n_rows + gn]) |
                            (uint32_t(b_q8[(kb + 1u) * a.n_rows + gn]) << 8) |
                            (uint32_t(b_q8[(kb + 2u) * a.n_rows + gn]) << 16) |
                            (uint32_t(b_q8[(kb + 3u) * a.n_rows + gn]) << 24);
                }
            } else {
                const uint4 qv = b_q4[uint64_t(gn) * chunks + (k_abs >> 4)];
                bw[0] = qv.x; bw[1] = qv.y; bw[2] = qv.z; bw[3] = qv.w;
            }
            const float2 sv0 = float2(sc0, sc0);
            const float2 sv1 = float2(sc1, sc1);
            for (int w = 0; w < 4; ++w) {
                uint32_t h01, h23;
                mxfp8_e4m3x4_to_raw_h2(bw[w], h01, h23);
                const float2 sv = (w < 2) ? sv0 : sv1;
                *reinterpret_cast<threadgroup half2*>(&s_mem->ab.b[nr][kc_base + w * 4 + 0]) =
                    half2(float2(as_type<half2>(h01)) * sv);
                *reinterpret_cast<threadgroup half2*>(&s_mem->ab.b[nr][kc_base + w * 4 + 2]) =
                    half2(float2(as_type<half2>(h23)) * sv);
            }
        } else {
            for (uint32_t k = 0u; k < 16u; k += 2u) {
                *reinterpret_cast<threadgroup half2*>(&s_mem->ab.b[nr][kc_base + k]) = half2(0.0f);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        op.run(tA, tB, cT);
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    cT.store(tC);
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (uint32_t idx = tid; idx < BM * BN; idx += 128u) {
        const uint32_t mr = idx >> 6;
        const uint32_t nc = idx & 63u;
        const uint32_t gm = m0 + mr;
        const uint32_t gn = n0 + nc;
        if (gm < a.m_tokens && gn < a.n_rows) {
            const float val = s_mem->c[mr][nc];
            const uint64_t oidx = uint64_t(gm) * a.ldc + gn;
            if (a.out_f32 != 0u) reinterpret_cast<device float*>(a.c_va)[oidx] = val;
            else reinterpret_cast<device uint16_t*>(a.c_va)[oidx] = hix2_f2h_bits(val);
        }
    }
}
#else
struct Mxfp8SimdTile {
    half a[32][24];
    half b[64][24];
    float c[32][68];
    float tmp[4][8][8];
};

template <uint32_t BM, uint32_t BN>
static inline void mxfp8_gemm_w8a16_tiled(
    constant Hix2Mxfp8GemmArgs& a,
    uint3 gid,
    uint3 lid,
    threadgroup Mxfp8SimdTile* st) {
    constexpr uint32_t BK = 16u;
    const uint32_t m0 = gid.y * BM;
    const uint32_t n0 = gid.x * BN;
    if (m0 >= a.m_tokens || n0 >= a.n_rows) return;
    const uint32_t tid = lid.x;
    const uint32_t wave = tid >> 5;
    const uint32_t wm = wave >> 1;
    const uint32_t wn = wave & 1u;
    const uint32_t major_layout = a.layout_flags & HIX2_MXFP_LAYOUT_MAJOR_MASK;
    const bool k_major = (major_layout == HIX2_MXFP_LAYOUT_K_MAJOR);
    const bool scale_2d32 = (a.layout_flags & HIX2_MXFP_LAYOUT_SCALE_2D32) != 0u;
    const uint32_t n_sc_stride = scale_2d32 ? ((a.n_rows + 31u) >> 5) : a.n_rows;
    const uint32_t gs = (a.group_size > 0u) ? a.group_size : a.k_cols;
    const uint32_t groups = (a.k_cols + gs - 1u) / gs;
    const uint32_t chunks = a.k_cols >> 4;
    const bool split_half = ((gs & 15u) != 0u);
    device const uint16_t* a16 = reinterpret_cast<device const uint16_t*>(a.a_va);
    device const uint4* b_q4 = reinterpret_cast<device const uint4*>(a.b_q_va);
    device const uint8_t* b_q8 = reinterpret_cast<device const uint8_t*>(a.b_q_va);
    device const uint8_t* b_sc8 = reinterpret_cast<device const uint8_t*>(a.b_scale_va);
    device const uint16_t* b_sc16 = reinterpret_cast<device const uint16_t*>(a.b_scale_va);

    for (uint32_t m_sub = 0u; m_sub < BM; m_sub += 32u) {
        const uint32_t gm_base = m0 + m_sub;
        if (gm_base >= a.m_tokens) break;
        simdgroup_float8x8 acc0[2][4];
        for (int i = 0; i < 2; ++i)
            for (int j = 0; j < 4; ++j)
                acc0[i][j] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);

        for (uint32_t c = 0u; c < chunks; ++c) {
            const uint32_t k0 = c * BK;
            const uint32_t g0 = k0 / gs;
            const uint32_t g1 = (k0 + 8u) / gs;

            for (uint32_t idx = tid; idx < 32u * BK; idx += 128u) {
                const uint32_t mr = idx >> 4;
                const uint32_t kc = idx & 15u;
                const uint32_t gm = gm_base + mr;
                st->a[mr][kc] = (gm < a.m_tokens) ? as_type<half>(a16[uint64_t(gm) * a.k_cols + k0 + kc]) : half(0.0f);
            }

            if (tid < BN) {
                const uint32_t gn = n0 + tid;
                if (gn < a.n_rows) {
                    const uint32_t gn_sc = scale_2d32 ? (gn >> 5) : gn;
                    const uint64_t sidx0 = k_major ? (uint64_t(g0) * n_sc_stride + gn_sc) : (uint64_t(gn_sc) * groups + g0);
                    const uint32_t sraw0 = (a.scale_mode == HIX2_MXFP_SCALE_F16_GRP) ? uint32_t(b_sc16[sidx0]) : uint32_t(b_sc8[sidx0]);
                    const float sc0 = mxfp_scale_to_f32(a.scale_mode, sraw0);
                    float sc1 = sc0;
                    if (split_half) {
                        const uint64_t sidx1 = k_major ? (uint64_t(g1) * n_sc_stride + gn_sc) : (uint64_t(gn_sc) * groups + g1);
                        const uint32_t sraw1 = (a.scale_mode == HIX2_MXFP_SCALE_F16_GRP) ? uint32_t(b_sc16[sidx1]) : uint32_t(b_sc8[sidx1]);
                        sc1 = mxfp_scale_to_f32(a.scale_mode, sraw1);
                    }
                    uint32_t bwords[4];
                    if (k_major) {
                        for (int w = 0; w < 4; ++w) {
                            const uint64_t kb = k0 + uint32_t(w) * 4u;
                            bwords[w] = uint32_t(b_q8[(kb + 0u) * a.n_rows + gn]) |
                                        (uint32_t(b_q8[(kb + 1u) * a.n_rows + gn]) << 8) |
                                        (uint32_t(b_q8[(kb + 2u) * a.n_rows + gn]) << 16) |
                                        (uint32_t(b_q8[(kb + 3u) * a.n_rows + gn]) << 24);
                        }
                    } else {
                        const uint4 bw = b_q4[uint64_t(gn) * chunks + c];
                        bwords[0] = bw.x; bwords[1] = bw.y; bwords[2] = bw.z; bwords[3] = bw.w;
                    }
                    for (int w = 0; w < 4; ++w) {
                        const float sc = (w < 2) ? sc0 : sc1;
                        const uint32_t pk = bwords[w];
                        for (int byte_i = 0; byte_i < 4; ++byte_i) {
                            const uint8_t qb = static_cast<uint8_t>((pk >> (byte_i * 8)) & 0xFFu);
                            st->b[tid][w * 4 + byte_i] = half(mxfp_e4m3_to_f32(qb) * sc);
                        }
                    }
                } else {
                    for (uint32_t k = 0u; k < BK; ++k) st->b[tid][k] = half(0.0f);
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);

            for (int i = 0; i < 2; ++i) {
                const uint32_t mr = wm * 16u + uint32_t(i) * 8u;
                simdgroup_half8x8 ma0, ma1;
                simdgroup_load(ma0, &st->a[mr][0], BK + 8u, ulong2(0, 0), false);
                simdgroup_load(ma1, &st->a[mr][8], BK + 8u, ulong2(0, 0), false);
                for (int j = 0; j < 4; ++j) {
                    const uint32_t nc = wn * 32u + uint32_t(j) * 8u;
                    simdgroup_half8x8 mb0, mb1;
                    simdgroup_load(mb0, &st->b[nc][0], BK + 8u, ulong2(0, 0), true);
                    simdgroup_load(mb1, &st->b[nc][8], BK + 8u, ulong2(0, 0), true);
                    simdgroup_multiply_accumulate(acc0[i][j], ma0, mb0, acc0[i][j]);
                    simdgroup_multiply_accumulate(acc0[i][j], ma1, mb1, acc0[i][j]);
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }

        for (int i = 0; i < 2; ++i) {
            const uint32_t mr = wm * 16u + uint32_t(i) * 8u;
            for (int j = 0; j < 4; ++j) {
                const uint32_t nc = wn * 32u + uint32_t(j) * 8u;
                simdgroup_store(acc0[i][j], &st->tmp[wave][0][0], 8u);
                simdgroup_barrier(mem_flags::mem_threadgroup);
                const uint32_t lane = tid & 31u;
                for (uint32_t e = lane; e < 64u; e += 32u) {
                    st->c[mr + (e >> 3)][nc + (e & 7u)] = st->tmp[wave][e >> 3][e & 7u];
                }
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        for (uint32_t idx = tid; idx < 32u * BN; idx += 128u) {
            const uint32_t mr = idx >> 6;
            const uint32_t nc = idx & 63u;
            const uint32_t gm = gm_base + mr;
            const uint32_t gn = n0 + nc;
            if (gm < a.m_tokens && gn < a.n_rows) {
                const float val = st->c[mr][nc];
                const uint64_t oidx = uint64_t(gm) * a.ldc + gn;
                if (a.out_f32 != 0u) reinterpret_cast<device float*>(a.c_va)[oidx] = val;
                else reinterpret_cast<device uint16_t*>(a.c_va)[oidx] = hix2_f2h_bits(val);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
}
#endif

// Tiled NAX (Metal 4) / simdgroup_half8x8 (Metal 3) MXFP8 W8A16 prefill GEMM
// Grid: (ceil(N/64), ceil(M/32), 1), Block: (128, 1, 1)
kernel void hix2_mxfp8_w8a16_gemm(
    constant Hix2Mxfp8GemmArgs& a [[buffer(0)]],
    uint3 gid [[threadgroup_position_in_grid]],
    uint3 lid [[thread_position_in_threadgroup]]) {
#if HIX2_MXFP_HAS_NAX
    threadgroup MxfpNaxTile<32u, 64u> s_mem;
    mxfp8_gemm_w8a16_tiled<32u, 64u>(a, gid, lid, &s_mem);
#else
    threadgroup Mxfp8SimdTile s_mem;
    mxfp8_gemm_w8a16_tiled<32u, 64u>(a, gid, lid, &s_mem);
#endif
}

// Grid: (ceil(N/64), ceil(M/64), 1), Block: (128, 1, 1)
kernel void hix2_mxfp8_w8a16_gemm_64x64(
    constant Hix2Mxfp8GemmArgs& a [[buffer(0)]],
    uint3 gid [[threadgroup_position_in_grid]],
    uint3 lid [[thread_position_in_threadgroup]]) {
#if HIX2_MXFP_HAS_NAX
    threadgroup MxfpNaxTile<64u, 64u> s_mem;
    mxfp8_gemm_w8a16_tiled<64u, 64u>(a, gid, lid, &s_mem);
#else
    threadgroup Mxfp8SimdTile s_mem;
    mxfp8_gemm_w8a16_tiled<64u, 64u>(a, gid, lid, &s_mem);
#endif
}

#if HIX2_MXFP_HAS_NAX
template <uint32_t BM, uint32_t BN>
union MxfpNaxTile64 {
    struct {
        half a[BM][64u];
        half b[BN][64u];
    } ab;
    float c[BM][BN];
};

static inline void mxfp8_dequant_32_to_tg(
    device const uint4* b_q4,
    device const uint8_t* b_q8,
    device const uint8_t* b_sc8,
    device const uint16_t* b_sc16,
    uint32_t n_rows,
    uint32_t k_cols,
    uint32_t gs,
    uint32_t groups,
    uint32_t chunks,
    uint32_t scale_mode,
    bool k_major,
    bool scale_2d32,
    uint32_t n_sc_stride,
    uint32_t gn,
    uint32_t k_abs,
    threadgroup half* dst) {
    if (gn >= n_rows || k_abs >= k_cols) {
        for (uint32_t k = 0u; k < 32u; k += 2u) {
            *reinterpret_cast<threadgroup half2*>(dst + k) = half2(0.0f);
        }
        return;
    }
    const uint32_t gn_sc = scale_2d32 ? (gn >> 5) : gn;
    const uint32_t g0 = k_abs / gs;
    const uint64_t sidx0 = k_major ? (uint64_t(g0) * n_sc_stride + gn_sc) : (uint64_t(gn_sc) * groups + g0);
    const uint32_t sraw0 = (scale_mode == HIX2_MXFP_SCALE_F16_GRP) ? uint32_t(b_sc16[sidx0]) : uint32_t(b_sc8[sidx0]);
    const float sc0 = mxfp_scale_w8a16_f32(scale_mode, sraw0);
    const bool aligned_gs = (gs >= 32u) && ((k_abs % gs) == 0u);
    const bool full_32 = ((k_abs + 31u) < k_cols);

    if (!k_major && aligned_gs && full_32) {
        const float2 sv = float2(sc0, sc0);
        const uint32_t c0 = k_abs >> 4;
        const uint4 q0 = b_q4[uint64_t(gn) * chunks + c0 + 0u];
        const uint4 q1 = b_q4[uint64_t(gn) * chunks + c0 + 1u];
        const uint32_t bw[8] = { q0.x, q0.y, q0.z, q0.w, q1.x, q1.y, q1.z, q1.w };
        for (int w = 0; w < 8; ++w) {
            uint32_t h01, h23;
            mxfp8_e4m3x4_to_raw_h2(bw[w], h01, h23);
            *reinterpret_cast<threadgroup half2*>(dst + w * 4 + 0) = half2(float2(as_type<half2>(h01)) * sv);
            *reinterpret_cast<threadgroup half2*>(dst + w * 4 + 2) = half2(float2(as_type<half2>(h23)) * sv);
        }
        return;
    }

    for (uint32_t k = 0u; k < 32u; k += 2u) {
        const uint32_t kk = k_abs + k;
        float v0 = 0.0f;
        float v1 = 0.0f;
        if (kk < k_cols) {
            const uint32_t gk = kk / gs;
            const uint64_t si = k_major ? (uint64_t(gk) * n_sc_stride + gn_sc) : (uint64_t(gn_sc) * groups + gk);
            const uint32_t sr = (scale_mode == HIX2_MXFP_SCALE_F16_GRP) ? uint32_t(b_sc16[si]) : uint32_t(b_sc8[si]);
            const float sc = mxfp_scale_to_f32(scale_mode, sr);
            const uint64_t qi = k_major ? (uint64_t(kk) * n_rows + gn) : (uint64_t(gn) * k_cols + kk);
            v0 = mxfp_e4m3_to_f32(b_q8[qi]) * sc;
        }
        if ((kk + 1u) < k_cols) {
            const uint32_t gk = (kk + 1u) / gs;
            const uint64_t si = k_major ? (uint64_t(gk) * n_sc_stride + gn_sc) : (uint64_t(gn_sc) * groups + gk);
            const uint32_t sr = (scale_mode == HIX2_MXFP_SCALE_F16_GRP) ? uint32_t(b_sc16[si]) : uint32_t(b_sc8[si]);
            const float sc = mxfp_scale_to_f32(scale_mode, sr);
            const uint64_t qi = k_major ? (uint64_t(kk + 1u) * n_rows + gn) : (uint64_t(gn) * k_cols + kk + 1u);
            v1 = mxfp_e4m3_to_f32(b_q8[qi]) * sc;
        }
        *reinterpret_cast<threadgroup half2*>(dst + k) = half2(float2(v0, v1));
    }
}

#endif

// Grid: (ceil(N/64), ceil(M/16), 1), Block: (128, 1, 1)
kernel void hix2_mxfp8_w8a16_gemm_16x64(
    constant Hix2Mxfp8GemmArgs& a [[buffer(0)]],
    uint3 gid [[threadgroup_position_in_grid]],
    uint3 lid [[thread_position_in_threadgroup]]) {
#if HIX2_MXFP_HAS_NAX
    threadgroup MxfpNaxTile<16u, 64u> s_mem;
    mxfp8_gemm_w8a16_tiled<16u, 64u>(a, gid, lid, &s_mem);
#else
    threadgroup Mxfp8SimdTile s_mem;
    mxfp8_gemm_w8a16_tiled<32u, 64u>(a, gid, lid, &s_mem);
#endif
}

#if !HIX2_MXFP_HAS_NAX
struct Mxfp8SimdTile64x128 {
    half a[32][24];
    half b[128][24];
    float c[32][132];
    float tmp[8][8][8];
};
#endif

// Grid: (ceil(N/128), ceil(M/64), 1), Block: (256, 1, 1)
kernel void hix2_mxfp8_w8a16_gemm_64x128(
    constant Hix2Mxfp8GemmArgs& a [[buffer(0)]],
    uint3 gid [[threadgroup_position_in_grid]],
    uint3 lid [[thread_position_in_threadgroup]]) {
    const uint32_t m0 = gid.y * 64u;
    const uint32_t n0 = gid.x * 128u;
    if (m0 >= a.m_tokens || n0 >= a.n_rows) return;

    const uint32_t tid = lid.x;
    const uint32_t major_layout = a.layout_flags & HIX2_MXFP_LAYOUT_MAJOR_MASK;
    const bool k_major = (major_layout == HIX2_MXFP_LAYOUT_K_MAJOR);
    const bool scale_2d32 = (a.layout_flags & HIX2_MXFP_LAYOUT_SCALE_2D32) != 0u;
    const uint32_t n_sc_stride = scale_2d32 ? ((a.n_rows + 31u) >> 5) : a.n_rows;
    const uint32_t gs = (a.group_size > 0u) ? a.group_size : a.k_cols;
    const uint32_t groups = (a.k_cols + gs - 1u) / gs;
    const uint32_t chunks = a.k_cols >> 4;

    device const uint16_t* a16 = reinterpret_cast<device const uint16_t*>(a.a_va);
    device const uint4* b_q4 = reinterpret_cast<device const uint4*>(a.b_q_va);
    device const uint8_t* b_q8 = reinterpret_cast<device const uint8_t*>(a.b_q_va);
    device const uint8_t* b_sc8 = reinterpret_cast<device const uint8_t*>(a.b_scale_va);
    device const uint16_t* b_sc16 = reinterpret_cast<device const uint16_t*>(a.b_scale_va);

#if HIX2_MXFP_HAS_NAX
    threadgroup MxfpNaxTile64<64u, 128u> s_mem;
    constexpr uint32_t BK = 64u;
    constexpr auto mm_desc = matmul2d_descriptor(
        64, 128, 64, false, true, false,
        matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<mm_desc, execution_simdgroups<8>> op;
    tensor<threadgroup half, dextents<int32_t, 2>, tensor_inline> tA(&s_mem.ab.a[0][0], dextents<int32_t, 2>(64, 64));
    tensor<threadgroup half, dextents<int32_t, 2>, tensor_inline> tB(&s_mem.ab.b[0][0], dextents<int32_t, 2>(64, 128));
    tensor<threadgroup float, dextents<int32_t, 2>, tensor_inline> tC(&s_mem.c[0][0], dextents<int32_t, 2>(128, 64));

    auto cT = op.template get_destination_cooperative_tensor<decltype(tA), decltype(tB), float>();
    #pragma unroll
    for (uint16_t i = 0u; i < cT.get_capacity(); ++i) {
        if (cT.is_valid_element(i)) cT[i] = 0.0f;
    }

    for (uint32_t k0 = 0u; k0 < a.k_cols; k0 += BK) {
        for (uint32_t idx = tid; idx < (64u * BK) / 8u; idx += 256u) {
            const uint32_t mr = idx >> 3;
            const uint32_t kc = (idx & 7u) * 8u;
            const uint32_t gm = m0 + mr;
            uint4 av = uint4(0u);
            if (gm < a.m_tokens && (k0 + kc + 7u) < a.k_cols) {
                av = *reinterpret_cast<device const uint4*>(a16 + uint64_t(gm) * a.k_cols + k0 + kc);
            } else if (gm < a.m_tokens && (k0 + kc) < a.k_cols) {
                uint16_t tmp[8] = { 0, 0, 0, 0, 0, 0, 0, 0 };
                for (uint32_t kk = 0u; kk < 8u && (k0 + kc + kk) < a.k_cols; ++kk) {
                    tmp[kk] = a16[uint64_t(gm) * a.k_cols + k0 + kc + kk];
                }
                av = *reinterpret_cast<const thread uint4*>(tmp);
            }
            *reinterpret_cast<threadgroup uint4*>(&s_mem.ab.a[mr][kc]) = av;
        }

        const uint32_t nr = tid >> 1;
        const uint32_t kh = tid & 1u;
        const uint32_t gn = n0 + nr;
        const uint32_t kc_base = kh * 32u;
        const uint32_t k_abs = k0 + kc_base;
        mxfp8_dequant_32_to_tg(
            b_q4, b_q8, b_sc8, b_sc16,
            a.n_rows, a.k_cols, gs, groups, chunks, a.scale_mode, k_major, scale_2d32, n_sc_stride,
            gn, k_abs, &s_mem.ab.b[nr][kc_base]);

        threadgroup_barrier(mem_flags::mem_threadgroup);
        op.run(tA, tB, cT);
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    cT.store(tC);
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (uint32_t idx = tid; idx < 64u * 128u; idx += 256u) {
        const uint32_t mr = idx >> 7;
        const uint32_t nc = idx & 127u;
        const uint32_t gm = m0 + mr;
        const uint32_t gn = n0 + nc;
        if (gm < a.m_tokens && gn < a.n_rows) {
            const float val = s_mem.c[mr][nc];
            const uint64_t oidx = uint64_t(gm) * a.ldc + gn;
            if (a.out_f32 != 0u) reinterpret_cast<device float*>(a.c_va)[oidx] = val;
            else reinterpret_cast<device uint16_t*>(a.c_va)[oidx] = hix2_f2h_bits(val);
        }
    }
#else
    threadgroup Mxfp8SimdTile64x128 st;
    constexpr uint32_t BK = 16u;
    const uint32_t wave = tid >> 5;
    const uint32_t wm = wave >> 2;
    const uint32_t wn = wave & 3u;
    const bool split_half = ((gs & 15u) != 0u);

    for (uint32_t m_sub = 0u; m_sub < 64u; m_sub += 32u) {
        const uint32_t gm_base = m0 + m_sub;
        if (gm_base >= a.m_tokens) break;
        simdgroup_float8x8 acc0[2][4];
        for (int i = 0; i < 2; ++i)
            for (int j = 0; j < 4; ++j)
                acc0[i][j] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);

        for (uint32_t c = 0u; c < chunks; ++c) {
            const uint32_t k0 = c * BK;
            const uint32_t g0 = k0 / gs;
            const uint32_t g1 = (k0 + 8u) / gs;

            for (uint32_t idx = tid; idx < 32u * BK; idx += 256u) {
                const uint32_t mr = idx >> 4;
                const uint32_t kc = idx & 15u;
                const uint32_t gm = gm_base + mr;
                st.a[mr][kc] = (gm < a.m_tokens) ? as_type<half>(a16[uint64_t(gm) * a.k_cols + k0 + kc]) : half(0.0f);
            }

            if (tid < 128u) {
                const uint32_t gn = n0 + tid;
                if (gn < a.n_rows) {
                    const uint32_t gn_sc = scale_2d32 ? (gn >> 5) : gn;
                    const uint64_t sidx0 = k_major ? (uint64_t(g0) * n_sc_stride + gn_sc) : (uint64_t(gn_sc) * groups + g0);
                    const uint32_t sraw0 = (a.scale_mode == HIX2_MXFP_SCALE_F16_GRP) ? uint32_t(b_sc16[sidx0]) : uint32_t(b_sc8[sidx0]);
                    const float sc0 = mxfp_scale_to_f32(a.scale_mode, sraw0);
                    float sc1 = sc0;
                    if (split_half) {
                        const uint64_t sidx1 = k_major ? (uint64_t(g1) * n_sc_stride + gn_sc) : (uint64_t(gn_sc) * groups + g1);
                        const uint32_t sraw1 = (a.scale_mode == HIX2_MXFP_SCALE_F16_GRP) ? uint32_t(b_sc16[sidx1]) : uint32_t(b_sc8[sidx1]);
                        sc1 = mxfp_scale_to_f32(a.scale_mode, sraw1);
                    }
                    uint32_t bwords[4];
                    if (k_major) {
                        for (int w = 0; w < 4; ++w) {
                            const uint64_t kb = k0 + uint32_t(w) * 4u;
                            bwords[w] = uint32_t(b_q8[(kb + 0u) * a.n_rows + gn]) |
                                        (uint32_t(b_q8[(kb + 1u) * a.n_rows + gn]) << 8) |
                                        (uint32_t(b_q8[(kb + 2u) * a.n_rows + gn]) << 16) |
                                        (uint32_t(b_q8[(kb + 3u) * a.n_rows + gn]) << 24);
                        }
                    } else {
                        const uint4 bw = b_q4[uint64_t(gn) * chunks + c];
                        bwords[0] = bw.x; bwords[1] = bw.y; bwords[2] = bw.z; bwords[3] = bw.w;
                    }
                    for (int w = 0; w < 4; ++w) {
                        const float sc = (w < 2) ? sc0 : sc1;
                        const uint32_t pk = bwords[w];
                        for (int byte_i = 0; byte_i < 4; ++byte_i) {
                            const uint8_t qb = static_cast<uint8_t>((pk >> (byte_i * 8)) & 0xFFu);
                            st.b[tid][w * 4 + byte_i] = half(mxfp_e4m3_to_f32(qb) * sc);
                        }
                    }
                } else {
                    for (uint32_t k = 0u; k < BK; ++k) st.b[tid][k] = half(0.0f);
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);

            for (int i = 0; i < 2; ++i) {
                const uint32_t mr = wm * 16u + uint32_t(i) * 8u;
                simdgroup_half8x8 ma0, ma1;
                simdgroup_load(ma0, &st.a[mr][0], BK + 8u, ulong2(0, 0), false);
                simdgroup_load(ma1, &st.a[mr][8], BK + 8u, ulong2(0, 0), false);
                for (int j = 0; j < 4; ++j) {
                    const uint32_t nc = wn * 32u + uint32_t(j) * 8u;
                    simdgroup_half8x8 mb0, mb1;
                    simdgroup_load(mb0, &st.b[nc][0], BK + 8u, ulong2(0, 0), true);
                    simdgroup_load(mb1, &st.b[nc][8], BK + 8u, ulong2(0, 0), true);
                    simdgroup_multiply_accumulate(acc0[i][j], ma0, mb0, acc0[i][j]);
                    simdgroup_multiply_accumulate(acc0[i][j], ma1, mb1, acc0[i][j]);
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }

        for (int i = 0; i < 2; ++i) {
            const uint32_t mr = wm * 16u + uint32_t(i) * 8u;
            for (int j = 0; j < 4; ++j) {
                const uint32_t nc = wn * 32u + uint32_t(j) * 8u;
                simdgroup_store(acc0[i][j], &st.tmp[wave][0][0], 8u);
                simdgroup_barrier(mem_flags::mem_threadgroup);
                const uint32_t lane = tid & 31u;
                for (uint32_t e = lane; e < 64u; e += 32u) {
                    st.c[mr + (e >> 3)][nc + (e & 7u)] = st.tmp[wave][e >> 3][e & 7u];
                }
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        for (uint32_t idx = tid; idx < 32u * 128u; idx += 256u) {
            const uint32_t mr = idx >> 7;
            const uint32_t nc = idx & 127u;
            const uint32_t gm = gm_base + mr;
            const uint32_t gn = n0 + nc;
            if (gm < a.m_tokens && gn < a.n_rows) {
                const float val = st.c[mr][nc];
                const uint64_t oidx = uint64_t(gm) * a.ldc + gn;
                if (a.out_f32 != 0u) reinterpret_cast<device float*>(a.c_va)[oidx] = val;
                else reinterpret_cast<device uint16_t*>(a.c_va)[oidx] = hix2_f2h_bits(val);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
#endif
}

// ---------------------------------------------------------------------------
// 4. MXFP4 Grouped MoE GEMV (BLOCK_SIZE_M=4) & GEMM (BM=32, BN=64)
// ---------------------------------------------------------------------------
static inline void mxfp_atomic_add_f32_metal(device float* addr, float val) {
    device atomic_uint* uaddr = reinterpret_cast<device atomic_uint*>(addr);
    uint32_t expected = atomic_load_explicit(uaddr, memory_order_relaxed);
    while (true) {
        const uint32_t desired = as_type<uint32_t>(as_type<float>(expected) + val);
        if (atomic_compare_exchange_weak_explicit(
                uaddr, &expected, desired, memory_order_relaxed, memory_order_relaxed)) {
            break;
        }
    }
}

static inline void mxfp_store_moe_out_metal(
    uint64_t out_va,
    int32_t tok_row,
    int32_t tok_id,
    uint32_t N,
    uint32_t col,
    float val,
    uint32_t out_f32,
    uint32_t output_topk) {
    if (output_topk != 0u) {
        if (out_f32 != 0u) {
            mxfp_atomic_add_f32_metal(reinterpret_cast<device float*>(out_va) + uint64_t(tok_row) * N + col, val);
        }
        return;
    }
    const uint64_t idx = uint64_t(tok_id) * N + col;
    if (out_f32 != 0u) reinterpret_cast<device float*>(out_va)[idx] = val;
    else reinterpret_cast<device uint16_t*>(out_va)[idx] = hix2_f2h_bits(val);
}

template <bool IS_W4A8>
static inline void mxfp4_moe_gemv_impl(
    constant Hix2Mxfp4MoeArgs& a,
    uint3 gid,
    uint3 lid) {
    const uint32_t wave = lid.x >> 5;
    const uint32_t lane = lid.x & 31u;
    const uint32_t token_block = gid.y;
    const uint32_t n = gid.x * 2u + wave;

    const int32_t num_pad = *reinterpret_cast<device const int32_t*>(a.num_tokens_post_padded_va);
    if (int32_t(token_block * 4u) >= num_pad) return;
    const int32_t eid = reinterpret_cast<device const int32_t*>(a.expert_ids_va)[token_block];
    if (eid < 0 || n >= a.size_n) return;
    if (a.output_topk != 0u && a.out_f32 == 0u) return;

    const uint32_t K = a.size_k;
    const uint32_t groups = K >> 5;

    device const uint4* b_q4 = reinterpret_cast<device const uint4*>(a.b_q_va) +
        uint64_t(eid) * (uint64_t(a.expert_weight_stride) >> 2) + uint64_t(n) * groups;
    device const uint8_t* s_row = reinterpret_cast<device const uint8_t*>(a.b_scale_va) +
        uint64_t(eid) * a.expert_scales_stride + uint64_t(n) * groups;
    device const int32_t* sorted_ids = reinterpret_cast<device const int32_t*>(a.sorted_token_ids_va);
    device const uint16_t* a_f16 = reinterpret_cast<device const uint16_t*>(a.a_va);
    device const int8_t* a_i8 = reinterpret_cast<device const int8_t*>(a.a_va);
    device const float* a_sc = reinterpret_cast<device const float*>(a.a_scale_va);

    int32_t tok_ids[4];
    int32_t tok_rows[4];
    for (int m = 0; m < 4; ++m) {
        tok_ids[m] = sorted_ids[token_block * 4u + uint32_t(m)];
        tok_rows[m] = tok_ids[m] / int32_t(a.top_k);
    }

    float acc[4] = { 0.0f, 0.0f, 0.0f, 0.0f };
    for (uint32_t g = lane; g < groups; g += 32u) {
        const uint4 bw = b_q4[g];
        const float w_scale = mxfp_ue8m0_to_f32(s_row[g]);
        if (IS_W4A8) {
            const uint32_t bwords[4] = { bw.x, bw.y, bw.z, bw.w };
            int32_t wv_i[32];
            for (int wi = 0; wi < 4; ++wi) {
                const uint32_t pk = bwords[wi];
                for (int bi = 0; bi < 4; ++bi) {
                    const uint8_t b = static_cast<uint8_t>((pk >> (bi * 8)) & 0xFFu);
                    wv_i[wi * 8 + bi * 2 + 0] = mxfp_e2m1_to_i8x2(b & 0x0Fu);
                    wv_i[wi * 8 + bi * 2 + 1] = mxfp_e2m1_to_i8x2(b >> 4);
                }
            }
            for (int m = 0; m < 4; ++m) {
                if (tok_rows[m] >= 0 && uint32_t(tok_rows[m]) < a.size_m) {
                    device const int8_t* ar = a_i8 + uint64_t(tok_rows[m]) * K + uint64_t(g) * 32u;
                    int32_t isum = 0;
                    for (int ki = 0; ki < 32; ++ki) isum += wv_i[ki] * int32_t(ar[ki]);
                    const float xs = a_sc[uint64_t(tok_rows[m]) * groups + g] * 0.5f;
                    acc[m] = fma(float(isum) * xs, w_scale, acc[m]);
                }
            }
        } else {
            uint32_t wh[16];
            mxfp4_u32_to_h2x4(bw.x, &wh[0]);
            mxfp4_u32_to_h2x4(bw.y, &wh[4]);
            mxfp4_u32_to_h2x4(bw.z, &wh[8]);
            mxfp4_u32_to_h2x4(bw.w, &wh[12]);
            for (int m = 0; m < 4; ++m) {
                if (tok_rows[m] >= 0 && uint32_t(tok_rows[m]) < a.size_m) {
                    device const uint4* a_u4 = reinterpret_cast<device const uint4*>(
                        a_f16 + uint64_t(tok_rows[m]) * K + uint64_t(g) * 32u);
                    float gdot = 0.0f;
                    for (int wi = 0; wi < 4; ++wi) {
                        const uint4 av = a_u4[wi];
                        gdot = hix2_dot2_u32(wh[wi * 4 + 0], av.x, gdot);
                        gdot = hix2_dot2_u32(wh[wi * 4 + 1], av.y, gdot);
                        gdot = hix2_dot2_u32(wh[wi * 4 + 2], av.z, gdot);
                        gdot = hix2_dot2_u32(wh[wi * 4 + 3], av.w, gdot);
                    }
                    acc[m] = fma(gdot, w_scale, acc[m]);
                }
            }
        }
    }

    device const float* topk_w = reinterpret_cast<device const float*>(a.topk_weights_va);
    for (int m = 0; m < 4; ++m) {
        float sum = simd_sum(acc[m]);
        if (lane == 0u && tok_rows[m] >= 0 && uint32_t(tok_rows[m]) < a.size_m) {
            if (a.mul_topk_weight != 0u && topk_w != nullptr) sum *= topk_w[tok_ids[m]];
            mxfp_store_moe_out_metal(a.c_va, tok_rows[m], tok_ids[m], a.size_n, n, sum, a.out_f32, a.output_topk);
        }
    }
}

// Grid: (ceil(size_n / 2), num_token_blocks, 1), Block: (64, 1, 1)
kernel void hix2_mxfp4_moe_gemv_f16(
    constant Hix2Mxfp4MoeArgs& a [[buffer(0)]],
    uint3 gid [[threadgroup_position_in_grid]],
    uint3 lid [[thread_position_in_threadgroup]]) {
    mxfp4_moe_gemv_impl<false>(a, gid, lid);
}

kernel void hix2_mxfp4_moe_w4a8_gemv(
    constant Hix2Mxfp4MoeArgs& a [[buffer(0)]],
    uint3 gid [[threadgroup_position_in_grid]],
    uint3 lid [[thread_position_in_threadgroup]]) {
    mxfp4_moe_gemv_impl<true>(a, gid, lid);
}

// Grid: (ceil(size_n / 64), num_token_blocks, 1), Block: (128, 1, 1)
kernel void hix2_mxfp4_moe_gemm_f16(
    constant Hix2Mxfp4MoeArgs& a [[buffer(0)]],
    uint3 gid [[threadgroup_position_in_grid]],
    uint3 lid [[thread_position_in_threadgroup]]) {
    constexpr uint32_t BM = 32u;
    constexpr uint32_t BN = 64u;
    constexpr uint32_t BK = 32u;

    const uint32_t tid = lid.x;
    const uint32_t token_block = gid.y;
    const uint32_t n0 = gid.x * BN;

    const int32_t num_pad = *reinterpret_cast<device const int32_t*>(a.num_tokens_post_padded_va);
    if (int32_t(token_block * BM) >= num_pad) return;
    const int32_t eid = reinterpret_cast<device const int32_t*>(a.expert_ids_va)[token_block];
    if (eid < 0 || n0 >= a.size_n) return;
    if (a.output_topk != 0u && a.out_f32 == 0u) return;

    const uint32_t K = a.size_k;
    const uint32_t groups = K >> 5;

    threadgroup int32_t s_tok_ids[BM];
    threadgroup int32_t s_tok_rows[BM];
    device const int32_t* sorted_ids = reinterpret_cast<device const int32_t*>(a.sorted_token_ids_va);
    if (tid < BM) {
        const int32_t id = sorted_ids[token_block * BM + tid];
        s_tok_ids[tid] = id;
        s_tok_rows[tid] = id / int32_t(a.top_k);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    device const uint16_t* a16 = reinterpret_cast<device const uint16_t*>(a.a_va);
    device const uint2* b_q2 = reinterpret_cast<device const uint2*>(
        reinterpret_cast<device const uint4*>(a.b_q_va) + uint64_t(eid) * (uint64_t(a.expert_weight_stride) >> 2));
    device const uint8_t* b_sc = reinterpret_cast<device const uint8_t*>(a.b_scale_va) +
        uint64_t(eid) * a.expert_scales_stride;

#if HIX2_MXFP_HAS_NAX
    threadgroup union {
        struct {
            half a[BM][BK];
            half b[BN][BK];
        } ab;
        float c[BM][BN];
    } s_mem;

    constexpr auto mm_desc = matmul2d_descriptor(
        int(BM), int(BN), int(BK), false, true, false,
        matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<mm_desc, execution_simdgroups<4>> op;
    tensor<threadgroup half, dextents<int32_t, 2>, tensor_inline> tA(&s_mem.ab.a[0][0], dextents<int32_t, 2>(int(BK), int(BM)));
    tensor<threadgroup half, dextents<int32_t, 2>, tensor_inline> tB(&s_mem.ab.b[0][0], dextents<int32_t, 2>(int(BK), int(BN)));
    tensor<threadgroup float, dextents<int32_t, 2>, tensor_inline> tC(&s_mem.c[0][0], dextents<int32_t, 2>(int(BN), int(BM)));

    auto cT = op.get_destination_cooperative_tensor<decltype(tA), decltype(tB), float>();
    #pragma unroll
    for (uint16_t i = 0u; i < cT.get_capacity(); ++i) {
        if (cT.is_valid_element(i)) cT[i] = 0.0f;
    }

    for (uint32_t g = 0u; g < groups; ++g) {
        const uint32_t k0 = g * BK;
        for (uint32_t idx = tid; idx < (BM * BK) / 8u; idx += 128u) {
            const uint32_t mr = idx >> 2;
            const uint32_t kc = (idx & 3u) * 8u;
            const int32_t tr = s_tok_rows[mr];
            uint4 av = uint4(0u);
            if (tr >= 0 && uint32_t(tr) < a.size_m) {
                av = *reinterpret_cast<device const uint4*>(a16 + uint64_t(tr) * K + k0 + kc);
            }
            *reinterpret_cast<threadgroup uint4*>(&s_mem.ab.a[mr][kc]) = av;
        }
        const uint32_t nr = tid >> 1;
        const uint32_t kh = tid & 1u;
        const uint32_t gn = n0 + nr;
        if (gn < a.size_n) {
            const float ws = mxfp_ue8m0_to_f32(b_sc[uint64_t(gn) * groups + g]);
            const uint2 bv = b_q2[(uint64_t(gn) * groups + g) * 2ull + kh];
            uint32_t wh0[4], wh1[4];
            mxfp4_u32_to_h2x4(bv.x, wh0);
            mxfp4_u32_to_h2x4(bv.y, wh1);
            const float2 ws2 = float2(ws, ws);
            for (int i = 0; i < 4; ++i) {
                *reinterpret_cast<threadgroup half2*>(&s_mem.ab.b[nr][kh * 16u + i * 2]) =
                    half2(float2(as_type<half2>(wh0[i])) * ws2);
                *reinterpret_cast<threadgroup half2*>(&s_mem.ab.b[nr][kh * 16u + 8u + i * 2]) =
                    half2(float2(as_type<half2>(wh1[i])) * ws2);
            }
        } else {
            for (uint32_t k = 0u; k < 16u; k += 2u) {
                *reinterpret_cast<threadgroup half2*>(&s_mem.ab.b[nr][kh * 16u + k]) = half2(0.0f);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        op.run(tA, tB, cT);
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    cT.store(tC);
    threadgroup_barrier(mem_flags::mem_threadgroup);

    device const float* topk_w = reinterpret_cast<device const float*>(a.topk_weights_va);
    for (uint32_t idx = tid; idx < BM * BN; idx += 128u) {
        const uint32_t mr = idx >> 6;
        const uint32_t nc = idx & 63u;
        const int32_t tr = s_tok_rows[mr];
        const int32_t id = s_tok_ids[mr];
        const uint32_t gn = n0 + nc;
        if (tr >= 0 && uint32_t(tr) < a.size_m && gn < a.size_n) {
            float val = s_mem.c[mr][nc];
            if (a.mul_topk_weight != 0u && topk_w != nullptr) val *= topk_w[id];
            mxfp_store_moe_out_metal(a.c_va, tr, id, a.size_n, gn, val, a.out_f32, a.output_topk);
        }
    }
#else
    const uint32_t wave = tid >> 5;
    const uint32_t wm = wave >> 1;
    const uint32_t wn = wave & 1u;

    threadgroup half s_a[BM][BK + 8u];
    threadgroup half s_b[BN][BK + 8u];
    threadgroup float s_c[BM][BN + 4u];
    threadgroup float s_tmp[4][8][8];

    simdgroup_float8x8 acc[2][4];
    for (int i = 0; i < 2; ++i)
        for (int j = 0; j < 4; ++j)
            acc[i][j] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);

    device const uint4* b_q4 = reinterpret_cast<device const uint4*>(b_q2);
    for (uint32_t g = 0u; g < groups; ++g) {
        const uint32_t k0 = g * BK;
        for (uint32_t idx = tid; idx < BM * BK; idx += 128u) {
            const uint32_t mr = idx >> 5;
            const uint32_t kc = idx & 31u;
            const int32_t tr = s_tok_rows[mr];
            s_a[mr][kc] = (tr >= 0 && uint32_t(tr) < a.size_m)
                ? as_type<half>(a16[uint64_t(tr) * K + k0 + kc]) : half(0.0f);
        }
        if (tid < BN) {
            const uint32_t gn = n0 + tid;
            if (gn < a.size_n) {
                const uint4 bw = b_q4[uint64_t(gn) * groups + g];
                const float ws = mxfp_ue8m0_to_f32(b_sc[uint64_t(gn) * groups + g]);
                const uint32_t bwords[4] = { bw.x, bw.y, bw.z, bw.w };
                for (int wi = 0; wi < 4; ++wi) {
                    const uint32_t pk = bwords[wi];
                    for (int bi = 0; bi < 4; ++bi) {
                        const uint8_t b = static_cast<uint8_t>((pk >> (bi * 8)) & 0xFFu);
                        s_b[tid][wi * 8 + bi * 2 + 0] = half(mxfp_e2m1_to_f32(b & 0x0Fu) * ws);
                        s_b[tid][wi * 8 + bi * 2 + 1] = half(mxfp_e2m1_to_f32(b >> 4) * ws);
                    }
                }
            } else {
                for (uint32_t k = 0u; k < BK; ++k) s_b[tid][k] = half(0.0f);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        for (int i = 0; i < 2; ++i) {
            const uint32_t mr = wm * 16u + uint32_t(i) * 8u;
            for (int j = 0; j < 4; ++j) {
                const uint32_t nc = wn * 32u + uint32_t(j) * 8u;
                for (uint32_t kk = 0u; kk < BK; kk += 8u) {
                    simdgroup_half8x8 ma, mb;
                    simdgroup_load(ma, &s_a[mr][kk], BK + 8u, ulong2(0, 0), false);
                    simdgroup_load(mb, &s_b[nc][kk], BK + 8u, ulong2(0, 0), true);
                    simdgroup_multiply_accumulate(acc[i][j], ma, mb, acc[i][j]);
                }
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    for (int i = 0; i < 2; ++i) {
        const uint32_t mr = wm * 16u + uint32_t(i) * 8u;
        for (int j = 0; j < 4; ++j) {
            const uint32_t nc = wn * 32u + uint32_t(j) * 8u;
            simdgroup_store(acc[i][j], &s_tmp[wave][0][0], 8u);
            simdgroup_barrier(mem_flags::mem_threadgroup);
            const uint32_t lane = tid & 31u;
            for (uint32_t e = lane; e < 64u; e += 32u) {
                s_c[mr + (e >> 3)][nc + (e & 7u)] = s_tmp[wave][e >> 3][e & 7u];
            }
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    device const float* topk_w = reinterpret_cast<device const float*>(a.topk_weights_va);
    for (uint32_t idx = tid; idx < BM * BN; idx += 128u) {
        const uint32_t mr = idx >> 6;
        const uint32_t nc = idx & 63u;
        const int32_t tr = s_tok_rows[mr];
        const int32_t id = s_tok_ids[mr];
        const uint32_t gn = n0 + nc;
        if (tr >= 0 && uint32_t(tr) < a.size_m && gn < a.size_n) {
            float val = s_c[mr][nc];
            if (a.mul_topk_weight != 0u && topk_w != nullptr) val *= topk_w[id];
            mxfp_store_moe_out_metal(a.c_va, tr, id, a.size_n, gn, val, a.out_f32, a.output_topk);
        }
    }
#endif
}

// ---------------------------------------------------------------------------
// 5. MXFP8 Grouped MoE GEMV (W8A16 & W8A8) & GEMM (BM=32, BN=64)
// ---------------------------------------------------------------------------
template <bool IS_W8A8>
static inline void mxfp8_moe_gemv_impl(
    constant Hix2Mxfp8MoeArgs& a,
    uint3 gid,
    uint3 lid) {
    const uint32_t wave = lid.x >> 5;
    const uint32_t lane = lid.x & 31u;
    const uint32_t token_block = gid.y;
    const uint32_t n = gid.x * 2u + wave;

    const int32_t num_pad = *reinterpret_cast<device const int32_t*>(a.num_tokens_post_padded_va);
    if (int32_t(token_block * 4u) >= num_pad) return;
    const int32_t eid = reinterpret_cast<device const int32_t*>(a.expert_ids_va)[token_block];
    if (eid < 0 || n >= a.size_n) return;
    if (a.output_topk != 0u && a.out_f32 == 0u) return;

    const uint32_t K = a.size_k;
    const uint32_t gs = (a.group_size > 0u) ? a.group_size : K;
    const uint32_t groups = (K + gs - 1u) / gs;
    const uint32_t chunks = K >> 4;

    device const uint4* b_q4 = reinterpret_cast<device const uint4*>(
        reinterpret_cast<device const uint8_t*>(a.b_q_va) + uint64_t(eid) * a.expert_weight_stride) +
        uint64_t(n) * chunks;
    device const uint8_t* s_row8 = reinterpret_cast<device const uint8_t*>(a.b_scale_va) +
        uint64_t(eid) * a.expert_scales_stride + uint64_t(n) * groups;
    device const uint16_t* s_row16 = reinterpret_cast<device const uint16_t*>(a.b_scale_va) +
        uint64_t(eid) * a.expert_scales_stride + uint64_t(n) * groups;
    device const int32_t* sorted_ids = reinterpret_cast<device const int32_t*>(a.sorted_token_ids_va);
    device const uint4* a_u4 = reinterpret_cast<device const uint4*>(a.a_va);
    device const uint8_t* a_sc8 = reinterpret_cast<device const uint8_t*>(a.a_scale_va);
    device const uint16_t* a_sc16 = reinterpret_cast<device const uint16_t*>(a.a_scale_va);

    int32_t tok_ids[4];
    int32_t tok_rows[4];
    for (int m = 0; m < 4; ++m) {
        tok_ids[m] = sorted_ids[token_block * 4u + uint32_t(m)];
        tok_rows[m] = tok_ids[m] / int32_t(a.top_k);
    }

    float acc[4] = { 0.0f, 0.0f, 0.0f, 0.0f };
    for (uint32_t c = lane; c < chunks; c += 32u) {
        const uint4 bw = b_q4[c];
        const uint32_t bwords[4] = { bw.x, bw.y, bw.z, bw.w };
        for (int p = 0; p < 2; ++p) {
            const uint32_t k_pos = (c << 4) + uint32_t(p) * 8u;
            const uint32_t g = k_pos / gs;
            const uint32_t ws_raw = (a.scale_mode == HIX2_MXFP_SCALE_F16_GRP) ? uint32_t(s_row16[g]) : uint32_t(s_row8[g]);
            const float w_scale = mxfp_scale_w8a16_f32(a.scale_mode, ws_raw);
            uint32_t bh[4];
            mxfp8_e4m3x4_to_raw_h2(bwords[p * 2 + 0], bh[0], bh[1]);
            mxfp8_e4m3x4_to_raw_h2(bwords[p * 2 + 1], bh[2], bh[3]);

            for (int m = 0; m < 4; ++m) {
                const int32_t tr = tok_rows[m];
                if (tr >= 0 && uint32_t(tr) < a.size_m) {
                    if (IS_W8A8) {
                        const uint64_t a_off = (uint64_t(tr) * chunks + c) * 2ull + uint64_t(p);
                        const uint2 av = reinterpret_cast<device const uint2*>(a_u4)[a_off];
                        uint32_t ah[4];
                        mxfp8_e4m3x4_to_raw_h2(av.x, ah[0], ah[1]);
                        mxfp8_e4m3x4_to_raw_h2(av.y, ah[2], ah[3]);
                        const uint32_t ag = (a.a_scale_k_groups > 0u) ? (k_pos / (K / a.a_scale_k_groups)) : 0u;
                        const uint64_t as_idx = (a.a_scale_k_groups > 0u)
                            ? (uint64_t(tr) * a.a_scale_k_groups + ag)
                            : uint64_t(tr);
                        const uint32_t as_raw = (a.scale_mode == HIX2_MXFP_SCALE_F16_GRP) ? uint32_t(a_sc16[as_idx]) : uint32_t(a_sc8[as_idx]);
                        const float a_scale = mxfp_scale_w8a16_f32(a.scale_mode, as_raw);
                        float cdot = 0.0f;
                        cdot = hix2_dot2_u32(bh[0], ah[0], cdot);
                        cdot = hix2_dot2_u32(bh[1], ah[1], cdot);
                        cdot = hix2_dot2_u32(bh[2], ah[2], cdot);
                        cdot = hix2_dot2_u32(bh[3], ah[3], cdot);
                        acc[m] = fma(cdot, w_scale * a_scale, acc[m]);
                    } else {
                        const uint64_t a_off = (uint64_t(tr) * chunks + c) * 2ull + uint64_t(p);
                        const uint4 av = a_u4[a_off];
                        float cdot = 0.0f;
                        cdot = hix2_dot2_u32(bh[0], av.x, cdot);
                        cdot = hix2_dot2_u32(bh[1], av.y, cdot);
                        cdot = hix2_dot2_u32(bh[2], av.z, cdot);
                        cdot = hix2_dot2_u32(bh[3], av.w, cdot);
                        acc[m] = fma(cdot, w_scale, acc[m]);
                    }
                }
            }
        }
    }

    device const float* topk_w = reinterpret_cast<device const float*>(a.topk_weights_va);
    for (int m = 0; m < 4; ++m) {
        float sum = simd_sum(acc[m]);
        if (lane == 0u && tok_rows[m] >= 0 && uint32_t(tok_rows[m]) < a.size_m) {
            if (a.mul_topk_weight != 0u && topk_w != nullptr) sum *= topk_w[tok_ids[m]];
            mxfp_store_moe_out_metal(a.c_va, tok_rows[m], tok_ids[m], a.size_n, n, sum, a.out_f32, a.output_topk);
        }
    }
}

kernel void hix2_mxfp8_moe_w8a16_gemv(
    constant Hix2Mxfp8MoeArgs& a [[buffer(0)]],
    uint3 gid [[threadgroup_position_in_grid]],
    uint3 lid [[thread_position_in_threadgroup]]) {
    mxfp8_moe_gemv_impl<false>(a, gid, lid);
}

kernel void hix2_mxfp8_moe_w8a8_gemv(
    constant Hix2Mxfp8MoeArgs& a [[buffer(0)]],
    uint3 gid [[threadgroup_position_in_grid]],
    uint3 lid [[thread_position_in_threadgroup]]) {
    mxfp8_moe_gemv_impl<true>(a, gid, lid);
}

// Grid: (ceil(size_n / 64), num_token_blocks, 1), Block: (128, 1, 1)
kernel void hix2_mxfp8_moe_w8a16_gemm(
    constant Hix2Mxfp8MoeArgs& a [[buffer(0)]],
    uint3 gid [[threadgroup_position_in_grid]],
    uint3 lid [[thread_position_in_threadgroup]]) {
    constexpr uint32_t BM = 32u;
    constexpr uint32_t BN = 64u;
    const uint32_t tid = lid.x;
    const uint32_t token_block = gid.y;
    const uint32_t n0 = gid.x * BN;

    const int32_t num_pad = *reinterpret_cast<device const int32_t*>(a.num_tokens_post_padded_va);
    if (int32_t(token_block * BM) >= num_pad) return;
    const int32_t eid = reinterpret_cast<device const int32_t*>(a.expert_ids_va)[token_block];
    if (eid < 0 || n0 >= a.size_n) return;
    if (a.output_topk != 0u && a.out_f32 == 0u) return;

    const uint32_t K = a.size_k;
    const uint32_t gs = (a.group_size > 0u) ? a.group_size : K;
    const uint32_t groups = (K + gs - 1u) / gs;
    const uint32_t chunks = K >> 4;

    threadgroup int32_t s_tok_ids[BM];
    threadgroup int32_t s_tok_rows[BM];
    device const int32_t* sorted_ids = reinterpret_cast<device const int32_t*>(a.sorted_token_ids_va);
    if (tid < BM) {
        const int32_t id = sorted_ids[token_block * BM + tid];
        s_tok_ids[tid] = id;
        s_tok_rows[tid] = id / int32_t(a.top_k);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    device const uint16_t* a16 = reinterpret_cast<device const uint16_t*>(a.a_va);
    device const uint4* b_q4 = reinterpret_cast<device const uint4*>(
        reinterpret_cast<device const uint8_t*>(a.b_q_va) + uint64_t(eid) * a.expert_weight_stride);
    device const uint8_t* b_sc8 = reinterpret_cast<device const uint8_t*>(a.b_scale_va) +
        uint64_t(eid) * a.expert_scales_stride;
    device const uint16_t* b_sc16 = reinterpret_cast<device const uint16_t*>(a.b_scale_va) +
        uint64_t(eid) * a.expert_scales_stride;

#if HIX2_MXFP_HAS_NAX
    constexpr uint32_t BK = 32u;
    threadgroup union {
        struct {
            half a[BM][BK];
            half b[BN][BK];
        } ab;
        float c[BM][BN];
    } s_mem;

    constexpr auto mm_desc = matmul2d_descriptor(
        int(BM), int(BN), int(BK), false, true, false,
        matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<mm_desc, execution_simdgroups<4>> op;
    tensor<threadgroup half, dextents<int32_t, 2>, tensor_inline> tA(&s_mem.ab.a[0][0], dextents<int32_t, 2>(int(BK), int(BM)));
    tensor<threadgroup half, dextents<int32_t, 2>, tensor_inline> tB(&s_mem.ab.b[0][0], dextents<int32_t, 2>(int(BK), int(BN)));
    tensor<threadgroup float, dextents<int32_t, 2>, tensor_inline> tC(&s_mem.c[0][0], dextents<int32_t, 2>(int(BN), int(BM)));

    auto cT = op.get_destination_cooperative_tensor<decltype(tA), decltype(tB), float>();
    #pragma unroll
    for (uint16_t i = 0u; i < cT.get_capacity(); ++i) {
        if (cT.is_valid_element(i)) cT[i] = 0.0f;
    }

    for (uint32_t k0 = 0u; k0 < K; k0 += BK) {
        for (uint32_t idx = tid; idx < (BM * BK) / 8u; idx += 128u) {
            const uint32_t mr = idx >> 2;
            const uint32_t kc = (idx & 3u) * 8u;
            const int32_t tr = s_tok_rows[mr];
            uint4 av = uint4(0u);
            if (tr >= 0 && uint32_t(tr) < a.size_m && (k0 + kc) < K) {
                av = *reinterpret_cast<device const uint4*>(a16 + uint64_t(tr) * K + k0 + kc);
            }
            *reinterpret_cast<threadgroup uint4*>(&s_mem.ab.a[mr][kc]) = av;
        }
        const uint32_t nr = tid >> 1;
        const uint32_t kh = tid & 1u;
        const uint32_t gn = n0 + nr;
        const uint32_t kc_base = kh * 16u;
        const uint32_t k_abs = k0 + kc_base;
        if (gn < a.size_n && k_abs < K) {
            const uint32_t g0 = k_abs / gs;
            const uint32_t g1 = (k_abs + 8u) / gs;
            const uint64_t sidx0 = uint64_t(gn) * groups + g0;
            const uint32_t sraw0 = (a.scale_mode == HIX2_MXFP_SCALE_F16_GRP) ? uint32_t(b_sc16[sidx0]) : uint32_t(b_sc8[sidx0]);
            const float sc0 = mxfp_scale_w8a16_f32(a.scale_mode, sraw0);
            float sc1 = sc0;
            if (g1 != g0) {
                const uint64_t sidx1 = uint64_t(gn) * groups + g1;
                const uint32_t sraw1 = (a.scale_mode == HIX2_MXFP_SCALE_F16_GRP) ? uint32_t(b_sc16[sidx1]) : uint32_t(b_sc8[sidx1]);
                sc1 = mxfp_scale_w8a16_f32(a.scale_mode, sraw1);
            }
            const uint4 qv = b_q4[uint64_t(gn) * chunks + (k_abs >> 4)];
            const uint32_t bw[4] = { qv.x, qv.y, qv.z, qv.w };
            const float2 sv0 = float2(sc0, sc0);
            const float2 sv1 = float2(sc1, sc1);
            for (int w = 0; w < 4; ++w) {
                uint32_t h01, h23;
                mxfp8_e4m3x4_to_raw_h2(bw[w], h01, h23);
                const float2 sv = (w < 2) ? sv0 : sv1;
                *reinterpret_cast<threadgroup half2*>(&s_mem.ab.b[nr][kc_base + w * 4 + 0]) =
                    half2(float2(as_type<half2>(h01)) * sv);
                *reinterpret_cast<threadgroup half2*>(&s_mem.ab.b[nr][kc_base + w * 4 + 2]) =
                    half2(float2(as_type<half2>(h23)) * sv);
            }
        } else {
            for (uint32_t k = 0u; k < 16u; k += 2u) {
                *reinterpret_cast<threadgroup half2*>(&s_mem.ab.b[nr][kc_base + k]) = half2(0.0f);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        op.run(tA, tB, cT);
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    cT.store(tC);
    threadgroup_barrier(mem_flags::mem_threadgroup);

    device const float* topk_w = reinterpret_cast<device const float*>(a.topk_weights_va);
    for (uint32_t idx = tid; idx < BM * BN; idx += 128u) {
        const uint32_t mr = idx >> 6;
        const uint32_t nc = idx & 63u;
        const int32_t tr = s_tok_rows[mr];
        const int32_t id = s_tok_ids[mr];
        const uint32_t gn = n0 + nc;
        if (tr >= 0 && uint32_t(tr) < a.size_m && gn < a.size_n) {
            float val = s_mem.c[mr][nc];
            if (a.mul_topk_weight != 0u && topk_w != nullptr) val *= topk_w[id];
            mxfp_store_moe_out_metal(a.c_va, tr, id, a.size_n, gn, val, a.out_f32, a.output_topk);
        }
    }
#else
    constexpr uint32_t BK = 16u;
    const uint32_t wave = tid >> 5;
    const uint32_t wm = wave >> 1;
    const uint32_t wn = wave & 1u;
    const bool split_half = ((gs & 15u) != 0u);

    threadgroup half s_a[BM][BK + 8u];
    threadgroup half s_b[BN][BK + 8u];
    threadgroup float s_c[BM][BN + 4u];
    threadgroup float s_tmp[4][8][8];

    simdgroup_float8x8 acc[2][4];
    for (int i = 0; i < 2; ++i)
        for (int j = 0; j < 4; ++j)
            acc[i][j] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);

    for (uint32_t c = 0u; c < chunks; ++c) {
        const uint32_t k0 = c * BK;
        const uint32_t g0 = k0 / gs;
        const uint32_t g1 = (k0 + 8u) / gs;
        for (uint32_t idx = tid; idx < BM * BK; idx += 128u) {
            const uint32_t mr = idx >> 4;
            const uint32_t kc = idx & 15u;
            const int32_t tr = s_tok_rows[mr];
            s_a[mr][kc] = (tr >= 0 && uint32_t(tr) < a.size_m)
                ? as_type<half>(a16[uint64_t(tr) * K + k0 + kc]) : half(0.0f);
        }
        if (tid < BN) {
            const uint32_t gn = n0 + tid;
            if (gn < a.size_n) {
                const uint64_t sidx0 = uint64_t(gn) * groups + g0;
                const uint32_t sraw0 = (a.scale_mode == HIX2_MXFP_SCALE_F16_GRP) ? uint32_t(b_sc16[sidx0]) : uint32_t(b_sc8[sidx0]);
                const float sc0 = mxfp_scale_to_f32(a.scale_mode, sraw0);
                float sc1 = sc0;
                if (split_half) {
                    const uint64_t sidx1 = uint64_t(gn) * groups + g1;
                    const uint32_t sraw1 = (a.scale_mode == HIX2_MXFP_SCALE_F16_GRP) ? uint32_t(b_sc16[sidx1]) : uint32_t(b_sc8[sidx1]);
                    sc1 = mxfp_scale_to_f32(a.scale_mode, sraw1);
                }
                const uint4 bw = b_q4[uint64_t(gn) * chunks + c];
                const uint32_t bwords[4] = { bw.x, bw.y, bw.z, bw.w };
                for (int w = 0; w < 4; ++w) {
                    const float sc = (w < 2) ? sc0 : sc1;
                    const uint32_t pk = bwords[w];
                    for (int bi = 0; bi < 4; ++bi) {
                        const uint8_t b = static_cast<uint8_t>((pk >> (bi * 8)) & 0xFFu);
                        s_b[tid][w * 4 + bi] = half(mxfp_e4m3_to_f32(b) * sc);
                    }
                }
            } else {
                for (uint32_t k = 0u; k < BK; ++k) s_b[tid][k] = half(0.0f);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        for (int i = 0; i < 2; ++i) {
            const uint32_t mr = wm * 16u + uint32_t(i) * 8u;
            for (int j = 0; j < 4; ++j) {
                const uint32_t nc = wn * 32u + uint32_t(j) * 8u;
                for (uint32_t kk = 0u; kk < BK; kk += 8u) {
                    simdgroup_half8x8 ma, mb;
                    simdgroup_load(ma, &s_a[mr][kk], BK + 8u, ulong2(0, 0), false);
                    simdgroup_load(mb, &s_b[nc][kk], BK + 8u, ulong2(0, 0), true);
                    simdgroup_multiply_accumulate(acc[i][j], ma, mb, acc[i][j]);
                }
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    for (int i = 0; i < 2; ++i) {
        const uint32_t mr = wm * 16u + uint32_t(i) * 8u;
        for (int j = 0; j < 4; ++j) {
            const uint32_t nc = wn * 32u + uint32_t(j) * 8u;
            simdgroup_store(acc[i][j], &s_tmp[wave][0][0], 8u);
            simdgroup_barrier(mem_flags::mem_threadgroup);
            const uint32_t lane = tid & 31u;
            for (uint32_t e = lane; e < 64u; e += 32u) {
                s_c[mr + (e >> 3)][nc + (e & 7u)] = s_tmp[wave][e >> 3][e & 7u];
            }
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    device const float* topk_w = reinterpret_cast<device const float*>(a.topk_weights_va);
    for (uint32_t idx = tid; idx < BM * BN; idx += 128u) {
        const uint32_t mr = idx >> 6;
        const uint32_t nc = idx & 63u;
        const int32_t tr = s_tok_rows[mr];
        const int32_t id = s_tok_ids[mr];
        const uint32_t gn = n0 + nc;
        if (tr >= 0 && uint32_t(tr) < a.size_m && gn < a.size_n) {
            float val = s_c[mr][nc];
            if (a.mul_topk_weight != 0u && topk_w != nullptr) val *= topk_w[id];
            mxfp_store_moe_out_metal(a.c_va, tr, id, a.size_n, gn, val, a.out_f32, a.output_topk);
        }
    }
#endif
}

// ---------------------------------------------------------------------------
// Wave 5C: Batched m=2..8 MXFP4 / MXFP8 GEMV & Contiguous 8-Group wo_a GEMV
// ---------------------------------------------------------------------------

// Reads MXFP8 weights ONCE across m_tokens <= 8. Grid: (ceil(n_rows/4), 1, 1), Block: (128, 1, 1).
static inline void mxfp8_w8a16_gemv_m8_row(
    constant Hix2Mxfp8GemmArgs& a,
    uint32_t lane,
    uint32_t n) {
    const uint32_t m_lim = min(a.m_tokens, 8u);
    if (n >= a.n_rows || m_lim == 0u) return;

    const uint32_t K = a.k_cols;
    const uint32_t gs = a.group_size;
    const uint32_t groups = K / gs;
    const bool k_major = (a.layout_flags & HIX2_MXFP_LAYOUT_N_MAJOR) == 0u;
    const bool scale_2d32 = (a.layout_flags & HIX2_MXFP_LAYOUT_SCALE_2D32) != 0u;
    const uint32_t n_sc = scale_2d32 ? (n >> 5) : n;
    const uint32_t n_sc_stride = scale_2d32 ? ((a.n_rows + 31u) >> 5) : a.n_rows;

    device const uint16_t* a16 = reinterpret_cast<device const uint16_t*>(a.a_va);
    device const uint8_t* b_q = reinterpret_cast<device const uint8_t*>(a.b_q_va);
    device const uint8_t* b_sc8 = reinterpret_cast<device const uint8_t*>(a.b_scale_va);
    device const uint16_t* b_sc16 = reinterpret_cast<device const uint16_t*>(a.b_scale_va);

    float acc[8] = { 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f };
    const bool fast_nm32 = !k_major && (gs == 32u) && ((K & 31u) == 0u) &&
        ((reinterpret_cast<uint64_t>(a.b_q_va) & 15ull) == 0ull) &&
        ((reinterpret_cast<uint64_t>(a.a_va) & 15ull) == 0ull);
    const bool fast_nm = !k_major && ((K & 15u) == 0u) && ((gs & 15u) == 0u) &&
        ((reinterpret_cast<uint64_t>(a.b_q_va) & 15ull) == 0ull) &&
        ((reinterpret_cast<uint64_t>(a.a_va) & 15ull) == 0ull);

    if (fast_nm32) {
        device const uint4* b_q4 = reinterpret_cast<device const uint4*>(b_q + uint64_t(n) * K);
        for (uint32_t g = lane; g < groups; g += 32u) {
            const uint4 bw0 = b_q4[g * 2u + 0u];
            const uint4 bw1 = b_q4[g * 2u + 1u];
            const uint64_t sidx = uint64_t(n_sc) * groups + g;
            const uint32_t sraw = (a.scale_mode == HIX2_MXFP_SCALE_F16_GRP) ? uint32_t(b_sc16[sidx]) : uint32_t(b_sc8[sidx]);
            const float w_scale = mxfp_scale_w8a16_f32(a.scale_mode, sraw);
            uint32_t bh0, bh1, bh2, bh3, bh4, bh5, bh6, bh7, bh8, bh9, bha, bhb, bhc, bhd, bhe, bhf;
            mxfp8_e4m3x4_to_raw_h2(bw0.x, bh0, bh1);
            mxfp8_e4m3x4_to_raw_h2(bw0.y, bh2, bh3);
            mxfp8_e4m3x4_to_raw_h2(bw0.z, bh4, bh5);
            mxfp8_e4m3x4_to_raw_h2(bw0.w, bh6, bh7);
            mxfp8_e4m3x4_to_raw_h2(bw1.x, bh8, bh9);
            mxfp8_e4m3x4_to_raw_h2(bw1.y, bha, bhb);
            mxfp8_e4m3x4_to_raw_h2(bw1.z, bhc, bhd);
            mxfp8_e4m3x4_to_raw_h2(bw1.w, bhe, bhf);
            const uint32_t k_off = g * 32u;
            for (uint32_t m = 0u; m < m_lim; ++m) {
                device const uint4* ar4 = reinterpret_cast<device const uint4*>(a16 + uint64_t(m) * K + k_off);
                const uint4 a0 = ar4[0];
                const uint4 a1 = ar4[1];
                const uint4 a2 = ar4[2];
                const uint4 a3 = ar4[3];
                float cdot = 0.0f;
                cdot = hix2_dot2_u32(bh0, a0.x, cdot);
                cdot = hix2_dot2_u32(bh1, a0.y, cdot);
                cdot = hix2_dot2_u32(bh2, a0.z, cdot);
                cdot = hix2_dot2_u32(bh3, a0.w, cdot);
                cdot = hix2_dot2_u32(bh4, a1.x, cdot);
                cdot = hix2_dot2_u32(bh5, a1.y, cdot);
                cdot = hix2_dot2_u32(bh6, a1.z, cdot);
                cdot = hix2_dot2_u32(bh7, a1.w, cdot);
                cdot = hix2_dot2_u32(bh8, a2.x, cdot);
                cdot = hix2_dot2_u32(bh9, a2.y, cdot);
                cdot = hix2_dot2_u32(bha, a2.z, cdot);
                cdot = hix2_dot2_u32(bhb, a2.w, cdot);
                cdot = hix2_dot2_u32(bhc, a3.x, cdot);
                cdot = hix2_dot2_u32(bhd, a3.y, cdot);
                cdot = hix2_dot2_u32(bhe, a3.z, cdot);
                cdot = hix2_dot2_u32(bhf, a3.w, cdot);
                acc[m] = fma(cdot, w_scale, acc[m]);
            }
        }
    } else if (fast_nm) {
        device const uint4* b_q4 = reinterpret_cast<device const uint4*>(b_q + uint64_t(n) * K);
        const uint32_t k_chunks = K >> 4;
        const uint32_t c_per_g = gs >> 4;
        for (uint32_t c = lane; c < k_chunks; c += 32u) {
            const uint4 bw = b_q4[c];
            const uint32_t g = c / c_per_g;
            const uint64_t sidx = uint64_t(n_sc) * groups + g;
            const uint32_t sraw = (a.scale_mode == HIX2_MXFP_SCALE_F16_GRP) ? uint32_t(b_sc16[sidx]) : uint32_t(b_sc8[sidx]);
            const float w_scale = mxfp_scale_w8a16_f32(a.scale_mode, sraw);
            uint32_t h01, h23, h45, h67, h89, hab, hcd, hef;
            mxfp8_e4m3x4_to_raw_h2(bw.x, h01, h23);
            mxfp8_e4m3x4_to_raw_h2(bw.y, h45, h67);
            mxfp8_e4m3x4_to_raw_h2(bw.z, h89, hab);
            mxfp8_e4m3x4_to_raw_h2(bw.w, hcd, hef);
            const uint32_t k_off = c * 16u;
            for (uint32_t m = 0u; m < m_lim; ++m) {
                device const uint16_t* ar = a16 + uint64_t(m) * K + k_off;
                const uint4 a0 = *reinterpret_cast<device const uint4*>(ar + 0u);
                const uint4 a1 = *reinterpret_cast<device const uint4*>(ar + 8u);
                float cdot = 0.0f;
                cdot = hix2_dot2_u32(h01, a0.x, cdot);
                cdot = hix2_dot2_u32(h23, a0.y, cdot);
                cdot = hix2_dot2_u32(h45, a0.z, cdot);
                cdot = hix2_dot2_u32(h67, a0.w, cdot);
                cdot = hix2_dot2_u32(h89, a1.x, cdot);
                cdot = hix2_dot2_u32(hab, a1.y, cdot);
                cdot = hix2_dot2_u32(hcd, a1.z, cdot);
                cdot = hix2_dot2_u32(hef, a1.w, cdot);
                acc[m] = fma(cdot, w_scale, acc[m]);
            }
        }
    } else {
        for (uint32_t k = lane; k < K; k += 32u) {
            const uint32_t g = k / gs;
            const uint64_t sidx = k_major ? (uint64_t(g) * n_sc_stride + n_sc) : (uint64_t(n_sc) * groups + g);
            const uint32_t sraw = (a.scale_mode == HIX2_MXFP_SCALE_F16_GRP) ? uint32_t(b_sc16[sidx]) : uint32_t(b_sc8[sidx]);
            const float w_scale = mxfp_scale_to_f32(a.scale_mode, sraw);
            const uint64_t qidx = k_major ? (uint64_t(k) * a.n_rows + n) : (uint64_t(n) * K + k);
            const float wv = mxfp_e4m3_to_f32(b_q[qidx]) * w_scale;
            for (uint32_t m = 0u; m < m_lim; ++m) {
                acc[m] = fma(hix2_h_bits2f(a16[uint64_t(m) * K + k]), wv, acc[m]);
            }
        }
    }

    for (uint32_t m = 0u; m < m_lim; ++m) {
        const float s = simd_sum(acc[m]);
        if (lane == 0u) {
            const uint64_t oidx = uint64_t(m) * a.ldc + n;
            if (a.out_f32 != 0u) reinterpret_cast<device float*>(a.c_va)[oidx] = s;
            else reinterpret_cast<device uint16_t*>(a.c_va)[oidx] = hix2_f2h_bits(s);
        }
    }
}

kernel void hix2_mxfp8_w8a16_gemv_m8(
    constant Hix2Mxfp8GemmArgs& a [[buffer(0)]],
    uint3 gid [[threadgroup_position_in_grid]],
    uint3 lid [[thread_position_in_threadgroup]]) {
    const uint32_t wave = lid.x >> 5;
    const uint32_t lane = lid.x & 31u;
    mxfp8_w8a16_gemv_m8_row(a, lane, gid.x * 4u + wave);
}

kernel void hix2_mxfp8_w8a16_gemv_m8_w1(
    constant Hix2Mxfp8GemmArgs& a [[buffer(0)]],
    uint3 gid [[threadgroup_position_in_grid]],
    uint3 lid [[thread_position_in_threadgroup]]) {
    mxfp8_w8a16_gemv_m8_row(a, lid.x & 31u, gid.x);
}

// 16-lane sub-warp m=2..8 GEMV (8 rows/TG, 2 rows/wave) for medium-K shapes (K=1280/2304).
// Grid: (ceil(n_rows/8), 1, 1), Block: (128, 1, 1)
kernel void hix2_mxfp8_w8a16_gemv_m8_16t(
    constant Hix2Mxfp8GemmArgs& a [[buffer(0)]],
    uint3 gid [[threadgroup_position_in_grid]],
    uint3 lid [[thread_position_in_threadgroup]]) {
    const uint32_t m_lim = min(a.m_tokens, 8u);
    const uint32_t sub = lid.x >> 4;
    const uint32_t k_lane = lid.x & 15u;
    const uint32_t n = gid.x * 8u + sub;
    if (n >= a.n_rows || m_lim == 0u) return;

    const uint32_t K = a.k_cols;
    const uint32_t gs = a.group_size;
    const uint32_t groups = K / gs;
    const bool k_major = (a.layout_flags & HIX2_MXFP_LAYOUT_N_MAJOR) == 0u;
    const bool scale_2d32 = (a.layout_flags & HIX2_MXFP_LAYOUT_SCALE_2D32) != 0u;
    const uint32_t n_sc = scale_2d32 ? (n >> 5) : n;
    const uint32_t n_sc_stride = scale_2d32 ? ((a.n_rows + 31u) >> 5) : a.n_rows;

    device const uint16_t* a16 = reinterpret_cast<device const uint16_t*>(a.a_va);
    device const uint8_t* b_q = reinterpret_cast<device const uint8_t*>(a.b_q_va);
    device const uint8_t* b_sc8 = reinterpret_cast<device const uint8_t*>(a.b_scale_va);
    device const uint16_t* b_sc16 = reinterpret_cast<device const uint16_t*>(a.b_scale_va);
    float acc[8] = { 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f };

    const bool fast_nm32 = !k_major && (gs == 32u) && ((K & 31u) == 0u) &&
        ((reinterpret_cast<uint64_t>(a.b_q_va) & 15ull) == 0ull) &&
        ((reinterpret_cast<uint64_t>(a.a_va) & 15ull) == 0ull);
    if (fast_nm32) {
        device const uint4* b_q4 = reinterpret_cast<device const uint4*>(b_q + uint64_t(n) * K);
        for (uint32_t g = k_lane; g < groups; g += 16u) {
            const uint4 bw0 = b_q4[g * 2u + 0u];
            const uint4 bw1 = b_q4[g * 2u + 1u];
            const uint64_t sidx = uint64_t(n_sc) * groups + g;
            const uint32_t sraw = (a.scale_mode == HIX2_MXFP_SCALE_F16_GRP) ? uint32_t(b_sc16[sidx]) : uint32_t(b_sc8[sidx]);
            const float w_scale = mxfp_scale_w8a16_f32(a.scale_mode, sraw);
            uint32_t bh0, bh1, bh2, bh3, bh4, bh5, bh6, bh7, bh8, bh9, bha, bhb, bhc, bhd, bhe, bhf;
            mxfp8_e4m3x4_to_raw_h2(bw0.x, bh0, bh1);
            mxfp8_e4m3x4_to_raw_h2(bw0.y, bh2, bh3);
            mxfp8_e4m3x4_to_raw_h2(bw0.z, bh4, bh5);
            mxfp8_e4m3x4_to_raw_h2(bw0.w, bh6, bh7);
            mxfp8_e4m3x4_to_raw_h2(bw1.x, bh8, bh9);
            mxfp8_e4m3x4_to_raw_h2(bw1.y, bha, bhb);
            mxfp8_e4m3x4_to_raw_h2(bw1.z, bhc, bhd);
            mxfp8_e4m3x4_to_raw_h2(bw1.w, bhe, bhf);
            const uint32_t k_off = g * 32u;
            for (uint32_t m = 0u; m < m_lim; ++m) {
                device const uint4* ar4 = reinterpret_cast<device const uint4*>(a16 + uint64_t(m) * K + k_off);
                const uint4 a0 = ar4[0], a1 = ar4[1], a2 = ar4[2], a3 = ar4[3];
                float cdot = 0.0f;
                cdot = hix2_dot2_u32(bh0, a0.x, cdot); cdot = hix2_dot2_u32(bh1, a0.y, cdot);
                cdot = hix2_dot2_u32(bh2, a0.z, cdot); cdot = hix2_dot2_u32(bh3, a0.w, cdot);
                cdot = hix2_dot2_u32(bh4, a1.x, cdot); cdot = hix2_dot2_u32(bh5, a1.y, cdot);
                cdot = hix2_dot2_u32(bh6, a1.z, cdot); cdot = hix2_dot2_u32(bh7, a1.w, cdot);
                cdot = hix2_dot2_u32(bh8, a2.x, cdot); cdot = hix2_dot2_u32(bh9, a2.y, cdot);
                cdot = hix2_dot2_u32(bha, a2.z, cdot); cdot = hix2_dot2_u32(bhb, a2.w, cdot);
                cdot = hix2_dot2_u32(bhc, a3.x, cdot); cdot = hix2_dot2_u32(bhd, a3.y, cdot);
                cdot = hix2_dot2_u32(bhe, a3.z, cdot); cdot = hix2_dot2_u32(bhf, a3.w, cdot);
                acc[m] = fma(cdot, w_scale, acc[m]);
            }
        }
    } else {
        for (uint32_t k = k_lane; k < K; k += 16u) {
            const uint32_t g = k / gs;
            const uint64_t sidx = k_major ? (uint64_t(g) * n_sc_stride + n_sc) : (uint64_t(n_sc) * groups + g);
            const uint32_t sraw = (a.scale_mode == HIX2_MXFP_SCALE_F16_GRP) ? uint32_t(b_sc16[sidx]) : uint32_t(b_sc8[sidx]);
            const float w_scale = mxfp_scale_to_f32(a.scale_mode, sraw);
            const uint64_t qidx = k_major ? (uint64_t(k) * a.n_rows + n) : (uint64_t(n) * K + k);
            const float wv = mxfp_e4m3_to_f32(b_q[qidx]) * w_scale;
            for (uint32_t m = 0u; m < m_lim; ++m) acc[m] = fma(hix2_h_bits2f(a16[uint64_t(m) * K + k]), wv, acc[m]);
        }
    }

    for (uint32_t m = 0u; m < m_lim; ++m) {
        float s = acc[m];
        s += simd_shuffle_xor(s, ushort(1));
        s += simd_shuffle_xor(s, ushort(2));
        s += simd_shuffle_xor(s, ushort(4));
        s += simd_shuffle_xor(s, ushort(8));
        if (k_lane == 0u) {
            const uint64_t oidx = uint64_t(m) * a.ldc + n;
            if (a.out_f32 != 0u) reinterpret_cast<device float*>(a.c_va)[oidx] = s;
            else reinterpret_cast<device uint16_t*>(a.c_va)[oidx] = hix2_f2h_bits(s);
        }
    }
}

static inline void mxfp8_w13_swiglu_m8_row(
    constant Hix2Mxfp8W13SwigluArgs& a,
    uint32_t lane,
    uint32_t n) {
    const uint32_t m_lim = min(a.m_tokens, 8u);
    if (n >= a.n_rows || m_lim == 0u) return;

    const uint32_t K = a.k_cols;
    const uint32_t gs = a.group_size;
    const uint32_t groups = K / gs;
    const bool k_major = (a.layout_flags & HIX2_MXFP_LAYOUT_N_MAJOR) == 0u;
    const bool scale_2d32 = (a.layout_flags & HIX2_MXFP_LAYOUT_SCALE_2D32) != 0u;
    const uint32_t n_sc = scale_2d32 ? (n >> 5) : n;
    const uint32_t n_sc_stride = scale_2d32 ? ((a.n_rows + 31u) >> 5) : a.n_rows;

    device const uint16_t* a16 = reinterpret_cast<device const uint16_t*>(a.a_va);
    device const uint8_t* w1_q = reinterpret_cast<device const uint8_t*>(a.w1_q_va);
    device const uint8_t* w3_q = reinterpret_cast<device const uint8_t*>(a.w3_q_va);
    device const uint8_t* w1_sc8 = reinterpret_cast<device const uint8_t*>(a.w1_scale_va);
    device const uint16_t* w1_sc16 = reinterpret_cast<device const uint16_t*>(a.w1_scale_va);
    device const uint8_t* w3_sc8 = reinterpret_cast<device const uint8_t*>(a.w3_scale_va);
    device const uint16_t* w3_sc16 = reinterpret_cast<device const uint16_t*>(a.w3_scale_va);

    float acc1[8] = { 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f };
    float acc3[8] = { 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f };
    const bool fast_nm32 = !k_major && (gs == 32u) && ((K & 31u) == 0u) &&
        ((reinterpret_cast<uint64_t>(a.w1_q_va) & 15ull) == 0ull) &&
        ((reinterpret_cast<uint64_t>(a.w3_q_va) & 15ull) == 0ull) &&
        ((reinterpret_cast<uint64_t>(a.a_va) & 15ull) == 0ull);

    if (fast_nm32) {
        device const uint4* b1_q4 = reinterpret_cast<device const uint4*>(w1_q + uint64_t(n) * K);
        device const uint4* b3_q4 = reinterpret_cast<device const uint4*>(w3_q + uint64_t(n) * K);
        for (uint32_t g = lane; g < groups; g += 32u) {
            const uint4 bw1_0 = b1_q4[g * 2u + 0u], bw1_1 = b1_q4[g * 2u + 1u];
            const uint4 bw3_0 = b3_q4[g * 2u + 0u], bw3_1 = b3_q4[g * 2u + 1u];
            const uint64_t sidx = uint64_t(n_sc) * groups + g;
            const uint32_t sr1 = (a.scale_mode == HIX2_MXFP_SCALE_F16_GRP) ? uint32_t(w1_sc16[sidx]) : uint32_t(w1_sc8[sidx]);
            const uint32_t sr3 = (a.scale_mode == HIX2_MXFP_SCALE_F16_GRP) ? uint32_t(w3_sc16[sidx]) : uint32_t(w3_sc8[sidx]);
            const float ws1 = mxfp_scale_w8a16_f32(a.scale_mode, sr1);
            const float ws3 = mxfp_scale_w8a16_f32(a.scale_mode, sr3);
            uint32_t h1_0, h1_1, h1_2, h1_3, h1_4, h1_5, h1_6, h1_7, h1_8, h1_9, h1_a, h1_b, h1_c, h1_d, h1_e, h1_f;
            uint32_t h3_0, h3_1, h3_2, h3_3, h3_4, h3_5, h3_6, h3_7, h3_8, h3_9, h3_a, h3_b, h3_c, h3_d, h3_e, h3_f;
            mxfp8_e4m3x4_to_raw_h2(bw1_0.x, h1_0, h1_1); mxfp8_e4m3x4_to_raw_h2(bw1_0.y, h1_2, h1_3);
            mxfp8_e4m3x4_to_raw_h2(bw1_0.z, h1_4, h1_5); mxfp8_e4m3x4_to_raw_h2(bw1_0.w, h1_6, h1_7);
            mxfp8_e4m3x4_to_raw_h2(bw1_1.x, h1_8, h1_9); mxfp8_e4m3x4_to_raw_h2(bw1_1.y, h1_a, h1_b);
            mxfp8_e4m3x4_to_raw_h2(bw1_1.z, h1_c, h1_d); mxfp8_e4m3x4_to_raw_h2(bw1_1.w, h1_e, h1_f);
            mxfp8_e4m3x4_to_raw_h2(bw3_0.x, h3_0, h3_1); mxfp8_e4m3x4_to_raw_h2(bw3_0.y, h3_2, h3_3);
            mxfp8_e4m3x4_to_raw_h2(bw3_0.z, h3_4, h3_5); mxfp8_e4m3x4_to_raw_h2(bw3_0.w, h3_6, h3_7);
            mxfp8_e4m3x4_to_raw_h2(bw3_1.x, h3_8, h3_9); mxfp8_e4m3x4_to_raw_h2(bw3_1.y, h3_a, h3_b);
            mxfp8_e4m3x4_to_raw_h2(bw3_1.z, h3_c, h3_d); mxfp8_e4m3x4_to_raw_h2(bw3_1.w, h3_e, h3_f);
            const uint32_t k_off = g * 32u;
            for (uint32_t m = 0u; m < m_lim; ++m) {
                device const uint4* ar4 = reinterpret_cast<device const uint4*>(a16 + uint64_t(m) * K + k_off);
                const uint4 a0 = ar4[0], a1 = ar4[1], a2 = ar4[2], a3 = ar4[3];
                float c1 = 0.0f, c3 = 0.0f;
                c1 = hix2_dot2_u32(h1_0, a0.x, c1); c3 = hix2_dot2_u32(h3_0, a0.x, c3);
                c1 = hix2_dot2_u32(h1_1, a0.y, c1); c3 = hix2_dot2_u32(h3_1, a0.y, c3);
                c1 = hix2_dot2_u32(h1_2, a0.z, c1); c3 = hix2_dot2_u32(h3_2, a0.z, c3);
                c1 = hix2_dot2_u32(h1_3, a0.w, c1); c3 = hix2_dot2_u32(h3_3, a0.w, c3);
                c1 = hix2_dot2_u32(h1_4, a1.x, c1); c3 = hix2_dot2_u32(h3_4, a1.x, c3);
                c1 = hix2_dot2_u32(h1_5, a1.y, c1); c3 = hix2_dot2_u32(h3_5, a1.y, c3);
                c1 = hix2_dot2_u32(h1_6, a1.z, c1); c3 = hix2_dot2_u32(h3_6, a1.z, c3);
                c1 = hix2_dot2_u32(h1_7, a1.w, c1); c3 = hix2_dot2_u32(h3_7, a1.w, c3);
                c1 = hix2_dot2_u32(h1_8, a2.x, c1); c3 = hix2_dot2_u32(h3_8, a2.x, c3);
                c1 = hix2_dot2_u32(h1_9, a2.y, c1); c3 = hix2_dot2_u32(h3_9, a2.y, c3);
                c1 = hix2_dot2_u32(h1_a, a2.z, c1); c3 = hix2_dot2_u32(h3_a, a2.z, c3);
                c1 = hix2_dot2_u32(h1_b, a2.w, c1); c3 = hix2_dot2_u32(h3_b, a2.w, c3);
                c1 = hix2_dot2_u32(h1_c, a3.x, c1); c3 = hix2_dot2_u32(h3_c, a3.x, c3);
                c1 = hix2_dot2_u32(h1_d, a3.y, c1); c3 = hix2_dot2_u32(h3_d, a3.y, c3);
                c1 = hix2_dot2_u32(h1_e, a3.z, c1); c3 = hix2_dot2_u32(h3_e, a3.z, c3);
                c1 = hix2_dot2_u32(h1_f, a3.w, c1); c3 = hix2_dot2_u32(h3_f, a3.w, c3);
                acc1[m] = fma(c1, ws1, acc1[m]);
                acc3[m] = fma(c3, ws3, acc3[m]);
            }
        }
    } else {
        for (uint32_t k = lane; k < K; k += 32u) {
            const uint32_t g = k / gs;
            const uint64_t sidx = k_major ? (uint64_t(g) * n_sc_stride + n_sc) : (uint64_t(n_sc) * groups + g);
            const uint32_t sr1 = (a.scale_mode == HIX2_MXFP_SCALE_F16_GRP) ? uint32_t(w1_sc16[sidx]) : uint32_t(w1_sc8[sidx]);
            const uint32_t sr3 = (a.scale_mode == HIX2_MXFP_SCALE_F16_GRP) ? uint32_t(w3_sc16[sidx]) : uint32_t(w3_sc8[sidx]);
            const uint64_t qidx = k_major ? (uint64_t(k) * a.n_rows + n) : (uint64_t(n) * K + k);
            const float w1v = mxfp_e4m3_to_f32(w1_q[qidx]) * mxfp_scale_to_f32(a.scale_mode, sr1);
            const float w3v = mxfp_e4m3_to_f32(w3_q[qidx]) * mxfp_scale_to_f32(a.scale_mode, sr3);
            for (uint32_t m = 0u; m < m_lim; ++m) {
                const float av = hix2_h_bits2f(a16[uint64_t(m) * K + k]);
                acc1[m] = fma(av, w1v, acc1[m]);
                acc3[m] = fma(av, w3v, acc3[m]);
            }
        }
    }

    for (uint32_t m = 0u; m < m_lim; ++m) {
        float g_v = simd_sum(acc1[m]);
        float u_v = simd_sum(acc3[m]);
        if (lane == 0u) {
            // Round intermediates to f16 to match separate w1/w3 + clamped_swiglu numerically.
            float g = hix2_h_bits2f(hix2_f2h_bits(g_v));
            float u = hix2_h_bits2f(hix2_f2h_bits(u_v));
            if (a.limit > 0.0f) {
                g = min(g, a.limit);
                u = clamp(u, -a.limit, a.limit);
            }
            reinterpret_cast<device uint16_t*>(a.c_va)[uint64_t(m) * a.ldc + n] = hix2_f2h_bits(hix2_silu_f32(g) * u);
        }
    }
}

kernel void hix2_mxfp8_w13_swiglu_m8(
    constant Hix2Mxfp8W13SwigluArgs& a [[buffer(0)]],
    uint3 gid [[threadgroup_position_in_grid]],
    uint3 lid [[thread_position_in_threadgroup]]) {
    mxfp8_w13_swiglu_m8_row(a, lid.x & 31u, gid.x * 4u + (lid.x >> 5));
}

kernel void hix2_mxfp8_w13_swiglu_m8_w1(
    constant Hix2Mxfp8W13SwigluArgs& a [[buffer(0)]],
    uint3 gid [[threadgroup_position_in_grid]],
    uint3 lid [[thread_position_in_threadgroup]]) {
    mxfp8_w13_swiglu_m8_row(a, lid.x & 31u, gid.x);
}

// Reads MXFP4 weights ONCE across m_tokens <= 8. Grid: (ceil(n_rows/4), 1, 1), Block: (128, 1, 1).
kernel void hix2_mxfp4_gemv_f16_m8(
    constant Hix2Mxfp4GemmArgs& a [[buffer(0)]],
    uint3 gid [[threadgroup_position_in_grid]],
    uint3 lid [[thread_position_in_threadgroup]]) {
    const uint32_t wave = lid.x >> 5;
    const uint32_t lane = lid.x & 31u;
    const uint32_t n = gid.x * 4u + wave;
    const uint32_t m_lim = min(a.m_tokens, 8u);
    if (n >= a.n_rows || m_lim == 0u) return;

    const uint32_t K = a.k_cols;
    const uint32_t groups = K >> 5;
    const bool k_major = (a.layout_flags & HIX2_MXFP_LAYOUT_N_MAJOR) == 0u;

    device const uint16_t* a16 = reinterpret_cast<device const uint16_t*>(a.a_va);
    device const uint4* b_q4 = reinterpret_cast<device const uint4*>(a.b_q_va);
    device const uint8_t* b_q8 = reinterpret_cast<device const uint8_t*>(a.b_q_va);
    device const uint8_t* b_sc = reinterpret_cast<device const uint8_t*>(a.b_scale_va);

    float acc[8] = { 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f };
    const bool fast_nm = !k_major && ((reinterpret_cast<uint64_t>(a.a_va) & 15ull) == 0ull);

    for (uint32_t g = lane; g < groups; g += 32u) {
        const float w_scale = mxfp_ue8m0_to_f32(b_sc[k_major ? (uint64_t(g) * a.n_rows + n) : (uint64_t(n) * groups + g)]);
        uint4 bw;
        if (k_major) {
            const uint32_t kb = g * 16u;
            uint32_t w0 = 0u, w1 = 0u, w2 = 0u, w3 = 0u;
            for (int b = 0; b < 4; ++b) {
                w0 |= uint32_t(b_q8[(kb + 0u + b) * a.n_rows + n]) << (b * 8);
                w1 |= uint32_t(b_q8[(kb + 4u + b) * a.n_rows + n]) << (b * 8);
                w2 |= uint32_t(b_q8[(kb + 8u + b) * a.n_rows + n]) << (b * 8);
                w3 |= uint32_t(b_q8[(kb + 12u + b) * a.n_rows + n]) << (b * 8);
            }
            bw = uint4(w0, w1, w2, w3);
        } else {
            bw = b_q4[uint64_t(n) * groups + g];
        }
        uint32_t wh[16];
        mxfp4_u32_to_h2x4(bw.x, &wh[0]);
        mxfp4_u32_to_h2x4(bw.y, &wh[4]);
        mxfp4_u32_to_h2x4(bw.z, &wh[8]);
        mxfp4_u32_to_h2x4(bw.w, &wh[12]);
        const uint32_t k0 = g * 32u;
        for (uint32_t m = 0u; m < m_lim; ++m) {
            device const uint16_t* ar = a16 + uint64_t(m) * K + k0;
            float d = 0.0f;
            if (fast_nm) {
                const uint4 a0 = *reinterpret_cast<device const uint4*>(ar + 0u);
                const uint4 a1 = *reinterpret_cast<device const uint4*>(ar + 8u);
                const uint4 a2 = *reinterpret_cast<device const uint4*>(ar + 16u);
                const uint4 a3 = *reinterpret_cast<device const uint4*>(ar + 24u);
                d = hix2_dot2_u32(wh[0], a0.x, d);
                d = hix2_dot2_u32(wh[1], a0.y, d);
                d = hix2_dot2_u32(wh[2], a0.z, d);
                d = hix2_dot2_u32(wh[3], a0.w, d);
                d = hix2_dot2_u32(wh[4], a1.x, d);
                d = hix2_dot2_u32(wh[5], a1.y, d);
                d = hix2_dot2_u32(wh[6], a1.z, d);
                d = hix2_dot2_u32(wh[7], a1.w, d);
                d = hix2_dot2_u32(wh[8], a2.x, d);
                d = hix2_dot2_u32(wh[9], a2.y, d);
                d = hix2_dot2_u32(wh[10], a2.z, d);
                d = hix2_dot2_u32(wh[11], a2.w, d);
                d = hix2_dot2_u32(wh[12], a3.x, d);
                d = hix2_dot2_u32(wh[13], a3.y, d);
                d = hix2_dot2_u32(wh[14], a3.z, d);
                d = hix2_dot2_u32(wh[15], a3.w, d);
            } else {
                for (int i = 0; i < 16; ++i) {
                    const float2 wf = float2(as_type<half2>(wh[i]));
                    const float2 af = float2(hix2_h_bits2f(ar[i * 2 + 0]), hix2_h_bits2f(ar[i * 2 + 1]));
                    d += wf.x * af.x + wf.y * af.y;
                }
            }
            acc[m] = fma(d, w_scale, acc[m]);
        }
    }

    for (uint32_t m = 0u; m < m_lim; ++m) {
        const float s = simd_sum(acc[m]);
        if (lane == 0u) {
            const uint64_t oidx = uint64_t(m) * a.ldc + n;
            if (a.out_f32 != 0u) reinterpret_cast<device float*>(a.c_va)[oidx] = s;
            else reinterpret_cast<device uint16_t*>(a.c_va)[oidx] = hix2_f2h_bits(s);
        }
    }
}

// Batched contiguous o_groups MXFP8 wo_a GEMV: reads directly from o_va, writes directly to grouped_va.
// Grid: (ceil(group_n/4), o_groups, 1), Block: (128, 1, 1)
kernel void hix2_mxfp8_wo_a_gemv(
    constant Hix2Ds41Mxfp8WoAArgs& a [[buffer(0)]],
    uint3 gid [[threadgroup_position_in_grid]],
    uint3 lid [[thread_position_in_threadgroup]]) {
    const uint32_t wave = lid.x >> 5;
    const uint32_t lane = lid.x & 31u;
    const uint32_t g = gid.y;
    const uint32_t n = gid.x * 4u + wave;
    if (g >= a.o_groups || n >= a.group_n || a.m_tokens == 0u) return;

    const uint32_t K = a.group_k;
    const uint32_t gs = 32u;
    const uint32_t groups = K / gs;
    const uint32_t a_stride = a.o_groups * K;
    const uint32_t c_stride = a.o_groups * a.group_n;
    const uint32_t a_col_off = g * K;
    const uint32_t c_col_off = g * a.group_n + n;
    const bool k_major = (a.layout_flags & HIX2_MXFP_LAYOUT_N_MAJOR) == 0u;
    const bool scale_2d32 = (a.layout_flags & HIX2_MXFP_LAYOUT_SCALE_2D32) != 0u;
    const uint32_t n_sc = scale_2d32 ? (n >> 5) : n;
    const uint32_t n_sc_stride = scale_2d32 ? ((a.group_n + 31u) >> 5) : a.group_n;

    device const uint16_t* a16 = reinterpret_cast<device const uint16_t*>(a.a_va) + a_col_off;
    device const uint8_t* b_q = reinterpret_cast<device const uint8_t*>(a.b_q_va) + uint64_t(g) * a.q_stride;
    device const uint8_t* b_sc8 = reinterpret_cast<device const uint8_t*>(a.b_scale_va) + uint64_t(g) * a.sc_stride;
    device const uint16_t* b_sc16 = reinterpret_cast<device const uint16_t*>(a.b_scale_va) + uint64_t(g) * (a.sc_stride >> 1);
    device uint16_t* c16 = reinterpret_cast<device uint16_t*>(a.c_va) + c_col_off;

    const bool fast_nm = !k_major && ((K & 15u) == 0u) &&
        ((reinterpret_cast<uint64_t>(b_q) & 15ull) == 0ull) &&
        ((reinterpret_cast<uint64_t>(a16) & 15ull) == 0ull);

    for (uint32_t b0 = 0u; b0 < a.m_tokens; b0 += 8u) {
        const uint32_t m_lim = min(8u, a.m_tokens - b0);
        float acc[8] = { 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f };
        if (fast_nm) {
            device const uint4* b_q4 = reinterpret_cast<device const uint4*>(b_q + uint64_t(n) * K);
            const uint32_t k_chunks = K >> 4;
            for (uint32_t c = lane; c < k_chunks; c += 32u) {
                const uint4 bw = b_q4[c];
                const uint32_t grp = c >> 1;
                const uint64_t sidx = uint64_t(n_sc) * groups + grp;
                const uint32_t sraw = (a.scale_mode == HIX2_MXFP_SCALE_F16_GRP) ? uint32_t(b_sc16[sidx]) : uint32_t(b_sc8[sidx]);
                const float w_scale = mxfp_scale_w8a16_f32(a.scale_mode, sraw);
                uint32_t h01, h23, h45, h67, h89, hab, hcd, hef;
                mxfp8_e4m3x4_to_raw_h2(bw.x, h01, h23);
                mxfp8_e4m3x4_to_raw_h2(bw.y, h45, h67);
                mxfp8_e4m3x4_to_raw_h2(bw.z, h89, hab);
                mxfp8_e4m3x4_to_raw_h2(bw.w, hcd, hef);
                const uint32_t k_off = c * 16u;
                for (uint32_t m = 0u; m < m_lim; ++m) {
                    device const uint16_t* ar = a16 + uint64_t(b0 + m) * a_stride + k_off;
                    const uint4 a0 = *reinterpret_cast<device const uint4*>(ar + 0u);
                    const uint4 a1 = *reinterpret_cast<device const uint4*>(ar + 8u);
                    float cdot = 0.0f;
                    cdot = hix2_dot2_u32(h01, a0.x, cdot);
                    cdot = hix2_dot2_u32(h23, a0.y, cdot);
                    cdot = hix2_dot2_u32(h45, a0.z, cdot);
                    cdot = hix2_dot2_u32(h67, a0.w, cdot);
                    cdot = hix2_dot2_u32(h89, a1.x, cdot);
                    cdot = hix2_dot2_u32(hab, a1.y, cdot);
                    cdot = hix2_dot2_u32(hcd, a1.z, cdot);
                    cdot = hix2_dot2_u32(hef, a1.w, cdot);
                    acc[m] = fma(cdot, w_scale, acc[m]);
                }
            }
        } else {
            for (uint32_t k = lane; k < K; k += 32u) {
                const uint32_t grp = k / gs;
                const uint64_t sidx = k_major ? (uint64_t(grp) * n_sc_stride + n_sc) : (uint64_t(n_sc) * groups + grp);
                const uint32_t sraw = (a.scale_mode == HIX2_MXFP_SCALE_F16_GRP) ? uint32_t(b_sc16[sidx]) : uint32_t(b_sc8[sidx]);
                const float w_scale = mxfp_scale_to_f32(a.scale_mode, sraw);
                const uint64_t qidx = k_major ? (uint64_t(k) * a.group_n + n) : (uint64_t(n) * K + k);
                const float wv = mxfp_e4m3_to_f32(b_q[qidx]) * w_scale;
                for (uint32_t m = 0u; m < m_lim; ++m) {
                    acc[m] = fma(hix2_h_bits2f(a16[uint64_t(b0 + m) * a_stride + k]), wv, acc[m]);
                }
            }
        }
        for (uint32_t m = 0u; m < m_lim; ++m) {
            const float s = simd_sum(acc[m]);
            if (lane == 0u) c16[uint64_t(b0 + m) * c_stride] = hix2_f2h_bits(s);
        }
    }
}

// Batched contiguous o_groups MXFP8 wo_a GEMM (BM=64, BN=64, NAX + Metal 3.2 fallback) for prefill.
// Grid: (ceil(group_n/64), ceil(m_tokens/64), o_groups), Block: (128, 1, 1)
kernel void hix2_mxfp8_wo_a_gemm(
    constant Hix2Ds41Mxfp8WoAArgs& a [[buffer(0)]],
    uint3 gid [[threadgroup_position_in_grid]],
    uint3 lid [[thread_position_in_threadgroup]]) {
    const uint32_t n0 = gid.x * 64u;
    const uint32_t m0 = gid.y * 64u;
    const uint32_t g = gid.z;
    if (g >= a.o_groups || m0 >= a.m_tokens || n0 >= a.group_n) return;

    const uint32_t tid = lid.x;
    const uint32_t K = a.group_k;
    const uint32_t gs = 32u;
    const uint32_t groups = K / gs;
    const uint32_t chunks = K >> 4;
    const uint32_t a_stride = a.o_groups * K;
    const uint32_t c_stride = a.o_groups * a.group_n;
    const bool k_major = (a.layout_flags & HIX2_MXFP_LAYOUT_N_MAJOR) == 0u;
    const bool scale_2d32 = (a.layout_flags & HIX2_MXFP_LAYOUT_SCALE_2D32) != 0u;
    const uint32_t n_sc_stride = scale_2d32 ? ((a.group_n + 31u) >> 5) : a.group_n;

    device const uint16_t* a16 = reinterpret_cast<device const uint16_t*>(a.a_va) + g * K;
    device const uint4* b_q4 = reinterpret_cast<device const uint4*>(a.b_q_va + uint64_t(g) * a.q_stride);
    device const uint8_t* b_q8 = reinterpret_cast<device const uint8_t*>(a.b_q_va) + uint64_t(g) * a.q_stride;
    device const uint8_t* b_sc8 = reinterpret_cast<device const uint8_t*>(a.b_scale_va) + uint64_t(g) * a.sc_stride;
    device const uint16_t* b_sc16 = reinterpret_cast<device const uint16_t*>(a.b_scale_va) + uint64_t(g) * (a.sc_stride >> 1);
    device uint16_t* c16 = reinterpret_cast<device uint16_t*>(a.c_va) + g * a.group_n;

#if HIX2_MXFP_HAS_NAX
    threadgroup MxfpNaxTile64<64u, 64u> s_mem;
    constexpr uint32_t BK = 64u;
    constexpr auto mm_desc = matmul2d_descriptor(
        64, 64, 64, false, true, false,
        matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<mm_desc, execution_simdgroups<4>> op;
    tensor<threadgroup half, dextents<int32_t, 2>, tensor_inline> tA(&s_mem.ab.a[0][0], dextents<int32_t, 2>(64, 64));
    tensor<threadgroup half, dextents<int32_t, 2>, tensor_inline> tB(&s_mem.ab.b[0][0], dextents<int32_t, 2>(64, 64));
    tensor<threadgroup float, dextents<int32_t, 2>, tensor_inline> tC(&s_mem.c[0][0], dextents<int32_t, 2>(64, 64));
    auto cT = op.template get_destination_cooperative_tensor<decltype(tA), decltype(tB), float>();
    #pragma unroll
    for (uint16_t i = 0u; i < cT.get_capacity(); ++i) {
        if (cT.is_valid_element(i)) cT[i] = 0.0f;
    }

    for (uint32_t k0 = 0u; k0 < K; k0 += BK) {
        for (uint32_t idx = tid; idx < (64u * BK) / 8u; idx += 128u) {
            const uint32_t mr = idx >> 3;
            const uint32_t kc = (idx & 7u) * 8u;
            const uint32_t gm = m0 + mr;
            uint4 av = uint4(0u);
            if (gm < a.m_tokens && (k0 + kc + 7u) < K) {
                av = *reinterpret_cast<device const uint4*>(a16 + uint64_t(gm) * a_stride + k0 + kc);
            } else if (gm < a.m_tokens && (k0 + kc) < K) {
                uint16_t tmp[8] = { 0, 0, 0, 0, 0, 0, 0, 0 };
                for (uint32_t kk = 0u; kk < 8u && (k0 + kc + kk) < K; ++kk) {
                    tmp[kk] = a16[uint64_t(gm) * a_stride + k0 + kc + kk];
                }
                av = *reinterpret_cast<const thread uint4*>(tmp);
            }
            *reinterpret_cast<threadgroup uint4*>(&s_mem.ab.a[mr][kc]) = av;
        }

        const uint32_t nr = tid >> 1;
        const uint32_t kh = tid & 1u;
        const uint32_t gn = n0 + nr;
        const uint32_t kc_base = kh * 32u;
        const uint32_t k_abs = k0 + kc_base;
        mxfp8_dequant_32_to_tg(
            b_q4, b_q8, b_sc8, b_sc16,
            a.group_n, K, gs, groups, chunks, a.scale_mode, k_major, scale_2d32, n_sc_stride,
            gn, k_abs, &s_mem.ab.b[nr][kc_base]);

        threadgroup_barrier(mem_flags::mem_threadgroup);
        op.run(tA, tB, cT);
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    cT.store(tC);
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (uint32_t idx = tid; idx < 64u * 64u; idx += 128u) {
        const uint32_t mr = idx >> 6;
        const uint32_t nc = idx & 63u;
        const uint32_t gm = m0 + mr;
        const uint32_t gn = n0 + nc;
        if (gm < a.m_tokens && gn < a.group_n) {
            c16[uint64_t(gm) * c_stride + gn] = hix2_f2h_bits(s_mem.c[mr][nc]);
        }
    }
#else
    threadgroup Mxfp8SimdTile st;
    constexpr uint32_t BK = 16u;
    const uint32_t wave = tid >> 5;
    const uint32_t wm = wave >> 1;
    const uint32_t wn = wave & 1u;

    for (uint32_t m_sub = 0u; m_sub < 64u; m_sub += 32u) {
        const uint32_t gm_base = m0 + m_sub;
        if (gm_base >= a.m_tokens) break;
        simdgroup_float8x8 acc0[2][4];
        for (int i = 0; i < 2; ++i)
            for (int j = 0; j < 4; ++j)
                acc0[i][j] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);

        for (uint32_t c = 0u; c < chunks; ++c) {
            const uint32_t k0 = c * BK;
            const uint32_t g0 = k0 >> 5;
            for (uint32_t idx = tid; idx < 32u * BK; idx += 128u) {
                const uint32_t mr = idx >> 4;
                const uint32_t kc = idx & 15u;
                const uint32_t gm = gm_base + mr;
                st.a[mr][kc] = (gm < a.m_tokens) ? as_type<half>(a16[uint64_t(gm) * a_stride + k0 + kc]) : half(0.0f);
            }
            if (tid < 64u) {
                const uint32_t gn = n0 + tid;
                if (gn < a.group_n) {
                    const uint32_t gn_sc = scale_2d32 ? (gn >> 5) : gn;
                    const uint64_t sidx0 = k_major ? (uint64_t(g0) * n_sc_stride + gn_sc) : (uint64_t(gn_sc) * groups + g0);
                    const uint32_t sraw0 = (a.scale_mode == HIX2_MXFP_SCALE_F16_GRP) ? uint32_t(b_sc16[sidx0]) : uint32_t(b_sc8[sidx0]);
                    const float sc0 = mxfp_scale_to_f32(a.scale_mode, sraw0);
                    uint32_t bwords[4];
                    if (k_major) {
                        for (int w = 0; w < 4; ++w) {
                            const uint64_t kb = k0 + uint32_t(w) * 4u;
                            bwords[w] = uint32_t(b_q8[(kb + 0u) * a.group_n + gn]) |
                                        (uint32_t(b_q8[(kb + 1u) * a.group_n + gn]) << 8) |
                                        (uint32_t(b_q8[(kb + 2u) * a.group_n + gn]) << 16) |
                                        (uint32_t(b_q8[(kb + 3u) * a.group_n + gn]) << 24);
                        }
                    } else {
                        const uint4 bw = b_q4[uint64_t(gn) * chunks + c];
                        bwords[0] = bw.x; bwords[1] = bw.y; bwords[2] = bw.z; bwords[3] = bw.w;
                    }
                    for (int w = 0; w < 4; ++w) {
                        const uint32_t pk = bwords[w];
                        for (int byte_i = 0; byte_i < 4; ++byte_i) {
                            const uint8_t qb = static_cast<uint8_t>((pk >> (byte_i * 8)) & 0xFFu);
                            st.b[tid][w * 4 + byte_i] = half(mxfp_e4m3_to_f32(qb) * sc0);
                        }
                    }
                } else {
                    for (uint32_t k = 0u; k < BK; ++k) st.b[tid][k] = half(0.0f);
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);

            for (int i = 0; i < 2; ++i) {
                const uint32_t mr = wm * 16u + uint32_t(i) * 8u;
                simdgroup_half8x8 ma0, ma1;
                simdgroup_load(ma0, &st.a[mr][0], BK + 8u, ulong2(0, 0), false);
                simdgroup_load(ma1, &st.a[mr][8], BK + 8u, ulong2(0, 0), false);
                for (int j = 0; j < 4; ++j) {
                    const uint32_t nc = wn * 32u + uint32_t(j) * 8u;
                    simdgroup_half8x8 mb0, mb1;
                    simdgroup_load(mb0, &st.b[nc][0], BK + 8u, ulong2(0, 0), true);
                    simdgroup_load(mb1, &st.b[nc][8], BK + 8u, ulong2(0, 0), true);
                    simdgroup_multiply_accumulate(acc0[i][j], ma0, mb0, acc0[i][j]);
                    simdgroup_multiply_accumulate(acc0[i][j], ma1, mb1, acc0[i][j]);
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }

        for (int i = 0; i < 2; ++i) {
            const uint32_t mr = wm * 16u + uint32_t(i) * 8u;
            for (int j = 0; j < 4; ++j) {
                const uint32_t nc = wn * 32u + uint32_t(j) * 8u;
                simdgroup_store(acc0[i][j], &st.tmp[wave][0][0], 8u);
                simdgroup_barrier(mem_flags::mem_threadgroup);
                const uint32_t lane = tid & 31u;
                for (uint32_t e = lane; e < 64u; e += 32u) {
                    st.c[mr + (e >> 3)][nc + (e & 7u)] = st.tmp[wave][e >> 3][e & 7u];
                }
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        for (uint32_t idx = tid; idx < 32u * 64u; idx += 128u) {
            const uint32_t mr = idx >> 6;
            const uint32_t nc = idx & 63u;
            const uint32_t gm = gm_base + mr;
            const uint32_t gn = n0 + nc;
            if (gm < a.m_tokens && gn < a.group_n) {
                c16[uint64_t(gm) * c_stride + gn] = hix2_f2h_bits(st.c[mr][nc]);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
#endif
}
