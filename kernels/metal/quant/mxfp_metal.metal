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
    const uint32_t groups = a.k_cols >> 5;
    if (m >= a.m_tokens || g >= groups) return;
    const uint32_t lane = lid.x & 31u;
    const uint64_t idx = uint64_t(m) * a.k_cols + g * 32u + lane;
    const float v = hix2_h_bits2f(reinterpret_cast<device const uint16_t*>(a.a_va)[idx]);
    const float am = simd_max(fabs(v));
    const float sc = fmax(am * (1.0f / 127.0f), 1.0e-12f);
    reinterpret_cast<device int8_t*>(a.a_q_va)[idx] = int8_t(clamp(int(rint(v / sc)), -127, 127));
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
    const uint32_t n0 = gid.x * 2u;
    const uint32_t m0 = gid.y * 4u;
    const uint32_t n_sub = lid.x >> 5; // 0 or 1
    const uint32_t lane = lid.x & 31u;
    const uint32_t n = n0 + n_sub;
    const uint32_t m_sub = lane >> 3;  // 0..3
    const uint32_t k_lane = lane & 7u; // 0..7
    const uint32_t m = m0 + m_sub;
    if (m >= a.m_tokens || n >= a.n_rows) return;

    const bool k_major = (a.layout_flags & HIX2_MXFP_LAYOUT_N_MAJOR) == 0u;
    const uint32_t groups = a.k_cols >> 5;
    device const uint16_t* a_f16 = reinterpret_cast<device const uint16_t*>(a.a_va);
    device const uint8_t* b_q = reinterpret_cast<device const uint8_t*>(a.b_q_va);
    device const uint8_t* b_sc = reinterpret_cast<device const uint8_t*>(a.b_scale_va);

    float acc = 0.0f;
    for (uint32_t g = k_lane; g < groups; g += 8u) {
        const float w_s = mxfp_ue8m0_to_f32(
            b_sc[k_major ? (uint64_t(g) * a.n_rows + n) : (uint64_t(n) * groups + g)]);
        float grp = 0.0f;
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
        acc = fma(grp, w_s, acc);
    }
    acc += simd_shuffle_xor(acc, 4u);
    acc += simd_shuffle_xor(acc, 2u);
    acc += simd_shuffle_xor(acc, 1u);
    if (k_lane == 0u) {
        const uint64_t oidx = uint64_t(m) * a.ldc + n;
        if (a.out_f32 != 0u) reinterpret_cast<device float*>(a.c_va)[oidx] = acc;
        else reinterpret_cast<device uint16_t*>(a.c_va)[oidx] = hix2_f2h_bits(acc);
    }
}

kernel void hix2_mxfp4_gemm_f16(
    constant Hix2Mxfp4GemmArgs& a [[buffer(0)]],
    uint3 gid [[threadgroup_position_in_grid]],
    uint3 lid [[thread_position_in_threadgroup]]) {
    const uint32_t n0 = gid.x * 64u;
    const uint32_t m0 = gid.y * 32u;
    for (uint32_t idx = lid.x; idx < 32u * 64u; idx += 128u) {
        mxfp4_eval_tile(a, false, m0 + (idx >> 6), n0 + (idx & 63u));
    }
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
    const uint32_t groups = a.k_cols / gs;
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

// Tiled simdgroup_half8x8 MXFP8 W8A16 prefill GEMM (BM=32, BN=64, BK=16)
// Grid: (ceil(N/64), ceil(M/32), 1), Block: (128, 1, 1)
kernel void hix2_mxfp8_w8a16_gemm(
    constant Hix2Mxfp8GemmArgs& a [[buffer(0)]],
    uint3 gid [[threadgroup_position_in_grid]],
    uint3 lid [[thread_position_in_threadgroup]]) {
    constexpr uint32_t BM = 32u;
    constexpr uint32_t BN = 64u;
    constexpr uint32_t BK = 16u;
    const uint32_t m0 = gid.y * BM;
    const uint32_t n0 = gid.x * BN;
    if (m0 >= a.m_tokens || n0 >= a.n_rows) return;

    const uint32_t tid = lid.x;
    const uint32_t wave = tid >> 5;
    const uint32_t wm = wave >> 1;   // 0..1 (16 rows each)
    const uint32_t wn = wave & 1u;   // 0..1 (32 cols each)

    const uint32_t major_layout = a.layout_flags & HIX2_MXFP_LAYOUT_MAJOR_MASK;
    const bool k_major = (major_layout == HIX2_MXFP_LAYOUT_K_MAJOR);
    const bool scale_2d32 = (a.layout_flags & HIX2_MXFP_LAYOUT_SCALE_2D32) != 0u;
    const uint32_t n_sc_stride = scale_2d32 ? ((a.n_rows + 31u) >> 5) : a.n_rows;

    const uint32_t gs = (a.group_size > 0u) ? a.group_size : a.k_cols;
    const uint32_t groups = a.k_cols / gs;
    const uint32_t chunks = a.k_cols >> 4;
    const bool split_half = ((gs & 15u) != 0u);

    threadgroup half s_a[BM][BK + 8u];
    threadgroup half s_b[BN][BK + 8u];
    threadgroup float s_c[BM][BN + 4u];
    threadgroup float s_tmp[4][8][8];

    simdgroup_float8x8 acc0[2][4];
    for (int i = 0; i < 2; ++i)
        for (int j = 0; j < 4; ++j)
            acc0[i][j] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);

    device const uint16_t* a16 = reinterpret_cast<device const uint16_t*>(a.a_va);
    device const uint4* b_q4 = reinterpret_cast<device const uint4*>(a.b_q_va);
    device const uint8_t* b_q8 = reinterpret_cast<device const uint8_t*>(a.b_q_va);
    device const uint8_t* b_sc8 = reinterpret_cast<device const uint8_t*>(a.b_scale_va);
    device const uint16_t* b_sc16 = reinterpret_cast<device const uint16_t*>(a.b_scale_va);

    for (uint32_t c = 0u; c < chunks; ++c) {
        const uint32_t k0 = c * BK;
        const uint32_t g0 = k0 / gs;
        const uint32_t g1 = (k0 + 8u) / gs;

        for (uint32_t idx = tid; idx < BM * BK; idx += 128u) {
            const uint32_t mr = idx >> 4;
            const uint32_t kc = idx & 15u;
            const uint32_t gm = m0 + mr;
            s_a[mr][kc] = (gm < a.m_tokens) ? as_type<half>(a16[uint64_t(gm) * a.k_cols + k0 + kc]) : half(0.0f);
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
                        s_b[tid][w * 4 + byte_i] = half(mxfp_e4m3_to_f32(qb) * sc);
                    }
                }
            } else {
                for (uint32_t k = 0u; k < BK; ++k) s_b[tid][k] = half(0.0f);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        for (int i = 0; i < 2; ++i) {
            const uint32_t mr = wm * 16u + uint32_t(i) * 8u;
            simdgroup_half8x8 ma0, ma1;
            simdgroup_load(ma0, &s_a[mr][0], BK + 8u, ulong2(0, 0), false);
            simdgroup_load(ma1, &s_a[mr][8], BK + 8u, ulong2(0, 0), false);
            for (int j = 0; j < 4; ++j) {
                const uint32_t nc = wn * 32u + uint32_t(j) * 8u;
                simdgroup_half8x8 mb0, mb1;
                simdgroup_load(mb0, &s_b[nc][0], BK + 8u, ulong2(0, 0), true);
                simdgroup_load(mb1, &s_b[nc][8], BK + 8u, ulong2(0, 0), true);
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
            simdgroup_store(acc0[i][j], &s_tmp[wave][0][0], 8u);
            simdgroup_barrier(mem_flags::mem_threadgroup);
            const uint32_t lane = tid & 31u;
            for (uint32_t e = lane; e < 64u; e += 32u) {
                s_c[mr + (e >> 3)][nc + (e & 7u)] = s_tmp[wave][e >> 3][e & 7u];
            }
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (uint32_t idx = tid; idx < BM * BN; idx += 128u) {
        const uint32_t mr = idx >> 6;
        const uint32_t nc = idx & 63u;
        const uint32_t gm = m0 + mr;
        const uint32_t gn = n0 + nc;
        if (gm < a.m_tokens && gn < a.n_rows) {
            const float val = s_c[mr][nc];
            const uint64_t oidx = uint64_t(gm) * a.ldc + gn;
            if (a.out_f32 != 0u) reinterpret_cast<device float*>(a.c_va)[oidx] = val;
            else reinterpret_cast<device uint16_t*>(a.c_va)[oidx] = hix2_f2h_bits(val);
        }
    }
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

// Grid: (ceil(size_n / 2), num_token_blocks, 1), Block: (64, 1, 1)
kernel void hix2_mxfp4_moe_gemv_f16(
    constant Hix2Mxfp4MoeArgs& a [[buffer(0)]],
    uint3 gid [[threadgroup_position_in_grid]],
    uint3 lid [[thread_position_in_threadgroup]]) {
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
        const uint32_t bwords[4] = { bw.x, bw.y, bw.z, bw.w };
        float wv[32];
        for (int wi = 0; wi < 4; ++wi) {
            const uint32_t pk = bwords[wi];
            for (int bi = 0; bi < 4; ++bi) {
                const uint8_t b = static_cast<uint8_t>((pk >> (bi * 8)) & 0xFFu);
                wv[wi * 8 + bi * 2 + 0] = mxfp_e2m1_to_f32(b & 0x0Fu);
                wv[wi * 8 + bi * 2 + 1] = mxfp_e2m1_to_f32(b >> 4);
            }
        }
        for (int m = 0; m < 4; ++m) {
            if (tok_rows[m] >= 0 && uint32_t(tok_rows[m]) < a.size_m) {
                device const uint4* a_u4 = reinterpret_cast<device const uint4*>(
                    a_f16 + uint64_t(tok_rows[m]) * K + uint64_t(g) * 32u);
                float gdot = 0.0f;
                for (int c = 0; c < 4; ++c) {
                    const uint4 av = a_u4[c];
                    const half2 h0 = as_type<half2>(av.x);
                    const half2 h1 = as_type<half2>(av.y);
                    const half2 h2 = as_type<half2>(av.z);
                    const half2 h3 = as_type<half2>(av.w);
                    const int k0 = c * 8;
                    gdot = fma(float(h0.x), wv[k0 + 0], gdot);
                    gdot = fma(float(h0.y), wv[k0 + 1], gdot);
                    gdot = fma(float(h1.x), wv[k0 + 2], gdot);
                    gdot = fma(float(h1.y), wv[k0 + 3], gdot);
                    gdot = fma(float(h2.x), wv[k0 + 4], gdot);
                    gdot = fma(float(h2.y), wv[k0 + 5], gdot);
                    gdot = fma(float(h3.x), wv[k0 + 6], gdot);
                    gdot = fma(float(h3.y), wv[k0 + 7], gdot);
                }
                acc[m] += gdot * w_scale;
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

// Grid: (ceil(size_n / 64), num_token_blocks, 1), Block: (128, 1, 1)
kernel void hix2_mxfp4_moe_gemm_f16(
    constant Hix2Mxfp4MoeArgs& a [[buffer(0)]],
    uint3 gid [[threadgroup_position_in_grid]],
    uint3 lid [[thread_position_in_threadgroup]]) {
    constexpr uint32_t BM = 32u;
    constexpr uint32_t BN = 64u;
    constexpr uint32_t BK = 32u;

    const uint32_t tid = lid.x;
    const uint32_t wave = tid >> 5;
    const uint32_t wm = wave >> 1;
    const uint32_t wn = wave & 1u;
    const uint32_t token_block = gid.y;
    const uint32_t n0 = gid.x * BN;

    const int32_t num_pad = *reinterpret_cast<device const int32_t*>(a.num_tokens_post_padded_va);
    if (int32_t(token_block * BM) >= num_pad) return;
    const int32_t eid = reinterpret_cast<device const int32_t*>(a.expert_ids_va)[token_block];
    if (eid < 0 || n0 >= a.size_n) return;
    if (a.output_topk != 0u && a.out_f32 == 0u) return;

    const uint32_t K = a.size_k;
    const uint32_t groups = K >> 5;

    threadgroup half s_a[BM][BK + 8u];
    threadgroup half s_b[BN][BK + 8u];
    threadgroup float s_c[BM][BN + 4u];
    threadgroup float s_tmp[4][8][8];
    threadgroup int32_t s_tok_ids[BM];
    threadgroup int32_t s_tok_rows[BM];

    device const int32_t* sorted_ids = reinterpret_cast<device const int32_t*>(a.sorted_token_ids_va);
    if (tid < BM) {
        const int32_t id = sorted_ids[token_block * BM + tid];
        s_tok_ids[tid] = id;
        s_tok_rows[tid] = id / int32_t(a.top_k);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    simdgroup_float8x8 acc[2][4];
    for (int i = 0; i < 2; ++i)
        for (int j = 0; j < 4; ++j)
            acc[i][j] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);

    device const uint16_t* a16 = reinterpret_cast<device const uint16_t*>(a.a_va);
    device const uint4* b_q4 = reinterpret_cast<device const uint4*>(a.b_q_va) +
        uint64_t(eid) * (uint64_t(a.expert_weight_stride) >> 2);
    device const uint8_t* b_sc = reinterpret_cast<device const uint8_t*>(a.b_scale_va) +
        uint64_t(eid) * a.expert_scales_stride;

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
}
