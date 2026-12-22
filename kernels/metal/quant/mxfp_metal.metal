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
// 3. MXFP8 W8A16 GEMV & GEMM
// ---------------------------------------------------------------------------
static inline void mxfp8_eval_tile(
    constant Hix2Mxfp8GemmArgs& a,
    uint32_t m,
    uint32_t n) {
    if (m >= a.m_tokens || n >= a.n_rows) return;
    const bool k_major = (a.layout_flags & HIX2_MXFP_LAYOUT_N_MAJOR) == 0u;
    const uint32_t gs = a.group_size;
    const uint32_t groups = a.k_cols / gs;

    device const uint16_t* a_f16 = reinterpret_cast<device const uint16_t*>(a.a_va);
    device const uint8_t* b_q = reinterpret_cast<device const uint8_t*>(a.b_q_va);
    device const uint8_t* b_sc8 = reinterpret_cast<device const uint8_t*>(a.b_scale_va);
    device const uint16_t* b_sc16 = reinterpret_cast<device const uint16_t*>(a.b_scale_va);

    float acc = 0.0f;
    for (uint32_t g = 0u; g < groups; ++g) {
        const uint64_t sidx = k_major ? (uint64_t(g) * a.n_rows + n) : (uint64_t(n) * groups + g);
        const uint32_t sraw = (a.scale_mode == HIX2_MXFP_SCALE_F16_GRP) ? uint32_t(b_sc16[sidx]) : uint32_t(b_sc8[sidx]);
        const float w_s = mxfp_scale_to_f32(a.scale_mode, sraw);
        float grp = 0.0f;
        for (uint32_t k = 0u; k < gs; ++k) {
            const uint32_t kc = g * gs + k;
            const uint8_t qb = k_major ? b_q[uint64_t(kc) * a.n_rows + n] : b_q[uint64_t(n) * a.k_cols + kc];
            const float xv = hix2_h_bits2f(a_f16[uint64_t(m) * a.k_cols + kc]);
            grp = fma(xv, mxfp_e4m3_to_f32(qb), grp);
        }
        acc = fma(grp, w_s, acc);
    }
    const uint64_t oidx = uint64_t(m) * a.ldc + n;
    if (a.out_f32 != 0u) reinterpret_cast<device float*>(a.c_va)[oidx] = acc;
    else reinterpret_cast<device uint16_t*>(a.c_va)[oidx] = hix2_f2h_bits(acc);
}

kernel void hix2_mxfp8_w8a16_gemv(
    constant Hix2Mxfp8GemmArgs& a [[buffer(0)]],
    uint3 gid [[threadgroup_position_in_grid]],
    uint3 lid [[thread_position_in_threadgroup]]) {
    const uint32_t n0 = gid.x * 2u;
    const uint32_t m0 = gid.y * 4u;
    const uint32_t n_sub = lid.x >> 5;
    const uint32_t lane = lid.x & 31u;
    const uint32_t n = n0 + n_sub;
    const uint32_t m_sub = lane >> 3;
    const uint32_t k_lane = lane & 7u;
    const uint32_t m = m0 + m_sub;
    if (m >= a.m_tokens || n >= a.n_rows) return;

    const bool k_major = (a.layout_flags & HIX2_MXFP_LAYOUT_N_MAJOR) == 0u;
    const uint32_t gs = a.group_size;
    const uint32_t groups = a.k_cols / gs;
    device const uint16_t* a_f16 = reinterpret_cast<device const uint16_t*>(a.a_va);
    device const uint8_t* b_q = reinterpret_cast<device const uint8_t*>(a.b_q_va);
    device const uint8_t* b_sc8 = reinterpret_cast<device const uint8_t*>(a.b_scale_va);
    device const uint16_t* b_sc16 = reinterpret_cast<device const uint16_t*>(a.b_scale_va);

    float acc = 0.0f;
    for (uint32_t g = k_lane; g < groups; g += 8u) {
        const uint64_t sidx = k_major ? (uint64_t(g) * a.n_rows + n) : (uint64_t(n) * groups + g);
        const uint32_t sraw = (a.scale_mode == HIX2_MXFP_SCALE_F16_GRP) ? uint32_t(b_sc16[sidx]) : uint32_t(b_sc8[sidx]);
        const float w_s = mxfp_scale_to_f32(a.scale_mode, sraw);
        float grp = 0.0f;
        for (uint32_t k = 0u; k < gs; ++k) {
            const uint32_t kc = g * gs + k;
            const uint8_t qb = k_major ? b_q[uint64_t(kc) * a.n_rows + n] : b_q[uint64_t(n) * a.k_cols + kc];
            grp = fma(hix2_h_bits2f(a_f16[uint64_t(m) * a.k_cols + kc]), mxfp_e4m3_to_f32(qb), grp);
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

kernel void hix2_mxfp8_w8a16_gemm(
    constant Hix2Mxfp8GemmArgs& a [[buffer(0)]],
    uint3 gid [[threadgroup_position_in_grid]],
    uint3 lid [[thread_position_in_threadgroup]]) {
    const uint32_t n0 = gid.x * 64u;
    const uint32_t m0 = gid.y * 32u;
    for (uint32_t idx = lid.x; idx < 32u * 64u; idx += 128u) {
        mxfp8_eval_tile(a, m0 + (idx >> 6), n0 + (idx & 63u));
    }
}
