// HIX2-KIR-METAL: HI2 v6.0 / v6.1 / v6.2 Metal 4 Compute Kernels
// Includes:
//   - FWHT-128 activation quantizer (dense + MoE router/clamped SwiGLU support)
//   - SIMD32 cooperative decode GEMV (`hix2_v6_gemv_a8`, dense + routed MoE)
//   - Two-pass prefill: `hix2_v6_decode_to_i8_{nosoa,soa}` + Metal 4 NAX `mpp::tensor_ops::matmul2d`
//     (`int8_t * int8_t -> int32_t`) with `simdgroup_half8x8` fallback
//   - Direct GEMM (`hix2_v6_gemm_a8`), split-K reduce, `mul_row_scale`, and `unrot_out_128`

#include "hix2_metal_hi2_v6.h"

#if defined(__METAL_VERSION__) && (__METAL_VERSION__ >= 400) && defined(__HAVE_TENSOR__)
#include <metal_tensor>
#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>
using namespace mpp::tensor_ops;
#define HIX2_HAS_NAX_TENSOR_OPS 1
#else
#define HIX2_HAS_NAX_TENSOR_OPS 0
#endif

constant uint32_t HIX2_PW_HASH_MUL = 2654435761u;
#ifndef HIX2_MOE_SKIP_EID
#define HIX2_MOE_SKIP_EID 0xFFFFFFFFu
#endif

static inline float hix2_pw_sign_f(uint32_t idx, uint32_t seed) {
    const uint32_t h = (seed ^ idx) * HIX2_PW_HASH_MUL;
    return ((h >> 31) != 0u) ? -1.0f : 1.0f;
}

static inline uint32_t hix2_pack_i8x4(float v0, float v1, float v2, float v3, float inv) {
    const int q0 = clamp(int(rint(v0 * inv)), -127, 127);
    const int q1 = clamp(int(rint(v1 * inv)), -127, 127);
    const int q2 = clamp(int(rint(v2 * inv)), -127, 127);
    const int q3 = clamp(int(rint(v3 * inv)), -127, 127);
    return (static_cast<uint32_t>(static_cast<uint8_t>(int8_t(q0)))) |
           (static_cast<uint32_t>(static_cast<uint8_t>(int8_t(q1))) << 8) |
           (static_cast<uint32_t>(static_cast<uint8_t>(int8_t(q2))) << 16) |
           (static_cast<uint32_t>(static_cast<uint8_t>(int8_t(q3))) << 24);
}

// ---------------------------------------------------------------------------
// 1. FWHT-128 (+ 256/512) Activation Quantizer -> int8 + float row_scale
//    Grid: (n_rows, 1, 1), Block: (256, 1, 1)
// ---------------------------------------------------------------------------
kernel void hix2_v5_fwht_quant_i8(
    constant Hix2FwhtQuantI8Args& a [[buffer(0)]],
    uint3 gid [[threadgroup_position_in_grid]],
    uint3 lid [[thread_position_in_threadgroup]]) {
    const uint32_t pid = gid.x;
    if (pid >= a.n_rows) return;

    const uint32_t tid = lid.x;
    const uint32_t wave = tid >> 5;
    const uint32_t lane = tid & 31u;
    const uint32_t xrow = (a.x_src_div > 1u) ? (pid / a.x_src_div) : pid;

    uint32_t col_off = a.col_off;
    uint32_t rot_in = a.rot_in;
    device const uint16_t* ics = reinterpret_cast<device const uint16_t*>(a.inv_col_scale_va);
    if (a.experts_desc_va != 0ull) {
        const uint32_t raw_eid = reinterpret_cast<device const uint32_t*>(a.router_ids_va)[pid];
        if (raw_eid == HIX2_MOE_SKIP_EID) return;
        const uint32_t eid = raw_eid % a.expert_mod;
        device const Hix2Hi2V6Desc* desc = &reinterpret_cast<device const Hix2Hi2V6Desc*>(a.experts_desc_va)[eid];
        col_off = desc->col_off;
        rot_in = static_cast<uint32_t>(desc->rot_in);
    }

    device const uint16_t* x_ptr = reinterpret_cast<device const uint16_t*>(a.x_va);
    device int8_t* out_i8 = reinterpret_cast<device int8_t*>(a.out_i8_va) + uint64_t(pid) * a.k_cols;
    device float* out_sc = reinterpret_cast<device float*>(a.out_sc_va);

    threadgroup float s_fwht[8][128];
    threadgroup float s_red[8];
    threadgroup float s_rot512[512];

    const uint32_t tiles = a.k_cols >> 7;
    const float fwht128_norm = 1.0f / sqrt(128.0f);

    // Pass 1: compute max abs across all tiles after FWHT(+rot_in)
    float local_am = 0.0f;
    if (rot_in <= 128u) {
        for (uint32_t t = wave; t < tiles; t += 8u) {
            const uint32_t base_c = t * 128u;
            if (a.swiglu_mode == HIX2_ACT_SWIGLU_NONE && ics == nullptr) {
                const uint2 x_pk = *reinterpret_cast<device const uint2*>(x_ptr + uint64_t(xrow) * a.k_cols + base_c + lane * 4u);
                float f0, f1, f2, f3;
                hix2_unpack_h2_word(x_pk.x, f0, f1);
                hix2_unpack_h2_word(x_pk.y, f2, f3);
                const uint32_t col0 = base_c + lane * 4u;
                s_fwht[wave][lane * 4u + 0u] = f0 * hix2_pw_sign_f(col_off + col0 + 0u, a.seed);
                s_fwht[wave][lane * 4u + 1u] = f1 * hix2_pw_sign_f(col_off + col0 + 1u, a.seed);
                s_fwht[wave][lane * 4u + 2u] = f2 * hix2_pw_sign_f(col_off + col0 + 2u, a.seed);
                s_fwht[wave][lane * 4u + 3u] = f3 * hix2_pw_sign_f(col_off + col0 + 3u, a.seed);
            } else {
                #pragma unroll
                for (uint32_t p = 0u; p < 4u; ++p) {
                    const uint32_t idx = lane * 4u + p;
                    const uint32_t col = base_c + idx;
                    float v = 0.0f;
                    if (a.swiglu_mode == HIX2_ACT_SWIGLU_NONE) {
                        v = hix2_h_bits2f(x_ptr[uint64_t(xrow) * a.k_cols + col]);
                    } else {
                        const uint64_t row_off = uint64_t(xrow) * (2u * a.k_cols);
                        float g = hix2_h_bits2f(x_ptr[row_off + col]);
                        float u = hix2_h_bits2f(x_ptr[row_off + a.k_cols + col]);
                        if (a.swiglu_mode == HIX2_ACT_SWIGLU_SOFTCAPPED) {
                            if (a.gate_cap > 0.0f) g = min(g, a.gate_cap);
                            if (a.up_cap > 0.0f) u = clamp(u, -a.up_cap, a.up_cap);
                        }
                        v = hix2_silu_f32(g) * u;
                    }
                    if (ics != nullptr) v *= hix2_h_bits2f(ics[col]);
                    s_fwht[wave][idx] = v * hix2_pw_sign_f(col_off + col, a.seed);
                }
            }
            simdgroup_barrier(mem_flags::mem_threadgroup);
            for (uint32_t span = 1u; span < 128u; span <<= 1) {
                for (uint32_t k = lane; k < 64u; k += 32u) {
                    const uint32_t i0 = (k / span) * (span * 2u) + (k & (span - 1u));
                    const uint32_t i1 = i0 + span;
                    const float a0 = s_fwht[wave][i0];
                    const float b0 = s_fwht[wave][i1];
                    s_fwht[wave][i0] = a0 + b0;
                    s_fwht[wave][i1] = a0 - b0;
                }
                simdgroup_barrier(mem_flags::mem_threadgroup);
            }
            #pragma unroll
            for (uint32_t p = 0u; p < 4u; ++p) {
                const float r = s_fwht[wave][lane * 4u + p] * fwht128_norm;
                local_am = fmax(local_am, fabs(r));
            }
        }
    } else {
        const float fwht_r_norm = rsqrt(float(rot_in));
        for (uint32_t blk = 0u; blk < a.k_cols; blk += rot_in) {
            for (uint32_t i = tid; i < rot_in; i += 256u) {
                const uint32_t col = blk + i;
                float v = hix2_h_bits2f(x_ptr[uint64_t(xrow) * a.k_cols + col]);
                if (ics != nullptr) v *= hix2_h_bits2f(ics[col]);
                s_rot512[i] = v * hix2_pw_sign_f(col_off + col, a.seed);
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            for (uint32_t span = 1u; span < rot_in; span <<= 1) {
                for (uint32_t k = tid; k < (rot_in >> 1); k += 256u) {
                    const uint32_t i0 = (k / span) * (span * 2u) + (k & (span - 1u));
                    const uint32_t i1 = i0 + span;
                    const float a0 = s_rot512[i0];
                    const float b0 = s_rot512[i1];
                    s_rot512[i0] = a0 + b0;
                    s_rot512[i1] = a0 - b0;
                }
                threadgroup_barrier(mem_flags::mem_threadgroup);
            }
            for (uint32_t i = tid; i < rot_in; i += 256u) {
                local_am = fmax(local_am, fabs(s_rot512[i] * fwht_r_norm));
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
    }

    // Reduce block max
    local_am = simd_max(local_am);
    if (lane == 0u) s_red[wave] = local_am;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float tok_am = 0.0f;
    for (uint32_t w = 0u; w < 8u; ++w) tok_am = fmax(tok_am, s_red[w]);
    const float inv = (tok_am > 0.0f) ? (127.0f / tok_am) : 0.0f;
    if (tid == 0u) out_sc[pid] = tok_am * (1.0f / 127.0f);

    // Pass 2: quantize and write out_i8
    if (rot_in <= 128u) {
        for (uint32_t t = wave; t < tiles; t += 8u) {
            const uint32_t base_c = t * 128u;
            if (a.swiglu_mode == HIX2_ACT_SWIGLU_NONE && ics == nullptr) {
                const uint2 x_pk = *reinterpret_cast<device const uint2*>(x_ptr + uint64_t(xrow) * a.k_cols + base_c + lane * 4u);
                float f0, f1, f2, f3;
                hix2_unpack_h2_word(x_pk.x, f0, f1);
                hix2_unpack_h2_word(x_pk.y, f2, f3);
                const uint32_t col0 = base_c + lane * 4u;
                s_fwht[wave][lane * 4u + 0u] = f0 * hix2_pw_sign_f(col_off + col0 + 0u, a.seed);
                s_fwht[wave][lane * 4u + 1u] = f1 * hix2_pw_sign_f(col_off + col0 + 1u, a.seed);
                s_fwht[wave][lane * 4u + 2u] = f2 * hix2_pw_sign_f(col_off + col0 + 2u, a.seed);
                s_fwht[wave][lane * 4u + 3u] = f3 * hix2_pw_sign_f(col_off + col0 + 3u, a.seed);
            } else {
                #pragma unroll
                for (uint32_t p = 0u; p < 4u; ++p) {
                    const uint32_t idx = lane * 4u + p;
                    const uint32_t col = base_c + idx;
                    float v = 0.0f;
                    if (a.swiglu_mode == HIX2_ACT_SWIGLU_NONE) {
                        v = hix2_h_bits2f(x_ptr[uint64_t(xrow) * a.k_cols + col]);
                    } else {
                        const uint64_t row_off = uint64_t(xrow) * (2u * a.k_cols);
                        float g = hix2_h_bits2f(x_ptr[row_off + col]);
                        float u = hix2_h_bits2f(x_ptr[row_off + a.k_cols + col]);
                        if (a.swiglu_mode == HIX2_ACT_SWIGLU_SOFTCAPPED) {
                            if (a.gate_cap > 0.0f) g = min(g, a.gate_cap);
                            if (a.up_cap > 0.0f) u = clamp(u, -a.up_cap, a.up_cap);
                        }
                        v = hix2_silu_f32(g) * u;
                    }
                    if (ics != nullptr) v *= hix2_h_bits2f(ics[col]);
                    s_fwht[wave][idx] = v * hix2_pw_sign_f(col_off + col, a.seed);
                }
            }
            simdgroup_barrier(mem_flags::mem_threadgroup);
            for (uint32_t span = 1u; span < 128u; span <<= 1) {
                for (uint32_t k = lane; k < 64u; k += 32u) {
                    const uint32_t i0 = (k / span) * (span * 2u) + (k & (span - 1u));
                    const uint32_t i1 = i0 + span;
                    const float a0 = s_fwht[wave][i0];
                    const float b0 = s_fwht[wave][i1];
                    s_fwht[wave][i0] = a0 + b0;
                    s_fwht[wave][i1] = a0 - b0;
                }
                simdgroup_barrier(mem_flags::mem_threadgroup);
            }
            const uint32_t pk = hix2_pack_i8x4(
                s_fwht[wave][lane * 4u + 0u] * fwht128_norm,
                s_fwht[wave][lane * 4u + 1u] * fwht128_norm,
                s_fwht[wave][lane * 4u + 2u] * fwht128_norm,
                s_fwht[wave][lane * 4u + 3u] * fwht128_norm,
                inv);
            *reinterpret_cast<device uint32_t*>(out_i8 + base_c + lane * 4u) = pk;
        }
    } else {
        const float fwht_r_norm = rsqrt(float(rot_in));
        for (uint32_t blk = 0u; blk < a.k_cols; blk += rot_in) {
            for (uint32_t i = tid; i < rot_in; i += 256u) {
                const uint32_t col = blk + i;
                float v = hix2_h_bits2f(x_ptr[uint64_t(xrow) * a.k_cols + col]);
                if (ics != nullptr) v *= hix2_h_bits2f(ics[col]);
                s_rot512[i] = v * hix2_pw_sign_f(col_off + col, a.seed);
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            for (uint32_t span = 1u; span < rot_in; span <<= 1) {
                for (uint32_t k = tid; k < (rot_in >> 1); k += 256u) {
                    const uint32_t i0 = (k / span) * (span * 2u) + (k & (span - 1u));
                    const uint32_t i1 = i0 + span;
                    const float a0 = s_rot512[i0];
                    const float b0 = s_rot512[i1];
                    s_rot512[i0] = a0 + b0;
                    s_rot512[i1] = a0 - b0;
                }
                threadgroup_barrier(mem_flags::mem_threadgroup);
            }
            for (uint32_t i = tid; i < rot_in; i += 256u) {
                const float r = s_rot512[i] * fwht_r_norm;
                out_i8[blk + i] = int8_t(clamp(int(rint(r * inv)), -127, 127));
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
    }
}

// ---------------------------------------------------------------------------
// 2. SIMD32 Cooperative Decode GEMV (`hix2_v6_gemv_a8`)
//    Grid: (ceil(R/16), M, 1), Block: (64, 1, 1) -> 2 SIMDgroups share K!
// ---------------------------------------------------------------------------
kernel void hix2_v6_gemv_a8(
    constant Hix2V5GemvA8Args& a [[buffer(0)]],
    uint3 gid [[threadgroup_position_in_grid]],
    uint3 lid [[thread_position_in_threadgroup]]) {
    const uint32_t rt = gid.x;
    const uint32_t m_idx = gid.y;
    if (m_idx >= a.m_tokens) return;

    uint32_t eid = 0u;
    if (a.router_ids_va != 0ull) {
        const uint32_t raw_eid = reinterpret_cast<device const uint32_t*>(a.router_ids_va)[m_idx];
        if (raw_eid == HIX2_MOE_SKIP_EID) return;
        eid = raw_eid % a.expert_mod;
    } else if (a.expert_mod > 1u) {
        eid = m_idx % a.expert_mod;
    }

    device const Hix2Hi2V6Desc* desc = &reinterpret_cast<device const Hix2Hi2V6Desc*>(a.desc_va)[eid];
    const uint32_t R = desc->r_total;
    const uint32_t K = desc->k_cols;
    if (rt * 16u >= R) return;

    const uint32_t tid = lid.x;
    const uint32_t wave = tid >> 5;
    const uint32_t lane = tid & 31u;
    const uint32_t row_in_tile = lane >> 1;
    const uint32_t half_in_row = lane & 1u;
    const uint32_t r_abs = rt * 16u + row_in_tile;

    const uint32_t xrow = (a.x_src_div > 1u) ? (m_idx / a.x_src_div) : m_idx;
    device const uint32_t* x_u32 = reinterpret_cast<device const uint32_t*>(
        reinterpret_cast<device const int8_t*>(a.x_i8_va) + uint64_t(xrow) * K);
    const float x_sc = reinterpret_cast<device const float*>(a.x_sc_va)[xrow];

    const bool is_soa = (desc->flags & HIX2_HI2V6_FLAG_SOA) != 0u;
    const bool apply_rs = (desc->flags & HIX2_HI2V6_FLAG_APPLY_RS) != 0u;
    const bool has_blk = (desc->blk_scale_va != 0ull) && (desc->blk_k > 0u);
    const uint32_t n_kt = K >> 4;
    const uint32_t tiles_per_blk = has_blk ? (desc->blk_k >> 4) : 0u;
    const uint32_t n_blk = has_blk ? (K / desc->blk_k) : 0u;

    device const uint32_t* codes = reinterpret_cast<device const uint32_t*>(desc->codes_va);
    device const uint32_t* tile_off = reinterpret_cast<device const uint32_t*>(desc->tile_off_va);
    device const uint8_t* tile_cid = reinterpret_cast<device const uint8_t*>(desc->tile_cid_va);
    device const uint16_t* blk_sc = reinterpret_cast<device const uint16_t*>(desc->blk_scale_va);

    threadgroup float s_acc[2][16];
    float f_acc = 0.0f;
    int32_t blk_acc = 0;

    for (uint32_t kt = wave; kt < n_kt; kt += 2u) {
        const uint32_t x0 = x_u32[kt * 4u + half_in_row * 2u + 0u];
        const uint32_t x1 = x_u32[kt * 4u + half_in_row * 2u + 1u];

        const uint32_t tile_idx = rt * n_kt + kt;
        const int cid = is_soa ? desc->uniform_cid : static_cast<int>(tile_cid[tile_idx]);
        device const uint32_t* tile_ptr = is_soa
            ? (codes + (uint64_t(rt) * desc->n_words) * n_kt + kt)
            : (codes + tile_off[tile_idx]);
        const uint64_t stride = is_soa ? uint64_t(n_kt) : 1ull;

        uint32_t q0 = 0u, q1 = 0u;
        hix2_v6_decode_tile_coop_w32(desc, tile_ptr, stride, cid, lane, q0, q1);
        int32_t d = hix2_dot_i8x4(q0, x0, 0);
        d = hix2_dot_i8x4(q1, x1, d);
        if (has_blk) {
            const uint32_t blk_idx = kt / tiles_per_blk;
            const float bs = hix2_h_bits2f(blk_sc[uint64_t(r_abs) * n_blk + blk_idx]);
            f_acc = fma(float(d), bs, f_acc);
        } else {
            blk_acc += d;
        }
    }

    const float wave_val = has_blk ? f_acc : float(blk_acc);
    const float pair_sum = wave_val + simd_shuffle_xor(wave_val, 1u);
    if (half_in_row == 0u) s_acc[wave][row_in_tile] = pair_sum;
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (tid < 16u) {
        const uint32_t out_r = rt * 16u + tid;
        if (out_r < R) {
            const float rs = apply_rs ? reinterpret_cast<device const float*>(desc->row_scale_va)[out_r] : 1.0f;
            const float y = (s_acc[0][tid] + s_acc[1][tid]) * x_sc * rs;
            const uint64_t out_idx = uint64_t(m_idx) * a.out_stride + out_r;
            if (a.out_f32 != 0u) reinterpret_cast<device float*>(a.out_va)[out_idx] = y;
            else reinterpret_cast<device uint16_t*>(a.out_va)[out_idx] = hix2_f2h_bits(y);
        }
    }
}

// High-occupancy 8-SIMDgroup (256-thread) HI2 v6 GEMV with uint2 activation loads.
// Grid: (ceil(R/16), m_tokens, 1), Block: (256, 1, 1)
kernel void hix2_v6_gemv_a8_sk8(
    constant Hix2V5GemvA8Args& a [[buffer(0)]],
    uint3 gid [[threadgroup_position_in_grid]],
    uint3 lid [[thread_position_in_threadgroup]]) {
    const uint32_t rt = gid.x;
    const uint32_t m_idx = gid.y;
    if (m_idx >= a.m_tokens) return;

    uint32_t eid = 0u;
    if (a.router_ids_va != 0ull) {
        const uint32_t raw_eid = reinterpret_cast<device const uint32_t*>(a.router_ids_va)[m_idx];
        if (raw_eid == HIX2_MOE_SKIP_EID) return;
        eid = raw_eid % a.expert_mod;
    } else if (a.expert_mod > 1u) {
        eid = m_idx % a.expert_mod;
    }

    device const Hix2Hi2V6Desc* desc = &reinterpret_cast<device const Hix2Hi2V6Desc*>(a.desc_va)[eid];
    const uint32_t R = desc->r_total;
    const uint32_t K = desc->k_cols;
    if (rt * 16u >= R) return;

    const uint32_t tid = lid.x;
    const uint32_t wave = tid >> 5;
    const uint32_t lane = tid & 31u;
    const uint32_t row_in_tile = lane >> 1;
    const uint32_t half_in_row = lane & 1u;
    const uint32_t r_abs = rt * 16u + row_in_tile;

    const uint32_t xrow = (a.x_src_div > 1u) ? (m_idx / a.x_src_div) : m_idx;
    device const uint32_t* x_u32 = reinterpret_cast<device const uint32_t*>(
        reinterpret_cast<device const int8_t*>(a.x_i8_va) + uint64_t(xrow) * K);
    const float x_sc = reinterpret_cast<device const float*>(a.x_sc_va)[xrow];

    const bool is_soa = (desc->flags & HIX2_HI2V6_FLAG_SOA) != 0u;
    const bool apply_rs = (desc->flags & HIX2_HI2V6_FLAG_APPLY_RS) != 0u;
    const bool has_blk = (desc->blk_scale_va != 0ull) && (desc->blk_k > 0u);
    const uint32_t n_kt = K >> 4;
    const uint32_t tiles_per_blk = has_blk ? (desc->blk_k >> 4) : 0u;
    const uint32_t n_blk = has_blk ? (K / desc->blk_k) : 0u;

    device const uint32_t* codes = reinterpret_cast<device const uint32_t*>(desc->codes_va);
    device const uint32_t* tile_off = reinterpret_cast<device const uint32_t*>(desc->tile_off_va);
    device const uint8_t* tile_cid = reinterpret_cast<device const uint8_t*>(desc->tile_cid_va);
    device const uint16_t* blk_sc = reinterpret_cast<device const uint16_t*>(desc->blk_scale_va);

    threadgroup float s_acc[8][16];
    float f_acc = 0.0f;
    int32_t blk_acc = 0;

    for (uint32_t kt = wave; kt < n_kt; kt += 8u) {
        const uint2 x01 = *reinterpret_cast<device const uint2*>(x_u32 + kt * 4u + half_in_row * 2u);

        const uint32_t tile_idx = rt * n_kt + kt;
        const int cid = is_soa ? desc->uniform_cid : static_cast<int>(tile_cid[tile_idx]);
        device const uint32_t* tile_ptr = is_soa
            ? (codes + (uint64_t(rt) * desc->n_words) * n_kt + kt)
            : (codes + tile_off[tile_idx]);
        const uint64_t stride = is_soa ? uint64_t(n_kt) : 1ull;

        uint32_t q0 = 0u, q1 = 0u;
        hix2_v6_decode_tile_coop_w32(desc, tile_ptr, stride, cid, lane, q0, q1);
        int32_t d = hix2_dot_i8x4(q0, x01.x, 0);
        d = hix2_dot_i8x4(q1, x01.y, d);
        if (has_blk) {
            const uint32_t blk_idx = kt / tiles_per_blk;
            const float bs = hix2_h_bits2f(blk_sc[uint64_t(r_abs) * n_blk + blk_idx]);
            f_acc = fma(float(d), bs, f_acc);
        } else {
            blk_acc += d;
        }
    }

    const float wave_val = has_blk ? f_acc : float(blk_acc);
    const float pair_sum = wave_val + simd_shuffle_xor(wave_val, 1u);
    if (half_in_row == 0u) s_acc[wave][row_in_tile] = pair_sum;
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (tid < 16u) {
        const uint32_t out_r = rt * 16u + tid;
        if (out_r < R) {
            const float rs = apply_rs ? reinterpret_cast<device const float*>(desc->row_scale_va)[out_r] : 1.0f;
            float sum = 0.0f;
            #pragma unroll
            for (uint32_t w = 0u; w < 8u; ++w) sum += s_acc[w][tid];
            const float y = sum * x_sc * rs;
            const uint64_t out_idx = uint64_t(m_idx) * a.out_stride + out_r;
            if (a.out_f32 != 0u) reinterpret_cast<device float*>(a.out_va)[out_idx] = y;
            else reinterpret_cast<device uint16_t*>(a.out_va)[out_idx] = hix2_f2h_bits(y);
        }
    }
}

// 16-SIMDgroup (512-thread) HI2 v6 GEMV for high-latency K hiding on Apple Silicon.
// Grid: (ceil(R/16), m_tokens, 1), Block: (512, 1, 1)
kernel void hix2_v6_gemv_a8_sk16(
    constant Hix2V5GemvA8Args& a [[buffer(0)]],
    uint3 gid [[threadgroup_position_in_grid]],
    uint3 lid [[thread_position_in_threadgroup]]) {
    const uint32_t rt = gid.x;
    const uint32_t m_idx = gid.y;
    if (m_idx >= a.m_tokens) return;

    uint32_t eid = 0u;
    if (a.router_ids_va != 0ull) {
        const uint32_t raw_eid = reinterpret_cast<device const uint32_t*>(a.router_ids_va)[m_idx];
        if (raw_eid == HIX2_MOE_SKIP_EID) return;
        eid = raw_eid % a.expert_mod;
    } else if (a.expert_mod > 1u) {
        eid = m_idx % a.expert_mod;
    }

    device const Hix2Hi2V6Desc* desc = &reinterpret_cast<device const Hix2Hi2V6Desc*>(a.desc_va)[eid];
    const uint32_t R = desc->r_total;
    const uint32_t K = desc->k_cols;
    if (rt * 16u >= R) return;

    const uint32_t tid = lid.x;
    const uint32_t wave = tid >> 5;
    const uint32_t lane = tid & 31u;
    const uint32_t row_in_tile = lane >> 1;
    const uint32_t half_in_row = lane & 1u;
    const uint32_t r_abs = rt * 16u + row_in_tile;

    const uint32_t xrow = (a.x_src_div > 1u) ? (m_idx / a.x_src_div) : m_idx;
    device const uint32_t* x_u32 = reinterpret_cast<device const uint32_t*>(
        reinterpret_cast<device const int8_t*>(a.x_i8_va) + uint64_t(xrow) * K);
    const float x_sc = reinterpret_cast<device const float*>(a.x_sc_va)[xrow];

    const bool is_soa = (desc->flags & HIX2_HI2V6_FLAG_SOA) != 0u;
    const bool apply_rs = (desc->flags & HIX2_HI2V6_FLAG_APPLY_RS) != 0u;
    const bool has_blk = (desc->blk_scale_va != 0ull) && (desc->blk_k > 0u);
    const uint32_t n_kt = K >> 4;
    const uint32_t tiles_per_blk = has_blk ? (desc->blk_k >> 4) : 0u;
    const uint32_t n_blk = has_blk ? (K / desc->blk_k) : 0u;

    device const uint32_t* codes = reinterpret_cast<device const uint32_t*>(desc->codes_va);
    device const uint32_t* tile_off = reinterpret_cast<device const uint32_t*>(desc->tile_off_va);
    device const uint8_t* tile_cid = reinterpret_cast<device const uint8_t*>(desc->tile_cid_va);
    device const uint16_t* blk_sc = reinterpret_cast<device const uint16_t*>(desc->blk_scale_va);

    threadgroup float s_acc[16][16];
    float f_acc = 0.0f;
    int32_t blk_acc = 0;

    for (uint32_t kt = wave; kt < n_kt; kt += 16u) {
        const uint2 x01 = *reinterpret_cast<device const uint2*>(x_u32 + kt * 4u + half_in_row * 2u);
        const uint32_t tile_idx = rt * n_kt + kt;
        const int cid = is_soa ? desc->uniform_cid : static_cast<int>(tile_cid[tile_idx]);
        device const uint32_t* tile_ptr = is_soa
            ? (codes + (uint64_t(rt) * desc->n_words) * n_kt + kt)
            : (codes + tile_off[tile_idx]);
        const uint64_t stride = is_soa ? uint64_t(n_kt) : 1ull;

        uint32_t q0 = 0u, q1 = 0u;
        hix2_v6_decode_tile_coop_w32(desc, tile_ptr, stride, cid, lane, q0, q1);
        int32_t d = hix2_dot_i8x4(q0, x01.x, 0);
        d = hix2_dot_i8x4(q1, x01.y, d);
        if (has_blk) {
            const uint32_t blk_idx = kt / tiles_per_blk;
            const float bs = hix2_h_bits2f(blk_sc[uint64_t(r_abs) * n_blk + blk_idx]);
            f_acc = fma(float(d), bs, f_acc);
        } else {
            blk_acc += d;
        }
    }

    const float wave_val = has_blk ? f_acc : float(blk_acc);
    const float pair_sum = wave_val + simd_shuffle_xor(wave_val, 1u);
    if (half_in_row == 0u) s_acc[wave][row_in_tile] = pair_sum;
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (tid < 16u) {
        const uint32_t out_r = rt * 16u + tid;
        if (out_r < R) {
            const float rs = apply_rs ? reinterpret_cast<device const float*>(desc->row_scale_va)[out_r] : 1.0f;
            float sum = 0.0f;
            #pragma unroll
            for (uint32_t w = 0u; w < 16u; ++w) sum += s_acc[w][tid];
            const float y = sum * x_sc * rs;
            const uint64_t out_idx = uint64_t(m_idx) * a.out_stride + out_r;
            if (a.out_f32 != 0u) reinterpret_cast<device float*>(a.out_va)[out_idx] = y;
            else reinterpret_cast<device uint16_t*>(a.out_va)[out_idx] = hix2_f2h_bits(y);
        }
    }
}

// Batched multi-token (1 <= m_tokens <= 8) HI2 v6 A8 SK16 GEMV for speculative verification:
// reads & decodes compressed HI2 v6 tiles ONCE across up to 8 tokens! Grid: (ceil(R/16), 1, 1), Block: (512, 1, 1)
kernel void hix2_v6_gemv_a8_sk16_m8(
    constant Hix2V5GemvA8Args& a [[buffer(0)]],
    uint3 gid [[threadgroup_position_in_grid]],
    uint3 lid [[thread_position_in_threadgroup]]) {
    const uint32_t rt = gid.x;
    const uint32_t m_cnt = min(a.m_tokens, 8u);
    if (m_cnt == 0u) return;

    device const Hix2Hi2V6Desc* desc = &reinterpret_cast<device const Hix2Hi2V6Desc*>(a.desc_va)[0];
    const uint32_t R = desc->r_total;
    const uint32_t K = desc->k_cols;
    if (rt * 16u >= R) return;

    const uint32_t tid = lid.x;
    const uint32_t wave = tid >> 5;
    const uint32_t lane = tid & 31u;
    const uint32_t row_in_tile = lane >> 1;
    const uint32_t half_in_row = lane & 1u;
    const uint32_t r_abs = rt * 16u + row_in_tile;

    const bool is_soa = (desc->flags & HIX2_HI2V6_FLAG_SOA) != 0u;
    const bool apply_rs = (desc->flags & HIX2_HI2V6_FLAG_APPLY_RS) != 0u;
    const bool has_blk = (desc->blk_scale_va != 0ull) && (desc->blk_k > 0u);
    const uint32_t n_kt = K >> 4;
    const uint32_t tiles_per_blk = has_blk ? (desc->blk_k >> 4) : 0u;
    const uint32_t n_blk = has_blk ? (K / desc->blk_k) : 0u;

    device const uint32_t* codes = reinterpret_cast<device const uint32_t*>(desc->codes_va);
    device const uint32_t* tile_off = reinterpret_cast<device const uint32_t*>(desc->tile_off_va);
    device const uint8_t* tile_cid = reinterpret_cast<device const uint8_t*>(desc->tile_cid_va);
    device const uint16_t* blk_sc = reinterpret_cast<device const uint16_t*>(desc->blk_scale_va);
    device const int8_t* x_base = reinterpret_cast<device const int8_t*>(a.x_i8_va);
    device const float* x_scs = reinterpret_cast<device const float*>(a.x_sc_va);

    threadgroup float s_acc[8][16][16];
    float f_acc[8] = { 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f };
    int32_t blk_acc[8] = { 0, 0, 0, 0, 0, 0, 0, 0 };

    for (uint32_t kt = wave; kt < n_kt; kt += 16u) {
        const uint32_t tile_idx = rt * n_kt + kt;
        const int cid = is_soa ? desc->uniform_cid : static_cast<int>(tile_cid[tile_idx]);
        device const uint32_t* tile_ptr = is_soa
            ? (codes + (uint64_t(rt) * desc->n_words) * n_kt + kt)
            : (codes + tile_off[tile_idx]);
        const uint64_t stride = is_soa ? uint64_t(n_kt) : 1ull;

        uint32_t q0 = 0u, q1 = 0u;
        hix2_v6_decode_tile_coop_w32(desc, tile_ptr, stride, cid, lane, q0, q1);
        const float bs = (has_blk && r_abs < R)
            ? hix2_h_bits2f(blk_sc[uint64_t(r_abs) * n_blk + (kt / tiles_per_blk)])
            : 1.0f;

        for (uint32_t m = 0u; m < m_cnt; ++m) {
            device const uint32_t* x_u32 = reinterpret_cast<device const uint32_t*>(x_base + uint64_t(m) * K);
            const uint2 x01 = *reinterpret_cast<device const uint2*>(x_u32 + kt * 4u + half_in_row * 2u);
            int32_t d = hix2_dot_i8x4(q0, x01.x, 0);
            d = hix2_dot_i8x4(q1, x01.y, d);
            if (has_blk) f_acc[m] = fma(float(d), bs, f_acc[m]);
            else blk_acc[m] += d;
        }
    }

    for (uint32_t m = 0u; m < m_cnt; ++m) {
        const float wave_val = has_blk ? f_acc[m] : float(blk_acc[m]);
        const float pair_sum = wave_val + simd_shuffle_xor(wave_val, 1u);
        if (half_in_row == 0u) s_acc[m][wave][row_in_tile] = pair_sum;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (tid < 16u) {
        const uint32_t out_r = rt * 16u + tid;
        if (out_r < R) {
            const float rs = apply_rs ? reinterpret_cast<device const float*>(desc->row_scale_va)[out_r] : 1.0f;
            for (uint32_t m = 0u; m < m_cnt; ++m) {
                float sum = 0.0f;
                #pragma unroll
                for (uint32_t w = 0u; w < 16u; ++w) sum += s_acc[m][w][tid];
                const float y = sum * x_scs[m] * rs;
                const uint64_t out_idx = uint64_t(m) * a.out_stride + out_r;
                if (a.out_f32 != 0u) reinterpret_cast<device float*>(a.out_va)[out_idx] = y;
                else reinterpret_cast<device uint16_t*>(a.out_va)[out_idx] = hix2_f2h_bits(y);
            }
        }
    }
}

// Bucketed multi-token grouped MoE GEMV: decodes each active expert's weight tiles ONCE
// across chunks of up to 16 tokens assigned to that expert (`threadgroup` pointer cache).
// Grid: (ceil(R/16), min(pairs, n_experts), 1), Block: (256, 1, 1)
kernel void hix2_v6_gemv_a8_bucketed(
    constant Hix2V6BucketGemvArgs& a [[buffer(0)]],
    uint3 gid [[threadgroup_position_in_grid]],
    uint3 lid [[thread_position_in_threadgroup]]) {
    const uint32_t rt = gid.x;
    const uint32_t u = gid.y;
    if (u >= a.max_active_u) return;

    device const uint32_t* act_offs = reinterpret_cast<device const uint32_t*>(a.active_offs_va);
    const uint32_t start = act_offs[u * 2u + 0u];
    const uint32_t cnt = act_offs[u * 2u + 1u];
    if (cnt == 0u) return;

    const uint32_t eid = reinterpret_cast<device const uint32_t*>(a.active_eids_va)[u] % a.expert_mod;
    device const Hix2Hi2V6Desc* desc = &reinterpret_cast<device const Hix2Hi2V6Desc*>(a.desc_va)[eid];
    const uint32_t R = desc->r_total;
    const uint32_t K = desc->k_cols;
    if (rt * 16u >= R) return;

    const uint32_t tid = lid.x;
    const uint32_t wave = tid >> 5;
    const uint32_t lane = tid & 31u;
    const uint32_t row_in_tile = lane >> 1;
    const uint32_t half_in_row = lane & 1u;
    const uint32_t r_abs = rt * 16u + row_in_tile;

    const bool is_soa = (desc->flags & HIX2_HI2V6_FLAG_SOA) != 0u;
    const bool apply_rs = (desc->flags & HIX2_HI2V6_FLAG_APPLY_RS) != 0u;
    const bool has_blk = (desc->blk_scale_va != 0ull) && (desc->blk_k > 0u);
    const uint32_t n_kt = K >> 4;
    const uint32_t tiles_per_blk = has_blk ? (desc->blk_k >> 4) : 0u;
    const uint32_t n_blk = has_blk ? (K / desc->blk_k) : 0u;

    device const uint32_t* codes = reinterpret_cast<device const uint32_t*>(desc->codes_va);
    device const uint32_t* tile_off = reinterpret_cast<device const uint32_t*>(desc->tile_off_va);
    device const uint8_t* tile_cid = reinterpret_cast<device const uint8_t*>(desc->tile_cid_va);
    device const uint16_t* blk_sc = reinterpret_cast<device const uint16_t*>(desc->blk_scale_va);
    device const uint32_t* sorted_pairs = reinterpret_cast<device const uint32_t*>(a.sorted_pairs_va);
    device const int8_t* x_base = reinterpret_cast<device const int8_t*>(a.x_i8_va);
    device const float* x_scs = reinterpret_cast<device const float*>(a.x_sc_va);

    threadgroup uint32_t s_pair[16];
    threadgroup uint64_t s_xrow[16];
    threadgroup float s_xsc[16];
    threadgroup float s_acc[8][16][16];

    for (uint32_t base_p = 0u; base_p < cnt; base_p += 16u) {
        const uint32_t c_n = min(16u, cnt - base_p);
        if (tid < c_n) {
            const uint32_t p = sorted_pairs[start + base_p + tid];
            const uint32_t xrow = (a.x_src_div > 1u) ? (p / a.x_src_div) : p;
            s_pair[tid] = p;
            s_xrow[tid] = uint64_t(xrow) * K;
            s_xsc[tid] = x_scs[xrow];
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        if (!has_blk) {
            int32_t blk_acc[16];
            #pragma unroll
            for (uint32_t c = 0u; c < 16u; ++c) blk_acc[c] = 0;

            for (uint32_t kt = wave; kt < n_kt; kt += 8u) {
                const uint32_t tile_idx = rt * n_kt + kt;
                const int cid = is_soa ? desc->uniform_cid : static_cast<int>(tile_cid[tile_idx]);
                device const uint32_t* tile_ptr = is_soa
                    ? (codes + (uint64_t(rt) * desc->n_words) * n_kt + kt)
                    : (codes + tile_off[tile_idx]);
                const uint64_t stride = is_soa ? uint64_t(n_kt) : 1ull;

                uint32_t q0 = 0u, q1 = 0u;
                hix2_v6_decode_tile_coop_w32(desc, tile_ptr, stride, cid, lane, q0, q1);
                const uint64_t x_k_off = (uint64_t(kt) * 4u + half_in_row * 2u) * 4ull;
                for (uint32_t c = 0u; c < c_n; ++c) {
                    const uint2 x01 = *reinterpret_cast<device const uint2*>(x_base + s_xrow[c] + x_k_off);
                    blk_acc[c] = hix2_dot_i8x4(q0, x01.x, blk_acc[c]);
                    blk_acc[c] = hix2_dot_i8x4(q1, x01.y, blk_acc[c]);
                }
            }
            for (uint32_t c = 0u; c < c_n; ++c) {
                const float wv = float(blk_acc[c]);
                const float pair_sum = wv + simd_shuffle_xor(wv, 1u);
                if (half_in_row == 0u) s_acc[wave][c][row_in_tile] = pair_sum;
            }
        } else {
            float f_acc[16];
            #pragma unroll
            for (uint32_t c = 0u; c < 16u; ++c) f_acc[c] = 0.0f;

            for (uint32_t kt = wave; kt < n_kt; kt += 8u) {
                const uint32_t tile_idx = rt * n_kt + kt;
                const int cid = is_soa ? desc->uniform_cid : static_cast<int>(tile_cid[tile_idx]);
                device const uint32_t* tile_ptr = is_soa
                    ? (codes + (uint64_t(rt) * desc->n_words) * n_kt + kt)
                    : (codes + tile_off[tile_idx]);
                const uint64_t stride = is_soa ? uint64_t(n_kt) : 1ull;

                uint32_t q0 = 0u, q1 = 0u;
                hix2_v6_decode_tile_coop_w32(desc, tile_ptr, stride, cid, lane, q0, q1);
                const float bs = hix2_h_bits2f(blk_sc[uint64_t(r_abs) * n_blk + (kt / tiles_per_blk)]);
                const uint64_t x_k_off = (uint64_t(kt) * 4u + half_in_row * 2u) * 4ull;
                for (uint32_t c = 0u; c < c_n; ++c) {
                    const uint2 x01 = *reinterpret_cast<device const uint2*>(x_base + s_xrow[c] + x_k_off);
                    int32_t d = hix2_dot_i8x4(q0, x01.x, 0);
                    d = hix2_dot_i8x4(q1, x01.y, d);
                    f_acc[c] = fma(float(d), bs, f_acc[c]);
                }
            }
            for (uint32_t c = 0u; c < c_n; ++c) {
                const float wv = f_acc[c];
                const float pair_sum = wv + simd_shuffle_xor(wv, 1u);
                if (half_in_row == 0u) s_acc[wave][c][row_in_tile] = pair_sum;
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        if (tid < c_n * 16u) {
            const uint32_t c = tid >> 4;
            const uint32_t r_in = tid & 15u;
            const uint32_t out_r = rt * 16u + r_in;
            if (out_r < R) {
                const float rs = apply_rs ? reinterpret_cast<device const float*>(desc->row_scale_va)[out_r] : 1.0f;
                float sum = 0.0f;
                #pragma unroll
                for (uint32_t w = 0u; w < 8u; ++w) sum += s_acc[w][c][r_in];
                const float y = sum * s_xsc[c] * rs;
                const uint64_t out_idx = uint64_t(s_pair[c]) * a.out_stride + out_r;
                if (a.out_f32 != 0u) reinterpret_cast<device float*>(a.out_va)[out_idx] = y;
                else reinterpret_cast<device uint16_t*>(a.out_va)[out_idx] = hix2_f2h_bits(y);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
}

#if HIX2_HAS_NAX_TENSOR_OPS
// Single-pass fused HI2-v6 dequant + NAX `matmul2d(64, 64, 64)` in threadgroup SRAM (zero w_i8 DRAM!).
// Grid: (ceil(R/64), ceil(M/64), 1), Block: (256, 1, 1) (8 SIMDgroups)
kernel void hix2_v6_pf_tg_nax_64x64(
    constant Hix2V5GemvA8Args& a [[buffer(0)]],
    uint3 gid [[threadgroup_position_in_grid]],
    uint3 lid [[thread_position_in_threadgroup]]) {
    const uint32_t n0 = gid.x * 64u;
    const uint32_t m0 = gid.y * 64u;
    if (m0 >= a.m_tokens) return;

    device const Hix2Hi2V6Desc* desc = reinterpret_cast<device const Hix2Hi2V6Desc*>(a.desc_va);
    const uint32_t R = desc->r_total;
    const uint32_t K = desc->k_cols;
    if (n0 >= R) return;

    const bool is_soa = (desc->flags & HIX2_HI2V6_FLAG_SOA) != 0u;
    const bool apply_rs = (desc->flags & HIX2_HI2V6_FLAG_APPLY_RS) != 0u;
    const uint32_t n_kt = K >> 4;
    const uint32_t n_rt = R >> 4;
    const uint32_t tid = lid.x;
    const uint32_t wave = tid >> 5;
    const uint32_t lane = tid & 31u;

    device const uint32_t* codes = reinterpret_cast<device const uint32_t*>(desc->codes_va);
    device const uint32_t* tile_off = reinterpret_cast<device const uint32_t*>(desc->tile_off_va);
    device const uint8_t* tile_cid = reinterpret_cast<device const uint8_t*>(desc->tile_cid_va);
    device const int8_t* x_base = reinterpret_cast<device const int8_t*>(a.x_i8_va);

    threadgroup union {
        struct {
            int8_t X[64][64];
            int8_t W[64][64];
        } ab;
        int32_t C[64][64];
    } s_mem;

    constexpr auto mm_desc = matmul2d_descriptor(
        64, 64, 64, false, true, false,
        matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<mm_desc, execution_simdgroups<8>> op;
    tensor<threadgroup int8_t, dextents<int32_t, 2>, tensor_inline> tA(&s_mem.ab.X[0][0], dextents<int32_t, 2>(64, 64));
    tensor<threadgroup int8_t, dextents<int32_t, 2>, tensor_inline> tB(&s_mem.ab.W[0][0], dextents<int32_t, 2>(64, 64));
    auto cT = op.get_destination_cooperative_tensor<decltype(tA), decltype(tB), int32_t>();
    #pragma unroll
    for (uint16_t i = 0u; i < cT.get_capacity(); ++i) {
        if (cT.is_valid_element(i)) cT[i] = 0;
    }

    const uint32_t xr = tid >> 2;
    const uint32_t xc = (tid & 3u) * 16u;
    for (uint32_t kt0 = 0u; kt0 < n_kt; kt0 += 4u) {
        const uint32_t k_abs = kt0 * 16u + xc;
        uint4 xv = uint4(0u);
        if (m0 + xr < a.m_tokens && k_abs < K) {
            xv = *reinterpret_cast<device const uint4*>(x_base + uint64_t(m0 + xr) * K + k_abs);
        }
        *reinterpret_cast<threadgroup uint4*>(&s_mem.ab.X[xr][xc]) = xv;

        #pragma unroll
        for (uint32_t pass = 0u; pass < 2u; ++pass) {
            const uint32_t ti = pass * 8u + wave;
            const uint32_t rt_l = ti >> 2;
            const uint32_t kt_l = ti & 3u;
            const uint32_t rt = (n0 >> 4) + rt_l;
            const uint32_t kt = kt0 + kt_l;
            uint32_t q0 = 0u, q1 = 0u;
            if (rt < n_rt && kt < n_kt) {
                const uint32_t tile_idx = rt * n_kt + kt;
                const int cid = is_soa ? desc->uniform_cid : static_cast<int>(tile_cid[tile_idx]);
                device const uint32_t* tile_ptr = is_soa
                    ? (codes + (uint64_t(rt) * desc->n_words) * n_kt + kt)
                    : (codes + tile_off[tile_idx]);
                const uint64_t stride = is_soa ? uint64_t(n_kt) : 1ull;
                hix2_v6_decode_tile_coop_w32(desc, tile_ptr, stride, cid, lane, q0, q1);
            }
            const uint32_t wr = rt_l * 16u + (lane >> 1);
            const uint32_t wc = kt_l * 16u + (lane & 1u) * 8u;
            *reinterpret_cast<threadgroup uint2*>(&s_mem.ab.W[wr][wc]) = uint2(q0, q1);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        op.run(tA, tB, cT);
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    tensor<threadgroup int32_t, dextents<int32_t, 2>, tensor_inline> tC(&s_mem.C[0][0], dextents<int32_t, 2>(64, 64));
    cT.store(tC);
    threadgroup_barrier(mem_flags::mem_threadgroup);

    device const float* x_sc = reinterpret_cast<device const float*>(a.x_sc_va);
    device const float* rs = reinterpret_cast<device const float*>(desc->row_scale_va);
    for (uint32_t idx = tid; idx < 64u * 64u; idx += 256u) {
        const uint32_t mr = idx >> 6;
        const uint32_t nc = idx & 63u;
        const uint32_t gm = m0 + mr;
        const uint32_t gn = n0 + nc;
        if (gm < a.m_tokens && gn < R) {
            float y = float(s_mem.C[mr][nc]) * x_sc[gm];
            if (apply_rs) y *= rs[gn];
            const uint64_t oidx = uint64_t(gm) * a.out_stride + gn;
            if (a.out_f32 != 0u) reinterpret_cast<device float*>(a.out_va)[oidx] = y;
            else reinterpret_cast<device uint16_t*>(a.out_va)[oidx] = hix2_f2h_bits(y);
        }
    }
}

// Single-pass fused HI2-v6 dequant + NAX `matmul2d(32, 64, 64)` for bucketed MoE!
// Grid: (ceil(R/64), max_active_u, 1), Block: (256, 1, 1) (8 SIMDgroups)
kernel void hix2_v6_moe_nax_bucketed(
    constant Hix2V6BucketGemvArgs& a [[buffer(0)]],
    uint3 gid [[threadgroup_position_in_grid]],
    uint3 lid [[thread_position_in_threadgroup]]) {
    const uint32_t n0 = gid.x * 64u;
    const uint32_t u = gid.y;
    if (u >= a.max_active_u) return;

    device const uint32_t* act_offs = reinterpret_cast<device const uint32_t*>(a.active_offs_va);
    const uint32_t start = act_offs[u * 2u + 0u];
    const uint32_t cnt = act_offs[u * 2u + 1u];
    if (cnt == 0u) return;

    const uint32_t eid = reinterpret_cast<device const uint32_t*>(a.active_eids_va)[u] % a.expert_mod;
    device const Hix2Hi2V6Desc* desc = &reinterpret_cast<device const Hix2Hi2V6Desc*>(a.desc_va)[eid];
    const uint32_t R = desc->r_total;
    const uint32_t K = desc->k_cols;
    if (n0 >= R) return;

    const bool is_soa = (desc->flags & HIX2_HI2V6_FLAG_SOA) != 0u;
    const bool apply_rs = (desc->flags & HIX2_HI2V6_FLAG_APPLY_RS) != 0u;
    const uint32_t n_kt = K >> 4;
    const uint32_t n_rt = R >> 4;
    const uint32_t tid = lid.x;
    const uint32_t wave = tid >> 5;
    const uint32_t lane = tid & 31u;

    device const uint32_t* codes = reinterpret_cast<device const uint32_t*>(desc->codes_va);
    device const uint32_t* tile_off = reinterpret_cast<device const uint32_t*>(desc->tile_off_va);
    device const uint8_t* tile_cid = reinterpret_cast<device const uint8_t*>(desc->tile_cid_va);
    device const float* rs = reinterpret_cast<device const float*>(desc->row_scale_va);
    device const uint32_t* sorted_pairs = reinterpret_cast<device const uint32_t*>(a.sorted_pairs_va);
    device const int8_t* x_base = reinterpret_cast<device const int8_t*>(a.x_i8_va);
    device const float* x_scs = reinterpret_cast<device const float*>(a.x_sc_va);

    threadgroup uint32_t s_pair[32];
    threadgroup uint64_t s_xrow[32];
    threadgroup float s_xsc[32];
    threadgroup union {
        struct {
            int8_t X[32][64];
            int8_t W[64][64];
        } ab;
        int32_t C[32][64];
    } s_mem;

    constexpr auto mm_desc = matmul2d_descriptor(
        32, 64, 64, false, true, false,
        matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<mm_desc, execution_simdgroups<8>> op;
    tensor<threadgroup int8_t, dextents<int32_t, 2>, tensor_inline> tA(&s_mem.ab.X[0][0], dextents<int32_t, 2>(64, 32));
    tensor<threadgroup int8_t, dextents<int32_t, 2>, tensor_inline> tB(&s_mem.ab.W[0][0], dextents<int32_t, 2>(64, 64));
    tensor<threadgroup int32_t, dextents<int32_t, 2>, tensor_inline> tC(&s_mem.C[0][0], dextents<int32_t, 2>(64, 32));

    const uint32_t xr = tid >> 3;
    const uint32_t xc = (tid & 7u) * 8u;

    for (uint32_t base_p = 0u; base_p < cnt; base_p += 32u) {
        const uint32_t c_n = min(32u, cnt - base_p);
        if (tid < c_n) {
            const uint32_t p = sorted_pairs[start + base_p + tid];
            const uint32_t xrow = (a.x_src_div > 1u) ? (p / a.x_src_div) : p;
            s_pair[tid] = p;
            s_xrow[tid] = uint64_t(xrow) * K;
            s_xsc[tid] = x_scs[xrow];
        }
        auto cT = op.get_destination_cooperative_tensor<decltype(tA), decltype(tB), int32_t>();
        #pragma unroll
        for (uint16_t i = 0u; i < cT.get_capacity(); ++i) {
            if (cT.is_valid_element(i)) cT[i] = 0;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        for (uint32_t kt0 = 0u; kt0 < n_kt; kt0 += 4u) {
            const uint32_t k_abs = kt0 * 16u + xc;
            uint2 xv = uint2(0u);
            if (xr < c_n && k_abs < K) {
                xv = *reinterpret_cast<device const uint2*>(x_base + s_xrow[xr] + k_abs);
            }
            *reinterpret_cast<threadgroup uint2*>(&s_mem.ab.X[xr][xc]) = xv;

            #pragma unroll
            for (uint32_t pass = 0u; pass < 2u; ++pass) {
                const uint32_t ti = pass * 8u + wave;
                const uint32_t rt_l = ti >> 2;
                const uint32_t kt_l = ti & 3u;
                const uint32_t rt = (n0 >> 4) + rt_l;
                const uint32_t kt = kt0 + kt_l;
                uint32_t q0 = 0u, q1 = 0u;
                if (rt < n_rt && kt < n_kt) {
                    const uint32_t tile_idx = rt * n_kt + kt;
                    const int cid = is_soa ? desc->uniform_cid : static_cast<int>(tile_cid[tile_idx]);
                    device const uint32_t* tile_ptr = is_soa
                        ? (codes + (uint64_t(rt) * desc->n_words) * n_kt + kt)
                        : (codes + tile_off[tile_idx]);
                    const uint64_t stride = is_soa ? uint64_t(n_kt) : 1ull;
                    hix2_v6_decode_tile_coop_w32(desc, tile_ptr, stride, cid, lane, q0, q1);
                }
                const uint32_t wr = rt_l * 16u + (lane >> 1);
                const uint32_t wc = kt_l * 16u + (lane & 1u) * 8u;
                *reinterpret_cast<threadgroup uint2*>(&s_mem.ab.W[wr][wc]) = uint2(q0, q1);
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            op.run(tA, tB, cT);
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }

        cT.store(tC);
        threadgroup_barrier(mem_flags::mem_threadgroup);

        for (uint32_t idx = tid; idx < c_n * 64u; idx += 256u) {
            const uint32_t mr = idx >> 6;
            const uint32_t nc = idx & 63u;
            const uint32_t out_r = n0 + nc;
            if (out_r < R) {
                float y = float(s_mem.C[mr][nc]) * s_xsc[mr];
                if (apply_rs) y *= rs[out_r];
                const uint64_t out_idx = uint64_t(s_pair[mr]) * a.out_stride + out_r;
                if (a.out_f32 != 0u) reinterpret_cast<device float*>(a.out_va)[out_idx] = y;
                else reinterpret_cast<device uint16_t*>(a.out_va)[out_idx] = hix2_f2h_bits(y);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
}
#endif

// ---------------------------------------------------------------------------
// 3. Two-Pass Prefill: Pass 1 (Decode HI2 v6 tiles -> int8[ns, K])
//    Grid: (n_rt_chunk * n_kt, 1, 1), Block: (32, 1, 1) -> 1 SIMDgroup per tile!
//    Also supports 256-thread blocks from `decodeGridX` (8 SIMDgroups/CTA).
// ---------------------------------------------------------------------------
static inline void hix2_v6_decode_to_i8_impl(
    constant Hix2V6DecodeToI8Args& a,
    uint3 gid,
    uint3 lid) {
    device const Hix2Hi2V6Desc* desc = reinterpret_cast<device const Hix2Hi2V6Desc*>(a.desc_va);
    const uint32_t tile_global = gid.x * 8u + (lid.x >> 5);
    const uint32_t n_kt = a.n_kt;
    const uint32_t n_rt = a.ns >> 4;
    if (tile_global >= n_rt * n_kt) return;

    const uint32_t rt_local = tile_global / n_kt;
    const uint32_t kt = tile_global % n_kt;
    const uint32_t rt = (a.r0 >> 4) + rt_local;
    const uint32_t lane = lid.x & 31u;
    const bool is_soa = (desc->flags & HIX2_HI2V6_FLAG_SOA) != 0u;

    device const uint32_t* codes = reinterpret_cast<device const uint32_t*>(desc->codes_va);
    device const uint32_t* tile_off = reinterpret_cast<device const uint32_t*>(desc->tile_off_va);
    device const uint8_t* tile_cid = reinterpret_cast<device const uint8_t*>(desc->tile_cid_va);

    const uint32_t tile_idx = rt * n_kt + kt;
    const int cid = is_soa ? desc->uniform_cid : static_cast<int>(tile_cid[tile_idx]);
    device const uint32_t* tile_ptr = is_soa
        ? (codes + (uint64_t(rt) * desc->n_words) * n_kt + kt)
        : (codes + tile_off[tile_idx]);
    const uint64_t stride = is_soa ? uint64_t(n_kt) : 1ull;

    uint32_t q0 = 0u, q1 = 0u;
    hix2_v6_decode_tile_coop_w32(desc, tile_ptr, stride, cid, lane, q0, q1);

    const uint32_t K = n_kt * 16u;
    const uint32_t row_l = rt_local * 16u + (lane >> 1);
    const uint32_t col_base = kt * 16u + (lane & 1u) * 8u;
    device uint32_t* out_u32 = reinterpret_cast<device uint32_t*>(
        reinterpret_cast<device int8_t*>(a.out_i8_va) + uint64_t(row_l) * K + col_base);
    *reinterpret_cast<device uint2*>(out_u32) = uint2(q0, q1);
}

kernel void hix2_v6_decode_to_i8_nosoa(
    constant Hix2V6DecodeToI8Args& a [[buffer(0)]],
    uint3 gid [[threadgroup_position_in_grid]],
    uint3 lid [[thread_position_in_threadgroup]]) {
    hix2_v6_decode_to_i8_impl(a, gid, lid);
}

kernel void hix2_v6_decode_to_i8_soa(
    constant Hix2V6DecodeToI8Args& a [[buffer(0)]],
    uint3 gid [[threadgroup_position_in_grid]],
    uint3 lid [[thread_position_in_threadgroup]]) {
    hix2_v6_decode_to_i8_impl(a, gid, lid);
}

// ---------------------------------------------------------------------------
// 4. Two-Pass Prefill Pass 2: NAX (`mpp::tensor_ops::matmul2d` int8*int8->int32)
//    with `simdgroup_half8x8` fallback for M3/M4/fallback paths.
//    Grid: (ceil(ns/32), ceil(M/64), 1), Block: (128, 1, 1) (4 SIMDgroups)
// ---------------------------------------------------------------------------
kernel void hix2_v6_pf_nax_64x32(
    constant Hix2V6PfDot4Args& a [[buffer(0)]],
    uint3 gid [[threadgroup_position_in_grid]],
    uint3 lid [[thread_position_in_threadgroup]]) {
    const uint32_t m0 = gid.y * 64u;
    const uint32_t n0 = gid.x * 32u;
    if (m0 >= a.M || n0 >= a.ns) return;

    const bool apply_rs = (a.flags & HIX2_V6_PF_FLAG_APPLY_RS) != 0u;
    const bool out_f32 = (a.flags & HIX2_V6_PF_FLAG_OUT_F32) != 0u;
    const bool has_blk = (a.blk_scale_va != 0ull) && (a.blk_k > 0u);
    const uint32_t K = a.K;

#if HIX2_HAS_NAX_TENSOR_OPS
    if (!has_blk && ((K & 31u) == 0u)) {
        // Fast NAX path: int8[M, K] * int8[ns, K]^T -> int32[64, 32] in cooperative_tensor
        device int8_t* x_q = reinterpret_cast<device int8_t*>(a.x_q_va);
        device int8_t* w_i8 = reinterpret_cast<device int8_t*>(a.w_i8_va);
        tensor<device int8_t, dextents<int32_t, 2>, tensor_inline> tA(x_q, dextents<int32_t, 2>(int(K), int(a.M)));
        tensor<device int8_t, dextents<int32_t, 2>, tensor_inline> tB(w_i8, dextents<int32_t, 2>(int(K), int(a.ns)));
        constexpr auto desc = matmul2d_descriptor(
            64, 32, static_cast<int>(dynamic_extent), false, true, false,
            matmul2d_descriptor::mode::multiply);
        matmul2d<desc, execution_simdgroups<4>> op;
        auto mA = tA.slice(0, int(m0));
        auto mB = tB.slice(0, int(n0));
        auto cT = op.get_destination_cooperative_tensor<decltype(mA), decltype(mB), int32_t>();
        #pragma unroll
        for (uint16_t i = 0u; i < cT.get_capacity(); ++i) {
            if (cT.is_valid_element(i)) cT[i] = 0;
        }
        op.run(mA, mB, cT);

        threadgroup int32_t s_c[64][32];
        tensor<threadgroup int32_t, dextents<int32_t, 2>, tensor_inline> tS(&s_c[0][0], dextents<int32_t, 2>(32, 64));
        cT.store(tS);
        threadgroup_barrier(mem_flags::mem_threadgroup);

        device const float* x_sc = reinterpret_cast<device const float*>(a.x_sc_va);
        device const float* rs = reinterpret_cast<device const float*>(a.row_scale_va);
        const uint32_t tid = lid.x;
        for (uint32_t idx = tid; idx < 64u * 32u; idx += 128u) {
            const uint32_t mr = idx >> 5;
            const uint32_t nc = idx & 31u;
            const uint32_t gm = m0 + mr;
            const uint32_t gn = n0 + nc;
            if (gm < a.M && gn < a.ns) {
                float y = float(s_c[mr][nc]);
                if (x_sc != nullptr) y *= x_sc[gm];
                if (apply_rs && rs != nullptr) y *= rs[gn];
                const uint64_t oidx = uint64_t(gm) * a.out_stride + gn;
                if (out_f32) reinterpret_cast<device float*>(a.out_va)[oidx] = y;
                else reinterpret_cast<device uint16_t*>(a.out_va)[oidx] = hix2_f2h_bits(y);
            }
        }
        return;
    }
#endif

    // Portable scalar/simd fallback (also handles sub-row blk_scale)
    device const int8_t* x_q = reinterpret_cast<device const int8_t*>(a.x_q_va);
    device const int8_t* w_i8 = reinterpret_cast<device const int8_t*>(a.w_i8_va);
    device const float* x_sc = reinterpret_cast<device const float*>(a.x_sc_va);
    device const float* rs = reinterpret_cast<device const float*>(a.row_scale_va);
    device const uint16_t* bs = reinterpret_cast<device const uint16_t*>(a.blk_scale_va);
    const uint32_t tid = lid.x;
    for (uint32_t idx = tid; idx < 64u * 32u; idx += 128u) {
        const uint32_t mr = idx >> 5;
        const uint32_t nc = idx & 31u;
        const uint32_t gm = m0 + mr;
        const uint32_t gn = n0 + nc;
        if (gm < a.M && gn < a.ns) {
            float acc_f = 0.0f;
            if (has_blk) {
                for (uint32_t b = 0u; b < a.n_blk; ++b) {
                    int32_t ba = 0;
                    const uint32_t k0 = b * a.blk_k;
                    for (uint32_t k = 0u; k < a.blk_k; ++k) {
                        ba += int32_t(x_q[uint64_t(gm) * K + k0 + k]) * int32_t(w_i8[uint64_t(gn) * K + k0 + k]);
                    }
                    acc_f = fma(float(ba), hix2_h_bits2f(bs[uint64_t(gn) * a.n_blk + b]), acc_f);
                }
            } else {
                device const uint32_t* xr = reinterpret_cast<device const uint32_t*>(x_q + uint64_t(gm) * K);
                device const uint32_t* wr = reinterpret_cast<device const uint32_t*>(w_i8 + uint64_t(gn) * K);
                int32_t ia = 0;
                for (uint32_t k4 = 0u; k4 < (K >> 2); ++k4) {
                    ia = hix2_dot_i8x4(wr[k4], xr[k4], ia);
                }
                acc_f = float(ia);
            }
            if (x_sc != nullptr) acc_f *= x_sc[gm];
            if (apply_rs && rs != nullptr) acc_f *= rs[gn];
            const uint64_t oidx = uint64_t(gm) * a.out_stride + gn;
            if (out_f32) reinterpret_cast<device float*>(a.out_va)[oidx] = acc_f;
            else reinterpret_cast<device uint16_t*>(a.out_va)[oidx] = hix2_f2h_bits(acc_f);
        }
    }
}

// 4b. Two-Pass Prefill Pass 2 (Wide 64x64 NAX tile):
//     Grid: (ceil(ns/64), ceil(M/64), 1), Block: (128, 1, 1) (4 SIMDgroups)
kernel void hix2_v6_pf_nax_64x64(
    constant Hix2V6PfDot4Args& a [[buffer(0)]],
    uint3 gid [[threadgroup_position_in_grid]],
    uint3 lid [[thread_position_in_threadgroup]]) {
    const uint32_t m0 = gid.y * 64u;
    const uint32_t n0 = gid.x * 64u;
    if (m0 >= a.M || n0 >= a.ns) return;

    const bool apply_rs = (a.flags & HIX2_V6_PF_FLAG_APPLY_RS) != 0u;
    const bool out_f32 = (a.flags & HIX2_V6_PF_FLAG_OUT_F32) != 0u;
    const bool has_blk = (a.blk_scale_va != 0ull) && (a.blk_k > 0u);
    const uint32_t K = a.K;

#if HIX2_HAS_NAX_TENSOR_OPS
    if (!has_blk && ((K & 31u) == 0u)) {
        device int8_t* x_q = reinterpret_cast<device int8_t*>(a.x_q_va);
        device int8_t* w_i8 = reinterpret_cast<device int8_t*>(a.w_i8_va);
        tensor<device int8_t, dextents<int32_t, 2>, tensor_inline> tA(x_q, dextents<int32_t, 2>(int(K), int(a.M)));
        tensor<device int8_t, dextents<int32_t, 2>, tensor_inline> tB(w_i8, dextents<int32_t, 2>(int(K), int(a.ns)));
        constexpr auto desc = matmul2d_descriptor(
            64, 64, static_cast<int>(dynamic_extent), false, true, false,
            matmul2d_descriptor::mode::multiply);
        matmul2d<desc, execution_simdgroups<4>> op;
        auto mA = tA.slice(0, int(m0));
        auto mB = tB.slice(0, int(n0));
        auto cT = op.get_destination_cooperative_tensor<decltype(mA), decltype(mB), int32_t>();
        #pragma unroll
        for (uint16_t i = 0u; i < cT.get_capacity(); ++i) {
            if (cT.is_valid_element(i)) cT[i] = 0;
        }
        op.run(mA, mB, cT);

        threadgroup int32_t s_c[64][64];
        tensor<threadgroup int32_t, dextents<int32_t, 2>, tensor_inline> tS(&s_c[0][0], dextents<int32_t, 2>(64, 64));
        cT.store(tS);
        threadgroup_barrier(mem_flags::mem_threadgroup);

        device const float* x_sc = reinterpret_cast<device const float*>(a.x_sc_va);
        device const float* rs = reinterpret_cast<device const float*>(a.row_scale_va);
        const uint32_t tid = lid.x;
        for (uint32_t idx = tid; idx < 64u * 64u; idx += 128u) {
            const uint32_t mr = idx >> 6;
            const uint32_t nc = idx & 63u;
            const uint32_t gm = m0 + mr;
            const uint32_t gn = n0 + nc;
            if (gm < a.M && gn < a.ns) {
                float y = float(s_c[mr][nc]);
                if (x_sc != nullptr) y *= x_sc[gm];
                if (apply_rs && rs != nullptr) y *= rs[gn];
                const uint64_t oidx = uint64_t(gm) * a.out_stride + gn;
                if (out_f32) reinterpret_cast<device float*>(a.out_va)[oidx] = y;
                else reinterpret_cast<device uint16_t*>(a.out_va)[oidx] = hix2_f2h_bits(y);
            }
        }
        return;
    }
#endif

    device const int8_t* x_q = reinterpret_cast<device const int8_t*>(a.x_q_va);
    device const int8_t* w_i8 = reinterpret_cast<device const int8_t*>(a.w_i8_va);
    device const float* x_sc = reinterpret_cast<device const float*>(a.x_sc_va);
    device const float* rs = reinterpret_cast<device const float*>(a.row_scale_va);
    device const uint16_t* bs = reinterpret_cast<device const uint16_t*>(a.blk_scale_va);
    const uint32_t tid = lid.x;
    for (uint32_t idx = tid; idx < 64u * 64u; idx += 128u) {
        const uint32_t mr = idx >> 6;
        const uint32_t nc = idx & 63u;
        const uint32_t gm = m0 + mr;
        const uint32_t gn = n0 + nc;
        if (gm < a.M && gn < a.ns) {
            float acc_f = 0.0f;
            if (has_blk) {
                for (uint32_t b = 0u; b < a.n_blk; ++b) {
                    int32_t ba = 0;
                    const uint32_t k0 = b * a.blk_k;
                    for (uint32_t k = 0u; k < a.blk_k; ++k) {
                        ba += int32_t(x_q[uint64_t(gm) * K + k0 + k]) * int32_t(w_i8[uint64_t(gn) * K + k0 + k]);
                    }
                    acc_f = fma(float(ba), hix2_h_bits2f(bs[uint64_t(gn) * a.n_blk + b]), acc_f);
                }
            } else {
                device const uint32_t* xr = reinterpret_cast<device const uint32_t*>(x_q + uint64_t(gm) * K);
                device const uint32_t* wr = reinterpret_cast<device const uint32_t*>(w_i8 + uint64_t(gn) * K);
                int32_t ia = 0;
                for (uint32_t k4 = 0u; k4 < (K >> 2); ++k4) {
                    ia = hix2_dot_i8x4(wr[k4], xr[k4], ia);
                }
                acc_f = float(ia);
            }
            if (x_sc != nullptr) acc_f *= x_sc[gm];
            if (apply_rs && rs != nullptr) acc_f *= rs[gn];
            const uint64_t oidx = uint64_t(gm) * a.out_stride + gn;
            if (out_f32) reinterpret_cast<device float*>(a.out_va)[oidx] = acc_f;
            else reinterpret_cast<device uint16_t*>(a.out_va)[oidx] = hix2_f2h_bits(acc_f);
        }
    }
}

// ---------------------------------------------------------------------------
// 5. Row-Scale & Outer-SVH Output Unrotation
// ---------------------------------------------------------------------------
kernel void hix2_v6_mul_row_scale(
    constant Hix2V6MulRowScaleArgs& a [[buffer(0)]],
    uint3 gid [[threadgroup_position_in_grid]],
    uint3 lid [[thread_position_in_threadgroup]]) {
    const uint32_t idx = gid.x * 256u + lid.x;
    const uint32_t total = a.m_tokens * a.n_cols;
    if (idx >= total) return;
    const uint32_t m = idx / a.n_cols;
    const uint32_t c = idx % a.n_cols;
    const float rs = reinterpret_cast<device const float*>(a.row_scale_va)[c];
    const uint64_t o = uint64_t(m) * a.out_stride + c;
    if (a.is_f32 != 0u) {
        device float* p = reinterpret_cast<device float*>(a.inout_va);
        p[o] *= rs;
    } else {
        device uint16_t* p = reinterpret_cast<device uint16_t*>(a.inout_va);
        p[o] = hix2_f2h_bits(hix2_h_bits2f(p[o]) * rs);
    }
}

struct Hix2V6UnrotOut128ArgsMetal {
    uint64_t in_va;
    uint64_t out_va;
    uint64_t row_scale_va;
    uint32_t m_tokens;
    uint32_t n_cols;
    uint32_t row_off;
    uint32_t seed;
    uint32_t is_f32;
    uint32_t out_stride;
};

kernel void hix2_v6_unrot_out_128(
    constant Hix2V6UnrotOut128ArgsMetal& a [[buffer(0)]],
    uint3 gid [[threadgroup_position_in_grid]],
    uint3 lid [[thread_position_in_threadgroup]]) {
    const uint32_t wave_idx = gid.x * 2u + (lid.x >> 5);
    const uint32_t tiles_per_tok = a.n_cols >> 7;
    if (wave_idx >= a.m_tokens * tiles_per_tok) return;

    const uint32_t m = wave_idx / tiles_per_tok;
    const uint32_t tile = wave_idx % tiles_per_tok;
    const uint32_t lane = lid.x & 31u;
    const uint32_t wave = lid.x >> 5;
    threadgroup float s_buf[2][128];

    const uint32_t col0 = tile * 128u;
    const uint32_t stride = (a.out_stride > 0u) ? a.out_stride : a.n_cols;
    const uint64_t base = uint64_t(m) * stride + col0;
    #pragma unroll
    for (uint32_t p = 0u; p < 4u; ++p) {
        const uint32_t i = lane * 4u + p;
        s_buf[wave][i] = (a.is_f32 != 0u)
            ? reinterpret_cast<device const float*>(a.in_va)[base + i]
            : hix2_h_bits2f(reinterpret_cast<device const uint16_t*>(a.in_va)[base + i]);
    }
    simdgroup_barrier(mem_flags::mem_threadgroup);
    for (uint32_t span = 1u; span < 128u; span <<= 1) {
        for (uint32_t k = lane; k < 64u; k += 32u) {
            const uint32_t i0 = (k / span) * (span * 2u) + (k & (span - 1u));
            const uint32_t i1 = i0 + span;
            const float a0 = s_buf[wave][i0];
            const float b0 = s_buf[wave][i1];
            s_buf[wave][i0] = a0 + b0;
            s_buf[wave][i1] = a0 - b0;
        }
        simdgroup_barrier(mem_flags::mem_threadgroup);
    }
    const float norm = 1.0f / sqrt(128.0f);
    device const float* rs_ptr = reinterpret_cast<device const float*>(a.row_scale_va);
    #pragma unroll
    for (uint32_t p = 0u; p < 4u; ++p) {
        const uint32_t i = lane * 4u + p;
        const uint32_t c = col0 + i;
        float v = s_buf[wave][i] * norm * hix2_pw_sign_f(a.row_off + c, a.seed);
        if (rs_ptr != nullptr) v *= rs_ptr[c];
        if (a.is_f32 != 0u) reinterpret_cast<device float*>(a.out_va)[base + i] = v;
        else reinterpret_cast<device uint16_t*>(a.out_va)[base + i] = hix2_f2h_bits(v);
    }
}
