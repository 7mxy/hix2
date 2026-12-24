// HIX2-KIR-METAL: DeepSeek-V4.1 TrellisMX-2.35bpw-FLARE Kernels (Metal 4 NAX + Metal 3.2 fallback)
#include "../common/hix2_metal_common.h"

#if defined(__METAL_VERSION__) && (__METAL_VERSION__ >= 400) && defined(__HAVE_TENSOR__)
#include <metal_tensor>
#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>
using namespace mpp::tensor_ops;
#define HIX2_HAS_NAX_TENSOR_OPS 1
#else
#define HIX2_HAS_NAX_TENSOR_OPS 0
#endif

constant float TM_SQRT512 = 22.627416610717773f;
constant float TM_SQRT128 = 11.313708305358887f;

static inline float tm_sigmoid_f32(float x) {
    return 1.0f / (1.0f + exp2(-x * HIX2_LOG2E));
}

static inline int8_t tm_f32_to_i8_rne(float v) {
    return static_cast<int8_t>(clamp(int(rint(v)), -127, 127));
}

static inline void tm_ring3_extract_words_32(
    uint32_t w_ia,
    uint32_t w_im,
    uint32_t w_ib,
    uint32_t span,
    uint32_t s2,
    uint32_t bits,
    thread uint32_t* wins) {
    if (bits == 2u) {
        const uint32_t p32 = (span == 0u)
            ? (w_ia >> s2)
            : ((s2 == 0u) ? w_ib : ((w_ia << (32u - s2)) | (w_ib >> s2)));
        #pragma unroll
        for (uint32_t j = 0u; j < 8u; ++j) {
            wins[j] = (p32 >> ((7u - j) * 2u)) & 0xFFFFu;
        }
    } else if (bits == 3u) {
        uint32_t p_lo, p_hi;
        if (span == 0u) {
            p_lo = w_ia >> s2;
            p_hi = 0u;
        } else if (span == 1u) {
            p_lo = (s2 == 0u) ? w_ib : ((w_ia << (32u - s2)) | (w_ib >> s2));
            p_hi = w_ia >> s2;
        } else {
            p_lo = (s2 == 0u) ? w_ib : ((w_im << (32u - s2)) | (w_ib >> s2));
            p_hi = (s2 == 0u) ? w_im : ((w_ia << (32u - s2)) | (w_im >> s2));
        }
        wins[0] = ((p_lo >> 21u) | (p_hi << 11u)) & 0xFFFFu;
        wins[1] = ((p_lo >> 18u) | (p_hi << 14u)) & 0xFFFFu;
        wins[2] = (p_lo >> 15u) & 0xFFFFu;
        wins[3] = (p_lo >> 12u) & 0xFFFFu;
        wins[4] = (p_lo >> 9u) & 0xFFFFu;
        wins[5] = (p_lo >> 6u) & 0xFFFFu;
        wins[6] = (p_lo >> 3u) & 0xFFFFu;
        wins[7] = p_lo & 0xFFFFu;
    } else {
        if (span == 0u) {
            #pragma unroll
            for (uint32_t j = 0u; j < 8u; ++j) {
                wins[j] = (w_ia >> (s2 + (7u - j) * bits)) & 0xFFFFu;
            }
        } else if (span == 1u) {
            const uint64_t pair = (static_cast<uint64_t>(w_ia) << 32) | static_cast<uint64_t>(w_ib);
            #pragma unroll
            for (uint32_t j = 0u; j < 8u; ++j) {
                wins[j] = static_cast<uint32_t>(pair >> (s2 + (7u - j) * bits)) & 0xFFFFu;
            }
        } else {
            const uint64_t pair_hi = (static_cast<uint64_t>(w_im) << 32) | static_cast<uint64_t>(w_ib);
            const uint64_t pair_lo = (static_cast<uint64_t>(w_ia) << 32) | static_cast<uint64_t>(w_im);
            const uint32_t s2_lo = s2 + 4u * bits - 32u;
            #pragma unroll
            for (uint32_t j = 0u; j < 4u; ++j) {
                wins[j] = static_cast<uint32_t>(pair_lo >> (s2_lo + (3u - j) * bits)) & 0xFFFFu;
            }
            #pragma unroll
            for (uint32_t j = 4u; j < 8u; ++j) {
                wins[j] = static_cast<uint32_t>(pair_hi >> (s2 + (7u - j) * bits)) & 0xFFFFu;
            }
        }
    }
}

static inline void tm_ring3_extract_lane_shfl(
    uint32_t tw,
    uint32_t shfl_off,
    uint32_t lane,
    uint32_t bits,
    thread uint32_t* wins) {
    const uint32_t ring_sz = 8u * bits;
    const uint32_t b1 = (8u * lane + 257u) * bits;
    const uint32_t b0 = b1 - 16u;
    const uint32_t b2 = b1 + 7u * bits;
    const uint32_t i0 = b0 >> 5;
    const uint32_t i2 = (b2 - 1u) >> 5;
    const uint32_t span = i2 - i0;
    const uint32_t ia = (i0 >= ring_sz) ? (i0 - ring_sz) : i0;
    const uint32_t ib = (i2 >= ring_sz) ? (i2 - ring_sz) : i2;
    const uint32_t im_raw = i0 + 1u;
    const uint32_t im = (im_raw >= ring_sz) ? (im_raw - ring_sz) : im_raw;
    const uint32_t s2 = (i2 + 1u) * 32u - b2;

    const uint32_t w_ia = simd_shuffle(tw, static_cast<ushort>(shfl_off + ia));
    const uint32_t w_im = simd_shuffle(tw, static_cast<ushort>(shfl_off + im));
    const uint32_t w_ib = simd_shuffle(tw, static_cast<ushort>(shfl_off + ib));
    tm_ring3_extract_words_32(w_ia, w_im, w_ib, span, s2, bits, wins);
}

static inline device const int8_t* tm_lut_e2m1_i8_ptr(uint64_t lut_e2m1_va) {
    return reinterpret_cast<device const int8_t*>(lut_e2m1_va) + 32768u;
}

static inline float tm_e4m3_byte_to_f32(uint8_t b) {
    const uint32_t mag = static_cast<uint32_t>(b) & 0x7Fu;
    if (mag == 0x7Fu) return 0.0f;
    const uint16_t raw_h = static_cast<uint16_t>(((static_cast<uint32_t>(b) & 0x80u) << 8) | (mag << 7));
    return hix2_h_bits2f(raw_h) * 256.0f;
}

static inline float tm_lut_e4m3_f32(device const uint8_t* lut_e4m3, uint32_t state16) {
    return tm_e4m3_byte_to_f32(lut_e4m3[state16]);
}

static inline float tm_ue8m0_to_f32(uint32_t exp_u8) {
    if (exp_u8 >= 255u) return 0.0f;
    if (exp_u8 == 0u) return as_type<float>(0x00400000u);
    return as_type<float>(exp_u8 << 23);
}

static inline float tm_rs_from_base(uint32_t b) {
    if (b == 0u) return 0.0f;
    if (b == 1u) return 0.5f * as_type<float>(1u << 23);
    return as_type<float>((b - 1u) << 23);
}

static inline void tm_ring3_extract_lane(
    device const uint32_t* tile_u32,
    uint32_t lane,
    uint32_t bits,
    thread uint32_t* wins) {
    const uint32_t ring_sz = 8u * bits;
    const uint32_t b1 = (8u * lane + 257u) * bits;
    const uint32_t b0 = b1 - 16u;
    const uint32_t b2 = b1 + 7u * bits;
    const uint32_t i0 = b0 >> 5;
    const uint32_t i2 = (b2 - 1u) >> 5;
    const uint32_t span = i2 - i0;
    const uint32_t ia = (i0 >= ring_sz) ? (i0 - ring_sz) : i0;
    const uint32_t ib = (i2 >= ring_sz) ? (i2 - ring_sz) : i2;
    const uint32_t im_raw = i0 + 1u;
    const uint32_t im = (im_raw >= ring_sz) ? (im_raw - ring_sz) : im_raw;
    const uint32_t s2 = (i2 + 1u) * 32u - b2;
    const uint32_t w_ia = tile_u32[ia];
    const uint32_t w_im = (span == 2u) ? tile_u32[im] : 0u;
    const uint32_t w_ib = (span != 0u) ? tile_u32[ib] : 0u;
    tm_ring3_extract_words_32(w_ia, w_im, w_ib, span, s2, bits, wins);
}

static inline uint32_t tm_csf_block_exp(
    Hix2Ds41TrellisDesc desc,
    uint32_t row,
    uint32_t col32) {
    if ((desc.flags & HIX2_TRELLIS_FLAG_CSF) == 0u) {
        device const uint8_t* sc = reinterpret_cast<device const uint8_t*>(desc.scale_meta_va);
        return static_cast<uint32_t>(sc[static_cast<uint64_t>(row) * (desc.k_cols >> 5) + col32]);
    }
    device const uint8_t* bases = reinterpret_cast<device const uint8_t*>(desc.scale_base_va);
    device const uint8_t* metas = reinterpret_cast<device const uint8_t*>(desc.scale_meta_va);
    device const uint32_t* bps = reinterpret_cast<device const uint32_t*>(desc.scale_bp_va);
    const uint32_t base = static_cast<uint32_t>(bases[row]);
    const uint32_t meta = (metas != nullptr) ? static_cast<uint32_t>(metas[row]) : 0u;
    if ((meta & 0x80u) != 0u && desc.exc_row_off_va != 0ull) {
        device const uint32_t* exc_off = reinterpret_cast<device const uint32_t*>(desc.exc_row_off_va);
        device const uint16_t* exc_col = reinterpret_cast<device const uint16_t*>(desc.exc_col_va);
        device const uint8_t* exc_exp = reinterpret_cast<device const uint8_t*>(desc.exc_exp_va);
        const uint32_t e0 = exc_off[row];
        const uint32_t e1 = exc_off[row + 1u];
        for (uint32_t i = e0; i < e1; ++i) {
            if (static_cast<uint32_t>(exc_col[i]) == col32) {
                return static_cast<uint32_t>(exc_exp[i]);
            }
        }
    }
    const uint32_t bp_word = bps[static_cast<uint64_t>(row) * desc.bp_words + (col32 >> 5)];
    const uint32_t bit = (bp_word >> (col32 & 31u)) & 1u;
    return base + (meta & 3u) + bit;
}

static inline uint32_t tm_csf_block_shift(Hix2Ds41TrellisDesc desc, uint32_t row, uint32_t col32) {
    device const uint8_t* bases = reinterpret_cast<device const uint8_t*>(desc.scale_base_va);
    const uint32_t base = static_cast<uint32_t>(bases[row]);
    const uint32_t exp_v = tm_csf_block_exp(desc, row, col32);
    return (exp_v >= base) ? (exp_v - base) : 0u;
}

static inline void tm_h128_wave_inplace(thread float* v, uint32_t lane) {
    const float a0 = v[0] + v[1];
    const float a1 = v[0] - v[1];
    const float a2 = v[2] + v[3];
    const float a3 = v[2] - v[3];
    v[0] = a0 + a2;
    v[1] = a1 + a3;
    v[2] = a0 - a2;
    v[3] = a1 - a3;

    #pragma unroll
    for (uint32_t b = 0u; b < 5u; ++b) {
        const ushort mask = static_cast<ushort>(1u << b);
        const bool is_hi = (lane & mask) != 0u;
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            const float p = simd_shuffle_xor(v[i], mask);
            v[i] = is_hi ? (p - v[i]) : (v[i] + p);
        }
    }
    const float inv = 1.0f / TM_SQRT128;
    #pragma unroll
    for (int i = 0; i < 4; ++i) v[i] *= inv;
}

static inline void tm_h512_block_to_tg(
    float v0,
    float v1,
    threadgroup float* s512,
    uint32_t tid) {
    float q0 = v0 + v1;
    float q1 = v0 - v1;
    const uint32_t lane = tid & 31u;

    #pragma unroll
    for (uint32_t b = 0u; b < 5u; ++b) {
        const ushort mask = static_cast<ushort>(1u << b);
        const bool is_hi = (lane & mask) != 0u;
        const float p0 = simd_shuffle_xor(q0, mask);
        const float p1 = simd_shuffle_xor(q1, mask);
        q0 = is_hi ? (p0 - q0) : (q0 + p0);
        q1 = is_hi ? (p1 - q1) : (q1 + p1);
    }

    s512[tid * 2u + 0u] = q0;
    s512[tid * 2u + 1u] = q1;
    threadgroup_barrier(mem_flags::mem_threadgroup);

    #pragma unroll
    for (uint32_t stride = 64u; stride <= 256u; stride <<= 1) {
        const uint32_t blk = stride << 1;
        const uint32_t idx = (tid / stride) * blk + (tid % stride);
        const float a = s512[idx];
        const float b = s512[idx + stride];
        s512[idx] = a + b;
        s512[idx + stride] = a - b;
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    const float inv = 1.0f / TM_SQRT512;
    s512[tid * 2u + 0u] *= inv;
    s512[tid * 2u + 1u] *= inv;
    threadgroup_barrier(mem_flags::mem_threadgroup);
}

// ---------------------------------------------------------------------------
// 1. Coupled Input Boundary: H512 -> * gate_up_suh -> H128 -> symmetric int8
// Grid: (m_tokens, 1, 1), Block: (256, 1, 1)
// ---------------------------------------------------------------------------
kernel void hix2_ds41_trellismx_input_boundary_i8(
    constant Hix2Ds41TrellisInputArgs& args [[buffer(0)]],
    uint3 gid [[threadgroup_position_in_grid]],
    uint3 lid [[thread_position_in_threadgroup]]) {
    const uint32_t m = gid.x;
    if (m >= args.m_tokens) return;
    const uint32_t tid = lid.x;
    const uint32_t wave = tid >> 5;
    const uint32_t lane = tid & 31u;
    const uint32_t H = args.hidden;
    if ((H & 511u) != 0u || H > 6144u) return;

    device const uint16_t* x_in = reinterpret_cast<device const uint16_t*>(args.x_va) + static_cast<uint64_t>(m) * H;
    device const uint16_t* suh = reinterpret_cast<device const uint16_t*>(args.suh_va);
    device int8_t* out_i8 = reinterpret_cast<device int8_t*>(args.out_i8_va) + static_cast<uint64_t>(m) * H;
    device float* out_sc = reinterpret_cast<device float*>(args.out_sc_va);

    threadgroup float s512[512];
    threadgroup float sRow[6144];
    threadgroup float sWaveMax[8];

    float local_max = 0.0f;
    for (uint32_t base = 0u; base < H; base += 512u) {
        const uint32_t idx0 = base + tid * 2u;
        const float v0 = hix2_h_bits2f(x_in[idx0 + 0u]);
        const float v1 = hix2_h_bits2f(x_in[idx0 + 1u]);
        tm_h512_block_to_tg(v0, v1, s512, tid);

        s512[tid * 2u + 0u] *= hix2_h_bits2f(suh[idx0 + 0u]);
        s512[tid * 2u + 1u] *= hix2_h_bits2f(suh[idx0 + 1u]);
        threadgroup_barrier(mem_flags::mem_threadgroup);

        if (wave < 4u) {
            float v[4];
            const uint32_t off128 = wave * 128u + lane * 4u;
            #pragma unroll
            for (int i = 0; i < 4; ++i) v[i] = s512[off128 + i];
            tm_h128_wave_inplace(v, lane);
            #pragma unroll
            for (int i = 0; i < 4; ++i) {
                sRow[base + off128 + i] = v[i];
                local_max = fmax(local_max, fabs(v[i]));
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    const float wmax = simd_max(local_max);
    if (lane == 0u) sWaveMax[wave] = wmax;
    threadgroup_barrier(mem_flags::mem_threadgroup);

    float row_max = (tid < 8u) ? sWaveMax[tid] : 0.0f;
    row_max = simd_max(row_max);
    if (tid == 0u) sWaveMax[0] = row_max;
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const float amax = sWaveMax[0];
    const float sc = (amax > 0.0f) ? (amax / 127.0f) : 1.0f;
    const float inv_sc = (amax > 0.0f) ? (127.0f / amax) : 0.0f;
    if (tid == 0u) out_sc[m] = sc;

    for (uint32_t idx = tid * 4u; idx < H; idx += 256u * 4u) {
        const uint32_t q0 = static_cast<uint32_t>(static_cast<uint8_t>(tm_f32_to_i8_rne(sRow[idx + 0u] * inv_sc)));
        const uint32_t q1 = static_cast<uint32_t>(static_cast<uint8_t>(tm_f32_to_i8_rne(sRow[idx + 1u] * inv_sc)));
        const uint32_t q2 = static_cast<uint32_t>(static_cast<uint8_t>(tm_f32_to_i8_rne(sRow[idx + 2u] * inv_sc)));
        const uint32_t q3 = static_cast<uint32_t>(static_cast<uint8_t>(tm_f32_to_i8_rne(sRow[idx + 3u] * inv_sc)));
        *reinterpret_cast<device uint32_t*>(out_i8 + idx) = q0 | (q1 << 8) | (q2 << 16) | (q3 << 24);
    }
}

// ---------------------------------------------------------------------------
// 2. Coupled Intermediate Boundary:
//    interleave_atom32(gate, up) -> H128 -> *svh_interleaved -> H128 ->
//    (*pre_signs) -> silu_cap10 -> (*post_signs) -> H128 -> *down_suh -> H128 -> int8
// Grid: (pairs, 1, 1), Block: (256, 1, 1)
// ---------------------------------------------------------------------------
kernel void hix2_ds41_trellismx_inter_boundary_i8(
    constant Hix2Ds41TrellisInterArgs& args [[buffer(0)]],
    uint3 gid [[threadgroup_position_in_grid]],
    uint3 lid [[thread_position_in_threadgroup]]) {
    const uint32_t p = gid.x;
    if (p >= args.pairs) return;
    const uint32_t tid = lid.x;
    const uint32_t wave = tid >> 5;
    const uint32_t lane = tid & 31u;
    const uint32_t I = args.inter;
    if ((I & 127u) != 0u || I > 4096u) return;

    int32_t eid = 0;
    if (args.router_ids_va != 0ull) {
        eid = reinterpret_cast<device const int32_t*>(args.router_ids_va)[p];
        if (eid < 0 || static_cast<uint32_t>(eid) >= args.n_experts) {
            if (tid == 0u) reinterpret_cast<device float*>(args.out_sc_va)[p] = 0.0f;
            device uint32_t* out_z = reinterpret_cast<device uint32_t*>(
                reinterpret_cast<device int8_t*>(args.out_i8_va) + static_cast<uint64_t>(p) * I);
            for (uint32_t w = tid; w < (I >> 2); w += 256u) out_z[w] = 0u;
            return;
        }
    }
    const uint32_t ue = static_cast<uint32_t>(eid);

    device const uint16_t* g_in = reinterpret_cast<device const uint16_t*>(args.gate_va) + static_cast<uint64_t>(p) * I;
    device const uint16_t* u_in = reinterpret_cast<device const uint16_t*>(args.up_va) + static_cast<uint64_t>(p) * I;
    device const uint16_t* svh_p = reinterpret_cast<device const uint16_t*>(args.svh_interleaved_va) + static_cast<uint64_t>(ue) * (2u * I);
    device const uint16_t* dsuh_p = reinterpret_cast<device const uint16_t*>(args.down_suh_va) + static_cast<uint64_t>(ue) * I;
    device const uint16_t* pre_s = (args.pre_signs_va != 0ull)
        ? (reinterpret_cast<device const uint16_t*>(args.pre_signs_va) + static_cast<uint64_t>(ue) * (2u * I))
        : nullptr;
    device const uint16_t* post_s = (args.post_signs_va != 0ull)
        ? (reinterpret_cast<device const uint16_t*>(args.post_signs_va) + static_cast<uint64_t>(ue) * I)
        : nullptr;

    device int8_t* out_i8 = reinterpret_cast<device int8_t*>(args.out_i8_va) + static_cast<uint64_t>(p) * I;
    device float* out_sc = reinterpret_cast<device float*>(args.out_sc_va);

    threadgroup float sAct[4096];
    threadgroup float sWaveMax[8];

    const uint32_t n_b = I >> 7;
    const float lim = args.silu_limit;
    float local_max = 0.0f;

    for (uint32_t b = wave; b < n_b; b += 8u) {
        #pragma unroll
        for (uint32_t sub = 0u; sub < 2u; ++sub) {
            const uint32_t c = b * 2u + sub;
            const uint32_t src_base = c * 64u + ((lane >> 4) << 5) + ((lane & 7u) << 2);
            const bool is_up = ((lane & 8u) != 0u);
            device const uint16_t* src_ptr = is_up ? (u_in + src_base) : (g_in + src_base);

            float v[4];
            #pragma unroll
            for (int i = 0; i < 4; ++i) v[i] = hix2_h_bits2f(src_ptr[i]);
            tm_h128_wave_inplace(v, lane);

            const uint32_t svh_off = c * 128u + lane * 4u;
            #pragma unroll
            for (int i = 0; i < 4; ++i) v[i] *= hix2_h_bits2f(svh_p[svh_off + i]);
            tm_h128_wave_inplace(v, lane);

            if (pre_s != nullptr) {
                #pragma unroll
                for (int i = 0; i < 4; ++i) v[i] *= hix2_h_bits2f(pre_s[svh_off + i]);
            }

            const float g0 = fmin(v[0], lim);
            const float u0 = clamp(v[1], -lim, lim);
            const float a0 = g0 * tm_sigmoid_f32(g0) * u0;
            const float g1 = fmin(v[2], lim);
            const float u1 = clamp(v[3], -lim, lim);
            const float a1 = g1 * tm_sigmoid_f32(g1) * u1;

            const uint32_t dst_off = b * 128u + sub * 64u + lane * 2u;
            sAct[dst_off + 0u] = a0;
            sAct[dst_off + 1u] = a1;
        }

        const uint32_t off128 = b * 128u + lane * 4u;
        float wv[4];
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            float val = sAct[off128 + i];
            if (post_s != nullptr) val *= hix2_h_bits2f(post_s[off128 + i]);
            wv[i] = val;
        }
        tm_h128_wave_inplace(wv, lane);
        #pragma unroll
        for (int i = 0; i < 4; ++i) wv[i] *= hix2_h_bits2f(dsuh_p[off128 + i]);
        tm_h128_wave_inplace(wv, lane);
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            sAct[off128 + i] = wv[i];
            local_max = fmax(local_max, fabs(wv[i]));
        }
    }

    const float wmax = simd_max(local_max);
    if (lane == 0u) sWaveMax[wave] = wmax;
    threadgroup_barrier(mem_flags::mem_threadgroup);

    float row_max = (tid < 8u) ? sWaveMax[tid] : 0.0f;
    row_max = simd_max(row_max);
    if (tid == 0u) sWaveMax[0] = row_max;
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const float amax = sWaveMax[0];
    const float sc = (amax > 0.0f) ? (amax / 127.0f) : 1.0f;
    const float inv_sc = (amax > 0.0f) ? (127.0f / amax) : 0.0f;
    if (tid == 0u) out_sc[p] = sc;

    for (uint32_t idx = tid * 4u; idx < I; idx += 256u * 4u) {
        const uint32_t q0 = static_cast<uint32_t>(static_cast<uint8_t>(tm_f32_to_i8_rne(sAct[idx + 0u] * inv_sc)));
        const uint32_t q1 = static_cast<uint32_t>(static_cast<uint8_t>(tm_f32_to_i8_rne(sAct[idx + 1u] * inv_sc)));
        const uint32_t q2 = static_cast<uint32_t>(static_cast<uint8_t>(tm_f32_to_i8_rne(sAct[idx + 2u] * inv_sc)));
        const uint32_t q3 = static_cast<uint32_t>(static_cast<uint8_t>(tm_f32_to_i8_rne(sAct[idx + 3u] * inv_sc)));
        *reinterpret_cast<device uint32_t*>(out_i8 + idx) = q0 | (q1 << 8) | (q2 << 16) | (q3 << 24);
    }
}

// ---------------------------------------------------------------------------
// 3. Coupled Output Accumulator:
//    H512( H128( sum_k w_k * routed_k ) * down_svh ) + shared
// Grid: (m_tokens, hidden / 512, 1), Block: (256, 1, 1)
// ---------------------------------------------------------------------------
kernel void hix2_ds41_trellismx_output_accum(
    constant Hix2Ds41TrellisOutputArgs& args [[buffer(0)]],
    uint3 gid [[threadgroup_position_in_grid]],
    uint3 lid [[thread_position_in_threadgroup]]) {
    const uint32_t m = gid.x;
    const uint32_t h512_blk = gid.y;
    const uint32_t H = args.hidden;
    if (m >= args.m_tokens || h512_blk * 512u >= H) return;

    const uint32_t tid = lid.x;
    const uint32_t wave = tid >> 5;
    const uint32_t lane = tid & 31u;
    const uint32_t tk = args.top_k;
    const uint32_t col_base = h512_blk * 512u;

    device const uint16_t* routed = reinterpret_cast<device const uint16_t*>(args.routed_va);
    device const float* wts = reinterpret_cast<device const float*>(args.weights_va);
    device const uint16_t* dsvh = reinterpret_cast<device const uint16_t*>(args.down_svh_va);
    device const uint16_t* shared = reinterpret_cast<device const uint16_t*>(args.shared_va);
    device uint16_t* out = reinterpret_cast<device uint16_t*>(args.out_va);

    threadgroup float s512[512];

    if (wave < 4u) {
        const uint32_t off128 = wave * 128u + lane * 4u;
        const uint32_t g_col = col_base + off128;
        float sum[4] = { 0.0f, 0.0f, 0.0f, 0.0f };
        for (uint32_t k = 0u; k < tk; ++k) {
            const float wt = wts[static_cast<uint64_t>(m) * tk + k];
            if (wt != 0.0f) {
                device const uint16_t* rp = routed + (static_cast<uint64_t>(m) * tk + k) * H + g_col;
                #pragma unroll
                for (int i = 0; i < 4; ++i) {
                    sum[i] = fma(wt, hix2_h_bits2f(rp[i]), sum[i]);
                }
            }
        }
        tm_h128_wave_inplace(sum, lane);
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            s512[off128 + i] = sum[i] * hix2_h_bits2f(dsvh[g_col + i]);
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const float e0 = s512[tid * 2u + 0u];
    const float e1 = s512[tid * 2u + 1u];
    tm_h512_block_to_tg(e0, e1, s512, tid);

    const uint32_t c0 = col_base + tid * 2u;
    float y0 = s512[tid * 2u + 0u];
    float y1 = s512[tid * 2u + 1u];
    if (args.has_shared != 0u && shared != nullptr) {
        const uint64_t sh_off = static_cast<uint64_t>(m) * H + c0;
        y0 += hix2_h_bits2f(shared[sh_off + 0u]);
        y1 += hix2_h_bits2f(shared[sh_off + 1u]);
    }
    const uint64_t out_off = static_cast<uint64_t>(m) * H + c0;
    *reinterpret_cast<device uint32_t*>(out + out_off) = hix2_pack_h2_bits(y0, y1);
}

// ---------------------------------------------------------------------------
// 4. Plain Row-Wise F16 -> Symmetric INT8 Quantizer
// Grid: (n_rows, 1, 1), Block: (256, 1, 1)
// ---------------------------------------------------------------------------
kernel void hix2_ds41_quant_i8_row(
    constant Hix2Ds41QuantI8RowArgs& args [[buffer(0)]],
    uint3 gid [[threadgroup_position_in_grid]],
    uint3 lid [[thread_position_in_threadgroup]]) {
    const uint32_t r = gid.x;
    if (r >= args.n_rows) return;
    const uint32_t tid = lid.x;
    const uint32_t wave = tid >> 5;
    const uint32_t lane = tid & 31u;
    const uint32_t K = args.k_cols;
    const uint32_t x_st = (args.x_stride > 0u) ? args.x_stride : K;

    device const uint16_t* x_row = reinterpret_cast<device const uint16_t*>(args.x_va) + static_cast<uint64_t>(r) * x_st;
    device int8_t* out_i8 = reinterpret_cast<device int8_t*>(args.out_i8_va) + static_cast<uint64_t>(r) * K;
    device float* out_sc = reinterpret_cast<device float*>(args.out_sc_va);

    threadgroup float sWaveMax[8];

    float lmax = 0.0f;
    for (uint32_t k = tid * 4u; k < K; k += 256u * 4u) {
        const uint2 pv = *reinterpret_cast<device const uint2*>(x_row + k);
        float f0, f1, f2, f3;
        hix2_unpack_h2_word(pv.x, f0, f1);
        hix2_unpack_h2_word(pv.y, f2, f3);
        lmax = fmax(lmax, fmax(fmax(fabs(f0), fabs(f1)), fmax(fabs(f2), fabs(f3))));
    }
    const float wmax = simd_max(lmax);
    if (lane == 0u) sWaveMax[wave] = wmax;
    threadgroup_barrier(mem_flags::mem_threadgroup);

    float rmax = (tid < 8u) ? sWaveMax[tid] : 0.0f;
    rmax = simd_max(rmax);
    if (tid == 0u) sWaveMax[0] = rmax;
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const float amax = sWaveMax[0];
    const float sc = (amax > 0.0f) ? (amax / 127.0f) : 1.0f;
    const float inv_sc = (amax > 0.0f) ? (127.0f / amax) : 0.0f;
    if (tid == 0u) out_sc[r] = sc;

    for (uint32_t k = tid * 4u; k < K; k += 256u * 4u) {
        const uint2 pv = *reinterpret_cast<device const uint2*>(x_row + k);
        float f0, f1, f2, f3;
        hix2_unpack_h2_word(pv.x, f0, f1);
        hix2_unpack_h2_word(pv.y, f2, f3);
        const uint32_t q0 = static_cast<uint32_t>(static_cast<uint8_t>(tm_f32_to_i8_rne(f0 * inv_sc)));
        const uint32_t q1 = static_cast<uint32_t>(static_cast<uint8_t>(tm_f32_to_i8_rne(f1 * inv_sc)));
        const uint32_t q2 = static_cast<uint32_t>(static_cast<uint8_t>(tm_f32_to_i8_rne(f2 * inv_sc)));
        const uint32_t q3 = static_cast<uint32_t>(static_cast<uint8_t>(tm_f32_to_i8_rne(f3 * inv_sc)));
        *reinterpret_cast<device uint32_t*>(out_i8 + k) = q0 | (q1 << 8) | (q2 << 16) | (q3 << 24);
    }
}

// ---------------------------------------------------------------------------
// 5. Tile Decoder -> row-major int8[ns, K] (+ scale)
// Grid: (ceil(n_tiles / 8), 1, 1), Block: (256, 1, 1)
// ---------------------------------------------------------------------------
kernel void hix2_ds41_trellismx_decode_i8_csf(
    constant Hix2Ds41TrellisDecodeArgs& args [[buffer(0)]],
    uint3 gid [[threadgroup_position_in_grid]],
    uint3 lid [[thread_position_in_threadgroup]]) {
    const uint32_t tid = lid.x;
    const uint32_t wave = tid >> 5;
    const uint32_t lane = tid & 31u;
    const uint32_t tile_idx = gid.x * 8u + wave;

    const Hix2Ds41TrellisDesc desc = *reinterpret_cast<device const Hix2Ds41TrellisDesc*>(args.desc_va);
    const uint32_t n_kt = args.k_cols >> 4;
    const uint32_t rt0 = args.r0 >> 4;
    const uint32_t n_rt_s = (args.ns + 15u) >> 4;
    if (tile_idx >= n_rt_s * n_kt) return;

    const uint32_t rt_local = tile_idx / n_kt;
    const uint32_t kt = tile_idx - rt_local * n_kt;
    const uint32_t rt = rt0 + rt_local;
    const uint32_t g_tile = rt * n_kt + kt;

    device const uint32_t* tile_u32 = reinterpret_cast<device const uint32_t*>(desc.trellis_va) +
        static_cast<uint64_t>(g_tile) * desc.words_per_tile;
    device int8_t* out_i8 = reinterpret_cast<device int8_t*>(args.out_i8_va);

    uint32_t wins[8];
    if (desc.bits == 4u) {
        const uint32_t tw = tile_u32[lane];
        tm_ring3_extract_lane_shfl(tw, 0u, lane, 4u, wins);
    } else {
        tm_ring3_extract_lane(tile_u32, lane, desc.bits, wins);
    }

    const uint32_t r = lane & 3u;
    const uint32_t n0 = 2u * (lane >> 3) + ((lane >> 2) & 1u);
    const uint32_t col32 = kt >> 1;

    threadgroup union {
        int8_t i8[8][16][16];
        float f32[8][16][16];
    } sTile;

    if (desc.rate != HIX2_TRELLIS_RATE_K4) {
        device const int8_t* lut_i8 = tm_lut_e2m1_i8_ptr(args.lut_e2m1_va);
        const uint32_t row0 = rt * 16u + n0;
        const uint32_t row1 = row0 + 8u;
        const uint32_t sh0 = tm_csf_block_shift(desc, row0, col32);
        const uint32_t sh1 = tm_csf_block_shift(desc, row1, col32);

        #pragma unroll
        for (uint32_t j = 0u; j < 8u; ++j) {
            const uint32_t jm = j & 3u;
            const uint32_t col_k = 2u * r + (((jm & 2u) << 2) | (jm & 1u));
            const uint32_t row_l = n0 + ((j >= 4u) ? 8u : 0u);
            const uint32_t sh = (j >= 4u) ? sh1 : sh0;
            sTile.i8[wave][row_l][col_k] = static_cast<int8_t>(static_cast<int32_t>(lut_i8[wins[j]]) << sh);
        }
        simdgroup_barrier(mem_flags::mem_threadgroup);

        if (lane < 16u) {
            const uint32_t out_row = rt_local * 16u + lane;
            if (out_row < args.ns) {
                const uint4 vec = *reinterpret_cast<threadgroup const uint4*>(&sTile.i8[wave][lane][0]);
                *reinterpret_cast<device uint4*>(out_i8 + static_cast<uint64_t>(out_row) * args.k_cols + kt * 16u) = vec;
            }
        }
        if (kt == 0u && args.out_scale_va != 0ull && lane < 16u) {
            const uint32_t out_row = rt_local * 16u + lane;
            if (out_row < args.ns) {
                device const uint8_t* bases = reinterpret_cast<device const uint8_t*>(desc.scale_base_va);
                reinterpret_cast<device float*>(args.out_scale_va)[out_row] = tm_rs_from_base(static_cast<uint32_t>(bases[rt * 16u + lane]));
            }
        }
    } else {
        device const uint8_t* lut8 = reinterpret_cast<device const uint8_t*>(args.lut_e4m3_va);
        device const uint8_t* sc_p = reinterpret_cast<device const uint8_t*>(desc.scale_meta_va);
        const uint32_t row0 = rt * 16u + n0;
        const uint32_t row1 = row0 + 8u;
        const float sc0 = tm_ue8m0_to_f32(sc_p[static_cast<uint64_t>(row0) * (args.k_cols >> 5) + col32]);
        const float sc1 = tm_ue8m0_to_f32(sc_p[static_cast<uint64_t>(row1) * (args.k_cols >> 5) + col32]);

        #pragma unroll
        for (uint32_t j = 0u; j < 8u; ++j) {
            const uint32_t jm = j & 3u;
            const uint32_t col_k = 2u * r + (((jm & 2u) << 2) | (jm & 1u));
            const uint32_t row_l = n0 + ((j >= 4u) ? 8u : 0u);
            const float sc = (j >= 4u) ? sc1 : sc0;
            sTile.f32[wave][row_l][col_k] = tm_lut_e4m3_f32(lut8, wins[j]) * sc;
        }
        simdgroup_barrier(mem_flags::mem_threadgroup);

        if (lane < 16u) {
            const uint32_t out_row = rt_local * 16u + lane;
            if (out_row < args.ns) {
                float amax = 0.0f;
                #pragma unroll
                for (uint32_t k = 0u; k < 16u; ++k) amax = fmax(amax, fabs(sTile.f32[wave][lane][k]));
                const float inv_s = (amax > 0.0f) ? (127.0f / amax) : 0.0f;
                uint32_t row_q[4];
                #pragma unroll
                for (uint32_t q = 0u; q < 4u; ++q) {
                    const uint32_t b0 = static_cast<uint32_t>(static_cast<uint8_t>(tm_f32_to_i8_rne(sTile.f32[wave][lane][q * 4u + 0u] * inv_s)));
                    const uint32_t b1 = static_cast<uint32_t>(static_cast<uint8_t>(tm_f32_to_i8_rne(sTile.f32[wave][lane][q * 4u + 1u] * inv_s)));
                    const uint32_t b2 = static_cast<uint32_t>(static_cast<uint8_t>(tm_f32_to_i8_rne(sTile.f32[wave][lane][q * 4u + 2u] * inv_s)));
                    const uint32_t b3 = static_cast<uint32_t>(static_cast<uint8_t>(tm_f32_to_i8_rne(sTile.f32[wave][lane][q * 4u + 3u] * inv_s)));
                    row_q[q] = b0 | (b1 << 8) | (b2 << 16) | (b3 << 24);
                }
                *reinterpret_cast<device uint4*>(out_i8 + static_cast<uint64_t>(out_row) * args.k_cols + kt * 16u) =
                    uint4(row_q[0], row_q[1], row_q[2], row_q[3]);
                if (args.out_scale_va != 0ull) {
                    reinterpret_cast<device uint16_t*>(args.out_scale_va)[static_cast<uint64_t>(out_row) * n_kt + kt] =
                        hix2_f2h_bits((amax > 0.0f) ? (amax / 127.0f) : 0.0f);
                }
            }
        }
    }
}

static inline uint2 tm_decode_wins_i8x4(
    device const int8_t* lut_i8,
    thread const uint32_t* wins,
    uint32_t sh0,
    uint32_t sh1) {
    const uint32_t wpack0 =
        static_cast<uint32_t>(static_cast<uint8_t>(lut_i8[wins[0]] << sh0)) |
        (static_cast<uint32_t>(static_cast<uint8_t>(lut_i8[wins[1]] << sh0)) << 8) |
        (static_cast<uint32_t>(static_cast<uint8_t>(lut_i8[wins[2]] << sh0)) << 16) |
        (static_cast<uint32_t>(static_cast<uint8_t>(lut_i8[wins[3]] << sh0)) << 24);
    const uint32_t wpack1 =
        static_cast<uint32_t>(static_cast<uint8_t>(lut_i8[wins[4]] << sh1)) |
        (static_cast<uint32_t>(static_cast<uint8_t>(lut_i8[wins[5]] << sh1)) << 8) |
        (static_cast<uint32_t>(static_cast<uint8_t>(lut_i8[wins[6]] << sh1)) << 16) |
        (static_cast<uint32_t>(static_cast<uint8_t>(lut_i8[wins[7]] << sh1)) << 24);
    return uint2(wpack0, wpack1);
}

// ---------------------------------------------------------------------------
// 6. Bucketed Small-M SIMDgroup-32 Decode / Verify GEMV (M = 1..8)
// Grid: (ceil(N/16), max_active_u, 1), Block: (128, 1, 1) — 4 SIMDgroups splitting K
// ---------------------------------------------------------------------------
kernel void hix2_ds41_trellismx_gemv_grouped(
    constant Hix2Ds41TrellisMoeBucketArgs& a [[buffer(0)]],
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
    const Hix2Ds41TrellisDesc desc = reinterpret_cast<device const Hix2Ds41TrellisDesc*>(a.descs_va)[eid];
    const uint32_t n_rt = desc.r_total >> 4;
    if (rt >= n_rt) return;

    const uint32_t tid = lid.x;
    const uint32_t wave = tid >> 5;
    const uint32_t lane = tid & 31u;
    const uint32_t K = desc.k_cols;
    const uint32_t n_kt = K >> 4;
    const uint32_t r = lane & 3u;
    const uint32_t n0 = 2u * (lane >> 3) + ((lane >> 2) & 1u);
    const uint32_t row0 = rt * 16u + n0;
    const uint32_t row1 = row0 + 8u;

    device const uint32_t* sorted_pairs = reinterpret_cast<device const uint32_t*>(a.sorted_pairs_va);
    device const int8_t* x_i8 = reinterpret_cast<device const int8_t*>(a.x_i8_va);
    device const float* x_sc = reinterpret_cast<device const float*>(a.x_sc_va);
    device const uint32_t* base_trellis = reinterpret_cast<device const uint32_t*>(desc.trellis_va) +
        static_cast<uint64_t>(rt) * n_kt * desc.words_per_tile;
    device uint16_t* out = reinterpret_cast<device uint16_t*>(a.out_va);

    threadgroup float sOut[4][8][16];
    threadgroup uint32_t sPids[8];
    threadgroup uint32_t sXrows[8];
    threadgroup float sXsc[8];

    for (uint32_t base_m = 0u; base_m < cnt; base_m += 8u) {
        const uint32_t m_cnt = min(8u, cnt - base_m);
        if (tid < m_cnt) {
            const uint32_t pid = sorted_pairs[start + base_m + tid];
            const uint32_t xrow = (a.x_is_pid != 0u || a.x_src_div <= 1u) ? pid : (pid / a.x_src_div);
            sPids[tid] = pid;
            sXrows[tid] = xrow;
            sXsc[tid] = x_sc[xrow];
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        if (desc.rate != HIX2_TRELLIS_RATE_K4) {
            device const int8_t* lut_i8 = tm_lut_e2m1_i8_ptr(a.lut_e2m1_va);
            device const uint8_t* bases = reinterpret_cast<device const uint8_t*>(desc.scale_base_va);
            device const uint8_t* metas = reinterpret_cast<device const uint8_t*>(desc.scale_meta_va);
            device const uint32_t* bps = reinterpret_cast<device const uint32_t*>(desc.scale_bp_va);
            const bool is_csf = (desc.flags & HIX2_TRELLIS_FLAG_CSF) != 0u;
            const uint32_t base0 = is_csf ? static_cast<uint32_t>(bases[row0]) : 0u;
            const uint32_t base1 = is_csf ? static_cast<uint32_t>(bases[row1]) : 0u;
            const uint32_t meta0 = (is_csf && metas != nullptr) ? static_cast<uint32_t>(metas[row0]) : 0u;
            const uint32_t meta1 = (is_csf && metas != nullptr) ? static_cast<uint32_t>(metas[row1]) : 0u;
            const uint32_t bm0 = meta0 & 3u;
            const uint32_t bm1 = meta1 & 3u;
            const bool has_exc0 = is_csf && ((meta0 & 0x80u) != 0u) && (desc.exc_row_off_va != 0ull);
            const bool has_exc1 = is_csf && ((meta1 & 0x80u) != 0u) && (desc.exc_row_off_va != 0ull);
            uint32_t e0_0 = 0u, e1_0 = 0u, e0_1 = 0u, e1_1 = 0u;
            device const uint16_t* exc_col = reinterpret_cast<device const uint16_t*>(desc.exc_col_va);
            device const uint8_t* exc_exp = reinterpret_cast<device const uint8_t*>(desc.exc_exp_va);
            if (has_exc0 || has_exc1) {
                device const uint32_t* exc_off = reinterpret_cast<device const uint32_t*>(desc.exc_row_off_va);
                if (has_exc0) { e0_0 = exc_off[row0]; e1_0 = exc_off[row0 + 1u]; }
                if (has_exc1) { e0_1 = exc_off[row1]; e1_1 = exc_off[row1 + 1u]; }
            }
            const uint64_t r0_bp_off = static_cast<uint64_t>(row0) * desc.bp_words;
            const uint64_t r1_bp_off = static_cast<uint64_t>(row1) * desc.bp_words;
            uint32_t cur_bw = 0xFFFFFFFFu;
            uint32_t cur_bp0 = 0u;
            uint32_t cur_bp1 = 0u;
            const uint32_t n_k32 = K >> 5;

            if (m_cnt == 1u) {
                int32_t acc0 = 0;
                int32_t acc1 = 0;
                device const int8_t* xp = x_i8 + static_cast<uint64_t>(sXrows[0]) * K;

                for (uint32_t col32 = wave; col32 < n_k32; col32 += 4u) {
                    uint32_t sh0 = 0u, sh1 = 0u;
                    if (is_csf) {
                        const uint32_t bw_idx = col32 >> 5;
                        if (bw_idx != cur_bw) {
                            cur_bw = bw_idx;
                            cur_bp0 = bps[r0_bp_off + bw_idx];
                            cur_bp1 = bps[r1_bp_off + bw_idx];
                        }
                        uint32_t ev0 = base0 + bm0 + ((cur_bp0 >> (col32 & 31u)) & 1u);
                        uint32_t ev1 = base1 + bm1 + ((cur_bp1 >> (col32 & 31u)) & 1u);
                        if (has_exc0) {
                            for (uint32_t i = e0_0; i < e1_0; ++i) {
                                if (static_cast<uint32_t>(exc_col[i]) == col32) { ev0 = static_cast<uint32_t>(exc_exp[i]); break; }
                            }
                        }
                        if (has_exc1) {
                            for (uint32_t i = e0_1; i < e1_1; ++i) {
                                if (static_cast<uint32_t>(exc_col[i]) == col32) { ev1 = static_cast<uint32_t>(exc_exp[i]); break; }
                            }
                        }
                        sh0 = (ev0 >= base0) ? (ev0 - base0) : 0u;
                        sh1 = (ev1 >= base1) ? (ev1 - base1) : 0u;
                    } else {
                        const uint32_t ev0 = static_cast<uint32_t>(metas[static_cast<uint64_t>(row0) * n_k32 + col32]);
                        const uint32_t ev1 = static_cast<uint32_t>(metas[static_cast<uint64_t>(row1) * n_k32 + col32]);
                        sh0 = (ev0 >= base0) ? (ev0 - base0) : 0u;
                        sh1 = (ev1 >= base1) ? (ev1 - base1) : 0u;
                    }

                    const uint32_t kt0 = col32 * 2u;
                    if (desc.bits == 2u) {
                        device const uint32_t* pair_p = base_trellis + static_cast<uint64_t>(kt0) * desc.words_per_tile;
                        const uint32_t tw_both = pair_p[lane];
                        #pragma unroll
                        for (uint32_t sub = 0u; sub < 2u; ++sub) {
                            uint32_t wins[8];
                            tm_ring3_extract_lane_shfl(tw_both, sub * 16u, lane, 2u, wins);
                            const uint2 wp = tm_decode_wins_i8x4(lut_i8, wins, sh0, sh1);
                            const uint32_t kx0 = (kt0 + sub) * 16u + 2u * r;
                            const uint32_t xlo = static_cast<uint32_t>(*reinterpret_cast<device const uint16_t*>(xp + kx0));
                            const uint32_t xhi = static_cast<uint32_t>(*reinterpret_cast<device const uint16_t*>(xp + kx0 + 8u));
                            const uint32_t xpack = xlo | (xhi << 16);
                            acc0 = hix2_dot_i8x4_s16(wp.x, xpack, acc0);
                            acc1 = hix2_dot_i8x4_s16(wp.y, xpack, acc1);
                        }
                    } else if (desc.bits == 3u) {
                        device const uint32_t* pair_p = base_trellis + static_cast<uint64_t>(kt0) * desc.words_per_tile;
                        const uint32_t tw_a = pair_p[lane];
                        const uint32_t tw_b = (lane < 16u) ? pair_p[32u + lane] : 0u;
                        const uint32_t s_a = simd_shuffle(tw_a, static_cast<ushort>((lane + 24u) & 31u));
                        const uint32_t s_b = simd_shuffle(tw_b, static_cast<ushort>((lane - 8u) & 15u));
                        const uint32_t tw_sub1 = (lane < 8u) ? s_a : s_b;
                        #pragma unroll
                        for (uint32_t sub = 0u; sub < 2u; ++sub) {
                            const uint32_t tw = (sub == 0u) ? tw_a : tw_sub1;
                            uint32_t wins[8];
                            tm_ring3_extract_lane_shfl(tw, 0u, lane, 3u, wins);
                            const uint2 wp = tm_decode_wins_i8x4(lut_i8, wins, sh0, sh1);
                            const uint32_t kx0 = (kt0 + sub) * 16u + 2u * r;
                            const uint32_t xlo = static_cast<uint32_t>(*reinterpret_cast<device const uint16_t*>(xp + kx0));
                            const uint32_t xhi = static_cast<uint32_t>(*reinterpret_cast<device const uint16_t*>(xp + kx0 + 8u));
                            const uint32_t xpack = xlo | (xhi << 16);
                            acc0 = hix2_dot_i8x4_s16(wp.x, xpack, acc0);
                            acc1 = hix2_dot_i8x4_s16(wp.y, xpack, acc1);
                        }
                    } else {
                        #pragma unroll
                        for (uint32_t sub = 0u; sub < 2u; ++sub) {
                            const uint32_t kt = kt0 + sub;
                            device const uint32_t* tile_p = base_trellis + static_cast<uint64_t>(kt) * desc.words_per_tile;
                            const uint32_t tw = (lane < desc.words_per_tile) ? tile_p[lane] : 0u;
                            uint32_t wins[8];
                            tm_ring3_extract_lane_shfl(tw, 0u, lane, desc.bits, wins);
                            const uint2 wp = tm_decode_wins_i8x4(lut_i8, wins, sh0, sh1);
                            const uint32_t kx0 = kt * 16u + 2u * r;
                            const uint32_t xlo = static_cast<uint32_t>(*reinterpret_cast<device const uint16_t*>(xp + kx0));
                            const uint32_t xhi = static_cast<uint32_t>(*reinterpret_cast<device const uint16_t*>(xp + kx0 + 8u));
                            const uint32_t xpack = xlo | (xhi << 16);
                            acc0 = hix2_dot_i8x4_s16(wp.x, xpack, acc0);
                            acc1 = hix2_dot_i8x4_s16(wp.y, xpack, acc1);
                        }
                    }
                }

                const float rs0 = tm_rs_from_base(base0);
                const float rs1 = tm_rs_from_base(base1);
                acc0 += simd_shuffle_xor(acc0, ushort(1));
                acc0 += simd_shuffle_xor(acc0, ushort(2));
                acc1 += simd_shuffle_xor(acc1, ushort(1));
                acc1 += simd_shuffle_xor(acc1, ushort(2));
                if (r == 0u) {
                    const float xs = sXsc[0];
                    sOut[wave][0][n0] = static_cast<float>(acc0) * rs0 * xs;
                    sOut[wave][0][n0 + 8u] = static_cast<float>(acc1) * rs1 * xs;
                }
            } else {
                int32_t acc0[8] = { 0, 0, 0, 0, 0, 0, 0, 0 };
                int32_t acc1[8] = { 0, 0, 0, 0, 0, 0, 0, 0 };

                for (uint32_t col32 = wave; col32 < n_k32; col32 += 4u) {
                    uint32_t sh0 = 0u, sh1 = 0u;
                    if (is_csf) {
                        const uint32_t bw_idx = col32 >> 5;
                        if (bw_idx != cur_bw) {
                            cur_bw = bw_idx;
                            cur_bp0 = bps[r0_bp_off + bw_idx];
                            cur_bp1 = bps[r1_bp_off + bw_idx];
                        }
                        uint32_t ev0 = base0 + bm0 + ((cur_bp0 >> (col32 & 31u)) & 1u);
                        uint32_t ev1 = base1 + bm1 + ((cur_bp1 >> (col32 & 31u)) & 1u);
                        if (has_exc0) {
                            for (uint32_t i = e0_0; i < e1_0; ++i) {
                                if (static_cast<uint32_t>(exc_col[i]) == col32) { ev0 = static_cast<uint32_t>(exc_exp[i]); break; }
                            }
                        }
                        if (has_exc1) {
                            for (uint32_t i = e0_1; i < e1_1; ++i) {
                                if (static_cast<uint32_t>(exc_col[i]) == col32) { ev1 = static_cast<uint32_t>(exc_exp[i]); break; }
                            }
                        }
                        sh0 = (ev0 >= base0) ? (ev0 - base0) : 0u;
                        sh1 = (ev1 >= base1) ? (ev1 - base1) : 0u;
                    } else {
                        const uint32_t ev0 = static_cast<uint32_t>(metas[static_cast<uint64_t>(row0) * n_k32 + col32]);
                        const uint32_t ev1 = static_cast<uint32_t>(metas[static_cast<uint64_t>(row1) * n_k32 + col32]);
                        sh0 = (ev0 >= base0) ? (ev0 - base0) : 0u;
                        sh1 = (ev1 >= base1) ? (ev1 - base1) : 0u;
                    }

                    const uint32_t kt0 = col32 * 2u;
                    if (desc.bits == 2u) {
                        device const uint32_t* pair_p = base_trellis + static_cast<uint64_t>(kt0) * desc.words_per_tile;
                        const uint32_t tw_both = pair_p[lane];
                        #pragma unroll
                        for (uint32_t sub = 0u; sub < 2u; ++sub) {
                            uint32_t wins[8];
                            tm_ring3_extract_lane_shfl(tw_both, sub * 16u, lane, 2u, wins);
                            const uint2 wp = tm_decode_wins_i8x4(lut_i8, wins, sh0, sh1);
                            const uint32_t kx0 = (kt0 + sub) * 16u + 2u * r;
                            const uint32_t kx1 = kx0 + 8u;
                            #pragma unroll
                            for (uint32_t m = 0u; m < 8u; ++m) {
                                if (m < m_cnt) {
                                    device const int8_t* xp = x_i8 + static_cast<uint64_t>(sXrows[m]) * K;
                                    const uint32_t xlo = static_cast<uint32_t>(*reinterpret_cast<device const uint16_t*>(xp + kx0));
                                    const uint32_t xhi = static_cast<uint32_t>(*reinterpret_cast<device const uint16_t*>(xp + kx1));
                                    const uint32_t xpack = xlo | (xhi << 16);
                                    acc0[m] = hix2_dot_i8x4_s16(wp.x, xpack, acc0[m]);
                                    acc1[m] = hix2_dot_i8x4_s16(wp.y, xpack, acc1[m]);
                                }
                            }
                        }
                    } else if (desc.bits == 3u) {
                        device const uint32_t* pair_p = base_trellis + static_cast<uint64_t>(kt0) * desc.words_per_tile;
                        const uint32_t tw_a = pair_p[lane];
                        const uint32_t tw_b = (lane < 16u) ? pair_p[32u + lane] : 0u;
                        const uint32_t s_a = simd_shuffle(tw_a, static_cast<ushort>((lane + 24u) & 31u));
                        const uint32_t s_b = simd_shuffle(tw_b, static_cast<ushort>((lane - 8u) & 15u));
                        const uint32_t tw_sub1 = (lane < 8u) ? s_a : s_b;
                        #pragma unroll
                        for (uint32_t sub = 0u; sub < 2u; ++sub) {
                            const uint32_t tw = (sub == 0u) ? tw_a : tw_sub1;
                            uint32_t wins[8];
                            tm_ring3_extract_lane_shfl(tw, 0u, lane, 3u, wins);
                            const uint2 wp = tm_decode_wins_i8x4(lut_i8, wins, sh0, sh1);
                            const uint32_t kx0 = (kt0 + sub) * 16u + 2u * r;
                            const uint32_t kx1 = kx0 + 8u;
                            #pragma unroll
                            for (uint32_t m = 0u; m < 8u; ++m) {
                                if (m < m_cnt) {
                                    device const int8_t* xp = x_i8 + static_cast<uint64_t>(sXrows[m]) * K;
                                    const uint32_t xlo = static_cast<uint32_t>(*reinterpret_cast<device const uint16_t*>(xp + kx0));
                                    const uint32_t xhi = static_cast<uint32_t>(*reinterpret_cast<device const uint16_t*>(xp + kx1));
                                    const uint32_t xpack = xlo | (xhi << 16);
                                    acc0[m] = hix2_dot_i8x4_s16(wp.x, xpack, acc0[m]);
                                    acc1[m] = hix2_dot_i8x4_s16(wp.y, xpack, acc1[m]);
                                }
                            }
                        }
                    } else {
                        #pragma unroll
                        for (uint32_t sub = 0u; sub < 2u; ++sub) {
                            const uint32_t kt = kt0 + sub;
                            device const uint32_t* tile_p = base_trellis + static_cast<uint64_t>(kt) * desc.words_per_tile;
                            const uint32_t tw = (lane < desc.words_per_tile) ? tile_p[lane] : 0u;
                            uint32_t wins[8];
                            tm_ring3_extract_lane_shfl(tw, 0u, lane, desc.bits, wins);
                            const uint2 wp = tm_decode_wins_i8x4(lut_i8, wins, sh0, sh1);
                            const uint32_t kx0 = kt * 16u + 2u * r;
                            const uint32_t kx1 = kx0 + 8u;
                            #pragma unroll
                            for (uint32_t m = 0u; m < 8u; ++m) {
                                if (m < m_cnt) {
                                    device const int8_t* xp = x_i8 + static_cast<uint64_t>(sXrows[m]) * K;
                                    const uint32_t xlo = static_cast<uint32_t>(*reinterpret_cast<device const uint16_t*>(xp + kx0));
                                    const uint32_t xhi = static_cast<uint32_t>(*reinterpret_cast<device const uint16_t*>(xp + kx1));
                                    const uint32_t xpack = xlo | (xhi << 16);
                                    acc0[m] = hix2_dot_i8x4_s16(wp.x, xpack, acc0[m]);
                                    acc1[m] = hix2_dot_i8x4_s16(wp.y, xpack, acc1[m]);
                                }
                            }
                        }
                    }
                }

                const float rs0 = tm_rs_from_base(base0);
                const float rs1 = tm_rs_from_base(base1);

                #pragma unroll
                for (uint32_t m = 0u; m < 8u; ++m) {
                    if (m < m_cnt) {
                        int32_t s0 = acc0[m];
                        s0 += simd_shuffle_xor(s0, ushort(1));
                        s0 += simd_shuffle_xor(s0, ushort(2));
                        int32_t s1 = acc1[m];
                        s1 += simd_shuffle_xor(s1, ushort(1));
                        s1 += simd_shuffle_xor(s1, ushort(2));
                        if (r == 0u) {
                            const float xs = sXsc[m];
                            sOut[wave][m][n0] = static_cast<float>(s0) * rs0 * xs;
                            sOut[wave][m][n0 + 8u] = static_cast<float>(s1) * rs1 * xs;
                        }
                    }
                }
            }
        } else {
            device const uint8_t* lut8 = reinterpret_cast<device const uint8_t*>(a.lut_e4m3_va);
            device const uint8_t* sc_p = reinterpret_cast<device const uint8_t*>(desc.scale_meta_va);
            const uint32_t n_k32 = K >> 5;
            float facc0[8] = { 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f };
            float facc1[8] = { 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f };

            for (uint32_t kt = wave; kt < n_kt; kt += 4u) {
                device const uint32_t* tile_p = base_trellis + static_cast<uint64_t>(kt) * desc.words_per_tile;
                uint32_t wins[8];
                tm_ring3_extract_lane(tile_p, lane, desc.bits, wins);

                const uint32_t col32 = kt >> 1;
                const float sc0 = tm_ue8m0_to_f32(sc_p[static_cast<uint64_t>(row0) * n_k32 + col32]);
                const float sc1 = tm_ue8m0_to_f32(sc_p[static_cast<uint64_t>(row1) * n_k32 + col32]);
                float wf[8];
                #pragma unroll
                for (int j = 0; j < 4; ++j) wf[j] = tm_lut_e4m3_f32(lut8, wins[j]) * sc0;
                #pragma unroll
                for (int j = 4; j < 8; ++j) wf[j] = tm_lut_e4m3_f32(lut8, wins[j]) * sc1;

                const uint32_t kx0 = kt * 16u + 2u * r;
                const uint32_t kx1 = kx0 + 8u;
                #pragma unroll
                for (uint32_t m = 0u; m < 8u; ++m) {
                    if (m < m_cnt) {
                        device const int8_t* xp = x_i8 + static_cast<uint64_t>(sXrows[m]) * K;
                        const float x0 = static_cast<float>(xp[kx0 + 0u]);
                        const float x1 = static_cast<float>(xp[kx0 + 1u]);
                        const float x2 = static_cast<float>(xp[kx1 + 0u]);
                        const float x3 = static_cast<float>(xp[kx1 + 1u]);
                        facc0[m] += wf[0] * x0 + wf[1] * x1 + wf[2] * x2 + wf[3] * x3;
                        facc1[m] += wf[4] * x0 + wf[5] * x1 + wf[6] * x2 + wf[7] * x3;
                    }
                }
            }

            #pragma unroll
            for (uint32_t m = 0u; m < 8u; ++m) {
                if (m < m_cnt) {
                    float v0 = facc0[m];
                    v0 += simd_shuffle_xor(v0, ushort(1));
                    v0 += simd_shuffle_xor(v0, ushort(2));
                    float v1 = facc1[m];
                    v1 += simd_shuffle_xor(v1, ushort(1));
                    v1 += simd_shuffle_xor(v1, ushort(2));
                    if (r == 0u) {
                        const float xs = sXsc[m];
                        sOut[wave][m][n0] = v0 * xs;
                        sOut[wave][m][n0 + 8u] = v1 * xs;
                    }
                }
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        if (tid < m_cnt * 16u) {
            const uint32_t m = tid >> 4;
            const uint32_t row_l = tid & 15u;
            const float sum = sOut[0][m][row_l] + sOut[1][m][row_l] + sOut[2][m][row_l] + sOut[3][m][row_l];
            out[static_cast<uint64_t>(sPids[m]) * a.out_stride + rt * 16u + row_l] = hix2_f2h_bits(sum);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
}

// ---------------------------------------------------------------------------
// 6b. Register-Lean 8-Wave Bucketed Small-M GEMV (K2/K3/K4 fast path)
// Grid: (ceil(N/16), max_active_u, 1), Block: (256, 1, 1) (8 SIMDgroups)
// ---------------------------------------------------------------------------
kernel void hix2_ds41_trellismx_gemv_fast(
    constant Hix2Ds41TrellisMoeBucketArgs& a [[buffer(0)]],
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
    const Hix2Ds41TrellisDesc desc = reinterpret_cast<device const Hix2Ds41TrellisDesc*>(a.descs_va)[eid];
    const uint32_t n_rt = desc.r_total >> 4;
    if (rt >= n_rt) return;

    const uint32_t tid = lid.x;
    const uint32_t wave = tid >> 5;
    const uint32_t lane = tid & 31u;
    const uint32_t K = desc.k_cols;
    const uint32_t n_kt = K >> 4;
    const uint32_t n_k32 = K >> 5;
    const uint32_t r = lane & 3u;
    const uint32_t n0 = 2u * (lane >> 3) + ((lane >> 2) & 1u);
    const uint32_t row0 = rt * 16u + n0;
    const uint32_t row1 = row0 + 8u;
    const uint32_t bits = desc.bits;

    device const int8_t* lut_i8 = tm_lut_e2m1_i8_ptr(a.lut_e2m1_va);
    device const uint32_t* sorted_pairs = reinterpret_cast<device const uint32_t*>(a.sorted_pairs_va);
    device const int8_t* x_i8 = reinterpret_cast<device const int8_t*>(a.x_i8_va);
    device const float* x_sc = reinterpret_cast<device const float*>(a.x_sc_va);
    device const uint32_t* base_trellis = reinterpret_cast<device const uint32_t*>(desc.trellis_va) +
        static_cast<uint64_t>(rt) * n_kt * desc.words_per_tile;
    device uint16_t* out = reinterpret_cast<device uint16_t*>(a.out_va);

    device const uint8_t* bases = reinterpret_cast<device const uint8_t*>(desc.scale_base_va);
    device const uint8_t* metas = reinterpret_cast<device const uint8_t*>(desc.scale_meta_va);
    device const uint32_t* bps = reinterpret_cast<device const uint32_t*>(desc.scale_bp_va);
    const bool is_csf = (desc.flags & HIX2_TRELLIS_FLAG_CSF) != 0u;
    const uint32_t base0 = is_csf ? static_cast<uint32_t>(bases[row0]) : 0u;
    const uint32_t base1 = is_csf ? static_cast<uint32_t>(bases[row1]) : 0u;
    const uint32_t meta0 = (is_csf && metas != nullptr) ? static_cast<uint32_t>(metas[row0]) : 0u;
    const uint32_t meta1 = (is_csf && metas != nullptr) ? static_cast<uint32_t>(metas[row1]) : 0u;
    const uint32_t bm0 = meta0 & 3u;
    const uint32_t bm1 = meta1 & 3u;
    const bool has_exc0 = is_csf && ((meta0 & 0x80u) != 0u) && (desc.exc_row_off_va != 0ull);
    const bool has_exc1 = is_csf && ((meta1 & 0x80u) != 0u) && (desc.exc_row_off_va != 0ull);
    uint32_t e0_0 = 0u, e1_0 = 0u, e0_1 = 0u, e1_1 = 0u;
    device const uint16_t* exc_col = reinterpret_cast<device const uint16_t*>(desc.exc_col_va);
    device const uint8_t* exc_exp = reinterpret_cast<device const uint8_t*>(desc.exc_exp_va);
    if (has_exc0 || has_exc1) {
        device const uint32_t* exc_off = reinterpret_cast<device const uint32_t*>(desc.exc_row_off_va);
        if (has_exc0) { e0_0 = exc_off[row0]; e1_0 = exc_off[row0 + 1u]; }
        if (has_exc1) { e0_1 = exc_off[row1]; e1_1 = exc_off[row1 + 1u]; }
    }
    const uint64_t r0_bp_off = static_cast<uint64_t>(row0) * desc.bp_words;
    const uint64_t r1_bp_off = static_cast<uint64_t>(row1) * desc.bp_words;
    const float rs0 = tm_rs_from_base(base0);
    const float rs1 = tm_rs_from_base(base1);

    threadgroup uint32_t s_pids[8];
    threadgroup uint64_t s_xoffs[8];
    threadgroup float s_xscs[8];
    threadgroup float s_acc0[8][16];

    const uint32_t ring_sz = 8u * bits;
    const uint32_t b1 = (8u * lane + 257u) * bits;
    const uint32_t b0 = b1 - 16u;
    const uint32_t b2 = b1 + 7u * bits;
    const uint32_t i0 = b0 >> 5;
    const uint32_t i2 = (b2 - 1u) >> 5;
    const uint32_t span = i2 - i0;
    const uint32_t ia = (i0 >= ring_sz) ? (i0 - ring_sz) : i0;
    const uint32_t ib = (i2 >= ring_sz) ? (i2 - ring_sz) : i2;
    const uint32_t im_raw = i0 + 1u;
    const uint32_t im = (im_raw >= ring_sz) ? (im_raw - ring_sz) : im_raw;
    const uint32_t s2 = (i2 + 1u) * 32u - b2;

    for (uint32_t base_m = 0u; base_m < cnt; base_m += 8u) {
        const uint32_t c_n = min(8u, cnt - base_m);
        if (tid < c_n) {
            const uint32_t pid = sorted_pairs[start + base_m + tid];
            const uint32_t xrow = (a.x_is_pid != 0u || a.x_src_div <= 1u) ? pid : (pid / a.x_src_div);
            s_pids[tid] = pid;
            s_xoffs[tid] = static_cast<uint64_t>(xrow) * K;
            s_xscs[tid] = x_sc[xrow];
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        if (desc.rate == HIX2_TRELLIS_RATE_K4) {
            device const uint8_t* lut8 = reinterpret_cast<device const uint8_t*>(a.lut_e4m3_va);
            float facc0[8] = { 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f };
            float facc1[8] = { 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f };

            for (uint32_t col32 = wave; col32 < n_k32; col32 += 8u) {
                const float sc0 = tm_ue8m0_to_f32(metas[static_cast<uint64_t>(row0) * n_k32 + col32]);
                const float sc1 = tm_ue8m0_to_f32(metas[static_cast<uint64_t>(row1) * n_k32 + col32]);
                const uint32_t kt0 = col32 * 2u;
                device const uint32_t* pair_p = base_trellis + static_cast<uint64_t>(kt0) * 32u;
                const uint32_t tw0 = pair_p[lane];
                const uint32_t tw1 = pair_p[32u + lane];
                uint32_t wins0[8], wins1[8];
                tm_ring3_extract_lane_shfl(tw0, 0u, lane, 4u, wins0);
                tm_ring3_extract_lane_shfl(tw1, 0u, lane, 4u, wins1);
                float wf0[8], wf1[8];
                #pragma unroll
                for (int j = 0; j < 4; ++j) {
                    wf0[j] = tm_lut_e4m3_f32(lut8, wins0[j]) * sc0;
                    wf1[j] = tm_lut_e4m3_f32(lut8, wins1[j]) * sc0;
                }
                #pragma unroll
                for (int j = 4; j < 8; ++j) {
                    wf0[j] = tm_lut_e4m3_f32(lut8, wins0[j]) * sc1;
                    wf1[j] = tm_lut_e4m3_f32(lut8, wins1[j]) * sc1;
                }
                const uint32_t kx_a = kt0 * 16u + 2u * r;
                const uint32_t kx_b = (kt0 + 1u) * 16u + 2u * r;
                for (uint32_t mi = 0u; mi < c_n; ++mi) {
                    device const int8_t* xp = x_i8 + s_xoffs[mi];
                    const float x0a = static_cast<float>(xp[kx_a + 0u]);
                    const float x1a = static_cast<float>(xp[kx_a + 1u]);
                    const float x2a = static_cast<float>(xp[kx_a + 8u]);
                    const float x3a = static_cast<float>(xp[kx_a + 9u]);
                    const float x0b = static_cast<float>(xp[kx_b + 0u]);
                    const float x1b = static_cast<float>(xp[kx_b + 1u]);
                    const float x2b = static_cast<float>(xp[kx_b + 8u]);
                    const float x3b = static_cast<float>(xp[kx_b + 9u]);
                    facc0[mi] += wf0[0] * x0a + wf0[1] * x1a + wf0[2] * x2a + wf0[3] * x3a +
                                 wf1[0] * x0b + wf1[1] * x1b + wf1[2] * x2b + wf1[3] * x3b;
                    facc1[mi] += wf0[4] * x0a + wf0[5] * x1a + wf0[6] * x2a + wf0[7] * x3a +
                                 wf1[4] * x0b + wf1[5] * x1b + wf1[6] * x2b + wf1[7] * x3b;
                }
            }

            for (uint32_t mi = 0u; mi < c_n; ++mi) {
                float a0 = facc0[mi];
                float a1 = facc1[mi];
                a0 += simd_shuffle_xor(a0, ushort(1));
                a0 += simd_shuffle_xor(a0, ushort(2));
                a1 += simd_shuffle_xor(a1, ushort(1));
                a1 += simd_shuffle_xor(a1, ushort(2));
                if (r == 0u) {
                    const float xs = s_xscs[mi];
                    s_acc0[wave][n0] = a0 * xs;
                    s_acc0[wave][n0 + 8u] = a1 * xs;
                }
                threadgroup_barrier(mem_flags::mem_threadgroup);
                if (tid < 16u) {
                    const float sum0 = s_acc0[0][tid] + s_acc0[1][tid] + s_acc0[2][tid] + s_acc0[3][tid] +
                        s_acc0[4][tid] + s_acc0[5][tid] + s_acc0[6][tid] + s_acc0[7][tid];
                    out[static_cast<uint64_t>(s_pids[mi]) * a.out_stride + rt * 16u + tid] = hix2_f2h_bits(sum0);
                }
                if ((mi + 1u) < c_n) threadgroup_barrier(mem_flags::mem_threadgroup);
            }
        } else if (c_n == 1u) {
            device const int8_t* xp0 = x_i8 + s_xoffs[0];
            int32_t acc0 = 0;
            int32_t acc1 = 0;
            uint32_t cur_bw = 0xFFFFFFFFu;
            uint32_t cur_bp0 = 0u, cur_bp1 = 0u;

            for (uint32_t col32 = wave; col32 < n_k32; col32 += 8u) {
                uint32_t sh0 = 0u, sh1 = 0u;
                if (is_csf) {
                    const uint32_t bw_idx = col32 >> 5;
                    if (bw_idx != cur_bw) {
                        cur_bw = bw_idx;
                        cur_bp0 = bps[r0_bp_off + bw_idx];
                        cur_bp1 = bps[r1_bp_off + bw_idx];
                    }
                    uint32_t ev0 = base0 + bm0 + ((cur_bp0 >> (col32 & 31u)) & 1u);
                    uint32_t ev1 = base1 + bm1 + ((cur_bp1 >> (col32 & 31u)) & 1u);
                    if (has_exc0) {
                        for (uint32_t i = e0_0; i < e1_0; ++i) {
                            if (static_cast<uint32_t>(exc_col[i]) == col32) { ev0 = static_cast<uint32_t>(exc_exp[i]); break; }
                        }
                    }
                    if (has_exc1) {
                        for (uint32_t i = e0_1; i < e1_1; ++i) {
                            if (static_cast<uint32_t>(exc_col[i]) == col32) { ev1 = static_cast<uint32_t>(exc_exp[i]); break; }
                        }
                    }
                    sh0 = (ev0 >= base0) ? (ev0 - base0) : 0u;
                    sh1 = (ev1 >= base1) ? (ev1 - base1) : 0u;
                } else {
                    const uint32_t ev0 = static_cast<uint32_t>(metas[static_cast<uint64_t>(row0) * n_k32 + col32]);
                    const uint32_t ev1 = static_cast<uint32_t>(metas[static_cast<uint64_t>(row1) * n_k32 + col32]);
                    sh0 = (ev0 >= base0) ? (ev0 - base0) : 0u;
                    sh1 = (ev1 >= base1) ? (ev1 - base1) : 0u;
                }

                const uint32_t kt0 = col32 * 2u;
                device const uint32_t* pair_p = base_trellis + static_cast<uint64_t>(kt0) * desc.words_per_tile;
                const uint4 x4_0 = *reinterpret_cast<device const uint4*>(xp0 + kt0 * 16u);
                const uint4 x4_1 = *reinterpret_cast<device const uint4*>(xp0 + (kt0 + 1u) * 16u);
                const uint32_t xp_lo0 = ((r & 2u) == 0u) ? x4_0.x : x4_0.y;
                const uint32_t xp_hi0 = ((r & 2u) == 0u) ? x4_0.z : x4_0.w;
                const uint32_t xpack_s0 = ((r & 1u) == 0u)
                    ? ((xp_lo0 & 0xFFFFu) | ((xp_hi0 & 0xFFFFu) << 16))
                    : ((xp_lo0 >> 16) | (xp_hi0 & 0xFFFF0000u));
                const uint32_t xp_lo1 = ((r & 2u) == 0u) ? x4_1.x : x4_1.y;
                const uint32_t xp_hi1 = ((r & 2u) == 0u) ? x4_1.z : x4_1.w;
                const uint32_t xpack_s1 = ((r & 1u) == 0u)
                    ? ((xp_lo1 & 0xFFFFu) | ((xp_hi1 & 0xFFFFu) << 16))
                    : ((xp_lo1 >> 16) | (xp_hi1 & 0xFFFF0000u));

                if (bits == 2u) {
                    const uint32_t tw = pair_p[lane];
                    uint32_t wins0[8], wins1[8];
                    tm_ring3_extract_words_32(simd_shuffle(tw, static_cast<ushort>(ia)), 0u, simd_shuffle(tw, static_cast<ushort>(ib)), span, s2, 2u, wins0);
                    tm_ring3_extract_words_32(simd_shuffle(tw, static_cast<ushort>(16u + ia)), 0u, simd_shuffle(tw, static_cast<ushort>(16u + ib)), span, s2, 2u, wins1);
                    const uint2 wp0 = tm_decode_wins_i8x4(lut_i8, wins0, sh0, sh1);
                    const uint2 wp1 = tm_decode_wins_i8x4(lut_i8, wins1, sh0, sh1);
                    acc0 = hix2_dot_i8x4_s16(wp0.x, xpack_s0, acc0);
                    acc1 = hix2_dot_i8x4_s16(wp0.y, xpack_s0, acc1);
                    acc0 = hix2_dot_i8x4_s16(wp1.x, xpack_s1, acc0);
                    acc1 = hix2_dot_i8x4_s16(wp1.y, xpack_s1, acc1);
                } else if (bits == 3u) {
                    const uint32_t tw0 = pair_p[lane];
                    const uint32_t tw1 = (lane < 16u) ? pair_p[32u + lane] : 0u;
                    #pragma unroll
                    for (uint32_t sub = 0u; sub < 2u; ++sub) {
                        const uint32_t base_w = sub * 24u;
                        const uint32_t ia_idx = base_w + ia;
                        const uint32_t im_idx = base_w + im;
                        const uint32_t ib_idx = base_w + ib;
                        const uint32_t w_ia_0 = simd_shuffle(tw0, static_cast<ushort>(ia_idx & 31u));
                        const uint32_t w_ia_1 = simd_shuffle(tw1, static_cast<ushort>(ia_idx & 15u));
                        const uint32_t w_im_0 = simd_shuffle(tw0, static_cast<ushort>(im_idx & 31u));
                        const uint32_t w_im_1 = simd_shuffle(tw1, static_cast<ushort>(im_idx & 15u));
                        const uint32_t w_ib_0 = simd_shuffle(tw0, static_cast<ushort>(ib_idx & 31u));
                        const uint32_t w_ib_1 = simd_shuffle(tw1, static_cast<ushort>(ib_idx & 15u));
                        const uint32_t w_ia = (ia_idx < 32u) ? w_ia_0 : w_ia_1;
                        const uint32_t w_im = (im_idx < 32u) ? w_im_0 : w_im_1;
                        const uint32_t w_ib = (ib_idx < 32u) ? w_ib_0 : w_ib_1;
                        uint32_t wins[8];
                        tm_ring3_extract_words_32(w_ia, w_im, w_ib, span, s2, 3u, wins);
                        const uint2 wp = tm_decode_wins_i8x4(lut_i8, wins, sh0, sh1);
                        const uint32_t xpack0 = (sub == 0u) ? xpack_s0 : xpack_s1;
                        acc0 = hix2_dot_i8x4_s16(wp.x, xpack0, acc0);
                        acc1 = hix2_dot_i8x4_s16(wp.y, xpack0, acc1);
                    }
                } else {
                    #pragma unroll
                    for (uint32_t sub = 0u; sub < 2u; ++sub) {
                        device const uint32_t* tile_p = pair_p + static_cast<uint64_t>(sub) * desc.words_per_tile;
                        const uint32_t tw = (lane < desc.words_per_tile) ? tile_p[lane] : 0u;
                        uint32_t wins[8];
                        tm_ring3_extract_lane_shfl(tw, 0u, lane, bits, wins);
                        const uint2 wp = tm_decode_wins_i8x4(lut_i8, wins, sh0, sh1);
                        const uint32_t xpack0 = (sub == 0u) ? xpack_s0 : xpack_s1;
                        acc0 = hix2_dot_i8x4_s16(wp.x, xpack0, acc0);
                        acc1 = hix2_dot_i8x4_s16(wp.y, xpack0, acc1);
                    }
                }
            }

            acc0 += simd_shuffle_xor(acc0, ushort(1));
            acc0 += simd_shuffle_xor(acc0, ushort(2));
            acc1 += simd_shuffle_xor(acc1, ushort(1));
            acc1 += simd_shuffle_xor(acc1, ushort(2));
            if (r == 0u) {
                const float xs0 = s_xscs[0];
                s_acc0[wave][n0] = static_cast<float>(acc0) * rs0 * xs0;
                s_acc0[wave][n0 + 8u] = static_cast<float>(acc1) * rs1 * xs0;
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);

            if (tid < 16u) {
                const float sum0 = s_acc0[0][tid] + s_acc0[1][tid] + s_acc0[2][tid] + s_acc0[3][tid] +
                    s_acc0[4][tid] + s_acc0[5][tid] + s_acc0[6][tid] + s_acc0[7][tid];
                out[static_cast<uint64_t>(s_pids[0]) * a.out_stride + rt * 16u + tid] = hix2_f2h_bits(sum0);
            }
        } else {
            int32_t acc0_v[8] = { 0, 0, 0, 0, 0, 0, 0, 0 };
            int32_t acc1_v[8] = { 0, 0, 0, 0, 0, 0, 0, 0 };
            uint32_t cur_bw = 0xFFFFFFFFu;
            uint32_t cur_bp0 = 0u, cur_bp1 = 0u;

            for (uint32_t col32 = wave; col32 < n_k32; col32 += 8u) {
                uint32_t sh0 = 0u, sh1 = 0u;
                if (is_csf) {
                    const uint32_t bw_idx = col32 >> 5;
                    if (bw_idx != cur_bw) {
                        cur_bw = bw_idx;
                        cur_bp0 = bps[r0_bp_off + bw_idx];
                        cur_bp1 = bps[r1_bp_off + bw_idx];
                    }
                    uint32_t ev0 = base0 + bm0 + ((cur_bp0 >> (col32 & 31u)) & 1u);
                    uint32_t ev1 = base1 + bm1 + ((cur_bp1 >> (col32 & 31u)) & 1u);
                    if (has_exc0) {
                        for (uint32_t i = e0_0; i < e1_0; ++i) {
                            if (static_cast<uint32_t>(exc_col[i]) == col32) { ev0 = static_cast<uint32_t>(exc_exp[i]); break; }
                        }
                    }
                    if (has_exc1) {
                        for (uint32_t i = e0_1; i < e1_1; ++i) {
                            if (static_cast<uint32_t>(exc_col[i]) == col32) { ev1 = static_cast<uint32_t>(exc_exp[i]); break; }
                        }
                    }
                    sh0 = (ev0 >= base0) ? (ev0 - base0) : 0u;
                    sh1 = (ev1 >= base1) ? (ev1 - base1) : 0u;
                } else {
                    const uint32_t ev0 = static_cast<uint32_t>(metas[static_cast<uint64_t>(row0) * n_k32 + col32]);
                    const uint32_t ev1 = static_cast<uint32_t>(metas[static_cast<uint64_t>(row1) * n_k32 + col32]);
                    sh0 = (ev0 >= base0) ? (ev0 - base0) : 0u;
                    sh1 = (ev1 >= base1) ? (ev1 - base1) : 0u;
                }

                const uint32_t kt0 = col32 * 2u;
                device const uint32_t* pair_p = base_trellis + static_cast<uint64_t>(kt0) * desc.words_per_tile;
                uint2 wp0, wp1;
                if (bits == 2u) {
                    const uint32_t tw = pair_p[lane];
                    uint32_t wins0[8], wins1[8];
                    tm_ring3_extract_words_32(simd_shuffle(tw, static_cast<ushort>(ia)), 0u, simd_shuffle(tw, static_cast<ushort>(ib)), span, s2, 2u, wins0);
                    tm_ring3_extract_words_32(simd_shuffle(tw, static_cast<ushort>(16u + ia)), 0u, simd_shuffle(tw, static_cast<ushort>(16u + ib)), span, s2, 2u, wins1);
                    wp0 = tm_decode_wins_i8x4(lut_i8, wins0, sh0, sh1);
                    wp1 = tm_decode_wins_i8x4(lut_i8, wins1, sh0, sh1);
                } else if (bits == 3u) {
                    const uint32_t tw0 = pair_p[lane];
                    const uint32_t tw1 = (lane < 16u) ? pair_p[32u + lane] : 0u;
                    uint32_t wins0[8], wins1[8];
                    tm_ring3_extract_words_32(
                        simd_shuffle(tw0, static_cast<ushort>(ia)),
                        simd_shuffle(tw0, static_cast<ushort>(im)),
                        simd_shuffle(tw0, static_cast<ushort>(ib)),
                        span, s2, 3u, wins0);
                    const uint32_t ia1 = 24u + ia;
                    const uint32_t im1 = 24u + im;
                    const uint32_t ib1 = 24u + ib;
                    const uint32_t w_ia1_0 = simd_shuffle(tw0, static_cast<ushort>(ia1 & 31u));
                    const uint32_t w_ia1_1 = simd_shuffle(tw1, static_cast<ushort>(ia1 & 15u));
                    const uint32_t w_im1_0 = simd_shuffle(tw0, static_cast<ushort>(im1 & 31u));
                    const uint32_t w_im1_1 = simd_shuffle(tw1, static_cast<ushort>(im1 & 15u));
                    const uint32_t w_ib1_0 = simd_shuffle(tw0, static_cast<ushort>(ib1 & 31u));
                    const uint32_t w_ib1_1 = simd_shuffle(tw1, static_cast<ushort>(ib1 & 15u));
                    tm_ring3_extract_words_32(
                        (ia1 < 32u) ? w_ia1_0 : w_ia1_1,
                        (im1 < 32u) ? w_im1_0 : w_im1_1,
                        (ib1 < 32u) ? w_ib1_0 : w_ib1_1,
                        span, s2, 3u, wins1);
                    wp0 = tm_decode_wins_i8x4(lut_i8, wins0, sh0, sh1);
                    wp1 = tm_decode_wins_i8x4(lut_i8, wins1, sh0, sh1);
                } else {
                    device const uint32_t* t0p = pair_p;
                    device const uint32_t* t1p = pair_p + desc.words_per_tile;
                    uint32_t wins0[8], wins1[8];
                    tm_ring3_extract_lane_shfl((lane < desc.words_per_tile) ? t0p[lane] : 0u, 0u, lane, bits, wins0);
                    tm_ring3_extract_lane_shfl((lane < desc.words_per_tile) ? t1p[lane] : 0u, 0u, lane, bits, wins1);
                    wp0 = tm_decode_wins_i8x4(lut_i8, wins0, sh0, sh1);
                    wp1 = tm_decode_wins_i8x4(lut_i8, wins1, sh0, sh1);
                }

                for (uint32_t mi = 0u; mi < c_n; ++mi) {
                    device const int8_t* xp = x_i8 + s_xoffs[mi];
                    const uint4 x4_0 = *reinterpret_cast<device const uint4*>(xp + kt0 * 16u);
                    const uint4 x4_1 = *reinterpret_cast<device const uint4*>(xp + (kt0 + 1u) * 16u);
                    const uint32_t xp_lo0 = ((r & 2u) == 0u) ? x4_0.x : x4_0.y;
                    const uint32_t xp_hi0 = ((r & 2u) == 0u) ? x4_0.z : x4_0.w;
                    const uint32_t xpack0 = ((r & 1u) == 0u)
                        ? ((xp_lo0 & 0xFFFFu) | ((xp_hi0 & 0xFFFFu) << 16))
                        : ((xp_lo0 >> 16) | (xp_hi0 & 0xFFFF0000u));
                    const uint32_t xp_lo1 = ((r & 2u) == 0u) ? x4_1.x : x4_1.y;
                    const uint32_t xp_hi1 = ((r & 2u) == 0u) ? x4_1.z : x4_1.w;
                    const uint32_t xpack1 = ((r & 1u) == 0u)
                        ? ((xp_lo1 & 0xFFFFu) | ((xp_hi1 & 0xFFFFu) << 16))
                        : ((xp_lo1 >> 16) | (xp_hi1 & 0xFFFF0000u));
                    acc0_v[mi] = hix2_dot_i8x4_s16(wp0.x, xpack0, acc0_v[mi]);
                    acc1_v[mi] = hix2_dot_i8x4_s16(wp0.y, xpack0, acc1_v[mi]);
                    acc0_v[mi] = hix2_dot_i8x4_s16(wp1.x, xpack1, acc0_v[mi]);
                    acc1_v[mi] = hix2_dot_i8x4_s16(wp1.y, xpack1, acc1_v[mi]);
                }
            }

            for (uint32_t mi = 0u; mi < c_n; ++mi) {
                int32_t a0 = acc0_v[mi];
                int32_t a1 = acc1_v[mi];
                a0 += simd_shuffle_xor(a0, ushort(1));
                a0 += simd_shuffle_xor(a0, ushort(2));
                a1 += simd_shuffle_xor(a1, ushort(1));
                a1 += simd_shuffle_xor(a1, ushort(2));
                if (r == 0u) {
                    const float xs = s_xscs[mi];
                    s_acc0[wave][n0] = static_cast<float>(a0) * rs0 * xs;
                    s_acc0[wave][n0 + 8u] = static_cast<float>(a1) * rs1 * xs;
                }
                threadgroup_barrier(mem_flags::mem_threadgroup);
                if (tid < 16u) {
                    const float sum0 = s_acc0[0][tid] + s_acc0[1][tid] + s_acc0[2][tid] + s_acc0[3][tid] +
                        s_acc0[4][tid] + s_acc0[5][tid] + s_acc0[6][tid] + s_acc0[7][tid];
                    out[static_cast<uint64_t>(s_pids[mi]) * a.out_stride + rt * 16u + tid] = hix2_f2h_bits(sum0);
                }
                if ((mi + 1u) < c_n) threadgroup_barrier(mem_flags::mem_threadgroup);
            }
        }
        if ((base_m + 8u) < cnt) threadgroup_barrier(mem_flags::mem_threadgroup);
    }
}

template <uint32_t kWaves, uint32_t kAccStride = 16u>
static inline void tm_gemv_m1_single_rt(
    Hix2Ds41TrellisMoeBucketArgs a,
    Hix2Ds41TrellisDesc desc,
    uint32_t rt,
    uint32_t pid,
    uint32_t tid,
    threadgroup float (*s_acc)[kAccStride]) {
    const uint32_t wave = tid >> 5;
    const uint32_t lane = tid & 31u;
    const uint32_t K = desc.k_cols;
    const uint32_t n_kt = K >> 4;
    const uint32_t n_k32 = K >> 5;
    const uint32_t r = lane & 3u;
    const uint32_t n0 = 2u * (lane >> 3) + ((lane >> 2) & 1u);
    const uint32_t row0 = rt * 16u + n0;
    const uint32_t row1 = row0 + 8u;
    const uint32_t bits = desc.bits;

    const uint32_t xrow = (a.x_is_pid != 0u || a.x_src_div <= 1u) ? pid : (pid / a.x_src_div);
    device const int8_t* xp0 = reinterpret_cast<device const int8_t*>(a.x_i8_va) + static_cast<uint64_t>(xrow) * K;
    const float xs0 = reinterpret_cast<device const float*>(a.x_sc_va)[xrow];
    device const uint32_t* base_trellis = reinterpret_cast<device const uint32_t*>(desc.trellis_va) +
        static_cast<uint64_t>(rt) * n_kt * desc.words_per_tile;
    device uint16_t* out = reinterpret_cast<device uint16_t*>(a.out_va);

    const uint32_t ring_sz = 8u * bits;
    const uint32_t b1 = (8u * lane + 257u) * bits;
    const uint32_t b0 = b1 - 16u;
    const uint32_t b2 = b1 + 7u * bits;
    const uint32_t i0 = b0 >> 5;
    const uint32_t i2 = (b2 - 1u) >> 5;
    const uint32_t span = i2 - i0;
    const uint32_t ia = (i0 >= ring_sz) ? (i0 - ring_sz) : i0;
    const uint32_t ib = (i2 >= ring_sz) ? (i2 - ring_sz) : i2;
    const uint32_t im_raw = i0 + 1u;
    const uint32_t im = (im_raw >= ring_sz) ? (im_raw - ring_sz) : im_raw;
    const uint32_t s2 = (i2 + 1u) * 32u - b2;

    if (desc.rate == HIX2_TRELLIS_RATE_K4) {
        device const uint8_t* metas = reinterpret_cast<device const uint8_t*>(desc.scale_meta_va);
        device const uint8_t* lut8 = reinterpret_cast<device const uint8_t*>(a.lut_e4m3_va);
        float facc0 = 0.0f;
        float facc1 = 0.0f;
        for (uint32_t col32 = wave; col32 < n_k32; col32 += kWaves) {
            const float sc0 = tm_ue8m0_to_f32(metas[static_cast<uint64_t>(row0) * n_k32 + col32]);
            const float sc1 = tm_ue8m0_to_f32(metas[static_cast<uint64_t>(row1) * n_k32 + col32]);
            const uint32_t kt0 = col32 * 2u;
            device const uint32_t* pair_p = base_trellis + static_cast<uint64_t>(kt0) * 32u;
            const uint32_t tw0 = pair_p[lane];
            const uint32_t tw1 = pair_p[32u + lane];
            uint32_t wins0[8], wins1[8];
            tm_ring3_extract_lane_shfl(tw0, 0u, lane, 4u, wins0);
            tm_ring3_extract_lane_shfl(tw1, 0u, lane, 4u, wins1);
            const uint32_t kx_a = kt0 * 16u + 2u * r;
            const uint32_t kx_b = (kt0 + 1u) * 16u + 2u * r;
            const float x0a = static_cast<float>(xp0[kx_a + 0u]);
            const float x1a = static_cast<float>(xp0[kx_a + 1u]);
            const float x2a = static_cast<float>(xp0[kx_a + 8u]);
            const float x3a = static_cast<float>(xp0[kx_a + 9u]);
            const float x0b = static_cast<float>(xp0[kx_b + 0u]);
            const float x1b = static_cast<float>(xp0[kx_b + 1u]);
            const float x2b = static_cast<float>(xp0[kx_b + 8u]);
            const float x3b = static_cast<float>(xp0[kx_b + 9u]);
            const float s0 =
                tm_lut_e4m3_f32(lut8, wins0[0]) * x0a + tm_lut_e4m3_f32(lut8, wins0[1]) * x1a +
                tm_lut_e4m3_f32(lut8, wins0[2]) * x2a + tm_lut_e4m3_f32(lut8, wins0[3]) * x3a +
                tm_lut_e4m3_f32(lut8, wins1[0]) * x0b + tm_lut_e4m3_f32(lut8, wins1[1]) * x1b +
                tm_lut_e4m3_f32(lut8, wins1[2]) * x2b + tm_lut_e4m3_f32(lut8, wins1[3]) * x3b;
            const float s1 =
                tm_lut_e4m3_f32(lut8, wins0[4]) * x0a + tm_lut_e4m3_f32(lut8, wins0[5]) * x1a +
                tm_lut_e4m3_f32(lut8, wins0[6]) * x2a + tm_lut_e4m3_f32(lut8, wins0[7]) * x3a +
                tm_lut_e4m3_f32(lut8, wins1[4]) * x0b + tm_lut_e4m3_f32(lut8, wins1[5]) * x1b +
                tm_lut_e4m3_f32(lut8, wins1[6]) * x2b + tm_lut_e4m3_f32(lut8, wins1[7]) * x3b;
            facc0 += s0 * sc0;
            facc1 += s1 * sc1;
        }
        facc0 += simd_shuffle_xor(facc0, ushort(1));
        facc0 += simd_shuffle_xor(facc0, ushort(2));
        facc1 += simd_shuffle_xor(facc1, ushort(1));
        facc1 += simd_shuffle_xor(facc1, ushort(2));
        if (r == 0u) {
            s_acc[wave][n0] = facc0 * xs0;
            s_acc[wave][n0 + 8u] = facc1 * xs0;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (tid < 16u) {
            float sum0 = 0.0f;
            #pragma unroll
            for (uint32_t w = 0u; w < kWaves; ++w) sum0 += s_acc[w][tid];
            out[static_cast<uint64_t>(pid) * a.out_stride + rt * 16u + tid] = hix2_f2h_bits(sum0);
        }
        return;
    }

    device const int8_t* lut_i8 = tm_lut_e2m1_i8_ptr(a.lut_e2m1_va);
    device const uint8_t* bases = reinterpret_cast<device const uint8_t*>(desc.scale_base_va);
    device const uint8_t* metas = reinterpret_cast<device const uint8_t*>(desc.scale_meta_va);
    device const uint32_t* bps = reinterpret_cast<device const uint32_t*>(desc.scale_bp_va);
    const bool is_csf = (desc.flags & HIX2_TRELLIS_FLAG_CSF) != 0u;
    const uint32_t base0 = is_csf ? static_cast<uint32_t>(bases[row0]) : 0u;
    const uint32_t base1 = is_csf ? static_cast<uint32_t>(bases[row1]) : 0u;
    const uint32_t meta0 = (is_csf && metas != nullptr) ? static_cast<uint32_t>(metas[row0]) : 0u;
    const uint32_t meta1 = (is_csf && metas != nullptr) ? static_cast<uint32_t>(metas[row1]) : 0u;
    const uint32_t bm0 = meta0 & 3u;
    const uint32_t bm1 = meta1 & 3u;
    const bool has_exc0 = is_csf && ((meta0 & 0x80u) != 0u) && (desc.exc_row_off_va != 0ull);
    const bool has_exc1 = is_csf && ((meta1 & 0x80u) != 0u) && (desc.exc_row_off_va != 0ull);
    uint32_t e0_0 = 0u, e1_0 = 0u, e0_1 = 0u, e1_1 = 0u;
    device const uint16_t* exc_col = reinterpret_cast<device const uint16_t*>(desc.exc_col_va);
    device const uint8_t* exc_exp = reinterpret_cast<device const uint8_t*>(desc.exc_exp_va);
    if (has_exc0 || has_exc1) {
        device const uint32_t* exc_off = reinterpret_cast<device const uint32_t*>(desc.exc_row_off_va);
        if (has_exc0) { e0_0 = exc_off[row0]; e1_0 = exc_off[row0 + 1u]; }
        if (has_exc1) { e0_1 = exc_off[row1]; e1_1 = exc_off[row1 + 1u]; }
    }
    const uint64_t r0_bp_off = static_cast<uint64_t>(row0) * desc.bp_words;
    const uint64_t r1_bp_off = static_cast<uint64_t>(row1) * desc.bp_words;
    const float rs0 = tm_rs_from_base(base0);
    const float rs1 = tm_rs_from_base(base1);

    int32_t acc0 = 0;
    int32_t acc1 = 0;
    uint32_t cur_bw = 0xFFFFFFFFu;
    uint32_t cur_bp0 = 0u, cur_bp1 = 0u;

    for (uint32_t col32 = wave; col32 < n_k32; col32 += kWaves) {
        uint32_t sh0 = 0u, sh1 = 0u;
        if (is_csf) {
            const uint32_t bw_idx = col32 >> 5;
            if (bw_idx != cur_bw) {
                cur_bw = bw_idx;
                cur_bp0 = bps[r0_bp_off + bw_idx];
                cur_bp1 = bps[r1_bp_off + bw_idx];
            }
            uint32_t ev0 = base0 + bm0 + ((cur_bp0 >> (col32 & 31u)) & 1u);
            uint32_t ev1 = base1 + bm1 + ((cur_bp1 >> (col32 & 31u)) & 1u);
            if (has_exc0) {
                for (uint32_t i = e0_0; i < e1_0; ++i) {
                    if (static_cast<uint32_t>(exc_col[i]) == col32) { ev0 = static_cast<uint32_t>(exc_exp[i]); break; }
                }
            }
            if (has_exc1) {
                for (uint32_t i = e0_1; i < e1_1; ++i) {
                    if (static_cast<uint32_t>(exc_col[i]) == col32) { ev1 = static_cast<uint32_t>(exc_exp[i]); break; }
                }
            }
            sh0 = (ev0 >= base0) ? (ev0 - base0) : 0u;
            sh1 = (ev1 >= base1) ? (ev1 - base1) : 0u;
        } else {
            const uint32_t ev0 = static_cast<uint32_t>(metas[static_cast<uint64_t>(row0) * n_k32 + col32]);
            const uint32_t ev1 = static_cast<uint32_t>(metas[static_cast<uint64_t>(row1) * n_k32 + col32]);
            sh0 = (ev0 >= base0) ? (ev0 - base0) : 0u;
            sh1 = (ev1 >= base1) ? (ev1 - base1) : 0u;
        }

        const uint32_t kt0 = col32 * 2u;
        device const uint32_t* pair_p = base_trellis + static_cast<uint64_t>(kt0) * desc.words_per_tile;
        const uint4 x4_0 = *reinterpret_cast<device const uint4*>(xp0 + kt0 * 16u);
        const uint4 x4_1 = *reinterpret_cast<device const uint4*>(xp0 + (kt0 + 1u) * 16u);
        const uint32_t xp_lo0 = ((r & 2u) == 0u) ? x4_0.x : x4_0.y;
        const uint32_t xp_hi0 = ((r & 2u) == 0u) ? x4_0.z : x4_0.w;
        const uint32_t xpack_s0 = ((r & 1u) == 0u)
            ? ((xp_lo0 & 0xFFFFu) | ((xp_hi0 & 0xFFFFu) << 16))
            : ((xp_lo0 >> 16) | (xp_hi0 & 0xFFFF0000u));
        const uint32_t xp_lo1 = ((r & 2u) == 0u) ? x4_1.x : x4_1.y;
        const uint32_t xp_hi1 = ((r & 2u) == 0u) ? x4_1.z : x4_1.w;
        const uint32_t xpack_s1 = ((r & 1u) == 0u)
            ? ((xp_lo1 & 0xFFFFu) | ((xp_hi1 & 0xFFFFu) << 16))
            : ((xp_lo1 >> 16) | (xp_hi1 & 0xFFFF0000u));

        if (bits == 2u) {
            const uint32_t tw = pair_p[lane];
            const uint32_t ib2 = (lane >> 1) & 15u;
            const uint32_t ia2 = (ib2 + 15u) & 15u;
            const uint32_t w_ib0 = simd_shuffle(tw, static_cast<ushort>(ib2));
            const uint32_t w_ia0 = simd_shuffle(tw, static_cast<ushort>(ia2));
            const uint32_t w_ib1 = simd_shuffle(tw, static_cast<ushort>(16u + ib2));
            const uint32_t w_ia1 = simd_shuffle(tw, static_cast<ushort>(16u + ia2));
            const uint32_t p32_0 = ((lane & 1u) != 0u) ? w_ib0 : ((w_ia0 << 16) | (w_ib0 >> 16));
            const uint32_t p32_1 = ((lane & 1u) != 0u) ? w_ib1 : ((w_ia1 << 16) | (w_ib1 >> 16));
            uint32_t wins0[8], wins1[8];
            #pragma unroll
            for (uint32_t j = 0u; j < 8u; ++j) {
                wins0[j] = (p32_0 >> ((7u - j) * 2u)) & 0xFFFFu;
                wins1[j] = (p32_1 >> ((7u - j) * 2u)) & 0xFFFFu;
            }
            const uint2 wp0 = tm_decode_wins_i8x4(lut_i8, wins0, sh0, sh1);
            const uint2 wp1 = tm_decode_wins_i8x4(lut_i8, wins1, sh0, sh1);
            acc0 = hix2_dot_i8x4_s16(wp0.x, xpack_s0, acc0);
            acc1 = hix2_dot_i8x4_s16(wp0.y, xpack_s0, acc1);
            acc0 = hix2_dot_i8x4_s16(wp1.x, xpack_s1, acc0);
            acc1 = hix2_dot_i8x4_s16(wp1.y, xpack_s1, acc1);
        } else {
            const uint32_t tw0 = pair_p[lane];
            const uint32_t tw1 = (lane < 16u) ? pair_p[32u + lane] : 0u;
            #pragma unroll
            for (uint32_t sub = 0u; sub < 2u; ++sub) {
                const uint32_t base_w = sub * 24u;
                const uint32_t ia_idx = base_w + ia;
                const uint32_t im_idx = base_w + im;
                const uint32_t ib_idx = base_w + ib;
                const uint32_t w_ia_0 = simd_shuffle(tw0, static_cast<ushort>(ia_idx & 31u));
                const uint32_t w_ia_1 = simd_shuffle(tw1, static_cast<ushort>(ia_idx & 15u));
                const uint32_t w_im_0 = simd_shuffle(tw0, static_cast<ushort>(im_idx & 31u));
                const uint32_t w_im_1 = simd_shuffle(tw1, static_cast<ushort>(im_idx & 15u));
                const uint32_t w_ib_0 = simd_shuffle(tw0, static_cast<ushort>(ib_idx & 31u));
                const uint32_t w_ib_1 = simd_shuffle(tw1, static_cast<ushort>(ib_idx & 15u));
                const uint32_t w_ia = (ia_idx < 32u) ? w_ia_0 : w_ia_1;
                const uint32_t w_im = (im_idx < 32u) ? w_im_0 : w_im_1;
                const uint32_t w_ib = (ib_idx < 32u) ? w_ib_0 : w_ib_1;
                uint32_t wins[8];
                tm_ring3_extract_words_32(w_ia, w_im, w_ib, span, s2, 3u, wins);
                const uint2 wp = tm_decode_wins_i8x4(lut_i8, wins, sh0, sh1);
                const uint32_t xpack0 = (sub == 0u) ? xpack_s0 : xpack_s1;
                acc0 = hix2_dot_i8x4_s16(wp.x, xpack0, acc0);
                acc1 = hix2_dot_i8x4_s16(wp.y, xpack0, acc1);
            }
        }
    }

    acc0 += simd_shuffle_xor(acc0, ushort(1));
    acc0 += simd_shuffle_xor(acc0, ushort(2));
    acc1 += simd_shuffle_xor(acc1, ushort(1));
    acc1 += simd_shuffle_xor(acc1, ushort(2));
    if (r == 0u) {
        s_acc[wave][n0] = static_cast<float>(acc0) * rs0 * xs0;
        s_acc[wave][n0 + 8u] = static_cast<float>(acc1) * rs1 * xs0;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (tid < 16u) {
        float sum0 = 0.0f;
        #pragma unroll
        for (uint32_t w = 0u; w < kWaves; ++w) sum0 += s_acc[w][tid];
        out[static_cast<uint64_t>(pid) * a.out_stride + rt * 16u + tid] = hix2_f2h_bits(sum0);
    }
}

static inline void tm_gemv_m1_2rt_pair(
    Hix2Ds41TrellisMoeBucketArgs a,
    Hix2Ds41TrellisDesc desc,
    uint32_t rt0,
    uint32_t pid,
    uint32_t tid,
    threadgroup float (*s_acc)[32]) {
    const uint32_t wave = tid >> 5;
    const uint32_t lane = tid & 31u;
    const uint32_t K = desc.k_cols;
    const uint32_t n_kt = K >> 4;
    const uint32_t n_k32 = K >> 5;
    const uint32_t r = lane & 3u;
    const uint32_t n0 = 2u * (lane >> 3) + ((lane >> 2) & 1u);
    const uint32_t row0_a = rt0 * 16u + n0, row1_a = row0_a + 8u;
    const uint32_t row0_b = (rt0 + 1u) * 16u + n0, row1_b = row0_b + 8u;
    const uint32_t bits = desc.bits;

    const uint32_t xrow = (a.x_is_pid != 0u || a.x_src_div <= 1u) ? pid : (pid / a.x_src_div);
    device const int8_t* xp0 = reinterpret_cast<device const int8_t*>(a.x_i8_va) + static_cast<uint64_t>(xrow) * K;
    const float xs0 = reinterpret_cast<device const float*>(a.x_sc_va)[xrow];
    device const uint32_t* base_trellis_a = reinterpret_cast<device const uint32_t*>(desc.trellis_va) +
        static_cast<uint64_t>(rt0) * n_kt * desc.words_per_tile;
    device const uint32_t* base_trellis_b = base_trellis_a + static_cast<uint64_t>(n_kt) * desc.words_per_tile;
    device uint16_t* out = reinterpret_cast<device uint16_t*>(a.out_va);

    const uint32_t ring_sz = 8u * bits;
    const uint32_t b1 = (8u * lane + 257u) * bits, b0 = b1 - 16u, b2 = b1 + 7u * bits;
    const uint32_t i0 = b0 >> 5, i2 = (b2 - 1u) >> 5, span = i2 - i0;
    const uint32_t ia = (i0 >= ring_sz) ? (i0 - ring_sz) : i0, ib = (i2 >= ring_sz) ? (i2 - ring_sz) : i2;
    const uint32_t im_raw = i0 + 1u, im = (im_raw >= ring_sz) ? (im_raw - ring_sz) : im_raw, s2 = (i2 + 1u) * 32u - b2;

    device const int8_t* lut_i8 = tm_lut_e2m1_i8_ptr(a.lut_e2m1_va);
    device const uint8_t* bases = reinterpret_cast<device const uint8_t*>(desc.scale_base_va);
    device const uint8_t* metas = reinterpret_cast<device const uint8_t*>(desc.scale_meta_va);
    device const uint32_t* bps = reinterpret_cast<device const uint32_t*>(desc.scale_bp_va);
    const bool is_csf = (desc.flags & HIX2_TRELLIS_FLAG_CSF) != 0u;
    const uint32_t b0_a = is_csf ? static_cast<uint32_t>(bases[row0_a]) : 0u, b1_a = is_csf ? static_cast<uint32_t>(bases[row1_a]) : 0u;
    const uint32_t b0_b = is_csf ? static_cast<uint32_t>(bases[row0_b]) : 0u, b1_b = is_csf ? static_cast<uint32_t>(bases[row1_b]) : 0u;
    const uint32_t m0_a = (is_csf && metas != nullptr) ? static_cast<uint32_t>(metas[row0_a]) : 0u, m1_a = (is_csf && metas != nullptr) ? static_cast<uint32_t>(metas[row1_a]) : 0u;
    const uint32_t m0_b = (is_csf && metas != nullptr) ? static_cast<uint32_t>(metas[row0_b]) : 0u, m1_b = (is_csf && metas != nullptr) ? static_cast<uint32_t>(metas[row1_b]) : 0u;
    const uint32_t bm0_a = m0_a & 3u, bm1_a = m1_a & 3u, bm0_b = m0_b & 3u, bm1_b = m1_b & 3u;
    const bool has_exc = is_csf && (((m0_a | m1_a | m0_b | m1_b) & 0x80u) != 0u) && (desc.exc_row_off_va != 0ull);
    const uint64_t r0a_bp = static_cast<uint64_t>(row0_a) * desc.bp_words, r1a_bp = static_cast<uint64_t>(row1_a) * desc.bp_words;
    const uint64_t r0b_bp = static_cast<uint64_t>(row0_b) * desc.bp_words, r1b_bp = static_cast<uint64_t>(row1_b) * desc.bp_words;
    device const uint32_t* exc_off = reinterpret_cast<device const uint32_t*>(desc.exc_row_off_va);
    device const uint16_t* exc_col = reinterpret_cast<device const uint16_t*>(desc.exc_col_va);
    device const uint8_t* exc_exp = reinterpret_cast<device const uint8_t*>(desc.exc_exp_va);

    int32_t acc0_a = 0, acc1_a = 0, acc0_b = 0, acc1_b = 0;
    uint32_t cur_bw = 0xFFFFFFFFu;
    uint32_t bp0a = 0u, bp1a = 0u, bp0b = 0u, bp1b = 0u;

    for (uint32_t col32 = wave; col32 < n_k32; col32 += 4u) {
        uint32_t sh0a = 0u, sh1a = 0u, sh0b = 0u, sh1b = 0u;
        if (is_csf) {
            const uint32_t bw_idx = col32 >> 5;
            if (bw_idx != cur_bw) {
                cur_bw = bw_idx;
                bp0a = bps[r0a_bp + bw_idx]; bp1a = bps[r1a_bp + bw_idx];
                bp0b = bps[r0b_bp + bw_idx]; bp1b = bps[r1b_bp + bw_idx];
            }
            const uint32_t bit = col32 & 31u;
            uint32_t e0a = b0_a + bm0_a + ((bp0a >> bit) & 1u), e1a = b1_a + bm1_a + ((bp1a >> bit) & 1u);
            uint32_t e0b = b0_b + bm0_b + ((bp0b >> bit) & 1u), e1b = b1_b + bm1_b + ((bp1b >> bit) & 1u);
            if (has_exc) {
                if ((m0_a & 0x80u) != 0u) for (uint32_t i = exc_off[row0_a]; i < exc_off[row0_a + 1u]; ++i) if (exc_col[i] == col32) { e0a = exc_exp[i]; break; }
                if ((m1_a & 0x80u) != 0u) for (uint32_t i = exc_off[row1_a]; i < exc_off[row1_a + 1u]; ++i) if (exc_col[i] == col32) { e1a = exc_exp[i]; break; }
                if ((m0_b & 0x80u) != 0u) for (uint32_t i = exc_off[row0_b]; i < exc_off[row0_b + 1u]; ++i) if (exc_col[i] == col32) { e0b = exc_exp[i]; break; }
                if ((m1_b & 0x80u) != 0u) for (uint32_t i = exc_off[row1_b]; i < exc_off[row1_b + 1u]; ++i) if (exc_col[i] == col32) { e1b = exc_exp[i]; break; }
            }
            sh0a = (e0a >= b0_a) ? (e0a - b0_a) : 0u; sh1a = (e1a >= b1_a) ? (e1a - b1_a) : 0u;
            sh0b = (e0b >= b0_b) ? (e0b - b0_b) : 0u; sh1b = (e1b >= b1_b) ? (e1b - b1_b) : 0u;
        } else {
            sh0a = static_cast<uint32_t>(metas[static_cast<uint64_t>(row0_a) * n_k32 + col32]) - b0_a;
            sh1a = static_cast<uint32_t>(metas[static_cast<uint64_t>(row1_a) * n_k32 + col32]) - b1_a;
            sh0b = static_cast<uint32_t>(metas[static_cast<uint64_t>(row0_b) * n_k32 + col32]) - b0_b;
            sh1b = static_cast<uint32_t>(metas[static_cast<uint64_t>(row1_b) * n_k32 + col32]) - b1_b;
        }
        const uint32_t kt0 = col32 * 2u;
        const uint4 x4_0 = *reinterpret_cast<device const uint4*>(xp0 + kt0 * 16u);
        const uint4 x4_1 = *reinterpret_cast<device const uint4*>(xp0 + (kt0 + 1u) * 16u);
        const uint32_t xp_lo0 = ((r & 2u) == 0u) ? x4_0.x : x4_0.y, xp_hi0 = ((r & 2u) == 0u) ? x4_0.z : x4_0.w;
        const uint32_t xpack_s0 = ((r & 1u) == 0u) ? ((xp_lo0 & 0xFFFFu) | ((xp_hi0 & 0xFFFFu) << 16)) : ((xp_lo0 >> 16) | (xp_hi0 & 0xFFFF0000u));
        const uint32_t xp_lo1 = ((r & 2u) == 0u) ? x4_1.x : x4_1.y, xp_hi1 = ((r & 2u) == 0u) ? x4_1.z : x4_1.w;
        const uint32_t xpack_s1 = ((r & 1u) == 0u) ? ((xp_lo1 & 0xFFFFu) | ((xp_hi1 & 0xFFFFu) << 16)) : ((xp_lo1 >> 16) | (xp_hi1 & 0xFFFF0000u));
        device const uint32_t* pA = base_trellis_a + static_cast<uint64_t>(kt0) * desc.words_per_tile;
        device const uint32_t* pB = base_trellis_b + static_cast<uint64_t>(kt0) * desc.words_per_tile;
        if (bits == 2u) {
            const uint32_t twA = pA[lane], twB = pB[lane];
            const uint32_t ib2 = (lane >> 1) & 15u, ia2 = (ib2 + 15u) & 15u, odd = lane & 1u;
            const uint32_t a_ib0 = simd_shuffle(twA, ushort(ib2)), a_ia0 = simd_shuffle(twA, ushort(ia2));
            const uint32_t a_ib1 = simd_shuffle(twA, ushort(16u + ib2)), a_ia1 = simd_shuffle(twA, ushort(16u + ia2));
            const uint32_t pA0 = (odd != 0u) ? a_ib0 : ((a_ia0 << 16) | (a_ib0 >> 16));
            const uint32_t pA1 = (odd != 0u) ? a_ib1 : ((a_ia1 << 16) | (a_ib1 >> 16));
            const uint32_t b_ib0 = simd_shuffle(twB, ushort(ib2)), b_ia0 = simd_shuffle(twB, ushort(ia2));
            const uint32_t b_ib1 = simd_shuffle(twB, ushort(16u + ib2)), b_ia1 = simd_shuffle(twB, ushort(16u + ia2));
            const uint32_t pB0 = (odd != 0u) ? b_ib0 : ((b_ia0 << 16) | (b_ib0 >> 16));
            const uint32_t pB1 = (odd != 0u) ? b_ib1 : ((b_ia1 << 16) | (b_ib1 >> 16));
            uint32_t w0[8], w1[8];
            #pragma unroll
            for (uint32_t j = 0u; j < 8u; ++j) { w0[j] = (pA0 >> ((7u - j) * 2u)) & 0xFFFFu; w1[j] = (pA1 >> ((7u - j) * 2u)) & 0xFFFFu; }
            const uint2 wp0a = tm_decode_wins_i8x4(lut_i8, w0, sh0a, sh1a), wp1a = tm_decode_wins_i8x4(lut_i8, w1, sh0a, sh1a);
            acc0_a = hix2_dot_i8x4_s16(wp0a.x, xpack_s0, acc0_a); acc1_a = hix2_dot_i8x4_s16(wp0a.y, xpack_s0, acc1_a);
            acc0_a = hix2_dot_i8x4_s16(wp1a.x, xpack_s1, acc0_a); acc1_a = hix2_dot_i8x4_s16(wp1a.y, xpack_s1, acc1_a);
            #pragma unroll
            for (uint32_t j = 0u; j < 8u; ++j) { w0[j] = (pB0 >> ((7u - j) * 2u)) & 0xFFFFu; w1[j] = (pB1 >> ((7u - j) * 2u)) & 0xFFFFu; }
            const uint2 wp0b = tm_decode_wins_i8x4(lut_i8, w0, sh0b, sh1b), wp1b = tm_decode_wins_i8x4(lut_i8, w1, sh0b, sh1b);
            acc0_b = hix2_dot_i8x4_s16(wp0b.x, xpack_s0, acc0_b); acc1_b = hix2_dot_i8x4_s16(wp0b.y, xpack_s0, acc1_b);
            acc0_b = hix2_dot_i8x4_s16(wp1b.x, xpack_s1, acc0_b); acc1_b = hix2_dot_i8x4_s16(wp1b.y, xpack_s1, acc1_b);
        } else {
            const uint32_t twA0 = pA[lane], twA1 = (lane < 16u) ? pA[32u + lane] : 0u;
            const uint32_t twB0 = pB[lane], twB1 = (lane < 16u) ? pB[32u + lane] : 0u;
            #pragma unroll
            for (uint32_t sub = 0u; sub < 2u; ++sub) {
                const uint32_t bw = sub * 24u, ia_i = bw + ia, im_i = bw + im, ib_i = bw + ib;
                const uint32_t xpack0 = (sub == 0u) ? xpack_s0 : xpack_s1;
                uint32_t wA[8], wB[8];
                tm_ring3_extract_words_32((ia_i < 32u) ? simd_shuffle(twA0, ushort(ia_i & 31u)) : simd_shuffle(twA1, ushort(ia_i & 15u)),
                    (im_i < 32u) ? simd_shuffle(twA0, ushort(im_i & 31u)) : simd_shuffle(twA1, ushort(im_i & 15u)),
                    (ib_i < 32u) ? simd_shuffle(twA0, ushort(ib_i & 31u)) : simd_shuffle(twA1, ushort(ib_i & 15u)), span, s2, 3u, wA);
                const uint2 wpA = tm_decode_wins_i8x4(lut_i8, wA, sh0a, sh1a);
                acc0_a = hix2_dot_i8x4_s16(wpA.x, xpack0, acc0_a); acc1_a = hix2_dot_i8x4_s16(wpA.y, xpack0, acc1_a);
                tm_ring3_extract_words_32((ia_i < 32u) ? simd_shuffle(twB0, ushort(ia_i & 31u)) : simd_shuffle(twB1, ushort(ia_i & 15u)),
                    (im_i < 32u) ? simd_shuffle(twB0, ushort(im_i & 31u)) : simd_shuffle(twB1, ushort(im_i & 15u)),
                    (ib_i < 32u) ? simd_shuffle(twB0, ushort(ib_i & 31u)) : simd_shuffle(twB1, ushort(ib_i & 15u)), span, s2, 3u, wB);
                const uint2 wpB = tm_decode_wins_i8x4(lut_i8, wB, sh0b, sh1b);
                acc0_b = hix2_dot_i8x4_s16(wpB.x, xpack0, acc0_b); acc1_b = hix2_dot_i8x4_s16(wpB.y, xpack0, acc1_b);
            }
        }
    }
    acc0_a += simd_shuffle_xor(acc0_a, ushort(1)); acc0_a += simd_shuffle_xor(acc0_a, ushort(2));
    acc1_a += simd_shuffle_xor(acc1_a, ushort(1)); acc1_a += simd_shuffle_xor(acc1_a, ushort(2));
    acc0_b += simd_shuffle_xor(acc0_b, ushort(1)); acc0_b += simd_shuffle_xor(acc0_b, ushort(2));
    acc1_b += simd_shuffle_xor(acc1_b, ushort(1)); acc1_b += simd_shuffle_xor(acc1_b, ushort(2));
    if (r == 0u) {
        s_acc[wave][n0]       = static_cast<float>(acc0_a) * tm_rs_from_base(b0_a) * xs0;
        s_acc[wave][n0 + 8u]  = static_cast<float>(acc1_a) * tm_rs_from_base(b1_a) * xs0;
        s_acc[wave][16u + n0] = static_cast<float>(acc0_b) * tm_rs_from_base(b0_b) * xs0;
        s_acc[wave][24u + n0] = static_cast<float>(acc1_b) * tm_rs_from_base(b1_b) * xs0;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid < 32u) {
        out[static_cast<uint64_t>(pid) * a.out_stride + rt0 * 16u + tid] = hix2_f2h_bits(s_acc[0][tid] + s_acc[1][tid] + s_acc[2][tid] + s_acc[3][tid]);
    }
}

kernel void hix2_ds41_trellismx_gemv_m1_lut(
    constant Hix2Ds41TrellisMoeBucketArgs& a [[buffer(0)]],
    uint3 gid [[threadgroup_position_in_grid]],
    uint3 lid [[thread_position_in_threadgroup]]) {
    threadgroup float s_acc[4][16];
    const uint32_t rt = gid.x;
    const uint32_t u = gid.y;
    if (u >= a.max_active_u) return;
    device const uint32_t* act_offs = reinterpret_cast<device const uint32_t*>(a.active_offs_va);
    const uint32_t start = act_offs[u * 2u + 0u];
    if (act_offs[u * 2u + 1u] == 0u) return;
    const uint32_t eid = reinterpret_cast<device const uint32_t*>(a.active_eids_va)[u] % a.expert_mod;
    const Hix2Ds41TrellisDesc desc = reinterpret_cast<device const Hix2Ds41TrellisDesc*>(a.descs_va)[eid];
    if (rt >= (desc.r_total >> 4)) return;
    const uint32_t pid = reinterpret_cast<device const uint32_t*>(a.sorted_pairs_va)[start];
    tm_gemv_m1_single_rt<4u>(a, desc, rt, pid, lid.x, s_acc);
}

static inline void tm_gemv_m1_2rt_step(
    Hix2Ds41TrellisMoeBucketArgs a,
    Hix2Ds41TrellisDesc desc,
    uint32_t rt0,
    uint32_t n_rt,
    uint32_t pid,
    uint32_t tid,
    threadgroup float (*s_acc)[32]) {
    if (desc.rate == HIX2_TRELLIS_RATE_K4) {
        tm_gemv_m1_single_rt<4u, 32u>(a, desc, rt0, pid, tid, s_acc);
        if (rt0 + 1u < n_rt) {
            threadgroup_barrier(mem_flags::mem_threadgroup);
            tm_gemv_m1_single_rt<4u, 32u>(a, desc, rt0 + 1u, pid, tid, s_acc);
        }
    } else if (rt0 + 1u >= n_rt) {
        tm_gemv_m1_single_rt<4u, 32u>(a, desc, rt0, pid, tid, s_acc);
    } else {
        tm_gemv_m1_2rt_pair(a, desc, rt0, pid, tid, s_acc);
    }
}

// 2 rt tiles (32 rows) per TG sharing x_i8 loads across rt0 and rt1.
// Grid: (ceil(n_rt/2), max_active_u, 1), Block: (128, 1, 1)
kernel void hix2_ds41_trellismx_gemv_m1_2rt(
    constant Hix2Ds41TrellisMoeBucketArgs& a [[buffer(0)]],
    uint3 gid [[threadgroup_position_in_grid]],
    uint3 lid [[thread_position_in_threadgroup]]) {
    threadgroup float s_acc[4][32];
    const uint32_t rt0 = gid.x * 2u;
    const uint32_t u = gid.y;
    if (u >= a.max_active_u) return;
    device const uint32_t* act_offs = reinterpret_cast<device const uint32_t*>(a.active_offs_va);
    const uint32_t start = act_offs[u * 2u + 0u];
    if (act_offs[u * 2u + 1u] == 0u) return;
    const uint32_t eid = reinterpret_cast<device const uint32_t*>(a.active_eids_va)[u] % a.expert_mod;
    const Hix2Ds41TrellisDesc desc = reinterpret_cast<device const Hix2Ds41TrellisDesc*>(a.descs_va)[eid];
    const uint32_t n_rt = desc.r_total >> 4;
    if (rt0 >= n_rt) return;
    const uint32_t pid = reinterpret_cast<device const uint32_t*>(a.sorted_pairs_va)[start];
    tm_gemv_m1_2rt_step(a, desc, rt0, n_rt, pid, lid.x, s_acc);
}

// Multi-token 2RT GEMV (zero [8] arrays; loops 1 token at a time over cnt for m=2..8 verify).
// Grid: (ceil(n_rt/2), max_active_u, 1), Block: (128, 1, 1)
kernel void hix2_ds41_trellismx_gemv_2rt_loop(
    constant Hix2Ds41TrellisMoeBucketArgs& a [[buffer(0)]],
    uint3 gid [[threadgroup_position_in_grid]],
    uint3 lid [[thread_position_in_threadgroup]]) {
    threadgroup float s_acc[4][32];
    const uint32_t rt0 = gid.x * 2u;
    const uint32_t u = gid.y;
    if (u >= a.max_active_u) return;
    device const uint32_t* act_offs = reinterpret_cast<device const uint32_t*>(a.active_offs_va);
    const uint32_t start = act_offs[u * 2u + 0u];
    const uint32_t cnt = act_offs[u * 2u + 1u];
    if (cnt == 0u) return;
    const uint32_t eid = reinterpret_cast<device const uint32_t*>(a.active_eids_va)[u] % a.expert_mod;
    const Hix2Ds41TrellisDesc desc = reinterpret_cast<device const Hix2Ds41TrellisDesc*>(a.descs_va)[eid];
    const uint32_t n_rt = desc.r_total >> 4;
    if (rt0 >= n_rt) return;
    device const uint32_t* sorted_pairs = reinterpret_cast<device const uint32_t*>(a.sorted_pairs_va);
    for (uint32_t mi = 0u; mi < cnt; ++mi) {
        const uint32_t pid = sorted_pairs[start + mi];
        tm_gemv_m1_2rt_step(a, desc, rt0, n_rt, pid, lid.x, s_acc);
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
}

static inline void tm_fdot_p32_pair(
    device const int8_t* lut_i8,
    uint32_t p0,
    uint32_t p1,
    uint32_t sh0,
    uint32_t sh1,
    float4 x0,
    float4 x1,
    thread float& acc0,
    thread float& acc1) {
    if (sh0 <= 3u && sh1 <= 3u) {
        const float4 w0a = float4(lut_i8[(p0 >> 14) & 0xFFFFu], lut_i8[(p0 >> 12) & 0xFFFFu], lut_i8[(p0 >> 10) & 0xFFFFu], lut_i8[(p0 >> 8) & 0xFFFFu]);
        const float4 w0b = float4(lut_i8[(p1 >> 14) & 0xFFFFu], lut_i8[(p1 >> 12) & 0xFFFFu], lut_i8[(p1 >> 10) & 0xFFFFu], lut_i8[(p1 >> 8) & 0xFFFFu]);
        const float4 s0 = fma(w0a, x0, w0b * x1);
        acc0 = fma((s0.x + s0.y) + (s0.z + s0.w), float(1u << sh0), acc0);
        const float4 w1a = float4(lut_i8[(p0 >> 6) & 0xFFFFu], lut_i8[(p0 >> 4) & 0xFFFFu], lut_i8[(p0 >> 2) & 0xFFFFu], lut_i8[p0 & 0xFFFFu]);
        const float4 w1b = float4(lut_i8[(p1 >> 6) & 0xFFFFu], lut_i8[(p1 >> 4) & 0xFFFFu], lut_i8[(p1 >> 2) & 0xFFFFu], lut_i8[p1 & 0xFFFFu]);
        const float4 s1 = fma(w1a, x0, w1b * x1);
        acc1 = fma((s1.x + s1.y) + (s1.z + s1.w), float(1u << sh1), acc1);
        return;
    }
    const float4 w0a = float4(int8_t(lut_i8[(p0 >> 14) & 0xFFFFu] << sh0), int8_t(lut_i8[(p0 >> 12) & 0xFFFFu] << sh0), int8_t(lut_i8[(p0 >> 10) & 0xFFFFu] << sh0), int8_t(lut_i8[(p0 >> 8) & 0xFFFFu] << sh0));
    const float4 w0b = float4(int8_t(lut_i8[(p1 >> 14) & 0xFFFFu] << sh0), int8_t(lut_i8[(p1 >> 12) & 0xFFFFu] << sh0), int8_t(lut_i8[(p1 >> 10) & 0xFFFFu] << sh0), int8_t(lut_i8[(p1 >> 8) & 0xFFFFu] << sh0));
    const float4 s0 = fma(w0a, x0, w0b * x1);
    acc0 += (s0.x + s0.y) + (s0.z + s0.w);
    const float4 w1a = float4(int8_t(lut_i8[(p0 >> 6) & 0xFFFFu] << sh1), int8_t(lut_i8[(p0 >> 4) & 0xFFFFu] << sh1), int8_t(lut_i8[(p0 >> 2) & 0xFFFFu] << sh1), int8_t(lut_i8[p0 & 0xFFFFu] << sh1));
    const float4 w1b = float4(int8_t(lut_i8[(p1 >> 6) & 0xFFFFu] << sh1), int8_t(lut_i8[(p1 >> 4) & 0xFFFFu] << sh1), int8_t(lut_i8[(p1 >> 2) & 0xFFFFu] << sh1), int8_t(lut_i8[p1 & 0xFFFFu] << sh1));
    const float4 s1 = fma(w1a, x0, w1b * x1);
    acc1 += (s1.x + s1.y) + (s1.z + s1.w);
}

static inline float4 tm_lut_i8_f4_wins(
    device const int8_t* lut_i8,
    thread const uint32_t* wins,
    uint32_t off,
    uint32_t sh,
    bool sh_fast) {
    if (sh_fast) {
        return float4(lut_i8[wins[off + 0u]], lut_i8[wins[off + 1u]], lut_i8[wins[off + 2u]], lut_i8[wins[off + 3u]]);
    }
    return float4(
        int8_t(lut_i8[wins[off + 0u]] << sh),
        int8_t(lut_i8[wins[off + 1u]] << sh),
        int8_t(lut_i8[wins[off + 2u]] << sh),
        int8_t(lut_i8[wins[off + 3u]] << sh));
}

static inline float4 tm_lut_i8_f4_p32(
    device const int8_t* lut_i8,
    uint32_t p32,
    uint32_t sb,
    uint32_t sh,
    bool sh_fast) {
    if (sh_fast) {
        return float4(
            lut_i8[(p32 >> (sb + 6u)) & 0xFFFFu],
            lut_i8[(p32 >> (sb + 4u)) & 0xFFFFu],
            lut_i8[(p32 >> (sb + 2u)) & 0xFFFFu],
            lut_i8[(p32 >> sb) & 0xFFFFu]);
    }
    return float4(
        int8_t(lut_i8[(p32 >> (sb + 6u)) & 0xFFFFu] << sh),
        int8_t(lut_i8[(p32 >> (sb + 4u)) & 0xFFFFu] << sh),
        int8_t(lut_i8[(p32 >> (sb + 2u)) & 0xFFFFu] << sh),
        int8_t(lut_i8[(p32 >> sb) & 0xFFFFu] << sh));
}

static inline void tm_store_pair_out(
    uint64_t outA_va,
    uint64_t outB_va,
    uint32_t out_stride,
    uint32_t pid,
    uint32_t rtA,
    uint32_t rtB,
    uint32_t tid,
    threadgroup float (*s_acc)[32]) {
    if (tid < 32u) {
        const uint16_t h = hix2_f2h_bits(s_acc[0][tid] + s_acc[1][tid] + s_acc[2][tid] + s_acc[3][tid]);
        const uint64_t row_off = static_cast<uint64_t>(pid) * out_stride;
        if (tid < 16u) {
            reinterpret_cast<device uint16_t*>(outA_va)[row_off + rtA * 16u + tid] = h;
        } else {
            reinterpret_cast<device uint16_t*>(outB_va)[row_off + rtB * 16u + (tid - 16u)] = h;
        }
    }
}

static inline void tm_gemv_pair_k2_m1(
    uint64_t x_i8_va,
    uint64_t x_sc_va,
    uint64_t lut_e2m1_va,
    Hix2Ds41TrellisDesc descA,
    uint32_t rtA,
    uint64_t outA_va,
    Hix2Ds41TrellisDesc descB,
    uint32_t rtB,
    uint64_t outB_va,
    uint32_t out_stride,
    uint32_t x_src_div,
    bool x_is_pid,
    uint32_t pid,
    uint32_t tid,
    threadgroup float (*s_acc)[32]) {
    const uint32_t wave = tid >> 5;
    const uint32_t lane = tid & 31u;
    const uint32_t K = descA.k_cols;
    const uint32_t n_kt = K >> 4;
    const uint32_t n_k32 = K >> 5;
    const uint32_t r = lane & 3u;
    const uint32_t n0 = 2u * (lane >> 3) + ((lane >> 2) & 1u);
    const uint32_t row0_a = rtA * 16u + n0, row1_a = row0_a + 8u;
    const uint32_t row0_b = rtB * 16u + n0, row1_b = row0_b + 8u;
    const uint32_t ib2 = (lane >> 1) & 15u, ia2 = (ib2 + 15u) & 15u, odd = lane & 1u;

    device const int8_t* lut_i8 = tm_lut_e2m1_i8_ptr(lut_e2m1_va);
    device const uint8_t* bases_a = reinterpret_cast<device const uint8_t*>(descA.scale_base_va);
    device const uint8_t* metas_a = reinterpret_cast<device const uint8_t*>(descA.scale_meta_va);
    device const uint32_t* bps_a = reinterpret_cast<device const uint32_t*>(descA.scale_bp_va);
    device const uint8_t* bases_b = reinterpret_cast<device const uint8_t*>(descB.scale_base_va);
    device const uint8_t* metas_b = reinterpret_cast<device const uint8_t*>(descB.scale_meta_va);
    device const uint32_t* bps_b = reinterpret_cast<device const uint32_t*>(descB.scale_bp_va);
    const bool is_csf_a = (descA.flags & HIX2_TRELLIS_FLAG_CSF) != 0u;
    const bool is_csf_b = (descB.flags & HIX2_TRELLIS_FLAG_CSF) != 0u;
    const uint32_t b0_a = is_csf_a ? static_cast<uint32_t>(bases_a[row0_a]) : 0u, b1_a = is_csf_a ? static_cast<uint32_t>(bases_a[row1_a]) : 0u;
    const uint32_t b0_b = is_csf_b ? static_cast<uint32_t>(bases_b[row0_b]) : 0u, b1_b = is_csf_b ? static_cast<uint32_t>(bases_b[row1_b]) : 0u;
    const uint32_t m0_a = (is_csf_a && metas_a != nullptr) ? static_cast<uint32_t>(metas_a[row0_a]) : 0u, m1_a = (is_csf_a && metas_a != nullptr) ? static_cast<uint32_t>(metas_a[row1_a]) : 0u;
    const uint32_t m0_b = (is_csf_b && metas_b != nullptr) ? static_cast<uint32_t>(metas_b[row0_b]) : 0u, m1_b = (is_csf_b && metas_b != nullptr) ? static_cast<uint32_t>(metas_b[row1_b]) : 0u;
    const uint32_t bm0_a = m0_a & 3u, bm1_a = m1_a & 3u, bm0_b = m0_b & 3u, bm1_b = m1_b & 3u;
    const bool has_exc_a = is_csf_a && (((m0_a | m1_a) & 0x80u) != 0u) && (descA.exc_row_off_va != 0ull);
    const bool has_exc_b = is_csf_b && (((m0_b | m1_b) & 0x80u) != 0u) && (descB.exc_row_off_va != 0ull);
    const uint64_t r0a_bp = static_cast<uint64_t>(row0_a) * descA.bp_words, r1a_bp = static_cast<uint64_t>(row1_a) * descA.bp_words;
    const uint64_t r0b_bp = static_cast<uint64_t>(row0_b) * descB.bp_words, r1b_bp = static_cast<uint64_t>(row1_b) * descB.bp_words;
    device const uint32_t* exc_off_a = reinterpret_cast<device const uint32_t*>(descA.exc_row_off_va);
    device const uint16_t* exc_col_a = reinterpret_cast<device const uint16_t*>(descA.exc_col_va);
    device const uint8_t* exc_exp_a = reinterpret_cast<device const uint8_t*>(descA.exc_exp_va);
    device const uint32_t* exc_off_b = reinterpret_cast<device const uint32_t*>(descB.exc_row_off_va);
    device const uint16_t* exc_col_b = reinterpret_cast<device const uint16_t*>(descB.exc_col_va);
    device const uint8_t* exc_exp_b = reinterpret_cast<device const uint8_t*>(descB.exc_exp_va);
    device const uint32_t* base_trellis_a = reinterpret_cast<device const uint32_t*>(descA.trellis_va) + static_cast<uint64_t>(rtA) * n_kt * descA.words_per_tile;
    device const uint32_t* base_trellis_b = reinterpret_cast<device const uint32_t*>(descB.trellis_va) + static_cast<uint64_t>(rtB) * n_kt * descB.words_per_tile;

    const uint32_t xrow = (x_is_pid || x_src_div <= 1u) ? pid : (pid / x_src_div);
    device const int8_t* xp0 = reinterpret_cast<device const int8_t*>(x_i8_va) + static_cast<uint64_t>(xrow) * K;
    const float xs0 = reinterpret_cast<device const float*>(x_sc_va)[xrow];
    float fa0 = 0.0f, fa1 = 0.0f, fb0 = 0.0f, fb1 = 0.0f;
    uint32_t cur_bw = 0xFFFFFFFFu, bp0a = 0u, bp1a = 0u, bp0b = 0u, bp1b = 0u;

    for (uint32_t col32 = wave; col32 < n_k32; col32 += 4u) {
        uint32_t sh0a, sh1a, sh0b, sh1b;
        if (is_csf_a) {
            const uint32_t bw_idx = col32 >> 5;
            if (bw_idx != cur_bw) {
                bp0a = bps_a[r0a_bp + bw_idx]; bp1a = bps_a[r1a_bp + bw_idx];
                if (is_csf_b) { bp0b = bps_b[r0b_bp + bw_idx]; bp1b = bps_b[r1b_bp + bw_idx]; }
                cur_bw = bw_idx;
            }
            const uint32_t bit = col32 & 31u;
            uint32_t e0a = b0_a + bm0_a + ((bp0a >> bit) & 1u), e1a = b1_a + bm1_a + ((bp1a >> bit) & 1u);
            if (has_exc_a) {
                if ((m0_a & 0x80u) != 0u) for (uint32_t i = exc_off_a[row0_a]; i < exc_off_a[row0_a + 1u]; ++i) if (exc_col_a[i] == col32) { e0a = exc_exp_a[i]; break; }
                if ((m1_a & 0x80u) != 0u) for (uint32_t i = exc_off_a[row1_a]; i < exc_off_a[row1_a + 1u]; ++i) if (exc_col_a[i] == col32) { e1a = exc_exp_a[i]; break; }
            }
            sh0a = (e0a >= b0_a) ? (e0a - b0_a) : 0u; sh1a = (e1a >= b1_a) ? (e1a - b1_a) : 0u;
        } else {
            sh0a = static_cast<uint32_t>(metas_a[static_cast<uint64_t>(row0_a) * n_k32 + col32]) - b0_a;
            sh1a = static_cast<uint32_t>(metas_a[static_cast<uint64_t>(row1_a) * n_k32 + col32]) - b1_a;
        }
        if (is_csf_b) {
            const uint32_t bw_idx = col32 >> 5;
            if (!is_csf_a && bw_idx != cur_bw) { bp0b = bps_b[r0b_bp + bw_idx]; bp1b = bps_b[r1b_bp + bw_idx]; cur_bw = bw_idx; }
            const uint32_t bit = col32 & 31u;
            uint32_t e0b = b0_b + bm0_b + ((bp0b >> bit) & 1u), e1b = b1_b + bm1_b + ((bp1b >> bit) & 1u);
            if (has_exc_b) {
                if ((m0_b & 0x80u) != 0u) for (uint32_t i = exc_off_b[row0_b]; i < exc_off_b[row0_b + 1u]; ++i) if (exc_col_b[i] == col32) { e0b = exc_exp_b[i]; break; }
                if ((m1_b & 0x80u) != 0u) for (uint32_t i = exc_off_b[row1_b]; i < exc_off_b[row1_b + 1u]; ++i) if (exc_col_b[i] == col32) { e1b = exc_exp_b[i]; break; }
            }
            sh0b = (e0b >= b0_b) ? (e0b - b0_b) : 0u; sh1b = (e1b >= b1_b) ? (e1b - b1_b) : 0u;
        } else {
            sh0b = static_cast<uint32_t>(metas_b[static_cast<uint64_t>(row0_b) * n_k32 + col32]) - b0_b;
            sh1b = static_cast<uint32_t>(metas_b[static_cast<uint64_t>(row1_b) * n_k32 + col32]) - b1_b;
        }
        const uint32_t kt0 = col32 * 2u;
        const uint4 x4_0 = *reinterpret_cast<device const uint4*>(xp0 + kt0 * 16u);
        const uint4 x4_1 = *reinterpret_cast<device const uint4*>(xp0 + (kt0 + 1u) * 16u);
        const uint32_t xp_lo0 = ((r & 2u) == 0u) ? x4_0.x : x4_0.y, xp_hi0 = ((r & 2u) == 0u) ? x4_0.z : x4_0.w;
        const uint32_t xpack_s0 = ((r & 1u) == 0u) ? ((xp_lo0 & 0xFFFFu) | ((xp_hi0 & 0xFFFFu) << 16)) : ((xp_lo0 >> 16) | (xp_hi0 & 0xFFFF0000u));
        const uint32_t xp_lo1 = ((r & 2u) == 0u) ? x4_1.x : x4_1.y, xp_hi1 = ((r & 2u) == 0u) ? x4_1.z : x4_1.w;
        const uint32_t xpack_s1 = ((r & 1u) == 0u) ? ((xp_lo1 & 0xFFFFu) | ((xp_hi1 & 0xFFFFu) << 16)) : ((xp_lo1 >> 16) | (xp_hi1 & 0xFFFF0000u));
        device const uint32_t* pA = base_trellis_a + static_cast<uint64_t>(kt0) * 16u;
        device const uint32_t* pB = base_trellis_b + static_cast<uint64_t>(kt0) * 16u;
        const uint32_t twA = pA[lane], twB = pB[lane];
        const uint32_t a_ib0 = simd_shuffle(twA, ushort(ib2)), a_ia0 = simd_shuffle(twA, ushort(ia2));
        const uint32_t a_ib1 = simd_shuffle(twA, ushort(16u + ib2)), a_ia1 = simd_shuffle(twA, ushort(16u + ia2));
        const uint32_t pA0 = (odd != 0u) ? a_ib0 : ((a_ia0 << 16) | (a_ib0 >> 16));
        const uint32_t pA1 = (odd != 0u) ? a_ib1 : ((a_ia1 << 16) | (a_ib1 >> 16));
        const uint32_t b_ib0 = simd_shuffle(twB, ushort(ib2)), b_ia0 = simd_shuffle(twB, ushort(ia2));
        const uint32_t b_ib1 = simd_shuffle(twB, ushort(16u + ib2)), b_ia1 = simd_shuffle(twB, ushort(16u + ia2));
        const uint32_t pB0 = (odd != 0u) ? b_ib0 : ((b_ia0 << 16) | (b_ib0 >> 16));
        const uint32_t pB1 = (odd != 0u) ? b_ib1 : ((b_ia1 << 16) | (b_ib1 >> 16));
        const float4 xf0 = float4(as_type<char4>(xpack_s0)), xf1 = float4(as_type<char4>(xpack_s1));
        tm_fdot_p32_pair(lut_i8, pA0, pA1, sh0a, sh1a, xf0, xf1, fa0, fa1);
        tm_fdot_p32_pair(lut_i8, pB0, pB1, sh0b, sh1b, xf0, xf1, fb0, fb1);
    }
    fa0 += simd_shuffle_xor(fa0, ushort(1)); fa0 += simd_shuffle_xor(fa0, ushort(2));
    fa1 += simd_shuffle_xor(fa1, ushort(1)); fa1 += simd_shuffle_xor(fa1, ushort(2));
    fb0 += simd_shuffle_xor(fb0, ushort(1)); fb0 += simd_shuffle_xor(fb0, ushort(2));
    fb1 += simd_shuffle_xor(fb1, ushort(1)); fb1 += simd_shuffle_xor(fb1, ushort(2));
    if (r == 0u) {
        s_acc[wave][n0]       = fa0 * tm_rs_from_base(b0_a) * xs0;
        s_acc[wave][n0 + 8u]  = fa1 * tm_rs_from_base(b1_a) * xs0;
        s_acc[wave][16u + n0] = fb0 * tm_rs_from_base(b0_b) * xs0;
        s_acc[wave][24u + n0] = fb1 * tm_rs_from_base(b1_b) * xs0;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    tm_store_pair_out(outA_va, outB_va, out_stride, pid, rtA, rtB, tid, s_acc);
}

static inline void tm_gemv_pair_k3_m1(
    uint64_t x_i8_va,
    uint64_t x_sc_va,
    uint64_t lut_e2m1_va,
    Hix2Ds41TrellisDesc descA,
    uint32_t rtA,
    uint64_t outA_va,
    Hix2Ds41TrellisDesc descB,
    uint32_t rtB,
    uint64_t outB_va,
    uint32_t out_stride,
    uint32_t x_src_div,
    bool x_is_pid,
    uint32_t pid,
    uint32_t tid,
    threadgroup float (*s_acc)[32]) {
    const uint32_t wave = tid >> 5, lane = tid & 31u, K = descA.k_cols, n_kt = K >> 4, n_k32 = K >> 5;
    const uint32_t r = lane & 3u, n0 = 2u * (lane >> 3) + ((lane >> 2) & 1u);
    const uint32_t row0_a = rtA * 16u + n0, row1_a = row0_a + 8u;
    const uint32_t row0_b = rtB * 16u + n0, row1_b = row0_b + 8u;
    const uint32_t ring_sz = 24u;
    const uint32_t b1 = (8u * lane + 257u) * 3u, b0 = b1 - 16u, b2 = b1 + 21u;
    const uint32_t i0 = b0 >> 5, i2 = (b2 - 1u) >> 5, span = i2 - i0;
    const uint32_t ia = (i0 >= ring_sz) ? (i0 - ring_sz) : i0, ib = (i2 >= ring_sz) ? (i2 - ring_sz) : i2;
    const uint32_t im_raw = i0 + 1u, im = (im_raw >= ring_sz) ? (im_raw - ring_sz) : im_raw, s2 = (i2 + 1u) * 32u - b2;
    const uint32_t ia1 = 24u + ia, im1 = 24u + im, ib1 = 24u + ib;

    device const int8_t* lut_i8 = tm_lut_e2m1_i8_ptr(lut_e2m1_va);
    device const uint8_t* bases_a = reinterpret_cast<device const uint8_t*>(descA.scale_base_va);
    device const uint8_t* metas_a = reinterpret_cast<device const uint8_t*>(descA.scale_meta_va);
    device const uint32_t* bps_a = reinterpret_cast<device const uint32_t*>(descA.scale_bp_va);
    device const uint8_t* bases_b = reinterpret_cast<device const uint8_t*>(descB.scale_base_va);
    device const uint8_t* metas_b = reinterpret_cast<device const uint8_t*>(descB.scale_meta_va);
    device const uint32_t* bps_b = reinterpret_cast<device const uint32_t*>(descB.scale_bp_va);
    const bool is_csf_a = (descA.flags & HIX2_TRELLIS_FLAG_CSF) != 0u;
    const bool is_csf_b = (descB.flags & HIX2_TRELLIS_FLAG_CSF) != 0u;
    const uint32_t b0_a = is_csf_a ? static_cast<uint32_t>(bases_a[row0_a]) : 0u, b1_a = is_csf_a ? static_cast<uint32_t>(bases_a[row1_a]) : 0u;
    const uint32_t b0_b = is_csf_b ? static_cast<uint32_t>(bases_b[row0_b]) : 0u, b1_b = is_csf_b ? static_cast<uint32_t>(bases_b[row1_b]) : 0u;
    const uint32_t m0_a = (is_csf_a && metas_a != nullptr) ? static_cast<uint32_t>(metas_a[row0_a]) : 0u, m1_a = (is_csf_a && metas_a != nullptr) ? static_cast<uint32_t>(metas_a[row1_a]) : 0u;
    const uint32_t m0_b = (is_csf_b && metas_b != nullptr) ? static_cast<uint32_t>(metas_b[row0_b]) : 0u, m1_b = (is_csf_b && metas_b != nullptr) ? static_cast<uint32_t>(metas_b[row1_b]) : 0u;
    const uint32_t bm0_a = m0_a & 3u, bm1_a = m1_a & 3u, bm0_b = m0_b & 3u, bm1_b = m1_b & 3u;
    const bool has_exc_a = is_csf_a && (((m0_a | m1_a) & 0x80u) != 0u) && (descA.exc_row_off_va != 0ull);
    const bool has_exc_b = is_csf_b && (((m0_b | m1_b) & 0x80u) != 0u) && (descB.exc_row_off_va != 0ull);
    const uint64_t r0a_bp = static_cast<uint64_t>(row0_a) * descA.bp_words, r1a_bp = static_cast<uint64_t>(row1_a) * descA.bp_words;
    const uint64_t r0b_bp = static_cast<uint64_t>(row0_b) * descB.bp_words, r1b_bp = static_cast<uint64_t>(row1_b) * descB.bp_words;
    device const uint32_t* exc_off_a = reinterpret_cast<device const uint32_t*>(descA.exc_row_off_va);
    device const uint16_t* exc_col_a = reinterpret_cast<device const uint16_t*>(descA.exc_col_va);
    device const uint8_t* exc_exp_a = reinterpret_cast<device const uint8_t*>(descA.exc_exp_va);
    device const uint32_t* exc_off_b = reinterpret_cast<device const uint32_t*>(descB.exc_row_off_va);
    device const uint16_t* exc_col_b = reinterpret_cast<device const uint16_t*>(descB.exc_col_va);
    device const uint8_t* exc_exp_b = reinterpret_cast<device const uint8_t*>(descB.exc_exp_va);
    device const uint32_t* base_trellis_a = reinterpret_cast<device const uint32_t*>(descA.trellis_va) + static_cast<uint64_t>(rtA) * n_kt * descA.words_per_tile;
    device const uint32_t* base_trellis_b = reinterpret_cast<device const uint32_t*>(descB.trellis_va) + static_cast<uint64_t>(rtB) * n_kt * descB.words_per_tile;

    const uint32_t xrow = (x_is_pid || x_src_div <= 1u) ? pid : (pid / x_src_div);
    device const int8_t* xp0 = reinterpret_cast<device const int8_t*>(x_i8_va) + static_cast<uint64_t>(xrow) * K;
    const float xs0 = reinterpret_cast<device const float*>(x_sc_va)[xrow];
    float fa0 = 0.0f, fa1 = 0.0f, fb0 = 0.0f, fb1 = 0.0f;
    uint32_t cur_bw = 0xFFFFFFFFu, bp0a = 0u, bp1a = 0u, bp0b = 0u, bp1b = 0u;

    for (uint32_t col32 = wave; col32 < n_k32; col32 += 4u) {
        uint32_t sh0a, sh1a, sh0b, sh1b;
        if (is_csf_a) {
            const uint32_t bw_idx = col32 >> 5;
            if (bw_idx != cur_bw) {
                bp0a = bps_a[r0a_bp + bw_idx]; bp1a = bps_a[r1a_bp + bw_idx];
                if (is_csf_b) { bp0b = bps_b[r0b_bp + bw_idx]; bp1b = bps_b[r1b_bp + bw_idx]; }
                cur_bw = bw_idx;
            }
            const uint32_t bit = col32 & 31u;
            uint32_t e0a = b0_a + bm0_a + ((bp0a >> bit) & 1u), e1a = b1_a + bm1_a + ((bp1a >> bit) & 1u);
            if (has_exc_a) {
                if ((m0_a & 0x80u) != 0u) for (uint32_t i = exc_off_a[row0_a]; i < exc_off_a[row0_a + 1u]; ++i) if (exc_col_a[i] == col32) { e0a = exc_exp_a[i]; break; }
                if ((m1_a & 0x80u) != 0u) for (uint32_t i = exc_off_a[row1_a]; i < exc_off_a[row1_a + 1u]; ++i) if (exc_col_a[i] == col32) { e1a = exc_exp_a[i]; break; }
            }
            sh0a = (e0a >= b0_a) ? (e0a - b0_a) : 0u; sh1a = (e1a >= b1_a) ? (e1a - b1_a) : 0u;
        } else {
            sh0a = static_cast<uint32_t>(metas_a[static_cast<uint64_t>(row0_a) * n_k32 + col32]) - b0_a;
            sh1a = static_cast<uint32_t>(metas_a[static_cast<uint64_t>(row1_a) * n_k32 + col32]) - b1_a;
        }
        if (is_csf_b) {
            const uint32_t bw_idx = col32 >> 5;
            if (!is_csf_a && bw_idx != cur_bw) { bp0b = bps_b[r0b_bp + bw_idx]; bp1b = bps_b[r1b_bp + bw_idx]; cur_bw = bw_idx; }
            const uint32_t bit = col32 & 31u;
            uint32_t e0b = b0_b + bm0_b + ((bp0b >> bit) & 1u), e1b = b1_b + bm1_b + ((bp1b >> bit) & 1u);
            if (has_exc_b) {
                if ((m0_b & 0x80u) != 0u) for (uint32_t i = exc_off_b[row0_b]; i < exc_off_b[row0_b + 1u]; ++i) if (exc_col_b[i] == col32) { e0b = exc_exp_b[i]; break; }
                if ((m1_b & 0x80u) != 0u) for (uint32_t i = exc_off_b[row1_b]; i < exc_off_b[row1_b + 1u]; ++i) if (exc_col_b[i] == col32) { e1b = exc_exp_b[i]; break; }
            }
            sh0b = (e0b >= b0_b) ? (e0b - b0_b) : 0u; sh1b = (e1b >= b1_b) ? (e1b - b1_b) : 0u;
        } else {
            sh0b = static_cast<uint32_t>(metas_b[static_cast<uint64_t>(row0_b) * n_k32 + col32]) - b0_b;
            sh1b = static_cast<uint32_t>(metas_b[static_cast<uint64_t>(row1_b) * n_k32 + col32]) - b1_b;
        }
        const bool fast_a = (sh0a <= 3u && sh1a <= 3u), fast_b = (sh0b <= 3u && sh1b <= 3u);
        const float f0a = fast_a ? float(1u << sh0a) : 1.0f, f1a = fast_a ? float(1u << sh1a) : 1.0f;
        const float f0b = fast_b ? float(1u << sh0b) : 1.0f, f1b = fast_b ? float(1u << sh1b) : 1.0f;
        const uint32_t kt0 = col32 * 2u;
        const uint4 x4_0 = *reinterpret_cast<device const uint4*>(xp0 + kt0 * 16u);
        const uint4 x4_1 = *reinterpret_cast<device const uint4*>(xp0 + (kt0 + 1u) * 16u);
        device const uint32_t* pA = base_trellis_a + static_cast<uint64_t>(kt0) * descA.words_per_tile;
        device const uint32_t* pB = base_trellis_b + static_cast<uint64_t>(kt0) * descB.words_per_tile;
        const uint32_t twA0 = pA[lane], twA1 = (lane < 16u) ? pA[32u + lane] : 0u;
        const uint32_t twB0 = pB[lane], twB1 = (lane < 16u) ? pB[32u + lane] : 0u;
        const uint32_t xp_lo0 = ((r & 2u) == 0u) ? x4_0.x : x4_0.y, xp_hi0 = ((r & 2u) == 0u) ? x4_0.z : x4_0.w;
        const uint32_t xpack_s0 = ((r & 1u) == 0u) ? ((xp_lo0 & 0xFFFFu) | ((xp_hi0 & 0xFFFFu) << 16)) : ((xp_lo0 >> 16) | (xp_hi0 & 0xFFFF0000u));
        const uint32_t xp_lo1 = ((r & 2u) == 0u) ? x4_1.x : x4_1.y, xp_hi1 = ((r & 2u) == 0u) ? x4_1.z : x4_1.w;
        const uint32_t xpack_s1 = ((r & 1u) == 0u) ? ((xp_lo1 & 0xFFFFu) | ((xp_hi1 & 0xFFFFu) << 16)) : ((xp_lo1 >> 16) | (xp_hi1 & 0xFFFF0000u));
        const float4 xf0 = float4(as_type<char4>(xpack_s0)), xf1 = float4(as_type<char4>(xpack_s1));

        uint32_t wins[8];
        tm_ring3_extract_words_32(simd_shuffle(twA0, ushort(ia)), simd_shuffle(twA0, ushort(im)), simd_shuffle(twA0, ushort(ib)), span, s2, 3u, wins);
        const float4 wa0 = tm_lut_i8_f4_wins(lut_i8, wins, 0u, sh0a, fast_a);
        const float4 wa2 = tm_lut_i8_f4_wins(lut_i8, wins, 4u, sh1a, fast_a);
        tm_ring3_extract_words_32(
            (ia1 < 32u) ? simd_shuffle(twA0, ushort(ia1 & 31u)) : simd_shuffle(twA1, ushort(ia1 & 15u)),
            (im1 < 32u) ? simd_shuffle(twA0, ushort(im1 & 31u)) : simd_shuffle(twA1, ushort(im1 & 15u)),
            (ib1 < 32u) ? simd_shuffle(twA0, ushort(ib1 & 31u)) : simd_shuffle(twA1, ushort(ib1 & 15u)), span, s2, 3u, wins);
        const float4 wa1 = tm_lut_i8_f4_wins(lut_i8, wins, 0u, sh0a, fast_a);
        const float4 wa3 = tm_lut_i8_f4_wins(lut_i8, wins, 4u, sh1a, fast_a);
        const float4 sa0 = fma(wa0, xf0, wa1 * xf1), sa1 = fma(wa2, xf0, wa3 * xf1);
        fa0 = fma((sa0.x + sa0.y) + (sa0.z + sa0.w), f0a, fa0);
        fa1 = fma((sa1.x + sa1.y) + (sa1.z + sa1.w), f1a, fa1);

        tm_ring3_extract_words_32(simd_shuffle(twB0, ushort(ia)), simd_shuffle(twB0, ushort(im)), simd_shuffle(twB0, ushort(ib)), span, s2, 3u, wins);
        const float4 wb0 = tm_lut_i8_f4_wins(lut_i8, wins, 0u, sh0b, fast_b);
        const float4 wb2 = tm_lut_i8_f4_wins(lut_i8, wins, 4u, sh1b, fast_b);
        tm_ring3_extract_words_32(
            (ia1 < 32u) ? simd_shuffle(twB0, ushort(ia1 & 31u)) : simd_shuffle(twB1, ushort(ia1 & 15u)),
            (im1 < 32u) ? simd_shuffle(twB0, ushort(im1 & 31u)) : simd_shuffle(twB1, ushort(im1 & 15u)),
            (ib1 < 32u) ? simd_shuffle(twB0, ushort(ib1 & 31u)) : simd_shuffle(twB1, ushort(ib1 & 15u)), span, s2, 3u, wins);
        const float4 wb1 = tm_lut_i8_f4_wins(lut_i8, wins, 0u, sh0b, fast_b);
        const float4 wb3 = tm_lut_i8_f4_wins(lut_i8, wins, 4u, sh1b, fast_b);
        const float4 sb0 = fma(wb0, xf0, wb1 * xf1), sb1 = fma(wb2, xf0, wb3 * xf1);
        fb0 = fma((sb0.x + sb0.y) + (sb0.z + sb0.w), f0b, fb0);
        fb1 = fma((sb1.x + sb1.y) + (sb1.z + sb1.w), f1b, fb1);
    }
    fa0 += simd_shuffle_xor(fa0, ushort(1)); fa0 += simd_shuffle_xor(fa0, ushort(2));
    fa1 += simd_shuffle_xor(fa1, ushort(1)); fa1 += simd_shuffle_xor(fa1, ushort(2));
    fb0 += simd_shuffle_xor(fb0, ushort(1)); fb0 += simd_shuffle_xor(fb0, ushort(2));
    fb1 += simd_shuffle_xor(fb1, ushort(1)); fb1 += simd_shuffle_xor(fb1, ushort(2));
    if (r == 0u) {
        s_acc[wave][n0]       = fa0 * tm_rs_from_base(b0_a) * xs0;
        s_acc[wave][n0 + 8u]  = fa1 * tm_rs_from_base(b1_a) * xs0;
        s_acc[wave][16u + n0] = fb0 * tm_rs_from_base(b0_b) * xs0;
        s_acc[wave][24u + n0] = fb1 * tm_rs_from_base(b1_b) * xs0;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    tm_store_pair_out(outA_va, outB_va, out_stride, pid, rtA, rtB, tid, s_acc);
}

static inline void tm_gemv_pair_k4(
    uint64_t x_i8_va,
    uint64_t x_sc_va,
    uint64_t lut_e4m3_va,
    Hix2Ds41TrellisDesc descA,
    uint32_t rtA,
    uint64_t outA_va,
    Hix2Ds41TrellisDesc descB,
    uint32_t rtB,
    uint64_t outB_va,
    uint32_t out_stride,
    uint32_t x_src_div,
    bool x_is_pid,
    uint32_t start,
    uint32_t cnt,
    device const uint32_t* sorted_pairs,
    uint32_t tid,
    threadgroup float (*s_acc)[32]) {
    const uint32_t wave = tid >> 5, lane = tid & 31u, K = descA.k_cols, n_kt = K >> 4, n_k32 = K >> 5;
    const uint32_t r = lane & 3u, n0 = 2u * (lane >> 3) + ((lane >> 2) & 1u);
    const uint32_t row0_a = rtA * 16u + n0, row1_a = row0_a + 8u;
    const uint32_t row0_b = rtB * 16u + n0, row1_b = row0_b + 8u;
    device const uint8_t* metas_a = reinterpret_cast<device const uint8_t*>(descA.scale_meta_va);
    device const uint8_t* metas_b = reinterpret_cast<device const uint8_t*>(descB.scale_meta_va);
    device const uint8_t* lut8 = reinterpret_cast<device const uint8_t*>(lut_e4m3_va);
    device const uint32_t* base_trellis_a = reinterpret_cast<device const uint32_t*>(descA.trellis_va) + static_cast<uint64_t>(rtA) * n_kt * 32u;
    device const uint32_t* base_trellis_b = reinterpret_cast<device const uint32_t*>(descB.trellis_va) + static_cast<uint64_t>(rtB) * n_kt * 32u;
    device const int8_t* x_i8 = reinterpret_cast<device const int8_t*>(x_i8_va);
    device const float* x_sc = reinterpret_cast<device const float*>(x_sc_va);
    const ushort prev_lane = ushort((lane + 31u) & 31u);

    if (cnt == 1u) {
        const uint32_t pid = sorted_pairs[start];
        const uint32_t xrow = (x_is_pid || x_src_div <= 1u) ? pid : (pid / x_src_div);
        device const int8_t* xp = x_i8 + static_cast<uint64_t>(xrow) * K;
        const float xs = x_sc[xrow];
        float fa0 = 0.0f, fa1 = 0.0f, fb0 = 0.0f, fb1 = 0.0f;
        for (uint32_t col32 = wave; col32 < n_k32; col32 += 4u) {
            const float sc0a = tm_ue8m0_to_f32(metas_a[static_cast<uint64_t>(row0_a) * n_k32 + col32]);
            const float sc1a = tm_ue8m0_to_f32(metas_a[static_cast<uint64_t>(row1_a) * n_k32 + col32]);
            const float sc0b = tm_ue8m0_to_f32(metas_b[static_cast<uint64_t>(row0_b) * n_k32 + col32]);
            const float sc1b = tm_ue8m0_to_f32(metas_b[static_cast<uint64_t>(row1_b) * n_k32 + col32]);
            const uint32_t kt0 = col32 * 2u;
            device const uint32_t* pA = base_trellis_a + static_cast<uint64_t>(kt0) * 32u;
            device const uint32_t* pB = base_trellis_b + static_cast<uint64_t>(kt0) * 32u;
            const uint32_t twA0 = pA[lane], twA1 = pA[32u + lane];
            const uint32_t twB0 = pB[lane], twB1 = pB[32u + lane];
            const uint4 x4_0 = *reinterpret_cast<device const uint4*>(xp + kt0 * 16u);
            const uint4 x4_1 = *reinterpret_cast<device const uint4*>(xp + (kt0 + 1u) * 16u);
            const uint32_t xp_lo0 = ((r & 2u) == 0u) ? x4_0.x : x4_0.y, xp_hi0 = ((r & 2u) == 0u) ? x4_0.z : x4_0.w;
            const uint32_t xpack_s0 = ((r & 1u) == 0u) ? ((xp_lo0 & 0xFFFFu) | ((xp_hi0 & 0xFFFFu) << 16)) : ((xp_lo0 >> 16) | (xp_hi0 & 0xFFFF0000u));
            const uint32_t xp_lo1 = ((r & 2u) == 0u) ? x4_1.x : x4_1.y, xp_hi1 = ((r & 2u) == 0u) ? x4_1.z : x4_1.w;
            const uint32_t xpack_s1 = ((r & 1u) == 0u) ? ((xp_lo1 & 0xFFFFu) | ((xp_hi1 & 0xFFFFu) << 16)) : ((xp_lo1 >> 16) | (xp_hi1 & 0xFFFF0000u));
            const float4 xf0 = float4(as_type<char4>(xpack_s0)), xf1 = float4(as_type<char4>(xpack_s1));
            {
                const uint32_t pA0 = simd_shuffle(twA0, prev_lane), pA1 = simd_shuffle(twA1, prev_lane);
                const uint64_t uA0 = (static_cast<uint64_t>(pA0) << 32) | static_cast<uint64_t>(twA0);
                const uint64_t uA1 = (static_cast<uint64_t>(pA1) << 32) | static_cast<uint64_t>(twA1);
                const float4 wa0 = float4(tm_lut_e4m3_f32(lut8, uint32_t(uA0 >> 28) & 0xFFFFu), tm_lut_e4m3_f32(lut8, uint32_t(uA0 >> 24) & 0xFFFFu), tm_lut_e4m3_f32(lut8, uint32_t(uA0 >> 20) & 0xFFFFu), tm_lut_e4m3_f32(lut8, uint32_t(uA0 >> 16) & 0xFFFFu));
                const float4 wa1 = float4(tm_lut_e4m3_f32(lut8, uint32_t(uA1 >> 28) & 0xFFFFu), tm_lut_e4m3_f32(lut8, uint32_t(uA1 >> 24) & 0xFFFFu), tm_lut_e4m3_f32(lut8, uint32_t(uA1 >> 20) & 0xFFFFu), tm_lut_e4m3_f32(lut8, uint32_t(uA1 >> 16) & 0xFFFFu));
                const float4 wa2 = float4(tm_lut_e4m3_f32(lut8, uint32_t(uA0 >> 12) & 0xFFFFu), tm_lut_e4m3_f32(lut8, uint32_t(uA0 >> 8) & 0xFFFFu), tm_lut_e4m3_f32(lut8, uint32_t(uA0 >> 4) & 0xFFFFu), tm_lut_e4m3_f32(lut8, uint32_t(uA0) & 0xFFFFu));
                const float4 wa3 = float4(tm_lut_e4m3_f32(lut8, uint32_t(uA1 >> 12) & 0xFFFFu), tm_lut_e4m3_f32(lut8, uint32_t(uA1 >> 8) & 0xFFFFu), tm_lut_e4m3_f32(lut8, uint32_t(uA1 >> 4) & 0xFFFFu), tm_lut_e4m3_f32(lut8, uint32_t(uA1) & 0xFFFFu));
                const float4 sa0 = fma(wa0, xf0, wa1 * xf1), sa1 = fma(wa2, xf0, wa3 * xf1);
                fa0 = fma((sa0.x + sa0.y) + (sa0.z + sa0.w), sc0a, fa0);
                fa1 = fma((sa1.x + sa1.y) + (sa1.z + sa1.w), sc1a, fa1);
            }
            {
                const uint32_t pB0 = simd_shuffle(twB0, prev_lane), pB1 = simd_shuffle(twB1, prev_lane);
                const uint64_t uB0 = (static_cast<uint64_t>(pB0) << 32) | static_cast<uint64_t>(twB0);
                const uint64_t uB1 = (static_cast<uint64_t>(pB1) << 32) | static_cast<uint64_t>(twB1);
                const float4 wb0 = float4(tm_lut_e4m3_f32(lut8, uint32_t(uB0 >> 28) & 0xFFFFu), tm_lut_e4m3_f32(lut8, uint32_t(uB0 >> 24) & 0xFFFFu), tm_lut_e4m3_f32(lut8, uint32_t(uB0 >> 20) & 0xFFFFu), tm_lut_e4m3_f32(lut8, uint32_t(uB0 >> 16) & 0xFFFFu));
                const float4 wb1 = float4(tm_lut_e4m3_f32(lut8, uint32_t(uB1 >> 28) & 0xFFFFu), tm_lut_e4m3_f32(lut8, uint32_t(uB1 >> 24) & 0xFFFFu), tm_lut_e4m3_f32(lut8, uint32_t(uB1 >> 20) & 0xFFFFu), tm_lut_e4m3_f32(lut8, uint32_t(uB1 >> 16) & 0xFFFFu));
                const float4 wb2 = float4(tm_lut_e4m3_f32(lut8, uint32_t(uB0 >> 12) & 0xFFFFu), tm_lut_e4m3_f32(lut8, uint32_t(uB0 >> 8) & 0xFFFFu), tm_lut_e4m3_f32(lut8, uint32_t(uB0 >> 4) & 0xFFFFu), tm_lut_e4m3_f32(lut8, uint32_t(uB0) & 0xFFFFu));
                const float4 wb3 = float4(tm_lut_e4m3_f32(lut8, uint32_t(uB1 >> 12) & 0xFFFFu), tm_lut_e4m3_f32(lut8, uint32_t(uB1 >> 8) & 0xFFFFu), tm_lut_e4m3_f32(lut8, uint32_t(uB1 >> 4) & 0xFFFFu), tm_lut_e4m3_f32(lut8, uint32_t(uB1) & 0xFFFFu));
                const float4 sb0 = fma(wb0, xf0, wb1 * xf1), sb1 = fma(wb2, xf0, wb3 * xf1);
                fb0 = fma((sb0.x + sb0.y) + (sb0.z + sb0.w), sc0b, fb0);
                fb1 = fma((sb1.x + sb1.y) + (sb1.z + sb1.w), sc1b, fb1);
            }
        }
        fa0 += simd_shuffle_xor(fa0, ushort(1)); fa0 += simd_shuffle_xor(fa0, ushort(2));
        fa1 += simd_shuffle_xor(fa1, ushort(1)); fa1 += simd_shuffle_xor(fa1, ushort(2));
        fb0 += simd_shuffle_xor(fb0, ushort(1)); fb0 += simd_shuffle_xor(fb0, ushort(2));
        fb1 += simd_shuffle_xor(fb1, ushort(1)); fb1 += simd_shuffle_xor(fb1, ushort(2));
        if (r == 0u) {
            s_acc[wave][n0]       = fa0 * xs;
            s_acc[wave][n0 + 8u]  = fa1 * xs;
            s_acc[wave][16u + n0] = fb0 * xs;
            s_acc[wave][24u + n0] = fb1 * xs;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        tm_store_pair_out(outA_va, outB_va, out_stride, pid, rtA, rtB, tid, s_acc);
        return;
    }

    for (uint32_t base_m = 0u; base_m < cnt; base_m += 4u) {
        const uint32_t c_n = min(4u, cnt - base_m);
        uint32_t pids[4];
        uint64_t xoffs[4];
        float xscs[4], fa0[4] = { 0.0f, 0.0f, 0.0f, 0.0f }, fa1[4] = { 0.0f, 0.0f, 0.0f, 0.0f };
        float fb0[4] = { 0.0f, 0.0f, 0.0f, 0.0f }, fb1[4] = { 0.0f, 0.0f, 0.0f, 0.0f };
        for (uint32_t mi = 0u; mi < c_n; ++mi) {
            const uint32_t pid = sorted_pairs[start + base_m + mi];
            const uint32_t xrow = (x_is_pid || x_src_div <= 1u) ? pid : (pid / x_src_div);
            pids[mi] = pid; xoffs[mi] = static_cast<uint64_t>(xrow) * K; xscs[mi] = x_sc[xrow];
        }
        for (uint32_t col32 = wave; col32 < n_k32; col32 += 4u) {
            const uint32_t kt0 = col32 * 2u;
            {
                const float sc0a = tm_ue8m0_to_f32(metas_a[static_cast<uint64_t>(row0_a) * n_k32 + col32]);
                const float sc1a = tm_ue8m0_to_f32(metas_a[static_cast<uint64_t>(row1_a) * n_k32 + col32]);
                device const uint32_t* pA = base_trellis_a + static_cast<uint64_t>(kt0) * 32u;
                const uint32_t twA0 = pA[lane], twA1 = pA[32u + lane];
                const uint32_t pA0 = simd_shuffle(twA0, prev_lane), pA1 = simd_shuffle(twA1, prev_lane);
                const uint64_t uA0 = (static_cast<uint64_t>(pA0) << 32) | static_cast<uint64_t>(twA0);
                const uint64_t uA1 = (static_cast<uint64_t>(pA1) << 32) | static_cast<uint64_t>(twA1);
                const float4 wa0 = float4(tm_lut_e4m3_f32(lut8, uint32_t(uA0 >> 28) & 0xFFFFu), tm_lut_e4m3_f32(lut8, uint32_t(uA0 >> 24) & 0xFFFFu), tm_lut_e4m3_f32(lut8, uint32_t(uA0 >> 20) & 0xFFFFu), tm_lut_e4m3_f32(lut8, uint32_t(uA0 >> 16) & 0xFFFFu));
                const float4 wa1 = float4(tm_lut_e4m3_f32(lut8, uint32_t(uA1 >> 28) & 0xFFFFu), tm_lut_e4m3_f32(lut8, uint32_t(uA1 >> 24) & 0xFFFFu), tm_lut_e4m3_f32(lut8, uint32_t(uA1 >> 20) & 0xFFFFu), tm_lut_e4m3_f32(lut8, uint32_t(uA1 >> 16) & 0xFFFFu));
                const float4 wa2 = float4(tm_lut_e4m3_f32(lut8, uint32_t(uA0 >> 12) & 0xFFFFu), tm_lut_e4m3_f32(lut8, uint32_t(uA0 >> 8) & 0xFFFFu), tm_lut_e4m3_f32(lut8, uint32_t(uA0 >> 4) & 0xFFFFu), tm_lut_e4m3_f32(lut8, uint32_t(uA0) & 0xFFFFu));
                const float4 wa3 = float4(tm_lut_e4m3_f32(lut8, uint32_t(uA1 >> 12) & 0xFFFFu), tm_lut_e4m3_f32(lut8, uint32_t(uA1 >> 8) & 0xFFFFu), tm_lut_e4m3_f32(lut8, uint32_t(uA1 >> 4) & 0xFFFFu), tm_lut_e4m3_f32(lut8, uint32_t(uA1) & 0xFFFFu));
                for (uint32_t mi = 0u; mi < c_n; ++mi) {
                    device const int8_t* xp = x_i8 + xoffs[mi];
                    const uint4 x4_0 = *reinterpret_cast<device const uint4*>(xp + kt0 * 16u);
                    const uint4 x4_1 = *reinterpret_cast<device const uint4*>(xp + (kt0 + 1u) * 16u);
                    const uint32_t xp_lo0 = ((r & 2u) == 0u) ? x4_0.x : x4_0.y, xp_hi0 = ((r & 2u) == 0u) ? x4_0.z : x4_0.w;
                    const uint32_t xpack_s0 = ((r & 1u) == 0u) ? ((xp_lo0 & 0xFFFFu) | ((xp_hi0 & 0xFFFFu) << 16)) : ((xp_lo0 >> 16) | (xp_hi0 & 0xFFFF0000u));
                    const uint32_t xp_lo1 = ((r & 2u) == 0u) ? x4_1.x : x4_1.y, xp_hi1 = ((r & 2u) == 0u) ? x4_1.z : x4_1.w;
                    const uint32_t xpack_s1 = ((r & 1u) == 0u) ? ((xp_lo1 & 0xFFFFu) | ((xp_hi1 & 0xFFFFu) << 16)) : ((xp_lo1 >> 16) | (xp_hi1 & 0xFFFF0000u));
                    const float4 xf0 = float4(as_type<char4>(xpack_s0)), xf1 = float4(as_type<char4>(xpack_s1));
                    const float4 sa0 = fma(wa0, xf0, wa1 * xf1), sa1 = fma(wa2, xf0, wa3 * xf1);
                    fa0[mi] = fma((sa0.x + sa0.y) + (sa0.z + sa0.w), sc0a, fa0[mi]);
                    fa1[mi] = fma((sa1.x + sa1.y) + (sa1.z + sa1.w), sc1a, fa1[mi]);
                }
            }
            {
                const float sc0b = tm_ue8m0_to_f32(metas_b[static_cast<uint64_t>(row0_b) * n_k32 + col32]);
                const float sc1b = tm_ue8m0_to_f32(metas_b[static_cast<uint64_t>(row1_b) * n_k32 + col32]);
                device const uint32_t* pB = base_trellis_b + static_cast<uint64_t>(kt0) * 32u;
                const uint32_t twB0 = pB[lane], twB1 = pB[32u + lane];
                const uint32_t pB0 = simd_shuffle(twB0, prev_lane), pB1 = simd_shuffle(twB1, prev_lane);
                const uint64_t uB0 = (static_cast<uint64_t>(pB0) << 32) | static_cast<uint64_t>(twB0);
                const uint64_t uB1 = (static_cast<uint64_t>(pB1) << 32) | static_cast<uint64_t>(twB1);
                const float4 wb0 = float4(tm_lut_e4m3_f32(lut8, uint32_t(uB0 >> 28) & 0xFFFFu), tm_lut_e4m3_f32(lut8, uint32_t(uB0 >> 24) & 0xFFFFu), tm_lut_e4m3_f32(lut8, uint32_t(uB0 >> 20) & 0xFFFFu), tm_lut_e4m3_f32(lut8, uint32_t(uB0 >> 16) & 0xFFFFu));
                const float4 wb1 = float4(tm_lut_e4m3_f32(lut8, uint32_t(uB1 >> 28) & 0xFFFFu), tm_lut_e4m3_f32(lut8, uint32_t(uB1 >> 24) & 0xFFFFu), tm_lut_e4m3_f32(lut8, uint32_t(uB1 >> 20) & 0xFFFFu), tm_lut_e4m3_f32(lut8, uint32_t(uB1 >> 16) & 0xFFFFu));
                const float4 wb2 = float4(tm_lut_e4m3_f32(lut8, uint32_t(uB0 >> 12) & 0xFFFFu), tm_lut_e4m3_f32(lut8, uint32_t(uB0 >> 8) & 0xFFFFu), tm_lut_e4m3_f32(lut8, uint32_t(uB0 >> 4) & 0xFFFFu), tm_lut_e4m3_f32(lut8, uint32_t(uB0) & 0xFFFFu));
                const float4 wb3 = float4(tm_lut_e4m3_f32(lut8, uint32_t(uB1 >> 12) & 0xFFFFu), tm_lut_e4m3_f32(lut8, uint32_t(uB1 >> 8) & 0xFFFFu), tm_lut_e4m3_f32(lut8, uint32_t(uB1 >> 4) & 0xFFFFu), tm_lut_e4m3_f32(lut8, uint32_t(uB1) & 0xFFFFu));
                for (uint32_t mi = 0u; mi < c_n; ++mi) {
                    device const int8_t* xp = x_i8 + xoffs[mi];
                    const uint4 x4_0 = *reinterpret_cast<device const uint4*>(xp + kt0 * 16u);
                    const uint4 x4_1 = *reinterpret_cast<device const uint4*>(xp + (kt0 + 1u) * 16u);
                    const uint32_t xp_lo0 = ((r & 2u) == 0u) ? x4_0.x : x4_0.y, xp_hi0 = ((r & 2u) == 0u) ? x4_0.z : x4_0.w;
                    const uint32_t xpack_s0 = ((r & 1u) == 0u) ? ((xp_lo0 & 0xFFFFu) | ((xp_hi0 & 0xFFFFu) << 16)) : ((xp_lo0 >> 16) | (xp_hi0 & 0xFFFF0000u));
                    const uint32_t xp_lo1 = ((r & 2u) == 0u) ? x4_1.x : x4_1.y, xp_hi1 = ((r & 2u) == 0u) ? x4_1.z : x4_1.w;
                    const uint32_t xpack_s1 = ((r & 1u) == 0u) ? ((xp_lo1 & 0xFFFFu) | ((xp_hi1 & 0xFFFFu) << 16)) : ((xp_lo1 >> 16) | (xp_hi1 & 0xFFFF0000u));
                    const float4 xf0 = float4(as_type<char4>(xpack_s0)), xf1 = float4(as_type<char4>(xpack_s1));
                    const float4 sb0 = fma(wb0, xf0, wb1 * xf1), sb1 = fma(wb2, xf0, wb3 * xf1);
                    fb0[mi] = fma((sb0.x + sb0.y) + (sb0.z + sb0.w), sc0b, fb0[mi]);
                    fb1[mi] = fma((sb1.x + sb1.y) + (sb1.z + sb1.w), sc1b, fb1[mi]);
                }
            }
        }
        for (uint32_t mi = 0u; mi < c_n; ++mi) {
            float a0 = fa0[mi], a1 = fa1[mi], b0v = fb0[mi], b1v = fb1[mi];
            a0 += simd_shuffle_xor(a0, ushort(1)); a0 += simd_shuffle_xor(a0, ushort(2));
            a1 += simd_shuffle_xor(a1, ushort(1)); a1 += simd_shuffle_xor(a1, ushort(2));
            b0v += simd_shuffle_xor(b0v, ushort(1)); b0v += simd_shuffle_xor(b0v, ushort(2));
            b1v += simd_shuffle_xor(b1v, ushort(1)); b1v += simd_shuffle_xor(b1v, ushort(2));
            if (r == 0u) {
                const float xs = xscs[mi];
                s_acc[wave][n0]       = a0 * xs;
                s_acc[wave][n0 + 8u]  = a1 * xs;
                s_acc[wave][16u + n0] = b0v * xs;
                s_acc[wave][24u + n0] = b1v * xs;
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            tm_store_pair_out(outA_va, outB_va, out_stride, pids[mi], rtA, rtB, tid, s_acc);
            if (mi + 1u < c_n) threadgroup_barrier(mem_flags::mem_threadgroup);
        }
        if (base_m + 4u < cnt) threadgroup_barrier(mem_flags::mem_threadgroup);
    }
}

static inline void tm_gemv_pair_dispatch(
    uint64_t x_i8_va,
    uint64_t x_sc_va,
    uint64_t lut_e2m1_va,
    uint64_t lut_e4m3_va,
    Hix2Ds41TrellisDesc descA,
    uint32_t rtA,
    uint64_t outA_va,
    Hix2Ds41TrellisDesc descB,
    uint32_t rtB,
    uint64_t outB_va,
    uint32_t out_stride,
    uint32_t x_src_div,
    bool x_is_pid,
    uint32_t start,
    uint32_t cnt,
    device const uint32_t* sorted_pairs,
    uint32_t tid,
    threadgroup float (*s_acc)[32]) {
    if (descA.rate == HIX2_TRELLIS_RATE_K4) {
        tm_gemv_pair_k4(x_i8_va, x_sc_va, lut_e4m3_va, descA, rtA, outA_va, descB, rtB, outB_va,
            out_stride, x_src_div, x_is_pid, start, cnt, sorted_pairs, tid, s_acc);
        return;
    }
    if (cnt == 1u && descA.bits == 2u) {
        tm_gemv_pair_k2_m1(x_i8_va, x_sc_va, lut_e2m1_va, descA, rtA, outA_va, descB, rtB, outB_va,
            out_stride, x_src_div, x_is_pid, sorted_pairs[start], tid, s_acc);
        return;
    }
    if (cnt == 1u && descA.bits == 3u) {
        tm_gemv_pair_k3_m1(x_i8_va, x_sc_va, lut_e2m1_va, descA, rtA, outA_va, descB, rtB, outB_va,
            out_stride, x_src_div, x_is_pid, sorted_pairs[start], tid, s_acc);
        return;
    }

    const uint32_t wave = tid >> 5, lane = tid & 31u;
    const uint32_t K = descA.k_cols, n_kt = K >> 4, n_k32 = K >> 5;
    const uint32_t r = lane & 3u, n0 = 2u * (lane >> 3) + ((lane >> 2) & 1u);
    const uint32_t row0_a = rtA * 16u + n0, row1_a = row0_a + 8u;
    const uint32_t row0_b = rtB * 16u + n0, row1_b = row0_b + 8u;
    device const uint32_t* base_trellis_a = reinterpret_cast<device const uint32_t*>(descA.trellis_va) + static_cast<uint64_t>(rtA) * n_kt * descA.words_per_tile;
    device const uint32_t* base_trellis_b = reinterpret_cast<device const uint32_t*>(descB.trellis_va) + static_cast<uint64_t>(rtB) * n_kt * descB.words_per_tile;
    device const int8_t* x_i8 = reinterpret_cast<device const int8_t*>(x_i8_va);
    device const float* x_sc = reinterpret_cast<device const float*>(x_sc_va);

    const uint32_t ib2 = (lane >> 1) & 15u, ia2 = (ib2 + 15u) & 15u, odd = lane & 1u;
    const uint32_t bits = descA.bits;
    const uint32_t ring_sz = 8u * bits;
    const uint32_t b1 = (8u * lane + 257u) * bits, b0 = b1 - 16u, b2 = b1 + 7u * bits;
    const uint32_t i0 = b0 >> 5, i2 = (b2 - 1u) >> 5, span = i2 - i0;
    const uint32_t ia = (i0 >= ring_sz) ? (i0 - ring_sz) : i0, ib = (i2 >= ring_sz) ? (i2 - ring_sz) : i2;
    const uint32_t im_raw = i0 + 1u, im = (im_raw >= ring_sz) ? (im_raw - ring_sz) : im_raw, s2 = (i2 + 1u) * 32u - b2;

    device const int8_t* lut_i8 = tm_lut_e2m1_i8_ptr(lut_e2m1_va);
    device const uint8_t* bases_a = reinterpret_cast<device const uint8_t*>(descA.scale_base_va);
    device const uint8_t* metas_a = reinterpret_cast<device const uint8_t*>(descA.scale_meta_va);
    device const uint32_t* bps_a = reinterpret_cast<device const uint32_t*>(descA.scale_bp_va);
    device const uint8_t* bases_b = reinterpret_cast<device const uint8_t*>(descB.scale_base_va);
    device const uint8_t* metas_b = reinterpret_cast<device const uint8_t*>(descB.scale_meta_va);
    device const uint32_t* bps_b = reinterpret_cast<device const uint32_t*>(descB.scale_bp_va);
    const bool is_csf_a = (descA.flags & HIX2_TRELLIS_FLAG_CSF) != 0u;
    const bool is_csf_b = (descB.flags & HIX2_TRELLIS_FLAG_CSF) != 0u;
    const uint32_t b0_a = is_csf_a ? static_cast<uint32_t>(bases_a[row0_a]) : 0u, b1_a = is_csf_a ? static_cast<uint32_t>(bases_a[row1_a]) : 0u;
    const uint32_t b0_b = is_csf_b ? static_cast<uint32_t>(bases_b[row0_b]) : 0u, b1_b = is_csf_b ? static_cast<uint32_t>(bases_b[row1_b]) : 0u;
    const uint32_t m0_a = (is_csf_a && metas_a != nullptr) ? static_cast<uint32_t>(metas_a[row0_a]) : 0u, m1_a = (is_csf_a && metas_a != nullptr) ? static_cast<uint32_t>(metas_a[row1_a]) : 0u;
    const uint32_t m0_b = (is_csf_b && metas_b != nullptr) ? static_cast<uint32_t>(metas_b[row0_b]) : 0u, m1_b = (is_csf_b && metas_b != nullptr) ? static_cast<uint32_t>(metas_b[row1_b]) : 0u;
    const uint32_t bm0_a = m0_a & 3u, bm1_a = m1_a & 3u, bm0_b = m0_b & 3u, bm1_b = m1_b & 3u;
    const bool has_exc_a = is_csf_a && (((m0_a | m1_a) & 0x80u) != 0u) && (descA.exc_row_off_va != 0ull);
    const bool has_exc_b = is_csf_b && (((m0_b | m1_b) & 0x80u) != 0u) && (descB.exc_row_off_va != 0ull);
    const uint64_t r0a_bp = static_cast<uint64_t>(row0_a) * descA.bp_words, r1a_bp = static_cast<uint64_t>(row1_a) * descA.bp_words;
    const uint64_t r0b_bp = static_cast<uint64_t>(row0_b) * descB.bp_words, r1b_bp = static_cast<uint64_t>(row1_b) * descB.bp_words;
    device const uint32_t* exc_off_a = reinterpret_cast<device const uint32_t*>(descA.exc_row_off_va);
    device const uint16_t* exc_col_a = reinterpret_cast<device const uint16_t*>(descA.exc_col_va);
    device const uint8_t* exc_exp_a = reinterpret_cast<device const uint8_t*>(descA.exc_exp_va);
    device const uint32_t* exc_off_b = reinterpret_cast<device const uint32_t*>(descB.exc_row_off_va);
    device const uint16_t* exc_col_b = reinterpret_cast<device const uint16_t*>(descB.exc_col_va);
    device const uint8_t* exc_exp_b = reinterpret_cast<device const uint8_t*>(descB.exc_exp_va);

    for (uint32_t base_m = 0u; base_m < cnt; base_m += 4u) {
        const uint32_t c_n = min(4u, cnt - base_m);
        uint32_t pids[4];
        uint64_t xoffs[4];
        float xscs[4], fa0[4] = { 0.0f, 0.0f, 0.0f, 0.0f }, fa1[4] = { 0.0f, 0.0f, 0.0f, 0.0f };
        float fb0[4] = { 0.0f, 0.0f, 0.0f, 0.0f }, fb1[4] = { 0.0f, 0.0f, 0.0f, 0.0f };
        for (uint32_t mi = 0u; mi < c_n; ++mi) {
            const uint32_t pid = sorted_pairs[start + base_m + mi];
            const uint32_t xrow = (x_is_pid || x_src_div <= 1u) ? pid : (pid / x_src_div);
            pids[mi] = pid; xoffs[mi] = static_cast<uint64_t>(xrow) * K; xscs[mi] = x_sc[xrow];
        }
        uint32_t cur_bw = 0xFFFFFFFFu, bp0a = 0u, bp1a = 0u, bp0b = 0u, bp1b = 0u;
        for (uint32_t col32 = wave; col32 < n_k32; col32 += 4u) {
            uint32_t sh0a, sh1a, sh0b, sh1b;
            if (is_csf_a) {
                const uint32_t bw_idx = col32 >> 5;
                if (bw_idx != cur_bw) {
                    bp0a = bps_a[r0a_bp + bw_idx]; bp1a = bps_a[r1a_bp + bw_idx];
                    if (is_csf_b) { bp0b = bps_b[r0b_bp + bw_idx]; bp1b = bps_b[r1b_bp + bw_idx]; }
                    cur_bw = bw_idx;
                }
                const uint32_t bit = col32 & 31u;
                uint32_t e0a = b0_a + bm0_a + ((bp0a >> bit) & 1u), e1a = b1_a + bm1_a + ((bp1a >> bit) & 1u);
                if (has_exc_a) {
                    if ((m0_a & 0x80u) != 0u) for (uint32_t i = exc_off_a[row0_a]; i < exc_off_a[row0_a + 1u]; ++i) if (exc_col_a[i] == col32) { e0a = exc_exp_a[i]; break; }
                    if ((m1_a & 0x80u) != 0u) for (uint32_t i = exc_off_a[row1_a]; i < exc_off_a[row1_a + 1u]; ++i) if (exc_col_a[i] == col32) { e1a = exc_exp_a[i]; break; }
                }
                sh0a = (e0a >= b0_a) ? (e0a - b0_a) : 0u; sh1a = (e1a >= b1_a) ? (e1a - b1_a) : 0u;
            } else {
                sh0a = static_cast<uint32_t>(metas_a[static_cast<uint64_t>(row0_a) * n_k32 + col32]) - b0_a;
                sh1a = static_cast<uint32_t>(metas_a[static_cast<uint64_t>(row1_a) * n_k32 + col32]) - b1_a;
            }
            if (is_csf_b) {
                const uint32_t bw_idx = col32 >> 5;
                if (!is_csf_a && bw_idx != cur_bw) { bp0b = bps_b[r0b_bp + bw_idx]; bp1b = bps_b[r1b_bp + bw_idx]; cur_bw = bw_idx; }
                const uint32_t bit = col32 & 31u;
                uint32_t e0b = b0_b + bm0_b + ((bp0b >> bit) & 1u), e1b = b1_b + bm1_b + ((bp1b >> bit) & 1u);
                if (has_exc_b) {
                    if ((m0_b & 0x80u) != 0u) for (uint32_t i = exc_off_b[row0_b]; i < exc_off_b[row0_b + 1u]; ++i) if (exc_col_b[i] == col32) { e0b = exc_exp_b[i]; break; }
                    if ((m1_b & 0x80u) != 0u) for (uint32_t i = exc_off_b[row1_b]; i < exc_off_b[row1_b + 1u]; ++i) if (exc_col_b[i] == col32) { e1b = exc_exp_b[i]; break; }
                }
                sh0b = (e0b >= b0_b) ? (e0b - b0_b) : 0u; sh1b = (e1b >= b1_b) ? (e1b - b1_b) : 0u;
            } else {
                sh0b = static_cast<uint32_t>(metas_b[static_cast<uint64_t>(row0_b) * n_k32 + col32]) - b0_b;
                sh1b = static_cast<uint32_t>(metas_b[static_cast<uint64_t>(row1_b) * n_k32 + col32]) - b1_b;
            }
            const bool fast_a = (sh0a <= 3u && sh1a <= 3u);
            const bool fast_b = (sh0b <= 3u && sh1b <= 3u);
            const float f0a = fast_a ? float(1u << sh0a) : 1.0f, f1a = fast_a ? float(1u << sh1a) : 1.0f;
            const float f0b = fast_b ? float(1u << sh0b) : 1.0f, f1b = fast_b ? float(1u << sh1b) : 1.0f;
            const uint32_t kt0 = col32 * 2u;
            device const uint32_t* pA = base_trellis_a + static_cast<uint64_t>(kt0) * descA.words_per_tile;
            device const uint32_t* pB = base_trellis_b + static_cast<uint64_t>(kt0) * descB.words_per_tile;
            float4 wa0, wa1, wa2, wa3, wb0, wb1, wb2, wb3;
            if (bits == 2u) {
                const uint32_t twA = pA[lane], twB = pB[lane];
                const uint32_t a_ib0 = simd_shuffle(twA, ushort(ib2)), a_ia0 = simd_shuffle(twA, ushort(ia2));
                const uint32_t a_ib1 = simd_shuffle(twA, ushort(16u + ib2)), a_ia1 = simd_shuffle(twA, ushort(16u + ia2));
                const uint32_t pA0 = (odd != 0u) ? a_ib0 : ((a_ia0 << 16) | (a_ib0 >> 16));
                const uint32_t pA1 = (odd != 0u) ? a_ib1 : ((a_ia1 << 16) | (a_ib1 >> 16));
                const uint32_t b_ib0 = simd_shuffle(twB, ushort(ib2)), b_ia0 = simd_shuffle(twB, ushort(ia2));
                const uint32_t b_ib1 = simd_shuffle(twB, ushort(16u + ib2)), b_ia1 = simd_shuffle(twB, ushort(16u + ia2));
                const uint32_t pB0 = (odd != 0u) ? b_ib0 : ((b_ia0 << 16) | (b_ib0 >> 16));
                const uint32_t pB1 = (odd != 0u) ? b_ib1 : ((b_ia1 << 16) | (b_ib1 >> 16));
                wa0 = tm_lut_i8_f4_p32(lut_i8, pA0, 8u, sh0a, fast_a); wa1 = tm_lut_i8_f4_p32(lut_i8, pA1, 8u, sh0a, fast_a);
                wa2 = tm_lut_i8_f4_p32(lut_i8, pA0, 0u, sh1a, fast_a); wa3 = tm_lut_i8_f4_p32(lut_i8, pA1, 0u, sh1a, fast_a);
                wb0 = tm_lut_i8_f4_p32(lut_i8, pB0, 8u, sh0b, fast_b); wb1 = tm_lut_i8_f4_p32(lut_i8, pB1, 8u, sh0b, fast_b);
                wb2 = tm_lut_i8_f4_p32(lut_i8, pB0, 0u, sh1b, fast_b); wb3 = tm_lut_i8_f4_p32(lut_i8, pB1, 0u, sh1b, fast_b);
            } else {
                const uint32_t twA0 = pA[lane], twA1 = (lane < 16u) ? pA[32u + lane] : 0u;
                const uint32_t twB0 = pB[lane], twB1 = (lane < 16u) ? pB[32u + lane] : 0u;
                const uint32_t ia1 = 24u + ia, im1 = 24u + im, ib1 = 24u + ib;
                uint32_t wins[8];
                tm_ring3_extract_words_32(simd_shuffle(twA0, ushort(ia)), simd_shuffle(twA0, ushort(im)), simd_shuffle(twA0, ushort(ib)), span, s2, 3u, wins);
                wa0 = tm_lut_i8_f4_wins(lut_i8, wins, 0u, sh0a, fast_a); wa2 = tm_lut_i8_f4_wins(lut_i8, wins, 4u, sh1a, fast_a);
                tm_ring3_extract_words_32(
                    (ia1 < 32u) ? simd_shuffle(twA0, ushort(ia1 & 31u)) : simd_shuffle(twA1, ushort(ia1 & 15u)),
                    (im1 < 32u) ? simd_shuffle(twA0, ushort(im1 & 31u)) : simd_shuffle(twA1, ushort(im1 & 15u)),
                    (ib1 < 32u) ? simd_shuffle(twA0, ushort(ib1 & 31u)) : simd_shuffle(twA1, ushort(ib1 & 15u)), span, s2, 3u, wins);
                wa1 = tm_lut_i8_f4_wins(lut_i8, wins, 0u, sh0a, fast_a); wa3 = tm_lut_i8_f4_wins(lut_i8, wins, 4u, sh1a, fast_a);
                tm_ring3_extract_words_32(simd_shuffle(twB0, ushort(ia)), simd_shuffle(twB0, ushort(im)), simd_shuffle(twB0, ushort(ib)), span, s2, 3u, wins);
                wb0 = tm_lut_i8_f4_wins(lut_i8, wins, 0u, sh0b, fast_b); wb2 = tm_lut_i8_f4_wins(lut_i8, wins, 4u, sh1b, fast_b);
                tm_ring3_extract_words_32(
                    (ia1 < 32u) ? simd_shuffle(twB0, ushort(ia1 & 31u)) : simd_shuffle(twB1, ushort(ia1 & 15u)),
                    (im1 < 32u) ? simd_shuffle(twB0, ushort(im1 & 31u)) : simd_shuffle(twB1, ushort(im1 & 15u)),
                    (ib1 < 32u) ? simd_shuffle(twB0, ushort(ib1 & 31u)) : simd_shuffle(twB1, ushort(ib1 & 15u)), span, s2, 3u, wins);
                wb1 = tm_lut_i8_f4_wins(lut_i8, wins, 0u, sh0b, fast_b); wb3 = tm_lut_i8_f4_wins(lut_i8, wins, 4u, sh1b, fast_b);
            }
            for (uint32_t mi = 0u; mi < c_n; ++mi) {
                device const int8_t* xp = x_i8 + xoffs[mi];
                const uint4 x4_0 = *reinterpret_cast<device const uint4*>(xp + kt0 * 16u);
                const uint4 x4_1 = *reinterpret_cast<device const uint4*>(xp + (kt0 + 1u) * 16u);
                const uint32_t xp_lo0 = ((r & 2u) == 0u) ? x4_0.x : x4_0.y, xp_hi0 = ((r & 2u) == 0u) ? x4_0.z : x4_0.w;
                const uint32_t xpack_s0 = ((r & 1u) == 0u) ? ((xp_lo0 & 0xFFFFu) | ((xp_hi0 & 0xFFFFu) << 16)) : ((xp_lo0 >> 16) | (xp_hi0 & 0xFFFF0000u));
                const uint32_t xp_lo1 = ((r & 2u) == 0u) ? x4_1.x : x4_1.y, xp_hi1 = ((r & 2u) == 0u) ? x4_1.z : x4_1.w;
                const uint32_t xpack_s1 = ((r & 1u) == 0u) ? ((xp_lo1 & 0xFFFFu) | ((xp_hi1 & 0xFFFFu) << 16)) : ((xp_lo1 >> 16) | (xp_hi1 & 0xFFFF0000u));
                const float4 xf0 = float4(as_type<char4>(xpack_s0)), xf1 = float4(as_type<char4>(xpack_s1));
                const float4 sa0 = fma(wa0, xf0, wa1 * xf1), sa1 = fma(wa2, xf0, wa3 * xf1);
                const float4 sb0 = fma(wb0, xf0, wb1 * xf1), sb1 = fma(wb2, xf0, wb3 * xf1);
                fa0[mi] = fma((sa0.x + sa0.y) + (sa0.z + sa0.w), f0a, fa0[mi]);
                fa1[mi] = fma((sa1.x + sa1.y) + (sa1.z + sa1.w), f1a, fa1[mi]);
                fb0[mi] = fma((sb0.x + sb0.y) + (sb0.z + sb0.w), f0b, fb0[mi]);
                fb1[mi] = fma((sb1.x + sb1.y) + (sb1.z + sb1.w), f1b, fb1[mi]);
            }
        }
        for (uint32_t mi = 0u; mi < c_n; ++mi) {
            float a0 = fa0[mi], a1 = fa1[mi], b0v = fb0[mi], b1v = fb1[mi];
            a0 += simd_shuffle_xor(a0, ushort(1)); a0 += simd_shuffle_xor(a0, ushort(2));
            a1 += simd_shuffle_xor(a1, ushort(1)); a1 += simd_shuffle_xor(a1, ushort(2));
            b0v += simd_shuffle_xor(b0v, ushort(1)); b0v += simd_shuffle_xor(b0v, ushort(2));
            b1v += simd_shuffle_xor(b1v, ushort(1)); b1v += simd_shuffle_xor(b1v, ushort(2));
            if (r == 0u) {
                const float xs = xscs[mi];
                s_acc[wave][n0] = a0 * tm_rs_from_base(b0_a) * xs;
                s_acc[wave][n0 + 8u] = a1 * tm_rs_from_base(b1_a) * xs;
                s_acc[wave][16u + n0] = b0v * tm_rs_from_base(b0_b) * xs;
                s_acc[wave][24u + n0] = b1v * tm_rs_from_base(b1_b) * xs;
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            tm_store_pair_out(outA_va, outB_va, out_stride, pids[mi], rtA, rtB, tid, s_acc);
            if (mi + 1u < c_n) threadgroup_barrier(mem_flags::mem_threadgroup);
        }
        if (base_m + 4u < cnt) threadgroup_barrier(mem_flags::mem_threadgroup);
    }
}

// 4-wave split-K 2RT GEMV using FP32 float4 dots across K2, K3, and K4 with cnt <= 4 weight reuse.
// Grid: (ceil(n_rt/2), max_active_u, 1), Block: (128, 1, 1)
kernel void hix2_ds41_trellismx_gemv_2rt_m4(
    constant Hix2Ds41TrellisMoeBucketArgs& a [[buffer(0)]],
    uint3 gid [[threadgroup_position_in_grid]],
    uint3 lid [[thread_position_in_threadgroup]]) {
    threadgroup float s_acc[4][32];
    const uint32_t rt0 = gid.x * 2u;
    const uint32_t u = gid.y;
    if (u >= a.max_active_u) return;
    device const uint32_t* act_offs = reinterpret_cast<device const uint32_t*>(a.active_offs_va);
    const uint32_t start = act_offs[u * 2u + 0u];
    const uint32_t cnt = act_offs[u * 2u + 1u];
    if (cnt == 0u) return;
    const uint32_t eid = reinterpret_cast<device const uint32_t*>(a.active_eids_va)[u] % a.expert_mod;
    const Hix2Ds41TrellisDesc desc = reinterpret_cast<device const Hix2Ds41TrellisDesc*>(a.descs_va)[eid];
    const uint32_t n_rt = desc.r_total >> 4;
    if (rt0 >= n_rt) return;

    device const uint32_t* sorted_pairs = reinterpret_cast<device const uint32_t*>(a.sorted_pairs_va);
    if (rt0 + 1u >= n_rt) {
        for (uint32_t mi = 0u; mi < cnt; ++mi) {
            tm_gemv_m1_2rt_step(a, desc, rt0, n_rt, sorted_pairs[start + mi], lid.x, s_acc);
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
        return;
    }

    tm_gemv_pair_dispatch(
        a.x_i8_va, a.x_sc_va, a.lut_e2m1_va, a.lut_e4m3_va,
        desc, rt0, a.out_va, desc, rt0 + 1u, a.out_va,
        a.out_stride, a.x_src_div, (a.x_is_pid != 0u),
        start, cnt, sorted_pairs, lid.x, s_acc);
}

// ---------------------------------------------------------------------------
// Helper: Cooperative 16x16 LUT Decode -> threadgroup int8_t / half
// ---------------------------------------------------------------------------
static inline void tm_decode_tile_pair_i8_tg_sw(
    Hix2Ds41TrellisDesc desc,
    device const int8_t* lut_i8,
    uint32_t rt,
    uint32_t kt0,
    uint32_t n_kt,
    uint32_t lane,
    threadgroup int8_t* dst0,
    threadgroup int8_t* dst1,
    uint32_t dst_stride) {
    const uint32_t r = lane & 3u;
    const uint32_t n0 = 2u * (lane >> 3) + ((lane >> 2) & 1u);
    const uint32_t col32 = kt0 >> 1;
    const uint32_t sh_lane = (lane < 16u) ? tm_csf_block_shift(desc, rt * 16u + lane, col32) : 0u;
    const uint32_t sh0 = simd_shuffle(sh_lane, static_cast<ushort>(n0));
    const uint32_t sh1 = simd_shuffle(sh_lane, static_cast<ushort>(n0 + 8u));

    const uint32_t bits = desc.bits;
    const uint32_t ring_sz = 8u * bits;
    const uint32_t b1 = (8u * lane + 257u) * bits;
    const uint32_t b0 = b1 - 16u;
    const uint32_t b2 = b1 + 7u * bits;
    const uint32_t i0 = b0 >> 5;
    const uint32_t i2 = (b2 - 1u) >> 5;
    const uint32_t span = i2 - i0;
    const uint32_t ia = (i0 >= ring_sz) ? (i0 - ring_sz) : i0;
    const uint32_t ib = (i2 >= ring_sz) ? (i2 - ring_sz) : i2;
    const uint32_t im_raw = i0 + 1u;
    const uint32_t im = (im_raw >= ring_sz) ? (im_raw - ring_sz) : im_raw;
    const uint32_t s2 = (i2 + 1u) * 32u - b2;

    device const uint32_t* base_trellis = reinterpret_cast<device const uint32_t*>(desc.trellis_va) +
        static_cast<uint64_t>(rt) * n_kt * desc.words_per_tile;
    device const uint32_t* pair_p = base_trellis + static_cast<uint64_t>(kt0) * desc.words_per_tile;
    threadgroup int8_t* d0_0 = dst0 + n0 * dst_stride;
    threadgroup int8_t* d0_1 = dst0 + (n0 + 8u) * dst_stride;
    threadgroup int8_t* d1_0 = dst1 + n0 * dst_stride;
    threadgroup int8_t* d1_1 = dst1 + (n0 + 8u) * dst_stride;

    if (bits == 2u) {
        const uint32_t tw = pair_p[lane];
        uint32_t wins0[8], wins1[8];
        tm_ring3_extract_words_32(simd_shuffle(tw, static_cast<ushort>(ia)), 0u, simd_shuffle(tw, static_cast<ushort>(ib)), span, s2, 2u, wins0);
        tm_ring3_extract_words_32(simd_shuffle(tw, static_cast<ushort>(16u + ia)), 0u, simd_shuffle(tw, static_cast<ushort>(16u + ib)), span, s2, 2u, wins1);
        const uint2 wp0 = tm_decode_wins_i8x4(lut_i8, wins0, sh0, sh1);
        const uint2 wp1 = tm_decode_wins_i8x4(lut_i8, wins1, sh0, sh1);
        *reinterpret_cast<threadgroup uint16_t*>(d0_0 + 2u * r) = static_cast<uint16_t>(wp0.x & 0xFFFFu);
        *reinterpret_cast<threadgroup uint16_t*>(d0_0 + 2u * r + 8u) = static_cast<uint16_t>(wp0.x >> 16);
        *reinterpret_cast<threadgroup uint16_t*>(d0_1 + 2u * r) = static_cast<uint16_t>(wp0.y & 0xFFFFu);
        *reinterpret_cast<threadgroup uint16_t*>(d0_1 + 2u * r + 8u) = static_cast<uint16_t>(wp0.y >> 16);
        *reinterpret_cast<threadgroup uint16_t*>(d1_0 + 2u * r) = static_cast<uint16_t>(wp1.x & 0xFFFFu);
        *reinterpret_cast<threadgroup uint16_t*>(d1_0 + 2u * r + 8u) = static_cast<uint16_t>(wp1.x >> 16);
        *reinterpret_cast<threadgroup uint16_t*>(d1_1 + 2u * r) = static_cast<uint16_t>(wp1.y & 0xFFFFu);
        *reinterpret_cast<threadgroup uint16_t*>(d1_1 + 2u * r + 8u) = static_cast<uint16_t>(wp1.y >> 16);
    } else if (bits == 3u) {
        const uint32_t tw0 = pair_p[lane];
        const uint32_t tw1 = (lane < 16u) ? pair_p[32u + lane] : 0u;
        uint32_t wins0[8], wins1[8];
        tm_ring3_extract_words_32(
            simd_shuffle(tw0, static_cast<ushort>(ia)),
            simd_shuffle(tw0, static_cast<ushort>(im)),
            simd_shuffle(tw0, static_cast<ushort>(ib)),
            span, s2, 3u, wins0);
        const uint32_t ia1 = 24u + ia;
        const uint32_t im1 = 24u + im;
        const uint32_t ib1 = 24u + ib;
        const uint32_t w_ia1_0 = simd_shuffle(tw0, static_cast<ushort>(ia1 & 31u));
        const uint32_t w_ia1_1 = simd_shuffle(tw1, static_cast<ushort>(ia1 & 15u));
        const uint32_t w_im1_0 = simd_shuffle(tw0, static_cast<ushort>(im1 & 31u));
        const uint32_t w_im1_1 = simd_shuffle(tw1, static_cast<ushort>(im1 & 15u));
        const uint32_t w_ib1_0 = simd_shuffle(tw0, static_cast<ushort>(ib1 & 31u));
        const uint32_t w_ib1_1 = simd_shuffle(tw1, static_cast<ushort>(ib1 & 15u));
        tm_ring3_extract_words_32(
            (ia1 < 32u) ? w_ia1_0 : w_ia1_1,
            (im1 < 32u) ? w_im1_0 : w_im1_1,
            (ib1 < 32u) ? w_ib1_0 : w_ib1_1,
            span, s2, 3u, wins1);
        const uint2 wp0 = tm_decode_wins_i8x4(lut_i8, wins0, sh0, sh1);
        const uint2 wp1 = tm_decode_wins_i8x4(lut_i8, wins1, sh0, sh1);
        *reinterpret_cast<threadgroup uint16_t*>(d0_0 + 2u * r) = static_cast<uint16_t>(wp0.x & 0xFFFFu);
        *reinterpret_cast<threadgroup uint16_t*>(d0_0 + 2u * r + 8u) = static_cast<uint16_t>(wp0.x >> 16);
        *reinterpret_cast<threadgroup uint16_t*>(d0_1 + 2u * r) = static_cast<uint16_t>(wp0.y & 0xFFFFu);
        *reinterpret_cast<threadgroup uint16_t*>(d0_1 + 2u * r + 8u) = static_cast<uint16_t>(wp0.y >> 16);
        *reinterpret_cast<threadgroup uint16_t*>(d1_0 + 2u * r) = static_cast<uint16_t>(wp1.x & 0xFFFFu);
        *reinterpret_cast<threadgroup uint16_t*>(d1_0 + 2u * r + 8u) = static_cast<uint16_t>(wp1.x >> 16);
        *reinterpret_cast<threadgroup uint16_t*>(d1_1 + 2u * r) = static_cast<uint16_t>(wp1.y & 0xFFFFu);
        *reinterpret_cast<threadgroup uint16_t*>(d1_1 + 2u * r + 8u) = static_cast<uint16_t>(wp1.y >> 16);
    } else {
        device const uint32_t* t0p = pair_p;
        device const uint32_t* t1p = pair_p + desc.words_per_tile;
        uint32_t wins0[8], wins1[8];
        tm_ring3_extract_lane_shfl((lane < desc.words_per_tile) ? t0p[lane] : 0u, 0u, lane, bits, wins0);
        tm_ring3_extract_lane_shfl((lane < desc.words_per_tile) ? t1p[lane] : 0u, 0u, lane, bits, wins1);
        const uint2 wp0 = tm_decode_wins_i8x4(lut_i8, wins0, sh0, sh1);
        const uint2 wp1 = tm_decode_wins_i8x4(lut_i8, wins1, sh0, sh1);
        *reinterpret_cast<threadgroup uint16_t*>(d0_0 + 2u * r) = static_cast<uint16_t>(wp0.x & 0xFFFFu);
        *reinterpret_cast<threadgroup uint16_t*>(d0_0 + 2u * r + 8u) = static_cast<uint16_t>(wp0.x >> 16);
        *reinterpret_cast<threadgroup uint16_t*>(d0_1 + 2u * r) = static_cast<uint16_t>(wp0.y & 0xFFFFu);
        *reinterpret_cast<threadgroup uint16_t*>(d0_1 + 2u * r + 8u) = static_cast<uint16_t>(wp0.y >> 16);
        *reinterpret_cast<threadgroup uint16_t*>(d1_0 + 2u * r) = static_cast<uint16_t>(wp1.x & 0xFFFFu);
        *reinterpret_cast<threadgroup uint16_t*>(d1_0 + 2u * r + 8u) = static_cast<uint16_t>(wp1.x >> 16);
        *reinterpret_cast<threadgroup uint16_t*>(d1_1 + 2u * r) = static_cast<uint16_t>(wp1.y & 0xFFFFu);
        *reinterpret_cast<threadgroup uint16_t*>(d1_1 + 2u * r + 8u) = static_cast<uint16_t>(wp1.y >> 16);
    }
}

static inline void tm_decode_tile_i8_tg(
    Hix2Ds41TrellisDesc desc,
    device const int8_t* lut_i8,
    uint32_t rt,
    uint32_t kt,
    uint32_t n_kt,
    uint32_t lane,
    threadgroup int8_t* dst,
    uint32_t dst_stride) {
    device const uint32_t* tile_u32 = reinterpret_cast<device const uint32_t*>(desc.trellis_va) +
        (static_cast<uint64_t>(rt) * n_kt + kt) * desc.words_per_tile;
    uint32_t wins[8];
    if (desc.bits == 4u) {
        const uint32_t tw = tile_u32[lane];
        tm_ring3_extract_lane_shfl(tw, 0u, lane, 4u, wins);
    } else {
        tm_ring3_extract_lane(tile_u32, lane, desc.bits, wins);
    }
    const uint32_t r = lane & 3u;
    const uint32_t n0 = 2u * (lane >> 3) + ((lane >> 2) & 1u);
    const uint32_t col32 = kt >> 1;
    const uint32_t sh_lane = (lane < 16u) ? tm_csf_block_shift(desc, rt * 16u + lane, col32) : 0u;
    const uint32_t sh0 = simd_shuffle(sh_lane, static_cast<ushort>(n0));
    const uint32_t sh1 = simd_shuffle(sh_lane, static_cast<ushort>(n0 + 8u));
    threadgroup int8_t* d0 = dst + n0 * dst_stride;
    threadgroup int8_t* d1 = dst + (n0 + 8u) * dst_stride;
    d0[2u * r + 0u] = static_cast<int8_t>(static_cast<int32_t>(lut_i8[wins[0]]) << sh0);
    d0[2u * r + 1u] = static_cast<int8_t>(static_cast<int32_t>(lut_i8[wins[1]]) << sh0);
    d0[2u * r + 8u] = static_cast<int8_t>(static_cast<int32_t>(lut_i8[wins[2]]) << sh0);
    d0[2u * r + 9u] = static_cast<int8_t>(static_cast<int32_t>(lut_i8[wins[3]]) << sh0);
    d1[2u * r + 0u] = static_cast<int8_t>(static_cast<int32_t>(lut_i8[wins[4]]) << sh1);
    d1[2u * r + 1u] = static_cast<int8_t>(static_cast<int32_t>(lut_i8[wins[5]]) << sh1);
    d1[2u * r + 8u] = static_cast<int8_t>(static_cast<int32_t>(lut_i8[wins[6]]) << sh1);
    d1[2u * r + 9u] = static_cast<int8_t>(static_cast<int32_t>(lut_i8[wins[7]]) << sh1);
}

static inline void tm_decode_tile_f16_tg(
    Hix2Ds41TrellisDesc desc,
    device const uint8_t* lut8,
    uint32_t rt,
    uint32_t kt,
    uint32_t n_kt,
    uint32_t lane,
    threadgroup half* dst,
    uint32_t dst_stride) {
    device const uint32_t* tile_u32 = reinterpret_cast<device const uint32_t*>(desc.trellis_va) +
        (static_cast<uint64_t>(rt) * n_kt + kt) * desc.words_per_tile;
    device const uint8_t* sc_p = reinterpret_cast<device const uint8_t*>(desc.scale_meta_va);
    uint32_t wins[8];
    if (desc.bits == 4u) {
        const uint32_t tw = tile_u32[lane];
        tm_ring3_extract_lane_shfl(tw, 0u, lane, 4u, wins);
    } else {
        tm_ring3_extract_lane(tile_u32, lane, desc.bits, wins);
    }
    const uint32_t r = lane & 3u;
    const uint32_t n0 = 2u * (lane >> 3) + ((lane >> 2) & 1u);
    const uint32_t col32 = kt >> 1;
    const uint32_t n_k32 = desc.k_cols >> 5;
    const float sc0 = tm_ue8m0_to_f32(sc_p[static_cast<uint64_t>(rt * 16u + n0) * n_k32 + col32]);
    const float sc1 = tm_ue8m0_to_f32(sc_p[static_cast<uint64_t>(rt * 16u + n0 + 8u) * n_k32 + col32]);
    threadgroup half* d0 = dst + n0 * dst_stride;
    threadgroup half* d1 = dst + (n0 + 8u) * dst_stride;
    *reinterpret_cast<threadgroup half2*>(d0 + 2u * r) = half2(tm_lut_e4m3_f32(lut8, wins[0]) * sc0, tm_lut_e4m3_f32(lut8, wins[1]) * sc0);
    *reinterpret_cast<threadgroup half2*>(d0 + 2u * r + 8u) = half2(tm_lut_e4m3_f32(lut8, wins[2]) * sc0, tm_lut_e4m3_f32(lut8, wins[3]) * sc0);
    *reinterpret_cast<threadgroup half2*>(d1 + 2u * r) = half2(tm_lut_e4m3_f32(lut8, wins[4]) * sc1, tm_lut_e4m3_f32(lut8, wins[5]) * sc1);
    *reinterpret_cast<threadgroup half2*>(d1 + 2u * r + 8u) = half2(tm_lut_e4m3_f32(lut8, wins[6]) * sc1, tm_lut_e4m3_f32(lut8, wins[7]) * sc1);
}

// ---------------------------------------------------------------------------
// 7. Fused TG-SRAM LUT + Metal 4 NAX (BM=16, BN=64, BK=64) for MTP Verify (m=2..8)
// Grid: (ceil(N/64), max_active_u, 1), Block: (128, 1, 1) (4 SIMDgroups)
// ---------------------------------------------------------------------------
kernel void hix2_ds41_trellismx_moe_nax_bm16_bn64(
    constant Hix2Ds41TrellisMoeBucketArgs& a [[buffer(0)]],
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
    const Hix2Ds41TrellisDesc desc = reinterpret_cast<device const Hix2Ds41TrellisDesc*>(a.descs_va)[eid];
    const uint32_t R = desc.r_total;
    const uint32_t K = desc.k_cols;
    if (n0 >= R) return;

    const uint32_t tid = lid.x;
    const uint32_t wave = tid >> 5;
    const uint32_t lane = tid & 31u;
    const uint32_t n_kt = K >> 4;
    const uint32_t n_rt = R >> 4;

    device const uint32_t* sorted_pairs = reinterpret_cast<device const uint32_t*>(a.sorted_pairs_va);
    device const int8_t* x_base = reinterpret_cast<device const int8_t*>(a.x_i8_va);
    device const float* x_scs = reinterpret_cast<device const float*>(a.x_sc_va);
    device const uint8_t* bases = reinterpret_cast<device const uint8_t*>(desc.scale_base_va);
    device uint16_t* out = reinterpret_cast<device uint16_t*>(a.out_va);

    threadgroup uint32_t s_pair[16];
    threadgroup uint64_t s_xrow[16];
    threadgroup float s_xsc[16];
    threadgroup union {
        struct {
            int8_t X[16][64];
            int8_t W[64][64];
        } i8;
        struct {
            half X[16][64];
            half W[64][64];
        } f16;
        int32_t C_i32[16][64];
        float C_f32[16][64];
    } s_mem;

    for (uint32_t base_p = 0u; base_p < cnt; base_p += 16u) {
        const uint32_t c_n = min(16u, cnt - base_p);
        if (tid < c_n) {
            const uint32_t p = sorted_pairs[start + base_p + tid];
            const uint32_t xrow = (a.x_is_pid != 0u || a.x_src_div <= 1u) ? p : (p / a.x_src_div);
            s_pair[tid] = p;
            s_xrow[tid] = static_cast<uint64_t>(xrow) * K;
            s_xsc[tid] = x_scs[xrow];
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        if (desc.rate != HIX2_TRELLIS_RATE_K4) {
            device const int8_t* lut_i8 = tm_lut_e2m1_i8_ptr(a.lut_e2m1_va);
#if HIX2_HAS_NAX_TENSOR_OPS
            constexpr auto mm_desc = matmul2d_descriptor(
                16, 64, 64, false, true, false,
                matmul2d_descriptor::mode::multiply_accumulate);
            matmul2d<mm_desc, execution_simdgroups<4>> op;
            tensor<threadgroup int8_t, dextents<int32_t, 2>, tensor_inline> tA(&s_mem.i8.X[0][0], dextents<int32_t, 2>(64, 16));
            tensor<threadgroup int8_t, dextents<int32_t, 2>, tensor_inline> tB(&s_mem.i8.W[0][0], dextents<int32_t, 2>(64, 64));
            tensor<threadgroup int32_t, dextents<int32_t, 2>, tensor_inline> tC(&s_mem.C_i32[0][0], dextents<int32_t, 2>(64, 16));
            auto cT = op.template get_destination_cooperative_tensor<decltype(tA), decltype(tB), int32_t>();
            #pragma unroll
            for (uint16_t i = 0u; i < cT.get_capacity(); ++i) {
                if (cT.is_valid_element(i)) cT[i] = 0;
            }
#else
            int32_t fallback_c[8] = { 0, 0, 0, 0, 0, 0, 0, 0 };
            for (uint32_t idx = tid; idx < 16u * 64u; idx += 128u) s_mem.C_i32[idx >> 6][idx & 63u] = 0;
            threadgroup_barrier(mem_flags::mem_threadgroup);
#endif
            const uint32_t xr = tid >> 2;
            const uint32_t xc = (tid & 3u) * 16u;
            for (uint32_t kt0 = 0u; kt0 < n_kt; kt0 += 4u) {
                if (xr < 16u) {
                    const uint32_t k_abs = kt0 * 16u + xc;
                    uint4 xv = uint4(0u);
                    if (xr < c_n && k_abs < K) {
                        xv = *reinterpret_cast<device const uint4*>(x_base + s_xrow[xr] + k_abs);
                    }
                    *reinterpret_cast<threadgroup uint4*>(&s_mem.i8.X[xr][xc]) = xv;
                }
                #pragma unroll
                for (uint32_t pass = 0u; pass < 2u; ++pass) {
                    const uint32_t pi = pass * 4u + wave;
                    const uint32_t rt_l = pi >> 1;
                    const uint32_t kt_l = (pi & 1u) * 2u;
                    const uint32_t rt = (n0 >> 4) + rt_l;
                    const uint32_t kt = kt0 + kt_l;
                    threadgroup int8_t* dst0 = &s_mem.i8.W[rt_l * 16u][kt_l * 16u];
                    threadgroup int8_t* dst1 = dst0 + 16u;
                    if (rt < n_rt && (kt + 1u) < n_kt) {
                        tm_decode_tile_pair_i8_tg_sw(desc, lut_i8, rt, kt, n_kt, lane, dst0, dst1, 64u);
                    } else if (rt < n_rt && kt < n_kt) {
                        tm_decode_tile_i8_tg(desc, lut_i8, rt, kt, n_kt, lane, dst0, 64u);
                        for (uint32_t rr = lane; rr < 16u * 16u; rr += 32u) dst1[(rr >> 4) * 64u + (rr & 15u)] = 0;
                    } else {
                        for (uint32_t rr = lane; rr < 16u * 16u; rr += 32u) {
                            const uint32_t off = (rr >> 4) * 64u + (rr & 15u);
                            dst0[off] = 0;
                            dst1[off] = 0;
                        }
                    }
                }
                threadgroup_barrier(mem_flags::mem_threadgroup);
#if HIX2_HAS_NAX_TENSOR_OPS
                op.run(tA, tB, cT);
#else
                for (uint32_t idx = tid, step = 0u; idx < 16u * 64u; idx += 128u, ++step) {
                    const uint32_t mr = idx >> 6;
                    const uint32_t nc = idx & 63u;
                    if (mr < c_n) {
                        int32_t acc = fallback_c[step];
                        threadgroup const uint32_t* xp = reinterpret_cast<threadgroup const uint32_t*>(&s_mem.i8.X[mr][0]);
                        threadgroup const uint32_t* wp = reinterpret_cast<threadgroup const uint32_t*>(&s_mem.i8.W[nc][0]);
                        for (uint32_t k4 = 0u; k4 < 16u; ++k4) acc = hix2_dot_i8x4_s16(wp[k4], xp[k4], acc);
                        fallback_c[step] = acc;
                    }
                }
#endif
                threadgroup_barrier(mem_flags::mem_threadgroup);
            }
#if HIX2_HAS_NAX_TENSOR_OPS
            cT.store(tC);
#else
            for (uint32_t idx = tid, step = 0u; idx < 16u * 64u; idx += 128u, ++step) {
                s_mem.C_i32[idx >> 6][idx & 63u] = fallback_c[step];
            }
#endif
            threadgroup_barrier(mem_flags::mem_threadgroup);

            for (uint32_t idx = tid; idx < c_n * 64u; idx += 128u) {
                const uint32_t mr = idx >> 6;
                const uint32_t nc = idx & 63u;
                const uint32_t gn = n0 + nc;
                if (gn < R) {
                    const float rs = tm_rs_from_base(static_cast<uint32_t>(bases[gn]));
                    const float y = float(s_mem.C_i32[mr][nc]) * s_xsc[mr] * rs;
                    out[static_cast<uint64_t>(s_pair[mr]) * a.out_stride + gn] = hix2_f2h_bits(y);
                }
            }
        } else {
            device const uint8_t* lut8 = reinterpret_cast<device const uint8_t*>(a.lut_e4m3_va);
#if HIX2_HAS_NAX_TENSOR_OPS
            constexpr auto mm_desc = matmul2d_descriptor(
                16, 64, 64, false, true, false,
                matmul2d_descriptor::mode::multiply_accumulate);
            matmul2d<mm_desc, execution_simdgroups<4>> op;
            tensor<threadgroup half, dextents<int32_t, 2>, tensor_inline> tA(&s_mem.f16.X[0][0], dextents<int32_t, 2>(64, 16));
            tensor<threadgroup half, dextents<int32_t, 2>, tensor_inline> tB(&s_mem.f16.W[0][0], dextents<int32_t, 2>(64, 64));
            tensor<threadgroup float, dextents<int32_t, 2>, tensor_inline> tC(&s_mem.C_f32[0][0], dextents<int32_t, 2>(64, 16));
            auto cT = op.get_destination_cooperative_tensor<decltype(tA), decltype(tB), float>();
            #pragma unroll
            for (uint16_t i = 0u; i < cT.get_capacity(); ++i) {
                if (cT.is_valid_element(i)) cT[i] = 0.0f;
            }
#else
            float fallback_c[8] = { 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f };
#endif
            for (uint32_t kt0 = 0u; kt0 < n_kt; kt0 += 4u) {
                for (uint32_t idx = tid; idx < 16u * 64u; idx += 128u) {
                    const uint32_t mr = idx >> 6;
                    const uint32_t kc = idx & 63u;
                    const uint32_t k_abs = kt0 * 16u + kc;
                    s_mem.f16.X[mr][kc] = (mr < c_n && k_abs < K)
                        ? half(x_base[s_xrow[mr] + k_abs]) : half(0.0f);
                }
                #pragma unroll
                for (uint32_t pass = 0u; pass < 4u; ++pass) {
                    const uint32_t ti = pass * 4u + wave;
                    const uint32_t rt_l = ti >> 2;
                    const uint32_t kt_l = ti & 3u;
                    const uint32_t rt = (n0 >> 4) + rt_l;
                    const uint32_t kt = kt0 + kt_l;
                    threadgroup half* dst = &s_mem.f16.W[rt_l * 16u][kt_l * 16u];
                    if (rt < n_rt && kt < n_kt) {
                        tm_decode_tile_f16_tg(desc, lut8, rt, kt, n_kt, lane, dst, 64u);
                    } else {
                        for (uint32_t rr = lane; rr < 16u * 16u; rr += 32u) dst[(rr >> 4) * 64u + (rr & 15u)] = half(0.0f);
                    }
                }
                threadgroup_barrier(mem_flags::mem_threadgroup);
#if HIX2_HAS_NAX_TENSOR_OPS
                op.run(tA, tB, cT);
#else
                for (uint32_t idx = tid, step = 0u; idx < 16u * 64u; idx += 128u, ++step) {
                    const uint32_t mr = idx >> 6;
                    const uint32_t nc = idx & 63u;
                    if (mr < c_n) {
                        float acc = fallback_c[step];
                        threadgroup const uint32_t* xp = reinterpret_cast<threadgroup const uint32_t*>(&s_mem.f16.X[mr][0]);
                        threadgroup const uint32_t* wp = reinterpret_cast<threadgroup const uint32_t*>(&s_mem.f16.W[nc][0]);
                        for (uint32_t k2 = 0u; k2 < 32u; ++k2) acc = hix2_dot2_u32(wp[k2], xp[k2], acc);
                        fallback_c[step] = acc;
                    }
                }
#endif
                threadgroup_barrier(mem_flags::mem_threadgroup);
            }
#if HIX2_HAS_NAX_TENSOR_OPS
            cT.store(tC);
#else
            for (uint32_t idx = tid, step = 0u; idx < 16u * 64u; idx += 128u, ++step) {
                s_mem.C_f32[idx >> 6][idx & 63u] = fallback_c[step];
            }
#endif
            threadgroup_barrier(mem_flags::mem_threadgroup);

            for (uint32_t idx = tid; idx < c_n * 64u; idx += 128u) {
                const uint32_t mr = idx >> 6;
                const uint32_t nc = idx & 63u;
                const uint32_t gn = n0 + nc;
                if (gn < R) {
                    const float y = s_mem.C_f32[mr][nc] * s_xsc[mr];
                    out[static_cast<uint64_t>(s_pair[mr]) * a.out_stride + gn] = hix2_f2h_bits(y);
                }
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
}

// ---------------------------------------------------------------------------
// 7b. Fused TG-SRAM LUT + Metal 4 NAX (BM=16, BN=64, BK=128) for MTP Verify (m=2..8)
// Grid: (ceil(N/64), max_active_u, 1), Block: (256, 1, 1) (8 SIMDgroups)
// ---------------------------------------------------------------------------
kernel void hix2_ds41_trellismx_moe_nax_bm16_bk128(
    constant Hix2Ds41TrellisMoeBucketArgs& a [[buffer(0)]],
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
    const Hix2Ds41TrellisDesc desc = reinterpret_cast<device const Hix2Ds41TrellisDesc*>(a.descs_va)[eid];
    const uint32_t R = desc.r_total;
    const uint32_t K = desc.k_cols;
    if (n0 >= R) return;

    const uint32_t tid = lid.x;
    const uint32_t wave = tid >> 5;
    const uint32_t lane = tid & 31u;
    const uint32_t n_kt = K >> 4;
    const uint32_t n_rt = R >> 4;

    device const uint32_t* sorted_pairs = reinterpret_cast<device const uint32_t*>(a.sorted_pairs_va);
    device const int8_t* x_base = reinterpret_cast<device const int8_t*>(a.x_i8_va);
    device const float* x_scs = reinterpret_cast<device const float*>(a.x_sc_va);
    device const uint8_t* bases = reinterpret_cast<device const uint8_t*>(desc.scale_base_va);
    device uint16_t* out = reinterpret_cast<device uint16_t*>(a.out_va);

    threadgroup uint32_t s_pair[16];
    threadgroup uint64_t s_xrow[16];
    threadgroup float s_xsc[16];
    threadgroup union {
        struct {
            int8_t X[16][128];
            int8_t W[64][128];
        } i8;
        struct {
            half X[16][64];
            half W[64][64];
        } f16;
        int32_t C_i32[16][64];
        float C_f32[16][64];
    } s_mem;

    for (uint32_t base_p = 0u; base_p < cnt; base_p += 16u) {
        const uint32_t c_n = min(16u, cnt - base_p);
        if (tid < c_n) {
            const uint32_t p = sorted_pairs[start + base_p + tid];
            const uint32_t xrow = (a.x_is_pid != 0u || a.x_src_div <= 1u) ? p : (p / a.x_src_div);
            s_pair[tid] = p;
            s_xrow[tid] = static_cast<uint64_t>(xrow) * K;
            s_xsc[tid] = x_scs[xrow];
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        if (desc.rate != HIX2_TRELLIS_RATE_K4 && (K & 127u) == 0u) {
            device const int8_t* lut_i8 = tm_lut_e2m1_i8_ptr(a.lut_e2m1_va);
#if HIX2_HAS_NAX_TENSOR_OPS
            constexpr auto mm_desc = matmul2d_descriptor(
                16, 64, 128, false, true, false,
                matmul2d_descriptor::mode::multiply_accumulate);
            matmul2d<mm_desc, execution_simdgroups<8>> op;
            tensor<threadgroup int8_t, dextents<int32_t, 2>, tensor_inline> tA(&s_mem.i8.X[0][0], dextents<int32_t, 2>(128, 16));
            tensor<threadgroup int8_t, dextents<int32_t, 2>, tensor_inline> tB(&s_mem.i8.W[0][0], dextents<int32_t, 2>(128, 64));
            tensor<threadgroup int32_t, dextents<int32_t, 2>, tensor_inline> tC(&s_mem.C_i32[0][0], dextents<int32_t, 2>(64, 16));
            auto cT = op.template get_destination_cooperative_tensor<decltype(tA), decltype(tB), int32_t>();
            #pragma unroll
            for (uint16_t i = 0u; i < cT.get_capacity(); ++i) {
                if (cT.is_valid_element(i)) cT[i] = 0;
            }
#else
            int32_t fallback_c[4] = { 0, 0, 0, 0 };
#endif
            const uint32_t xr = tid >> 3;
            const uint32_t xc = (tid & 7u) * 16u;
            for (uint32_t kt0 = 0u; kt0 < n_kt; kt0 += 8u) {
                if (xr < 16u) {
                    const uint32_t k_abs = kt0 * 16u + xc;
                    uint4 xv = uint4(0u);
                    if (xr < c_n && k_abs < K) {
                        xv = *reinterpret_cast<device const uint4*>(x_base + s_xrow[xr] + k_abs);
                    }
                    *reinterpret_cast<threadgroup uint4*>(&s_mem.i8.X[xr][xc]) = xv;
                }
                #pragma unroll
                for (uint32_t pass = 0u; pass < 2u; ++pass) {
                    const uint32_t pi = pass * 8u + wave;
                    const uint32_t rt_l = pi >> 2;
                    const uint32_t kt_l = (pi & 3u) * 2u;
                    const uint32_t rt = (n0 >> 4) + rt_l;
                    const uint32_t kt = kt0 + kt_l;
                    threadgroup int8_t* dst0 = &s_mem.i8.W[rt_l * 16u][kt_l * 16u];
                    threadgroup int8_t* dst1 = dst0 + 16u;
                    if (rt < n_rt && (kt + 1u) < n_kt) {
                        tm_decode_tile_pair_i8_tg_sw(desc, lut_i8, rt, kt, n_kt, lane, dst0, dst1, 128u);
                    } else if (rt < n_rt && kt < n_kt) {
                        tm_decode_tile_i8_tg(desc, lut_i8, rt, kt, n_kt, lane, dst0, 128u);
                        for (uint32_t rr = lane; rr < 16u * 16u; rr += 32u) dst1[(rr >> 4) * 128u + (rr & 15u)] = 0;
                    } else {
                        for (uint32_t rr = lane; rr < 16u * 16u; rr += 32u) {
                            const uint32_t off = (rr >> 4) * 128u + (rr & 15u);
                            dst0[off] = 0;
                            dst1[off] = 0;
                        }
                    }
                }
                threadgroup_barrier(mem_flags::mem_threadgroup);
#if HIX2_HAS_NAX_TENSOR_OPS
                op.run(tA, tB, cT);
#else
                for (uint32_t idx = tid, step = 0u; idx < 16u * 64u; idx += 256u, ++step) {
                    const uint32_t mr = idx >> 6;
                    const uint32_t nc = idx & 63u;
                    if (mr < c_n) {
                        int32_t acc = fallback_c[step];
                        threadgroup const uint32_t* xp = reinterpret_cast<threadgroup const uint32_t*>(&s_mem.i8.X[mr][0]);
                        threadgroup const uint32_t* wp = reinterpret_cast<threadgroup const uint32_t*>(&s_mem.i8.W[nc][0]);
                        for (uint32_t k4 = 0u; k4 < 32u; ++k4) acc = hix2_dot_i8x4_s16(wp[k4], xp[k4], acc);
                        fallback_c[step] = acc;
                    }
                }
#endif
                threadgroup_barrier(mem_flags::mem_threadgroup);
            }
#if HIX2_HAS_NAX_TENSOR_OPS
            cT.store(tC);
#else
            for (uint32_t idx = tid, step = 0u; idx < 16u * 64u; idx += 256u, ++step) {
                s_mem.C_i32[idx >> 6][idx & 63u] = fallback_c[step];
            }
#endif
            threadgroup_barrier(mem_flags::mem_threadgroup);

            for (uint32_t idx = tid; idx < c_n * 64u; idx += 256u) {
                const uint32_t mr = idx >> 6;
                const uint32_t nc = idx & 63u;
                const uint32_t gn = n0 + nc;
                if (gn < R) {
                    const float rs = tm_rs_from_base(static_cast<uint32_t>(bases[gn]));
                    const float y = float(s_mem.C_i32[mr][nc]) * s_xsc[mr] * rs;
                    out[static_cast<uint64_t>(s_pair[mr]) * a.out_stride + gn] = hix2_f2h_bits(y);
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        } else {
            device const uint8_t* lut8 = reinterpret_cast<device const uint8_t*>(a.lut_e4m3_va);
#if HIX2_HAS_NAX_TENSOR_OPS
            constexpr auto mm_desc = matmul2d_descriptor(
                16, 64, 64, false, true, false,
                matmul2d_descriptor::mode::multiply_accumulate);
            matmul2d<mm_desc, execution_simdgroups<8>> op;
            tensor<threadgroup half, dextents<int32_t, 2>, tensor_inline> tA(&s_mem.f16.X[0][0], dextents<int32_t, 2>(64, 16));
            tensor<threadgroup half, dextents<int32_t, 2>, tensor_inline> tB(&s_mem.f16.W[0][0], dextents<int32_t, 2>(64, 64));
            tensor<threadgroup float, dextents<int32_t, 2>, tensor_inline> tC(&s_mem.C_f32[0][0], dextents<int32_t, 2>(64, 16));
            auto cT = op.get_destination_cooperative_tensor<decltype(tA), decltype(tB), float>();
            #pragma unroll
            for (uint16_t i = 0u; i < cT.get_capacity(); ++i) {
                if (cT.is_valid_element(i)) cT[i] = 0.0f;
            }
#else
            float fallback_c[4] = { 0.0f, 0.0f, 0.0f, 0.0f };
#endif
            for (uint32_t kt0 = 0u; kt0 < n_kt; kt0 += 4u) {
                for (uint32_t idx = tid; idx < 16u * 64u; idx += 256u) {
                    const uint32_t mr = idx >> 6;
                    const uint32_t kc = idx & 63u;
                    const uint32_t k_abs = kt0 * 16u + kc;
                    s_mem.f16.X[mr][kc] = (mr < c_n && k_abs < K)
                        ? half(x_base[s_xrow[mr] + k_abs]) : half(0.0f);
                }
                #pragma unroll
                for (uint32_t pass = 0u; pass < 2u; ++pass) {
                    const uint32_t ti = pass * 8u + wave;
                    const uint32_t rt_l = ti >> 2;
                    const uint32_t kt_l = ti & 3u;
                    const uint32_t rt = (n0 >> 4) + rt_l;
                    const uint32_t kt = kt0 + kt_l;
                    threadgroup half* dst = &s_mem.f16.W[rt_l * 16u][kt_l * 16u];
                    if (rt < n_rt && kt < n_kt) {
                        tm_decode_tile_f16_tg(desc, lut8, rt, kt, n_kt, lane, dst, 64u);
                    } else {
                        for (uint32_t rr = lane; rr < 16u * 16u; rr += 32u) dst[(rr >> 4) * 64u + (rr & 15u)] = half(0.0f);
                    }
                }
                threadgroup_barrier(mem_flags::mem_threadgroup);
#if HIX2_HAS_NAX_TENSOR_OPS
                op.run(tA, tB, cT);
#else
                for (uint32_t idx = tid, step = 0u; idx < 16u * 64u; idx += 256u, ++step) {
                    const uint32_t mr = idx >> 6;
                    const uint32_t nc = idx & 63u;
                    if (mr < c_n) {
                        float acc = fallback_c[step];
                        threadgroup const uint32_t* xp = reinterpret_cast<threadgroup const uint32_t*>(&s_mem.f16.X[mr][0]);
                        threadgroup const uint32_t* wp = reinterpret_cast<threadgroup const uint32_t*>(&s_mem.f16.W[nc][0]);
                        for (uint32_t k2 = 0u; k2 < 32u; ++k2) acc = hix2_dot2_u32(wp[k2], xp[k2], acc);
                        fallback_c[step] = acc;
                    }
                }
#endif
                threadgroup_barrier(mem_flags::mem_threadgroup);
            }
#if HIX2_HAS_NAX_TENSOR_OPS
            cT.store(tC);
#else
            for (uint32_t idx = tid, step = 0u; idx < 16u * 64u; idx += 256u, ++step) {
                s_mem.C_f32[idx >> 6][idx & 63u] = fallback_c[step];
            }
#endif
            threadgroup_barrier(mem_flags::mem_threadgroup);

            for (uint32_t idx = tid; idx < c_n * 64u; idx += 256u) {
                const uint32_t mr = idx >> 6;
                const uint32_t nc = idx & 63u;
                const uint32_t gn = n0 + nc;
                if (gn < R) {
                    const float y = s_mem.C_f32[mr][nc] * s_xsc[mr];
                    out[static_cast<uint64_t>(s_pair[mr]) * a.out_stride + gn] = hix2_f2h_bits(y);
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
    }
}

// ---------------------------------------------------------------------------
// 8. Fused TG-SRAM LUT + Metal 4 NAX Prefill (BM=64, BN=128, BK=64)
// Grid: (ceil(N/128), max_active_u, 1), Block: (256, 1, 1) (8 SIMDgroups)
// ---------------------------------------------------------------------------
kernel void hix2_ds41_trellismx_moe_nax_bm64_bn128(
    constant Hix2Ds41TrellisMoeBucketArgs& a [[buffer(0)]],
    uint3 gid [[threadgroup_position_in_grid]],
    uint3 lid [[thread_position_in_threadgroup]]) {
    const uint32_t n0 = gid.x * 128u;
    const uint32_t u = gid.y;
    if (u >= a.max_active_u) return;

    device const uint32_t* act_offs = reinterpret_cast<device const uint32_t*>(a.active_offs_va);
    const uint32_t start = act_offs[u * 2u + 0u];
    const uint32_t cnt = act_offs[u * 2u + 1u];
    if (cnt == 0u) return;

    const uint32_t eid = reinterpret_cast<device const uint32_t*>(a.active_eids_va)[u] % a.expert_mod;
    const Hix2Ds41TrellisDesc desc = reinterpret_cast<device const Hix2Ds41TrellisDesc*>(a.descs_va)[eid];
    const uint32_t R = desc.r_total;
    const uint32_t K = desc.k_cols;
    if (n0 >= R) return;

    const uint32_t tid = lid.x;
    const uint32_t wave = tid >> 5;
    const uint32_t lane = tid & 31u;
    const uint32_t n_kt = K >> 4;
    const uint32_t n_rt = R >> 4;

    device const uint32_t* sorted_pairs = reinterpret_cast<device const uint32_t*>(a.sorted_pairs_va);
    device const int8_t* x_base = reinterpret_cast<device const int8_t*>(a.x_i8_va);
    device const float* x_scs = reinterpret_cast<device const float*>(a.x_sc_va);
    device const uint8_t* bases = reinterpret_cast<device const uint8_t*>(desc.scale_base_va);
    device uint16_t* out = reinterpret_cast<device uint16_t*>(a.out_va);

    threadgroup uint32_t s_pair[64];
    threadgroup uint64_t s_xrow[64];
    threadgroup float s_xsc[64];
    threadgroup union {
        struct {
            int8_t X[64][64];
            int8_t W0[64][64];
            int8_t W1[64][64];
        } i8;
        struct {
            half X[64][64];
            half W[64][64];
        } f16;
        int32_t C_i32[64][64];
        float C_f32[64][64];
    } s_mem;

    for (uint32_t base_p = 0u; base_p < cnt; base_p += 64u) {
        const uint32_t c_n = min(64u, cnt - base_p);
        if (tid < c_n) {
            const uint32_t p = sorted_pairs[start + base_p + tid];
            const uint32_t xrow = (a.x_is_pid != 0u || a.x_src_div <= 1u) ? p : (p / a.x_src_div);
            s_pair[tid] = p;
            s_xrow[tid] = static_cast<uint64_t>(xrow) * K;
            s_xsc[tid] = x_scs[xrow];
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        if (desc.rate != HIX2_TRELLIS_RATE_K4) {
            device const int8_t* lut_i8 = tm_lut_e2m1_i8_ptr(a.lut_e2m1_va);
#if HIX2_HAS_NAX_TENSOR_OPS
            constexpr auto mm_desc = matmul2d_descriptor(
                64, 64, 64, false, true, false,
                matmul2d_descriptor::mode::multiply_accumulate);
            matmul2d<mm_desc, execution_simdgroups<8>> op;
            tensor<threadgroup int8_t, dextents<int32_t, 2>, tensor_inline> tA(&s_mem.i8.X[0][0], dextents<int32_t, 2>(64, 64));
            tensor<threadgroup int8_t, dextents<int32_t, 2>, tensor_inline> tB0(&s_mem.i8.W0[0][0], dextents<int32_t, 2>(64, 64));
            tensor<threadgroup int8_t, dextents<int32_t, 2>, tensor_inline> tB1(&s_mem.i8.W1[0][0], dextents<int32_t, 2>(64, 64));
            tensor<threadgroup int32_t, dextents<int32_t, 2>, tensor_inline> tC(&s_mem.C_i32[0][0], dextents<int32_t, 2>(64, 64));
            auto cT0 = op.get_destination_cooperative_tensor<decltype(tA), decltype(tB0), int32_t>();
            auto cT1 = op.get_destination_cooperative_tensor<decltype(tA), decltype(tB1), int32_t>();
            #pragma unroll
            for (uint16_t i = 0u; i < cT0.get_capacity(); ++i) {
                if (cT0.is_valid_element(i)) cT0[i] = 0;
            }
            #pragma unroll
            for (uint16_t i = 0u; i < cT1.get_capacity(); ++i) {
                if (cT1.is_valid_element(i)) cT1[i] = 0;
            }
#else
            int32_t fb0[16];
            int32_t fb1[16];
            #pragma unroll
            for (int i = 0; i < 16; ++i) { fb0[i] = 0; fb1[i] = 0; }
#endif
            const uint32_t xr = tid >> 2;
            const uint32_t xc = (tid & 3u) * 16u;
            for (uint32_t kt0 = 0u; kt0 < n_kt; kt0 += 4u) {
                const uint32_t k_abs = kt0 * 16u + xc;
                uint4 xv = uint4(0u);
                if (xr < c_n && k_abs < K) {
                    xv = *reinterpret_cast<device const uint4*>(x_base + s_xrow[xr] + k_abs);
                }
                *reinterpret_cast<threadgroup uint4*>(&s_mem.i8.X[xr][xc]) = xv;

                #pragma unroll
                for (uint32_t pass = 0u; pass < 2u; ++pass) {
                    const uint32_t pi = pass * 8u + wave;
                    const uint32_t rt_l = pi >> 1;
                    const uint32_t kt_l = (pi & 1u) * 2u;
                    const uint32_t rt = (n0 >> 4) + rt_l;
                    const uint32_t kt = kt0 + kt_l;
                    threadgroup int8_t* dst0 = (rt_l < 4u)
                        ? &s_mem.i8.W0[rt_l * 16u][kt_l * 16u]
                        : &s_mem.i8.W1[(rt_l - 4u) * 16u][kt_l * 16u];
                    threadgroup int8_t* dst1 = dst0 + 16u;
                    if (rt < n_rt && (kt + 1u) < n_kt) {
                        tm_decode_tile_pair_i8_tg_sw(desc, lut_i8, rt, kt, n_kt, lane, dst0, dst1, 64u);
                    } else if (rt < n_rt && kt < n_kt) {
                        tm_decode_tile_i8_tg(desc, lut_i8, rt, kt, n_kt, lane, dst0, 64u);
                        for (uint32_t rr = lane; rr < 16u * 16u; rr += 32u) dst1[(rr >> 4) * 64u + (rr & 15u)] = 0;
                    } else {
                        for (uint32_t rr = lane; rr < 16u * 16u; rr += 32u) {
                            const uint32_t off = (rr >> 4) * 64u + (rr & 15u);
                            dst0[off] = 0;
                            dst1[off] = 0;
                        }
                    }
                }
                threadgroup_barrier(mem_flags::mem_threadgroup);
#if HIX2_HAS_NAX_TENSOR_OPS
                op.run(tA, tB0, cT0);
                op.run(tA, tB1, cT1);
#else
                for (uint32_t idx = tid, step = 0u; idx < 64u * 64u; idx += 256u, ++step) {
                    const uint32_t mr = idx >> 6;
                    const uint32_t nc = idx & 63u;
                    if (mr < c_n) {
                        threadgroup const uint32_t* xp = reinterpret_cast<threadgroup const uint32_t*>(&s_mem.i8.X[mr][0]);
                        threadgroup const uint32_t* w0p = reinterpret_cast<threadgroup const uint32_t*>(&s_mem.i8.W0[nc][0]);
                        threadgroup const uint32_t* w1p = reinterpret_cast<threadgroup const uint32_t*>(&s_mem.i8.W1[nc][0]);
                        int32_t a0 = fb0[step], a1 = fb1[step];
                        for (uint32_t k4 = 0u; k4 < 16u; ++k4) {
                            const uint32_t xv_k = xp[k4];
                            a0 = hix2_dot_i8x4_s16(w0p[k4], xv_k, a0);
                            a1 = hix2_dot_i8x4_s16(w1p[k4], xv_k, a1);
                        }
                        fb0[step] = a0;
                        fb1[step] = a1;
                    }
                }
#endif
                threadgroup_barrier(mem_flags::mem_threadgroup);
            }

#if HIX2_HAS_NAX_TENSOR_OPS
            cT0.store(tC);
#else
            for (uint32_t idx = tid, step = 0u; idx < 64u * 64u; idx += 256u, ++step) s_mem.C_i32[idx >> 6][idx & 63u] = fb0[step];
#endif
            threadgroup_barrier(mem_flags::mem_threadgroup);
            for (uint32_t idx = tid; idx < c_n * 64u; idx += 256u) {
                const uint32_t mr = idx >> 6;
                const uint32_t nc = idx & 63u;
                const uint32_t gn = n0 + nc;
                if (gn < R) {
                    const float rs = tm_rs_from_base(static_cast<uint32_t>(bases[gn]));
                    const float y = float(s_mem.C_i32[mr][nc]) * s_xsc[mr] * rs;
                    out[static_cast<uint64_t>(s_pair[mr]) * a.out_stride + gn] = hix2_f2h_bits(y);
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);

            if (n0 + 64u < R) {
#if HIX2_HAS_NAX_TENSOR_OPS
                cT1.store(tC);
#else
                for (uint32_t idx = tid, step = 0u; idx < 64u * 64u; idx += 256u, ++step) s_mem.C_i32[idx >> 6][idx & 63u] = fb1[step];
#endif
                threadgroup_barrier(mem_flags::mem_threadgroup);
                for (uint32_t idx = tid; idx < c_n * 64u; idx += 256u) {
                    const uint32_t mr = idx >> 6;
                    const uint32_t nc = idx & 63u;
                    const uint32_t gn = n0 + 64u + nc;
                    if (gn < R) {
                        const float rs = tm_rs_from_base(static_cast<uint32_t>(bases[gn]));
                        const float y = float(s_mem.C_i32[mr][nc]) * s_xsc[mr] * rs;
                        out[static_cast<uint64_t>(s_pair[mr]) * a.out_stride + gn] = hix2_f2h_bits(y);
                    }
                }
                threadgroup_barrier(mem_flags::mem_threadgroup);
            }
        } else {
            device const uint8_t* lut8 = reinterpret_cast<device const uint8_t*>(a.lut_e4m3_va);
            for (uint32_t half_n = 0u; half_n < 2u; ++half_n) {
                const uint32_t hn0 = n0 + half_n * 64u;
                if (hn0 >= R) break;
#if HIX2_HAS_NAX_TENSOR_OPS
                constexpr auto mm_desc = matmul2d_descriptor(
                    64, 64, 64, false, true, false,
                    matmul2d_descriptor::mode::multiply_accumulate);
                matmul2d<mm_desc, execution_simdgroups<8>> op;
                tensor<threadgroup half, dextents<int32_t, 2>, tensor_inline> tA(&s_mem.f16.X[0][0], dextents<int32_t, 2>(64, 64));
                tensor<threadgroup half, dextents<int32_t, 2>, tensor_inline> tB(&s_mem.f16.W[0][0], dextents<int32_t, 2>(64, 64));
                tensor<threadgroup float, dextents<int32_t, 2>, tensor_inline> tC(&s_mem.C_f32[0][0], dextents<int32_t, 2>(64, 64));
                auto cT = op.get_destination_cooperative_tensor<decltype(tA), decltype(tB), float>();
                #pragma unroll
                for (uint16_t i = 0u; i < cT.get_capacity(); ++i) {
                    if (cT.is_valid_element(i)) cT[i] = 0.0f;
                }
#else
                float fb[16];
                #pragma unroll
                for (int i = 0; i < 16; ++i) fb[i] = 0.0f;
#endif
                for (uint32_t kt0 = 0u; kt0 < n_kt; kt0 += 4u) {
                    for (uint32_t idx = tid; idx < 64u * 64u; idx += 256u) {
                        const uint32_t mr = idx >> 6;
                        const uint32_t kc = idx & 63u;
                        const uint32_t k_abs = kt0 * 16u + kc;
                        s_mem.f16.X[mr][kc] = (mr < c_n && k_abs < K)
                            ? half(x_base[s_xrow[mr] + k_abs]) : half(0.0f);
                    }
                    #pragma unroll
                    for (uint32_t pass = 0u; pass < 2u; ++pass) {
                        const uint32_t ti = pass * 8u + wave;
                        const uint32_t rt_l = ti >> 2;
                        const uint32_t kt_l = ti & 3u;
                        const uint32_t rt = (hn0 >> 4) + rt_l;
                        const uint32_t kt = kt0 + kt_l;
                        threadgroup half* dst = &s_mem.f16.W[rt_l * 16u][kt_l * 16u];
                        if (rt < n_rt && kt < n_kt) {
                            tm_decode_tile_f16_tg(desc, lut8, rt, kt, n_kt, lane, dst, 64u);
                        } else {
                            for (uint32_t rr = lane; rr < 16u * 16u; rr += 32u) dst[(rr >> 4) * 64u + (rr & 15u)] = half(0.0f);
                        }
                    }
                    threadgroup_barrier(mem_flags::mem_threadgroup);
#if HIX2_HAS_NAX_TENSOR_OPS
                    op.run(tA, tB, cT);
#else
                    for (uint32_t idx = tid, step = 0u; idx < 64u * 64u; idx += 256u, ++step) {
                        const uint32_t mr = idx >> 6;
                        const uint32_t nc = idx & 63u;
                        if (mr < c_n) {
                            float acc = fb[step];
                            threadgroup const uint32_t* xp = reinterpret_cast<threadgroup const uint32_t*>(&s_mem.f16.X[mr][0]);
                            threadgroup const uint32_t* wp = reinterpret_cast<threadgroup const uint32_t*>(&s_mem.f16.W[nc][0]);
                            for (uint32_t k2 = 0u; k2 < 32u; ++k2) acc = hix2_dot2_u32(wp[k2], xp[k2], acc);
                            fb[step] = acc;
                        }
                    }
#endif
                    threadgroup_barrier(mem_flags::mem_threadgroup);
                }
#if HIX2_HAS_NAX_TENSOR_OPS
                cT.store(tC);
#else
                for (uint32_t idx = tid, step = 0u; idx < 64u * 64u; idx += 256u, ++step) s_mem.C_f32[idx >> 6][idx & 63u] = fb[step];
#endif
                threadgroup_barrier(mem_flags::mem_threadgroup);
                for (uint32_t idx = tid; idx < c_n * 64u; idx += 256u) {
                    const uint32_t mr = idx >> 6;
                    const uint32_t nc = idx & 63u;
                    const uint32_t gn = hn0 + nc;
                    if (gn < R) {
                        const float y = s_mem.C_f32[mr][nc] * s_xsc[mr];
                        out[static_cast<uint64_t>(s_pair[mr]) * a.out_stride + gn] = hix2_f2h_bits(y);
                    }
                }
                threadgroup_barrier(mem_flags::mem_threadgroup);
            }
        }
    }
}

// ---------------------------------------------------------------------------
// 9. Fused TG-SRAM LUT + Metal 4 NAX Prefill (BM=64, BN=64, BK=128)
// Grid: (ceil(N/64), max_active_u, 1), Block: (256, 1, 1) (8 SIMDgroups)
// ---------------------------------------------------------------------------
template <uint32_t kBm, typename SmemT>
static inline void tm_moe_nax_bm_bk128_i8_body(
    device const int8_t* x_base,
    device const uint8_t* bases,
    device uint16_t* out,
    Hix2Ds41TrellisDesc desc,
    device const int8_t* lut_i8,
    uint32_t out_stride,
    uint32_t c_n,
    uint32_t n0,
    uint32_t tid,
    threadgroup uint32_t* s_pair,
    threadgroup uint64_t* s_xrow,
    threadgroup float* s_xsc,
    threadgroup SmemT& s_mem) {
    const uint32_t R = desc.r_total;
    const uint32_t K = desc.k_cols;
    const uint32_t wave = tid >> 5;
    const uint32_t lane = tid & 31u;
    const uint32_t n_kt = K >> 4;
    const uint32_t n_rt = R >> 4;
    constexpr uint32_t kXPasses = (kBm + 31u) >> 5;

#if HIX2_HAS_NAX_TENSOR_OPS
    constexpr auto mm_desc = matmul2d_descriptor(
        kBm, 64, 128, false, true, false,
        matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<mm_desc, execution_simdgroups<8>> op;
    tensor<threadgroup int8_t, dextents<int32_t, 2>, tensor_inline> tA(&s_mem.i8.X[0][0], dextents<int32_t, 2>(128, kBm));
    tensor<threadgroup int8_t, dextents<int32_t, 2>, tensor_inline> tB(&s_mem.i8.W[0][0], dextents<int32_t, 2>(128, 64));
    tensor<threadgroup int32_t, dextents<int32_t, 2>, tensor_inline> tC(&s_mem.C_i32[0][0], dextents<int32_t, 2>(64, kBm));
    auto cT = op.template get_destination_cooperative_tensor<decltype(tA), decltype(tB), int32_t>();
    #pragma unroll
    for (uint16_t i = 0u; i < cT.get_capacity(); ++i) {
        if (cT.is_valid_element(i)) cT[i] = 0;
    }
#else
    constexpr uint32_t kFbSteps = (kBm * 64u) >> 8;
    int32_t fb[kFbSteps];
    #pragma unroll
    for (uint32_t i = 0u; i < kFbSteps; ++i) fb[i] = 0;
#endif
    const uint32_t xr = tid >> 3;
    const uint32_t xc = (tid & 7u) * 16u;
    for (uint32_t kt0 = 0u; kt0 < n_kt; kt0 += 8u) {
        const uint32_t k_abs = kt0 * 16u + xc;
        #pragma unroll
        for (uint32_t xp = 0u; xp < kXPasses; ++xp) {
            const uint32_t mr = xp * 32u + xr;
            if (mr < kBm) {
                uint4 xv = uint4(0u);
                if (mr < c_n && k_abs < K) {
                    xv = *reinterpret_cast<device const uint4*>(x_base + s_xrow[mr] + k_abs);
                }
                *reinterpret_cast<threadgroup uint4*>(&s_mem.i8.X[mr][xc]) = xv;
            }
        }
        #pragma unroll
        for (uint32_t pass = 0u; pass < 2u; ++pass) {
            const uint32_t pi = pass * 8u + wave;
            const uint32_t rt_l = pi >> 2;
            const uint32_t kt_l = (pi & 3u) * 2u;
            const uint32_t rt = (n0 >> 4) + rt_l;
            const uint32_t kt = kt0 + kt_l;
            threadgroup int8_t* dst0 = &s_mem.i8.W[rt_l * 16u][kt_l * 16u];
            threadgroup int8_t* dst1 = dst0 + 16u;
            if (rt < n_rt && (kt + 1u) < n_kt) {
                tm_decode_tile_pair_i8_tg_sw(desc, lut_i8, rt, kt, n_kt, lane, dst0, dst1, 128u);
            } else if (rt < n_rt && kt < n_kt) {
                tm_decode_tile_i8_tg(desc, lut_i8, rt, kt, n_kt, lane, dst0, 128u);
                for (uint32_t rr = lane; rr < 16u * 16u; rr += 32u) dst1[(rr >> 4) * 128u + (rr & 15u)] = 0;
            } else {
                for (uint32_t rr = lane; rr < 16u * 16u; rr += 32u) {
                    const uint32_t off = (rr >> 4) * 128u + (rr & 15u);
                    dst0[off] = 0;
                    dst1[off] = 0;
                }
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
#if HIX2_HAS_NAX_TENSOR_OPS
        op.run(tA, tB, cT);
#else
        for (uint32_t idx = tid, step = 0u; idx < kBm * 64u; idx += 256u, ++step) {
            const uint32_t mr = idx >> 6;
            const uint32_t nc = idx & 63u;
            if (mr < c_n) {
                int32_t acc = fb[step];
                threadgroup const uint32_t* xp = reinterpret_cast<threadgroup const uint32_t*>(&s_mem.i8.X[mr][0]);
                threadgroup const uint32_t* wp = reinterpret_cast<threadgroup const uint32_t*>(&s_mem.i8.W[nc][0]);
                for (uint32_t k4 = 0u; k4 < 32u; ++k4) acc = hix2_dot_i8x4_s16(wp[k4], xp[k4], acc);
                fb[step] = acc;
            }
        }
#endif
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
#if HIX2_HAS_NAX_TENSOR_OPS
    cT.store(tC);
#else
    for (uint32_t idx = tid, step = 0u; idx < kBm * 64u; idx += 256u, ++step) s_mem.C_i32[idx >> 6][idx & 63u] = fb[step];
#endif
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (uint32_t idx = tid; idx < c_n * 64u; idx += 256u) {
        const uint32_t mr = idx >> 6;
        const uint32_t nc = idx & 63u;
        const uint32_t gn = n0 + nc;
        if (gn < R) {
            const float rs = tm_rs_from_base(static_cast<uint32_t>(bases[gn]));
            const float y = float(s_mem.C_i32[mr][nc]) * s_xsc[mr] * rs;
            out[static_cast<uint64_t>(s_pair[mr]) * out_stride + gn] = hix2_f2h_bits(y);
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
}

template <typename SmemT>
static inline void tm_moe_nax_bm64_bk128_chunk(
    uint64_t x_i8_va,
    uint64_t x_sc_va,
    Hix2Ds41TrellisDesc desc,
    uint64_t lut_e2m1_va,
    uint64_t lut_e4m3_va,
    uint64_t sorted_pairs_va,
    uint64_t out_va,
    uint32_t out_stride,
    uint32_t x_src_div,
    uint32_t x_is_pid,
    uint32_t start,
    uint32_t base_p,
    uint32_t c_n,
    uint32_t n0,
    uint32_t tid,
    threadgroup uint32_t* s_pair,
    threadgroup uint64_t* s_xrow,
    threadgroup float* s_xsc,
    threadgroup SmemT& s_mem) {
    const uint32_t R = desc.r_total;
    const uint32_t K = desc.k_cols;
    const uint32_t wave = tid >> 5;
    const uint32_t lane = tid & 31u;
    const uint32_t n_kt = K >> 4;
    const uint32_t n_rt = R >> 4;

    device const uint32_t* sorted_pairs = reinterpret_cast<device const uint32_t*>(sorted_pairs_va);
    device const int8_t* x_base = reinterpret_cast<device const int8_t*>(x_i8_va);
    device const float* x_scs = reinterpret_cast<device const float*>(x_sc_va);
    device const uint8_t* bases = reinterpret_cast<device const uint8_t*>(desc.scale_base_va);
    device uint16_t* out = reinterpret_cast<device uint16_t*>(out_va);

    if (tid < c_n) {
        const uint32_t p = sorted_pairs[start + base_p + tid];
        const uint32_t xrow = (x_is_pid != 0u || x_src_div <= 1u) ? p : (p / x_src_div);
        s_pair[tid] = p;
        s_xrow[tid] = static_cast<uint64_t>(xrow) * K;
        s_xsc[tid] = x_scs[xrow];
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (desc.rate != HIX2_TRELLIS_RATE_K4 && (K & 127u) == 0u) {
        device const int8_t* lut_i8 = tm_lut_e2m1_i8_ptr(lut_e2m1_va);
        if (c_n <= 16u) {
            tm_moe_nax_bm_bk128_i8_body<16u>(
                x_base, bases, out, desc, lut_i8, out_stride, c_n, n0, tid,
                s_pair, s_xrow, s_xsc, s_mem);
        } else if (c_n <= 32u) {
            tm_moe_nax_bm_bk128_i8_body<32u>(
                x_base, bases, out, desc, lut_i8, out_stride, c_n, n0, tid,
                s_pair, s_xrow, s_xsc, s_mem);
        } else {
            tm_moe_nax_bm_bk128_i8_body<64u>(
                x_base, bases, out, desc, lut_i8, out_stride, c_n, n0, tid,
                s_pair, s_xrow, s_xsc, s_mem);
        }
    } else if (desc.rate == HIX2_TRELLIS_RATE_K4) {
        device const uint8_t* lut8 = reinterpret_cast<device const uint8_t*>(lut_e4m3_va);
#if HIX2_HAS_NAX_TENSOR_OPS
        constexpr auto mm_desc = matmul2d_descriptor(
            64, 64, 64, false, true, false,
            matmul2d_descriptor::mode::multiply_accumulate);
        matmul2d<mm_desc, execution_simdgroups<8>> op;
        tensor<threadgroup half, dextents<int32_t, 2>, tensor_inline> tA(&s_mem.f16.X[0][0], dextents<int32_t, 2>(64, 64));
        tensor<threadgroup half, dextents<int32_t, 2>, tensor_inline> tB(&s_mem.f16.W[0][0], dextents<int32_t, 2>(64, 64));
        tensor<threadgroup float, dextents<int32_t, 2>, tensor_inline> tC(&s_mem.C_f32[0][0], dextents<int32_t, 2>(64, 64));
        auto cT = op.get_destination_cooperative_tensor<decltype(tA), decltype(tB), float>();
        #pragma unroll
        for (uint16_t i = 0u; i < cT.get_capacity(); ++i) {
            if (cT.is_valid_element(i)) cT[i] = 0.0f;
        }
#else
        float fb[16];
        #pragma unroll
        for (int i = 0; i < 16; ++i) fb[i] = 0.0f;
#endif
        for (uint32_t kt0 = 0u; kt0 < n_kt; kt0 += 4u) {
            for (uint32_t idx = tid; idx < 64u * 64u; idx += 256u) {
                const uint32_t mr = idx >> 6;
                const uint32_t kc = idx & 63u;
                const uint32_t k_abs = kt0 * 16u + kc;
                s_mem.f16.X[mr][kc] = (mr < c_n && k_abs < K)
                    ? half(x_base[s_xrow[mr] + k_abs]) : half(0.0f);
            }
            #pragma unroll
            for (uint32_t pass = 0u; pass < 2u; ++pass) {
                const uint32_t ti = pass * 8u + wave;
                const uint32_t rt_l = ti >> 2;
                const uint32_t kt_l = ti & 3u;
                const uint32_t rt = (n0 >> 4) + rt_l;
                const uint32_t kt = kt0 + kt_l;
                threadgroup half* dst = &s_mem.f16.W[rt_l * 16u][kt_l * 16u];
                if (rt < n_rt && kt < n_kt) {
                    tm_decode_tile_f16_tg(desc, lut8, rt, kt, n_kt, lane, dst, 64u);
                } else {
                    for (uint32_t rr = lane; rr < 16u * 16u; rr += 32u) dst[(rr >> 4) * 64u + (rr & 15u)] = half(0.0f);
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
#if HIX2_HAS_NAX_TENSOR_OPS
            op.run(tA, tB, cT);
#else
            for (uint32_t idx = tid, step = 0u; idx < 64u * 64u; idx += 256u, ++step) {
                const uint32_t mr = idx >> 6;
                const uint32_t nc = idx & 63u;
                if (mr < c_n) {
                    float acc = fb[step];
                    threadgroup const uint32_t* xp = reinterpret_cast<threadgroup const uint32_t*>(&s_mem.f16.X[mr][0]);
                    threadgroup const uint32_t* wp = reinterpret_cast<threadgroup const uint32_t*>(&s_mem.f16.W[nc][0]);
                    for (uint32_t k2 = 0u; k2 < 32u; ++k2) acc = hix2_dot2_u32(wp[k2], xp[k2], acc);
                    fb[step] = acc;
                }
            }
#endif
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
#if HIX2_HAS_NAX_TENSOR_OPS
        cT.store(tC);
#else
        for (uint32_t idx = tid, step = 0u; idx < 64u * 64u; idx += 256u, ++step) s_mem.C_f32[idx >> 6][idx & 63u] = fb[step];
#endif
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (uint32_t idx = tid; idx < c_n * 64u; idx += 256u) {
            const uint32_t mr = idx >> 6;
            const uint32_t nc = idx & 63u;
            const uint32_t gn = n0 + nc;
            if (gn < R) {
                const float y = s_mem.C_f32[mr][nc] * s_xsc[mr];
                out[static_cast<uint64_t>(s_pair[mr]) * out_stride + gn] = hix2_f2h_bits(y);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
}

kernel void hix2_ds41_trellismx_moe_nax_bm64_bk128(
    constant Hix2Ds41TrellisMoeBucketArgs& a [[buffer(0)]],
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
    const Hix2Ds41TrellisDesc desc = reinterpret_cast<device const Hix2Ds41TrellisDesc*>(a.descs_va)[eid];
    if (n0 >= desc.r_total) return;

    threadgroup uint32_t s_pair[64];
    threadgroup uint64_t s_xrow[64];
    threadgroup float s_xsc[64];
    threadgroup union {
        struct {
            int8_t X[64][128];
            int8_t W[64][128];
        } i8;
        struct {
            half X[64][64];
            half W[64][64];
        } f16;
        int32_t C_i32[64][64];
        float C_f32[64][64];
    } s_mem;

    for (uint32_t base_p = 0u; base_p < cnt; base_p += 64u) {
        const uint32_t c_n = min(64u, cnt - base_p);
        tm_moe_nax_bm64_bk128_chunk(
            a.x_i8_va, a.x_sc_va, desc, a.lut_e2m1_va, a.lut_e4m3_va,
            a.sorted_pairs_va, a.out_va, a.out_stride, a.x_src_div, a.x_is_pid,
            start, base_p, c_n, n0, lid.x, s_pair, s_xrow, s_xsc, s_mem);
    }
}

kernel void hix2_ds41_trellismx_moe_nax_bm64_bk128_chunked(
    constant Hix2Ds41TrellisMoeChunkedArgs& a [[buffer(0)]],
    uint3 gid [[threadgroup_position_in_grid]],
    uint3 lid [[thread_position_in_threadgroup]]) {
    const uint32_t n0 = gid.x * 64u;
    if (gid.y >= a.max_chunks) return;
    const uint32_t tok = reinterpret_cast<device const uint32_t*>(a.chunks_va)[gid.y];
    if (tok == 0xFFFFFFFFu) return;
    const uint32_t u = tok >> 16;
    const uint32_t base_p = (tok & 0xFFFFu) << 6;

    device const uint32_t* act_offs = reinterpret_cast<device const uint32_t*>(a.active_offs_va);
    const uint32_t start = act_offs[u * 2u + 0u];
    const uint32_t cnt = act_offs[u * 2u + 1u];
    if (base_p >= cnt) return;

    const uint32_t eid = reinterpret_cast<device const uint32_t*>(a.active_eids_va)[u] % a.expert_mod;
    const Hix2Ds41TrellisDesc desc = reinterpret_cast<device const Hix2Ds41TrellisDesc*>(a.descs_va)[eid];
    if (n0 >= desc.r_total) return;

    threadgroup uint32_t s_pair[64];
    threadgroup uint64_t s_xrow[64];
    threadgroup float s_xsc[64];
    threadgroup union {
        struct {
            int8_t X[64][128];
            int8_t W[64][128];
        } i8;
        struct {
            half X[64][64];
            half W[64][64];
        } f16;
        int32_t C_i32[64][64];
        float C_f32[64][64];
    } s_mem;

    const uint32_t c_n = min(64u, cnt - base_p);
    tm_moe_nax_bm64_bk128_chunk(
        a.x_i8_va, a.x_sc_va, desc, a.lut_e2m1_va, a.lut_e4m3_va,
        a.sorted_pairs_va, a.out_va, a.out_stride, a.x_src_div, a.x_is_pid,
        start, base_p, c_n, n0, lid.x, s_pair, s_xrow, s_xsc, s_mem);
}

static inline int8_t tm_u32lut_i8(device const uint32_t* lut_u32, uint32_t win, uint32_t sh) {
    const uint32_t nib = (lut_u32[win >> 3] >> ((win & 7u) * 4u)) & 0xFu;
    const int32_t mag = static_cast<int32_t>((0xC8643210u >> ((nib & 7u) * 4u)) & 0xFu);
    const int32_t val = (nib & 8u) ? -mag : mag;
    return static_cast<int8_t>(val << sh);
}

static inline uint2 tm_decode_wins_u32_i8x4(
    device const uint32_t* lut_u32,
    thread const uint32_t* wins,
    uint32_t sh0,
    uint32_t sh1) {
    const uint32_t wpack0 =
        static_cast<uint32_t>(static_cast<uint8_t>(tm_u32lut_i8(lut_u32, wins[0], sh0))) |
        (static_cast<uint32_t>(static_cast<uint8_t>(tm_u32lut_i8(lut_u32, wins[1], sh0))) << 8) |
        (static_cast<uint32_t>(static_cast<uint8_t>(tm_u32lut_i8(lut_u32, wins[2], sh0))) << 16) |
        (static_cast<uint32_t>(static_cast<uint8_t>(tm_u32lut_i8(lut_u32, wins[3], sh0))) << 24);
    const uint32_t wpack1 =
        static_cast<uint32_t>(static_cast<uint8_t>(tm_u32lut_i8(lut_u32, wins[4], sh1))) |
        (static_cast<uint32_t>(static_cast<uint8_t>(tm_u32lut_i8(lut_u32, wins[5], sh1))) << 8) |
        (static_cast<uint32_t>(static_cast<uint8_t>(tm_u32lut_i8(lut_u32, wins[6], sh1))) << 16) |
        (static_cast<uint32_t>(static_cast<uint8_t>(tm_u32lut_i8(lut_u32, wins[7], sh1))) << 24);
    return uint2(wpack0, wpack1);
}

static inline void tm_decode_tile_pair_u32_i8_tg_sw(
    Hix2Ds41TrellisDesc desc,
    device const uint32_t* lut_u32,
    uint32_t rt,
    uint32_t kt0,
    uint32_t n_kt,
    uint32_t lane,
    threadgroup int8_t* dst0,
    threadgroup int8_t* dst1,
    uint32_t dst_stride) {
    const uint32_t col32 = kt0 >> 1;
    const uint32_t r = lane & 3u;
    const uint32_t n0 = 2u * (lane >> 3) + ((lane >> 2) & 1u);
    const uint32_t sh_lane = (lane < 16u) ? tm_csf_block_shift(desc, rt * 16u + lane, col32) : 0u;
    const uint32_t sh0 = simd_shuffle(sh_lane, static_cast<ushort>(n0));
    const uint32_t sh1 = simd_shuffle(sh_lane, static_cast<ushort>(n0 + 8u));
    device const uint32_t* pair_p = reinterpret_cast<device const uint32_t*>(desc.trellis_va) +
        (static_cast<uint64_t>(rt) * n_kt + kt0) * desc.words_per_tile;
    const uint32_t bits = desc.bits;
    const uint32_t ring_sz = 8u * bits;
    const uint32_t b1 = (8u * lane + 257u) * bits, b0 = b1 - 16u, b2 = b1 + 7u * bits;
    const uint32_t i0 = b0 >> 5, i2 = (b2 - 1u) >> 5, span = i2 - i0;
    const uint32_t ia = (i0 >= ring_sz) ? (i0 - ring_sz) : i0, ib = (i2 >= ring_sz) ? (i2 - ring_sz) : i2;
    const uint32_t im_raw = i0 + 1u, im = (im_raw >= ring_sz) ? (im_raw - ring_sz) : im_raw, s2 = (i2 + 1u) * 32u - b2;
    threadgroup int8_t* d0_0 = dst0 + n0 * dst_stride;
    threadgroup int8_t* d0_1 = dst0 + (n0 + 8u) * dst_stride;
    threadgroup int8_t* d1_0 = dst1 + n0 * dst_stride;
    threadgroup int8_t* d1_1 = dst1 + (n0 + 8u) * dst_stride;
    if (bits == 2u) {
        const uint32_t tw = pair_p[lane];
        const uint32_t ib2 = (lane >> 1) & 15u, ia2 = (ib2 + 15u) & 15u, odd = lane & 1u;
        const uint32_t w_ib0 = simd_shuffle(tw, static_cast<ushort>(ib2)), w_ia0 = simd_shuffle(tw, static_cast<ushort>(ia2));
        const uint32_t w_ib1 = simd_shuffle(tw, static_cast<ushort>(16u + ib2)), w_ia1 = simd_shuffle(tw, static_cast<ushort>(16u + ia2));
        const uint32_t p0 = (odd != 0u) ? w_ib0 : ((w_ia0 << 16) | (w_ib0 >> 16));
        const uint32_t p1 = (odd != 0u) ? w_ib1 : ((w_ia1 << 16) | (w_ib1 >> 16));
        uint32_t wins0[8], wins1[8];
        #pragma unroll
        for (uint32_t j = 0u; j < 8u; ++j) {
            wins0[j] = (p0 >> ((7u - j) * 2u)) & 0xFFFFu;
            wins1[j] = (p1 >> ((7u - j) * 2u)) & 0xFFFFu;
        }
        const uint2 wp0 = tm_decode_wins_u32_i8x4(lut_u32, wins0, sh0, sh1);
        const uint2 wp1 = tm_decode_wins_u32_i8x4(lut_u32, wins1, sh0, sh1);
        *reinterpret_cast<threadgroup uint16_t*>(d0_0 + 2u * r) = static_cast<uint16_t>(wp0.x & 0xFFFFu);
        *reinterpret_cast<threadgroup uint16_t*>(d0_0 + 2u * r + 8u) = static_cast<uint16_t>(wp0.x >> 16);
        *reinterpret_cast<threadgroup uint16_t*>(d0_1 + 2u * r) = static_cast<uint16_t>(wp0.y & 0xFFFFu);
        *reinterpret_cast<threadgroup uint16_t*>(d0_1 + 2u * r + 8u) = static_cast<uint16_t>(wp0.y >> 16);
        *reinterpret_cast<threadgroup uint16_t*>(d1_0 + 2u * r) = static_cast<uint16_t>(wp1.x & 0xFFFFu);
        *reinterpret_cast<threadgroup uint16_t*>(d1_0 + 2u * r + 8u) = static_cast<uint16_t>(wp1.x >> 16);
        *reinterpret_cast<threadgroup uint16_t*>(d1_1 + 2u * r) = static_cast<uint16_t>(wp1.y & 0xFFFFu);
        *reinterpret_cast<threadgroup uint16_t*>(d1_1 + 2u * r + 8u) = static_cast<uint16_t>(wp1.y >> 16);
    } else {
        const uint32_t tw0 = pair_p[lane];
        const uint32_t tw1 = (lane < 16u) ? pair_p[32u + lane] : 0u;
        uint32_t wins0[8], wins1[8];
        tm_ring3_extract_words_32(simd_shuffle(tw0, static_cast<ushort>(ia)), simd_shuffle(tw0, static_cast<ushort>(im)), simd_shuffle(tw0, static_cast<ushort>(ib)), span, s2, 3u, wins0);
        const uint32_t ia1 = 24u + ia, im1 = 24u + im, ib1 = 24u + ib;
        tm_ring3_extract_words_32(
            (ia1 < 32u) ? simd_shuffle(tw0, static_cast<ushort>(ia1 & 31u)) : simd_shuffle(tw1, static_cast<ushort>(ia1 & 15u)),
            (im1 < 32u) ? simd_shuffle(tw0, static_cast<ushort>(im1 & 31u)) : simd_shuffle(tw1, static_cast<ushort>(im1 & 15u)),
            (ib1 < 32u) ? simd_shuffle(tw0, static_cast<ushort>(ib1 & 31u)) : simd_shuffle(tw1, static_cast<ushort>(ib1 & 15u)), span, s2, 3u, wins1);
        const uint2 wp0 = tm_decode_wins_u32_i8x4(lut_u32, wins0, sh0, sh1);
        const uint2 wp1 = tm_decode_wins_u32_i8x4(lut_u32, wins1, sh0, sh1);
        *reinterpret_cast<threadgroup uint16_t*>(d0_0 + 2u * r) = static_cast<uint16_t>(wp0.x & 0xFFFFu);
        *reinterpret_cast<threadgroup uint16_t*>(d0_0 + 2u * r + 8u) = static_cast<uint16_t>(wp0.x >> 16);
        *reinterpret_cast<threadgroup uint16_t*>(d0_1 + 2u * r) = static_cast<uint16_t>(wp0.y & 0xFFFFu);
        *reinterpret_cast<threadgroup uint16_t*>(d0_1 + 2u * r + 8u) = static_cast<uint16_t>(wp0.y >> 16);
        *reinterpret_cast<threadgroup uint16_t*>(d1_0 + 2u * r) = static_cast<uint16_t>(wp1.x & 0xFFFFu);
        *reinterpret_cast<threadgroup uint16_t*>(d1_0 + 2u * r + 8u) = static_cast<uint16_t>(wp1.x >> 16);
        *reinterpret_cast<threadgroup uint16_t*>(d1_1 + 2u * r) = static_cast<uint16_t>(wp1.y & 0xFFFFu);
        *reinterpret_cast<threadgroup uint16_t*>(d1_1 + 2u * r + 8u) = static_cast<uint16_t>(wp1.y >> 16);
    }
}

template <uint32_t kBm, typename SmemT>
static inline void tm_moe_nax_bm_bk128_u32_i8_body(
    device const int8_t* x_base,
    device const uint8_t* bases,
    device uint16_t* out,
    Hix2Ds41TrellisDesc desc,
    device const uint32_t* lut_u32,
    uint32_t out_stride,
    uint32_t c_n,
    uint32_t n0,
    uint32_t tid,
    threadgroup uint32_t* s_pair,
    threadgroup uint64_t* s_xrow,
    threadgroup float* s_xsc,
    threadgroup SmemT& s_mem) {
    const uint32_t R = desc.r_total, K = desc.k_cols, wave = tid >> 5, lane = tid & 31u, n_kt = K >> 4, n_rt = R >> 4;
    constexpr uint32_t kXPasses = (kBm + 31u) >> 5;
#if HIX2_HAS_NAX_TENSOR_OPS
    constexpr auto mm_desc = matmul2d_descriptor(kBm, 64, 128, false, true, false, matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<mm_desc, execution_simdgroups<8>> op;
    tensor<threadgroup int8_t, dextents<int32_t, 2>, tensor_inline> tA(&s_mem.i8.X[0][0], dextents<int32_t, 2>(128, kBm));
    tensor<threadgroup int8_t, dextents<int32_t, 2>, tensor_inline> tB(&s_mem.i8.W[0][0], dextents<int32_t, 2>(128, 64));
    tensor<threadgroup int32_t, dextents<int32_t, 2>, tensor_inline> tC(&s_mem.C_i32[0][0], dextents<int32_t, 2>(64, kBm));
    auto cT = op.template get_destination_cooperative_tensor<decltype(tA), decltype(tB), int32_t>();
    #pragma unroll
    for (uint16_t i = 0u; i < cT.get_capacity(); ++i) if (cT.is_valid_element(i)) cT[i] = 0;
#else
    constexpr uint32_t kFbSteps = (kBm * 64u) >> 8;
    int32_t fb[kFbSteps];
    #pragma unroll
    for (uint32_t i = 0u; i < kFbSteps; ++i) fb[i] = 0;
#endif
    const uint32_t xr = tid >> 3, xc = (tid & 7u) * 16u;
    for (uint32_t kt0 = 0u; kt0 < n_kt; kt0 += 8u) {
        const uint32_t k_abs = kt0 * 16u + xc;
        #pragma unroll
        for (uint32_t xp = 0u; xp < kXPasses; ++xp) {
            const uint32_t mr = xp * 32u + xr;
            if (mr < kBm) {
                uint4 xv = (mr < c_n && k_abs < K) ? *reinterpret_cast<device const uint4*>(x_base + s_xrow[mr] + k_abs) : uint4(0u);
                *reinterpret_cast<threadgroup uint4*>(&s_mem.i8.X[mr][xc]) = xv;
            }
        }
        #pragma unroll
        for (uint32_t pass = 0u; pass < 2u; ++pass) {
            const uint32_t pi = pass * 8u + wave, rt_l = pi >> 2, kt_l = (pi & 3u) * 2u, rt = (n0 >> 4) + rt_l, kt = kt0 + kt_l;
            threadgroup int8_t* dst0 = &s_mem.i8.W[rt_l * 16u][kt_l * 16u];
            threadgroup int8_t* dst1 = dst0 + 16u;
            if (rt < n_rt && (kt + 1u) < n_kt) {
                tm_decode_tile_pair_u32_i8_tg_sw(desc, lut_u32, rt, kt, n_kt, lane, dst0, dst1, 128u);
            } else {
                for (uint32_t rr = lane; rr < 16u * 16u; rr += 32u) { const uint32_t off = (rr >> 4) * 128u + (rr & 15u); dst0[off] = 0; dst1[off] = 0; }
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
#if HIX2_HAS_NAX_TENSOR_OPS
        op.run(tA, tB, cT);
#else
        for (uint32_t idx = tid, step = 0u; idx < kBm * 64u; idx += 256u, ++step) {
            const uint32_t mr = idx >> 6, nc = idx & 63u;
            if (mr < c_n) {
                int32_t acc = fb[step];
                threadgroup const uint32_t* xp = reinterpret_cast<threadgroup const uint32_t*>(&s_mem.i8.X[mr][0]);
                threadgroup const uint32_t* wp = reinterpret_cast<threadgroup const uint32_t*>(&s_mem.i8.W[nc][0]);
                for (uint32_t k4 = 0u; k4 < 32u; ++k4) acc = hix2_dot_i8x4_s16(wp[k4], xp[k4], acc);
                fb[step] = acc;
            }
        }
#endif
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
#if HIX2_HAS_NAX_TENSOR_OPS
    cT.store(tC);
#else
    for (uint32_t idx = tid, step = 0u; idx < kBm * 64u; idx += 256u, ++step) s_mem.C_i32[idx >> 6][idx & 63u] = fb[step];
#endif
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint32_t idx = tid; idx < c_n * 64u; idx += 256u) {
        const uint32_t mr = idx >> 6, nc = idx & 63u, gn = n0 + nc;
        if (gn < R) {
            const float rs = tm_rs_from_base(static_cast<uint32_t>(bases[gn]));
            out[static_cast<uint64_t>(s_pair[mr]) * out_stride + gn] = hix2_f2h_bits(float(s_mem.C_i32[mr][nc]) * s_xsc[mr] * rs);
        }
    }
}

template <uint32_t kBm, typename SmemT>
static inline void tm_moe_nax_bm_bk64_f16_body(
    device const int8_t* x_base,
    device uint16_t* out,
    Hix2Ds41TrellisDesc desc,
    device const uint8_t* lut8,
    uint32_t out_stride,
    uint32_t c_n,
    uint32_t n0,
    uint32_t tid,
    threadgroup uint32_t* s_pair,
    threadgroup uint64_t* s_xrow,
    threadgroup float* s_xsc,
    threadgroup SmemT& s_mem) {
    const uint32_t R = desc.r_total, K = desc.k_cols, wave = tid >> 5, lane = tid & 31u, n_kt = K >> 4, n_rt = R >> 4;
#if HIX2_HAS_NAX_TENSOR_OPS
    constexpr auto mm_desc = matmul2d_descriptor(kBm, 64, 64, false, true, false, matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<mm_desc, execution_simdgroups<8>> op;
    tensor<threadgroup half, dextents<int32_t, 2>, tensor_inline> tA(&s_mem.f16.X[0][0], dextents<int32_t, 2>(64, kBm));
    tensor<threadgroup half, dextents<int32_t, 2>, tensor_inline> tB(&s_mem.f16.W[0][0], dextents<int32_t, 2>(64, 64));
    tensor<threadgroup float, dextents<int32_t, 2>, tensor_inline> tC(&s_mem.C_f32[0][0], dextents<int32_t, 2>(64, kBm));
    auto cT = op.template get_destination_cooperative_tensor<decltype(tA), decltype(tB), float>();
    #pragma unroll
    for (uint16_t i = 0u; i < cT.get_capacity(); ++i) if (cT.is_valid_element(i)) cT[i] = 0.0f;
#else
    constexpr uint32_t kFbSteps = (kBm * 64u) >> 8;
    float fb[kFbSteps];
    #pragma unroll
    for (uint32_t i = 0u; i < kFbSteps; ++i) fb[i] = 0.0f;
#endif
    for (uint32_t kt0 = 0u; kt0 < n_kt; kt0 += 4u) {
        {
            const uint32_t mr = tid >> 2;
            const uint32_t kc = (tid & 3u) * 16u;
            const uint32_t k_abs = kt0 * 16u + kc;
            if (mr < kBm) {
                const uint4 xv = (mr < c_n && k_abs < K)
                    ? *reinterpret_cast<device const uint4*>(x_base + s_xrow[mr] + k_abs)
                    : uint4(0u);
                const half4 h0 = half4(as_type<char4>(xv.x));
                const half4 h1 = half4(as_type<char4>(xv.y));
                const half4 h2 = half4(as_type<char4>(xv.z));
                const half4 h3 = half4(as_type<char4>(xv.w));
                *reinterpret_cast<threadgroup half4*>(&s_mem.f16.X[mr][kc + 0u]) = h0;
                *reinterpret_cast<threadgroup half4*>(&s_mem.f16.X[mr][kc + 4u]) = h1;
                *reinterpret_cast<threadgroup half4*>(&s_mem.f16.X[mr][kc + 8u]) = h2;
                *reinterpret_cast<threadgroup half4*>(&s_mem.f16.X[mr][kc + 12u]) = h3;
            }
        }
        #pragma unroll
        for (uint32_t pass = 0u; pass < 2u; ++pass) {
            const uint32_t ti = pass * 8u + wave, rt_l = ti >> 2, kt_l = ti & 3u, rt = (n0 >> 4) + rt_l, kt = kt0 + kt_l;
            threadgroup half* dst = &s_mem.f16.W[rt_l * 16u][kt_l * 16u];
            if (rt < n_rt && kt < n_kt) tm_decode_tile_f16_tg(desc, lut8, rt, kt, n_kt, lane, dst, 64u);
            else for (uint32_t rr = lane; rr < 16u * 16u; rr += 32u) dst[(rr >> 4) * 64u + (rr & 15u)] = half(0.0f);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
#if HIX2_HAS_NAX_TENSOR_OPS
        op.run(tA, tB, cT);
#else
        for (uint32_t idx = tid, step = 0u; idx < kBm * 64u; idx += 256u, ++step) {
            const uint32_t mr = idx >> 6, nc = idx & 63u;
            if (mr < c_n) {
                float acc = fb[step];
                threadgroup const uint32_t* xp = reinterpret_cast<threadgroup const uint32_t*>(&s_mem.f16.X[mr][0]);
                threadgroup const uint32_t* wp = reinterpret_cast<threadgroup const uint32_t*>(&s_mem.f16.W[nc][0]);
                for (uint32_t k2 = 0u; k2 < 32u; ++k2) acc = hix2_dot2_u32(wp[k2], xp[k2], acc);
                fb[step] = acc;
            }
        }
#endif
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
#if HIX2_HAS_NAX_TENSOR_OPS
    cT.store(tC);
#else
    for (uint32_t idx = tid, step = 0u; idx < kBm * 64u; idx += 256u, ++step) s_mem.C_f32[idx >> 6][idx & 63u] = fb[step];
#endif
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint32_t idx = tid; idx < c_n * 64u; idx += 256u) {
        const uint32_t mr = idx >> 6, nc = idx & 63u, gn = n0 + nc;
        if (gn < R) out[static_cast<uint64_t>(s_pair[mr]) * out_stride + gn] = hix2_f2h_bits(s_mem.C_f32[mr][nc] * s_xsc[mr]);
    }
}

kernel void hix2_ds41_trellismx_moe_nax_bm64_bk128_u32_chunked(
    constant Hix2Ds41TrellisMoeChunkedArgs& a [[buffer(0)]],
    uint3 gid [[threadgroup_position_in_grid]],
    uint3 lid [[thread_position_in_threadgroup]]) {
    const uint32_t n0 = gid.x * 64u;
    if (gid.y >= a.max_chunks) return;
    const uint32_t tok = reinterpret_cast<device const uint32_t*>(a.chunks_va)[gid.y];
    if (tok == 0xFFFFFFFFu) return;
    const uint32_t u = tok >> 16;
    const uint32_t base_p = (tok & 0xFFFFu) << 6;
    device const uint32_t* act_offs = reinterpret_cast<device const uint32_t*>(a.active_offs_va);
    const uint32_t start = act_offs[u * 2u + 0u], cnt = act_offs[u * 2u + 1u];
    if (base_p >= cnt) return;
    const uint32_t eid = reinterpret_cast<device const uint32_t*>(a.active_eids_va)[u] % a.expert_mod;
    const Hix2Ds41TrellisDesc desc = reinterpret_cast<device const Hix2Ds41TrellisDesc*>(a.descs_va)[eid];
    if (n0 >= desc.r_total) return;

    threadgroup uint32_t s_pair[64];
    threadgroup uint64_t s_xrow[64];
    threadgroup float s_xsc[64];
    threadgroup union {
        struct { int8_t X[64][128]; int8_t W[64][128]; } i8;
        struct { half X[64][64]; half W[64][64]; } f16;
        int32_t C_i32[64][64];
        float C_f32[64][64];
    } s_mem;
    const uint32_t tid = lid.x, c_n = min(64u, cnt - base_p);
    device const uint32_t* sorted_pairs = reinterpret_cast<device const uint32_t*>(a.sorted_pairs_va);
    device const int8_t* x_base = reinterpret_cast<device const int8_t*>(a.x_i8_va);
    device const float* x_scs = reinterpret_cast<device const float*>(a.x_sc_va);
    device const uint8_t* bases = reinterpret_cast<device const uint8_t*>(desc.scale_base_va);
    device uint16_t* out = reinterpret_cast<device uint16_t*>(a.out_va);
    if (tid < c_n) {
        const uint32_t p = sorted_pairs[start + base_p + tid];
        const uint32_t xrow = (a.x_is_pid != 0u || a.x_src_div <= 1u) ? p : (p / a.x_src_div);
        s_pair[tid] = p; s_xrow[tid] = static_cast<uint64_t>(xrow) * desc.k_cols; s_xsc[tid] = x_scs[xrow];
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (desc.rate != HIX2_TRELLIS_RATE_K4 && (desc.k_cols & 127u) == 0u) {
        device const uint32_t* lut_u32 = reinterpret_cast<device const uint32_t*>(a.lut_e2m1_va);
        if (c_n <= 16u) tm_moe_nax_bm_bk128_u32_i8_body<16u>(x_base, bases, out, desc, lut_u32, a.out_stride, c_n, n0, tid, s_pair, s_xrow, s_xsc, s_mem);
        else if (c_n <= 32u) tm_moe_nax_bm_bk128_u32_i8_body<32u>(x_base, bases, out, desc, lut_u32, a.out_stride, c_n, n0, tid, s_pair, s_xrow, s_xsc, s_mem);
        else tm_moe_nax_bm_bk128_u32_i8_body<64u>(x_base, bases, out, desc, lut_u32, a.out_stride, c_n, n0, tid, s_pair, s_xrow, s_xsc, s_mem);
    } else if (desc.rate == HIX2_TRELLIS_RATE_K4) {
        device const uint8_t* lut8 = reinterpret_cast<device const uint8_t*>(a.lut_e4m3_va);
        if (c_n <= 16u) tm_moe_nax_bm_bk64_f16_body<16u>(x_base, out, desc, lut8, a.out_stride, c_n, n0, tid, s_pair, s_xrow, s_xsc, s_mem);
        else if (c_n <= 32u) tm_moe_nax_bm_bk64_f16_body<32u>(x_base, out, desc, lut8, a.out_stride, c_n, n0, tid, s_pair, s_xrow, s_xsc, s_mem);
        else tm_moe_nax_bm_bk64_f16_body<64u>(x_base, out, desc, lut8, a.out_stride, c_n, n0, tid, s_pair, s_xrow, s_xsc, s_mem);
    }
}

