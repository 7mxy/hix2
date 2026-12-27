#pragma once
// HIX2-KIR Quantized Decoder Templates (shared split-K reduce, unrot, sdot8x2 helpers).

#include "hix2_fwht.h"
#include "hix2_hi4_codec.h"
#include "hix2_kir_sched.h"

namespace hix2_kir {

// ---------------------------------------------------------------------------
// Shared quant kernel helpers (dedup HI2 v5/v6 and HI4 wrappers)
// ---------------------------------------------------------------------------

// Split-K partial reduction shared by HI2 v5 (int32 partials, mandatory scales)
// and HI2 v6 (float partials, optional null scales). Both share the same
// `Hix2V5SplitKReduceArgs` layout.
template <typename ArgsT, bool Int32Partial, bool NullSafeScales, bool BoundOut = false>
__device__ __forceinline__ void kir_splitk_reduce_impl(const ArgsT& args) {
    const uint32_t row = static_cast<uint32_t>(blockIdx.x) * 256u + static_cast<uint32_t>(threadIdx.x);
    const uint32_t m = static_cast<uint32_t>(blockIdx.y);
    if (row >= args.r_total || m >= args.m_tokens) return;
    if constexpr (BoundOut) {
        if (row >= args.out_stride) return;
    }
    const uint64_t plane_stride = static_cast<uint64_t>(args.m_tokens) * args.r_total;
    const uint64_t elem_off = static_cast<uint64_t>(m) * args.r_total + row;

    if constexpr (Int32Partial) {
        G_CPTR(int32_t) part = reinterpret_cast<G_CPTR(int32_t)>(args.partial_va);
        int32_t acc = 0;
        for (uint32_t z = 0u; z < args.split_k; ++z) {
            acc += part[static_cast<uint64_t>(z) * plane_stride + elem_off];
        }
        const float rs = reinterpret_cast<G_CPTR(float)>(args.row_scale_va)[row];
        const float xm = reinterpret_cast<G_CPTR(float)>(args.x_sc_va)[m];
        const uint64_t out_off = static_cast<uint64_t>(m) * args.out_stride + row;
        if (args.out_f32 != 0u) {
            reinterpret_cast<G_PTR(float)>(args.out_va)[out_off] = static_cast<float>(acc) * (rs * xm);
        } else {
            float prod = static_cast<float>(acc) * (rs * xm);
            asm volatile("" : "+v"(prod));
            reinterpret_cast<G_PTR(uint16_t)>(args.out_va)[out_off] = hix2_f2h_bits(prod);
        }
    } else {
        G_CPTR(float) part = reinterpret_cast<G_CPTR(float)>(args.partial_va);
        float acc = 0.0f;
        for (uint32_t z = 0u; z < args.split_k; ++z) {
            acc += part[static_cast<uint64_t>(z) * plane_stride + elem_off];
        }
        const float rs = NullSafeScales
            ? ((args.row_scale_va != 0ull) ? reinterpret_cast<G_CPTR(float)>(args.row_scale_va)[row] : 1.0f)
            : reinterpret_cast<G_CPTR(float)>(args.row_scale_va)[row];
        const float xm = NullSafeScales
            ? ((args.x_sc_va != 0ull) ? reinterpret_cast<G_CPTR(float)>(args.x_sc_va)[m] : 1.0f)
            : reinterpret_cast<G_CPTR(float)>(args.x_sc_va)[m];
        const uint64_t out_off = static_cast<uint64_t>(m) * args.out_stride + row;
        float prod = acc * (rs * xm);
        asm volatile("" : "+v"(prod));
        if (args.out_f32 != 0u) {
            reinterpret_cast<G_PTR(float)>(args.out_va)[out_off] = prod;
        } else {
            reinterpret_cast<G_PTR(uint16_t)>(args.out_va)[out_off] = hix2_f2h_bits(prod);
        }
    }
}

enum class KirSignMode : uint8_t {
    RademacherSeed = 0,
    SignWordPtr = 1,
};

__device__ __forceinline__ uint2 kir_load_h4_bits(G_CPTR(uint16_t) p) {
    if ((reinterpret_cast<uintptr_t>(p) & 7ull) == 0ull) {
        return *reinterpret_cast<G_CPTR(uint2)>(p);
    }
    const uint32_t lo = static_cast<uint32_t>(p[0]) | (static_cast<uint32_t>(p[1]) << 16);
    const uint32_t hi = static_cast<uint32_t>(p[2]) | (static_cast<uint32_t>(p[3]) << 16);
    return make_uint2(lo, hi);
}

__device__ __forceinline__ void kir_store_unrot4(
    uint64_t out_va,
    uint64_t out_off,
    uint32_t out_f32,
    const float (&v)[4]) {
    if (out_f32 != 0u) {
        *reinterpret_cast<G_PTR(float4)>(reinterpret_cast<G_PTR(float)>(out_va) + out_off) =
            make_float4(v[0], v[1], v[2], v[3]);
    } else {
        reinterpret_cast<G_PTR(uint2)>(reinterpret_cast<G_PTR(uint16_t)>(out_va) + out_off)[0] =
            make_uint2(hix2_pack_h2_bits(v[0], v[1]), hix2_pack_h2_bits(v[2], v[3]));
    }
}

// Shared 128-column output unrotation (D_out * H_rot), 0 LDS, supports in-place.
// SignMode=RademacherSeed uses H_128 + hash-generated Rademacher signs (HI2 v5/v6).
// SignMode=SignWordPtr uses H_rot_out + optional packed sign-word bitmap (FITQ 1/2).
template <bool HasRowScale, KirSignMode SignMode = KirSignMode::RademacherSeed>
__device__ __forceinline__ void kir_unrot_out_128_tile(
    uint64_t in_va,
    uint64_t out_va,
    G_CPTR(float) row_scale,
    uint64_t off,
    uint32_t tile_col,
    uint32_t row_off,
    uint32_t seed,
    uint32_t is_f32,
    uint32_t lane,
    uint32_t rot_out = 128u,
    G_CPTR(uint32_t) sign_words = nullptr,
    bool valid = true) {
    float a[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    if constexpr (SignMode == KirSignMode::RademacherSeed) {
        if (is_f32 != 0u) {
            const float4 iv = *reinterpret_cast<G_CPTR(float4)>(reinterpret_cast<G_CPTR(float)>(in_va) + off);
            a[0] = iv.x;
            a[1] = iv.y;
            a[2] = iv.z;
            a[3] = iv.w;
        } else {
            const uint2 iv = *reinterpret_cast<G_CPTR(uint2)>(reinterpret_cast<G_CPTR(uint16_t)>(in_va) + off);
            const uint16_t* ih = reinterpret_cast<const uint16_t*>(&iv);
            #pragma unroll
            for (int i = 0; i < 4; ++i) a[i] = hix2_h_bits2f(ih[i]);
        }

        hix2_fwht128_wave32_regs(a, lane);

        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            a[i] *= hix2_rademacher_sign(seed, row_off + tile_col + static_cast<uint32_t>(i));
        }
        if constexpr (HasRowScale) {
            if (row_scale != nullptr) {
                const float4 rs = *reinterpret_cast<G_CPTR(float4)>(row_scale + tile_col);
                a[0] *= rs.x;
                a[1] *= rs.y;
                a[2] *= rs.z;
                a[3] *= rs.w;
            }
        }

        kir_store_unrot4(out_va, off, is_f32, a);
    } else {
        if (valid) {
            if (is_f32 != 0u) {
                const float4 iv = *reinterpret_cast<G_CPTR(float4)>(reinterpret_cast<G_CPTR(float)>(in_va) + off);
                a[0] = iv.x; a[1] = iv.y; a[2] = iv.z; a[3] = iv.w;
            } else {
                const uint2 iv = kir_load_h4_bits(reinterpret_cast<G_CPTR(uint16_t)>(in_va) + off);
                hix2_unpack_h2_word(iv.x, a[0], a[1]);
                hix2_unpack_h2_word(iv.y, a[2], a[3]);
            }
        }

        hix2_fwht_block_wave32_regs(a, lane, rot_out);

        if (valid) {
            if (sign_words != nullptr) {
                const uint32_t sw = sign_words[(row_off + tile_col) >> 5];
                #pragma unroll
                for (uint32_t i = 0u; i < 4u; ++i) {
                    a[i] = hix2_apply_sign_word(a[i], sw, row_off + tile_col + i);
                }
            }
            if constexpr (HasRowScale) {
                if (row_scale != nullptr) {
                    const float4 rs = *reinterpret_cast<G_CPTR(float4)>(row_scale + tile_col);
                    a[0] *= rs.x;
                    a[1] *= rs.y;
                    a[2] *= rs.z;
                    a[3] *= rs.w;
                }
            }
            kir_store_unrot4(out_va, off, is_f32, a);
        }
    }
}

template <typename ArgsT>
__device__ __forceinline__ void kir_splitk_reduce_unrot_impl(const ArgsT& args) {
    const uint32_t tid = static_cast<uint32_t>(threadIdx.x);
    const uint32_t wave = tid >> 5;
    const uint32_t lane = tid & 31u;
    const uint32_t m = static_cast<uint32_t>(blockIdx.y);
    if (m >= args.m_tokens) return;

    const uint32_t b128 = static_cast<uint32_t>(blockIdx.x) * 4u + wave;
    const uint32_t col = b128 * 128u + lane * 4u;
    if (b128 * 128u >= args.r_total) return;

    const bool valid = (col + 3u < args.r_total);
    const uint64_t plane_stride = static_cast<uint64_t>(args.m_tokens) * args.r_total;
    const uint64_t elem_off = static_cast<uint64_t>(m) * args.r_total + col;
    G_CPTR(float) part = reinterpret_cast<G_CPTR(float)>(args.partial_va);

    float v[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    if (valid) {
        for (uint32_t z = 0u; z < args.split_k; ++z) {
            const float4 fv = *reinterpret_cast<G_CPTR(float4)>(part + static_cast<uint64_t>(z) * plane_stride + elem_off);
            v[0] += fv.x;
            v[1] += fv.y;
            v[2] += fv.z;
            v[3] += fv.w;
        }
        if (args.eff_scale_va != 0ull) {
            const float4 es = *reinterpret_cast<G_CPTR(float4)>(reinterpret_cast<G_CPTR(float)>(args.eff_scale_va) + col);
            v[0] *= es.x;
            v[1] *= es.y;
            v[2] *= es.z;
            v[3] *= es.w;
        }
    }

    if (args.rot_out > 1u) {
        hix2_fwht_block_wave32_regs(v, lane, args.rot_out);
    }

    if (valid && col + 3u < args.out_stride) {
        if (args.out_signs_va != 0ull) {
            const uint32_t sw = reinterpret_cast<G_CPTR(uint32_t)>(args.out_signs_va)[col >> 5];
            #pragma unroll
            for (uint32_t i = 0u; i < 4u; ++i) v[i] = hix2_apply_sign_word(v[i], sw, col + i);
        }
        kir_store_unrot4(args.out_va, static_cast<uint64_t>(m) * args.out_stride + col, args.out_f32, v);
    }
}

template <uint32_t CtaSk, uint32_t N>
__device__ __forceinline__ void kir_v5_cta_sk_reduce_core(
    uint32_t tid,
    uint32_t sub_tid,
    uint32_t sk_idx,
    uint32_t count,
    int32_t (&acc)[N]) {
    __shared__ int32_t s_red[N][CtaSk * 64u];
    #pragma unroll
    for (uint32_t m = 0u; m < N; ++m) {
        if (m < count) s_red[m][tid] = acc[m];
    }
    __syncthreads();
    if (sk_idx == 0u) {
        #pragma unroll
        for (uint32_t m = 0u; m < N; ++m) {
            if (m < count) {
                if constexpr (CtaSk == 4u) {
                    acc[m] += s_red[m][64u + sub_tid] + s_red[m][128u + sub_tid] + s_red[m][192u + sub_tid];
                } else {
                    acc[m] += s_red[m][64u + sub_tid];
                }
            }
        }
    }
}

template <uint32_t CtaSk>
__device__ __forceinline__ void kir_v5_cta_sk_reduce(
    uint32_t tid,
    uint32_t sub_tid,
    uint32_t sk_idx,
    uint32_t n_m,
    int32_t& acc0,
    int32_t& acc1,
    int32_t& acc2,
    int32_t& acc3) {
    int32_t acc[4] = { acc0, acc1, acc2, acc3 };
    kir_v5_cta_sk_reduce_core<CtaSk, 4u>(tid, sub_tid, sk_idx, n_m, acc);
    acc0 = acc[0];
    acc1 = acc[1];
    acc2 = acc[2];
    acc3 = acc[3];
}

template <uint32_t CtaSk>
__device__ __forceinline__ void kir_v5_cta_sk_reduce(
    uint32_t tid,
    uint32_t sub_tid,
    uint32_t sk_idx,
    uint32_t count,
    int32_t (&acc)[8]) {
    kir_v5_cta_sk_reduce_core<CtaSk, 8u>(tid, sub_tid, sk_idx, count, acc);
}

/// Wave32 8x2 register outer-product over 4 consecutive K-words (`kw_base .. kw_base + 3`).
/// `lds_w[16][68]` stores N-columns across [0..63], `s_a[16][68]` stores M-rows across [0..63].
/// Each thread accumulates 8 M-rows (broadcast via readlane) x 2 N-columns (`c_col2 = lane * 2`).
template <uint32_t StrideW, uint32_t StrideA>
__device__ __forceinline__ void kir_sdot_8x2_k4(
    const uint32_t (&lds_w)[16][StrideW],
    const uint32_t (&s_a)[16][StrideA],
    uint32_t kw_base,
    uint32_t a_m_lane,
    uint32_t c_col2,
    int32_t (&acc)[8][2]) {
    #pragma unroll
    for (uint32_t k = 0u; k < 4u; ++k) {
        const uint32_t kw = kw_base + k;
        const uint2 bv = *reinterpret_cast<const uint2*>(&lds_w[kw][c_col2]);
        const uint32_t a_w = s_a[kw][a_m_lane];
        #pragma unroll
        for (int mi = 0; mi < 8; ++mi) {
            const uint32_t av_r = hix2_readfirst_u32(
                static_cast<uint32_t>(__builtin_amdgcn_readlane(static_cast<int>(a_w), mi)));
            acc[mi][0] = sdot4_i8(static_cast<int32_t>(bv.x), static_cast<int32_t>(av_r), acc[mi][0]);
            acc[mi][1] = sdot4_i8(static_cast<int32_t>(bv.y), static_cast<int32_t>(av_r), acc[mi][1]);
        }
        if ((k & 1u) == 1u) __builtin_amdgcn_sched_barrier(0);
    }
}

} // namespace hix2_kir
