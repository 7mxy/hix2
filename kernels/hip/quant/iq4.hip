// Native RDNA2 (gfx103x) & RDNA3 (gfx11xx) GGML IQ4_NL & IQ4_XS Quantization Kernels:
//   - hix2_iq4_quant_a8         : per-32 FP16 -> INT8 + FP32 scale activation quant (zero LDS)
//   - hix2_iq4_gemv_a8          : K-first R_GROUP=64 decode GEMV + MoE support (zero LDS, <=80 VGPRs)
//   - hix2_iq4_gemv_a8_cta_sk4  : 4-way split-K decode GEMV for large-K / low-N shapes
//   - hix2_iq4_gemm_a8          : 64x64x32 tiled prefill GEMM (RDNA2 sdot4 / RDNA3 wmma_iu8)

#include "hix2_abi.h"
#include "hix2_hi2_v5.h"
#include "hix2_wmma.h"

namespace {

typedef uint32_t hix2_iq4_u32x2 __attribute__((ext_vector_type(2)));

template <bool UseSlc>
__device__ __forceinline__ uint2 hix2_iq4_load_u2_slc(G_CPTR(uint2) __restrict__ p) {
    if constexpr (UseSlc) {
        const hix2_iq4_u32x2 v = __builtin_nontemporal_load(reinterpret_cast<G_CPTR(hix2_iq4_u32x2)>(p));
        return make_uint2(v[0], v[1]);
    } else {
        return *p;
    }
}

__device__ __forceinline__ float hix2_iq4_scale_xs(uint2 sc, uint32_t ib) {
    const float d = hix2_h_bits2f(static_cast<uint16_t>(sc.x & 0xFFFFu));
    const uint32_t lo4 = (sc.y >> (4u * ib)) & 0xFu;
    const uint32_t hi2 = (sc.x >> (16u + 2u * ib)) & 3u;
    const int32_t ls = static_cast<int32_t>(lo4 | (hi2 << 4));
    return d * static_cast<float>(ls - 32);
}

__device__ __forceinline__ float hix2_iq4_block_wscale(
    G_CPTR(uint32_t) __restrict__ scales_ptr,
    uint32_t kind,
    uint32_t g,
    uint32_t kb,
    uint32_t rl,
    uint32_t n_blk,
    uint32_t n_sb) {
    if (kind == HIX2_IQ4_KIND_NL) {
        const uint32_t n_pairs = (n_blk + 1u) >> 1;
        const uint32_t pair = kb >> 1;
        const uint32_t psc = scales_ptr[(static_cast<uint64_t>(g) * n_pairs + pair) * 64u + rl];
        const uint16_t d_bits = static_cast<uint16_t>(((kb & 1u) == 0u) ? (psc & 0xFFFFu) : (psc >> 16));
        return hix2_h_bits2f(d_bits);
    }
    const uint32_t sb = kb >> 3;
    const uint32_t ib = kb & 7u;
    G_CPTR(uint2) sc_ptr = reinterpret_cast<G_CPTR(uint2)>(scales_ptr);
    const uint2 sc = sc_ptr[(static_cast<uint64_t>(g) * n_sb + sb) * 64u + rl];
    return hix2_iq4_scale_xs(sc, ib);
}

} // namespace

// ---------------------------------------------------------------------------
// 1. Per-32 Activation Quantization: FP16 -> INT8 + FP32 scale (0 LDS)
//    128 threads = 16 blocks of 32 elements = 512 elements per CTA.
// ---------------------------------------------------------------------------
extern "C" __global__ __launch_bounds__(128)
void hix2_iq4_quant_a8(Hix2Iq4QuantA8Args args) {
    const uint32_t m = static_cast<uint32_t>(blockIdx.y);
    if (m >= args.m_tokens) return;
    const uint32_t n_blk = args.k_cols >> 5;
    const uint32_t tid = static_cast<uint32_t>(threadIdx.x);
    const uint32_t blk = static_cast<uint32_t>(blockIdx.x) * 16u + (tid >> 3);
    if (blk >= n_blk) return;

    const uint32_t lane8 = tid & 7u;
    const uint32_t local_col = blk * 32u + lane8 * 4u;

    G_CPTR(uint16_t) x_f16 = reinterpret_cast<G_CPTR(uint16_t)>(args.x_f16_va) +
        static_cast<uint64_t>(m) * args.x_stride + local_col;
    const uint2 xv = *reinterpret_cast<G_CPTR(uint2)>(x_f16);

    float f0, f1, f2, f3;
    hix2_unpack_h2_word(xv.x, f0, f1);
    hix2_unpack_h2_word(xv.y, f2, f3);

    float am = fmaxf(fmaxf(fabsf(f0), fabsf(f1)), fmaxf(fabsf(f2), fabsf(f3)));
    am = fmaxf(am, hix2_shfl_xor_f32<1>(am));
    am = fmaxf(am, hix2_shfl_xor_f32<2>(am));
    am = fmaxf(am, hix2_shfl_xor_f32<4>(am));

    const float inv = (am > 0.0f) ? (127.0f / am) : 0.0f;
    const uint32_t q4 = hix2_pack_i8x4_from_f(f0, f1, f2, f3, inv);

    G_PTR(uint32_t) out_i8 = reinterpret_cast<G_PTR(uint32_t)>(
        reinterpret_cast<G_PTR(int8_t)>(args.x_i8_va) +
        static_cast<uint64_t>(m) * args.k_cols + local_col);
    *out_i8 = q4;

    if (lane8 == 0u) {
        G_PTR(float) out_sc = reinterpret_cast<G_PTR(float)>(args.x_sc_va) +
            static_cast<uint64_t>(m) * n_blk + blk;
        *out_sc = am * (1.0f / 127.0f);
    }
}

// ---------------------------------------------------------------------------
// 2. Decode GEMV A8: K-first R_GROUP=64, 0 LDS (CtaSk=1) or 4KiB LDS (CtaSk=4)
// ---------------------------------------------------------------------------
template <bool UseSlc, uint32_t CtaSk>
__device__ __forceinline__ void hix2_iq4_gemv_a8_impl(
    const Hix2Iq4GemvA8Args& args,
    G_CPTR(Hix2Iq4Desc) desc,
    uint32_t kind,
    uint32_t m_base,
    uint32_t n_m,
    uint32_t x_tok0) {
    const uint32_t tid = static_cast<uint32_t>(threadIdx.x);
    const uint32_t g = static_cast<uint32_t>(blockIdx.x);
    const uint32_t sub_tid = (CtaSk == 1u) ? tid : (tid & 63u);
    const uint32_t sk_idx = (CtaSk == 1u) ? 0u : (tid >> 6);

    const uint32_t r_total = hix2_readfirst_u32(desc->r_total);
    const uint32_t k_cols = hix2_readfirst_u32(desc->k_cols);
    const uint32_t row = g * 64u + sub_tid;
    if constexpr (CtaSk == 1u) {
        if (row >= r_total || k_cols == 0u) return;
    }

    const uint32_t n_blk = k_cols >> 5;
    const uint32_t words_per_row = k_cols >> 3;
    const uint32_t n_scale_pairs = (n_blk + 1u) >> 1;
    const uint32_t n_sb = k_cols >> 8;

    G_CPTR(uint32_t) __restrict__ w_blk = reinterpret_cast<G_CPTR(uint32_t)>(desc->codes_va) +
        static_cast<uint64_t>(g) * words_per_row * 64u;
    G_CPTR(uint32_t) __restrict__ sc_u32 = reinterpret_cast<G_CPTR(uint32_t)>(desc->scales_va);
    G_CPTR(uint2) __restrict__ sc_u2 = reinterpret_cast<G_CPTR(uint2)>(desc->scales_va);

    G_CPTR(uint4) __restrict__ x_v4 = reinterpret_cast<G_CPTR(uint4)>(
        reinterpret_cast<G_CPTR(int8_t)>(args.x_i8_va) + static_cast<uint64_t>(x_tok0) * k_cols);
    G_CPTR(float) __restrict__ x_sc = reinterpret_cast<G_CPTR(float)>(args.x_sc_va) +
        static_cast<uint64_t>(x_tok0) * n_blk;

    const uint32_t lo = (CtaSk == 1u) ? 0u : ((n_blk * sk_idx) / CtaSk);
    const uint32_t hi = (CtaSk == 1u) ? n_blk : ((n_blk * (sk_idx + 1u)) / CtaSk);

    float f_acc0 = 0.0f, f_acc1 = 0.0f, f_acc2 = 0.0f, f_acc3 = 0.0f;

    auto next_wscale = [&](uint32_t kb, uint32_t& cached_idx, uint2& cached_sc) -> float {
        if (kind == HIX2_IQ4_KIND_NL) {
            const uint32_t pair = kb >> 1;
            if (pair != cached_idx) {
                cached_idx = pair;
                cached_sc.x = hix2_load_u32_slc<UseSlc>(
                    sc_u32 + (static_cast<uint64_t>(g) * n_scale_pairs + pair) * 64u + sub_tid);
            }
            const uint16_t d_bits = static_cast<uint16_t>(
                ((kb & 1u) == 0u) ? (cached_sc.x & 0xFFFFu) : (cached_sc.x >> 16));
            return hix2_h_bits2f(d_bits);
        }
        const uint32_t sb = kb >> 3;
        if (sb != cached_idx) {
            cached_idx = sb;
            cached_sc = hix2_iq4_load_u2_slc<UseSlc>(
                sc_u2 + (static_cast<uint64_t>(g) * n_sb + sb) * 64u + sub_tid);
        }
        return hix2_iq4_scale_xs(cached_sc, kb & 7u);
    };

    if (n_m == 1u) {
        uint32_t cached_idx = 0xFFFFFFFFu;
        uint2 cached_sc = make_uint2(0u, 0u);
        #pragma unroll 1
        for (uint32_t kb = lo; kb < hi; ++kb) {
            const uint64_t base_w = static_cast<uint64_t>(kb) * 4u * 64u + sub_tid;
            const uint32_t w0 = hix2_load_u32_slc<UseSlc>(w_blk + base_w + 0u);
            const uint32_t w1 = hix2_load_u32_slc<UseSlc>(w_blk + base_w + 64u);
            const uint32_t w2 = hix2_load_u32_slc<UseSlc>(w_blk + base_w + 128u);
            const uint32_t w3 = hix2_load_u32_slc<UseSlc>(w_blk + base_w + 192u);
            const float w_sc = next_wscale(kb, cached_idx, cached_sc);
            const uint4 x0 = x_v4[static_cast<uint64_t>(kb) * 2u + 0u];
            const uint4 x1 = x_v4[static_cast<uint64_t>(kb) * 2u + 1u];

            uint32_t q0, q1;
            int32_t b_acc = 0;
            hix2_v5_unpack_i4_2(w0, HIX2_IQ4_CB0, HIX2_IQ4_CB1, HIX2_IQ4_CB2, HIX2_IQ4_CB3, q0, q1);
            b_acc = sdot4_i8(static_cast<int32_t>(q0), static_cast<int32_t>(x0.x), b_acc);
            b_acc = sdot4_i8(static_cast<int32_t>(q1), static_cast<int32_t>(x0.y), b_acc);
            hix2_v5_unpack_i4_2(w1, HIX2_IQ4_CB0, HIX2_IQ4_CB1, HIX2_IQ4_CB2, HIX2_IQ4_CB3, q0, q1);
            b_acc = sdot4_i8(static_cast<int32_t>(q0), static_cast<int32_t>(x0.z), b_acc);
            b_acc = sdot4_i8(static_cast<int32_t>(q1), static_cast<int32_t>(x0.w), b_acc);
            hix2_v5_unpack_i4_2(w2, HIX2_IQ4_CB0, HIX2_IQ4_CB1, HIX2_IQ4_CB2, HIX2_IQ4_CB3, q0, q1);
            b_acc = sdot4_i8(static_cast<int32_t>(q0), static_cast<int32_t>(x1.x), b_acc);
            b_acc = sdot4_i8(static_cast<int32_t>(q1), static_cast<int32_t>(x1.y), b_acc);
            hix2_v5_unpack_i4_2(w3, HIX2_IQ4_CB0, HIX2_IQ4_CB1, HIX2_IQ4_CB2, HIX2_IQ4_CB3, q0, q1);
            b_acc = sdot4_i8(static_cast<int32_t>(q0), static_cast<int32_t>(x1.z), b_acc);
            b_acc = sdot4_i8(static_cast<int32_t>(q1), static_cast<int32_t>(x1.w), b_acc);

            f_acc0 += static_cast<float>(b_acc) * (w_sc * x_sc[kb]);
        }
    } else {
        float f_accs[4] = { 0.0f, 0.0f, 0.0f, 0.0f };
        uint32_t cached_idx = 0xFFFFFFFFu;
        uint2 cached_sc = make_uint2(0u, 0u);
        #pragma unroll 1
        for (uint32_t kb = lo; kb < hi; ++kb) {
            const uint64_t base_w = static_cast<uint64_t>(kb) * 4u * 64u + sub_tid;
            const uint32_t w0 = hix2_load_u32_slc<UseSlc>(w_blk + base_w + 0u);
            const uint32_t w1 = hix2_load_u32_slc<UseSlc>(w_blk + base_w + 64u);
            const uint32_t w2 = hix2_load_u32_slc<UseSlc>(w_blk + base_w + 128u);
            const uint32_t w3 = hix2_load_u32_slc<UseSlc>(w_blk + base_w + 192u);
            const float w_sc = next_wscale(kb, cached_idx, cached_sc);

            uint32_t q[8];
            hix2_v5_unpack_i4_2(w0, HIX2_IQ4_CB0, HIX2_IQ4_CB1, HIX2_IQ4_CB2, HIX2_IQ4_CB3, q[0], q[1]);
            hix2_v5_unpack_i4_2(w1, HIX2_IQ4_CB0, HIX2_IQ4_CB1, HIX2_IQ4_CB2, HIX2_IQ4_CB3, q[2], q[3]);
            hix2_v5_unpack_i4_2(w2, HIX2_IQ4_CB0, HIX2_IQ4_CB1, HIX2_IQ4_CB2, HIX2_IQ4_CB3, q[4], q[5]);
            hix2_v5_unpack_i4_2(w3, HIX2_IQ4_CB0, HIX2_IQ4_CB1, HIX2_IQ4_CB2, HIX2_IQ4_CB3, q[6], q[7]);

            #pragma unroll 1
            for (uint32_t m = 0u; m < n_m; ++m) {
                const uint4 x0 = x_v4[(static_cast<uint64_t>(m) * n_blk + kb) * 2u + 0u];
                const uint4 x1 = x_v4[(static_cast<uint64_t>(m) * n_blk + kb) * 2u + 1u];
                int32_t b_acc = 0;
                b_acc = sdot4_i8(static_cast<int32_t>(q[0]), static_cast<int32_t>(x0.x), b_acc);
                b_acc = sdot4_i8(static_cast<int32_t>(q[1]), static_cast<int32_t>(x0.y), b_acc);
                b_acc = sdot4_i8(static_cast<int32_t>(q[2]), static_cast<int32_t>(x0.z), b_acc);
                b_acc = sdot4_i8(static_cast<int32_t>(q[3]), static_cast<int32_t>(x0.w), b_acc);
                b_acc = sdot4_i8(static_cast<int32_t>(q[4]), static_cast<int32_t>(x1.x), b_acc);
                b_acc = sdot4_i8(static_cast<int32_t>(q[5]), static_cast<int32_t>(x1.y), b_acc);
                b_acc = sdot4_i8(static_cast<int32_t>(q[6]), static_cast<int32_t>(x1.z), b_acc);
                b_acc = sdot4_i8(static_cast<int32_t>(q[7]), static_cast<int32_t>(x1.w), b_acc);
                f_accs[m] += static_cast<float>(b_acc) * (w_sc * x_sc[static_cast<uint64_t>(m) * n_blk + kb]);
            }
        }
        f_acc0 = f_accs[0];
        f_acc1 = f_accs[1];
        f_acc2 = f_accs[2];
        f_acc3 = f_accs[3];
    }

    if constexpr (CtaSk > 1u) {
        __shared__ float lds_red[CtaSk][4][64];
        lds_red[sk_idx][0][sub_tid] = f_acc0;
        if (n_m > 1u) lds_red[sk_idx][1][sub_tid] = f_acc1;
        if (n_m > 2u) lds_red[sk_idx][2][sub_tid] = f_acc2;
        if (n_m > 3u) lds_red[sk_idx][3][sub_tid] = f_acc3;
        __syncthreads();
        if (sk_idx != 0u || row >= r_total || k_cols == 0u) return;
        for (uint32_t s = 1u; s < CtaSk; ++s) {
            f_acc0 += lds_red[s][0][sub_tid];
            if (n_m > 1u) f_acc1 += lds_red[s][1][sub_tid];
            if (n_m > 2u) f_acc2 += lds_red[s][2][sub_tid];
            if (n_m > 3u) f_acc3 += lds_red[s][3][sub_tid];
        }
    }

    const uint64_t out_stride = static_cast<uint64_t>(args.out_stride);
    const uint64_t row_off = static_cast<uint64_t>(m_base) * out_stride + row;
    if (args.out_f32 != 0u) {
        G_PTR(float) __restrict__ out32 = reinterpret_cast<G_PTR(float)>(args.out_va);
        out32[row_off] = f_acc0;
        if (n_m > 1u) out32[row_off + out_stride] = f_acc1;
        if (n_m > 2u) out32[row_off + 2u * out_stride] = f_acc2;
        if (n_m > 3u) out32[row_off + 3u * out_stride] = f_acc3;
    } else {
        G_PTR(uint16_t) __restrict__ out16 = reinterpret_cast<G_PTR(uint16_t)>(args.out_va);
        out16[row_off] = hix2_f2h_bits(f_acc0);
        if (n_m > 1u) out16[row_off + out_stride] = hix2_f2h_bits(f_acc1);
        if (n_m > 2u) out16[row_off + 2u * out_stride] = hix2_f2h_bits(f_acc2);
        if (n_m > 3u) out16[row_off + 3u * out_stride] = hix2_f2h_bits(f_acc3);
    }
}

template <uint32_t CtaSk>
__device__ __forceinline__ void hix2_iq4_gemv_a8_dispatch(const Hix2Iq4GemvA8Args& args) {
    if (args.m_tokens == 0u) return;
    G_CPTR(Hix2Iq4Desc) desc = reinterpret_cast<G_CPTR(Hix2Iq4Desc)>(args.desc_va);
    uint32_t m_base = 0u;
    uint32_t n_m = 1u;
    uint32_t x_tok0 = 0u;

    if (args.router_ids_va != 0ull) {
        const uint32_t pid = static_cast<uint32_t>(blockIdx.y);
        if (pid >= args.m_tokens) return;
        const int32_t raw_eid = reinterpret_cast<G_CPTR(int32_t)>(args.router_ids_va)[pid];
        const uint32_t eid = hix2_readfirst_u32(
            (args.expert_mod > 1u) ? (static_cast<uint32_t>(raw_eid) % args.expert_mod) : static_cast<uint32_t>(raw_eid));
        desc = desc + eid;
        m_base = pid;
        n_m = 1u;
        x_tok0 = (args.x_src_div > 1u) ? (pid / args.x_src_div) : pid;
    } else {
        m_base = static_cast<uint32_t>(blockIdx.y) * 4u;
        if (m_base >= args.m_tokens) return;
        const uint32_t rem = args.m_tokens - m_base;
        n_m = (rem < 4u) ? rem : 4u;
        x_tok0 = m_base;
    }

    const uint32_t kind = hix2_readfirst_u32(desc->kind);
    const bool use_slc = (hix2_readfirst_u32(args.use_slc) != 0u);
    if (use_slc) hix2_iq4_gemv_a8_impl<true, CtaSk>(args, desc, kind, m_base, n_m, x_tok0);
    else         hix2_iq4_gemv_a8_impl<false, CtaSk>(args, desc, kind, m_base, n_m, x_tok0);
}

extern "C" __global__ __launch_bounds__(64)
void hix2_iq4_gemv_a8(Hix2Iq4GemvA8Args args) {
    hix2_iq4_gemv_a8_dispatch<1u>(args);
}

extern "C" __global__ __launch_bounds__(256)
void hix2_iq4_gemv_a8_cta_sk4(Hix2Iq4GemvA8Args args) {
    hix2_iq4_gemv_a8_dispatch<4u>(args);
}

// ---------------------------------------------------------------------------
// 3. Prefill GEMM A8: BM=64, BN=64, BK=32, 256 threads (8 Wave32 waves)
//    RDNA2: v_dot4_i32_i8 (sdot4); RDNA3: v_wmma_i32_16x16x16_iu8_w32
// ---------------------------------------------------------------------------
extern "C" __global__ __launch_bounds__(256)
void hix2_iq4_gemm_a8(Hix2Iq4GemmA8Args args) {
    G_CPTR(Hix2Iq4Desc) desc = reinterpret_cast<G_CPTR(Hix2Iq4Desc)>(args.desc_va);
    const uint32_t r_total = hix2_readfirst_u32(desc->r_total);
    const uint32_t k_cols = hix2_readfirst_u32(desc->k_cols);
    const uint32_t kind = hix2_readfirst_u32(desc->kind);

    const uint32_t g = static_cast<uint32_t>(blockIdx.x);
    const uint32_t m_base = static_cast<uint32_t>(blockIdx.y) * 64u;
    if (g * 64u >= r_total || m_base >= args.m_tokens || k_cols == 0u) return;

    const uint32_t tid = static_cast<uint32_t>(threadIdx.x);
    const uint32_t wave = tid >> 5;
    const uint32_t lane = tid & 31u;
    const uint32_t w_m = wave >> 1; // 0..3 (16 tokens per wave)
    const uint32_t w_n = wave & 1u; // 0..1 (32 rows per wave)

    const uint32_t n_blk = k_cols >> 5;
    const uint32_t words_per_row = k_cols >> 3;
    const uint32_t n_sb = k_cols >> 8;

    G_CPTR(uint32_t) __restrict__ w_blk = reinterpret_cast<G_CPTR(uint32_t)>(desc->codes_va) +
        static_cast<uint64_t>(g) * words_per_row * 64u;
    G_CPTR(uint32_t) __restrict__ sc_ptr = reinterpret_cast<G_CPTR(uint32_t)>(desc->scales_va);
    G_CPTR(int8_t) __restrict__ x_i8 = reinterpret_cast<G_CPTR(int8_t)>(args.x_i8_va);
    G_CPTR(float) __restrict__ x_sc = reinterpret_cast<G_CPTR(float)>(args.x_sc_va);

    // 48 B padded row stride guarantees 16B alignment for uint4 / ds_read_b128 and low bank conflicts.
    __shared__ __attribute__((aligned(16))) int8_t x_lds[64][48];
    __shared__ float x_sc_lds[64];

    const uint32_t load_tm = tid >> 2;
    const uint32_t load_c4 = tid & 3u;
    const uint32_t load_tok = m_base + load_tm;
    const bool load_tok_valid = (load_tok < args.m_tokens);

    const uint32_t row = g * 64u + w_n * 32u + lane;
    const uint32_t rl = w_n * 32u + lane;

#if defined(HIX2_RDNA3)
    float f_lo[8];
    float f_hi[8];
    #pragma unroll
    for (int i = 0; i < 8; ++i) {
        f_lo[i] = 0.0f;
        f_hi[i] = 0.0f;
    }
    const uint32_t l16 = lane & 15u;
    const uint32_t m_wave_off = w_m * 16u;
#else
    float acc[16];
    #pragma unroll
    for (int tm = 0; tm < 16; ++tm) acc[tm] = 0.0f;
#endif

    for (uint32_t kb = 0u; kb < n_blk; ++kb) {
        uint2 xv = make_uint2(0u, 0u);
        if (load_tok_valid) {
            xv = *reinterpret_cast<G_CPTR(uint2)>(
                x_i8 + static_cast<uint64_t>(load_tok) * k_cols + kb * 32u + load_c4 * 8u);
        }
        *reinterpret_cast<uint2*>(&x_lds[load_tm][load_c4 * 8u]) = xv;
        if (tid < 64u) {
            const uint32_t tok_s = m_base + tid;
            x_sc_lds[tid] = (tok_s < args.m_tokens) ? x_sc[static_cast<uint64_t>(tok_s) * n_blk + kb] : 0.0f;
        }
        __syncthreads();

        const uint64_t base_w = static_cast<uint64_t>(kb) * 4u * 64u + rl;
        const uint32_t w0 = w_blk[base_w + 0u];
        const uint32_t w1 = w_blk[base_w + 64u];
        const uint32_t w2 = w_blk[base_w + 128u];
        const uint32_t w3 = w_blk[base_w + 192u];
        const float w_scale = hix2_iq4_block_wscale(sc_ptr, kind, g, kb, rl, n_blk, n_sb);

        uint32_t q_lo[4], q_hi[4];
        hix2_v5_unpack_i4_2(w0, HIX2_IQ4_CB0, HIX2_IQ4_CB1, HIX2_IQ4_CB2, HIX2_IQ4_CB3, q_lo[0], q_lo[1]);
        hix2_v5_unpack_i4_2(w1, HIX2_IQ4_CB0, HIX2_IQ4_CB1, HIX2_IQ4_CB2, HIX2_IQ4_CB3, q_lo[2], q_lo[3]);
        hix2_v5_unpack_i4_2(w2, HIX2_IQ4_CB0, HIX2_IQ4_CB1, HIX2_IQ4_CB2, HIX2_IQ4_CB3, q_hi[0], q_hi[1]);
        hix2_v5_unpack_i4_2(w3, HIX2_IQ4_CB0, HIX2_IQ4_CB1, HIX2_IQ4_CB2, HIX2_IQ4_CB3, q_hi[2], q_hi[3]);

#if defined(HIX2_RDNA3)
        const float w_sc_peer = hix2_shfl_xor_f32<16>(w_scale);
        const float w_sc_lo = (lane < 16u) ? w_scale : w_sc_peer;
        const float w_sc_hi = (lane < 16u) ? w_sc_peer : w_scale;

        hix2_i32x8 c_lo = hix2_i32x8{0, 0, 0, 0, 0, 0, 0, 0};
        hix2_i32x8 c_hi = hix2_i32x8{0, 0, 0, 0, 0, 0, 0, 0};

        {
            hix2_i32x4 b0_lo, b0_hi;
            hix2_wmma_split32_i8(q_lo, lane, b0_lo, b0_hi);
            const uint4 av0 = *reinterpret_cast<const uint4*>(&x_lds[m_wave_off + l16][0]);
            const hix2_i32x4 a0 = {
                static_cast<int>(av0.x), static_cast<int>(av0.y),
                static_cast<int>(av0.z), static_cast<int>(av0.w)};
            c_lo = hix2_wmma_i32_s8(a0, b0_lo, c_lo);
            c_hi = hix2_wmma_i32_s8(a0, b0_hi, c_hi);
        }
        {
            hix2_i32x4 b1_lo, b1_hi;
            hix2_wmma_split32_i8(q_hi, lane, b1_lo, b1_hi);
            const uint4 av1 = *reinterpret_cast<const uint4*>(&x_lds[m_wave_off + l16][16]);
            const hix2_i32x4 a1 = {
                static_cast<int>(av1.x), static_cast<int>(av1.y),
                static_cast<int>(av1.z), static_cast<int>(av1.w)};
            c_lo = hix2_wmma_i32_s8(a1, b1_lo, c_lo);
            c_hi = hix2_wmma_i32_s8(a1, b1_hi, c_hi);
        }

        #pragma unroll
        for (int i = 0; i < 8; ++i) {
            const uint32_t m_loc = static_cast<uint32_t>(hix2_wmma_row(static_cast<int>(lane), i));
            const float xm = x_sc_lds[m_wave_off + m_loc];
            f_lo[i] += static_cast<float>(c_lo[i]) * (w_sc_lo * xm);
            f_hi[i] += static_cast<float>(c_hi[i]) * (w_sc_hi * xm);
        }
#else
        #pragma unroll
        for (int tm = 0; tm < 16; ++tm) {
            const uint32_t l_tm = w_m * 16u + static_cast<uint32_t>(tm);
            const uint4 x0 = *reinterpret_cast<const uint4*>(&x_lds[l_tm][0]);
            const uint4 x1 = *reinterpret_cast<const uint4*>(&x_lds[l_tm][16]);
            int32_t dot = 0;
            dot = sdot4_i8(static_cast<int32_t>(q_lo[0]), static_cast<int32_t>(x0.x), dot);
            dot = sdot4_i8(static_cast<int32_t>(q_lo[1]), static_cast<int32_t>(x0.y), dot);
            dot = sdot4_i8(static_cast<int32_t>(q_lo[2]), static_cast<int32_t>(x0.z), dot);
            dot = sdot4_i8(static_cast<int32_t>(q_lo[3]), static_cast<int32_t>(x0.w), dot);
            dot = sdot4_i8(static_cast<int32_t>(q_hi[0]), static_cast<int32_t>(x1.x), dot);
            dot = sdot4_i8(static_cast<int32_t>(q_hi[1]), static_cast<int32_t>(x1.y), dot);
            dot = sdot4_i8(static_cast<int32_t>(q_hi[2]), static_cast<int32_t>(x1.z), dot);
            dot = sdot4_i8(static_cast<int32_t>(q_hi[3]), static_cast<int32_t>(x1.w), dot);
            acc[tm] += static_cast<float>(dot) * (w_scale * x_sc_lds[l_tm]);
            __builtin_amdgcn_sched_barrier(0);
        }
#endif
        __syncthreads();
    }

    const uint64_t out_stride = static_cast<uint64_t>(args.out_stride);
#if defined(HIX2_RDNA3)
    const uint32_t col16 = static_cast<uint32_t>(hix2_wmma_col(static_cast<int>(lane)));
    const uint32_t row0 = g * 64u + w_n * 32u + col16;
    const uint32_t row1 = row0 + 16u;
    const bool valid0 = (row0 < r_total);
    const bool valid1 = (row1 < r_total);

    if (args.out_f32 != 0u) {
        G_PTR(float) __restrict__ out32 = reinterpret_cast<G_PTR(float)>(args.out_va);
        #pragma unroll
        for (int i = 0; i < 8; ++i) {
            const uint32_t tok = m_base + m_wave_off + static_cast<uint32_t>(hix2_wmma_row(static_cast<int>(lane), i));
            if (tok < args.m_tokens) {
                const uint64_t roff = static_cast<uint64_t>(tok) * out_stride;
                if (valid0) out32[roff + row0] = f_lo[i];
                if (valid1) out32[roff + row1] = f_hi[i];
            }
        }
    } else {
        G_PTR(uint16_t) __restrict__ out16 = reinterpret_cast<G_PTR(uint16_t)>(args.out_va);
        #pragma unroll
        for (int i = 0; i < 8; ++i) {
            const uint32_t tok = m_base + m_wave_off + static_cast<uint32_t>(hix2_wmma_row(static_cast<int>(lane), i));
            if (tok < args.m_tokens) {
                const uint64_t roff = static_cast<uint64_t>(tok) * out_stride;
                if (valid0) out16[roff + row0] = hix2_f2h_bits(f_lo[i]);
                if (valid1) out16[roff + row1] = hix2_f2h_bits(f_hi[i]);
            }
        }
    }
#else
    if (row >= r_total) return;
    if (args.out_f32 != 0u) {
        G_PTR(float) __restrict__ out32 = reinterpret_cast<G_PTR(float)>(args.out_va);
        #pragma unroll
        for (int tm = 0; tm < 16; ++tm) {
            const uint32_t tok = m_base + w_m * 16u + static_cast<uint32_t>(tm);
            if (tok < args.m_tokens) {
                out32[static_cast<uint64_t>(tok) * out_stride + row] = acc[tm];
            }
        }
    } else {
        G_PTR(uint16_t) __restrict__ out16 = reinterpret_cast<G_PTR(uint16_t)>(args.out_va);
        #pragma unroll
        for (int tm = 0; tm < 16; ++tm) {
            const uint32_t tok = m_base + w_m * 16u + static_cast<uint32_t>(tm);
            if (tok < args.m_tokens) {
                out16[static_cast<uint64_t>(tok) * out_stride + row] = hix2_f2h_bits(acc[tm]);
            }
        }
    }
#endif
}
