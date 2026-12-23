#pragma once
// HIX2-KIR HI2 v5.0 High-Occupancy Prefill GEMM (BM=64, BN=128, BK=128 / 32-word chunks).
// 256 threads (8 waves), 8x1 wave M-tiling (8 M-rows x 128 N-cols -> 32 int32 acc/thread),
// hybrid A-feed (lanes 0..15 readlane, lanes 16..31 swizzled s_a), bank-conflict-free
// lds_w[32][136] supporting R_GROUP=64 K-first mixed {2,3,4,8}-bit blocks, software-pipelined
// across 128-element K-chunks while keeping VGPRs <= 128 (8 waves/SIMD on RDNA1/2).

namespace hix2_kir {

template <bool SPLIT_K>
__device__ __forceinline__ void kir_hi2_v5_gemm_bm64_bn128_run(Hix2V5GemmA8Args args) {
    const bool is_routed = (args.cta_info_va != 0ull);
    uint32_t nb = static_cast<uint32_t>(blockIdx.x);
    uint32_t mb = static_cast<uint32_t>(blockIdx.y);
    const uint32_t gy = is_routed
        ? hix2_readfirst_u32(*reinterpret_cast<G_CPTR(uint32_t)>(args.num_ctas_va))
        : static_cast<uint32_t>(gridDim.y);
    if (mb >= gy) return;

    if constexpr (!SPLIT_K) {
        constexpr uint32_t kRastM = 8u;
        const uint32_t gx = static_cast<uint32_t>(gridDim.x);
        if (gx > 1u && gy > 1u) {
            const uint32_t lin = mb * gx + nb;
            const uint32_t per_grp = kRastM * gx;
            const uint32_t grp = lin / per_grp;
            const uint32_t in_grp = lin - grp * per_grp;
            const uint32_t m_grp = grp * kRastM;
            const uint32_t m_rem = gy - m_grp;
            const uint32_t m_width = (m_rem < kRastM) ? m_rem : kRastM;
            const uint32_t n_idx = in_grp / m_width;
            const uint32_t m_off = in_grp - n_idx * m_width;
            mb = m_grp + m_off;
            nb = (grp & 1u) ? (gx - 1u - n_idx) : n_idx;
        }
    }

    int32_t ci_start = 0;
    int32_t ci_count = 0;
    G_CPTR(Hix2Hi2V5Desc) desc = reinterpret_cast<G_CPTR(Hix2Hi2V5Desc)>(args.descs_va);
    if (is_routed) {
        const Hix2MoeCtaInfo ci = reinterpret_cast<G_CPTR(Hix2MoeCtaInfo)>(args.cta_info_va)[mb];
        if (ci.count <= 0 || ci.eid < 0) return;
        ci_start = static_cast<int32_t>(hix2_readfirst_u32(static_cast<uint32_t>(ci.start)));
        ci_count = static_cast<int32_t>(hix2_readfirst_u32(static_cast<uint32_t>(ci.count)));
        const uint32_t eid_u = hix2_readfirst_u32(static_cast<uint32_t>(ci.eid));
        desc = &desc[eid_u % args.expert_mod];
    } else {
        const uint32_t m_start = mb * 64u;
        if (m_start >= args.pairs) return;
        const uint32_t rem = args.pairs - m_start;
        ci_start = static_cast<int32_t>(hix2_readfirst_u32(m_start));
        ci_count = static_cast<int32_t>(hix2_readfirst_u32((rem < 64u) ? rem : 64u));
    }

    const uint32_t r_total = hix2_readfirst_u32(desc->r_total);
    const uint32_t k_cols = hix2_readfirst_u32(desc->k_cols);
    const uint32_t g_total = (r_total + 63u) >> 6;
    const uint32_t g0 = hix2_readfirst_u32(nb * 2u);
    if (g0 >= g_total || k_cols == 0u || (k_cols & 127u) != 0u) return;

    __shared__ alignas(16) uint32_t s_a[32][64];
    __shared__ alignas(16) uint32_t lds_w[32][136];
    __shared__ int32_t sh_id[64];
    __shared__ int32_t sh_xrow[64];
    __shared__ float sh_xsc[64];

    const uint32_t tid = static_cast<uint32_t>(threadIdx.x);
    const uint32_t wave = hix2_readfirst_u32(tid >> 5);
    const uint32_t lane = tid & 31u;

    G_CPTR(float) x_sc = reinterpret_cast<G_CPTR(float)>(args.x_sc_va);
    if (tid < 64u) {
        int32_t pid = -1;
        if (static_cast<int32_t>(tid) < ci_count) {
            pid = is_routed
                ? reinterpret_cast<G_CPTR(int32_t)>(args.sorted_ids_va)[ci_start + static_cast<int32_t>(tid)]
                : (ci_start + static_cast<int32_t>(tid));
        }
        const bool ok = (pid >= 0 && static_cast<uint32_t>(pid) < args.pairs);
        const int32_t xrow = ok
            ? static_cast<int32_t>((args.x_src_div > 1u) ? (static_cast<uint32_t>(pid) / args.x_src_div) : static_cast<uint32_t>(pid))
            : -1;
        sh_id[tid] = ok ? pid : -1;
        sh_xrow[tid] = xrow;
        sh_xsc[tid] = ok ? x_sc[xrow] : 0.0f;
    }
    __syncthreads();

    const bool w_act = (hix2_readfirst_u32(((wave * 8u) < static_cast<uint32_t>(ci_count)) ? 1u : 0u) != 0u);
    const int32_t atk = sh_xrow[wave * 8u + (lane >> 2)];
    G_CPTR(int8_t) __restrict__ a_row_ptr = (atk >= 0)
        ? (reinterpret_cast<G_CPTR(int8_t) __restrict__>(args.x_i8_va) + static_cast<int64_t>(atk) * k_cols)
        : nullptr;

    const uint32_t half_n = wave >> 2;
    const uint32_t w4 = wave & 3u;
    const uint32_t row_half = w4 >> 1;
    const uint32_t k_half = w4 & 1u;
    const uint32_t lr = row_half * 32u + lane;
    const uint32_t lds_row = half_n * 64u + lr;
    const uint32_t kw_base = k_half * 16u;
    const uint32_t my_g = g0 + half_n;
    const bool my_g_ok = (hix2_readfirst_u32((my_g < g_total) ? 1u : 0u) != 0u);
    const uint32_t my_nb = my_g_ok
        ? hix2_readfirst_u32(static_cast<uint32_t>(reinterpret_cast<G_CPTR(uint8_t)>(desc->block_nbits_va)[my_g]))
        : 8u;
    const uint32_t my_off = my_g_ok
        ? hix2_readfirst_u32(reinterpret_cast<G_CPTR(uint32_t)>(desc->block_off_va)[my_g])
        : 0u;
    G_CPTR(uint32_t) __restrict__ w_base = reinterpret_cast<G_CPTR(uint32_t) __restrict__>(desc->codes_va) + my_off;

    const uint32_t cb2 = hix2_readfirst_u32(desc->cb2_i8);
    const uint32_t cb3_pos = hix2_readfirst_u32(desc->cb3_i8_pos);
    const uint32_t cb3_neg = hix2_readfirst_u32(desc->cb3_i8_neg);
    const uint32_t cb4_0 = hix2_readfirst_u32(desc->cb4_i8[0]);
    const uint32_t cb4_1 = hix2_readfirst_u32(desc->cb4_i8[1]);
    const uint32_t cb4_2 = hix2_readfirst_u32(desc->cb4_i8[2]);
    const uint32_t cb4_3 = hix2_readfirst_u32(desc->cb4_i8[3]);

    int32_t acc[8][4];
    #pragma unroll
    for (int mi = 0; mi < 8; ++mi) {
        #pragma unroll
        for (int ni = 0; ni < 4; ++ni) acc[mi][ni] = 0;
    }

    auto load_a_regs_8 = [&](uint32_t kt_base, uint4& av0, uint4& av1) __attribute__((always_inline)) {
        if (a_row_ptr != nullptr) {
            uint32_t ln = lane;
            asm volatile("" : "+v"(ln));
            const uint32_t kt_a0 = kt_base + (ln & 3u);
            av0 = *reinterpret_cast<G_CPTR(uint4) __restrict__>(a_row_ptr + static_cast<int64_t>(kt_a0) * 16);
            av1 = *reinterpret_cast<G_CPTR(uint4) __restrict__>(a_row_ptr + static_cast<int64_t>(kt_a0 + 4u) * 16);
        } else {
            av0 = make_uint4(0u, 0u, 0u, 0u);
            av1 = make_uint4(0u, 0u, 0u, 0u);
        }
    };

    auto store_a_hi = [&](uint4 av0, uint4 av1) __attribute__((always_inline)) {
        uint32_t ln = lane;
        asm volatile("" : "+v"(ln));
        const uint32_t aseg = ln & 3u;
        const uint32_t ax = (wave * 8u + (ln >> 2)) ^ ((aseg & 2u) << 2);
        const uint32_t ak0 = aseg * 4u;
        const uint32_t ak1 = (aseg + 4u) * 4u;
        s_a[ak0 + 0u][ax] = av0.x;
        s_a[ak0 + 1u][ax] = av0.y;
        s_a[ak0 + 2u][ax] = av0.z;
        s_a[ak0 + 3u][ax] = av0.w;
        s_a[ak1 + 0u][ax] = av1.x;
        s_a[ak1 + 1u][ax] = av1.y;
        s_a[ak1 + 2u][ax] = av1.z;
        s_a[ak1 + 3u][ax] = av1.w;
    };

    auto load_w1 = [&](uint32_t wi_off) __attribute__((always_inline)) -> uint32_t {
        G_CPTR(uint32_t) __restrict__ p = w_base + static_cast<uint64_t>(wi_off) * 64ull + lr;
        return is_routed ? __builtin_nontemporal_load(p) : *p;
    };

    auto load_w4 = [&](uint32_t wi_off) __attribute__((always_inline)) -> uint4 {
        return make_uint4(
            load_w1(wi_off + 0u),
            load_w1(wi_off + 1u),
            load_w1(wi_off + 2u),
            load_w1(wi_off + 3u));
    };

    auto load_w_chunk = [&](uint32_t kc, uint4& wb0, uint4& wb1, uint4& wb2, uint4& wb3) __attribute__((always_inline)) {
        if (!my_g_ok) return;
        if (my_nb == 8u) {
            const uint32_t wi = kc * 32u + k_half * 16u;
            wb0 = load_w4(wi + 0u);
            wb1 = load_w4(wi + 4u);
            wb2 = load_w4(wi + 8u);
            wb3 = load_w4(wi + 12u);
        } else if (my_nb == 4u) {
            const uint32_t wi = kc * 16u + k_half * 8u;
            wb0 = load_w4(wi + 0u);
            wb1 = load_w4(wi + 4u);
        } else if (my_nb == 3u) {
            const uint32_t wi = kc * 12u + k_half * 6u;
            wb0 = load_w4(wi + 0u);
            wb1.x = load_w1(wi + 4u);
            wb1.y = load_w1(wi + 5u);
        } else {
            const uint32_t wi = kc * 8u + k_half * 4u;
            wb0 = load_w4(wi + 0u);
        }
    };

    auto store_w_chunk = [&](uint4 wb0, uint4 wb1, uint4 wb2, uint4 wb3) __attribute__((always_inline)) {
        if (!my_g_ok) {
            #pragma unroll
            for (uint32_t j = 0u; j < 16u; ++j) {
                lds_w[kw_base + j][lds_row] = 0u;
            }
            return;
        }
        if (my_nb == 8u) {
            lds_w[kw_base + 0u][lds_row] = wb0.x;
            lds_w[kw_base + 1u][lds_row] = wb0.y;
            lds_w[kw_base + 2u][lds_row] = wb0.z;
            lds_w[kw_base + 3u][lds_row] = wb0.w;
            lds_w[kw_base + 4u][lds_row] = wb1.x;
            lds_w[kw_base + 5u][lds_row] = wb1.y;
            lds_w[kw_base + 6u][lds_row] = wb1.z;
            lds_w[kw_base + 7u][lds_row] = wb1.w;
            lds_w[kw_base + 8u][lds_row] = wb2.x;
            lds_w[kw_base + 9u][lds_row] = wb2.y;
            lds_w[kw_base + 10u][lds_row] = wb2.z;
            lds_w[kw_base + 11u][lds_row] = wb2.w;
            lds_w[kw_base + 12u][lds_row] = wb3.x;
            lds_w[kw_base + 13u][lds_row] = wb3.y;
            lds_w[kw_base + 14u][lds_row] = wb3.z;
            lds_w[kw_base + 15u][lds_row] = wb3.w;
        } else if (my_nb == 4u) {
            auto unpack2 = [&](uint32_t w, uint32_t koff) __attribute__((always_inline)) {
                uint32_t q0, q1;
                hi2_v5_unpack_i4_2(w, cb4_0, cb4_1, cb4_2, cb4_3, q0, q1);
                lds_w[kw_base + koff + 0u][lds_row] = q0;
                lds_w[kw_base + koff + 1u][lds_row] = q1;
            };
            unpack2(wb0.x, 0u);  unpack2(wb0.y, 2u);
            unpack2(wb0.z, 4u);  unpack2(wb0.w, 6u);
            unpack2(wb1.x, 8u);  unpack2(wb1.y, 10u);
            unpack2(wb1.z, 12u); unpack2(wb1.w, 14u);
        } else if (my_nb == 3u) {
            uint32_t q0[8], q1[8];
            hi2_v5_unpack_i3_8(wb0.x, wb0.y, wb0.z, cb3_pos, cb3_neg, q0);
            hi2_v5_unpack_i3_8(wb0.w, wb1.x, wb1.y, cb3_pos, cb3_neg, q1);
            #pragma unroll
            for (uint32_t j = 0u; j < 8u; ++j) {
                lds_w[kw_base + j][lds_row] = q0[j];
                lds_w[kw_base + 8u + j][lds_row] = q1[j];
            }
        } else {
            auto unpack4 = [&](uint32_t w, uint32_t koff) __attribute__((always_inline)) {
                uint32_t q[4];
                hi2_v5_unpack_i2_4(w, cb2, q);
                lds_w[kw_base + koff + 0u][lds_row] = q[0];
                lds_w[kw_base + koff + 1u][lds_row] = q[1];
                lds_w[kw_base + koff + 2u][lds_row] = q[2];
                lds_w[kw_base + koff + 3u][lds_row] = q[3];
            };
            unpack4(wb0.x, 0u);
            unpack4(wb0.y, 4u);
            unpack4(wb0.z, 8u);
            unpack4(wb0.w, 12u);
        }
    };

    auto sdot4_4x4 = [&](int row_off, uint4 bv, uint4 a_vec) __attribute__((always_inline)) {
        #pragma unroll
        for (int mi = 0; mi < 4; ++mi) {
            const uint32_t av_m = (mi == 0) ? a_vec.x : ((mi == 1) ? a_vec.y : ((mi == 2) ? a_vec.z : a_vec.w));
            acc[row_off + mi][0] = sdot4_i8(static_cast<int32_t>(bv.x), static_cast<int32_t>(av_m), acc[row_off + mi][0]);
            acc[row_off + mi][1] = sdot4_i8(static_cast<int32_t>(bv.y), static_cast<int32_t>(av_m), acc[row_off + mi][1]);
            acc[row_off + mi][2] = sdot4_i8(static_cast<int32_t>(bv.z), static_cast<int32_t>(av_m), acc[row_off + mi][2]);
            acc[row_off + mi][3] = sdot4_i8(static_cast<int32_t>(bv.w), static_cast<int32_t>(av_m), acc[row_off + mi][3]);
        }
    };

    const uint32_t c0_fast = lane * 4u;
    auto run_sdot_chunk_32_hybrid = [&](uint4 av0, uint4 av1) __attribute__((always_inline)) {
        const uint32_t m_hi = wave * 8u + 4u;
        auto run_word = [&](uint32_t av_w, uint32_t aseg_u, uint32_t kw) __attribute__((always_inline)) {
            const uint32_t sa_hi = m_hi ^ (kw & 8u);
            const uint4 bv = *reinterpret_cast<const uint4*>(&lds_w[kw][c0_fast]);
            const uint4 av_hi = *reinterpret_cast<const uint4*>(&s_a[kw][sa_hi]);
            uint32_t a_lo[4];
            #pragma unroll
            for (int r = 0; r < 4; ++r) {
                a_lo[r] = hix2_readfirst_u32(static_cast<uint32_t>(__builtin_amdgcn_readlane(
                    static_cast<int>(av_w), static_cast<int>((static_cast<uint32_t>(r) << 2) | aseg_u))));
            }
            #pragma unroll
            for (int r = 0; r < 4; ++r) {
                acc[r][0] = sdot4_i8(static_cast<int32_t>(a_lo[r]), static_cast<int32_t>(bv.x), acc[r][0]);
                acc[r][1] = sdot4_i8(static_cast<int32_t>(a_lo[r]), static_cast<int32_t>(bv.y), acc[r][1]);
                acc[r][2] = sdot4_i8(static_cast<int32_t>(a_lo[r]), static_cast<int32_t>(bv.z), acc[r][2]);
                acc[r][3] = sdot4_i8(static_cast<int32_t>(a_lo[r]), static_cast<int32_t>(bv.w), acc[r][3]);
            }
            sdot4_4x4(4, bv, av_hi);
        };
        auto run_half = [&](uint4 av, uint32_t kw_off) __attribute__((always_inline)) {
            #pragma unroll
            for (int aseg = 0; aseg < 4; ++aseg) {
                const uint32_t aseg_u = static_cast<uint32_t>(aseg);
                const uint32_t kw0 = kw_off + aseg_u * 4u;
                run_word(av.x, aseg_u, kw0 + 0u);
                run_word(av.y, aseg_u, kw0 + 1u);
                run_word(av.z, aseg_u, kw0 + 2u);
                run_word(av.w, aseg_u, kw0 + 3u);
            }
        };
        run_half(av0, 0u);
        run_half(av1, 16u);
    };

    const uint32_t n_kc = k_cols >> 7;
    const uint32_t sk = SPLIT_K ? hix2_readfirst_u32((args.split_k > 0u) ? args.split_k : 1u) : 1u;
    const uint32_t sk_idx = SPLIT_K ? static_cast<uint32_t>(blockIdx.z) : 0u;
    const uint32_t kc_lo = SPLIT_K ? ((n_kc * sk_idx) / sk) : 0u;
    const uint32_t kc_hi = SPLIT_K ? ((n_kc * (sk_idx + 1u)) / sk) : n_kc;

    if (kc_lo < kc_hi) {
        uint4 p_av0, p_av1;
        uint4 p_wb0 = make_uint4(0u, 0u, 0u, 0u);
        uint4 p_wb1 = make_uint4(0u, 0u, 0u, 0u);
        uint4 p_wb2 = make_uint4(0u, 0u, 0u, 0u);
        uint4 p_wb3 = make_uint4(0u, 0u, 0u, 0u);
        load_a_regs_8(kc_lo * 8u, p_av0, p_av1);
        load_w_chunk(kc_lo, p_wb0, p_wb1, p_wb2, p_wb3);
        #pragma nounroll
        for (uint32_t kc = kc_lo; kc < kc_hi; ++kc) {
            if (kc > kc_lo) __syncthreads();
            const uint4 cur_av0 = p_av0;
            const uint4 cur_av1 = p_av1;
            if (lane >= 16u && w_act) store_a_hi(cur_av0, cur_av1);
            store_w_chunk(p_wb0, p_wb1, p_wb2, p_wb3);
            __syncthreads();
            if (kc + 1u < kc_hi) {
                load_a_regs_8((kc + 1u) * 8u, p_av0, p_av1);
                load_w_chunk(kc + 1u, p_wb0, p_wb1, p_wb2, p_wb3);
            }
            if (w_act) run_sdot_chunk_32_hybrid(cur_av0, cur_av1);
        }
    }

    if (!w_act) return;
    const uint32_t row_a = nb * 128u + lane * 4u;
    if (row_a >= r_total) return;

    const int64_t out_stride = static_cast<int64_t>(args.out_stride);
    const uint32_t m_off0 = wave * 8u;
    const bool vec4_a = (row_a + 3u < r_total);

    if constexpr (SPLIT_K) {
        G_PTR(int32_t) part = reinterpret_cast<G_PTR(int32_t)>(args.out_va) +
            static_cast<int64_t>(sk_idx) * static_cast<int64_t>(args.pairs) * out_stride;
        const bool vec_aligned = ((args.out_stride & 3u) == 0u) && ((args.out_va & 15ull) == 0ull);
        #pragma unroll
        for (int mi = 0; mi < 8; ++mi) {
            const int32_t pid = sh_id[m_off0 + static_cast<uint32_t>(mi)];
            if (pid >= 0) {
                const int64_t dst_row = static_cast<int64_t>(pid) * out_stride;
                if (vec_aligned && vec4_a) {
                    *reinterpret_cast<G_PTR(int4)>(part + dst_row + row_a) =
                        make_int4(acc[mi][0], acc[mi][1], acc[mi][2], acc[mi][3]);
                } else {
                    if (row_a + 0u < r_total) part[dst_row + row_a + 0u] = acc[mi][0];
                    if (row_a + 1u < r_total) part[dst_row + row_a + 1u] = acc[mi][1];
                    if (row_a + 2u < r_total) part[dst_row + row_a + 2u] = acc[mi][2];
                    if (row_a + 3u < r_total) part[dst_row + row_a + 3u] = acc[mi][3];
                }
            }
        }
        return;
    }

    G_CPTR(float) row_scale = reinterpret_cast<G_CPTR(float)>(desc->row_scale_va);
    float sc0 = 0.0f, sc1 = 0.0f, sc2 = 0.0f, sc3 = 0.0f;
    const bool rs_aligned = ((reinterpret_cast<uintptr_t>(row_scale) & 15ull) == 0ull);
    if (rs_aligned && vec4_a) {
        const float4 v = *reinterpret_cast<G_CPTR(float4)>(row_scale + row_a);
        sc0 = v.x; sc1 = v.y; sc2 = v.z; sc3 = v.w;
    } else {
        if (row_a + 0u < r_total) sc0 = row_scale[row_a + 0u];
        if (row_a + 1u < r_total) sc1 = row_scale[row_a + 1u];
        if (row_a + 2u < r_total) sc2 = row_scale[row_a + 2u];
        if (row_a + 3u < r_total) sc3 = row_scale[row_a + 3u];
    }

    if ((args.out_f32 & HIX2_V5_GEMM_OUT_F32_BIT) != 0u) {
        G_PTR(float) out_f32 = reinterpret_cast<G_PTR(float)>(args.out_va);
        const bool vec_aligned = ((args.out_stride & 3u) == 0u) && ((args.out_va & 15ull) == 0ull);
        #pragma unroll
        for (int mi = 0; mi < 8; ++mi) {
            const int32_t pid = sh_id[m_off0 + static_cast<uint32_t>(mi)];
            if (pid >= 0) {
                const float xm = sh_xsc[m_off0 + static_cast<uint32_t>(mi)];
                const int64_t dst_row = static_cast<int64_t>(pid) * out_stride;
                const float v0 = static_cast<float>(acc[mi][0]) * (sc0 * xm);
                const float v1 = static_cast<float>(acc[mi][1]) * (sc1 * xm);
                const float v2 = static_cast<float>(acc[mi][2]) * (sc2 * xm);
                const float v3 = static_cast<float>(acc[mi][3]) * (sc3 * xm);
                if (vec_aligned && vec4_a) {
                    *reinterpret_cast<G_PTR(float4)>(out_f32 + dst_row + row_a) = make_float4(v0, v1, v2, v3);
                } else {
                    if (row_a + 0u < r_total) out_f32[dst_row + row_a + 0u] = v0;
                    if (row_a + 1u < r_total) out_f32[dst_row + row_a + 1u] = v1;
                    if (row_a + 2u < r_total) out_f32[dst_row + row_a + 2u] = v2;
                    if (row_a + 3u < r_total) out_f32[dst_row + row_a + 3u] = v3;
                }
            }
        }
    } else {
        G_PTR(uint16_t) out_f16 = reinterpret_cast<G_PTR(uint16_t)>(args.out_va);
        const bool vec_aligned = ((args.out_stride & 3u) == 0u) && ((args.out_va & 7ull) == 0ull);
        #pragma unroll
        for (int mi = 0; mi < 8; ++mi) {
            const int32_t pid = sh_id[m_off0 + static_cast<uint32_t>(mi)];
            if (pid >= 0) {
                const float xm = sh_xsc[m_off0 + static_cast<uint32_t>(mi)];
                const int64_t dst_row = static_cast<int64_t>(pid) * out_stride;
                const uint16_t h0 = hi2_v5_scale_to_f16(acc[mi][0], sc0, xm);
                const uint16_t h1 = hi2_v5_scale_to_f16(acc[mi][1], sc1, xm);
                const uint16_t h2 = hi2_v5_scale_to_f16(acc[mi][2], sc2, xm);
                const uint16_t h3 = hi2_v5_scale_to_f16(acc[mi][3], sc3, xm);
                if (vec_aligned && vec4_a) {
                    const uint2 pk = make_uint2(
                        static_cast<uint32_t>(h0) | (static_cast<uint32_t>(h1) << 16),
                        static_cast<uint32_t>(h2) | (static_cast<uint32_t>(h3) << 16));
                    *reinterpret_cast<G_PTR(uint2)>(out_f16 + dst_row + row_a) = pk;
                } else {
                    if (row_a + 0u < r_total) out_f16[dst_row + row_a + 0u] = h0;
                    if (row_a + 1u < r_total) out_f16[dst_row + row_a + 1u] = h1;
                    if (row_a + 2u < r_total) out_f16[dst_row + row_a + 2u] = h2;
                    if (row_a + 3u < r_total) out_f16[dst_row + row_a + 3u] = h3;
                }
            }
        }
    }
}

} // namespace hix2_kir
