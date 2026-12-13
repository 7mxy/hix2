#include "hix2_fwht.h"
#define HIX2_V6_GENERIC_LANE_NOUNROLL 1
#include "hix2_hi2_v6.h"
#include "hix2_wmma.h"

struct Hix2V6UnrotOut128Args {
    uint64_t in_va;
    uint64_t out_va;
    uint64_t row_scale_va; /* float[n_cols], or 0 if already applied / !outer_svh */
    uint32_t m_tokens;
    uint32_t n_cols;
    uint32_t row_off;
    uint32_t seed;
    uint32_t is_f32;
    uint32_t out_stride;
};
static_assert(sizeof(Hix2V6UnrotOut128Args) == 48, "Hix2V6UnrotOut128Args size");

namespace {

template <bool HAS_BLK_SCALE>
struct V6RowAccum;

template <>
struct V6RowAccum<false> {
    int32_t acc[16];

    __device__ __forceinline__ void zero() {
        #pragma unroll
        for (int r = 0; r < 16; ++r) acc[r] = 0;
    }

    __device__ __forceinline__ void add_row(int r, int32_t r_acc, G_CPTR(uint16_t), int, int, int) {
        #pragma unroll
        for (int k = 0; k < 16; ++k) {
            if (r == k) acc[k] += r_acc;
        }
    }

    __device__ __forceinline__ float reduce(uint32_t lane) const {
        int32_t my_row = 0;
        #pragma unroll
        for (int r = 0; r < 16; ++r) {
            int32_t v = acc[r];
            v += hix2_shfl_xor_i32<16>(v);
            v += hix2_shfl_xor_i32<8>(v);
            v += hix2_shfl_xor_i32<4>(v);
            v += hix2_shfl_xor_i32<2>(v);
            v += hix2_shfl_xor_i32<1>(v);
            if (lane == static_cast<uint32_t>(r)) my_row = v;
        }
        return static_cast<float>(my_row);
    }
};

template <>
struct V6RowAccum<true> {
    float acc[16];

    __device__ __forceinline__ void zero() {
        #pragma unroll
        for (int r = 0; r < 16; ++r) acc[r] = 0.0f;
    }

    __device__ __forceinline__ void add_row(int r, int32_t r_acc, G_CPTR(uint16_t) blk_scale, int rt, int n_blk_k, int b) {
        const float bs = hix2_h_bits2f(blk_scale[(static_cast<size_t>(rt) * 16 + r) * n_blk_k + b]);
        const float fr = static_cast<float>(r_acc) * bs;
        #pragma unroll
        for (int k = 0; k < 16; ++k) {
            if (r == k) acc[k] += fr;
        }
    }

    __device__ __forceinline__ float reduce(uint32_t lane) const {
        float my_row = 0.0f;
        #pragma unroll
        for (int r = 0; r < 16; ++r) {
            const float v = hix2_wave_sum_f32(acc[r]);
            if (lane == static_cast<uint32_t>(r)) my_row = v;
        }
        return my_row;
    }
};

struct V6HalfAccum {
    float4 a0;
    float4 a1;

    __device__ __forceinline__ void zero() {
        a0 = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        a1 = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    }

    __device__ __forceinline__ void add_row(
        int r,
        int32_t r_acc,
        G_CPTR(uint16_t) blk_scale,
        int rt,
        int half,
        int n_blk_k,
        int b,
        bool blk_per_kt) {
        const float bs = blk_per_kt
            ? hix2_h_bits2f(blk_scale[(static_cast<size_t>(rt) * 16 + half * 8 + r) * n_blk_k + b])
            : 1.0f;
        const float fr = static_cast<float>(r_acc) * bs;
        a0.x += (r == 0) ? fr : 0.0f;
        a0.y += (r == 1) ? fr : 0.0f;
        a0.z += (r == 2) ? fr : 0.0f;
        a0.w += (r == 3) ? fr : 0.0f;
        a1.x += (r == 4) ? fr : 0.0f;
        a1.y += (r == 5) ? fr : 0.0f;
        a1.z += (r == 6) ? fr : 0.0f;
        a1.w += (r == 7) ? fr : 0.0f;
    }

    __device__ __forceinline__ float reduce(uint32_t lane) const {
        float my_row = 0.0f;
        const float v0 = hix2_wave_sum_f32(a0.x); if (lane == 0u) my_row = v0;
        const float v1 = hix2_wave_sum_f32(a0.y); if (lane == 1u) my_row = v1;
        const float v2 = hix2_wave_sum_f32(a0.z); if (lane == 2u) my_row = v2;
        const float v3 = hix2_wave_sum_f32(a0.w); if (lane == 3u) my_row = v3;
        const float v4 = hix2_wave_sum_f32(a1.x); if (lane == 4u) my_row = v4;
        const float v5 = hix2_wave_sum_f32(a1.y); if (lane == 5u) my_row = v5;
        const float v6 = hix2_wave_sum_f32(a1.z); if (lane == 6u) my_row = v6;
        const float v7 = hix2_wave_sum_f32(a1.w); if (lane == 7u) my_row = v7;
        return my_row;
    }
};

template <int ROWS>
__device__ __forceinline__ void decode_slice_to_lds_soa(
    G_CPTR(Hix2Hi2V6Desc) desc,
    int rt,
    int kt,
    int n_kt,
    int slice_idx,
    uint32_t* lds_t_ptr,
    int lds_stride) {
    hix2_v6_visit_slice_soa<ROWS, false>(desc, rt, kt, n_kt, slice_idx,
        [&](int r_sub, uint32_t q0, uint32_t q1, uint32_t q2, uint32_t q3) {
            uint32_t* dst = lds_t_ptr + r_sub * lds_stride;
            dst[0] = q0;
            dst[1] = q1;
            dst[2] = q2;
            dst[3] = q3;
        });
}

#if defined(HIX2_RDNA3)
template <int BM, bool HAS_BLK_SCALE, bool SPLIT_K>
__device__ __forceinline__ void v6_gemm_a8_loop_rdna3(
    Hix2V5GemmA8Args args,
    G_CPTR(Hix2Hi2V6Desc) desc,
    bool is_routed,
    int32_t ci_count,
    int rt_base,
    int n_rt,
    int n_kt,
    int k,
    uint32_t (&lds_a)[2][BM][36],
    uint32_t (&lds_w)[2][64][36],
    const int32_t (&sh_id)[BM],
    const int32_t (&sh_xrow)[BM],
    const float (&sh_xsc)[BM]) {
    constexpr int kBK_KT = 8;
    constexpr int kLdsWStride = 36;
    const int tid = static_cast<int>(threadIdx.x);
    const int wave = tid >> 5;
    const uint32_t lane = static_cast<uint32_t>(tid & 31);
    const uint32_t l16 = lane & 15u;
    constexpr int kMTiles = BM / 16;
    const int n_m_tiles = (ci_count + 15) >> 4;
    const int total_rows = static_cast<int>(desc->r_total);
    const int col16 = hix2_wmma_col(static_cast<int>(lane));
    const int row0 = rt_base * 16 + wave * 16 + col16;
    const bool valid0 = (row0 < total_rows);

    G_CPTR(uint16_t) blk_scale = HAS_BLK_SCALE ? reinterpret_cast<G_CPTR(uint16_t)>(desc->blk_scale_va) : nullptr;
    const int tiles_per_blk = HAS_BLK_SCALE ? static_cast<int>(desc->blk_k / HIX2_HI2V6_TILE_W) : 0;
    const int n_blk_k = HAS_BLK_SCALE ? (n_kt / tiles_per_blk) : 0;

    const int n_chunks = (n_kt + kBK_KT - 1) / kBK_KT;
    int ck_start = 0;
    int ck_end = n_chunks;
    if constexpr (SPLIT_K) {
        const uint32_t bz = static_cast<uint32_t>(blockIdx.z);
        const uint32_t sk = (args.split_k > 1u) ? args.split_k : 1u;
        const int ck_per = (n_chunks + static_cast<int>(sk) - 1) / static_cast<int>(sk);
        ck_start = static_cast<int>(bz) * ck_per;
        const int cand = ck_start + ck_per;
        ck_end = (cand < n_chunks) ? cand : n_chunks;
    }
    const int kt_start = ck_start * kBK_KT;
    const int kt_end = (ck_end * kBK_KT < n_kt) ? (ck_end * kBK_KT) : n_kt;

    hix2_i32x8 acc[kMTiles];
    float facc[kMTiles][8];
    if constexpr (HAS_BLK_SCALE) {
        #pragma unroll
        for (int mi = 0; mi < kMTiles; ++mi) {
            acc[mi] = {0, 0, 0, 0, 0, 0, 0, 0};
            #pragma unroll
            for (int i = 0; i < 8; ++i) facc[mi][i] = 0.0f;
        }
    } else {
        #pragma unroll
        for (int mi = 0; mi < kMTiles; ++mi) acc[mi] = {0, 0, 0, 0, 0, 0, 0, 0};
    }

    const int a_iters = (ci_count * kBK_KT + 127) >> 7;
    G_CPTR(int8_t) x_i8 = reinterpret_cast<G_CPTR(int8_t)>(args.x_i8_va);

    auto load_buf = [&](int kt_base, int buf_idx) __attribute__((always_inline)) {
        for (int i = 0; i < a_iters; ++i) {
            const int idx = tid + i * 128;
            const int mr = idx >> 3;
            const int ch = idx & 7;
            if (mr < BM) {
                const int xrow = sh_xrow[mr];
                uint4 v = make_uint4(0u, 0u, 0u, 0u);
                if (xrow >= 0 && (kt_base + ch) < kt_end) {
                    v = *reinterpret_cast<G_CPTR(uint4)>(
                        x_i8 + static_cast<int64_t>(xrow) * k + (kt_base + ch) * 16);
                }
                *reinterpret_cast<uint4*>(&lds_a[buf_idx][mr][ch * 4]) = v;
            }
        }
        if (tid < 32) {
            const int r_loc = tid >> 3;
            const int kt_loc = tid & 7;
            const int rt_t = rt_base + r_loc;
            const int kt_t = kt_base + kt_loc;
            uint32_t* lds_t_ptr = &lds_w[buf_idx][r_loc * 16][kt_loc * 4];
            if (rt_t < n_rt && kt_t < kt_end) {
                decode_slice_to_lds_soa<16>(desc, rt_t, kt_t, n_kt, 0, lds_t_ptr, kLdsWStride);
            } else {
                #pragma unroll
                for (int r = 0; r < 16; ++r) {
                    uint32_t* d = lds_t_ptr + r * kLdsWStride;
                    d[0] = 0u;
                    d[1] = 0u;
                    d[2] = 0u;
                    d[3] = 0u;
                }
            }
        }
    };

    if (kt_start < kt_end) {
        load_buf(kt_start, 0);
        __syncthreads();
    }

    for (int kt_base = kt_start; kt_base < kt_end; kt_base += kBK_KT) {
        const int buf = ((kt_base - kt_start) >> 3) & 1;
        const int rem_kt = kt_end - kt_base;
        const int n_steps = (rem_kt < kBK_KT) ? rem_kt : kBK_KT;
        #pragma nounroll
        for (int step = 0; step < n_steps; ++step) {
            const uint4 wv0 = *reinterpret_cast<const uint4*>(&lds_w[buf][wave * 16 + l16][step * 4]);
            const hix2_i32x4 b0 = {static_cast<int>(wv0.x), static_cast<int>(wv0.y), static_cast<int>(wv0.z), static_cast<int>(wv0.w)};
            #pragma unroll
            for (int mi = 0; mi < kMTiles; ++mi) {
                if (kMTiles == 1 || mi < n_m_tiles) {
                    const uint4 av = *reinterpret_cast<const uint4*>(&lds_a[buf][mi * 16u + l16][step * 4]);
                    const hix2_i32x4 a_tile = {static_cast<int>(av.x), static_cast<int>(av.y), static_cast<int>(av.z), static_cast<int>(av.w)};
                    acc[mi] = hix2_wmma_i32_s8(a_tile, b0, acc[mi]);
                }
            }
        }
        if constexpr (HAS_BLK_SCALE) {
            const int blk_idx = hix2_v6_div_blk(kt_base, tiles_per_blk);
            const float bs0 = valid0 ? hix2_h_bits2f(blk_scale[static_cast<size_t>(row0) * n_blk_k + blk_idx]) : 0.0f;
            #pragma unroll
            for (int mi = 0; mi < kMTiles; ++mi) {
                if (kMTiles == 1 || mi < n_m_tiles) {
                    #pragma unroll
                    for (int i = 0; i < 8; ++i) facc[mi][i] += static_cast<float>(acc[mi][i]) * bs0;
                }
                acc[mi] = {0, 0, 0, 0, 0, 0, 0, 0};
            }
        }
        if (kt_base + kBK_KT < kt_end) {
            load_buf(kt_base + kBK_KT, buf ^ 1);
            __syncthreads();
        }
    }

    const bool apply_rs = (desc->flags & HIX2_HI2V6_FLAG_APPLY_RS) != 0u;
    G_CPTR(float) row_scale = reinterpret_cast<G_CPTR(float)>(desc->row_scale_va);
    const float sc0 = (apply_rs && (!SPLIT_K || is_routed) && valid0) ? row_scale[row0] : 1.0f;
    const int64_t out_stride = static_cast<int64_t>(args.out_stride);
    if constexpr (SPLIT_K) {
        G_PTR(float) part = reinterpret_cast<G_PTR(float)>(args.out_va)
            + static_cast<int64_t>(blockIdx.z) * static_cast<int64_t>(args.pairs) * out_stride;
        #pragma unroll
        for (int mi = 0; mi < kMTiles; ++mi) {
            if (kMTiles == 1 || mi < n_m_tiles) {
                #pragma unroll
                for (int i = 0; i < 8; ++i) {
                    const int m = mi * 16 + hix2_wmma_row(static_cast<int>(lane), i);
                    const int32_t pid = sh_id[m];
                    if (pid >= 0 && valid0) {
                        const float v0 = HAS_BLK_SCALE ? facc[mi][i] : static_cast<float>(acc[mi][i]);
                        part[static_cast<int64_t>(pid) * out_stride + row0] = (is_routed && apply_rs) ? (v0 * sc0) : v0;
                    }
                }
            }
        }
    } else if (args.out_f32 != 0u) {
        G_PTR(float) out_f32 = reinterpret_cast<G_PTR(float)>(args.out_va);
        #pragma unroll
        for (int mi = 0; mi < kMTiles; ++mi) {
            if (kMTiles == 1 || mi < n_m_tiles) {
                #pragma unroll
                for (int i = 0; i < 8; ++i) {
                    const int m = mi * 16 + hix2_wmma_row(static_cast<int>(lane), i);
                    const int32_t pid = sh_id[m];
                    if (pid >= 0 && valid0) {
                        const float v0 = HAS_BLK_SCALE ? facc[mi][i] : static_cast<float>(acc[mi][i]);
                        out_f32[static_cast<int64_t>(pid) * out_stride + row0] = v0 * (sc0 * sh_xsc[m]);
                    }
                }
            }
        }
    } else {
        G_PTR(uint16_t) out_f16 = reinterpret_cast<G_PTR(uint16_t)>(args.out_va);
        #pragma unroll
        for (int mi = 0; mi < kMTiles; ++mi) {
            if (kMTiles == 1 || mi < n_m_tiles) {
                #pragma unroll
                for (int i = 0; i < 8; ++i) {
                    const int m = mi * 16 + hix2_wmma_row(static_cast<int>(lane), i);
                    const int32_t pid = sh_id[m];
                    if (pid >= 0 && valid0) {
                        const float v0 = HAS_BLK_SCALE ? facc[mi][i] : static_cast<float>(acc[mi][i]);
                        out_f16[static_cast<int64_t>(pid) * out_stride + row0] = hix2_f2h_bits(v0 * (sc0 * sh_xsc[m]));
                    }
                }
            }
        }
    }
}
#else
__device__ __forceinline__ void v6_gemm_decode_coop(
    G_CPTR(Hix2Hi2V6Desc) desc,
    G_CPTR(uint32_t) tile_ptr,
    int cid_t,
    bool has_cb3,
    uint32_t lane,
    uint32_t& q0_out,
    uint32_t& q1_out) {
    hix2_v6_decode_tile_coop_w32_fn<false>(
        [&]() __attribute__((always_inline)) { return desc; },
        has_cb3, tile_ptr, cid_t, lane, q0_out, q1_out);
}

__device__ __forceinline__ void v6_gemm_decode_coop_pre(
    G_CPTR(Hix2Hi2V6Desc) desc,
    G_CPTR(uint32_t) tile_ptr,
    int cid_t,
    bool has_cb3,
    uint32_t lane,
    uint32_t w_lo,
    uint32_t& q0_out,
    uint32_t& q1_out) {
    hix2_v6_decode_tile_coop_w32_pre_fn<false>(
        [&]() __attribute__((always_inline)) { return desc; },
        has_cb3, tile_ptr, cid_t, lane, w_lo, q0_out, q1_out);
}

template <bool PRELOAD_WHI = false, int MAX_BATCH = 4, typename ConsumeFn>
__device__ __forceinline__ void v6_coop_decode_batch4(
    G_CPTR(Hix2Hi2V6Desc) desc,
    G_CPTR(uint32_t) codes,
    bool has_cb3,
    uint32_t lane,
    uint32_t toff_lane,
    uint32_t tcid_lane,
    int kb,
    int b_cnt,
    ConsumeFn&& consume) {
    auto issue_w = [&](int t, uint32_t& toff_o, int& cid_o, uint32_t& wlo_o, uint32_t& whi_o) __attribute__((always_inline)) {
        toff_o = hix2_readfirst_u32(hix2_v6_shfl_u32(toff_lane, static_cast<uint32_t>(kb + t)));
        cid_o = static_cast<int>(hix2_readfirst_u32(hix2_v6_shfl_u32(tcid_lane, static_cast<uint32_t>(kb + t))));
        const uint32_t nw_p = (cid_o == 20) ? 26u
            : ((cid_o == 18 && !has_cb3) ? 30u
            : ((cid_o == 9 || cid_o == 10 || cid_o == 25 || cid_o == 27) ? 32u : 0u));
        wlo_o = (lane < nw_p) ? codes[toff_o + lane] : 0u;
        if constexpr (PRELOAD_WHI) {
            const uint32_t nw_hi = (cid_o == 10) ? 2u : ((cid_o == 25) ? 8u : ((cid_o == 27) ? 10u : 0u));
            whi_o = (lane < nw_hi) ? codes[toff_o + 32u + lane] : 0u;
        }
    };
    uint32_t to0 = 0u, to1 = 0u, to2 = 0u, to3 = 0u;
    int c0 = 0, c1 = 0, c2 = 0, c3 = 0;
    uint32_t w0 = 0u, w1 = 0u, w2 = 0u, w3 = 0u;
    uint32_t wh0 = 0u, wh1 = 0u, wh2 = 0u, wh3 = 0u;
    issue_w(0, to0, c0, w0, wh0);
    if (b_cnt > 1) issue_w(1, to1, c1, w1, wh1);
    if constexpr (MAX_BATCH > 2) {
        if (b_cnt > 2) issue_w(2, to2, c2, w2, wh2);
        if (b_cnt > 3) issue_w(3, to3, c3, w3, wh3);
    }
    #pragma nounroll
    for (int t = 0; t < b_cnt; ++t) {
        const uint32_t toff = (MAX_BATCH > 2)
            ? ((t == 0) ? to0 : ((t == 1) ? to1 : ((t == 2) ? to2 : to3)))
            : ((t == 0) ? to0 : to1);
        const int cid_t = (MAX_BATCH > 2)
            ? ((t == 0) ? c0 : ((t == 1) ? c1 : ((t == 2) ? c2 : c3)))
            : ((t == 0) ? c0 : c1);
        const uint32_t w_lo = (MAX_BATCH > 2)
            ? ((t == 0) ? w0 : ((t == 1) ? w1 : ((t == 2) ? w2 : w3)))
            : ((t == 0) ? w0 : w1);
        uint32_t q0 = 0u, q1 = 0u;
        if constexpr (PRELOAD_WHI) {
            const uint32_t w_hi = (MAX_BATCH > 2)
                ? ((t == 0) ? wh0 : ((t == 1) ? wh1 : ((t == 2) ? wh2 : wh3)))
                : ((t == 0) ? wh0 : wh1);
            hix2_v6_decode_tile_coop_w32_pre_whi_fn<false>(
                [&]() __attribute__((always_inline)) { return desc; },
                has_cb3, codes + toff, cid_t, lane, w_lo, w_hi, q0, q1);
        } else {
            v6_gemm_decode_coop_pre(desc, codes + toff, cid_t, has_cb3, lane, w_lo, q0, q1);
        }
        consume(t, q0, q1);
    }
}

template <int BM, bool HAS_BLK_SCALE, bool SPLIT_K>
__device__ __forceinline__ void v6_gemm_a8_loop(
    Hix2V5GemmA8Args args,
    G_CPTR(Hix2Hi2V6Desc) desc,
    bool is_routed,
    int32_t ci_count,
    int rt_base,
    int n_rt,
    int n_kt,
    int k,
    uint32_t (&lds_a)[BM][36],
    uint32_t (&lds_w)[32][72],
    const int32_t (&sh_id)[BM],
    const int32_t (&sh_xrow)[BM],
    const float (&sh_xsc)[BM]) {
    constexpr int kBK_KT = 8;
    constexpr int kNT = (BM == 64) ? 128 : 64;
    constexpr int kTwCount = kNT >> 4;
    constexpr int kRowsPerTw = BM / kTwCount;
    constexpr int kWSliceRows = (kNT == 128) ? 4 : 8;
    constexpr int kWaves = kNT >> 5;
    constexpr int kRtPerWave = 4 / kWaves;

    const int tid = static_cast<int>(threadIdx.x);
    const int wave = tid >> 5;
    const uint32_t lane = static_cast<uint32_t>(tid & 31);
    const int tw = tid >> 4;
    const int tc = tid & 15;
    const int row0 = rt_base * 16 + tc * 4;
    const int total_rows = static_cast<int>(__builtin_amdgcn_readfirstlane(desc->r_total));
    const bool is_soa = ((desc->flags & HIX2_HI2V6_FLAG_SOA) != 0u);
    const bool has_cb3 = ((desc->flags & HIX2_HI2V6_FLAG_HAS_CB3) != 0u);
    const int ucid = static_cast<int>(__builtin_amdgcn_readfirstlane(desc->uniform_cid));

    G_CPTR(uint16_t) blk_scale = HAS_BLK_SCALE ? reinterpret_cast<G_CPTR(uint16_t)>(desc->blk_scale_va) : nullptr;
    const int tiles_per_blk = HAS_BLK_SCALE ? static_cast<int>(desc->blk_k / HIX2_HI2V6_TILE_W) : 0;
    const int n_blk_k = (HAS_BLK_SCALE && tiles_per_blk > 0) ? ((n_kt + tiles_per_blk - 1) / tiles_per_blk) : 0;

    const int n_chunks = (n_kt + kBK_KT - 1) / kBK_KT;
    int ck_start = 0;
    int ck_end = n_chunks;
    if constexpr (SPLIT_K) {
        const uint32_t bz = static_cast<uint32_t>(blockIdx.z);
        const uint32_t sk = (args.split_k > 1u) ? args.split_k : 1u;
        const int ck_per = (n_chunks + static_cast<int>(sk) - 1) / static_cast<int>(sk);
        ck_start = static_cast<int>(bz) * ck_per;
        const int cand = ck_start + ck_per;
        ck_end = (cand < n_chunks) ? cand : n_chunks;
    }
    const int kt_start = ck_start * kBK_KT;
    const int kt_end = (ck_end * kBK_KT < n_kt) ? (ck_end * kBK_KT) : n_kt;

    union {
        int32_t i[kRowsPerTw][4];
        float f[kRowsPerTw][4];
    } main_acc;
    int32_t blk_acc[kRowsPerTw][4];
    if constexpr (HAS_BLK_SCALE) {
        #pragma unroll
        for (int mi = 0; mi < kRowsPerTw; ++mi) {
            #pragma unroll
            for (int j = 0; j < 4; ++j) {
                main_acc.f[mi][j] = 0.0f;
                blk_acc[mi][j] = 0;
            }
        }
    } else {
        #pragma unroll
        for (int mi = 0; mi < kRowsPerTw; ++mi) {
            #pragma unroll
            for (int j = 0; j < 4; ++j) main_acc.i[mi][j] = 0;
        }
    }

    struct SoaVec4Tag { char x[3]; };
    struct SoaTagT { char x[2]; };
    struct SoaTagF { char x[1]; };
    const int nrg = (ci_count + kRowsPerTw - 1) / kRowsPerTw;
    const int a_iters = (nrg * kRowsPerTw * 8 + kNT - 1) / kNT;
    G_CPTR(int8_t) x_i8 = reinterpret_cast<G_CPTR(int8_t)>(args.x_i8_va);
    G_CPTR(uint32_t) codes = reinterpret_cast<G_CPTR(uint32_t)>(desc->codes_va);
    G_CPTR(uint32_t) tile_off = is_soa ? nullptr : reinterpret_cast<G_CPTR(uint32_t)>(desc->tile_off_va);
    G_CPTR(uint8_t) tile_cid = is_soa ? nullptr : reinterpret_cast<G_CPTR(uint8_t)>(desc->tile_cid_va);

    auto run_kt_loop = [&](auto is_soa_tag) __attribute__((always_inline)) {
        constexpr int kTagKind = static_cast<int>(sizeof(decltype(is_soa_tag)));
        constexpr bool kSoaVec4 = (kTagKind == 3);
        constexpr bool kSoa = (kTagKind == 2);

        #pragma nounroll
        for (int kt_base = kt_start; kt_base < kt_end; kt_base += kBK_KT) {
            for (int i = 0; i < a_iters; ++i) {
                const int idx = tid + i * kNT;
                const int mr = idx >> 3;
                const int ch = idx & 7;
                if (mr < BM) {
                    const int xrow = sh_xrow[mr];
                    uint4 v = make_uint4(0u, 0u, 0u, 0u);
                    if (xrow >= 0 && (kt_base + ch) < kt_end) {
                        v = *reinterpret_cast<G_CPTR(uint4)>(
                            x_i8 + static_cast<int64_t>(xrow) * k + (kt_base + ch) * 16);
                    }
                    *reinterpret_cast<uint4*>(&lds_a[mr][ch * 4]) = v;
                }
            }

            const int rem_kt = kt_end - kt_base;
            const int n_tiles_load = (rem_kt < kBK_KT) ? rem_kt : kBK_KT;
            if constexpr (kSoaVec4) {
                if (n_tiles_load == 8) {
                    uint32_t ln = lane;
                    asm volatile("" : "+v"(ln));
                    const uint32_t lane_k = ln & 1u;
                    const uint32_t lane_w = ln >> 1;
                    const uint32_t n_kt_u = static_cast<uint32_t>(n_kt);
                    const uint32_t iter_stride = 16u * n_kt_u;
                    const uint32_t lane_off = lane_w * n_kt_u + static_cast<uint32_t>(kt_base) + lane_k * 4u;
                    const int kw_base = static_cast<int>(lane_k * 16u + (lane_w & 3u));
                    #pragma unroll
                    for (int rw = 0; rw < kRtPerWave; ++rw) {
                        const int r_loc = wave * kRtPerWave + rw;
                        const int rt_t = rt_base + r_loc;
                        if (rt_t < n_rt) {
                            G_CPTR(uint32_t) base_ptr = codes + static_cast<size_t>(rt_t) * 64ull * n_kt_u + lane_off;
                            const int row_base = r_loc * 16 + static_cast<int>(lane_w >> 2);
                            auto store_u4 = [&](int iter, uint4 v) __attribute__((always_inline)) {
                                const int col = row_base + iter * 4;
                                lds_w[kw_base + 0][col] = v.x;
                                lds_w[kw_base + 4][col] = v.y;
                                lds_w[kw_base + 8][col] = v.z;
                                lds_w[kw_base + 12][col] = v.w;
                            };
                            const uint4 v0 = *reinterpret_cast<G_CPTR(uint4)>(base_ptr + 0u * iter_stride);
                            const uint4 v1 = *reinterpret_cast<G_CPTR(uint4)>(base_ptr + 1u * iter_stride);
                            store_u4(0, v0);
                            store_u4(1, v1);
                            const uint4 v2 = *reinterpret_cast<G_CPTR(uint4)>(base_ptr + 2u * iter_stride);
                            const uint4 v3 = *reinterpret_cast<G_CPTR(uint4)>(base_ptr + 3u * iter_stride);
                            store_u4(2, v2);
                            store_u4(3, v3);
                        }
                    }
                } else {
                    const int r_loc = tid >> 4;
                    const int kt_loc = (tid >> 1) & 7;
                    const int w_slice = tid & 1;
                    const int rt_t = rt_base + r_loc;
                    const int kt_t = kt_base + kt_loc;
                    if (rt_t < n_rt && kt_t < kt_end) {
                        constexpr int kSub4 = kWSliceRows >> 2;
                        #pragma nounroll
                        for (int sh = 0; sh < kSub4; ++sh) {
                            const int s4 = w_slice * kSub4 + sh;
                            auto store_w4 = [&](int r_sub, uint32_t q0, uint32_t q1, uint32_t q2, uint32_t q3) {
                                const int row = r_loc * 16 + s4 * 4 + r_sub;
                                const int kw0 = kt_loc * 4;
                                lds_w[kw0 + 0][row] = q0;
                                lds_w[kw0 + 1][row] = q1;
                                lds_w[kw0 + 2][row] = q2;
                                lds_w[kw0 + 3][row] = q3;
                            };
                            hix2_v6_visit_plain8_slice<4, false>(codes, rt_t, kt_t, n_kt, s4, store_w4);
                        }
                    }
                }
            } else if constexpr (kSoa) {
                const int r_loc = (kNT == 128) ? (tid >> 5) : (tid >> 4);
                const int kt_loc = (kNT == 128) ? ((tid >> 2) & 7) : ((tid >> 1) & 7);
                const int w_slice = (kNT == 128) ? (tid & 3) : (tid & 1);
                const int rt_t = rt_base + r_loc;
                const int kt_t = kt_base + kt_loc;
                if (rt_t < n_rt && kt_t < kt_end) {
                    constexpr int kSub4 = kWSliceRows >> 2;
                    #pragma nounroll
                    for (int sh = 0; sh < kSub4; ++sh) {
                        const int s4 = w_slice * kSub4 + sh;
                        auto store_w4 = [&](int r_sub, uint32_t q0, uint32_t q1, uint32_t q2, uint32_t q3) {
                            const int row = r_loc * 16 + s4 * 4 + r_sub;
                            const int kw0 = kt_loc * 4;
                            lds_w[kw0 + 0][row] = q0;
                            lds_w[kw0 + 1][row] = q1;
                            lds_w[kw0 + 2][row] = q2;
                            lds_w[kw0 + 3][row] = q3;
                        };
                        if (ucid == 23) {
                            hix2_v6_visit_plain8_slice<4, false>(codes, rt_t, kt_t, n_kt, s4, store_w4);
                        } else if (ucid == 9) {
                            hix2_v6_visit_cid9_slice<4, false>(codes, rt_t, kt_t, n_kt, s4, store_w4);
                        } else {
                            hix2_v6_visit_slice_soa<4, false, true>(desc, rt_t, kt_t, n_kt, s4, store_w4);
                        }
                    }
                }
            } else {
                #pragma nounroll
                for (int rw = 0; rw < kRtPerWave; ++rw) {
                    const int r_loc = wave * kRtPerWave + rw;
                    const int rt_t = rt_base + r_loc;
                    if (rt_t < n_rt) {
                        uint32_t toff_lane = 0u;
                        uint32_t tcid_lane = 0u;
                        if (static_cast<int>(lane) < n_tiles_load) {
                            const int tid_tile = rt_t * n_kt + kt_base + static_cast<int>(lane);
                            toff_lane = tile_off[tid_tile];
                            tcid_lane = static_cast<uint32_t>(tile_cid[tid_tile]);
                        }
                        #pragma nounroll
                        for (int kb = 0; kb < n_tiles_load; kb += 4) {
                            const int b_cnt = (n_tiles_load - kb < 4) ? (n_tiles_load - kb) : 4;
                            v6_coop_decode_batch4<false, 4>(
                                desc, codes, has_cb3, lane, toff_lane, tcid_lane, kb, b_cnt,
                                [&](int t, uint32_t q0, uint32_t q1) __attribute__((always_inline)) {
                                    const int kt_loc = kb + t;
                                    const int row = r_loc * 16 + static_cast<int>(lane >> 1);
                                    const int kw0 = kt_loc * 4 + static_cast<int>((lane & 1u) * 2u);
                                    lds_w[kw0 + 0][row] = q0;
                                    lds_w[kw0 + 1][row] = q1;
                                });
                        }
                    }
                }
            }
            __syncthreads();

            if (tw < nrg) {
                const int k_words = n_tiles_load * 4;
                const int r_off = tc * 4;
                const int m_off = tw * kRowsPerTw;

                auto run_sdot_range = [&](int kw_lo, int kw_hi, int32_t (&dst_acc)[kRowsPerTw][4]) __attribute__((always_inline)) {
                    if constexpr (BM == 64) {
                        #pragma nounroll
                        for (int kw = kw_lo; kw < kw_hi; kw += 2) {
                            const uint4 w0 = *reinterpret_cast<const uint4*>(&lds_w[kw + 0][r_off]);
                            const uint4 w1 = *reinterpret_cast<const uint4*>(&lds_w[kw + 1][r_off]);
                            #pragma unroll
                            for (int mi = 0; mi < kRowsPerTw; ++mi) {
                                const uint2 av = *reinterpret_cast<const uint2*>(&lds_a[m_off + mi][kw]);
                                dst_acc[mi][0] = hix2_v6_sdot4(w0.x, av.x, dst_acc[mi][0]);
                                dst_acc[mi][1] = hix2_v6_sdot4(w0.y, av.x, dst_acc[mi][1]);
                                dst_acc[mi][2] = hix2_v6_sdot4(w0.z, av.x, dst_acc[mi][2]);
                                dst_acc[mi][3] = hix2_v6_sdot4(w0.w, av.x, dst_acc[mi][3]);
                                dst_acc[mi][0] = hix2_v6_sdot4(w1.x, av.y, dst_acc[mi][0]);
                                dst_acc[mi][1] = hix2_v6_sdot4(w1.y, av.y, dst_acc[mi][1]);
                                dst_acc[mi][2] = hix2_v6_sdot4(w1.z, av.y, dst_acc[mi][2]);
                                dst_acc[mi][3] = hix2_v6_sdot4(w1.w, av.y, dst_acc[mi][3]);
                            }
                        }
                    } else {
                        #pragma nounroll
                        for (int kw = kw_lo; kw < kw_hi; ++kw) {
                            const uint4 w0 = *reinterpret_cast<const uint4*>(&lds_w[kw][r_off]);
                            #pragma unroll
                            for (int mi = 0; mi < kRowsPerTw; ++mi) {
                                const uint32_t av = lds_a[m_off + mi][kw];
                                dst_acc[mi][0] = hix2_v6_sdot4(w0.x, av, dst_acc[mi][0]);
                                dst_acc[mi][1] = hix2_v6_sdot4(w0.y, av, dst_acc[mi][1]);
                                dst_acc[mi][2] = hix2_v6_sdot4(w0.z, av, dst_acc[mi][2]);
                                dst_acc[mi][3] = hix2_v6_sdot4(w0.w, av, dst_acc[mi][3]);
                            }
                        }
                    }
                };
                if constexpr (HAS_BLK_SCALE) {
                    run_sdot_range(0, k_words, blk_acc);
                    const int blk_idx = hix2_v6_div_blk(kt_base, tiles_per_blk);
                    const bool blk_boundary = (kt_base + kBK_KT >= kt_end) ||
                        (tiles_per_blk <= kBK_KT) ||
                        (hix2_v6_div_blk(kt_base + kBK_KT, tiles_per_blk) != blk_idx);
                    if (blk_boundary && (row0 < total_rows)) {
                        G_CPTR(uint16_t) bsp = blk_scale + static_cast<size_t>(row0) * n_blk_k + blk_idx;
                        #pragma unroll
                        for (int j = 0; j < 4; ++j) {
                            const float bs = (row0 + j < total_rows) ? hix2_h_bits2f(bsp[static_cast<size_t>(j) * n_blk_k]) : 0.0f;
                            #pragma unroll
                            for (int mi = 0; mi < kRowsPerTw; ++mi) {
                                main_acc.f[mi][j] += static_cast<float>(blk_acc[mi][j]) * bs;
                                blk_acc[mi][j] = 0;
                            }
                        }
                    }
                } else {
                    run_sdot_range(0, k_words, main_acc.i);
                }
            }
            __syncthreads();
        }
    };
    if (is_soa) {
        if constexpr (BM == 16) {
            const bool vec4_ok = ((reinterpret_cast<uintptr_t>(codes) & 15ull) == 0ull) && ((n_kt & 3) == 0);
            if (ucid == 23 && vec4_ok) {
                run_kt_loop(SoaVec4Tag{});
            } else {
                run_kt_loop(SoaTagT{});
            }
        } else {
            run_kt_loop(SoaTagT{});
        }
    } else {
        run_kt_loop(SoaTagF{});
    }

    if (tw >= nrg || row0 >= total_rows) return;
    const bool apply_rs = (desc->flags & HIX2_HI2V6_FLAG_APPLY_RS) != 0u;
    G_CPTR(float) row_scale = reinterpret_cast<G_CPTR(float)>(desc->row_scale_va);
    float sc[4] = {1.0f, 1.0f, 1.0f, 1.0f};
    if (apply_rs && (!SPLIT_K || is_routed)) {
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            if (row0 + j < total_rows) sc[j] = row_scale[row0 + j];
        }
    }
    const int m_off = tw * kRowsPerTw;
    const int64_t out_stride = static_cast<int64_t>(args.out_stride);
    if constexpr (SPLIT_K) {
        G_PTR(float) part = reinterpret_cast<G_PTR(float)>(args.out_va)
            + static_cast<int64_t>(blockIdx.z) * static_cast<int64_t>(args.pairs) * out_stride;
        for (int mi = 0; mi < kRowsPerTw; ++mi) {
            const int pid = sh_id[m_off + mi];
            if (pid >= 0) {
                const int64_t dst_row = static_cast<int64_t>(pid) * out_stride + row0;
                #pragma unroll
                for (int j = 0; j < 4; ++j) {
                    if (row0 + j < total_rows) {
                        const float vj = HAS_BLK_SCALE ? main_acc.f[mi][j] : static_cast<float>(main_acc.i[mi][j]);
                        part[dst_row + j] = (is_routed && apply_rs) ? (vj * sc[j]) : vj;
                    }
                }
            }
        }
    } else if (args.out_f32 != 0u) {
        G_PTR(float) out_f32 = reinterpret_cast<G_PTR(float)>(args.out_va);
        for (int mi = 0; mi < kRowsPerTw; ++mi) {
            const int pid = sh_id[m_off + mi];
            if (pid >= 0) {
                const float xm = sh_xsc[m_off + mi];
                const int64_t dst_row = static_cast<int64_t>(pid) * out_stride + row0;
                #pragma unroll
                for (int j = 0; j < 4; ++j) {
                    if (row0 + j < total_rows) {
                        const float vj = HAS_BLK_SCALE ? main_acc.f[mi][j] : static_cast<float>(main_acc.i[mi][j]);
                        out_f32[dst_row + j] = vj * (sc[j] * xm);
                    }
                }
            }
        }
    } else {
        G_PTR(uint16_t) out_f16 = reinterpret_cast<G_PTR(uint16_t)>(args.out_va);
        for (int mi = 0; mi < kRowsPerTw; ++mi) {
            const int pid = sh_id[m_off + mi];
            if (pid >= 0) {
                const float xm = sh_xsc[m_off + mi];
                const int64_t dst_row = static_cast<int64_t>(pid) * out_stride + row0;
                #pragma unroll
                for (int j = 0; j < 4; ++j) {
                    if (row0 + j < total_rows) {
                        const float vj = HAS_BLK_SCALE ? main_acc.f[mi][j] : static_cast<float>(main_acc.i[mi][j]);
                        out_f16[dst_row + j] = hix2_f2h_bits(vj * (sc[j] * xm));
                    }
                }
            }
        }
    }
}
#endif

template <int BM, bool SPLIT_K>
__device__ __forceinline__ void v6_gemm_a8_impl(Hix2V5GemmA8Args args) {
    constexpr int kBN_RT = 4;
    constexpr int kLdsAStride = 36;
    constexpr int kLdsWStride = 36;

    const bool is_routed = (args.cta_info_va != 0ull);
    uint32_t bx = static_cast<uint32_t>(blockIdx.x);
    uint32_t by = static_cast<uint32_t>(blockIdx.y);
    if (!is_routed) {
        constexpr uint32_t kRastM = 4u;
        const uint32_t gx = static_cast<uint32_t>(gridDim.x);
        const uint32_t gy = static_cast<uint32_t>(gridDim.y);
        if (gx > kRastM && gy > 1u) {
            const uint32_t lin = by * gx + bx;
            const uint32_t per_grp = kRastM * gy;
            const uint32_t grp = lin / per_grp;
            const uint32_t in_grp = lin - grp * per_grp;
            const uint32_t m_grp = grp * kRastM;
            const uint32_t m_rem = gx - m_grp;
            const uint32_t m_width = (m_rem < kRastM) ? m_rem : kRastM;
            const uint32_t n_idx = in_grp / m_width;
            const uint32_t m_off = in_grp - n_idx * m_width;
            bx = m_grp + m_off;
            by = (grp & 1u) ? (gy - 1u - n_idx) : n_idx;
        }
    }

    int32_t ci_start = 0;
    int32_t ci_count = 0;
    G_CPTR(Hix2Hi2V6Desc) desc = reinterpret_cast<G_CPTR(Hix2Hi2V6Desc)>(args.descs_va);

    if (is_routed) {
        const uint32_t num_ctas = *reinterpret_cast<G_CPTR(uint32_t)>(args.num_ctas_va);
        if (bx >= num_ctas) return;
        const Hix2MoeCtaInfo ci = reinterpret_cast<G_CPTR(Hix2MoeCtaInfo)>(args.cta_info_va)[bx];
        if (ci.count <= 0 || ci.eid < 0) return;
        ci_start = static_cast<int32_t>(__builtin_amdgcn_readfirstlane(ci.start));
        ci_count = static_cast<int32_t>(__builtin_amdgcn_readfirstlane(ci.count));
        const uint32_t eid_u = hix2_readfirst_u32(static_cast<uint32_t>(ci.eid));
        desc = &desc[eid_u % args.expert_mod];
    } else {
        const uint32_t m_start = bx * static_cast<uint32_t>(BM);
        if (m_start >= args.pairs) return;
        const uint32_t rem = args.pairs - m_start;
        ci_start = static_cast<int32_t>(__builtin_amdgcn_readfirstlane(m_start));
        ci_count = static_cast<int32_t>(__builtin_amdgcn_readfirstlane((rem < static_cast<uint32_t>(BM)) ? rem : static_cast<uint32_t>(BM)));
    }

    const int n_rt = static_cast<int>(__builtin_amdgcn_readfirstlane(desc->r_total / HIX2_HI2V6_TILE_H));
    const int n_kt = static_cast<int>(__builtin_amdgcn_readfirstlane(desc->k_cols / HIX2_HI2V6_TILE_W));
    const int k = static_cast<int>(__builtin_amdgcn_readfirstlane(desc->k_cols));
    const int rt_base = static_cast<int>(__builtin_amdgcn_readfirstlane(static_cast<int>(by) * kBN_RT));
    if (rt_base >= n_rt) return;

#if defined(HIX2_RDNA3)
    __shared__ alignas(16) uint32_t lds_a[2][BM][kLdsAStride];
    __shared__ alignas(16) uint32_t lds_w[2][kBN_RT * 16][kLdsWStride];
#else
    __shared__ alignas(16) uint32_t lds_a[BM][kLdsAStride];
    __shared__ alignas(16) uint32_t lds_w[32][72];
    (void)kLdsWStride;
#endif
    __shared__ int32_t sh_id[BM];
    __shared__ int32_t sh_xrow[BM];
    __shared__ float sh_xsc[BM];

    const int tid = static_cast<int>(threadIdx.x);
    G_CPTR(float) x_sc = reinterpret_cast<G_CPTR(float)>(args.x_sc_va);
    if (tid < BM) {
        int32_t pid = -1;
        if (tid < ci_count) {
            pid = is_routed ? reinterpret_cast<G_CPTR(int32_t)>(args.sorted_ids_va)[ci_start + tid] : (ci_start + tid);
        }
        const bool ok = (pid >= 0 && static_cast<uint32_t>(pid) < args.pairs);
        const int32_t xrow = ok
            ? static_cast<int32_t>((args.x_src_div > 1u) ? (static_cast<uint32_t>(pid) / args.x_src_div) : static_cast<uint32_t>(pid))
            : -1;
        sh_id[tid] = ok ? pid : -1;
        sh_xrow[tid] = xrow;
        if constexpr (!SPLIT_K) {
            sh_xsc[tid] = ok ? x_sc[xrow] : 0.0f;
        }
    }
    __syncthreads();

#if defined(HIX2_RDNA3)
    if (desc->blk_scale_va != 0ull) {
        v6_gemm_a8_loop_rdna3<BM, true, SPLIT_K>(args, desc, is_routed, ci_count, rt_base, n_rt, n_kt, k, lds_a, lds_w, sh_id, sh_xrow, sh_xsc);
    } else {
        v6_gemm_a8_loop_rdna3<BM, false, SPLIT_K>(args, desc, is_routed, ci_count, rt_base, n_rt, n_kt, k, lds_a, lds_w, sh_id, sh_xrow, sh_xsc);
    }
#else
    if (desc->blk_scale_va != 0ull) {
        v6_gemm_a8_loop<BM, true, SPLIT_K>(args, desc, is_routed, ci_count, rt_base, n_rt, n_kt, k, lds_a, lds_w, sh_id, sh_xrow, sh_xsc);
        return;
    }
    v6_gemm_a8_loop<BM, false, SPLIT_K>(args, desc, is_routed, ci_count, rt_base, n_rt, n_kt, k, lds_a, lds_w, sh_id, sh_xrow, sh_xsc);
#endif
}

__device__ __forceinline__ void v6_lds_barrier() {
    asm volatile("s_waitcnt lgkmcnt(0)\n\ts_barrier" ::: "memory");
}

// 64x128x128 (BM=64, BN=128, BK=128) prefill & routed-MoE GEMM for Wave32 (256 threads / 8 waves).
// Transposed grid: blockIdx.x = nb (ceil(N/128)), blockIdx.y = mb (M-tile or cta_info index).
// Keeps only out[4][8] (32 VGPRs) live across chunks and scopes acc[4][8] (32 VGPRs) inside the
// compute phase so gfx1030 stays <=128 VGPRs (8 waves/SIMD, 0 spills, 0 scratch).
template <bool IS_PLAIN8_SOA>
__device__ __forceinline__ void v6_gemm_a8_bm64_bn128_impl(Hix2V5GemmA8Args args) {
    const bool is_routed = (args.cta_info_va != 0ull);
    uint32_t nb = static_cast<uint32_t>(blockIdx.x);
    uint32_t mb = static_cast<uint32_t>(blockIdx.y);
    int32_t ci_start = 0;
    int32_t ci_count = 0;
    G_CPTR(Hix2Hi2V6Desc) desc = reinterpret_cast<G_CPTR(Hix2Hi2V6Desc)>(args.descs_va);
    const uint32_t gy = is_routed
        ? hix2_readfirst_u32(*reinterpret_cast<G_CPTR(uint32_t)>(args.num_ctas_va))
        : static_cast<uint32_t>(gridDim.y);
    if (mb >= gy) return;
    {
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
    if (is_routed) {
        const Hix2MoeCtaInfo ci = reinterpret_cast<G_CPTR(Hix2MoeCtaInfo)>(args.cta_info_va)[mb];
        if (ci.count <= 0 || ci.eid < 0) return;
        ci_start = static_cast<int32_t>(__builtin_amdgcn_readfirstlane(ci.start));
        ci_count = static_cast<int32_t>(__builtin_amdgcn_readfirstlane(ci.count));
        const uint32_t eid_u = hix2_readfirst_u32(static_cast<uint32_t>(ci.eid));
        desc = &desc[eid_u % args.expert_mod];
    } else {
        const uint32_t m_start = mb * 64u;
        if (m_start >= args.pairs) return;
        const uint32_t rem = args.pairs - m_start;
        ci_start = static_cast<int32_t>(__builtin_amdgcn_readfirstlane(m_start));
        ci_count = static_cast<int32_t>(__builtin_amdgcn_readfirstlane((rem < 64u) ? rem : 64u));
    }

    const int n_rt = static_cast<int>(__builtin_amdgcn_readfirstlane(desc->r_total / HIX2_HI2V6_TILE_H));
    const int n_kt = static_cast<int>(__builtin_amdgcn_readfirstlane(desc->k_cols / HIX2_HI2V6_TILE_W));
    const int k = static_cast<int>(__builtin_amdgcn_readfirstlane(desc->k_cols));
    const int rt_base = static_cast<int>(__builtin_amdgcn_readfirstlane(nb * 8u));
    if (rt_base >= n_rt) return;

    __shared__ alignas(16) uint32_t s_a[32][64];
    __shared__ alignas(16) uint32_t lds_w[32][136];
    __shared__ int32_t sh_id[64];
    __shared__ int32_t sh_xrow[64];
    __shared__ float sh_xsc[64];

    const int tid = static_cast<int>(threadIdx.x);
    const int wave = static_cast<int>(__builtin_amdgcn_readfirstlane(tid >> 5));
    const uint32_t lane = static_cast<uint32_t>(tid & 31);
    const int total_rows = static_cast<int>(__builtin_amdgcn_readfirstlane(desc->r_total));
    if constexpr (IS_PLAIN8_SOA) {
        if ((desc->flags & HIX2_HI2V6_FLAG_SOA) == 0u || desc->uniform_cid != 23) return;
    } else {
        if ((desc->flags & HIX2_HI2V6_FLAG_SOA) != 0u) return;
    }
    const bool has_cb3 = ((desc->flags & HIX2_HI2V6_FLAG_HAS_CB3) != 0u);
    const bool has_blk_scale = (__builtin_amdgcn_readfirstlane((desc->blk_scale_va != 0ull && desc->blk_k >= HIX2_HI2V6_TILE_W) ? 1u : 0u) != 0u);
    const int tiles_per_blk = has_blk_scale ? static_cast<int>(__builtin_amdgcn_readfirstlane(desc->blk_k / HIX2_HI2V6_TILE_W)) : 0;
    const int n_blk_k = (has_blk_scale && tiles_per_blk > 0) ? ((n_kt + tiles_per_blk - 1) / tiles_per_blk) : 0;

    G_CPTR(uint32_t) codes = reinterpret_cast<G_CPTR(uint32_t)>(desc->codes_va);
    G_CPTR(uint32_t) tile_off = IS_PLAIN8_SOA ? nullptr : reinterpret_cast<G_CPTR(uint32_t)>(desc->tile_off_va);
    G_CPTR(uint8_t) tile_cid = IS_PLAIN8_SOA ? nullptr : reinterpret_cast<G_CPTR(uint8_t)>(desc->tile_cid_va);

    G_CPTR(float) x_sc = reinterpret_cast<G_CPTR(float)>(args.x_sc_va);
    if (tid < 64) {
        int32_t pid = -1;
        if (tid < ci_count) {
            pid = is_routed
                ? reinterpret_cast<G_CPTR(int32_t)>(args.sorted_ids_va)[ci_start + tid]
                : (ci_start + tid);
        }
        const bool ok = (pid >= 0 && static_cast<uint32_t>(pid) < args.pairs);
        const int32_t xrow = ok
            ? static_cast<int32_t>((args.x_src_div > 1u) ? (static_cast<uint32_t>(pid) / args.x_src_div) : static_cast<uint32_t>(pid))
            : -1;
        sh_id[tid] = ok ? pid : -1;
        sh_xrow[tid] = xrow;
        sh_xsc[tid] = ok ? x_sc[xrow] : 0.0f;
    }
    v6_lds_barrier();

    const bool split_n = (hix2_readfirst_u32(static_cast<uint32_t>(ci_count)) <= 32u);
    const int m_wave = static_cast<int>(hix2_readfirst_u32(static_cast<uint32_t>(split_n ? (wave & 3) : wave)));
    const int n_half = static_cast<int>(hix2_readfirst_u32(static_cast<uint32_t>(split_n ? (wave >> 2) : 0)));
    const bool w_act_a = (hix2_readfirst_u32(static_cast<uint32_t>((wave * 8) < ci_count ? 1u : 0u)) != 0u);
    const bool w_act = (hix2_readfirst_u32(static_cast<uint32_t>((m_wave * 8) < ci_count ? 1u : 0u)) != 0u);
    const int rt_w = static_cast<int>(hix2_readfirst_u32(static_cast<uint32_t>(rt_base + wave)));
    const bool w_live = (hix2_readfirst_u32(static_cast<uint32_t>(rt_w < n_rt ? 1u : 0u)) != 0u);

    const int32_t atk = sh_xrow[static_cast<uint32_t>(wave * 8) + (lane >> 2)];
    G_CPTR(int8_t) a_row_ptr = (w_act_a && (atk >= 0))
        ? (reinterpret_cast<G_CPTR(int8_t)>(args.x_i8_va) + static_cast<int64_t>(atk) * k)
        : nullptr;

    union {
        int32_t i[4][8];
        float f[4][8];
    } out;
    #pragma unroll
    for (int mi = 0; mi < 4; ++mi) {
        #pragma unroll
        for (int ni = 0; ni < 8; ++ni) out.i[mi][ni] = 0;
    }

    auto load_a_regs = [&](int kt_base, int n_tiles_load, uint4& av0, uint4& av1) __attribute__((always_inline)) {
        av0 = make_uint4(0u, 0u, 0u, 0u);
        av1 = make_uint4(0u, 0u, 0u, 0u);
        if (a_row_ptr != nullptr) {
            uint32_t ln = lane;
            asm volatile("" : "+v"(ln));
            const int kt_a0 = kt_base + static_cast<int>((ln & 3u) * 2u);
            if (n_tiles_load == 8 || kt_a0 < n_kt) {
                av0 = *reinterpret_cast<G_CPTR(uint4)>(a_row_ptr + static_cast<int64_t>(kt_a0) * 16);
            }
            if (n_tiles_load == 8 || kt_a0 + 1 < n_kt) {
                av1 = *reinterpret_cast<G_CPTR(uint4)>(a_row_ptr + static_cast<int64_t>(kt_a0 + 1) * 16);
            }
        }
    };
    auto store_a_regs = [&](uint4 av0, uint4 av1) __attribute__((always_inline)) {
        if (w_act_a) {
            uint32_t ln = lane;
            asm volatile("" : "+v"(ln));
            const uint32_t aseg = ln & 3u;
            const uint32_t ax = (static_cast<uint32_t>(wave * 8) + (ln >> 2)) ^ (aseg << 3);
            const uint32_t ak = aseg * 8u;
            s_a[ak + 0u][ax] = av0.x;
            s_a[ak + 1u][ax] = av0.y;
            s_a[ak + 2u][ax] = av0.z;
            s_a[ak + 3u][ax] = av0.w;
            s_a[ak + 4u][ax] = av1.x;
            s_a[ak + 5u][ax] = av1.y;
            s_a[ak + 6u][ax] = av1.z;
            s_a[ak + 7u][ax] = av1.w;
        }
    };

    auto zero_lds_w_tail = [&](int n_tiles_load) __attribute__((always_inline)) {
        const int row = wave * 16 + static_cast<int>(lane >> 1);
        const int kw_off = static_cast<int>((lane & 1u) * 2u);
        const int k_words_zero = n_tiles_load * 4;
        for (int kw = kw_off; kw < k_words_zero; kw += 4) {
            lds_w[kw + 0][row] = 0u;
            lds_w[kw + 1][row] = 0u;
        }
    };

    // Unified Wave32 kp+=1 sdot4 kernel: processes c0 and c1 together when !split_n
    // so s_a is read once per kp and b0/b1 LDS reads overlap behind 16-way sdot4 chains.
    auto run_sdot_chunk = [&](auto use_swz_tag, int k_words, int32_t (&acc)[4][8]) __attribute__((always_inline)) {
        constexpr bool kSwzW = sizeof(decltype(use_swz_tag)) == 2;
        if (k_words <= 0) return;
        uint32_t ln = lane;
        asm volatile("" : "+v"(ln));
        const uint32_t m_base = static_cast<uint32_t>(m_wave) * 8u + (ln >> 4) * 4u;
        const uint32_t c0 = (ln & 15u) * 4u + (split_n ? static_cast<uint32_t>(n_half) * 64u : 0u);
        const uint32_t c1 = c0 + 64u;
        auto sdot4_4x4 = [&](int col_off, uint4 bv, uint4 a_vec) __attribute__((always_inline)) {
            #pragma unroll
            for (int mi = 0; mi < 4; ++mi) {
                const uint32_t av_m = (mi == 0) ? a_vec.x : ((mi == 1) ? a_vec.y : ((mi == 2) ? a_vec.z : a_vec.w));
                acc[mi][col_off + 0] = hix2_v6_sdot4(bv.x, av_m, acc[mi][col_off + 0]);
                acc[mi][col_off + 1] = hix2_v6_sdot4(bv.y, av_m, acc[mi][col_off + 1]);
                acc[mi][col_off + 2] = hix2_v6_sdot4(bv.z, av_m, acc[mi][col_off + 2]);
                acc[mi][col_off + 3] = hix2_v6_sdot4(bv.w, av_m, acc[mi][col_off + 3]);
            }
        };
        uint4 av = *reinterpret_cast<const uint4*>(&s_a[0][m_base]);
        uint4 b0 = *reinterpret_cast<const uint4*>(&lds_w[0][c0]);
        if (!split_n) {
            #pragma nounroll
            for (int kp = 0; kp < k_words; ++kp) {
                const uint32_t swz = kSwzW ? ((static_cast<uint32_t>(kp) & 16u) >> 2u) : 0u;
                const uint4 b1 = *reinterpret_cast<const uint4*>(&lds_w[kp][c1 ^ swz]);
                sdot4_4x4(0, b0, av);
                uint4 av_next = av;
                uint4 b0_next = b0;
                if (kp + 1 < k_words) {
                    const uint32_t kp_n = static_cast<uint32_t>(kp + 1);
                    const uint32_t xora_n = kp_n & 24u;
                    const uint32_t swz_n = kSwzW ? ((kp_n & 16u) >> 2u) : 0u;
                    av_next = *reinterpret_cast<const uint4*>(&s_a[kp + 1][m_base ^ xora_n]);
                    b0_next = *reinterpret_cast<const uint4*>(&lds_w[kp + 1][c0 ^ swz_n]);
                }
                sdot4_4x4(4, b1, av);
                av = av_next;
                b0 = b0_next;
            }
        } else {
            #pragma nounroll
            for (int kp = 0; kp < k_words; ++kp) {
                uint4 av_next = av;
                uint4 b0_next = b0;
                if (kp + 1 < k_words) {
                    const uint32_t kp_n = static_cast<uint32_t>(kp + 1);
                    const uint32_t xora_n = kp_n & 24u;
                    const uint32_t swz_n = kSwzW ? ((kp_n & 16u) >> 2u) : 0u;
                    av_next = *reinterpret_cast<const uint4*>(&s_a[kp + 1][m_base ^ xora_n]);
                    b0_next = *reinterpret_cast<const uint4*>(&lds_w[kp + 1][c0 ^ swz_n]);
                }
                sdot4_4x4(0, b0, av);
                av = av_next;
                b0 = b0_next;
            }
        }
    };

    struct SwzTagT { char x[2]; };
    struct SwzTagF { char x[1]; };
    G_CPTR(uint16_t) blk_scale = has_blk_scale ? reinterpret_cast<G_CPTR(uint16_t)>(desc->blk_scale_va) : nullptr;
    auto flush_blk_scale = [&](int kt_base, int32_t (&acc)[4][8]) __attribute__((always_inline)) {
        const int blk_idx = hix2_v6_div_blk(kt_base, tiles_per_blk);
        uint32_t ln_bs = lane;
        asm volatile("" : "+v"(ln_bs));
        const uint32_t c0 = (ln_bs & 15u) * 4u + (split_n ? static_cast<uint32_t>(n_half) * 64u : 0u);
        const int row_a_c = rt_base * 16 + static_cast<int>(c0);
        const size_t n_bk = static_cast<size_t>(n_blk_k);
        G_CPTR(uint16_t) bs_a = blk_scale + static_cast<size_t>(row_a_c) * n_bk + blk_idx;
        uint16_t bs_bits[8] = {0u, 0u, 0u, 0u, 0u, 0u, 0u, 0u};
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            if (row_a_c + j < total_rows) bs_bits[j] = bs_a[static_cast<size_t>(j) * n_bk];
        }
        if (!split_n) {
            const int row_b_c = row_a_c + 64;
            G_CPTR(uint16_t) bs_b = bs_a + 64ull * n_bk;
            #pragma unroll
            for (int j = 0; j < 4; ++j) {
                if (row_b_c + j < total_rows) bs_bits[4 + j] = bs_b[static_cast<size_t>(j) * n_bk];
            }
        }
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            const float bs = (row_a_c + j < total_rows) ? hix2_h_bits2f(bs_bits[j]) : 0.0f;
            #pragma unroll
            for (int mi = 0; mi < 4; ++mi) {
                out.f[mi][j] += static_cast<float>(acc[mi][j]) * bs;
            }
        }
        if (!split_n) {
            const int row_b_c = row_a_c + 64;
            #pragma unroll
            for (int j = 0; j < 4; ++j) {
                const float bs = (row_b_c + j < total_rows) ? hix2_h_bits2f(bs_bits[4 + j]) : 0.0f;
                #pragma unroll
                for (int mi = 0; mi < 4; ++mi) {
                    out.f[mi][4 + j] += static_cast<float>(acc[mi][4 + j]) * bs;
                }
            }
        }
    };

    if constexpr (IS_PLAIN8_SOA) {
        const bool vec4_ok = ((reinterpret_cast<uintptr_t>(codes) & 15ull) == 0ull) && ((n_kt & 3) == 0);
        G_CPTR(uint32_t) rt_code_base = codes + static_cast<size_t>(rt_w) * 64ull * static_cast<size_t>(n_kt);
        const uint32_t n_kt_u = static_cast<uint32_t>(n_kt);

        auto load_plain8_regs = [&](int kt_base, int n_tiles_load, uint4& v0, uint4& v1, uint4& v2, uint4& v3) __attribute__((always_inline)) {
            if (w_live) {
                uint32_t ln = lane;
                asm volatile("" : "+v"(ln));
                const uint32_t lane_k = ln & 1u;
                const uint32_t lane_w = ln >> 1;
                const uint32_t lane_off = lane_w * n_kt_u + lane_k * 4u + static_cast<uint32_t>(kt_base);
                const uint32_t iter_stride = 16u * n_kt_u;
                const bool fast_vec4 = (n_tiles_load == 8) && vec4_ok;
                const int k0 = static_cast<int>(lane_k * 4u);
                auto load_part = [&](int iter) __attribute__((always_inline)) -> uint4 {
                    G_CPTR(uint32_t) ptr = rt_code_base + lane_off + static_cast<uint32_t>(iter) * iter_stride;
                    if (fast_vec4 || (k0 + 3 < n_tiles_load && vec4_ok)) {
                        return *reinterpret_cast<G_CPTR(uint4)>(ptr);
                    }
                    return make_uint4(
                        (k0 + 0 < n_tiles_load) ? ptr[0] : 0u,
                        (k0 + 1 < n_tiles_load) ? ptr[1] : 0u,
                        (k0 + 2 < n_tiles_load) ? ptr[2] : 0u,
                        (k0 + 3 < n_tiles_load) ? ptr[3] : 0u);
                };
                v0 = load_part(0);
                v1 = load_part(1);
                v2 = load_part(2);
                v3 = load_part(3);
            }
        };
        auto store_plain8_regs = [&](int n_tiles_load, uint4 v0, uint4 v1, uint4 v2, uint4 v3) __attribute__((always_inline)) {
            if (w_live) {
                uint32_t ln = lane;
                asm volatile("" : "+v"(ln));
                const uint32_t lane_k = ln & 1u;
                const uint32_t lane_w = ln >> 1;
                const int row_base = wave * 16 + static_cast<int>(lane_w >> 2);
                const int kw_base = static_cast<int>(lane_k * 16u + (lane_w & 3u));
                const int swz_w = static_cast<int>(lane_k * 4u);
                auto store_u4 = [&](int iter, uint4 v) __attribute__((always_inline)) {
                    const int col = (row_base + iter * 4) ^ swz_w;
                    lds_w[kw_base + 0][col] = v.x;
                    lds_w[kw_base + 4][col] = v.y;
                    lds_w[kw_base + 8][col] = v.z;
                    lds_w[kw_base + 12][col] = v.w;
                };
                store_u4(0, v0);
                store_u4(1, v1);
                store_u4(2, v2);
                store_u4(3, v3);
            } else {
                zero_lds_w_tail(n_tiles_load);
            }
        };

        uint4 p_av0 = make_uint4(0u, 0u, 0u, 0u), p_av1 = make_uint4(0u, 0u, 0u, 0u);
        uint4 p_v0 = make_uint4(0u, 0u, 0u, 0u), p_v1 = make_uint4(0u, 0u, 0u, 0u);
        uint4 p_v2 = make_uint4(0u, 0u, 0u, 0u), p_v3 = make_uint4(0u, 0u, 0u, 0u);
        #pragma nounroll
        for (int kt_base = 0; kt_base < n_kt; kt_base += 8) {
            const int rem_kt = n_kt - kt_base;
            const int n_tiles_load = (rem_kt < 8) ? rem_kt : 8;
            if (kt_base == 0) {
                load_a_regs(0, n_tiles_load, p_av0, p_av1);
                load_plain8_regs(0, n_tiles_load, p_v0, p_v1, p_v2, p_v3);
            } else {
                v6_lds_barrier();
            }
            store_a_regs(p_av0, p_av1);
            store_plain8_regs(n_tiles_load, p_v0, p_v1, p_v2, p_v3);
            v6_lds_barrier();

            const int next_kt = kt_base + 8;
            if (next_kt < n_kt) {
                const int next_rem = n_kt - next_kt;
                const int next_n_tiles = (next_rem < 8) ? next_rem : 8;
                load_a_regs(next_kt, next_n_tiles, p_av0, p_av1);
                load_plain8_regs(next_kt, next_n_tiles, p_v0, p_v1, p_v2, p_v3);
            }

            if (w_act) {
                const int k_words = n_tiles_load * 4;
                if (has_blk_scale) {
                    int32_t acc[4][8];
                    #pragma unroll
                    for (int mi = 0; mi < 4; ++mi) {
                        #pragma unroll
                        for (int ni = 0; ni < 8; ++ni) acc[mi][ni] = 0;
                    }
                    run_sdot_chunk(SwzTagT{}, k_words, acc);
                    flush_blk_scale(kt_base, acc);
                } else {
                    run_sdot_chunk(SwzTagT{}, k_words, out.i);
                }
            }
        }
    } else {
        auto decode_w_chunk = [&](int n_tiles_load, uint32_t toff_lane, uint32_t tcid_lane) __attribute__((always_inline)) {
            if (w_live) {
                #pragma nounroll
                for (int kb = 0; kb < n_tiles_load; kb += 4) {
                    const int b_cnt = (n_tiles_load - kb < 4) ? (n_tiles_load - kb) : 4;
                    v6_coop_decode_batch4<true>(
                        desc, codes, has_cb3, lane, toff_lane, tcid_lane, kb, b_cnt,
                        [&](int t, uint32_t q0, uint32_t q1) __attribute__((always_inline)) {
                            const int kt_loc = kb + t;
                            const int row = wave * 16 + static_cast<int>(lane >> 1);
                            const int kw0 = kt_loc * 4 + static_cast<int>((lane & 1u) * 2u);
                            lds_w[kw0 + 0][row] = q0;
                            lds_w[kw0 + 1][row] = q1;
                        });
                }
            } else {
                zero_lds_w_tail(n_tiles_load);
            }
        };

        uint4 p_av0 = make_uint4(0u, 0u, 0u, 0u), p_av1 = make_uint4(0u, 0u, 0u, 0u);
        uint32_t p_toff = 0u, p_tcid = 0u;
        #pragma nounroll
        for (int kt_base = 0; kt_base < n_kt; kt_base += 8) {
            const int rem_kt = n_kt - kt_base;
            const int n_tiles_load = (rem_kt < 8) ? rem_kt : 8;
            if (kt_base == 0) {
                load_a_regs(0, n_tiles_load, p_av0, p_av1);
                if (w_live && static_cast<int>(lane) < n_tiles_load) {
                    const int tid_tile = rt_w * n_kt + static_cast<int>(lane);
                    p_toff = tile_off[tid_tile];
                    p_tcid = static_cast<uint32_t>(tile_cid[tid_tile]);
                }
            } else {
                v6_lds_barrier();
            }
            store_a_regs(p_av0, p_av1);
            decode_w_chunk(n_tiles_load, p_toff, p_tcid);
            v6_lds_barrier();

            const int next_kt = kt_base + 8;
            if (next_kt < n_kt) {
                const int next_rem = n_kt - next_kt;
                const int next_n_tiles = (next_rem < 8) ? next_rem : 8;
                load_a_regs(next_kt, next_n_tiles, p_av0, p_av1);
                if (w_live && static_cast<int>(lane) < next_n_tiles) {
                    const int tid_tile = rt_w * n_kt + next_kt + static_cast<int>(lane);
                    p_toff = tile_off[tid_tile];
                    p_tcid = static_cast<uint32_t>(tile_cid[tid_tile]);
                }
            }

            if (w_act) {
                const int k_words = n_tiles_load * 4;
                if (has_blk_scale) {
                    int32_t acc[4][8];
                    #pragma unroll
                    for (int mi = 0; mi < 4; ++mi) {
                        #pragma unroll
                        for (int ni = 0; ni < 8; ++ni) acc[mi][ni] = 0;
                    }
                    run_sdot_chunk(SwzTagF{}, k_words, acc);
                    flush_blk_scale(kt_base, acc);
                } else {
                    run_sdot_chunk(SwzTagF{}, k_words, out.i);
                }
            }
        }
    }

    if (!w_act) return;
    const uint32_t tr = lane >> 4;
    const uint32_t tc = lane & 15u;
    const int row_a = rt_base * 16 + static_cast<int>(tc * 4u) + (split_n ? (n_half * 64) : 0);
    if (row_a >= total_rows) return;
    const int row_b = row_a + 64;

    const bool apply_rs = (desc->flags & HIX2_HI2V6_FLAG_APPLY_RS) != 0u;
    G_CPTR(float) row_scale = reinterpret_cast<G_CPTR(float)>(desc->row_scale_va);
    float sc[8] = {1.0f, 1.0f, 1.0f, 1.0f, 1.0f, 1.0f, 1.0f, 1.0f};
    const bool vec4_a = (row_a + 3 < total_rows);
    const bool vec4_b = !split_n && (row_b + 3 < total_rows);
    if (apply_rs) {
        const bool rs_aligned = ((reinterpret_cast<uintptr_t>(row_scale) & 15ull) == 0ull);
        if (rs_aligned && vec4_a) {
            const float4 v = *reinterpret_cast<G_CPTR(float4)>(row_scale + row_a);
            sc[0] = v.x; sc[1] = v.y; sc[2] = v.z; sc[3] = v.w;
        } else {
            #pragma unroll
            for (int j = 0; j < 4; ++j) {
                if (row_a + j < total_rows) sc[j] = row_scale[row_a + j];
            }
        }
        if (!split_n) {
            if (rs_aligned && vec4_b) {
                const float4 v = *reinterpret_cast<G_CPTR(float4)>(row_scale + row_b);
                sc[4] = v.x; sc[5] = v.y; sc[6] = v.z; sc[7] = v.w;
            } else {
                #pragma unroll
                for (int j = 0; j < 4; ++j) {
                    if (row_b + j < total_rows) sc[4 + j] = row_scale[row_b + j];
                }
            }
        }
    }

    const int m_off = m_wave * 8 + static_cast<int>(tr * 4u);
    const int64_t out_stride = static_cast<int64_t>(args.out_stride);

    if (args.out_f32 != 0u) {
        G_PTR(float) out_f32 = reinterpret_cast<G_PTR(float)>(args.out_va);
        const bool vec_aligned = ((args.out_stride & 3u) == 0u) && ((args.out_va & 15ull) == 0ull);
        #pragma unroll
        for (int mi = 0; mi < 4; ++mi) {
            const int pid = sh_id[m_off + mi];
            if (pid >= 0) {
                const float xm = sh_xsc[m_off + mi];
                const int64_t dst_row = static_cast<int64_t>(pid) * out_stride;
                float vals[8];
                #pragma unroll
                for (int ni = 0; ni < 4; ++ni) {
                    const float vj = has_blk_scale ? out.f[mi][ni] : static_cast<float>(out.i[mi][ni]);
                    vals[ni] = vj * (sc[ni] * xm);
                }
                if (vec_aligned && vec4_a) {
                    *reinterpret_cast<G_PTR(float4)>(out_f32 + dst_row + row_a) =
                        make_float4(vals[0], vals[1], vals[2], vals[3]);
                } else {
                    #pragma unroll
                    for (int j = 0; j < 4; ++j) {
                        if (row_a + j < total_rows) out_f32[dst_row + row_a + j] = vals[j];
                    }
                }
                if (!split_n) {
                    #pragma unroll
                    for (int ni = 4; ni < 8; ++ni) {
                        const float vj = has_blk_scale ? out.f[mi][ni] : static_cast<float>(out.i[mi][ni]);
                        vals[ni] = vj * (sc[ni] * xm);
                    }
                    if (vec_aligned && vec4_b) {
                        *reinterpret_cast<G_PTR(float4)>(out_f32 + dst_row + row_b) =
                            make_float4(vals[4], vals[5], vals[6], vals[7]);
                    } else {
                        #pragma unroll
                        for (int j = 0; j < 4; ++j) {
                            if (row_b + j < total_rows) out_f32[dst_row + row_b + j] = vals[4 + j];
                        }
                    }
                }
            }
        }
    } else {
        G_PTR(uint16_t) out_f16 = reinterpret_cast<G_PTR(uint16_t)>(args.out_va);
        const bool vec_aligned = ((args.out_stride & 3u) == 0u) && ((args.out_va & 7ull) == 0ull);
        #pragma unroll
        for (int mi = 0; mi < 4; ++mi) {
            const int pid = sh_id[m_off + mi];
            if (pid >= 0) {
                const float xm = sh_xsc[m_off + mi];
                const int64_t dst_row = static_cast<int64_t>(pid) * out_stride;
                uint16_t hs[8];
                #pragma unroll
                for (int ni = 0; ni < 4; ++ni) {
                    const float vj = has_blk_scale ? out.f[mi][ni] : static_cast<float>(out.i[mi][ni]);
                    hs[ni] = hix2_f2h_bits(vj * (sc[ni] * xm));
                }
                if (vec_aligned && vec4_a) {
                    const uint2 pk = make_uint2(
                        static_cast<uint32_t>(hs[0]) | (static_cast<uint32_t>(hs[1]) << 16),
                        static_cast<uint32_t>(hs[2]) | (static_cast<uint32_t>(hs[3]) << 16));
                    *reinterpret_cast<G_PTR(uint2)>(out_f16 + dst_row + row_a) = pk;
                } else {
                    #pragma unroll
                    for (int j = 0; j < 4; ++j) {
                        if (row_a + j < total_rows) out_f16[dst_row + row_a + j] = hs[j];
                    }
                }
                if (!split_n) {
                    #pragma unroll
                    for (int ni = 4; ni < 8; ++ni) {
                        const float vj = has_blk_scale ? out.f[mi][ni] : static_cast<float>(out.i[mi][ni]);
                        hs[ni] = hix2_f2h_bits(vj * (sc[ni] * xm));
                    }
                    if (vec_aligned && vec4_b) {
                        const uint2 pk = make_uint2(
                            static_cast<uint32_t>(hs[4]) | (static_cast<uint32_t>(hs[5]) << 16),
                            static_cast<uint32_t>(hs[6]) | (static_cast<uint32_t>(hs[7]) << 16));
                        *reinterpret_cast<G_PTR(uint2)>(out_f16 + dst_row + row_b) = pk;
                    } else {
                        #pragma unroll
                        for (int j = 0; j < 4; ++j) {
                            if (row_b + j < total_rows) out_f16[dst_row + row_b + j] = hs[4 + j];
                        }
                    }
                }
            }
        }
    }
}

__device__ __forceinline__ void v6_gemv_a8_store_half(
    Hix2V5GemvA8Args args,
    G_CPTR(Hix2Hi2V6Desc) desc,
    uint32_t rt,
    uint32_t pid,
    uint32_t xrow,
    uint32_t half,
    uint32_t lane,
    float my_row_acc,
    bool epilogue_blk_scale) {
    if (lane < 8u) {
        const uint32_t row = rt * 16u + half * 8u + lane;
        const float xs = reinterpret_cast<G_CPTR(float)>(args.x_sc_va)[xrow];
        const bool apply_rs = (desc->flags & HIX2_HI2V6_FLAG_APPLY_RS) != 0u;
        const float rs = apply_rs ? reinterpret_cast<G_CPTR(float)>(desc->row_scale_va)[row] : 1.0f;
        const float bs = epilogue_blk_scale
            ? hix2_h_bits2f(reinterpret_cast<G_CPTR(uint16_t)>(desc->blk_scale_va)[row])
            : 1.0f;
        const float val = my_row_acc * (xs * rs * bs);
        const uint64_t dst_idx = static_cast<uint64_t>(pid) * args.out_stride + row;
        if (args.out_f32 != 0u) {
            reinterpret_cast<G_PTR(float)>(args.out_va)[dst_idx] = val;
        } else {
            reinterpret_cast<G_PTR(uint16_t)>(args.out_va)[dst_idx] = hix2_f2h_bits(val);
        }
    }
}

template <bool USE_SLC = false>
__device__ __forceinline__ void v6_gemv_a8_half_accum(
    G_CPTR(Hix2Hi2V6Desc) desc,
    uint32_t rt,
    uint32_t xrow,
    int half,
    int kt_start,
    int kt_stride,
    int n_kt,
    uint64_t x_i8_va,
    bool blk_per_kt,
    V6HalfAccum& acc) {
    G_CPTR(uint32_t) x_i8x4 = reinterpret_cast<G_CPTR(uint32_t)>(
        reinterpret_cast<G_CPTR(int8_t)>(x_i8_va) + static_cast<uint64_t>(xrow) * desc->k_cols);
    G_CPTR(uint16_t) blk_scale = blk_per_kt ? reinterpret_cast<G_CPTR(uint16_t)>(desc->blk_scale_va) : nullptr;
    const int tiles_per_blk = blk_per_kt ? static_cast<int>(desc->blk_k / HIX2_HI2V6_TILE_W) : 0;
    const int n_blk_k = blk_per_kt ? (n_kt / tiles_per_blk) : 0;
    acc.zero();

    hix2_v6_run_kt_loop<8, USE_SLC>(
        desc, static_cast<int>(rt), half, kt_start, kt_stride, n_kt,
        [&](int kt, int r_sub, uint32_t q0, uint32_t q1, uint32_t q2, uint32_t q3) {
            G_CPTR(uint32_t) xp = x_i8x4 + kt * 4;
            int32_t r_acc = 0;
            r_acc = hix2_v6_sdot4(q0, xp[0], r_acc);
            r_acc = hix2_v6_sdot4(q1, xp[1], r_acc);
            r_acc = hix2_v6_sdot4(q2, xp[2], r_acc);
            r_acc = hix2_v6_sdot4(q3, xp[3], r_acc);
            const int b = blk_per_kt ? hix2_v6_div_blk(kt, tiles_per_blk) : 0;
            acc.add_row(r_sub, r_acc, blk_scale, static_cast<int>(rt), half, n_blk_k, b, blk_per_kt);
        });
}

template <bool USE_SLC = false>
__device__ __forceinline__ void v6_gemv_a8_smallk_body(
    Hix2V5GemvA8Args args,
    G_CPTR(Hix2Hi2V6Desc) desc,
    uint32_t pid,
    uint32_t xrow,
    uint32_t lane,
    int n_rt,
    int n_kt) {
    const bool is_8 = (n_kt <= 8);
    const uint32_t sub_rt = is_8 ? (lane >> 3) : (lane >> 4);
    const uint32_t sub_lane = is_8 ? (lane & 7u) : (lane & 15u);
    const int kt = static_cast<int>(sub_lane);
    const uint32_t rt = static_cast<uint32_t>(blockIdx.x) * (is_8 ? 4u : 2u) + sub_rt;
    const bool tile_valid = (static_cast<int>(rt) < n_rt) && (kt < n_kt);

    G_CPTR(uint16_t) blk_scale = (desc->blk_scale_va != 0ull) ? reinterpret_cast<G_CPTR(uint16_t)>(desc->blk_scale_va) : nullptr;
    const bool has_bs = (blk_scale != nullptr);
    const bool single_blk = has_bs && (desc->blk_k == desc->k_cols);
    const int tiles_per_blk = has_bs ? static_cast<int>(desc->blk_k / HIX2_HI2V6_TILE_W) : 0;
    const int n_blk_k = has_bs ? (n_kt / tiles_per_blk) : 0;
    const int b = (has_bs && !single_blk && tile_valid) ? hix2_v6_div_blk(kt, tiles_per_blk) : 0;

    V6RowAccum<false> acc;
    acc.zero();

    if (tile_valid) {
        G_CPTR(uint32_t) xp = reinterpret_cast<G_CPTR(uint32_t)>(
            reinterpret_cast<G_CPTR(int8_t)>(args.x_i8_va) + static_cast<uint64_t>(xrow) * desc->k_cols) + kt * 4;
        const uint32_t x0 = xp[0], x1 = xp[1], x2 = xp[2], x3 = xp[3];
        hix2_v6_visit_slice_soa<16, USE_SLC>(desc, static_cast<int>(rt), kt, n_kt, 0,
            [&](int r, uint32_t q0, uint32_t q1, uint32_t q2, uint32_t q3) {
                int32_t r_acc = 0;
                r_acc = hix2_v6_sdot4(q0, x0, r_acc);
                r_acc = hix2_v6_sdot4(q1, x1, r_acc);
                r_acc = hix2_v6_sdot4(q2, x2, r_acc);
                r_acc = hix2_v6_sdot4(q3, x3, r_acc);
                acc.add_row(r, r_acc, nullptr, 0, 0, 0);
            });
    }

    float row0_acc = 0.0f;
    float row1_acc = 0.0f;
    #pragma unroll
    for (int r = 0; r < 16; ++r) {
        const float bs = (has_bs && !single_blk && tile_valid)
            ? hix2_h_bits2f(blk_scale[(static_cast<size_t>(rt) * 16 + r) * n_blk_k + b])
            : 1.0f;
        float v = tile_valid ? (static_cast<float>(acc.acc[r]) * bs) : 0.0f;
        if (!is_8) v += hix2_shfl_xor_f32<8>(v);
        v += hix2_shfl_xor_f32<4>(v);
        v += hix2_shfl_xor_f32<2>(v);
        v += hix2_shfl_xor_f32<1>(v);
        if (is_8) {
            if (r < 8 && sub_lane == static_cast<uint32_t>(r)) row0_acc = v;
            if (r >= 8 && sub_lane == static_cast<uint32_t>(r - 8)) row1_acc = v;
        } else {
            if (sub_lane == static_cast<uint32_t>(r)) row0_acc = v;
        }
    }

    if (static_cast<int>(rt) < n_rt) {
        const float xs = reinterpret_cast<G_CPTR(float)>(args.x_sc_va)[xrow];
        const bool apply_rs = (desc->flags & HIX2_HI2V6_FLAG_APPLY_RS) != 0u;
        G_CPTR(float) row_scale = reinterpret_cast<G_CPTR(float)>(desc->row_scale_va);
        const uint32_t r0 = rt * 16u + sub_lane;
        const float rs0 = apply_rs ? row_scale[r0] : 1.0f;
        const float bs0 = single_blk ? hix2_h_bits2f(blk_scale[r0]) : 1.0f;
        const float val0 = row0_acc * (xs * rs0 * bs0);
        const uint64_t dst0 = static_cast<uint64_t>(pid) * args.out_stride + r0;
        if (args.out_f32 != 0u) {
            reinterpret_cast<G_PTR(float)>(args.out_va)[dst0] = val0;
        } else {
            reinterpret_cast<G_PTR(uint16_t)>(args.out_va)[dst0] = hix2_f2h_bits(val0);
        }
        if (is_8) {
            const uint32_t r1 = r0 + 8u;
            const float rs1 = apply_rs ? row_scale[r1] : 1.0f;
            const float bs1 = single_blk ? hix2_h_bits2f(blk_scale[r1]) : 1.0f;
            const float val1 = row1_acc * (xs * rs1 * bs1);
            const uint64_t dst1 = dst0 + 8u;
            if (args.out_f32 != 0u) {
                reinterpret_cast<G_PTR(float)>(args.out_va)[dst1] = val1;
            } else {
                reinterpret_cast<G_PTR(uint16_t)>(args.out_va)[dst1] = hix2_f2h_bits(val1);
            }
        }
    }
}

struct V6MultiDotAcc {
    float4 a0, a1, a2, a3, a4, a5, a6, a7;
};

struct V6MultiRowVal {
    float v0, v1, v2, v3, v4, v5, v6, v7;
};

template <int MAX_M>
__device__ __forceinline__ void v6_gemv_a8_multi_reduce(
    uint32_t lane,
    uint32_t m_cnt,
    const V6MultiDotAcc& acc,
    V6MultiRowVal& mv) {
    auto red_row = [&](int r, float s0, float s1, float s2, float s3,
                       float s4, float s5, float s6, float s7) __attribute__((always_inline)) {
        hix2_wave_sum4_f32(s0, s1, s2, s3);
        if constexpr (MAX_M > 4) {
            if (m_cnt > 4u) hix2_wave_sum4_f32(s4, s5, s6, s7);
        }
        if (lane == static_cast<uint32_t>(r)) {
            mv.v0 = s0;
            mv.v1 = s1;
            mv.v2 = s2;
            mv.v3 = s3;
            if constexpr (MAX_M > 4) {
                mv.v4 = s4;
                mv.v5 = s5;
                if constexpr (MAX_M > 6) {
                    mv.v6 = s6;
                    mv.v7 = s7;
                }
            }
        }
    };
    red_row(0, acc.a0.x, acc.a1.x, acc.a2.x, acc.a3.x, acc.a4.x, acc.a5.x, acc.a6.x, acc.a7.x);
    red_row(1, acc.a0.y, acc.a1.y, acc.a2.y, acc.a3.y, acc.a4.y, acc.a5.y, acc.a6.y, acc.a7.y);
    red_row(2, acc.a0.z, acc.a1.z, acc.a2.z, acc.a3.z, acc.a4.z, acc.a5.z, acc.a6.z, acc.a7.z);
    red_row(3, acc.a0.w, acc.a1.w, acc.a2.w, acc.a3.w, acc.a4.w, acc.a5.w, acc.a6.w, acc.a7.w);
}

template <int MAX_M, bool IS_GROUPED>
__device__ __forceinline__ void v6_gemv_a8_multi_dot_soa23(
    G_CPTR(Hix2Hi2V6Desc) desc,
    uint32_t rt,
    uint32_t wave,
    uint32_t lane,
    uint32_t m_cnt,
    uint32_t m_base,
    uint32_t xr_lo,
    uint32_t xr_hi,
    uint64_t x_i8_va,
    V6MultiRowVal& mv) {
    const uint32_t n_kt_u = hix2_readfirst_u32(desc->k_cols / HIX2_HI2V6_TILE_W);
    G_CPTR(uint16_t) blk_scale = (desc->blk_scale_va != 0ull) ? reinterpret_cast<G_CPTR(uint16_t)>(desc->blk_scale_va) : nullptr;
    const bool has_bs = (blk_scale != nullptr);
    const bool single_blk = has_bs && (desc->blk_k == desc->k_cols);
    const int tiles_per_blk = has_bs ? static_cast<int>(desc->blk_k / HIX2_HI2V6_TILE_W) : 0;
    const uint32_t n_bk_u = has_bs ? hix2_readfirst_u32(n_kt_u / static_cast<uint32_t>(tiles_per_blk)) : 0u;
    const uint32_t k_cols = desc->k_cols;
    auto get_xrow = [&](uint32_t m) __attribute__((always_inline)) -> uint32_t {
        if constexpr (IS_GROUPED) {
            return (((m < 4u) ? xr_lo : xr_hi) >> ((m & 3u) * 8u)) & 0xFFu;
        } else {
            return m_base + m;
        }
    };
    const uint32_t xr0_u = hix2_readfirst_u32(get_xrow(0u));
    const int64_t xr0_i = static_cast<int64_t>(xr0_u);
    G_CPTR(int8_t) x_i8_base = reinterpret_cast<G_CPTR(int8_t)>(x_i8_va) + static_cast<uint64_t>(xr0_u) * k_cols;

    V6MultiDotAcc acc = {
        make_float4(0.0f, 0.0f, 0.0f, 0.0f),
        make_float4(0.0f, 0.0f, 0.0f, 0.0f),
        make_float4(0.0f, 0.0f, 0.0f, 0.0f),
        make_float4(0.0f, 0.0f, 0.0f, 0.0f),
        make_float4(0.0f, 0.0f, 0.0f, 0.0f),
        make_float4(0.0f, 0.0f, 0.0f, 0.0f),
        make_float4(0.0f, 0.0f, 0.0f, 0.0f),
        make_float4(0.0f, 0.0f, 0.0f, 0.0f),
    };

    G_CPTR(uint32_t) codes = reinterpret_cast<G_CPTR(uint32_t)>(desc->codes_va);
    const uint32_t rt_u = hix2_readfirst_u32(rt);
    const uint32_t q_u = hix2_readfirst_u32(wave);
    const size_t row_base = static_cast<size_t>(rt_u) * 64ull + static_cast<size_t>(q_u) * 16ull;
    G_CPTR(uint32_t) w_base = codes + row_base * static_cast<size_t>(n_kt_u);
    G_CPTR(uint16_t) bs_row_base = (has_bs && !single_blk)
        ? (blk_scale + (static_cast<size_t>(rt_u) * 16ull + static_cast<size_t>(q_u) * 4ull) * static_cast<size_t>(n_bk_u))
        : nullptr;
    const size_t n_kt_s = static_cast<size_t>(n_kt_u);
    const size_t n_bk_s = static_cast<size_t>(n_bk_u);

    #pragma nounroll
    for (int kt = static_cast<int>(lane); kt < static_cast<int>(n_kt_u); kt += 32) {
        uint32_t kt_v = static_cast<uint32_t>(kt);
        asm volatile("" : "+v"(kt_v));
        const int b = (bs_row_base != nullptr) ? hix2_v6_div_blk(static_cast<int>(kt_v), tiles_per_blk) : 0;
        uint32_t h01 = 0u, h23 = 0u;
        if (bs_row_base != nullptr) {
            const uint32_t h0 = bs_row_base[0u * n_bk_s + b];
            const uint32_t h1 = bs_row_base[1u * n_bk_s + b];
            const uint32_t h2 = bs_row_base[2u * n_bk_s + b];
            const uint32_t h3 = bs_row_base[3u * n_bk_s + b];
            h01 = h0 | (h1 << 16);
            h23 = h2 | (h3 << 16);
        }

        // Issue all 16 plain8 weight words (4 rows x 4 k-words) in one batch, then stream
        // x_i8 once per token across all 4 rows.
        G_CPTR(uint32_t) wp = w_base + kt_v;
        const uint32_t q00 = wp[0u * n_kt_s], q01 = wp[1u * n_kt_s], q02 = wp[2u * n_kt_s], q03 = wp[3u * n_kt_s];
        const uint32_t q10 = wp[4u * n_kt_s], q11 = wp[5u * n_kt_s], q12 = wp[6u * n_kt_s], q13 = wp[7u * n_kt_s];
        const uint32_t q20 = wp[8u * n_kt_s], q21 = wp[9u * n_kt_s], q22 = wp[10u * n_kt_s], q23 = wp[11u * n_kt_s];
        const uint32_t q30 = wp[12u * n_kt_s], q31 = wp[13u * n_kt_s], q32 = wp[14u * n_kt_s], q33 = wp[15u * n_kt_s];

        const float bs0 = (bs_row_base != nullptr) ? hix2_h_bits2f(static_cast<uint16_t>(h01 & 0xFFFFu)) : 1.0f;
        const float bs1 = (bs_row_base != nullptr) ? hix2_h_bits2f(static_cast<uint16_t>(h01 >> 16)) : 1.0f;
        const float bs2 = (bs_row_base != nullptr) ? hix2_h_bits2f(static_cast<uint16_t>(h23 & 0xFFFFu)) : 1.0f;
        const float bs3 = (bs_row_base != nullptr) ? hix2_h_bits2f(static_cast<uint16_t>(h23 >> 16)) : 1.0f;

        const int64_t x0_off = static_cast<int64_t>(kt_v) * 16;
        auto do_tok_all4 = [&](uint32_t m, float4& acc_m) __attribute__((always_inline)) {
            const int64_t rel = (static_cast<int64_t>(get_xrow(m)) - xr0_i) * static_cast<int64_t>(k_cols) + x0_off;
            const uint4 xv = *reinterpret_cast<G_CPTR(uint4)>(x_i8_base + rel);
            int32_t d0 = hix2_v6_sdot4(q00, xv.x, 0);
            d0 = hix2_v6_sdot4(q01, xv.y, d0);
            d0 = hix2_v6_sdot4(q02, xv.z, d0);
            d0 = hix2_v6_sdot4(q03, xv.w, d0);
            acc_m.x += static_cast<float>(d0) * bs0;

            int32_t d1 = hix2_v6_sdot4(q10, xv.x, 0);
            d1 = hix2_v6_sdot4(q11, xv.y, d1);
            d1 = hix2_v6_sdot4(q12, xv.z, d1);
            d1 = hix2_v6_sdot4(q13, xv.w, d1);
            acc_m.y += static_cast<float>(d1) * bs1;

            int32_t d2 = hix2_v6_sdot4(q20, xv.x, 0);
            d2 = hix2_v6_sdot4(q21, xv.y, d2);
            d2 = hix2_v6_sdot4(q22, xv.z, d2);
            d2 = hix2_v6_sdot4(q23, xv.w, d2);
            acc_m.z += static_cast<float>(d2) * bs2;

            int32_t d3 = hix2_v6_sdot4(q30, xv.x, 0);
            d3 = hix2_v6_sdot4(q31, xv.y, d3);
            d3 = hix2_v6_sdot4(q32, xv.z, d3);
            d3 = hix2_v6_sdot4(q33, xv.w, d3);
            acc_m.w += static_cast<float>(d3) * bs3;
        };

        do_tok_all4(0u, acc.a0);
        if (m_cnt > 1u) do_tok_all4(1u, acc.a1);
        if (m_cnt > 2u) do_tok_all4(2u, acc.a2);
        if (m_cnt > 3u) do_tok_all4(3u, acc.a3);
        if constexpr (MAX_M > 4) {
            if (m_cnt > 4u) do_tok_all4(4u, acc.a4);
            if (m_cnt > 5u) do_tok_all4(5u, acc.a5);
            if constexpr (MAX_M > 6) {
                if (m_cnt > 6u) do_tok_all4(6u, acc.a6);
                if (m_cnt > 7u) do_tok_all4(7u, acc.a7);
            }
        }
    }

    v6_gemv_a8_multi_reduce<MAX_M>(lane, m_cnt, acc, mv);
}

template <int MAX_M, bool IS_GROUPED>
__device__ __forceinline__ void v6_gemv_a8_multi_dot(
    G_CPTR(Hix2Hi2V6Desc) desc,
    uint32_t rt,
    uint32_t wave,
    uint32_t lane,
    uint32_t m_cnt,
    uint32_t m_base,
    uint32_t xr_lo,
    uint32_t xr_hi,
    uint64_t x_i8_va,
    V6MultiRowVal& mv) {
    const int q = static_cast<int>(wave);
    const int n_kt = static_cast<int>(desc->k_cols / HIX2_HI2V6_TILE_W);
    G_CPTR(uint16_t) blk_scale = (desc->blk_scale_va != 0ull) ? reinterpret_cast<G_CPTR(uint16_t)>(desc->blk_scale_va) : nullptr;
    const bool has_bs = (blk_scale != nullptr);
    const bool single_blk = has_bs && (desc->blk_k == desc->k_cols);
    const int tiles_per_blk = has_bs ? static_cast<int>(desc->blk_k / HIX2_HI2V6_TILE_W) : 0;
    const int n_blk_k = has_bs ? (n_kt / tiles_per_blk) : 0;
    const uint32_t k_cols = desc->k_cols;
    auto get_xrow = [&](uint32_t m) __attribute__((always_inline)) -> uint32_t {
        if constexpr (IS_GROUPED) {
            return (((m < 4u) ? xr_lo : xr_hi) >> ((m & 3u) * 8u)) & 0xFFu;
        } else {
            return m_base + m;
        }
    };
    const uint32_t xr0_u = get_xrow(0u);
    G_CPTR(int8_t) x_i8_base = reinterpret_cast<G_CPTR(int8_t)>(x_i8_va) + static_cast<uint64_t>(xr0_u) * k_cols;

    V6MultiDotAcc acc = {
        make_float4(0.0f, 0.0f, 0.0f, 0.0f),
        make_float4(0.0f, 0.0f, 0.0f, 0.0f),
        make_float4(0.0f, 0.0f, 0.0f, 0.0f),
        make_float4(0.0f, 0.0f, 0.0f, 0.0f),
        make_float4(0.0f, 0.0f, 0.0f, 0.0f),
        make_float4(0.0f, 0.0f, 0.0f, 0.0f),
        make_float4(0.0f, 0.0f, 0.0f, 0.0f),
        make_float4(0.0f, 0.0f, 0.0f, 0.0f),
    };

    hix2_v6_run_kt_loop<4, false>(
        desc, static_cast<int>(rt), q, static_cast<int>(lane), 32, n_kt,
        [&](int kt, int r_sub, uint32_t q0, uint32_t q1, uint32_t q2, uint32_t q3) {
            float bs_val = 1.0f;
            if (has_bs && !single_blk) {
                const int b = hix2_v6_div_blk(kt, tiles_per_blk);
                bs_val = hix2_h_bits2f(blk_scale[(static_cast<size_t>(rt) * 16 + q * 4 + r_sub) * n_blk_k + b]);
            }
            const int64_t x0_off = static_cast<int64_t>(kt) * 16;
            const int64_t xr0_i = static_cast<int64_t>(xr0_u);
            auto do_tok = [&](uint32_t xrow, float4& acc_m) __attribute__((always_inline)) {
                const int64_t rel = (static_cast<int64_t>(xrow) - xr0_i) * static_cast<int64_t>(k_cols) + x0_off;
                const uint4 xv = *reinterpret_cast<G_CPTR(uint4)>(x_i8_base + rel);
                int32_t d = hix2_v6_sdot4(q0, xv.x, 0);
                d = hix2_v6_sdot4(q1, xv.y, d);
                d = hix2_v6_sdot4(q2, xv.z, d);
                d = hix2_v6_sdot4(q3, xv.w, d);
                const float f = static_cast<float>(d) * bs_val;
                acc_m.x += (r_sub == 0) ? f : 0.0f;
                acc_m.y += (r_sub == 1) ? f : 0.0f;
                acc_m.z += (r_sub == 2) ? f : 0.0f;
                acc_m.w += (r_sub == 3) ? f : 0.0f;
            };
            do_tok(get_xrow(0u), acc.a0);
            if (m_cnt > 1u) do_tok(get_xrow(1u), acc.a1);
            if (m_cnt > 2u) do_tok(get_xrow(2u), acc.a2);
            if (m_cnt > 3u) do_tok(get_xrow(3u), acc.a3);
            if constexpr (MAX_M > 4) {
                if (m_cnt > 4u) do_tok(get_xrow(4u), acc.a4);
                if (m_cnt > 5u) do_tok(get_xrow(5u), acc.a5);
                if constexpr (MAX_M > 6) {
                    if (m_cnt > 6u) do_tok(get_xrow(6u), acc.a6);
                    if (m_cnt > 7u) do_tok(get_xrow(7u), acc.a7);
                }
            }
        });

    v6_gemv_a8_multi_reduce<MAX_M>(lane, m_cnt, acc, mv);
}

template <int MAX_M, bool IS_GROUPED>
__device__ __forceinline__ void v6_gemv_a8_multi_store(
    G_CPTR(Hix2Hi2V6Desc) desc,
    uint32_t rt,
    uint32_t wave,
    uint32_t lane,
    uint32_t m_cnt,
    uint32_t m_base,
    uint32_t xr_lo,
    uint32_t xr_hi,
    uint32_t op_lo,
    uint32_t op_hi,
    uint64_t x_sc_va,
    uint64_t out_va,
    uint32_t out_stride,
    uint32_t out_f32,
    const V6MultiRowVal& mv) {
    if (lane >= 4u) return;
    const uint32_t row = rt * 16u + wave * 4u + lane;
    const bool apply_rs = (desc->flags & HIX2_HI2V6_FLAG_APPLY_RS) != 0u;
    const float rs = apply_rs ? reinterpret_cast<G_CPTR(float)>(desc->row_scale_va)[row] : 1.0f;
    const bool single_blk = (desc->blk_scale_va != 0ull) && (desc->blk_k == desc->k_cols);
    const float bs = single_blk ? hix2_h_bits2f(reinterpret_cast<G_CPTR(uint16_t)>(desc->blk_scale_va)[row]) : 1.0f;
    const float sc_rb = rs * bs;
    G_CPTR(float) x_sc = reinterpret_cast<G_CPTR(float)>(x_sc_va);

    auto get_xrow = [&](uint32_t m) __attribute__((always_inline)) -> uint32_t {
        if constexpr (IS_GROUPED) {
            return (((m < 4u) ? xr_lo : xr_hi) >> ((m & 3u) * 8u)) & 0xFFu;
        } else {
            return m_base + m;
        }
    };
    auto get_op = [&](uint32_t m) __attribute__((always_inline)) -> uint32_t {
        if constexpr (IS_GROUPED) {
            return (((m < 4u) ? op_lo : op_hi) >> ((m & 3u) * 8u)) & 0xFFu;
        } else {
            return m_base + m;
        }
    };
    auto store_tok = [&](uint32_t xr, uint32_t op, float v) __attribute__((always_inline)) {
        const float val = v * (x_sc[xr] * sc_rb);
        const uint64_t dst_idx = static_cast<uint64_t>(op) * out_stride + row;
        if (out_f32 != 0u) {
            reinterpret_cast<G_PTR(float)>(out_va)[dst_idx] = val;
        } else {
            reinterpret_cast<G_PTR(uint16_t)>(out_va)[dst_idx] = hix2_f2h_bits(val);
        }
    };
    store_tok(get_xrow(0u), get_op(0u), mv.v0);
    if (m_cnt > 1u) store_tok(get_xrow(1u), get_op(1u), mv.v1);
    if (m_cnt > 2u) store_tok(get_xrow(2u), get_op(2u), mv.v2);
    if (m_cnt > 3u) store_tok(get_xrow(3u), get_op(3u), mv.v3);
    if constexpr (MAX_M > 4) {
        if (m_cnt > 4u) store_tok(get_xrow(4u), get_op(4u), mv.v4);
        if (m_cnt > 5u) store_tok(get_xrow(5u), get_op(5u), mv.v5);
        if constexpr (MAX_M > 6) {
            if (m_cnt > 6u) store_tok(get_xrow(6u), get_op(6u), mv.v6);
            if (m_cnt > 7u) store_tok(get_xrow(7u), get_op(7u), mv.v7);
        }
    }
}

template <int MAX_M, bool IS_GROUPED>
__device__ __forceinline__ void v6_gemv_a8_multi_coop_non_soa(
    G_CPTR(Hix2Hi2V6Desc) desc,
    uint32_t rt,
    uint32_t wave,
    uint32_t lane,
    uint32_t m_cnt,
    uint32_t m_base,
    uint32_t xr_lo,
    uint32_t xr_hi,
    uint32_t op_lo,
    uint32_t op_hi,
    uint64_t x_i8_va,
    uint64_t x_sc_va,
    uint64_t out_va,
    uint32_t out_stride,
    uint32_t out_f32) {
    __shared__ float s_f[16][MAX_M][16];
    __shared__ uint16_t s_bs[16][64];

    const uint32_t wave_s = hix2_readfirst_u32(wave);
    const uint32_t n_waves = hix2_readfirst_u32(static_cast<uint32_t>(blockDim.x)) >> 5;
    const uint32_t w_shift = 31u - __clz(n_waves);
    const uint32_t k_cols = hix2_readfirst_u32(desc->k_cols);
    const int n_kt = static_cast<int>(k_cols / HIX2_HI2V6_TILE_W);
    const bool has_cb3 = (hix2_readfirst_u32(desc->flags) & HIX2_HI2V6_FLAG_HAS_CB3) != 0u;
    const uint32_t blk_k_s = hix2_readfirst_u32(desc->blk_k);
    G_CPTR(uint16_t) blk_scale = (desc->blk_scale_va != 0ull && blk_k_s >= HIX2_HI2V6_TILE_W)
        ? reinterpret_cast<G_CPTR(uint16_t)>(desc->blk_scale_va)
        : nullptr;
    const bool has_bs = (blk_scale != nullptr);
    const bool single_blk = has_bs && (blk_k_s == k_cols);
    const bool blk_per_kt = has_bs && !single_blk;
    const int tiles_per_blk = blk_per_kt ? static_cast<int>(blk_k_s / HIX2_HI2V6_TILE_W) : 0;
    const int n_blk_k = (blk_per_kt && tiles_per_blk > 0) ? ((n_kt + tiles_per_blk - 1) / tiles_per_blk) : 0;
    const bool bs_in_lds = blk_per_kt && (n_blk_k <= 64);
    if (bs_in_lds) {
        const uint32_t tid = (wave_s << 5) + lane;
        const uint32_t n_threads = n_waves << 5;
        const uint32_t total_bs = static_cast<uint32_t>(16 * n_blk_k);
        for (uint32_t i = tid; i < total_bs; i += n_threads) {
            const uint32_t r = i / static_cast<uint32_t>(n_blk_k);
            const uint32_t b = i - r * static_cast<uint32_t>(n_blk_k);
            s_bs[r][b] = blk_scale[(static_cast<size_t>(rt) * 16 + r) * n_blk_k + b];
        }
        __syncthreads();
    }

    auto get_xrow = [&](uint32_t m) __attribute__((always_inline)) -> uint32_t {
        if constexpr (IS_GROUPED) {
            return (((m < 4u) ? xr_lo : xr_hi) >> ((m & 3u) * 8u)) & 0xFFu;
        } else {
            return m_base + m;
        }
    };
    auto get_op = [&](uint32_t m) __attribute__((always_inline)) -> uint32_t {
        if constexpr (IS_GROUPED) {
            return (((m < 4u) ? op_lo : op_hi) >> ((m & 3u) * 8u)) & 0xFFu;
        } else {
            return m_base + m;
        }
    };

    const uint32_t n_kt_u = static_cast<uint32_t>(n_kt);
    const uint32_t q_kt = n_kt_u >> w_shift;
    const uint32_t r_kt = n_kt_u & (n_waves - 1u);
    const uint32_t kt_lo = static_cast<uint32_t>(wave_s * q_kt + ((wave_s < r_kt) ? wave_s : r_kt));
    const uint32_t kt_hi_u = kt_lo + static_cast<uint32_t>(q_kt + ((wave_s < r_kt) ? 1u : 0u));
    const int kt_lo_i = static_cast<int>(kt_lo);
    const int kt_hi = static_cast<int>(kt_hi_u);

    if (m_cnt == 1u) {
        if (kt_lo_i < kt_hi) {
            G_CPTR(uint32_t) codes = reinterpret_cast<G_CPTR(uint32_t)>(desc->codes_va);
            G_CPTR(uint32_t) tile_off = reinterpret_cast<G_CPTR(uint32_t)>(desc->tile_off_va);
            G_CPTR(uint8_t) tile_cid = reinterpret_cast<G_CPTR(uint8_t)>(desc->tile_cid_va);
            const uint32_t xr0_u = get_xrow(0u);
            G_CPTR(int8_t) x_i8_row = reinterpret_cast<G_CPTR(int8_t)>(x_i8_va) + static_cast<uint64_t>(xr0_u) * k_cols;
            const uint32_t half_byte_off = (lane & 1u) * 8u;
            float f_acc0 = 0.0f;
            #pragma nounroll
            for (int kb32 = kt_lo_i; kb32 < kt_hi; kb32 += 32) {
                const int rem32 = kt_hi - kb32;
                const int n32 = (rem32 < 32) ? rem32 : 32;
                uint32_t toff_lane = 0u;
                uint32_t tcid_lane = 0u;
                if (static_cast<int>(lane) < n32) {
                    const int tid_tile = static_cast<int>(rt) * n_kt + kb32 + static_cast<int>(lane);
                    toff_lane = tile_off[tid_tile];
                    tcid_lane = static_cast<uint32_t>(tile_cid[tid_tile]);
                }
                int pos = 0;
                #pragma nounroll
                while (pos < n32) {
                    int seg_end = n32;
                    int blk_idx = 0;
                    if (blk_per_kt) {
                        blk_idx = hix2_v6_div_blk(kb32 + pos, tiles_per_blk);
                        const int blk_lim = (blk_idx + 1) * tiles_per_blk - kb32;
                        if (blk_lim < seg_end) seg_end = blk_lim;
                    }
                    int32_t i_acc0 = 0;
                    #pragma nounroll
                    for (int kb = pos; kb < seg_end; kb += 4) {
                        const int b_cnt = (seg_end - kb < 4) ? (seg_end - kb) : 4;
                        v6_coop_decode_batch4<true, 4>(
                            desc, codes, has_cb3, lane, toff_lane, tcid_lane, kb, b_cnt,
                            [&](int t, uint32_t q0, uint32_t q1) __attribute__((always_inline)) {
                                const int kt = kb32 + kb + t;
                                const uint2 xv = *reinterpret_cast<G_CPTR(uint2)>(
                                    x_i8_row + static_cast<int64_t>(kt) * 16 + half_byte_off);
                                i_acc0 = hix2_v6_sdot4(q0, xv.x, i_acc0);
                                i_acc0 = hix2_v6_sdot4(q1, xv.y, i_acc0);
                            });
                    }
                    i_acc0 += hix2_shfl_xor_i32<1>(i_acc0);
                    if ((lane & 1u) == 0u) {
                        const uint32_t r = lane >> 1;
                        const float bs = blk_per_kt
                            ? hix2_h_bits2f(bs_in_lds ? s_bs[r][blk_idx] : blk_scale[(static_cast<size_t>(rt) * 16 + r) * n_blk_k + blk_idx])
                            : 1.0f;
                        f_acc0 += static_cast<float>(i_acc0) * bs;
                    }
                    pos = seg_end;
                }
            }
            if ((lane & 1u) == 0u) {
                s_f[wave_s][0][lane >> 1] = f_acc0;
            }
        } else if ((lane & 1u) == 0u) {
            s_f[wave_s][0][lane >> 1] = 0.0f;
        }
        __syncthreads();
        if (wave_s == 0u && lane < 16u) {
            const uint32_t row = rt * 16u + lane;
            const bool apply_rs = (desc->flags & HIX2_HI2V6_FLAG_APPLY_RS) != 0u;
            const float rs = apply_rs ? reinterpret_cast<G_CPTR(float)>(desc->row_scale_va)[row] : 1.0f;
            const float bs = single_blk ? hix2_h_bits2f(blk_scale[row]) : 1.0f;
            float sum = 0.0f;
            for (uint32_t w = 0u; w < n_waves; ++w) sum += s_f[w][0][lane];
            const uint32_t xr = get_xrow(0u);
            const uint32_t op = get_op(0u);
            const float val = sum * (reinterpret_cast<G_CPTR(float)>(x_sc_va)[xr] * rs * bs);
            const uint64_t dst_idx = static_cast<uint64_t>(op) * out_stride + row;
            if (out_f32 != 0u) {
                reinterpret_cast<G_PTR(float)>(out_va)[dst_idx] = val;
            } else {
                reinterpret_cast<G_PTR(uint16_t)>(out_va)[dst_idx] = hix2_f2h_bits(val);
            }
        }
        return;
    }

    float f_acc[MAX_M];
    #pragma unroll
    for (int m = 0; m < MAX_M; ++m) f_acc[m] = 0.0f;

    if (kt_lo_i < kt_hi) {
        G_CPTR(uint32_t) codes = reinterpret_cast<G_CPTR(uint32_t)>(desc->codes_va);
        G_CPTR(uint32_t) tile_off = reinterpret_cast<G_CPTR(uint32_t)>(desc->tile_off_va);
        G_CPTR(uint8_t) tile_cid = reinterpret_cast<G_CPTR(uint8_t)>(desc->tile_cid_va);
        const uint32_t half_byte_off = (lane & 1u) * 8u;
        G_CPTR(int8_t) x_row_ptrs[MAX_M];
        #pragma unroll
        for (int m = 0; m < MAX_M; ++m) {
            if (m < static_cast<int>(m_cnt)) {
                const uint32_t xr_m = hix2_readfirst_u32(get_xrow(static_cast<uint32_t>(m)));
                x_row_ptrs[m] = reinterpret_cast<G_CPTR(int8_t)>(x_i8_va) + static_cast<uint64_t>(xr_m) * k_cols + half_byte_off;
            } else {
                x_row_ptrs[m] = nullptr;
            }
        }

        #pragma nounroll
        for (int kb32 = kt_lo_i; kb32 < kt_hi; kb32 += 32) {
            const int rem32 = kt_hi - kb32;
            const int n32 = (rem32 < 32) ? rem32 : 32;
            uint32_t toff_lane = 0u;
            uint32_t tcid_lane = 0u;
            if (static_cast<int>(lane) < n32) {
                const int tid_tile = static_cast<int>(rt) * n_kt + kb32 + static_cast<int>(lane);
                toff_lane = tile_off[tid_tile];
                tcid_lane = static_cast<uint32_t>(tile_cid[tid_tile]);
            }

            int pos = 0;
            #pragma nounroll
            while (pos < n32) {
                int seg_end = n32;
                int blk_idx = 0;
                if (blk_per_kt) {
                    blk_idx = hix2_v6_div_blk(kb32 + pos, tiles_per_blk);
                    const int blk_lim = (blk_idx + 1) * tiles_per_blk - kb32;
                    if (blk_lim < seg_end) seg_end = blk_lim;
                }

                int32_t i_acc[MAX_M];
                #pragma unroll
                for (int m = 0; m < MAX_M; ++m) i_acc[m] = 0;

                #pragma nounroll
                for (int kb = pos; kb < seg_end; kb += 4) {
                    const int b_cnt = (seg_end - kb < 4) ? (seg_end - kb) : 4;
                    v6_coop_decode_batch4<true, 4>(
                        desc, codes, has_cb3, lane, toff_lane, tcid_lane, kb, b_cnt,
                        [&](int t, uint32_t q0, uint32_t q1) __attribute__((always_inline)) {
                            const int64_t kt_off = static_cast<int64_t>(hix2_readfirst_u32(static_cast<uint32_t>(kb32 + kb + t))) * 16;
                            auto load_tok = [&](uint32_t m) __attribute__((always_inline)) -> uint2 {
                                return *reinterpret_cast<G_CPTR(uint2)>(x_row_ptrs[m] + kt_off);
                            };
                            auto dot_tok = [&](uint2 xv, int32_t& acc_m) __attribute__((always_inline)) {
                                acc_m = hix2_v6_sdot4(q0, xv.x, acc_m);
                                acc_m = hix2_v6_sdot4(q1, xv.y, acc_m);
                            };
                            const uint2 xv0 = load_tok(0u);
                            const uint2 xv1 = (m_cnt > 1u) ? load_tok(1u) : make_uint2(0u, 0u);
                            dot_tok(xv0, i_acc[0]);
                            if (m_cnt > 1u) dot_tok(xv1, i_acc[1]);
                            if (m_cnt > 2u) {
                                const uint2 xv2 = load_tok(2u);
                                const uint2 xv3 = (m_cnt > 3u) ? load_tok(3u) : make_uint2(0u, 0u);
                                dot_tok(xv2, i_acc[2]);
                                if (m_cnt > 3u) dot_tok(xv3, i_acc[3]);
                            }
                            if constexpr (MAX_M > 4) {
                                if (m_cnt > 4u) {
                                    const uint2 xv4 = load_tok(4u);
                                    const uint2 xv5 = (m_cnt > 5u) ? load_tok(5u) : make_uint2(0u, 0u);
                                    dot_tok(xv4, i_acc[4]);
                                    if (m_cnt > 5u) dot_tok(xv5, i_acc[5]);
                                }
                                if constexpr (MAX_M > 6) {
                                    if (m_cnt > 6u) {
                                        const uint2 xv6 = load_tok(6u);
                                        const uint2 xv7 = (m_cnt > 7u) ? load_tok(7u) : make_uint2(0u, 0u);
                                        dot_tok(xv6, i_acc[6]);
                                        if (m_cnt > 7u) dot_tok(xv7, i_acc[7]);
                                    }
                                }
                            }
                        });
                }

                #pragma unroll
                for (int m = 0; m < MAX_M; ++m) {
                    if (m < static_cast<int>(m_cnt)) {
                        i_acc[m] += hix2_shfl_xor_i32<1>(i_acc[m]);
                    }
                }
                if ((lane & 1u) == 0u) {
                    const uint32_t r = lane >> 1;
                    const float bs = blk_per_kt
                        ? hix2_h_bits2f(bs_in_lds ? s_bs[r][blk_idx] : blk_scale[(static_cast<size_t>(rt) * 16 + r) * n_blk_k + blk_idx])
                        : 1.0f;
                    #pragma unroll
                    for (int m = 0; m < MAX_M; ++m) {
                        if (m < static_cast<int>(m_cnt)) {
                            f_acc[m] += static_cast<float>(i_acc[m]) * bs;
                        }
                    }
                }
                pos = seg_end;
            }
        }
    }
    if ((lane & 1u) == 0u) {
        const uint32_t r = lane >> 1;
        #pragma unroll
        for (int m = 0; m < MAX_M; ++m) {
            if (m < static_cast<int>(m_cnt)) s_f[wave_s][m][r] = f_acc[m];
        }
    }

    __syncthreads();
    if (wave_s == 0u && lane < 16u) {
        const uint32_t row = rt * 16u + lane;
        const bool apply_rs = (desc->flags & HIX2_HI2V6_FLAG_APPLY_RS) != 0u;
        const float rs = apply_rs ? reinterpret_cast<G_CPTR(float)>(desc->row_scale_va)[row] : 1.0f;
        const float bs = single_blk ? hix2_h_bits2f(blk_scale[row]) : 1.0f;
        const float sc_rb = rs * bs;
        G_CPTR(float) x_sc = reinterpret_cast<G_CPTR(float)>(x_sc_va);

        #pragma unroll
        for (int m = 0; m < MAX_M; ++m) {
            if (m < static_cast<int>(m_cnt)) {
                float sum = 0.0f;
                for (uint32_t w = 0u; w < n_waves; ++w) sum += s_f[w][m][lane];
                const uint32_t xr = get_xrow(static_cast<uint32_t>(m));
                const uint32_t op = get_op(static_cast<uint32_t>(m));
                const float val = sum * (x_sc[xr] * sc_rb);
                const uint64_t dst_idx = static_cast<uint64_t>(op) * out_stride + row;
                if (out_f32 != 0u) {
                    reinterpret_cast<G_PTR(float)>(out_va)[dst_idx] = val;
                } else {
                    reinterpret_cast<G_PTR(uint16_t)>(out_va)[dst_idx] = hix2_f2h_bits(val);
                }
            }
        }
    }
}

template <int MAX_M>
__device__ __forceinline__ void v6_gemv_a8_multi_dense_impl(Hix2V5GemvA8Args args) {
    const uint32_t rt = static_cast<uint32_t>(blockIdx.x);
    const uint32_t m_base = static_cast<uint32_t>(blockIdx.y) * static_cast<uint32_t>(MAX_M);
    if (m_base >= args.m_tokens) return;
    const uint32_t rem = args.m_tokens - m_base;
    const uint32_t m_cnt = (rem < static_cast<uint32_t>(MAX_M)) ? rem : static_cast<uint32_t>(MAX_M);

    G_CPTR(Hix2Hi2V6Desc) desc = reinterpret_cast<G_CPTR(Hix2Hi2V6Desc)>(args.desc_va);
    const uint32_t n_rt = desc->r_total / HIX2_HI2V6_TILE_H;
    if (rt >= n_rt) return;

    const uint32_t tid = static_cast<uint32_t>(threadIdx.x);
    const uint32_t wave = tid >> 5;
    const uint32_t lane = tid & 31u;
    if ((hix2_readfirst_u32(desc->flags) & HIX2_HI2V6_FLAG_SOA) == 0u) {
        v6_gemv_a8_multi_coop_non_soa<MAX_M, false>(
            desc, rt, wave, lane, m_cnt, m_base, 0u, 0u, 0u, 0u,
            args.x_i8_va, args.x_sc_va, args.out_va, args.out_stride, args.out_f32);
        return;
    }
    if (wave >= 4u) return;
    V6MultiRowVal mv = {};
    if (hix2_readfirst_u32(static_cast<uint32_t>(desc->uniform_cid)) == 23u) {
        v6_gemv_a8_multi_dot_soa23<MAX_M, false>(desc, rt, wave, lane, m_cnt, m_base, 0u, 0u, args.x_i8_va, mv);
        v6_gemv_a8_multi_store<MAX_M, false>(desc, rt, wave, lane, m_cnt, m_base, 0u, 0u, 0u, 0u, args.x_sc_va, args.out_va, args.out_stride, args.out_f32, mv);
        return;
    }
    v6_gemv_a8_multi_dot<MAX_M, false>(desc, rt, wave, lane, m_cnt, m_base, 0u, 0u, args.x_i8_va, mv);
    v6_gemv_a8_multi_store<MAX_M, false>(desc, rt, wave, lane, m_cnt, m_base, 0u, 0u, 0u, 0u, args.x_sc_va, args.out_va, args.out_stride, args.out_f32, mv);
}

__device__ __forceinline__ void v6_unrot_out_128_tile(
    uint64_t in_va,
    uint64_t out_va,
    G_CPTR(float) row_scale,
    uint64_t off,
    uint32_t tile_col,
    uint32_t row_off,
    uint32_t seed,
    uint32_t is_f32,
    uint32_t lane) {
    float a[4];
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
    if (row_scale != nullptr) {
        const float4 rs = *reinterpret_cast<G_CPTR(float4)>(row_scale + tile_col);
        a[0] *= rs.x;
        a[1] *= rs.y;
        a[2] *= rs.z;
        a[3] *= rs.w;
    }

    if (is_f32 != 0u) {
        *reinterpret_cast<G_PTR(float4)>(reinterpret_cast<G_PTR(float)>(out_va) + off) =
            make_float4(a[0], a[1], a[2], a[3]);
    } else {
        const uint32_t lo = hix2_pack_h2_bits(a[0], a[1]);
        const uint32_t hi = hix2_pack_h2_bits(a[2], a[3]);
        *reinterpret_cast<G_PTR(uint2)>(reinterpret_cast<G_PTR(uint16_t)>(out_va) + off) = make_uint2(lo, hi);
    }
}

} // namespace

// ---------------------------------------------------------------------------
// 1. Decode GEMV Kernels (gfx1030 10w/simd <= 96 VGPRs)
// ---------------------------------------------------------------------------
extern "C" __global__ __launch_bounds__(64, 8)
void hix2_v6_gemv_a8(Hix2V5GemvA8Args args) {
    const uint32_t rt = static_cast<uint32_t>(blockIdx.x);
    const uint32_t pid = static_cast<uint32_t>(blockIdx.y);
    const uint32_t tid = static_cast<uint32_t>(threadIdx.x);
    const uint32_t half = tid >> 5;
    const uint32_t lane = tid & 31u;
    if (pid >= args.m_tokens) return;

    G_CPTR(Hix2Hi2V6Desc) desc = reinterpret_cast<G_CPTR(Hix2Hi2V6Desc)>(args.desc_va);
    uint32_t xrow = pid;
    if (args.router_ids_va != 0ull) {
        const uint32_t eid = reinterpret_cast<G_CPTR(uint32_t)>(args.router_ids_va)[pid] % args.expert_mod;
        desc = &desc[eid];
        xrow = (args.x_src_div > 1u) ? (pid / args.x_src_div) : pid;
    }

    const int n_rt = static_cast<int>(desc->r_total / HIX2_HI2V6_TILE_H);
    const int n_kt = static_cast<int>(desc->k_cols / HIX2_HI2V6_TILE_W);
    if (static_cast<int>(rt) >= n_rt) return;

    const bool has_bs = (desc->blk_scale_va != 0ull);
    const bool single_blk = has_bs && (desc->blk_k == desc->k_cols);
    const bool blk_per_kt = has_bs && !single_blk;
    V6HalfAccum acc;
#if defined(HIX2_RDNA3)
    if (args.use_slc != 0u) {
        v6_gemv_a8_half_accum<true>(desc, rt, xrow, static_cast<int>(half), static_cast<int>(lane), 32, n_kt, args.x_i8_va, blk_per_kt, acc);
    } else {
        v6_gemv_a8_half_accum<false>(desc, rt, xrow, static_cast<int>(half), static_cast<int>(lane), 32, n_kt, args.x_i8_va, blk_per_kt, acc);
    }
#else
    v6_gemv_a8_half_accum<false>(desc, rt, xrow, static_cast<int>(half), static_cast<int>(lane), 32, n_kt, args.x_i8_va, blk_per_kt, acc);
#endif
    v6_gemv_a8_store_half(args, desc, rt, pid, xrow, half, lane, acc.reduce(lane), single_blk);
}

extern "C" __global__ __launch_bounds__(128, 4)
void hix2_v6_gemv_a8_cta_sk4(Hix2V5GemvA8Args args) {
    __shared__ float lds_red[2][2][8];
    const uint32_t rt = static_cast<uint32_t>(blockIdx.x);
    const uint32_t pid = static_cast<uint32_t>(blockIdx.y);
    const uint32_t tid = static_cast<uint32_t>(threadIdx.x);
    const uint32_t wave = tid >> 5;
    const uint32_t half = wave & 1u;
    const uint32_t sk_part = wave >> 1;
    const uint32_t lane = tid & 31u;
    if (pid >= args.m_tokens) return;

    G_CPTR(Hix2Hi2V6Desc) desc = reinterpret_cast<G_CPTR(Hix2Hi2V6Desc)>(args.desc_va);
    uint32_t xrow = pid;
    if (args.router_ids_va != 0ull) {
        const uint32_t eid = reinterpret_cast<G_CPTR(uint32_t)>(args.router_ids_va)[pid] % args.expert_mod;
        desc = &desc[eid];
        xrow = (args.x_src_div > 1u) ? (pid / args.x_src_div) : pid;
    }

    const int n_rt = static_cast<int>(desc->r_total / HIX2_HI2V6_TILE_H);
    const int n_kt = static_cast<int>(desc->k_cols / HIX2_HI2V6_TILE_W);
    if (static_cast<int>(rt) >= n_rt) return;

    const bool has_bs = (desc->blk_scale_va != 0ull);
    const bool single_blk = has_bs && (desc->blk_k == desc->k_cols);
    const bool blk_per_kt = has_bs && !single_blk;
    V6HalfAccum acc;
#if defined(HIX2_RDNA3)
    if (args.use_slc != 0u) {
        v6_gemv_a8_half_accum<true>(desc, rt, xrow, static_cast<int>(half), static_cast<int>(sk_part * 32u + lane), 64, n_kt, args.x_i8_va, blk_per_kt, acc);
    } else {
        v6_gemv_a8_half_accum<false>(desc, rt, xrow, static_cast<int>(half), static_cast<int>(sk_part * 32u + lane), 64, n_kt, args.x_i8_va, blk_per_kt, acc);
    }
#else
    v6_gemv_a8_half_accum<false>(desc, rt, xrow, static_cast<int>(half), static_cast<int>(sk_part * 32u + lane), 64, n_kt, args.x_i8_va, blk_per_kt, acc);
#endif
    const float w_acc = acc.reduce(lane);
    if (lane < 8u) {
        lds_red[sk_part][half][lane] = w_acc;
    }
    __syncthreads();
    if (sk_part == 0u && lane < 8u) {
        const float sum = lds_red[0][half][lane] + lds_red[1][half][lane];
        v6_gemv_a8_store_half(args, desc, rt, pid, xrow, half, lane, sum, single_blk);
    }
}

extern "C" __global__ __launch_bounds__(32, 8)
void hix2_v6_gemv_a8_smallk(Hix2V5GemvA8Args args) {
    const uint32_t pid = static_cast<uint32_t>(blockIdx.y);
    const uint32_t lane = static_cast<uint32_t>(threadIdx.x) & 31u;
    if (pid >= args.m_tokens) return;

    G_CPTR(Hix2Hi2V6Desc) desc = reinterpret_cast<G_CPTR(Hix2Hi2V6Desc)>(args.desc_va);
    uint32_t xrow = pid;
    if (args.router_ids_va != 0ull) {
        const uint32_t eid = reinterpret_cast<G_CPTR(uint32_t)>(args.router_ids_va)[pid] % args.expert_mod;
        desc = &desc[eid];
        xrow = (args.x_src_div > 1u) ? (pid / args.x_src_div) : pid;
    }

    const int n_rt = static_cast<int>(desc->r_total / HIX2_HI2V6_TILE_H);
    const int n_kt = static_cast<int>(desc->k_cols / HIX2_HI2V6_TILE_W);
    if (n_kt <= 0 || n_kt > 16) return;

#if defined(HIX2_RDNA3)
    if (args.use_slc != 0u) {
        v6_gemv_a8_smallk_body<true>(args, desc, pid, xrow, lane, n_rt, n_kt);
    } else {
        v6_gemv_a8_smallk_body<false>(args, desc, pid, xrow, lane, n_rt, n_kt);
    }
#else
    v6_gemv_a8_smallk_body<false>(args, desc, pid, xrow, lane, n_rt, n_kt);
#endif
}

extern "C" __global__ __launch_bounds__(512) __attribute__((amdgpu_waves_per_eu(8, 12)))
void hix2_v6_gemv_a8_m4(Hix2V5GemvA8Args args) {
    v6_gemv_a8_multi_dense_impl<4>(args);
}

extern "C" __global__ __launch_bounds__(512) __attribute__((amdgpu_waves_per_eu(8, 12)))
void hix2_v6_gemv_a8_m6(Hix2V5GemvA8Args args) {
    v6_gemv_a8_multi_dense_impl<6>(args);
}

extern "C" __global__ __launch_bounds__(512) __attribute__((amdgpu_waves_per_eu(8, 12)))
void hix2_v6_gemv_a8_m8(Hix2V5GemvA8Args args) {
    v6_gemv_a8_multi_dense_impl<8>(args);
}

extern "C" __global__ __launch_bounds__(512) __attribute__((amdgpu_waves_per_eu(8, 12)))
void hix2_v6_gemv_a8_grouped(Hix2V5GemvA8GroupedArgs args) {
    const uint32_t rt = static_cast<uint32_t>(blockIdx.x);
    const uint32_t g_idx = static_cast<uint32_t>(blockIdx.y);
    const uint32_t n_uniq = hix2_readfirst_u32(*reinterpret_cast<G_CPTR(uint32_t)>(args.num_uniq_va));
    if (g_idx >= n_uniq) return;

    G_CPTR(Hix2MoeUniqueGroup) grp = reinterpret_cast<G_CPTR(Hix2MoeUniqueGroup)>(args.groups_va) + g_idx;
    const uint32_t eid = hix2_readfirst_u32(grp->eid);
    const uint32_t raw_cnt = hix2_readfirst_u32(grp->count);
    if (raw_cnt == 0u || static_cast<int32_t>(eid) < 0) return;
    const uint32_t m_cnt = (raw_cnt <= 6u) ? raw_cnt : 6u;

    G_CPTR(Hix2Hi2V6Desc) desc = reinterpret_cast<G_CPTR(Hix2Hi2V6Desc)>(args.desc_va) + eid;
    const uint32_t n_rt = desc->r_total / HIX2_HI2V6_TILE_H;
    if (rt >= n_rt) return;

    const uint32_t tid = static_cast<uint32_t>(threadIdx.x);
    const uint32_t wave = tid >> 5;
    const uint32_t lane = tid & 31u;
    const uint32_t xr_lo_raw = hix2_readfirst_u32(*reinterpret_cast<G_CPTR(uint32_t)>(&grp->xrow[0]));
    const uint32_t xr_hi_raw = hix2_readfirst_u32(*reinterpret_cast<G_CPTR(uint32_t)>(&grp->xrow[4]));
    const uint32_t op_lo = hix2_readfirst_u32(*reinterpret_cast<G_CPTR(uint32_t)>(&grp->out_pid[0]));
    const uint32_t op_hi = hix2_readfirst_u32(*reinterpret_cast<G_CPTR(uint32_t)>(&grp->out_pid[4]));
    const uint32_t xr_lo = (args.x_is_pid != 0u) ? op_lo : xr_lo_raw;
    const uint32_t xr_hi = (args.x_is_pid != 0u) ? op_hi : xr_hi_raw;

    if ((hix2_readfirst_u32(desc->flags) & HIX2_HI2V6_FLAG_SOA) == 0u) {
        v6_gemv_a8_multi_coop_non_soa<6, true>(
            desc, rt, wave, lane, m_cnt, 0u, xr_lo, xr_hi, op_lo, op_hi,
            args.x_i8_va, args.x_sc_va, args.out_va, args.out_stride, args.out_f32);
        return;
    }

    if (wave >= 4u) return;

    V6MultiRowVal mv = {};
    if (hix2_readfirst_u32(static_cast<uint32_t>(desc->uniform_cid)) == 23u) {
        v6_gemv_a8_multi_dot_soa23<6, true>(desc, rt, wave, lane, m_cnt, 0u, xr_lo, xr_hi, args.x_i8_va, mv);
        v6_gemv_a8_multi_store<6, true>(desc, rt, wave, lane, m_cnt, 0u, xr_lo, xr_hi, op_lo, op_hi, args.x_sc_va, args.out_va, args.out_stride, args.out_f32, mv);
        return;
    }
    v6_gemv_a8_multi_dot<6, true>(desc, rt, wave, lane, m_cnt, 0u, xr_lo, xr_hi, args.x_i8_va, mv);
    v6_gemv_a8_multi_store<6, true>(desc, rt, wave, lane, m_cnt, 0u, xr_lo, xr_hi, op_lo, op_hi, args.x_sc_va, args.out_va, args.out_stride, args.out_f32, mv);
}

// ---------------------------------------------------------------------------
// 2. Prefill & MoE Aligned GEMM (BM=16 / BM=32 / BM=64, BN=64) + Split-K
// ---------------------------------------------------------------------------
#if defined(HIX2_RDNA3)
extern "C" __global__ __launch_bounds__(128, 2)
#else
extern "C" __global__ __launch_bounds__(64, 4)
#endif
void hix2_v6_gemm_a8(Hix2V5GemmA8Args args) {
    v6_gemm_a8_impl<32, false>(args);
}

#if defined(HIX2_RDNA3)
extern "C" __global__ __launch_bounds__(128, 2)
#else
extern "C" __global__ __launch_bounds__(64, 4)
#endif
void hix2_v6_gemm_a8_splitk(Hix2V5GemmA8Args args) {
    v6_gemm_a8_impl<32, true>(args);
}

#if defined(HIX2_RDNA3)
extern "C" __global__ __launch_bounds__(128, 2)
#else
extern "C" __global__ __launch_bounds__(64, 8)
#endif
void hix2_v6_gemm_a8_bm16(Hix2V5GemmA8Args args) {
    v6_gemm_a8_impl<16, false>(args);
}

#if defined(HIX2_RDNA3)
extern "C" __global__ __launch_bounds__(128, 2)
#else
extern "C" __global__ __launch_bounds__(64, 8)
#endif
void hix2_v6_gemm_a8_bm16_splitk(Hix2V5GemmA8Args args) {
    v6_gemm_a8_impl<16, true>(args);
}

#if defined(HIX2_RDNA3)
extern "C" __global__ __launch_bounds__(128, 1)
#else
extern "C" __global__ __launch_bounds__(128, 2)
#endif
void hix2_v6_gemm_a8_bm64(Hix2V5GemmA8Args args) {
    v6_gemm_a8_impl<64, false>(args);
}

#if defined(HIX2_RDNA3)
extern "C" __global__ __launch_bounds__(128, 1)
#else
extern "C" __global__ __launch_bounds__(128, 2)
#endif
void hix2_v6_gemm_a8_bm64_splitk(Hix2V5GemmA8Args args) {
    v6_gemm_a8_impl<64, true>(args);
}

#if defined(HIX2_RDNA3)
extern "C" __global__ __launch_bounds__(256)
#else
extern "C" __global__ __launch_bounds__(256) __attribute__((amdgpu_waves_per_eu(8, 8)))
#endif
void hix2_v6_gemm_a8_bm64_bn128(Hix2V5GemmA8Args args) {
    v6_gemm_a8_bm64_bn128_impl<false>(args);
}

#if defined(HIX2_RDNA3)
extern "C" __global__ __launch_bounds__(256)
#else
extern "C" __global__ __launch_bounds__(256) __attribute__((amdgpu_waves_per_eu(8, 8)))
#endif
void hix2_v6_gemm_a8_bm64_bn128_plain8(Hix2V5GemmA8Args args) {
    v6_gemm_a8_bm64_bn128_impl<true>(args);
}

extern "C" __global__ __launch_bounds__(256)
void hix2_v6_splitk_reduce(Hix2V5SplitKReduceArgs args) {
    const uint32_t row = static_cast<uint32_t>(blockIdx.x) * 256u + static_cast<uint32_t>(threadIdx.x);
    const uint32_t m = static_cast<uint32_t>(blockIdx.y);
    if (row >= args.r_total || m >= args.m_tokens) return;

    G_CPTR(float) part = reinterpret_cast<G_CPTR(float)>(args.partial_va);
    const uint64_t plane_stride = static_cast<uint64_t>(args.m_tokens) * args.r_total;
    const uint64_t elem_off = static_cast<uint64_t>(m) * args.r_total + row;

    float acc = 0.0f;
    for (uint32_t z = 0u; z < args.split_k; ++z) {
        acc += part[static_cast<uint64_t>(z) * plane_stride + elem_off];
    }

    const float rs = (args.row_scale_va != 0ull) ? reinterpret_cast<G_CPTR(float)>(args.row_scale_va)[row] : 1.0f;
    const float xm = (args.x_sc_va != 0ull) ? reinterpret_cast<G_CPTR(float)>(args.x_sc_va)[m] : 1.0f;
    const uint64_t out_off = static_cast<uint64_t>(m) * args.out_stride + row;
    float prod = acc * (rs * xm);
    asm volatile("" : "+v"(prod));
    if (args.out_f32 != 0u) {
        reinterpret_cast<G_PTR(float)>(args.out_va)[out_off] = prod;
    } else {
        reinterpret_cast<G_PTR(uint16_t)>(args.out_va)[out_off] = hix2_f2h_bits(prod);
    }
}

// ---------------------------------------------------------------------------
// 3. Fused Post-Unrotation + outer_svh row_scale Epilogues (0 LDS, in-place)
// ---------------------------------------------------------------------------
extern "C" __global__ __launch_bounds__(64)
void hix2_v6_unrot_out_128(Hix2V6UnrotOut128Args args) {
    const uint32_t wave_idx = static_cast<uint32_t>(blockIdx.x) * 2u + (static_cast<uint32_t>(threadIdx.x) >> 5);
    const uint32_t tiles_per_tok = args.n_cols >> 7;
    if (wave_idx >= args.m_tokens * tiles_per_tok) return;

    const uint32_t m = ((tiles_per_tok & (tiles_per_tok - 1u)) == 0u)
        ? (wave_idx >> (static_cast<uint32_t>(__ffs(static_cast<int>(tiles_per_tok))) - 1u))
        : (wave_idx / tiles_per_tok);
    const uint32_t t = ((tiles_per_tok & (tiles_per_tok - 1u)) == 0u)
        ? (wave_idx & (tiles_per_tok - 1u))
        : (wave_idx % tiles_per_tok);
    const uint32_t lane = static_cast<uint32_t>(threadIdx.x) & 31u;
    const uint32_t tile_col = t * 128u + lane * 4u;
    const uint32_t stride = (args.out_stride != 0u) ? args.out_stride : args.n_cols;
    const uint64_t off = static_cast<uint64_t>(m) * stride + tile_col;
    G_CPTR(float) rs_ptr = reinterpret_cast<G_CPTR(float)>(args.row_scale_va);
    v6_unrot_out_128_tile(args.in_va, args.out_va, rs_ptr, off, tile_col, args.row_off, args.seed, args.is_f32, lane);
}

extern "C" __global__ __launch_bounds__(64)
void hix2_v6_unrot_out_128_moe(Hix2V6MulRowScaleMoeArgs args) {
    const uint32_t wave_idx = static_cast<uint32_t>(blockIdx.x) * 2u + (static_cast<uint32_t>(threadIdx.x) >> 5);
    const uint32_t tiles_per_tok = args.n_cols >> 7;
    if (wave_idx >= args.pairs * tiles_per_tok) return;

    const uint32_t p = ((tiles_per_tok & (tiles_per_tok - 1u)) == 0u)
        ? (wave_idx >> (static_cast<uint32_t>(__ffs(static_cast<int>(tiles_per_tok))) - 1u))
        : (wave_idx / tiles_per_tok);
    const uint32_t t = ((tiles_per_tok & (tiles_per_tok - 1u)) == 0u)
        ? (wave_idx & (tiles_per_tok - 1u))
        : (wave_idx % tiles_per_tok);
    const uint32_t lane = static_cast<uint32_t>(threadIdx.x) & 31u;
    const uint32_t tile_col = t * 128u + lane * 4u;
    const uint64_t off = static_cast<uint64_t>(p) * args.n_cols + tile_col;
    const uint32_t ep_w = (args._pad >> 8) & 0xFFu;
    const uint32_t ep_r = (args._pad >> 16) & 0xFFu;
    const uint32_t geid = hix2_readfirst_u32(reinterpret_cast<G_CPTR(uint32_t)>(args.router_ids_va)[p]) % args.expert_mod;
    if (ep_w > 1u && ((geid % ep_w) != ep_r)) return;
    const uint32_t eid = (ep_w > 1u) ? (geid / ep_w) : geid;
    const Hix2Hi2V6Desc& d = reinterpret_cast<G_CPTR(Hix2Hi2V6Desc)>(args.descs_va)[eid];
    const bool apply_rs = (d.flags & HIX2_HI2V6_FLAG_APPLY_RS) != 0u;
    G_CPTR(float) rs_ptr = (!apply_rs && d.row_scale_va != 0ull) ? reinterpret_cast<G_CPTR(float)>(d.row_scale_va) : nullptr;
    v6_unrot_out_128_tile(args.inout_va, args.inout_va, rs_ptr, off, tile_col, d.row_off, d.row_seed, args._pad & 1u, lane);
}

extern "C" __global__ __launch_bounds__(256)
void hix2_v6_mul_row_scale(Hix2V6MulRowScaleArgs args) {
    const uint32_t idx = static_cast<uint32_t>(blockIdx.x) * 256u + static_cast<uint32_t>(threadIdx.x);
    const uint32_t total = args.m_tokens * args.n_cols;
    if (idx >= total) return;
    const uint32_t m = idx / args.n_cols;
    const uint32_t c = idx - m * args.n_cols;
    const float rs = reinterpret_cast<G_CPTR(float)>(args.row_scale_va)[c];
    const uint64_t off = static_cast<uint64_t>(m) * args.out_stride + c;
    if (args.is_f32 != 0u) {
        G_PTR(float) p = reinterpret_cast<G_PTR(float)>(args.inout_va);
        p[off] = p[off] * rs;
    } else {
        G_PTR(uint16_t) p = reinterpret_cast<G_PTR(uint16_t)>(args.inout_va);
        p[off] = hix2_f2h_bits(hix2_h_bits2f(p[off]) * rs);
    }
}

extern "C" __global__ __launch_bounds__(256)
void hix2_v6_mul_row_scale_moe(Hix2V6MulRowScaleMoeArgs args) {
    const uint32_t c = static_cast<uint32_t>(blockIdx.x) * 256u + static_cast<uint32_t>(threadIdx.x);
    const uint32_t p = static_cast<uint32_t>(blockIdx.y);
    if (p >= args.pairs || c >= args.n_cols) return;
    const uint32_t ep_w = (args._pad >> 8) & 0xFFu;
    const uint32_t ep_r = (args._pad >> 16) & 0xFFu;
    const uint32_t geid = static_cast<uint32_t>(reinterpret_cast<G_CPTR(int32_t)>(args.router_ids_va)[p]) % args.expert_mod;
    if (ep_w > 1u && ((geid % ep_w) != ep_r)) return;
    const uint32_t eid = (ep_w > 1u) ? (geid / ep_w) : geid;
    const Hix2Hi2V6Desc& d = reinterpret_cast<G_CPTR(Hix2Hi2V6Desc)>(args.descs_va)[eid];
    const float rs = reinterpret_cast<G_CPTR(float)>(d.row_scale_va)[c];
    const uint64_t off = static_cast<uint64_t>(p) * args.n_cols + c;
    G_PTR(uint16_t) out = reinterpret_cast<G_PTR(uint16_t)>(args.inout_va);
    out[off] = hix2_f2h_bits(hix2_h_bits2f(out[off]) * rs);
}
