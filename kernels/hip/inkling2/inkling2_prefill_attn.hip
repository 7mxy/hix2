#pragma STDC FP_CONTRACT OFF
#include "hix2_abi.h"
#include "hix2_common.h"
#include "hix2_inkling2_attn.h"
#include "hix2_kir_math.h"
#include "hix2_kir_mma.h"
#include "hix2_kir_reduce.h"
#include "hix2_wmma.h"

static constexpr uint32_t kHeadDim = 128u;
static constexpr uint32_t kDRel = 16u;
static constexpr uint32_t kRecBytesI8 = HIX2_KV_INT8_HEAD_BYTES;
static constexpr float kAttnScale128 = 0.08838834764831845f;
static constexpr float kLn2 = 0.6931471805599453f;
static constexpr float kAttnScale128_L2 = kAttnScale128 * hix2_kir::kLog2e;

static constexpr int kTileBR = 16;
static constexpr int kTileBC = 64;
static constexpr int kTileThreads = 128;

// Avoid amdgpu_waves_per_eu(2, 2) on RDNA3 (inflates .amdhsa_next_free_vgpr to 241);
// min=1 lets both RDNA2 and RDNA3 use full VGPR budget for in-wave prefetching.
#define HIX2_PREFILL_ATTN_BOUNDS __launch_bounds__(kTileThreads, 1)

template <int N>
__device__ __forceinline__ uint32_t dpp_row_share(uint32_t v) {
    return static_cast<uint32_t>(__builtin_amdgcn_update_dpp(0, static_cast<int>(v), 0x150 + N, 0xF, 0xF, false));
}

// ---------------------------------------------------------------------------
// 1. Batched Paged KV Prep (read-only k_state/v_state): grid=(nkv, m_tokens)
// ---------------------------------------------------------------------------
extern "C" __global__ __launch_bounds__(128)
void hix2_prefill_kv_prep_paged(Hix2PrefillKvPrepArgs args) {
    const uint32_t kvh = static_cast<uint32_t>(blockIdx.x);
    const uint32_t m = static_cast<uint32_t>(blockIdx.y);
    const uint32_t d = static_cast<uint32_t>(threadIdx.x);
    if (kvh >= args.num_kv_heads || m >= args.m_tokens || d >= args.head_dim) return;

    __shared__ float sm_sq[4];

    const uint32_t wave = d >> 5;
    const uint32_t lane = d & 31u;
    const uint32_t nkv = args.num_kv_heads;
    const uint32_t D = args.head_dim;
    const uint32_t channels = nkv * D;
    const uint32_t ch = kvh * D + d;
    const uint32_t seq_pos = args.seq_pos_start + m;
    const uint32_t eff_pos = (args.window > 0u) ? (seq_pos & (args.window - 1u)) : seq_pos;
    G_CPTR(uint32_t) blk_tbl = reinterpret_cast<G_CPTR(uint32_t)>(args.block_table_va);
    const uint32_t phys_blk = blk_tbl[eff_pos / args.block_size];
    const uint32_t slot = eff_pos & (args.block_size - 1u);
    G_PTR(uint8_t) kv_pool = reinterpret_cast<G_PTR(uint8_t)>(args.kv_pool_va);

    #pragma nounroll
    for (uint32_t side = 0u; side < 2u; ++side) {
        G_CPTR(uint16_t) raw_ptr = reinterpret_cast<G_CPTR(uint16_t)>((side == 0u) ? args.k_raw_va : args.v_raw_va);
        G_CPTR(float) st_ptr = reinterpret_cast<G_CPTR(float)>((side == 0u) ? args.k_state_va : args.v_state_va);
        G_CPTR(float) w_ptr = reinterpret_cast<G_CPTR(float)>((side == 0u) ? args.k_w_va : args.v_w_va);
        G_CPTR(float) dyn_ptr = reinterpret_cast<G_CPTR(float)>((side == 0u) ? args.dyn_k_va : args.dyn_v_va);

        const float x0 = hix2_kir::f16_bits_to_f32(raw_ptr[static_cast<uint64_t>(m) * channels + ch]);
        const float h1 = (seq_pos >= 1u)
            ? ((m >= 1u) ? hix2_kir::f16_bits_to_f32(raw_ptr[static_cast<uint64_t>(m - 1u) * channels + ch]) : st_ptr[0u * channels + ch])
            : 0.0f;
        const float h2 = (seq_pos >= 2u)
            ? ((m >= 2u) ? hix2_kir::f16_bits_to_f32(raw_ptr[static_cast<uint64_t>(m - 2u) * channels + ch]) : st_ptr[static_cast<uint64_t>(1u - m) * channels + ch])
            : 0.0f;
        const float h3 = (seq_pos >= 3u)
            ? ((m >= 3u) ? hix2_kir::f16_bits_to_f32(raw_ptr[static_cast<uint64_t>(m - 3u) * channels + ch]) : st_ptr[static_cast<uint64_t>(2u - m) * channels + ch])
            : 0.0f;

        const uint64_t d_off = static_cast<uint64_t>(m) * (nkv * 4u) + kvh * 4u;
        const float val = hix2_inkling2_sconv4_eval(
            x0, h1, h2, h3, seq_pos, w_ptr, dyn_ptr, d_off, channels, ch, args.is_dynamic);
        const float tot_sq = hix2_kir::block_sum_f32<128>(val * val, d, sm_sq);
        const float mul = (side == 0u)
            ? fminf(1.0f, args.qk_clip / (sqrtf(tot_sq) + 1.0e-6f))
            : rsqrtf(tot_sq / static_cast<float>(D) + args.rms_eps);

        const float norm_val = val * mul;
        const uint64_t head_slot = ((static_cast<uint64_t>(phys_blk) * args.block_size + slot) * nkv + kvh) * 2u + side;
        if (args.kv_mode == HIX2_KV_MODE_FP16) {
            reinterpret_cast<G_PTR(uint16_t)>(kv_pool)[head_slot * D + d] = hix2_kir::f32_to_f16_bits_rn(norm_val);
        } else {
            const uint32_t rec_bytes = D + 4u * (D >> 5);
            G_PTR(uint8_t) rec = kv_pool + head_slot * rec_bytes;
            hix2_kv_quant_group32_write(norm_val, wave, lane, D, rec);
        }
        __syncthreads();
    }
}

// ---------------------------------------------------------------------------
// 2. Commit final 3 raw tokens into k_state / v_state: grid=(nkv), block=(128)
// ---------------------------------------------------------------------------
extern "C" __global__ __launch_bounds__(128)
void hix2_prefill_kv_state_commit(Hix2PrefillKvStateCommitArgs args) {
    const uint32_t kvh = static_cast<uint32_t>(blockIdx.x);
    const uint32_t d = static_cast<uint32_t>(threadIdx.x);
    const uint32_t M = args.m_tokens;
    if (kvh >= args.num_kv_heads || d >= args.head_dim || M == 0u) return;

    const uint32_t channels = args.num_kv_heads * args.head_dim;
    const uint32_t ch = kvh * args.head_dim + d;
    for (uint32_t side = 0u; side < 2u; ++side) {
        G_CPTR(uint16_t) raw_ptr = reinterpret_cast<G_CPTR(uint16_t)>((side == 0u) ? args.k_raw_va : args.v_raw_va);
        G_PTR(float) st_ptr = reinterpret_cast<G_PTR(float)>((side == 0u) ? args.k_state_va : args.v_state_va);
        const float n0 = hix2_kir::f16_bits_to_f32(raw_ptr[static_cast<uint64_t>(M - 1u) * channels + ch]);
        const float n1 = (M >= 2u) ? hix2_kir::f16_bits_to_f32(raw_ptr[static_cast<uint64_t>(M - 2u) * channels + ch]) : st_ptr[0u * channels + ch];
        const float n2 = (M >= 3u)
            ? hix2_kir::f16_bits_to_f32(raw_ptr[static_cast<uint64_t>(M - 3u) * channels + ch])
            : ((M == 2u) ? st_ptr[0u * channels + ch] : st_ptr[1u * channels + ch]);
        st_ptr[0u * channels + ch] = n0;
        st_ptr[1u * channels + ch] = n1;
        st_ptr[2u * channels + ch] = n2;
    }
}

// ---------------------------------------------------------------------------
// 3. Tiled GQA=3 FlashAttention Prefill (BR=16, BC=64, 128 threads, FP16 & INT8 KV)
// ---------------------------------------------------------------------------
template <bool IsFp16>
__device__ __forceinline__ hix2_kir::u32x4 load_kv_blk_16B(
    G_CPTR(uint8_t) blk_va,
    uint32_t voff_data,
    uint32_t voff_meta,
    uint32_t use_slc) {
    if constexpr (IsFp16) {
        const uint4 v = (use_slc != 0u)
            ? hix2_kir::load_uint4<true>(reinterpret_cast<G_CPTR(uint4)>(blk_va + voff_data))
            : hix2_kir::load_uint4<false>(reinterpret_cast<G_CPTR(uint4)>(blk_va + voff_data));
        (void)voff_meta;
        return hix2_kir::u32x4{v.x, v.y, v.z, v.w};
    } else {
        (void)use_slc;
        const uint2 b8 = *reinterpret_cast<G_CPTR(uint2)>(blk_va + voff_data);
        const uint32_t meta = *reinterpret_cast<G_CPTR(uint32_t)>(blk_va + voff_meta);
        float sc, zp;
        hix2_kir::unpack_h2_word(meta, sc, zp);
        const v2h bias = {static_cast<__fp16>(1152.0f), static_cast<__fp16>(1152.0f)};
        auto dec2 = [sc, zp, bias](uint32_t u, uint32_t sel) -> uint32_t {
            const v2h q_h2 = __builtin_bit_cast(v2h, __builtin_amdgcn_perm(0x64006400u, u, sel)) - bias;
            const float f0 = fmaf(static_cast<float>(q_h2[0]), sc, zp);
            const float f1 = fmaf(static_cast<float>(q_h2[1]), sc, zp);
            return hix2_kir::pack_h2_bits_rn(f0, f1);
        };
        const uint32_t u0 = b8.x ^ 0x80808080u;
        const uint32_t u1 = b8.y ^ 0x80808080u;
        return hix2_kir::u32x4{
            dec2(u0, 0x05010500u),
            dec2(u0, 0x05030502u),
            dec2(u1, 0x05010500u),
            dec2(u1, 0x05030502u)
        };
    }
}

template <bool IsFp16, bool IsSplit>
__device__ __forceinline__ void prefill_attn_tiled_impl(const Hix2PrefillAttnSplitArgs& args) {
    constexpr int G = 3;
    constexpr int ROWS = kTileBR * G;  // 48
    constexpr int RGS = kTileThreads / 16;  // 8
    constexpr int TPT = kTileBR / RGS;      // 2
    constexpr int RPT = TPT * G;            // 6
    constexpr int NKR = kTileBC / RGS;      // 8
    constexpr int NVR = 32 / RGS;           // 4
    constexpr int DK = 136;
    __shared__ __attribute__((aligned(16))) uint16_t sQ[ROWS * DK];
    __shared__ __attribute__((aligned(16))) uint16_t sRel[ROWS * 16];
    __shared__ uint32_t s_blk[2][4];
#if defined(HIX2_RDNA3)
    constexpr int kSubBC = 32;
    constexpr int DV_SUB = 40;              // halves per V^T / P row (80 B = multiple of 16B for v4u32)
    __shared__ __attribute__((aligned(16))) uint32_t sKV[kHeadDim * DV_SUB / 2]; // covers sK[32*136/2] & sVt[128*40/2]
    __shared__ __attribute__((aligned(16))) uint16_t sP_wave[3][kTileBR * DV_SUB];
    uint16_t* const sVt = reinterpret_cast<uint16_t*>(sKV);
#else
    __shared__ __attribute__((aligned(16))) uint32_t sKV[kTileBC * DK / 2];
    uint32_t* const sV = sKV;
#endif
    uint16_t* const sK = reinterpret_cast<uint16_t*>(sKV);

    const int tid = static_cast<int>(threadIdx.x);
    uint32_t t_tile = static_cast<uint32_t>(blockIdx.x);
    uint32_t kvh = static_cast<uint32_t>(blockIdx.y);
    uint32_t split = 0u;
    if constexpr (IsSplit) {
        const uint32_t nx = static_cast<uint32_t>(gridDim.x);
        const uint32_t ny = static_cast<uint32_t>(gridDim.y);
        const uint32_t nz = static_cast<uint32_t>(gridDim.z);
        const uint32_t wg_id =
            t_tile + nx * (kvh + ny * static_cast<uint32_t>(blockIdx.z));
        const uint32_t stripe = wg_id / nx;
        t_tile = wg_id - stripe * nx;
        kvh = stripe / nz;
        split = stripe - kvh * nz;
    }
    const uint32_t kv_slc = (gridDim.x <= 1u) ? 1u : 0u;
    const uint32_t i0 = t_tile * kTileBR;
    if (kvh >= args.num_kv_heads || i0 >= args.m_tokens) return;
    const uint32_t ntok = ((args.m_tokens - i0) < static_cast<uint32_t>(kTileBR)) ? (args.m_tokens - i0) : static_cast<uint32_t>(kTileBR);
    const uint32_t p_first = args.seq_pos_start + i0;
    const uint32_t p_last = p_first + ntok - 1u;
    const uint32_t win = args.window;
    const uint32_t lo_all = (win > 0u && p_first >= win) ? (p_first - win + 1u) : 0u;
    const uint32_t hi_all = p_last + 1u;
    const uint32_t t0 = lo_all / static_cast<uint32_t>(kTileBC);
    const uint32_t t1 = (hi_all + static_cast<uint32_t>(kTileBC) - 1u) / static_cast<uint32_t>(kTileBC);

    const uint32_t nh = args.num_heads;
    const uint32_t nkv = args.num_kv_heads;
    const uint32_t t_lo = IsSplit ? (t0 + split * args.tiles_per_split) : t0;
    const uint32_t t_hi_raw = IsSplit ? (t_lo + args.tiles_per_split) : t1;
    const uint32_t t_hi = (t_hi_raw < t1) ? t_hi_raw : t1;

    if constexpr (IsSplit) {
        if (t_lo >= t_hi) {
            if (static_cast<uint32_t>(tid) < ntok * static_cast<uint32_t>(G)) {
                const uint32_t tq = static_cast<uint32_t>(tid) / static_cast<uint32_t>(G);
                const uint32_t g = static_cast<uint32_t>(tid) - tq * static_cast<uint32_t>(G);
                const uint32_t tg = i0 + tq;
                const uint32_t hq = kvh * static_cast<uint32_t>(G) + g;
                const uint64_t ml_idx = (static_cast<uint64_t>(split) * args.m_tokens + tg) * nh + hq;
                reinterpret_cast<G_PTR(float)>(args.split_m_va)[ml_idx] = -INFINITY;
                reinterpret_cast<G_PTR(float)>(args.split_l_va)[ml_idx] = 0.0f;
            }
            return;
        }
    }

    G_CPTR(uint16_t) q_base = reinterpret_cast<G_CPTR(uint16_t)>(args.q_raw_va);
    G_CPTR(float) qs_base = reinterpret_cast<G_CPTR(float)>(args.q_scale_va);
    G_CPTR(uint16_t) r_base = reinterpret_cast<G_CPTR(uint16_t)>(args.rel_raw_va);
    G_CPTR(float) rs_base = reinterpret_cast<G_CPTR(float)>(args.rel_scale_va);

    // 1. Load & L2-clip + log-scale Q into sQ
    for (int i = tid; i < ROWS * 16; i += kTileThreads) {
        const int row = i >> 4;
        const int cc = i & 15;
        const int tq = row / G;
        const int g = row - tq * G;
        float x[8];
        float ss = 0.0f, tau = 1.0f;
        if (static_cast<uint32_t>(tq) < ntok) {
            const uint32_t tg = i0 + static_cast<uint32_t>(tq);
            const uint32_t pg = args.seq_pos_start + tg;
            const uint32_t hq = kvh * G + static_cast<uint32_t>(g);
            const uint4 u = *reinterpret_cast<G_CPTR(uint4)>(q_base + (static_cast<uint64_t>(tg) * nh + hq) * kHeadDim + cc * 8);
            G_CPTR(float) sc = qs_base + hq * kHeadDim + cc * 8;
            const float4 s0 = *reinterpret_cast<G_CPTR(float4)>(sc);
            const float4 s1 = *reinterpret_cast<G_CPTR(float4)>(sc + 4);
            hix2_kir::unpack_h2_word(u.x, x[0], x[1]); x[0] *= s0.x; x[1] *= s0.y;
            hix2_kir::unpack_h2_word(u.y, x[2], x[3]); x[2] *= s0.z; x[3] *= s0.w;
            hix2_kir::unpack_h2_word(u.z, x[4], x[5]); x[4] *= s1.x; x[5] *= s1.y;
            hix2_kir::unpack_h2_word(u.w, x[6], x[7]); x[6] *= s1.z; x[7] *= s1.w;
            #pragma unroll
            for (int k = 0; k < 8; ++k) ss += x[k] * x[k];
            if (win == 0u) {
                tau = 1.0f + args.log_alpha * logf(fmaxf(static_cast<float>(pg + 1u) / args.log_n_floor, 1.0f));
            }
        } else {
            #pragma unroll
            for (int k = 0; k < 8; ++k) x[k] = 0.0f;
        }
        ss = hix2_dpp_add_step<1>(ss);
        ss = hix2_dpp_add_step<2>(ss);
        ss = hix2_dpp_add_step<4>(ss);
        ss = hix2_dpp_add_step<8>(ss);
        const float f = fminf(1.0f, args.qk_clip / (sqrtf(ss) + 1.0e-6f));
        uint32_t w[4];
        #pragma unroll
        for (int k = 0; k < 4; ++k) {
            float y0 = hix2_round_f16_f(x[2 * k] * f);
            float y1 = hix2_round_f16_f(x[2 * k + 1] * f);
            if (win == 0u) {
                y0 = hix2_round_f16_f(y0 * tau);
                y1 = hix2_round_f16_f(y1 * tau);
            }
            w[k] = hix2_kir::pack_h2_bits_rn(y0, y1);
        }
        *reinterpret_cast<uint4*>(sQ + row * DK + cc * 8) = make_uint4(w[0], w[1], w[2], w[3]);
    }

    // 2. Load & L2-clip + log-scale Rel into sRel
    {
        const bool act = tid < ROWS * 2;
        const int row = tid >> 1;
        const int hf = tid & 1;
        float x[8];
        float ss = 0.0f, tau = 1.0f;
        #pragma unroll
        for (int k = 0; k < 8; ++k) x[k] = 0.0f;
        if (act) {
            const int tq = row / G;
            const int g = row - tq * G;
            if (static_cast<uint32_t>(tq) < ntok) {
                const uint32_t tg = i0 + static_cast<uint32_t>(tq);
                const uint32_t pg = args.seq_pos_start + tg;
                const uint32_t hq = kvh * G + static_cast<uint32_t>(g);
                const uint4 u = *reinterpret_cast<G_CPTR(uint4)>(r_base + (static_cast<uint64_t>(tg) * nh + hq) * kDRel + hf * 8);
                G_CPTR(float) sc = rs_base + hq * kDRel + hf * 8;
                const float4 s0 = *reinterpret_cast<G_CPTR(float4)>(sc);
                const float4 s1 = *reinterpret_cast<G_CPTR(float4)>(sc + 4);
                hix2_kir::unpack_h2_word(u.x, x[0], x[1]); x[0] *= s0.x; x[1] *= s0.y;
                hix2_kir::unpack_h2_word(u.y, x[2], x[3]); x[2] *= s0.z; x[3] *= s0.w;
                hix2_kir::unpack_h2_word(u.z, x[4], x[5]); x[4] *= s1.x; x[5] *= s1.y;
                hix2_kir::unpack_h2_word(u.w, x[6], x[7]); x[6] *= s1.z; x[7] *= s1.w;
                #pragma unroll
                for (int k = 0; k < 8; ++k) ss += x[k] * x[k];
                if (win == 0u) {
                    tau = 1.0f + args.log_alpha * logf(fmaxf(static_cast<float>(pg + 1u) / args.log_n_floor, 1.0f));
                }
            }
        }
        ss = hix2_dpp_add_step<1>(ss);
        if (act) {
            const float f = fminf(1.0f, args.rel_clip / (sqrtf(ss) + 1.0e-6f));
            uint32_t w[4];
            #pragma unroll
            for (int k = 0; k < 4; ++k) {
                float y0 = hix2_round_f16_f(x[2 * k] * f);
                float y1 = hix2_round_f16_f(x[2 * k + 1] * f);
                if (win == 0u) {
                    y0 = hix2_round_f16_f(y0 * tau);
                    y1 = hix2_round_f16_f(y1 * tau);
                }
                w[k] = hix2_kir::pack_h2_bits_rn(y0, y1);
            }
            *reinterpret_cast<uint4*>(sRel + row * 16 + hf * 8) = make_uint4(w[0], w[1], w[2], w[3]);
        }
    }

    const int wave = tid >> 5;
    const int lane = tid & 31;
    const int rg = (wave << 1) | (lane >> 4);
    const int kg = lane & 15;
    const int tq0 = TPT * rg;
    const int cc = tid & 15;

    G_CPTR(uint32_t) blk_tbl = reinterpret_cast<G_CPTR(uint32_t)>(args.block_table_va);
    const uint64_t kv_pool_va = args.kv_pool_va;
    G_CPTR(uint16_t) rel_proj = reinterpret_cast<G_CPTR(uint16_t)>(args.rel_proj_t_va);
    const uint32_t win_mask = (win > 0u) ? (win - 1u) : 0xFFFFFFFFu;

    const uint32_t rec_bytes = IsFp16 ? (kHeadDim * 2u) : kRecBytesI8;
    const uint32_t slot_stride = nkv * 2u * rec_bytes;
    const uint64_t blk_stride = static_cast<uint64_t>(args.block_size) * slot_stride;
    const uint64_t head_off_b = static_cast<uint64_t>(kvh) * 2u * rec_bytes;
    const uint32_t voff_lo = static_cast<uint32_t>(tid >> 4) * slot_stride + static_cast<uint32_t>(cc) * (IsFp16 ? 16u : 8u);
    const uint32_t voff_hi = voff_lo + 8u * slot_stride;
    const uint32_t voff_meta_lo = static_cast<uint32_t>(tid >> 4) * slot_stride + kHeadDim + static_cast<uint32_t>(cc >> 2) * 4u;
    const uint32_t voff_meta_hi = voff_meta_lo + 8u * slot_stride;

    auto fetch_blks = [&](uint32_t tile) {
        if (tid < 4) {
            const uint32_t p = tile * static_cast<uint32_t>(kTileBC) + static_cast<uint32_t>(tid) * 16u;
            const uint32_t pc = (p < hi_all) ? p : (hi_all - 1u);
            s_blk[tile & 1u][tid] = blk_tbl[(pc & win_mask) >> 4u];
        }
    };

    if (t_lo < t_hi) fetch_blks(t_lo);
    __syncthreads();

#if defined(HIX2_RDNA3)
    const int lane_rc = lane & 15;
    const int col = hix2_wmma_col(lane);
    const bool active_wave = (wave < 3);
    hix2_f32x8 o_acc[8];
    float m_run[8], l_run[8];
    #pragma unroll
    for (int ni = 0; ni < 8; ++ni) {
        o_acc[ni] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
        m_run[ni] = -INFINITY;
        l_run[ni] = 0.0f;
    }

    const int tp = tid >> 4;
    for (uint32_t tile = t_lo; tile < t_hi; ++tile) {
        const uint32_t n0 = tile * static_cast<uint32_t>(kTileBC);
        const uint32_t* blks = s_blk[tile & 1u];
        const bool full_tile = (n0 >= lo_all && (n0 + static_cast<uint32_t>(kTileBC)) <= hi_all);

        #pragma nounroll
        for (uint32_t sub = 0u; sub < 2u; ++sub) {
            const uint32_t n0_sub = n0 + sub * static_cast<uint32_t>(kSubBC);
            if (tile > t_lo || sub > 0u) __syncthreads();

            // Cooperative load K[32][128] into sK[32 * DK] across all 4 waves.
            {
                const uint64_t k_head_base = kv_pool_va + head_off_b;
                #pragma unroll
                for (int p = 0; p < 2; ++p) {
                    G_CPTR(uint8_t) bp = reinterpret_cast<G_CPTR(uint8_t)>(
                        k_head_base + static_cast<uint64_t>(hix2_readfirst_u32(blks[sub * 2u + static_cast<uint32_t>(p)])) * blk_stride);
                    hix2_kir::u32x4 v0 = hix2_kir::u32x4{0u, 0u, 0u, 0u};
                    hix2_kir::u32x4 v1 = hix2_kir::u32x4{0u, 0u, 0u, 0u};
                    if (full_tile) {
                        v0 = load_kv_blk_16B<IsFp16>(bp, voff_lo, voff_meta_lo, kv_slc);
                        v1 = load_kv_blk_16B<IsFp16>(bp, voff_hi, voff_meta_hi, kv_slc);
                    } else {
                        const uint32_t n_a = n0_sub + static_cast<uint32_t>(tp + 16 * p);
                        const uint32_t n_b = n_a + 8u;
                        if (n_a >= lo_all && n_a < hi_all) v0 = load_kv_blk_16B<IsFp16>(bp, voff_lo, voff_meta_lo, kv_slc);
                        if (n_b >= lo_all && n_b < hi_all) v1 = load_kv_blk_16B<IsFp16>(bp, voff_hi, voff_meta_hi, kv_slc);
                    }
                    *reinterpret_cast<hix2_kir::u32x4*>(sK + (tp + 16 * p) * DK + cc * 8) = v0;
                    *reinterpret_cast<hix2_kir::u32x4*>(sK + (tp + 16 * p + 8) * DK + cc * 8) = v1;
                }
            }
            __syncthreads();

            // Issue V[32][128] global loads across all 4 waves right after sK barrier so HBM latency
            // overlaps QK^T WMMA, rel_bias, and online softmax.
            hix2_kir::u32x4 va0 = hix2_kir::u32x4{0u, 0u, 0u, 0u}, vb0 = hix2_kir::u32x4{0u, 0u, 0u, 0u};
            hix2_kir::u32x4 va1 = hix2_kir::u32x4{0u, 0u, 0u, 0u}, vb1 = hix2_kir::u32x4{0u, 0u, 0u, 0u};
            {
                const uint64_t v_head_base = kv_pool_va + head_off_b + rec_bytes;
                const uint32_t voff_2a = static_cast<uint32_t>(2 * tp) * slot_stride + static_cast<uint32_t>(cc) * (IsFp16 ? 16u : 8u);
                const uint32_t voff_2b = voff_2a + slot_stride;
                const uint32_t vmeta_2a = static_cast<uint32_t>(2 * tp) * slot_stride + kHeadDim + static_cast<uint32_t>(cc >> 2) * 4u;
                const uint32_t vmeta_2b = vmeta_2a + slot_stride;
                G_CPTR(uint8_t) bp0 = reinterpret_cast<G_CPTR(uint8_t)>(
                    v_head_base + static_cast<uint64_t>(hix2_readfirst_u32(blks[sub * 2u])) * blk_stride);
                G_CPTR(uint8_t) bp1 = reinterpret_cast<G_CPTR(uint8_t)>(
                    v_head_base + static_cast<uint64_t>(hix2_readfirst_u32(blks[sub * 2u + 1u])) * blk_stride);
                if (full_tile) {
                    va0 = load_kv_blk_16B<IsFp16>(bp0, voff_2a, vmeta_2a, kv_slc);
                    vb0 = load_kv_blk_16B<IsFp16>(bp0, voff_2b, vmeta_2b, kv_slc);
                    va1 = load_kv_blk_16B<IsFp16>(bp1, voff_2a, vmeta_2a, kv_slc);
                    vb1 = load_kv_blk_16B<IsFp16>(bp1, voff_2b, vmeta_2b, kv_slc);
                } else {
                    const uint32_t n0a = n0_sub + static_cast<uint32_t>(2 * tp);
                    const uint32_t n0b = n0a + 1u;
                    const uint32_t n1a = n0a + 16u;
                    const uint32_t n1b = n0b + 16u;
                    if (n0a >= lo_all && n0a < hi_all) va0 = load_kv_blk_16B<IsFp16>(bp0, voff_2a, vmeta_2a, kv_slc);
                    if (n0b >= lo_all && n0b < hi_all) vb0 = load_kv_blk_16B<IsFp16>(bp0, voff_2b, vmeta_2b, kv_slc);
                    if (n1a >= lo_all && n1a < hi_all) va1 = load_kv_blk_16B<IsFp16>(bp1, voff_2a, vmeta_2a, kv_slc);
                    if (n1b >= lo_all && n1b < hi_all) vb1 = load_kv_blk_16B<IsFp16>(bp1, voff_2b, vmeta_2b, kv_slc);
                }
            }
            if (sub == 1u && (tile + 1u < t_hi)) fetch_blks(tile + 1u);

            // Wave 0..2: QK^T via Wave32 WMMA for M-tile `wave` (rows wave*16 .. wave*16+15) over 32 keys.
            hix2_f32x8 sacc[2];
            sacc[0] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
            sacc[1] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
            if (active_wave) {
                const int q_row = wave * 16 + lane_rc;
                #pragma nounroll
                for (int kt = 0; kt < 8; ++kt) {
                    const v4u32 q_lo = *reinterpret_cast<const v4u32*>(sQ + q_row * DK + kt * 16);
                    const v4u32 q_hi = *reinterpret_cast<const v4u32*>(sQ + q_row * DK + kt * 16 + 8);
                    const hix2_f16x16 q_frag = hix2_wmma_pack_f16x16(q_lo, q_hi);
                    v4u32 k_lo[2], k_hi[2];
                    #pragma unroll
                    for (int ki = 0; ki < 2; ++ki) {
                        const int k_row = ki * 16 + lane_rc;
                        k_lo[ki] = *reinterpret_cast<const v4u32*>(sK + k_row * DK + kt * 16);
                        k_hi[ki] = *reinterpret_cast<const v4u32*>(sK + k_row * DK + kt * 16 + 8);
                    }
                    #pragma unroll
                    for (int ki = 0; ki < 2; ++ki) {
                        sacc[ki] = hix2_wmma_f32_f16(q_frag, hix2_wmma_pack_f16x16(k_lo[ki], k_hi[ki]), sacc[ki]);
                    }
                }
            }

            // Wave 0..2: rel_proj + causal/window mask -> keep masked scores in sacc[0..1].
            if (active_wave) {
                const int key_n0 = static_cast<int>(n0_sub) + col;
                const int key_n1 = key_n0 + 16;
                const bool fast_no_rel = (p_first >= (n0_sub + 31u + args.rel_extent));
                #pragma unroll
                for (int i = 0; i < 8; ++i) {
                    const int row_local = hix2_wmma_row(lane, i);
                    const int rr = wave * 16 + row_local;
                    const int tq = rr / G;
                    const int pq = static_cast<int>(p_first) + tq;
                    float s0 = sacc[0][i];
                    float s1 = sacc[1][i];
                    if (fast_no_rel) {
                        s0 *= kAttnScale128_L2;
                        s1 *= kAttnScale128_L2;
                    } else {
                        const uint4 rw0 = *reinterpret_cast<const uint4*>(sRel + rr * 16);
                        const uint4 rw1 = *reinterpret_cast<const uint4*>(sRel + rr * 16 + 8);
                        auto rel_bias = [&](int key_n) -> float {
                            const int dist = pq - key_n;
                            const int idx = (dist <= 0) ? 0 : ((dist >= static_cast<int>(args.rel_extent)) ? static_cast<int>(args.rel_extent - 1u) : dist);
                            const uint4 p0 = *reinterpret_cast<G_CPTR(uint4)>(rel_proj + static_cast<uint64_t>(idx) * 16);
                            const uint4 p1 = *reinterpret_cast<G_CPTR(uint4)>(rel_proj + static_cast<uint64_t>(idx) * 16 + 8);
                            float b = 0.0f;
                            b = hix2_kir::kir_dot2_f16(rw0.x, p0.x, b);
                            b = hix2_kir::kir_dot2_f16(rw0.y, p0.y, b);
                            b = hix2_kir::kir_dot2_f16(rw0.z, p0.z, b);
                            b = hix2_kir::kir_dot2_f16(rw0.w, p0.w, b);
                            b = hix2_kir::kir_dot2_f16(rw1.x, p1.x, b);
                            b = hix2_kir::kir_dot2_f16(rw1.y, p1.y, b);
                            b = hix2_kir::kir_dot2_f16(rw1.z, p1.z, b);
                            b = hix2_kir::kir_dot2_f16(rw1.w, p1.w, b);
                            const bool inb = (dist >= 0) && (dist < static_cast<int>(args.rel_extent));
                            return inb ? b : 0.0f;
                        };
                        s0 = (s0 * kAttnScale128 + rel_bias(key_n0)) * hix2_kir::kLog2e;
                        __builtin_amdgcn_sched_barrier(0);
                        s1 = (s1 * kAttnScale128 + rel_bias(key_n1)) * hix2_kir::kLog2e;
                        __builtin_amdgcn_sched_barrier(0);
                    }
                    const bool r_vis = (static_cast<uint32_t>(tq) < ntok);
                    const bool vis0 = r_vis && (key_n0 <= pq) && (win == 0u || key_n0 > pq - static_cast<int>(win));
                    const bool vis1 = r_vis && (key_n1 <= pq) && (win == 0u || key_n1 > pq - static_cast<int>(win));
                    sacc[0][i] = vis0 ? s0 : -INFINITY;
                    sacc[1][i] = vis1 ? s1 : -INFINITY;
                }
            }

            // Wave-local online softmax in registers -> flush to sP_wave[wave] cleanly after reductions.
            if (active_wave) {
                uint32_t ph_pair[8];
                #pragma unroll
                for (int i = 0; i < 8; ++i) {
                    const float s0 = sacc[0][i];
                    const float s1 = sacc[1][i];
                    float mx = fmaxf(s0, s1);
                    mx = fmaxf(mx, hix2_shfl_xor_f32<1>(mx));
                    mx = fmaxf(mx, hix2_shfl_xor_f32<2>(mx));
                    mx = fmaxf(mx, hix2_shfl_xor_f32<4>(mx));
                    mx = fmaxf(mx, hix2_shfl_xor_f32<8>(mx));

                    float p0 = 0.0f, p1 = 0.0f;
                    if (mx > -INFINITY) {
                        const float m_old = m_run[i];
                        const float m_new = fmaxf(m_old, mx);
                        const float o_scale = (m_old == -INFINITY) ? 0.0f : hw_exp2_f32(m_old - m_new);
                        m_run[i] = m_new;
                        p0 = (s0 == -INFINITY) ? 0.0f : hw_exp2_f32(s0 - m_new);
                        p1 = (s1 == -INFINITY) ? 0.0f : hw_exp2_f32(s1 - m_new);
                        l_run[i] = l_run[i] * o_scale + (p0 + p1);
                        #pragma unroll
                        for (int ni = 0; ni < 8; ++ni) o_acc[ni][i] *= o_scale;
                    }
                    ph_pair[i] = hix2_kir::pack_h2_bits_rn(p0, p1);
                }
                #pragma unroll
                for (int i = 0; i < 8; ++i) {
                    const int row_local = hix2_wmma_row(lane, i);
                    sP_wave[wave][row_local * DV_SUB + col] = static_cast<uint16_t>(ph_pair[i]);
                    sP_wave[wave][row_local * DV_SUB + 16 + col] = static_cast<uint16_t>(ph_pair[i] >> 16);
                }
            }

            __syncthreads(); // All waves finished reading sK; safe to overwrite sKV with sVt.

            // Transpose V[32][128] into sVt[128][DV_SUB] using v_perm_b32 across all 4 waves.
            {
                #pragma unroll
                for (int j = 0; j < 4; ++j) {
                    const uint32_t d0 = static_cast<uint32_t>(cc) * 8u + static_cast<uint32_t>(j) * 2u;
                    const uint32_t w0_a = __builtin_amdgcn_perm(vb0[j], va0[j], 0x05040100u);
                    const uint32_t w1_a = __builtin_amdgcn_perm(vb0[j], va0[j], 0x07060302u);
                    const uint32_t w0_b = __builtin_amdgcn_perm(vb1[j], va1[j], 0x05040100u);
                    const uint32_t w1_b = __builtin_amdgcn_perm(vb1[j], va1[j], 0x07060302u);
                    *reinterpret_cast<uint32_t*>(sVt + d0 * DV_SUB + 2 * tp) = w0_a;
                    *reinterpret_cast<uint32_t*>(sVt + (d0 + 1u) * DV_SUB + 2 * tp) = w1_a;
                    *reinterpret_cast<uint32_t*>(sVt + d0 * DV_SUB + 16 + 2 * tp) = w0_b;
                    *reinterpret_cast<uint32_t*>(sVt + (d0 + 1u) * DV_SUB + 16 + 2 * tp) = w1_b;
                }
            }
            __syncthreads();

            // Wave 0..2: PV via Wave32 WMMA over 2 K-subtiles (32 keys) x two 4-tile bursts (128 dims).
            if (active_wave) {
                #pragma nounroll
                for (int ki = 0; ki < 2; ++ki) {
                    const v4u32 p_lo = *reinterpret_cast<const v4u32*>(sP_wave[wave] + lane_rc * DV_SUB + ki * 16);
                    const v4u32 p_hi = *reinterpret_cast<const v4u32*>(sP_wave[wave] + lane_rc * DV_SUB + ki * 16 + 8);
                    const hix2_f16x16 p_frag = hix2_wmma_pack_f16x16(p_lo, p_hi);
                    #pragma unroll
                    for (int ng = 0; ng < 2; ++ng) {
                        v4u32 v_lo[4], v_hi[4];
                        #pragma unroll
                        for (int s = 0; s < 4; ++s) {
                            const int d_row = (ng * 4 + s) * 16 + lane_rc;
                            v_lo[s] = *reinterpret_cast<const v4u32*>(sVt + d_row * DV_SUB + ki * 16);
                            v_hi[s] = *reinterpret_cast<const v4u32*>(sVt + d_row * DV_SUB + ki * 16 + 8);
                        }
                        #pragma unroll
                        for (int s = 0; s < 4; ++s) {
                            o_acc[ng * 4 + s] = hix2_wmma_f32_f16(p_frag, hix2_wmma_pack_f16x16(v_lo[s], v_hi[s]), o_acc[ng * 4 + s]);
                        }
                        __builtin_amdgcn_sched_barrier(0);
                    }
                }
            }
        }
    }

    if (active_wave) {
        const int d_col = col;
        if constexpr (IsSplit) {
            G_PTR(float) split_o = reinterpret_cast<G_PTR(float)>(args.split_o_va);
            G_PTR(float) split_m = reinterpret_cast<G_PTR(float)>(args.split_m_va);
            G_PTR(float) split_l = reinterpret_cast<G_PTR(float)>(args.split_l_va);

            #pragma unroll
            for (int i = 0; i < 8; ++i) {
                float l_tot = l_run[i];
                l_tot = hix2_dpp_add_step<1>(l_tot);
                l_tot = hix2_dpp_add_step<2>(l_tot);
                l_tot = hix2_dpp_add_step<4>(l_tot);
                l_tot = hix2_dpp_add_step<8>(l_tot);
                const int rr = wave * 16 + hix2_wmma_row(lane, i);
                const int tq = rr / G;
                if (static_cast<uint32_t>(tq) >= ntok) continue;
                const uint32_t tg = i0 + static_cast<uint32_t>(tq);
                const uint32_t hq = kvh * G + static_cast<uint32_t>(rr - tq * G);
                const uint64_t ml_idx = (static_cast<uint64_t>(split) * args.m_tokens + tg) * nh + hq;
                if (d_col == 0) {
                    const float m_nat = (m_run[i] == -INFINITY) ? -INFINITY : (m_run[i] * kLn2);
                    split_m[ml_idx] = m_nat;
                    split_l[ml_idx] = l_tot;
                }
                G_PTR(float) dst = split_o + ml_idx * kHeadDim + static_cast<uint32_t>(d_col);
                #pragma unroll
                for (int ni = 0; ni < 8; ++ni) {
                    hix2_kir::store_nt_f32(&dst[static_cast<uint32_t>(ni * 16)], o_acc[ni][i]);
                }
                __builtin_amdgcn_sched_barrier(0);
            }
        } else {
            G_CPTR(float) sinks = reinterpret_cast<G_CPTR(float)>(args.sinks_va);
            G_CPTR(uint16_t) gate_base = reinterpret_cast<G_CPTR(uint16_t)>(args.gate_raw_va);
            G_PTR(uint16_t) out_base = reinterpret_cast<G_PTR(uint16_t)>(args.out_va);
            const uint32_t out_stride = args.out_stride;

            #pragma unroll
            for (int i = 0; i < 8; ++i) {
                float l_tot = l_run[i];
                l_tot = hix2_dpp_add_step<1>(l_tot);
                l_tot = hix2_dpp_add_step<2>(l_tot);
                l_tot = hix2_dpp_add_step<4>(l_tot);
                l_tot = hix2_dpp_add_step<8>(l_tot);
                const int rr = wave * 16 + hix2_wmma_row(lane, i);
                const int tq = rr / G;
                if (static_cast<uint32_t>(tq) >= ntok) continue;
                const uint32_t tg = i0 + static_cast<uint32_t>(tq);
                const uint32_t hq = kvh * G + static_cast<uint32_t>(rr - tq * G);
                const float sink = sinks[static_cast<uint64_t>(tg) * nh + hq];
                const float m_s = m_run[i];
                const float m = (m_s == -INFINITY) ? -INFINITY : (m_s * kLn2);
                const float mg = fmaxf(m, sink);
                const float w = (m == -INFINITY) ? 0.0f : expf(m - mg);
                const float den = l_tot * w + expf(sink - mg);
                const float f = w / den;

                const uint64_t g_off = (static_cast<uint64_t>(tg) * nh + hq) * kHeadDim + static_cast<uint32_t>(d_col);
                const uint64_t o_off = static_cast<uint64_t>(tg) * out_stride + hq * kHeadDim + static_cast<uint32_t>(d_col);
                #pragma unroll
                for (int ni = 0; ni < 8; ++ni) {
                    const float g0 = hix2_kir::f16_bits_to_f32(gate_base[g_off + static_cast<uint32_t>(ni * 16)]);
                    const float out0 = (o_acc[ni][i] * f) * hix2_kir::sigmoid_f32(g0);
                    out_base[o_off + static_cast<uint32_t>(ni * 16)] = hix2_kir::f32_to_f16_bits_rn(out0);
                }
                __builtin_amdgcn_sched_barrier(0);
            }
        }
    }
#else
    float m_run[RPT], l_run[RPT], o_acc[RPT][8];
    #pragma unroll
    for (int ri = 0; ri < RPT; ++ri) {
        m_run[ri] = -INFINITY;
        l_run[ri] = 0.0f;
        #pragma unroll
        for (int d = 0; d < 8; ++d) o_acc[ri][d] = 0.0f;
    }

    hix2_kir::u32x4 kreg[NKR];

    auto load_k = [&](uint32_t tile) {
        const uint32_t n0 = tile * static_cast<uint32_t>(kTileBC);
        const uint32_t* blks = s_blk[tile & 1u];
        const uint64_t k_head_base = kv_pool_va + head_off_b;
        if (n0 >= lo_all && (n0 + static_cast<uint32_t>(kTileBC)) <= hi_all) {
            #pragma unroll
            for (int p = 0; p < 4; ++p) {
                G_CPTR(uint8_t) bp = reinterpret_cast<G_CPTR(uint8_t)>(
                    k_head_base + static_cast<uint64_t>(hix2_readfirst_u32(blks[p])) * blk_stride);
                kreg[2 * p] = load_kv_blk_16B<IsFp16>(bp, voff_lo, voff_meta_lo, kv_slc);
                kreg[2 * p + 1] = load_kv_blk_16B<IsFp16>(bp, voff_hi, voff_meta_hi, kv_slc);
            }
        } else {
            #pragma unroll
            for (int p = 0; p < 4; ++p) {
                G_CPTR(uint8_t) bp = reinterpret_cast<G_CPTR(uint8_t)>(
                    k_head_base + static_cast<uint64_t>(hix2_readfirst_u32(blks[p])) * blk_stride);
                const uint32_t na = n0 + static_cast<uint32_t>((tid >> 4) + RGS * (2 * p));
                const uint32_t nb = na + static_cast<uint32_t>(RGS);
                hix2_kir::u32x4 va = hix2_kir::u32x4{0u, 0u, 0u, 0u}, vb = hix2_kir::u32x4{0u, 0u, 0u, 0u};
                if (na >= lo_all && na < hi_all) va = load_kv_blk_16B<IsFp16>(bp, voff_lo, voff_meta_lo, kv_slc);
                if (nb >= lo_all && nb < hi_all) vb = load_kv_blk_16B<IsFp16>(bp, voff_hi, voff_meta_hi, kv_slc);
                kreg[2 * p] = va;
                kreg[2 * p + 1] = vb;
            }
        }
    };

    if (t_lo < t_hi) {
        load_k(t_lo);
    }

    for (uint32_t tile = t_lo; tile < t_hi; ++tile) {
        const uint32_t n0 = tile * static_cast<uint32_t>(kTileBC);
        __syncthreads();
        #pragma unroll
        for (int u = 0; u < NKR; ++u) {
            *reinterpret_cast<hix2_kir::u32x4*>(sK + ((tid >> 4) + RGS * u) * DK + cc * 8) = kreg[u];
        }
        __syncthreads();

        float sacc[RPT][4];
        #pragma unroll
        for (int ri = 0; ri < RPT; ++ri) {
            #pragma unroll
            for (int u = 0; u < 4; ++u) sacc[ri][u] = 0.0f;
        }

        #pragma unroll 2
        for (int dch = 0; dch < 16; ++dch) {
            uint4 kc[4];
            #pragma unroll
            for (int u = 0; u < 4; ++u) {
                kc[u] = *reinterpret_cast<const uint4*>(sK + (kg + 16 * u) * DK + dch * 8);
            }
            #pragma unroll
            for (int ri = 0; ri < RPT; ++ri) {
                const uint4 qc = *reinterpret_cast<const uint4*>(sQ + (tq0 * G + ri) * DK + dch * 8);
                #pragma unroll
                for (int u = 0; u < 4; ++u) {
                    float s = sacc[ri][u];
                    s = hix2_kir::kir_dot2_f16(qc.x, kc[u].x, s);
                    s = hix2_kir::kir_dot2_f16(qc.y, kc[u].y, s);
                    s = hix2_kir::kir_dot2_f16(qc.z, kc[u].z, s);
                    s = hix2_kir::kir_dot2_f16(qc.w, kc[u].w, s);
                    sacc[ri][u] = s;
                }
            }
        }

        // Prefetch V[tile] using scalar block bases so DRAM latency overlaps rel_bias + softmax ALU.
        hix2_kir::u32x4 vra[NVR], vrb[NVR];
        {
            const uint32_t* blks = s_blk[tile & 1u];
            const uint64_t v_head_base = kv_pool_va + head_off_b + rec_bytes;
            if (n0 >= lo_all && (n0 + static_cast<uint32_t>(kTileBC)) <= hi_all) {
                #pragma unroll
                for (int u = 0; u < NVR; ++u) {
                    const uint32_t vd = ((u & 1) != 0) ? voff_hi : voff_lo;
                    const uint32_t vm = ((u & 1) != 0) ? voff_meta_hi : voff_meta_lo;
                    G_CPTR(uint8_t) bpa = reinterpret_cast<G_CPTR(uint8_t)>(
                        v_head_base + static_cast<uint64_t>(hix2_readfirst_u32(blks[u >> 1])) * blk_stride);
                    G_CPTR(uint8_t) bpb = reinterpret_cast<G_CPTR(uint8_t)>(
                        v_head_base + static_cast<uint64_t>(hix2_readfirst_u32(blks[(u >> 1) + 2])) * blk_stride);
                    vra[u] = load_kv_blk_16B<IsFp16>(bpa, vd, vm, kv_slc);
                    vrb[u] = load_kv_blk_16B<IsFp16>(bpb, vd, vm, kv_slc);
                }
            } else {
                #pragma unroll
                for (int u = 0; u < NVR; ++u) {
                    const uint32_t mp = static_cast<uint32_t>(tid >> 4) + static_cast<uint32_t>(RGS * u);
                    const uint32_t na = n0 + mp;
                    const uint32_t nb = n0 + mp + 32u;
                    const uint32_t vd = ((u & 1) != 0) ? voff_hi : voff_lo;
                    const uint32_t vm = ((u & 1) != 0) ? voff_meta_hi : voff_meta_lo;
                    hix2_kir::u32x4 va = hix2_kir::u32x4{0u, 0u, 0u, 0u}, vb = hix2_kir::u32x4{0u, 0u, 0u, 0u};
                    if (na >= lo_all && na < hi_all) {
                        G_CPTR(uint8_t) bpa = reinterpret_cast<G_CPTR(uint8_t)>(
                            v_head_base + static_cast<uint64_t>(hix2_readfirst_u32(blks[u >> 1])) * blk_stride);
                        va = load_kv_blk_16B<IsFp16>(bpa, vd, vm, kv_slc);
                    }
                    if (nb >= lo_all && nb < hi_all) {
                        G_CPTR(uint8_t) bpb = reinterpret_cast<G_CPTR(uint8_t)>(
                            v_head_base + static_cast<uint64_t>(hix2_readfirst_u32(blks[(u >> 1) + 2])) * blk_stride);
                        vb = load_kv_blk_16B<IsFp16>(bpb, vd, vm, kv_slc);
                    }
                    vra[u] = va;
                    vrb[u] = vb;
                }
            }
        }

        if (tile + 1u < t_hi) fetch_blks(tile + 1u);

        if (p_first >= (n0 + static_cast<uint32_t>(kTileBC) - 1u + args.rel_extent)) {
            #pragma unroll
            for (int ri = 0; ri < RPT; ++ri) {
                #pragma unroll
                for (int u = 0; u < 4; ++u) sacc[ri][u] = sacc[ri][u] * kAttnScale128_L2;
            }
        } else {
            #pragma unroll
            for (int tqi = 0; tqi < TPT; ++tqi) {
                const int pq = static_cast<int>(p_first) + tq0 + tqi;
                uint4 rw[G][2];
                #pragma unroll
                for (int g = 0; g < G; ++g) {
                    rw[g][0] = *reinterpret_cast<const uint4*>(sRel + ((tq0 + tqi) * G + g) * 16);
                    rw[g][1] = *reinterpret_cast<const uint4*>(sRel + ((tq0 + tqi) * G + g) * 16 + 8);
                }
                #pragma unroll
                for (int u = 0; u < 4; ++u) {
                    const int dist = pq - static_cast<int>(n0) - kg - 16 * u;
                    const int idx = (dist <= 0) ? 0 : ((dist >= static_cast<int>(args.rel_extent)) ? static_cast<int>(args.rel_extent - 1u) : dist);
                    const uint4 p0 = *reinterpret_cast<G_CPTR(uint4)>(rel_proj + static_cast<uint64_t>(idx) * 16);
                    const uint4 p1 = *reinterpret_cast<G_CPTR(uint4)>(rel_proj + static_cast<uint64_t>(idx) * 16 + 8);
                    const bool inb = (dist >= 0) && (dist < static_cast<int>(args.rel_extent));
                    #pragma unroll
                    for (int g = 0; g < G; ++g) {
                        float b = 0.0f;
                        b = hix2_kir::kir_dot2_f16(rw[g][0].x, p0.x, b);
                        b = hix2_kir::kir_dot2_f16(rw[g][0].y, p0.y, b);
                        b = hix2_kir::kir_dot2_f16(rw[g][0].z, p0.z, b);
                        b = hix2_kir::kir_dot2_f16(rw[g][0].w, p0.w, b);
                        b = hix2_kir::kir_dot2_f16(rw[g][1].x, p1.x, b);
                        b = hix2_kir::kir_dot2_f16(rw[g][1].y, p1.y, b);
                        b = hix2_kir::kir_dot2_f16(rw[g][1].z, p1.z, b);
                        b = hix2_kir::kir_dot2_f16(rw[g][1].w, p1.w, b);
                        sacc[tqi * G + g][u] = (sacc[tqi * G + g][u] * kAttnScale128 + (inb ? b : 0.0f)) * hix2_kir::kLog2e;
                    }
                }
            }
        }

        uint32_t pk[RPT][2];
        const uint32_t p_last_tile = p_first + static_cast<uint32_t>(kTileBR - 1);
        const bool all_vis = (ntok == static_cast<uint32_t>(kTileBR)) &&
            (n0 + static_cast<uint32_t>(kTileBC) - 1u <= p_first) &&
            (win == 0u || p_last_tile < win || n0 > (p_last_tile - win));

        if (all_vis) {
            #pragma unroll
            for (int ri = 0; ri < RPT; ++ri) {
                float tmax = fmaxf(fmaxf(sacc[ri][0], sacc[ri][1]), fmaxf(sacc[ri][2], sacc[ri][3]));
                tmax = fmaxf(tmax, hix2_shfl_xor_f32<1>(tmax));
                tmax = fmaxf(tmax, hix2_shfl_xor_f32<2>(tmax));
                tmax = fmaxf(tmax, hix2_shfl_xor_f32<4>(tmax));
                tmax = fmaxf(tmax, hix2_shfl_xor_f32<8>(tmax));
                const float m_new = fmaxf(m_run[ri], tmax);
                const float o_scale = (m_run[ri] == -INFINITY) ? 0.0f : hw_exp2_f32(m_run[ri] - m_new);
                m_run[ri] = m_new;
                float pv[4], psum = 0.0f;
                #pragma unroll
                for (int u = 0; u < 4; ++u) {
                    pv[u] = hw_exp2_f32(sacc[ri][u] - m_new);
                    psum += pv[u];
                }
                l_run[ri] = l_run[ri] * o_scale + psum;
                #pragma unroll
                for (int d = 0; d < 8; ++d) o_acc[ri][d] *= o_scale;
                pk[ri][0] = hix2_kir::pack_h2_bits_rn(pv[0], pv[2]);
                pk[ri][1] = hix2_kir::pack_h2_bits_rn(pv[1], pv[3]);
            }
        } else {
            #pragma unroll
            for (int ri = 0; ri < RPT; ++ri) {
                const int tqi = ri / G;
                const int pq = static_cast<int>(p_first) + tq0 + tqi;
                const bool rv = static_cast<uint32_t>(tq0 + tqi) < ntok;
                float tmax = -INFINITY;
                #pragma unroll
                for (int u = 0; u < 4; ++u) {
                    const int j = static_cast<int>(n0) + kg + 16 * u;
                    const bool vis = rv && (j <= pq) && (win == 0u || j > pq - static_cast<int>(win));
                    const float sv = vis ? sacc[ri][u] : -INFINITY;
                    sacc[ri][u] = sv;
                    tmax = fmaxf(tmax, sv);
                }
                tmax = fmaxf(tmax, hix2_shfl_xor_f32<1>(tmax));
                tmax = fmaxf(tmax, hix2_shfl_xor_f32<2>(tmax));
                tmax = fmaxf(tmax, hix2_shfl_xor_f32<4>(tmax));
                tmax = fmaxf(tmax, hix2_shfl_xor_f32<8>(tmax));
                float o_scale = 1.0f, psum = 0.0f;
                float pv[4] = {0.0f, 0.0f, 0.0f, 0.0f};
                if (tmax > -INFINITY) {
                    const float m_new = fmaxf(m_run[ri], tmax);
                    o_scale = (m_run[ri] == -INFINITY) ? 0.0f : hw_exp2_f32(m_run[ri] - m_new);
                    m_run[ri] = m_new;
                    #pragma unroll
                    for (int u = 0; u < 4; ++u) {
                        pv[u] = (sacc[ri][u] == -INFINITY) ? 0.0f : hw_exp2_f32(sacc[ri][u] - m_new);
                        psum += pv[u];
                    }
                }
                l_run[ri] = l_run[ri] * o_scale + psum;
                #pragma unroll
                for (int d = 0; d < 8; ++d) o_acc[ri][d] *= o_scale;
                pk[ri][0] = hix2_kir::pack_h2_bits_rn(pv[0], pv[2]);
                pk[ri][1] = hix2_kir::pack_h2_bits_rn(pv[1], pv[3]);
            }
        }

        __syncthreads();

        #pragma unroll
        for (int u = 0; u < NVR; ++u) {
            const int mp = (tid >> 4) + RGS * u;
            const hix2_kir::u32x4 va = vra[u], vb = vrb[u];
            uint4 lo4, hi4;
            lo4.x = (va[0] & 0xFFFFu) | (vb[0] << 16);
            lo4.y = (va[0] >> 16) | (vb[0] & 0xFFFF0000u);
            lo4.z = (va[1] & 0xFFFFu) | (vb[1] << 16);
            lo4.w = (va[1] >> 16) | (vb[1] & 0xFFFF0000u);
            hi4.x = (va[2] & 0xFFFFu) | (vb[2] << 16);
            hi4.y = (va[2] >> 16) | (vb[2] & 0xFFFF0000u);
            hi4.z = (va[3] & 0xFFFFu) | (vb[3] << 16);
            hi4.w = (va[3] >> 16) | (vb[3] & 0xFFFF0000u);
            *reinterpret_cast<uint4*>(sV + mp * kHeadDim + cc * 4) = lo4;
            *reinterpret_cast<uint4*>(sV + mp * kHeadDim + kHeadDim / 2 + cc * 4) = hi4;
        }
        if (tile + 1u < t_hi) {
            load_k(tile + 1u);
        }
        __syncthreads();

        uint4 va_cur = *reinterpret_cast<const uint4*>(sV + 0 * kHeadDim + kg * 4);
        uint4 vb_cur = *reinterpret_cast<const uint4*>(sV + 0 * kHeadDim + kHeadDim / 2 + kg * 4);

        #define PV_STEP_ROW(ri_idx, m_idx) \
            do { \
                const uint32_t pwd = dpp_row_share<((m_idx) & 15)>(pk[(ri_idx)][(m_idx) >> 4]); \
                o_acc[(ri_idx)][0] = hix2_kir::kir_dot2_f16(pwd, va_cur.x, o_acc[(ri_idx)][0]); \
                o_acc[(ri_idx)][1] = hix2_kir::kir_dot2_f16(pwd, va_cur.y, o_acc[(ri_idx)][1]); \
                o_acc[(ri_idx)][2] = hix2_kir::kir_dot2_f16(pwd, va_cur.z, o_acc[(ri_idx)][2]); \
                o_acc[(ri_idx)][3] = hix2_kir::kir_dot2_f16(pwd, va_cur.w, o_acc[(ri_idx)][3]); \
                o_acc[(ri_idx)][4] = hix2_kir::kir_dot2_f16(pwd, vb_cur.x, o_acc[(ri_idx)][4]); \
                o_acc[(ri_idx)][5] = hix2_kir::kir_dot2_f16(pwd, vb_cur.y, o_acc[(ri_idx)][5]); \
                o_acc[(ri_idx)][6] = hix2_kir::kir_dot2_f16(pwd, vb_cur.z, o_acc[(ri_idx)][6]); \
                o_acc[(ri_idx)][7] = hix2_kir::kir_dot2_f16(pwd, vb_cur.w, o_acc[(ri_idx)][7]); \
            } while (0)

        #define PV_STEP_PIPE(m_idx) \
            do { \
                const uint4 va_nxt = *reinterpret_cast<const uint4*>(sV + ((m_idx) + 1) * kHeadDim + kg * 4); \
                const uint4 vb_nxt = *reinterpret_cast<const uint4*>(sV + ((m_idx) + 1) * kHeadDim + kHeadDim / 2 + kg * 4); \
                PV_STEP_ROW(0, m_idx); \
                PV_STEP_ROW(1, m_idx); \
                PV_STEP_ROW(2, m_idx); \
                PV_STEP_ROW(3, m_idx); \
                PV_STEP_ROW(4, m_idx); \
                PV_STEP_ROW(5, m_idx); \
                va_cur = va_nxt; \
                vb_cur = vb_nxt; \
            } while (0)

        #define PV_STEP_LAST(m_idx) \
            do { \
                PV_STEP_ROW(0, m_idx); \
                PV_STEP_ROW(1, m_idx); \
                PV_STEP_ROW(2, m_idx); \
                PV_STEP_ROW(3, m_idx); \
                PV_STEP_ROW(4, m_idx); \
                PV_STEP_ROW(5, m_idx); \
            } while (0)

        PV_STEP_PIPE(0);  PV_STEP_PIPE(1);  PV_STEP_PIPE(2);  PV_STEP_PIPE(3);
        PV_STEP_PIPE(4);  PV_STEP_PIPE(5);  PV_STEP_PIPE(6);  PV_STEP_PIPE(7);
        PV_STEP_PIPE(8);  PV_STEP_PIPE(9);  PV_STEP_PIPE(10); PV_STEP_PIPE(11);
        PV_STEP_PIPE(12); PV_STEP_PIPE(13); PV_STEP_PIPE(14); PV_STEP_PIPE(15);
        PV_STEP_PIPE(16); PV_STEP_PIPE(17); PV_STEP_PIPE(18); PV_STEP_PIPE(19);
        PV_STEP_PIPE(20); PV_STEP_PIPE(21); PV_STEP_PIPE(22); PV_STEP_PIPE(23);
        PV_STEP_PIPE(24); PV_STEP_PIPE(25); PV_STEP_PIPE(26); PV_STEP_PIPE(27);
        PV_STEP_PIPE(28); PV_STEP_PIPE(29); PV_STEP_PIPE(30); PV_STEP_LAST(31);
        #undef PV_STEP_ROW
        #undef PV_STEP_PIPE
        #undef PV_STEP_LAST
    }

    if constexpr (IsSplit) {
        G_PTR(float) split_o = reinterpret_cast<G_PTR(float)>(args.split_o_va);
        G_PTR(float) split_m = reinterpret_cast<G_PTR(float)>(args.split_m_va);
        G_PTR(float) split_l = reinterpret_cast<G_PTR(float)>(args.split_l_va);

        #pragma unroll
        for (int ri = 0; ri < RPT; ++ri) {
            float l = l_run[ri];
            l = hix2_dpp_add_step<1>(l);
            l = hix2_dpp_add_step<2>(l);
            l = hix2_dpp_add_step<4>(l);
            l = hix2_dpp_add_step<8>(l);
            const int tq = tq0 + ri / G;
            if (static_cast<uint32_t>(tq) >= ntok) continue;
            const uint32_t tg = i0 + static_cast<uint32_t>(tq);
            const uint32_t hq = kvh * G + static_cast<uint32_t>(ri % G);
            const uint64_t ml_idx = (static_cast<uint64_t>(split) * args.m_tokens + tg) * nh + hq;
            const float m_nat = (m_run[ri] == -INFINITY) ? -INFINITY : (m_run[ri] * kLn2);
            if (kg == 0) {
                split_m[ml_idx] = m_nat;
                split_l[ml_idx] = l;
            }
            G_PTR(float) dst = split_o + ml_idx * kHeadDim + static_cast<uint32_t>(kg) * 8u;
            hix2_kir::store_nt_f4(dst, o_acc[ri][0], o_acc[ri][1], o_acc[ri][2], o_acc[ri][3]);
            hix2_kir::store_nt_f4(dst + 4u, o_acc[ri][4], o_acc[ri][5], o_acc[ri][6], o_acc[ri][7]);
        }
    } else {
        G_CPTR(float) sinks = reinterpret_cast<G_CPTR(float)>(args.sinks_va);
        G_CPTR(uint16_t) gate_base = reinterpret_cast<G_CPTR(uint16_t)>(args.gate_raw_va);
        G_PTR(uint16_t) out_base = reinterpret_cast<G_PTR(uint16_t)>(args.out_va);
        const uint32_t out_stride = args.out_stride;

        auto store_tiled_row = [&](int ri, float m_r, float l_r,
                                   float a0, float a1, float a2, float a3,
                                   float a4, float a5, float a6, float a7) {
            float l = l_r;
            l = hix2_dpp_add_step<1>(l);
            l = hix2_dpp_add_step<2>(l);
            l = hix2_dpp_add_step<4>(l);
            l = hix2_dpp_add_step<8>(l);
            const int tq = tq0 + ri / G;
            if (static_cast<uint32_t>(tq) >= ntok) return;
            const uint32_t tg = i0 + static_cast<uint32_t>(tq);
            const uint32_t hq = kvh * G + static_cast<uint32_t>(ri % G);
            const float sink = sinks[static_cast<uint64_t>(tg) * nh + hq];
            const float m = (m_r == -INFINITY) ? -INFINITY : (m_r * kLn2);
            const float mg = fmaxf(m, sink);
            const float w = (m == -INFINITY) ? 0.0f : expf(m - mg);
            const float den = l * w + expf(sink - mg);
            const float f = w / den;

            const uint4 gr = hix2_kir::load_uint4<true>(
                reinterpret_cast<G_CPTR(uint4)>(gate_base + (static_cast<uint64_t>(tg) * nh + hq) * kHeadDim + kg * 8));
            auto gate2 = [f](uint32_t gw, float x0, float x1) -> uint32_t {
                float g0, g1;
                hix2_kir::unpack_h2_word(gw, g0, g1);
                return hix2_kir::pack_h2_bits_rn(
                    (x0 * f) * hix2_kir::sigmoid_f32(g0),
                    (x1 * f) * hix2_kir::sigmoid_f32(g1));
            };
            *reinterpret_cast<G_PTR(uint4)>(out_base + static_cast<uint64_t>(tg) * out_stride + hq * kHeadDim + kg * 8) =
                make_uint4(gate2(gr.x, a0, a1), gate2(gr.y, a2, a3), gate2(gr.z, a4, a5), gate2(gr.w, a6, a7));
        };

        #pragma unroll
        for (int ri = 0; ri < RPT; ++ri) {
            store_tiled_row(ri, m_run[ri], l_run[ri],
                            o_acc[ri][0], o_acc[ri][1], o_acc[ri][2], o_acc[ri][3],
                            o_acc[ri][4], o_acc[ri][5], o_acc[ri][6], o_acc[ri][7]);
        }
    }
#endif
}

__device__ __forceinline__ Hix2PrefillAttnSplitArgs wrap_single_pass_args(const Hix2PrefillAttnArgs& a) {
    Hix2PrefillAttnSplitArgs sa{};
    sa.q_raw_va = a.q_raw_va;
    sa.q_scale_va = a.q_scale_va;
    sa.rel_raw_va = a.rel_raw_va;
    sa.rel_scale_va = a.rel_scale_va;
    sa.rel_proj_t_va = a.rel_proj_t_va;
    sa.sinks_va = a.sinks_va;
    sa.gate_raw_va = a.gate_raw_va;
    sa.kv_pool_va = a.kv_pool_va;
    sa.block_table_va = a.block_table_va;
    sa.out_va = a.out_va;
    sa.m_tokens = a.m_tokens;
    sa.seq_pos_start = a.seq_pos_start;
    sa.num_heads = a.num_heads;
    sa.num_kv_heads = a.num_kv_heads;
    sa.head_dim = a.head_dim;
    sa.d_rel = a.d_rel;
    sa.rel_extent = a.rel_extent;
    sa.window = a.window;
    sa.kv_mode = a.kv_mode;
    sa.block_size = a.block_size;
    sa.qk_clip = a.qk_clip;
    sa.rel_clip = a.rel_clip;
    sa.log_alpha = a.log_alpha;
    sa.log_n_floor = a.log_n_floor;
    sa.out_stride = a.out_stride;
    sa.num_splits = 1u;
    sa.tiles_per_split = 0u;
    return sa;
}

extern "C" __global__ HIX2_PREFILL_ATTN_BOUNDS
void hix2_prefill_attn_tiled_fp16(Hix2PrefillAttnArgs args) {
    prefill_attn_tiled_impl<true, false>(wrap_single_pass_args(args));
}

extern "C" __global__ HIX2_PREFILL_ATTN_BOUNDS
void hix2_prefill_attn_tiled_i8(Hix2PrefillAttnArgs args) {
    prefill_attn_tiled_impl<false, false>(wrap_single_pass_args(args));
}

extern "C" __global__ HIX2_PREFILL_ATTN_BOUNDS
void hix2_prefill_attn_l3_split_fp16(Hix2PrefillAttnSplitArgs args) {
    prefill_attn_tiled_impl<true, true>(args);
}

extern "C" __global__ HIX2_PREFILL_ATTN_BOUNDS
void hix2_prefill_attn_l3_split_i8(Hix2PrefillAttnSplitArgs args) {
    prefill_attn_tiled_impl<false, true>(args);
}

// ---------------------------------------------------------------------------
// 4. Vectorized 1-Wave Infinity Cache L3 Split-KV Combine: grid=(m_tokens, num_heads), block=(32)
// ---------------------------------------------------------------------------
extern "C" __global__ __launch_bounds__(hix2_kir::kWaveSize)
void hix2_prefill_attn_l3_combine(Hix2PrefillAttnCombineArgs args) {
    const uint32_t tg = static_cast<uint32_t>(blockIdx.x);
    const uint32_t hq = static_cast<uint32_t>(blockIdx.y);
    const uint32_t lane = static_cast<uint32_t>(threadIdx.x);
    if (tg >= args.m_tokens || hq >= args.num_heads || lane >= 32u) return;

    const uint32_t ns = args.num_splits;
    G_CPTR(float) split_m = reinterpret_cast<G_CPTR(float)>(args.split_m_va);
    G_CPTR(float) split_l = reinterpret_cast<G_CPTR(float)>(args.split_l_va);
    G_CPTR(float) split_o = reinterpret_cast<G_CPTR(float)>(args.split_o_va);
    G_CPTR(float) sinks = reinterpret_cast<G_CPTR(float)>(args.sinks_va);
    G_CPTR(uint2) gate_base = reinterpret_cast<G_CPTR(uint2)>(args.gate_raw_va);
    G_PTR(uint2) out_base = reinterpret_cast<G_PTR(uint2)>(args.out_va);

    const uint64_t tok_stride = static_cast<uint64_t>(args.m_tokens) * args.num_heads;
    const uint64_t q_slot = static_cast<uint64_t>(tg) * args.num_heads + hq;

    float my_m = -INFINITY;
    float my_l = 0.0f;
    if (lane < ns) {
        const uint64_t ml_idx = static_cast<uint64_t>(lane) * tok_stride + q_slot;
        my_m = split_m[ml_idx];
        my_l = split_l[ml_idx];
    }

    const float sink = sinks[q_slot];
    float m_tot = sink;
    for (uint32_t s = 0u; s < ns; ++s) {
        const float ms = __shfl(my_m, static_cast<int>(s), hix2_kir::kWaveSize);
        const float ls = __shfl(my_l, static_cast<int>(s), hix2_kir::kWaveSize);
        if (ls > 0.0f && ms > -INFINITY) {
            m_tot = fmaxf(m_tot, ms);
        }
    }

    float l_tot = expf(sink - m_tot);
    float o0 = 0.0f, o1 = 0.0f, o2 = 0.0f, o3 = 0.0f;
    for (uint32_t s = 0u; s < ns; ++s) {
        const float ms = __shfl(my_m, static_cast<int>(s), hix2_kir::kWaveSize);
        const float ls = __shfl(my_l, static_cast<int>(s), hix2_kir::kWaveSize);
        if (ls <= 0.0f || ms == -INFINITY) continue;
        const float w = hw_exp2_f32((ms - m_tot) * hix2_kir::kLog2e);
        l_tot += ls * w;
        const uint64_t ml_idx = static_cast<uint64_t>(s) * tok_stride + q_slot;
        const hix2_kir::kir_f32x4 vo = *reinterpret_cast<G_CPTR(hix2_kir::kir_f32x4)>(split_o + ml_idx * kHeadDim + lane * 4u);
        o0 += vo[0] * w;
        o1 += vo[1] * w;
        o2 += vo[2] * w;
        o3 += vo[3] * w;
    }

    const uint2 gr = gate_base[q_slot * 32u + lane];
    float g0, g1, g2, g3;
    hix2_kir::unpack_h2_word(gr.x, g0, g1);
    hix2_kir::unpack_h2_word(gr.y, g2, g3);

    const float inv_l = 1.0f / l_tot;
    const float r0 = (o0 * inv_l) * hix2_kir::sigmoid_f32(g0);
    const float r1 = (o1 * inv_l) * hix2_kir::sigmoid_f32(g1);
    const float r2 = (o2 * inv_l) * hix2_kir::sigmoid_f32(g2);
    const float r3 = (o3 * inv_l) * hix2_kir::sigmoid_f32(g3);
    const uint64_t out_slot = static_cast<uint64_t>(tg) * (args.out_stride >> 2) + hq * 32u + lane;
    out_base[out_slot] = make_uint2(hix2_kir::pack_h2_bits_rn(r0, r1), hix2_kir::pack_h2_bits_rn(r2, r3));
}
