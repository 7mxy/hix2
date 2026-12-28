#include "hix2_trellismx_lut.h"

namespace {

__device__ __forceinline__ float ds41_sigmoid(float x) {
    return 1.0f / (1.0f + hw_exp2_f32(-x * HIX2_LOG2E));
}

__device__ __forceinline__ float ds41_clamp(float x, float lo, float hi) {
    return fminf(fmaxf(x, lo), hi);
}

__device__ __forceinline__ int8_t f32_to_i8_rne(float v) {
    const float c = fminf(fmaxf(v, -127.0f), 127.0f);
    return static_cast<int8_t>(rintf(c));
}

// Exact int8 -> packed f16x2 via v_cvt_f16_i16 (no f32 intermediate).
__device__ __forceinline__ uint32_t pack_i8_pair_h2(int8_t a, int8_t b) {
    const uint16_t ha = __builtin_bit_cast(uint16_t, static_cast<_Float16>(static_cast<short>(a)));
    const uint16_t hb = __builtin_bit_cast(uint16_t, static_cast<_Float16>(static_cast<short>(b)));
    return static_cast<uint32_t>(ha) | (static_cast<uint32_t>(hb) << 16);
}

// Compute (row_n, col_k) inside a 16x16 tile for (lane in 0..31, j in 0..7)
__device__ __forceinline__ void trellis_tile_rc(uint32_t lane, uint32_t j, uint32_t& row_n, uint32_t& col_k) {
    const uint32_t r = lane & 3u;
    const uint32_t n0 = 2u * (lane >> 3) + ((lane >> 2) & 1u);
    const uint32_t jm = j & 3u;
    const uint32_t k_off = ((jm & 2u) << 2) | (jm & 1u);
    row_n = n0 + ((j >= 4u) ? 8u : 0u);
    col_k = 2u * r + k_off;
}

} // namespace

// ---------------------------------------------------------------------------
// 1. Coupled Input Boundary: H512 -> * gate_up_suh -> H128 -> symmetric int8
// Grid: (m_tokens, 1, 1), Block: (256, 1, 1)
// ---------------------------------------------------------------------------
extern "C" __global__ __launch_bounds__(256)
void hix2_ds41_trellismx_input_boundary_i8(Hix2Ds41TrellisInputArgs args) {
    const uint32_t m = static_cast<uint32_t>(blockIdx.x);
    if (m >= args.m_tokens) return;
    const uint32_t tid = static_cast<uint32_t>(threadIdx.x);
    const uint32_t wave = tid >> 5;
    const uint32_t lane = tid & 31u;
    const uint32_t H = args.hidden;
    if ((H & 511u) != 0u) return;

    G_CPTR(uint16_t) x_in = reinterpret_cast<G_CPTR(uint16_t)>(args.x_va) + static_cast<uint64_t>(m) * H;
    G_CPTR(uint16_t) suh = reinterpret_cast<G_CPTR(uint16_t)>(args.suh_va);
    G_PTR(int8_t) out_i8 = reinterpret_cast<G_PTR(int8_t)>(args.out_i8_va) + static_cast<uint64_t>(m) * H;
    G_PTR(float) out_sc = reinterpret_cast<G_PTR(float)>(args.out_sc_va);

    // Note: if H <= 5120 we keep rotated floats in LDS; for H = 5120 that's 20 KiB.
    __shared__ float s512[512];
    __shared__ float sRow[6144];
    __shared__ float sWaveMax[8];

    if (H > 6144u) return;

    float local_max = 0.0f;
    for (uint32_t base = 0u; base < H; base += 512u) {
        const uint32_t idx0 = base + tid * 2u;
        float v0, v1;
        hix2_unpack_h2_word(*reinterpret_cast<G_CPTR(uint32_t)>(x_in + idx0), v0, v1);
        hix2_trellismx::h512_block_to_lds(v0, v1, s512, tid);

        // Apply gate_up_suh in s512 (2 elems/thread)
        float s0, s1;
        hix2_unpack_h2_word(*reinterpret_cast<G_CPTR(uint32_t)>(suh + idx0), s0, s1);
        s512[tid * 2u + 0u] *= s0;
        s512[tid * 2u + 1u] *= s1;
        __syncthreads();

        // 4 chunks of 128 per 512-block: waves 0..3 execute H128 in pure Wave32 registers.
        if (wave < 4u) {
            float v[4];
            const uint32_t off128 = wave * 128u + lane * 4u;
            #pragma unroll
            for (int i = 0; i < 4; ++i) v[i] = s512[off128 + i];
            hix2_trellismx::h128_wave_inplace(v, lane);
            #pragma unroll
            for (int i = 0; i < 4; ++i) {
                sRow[base + off128 + i] = v[i];
                local_max = fmaxf(local_max, fabsf(v[i]));
            }
        }
        __syncthreads();
    }

    const float wmax = hix2_wave_max_f32(local_max);
    if (lane == 0u) sWaveMax[wave] = wmax;
    __syncthreads();

    float row_max = 0.0f;
    if (tid < 8u) row_max = sWaveMax[tid];
    row_max = hix2_wave_max_f32(row_max);
    if (tid == 0u) sWaveMax[0] = row_max;
    __syncthreads();

    const float amax = sWaveMax[0];
    const float sc = (amax > 0.0f) ? (amax / 127.0f) : 1.0f;
    const float inv_sc = (amax > 0.0f) ? (127.0f / amax) : 0.0f;
    if (tid == 0u) out_sc[m] = sc;

    for (uint32_t idx = tid * 4u; idx < H; idx += 256u * 4u) {
        const uint32_t q0 = static_cast<uint32_t>(static_cast<uint8_t>(f32_to_i8_rne(sRow[idx + 0u] * inv_sc)));
        const uint32_t q1 = static_cast<uint32_t>(static_cast<uint8_t>(f32_to_i8_rne(sRow[idx + 1u] * inv_sc)));
        const uint32_t q2 = static_cast<uint32_t>(static_cast<uint8_t>(f32_to_i8_rne(sRow[idx + 2u] * inv_sc)));
        const uint32_t q3 = static_cast<uint32_t>(static_cast<uint8_t>(f32_to_i8_rne(sRow[idx + 3u] * inv_sc)));
        *reinterpret_cast<G_PTR(uint32_t)>(out_i8 + idx) = q0 | (q1 << 8) | (q2 << 16) | (q3 << 24);
    }
}

// ---------------------------------------------------------------------------
// 2. Coupled Intermediate Boundary:
//    interleave_atom32(gate, up) -> H128 -> *svh_interleaved -> H128 ->
//    (*pre_signs) -> silu_cap10 -> (*post_signs) -> H128 -> *down_suh -> H128 -> int8
// Grid: (pairs, 1, 1), Block: (256, 1, 1)
// ---------------------------------------------------------------------------
extern "C" __global__ __launch_bounds__(256)
void hix2_ds41_trellismx_inter_boundary_i8(Hix2Ds41TrellisInterArgs args) {
    const uint32_t p = static_cast<uint32_t>(blockIdx.x);
    if (p >= args.pairs) return;
    const uint32_t tid = static_cast<uint32_t>(threadIdx.x);
    const uint32_t wave = tid >> 5;
    const uint32_t lane = tid & 31u;
    const uint32_t I = args.inter;
    if ((I & 127u) != 0u || I > 4096u) return;

    int32_t eid = 0;
    if (args.router_ids_va != 0ull) {
        eid = reinterpret_cast<G_CPTR(int32_t)>(args.router_ids_va)[p];
        if (eid < 0 || static_cast<uint32_t>(eid) >= args.n_experts) {
            if (tid == 0u) reinterpret_cast<G_PTR(float)>(args.out_sc_va)[p] = 0.0f;
            if ((I & 15u) == 0u && (args.out_i8_va & 15ull) == 0ull) {
                G_PTR(uint4) out_z = reinterpret_cast<G_PTR(uint4)>(
                    reinterpret_cast<G_PTR(int8_t)>(args.out_i8_va) + static_cast<uint64_t>(p) * I);
                const uint4 zero4 = {0u, 0u, 0u, 0u};
                for (uint32_t w = tid; w < (I >> 4); w += 256u) out_z[w] = zero4;
            } else {
                G_PTR(uint32_t) out_z = reinterpret_cast<G_PTR(uint32_t)>(
                    reinterpret_cast<G_PTR(int8_t)>(args.out_i8_va) + static_cast<uint64_t>(p) * I);
                for (uint32_t w = tid; w < (I >> 2); w += 256u) out_z[w] = 0u;
            }
            return;
        }
    }
    const uint32_t ue = static_cast<uint32_t>(eid);

    G_CPTR(uint16_t) g_in = reinterpret_cast<G_CPTR(uint16_t)>(args.gate_va) + static_cast<uint64_t>(p) * I;
    G_CPTR(uint16_t) u_in = reinterpret_cast<G_CPTR(uint16_t)>(args.up_va) + static_cast<uint64_t>(p) * I;
    G_CPTR(uint16_t) svh_p = reinterpret_cast<G_CPTR(uint16_t)>(args.svh_interleaved_va) + static_cast<uint64_t>(ue) * (2u * I);
    G_CPTR(uint16_t) dsuh_p = reinterpret_cast<G_CPTR(uint16_t)>(args.down_suh_va) + static_cast<uint64_t>(ue) * I;
    G_CPTR(uint16_t) pre_s = (args.pre_signs_va != 0ull)
        ? (reinterpret_cast<G_CPTR(uint16_t)>(args.pre_signs_va) + static_cast<uint64_t>(ue) * (2u * I))
        : nullptr;
    G_CPTR(uint16_t) post_s = (args.post_signs_va != 0ull)
        ? (reinterpret_cast<G_CPTR(uint16_t)>(args.post_signs_va) + static_cast<uint64_t>(ue) * I)
        : nullptr;

    G_PTR(int8_t) out_i8 = reinterpret_cast<G_PTR(int8_t)>(args.out_i8_va) + static_cast<uint64_t>(p) * I;
    G_PTR(float) out_sc = reinterpret_cast<G_PTR(float)>(args.out_sc_va);

    __shared__ float sAct[4096];
    __shared__ float sWaveMax[8];

    const uint32_t n_b = I >> 7;
    const float lim = args.silu_limit;
    float local_max = 0.0f;

    for (uint32_t b = wave; b < n_b; b += 8u) {
        // Process 2 chunks c = 2*b, 2*b+1 of 128 interleaved elements -> 128 activated elements in sAct.
        #pragma unroll
        for (uint32_t sub = 0u; sub < 2u; ++sub) {
            const uint32_t c = b * 2u + sub;
            const uint32_t src_base = c * 64u + ((lane >> 4) << 5) + ((lane & 7u) << 2);
            const bool is_up = ((lane & 8u) != 0u);
            G_CPTR(uint16_t) src_ptr = is_up ? (u_in + src_base) : (g_in + src_base);

            float v[4];
            const uint2 src_v = *reinterpret_cast<G_CPTR(uint2)>(src_ptr);
            hix2_unpack_h2_word(src_v.x, v[0], v[1]);
            hix2_unpack_h2_word(src_v.y, v[2], v[3]);
            hix2_trellismx::h128_wave_inplace(v, lane);

            const uint32_t svh_off = c * 128u + lane * 4u;
            const uint2 svh_v = *reinterpret_cast<G_CPTR(uint2)>(svh_p + svh_off);
            float sv[4];
            hix2_unpack_h2_word(svh_v.x, sv[0], sv[1]);
            hix2_unpack_h2_word(svh_v.y, sv[2], sv[3]);
            #pragma unroll
            for (int i = 0; i < 4; ++i) v[i] *= sv[i];
            hix2_trellismx::h128_wave_inplace(v, lane);

            if (pre_s != nullptr) {
                const uint2 pre_v = *reinterpret_cast<G_CPTR(uint2)>(pre_s + svh_off);
                float pv[4];
                hix2_unpack_h2_word(pre_v.x, pv[0], pv[1]);
                hix2_unpack_h2_word(pre_v.y, pv[2], pv[3]);
                #pragma unroll
                for (int i = 0; i < 4; ++i) v[i] *= pv[i];
            }

            const float g0 = fminf(v[0], lim);
            const float u0 = ds41_clamp(v[1], -lim, lim);
            const float a0 = g0 * ds41_sigmoid(g0) * u0;
            const float g1 = fminf(v[2], lim);
            const float u1 = ds41_clamp(v[3], -lim, lim);
            const float a1 = g1 * ds41_sigmoid(g1) * u1;

            const uint32_t dst_off = b * 128u + sub * 64u + lane * 2u;
            sAct[dst_off + 0u] = a0;
            sAct[dst_off + 1u] = a1;
        }

        // Read 128 consecutive activated elements (4 floats/lane) for post_signs -> H128 -> *down_suh -> H128.
        const uint32_t off128 = b * 128u + lane * 4u;
        float wv[4];
        #pragma unroll
        for (int i = 0; i < 4; ++i) wv[i] = sAct[off128 + i];
        if (post_s != nullptr) {
            const uint2 post_v = *reinterpret_cast<G_CPTR(uint2)>(post_s + off128);
            float qv[4];
            hix2_unpack_h2_word(post_v.x, qv[0], qv[1]);
            hix2_unpack_h2_word(post_v.y, qv[2], qv[3]);
            #pragma unroll
            for (int i = 0; i < 4; ++i) wv[i] *= qv[i];
        }
        hix2_trellismx::h128_wave_inplace(wv, lane);
        const uint2 dsuh_v = *reinterpret_cast<G_CPTR(uint2)>(dsuh_p + off128);
        float dv[4];
        hix2_unpack_h2_word(dsuh_v.x, dv[0], dv[1]);
        hix2_unpack_h2_word(dsuh_v.y, dv[2], dv[3]);
        #pragma unroll
        for (int i = 0; i < 4; ++i) wv[i] *= dv[i];
        hix2_trellismx::h128_wave_inplace(wv, lane);
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            sAct[off128 + i] = wv[i];
            local_max = fmaxf(local_max, fabsf(wv[i]));
        }
    }

    const float wmax = hix2_wave_max_f32(local_max);
    if (lane == 0u) sWaveMax[wave] = wmax;
    __syncthreads();

    float row_max = (tid < 8u) ? sWaveMax[tid] : 0.0f;
    row_max = hix2_wave_max_f32(row_max);
    if (tid == 0u) sWaveMax[0] = row_max;
    __syncthreads();

    const float amax = sWaveMax[0];
    const float sc = (amax > 0.0f) ? (amax / 127.0f) : 1.0f;
    const float inv_sc = (amax > 0.0f) ? (127.0f / amax) : 0.0f;
    if (tid == 0u) out_sc[p] = sc;

    for (uint32_t idx = tid * 4u; idx < I; idx += 256u * 4u) {
        const uint32_t q0 = static_cast<uint32_t>(static_cast<uint8_t>(f32_to_i8_rne(sAct[idx + 0u] * inv_sc)));
        const uint32_t q1 = static_cast<uint32_t>(static_cast<uint8_t>(f32_to_i8_rne(sAct[idx + 1u] * inv_sc)));
        const uint32_t q2 = static_cast<uint32_t>(static_cast<uint8_t>(f32_to_i8_rne(sAct[idx + 2u] * inv_sc)));
        const uint32_t q3 = static_cast<uint32_t>(static_cast<uint8_t>(f32_to_i8_rne(sAct[idx + 3u] * inv_sc)));
        *reinterpret_cast<G_PTR(uint32_t)>(out_i8 + idx) = q0 | (q1 << 8) | (q2 << 16) | (q3 << 24);
    }
}

// ---------------------------------------------------------------------------
// 3. Coupled Output Accumulator (linear across EP ranks):
//    H512( H128( sum_{k} w_k * routed_k ) * down_svh ) + shared
// Grid: (m_tokens, hidden / 512, 1), Block: (256, 1, 1)
// ---------------------------------------------------------------------------
extern "C" __global__ __launch_bounds__(256)
void hix2_ds41_trellismx_output_accum(Hix2Ds41TrellisOutputArgs args) {
    const uint32_t m = static_cast<uint32_t>(blockIdx.x);
    const uint32_t h512_blk = static_cast<uint32_t>(blockIdx.y);
    const uint32_t H = args.hidden;
    if (m >= args.m_tokens || h512_blk * 512u >= H) return;

    const uint32_t tid = static_cast<uint32_t>(threadIdx.x);
    const uint32_t wave = tid >> 5;
    const uint32_t lane = tid & 31u;
    const uint32_t tk = args.top_k;
    const uint32_t col_base = h512_blk * 512u;

    G_CPTR(uint16_t) routed = reinterpret_cast<G_CPTR(uint16_t)>(args.routed_va);
    G_CPTR(float) wts = reinterpret_cast<G_CPTR(float)>(args.weights_va);
    G_CPTR(uint16_t) dsvh = reinterpret_cast<G_CPTR(uint16_t)>(args.down_svh_va);
    G_CPTR(uint16_t) shared = reinterpret_cast<G_CPTR(uint16_t)>(args.shared_va);
    G_PTR(uint16_t) out = reinterpret_cast<G_PTR(uint16_t)>(args.out_va);

    __shared__ float s512[512];

    // Waves 0..3 own the 4 128-wide chunks of this 512-element block (4 floats/lane).
    if (wave < 4u) {
        const uint32_t off128 = wave * 128u + lane * 4u;
        const uint32_t g_col = col_base + off128;
        float sum[4] = {0.0f, 0.0f, 0.0f, 0.0f};
        for (uint32_t k = 0u; k < tk; ++k) {
            const float wt = wts[static_cast<uint64_t>(m) * tk + k];
            if (wt != 0.0f) {
                G_CPTR(uint16_t) rp = routed + (static_cast<uint64_t>(m) * tk + k) * H + g_col;
                const uint2 rv = *reinterpret_cast<G_CPTR(uint2)>(rp);
                float rf[4];
                hix2_unpack_h2_word(rv.x, rf[0], rf[1]);
                hix2_unpack_h2_word(rv.y, rf[2], rf[3]);
                #pragma unroll
                for (int i = 0; i < 4; ++i) {
                    sum[i] = fmaf(wt, rf[i], sum[i]);
                }
            }
        }
        hix2_trellismx::h128_wave_inplace(sum, lane);
        const uint2 dsv = *reinterpret_cast<G_CPTR(uint2)>(dsvh + g_col);
        float df[4];
        hix2_unpack_h2_word(dsv.x, df[0], df[1]);
        hix2_unpack_h2_word(dsv.y, df[2], df[3]);
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            s512[off128 + i] = sum[i] * df[i];
        }
    }
    __syncthreads();

    const float e0 = s512[tid * 2u + 0u];
    const float e1 = s512[tid * 2u + 1u];
    hix2_trellismx::h512_block_to_lds(e0, e1, s512, tid);

    const uint32_t c0 = col_base + tid * 2u;
    float y0 = s512[tid * 2u + 0u];
    float y1 = s512[tid * 2u + 1u];
    if (args.has_shared != 0u && shared != nullptr) {
        const uint64_t sh_off = static_cast<uint64_t>(m) * H + c0;
        float s0, s1;
        hix2_unpack_h2_word(*reinterpret_cast<G_CPTR(uint32_t)>(shared + sh_off), s0, s1);
        y0 += s0;
        y1 += s1;
    }
    const uint64_t out_off = static_cast<uint64_t>(m) * H + c0;
    *reinterpret_cast<G_PTR(uint32_t)>(out + out_off) = hix2_pack_h2_bits(y0, y1);
}

// ---------------------------------------------------------------------------
// 4. Pass-1 Tile Decoder -> row-major int8[ns, K] (+ row_scale for k2/k3)
// Grid: (ceil(n_tiles / 8), 1, 1), Block: (256, 1, 1) — 1 Wave32 per 16x16 tile.
// Note: K4 requires blk_k >= 64 scales and is executed directly in gemv_grouped/moe_gemm.
// ---------------------------------------------------------------------------
extern "C" __global__ __launch_bounds__(256)
void hix2_ds41_trellismx_decode_i8_csf(Hix2Ds41TrellisDecodeArgs args) {
    const Hix2Ds41TrellisDesc desc = *reinterpret_cast<G_CPTR(Hix2Ds41TrellisDesc)>(args.desc_va);
    // Reject K4 uniformly (ABI expects blk_k=64 scales; avoid 4x-OOB K16 writes).
    if (desc.rate == HIX2_TRELLIS_RATE_K4 || (args.k_cols & 15u) != 0u) return;

    const uint32_t tid = static_cast<uint32_t>(threadIdx.x);
    const uint32_t wave = tid >> 5;
    const uint32_t lane = tid & 31u;
    const uint32_t tile_idx = static_cast<uint32_t>(blockIdx.x) * 8u + wave;

    const uint32_t n_kt = args.k_cols >> 4;
    const uint32_t rt0 = args.r0 >> 4;
    const uint32_t n_rt_s = (args.ns + 15u) >> 4;
    const bool active = (tile_idx < n_rt_s * n_kt);

    __shared__ int8_t sTile[8][16][16];

    uint32_t rt_local = 0u;
    uint32_t kt = 0u;
    uint32_t rt = 0u;
    if (active) {
        rt_local = tile_idx / n_kt;
        kt = tile_idx - rt_local * n_kt;
        rt = rt0 + rt_local;
        const uint32_t g_tile = rt * n_kt + kt;

        G_CPTR(uint32_t) tile_u32 = reinterpret_cast<G_CPTR(uint32_t)>(desc.trellis_va) +
            static_cast<uint64_t>(g_tile) * desc.words_per_tile;
        uint32_t wins[8];
        hix2_trellismx::ring3_extract_lane_shfl(tile_u32, lane, desc.bits, wins);

        const uint32_t r = lane & 3u;
        const uint32_t n0 = 2u * (lane >> 3) + ((lane >> 2) & 1u);
        const uint32_t col32 = kt >> 1;

        const uint32_t row0 = rt * 16u + n0;
        const uint32_t row1 = row0 + 8u;
        const auto csf0 = hix2_trellismx::csf_load_row_meta(desc, row0);
        const auto csf1 = hix2_trellismx::csf_load_row_meta(desc, row1);
        const uint32_t sh0 = hix2_trellismx::csf_block_shift_meta(desc, csf0, row0, col32);
        const uint32_t sh1 = hix2_trellismx::csf_block_shift_meta(desc, csf1, row1, col32);

        #pragma unroll
        for (uint32_t j = 0u; j < 8u; ++j) {
            const uint32_t jm = j & 3u;
            const uint32_t col_k = 2u * r + (((jm & 2u) << 2) | (jm & 1u));
            const uint32_t row_l = n0 + ((j >= 4u) ? 8u : 0u);
            const uint32_t sh = (j >= 4u) ? sh1 : sh0;
            const int32_t q = hix2_trellismx::npk_e2m1_x2(wins[j]) << sh;
            sTile[wave][row_l][col_k] = static_cast<int8_t>(q);
        }
    }
    __syncthreads();

    if (active && lane < 16u) {
        G_PTR(int8_t) out_i8 = reinterpret_cast<G_PTR(int8_t)>(args.out_i8_va);
        const uint32_t out_row = rt_local * 16u + lane;
        if (out_row < args.ns) {
            const uint4 vec = *reinterpret_cast<const uint4*>(&sTile[wave][lane][0]);
            *reinterpret_cast<G_PTR(uint4)>(out_i8 + static_cast<uint64_t>(out_row) * args.k_cols + kt * 16u) = vec;
            // Row scale = 2^(base - 128) emitted once by kt == 0 wave
            if (kt == 0u && args.out_scale_va != 0ull) {
                G_CPTR(uint8_t) bases = reinterpret_cast<G_CPTR(uint8_t)>(desc.scale_base_va);
                const uint32_t b = static_cast<uint32_t>(bases[rt * 16u + lane]);
                const float rs = (b == 0u) ? 0.0f : __builtin_bit_cast(float, (b > 1u ? (b - 1u) : 1u) << 23);
                reinterpret_cast<G_PTR(float)>(args.out_scale_va)[out_row] = (b == 1u) ? (0.5f * __builtin_bit_cast(float, 1u << 23)) : rs;
            }
        }
    }
}

// ---------------------------------------------------------------------------
// 5. Grouped Small-M Wave32 Decode / Verify GEMV (M = 1..8, pairs <= 128)
// Grid: (ceil(N/16), pairs, 1) single, or (2*ceil(N/16), pairs, 1) dual w1|w3
// (dual mode reuses dead lut_e2m1_va=w3_descs_va, lut_e4m3_va=out3_va; zero ABI change).
extern "C" __global__ __launch_bounds__(128)
void hix2_ds41_trellismx_gemv_grouped(Hix2Ds41TrellisGemvGroupedArgs args) {
    const uint32_t n_tiles_x = args.out_stride >> 4;
    const bool is_w3 = (n_tiles_x != 0u) && ((args.out_stride & 15u) == 0u) &&
                       (static_cast<uint32_t>(blockIdx.x) >= n_tiles_x) &&
                       (args.lut_e2m1_va != 0ull) && (args.lut_e4m3_va != 0ull);
    const uint32_t rt = is_w3 ? (static_cast<uint32_t>(blockIdx.x) - n_tiles_x) : static_cast<uint32_t>(blockIdx.x);
    const uint64_t descs_va = is_w3 ? args.lut_e2m1_va : args.descs_va;
    const uint64_t out_base_va = is_w3 ? args.lut_e4m3_va : args.out_va;
    const uint32_t g_idx = static_cast<uint32_t>(blockIdx.y);
    const uint32_t n_uniq = hix2_readfirst_u32(*reinterpret_cast<G_CPTR(uint32_t)>(args.num_uniq_va));
    if (g_idx >= n_uniq) return;

    G_CPTR(Hix2MoeUniqueGroup) grp = reinterpret_cast<G_CPTR(Hix2MoeUniqueGroup)>(args.groups_va) + g_idx;
    const uint32_t eid = hix2_readfirst_u32(grp->eid);
    const uint32_t raw_cnt = hix2_readfirst_u32(grp->count);
    if (raw_cnt == 0u || static_cast<int32_t>(eid) < 0) return;
    const uint32_t m_cnt = (raw_cnt <= 8u) ? raw_cnt : 8u;

    const Hix2Ds41TrellisDesc desc = reinterpret_cast<G_CPTR(Hix2Ds41TrellisDesc)>(descs_va)[eid];
    const uint32_t n_rt = desc.r_total >> 4;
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

    const uint32_t K = desc.k_cols;
    if ((K & 31u) != 0u) return;
    const uint32_t n_kt = K >> 4;
    const uint32_t n_k32 = K >> 5;
    const uint32_t r = lane & 3u;
    const uint32_t n0 = 2u * (lane >> 3) + ((lane >> 2) & 1u);
    const uint32_t row0 = rt * 16u + n0;
    const uint32_t row1 = row0 + 8u;

    G_CPTR(int8_t) x_i8 = reinterpret_cast<G_CPTR(int8_t)>(args.x_i8_va);
    G_CPTR(float) x_sc = reinterpret_cast<G_CPTR(float)>(args.x_sc_va);
    G_CPTR(uint32_t) base_trellis = reinterpret_cast<G_CPTR(uint32_t)>(desc.trellis_va) +
        static_cast<uint64_t>(rt) * n_kt * desc.words_per_tile;
    const uint64_t trellis_bytes = static_cast<uint64_t>(n_rt) * n_kt * desc.words_per_tile * sizeof(uint32_t);
    const auto trellis_view = hix2_kir::kir_make_raw_buffer_view(desc.trellis_va, trellis_bytes, args.use_slc != 0u);
    const uint32_t r3pk = hix2_trellismx::ring3_lane_geom_pk(lane, desc.bits);
    const uint32_t ring_sz = desc.bits << 3;
    const uint32_t wpt = desc.words_per_tile;

    __shared__ float sOut[4][8][16];

    auto pack_npk_w4 = [](const uint32_t w[4], uint32_t sh) __attribute__((always_inline)) -> int32_t {
        const uint32_t a = static_cast<uint32_t>(static_cast<uint8_t>(hix2_trellismx::npk_e2m1_x2(w[0]) << sh));
        const uint32_t b = static_cast<uint32_t>(static_cast<uint8_t>(hix2_trellismx::npk_e2m1_x2(w[1]) << sh));
        const uint32_t c = static_cast<uint32_t>(static_cast<uint8_t>(hix2_trellismx::npk_e2m1_x2(w[2]) << sh));
        const uint32_t d = static_cast<uint32_t>(static_cast<uint8_t>(hix2_trellismx::npk_e2m1_x2(w[3]) << sh));
        return static_cast<int32_t>(a | (b << 8) | (c << 16) | (d << 24));
    };

    auto pack_x_h2 = [](G_CPTR(int8_t) xp, uint32_t kx0, uint32_t kx1, uint32_t& xh0, uint32_t& xh1) __attribute__((always_inline)) {
        const uint32_t xlo = static_cast<uint32_t>(*reinterpret_cast<G_CPTR(uint16_t)>(xp + kx0));
        const uint32_t xhi = static_cast<uint32_t>(*reinterpret_cast<G_CPTR(uint16_t)>(xp + kx1));
        xh0 = pack_i8_pair_h2(static_cast<int8_t>(xlo & 0xFFu), static_cast<int8_t>(xlo >> 8));
        xh1 = pack_i8_pair_h2(static_cast<int8_t>(xhi & 0xFFu), static_cast<int8_t>(xhi >> 8));
    };

    if (desc.rate != HIX2_TRELLIS_RATE_K4) {
        const auto csf0 = hix2_trellismx::csf_load_row_meta(desc, row0);
        const auto csf1 = hix2_trellismx::csf_load_row_meta(desc, row1);
        G_CPTR(uint8_t) bases = reinterpret_cast<G_CPTR(uint8_t)>(desc.scale_base_va);
        const uint32_t b0 = static_cast<uint32_t>(bases[row0]);
        const uint32_t b1 = static_cast<uint32_t>(bases[row1]);
        const float rs0 = (b0 == 0u) ? 0.0f : ((b0 == 1u) ? (0.5f * __builtin_bit_cast(float, 1u << 23)) : __builtin_bit_cast(float, (b0 - 1u) << 23));
        const float rs1 = (b1 == 0u) ? 0.0f : ((b1 == 1u) ? (0.5f * __builtin_bit_cast(float, 1u << 23)) : __builtin_bit_cast(float, (b1 - 1u) << 23));

        if (m_cnt == 1u) {
            const uint32_t xrow0 = xr_lo & 0xFFu;
            G_CPTR(int8_t) xp0 = x_i8 + static_cast<uint64_t>(xrow0) * K;
            int32_t a0 = 0;
            int32_t a1 = 0;
            uint32_t bp_idx0 = ~0u, bp_w0 = 0u, bp_idx1 = ~0u, bp_w1 = 0u;
            uint32_t tw_cur = (wave < n_k32)
                ? hix2_trellismx::ring3_load_tw_nt(base_trellis + static_cast<uint64_t>(wave * 2u) * wpt, lane, ring_sz, trellis_view, args.use_slc)
                : 0u;
            // Software-pipelined tw_cur prefetch overlaps NT slc HBM latency with NPK decode + sdot4.
            for (uint32_t col32 = wave; col32 < n_k32; col32 += 4u) {
                const uint32_t sh0 = hix2_trellismx::csf_block_shift_meta_bp(desc, csf0, row0, col32, bp_idx0, bp_w0);
                const uint32_t sh1 = hix2_trellismx::csf_block_shift_meta_bp(desc, csf1, row1, col32, bp_idx1, bp_w1);
                #pragma unroll
                for (uint32_t sub = 0u; sub < 2u; ++sub) {
                    const uint32_t kt = col32 * 2u + sub;
                    G_CPTR(uint32_t) tile_p = base_trellis + static_cast<uint64_t>(kt) * wpt;
                    uint32_t wins[8];
                    hix2_trellismx::ring3_extract_from_tw_pk(tw_cur, tile_p, r3pk, desc.bits, wins);
                    const uint32_t next_kt = (sub == 0u) ? (kt + 1u) : ((col32 + 4u) * 2u);
                    if (sub == 0u || (col32 + 4u) < n_k32) {
                        tw_cur = hix2_trellismx::ring3_load_tw_nt(base_trellis + static_cast<uint64_t>(next_kt) * wpt, lane, ring_sz, trellis_view, args.use_slc);
                    }
                    const int32_t wpack0 = pack_npk_w4(&wins[0], sh0);
                    const int32_t wpack1 = pack_npk_w4(&wins[4], sh1);
                    const uint32_t kx0 = kt * 16u + 2u * r;
                    const uint32_t kx1 = kx0 + 8u;
                    const uint32_t xlo = static_cast<uint32_t>(*reinterpret_cast<G_CPTR(uint16_t)>(xp0 + kx0));
                    const uint32_t xhi = static_cast<uint32_t>(*reinterpret_cast<G_CPTR(uint16_t)>(xp0 + kx1));
                    const int32_t xpack = static_cast<int32_t>(xlo | (xhi << 16));
                    a0 = sdot4_i8(wpack0, xpack, a0);
                    a1 = sdot4_i8(wpack1, xpack, a1);
                }
            }
            a0 += hix2_shfl_xor_i32<1>(a0);
            a0 += hix2_shfl_xor_i32<2>(a0);
            a1 += hix2_shfl_xor_i32<1>(a1);
            a1 += hix2_shfl_xor_i32<2>(a1);
            if (r == 0u) {
                const float xs = x_sc[xrow0];
                sOut[wave][0][n0] = static_cast<float>(a0) * rs0 * xs;
                sOut[wave][0][n0 + 8u] = static_cast<float>(a1) * rs1 * xs;
            }
        } else {
            // Single-pass up to 6 tokens (covers DSpark verify m=5..6 without 2x weight reads)
            // without loop-carried tw_cur/bp caches to stay <= 96 VGPRs (10w/simd, 0v/0s spills).
            #pragma unroll 1
            for (uint32_t m_base = 0u; m_base < m_cnt; m_base += 6u) {
                int32_t acc0[6] = {0, 0, 0, 0, 0, 0};
                int32_t acc1[6] = {0, 0, 0, 0, 0, 0};
                #pragma unroll 1
                for (uint32_t col32 = wave; col32 < n_k32; col32 += 4u) {
                    const uint32_t sh0 = hix2_trellismx::csf_block_shift_meta(desc, csf0, row0, col32);
                    const uint32_t sh1 = hix2_trellismx::csf_block_shift_meta(desc, csf1, row1, col32);
                    #pragma unroll 1
                    for (uint32_t sub = 0u; sub < 2u; ++sub) {
                        const uint32_t kt = col32 * 2u + sub;
                        G_CPTR(uint32_t) tile_p = base_trellis + static_cast<uint64_t>(kt) * wpt;
                        uint32_t wins[8];
                        hix2_trellismx::ring3_extract_lane_nt_pk(tile_p, lane, r3pk, desc.bits, wins, trellis_view, args.use_slc);
                        const int32_t wpack0 = pack_npk_w4(&wins[0], sh0);
                        const int32_t wpack1 = pack_npk_w4(&wins[4], sh1);
                        const uint32_t kx0 = kt * 16u + 2u * r;
                        const uint32_t kx1 = kx0 + 8u;
                        #pragma unroll
                        for (uint32_t mi = 0u; mi < 6u; ++mi) {
                            const uint32_t m = m_base + mi;
                            if (m < m_cnt) {
                                const uint32_t xrow = (((m < 4u) ? xr_lo : xr_hi) >> ((m & 3u) * 8u)) & 0xFFu;
                                G_CPTR(int8_t) xp = x_i8 + static_cast<uint64_t>(xrow) * K;
                                const uint32_t xlo = static_cast<uint32_t>(*reinterpret_cast<G_CPTR(uint16_t)>(xp + kx0));
                                const uint32_t xhi = static_cast<uint32_t>(*reinterpret_cast<G_CPTR(uint16_t)>(xp + kx1));
                                const int32_t xpack = static_cast<int32_t>(xlo | (xhi << 16));
                                acc0[mi] = sdot4_i8(wpack0, xpack, acc0[mi]);
                                acc1[mi] = sdot4_i8(wpack1, xpack, acc1[mi]);
                            }
                        }
                    }
                }
                #pragma unroll
                for (uint32_t mi = 0u; mi < 6u; ++mi) {
                    const uint32_t m = m_base + mi;
                    if (m < m_cnt) {
                        int32_t s0 = acc0[mi];
                        s0 += hix2_shfl_xor_i32<1>(s0);
                        s0 += hix2_shfl_xor_i32<2>(s0);
                        int32_t s1 = acc1[mi];
                        s1 += hix2_shfl_xor_i32<1>(s1);
                        s1 += hix2_shfl_xor_i32<2>(s1);
                        if (r == 0u) {
                            const uint32_t xrow = (((m < 4u) ? xr_lo : xr_hi) >> ((m & 3u) * 8u)) & 0xFFu;
                            const float xs = x_sc[xrow];
                            sOut[wave][m][n0] = static_cast<float>(s0) * rs0 * xs;
                            sOut[wave][m][n0 + 8u] = static_cast<float>(s1) * rs1 * xs;
                        }
                    }
                }
            }
        }
    } else {
        // K4 pure-ALU E4M3 -> exact v2h with v_dot2_f32_f16 (FP32 accum); UE8M0 scale factored per col32.
        G_CPTR(uint8_t) sc_p = reinterpret_cast<G_CPTR(uint8_t)>(desc.scale_meta_va);
        if (m_cnt == 1u) {
            const uint32_t xrow0 = xr_lo & 0xFFu;
            G_CPTR(int8_t) xp0 = x_i8 + static_cast<uint64_t>(xrow0) * K;
            float f0 = 0.0f;
            float f1 = 0.0f;
            uint32_t tw_cur = (wave < n_k32)
                ? hix2_trellismx::ring3_load_tw_nt(base_trellis + static_cast<uint64_t>(wave * 2u) * wpt, lane, ring_sz, trellis_view, args.use_slc)
                : 0u;
            for (uint32_t col32 = wave; col32 < n_k32; col32 += 4u) {
                const float sc0 = hix2_trellismx::ue8m0_to_f32(sc_p[static_cast<uint64_t>(row0) * n_k32 + col32]);
                const float sc1 = hix2_trellismx::ue8m0_to_f32(sc_p[static_cast<uint64_t>(row1) * n_k32 + col32]);
                float t0 = 0.0f;
                float t1 = 0.0f;
                #pragma unroll
                for (uint32_t sub = 0u; sub < 2u; ++sub) {
                    const uint32_t kt = col32 * 2u + sub;
                    G_CPTR(uint32_t) tile_p = base_trellis + static_cast<uint64_t>(kt) * wpt;
                    uint32_t wins[8];
                    hix2_trellismx::ring3_extract_from_tw_pk(tw_cur, tile_p, r3pk, desc.bits, wins);
                    const uint32_t next_kt = (sub == 0u) ? (kt + 1u) : ((col32 + 4u) * 2u);
                    if (sub == 0u || (col32 + 4u) < n_k32) {
                        tw_cur = hix2_trellismx::ring3_load_tw_nt(base_trellis + static_cast<uint64_t>(next_kt) * wpt, lane, ring_sz, trellis_view, args.use_slc);
                    }
                    const uint32_t w0_lo = hix2_trellismx::npk_e4m3_h2_bits(wins[0], wins[1]);
                    const uint32_t w0_hi = hix2_trellismx::npk_e4m3_h2_bits(wins[2], wins[3]);
                    const uint32_t w1_lo = hix2_trellismx::npk_e4m3_h2_bits(wins[4], wins[5]);
                    const uint32_t w1_hi = hix2_trellismx::npk_e4m3_h2_bits(wins[6], wins[7]);
                    const uint32_t kx0 = kt * 16u + 2u * r;
                    uint32_t xh0, xh1;
                    pack_x_h2(xp0, kx0, kx0 + 8u, xh0, xh1);
                    t0 = hix2_dot2_u32(w0_hi, xh1, hix2_dot2_u32(w0_lo, xh0, t0));
                    t1 = hix2_dot2_u32(w1_hi, xh1, hix2_dot2_u32(w1_lo, xh0, t1));
                }
                f0 = fmaf(t0, sc0, f0);
                f1 = fmaf(t1, sc1, f1);
            }
            f0 += hix2_shfl_xor_f32<1>(f0);
            f0 += hix2_shfl_xor_f32<2>(f0);
            f1 += hix2_shfl_xor_f32<1>(f1);
            f1 += hix2_shfl_xor_f32<2>(f1);
            if (r == 0u) {
                const float xs = x_sc[xrow0];
                sOut[wave][0][n0] = f0 * xs;
                sOut[wave][0][n0 + 8u] = f1 * xs;
            }
        } else {
            // Single-pass up to 6 tokens (covers DSpark verify m=5..6 without 2x weight reads)
            // without loop-carried tw_cur prefetch to stay <= 96 VGPRs (10w/simd, 0v/0s spills).
            #pragma unroll 1
            for (uint32_t m_base = 0u; m_base < m_cnt; m_base += 6u) {
                float facc0[6] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
                float facc1[6] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
                #pragma unroll 1
                for (uint32_t col32 = wave; col32 < n_k32; col32 += 4u) {
                    const float sc0 = hix2_trellismx::ue8m0_to_f32(sc_p[static_cast<uint64_t>(row0) * n_k32 + col32]);
                    const float sc1 = hix2_trellismx::ue8m0_to_f32(sc_p[static_cast<uint64_t>(row1) * n_k32 + col32]);
                    #pragma unroll 1
                    for (uint32_t sub = 0u; sub < 2u; ++sub) {
                        const uint32_t kt = col32 * 2u + sub;
                        G_CPTR(uint32_t) tile_p = base_trellis + static_cast<uint64_t>(kt) * wpt;
                        uint32_t wins[8];
                        hix2_trellismx::ring3_extract_lane_nt_pk(tile_p, lane, r3pk, desc.bits, wins, trellis_view, args.use_slc);
                        const uint32_t w0_lo = hix2_trellismx::npk_e4m3_h2_bits(wins[0], wins[1]);
                        const uint32_t w0_hi = hix2_trellismx::npk_e4m3_h2_bits(wins[2], wins[3]);
                        const uint32_t w1_lo = hix2_trellismx::npk_e4m3_h2_bits(wins[4], wins[5]);
                        const uint32_t w1_hi = hix2_trellismx::npk_e4m3_h2_bits(wins[6], wins[7]);
                        const uint32_t kx0 = kt * 16u + 2u * r;
                        #pragma unroll
                        for (uint32_t mi = 0u; mi < 6u; ++mi) {
                            const uint32_t m = m_base + mi;
                            if (m < m_cnt) {
                                const uint32_t xrow = (((m < 4u) ? xr_lo : xr_hi) >> ((m & 3u) * 8u)) & 0xFFu;
                                G_CPTR(int8_t) xp = x_i8 + static_cast<uint64_t>(xrow) * K;
                                uint32_t xh0, xh1;
                                pack_x_h2(xp, kx0, kx0 + 8u, xh0, xh1);
                                const float d0 = hix2_dot2_u32(w0_hi, xh1, hix2_dot2_u32(w0_lo, xh0, 0.0f));
                                const float d1 = hix2_dot2_u32(w1_hi, xh1, hix2_dot2_u32(w1_lo, xh0, 0.0f));
                                facc0[mi] = fmaf(d0, sc0, facc0[mi]);
                                facc1[mi] = fmaf(d1, sc1, facc1[mi]);
                            }
                        }
                    }
                }
                #pragma unroll
                for (uint32_t mi = 0u; mi < 6u; ++mi) {
                    const uint32_t m = m_base + mi;
                    if (m < m_cnt) {
                        float v0 = facc0[mi];
                        v0 += hix2_shfl_xor_f32<1>(v0);
                        v0 += hix2_shfl_xor_f32<2>(v0);
                        float v1 = facc1[mi];
                        v1 += hix2_shfl_xor_f32<1>(v1);
                        v1 += hix2_shfl_xor_f32<2>(v1);
                        if (r == 0u) {
                            const uint32_t xrow = (((m < 4u) ? xr_lo : xr_hi) >> ((m & 3u) * 8u)) & 0xFFu;
                            const float xs = x_sc[xrow];
                            sOut[wave][m][n0] = v0 * xs;
                            sOut[wave][m][n0 + 8u] = v1 * xs;
                        }
                    }
                }
            }
        }
    }
    __syncthreads();

    // Final cross-wave sum (4 waves -> out): 128 threads cover m_cnt * 16 outputs cleanly.
    G_PTR(uint16_t) out = reinterpret_cast<G_PTR(uint16_t)>(out_base_va);
    const uint32_t total_out = m_cnt * 16u;
    if (tid < total_out) {
        const uint32_t m = tid >> 4;
        const uint32_t row_l = tid & 15u;
        const float sum = sOut[0][m][row_l] + sOut[1][m][row_l] + sOut[2][m][row_l] + sOut[3][m][row_l];
        const uint32_t op_w = (m < 4u) ? op_lo : op_hi;
        const uint32_t opid = (op_w >> ((m & 3u) * 8u)) & 0xFFu;
        out[static_cast<uint64_t>(opid) * args.out_stride + rt * 16u + row_l] = hix2_f2h_bits(sum);
    }
}

// ---------------------------------------------------------------------------
// 5b. Split Pure-sdot4 K2/K3 Grouped Small-M GEMV (M = 1..8, pairs <= 128)
// Grid: (ceil(N/16), pairs, 1) single, or (2*ceil(N/16), pairs, 1) dual w1|w3.
// Skips K4 experts immediately; restores tw_cur prefetch + bp_word caching for m>1.
// ---------------------------------------------------------------------------
#if defined(HIX2_RDNA3)
extern "C" __global__ __launch_bounds__(128)
#else
extern "C" __global__ __launch_bounds__(128) __attribute__((amdgpu_waves_per_eu(10, 16)))
#endif
void hix2_ds41_trellismx_gemv_grouped_i8(Hix2Ds41TrellisGemvGroupedArgs args) {
    const uint32_t n_tiles_x = args.out_stride >> 4;
    const bool is_w3 = (n_tiles_x != 0u) && ((args.out_stride & 15u) == 0u) &&
                       (static_cast<uint32_t>(blockIdx.x) >= n_tiles_x) &&
                       (args.lut_e2m1_va != 0ull) && (args.lut_e4m3_va != 0ull);
    const uint32_t rt = is_w3 ? (static_cast<uint32_t>(blockIdx.x) - n_tiles_x) : static_cast<uint32_t>(blockIdx.x);
    const uint64_t descs_va = is_w3 ? args.lut_e2m1_va : args.descs_va;
    const uint64_t out_base_va = is_w3 ? args.lut_e4m3_va : args.out_va;
    const uint32_t g_idx = static_cast<uint32_t>(blockIdx.y);
    const uint32_t n_uniq = hix2_readfirst_u32(*reinterpret_cast<G_CPTR(uint32_t)>(args.num_uniq_va));
    if (g_idx >= n_uniq) return;

    G_CPTR(Hix2MoeUniqueGroup) grp = reinterpret_cast<G_CPTR(Hix2MoeUniqueGroup)>(args.groups_va) + g_idx;
    const uint32_t eid = hix2_readfirst_u32(grp->eid);
    const uint32_t raw_cnt = hix2_readfirst_u32(grp->count);
    if (raw_cnt == 0u || static_cast<int32_t>(eid) < 0) return;
    const uint32_t m_cnt = (raw_cnt <= 8u) ? raw_cnt : 8u;

    const Hix2Ds41TrellisDesc desc = reinterpret_cast<G_CPTR(Hix2Ds41TrellisDesc)>(descs_va)[eid];
    if (desc.rate == HIX2_TRELLIS_RATE_K4) return;
    const uint32_t n_rt = desc.r_total >> 4;
    if (rt >= n_rt) return;

    const uint32_t K = desc.k_cols;
    if ((K & 31u) != 0u) return;
    const uint32_t n_kt = K >> 4;
    const uint32_t n_k32 = K >> 5;

    const uint32_t tid = static_cast<uint32_t>(threadIdx.x);
    const uint32_t wave = tid >> 5;
    const uint32_t lane = tid & 31u;

    const uint32_t xr_lo_raw = hix2_readfirst_u32(*reinterpret_cast<G_CPTR(uint32_t)>(&grp->xrow[0]));
    const uint32_t xr_hi_raw = hix2_readfirst_u32(*reinterpret_cast<G_CPTR(uint32_t)>(&grp->xrow[4]));
    const uint32_t op_lo = hix2_readfirst_u32(*reinterpret_cast<G_CPTR(uint32_t)>(&grp->out_pid[0]));
    const uint32_t op_hi = hix2_readfirst_u32(*reinterpret_cast<G_CPTR(uint32_t)>(&grp->out_pid[4]));
    const uint32_t xr_lo = (args.x_is_pid != 0u) ? op_lo : xr_lo_raw;
    const uint32_t xr_hi = (args.x_is_pid != 0u) ? op_hi : xr_hi_raw;

    const uint32_t r = lane & 3u;
    const uint32_t n0 = 2u * (lane >> 3) + ((lane >> 2) & 1u);
    const uint32_t row0 = rt * 16u + n0;
    const uint32_t row1 = row0 + 8u;

    G_CPTR(int8_t) x_i8 = reinterpret_cast<G_CPTR(int8_t)>(args.x_i8_va);
    G_CPTR(float) x_sc = reinterpret_cast<G_CPTR(float)>(args.x_sc_va);
    G_CPTR(uint32_t) base_trellis = reinterpret_cast<G_CPTR(uint32_t)>(desc.trellis_va) +
        static_cast<uint64_t>(rt) * n_kt * desc.words_per_tile;
    const uint64_t trellis_bytes = static_cast<uint64_t>(n_rt) * n_kt * desc.words_per_tile * sizeof(uint32_t);
    const auto trellis_view = hix2_kir::kir_make_raw_buffer_view(desc.trellis_va, trellis_bytes, args.use_slc != 0u);
    const uint32_t r3pk = hix2_trellismx::ring3_lane_geom_pk(lane, desc.bits);
    const uint32_t ring_sz = desc.bits << 3;
    const uint32_t wpt = desc.words_per_tile;

    const auto csf0 = hix2_trellismx::csf_load_row_meta(desc, row0);
    const auto csf1 = hix2_trellismx::csf_load_row_meta(desc, row1);

    __shared__ float sOut[4][8][16];

    auto load_row_scale = [&](uint32_t row) __attribute__((always_inline)) -> float {
        const uint32_t b = static_cast<uint32_t>(reinterpret_cast<G_CPTR(uint8_t)>(desc.scale_base_va)[row]);
        return (b == 0u) ? 0.0f : ((b == 1u) ? (0.5f * __builtin_bit_cast(float, 1u << 23)) : __builtin_bit_cast(float, (b - 1u) << 23));
    };

    auto pack_npk_w4 = [](const uint32_t w[4], uint32_t sh) __attribute__((always_inline)) -> int32_t {
        const uint32_t a = static_cast<uint32_t>(static_cast<uint8_t>(hix2_trellismx::npk_e2m1_x2(w[0]) << sh));
        const uint32_t b = static_cast<uint32_t>(static_cast<uint8_t>(hix2_trellismx::npk_e2m1_x2(w[1]) << sh));
        const uint32_t c = static_cast<uint32_t>(static_cast<uint8_t>(hix2_trellismx::npk_e2m1_x2(w[2]) << sh));
        const uint32_t d = static_cast<uint32_t>(static_cast<uint8_t>(hix2_trellismx::npk_e2m1_x2(w[3]) << sh));
        return static_cast<int32_t>(a | (b << 8) | (c << 16) | (d << 24));
    };

    if (m_cnt == 1u) {
        const uint32_t xrow0 = xr_lo & 0xFFu;
        G_CPTR(int8_t) xp0 = x_i8 + static_cast<uint64_t>(xrow0) * K;
        int32_t a0 = 0;
        int32_t a1 = 0;
        uint32_t bp_idx = ~0u, bp_w0 = 0u, bp_w1 = 0u;
        uint32_t tw_cur = (wave < n_k32)
            ? hix2_trellismx::ring3_load_tw_nt(base_trellis + static_cast<uint64_t>(wave * 2u) * wpt, lane, ring_sz, trellis_view, args.use_slc)
            : 0u;
        for (uint32_t col32 = wave; col32 < n_k32; col32 += 4u) {
            if ((col32 >> 5) != bp_idx) {
                bp_idx = col32 >> 5;
                bp_w0 = hix2_trellismx::csf_load_bp_word(csf0, bp_idx);
                bp_w1 = hix2_trellismx::csf_load_bp_word(csf1, bp_idx);
            }
            const uint32_t sh0 = hix2_trellismx::csf_block_shift_meta_cached(desc, csf0, row0, col32, bp_w0);
            const uint32_t sh1 = hix2_trellismx::csf_block_shift_meta_cached(desc, csf1, row1, col32, bp_w1);
            #pragma unroll
            for (uint32_t sub = 0u; sub < 2u; ++sub) {
                const uint32_t kt = col32 * 2u + sub;
                G_CPTR(uint32_t) tile_p = base_trellis + static_cast<uint64_t>(kt) * wpt;
                uint32_t wins[8];
                hix2_trellismx::ring3_extract_from_tw_pk(tw_cur, tile_p, r3pk, desc.bits, wins);
                const uint32_t next_kt = (sub == 0u) ? (kt + 1u) : ((col32 + 4u) * 2u);
                if (sub == 0u || (col32 + 4u) < n_k32) {
                    tw_cur = hix2_trellismx::ring3_load_tw_nt(base_trellis + static_cast<uint64_t>(next_kt) * wpt, lane, ring_sz, trellis_view, args.use_slc);
                }
                const int32_t wpack0 = pack_npk_w4(&wins[0], sh0);
                const int32_t wpack1 = pack_npk_w4(&wins[4], sh1);
                const uint32_t kx0 = kt * 16u + 2u * r;
                const uint32_t kx1 = kx0 + 8u;
                const uint32_t xlo = static_cast<uint32_t>(*reinterpret_cast<G_CPTR(uint16_t)>(xp0 + kx0));
                const uint32_t xhi = static_cast<uint32_t>(*reinterpret_cast<G_CPTR(uint16_t)>(xp0 + kx1));
                const int32_t xpack = static_cast<int32_t>(xlo | (xhi << 16));
                a0 = sdot4_i8(wpack0, xpack, a0);
                a1 = sdot4_i8(wpack1, xpack, a1);
            }
        }
        a0 += hix2_shfl_xor_i32<1>(a0);
        a0 += hix2_shfl_xor_i32<2>(a0);
        a1 += hix2_shfl_xor_i32<1>(a1);
        a1 += hix2_shfl_xor_i32<2>(a1);
        if (r == 0u) {
            const float xs = x_sc[xrow0];
            sOut[wave][0][n0] = static_cast<float>(a0) * load_row_scale(row0) * xs;
            sOut[wave][0][n0 + 8u] = static_cast<float>(a1) * load_row_scale(row1) * xs;
        }
    } else {
        // Pure-sdot4 split frees enough VGPRs to restore tw_cur prefetch + bp_word caching for m=2..6 verify.
        #pragma unroll 1
        for (uint32_t m_base = 0u; m_base < m_cnt; m_base += 6u) {
            int32_t acc0[6] = {0, 0, 0, 0, 0, 0};
            int32_t acc1[6] = {0, 0, 0, 0, 0, 0};
            uint32_t xrow_off[6] = {0u, 0u, 0u, 0u, 0u, 0u};
            #pragma unroll
            for (uint32_t mi = 0u; mi < 6u; ++mi) {
                const uint32_t m = m_base + mi;
                if (m < m_cnt) {
                    const uint32_t xrow = (((m < 4u) ? xr_lo : xr_hi) >> ((m & 3u) * 8u)) & 0xFFu;
                    xrow_off[mi] = xrow * K;
                }
            }
            uint32_t bp_idx = ~0u, bp_w0 = 0u, bp_w1 = 0u;
            uint32_t tw_cur = (wave < n_k32)
                ? hix2_trellismx::ring3_load_tw_nt(base_trellis + static_cast<uint64_t>(wave * 2u) * wpt, lane, ring_sz, trellis_view, args.use_slc)
                : 0u;
            #pragma unroll 1
            for (uint32_t col32 = wave; col32 < n_k32; col32 += 4u) {
                if ((col32 >> 5) != bp_idx) {
                    bp_idx = col32 >> 5;
                    bp_w0 = hix2_trellismx::csf_load_bp_word(csf0, bp_idx);
                    bp_w1 = hix2_trellismx::csf_load_bp_word(csf1, bp_idx);
                }
                const uint32_t sh0 = hix2_trellismx::csf_block_shift_meta_cached(desc, csf0, row0, col32, bp_w0);
                const uint32_t sh1 = hix2_trellismx::csf_block_shift_meta_cached(desc, csf1, row1, col32, bp_w1);
                #pragma unroll 1
                for (uint32_t sub = 0u; sub < 2u; ++sub) {
                    const uint32_t kt = col32 * 2u + sub;
                    G_CPTR(uint32_t) tile_p = base_trellis + static_cast<uint64_t>(kt) * wpt;
                    uint32_t wins[8];
                    hix2_trellismx::ring3_extract_from_tw_pk(tw_cur, tile_p, r3pk, desc.bits, wins);
                    const uint32_t next_kt = (sub == 0u) ? (kt + 1u) : ((col32 + 4u) * 2u);
                    if (sub == 0u || (col32 + 4u) < n_k32) {
                        tw_cur = hix2_trellismx::ring3_load_tw_nt(base_trellis + static_cast<uint64_t>(next_kt) * wpt, lane, ring_sz, trellis_view, args.use_slc);
                    }
                    const int32_t wpack0 = pack_npk_w4(&wins[0], sh0);
                    const int32_t wpack1 = pack_npk_w4(&wins[4], sh1);
                    const uint32_t kx0 = kt * 16u + 2u * r;
                    const uint32_t kx1 = kx0 + 8u;
                    #pragma unroll
                    for (uint32_t mi = 0u; mi < 6u; ++mi) {
                        if (m_base + mi < m_cnt) {
                            G_CPTR(int8_t) xp = x_i8 + xrow_off[mi];
                            const uint32_t xlo = static_cast<uint32_t>(*reinterpret_cast<G_CPTR(uint16_t)>(xp + kx0));
                            const uint32_t xhi = static_cast<uint32_t>(*reinterpret_cast<G_CPTR(uint16_t)>(xp + kx1));
                            const int32_t xpack = static_cast<int32_t>(xlo | (xhi << 16));
                            acc0[mi] = sdot4_i8(wpack0, xpack, acc0[mi]);
                            acc1[mi] = sdot4_i8(wpack1, xpack, acc1[mi]);
                        }
                    }
                }
            }
            const float rs0 = load_row_scale(row0);
            const float rs1 = load_row_scale(row1);
            #pragma unroll
            for (uint32_t mi = 0u; mi < 6u; ++mi) {
                const uint32_t m = m_base + mi;
                if (m < m_cnt) {
                    int32_t s0 = acc0[mi];
                    s0 += hix2_shfl_xor_i32<1>(s0);
                    s0 += hix2_shfl_xor_i32<2>(s0);
                    int32_t s1 = acc1[mi];
                    s1 += hix2_shfl_xor_i32<1>(s1);
                    s1 += hix2_shfl_xor_i32<2>(s1);
                    if (r == 0u) {
                        const uint32_t xrow = (((m < 4u) ? xr_lo : xr_hi) >> ((m & 3u) * 8u)) & 0xFFu;
                        const float xs = x_sc[xrow];
                        sOut[wave][m][n0] = static_cast<float>(s0) * rs0 * xs;
                        sOut[wave][m][n0 + 8u] = static_cast<float>(s1) * rs1 * xs;
                    }
                }
            }
        }
    }
    __syncthreads();

    G_PTR(uint16_t) out = reinterpret_cast<G_PTR(uint16_t)>(out_base_va);
    const uint32_t total_out = m_cnt * 16u;
    if (tid < total_out) {
        const uint32_t m = tid >> 4;
        const uint32_t row_l = tid & 15u;
        const float sum = sOut[0][m][row_l] + sOut[1][m][row_l] + sOut[2][m][row_l] + sOut[3][m][row_l];
        const uint32_t op_w = (m < 4u) ? op_lo : op_hi;
        const uint32_t opid = (op_w >> ((m & 3u) * 8u)) & 0xFFu;
        out[static_cast<uint64_t>(opid) * args.out_stride + rt * 16u + row_l] = hix2_f2h_bits(sum);
    }
}

// ---------------------------------------------------------------------------
// 5c. Split Pure-K4 Grouped Small-M GEMV (M = 1..8, v_dot2_f32_f16)
// Grid: (ceil(N/16), pairs, 1) single, or (2*ceil(N/16), pairs, 1) dual w1|w3.
// Skips K2/K3 experts immediately; restores tw_cur prefetch for m>1.
// ---------------------------------------------------------------------------
extern "C" __global__ __launch_bounds__(128)
void hix2_ds41_trellismx_gemv_grouped_k4(Hix2Ds41TrellisGemvGroupedArgs args) {
    const uint32_t n_tiles_x = args.out_stride >> 4;
    const bool is_w3 = (n_tiles_x != 0u) && ((args.out_stride & 15u) == 0u) &&
                       (static_cast<uint32_t>(blockIdx.x) >= n_tiles_x) &&
                       (args.lut_e2m1_va != 0ull) && (args.lut_e4m3_va != 0ull);
    const uint32_t rt = is_w3 ? (static_cast<uint32_t>(blockIdx.x) - n_tiles_x) : static_cast<uint32_t>(blockIdx.x);
    const uint64_t descs_va = is_w3 ? args.lut_e2m1_va : args.descs_va;
    const uint64_t out_base_va = is_w3 ? args.lut_e4m3_va : args.out_va;
    const uint32_t g_idx = static_cast<uint32_t>(blockIdx.y);
    const uint32_t n_uniq = hix2_readfirst_u32(*reinterpret_cast<G_CPTR(uint32_t)>(args.num_uniq_va));
    if (g_idx >= n_uniq) return;

    G_CPTR(Hix2MoeUniqueGroup) grp = reinterpret_cast<G_CPTR(Hix2MoeUniqueGroup)>(args.groups_va) + g_idx;
    const uint32_t eid = hix2_readfirst_u32(grp->eid);
    const uint32_t raw_cnt = hix2_readfirst_u32(grp->count);
    if (raw_cnt == 0u || static_cast<int32_t>(eid) < 0) return;
    const uint32_t m_cnt = (raw_cnt <= 8u) ? raw_cnt : 8u;

    const Hix2Ds41TrellisDesc desc = reinterpret_cast<G_CPTR(Hix2Ds41TrellisDesc)>(descs_va)[eid];
    if (desc.rate != HIX2_TRELLIS_RATE_K4) return;
    const uint32_t n_rt = desc.r_total >> 4;
    if (rt >= n_rt) return;

    const uint32_t K = desc.k_cols;
    if ((K & 31u) != 0u) return;
    const uint32_t n_kt = K >> 4;
    const uint32_t n_k32 = K >> 5;

    const uint32_t tid = static_cast<uint32_t>(threadIdx.x);
    const uint32_t wave = tid >> 5;
    const uint32_t lane = tid & 31u;

    const uint32_t xr_lo_raw = hix2_readfirst_u32(*reinterpret_cast<G_CPTR(uint32_t)>(&grp->xrow[0]));
    const uint32_t xr_hi_raw = hix2_readfirst_u32(*reinterpret_cast<G_CPTR(uint32_t)>(&grp->xrow[4]));
    const uint32_t op_lo = hix2_readfirst_u32(*reinterpret_cast<G_CPTR(uint32_t)>(&grp->out_pid[0]));
    const uint32_t op_hi = hix2_readfirst_u32(*reinterpret_cast<G_CPTR(uint32_t)>(&grp->out_pid[4]));
    const uint32_t xr_lo = (args.x_is_pid != 0u) ? op_lo : xr_lo_raw;
    const uint32_t xr_hi = (args.x_is_pid != 0u) ? op_hi : xr_hi_raw;

    const uint32_t r = lane & 3u;
    const uint32_t n0 = 2u * (lane >> 3) + ((lane >> 2) & 1u);
    const uint32_t row0 = rt * 16u + n0;
    const uint32_t row1 = row0 + 8u;

    G_CPTR(int8_t) x_i8 = reinterpret_cast<G_CPTR(int8_t)>(args.x_i8_va);
    G_CPTR(float) x_sc = reinterpret_cast<G_CPTR(float)>(args.x_sc_va);
    G_CPTR(uint8_t) sc_p = reinterpret_cast<G_CPTR(uint8_t)>(desc.scale_meta_va);
    G_CPTR(uint32_t) base_trellis = reinterpret_cast<G_CPTR(uint32_t)>(desc.trellis_va) +
        static_cast<uint64_t>(rt) * n_kt * desc.words_per_tile;
    const uint64_t trellis_bytes = static_cast<uint64_t>(n_rt) * n_kt * desc.words_per_tile * sizeof(uint32_t);
    const auto trellis_view = hix2_kir::kir_make_raw_buffer_view(desc.trellis_va, trellis_bytes, args.use_slc != 0u);
    const uint32_t r3pk = hix2_trellismx::ring3_lane_geom_pk(lane, desc.bits);
    const uint32_t ring_sz = desc.bits << 3;
    const uint32_t wpt = desc.words_per_tile;

    __shared__ float sOut[4][8][16];

    auto pack_x_h2 = [](G_CPTR(int8_t) xp, uint32_t kx0, uint32_t kx1, uint32_t& xh0, uint32_t& xh1) __attribute__((always_inline)) {
        const uint32_t xlo = static_cast<uint32_t>(*reinterpret_cast<G_CPTR(uint16_t)>(xp + kx0));
        const uint32_t xhi = static_cast<uint32_t>(*reinterpret_cast<G_CPTR(uint16_t)>(xp + kx1));
        xh0 = pack_i8_pair_h2(static_cast<int8_t>(xlo & 0xFFu), static_cast<int8_t>(xlo >> 8));
        xh1 = pack_i8_pair_h2(static_cast<int8_t>(xhi & 0xFFu), static_cast<int8_t>(xhi >> 8));
    };

    if (m_cnt == 1u) {
        const uint32_t xrow0 = xr_lo & 0xFFu;
        G_CPTR(int8_t) xp0 = x_i8 + static_cast<uint64_t>(xrow0) * K;
        float f0 = 0.0f;
        float f1 = 0.0f;
        uint32_t tw_cur = (wave < n_k32)
            ? hix2_trellismx::ring3_load_tw_nt(base_trellis + static_cast<uint64_t>(wave * 2u) * wpt, lane, ring_sz, trellis_view, args.use_slc)
            : 0u;
        for (uint32_t col32 = wave; col32 < n_k32; col32 += 4u) {
            const float sc0 = hix2_trellismx::ue8m0_to_f32(sc_p[static_cast<uint64_t>(row0) * n_k32 + col32]);
            const float sc1 = hix2_trellismx::ue8m0_to_f32(sc_p[static_cast<uint64_t>(row1) * n_k32 + col32]);
            float t0 = 0.0f;
            float t1 = 0.0f;
            #pragma unroll
            for (uint32_t sub = 0u; sub < 2u; ++sub) {
                const uint32_t kt = col32 * 2u + sub;
                G_CPTR(uint32_t) tile_p = base_trellis + static_cast<uint64_t>(kt) * wpt;
                uint32_t wins[8];
                hix2_trellismx::ring3_extract_from_tw_pk(tw_cur, tile_p, r3pk, desc.bits, wins);
                const uint32_t next_kt = (sub == 0u) ? (kt + 1u) : ((col32 + 4u) * 2u);
                if (sub == 0u || (col32 + 4u) < n_k32) {
                    tw_cur = hix2_trellismx::ring3_load_tw_nt(base_trellis + static_cast<uint64_t>(next_kt) * wpt, lane, ring_sz, trellis_view, args.use_slc);
                }
                const uint32_t w0_lo = hix2_trellismx::npk_e4m3_h2_bits(wins[0], wins[1]);
                const uint32_t w0_hi = hix2_trellismx::npk_e4m3_h2_bits(wins[2], wins[3]);
                const uint32_t w1_lo = hix2_trellismx::npk_e4m3_h2_bits(wins[4], wins[5]);
                const uint32_t w1_hi = hix2_trellismx::npk_e4m3_h2_bits(wins[6], wins[7]);
                const uint32_t kx0 = kt * 16u + 2u * r;
                uint32_t xh0, xh1;
                pack_x_h2(xp0, kx0, kx0 + 8u, xh0, xh1);
                t0 = hix2_dot2_u32(w0_hi, xh1, hix2_dot2_u32(w0_lo, xh0, t0));
                t1 = hix2_dot2_u32(w1_hi, xh1, hix2_dot2_u32(w1_lo, xh0, t1));
            }
            f0 = fmaf(t0, sc0, f0);
            f1 = fmaf(t1, sc1, f1);
        }
        f0 += hix2_shfl_xor_f32<1>(f0);
        f0 += hix2_shfl_xor_f32<2>(f0);
        f1 += hix2_shfl_xor_f32<1>(f1);
        f1 += hix2_shfl_xor_f32<2>(f1);
        if (r == 0u) {
            const float xs = x_sc[xrow0];
            sOut[wave][0][n0] = f0 * xs;
            sOut[wave][0][n0 + 8u] = f1 * xs;
        }
    } else {
        // Pure-K4 split restores tw_cur prefetch for m=2..6 verify while staying <= 96 VGPRs.
        #pragma unroll 1
        for (uint32_t m_base = 0u; m_base < m_cnt; m_base += 6u) {
            float facc0[6] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
            float facc1[6] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
            uint32_t xrow_off[6] = {0u, 0u, 0u, 0u, 0u, 0u};
            #pragma unroll
            for (uint32_t mi = 0u; mi < 6u; ++mi) {
                const uint32_t m = m_base + mi;
                if (m < m_cnt) {
                    const uint32_t xrow = (((m < 4u) ? xr_lo : xr_hi) >> ((m & 3u) * 8u)) & 0xFFu;
                    xrow_off[mi] = xrow * K;
                }
            }
            uint32_t tw_cur = (wave < n_k32)
                ? hix2_trellismx::ring3_load_tw_nt(base_trellis + static_cast<uint64_t>(wave * 2u) * wpt, lane, ring_sz, trellis_view, args.use_slc)
                : 0u;
            #pragma unroll 1
            for (uint32_t col32 = wave; col32 < n_k32; col32 += 4u) {
                const float sc0 = hix2_trellismx::ue8m0_to_f32(sc_p[static_cast<uint64_t>(row0) * n_k32 + col32]);
                const float sc1 = hix2_trellismx::ue8m0_to_f32(sc_p[static_cast<uint64_t>(row1) * n_k32 + col32]);
                float t0[6] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
                float t1[6] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
                // Accumulate across both sub=0,1 tiles sharing the same col32 UE8M0 scale,
                // then apply sc0/sc1 once per col32 (cuts 24 VALU ops/col32 on m=5 DSpark verify).
                #pragma unroll 1
                for (uint32_t sub = 0u; sub < 2u; ++sub) {
                    const uint32_t kt = col32 * 2u + sub;
                    G_CPTR(uint32_t) tile_p = base_trellis + static_cast<uint64_t>(kt) * wpt;
                    uint32_t wins[8];
                    hix2_trellismx::ring3_extract_from_tw_pk(tw_cur, tile_p, r3pk, desc.bits, wins);
                    const uint32_t next_kt = (sub == 0u) ? (kt + 1u) : ((col32 + 4u) * 2u);
                    if (sub == 0u || (col32 + 4u) < n_k32) {
                        tw_cur = hix2_trellismx::ring3_load_tw_nt(base_trellis + static_cast<uint64_t>(next_kt) * wpt, lane, ring_sz, trellis_view, args.use_slc);
                    }
                    const uint32_t w0_lo = hix2_trellismx::npk_e4m3_h2_bits(wins[0], wins[1]);
                    const uint32_t w0_hi = hix2_trellismx::npk_e4m3_h2_bits(wins[2], wins[3]);
                    const uint32_t w1_lo = hix2_trellismx::npk_e4m3_h2_bits(wins[4], wins[5]);
                    const uint32_t w1_hi = hix2_trellismx::npk_e4m3_h2_bits(wins[6], wins[7]);
                    const uint32_t kx0 = kt * 16u + 2u * r;
                    #pragma unroll
                    for (uint32_t mi = 0u; mi < 6u; ++mi) {
                        if (m_base + mi < m_cnt) {
                            G_CPTR(int8_t) xp = x_i8 + xrow_off[mi];
                            uint32_t xh0, xh1;
                            pack_x_h2(xp, kx0, kx0 + 8u, xh0, xh1);
                            t0[mi] = hix2_dot2_u32(w0_hi, xh1, hix2_dot2_u32(w0_lo, xh0, t0[mi]));
                            t1[mi] = hix2_dot2_u32(w1_hi, xh1, hix2_dot2_u32(w1_lo, xh0, t1[mi]));
                        }
                    }
                }
                #pragma unroll
                for (uint32_t mi = 0u; mi < 6u; ++mi) {
                    if (m_base + mi < m_cnt) {
                        facc0[mi] = fmaf(t0[mi], sc0, facc0[mi]);
                        facc1[mi] = fmaf(t1[mi], sc1, facc1[mi]);
                    }
                }
            }
            #pragma unroll
            for (uint32_t mi = 0u; mi < 6u; ++mi) {
                const uint32_t m = m_base + mi;
                if (m < m_cnt) {
                    float v0 = facc0[mi];
                    v0 += hix2_shfl_xor_f32<1>(v0);
                    v0 += hix2_shfl_xor_f32<2>(v0);
                    float v1 = facc1[mi];
                    v1 += hix2_shfl_xor_f32<1>(v1);
                    v1 += hix2_shfl_xor_f32<2>(v1);
                    if (r == 0u) {
                        const uint32_t xrow = (((m < 4u) ? xr_lo : xr_hi) >> ((m & 3u) * 8u)) & 0xFFu;
                        const float xs = x_sc[xrow];
                        sOut[wave][m][n0] = v0 * xs;
                        sOut[wave][m][n0 + 8u] = v1 * xs;
                    }
                }
            }
        }
    }
    __syncthreads();

    G_PTR(uint16_t) out = reinterpret_cast<G_PTR(uint16_t)>(out_base_va);
    const uint32_t total_out = m_cnt * 16u;
    if (tid < total_out) {
        const uint32_t m = tid >> 4;
        const uint32_t row_l = tid & 15u;
        const float sum = sOut[0][m][row_l] + sOut[1][m][row_l] + sOut[2][m][row_l] + sOut[3][m][row_l];
        const uint32_t op_w = (m < 4u) ? op_lo : op_hi;
        const uint32_t opid = (op_w >> ((m & 3u) * 8u)) & 0xFFu;
        out[static_cast<uint64_t>(opid) * args.out_stride + rt * 16u + row_l] = hix2_f2h_bits(sum);
    }
}

// ---------------------------------------------------------------------------
// 6. CTA-Sorted TrellisMX MoE Prefill GEMM (BM=64, BN=64, BK=32, 0B extra scratch, AQL-graph safe)
// Grid: (ceil(N / 64), max_ctas, 1) single, or (2*ceil(N / 64), max_ctas, 1) dual w1|w3
// (dual mode reuses dead lut_e2m1_va=w3_descs_va, lut_e4m3_va=out3_va; zero ABI change).
extern "C" __global__ __launch_bounds__(256)
void hix2_ds41_trellismx_moe_gemm(Hix2Ds41TrellisMoeGemmArgs args) {
    const uint32_t n_tiles_x = (args.out_stride + 63u) >> 6;
    const bool is_w3 = (n_tiles_x != 0u) &&
                       (static_cast<uint32_t>(blockIdx.x) >= n_tiles_x) &&
                       (args.lut_e2m1_va != 0ull) && (args.lut_e4m3_va != 0ull);
    const uint32_t n_base = (is_w3 ? (static_cast<uint32_t>(blockIdx.x) - n_tiles_x) : static_cast<uint32_t>(blockIdx.x)) * 64u;
    const uint64_t descs_va = is_w3 ? args.lut_e2m1_va : args.descs_va;
    const uint64_t out_base_va = is_w3 ? args.lut_e4m3_va : args.out_va;
    const uint32_t cta_idx = static_cast<uint32_t>(blockIdx.y);
    const uint32_t n_ctas = hix2_readfirst_u32(*reinterpret_cast<G_CPTR(uint32_t)>(args.num_ctas_va));
    if (cta_idx >= n_ctas) return;

    const Hix2MoeCtaInfo ci = reinterpret_cast<G_CPTR(Hix2MoeCtaInfo)>(args.cta_info_va)[cta_idx];
    if (ci.eid < 0 || ci.count <= 0) return;
    const uint32_t eid = static_cast<uint32_t>(ci.eid) % args.expert_mod;
    const uint32_t p_start = static_cast<uint32_t>(ci.start);
    const uint32_t m_cnt = (static_cast<uint32_t>(ci.count) <= 64u) ? static_cast<uint32_t>(ci.count) : 64u;

    const Hix2Ds41TrellisDesc desc = reinterpret_cast<G_CPTR(Hix2Ds41TrellisDesc)>(descs_va)[eid];
    if (n_base >= desc.r_total) return;

    const uint32_t tid = static_cast<uint32_t>(threadIdx.x);
    const uint32_t wave = tid >> 5;
    const uint32_t rt_l = wave & 3u;
    const uint32_t sub_l = wave >> 2;
    const uint32_t lane = tid & 31u;
    const uint32_t K = desc.k_cols;
    if ((K & 31u) != 0u) return;
    const uint32_t n_kt = K >> 4;
    const uint32_t n_k32 = K >> 5;
    const uint32_t rt = (n_base >> 4) + rt_l;
    const bool valid_rt = (rt * 16u < desc.r_total);
    const uint64_t trellis_bytes = static_cast<uint64_t>((desc.r_total + 15u) >> 4) * n_kt * desc.words_per_tile * sizeof(uint32_t);
    const auto trellis_view = hix2_kir::kir_make_raw_buffer_view(desc.trellis_va, trellis_bytes, args.use_slc != 0u);

    G_CPTR(int32_t) sorted_ids = reinterpret_cast<G_CPTR(int32_t)>(args.sorted_ids_va);
    G_CPTR(int8_t) x_i8 = reinterpret_cast<G_CPTR(int8_t)>(args.x_i8_va);
    G_CPTR(float) x_sc = reinterpret_cast<G_CPTR(float)>(args.x_sc_va);
    G_PTR(uint16_t) out = reinterpret_cast<G_PTR(uint16_t)>(out_base_va);

    __shared__ uint32_t sPids[64];
    __shared__ uint32_t sXrow[64];
    __shared__ float sXsc[64];
    alignas(16) __shared__ union {
        uint32_t i8[64][8];
        uint32_t h2[64][16];
    } sX;
    alignas(16) __shared__ union {
        uint32_t i8[4][16][8];
        uint32_t h2[4][16][16];
    } sW;

    if (tid < m_cnt) {
        const uint32_t pid = static_cast<uint32_t>(sorted_ids[p_start + tid]);
        sPids[tid] = pid;
        const uint32_t xrow = (args.x_src_div == 1u) ? pid : (pid / args.x_src_div);
        sXrow[tid] = xrow;
        sXsc[tid] = x_sc[xrow];
    }
    __syncthreads();

    const uint32_t r = lane & 3u;
    const uint32_t n0 = 2u * (lane >> 3) + ((lane >> 2) & 1u);
    const uint32_t row0 = rt * 16u + n0;
    const uint32_t row1 = row0 + 8u;

    // 8 waves cover 4 rt tiles x 2 M-halves (0..31 and 32..63); each lane computes 1 N-row x 16 M-tokens.
    const uint32_t nl = lane & 15u;
    const uint32_t m_half = sub_l * 32u + (lane >> 4) * 16u;
    const bool active_m = valid_rt && (m_half < m_cnt);
    const uint32_t lm = tid >> 2;
    const uint32_t lw2 = tid & 3u;
    const uint32_t r3pk = hix2_trellismx::ring3_lane_geom_pk(lane, desc.bits);
    const uint32_t ring_sz = desc.bits << 3;
    const uint32_t wpt = desc.words_per_tile;

    if (desc.rate != HIX2_TRELLIS_RATE_K4) {
        const auto csf0 = valid_rt ? hix2_trellismx::csf_load_row_meta(desc, row0) : hix2_trellismx::CsfRowMeta{};
        const auto csf1 = valid_rt ? hix2_trellismx::csf_load_row_meta(desc, row1) : hix2_trellismx::CsfRowMeta{};
        G_CPTR(uint32_t) base_trellis = reinterpret_cast<G_CPTR(uint32_t)>(desc.trellis_va) +
            static_cast<uint64_t>(rt) * n_kt * wpt;
        int32_t acc[16] = {0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0};
        uint32_t bp_w0 = 0u, bp_w1 = 0u;
        uint32_t tw_cur = valid_rt
            ? hix2_trellismx::ring3_load_tw_nt(base_trellis + static_cast<uint64_t>(sub_l) * wpt, lane, ring_sz, trellis_view, args.use_slc)
            : 0u;

        // BK = 32 with tw_cur prefetch + wave-uniform bp_word refresh inside compact CsfRowMeta (<=96 VGPRs).
        #pragma unroll 1
        for (uint32_t col32 = 0u; col32 < n_k32; ++col32) {
            if (lm < m_cnt) {
                const uint2 xv = *reinterpret_cast<G_CPTR(uint2)>(x_i8 + static_cast<uint64_t>(sXrow[lm]) * K + col32 * 32u + lw2 * 8u);
                sX.i8[lm][lw2 * 2u + 0u] = xv.x;
                sX.i8[lm][lw2 * 2u + 1u] = xv.y;
            }

            if (valid_rt) {
                if ((col32 & 31u) == 0u) {
                    bp_w0 = hix2_trellismx::csf_load_bp_word(csf0, col32 >> 5);
                    bp_w1 = hix2_trellismx::csf_load_bp_word(csf1, col32 >> 5);
                }
                const uint32_t sh0 = hix2_trellismx::csf_block_shift_meta_cached(desc, csf0, row0, col32, bp_w0);
                const uint32_t sh1 = hix2_trellismx::csf_block_shift_meta_cached(desc, csf1, row1, col32, bp_w1);
                uint32_t wins[8];
                hix2_trellismx::ring3_extract_from_tw_pk(
                    tw_cur,
                    base_trellis + static_cast<uint64_t>(col32 * 2u + sub_l) * wpt,
                    r3pk, desc.bits, wins);
                if (col32 + 1u < n_k32) {
                    tw_cur = hix2_trellismx::ring3_load_tw_nt(
                        base_trellis + static_cast<uint64_t>((col32 + 1u) * 2u + sub_l) * wpt,
                        lane, ring_sz, trellis_view, args.use_slc);
                }
                uint16_t* dst0 = reinterpret_cast<uint16_t*>(&sW.i8[rt_l][n0][sub_l * 4u]);
                uint16_t* dst1 = reinterpret_cast<uint16_t*>(&sW.i8[rt_l][n0 + 8u][sub_l * 4u]);
                dst0[r] = static_cast<uint16_t>(
                    static_cast<uint32_t>(static_cast<uint8_t>(hix2_trellismx::npk_e2m1_x2(wins[0]) << sh0)) |
                    (static_cast<uint32_t>(static_cast<uint8_t>(hix2_trellismx::npk_e2m1_x2(wins[1]) << sh0)) << 8));
                dst0[4u + r] = static_cast<uint16_t>(
                    static_cast<uint32_t>(static_cast<uint8_t>(hix2_trellismx::npk_e2m1_x2(wins[2]) << sh0)) |
                    (static_cast<uint32_t>(static_cast<uint8_t>(hix2_trellismx::npk_e2m1_x2(wins[3]) << sh0)) << 8));
                dst1[r] = static_cast<uint16_t>(
                    static_cast<uint32_t>(static_cast<uint8_t>(hix2_trellismx::npk_e2m1_x2(wins[4]) << sh1)) |
                    (static_cast<uint32_t>(static_cast<uint8_t>(hix2_trellismx::npk_e2m1_x2(wins[5]) << sh1)) << 8));
                dst1[4u + r] = static_cast<uint16_t>(
                    static_cast<uint32_t>(static_cast<uint8_t>(hix2_trellismx::npk_e2m1_x2(wins[6]) << sh1)) |
                    (static_cast<uint32_t>(static_cast<uint8_t>(hix2_trellismx::npk_e2m1_x2(wins[7]) << sh1)) << 8));
            }
            __syncthreads();

            if (active_m) {
                #pragma unroll
                for (uint32_t sub = 0u; sub < 2u; ++sub) {
                    const uint32_t sw_off = sub * 4u;
                    const uint4 wv = *reinterpret_cast<const uint4*>(&sW.i8[rt_l][nl][sw_off]);
                    #pragma unroll
                    for (uint32_t mi = 0u; mi < 16u; ++mi) {
                        const uint32_t m_g = m_half + mi;
                        if (m_g < m_cnt) {
                            const uint4 xv = *reinterpret_cast<const uint4*>(&sX.i8[m_g][sw_off]);
                            int32_t a = acc[mi];
                            a = sdot4_i8(static_cast<int32_t>(wv.x), static_cast<int32_t>(xv.x), a);
                            a = sdot4_i8(static_cast<int32_t>(wv.y), static_cast<int32_t>(xv.y), a);
                            a = sdot4_i8(static_cast<int32_t>(wv.z), static_cast<int32_t>(xv.z), a);
                            a = sdot4_i8(static_cast<int32_t>(wv.w), static_cast<int32_t>(xv.w), a);
                            acc[mi] = a;
                        }
                    }
                }
            }
            __syncthreads();
        }

        if (active_m) {
            const uint32_t out_row = rt * 16u + nl;
            G_CPTR(uint8_t) bases = reinterpret_cast<G_CPTR(uint8_t)>(desc.scale_base_va);
            const uint32_t b = static_cast<uint32_t>(bases[out_row]);
            const float rs = (b == 0u) ? 0.0f : ((b == 1u) ? (0.5f * __builtin_bit_cast(float, 1u << 23)) : __builtin_bit_cast(float, (b - 1u) << 23));
            #pragma unroll
            for (uint32_t mi = 0u; mi < 16u; ++mi) {
                const uint32_t m_g = m_half + mi;
                if (m_g < m_cnt) {
                    const float val = static_cast<float>(acc[mi]) * rs * sXsc[m_g];
                    out[static_cast<uint64_t>(sPids[m_g]) * args.out_stride + out_row] = hix2_f2h_bits(val);
                }
            }
        }
    } else {
        // K4 BK = 32 using exact v2h E4M3 + lossless int8->f16 sX + v_dot2_f32_f16 (FP32 accum).
        G_CPTR(uint8_t) sc_p = reinterpret_cast<G_CPTR(uint8_t)>(desc.scale_meta_va);
        G_CPTR(uint32_t) base_trellis = reinterpret_cast<G_CPTR(uint32_t)>(desc.trellis_va) +
            static_cast<uint64_t>(rt) * n_kt * wpt;
        const uint32_t out_row = rt * 16u + nl;
        float facc[16] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f,
                          0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
        uint32_t tw_cur = valid_rt
            ? hix2_trellismx::ring3_load_tw_nt(base_trellis + static_cast<uint64_t>(sub_l) * wpt, lane, ring_sz, trellis_view, args.use_slc)
            : 0u;

        #pragma unroll 1
        for (uint32_t col32 = 0u; col32 < n_k32; ++col32) {
            if (lm < m_cnt) {
                const uint2 xv = *reinterpret_cast<G_CPTR(uint2)>(x_i8 + static_cast<uint64_t>(sXrow[lm]) * K + col32 * 32u + lw2 * 8u);
                const uint32_t ho = lw2 * 4u;
                sX.h2[lm][ho + 0u] = pack_i8_pair_h2(static_cast<int8_t>(xv.x & 0xFFu), static_cast<int8_t>((xv.x >> 8) & 0xFFu));
                sX.h2[lm][ho + 1u] = pack_i8_pair_h2(static_cast<int8_t>((xv.x >> 16) & 0xFFu), static_cast<int8_t>((xv.x >> 24) & 0xFFu));
                sX.h2[lm][ho + 2u] = pack_i8_pair_h2(static_cast<int8_t>(xv.y & 0xFFu), static_cast<int8_t>((xv.y >> 8) & 0xFFu));
                sX.h2[lm][ho + 3u] = pack_i8_pair_h2(static_cast<int8_t>((xv.y >> 16) & 0xFFu), static_cast<int8_t>((xv.y >> 24) & 0xFFu));
            }

            if (valid_rt) {
                uint32_t wins[8];
                hix2_trellismx::ring3_extract_from_tw_pk(
                    tw_cur,
                    base_trellis + static_cast<uint64_t>(col32 * 2u + sub_l) * wpt,
                    r3pk, desc.bits, wins);
                if (col32 + 1u < n_k32) {
                    tw_cur = hix2_trellismx::ring3_load_tw_nt(
                        base_trellis + static_cast<uint64_t>((col32 + 1u) * 2u + sub_l) * wpt,
                        lane, ring_sz, trellis_view, args.use_slc);
                }
                const uint32_t wo = sub_l * 8u;
                sW.h2[rt_l][n0][wo + r] = hix2_trellismx::npk_e4m3_h2_bits(wins[0], wins[1]);
                sW.h2[rt_l][n0][wo + 4u + r] = hix2_trellismx::npk_e4m3_h2_bits(wins[2], wins[3]);
                sW.h2[rt_l][n0 + 8u][wo + r] = hix2_trellismx::npk_e4m3_h2_bits(wins[4], wins[5]);
                sW.h2[rt_l][n0 + 8u][wo + 4u + r] = hix2_trellismx::npk_e4m3_h2_bits(wins[6], wins[7]);
            }
            __syncthreads();

            if (active_m) {
                const float row_sc = hix2_trellismx::ue8m0_to_f32(sc_p[static_cast<uint64_t>(out_row) * n_k32 + col32]);
                #pragma unroll 1
                for (uint32_t sub = 0u; sub < 2u; ++sub) {
                    #pragma unroll
                    for (uint32_t k4h = 0u; k4h < 2u; ++k4h) {
                        const uint32_t wo = sub * 8u + k4h * 4u;
                        const uint4 wh = *reinterpret_cast<const uint4*>(&sW.h2[rt_l][nl][wo]);
                        #pragma unroll
                        for (uint32_t mi = 0u; mi < 16u; ++mi) {
                            const uint32_t m_g = m_half + mi;
                            if (m_g < m_cnt) {
                                const uint4 xv = *reinterpret_cast<const uint4*>(&sX.h2[m_g][wo]);
                                float td = hix2_dot2_u32(wh.x, xv.x, 0.0f);
                                td = hix2_dot2_u32(wh.y, xv.y, td);
                                td = hix2_dot2_u32(wh.z, xv.z, td);
                                td = hix2_dot2_u32(wh.w, xv.w, td);
                                facc[mi] = fmaf(td, row_sc, facc[mi]);
                            }
                        }
                    }
                }
            }
            __syncthreads();
        }

        if (active_m) {
            #pragma unroll
            for (uint32_t mi = 0u; mi < 16u; ++mi) {
                const uint32_t m_g = m_half + mi;
                if (m_g < m_cnt) {
                    out[static_cast<uint64_t>(sPids[m_g]) * args.out_stride + out_row] = hix2_f2h_bits(facc[mi] * sXsc[m_g]);
                }
            }
        }
    }
}

// ---------------------------------------------------------------------------
// 6b. Split Pure-sdot4 K2/K3 MoE Prefill GEMM (BM=64, BN=128, BK=32, double-buffered LDS)
// Grid: (ceil(N / 128), max_ctas, 1) single, or (2*ceil(N / 128), max_ctas, 1) dual w1|w3.
// Skips K4 experts immediately; halves sX global/LDS reads, halves barriers (1/col32),
// and overlaps HBM slc tw0/tw1 + xv_nxt loads with 128 sdot4 ops.
// ---------------------------------------------------------------------------
#if defined(HIX2_RDNA3)
extern "C" __global__ __launch_bounds__(256)
#else
extern "C" __global__ __launch_bounds__(256) __attribute__((amdgpu_waves_per_eu(8, 16)))
#endif
void hix2_ds41_trellismx_moe_gemm_i8(Hix2Ds41TrellisMoeGemmArgs args) {
    const uint32_t n_tiles_x = (args.out_stride + 127u) >> 7;
    const bool is_w3 = (n_tiles_x != 0u) &&
                       (static_cast<uint32_t>(blockIdx.x) >= n_tiles_x) &&
                       (args.lut_e2m1_va != 0ull) && (args.lut_e4m3_va != 0ull);
    const uint32_t n_base = (is_w3 ? (static_cast<uint32_t>(blockIdx.x) - n_tiles_x) : static_cast<uint32_t>(blockIdx.x)) * 128u;
    const uint64_t descs_va = is_w3 ? args.lut_e2m1_va : args.descs_va;
    const uint64_t out_base_va = is_w3 ? args.lut_e4m3_va : args.out_va;
    const uint32_t cta_idx = static_cast<uint32_t>(blockIdx.y);
    const uint32_t n_ctas = hix2_readfirst_u32(*reinterpret_cast<G_CPTR(uint32_t)>(args.num_ctas_va));
    if (cta_idx >= n_ctas) return;

    const Hix2MoeCtaInfo ci = reinterpret_cast<G_CPTR(Hix2MoeCtaInfo)>(args.cta_info_va)[cta_idx];
    if (ci.eid < 0 || ci.count <= 0) return;
    const uint32_t eid = static_cast<uint32_t>(ci.eid) % args.expert_mod;
    const uint32_t p_start = static_cast<uint32_t>(ci.start);
    const uint32_t m_cnt = (static_cast<uint32_t>(ci.count) <= 64u) ? static_cast<uint32_t>(ci.count) : 64u;

    const Hix2Ds41TrellisDesc desc = reinterpret_cast<G_CPTR(Hix2Ds41TrellisDesc)>(descs_va)[eid];
    if (desc.rate == HIX2_TRELLIS_RATE_K4 || n_base >= desc.r_total) return;

    const uint32_t K = desc.k_cols;
    if ((K & 31u) != 0u) return;
    const uint32_t n_kt = K >> 4;
    const uint32_t n_k32 = K >> 5;
    if (n_k32 == 0u) return;

    const uint32_t tid = static_cast<uint32_t>(threadIdx.x);
    const uint32_t wave = tid >> 5;
    const uint32_t lane = tid & 31u;
    const uint32_t rt_load = (n_base >> 4) + wave;
    const bool valid_rt_load = (rt_load * 16u < desc.r_total);
    const uint64_t trellis_bytes = static_cast<uint64_t>((desc.r_total + 15u) >> 4) * n_kt * desc.words_per_tile * sizeof(uint32_t);
    const auto trellis_view = hix2_kir::kir_make_raw_buffer_view(desc.trellis_va, trellis_bytes, args.use_slc != 0u);

    G_CPTR(int32_t) sorted_ids = reinterpret_cast<G_CPTR(int32_t)>(args.sorted_ids_va);
    G_CPTR(int8_t) x_i8 = reinterpret_cast<G_CPTR(int8_t)>(args.x_i8_va);
    G_CPTR(float) x_sc = reinterpret_cast<G_CPTR(float)>(args.x_sc_va);
    G_PTR(uint16_t) out = reinterpret_cast<G_PTR(uint16_t)>(out_base_va);

    __shared__ uint32_t sPids[64];
    __shared__ uint32_t sXrow[64];
    __shared__ float sXsc[64];
    alignas(16) __shared__ uint32_t sX[2][64][8];
    alignas(16) __shared__ uint32_t sW[2][8][16][8];

    if (tid < m_cnt) {
        const uint32_t pid = static_cast<uint32_t>(sorted_ids[p_start + tid]);
        sPids[tid] = pid;
        const uint32_t xrow = (args.x_src_div == 1u) ? pid : (pid / args.x_src_div);
        sXrow[tid] = xrow;
        sXsc[tid] = x_sc[xrow];
    }
    __syncthreads();

    const uint32_t r = lane & 3u;
    const uint32_t n0 = 2u * (lane >> 3) + ((lane >> 2) & 1u);
    const uint32_t row0_l = rt_load * 16u + n0;
    const auto csf0 = valid_rt_load ? hix2_trellismx::csf_load_row_meta(desc, row0_l) : hix2_trellismx::CsfRowMeta{};
    const auto csf1 = valid_rt_load ? hix2_trellismx::csf_load_row_meta(desc, row0_l + 8u) : hix2_trellismx::CsfRowMeta{};

    const uint32_t r3pk = hix2_trellismx::ring3_lane_geom_pk(lane, desc.bits);
    const uint32_t ring_sz = desc.bits << 3;
    const uint32_t wpt = desc.words_per_tile;
    G_CPTR(uint32_t) base_trellis = reinterpret_cast<G_CPTR(uint32_t)>(desc.trellis_va) +
        static_cast<uint64_t>(rt_load) * n_kt * wpt;

    const uint32_t lm = tid >> 2;
    const uint32_t lw2 = tid & 3u;
    const uint32_t rt_l = wave & 3u;
    const uint32_t sub_l = wave >> 2;
    const uint32_t nl = lane & 15u;
    const uint32_t m_half = sub_l * 32u + (lane >> 4) * 16u;
    const bool active_m0 = ((n_base + rt_l * 16u) < desc.r_total) && (m_half < m_cnt);
    const bool active_m1 = ((n_base + (rt_l + 4u) * 16u) < desc.r_total) && (m_half < m_cnt);

    uint32_t bp_w0 = 0u, bp_w1 = 0u;

    auto decode_pair_to_lds = [&](uint32_t buf, uint32_t col32_v, uint32_t tw0, uint32_t tw1) __attribute__((always_inline)) {
        const uint32_t row1_l = row0_l + 8u;
        if ((col32_v & 31u) == 0u) {
            bp_w0 = hix2_trellismx::csf_load_bp_word(csf0, col32_v >> 5);
            bp_w1 = hix2_trellismx::csf_load_bp_word(csf1, col32_v >> 5);
        }
        const uint32_t sh0 = hix2_trellismx::csf_block_shift_meta_cached(desc, csf0, row0_l, col32_v, bp_w0);
        const uint32_t sh1 = hix2_trellismx::csf_block_shift_meta_cached(desc, csf1, row1_l, col32_v, bp_w1);
        #pragma unroll 1
        for (uint32_t sub = 0u; sub < 2u; ++sub) {
            const uint32_t tw = (sub == 0u) ? tw0 : tw1;
            uint32_t wins[8];
            hix2_trellismx::ring3_extract_from_tw_pk(
                tw,
                base_trellis + static_cast<uint64_t>(col32_v * 2u + sub) * wpt,
                r3pk, desc.bits, wins);
            uint16_t* dst0 = reinterpret_cast<uint16_t*>(&sW[buf][wave][n0][sub * 4u]);
            dst0[r] = static_cast<uint16_t>(
                static_cast<uint32_t>(static_cast<uint8_t>(hix2_trellismx::npk_e2m1_x2(wins[0]) << sh0)) |
                (static_cast<uint32_t>(static_cast<uint8_t>(hix2_trellismx::npk_e2m1_x2(wins[1]) << sh0)) << 8));
            dst0[4u + r] = static_cast<uint16_t>(
                static_cast<uint32_t>(static_cast<uint8_t>(hix2_trellismx::npk_e2m1_x2(wins[2]) << sh0)) |
                (static_cast<uint32_t>(static_cast<uint8_t>(hix2_trellismx::npk_e2m1_x2(wins[3]) << sh0)) << 8));
            uint16_t* dst1 = reinterpret_cast<uint16_t*>(&sW[buf][wave][n0 + 8u][sub * 4u]);
            dst1[r] = static_cast<uint16_t>(
                static_cast<uint32_t>(static_cast<uint8_t>(hix2_trellismx::npk_e2m1_x2(wins[4]) << sh1)) |
                (static_cast<uint32_t>(static_cast<uint8_t>(hix2_trellismx::npk_e2m1_x2(wins[5]) << sh1)) << 8));
            dst1[4u + r] = static_cast<uint16_t>(
                static_cast<uint32_t>(static_cast<uint8_t>(hix2_trellismx::npk_e2m1_x2(wins[6]) << sh1)) |
                (static_cast<uint32_t>(static_cast<uint8_t>(hix2_trellismx::npk_e2m1_x2(wins[7]) << sh1)) << 8));
        }
    };

    // Prologue: col32 = 0 -> buf 0.
    {
        uint2 xv0{0u, 0u};
        if (lm < m_cnt) xv0 = *reinterpret_cast<G_CPTR(uint2)>(x_i8 + static_cast<uint64_t>(sXrow[lm]) * K + lw2 * 8u);
        uint32_t tw0 = 0u, tw1 = 0u;
        if (valid_rt_load) {
            tw0 = hix2_trellismx::ring3_load_tw_nt(base_trellis, lane, ring_sz, trellis_view, args.use_slc);
            tw1 = hix2_trellismx::ring3_load_tw_nt(base_trellis + static_cast<uint64_t>(wpt), lane, ring_sz, trellis_view, args.use_slc);
        }
        if (lm < m_cnt) {
            sX[0][lm][lw2 * 2u + 0u] = xv0.x;
            sX[0][lm][lw2 * 2u + 1u] = xv0.y;
        }
        if (valid_rt_load) decode_pair_to_lds(0u, 0u, tw0, tw1);
    }
    __syncthreads();

    int32_t acc0[16] = {0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0};
    int32_t acc1[16] = {0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0};

    #pragma unroll 1
    for (uint32_t col32 = 0u; col32 < n_k32; ++col32) {
        const uint32_t cur = col32 & 1u;
        const uint32_t nxt = cur ^ 1u;
        const bool has_nxt = (col32 + 1u < n_k32);

        uint32_t tw0_nxt = 0u, tw1_nxt = 0u;
        if (has_nxt && valid_rt_load) {
            const uint32_t c_nxt = col32 + 1u;
            G_CPTR(uint32_t) tp_nxt = base_trellis + static_cast<uint64_t>(c_nxt * 2u) * wpt;
            tw0_nxt = hix2_trellismx::ring3_load_tw_nt(tp_nxt, lane, ring_sz, trellis_view, args.use_slc);
            tw1_nxt = hix2_trellismx::ring3_load_tw_nt(tp_nxt + static_cast<uint64_t>(wpt), lane, ring_sz, trellis_view, args.use_slc);
        }

        if (active_m0 || active_m1) {
            #pragma unroll 1
            for (uint32_t sub = 0u; sub < 2u; ++sub) {
                const uint32_t sw_off = sub * 4u;
                if (active_m0) {
                    const uint4 wv0 = *reinterpret_cast<const uint4*>(&sW[cur][rt_l][nl][sw_off]);
                    #pragma unroll
                    for (uint32_t mi = 0u; mi < 16u; ++mi) {
                        const uint32_t m_g = m_half + mi;
                        if (m_g < m_cnt) {
                            const uint4 xv = *reinterpret_cast<const uint4*>(&sX[cur][m_g][sw_off]);
                            int32_t a0 = acc0[mi];
                            a0 = sdot4_i8(static_cast<int32_t>(wv0.x), static_cast<int32_t>(xv.x), a0);
                            a0 = sdot4_i8(static_cast<int32_t>(wv0.y), static_cast<int32_t>(xv.y), a0);
                            a0 = sdot4_i8(static_cast<int32_t>(wv0.z), static_cast<int32_t>(xv.z), a0);
                            a0 = sdot4_i8(static_cast<int32_t>(wv0.w), static_cast<int32_t>(xv.w), a0);
                            acc0[mi] = a0;
                        }
                    }
                }
                if (active_m1) {
                    const uint4 wv1 = *reinterpret_cast<const uint4*>(&sW[cur][rt_l + 4u][nl][sw_off]);
                    #pragma unroll
                    for (uint32_t mi = 0u; mi < 16u; ++mi) {
                        const uint32_t m_g = m_half + mi;
                        if (m_g < m_cnt) {
                            const uint4 xv = *reinterpret_cast<const uint4*>(&sX[cur][m_g][sw_off]);
                            int32_t a1 = acc1[mi];
                            a1 = sdot4_i8(static_cast<int32_t>(wv1.x), static_cast<int32_t>(xv.x), a1);
                            a1 = sdot4_i8(static_cast<int32_t>(wv1.y), static_cast<int32_t>(xv.y), a1);
                            a1 = sdot4_i8(static_cast<int32_t>(wv1.z), static_cast<int32_t>(xv.z), a1);
                            a1 = sdot4_i8(static_cast<int32_t>(wv1.w), static_cast<int32_t>(xv.w), a1);
                            acc1[mi] = a1;
                        }
                    }
                }
            }
        }

        if (has_nxt) {
            if (lm < m_cnt) {
                const uint2 xv_nxt = *reinterpret_cast<G_CPTR(uint2)>(x_i8 + static_cast<uint64_t>(sXrow[lm]) * K + (col32 + 1u) * 32u + lw2 * 8u);
                sX[nxt][lm][lw2 * 2u + 0u] = xv_nxt.x;
                sX[nxt][lm][lw2 * 2u + 1u] = xv_nxt.y;
            }
            if (valid_rt_load) decode_pair_to_lds(nxt, col32 + 1u, tw0_nxt, tw1_nxt);
            __syncthreads();
        }
    }

    G_CPTR(uint8_t) bases = reinterpret_cast<G_CPTR(uint8_t)>(desc.scale_base_va);
    auto emit_row = [&](uint32_t out_row, const int32_t acc[16]) __attribute__((always_inline)) {
        const uint32_t b = static_cast<uint32_t>(bases[out_row]);
        const float rs = (b == 0u) ? 0.0f : ((b == 1u) ? (0.5f * __builtin_bit_cast(float, 1u << 23)) : __builtin_bit_cast(float, (b - 1u) << 23));
        #pragma unroll
        for (uint32_t mi = 0u; mi < 16u; ++mi) {
            const uint32_t m_g = m_half + mi;
            if (m_g < m_cnt) {
                out[static_cast<uint64_t>(sPids[m_g]) * args.out_stride + out_row] =
                    hix2_f2h_bits(static_cast<float>(acc[mi]) * rs * sXsc[m_g]);
            }
        }
    };
    if (active_m0) emit_row(n_base + rt_l * 16u + nl, acc0);
    if (active_m1) emit_row(n_base + (rt_l + 4u) * 16u + nl, acc1);
}

// ---------------------------------------------------------------------------
// 6c. Split Pure-K4 MoE Prefill GEMM (BM=64, BN=64, BK=32, v_dot2_f32_f16)
// Grid: (ceil(N / 64), max_ctas, 1) single, or (2*ceil(N / 64), max_ctas, 1) dual w1|w3.
// Skips K2/K3 experts immediately; zero CSF/sdot4 register pressure.
// ---------------------------------------------------------------------------
extern "C" __global__ __launch_bounds__(256)
void hix2_ds41_trellismx_moe_gemm_k4(Hix2Ds41TrellisMoeGemmArgs args) {
    const uint32_t n_tiles_x = (args.out_stride + 63u) >> 6;
    const bool is_w3 = (n_tiles_x != 0u) &&
                       (static_cast<uint32_t>(blockIdx.x) >= n_tiles_x) &&
                       (args.lut_e2m1_va != 0ull) && (args.lut_e4m3_va != 0ull);
    const uint32_t n_base = (is_w3 ? (static_cast<uint32_t>(blockIdx.x) - n_tiles_x) : static_cast<uint32_t>(blockIdx.x)) * 64u;
    const uint64_t descs_va = is_w3 ? args.lut_e2m1_va : args.descs_va;
    const uint64_t out_base_va = is_w3 ? args.lut_e4m3_va : args.out_va;
    const uint32_t cta_idx = static_cast<uint32_t>(blockIdx.y);
    const uint32_t n_ctas = hix2_readfirst_u32(*reinterpret_cast<G_CPTR(uint32_t)>(args.num_ctas_va));
    if (cta_idx >= n_ctas) return;

    const Hix2MoeCtaInfo ci = reinterpret_cast<G_CPTR(Hix2MoeCtaInfo)>(args.cta_info_va)[cta_idx];
    if (ci.eid < 0 || ci.count <= 0) return;
    const uint32_t eid = static_cast<uint32_t>(ci.eid) % args.expert_mod;
    const uint32_t p_start = static_cast<uint32_t>(ci.start);
    const uint32_t m_cnt = (static_cast<uint32_t>(ci.count) <= 64u) ? static_cast<uint32_t>(ci.count) : 64u;

    const Hix2Ds41TrellisDesc desc = reinterpret_cast<G_CPTR(Hix2Ds41TrellisDesc)>(descs_va)[eid];
    if (desc.rate != HIX2_TRELLIS_RATE_K4 || n_base >= desc.r_total) return;

    const uint32_t K = desc.k_cols;
    if ((K & 31u) != 0u) return;
    const uint32_t n_kt = K >> 4;
    const uint32_t n_k32 = K >> 5;

    const uint32_t tid = static_cast<uint32_t>(threadIdx.x);
    const uint32_t wave = tid >> 5;
    const uint32_t rt_l = wave & 3u;
    const uint32_t sub_l = wave >> 2;
    const uint32_t lane = tid & 31u;
    const uint32_t rt = (n_base >> 4) + rt_l;
    const bool valid_rt = (rt * 16u < desc.r_total);
    const uint64_t trellis_bytes = static_cast<uint64_t>((desc.r_total + 15u) >> 4) * n_kt * desc.words_per_tile * sizeof(uint32_t);
    const auto trellis_view = hix2_kir::kir_make_raw_buffer_view(desc.trellis_va, trellis_bytes, args.use_slc != 0u);

    G_CPTR(int32_t) sorted_ids = reinterpret_cast<G_CPTR(int32_t)>(args.sorted_ids_va);
    G_CPTR(int8_t) x_i8 = reinterpret_cast<G_CPTR(int8_t)>(args.x_i8_va);
    G_CPTR(float) x_sc = reinterpret_cast<G_CPTR(float)>(args.x_sc_va);
    G_PTR(uint16_t) out = reinterpret_cast<G_PTR(uint16_t)>(out_base_va);

    __shared__ uint32_t sPids[64];
    __shared__ uint32_t sXrow[64];
    __shared__ float sXsc[64];
    alignas(16) __shared__ uint32_t sXh2[64][16];
    alignas(16) __shared__ uint32_t sWh2[4][16][16];

    if (tid < m_cnt) {
        const uint32_t pid = static_cast<uint32_t>(sorted_ids[p_start + tid]);
        sPids[tid] = pid;
        const uint32_t xrow = (args.x_src_div == 1u) ? pid : (pid / args.x_src_div);
        sXrow[tid] = xrow;
        sXsc[tid] = x_sc[xrow];
    }
    __syncthreads();

    const uint32_t r = lane & 3u;
    const uint32_t n0 = 2u * (lane >> 3) + ((lane >> 2) & 1u);
    const uint32_t nl = lane & 15u;
    const uint32_t m_half = sub_l * 32u + (lane >> 4) * 16u;
    const bool active_m = valid_rt && (m_half < m_cnt);
    const uint32_t lm = tid >> 2;
    const uint32_t lw2 = tid & 3u;
    const uint32_t r3pk = hix2_trellismx::ring3_lane_geom_pk(lane, desc.bits);
    const uint32_t ring_sz = desc.bits << 3;
    const uint32_t wpt = desc.words_per_tile;

    G_CPTR(uint8_t) sc_p = reinterpret_cast<G_CPTR(uint8_t)>(desc.scale_meta_va);
    G_CPTR(uint32_t) base_trellis = reinterpret_cast<G_CPTR(uint32_t)>(desc.trellis_va) +
        static_cast<uint64_t>(rt) * n_kt * wpt;
    const uint32_t out_row = rt * 16u + nl;
    float facc[16] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f,
                      0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
    uint32_t tw_cur = valid_rt
        ? hix2_trellismx::ring3_load_tw_nt(base_trellis + static_cast<uint64_t>(sub_l) * wpt, lane, ring_sz, trellis_view, args.use_slc)
        : 0u;

    #pragma unroll 1
    for (uint32_t col32 = 0u; col32 < n_k32; ++col32) {
        if (lm < m_cnt) {
            const uint2 xv = *reinterpret_cast<G_CPTR(uint2)>(x_i8 + static_cast<uint64_t>(sXrow[lm]) * K + col32 * 32u + lw2 * 8u);
            const uint32_t ho = lw2 * 4u;
            sXh2[lm][ho + 0u] = pack_i8_pair_h2(static_cast<int8_t>(xv.x & 0xFFu), static_cast<int8_t>((xv.x >> 8) & 0xFFu));
            sXh2[lm][ho + 1u] = pack_i8_pair_h2(static_cast<int8_t>((xv.x >> 16) & 0xFFu), static_cast<int8_t>((xv.x >> 24) & 0xFFu));
            sXh2[lm][ho + 2u] = pack_i8_pair_h2(static_cast<int8_t>(xv.y & 0xFFu), static_cast<int8_t>((xv.y >> 8) & 0xFFu));
            sXh2[lm][ho + 3u] = pack_i8_pair_h2(static_cast<int8_t>((xv.y >> 16) & 0xFFu), static_cast<int8_t>((xv.y >> 24) & 0xFFu));
        }
        if (valid_rt) {
            uint32_t wins[8];
            hix2_trellismx::ring3_extract_from_tw_pk(
                tw_cur,
                base_trellis + static_cast<uint64_t>(col32 * 2u + sub_l) * wpt,
                r3pk, desc.bits, wins);
            if (col32 + 1u < n_k32) {
                tw_cur = hix2_trellismx::ring3_load_tw_nt(
                    base_trellis + static_cast<uint64_t>((col32 + 1u) * 2u + sub_l) * wpt,
                    lane, ring_sz, trellis_view, args.use_slc);
            }
            const uint32_t wo = sub_l * 8u;
            sWh2[rt_l][n0][wo + r] = hix2_trellismx::npk_e4m3_h2_bits(wins[0], wins[1]);
            sWh2[rt_l][n0][wo + 4u + r] = hix2_trellismx::npk_e4m3_h2_bits(wins[2], wins[3]);
            sWh2[rt_l][n0 + 8u][wo + r] = hix2_trellismx::npk_e4m3_h2_bits(wins[4], wins[5]);
            sWh2[rt_l][n0 + 8u][wo + 4u + r] = hix2_trellismx::npk_e4m3_h2_bits(wins[6], wins[7]);
        }
        __syncthreads();

        if (active_m) {
            const float row_sc = hix2_trellismx::ue8m0_to_f32(sc_p[static_cast<uint64_t>(out_row) * n_k32 + col32]);
            #pragma unroll 1
            for (uint32_t sub = 0u; sub < 2u; ++sub) {
                #pragma unroll
                for (uint32_t k4h = 0u; k4h < 2u; ++k4h) {
                    const uint32_t wo = sub * 8u + k4h * 4u;
                    const uint4 wh = *reinterpret_cast<const uint4*>(&sWh2[rt_l][nl][wo]);
                    #pragma unroll
                    for (uint32_t mi = 0u; mi < 16u; ++mi) {
                        const uint32_t m_g = m_half + mi;
                        if (m_g < m_cnt) {
                            const uint4 xv = *reinterpret_cast<const uint4*>(&sXh2[m_g][wo]);
                            float td = hix2_dot2_u32(wh.x, xv.x, 0.0f);
                            td = hix2_dot2_u32(wh.y, xv.y, td);
                            td = hix2_dot2_u32(wh.z, xv.z, td);
                            td = hix2_dot2_u32(wh.w, xv.w, td);
                            facc[mi] = fmaf(td, row_sc, facc[mi]);
                        }
                    }
                }
            }
        }
        __syncthreads();
    }

    if (active_m) {
        #pragma unroll
        for (uint32_t mi = 0u; mi < 16u; ++mi) {
            const uint32_t m_g = m_half + mi;
            if (m_g < m_cnt) {
                out[static_cast<uint64_t>(sPids[m_g]) * args.out_stride + out_row] = hix2_f2h_bits(facc[mi] * sXsc[m_g]);
            }
        }
    }
}

// ---------------------------------------------------------------------------
// 7. Dense Row Symmetric FP16 -> INT8 Quantizer (unrotated, K % 64 == 0)
// Grid: (n_rows, 1, 1), Block: (256, 1, 1)
// ---------------------------------------------------------------------------
extern "C" __global__ __launch_bounds__(256)
void hix2_ds41_quant_i8_row(Hix2Ds41QuantI8RowArgs args) {
    const uint32_t row = static_cast<uint32_t>(blockIdx.x);
    if (row >= args.n_rows) return;
    const uint32_t tid = static_cast<uint32_t>(threadIdx.x);
    const uint32_t wave = tid >> 5;
    const uint32_t lane = tid & 31u;
    const uint32_t K = args.k_cols;
    const uint32_t x_stride = (args.x_stride != 0u) ? args.x_stride : K;
    const uint32_t out_stride = (args.pad0 != 0u) ? args.pad0 : K;
    if (out_stride < K) return;

    G_CPTR(uint16_t) xp = reinterpret_cast<G_CPTR(uint16_t)>(args.x_va) + static_cast<uint64_t>(row) * x_stride;
    G_PTR(int8_t) out_q = reinterpret_cast<G_PTR(int8_t)>(args.out_i8_va) + static_cast<uint64_t>(row) * out_stride;
    G_PTR(float) out_sc = reinterpret_cast<G_PTR(float)>(args.out_sc_va);

    __shared__ float sMax[8];
    alignas(16) __shared__ uint32_t sRowH2[3072];

    const bool single_pass = (K <= 6144u) && ((K & 7u) == 0u) && ((x_stride & 7u) == 0u) &&
                             ((out_stride & 7u) == 0u) &&
                             ((args.x_va & 15ull) == 0ull) && ((args.out_i8_va & 7ull) == 0ull);
    float lmax = 0.0f;
    if (single_pass) {
        // Read x once via uint4 (16 B/thread) into 12 KiB LDS, eliminating 2x HBM read across dense projs.
        for (uint32_t c = tid * 8u; c < K; c += 256u * 8u) {
            const uint4 p = *reinterpret_cast<G_CPTR(uint4)>(xp + c);
            *reinterpret_cast<uint4*>(&sRowH2[c >> 1]) = p;
            float f0, f1, f2, f3, f4, f5, f6, f7;
            hix2_unpack_h2_word(p.x, f0, f1);
            hix2_unpack_h2_word(p.y, f2, f3);
            hix2_unpack_h2_word(p.z, f4, f5);
            hix2_unpack_h2_word(p.w, f6, f7);
            const float m0 = fmaxf(fmaxf(fabsf(f0), fabsf(f1)), fmaxf(fabsf(f2), fabsf(f3)));
            const float m1 = fmaxf(fmaxf(fabsf(f4), fabsf(f5)), fmaxf(fabsf(f6), fabsf(f7)));
            lmax = fmaxf(lmax, fmaxf(m0, m1));
        }
    } else {
        for (uint32_t c = tid * 4u; c < K; c += 256u * 4u) {
            const uint2 p = *reinterpret_cast<G_CPTR(uint2)>(xp + c);
            float f0, f1, f2, f3;
            hix2_unpack_h2_word(p.x, f0, f1);
            hix2_unpack_h2_word(p.y, f2, f3);
            lmax = fmaxf(lmax, fmaxf(fmaxf(fabsf(f0), fabsf(f1)), fmaxf(fabsf(f2), fabsf(f3))));
        }
    }
    const float wmax = hix2_wave_max_f32(lmax);
    if (lane == 0u) sMax[wave] = wmax;
    __syncthreads();

    float rmax = (tid < 8u) ? sMax[tid] : 0.0f;
    rmax = hix2_wave_max_f32(rmax);
    if (tid == 0u) sMax[0] = rmax;
    __syncthreads();

    const float amax = sMax[0];
    const float sc = (amax > 0.0f) ? (amax / 127.0f) : 1.0f;
    const float inv_sc = (amax > 0.0f) ? (127.0f / amax) : 0.0f;
    if (tid == 0u) out_sc[row] = sc;

    if (single_pass) {
        for (uint32_t c = tid * 8u; c < K; c += 256u * 8u) {
            const uint4 p = *reinterpret_cast<const uint4*>(&sRowH2[c >> 1]);
            float f0, f1, f2, f3, f4, f5, f6, f7;
            hix2_unpack_h2_word(p.x, f0, f1);
            hix2_unpack_h2_word(p.y, f2, f3);
            hix2_unpack_h2_word(p.z, f4, f5);
            hix2_unpack_h2_word(p.w, f6, f7);
            const uint32_t lo = static_cast<uint32_t>(static_cast<uint8_t>(f32_to_i8_rne(f0 * inv_sc))) |
                                (static_cast<uint32_t>(static_cast<uint8_t>(f32_to_i8_rne(f1 * inv_sc))) << 8) |
                                (static_cast<uint32_t>(static_cast<uint8_t>(f32_to_i8_rne(f2 * inv_sc))) << 16) |
                                (static_cast<uint32_t>(static_cast<uint8_t>(f32_to_i8_rne(f3 * inv_sc))) << 24);
            const uint32_t hi = static_cast<uint32_t>(static_cast<uint8_t>(f32_to_i8_rne(f4 * inv_sc))) |
                                (static_cast<uint32_t>(static_cast<uint8_t>(f32_to_i8_rne(f5 * inv_sc))) << 8) |
                                (static_cast<uint32_t>(static_cast<uint8_t>(f32_to_i8_rne(f6 * inv_sc))) << 16) |
                                (static_cast<uint32_t>(static_cast<uint8_t>(f32_to_i8_rne(f7 * inv_sc))) << 24);
            *reinterpret_cast<G_PTR(uint2)>(out_q + c) = uint2{lo, hi};
        }
        for (uint32_t c = K + tid * 8u; c < out_stride; c += 256u * 8u) {
            *reinterpret_cast<G_PTR(uint2)>(out_q + c) = uint2{0u, 0u};
        }
    } else {
        for (uint32_t c = tid * 4u; c < K; c += 256u * 4u) {
            const uint2 p = *reinterpret_cast<G_CPTR(uint2)>(xp + c);
            float f0, f1, f2, f3;
            hix2_unpack_h2_word(p.x, f0, f1);
            hix2_unpack_h2_word(p.y, f2, f3);
            const uint32_t q0 = static_cast<uint32_t>(static_cast<uint8_t>(f32_to_i8_rne(f0 * inv_sc)));
            const uint32_t q1 = static_cast<uint32_t>(static_cast<uint8_t>(f32_to_i8_rne(f1 * inv_sc)));
            const uint32_t q2 = static_cast<uint32_t>(static_cast<uint8_t>(f32_to_i8_rne(f2 * inv_sc)));
            const uint32_t q3 = static_cast<uint32_t>(static_cast<uint8_t>(f32_to_i8_rne(f3 * inv_sc)));
            *reinterpret_cast<G_PTR(uint32_t)>(out_q + c) = q0 | (q1 << 8) | (q2 << 16) | (q3 << 24);
        }
        for (uint32_t c = K + tid; c < out_stride; c += 256u) {
            out_q[c] = 0;
        }
    }
}

// ---------------------------------------------------------------------------
// 8. Dense INT8 (blk_k = 64 f16 scale) Wave32 Decode GEMV (M = 1..8)
// Grid: (ceil(N/4), 1, 1), Block: (128, 1, 1) — 1 Wave32 per row, K%64==0
// ---------------------------------------------------------------------------
extern "C" __global__ __launch_bounds__(128)
void hix2_ds41_i8_blk64_gemv(Hix2Ds41I8BlkGemvArgs args) {
    const uint32_t tid = static_cast<uint32_t>(threadIdx.x);
    const uint32_t wave = tid >> 5;
    const uint32_t lane = tid & 31u;
    const uint32_t row = static_cast<uint32_t>(blockIdx.x) * 4u + wave;
    if (row >= args.n_rows) return;

    const uint32_t K = args.k_cols;
    const uint32_t M = (args.m_tokens <= 8u) ? args.m_tokens : 8u;
    const uint32_t n_blk = K >> 6;

    G_CPTR(int8_t) x_i8 = reinterpret_cast<G_CPTR(int8_t)>(args.x_i8_va);
    G_CPTR(float) x_sc = reinterpret_cast<G_CPTR(float)>(args.x_sc_va);
    G_CPTR(int8_t) w_row = reinterpret_cast<G_CPTR(int8_t)>(args.w_i8_va) + static_cast<uint64_t>(row) * K;
    const auto w_view = hix2_kir::kir_make_raw_buffer_view(
        reinterpret_cast<uint64_t>(w_row), static_cast<uint64_t>(K), args.use_slc != 0u);
    G_CPTR(uint16_t) blk_sc = reinterpret_cast<G_CPTR(uint16_t)>(args.blk_sc_va) + static_cast<uint64_t>(row) * n_blk;
    G_PTR(uint16_t) out = reinterpret_cast<G_PTR(uint16_t)>(args.out_va);

    // Fast path: 4 lanes = 1 K64 block (16 B/lane uint4), so 1 Wave32 processes 8 K64 blocks/iter.
    const bool use_vec16 = ((K & 63u) == 0u) && (((args.w_i8_va | args.x_i8_va) & 15ull) == 0ull);
    if (use_vec16) {
        const uint32_t blk_g = lane >> 2;
        const uint32_t l4 = lane & 3u;
        auto load_w16 = [&](uint32_t k_off) __attribute__((always_inline)) -> hix2_kir::kir_u32x4 {
            if (args.use_slc != 0u && w_view.valid) {
                return hix2_kir::kir_raw_buffer_load_b128<hix2_kir::KirCoherency::NON_TEMPORAL>(
                    w_view.srsrc, k_off);
            }
            const uint4 v = *reinterpret_cast<G_CPTR(uint4)>(w_row + k_off);
            return hix2_kir::kir_u32x4{v.x, v.y, v.z, v.w};
        };

        if (M == 1u) {
            float f0 = 0.0f;
            for (uint32_t blk0 = 0u; blk0 < n_blk; blk0 += 8u) {
                const uint32_t blk = blk0 + blk_g;
                if (blk < n_blk) {
                    const uint32_t k_off = blk * 64u + l4 * 16u;
                    const hix2_kir::kir_u32x4 wv = load_w16(k_off);
                    const uint4 xv = *reinterpret_cast<G_CPTR(uint4)>(x_i8 + k_off);
                    const float bsc = hix2_h_bits2f(blk_sc[blk]);
                    int32_t d = sdot4_i8(static_cast<int32_t>(wv[0]), static_cast<int32_t>(xv.x), 0);
                    d = sdot4_i8(static_cast<int32_t>(wv[1]), static_cast<int32_t>(xv.y), d);
                    d = sdot4_i8(static_cast<int32_t>(wv[2]), static_cast<int32_t>(xv.z), d);
                    d = sdot4_i8(static_cast<int32_t>(wv[3]), static_cast<int32_t>(xv.w), d);
                    f0 = fmaf(static_cast<float>(d), bsc, f0);
                }
            }
            const float sum = hix2_wave_sum_f32(f0) * x_sc[0];
            if (lane == 0u) out[row] = hix2_f2h_bits(sum);
            return;
        }

        float facc[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
        for (uint32_t blk0 = 0u; blk0 < n_blk; blk0 += 8u) {
            const uint32_t blk = blk0 + blk_g;
            if (blk < n_blk) {
                const uint32_t k_off = blk * 64u + l4 * 16u;
                const hix2_kir::kir_u32x4 wv = load_w16(k_off);
                const float bsc = hix2_h_bits2f(blk_sc[blk]);
                #pragma unroll
                for (uint32_t m = 0u; m < 8u; ++m) {
                    if (m < M) {
                        const uint4 xv = *reinterpret_cast<G_CPTR(uint4)>(x_i8 + static_cast<uint64_t>(m) * K + k_off);
                        int32_t d = sdot4_i8(static_cast<int32_t>(wv[0]), static_cast<int32_t>(xv.x), 0);
                        d = sdot4_i8(static_cast<int32_t>(wv[1]), static_cast<int32_t>(xv.y), d);
                        d = sdot4_i8(static_cast<int32_t>(wv[2]), static_cast<int32_t>(xv.z), d);
                        d = sdot4_i8(static_cast<int32_t>(wv[3]), static_cast<int32_t>(xv.w), d);
                        facc[m] = fmaf(static_cast<float>(d), bsc, facc[m]);
                    }
                }
            }
        }
        #pragma unroll
        for (uint32_t m = 0u; m < 8u; ++m) {
            if (m < M) {
                const float sum = hix2_wave_sum_f32(facc[m]) * x_sc[m];
                if (lane == 0u) {
                    out[static_cast<uint64_t>(m) * args.out_stride + row] = hix2_f2h_bits(sum);
                }
            }
        }
        return;
    }

    // Fallback (unaligned w_i8_va/x_i8_va or K % 64 != 0): 16 lanes = 1 K64 block (4 B/lane), 2 blocks/iter.
    const uint32_t half_w = lane >> 4;
    const uint32_t l16 = lane & 15u;

    float facc[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
    for (uint32_t blk0 = 0u; blk0 < n_blk; blk0 += 2u) {
        const uint32_t blk = blk0 + half_w;
        const bool active_blk = (blk < n_blk);
        const uint32_t k_off = blk * 64u + l16 * 4u;
        const int32_t wv = active_blk
            ? hix2_kir::kir_load_i32_nt_view(reinterpret_cast<G_CPTR(int32_t)>(w_row + k_off), w_view, args.use_slc)
            : 0;
        const float bsc = active_blk ? hix2_h_bits2f(blk_sc[blk]) : 0.0f;

        #pragma unroll
        for (uint32_t m = 0u; m < 8u; ++m) {
            if (m < M) {
                const int32_t xv = active_blk
                    ? *reinterpret_cast<G_CPTR(int32_t)>(x_i8 + static_cast<uint64_t>(m) * K + k_off)
                    : 0;
                const int32_t d = sdot4_i8(wv, xv, 0);
                facc[m] = fmaf(static_cast<float>(d), bsc, facc[m]);
            }
        }
    }

    #pragma unroll
    for (uint32_t m = 0u; m < 8u; ++m) {
        if (m < M) {
            const float sum = hix2_wave_sum_f32(facc[m]) * x_sc[m];
            if (lane == 0u) {
                out[static_cast<uint64_t>(m) * args.out_stride + row] = hix2_f2h_bits(sum);
            }
        }
    }
}

// ---------------------------------------------------------------------------
// 9. Fused (optional mHC pre_mix +) RMSNorm + symmetric INT8 Row Quantizer
// Reuses Hix2Ds41RmsNormFwhtArgs (rot_in/col_off/seed unused; zero ABI change).
// Grid: (m_tokens, 1, 1), Block: (256, 1, 1).
// Uses float4 rx[5] (0 extra LDS) for hidden <= 5120, keeping <= 64 VGPRs (16w/simd),
// and BYPASS_MALL_KEEP_L2 on res_va when total residual size exceeds half of L3/MALL.
// ---------------------------------------------------------------------------
extern "C" __global__ __launch_bounds__(256)
void hix2_ds41_rmsnorm_quant_i8_row(Hix2Ds41RmsNormFwhtArgs a) {
    const uint32_t m = static_cast<uint32_t>(blockIdx.x);
    if (m >= a.m_tokens || a.hidden == 0u) return;
    const uint32_t tid = static_cast<uint32_t>(threadIdx.x);
    const uint32_t wave = tid >> 5;
    const uint32_t lane = tid & 31u;
    const uint32_t hidden = a.hidden;
    const bool do_pre_mix = (a.in_is_f32 == 2u);
    const bool has_pm = do_pre_mix && (a.has_prev != 0u) && (a.prev_gates_va != 0ull);
    const uint32_t in_stride = do_pre_mix ? (hidden * 4u) : ((a.in_stride > 0u) ? a.in_stride : hidden);

    G_CPTR(uint16_t) x16 = reinterpret_cast<G_CPTR(uint16_t)>(a.x_va) + static_cast<uint64_t>(m) * in_stride;
    G_CPTR(float) x32 = reinterpret_cast<G_CPTR(float)>(a.x_va) + static_cast<uint64_t>(m) * in_stride;
    G_CPTR(uint16_t) w = reinterpret_cast<G_CPTR(uint16_t)>(a.w_va);
    G_PTR(uint16_t) o16 = (a.out_f16_va != 0ull)
        ? (reinterpret_cast<G_PTR(uint16_t)>(a.out_f16_va) + static_cast<uint64_t>(m) * hidden)
        : nullptr;
    G_PTR(int8_t) out_i8 = reinterpret_cast<G_PTR(int8_t)>(a.out_i8_va) + static_cast<uint64_t>(m) * hidden;
    G_PTR(float) out_sc = reinterpret_cast<G_PTR(float)>(a.out_sc_va);

    float pm_g[4] = {1.0f, 0.0f, 0.0f, 0.0f};
    if (has_pm) {
        const float4 pg = *reinterpret_cast<G_CPTR(float4)>(
            reinterpret_cast<G_CPTR(float)>(a.prev_gates_va) + static_cast<uint64_t>(m) * 24u);
        pm_g[0] = pg.x; pm_g[1] = pg.y; pm_g[2] = pg.z; pm_g[3] = pg.w;
    }

    __shared__ float s_red[8];

    auto load_w4 = [&](uint32_t col0, float (&wv)[4]) __attribute__((always_inline)) {
        const uint2 wp = *reinterpret_cast<G_CPTR(uint2)>(w + col0);
        if (a.w_is_bf16 != 0u) {
            wv[0] = hix2_bf16_bits2f(static_cast<uint16_t>(wp.x & 0xFFFFu));
            wv[1] = hix2_bf16_bits2f(static_cast<uint16_t>(wp.x >> 16));
            wv[2] = hix2_bf16_bits2f(static_cast<uint16_t>(wp.y & 0xFFFFu));
            wv[3] = hix2_bf16_bits2f(static_cast<uint16_t>(wp.y >> 16));
        } else {
            hix2_unpack_h2_word(wp.x, wv[0], wv[1]);
            hix2_unpack_h2_word(wp.y, wv[2], wv[3]);
        }
    };

    // deriveMhcNormSubChunk bounds sub_res_va <= 0.75 * L3 (96 MiB on V620); read L3-hot
    // via 128-bit global_load_dwordx4 without dlc/bypass_mall divergence at m >= 820.
    auto load_f4_res = [&](uint32_t off_elems) __attribute__((always_inline)) -> float4 {
        return *reinterpret_cast<G_CPTR(float4)>(x32 + off_elems);
    };

    auto load_x4 = [&](uint32_t col0, float4& xv) __attribute__((always_inline)) {
        if (do_pre_mix) {
            if (has_pm) {
                const float4 r0 = load_f4_res(col0);
                const float4 r1 = load_f4_res(hidden + col0);
                const float4 r2 = load_f4_res(2u * hidden + col0);
                const float4 r3 = load_f4_res(3u * hidden + col0);
                xv.x = fmaf(pm_g[3], r3.x, fmaf(pm_g[2], r2.x, fmaf(pm_g[1], r1.x, pm_g[0] * r0.x)));
                xv.y = fmaf(pm_g[3], r3.y, fmaf(pm_g[2], r2.y, fmaf(pm_g[1], r1.y, pm_g[0] * r0.y)));
                xv.z = fmaf(pm_g[3], r3.z, fmaf(pm_g[2], r2.z, fmaf(pm_g[1], r1.z, pm_g[0] * r0.z)));
                xv.w = fmaf(pm_g[3], r3.w, fmaf(pm_g[2], r2.w, fmaf(pm_g[1], r1.w, pm_g[0] * r0.w)));
            } else {
                xv = load_f4_res(col0);
            }
        } else if (a.in_is_f32 != 0u) {
            xv = *reinterpret_cast<G_CPTR(float4)>(x32 + col0);
        } else {
            const uint2 xp = *reinterpret_cast<G_CPTR(uint2)>(x16 + col0);
            hix2_unpack_h2_word(xp.x, xv.x, xv.y);
            hix2_unpack_h2_word(xp.y, xv.z, xv.w);
        }
    };

    const bool fast_path = (hidden <= 5120u) && ((hidden & 3u) == 0u) && ((in_stride & 3u) == 0u) &&
                           ((a.x_va & 15ull) == 0ull) && ((a.w_va & 7ull) == 0ull) &&
                           ((a.out_i8_va & 3ull) == 0ull) && ((a.out_f16_va & 7ull) == 0ull);
    if (fast_path) {
        float4 rx[5];
        float sq = 0.0f;
        #pragma unroll
        for (uint32_t slot = 0u; slot < 5u; ++slot) {
            const uint32_t col0 = slot * 1024u + tid * 4u;
            if (col0 < hidden) {
                float4 xv;
                load_x4(col0, xv);
                sq = fmaf(xv.x, xv.x, fmaf(xv.y, xv.y, fmaf(xv.z, xv.z, fmaf(xv.w, xv.w, sq))));
                rx[slot] = xv;
            }
        }
        const float rms_inv = rsqrtf(hix2_block_sum_256_f32(sq, s_red) / static_cast<float>(hidden) + a.eps);

        float local_am = 0.0f;
        #pragma unroll
        for (uint32_t slot = 0u; slot < 5u; ++slot) {
            const uint32_t col0 = slot * 1024u + tid * 4u;
            if (col0 < hidden) {
                float wv[4];
                load_w4(col0, wv);
                const uint16_t h0 = hix2_f2h_bits(rx[slot].x * rms_inv * wv[0]);
                const uint16_t h1 = hix2_f2h_bits(rx[slot].y * rms_inv * wv[1]);
                const uint16_t h2 = hix2_f2h_bits(rx[slot].z * rms_inv * wv[2]);
                const uint16_t h3 = hix2_f2h_bits(rx[slot].w * rms_inv * wv[3]);
                if (o16 != nullptr) {
                    *reinterpret_cast<G_PTR(uint2)>(o16 + col0) = make_uint2(
                        static_cast<uint32_t>(h0) | (static_cast<uint32_t>(h1) << 16),
                        static_cast<uint32_t>(h2) | (static_cast<uint32_t>(h3) << 16));
                }
                const float f0 = hix2_h_bits2f(h0);
                const float f1 = hix2_h_bits2f(h1);
                const float f2 = hix2_h_bits2f(h2);
                const float f3 = hix2_h_bits2f(h3);
                rx[slot] = make_float4(f0, f1, f2, f3);
                local_am = fmaxf(local_am, fmaxf(fmaxf(fabsf(f0), fabsf(f1)), fmaxf(fabsf(f2), fabsf(f3))));
            }
        }
        __syncthreads();
        const float wmax = hix2_wave_max_f32(local_am);
        if (lane == 0u) s_red[wave] = wmax;
        __syncthreads();
        float tok_am = (tid < 8u) ? s_red[tid] : 0.0f;
        tok_am = hix2_wave_max_f32(tok_am);
        if (tid == 0u) s_red[0] = tok_am;
        __syncthreads();
        const float amax = s_red[0];
        const float inv = (amax > 0.0f) ? (127.0f / amax) : 0.0f;
        if (tid == 0u) out_sc[m] = (amax > 0.0f) ? (amax / 127.0f) : 1.0f;

        #pragma unroll
        for (uint32_t slot = 0u; slot < 5u; ++slot) {
            const uint32_t col0 = slot * 1024u + tid * 4u;
            if (col0 < hidden) {
                const float4 rv = rx[slot];
                *reinterpret_cast<G_PTR(uint32_t)>(out_i8 + col0) = hix2_pack_i8x4_from_f(rv.x, rv.y, rv.z, rv.w, inv);
            }
        }
        return;
    }

    auto load_x1 = [&](uint32_t c) __attribute__((always_inline)) -> float {
        if (do_pre_mix) {
            if (has_pm) {
                return fmaf(pm_g[3], x32[3u * hidden + c],
                            fmaf(pm_g[2], x32[2u * hidden + c],
                                 fmaf(pm_g[1], x32[hidden + c], pm_g[0] * x32[c])));
            }
            return x32[c];
        }
        return (a.in_is_f32 != 0u) ? x32[c] : hix2_h_bits2f(x16[c]);
    };
    auto load_w1 = [&](uint32_t c) __attribute__((always_inline)) -> float {
        return (a.w_is_bf16 != 0u) ? hix2_bf16_bits2f(w[c]) : hix2_h_bits2f(w[c]);
    };

    float sq = 0.0f;
    for (uint32_t c = tid; c < hidden; c += 256u) {
        const float xv = load_x1(c);
        sq = fmaf(xv, xv, sq);
    }
    const float rms_inv = rsqrtf(hix2_block_sum_256_f32(sq, s_red) / static_cast<float>(hidden) + a.eps);

    float local_am = 0.0f;
    for (uint32_t c = tid; c < hidden; c += 256u) {
        const uint16_t h = hix2_f2h_bits(load_x1(c) * rms_inv * load_w1(c));
        if (o16 != nullptr) o16[c] = h;
        local_am = fmaxf(local_am, fabsf(hix2_h_bits2f(h)));
    }
    __syncthreads();
    const float wmax = hix2_wave_max_f32(local_am);
    if (lane == 0u) s_red[wave] = wmax;
    __syncthreads();
    float tok_am = (tid < 8u) ? s_red[tid] : 0.0f;
    tok_am = hix2_wave_max_f32(tok_am);
    if (tid == 0u) s_red[0] = tok_am;
    __syncthreads();
    const float amax = s_red[0];
    const float inv = (amax > 0.0f) ? (127.0f / amax) : 0.0f;
    if (tid == 0u) out_sc[m] = (amax > 0.0f) ? (amax / 127.0f) : 1.0f;

    for (uint32_t c = tid; c < hidden; c += 256u) {
        const uint16_t h = hix2_f2h_bits(load_x1(c) * rms_inv * load_w1(c));
        out_i8[c] = f32_to_i8_rne(hix2_h_bits2f(h) * inv);
    }
}

// ---------------------------------------------------------------------------
// 10. Fused Clamped-SwiGLU + symmetric INT8 Row Quantizer (with optional zero-pad)
// Reuses Hix2Ds41ClampedSwigluFwhtArgs (col_off = out_stride, 0 => inter_dim; zero ABI change).
// Grid: (n_rows, 1, 1), Block: (256, 1, 1).
// ---------------------------------------------------------------------------
extern "C" __global__ __launch_bounds__(256)
void hix2_ds41_clamped_swiglu_quant_i8_row(Hix2Ds41ClampedSwigluFwhtArgs a) {
    const uint32_t row = static_cast<uint32_t>(blockIdx.x);
    const uint32_t I = a.inter_dim;
    const uint32_t in_st = (a.in_stride != 0u) ? a.in_stride : I;
    const uint32_t out_stride = (a.col_off != 0u) ? a.col_off : I;
    if (row >= a.n_rows || I == 0u || out_stride < I) return;

    const uint32_t tid = static_cast<uint32_t>(threadIdx.x);
    const uint32_t wave = tid >> 5;
    const uint32_t lane = tid & 31u;
    const float lim = a.limit;

    G_CPTR(uint16_t) gp = reinterpret_cast<G_CPTR(uint16_t)>(a.gate_va) + static_cast<uint64_t>(row) * in_st;
    G_CPTR(uint16_t) up = reinterpret_cast<G_CPTR(uint16_t)>(a.up_va) + static_cast<uint64_t>(row) * in_st;
    G_PTR(int8_t) out_q = reinterpret_cast<G_PTR(int8_t)>(a.out_i8_va) + static_cast<uint64_t>(row) * out_stride;
    G_PTR(float) out_sc = reinterpret_cast<G_PTR(float)>(a.out_sc_va);

    auto swiglu_h = [&](float g, float u) __attribute__((always_inline)) -> uint16_t {
        if (lim > 0.0f) {
            g = fminf(g, lim);
            u = ds41_clamp(u, -lim, lim);
        }
        return hix2_f2h_bits(g * ds41_sigmoid(g) * u);
    };

    __shared__ float sMax[8];
    alignas(16) __shared__ uint32_t sRowH2[3072];

    const bool single_pass = (I <= 6144u) && ((I & 3u) == 0u) && ((in_st & 3u) == 0u) &&
                             ((out_stride & 3u) == 0u) &&
                             (((a.gate_va | a.up_va) & 7ull) == 0ull) && ((a.out_i8_va & 3ull) == 0ull);
    float lmax = 0.0f;
    if (single_pass) {
        for (uint32_t c = tid * 4u; c < I; c += 256u * 4u) {
            const uint2 gv = *reinterpret_cast<G_CPTR(uint2)>(gp + c);
            const uint2 uv = *reinterpret_cast<G_CPTR(uint2)>(up + c);
            float g0, g1, g2, g3, u0, u1, u2, u3;
            hix2_unpack_h2_word(gv.x, g0, g1);
            hix2_unpack_h2_word(gv.y, g2, g3);
            hix2_unpack_h2_word(uv.x, u0, u1);
            hix2_unpack_h2_word(uv.y, u2, u3);
            const uint16_t h0 = swiglu_h(g0, u0);
            const uint16_t h1 = swiglu_h(g1, u1);
            const uint16_t h2 = swiglu_h(g2, u2);
            const uint16_t h3 = swiglu_h(g3, u3);
            *reinterpret_cast<uint2*>(&sRowH2[c >> 1]) = uint2{
                static_cast<uint32_t>(h0) | (static_cast<uint32_t>(h1) << 16),
                static_cast<uint32_t>(h2) | (static_cast<uint32_t>(h3) << 16)};
            const float m0 = fmaxf(fabsf(hix2_h_bits2f(h0)), fabsf(hix2_h_bits2f(h1)));
            const float m1 = fmaxf(fabsf(hix2_h_bits2f(h2)), fabsf(hix2_h_bits2f(h3)));
            lmax = fmaxf(lmax, fmaxf(m0, m1));
        }
    } else {
        for (uint32_t c = tid; c < I; c += 256u) {
            const uint16_t h = swiglu_h(hix2_h_bits2f(gp[c]), hix2_h_bits2f(up[c]));
            lmax = fmaxf(lmax, fabsf(hix2_h_bits2f(h)));
        }
    }

    const float wmax = hix2_wave_max_f32(lmax);
    if (lane == 0u) sMax[wave] = wmax;
    __syncthreads();
    float rmax = (tid < 8u) ? sMax[tid] : 0.0f;
    rmax = hix2_wave_max_f32(rmax);
    if (tid == 0u) sMax[0] = rmax;
    __syncthreads();

    const float amax = sMax[0];
    const float inv = (amax > 0.0f) ? (127.0f / amax) : 0.0f;
    if (tid == 0u) out_sc[row] = (amax > 0.0f) ? (amax / 127.0f) : 1.0f;

    if (single_pass) {
        for (uint32_t c = tid * 4u; c < I; c += 256u * 4u) {
            const uint2 p = *reinterpret_cast<const uint2*>(&sRowH2[c >> 1]);
            float f0, f1, f2, f3;
            hix2_unpack_h2_word(p.x, f0, f1);
            hix2_unpack_h2_word(p.y, f2, f3);
            *reinterpret_cast<G_PTR(uint32_t)>(out_q + c) = hix2_pack_i8x4_from_f(f0, f1, f2, f3, inv);
        }
        for (uint32_t c = I + tid * 4u; c < out_stride; c += 256u * 4u) {
            *reinterpret_cast<G_PTR(uint32_t)>(out_q + c) = 0u;
        }
    } else {
        for (uint32_t c = tid; c < I; c += 256u) {
            const uint16_t h = swiglu_h(hix2_h_bits2f(gp[c]), hix2_h_bits2f(up[c]));
            out_q[c] = f32_to_i8_rne(hix2_h_bits2f(h) * inv);
        }
        for (uint32_t c = I + tid; c < out_stride; c += 256u) {
            out_q[c] = 0;
        }
    }
}
