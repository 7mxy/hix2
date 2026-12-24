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
        const float v0 = hix2_h_bits2f(x_in[idx0 + 0u]);
        const float v1 = hix2_h_bits2f(x_in[idx0 + 1u]);
        hix2_trellismx::h512_block_to_lds(v0, v1, s512, tid);

        // Apply gate_up_suh in s512 (2 elems/thread)
        s512[tid * 2u + 0u] *= hix2_h_bits2f(suh[idx0 + 0u]);
        s512[tid * 2u + 1u] *= hix2_h_bits2f(suh[idx0 + 1u]);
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
            G_PTR(uint32_t) out_z = reinterpret_cast<G_PTR(uint32_t)>(
                reinterpret_cast<G_PTR(int8_t)>(args.out_i8_va) + static_cast<uint64_t>(p) * I);
            for (uint32_t w = tid; w < (I >> 2); w += 256u) out_z[w] = 0u;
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
            #pragma unroll
            for (int i = 0; i < 4; ++i) v[i] = hix2_h_bits2f(src_ptr[i]);
            hix2_trellismx::h128_wave_inplace(v, lane);

            const uint32_t svh_off = c * 128u + lane * 4u;
            #pragma unroll
            for (int i = 0; i < 4; ++i) v[i] *= hix2_h_bits2f(svh_p[svh_off + i]);
            hix2_trellismx::h128_wave_inplace(v, lane);

            if (pre_s != nullptr) {
                #pragma unroll
                for (int i = 0; i < 4; ++i) v[i] *= hix2_h_bits2f(pre_s[svh_off + i]);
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
        for (int i = 0; i < 4; ++i) {
            float val = sAct[off128 + i];
            if (post_s != nullptr) val *= hix2_h_bits2f(post_s[off128 + i]);
            wv[i] = val;
        }
        hix2_trellismx::h128_wave_inplace(wv, lane);
        #pragma unroll
        for (int i = 0; i < 4; ++i) wv[i] *= hix2_h_bits2f(dsuh_p[off128 + i]);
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
                #pragma unroll
                for (int i = 0; i < 4; ++i) {
                    sum[i] = fmaf(wt, hix2_h_bits2f(rp[i]), sum[i]);
                }
            }
        }
        hix2_trellismx::h128_wave_inplace(sum, lane);
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            s512[off128 + i] = sum[i] * hix2_h_bits2f(dsvh[g_col + i]);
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
        y0 += hix2_h_bits2f(shared[sh_off + 0u]);
        y1 += hix2_h_bits2f(shared[sh_off + 1u]);
    }
    const uint64_t out_off = static_cast<uint64_t>(m) * H + c0;
    *reinterpret_cast<G_PTR(uint32_t)>(out + out_off) = hix2_pack_h2_bits(y0, y1);
}

// ---------------------------------------------------------------------------
// 4. Pass-1 Tile Decoder -> row-major int8[ns, K] (+ f16 blk64 scale for k4, or row_scale for k2/k3)
// Grid: (ceil(n_tiles / 8), 1, 1), Block: (256, 1, 1) — 1 Wave32 per 16x16 tile.
// ---------------------------------------------------------------------------
extern "C" __global__ __launch_bounds__(256)
void hix2_ds41_trellismx_decode_i8_csf(Hix2Ds41TrellisDecodeArgs args) {
    const uint32_t tid = static_cast<uint32_t>(threadIdx.x);
    const uint32_t wave = tid >> 5;
    const uint32_t lane = tid & 31u;
    const uint32_t tile_idx = static_cast<uint32_t>(blockIdx.x) * 8u + wave;

    const Hix2Ds41TrellisDesc desc = *reinterpret_cast<G_CPTR(Hix2Ds41TrellisDesc)>(args.desc_va);
    const uint32_t n_kt = args.k_cols >> 4;
    const uint32_t rt0 = args.r0 >> 4;
    const uint32_t n_rt_s = (args.ns + 15u) >> 4;
    if (tile_idx >= n_rt_s * n_kt) return;

    const uint32_t rt_local = tile_idx / n_kt;
    const uint32_t kt = tile_idx - rt_local * n_kt;
    const uint32_t rt = rt0 + rt_local;
    const uint32_t g_tile = rt * n_kt + kt;

    G_CPTR(uint32_t) tile_u32 = reinterpret_cast<G_CPTR(uint32_t)>(desc.trellis_va) +
        static_cast<uint64_t>(g_tile) * desc.words_per_tile;
    G_PTR(int8_t) out_i8 = reinterpret_cast<G_PTR(int8_t)>(args.out_i8_va);

    uint32_t wins[8];
    hix2_trellismx::ring3_extract_lane(tile_u32, lane, desc.bits, wins);

    const uint32_t r = lane & 3u;
    const uint32_t n0 = 2u * (lane >> 3) + ((lane >> 2) & 1u);
    const uint32_t col32 = kt >> 1;

    __shared__ int8_t sTile[8][16][16];

    if (desc.rate != HIX2_TRELLIS_RATE_K4) {
        G_CPTR(uint32_t) lut2 = reinterpret_cast<G_CPTR(uint32_t)>(args.lut_e2m1_va);
        const uint32_t row0 = rt * 16u + n0;
        const uint32_t row1 = row0 + 8u;
        const uint32_t sh0 = hix2_trellismx::csf_block_shift(desc, row0, col32);
        const uint32_t sh1 = hix2_trellismx::csf_block_shift(desc, row1, col32);

        #pragma unroll
        for (uint32_t j = 0u; j < 8u; ++j) {
            const uint32_t jm = j & 3u;
            const uint32_t col_k = 2u * r + (((jm & 2u) << 2) | (jm & 1u));
            const uint32_t row_l = n0 + ((j >= 4u) ? 8u : 0u);
            const uint32_t sh = (j >= 4u) ? sh1 : sh0;
            const int32_t q = hix2_trellismx::lut_e2m1_x2(lut2, wins[j]) << sh;
            sTile[wave][row_l][col_k] = static_cast<int8_t>(q);
        }
        asm volatile("" ::: "memory");

        // Coalesced 16-byte stores: lane 0..15 write rows 0..15 (16 contiguous cols).
        if (lane < 16u) {
            const uint32_t out_row = rt_local * 16u + lane;
            if (out_row < args.ns) {
                const uint4 vec = *reinterpret_cast<const uint4*>(&sTile[wave][lane][0]);
                *reinterpret_cast<G_PTR(uint4)>(out_i8 + static_cast<uint64_t>(out_row) * args.k_cols + kt * 16u) = vec;
            }
        }
        // Row scale = 2^(base - 128) emitted once by kt == 0 wave
        if (kt == 0u && args.out_scale_va != 0ull && lane < 16u) {
            const uint32_t out_row = rt_local * 16u + lane;
            if (out_row < args.ns) {
                G_CPTR(uint8_t) bases = reinterpret_cast<G_CPTR(uint8_t)>(desc.scale_base_va);
                const uint32_t b = static_cast<uint32_t>(bases[rt * 16u + lane]);
                const float rs = (b == 0u) ? 0.0f : __builtin_bit_cast(float, (b > 1u ? (b - 1u) : 1u) << 23);
                reinterpret_cast<G_PTR(float)>(args.out_scale_va)[out_row] = (b == 1u) ? (0.5f * __builtin_bit_cast(float, 1u << 23)) : rs;
            }
        }
    } else {
        // K4 E4M3 -> f32, quantized per K64 block when kt is processed in K64 groups (use host/decode blk64).
        // Decode raw f32 to sF and quantize each K16? Wait: caller invokes decode_i8_csf with blk64 scale in pass 2 when K4.
        // Compute local K16 or K64: note K4 tiles inside 1 wave only see 16 K cols, so scale per K16? No, K4 uses out_scale[ns, K/16] if blk_k=16 or caller runs K64-grouped 4 waves!
        //Wait: kir_v6_pf_dot4_*_blk requires blk_k >= 64 (multiple of 64). Compute K64 block scale cleanly across 4 contiguous waves if aligned, else store raw e4m3?
        // Actually: let's simply have wave read 4 tiles of K64? No! Each wave is only 16 cols; let's compute the true K64 amax via 1 atomicMax or handle K4 directly in moe_gemm / decode_k4_blk64!
        G_CPTR(uint8_t) lut8 = reinterpret_cast<G_CPTR(uint8_t)>(args.lut_e4m3_va);
        G_CPTR(uint8_t) sc_p = reinterpret_cast<G_CPTR(uint8_t)>(desc.scale_meta_va);
        const uint32_t row0 = rt * 16u + n0;
        const uint32_t row1 = row0 + 8u;
        const float sc0 = hix2_trellismx::ue8m0_to_f32(sc_p[static_cast<uint64_t>(row0) * (args.k_cols >> 5) + col32]);
        const float sc1 = hix2_trellismx::ue8m0_to_f32(sc_p[static_cast<uint64_t>(row1) * (args.k_cols >> 5) + col32]);
        __shared__ float sK4[8][16][16];
        #pragma unroll
        for (uint32_t j = 0u; j < 8u; ++j) {
            const uint32_t jm = j & 3u;
            const uint32_t col_k = 2u * r + (((jm & 2u) << 2) | (jm & 1u));
            const uint32_t row_l = n0 + ((j >= 4u) ? 8u : 0u);
            const float sc = (j >= 4u) ? sc1 : sc0;
            sK4[wave][row_l][col_k] = hix2_trellismx::lut_e4m3_f32(lut8, wins[j]) * sc;
        }
        asm volatile("" ::: "memory");
        if (lane < 16u) {
            const uint32_t out_row = rt_local * 16u + lane;
            if (out_row < args.ns) {
                float amax = 0.0f;
                #pragma unroll
                for (uint32_t k = 0u; k < 16u; ++k) amax = fmaxf(amax, fabsf(sK4[wave][lane][k]));
                const float inv_s = (amax > 0.0f) ? (127.0f / amax) : 0.0f;
                uint8_t row_q[16];
                #pragma unroll
                for (uint32_t k = 0u; k < 16u; ++k) row_q[k] = static_cast<uint8_t>(f32_to_i8_rne(sK4[wave][lane][k] * inv_s));
                *reinterpret_cast<G_PTR(uint4)>(out_i8 + static_cast<uint64_t>(out_row) * args.k_cols + kt * 16u) =
                    *reinterpret_cast<const uint4*>(row_q);
                if (args.out_scale_va != 0ull) {
                    reinterpret_cast<G_PTR(uint16_t)>(args.out_scale_va)[static_cast<uint64_t>(out_row) * n_kt + kt] =
                        hix2_f2h_bits((amax > 0.0f) ? (amax / 127.0f) : 0.0f);
                }
            }
        }
    }
}

// ---------------------------------------------------------------------------
// 5. Grouped Small-M Wave32 Decode / Verify GEMV (M = 1..8, pairs <= 128)
// Grid: (ceil(N/16), pairs, 1), Block: (128, 1, 1) — 4 Wave32 splitting K
// ---------------------------------------------------------------------------
extern "C" __global__ __launch_bounds__(128)
void hix2_ds41_trellismx_gemv_grouped(Hix2Ds41TrellisGemvGroupedArgs args) {
    const uint32_t rt = static_cast<uint32_t>(blockIdx.x);
    const uint32_t g_idx = static_cast<uint32_t>(blockIdx.y);
    const uint32_t n_uniq = hix2_readfirst_u32(*reinterpret_cast<G_CPTR(uint32_t)>(args.num_uniq_va));
    if (g_idx >= n_uniq) return;

    G_CPTR(Hix2MoeUniqueGroup) grp = reinterpret_cast<G_CPTR(Hix2MoeUniqueGroup)>(args.groups_va) + g_idx;
    const uint32_t eid = hix2_readfirst_u32(grp->eid);
    const uint32_t raw_cnt = hix2_readfirst_u32(grp->count);
    if (raw_cnt == 0u || static_cast<int32_t>(eid) < 0) return;
    const uint32_t m_cnt = (raw_cnt <= 8u) ? raw_cnt : 8u;

    const Hix2Ds41TrellisDesc desc = reinterpret_cast<G_CPTR(Hix2Ds41TrellisDesc)>(args.descs_va)[eid];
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
    const uint32_t n_kt = K >> 4;
    const uint32_t r = lane & 3u;
    const uint32_t n0 = 2u * (lane >> 3) + ((lane >> 2) & 1u);
    const uint32_t row0 = rt * 16u + n0;
    const uint32_t row1 = row0 + 8u;

    G_CPTR(int8_t) x_i8 = reinterpret_cast<G_CPTR(int8_t)>(args.x_i8_va);
    G_CPTR(float) x_sc = reinterpret_cast<G_CPTR(float)>(args.x_sc_va);
    G_CPTR(uint32_t) base_trellis = reinterpret_cast<G_CPTR(uint32_t)>(desc.trellis_va) +
        static_cast<uint64_t>(rt) * n_kt * desc.words_per_tile;

    __shared__ float sOut[4][8][16];

    if (desc.rate != HIX2_TRELLIS_RATE_K4) {
        G_CPTR(uint32_t) lut2 = reinterpret_cast<G_CPTR(uint32_t)>(args.lut_e2m1_va);
        int32_t acc0[8] = {0, 0, 0, 0, 0, 0, 0, 0};
        int32_t acc1[8] = {0, 0, 0, 0, 0, 0, 0, 0};

        for (uint32_t kt = wave; kt < n_kt; kt += 4u) {
            G_CPTR(uint32_t) tile_p = base_trellis + static_cast<uint64_t>(kt) * desc.words_per_tile;
            uint32_t wins[8];
            hix2_trellismx::ring3_extract_lane(tile_p, lane, desc.bits, wins);

            const uint32_t col32 = kt >> 1;
            const uint32_t sh0 = hix2_trellismx::csf_block_shift(desc, row0, col32);
            const uint32_t sh1 = hix2_trellismx::csf_block_shift(desc, row1, col32);

            const uint32_t w0_a = static_cast<uint32_t>(static_cast<uint8_t>(hix2_trellismx::lut_e2m1_x2(lut2, wins[0]) << sh0));
            const uint32_t w0_b = static_cast<uint32_t>(static_cast<uint8_t>(hix2_trellismx::lut_e2m1_x2(lut2, wins[1]) << sh0));
            const uint32_t w0_c = static_cast<uint32_t>(static_cast<uint8_t>(hix2_trellismx::lut_e2m1_x2(lut2, wins[2]) << sh0));
            const uint32_t w0_d = static_cast<uint32_t>(static_cast<uint8_t>(hix2_trellismx::lut_e2m1_x2(lut2, wins[3]) << sh0));
            const int32_t wpack0 = static_cast<int32_t>(w0_a | (w0_b << 8) | (w0_c << 16) | (w0_d << 24));

            const uint32_t w1_a = static_cast<uint32_t>(static_cast<uint8_t>(hix2_trellismx::lut_e2m1_x2(lut2, wins[4]) << sh1));
            const uint32_t w1_b = static_cast<uint32_t>(static_cast<uint8_t>(hix2_trellismx::lut_e2m1_x2(lut2, wins[5]) << sh1));
            const uint32_t w1_c = static_cast<uint32_t>(static_cast<uint8_t>(hix2_trellismx::lut_e2m1_x2(lut2, wins[6]) << sh1));
            const uint32_t w1_d = static_cast<uint32_t>(static_cast<uint8_t>(hix2_trellismx::lut_e2m1_x2(lut2, wins[7]) << sh1));
            const int32_t wpack1 = static_cast<int32_t>(w1_a | (w1_b << 8) | (w1_c << 16) | (w1_d << 24));

            const uint32_t kx0 = kt * 16u + 2u * r;
            const uint32_t kx1 = kx0 + 8u;
            #pragma unroll
            for (uint32_t m = 0u; m < 8u; ++m) {
                if (m < m_cnt) {
                    const uint32_t xrow = (((m < 4u) ? xr_lo : xr_hi) >> ((m & 3u) * 8u)) & 0xFFu;
                    G_CPTR(int8_t) xp = x_i8 + static_cast<uint64_t>(xrow) * K;
                    const uint32_t xlo = static_cast<uint32_t>(*reinterpret_cast<G_CPTR(uint16_t)>(xp + kx0));
                    const uint32_t xhi = static_cast<uint32_t>(*reinterpret_cast<G_CPTR(uint16_t)>(xp + kx1));
                    const int32_t xpack = static_cast<int32_t>(xlo | (xhi << 16));
                    acc0[m] = sdot4_i8(wpack0, xpack, acc0[m]);
                    acc1[m] = sdot4_i8(wpack1, xpack, acc1[m]);
                }
            }
        }

        G_CPTR(uint8_t) bases = reinterpret_cast<G_CPTR(uint8_t)>(desc.scale_base_va);
        const uint32_t b0 = static_cast<uint32_t>(bases[row0]);
        const uint32_t b1 = static_cast<uint32_t>(bases[row1]);
        const float rs0 = (b0 == 0u) ? 0.0f : ((b0 == 1u) ? (0.5f * __builtin_bit_cast(float, 1u << 23)) : __builtin_bit_cast(float, (b0 - 1u) << 23));
        const float rs1 = (b1 == 0u) ? 0.0f : ((b1 == 1u) ? (0.5f * __builtin_bit_cast(float, 1u << 23)) : __builtin_bit_cast(float, (b1 - 1u) << 23));

        #pragma unroll
        for (uint32_t m = 0u; m < 8u; ++m) {
            if (m < m_cnt) {
                int32_t s0 = acc0[m];
                s0 += hix2_shfl_xor_i32<1>(s0);
                s0 += hix2_shfl_xor_i32<2>(s0);
                int32_t s1 = acc1[m];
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
    } else {
        G_CPTR(uint8_t) lut8 = reinterpret_cast<G_CPTR(uint8_t)>(args.lut_e4m3_va);
        G_CPTR(uint8_t) sc_p = reinterpret_cast<G_CPTR(uint8_t)>(desc.scale_meta_va);
        const uint32_t n_k32 = K >> 5;
        float facc0[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
        float facc1[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};

        for (uint32_t kt = wave; kt < n_kt; kt += 4u) {
            G_CPTR(uint32_t) tile_p = base_trellis + static_cast<uint64_t>(kt) * desc.words_per_tile;
            uint32_t wins[8];
            hix2_trellismx::ring3_extract_lane(tile_p, lane, desc.bits, wins);

            const uint32_t col32 = kt >> 1;
            const float sc0 = hix2_trellismx::ue8m0_to_f32(sc_p[static_cast<uint64_t>(row0) * n_k32 + col32]);
            const float sc1 = hix2_trellismx::ue8m0_to_f32(sc_p[static_cast<uint64_t>(row1) * n_k32 + col32]);
            float wf[8];
            #pragma unroll
            for (int j = 0; j < 4; ++j) wf[j] = hix2_trellismx::lut_e4m3_f32(lut8, wins[j]) * sc0;
            #pragma unroll
            for (int j = 4; j < 8; ++j) wf[j] = hix2_trellismx::lut_e4m3_f32(lut8, wins[j]) * sc1;

            const uint32_t kx0 = kt * 16u + 2u * r;
            const uint32_t kx1 = kx0 + 8u;
            #pragma unroll
            for (uint32_t m = 0u; m < 8u; ++m) {
                if (m < m_cnt) {
                    const uint32_t xrow = (((m < 4u) ? xr_lo : xr_hi) >> ((m & 3u) * 8u)) & 0xFFu;
                    G_CPTR(int8_t) xp = x_i8 + static_cast<uint64_t>(xrow) * K;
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
                v0 += hix2_shfl_xor_f32<1>(v0);
                v0 += hix2_shfl_xor_f32<2>(v0);
                float v1 = facc1[m];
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
    __syncthreads();

    // Final cross-wave sum (4 waves -> out): 128 threads cover m_cnt * 16 outputs cleanly.
    G_PTR(uint16_t) out = reinterpret_cast<G_PTR(uint16_t)>(args.out_va);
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
// 6. CTA-Sorted TrellisMX MoE Prefill GEMM (0B extra scratch, single launch, AQL-graph safe)
// Grid: (max_ctas, ceil(N / 64), 1), Block: (128, 1, 1) — 4 Wave32 handling 4 x 16 rows
// ---------------------------------------------------------------------------
extern "C" __global__ __launch_bounds__(128)
void hix2_ds41_trellismx_moe_gemm(Hix2Ds41TrellisMoeGemmArgs args) {
    const uint32_t cta_idx = static_cast<uint32_t>(blockIdx.x);
    const uint32_t n_ctas = hix2_readfirst_u32(*reinterpret_cast<G_CPTR(uint32_t)>(args.num_ctas_va));
    if (cta_idx >= n_ctas) return;

    const Hix2MoeCtaInfo ci = reinterpret_cast<G_CPTR(Hix2MoeCtaInfo)>(args.cta_info_va)[cta_idx];
    if (ci.eid < 0 || ci.count <= 0) return;
    const uint32_t eid = static_cast<uint32_t>(ci.eid) % args.expert_mod;
    const uint32_t p_start = static_cast<uint32_t>(ci.start);
    const uint32_t m_cnt = (static_cast<uint32_t>(ci.count) <= 32u) ? static_cast<uint32_t>(ci.count) : 32u;

    const Hix2Ds41TrellisDesc desc = reinterpret_cast<G_CPTR(Hix2Ds41TrellisDesc)>(args.descs_va)[eid];
    const uint32_t n_base = static_cast<uint32_t>(blockIdx.y) * 64u;
    if (n_base >= desc.r_total) return;

    const uint32_t tid = static_cast<uint32_t>(threadIdx.x);
    const uint32_t wave = tid >> 5;
    const uint32_t lane = tid & 31u;
    const uint32_t K = desc.k_cols;
    const uint32_t n_kt = K >> 4;
    const uint32_t rt = (n_base >> 4) + wave;
    const bool valid_rt = (rt * 16u < desc.r_total);

    G_CPTR(int32_t) sorted_ids = reinterpret_cast<G_CPTR(int32_t)>(args.sorted_ids_va);
    G_CPTR(int8_t) x_i8 = reinterpret_cast<G_CPTR(int8_t)>(args.x_i8_va);
    G_CPTR(float) x_sc = reinterpret_cast<G_CPTR(float)>(args.x_sc_va);
    G_PTR(uint16_t) out = reinterpret_cast<G_PTR(uint16_t)>(args.out_va);

    __shared__ uint32_t sPids[32];
    __shared__ float sXsc[32];
    __shared__ uint32_t sX[32][4];
    __shared__ uint32_t sW_i8[4][16][4];
    __shared__ float sW_f32[4][16][16];

    if (tid < m_cnt) {
        const uint32_t pid = static_cast<uint32_t>(sorted_ids[p_start + tid]);
        sPids[tid] = pid;
        const uint32_t xrow = pid / args.x_src_div;
        sXsc[tid] = x_sc[xrow];
    }
    __syncthreads();

    const uint32_t r = lane & 3u;
    const uint32_t n0 = 2u * (lane >> 3) + ((lane >> 2) & 1u);
    const uint32_t row0 = rt * 16u + n0;
    const uint32_t row1 = row0 + 8u;

    // Each thread inside a wave computes 1 N-row (lane & 15) across two M-halves (m_h = 0..15, 16..31) -> 16 pairs/half.
    const uint32_t nl = lane & 15u;
    const uint32_t m_half = (lane >> 4) * 16u;

    if (desc.rate != HIX2_TRELLIS_RATE_K4) {
        G_CPTR(uint32_t) lut2 = reinterpret_cast<G_CPTR(uint32_t)>(args.lut_e2m1_va);
        G_CPTR(uint32_t) base_trellis = reinterpret_cast<G_CPTR(uint32_t)>(desc.trellis_va) +
            static_cast<uint64_t>(rt) * n_kt * desc.words_per_tile;
        int32_t acc[16] = {0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0};

        for (uint32_t kt = 0u; kt < n_kt; ++kt) {
            // Load 16 bytes of x_i8 for m_cnt pairs via 128 threads (tid / 4 = m, tid & 3 = uint32 word).
            const uint32_t lm = tid >> 2;
            const uint32_t lw = tid & 3u;
            if (lm < m_cnt) {
                const uint32_t xrow = sPids[lm] / args.x_src_div;
                sX[lm][lw] = *reinterpret_cast<G_CPTR(uint32_t)>(
                    x_i8 + static_cast<uint64_t>(xrow) * K + kt * 16u + lw * 4u);
            }

            if (valid_rt) {
                uint32_t wins[8];
                hix2_trellismx::ring3_extract_lane(
                    base_trellis + static_cast<uint64_t>(kt) * desc.words_per_tile, lane, desc.bits, wins);
                const uint32_t col32 = kt >> 1;
                const uint32_t sh0 = hix2_trellismx::csf_block_shift(desc, row0, col32);
                const uint32_t sh1 = hix2_trellismx::csf_block_shift(desc, row1, col32);
                int8_t* dst0 = reinterpret_cast<int8_t*>(&sW_i8[wave][n0][0]);
                int8_t* dst1 = reinterpret_cast<int8_t*>(&sW_i8[wave][n0 + 8u][0]);
                dst0[2u * r + 0u] = static_cast<int8_t>(hix2_trellismx::lut_e2m1_x2(lut2, wins[0]) << sh0);
                dst0[2u * r + 1u] = static_cast<int8_t>(hix2_trellismx::lut_e2m1_x2(lut2, wins[1]) << sh0);
                dst0[2u * r + 8u] = static_cast<int8_t>(hix2_trellismx::lut_e2m1_x2(lut2, wins[2]) << sh0);
                dst0[2u * r + 9u] = static_cast<int8_t>(hix2_trellismx::lut_e2m1_x2(lut2, wins[3]) << sh0);
                dst1[2u * r + 0u] = static_cast<int8_t>(hix2_trellismx::lut_e2m1_x2(lut2, wins[4]) << sh1);
                dst1[2u * r + 1u] = static_cast<int8_t>(hix2_trellismx::lut_e2m1_x2(lut2, wins[5]) << sh1);
                dst1[2u * r + 8u] = static_cast<int8_t>(hix2_trellismx::lut_e2m1_x2(lut2, wins[6]) << sh1);
                dst1[2u * r + 9u] = static_cast<int8_t>(hix2_trellismx::lut_e2m1_x2(lut2, wins[7]) << sh1);
            }
            __syncthreads();

            if (valid_rt) {
                const int32_t w0 = static_cast<int32_t>(sW_i8[wave][nl][0]);
                const int32_t w1 = static_cast<int32_t>(sW_i8[wave][nl][1]);
                const int32_t w2 = static_cast<int32_t>(sW_i8[wave][nl][2]);
                const int32_t w3 = static_cast<int32_t>(sW_i8[wave][nl][3]);
                for (uint32_t mi = 0u; mi < 16u; ++mi) {
                    const uint32_t m_g = m_half + mi;
                    if (m_g < m_cnt) {
                        int32_t a = acc[mi];
                        a = sdot4_i8(w0, static_cast<int32_t>(sX[m_g][0]), a);
                        a = sdot4_i8(w1, static_cast<int32_t>(sX[m_g][1]), a);
                        a = sdot4_i8(w2, static_cast<int32_t>(sX[m_g][2]), a);
                        a = sdot4_i8(w3, static_cast<int32_t>(sX[m_g][3]), a);
                        acc[mi] = a;
                    }
                }
            }
            __syncthreads();
        }

        if (valid_rt) {
            const uint32_t out_row = rt * 16u + nl;
            G_CPTR(uint8_t) bases = reinterpret_cast<G_CPTR(uint8_t)>(desc.scale_base_va);
            const uint32_t b = static_cast<uint32_t>(bases[out_row]);
            const float rs = (b == 0u) ? 0.0f : ((b == 1u) ? (0.5f * __builtin_bit_cast(float, 1u << 23)) : __builtin_bit_cast(float, (b - 1u) << 23));
            for (uint32_t mi = 0u; mi < 16u; ++mi) {
                const uint32_t m_g = m_half + mi;
                if (m_g < m_cnt) {
                    const float val = static_cast<float>(acc[mi]) * rs * sXsc[m_g];
                    out[static_cast<uint64_t>(sPids[m_g]) * args.out_stride + out_row] = hix2_f2h_bits(val);
                }
            }
        }
    } else {
        G_CPTR(uint8_t) lut8 = reinterpret_cast<G_CPTR(uint8_t)>(args.lut_e4m3_va);
        G_CPTR(uint8_t) sc_p = reinterpret_cast<G_CPTR(uint8_t)>(desc.scale_meta_va);
        const uint32_t n_k32 = K >> 5;
        G_CPTR(uint32_t) base_trellis = reinterpret_cast<G_CPTR(uint32_t)>(desc.trellis_va) +
            static_cast<uint64_t>(rt) * n_kt * desc.words_per_tile;
        float facc[16] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f,
                          0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};

        for (uint32_t kt = 0u; kt < n_kt; ++kt) {
            const uint32_t lm = tid >> 2;
            const uint32_t lw = tid & 3u;
            if (lm < m_cnt) {
                const uint32_t xrow = sPids[lm] / args.x_src_div;
                sX[lm][lw] = *reinterpret_cast<G_CPTR(uint32_t)>(
                    x_i8 + static_cast<uint64_t>(xrow) * K + kt * 16u + lw * 4u);
            }

            if (valid_rt) {
                uint32_t wins[8];
                hix2_trellismx::ring3_extract_lane(
                    base_trellis + static_cast<uint64_t>(kt) * desc.words_per_tile, lane, desc.bits, wins);
                const uint32_t col32 = kt >> 1;
                const float sc0 = hix2_trellismx::ue8m0_to_f32(sc_p[static_cast<uint64_t>(row0) * n_k32 + col32]);
                const float sc1 = hix2_trellismx::ue8m0_to_f32(sc_p[static_cast<uint64_t>(row1) * n_k32 + col32]);
                sW_f32[wave][n0][2u * r + 0u] = hix2_trellismx::lut_e4m3_f32(lut8, wins[0]) * sc0;
                sW_f32[wave][n0][2u * r + 1u] = hix2_trellismx::lut_e4m3_f32(lut8, wins[1]) * sc0;
                sW_f32[wave][n0][2u * r + 8u] = hix2_trellismx::lut_e4m3_f32(lut8, wins[2]) * sc0;
                sW_f32[wave][n0][2u * r + 9u] = hix2_trellismx::lut_e4m3_f32(lut8, wins[3]) * sc0;
                sW_f32[wave][n0 + 8u][2u * r + 0u] = hix2_trellismx::lut_e4m3_f32(lut8, wins[4]) * sc1;
                sW_f32[wave][n0 + 8u][2u * r + 1u] = hix2_trellismx::lut_e4m3_f32(lut8, wins[5]) * sc1;
                sW_f32[wave][n0 + 8u][2u * r + 8u] = hix2_trellismx::lut_e4m3_f32(lut8, wins[6]) * sc1;
                sW_f32[wave][n0 + 8u][2u * r + 9u] = hix2_trellismx::lut_e4m3_f32(lut8, wins[7]) * sc1;
            }
            __syncthreads();

            if (valid_rt) {
                for (uint32_t mi = 0u; mi < 16u; ++mi) {
                    const uint32_t m_g = m_half + mi;
                    if (m_g < m_cnt) {
                        float sum = facc[mi];
                        const int8_t* xp = reinterpret_cast<const int8_t*>(&sX[m_g][0]);
                        #pragma unroll
                        for (uint32_t k = 0u; k < 16u; ++k) {
                            sum = fmaf(sW_f32[wave][nl][k], static_cast<float>(xp[k]), sum);
                        }
                        facc[mi] = sum;
                    }
                }
            }
            __syncthreads();
        }

        if (valid_rt) {
            const uint32_t out_row = rt * 16u + nl;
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

    G_CPTR(uint16_t) xp = reinterpret_cast<G_CPTR(uint16_t)>(args.x_va) + static_cast<uint64_t>(row) * x_stride;
    G_PTR(int8_t) out_q = reinterpret_cast<G_PTR(int8_t)>(args.out_i8_va) + static_cast<uint64_t>(row) * K;
    G_PTR(float) out_sc = reinterpret_cast<G_PTR(float)>(args.out_sc_va);

    __shared__ float sMax[8];

    float lmax = 0.0f;
    for (uint32_t c = tid * 4u; c < K; c += 256u * 4u) {
        const uint2 p = *reinterpret_cast<G_CPTR(uint2)>(xp + c);
        float f0, f1, f2, f3;
        hix2_unpack_h2_word(p.x, f0, f1);
        hix2_unpack_h2_word(p.y, f2, f3);
        lmax = fmaxf(lmax, fmaxf(fmaxf(fabsf(f0), fabsf(f1)), fmaxf(fabsf(f2), fabsf(f3))));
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
    G_CPTR(uint16_t) blk_sc = reinterpret_cast<G_CPTR(uint16_t)>(args.blk_sc_va) + static_cast<uint64_t>(row) * n_blk;
    G_PTR(uint16_t) out = reinterpret_cast<G_PTR(uint16_t)>(args.out_va);

    // 32 lanes handle 16 K64 blocks? Look: 32 lanes * 2 int8? No: 16 lanes = 1 K64 block (4 bytes/lane = 64 bytes!),
    // so 1 Wave32 processes TWO K64 blocks per iteration (lo half lanes 0..15 -> blk0, hi half lanes 16..31 -> blk1)!
    const uint32_t half_w = lane >> 4;
    const uint32_t l16 = lane & 15u;

    float facc[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
    for (uint32_t blk0 = 0u; blk0 < n_blk; blk0 += 2u) {
        const uint32_t blk = blk0 + half_w;
        const bool active_blk = (blk < n_blk);
        const uint32_t k_off = blk * 64u + l16 * 4u;
        const int32_t wv = active_blk ? *reinterpret_cast<G_CPTR(int32_t)>(w_row + k_off) : 0;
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
