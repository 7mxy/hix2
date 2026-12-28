// HIX2-KIR: Hy4.1-Flash Compressed Indexer (compress_ratio=4, FP32 gated pool,
// 16-head ReLU-weighted scoring, causal top-511 prior groups + own-group expansion).
// 100% HIX2-KIR: Wave32, zero #ifdef HIX2_RDNA*, zero raw ISA, zero flat_load_/flat_store_.

#include "hix2_abi.h"
#include "hix2_common.h"
#include "hix2_kir_math.h"
#include "hix2_kir_mma.h"
#include "hix2_kir_reduce.h"

// FP32 gated pooling of `compress_ratio` token keys -> one compressed group key [head_dim].
//   values[r] = W_val @ token_k[r], gates[r] = W_gate @ token_k[r] + intra_group_ape[r]
//   pooled = sum_r (values[r] * softmax_r(gates[r]))
//   out = key_norm(pooled)
// Grid: (n_groups, 1, 1), Block: (128, 1, 1) (1 thread per head_dim channel, fixed ratio=4)
extern "C" __global__ __launch_bounds__(128)
void hix2_hy41_indexer_pool_gated(Hix2Hy41IndexerArgs a) {
    const uint32_t g = static_cast<uint32_t>(blockIdx.x);
    if (g >= a.n_groups) return;
    const uint32_t d = static_cast<uint32_t>(threadIdx.x);
    const uint32_t wave = d >> 5;
    const uint32_t lane = d & 31u;
    const uint32_t D = a.head_dim;
    const uint32_t R = a.compress_ratio;
    if (R == 0u || R > 4u || d >= D) return;

    __shared__ float s_tk[4][129];
    __shared__ float s_red[4];
    __shared__ float s_rstd;

    G_CPTR(uint16_t) tk_base = reinterpret_cast<G_CPTR(uint16_t)>(a.token_k_va) +
        static_cast<uint64_t>(g) * R * D;
    for (uint32_t r = 0u; r < R && r < 4u; ++r) {
        s_tk[r][d] = hix2_kir::f16_bits_to_f32(tk_base[static_cast<uint64_t>(r) * D + d]);
    }
    __syncthreads();

    G_CPTR(float) wv_row = reinterpret_cast<G_CPTR(float)>(a.val_proj_f32_va) + static_cast<uint64_t>(d) * D;
    G_CPTR(float) wg_row = reinterpret_cast<G_CPTR(float)>(a.gate_proj_f32_va) + static_cast<uint64_t>(d) * D;
    G_CPTR(float) ape = reinterpret_cast<G_CPTR(float)>(a.ape_f32_va);
    G_CPTR(float) knorm = reinterpret_cast<G_CPTR(float)>(a.key_norm_f32_va);

    // Compute per-slot value & gate in scalars (fixed R=4 avoids dynamic array / v_movrel).
    float v0 = 0.0f, v1 = 0.0f, v2 = 0.0f, v3 = 0.0f;
    float g0 = ape[d], g1 = (R > 1u) ? ape[D + d] : -3.402823466e+38f;
    float g2 = (R > 2u) ? ape[2u * D + d] : -3.402823466e+38f;
    float g3 = (R > 3u) ? ape[3u * D + d] : -3.402823466e+38f;

    for (uint32_t k = 0u; k < D; ++k) {
        const float wvk = wv_row[k];
        const float wgk = wg_row[k];
        if (R > 0u) { const float x = s_tk[0][k]; v0 = fmaf(wvk, x, v0); g0 = fmaf(wgk, x, g0); }
        if (R > 1u) { const float x = s_tk[1][k]; v1 = fmaf(wvk, x, v1); g1 = fmaf(wgk, x, g1); }
        if (R > 2u) { const float x = s_tk[2][k]; v2 = fmaf(wvk, x, v2); g2 = fmaf(wgk, x, g2); }
        if (R > 3u) { const float x = s_tk[3][k]; v3 = fmaf(wvk, x, v3); g3 = fmaf(wgk, x, g3); }
    }

    const float gmax = fmaxf(fmaxf(g0, g1), fmaxf(g2, g3));
    const float e0 = (R > 0u) ? hw_exp2_f32((g0 - gmax) * hix2_kir::kLog2e) : 0.0f;
    const float e1 = (R > 1u) ? hw_exp2_f32((g1 - gmax) * hix2_kir::kLog2e) : 0.0f;
    const float e2 = (R > 2u) ? hw_exp2_f32((g2 - gmax) * hix2_kir::kLog2e) : 0.0f;
    const float e3 = (R > 3u) ? hw_exp2_f32((g3 - gmax) * hix2_kir::kLog2e) : 0.0f;
    const float inv_s = 1.0f / (e0 + e1 + e2 + e3);
    const float pooled = (v0 * e0 + v1 * e1 + v2 * e2 + v3 * e3) * inv_s;

    const float w_sq = hix2_kir::wave_sum_f32(pooled * pooled);
    if (lane == 0u) s_red[wave] = w_sq;
    __syncthreads();
    if (d == 0u) {
        const float tot = s_red[0] + s_red[1] + s_red[2] + s_red[3];
        s_rstd = rsqrtf(tot / static_cast<float>(D) + a.eps);
    }
    __syncthreads();

    G_PTR(uint16_t) out = reinterpret_cast<G_PTR(uint16_t)>(a.k_grp_va) + static_cast<uint64_t>(g) * D;
    out[d] = hix2_kir::f32_to_f16_bits_rn(pooled * s_rstd * knorm[d]);
}

// 16-head ReLU-weighted compressed group scoring:
//   score[m, g] = sum_h (head_w[m, h] * scale) * ReLU(dot(q_idx[m, h, :], k_grp[g, :]))
// Grid: ((n_groups + 3) / 4, m_tokens, 1), Block: (128, 1, 1)
extern "C" __global__ __launch_bounds__(128)
void hix2_hy41_indexer_score_16h(Hix2Hy41IndexerArgs a) {
    const uint32_t tid = static_cast<uint32_t>(threadIdx.x);
    const uint32_t wave = tid >> 5;
    const uint32_t lane = tid & 31u;
    const uint32_t g = static_cast<uint32_t>(blockIdx.x) * 4u + wave;
    const uint32_t m = static_cast<uint32_t>(blockIdx.y);
    if (m >= a.m_tokens) return;

    const uint32_t D = a.head_dim;
    const uint32_t H = a.n_heads;
    const uint32_t q_pos = a.query_pos_base + m;
    const uint32_t own_grp = q_pos / a.compress_ratio;
    G_PTR(float) scores = reinterpret_cast<G_PTR(float)>(a.scores_f32_va) + static_cast<uint64_t>(m) * a.n_groups;
    const float scale = rsqrtf(static_cast<float>(H)) * rsqrtf(static_cast<float>(D));
    G_CPTR(uint16_t) q_base = reinterpret_cast<G_CPTR(uint16_t)>(a.q_idx_va) + static_cast<uint64_t>(m) * H * D;
    G_CPTR(uint16_t) hw = reinterpret_cast<G_CPTR(uint16_t)>(a.head_w_va) + static_cast<uint64_t>(m) * H;

    // Fast Wave32 path for D=128, H<=16: cooperatively stage q_idx + head_w*scale once in LDS
    // (before any divergent early exit), load k_grp[g] ONCE per lane via uint2 (16x fewer global
    // key loads), and compute inner products with packed v_dot2_f32_f16 (kir_dot2_f16).
    const bool fast_d128 = (D == 128u) && (H <= 16u) &&
        ((a.k_grp_va & 7ull) == 0ull) && ((a.q_idx_va & 15ull) == 0ull);
    if (fast_d128) {
        __shared__ __attribute__((aligned(16))) uint32_t s_q[16][64];
        __shared__ float s_hw[16];

        const uint32_t total_q4 = H * 16u;  // 16 uint4s (128 f16) per head
        G_CPTR(uint4) q4_g = reinterpret_cast<G_CPTR(uint4)>(q_base);
        uint4* sq4 = reinterpret_cast<uint4*>(&s_q[0][0]);
        for (uint32_t idx = tid; idx < total_q4; idx += 128u) {
            sq4[idx] = q4_g[idx];
        }
        if (tid < H) {
            s_hw[tid] = hix2_kir::f16_bits_to_f32(hw[tid]) * scale;
        }
        __syncthreads();

        if (g >= a.n_groups) return;
        if (g >= own_grp) {
            if (lane == 0u) scores[g] = -3.402823466e+38f;
            return;
        }

        G_CPTR(uint2) kg_v2 = reinterpret_cast<G_CPTR(uint2)>(
            reinterpret_cast<G_CPTR(uint16_t)>(a.k_grp_va) + static_cast<uint64_t>(g) * 128u);
        const uint2 kg = kg_v2[lane];
        float total = 0.0f;
        for (uint32_t h = 0u; h < H; ++h) {
            const uint2 qv = *reinterpret_cast<const uint2*>(&s_q[h][lane * 2u]);
            float dot = hix2_kir::kir_dot2_f16(qv.x, kg.x, 0.0f);
            dot = hix2_kir::kir_dot2_f16(qv.y, kg.y, dot);
            dot = hix2_kir::wave_sum_f32(dot);
            if (lane == 0u) {
                const float r = (dot > 0.0f) ? dot : 0.0f;
                total = fmaf(s_hw[h], r, total);
            }
        }
        if (lane == 0u) scores[g] = total;
        return;
    }

    if (g >= a.n_groups) return;
    if (g >= own_grp) {
        if (lane == 0u) scores[g] = -3.402823466e+38f;
        return;
    }

    G_CPTR(uint16_t) kg = reinterpret_cast<G_CPTR(uint16_t)>(a.k_grp_va) + static_cast<uint64_t>(g) * D;
    float total = 0.0f;
    for (uint32_t h = 0u; h < H; ++h) {
        G_CPTR(uint16_t) qh = q_base + static_cast<uint64_t>(h) * D;
        float dot = 0.0f;
        for (uint32_t d = lane; d < D; d += 32u) {
            dot = fmaf(hix2_kir::f16_bits_to_f32(qh[d]), hix2_kir::f16_bits_to_f32(kg[d]), dot);
        }
        dot = hix2_kir::wave_sum_f32(dot);
        if (lane == 0u) {
            const float r = (dot > 0.0f) ? dot : 0.0f;
            total = fmaf(hix2_kir::f16_bits_to_f32(hw[h]) * scale, r, total);
        }
    }
    if (lane == 0u) scores[g] = total;
}

// 2D Tiled 16-head ReLU-weighted compressed group scoring (BM=64 queries x BG=64 groups, 4x4/thread).
// Outer loop over h=0..15; loads k_grp[g0..g0+63] into registers/LDS, computes 64x64 dot2_f16 outer
// product per head with ZERO bank conflicts (ds_read_b128) and ZERO wave_sum_f32!
// Grid: ((n_groups + 63) / 64, (m_tokens + 63) / 64, 1), Block: (256, 1, 1)
extern "C" __global__ __launch_bounds__(256)
void hix2_hy41_indexer_score_16h_bm16(Hix2Hy41IndexerArgs a) {
    const uint32_t tid = static_cast<uint32_t>(threadIdx.x);
    const uint32_t tm = tid >> 4;   // 0..15 (rows tm*4..tm*4+3)
    const uint32_t tg = tid & 15u;  // 0..15 (groups tg*4..tg*4+3)
    const uint32_t g0 = static_cast<uint32_t>(blockIdx.x) * 64u;
    const uint32_t m0 = static_cast<uint32_t>(blockIdx.y) * 64u;
    const uint32_t D = a.head_dim;
    const uint32_t H = a.n_heads;
    if (D != 128u || H > 16u) return;

    // Early out if entire 64x64 tile is strictly masked (all g >= max own_grp in tile).
    const uint32_t max_own_grp = (a.query_pos_base + m0 + 63u) / a.compress_ratio;
    if (g0 >= max_own_grp) {
        G_PTR(float) sc_base = reinterpret_cast<G_PTR(float)>(a.scores_f32_va);
        #pragma unroll
        for (uint32_t i = 0u; i < 4u; ++i) {
            const uint32_t gm = m0 + tm * 4u + i;
            if (gm >= a.m_tokens) continue;
            #pragma unroll
            for (uint32_t j = 0u; j < 4u; ++j) {
                const uint32_t gg = g0 + tg * 4u + j;
                if (gg < a.n_groups) sc_base[static_cast<uint64_t>(gm) * a.n_groups + gg] = -3.402823466e+38f;
            }
        }
        return;
    }

    const float scale = rsqrtf(static_cast<float>(H)) * rsqrtf(static_cast<float>(D));
    __shared__ __attribute__((aligned(16))) uint32_t s_q[8][64];
    __shared__ __attribute__((aligned(16))) uint32_t s_k[8][64];
    __shared__ float s_qsc[64];
    __shared__ float s_ksc[64];
    __shared__ float s_hw[64][16];

    auto pack_i8x4 = [](float v0, float v1, float v2, float v3, float inv_sc) -> uint32_t {
        const int32_t q0 = static_cast<int32_t>(fminf(fmaxf(rintf(v0 * inv_sc), -127.0f), 127.0f));
        const int32_t q1 = static_cast<int32_t>(fminf(fmaxf(rintf(v1 * inv_sc), -127.0f), 127.0f));
        const int32_t q2 = static_cast<int32_t>(fminf(fmaxf(rintf(v2 * inv_sc), -127.0f), 127.0f));
        const int32_t q3 = static_cast<int32_t>(fminf(fmaxf(rintf(v3 * inv_sc), -127.0f), 127.0f));
        return (static_cast<uint32_t>(q0) & 0xFFu) |
               ((static_cast<uint32_t>(q1) & 0xFFu) << 8) |
               ((static_cast<uint32_t>(q2) & 0xFFu) << 16) |
               ((static_cast<uint32_t>(q3) & 0xFFu) << 24);
    };

    // Load head_w[m0..m0+63, 0..H-1].
    G_CPTR(uint16_t) hw_base = reinterpret_cast<G_CPTR(uint16_t)>(a.head_w_va);
    for (uint32_t idx = tid; idx < 64u * H; idx += 256u) {
        const uint32_t rm = idx / H;
        const uint32_t hh = idx % H;
        const uint32_t gm = m0 + rm;
        s_hw[rm][hh] = (gm < a.m_tokens)
            ? (hix2_kir::f16_bits_to_f32(hw_base[static_cast<uint64_t>(gm) * H + hh]) * scale)
            : 0.0f;
    }

    float total[4][4];
    #pragma unroll
    for (uint32_t i = 0u; i < 4u; ++i) {
        #pragma unroll
        for (uint32_t j = 0u; j < 4u; ++j) total[i][j] = 0.0f;
    }

    const uint32_t r_ld = tid >> 2;   // 0..63
    const uint32_t kq_ld = tid & 3u;  // 0..3 (8 elems = 1 uint4 per sub-tile)
    const uint32_t gm_ld = m0 + r_ld;
    const uint32_t gg_ld = g0 + r_ld;
    G_CPTR(uint4) q_v4 = reinterpret_cast<G_CPTR(uint4)>(a.q_idx_va);
    G_CPTR(uint4) k_v4 = reinterpret_cast<G_CPTR(uint4)>(a.k_grp_va);

    #pragma unroll 1
    for (uint32_t h = 0u; h < H; ++h) {
        float dot[4][4];
        #pragma unroll
        for (uint32_t i = 0u; i < 4u; ++i) {
            #pragma unroll
            for (uint32_t j = 0u; j < 4u; ++j) dot[i][j] = 0.0f;
        }
        // D=128 = 4 sub-tiles of 32 f16 -> in-tile warp-4 INT8 quant + sdot4!
        #pragma unroll 1
        for (uint32_t sub = 0u; sub < 4u; ++sub) {
            const uint32_t kv = (sub << 2) + kq_ld;
            float qf[8] = {0.f,0.f,0.f,0.f,0.f,0.f,0.f,0.f};
            float kf[8] = {0.f,0.f,0.f,0.f,0.f,0.f,0.f,0.f};
            float qmax = 0.0f, kmax = 0.0f;
            if (gm_ld < a.m_tokens) {
                const uint4 qv = q_v4[(static_cast<uint64_t>(gm_ld) * H + h) * 16u + kv];
                const uint32_t qw[4] = { qv.x, qv.y, qv.z, qv.w };
                #pragma unroll
                for (uint32_t i = 0u; i < 4u; ++i) {
                    qf[2u*i+0u] = hix2_kir::f16_bits_to_f32(static_cast<uint16_t>(qw[i] & 0xFFFFu));
                    qf[2u*i+1u] = hix2_kir::f16_bits_to_f32(static_cast<uint16_t>(qw[i] >> 16));
                    qmax = fmaxf(qmax, fmaxf(fabsf(qf[2u*i+0u]), fabsf(qf[2u*i+1u])));
                }
            }
            if (gg_ld < a.n_groups) {
                const uint4 kv4 = k_v4[static_cast<uint64_t>(gg_ld) * 16u + kv];
                const uint32_t kw[4] = { kv4.x, kv4.y, kv4.z, kv4.w };
                #pragma unroll
                for (uint32_t i = 0u; i < 4u; ++i) {
                    kf[2u*i+0u] = hix2_kir::f16_bits_to_f32(static_cast<uint16_t>(kw[i] & 0xFFFFu));
                    kf[2u*i+1u] = hix2_kir::f16_bits_to_f32(static_cast<uint16_t>(kw[i] >> 16));
                    kmax = fmaxf(kmax, fmaxf(fabsf(kf[2u*i+0u]), fabsf(kf[2u*i+1u])));
                }
            }
            qmax = fmaxf(qmax, hix2_shfl_xor_f32<2>(qmax));
            qmax = fmaxf(qmax, hix2_shfl_xor_f32<1>(qmax));
            kmax = fmaxf(kmax, hix2_shfl_xor_f32<2>(kmax));
            kmax = fmaxf(kmax, hix2_shfl_xor_f32<1>(kmax));
            const float qsc = (qmax > 0.0f) ? (qmax * (1.0f / 127.0f)) : 0.0f;
            const float ksc = (kmax > 0.0f) ? (kmax * (1.0f / 127.0f)) : 0.0f;
            const float qinv = (qsc > 0.0f) ? (1.0f / qsc) : 0.0f;
            const float kinv = (ksc > 0.0f) ? (1.0f / ksc) : 0.0f;
            s_q[kq_ld * 2u + 0u][r_ld] = (qinv > 0.0f) ? pack_i8x4(qf[0], qf[1], qf[2], qf[3], qinv) : 0u;
            s_q[kq_ld * 2u + 1u][r_ld] = (qinv > 0.0f) ? pack_i8x4(qf[4], qf[5], qf[6], qf[7], qinv) : 0u;
            s_k[kq_ld * 2u + 0u][r_ld] = (kinv > 0.0f) ? pack_i8x4(kf[0], kf[1], kf[2], kf[3], kinv) : 0u;
            s_k[kq_ld * 2u + 1u][r_ld] = (kinv > 0.0f) ? pack_i8x4(kf[4], kf[5], kf[6], kf[7], kinv) : 0u;
            if (kq_ld == 0u) { s_qsc[r_ld] = qsc; s_ksc[r_ld] = ksc; }
            __syncthreads();

            int32_t di[4][4];
            #pragma unroll
            for (uint32_t i = 0u; i < 4u; ++i) {
                #pragma unroll
                for (uint32_t j = 0u; j < 4u; ++j) di[i][j] = 0;
            }
            #pragma unroll 1
            for (uint32_t kp = 0u; kp < 8u; ++kp) {
                const uint4 qx = *reinterpret_cast<const uint4*>(&s_q[kp][tm * 4u]);
                const uint4 kx = *reinterpret_cast<const uint4*>(&s_k[kp][tg * 4u]);
                di[0][0] = hix2_kir::kir_dot4_i8(qx.x, kx.x, di[0][0]);
                di[0][1] = hix2_kir::kir_dot4_i8(qx.x, kx.y, di[0][1]);
                di[0][2] = hix2_kir::kir_dot4_i8(qx.x, kx.z, di[0][2]);
                di[0][3] = hix2_kir::kir_dot4_i8(qx.x, kx.w, di[0][3]);
                di[1][0] = hix2_kir::kir_dot4_i8(qx.y, kx.x, di[1][0]);
                di[1][1] = hix2_kir::kir_dot4_i8(qx.y, kx.y, di[1][1]);
                di[1][2] = hix2_kir::kir_dot4_i8(qx.y, kx.z, di[1][2]);
                di[1][3] = hix2_kir::kir_dot4_i8(qx.y, kx.w, di[1][3]);
                di[2][0] = hix2_kir::kir_dot4_i8(qx.z, kx.x, di[2][0]);
                di[2][1] = hix2_kir::kir_dot4_i8(qx.z, kx.y, di[2][1]);
                di[2][2] = hix2_kir::kir_dot4_i8(qx.z, kx.z, di[2][2]);
                di[2][3] = hix2_kir::kir_dot4_i8(qx.z, kx.w, di[2][3]);
                di[3][0] = hix2_kir::kir_dot4_i8(qx.w, kx.x, di[3][0]);
                di[3][1] = hix2_kir::kir_dot4_i8(qx.w, kx.y, di[3][1]);
                di[3][2] = hix2_kir::kir_dot4_i8(qx.w, kx.z, di[3][2]);
                di[3][3] = hix2_kir::kir_dot4_i8(qx.w, kx.w, di[3][3]);
            }
            #pragma unroll
            for (uint32_t i = 0u; i < 4u; ++i) {
                const float sq = s_qsc[tm * 4u + i];
                #pragma unroll
                for (uint32_t j = 0u; j < 4u; ++j) {
                    dot[i][j] = fmaf(static_cast<float>(di[i][j]), sq * s_ksc[tg * 4u + j], dot[i][j]);
                }
            }
            __syncthreads();
        }
        #pragma unroll
        for (uint32_t i = 0u; i < 4u; ++i) {
            const float hw_v = s_hw[tm * 4u + i][h];
            #pragma unroll
            for (uint32_t j = 0u; j < 4u; ++j) {
                const float r = (dot[i][j] > 0.0f) ? dot[i][j] : 0.0f;
                total[i][j] = fmaf(hw_v, r, total[i][j]);
            }
        }
    }

    G_PTR(float) sc_base = reinterpret_cast<G_PTR(float)>(a.scores_f32_va);
    #pragma unroll
    for (uint32_t i = 0u; i < 4u; ++i) {
        const uint32_t gm = m0 + tm * 4u + i;
        if (gm >= a.m_tokens) continue;
        const uint32_t own_grp = (a.query_pos_base + gm) / a.compress_ratio;
        G_PTR(float) sc_row = sc_base + static_cast<uint64_t>(gm) * a.n_groups;
        #pragma unroll
        for (uint32_t j = 0u; j < 4u; ++j) {
            const uint32_t gg = g0 + tg * 4u + j;
            if (gg < a.n_groups) {
                sc_row[gg] = (gg < own_grp) ? total[i][j] : -3.402823466e+38f;
            }
        }
    }
}

// Causal group top-k selection (prior groups < own_group) expanded to token indices,
// unconditionally appending all causal tokens in own_group (-1 padded to group_topk * ratio).
// Exact 4-pass 256-bin IEEE-754 order-preserving radix select: O(5 * n_groups) scans
// instead of O(511 * n_groups) (~102x fewer global reads at 262K!), deterministic tie-breaks.
// Grid: (m_tokens, 1, 1), Block: (256, 1, 1)
extern "C" __global__ __launch_bounds__(256)
void hix2_hy41_indexer_select_groups(Hix2Hy41IndexerArgs a) {
    const uint32_t m = static_cast<uint32_t>(blockIdx.x);
    if (m >= a.m_tokens) return;
    const uint32_t tid = static_cast<uint32_t>(threadIdx.x);

    const uint32_t q_pos = a.query_pos_base + m;
    const uint32_t own_grp = q_pos / a.compress_ratio;
    const uint32_t prior_k = (a.group_topk > 0u) ? (a.group_topk - 1u) : 0u;
    const uint32_t budget = a.group_topk * a.compress_ratio;
    const uint32_t valid_prior = (own_grp < a.n_groups) ? own_grp : a.n_groups;

    __shared__ uint32_t s_hist[4][256];
    __shared__ uint32_t s_sel_key[512];
    __shared__ uint32_t s_sel_grp[512];
    __shared__ uint32_t s_tie_flag[256];
    __shared__ uint32_t s_prefix;
    __shared__ uint32_t s_rem;
    __shared__ uint32_t s_emit;

    G_CPTR(float) scores = reinterpret_cast<G_CPTR(float)>(a.scores_f32_va) + static_cast<uint64_t>(m) * a.n_groups;
    G_PTR(int32_t) out = reinterpret_cast<G_PTR(int32_t)>(a.out_idx_i32_va) + static_cast<uint64_t>(m) * budget;

    const uint32_t cap_picks = (prior_k < 512u) ? prior_k : 512u;
    const uint32_t picks = (cap_picks < valid_prior) ? cap_picks : valid_prior;
    if (picks > 0u && valid_prior <= cap_picks) {
        // Fast path: every prior group fits in budget — deterministic ascending group order.
        for (uint32_t g = tid; g < valid_prior; g += 256u) {
            const uint32_t base_tok = g * a.compress_ratio;
            for (uint32_t r = 0u; r < a.compress_ratio; ++r) {
                out[g * a.compress_ratio + r] = static_cast<int32_t>(base_tok + r);
            }
        }
    } else if (picks > 0u) {
        auto score_to_key = [](float s) -> uint32_t {
            uint32_t bits = __float_as_uint(s);
            // Integer NaN guard (immune to -ffast-math / -Wnan-infinity-disabled).
            if (((bits & 0x7F800000u) == 0x7F800000u) && ((bits & 0x007FFFFFu) != 0u)) {
                bits = 0xFF7FFFFFu;  // -FLT_MAX
            }
            return (bits & 0x80000000u) ? ~bits : (bits ^ 0x80000000u);
        };
        const uint32_t hbank = (tid >> 5) & 3u;
        const bool aligned_f4 = ((a.scores_f32_va & 15ull) == 0ull) && ((a.n_groups & 3u) == 0u);
        const uint32_t vp4 = valid_prior >> 2;

        if (tid == 0u) {
            s_prefix = 0u;
            s_rem = picks;
            s_emit = 0u;
        }
        __syncthreads();

        uint32_t mask = 0u;
        for (int shift = 24; shift >= 0; shift -= 8) {
            s_hist[0][tid] = 0u;
            s_hist[1][tid] = 0u;
            s_hist[2][tid] = 0u;
            s_hist[3][tid] = 0u;
            __syncthreads();
            const uint32_t pref = s_prefix;
            if (aligned_f4) {
                G_CPTR(float4) sf4 = reinterpret_cast<G_CPTR(float4)>(scores);
                for (uint32_t g4 = tid; g4 < vp4; g4 += 256u) {
                    const float4 v = sf4[g4];
                    const uint32_t k0 = score_to_key(v.x);
                    const uint32_t k1 = score_to_key(v.y);
                    const uint32_t k2 = score_to_key(v.z);
                    const uint32_t k3 = score_to_key(v.w);
                    if ((k0 & mask) == pref) atomicAdd(&s_hist[hbank][(k0 >> shift) & 0xFFu], 1u);
                    if ((k1 & mask) == pref) atomicAdd(&s_hist[hbank][(k1 >> shift) & 0xFFu], 1u);
                    if ((k2 & mask) == pref) atomicAdd(&s_hist[hbank][(k2 >> shift) & 0xFFu], 1u);
                    if ((k3 & mask) == pref) atomicAdd(&s_hist[hbank][(k3 >> shift) & 0xFFu], 1u);
                }
                for (uint32_t g = (vp4 << 2) + tid; g < valid_prior; g += 256u) {
                    const uint32_t key = score_to_key(scores[g]);
                    if ((key & mask) == pref) atomicAdd(&s_hist[hbank][(key >> shift) & 0xFFu], 1u);
                }
            } else {
                for (uint32_t g = tid; g < valid_prior; g += 256u) {
                    const uint32_t key = score_to_key(scores[g]);
                    if ((key & mask) == pref) {
                        atomicAdd(&s_hist[hbank][(key >> shift) & 0xFFu], 1u);
                    }
                }
            }
            __syncthreads();
            s_hist[0][tid] = s_hist[0][tid] + s_hist[1][tid] + s_hist[2][tid] + s_hist[3][tid];
            __syncthreads();
            if (tid == 0u) {
                uint32_t acc = 0u;
                uint32_t chosen = 0u;
                const uint32_t rem = s_rem;
                for (int b = 255; b >= 0; --b) {
                    const uint32_t c = s_hist[0][b];
                    if (acc + c >= rem) {
                        chosen = static_cast<uint32_t>(b);
                        s_rem = rem - acc;
                        break;
                    }
                    acc += c;
                }
                s_prefix = pref | (chosen << shift);
            }
            mask |= (0xFFu << shift);
            __syncthreads();
        }

        const uint32_t thresh_key = s_prefix;
        // Pass 1: gather ALL strictly greater groups (guaranteed <= picks - 1) into LDS.
        if (aligned_f4) {
            G_CPTR(float4) sf4 = reinterpret_cast<G_CPTR(float4)>(scores);
            for (uint32_t g4 = tid; g4 < vp4; g4 += 256u) {
                const float4 v = sf4[g4];
                const uint32_t k0 = score_to_key(v.x);
                const uint32_t k1 = score_to_key(v.y);
                const uint32_t k2 = score_to_key(v.z);
                const uint32_t k3 = score_to_key(v.w);
                const uint32_t gb = g4 << 2;
                if (k0 > thresh_key) { const uint32_t sl = atomicAdd(&s_emit, 1u); if (sl < picks) { s_sel_key[sl] = k0; s_sel_grp[sl] = gb + 0u; } }
                if (k1 > thresh_key) { const uint32_t sl = atomicAdd(&s_emit, 1u); if (sl < picks) { s_sel_key[sl] = k1; s_sel_grp[sl] = gb + 1u; } }
                if (k2 > thresh_key) { const uint32_t sl = atomicAdd(&s_emit, 1u); if (sl < picks) { s_sel_key[sl] = k2; s_sel_grp[sl] = gb + 2u; } }
                if (k3 > thresh_key) { const uint32_t sl = atomicAdd(&s_emit, 1u); if (sl < picks) { s_sel_key[sl] = k3; s_sel_grp[sl] = gb + 3u; } }
            }
            for (uint32_t g = (vp4 << 2) + tid; g < valid_prior; g += 256u) {
                const uint32_t k = score_to_key(scores[g]);
                if (k > thresh_key) {
                    const uint32_t slot = atomicAdd(&s_emit, 1u);
                    if (slot < picks) { s_sel_key[slot] = k; s_sel_grp[slot] = g; }
                }
            }
        } else {
            for (uint32_t g = tid; g < valid_prior; g += 256u) {
                const uint32_t k = score_to_key(scores[g]);
                if (k > thresh_key) {
                    const uint32_t slot = atomicAdd(&s_emit, 1u);
                    if (slot < picks) {
                        s_sel_key[slot] = k;
                        s_sel_grp[slot] = g;
                    }
                }
            }
        }
        __syncthreads();
        // Pass 2: parallel chunked deterministic ascending-index fill for ties == thresh_key.
        if (s_emit < picks) {
            for (uint32_t base = 0u; base < valid_prior && s_emit < picks; base += 256u) {
                const uint32_t g = base + tid;
                const uint32_t is_tie = (g < valid_prior && score_to_key(scores[g]) == thresh_key) ? 1u : 0u;
                s_tie_flag[tid] = is_tie;
                __syncthreads();
                if (tid == 0u) {
                    uint32_t emit = s_emit;
                    for (uint32_t j = 0u; j < 256u && emit < picks; ++j) {
                        if (s_tie_flag[j] != 0u) {
                            s_sel_key[emit] = thresh_key;
                            s_sel_grp[emit] = base + j;
                            ++emit;
                        }
                    }
                    s_emit = emit;
                }
                __syncthreads();
            }
        }

        // Pad LDS tail to 512 with sentinel (key=0, grp=0xFFFFFFFF) for bitonic sort.
        for (uint32_t i = tid; i < 512u; i += 256u) {
            if (i >= picks) {
                s_sel_key[i] = 0u;
                s_sel_grp[i] = 0xFFFFFFFFu;
            }
        }
        __syncthreads();

        // Deterministic bitonic sort in LDS (bitshift indexing — zero integer div/mod).
        for (uint32_t size = 2u; size <= 512u; size <<= 1) {
            for (uint32_t stride = size >> 1; stride > 0u; stride >>= 1) {
                const uint32_t i = tid;
                const uint32_t low = i & (stride - 1u);
                const uint32_t pos = ((i - low) << 1) + low;
                const uint32_t ixj = pos + stride;
                const bool desc = ((pos & size) == 0u);
                const uint32_t ka = s_sel_key[pos], ga = s_sel_grp[pos];
                const uint32_t kb = s_sel_key[ixj], gb = s_sel_grp[ixj];
                const bool a_before_b = (ka > kb) || (ka == kb && ga < gb);
                const bool do_swap = desc ? !a_before_b : a_before_b;
                if (do_swap) {
                    s_sel_key[pos] = kb; s_sel_grp[pos] = gb;
                    s_sel_key[ixj] = ka; s_sel_grp[ixj] = ga;
                }
                __syncthreads();
            }
        }

        // Emit sorted groups deterministically into out[].
        for (uint32_t i = tid; i < picks; i += 256u) {
            const uint32_t base_tok = s_sel_grp[i] * a.compress_ratio;
            for (uint32_t r = 0u; r < a.compress_ratio; ++r) {
                out[i * a.compress_ratio + r] = static_cast<int32_t>(base_tok + r);
            }
        }
        __syncthreads();
    }

    // Pad unused prior slots with -1.
    for (uint32_t idx = picks * a.compress_ratio + tid; idx < prior_k * a.compress_ratio; idx += 256u) {
        out[idx] = -1;
    }
    // Always append causal tokens in query's own group.
    if (tid < a.compress_ratio) {
        const uint32_t tok = own_grp * a.compress_ratio + tid;
        out[prior_k * a.compress_ratio + tid] = (tok <= q_pos) ? static_cast<int32_t>(tok) : -1;
    }
}
