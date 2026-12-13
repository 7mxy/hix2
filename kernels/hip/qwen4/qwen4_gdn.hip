#include "hix2_abi.h"
#include "hix2_common.h"
#include "hix2_conv2d.h"
#include "hix2_hi2_v5.h"
#include "hix2_qwen4.h"

#define block_sum_128 hix2_block_sum_128_f32

extern "C" __global__ __launch_bounds__(256)
void hix2_qwen4_gdn_conv_silu_f16(Hix2Qwen4GdnConvSiluArgs args) {
    const uint32_t c = static_cast<uint32_t>(blockIdx.x) * 256u + static_cast<uint32_t>(threadIdx.x);
    if (c >= args.channels || args.kernel_size != 4u) return;

    const uint32_t C = args.channels;
    const uint32_t M = args.m_tokens;
    G_PTR(uint16_t) qkv = reinterpret_cast<G_PTR(uint16_t)>(args.qkv_io_va);
    G_CPTR(uint16_t) cw = reinterpret_cast<G_CPTR(uint16_t)>(args.conv_w_va) + static_cast<uint64_t>(c) * 4u;
    G_PTR(uint16_t) st = reinterpret_cast<G_PTR(uint16_t)>(args.conv_state_io_va) + static_cast<uint64_t>(c) * 3u;

    const float w0 = hix2_h_bits2f(cw[0]);
    const float w1 = hix2_h_bits2f(cw[1]);
    const float w2 = hix2_h_bits2f(cw[2]);
    const float w3 = hix2_h_bits2f(cw[3]);

    uint16_t h0 = st[0];
    uint16_t h1 = st[1];
    uint16_t h2 = st[2];

    for (uint32_t t = 0u; t < M; ++t) {
        const uint64_t idx = static_cast<uint64_t>(t) * C + c;
        const uint16_t x_b = qkv[idx];
        const float y = w0 * hix2_h_bits2f(h0) + w1 * hix2_h_bits2f(h1) +
                        w2 * hix2_h_bits2f(h2) + w3 * hix2_h_bits2f(x_b);
        h0 = h1;
        h1 = h2;
        h2 = x_b;
        const float act = y / (1.0f + expf(-y));
        qkv[idx] = hix2_f2h_bits(act);
    }

    if (args.update_state != 0u) {
        st[0] = h0;
        st[1] = h1;
        st[2] = h2;
    }
}

extern "C" __global__ __launch_bounds__(256)
void hix2_qwen4_gdn_conv_silu_banked_f16(Hix2Qwen4GdnConvSiluBankedArgs args) {
    const uint32_t c = static_cast<uint32_t>(blockIdx.x) * 256u + static_cast<uint32_t>(threadIdx.x);
    if (c >= args.channels || args.kernel_size != 4u || args.num_banks == 0u) return;

    const uint32_t C = args.channels;
    const uint32_t M = args.m_tokens;
    G_PTR(uint16_t) qkv = reinterpret_cast<G_PTR(uint16_t)>(args.qkv_io_va);
    G_CPTR(uint16_t) cw = reinterpret_cast<G_CPTR(uint16_t)>(args.conv_w_va) + static_cast<uint64_t>(c) * 4u;
    G_CPTR(uint16_t) st_init = reinterpret_cast<G_CPTR(uint16_t)>(args.conv_state_bank_vas[args.base_bank]) +
                               static_cast<uint64_t>(c) * 3u;

    const float w0 = hix2_h_bits2f(cw[0]);
    const float w1 = hix2_h_bits2f(cw[1]);
    const float w2 = hix2_h_bits2f(cw[2]);
    const float w3 = hix2_h_bits2f(cw[3]);

    uint16_t h0 = st_init[0];
    uint16_t h1 = st_init[1];
    uint16_t h2 = st_init[2];

    for (uint32_t t = 0u; t < M; ++t) {
        const uint64_t idx = static_cast<uint64_t>(t) * C + c;
        const uint16_t x_b = qkv[idx];
        const float y = w0 * hix2_h_bits2f(h0) + w1 * hix2_h_bits2f(h1) +
                        w2 * hix2_h_bits2f(h2) + w3 * hix2_h_bits2f(x_b);
        h0 = h1;
        h1 = h2;
        h2 = x_b;
        const float act = y / (1.0f + expf(-y));
        qkv[idx] = hix2_f2h_bits(act);
        const uint32_t dst_bank = (args.base_bank + t) % args.num_banks;
        G_PTR(uint16_t) st_dst = reinterpret_cast<G_PTR(uint16_t)>(args.conv_state_bank_vas[dst_bank]) +
                                 static_cast<uint64_t>(c) * 3u;
        st_dst[0] = h0;
        st_dst[1] = h1;
        st_dst[2] = h2;
    }
}

extern "C" __global__ __launch_bounds__(128)
void hix2_qwen4_gdn_step_f32(Hix2Qwen4GdnStepArgs args) {
    const uint32_t hv = static_cast<uint32_t>(blockIdx.x);
    if (hv >= args.num_v_heads || args.head_dim != 128u) return;

    const int tid = static_cast<int>(threadIdx.x);
    const int wave = tid >> 5;
    const int lane = tid & 31;

    __shared__ float s_q[128];
    __shared__ float s_k[128];
    __shared__ float s_y[128];
    __shared__ float s_red[8];
    __shared__ float s_yred[4];

    const uint32_t hk = hv / (args.num_v_heads / args.num_k_heads);
    const uint32_t k_off = args.num_k_heads * 128u;
    const uint32_t v_off = 2u * k_off;
    const uint32_t qkv_stride = v_off + args.num_v_heads * 128u;
    const uint32_t z_stride = args.num_v_heads * 128u;

    G_CPTR(uint16_t) qkv_base = reinterpret_cast<G_CPTR(uint16_t)>(args.qkv_va);
    G_CPTR(uint16_t) z_base = reinterpret_cast<G_CPTR(uint16_t)>(args.z_va);
    G_CPTR(uint16_t) a_base = reinterpret_cast<G_CPTR(uint16_t)>(args.a_va);
    G_CPTR(uint16_t) b_base = reinterpret_cast<G_CPTR(uint16_t)>(args.b_va);
    G_CPTR(float) a_log_p = reinterpret_cast<G_CPTR(float)>(args.a_log_va);
    G_CPTR(uint16_t) dt_bias_p = reinterpret_cast<G_CPTR(uint16_t)>(args.dt_bias_va);
    G_CPTR(uint16_t) norm_w_p = reinterpret_cast<G_CPTR(uint16_t)>(args.norm_w_va);
    G_PTR(float) state_base = reinterpret_cast<G_PTR(float)>(args.state_io_va) +
                              static_cast<uint64_t>(hv) * 128u * 128u;
    G_PTR(uint16_t) out_base = reinterpret_cast<G_PTR(uint16_t)>(args.out_va);

    const float neg_exp_a_log = -expf(a_log_p[hv]);
    const float dt_b = hix2_h_bits2f(dt_bias_p[hv]);
    const float nw = hix2_h_bits2f(norm_w_p[tid]);

    for (uint32_t t = 0u; t < args.m_tokens; ++t) {
        G_CPTR(uint16_t) qkv_row = qkv_base + static_cast<uint64_t>(t) * qkv_stride;
        const float qf = hix2_h_bits2f(qkv_row[hk * 128u + tid]);
        const float kf = hix2_h_bits2f(qkv_row[k_off + hk * 128u + tid]);

        const float q_w = hix2_wave_sum_f32(qf * qf);
        const float k_w = hix2_wave_sum_f32(kf * kf);
        if (lane == 0) {
            s_red[wave] = q_w;
            s_red[4 + wave] = k_w;
        }
        __syncthreads();
        const float inv_q = rsqrtf((s_red[0] + s_red[1] + s_red[2] + s_red[3]) + args.eps) * args.q_scale;
        const float inv_k = rsqrtf((s_red[4] + s_red[5] + s_red[6] + s_red[7]) + args.eps);
        s_q[tid] = qf * inv_q;
        s_k[tid] = kf * inv_k;
        __syncthreads();

        const float av = hix2_h_bits2f(a_base[static_cast<uint64_t>(t) * args.num_v_heads + hv]);
        const float bv = hix2_h_bits2f(b_base[static_cast<uint64_t>(t) * args.num_v_heads + hv]);
        const float x_dt = av + dt_b;
        const float sp = (x_dt > 20.0f) ? x_dt : log1pf(expf(x_dt));
        const float decay = expf(neg_exp_a_log * sp);
        const float beta = 1.0f / (1.0f + expf(-bv));

        const f32x4 k4 = *reinterpret_cast<const f32x4*>(&s_k[lane * 4]);
        const f32x4 q4 = *reinterpret_cast<const f32x4*>(&s_q[lane * 4]);
        G_CPTR(uint16_t) v_row = qkv_row + v_off + hv * 128u;

        for (int j = wave; j < 128; j += 4) {
            G_PTR(f32x4) s_ptr = reinterpret_cast<G_PTR(f32x4)>(state_base + static_cast<uint64_t>(j) * 128u) + lane;
            f32x4 s4 = *s_ptr;
            s4 *= decay;
            const float v_pred = hix2_wave_sum_f32(
                s4[0] * k4[0] + s4[1] * k4[1] + s4[2] * k4[2] + s4[3] * k4[3]);
            const float vj = hix2_h_bits2f(v_row[j]);
            const float delta = beta * (vj - v_pred);
            s4 += delta * k4;
            if (args.update_state != 0u) {
                *s_ptr = s4;
            }
            const float yj = hix2_wave_sum_f32(
                s4[0] * q4[0] + s4[1] * q4[1] + s4[2] * q4[2] + s4[3] * q4[3]);
            if (lane == 0) {
                s_y[j] = yj;
            }
        }
        __syncthreads();

        const float yv = s_y[tid];
        const float inv_rms_y = rsqrtf(block_sum_128(yv * yv, wave, lane, s_yred) / 128.0f + args.eps);
        // CRITICAL: GDN RMSNormGated uses plain weight (NO +1), gated by output_gate_type.
        const float normed = (yv * inv_rms_y) * nw;
        const float zv = hix2_h_bits2f(z_base[static_cast<uint64_t>(t) * z_stride + hv * 128u + tid]);
        const float sig_z = 1.0f / (1.0f + expf(-zv));
        const float gate = (args.output_gate_type == HIX2_QWEN4_OUTPUT_GATE_SILU) ? (zv * sig_z) : sig_z;
        out_base[static_cast<uint64_t>(t) * z_stride + hv * 128u + tid] = hix2_f2h_bits(normed * gate);
    }
}

__device__ __forceinline__ void hix2_qwen4_gdn_step_row_f32(
    f32x4& sr,
    uint32_t j,
    int lane,
    G_CPTR(uint16_t) v_row,
    G_PTR(float) y_row,
    f32x4 k4,
    f32x4 q4,
    float decay,
    float beta) {
    sr *= decay;
    const float v_pred = hix2_wave_sum_f32(
        sr[0] * k4[0] + sr[1] * k4[1] + sr[2] * k4[2] + sr[3] * k4[3]);
    const float vj = hix2_h_bits2f(v_row[j]);
    const float delta = beta * (vj - v_pred);
    sr += delta * k4;
    const float yj = hix2_wave_sum_f32(
        sr[0] * q4[0] + sr[1] * q4[1] + sr[2] * q4[2] + sr[3] * q4[3]);
    if (lane == 0) {
        y_row[j] = yj;
    }
}

struct GdnRecSmem {
    union {
        alignas(16) float s_tile[16][128];
        struct {
            alignas(16) float s_q[8][128];
            alignas(16) float s_k[8][128];
            alignas(16) float s_v[8][16];
            alignas(8) float2 s_db[8];
        };
    };
};

__device__ __forceinline__ float hix2_gdn_sum128_exact(float v0, float v1, float v2, float v3) {
    // Matches 4x wave32 hix2_wave_sum_f32 reduction across 4 quarters (0..31, 32..63, 64..95, 96..127).
    v0 += hix2_shfl_xor_f32<4>(v0); v1 += hix2_shfl_xor_f32<4>(v1);
    v2 += hix2_shfl_xor_f32<4>(v2); v3 += hix2_shfl_xor_f32<4>(v3);
    v0 += hix2_shfl_xor_f32<2>(v0); v1 += hix2_shfl_xor_f32<2>(v1);
    v2 += hix2_shfl_xor_f32<2>(v2); v3 += hix2_shfl_xor_f32<2>(v3);
    v0 += hix2_shfl_xor_f32<1>(v0); v1 += hix2_shfl_xor_f32<1>(v1);
    v2 += hix2_shfl_xor_f32<1>(v2); v3 += hix2_shfl_xor_f32<1>(v3);
    const float q = (v0 + v2) + (v1 + v3);
    const float q0 = __shfl(q, 0, 32);
    const float q1 = __shfl(q, 8, 32);
    const float q2 = __shfl(q, 16, 32);
    const float q3 = __shfl(q, 24, 32);
    return ((q0 + q1) + q2) + q3;
}

template <bool Banked>
__device__ __forceinline__ void hix2_qwen4_gdn_recurrence_tile_128_impl(
    uint32_t hv,
    uint32_t tile,
    uint32_t num_tiles,
    int tid,
    uint32_t m_tokens,
    uint32_t num_k_heads,
    uint32_t num_v_heads,
    uint32_t update_state,
    float eps,
    float q_scale,
    G_CPTR(uint16_t) qkv_base,
    G_CPTR(uint16_t) a_base,
    G_CPTR(uint16_t) b_base,
    G_CPTR(float) a_log_p,
    G_CPTR(uint16_t) dt_bias_p,
    G_PTR(float) state_base,
    const uint64_t* state_bank_vas,
    uint32_t base_bank,
    uint32_t num_banks,
    G_PTR(float) y_raw_base,
    GdnRecSmem& smem) {
    const int wave = tid >> 5;
    const int lane = tid & 31;
    const uint32_t row_in_wave = static_cast<uint32_t>(lane) >> 3;
    const uint32_t k_grp = static_cast<uint32_t>(lane) & 7u;
    const uint32_t j_loc = static_cast<uint32_t>(wave) * 4u + row_in_wave;
    const uint32_t tile_rows = (num_tiles == 8u) ? 16u : ((tile < 8u) ? 11u : 10u);
    const uint32_t j_base = (num_tiles == 8u) ? (tile * 16u) : ((tile < 8u) ? (tile * 11u) : (88u + (tile - 8u) * 10u));
    const uint32_t j = j_base + j_loc;
    const uint32_t k_col_off = k_grp * 4u;

    const uint32_t hk = hv / (num_v_heads / num_k_heads);
    const uint32_t k_off = num_k_heads * 128u;
    const uint32_t v_off = 2u * k_off;
    const uint32_t qkv_stride = v_off + num_v_heads * 128u;

    const float neg_exp_a_log = -expf(a_log_p[hv]);
    const float dt_b = hix2_h_bits2f(dt_bias_p[hv]);

    // Coalesced state tile load through union smem.s_tile[16][128].
    G_PTR(float) state_tile = state_base + static_cast<uint64_t>(j_base) * 128u;
    for (uint32_t p = static_cast<uint32_t>(tid); p < tile_rows * 32u; p += 128u) {
        const uint32_t r = p >> 5;
        const uint32_t c4 = (p & 31u) * 4u;
        *reinterpret_cast<f32x4*>(&smem.s_tile[r][c4]) =
            *reinterpret_cast<G_CPTR(f32x4)>(state_tile + static_cast<uint64_t>(r) * 128u + c4);
    }
    __syncthreads();

    f32x4 s0 = { 0.0f, 0.0f, 0.0f, 0.0f };
    f32x4 s1 = { 0.0f, 0.0f, 0.0f, 0.0f };
    f32x4 s2 = { 0.0f, 0.0f, 0.0f, 0.0f };
    f32x4 s3 = { 0.0f, 0.0f, 0.0f, 0.0f };
    if (j_loc < tile_rows) {
        const float* s_row_ptr = &smem.s_tile[j_loc][k_col_off];
        s0 = *reinterpret_cast<const f32x4*>(s_row_ptr + 0u);
        s1 = *reinterpret_cast<const f32x4*>(s_row_ptr + 32u);
        s2 = *reinterpret_cast<const f32x4*>(s_row_ptr + 64u);
        s3 = *reinterpret_cast<const f32x4*>(s_row_ptr + 96u);
    }
    __syncthreads();

    const uint32_t d0 = static_cast<uint32_t>(lane) * 4u;

    auto store_qk_v_token = [&](uint32_t tok_slot, uint2 q_u2, uint2 k_u2, uint16_t vh) {
        {
            float q0, q1, q2, q3;
            hix2_unpack_h2_word(q_u2.x, q0, q1);
            hix2_unpack_h2_word(q_u2.y, q2, q3);
            const float sq_q = hix2_gdn_sum128_exact(q0 * q0, q1 * q1, q2 * q2, q3 * q3);
            const float inv_q = rsqrtf(sq_q + eps) * q_scale;
            *reinterpret_cast<f32x4*>(&smem.s_q[tok_slot][d0]) =
                f32x4{ q0 * inv_q, q1 * inv_q, q2 * inv_q, q3 * inv_q };
        }
        {
            float k0, k1, k2, k3;
            hix2_unpack_h2_word(k_u2.x, k0, k1);
            hix2_unpack_h2_word(k_u2.y, k2, k3);
            const float sq_k = hix2_gdn_sum128_exact(k0 * k0, k1 * k1, k2 * k2, k3 * k3);
            const float inv_k = rsqrtf(sq_k + eps);
            *reinterpret_cast<f32x4*>(&smem.s_k[tok_slot][d0]) =
                f32x4{ k0 * inv_k, k1 * inv_k, k2 * inv_k, k3 * inv_k };
        }
        if (static_cast<uint32_t>(lane) < tile_rows) {
            smem.s_v[tok_slot][lane] = hix2_h_bits2f(vh);
        }
    };

    auto store_ab_packed = [&](uint32_t tok_slot, uint16_t ah, uint16_t bh) {
        const float av = hix2_h_bits2f(ah);
        const float bv = hix2_h_bits2f(bh);
        const float x_dt = av + dt_b;
        const float sp = (x_dt > 20.0f) ? x_dt : log1pf(expf(x_dt));
        smem.s_db[tok_slot] = make_float2(
            expf(neg_exp_a_log * sp), 1.0f / (1.0f + expf(-bv)));
    };

    for (uint32_t t0 = 0u; t0 < m_tokens; t0 += 8u) {
        const uint32_t rem = m_tokens - t0;
        const uint32_t u_cnt = (rem < 8u) ? rem : 8u;
        const uint32_t tw0 = t0 + static_cast<uint32_t>(wave);
        const uint32_t tw1 = t0 + 4u + static_cast<uint32_t>(wave);
        const bool has0 = (tw0 < m_tokens);
        const bool has1 = (rem > 4u) && (tw1 < m_tokens);

        uint2 q0_u2 = make_uint2(0u, 0u), k0_u2 = make_uint2(0u, 0u);
        uint2 q1_u2 = make_uint2(0u, 0u), k1_u2 = make_uint2(0u, 0u);
        uint16_t v0_h = 0u, v1_h = 0u;
        uint16_t a0_h = 0u, b0_h = 0u, a1_h = 0u, b1_h = 0u;

        // Issue global loads for both token halves back-to-back before normalizing into LDS.
        if (has0) {
            G_CPTR(uint16_t) qkv_row0 = qkv_base + static_cast<uint64_t>(tw0) * qkv_stride;
            q0_u2 = *reinterpret_cast<G_CPTR(uint2)>(qkv_row0 + hk * 128u + d0);
            k0_u2 = *reinterpret_cast<G_CPTR(uint2)>(qkv_row0 + k_off + hk * 128u + d0);
            if (static_cast<uint32_t>(lane) < tile_rows) {
                v0_h = qkv_row0[v_off + hv * 128u + j_base + static_cast<uint32_t>(lane)];
            }
            if (lane == 0) {
                a0_h = a_base[static_cast<uint64_t>(tw0) * num_v_heads + hv];
                b0_h = b_base[static_cast<uint64_t>(tw0) * num_v_heads + hv];
            }
        }
        if (has1) {
            G_CPTR(uint16_t) qkv_row1 = qkv_base + static_cast<uint64_t>(tw1) * qkv_stride;
            q1_u2 = *reinterpret_cast<G_CPTR(uint2)>(qkv_row1 + hk * 128u + d0);
            k1_u2 = *reinterpret_cast<G_CPTR(uint2)>(qkv_row1 + k_off + hk * 128u + d0);
            if (static_cast<uint32_t>(lane) < tile_rows) {
                v1_h = qkv_row1[v_off + hv * 128u + j_base + static_cast<uint32_t>(lane)];
            }
            if (lane == 0) {
                a1_h = a_base[static_cast<uint64_t>(tw1) * num_v_heads + hv];
                b1_h = b_base[static_cast<uint64_t>(tw1) * num_v_heads + hv];
            }
        }

        if (has0) {
            store_qk_v_token(static_cast<uint32_t>(wave), q0_u2, k0_u2, v0_h);
            if (lane == 0) store_ab_packed(static_cast<uint32_t>(wave), a0_h, b0_h);
        }
        if (has1) {
            store_qk_v_token(4u + static_cast<uint32_t>(wave), q1_u2, k1_u2, v1_h);
            if (lane == 0) store_ab_packed(4u + static_cast<uint32_t>(wave), a1_h, b1_h);
        }
        __syncthreads();

        if (j_loc < tile_rows) {
            G_PTR(float) y_ptr = y_raw_base + (static_cast<uint64_t>(t0) * num_v_heads + hv) * 128u + j;
            const uint64_t y_stride = static_cast<uint64_t>(num_v_heads) * 128u;
            #pragma nounroll
            for (uint32_t u = 0u; u < u_cnt; ++u) {
                const float2 db = smem.s_db[u];
                const float decay = db.x;
                const float beta = db.y;
                const float vj = smem.s_v[u][j_loc];
                const f32x4 k0 = *reinterpret_cast<const f32x4*>(&smem.s_k[u][k_col_off + 0u]);
                const f32x4 k1 = *reinterpret_cast<const f32x4*>(&smem.s_k[u][k_col_off + 32u]);
                const f32x4 k2 = *reinterpret_cast<const f32x4*>(&smem.s_k[u][k_col_off + 64u]);
                const f32x4 k3 = *reinterpret_cast<const f32x4*>(&smem.s_k[u][k_col_off + 96u]);
                s0 *= decay;
                s1 *= decay;
                s2 *= decay;
                s3 *= decay;
                float vp = ((s0[0] * k0[0] + s0[1] * k0[1] + s0[2] * k0[2] + s0[3] * k0[3]) +
                            (s2[0] * k2[0] + s2[1] * k2[1] + s2[2] * k2[2] + s2[3] * k2[3])) +
                           ((s1[0] * k1[0] + s1[1] * k1[1] + s1[2] * k1[2] + s1[3] * k1[3]) +
                            (s3[0] * k3[0] + s3[1] * k3[1] + s3[2] * k3[2] + s3[3] * k3[3]));
                vp += hix2_shfl_xor_f32<4>(vp);
                vp += hix2_shfl_xor_f32<2>(vp);
                vp += hix2_shfl_xor_f32<1>(vp);
                const float delta = beta * (vj - vp);
                s0 += delta * k0;
                s1 += delta * k1;
                s2 += delta * k2;
                s3 += delta * k3;
                __builtin_amdgcn_sched_barrier(0);

                if constexpr (Banked) {
                    const uint32_t dst_bank = (base_bank + t0 + u) % num_banks;
                    G_PTR(float) dst_b = reinterpret_cast<G_PTR(float)>(state_bank_vas[dst_bank]) +
                                         (static_cast<uint64_t>(hv) * 128u + j) * 128u + k_col_off;
                    *reinterpret_cast<G_PTR(f32x4)>(dst_b + 0u) = s0;
                    *reinterpret_cast<G_PTR(f32x4)>(dst_b + 32u) = s1;
                    *reinterpret_cast<G_PTR(f32x4)>(dst_b + 64u) = s2;
                    *reinterpret_cast<G_PTR(f32x4)>(dst_b + 96u) = s3;
                }

                float y = 0.0f;
                {
                    const f32x4 q0 = *reinterpret_cast<const f32x4*>(&smem.s_q[u][k_col_off + 0u]);
                    const f32x4 q2 = *reinterpret_cast<const f32x4*>(&smem.s_q[u][k_col_off + 64u]);
                    y = (s0[0] * q0[0] + s0[1] * q0[1] + s0[2] * q0[2] + s0[3] * q0[3]) +
                        (s2[0] * q2[0] + s2[1] * q2[1] + s2[2] * q2[2] + s2[3] * q2[3]);
                }
                {
                    const f32x4 q1 = *reinterpret_cast<const f32x4*>(&smem.s_q[u][k_col_off + 32u]);
                    const f32x4 q3 = *reinterpret_cast<const f32x4*>(&smem.s_q[u][k_col_off + 96u]);
                    y += (s1[0] * q1[0] + s1[1] * q1[1] + s1[2] * q1[2] + s1[3] * q1[3]) +
                         (s3[0] * q3[0] + s3[1] * q3[1] + s3[2] * q3[2] + s3[3] * q3[3]);
                }
                y += hix2_shfl_xor_f32<4>(y);
                y += hix2_shfl_xor_f32<2>(y);
                y += hix2_shfl_xor_f32<1>(y);
                if (k_grp == 0u) {
                    *y_ptr = y;
                }
                y_ptr += y_stride;
            }
        }
        if (t0 + 8u < m_tokens) __syncthreads();
    }

    if constexpr (!Banked) {
        if (update_state != 0u) {
            __syncthreads();
            if (j_loc < tile_rows) {
                float* dst_row_ptr = &smem.s_tile[j_loc][k_col_off];
                *reinterpret_cast<f32x4*>(dst_row_ptr + 0u) = s0;
                *reinterpret_cast<f32x4*>(dst_row_ptr + 32u) = s1;
                *reinterpret_cast<f32x4*>(dst_row_ptr + 64u) = s2;
                *reinterpret_cast<f32x4*>(dst_row_ptr + 96u) = s3;
            }
            __syncthreads();
            for (uint32_t p = static_cast<uint32_t>(tid); p < tile_rows * 32u; p += 128u) {
                const uint32_t r = p >> 5;
                const uint32_t c4 = (p & 31u) * 4u;
                *reinterpret_cast<G_PTR(f32x4)>(state_tile + static_cast<uint64_t>(r) * 128u + c4) =
                    *reinterpret_cast<const f32x4*>(&smem.s_tile[r][c4]);
            }
        }
    }
}

extern "C" __global__ __launch_bounds__(128, 16)
void hix2_qwen4_gdn_recurrence_f32(Hix2Qwen4GdnRecurrenceArgs args) {
    const uint32_t hv = static_cast<uint32_t>(blockIdx.x);
    const uint32_t tile = static_cast<uint32_t>(blockIdx.y);
    const uint32_t num_tiles = static_cast<uint32_t>(gridDim.y);
    if (hv >= args.num_v_heads || (num_tiles != 8u && num_tiles != 12u) ||
        tile >= num_tiles || args.head_dim != 128u || args.m_tokens == 0u) return;

    __shared__ GdnRecSmem smem;

    hix2_qwen4_gdn_recurrence_tile_128_impl<false>(
        hv, tile, num_tiles, static_cast<int>(threadIdx.x),
        args.m_tokens, args.num_k_heads, args.num_v_heads, args.update_state,
        args.eps, args.q_scale,
        reinterpret_cast<G_CPTR(uint16_t)>(args.qkv_va),
        reinterpret_cast<G_CPTR(uint16_t)>(args.a_va),
        reinterpret_cast<G_CPTR(uint16_t)>(args.b_va),
        reinterpret_cast<G_CPTR(float)>(args.a_log_va),
        reinterpret_cast<G_CPTR(uint16_t)>(args.dt_bias_va),
        reinterpret_cast<G_PTR(float)>(args.state_io_va) + static_cast<uint64_t>(hv) * 128u * 128u,
        nullptr, 0u, 1u,
        reinterpret_cast<G_PTR(float)>(args.y_raw_va),
        smem);
}

extern "C" __global__ __launch_bounds__(128, 16)
void hix2_qwen4_gdn_recurrence_batched_f32(Hix2Qwen4GdnRecurrenceBatchedArgs args) {
    const uint32_t hv = static_cast<uint32_t>(blockIdx.x);
    const uint32_t tile = static_cast<uint32_t>(blockIdx.y);
    const uint32_t num_tiles = static_cast<uint32_t>(gridDim.y);
    const uint32_t bi = static_cast<uint32_t>(blockIdx.z);
    if (hv >= args.num_v_heads || (num_tiles != 8u && num_tiles != 12u) ||
        tile >= num_tiles || bi >= args.batch_count ||
        bi >= HIX2_QWEN4_GDN_MAX_BATCH || args.head_dim != 128u) return;
    const uint32_t m_b = args.m_tokens[bi];
    if (m_b == 0u) return;

    __shared__ GdnRecSmem smem;

    const uint64_t toff_b = static_cast<uint64_t>(args.tok_offs[bi]);
    const uint64_t qkv_stride = (static_cast<uint64_t>(args.num_k_heads) * 2u + args.num_v_heads) * 128u;
    hix2_qwen4_gdn_recurrence_tile_128_impl<false>(
        hv, tile, num_tiles, static_cast<int>(threadIdx.x),
        m_b, args.num_k_heads, args.num_v_heads, args.update_state,
        args.eps, args.q_scale,
        reinterpret_cast<G_CPTR(uint16_t)>(args.qkv_va) + toff_b * qkv_stride,
        reinterpret_cast<G_CPTR(uint16_t)>(args.a_va) + toff_b * args.num_v_heads,
        reinterpret_cast<G_CPTR(uint16_t)>(args.b_va) + toff_b * args.num_v_heads,
        reinterpret_cast<G_CPTR(float)>(args.a_log_va),
        reinterpret_cast<G_CPTR(uint16_t)>(args.dt_bias_va),
        reinterpret_cast<G_PTR(float)>(args.state_io_vas[bi]) + static_cast<uint64_t>(hv) * 128u * 128u,
        nullptr, 0u, 1u,
        reinterpret_cast<G_PTR(float)>(args.y_raw_va) + toff_b * args.num_v_heads * 128u,
        smem);
}

extern "C" __global__ __launch_bounds__(128, 16)
void hix2_qwen4_gdn_recurrence_banked_f32(Hix2Qwen4GdnRecurrenceBankedArgs args) {
    const uint32_t hv = static_cast<uint32_t>(blockIdx.x);
    const uint32_t tile = static_cast<uint32_t>(blockIdx.y);
    const uint32_t num_tiles = static_cast<uint32_t>(gridDim.y);
    if (hv >= args.num_v_heads || (num_tiles != 8u && num_tiles != 12u) ||
        tile >= num_tiles || args.head_dim != 128u ||
        args.m_tokens == 0u || args.num_banks == 0u) return;

    __shared__ GdnRecSmem smem;

    hix2_qwen4_gdn_recurrence_tile_128_impl<true>(
        hv, tile, num_tiles, static_cast<int>(threadIdx.x),
        args.m_tokens, args.num_k_heads, args.num_v_heads, 1u,
        args.eps, args.q_scale,
        reinterpret_cast<G_CPTR(uint16_t)>(args.qkv_va),
        reinterpret_cast<G_CPTR(uint16_t)>(args.a_va),
        reinterpret_cast<G_CPTR(uint16_t)>(args.b_va),
        reinterpret_cast<G_CPTR(float)>(args.a_log_va),
        reinterpret_cast<G_CPTR(uint16_t)>(args.dt_bias_va),
        reinterpret_cast<G_PTR(float)>(args.state_bank_vas[args.base_bank]) + static_cast<uint64_t>(hv) * 128u * 128u,
        args.state_bank_vas, args.base_bank, args.num_banks,
        reinterpret_cast<G_PTR(float)>(args.y_raw_va),
        smem);
}

extern "C" __global__ __launch_bounds__(128)
void hix2_qwen4_gdn_norm_gate_f16(Hix2Qwen4GdnNormGateArgs args) {
    const uint32_t hv = static_cast<uint32_t>(blockIdx.x);
    const uint32_t t = static_cast<uint32_t>(blockIdx.y);
    if (hv >= args.num_v_heads || t >= args.m_tokens || args.head_dim != 128u) return;

    const int tid = static_cast<int>(threadIdx.x);
    const int wave = tid >> 5;
    const int lane = tid & 31;

    __shared__ float s_red[4];

    const uint64_t elem_off = (static_cast<uint64_t>(t) * args.num_v_heads + hv) * 128u + tid;
    const float yv = reinterpret_cast<G_CPTR(float)>(args.y_raw_va)[elem_off];
    const float inv_rms_y = rsqrtf(block_sum_128(yv * yv, wave, lane, s_red) / 128.0f + args.eps);
    const float nw = hix2_h_bits2f(reinterpret_cast<G_CPTR(uint16_t)>(args.norm_w_va)[tid]);
    const float zv = hix2_h_bits2f(reinterpret_cast<G_CPTR(uint16_t)>(args.z_va)[elem_off]);
    reinterpret_cast<G_PTR(uint16_t)>(args.out_va)[elem_off] =
        hix2_qwen4_gdn_norm_gate_elem(yv, inv_rms_y, nw, zv, args.output_gate_type);
}

__device__ __forceinline__ void hix2_qwen4_gdn_norm_gate_fwht_tok_256(
    uint32_t t,
    uint32_t tid,
    uint32_t h_v,
    uint32_t output_gate_type,
    uint32_t col_off,
    uint32_t seed,
    float eps,
    uint64_t y_raw_va,
    uint64_t z_va,
    uint64_t norm_w_va,
    uint64_t inv_col_scale_va,
    uint64_t out_i8_va,
    uint64_t out_sc_va,
    float* lds_tiles,
    float* s_am) {
    const uint32_t wave = tid >> 5;
    const uint32_t lane = tid & 31u;

    const uint64_t tok_off = static_cast<uint64_t>(t) * h_v * 128u;
    G_CPTR(float) y_raw_t = reinterpret_cast<G_CPTR(float)>(y_raw_va) + tok_off;
    G_CPTR(uint16_t) z_t = reinterpret_cast<G_CPTR(uint16_t)>(z_va) + tok_off;
    G_CPTR(uint16_t) nw_p = reinterpret_cast<G_CPTR(uint16_t)>(norm_w_va);
    G_CPTR(uint16_t) ics = reinterpret_cast<G_CPTR(uint16_t)>(inv_col_scale_va);
    G_PTR(int8_t) out_i8_t = reinterpret_cast<G_PTR(int8_t)>(out_i8_va) + tok_off;
    G_PTR(float) out_sc = reinterpret_cast<G_PTR(float)>(out_sc_va);

    const uint2 nw_u2 = *reinterpret_cast<G_CPTR(uint2)>(nw_p + lane * 4u);
    const uint16_t* nw_h = reinterpret_cast<const uint16_t*>(&nw_u2);
    float nw4[4];
    #pragma unroll
    for (int i = 0; i < 4; ++i) nw4[i] = hix2_h_bits2f(nw_h[i]);

    float am = 0.0f;
    for (uint32_t hv = wave; hv < h_v; hv += 8u) {
        const uint32_t hv_base = hv * 128u;
        const uint32_t base_c = hv_base + lane * 4u;
        const float4 y4 = *reinterpret_cast<G_CPTR(float4)>(y_raw_t + base_c);
        const float sq = hix2_wave_sum_f32(
            y4.x * y4.x + y4.y * y4.y + y4.z * y4.z + y4.w * y4.w);
        const float inv_rms_y = rsqrtf(sq / 128.0f + eps);

        const uint2 z_u2 = *reinterpret_cast<G_CPTR(uint2)>(z_t + base_c);
        const uint16_t* z_h = reinterpret_cast<const uint16_t*>(&z_u2);
        const float y_arr[4] = { y4.x, y4.y, y4.z, y4.w };
        float tmp[4];
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            const uint16_t out_h = hix2_qwen4_gdn_norm_gate_elem(
                y_arr[i], inv_rms_y, nw4[i], hix2_h_bits2f(z_h[i]), output_gate_type);
            float v = hix2_h_bits2f(out_h);
            const uint32_t c = base_c + static_cast<uint32_t>(i);
            if (ics != nullptr) v *= hix2_h_bits2f(ics[c]);
            tmp[i] = v * hix2_rademacher_sign(seed, col_off + c);
        }
        hix2_fwht128_wave32_regs(tmp, lane);
        *reinterpret_cast<float4*>(lds_tiles + base_c) = make_float4(tmp[0], tmp[1], tmp[2], tmp[3]);
        #pragma unroll
        for (int i = 0; i < 4; ++i) am = fmaxf(am, fabsf(tmp[i]));
    }
    am = hix2_wave_max_f32(am);
    if (lane == 0u) s_am[wave] = am;
    __syncthreads();

    float tok_am = s_am[0];
    #pragma unroll
    for (int i = 1; i < 8; ++i) tok_am = fmaxf(tok_am, s_am[i]);
    const float inv = (tok_am > 0.0f) ? (127.0f / tok_am) : 0.0f;

    for (uint32_t hv = wave; hv < h_v; hv += 8u) {
        const uint32_t base_c = hv * 128u + lane * 4u;
        const float4 v = *reinterpret_cast<const float4*>(lds_tiles + base_c);
        *reinterpret_cast<G_PTR(uint32_t)>(out_i8_t + base_c) =
            hix2_v5_pack_i8x4(v.x, v.y, v.z, v.w, inv);
    }
    if (tid == 0u) out_sc[t] = tok_am * (1.0f / 127.0f);
}

extern "C" __global__ __launch_bounds__(256)
void hix2_qwen4_gdn_norm_gate_fwht_i8(Hix2Qwen4GdnNormGateFwhtArgs args) {
    const uint32_t t = static_cast<uint32_t>(blockIdx.x);
    if (t >= args.m_tokens || args.head_dim != 128u || args.num_v_heads == 0u || args.num_v_heads > 32u) return;

    alignas(16) __shared__ float lds_tiles[4096];
    __shared__ float s_am[8];

    hix2_qwen4_gdn_norm_gate_fwht_tok_256(
        t, static_cast<uint32_t>(threadIdx.x),
        args.num_v_heads, args.output_gate_type, args.col_off, args.seed, args.eps,
        args.y_raw_va, args.z_va, args.norm_w_va, args.inv_col_scale_va,
        args.out_i8_va, args.out_sc_va, lds_tiles, s_am);
}

template <bool Banked>
__device__ __forceinline__ void hix2_qwen4_gdn_rec_norm_gate_fwht_impl(
    uint32_t hv,
    uint32_t by,
    uint32_t bi,
    uint32_t m_b,
    uint64_t toff_b,
    uint32_t base_bank,
    uint32_t num_banks,
    const uint64_t* state_bank_vas,
    uint64_t qkv_va,
    uint64_t a_va,
    uint64_t b_va,
    uint64_t a_log_va,
    uint64_t dt_bias_va,
    uint64_t y_raw_va,
    uint64_t z_va,
    uint64_t norm_w_va,
    uint64_t inv_col_scale_va,
    uint64_t out_i8_va,
    uint64_t out_sc_va,
    uint64_t arrive_ctr_va,
    uint32_t num_k_heads,
    uint32_t num_v_heads,
    uint32_t update_state,
    uint32_t output_gate_type,
    uint32_t col_off,
    uint32_t seed,
    float eps,
    float q_scale) {
    const uint32_t tid = static_cast<uint32_t>(threadIdx.x);
    const uint32_t half = tid >> 7;
    const uint32_t htid = tid & 127u;
    const uint32_t hwave = htid >> 5;
    const int hlane = static_cast<int>(htid & 31u);
    const uint32_t tile = by * 2u + half;

    union GdnFusedSmem {
        struct {
            float s_q[128];
            float s_k[128];
            float s_red[8];
        } rec;
        struct {
            float lds_tiles[4096];
            float s_am[8];
        } fwht;
    };
    alignas(16) __shared__ GdnFusedSmem smem;
    __shared__ uint32_t s_is_last;

    const uint32_t hk = hv / (num_v_heads / num_k_heads);
    const uint32_t k_off = num_k_heads * 128u;
    const uint32_t v_off = 2u * k_off;
    const uint32_t qkv_stride = v_off + num_v_heads * 128u;

    G_CPTR(uint16_t) qkv_base = reinterpret_cast<G_CPTR(uint16_t)>(qkv_va) + toff_b * qkv_stride;
    G_CPTR(uint16_t) a_base = reinterpret_cast<G_CPTR(uint16_t)>(a_va) + toff_b * num_v_heads;
    G_CPTR(uint16_t) b_base = reinterpret_cast<G_CPTR(uint16_t)>(b_va) + toff_b * num_v_heads;
    G_CPTR(float) a_log_p = reinterpret_cast<G_CPTR(float)>(a_log_va);
    G_CPTR(uint16_t) dt_bias_p = reinterpret_cast<G_CPTR(uint16_t)>(dt_bias_va);
    const uint64_t hv_off = static_cast<uint64_t>(hv) * 128u * 128u;
    G_PTR(float) state_base = reinterpret_cast<G_PTR(float)>(Banked ? state_bank_vas[base_bank] : state_bank_vas[bi]) + hv_off;
    G_PTR(float) y_raw_base = reinterpret_cast<G_PTR(float)>(y_raw_va) + toff_b * num_v_heads * 128u;

    const float neg_exp_a_log = -expf(a_log_p[hv]);
    const float dt_b = hix2_h_bits2f(dt_bias_p[hv]);

    const uint32_t j0 = tile * 16u + hwave;
    const uint32_t j1 = j0 + 4u;
    const uint32_t j2 = j0 + 8u;
    const uint32_t j3 = j0 + 12u;

    G_PTR(f32x4) p0 = reinterpret_cast<G_PTR(f32x4)>(state_base + static_cast<uint64_t>(j0) * 128u) + hlane;
    G_PTR(f32x4) p1 = reinterpret_cast<G_PTR(f32x4)>(state_base + static_cast<uint64_t>(j1) * 128u) + hlane;
    G_PTR(f32x4) p2 = reinterpret_cast<G_PTR(f32x4)>(state_base + static_cast<uint64_t>(j2) * 128u) + hlane;
    G_PTR(f32x4) p3 = reinterpret_cast<G_PTR(f32x4)>(state_base + static_cast<uint64_t>(j3) * 128u) + hlane;

    f32x4 s0 = *p0;
    f32x4 s1 = *p1;
    f32x4 s2 = *p2;
    f32x4 s3 = *p3;

    for (uint32_t t = 0u; t < m_b; ++t) {
        G_CPTR(uint16_t) qkv_row = qkv_base + static_cast<uint64_t>(t) * qkv_stride;
        const uint32_t qk_off = (half == 0u) ? (hk * 128u) : (k_off + hk * 128u);
        const float qkf = hix2_h_bits2f(qkv_row[qk_off + htid]);
        const float qk_w = hix2_wave_sum_f32(qkf * qkf);
        if (hlane == 0) {
            smem.rec.s_red[half * 4u + hwave] = qk_w;
        }
        __syncthreads();
        if (half == 0u) {
            const float inv_q = rsqrtf((smem.rec.s_red[0] + smem.rec.s_red[1] + smem.rec.s_red[2] + smem.rec.s_red[3]) + eps) * q_scale;
            smem.rec.s_q[htid] = qkf * inv_q;
        } else {
            const float inv_k = rsqrtf((smem.rec.s_red[4] + smem.rec.s_red[5] + smem.rec.s_red[6] + smem.rec.s_red[7]) + eps);
            smem.rec.s_k[htid] = qkf * inv_k;
        }
        __syncthreads();

        const float av = hix2_h_bits2f(a_base[static_cast<uint64_t>(t) * num_v_heads + hv]);
        const float bv = hix2_h_bits2f(b_base[static_cast<uint64_t>(t) * num_v_heads + hv]);
        const float x_dt = av + dt_b;
        const float sp = (x_dt > 20.0f) ? x_dt : log1pf(expf(x_dt));
        const float decay = expf(neg_exp_a_log * sp);
        const float beta = 1.0f / (1.0f + expf(-bv));

        const f32x4 k4 = *reinterpret_cast<const f32x4*>(&smem.rec.s_k[hlane * 4]);
        const f32x4 q4 = *reinterpret_cast<const f32x4*>(&smem.rec.s_q[hlane * 4]);
        G_CPTR(uint16_t) v_row = qkv_row + v_off + hv * 128u;
        G_PTR(float) y_row = y_raw_base + (static_cast<uint64_t>(t) * num_v_heads + hv) * 128u;

        hix2_qwen4_gdn_step_row_f32(s0, j0, hlane, v_row, y_row, k4, q4, decay, beta);
        hix2_qwen4_gdn_step_row_f32(s1, j1, hlane, v_row, y_row, k4, q4, decay, beta);
        hix2_qwen4_gdn_step_row_f32(s2, j2, hlane, v_row, y_row, k4, q4, decay, beta);
        hix2_qwen4_gdn_step_row_f32(s3, j3, hlane, v_row, y_row, k4, q4, decay, beta);
        if constexpr (Banked) {
            const uint32_t dst_bank = (base_bank + t) % num_banks;
            G_PTR(float) dst_b = reinterpret_cast<G_PTR(float)>(state_bank_vas[dst_bank]) + hv_off;
            *(reinterpret_cast<G_PTR(f32x4)>(dst_b + static_cast<uint64_t>(j0) * 128u) + hlane) = s0;
            *(reinterpret_cast<G_PTR(f32x4)>(dst_b + static_cast<uint64_t>(j1) * 128u) + hlane) = s1;
            *(reinterpret_cast<G_PTR(f32x4)>(dst_b + static_cast<uint64_t>(j2) * 128u) + hlane) = s2;
            *(reinterpret_cast<G_PTR(f32x4)>(dst_b + static_cast<uint64_t>(j3) * 128u) + hlane) = s3;
        }
        if (t + 1u < m_b) __syncthreads();
    }

    if constexpr (!Banked) {
        if (update_state != 0u) {
            *p0 = s0;
            *p1 = s1;
            *p2 = s2;
            *p3 = s3;
        }
    }

    asm volatile("s_waitcnt_vscnt null, 0" ::: "memory");
    __syncthreads();
    if (tid == 0u) {
        G_PTR(uint32_t) ctr = reinterpret_cast<G_PTR(uint32_t)>(arrive_ctr_va) + (Banked ? 0u : bi);
        const uint32_t total_ctas = num_v_heads * 4u;
        const uint32_t ticket = __atomic_fetch_add(ctr, 1u, __ATOMIC_RELAXED);
        const bool last = (ticket + 1u == total_ctas);
        if (last) {
            __atomic_store_n(ctr, 0u, __ATOMIC_RELAXED);
        #if defined(HIX2_RDNA2) || defined(HIX2_RDNA3)
            asm volatile("buffer_gl1_inv\n\ts_waitcnt vmcnt(0)" ::: "memory");
        #endif
        }
        s_is_last = last ? 1u : 0u;
    }
    __syncthreads();
    if (s_is_last == 0u) return;

#if defined(HIX2_RDNA2) || defined(HIX2_RDNA3)
    asm volatile("buffer_gl0_inv\n\ts_waitcnt vmcnt(0)" ::: "memory");
#else
    __threadfence();
#endif

    for (uint32_t ti = 0u; ti < m_b; ++ti) {
        hix2_qwen4_gdn_norm_gate_fwht_tok_256(
            static_cast<uint32_t>(toff_b) + ti, tid,
            num_v_heads, output_gate_type, col_off, seed, eps,
            y_raw_va, z_va, norm_w_va, inv_col_scale_va,
            out_i8_va, out_sc_va, smem.fwht.lds_tiles, smem.fwht.s_am);
        if (ti + 1u < m_b) __syncthreads();
    }
}

extern "C" __global__ __launch_bounds__(256)
void hix2_qwen4_gdn_rec_norm_gate_fwht_i8(Hix2Qwen4GdnRecNormGateFwhtArgs args) {
    const uint32_t hv = static_cast<uint32_t>(blockIdx.x);
    const uint32_t by = static_cast<uint32_t>(blockIdx.y);
    const uint32_t bi = static_cast<uint32_t>(blockIdx.z);
    if (hv >= args.num_v_heads || by >= 4u || bi >= args.batch_count ||
        bi >= HIX2_QWEN4_GDN_MAX_BATCH || args.head_dim != 128u ||
        args.num_v_heads == 0u || args.num_v_heads > 32u) return;

    const uint32_t m_b = args.m_tokens[bi];
    if (m_b == 0u) return;

    hix2_qwen4_gdn_rec_norm_gate_fwht_impl<false>(
        hv, by, bi, m_b, static_cast<uint64_t>(args.tok_offs[bi]),
        0u, 1u, args.state_io_vas,
        args.qkv_va, args.a_va, args.b_va, args.a_log_va, args.dt_bias_va,
        args.y_raw_va, args.z_va, args.norm_w_va, args.inv_col_scale_va,
        args.out_i8_va, args.out_sc_va, args.arrive_ctr_va,
        args.num_k_heads, args.num_v_heads, args.update_state, args.output_gate_type,
        args.col_off, args.seed, args.eps, args.q_scale);
}

extern "C" __global__ __launch_bounds__(256)
void hix2_qwen4_gdn_rec_norm_gate_fwht_banked_i8(Hix2Qwen4GdnRecNormGateFwhtBankedArgs args) {
    const uint32_t hv = static_cast<uint32_t>(blockIdx.x);
    const uint32_t by = static_cast<uint32_t>(blockIdx.y);
    if (hv >= args.num_v_heads || by >= 4u || args.m_tokens == 0u ||
        args.num_banks == 0u || args.head_dim != 128u ||
        args.num_v_heads == 0u || args.num_v_heads > 32u) return;

    hix2_qwen4_gdn_rec_norm_gate_fwht_impl<true>(
        hv, by, 0u, args.m_tokens, 0ull,
        args.base_bank, args.num_banks, args.state_bank_vas,
        args.qkv_va, args.a_va, args.b_va, args.a_log_va, args.dt_bias_va,
        args.y_raw_va, args.z_va, args.norm_w_va, args.inv_col_scale_va,
        args.out_i8_va, args.out_sc_va, args.arrive_ctr_va,
        args.num_k_heads, args.num_v_heads, 1u, args.output_gate_type,
        args.col_off, args.seed, args.eps, args.q_scale);
}

extern "C" __global__ __launch_bounds__(256)
void hix2_qwen4_gdn_conv_silu_2d_f16(Hix2Qwen4GdnConvSilu2dArgs args) {
    if (args.kernel_size != 4u || args.chunk_t == 0u) return;
    hix2_conv2d_causal_silu_f16_k4(
        args.src_va,
        args.dst_va,
        args.conv_w_va,
        args.conv_state_va,
        args.m_tokens,
        args.channels,
        args.chunk_t);
}

extern "C" __global__ __launch_bounds__(256)
void hix2_qwen4_gdn_conv_state_commit_f16(Hix2Qwen4GdnConvStateCommitArgs args) {
    hix2_conv2d_state_commit_f16(
        args.src_va,
        args.conv_state_io_va,
        args.m_tokens,
        args.channels,
        args.kernel_size,
        args.dilation);
}

template <uint32_t BT>
__device__ __forceinline__ void hix2_qwen4_gdn_chunk_prep_impl(Hix2Qwen4GdnChunkPrepArgs args) {
    const uint32_t hv = static_cast<uint32_t>(blockIdx.x);
    const uint32_t chunk_idx = static_cast<uint32_t>(blockIdx.y);
    const uint32_t M = args.m_tokens;
    const uint32_t c_start = chunk_idx * BT;
    if (hv >= args.num_v_heads || c_start >= M || args.head_dim != 128u || args.num_k_heads == 0u) return;

    const uint32_t c_len = ((M - c_start) < BT) ? (M - c_start) : BT;
    const uint32_t num_chunks = (M + BT - 1u) / BT;
    const uint32_t tid = static_cast<uint32_t>(threadIdx.x);
    const uint32_t wave = tid >> 5;
    const uint32_t lane = tid & 31u;

    const uint32_t hk = hv / (args.num_v_heads / args.num_k_heads);
    const uint32_t k_off = args.num_k_heads * 128u;
    const uint32_t v_off = 2u * k_off;
    const uint32_t qkv_stride = v_off + args.num_v_heads * 128u;

    __shared__ float s_a[BT][129];
    __shared__ float s_b[BT][129];
    __shared__ float s_m[BT][BT + 1u];
    __shared__ float s_p[BT][BT + 1u];
    __shared__ float s_g[BT];
    __shared__ float s_beta[BT];
    __shared__ float s_bexp[BT];

    G_CPTR(uint16_t) qkv_base = reinterpret_cast<G_CPTR(uint16_t)>(args.qkv_va) + static_cast<uint64_t>(c_start) * qkv_stride;
    G_CPTR(uint16_t) a_base = reinterpret_cast<G_CPTR(uint16_t)>(args.a_va) + static_cast<uint64_t>(c_start) * args.num_v_heads;
    G_CPTR(uint16_t) b_base = reinterpret_cast<G_CPTR(uint16_t)>(args.b_va) + static_cast<uint64_t>(c_start) * args.num_v_heads;
    const float neg_exp_a_log = -expf(reinterpret_cast<G_CPTR(float)>(args.a_log_va)[hv]);
    const float dt_b = hix2_h_bits2f(reinterpret_cast<G_CPTR(uint16_t)>(args.dt_bias_va)[hv]);

    const uint64_t head_tok_off = static_cast<uint64_t>(hv) * M + c_start;
    G_PTR(float) w_base = reinterpret_cast<G_PTR(float)>(args.w_out_va) + head_tok_off * 128u;
    G_PTR(float) uv_base = reinterpret_cast<G_PTR(float)>(args.uv_out_va) + head_tok_off * 128u;
    G_PTR(float) kend_base = reinterpret_cast<G_PTR(float)>(args.kend_out_va) + head_tok_off * 128u;
    G_PTR(float) qeff_base = reinterpret_cast<G_PTR(float)>(args.qeff_out_va) + head_tok_off * 128u;
    G_PTR(float) ointra_base = reinterpret_cast<G_PTR(float)>(args.ointra_out_va) + head_tok_off * 128u;

    for (uint32_t t = wave; t < BT; t += 8u) {
        const uint32_t d0 = lane * 4u;
        if (t < c_len) {
            G_CPTR(uint16_t) qkv_row = qkv_base + static_cast<uint64_t>(t) * qkv_stride;
            const uint2 q_u2 = *reinterpret_cast<G_CPTR(uint2)>(qkv_row + hk * 128u + d0);
            const uint2 k_u2 = *reinterpret_cast<G_CPTR(uint2)>(qkv_row + k_off + hk * 128u + d0);
            const uint16_t* qh = reinterpret_cast<const uint16_t*>(&q_u2);
            const uint16_t* kh = reinterpret_cast<const uint16_t*>(&k_u2);
            float qf[4], kf[4];
            float sq_q = 0.0f, sq_k = 0.0f;
            #pragma unroll
            for (int i = 0; i < 4; ++i) {
                qf[i] = hix2_h_bits2f(qh[i]);
                kf[i] = hix2_h_bits2f(kh[i]);
                sq_q += qf[i] * qf[i];
                sq_k += kf[i] * kf[i];
            }
            hix2_wave_sum2_f32(sq_q, sq_k);
            const float inv_q = rsqrtf(sq_q + args.eps) * args.q_scale;
            const float inv_k = rsqrtf(sq_k + args.eps);
            #pragma unroll
            for (int i = 0; i < 4; ++i) {
                s_a[t][d0 + static_cast<uint32_t>(i)] = qf[i] * inv_q;
                s_b[t][d0 + static_cast<uint32_t>(i)] = kf[i] * inv_k;
            }
        } else {
            #pragma unroll
            for (int i = 0; i < 4; ++i) {
                s_a[t][d0 + static_cast<uint32_t>(i)] = 0.0f;
                s_b[t][d0 + static_cast<uint32_t>(i)] = 0.0f;
            }
        }
    }

    if (tid < BT) {
        if (tid < c_len) {
            const float av = hix2_h_bits2f(a_base[static_cast<uint64_t>(tid) * args.num_v_heads + hv]);
            const float bv = hix2_h_bits2f(b_base[static_cast<uint64_t>(tid) * args.num_v_heads + hv]);
            const float x_dt = av + dt_b;
            const float sp = (x_dt > 20.0f) ? x_dt : log1pf(expf(x_dt));
            s_g[tid] = neg_exp_a_log * sp;
            s_beta[tid] = 1.0f / (1.0f + expf(-bv));
        } else {
            s_g[tid] = 0.0f;
            s_beta[tid] = 0.0f;
        }
    }
    __syncthreads();

    if (tid == 0u) {
        for (uint32_t t = 1u; t < BT; ++t) {
            s_g[t] += s_g[t - 1u];
        }
        reinterpret_cast<G_PTR(float)>(args.decay_out_va)[static_cast<uint64_t>(hv) * num_chunks + chunk_idx] =
            expf(fminf(s_g[c_len - 1u], 0.0f));
    }
    __syncthreads();

    if (tid < BT) {
        s_bexp[tid] = (tid < c_len) ? (s_beta[tid] * expf(fminf(s_g[tid], 0.0f))) : 0.0f;
    }

    const float g_last = s_g[c_len - 1u];
    for (uint32_t t = wave; t < c_len; t += 8u) {
        const float dec_end = expf(fminf(g_last - s_g[t], 0.0f));
        const uint32_t d0 = lane * 4u;
        const f32x4 ke4 = {
            s_b[t][d0 + 0u] * dec_end,
            s_b[t][d0 + 1u] * dec_end,
            s_b[t][d0 + 2u] * dec_end,
            s_b[t][d0 + 3u] * dec_end,
        };
        *reinterpret_cast<G_PTR(f32x4)>(kend_base + static_cast<uint64_t>(t) * 128u + d0) = ke4;
    }

    if constexpr (BT == 16u) {
        const uint32_t i = tid >> 4;
        const uint32_t j = tid & 15u;
        if (j <= i && i < c_len) {
            float dot_qk = 0.0f;
            float dot_kk = 0.0f;
            #pragma unroll 4
            for (uint32_t d = 0u; d < 128u; d += 4u) {
                const float kj0 = s_b[j][d + 0u];
                const float kj1 = s_b[j][d + 1u];
                const float kj2 = s_b[j][d + 2u];
                const float kj3 = s_b[j][d + 3u];
                dot_qk += s_a[i][d + 0u] * kj0 + s_a[i][d + 1u] * kj1 +
                          s_a[i][d + 2u] * kj2 + s_a[i][d + 3u] * kj3;
                if (j < i) {
                    dot_kk += s_b[i][d + 0u] * kj0 + s_b[i][d + 1u] * kj1 +
                              s_b[i][d + 2u] * kj2 + s_b[i][d + 3u] * kj3;
                }
            }
            const float dec = expf(fminf(s_g[i] - s_g[j], 0.0f));
            s_p[i][j] = dec * dot_qk;
            s_m[i][j] = (j < i) ? (s_beta[i] * dec * dot_kk) : 0.0f;
        } else {
            s_p[i][j] = 0.0f;
            s_m[i][j] = 0.0f;
        }
    } else {
        const uint32_t i0 = tid >> 5;
        const uint32_t j = tid & 31u;
        float dot_qk[4] = { 0.0f, 0.0f, 0.0f, 0.0f };
        float dot_kk[4] = { 0.0f, 0.0f, 0.0f, 0.0f };
        for (uint32_t d = 0u; d < 128u; d += 4u) {
            const float kj0 = s_b[j][d + 0u];
            const float kj1 = s_b[j][d + 1u];
            const float kj2 = s_b[j][d + 2u];
            const float kj3 = s_b[j][d + 3u];
            #pragma unroll
            for (uint32_t r = 0u; r < 4u; ++r) {
                const uint32_t i = i0 + r * 8u;
                if (j <= i && i < c_len) {
                    dot_qk[r] += s_a[i][d + 0u] * kj0 + s_a[i][d + 1u] * kj1 +
                                 s_a[i][d + 2u] * kj2 + s_a[i][d + 3u] * kj3;
                    if (j < i) {
                        dot_kk[r] += s_b[i][d + 0u] * kj0 + s_b[i][d + 1u] * kj1 +
                                     s_b[i][d + 2u] * kj2 + s_b[i][d + 3u] * kj3;
                    }
                }
            }
        }
        #pragma unroll
        for (uint32_t r = 0u; r < 4u; ++r) {
            const uint32_t i = i0 + r * 8u;
            if (j <= i && i < c_len) {
                const float dec = expf(fminf(s_g[i] - s_g[j], 0.0f));
                s_p[i][j] = dec * dot_qk[r];
                s_m[i][j] = (j < i) ? (s_beta[i] * dec * dot_kk[r]) : 0.0f;
            } else {
                s_p[i][j] = 0.0f;
                s_m[i][j] = 0.0f;
            }
        }
    }
    __syncthreads();

    if (tid == 0u) s_m[0][0] = 1.0f;
    __syncthreads();
    if (tid < 32u) {
        for (uint32_t i = 1u; i < c_len; ++i) {
            if (tid < i) {
                float acc = -s_m[i][tid];
                for (uint32_t m = tid + 1u; m < i; ++m) {
                    acc -= s_m[i][m] * s_m[m][tid];
                }
                s_m[i][tid] = acc;
            } else if (tid == i) {
                s_m[i][i] = 1.0f;
            }
            asm volatile("s_waitcnt lgkmcnt(0)" ::: "memory");
        }
    }
    __syncthreads();

    const uint32_t d = tid & 127u;
    const uint32_t half = tid >> 7;
    constexpr uint32_t kRowsPerHalf = BT / 2u;

    // W = T @ diag(beta * exp(G)) @ K (interleaved rows for balanced half0/half1 MACs, zero global readback)
    float w_reg[kRowsPerHalf];
    #pragma unroll
    for (uint32_t r = 0u; r < kRowsPerHalf; ++r) w_reg[r] = 0.0f;
    #pragma unroll
    for (uint32_t r = 0u; r < kRowsPerHalf; r += 2u) {
        const uint32_t i0 = half + 2u * r;
        const uint32_t i1 = i0 + 2u;
        const bool act0 = (i0 < c_len);
        const bool act1 = (i1 < c_len);
        if (act0) {
            const uint32_t j_end = act1 ? i1 : i0;
            float sum0 = 0.0f;
            float sum1 = 0.0f;
            for (uint32_t j = 0u; j <= j_end; ++j) {
                const float bk = s_bexp[j] * s_b[j][d];
                if (j <= i0) sum0 += s_m[i0][j] * bk;
                if (act1) sum1 += s_m[i1][j] * bk;
            }
            w_reg[r] = sum0;
            w_base[static_cast<uint64_t>(i0) * 128u + d] = sum0;
            if (act1) {
                w_reg[r + 1u] = sum1;
                w_base[static_cast<uint64_t>(i1) * 128u + d] = sum1;
            }
        }
    }
    __syncthreads();
    #pragma unroll
    for (uint32_t r = 0u; r < kRowsPerHalf; ++r) {
        const uint32_t i = half + 2u * r;
        s_b[i][d] = (i < c_len) ? w_reg[r] : 0.0f;
    }
    __syncthreads();

    // Q_eff = diag(exp(G)) @ Q - P @ W
    #pragma unroll
    for (uint32_t r = 0u; r < kRowsPerHalf; r += 2u) {
        const uint32_t i0 = half + 2u * r;
        const uint32_t i1 = i0 + 2u;
        const bool act0 = (i0 < c_len);
        const bool act1 = (i1 < c_len);
        if (act0) {
            const uint32_t j_end = act1 ? i1 : i0;
            float pw0 = 0.0f;
            float pw1 = 0.0f;
            for (uint32_t j = 0u; j <= j_end; ++j) {
                const float wjd = s_b[j][d];
                if (j <= i0) pw0 += s_p[i0][j] * wjd;
                if (act1) pw1 += s_p[i1][j] * wjd;
            }
            qeff_base[static_cast<uint64_t>(i0) * 128u + d] =
                expf(fminf(s_g[i0], 0.0f)) * s_a[i0][d] - pw0;
            if (act1) {
                qeff_base[static_cast<uint64_t>(i1) * 128u + d] =
                    expf(fminf(s_g[i1], 0.0f)) * s_a[i1][d] - pw1;
            }
        }
    }
    __syncthreads();

    // V_scaled = diag(beta) @ V -> s_a
    for (uint32_t r = 0u; r < kRowsPerHalf; ++r) {
        const uint32_t i = half + 2u * r;
        if (i < c_len) {
            const float vv = hix2_h_bits2f(
                qkv_base[static_cast<uint64_t>(i) * qkv_stride + v_off + hv * 128u + d]);
            s_a[i][d] = s_beta[i] * vv;
        } else {
            s_a[i][d] = 0.0f;
        }
    }
    __syncthreads();

    // U_v = T @ V_scaled (zero global readback)
    float uv_reg[kRowsPerHalf];
    #pragma unroll
    for (uint32_t r = 0u; r < kRowsPerHalf; ++r) uv_reg[r] = 0.0f;
    #pragma unroll
    for (uint32_t r = 0u; r < kRowsPerHalf; r += 2u) {
        const uint32_t i0 = half + 2u * r;
        const uint32_t i1 = i0 + 2u;
        const bool act0 = (i0 < c_len);
        const bool act1 = (i1 < c_len);
        if (act0) {
            const uint32_t j_end = act1 ? i1 : i0;
            float sum0 = 0.0f;
            float sum1 = 0.0f;
            for (uint32_t j = 0u; j <= j_end; ++j) {
                const float vj = s_a[j][d];
                if (j <= i0) sum0 += s_m[i0][j] * vj;
                if (act1) sum1 += s_m[i1][j] * vj;
            }
            uv_reg[r] = sum0;
            uv_base[static_cast<uint64_t>(i0) * 128u + d] = sum0;
            if (act1) {
                uv_reg[r + 1u] = sum1;
                uv_base[static_cast<uint64_t>(i1) * 128u + d] = sum1;
            }
        }
    }
    __syncthreads();
    #pragma unroll
    for (uint32_t r = 0u; r < kRowsPerHalf; ++r) {
        const uint32_t i = half + 2u * r;
        s_a[i][d] = (i < c_len) ? uv_reg[r] : 0.0f;
    }
    __syncthreads();

    // O_intra = P @ U_v
    #pragma unroll
    for (uint32_t r = 0u; r < kRowsPerHalf; r += 2u) {
        const uint32_t i0 = half + 2u * r;
        const uint32_t i1 = i0 + 2u;
        const bool act0 = (i0 < c_len);
        const bool act1 = (i1 < c_len);
        if (act0) {
            const uint32_t j_end = act1 ? i1 : i0;
            float sum0 = 0.0f;
            float sum1 = 0.0f;
            for (uint32_t j = 0u; j <= j_end; ++j) {
                const float uj = s_a[j][d];
                if (j <= i0) sum0 += s_p[i0][j] * uj;
                if (act1) sum1 += s_p[i1][j] * uj;
            }
            ointra_base[static_cast<uint64_t>(i0) * 128u + d] = sum0;
            if (act1) {
                ointra_base[static_cast<uint64_t>(i1) * 128u + d] = sum1;
            }
        }
    }
}

extern "C" __global__ __launch_bounds__(256)
void hix2_qwen4_gdn_chunk_prep_16_f32(Hix2Qwen4GdnChunkPrepArgs args) {
    hix2_qwen4_gdn_chunk_prep_impl<16u>(args);
}

extern "C" __global__ __launch_bounds__(256)
void hix2_qwen4_gdn_chunk_prep_32_f32(Hix2Qwen4GdnChunkPrepArgs args) {
    hix2_qwen4_gdn_chunk_prep_impl<32u>(args);
}

__device__ __forceinline__ float hix2_gdn_dot16(
    f32x4 s0,
    f32x4 s1,
    f32x4 s2,
    f32x4 s3,
    const float* __restrict__ row_k) {
    float acc = 0.0f;
    {
        const f32x4 v0 = *reinterpret_cast<const f32x4*>(row_k + 0u);
        const f32x4 v1 = *reinterpret_cast<const f32x4*>(row_k + 4u);
        acc += s0[0] * v0[0] + s0[1] * v0[1] + s0[2] * v0[2] + s0[3] * v0[3] +
               s1[0] * v1[0] + s1[1] * v1[1] + s1[2] * v1[2] + s1[3] * v1[3];
    }
    __builtin_amdgcn_sched_barrier(0);
    {
        const f32x4 v2 = *reinterpret_cast<const f32x4*>(row_k + 8u);
        const f32x4 v3 = *reinterpret_cast<const f32x4*>(row_k + 12u);
        acc += s2[0] * v2[0] + s2[1] * v2[1] + s2[2] * v2[2] + s2[3] * v2[3] +
               s3[0] * v3[0] + s3[1] * v3[1] + s3[2] * v3[2] + s3[3] * v3[3];
    }
    return acc;
}

__device__ __forceinline__ float hix2_gdn_butterfly4_kgrp(
    float (&d)[4],
    uint32_t k_grp) {
    #pragma unroll
    for (uint32_t i = 0u; i < 4u; ++i) {
        d[i] += hix2_shfl_xor_f32<4>(d[i]);
    }
    #pragma unroll
    for (uint32_t i = 0u; i < 2u; ++i) {
        const float mine = ((k_grp & 2u) == 0u) ? d[i] : d[i + 2u];
        const float send = ((k_grp & 2u) == 0u) ? d[i + 2u] : d[i];
        d[i] = mine + hix2_shfl_xor_f32<2>(send);
    }
    const float mine = ((k_grp & 1u) == 0u) ? d[0] : d[1];
    const float send = ((k_grp & 1u) == 0u) ? d[1] : d[0];
    return mine + hix2_shfl_xor_f32<1>(send);
}

template <uint32_t BT>
__device__ __forceinline__ void hix2_qwen4_gdn_chunk_scan_impl(Hix2Qwen4GdnChunkScanArgs args) {
    const uint32_t hv = static_cast<uint32_t>(blockIdx.x);
    const uint32_t tile = static_cast<uint32_t>(blockIdx.y);
    const uint32_t num_tiles = static_cast<uint32_t>(gridDim.y);
    const uint32_t M = args.m_tokens;
    if (hv >= args.num_v_heads || (num_tiles != 8u && num_tiles != 12u) ||
        tile >= num_tiles || M == 0u || args.head_dim != 128u) return;

    const uint32_t tid = static_cast<uint32_t>(threadIdx.x);
    const uint32_t wave = tid >> 5;
    const uint32_t lane = tid & 31u;
    const uint32_t row_in_wave = lane >> 3;
    const uint32_t k_grp = lane & 7u;
    const uint32_t j_loc = wave * 4u + row_in_wave;
    const uint32_t tile_rows = (num_tiles == 8u) ? 16u : ((tile < 8u) ? 11u : 10u);
    const uint32_t j_base = (num_tiles == 8u) ? (tile * 16u) : ((tile < 8u) ? (tile * 11u) : (88u + (tile - 8u) * 10u));
    const uint32_t j = j_base + j_loc;
    const uint32_t k_off = k_grp * 16u;

    alignas(16) __shared__ float s_mat[BT][128];
    alignas(16) __shared__ float s_uv[BT][16];
    alignas(16) __shared__ float s_oi[BT][16];

    G_PTR(float) state_tile = reinterpret_cast<G_PTR(float)>(args.state_io_va) +
                              (static_cast<uint64_t>(hv) * 128u + j_base) * 128u;
    for (uint32_t p = tid; p < tile_rows * 32u; p += 128u) {
        const uint32_t r = p >> 5;
        const uint32_t d4 = (p & 31u) * 4u;
        *reinterpret_cast<f32x4*>(&s_mat[r][d4]) =
            *reinterpret_cast<G_CPTR(f32x4)>(state_tile + static_cast<uint64_t>(r) * 128u + d4);
    }
    __syncthreads();

    f32x4 s0 = { 0.0f, 0.0f, 0.0f, 0.0f };
    f32x4 s1 = { 0.0f, 0.0f, 0.0f, 0.0f };
    f32x4 s2 = { 0.0f, 0.0f, 0.0f, 0.0f };
    f32x4 s3 = { 0.0f, 0.0f, 0.0f, 0.0f };
    if (j_loc < tile_rows) {
        s0 = *reinterpret_cast<const f32x4*>(&s_mat[j_loc][k_off + 0u]);
        s1 = *reinterpret_cast<const f32x4*>(&s_mat[j_loc][k_off + 4u]);
        s2 = *reinterpret_cast<const f32x4*>(&s_mat[j_loc][k_off + 8u]);
        s3 = *reinterpret_cast<const f32x4*>(&s_mat[j_loc][k_off + 12u]);
    }
    __syncthreads();

    const uint64_t head_elems = static_cast<uint64_t>(hv) * M * 128u;
    const uint32_t num_chunks = (M + BT - 1u) / BT;
    for (uint32_t c = 0u; c < num_chunks; ++c) {
        const uint32_t c_start = c * BT;
        const uint32_t c_len = ((M - c_start) < BT) ? (M - c_start) : BT;
        const uint32_t total_f4 = c_len * 32u;
        {
            G_CPTR(float) w_head = reinterpret_cast<G_CPTR(float)>(args.w_va) + head_elems;
            for (uint32_t p = tid; p < total_f4; p += 128u) {
                const uint32_t t = p >> 5;
                const uint32_t d4 = (p & 31u) * 4u;
                *reinterpret_cast<f32x4*>(&s_mat[t][d4]) =
                    *reinterpret_cast<G_CPTR(f32x4)>(w_head + static_cast<uint64_t>(c_start + t) * 128u + d4);
            }
        }
        {
            G_CPTR(float) uv_head = reinterpret_cast<G_CPTR(float)>(args.uv_va) + head_elems;
            G_CPTR(float) ointra_head = reinterpret_cast<G_CPTR(float)>(args.ointra_va) + head_elems;
            for (uint32_t t = wave; t < c_len; t += 4u) {
                if (lane < tile_rows) {
                    const uint64_t tok_col = static_cast<uint64_t>(c_start + t) * 128u + j_base + lane;
                    s_uv[t][lane] = uv_head[tok_col];
                    s_oi[t][lane] = ointra_head[tok_col];
                }
            }
        }
        __syncthreads();

        #pragma nounroll
        for (uint32_t t0 = 0u; t0 < c_len; t0 += 4u) {
            float d[4] = { 0.f, 0.f, 0.f, 0.f };
            #pragma unroll
            for (uint32_t u = 0u; u < 4u; ++u) {
                if (t0 + u < c_len) {
                    d[u] = hix2_gdn_dot16(s0, s1, s2, s3, &s_mat[t0 + u][k_off]);
                }
                __builtin_amdgcn_sched_barrier(0);
            }
            const float sum = hix2_gdn_butterfly4_kgrp(d, k_grp);
            if (k_grp < 4u && j_loc < tile_rows && (t0 + k_grp) < c_len) {
                s_uv[t0 + k_grp][j_loc] -= sum;
            }
        }
        __syncthreads();

        {
            G_CPTR(float) qeff_head = reinterpret_cast<G_CPTR(float)>(args.qeff_va) + head_elems;
            for (uint32_t p = tid; p < total_f4; p += 128u) {
                const uint32_t t = p >> 5;
                const uint32_t d4 = (p & 31u) * 4u;
                *reinterpret_cast<f32x4*>(&s_mat[t][d4]) =
                    *reinterpret_cast<G_CPTR(f32x4)>(qeff_head + static_cast<uint64_t>(c_start + t) * 128u + d4);
            }
        }
        __syncthreads();

        {
            G_PTR(float) y_raw_base = reinterpret_cast<G_PTR(float)>(args.y_raw_va);
            #pragma nounroll
            for (uint32_t t0 = 0u; t0 < c_len; t0 += 4u) {
                float d[4] = { 0.f, 0.f, 0.f, 0.f };
                #pragma unroll
                for (uint32_t u = 0u; u < 4u; ++u) {
                    if (t0 + u < c_len) {
                        d[u] = hix2_gdn_dot16(s0, s1, s2, s3, &s_mat[t0 + u][k_off]);
                    }
                    __builtin_amdgcn_sched_barrier(0);
                }
                const float sum = hix2_gdn_butterfly4_kgrp(d, k_grp);
                if (k_grp < 4u && j_loc < tile_rows && (t0 + k_grp) < c_len) {
                    const uint32_t tt = t0 + k_grp;
                    y_raw_base[(static_cast<uint64_t>(c_start + tt) * args.num_v_heads + hv) * 128u + j] =
                        s_oi[tt][j_loc] + sum;
                }
            }
        }
        __syncthreads();

        {
            G_CPTR(float) kend_head = reinterpret_cast<G_CPTR(float)>(args.kend_va) + head_elems;
            for (uint32_t p = tid; p < total_f4; p += 128u) {
                const uint32_t t = p >> 5;
                const uint32_t d4 = (p & 31u) * 4u;
                *reinterpret_cast<f32x4*>(&s_mat[t][d4]) =
                    *reinterpret_cast<G_CPTR(f32x4)>(kend_head + static_cast<uint64_t>(c_start + t) * 128u + d4);
            }
        }
        __syncthreads();

        const float dec_c = reinterpret_cast<G_CPTR(float)>(args.decay_va)[static_cast<uint64_t>(hv) * num_chunks + c];
        s0 *= dec_c;
        s1 *= dec_c;
        s2 *= dec_c;
        s3 *= dec_c;
        #pragma nounroll
        for (uint32_t t = 0u; t < c_len; ++t) {
            const float ut = (j_loc < tile_rows) ? s_uv[t][j_loc] : 0.0f;
            {
                const f32x4 k0 = *reinterpret_cast<const f32x4*>(&s_mat[t][k_off + 0u]);
                const f32x4 k1 = *reinterpret_cast<const f32x4*>(&s_mat[t][k_off + 4u]);
                s0 += ut * k0;
                s1 += ut * k1;
            }
            __builtin_amdgcn_sched_barrier(0);
            {
                const f32x4 k2 = *reinterpret_cast<const f32x4*>(&s_mat[t][k_off + 8u]);
                const f32x4 k3 = *reinterpret_cast<const f32x4*>(&s_mat[t][k_off + 12u]);
                s2 += ut * k2;
                s3 += ut * k3;
            }
        }
        __syncthreads();
    }

    if (args.update_state != 0u) {
        if (j_loc < tile_rows) {
            *reinterpret_cast<f32x4*>(&s_mat[j_loc][k_off + 0u]) = s0;
            *reinterpret_cast<f32x4*>(&s_mat[j_loc][k_off + 4u]) = s1;
            *reinterpret_cast<f32x4*>(&s_mat[j_loc][k_off + 8u]) = s2;
            *reinterpret_cast<f32x4*>(&s_mat[j_loc][k_off + 12u]) = s3;
        }
        __syncthreads();
        for (uint32_t p = tid; p < tile_rows * 32u; p += 128u) {
            const uint32_t r = p >> 5;
            const uint32_t d4 = (p & 31u) * 4u;
            *reinterpret_cast<G_PTR(f32x4)>(state_tile + static_cast<uint64_t>(r) * 128u + d4) =
                *reinterpret_cast<const f32x4*>(&s_mat[r][d4]);
        }
    }
}

extern "C" __global__ __launch_bounds__(128)
void hix2_qwen4_gdn_chunk_scan_16_f32(Hix2Qwen4GdnChunkScanArgs args) {
    hix2_qwen4_gdn_chunk_scan_impl<16u>(args);
}

extern "C" __global__ __launch_bounds__(128)
void hix2_qwen4_gdn_chunk_scan_32_f32(Hix2Qwen4GdnChunkScanArgs args) {
    hix2_qwen4_gdn_chunk_scan_impl<32u>(args);
}
