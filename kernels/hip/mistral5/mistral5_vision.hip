// HIX2-KIR Mistral-5-Nano Pixtral Vision Transformer + VCN NV12 Preprocessing Kernels (Wave32 RDNA2/RDNA3)

#include "hix2_common.h"
#include "hix2_kir_epilogue.h"
#include "hix2_kir_gemm.h"
#include "hix2_kir_norm.h"
#include "hix2_kir_vision.h"
#include "hix2_wmma.h"
#include "mistral5/hix2_mistral5_abi.h"

namespace {

__device__ __forceinline__ int m5v_clamp_i(int v, int lo, int hi) {
    return (v < lo) ? lo : ((v > hi) ? hi : v);
}

// Keys cubic kernel (a = -0.75, matching OpenCV cv2.INTER_CUBIC).
__device__ __forceinline__ void m5v_cubic_weights(float f, float w[4]) {
    constexpr float A = -0.75f;
    const float x0 = 1.0f + f;
    const float x1 = f;
    const float x2 = 1.0f - f;
    const float x3 = 2.0f - f;
    w[0] = ((A * x0 - 5.0f * A) * x0 + 8.0f * A) * x0 - 4.0f * A;
    w[1] = ((A + 2.0f) * x1 - (A + 3.0f)) * x1 * x1 + 1.0f;
    w[2] = ((A + 2.0f) * x2 - (A + 3.0f)) * x2 * x2 + 1.0f;
    w[3] = ((A * x3 - 5.0f * A) * x3 + 8.0f * A) * x3 - 4.0f * A;
}

__device__ __forceinline__ float m5v_gelu_tanh(float x) {
    const float t = 0.7978845608028654f * (x + 0.044715f * x * x * x);
    const float at = fabsf(t);
    if (at >= 10.0f) return (t >= 0.0f) ? x : 0.0f;
    const float e = hw_exp2_f32(-2.0f * at * HIX2_LOG2E);
    const float th = (1.0f - e) / (1.0f + e);
    return 0.5f * x * (1.0f + ((t >= 0.0f) ? th : -th));
}

using VitGemmSched = hix2_kir::KirTileSchedule<64, 128, 32, 4, 8, 2, 0, 1, true, 0>;

struct M5VitEpilogue {
    G_PTR(uint16_t) c16;
    G_CPTR(uint16_t) res16;
    int ldc;
    uint32_t epi; // 0: plain f16, 1: res_add f16, 2: gelu_tanh, 3: gelu_erf, 4: res_add f32, 5: plain f32

    struct ColData {};
    __device__ __forceinline__ ColData load_col(int, int) const { return {}; }

    __device__ __forceinline__ void store(int row, int col, float v, ColData) const {
        const uint64_t off = static_cast<uint64_t>(row) * static_cast<uint64_t>(ldc) + static_cast<uint64_t>(col);
        if (epi == 4u) {
            G_CPTR(float) r32 = reinterpret_cast<G_CPTR(float)>(res16);
            G_PTR(float) c32 = reinterpret_cast<G_PTR(float)>(c16);
            c32[off] = ((r32 != nullptr) ? r32[off] : 0.0f) + v;
            return;
        }
        if (epi == 5u) {
            reinterpret_cast<G_PTR(float)>(c16)[off] = v;
            return;
        }
        float out_f = v;
        if (epi == 1u && res16 != nullptr) {
            out_f = hix2_h_bits2f(res16[off]) + v;
        } else if (epi == 2u) {
            out_f = m5v_gelu_tanh(v);
        } else if (epi == 3u) {
            out_f = hix2_kir::kir_gelu_erf(v);
        }
        c16[off] = hix2_f2h_bits(out_f);
    }
};

} // namespace

// Grid: (ceil(width/256), height, 1), Block: (256)
extern "C" __global__ __launch_bounds__(256)
void hix2_mistral5_nv12_to_rgb(Hix2Mistral5Nv12ToRgbArgs args) {
    hix2_kir_vision::nv12_to_rgb_u8_run(
        args.y_va, args.uv_va, args.rgb_va,
        args.width, args.height, args.y_pitch, args.uv_pitch, args.is_gray);
}

// Separable horizontal OpenCV Keys bicubic resize: uint8 RGB [src_h, src_w, 3] -> f32 [src_h, dst_w, 3]
// Grid: (ceil(dst_w/32), ceil(src_h/8), 1), Block: (256)
extern "C" __global__ __launch_bounds__(256)
void hix2_mistral5_resize_h(Hix2Mistral5ResizeHArgs args) {
    const int tid = static_cast<int>(threadIdx.x);
    const int dx = static_cast<int>(blockIdx.x) * 32 + (tid & 31);
    const int sy = static_cast<int>(blockIdx.y) * 8 + (tid >> 5);
    if (dx >= static_cast<int>(args.dst_w) || sy >= static_cast<int>(args.src_h)) return;

    const float scale = static_cast<float>(args.src_w) / static_cast<float>(args.dst_w);
    const float sx_f = (static_cast<float>(dx) + 0.5f) * scale - 0.5f;
    const int sx0 = static_cast<int>(floorf(sx_f));
    float w[4];
    m5v_cubic_weights(sx_f - static_cast<float>(sx0), w);

    const int sw_max = static_cast<int>(args.src_w) - 1;
    const int ix0 = m5v_clamp_i(sx0 - 1, 0, sw_max);
    const int ix1 = m5v_clamp_i(sx0 + 0, 0, sw_max);
    const int ix2 = m5v_clamp_i(sx0 + 1, 0, sw_max);
    const int ix3 = m5v_clamp_i(sx0 + 2, 0, sw_max);

    G_CPTR(uint8_t) row = reinterpret_cast<G_CPTR(uint8_t)>(args.rgb_va) +
                           static_cast<uint64_t>(sy) * args.src_w * 3ull;
    G_PTR(float) dst = reinterpret_cast<G_PTR(float)>(args.tmp_va) +
                       (static_cast<uint64_t>(sy) * args.dst_w + static_cast<uint64_t>(dx)) * 3ull;
    #pragma unroll
    for (int c = 0; c < 3; ++c) {
        const float p0 = static_cast<float>(row[static_cast<uint64_t>(ix0) * 3u + c]);
        const float p1 = static_cast<float>(row[static_cast<uint64_t>(ix1) * 3u + c]);
        const float p2 = static_cast<float>(row[static_cast<uint64_t>(ix2) * 3u + c]);
        const float p3 = static_cast<float>(row[static_cast<uint64_t>(ix3) * 3u + c]);
        dst[c] = p0 * w[0] + p1 * w[1] + p2 * w[2] + p3 * w[3];
    }
}

// Separable vertical OpenCV Keys bicubic resize + CLIP normalize + [C, ps, ps] patchify (padded to patch_k_pad)
// Grid: (n_patches, 1, 1), Block: (256)
extern "C" __global__ __launch_bounds__(256)
void hix2_mistral5_resize_v_patchify(Hix2Mistral5ResizeVPatchifyArgs args) {
    const uint32_t p = static_cast<uint32_t>(blockIdx.x);
    const uint32_t ps = args.patch_size;
    const uint32_t grid_w = args.dst_w / ps;
    const uint32_t grid_h = args.dst_h / ps;
    if (p >= grid_w * grid_h) return;

    const uint32_t py = p / grid_w;
    const uint32_t px = p % grid_w;
    const uint32_t pix_per_patch = ps * ps;
    const uint32_t patch_k_raw = 3u * pix_per_patch;
    const uint32_t tid = static_cast<uint32_t>(threadIdx.x);

    G_CPTR(float) src = reinterpret_cast<G_CPTR(float)>(args.tmp_va);
    G_PTR(uint16_t) dst = reinterpret_cast<G_PTR(uint16_t)>(args.out_patches_va) +
                          static_cast<uint64_t>(p) * args.patch_k_pad;

    const float scale_y = static_cast<float>(args.src_h) / static_cast<float>(args.dst_h);
    const int sh_max = static_cast<int>(args.src_h) - 1;

    for (uint32_t k = tid; k < pix_per_patch; k += 256u) {
        const uint32_t dy = k / ps;
        const uint32_t dx = k % ps;
        const uint32_t oy = py * ps + dy;
        const uint32_t ox = px * ps + dx;

        const float sy_f = (static_cast<float>(oy) + 0.5f) * scale_y - 0.5f;
        const int sy0 = static_cast<int>(floorf(sy_f));
        float w[4];
        m5v_cubic_weights(sy_f - static_cast<float>(sy0), w);

        const int iy0 = m5v_clamp_i(sy0 - 1, 0, sh_max);
        const int iy1 = m5v_clamp_i(sy0 + 0, 0, sh_max);
        const int iy2 = m5v_clamp_i(sy0 + 1, 0, sh_max);
        const int iy3 = m5v_clamp_i(sy0 + 2, 0, sh_max);

        const uint64_t stride = static_cast<uint64_t>(args.dst_w) * 3ull;
        const uint64_t col_off = static_cast<uint64_t>(ox) * 3ull;
        #pragma unroll
        for (int c = 0; c < 3; ++c) {
            const float v0 = src[static_cast<uint64_t>(iy0) * stride + col_off + c];
            const float v1 = src[static_cast<uint64_t>(iy1) * stride + col_off + c];
            const float v2 = src[static_cast<uint64_t>(iy2) * stride + col_off + c];
            const float v3 = src[static_cast<uint64_t>(iy3) * stride + col_off + c];
            const float px_val = v0 * w[0] + v1 * w[1] + v2 * w[2] + v3 * w[3];
            const float clamped = fminf(fmaxf(px_val, 0.0f), 255.0f);
            const float norm = (clamped * (1.0f / 255.0f) - args.mean[c]) * args.inv_std[c];
            dst[static_cast<uint32_t>(c) * pix_per_patch + k] = hix2_f2h_bits(norm);
        }
    }

    for (uint32_t k = patch_k_raw + tid; k < args.patch_k_pad; k += 256u) {
        dst[k] = 0u;
    }
}

// Grid: (m_tokens, 1, 1), Block: (256)
extern "C" __global__ __launch_bounds__(256)
void hix2_mistral5_vit_rmsnorm_f16(Hix2Mistral5VitRmsNormArgs args) {
    const uint32_t t = static_cast<uint32_t>(blockIdx.x);
    if (t >= args.m_tokens) return;
    const uint32_t tid = static_cast<uint32_t>(threadIdx.x);
    __shared__ float s_red[8];

    G_CPTR(uint16_t) x = reinterpret_cast<G_CPTR(uint16_t)>(args.x_va) + static_cast<uint64_t>(t) * args.dim;
    G_CPTR(uint16_t) w = reinterpret_cast<G_CPTR(uint16_t)>(args.w_va);
    G_PTR(uint16_t) out = reinterpret_cast<G_PTR(uint16_t)>(args.out_va) + static_cast<uint64_t>(t) * args.dim;

    if (args.flags == 0u && args.dim <= 2048u && (args.dim & 7u) == 0u) {
        hix2_kir::kir_lfm3_rmsnorm_vec_256(x, w, nullptr, out, args.dim, args.eps, tid, s_red);
        return;
    }

    G_CPTR(float) x_f32 = reinterpret_cast<G_CPTR(float)>(args.x_va) + static_cast<uint64_t>(t) * args.dim;
    G_PTR(float) out_f32 = reinterpret_cast<G_PTR(float)>(args.out_va) + static_cast<uint64_t>(t) * args.dim;
    if ((args.flags & 4u) != 0u) {
        for (uint32_t d = tid; d < args.dim; d += 256u) {
            out[d] = hix2_f2h_bits(x_f32[d]);
        }
        return;
    }

    const bool in_f32 = (args.flags & 1u) != 0u;
    const bool out_f32_en = (args.flags & 2u) != 0u;
    float sq = 0.0f;
    for (uint32_t d = tid; d < args.dim; d += 256u) {
        const float v = in_f32 ? x_f32[d] : hix2_h_bits2f(x[d]);
        sq += v * v;
    }
    const float inv = rsqrtf(hix2_kir::kir_block_sum_256_f32(sq, s_red) / static_cast<float>(args.dim) + args.eps);
    for (uint32_t d = tid; d < args.dim; d += 256u) {
        const float xv = in_f32 ? x_f32[d] : hix2_h_bits2f(x[d]);
        const float yv = xv * inv * hix2_h_bits2f(w[d]);
        if (out_f32_en) {
            out_f32[d] = yv;
        } else {
            out[d] = hix2_f2h_bits(yv);
        }
    }
}

// Grid: (ceil(m/64) * ceil(n/128), 1, 1), Block: (256)
extern "C" __global__ __launch_bounds__(256)
void hix2_mistral5_vit_gemm_f16(Hix2Mistral5VitGemmArgs args) {
    const int ntm = (static_cast<int>(args.m) + VitGemmSched::BM - 1) / VitGemmSched::BM;
    const int ntn = (static_cast<int>(args.n) + VitGemmSched::BN - 1) / VitGemmSched::BN;
    int tm = 0, tn = 0;
    hix2_kir::kir_rasterize_tile<VitGemmSched::RAST>(static_cast<int>(blockIdx.x), ntm, ntn, tm, tn);
    if (tm >= ntm || tn >= ntn) return;

    const M5VitEpilogue ep{
        reinterpret_cast<G_PTR(uint16_t)>(args.c_va),
        reinterpret_cast<G_CPTR(uint16_t)>(args.res_va),
        static_cast<int>(args.ldc),
        args.epilogue_kind,
    };
    hix2_kir::kir_dense_gemm_run<VitGemmSched, true>(
        static_cast<int>(args.m),
        static_cast<int>(args.n),
        static_cast<int>(args.k),
        static_cast<int>(args.lda),
        static_cast<int>(args.ldw),
        tm,
        tn,
        args.a_va,
        args.w_va,
        ep);
}

// Mistral native Pixtral 2D axial complex-pair RoPE in-place on Q (offset 0) & K (offset n_heads * head_dim)
// Grid: (m_patches, 1, 1), Block: (256)
extern "C" __global__ __launch_bounds__(256)
void hix2_mistral5_vit_qkv_rope_f16(Hix2Mistral5VitQkvRopeArgs args) {
    const uint32_t p = static_cast<uint32_t>(blockIdx.x);
    if (p >= args.m_patches) return;

    const uint32_t py = p / args.grid_w;
    const uint32_t px = p % args.grid_w;
    const uint32_t half_d = args.head_dim >> 1;
    const uint32_t quarter_d = half_d >> 1;
    const uint32_t total_pairs = args.n_heads * half_d;
    const uint32_t q_dim = args.n_heads * args.head_dim;
    const float inv_d = 1.0f / static_cast<float>(args.head_dim);
    const float log2_theta = log2f(args.rope_theta);

    G_PTR(uint32_t) row32 = reinterpret_cast<G_PTR(uint32_t)>(
        reinterpret_cast<G_PTR(uint16_t)>(args.qkv_va) + static_cast<uint64_t>(p) * args.qkv_stride);

    for (uint32_t idx = static_cast<uint32_t>(threadIdx.x); idx < total_pairs; idx += 256u) {
        const uint32_t h = idx / half_d;
        const uint32_t k = idx % half_d;
        const uint32_t exp_idx = (k < quarter_d) ? (4u * k) : (4u * (k - quarter_d) + 2u);
        const float pos = (k < quarter_d) ? static_cast<float>(py) : static_cast<float>(px);
        const float inv_freq = exp2f(-log2_theta * static_cast<float>(exp_idx) * inv_d);
        float s = 0.0f, c = 1.0f;
        sincosf(pos * inv_freq, &s, &c);

        const uint32_t q_pair_off = (h * args.head_dim + 2u * k) >> 1;
        const uint32_t k_pair_off = (q_dim + h * args.head_dim + 2u * k) >> 1;

        float q0, q1, k0, k1;
        hix2_unpack_h2_word(row32[q_pair_off], q0, q1);
        hix2_unpack_h2_word(row32[k_pair_off], k0, k1);
        row32[q_pair_off] = hix2_pack_h2_bits(q0 * c - q1 * s, q0 * s + q1 * c);
        row32[k_pair_off] = hix2_pack_h2_bits(k0 * c - k1 * s, k0 * s + k1 * c);
    }
}

namespace {

template <int HD>
__device__ __forceinline__ void vit_attn_run(Hix2Mistral5VitAttnArgs args) {
    const uint32_t head = static_cast<uint32_t>(blockIdx.x);
    if (head >= args.n_heads) return;
    const uint32_t D_STRIDE = args.qkv_stride;
    const uint32_t M = args.m_patches;
    const uint32_t q_off = head * static_cast<uint32_t>(HD);
    const uint32_t qkv_dim = args.n_heads * static_cast<uint32_t>(HD);
    const uint32_t k_off = qkv_dim + q_off;
    const uint32_t v_off = 2u * qkv_dim + q_off;
    const uint32_t tid = static_cast<uint32_t>(threadIdx.x);
    constexpr uint32_t HD2 = static_cast<uint32_t>(HD >> 1);

    G_CPTR(uint16_t) qkv16 = reinterpret_cast<G_CPTR(uint16_t)>(args.qkv_va);
    G_PTR(uint16_t) out16 = reinterpret_cast<G_PTR(uint16_t)>(args.out_va);

#if defined(HIX2_RDNA3)
    constexpr uint32_t BQ = 64u;
    constexpr uint32_t BKV = 16u;
    constexpr uint32_t V_STRIDE_H = 24u;
    constexpr int DTILES = HD >> 4;
    const uint32_t q0 = static_cast<uint32_t>(blockIdx.y) * BQ;
    if (q0 >= M) return;

    __shared__ __attribute__((aligned(16))) uint16_t s_q[BQ * static_cast<uint32_t>(HD)];
    __shared__ __attribute__((aligned(16))) uint16_t s_k[BKV * static_cast<uint32_t>(HD)];
    __shared__ __attribute__((aligned(16))) uint16_t s_v[static_cast<uint32_t>(HD) * V_STRIDE_H];
    __shared__ __attribute__((aligned(16))) uint16_t s_p[4][16][16];

    for (uint32_t idx = tid; idx < BQ * HD2; idx += 128u) {
        const uint32_t qr = idx / HD2;
        const uint32_t d2 = idx % HD2;
        const uint32_t q_glob = q0 + qr;
        uint32_t val = 0u;
        if (q_glob < M) {
            val = reinterpret_cast<G_CPTR(uint32_t)>(qkv16 + static_cast<uint64_t>(q_glob) * D_STRIDE + q_off)[d2];
        }
        reinterpret_cast<uint32_t*>(s_q + qr * static_cast<uint32_t>(HD))[d2] = val;
    }

    const int wave = static_cast<int>(tid >> 5);
    const int lane = static_cast<int>(tid & 31u);
    const int l16 = lane & 15;

    hix2_f32x8 acc_o[DTILES];
    float m_row[8];
    float l_row[8];
    #pragma unroll
    for (int t = 0; t < DTILES; ++t) acc_o[t] = hix2_f32x8{0, 0, 0, 0, 0, 0, 0, 0};
    #pragma unroll
    for (int i = 0; i < 8; ++i) {
        m_row[i] = -1e30f;
        l_row[i] = 0.0f;
    }

    __syncthreads();

    for (uint32_t kv0 = 0; kv0 < M; kv0 += BKV) {
        for (uint32_t idx = tid; idx < BKV * HD2; idx += 128u) {
            const uint32_t kr = idx / HD2;
            const uint32_t d2 = idx % HD2;
            const uint32_t k_glob = kv0 + kr;
            uint32_t kv_pair = 0u;
            uint32_t vv_pair = 0u;
            if (k_glob < M) {
                kv_pair = reinterpret_cast<G_CPTR(uint32_t)>(qkv16 + static_cast<uint64_t>(k_glob) * D_STRIDE + k_off)[d2];
                vv_pair = reinterpret_cast<G_CPTR(uint32_t)>(qkv16 + static_cast<uint64_t>(k_glob) * D_STRIDE + v_off)[d2];
            }
            reinterpret_cast<uint32_t*>(s_k + kr * static_cast<uint32_t>(HD))[d2] = kv_pair;
            s_v[(2u * d2 + 0u) * V_STRIDE_H + kr] = static_cast<uint16_t>(vv_pair & 0xffffu);
            s_v[(2u * d2 + 1u) * V_STRIDE_H + kr] = static_cast<uint16_t>(vv_pair >> 16);
        }
        __syncthreads();

        hix2_f32x8 acc_s = hix2_f32x8{0, 0, 0, 0, 0, 0, 0, 0};
        #pragma unroll
        for (int dt = 0; dt < DTILES; ++dt) {
            const uint16_t* qp = s_q + (static_cast<uint32_t>(wave) * 16u + static_cast<uint32_t>(l16)) * static_cast<uint32_t>(HD) + static_cast<uint32_t>(dt) * 16u;
            const uint16_t* kp = s_k + static_cast<uint32_t>(l16) * static_cast<uint32_t>(HD) + static_cast<uint32_t>(dt) * 16u;
            const v4u32 qlo = *reinterpret_cast<const v4u32*>(qp);
            const v4u32 qhi = *reinterpret_cast<const v4u32*>(qp + 8);
            const v4u32 klo = *reinterpret_cast<const v4u32*>(kp);
            const v4u32 khi = *reinterpret_cast<const v4u32*>(kp + 8);
            acc_s = hix2_wmma_f32_f16(hix2_wmma_pack_f16x16(qlo, qhi), hix2_wmma_pack_f16x16(klo, khi), acc_s);
        }

        const uint32_t col = static_cast<uint32_t>(hix2_wmma_col(lane));
        const bool col_valid = (kv0 + col) < M;
        #pragma unroll
        for (int i = 0; i < 8; ++i) {
            const float s_val = col_valid ? (acc_s[i] * args.scale) : -1e30f;
            float m_tile = s_val;
            m_tile = fmaxf(m_tile, hix2_shfl_xor_f32<1>(m_tile));
            m_tile = fmaxf(m_tile, hix2_shfl_xor_f32<2>(m_tile));
            m_tile = fmaxf(m_tile, hix2_shfl_xor_f32<4>(m_tile));
            m_tile = fmaxf(m_tile, hix2_shfl_xor_f32<8>(m_tile));
            const float m_new = fmaxf(m_row[i], m_tile);
            const float alpha = (m_row[i] < -1e20f) ? 0.0f : hw_exp2_f32((m_row[i] - m_new) * HIX2_LOG2E);
            const float p_val = col_valid ? hw_exp2_f32((s_val - m_new) * HIX2_LOG2E) : 0.0f;
            float p_sum = p_val;
            p_sum = hix2_dpp_add_step<1>(p_sum);
            p_sum = hix2_dpp_add_step<2>(p_sum);
            p_sum = hix2_dpp_add_step<4>(p_sum);
            p_sum = hix2_dpp_add_step<8>(p_sum);
            l_row[i] = l_row[i] * alpha + p_sum;
            m_row[i] = m_new;

            const int r_loc = hix2_wmma_row(lane, i);
            s_p[wave][r_loc][col] = hix2_f2h_bits(p_val);

            #pragma unroll
            for (int dt = 0; dt < DTILES; ++dt) {
                acc_o[dt][i] *= alpha;
            }
        }
        __syncthreads();

        const uint16_t* pp = &s_p[wave][l16][0];
        const v4u32 plo = *reinterpret_cast<const v4u32*>(pp);
        const v4u32 phi = *reinterpret_cast<const v4u32*>(pp + 8);
        const hix2_f16x16 pf = hix2_wmma_pack_f16x16(plo, phi);

        #pragma unroll
        for (int dt = 0; dt < DTILES; ++dt) {
            const uint16_t* vp = s_v + (static_cast<uint32_t>(dt * 16 + l16)) * V_STRIDE_H;
            const v4u32 vlo = *reinterpret_cast<const v4u32*>(vp);
            const v4u32 vhi = *reinterpret_cast<const v4u32*>(vp + 8);
            acc_o[dt] = hix2_wmma_f32_f16(pf, hix2_wmma_pack_f16x16(vlo, vhi), acc_o[dt]);
        }
        __syncthreads();
    }

    const uint32_t col = static_cast<uint32_t>(hix2_wmma_col(lane));
    #pragma unroll
    for (int i = 0; i < 8; ++i) {
        const uint32_t row = q0 + static_cast<uint32_t>(wave) * 16u + static_cast<uint32_t>(hix2_wmma_row(lane, i));
        if (row < M) {
            const float inv_l = (l_row[i] > 0.0f) ? (1.0f / l_row[i]) : 0.0f;
            #pragma unroll
            for (int dt = 0; dt < DTILES; ++dt) {
                const uint32_t d = static_cast<uint32_t>(dt) * 16u + col;
                out16[static_cast<uint64_t>(row) * qkv_dim + q_off + d] = hix2_f2h_bits(acc_o[dt][i] * inv_l);
            }
        }
    }
#else
    constexpr uint32_t BQ = 16u;
    constexpr uint32_t BKV = 32u;
    constexpr int PAIRS = HD >> 4;
    const uint32_t q0 = static_cast<uint32_t>(blockIdx.y) * BQ;
    if (q0 >= M) return;

    __shared__ __attribute__((aligned(16))) uint32_t s_k[BKV * HD2];
    __shared__ __attribute__((aligned(16))) uint32_t s_v[BKV * HD2];

    const uint32_t row_loc = tid >> 3;
    const uint32_t sub = tid & 7u;
    const uint32_t q_glob = q0 + row_loc;
    const uint32_t lane_pair_base = sub * static_cast<uint32_t>(PAIRS);

    uint32_t q_reg[PAIRS];
    float o_reg[PAIRS * 2];
    #pragma unroll
    for (int k = 0; k < PAIRS * 2; ++k) o_reg[k] = 0.0f;

    if (q_glob < M) {
        G_CPTR(uint32_t) q_ptr = reinterpret_cast<G_CPTR(uint32_t)>(qkv16 + static_cast<uint64_t>(q_glob) * D_STRIDE + q_off) + lane_pair_base;
        #pragma unroll
        for (int k = 0; k < PAIRS; ++k) {
            q_reg[k] = q_ptr[k];
        }
    } else {
        #pragma unroll
        for (int k = 0; k < PAIRS; ++k) q_reg[k] = 0u;
    }

    float m_reg = -1e30f;
    float l_reg = 0.0f;

    for (uint32_t kv0 = 0; kv0 < M; kv0 += BKV) {
        for (uint32_t idx = tid; idx < BKV * HD2; idx += 128u) {
            const uint32_t kr = idx / HD2;
            const uint32_t d2 = idx % HD2;
            const uint32_t k_glob = kv0 + kr;
            uint32_t kp = 0u;
            uint32_t vp = 0u;
            if (k_glob < M) {
                kp = reinterpret_cast<G_CPTR(uint32_t)>(qkv16 + static_cast<uint64_t>(k_glob) * D_STRIDE + k_off)[d2];
                vp = reinterpret_cast<G_CPTR(uint32_t)>(qkv16 + static_cast<uint64_t>(k_glob) * D_STRIDE + v_off)[d2];
            }
            s_k[kr * HD2 + d2] = kp;
            s_v[kr * HD2 + d2] = vp;
        }
        __syncthreads();

        const uint32_t kv_lim = ((M - kv0) < BKV) ? (M - kv0) : BKV;
        uint32_t kv = 0u;
        for (; kv + 4u <= kv_lim; kv += 4u) {
            float d0 = 0.0f, d1 = 0.0f, d2 = 0.0f, d3 = 0.0f;
            const uint32_t* kp0 = s_k + (kv + 0u) * HD2 + lane_pair_base;
            const uint32_t* kp1 = s_k + (kv + 1u) * HD2 + lane_pair_base;
            const uint32_t* kp2 = s_k + (kv + 2u) * HD2 + lane_pair_base;
            const uint32_t* kp3 = s_k + (kv + 3u) * HD2 + lane_pair_base;
            #pragma unroll
            for (int k = 0; k < PAIRS; ++k) {
                d0 = hix2_dot2_u32(q_reg[k], kp0[k], d0);
                d1 = hix2_dot2_u32(q_reg[k], kp1[k], d1);
                d2 = hix2_dot2_u32(q_reg[k], kp2[k], d2);
                d3 = hix2_dot2_u32(q_reg[k], kp3[k], d3);
            }
            d0 = hix2_dpp_add_step<1>(d0); d1 = hix2_dpp_add_step<1>(d1);
            d2 = hix2_dpp_add_step<1>(d2); d3 = hix2_dpp_add_step<1>(d3);
            d0 = hix2_dpp_add_step<2>(d0); d1 = hix2_dpp_add_step<2>(d1);
            d2 = hix2_dpp_add_step<2>(d2); d3 = hix2_dpp_add_step<2>(d3);
            d0 = hix2_dpp_add_step<4>(d0); d1 = hix2_dpp_add_step<4>(d1);
            d2 = hix2_dpp_add_step<4>(d2); d3 = hix2_dpp_add_step<4>(d3);
            const float s0 = d0 * args.scale;
            const float s1 = d1 * args.scale;
            const float s2 = d2 * args.scale;
            const float s3 = d3 * args.scale;
            const float m_tile = fmaxf(fmaxf(s0, s1), fmaxf(s2, s3));
            const float m_new = fmaxf(m_reg, m_tile);
            const float alpha = (m_reg < -1e20f) ? 0.0f : hw_exp2_f32((m_reg - m_new) * HIX2_LOG2E);
            const float p0 = hw_exp2_f32((s0 - m_new) * HIX2_LOG2E);
            const float p1 = hw_exp2_f32((s1 - m_new) * HIX2_LOG2E);
            const float p2 = hw_exp2_f32((s2 - m_new) * HIX2_LOG2E);
            const float p3 = hw_exp2_f32((s3 - m_new) * HIX2_LOG2E);
            l_reg = l_reg * alpha + p0 + p1 + p2 + p3;
            m_reg = m_new;

            const uint32_t* vp0 = s_v + (kv + 0u) * HD2 + lane_pair_base;
            const uint32_t* vp1 = s_v + (kv + 1u) * HD2 + lane_pair_base;
            const uint32_t* vp2 = s_v + (kv + 2u) * HD2 + lane_pair_base;
            const uint32_t* vp3 = s_v + (kv + 3u) * HD2 + lane_pair_base;
            #pragma unroll
            for (int k = 0; k < PAIRS; ++k) {
                float a0, a1, b0, b1, c0, c1, e0, e1;
                hix2_unpack_h2_word(vp0[k], a0, a1);
                hix2_unpack_h2_word(vp1[k], b0, b1);
                hix2_unpack_h2_word(vp2[k], c0, c1);
                hix2_unpack_h2_word(vp3[k], e0, e1);
                o_reg[2 * k + 0] = o_reg[2 * k + 0] * alpha + p0 * a0 + p1 * b0 + p2 * c0 + p3 * e0;
                o_reg[2 * k + 1] = o_reg[2 * k + 1] * alpha + p0 * a1 + p1 * b1 + p2 * c1 + p3 * e1;
            }
        }
        for (; kv < kv_lim; ++kv) {
            float d0 = 0.0f;
            const uint32_t* kp0 = s_k + kv * HD2 + lane_pair_base;
            #pragma unroll
            for (int k = 0; k < PAIRS; ++k) {
                d0 = hix2_dot2_u32(q_reg[k], kp0[k], d0);
            }
            d0 = hix2_dpp_add_step<1>(d0);
            d0 = hix2_dpp_add_step<2>(d0);
            d0 = hix2_dpp_add_step<4>(d0);
            const float s0 = d0 * args.scale;
            const float m_new = fmaxf(m_reg, s0);
            const float alpha = (m_reg < -1e20f) ? 0.0f : hw_exp2_f32((m_reg - m_new) * HIX2_LOG2E);
            const float p0 = hw_exp2_f32((s0 - m_new) * HIX2_LOG2E);
            l_reg = l_reg * alpha + p0;
            m_reg = m_new;
            const uint32_t* vp0 = s_v + kv * HD2 + lane_pair_base;
            #pragma unroll
            for (int k = 0; k < PAIRS; ++k) {
                float a0, a1;
                hix2_unpack_h2_word(vp0[k], a0, a1);
                o_reg[2 * k + 0] = o_reg[2 * k + 0] * alpha + p0 * a0;
                o_reg[2 * k + 1] = o_reg[2 * k + 1] * alpha + p0 * a1;
            }
        }
        __syncthreads();
    }

    if (q_glob < M) {
        const float inv_l = (l_reg > 0.0f) ? (1.0f / l_reg) : 0.0f;
        G_PTR(uint32_t) dst32 = reinterpret_cast<G_PTR(uint32_t)>(out16 + static_cast<uint64_t>(q_glob) * qkv_dim + q_off) + lane_pair_base;
        #pragma unroll
        for (int k = 0; k < PAIRS; ++k) {
            dst32[k] = hix2_pack_h2_bits(o_reg[2 * k + 0] * inv_l, o_reg[2 * k + 1] * inv_l);
        }
    }
#endif
}

} // namespace

// Bidirectional ViT FlashAttention for head_dim in {64, 128}
// Grid: (n_heads, ceil(m_patches / BQ), 1), Block: (128)
extern "C" __global__ __launch_bounds__(128)
void hix2_mistral5_vit_attn_f16(Hix2Mistral5VitAttnArgs args) {
    if (args.head_dim == 128u) {
        vit_attn_run<128>(args);
    } else if (args.head_dim == 64u) {
        vit_attn_run<64>(args);
    }
}

// SwiGLU activation: [M, 2 * inter_dim] -> [M, inter_dim]
// Grid: (m_tokens, ceil((inter_dim / 2) / 256), 1), Block: (256)
extern "C" __global__ __launch_bounds__(256)
void hix2_mistral5_vit_swiglu_f16(Hix2Mistral5VitSwigluArgs args) {
    const uint32_t t = static_cast<uint32_t>(blockIdx.x);
    const uint32_t hd2 = args.inter_dim >> 1;
    const uint32_t idx2 = static_cast<uint32_t>(blockIdx.y) * 256u + static_cast<uint32_t>(threadIdx.x);
    if (t >= args.m_tokens || idx2 >= hd2) return;

    G_CPTR(uint32_t) src32 = reinterpret_cast<G_CPTR(uint32_t)>(
        reinterpret_cast<G_CPTR(uint16_t)>(args.gate_up_va) + static_cast<uint64_t>(t) * 2u * args.inter_dim);
    G_PTR(uint32_t) dst32 = reinterpret_cast<G_PTR(uint32_t)>(
        reinterpret_cast<G_PTR(uint16_t)>(args.out_va) + static_cast<uint64_t>(t) * args.inter_dim);

    float g0, g1, u0, u1;
    hix2_unpack_h2_word(src32[idx2], g0, g1);
    hix2_unpack_h2_word(src32[hd2 + idx2], u0, u1);
    const float s0 = (g0 / (1.0f + hw_exp2_f32(-g0 * HIX2_LOG2E))) * u0;
    const float s1 = (g1 / (1.0f + hw_exp2_f32(-g1 * HIX2_LOG2E))) * u1;
    dst32[idx2] = hix2_pack_h2_bits(s0, s1);
}

// Pixtral PatchMerger spatial 2x2 gather in channel-major [D, ms, ms] layout:
// x[grid_h * grid_w, D] -> out[merged_h * merged_w, D * ms * ms]
// Grid: (merged_h * merged_w, ceil(D / 256), 1), Block: (256)
extern "C" __global__ __launch_bounds__(256)
void hix2_mistral5_vit_patch_merge_f16(Hix2Mistral5VitPatchMergeArgs args) {
    const uint32_t mt = static_cast<uint32_t>(blockIdx.x);
    const uint32_t d = static_cast<uint32_t>(blockIdx.y) * 256u + static_cast<uint32_t>(threadIdx.x);
    const uint32_t ms = args.merge_size;
    const uint32_t mw = args.grid_w / ms;
    const uint32_t mh = args.grid_h / ms;
    const uint32_t D = args.hidden_size;
    if (mt >= mw * mh || d >= D) return;

    const uint32_t py_m = mt / mw;
    const uint32_t px_m = mt % mw;
    const uint32_t y0 = py_m * ms;
    const uint32_t x0 = px_m * ms;

    G_CPTR(uint16_t) src = reinterpret_cast<G_CPTR(uint16_t)>(args.x_va);
    G_PTR(uint16_t) dst = reinterpret_cast<G_PTR(uint16_t)>(args.out_va) +
                          static_cast<uint64_t>(mt) * (D * ms * ms) + static_cast<uint64_t>(d) * (ms * ms);

    if (ms == 2u) {
        const uint16_t v00 = src[static_cast<uint64_t>((y0 + 0u) * args.grid_w + (x0 + 0u)) * D + d];
        const uint16_t v01 = src[static_cast<uint64_t>((y0 + 0u) * args.grid_w + (x0 + 1u)) * D + d];
        const uint16_t v10 = src[static_cast<uint64_t>((y0 + 1u) * args.grid_w + (x0 + 0u)) * D + d];
        const uint16_t v11 = src[static_cast<uint64_t>((y0 + 1u) * args.grid_w + (x0 + 1u)) * D + d];
        const uint64_t packed = static_cast<uint64_t>(v00) |
                                (static_cast<uint64_t>(v01) << 16) |
                                (static_cast<uint64_t>(v10) << 32) |
                                (static_cast<uint64_t>(v11) << 48);
        *reinterpret_cast<G_PTR(uint64_t)>(dst) = packed;
        return;
    }

    for (uint32_t my = 0u; my < ms; ++my) {
        for (uint32_t mx = 0u; mx < ms; ++mx) {
            dst[my * ms + mx] = src[static_cast<uint64_t>((y0 + my) * args.grid_w + (x0 + mx)) * D + d];
        }
    }
}
