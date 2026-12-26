#pragma once
// Shared HIX2-KIR RDNA2/RDNA3 MoE shared-gate & combine/HC-norm primitives.

#include "hix2_abi.h"
#include "hix2_common.h"
#include "hix2_fwht.h"

namespace hix2_kir_moe_combine {

__device__ __forceinline__ float shared_gate_dot_256(
    G_CPTR(uint16_t) x_row,
    G_CPTR(uint16_t) sg_w,
    uint32_t H,
    uint32_t tid) {
    float sg_dot = 0.0f;
    if ((H & 7u) == 0u && ((reinterpret_cast<uint64_t>(x_row) | reinterpret_cast<uint64_t>(sg_w)) & 15ull) == 0ull) {
        G_CPTR(uint4) x_u4 = reinterpret_cast<G_CPTR(uint4)>(x_row);
        G_CPTR(uint4) w_u4 = reinterpret_cast<G_CPTR(uint4)>(sg_w);
        const uint32_t n_v4 = H >> 3;
        for (uint32_t p = tid; p < n_v4; p += 256u) {
            const uint4 xv = x_u4[p];
            const uint4 wv = w_u4[p];
            sg_dot = hix2_dot2_u32(xv.x, wv.x, sg_dot);
            sg_dot = hix2_dot2_u32(xv.y, wv.y, sg_dot);
            sg_dot = hix2_dot2_u32(xv.z, wv.z, sg_dot);
            sg_dot = hix2_dot2_u32(xv.w, wv.w, sg_dot);
        }
    } else if ((H & 1u) == 0u && ((reinterpret_cast<uint64_t>(x_row) | reinterpret_cast<uint64_t>(sg_w)) & 3ull) == 0ull) {
        G_CPTR(uint32_t) x_u32 = reinterpret_cast<G_CPTR(uint32_t)>(x_row);
        G_CPTR(uint32_t) w_u32 = reinterpret_cast<G_CPTR(uint32_t)>(sg_w);
        const uint32_t n_pairs = H >> 1;
        for (uint32_t p = tid; p < n_pairs; p += 256u) {
            sg_dot = hix2_dot2_u32(x_u32[p], w_u32[p], sg_dot);
        }
    } else {
        for (uint32_t i = tid; i < H; i += 256u) {
            sg_dot += hix2_h_bits2f(x_row[i]) * hix2_h_bits2f(sg_w[i]);
        }
    }
    return sg_dot;
}

__device__ __forceinline__ float shared_gate_sigmoid_256(
    G_CPTR(uint16_t) x_row,
    G_CPTR(uint16_t) sg_w,
    uint32_t H,
    uint32_t tid,
    float* lds_red) {
    const float sg_dot = shared_gate_dot_256(x_row, sg_w, H, tid);
    constexpr float kLog2E = 1.4426950408889634f;
    return 1.0f / (1.0f + hw_exp2_f32(-hix2_block_sum_256_f32(sg_dot, lds_red) * kLog2E));
}

template <bool IsEP>
__device__ __forceinline__ void combine_u4_chunk(
    G_CPTR(uint4) sh4,
    G_CPTR(uint4) rt4,
    const float* s_rw,
    const uint32_t* s_owned,
    uint32_t K,
    uint32_t nv4,
    uint32_t idx,
    float sg,
    float (&acc)[8]) {
    const uint4 sv = sh4[idx];
    const uint32_t sw[4] = { sv.x, sv.y, sv.z, sv.w };
    #pragma unroll
    for (int j = 0; j < 4; ++j) {
        float a, b;
        hix2_unpack_h2_word(sw[j], a, b);
        acc[2 * j] = sg * a;
        acc[2 * j + 1] = sg * b;
    }
    for (uint32_t k = 0u; k < K; ++k) {
        if constexpr (IsEP) {
            if (s_owned[k] == 0u) continue;
        }
        const float w = s_rw[k];
        if (w == 0.0f) continue;
        const uint4 rv = rt4[static_cast<uint64_t>(k) * nv4 + idx];
        const uint32_t rwords[4] = { rv.x, rv.y, rv.z, rv.w };
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            float a, b;
            hix2_unpack_h2_word(rwords[j], a, b);
            acc[2 * j] += w * a;
            acc[2 * j + 1] += w * b;
        }
    }
}

template <bool TrackSq>
__device__ __forceinline__ float hc_apply_sub_u4(
    G_PTR(uint4) s_io_ptr,
    uint64_t idx4,
    const float (&sub_f)[8],
    float alpha,
    uint32_t (&vbw)[4]) {
    const uint4 sc4 = s_io_ptr[idx4];
    const uint32_t scw[4] = { sc4.x, sc4.y, sc4.z, sc4.w };
    float sq = 0.0f;
    #pragma unroll
    for (int j = 0; j < 4; ++j) {
        float c0, c1;
        hix2_unpack_h2_word(scw[j], c0, c1);
        const uint32_t pk = hix2_pack_h2_bits(c0 + alpha * sub_f[2 * j], c1 + alpha * sub_f[2 * j + 1]);
        vbw[j] = pk;
        if constexpr (TrackSq) {
            float f0, f1;
            hix2_unpack_h2_word(pk, f0, f1);
            sq += f0 * f0 + f1 * f1;
        }
    }
    s_io_ptr[idx4] = make_uint4(vbw[0], vbw[1], vbw[2], vbw[3]);
    return sq;
}

template <bool IsEP, bool IsUnrot, bool IsHC, bool IsUnrotV5 = false>
__device__ __forceinline__ void moe_combine_impl(
    uint32_t m_tokens,
    uint32_t hidden_size,
    uint32_t top_k,
    uint64_t x_va,
    uint64_t shared_gate_w_va,
    uint64_t routed_outs_va,
    uint64_t shared_out_va,
    uint64_t router_wts_va,
    uint64_t out_va,
    uint64_t router_ids_va,
    uint32_t ep_world,
    uint32_t ep_rank,
    uint32_t expert_mod,
    uint64_t w2_descs_va,
    uint32_t hc_count,
    uint64_t inj_logits_va,
    float inv_hc) {
    __shared__ float lds_red[8];
    const uint32_t t = static_cast<uint32_t>(blockIdx.x);
    if (t >= m_tokens) return;
    if constexpr (IsHC) {
        if (hc_count > 16u) return;
    }

    const uint32_t tid = static_cast<uint32_t>(threadIdx.x);
    const uint32_t H = hidden_size;
    const uint32_t K = top_k;
    const uint32_t ep_w = (IsEP && ep_world > 1u) ? ep_world : 1u;
    const uint32_t ep_r = IsEP ? ep_rank : 0u;
    const uint32_t emod = (IsEP && expert_mod > 0u) ? expert_mod : 1u;

    G_CPTR(uint16_t) x_row = reinterpret_cast<G_CPTR(uint16_t)>(x_va) + static_cast<uint64_t>(t) * H;
    G_CPTR(uint16_t) sg_w = reinterpret_cast<G_CPTR(uint16_t)>(shared_gate_w_va);
    const float sg = shared_gate_sigmoid_256(x_row, sg_w, H, tid, lds_red);

    G_CPTR(uint16_t) routed = reinterpret_cast<G_CPTR(uint16_t)>(routed_outs_va) + static_cast<uint64_t>(t) * K * H;
    G_CPTR(uint16_t) shared = reinterpret_cast<G_CPTR(uint16_t)>(shared_out_va) + static_cast<uint64_t>(t) * H;
    const bool has_rw = (router_wts_va != 0ull);
    G_CPTR(float) rw = has_rw ? (reinterpret_cast<G_CPTR(float)>(router_wts_va) + static_cast<uint64_t>(t) * K) : nullptr;
    G_CPTR(uint32_t) rids = (IsEP && router_ids_va != 0ull)
        ? (reinterpret_cast<G_CPTR(uint32_t)>(router_ids_va) + static_cast<uint64_t>(t) * K)
        : nullptr;

    if constexpr (IsUnrot) {
        __shared__ float s_rw[16];
        __shared__ int32_t s_local_eid[16];
        if (tid < K) {
            s_rw[tid] = rw[tid];
            const uint32_t geid = rids[tid] % emod;
            const bool owned = (ep_w == 1u) || ((geid % ep_w) == ep_r);
            s_local_eid[tid] = owned ? static_cast<int32_t>((ep_w > 1u) ? (geid / ep_w) : geid) : -1;
        }
        __syncthreads();

        const uint32_t wave = tid >> 5;
        const uint32_t lane = tid & 31u;
        G_CPTR(Hix2Hi2V6Desc) descs = IsUnrotV5 ? nullptr : reinterpret_cast<G_CPTR(Hix2Hi2V6Desc)>(w2_descs_va);
        const uint32_t v5_row_off = IsUnrotV5 ? static_cast<uint32_t>(w2_descs_va) : 0u;
        G_PTR(uint16_t) out_row = reinterpret_cast<G_PTR(uint16_t)>(out_va) + static_cast<uint64_t>(t) * H;
        const uint32_t n_blocks = H >> 7;

        for (uint32_t cb = wave; cb < n_blocks; cb += 8u) {
            const uint32_t base_c = cb * 128u + lane * 4u;
            const uint2 sv = *reinterpret_cast<G_CPTR(uint2)>(shared + base_c);
            float acc[4];
            hix2_unpack_h2_word(sv.x, acc[0], acc[1]);
            hix2_unpack_h2_word(sv.y, acc[2], acc[3]);
            #pragma unroll
            for (int j = 0; j < 4; ++j) acc[j] *= sg;

            for (uint32_t k = 0u; k < K; ++k) {
                const int32_t lei = s_local_eid[k];
                if (lei < 0) continue;
                const float w = s_rw[k];
                if (w == 0.0f) continue;
                const uint32_t le = static_cast<uint32_t>(lei);
                const uint2 rv = *reinterpret_cast<G_CPTR(uint2)>(routed + static_cast<uint64_t>(k) * H + base_c);
                float v[4];
                hix2_unpack_h2_word(rv.x, v[0], v[1]);
                hix2_unpack_h2_word(rv.y, v[2], v[3]);
                hix2_fwht128_wave32_regs(v, lane);
                if constexpr (IsUnrotV5) {
                    const uint32_t sign_base = v5_row_off + base_c;
                    v[0] *= hix2_rademacher_sign(HIX2_SEED_ROW, sign_base + 0u);
                    v[1] *= hix2_rademacher_sign(HIX2_SEED_ROW, sign_base + 1u);
                    v[2] *= hix2_rademacher_sign(HIX2_SEED_ROW, sign_base + 2u);
                    v[3] *= hix2_rademacher_sign(HIX2_SEED_ROW, sign_base + 3u);
                } else {
                    const Hix2Hi2V6Desc& d = descs[le];
                    const uint32_t sign_base = d.row_off + base_c;
                    v[0] *= hix2_rademacher_sign(d.row_seed, sign_base + 0u);
                    v[1] *= hix2_rademacher_sign(d.row_seed, sign_base + 1u);
                    v[2] *= hix2_rademacher_sign(d.row_seed, sign_base + 2u);
                    v[3] *= hix2_rademacher_sign(d.row_seed, sign_base + 3u);
                    const bool apply_rs = ((d.flags & HIX2_HI2V6_FLAG_APPLY_RS) == 0u) && (d.row_scale_va != 0ull);
                    if (apply_rs) {
                        const float4 rsv = *reinterpret_cast<G_CPTR(float4)>(reinterpret_cast<G_CPTR(float)>(d.row_scale_va) + base_c);
                        v[0] *= rsv.x;
                        v[1] *= rsv.y;
                        v[2] *= rsv.z;
                        v[3] *= rsv.w;
                    }
                }
                acc[0] += w * v[0];
                acc[1] += w * v[1];
                acc[2] += w * v[2];
                acc[3] += w * v[3];
            }

            *reinterpret_cast<G_PTR(uint2)>(out_row + base_c) = make_uint2(
                hix2_pack_h2_bits(acc[0], acc[1]),
                hix2_pack_h2_bits(acc[2], acc[3]));
        }
        return;
    } else {
        __shared__ float s_rw[16];
        __shared__ uint32_t s_owned[IsEP ? 16 : 1];
        __shared__ float s_alpha[IsHC ? 16 : 1];

        if constexpr (IsHC) {
            constexpr float kLog2E = 1.4426950408889634f;
            if (tid < hc_count) {
                const float inj_v = hix2_h_bits2f(
                    reinterpret_cast<G_CPTR(uint16_t)>(inj_logits_va)[static_cast<uint64_t>(t) * hc_count + tid]) * inv_hc;
                s_alpha[tid] = 2.0f / (1.0f + hw_exp2_f32(-inj_v * kLog2E));
            }
            if (K <= 16u && tid < K) {
                s_rw[tid] = has_rw ? rw[tid] : 1.0f;
            }
            __syncthreads();
        }

        if ((H & 7u) == 0u && K <= 16u && ((routed_outs_va | shared_out_va | out_va) & 15ull) == 0ull) {
            if constexpr (!IsHC) {
                if (tid < K) {
                    s_rw[tid] = has_rw ? rw[tid] : 1.0f;
                    if constexpr (IsEP) {
                        if (rids != nullptr) {
                            const uint32_t eid = rids[tid] % emod;
                            s_owned[tid] = ((ep_w == 1u) || ((eid % ep_w) == ep_r)) ? 1u : 0u;
                        } else {
                            s_owned[tid] = 1u;
                        }
                    }
                }
                __syncthreads();
            }
            const uint32_t nv4 = H >> 3;
            G_CPTR(uint4) sh4 = reinterpret_cast<G_CPTR(uint4)>(shared);
            G_CPTR(uint4) rt4 = reinterpret_cast<G_CPTR(uint4)>(routed);
            const uint64_t out_tok_elems = IsHC ? (static_cast<uint64_t>(hc_count) * H) : static_cast<uint64_t>(H);
            G_PTR(uint4) out4 = reinterpret_cast<G_PTR(uint4)>(
                reinterpret_cast<G_PTR(uint16_t)>(out_va) + static_cast<uint64_t>(t) * out_tok_elems);
            for (uint32_t p = tid; p < nv4; p += 256u) {
                float acc[8];
                combine_u4_chunk<IsEP>(sh4, rt4, s_rw, s_owned, K, nv4, p, sg, acc);
                if constexpr (IsHC) {
                    #pragma unroll
                    for (int j = 0; j < 8; ++j) acc[j] = hix2_round_f16_f(acc[j]);
                    for (uint32_t c = 0u; c < hc_count; ++c) {
                        uint32_t ow[4];
                        (void)hc_apply_sub_u4<false>(
                            out4, static_cast<uint64_t>(c) * nv4 + p, acc, s_alpha[c], ow);
                    }
                } else {
                    out4[p] = make_uint4(
                        hix2_pack_h2_bits(acc[0], acc[1]),
                        hix2_pack_h2_bits(acc[2], acc[3]),
                        hix2_pack_h2_bits(acc[4], acc[5]),
                        hix2_pack_h2_bits(acc[6], acc[7]));
                }
            }
            return;
        }

        const uint64_t out_tok_elems = IsHC ? (static_cast<uint64_t>(hc_count) * H) : static_cast<uint64_t>(H);
        G_PTR(uint16_t) out = reinterpret_cast<G_PTR(uint16_t)>(out_va) + static_cast<uint64_t>(t) * out_tok_elems;
        for (uint32_t i = tid; i < H; i += 256u) {
            float acc = sg * hix2_h_bits2f(shared[i]);
            for (uint32_t k = 0u; k < K; ++k) {
                if constexpr (IsEP) {
                    if (rids != nullptr) {
                        const uint32_t eid = rids[k] % emod;
                        if (ep_w != 1u && (eid % ep_w) != ep_r) continue;
                    }
                }
                const float w = has_rw ? rw[k] : 1.0f;
                if (w == 0.0f) continue;
                acc += w * hix2_h_bits2f(routed[static_cast<uint64_t>(k) * H + i]);
            }
            if constexpr (IsHC) {
                const float sub_f16 = hix2_round_f16_f(acc);
                for (uint32_t c = 0u; c < hc_count; ++c) {
                    const uint64_t off = static_cast<uint64_t>(c) * H + i;
                    const float cur = hix2_h_bits2f(out[off]);
                    out[off] = hix2_f2h_bits(cur + s_alpha[c] * sub_f16);
                }
            } else {
                out[i] = hix2_f2h_bits(acc);
            }
        }
    }
}

__device__ __forceinline__ void hc_norm_store_u4_words(
    const uint32_t (&vbw)[4],
    G_CPTR(uint4) nw4_ptr,
    G_PTR(uint4) s_hat_ptr,
    uint64_t idx4,
    float inv_rms) {
    const uint4 nw4 = nw4_ptr[idx4];
    const uint32_t nww[4] = { nw4.x, nw4.y, nw4.z, nw4.w };
    uint32_t ow[4];
    #pragma unroll
    for (int j = 0; j < 4; ++j) {
        float f0, f1, w0, w1;
        hix2_unpack_h2_word(vbw[j], f0, f1);
        hix2_unpack_h2_word(nww[j], w0, w1);
        ow[j] = hix2_pack_h2_bits((f0 * inv_rms) * (1.0f + w0), (f1 * inv_rms) * (1.0f + w1));
    }
    s_hat_ptr[idx4] = make_uint4(ow[0], ow[1], ow[2], ow[3]);
}

__device__ __forceinline__ void hc_combine_norm_scalar_stream(
    G_CPTR(uint16_t) shared,
    G_CPTR(uint16_t) routed,
    G_CPTR(float) rw,
    const float* s_rw,
    uint32_t K,
    uint32_t H,
    uint32_t tid,
    float sg,
    float alpha,
    float eps,
    G_PTR(uint16_t) s_io,
    G_CPTR(uint16_t) nw,
    G_PTR(uint16_t) s_hat,
    float* lds_red) {
    float sq = 0.0f;
    for (uint32_t i = tid; i < H; i += 256u) {
        float acc = sg * hix2_h_bits2f(shared[i]);
        for (uint32_t k = 0u; k < K; ++k) {
            const float w = (rw == nullptr) ? 1.0f : ((s_rw != nullptr && K <= 16u) ? s_rw[k] : rw[k]);
            if (w == 0.0f) continue;
            acc += w * hix2_h_bits2f(routed[static_cast<uint64_t>(k) * H + i]);
        }
        const float sub_f16 = hix2_round_f16_f(acc);
        const uint16_t vb = hix2_f2h_bits(hix2_h_bits2f(s_io[i]) + alpha * sub_f16);
        s_io[i] = vb;
        if (nw != nullptr) {
            const float v = hix2_h_bits2f(vb);
            sq += v * v;
        }
    }
    if (nw != nullptr) {
        const float inv_rms = rsqrtf(hix2_block_sum_256_f32(sq, lds_red) / static_cast<float>(H) + eps);
        for (uint32_t i = tid; i < H; i += 256u) {
            const float v = hix2_h_bits2f(s_io[i]);
            s_hat[i] = hix2_f2h_bits((v * inv_rms) * (1.0f + hix2_h_bits2f(nw[i])));
        }
    }
}

}  // namespace hix2_kir_moe_combine
