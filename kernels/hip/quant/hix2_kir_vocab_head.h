#pragma once
// HIX2-KIR Vocab-Weighted Variable-Bitwidth LM Head Templates
//
// Targets Wave32 on AMD RDNA2 (gfx1030) and RDNA3 (gfx1100) via `sdot4_i8`,
// using 100% global `address_space(1)` pointers (`G_CPTR` / `G_PTR`) and
// wave-local LDS staging with zero `flat_*` instructions and zero scratch.
//
// Three-stage pipeline:
//   1. `kir_vocab_head_quant_a16_run`:
//      Optional Rademacher sign-flip + FWHT-128 rotation, then 16-bit `hi+lo`
//      int8 activation split (`q = 128 * hi + lo`, `kQMax = 16256.0f`) preserving
//      full-precision logits across outlier activations.
//   2. `kir_vocab_head_gemm_run<NT, MW, STAGE>`:
//      Single unified dispatch across all frequency classes (`plain8`, `plain7`,
//      `plain6`, `u24_tri`, etc.) stored in contiguous non-SoA 16x16 HI2v6 tiles.
//      Decodes 128-K blocks once into bank-conflict-free wave LDS and evaluates
//      two-pass `sdot4_i8` (`(hi << 7) + lo`) before folding activation + block
//      + row scales. `STAGE=true` (`M <= 32`) writes coalesced f32 rows;
//      `STAGE=false` (`M > 32`) directly scatters logits to vocab order.
//   3. `kir_vocab_head_gather_run`:
//      Coalesced `vrow_to_stage` gather for `M <= 32` stage outputs -> f16/f32.

#include "../../../abi/common/hix2_quant_abi.h"
#include "../common/hix2_common.h"
#include "../common/hix2_fwht.h"
#include "../common/hix2_rdna.h"
#ifndef HIX2_V6_GENERIC_LANE_NOUNROLL
#define HIX2_V6_GENERIC_LANE_NOUNROLL 1
#endif
#include "hix2_hi2_v6.h"

namespace hix2_kir {

static constexpr float HIX2_VOCAB_Q16_MAX = 16256.0f;

__device__ __forceinline__ uint32_t kir_pack_4i8(int32_t v0, int32_t v1, int32_t v2, int32_t v3) {
    return (static_cast<uint32_t>(static_cast<uint8_t>(static_cast<int8_t>(v0)))) |
           (static_cast<uint32_t>(static_cast<uint8_t>(static_cast<int8_t>(v1))) << 8) |
           (static_cast<uint32_t>(static_cast<uint8_t>(static_cast<int8_t>(v2))) << 16) |
           (static_cast<uint32_t>(static_cast<uint8_t>(static_cast<int8_t>(v3))) << 24);
}

__device__ __forceinline__ void kir_vocab_head_quant_a16_run(const Hix2VocabHeadQuantArgs& args) {
    const uint32_t tid = static_cast<uint32_t>(threadIdx.x);
    const uint32_t lane = tid & 31u;
    const uint32_t wave = tid >> 5;
    const uint32_t n_kb = args.k_cols >> 7;
    const uint32_t kb = static_cast<uint32_t>(blockIdx.x) * 4u + wave;
    const uint32_t tok = static_cast<uint32_t>(blockIdx.y);
    if (tok >= args.m_tokens || kb >= n_kb) return;

    const uint32_t col0 = (kb << 7) + (lane << 2);
    G_CPTR(uint16_t) x_in = reinterpret_cast<G_CPTR(uint16_t)>(args.x_in_va);
    G_PTR(uint32_t) x_hi_w = reinterpret_cast<G_PTR(uint32_t)>(args.x_hi_va);
    G_PTR(uint32_t) x_lo_w = reinterpret_cast<G_PTR(uint32_t)>(args.x_lo_va);
    G_PTR(float) x_sc = reinterpret_cast<G_PTR(float)>(args.x_scale_va);

    const size_t in_idx = static_cast<size_t>(tok) * args.x_stride + col0;
    float a[4];
    if ((args.x_stride & 3u) == 0u) {
        const uint2 packed = *reinterpret_cast<G_CPTR(uint2)>(x_in + in_idx);
        hix2_unpack_h2_word(packed.x, a[0], a[1]);
        hix2_unpack_h2_word(packed.y, a[2], a[3]);
    } else {
        #pragma unroll
        for (uint32_t i = 0; i < 4u; ++i) {
            a[i] = hix2_h_bits2f(x_in[in_idx + i]);
        }
    }

    if ((args.flags & HIX2_VOCAB_HEAD_FLAG_ROT_IN) != 0u) {
        const uint32_t c_base = args.col_off + col0;
        #pragma unroll
        for (uint32_t i = 0; i < 4u; ++i) {
            a[i] *= hix2_rademacher_sign(args.col_seed, c_base + i);
        }
        hix2_fwht128_wave32_regs(a, lane);
    }

    float amax = fmaxf(fmaxf(fabsf(a[0]), fabsf(a[1])), fmaxf(fabsf(a[2]), fabsf(a[3])));
    amax = hix2_wave_max_f32(amax);
    const float sc = amax * (1.0f / HIX2_VOCAB_Q16_MAX);
    const float inv_sc = (amax > 0.0f) ? (HIX2_VOCAB_Q16_MAX / amax) : 0.0f;

    int32_t hi[4];
    int32_t lo[4];
    #pragma unroll
    for (uint32_t i = 0; i < 4u; ++i) {
        const float scaled = fminf(fmaxf(a[i] * inv_sc, -HIX2_VOCAB_Q16_MAX), HIX2_VOCAB_Q16_MAX);
        const int32_t q = __float2int_rn(scaled);
        hi[i] = (q + 64) >> 7;
        lo[i] = q - (hi[i] << 7);
    }

    const size_t q_widx = (static_cast<size_t>(tok) * args.k_cols + col0) >> 2;
    x_hi_w[q_widx] = kir_pack_4i8(hi[0], hi[1], hi[2], hi[3]);
    x_lo_w[q_widx] = kir_pack_4i8(lo[0], lo[1], lo[2], lo[3]);
    if (lane == 0u) {
        x_sc[static_cast<size_t>(tok) * n_kb + kb] = sc;
    }
}

template <uint32_t NT, uint32_t MW, bool STAGE>
__device__ __forceinline__ void kir_vocab_head_gemm_run(const Hix2VocabHeadGemmArgs& args) {
    // Bank-conflict-free 16x128 byte LDS weight buffer per wave (MW * 2048 B = 8 KiB)
    // plus per-wave/lane LDS accumulators so zero accumulator VGPRs stay live across
    // the HI2v6 tile decoder (keeps all NT=1..4 variants spill-free under 80 VGPRs).
    __shared__ uint8_t s_w[MW][2048];
    __shared__ float s_acc[MW][NT][8][32];

    const uint32_t tid = static_cast<uint32_t>(threadIdx.x);
    const uint32_t lane = tid & 31u;
    const uint32_t wave = hix2_readfirst_u32(tid >> 5);

    const uint32_t rt_global = static_cast<uint32_t>(blockIdx.x) * MW + wave;
    const uint32_t wrow_global = rt_global << 4;
    if (args.m_tokens == 0u || wrow_global >= args.total_padded) return;

    G_CPTR(Hix2VocabHeadClassDesc) classes =
        reinterpret_cast<G_CPTR(Hix2VocabHeadClassDesc)>(args.classes_va);

    // Resolve this wave's class descriptor in scalar SGPRs (wrow_global is wave-uniform).
    uint32_t cl_idx = 0u;
    for (uint32_t c = 0u; c < args.n_classes; ++c) {
        const uint32_t soff = hix2_readfirst_u32(classes[c].stage_off);
        const uint32_t rpad = hix2_readfirst_u32(classes[c].n_rows_padded);
        if (wrow_global >= soff && wrow_global < soff + rpad) {
            cl_idx = c;
            break;
        }
    }
    cl_idx = hix2_readfirst_u32(cl_idx);

    const uint64_t cl_codes_va = classes[cl_idx].codes_va;
    const uint64_t cl_scales_va = classes[cl_idx].scales_va;
    const uint64_t cl_blk_scale_va = classes[cl_idx].blk_scale_va;
    const uint32_t cl_stage_off = hix2_readfirst_u32(classes[cl_idx].stage_off);
    const uint32_t cl_n_words = hix2_readfirst_u32(classes[cl_idx].n_words);
    const uint32_t cl_cid = hix2_readfirst_u32(classes[cl_idx].code_id);
    const uint32_t cl_blk_k = hix2_readfirst_u32(classes[cl_idx].blk_k);

    const uint32_t local_row0 = wrow_global - cl_stage_off;
    const uint32_t local_rt = local_row0 >> 4;
    const uint32_t k_cols = args.k_cols;
    const uint32_t n_kb = k_cols >> 7;
    const uint32_t n_kt = k_cols >> 4;
    const uint32_t m_tokens = args.m_tokens;

    const uint32_t lr = lane & 7u;
    const uint32_t lc = lane >> 3;
    const uint32_t dec_row = lane >> 1;
    const uint32_t dec_half = lane & 1u;
    const uint32_t req_j = hix2_readfirst_u32((m_tokens + 15u) >> 4);
    uint32_t n_j = (req_j < NT) ? req_j : NT;
    // Prevent compile-time trip-count-1 folding on NT==1 so GEMM loads don't merge into decode.
    asm volatile("" : "+v"(n_j));
    n_j = hix2_readfirst_u32(n_j);

    #pragma nounroll
    for (uint32_t j = 0u; j < n_j; ++j) {
        #pragma unroll
        for (uint32_t q = 0u; q < 8u; ++q) {
            s_acc[wave][j][q][lane] = 0.0f;
        }
    }

    G_CPTR(uint32_t) codes_base =
        reinterpret_cast<G_CPTR(uint32_t)>(cl_codes_va) +
        static_cast<size_t>(local_rt) * n_kt * cl_n_words;
    G_CPTR(int8_t) x_hi_base = reinterpret_cast<G_CPTR(int8_t)>(args.x_hi_va);
    G_CPTR(int8_t) x_lo_base = reinterpret_cast<G_CPTR(int8_t)>(args.x_lo_va);
    G_CPTR(float) x_sc_base = reinterpret_cast<G_CPTR(float)>(args.x_scale_va);
    G_CPTR(uint16_t) blk_sc_base = reinterpret_cast<G_CPTR(uint16_t)>(cl_blk_scale_va);
    const uint32_t n_blk = (cl_blk_k > 0u) ? (k_cols / cl_blk_k) : 0u;

    auto dummy_desc_fn = [&]() __attribute__((always_inline)) -> G_CPTR(Hix2Hi2V6Desc) {
        return reinterpret_cast<G_CPTR(Hix2Hi2V6Desc)>(args.classes_va);
    };

    #pragma nounroll
    for (uint32_t kb = 0u; kb < n_kb; ++kb) {
        // Decode 8 contiguous 16x16 tiles (one 128-K block) into wave LDS.
        #pragma nounroll
        for (uint32_t ks = 0u; ks < 8u; ++ks) {
            const uint32_t kt = (kb << 3) + ks;
            G_CPTR(uint32_t) tile_ptr = codes_base + static_cast<size_t>(kt) * cl_n_words;
            uint32_t q0 = 0u, q1 = 0u;
            hix2_v6_decode_tile_coop_w32_fn<false>(
                dummy_desc_fn, false, tile_ptr, static_cast<int>(cl_cid), lane, q0, q1);
            const uint32_t lds_off =
                (dec_row << 7) + ((ks ^ (dec_row & 7u)) << 4) + (dec_half << 3);
            *reinterpret_cast<uint2*>(&s_w[wave][lds_off]) = make_uint2(q0, q1);
        }

        __builtin_amdgcn_fence(__ATOMIC_RELEASE, "wavefront", "local");
        __builtin_amdgcn_wave_barrier();
        __builtin_amdgcn_fence(__ATOMIC_ACQUIRE, "wavefront", "local");

        #pragma nounroll
        for (uint32_t j = 0u; j < n_j; ++j) {
            uint32_t tok[4];
            #pragma unroll
            for (uint32_t q = 0u; q < 4u; ++q) {
                const uint32_t tj = (j << 4) + (lc << 2) + q;
                tok[q] = (tj < m_tokens) ? tj : (m_tokens - 1u);
            }
            int32_t raw0[4] = {0, 0, 0, 0};
            int32_t raw1[4] = {0, 0, 0, 0};

            // Pass 1: high byte plane (x_hi)
            #pragma nounroll
            for (uint32_t ks = 0u; ks < 8u; ++ks) {
                const uint32_t sw = (ks ^ lr) << 4;
                const uint4 w0 = *reinterpret_cast<const uint4*>(&s_w[wave][(lr << 7) + sw]);
                const uint4 w1 = *reinterpret_cast<const uint4*>(&s_w[wave][((lr + 8u) << 7) + sw]);
                const uint32_t koff = (kb << 7) + (ks << 4);
                #pragma unroll
                for (uint32_t q = 0u; q < 4u; ++q) {
                    const uint4 xv = *reinterpret_cast<G_CPTR(uint4)>(
                        x_hi_base + static_cast<size_t>(tok[q]) * k_cols + koff);
                    raw0[q] = sdot4_i8(w0.x, xv.x, raw0[q]);
                    raw0[q] = sdot4_i8(w0.y, xv.y, raw0[q]);
                    raw0[q] = sdot4_i8(w0.z, xv.z, raw0[q]);
                    raw0[q] = sdot4_i8(w0.w, xv.w, raw0[q]);
                    raw1[q] = sdot4_i8(w1.x, xv.x, raw1[q]);
                    raw1[q] = sdot4_i8(w1.y, xv.y, raw1[q]);
                    raw1[q] = sdot4_i8(w1.z, xv.z, raw1[q]);
                    raw1[q] = sdot4_i8(w1.w, xv.w, raw1[q]);
                }
            }

            #pragma unroll
            for (uint32_t q = 0u; q < 4u; ++q) {
                raw0[q] <<= 7;
                raw1[q] <<= 7;
            }

            // Pass 2: low byte plane (x_lo)
            #pragma nounroll
            for (uint32_t ks = 0u; ks < 8u; ++ks) {
                const uint32_t sw = (ks ^ lr) << 4;
                const uint4 w0 = *reinterpret_cast<const uint4*>(&s_w[wave][(lr << 7) + sw]);
                const uint4 w1 = *reinterpret_cast<const uint4*>(&s_w[wave][((lr + 8u) << 7) + sw]);
                const uint32_t koff = (kb << 7) + (ks << 4);
                #pragma unroll
                for (uint32_t q = 0u; q < 4u; ++q) {
                    const uint4 xv = *reinterpret_cast<G_CPTR(uint4)>(
                        x_lo_base + static_cast<size_t>(tok[q]) * k_cols + koff);
                    raw0[q] = sdot4_i8(w0.x, xv.x, raw0[q]);
                    raw0[q] = sdot4_i8(w0.y, xv.y, raw0[q]);
                    raw0[q] = sdot4_i8(w0.z, xv.z, raw0[q]);
                    raw0[q] = sdot4_i8(w0.w, xv.w, raw0[q]);
                    raw1[q] = sdot4_i8(w1.x, xv.x, raw1[q]);
                    raw1[q] = sdot4_i8(w1.y, xv.y, raw1[q]);
                    raw1[q] = sdot4_i8(w1.z, xv.z, raw1[q]);
                    raw1[q] = sdot4_i8(w1.w, xv.w, raw1[q]);
                }
            }

            float bs0 = 1.0f;
            float bs1 = 1.0f;
            if (cl_blk_k > 0u) {
                const uint32_t bi = (cl_blk_k == 128u) ? kb : ((kb << 7) / cl_blk_k);
                bs0 = hix2_h_bits2f(blk_sc_base[static_cast<size_t>(local_row0 + lr) * n_blk + bi]);
                bs1 = hix2_h_bits2f(blk_sc_base[static_cast<size_t>(local_row0 + lr + 8u) * n_blk + bi]);
            }

            #pragma unroll
            for (uint32_t q = 0u; q < 4u; ++q) {
                const float xs = x_sc_base[static_cast<size_t>(tok[q]) * n_kb + kb];
                s_acc[wave][j][q][lane] =
                    fmaf(static_cast<float>(raw0[q]), xs * bs0, s_acc[wave][j][q][lane]);
                s_acc[wave][j][4u + q][lane] =
                    fmaf(static_cast<float>(raw1[q]), xs * bs1, s_acc[wave][j][4u + q][lane]);
            }
        }

        __builtin_amdgcn_fence(__ATOMIC_RELEASE, "wavefront", "local");
        __builtin_amdgcn_wave_barrier();
        __builtin_amdgcn_fence(__ATOMIC_ACQUIRE, "wavefront", "local");
    }

    G_CPTR(float) scales_base = reinterpret_cast<G_CPTR(float)>(cl_scales_va);
    const float rs0 = scales_base[local_row0 + lr];
    const float rs1 = scales_base[local_row0 + lr + 8u];
    const uint32_t st0 = wrow_global + lr;
    const uint32_t st1 = wrow_global + lr + 8u;

    if constexpr (STAGE) {
        G_PTR(float) out_f32 = reinterpret_cast<G_PTR(float)>(args.out_va);
        #pragma nounroll
        for (uint32_t j = 0u; j < n_j; ++j) {
            #pragma unroll
            for (uint32_t q = 0u; q < 4u; ++q) {
                const uint32_t tj = (j << 4) + (lc << 2) + q;
                if (tj < m_tokens) {
                    out_f32[static_cast<size_t>(st0) * args.out_stride + tj] =
                        s_acc[wave][j][q][lane] * rs0;
                    out_f32[static_cast<size_t>(st1) * args.out_stride + tj] =
                        s_acc[wave][j][4u + q][lane] * rs1;
                }
            }
        }
    } else {
        G_CPTR(uint32_t) row_map = reinterpret_cast<G_CPTR(uint32_t)>(args.row_map_va);
        const uint32_t v0 = row_map[st0];
        const uint32_t v1 = row_map[st1];
        if (args.out_f32 != 0u) {
            G_PTR(float) out_f32 = reinterpret_cast<G_PTR(float)>(args.out_va);
            #pragma nounroll
            for (uint32_t j = 0u; j < n_j; ++j) {
                #pragma unroll
                for (uint32_t q = 0u; q < 4u; ++q) {
                    const uint32_t tj = (j << 4) + (lc << 2) + q;
                    if (tj < m_tokens) {
                        const size_t base = static_cast<size_t>(tj) * args.out_stride;
                        if (v0 < args.row_gate_valid) {
                            out_f32[base + v0] = s_acc[wave][j][q][lane] * rs0;
                        }
                        if (v1 < args.row_gate_valid) {
                            out_f32[base + v1] = s_acc[wave][j][4u + q][lane] * rs1;
                        }
                    }
                }
            }
        } else {
            G_PTR(uint16_t) out_f16 = reinterpret_cast<G_PTR(uint16_t)>(args.out_va);
            #pragma nounroll
            for (uint32_t j = 0u; j < n_j; ++j) {
                #pragma unroll
                for (uint32_t q = 0u; q < 4u; ++q) {
                    const uint32_t tj = (j << 4) + (lc << 2) + q;
                    if (tj < m_tokens) {
                        const size_t base = static_cast<size_t>(tj) * args.out_stride;
                        if (v0 < args.row_gate_valid) {
                            out_f16[base + v0] = hix2_f2h_bits(s_acc[wave][j][q][lane] * rs0);
                        }
                        if (v1 < args.row_gate_valid) {
                            out_f16[base + v1] = hix2_f2h_bits(s_acc[wave][j][4u + q][lane] * rs1);
                        }
                    }
                }
            }
        }
    }
}

__device__ __forceinline__ void kir_vocab_head_gather_run(const Hix2VocabHeadGatherArgs& args) {
    const uint32_t v = static_cast<uint32_t>(blockIdx.x) * 256u + static_cast<uint32_t>(threadIdx.x);
    if (v >= args.vocab_valid) return;

    G_CPTR(uint32_t) v2s = reinterpret_cast<G_CPTR(uint32_t)>(args.vrow_to_stage_va);
    G_CPTR(float) stage = reinterpret_cast<G_CPTR(float)>(args.stage_va);
    const uint32_t st = v2s[v];
    const size_t st_base = static_cast<size_t>(st) * args.stage_stride;

    if (args.out_f32 != 0u) {
        G_PTR(float) out = reinterpret_cast<G_PTR(float)>(args.out_va);
        for (uint32_t t = 0u; t < args.m_tokens; ++t) {
            const float val = (args.src_row_major != 0u)
                ? stage[static_cast<size_t>(t) * args.stage_stride + st]
                : stage[st_base + t];
            out[static_cast<size_t>(t) * args.out_stride + v] = val;
        }
    } else {
        G_PTR(uint16_t) out = reinterpret_cast<G_PTR(uint16_t)>(args.out_va);
        for (uint32_t t = 0u; t < args.m_tokens; ++t) {
            const float val = (args.src_row_major != 0u)
                ? stage[static_cast<size_t>(t) * args.stage_stride + st]
                : stage[st_base + t];
            out[static_cast<size_t>(t) * args.out_stride + v] = hix2_f2h_bits(val);
        }
    }
}

} // namespace hix2_kir
