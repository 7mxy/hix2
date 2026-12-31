// HIX2-KIR-METAL: Apple Silicon Metal / NAX parity kernels for NVIDIA SoloSpec.
// Mirrors `abi/common/hix2_solospec_abi.h` and `kernels/hip/common/solospec_emit.hip`.
// Method & adapter specification credited to NVIDIA Research (NVlabs/SoloSpec).

#include "hix2_metal_common.h"
#include "hix2_metal_reduce.h"
#include "hix2_metal_tiles.h"
#include "common/hix2_solospec_abi.h"

namespace {

static inline void solospec_metal_store_f16(device uint16_t* dst, uint64_t idx, float val) {
    dst[idx] = hix2_f2h_bits(val);
}

static inline float solospec_metal_load_f16(device const uint16_t* src, uint64_t idx) {
    return hix2_h_bits2f(src[idx]);
}

static inline float solospec_metal_tanh_f32(float x) {
    const float cx = clamp(x, -10.0f, 10.0f);
    return tanh(cx);
}

// One-row slice helper for NAX/portable dot products.
static inline float solospec_metal_dot_f16_simd(
    device const uint16_t* a,
    device const uint16_t* b,
    uint32_t k_dim,
    uint32_t lane) {
    float acc = 0.0f;
    const bool aligned_u4 = ((k_dim & 7u) == 0u) &&
        (((reinterpret_cast<uint64_t>(a) | reinterpret_cast<uint64_t>(b)) & 15ull) == 0ull);
    if (aligned_u4) {
        const uint32_t n4 = k_dim >> 3;
        device const uint4* a4 = reinterpret_cast<device const uint4*>(a);
        device const uint4* b4 = reinterpret_cast<device const uint4*>(b);
        for (uint32_t i = lane; i < n4; i += 32u) {
            acc = hix2_dot_u4_f16(a4[i], b4[i], acc);
        }
    } else {
        for (uint32_t k = lane; k < k_dim; k += 32u) {
            acc = fma(hix2_h_bits2f(a[k]), hix2_h_bits2f(b[k]), acc);
        }
    }
    return hix2_metal::kir_metal_wave_sum_f32(acc);
}

} // namespace

// ---------------------------------------------------------------------------
// 1. Soft Embedding Gather (int8+f16_scale or dense f16 weighted top-k sum)
//    Grid: (m_tokens, ceil(hidden_size / 256), 1), Block: (256, 1, 1)
// ---------------------------------------------------------------------------
kernel void hix2_solospec_soft_embed_f16(
    constant Hix2SoloSpecSoftEmbedArgs& args [[buffer(0)]],
    uint3 tg_pos [[threadgroup_position_in_grid]],
    uint3 t_pos [[thread_position_in_threadgroup]]) {
    const uint32_t t = tg_pos.x;
    const uint32_t d = tg_pos.y * 256u + t_pos.x;
    if (t >= args.m_tokens || d >= args.hidden_size || args.topk == 0u || args.topk > HIX2_SOLOSPEC_CARRY_TOPK) return;
    device const uint32_t* ids_buf = reinterpret_cast<device const uint32_t*>(args.ids_va);
    device const float* wts_buf = reinterpret_cast<device const float*>(args.wts_va);
    device const uint8_t* row_data_buf = reinterpret_cast<device const uint8_t*>(args.row_data_va);
    device const uint16_t* row_scale_buf = reinterpret_cast<device const uint16_t*>(args.row_scale_va);
    device uint16_t* out_buf = reinterpret_cast<device uint16_t*>(args.out_f16_va);

    const uint64_t row_off = static_cast<uint64_t>(t) * HIX2_SOLOSPEC_CARRY_TOPK;
    const uint64_t h_u64 = static_cast<uint64_t>(args.hidden_size);
    float acc = 0.0f;
    if (args.embed_is_f16 == 0u) {
        device const int8_t* row_i8 = reinterpret_cast<device const int8_t*>(row_data_buf);
        for (uint32_t k = 0u; k < args.topk; ++k) {
            const float wt = wts_buf[row_off + k];
            const uint32_t tok = ids_buf[row_off + k];
            if (wt != 0.0f && tok < args.vocab_size) {
                const float sc = hix2_h_bits2f(row_scale_buf[tok]);
                const float val = static_cast<float>(row_i8[static_cast<uint64_t>(tok) * h_u64 + d]) * sc;
                acc = fma(wt, val, acc);
            }
        }
    } else {
        device const uint16_t* row_f16 = reinterpret_cast<device const uint16_t*>(row_data_buf);
        for (uint32_t k = 0u; k < args.topk; ++k) {
            const float wt = wts_buf[row_off + k];
            const uint32_t tok = ids_buf[row_off + k];
            if (wt != 0.0f && tok < args.vocab_size) {
                acc = fma(wt, solospec_metal_load_f16(row_f16, static_cast<uint64_t>(tok) * h_u64 + d), acc);
            }
        }
    }
    solospec_metal_store_f16(out_buf, static_cast<uint64_t>(t) * h_u64 + d, acc);
}

// ---------------------------------------------------------------------------
// 2. LoRA Down: out_mid[t, ri] = dot(x[t, :], lora_A[ri, :]) for t in [row_start, row_end)
//    Rows outside [row_start, row_end) are zeroed deterministically.
//    Grid: (ceil(rank / 4), ceil(m_tokens / 8), 1), Block: (128, 1, 1)
// ---------------------------------------------------------------------------
kernel void hix2_solospec_lora_down_f16(
    constant Hix2SoloSpecLoraDownArgs& args [[buffer(0)]],
    uint3 tg_pos [[threadgroup_position_in_grid]],
    uint3 t_pos [[thread_position_in_threadgroup]]) {
    device const uint16_t* x_buf = reinterpret_cast<device const uint16_t*>(args.x_va);
    device const uint16_t* lora_a_buf = reinterpret_cast<device const uint16_t*>(args.lora_a_va);
    device uint16_t* out_mid_buf = reinterpret_cast<device uint16_t*>(args.out_mid_va);
    const uint32_t tid = t_pos.x;
    const uint32_t wave = tid >> 5;
    const uint32_t lane = tid & 31u;
    const uint32_t eff_end = (args.row_end != 0u && args.row_end < args.m_tokens)
        ? args.row_end
        : args.m_tokens;

    const uint32_t ri = tg_pos.x * 4u + wave;
    const uint32_t m0 = tg_pos.y * 8u;
    if (m0 >= args.m_tokens || ri >= args.rank) return;

#if HIX2_METAL_HAS_NAX
    // Metal 4 NAX tensor_ops fast path when all 8 rows of the tile are active and 32-aligned.
    // All 8 sub-CTAs in a 32-col group agree on `tile_in_active`; sub-CTA 0 runs the 8x32 tile.
    const bool tile_in_active = (m0 >= args.row_start) && (m0 + 8u <= eff_end) &&
        ((args.in_dim & 31u) == 0u) && ((args.rank & 31u) == 0u) && (args.x_stride == args.in_dim);
    if (tile_in_active) {
        if ((tg_pos.x & 7u) != 0u) return;
        const uint32_t col0 = (tg_pos.x & ~7u) * 4u;
        using TileA = hix2_metal::KirMetalStView<half, 8, 32>;
        using TileB = hix2_metal::KirMetalStView<half, 32, 32>;
        using NaxSpec = hix2_metal::KirMetalNaxTileSpec<
            8, 32, 32, 4, half, half, float, false, true, true, 1, 0, true>;
        threadgroup half s_a[TileA::kTotalElems];
        threadgroup half s_b[TileB::kTotalElems];
        threadgroup float s_c[8 * 32];
        const hix2_metal::KirMetalGl<const uint16_t> gl_x(x_buf, 1, 1, args.m_tokens, args.in_dim, args.x_stride);
        const hix2_metal::KirMetalGl<const uint16_t> gl_a(lora_a_buf, 1, 1, args.rank, args.in_dim, args.in_dim);
        const hix2_metal::KirMetalGl<uint16_t, 1, 1, -1, -1, true> gl_out(out_mid_buf, 1, 1, args.m_tokens, args.rank, args.rank);
        const TileA t_a(s_a);
        const TileB t_b(s_b);
        typename NaxSpec::op_type mm_op;
        auto cT = mm_op.template get_destination_cooperative_tensor<
            typename NaxSpec::tg_tensor_a,
            typename NaxSpec::tg_tensor_b,
            float>();
        NaxSpec::zero_coop_tensor(cT);
        for (uint32_t k0 = 0u; k0 < args.in_dim; k0 += 32u) {
            for (uint32_t i = tid; i < 8u * 32u; i += 128u) {
                const uint32_t rm = i >> 5;
                const uint32_t rk = i & 31u;
                t_a.store_elem(int(rm), int(rk), as_type<half>(*gl_x.at(0, 0, m0 + rm, k0 + rk)));
            }
            for (uint32_t i = tid; i < 32u * 32u; i += 128u) {
                const uint32_t rn = i >> 5;
                const uint32_t rk = i & 31u;
                t_b.store_elem(int(rn), int(rk), as_type<half>(*gl_a.at(0, 0, col0 + rn, k0 + rk)));
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            NaxSpec::run_tg(mm_op, s_a, s_b, cT);
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
        NaxSpec::store_tg(cT, s_c);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (uint32_t i = tid; i < 8u * 32u; i += 128u) {
            const uint32_t rm = i >> 5;
            const uint32_t rn = i & 31u;
            *gl_out.at(0, 0, m0 + rm, col0 + rn) = hix2_f2h_bits(s_c[i]);
        }
        return;
    }
#endif

    const hix2_metal::KirMetalGl<const uint16_t> gl_x(x_buf, 1, 1, args.m_tokens, args.in_dim, args.x_stride);
    const hix2_metal::KirMetalGl<const uint16_t> gl_a(lora_a_buf, 1, 1, args.rank, args.in_dim, args.in_dim);
    const hix2_metal::KirMetalGl<uint16_t, 1, 1, -1, -1, true> gl_out(out_mid_buf, 1, 1, args.m_tokens, args.rank, args.rank);
    device const uint16_t* ap = gl_a.at(0, 0, ri, 0);
    for (uint32_t tm = 0u; tm < 8u; ++tm) {
        const uint32_t t = m0 + tm;
        if (t >= args.m_tokens) break;
        const bool active = (t >= args.row_start) && (t < eff_end);
        float sum = 0.0f;
        if (active) {
            device const uint16_t* xp = gl_x.at(0, 0, t, 0);
            sum = solospec_metal_dot_f16_simd(xp, ap, args.in_dim, lane);
        }
        if (lane == 0u) {
            *gl_out.at(0, 0, t, ri) = hix2_f2h_bits(sum);
        }
    }
}

// ---------------------------------------------------------------------------
// 3. LoRA Up Add: y[t, y_row_off + row] += scale * dot(mid[t, :], lora_B[row, :])
//    Grid: (ceil(out_dim / 4), ceil(m_tokens / 8), 1), Block: (128, 1, 1)
// ---------------------------------------------------------------------------
kernel void hix2_solospec_lora_up_add_f16(
    constant Hix2SoloSpecLoraUpAddArgs& args [[buffer(0)]],
    uint3 tg_pos [[threadgroup_position_in_grid]],
    uint3 t_pos [[thread_position_in_threadgroup]]) {
    device const uint16_t* mid_buf = reinterpret_cast<device const uint16_t*>(args.mid_va);
    device const uint16_t* lora_b_buf = reinterpret_cast<device const uint16_t*>(args.lora_b_va);
    device uint16_t* y_buf = reinterpret_cast<device uint16_t*>(args.y_va);
    const uint32_t tid = t_pos.x;
    const uint32_t wave = tid >> 5;
    const uint32_t lane = tid & 31u;
    const uint32_t eff_end = (args.row_end != 0u && args.row_end < args.m_tokens)
        ? args.row_end
        : args.m_tokens;

    const uint32_t row = tg_pos.x * 4u + wave;
    const uint32_t m0 = tg_pos.y * 8u;
    if (m0 >= eff_end || m0 + 8u <= args.row_start || eff_end <= args.row_start || row >= args.out_dim) return;

    const hix2_metal::KirMetalGl<const uint16_t> gl_mid(mid_buf, 1, 1, args.m_tokens, args.rank, args.rank);
    const hix2_metal::KirMetalGl<const uint16_t> gl_b(lora_b_buf, 1, 1, args.out_dim, args.rank, args.rank);
    const hix2_metal::KirMetalGl<uint16_t, 1, 1, -1, -1, true> gl_y(y_buf, 1, 1, args.m_tokens, args.y_stride, args.y_stride);
    device const uint16_t* bp = gl_b.at(0, 0, row, 0);
    for (uint32_t tm = 0u; tm < 8u; ++tm) {
        const uint32_t t = m0 + tm;
        if (t < args.row_start || t >= eff_end) continue;
        device const uint16_t* mp = gl_mid.at(0, 0, t, 0);
        const float sum = solospec_metal_dot_f16_simd(mp, bp, args.rank, lane);
        if (lane == 0u) {
            device uint16_t* yp = gl_y.at(0, 0, t, args.y_row_off + row);
            const float cur = hix2_h_bits2f(*yp);
            *yp = hix2_f2h_bits(fma(args.scale, sum, cur));
        }
    }
}

// ---------------------------------------------------------------------------
// 4. Carry Partial Top-K (suppressing mask_token_id, optional softcap)
//    Grid: (num_parts, m_tokens, 1), Block: (256, 1, 1)
// ---------------------------------------------------------------------------
kernel void hix2_solospec_carry_part_f32(
    constant Hix2SoloSpecCarryPartArgs& args [[buffer(0)]],
    uint3 tg_pos [[threadgroup_position_in_grid]],
    uint3 t_pos [[thread_position_in_threadgroup]]) {
    device const float* logits_buf = reinterpret_cast<device const float*>(args.logits_va);
    device float* part_vals_buf = reinterpret_cast<device float*>(args.part_vals_va);
    device uint32_t* part_ids_buf = reinterpret_cast<device uint32_t*>(args.part_ids_va);
    const uint32_t part = tg_pos.x;
    const uint32_t t = tg_pos.y;
    const uint32_t tid = t_pos.x;
    if (part >= args.num_parts || t >= args.m_tokens || args.topk == 0u || args.topk > HIX2_SOLOSPEC_CARRY_TOPK) return;

    threadgroup float s_val[8];
    threadgroup uint32_t s_idx[8];
    threadgroup uint32_t s_picked[8];
    if (tid < 8u) s_picked[tid] = 0xFFFFFFFFu;
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const uint32_t chunk = (args.vocab_size + args.num_parts - 1u) / args.num_parts;
    const uint32_t v0 = part * chunk;
    const uint32_t v1 = min(v0 + chunk, args.vocab_size);
    const uint64_t row_base = static_cast<uint64_t>(t) * args.vocab_size;
    const uint64_t part_base = (static_cast<uint64_t>(t) * args.num_parts + part) * args.topk;

    const bool has_softcap = (args.softcap > 0.0f);
    const float inv_cap = has_softcap ? (1.0f / args.softcap) : 0.0f;
    for (uint32_t k = 0u; k < args.topk; ++k) {
        float bv = -1.0e30f;
        uint32_t bi = 0xFFFFFFFFu;
        for (uint32_t v = v0 + tid; v < v1; v += 256u) {
            if (v == args.mask_token_id) continue;
            bool seen = false;
            for (uint32_t p = 0u; p < k; ++p) {
                if (v == s_picked[p]) seen = true;
            }
            if (seen) continue;
            float val = logits_buf[row_base + v];
            if (has_softcap) val = solospec_metal_tanh_f32(val * inv_cap) * args.softcap;
            if (val > bv || (val == bv && v < bi)) {
                bv = val;
                bi = v;
            }
        }
        hix2_metal::kir_metal_block_argmax<256>(bv, bi, tid, s_val, s_idx);
        if (tid == 0u) {
            s_picked[k] = bi;
            part_vals_buf[part_base + k] = bv;
            part_ids_buf[part_base + k] = bi;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
}

// ---------------------------------------------------------------------------
// 5. Carry Final Top-K Merge + Softmax Weights + Argmax
//    Grid: (m_tokens, 1, 1), Block: (256, 1, 1)
// ---------------------------------------------------------------------------
kernel void hix2_solospec_carry_final_f32(
    constant Hix2SoloSpecCarryFinalArgs& args [[buffer(0)]],
    uint3 tg_pos [[threadgroup_position_in_grid]],
    uint3 t_pos [[thread_position_in_threadgroup]]) {
    device const float* part_vals_buf = reinterpret_cast<device const float*>(args.part_vals_va);
    device const uint32_t* part_ids_buf = reinterpret_cast<device const uint32_t*>(args.part_ids_va);
    device uint32_t* out_argmax_buf = reinterpret_cast<device uint32_t*>(args.out_argmax_va);
    device uint32_t* out_ids_buf = reinterpret_cast<device uint32_t*>(args.out_ids_va);
    device float* out_wts_buf = reinterpret_cast<device float*>(args.out_wts_va);
    const uint32_t t = tg_pos.x;
    const uint32_t tid = t_pos.x;
    if (t >= args.m_tokens || args.topk == 0u || args.topk > HIX2_SOLOSPEC_CARRY_TOPK) return;

    threadgroup float s_val[8];
    threadgroup uint32_t s_idx[8];
    threadgroup uint32_t s_picked[8];
    threadgroup float s_best_v[8];
    if (tid < 8u) {
        s_picked[tid] = 0xFFFFFFFFu;
        s_best_v[tid] = -1.0e30f;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const uint32_t n_cand = args.num_parts * args.topk;
    const uint64_t row_off = static_cast<uint64_t>(t) * n_cand;
    for (uint32_t k = 0u; k < args.topk; ++k) {
        float bv = -1.0e30f;
        uint32_t bi = 0xFFFFFFFFu;
        for (uint32_t c = tid; c < n_cand; c += 256u) {
            const uint32_t cid = part_ids_buf[row_off + c];
            if (cid == 0xFFFFFFFFu) continue;
            bool seen = false;
            for (uint32_t p = 0u; p < k; ++p) {
                if (cid == s_picked[p]) seen = true;
            }
            if (seen) continue;
            const float val = part_vals_buf[row_off + c];
            if (val > bv || (val == bv && cid < bi)) {
                bv = val;
                bi = cid;
            }
        }
        hix2_metal::kir_metal_block_argmax<256>(bv, bi, tid, s_val, s_idx);
        if (tid == 0u) {
            s_picked[k] = bi;
            s_best_v[k] = bv;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    if (tid == 0u) {
        if (args.out_argmax_va != 0ull) {
            out_argmax_buf[t] = s_picked[0];
        }
        if (args.out_ids_va != 0ull && args.out_wts_va != 0ull) {
            const uint64_t dst_off = static_cast<uint64_t>(t) * HIX2_SOLOSPEC_CARRY_TOPK;
            const float max_v = s_best_v[0];
            float sum_e = 0.0f;
            for (uint32_t k = 0u; k < args.topk; ++k) {
                if (s_picked[k] != 0xFFFFFFFFu) {
                    const float e = exp(s_best_v[k] - max_v);
                    out_wts_buf[dst_off + k] = e;
                    out_ids_buf[dst_off + k] = s_picked[k];
                    sum_e += e;
                } else {
                    out_wts_buf[dst_off + k] = 0.0f;
                    out_ids_buf[dst_off + k] = s_picked[0];
                }
            }
            const float inv_e = (sum_e > 0.0f) ? (1.0f / sum_e) : 1.0f;
            for (uint32_t k = 0u; k < args.topk; ++k) {
                out_wts_buf[dst_off + k] *= inv_e;
            }
            for (uint32_t k = args.topk; k < HIX2_SOLOSPEC_CARRY_TOPK; ++k) {
                out_wts_buf[dst_off + k] = 0.0f;
                out_ids_buf[dst_off + k] = s_picked[0];
            }
        }
    }
}
