// DeepSeek-V4.1 Sparse MLA with HI2-KV Rotated Compressed KV Cache (hi2-8b/6b/5b/4b).
//
// Strictly address_space(1) global pointers (zero flat_* ops), zero raw arch #ifdefs,
// cooperative 8-key LDS tile (8.3 KiB LDS, uint4 coalesced loads), zero scratch,
// Wave32 in-register FWHT-32 reusing hix2_kir_rkv.h verbatim.
//
// Record layout per compressed row (16B-aligned, k_pe ALWAYS exact FP16):
//   [HI2-KV rotated c_kv (c_dim = head_dim - rope_dim)] [pad to 16B] [exact FP16 k_pe (rope_dim * 2)]
//
// 2-Wave32/head cooperative tiled design (4 heads/CTA, block=256, 8 keys/tile):
//   - All 8 waves cooperatively load 8 distinct compressed rows once per tile via 16B uint4 loads.
//   - Sub-wave 0 owns groups 0..7 (dims 0..255); sub-wave 1 owns groups 8..15 (dims 256..511).
//   - All 8 partial dot products exchange in one barrier; online softmax rescales ONCE per 8-key tile.
//   - Orthogonality + linearity of FWHT-32: one forward FWHT on Q & acc before Phase 2,
//     one inverse FWHT on acc after Phase 2 (zero per-key FWHT butterflies!).
//   - Compatible with existing hix2_ds41_sparse_mla_splitk_reduce unmodified.

#include "deepseek41/hix2_deepseek41_abi.h"
#include "hix2_kir_rkv.h"

namespace {

constexpr uint32_t kRkvHalfGroups = 8u; // 2 Wave32s/head x 8 groups = 16 groups (head_dim <= 512)
constexpr uint32_t kRkvHeadsPerCta = 4u;
constexpr uint32_t kRkvTileKeys = 8u;
constexpr uint32_t kRkvRowU32Cap = 256u; // 1024 B/row (fits exact FP16 d=512 AND all HI2-KV rows)
constexpr uint32_t kRkvMaxSinkRows = 4u;

__device__ __forceinline__ float rkv_exp_f32(float x) {
    return exp2f(x * 1.4426950408889634f);
}

__device__ __forceinline__ uint32_t rkv_mla_k_pe_off(uint32_t kv_mode, uint32_t c_dim) {
    const uint32_t c_bytes = hix2_kir::rkv_record_bytes(kv_mode, c_dim);
    return (c_bytes + 15u) & ~15u;
}

__device__ __forceinline__ bool rkv_mla_valid_geom(uint32_t head_dim, uint32_t rope_dim, uint32_t kv_mode) {
    if (head_dim == 0u || head_dim > 512u || rope_dim >= head_dim) return false;
    const uint32_t c_dim = head_dim - rope_dim;
    if ((c_dim & 63u) != 0u || (rope_dim & 31u) != 0u) return false;
    const uint32_t bits = hix2_kir::rkv_mode_bits(kv_mode);
    return (bits == 8u || bits == 6u || bits == 5u || bits == 4u);
}

template <uint32_t Bits>
__device__ __forceinline__ constexpr uint32_t rkv_mode_for_bits() {
    return (Bits == 8u) ? HIX2_KV_MODE_HI2_8B
         : (Bits == 6u) ? HIX2_KV_MODE_HI2_6B
         : (Bits == 5u) ? HIX2_KV_MODE_HI2_5B
                        : HIX2_KV_MODE_HI2_4B;
}

// Decode one 32-ch group from LDS row buffer (exact planar match with hix2_kir::rkv_decode_group32).
template <uint32_t Bits>
__device__ __forceinline__ float rkv_decode_group32_lds(
    uint32_t lane, uint32_t group_idx, uint32_t c_dim, const uint8_t* row_ptr) {
    if constexpr (Bits == 8u) {
        const int q = static_cast<int>(static_cast<int8_t>(row_ptr[group_idx * 32u + lane]));
        const uint16_t sh = reinterpret_cast<const uint16_t*>(row_ptr + c_dim)[group_idx];
        return static_cast<float>(q) * hix2_h_bits2f(sh);
    }
    const uint32_t lo_bytes = c_dim >> 1;
    const uint8_t packed = row_ptr[group_idx * 16u + (lane >> 1)];
    uint32_t u = ((lane & 1u) != 0u) ? (static_cast<uint32_t>(packed) >> 4) : (static_cast<uint32_t>(packed) & 15u);
    int q = 0;
    uint32_t scale_off = lo_bytes;
    if constexpr (Bits == 6u) {
        const uint32_t half = lane >> 4;
        const uint32_t e16 = lane & 15u;
        const uint32_t hi_word = reinterpret_cast<const uint32_t*>(row_ptr + lo_bytes)[group_idx * 2u + half];
        const uint32_t hb = (hi_word >> (hix2_kir::rkv_hi2_byte(e16) * 8u + hix2_kir::rkv_hi2_shift(e16))) & 3u;
        u |= (hb << 4);
        q = (u >= 32u) ? (static_cast<int>(u) - 64) : static_cast<int>(u);
        scale_off = lo_bytes + (c_dim >> 2);
    } else if constexpr (Bits == 5u) {
        const uint32_t mask = reinterpret_cast<const uint32_t*>(row_ptr + lo_bytes)[group_idx];
        u |= (((mask >> lane) & 1u) << 4);
        q = (u >= 16u) ? (static_cast<int>(u) - 32) : static_cast<int>(u);
        scale_off = lo_bytes + (c_dim >> 3);
    } else {
        q = (u >= 8u) ? (static_cast<int>(u) - 16) : static_cast<int>(u);
    }
    const uint16_t sh = reinterpret_cast<const uint16_t*>(row_ptr + scale_off)[group_idx];
    return (static_cast<float>(q) + 0.5f) * hix2_h_bits2f(sh);
}

template <uint32_t Bits>
__device__ __forceinline__ float rkv_load_decoded_g_lds(
    uint32_t lane, uint32_t g, uint32_t c_dim, uint32_t c_grp, uint32_t n_grp,
    uint32_t k_pe_off, const uint8_t* rec, uint8_t is_sink) {
    if (is_sink != 0u) {
        if (g >= n_grp) return 0.0f;
        float kv = hix2_h_bits2f(reinterpret_cast<const uint16_t*>(rec)[g * 32u + lane]);
        if (g < c_grp) kv = hix2_kir::rkv_fwht32_fwd(kv, lane, g);
        return kv;
    }
    if (g < c_grp) {
        return rkv_decode_group32_lds<Bits>(lane, g, c_dim, rec);
    }
    if (g < n_grp) {
        return hix2_h_bits2f(reinterpret_cast<const uint16_t*>(rec + k_pe_off)[(g - c_grp) * 32u + lane]);
    }
    return 0.0f;
}

} // namespace

// Quantize compressed FP16 MLA rows into HI2-KV records (keeping k_pe exact FP16)
// and copy rows [0..3] verbatim into sink_f16_va (S4 exact FP16 protection).
// Grid: (n_rows, ceil((head_dim / 32) / 8), 1), Block: (256, 1, 1) (8 Wave32 groups/CTA).
extern "C" __global__ __launch_bounds__(256)
void hix2_ds41_kv_quant_rkv(Hix2Ds41KvQuantRkvArgs a) {
    const uint32_t row = blockIdx.x;
    const uint32_t wave = threadIdx.x >> 5;
    const uint32_t lane = threadIdx.x & 31u;
    const uint32_t g = blockIdx.y * 8u + wave;

    if (row >= a.n_rows || !rkv_mla_valid_geom(a.head_dim, a.rope_dim, a.kv_mode)) return;
    const uint32_t c_dim = a.head_dim - a.rope_dim;
    const uint32_t c_grp = c_dim >> 5;
    const uint32_t pe_grp = a.rope_dim >> 5;
    const uint32_t n_grp = c_grp + pe_grp;
    if (g >= n_grp) return;

    const uint32_t src_stride = (a.src_stride > 0u) ? a.src_stride : a.head_dim;
    const uint32_t k_pe_off = rkv_mla_k_pe_off(a.kv_mode, c_dim);
    const uint32_t min_rb = k_pe_off + a.rope_dim * 2u;
    const uint32_t row_bytes = (a.row_bytes >= min_rb) ? a.row_bytes : min_rb;

    const uint64_t src_off = static_cast<uint64_t>(row) * src_stride + g * 32u + lane;
    const uint16_t x_bits = reinterpret_cast<G_CPTR(uint16_t)>(a.src_f16_va)[src_off];

    // S4 exact FP16 protection for compressed rows 0..3.
    const uint32_t logical_row = a.row_start + row;
    if (a.sink_f16_va != 0ull && logical_row < kRkvMaxSinkRows) {
        reinterpret_cast<G_PTR(uint16_t)>(a.sink_f16_va)[
            static_cast<uint64_t>(logical_row) * a.head_dim + g * 32u + lane] = x_bits;
    }

    G_PTR(uint8_t) dst_rec = reinterpret_cast<G_PTR(uint8_t)>(a.dst_rkv_va) +
        static_cast<uint64_t>(row) * row_bytes;
    if (g < c_grp) {
        const float x = hix2_h_bits2f(x_bits);
        const float y = hix2_kir::rkv_fwht32_fwd(x, lane, g);
        hix2_kir::rkv_encode_group32(y, lane, g, c_dim, a.kv_mode, dst_rec);
    } else {
        // Exact untouched FP16 k_pe tail (16B-aligned offset).
        const uint32_t pe_off_elems = (g - c_grp) * 32u + lane;
        reinterpret_cast<G_PTR(uint16_t)>(dst_rec + k_pe_off)[pe_off_elems] = x_bits;
    }
}

// Tiled Split-K 4-head MQA Sparse MLA reader (2 Wave32s/head, 8 keys/tile in LDS).
// Grid: (ceil(n_heads / 4), m_tokens, split_k), Block: (256, 1, 1).
template <uint32_t Bits>
__device__ __forceinline__ void rkv_sparse_mla_impl(const Hix2Ds41SparseMlaRkvArgs& a) {
    constexpr uint32_t kMode = rkv_mode_for_bits<Bits>();
    const uint32_t wave = threadIdx.x >> 5;
    const uint32_t lane = threadIdx.x & 31u;
    const uint32_t h_in_cta = wave >> 1;
    const uint32_t sub = wave & 1u;
    const uint32_t g_base = sub * kRkvHalfGroups;
    const uint32_t head = blockIdx.x * kRkvHeadsPerCta + h_in_cta;
    const uint32_t m = blockIdx.y;
    const uint32_t sp = blockIdx.z;
    const uint32_t split_k = (a.split_k > 0u) ? a.split_k : 1u;

    if (m >= a.m_tokens || sp >= split_k) return;
    const bool active = (head < a.n_heads);

    const uint32_t c_dim = a.head_dim - a.rope_dim;
    const uint32_t c_grp = c_dim >> 5;
    const uint32_t n_grp = a.head_dim >> 5;
    const uint32_t k_pe_off = rkv_mla_k_pe_off(kMode, c_dim);
    const uint32_t min_rb = k_pe_off + a.rope_dim * 2u;
    const uint32_t row_bytes = (a.row_bytes >= min_rb) ? a.row_bytes : min_rb;
    const uint32_t row_u4 = row_bytes >> 4;
    const uint32_t fp16_u4 = a.head_dim >> 3;

    const uint32_t cur_pos = a.start_pos + m;
    const uint32_t swa_count = ((cur_pos + 1u) < a.window_cap) ? (cur_pos + 1u) : a.window_cap;
    const uint32_t swa_first = cur_pos + 1u - swa_count;

    G_CPTR(int32_t) sel_ptr = (a.selected_va != 0ull)
        ? (reinterpret_cast<G_CPTR(int32_t)>(a.selected_va) + static_cast<uint64_t>(m) * a.selected_stride)
        : nullptr;
    const uint32_t sel_avail = (a.ratio > 0u && sel_ptr != nullptr) ? ((cur_pos + 1u) / a.ratio) : 0u;
    const uint32_t sel_count = (sel_avail < a.selected_k) ? sel_avail : a.selected_k;
    const uint32_t total_keys = swa_count + sel_count;

    const uint32_t chunk = (total_keys + split_k - 1u) / split_k;
    const uint32_t k_start = sp * chunk;
    const uint32_t k_end = ((k_start + chunk) < total_keys) ? (k_start + chunk) : total_keys;

    __shared__ uint32_t s_tile[kRkvTileKeys][kRkvRowU32Cap];
    __shared__ float s_dot[kRkvHeadsPerCta][2][kRkvTileKeys];
    __shared__ uint8_t s_valid[kRkvTileKeys];
    __shared__ uint8_t s_is_sink[kRkvTileKeys];

    float q[kRkvHalfGroups];
    float acc[kRkvHalfGroups];
    G_CPTR(uint16_t) q_row = active
        ? (reinterpret_cast<G_CPTR(uint16_t)>(a.q_va) + (static_cast<uint64_t>(m) * a.n_heads + head) * a.head_dim)
        : nullptr;
    #pragma unroll
    for (uint32_t i = 0u; i < kRkvHalfGroups; ++i) {
        const uint32_t g = g_base + i;
        q[i] = (active && g < n_grp) ? hix2_h_bits2f(q_row[g * 32u + lane]) : 0.0f;
        acc[i] = 0.0f;
    }

    float high = -1.0e30f;
    float denom = 0.0f;

    // Phase 1: Exact FP16 sliding window (>= 32 recent tokens), 8 keys/tile.
    const uint32_t swa_lo = (k_start < swa_count) ? k_start : swa_count;
    const uint32_t swa_hi = (k_end < swa_count) ? k_end : swa_count;
    if (swa_lo < swa_hi) {
        G_CPTR(uint16_t) win_ptr = reinterpret_cast<G_CPTR(uint16_t)>(a.window_va);
        G_CPTR(uint16_t) rec_ptr = reinterpret_cast<G_CPTR(uint16_t)>(a.recent_kv_va);
        for (uint32_t k_base = swa_lo; k_base < swa_hi; k_base += kRkvTileKeys) {
            const uint32_t rem = swa_hi - k_base;
            const uint32_t n_kt = (rem < kRkvTileKeys) ? rem : kRkvTileKeys;
            if (wave < n_kt) {
                const uint32_t kpos = swa_first + k_base + wave;
                G_CPTR(uint16_t) k_row = (a.prefill_kv_len > 0u && kpos >= a.start_pos)
                    ? (rec_ptr + static_cast<uint64_t>(kpos - a.start_pos) * a.head_dim)
                    : (win_ptr + static_cast<uint64_t>(kpos % a.window_cap) * a.head_dim);
                for (uint32_t ui = lane; ui < fp16_u4; ui += 32u) {
                    *reinterpret_cast<uint4*>(&s_tile[wave][ui * 4u]) = reinterpret_cast<G_CPTR(uint4)>(k_row)[ui];
                }
                if (lane == 0u) s_valid[wave] = 1u;
            } else if (lane == 0u) {
                s_valid[wave] = 0u;
            }
            __syncthreads();

            for (uint32_t kt = 0u; kt < n_kt; ++kt) {
                float dot = 0.0f;
                if (active) {
                    const uint16_t* k_lds = reinterpret_cast<const uint16_t*>(&s_tile[kt][0]);
                    #pragma unroll
                    for (uint32_t i = 0u; i < kRkvHalfGroups; ++i) {
                        const uint32_t g = g_base + i;
                        if (g < n_grp) dot = fmaf(q[i], hix2_h_bits2f(k_lds[g * 32u + lane]), dot);
                    }
                    const float wd = hix2_kir::rkv_wave_sum_asc_f32(dot);
                    if (lane == 0u) s_dot[h_in_cta][sub][kt] = wd;
                }
            }
            __syncthreads();

            if (active) {
                float tile_high = high;
                for (uint32_t kt = 0u; kt < n_kt; ++kt) {
                    const float sc = (s_dot[h_in_cta][0][kt] + s_dot[h_in_cta][1][kt]) * a.scale;
                    if (sc > tile_high) tile_high = sc;
                }
                if (tile_high > high) {
                    const float corr = rkv_exp_f32(high - tile_high);
                    denom *= corr;
                    #pragma unroll
                    for (uint32_t i = 0u; i < kRkvHalfGroups; ++i) acc[i] *= corr;
                    high = tile_high;
                }
                for (uint32_t kt = 0u; kt < n_kt; ++kt) {
                    const float sc = (s_dot[h_in_cta][0][kt] + s_dot[h_in_cta][1][kt]) * a.scale;
                    const float p = rkv_exp_f32(sc - high);
                    denom += p;
                    const uint16_t* k_lds = reinterpret_cast<const uint16_t*>(&s_tile[kt][0]);
                    #pragma unroll
                    for (uint32_t i = 0u; i < kRkvHalfGroups; ++i) {
                        const uint32_t g = g_base + i;
                        if (g < n_grp) acc[i] = fmaf(p, hix2_h_bits2f(k_lds[g * 32u + lane]), acc[i]);
                    }
                }
            }
            __syncthreads();
        }
    }

    // Phase 2: Compressed HI2-KV rows in rotated FWHT-32 basis (k_pe exact FP16), 8 keys/tile.
    const uint32_t sel_lo = (k_start > swa_count) ? (k_start - swa_count) : 0u;
    const uint32_t sel_hi = (k_end > swa_count) ? (k_end - swa_count) : 0u;
    if (sel_lo < sel_hi && a.main_kv_va != 0ull && sel_ptr != nullptr) {
        if (active) {
            #pragma unroll
            for (uint32_t i = 0u; i < kRkvHalfGroups; ++i) {
                const uint32_t g = g_base + i;
                if (g < c_grp) {
                    q[i] = hix2_kir::rkv_fwht32_fwd(q[i], lane, g);
                    acc[i] = hix2_kir::rkv_fwht32_fwd(acc[i], lane, g);
                }
            }
        }

        G_CPTR(uint8_t) main_ptr = reinterpret_cast<G_CPTR(uint8_t)>(a.main_kv_va);
        G_CPTR(uint16_t) sink_kv_ptr = (a.sink_kv_va != 0ull)
            ? reinterpret_cast<G_CPTR(uint16_t)>(a.sink_kv_va)
            : nullptr;

        for (uint32_t s_base = sel_lo; s_base < sel_hi; s_base += kRkvTileKeys) {
            const uint32_t rem = sel_hi - s_base;
            const uint32_t n_kt = (rem < kRkvTileKeys) ? rem : kRkvTileKeys;
            if (wave < n_kt) {
                const int32_t crow = sel_ptr[s_base + wave];
                if (crow >= 0) {
                    const uint32_t urow = static_cast<uint32_t>(crow);
                    if (sink_kv_ptr != nullptr && urow < a.sink_rows) {
                        G_CPTR(uint16_t) srow = sink_kv_ptr + static_cast<uint64_t>(urow) * a.head_dim;
                        for (uint32_t ui = lane; ui < fp16_u4; ui += 32u) {
                            *reinterpret_cast<uint4*>(&s_tile[wave][ui * 4u]) = reinterpret_cast<G_CPTR(uint4)>(srow)[ui];
                        }
                        if (lane == 0u) { s_valid[wave] = 1u; s_is_sink[wave] = 1u; }
                    } else {
                        G_CPTR(uint8_t) rec = main_ptr + static_cast<uint64_t>(urow) * row_bytes;
                        for (uint32_t ui = lane; ui < row_u4; ui += 32u) {
                            *reinterpret_cast<uint4*>(&s_tile[wave][ui * 4u]) = reinterpret_cast<G_CPTR(uint4)>(rec)[ui];
                        }
                        if (lane == 0u) { s_valid[wave] = 1u; s_is_sink[wave] = 0u; }
                    }
                } else if (lane == 0u) {
                    s_valid[wave] = 0u;
                    s_is_sink[wave] = 0u;
                }
            } else if (lane == 0u) {
                s_valid[wave] = 0u;
                s_is_sink[wave] = 0u;
            }
            __syncthreads();

            for (uint32_t kt = 0u; kt < n_kt; ++kt) {
                if (s_valid[kt] == 0u) continue;
                if (active) {
                    const uint8_t* rec = reinterpret_cast<const uint8_t*>(&s_tile[kt][0]);
                    const uint8_t is_sk = s_is_sink[kt];
                    float dot = 0.0f;
                    #pragma unroll
                    for (uint32_t i = 0u; i < kRkvHalfGroups; ++i) {
                        const uint32_t g = g_base + i;
                        if (g < n_grp) {
                            dot = fmaf(q[i], rkv_load_decoded_g_lds<Bits>(lane, g, c_dim, c_grp, n_grp, k_pe_off, rec, is_sk), dot);
                        }
                    }
                    const float wd = hix2_kir::rkv_wave_sum_asc_f32(dot);
                    if (lane == 0u) s_dot[h_in_cta][sub][kt] = wd;
                }
            }
            __syncthreads();

            if (active) {
                float tile_high = high;
                for (uint32_t kt = 0u; kt < n_kt; ++kt) {
                    if (s_valid[kt] == 0u) continue;
                    const float sc = (s_dot[h_in_cta][0][kt] + s_dot[h_in_cta][1][kt]) * a.scale;
                    if (sc > tile_high) tile_high = sc;
                }
                if (tile_high > high) {
                    const float corr = rkv_exp_f32(high - tile_high);
                    denom *= corr;
                    #pragma unroll
                    for (uint32_t i = 0u; i < kRkvHalfGroups; ++i) acc[i] *= corr;
                    high = tile_high;
                }
                for (uint32_t kt = 0u; kt < n_kt; ++kt) {
                    if (s_valid[kt] == 0u) continue;
                    const float sc = (s_dot[h_in_cta][0][kt] + s_dot[h_in_cta][1][kt]) * a.scale;
                    const float p = rkv_exp_f32(sc - high);
                    denom += p;
                    const uint8_t* rec = reinterpret_cast<const uint8_t*>(&s_tile[kt][0]);
                    const uint8_t is_sk = s_is_sink[kt];
                    #pragma unroll
                    for (uint32_t i = 0u; i < kRkvHalfGroups; ++i) {
                        const uint32_t g = g_base + i;
                        if (g < n_grp) {
                            acc[i] = fmaf(p, rkv_load_decoded_g_lds<Bits>(lane, g, c_dim, c_grp, n_grp, k_pe_off, rec, is_sk), acc[i]);
                        }
                    }
                }
            }
            __syncthreads();
        }

        if (active) {
            #pragma unroll
            for (uint32_t i = 0u; i < kRkvHalfGroups; ++i) {
                const uint32_t g = g_base + i;
                if (g < c_grp) acc[i] = hix2_kir::rkv_fwht32_inv(acc[i], lane, g);
            }
        }
    }

    if (!active) return;

    if (split_k > 1u) {
        const uint64_t lse_idx = (static_cast<uint64_t>(m) * split_k + sp) * a.n_heads + head;
        if (sub == 0u) {
            reinterpret_cast<G_PTR(float2)>(a.partial_lse_va)[lse_idx] = (denom > 0.0f)
                ? make_float2(high, denom)
                : make_float2(-1.0e30f, 0.0f);
        }
        if (denom > 0.0f) {
            G_PTR(float) po_row = reinterpret_cast<G_PTR(float)>(a.partial_o_va) +
                lse_idx * static_cast<uint64_t>(a.head_dim);
            #pragma unroll
            for (uint32_t i = 0u; i < kRkvHalfGroups; ++i) {
                const uint32_t g = g_base + i;
                if (g < n_grp) po_row[g * 32u + lane] = acc[i];
            }
        }
        return;
    }

    const float sink_val = reinterpret_cast<G_CPTR(float)>(a.sink_va)[head];
    const float max_high = fmaxf(high, sink_val);
    const float corr_w = (denom > 0.0f) ? rkv_exp_f32(high - max_high) : 0.0f;
    const float tot_denom = rkv_exp_f32(sink_val - max_high) + ((denom > 0.0f) ? (denom * corr_w) : 0.0f);
    const float scale_out = (tot_denom > 0.0f) ? (corr_w / tot_denom) : 0.0f;

    G_PTR(uint16_t) out_row = reinterpret_cast<G_PTR(uint16_t)>(a.out_va) +
        (static_cast<uint64_t>(m) * a.n_heads + head) * a.head_dim;
    #pragma unroll
    for (uint32_t i = 0u; i < kRkvHalfGroups; ++i) {
        const uint32_t g = g_base + i;
        if (g < n_grp) out_row[g * 32u + lane] = hix2_f2h_bits(acc[i] * scale_out);
    }
}

extern "C" __global__ __launch_bounds__(256)
void hix2_ds41_sparse_mla_rkv_8b(Hix2Ds41SparseMlaRkvArgs a) {
    if (!rkv_mla_valid_geom(a.head_dim, a.rope_dim, HIX2_KV_MODE_HI2_8B)) return;
    rkv_sparse_mla_impl<8u>(a);
}

extern "C" __global__ __launch_bounds__(256)
void hix2_ds41_sparse_mla_rkv_6b(Hix2Ds41SparseMlaRkvArgs a) {
    if (!rkv_mla_valid_geom(a.head_dim, a.rope_dim, HIX2_KV_MODE_HI2_6B)) return;
    rkv_sparse_mla_impl<6u>(a);
}

extern "C" __global__ __launch_bounds__(256)
void hix2_ds41_sparse_mla_rkv_5b(Hix2Ds41SparseMlaRkvArgs a) {
    if (!rkv_mla_valid_geom(a.head_dim, a.rope_dim, HIX2_KV_MODE_HI2_5B)) return;
    rkv_sparse_mla_impl<5u>(a);
}

extern "C" __global__ __launch_bounds__(256)
void hix2_ds41_sparse_mla_rkv_4b(Hix2Ds41SparseMlaRkvArgs a) {
    if (!rkv_mla_valid_geom(a.head_dim, a.rope_dim, HIX2_KV_MODE_HI2_4B)) return;
    rkv_sparse_mla_impl<4u>(a);
}
