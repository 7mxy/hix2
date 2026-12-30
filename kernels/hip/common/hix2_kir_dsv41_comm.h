#pragma once
// HIX2-KIR Wave32 DeepSeek-V4.1 communication & KV-sharing ops (#307, #308).
//
// Strictly address_space(1) global pointers (zero flat_* ops), zero raw arch
// #ifdefs, zero scratch, deterministic total-order tie-breaking, and exact
// packed INT8 per-32 record preservation for prematerialized sparse MLA.
//
// Clean HIX2-KIR reimplementation inspired by opengfx1030/radiance PRs #64/#65/#66 (Apache-2.0).

#include "hix2_abi.h"
#include "hix2_arch_spec.h"
#include "hix2_common.h"
#include "hix2_rdna.h"

#include <stdint.h>

namespace hix2_kir {

static_assert(kTargetArch.wave_size == 32, "DS41 comm ops require Wave32 target");

constexpr uint32_t kDs41IdxMergeMaxPairs = 2048u;
static_assert(kDs41IdxMergeMaxPairs * (sizeof(uint32_t) + sizeof(int32_t)) <=
                  static_cast<uint32_t>(kTargetArch.lds_per_cu_bytes) / 4u,
              "DS41 indexer merge LDS exceeds 1/4 CU budget");

__device__ __forceinline__ G_CPTR(uint16_t) ds41_resolve_premat_row_f16(
    G_CPTR(uint16_t) main_ptr,
    G_CPTR(int32_t) sel_ptr,
    uint32_t m,
    uint32_t selected_k,
    uint32_t head_dim,
    uint32_t s_idx,
    uint32_t sel_hi) {
    if (s_idx >= sel_hi) return nullptr;
    return (sel_ptr[s_idx] >= 0)
        ? (main_ptr + (static_cast<uint64_t>(m) * selected_k + s_idx) * head_dim)
        : nullptr;
}

__device__ __forceinline__ G_CPTR(uint8_t) ds41_resolve_premat_row_i8(
    G_CPTR(uint8_t) main_i8_ptr,
    G_CPTR(int32_t) sel_ptr,
    uint32_t m,
    uint32_t selected_k,
    uint32_t rec_bytes,
    uint32_t s_idx,
    uint32_t sel_hi) {
    if (s_idx >= sel_hi) return nullptr;
    return (sel_ptr[s_idx] >= 0)
        ? (main_i8_ptr + (static_cast<uint64_t>(m) * selected_k + s_idx) * rec_bytes)
        : nullptr;
}

__device__ __forceinline__ int32_t ds41_resolve_mat_src_row(
    const Hix2Ds41MatKvArgs& a,
    uint32_t m,
    uint32_t s_idx) {
    const int32_t crow = reinterpret_cast<G_CPTR(int32_t)>(a.selected_va)[
        static_cast<uint64_t>(m) * a.selected_stride + s_idx];
    if (crow < 0) return -1;
    if (a.res_va == 0ull) return crow;
    if (static_cast<uint32_t>(crow) >= a.n_src_rows) return -1;
    const int32_t slot = reinterpret_cast<G_CPTR(int32_t)>(a.res_va)[crow];
    return (slot >= 0 && static_cast<uint32_t>(slot) < a.n_slots) ? slot : -1;
}

__device__ __forceinline__ void ds41_copy_bytes_vec_or_zero(
    G_PTR(uint8_t) dst,
    G_CPTR(uint8_t) src,
    uint32_t nbytes,
    uint32_t tid,
    uint32_t nthreads) {
    const uint32_t n_u4 = nbytes >> 4;
    G_PTR(uint4) dst4 = reinterpret_cast<G_PTR(uint4)>(dst);
    if (src == nullptr) {
        for (uint32_t i = tid; i < n_u4; i += nthreads) dst4[i] = make_uint4(0u, 0u, 0u, 0u);
        for (uint32_t i = (n_u4 << 4) + tid; i < nbytes; i += nthreads) dst[i] = 0u;
    } else {
        G_CPTR(uint4) src4 = reinterpret_cast<G_CPTR(uint4)>(src);
        for (uint32_t i = tid; i < n_u4; i += nthreads) dst4[i] = src4[i];
        for (uint32_t i = (n_u4 << 4) + tid; i < nbytes; i += nthreads) dst[i] = src[i];
    }
}

// Issue #307: copy selected FP16 compressed KV rows into compact [m_tokens, selected_k, head_dim] scratch.
__device__ __forceinline__ void ds41_materialize_selected_kv_f16(
    const Hix2Ds41MatKvArgs& a,
    uint32_t s_idx,
    uint32_t m,
    uint32_t tid) {
    if (s_idx >= a.selected_k || m >= a.m_tokens) return;
    const uint32_t row_bytes = a.head_dim * 2u;
    const int32_t src_row = ds41_resolve_mat_src_row(a, m, s_idx);
    G_PTR(uint8_t) dst = reinterpret_cast<G_PTR(uint8_t)>(a.out_kv_va) +
        (static_cast<uint64_t>(m) * a.selected_k + s_idx) * row_bytes;
    G_CPTR(uint8_t) src = (src_row >= 0)
        ? (reinterpret_cast<G_CPTR(uint8_t)>(a.src_kv_va) +
           static_cast<uint64_t>(static_cast<uint32_t>(src_row)) * row_bytes)
        : nullptr;
    ds41_copy_bytes_vec_or_zero(dst, src, row_bytes, tid, 128u);
}

// Issue #307: copy selected packed INT8 per-32 KV records (head_dim bytes + 4*(head_dim/32) bytes
// FP16 scale/zp meta) verbatim into compact [m_tokens, selected_k, rec_bytes] scratch so
// hix2_ds41_sparse_mla_mqa8_splitk_i8_premat preserves exact INT8 query quantization & dot semantics.
__device__ __forceinline__ void ds41_materialize_selected_kv_i8_packed(
    const Hix2Ds41MatKvArgs& a,
    uint32_t s_idx,
    uint32_t m,
    uint32_t tid) {
    if (s_idx >= a.selected_k || m >= a.m_tokens) return;
    const uint32_t rec_bytes = a.head_dim + 4u * (a.head_dim >> 5);
    const int32_t src_row = ds41_resolve_mat_src_row(a, m, s_idx);
    G_PTR(uint8_t) dst = reinterpret_cast<G_PTR(uint8_t)>(a.out_kv_va) +
        (static_cast<uint64_t>(m) * a.selected_k + s_idx) * rec_bytes;
    G_CPTR(uint8_t) src = (src_row >= 0)
        ? (reinterpret_cast<G_CPTR(uint8_t)>(a.src_kv_va) +
           static_cast<uint64_t>(static_cast<uint32_t>(src_row)) * rec_bytes)
        : nullptr;
    ds41_copy_bytes_vec_or_zero(dst, src, rec_bytes, tid, 128u);
}

__device__ __forceinline__ uint32_t ds41_score_to_sort_key(float s) {
    if (s == 0.0f) s = 0.0f; // normalize -0.0f to +0.0f
    const uint32_t bits = __builtin_bit_cast(uint32_t, s);
    return (bits & 0x80000000u) ? ~bits : (bits ^ 0x80000000u);
}

// Issue #308: deterministic single-workgroup merge of TP-sharded (score, global_id) top-K pairs.
// Exact total-order descending sort: higher score wins, ties broken by smaller global_id; id < 0 loses.
__device__ __forceinline__ void ds41_idx_topk_merge_pairs(
    const Hix2Ds41IdxTopkMergeArgs& a,
    uint32_t* s_key,
    int32_t* s_id,
    uint32_t tid) {
    const uint32_t total = a.world * a.k_local;
    uint32_t n_pad = 1u;
    while (n_pad < total && n_pad < kDs41IdxMergeMaxPairs) n_pad <<= 1u;

    G_CPTR(float) sc_p = reinterpret_cast<G_CPTR(float)>(a.in_scores_va);
    G_CPTR(int32_t) id_p = reinterpret_cast<G_CPTR(int32_t)>(a.in_ids_va);

    for (uint32_t i = tid; i < n_pad; i += 256u) {
        if (i < total) {
            const int32_t id = id_p[i];
            if (id >= 0) {
                s_key[i] = ds41_score_to_sort_key(sc_p[i]);
                s_id[i] = id;
            } else {
                s_key[i] = 0u;
                s_id[i] = -1;
            }
        } else {
            s_key[i] = 0u;
            s_id[i] = -1;
        }
    }
    __syncthreads();

    for (uint32_t k = 2u; k <= n_pad; k <<= 1u) {
        for (uint32_t j = k >> 1u; j > 0u; j >>= 1u) {
            for (uint32_t i = tid; i < n_pad; i += 256u) {
                const uint32_t ixj = i ^ j;
                if (ixj > i) {
                    const bool desc = ((i & k) == 0u);
                    const uint32_t ki = s_key[i], kj = s_key[ixj];
                    const int32_t idi = s_id[i], idj = s_id[ixj];
                    bool i_beats_j = false;
                    if (idi < 0) {
                        i_beats_j = false;
                    } else if (idj < 0) {
                        i_beats_j = true;
                    } else if (ki != kj) {
                        i_beats_j = (ki > kj);
                    } else {
                        i_beats_j = (idi < idj);
                    }
                    const bool swap = desc ? !i_beats_j : i_beats_j;
                    if (swap) {
                        s_key[i] = kj;
                        s_key[ixj] = ki;
                        s_id[i] = idj;
                        s_id[ixj] = idi;
                    }
                }
            }
            __syncthreads();
        }
    }

    G_PTR(int32_t) out_p = reinterpret_cast<G_PTR(int32_t)>(a.out_ids_va);
    for (uint32_t i = tid; i < a.topk_out; i += 256u) {
        out_p[i] = (i < n_pad) ? s_id[i] : -1;
    }
}

} // namespace hix2_kir
