#pragma once

#include "../common/hix2_kir_hi2_legacy.h"

__device__ __forceinline__ uint32_t hix2_decode_i3_pair(
    const uint32_t m2, const uint32_t s2,
    const uint32_t pos_lo, const uint32_t pos_hi,
    const uint32_t neg_lo, const uint32_t neg_hi) {
    return hix2_kir::hi2_v4_decode_i3_pair(m2, s2, pos_lo, pos_hi, neg_lo, neg_hi);
}

__device__ __forceinline__ uint32_t hix2_decode_i3_pair_sym(
    const uint32_t m2, const uint32_t s2,
    const uint32_t pos_lo, const uint32_t pos_hi) {
    return hix2_kir::hi2_v4_decode_i3_pair_sym(m2, s2, pos_lo, pos_hi);
}

__device__ __forceinline__ void hix2_decode8_i3(
    const uint32_t w, const uint32_t s16, const bool sym,
    const uint32_t pos_lo, const uint32_t pos_hi,
    const uint32_t neg_lo, const uint32_t neg_hi,
    uint32_t (&d)[8]) {
    hix2_kir::hi2_v4_decode8_i3(w, s16, sym, pos_lo, pos_hi, neg_lo, neg_hi, d);
}

__device__ __forceinline__ float hix2_dot8_decoded(
    const uint32_t (&d)[8], const uint4 xa, const uint4 xb, float acc) {
    return hix2_kir::hi2_v4_dot8_decoded(d, xa, xb, acc);
}

__device__ __forceinline__ float hix2_dot8_i3_perm(
    const uint32_t w, const uint32_t s16, const uint4 xa, const uint4 xb,
    const uint32_t pos_lo, const uint32_t pos_hi,
    const uint32_t neg_lo, const uint32_t neg_hi, float acc) {
    return hix2_kir::hi2_v4_dot8_i3_perm(w, s16, xa, xb, pos_lo, pos_hi, neg_lo, neg_hi, acc);
}

__device__ __forceinline__ float hix2_dot8_i3_perm_sym(
    const uint32_t w, const uint32_t s16, const uint4 xa, const uint4 xb,
    const uint32_t pos_lo, const uint32_t pos_hi, float acc) {
    return hix2_kir::hi2_v4_dot8_i3_perm_sym(w, s16, xa, xb, pos_lo, pos_hi, acc);
}

__device__ __forceinline__ bool hix2_hi2_v4_load_lut(
    uint32_t bx, uint32_t tiles3, uint32_t tiles4,
    uint32_t c3, uint32_t c4, uint32_t c2, uint32_t tid,
    G_CPTR(uint16_t) cb4, G_CPTR(uint16_t) cb2,
    uint32_t* lds_i4, uint2* lds_i2, uint32_t& global_bucket_r) {
    return hix2_kir::kir_hi2_v4_load_lut(
        bx, tiles3, tiles4, c3, c4, c2, tid, cb4, cb2, lds_i4, lds_i2, global_bucket_r);
}

__device__ __forceinline__ void hix2_hi2_v4_dot_rows(
    G_CPTR(uint4) x_base, const uint32_t (&in_rows)[4], uint32_t n_m,
    uint32_t bx, uint32_t tiles3, uint32_t tiles4,
    uint32_t c3, uint32_t c4, uint32_t c2, uint32_t k_pad, bool sym,
    uint32_t cb3_pos_lo, uint32_t cb3_pos_hi, uint32_t cb3_neg_lo, uint32_t cb3_neg_hi,
    G_CPTR(uint32_t) w_i3, G_CPTR(uint32_t) w_i4, G_CPTR(uint32_t) w_i2,
    G_CPTR(uint16_t) row_scale, G_CPTR(uint16_t) row_id,
    const uint32_t* lds_i4, const uint2* lds_i2, uint32_t global_bucket_r,
    G_PTR(uint16_t) out_base, uint32_t out_stride, const uint32_t (&out_rows)[4]) {
    hix2_kir::kir_hi2_v4_dot_rows(
        x_base, in_rows, n_m, bx, tiles3, tiles4, c3, c4, c2, k_pad, sym,
        cb3_pos_lo, cb3_pos_hi, cb3_neg_lo, cb3_neg_hi,
        w_i3, w_i4, w_i2, row_scale, row_id, lds_i4, lds_i2, global_bucket_r,
        out_base, out_stride, out_rows);
}
