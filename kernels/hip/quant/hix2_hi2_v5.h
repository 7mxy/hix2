#pragma once

#include "../common/hix2_kir_hi2_legacy.h"

__device__ __forceinline__ void hix2_v5_unpack_i2_4(
    const uint32_t w, const uint32_t cb2_i8, uint32_t (&q)[4]) {
    hix2_kir::hi2_v5_unpack_i2_4(w, cb2_i8, q);
}

__device__ __forceinline__ void hix2_v5_unpack_i3_8(
    const uint32_t w0, const uint32_t w1, const uint32_t w2,
    const uint32_t cb3_pos, const uint32_t cb3_neg, uint32_t (&q)[8]) {
    hix2_kir::hi2_v5_unpack_i3_8(w0, w1, w2, cb3_pos, cb3_neg, q);
}

__device__ __forceinline__ void hix2_v5_unpack_i3_4_lo(
    const uint32_t w0, const uint32_t w1,
    const uint32_t cb3_pos, const uint32_t cb3_neg, uint32_t (&q)[4]) {
    hix2_kir::hi2_v5_unpack_i3_4_lo(w0, w1, cb3_pos, cb3_neg, q);
}

__device__ __forceinline__ void hix2_v5_unpack_i3_4_hi(
    const uint32_t w1, const uint32_t w2,
    const uint32_t cb3_pos, const uint32_t cb3_neg, uint32_t (&q)[4]) {
    hix2_kir::hi2_v5_unpack_i3_4_hi(w1, w2, cb3_pos, cb3_neg, q);
}

__device__ __forceinline__ void hix2_v5_unpack_i4_2(
    const uint32_t w, const uint32_t cb0, const uint32_t cb1,
    const uint32_t cb2, const uint32_t cb3, uint32_t& q0, uint32_t& q1) {
    hix2_kir::hi2_v5_unpack_i4_2(w, cb0, cb1, cb2, cb3, q0, q1);
}

__device__ __forceinline__ uint32_t hix2_v5_pack_i8x4(
    float v0, float v1, float v2, float v3, float inv) {
    return hix2_pack_i8x4_from_f(v0, v1, v2, v3, inv);
}

__device__ __forceinline__ uint16_t hix2_v5_scale_to_f16(
    int32_t acc, float rs, float xs) {
    return hix2_kir::hi2_v5_scale_to_f16(acc, rs, xs);
}

__device__ __forceinline__ void hix2_fwht_rot_in_256_512(
    float (&a)[4], uint32_t wave, uint32_t lane, uint32_t rot_in, float* lds_fwht_flat) {
    hix2_kir::hi2_fwht_rot_in_256_512(a, wave, lane, rot_in, lds_fwht_flat);
}

__device__ __forceinline__ void hix2_fwht_rot_in_256_512(
    float (&a)[4], uint32_t wave, uint32_t lane, uint32_t rot_in, float (*lds_fwht)[128]) {
    hix2_kir::hi2_fwht_rot_in_256_512(a, wave, lane, rot_in, &lds_fwht[0][0]);
}

template <bool UseSlc>
__device__ __forceinline__ uint32_t hix2_load_u32_slc(G_CPTR(uint32_t) __restrict__ p) {
    return hix2_kir::hi2_load_u32_slc<UseSlc>(p);
}

__device__ __forceinline__ uint32_t hix2_load_u32_slc(
    G_CPTR(uint32_t) __restrict__ p, uint32_t use_slc) {
    return hix2_kir::hi2_load_u32_slc(p, use_slc);
}

__device__ __forceinline__ uint4 hix2_load_u4_slc(G_CPTR(uint4) __restrict__ p) {
    return hix2_kir::hi2_load_u4_slc(p);
}

__device__ __forceinline__ void hix2_v5_fwht_load_and_rot_tile(
    uint64_t x_va, G_CPTR(uint16_t) ics, uint32_t xrow, uint32_t t, uint32_t tiles,
    uint32_t wave, uint32_t lane, uint32_t k_cols, uint32_t rot_in, uint32_t sw_mode,
    uint32_t col_off, uint32_t seed, float gate_cap, float up_cap,
    float* lds_fwht_flat, float (&a)[4]) {
    hix2_kir::hi2_v5_fwht_load_and_rot_tile(
        x_va, ics, xrow, t, tiles, wave, lane, k_cols, rot_in, sw_mode,
        col_off, seed, gate_cap, up_cap, lds_fwht_flat, a);
}

template <bool CacheTiles = true>
__device__ __forceinline__ void hix2_v5_fwht_quant_row(
    uint64_t x_va, uint64_t inv_col_scale_va, uint64_t experts_desc_va,
    uint64_t router_ids_va, uint64_t out_i8_va, uint64_t out_sc_va,
    uint32_t pid, uint32_t x_src_div, uint32_t expert_mod, uint32_t k_cols,
    uint32_t rot_in, uint32_t sw_mode, uint32_t col_off, uint32_t seed,
    float gate_cap, float up_cap, float* lds_fwht_flat, float* s_am,
    float* lds_tiles = nullptr) {
    hix2_kir::hi2_v5_fwht_quant_row<CacheTiles>(
        x_va, inv_col_scale_va, experts_desc_va, router_ids_va, out_i8_va, out_sc_va,
        pid, x_src_div, expert_mod, k_cols, rot_in, sw_mode, col_off, seed,
        gate_cap, up_cap, lds_fwht_flat, s_am, lds_tiles);
}
