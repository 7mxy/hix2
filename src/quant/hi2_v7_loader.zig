// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the hix2 project
//! Reusable HI2 v7.0 (`HI2BLOB7`) container loader, VRAM uploader, and dispatch helpers
//! built on top of `src/quant/hi2_v7.zig` and `abi/common/hix2_hi2_v7_abi.h`.
//!
//! Entry naming convention (matching `.hi2v6blob`):
//!   - `<base>.hi2v7blob`          (required 64-byte-aligned `HI2BLOB7` container, `num_slices == 1`)
//!   - `<base>.hi2v7_scale_mult`   (optional `f32[rows]` QAD delta multiplier overlay)
//!   - `<base>.hi2v7_draft_scale`  (required `f16[rows, cols/128]` for `v7_draft_u2` cid 43)
//!   - `<base>.hi2v7_draft_zp`     (required `f16[rows, cols/128]` for `v7_draft_u2` cid 43)
//!   - `<base>.hi2v7_inv_col_scale` (optional `f16[cols]` SmoothQuant pre-scale before FWHT)

const std = @import("std");
const abi = @import("abi");
const util = @import("util");
const hal = @import("../hal/hal.zig");
const arena_mod = @import("../mem/arena.zig");
const hix2pack = @import("../loader/hix2pack.zig");
const st = @import("../loader/safetensors.zig");
pub const hi2_v7 = @import("hi2_v7.zig");

/// 48-byte launch argument struct matching `hix2_v6_unrot_out_128` in `hi2_v6.hip`
/// and `hi2_v6_metal.metal`.
pub const Hix2V6UnrotOut128Args = extern struct {
    in_va: u64,
    out_va: u64,
    row_scale_va: u64,
    m_tokens: u32,
    n_cols: u32,
    row_off: u32,
    seed: u32,
    is_f32: u32,
    out_stride: u32,
};

/// 96-byte launch argument struct matching `Hix2Qwen4Hi2V7MoeSortedArgs` in `hi2_v7.metal`.
pub const Hix2Qwen4Hi2V7MoeSortedArgs = extern struct {
    x_i8_va: u64 = 0,
    x_sc_va: u64 = 0,
    x_raw_va: u64 = 0,
    expert_tbl_va: u64 = 0,
    sorted_ids_va: u64 = 0,
    cta_info_va: u64 = 0,
    num_ctas_va: u64 = 0,
    out_va: u64 = 0,
    pairs: u32 = 0,
    x_src_div: u32 = 0,
    out_stride: u32 = 0,
    x_stride: u32 = 0,
    x_raw_stride: u32 = 0,
    expert_mod: u32 = 0,
    flags: u32 = 0,
    pad0: u32 = 0,
};

comptime {
    if (@sizeOf(Hix2V6UnrotOut128Args) != 48) {
        @compileError("Hix2V6UnrotOut128Args must be 48 bytes");
    }
    if (@sizeOf(Hix2Qwen4Hi2V7MoeSortedArgs) != 96) {
        @compileError("Hix2Qwen4Hi2V7MoeSortedArgs must be 96 bytes");
    }
    if (@sizeOf(abi.Hix2Hi2V7Desc) != 128) {
        @compileError("Hix2Hi2V7Desc must be 128 bytes");
    }
    if (@sizeOf(abi.Hix2Hi2V7DecodeI4Args) != 48) {
        @compileError("Hix2Hi2V7DecodeI4Args must be 48 bytes");
    }
    if (@sizeOf(abi.Hix2Hi2V7StripOutliersArgs) != 48) {
        @compileError("Hix2Hi2V7StripOutliersArgs must be 48 bytes");
    }
}

/// Returns true for codec IDs implemented directly in `hi2_v7.hsaco` / `hi2_v7.metallib`.
/// Covers the 4 new HI2 v7 codecs (`40..43`) plus the 9 v7 lattice/plain8 codecs used
/// by `qad-qwen4` and `Muse-Glimmer-1.5` (`u24_tri`: `{2,5,6,9,10}`, `u24_p3sum`: `{17,18,38}`, `plain8`: `{23}`).
pub fn isGpuDirectCodec(cid: u8) bool {
    return switch (cid) {
        2,
        5,
        6,
        9,
        10,
        17,
        18,
        abi.HIX2_HI2V7_CID_PLAIN8,
        38,
        hi2_v7.V7_W4NL_PERM_CODE_ID,
        hi2_v7.V7_MXFP_E2M1_K2_CODE_ID,
        hi2_v7.V7_MXFP_E2M1_K3_CODE_ID,
        hi2_v7.V7_DRAFT_U2_CODE_ID,
        => true,
        else => false,
    };
}

pub const Hi2V7Kernels = struct {
    decode_to_i8: hal.KernelDesc,
    gemv_w4nl_perm: hal.KernelDesc,
    gemv_mxfp_e2m1_k2: hal.KernelDesc,
    gemv_mxfp_e2m1_k3: hal.KernelDesc,
    gemv_draft_u2: hal.KernelDesc,
    gemv_v6_tri: hal.KernelDesc,
    gemv_v6_p3sum: hal.KernelDesc,
    gemv_plain8: hal.KernelDesc,
    gemv_plain8_m4_f32: ?hal.KernelDesc = null,
    gemv_plain8_m5_f32: ?hal.KernelDesc = null,
    gemv_plain8_m6_f32: ?hal.KernelDesc = null,
    gemv_plain8_m8_f32: ?hal.KernelDesc = null,
    gemv_plain8_m4_r2_f32: ?hal.KernelDesc = null,
    gemv_plain8_m5_r2_f32: ?hal.KernelDesc = null,
    gemv_plain8_m6_r2_f32: ?hal.KernelDesc = null,
    gemv_plain8_m8_r2_f32: ?hal.KernelDesc = null,
    gemv_plain8_swiglu_f32: ?hal.KernelDesc = null,
    gemm_w4nl_perm: hal.KernelDesc,
    gemm_mxfp_e2m1_k2: hal.KernelDesc,
    gemm_mxfp_e2m1_k3: hal.KernelDesc,
    gemm_v6_tri: hal.KernelDesc,
    gemm_v6_p3sum: hal.KernelDesc,
    gemm_plain8: hal.KernelDesc,
    gemm_plain8_nax_32x64: ?hal.KernelDesc = null,
    gemm_plain8_nax_64x64: ?hal.KernelDesc = null,
    gemv_dense_sk8: ?hal.KernelDesc = null,
    gemv_dense_sk16_soa_fma: ?hal.KernelDesc = null,
    gemv_dense_sk16_aos_exp_c5: ?hal.KernelDesc = null,
    gemv_dense_sk16_aos_exp_c6: ?hal.KernelDesc = null,
    gemv_dense_sk16_aos_exp_c9: ?hal.KernelDesc = null,
    gemv_dense_sk16_aos_exp_c17: ?hal.KernelDesc = null,
    gemv_dense_sk16_aos_exp_c38: ?hal.KernelDesc = null,
    gemv_dense_sk16_aos_c2: ?hal.KernelDesc = null,
    gemv_dense_sk16_aos_c5: ?hal.KernelDesc = null,
    gemv_dense_sk16_aos_c6: ?hal.KernelDesc = null,
    gemv_dense_sk16_aos_c9: ?hal.KernelDesc = null,
    gemv_dense_sk16_aos_c17: ?hal.KernelDesc = null,
    gemv_dense_sk16_aos_c18: ?hal.KernelDesc = null,
    gemv_dense_sk16_aos_c38: ?hal.KernelDesc = null,
    gemm_dense_nax_64x64_bk128: ?hal.KernelDesc = null,
    gemm_dense_nax_64x64_bk64_exp: ?hal.KernelDesc = null,
    apply_epilogue: hal.KernelDesc,
    fwht_quant_i8: hal.KernelDesc,
    fwht_quant_i8_rot128_128: ?hal.KernelDesc = null,
    fwht_quant_i8_rot128_256: ?hal.KernelDesc = null,
    unrot_out_128: ?hal.KernelDesc = null,
    f32_to_f16: ?hal.KernelDesc = null,
    decode_to_i4_g32: ?hal.KernelDesc = null,
    strip_outliers: ?hal.KernelDesc = null,
    w4a4_pack_act: ?hal.KernelDesc = null,
    w4a4_gemm_64x128: ?hal.KernelDesc = null,
    gemv_plain8_sk4_m1: ?hal.KernelDesc = null,
    gemv_plain8_sk8_m1: ?hal.KernelDesc = null,
    gemv_plain8_sk4_m4: ?hal.KernelDesc = null,
    gemv_plain8_sk4_m8: ?hal.KernelDesc = null,
    gemv_plain8_u4_m1: ?hal.KernelDesc = null,
    gemm_plain8_sdot4_bm64_bn64: ?hal.KernelDesc = null,
    gemm_plain8_sdot4_bm64_bn128: ?hal.KernelDesc = null,
    gemm_p3tri_sdot4_bm64_bn64: ?hal.KernelDesc = null,
    gemm_p3tri_exp64_sdot4_bm64_bn64: ?hal.KernelDesc = null,
    gemm_p3tri_c5_sdot4_bm128_bn64: ?hal.KernelDesc = null,
    gemm_p3tri_c6_sdot4_bm128_bn64: ?hal.KernelDesc = null,
    gemm_p3tri_exp64_c6_sdot4_bm128_bn64: ?hal.KernelDesc = null,
    gemv_p3tri_sk4_m1: ?hal.KernelDesc = null,
    gemv_p3tri_sk8_m1: ?hal.KernelDesc = null,
    gemv_p3tri_sk4_m4: ?hal.KernelDesc = null,
    gemv_p3tri_sk4_m8: ?hal.KernelDesc = null,
    gemv_p3tri_exp64_sk4_m1: ?hal.KernelDesc = null,
    gemv_p3tri_exp64_sk8_m1: ?hal.KernelDesc = null,
    gemv_p3tri_exp64_sk4_m4: ?hal.KernelDesc = null,
    gemv_p3tri_exp64_sk4_m8: ?hal.KernelDesc = null,
    gemv_p3tri_c5_sk8_m1: ?hal.KernelDesc = null,
    gemv_p3tri_c6_sk4_m1: ?hal.KernelDesc = null,
    gemv_p3tri_c17_sk4_m1: ?hal.KernelDesc = null,
    gemv_p3tri_c18_sk4_m1: ?hal.KernelDesc = null,
    gemv_p3tri_exp64_c6_sk4_m1: ?hal.KernelDesc = null,
    gemv_p3tri_exp64_c17_sk4_m1: ?hal.KernelDesc = null,
    gemv_p3tri_exp64_c6_sk4_m4: ?hal.KernelDesc = null,
    gemv_p3tri_exp64_c17_sk4_m4: ?hal.KernelDesc = null,
    gemv_p3tri_c5_sk8_m1_rpt2: ?hal.KernelDesc = null,
    gemv_p3tri_c6_sk8_m1_rpt2: ?hal.KernelDesc = null,
    gemv_p3tri_c17_sk8_m1_rpt2: ?hal.KernelDesc = null,
    gemv_p3tri_c18_sk8_m1_rpt2: ?hal.KernelDesc = null,
    gemv_p3tri_exp64_c6_sk8_m1_rpt2: ?hal.KernelDesc = null,
    gemv_p3tri_exp64_c17_sk8_m1_rpt2: ?hal.KernelDesc = null,
    gemv_p3tri_c5_sk16_m1_rpt2: ?hal.KernelDesc = null,
    gemv_p3tri_c6_sk16_m1_rpt2: ?hal.KernelDesc = null,
    gemv_p3tri_c17_sk16_m1_rpt2: ?hal.KernelDesc = null,
    gemv_p3tri_c18_sk16_m1_rpt2: ?hal.KernelDesc = null,
    gemv_p3tri_exp64_c6_sk16_m1_rpt2: ?hal.KernelDesc = null,
    gemv_p3tri_exp64_c17_sk16_m1_rpt2: ?hal.KernelDesc = null,
    gemv_plain8_dual_sk8_m1: ?hal.KernelDesc = null,
    gemm_w4nl_perm_wmma: ?hal.KernelDesc = null,
    gemm_mxfp_e2m1_k2_wmma: ?hal.KernelDesc = null,
    gemm_mxfp_e2m1_k3_wmma: ?hal.KernelDesc = null,
    gemm_v6_tri_wmma: ?hal.KernelDesc = null,
    gemm_v6_p3sum_wmma: ?hal.KernelDesc = null,
    gemm_plain8_wmma: ?hal.KernelDesc = null,
    gemm_plain8_wmma_128x128: ?hal.KernelDesc = null,
    gemv_plain8_wmma_m16_sk4: ?hal.KernelDesc = null,
    gemv_plain8_wmma_m16_sk8: ?hal.KernelDesc = null,
    moe_fwht_i8: ?hal.KernelDesc = null,
    moe_gemv_pair: ?hal.KernelDesc = null,
    moe_gemv_pair_sk4: ?hal.KernelDesc = null,
    moe_gemv_pair_sk4_p3tri: ?hal.KernelDesc = null,
    moe_gemv_pair_unrot128: ?hal.KernelDesc = null,
    moe_gemv_pair_unrot128_p3tri: ?hal.KernelDesc = null,
    moe_gemv_pair_fwht_unrot128: ?hal.KernelDesc = null,
    moe_gemv_pair_f32: ?hal.KernelDesc = null,
    moe_gemm_sorted_sdot4_bm32: ?hal.KernelDesc = null,
    moe_gemm_sorted_sdot4_bm32_unrot128: ?hal.KernelDesc = null,
    moe_gemm_sorted_sdot4_bm32_p3tri: ?hal.KernelDesc = null,
    moe_gemm_sorted_sdot4_bm32_unrot128_p3tri: ?hal.KernelDesc = null,
    moe_gemm_sorted_sdot4_bm64_p3tri: ?hal.KernelDesc = null,
    moe_gemm_sorted_sdot4_bm64_unrot128_p3tri: ?hal.KernelDesc = null,
    moe_gemm_sorted_wmma_bm32: ?hal.KernelDesc = null,
    moe_gemm_sorted_wmma_bm64: ?hal.KernelDesc = null,
    moe_gemm_sorted_wmma_bm32_unrot128: ?hal.KernelDesc = null,
    moe_gemm_sorted_wmma_bm64_unrot128: ?hal.KernelDesc = null,
    moe_gemm_sorted_wmma_bm128: ?hal.KernelDesc = null,
    moe_gemm_sorted_wmma_bm128_unrot128: ?hal.KernelDesc = null,
    moe_gemm_nax_w13: ?hal.KernelDesc = null,
    moe_gemm_nax_w2_unrot128: ?hal.KernelDesc = null,
    moe_gemm_nax_w13_bm64: ?hal.KernelDesc = null,
    moe_gemm_nax_w13_bm64_bn128: ?hal.KernelDesc = null,
    moe_gemm_nax_w2_unrot128_bm64: ?hal.KernelDesc = null,
    dev_idx: u32 = 0,
    is_metal: bool,
    is_rdna3: bool = false,

    pub fn load(
        allocator: std.mem.Allocator,
        io: std.Io,
        device: hal.DeviceHAL,
        hsaco_dir: []const u8,
    ) !Hi2V7Kernels {
        return loadOnDevice(allocator, io, device, 0, hsaco_dir);
    }

    pub fn loadOnDevice(
        allocator: std.mem.Allocator,
        io: std.Io,
        device: hal.DeviceHAL,
        dev_idx: u32,
        hsaco_dir: []const u8,
    ) !Hi2V7Kernels {
        const gfx_target = device.gfxTarget(dev_idx);
        const is_metal = (gfx_target == hal.METAL_GFX_TARGET);
        const is_rdna3 = (!is_metal and hal.isRdna3PlusGfxTarget(gfx_target));
        const v7_mod = try device.loadHsacoFile(allocator, io, dev_idx, hsaco_dir, "hi2_v7.hsaco");
        const fwht_quant_i8, const fwht_quant_i8_rot128_128, const fwht_quant_i8_rot128_256, const unrot_out_128 = if (is_metal) blk: {
            const v6_mod = try device.loadHsacoFile(allocator, io, dev_idx, hsaco_dir, "hi2_v6.hsaco");
            const fq = try device.getKernel(v6_mod, "hix2_v5_fwht_quant_i8");
            const un = device.getKernel(v6_mod, "hix2_v6_unrot_out_128") catch null;
            break :blk .{ fq, null, null, un };
        } else blk: {
            const v5_mod = try device.loadHsacoFile(allocator, io, dev_idx, hsaco_dir, "hi2_v5.hsaco");
            const fq = try device.getKernel(v5_mod, "hix2_v5_fwht_quant_i8");
            const fq128 = device.getKernel(v5_mod, "hix2_v5_fwht_quant_i8_rot128_128") catch null;
            const fq256 = device.getKernel(v5_mod, "hix2_v5_fwht_quant_i8_rot128_256") catch null;
            const v6_mod = device.loadHsacoFile(allocator, io, dev_idx, hsaco_dir, "hi2_v6.hsaco") catch null;
            const un = if (v6_mod) |m| device.getKernel(m, "hix2_v6_unrot_out_128") catch null else null;
            break :blk .{ fq, fq128, fq256, un };
        };
        const cvt_mod = device.loadHsacoFile(allocator, io, dev_idx, hsaco_dir, "dsv41_engram_mtp.hsaco") catch null;
        const f32_to_f16 = if (cvt_mod) |m| device.getKernel(m, "hix2_ds41_safe_scale_f32_to_f16") catch null else null;
        const decode_to_i4_g32 = if (!is_metal) device.getKernel(v7_mod, "hix2_hi2_v7_decode_to_i4_g32") catch null else null;
        const strip_outliers = device.getKernel(v7_mod, "hix2_v7_strip_outliers") catch null;
        const w4_mod = if (!is_metal) device.loadHsacoFile(allocator, io, dev_idx, hsaco_dir, "w4a4_prefill.hsaco") catch null else null;
        const w4a4_pack_act = if (w4_mod) |m| device.getKernel(m, "hix2_w4a4_pack_act_i8_to_i4") catch null else null;
        const w4a4_gemm_64x128 = if (w4_mod) |m| device.getKernel(m, "hix2_w4a4_gemm_64x128") catch null else null;
        const gemv_plain8_sk4_m1 = if (!is_metal) device.getKernel(v7_mod, "hix2_v7_gemv_plain8_sk4_m1") catch null else null;
        const gemv_plain8_sk8_m1 = if (!is_metal) device.getKernel(v7_mod, "hix2_v7_gemv_plain8_sk8_m1") catch null else null;
        const gemv_plain8_sk4_m4 = if (!is_metal) device.getKernel(v7_mod, "hix2_v7_gemv_plain8_sk4_m4") catch null else null;
        const gemv_plain8_sk4_m8 = if (!is_metal) device.getKernel(v7_mod, "hix2_v7_gemv_plain8_sk4_m8") catch null else null;
        const gemv_plain8_u4_m1 = if (!is_metal) device.getKernel(v7_mod, "hix2_v7_gemv_plain8_u4_m1") catch null else null;
        const gemm_plain8_sdot4_bm64_bn64 = if (!is_metal) device.getKernel(v7_mod, "hix2_v7_gemm_plain8_sdot4_bm64_bn64") catch null else null;
        const gemm_plain8_sdot4_bm64_bn128 = if (!is_metal) device.getKernel(v7_mod, "hix2_v7_gemm_plain8_sdot4_bm64_bn128") catch null else null;
        const gemm_p3tri_sdot4_bm64_bn64 = if (!is_metal) device.getKernel(v7_mod, "hix2_v7_gemm_p3tri_sdot4_bm64_bn64") catch null else null;
        const gemm_p3tri_exp64_sdot4_bm64_bn64 = if (!is_metal) device.getKernel(v7_mod, "hix2_v7_gemm_p3tri_exp64_sdot4_bm64_bn64") catch null else null;
        const gemm_p3tri_c5_sdot4_bm128_bn64 = if (!is_metal) device.getKernel(v7_mod, "hix2_v7_gemm_p3tri_c5_sdot4_bm128_bn64") catch null else null;
        const gemm_p3tri_c6_sdot4_bm128_bn64 = if (!is_metal) device.getKernel(v7_mod, "hix2_v7_gemm_p3tri_c6_sdot4_bm128_bn64") catch null else null;
        const gemm_p3tri_exp64_c6_sdot4_bm128_bn64 = if (!is_metal) device.getKernel(v7_mod, "hix2_v7_gemm_p3tri_exp64_c6_sdot4_bm128_bn64") catch null else null;
        const gemv_p3tri_sk4_m1 = if (!is_metal) device.getKernel(v7_mod, "hix2_v7_gemv_p3tri_sk4_m1") catch null else null;
        const gemv_p3tri_sk8_m1 = if (!is_metal) device.getKernel(v7_mod, "hix2_v7_gemv_p3tri_sk8_m1") catch null else null;
        const gemv_p3tri_sk4_m4 = if (!is_metal) device.getKernel(v7_mod, "hix2_v7_gemv_p3tri_sk4_m4") catch null else null;
        const gemv_p3tri_sk4_m8 = if (!is_metal) device.getKernel(v7_mod, "hix2_v7_gemv_p3tri_sk4_m8") catch null else null;
        const gemv_p3tri_exp64_sk4_m1 = if (!is_metal) device.getKernel(v7_mod, "hix2_v7_gemv_p3tri_exp64_sk4_m1") catch null else null;
        const gemv_p3tri_exp64_sk8_m1 = if (!is_metal) device.getKernel(v7_mod, "hix2_v7_gemv_p3tri_exp64_sk8_m1") catch null else null;
        const gemv_p3tri_exp64_sk4_m4 = if (!is_metal) device.getKernel(v7_mod, "hix2_v7_gemv_p3tri_exp64_sk4_m4") catch null else null;
        const gemv_p3tri_exp64_sk4_m8 = if (!is_metal) device.getKernel(v7_mod, "hix2_v7_gemv_p3tri_exp64_sk4_m8") catch null else null;
        const gemv_p3tri_c5_sk8_m1 = if (!is_metal) device.getKernel(v7_mod, "hix2_v7_gemv_p3tri_c5_sk8_m1") catch null else null;
        const gemv_p3tri_c6_sk4_m1 = if (!is_metal) device.getKernel(v7_mod, "hix2_v7_gemv_p3tri_c6_sk4_m1") catch null else null;
        const gemv_p3tri_c17_sk4_m1 = if (!is_metal) device.getKernel(v7_mod, "hix2_v7_gemv_p3tri_c17_sk4_m1") catch null else null;
        const gemv_p3tri_c18_sk4_m1 = if (!is_metal) device.getKernel(v7_mod, "hix2_v7_gemv_p3tri_c18_sk4_m1") catch null else null;
        const gemv_p3tri_exp64_c6_sk4_m1 = if (!is_metal) device.getKernel(v7_mod, "hix2_v7_gemv_p3tri_exp64_c6_sk4_m1") catch null else null;
        const gemv_p3tri_exp64_c17_sk4_m1 = if (!is_metal) device.getKernel(v7_mod, "hix2_v7_gemv_p3tri_exp64_c17_sk4_m1") catch null else null;
        const gemv_p3tri_exp64_c6_sk4_m4 = if (!is_metal) device.getKernel(v7_mod, "hix2_v7_gemv_p3tri_exp64_c6_sk4_m4") catch null else null;
        const gemv_p3tri_exp64_c17_sk4_m4 = if (!is_metal) device.getKernel(v7_mod, "hix2_v7_gemv_p3tri_exp64_c17_sk4_m4") catch null else null;
        const gemv_p3tri_c5_sk8_m1_rpt2 = if (!is_metal) device.getKernel(v7_mod, "hix2_v7_gemv_p3tri_c5_sk8_m1_rpt2") catch null else null;
        const gemv_p3tri_c6_sk8_m1_rpt2 = if (!is_metal) device.getKernel(v7_mod, "hix2_v7_gemv_p3tri_c6_sk8_m1_rpt2") catch null else null;
        const gemv_p3tri_c17_sk8_m1_rpt2 = if (!is_metal) device.getKernel(v7_mod, "hix2_v7_gemv_p3tri_c17_sk8_m1_rpt2") catch null else null;
        const gemv_p3tri_c18_sk8_m1_rpt2 = if (!is_metal) device.getKernel(v7_mod, "hix2_v7_gemv_p3tri_c18_sk8_m1_rpt2") catch null else null;
        const gemv_p3tri_exp64_c6_sk8_m1_rpt2 = if (!is_metal) device.getKernel(v7_mod, "hix2_v7_gemv_p3tri_exp64_c6_sk8_m1_rpt2") catch null else null;
        const gemv_p3tri_exp64_c17_sk8_m1_rpt2 = if (!is_metal) device.getKernel(v7_mod, "hix2_v7_gemv_p3tri_exp64_c17_sk8_m1_rpt2") catch null else null;
        const gemv_p3tri_c5_sk16_m1_rpt2 = if (!is_metal) device.getKernel(v7_mod, "hix2_v7_gemv_p3tri_c5_sk16_m1_rpt2") catch null else null;
        const gemv_p3tri_c6_sk16_m1_rpt2 = if (!is_metal) device.getKernel(v7_mod, "hix2_v7_gemv_p3tri_c6_sk16_m1_rpt2") catch null else null;
        const gemv_p3tri_c17_sk16_m1_rpt2 = if (!is_metal) device.getKernel(v7_mod, "hix2_v7_gemv_p3tri_c17_sk16_m1_rpt2") catch null else null;
        const gemv_p3tri_c18_sk16_m1_rpt2 = if (!is_metal) device.getKernel(v7_mod, "hix2_v7_gemv_p3tri_c18_sk16_m1_rpt2") catch null else null;
        const gemv_p3tri_exp64_c6_sk16_m1_rpt2 = if (!is_metal) device.getKernel(v7_mod, "hix2_v7_gemv_p3tri_exp64_c6_sk16_m1_rpt2") catch null else null;
        const gemv_p3tri_exp64_c17_sk16_m1_rpt2 = if (!is_metal) device.getKernel(v7_mod, "hix2_v7_gemv_p3tri_exp64_c17_sk16_m1_rpt2") catch null else null;
        const gemv_plain8_dual_sk8_m1 = if (!is_metal) device.getKernel(v7_mod, "hix2_v7_gemv_plain8_dual_sk8_m1") catch null else null;
        const moe_fwht_i8 = device.getKernel(v7_mod, "hix2_qwen4_hi2v7_moe_fwht_i8") catch null;
        const moe_gemv_pair = device.getKernel(v7_mod, "hix2_qwen4_hi2v7_moe_gemv_pair") catch null;
        const moe_gemv_pair_sk4 = if (!is_metal) device.getKernel(v7_mod, "hix2_qwen4_hi2v7_moe_gemv_pair_sk4") catch null else null;
        const moe_gemv_pair_sk4_p3tri = if (!is_metal) device.getKernel(v7_mod, "hix2_qwen4_hi2v7_moe_gemv_pair_sk4_p3tri") catch null else null;
        const moe_gemv_pair_unrot128 = device.getKernel(v7_mod, "hix2_qwen4_hi2v7_moe_gemv_pair_unrot128") catch null;
        const moe_gemv_pair_unrot128_p3tri = if (!is_metal) device.getKernel(v7_mod, "hix2_qwen4_hi2v7_moe_gemv_pair_unrot128_p3tri") catch null else null;
        const moe_gemv_pair_fwht_unrot128 = if (is_metal) device.getKernel(v7_mod, "hix2_qwen4_hi2v7_moe_gemv_pair_fwht_unrot128") catch null else null;
        const moe_gemv_pair_f32 = if (is_metal) device.getKernel(v7_mod, "hix2_qwen4_hi2v7_moe_gemv_pair_f32") catch null else null;
        const gemv_plain8_m4_f32 = if (is_metal) device.getKernel(v7_mod, "hix2_v7_gemv_plain8_m4_f32") catch null else null;
        const gemv_plain8_m5_f32 = if (is_metal) device.getKernel(v7_mod, "hix2_v7_gemv_plain8_m5_f32") catch null else null;
        const gemv_plain8_m6_f32 = if (is_metal) device.getKernel(v7_mod, "hix2_v7_gemv_plain8_m6_f32") catch null else null;
        const gemv_plain8_m8_f32 = if (is_metal) device.getKernel(v7_mod, "hix2_v7_gemv_plain8_m8_f32") catch null else null;
        const gemv_plain8_m4_r2_f32 = if (is_metal) device.getKernel(v7_mod, "hix2_v7_gemv_plain8_m4_r2_f32") catch null else null;
        const gemv_plain8_m5_r2_f32 = if (is_metal) device.getKernel(v7_mod, "hix2_v7_gemv_plain8_m5_r2_f32") catch null else null;
        const gemv_plain8_m6_r2_f32 = if (is_metal) device.getKernel(v7_mod, "hix2_v7_gemv_plain8_m6_r2_f32") catch null else null;
        const gemv_plain8_m8_r2_f32 = if (is_metal) device.getKernel(v7_mod, "hix2_v7_gemv_plain8_m8_r2_f32") catch null else null;
        const gemv_plain8_swiglu_f32 = if (is_metal) device.getKernel(v7_mod, "hix2_v7_gemv_plain8_swiglu_f32") catch null else null;
        const moe_gemm_sorted_sdot4_bm32 = if (!is_metal) device.getKernel(v7_mod, "hix2_qwen4_hi2v7_moe_gemm_sorted_sdot4_bm32") catch null else null;
        const moe_gemm_sorted_sdot4_bm32_unrot128 = if (!is_metal) device.getKernel(v7_mod, "hix2_qwen4_hi2v7_moe_gemm_sorted_sdot4_bm32_unrot128") catch null else null;
        const moe_gemm_sorted_sdot4_bm32_p3tri = if (!is_metal) device.getKernel(v7_mod, "hix2_qwen4_hi2v7_moe_gemm_sorted_sdot4_bm32_p3tri") catch null else null;
        const moe_gemm_sorted_sdot4_bm32_unrot128_p3tri = if (!is_metal) device.getKernel(v7_mod, "hix2_qwen4_hi2v7_moe_gemm_sorted_sdot4_bm32_unrot128_p3tri") catch null else null;
        const moe_gemm_sorted_sdot4_bm64_p3tri = if (!is_metal) device.getKernel(v7_mod, "hix2_qwen4_hi2v7_moe_gemm_sorted_sdot4_bm64_p3tri") catch null else null;
        const moe_gemm_sorted_sdot4_bm64_unrot128_p3tri = if (!is_metal) device.getKernel(v7_mod, "hix2_qwen4_hi2v7_moe_gemm_sorted_sdot4_bm64_unrot128_p3tri") catch null else null;
        const gemm_w4nl_perm_wmma = if (is_rdna3) device.getKernel(v7_mod, "hix2_v7_gemm_w4nl_perm_wmma") catch null else null;
        const gemm_mxfp_e2m1_k2_wmma = if (is_rdna3) device.getKernel(v7_mod, "hix2_v7_gemm_mxfp_e2m1_k2_wmma") catch null else null;
        const gemm_mxfp_e2m1_k3_wmma = if (is_rdna3) device.getKernel(v7_mod, "hix2_v7_gemm_mxfp_e2m1_k3_wmma") catch null else null;
        const gemm_v6_tri_wmma = if (is_rdna3) device.getKernel(v7_mod, "hix2_v7_gemm_v6_tri_wmma") catch null else null;
        const gemm_v6_p3sum_wmma = if (is_rdna3) device.getKernel(v7_mod, "hix2_v7_gemm_v6_p3sum_wmma") catch null else null;
        const gemm_plain8_wmma = if (is_rdna3) device.getKernel(v7_mod, "hix2_v7_gemm_plain8_wmma") catch null else null;
        const gemm_plain8_wmma_128x128 = if (is_rdna3) device.getKernel(v7_mod, "hix2_v7_gemm_plain8_wmma_128x128") catch null else null;
        const gemv_plain8_wmma_m16_sk4 = if (is_rdna3) device.getKernel(v7_mod, "hix2_v7_gemv_plain8_wmma_m16_sk4") catch null else null;
        const gemv_plain8_wmma_m16_sk8 = if (is_rdna3) device.getKernel(v7_mod, "hix2_v7_gemv_plain8_wmma_m16_sk8") catch null else null;
        const moe_gemm_sorted_wmma_bm32 = if (is_rdna3) device.getKernel(v7_mod, "hix2_qwen4_hi2v7_moe_gemm_sorted_wmma_bm32") catch null else null;
        const moe_gemm_sorted_wmma_bm64 = if (is_rdna3) device.getKernel(v7_mod, "hix2_qwen4_hi2v7_moe_gemm_sorted_wmma_bm64") catch null else null;
        const moe_gemm_sorted_wmma_bm32_unrot128 = if (is_rdna3) device.getKernel(v7_mod, "hix2_qwen4_hi2v7_moe_gemm_sorted_wmma_bm32_unrot128") catch null else null;
        const moe_gemm_sorted_wmma_bm64_unrot128 = if (is_rdna3) device.getKernel(v7_mod, "hix2_qwen4_hi2v7_moe_gemm_sorted_wmma_bm64_unrot128") catch null else null;
        const moe_gemm_sorted_wmma_bm128 = if (is_rdna3) device.getKernel(v7_mod, "hix2_qwen4_hi2v7_moe_gemm_sorted_wmma_bm128") catch null else null;
        const moe_gemm_sorted_wmma_bm128_unrot128 = if (is_rdna3) device.getKernel(v7_mod, "hix2_qwen4_hi2v7_moe_gemm_sorted_wmma_bm128_unrot128") catch null else null;
        const moe_gemm_nax_w13 = if (is_metal) device.getKernel(v7_mod, "hix2_qwen4_hi2v7_moe_gemm_nax_w13") catch null else null;
        const moe_gemm_nax_w2_unrot128 = if (is_metal) device.getKernel(v7_mod, "hix2_qwen4_hi2v7_moe_gemm_nax_w2_unrot128") catch null else null;
        const moe_gemm_nax_w13_bm64 = if (is_metal) device.getKernel(v7_mod, "hix2_qwen4_hi2v7_moe_gemm_nax_w13_bm64") catch null else null;
        const moe_gemm_nax_w13_bm64_bn128 = if (is_metal) device.getKernel(v7_mod, "hix2_qwen4_hi2v7_moe_gemm_nax_w13_bm64_bn128") catch null else null;
        const moe_gemm_nax_w2_unrot128_bm64 = if (is_metal) device.getKernel(v7_mod, "hix2_qwen4_hi2v7_moe_gemm_nax_w2_unrot128_bm64") catch null else null;
        const gemm_plain8_nax_32x64 = if (is_metal) device.getKernel(v7_mod, "hix2_v7_gemm_plain8_nax_32x64") catch null else null;
        const gemm_plain8_nax_64x64 = if (is_metal) device.getKernel(v7_mod, "hix2_v7_gemm_plain8_nax_64x64") catch null else null;
        const gemv_dense_sk8 = if (is_metal) device.getKernel(v7_mod, "hix2_v7_gemv_dense_sk8") catch null else null;
        const gemv_dense_sk16_soa_fma = if (is_metal) device.getKernel(v7_mod, "hix2_v7_gemv_dense_sk16_soa_fma") catch null else null;
        const gemv_dense_sk16_aos_exp_c5 = if (is_metal) device.getKernel(v7_mod, "hix2_v7_gemv_dense_sk16_aos_exp_c5") catch null else null;
        const gemv_dense_sk16_aos_exp_c6 = if (is_metal) device.getKernel(v7_mod, "hix2_v7_gemv_dense_sk16_aos_exp_c6") catch null else null;
        const gemv_dense_sk16_aos_exp_c9 = if (is_metal) device.getKernel(v7_mod, "hix2_v7_gemv_dense_sk16_aos_exp_c9") catch null else null;
        const gemv_dense_sk16_aos_exp_c17 = if (is_metal) device.getKernel(v7_mod, "hix2_v7_gemv_dense_sk16_aos_exp_c17") catch null else null;
        const gemv_dense_sk16_aos_exp_c38 = if (is_metal) device.getKernel(v7_mod, "hix2_v7_gemv_dense_sk16_aos_exp_c38") catch null else null;
        const gemv_dense_sk16_aos_c2 = if (is_metal) device.getKernel(v7_mod, "hix2_v7_gemv_dense_sk16_aos_c2") catch null else null;
        const gemv_dense_sk16_aos_c5 = if (is_metal) device.getKernel(v7_mod, "hix2_v7_gemv_dense_sk16_aos_c5") catch null else null;
        const gemv_dense_sk16_aos_c6 = if (is_metal) device.getKernel(v7_mod, "hix2_v7_gemv_dense_sk16_aos_c6") catch null else null;
        const gemv_dense_sk16_aos_c9 = if (is_metal) device.getKernel(v7_mod, "hix2_v7_gemv_dense_sk16_aos_c9") catch null else null;
        const gemv_dense_sk16_aos_c17 = if (is_metal) device.getKernel(v7_mod, "hix2_v7_gemv_dense_sk16_aos_c17") catch null else null;
        const gemv_dense_sk16_aos_c18 = if (is_metal) device.getKernel(v7_mod, "hix2_v7_gemv_dense_sk16_aos_c18") catch null else null;
        const gemv_dense_sk16_aos_c38 = if (is_metal) device.getKernel(v7_mod, "hix2_v7_gemv_dense_sk16_aos_c38") catch null else null;
        const gemm_dense_nax_64x64_bk128 = if (is_metal) device.getKernel(v7_mod, "hix2_v7_gemm_dense_nax_64x64_bk128") catch null else null;
        const gemm_dense_nax_64x64_bk64_exp = if (is_metal) device.getKernel(v7_mod, "hix2_v7_gemm_dense_nax_64x64_bk64_exp") catch null else null;
        return .{
            .decode_to_i8 = try device.getKernel(v7_mod, "hix2_v7_decode_to_i8"),
            .gemv_w4nl_perm = try device.getKernel(v7_mod, "hix2_v7_gemv_w4nl_perm"),
            .gemv_mxfp_e2m1_k2 = try device.getKernel(v7_mod, "hix2_v7_gemv_mxfp_e2m1_k2"),
            .gemv_mxfp_e2m1_k3 = try device.getKernel(v7_mod, "hix2_v7_gemv_mxfp_e2m1_k3"),
            .gemv_draft_u2 = try device.getKernel(v7_mod, "hix2_v7_gemv_draft_u2"),
            .gemv_v6_tri = try device.getKernel(v7_mod, "hix2_v7_gemv_v6_tri"),
            .gemv_v6_p3sum = try device.getKernel(v7_mod, "hix2_v7_gemv_v6_p3sum"),
            .gemv_plain8 = try device.getKernel(v7_mod, "hix2_v7_gemv_plain8"),
            .gemv_plain8_m4_f32 = gemv_plain8_m4_f32,
            .gemv_plain8_m5_f32 = gemv_plain8_m5_f32,
            .gemv_plain8_m6_f32 = gemv_plain8_m6_f32,
            .gemv_plain8_m8_f32 = gemv_plain8_m8_f32,
            .gemv_plain8_m4_r2_f32 = gemv_plain8_m4_r2_f32,
            .gemv_plain8_m5_r2_f32 = gemv_plain8_m5_r2_f32,
            .gemv_plain8_m6_r2_f32 = gemv_plain8_m6_r2_f32,
            .gemv_plain8_m8_r2_f32 = gemv_plain8_m8_r2_f32,
            .gemv_plain8_swiglu_f32 = gemv_plain8_swiglu_f32,
            .gemm_w4nl_perm = try device.getKernel(v7_mod, "hix2_v7_gemm_w4nl_perm"),
            .gemm_mxfp_e2m1_k2 = try device.getKernel(v7_mod, "hix2_v7_gemm_mxfp_e2m1_k2"),
            .gemm_mxfp_e2m1_k3 = try device.getKernel(v7_mod, "hix2_v7_gemm_mxfp_e2m1_k3"),
            .gemm_v6_tri = try device.getKernel(v7_mod, "hix2_v7_gemm_v6_tri"),
            .gemm_v6_p3sum = try device.getKernel(v7_mod, "hix2_v7_gemm_v6_p3sum"),
            .gemm_plain8 = try device.getKernel(v7_mod, "hix2_v7_gemm_plain8"),
            .gemm_plain8_nax_32x64 = gemm_plain8_nax_32x64,
            .gemm_plain8_nax_64x64 = gemm_plain8_nax_64x64,
            .gemv_dense_sk8 = gemv_dense_sk8,
            .gemv_dense_sk16_soa_fma = gemv_dense_sk16_soa_fma,
            .gemv_dense_sk16_aos_exp_c5 = gemv_dense_sk16_aos_exp_c5,
            .gemv_dense_sk16_aos_exp_c6 = gemv_dense_sk16_aos_exp_c6,
            .gemv_dense_sk16_aos_exp_c9 = gemv_dense_sk16_aos_exp_c9,
            .gemv_dense_sk16_aos_exp_c17 = gemv_dense_sk16_aos_exp_c17,
            .gemv_dense_sk16_aos_exp_c38 = gemv_dense_sk16_aos_exp_c38,
            .gemv_dense_sk16_aos_c2 = gemv_dense_sk16_aos_c2,
            .gemv_dense_sk16_aos_c5 = gemv_dense_sk16_aos_c5,
            .gemv_dense_sk16_aos_c6 = gemv_dense_sk16_aos_c6,
            .gemv_dense_sk16_aos_c9 = gemv_dense_sk16_aos_c9,
            .gemv_dense_sk16_aos_c17 = gemv_dense_sk16_aos_c17,
            .gemv_dense_sk16_aos_c18 = gemv_dense_sk16_aos_c18,
            .gemv_dense_sk16_aos_c38 = gemv_dense_sk16_aos_c38,
            .gemm_dense_nax_64x64_bk128 = gemm_dense_nax_64x64_bk128,
            .gemm_dense_nax_64x64_bk64_exp = gemm_dense_nax_64x64_bk64_exp,
            .apply_epilogue = try device.getKernel(v7_mod, "hix2_v7_apply_epilogue"),
            .fwht_quant_i8 = fwht_quant_i8,
            .fwht_quant_i8_rot128_128 = fwht_quant_i8_rot128_128,
            .fwht_quant_i8_rot128_256 = fwht_quant_i8_rot128_256,
            .unrot_out_128 = unrot_out_128,
            .f32_to_f16 = f32_to_f16,
            .decode_to_i4_g32 = decode_to_i4_g32,
            .strip_outliers = strip_outliers,
            .w4a4_pack_act = w4a4_pack_act,
            .w4a4_gemm_64x128 = w4a4_gemm_64x128,
            .gemv_plain8_sk4_m1 = gemv_plain8_sk4_m1,
            .gemv_plain8_sk8_m1 = gemv_plain8_sk8_m1,
            .gemv_plain8_sk4_m4 = gemv_plain8_sk4_m4,
            .gemv_plain8_sk4_m8 = gemv_plain8_sk4_m8,
            .gemv_plain8_u4_m1 = gemv_plain8_u4_m1,
            .gemm_plain8_sdot4_bm64_bn64 = gemm_plain8_sdot4_bm64_bn64,
            .gemm_plain8_sdot4_bm64_bn128 = gemm_plain8_sdot4_bm64_bn128,
            .gemm_p3tri_sdot4_bm64_bn64 = gemm_p3tri_sdot4_bm64_bn64,
            .gemm_p3tri_exp64_sdot4_bm64_bn64 = gemm_p3tri_exp64_sdot4_bm64_bn64,
            .gemm_p3tri_c5_sdot4_bm128_bn64 = gemm_p3tri_c5_sdot4_bm128_bn64,
            .gemm_p3tri_c6_sdot4_bm128_bn64 = gemm_p3tri_c6_sdot4_bm128_bn64,
            .gemm_p3tri_exp64_c6_sdot4_bm128_bn64 = gemm_p3tri_exp64_c6_sdot4_bm128_bn64,
            .gemv_p3tri_sk4_m1 = gemv_p3tri_sk4_m1,
            .gemv_p3tri_sk8_m1 = gemv_p3tri_sk8_m1,
            .gemv_p3tri_sk4_m4 = gemv_p3tri_sk4_m4,
            .gemv_p3tri_sk4_m8 = gemv_p3tri_sk4_m8,
            .gemv_p3tri_exp64_sk4_m1 = gemv_p3tri_exp64_sk4_m1,
            .gemv_p3tri_exp64_sk8_m1 = gemv_p3tri_exp64_sk8_m1,
            .gemv_p3tri_exp64_sk4_m4 = gemv_p3tri_exp64_sk4_m4,
            .gemv_p3tri_exp64_sk4_m8 = gemv_p3tri_exp64_sk4_m8,
            .gemv_p3tri_c5_sk8_m1 = gemv_p3tri_c5_sk8_m1,
            .gemv_p3tri_c6_sk4_m1 = gemv_p3tri_c6_sk4_m1,
            .gemv_p3tri_c17_sk4_m1 = gemv_p3tri_c17_sk4_m1,
            .gemv_p3tri_c18_sk4_m1 = gemv_p3tri_c18_sk4_m1,
            .gemv_p3tri_exp64_c6_sk4_m1 = gemv_p3tri_exp64_c6_sk4_m1,
            .gemv_p3tri_exp64_c17_sk4_m1 = gemv_p3tri_exp64_c17_sk4_m1,
            .gemv_p3tri_exp64_c6_sk4_m4 = gemv_p3tri_exp64_c6_sk4_m4,
            .gemv_p3tri_exp64_c17_sk4_m4 = gemv_p3tri_exp64_c17_sk4_m4,
            .gemv_p3tri_c5_sk8_m1_rpt2 = gemv_p3tri_c5_sk8_m1_rpt2,
            .gemv_p3tri_c6_sk8_m1_rpt2 = gemv_p3tri_c6_sk8_m1_rpt2,
            .gemv_p3tri_c17_sk8_m1_rpt2 = gemv_p3tri_c17_sk8_m1_rpt2,
            .gemv_p3tri_c18_sk8_m1_rpt2 = gemv_p3tri_c18_sk8_m1_rpt2,
            .gemv_p3tri_exp64_c6_sk8_m1_rpt2 = gemv_p3tri_exp64_c6_sk8_m1_rpt2,
            .gemv_p3tri_exp64_c17_sk8_m1_rpt2 = gemv_p3tri_exp64_c17_sk8_m1_rpt2,
            .gemv_p3tri_c5_sk16_m1_rpt2 = gemv_p3tri_c5_sk16_m1_rpt2,
            .gemv_p3tri_c6_sk16_m1_rpt2 = gemv_p3tri_c6_sk16_m1_rpt2,
            .gemv_p3tri_c17_sk16_m1_rpt2 = gemv_p3tri_c17_sk16_m1_rpt2,
            .gemv_p3tri_c18_sk16_m1_rpt2 = gemv_p3tri_c18_sk16_m1_rpt2,
            .gemv_p3tri_exp64_c6_sk16_m1_rpt2 = gemv_p3tri_exp64_c6_sk16_m1_rpt2,
            .gemv_p3tri_exp64_c17_sk16_m1_rpt2 = gemv_p3tri_exp64_c17_sk16_m1_rpt2,
            .gemv_plain8_dual_sk8_m1 = gemv_plain8_dual_sk8_m1,
            .moe_fwht_i8 = moe_fwht_i8,
            .moe_gemv_pair = moe_gemv_pair,
            .moe_gemv_pair_sk4 = moe_gemv_pair_sk4,
            .moe_gemv_pair_sk4_p3tri = moe_gemv_pair_sk4_p3tri,
            .moe_gemv_pair_unrot128 = moe_gemv_pair_unrot128,
            .moe_gemv_pair_unrot128_p3tri = moe_gemv_pair_unrot128_p3tri,
            .moe_gemv_pair_fwht_unrot128 = moe_gemv_pair_fwht_unrot128,
            .moe_gemv_pair_f32 = moe_gemv_pair_f32,
            .moe_gemm_sorted_sdot4_bm32 = moe_gemm_sorted_sdot4_bm32,
            .moe_gemm_sorted_sdot4_bm32_unrot128 = moe_gemm_sorted_sdot4_bm32_unrot128,
            .moe_gemm_sorted_sdot4_bm32_p3tri = moe_gemm_sorted_sdot4_bm32_p3tri,
            .moe_gemm_sorted_sdot4_bm32_unrot128_p3tri = moe_gemm_sorted_sdot4_bm32_unrot128_p3tri,
            .moe_gemm_sorted_sdot4_bm64_p3tri = moe_gemm_sorted_sdot4_bm64_p3tri,
            .moe_gemm_sorted_sdot4_bm64_unrot128_p3tri = moe_gemm_sorted_sdot4_bm64_unrot128_p3tri,
            .gemm_w4nl_perm_wmma = gemm_w4nl_perm_wmma,
            .gemm_mxfp_e2m1_k2_wmma = gemm_mxfp_e2m1_k2_wmma,
            .gemm_mxfp_e2m1_k3_wmma = gemm_mxfp_e2m1_k3_wmma,
            .gemm_v6_tri_wmma = gemm_v6_tri_wmma,
            .gemm_v6_p3sum_wmma = gemm_v6_p3sum_wmma,
            .gemm_plain8_wmma = gemm_plain8_wmma,
            .gemm_plain8_wmma_128x128 = gemm_plain8_wmma_128x128,
            .gemv_plain8_wmma_m16_sk4 = gemv_plain8_wmma_m16_sk4,
            .gemv_plain8_wmma_m16_sk8 = gemv_plain8_wmma_m16_sk8,
            .moe_gemm_sorted_wmma_bm32 = moe_gemm_sorted_wmma_bm32,
            .moe_gemm_sorted_wmma_bm64 = moe_gemm_sorted_wmma_bm64,
            .moe_gemm_sorted_wmma_bm32_unrot128 = moe_gemm_sorted_wmma_bm32_unrot128,
            .moe_gemm_sorted_wmma_bm64_unrot128 = moe_gemm_sorted_wmma_bm64_unrot128,
            .moe_gemm_sorted_wmma_bm128 = moe_gemm_sorted_wmma_bm128,
            .moe_gemm_sorted_wmma_bm128_unrot128 = moe_gemm_sorted_wmma_bm128_unrot128,
            .moe_gemm_nax_w13 = moe_gemm_nax_w13,
            .moe_gemm_nax_w2_unrot128 = moe_gemm_nax_w2_unrot128,
            .moe_gemm_nax_w13_bm64 = moe_gemm_nax_w13_bm64,
            .moe_gemm_nax_w13_bm64_bn128 = moe_gemm_nax_w13_bm64_bn128,
            .moe_gemm_nax_w2_unrot128_bm64 = moe_gemm_nax_w2_unrot128_bm64,
            .dev_idx = dev_idx,
            .is_metal = is_metal,
            .is_rdna3 = is_rdna3,
        };
    }
};

pub fn loadOptionalKernels(
    allocator: std.mem.Allocator,
    io: std.Io,
    device: hal.DeviceHAL,
    hsaco_dir: []const u8,
) ?Hi2V7Kernels {
    return Hi2V7Kernels.load(allocator, io, device, hsaco_dir) catch null;
}

pub fn loadOptionalKernelsOnDevice(
    allocator: std.mem.Allocator,
    io: std.Io,
    device: hal.DeviceHAL,
    dev_idx: u32,
    hsaco_dir: []const u8,
) ?Hi2V7Kernels {
    return Hi2V7Kernels.loadOnDevice(allocator, io, device, dev_idx, hsaco_dir) catch null;
}

pub const Hi2V7Extra = struct {
    qad_scale_mult: ?[]const f32 = null,
    draft_scale: ?[]const u16 = null,
    draft_zp: ?[]const u16 = null,
    inv_col_scale: ?[]const u16 = null,
};

pub const Hi2V7Mat = struct {
    desc_va: u64,
    codes_va: u64,
    row_scale_va: u64,
    qad_scale_mult_va: u64 = 0,
    post_unrot_scale_va: u64 = 0,
    exp_u4_va: u64 = 0,
    out_idx_va: u64 = 0,
    out_w_va: u64 = 0,
    out_scale_va: u64 = 0,
    draft_scale_va: u64 = 0,
    draft_zp_va: u64 = 0,
    inv_col_scale_va: u64 = 0,
    w4nl_lut_words: [4]u32 = hi2_v7.packLut16Words(hi2_v7.DEFAULT_W4NL_LUT),
    rows: u32,
    cols: u32,
    n_words: u32,
    flags: u32,
    blk_k: u32,
    rot_in: u16,
    rot_out: u16,
    k_out: u16,
    uniform_cid: u8,
    col_seed: u32,
    row_seed: u32,
    col_off: u32 = 0,
    row_off: u32 = 0,
};

pub const BlobBuildSpec = struct {
    rows: u32,
    cols: u32,
    uniform_cid: u8,
    is_soa: bool = false,
    outer_svh: bool = false,
    rot_in: u16 = 128,
    rot_out: u16 = 1,
    blk_k: u32 = 0,
    col_seed: u32 = hi2_v7.SEED_COL,
    row_seed: u32 = hi2_v7.SEED_ROW_V6,
    codes: []const u32,
    row_scale: []const f32,
    exp_u4: []const u8 = &.{},
    out_idx: []const u16 = &.{},
    out_w: []const i8 = &.{},
    out_scale: []const u16 = &.{},
    cb3_words: ?[4]u32 = null,
    w4nl_lut: ?[16]i8 = null,
};

/// Serializes a single-slice `HI2BLOB7` container into a freshly allocated 64-byte-aligned buffer
/// and validates it through `hi2_v7.parseBlob`.
pub fn buildBlobBytes(allocator: std.mem.Allocator, spec: BlobBuildSpec) ![]align(64) u8 {
    const code_spec = try hi2_v7.codeSpecV7(spec.uniform_cid);
    const n_rt: usize = spec.rows / hi2_v7.TILE_H_V7;
    const n_kt: usize = spec.cols / hi2_v7.TILE_W_V7;
    const expected_words: usize = n_rt * n_kt * @as(usize, code_spec.n_words);
    if (spec.codes.len != expected_words) return error.LengthMismatch;
    if (spec.row_scale.len != spec.rows) return error.LengthMismatch;

    const k_out: u16 = std.math.cast(u16, spec.out_idx.len) orelse return error.InvalidOutlierStripWidth;
    if (k_out > 0) {
        const strip = hi2_v7.OutlierStrip{
            .k_out = k_out,
            .idx = spec.out_idx,
            .w = spec.out_w,
            .scale = spec.out_scale,
        };
        try strip.validate(spec.rows, spec.cols);
    } else if (spec.out_w.len != 0 or spec.out_scale.len != 0) {
        return error.InvalidOutlierStripShape;
    }

    const exp_u4_view = hi2_v7.MicroExpU4{ .blk_k = spec.blk_k, .packed_u4 = spec.exp_u4 };
    try exp_u4_view.validate(spec.rows, spec.cols, spec.rot_in);
    if (spec.w4nl_lut) |lut| try hi2_v7.validateW4nlLut(lut);

    var cursor: usize = @sizeOf(hi2_v7.Hi2V7BlobHeader);
    var flags: u32 = if (spec.is_soa) hi2_v7.BLOB_FLAG_SOA else 0;
    if (spec.outer_svh) flags |= hi2_v7.BLOB_FLAG_OUTER_SVH;

    const codes_off = cursor;
    cursor = std.mem.alignForward(usize, cursor + spec.codes.len * @sizeOf(u32), 64);

    const rs_off = cursor;
    cursor = std.mem.alignForward(usize, cursor + spec.row_scale.len * @sizeOf(f32), 64);

    var exp_off: usize = 0;
    if (spec.blk_k > 0) {
        flags |= hi2_v7.BLOB_FLAG_HAS_MICRO_EXP_U4;
        exp_off = cursor;
        cursor = std.mem.alignForward(usize, cursor + spec.exp_u4.len, 64);
    }

    var out_idx_off: usize = 0;
    var out_w_off: usize = 0;
    var out_sc_off: usize = 0;
    if (k_out > 0) {
        flags |= hi2_v7.BLOB_FLAG_HAS_OUTLIER_STRIP;
        out_idx_off = cursor;
        cursor = std.mem.alignForward(usize, cursor + spec.out_idx.len * @sizeOf(u16), 64);
        out_w_off = cursor;
        cursor = std.mem.alignForward(usize, cursor + spec.out_w.len * @sizeOf(i8), 64);
        out_sc_off = cursor;
        cursor = std.mem.alignForward(usize, cursor + spec.out_scale.len * @sizeOf(u16), 64);
    }

    var cb3_off: usize = 0;
    if (spec.cb3_words != null) {
        flags |= hi2_v7.BLOB_FLAG_HAS_CB3;
        cb3_off = cursor;
        cursor = std.mem.alignForward(usize, cursor + 4 * @sizeOf(u32), 64);
    }

    var lut_off: usize = 0;
    if (spec.w4nl_lut != null) {
        flags |= hi2_v7.BLOB_FLAG_HAS_W4NL_LUT;
        lut_off = cursor;
        cursor = std.mem.alignForward(usize, cursor + 16 * @sizeOf(i8), 64);
    }

    const buf = try allocator.alignedAlloc(u8, .fromByteUnits(64), cursor);
    errdefer allocator.free(buf);
    @memset(buf, 0);

    const hdr = hi2_v7.Hi2V7BlobHeader{
        .num_slices = 1,
        .r_slice = spec.rows,
        .k_pad = spec.cols,
        .n_words = code_spec.n_words,
        .flags = flags,
        .uniform_cid = spec.uniform_cid,
        .tile_order = @intFromEnum(hi2_v7.TileOrder.input_major),
        .k_out = k_out,
        .rot_in = spec.rot_in,
        .rot_out = spec.rot_out,
        .blk_k = spec.blk_k,
        .col_seed = spec.col_seed,
        .row_seed = spec.row_seed,
        .codes_off = codes_off,
        .row_scale_off = rs_off,
        .exp_u4_off = exp_off,
        .out_idx_off = out_idx_off,
        .out_w_off = out_w_off,
        .out_scale_off = out_sc_off,
        .cb3_words_off = cb3_off,
        .w4nl_lut_off = lut_off,
        .total_words = expected_words,
    };
    @memcpy(buf[0..@sizeOf(hi2_v7.Hi2V7BlobHeader)], std.mem.asBytes(&hdr));
    @memcpy(buf[codes_off..][0 .. spec.codes.len * @sizeOf(u32)], std.mem.sliceAsBytes(spec.codes));
    @memcpy(buf[rs_off..][0 .. spec.row_scale.len * @sizeOf(f32)], std.mem.sliceAsBytes(spec.row_scale));
    if (spec.blk_k > 0) {
        @memcpy(buf[exp_off..][0..spec.exp_u4.len], spec.exp_u4);
    }
    if (k_out > 0) {
        @memcpy(buf[out_idx_off..][0 .. spec.out_idx.len * @sizeOf(u16)], std.mem.sliceAsBytes(spec.out_idx));
        @memcpy(buf[out_w_off..][0 .. spec.out_w.len * @sizeOf(i8)], std.mem.sliceAsBytes(spec.out_w));
        @memcpy(buf[out_sc_off..][0 .. spec.out_scale.len * @sizeOf(u16)], std.mem.sliceAsBytes(spec.out_scale));
    }
    if (spec.cb3_words) |cb3| {
        @memcpy(buf[cb3_off..][0 .. 4 * @sizeOf(u32)], std.mem.sliceAsBytes(&cb3));
    }
    if (spec.w4nl_lut) |lut| {
        @memcpy(buf[lut_off..][0..16], std.mem.sliceAsBytes(&lut));
    }

    _ = try hi2_v7.parseBlob(buf);
    return buf;
}

fn validateFiniteF32(vals: []const f32) !void {
    for (vals) |v| {
        if (!std.math.isFinite(v)) return error.NonFiniteHi2V7Scale;
    }
}

fn validateFiniteF16Bits(vals: []const u16) !void {
    for (vals) |bits| {
        const h: f16 = @bitCast(bits);
        if (!std.math.isFinite(h)) return error.NonFiniteHi2V7Scale;
    }
}

fn validateRotOut(rot_out: u16, rows: u32, k_out: u16, outer_svh: bool, uniform_cid: u8) !void {
    if (rot_out == 1) return;
    if (rot_out == 128 and (rows % 128) == 0 and k_out == 0) {
        if (outer_svh and uniform_cid == hi2_v7.V7_DRAFT_U2_CODE_ID) return error.UnsupportedHi2V7Rotation;
        return;
    }
    return error.UnsupportedHi2V7Rotation;
}

/// Parses, validates, and uploads a single-slice `HI2BLOB7` buffer plus optional sibling overlays
/// into `arena`, returning a ready-to-launch `Hi2V7Mat` with a 128-byte `Hix2Hi2V7Desc`.
pub fn uploadHi2V7Blob(
    device: hal.DeviceHAL,
    arena: *arena_mod.VramArena,
    blob_bytes: []const u8,
    extra: Hi2V7Extra,
    expect_rows: usize,
    expect_cols: usize,
) !Hi2V7Mat {
    return uploadHi2V7BlobEx(device, arena, blob_bytes, extra, expect_rows, expect_cols, false);
}

pub fn uploadHi2V7BlobEx(
    device: hal.DeviceHAL,
    arena: *arena_mod.VramArena,
    blob_bytes: []const u8,
    extra: Hi2V7Extra,
    expect_rows: usize,
    expect_cols: usize,
    allow_dup_zero_w: bool,
) !Hi2V7Mat {
    const view = try hi2_v7.parseBlobEx(blob_bytes, allow_dup_zero_w);
    if (view.hdr.num_slices != 1) return error.UnsupportedHi2V7Slices;
    const rows = view.hdr.r_slice;
    const cols = view.hdr.k_pad;
    if (rows != expect_rows or cols != expect_cols) return error.UnexpectedShape;
    const outer_svh = (view.hdr.flags & abi.HIX2_HI2V7_FLAG_OUTER_SVH) != 0;
    try validateRotOut(view.hdr.rot_out, rows, view.hdr.k_out, outer_svh, view.hdr.uniform_cid);
    try validateFiniteF32(view.row_scale);

    if (extra.qad_scale_mult) |qm| {
        if (qm.len != rows) return error.UnexpectedShape;
        try validateFiniteF32(qm);
    }
    if (extra.inv_col_scale) |ics| {
        if (ics.len != cols) return error.UnexpectedShape;
        try validateFiniteF16Bits(ics);
    }

    if (view.hdr.uniform_cid == hi2_v7.V7_DRAFT_U2_CODE_ID) {
        if ((cols % hi2_v7.DRAFT_U2_GROUP_SIZE) != 0) return error.InvalidDraftU2Params;
        const ds = extra.draft_scale orelse return error.MissingDraftU2Params;
        const dz = extra.draft_zp orelse return error.MissingDraftU2Params;
        const n_grp: usize = cols / hi2_v7.DRAFT_U2_GROUP_SIZE;
        const want_len: usize = @as(usize, rows) * n_grp;
        if (ds.len != want_len or dz.len != want_len) return error.InvalidDraftU2Params;
        for (ds, dz) |s_bits, z_bits| {
            const p = hi2_v7.DraftU2GroupParams{ .scale = s_bits, .zp = z_bits };
            try p.validate();
        }
    } else if (extra.draft_scale != null or extra.draft_zp != null) {
        return error.UnexpectedDraftU2Params;
    }

    const codes_va = (try arena.allocUpload(device, std.mem.sliceAsBytes(view.codes), 256)).va;
    const row_scale_va = (try arena.allocUpload(device, std.mem.sliceAsBytes(view.row_scale), 256)).va;
    const qad_scale_mult_va: u64 = if (extra.qad_scale_mult) |qm|
        (try arena.allocUpload(device, std.mem.sliceAsBytes(qm), 256)).va
    else
        0;
    const exp_u4_va: u64 = if (view.exp_u4.len > 0)
        (try arena.allocUpload(device, view.exp_u4, 256)).va
    else
        0;
    const out_idx_va: u64 = if (view.out_idx.len > 0)
        (try arena.allocUpload(device, std.mem.sliceAsBytes(view.out_idx), 256)).va
    else
        0;
    const out_w_va: u64 = if (view.out_w.len > 0)
        (try arena.allocUpload(device, std.mem.sliceAsBytes(view.out_w), 256)).va
    else
        0;
    const out_scale_va: u64 = if (view.out_scale.len > 0)
        (try arena.allocUpload(device, std.mem.sliceAsBytes(view.out_scale), 256)).va
    else
        0;
    const draft_scale_va: u64 = if (extra.draft_scale) |ds|
        (try arena.allocUpload(device, std.mem.sliceAsBytes(ds), 256)).va
    else
        0;
    const draft_zp_va: u64 = if (extra.draft_zp) |dz|
        (try arena.allocUpload(device, std.mem.sliceAsBytes(dz), 256)).va
    else
        0;
    const inv_col_scale_va: u64 = if (extra.inv_col_scale) |ics|
        (try arena.allocUpload(device, std.mem.sliceAsBytes(ics), 256)).va
    else
        0;

    var flags: u32 = view.hdr.flags;
    if (qad_scale_mult_va != 0) {
        flags |= abi.HIX2_HI2V7_FLAG_HAS_QAD_SCALE_MULT;
    } else {
        flags &= ~abi.HIX2_HI2V7_FLAG_HAS_QAD_SCALE_MULT;
    }

    // Under `OUTER_SVH` + `rot_out == 128`, `row_scale` (and `qad_scale_mult`) must be applied
    // after inverse FWHT unrotation, so zero them in the matmul descriptor and forward the
    // combined post-unrotation scale buffer to `hix2_v6_unrot_out_128`.
    const outer_svh_post_unrot = (view.hdr.rot_out == 128 and outer_svh);
    var post_unrot_scale_va: u64 = 0;
    var desc_row_scale_va: u64 = row_scale_va;
    var desc_qad_scale_mult_va: u64 = qad_scale_mult_va;
    var desc_flags: u32 = flags;
    if (outer_svh_post_unrot) {
        desc_row_scale_va = 0;
        desc_qad_scale_mult_va = 0;
        desc_flags &= ~abi.HIX2_HI2V7_FLAG_HAS_QAD_SCALE_MULT;
        if (extra.qad_scale_mult) |qm| {
            const post_sl = try arena.alloc(@as(usize, rows) * @sizeOf(f32), 256);
            var chunk: [256]f32 = undefined;
            var r0: usize = 0;
            while (r0 < rows) : (r0 += chunk.len) {
                const n = @min(chunk.len, rows - r0);
                for (0..n) |i| {
                    const v = view.row_scale[r0 + i] * qm[r0 + i];
                    if (!std.math.isFinite(v)) return error.NonFiniteHi2V7Scale;
                    chunk[i] = v;
                }
                try device.copyH2D(arena.buf, post_sl.offset + r0 * @sizeOf(f32), std.mem.sliceAsBytes(chunk[0..n]));
            }
            post_unrot_scale_va = post_sl.va;
        } else {
            post_unrot_scale_va = row_scale_va;
        }
    }

    const lut_words = hi2_v7.packLut16Words(view.w4nl_lut orelse hi2_v7.DEFAULT_W4NL_LUT);
    const desc = abi.Hix2Hi2V7Desc{
        .codes_va = codes_va,
        .row_scale_va = desc_row_scale_va,
        .qad_scale_mult_va = desc_qad_scale_mult_va,
        .exp_u4_va = exp_u4_va,
        .out_idx_va = out_idx_va,
        .out_w_va = out_w_va,
        .out_scale_va = out_scale_va,
        .draft_scale_va = draft_scale_va,
        .draft_zp_va = draft_zp_va,
        .w4nl_lut_words = lut_words,
        .r_total = rows,
        .k_cols = cols,
        .n_words = view.hdr.n_words,
        .flags = desc_flags,
        .blk_k = view.hdr.blk_k,
        .rot_in = view.hdr.rot_in,
        .rot_out = view.hdr.rot_out,
        .k_out = view.hdr.k_out,
        .uniform_cid = view.hdr.uniform_cid,
        .tile_order = view.hdr.tile_order,
        .col_seed = view.hdr.col_seed,
        .row_seed = view.hdr.row_seed,
        ._pad0 = 0,
    };
    const desc_va = (try arena.allocUpload(device, std.mem.asBytes(&desc), 256)).va;

    return .{
        .desc_va = desc_va,
        .codes_va = codes_va,
        .row_scale_va = row_scale_va,
        .qad_scale_mult_va = qad_scale_mult_va,
        .post_unrot_scale_va = post_unrot_scale_va,
        .exp_u4_va = exp_u4_va,
        .out_idx_va = out_idx_va,
        .out_w_va = out_w_va,
        .out_scale_va = out_scale_va,
        .draft_scale_va = draft_scale_va,
        .draft_zp_va = draft_zp_va,
        .inv_col_scale_va = inv_col_scale_va,
        .w4nl_lut_words = lut_words,
        .rows = rows,
        .cols = cols,
        .n_words = view.hdr.n_words,
        .flags = flags,
        .blk_k = view.hdr.blk_k,
        .rot_in = view.hdr.rot_in,
        .rot_out = view.hdr.rot_out,
        .k_out = view.hdr.k_out,
        .uniform_cid = view.hdr.uniform_cid,
        .col_seed = view.hdr.col_seed,
        .row_seed = view.hdr.row_seed,
        .col_off = view.hdr.col_off,
        .row_off = view.hdr.row_off,
    };
}

fn readOptionalPackTyped(
    comptime T: type,
    allocator: std.mem.Allocator,
    pack: *const hix2pack.Hix2PackStream,
    name: []const u8,
    want_dtype: st.DType,
) !?[]align(64) u8 {
    const e = pack.getEntry(name) orelse return null;
    if (e.dtype != want_dtype) return error.UnexpectedDType;
    if ((e.byte_len % @sizeOf(T)) != 0) return error.UnexpectedShape;
    return try pack.readEntryAlloc(allocator, name);
}

fn bytesAsAlignedSlice(comptime T: type, buf: []align(64) u8) []const T {
    const ptr: [*]const T = @ptrCast(@alignCast(buf.ptr));
    return ptr[0 .. buf.len / @sizeOf(T)];
}

/// Loads `<base>.hi2v7blob` and optional sibling tensors from a `.hix2pack` stream.
/// Returns `null` when `<base>.hi2v7blob` is not present.
pub fn loadHi2V7FromPack(
    allocator: std.mem.Allocator,
    device: hal.DeviceHAL,
    arena: *arena_mod.VramArena,
    pack: *const hix2pack.Hix2PackStream,
    base: []const u8,
    expect_rows: usize,
    expect_cols: usize,
) !?Hi2V7Mat {
    var nbuf: [320]u8 = undefined;
    const blob_name = try std.fmt.bufPrint(&nbuf, "{s}.hi2v7blob", .{base});
    const blob_entry = pack.getEntry(blob_name) orelse return null;
    if (blob_entry.dtype != .u8 and blob_entry.dtype != .i8) return error.UnexpectedDType;

    const blob_buf = try pack.readEntryAlloc(allocator, blob_name);
    defer allocator.free(blob_buf);

    const sm_name = try std.fmt.bufPrint(&nbuf, "{s}.hi2v7_scale_mult", .{base});
    const sm_buf = try readOptionalPackTyped(f32, allocator, pack, sm_name, .f32);
    defer if (sm_buf) |b| allocator.free(b);

    const ds_name = try std.fmt.bufPrint(&nbuf, "{s}.hi2v7_draft_scale", .{base});
    const ds_buf = try readOptionalPackTyped(u16, allocator, pack, ds_name, .f16);
    defer if (ds_buf) |b| allocator.free(b);

    const dz_name = try std.fmt.bufPrint(&nbuf, "{s}.hi2v7_draft_zp", .{base});
    const dz_buf = try readOptionalPackTyped(u16, allocator, pack, dz_name, .f16);
    defer if (dz_buf) |b| allocator.free(b);

    const ics_name = try std.fmt.bufPrint(&nbuf, "{s}.hi2v7_inv_col_scale", .{base});
    const ics_buf = try readOptionalPackTyped(u16, allocator, pack, ics_name, .f16);
    defer if (ics_buf) |b| allocator.free(b);

    return try uploadHi2V7Blob(device, arena, blob_buf, .{
        .qad_scale_mult = if (sm_buf) |b| bytesAsAlignedSlice(f32, b) else null,
        .draft_scale = if (ds_buf) |b| bytesAsAlignedSlice(u16, b) else null,
        .draft_zp = if (dz_buf) |b| bytesAsAlignedSlice(u16, b) else null,
        .inv_col_scale = if (ics_buf) |b| bytesAsAlignedSlice(u16, b) else null,
    }, expect_rows, expect_cols);
}

fn readOptionalSafetensorsTyped(
    comptime T: type,
    allocator: std.mem.Allocator,
    sf: *const st.SafetensorsFile,
    name: []const u8,
    want_dtype: st.DType,
) !?[]T {
    const tm = sf.getTensor(name) orelse return null;
    if (tm.dtype != want_dtype) return error.UnexpectedDType;
    const raw = sf.tensorBytes(tm);
    const n = tm.numel();
    if (raw.len != n * @sizeOf(T)) return error.UnexpectedShape;
    const out = try allocator.alloc(T, n);
    @memcpy(std.mem.sliceAsBytes(out), raw);
    return out;
}

/// Loads `<base>.hi2v7blob` and optional sibling tensors from an in-memory/mmap'd safetensors file.
/// Returns `null` when `<base>.hi2v7blob` is not present.
pub fn loadHi2V7FromSafetensors(
    allocator: std.mem.Allocator,
    device: hal.DeviceHAL,
    arena: *arena_mod.VramArena,
    sf: *const st.SafetensorsFile,
    base: []const u8,
    expect_rows: usize,
    expect_cols: usize,
) !?Hi2V7Mat {
    var nbuf: [320]u8 = undefined;
    const blob_name = try std.fmt.bufPrint(&nbuf, "{s}.hi2v7blob", .{base});
    const tm = sf.getTensor(blob_name) orelse return null;
    if (tm.dtype != .u8 and tm.dtype != .i8) return error.UnexpectedDType;

    const raw_blob = sf.tensorBytes(tm);
    const blob_buf = try allocator.alignedAlloc(u8, .fromByteUnits(64), raw_blob.len);
    defer allocator.free(blob_buf);
    @memcpy(blob_buf, raw_blob);

    const sm_name = try std.fmt.bufPrint(&nbuf, "{s}.hi2v7_scale_mult", .{base});
    const sm_buf = try readOptionalSafetensorsTyped(f32, allocator, sf, sm_name, .f32);
    defer if (sm_buf) |b| allocator.free(b);

    const ds_name = try std.fmt.bufPrint(&nbuf, "{s}.hi2v7_draft_scale", .{base});
    const ds_buf = try readOptionalSafetensorsTyped(u16, allocator, sf, ds_name, .f16);
    defer if (ds_buf) |b| allocator.free(b);

    const dz_name = try std.fmt.bufPrint(&nbuf, "{s}.hi2v7_draft_zp", .{base});
    const dz_buf = try readOptionalSafetensorsTyped(u16, allocator, sf, dz_name, .f16);
    defer if (dz_buf) |b| allocator.free(b);

    const ics_name = try std.fmt.bufPrint(&nbuf, "{s}.hi2v7_inv_col_scale", .{base});
    const ics_buf = try readOptionalSafetensorsTyped(u16, allocator, sf, ics_name, .f16);
    defer if (ics_buf) |b| allocator.free(b);

    return try uploadHi2V7Blob(device, arena, blob_buf, .{
        .qad_scale_mult = sm_buf,
        .draft_scale = ds_buf,
        .draft_zp = dz_buf,
        .inv_col_scale = ics_buf,
    }, expect_rows, expect_cols);
}

/// Returns true when two HI2 v7 matrices can share one quantized activation buffer
/// (matching input width, rotation, SmoothQuant scale, seed, column offset, and OutlierStrip mask).
pub fn canShareActQuant(a: Hi2V7Mat, b: Hi2V7Mat) bool {
    return a.cols == b.cols and
        a.rot_in == b.rot_in and
        a.inv_col_scale_va == b.inv_col_scale_va and
        a.col_seed == b.col_seed and
        a.col_off == b.col_off and
        a.k_out == b.k_out and
        (a.k_out == 0 or a.out_idx_va == b.out_idx_va);
}

/// Launches `hix2_v7_strip_outliers` out-of-place into `x_clean_va` (`x_clean_va != x_raw_va`)
/// so OutlierStrip columns never smear through FWHT-128 / inflate `x_sc` while keeping
/// `x_raw_va` intact for `v7_outlier_dot_f32`.
pub fn launchStripOutliers(
    device: hal.DeviceHAL,
    q: hal.QueueHandle,
    k: Hi2V7Kernels,
    mat: Hi2V7Mat,
    x_raw_va: u64,
    x_clean_va: u64,
    m_tokens: u32,
    x_raw_stride: u32,
    x_raw_f32: bool,
    opts: hal.DispatchOpts,
) !void {
    if (m_tokens == 0 or mat.k_out == 0) return;
    if (x_raw_va == 0 or x_clean_va == 0 or x_clean_va == x_raw_va) return error.MissingHi2V7CleanScratch;
    const strip_k = k.strip_outliers orelse return error.MissingHi2V7Kernels;
    const strip_args = abi.Hix2Hi2V7StripOutliersArgs{
        .x_raw_va = x_raw_va,
        .x_clean_va = x_clean_va,
        .out_vals_va = 0,
        .desc_va = mat.desc_va,
        .m_tokens = m_tokens,
        .x_raw_stride = x_raw_stride,
        .flags = if (x_raw_f32) abi.HIX2_HI2V7_X_RAW_F32_BIT else 0,
        ._pad0 = 0,
    };
    try device.submitKernelEx(q, strip_k, .{ (mat.cols + 255) / 256, m_tokens, 1 }, .{ 256, 1, 1 }, 0, std.mem.asBytes(&strip_args), null, opts);
}

/// Strips OutlierStrip columns (`mat.k_out > 0`) out-of-place into `x_clean_va` before FWHT-128 + INT8 quant
/// on the default A8 path, passing `x_raw_va` untouched directly when `mat.k_out == 0`.
pub fn launchStripAndFwhtQuantI8WithColOffAndStride(
    device: hal.DeviceHAL,
    q: hal.QueueHandle,
    k: Hi2V7Kernels,
    mat: Hi2V7Mat,
    x_raw_va: u64,
    x_clean_va: u64,
    out_i8_va: u64,
    out_sc_va: u64,
    m_tokens: u32,
    out_stride: u32,
    x_raw_stride: u32,
    x_raw_f32: bool,
    opts: hal.DispatchOpts,
) !void {
    if (m_tokens == 0) return;
    if (x_raw_f32) return error.UnsupportedHi2V7XRawF32;
    var fwht_src = x_raw_va;
    if (mat.k_out > 0) {
        if (x_raw_stride != 0 and x_raw_stride != mat.cols) return error.UnsupportedHi2V7Stride;
        try launchStripOutliers(device, q, k, mat, x_raw_va, x_clean_va, m_tokens, mat.cols, x_raw_f32, .{ .barrier = true });
        fwht_src = x_clean_va;
    }
    try launchFwhtQuantI8WithColOffAndStride(
        device,
        q,
        k,
        fwht_src,
        mat.inv_col_scale_va,
        out_i8_va,
        out_sc_va,
        m_tokens,
        mat.cols,
        out_stride,
        mat.rot_in,
        mat.col_off,
        mat.col_seed,
        opts,
    );
}

/// Launches `hix2_v5_fwht_quant_i8` to produce `x_i8[m_tokens, k_cols]` and `x_sc[m_tokens]`.
pub fn launchFwhtQuantI8(
    device: hal.DeviceHAL,
    q: hal.QueueHandle,
    k: Hi2V7Kernels,
    x_va: u64,
    inv_col_scale_va: u64,
    out_i8_va: u64,
    out_sc_va: u64,
    m_tokens: u32,
    k_cols: u32,
    rot_in: u16,
    col_seed: u32,
    opts: hal.DispatchOpts,
) !void {
    return launchFwhtQuantI8WithColOff(device, q, k, x_va, inv_col_scale_va, out_i8_va, out_sc_va, m_tokens, k_cols, rot_in, 0, col_seed, opts);
}

pub fn paddedFwhtStride(k_cols: u32) u32 {
    return if (k_cols >= 1024 and (k_cols & 1023) == 0 and (k_cols + 128) <= (0xFFFF << 4)) k_cols + 128 else k_cols;
}

pub fn paddedFwhtStrideIfEligible(k: Hi2V7Kernels, mat: Hi2V7Mat, m_tokens: u32) u32 {
    if (!k.is_metal and !k.is_rdna3 and
        mat.uniform_cid == abi.HIX2_HI2V7_CID_PLAIN8 and
        (mat.flags & abi.HIX2_HI2V7_FLAG_SOA) == 0 and
        mat.blk_k == 0 and
        m_tokens >= 256 and
        (mat.rows % 128) == 0 and
        (mat.cols % 64) == 0)
    {
        return paddedFwhtStride(mat.cols);
    }
    return mat.cols;
}

pub fn launchFwhtQuantI8WithColOff(
    device: hal.DeviceHAL,
    q: hal.QueueHandle,
    k: Hi2V7Kernels,
    x_va: u64,
    inv_col_scale_va: u64,
    out_i8_va: u64,
    out_sc_va: u64,
    m_tokens: u32,
    k_cols: u32,
    rot_in: u16,
    col_off: u32,
    col_seed: u32,
    opts: hal.DispatchOpts,
) !void {
    return launchFwhtQuantI8WithColOffAndStride(device, q, k, x_va, inv_col_scale_va, out_i8_va, out_sc_va, m_tokens, k_cols, k_cols, rot_in, col_off, col_seed, opts);
}

pub fn launchFwhtQuantI8WithColOffAndStride(
    device: hal.DeviceHAL,
    q: hal.QueueHandle,
    k: Hi2V7Kernels,
    x_va: u64,
    inv_col_scale_va: u64,
    out_i8_va: u64,
    out_sc_va: u64,
    m_tokens: u32,
    k_cols: u32,
    out_stride: u32,
    rot_in: u16,
    col_off: u32,
    col_seed: u32,
    opts: hal.DispatchOpts,
) !void {
    if (m_tokens == 0) return;
    if (k_cols == 0 or (k_cols % rot_in) != 0) return error.InvalidHi2V7Shape;
    const use_stride = !k.is_metal and out_stride > k_cols and (out_stride & 15) == 0 and (out_stride >> 4) <= 0xFFFF;
    const rot_in_arg: u32 = if (use_stride) (@as(u32, rot_in) | ((out_stride >> 4) << 16)) else @as(u32, rot_in);
    const args = abi.Hix2FwhtQuantI8Args{
        .x_va = x_va,
        .inv_col_scale_va = inv_col_scale_va,
        .experts_desc_va = 0,
        .router_ids_va = 0,
        .out_i8_va = out_i8_va,
        .out_sc_va = out_sc_va,
        .n_rows = m_tokens,
        .x_src_div = 1,
        .expert_mod = 1,
        .k_cols = k_cols,
        .rot_in = rot_in_arg,
        .swiglu_mode = abi.HIX2_ACT_SWIGLU_NONE,
        .gate_cap = 0.0,
        .up_cap = 0.0,
        .col_off = col_off,
        .seed = col_seed,
    };
    if (rot_in == 128 and (col_off & 7) == 0 and (x_va & 15) == 0 and (out_i8_va & 7) == 0 and (inv_col_scale_va & 15) == 0) {
        if (k_cols == 1024 or k_cols == 2048) {
            if (k.fwht_quant_i8_rot128_128) |kf| {
                try device.submitKernelEx(q, kf, .{ m_tokens, 1, 1 }, .{ 128, 1, 1 }, 0, std.mem.asBytes(&args), null, opts);
                return;
            }
        } else if (k_cols == 4096 or k_cols == 5120 or k_cols == 6144) {
            if (k.fwht_quant_i8_rot128_256) |kf| {
                try device.submitKernelEx(q, kf, .{ m_tokens, 1, 1 }, .{ 256, 1, 1 }, 0, std.mem.asBytes(&args), null, opts);
                return;
            }
        }
    }
    try device.submitKernelEx(q, k.fwht_quant_i8, .{ m_tokens, 1, 1 }, .{ 256, 1, 1 }, 0, std.mem.asBytes(&args), null, opts);
}

/// Launches the matching HI2 v7 GEMV/GEMM kernel (plus optional `unrot_out_128` when `rot_out == 128`).
/// Returns `error.UnsupportedHi2V7Codec` for codecs outside `{40, 41, 42, 43}`.
pub fn launchMatmul(
    device: hal.DeviceHAL,
    q: hal.QueueHandle,
    k: Hi2V7Kernels,
    mat: Hi2V7Mat,
    x_i8_va: u64,
    x_sc_va: u64,
    x_raw_va: u64,
    out_va: u64,
    m_tokens: u32,
    out_stride: u32,
    x_stride: u32,
    x_raw_stride: u32,
    out_f32: bool,
    x_raw_f32: bool,
    use_slc: bool,
    opts: hal.DispatchOpts,
) !void {
    return launchMatmulWithScratch(
        device,
        q,
        k,
        mat,
        x_i8_va,
        x_sc_va,
        x_raw_va,
        out_va,
        0,
        0,
        m_tokens,
        out_stride,
        x_stride,
        x_raw_stride,
        out_f32,
        x_raw_f32,
        use_slc,
        opts,
    );
}

/// Launches a dual-output plain8 AoS M=1 GEMV (e.g. k_proj + v_proj sharing x_i8).
/// Returns true if dispatched, false if caller should fall back to separate launches.
pub fn tryLaunchDualPlain8M1(
    device: hal.DeviceHAL,
    q: hal.QueueHandle,
    k: Hi2V7Kernels,
    mat0: Hi2V7Mat,
    mat1: Hi2V7Mat,
    x_i8_va: u64,
    x_sc_va: u64,
    x_raw_va: u64,
    out0_va: u64,
    out1_va: u64,
    out_f32: bool,
    x_raw_f32: bool,
    opts: hal.DispatchOpts,
) !bool {
    const dk = k.gemv_plain8_dual_sk8_m1 orelse return false;
    if (k.is_metal) return false;
    if (mat0.uniform_cid != abi.HIX2_HI2V7_CID_PLAIN8 or mat1.uniform_cid != abi.HIX2_HI2V7_CID_PLAIN8) return false;
    if ((mat0.flags & abi.HIX2_HI2V7_FLAG_SOA) != 0 or (mat1.flags & abi.HIX2_HI2V7_FLAG_SOA) != 0) return false;
    if (mat0.blk_k != 0 or mat1.blk_k != 0) return false;
    if (mat0.rows != mat1.rows or mat0.cols != mat1.cols) return false;
    if (mat0.rot_in != mat1.rot_in or mat0.col_seed != mat1.col_seed) return false;
    if (mat0.rot_out != 1 or mat1.rot_out != 1) return false;
    if ((mat0.rows % 16) != 0 or (mat0.cols % 16) != 0) return false;
    if ((mat0.codes_va & 15) != 0 or (mat1.codes_va & 15) != 0 or (x_i8_va & 15) != 0) return false;
    var flags: u32 = 0;
    if (out_f32) flags |= abi.HIX2_HI2V7_OUT_F32_BIT;
    if (x_raw_f32) flags |= abi.HIX2_HI2V7_X_RAW_F32_BIT;
    const args = abi.Hix2Hi2V7DualMatmulArgs{
        .x_i8_va = x_i8_va,
        .x_sc_va = x_sc_va,
        .x_raw_va = x_raw_va,
        .desc0_va = mat0.desc_va,
        .desc1_va = mat1.desc_va,
        .out0_va = out0_va,
        .out1_va = out1_va,
        .m_tokens = 1,
        .out0_stride = mat0.rows,
        .out1_stride = mat1.rows,
        .x_stride = mat0.cols,
        .x_raw_stride = mat0.cols,
        .flags = flags,
    };
    try device.submitKernelEx(q, dk, .{ mat0.rows / 16, 2, 1 }, .{ 256, 1, 1 }, 0, std.mem.asBytes(&args), null, opts);
    return true;
}

/// Launches the matching HI2 v7 GEMV/GEMM kernel (plus optional `unrot_out_128` when `rot_out == 128`).
/// For `OUTER_SVH` + `rot_out == 128` with `out_f32 == false`, keeps unscaled matmul output in `f32`
/// inside `f32_scratch_va` (chunking tokens if needed) through `unrot_out_128(..., is_f32=1)` + row
/// scaling, then converts `f32 -> f16` into `out_va` so pre-scale values > 65504 cannot overflow.
pub fn launchMatmulWithScratch(
    device: hal.DeviceHAL,
    q: hal.QueueHandle,
    k: Hi2V7Kernels,
    mat: Hi2V7Mat,
    x_i8_va: u64,
    x_sc_va: u64,
    x_raw_va: u64,
    out_va: u64,
    f32_scratch_va: u64,
    f32_scratch_bytes: usize,
    m_tokens: u32,
    out_stride: u32,
    x_stride: u32,
    x_raw_stride: u32,
    out_f32: bool,
    x_raw_f32: bool,
    use_slc: bool,
    opts: hal.DispatchOpts,
) !void {
    if (m_tokens == 0) return;
    if (!isGpuDirectCodec(mat.uniform_cid)) return error.UnsupportedHi2V7Codec;
    if ((mat.uniform_cid == 17 or mat.uniform_cid == 18 or mat.uniform_cid == 38) and
        (mat.flags & abi.HIX2_HI2V7_FLAG_HAS_CB3) != 0)
    {
        return error.UnsupportedHi2V7Cb3;
    }
    const outer_svh = (mat.flags & abi.HIX2_HI2V7_FLAG_OUTER_SVH) != 0;
    try validateRotOut(mat.rot_out, mat.rows, mat.k_out, outer_svh, mat.uniform_cid);
    if (mat.rot_out == 128 and outer_svh and mat.post_unrot_scale_va == 0) {
        return error.MissingOuterSvhRowScale;
    }

    const outer_svh_post_unrot = (mat.rot_out == 128 and outer_svh);
    // Opt-in HIX2_W4A4_PREFILL=1 (strictly default OFF; A8 remains default).
    // Bypass temp-scratch route while capturing an AQL graph: captured barriers drop completion
    // signals and temporary device memory would be freed before replay.
    // Falls back cleanly to A8 whenever capturing, ineligible, missing kernels, or temp scratch alloc fails.
    if (!k.is_metal and !x_raw_f32 and x_raw_va != 0 and x_stride == mat.cols and x_raw_stride == mat.cols and
        !device.isCapturingQueue(q) and
        shouldUseW4a4Prefill(mat, m_tokens, util.env.getW4A4Prefill()) and
        k.decode_to_i4_g32 != null and k.w4a4_pack_act != null and k.w4a4_gemm_64x128 != null and
        (mat.k_out == 0 or k.strip_outliers != null))
    {
        const need_ep_opt = (!outer_svh_post_unrot) and (mat.qad_scale_mult_va != 0 or mat.k_out > 0);
        const need_f32_opt = !out_f32 and (outer_svh_post_unrot or need_ep_opt);
        const can_f32_opt = !need_f32_opt or (out_stride == mat.rows and k.f32_to_f16 != null);
        if (can_f32_opt) {
            if (try tryLaunchW4a4TempScratch(
                device,
                q,
                k,
                mat,
                x_raw_va,
                out_va,
                f32_scratch_va,
                f32_scratch_bytes,
                m_tokens,
                out_stride,
                x_raw_stride,
                out_f32,
                need_f32_opt,
                use_slc,
                opts,
            )) {
                return;
            }
        }
    }

    const use_f32_scratch = (mat.rot_out == 128 and outer_svh and !out_f32);
    const unrot_k_opt: ?hal.KernelDesc = if (mat.rot_out == 128)
        k.unrot_out_128 orelse return error.MissingHi2V7Kernels
    else
        null;
    const cvt_k_opt: ?hal.KernelDesc = if (use_f32_scratch) blk: {
        if (out_stride != mat.rows) return error.UnsupportedHi2V7Stride;
        const min_bytes = @as(usize, mat.rows) * @sizeOf(f32);
        if (f32_scratch_va == 0 or f32_scratch_bytes < min_bytes) return error.MissingHi2V7F32Scratch;
        break :blk k.f32_to_f16 orelse return error.MissingHi2V7Kernels;
    } else null;

    const eff_out_f32 = out_f32 or use_f32_scratch;
    var flags: u32 = 0;
    if (use_slc) flags |= abi.HIX2_HI2V7_USE_SLC_BIT;
    if (eff_out_f32) flags |= abi.HIX2_HI2V7_OUT_F32_BIT;
    if (x_raw_f32) flags |= abi.HIX2_HI2V7_X_RAW_F32_BIT;

    const max_chunk: u32 = if (use_f32_scratch)
        @intCast(@min(@as(usize, m_tokens), f32_scratch_bytes / (@as(usize, mat.rows) * @sizeOf(f32))))
    else
        m_tokens;
    const raw_elem_bytes: u64 = if (x_raw_f32) 4 else 2;

    var m0: u32 = 0;
    while (m0 < m_tokens) : (m0 += max_chunk) {
        const mc: u32 = @min(max_chunk, m_tokens - m0);
        const mm_out_va = if (use_f32_scratch) f32_scratch_va else out_va + @as(u64, m0) * out_stride * @sizeOf(f32);
        const mm_out_stride = if (use_f32_scratch) mat.rows else out_stride;
        const args = abi.Hix2Hi2V7MatmulArgs{
            .x_i8_va = x_i8_va + @as(u64, m0) * x_stride,
            .x_sc_va = x_sc_va + @as(u64, m0) * @sizeOf(f32),
            .x_raw_va = if (x_raw_va != 0) x_raw_va + @as(u64, m0) * x_raw_stride * raw_elem_bytes else 0,
            .desc_va = mat.desc_va,
            .out_va = mm_out_va,
            .m_tokens = mc,
            .out_stride = mm_out_stride,
            .x_stride = x_stride,
            .x_raw_stride = x_raw_stride,
            .flags = flags,
            ._pad0 = 0,
        };

        const use_gemv = if (k.is_metal and mat.uniform_cid == abi.HIX2_HI2V7_CID_PLAIN8 and mat.blk_k == 0 and (mat.flags & abi.HIX2_HI2V7_FLAG_SOA) == 0)
            (mc == 1 or
                (mat.rows <= 2048 and mc < 8) or
                (mat.rows <= 4096 and mc <= 4) or
                (mat.rows <= 6144 and mc <= 3) or
                (mat.rows < 65536 and mc <= 2))
        else
            (mc < 4 or mat.uniform_cid == hi2_v7.V7_DRAFT_U2_CODE_ID);
        const is_soa = (mat.flags & abi.HIX2_HI2V7_FLAG_SOA) != 0;
        const p8_fast_ok = !k.is_metal and
            mat.uniform_cid == abi.HIX2_HI2V7_CID_PLAIN8 and
            !is_soa and
            (mat.codes_va & 15) == 0 and
            mat.blk_k == 0 and
            (mat.rows % 16) == 0 and
            (mat.cols % 16) == 0 and
            x_stride >= mat.cols and (x_stride & 15) == 0;
        const use_p8_128x128 = (k.is_rdna3 and p8_fast_ok and mc >= 128 and mat.rows >= 128 and (mat.cols & 63) == 0 and k.gemm_plain8_wmma_128x128 != null);
        const wmma_kd: ?hal.KernelDesc = if (k.is_rdna3 and mc >= 16 and x_stride == mat.cols and mat.uniform_cid != hi2_v7.V7_DRAFT_U2_CODE_ID) switch (mat.uniform_cid) {
            5, 6, 9, 10 => k.gemm_v6_tri_wmma,
            17, 18, 38 => k.gemm_v6_p3sum_wmma,
            abi.HIX2_HI2V7_CID_PLAIN8 => if (use_p8_128x128) k.gemm_plain8_wmma_128x128 else k.gemm_plain8_wmma,
            hi2_v7.V7_W4NL_PERM_CODE_ID => k.gemm_w4nl_perm_wmma,
            hi2_v7.V7_MXFP_E2M1_K2_CODE_ID => k.gemm_mxfp_e2m1_k2_wmma,
            hi2_v7.V7_MXFP_E2M1_K3_CODE_ID => k.gemm_mxfp_e2m1_k3_wmma,
            else => null,
        } else null;

        const is_p3tri_cid = (mat.uniform_cid == 2 or mat.uniform_cid == 5 or mat.uniform_cid == 6 or
            mat.uniform_cid == 9 or mat.uniform_cid == 10 or
            mat.uniform_cid == 17 or mat.uniform_cid == 18 or mat.uniform_cid == 38);
        const p3tri_gemm_ok = !k.is_metal and is_p3tri_cid and mc >= 16 and x_stride == mat.cols and
            (mat.rows % 64) == 0 and (mat.cols % 64) == 0;
        const p3tri_min_words: u32 = switch (mat.uniform_cid) {
            2 => 20,
            5 => 22,
            6 => 24,
            17 => 26,
            38 => 28,
            18 => 30,
            9 => 32,
            10 => 34,
            else => 0,
        };
        const p3tri_gemv_ok = !k.is_metal and is_p3tri_cid and
            mat.n_words >= p3tri_min_words and
            (mat.blk_k == 0 or (mat.blk_k == 64 and mat.exp_u4_va != 0 and (mat.cols % 128) == 0)) and
            (mat.rows % 16) == 0 and (mat.cols % 16) == 0 and (x_stride % 8) == 0;

        var kd: hal.KernelDesc = undefined;
        var grid: [3]u32 = undefined;
        var block: [3]u32 = undefined;
        if (wmma_kd) |wk| {
            kd = wk;
            if (use_p8_128x128) {
                grid = .{ (mat.rows + 127) / 128, (mc + 127) / 128, 1 };
                block = .{ 512, 1, 1 };
            } else {
                grid = .{ (mat.rows + 127) / 128, (mc + 63) / 64, 1 };
                block = .{ 256, 1, 1 };
            }
        } else if (p8_fast_ok and mc >= 256 and (mat.rows % 128) == 0 and (mat.cols % 64) == 0 and k.gemm_plain8_sdot4_bm64_bn128 != null) {
            kd = k.gemm_plain8_sdot4_bm64_bn128.?;
            grid = .{ (mat.rows + 127) / 128, (mc + 63) / 64, 1 };
            block = .{ 256, 1, 1 };
        } else if (p8_fast_ok and mc >= 16 and (mat.rows % 64) == 0 and (mat.cols % 64) == 0 and k.gemm_plain8_sdot4_bm64_bn64 != null) {
            kd = k.gemm_plain8_sdot4_bm64_bn64.?;
            grid = .{ (mat.rows + 63) / 64, (mc + 63) / 64, 1 };
            block = .{ 256, 1, 1 };
        } else if (p3tri_gemm_ok and !is_soa and mat.n_words >= p3tri_min_words and mc >= 64 and
            mat.blk_k == 0 and mat.uniform_cid == 5 and k.gemm_p3tri_c5_sdot4_bm128_bn64 != null)
        {
            kd = k.gemm_p3tri_c5_sdot4_bm128_bn64.?;
            grid = .{ (mat.rows + 63) / 64, (mc + 127) / 128, 1 };
            block = .{ 256, 1, 1 };
        } else if (p3tri_gemm_ok and !is_soa and mat.n_words >= p3tri_min_words and mc >= 64 and
            mat.blk_k == 0 and mat.uniform_cid == 6 and k.gemm_p3tri_c6_sdot4_bm128_bn64 != null)
        {
            kd = k.gemm_p3tri_c6_sdot4_bm128_bn64.?;
            grid = .{ (mat.rows + 63) / 64, (mc + 127) / 128, 1 };
            block = .{ 256, 1, 1 };
        } else if (p3tri_gemm_ok and !is_soa and mat.n_words >= p3tri_min_words and mc >= 64 and
            mat.blk_k == 64 and mat.exp_u4_va != 0 and (mat.cols % 128) == 0 and
            mat.uniform_cid == 6 and k.gemm_p3tri_exp64_c6_sdot4_bm128_bn64 != null)
        {
            kd = k.gemm_p3tri_exp64_c6_sdot4_bm128_bn64.?;
            grid = .{ (mat.rows + 63) / 64, (mc + 127) / 128, 1 };
            block = .{ 256, 1, 1 };
        } else if (p3tri_gemm_ok and mat.blk_k == 0 and k.gemm_p3tri_sdot4_bm64_bn64 != null) {
            kd = k.gemm_p3tri_sdot4_bm64_bn64.?;
            grid = .{ (mat.rows + 63) / 64, (mc + 63) / 64, 1 };
            block = .{ 256, 1, 1 };
        } else if (p3tri_gemm_ok and mat.blk_k == 64 and mat.exp_u4_va != 0 and (mat.cols % 128) == 0 and k.gemm_p3tri_exp64_sdot4_bm64_bn64 != null) {
            kd = k.gemm_p3tri_exp64_sdot4_bm64_bn64.?;
            grid = .{ (mat.rows + 63) / 64, (mc + 63) / 64, 1 };
            block = .{ 256, 1, 1 };
        } else if (p3tri_gemv_ok and mc == 1 and
            ((mat.blk_k == 0 and (k.gemv_p3tri_sk8_m1 != null or k.gemv_p3tri_sk4_m1 != null)) or
                (mat.blk_k == 64 and (k.gemv_p3tri_exp64_sk8_m1 != null or k.gemv_p3tri_exp64_sk4_m1 != null))))
        {
            const gpu = device.gpuInfo(k.dev_idx);
            const simd_per_cu: u32 = @max(@as(u32, 1), gpu.simd_per_cu);
            const cu_count: u32 = if (gpu.simd_count > 0) @max(@as(u32, 1), gpu.simd_count / simd_per_cu) else 72;
            const grid_x: u32 = mat.rows / 16;
            const prefer_sk8 = (grid_x >= cu_count * 10);
            const rpt2_ok = !is_soa and (mat.rows % 32) == 0;
            // SK=16, DEEP=4 consumes 16*4*16 = 1024 K-elements per unrolled loop iteration;
            // require >= 2 iterations (cols >= 2048) to amortize 512-thread launch + LDS barrier overhead.
            // For exp64 (blk_k=64), 16*4*16*4 = 4096 K-elements per wave cycle; require >= 12288 cols so
            // sk16 beats sk8 (medium K=4992/9984 run faster with sk8 tail-wave outlier slack hiding).
            const prefer_sk16_rpt2 = rpt2_ok and (mat.cols >= 2048);
            const prefer_exp64_sk16_rpt2 = rpt2_ok and (mat.cols >= 12288);
            const w3_opt: ?struct { kd: hal.KernelDesc, blk: u32, rpt: u32 } = if (prefer_sk16_rpt2 and mat.blk_k == 0) switch (mat.uniform_cid) {
                5 => if (k.gemv_p3tri_c5_sk16_m1_rpt2) |wk| .{ .kd = wk, .blk = 512, .rpt = 2 } else null,
                6 => if (k.gemv_p3tri_c6_sk16_m1_rpt2) |wk| .{ .kd = wk, .blk = 512, .rpt = 2 } else null,
                17 => if (k.gemv_p3tri_c17_sk16_m1_rpt2) |wk| .{ .kd = wk, .blk = 512, .rpt = 2 } else null,
                18 => if (k.gemv_p3tri_c18_sk16_m1_rpt2) |wk| .{ .kd = wk, .blk = 512, .rpt = 2 } else null,
                else => null,
            } else if (prefer_exp64_sk16_rpt2 and mat.blk_k == 64) switch (mat.uniform_cid) {
                6 => if (k.gemv_p3tri_exp64_c6_sk16_m1_rpt2) |wk| .{ .kd = wk, .blk = 512, .rpt = 2 } else null,
                17 => if (k.gemv_p3tri_exp64_c17_sk16_m1_rpt2) |wk| .{ .kd = wk, .blk = 512, .rpt = 2 } else null,
                else => null,
            } else null;
            const rpt2_opt: ?hal.KernelDesc = if (rpt2_ok and mat.blk_k == 0) switch (mat.uniform_cid) {
                5 => k.gemv_p3tri_c5_sk8_m1_rpt2,
                6 => k.gemv_p3tri_c6_sk8_m1_rpt2,
                17 => k.gemv_p3tri_c17_sk8_m1_rpt2,
                18 => k.gemv_p3tri_c18_sk8_m1_rpt2,
                else => null,
            } else if (rpt2_ok and mat.blk_k == 64) switch (mat.uniform_cid) {
                6 => k.gemv_p3tri_exp64_c6_sk8_m1_rpt2,
                17 => k.gemv_p3tri_exp64_c17_sk8_m1_rpt2,
                else => null,
            } else null;
            if (w3_opt) |wk| {
                kd = wk.kd;
                block = .{ wk.blk, 1, 1 };
                grid = .{ mat.rows / (16 * wk.rpt), 1, 1 };
            } else if (rpt2_opt) |rk| {
                kd = rk;
                block = .{ 256, 1, 1 };
                grid = .{ mat.rows / 32, 1, 1 };
            } else {
                const spec_opt: ?struct { kd: hal.KernelDesc, blk: u32 } = if (!is_soa and mat.blk_k == 0) switch (mat.uniform_cid) {
                    5 => if (prefer_sk8 and k.gemv_p3tri_c5_sk8_m1 != null) .{ .kd = k.gemv_p3tri_c5_sk8_m1.?, .blk = 256 } else null,
                    6 => if (k.gemv_p3tri_c6_sk4_m1) |sk| .{ .kd = sk, .blk = 128 } else null,
                    17 => if (k.gemv_p3tri_c17_sk4_m1) |sk| .{ .kd = sk, .blk = 128 } else null,
                    18 => if (k.gemv_p3tri_c18_sk4_m1) |sk| .{ .kd = sk, .blk = 128 } else null,
                    else => null,
                } else if (!is_soa and mat.blk_k == 64) switch (mat.uniform_cid) {
                    6 => if (k.gemv_p3tri_exp64_c6_sk4_m1) |sk| .{ .kd = sk, .blk = 128 } else null,
                    17 => if (k.gemv_p3tri_exp64_c17_sk4_m1) |sk| .{ .kd = sk, .blk = 128 } else null,
                    else => null,
                } else null;
                if (spec_opt) |sp| {
                    kd = sp.kd;
                    block = .{ sp.blk, 1, 1 };
                } else {
                    const sk4_opt = if (mat.blk_k == 64) k.gemv_p3tri_exp64_sk4_m1 else k.gemv_p3tri_sk4_m1;
                    const sk8_opt = if (mat.blk_k == 64) k.gemv_p3tri_exp64_sk8_m1 else k.gemv_p3tri_sk8_m1;
                    // Derive split-K strictly from detected CU count & grid_x (zero hardcoded GPU constants):
                    // silicon cold-DRAM sweep shows SK=4 wins on smaller/medium rows and blk_k=64;
                    // SK=8 wins once grid_x >= 10x CUs on blk_k=0 (e.g., mlp.gate/up).
                    if (prefer_sk8 and sk8_opt != null and mat.blk_k == 0) {
                        kd = sk8_opt.?;
                        block = .{ 256, 1, 1 };
                    } else if (sk4_opt) |sk4_k| {
                        kd = sk4_k;
                        block = .{ 128, 1, 1 };
                    } else {
                        kd = sk8_opt.?;
                        block = .{ 256, 1, 1 };
                    }
                }
                grid = .{ grid_x, 1, 1 };
            }
        } else if (p3tri_gemv_ok and mc >= 2 and mc <= 15 and
            ((mat.blk_k == 0 and (k.gemv_p3tri_sk4_m4 != null or k.gemv_p3tri_sk4_m8 != null)) or
                (mat.blk_k == 64 and (k.gemv_p3tri_exp64_sk4_m4 != null or k.gemv_p3tri_exp64_sk4_m8 != null or
                    (!is_soa and ((mat.uniform_cid == 6 and k.gemv_p3tri_exp64_c6_sk4_m4 != null) or
                        (mat.uniform_cid == 17 and k.gemv_p3tri_exp64_c17_sk4_m4 != null)))))))
        {
            const m4_spec: ?hal.KernelDesc = if (!is_soa and mat.blk_k == 64) switch (mat.uniform_cid) {
                6 => k.gemv_p3tri_exp64_c6_sk4_m4,
                17 => k.gemv_p3tri_exp64_c17_sk4_m4,
                else => null,
            } else null;
            const m4_opt = m4_spec orelse if (mat.blk_k == 64) k.gemv_p3tri_exp64_sk4_m4 else k.gemv_p3tri_sk4_m4;
            const m8_opt = if (mat.blk_k == 64) k.gemv_p3tri_exp64_sk4_m8 else k.gemv_p3tri_sk4_m8;
            if (mc <= 4 and m4_opt != null) {
                kd = m4_opt.?;
                grid = .{ mat.rows / 16, (mc + 3) / 4, 1 };
                block = .{ 128, 1, 1 };
            } else if (m8_opt != null) {
                kd = m8_opt.?;
                grid = .{ mat.rows / 16, (mc + 7) / 8, 1 };
                block = .{ 128, 1, 1 };
            } else {
                kd = m4_opt.?;
                grid = .{ mat.rows / 16, (mc + 3) / 4, 1 };
                block = .{ 128, 1, 1 };
            }
        } else if (k.is_metal and mc >= 2 and mc <= 8 and
            mat.rows < 32768 and
            mat.uniform_cid == abi.HIX2_HI2V7_CID_PLAIN8 and
            !is_soa and mat.blk_k == 0 and
            (mat.rows & 15) == 0 and (mat.cols & 15) == 0 and
            (x_stride & 15) == 0 and (args.x_i8_va & 15) == 0 and (mat.codes_va & 15) == 0 and
            ((mc <= 4 and (k.gemv_plain8_m4_r2_f32 != null or k.gemv_plain8_m4_f32 != null)) or
                (mc == 5 and (k.gemv_plain8_m5_r2_f32 != null or k.gemv_plain8_m5_f32 != null)) or
                (mc == 6 and (k.gemv_plain8_m6_r2_f32 != null or k.gemv_plain8_m6_f32 != null)) or
                (mc > 6 and (k.gemv_plain8_m8_r2_f32 != null or k.gemv_plain8_m8_f32 != null))) and
            (mat.cols <= 16384))
        {
            const use_r2 = mat.rows >= 2048 and (mat.rows & 31) == 0 and
                ((mc <= 4 and k.gemv_plain8_m4_r2_f32 != null) or
                    (mc == 5 and k.gemv_plain8_m5_r2_f32 != null) or
                    (mc == 6 and k.gemv_plain8_m6_r2_f32 != null) or
                    (mc > 6 and k.gemv_plain8_m8_r2_f32 != null));
            if (use_r2) {
                kd = if (mc <= 4) k.gemv_plain8_m4_r2_f32.? else if (mc == 5) k.gemv_plain8_m5_r2_f32.? else if (mc == 6) k.gemv_plain8_m6_r2_f32.? else k.gemv_plain8_m8_r2_f32.?;
                grid = .{ mat.rows / 32, 1, 1 };
                block = .{ 256, 1, 1 }; // 8 waves: exact FP32 partial up to k_cols=16384
            } else {
                const n_waves: u32 = if (mat.rows >= 8192 or (mat.rows == 2048 and mat.cols <= 512))
                    4
                else if (mat.rows == 2048 and mat.cols >= 4096)
                    16
                else
                    8;
                const eff_waves: u32 = if (mat.cols <= n_waves * 2048) n_waves else if (mat.cols <= 16384) 8 else 16;
                kd = if (mc <= 4) k.gemv_plain8_m4_f32.? else if (mc == 5) k.gemv_plain8_m5_f32.? else if (mc == 6) k.gemv_plain8_m6_f32.? else k.gemv_plain8_m8_f32.?;
                grid = .{ mat.rows / 16, 1, 1 };
                block = .{ eff_waves * 32, 1, 1 };
            }
        } else if (p8_fast_ok and mc == 1 and (k.gemv_plain8_sk8_m1 != null or k.gemv_plain8_sk4_m1 != null or k.gemv_plain8_u4_m1 != null)) {
            const gpu = device.gpuInfo(k.dev_idx);
            const simd_per_cu: u32 = @max(@as(u32, 1), gpu.simd_per_cu);
            const cu_count: u32 = if (gpu.simd_count > 0) @max(@as(u32, 1), gpu.simd_count / simd_per_cu) else 72;
            const grid_x: u32 = mat.rows / 16;
            const prefer_sk4_m1 = (k.gemv_plain8_sk4_m1 != null) and (grid_x >= cu_count * 3);
            if (mat.rows >= 32768 and k.gemv_plain8_u4_m1 != null) {
                kd = k.gemv_plain8_u4_m1.?;
                block = .{ 32, 1, 1 };
            } else if (prefer_sk4_m1) {
                kd = k.gemv_plain8_sk4_m1.?;
                block = .{ 128, 1, 1 };
            } else if (mat.cols >= 512 and k.gemv_plain8_sk8_m1 != null) {
                kd = k.gemv_plain8_sk8_m1.?;
                block = .{ 256, 1, 1 };
            } else if (k.gemv_plain8_sk4_m1 != null) {
                kd = k.gemv_plain8_sk4_m1.?;
                block = .{ 128, 1, 1 };
            } else if (k.gemv_plain8_u4_m1) |u4_k| {
                kd = u4_k;
                block = .{ 32, 1, 1 };
            } else if (k.gemv_plain8_sk8_m1) |sk8_k| {
                kd = sk8_k;
                block = .{ 256, 1, 1 };
            } else {
                kd = k.gemv_plain8;
                block = .{ 32, 1, 1 };
            }
            grid = .{ mat.rows / 16, 1, 1 };
        } else if (k.is_rdna3 and p8_fast_ok and mc >= 2 and mc <= 16 and (k.gemv_plain8_wmma_m16_sk8 != null or k.gemv_plain8_wmma_m16_sk4 != null)) {
            if (k.gemv_plain8_wmma_m16_sk8) |sk8| {
                kd = sk8;
                grid = .{ mat.rows / 16, (mc + 15) / 16, 1 };
                block = .{ 256, 1, 1 };
            } else {
                kd = k.gemv_plain8_wmma_m16_sk4.?;
                grid = .{ mat.rows / 16, (mc + 15) / 16, 1 };
                block = .{ 128, 1, 1 };
            }
        } else if (p8_fast_ok and mc >= 2 and mc <= 15 and (k.gemv_plain8_sk4_m4 != null or k.gemv_plain8_sk4_m8 != null)) {
            if (mc <= 4 and k.gemv_plain8_sk4_m4 != null) {
                kd = k.gemv_plain8_sk4_m4.?;
                grid = .{ mat.rows / 16, (mc + 3) / 4, 1 };
                block = .{ 128, 1, 1 };
            } else if (k.gemv_plain8_sk4_m8 != null) {
                kd = k.gemv_plain8_sk4_m8.?;
                grid = .{ mat.rows / 16, (mc + 7) / 8, 1 };
                block = .{ 128, 1, 1 };
            } else {
                kd = k.gemv_plain8_sk4_m4.?;
                grid = .{ mat.rows / 16, (mc + 3) / 4, 1 };
                block = .{ 128, 1, 1 };
            }
        } else {
            const is_v6_dense_cid = (mat.uniform_cid == 2 or mat.uniform_cid == 5 or mat.uniform_cid == 6 or
                mat.uniform_cid == 9 or mat.uniform_cid == 10 or
                mat.uniform_cid == 17 or mat.uniform_cid == 18 or mat.uniform_cid == 38);
            const aos_exp_kd: ?hal.KernelDesc = switch (mat.uniform_cid) {
                5 => k.gemv_dense_sk16_aos_exp_c5,
                6 => k.gemv_dense_sk16_aos_exp_c6,
                9 => k.gemv_dense_sk16_aos_exp_c9,
                17 => k.gemv_dense_sk16_aos_exp_c17,
                38 => k.gemv_dense_sk16_aos_exp_c38,
                else => null,
            };
            const use_dense_sk16_aos_exp = use_gemv and k.is_metal and !is_soa and
                aos_exp_kd != null and
                mat.blk_k == 64 and
                (mat.rows & 15) == 0 and (mat.cols & 63) == 0 and
                (args.x_i8_va & 7) == 0 and (x_stride & 7) == 0;
            const aos_magic_kd: ?hal.KernelDesc = switch (mat.uniform_cid) {
                2 => k.gemv_dense_sk16_aos_c2,
                5 => k.gemv_dense_sk16_aos_c5,
                6 => k.gemv_dense_sk16_aos_c6,
                9 => k.gemv_dense_sk16_aos_c9,
                17 => k.gemv_dense_sk16_aos_c17,
                18 => k.gemv_dense_sk16_aos_c18,
                38 => k.gemv_dense_sk16_aos_c38,
                else => null,
            };
            const use_dense_sk16_aos_magic = use_gemv and k.is_metal and !is_soa and
                aos_magic_kd != null and
                mat.blk_k == 0 and
                (mat.rows & 63) == 0 and (mat.cols & 15) == 0 and
                (args.x_i8_va & 7) == 0 and (x_stride & 7) == 0;
            const use_dense_sk16_soa = use_gemv and k.is_metal and is_soa and
                (mat.uniform_cid == 5 or mat.uniform_cid == 6 or mat.uniform_cid == 17) and
                k.gemv_dense_sk16_soa_fma != null and
                (mat.blk_k == 0 or mat.blk_k == 32 or mat.blk_k == 64) and
                (mat.rows & 15) == 0 and (mat.cols & 15) == 0 and
                (args.x_i8_va & 7) == 0 and (x_stride & 7) == 0;
            const use_dense_sk8 = use_gemv and k.is_metal and is_v6_dense_cid and
                k.gemv_dense_sk8 != null and
                (mat.blk_k == 0 or mat.blk_k == 32 or mat.blk_k == 64) and
                (mat.rows & 15) == 0 and (mat.cols & 15) == 0;
            const use_nax_dense_bk128 = !use_gemv and k.is_metal and is_v6_dense_cid and
                k.gemm_dense_nax_64x64_bk128 != null and
                !is_soa and mat.blk_k == 0 and
                (mat.rows & 63) == 0 and (mat.cols & 127) == 0 and
                (x_stride & 15) == 0 and
                (args.x_i8_va & 15) == 0 and (mat.codes_va & 3) == 0;
            const use_nax_dense_bk64_exp = !use_gemv and k.is_metal and is_v6_dense_cid and
                k.gemm_dense_nax_64x64_bk64_exp != null and
                mat.blk_k == 64 and mat.exp_u4_va != 0 and
                (mat.rows & 63) == 0 and (mat.cols & 63) == 0 and
                (x_stride & 15) == 0 and
                (args.x_i8_va & 15) == 0 and (mat.codes_va & 3) == 0;
            const use_nax_p8 = !use_gemv and k.is_metal and
                mat.uniform_cid == abi.HIX2_HI2V7_CID_PLAIN8 and
                k.gemm_plain8_nax_32x64 != null and
                (mat.flags & abi.HIX2_HI2V7_FLAG_SOA) == 0 and
                mat.blk_k == 0 and
                (mat.rows & 63) == 0 and (mat.cols & 63) == 0 and
                (x_stride & 15) == 0 and
                (args.x_i8_va & 15) == 0 and (mat.codes_va & 15) == 0;
            const use_nax_64 = use_nax_p8 and
                k.gemm_plain8_nax_64x64 != null and
                mc >= 64 and
                (mat.cols & 127) == 0;
            kd = if (use_dense_sk16_aos_exp)
                aos_exp_kd.?
            else if (use_dense_sk16_aos_magic)
                aos_magic_kd.?
            else if (use_dense_sk16_soa)
                k.gemv_dense_sk16_soa_fma.?
            else if (use_dense_sk8)
                k.gemv_dense_sk8.?
            else if (use_gemv) switch (mat.uniform_cid) {
                2, 5, 6, 9, 10 => k.gemv_v6_tri,
                17, 18, 38 => k.gemv_v6_p3sum,
                abi.HIX2_HI2V7_CID_PLAIN8 => k.gemv_plain8,
                hi2_v7.V7_W4NL_PERM_CODE_ID => k.gemv_w4nl_perm,
                hi2_v7.V7_MXFP_E2M1_K2_CODE_ID => k.gemv_mxfp_e2m1_k2,
                hi2_v7.V7_MXFP_E2M1_K3_CODE_ID => k.gemv_mxfp_e2m1_k3,
                hi2_v7.V7_DRAFT_U2_CODE_ID => k.gemv_draft_u2,
                else => return error.UnsupportedHi2V7Codec,
            } else if (use_nax_dense_bk128)
                k.gemm_dense_nax_64x64_bk128.?
            else if (use_nax_dense_bk64_exp)
                k.gemm_dense_nax_64x64_bk64_exp.?
            else if (use_nax_64)
                k.gemm_plain8_nax_64x64.?
            else if (use_nax_p8)
                k.gemm_plain8_nax_32x64.?
            else switch (mat.uniform_cid) {
                2, 5, 6, 9, 10 => k.gemm_v6_tri,
                17, 18, 38 => k.gemm_v6_p3sum,
                abi.HIX2_HI2V7_CID_PLAIN8 => k.gemm_plain8,
                hi2_v7.V7_W4NL_PERM_CODE_ID => k.gemm_w4nl_perm,
                hi2_v7.V7_MXFP_E2M1_K2_CODE_ID => k.gemm_mxfp_e2m1_k2,
                hi2_v7.V7_MXFP_E2M1_K3_CODE_ID => k.gemm_mxfp_e2m1_k3,
                else => return error.UnsupportedHi2V7Codec,
            };

            if (use_dense_sk16_aos_magic) {
                const rpt: u32 = if (mat.uniform_cid == 2 or mat.uniform_cid == 17) 4 else 2;
                const n_rt: u32 = mat.rows / 16;
                grid = .{ n_rt / rpt, mc, 1 };
                block = .{ 512, 1, 1 };
            } else if (use_dense_sk16_aos_exp or use_dense_sk16_soa) {
                grid = .{ mat.rows / 16, mc, 1 };
                block = .{ 512, 1, 1 };
            } else if (use_dense_sk8) {
                grid = .{ mat.rows / 16, mc, 1 };
                block = .{ 256, 1, 1 };
            } else if (use_gemv) {
                grid = .{ mat.rows / 16, mc, 1 };
                block = if (k.is_metal and mat.uniform_cid == abi.HIX2_HI2V7_CID_PLAIN8)
                    .{ if (mat.rows >= 8192) 64 else if (mat.rows >= 4096 or mat.cols >= 6144) 128 else 256, 1, 1 }
                else
                    .{ 32, 1, 1 };
            } else if (use_nax_dense_bk128 or use_nax_dense_bk64_exp) {
                grid = .{ (mat.rows + 63) / 64, (mc + 63) / 64, 1 };
                block = .{ 256, 1, 1 };
            } else if (use_nax_64) {
                grid = .{ (mat.rows + 63) / 64, (mc + 63) / 64, 1 };
                block = .{ 128, 1, 1 };
            } else if (use_nax_p8) {
                grid = .{ (mat.rows + 63) / 64, (mc + 31) / 32, 1 };
                block = .{ 128, 1, 1 };
            } else if (k.is_metal) {
                grid = .{ (mat.rows + 31) / 32, (mc + 15) / 16, 1 };
                block = .{ 128, 1, 1 };
            } else {
                grid = .{ mat.rows / 16, (mc + 3) / 4, 1 };
                block = .{ 32, 1, 1 };
            }
        }

        try device.submitKernelEx(q, kd, grid, block, 0, std.mem.asBytes(&args), null, opts);

        if (unrot_k_opt) |unrot_k| {
            const tiles_out = mc * (mat.rows >> 7);
            const u_args = Hix2V6UnrotOut128Args{
                .in_va = mm_out_va,
                .out_va = mm_out_va,
                // Under `OUTER_SVH`, `uploadHi2V7Blob` zeroes scales in the matmul descriptor and
                // supplies the combined post-unrotation scales here; otherwise matmul already applied them.
                .row_scale_va = mat.post_unrot_scale_va,
                .m_tokens = mc,
                .n_cols = mat.rows,
                .row_off = mat.row_off,
                .seed = mat.row_seed,
                .is_f32 = if (eff_out_f32) 1 else 0,
                .out_stride = mm_out_stride,
            };
            try device.submitKernelEx(q, unrot_k, .{ (tiles_out + 1) / 2, 1, 1 }, .{ 64, 1, 1 }, 0, std.mem.asBytes(&u_args), null, opts);
        }

        if (cvt_k_opt) |cvt_k| {
            const cvt_args = abi.Hix2Ds41SafeScaleF32ToF16Args{
                .src_va = f32_scratch_va,
                .dst_va = out_va + @as(u64, m0) * out_stride * @sizeOf(u16),
                .m_tokens = mc,
                .row_elems = mat.rows,
                // Preserve exact IEEE round-to-nearest f32->f16 without rescaling in-range values.
                .max_abs_target = std.math.inf(f32),
                .pad0 = 0,
            };
            try device.submitKernelEx(q, cvt_k, .{ mc, 1, 1 }, .{ 256, 1, 1 }, 0, std.mem.asBytes(&cvt_args), null, opts);
        }
    }
}

/// Scratch device buffers for opt-in two-pass `HI2 v7 -> decode_to_i4_g32 -> w4a4_prefill`
/// (strictly gated on `HIX2_W4A4_PREFILL=1`, default OFF).
pub const W4a4Scratch = struct {
    wq_va: u64, // uint32[rows, cols / 8] (16B-aligned)
    ws_va: u64, // uint16[rows, cols / 32]
    sumq_va: u64, // int16[rows, cols / 32]
    aq_va: u64, // uint32[m_tokens, cols / 8]
    sa_va: u64, // float[m_tokens, cols / 32]
    zp_va: u64, // float[m_tokens, cols / 32]
    x_i8_va: u64, // int8[m_tokens, cols]
    x_sc_va: u64, // float[m_tokens]
    x_clean_va: u64 = 0, // f16[m_tokens, cols] required when mat.k_out > 0 (must != x_raw_va)
    f32_scratch_va: u64 = 0, // optional for OUTER_SVH + rot_out==128 + !out_f32
    f32_scratch_bytes: usize = 0,
};

/// Returns true iff opt-in `HIX2_W4A4_PREFILL=1` is enabled and `mat` satisfies W4A4 constraints.
/// A8 (`sdot4`/`wmma_iu8`) remains the default when `w4a4_enabled == false`.
pub fn shouldUseW4a4Prefill(mat: Hi2V7Mat, m_tokens: u32, w4a4_enabled: bool) bool {
    if (!w4a4_enabled) return false;
    if (m_tokens < 4) return false;
    if (!isGpuDirectCodec(mat.uniform_cid)) return false;
    if ((mat.flags & abi.HIX2_HI2V7_FLAG_HAS_CB3) != 0) return false;
    if (mat.rows == 0 or (mat.rows % 16) != 0) return false;
    if (mat.cols == 0 or (mat.cols % 64) != 0) return false;
    return true;
}

/// Opt-in two-pass `HI2 v7 -> decode_to_i4_g32 -> w4a4_prefill` dispatch (`K_out`-protected).
/// Strictly default OFF — callers must gate on `util.env.getW4A4Prefill()`.
/// When `mat.k_out > 0`, zeroes Tier-1 `out_idx` columns into `scratch.x_clean_va` before FWHT +
/// `pack_act_i8_to_i4`, then restores `sum_j x_raw[m, out_idx[j]] * out_w[r, j] * out_scale[r]`
/// via `hix2_v7_apply_epilogue` (which also applies `qad_scale_mult` when non-OUTER_SVH).
pub fn launchW4a4Prefill(
    device: hal.DeviceHAL,
    q: hal.QueueHandle,
    k: Hi2V7Kernels,
    mat: Hi2V7Mat,
    x_raw_va: u64,
    out_va: u64,
    scratch: W4a4Scratch,
    m_tokens: u32,
    out_stride: u32,
    x_raw_stride: u32,
    out_f32: bool,
    use_slc: bool,
    opts: hal.DispatchOpts,
) !void {
    if (m_tokens == 0) return;
    if (k.is_metal) return error.UnsupportedW4a4Backend;
    if (!isGpuDirectCodec(mat.uniform_cid)) return error.UnsupportedHi2V7Codec;
    if ((mat.uniform_cid == 17 or mat.uniform_cid == 18 or mat.uniform_cid == 38) and
        (mat.flags & abi.HIX2_HI2V7_FLAG_HAS_CB3) != 0)
    {
        return error.UnsupportedHi2V7Cb3;
    }
    if (mat.rows == 0 or (mat.rows % 16) != 0 or mat.cols == 0 or (mat.cols % 64) != 0) {
        return error.InvalidHi2V7Shape;
    }
    if (x_raw_stride != mat.cols) return error.UnsupportedHi2V7Stride;
    if ((scratch.wq_va & 15) != 0) return error.UnalignedW4a4Buffer;

    const outer_svh = (mat.flags & abi.HIX2_HI2V7_FLAG_OUTER_SVH) != 0;
    try validateRotOut(mat.rot_out, mat.rows, mat.k_out, outer_svh, mat.uniform_cid);
    const outer_svh_post_unrot = (mat.rot_out == 128 and outer_svh);
    if (outer_svh_post_unrot and mat.post_unrot_scale_va == 0) {
        return error.MissingOuterSvhRowScale;
    }

    const decode_i4_k = k.decode_to_i4_g32 orelse return error.MissingHi2V7Kernels;
    const pack_act_k = k.w4a4_pack_act orelse return error.MissingW4a4Kernels;
    const gemm_k = k.w4a4_gemm_64x128 orelse return error.MissingW4a4Kernels;
    const strip_k_opt: ?hal.KernelDesc = if (mat.k_out > 0) blk: {
        if (scratch.x_clean_va == 0 or scratch.x_clean_va == x_raw_va) return error.MissingHi2V7CleanScratch;
        break :blk k.strip_outliers orelse return error.MissingHi2V7Kernels;
    } else null;

    const need_epilogue = (!outer_svh_post_unrot) and (mat.qad_scale_mult_va != 0 or mat.k_out > 0);
    // Keep GEMM output in FP32 whenever apply_epilogue or OUTER_SVH unrotation follows,
    // so large finite row scales followed by small QAD multipliers or outlier residuals
    // cannot overflow an intermediate FP16 buffer before final conversion.
    const use_f32_scratch = !out_f32 and (outer_svh_post_unrot or need_epilogue);
    const unrot_k_opt: ?hal.KernelDesc = if (mat.rot_out == 128)
        k.unrot_out_128 orelse return error.MissingHi2V7Kernels
    else
        null;
    const cvt_k_opt: ?hal.KernelDesc = if (use_f32_scratch) blk: {
        if (out_stride != mat.rows) return error.UnsupportedHi2V7Stride;
        const min_bytes = @as(usize, mat.rows) * @sizeOf(f32);
        if (scratch.f32_scratch_va == 0 or scratch.f32_scratch_bytes < min_bytes) return error.MissingHi2V7F32Scratch;
        break :blk k.f32_to_f16 orelse return error.MissingHi2V7Kernels;
    } else null;

    const groups: u32 = mat.cols >> 5;
    const k_words: u32 = mat.cols >> 3;

    // Decode weights once across all token chunks.
    const dec_args = abi.Hix2Hi2V7DecodeI4Args{
        .desc_va = mat.desc_va,
        .wq_va = scratch.wq_va,
        .ws_va = scratch.ws_va,
        .sumq_va = scratch.sumq_va,
        .r0 = 0,
        .ns = mat.rows,
        .flags = if (use_slc) abi.HIX2_HI2V7_USE_SLC_BIT else 0,
        ._pad0 = 0,
    };
    try device.submitKernelEx(q, decode_i4_k, .{ mat.rows / 16, groups, 1 }, .{ 32, 1, 1 }, 0, std.mem.asBytes(&dec_args), null, opts);

    const eff_out_f32 = out_f32 or use_f32_scratch;
    const out_elem_bytes: u64 = if (out_f32) 4 else 2;
    const max_chunk: u32 = if (use_f32_scratch)
        @intCast(@min(@as(usize, m_tokens), scratch.f32_scratch_bytes / (@as(usize, mat.rows) * @sizeOf(f32))))
    else
        m_tokens;

    // For draft_u2, row_scale is unused; for OUTER_SVH+rot_out=128, row_scale applies post-unrot.
    const gemm_rs_va: u64 = if (!outer_svh_post_unrot and mat.uniform_cid != hi2_v7.V7_DRAFT_U2_CODE_ID)
        mat.row_scale_va
    else
        0;
    var gemm_flags: u32 = 0;
    if (gemm_rs_va != 0) gemm_flags |= abi.HIX2_W4A4_FLAG_APPLY_RS;
    if (eff_out_f32) gemm_flags |= abi.HIX2_W4A4_FLAG_OUT_F32;

    var m0: u32 = 0;
    while (m0 < m_tokens) : (m0 += max_chunk) {
        const mc: u32 = @min(max_chunk, m_tokens - m0);
        const x_raw_chunk = x_raw_va + @as(u64, m0) * x_raw_stride * @sizeOf(u16);
        const x_clean_chunk = if (mat.k_out > 0) scratch.x_clean_va + @as(u64, m0) * mat.cols * @sizeOf(u16) else 0;
        const x_i8_chunk = scratch.x_i8_va + @as(u64, m0) * mat.cols;
        const x_sc_chunk = scratch.x_sc_va + @as(u64, m0) * @sizeOf(f32);
        const aq_chunk = scratch.aq_va + @as(u64, m0) * k_words * @sizeOf(u32);
        const sa_chunk = scratch.sa_va + @as(u64, m0) * groups * @sizeOf(f32);
        const zp_chunk = scratch.zp_va + @as(u64, m0) * groups * @sizeOf(f32);
        const mm_out_va = if (use_f32_scratch) scratch.f32_scratch_va else out_va + @as(u64, m0) * out_stride * out_elem_bytes;
        const mm_out_stride = if (use_f32_scratch) mat.rows else out_stride;

        if (strip_k_opt) |strip_k| {
            const strip_args = abi.Hix2Hi2V7StripOutliersArgs{
                .x_raw_va = x_raw_chunk,
                .x_clean_va = x_clean_chunk,
                .out_vals_va = 0,
                .desc_va = mat.desc_va,
                .m_tokens = mc,
                .x_raw_stride = x_raw_stride,
                .flags = 0,
                ._pad0 = 0,
            };
            try device.submitKernelEx(q, strip_k, .{ (mat.cols + 255) / 256, mc, 1 }, .{ 256, 1, 1 }, 0, std.mem.asBytes(&strip_args), null, opts);
        }

        const fwht_src = if (mat.k_out > 0) x_clean_chunk else x_raw_chunk;
        try launchFwhtQuantI8(device, q, k, fwht_src, mat.inv_col_scale_va, x_i8_chunk, x_sc_chunk, mc, mat.cols, mat.rot_in, mat.col_seed, opts);

        const pack_args = abi.Hix2W4a4PackActArgs{
            .x_i8_va = x_i8_chunk,
            .x_sc_va = x_sc_chunk,
            .aq_va = aq_chunk,
            .sa_va = sa_chunk,
            .zp_va = zp_chunk,
            .m_tokens = mc,
            .k_cols = mat.cols,
        };
        try device.submitKernelEx(q, pack_act_k, .{ mc, (mat.cols + 255) / 256, 1 }, .{ 256, 1, 1 }, 0, std.mem.asBytes(&pack_args), null, opts);

        const gemm_args = abi.Hix2W4a4GemmArgs{
            .aq_va = aq_chunk,
            .sa_va = sa_chunk,
            .zp_va = zp_chunk,
            .wq_va = scratch.wq_va,
            .ws_va = scratch.ws_va,
            .sumq_va = scratch.sumq_va,
            .row_scale_va = gemm_rs_va,
            .out_va = mm_out_va,
            .M = mc,
            .ns = mat.rows,
            .K = mat.cols,
            .out_stride = mm_out_stride,
            .flags = gemm_flags,
            .pad0 = 0,
        };
        try device.submitKernelEx(q, gemm_k, .{ (mat.rows + 127) / 128, (mc + 63) / 64, 1 }, .{ 256, 1, 1 }, 0, std.mem.asBytes(&gemm_args), null, opts);

        if (need_epilogue) {
            const ep_args = abi.Hix2Hi2V7EpilogueArgs{
                .x_raw_va = x_raw_va + @as(u64, m0) * x_raw_stride * @sizeOf(u16),
                .desc_va = mat.desc_va,
                .inout_va = mm_out_va,
                .m_tokens = mc,
                .out_stride = mm_out_stride,
                .x_raw_stride = x_raw_stride,
                .flags = if (eff_out_f32) abi.HIX2_HI2V7_OUT_F32_BIT else 0,
            };
            try device.submitKernelEx(q, k.apply_epilogue, .{ (mat.rows + 31) / 32, mc, 1 }, .{ 32, 1, 1 }, 0, std.mem.asBytes(&ep_args), null, opts);
        }

        if (unrot_k_opt) |unrot_k| {
            const tiles_out = mc * (mat.rows >> 7);
            const u_args = Hix2V6UnrotOut128Args{
                .in_va = mm_out_va,
                .out_va = mm_out_va,
                .row_scale_va = mat.post_unrot_scale_va,
                .m_tokens = mc,
                .n_cols = mat.rows,
                .row_off = mat.row_off,
                .seed = mat.row_seed,
                .is_f32 = if (eff_out_f32) 1 else 0,
                .out_stride = mm_out_stride,
            };
            try device.submitKernelEx(q, unrot_k, .{ (tiles_out + 1) / 2, 1, 1 }, .{ 64, 1, 1 }, 0, std.mem.asBytes(&u_args), null, opts);
        }

        if (cvt_k_opt) |cvt_k| {
            const cvt_args = abi.Hix2Ds41SafeScaleF32ToF16Args{
                .src_va = scratch.f32_scratch_va,
                .dst_va = out_va + @as(u64, m0) * out_stride * @sizeOf(u16),
                .m_tokens = mc,
                .row_elems = mat.rows,
                .max_abs_target = std.math.inf(f32),
                .pad0 = 0,
            };
            try device.submitKernelEx(q, cvt_k, .{ mc, 1, 1 }, .{ 256, 1, 1 }, 0, std.mem.asBytes(&cvt_args), null, opts);
        }
    }
}

/// Allocates temporary scratch for opt-in `HIX2_W4A4_PREFILL=1` dispatch from `launchMatmulWithScratch`,
/// runs `launchW4a4Prefill`, waits for completion before freeing scratch, and returns `false` if scratch
/// or signal allocation fails so the caller falls back cleanly to A8.
fn tryLaunchW4a4TempScratch(
    device: hal.DeviceHAL,
    q: hal.QueueHandle,
    k: Hi2V7Kernels,
    mat: Hi2V7Mat,
    x_raw_va: u64,
    out_va: u64,
    f32_scratch_va: u64,
    f32_scratch_bytes: usize,
    m_tokens: u32,
    out_stride: u32,
    x_raw_stride: u32,
    out_f32: bool,
    need_f32_scratch: bool,
    use_slc: bool,
    opts: hal.DispatchOpts,
) !bool {
    if (device.isCapturingQueue(q)) return false;
    const groups: usize = mat.cols >> 5;
    const k_words: usize = mat.cols >> 3;
    const rows: usize = mat.rows;
    const m: usize = m_tokens;
    const align_up = struct {
        fn f(n: usize) usize {
            return std.mem.alignForward(usize, n, 256);
        }
    }.f;

    var total: usize = 0;
    const wq_off = total;
    total += align_up(rows * k_words * @sizeOf(u32));
    const ws_off = total;
    total += align_up(rows * groups * @sizeOf(u16));
    const sumq_off = total;
    total += align_up(rows * groups * @sizeOf(i16));
    const aq_off = total;
    total += align_up(m * k_words * @sizeOf(u32));
    const sa_off = total;
    total += align_up(m * groups * @sizeOf(f32));
    const zp_off = total;
    total += align_up(m * groups * @sizeOf(f32));
    const xi8_off = total;
    total += align_up(m * mat.cols);
    const xsc_off = total;
    total += align_up(m * @sizeOf(f32));
    const xclean_off = total;
    if (mat.k_out > 0) total += align_up(m * mat.cols * @sizeOf(u16));
    const min_f32_bytes = rows * @sizeOf(f32);
    const alloc_f32 = need_f32_scratch and (f32_scratch_va == 0 or f32_scratch_bytes < min_f32_bytes);
    const f32_off = total;
    const f32_alloc_bytes = if (alloc_f32) align_up(m * min_f32_bytes) else 0;
    total += f32_alloc_bytes;

    const tmp_buf = device.allocMem(k.dev_idx, total, .device_cached) catch return false;
    var sig = device.allocSignal(k.dev_idx) catch {
        device.freeMem(tmp_buf);
        return false;
    };
    defer device.freeMem(tmp_buf);
    defer device.freeSignal(k.dev_idx, sig);

    const scratch = W4a4Scratch{
        .wq_va = tmp_buf.va + wq_off,
        .ws_va = tmp_buf.va + ws_off,
        .sumq_va = tmp_buf.va + sumq_off,
        .aq_va = tmp_buf.va + aq_off,
        .sa_va = tmp_buf.va + sa_off,
        .zp_va = tmp_buf.va + zp_off,
        .x_i8_va = tmp_buf.va + xi8_off,
        .x_sc_va = tmp_buf.va + xsc_off,
        .x_clean_va = if (mat.k_out > 0) tmp_buf.va + xclean_off else 0,
        .f32_scratch_va = if (alloc_f32) tmp_buf.va + f32_off else f32_scratch_va,
        .f32_scratch_bytes = if (alloc_f32) f32_alloc_bytes else f32_scratch_bytes,
    };

    try launchW4a4Prefill(device, q, k, mat, x_raw_va, out_va, scratch, m_tokens, out_stride, x_raw_stride, out_f32, use_slc, opts);
    try device.submitBarrier(q, &.{}, &sig);
    try device.waitSignal(q, &sig, 30_000_000_000);
    return true;
}

/// Optional scratch-supplied dispatcher used by unit tests and callers with pre-allocated W4A4 scratch.
pub fn launchMatmulOrW4a4(
    device: hal.DeviceHAL,
    q: hal.QueueHandle,
    k: Hi2V7Kernels,
    mat: Hi2V7Mat,
    x_i8_va: u64,
    x_sc_va: u64,
    x_raw_va: u64,
    out_va: u64,
    f32_scratch_va: u64,
    f32_scratch_bytes: usize,
    w4a4_enabled: bool,
    w4a4_scratch: ?W4a4Scratch,
    m_tokens: u32,
    out_stride: u32,
    x_stride: u32,
    x_raw_stride: u32,
    out_f32: bool,
    x_raw_f32: bool,
    use_slc: bool,
    opts: hal.DispatchOpts,
) !void {
    if (w4a4_enabled and !k.is_metal and !x_raw_f32 and x_raw_va != 0 and
        x_stride == mat.cols and x_raw_stride == mat.cols and
        shouldUseW4a4Prefill(mat, m_tokens, true) and
        k.decode_to_i4_g32 != null and k.w4a4_pack_act != null and k.w4a4_gemm_64x128 != null and
        (mat.k_out == 0 or k.strip_outliers != null))
    {
        if (w4a4_scratch) |sc| {
            try launchW4a4Prefill(device, q, k, mat, x_raw_va, out_va, sc, m_tokens, out_stride, x_raw_stride, out_f32, use_slc, opts);
            return;
        }
    }
    try launchMatmulWithScratch(
        device,
        q,
        k,
        mat,
        x_i8_va,
        x_sc_va,
        x_raw_va,
        out_va,
        f32_scratch_va,
        f32_scratch_bytes,
        m_tokens,
        out_stride,
        x_stride,
        x_raw_stride,
        out_f32,
        x_raw_f32,
        use_slc,
        opts,
    );
}

// ---------------------------------------------------------------------------
// Host unit tests
// ---------------------------------------------------------------------------

const TestFakeHal = struct {
    mem: []u8,
    submit_count: usize = 0,
    last_matmul_args: ?abi.Hix2Hi2V7MatmulArgs = null,
    last_unrot_args: ?Hix2V6UnrotOut128Args = null,
    last_cvt_args: ?abi.Hix2Ds41SafeScaleF32ToF16Args = null,
    last_decode_i4_args: ?abi.Hix2Hi2V7DecodeI4Args = null,
    last_strip_args: ?abi.Hix2Hi2V7StripOutliersArgs = null,
    last_w4a4_gemm_args: ?abi.Hix2W4a4GemmArgs = null,
    last_epilogue_args: ?abi.Hix2Hi2V7EpilogueArgs = null,
    is_capturing: bool = false,
    alloc_calls: usize = 0,
    fake_simd_count: u32 = 144,
    fake_simd_per_cu: u32 = 2,
    order_log: [16]u8 = @splat(0),
    order_len: usize = 0,

    fn copyH2D(ctx: *anyopaque, buf: hal.GpuBuf, offset: usize, src: []const u8) hal.Error!void {
        const self: *TestFakeHal = @ptrCast(@alignCast(ctx));
        _ = buf;
        if (offset + src.len > self.mem.len) return error.OutOfMemory;
        @memcpy(self.mem[offset..][0..src.len], src);
    }

    fn gfxTarget(_: *anyopaque, _: u32) u32 {
        return 100300;
    }

    fn initDevices(_: *anyopaque, _: []const u32) hal.Error!hal.TopologyInfo {
        unreachable;
    }
    fn deinit(_: *anyopaque) void {}
    fn allocMem(ctx: *anyopaque, _: u32, _: usize, _: hal.MemKind) hal.Error!hal.GpuBuf {
        const self: *TestFakeHal = @ptrCast(@alignCast(ctx));
        self.alloc_calls += 1;
        return error.OutOfMemory;
    }
    fn importDmabuf(_: *anyopaque, _: u32, _: i32, _: usize) hal.Error!hal.GpuBuf {
        unreachable;
    }
    fn freeMem(_: *anyopaque, _: hal.GpuBuf) void {}
    fn enablePeerAccess(_: *anyopaque, _: u32, _: u32, _: hal.GpuBuf) hal.Error!u64 {
        unreachable;
    }
    fn loadHsaco(_: *anyopaque, _: u32, _: []const u8) hal.Error!hal.ModuleHandle {
        unreachable;
    }
    fn getKernel(_: *anyopaque, _: hal.ModuleHandle, _: [:0]const u8) hal.Error!hal.KernelDesc {
        unreachable;
    }
    fn createQueue(_: *anyopaque, _: u32, _: hal.QueuePriority) hal.Error!hal.QueueHandle {
        unreachable;
    }
    fn destroyQueue(_: *anyopaque, _: hal.QueueHandle) void {}
    fn submitKernel(_: *anyopaque, _: hal.QueueHandle, _: hal.KernelDesc, _: [3]u32, _: [3]u32, _: u32, _: []const u8, _: ?*hal.Signal) hal.Error!void {
        unreachable;
    }
    fn submitKernelEx(ctx: *anyopaque, _: hal.QueueHandle, kd: hal.KernelDesc, _: [3]u32, _: [3]u32, _: u32, kernarg_bytes: []const u8, _: ?*hal.Signal, _: hal.DispatchOpts) hal.Error!void {
        const self: *TestFakeHal = @ptrCast(@alignCast(ctx));
        self.submit_count += 1;
        if (self.order_len < self.order_log.len) {
            self.order_log[self.order_len] = @truncate(kd.symbol_ptr);
            self.order_len += 1;
        }
        if (kernarg_bytes.len == @sizeOf(abi.Hix2Hi2V7MatmulArgs)) {
            var a: abi.Hix2Hi2V7MatmulArgs = undefined;
            @memcpy(std.mem.asBytes(&a), kernarg_bytes);
            self.last_matmul_args = a;
        } else if (kernarg_bytes.len == @sizeOf(abi.Hix2Hi2V7DecodeI4Args) and kd.symbol_ptr == 11) {
            var d: abi.Hix2Hi2V7DecodeI4Args = undefined;
            @memcpy(std.mem.asBytes(&d), kernarg_bytes);
            self.last_decode_i4_args = d;
        } else if (kernarg_bytes.len == @sizeOf(abi.Hix2Hi2V7StripOutliersArgs) and kd.symbol_ptr == 12) {
            var s: abi.Hix2Hi2V7StripOutliersArgs = undefined;
            @memcpy(std.mem.asBytes(&s), kernarg_bytes);
            self.last_strip_args = s;
        } else if (kernarg_bytes.len == @sizeOf(abi.Hix2W4a4GemmArgs)) {
            var g: abi.Hix2W4a4GemmArgs = undefined;
            @memcpy(std.mem.asBytes(&g), kernarg_bytes);
            self.last_w4a4_gemm_args = g;
        } else if (kernarg_bytes.len == @sizeOf(abi.Hix2Hi2V7EpilogueArgs)) {
            var e: abi.Hix2Hi2V7EpilogueArgs = undefined;
            @memcpy(std.mem.asBytes(&e), kernarg_bytes);
            self.last_epilogue_args = e;
        } else if (kernarg_bytes.len == @sizeOf(Hix2V6UnrotOut128Args) and kd.symbol_ptr != 13 and kd.symbol_ptr != 15) {
            var u: Hix2V6UnrotOut128Args = undefined;
            @memcpy(std.mem.asBytes(&u), kernarg_bytes);
            self.last_unrot_args = u;
        } else if (kernarg_bytes.len == @sizeOf(abi.Hix2Ds41SafeScaleF32ToF16Args)) {
            var cv: abi.Hix2Ds41SafeScaleF32ToF16Args = undefined;
            @memcpy(std.mem.asBytes(&cv), kernarg_bytes);
            self.last_cvt_args = cv;
        }
    }
    fn flushQueue(_: *anyopaque, _: hal.QueueHandle) void {}
    fn submitBarrier(_: *anyopaque, _: hal.QueueHandle, _: []const hal.Signal, _: ?*hal.Signal) hal.Error!void {
        unreachable;
    }
    fn waitSignal(_: *anyopaque, _: hal.QueueHandle, _: *hal.Signal, _: u64) hal.Error!void {
        unreachable;
    }
    fn pollSignal(_: *anyopaque, _: *const hal.Signal) bool {
        unreachable;
    }
    fn submitCopyAsync(_: *anyopaque, _: hal.QueueHandle, _: u64, _: u64, _: usize, _: ?*hal.Signal) hal.Error!void {
        unreachable;
    }
    fn submitCopyBatchAsync(_: *anyopaque, _: hal.QueueHandle, _: u64, _: u64, _: u32, _: ?*hal.Signal) hal.Error!void {
        unreachable;
    }
    fn copyD2H(_: *anyopaque, _: []u8, _: hal.GpuBuf, _: usize) hal.Error!void {
        unreachable;
    }
    fn allocSignal(_: *anyopaque, _: u32) hal.Error!hal.Signal {
        unreachable;
    }
    fn freeSignal(_: *anyopaque, _: u32, _: hal.Signal) void {}
    fn simdCount(ctx: *anyopaque, _: u32) u32 {
        const self: *TestFakeHal = @ptrCast(@alignCast(ctx));
        return self.fake_simd_count;
    }
    fn gpuInfo(ctx: *anyopaque, dev: u32) hal.GpuInfo {
        const self: *TestFakeHal = @ptrCast(@alignCast(ctx));
        return .{
            .dev_idx = dev,
            .gpu_id = dev,
            .drm_render_minor = 0,
            .simd_count = self.fake_simd_count,
            .gfx_target = 100300,
            .simd_per_cu = self.fake_simd_per_cu,
        };
    }
    fn beginGraphCapture(_: *anyopaque, _: hal.QueueHandle, _: *hal.AqlGraph) hal.Error!void {
        unreachable;
    }
    fn endGraphCapture(_: *anyopaque, _: hal.QueueHandle) hal.Error!void {
        unreachable;
    }
    fn isCapturingQueue(ctx: *anyopaque, _: hal.QueueHandle) bool {
        const self: *TestFakeHal = @ptrCast(@alignCast(ctx));
        return self.is_capturing;
    }
    fn replayGraph(_: *anyopaque, _: hal.QueueHandle, _: *const hal.AqlGraph, _: ?*hal.Signal) hal.Error!void {
        unreachable;
    }

    const vtable: hal.DeviceHAL.VTable = .{
        .initDevices = initDevices,
        .deinit = deinit,
        .allocMem = allocMem,
        .importDmabuf = importDmabuf,
        .freeMem = freeMem,
        .enablePeerAccess = enablePeerAccess,
        .loadHsaco = loadHsaco,
        .getKernel = getKernel,
        .createQueue = createQueue,
        .destroyQueue = destroyQueue,
        .submitKernel = submitKernel,
        .submitKernelEx = submitKernelEx,
        .flushQueue = flushQueue,
        .submitBarrier = submitBarrier,
        .waitSignal = waitSignal,
        .pollSignal = pollSignal,
        .submitCopyAsync = submitCopyAsync,
        .submitCopyBatchAsync = submitCopyBatchAsync,
        .copyH2D = copyH2D,
        .copyD2H = copyD2H,
        .allocSignal = allocSignal,
        .freeSignal = freeSignal,
        .simdCount = simdCount,
        .gfxTarget = gfxTarget,
        .gpuInfo = gpuInfo,
        .beginGraphCapture = beginGraphCapture,
        .endGraphCapture = endGraphCapture,
        .isCapturingQueue = isCapturingQueue,
        .replayGraph = replayGraph,
    };

    fn device(self: *TestFakeHal) hal.DeviceHAL {
        return .{ .ctx = self, .vtable = &vtable };
    }
};

test "buildBlobBytes round-trips with parseBlob and uploadHi2V7Blob populates descriptor" {
    const a = std.testing.allocator;
    const rows: u32 = 16;
    const cols: u32 = 128;
    const codes = try a.alloc(u32, (cols / 16) * 32);
    defer a.free(codes);
    for (codes, 0..) |*c, i| c.* = @intCast((i * 0x1020_3041) & 0xFFFF_FFFF);

    var row_scale: [rows]f32 = undefined;
    var qad_mult: [rows]f32 = undefined;
    var exp_u4: [rows * (cols / 32) / 2]u8 = undefined;
    var out_w: [rows * 4]i8 = undefined;
    var out_scale: [rows]u16 = undefined;
    for (0..rows) |r| {
        row_scale[r] = 0.05 + @as(f32, @floatFromInt(r)) * 0.01;
        qad_mult[r] = 1.0 + @as(f32, @floatFromInt(r)) * 0.005;
        exp_u4[r * 2 + 0] = 0x21;
        exp_u4[r * 2 + 1] = 0x03;
        out_scale[r] = @bitCast(@as(f16, 0.25));
        for (0..4) |j| out_w[r * 4 + j] = @intCast(@as(i32, @intCast(j)) - 2);
    }
    const out_idx = [_]u16{ 2, 19, 64, 125 };
    const blob = try buildBlobBytes(a, .{
        .rows = rows,
        .cols = cols,
        .uniform_cid = hi2_v7.V7_W4NL_PERM_CODE_ID,
        .is_soa = false,
        .blk_k = 32,
        .codes = codes,
        .row_scale = &row_scale,
        .exp_u4 = &exp_u4,
        .out_idx = &out_idx,
        .out_w = &out_w,
        .out_scale = &out_scale,
        .w4nl_lut = hi2_v7.DEFAULT_W4NL_LUT,
    });
    defer a.free(blob);

    var backing: [64 * 1024]u8 align(256) = @splat(0);
    var fake = TestFakeHal{ .mem = &backing };
    var arena = arena_mod.VramArena.initFromBuf(.{
        .va = 0x1000_0000,
        .size = backing.len,
        .handle = 0,
        .host_ptr = null,
        .dev_idx = 0,
        .kind = .device_cached,
    });

    const mat = try uploadHi2V7Blob(fake.device(), &arena, blob, .{ .qad_scale_mult = &qad_mult }, rows, cols);
    try std.testing.expectEqual(@as(u8, hi2_v7.V7_W4NL_PERM_CODE_ID), mat.uniform_cid);
    try std.testing.expect(mat.qad_scale_mult_va != 0);
    try std.testing.expect((mat.flags & abi.HIX2_HI2V7_FLAG_HAS_QAD_SCALE_MULT) != 0);

    const desc_off: usize = @intCast(mat.desc_va - arena.buf.va);
    const desc: *const abi.Hix2Hi2V7Desc = @ptrCast(@alignCast(&backing[desc_off]));
    try std.testing.expectEqual(rows, desc.r_total);
    try std.testing.expectEqual(cols, desc.k_cols);
    try std.testing.expectEqual(mat.codes_va, desc.codes_va);
    try std.testing.expectEqual(mat.qad_scale_mult_va, desc.qad_scale_mult_va);
    try std.testing.expectEqual(hi2_v7.packLut16Words(hi2_v7.DEFAULT_W4NL_LUT), desc.w4nl_lut_words);

    // Reject bad shape, non-finite scale, and rot_out=128 with OutlierStrip.
    try std.testing.expectError(error.UnexpectedShape, uploadHi2V7Blob(fake.device(), &arena, blob, .{}, rows + 16, cols));
    var bad_qm = qad_mult;
    bad_qm[0] = std.math.nan(f32);
    try std.testing.expectError(error.NonFiniteHi2V7Scale, uploadHi2V7Blob(fake.device(), &arena, blob, .{ .qad_scale_mult = &bad_qm }, rows, cols));
    const codes_128 = try a.alloc(u32, (128 / 16) * (cols / 16) * 32);
    defer a.free(codes_128);
    @memset(codes_128, 0);
    var rs_128: [128]f32 = @splat(0.1);
    var ow_128: [128 * 4]i8 = @splat(1);
    var os_128: [128]u16 = @splat(@bitCast(@as(f16, 0.25)));
    const rot_out_strip_blob = try buildBlobBytes(a, .{
        .rows = 128,
        .cols = cols,
        .uniform_cid = hi2_v7.V7_W4NL_PERM_CODE_ID,
        .rot_out = 128,
        .codes = codes_128,
        .row_scale = &rs_128,
        .out_idx = &out_idx,
        .out_w = &ow_128,
        .out_scale = &os_128,
    });
    defer a.free(rot_out_strip_blob);
    try std.testing.expectError(error.UnsupportedHi2V7Rotation, uploadHi2V7Blob(fake.device(), &arena, rot_out_strip_blob, .{}, 128, cols));
    const bad_rot_blob = try buildBlobBytes(a, .{
        .rows = rows,
        .cols = cols,
        .uniform_cid = hi2_v7.V7_W4NL_PERM_CODE_ID,
        .rot_out = 64,
        .codes = codes,
        .row_scale = &row_scale,
    });
    defer a.free(bad_rot_blob);
    try std.testing.expectError(error.UnsupportedHi2V7Rotation, uploadHi2V7Blob(fake.device(), &arena, bad_rot_blob, .{}, rows, cols));
}

test "loadHi2V7FromSafetensors handles unaligned blob + draft_u2 siblings and guards non-direct codecs" {
    const a = std.testing.allocator;
    const rows: u32 = 16;
    const cols: u32 = 128;
    var codes: [(cols / 16) * 16]u32 = @splat(0x55AA_33CC);
    var row_scale: [rows]f32 = @splat(1.0);
    const blob = try buildBlobBytes(a, .{
        .rows = rows,
        .cols = cols,
        .uniform_cid = hi2_v7.V7_DRAFT_U2_CODE_ID,
        .codes = &codes,
        .row_scale = &row_scale,
    });
    defer a.free(blob);

    var draft_sc: [rows]u16 = @splat(@bitCast(@as(f16, 0.25)));
    var draft_zp: [rows]u16 = @splat(@bitCast(@as(f16, -0.5)));
    var inv_cs: [cols]u16 = @splat(@bitCast(@as(f16, 1.0)));

    // Prepend 1 dummy byte to force unaligned safetensors payload offsets.
    const o0: usize = 1;
    const o1: usize = o0 + blob.len;
    const o2: usize = o1 + draft_sc.len * 2;
    const o3: usize = o2 + draft_zp.len * 2;
    const o4: usize = o3 + inv_cs.len * 2;

    const hdr = try std.fmt.allocPrint(
        a,
        "{{\"pad\":{{\"dtype\":\"U8\",\"shape\":[1],\"data_offsets\":[0,{d}]}}," ++
            "\"w.hi2v7blob\":{{\"dtype\":\"U8\",\"shape\":[{d}],\"data_offsets\":[{d},{d}]}}," ++
            "\"w.hi2v7_draft_scale\":{{\"dtype\":\"F16\",\"shape\":[{d},1],\"data_offsets\":[{d},{d}]}}," ++
            "\"w.hi2v7_draft_zp\":{{\"dtype\":\"F16\",\"shape\":[{d},1],\"data_offsets\":[{d},{d}]}}," ++
            "\"w.hi2v7_inv_col_scale\":{{\"dtype\":\"F16\",\"shape\":[{d}],\"data_offsets\":[{d},{d}]}}}}",
        .{ o0, blob.len, o0, o1, rows, o1, o2, rows, o2, o3, cols, o3, o4 },
    );
    defer a.free(hdr);

    var file_buf = std.ArrayList(u8).empty;
    defer file_buf.deinit(a);
    var lb: [8]u8 = undefined;
    std.mem.writeInt(u64, &lb, hdr.len, .little);
    try file_buf.appendSlice(a, &lb);
    try file_buf.appendSlice(a, hdr);
    try file_buf.append(a, 0xEE);
    try file_buf.appendSlice(a, blob);
    try file_buf.appendSlice(a, std.mem.sliceAsBytes(&draft_sc));
    try file_buf.appendSlice(a, std.mem.sliceAsBytes(&draft_zp));
    try file_buf.appendSlice(a, std.mem.sliceAsBytes(&inv_cs));

    var sf = try st.SafetensorsFile.fromSlice(a, file_buf.items);
    defer sf.deinit();

    var backing: [64 * 1024]u8 align(256) = @splat(0);
    var fake = TestFakeHal{ .mem = &backing };
    var arena = arena_mod.VramArena.initFromBuf(.{
        .va = 0x2000_0000,
        .size = backing.len,
        .handle = 0,
        .host_ptr = null,
        .dev_idx = 0,
        .kind = .device_cached,
    });

    try std.testing.expectEqual(@as(?Hi2V7Mat, null), try loadHi2V7FromSafetensors(a, fake.device(), &arena, &sf, "missing", rows, cols));
    const mat = (try loadHi2V7FromSafetensors(a, fake.device(), &arena, &sf, "w", rows, cols)).?;
    try std.testing.expectEqual(@as(u8, hi2_v7.V7_DRAFT_U2_CODE_ID), mat.uniform_cid);
    try std.testing.expect(mat.draft_scale_va != 0 and mat.draft_zp_va != 0 and mat.inv_col_scale_va != 0);

    // Reject missing draft_scale/draft_zp for cid=43.
    try std.testing.expectError(error.MissingDraftU2Params, uploadHi2V7Blob(fake.device(), &arena, blob, .{}, rows, cols));

    // Confirm non-direct codec (u24_tri_k2 = 1) and unknown CIDs are rejected explicitly while
    // plain8 (23) and the v7 lattice codecs {2,5,6,9,10,17,18,38} are GPU-direct.
    try std.testing.expect(isGpuDirectCodec(abi.HIX2_HI2V7_CID_PLAIN8));
    for ([_]u8{ 2, 5, 6, 9, 10, 17, 18, 23, 38, 40, 41, 42, 43 }) |cid| {
        try std.testing.expect(isGpuDirectCodec(cid));
    }
    try std.testing.expect(!isGpuDirectCodec(1));
    try std.testing.expect(!isGpuDirectCodec(99));
    try std.testing.expect(!isGpuDirectCodec(255));
    var t2_codes: [(cols / 16) * 16]u32 = @splat(0);
    const t2_blob = try buildBlobBytes(a, .{
        .rows = rows,
        .cols = cols,
        .uniform_cid = 1,
        .codes = &t2_codes,
        .row_scale = &row_scale,
    });
    defer a.free(t2_blob);
    const t2_mat = try uploadHi2V7Blob(fake.device(), &arena, t2_blob, .{}, rows, cols);
    const dummy_k = Hi2V7Kernels{
        .decode_to_i8 = undefined,
        .gemv_w4nl_perm = undefined,
        .gemv_mxfp_e2m1_k2 = undefined,
        .gemv_mxfp_e2m1_k3 = undefined,
        .gemv_draft_u2 = undefined,
        .gemv_v6_tri = undefined,
        .gemv_v6_p3sum = undefined,
        .gemv_plain8 = undefined,
        .gemm_w4nl_perm = undefined,
        .gemm_mxfp_e2m1_k2 = undefined,
        .gemm_mxfp_e2m1_k3 = undefined,
        .gemm_v6_tri = undefined,
        .gemm_v6_p3sum = undefined,
        .gemm_plain8 = undefined,
        .apply_epilogue = undefined,
        .fwht_quant_i8 = undefined,
        .is_metal = false,
    };
    try std.testing.expectError(
        error.UnsupportedHi2V7Codec,
        launchMatmul(fake.device(), undefined, dummy_k, t2_mat, 0, 0, 0, 0, 1, rows, cols, cols, false, false, true, .{}),
    );
    // Unknown CID forged into a loaded descriptor must fail closed, never fall through to cid=10.
    var bad_cid_mat = t2_mat;
    bad_cid_mat.uniform_cid = 99;
    try std.testing.expectError(
        error.UnsupportedHi2V7Codec,
        launchMatmul(fake.device(), undefined, dummy_k, bad_cid_mat, 0, 0, 0, 0, 1, rows, cols, cols, false, false, true, .{}),
    );
    // Unknown CID and removed plain6 in blob header must fail closed at load time.
    const bad_blob = try a.dupe(u8, t2_blob);
    defer a.free(bad_blob);
    var bad_hdr: hi2_v7.Hi2V7BlobHeader = undefined;
    @memcpy(std.mem.asBytes(&bad_hdr), bad_blob[0..@sizeOf(hi2_v7.Hi2V7BlobHeader)]);
    bad_hdr.uniform_cid = 99;
    @memcpy(bad_blob[0..@sizeOf(hi2_v7.Hi2V7BlobHeader)], std.mem.asBytes(&bad_hdr));
    try std.testing.expectError(
        error.UnknownHi2V7CodeId,
        uploadHi2V7Blob(fake.device(), &arena, bad_blob, .{}, rows, cols),
    );
    bad_hdr.uniform_cid = hi2_v7.REMOVED_PLAIN6_CODE_ID;
    @memcpy(bad_blob[0..@sizeOf(hi2_v7.Hi2V7BlobHeader)], std.mem.asBytes(&bad_hdr));
    try std.testing.expectError(
        error.RemovedPlainCodec,
        uploadHi2V7Blob(fake.device(), &arena, bad_blob, .{}, rows, cols),
    );
    // Valid cid=2 (u24_tri_k2p5) blob uploads cleanly.
    var cid2_codes: [(cols / 16) * 20]u32 = @splat(0);
    const cid2_blob = try buildBlobBytes(a, .{
        .rows = rows,
        .cols = cols,
        .uniform_cid = 2,
        .codes = &cid2_codes,
        .row_scale = &row_scale,
    });
    defer a.free(cid2_blob);
    const cid2_mat = try uploadHi2V7Blob(fake.device(), &arena, cid2_blob, .{}, rows, cols);
    try std.testing.expectEqual(@as(u8, 2), cid2_mat.uniform_cid);
    try std.testing.expectEqual(@as(u32, 20), cid2_mat.n_words);
    var p8_codes: [(cols / 16) * 64]u32 = @splat(0);
    const p8_blob = try buildBlobBytes(a, .{
        .rows = rows,
        .cols = cols,
        .uniform_cid = abi.HIX2_HI2V7_CID_PLAIN8,
        .codes = &p8_codes,
        .row_scale = &row_scale,
    });
    defer a.free(p8_blob);
    var p8_mat = try uploadHi2V7Blob(fake.device(), &arena, p8_blob, .{}, rows, cols);
    p8_mat.uniform_cid = 17;
    p8_mat.flags |= abi.HIX2_HI2V7_FLAG_HAS_CB3;
    try std.testing.expectError(
        error.UnsupportedHi2V7Cb3,
        launchMatmul(fake.device(), undefined, dummy_k, p8_mat, 0, 0, 0, 0, 1, rows, cols, cols, false, false, true, .{}),
    );
}

test "uploadHi2V7Blob and launchMatmul apply OUTER_SVH row scales after unrot_out_128" {
    const a = std.testing.allocator;
    const rows: u32 = 128;
    const cols: u32 = 128;
    const codes = try a.alloc(u32, (rows / 16) * (cols / 16) * 32);
    defer a.free(codes);
    @memset(codes, 0x1122_3344);
    var rs: [rows]f32 = undefined;
    var qm: [rows]f32 = undefined;
    for (0..rows) |r| {
        rs[r] = 0.02 + @as(f32, @floatFromInt(r)) * 0.001;
        qm[r] = 0.8 + @as(f32, @floatFromInt(r % 11)) * 0.05;
    }

    const blob_outer = try buildBlobBytes(a, .{
        .rows = rows,
        .cols = cols,
        .uniform_cid = hi2_v7.V7_W4NL_PERM_CODE_ID,
        .outer_svh = true,
        .rot_out = 128,
        .codes = codes,
        .row_scale = &rs,
    });
    defer a.free(blob_outer);

    const blob_inner = try buildBlobBytes(a, .{
        .rows = rows,
        .cols = cols,
        .uniform_cid = hi2_v7.V7_W4NL_PERM_CODE_ID,
        .outer_svh = false,
        .rot_out = 128,
        .codes = codes,
        .row_scale = &rs,
    });
    defer a.free(blob_inner);

    var backing: [128 * 1024]u8 align(256) = @splat(0);
    var fake = TestFakeHal{ .mem = &backing };
    var arena = arena_mod.VramArena.initFromBuf(.{
        .va = 0x3000_0000,
        .size = backing.len,
        .handle = 0,
        .host_ptr = null,
        .dev_idx = 0,
        .kind = .device_cached,
    });

    const dummy_kd: hal.KernelDesc = .{
        .module_idx = 0,
        .symbol_ptr = 0,
        .kernarg_size = 0,
        .group_segment_size = 0,
        .private_segment_size = 0,
        .hidden_offset = null,
    };
    const dummy_k = Hi2V7Kernels{
        .decode_to_i8 = dummy_kd,
        .gemv_w4nl_perm = dummy_kd,
        .gemv_mxfp_e2m1_k2 = dummy_kd,
        .gemv_mxfp_e2m1_k3 = dummy_kd,
        .gemv_draft_u2 = dummy_kd,
        .gemv_v6_tri = dummy_kd,
        .gemv_v6_p3sum = dummy_kd,
        .gemv_plain8 = dummy_kd,
        .gemm_w4nl_perm = dummy_kd,
        .gemm_mxfp_e2m1_k2 = dummy_kd,
        .gemm_mxfp_e2m1_k3 = dummy_kd,
        .gemm_v6_tri = dummy_kd,
        .gemm_v6_p3sum = dummy_kd,
        .gemm_plain8 = dummy_kd,
        .apply_epilogue = dummy_kd,
        .fwht_quant_i8 = dummy_kd,
        .unrot_out_128 = dummy_kd,
        .f32_to_f16 = dummy_kd,
        .is_metal = false,
    };

    const f32_scratch_va: u64 = 0x4000_0000;
    const f32_scratch_bytes: usize = 2 * rows * @sizeOf(f32); // forces chunking for m=3

    // 1. OUTER_SVH without qad_scale_mult: matmul desc has zeroed scales; f16 output uses f32 scratch + convert.
    const mat_outer = try uploadHi2V7Blob(fake.device(), &arena, blob_outer, .{}, rows, cols);
    const desc_outer: *const abi.Hix2Hi2V7Desc = @ptrCast(@alignCast(&backing[@intCast(mat_outer.desc_va - arena.buf.va)]));
    try std.testing.expectEqual(@as(u64, 0), desc_outer.row_scale_va);
    try std.testing.expectEqual(@as(u64, 0), desc_outer.qad_scale_mult_va);
    try std.testing.expectEqual(mat_outer.row_scale_va, mat_outer.post_unrot_scale_va);
    try std.testing.expectError(
        error.MissingHi2V7F32Scratch,
        launchMatmul(fake.device(), undefined, dummy_k, mat_outer, 0, 0, 0, 0x5000_0000, 1, rows, cols, cols, false, false, true, .{}),
    );
    try std.testing.expectError(
        error.UnsupportedHi2V7Stride,
        launchMatmulWithScratch(fake.device(), undefined, dummy_k, mat_outer, 0, 0, 0, 0x5000_0000, f32_scratch_va, f32_scratch_bytes, 1, rows + 16, cols, cols, false, false, true, .{}),
    );
    fake.submit_count = 0;
    try launchMatmulWithScratch(fake.device(), undefined, dummy_k, mat_outer, 0x6000_0000, 0x6100_0000, 0, 0x5000_0000, f32_scratch_va, f32_scratch_bytes, 3, rows, cols, cols, false, false, true, .{});
    // 2 token chunks (mc=2, mc=1) x 3 kernels (matmul + unrot_out_128 + f32_to_f16).
    try std.testing.expectEqual(@as(usize, 6), fake.submit_count);
    try std.testing.expectEqual(f32_scratch_va, fake.last_matmul_args.?.out_va);
    try std.testing.expect((fake.last_matmul_args.?.flags & abi.HIX2_HI2V7_OUT_F32_BIT) != 0);
    try std.testing.expectEqual(@as(u32, 1), fake.last_matmul_args.?.m_tokens);
    try std.testing.expectEqual(mat_outer.row_scale_va, fake.last_unrot_args.?.row_scale_va);
    try std.testing.expectEqual(@as(u32, 1), fake.last_unrot_args.?.is_f32);
    try std.testing.expectEqual(f32_scratch_va, fake.last_cvt_args.?.src_va);
    try std.testing.expectEqual(@as(u64, 0x5000_0000) + 2 * rows * @sizeOf(u16), fake.last_cvt_args.?.dst_va);
    try std.testing.expect(std.math.isPositiveInf(fake.last_cvt_args.?.max_abs_target));

    // 2. OUTER_SVH with qad_scale_mult: matmul desc has zeroed scales; unrot receives row_scale * qad_scale_mult.
    const mat_qm = try uploadHi2V7Blob(fake.device(), &arena, blob_outer, .{ .qad_scale_mult = &qm }, rows, cols);
    const desc_qm: *const abi.Hix2Hi2V7Desc = @ptrCast(@alignCast(&backing[@intCast(mat_qm.desc_va - arena.buf.va)]));
    try std.testing.expectEqual(@as(u64, 0), desc_qm.row_scale_va);
    try std.testing.expectEqual(@as(u64, 0), desc_qm.qad_scale_mult_va);
    try std.testing.expectEqual(@as(u32, 0), desc_qm.flags & abi.HIX2_HI2V7_FLAG_HAS_QAD_SCALE_MULT);
    try std.testing.expect(mat_qm.post_unrot_scale_va != 0 and mat_qm.post_unrot_scale_va != mat_qm.row_scale_va);
    const post_off: usize = @intCast(mat_qm.post_unrot_scale_va - arena.buf.va);
    const post_ptr: [*]const f32 = @ptrCast(@alignCast(&backing[post_off]));
    for (0..rows) |r| {
        try std.testing.expectApproxEqRel(rs[r] * qm[r], post_ptr[r], 1e-6);
    }
    try launchMatmul(fake.device(), undefined, dummy_k, mat_qm, 0, 0, 0, 0, 4, rows, cols, cols, true, false, true, .{});
    try std.testing.expectEqual(mat_qm.post_unrot_scale_va, fake.last_unrot_args.?.row_scale_va);

    // 3. !OUTER_SVH with rot_out=128: matmul keeps row_scale_va; unrot receives 0.
    const mat_inner = try uploadHi2V7Blob(fake.device(), &arena, blob_inner, .{}, rows, cols);
    const desc_inner: *const abi.Hix2Hi2V7Desc = @ptrCast(@alignCast(&backing[@intCast(mat_inner.desc_va - arena.buf.va)]));
    try std.testing.expectEqual(mat_inner.row_scale_va, desc_inner.row_scale_va);
    try std.testing.expectEqual(@as(u64, 0), mat_inner.post_unrot_scale_va);
    try launchMatmul(fake.device(), undefined, dummy_k, mat_inner, 0, 0, 0, 0, 1, rows, cols, cols, false, false, true, .{});
    try std.testing.expectEqual(@as(u64, 0), fake.last_unrot_args.?.row_scale_va);

    // 4. Guards: missing post_unrot_scale_va on OUTER_SVH and draft_u2 with OUTER_SVH + rot_out=128.
    var bad_mat = mat_outer;
    bad_mat.post_unrot_scale_va = 0;
    try std.testing.expectError(
        error.MissingOuterSvhRowScale,
        launchMatmul(fake.device(), undefined, dummy_k, bad_mat, 0, 0, 0, 0, 1, rows, cols, cols, false, false, true, .{}),
    );
    const draft_codes = try a.alloc(u32, (rows / 16) * (cols / 16) * 16);
    defer a.free(draft_codes);
    @memset(draft_codes, 0);
    const bad_draft = try buildBlobBytes(a, .{
        .rows = rows,
        .cols = cols,
        .uniform_cid = hi2_v7.V7_DRAFT_U2_CODE_ID,
        .outer_svh = true,
        .rot_out = 128,
        .codes = draft_codes,
        .row_scale = &rs,
    });
    defer a.free(bad_draft);
    var ds: [rows]u16 = @splat(@bitCast(@as(f16, 0.25)));
    var dz: [rows]u16 = @splat(@bitCast(@as(f16, 0.0)));
    try std.testing.expectError(
        error.UnsupportedHi2V7Rotation,
        uploadHi2V7Blob(fake.device(), &arena, bad_draft, .{ .draft_scale = &ds, .draft_zp = &dz }, rows, cols),
    );
}

test "launchW4a4Prefill dispatches K_out strip, decode_i4, w4a4_gemm, epilogue, and draft_u2/OUTER_SVH scale guards" {
    const a = std.testing.allocator;
    const rows: u32 = 128;
    const cols: u32 = 128;

    const mkKd = struct {
        fn make(id: u64) hal.KernelDesc {
            return .{ .module_idx = 0, .symbol_ptr = id, .kernarg_size = 0, .group_segment_size = 0, .private_segment_size = 0, .hidden_offset = null };
        }
    }.make;

    const k = Hi2V7Kernels{
        .decode_to_i8 = mkKd(1),
        .gemv_w4nl_perm = mkKd(2),
        .gemv_mxfp_e2m1_k2 = mkKd(3),
        .gemv_mxfp_e2m1_k3 = mkKd(4),
        .gemv_draft_u2 = mkKd(5),
        .gemv_v6_tri = mkKd(6),
        .gemv_v6_p3sum = mkKd(7),
        .gemv_plain8 = mkKd(8),
        .gemm_w4nl_perm = mkKd(9),
        .gemm_mxfp_e2m1_k2 = mkKd(10),
        .gemm_mxfp_e2m1_k3 = mkKd(10),
        .gemm_v6_tri = mkKd(10),
        .gemm_v6_p3sum = mkKd(10),
        .gemm_plain8 = mkKd(10),
        .apply_epilogue = mkKd(16),
        .fwht_quant_i8 = mkKd(13),
        .unrot_out_128 = mkKd(17),
        .f32_to_f16 = mkKd(18),
        .decode_to_i4_g32 = mkKd(11),
        .strip_outliers = mkKd(12),
        .w4a4_pack_act = mkKd(14),
        .w4a4_gemm_64x128 = mkKd(15),
        .is_metal = false,
    };

    var backing: [16 * 1024]u8 align(256) = @splat(0);
    var fake = TestFakeHal{ .mem = &backing };
    const scratch = W4a4Scratch{
        .wq_va = 0x1000_0000,
        .ws_va = 0x1001_0000,
        .sumq_va = 0x1002_0000,
        .aq_va = 0x1003_0000,
        .sa_va = 0x1004_0000,
        .zp_va = 0x1005_0000,
        .x_i8_va = 0x1006_0000,
        .x_sc_va = 0x1007_0000,
        .x_clean_va = 0x1008_0000,
        .f32_scratch_va = 0x1009_0000,
        .f32_scratch_bytes = rows * @sizeOf(f32),
    };

    const mat = Hi2V7Mat{
        .desc_va = 0x2000_0000,
        .codes_va = 0x2001_0000,
        .row_scale_va = 0x2002_0000,
        .qad_scale_mult_va = 0x2003_0000,
        .rows = rows,
        .cols = cols,
        .n_words = 32,
        .flags = abi.HIX2_HI2V7_FLAG_HAS_OUTLIER_STRIP | abi.HIX2_HI2V7_FLAG_HAS_QAD_SCALE_MULT,
        .blk_k = 0,
        .rot_in = 128,
        .rot_out = 1,
        .k_out = 4,
        .uniform_cid = hi2_v7.V7_W4NL_PERM_CODE_ID,
        .col_seed = hi2_v7.SEED_COL,
        .row_seed = hi2_v7.SEED_ROW_V6,
    };

    // 1. K_out > 0 requires separate x_clean_va.
    var bad_sc = scratch;
    bad_sc.x_clean_va = 0;
    try std.testing.expectError(
        error.MissingHi2V7CleanScratch,
        launchW4a4Prefill(fake.device(), undefined, k, mat, 0x3000_0000, 0x4000_0000, bad_sc, 8, rows, cols, false, true, .{}),
    );

    // 2. Full K_out-protected sequence with !out_f32: decode_i4(11), strip(12), fwht(13), pack_act(14),
    //    gemm(15, FP32 scratch), epilogue(16, FP32 scratch), f32_to_f16(18).
    var bad_f32 = scratch;
    bad_f32.f32_scratch_va = 0;
    try std.testing.expectError(
        error.MissingHi2V7F32Scratch,
        launchW4a4Prefill(fake.device(), undefined, k, mat, 0x3000_0000, 0x4000_0000, bad_f32, 8, rows, cols, false, true, .{}),
    );
    fake.submit_count = 0;
    fake.order_len = 0;
    var sc_full = scratch;
    sc_full.f32_scratch_bytes = 8 * rows * @sizeOf(f32);
    try launchW4a4Prefill(fake.device(), undefined, k, mat, 0x3000_0000, 0x4000_0000, sc_full, 8, rows, cols, false, true, .{});
    try std.testing.expectEqualSlices(u8, &[_]u8{ 11, 12, 13, 14, 15, 16, 18 }, fake.order_log[0..fake.order_len]);
    try std.testing.expectEqual(mat.row_scale_va, fake.last_w4a4_gemm_args.?.row_scale_va);
    try std.testing.expectEqual(abi.HIX2_W4A4_FLAG_APPLY_RS | abi.HIX2_W4A4_FLAG_OUT_F32, fake.last_w4a4_gemm_args.?.flags);
    try std.testing.expectEqual(sc_full.f32_scratch_va, fake.last_w4a4_gemm_args.?.out_va);
    try std.testing.expectEqual(@as(u64, 0x3000_0000), fake.last_epilogue_args.?.x_raw_va);
    try std.testing.expectEqual(abi.HIX2_HI2V7_OUT_F32_BIT, fake.last_epilogue_args.?.flags);
    try std.testing.expectEqual(sc_full.f32_scratch_va, fake.last_epilogue_args.?.inout_va);
    try std.testing.expectEqual(@as(u64, 0x4000_0000), fake.last_cvt_args.?.dst_va);

    // 2b. launchMatmulOrW4a4 routes to W4A4 when enabled+eligible and falls back to A8 when disabled.
    fake.order_len = 0;
    try launchMatmulOrW4a4(fake.device(), undefined, k, mat, 0x5000_0000, 0x5100_0000, 0x3000_0000, 0x4000_0000, sc_full.f32_scratch_va, sc_full.f32_scratch_bytes, true, sc_full, 8, rows, cols, cols, false, false, true, .{});
    try std.testing.expectEqualSlices(u8, &[_]u8{ 11, 12, 13, 14, 15, 16, 18 }, fake.order_log[0..fake.order_len]);
    fake.order_len = 0;
    try launchMatmulOrW4a4(fake.device(), undefined, k, mat, 0x5000_0000, 0x5100_0000, 0x3000_0000, 0x4000_0000, sc_full.f32_scratch_va, sc_full.f32_scratch_bytes, false, sc_full, 8, rows, cols, cols, false, false, true, .{});
    try std.testing.expectEqualSlices(u8, &[_]u8{9}, fake.order_log[0..fake.order_len]);

    // 3. draft_u2 must NOT apply row_scale in w4a4_gemm.
    fake.order_len = 0;
    var mat_draft = mat;
    mat_draft.uniform_cid = hi2_v7.V7_DRAFT_U2_CODE_ID;
    mat_draft.k_out = 0;
    try launchW4a4Prefill(fake.device(), undefined, k, mat_draft, 0x3000_0000, 0x4000_0000, scratch, 8, rows, cols, true, true, .{});
    try std.testing.expectEqual(@as(u64, 0), fake.last_w4a4_gemm_args.?.row_scale_va);
    try std.testing.expectEqual(abi.HIX2_W4A4_FLAG_OUT_F32, fake.last_w4a4_gemm_args.?.flags);

    // 4. OUTER_SVH + rot_out=128 + !out_f32: decode once, zero row_scale in gemm, chunked unrot+cvt.
    fake.order_len = 0;
    var mat_outer = mat;
    mat_outer.k_out = 0;
    mat_outer.rot_out = 128;
    mat_outer.flags = abi.HIX2_HI2V7_FLAG_OUTER_SVH;
    mat_outer.qad_scale_mult_va = 0;
    mat_outer.post_unrot_scale_va = 0x5000_0000;
    try launchW4a4Prefill(fake.device(), undefined, k, mat_outer, 0x3000_0000, 0x4000_0000, scratch, 2, rows, cols, false, true, .{});
    try std.testing.expectEqualSlices(u8, &[_]u8{ 11, 13, 14, 15, 17, 18, 13, 14, 15, 17, 18 }, fake.order_log[0..fake.order_len]);
    try std.testing.expectEqual(@as(u64, 0), fake.last_w4a4_gemm_args.?.row_scale_va);
    try std.testing.expectEqual(mat_outer.post_unrot_scale_va, fake.last_unrot_args.?.row_scale_va);

    // 5. Temporary-scratch W4A4 path must be bypassed during AQL graph capture (no wait/dangling tmp_buf).
    fake.is_capturing = true;
    fake.alloc_calls = 0;
    try std.testing.expect(!(try tryLaunchW4a4TempScratch(fake.device(), undefined, k, mat, 0x3000_0000, 0x4000_0000, 0, 0, 8, rows, cols, false, true, true, .{})));
    try std.testing.expectEqual(@as(usize, 0), fake.alloc_calls);
    fake.is_capturing = false;
    try std.testing.expect(!(try tryLaunchW4a4TempScratch(fake.device(), undefined, k, mat, 0x3000_0000, 0x4000_0000, 0, 0, 8, rows, cols, false, true, true, .{})));
    try std.testing.expectEqual(@as(usize, 1), fake.alloc_calls);
    _ = a;
}

test "plain8 M=1 sk4 dispatch honors topology simd_per_cu" {
    const mkKd = struct {
        fn make(id: u64) hal.KernelDesc {
            return .{ .module_idx = 0, .symbol_ptr = id, .kernarg_size = 0, .group_segment_size = 0, .private_segment_size = 0, .hidden_offset = null };
        }
    }.make;

    var backing: [64]u8 = @splat(0);
    var fake: TestFakeHal = .{
        .mem = &backing,
        .fake_simd_count = 192,
        .fake_simd_per_cu = 4, // 48 CUs -> threshold grid_x >= 144 (rows >= 2304)
    };
    const k: Hi2V7Kernels = .{
        .decode_to_i8 = mkKd(1),
        .gemv_w4nl_perm = mkKd(2),
        .gemv_mxfp_e2m1_k2 = mkKd(3),
        .gemv_mxfp_e2m1_k3 = mkKd(4),
        .gemv_draft_u2 = mkKd(5),
        .gemv_v6_tri = mkKd(6),
        .gemv_v6_p3sum = mkKd(7),
        .gemv_plain8 = mkKd(8),
        .gemm_w4nl_perm = mkKd(9),
        .gemm_mxfp_e2m1_k2 = mkKd(10),
        .gemm_mxfp_e2m1_k3 = mkKd(11),
        .gemm_v6_tri = mkKd(12),
        .gemm_v6_p3sum = mkKd(13),
        .gemm_plain8 = mkKd(14),
        .apply_epilogue = mkKd(15),
        .fwht_quant_i8 = mkKd(16),
        .gemv_plain8_sk8_m1 = mkKd(24),
        .gemv_plain8_sk4_m1 = mkKd(25),
        .is_metal = false,
    };
    const base_mat: Hi2V7Mat = .{
        .desc_va = 0x2000_0000,
        .codes_va = 0x2001_0000,
        .row_scale_va = 0x2002_0000,
        .rows = 2560, // grid_x = 160 >= 144 (would stay sk8 if simd_per_cu=2 were assumed)
        .cols = 2048,
        .n_words = 16,
        .flags = 0,
        .blk_k = 0,
        .rot_in = 128,
        .rot_out = 1,
        .k_out = 0,
        .uniform_cid = abi.HIX2_HI2V7_CID_PLAIN8,
        .col_seed = 0,
        .row_seed = 0,
    };

    try launchMatmul(fake.device(), undefined, k, base_mat, 0x3000_0000, 0x4000_0000, 0, 0, 1, base_mat.rows, base_mat.cols, base_mat.cols, false, false, true, .{});
    try std.testing.expectEqual(@as(u8, 25), fake.order_log[0]); // sk4_m1

    // Below 3 * 48 = 144 -> stays sk8_m1.
    var small_mat = base_mat;
    small_mat.rows = 2048; // grid_x = 128 < 144
    fake.order_len = 0;
    try launchMatmul(fake.device(), undefined, k, small_mat, 0x3000_0000, 0x4000_0000, 0, 0, 1, small_mat.rows, small_mat.cols, small_mat.cols, false, false, true, .{});
    try std.testing.expectEqual(@as(u8, 24), fake.order_log[0]); // sk8_m1

    // Standard simd_per_cu=2 (36 CUs -> threshold 108) flips rows=2048 (grid_x=128) to sk4_m1.
    fake.fake_simd_count = 72;
    fake.fake_simd_per_cu = 2;
    fake.order_len = 0;
    try launchMatmul(fake.device(), undefined, k, small_mat, 0x3000_0000, 0x4000_0000, 0, 0, 1, small_mat.rows, small_mat.cols, small_mat.cols, false, false, true, .{});
    try std.testing.expectEqual(@as(u8, 25), fake.order_log[0]); // sk4_m1
}

test "canShareActQuant compares k_out, out_idx_va, and col_off" {
    const a: Hi2V7Mat = .{
        .desc_va = 0x1000,
        .codes_va = 0x1100,
        .row_scale_va = 0x1200,
        .out_idx_va = 0x1300,
        .rows = 6656,
        .cols = 19968,
        .n_words = 26,
        .flags = abi.HIX2_HI2V7_FLAG_HAS_OUTLIER_STRIP,
        .blk_k = 64,
        .rot_in = 128,
        .rot_out = 1,
        .k_out = 8,
        .uniform_cid = 17,
        .col_seed = hi2_v7.SEED_COL,
        .row_seed = hi2_v7.SEED_ROW_V6,
    };
    var b = a;
    try std.testing.expect(canShareActQuant(a, b));
    b.out_idx_va = 0x1400;
    try std.testing.expect(!canShareActQuant(a, b));
    b.k_out = 0;
    try std.testing.expect(!canShareActQuant(a, b));
    var c = a;
    c.k_out = 0;
    c.out_idx_va = 0;
    var d = c;
    d.out_idx_va = 0x9999; // ignored when k_out == 0
    try std.testing.expect(canShareActQuant(c, d));
    d.col_off = 128;
    try std.testing.expect(!canShareActQuant(c, d));
}

test "launchStripAndFwhtQuantI8WithColOffAndStride strips out-of-place before FWHT on k_out > 0" {
    var mem: [4096]u8 = @splat(0);
    var fake = TestFakeHal{ .mem = &mem };
    const mkKd = struct {
        fn make(id: u64) hal.KernelDesc {
            return .{ .module_idx = 0, .symbol_ptr = id, .kernarg_size = 0, .group_segment_size = 0, .private_segment_size = 0, .hidden_offset = null };
        }
    }.make;
    const k: Hi2V7Kernels = .{
        .dev_idx = 0,
        .is_metal = false,
        .is_rdna3 = false,
        .decode_to_i8 = mkKd(1),
        .gemv_w4nl_perm = mkKd(2),
        .gemv_mxfp_e2m1_k2 = mkKd(3),
        .gemv_mxfp_e2m1_k3 = mkKd(4),
        .gemv_draft_u2 = mkKd(5),
        .gemv_v6_tri = mkKd(6),
        .gemv_v6_p3sum = mkKd(7),
        .gemv_plain8 = mkKd(8),
        .gemm_w4nl_perm = mkKd(9),
        .gemm_mxfp_e2m1_k2 = mkKd(10),
        .gemm_mxfp_e2m1_k3 = mkKd(10),
        .gemm_v6_tri = mkKd(10),
        .gemm_v6_p3sum = mkKd(10),
        .gemm_plain8 = mkKd(10),
        .apply_epilogue = mkKd(16),
        .fwht_quant_i8 = mkKd(13),
        .strip_outliers = mkKd(12),
    };
    const mat_out: Hi2V7Mat = .{
        .desc_va = 0x2000_0000,
        .codes_va = 0x2001_0000,
        .row_scale_va = 0x2002_0000,
        .out_idx_va = 0x2003_0000,
        .rows = 6656,
        .cols = 19968,
        .n_words = 26,
        .flags = abi.HIX2_HI2V7_FLAG_HAS_OUTLIER_STRIP | abi.HIX2_HI2V7_FLAG_HAS_MICRO_EXP_U4,
        .blk_k = 64,
        .rot_in = 128,
        .rot_out = 1,
        .k_out = 8,
        .uniform_cid = 17,
        .col_seed = hi2_v7.SEED_COL,
        .row_seed = hi2_v7.SEED_ROW_V6,
    };

    // Must reject missing or aliasing x_clean_va when k_out > 0.
    try std.testing.expectError(
        error.MissingHi2V7CleanScratch,
        launchStripAndFwhtQuantI8WithColOffAndStride(fake.device(), undefined, k, mat_out, 0x3000_0000, 0, 0x4000_0000, 0x5000_0000, 4, mat_out.cols, mat_out.cols, false, .{}),
    );
    try std.testing.expectError(
        error.MissingHi2V7CleanScratch,
        launchStripAndFwhtQuantI8WithColOffAndStride(fake.device(), undefined, k, mat_out, 0x3000_0000, 0x3000_0000, 0x4000_0000, 0x5000_0000, 4, mat_out.cols, mat_out.cols, false, .{}),
    );

    // Must run strip_outliers (12) -> fwht_quant_i8 (13) out-of-place.
    try launchStripAndFwhtQuantI8WithColOffAndStride(fake.device(), undefined, k, mat_out, 0x3000_0000, 0x3800_0000, 0x4000_0000, 0x5000_0000, 4, mat_out.cols, mat_out.cols, false, .{ .barrier = true });
    try std.testing.expectEqual(@as(usize, 2), fake.order_len);
    try std.testing.expectEqual(@as(u8, 12), fake.order_log[0]);
    try std.testing.expectEqual(@as(u8, 13), fake.order_log[1]);
    try std.testing.expectEqual(@as(u64, 0x3000_0000), fake.last_strip_args.?.x_raw_va);
    try std.testing.expectEqual(@as(u64, 0x3800_0000), fake.last_strip_args.?.x_clean_va);

    // Must skip strip_outliers when k_out == 0 (even when x_clean_va == 0).
    var mat_no_out = mat_out;
    mat_no_out.k_out = 0;
    fake.order_len = 0;
    try launchStripAndFwhtQuantI8WithColOffAndStride(fake.device(), undefined, k, mat_no_out, 0x3000_0000, 0, 0x4000_0000, 0x5000_0000, 4, mat_no_out.cols, mat_no_out.cols, false, .{ .barrier = true });
    try std.testing.expectEqual(@as(usize, 1), fake.order_len);
    try std.testing.expectEqual(@as(u8, 13), fake.order_log[0]);
}

test "launchMatmul routes dense p3tri/exp64 (HIP) and cid=9/38 sk16 (Metal)" {
    var mem: [4096]u8 = @splat(0);
    var fake = TestFakeHal{ .mem = &mem, .fake_simd_count = 144, .fake_simd_per_cu = 2 }; // 72 CUs
    const mkKd = struct {
        fn make(id: u64) hal.KernelDesc {
            return .{ .module_idx = 0, .symbol_ptr = id, .kernarg_size = 0, .group_segment_size = 0, .private_segment_size = 0, .hidden_offset = null };
        }
    }.make;
    var k: Hi2V7Kernels = .{
        .decode_to_i8 = mkKd(1),
        .gemv_w4nl_perm = mkKd(2),
        .gemv_mxfp_e2m1_k2 = mkKd(3),
        .gemv_mxfp_e2m1_k3 = mkKd(4),
        .gemv_draft_u2 = mkKd(5),
        .gemv_v6_tri = mkKd(6),
        .gemv_v6_p3sum = mkKd(7),
        .gemv_plain8 = mkKd(8),
        .gemm_w4nl_perm = mkKd(9),
        .gemm_mxfp_e2m1_k2 = mkKd(10),
        .gemm_mxfp_e2m1_k3 = mkKd(11),
        .gemm_v6_tri = mkKd(12),
        .gemm_v6_p3sum = mkKd(13),
        .gemm_plain8 = mkKd(14),
        .apply_epilogue = mkKd(15),
        .fwht_quant_i8 = mkKd(16),
        .gemm_p3tri_sdot4_bm64_bn64 = mkKd(30),
        .gemm_p3tri_exp64_sdot4_bm64_bn64 = mkKd(31),
        .gemm_p3tri_c5_sdot4_bm128_bn64 = mkKd(50),
        .gemm_p3tri_c6_sdot4_bm128_bn64 = mkKd(51),
        .gemm_p3tri_exp64_c6_sdot4_bm128_bn64 = mkKd(52),
        .gemv_p3tri_sk4_m1 = mkKd(32),
        .gemv_p3tri_sk8_m1 = mkKd(33),
        .gemv_p3tri_exp64_sk4_m1 = mkKd(34),
        .gemv_p3tri_c5_sk8_m1 = mkKd(35),
        .gemv_p3tri_c6_sk4_m1 = mkKd(36),
        .gemv_p3tri_exp64_c6_sk4_m1 = mkKd(37),
        .gemv_p3tri_exp64_c6_sk4_m4 = mkKd(38),
        .gemv_p3tri_c6_sk8_m1_rpt2 = mkKd(44),
        .gemv_p3tri_c6_sk16_m1_rpt2 = mkKd(45),
        .gemv_p3tri_exp64_c6_sk8_m1_rpt2 = mkKd(49),
        .gemv_p3tri_exp64_c6_sk16_m1_rpt2 = mkKd(46),
        .gemv_p3tri_exp64_c17_sk8_m1_rpt2 = mkKd(47),
        .gemv_p3tri_exp64_c17_sk16_m1_rpt2 = mkKd(48),
        .gemv_dense_sk16_aos_c9 = mkKd(40),
        .gemv_dense_sk16_aos_c38 = mkKd(41),
        .gemv_dense_sk16_aos_exp_c9 = mkKd(42),
        .gemv_dense_sk16_aos_exp_c38 = mkKd(43),
        .is_metal = false,
    };

    const m_c5_big: Hi2V7Mat = .{
        .desc_va = 0x2000_0000,
        .codes_va = 0x2001_0000,
        .row_scale_va = 0x2002_0000,
        .rows = 19968, // grid_x=1248 >= 72*10
        .cols = 6656,
        .n_words = 22,
        .flags = 0,
        .blk_k = 0,
        .rot_in = 128,
        .rot_out = 1,
        .k_out = 0,
        .uniform_cid = 5,
        .col_seed = 0,
        .row_seed = 0,
    };
    try launchMatmul(fake.device(), undefined, k, m_c5_big, 0x3000_0000, 0x4000_0000, 0, 0, 1, m_c5_big.rows, m_c5_big.cols, m_c5_big.cols, false, false, true, .{});
    try std.testing.expectEqual(@as(u8, 35), fake.order_log[0]); // c5_sk8_m1

    var m_down = m_c5_big;
    m_down.rows = 6656;
    m_down.cols = 19968;
    m_down.uniform_cid = 6;
    m_down.n_words = 24;
    m_down.blk_k = 64;
    m_down.exp_u4_va = 0x2003_0000;
    m_down.k_out = 8;
    fake.order_len = 0;
    try launchMatmul(fake.device(), undefined, k, m_down, 0x3000_0000, 0x4000_0000, 0x5000_0000, 0, 1, m_down.rows, m_down.cols, m_down.cols, false, false, true, .{});
    try std.testing.expectEqual(@as(u8, 46), fake.order_log[0]); // exp64_c6_sk16_m1_rpt2 (cols=19968 >= 12288)

    var m_down_tp4 = m_down;
    m_down_tp4.cols = 4992;
    fake.order_len = 0;
    try launchMatmul(fake.device(), undefined, k, m_down_tp4, 0x3000_0000, 0x4000_0000, 0x5000_0000, 0, 1, m_down_tp4.rows, m_down_tp4.cols, m_down_tp4.cols, false, false, true, .{});
    try std.testing.expectEqual(@as(u8, 49), fake.order_log[0]); // exp64_c6_sk8_m1_rpt2 (cols=4992 < 12288)

    // Small-N / large-K (q/g TP=4: 1024x6656) picks sk16; large-N / small-K (o_proj TP=4: 6656x1024) picks sk8.
    var m_qg = m_c5_big;
    m_qg.rows = 1024;
    m_qg.cols = 6656;
    m_qg.uniform_cid = 6;
    m_qg.n_words = 24;
    fake.order_len = 0;
    try launchMatmul(fake.device(), undefined, k, m_qg, 0x3000_0000, 0x4000_0000, 0, 0, 1, m_qg.rows, m_qg.cols, m_qg.cols, false, false, true, .{});
    try std.testing.expectEqual(@as(u8, 45), fake.order_log[0]); // c6_sk16_m1_rpt2

    var m_o = m_qg;
    m_o.rows = 6656;
    m_o.cols = 1024;
    fake.order_len = 0;
    try launchMatmul(fake.device(), undefined, k, m_o, 0x3000_0000, 0x4000_0000, 0, 0, 1, m_o.rows, m_o.cols, m_o.cols, false, false, true, .{});
    try std.testing.expectEqual(@as(u8, 44), fake.order_log[0]); // c6_sk8_m1_rpt2

    var m_c17_med = m_down;
    m_c17_med.uniform_cid = 17;
    m_c17_med.cols = 4992;
    m_c17_med.n_words = 26;
    fake.order_len = 0;
    try launchMatmul(fake.device(), undefined, k, m_c17_med, 0x3000_0000, 0x4000_0000, 0x5000_0000, 0, 1, m_c17_med.rows, m_c17_med.cols, m_c17_med.cols, false, false, true, .{});
    try std.testing.expectEqual(@as(u8, 47), fake.order_log[0]); // exp64_c17_sk8_m1_rpt2 (cols < 12288)

    // Truncated descriptor (n_words < kMinWords=24 for cid=6) must fall back to scalar reference.
    var m_down_trunc = m_down;
    m_down_trunc.n_words = 23;
    fake.order_len = 0;
    try launchMatmul(fake.device(), undefined, k, m_down_trunc, 0x3000_0000, 0x4000_0000, 0x5000_0000, 0, 1, m_down_trunc.rows, m_down_trunc.cols, m_down_trunc.cols, false, false, true, .{});
    try std.testing.expectEqual(@as(u8, 6), fake.order_log[0]); // gemv_v6_tri

    fake.order_len = 0;
    try launchMatmul(fake.device(), undefined, k, m_down, 0x3000_0000, 0x4000_0000, 0x5000_0000, 0, 4, m_down.rows, m_down.cols, m_down.cols, false, false, true, .{});
    try std.testing.expectEqual(@as(u8, 38), fake.order_log[0]); // exp64_c6_sk4_m4

    fake.order_len = 0;
    try launchMatmul(fake.device(), undefined, k, m_down, 0x3000_0000, 0x4000_0000, 0x5000_0000, 0, 64, m_down.rows, m_down.cols, m_down.cols, false, false, false, .{});
    try std.testing.expectEqual(@as(u8, 52), fake.order_log[0]); // gemm_p3tri_exp64_c6_sdot4_bm128_bn64

    fake.order_len = 0;
    try launchMatmul(fake.device(), undefined, k, m_down, 0x3000_0000, 0x4000_0000, 0x5000_0000, 0, 32, m_down.rows, m_down.cols, m_down.cols, false, false, false, .{});
    try std.testing.expectEqual(@as(u8, 31), fake.order_log[0]); // gemm_p3tri_exp64_sdot4_bm64_bn64

    var m_c5_pf = m_c5_big;
    m_c5_pf.rows = 4992;
    fake.order_len = 0;
    try launchMatmul(fake.device(), undefined, k, m_c5_pf, 0x3000_0000, 0x4000_0000, 0, 0, 128, m_c5_pf.rows, m_c5_pf.cols, m_c5_pf.cols, false, false, false, .{});
    try std.testing.expectEqual(@as(u8, 50), fake.order_log[0]); // gemm_p3tri_c5_sdot4_bm128_bn64

    var m_c6_pf = m_c5_pf;
    m_c6_pf.uniform_cid = 6;
    m_c6_pf.n_words = 24;
    fake.order_len = 0;
    try launchMatmul(fake.device(), undefined, k, m_c6_pf, 0x3000_0000, 0x4000_0000, 0, 0, 128, m_c6_pf.rows, m_c6_pf.cols, m_c6_pf.cols, false, false, false, .{});
    try std.testing.expectEqual(@as(u8, 51), fake.order_log[0]); // gemm_p3tri_c6_sdot4_bm128_bn64

    // Metal 4 cid=9 & cid=38 AoS sk16 parity routing
    k.is_metal = true;
    var m_c9 = m_c5_big;
    m_c9.rows = 4096;
    m_c9.uniform_cid = 9;
    fake.order_len = 0;
    try launchMatmul(fake.device(), undefined, k, m_c9, 0x3000_0000, 0x4000_0000, 0, 0, 1, m_c9.rows, m_c9.cols, m_c9.cols, false, false, false, .{});
    try std.testing.expectEqual(@as(u8, 40), fake.order_log[0]);

    var m_c38_exp = m_down;
    m_c38_exp.uniform_cid = 38;
    fake.order_len = 0;
    try launchMatmul(fake.device(), undefined, k, m_c38_exp, 0x3000_0000, 0x4000_0000, 0x5000_0000, 0, 1, m_c38_exp.rows, m_c38_exp.cols, m_c38_exp.cols, false, false, false, .{});
    try std.testing.expectEqual(@as(u8, 43), fake.order_log[0]);
}
