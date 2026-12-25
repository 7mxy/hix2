//! DeepSeek-V4.1 Metal Kernel Parity (vs CPU f64 Oracle) & Standalone 10s Microbench Gate
//!
//! Tests:
//!   - HI2 v6.2 Metal codec (mixed AoS + SoA, outer_svh, rot_out=1/128, blk_scale, FWHT-128 quant,
//!     SIMD32 GEMV, two-pass decode_to_i8 + Metal 4 NAX matmul2d prefill)
//!   - DeepSeek-V4.1 Delayed mHC (gates + Sinkhorn-20 + pre_mix + combine + collapse)
//!   - DeepSeek-V4.1 Sparse MLA (YaRN partial RoPE + inverse RoPE, 2:1 compress pool,
//!     32-head indexer score + topk + candidate blocks, causal SWA + sparse MLA + attn_sink)
//!   - DeepSeek-V4.1 MoE (sqrtsoftplus + noaux_tc router, clamped SwiGLU, moe_accum, BF16 dense GEMV)
//!
//! Run:
//!   `hix2 test deepseek41 --backend metal`
//!   `hix2 bench deepseek41-kernels --backend metal --iters 50`

const std = @import("std");
const abi = @import("abi");
const util = @import("util");
const hal = @import("../../hal/hal.zig");
const arena_mod = @import("../../mem/arena.zig");
const hi2_v6 = @import("../../loader/hi2_v6.zig");
const hi2_blob = @import("../../loader/hi2_blob.zig");
const st_dir_mod = @import("../../loader/safetensors_dir.zig");
const engram_mod = @import("engram.zig");
const mtp_mod = @import("mtp.zig");
const aql_graph = @import("../../hal/aql_graph.zig");
const mxfp_quant = @import("../../quant/mxfp.zig");
const trellismx_mod = @import("trellismx.zig");

const xs32 = util.common.xs32;

const Hix2V6UnrotOut128ArgsMetal = extern struct {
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

const Hix2Ds41Bf16GemvArgs = extern struct {
    x_va: u64,
    w_va: u64,
    out_va: u64,
    m_tokens: u32,
    n_rows: u32,
    k_cols: u32,
    w_is_bf16: u32,
    out_f32: u32,
    pad0: u32 = 0,
};

pub const MetalKernels = struct {
    // HI2 v6
    fwht_quant_i8: hal.KernelDesc,
    v6_gemv_a8: hal.KernelDesc,
    v6_gemv_a8_sk8: hal.KernelDesc,
    v6_gemv_a8_sk16: hal.KernelDesc,
    v6_gemv_a8_dsv41_sk16: hal.KernelDesc,
    v6_gemv_a8_dsv41_sk16_h4: hal.KernelDesc,
    v6_gemv_a8_dsv41_sk8_h4: hal.KernelDesc,
    v6_gemv_a8_dsv41_soa_u4: hal.KernelDesc,
    v6_gemv_a8_dsv41_c32_h4: hal.KernelDesc,
    v6_gemv_a8_dsv41_soa_mlp: ?hal.KernelDesc,
    v6_gemv_a8_dsv41_soa_u4_c32: ?hal.KernelDesc,
    v6_gemv_a8_dsv41_soa_u4_c32_r2: ?hal.KernelDesc,
    v6_gemv_a8_dsv41_soa_u4_c32_s16: ?hal.KernelDesc,
    v6_gemv_a8_dsv41_soa_shfl: ?hal.KernelDesc,
    v6_gemv_a8_dsv41_soa_h4: ?hal.KernelDesc,
    v6_gemv_a8_dsv41_soa_coal: ?hal.KernelDesc,
    v6_gemv_qkv_soa_coal: ?hal.KernelDesc,
    v6_moe_m1_w13_coal: ?hal.KernelDesc,
    v6_gemv_a8_dsv41_soa_h4_m8: ?hal.KernelDesc,
    v6_moe_bucketed_soa_h4: ?hal.KernelDesc,
    v6_moe_bucketed_w13_soa_h4: ?hal.KernelDesc,
    v6_moe_bucketed_soa_h4_w4: ?hal.KernelDesc,
    v6_moe_bucketed_w13_soa_h4_opt: ?hal.KernelDesc,
    v6_gemv_a8_dsv41_p8_r4: ?hal.KernelDesc,
    v6_gemv_a8_dsv41_p8_r4_m8: ?hal.KernelDesc,
    v6_p8_nax_16x64: ?hal.KernelDesc,
    v6_gemv_qkv_p8_r4: ?hal.KernelDesc,
    v6_gemv_qkv_soa_h4: ?hal.KernelDesc,
    v6_moe_m1_w13_swiglu: ?hal.KernelDesc,
    ds41_rmsnorm_fwht_i8: ?hal.KernelDesc,
    v6_gemv_a8_dsv41_sk8_r2: hal.KernelDesc,
    v6_gemv_a8_sk16_m8: hal.KernelDesc,
    v6_gemv_a8_dsv41_sk16_m8: hal.KernelDesc,
    v6_wo_a_dsv41_sk16_m8: hal.KernelDesc,
    v6_wo_a_tg_nax_64x64: hal.KernelDesc,
    v6_wo_a_pf_nax_64x64_2p: ?hal.KernelDesc,
    fwht_quant_i8_grouped: ?hal.KernelDesc,
    v6_gemv_a8_bucketed: hal.KernelDesc,
    v6_gemv_a8_dsv41_bucketed_sk16: hal.KernelDesc,
    v6_gemv_a8_dsv41_bucketed_lds_u4: hal.KernelDesc,
    v6_moe_nax_bucketed: hal.KernelDesc,
    v6_moe_nax_bucketed_bm64: hal.KernelDesc,
    v6_moe_nax_bucketed_bm64_bk128: ?hal.KernelDesc,
    v6_moe_nax_bucketed_bm64_bk128_z: ?hal.KernelDesc,
    v6_moe_nax_bucketed_bm64_bk128_chunked: ?hal.KernelDesc,
    v6_moe_nax_bk128_shfl: ?hal.KernelDesc,
    v6_moe_w13_swiglu_bm64_bk128: ?hal.KernelDesc,
    v6_moe_nax_bucketed_bm64_bn128: ?hal.KernelDesc,
    v6_moe_pf_direct_nax: ?hal.KernelDesc,
    moe_gather_x: hal.KernelDesc,
    v6_pf_tg_nax_64x64: hal.KernelDesc,
    v6_decode_i8_nosoa: hal.KernelDesc,
    v6_decode_i8_soa: hal.KernelDesc,
    v6_decode_i8_soa_u4: hal.KernelDesc,
    v6_decode_batch_i8_soa_u4: hal.KernelDesc,
    v6_pf_nax_64x32: hal.KernelDesc,
    v6_pf_nax_64x64: hal.KernelDesc,
    v6_pf_dot4_32x128x64_soa: ?hal.KernelDesc,
    v6_pf_dot4_32x128x64_soa_fast: ?hal.KernelDesc,
    v6_mul_row_scale: hal.KernelDesc,
    v6_unrot_out_128: hal.KernelDesc,
    // DSV41 mHC
    embed_gather: hal.KernelDesc,
    rmsnorm: hal.KernelDesc,
    mhc_gates: hal.KernelDesc,
    mhc_gates_p1: hal.KernelDesc,
    mhc_gates_p1_gemm: ?hal.KernelDesc,
    mhc_gates_p1_r25: ?hal.KernelDesc,
    mhc_gates_p2: hal.KernelDesc,
    mhc_gates_pf_nax: ?hal.KernelDesc,
    mhc_gates_pf_sq_p2: ?hal.KernelDesc,
    mhc_pre_mix: hal.KernelDesc,
    mhc_combine: hal.KernelDesc,
    mhc_collapse: hal.KernelDesc,
    // DSV41 Sparse MLA
    rope_partial: hal.KernelDesc,
    kv_window_store: hal.KernelDesc,
    compress_pool: hal.KernelDesc,
    indexer_score: hal.KernelDesc,
    indexer_score_b8: hal.KernelDesc,
    indexer_score_bm32: hal.KernelDesc,
    indexer_score_m1_nax: ?hal.KernelDesc,
    indexer_score_nax: hal.KernelDesc,
    indexer_topk: hal.KernelDesc,
    indexer_topk_p1: ?hal.KernelDesc,
    indexer_topk_fin: ?hal.KernelDesc,
    idx_k_quant_i8: ?hal.KernelDesc,
    indexer_score_i8_m1_nax: ?hal.KernelDesc,
    indexer_score_i8_nax: ?hal.KernelDesc,
    sparse_mla: hal.KernelDesc,
    sparse_mla_mqa8: hal.KernelDesc,
    sparse_mla_mqa_nax: ?hal.KernelDesc,
    sparse_mla_mqa_nax_64h: ?hal.KernelDesc,
    kv_quant_i8_g32: ?hal.KernelDesc,
    sparse_mla_mqa_i8_nax: ?hal.KernelDesc,
    sparse_mla_mqa_i8_nax_64h: ?hal.KernelDesc,
    sparse_mla_splitk_reduce: hal.KernelDesc,
    strided_copy_2d: hal.KernelDesc,
    // DSV41 MoE + LM Head
    router: hal.KernelDesc,
    router_p1: hal.KernelDesc,
    router_p2: hal.KernelDesc,
    router_pf_nax: ?hal.KernelDesc,
    router_p2_raw: ?hal.KernelDesc,
    clamped_swiglu: hal.KernelDesc,
    moe_accum: hal.KernelDesc,
    moe_accum_mhc_combine: ?hal.KernelDesc,
    dense_bf16_gemv: hal.KernelDesc,
    dense_bf16_gemm: ?hal.KernelDesc,
    moe_bucket: hal.KernelDesc,
    moe_make_chunks: ?hal.KernelDesc,

    pub fn load(allocator: std.mem.Allocator, io: std.Io, device: hal.DeviceHAL, hsaco_dir: []const u8) !MetalKernels {
        return loadEx(allocator, io, device, hsaco_dir, true);
    }

    pub fn loadEx(allocator: std.mem.Allocator, io: std.Io, device: hal.DeviceHAL, hsaco_dir: []const u8, is_metal: bool) !MetalKernels {
        const v6_mod = try device.loadHsacoFile(allocator, io, 0, hsaco_dir, "hi2_v6.hsaco");
        const v5_mod = if (!is_metal) try device.loadHsacoFile(allocator, io, 0, hsaco_dir, "hi2_v5.hsaco") else v6_mod;
        const mhc_mod = try device.loadHsacoFile(allocator, io, 0, hsaco_dir, "dsv41_mhc.hsaco");
        const mla_mod = try device.loadHsacoFile(allocator, io, 0, hsaco_dir, "dsv41_sparse_mla.hsaco");
        const moe_mod = try device.loadHsacoFile(allocator, io, 0, hsaco_dir, "dsv41_moe.hsaco");
        const zero_k: hal.KernelDesc = std.mem.zeroes(hal.KernelDesc);
        return .{
            .fwht_quant_i8 = try device.getKernel(if (is_metal) v6_mod else v5_mod, "hix2_v5_fwht_quant_i8"),
            .v6_gemv_a8 = try device.getKernel(v6_mod, "hix2_v6_gemv_a8"),
            .v6_gemv_a8_sk8 = if (is_metal) try device.getKernel(v6_mod, "hix2_v6_gemv_a8_sk8") else try device.getKernel(v6_mod, "hix2_v6_gemv_a8_cta_sk4"),
            .v6_gemv_a8_sk16 = if (is_metal) try device.getKernel(v6_mod, "hix2_v6_gemv_a8_sk16") else zero_k,
            .v6_gemv_a8_dsv41_sk16 = if (is_metal) try device.getKernel(v6_mod, "hix2_v6_gemv_a8_dsv41_sk16") else zero_k,
            .v6_gemv_a8_dsv41_sk16_h4 = if (is_metal) try device.getKernel(v6_mod, "hix2_v6_gemv_a8_dsv41_sk16_h4") else zero_k,
            .v6_gemv_a8_dsv41_sk8_h4 = if (is_metal) try device.getKernel(v6_mod, "hix2_v6_gemv_a8_dsv41_sk8_h4") else zero_k,
            .v6_gemv_a8_dsv41_soa_u4 = if (is_metal) try device.getKernel(v6_mod, "hix2_v6_gemv_a8_dsv41_soa_u4") else zero_k,
            .v6_gemv_a8_dsv41_c32_h4 = if (is_metal) try device.getKernel(v6_mod, "hix2_v6_gemv_a8_dsv41_lds_u4_c32_h4") else zero_k,
            .v6_gemv_a8_dsv41_soa_mlp = if (is_metal) device.getKernel(v6_mod, "hix2_v6_gemv_a8_dsv41_soa_mlp") catch null else null,
            .v6_gemv_a8_dsv41_soa_u4_c32 = if (is_metal) device.getKernel(v6_mod, "hix2_v6_gemv_a8_dsv41_soa_u4_c32") catch null else null,
            .v6_gemv_a8_dsv41_soa_u4_c32_r2 = if (is_metal) device.getKernel(v6_mod, "hix2_v6_gemv_a8_dsv41_soa_u4_c32_r2") catch null else null,
            .v6_gemv_a8_dsv41_soa_u4_c32_s16 = if (is_metal) device.getKernel(v6_mod, "hix2_v6_gemv_a8_dsv41_soa_u4_c32_s16") catch null else null,
            .v6_gemv_a8_dsv41_soa_shfl = if (is_metal) device.getKernel(v6_mod, "hix2_v6_gemv_a8_dsv41_soa_shfl") catch null else null,
            .v6_gemv_a8_dsv41_soa_h4 = if (is_metal) device.getKernel(v6_mod, "hix2_v6_gemv_a8_dsv41_soa_h4") catch null else null,
            .v6_gemv_a8_dsv41_soa_coal = if (is_metal) device.getKernel(v6_mod, "hix2_v6_gemv_a8_dsv41_soa_coal") catch null else null,
            .v6_gemv_qkv_soa_coal = if (is_metal) device.getKernel(v6_mod, "hix2_v6_gemv_qkv_soa_coal") catch null else null,
            .v6_moe_m1_w13_coal = if (is_metal) device.getKernel(v6_mod, "hix2_v6_moe_m1_w13_coal") catch null else null,
            .v6_gemv_a8_dsv41_soa_h4_m8 = if (is_metal) device.getKernel(v6_mod, "hix2_v6_gemv_a8_dsv41_soa_h4_m8") catch null else null,
            .v6_moe_bucketed_soa_h4 = if (is_metal) device.getKernel(v6_mod, "hix2_v6_moe_bucketed_soa_h4") catch null else null,
            .v6_moe_bucketed_w13_soa_h4 = if (is_metal) device.getKernel(v6_mod, "hix2_v6_moe_bucketed_w13_soa_h4") catch null else null,
            .v6_moe_bucketed_soa_h4_w4 = if (is_metal) device.getKernel(v6_mod, "hix2_v6_moe_bucketed_soa_h4_w4") catch null else null,
            .v6_moe_bucketed_w13_soa_h4_opt = if (is_metal) device.getKernel(v6_mod, "hix2_v6_moe_bucketed_w13_soa_h4_opt") catch null else null,
            .v6_gemv_a8_dsv41_p8_r4 = if (is_metal) device.getKernel(v6_mod, "hix2_v6_gemv_a8_dsv41_p8_r4") catch null else null,
            .v6_gemv_a8_dsv41_p8_r4_m8 = if (is_metal) device.getKernel(v6_mod, "hix2_v6_gemv_a8_dsv41_p8_r4_m8") catch null else null,
            .v6_p8_nax_16x64 = if (is_metal) device.getKernel(v6_mod, "hix2_v6_p8_nax_16x64") catch null else null,
            .v6_gemv_qkv_p8_r4 = if (is_metal) device.getKernel(v6_mod, "hix2_v6_gemv_qkv_p8_r4") catch null else null,
            .v6_gemv_qkv_soa_h4 = if (is_metal) device.getKernel(v6_mod, "hix2_v6_gemv_qkv_soa_h4") catch null else null,
            .v6_moe_m1_w13_swiglu = if (is_metal) device.getKernel(v6_mod, "hix2_v6_moe_m1_w13_swiglu") catch null else null,
            .ds41_rmsnorm_fwht_i8 = device.getKernel(if (is_metal) v6_mod else moe_mod, "hix2_ds41_rmsnorm_fwht_i8") catch null,
            .v6_gemv_a8_dsv41_sk8_r2 = if (is_metal) try device.getKernel(v6_mod, "hix2_v6_gemv_a8_dsv41_sk8_r2") else zero_k,
            .v6_gemv_a8_sk16_m8 = if (is_metal) try device.getKernel(v6_mod, "hix2_v6_gemv_a8_sk16_m8") else zero_k,
            .v6_gemv_a8_dsv41_sk16_m8 = if (is_metal) try device.getKernel(v6_mod, "hix2_v6_gemv_a8_dsv41_sk16_m8") else zero_k,
            .v6_wo_a_dsv41_sk16_m8 = if (is_metal) try device.getKernel(v6_mod, "hix2_v6_wo_a_dsv41_sk16_m8") else zero_k,
            .v6_wo_a_tg_nax_64x64 = if (is_metal) try device.getKernel(v6_mod, "hix2_v6_wo_a_tg_nax_64x64") else zero_k,
            .v6_wo_a_pf_nax_64x64_2p = if (is_metal) device.getKernel(v6_mod, "hix2_v6_wo_a_pf_nax_64x64_2p") catch null else null,
            .fwht_quant_i8_grouped = if (is_metal) device.getKernel(v6_mod, "hix2_v5_fwht_quant_i8_grouped") catch null else null,
            .v6_gemv_a8_bucketed = if (is_metal) try device.getKernel(v6_mod, "hix2_v6_gemv_a8_bucketed") else try device.getKernel(v6_mod, "hix2_v6_gemv_a8_plain8_soa_m4"),
            .v6_gemv_a8_dsv41_bucketed_sk16 = if (is_metal) try device.getKernel(v6_mod, "hix2_v6_gemv_a8_dsv41_bucketed_sk16") else zero_k,
            .v6_gemv_a8_dsv41_bucketed_lds_u4 = if (is_metal) try device.getKernel(v6_mod, "hix2_v6_gemv_a8_dsv41_bucketed_lds_u4") else zero_k,
            .v6_moe_nax_bucketed = if (is_metal) try device.getKernel(v6_mod, "hix2_v6_moe_nax_bucketed") else zero_k,
            .v6_moe_nax_bucketed_bm64 = if (is_metal) try device.getKernel(v6_mod, "hix2_v6_moe_nax_bucketed_bm64") else zero_k,
            .v6_moe_nax_bucketed_bm64_bk128 = if (is_metal) device.getKernel(v6_mod, "hix2_v6_moe_nax_bucketed_bm64_bk128") catch null else null,
            .v6_moe_nax_bucketed_bm64_bk128_z = if (is_metal) device.getKernel(v6_mod, "hix2_v6_moe_nax_bucketed_bm64_bk128_z") catch null else null,
            .v6_moe_nax_bucketed_bm64_bk128_chunked = if (is_metal) device.getKernel(v6_mod, "hix2_v6_moe_nax_bucketed_bm64_bk128_chunked") catch null else null,
            .v6_moe_nax_bk128_shfl = if (is_metal) device.getKernel(v6_mod, "hix2_v6_moe_nax_bk128_shfl") catch null else null,
            .v6_moe_w13_swiglu_bm64_bk128 = if (is_metal) device.getKernel(v6_mod, "hix2_v6_moe_w13_swiglu_bm64_bk128") catch null else null,
            .v6_moe_nax_bucketed_bm64_bn128 = if (is_metal) device.getKernel(v6_mod, "hix2_v6_moe_nax_bucketed_bm64_bn128") catch null else null,
            .v6_moe_pf_direct_nax = if (is_metal) device.getKernel(v6_mod, "hix2_v6_moe_pf_direct_nax") catch null else null,
            .moe_gather_x = if (is_metal) try device.getKernel(v6_mod, "hix2_ds41_moe_gather_x") else zero_k,
            .v6_pf_tg_nax_64x64 = if (is_metal) try device.getKernel(v6_mod, "hix2_v6_pf_tg_nax_64x64") else zero_k,
            .v6_decode_i8_nosoa = if (is_metal) try device.getKernel(v6_mod, "hix2_v6_decode_to_i8_nosoa") else zero_k,
            .v6_decode_i8_soa = if (is_metal) try device.getKernel(v6_mod, "hix2_v6_decode_to_i8_soa") else zero_k,
            .v6_decode_i8_soa_u4 = if (is_metal) try device.getKernel(v6_mod, "hix2_v6_decode_to_i8_soa_u4") else zero_k,
            .v6_decode_batch_i8_soa_u4 = if (is_metal) try device.getKernel(v6_mod, "hix2_v6_decode_batch_to_i8_soa_u4") else zero_k,
            .v6_pf_nax_64x32 = if (is_metal) try device.getKernel(v6_mod, "hix2_v6_pf_nax_64x32") else zero_k,
            .v6_pf_nax_64x64 = if (is_metal) try device.getKernel(v6_mod, "hix2_v6_pf_nax_64x64") else zero_k,
            .v6_pf_dot4_32x128x64_soa = if (!is_metal) device.getKernel(v6_mod, "hix2_v6_pf_dot4_32x128x64_soa") catch null else null,
            .v6_pf_dot4_32x128x64_soa_fast = if (!is_metal) device.getKernel(v6_mod, "hix2_v6_pf_dot4_32x128x64_soa_fast") catch null else null,
            .v6_mul_row_scale = if (is_metal) try device.getKernel(v6_mod, "hix2_v6_mul_row_scale") else zero_k,
            .v6_unrot_out_128 = try device.getKernel(v6_mod, "hix2_v6_unrot_out_128"),
            .embed_gather = try device.getKernel(mhc_mod, "hix2_ds41_embed_gather"),
            .rmsnorm = try device.getKernel(mhc_mod, "hix2_ds41_rmsnorm"),
            .mhc_gates = try device.getKernel(mhc_mod, "hix2_ds41_mhc_gates"),
            .mhc_gates_p1 = try device.getKernel(mhc_mod, "hix2_ds41_mhc_gates_p1"),
            .mhc_gates_p1_gemm = if (!is_metal) device.getKernel(mhc_mod, "hix2_ds41_mhc_gates_p1_gemm") catch null else null,
            .mhc_gates_p1_r25 = device.getKernel(mhc_mod, "hix2_ds41_mhc_gates_p1_r25") catch null,
            .mhc_gates_p2 = try device.getKernel(mhc_mod, "hix2_ds41_mhc_gates_p2"),
            .mhc_gates_pf_nax = device.getKernel(mhc_mod, "hix2_ds41_mhc_gates_pf_nax") catch null,
            .mhc_gates_pf_sq_p2 = device.getKernel(mhc_mod, "hix2_ds41_mhc_gates_pf_sq_p2") catch null,
            .mhc_pre_mix = try device.getKernel(mhc_mod, "hix2_ds41_mhc_pre_mix"),
            .mhc_combine = try device.getKernel(mhc_mod, "hix2_ds41_mhc_combine"),
            .mhc_collapse = try device.getKernel(mhc_mod, "hix2_ds41_mhc_collapse"),
            .rope_partial = try device.getKernel(mla_mod, "hix2_ds41_rope_partial"),
            .kv_window_store = try device.getKernel(mla_mod, "hix2_ds41_kv_window_store"),
            .compress_pool = try device.getKernel(mla_mod, "hix2_ds41_compress_pool"),
            .indexer_score = try device.getKernel(mla_mod, "hix2_ds41_indexer_score"),
            .indexer_score_b8 = try device.getKernel(mla_mod, "hix2_ds41_indexer_score_b8"),
            .indexer_score_bm32 = if (!is_metal) try device.getKernel(mla_mod, "hix2_ds41_indexer_score_bm32") else zero_k,
            .indexer_score_m1_nax = if (is_metal) device.getKernel(mla_mod, "hix2_ds41_indexer_score_m1_nax") catch null else null,
            .indexer_score_nax = if (is_metal) try device.getKernel(mla_mod, "hix2_ds41_indexer_score_nax") else zero_k,
            .indexer_topk = try device.getKernel(mla_mod, "hix2_ds41_indexer_topk"),
            .indexer_topk_p1 = device.getKernel(mla_mod, "hix2_ds41_indexer_topk_p1") catch null,
            .indexer_topk_fin = device.getKernel(mla_mod, "hix2_ds41_indexer_topk_fin") catch null,
            .idx_k_quant_i8 = device.getKernel(mla_mod, "hix2_ds41_idx_k_quant_i8") catch null,
            .indexer_score_i8_m1_nax = device.getKernel(mla_mod, "hix2_ds41_indexer_score_i8_m1_nax") catch null,
            .indexer_score_i8_nax = device.getKernel(mla_mod, "hix2_ds41_indexer_score_i8_nax") catch null,
            .sparse_mla = try device.getKernel(mla_mod, "hix2_ds41_sparse_mla"),
            .sparse_mla_mqa8 = if (!is_metal) try device.getKernel(mla_mod, "hix2_ds41_sparse_mla_mqa8") else zero_k,
            .sparse_mla_mqa_nax = if (is_metal) device.getKernel(mla_mod, "hix2_ds41_sparse_mla_mqa_nax") catch null else null,
            .sparse_mla_mqa_nax_64h = if (is_metal) device.getKernel(mla_mod, "hix2_ds41_sparse_mla_mqa_nax_64h") catch null else null,
            .kv_quant_i8_g32 = if (is_metal) device.getKernel(mla_mod, "hix2_ds41_kv_quant_i8_g32") catch null else null,
            .sparse_mla_mqa_i8_nax = if (is_metal) device.getKernel(mla_mod, "hix2_ds41_sparse_mla_mqa_i8_nax") catch null else null,
            .sparse_mla_mqa_i8_nax_64h = if (is_metal) device.getKernel(mla_mod, "hix2_ds41_sparse_mla_mqa_i8_nax_64h") catch null else null,
            .sparse_mla_splitk_reduce = if (is_metal) try device.getKernel(mla_mod, "hix2_ds41_sparse_mla_splitk_reduce") else zero_k,
            .strided_copy_2d = try device.getKernel(mla_mod, "hix2_ds41_strided_copy_2d"),
            .router = try device.getKernel(moe_mod, "hix2_ds41_router"),
            .router_p1 = try device.getKernel(moe_mod, "hix2_ds41_router_p1"),
            .router_p2 = try device.getKernel(moe_mod, "hix2_ds41_router_p2"),
            .router_pf_nax = device.getKernel(moe_mod, "hix2_ds41_router_pf_nax") catch null,
            .router_p2_raw = device.getKernel(moe_mod, "hix2_ds41_router_p2_raw") catch null,
            .clamped_swiglu = try device.getKernel(moe_mod, "hix2_ds41_clamped_swiglu"),
            .moe_accum = try device.getKernel(moe_mod, "hix2_ds41_moe_accum"),
            .moe_accum_mhc_combine = device.getKernel(moe_mod, "hix2_ds41_moe_accum_mhc_combine") catch null,
            .dense_bf16_gemv = try device.getKernel(moe_mod, "hix2_ds41_dense_bf16_gemv"),
            .dense_bf16_gemm = device.getKernel(moe_mod, "hix2_ds41_dense_bf16_gemm") catch null,
            .moe_bucket = try device.getKernel(moe_mod, "hix2_ds41_moe_bucket"),
            .moe_make_chunks = device.getKernel(moe_mod, "hix2_ds41_moe_make_chunks") catch null,
        };
    }
};

const Ctx = struct {
    allocator: std.mem.Allocator,
    io: std.Io,
    device: hal.DeviceHAL,
    q: hal.QueueHandle,
    sig: *hal.Signal,
    k: *const MetalKernels,
    arena: *arena_mod.VramArena,
};

fn launch(c: Ctx, kd: hal.KernelDesc, grid: [3]u32, block: [3]u32, args: anytype) !void {
    try c.device.submitKernel(c.q, kd, grid, block, 0, std.mem.asBytes(&args), c.sig);
    try c.device.waitSignal(c.q, c.sig, 10_000_000_000);
}

fn f32ToBf16(x: f32) u16 {
    const bits: u32 = @bitCast(x);
    return @truncate((bits +% 0x7fff +% ((bits >> 16) & 1)) >> 16);
}

fn bf16ToF64(b: u16) f64 {
    const u: u32 = @as(u32, b) << 16;
    return @floatCast(@as(f32, @bitCast(u)));
}

fn fillDetBf16(buf: []u16, seed: u32, scale: f32) void {
    var rng = seed;
    for (buf) |*v| {
        const r: i32 = @as(i32, @intCast(xs32(&rng) % 199)) - 99;
        v.* = f32ToBf16(@as(f32, @floatFromInt(r)) * scale);
    }
}

fn fillDetF32(buf: []f32, seed: u32, scale: f32) void {
    var rng = seed;
    for (buf) |*v| {
        const r: i32 = @as(i32, @intCast(xs32(&rng) % 199)) - 99;
        v.* = @as(f32, @floatFromInt(r)) * scale;
    }
}

fn report(out: anytype, name: []const u8, st: util.common.ErrorStats, rel_tol: f64) !void {
    if (st.exceedsRel(rel_tol)) {
        try out.print("[FAIL] {s}: rel_l2={e:.4} max_abs={e:.4} (tol={e:.2})\n", .{
            name, st.rel_l2, st.max_abs, rel_tol,
        });
        return error.VerificationFailed;
    }
    try out.print("[PASS] {s}: rel_l2={e:.4} max_abs={e:.4}\n", .{ name, st.rel_l2, st.max_abs });
}

const SynthV6 = struct {
    allocator: std.mem.Allocator,
    codes: []u32,
    tile_off: []u32,
    tile_cid: []u8,
    row_scale: []f32,
    blk_scale: ?[]u16,
    blob: []align(64) u8,

    fn deinit(self: *SynthV6) void {
        if (self.blk_scale) |bs| self.allocator.free(bs);
        self.allocator.free(self.codes);
        self.allocator.free(self.tile_off);
        self.allocator.free(self.tile_cid);
        self.allocator.free(self.row_scale);
        self.allocator.free(self.blob);
    }
};

fn buildSynthV6(
    allocator: std.mem.Allocator,
    r_total: u32,
    k_cols: u32,
    cid_pattern: []const u8,
    rot_out: u16,
    outer_svh: bool,
    blk_k: u32,
    seed: u32,
) !SynthV6 {
    var rng = seed;
    const n_rt = r_total / hi2_v6.TILE_H_V6;
    const n_kt = k_cols / hi2_v6.TILE_W_V6;
    const n_tiles = @as(usize, n_rt) * n_kt;

    const tile_cid = try allocator.alloc(u8, n_tiles);
    errdefer allocator.free(tile_cid);
    const tile_off = try allocator.alloc(u32, n_tiles + 1);
    errdefer allocator.free(tile_off);

    var cur_w: u32 = 0;
    for (0..n_tiles) |ti| {
        const cid = cid_pattern[ti % cid_pattern.len];
        tile_cid[ti] = cid;
        tile_off[ti] = cur_w;
        cur_w += (try hi2_v6.codeSpec(cid)).n_words;
    }
    tile_off[n_tiles] = cur_w;

    const codes = try allocator.alloc(u32, cur_w);
    errdefer allocator.free(codes);
    for (0..n_tiles) |ti| {
        const cid = tile_cid[ti];
        const w0 = tile_off[ti];
        const w1 = tile_off[ti + 1];
        if (cid == hi2_v6.PLAIN8_CODE_ID) {
            for (w0..w1) |wi| {
                var pw: u32 = 0;
                for (0..4) |bi| {
                    const sv: i8 = @intCast(@as(i32, @intCast(xs32(&rng) % 121)) - 60);
                    pw |= @as(u32, @as(u8, @bitCast(sv))) << @intCast(bi * 8);
                }
                codes[wi] = pw;
            }
        } else {
            for (w0..w1) |wi| codes[wi] = xs32(&rng);
        }
    }

    const row_scale = try allocator.alloc(f32, r_total);
    errdefer allocator.free(row_scale);
    for (row_scale, 0..) |*rs, ri| {
        const mag = @as(f32, @floatFromInt((xs32(&rng) % 70) + 15)) * 0.0005;
        rs.* = if ((ri & 1) == 1) -mag else mag;
    }

    const blk_scale_opt: ?[]u16 = if (blk_k > 0) blk: {
        const n_blk = k_cols / blk_k;
        const bs = try allocator.alloc(u16, @as(usize, r_total) * n_blk);
        for (bs) |*v| v.* = @bitCast(@as(f16, @floatCast(0.35 + 0.15 * @as(f64, @floatFromInt(xs32(&rng) % 9)))));
        break :blk bs;
    } else null;
    errdefer if (blk_scale_opt) |bs| allocator.free(bs);

    const blob = try hi2_v6.buildHi2V6Blob(allocator, .{
        .num_slices = 1,
        .r_slice = r_total,
        .k_pad = k_cols,
        .codes = codes,
        .tile_off = tile_off,
        .tile_code_id = tile_cid,
        .row_scale = row_scale,
        .rot_in = 128,
        .rot_out = rot_out,
        .outer_svh = outer_svh,
        .col_seed = hi2_v6.SEED_COL,
        .row_seed = hi2_v6.SEED_ROW_V6,
        .blk_scale = blk_scale_opt,
        .blk_k = blk_k,
    });
    errdefer allocator.free(blob);

    return .{
        .allocator = allocator,
        .codes = codes,
        .tile_off = tile_off,
        .tile_cid = tile_cid,
        .row_scale = row_scale,
        .blk_scale = blk_scale_opt,
        .blob = blob,
    };
}

fn testHi2V6Case(
    c: Ctx,
    label: []const u8,
    m_tokens: u32,
    r_total: u32,
    k_cols: u32,
    cid_pattern: []const u8,
    rot_out: u16,
    outer_svh: bool,
    blk_k: u32,
    is_prefill_nax: bool,
    out: anytype,
) !void {
    const saved = c.arena.mark();
    defer c.arena.reset(saved);

    var synth = try buildSynthV6(c.allocator, r_total, k_cols, cid_pattern, rot_out, outer_svh, blk_k, 0xA1B2_0001 ^ r_total ^ m_tokens);
    defer synth.deinit();

    const blob_dev = try c.arena.allocUpload(c.device, synth.blob, 256);
    var desc_host: [1]abi.Hix2Hi2V6Desc = undefined;
    try hi2_blob.fillV6DescsFromBlob(synth.blob, blob_dev.va, &desc_host);
    const desc_dev = try c.arena.allocUpload(c.device, std.mem.sliceAsBytes(&desc_host), 128);

    const x_f16 = try c.allocator.alloc(u16, @as(usize, m_tokens) * k_cols);
    defer c.allocator.free(x_f16);
    util.common.fillDetF16(x_f16, 0x7171_2222 ^ m_tokens ^ r_total, 0.01);
    const x_f32 = try c.allocator.alloc(f32, x_f16.len);
    defer c.allocator.free(x_f32);
    for (x_f16, x_f32) |hv, *fv| fv.* = @floatCast(@as(f16, @bitCast(hv)));

    const x_dev = try c.arena.allocUpload(c.device, std.mem.sliceAsBytes(x_f16), 256);
    const x_i8_dev = try c.arena.alloc(@as(usize, m_tokens) * k_cols, 256);
    const x_sc_dev = try c.arena.alloc(@as(usize, m_tokens) * 4, 128);
    const out_dev = try c.arena.alloc(@as(usize, m_tokens) * r_total * 4, 256);

    try launch(c, c.k.fwht_quant_i8, .{ m_tokens, 1, 1 }, .{ 256, 1, 1 }, abi.Hix2FwhtQuantI8Args{
        .x_va = x_dev.va,
        .inv_col_scale_va = 0,
        .experts_desc_va = 0,
        .router_ids_va = 0,
        .out_i8_va = x_i8_dev.va,
        .out_sc_va = x_sc_dev.va,
        .n_rows = m_tokens,
        .x_src_div = 1,
        .expert_mod = 1,
        .k_cols = k_cols,
        .rot_in = 128,
        .swiglu_mode = abi.HIX2_ACT_SWIGLU_NONE,
        .gate_cap = 0.0,
        .up_cap = 0.0,
        .col_off = 0,
        .seed = hi2_v6.SEED_COL,
    });

    const d6 = desc_host[0];
    const is_soa = (d6.flags & abi.HIX2_HI2V6_FLAG_SOA) != 0;
    const apply_rs = (d6.flags & abi.HIX2_HI2V6_FLAG_APPLY_RS) != 0;

    if (is_prefill_nax) {
        const w_i8_dev = try c.arena.alloc(@as(usize, r_total) * k_cols, 256);
        const n_rt = r_total / 16;
        const n_kt = k_cols / 16;
        const n_tiles = n_rt * n_kt;
        try launch(c, if (is_soa) c.k.v6_decode_i8_soa else c.k.v6_decode_i8_nosoa, .{ (n_tiles + 7) / 8, 1, 1 }, .{ 256, 1, 1 }, abi.Hix2V6DecodeToI8Args{
            .desc_va = desc_dev.va,
            .out_i8_va = w_i8_dev.va,
            .r0 = 0,
            .ns = r_total,
            .n_kt = n_kt,
            ._pad = 0,
        });
        const pf_flags: u32 = abi.HIX2_V6_PF_FLAG_OUT_F32 | (if (apply_rs) abi.HIX2_V6_PF_FLAG_APPLY_RS else 0);
        const use_64 = std.mem.indexOf(u8, label, "64x64") != null;
        const nax_kd = if (use_64) c.k.v6_pf_nax_64x64 else c.k.v6_pf_nax_64x32;
        const nax_n_blk: u32 = if (use_64) (r_total + 63) / 64 else (r_total + 31) / 32;
        try launch(c, nax_kd, .{ nax_n_blk, (m_tokens + 63) / 64, 1 }, .{ 128, 1, 1 }, abi.Hix2V6PfDot4Args{
            .x_q_va = x_i8_dev.va,
            .x_sc_va = x_sc_dev.va,
            .w_i8_va = w_i8_dev.va,
            .blk_scale_va = d6.blk_scale_va,
            .row_scale_va = d6.row_scale_va,
            .out_va = out_dev.va,
            .M = m_tokens,
            .ns = r_total,
            .K = k_cols,
            .out_stride = r_total,
            .blk_k = d6.blk_k,
            .n_blk = if (d6.blk_k > 0) k_cols / d6.blk_k else 0,
            .flags = pf_flags,
            .split_k = 1,
        });
    } else {
        const is_sk8 = (c.k.v6_gemv_a8.symbol_ptr == c.k.v6_gemv_a8_sk8.symbol_ptr);
        const is_metal_dev = (c.device.gfxTarget(0) == hal.METAL_GFX_TARGET);
        const is_p8_soa = (!is_metal_dev and c.k.v6_gemv_a8.symbol_ptr == c.k.v6_gemv_a8_bucketed.symbol_ptr);
        const blk_x: u32 = if (is_sk8) (if (is_metal_dev) @as(u32, 256) else @as(u32, 128)) else if (is_p8_soa) 128 else 64;
        const grid_y: u32 = if (is_p8_soa) (m_tokens + 3) / 4 else m_tokens;
        try launch(c, c.k.v6_gemv_a8, .{ (r_total + 15) / 16, grid_y, 1 }, .{ blk_x, 1, 1 }, abi.Hix2V5GemvA8Args{
            .x_i8_va = x_i8_dev.va,
            .x_sc_va = x_sc_dev.va,
            .desc_va = desc_dev.va,
            .router_ids_va = 0,
            .out_va = out_dev.va,
            .m_tokens = m_tokens,
            .out_stride = r_total,
            .expert_mod = 1,
            .x_src_div = 1,
            .out_f32 = 1,
            .use_slc = 0,
        });
    }

    if (rot_out > 1) {
        const tiles_total = m_tokens * (r_total / 128);
        try launch(c, c.k.v6_unrot_out_128, .{ (tiles_total + 1) / 2, 1, 1 }, .{ 64, 1, 1 }, Hix2V6UnrotOut128ArgsMetal{
            .in_va = out_dev.va,
            .out_va = out_dev.va,
            .row_scale_va = if (outer_svh) d6.row_scale_va else 0,
            .m_tokens = m_tokens,
            .n_cols = r_total,
            .row_off = 0,
            .seed = hi2_v6.SEED_ROW_V6,
            .is_f32 = 1,
            .out_stride = r_total,
        });
    }

    const ref_f64 = try hi2_v6.evalLinearV6A8SimF64(
        c.allocator,
        x_f32,
        synth.codes,
        synth.tile_off,
        synth.tile_cid,
        synth.row_scale,
        m_tokens,
        r_total,
        k_cols,
        .{
            .rot_in = 128,
            .rot_out = rot_out,
            .outer_svh = outer_svh,
            .col_seed = hi2_v6.SEED_COL,
            .row_seed = hi2_v6.SEED_ROW_V6,
            .blk_scale = synth.blk_scale,
            .blk_k = blk_k,
        },
    );
    defer c.allocator.free(ref_f64);

    const got = try c.allocator.alloc(f32, ref_f64.len);
    defer c.allocator.free(got);
    try c.arena.copyOut(c.device, std.mem.sliceAsBytes(got), out_dev);
    const ref_f32 = try c.allocator.alloc(f32, ref_f64.len);
    defer c.allocator.free(ref_f32);
    for (ref_f64, ref_f32) |v, *dst| dst.* = @floatCast(v);
    try report(out, label, util.common.compareF32(got, ref_f32), 2e-3);
}

fn testMhcAndNorm(c: Ctx, out: anytype) !void {
    const saved = c.arena.mark();
    defer c.arena.reset(saved);

    const M = 2;
    const H = 512;
    const eps: f32 = 1e-20;
    const hc_eps: f32 = 1e-6;
    const sinkhorn_iters: u32 = 20;

    // 1. RMSNorm with BF16 weights + eps=1e-20
    const x_rms = try c.allocator.alloc(u16, M * H);
    defer c.allocator.free(x_rms);
    const w_bf16 = try c.allocator.alloc(u16, H);
    defer c.allocator.free(w_bf16);
    util.common.fillDetF16(x_rms, 101, 0.05);
    fillDetBf16(w_bf16, 102, 0.02);

    const xr_d = try c.arena.allocUpload(c.device, std.mem.sliceAsBytes(x_rms), 128);
    const wb_d = try c.arena.allocUpload(c.device, std.mem.sliceAsBytes(w_bf16), 128);
    const or_d = try c.arena.alloc(M * H * 2, 128);
    try launch(c, c.k.rmsnorm, .{ M, 1, 1 }, .{ 256, 1, 1 }, abi.Hix2Ds41RmsNormArgs{
        .x_va = xr_d.va,
        .w_va = wb_d.va,
        .out_va = or_d.va,
        .m_tokens = M,
        .hidden = H,
        .in_stride = H,
        .out_stride = H,
        .w_is_bf16 = 1,
        .in_is_f32 = 0,
        .out_is_f32 = 0,
        .eps = eps,
    });
    const got_rms = try c.allocator.alloc(u16, M * H);
    defer c.allocator.free(got_rms);
    try c.arena.copyOut(c.device, std.mem.sliceAsBytes(got_rms), or_d);
    const ref_rms = try c.allocator.alloc(f64, M * H);
    defer c.allocator.free(ref_rms);
    for (0..M) |m| {
        var sq: f64 = 0;
        for (0..H) |h| {
            const v = util.common.f16BitsToF64(x_rms[m * H + h]);
            sq += v * v;
        }
        const inv = 1.0 / @sqrt(sq / @as(f64, H) + @as(f64, eps));
        for (0..H) |h| ref_rms[m * H + h] = util.common.f16BitsToF64(x_rms[m * H + h]) * inv * bf16ToF64(w_bf16[h]);
    }
    try report(out, "dsv41_rmsnorm_bf16", util.common.compareF16VsF64(got_rms, ref_rms), 2e-3);

    // 2. Delayed mHC gates + pre_mix + combine + collapse
    const res = try c.allocator.alloc(u16, M * 4 * H);
    defer c.allocator.free(res);
    const fn_w = try c.allocator.alloc(f32, 24 * 4 * H);
    defer c.allocator.free(fn_w);
    const base_w = try c.allocator.alloc(f32, 24);
    defer c.allocator.free(base_w);
    const scale_w = [_]f32{ 0.12, 0.15, 0.08 };
    const delta = try c.allocator.alloc(u16, M * H);
    defer c.allocator.free(delta);

    util.common.fillDetF16(res, 201, 0.03);
    fillDetF32(fn_w, 202, 0.002);
    fillDetF32(base_w, 203, 0.01);
    util.common.fillDetF16(delta, 204, 0.04);

    const res_d = try c.arena.allocUpload(c.device, std.mem.sliceAsBytes(res), 256);
    const fn_d = try c.arena.allocUpload(c.device, std.mem.sliceAsBytes(fn_w), 256);
    const base_d = try c.arena.allocUpload(c.device, std.mem.sliceAsBytes(base_w), 128);
    const sc_d = try c.arena.allocUpload(c.device, std.mem.sliceAsBytes(&scale_w), 128);
    const gates_d = try c.arena.alloc(M * 24 * 4, 128);
    const delta_d = try c.arena.allocUpload(c.device, std.mem.sliceAsBytes(delta), 128);
    const pre_d = try c.arena.alloc(M * H * 2, 128);

    try launch(c, c.k.mhc_gates, .{ M, 1, 1 }, .{ 256, 1, 1 }, abi.Hix2Ds41MhcGatesArgs{
        .res_va = res_d.va,
        .fn_va = fn_d.va,
        .base_va = base_d.va,
        .scale_va = sc_d.va,
        .out_gates_va = gates_d.va,
        .m_tokens = M,
        .hidden = H,
        .sinkhorn_iters = sinkhorn_iters,
        .res_is_f32 = 0,
        .hc_eps = hc_eps,
        .rms_eps = eps,
    });

    const got_gates = try c.allocator.alloc(f32, M * 24);
    defer c.allocator.free(got_gates);
    try c.arena.copyOut(c.device, std.mem.sliceAsBytes(got_gates), gates_d);

    // CPU f64 reference for gates + combine
    const ref_gates = try c.allocator.alloc(f32, M * 24);
    defer c.allocator.free(ref_gates);
    const ref_res = try c.allocator.alloc(f64, M * 4 * H);
    defer c.allocator.free(ref_res);
    for (0..M) |m| {
        const rm = res[m * 4 * H ..][0 .. 4 * H];
        var sq: f64 = 0;
        for (rm) |hv| {
            const v = util.common.f16BitsToF64(hv);
            sq += v * v;
        }
        const r_inv = 1.0 / @sqrt(sq / @as(f64, 4 * H) + @as(f64, eps));
        var proj: [24]f64 = undefined;
        for (0..24) |r| {
            var d: f64 = 0;
            for (0..4 * H) |k| d += util.common.f16BitsToF64(rm[k]) * @as(f64, fn_w[r * 4 * H + k]);
            proj[r] = d;
        }
        var gm: [24]f64 = undefined;
        for (0..4) |i| {
            const x0 = proj[i] * r_inv * @as(f64, scale_w[0]) + @as(f64, base_w[i]);
            gm[i] = 1.0 / (1.0 + @exp(-x0)) + @as(f64, hc_eps);
            const x1 = proj[i + 4] * r_inv * @as(f64, scale_w[1]) + @as(f64, base_w[i + 4]);
            gm[i + 4] = 2.0 / (1.0 + @exp(-x1));
        }
        for (0..4) |i| {
            var hi: f64 = -std.math.inf(f64);
            for (0..4) |j| {
                const at = i * 4 + j;
                gm[8 + at] = proj[at + 8] * r_inv * @as(f64, scale_w[2]) + @as(f64, base_w[at + 8]);
                hi = @max(hi, gm[8 + at]);
            }
            var den: f64 = 0;
            for (0..4) |j| {
                gm[8 + i * 4 + j] = @exp(gm[8 + i * 4 + j] - hi);
                den += gm[8 + i * 4 + j];
            }
            for (0..4) |j| gm[8 + i * 4 + j] = gm[8 + i * 4 + j] / den + @as(f64, hc_eps);
        }
        for (0..sinkhorn_iters) |it| {
            if (it != 0) for (0..4) |i| {
                const den = (gm[8 + i * 4] + gm[8 + i * 4 + 2]) + (gm[8 + i * 4 + 1] + gm[8 + i * 4 + 3]) + @as(f64, hc_eps);
                for (0..4) |j| gm[8 + i * 4 + j] /= den;
            };
            for (0..4) |j| {
                const den = (gm[8 + j] + gm[8 + 8 + j]) + (gm[8 + 4 + j] + gm[8 + 12 + j]) + @as(f64, hc_eps);
                for (0..4) |i| gm[8 + i * 4 + j] /= den;
            }
        }
        for (0..24) |k| ref_gates[m * 24 + k] = @floatCast(gm[k]);
        for (0..H) |d| {
            const dv = util.common.f16BitsToF64(delta[m * H + d]);
            for (0..4) |j| {
                var acc = gm[4 + j] * dv;
                for (0..4) |i| acc += gm[8 + i * 4 + j] * util.common.f16BitsToF64(rm[i * H + d]);
                ref_res[(m * 4 + j) * H + d] = acc;
            }
        }
    }
    try report(out, "dsv41_mhc_gates_sinkhorn20", util.common.compareF32(got_gates, ref_gates), 1e-4);

    const n_mhc_chunks: u32 = 64;
    const part_d = try c.arena.alloc(M * n_mhc_chunks * 25 * 4, 256);
    const gates_sp_d = try c.arena.alloc(M * 24 * 4, 128);
    const sp_args = abi.Hix2Ds41MhcGatesSplitArgs{
        .res_va = res_d.va,
        .fn_va = fn_d.va,
        .base_va = base_d.va,
        .scale_va = sc_d.va,
        .part_va = part_d.va,
        .out_gates_va = gates_sp_d.va,
        .m_tokens = M,
        .hidden = H,
        .n_chunks = n_mhc_chunks,
        .sinkhorn_iters = sinkhorn_iters,
        .hc_eps = hc_eps,
        .rms_eps = eps,
        .res_is_f32 = 0,
        .pad0 = 0,
    };
    try launch(c, c.k.mhc_gates_p1, .{ M, n_mhc_chunks, 1 }, .{ 128, 1, 1 }, sp_args);
    try launch(c, c.k.mhc_gates_p2, .{ M, 1, 1 }, .{ 32, 1, 1 }, sp_args);
    const got_gates_sp = try c.allocator.alloc(f32, M * 24);
    defer c.allocator.free(got_gates_sp);
    try c.arena.copyOut(c.device, std.mem.sliceAsBytes(got_gates_sp), gates_sp_d);
    try report(out, "dsv41_mhc_gates_split64", util.common.compareF32(got_gates_sp, ref_gates), 1e-4);

    if (c.k.mhc_gates_p1_gemm) |kg| {
        const part_g = try c.arena.alloc(M * n_mhc_chunks * 25 * 4, 256);
        const gates_g = try c.arena.alloc(M * 24 * 4, 128);
        var gemm_args = sp_args;
        gemm_args.part_va = part_g.va;
        gemm_args.out_gates_va = gates_g.va;
        try launch(c, kg, .{ 1, n_mhc_chunks, (M + 31) / 32 }, .{ 256, 1, 1 }, gemm_args);
        try launch(c, c.k.mhc_gates_p2, .{ M, 1, 1 }, .{ 32, 1, 1 }, gemm_args);
        const got_gemm = try c.allocator.alloc(f32, M * 24);
        defer c.allocator.free(got_gemm);
        try c.arena.copyOut(c.device, std.mem.sliceAsBytes(got_gemm), gates_g);
        try report(out, "dsv41_mhc_gates_p1_gemm", util.common.compareF32(got_gemm, ref_gates), 1e-5);

        const m_tail: u32 = 179;
        const n_ch_tail: u32 = 16;
        const res_tail16 = try c.allocator.alloc(u16, m_tail * 4 * H);
        defer c.allocator.free(res_tail16);
        util.common.fillDetF16(res_tail16, 205, 0.03);
        const res_tail32 = try c.allocator.alloc(f32, m_tail * 4 * H);
        defer c.allocator.free(res_tail32);
        for (res_tail16, res_tail32) |hv, *fv| fv.* = @floatCast(@as(f16, @bitCast(hv)));
        const rt16_d = try c.arena.allocUpload(c.device, std.mem.sliceAsBytes(res_tail16), 256);
        const rt32_d = try c.arena.allocUpload(c.device, std.mem.sliceAsBytes(res_tail32), 256);
        const pt_d = try c.arena.alloc(@as(usize, m_tail) * n_ch_tail * 25 * 4, 256);
        const gt_ref_d = try c.arena.alloc(@as(usize, m_tail) * 24 * 4, 128);
        const gt_got_d = try c.arena.alloc(@as(usize, m_tail) * 24 * 4, 128);
        const ref_t = try c.allocator.alloc(f32, @as(usize, m_tail) * 24);
        defer c.allocator.free(ref_t);
        const got_t = try c.allocator.alloc(f32, @as(usize, m_tail) * 24);
        defer c.allocator.free(got_t);
        for ([_]struct { is_f32: u32, va: u64, lbl: []const u8 }{
            .{ .is_f32 = 0, .va = rt16_d.va, .lbl = "dsv41_mhc_gates_p1_gemm_m179_f16" },
            .{ .is_f32 = 1, .va = rt32_d.va, .lbl = "dsv41_mhc_gates_p1_gemm_m179_f32" },
        }) |tc| {
            var ta = abi.Hix2Ds41MhcGatesSplitArgs{
                .res_va = tc.va,
                .fn_va = fn_d.va,
                .base_va = base_d.va,
                .scale_va = sc_d.va,
                .part_va = pt_d.va,
                .out_gates_va = gt_ref_d.va,
                .m_tokens = m_tail,
                .hidden = H,
                .n_chunks = n_ch_tail,
                .sinkhorn_iters = sinkhorn_iters,
                .hc_eps = hc_eps,
                .rms_eps = eps,
                .res_is_f32 = tc.is_f32,
                .pad0 = 0,
            };
            try launch(c, c.k.mhc_gates_p1, .{ m_tail, n_ch_tail, 1 }, .{ 128, 1, 1 }, ta);
            try launch(c, c.k.mhc_gates_p2, .{ m_tail, 1, 1 }, .{ 32, 1, 1 }, ta);
            const pt_nan_h = try c.allocator.alloc(f32, @as(usize, m_tail) * n_ch_tail * 25);
            defer c.allocator.free(pt_nan_h);
            @memset(pt_nan_h, std.math.nan(f32));
            try c.arena.copyIn(c.device, pt_d, std.mem.sliceAsBytes(pt_nan_h));
            ta.out_gates_va = gt_got_d.va;
            try launch(c, kg, .{ 1, n_ch_tail, (m_tail + 31) / 32 }, .{ 256, 1, 1 }, ta);
            try launch(c, c.k.mhc_gates_p2, .{ m_tail, 1, 1 }, .{ 32, 1, 1 }, ta);
            try c.arena.copyOut(c.device, std.mem.sliceAsBytes(ref_t), gt_ref_d);
            try c.arena.copyOut(c.device, std.mem.sliceAsBytes(got_t), gt_got_d);
            try report(out, tc.lbl, util.common.compareF32(got_t, ref_t), 1e-5);
        }
    }

    try launch(c, c.k.mhc_combine, .{ M, (H + 255) / 256, 1 }, .{ 256, 1, 1 }, abi.Hix2Ds41MhcCombineArgs{
        .res_va = res_d.va,
        .delta_va = delta_d.va,
        .gates_va = gates_d.va,
        .m_tokens = M,
        .hidden = H,
        .res_is_f32 = 0,
        .pad0 = 0,
    });
    const got_res = try c.allocator.alloc(u16, M * 4 * H);
    defer c.allocator.free(got_res);
    try c.arena.copyOut(c.device, std.mem.sliceAsBytes(got_res), res_d);
    try report(out, "dsv41_mhc_combine_col", util.common.compareF16VsF64(got_res, ref_res), 2e-3);

    try launch(c, c.k.mhc_pre_mix, .{ M, (H + 255) / 256, 1 }, .{ 256, 1, 1 }, abi.Hix2Ds41MhcPreMixArgs{
        .res_va = res_d.va,
        .prev_gates_va = gates_d.va,
        .out_va = pre_d.va,
        .m_tokens = M,
        .hidden = H,
        .has_prev = 1,
        .io_flags = 0,
    });
    const got_pre = try c.allocator.alloc(u16, M * H);
    defer c.allocator.free(got_pre);
    try c.arena.copyOut(c.device, std.mem.sliceAsBytes(got_pre), pre_d);
    const ref_pre = try c.allocator.alloc(f64, M * H);
    defer c.allocator.free(ref_pre);
    for (0..M) |m| {
        for (0..H) |d| {
            var s: f64 = 0;
            for (0..4) |i| s += @as(f64, ref_gates[m * 24 + i]) * util.common.f16BitsToF64(got_res[(m * 4 + i) * H + d]);
            ref_pre[m * H + d] = s;
        }
    }
    try report(out, "dsv41_mhc_pre_mix", util.common.compareF16VsF64(got_pre, ref_pre), 2e-3);
}

fn testSparseMlaOps(c: Ctx, out: anytype) !void {
    const saved = c.arena.mark();
    defer c.arena.reset(saved);

    // 1. Tail Partial YARN RoPE + Inverse Roundtrip
    const M: u32 = 2;
    const NH: u32 = 64;
    const HD: u32 = 512;
    const x_q = try c.allocator.alloc(u16, M * NH * HD);
    defer c.allocator.free(x_q);
    util.common.fillDetF16(x_q, 301, 0.02);
    const q_d = try c.arena.allocUpload(c.device, std.mem.sliceAsBytes(x_q), 256);

    const rope_fwd = abi.Hix2Ds41RopeArgs{
        .x_va = q_d.va,
        .m_tokens = M,
        .n_heads = NH,
        .head_dim = HD,
        .rope_dim = 64,
        .start_pos = 1337,
        .pos_stride = 1,
        .inverse = 0,
        .compressed = 1,
        .orig_max_pos = 65536,
        .theta = 160000.0,
        .factor = 16.0,
        .beta_fast = 32.0,
        .beta_slow = 1.0,
        .pad0 = 0,
    };
    try launch(c, c.k.rope_partial, .{ NH, M, 1 }, .{ 32, 1, 1 }, rope_fwd);
    var rope_inv = rope_fwd;
    rope_inv.inverse = 1;
    try launch(c, c.k.rope_partial, .{ NH, M, 1 }, .{ 32, 1, 1 }, rope_inv);
    const got_q = try c.allocator.alloc(u16, x_q.len);
    defer c.allocator.free(got_q);
    try c.arena.copyOut(c.device, std.mem.sliceAsBytes(got_q), q_d);
    const ref_q = try c.allocator.alloc(f64, x_q.len);
    defer c.allocator.free(ref_q);
    for (x_q, ref_q) |v, *dst| dst.* = util.common.f16BitsToF64(v);
    try report(out, "dsv41_rope_partial_yarn_roundtrip", util.common.compareF16VsF64(got_q, ref_q), 4e-3);

    // 2. Indexer score + TopK (32 heads x 128 dim, kv_len=1536, topk=512)
    const KV_LEN: u32 = 1536;
    const IDX_H: u32 = 32;
    const IDX_D: u32 = 128;
    const TOPK: u32 = 512;
    const q_idx = try c.allocator.alloc(u16, IDX_H * IDX_D);
    defer c.allocator.free(q_idx);
    const w_idx = try c.allocator.alloc(u16, IDX_H);
    defer c.allocator.free(w_idx);
    const k_idx = try c.allocator.alloc(u16, KV_LEN * IDX_D);
    defer c.allocator.free(k_idx);
    util.common.fillDetF16(q_idx, 401, 0.04);
    util.common.fillDetF16(w_idx, 402, 0.1);
    util.common.fillDetF16(k_idx, 403, 0.04);

    const qi_d = try c.arena.allocUpload(c.device, std.mem.sliceAsBytes(q_idx), 256);
    const wi_d = try c.arena.allocUpload(c.device, std.mem.sliceAsBytes(w_idx), 128);
    const ki_d = try c.arena.allocUpload(c.device, std.mem.sliceAsBytes(k_idx), 256);
    const sc_d = try c.arena.alloc(KV_LEN * 4, 256);
    const top_d = try c.arena.alloc(TOPK * 4, 256);
    const cand_d = try c.arena.alloc(KV_LEN, 256);

    const w_scale: f32 = 1.0 / 64.0;
    try launch(c, c.k.indexer_score, .{ KV_LEN, 1, 1 }, .{ 32, 1, 1 }, abi.Hix2Ds41IndexerScoreArgs{
        .q_idx_va = qi_d.va,
        .weights_va = wi_d.va,
        .k_idx_va = ki_d.va,
        .cand_mask_va = 0,
        .out_scores_va = sc_d.va,
        .m_tokens = 1,
        .kv_len = KV_LEN,
        .max_kv_stride = KV_LEN,
        .n_heads = IDX_H,
        .head_dim = IDX_D,
        .use_cand_mask = 0,
        .start_pos = 0,
        .ratio = 0,
        .weight_scale = w_scale,
        .pad0 = 0,
    });
    const got_sc = try c.allocator.alloc(f32, KV_LEN);
    defer c.allocator.free(got_sc);
    try c.arena.copyOut(c.device, std.mem.sliceAsBytes(got_sc), sc_d);

    const ref_sc = try c.allocator.alloc(f32, KV_LEN);
    defer c.allocator.free(ref_sc);
    for (0..KV_LEN) |row| {
        var total: f64 = 0;
        for (0..IDX_H) |h| {
            var d: f64 = 0;
            for (0..IDX_D) |c_i| d += util.common.f16BitsToF64(k_idx[row * IDX_D + c_i]) * util.common.f16BitsToF64(q_idx[h * IDX_D + c_i]);
            total += @max(d, 0.0) * (util.common.f16BitsToF64(w_idx[h]) * @as(f64, w_scale));
        }
        ref_sc[row] = @floatCast(total);
    }
    try report(out, "dsv41_indexer_score", util.common.compareF32(got_sc, ref_sc), 2e-3);

    const nan_sc = try c.allocator.alloc(f32, KV_LEN);
    defer c.allocator.free(nan_sc);
    @memset(nan_sc, std.math.nan(f32));
    try c.arena.copyIn(c.device, sc_d, std.mem.sliceAsBytes(nan_sc));

    try launch(c, c.k.indexer_score_b8, .{ (KV_LEN + 7) / 8, 1, 1 }, .{ 256, 1, 1 }, abi.Hix2Ds41IndexerScoreArgs{
        .q_idx_va = qi_d.va,
        .weights_va = wi_d.va,
        .k_idx_va = ki_d.va,
        .cand_mask_va = 0,
        .out_scores_va = sc_d.va,
        .m_tokens = 1,
        .kv_len = KV_LEN,
        .max_kv_stride = KV_LEN,
        .n_heads = IDX_H,
        .head_dim = IDX_D,
        .use_cand_mask = 0,
        .start_pos = 0,
        .ratio = 0,
        .weight_scale = w_scale,
        .pad0 = 0,
    });
    const got_sc_b8 = try c.allocator.alloc(f32, KV_LEN);
    defer c.allocator.free(got_sc_b8);
    try c.arena.copyOut(c.device, std.mem.sliceAsBytes(got_sc_b8), sc_d);
    try report(out, "dsv41_indexer_score_b8", util.common.compareF32(got_sc_b8, ref_sc), 2e-3);

    // 2b. NAX / BM32 batched indexer score parity (m=40, kv=160, causal + cand_mask)
    if (c.k.indexer_score_nax.symbol_ptr != 0 or c.k.indexer_score_bm32.symbol_ptr != 0) {
        const NM: u32 = 40;
        const NKV: u32 = 160;
        const q_n = try c.allocator.alloc(u16, NM * IDX_H * IDX_D);
        defer c.allocator.free(q_n);
        const w_n = try c.allocator.alloc(u16, NM * IDX_H);
        defer c.allocator.free(w_n);
        const k_n = try c.allocator.alloc(u16, NKV * IDX_D);
        defer c.allocator.free(k_n);
        const cm_n = try c.allocator.alloc(u8, NM * NKV);
        defer c.allocator.free(cm_n);
        util.common.fillDetF16(q_n, 701, 0.08);
        util.common.fillDetF16(w_n, 702, 0.10);
        util.common.fillDetF16(k_n, 703, 0.08);
        for (0..NM) |mi| {
            for (0..NKV) |ri| {
                // Leave middle 32x32 key block completely masked out to test early-exit too
                cm_n[mi * NKV + ri] = if (ri >= 64 and ri < 96) 0 else @intFromBool(((mi * 7 + ri * 13) % 5) != 0);
            }
        }
        const qn_d = try c.arena.allocUpload(c.device, std.mem.sliceAsBytes(q_n), 256);
        const wn_d = try c.arena.allocUpload(c.device, std.mem.sliceAsBytes(w_n), 256);
        const kn_d = try c.arena.allocUpload(c.device, std.mem.sliceAsBytes(k_n), 256);
        const cmn_d = try c.arena.allocUpload(c.device, cm_n, 256);
        const scn_d = try c.arena.alloc(NM * NKV * 4, 256);
        const is_nax = (c.k.indexer_score_nax.symbol_ptr != 0);
        const bat_kern = if (is_nax) c.k.indexer_score_nax else c.k.indexer_score_bm32;
        const bat_grid: [3]u32 = if (is_nax) .{ (NKV + 31) / 32, (NM + 31) / 32, 1 } else .{ (NKV + 7) / 8, (NM + 31) / 32, 1 };
        try launch(c, bat_kern, bat_grid, .{ 256, 1, 1 }, abi.Hix2Ds41IndexerScoreArgs{
            .q_idx_va = qn_d.va,
            .weights_va = wn_d.va,
            .k_idx_va = kn_d.va,
            .cand_mask_va = cmn_d.va,
            .out_scores_va = scn_d.va,
            .m_tokens = NM,
            .kv_len = NKV,
            .max_kv_stride = NKV,
            .n_heads = IDX_H,
            .head_dim = IDX_D,
            .use_cand_mask = 1,
            .start_pos = 180,
            .ratio = 2,
            .weight_scale = w_scale,
            .pad0 = 0,
        });
        const got_n = try c.allocator.alloc(f32, NM * NKV);
        defer c.allocator.free(got_n);
        try c.arena.copyOut(c.device, std.mem.sliceAsBytes(got_n), scn_d);
        const ref_n = try c.allocator.alloc(f32, NM * NKV);
        defer c.allocator.free(ref_n);
        for (0..NM) |mi| {
            const clen = (180 + mi + 1) / 2;
            for (0..NKV) |ri| {
                if (ri >= clen or cm_n[mi * NKV + ri] == 0) {
                    ref_n[mi * NKV + ri] = -std.math.inf(f32);
                } else {
                    var total: f64 = 0;
                    for (0..IDX_H) |h| {
                        var d: f64 = 0;
                        for (0..IDX_D) |ci| {
                            d += util.common.f16BitsToF64(k_n[ri * IDX_D + ci]) * util.common.f16BitsToF64(q_n[(mi * IDX_H + h) * IDX_D + ci]);
                        }
                        total += @max(d, 0.0) * (util.common.f16BitsToF64(w_n[mi * IDX_H + h]) * @as(f64, w_scale));
                    }
                    ref_n[mi * NKV + ri] = @floatCast(total);
                }
            }
        }
        var max_err: f64 = 0.0;
        for (got_n, ref_n) |g, r| {
            if (std.math.isNegativeInf(r)) {
                if (!std.math.isNegativeInf(g)) return error.VerificationFailed;
            } else {
                if (!std.math.isFinite(g)) return error.VerificationFailed;
                const e = @abs(@as(f64, g) - @as(f64, r));
                if (e > max_err) max_err = e;
            }
        }
        if (max_err > 2e-2) return error.VerificationFailed;
        try out.print("[PASS] {s} (40x160 causal+mask max_abs={e:.3})\n", .{
            if (is_nax) "dsv41_indexer_score_nax" else "dsv41_indexer_score_bm32",
            max_err,
        });
    }

    try launch(c, c.k.indexer_topk, .{ 1, 1, 1 }, .{ 256, 1, 1 }, abi.Hix2Ds41IndexerTopkArgs{
        .scores_va = sc_d.va,
        .out_indices_va = top_d.va,
        .out_cand_va = cand_d.va,
        .m_tokens = 1,
        .score_stride = KV_LEN,
        .start_pos = 0,
        .ratio = 0,
        .fixed_kv_len = KV_LEN,
        .topk = TOPK,
        .candidate_blocks = 100,
        .block_size = 8,
    });
    const got_top = try c.allocator.alloc(i32, TOPK);
    defer c.allocator.free(got_top);
    try c.arena.copyOut(c.device, std.mem.sliceAsBytes(got_top), top_d);
    if (got_top[0] < 0 or got_top[0] >= KV_LEN) return error.VerificationFailed;
    for (1..TOPK) |i| {
        if (got_top[i] <= got_top[i - 1] or got_top[i] >= KV_LEN) return error.VerificationFailed;
    }
    const sorted_sc = try c.allocator.dupe(f32, got_sc_b8);
    defer c.allocator.free(sorted_sc);
    std.mem.sort(f32, sorted_sc, {}, struct {
        fn gt(_: void, a: f32, b: f32) bool {
            return a > b;
        }
    }.gt);
    const kth_thresh = sorted_sc[TOPK - 1];
    for (got_top) |idx| {
        if (got_sc_b8[@intCast(idx)] + 1e-4 < kth_thresh) return error.VerificationFailed;
    }
    try out.print("[PASS] dsv41_indexer_topk: sorted top-{d} valid (first={d}, last={d}, kth={e:.3})\n", .{
        TOPK, got_top[0], got_top[TOPK - 1], kth_thresh,
    });

    // Regression: candidate_blocks binary search when nblocks > candidate_blocks (32K > 16K)
    const BIG_KV: u32 = 32_768;
    const big_sc_h = try c.allocator.alloc(f32, BIG_KV);
    defer c.allocator.free(big_sc_h);
    for (big_sc_h, 0..) |*v, idx| v.* = 1.0 + 0.001 * @as(f32, @floatFromInt(idx % 97));
    big_sc_h[24_000] = 500.0;
    const big_sc_d = try c.arena.allocUpload(c.device, std.mem.sliceAsBytes(big_sc_h), 256);
    const big_cand_d = try c.arena.alloc(BIG_KV, 256);
    const big_top_d = try c.arena.alloc(TOPK * 4, 256);
    try launch(c, c.k.indexer_topk, .{ 1, 1, 1 }, .{ 256, 1, 1 }, abi.Hix2Ds41IndexerTopkArgs{
        .scores_va = big_sc_d.va,
        .out_indices_va = big_top_d.va,
        .out_cand_va = big_cand_d.va,
        .m_tokens = 1,
        .score_stride = BIG_KV,
        .start_pos = 0,
        .ratio = 0,
        .fixed_kv_len = BIG_KV,
        .topk = TOPK,
        .candidate_blocks = 2048,
        .block_size = 8,
    });
    const big_cand_h = try c.allocator.alloc(u8, BIG_KV);
    defer c.allocator.free(big_cand_h);
    try c.arena.copyOut(c.device, big_cand_h, big_cand_d);
    if (big_cand_h[24_000] != 1 or big_cand_h[BIG_KV - 1] != 1) return error.VerificationFailed;
    try out.print("[PASS] dsv41_indexer_cand_blocks_32k: peak@24000=1 tail=1\n", .{});

    // Regression: deterministic ascending-index tie-break when k_sel cuts across equal boundary scores
    {
        const TIE_KV: u32 = 4096;
        const TIE_TOPK: u32 = 600;
        const tie_sc_h = try c.allocator.alloc(f32, TIE_KV);
        defer c.allocator.free(tie_sc_h);
        @memset(tie_sc_h, 2.5);
        // Place 100 strictly-higher scores in distinct blocks in the upper half; remaining 500 must be rows 0..499.
        for (0..100) |hi| tie_sc_h[3000 + hi * 8] = 10.0;
        const tie_sc_d = try c.arena.allocUpload(c.device, std.mem.sliceAsBytes(tie_sc_h), 256);
        const tie_top_d = try c.arena.alloc(TIE_TOPK * 4, 256);
        const tie_cand_d = try c.arena.alloc(TIE_KV, 256);
        try launch(c, c.k.indexer_topk, .{ 1, 1, 1 }, .{ 256, 1, 1 }, abi.Hix2Ds41IndexerTopkArgs{
            .scores_va = tie_sc_d.va,
            .out_indices_va = tie_top_d.va,
            .out_cand_va = tie_cand_d.va,
            .m_tokens = 1,
            .score_stride = TIE_KV,
            .start_pos = 0,
            .ratio = 0,
            .fixed_kv_len = TIE_KV,
            .topk = TIE_TOPK,
            .candidate_blocks = 128,
            .block_size = 8,
        });
        const tie_top_h = try c.allocator.alloc(i32, TIE_TOPK);
        defer c.allocator.free(tie_top_h);
        try c.arena.copyOut(c.device, std.mem.sliceAsBytes(tie_top_h), tie_top_d);
        for (0..500) |ti| {
            if (tie_top_h[ti] != @as(i32, @intCast(ti))) {
                try out.print("FAIL tie topk[{d}]={d} expected {d}\n", .{ ti, tie_top_h[ti], ti });
                return error.VerificationFailed;
            }
        }
        for (0..100) |hi| {
            const exp_r: i32 = @intCast(3000 + hi * 8);
            if (tie_top_h[500 + hi] != exp_r) {
                try out.print("FAIL tie high[{d}]={d} expected {d}\n", .{ 500 + hi, tie_top_h[500 + hi], exp_r });
                return error.VerificationFailed;
            }
        }
        const tie_cand_h = try c.allocator.alloc(u8, TIE_KV);
        defer c.allocator.free(tie_cand_h);
        try c.arena.copyOut(c.device, tie_cand_h, tie_cand_d);
        // 100 high blocks are at rows >= 3000 (blocks >= 375), plus 1 tail block (511), so remaining 27 blocks must be 0..26.
        for (0..27 * 8) |r| {
            if (tie_cand_h[r] != 1) return error.VerificationFailed;
        }
        for (27 * 8..3000) |r| {
            if (tie_cand_h[r] != 0) return error.VerificationFailed;
        }
        try out.print("[PASS] dsv41_indexer_topk_tied_deterministic: exact ascending tie fill verified\n", .{});
    }

    // Wave 6A Gate 4: Multi-TG 2-pass radix topk parity (32K + ties + compact cand_rows remap) & INT8 indexer score
    if (c.k.indexer_topk_p1 != null and c.k.indexer_topk_fin != null and
        c.k.idx_k_quant_i8 != null and c.k.indexer_score_i8_m1_nax != null and c.k.indexer_score_i8_nax != null)
    {
        const BIG_KV_W6: u32 = 32_768;
        const sc_w6_h = try c.allocator.alloc(f32, BIG_KV_W6);
        defer c.allocator.free(sc_w6_h);
        for (sc_w6_h, 0..) |*v, idx| {
            v.* = @as(f32, @floatFromInt(@as(u32, @intCast((idx *% 2654435761) & 0xFFFF)))) * (1.0 / 65536.0);
        }
        sc_w6_h[24_000] = 5.0;
        const sc_w6_d = try c.arena.allocUpload(c.device, std.mem.sliceAsBytes(sc_w6_h), 256);
        const ref_idx_d = try c.arena.alloc(TOPK * 4, 256);
        const got_idx_d = try c.arena.alloc(TOPK * 4, 256);
        const ref_cand_d = try c.arena.alloc(BIG_KV_W6, 256);
        const got_cand_d = try c.arena.alloc(BIG_KV_W6, 256);
        const crows_d = try c.arena.alloc(16384 * 4, 256);
        const clen_d = try c.arena.alloc(64, 64);
        const ws_d = try c.arena.alloc(2 * 1024 * 1024, 256);

        try launch(c, c.k.indexer_topk, .{ 1, 1, 1 }, .{ 256, 1, 1 }, abi.Hix2Ds41IndexerTopkArgs{
            .scores_va = sc_w6_d.va,
            .out_indices_va = ref_idx_d.va,
            .out_cand_va = ref_cand_d.va,
            .m_tokens = 1,
            .score_stride = BIG_KV_W6,
            .start_pos = 0,
            .ratio = 0,
            .fixed_kv_len = BIG_KV_W6,
            .topk = TOPK,
            .candidate_blocks = 2048,
            .block_size = 8,
        });

        const m_args = abi.Hix2Ds41IndexerTopkMultiArgs{
            .scores_va = sc_w6_d.va,
            .out_indices_va = got_idx_d.va,
            .out_cand_va = got_cand_d.va,
            .out_cand_rows_va = crows_d.va,
            .out_cand_len_va = clen_d.va,
            .scratch_va = ws_d.va,
            .m_tokens = 1,
            .score_stride = BIG_KV_W6,
            .start_pos = 0,
            .ratio = 0,
            .fixed_kv_len = BIG_KV_W6,
            .topk = TOPK,
            .candidate_blocks = 2048,
            .block_size = 8,
            .cand_row_stride = 16384,
            .n_tg = 16,
        };
        try launch(c, c.k.indexer_topk_p1.?, .{ 16, 1, 1 }, .{ 256, 1, 1 }, m_args);
        try launch(c, c.k.indexer_topk_fin.?, .{ 1, 1, 1 }, .{ 256, 1, 1 }, m_args);

        const ref_i = try c.allocator.alloc(i32, TOPK);
        defer c.allocator.free(ref_i);
        const got_i = try c.allocator.alloc(i32, TOPK);
        defer c.allocator.free(got_i);
        try c.arena.copyOut(c.device, std.mem.sliceAsBytes(ref_i), ref_idx_d);
        try c.arena.copyOut(c.device, std.mem.sliceAsBytes(got_i), got_idx_d);
        for (ref_i, got_i, 0..) |rv, gv, ti| {
            if (rv != gv) {
                try out.print("FAIL w6a_topk idx[{d}] got={d} ref={d}\n", .{ ti, gv, rv });
                return error.VerificationFailed;
            }
        }
        const ref_cm = try c.allocator.alloc(u8, BIG_KV_W6);
        defer c.allocator.free(ref_cm);
        const got_cm = try c.allocator.alloc(u8, BIG_KV_W6);
        defer c.allocator.free(got_cm);
        try c.arena.copyOut(c.device, ref_cm, ref_cand_d);
        try c.arena.copyOut(c.device, got_cm, got_cand_d);
        for (ref_cm, got_cm, 0..) |rv, gv, ci| {
            if (rv != gv) {
                try out.print("FAIL w6a_topk cand[{d}] got={d} ref={d}\n", .{ ci, gv, rv });
                return error.VerificationFailed;
            }
        }
        var clen_got: u32 = 0;
        try c.arena.copyOut(c.device, std.mem.asBytes(&clen_got), clen_d);
        if (clen_got != 2048 * 8) {
            try out.print("FAIL w6a_topk clen={d}\n", .{clen_got});
            return error.VerificationFailed;
        }
        const crows_h = try c.allocator.alloc(i32, clen_got);
        defer c.allocator.free(crows_h);
        try c.arena.copyOut(c.device, std.mem.sliceAsBytes(crows_h), crows_d);
        var set_cnt: usize = 0;
        for (crows_h, 0..) |cr, ri| {
            if (cr < 0 or cr >= BIG_KV_W6 or got_cm[@intCast(cr)] != 1) {
                try out.print("FAIL w6a_topk crow[{d}]={d} cm={d}\n", .{ ri, cr, if (cr >= 0 and cr < BIG_KV_W6) got_cm[@intCast(cr)] else 255 });
                return error.VerificationFailed;
            }
            if (ri > 0 and cr <= crows_h[ri - 1]) {
                try out.print("FAIL w6a_topk crow order [{d}]={d} prev={d}\n", .{ ri, cr, crows_h[ri - 1] });
                return error.VerificationFailed;
            }
            set_cnt += 1;
        }
        if (set_cnt != clen_got) return error.VerificationFailed;

        // Also test adversarial uniform ties (>16384 tied entries) on multi-TG topk
        const TIE_W6: u32 = 32_768;
        const tie_w6_h = try c.allocator.alloc(f32, TIE_W6);
        defer c.allocator.free(tie_w6_h);
        @memset(tie_w6_h, 1.25);
        for (0..64) |hi| tie_w6_h[20_000 + hi * 8] = 9.0;
        const tie_w6_d = try c.arena.allocUpload(c.device, std.mem.sliceAsBytes(tie_w6_h), 256);
        var tm_args = m_args;
        tm_args.scores_va = tie_w6_d.va;
        tm_args.out_cand_va = 0;
        tm_args.out_cand_rows_va = 0;
        tm_args.out_cand_len_va = 0;
        tm_args.candidate_blocks = 0;
        try launch(c, c.k.indexer_topk_p1.?, .{ 16, 1, 1 }, .{ 256, 1, 1 }, tm_args);
        try launch(c, c.k.indexer_topk_fin.?, .{ 1, 1, 1 }, .{ 256, 1, 1 }, tm_args);
        try c.arena.copyOut(c.device, std.mem.sliceAsBytes(got_i), got_idx_d);
        for (0..TOPK - 64) |ti| {
            if (got_i[ti] != @as(i32, @intCast(ti))) {
                try out.print("FAIL w6a_tie idx[{d}]={d}\n", .{ ti, got_i[ti] });
                return error.VerificationFailed;
            }
        }
        for (0..64) |hi| {
            if (got_i[TOPK - 64 + hi] != @as(i32, @intCast(20_000 + hi * 8))) {
                try out.print("FAIL w6a_tie hi[{d}]={d} exp={d}\n", .{ hi, got_i[TOPK - 64 + hi], 20_000 + hi * 8 });
                return error.VerificationFailed;
            }
        }

        // INT8 indexer_score parity + compact candidate remap parity
        const M_I8: u32 = 40;
        const KV_I8: u32 = 160;
        const q_i8_h = try c.allocator.alloc(u16, M_I8 * IDX_H * IDX_D);
        defer c.allocator.free(q_i8_h);
        const k_i8_h = try c.allocator.alloc(u16, KV_I8 * IDX_D);
        defer c.allocator.free(k_i8_h);
        const w_i8_h = try c.allocator.alloc(u16, M_I8 * IDX_H);
        defer c.allocator.free(w_i8_h);
        util.common.fillDetF16(q_i8_h, 811, 0.12);
        util.common.fillDetF16(k_i8_h, 812, 0.12);
        util.common.fillDetF16(w_i8_h, 813, 0.25);
        const q_i8_d = try c.arena.allocUpload(c.device, std.mem.sliceAsBytes(q_i8_h), 256);
        const k_f16_d = try c.arena.allocUpload(c.device, std.mem.sliceAsBytes(k_i8_h), 256);
        const w_i8_d = try c.arena.allocUpload(c.device, std.mem.sliceAsBytes(w_i8_h), 256);
        const k_q_d = try c.arena.alloc(KV_I8 * IDX_D, 256);
        const k_sc_d = try c.arena.alloc(KV_I8 * 2, 128);
        const sc_f16_ref = try c.arena.alloc(M_I8 * KV_I8 * 4, 256);
        const sc_i8_m1 = try c.arena.alloc(M_I8 * KV_I8 * 4, 256);
        const sc_i8_pf = try c.arena.alloc(M_I8 * KV_I8 * 4, 256);

        try launch(c, c.k.idx_k_quant_i8.?, .{ KV_I8, 1, 1 }, .{ 128, 1, 1 }, abi.Hix2Ds41Int8QuantizeArgs{
            .src_f16_va = k_f16_d.va,
            .dst_i8_va = k_q_d.va,
            .dst_sc_va = k_sc_d.va,
            .n_rows = KV_I8,
            .dim = IDX_D,
            .group_size = IDX_D,
            .pad0 = 0,
        });
        try launch(c, c.k.indexer_score_nax, .{ (KV_I8 + 31) / 32, (M_I8 + 31) / 32, 1 }, .{ 256, 1, 1 }, abi.Hix2Ds41IndexerScoreArgs{
            .q_idx_va = q_i8_d.va,
            .weights_va = w_i8_d.va,
            .k_idx_va = k_f16_d.va,
            .cand_mask_va = 0,
            .out_scores_va = sc_f16_ref.va,
            .m_tokens = M_I8,
            .kv_len = KV_I8,
            .max_kv_stride = KV_I8,
            .n_heads = IDX_H,
            .head_dim = IDX_D,
            .use_cand_mask = 0,
            .start_pos = 100,
            .ratio = 1,
            .weight_scale = 1.0 / 64.0,
            .pad0 = 0,
        });
        const i8_args = abi.Hix2Ds41IndexerScoreI8CrowsArgs{
            .q_idx_va = q_i8_d.va,
            .weights_va = w_i8_d.va,
            .k_idx_i8_va = k_q_d.va,
            .k_idx_sc_va = k_sc_d.va,
            .cand_rows_va = 0,
            .cand_len_va = 0,
            .cand_mask_va = 0,
            .out_scores_va = sc_i8_m1.va,
            .m_tokens = M_I8,
            .kv_len = KV_I8,
            .out_stride = KV_I8,
            .n_heads = IDX_H,
            .head_dim = IDX_D,
            .cand_row_stride = 0,
            .start_pos = 100,
            .ratio = 1,
            .weight_scale = 1.0 / 64.0,
            .use_cand_mask = 0,
        };
        try launch(c, c.k.indexer_score_i8_m1_nax.?, .{ (KV_I8 + 31) / 32, M_I8, 1 }, .{ 256, 1, 1 }, i8_args);
        var i8_pf_args = i8_args;
        i8_pf_args.out_scores_va = sc_i8_pf.va;
        try launch(c, c.k.indexer_score_i8_nax.?, .{ (KV_I8 + 31) / 32, (M_I8 + 31) / 32, 1 }, .{ 256, 1, 1 }, i8_pf_args);

        const sref_h = try c.allocator.alloc(f32, M_I8 * KV_I8);
        defer c.allocator.free(sref_h);
        const sm1_h = try c.allocator.alloc(f32, M_I8 * KV_I8);
        defer c.allocator.free(sm1_h);
        const spf_h = try c.allocator.alloc(f32, M_I8 * KV_I8);
        defer c.allocator.free(spf_h);
        try c.arena.copyOut(c.device, std.mem.sliceAsBytes(sref_h), sc_f16_ref);
        try c.arena.copyOut(c.device, std.mem.sliceAsBytes(sm1_h), sc_i8_m1);
        try c.arena.copyOut(c.device, std.mem.sliceAsBytes(spf_h), sc_i8_pf);
        var m1_err2: f64 = 0.0;
        var pf_err2: f64 = 0.0;
        var ref_s2: f64 = 0.0;
        var m1_pf_rel: f64 = 0.0;
        for (sref_h, sm1_h, spf_h, 0..) |rv, m1v, pfv, idx| {
            if (std.math.isNegativeInf(rv)) {
                if (!std.math.isNegativeInf(m1v) or !std.math.isNegativeInf(pfv)) {
                    try out.print("FAIL w6a_idx_i8 inf[{d}] ref={e} m1={e} pf={e}\n", .{ idx, rv, m1v, pfv });
                    return error.VerificationFailed;
                }
            } else {
                const dr = @as(f64, rv);
                const em = @as(f64, m1v) - dr;
                const ep = @as(f64, pfv) - dr;
                m1_err2 += em * em;
                pf_err2 += ep * ep;
                ref_s2 += dr * dr;
                const d_mp = @abs(@as(f64, m1v) - @as(f64, pfv)) / @max(1.0, @abs(dr));
                if (d_mp > m1_pf_rel) m1_pf_rel = d_mp;
            }
        }
        const rel_m1 = @sqrt(m1_err2 / @max(1e-12, ref_s2));
        const rel_pf = @sqrt(pf_err2 / @max(1e-12, ref_s2));
        if (!std.math.isFinite(rel_m1) or !std.math.isFinite(rel_pf) or !std.math.isFinite(m1_pf_rel) or
            rel_m1 > 2e-2 or rel_pf > 2e-2 or m1_pf_rel > 5e-4)
        {
            try out.print("FAIL w6a_idx_i8 rel_m1={e:.3} rel_pf={e:.3} m1_pf={e:.3}\n", .{ rel_m1, rel_pf, m1_pf_rel });
            return error.VerificationFailed;
        }
        // Also verify idx_k_quant_i8 with dim < 128 (barrier convergence & zero OOB).
        const SUB_D: usize = 64;
        const SUB_R: usize = 4;
        const sub_src = try c.allocator.alloc(u16, SUB_R * SUB_D);
        defer c.allocator.free(sub_src);
        util.common.fillDetF16(sub_src, 991, 1.0);
        const sub_src_d = try c.arena.allocUpload(c.device, std.mem.sliceAsBytes(sub_src), 256);
        const sub_q_d = try c.arena.alloc(SUB_R * SUB_D, 256);
        const sub_sc_d = try c.arena.alloc(SUB_R * 2, 128);
        try launch(c, c.k.idx_k_quant_i8.?, .{ SUB_R, 1, 1 }, .{ 128, 1, 1 }, abi.Hix2Ds41Int8QuantizeArgs{
            .src_f16_va = sub_src_d.va,
            .dst_i8_va = sub_q_d.va,
            .dst_sc_va = sub_sc_d.va,
            .n_rows = SUB_R,
            .dim = SUB_D,
            .group_size = SUB_D,
            .pad0 = 0,
        });
        const sub_q_h = try c.allocator.alloc(i8, SUB_R * SUB_D);
        defer c.allocator.free(sub_q_h);
        const sub_sc_h = try c.allocator.alloc(u16, SUB_R);
        defer c.allocator.free(sub_sc_h);
        try c.arena.copyOut(c.device, std.mem.sliceAsBytes(sub_q_h), sub_q_d);
        try c.arena.copyOut(c.device, std.mem.sliceAsBytes(sub_sc_h), sub_sc_d);
        for (0..SUB_R) |row| {
            const sc_f: f32 = @floatCast(@as(f16, @bitCast(sub_sc_h[row])));
            if (!std.math.isFinite(sc_f)) return error.VerificationFailed;
            for (0..SUB_D) |col| {
                const orig: f32 = @floatCast(@as(f16, @bitCast(sub_src[row * SUB_D + col])));
                const dq = @as(f32, @floatFromInt(sub_q_h[row * SUB_D + col])) * sc_f;
                const d = @abs(orig - dq);
                if (!std.math.isFinite(d) or d > sc_f + 1e-2) return error.VerificationFailed;
            }
        }
        try out.print("[PASS] dsv41_wave6a_idx_topk_multi_and_i8: exact topk+tie+crows & i8_nax(rel_l2={e:.3}) verified\n", .{rel_m1});
    }

    // 3. Sparse MLA Attention (causal SWA window + compressed selected rows + attn_sink)
    const SWA_POS: u32 = 140;
    const SEL_K: u32 = 32;
    const q_mla = try c.allocator.alloc(u16, NH * HD);
    defer c.allocator.free(q_mla);
    const win_kv = try c.allocator.alloc(u16, 128 * HD);
    defer c.allocator.free(win_kv);
    const main_kv = try c.allocator.alloc(u16, 64 * HD);
    defer c.allocator.free(main_kv);
    const sink = try c.allocator.alloc(f32, NH);
    defer c.allocator.free(sink);
    const sel_rows = try c.allocator.alloc(i32, SEL_K);
    defer c.allocator.free(sel_rows);

    util.common.fillDetF16(q_mla, 501, 0.05);
    util.common.fillDetF16(win_kv, 502, 0.04);
    util.common.fillDetF16(main_kv, 503, 0.04);
    fillDetF32(sink, 504, 0.05);
    for (sel_rows, 0..) |*sr, i| sr.* = @intCast(i * 2);

    const qm_d = try c.arena.allocUpload(c.device, std.mem.sliceAsBytes(q_mla), 256);
    const wm_d = try c.arena.allocUpload(c.device, std.mem.sliceAsBytes(win_kv), 256);
    const mm_d = try c.arena.allocUpload(c.device, std.mem.sliceAsBytes(main_kv), 256);
    const sm_d = try c.arena.allocUpload(c.device, std.mem.sliceAsBytes(sel_rows), 128);
    const sk_d = try c.arena.allocUpload(c.device, std.mem.sliceAsBytes(sink), 128);
    const om_d = try c.arena.alloc(NH * HD * 2, 256);

    const mla_scale: f32 = 1.0 / @sqrt(@as(f32, @floatFromInt(HD)));
    try launch(c, c.k.sparse_mla, .{ NH, 1, 1 }, .{ 128, 1, 1 }, abi.Hix2Ds41SparseMlaArgs{
        .q_va = qm_d.va,
        .window_va = wm_d.va,
        .recent_kv_va = 0,
        .main_kv_va = mm_d.va,
        .selected_va = sm_d.va,
        .sink_va = sk_d.va,
        .out_va = om_d.va,
        .m_tokens = 1,
        .start_pos = SWA_POS,
        .n_heads = NH,
        .head_dim = HD,
        .window_cap = 128,
        .ratio = 2,
        .selected_k = SEL_K,
        .selected_stride = SEL_K,
        .prefill_kv_len = 0,
        .scale = mla_scale,
    });
    const got_mla = try c.allocator.alloc(u16, NH * HD);
    defer c.allocator.free(got_mla);
    try c.arena.copyOut(c.device, std.mem.sliceAsBytes(got_mla), om_d);

    const ref_mla = try c.allocator.alloc(f64, NH * HD);
    defer c.allocator.free(ref_mla);
    for (0..NH) |h| {
        const qh = q_mla[h * HD ..][0..HD];
        var probs: [128 + SEL_K]f64 = undefined;
        var hi: f64 = -std.math.inf(f64);
        const total = 128 + SEL_K;
        for (0..total) |ki| {
            const key_row = if (ki < 128) blk: {
                const kpos = SWA_POS + 1 - 128 + ki;
                break :blk win_kv[(kpos % 128) * HD ..][0..HD];
            } else main_kv[@as(usize, @intCast(sel_rows[ki - 128])) * HD ..][0..HD];
            var dot: f64 = 0;
            for (0..HD) |d| dot += util.common.f16BitsToF64(qh[d]) * util.common.f16BitsToF64(key_row[d]);
            probs[ki] = dot * @as(f64, mla_scale);
            hi = @max(hi, probs[ki]);
        }
        var denom: f64 = @exp(@as(f64, sink[h]) - hi);
        for (0..total) |ki| {
            probs[ki] = @exp(probs[ki] - hi);
            denom += probs[ki];
        }
        for (0..HD) |d| {
            var acc: f64 = 0;
            for (0..total) |ki| {
                const key_row = if (ki < 128) blk: {
                    const kpos = SWA_POS + 1 - 128 + ki;
                    break :blk win_kv[(kpos % 128) * HD ..][0..HD];
                } else main_kv[@as(usize, @intCast(sel_rows[ki - 128])) * HD ..][0..HD];
                acc += probs[ki] * util.common.f16BitsToF64(key_row[d]);
            }
            ref_mla[h * HD + d] = acc / denom;
        }
    }
    try report(out, "dsv41_sparse_mla_swa_plus_sink", util.common.compareF16VsF64(got_mla, ref_mla), 2e-3);

    if (c.k.indexer_score_m1_nax) |ix_m1_k| {
        try c.arena.copyIn(c.device, sc_d, std.mem.sliceAsBytes(nan_sc));
        try launch(c, ix_m1_k, .{ (KV_LEN + 31) / 32, 1, 1 }, .{ 256, 1, 1 }, abi.Hix2Ds41IndexerScoreArgs{
            .q_idx_va = qi_d.va,
            .weights_va = wi_d.va,
            .k_idx_va = ki_d.va,
            .cand_mask_va = 0,
            .out_scores_va = sc_d.va,
            .m_tokens = 1,
            .kv_len = KV_LEN,
            .max_kv_stride = KV_LEN,
            .n_heads = IDX_H,
            .head_dim = IDX_D,
            .use_cand_mask = 0,
            .start_pos = 0,
            .ratio = 0,
            .weight_scale = w_scale,
            .pad0 = 0,
        });
        try c.arena.copyOut(c.device, std.mem.sliceAsBytes(got_sc_b8), sc_d);
        try report(out, "dsv41_indexer_score_m1_nax", util.common.compareF32(got_sc_b8, ref_sc), 3e-3);
    }

    if (c.k.sparse_mla_mqa_nax) |mqa_k| {
        @memset(got_mla, 0x7E00);
        try c.arena.copyIn(c.device, om_d, std.mem.sliceAsBytes(got_mla));
        const mqa1 = abi.Hix2Ds41SparseMlaMqaArgs{
            .q_va = qm_d.va,
            .window_va = wm_d.va,
            .recent_kv_va = 0,
            .main_kv_va = mm_d.va,
            .selected_va = sm_d.va,
            .sink_va = sk_d.va,
            .out_va = om_d.va,
            .partial_o_va = 0,
            .partial_lse_va = 0,
            .m_tokens = 1,
            .start_pos = SWA_POS,
            .n_heads = NH,
            .head_dim = HD,
            .window_cap = 128,
            .ratio = 2,
            .selected_k = SEL_K,
            .selected_stride = SEL_K,
            .prefill_kv_len = 0,
            .split_k = 1,
            .scale = mla_scale,
            .pad0 = 0,
        };
        try launch(c, mqa_k, .{ (NH + 31) / 32, 1, 1 }, .{ 256, 1, 1 }, mqa1);
        try c.arena.copyOut(c.device, std.mem.sliceAsBytes(got_mla), om_d);
        try report(out, "dsv41_sparse_mla_mqa_nax_direct", util.common.compareF16VsF64(got_mla, ref_mla), 2e-3);

        const SPLIT_K: u32 = 8;
        const po_d = try c.arena.alloc(@as(usize, SPLIT_K) * NH * HD * 4, 256);
        const plse_d = try c.arena.alloc(@as(usize, SPLIT_K) * NH * 8, 256);
        @memset(got_mla, 0x7E00);
        try c.arena.copyIn(c.device, om_d, std.mem.sliceAsBytes(got_mla));
        var mqa_sp = mqa1;
        mqa_sp.partial_o_va = po_d.va;
        mqa_sp.partial_lse_va = plse_d.va;
        mqa_sp.split_k = SPLIT_K;
        try launch(c, mqa_k, .{ (NH + 31) / 32, 1, SPLIT_K }, .{ 256, 1, 1 }, mqa_sp);
        try launch(c, c.k.sparse_mla_splitk_reduce, .{ NH, 1, 1 }, .{ 256, 1, 1 }, mqa_sp);
        try c.arena.copyOut(c.device, std.mem.sliceAsBytes(got_mla), om_d);
        try report(out, "dsv41_sparse_mla_mqa_nax_split8", util.common.compareF16VsF64(got_mla, ref_mla), 2e-3);

        if (c.k.kv_quant_i8_g32 != null and c.k.sparse_mla_mqa_i8_nax != null and c.k.sparse_mla_mqa_i8_nax_64h != null) {
            const MAIN_C: u32 = 64;
            const m_i8_d = try c.arena.alloc(MAIN_C * HD, 256);
            const m_sc_d = try c.arena.alloc(MAIN_C * (HD / 32) * 2, 256);
            try launch(c, c.k.kv_quant_i8_g32.?, .{ MAIN_C, 1, 1 }, .{ 512, 1, 1 }, abi.Hix2Ds41Int8QuantizeArgs{
                .src_f16_va = mm_d.va,
                .dst_i8_va = m_i8_d.va,
                .dst_sc_va = m_sc_d.va,
                .n_rows = MAIN_C,
                .dim = HD,
                .group_size = 32,
                .pad0 = 0,
            });
            const mqa_i8_sp = abi.Hix2Ds41SparseMlaMqaI8Args{
                .q_va = qm_d.va,
                .window_va = wm_d.va,
                .recent_kv_va = 0,
                .main_kv_i8_va = m_i8_d.va,
                .selected_va = sm_d.va,
                .sink_va = sk_d.va,
                .out_va = om_d.va,
                .partial_o_va = po_d.va,
                .partial_lse_va = plse_d.va,
                .m_tokens = 1,
                .start_pos = SWA_POS,
                .n_heads = NH,
                .head_dim = HD,
                .window_cap = 128,
                .ratio = 2,
                .selected_k = SEL_K,
                .selected_stride = SEL_K,
                .prefill_kv_len = 0,
                .split_k = SPLIT_K,
                .scale = mla_scale,
                .pad0 = 0,
                .main_kv_sc_va = m_sc_d.va,
            };
            @memset(got_mla, 0x7E00);
            try c.arena.copyIn(c.device, om_d, std.mem.sliceAsBytes(got_mla));
            try launch(c, c.k.sparse_mla_mqa_i8_nax.?, .{ (NH + 31) / 32, 1, SPLIT_K }, .{ 256, 1, 1 }, mqa_i8_sp);
            try launch(c, c.k.sparse_mla_splitk_reduce, .{ NH, 1, 1 }, .{ 256, 1, 1 }, std.mem.asBytes(&mqa_i8_sp)[0..@sizeOf(abi.Hix2Ds41SparseMlaMqaArgs)].*);
            try c.arena.copyOut(c.device, std.mem.sliceAsBytes(got_mla), om_d);
            try report(out, "dsv41_sparse_mla_mqa_i8_split8", util.common.compareF16VsF64(got_mla, ref_mla), 1.5e-2);

            var mqa_i8_64 = mqa_i8_sp;
            mqa_i8_64.split_k = 1;
            @memset(got_mla, 0x7E00);
            try c.arena.copyIn(c.device, om_d, std.mem.sliceAsBytes(got_mla));
            try launch(c, c.k.sparse_mla_mqa_i8_nax_64h.?, .{ 1, 1, 1 }, .{ 256, 1, 1 }, mqa_i8_64);
            try c.arena.copyOut(c.device, std.mem.sliceAsBytes(got_mla), om_d);
            try report(out, "dsv41_sparse_mla_mqa_i8_64h", util.common.compareF16VsF64(got_mla, ref_mla), 1.5e-2);
        }
    }

    if (c.k.sparse_mla_mqa8.symbol_ptr != 0) {
        const nan_out = try c.allocator.alloc(u16, NH * HD);
        defer c.allocator.free(nan_out);
        @memset(nan_out, 0x7E00);
        try c.arena.copyIn(c.device, om_d, std.mem.sliceAsBytes(nan_out));
        try launch(c, c.k.sparse_mla_mqa8, .{ (NH + 7) / 8, 1, 1 }, .{ 256, 1, 1 }, abi.Hix2Ds41SparseMlaArgs{
            .q_va = qm_d.va,
            .window_va = wm_d.va,
            .recent_kv_va = 0,
            .main_kv_va = mm_d.va,
            .selected_va = sm_d.va,
            .sink_va = sk_d.va,
            .out_va = om_d.va,
            .m_tokens = 1,
            .start_pos = SWA_POS,
            .n_heads = NH,
            .head_dim = HD,
            .window_cap = 128,
            .ratio = 2,
            .selected_k = SEL_K,
            .selected_stride = SEL_K,
            .prefill_kv_len = 0,
            .scale = mla_scale,
        });
        try c.arena.copyOut(c.device, std.mem.sliceAsBytes(got_mla), om_d);
        try report(out, "dsv41_sparse_mla_mqa8_m1", util.common.compareF16VsF64(got_mla, ref_mla), 2e-3);

        // Multi-token + non-multiple-of-8 heads + prefill recent_kv + invalid (-1) selected row parity
        const PF_M: u32 = 3;
        const PF_NH: u32 = 12;
        const PF_POS: u32 = 130;
        const q_pf = try c.allocator.alloc(u16, PF_M * PF_NH * HD);
        defer c.allocator.free(q_pf);
        const rec_pf = try c.allocator.alloc(u16, PF_M * HD);
        defer c.allocator.free(rec_pf);
        const sink_pf = try c.allocator.alloc(f32, PF_NH);
        defer c.allocator.free(sink_pf);
        const sel_pf = try c.allocator.alloc(i32, PF_M * SEL_K);
        defer c.allocator.free(sel_pf);
        util.common.fillDetF16(q_pf, 511, 0.05);
        util.common.fillDetF16(rec_pf, 512, 0.04);
        fillDetF32(sink_pf, 513, 0.05);
        for (0..PF_M) |mi| {
            for (0..SEL_K) |si| {
                sel_pf[mi * SEL_K + si] = if (si % 7 == 5) -1 else @intCast((si * 2 + mi) % 64);
            }
        }
        const qpf_d = try c.arena.allocUpload(c.device, std.mem.sliceAsBytes(q_pf), 256);
        const rpf_d = try c.arena.allocUpload(c.device, std.mem.sliceAsBytes(rec_pf), 256);
        const skpf_d = try c.arena.allocUpload(c.device, std.mem.sliceAsBytes(sink_pf), 128);
        const selpf_d = try c.arena.allocUpload(c.device, std.mem.sliceAsBytes(sel_pf), 128);
        const opf_d = try c.arena.alloc(PF_M * PF_NH * HD * 2, 256);
        try launch(c, c.k.sparse_mla_mqa8, .{ (PF_NH + 7) / 8, PF_M, 1 }, .{ 256, 1, 1 }, abi.Hix2Ds41SparseMlaArgs{
            .q_va = qpf_d.va,
            .window_va = wm_d.va,
            .recent_kv_va = rpf_d.va,
            .main_kv_va = mm_d.va,
            .selected_va = selpf_d.va,
            .sink_va = skpf_d.va,
            .out_va = opf_d.va,
            .m_tokens = PF_M,
            .start_pos = PF_POS,
            .n_heads = PF_NH,
            .head_dim = HD,
            .window_cap = 128,
            .ratio = 2,
            .selected_k = SEL_K,
            .selected_stride = SEL_K,
            .prefill_kv_len = PF_M,
            .scale = mla_scale,
        });
        const got_pf = try c.allocator.alloc(u16, PF_M * PF_NH * HD);
        defer c.allocator.free(got_pf);
        try c.arena.copyOut(c.device, std.mem.sliceAsBytes(got_pf), opf_d);
        const ref_pf = try c.allocator.alloc(f64, PF_M * PF_NH * HD);
        defer c.allocator.free(ref_pf);
        for (0..PF_M) |mi| {
            const cpos = PF_POS + mi;
            const swa_first = cpos + 1 - 128;
            for (0..PF_NH) |h| {
                const qh = q_pf[(mi * PF_NH + h) * HD ..][0..HD];
                var probs: [128 + SEL_K]f64 = undefined;
                var valid_k: [128 + SEL_K]bool = undefined;
                var hi: f64 = -std.math.inf(f64);
                const total = 128 + SEL_K;
                for (0..total) |ki| {
                    if (ki >= 128 and sel_pf[mi * SEL_K + ki - 128] < 0) {
                        valid_k[ki] = false;
                        continue;
                    }
                    valid_k[ki] = true;
                    const key_row = if (ki < 128) blk: {
                        const kpos = swa_first + ki;
                        break :blk if (kpos >= PF_POS) rec_pf[(kpos - PF_POS) * HD ..][0..HD] else win_kv[(kpos % 128) * HD ..][0..HD];
                    } else main_kv[@as(usize, @intCast(sel_pf[mi * SEL_K + ki - 128])) * HD ..][0..HD];
                    var dot: f64 = 0;
                    for (0..HD) |d| dot += util.common.f16BitsToF64(qh[d]) * util.common.f16BitsToF64(key_row[d]);
                    probs[ki] = dot * @as(f64, mla_scale);
                    hi = @max(hi, probs[ki]);
                }
                var denom: f64 = @exp(@as(f64, sink_pf[h]) - hi);
                for (0..total) |ki| {
                    if (!valid_k[ki]) continue;
                    probs[ki] = @exp(probs[ki] - hi);
                    denom += probs[ki];
                }
                for (0..HD) |d| {
                    var acc: f64 = 0;
                    for (0..total) |ki| {
                        if (!valid_k[ki]) continue;
                        const key_row = if (ki < 128) blk: {
                            const kpos = swa_first + ki;
                            break :blk if (kpos >= PF_POS) rec_pf[(kpos - PF_POS) * HD ..][0..HD] else win_kv[(kpos % 128) * HD ..][0..HD];
                        } else main_kv[@as(usize, @intCast(sel_pf[mi * SEL_K + ki - 128])) * HD ..][0..HD];
                        acc += probs[ki] * util.common.f16BitsToF64(key_row[d]);
                    }
                    ref_pf[(mi * PF_NH + h) * HD + d] = acc / denom;
                }
            }
        }
        try report(out, "dsv41_sparse_mla_mqa8_pf_partial", util.common.compareF16VsF64(got_pf, ref_pf), 2e-3);
    }
}

fn testMoeOps(c: Ctx, out: anytype) !void {
    const saved = c.arena.mark();
    defer c.arena.reset(saved);

    // 1. Router (384 experts, top_k=6, sqrtsoftplus + bias + norm_topk_prob)
    const M: u32 = 2;
    const H: u32 = 512;
    const NE: u32 = 384;
    const TK: u32 = 6;
    const xr = try c.allocator.alloc(u16, M * H);
    defer c.allocator.free(xr);
    const gw = try c.allocator.alloc(u16, NE * H);
    defer c.allocator.free(gw);
    const gb = try c.allocator.alloc(f32, NE);
    defer c.allocator.free(gb);

    util.common.fillDetF16(xr, 601, 0.03);
    fillDetBf16(gw, 602, 0.02);
    fillDetF32(gb, 603, 0.01);

    const x_d = try c.arena.allocUpload(c.device, std.mem.sliceAsBytes(xr), 128);
    const gw_d = try c.arena.allocUpload(c.device, std.mem.sliceAsBytes(gw), 256);
    const gb_d = try c.arena.allocUpload(c.device, std.mem.sliceAsBytes(gb), 128);
    const eids_d = try c.arena.alloc(M * TK * 4, 128);
    const w_d = try c.arena.alloc(M * TK * 4, 128);

    try launch(c, c.k.router, .{ M, 1, 1 }, .{ 256, 1, 1 }, abi.Hix2Ds41RouterArgs{
        .x_va = x_d.va,
        .gate_w_va = gw_d.va,
        .gate_bias_va = gb_d.va,
        .out_eids_va = eids_d.va,
        .out_weights_va = w_d.va,
        .m_tokens = M,
        .hidden = H,
        .n_experts = NE,
        .top_k = TK,
        .w_is_bf16 = 1,
        .scoring_sqrtsoftplus = 1,
        .norm_topk_prob = 1,
        .routed_scaling_factor = 1.5,
    });
    const got_e = try c.allocator.alloc(i32, M * TK);
    defer c.allocator.free(got_e);
    const got_w = try c.allocator.alloc(f32, M * TK);
    defer c.allocator.free(got_w);
    try c.arena.copyOut(c.device, std.mem.sliceAsBytes(got_e), eids_d);
    try c.arena.copyOut(c.device, std.mem.sliceAsBytes(got_w), w_d);

    const ref_w = try c.allocator.alloc(f32, M * TK);
    defer c.allocator.free(ref_w);
    const ref_e = try c.allocator.alloc(i32, M * TK);
    defer c.allocator.free(ref_e);
    var sc_cpu: [NE]f64 = undefined;
    var ch_cpu: [NE]f64 = undefined;
    var used: [NE]bool = undefined;
    for (0..M) |m| {
        for (0..NE) |e| {
            var dot: f64 = 0;
            for (0..H) |k| dot += util.common.f16BitsToF64(xr[m * H + k]) * bf16ToF64(gw[e * H + k]);
            const sp = if (dot > 20.0) dot else @log(1.0 + @exp(dot));
            sc_cpu[e] = @sqrt(@max(sp, 1e-30));
            ch_cpu[e] = sc_cpu[e] + @as(f64, gb[e]);
            used[e] = false;
        }
        var sum: f64 = 0;
        for (0..TK) |s| {
            var best: usize = 0;
            while (used[best]) best += 1;
            for (best + 1..NE) |e| {
                if (!used[e] and ch_cpu[e] > ch_cpu[best]) best = e;
            }
            used[best] = true;
            ref_e[m * TK + s] = @intCast(best);
            if (got_e[m * TK + s] != ref_e[m * TK + s]) return error.VerificationFailed;
            ref_w[m * TK + s] = @floatCast(sc_cpu[best]);
            sum += sc_cpu[best];
        }
        for (0..TK) |s| ref_w[m * TK + s] = @floatCast(@as(f64, ref_w[m * TK + s]) * (1.5 / sum));
    }
    try report(out, "dsv41_router_384_top6", util.common.compareF32(got_w, ref_w), 2e-3);

    @memset(got_e, -1);
    @memset(got_w, std.math.nan(f32));
    try c.arena.copyIn(c.device, eids_d, std.mem.sliceAsBytes(got_e));
    try c.arena.copyIn(c.device, w_d, std.mem.sliceAsBytes(got_w));

    const rsc_d = try c.arena.alloc(M * NE * 4, 256);
    const rch_d = try c.arena.alloc(M * NE * 4, 256);
    const rsp_args = abi.Hix2Ds41RouterSplitArgs{
        .x_va = x_d.va,
        .gate_w_va = gw_d.va,
        .gate_bias_va = gb_d.va,
        .scores_va = rsc_d.va,
        .choices_va = rch_d.va,
        .out_eids_va = eids_d.va,
        .out_weights_va = w_d.va,
        .m_tokens = M,
        .hidden = H,
        .n_experts = NE,
        .top_k = TK,
        .w_is_bf16 = 1,
        .scoring_sqrtsoftplus = 1,
        .norm_topk_prob = 1,
        .routed_scaling_factor = 1.5,
    };
    try launch(c, c.k.router_p1, .{ (NE + 7) / 8, M, 1 }, .{ 256, 1, 1 }, rsp_args);
    try launch(c, c.k.router_p2, .{ M, 1, 1 }, .{ 256, 1, 1 }, rsp_args);
    try c.arena.copyOut(c.device, std.mem.sliceAsBytes(got_e), eids_d);
    try c.arena.copyOut(c.device, std.mem.sliceAsBytes(got_w), w_d);
    for (got_e, ref_e) |ge, re| {
        if (ge != re) return error.VerificationFailed;
    }
    try report(out, "dsv41_router_split_384_top6", util.common.compareF32(got_w, ref_w), 2e-3);

    // 2. Clamped SwiGLU (limit=10.0) + BF16 GEMV
    const I: u32 = 2304;
    const g_in = try c.allocator.alloc(u16, M * I);
    defer c.allocator.free(g_in);
    const u_in = try c.allocator.alloc(u16, M * I);
    defer c.allocator.free(u_in);
    util.common.fillDetF16(g_in, 701, 0.25);
    util.common.fillDetF16(u_in, 702, 0.25);
    g_in[0] = @bitCast(@as(f16, 15.0));
    u_in[0] = @bitCast(@as(f16, -14.0));

    const gi_d = try c.arena.allocUpload(c.device, std.mem.sliceAsBytes(g_in), 128);
    const ui_d = try c.arena.allocUpload(c.device, std.mem.sliceAsBytes(u_in), 128);
    const sw_d = try c.arena.alloc(M * I * 2, 128);
    try launch(c, c.k.clamped_swiglu, .{ (M * I + 255) / 256, 1, 1 }, .{ 256, 1, 1 }, abi.Hix2Ds41ClampedSwigluArgs{
        .gate_va = gi_d.va,
        .up_va = ui_d.va,
        .out_va = sw_d.va,
        .n_rows = M,
        .inter_dim = I,
        .in_stride = I,
        .out_stride = I,
        .limit = 10.0,
        .pad0 = 0,
    });
    const got_sw = try c.allocator.alloc(u16, M * I);
    defer c.allocator.free(got_sw);
    try c.arena.copyOut(c.device, std.mem.sliceAsBytes(got_sw), sw_d);
    const ref_sw = try c.allocator.alloc(f64, M * I);
    defer c.allocator.free(ref_sw);
    for (g_in, u_in, ref_sw) |gv, uv, *dst| {
        const gf = @min(util.common.f16BitsToF64(gv), 10.0);
        const uf = std.math.clamp(util.common.f16BitsToF64(uv), -10.0, 10.0);
        dst.* = (gf / (1.0 + @exp(-gf))) * uf;
    }
    try report(out, "dsv41_clamped_swiglu_10", util.common.compareF16VsF64(got_sw, ref_sw), 2e-3);

    // 2b. Dense BF16 GEMV parity (vocab / head projection oracle)
    {
        const DM: u32 = 2;
        const DR: u32 = 256;
        const DK: u32 = 5120;
        const dx = try c.allocator.alloc(u16, DM * DK);
        defer c.allocator.free(dx);
        const dw = try c.allocator.alloc(u16, DR * DK);
        defer c.allocator.free(dw);
        util.common.fillDetF16(dx, 711, 0.05);
        fillDetBf16(dw, 712, 0.03);
        const dx_d = try c.arena.allocUpload(c.device, std.mem.sliceAsBytes(dx), 128);
        const dw_d = try c.arena.allocUpload(c.device, std.mem.sliceAsBytes(dw), 256);
        const dout_d = try c.arena.alloc(DM * DR * 4, 128);
        try launch(c, c.k.dense_bf16_gemv, .{ (DR + 3) / 4, DM, 1 }, .{ 128, 1, 1 }, abi.Hix2Ds41Bf16GemvArgs{
            .x_va = dx_d.va,
            .w_va = dw_d.va,
            .out_va = dout_d.va,
            .m_tokens = DM,
            .n_rows = DR,
            .k_cols = DK,
            .w_is_bf16 = 1,
            .out_f32 = 1,
        });
        const got_df = try c.allocator.alloc(f32, DM * DR);
        defer c.allocator.free(got_df);
        try c.arena.copyOut(c.device, std.mem.sliceAsBytes(got_df), dout_d);
        const ref_df = try c.allocator.alloc(f32, DM * DR);
        defer c.allocator.free(ref_df);
        for (0..DM) |m_i| {
            for (0..DR) |r_i| {
                var acc64: f64 = 0;
                for (0..DK) |k_i| {
                    acc64 += util.common.f16BitsToF64(dx[m_i * DK + k_i]) * bf16ToF64(dw[r_i * DK + k_i]);
                }
                ref_df[m_i * DR + r_i] = @floatCast(acc64);
            }
        }
        try report(out, "dsv41_dense_bf16_gemv_5120", util.common.compareF32(got_df, ref_df), 2e-3);
    }

    if (c.device.gfxTarget(0) != hal.METAL_GFX_TARGET) return;

    // 3. Bucketed multi-token MoE GEMV parity vs unbucketed sk8 (48 tokens * 6 slots = 288 pairs, 16 experts -> collisions > 16)
    const BM: u32 = 48;
    const B_NE: u32 = 16;
    const B_PAIRS: u32 = BM * TK;
    const B_R: u32 = 64;
    const B_K: u32 = 256;
    var synth_e = try buildSynthV6(c.allocator, B_R, B_K, &.{ 1, 5, 17, 33, 38 }, 1, true, 0, 0xA11CE_01);
    defer synth_e.deinit();
    var descs_h = try c.allocator.alloc(abi.Hix2Hi2V6Desc, B_NE);
    defer c.allocator.free(descs_h);
    const e_blobs_va = try c.arena.alloc(synth_e.blob.len * B_NE, 256);
    for (0..B_NE) |ei| {
        const off = ei * synth_e.blob.len;
        const sl = arena_mod.VramSlice{ .va = e_blobs_va.va + off, .offset = e_blobs_va.offset + off, .size = synth_e.blob.len };
        try c.arena.copyIn(c.device, sl, synth_e.blob);
        try hi2_blob.fillV6DescsFromBlob(synth_e.blob, sl.va, (&descs_h[ei])[0..1]);
    }
    const descs_d = try c.arena.allocUpload(c.device, std.mem.sliceAsBytes(descs_h), 128);
    const bx_i8 = try c.allocator.alloc(i8, BM * B_K);
    defer c.allocator.free(bx_i8);
    for (bx_i8, 0..) |*v, i| v.* = @intCast(@as(i32, @intCast(i % 19)) - 9);
    const bx_sc = try c.allocator.alloc(f32, BM);
    defer c.allocator.free(bx_sc);
    for (bx_sc, 0..) |*v, i| v.* = 0.01 + 0.002 * @as(f32, @floatFromInt(i));
    const beids = try c.allocator.alloc(i32, B_PAIRS);
    defer c.allocator.free(beids);
    for (beids, 0..) |*v, i| v.* = @intCast((i * 7 + 3) % B_NE);

    const bx_i8_d = try c.arena.allocUpload(c.device, std.mem.sliceAsBytes(bx_i8), 256);
    const bx_sc_d = try c.arena.allocUpload(c.device, std.mem.sliceAsBytes(bx_sc), 128);
    const beids_d = try c.arena.allocUpload(c.device, std.mem.sliceAsBytes(beids), 128);
    const b_ae_d = try c.arena.alloc(B_NE * 4, 128);
    const b_ao_d = try c.arena.alloc(B_NE * 8, 128);
    const b_sp_d = try c.arena.alloc(B_PAIRS * 4, 128);
    const b_out_ref = try c.arena.alloc(B_PAIRS * B_R * 2, 256);
    const b_out_bkt = try c.arena.alloc(B_PAIRS * B_R * 2, 256);

    try launch(c, c.k.v6_gemv_a8_sk8, .{ (B_R + 15) / 16, B_PAIRS, 1 }, .{ 256, 1, 1 }, abi.Hix2V5GemvA8Args{
        .x_i8_va = bx_i8_d.va,
        .x_sc_va = bx_sc_d.va,
        .desc_va = descs_d.va,
        .router_ids_va = beids_d.va,
        .out_va = b_out_ref.va,
        .m_tokens = B_PAIRS,
        .out_stride = B_R,
        .expert_mod = B_NE,
        .x_src_div = TK,
        .out_f32 = 0,
        .use_slc = 0,
    });
    try launch(c, c.k.moe_bucket, .{ 1, 1, 1 }, .{ 256, 1, 1 }, abi.Hix2Ds41MoeBucketArgs{
        .eids_va = beids_d.va,
        .active_eids_va = b_ae_d.va,
        .active_offs_va = b_ao_d.va,
        .sorted_pairs_va = b_sp_d.va,
        .pairs = B_PAIRS,
        .n_experts = B_NE,
    });
    try launch(c, c.k.v6_gemv_a8_bucketed, .{ (B_R + 15) / 16, B_NE, 1 }, .{ 256, 1, 1 }, abi.Hix2V6BucketGemvArgs{
        .x_i8_va = bx_i8_d.va,
        .x_sc_va = bx_sc_d.va,
        .desc_va = descs_d.va,
        .active_eids_va = b_ae_d.va,
        .active_offs_va = b_ao_d.va,
        .sorted_pairs_va = b_sp_d.va,
        .out_va = b_out_bkt.va,
        .max_active_u = B_NE,
        .out_stride = B_R,
        .expert_mod = B_NE,
        .x_src_div = TK,
        .out_f32 = 0,
        ._pad0 = 0,
    });
    const got_b_ref = try c.allocator.alloc(u16, B_PAIRS * B_R);
    defer c.allocator.free(got_b_ref);
    const got_b_bkt = try c.allocator.alloc(u16, B_PAIRS * B_R);
    defer c.allocator.free(got_b_bkt);
    try c.arena.copyOut(c.device, std.mem.sliceAsBytes(got_b_ref), b_out_ref);
    try c.arena.copyOut(c.device, std.mem.sliceAsBytes(got_b_bkt), b_out_bkt);
    const b_ref64 = try c.allocator.alloc(f64, B_PAIRS * B_R);
    defer c.allocator.free(b_ref64);
    for (got_b_ref, b_ref64) |v, *d| d.* = util.common.f16BitsToF64(v);
    try report(out, "dsv41_moe_bucketed_vs_sk8", util.common.compareF16VsF64(got_b_bkt, b_ref64), 1e-4);

    @memset(got_b_bkt, 0x7E00);
    try c.arena.copyIn(c.device, b_out_bkt, std.mem.sliceAsBytes(got_b_bkt));
    try launch(c, c.k.v6_gemv_a8_dsv41_bucketed_sk16, .{ (B_R + 15) / 16, B_NE, 1 }, .{ 512, 1, 1 }, abi.Hix2V6BucketGemvArgs{
        .x_i8_va = bx_i8_d.va,
        .x_sc_va = bx_sc_d.va,
        .desc_va = descs_d.va,
        .active_eids_va = b_ae_d.va,
        .active_offs_va = b_ao_d.va,
        .sorted_pairs_va = b_sp_d.va,
        .out_va = b_out_bkt.va,
        .max_active_u = B_NE,
        .out_stride = B_R,
        .expert_mod = B_NE,
        .x_src_div = TK,
        .out_f32 = 0,
        ._pad0 = 0,
    });
    try c.arena.copyOut(c.device, std.mem.sliceAsBytes(got_b_bkt), b_out_bkt);
    try report(out, "dsv41_moe_dsv41_bucketed_sk16_vs_sk8", util.common.compareF16VsF64(got_b_bkt, b_ref64), 1e-4);

    @memset(got_b_bkt, 0x7E00);
    try c.arena.copyIn(c.device, b_out_bkt, std.mem.sliceAsBytes(got_b_bkt));

    try launch(c, c.k.v6_moe_nax_bucketed, .{ (B_R + 63) / 64, B_NE, 1 }, .{ 128, 1, 1 }, abi.Hix2V6BucketGemvArgs{
        .x_i8_va = bx_i8_d.va,
        .x_sc_va = bx_sc_d.va,
        .desc_va = descs_d.va,
        .active_eids_va = b_ae_d.va,
        .active_offs_va = b_ao_d.va,
        .sorted_pairs_va = b_sp_d.va,
        .out_va = b_out_bkt.va,
        .max_active_u = B_NE,
        .out_stride = B_R,
        .expert_mod = B_NE,
        .x_src_div = TK,
        .out_f32 = 0,
        ._pad0 = 0,
    });
    try c.arena.copyOut(c.device, std.mem.sliceAsBytes(got_b_bkt), b_out_bkt);
    try report(out, "dsv41_moe_tg_nax_vs_sk8", util.common.compareF16VsF64(got_b_bkt, b_ref64), 2e-3);

    @memset(got_b_bkt, 0x7E00);
    try c.arena.copyIn(c.device, b_out_bkt, std.mem.sliceAsBytes(got_b_bkt));
    try launch(c, c.k.v6_moe_nax_bucketed_bm64, .{ (B_R + 63) / 64, B_NE, 1 }, .{ 128, 1, 1 }, abi.Hix2V6BucketGemvArgs{
        .x_i8_va = bx_i8_d.va,
        .x_sc_va = bx_sc_d.va,
        .desc_va = descs_d.va,
        .active_eids_va = b_ae_d.va,
        .active_offs_va = b_ao_d.va,
        .sorted_pairs_va = b_sp_d.va,
        .out_va = b_out_bkt.va,
        .max_active_u = B_NE,
        .out_stride = B_R,
        .expert_mod = B_NE,
        .x_src_div = TK,
        .out_f32 = 0,
        ._pad0 = 0,
    });
    try c.arena.copyOut(c.device, std.mem.sliceAsBytes(got_b_bkt), b_out_bkt);
    try report(out, "dsv41_moe_tg_nax_bm64_vs_sk8", util.common.compareF16VsF64(got_b_bkt, b_ref64), 2e-3);

    // 4. Single-pass fused TG-NAX 64x64 parity vs sk8 on 48x64x256 DSV4.1 AoS
    const tg_pf_args = abi.Hix2V5GemvA8Args{
        .x_i8_va = bx_i8_d.va,
        .x_sc_va = bx_sc_d.va,
        .desc_va = descs_d.va,
        .router_ids_va = 0,
        .out_va = b_out_bkt.va,
        .m_tokens = BM,
        .out_stride = B_R,
        .expert_mod = 1,
        .x_src_div = 1,
        .out_f32 = 0,
        .use_slc = 0,
    };
    const tg_ref_args = abi.Hix2V5GemvA8Args{
        .x_i8_va = bx_i8_d.va,
        .x_sc_va = bx_sc_d.va,
        .desc_va = descs_d.va,
        .router_ids_va = 0,
        .out_va = b_out_ref.va,
        .m_tokens = BM,
        .out_stride = B_R,
        .expert_mod = 1,
        .x_src_div = 1,
        .out_f32 = 0,
        .use_slc = 0,
    };
    try launch(c, c.k.v6_gemv_a8_sk8, .{ (B_R + 15) / 16, BM, 1 }, .{ 256, 1, 1 }, tg_ref_args);
    try launch(c, c.k.v6_pf_tg_nax_64x64, .{ (B_R + 63) / 64, (BM + 63) / 64, 1 }, .{ 256, 1, 1 }, tg_pf_args);
    const tg_got_ref = try c.allocator.alloc(u16, BM * B_R);
    defer c.allocator.free(tg_got_ref);
    const tg_got_nax = try c.allocator.alloc(u16, BM * B_R);
    defer c.allocator.free(tg_got_nax);
    try c.arena.copyOut(c.device, std.mem.sliceAsBytes(tg_got_ref), b_out_ref);
    try c.arena.copyOut(c.device, std.mem.sliceAsBytes(tg_got_nax), b_out_bkt);
    const tg_ref64 = try c.allocator.alloc(f64, BM * B_R);
    defer c.allocator.free(tg_ref64);
    for (tg_got_ref, tg_ref64) |v, *d| d.* = util.common.f16BitsToF64(v);
    try report(out, "dsv41_pf_tg_nax_vs_sk8", util.common.compareF16VsF64(tg_got_nax, tg_ref64), 2e-3);

    // 5. Batched multi-M=6 SK16_M8 parity vs SK8
    var m6_ref_args = tg_ref_args;
    m6_ref_args.m_tokens = 6;
    var m6_bat_args = tg_pf_args;
    m6_bat_args.m_tokens = 6;
    @memset(tg_got_nax[0 .. 6 * B_R], 0x7E00);
    try c.arena.copyIn(c.device, .{ .va = b_out_bkt.va, .offset = b_out_bkt.offset, .size = 6 * B_R * 2 }, std.mem.sliceAsBytes(tg_got_nax[0 .. 6 * B_R]));
    try launch(c, c.k.v6_gemv_a8_sk8, .{ (B_R + 15) / 16, 6, 1 }, .{ 256, 1, 1 }, m6_ref_args);
    try launch(c, c.k.v6_gemv_a8_sk16_m8, .{ (B_R + 15) / 16, 1, 1 }, .{ 512, 1, 1 }, m6_bat_args);
    try c.arena.copyOut(c.device, std.mem.sliceAsBytes(tg_got_ref[0 .. 6 * B_R]), .{ .va = b_out_ref.va, .offset = b_out_ref.offset, .size = 6 * B_R * 2 });
    try c.arena.copyOut(c.device, std.mem.sliceAsBytes(tg_got_nax[0 .. 6 * B_R]), .{ .va = b_out_bkt.va, .offset = b_out_bkt.offset, .size = 6 * B_R * 2 });
    for (tg_got_ref[0 .. 6 * B_R], tg_ref64[0 .. 6 * B_R]) |v, *d| d.* = util.common.f16BitsToF64(v);
    try report(out, "dsv41_sk16_m6_vs_sk8", util.common.compareF16VsF64(tg_got_nax[0 .. 6 * B_R], tg_ref64[0 .. 6 * B_R]), 1e-4);

    if (c.k.v6_gemv_a8_dsv41_soa_h4_m8) |h4_m8_k| {
        @memset(tg_got_nax[0 .. 6 * B_R], 0x7E00);
        try c.arena.copyIn(c.device, .{ .va = b_out_bkt.va, .offset = b_out_bkt.offset, .size = 6 * B_R * 2 }, std.mem.sliceAsBytes(tg_got_nax[0 .. 6 * B_R]));
        try launch(c, h4_m8_k, .{ (B_R + 15) / 16, 1, 1 }, .{ 256, 1, 1 }, m6_bat_args);
        try c.arena.copyOut(c.device, std.mem.sliceAsBytes(tg_got_nax[0 .. 6 * B_R]), .{ .va = b_out_bkt.va, .offset = b_out_bkt.offset, .size = 6 * B_R * 2 });
        try report(out, "dsv41_soa_h4_m8_aos_vs_sk8", util.common.compareF16VsF64(tg_got_nax[0 .. 6 * B_R], tg_ref64[0 .. 6 * B_R]), 1e-4);
    }
    if (c.k.v6_moe_bucketed_soa_h4) |bkt_h4_k| {
        @memset(got_b_bkt, 0x7E00);
        try c.arena.copyIn(c.device, b_out_bkt, std.mem.sliceAsBytes(got_b_bkt));
        try launch(c, bkt_h4_k, .{ (B_R + 15) / 16, B_NE, 1 }, .{ 256, 1, 1 }, abi.Hix2V6BucketGemvArgs{
            .x_i8_va = bx_i8_d.va,
            .x_sc_va = bx_sc_d.va,
            .desc_va = descs_d.va,
            .active_eids_va = b_ae_d.va,
            .active_offs_va = b_ao_d.va,
            .sorted_pairs_va = b_sp_d.va,
            .out_va = b_out_bkt.va,
            .max_active_u = B_NE,
            .out_stride = B_R,
            .expert_mod = B_NE,
            .x_src_div = TK,
            .out_f32 = 0,
            ._pad0 = 0,
        });
        try c.arena.copyOut(c.device, std.mem.sliceAsBytes(got_b_bkt), b_out_bkt);
        try report(out, "dsv41_moe_bucketed_soa_h4_aos_vs_sk8", util.common.compareF16VsF64(got_b_bkt, b_ref64), 1e-4);
    }
    if (c.k.v6_moe_bucketed_soa_h4_w4) |bkt_w4_k| {
        @memset(got_b_bkt, 0x7E00);
        try c.arena.copyIn(c.device, b_out_bkt, std.mem.sliceAsBytes(got_b_bkt));
        try launch(c, bkt_w4_k, .{ (B_R + 15) / 16, B_NE, 1 }, .{ 128, 1, 1 }, abi.Hix2V6BucketGemvArgs{
            .x_i8_va = bx_i8_d.va,
            .x_sc_va = bx_sc_d.va,
            .desc_va = descs_d.va,
            .active_eids_va = b_ae_d.va,
            .active_offs_va = b_ao_d.va,
            .sorted_pairs_va = b_sp_d.va,
            .out_va = b_out_bkt.va,
            .max_active_u = B_NE,
            .out_stride = B_R,
            .expert_mod = B_NE,
            .x_src_div = TK,
            .out_f32 = 0,
            ._pad0 = 0,
        });
        try c.arena.copyOut(c.device, std.mem.sliceAsBytes(got_b_bkt), b_out_bkt);
        try report(out, "dsv41_moe_bucketed_soa_h4_w4", util.common.compareF16VsF64(got_b_bkt, b_ref64), 1e-4);
    }
    if (c.k.v6_moe_bucketed_w13_soa_h4) |bkt_w13_k| {
        @memset(got_b_bkt, 0x7E00);
        try c.arena.copyIn(c.device, b_out_bkt, std.mem.sliceAsBytes(got_b_bkt));
        try launch(c, bkt_w13_k, .{ (B_R + 15) / 16, B_NE, 1 }, .{ 256, 1, 1 }, abi.Hix2V6MoeW13Args{
            .x_i8_va = bx_i8_d.va,
            .x_sc_va = bx_sc_d.va,
            .w1_desc_va = descs_d.va,
            .w3_desc_va = descs_d.va,
            .active_eids_va = b_ae_d.va,
            .active_offs_va = b_ao_d.va,
            .sorted_pairs_va = b_sp_d.va,
            .out_va = b_out_bkt.va,
            .max_active_u = B_NE,
            .out_stride = B_R,
            .expert_mod = B_NE,
            .x_src_div = TK,
            .out_f32 = 0,
            .grid_z = 1,
            .swiglu_limit = 7.0,
            ._pad0 = 0,
        });
        try c.arena.copyOut(c.device, std.mem.sliceAsBytes(got_b_bkt), b_out_bkt);
        const w13_ref64 = try c.allocator.alloc(f64, b_ref64.len);
        defer c.allocator.free(w13_ref64);
        for (b_ref64, w13_ref64) |rv, *dst| {
            const g: f64 = @min(rv, 7.0);
            const u: f64 = std.math.clamp(rv, -7.0, 7.0);
            const sigm: f64 = 1.0 / (1.0 + @exp(-g));
            dst.* = (g * sigm) * u;
        }
        try report(out, "dsv41_moe_bucketed_w13_soa_h4_aos", util.common.compareF16VsF64(got_b_bkt, w13_ref64), 2e-3);
        if (c.k.v6_moe_bucketed_w13_soa_h4_opt) |w13_opt_k| {
            @memset(got_b_bkt, 0x7E00);
            try c.arena.copyIn(c.device, b_out_bkt, std.mem.sliceAsBytes(got_b_bkt));
            try launch(c, w13_opt_k, .{ (B_R + 15) / 16, B_NE, 1 }, .{ 128, 1, 1 }, abi.Hix2V6MoeW13Args{
                .x_i8_va = bx_i8_d.va,
                .x_sc_va = bx_sc_d.va,
                .w1_desc_va = descs_d.va,
                .w3_desc_va = descs_d.va,
                .active_eids_va = b_ae_d.va,
                .active_offs_va = b_ao_d.va,
                .sorted_pairs_va = b_sp_d.va,
                .out_va = b_out_bkt.va,
                .max_active_u = B_NE,
                .out_stride = B_R,
                .expert_mod = B_NE,
                .x_src_div = TK,
                .out_f32 = 0,
                .grid_z = 1,
                .swiglu_limit = 7.0,
                ._pad0 = 0,
            });
            try c.arena.copyOut(c.device, std.mem.sliceAsBytes(got_b_bkt), b_out_bkt);
            try report(out, "dsv41_moe_bucketed_w13_soa_h4_opt", util.common.compareF16VsF64(got_b_bkt, w13_ref64), 2e-3);
        }
    }
    if (c.k.v6_gemv_a8_dsv41_p8_r4_m8 != null) {
        var p8_m = try buildSynthV6(c.allocator, B_R, B_K, &.{23}, 1, true, 0, 0xBEEF_0023);
        defer p8_m.deinit();
        const p8_b = try c.arena.allocUpload(c.device, p8_m.blob, 256);
        var p8_d_h: [2]abi.Hix2Hi2V6Desc = undefined;
        try hi2_blob.fillV6DescsFromBlob(p8_m.blob, p8_b.va, p8_d_h[0..1]);
        p8_d_h[1] = p8_d_h[0];
        const p8_d = try c.arena.allocUpload(c.device, std.mem.sliceAsBytes(&p8_d_h), 256);
        var p8_ref_a = m6_bat_args;
        p8_ref_a.desc_va = p8_d.va;
        p8_ref_a.out_va = b_out_ref.va;
        try launch(c, c.k.v6_gemv_a8_dsv41_sk16_m8, .{ (B_R + 15) / 16, 1, 1 }, .{ 512, 1, 1 }, p8_ref_a);
        try c.arena.copyOut(c.device, std.mem.sliceAsBytes(tg_got_ref[0 .. 6 * B_R]), .{ .va = b_out_ref.va, .offset = b_out_ref.offset, .size = 6 * B_R * 2 });
        for (tg_got_ref[0 .. 6 * B_R], tg_ref64[0 .. 6 * B_R]) |v, *d| d.* = util.common.f16BitsToF64(v);
        p8_ref_a.out_va = b_out_bkt.va;
        try launch(c, c.k.v6_gemv_a8_dsv41_p8_r4_m8.?, .{ (B_R + 3) / 4, 1, 1 }, .{ 128, 1, 1 }, p8_ref_a);
        try c.arena.copyOut(c.device, std.mem.sliceAsBytes(tg_got_nax[0 .. 6 * B_R]), .{ .va = b_out_bkt.va, .offset = b_out_bkt.offset, .size = 6 * B_R * 2 });
        try report(out, "dsv41_p8_r4_m8_dense", util.common.compareF16VsF64(tg_got_nax[0 .. 6 * B_R], tg_ref64[0 .. 6 * B_R]), 1e-4);

        var p8_g_a = p8_ref_a;
        p8_g_a.m_tokens = 3;
        p8_g_a.expert_mod = 2;
        p8_g_a.out_va = b_out_ref.va;
        try launch(c, c.k.v6_wo_a_dsv41_sk16_m8, .{ (B_R + 15) / 16, 2, 1 }, .{ 512, 1, 1 }, p8_g_a);
        try c.arena.copyOut(c.device, std.mem.sliceAsBytes(tg_got_ref[0 .. 6 * B_R]), .{ .va = b_out_ref.va, .offset = b_out_ref.offset, .size = 6 * B_R * 2 });
        for (tg_got_ref[0 .. 6 * B_R], tg_ref64[0 .. 6 * B_R]) |v, *d| d.* = util.common.f16BitsToF64(v);
        p8_g_a.out_va = b_out_bkt.va;
        try launch(c, c.k.v6_gemv_a8_dsv41_p8_r4_m8.?, .{ (B_R + 3) / 4, 2, 1 }, .{ 128, 1, 1 }, p8_g_a);
        try c.arena.copyOut(c.device, std.mem.sliceAsBytes(tg_got_nax[0 .. 6 * B_R]), .{ .va = b_out_bkt.va, .offset = b_out_bkt.offset, .size = 6 * B_R * 2 });
        try report(out, "dsv41_p8_r4_m8_woa", util.common.compareF16VsF64(tg_got_nax[0 .. 6 * B_R], tg_ref64[0 .. 6 * B_R]), 1e-4);
        if (c.k.v6_p8_nax_16x64) |pnx_k| {
            @memset(tg_got_nax[0 .. 6 * B_R], 0x7E00);
            try c.arena.copyIn(c.device, .{ .va = b_out_bkt.va, .offset = b_out_bkt.offset, .size = 6 * B_R * 2 }, std.mem.sliceAsBytes(tg_got_nax[0 .. 6 * B_R]));
            try launch(c, pnx_k, .{ (B_R + 63) / 64, 1, 2 }, .{ 128, 1, 1 }, p8_g_a);
            try c.arena.copyOut(c.device, std.mem.sliceAsBytes(tg_got_nax[0 .. 6 * B_R]), .{ .va = b_out_bkt.va, .offset = b_out_bkt.offset, .size = 6 * B_R * 2 });
            try report(out, "dsv41_p8_nax_16x64_woa", util.common.compareF16VsF64(tg_got_nax[0 .. 6 * B_R], tg_ref64[0 .. 6 * B_R]), 1e-4);
            @memset(tg_got_nax[0 .. 6 * B_R], 0x7E00);
            try c.arena.copyIn(c.device, .{ .va = b_out_bkt.va, .offset = b_out_bkt.offset, .size = 6 * B_R * 2 }, std.mem.sliceAsBytes(tg_got_nax[0 .. 6 * B_R]));
            try launch(c, pnx_k, .{ (B_R + 63) / 64, 1, 1 }, .{ 128, 1, 1 }, p8_ref_a);
            try c.arena.copyOut(c.device, std.mem.sliceAsBytes(tg_got_nax[0 .. 6 * B_R]), .{ .va = b_out_bkt.va, .offset = b_out_bkt.offset, .size = 6 * B_R * 2 });
            try launch(c, c.k.v6_gemv_a8_dsv41_p8_r4_m8.?, .{ (B_R + 3) / 4, 1, 1 }, .{ 128, 1, 1 }, p8_ref_a);
            try c.arena.copyOut(c.device, std.mem.sliceAsBytes(tg_got_ref[0 .. 6 * B_R]), .{ .va = b_out_bkt.va, .offset = b_out_bkt.offset, .size = 6 * B_R * 2 });
            for (tg_got_ref[0 .. 6 * B_R], tg_ref64[0 .. 6 * B_R]) |v, *d| d.* = util.common.f16BitsToF64(v);
            try report(out, "dsv41_p8_nax_16x64_dense", util.common.compareF16VsF64(tg_got_nax[0 .. 6 * B_R], tg_ref64[0 .. 6 * B_R]), 1e-4);
        }
    }
}

pub fn runTestDeepSeek41(
    allocator: std.mem.Allocator,
    io: std.Io,
    device: hal.DeviceHAL,
    q: hal.QueueHandle,
    sig: *hal.Signal,
    hsaco_dir: []const u8,
    mem_kind: hal.MemKind,
    out: anytype,
) !void {
    const is_metal = (device.gfxTarget(0) == hal.METAL_GFX_TARGET);
    const k = try MetalKernels.loadEx(allocator, io, device, hsaco_dir, is_metal);
    var arena = try arena_mod.VramArena.init(device, 0, 128 * 1024 * 1024, mem_kind);
    defer arena.deinit(device);

    const c = Ctx{ .allocator = allocator, .io = io, .device = device, .q = q, .sig = sig, .k = &k, .arena = &arena };
    const mix_cids = [_]u8{ 9, 10, 18, 20, 23, 25, 27, 13, 29 };
    const dsv41_cids = [_]u8{ 1, 2, 5, 6, 17, 23, 33, 38 };

    try testHi2V6Case(c, "hi2v6_metal_gemv_cid20_soa", 1, 256, 512, &.{20}, 1, true, 0, false, out);
    try testHi2V6Case(c, "hi2v6_metal_gemv_mixed_aos", 1, 256, 512, &mix_cids, 1, true, 0, false, out);
    for (dsv41_cids) |cid| {
        var name_buf: [64]u8 = undefined;
        const cname = try std.fmt.bufPrint(&name_buf, "hi2v6_metal_gemv_cid{d}", .{cid});
        try testHi2V6Case(c, cname, 1, 128, 256, &.{cid}, 1, true, 0, false, out);
    }
    try testHi2V6Case(c, "hi2v6_metal_gemv_dsv41_aos", 1, 256, 512, &dsv41_cids, 1, true, 0, false, out);
    {
        var k_sk8 = c.k.*;
        k_sk8.v6_gemv_a8 = c.k.v6_gemv_a8_sk8;
        var kc = c;
        kc.k = &k_sk8;
        try testHi2V6Case(kc, "hi2v6_metal_gemv_sk8_dsv41", 1, 256, 512, &dsv41_cids, 1, true, 0, false, out);
        try testHi2V6Case(kc, "hi2v6_metal_gemv_sk8_cid20_soa", 1, 256, 512, &.{20}, 1, true, 0, false, out);
    }
    if (!is_metal) {
        var k_p8 = c.k.*;
        k_p8.v6_gemv_a8 = c.k.v6_gemv_a8_bucketed;
        var kp = c;
        kp.k = &k_p8;
        try testHi2V6Case(kp, "hi2v6_rdna_gemv_plain8_soa_m1", 1, 256, 512, &.{23}, 1, true, 0, false, out);
        try testHi2V6Case(kp, "hi2v6_rdna_gemv_plain8_soa_m3", 3, 256, 512, &.{23}, 1, true, 0, false, out);
        if (c.k.v6_pf_dot4_32x128x64_soa_fast) |k_sf| {
            const fast_cids = [_]u8{ 1, 2, 5, 6, 17, 33 };
            const m_sf: u32 = 179;
            const r_sf: u32 = 256;
            const k_sf_cols: u32 = 512;
            for (fast_cids) |fcid| {
                const sf_saved = c.arena.mark();
                defer c.arena.reset(sf_saved);
                var synth_sf = try buildSynthV6(c.allocator, r_sf, k_sf_cols, &.{fcid}, 1, true, 0, @as(u32, 0xF541_0000) ^ @as(u32, fcid));
                defer synth_sf.deinit();
                const blob_sf_d = try c.arena.allocUpload(c.device, synth_sf.blob, 256);
                var desc_sf_h: [1]abi.Hix2Hi2V6Desc = undefined;
                try hi2_blob.fillV6DescsFromBlob(synth_sf.blob, blob_sf_d.va, &desc_sf_h);
                const desc_sf_d = try c.arena.allocUpload(c.device, std.mem.sliceAsBytes(&desc_sf_h), 128);
                const x_sf_f16 = try c.allocator.alloc(u16, @as(usize, m_sf) * k_sf_cols);
                defer c.allocator.free(x_sf_f16);
                util.common.fillDetF16(x_sf_f16, @as(u32, 0x5F17_0000) ^ @as(u32, fcid), 0.01);
                const x_sf_f32 = try c.allocator.alloc(f32, x_sf_f16.len);
                defer c.allocator.free(x_sf_f32);
                for (x_sf_f16, x_sf_f32) |hv, *fv| fv.* = @floatCast(@as(f16, @bitCast(hv)));
                const x_sf_d = try c.arena.allocUpload(c.device, std.mem.sliceAsBytes(x_sf_f16), 256);
                const xi_sf_d = try c.arena.alloc(@as(usize, m_sf) * k_sf_cols, 256);
                const xs_sf_d = try c.arena.alloc(@as(usize, m_sf) * 4, 128);
                const out_sf_d = try c.arena.alloc(@as(usize, m_sf) * r_sf * 4, 256);
                try launch(c, c.k.fwht_quant_i8, .{ m_sf, 1, 1 }, .{ 256, 1, 1 }, abi.Hix2FwhtQuantI8Args{
                    .x_va = x_sf_d.va,
                    .inv_col_scale_va = 0,
                    .experts_desc_va = 0,
                    .router_ids_va = 0,
                    .out_i8_va = xi_sf_d.va,
                    .out_sc_va = xs_sf_d.va,
                    .n_rows = m_sf,
                    .x_src_div = 1,
                    .expert_mod = 1,
                    .k_cols = k_sf_cols,
                    .rot_in = 128,
                    .swiglu_mode = abi.HIX2_ACT_SWIGLU_NONE,
                    .gate_cap = 0.0,
                    .up_cap = 0.0,
                    .col_off = 0,
                    .seed = hi2_v6.SEED_COL,
                });
                try launch(c, k_sf, .{ r_sf / 128, (m_sf + 31) / 32, 1 }, .{ 256, 1, 1 }, abi.Hix2V5GemmA8Args{
                    .x_i8_va = xi_sf_d.va,
                    .x_sc_va = xs_sf_d.va,
                    .sorted_ids_va = 0,
                    .cta_info_va = 0,
                    .num_ctas_va = 0,
                    .descs_va = desc_sf_d.va,
                    .out_va = out_sf_d.va,
                    .pairs = m_sf,
                    .x_src_div = 1,
                    .out_stride = r_sf,
                    .expert_mod = 1,
                    .out_f32 = abi.HIX2_V5_GEMM_OUT_F32_BIT,
                    .split_k = 0,
                });
                const ref_sf_f64 = try hi2_v6.evalLinearV6A8SimF64(
                    c.allocator,
                    x_sf_f32,
                    synth_sf.codes,
                    synth_sf.tile_off,
                    synth_sf.tile_cid,
                    synth_sf.row_scale,
                    m_sf,
                    r_sf,
                    k_sf_cols,
                    .{
                        .rot_in = 128,
                        .rot_out = 1,
                        .outer_svh = true,
                        .col_seed = hi2_v6.SEED_COL,
                        .row_seed = hi2_v6.SEED_ROW_V6,
                        .blk_scale = synth_sf.blk_scale,
                        .blk_k = 0,
                    },
                );
                defer c.allocator.free(ref_sf_f64);
                const got_sf = try c.allocator.alloc(f32, ref_sf_f64.len);
                defer c.allocator.free(got_sf);
                try c.arena.copyOut(c.device, std.mem.sliceAsBytes(got_sf), out_sf_d);
                if (c.k.v6_pf_dot4_32x128x64_soa) |k_gen| {
                    const out_gen_d = try c.arena.alloc(@as(usize, m_sf) * r_sf * 4, 256);
                    try launch(c, k_gen, .{ r_sf / 128, (m_sf + 31) / 32, 1 }, .{ 256, 1, 1 }, abi.Hix2V5GemmA8Args{
                        .x_i8_va = xi_sf_d.va,
                        .x_sc_va = xs_sf_d.va,
                        .sorted_ids_va = 0,
                        .cta_info_va = 0,
                        .num_ctas_va = 0,
                        .descs_va = desc_sf_d.va,
                        .out_va = out_gen_d.va,
                        .pairs = m_sf,
                        .x_src_div = 1,
                        .out_stride = r_sf,
                        .expert_mod = 1,
                        .out_f32 = abi.HIX2_V5_GEMM_OUT_F32_BIT,
                        .split_k = 0,
                    });
                    const got_gen = try c.allocator.alloc(f32, ref_sf_f64.len);
                    defer c.allocator.free(got_gen);
                    try c.arena.copyOut(c.device, std.mem.sliceAsBytes(got_gen), out_gen_d);
                    var cmp_name_buf: [64]u8 = undefined;
                    const cmp_name = try std.fmt.bufPrint(&cmp_name_buf, "hi2v6_rdna_pf_soa_fast_vs_gen_cid{d}_m179", .{fcid});
                    try report(out, cmp_name, util.common.compareF32(got_sf, got_gen), 1e-5);
                }
                const ref_sf_f32 = try c.allocator.alloc(f32, ref_sf_f64.len);
                defer c.allocator.free(ref_sf_f32);
                for (ref_sf_f64, ref_sf_f32) |v, *dst| dst.* = @floatCast(v);
                var name_sf_buf: [64]u8 = undefined;
                const sf_name = try std.fmt.bufPrint(&name_sf_buf, "hi2v6_rdna_pf_32x128x64_soa_fast_cid{d}_m179", .{fcid});
                try report(out, sf_name, util.common.compareF32(got_sf, ref_sf_f32), 2e-3);
            }
        }
    }
    try testHi2V6Case(c, "hi2v6_metal_gemv_rotout128", 2, 256, 512, &mix_cids, 128, true, 0, false, out);
    try testHi2V6Case(c, "hi2v6_metal_gemv_blk128", 1, 128, 512, &.{18}, 1, true, 128, false, out);
    if (is_metal) {
        try testHi2V6Case(c, "hi2v6_metal_pf_nax_cid20", 64, 256, 512, &.{20}, 1, true, 0, true, out);
        try testHi2V6Case(c, "hi2v6_metal_pf_nax_mixed_aos", 64, 256, 512, &mix_cids, 1, true, 0, true, out);
        try testHi2V6Case(c, "hi2v6_metal_pf_nax_dsv41_aos", 64, 256, 512, &dsv41_cids, 1, true, 0, true, out);
        try testHi2V6Case(c, "hi2v6_metal_pf_nax_64x64_dsv41_aos", 64, 256, 512, &dsv41_cids, 1, true, 0, true, out);
    }

    try testMhcAndNorm(c, out);
    try testSparseMlaOps(c, out);
    try testMoeOps(c, out);
    if (c.k.dense_bf16_gemm) |bf_gemm_k| {
        const bm: u32 = 65;
        const bn: u32 = 65;
        const bk: u32 = 96;
        const x_h = try allocator.alloc(u16, bm * bk);
        defer allocator.free(x_h);
        const w_h = try allocator.alloc(u16, bn * bk);
        defer allocator.free(w_h);
        const ref_h = try allocator.alloc(u16, bm * bn);
        defer allocator.free(ref_h);
        const got_h = try allocator.alloc(u16, bm * bn);
        defer allocator.free(got_h);
        const ref64 = try allocator.alloc(f64, bm * bn);
        defer allocator.free(ref64);
        util.common.fillDetF16(x_h, 0x2468_1357, 0.02);
        util.common.fillDetF16(w_h, 0x9753_1246, 0.02);
        const x_d = try arena.allocUpload(device, std.mem.sliceAsBytes(x_h), 256);
        const w_d = try arena.allocUpload(device, std.mem.sliceAsBytes(w_h), 256);
        const o_ref_d = try arena.alloc(bm * bn * 2, 256);
        const o_got_d = try arena.alloc(bm * bn * 2, 256);
        const gv_args = Hix2Ds41Bf16GemvArgs{ .x_va = x_d.va, .w_va = w_d.va, .out_va = o_ref_d.va, .m_tokens = bm, .n_rows = bn, .k_cols = bk, .w_is_bf16 = 0, .out_f32 = 0, .pad0 = 0 };
        const gm_args = Hix2Ds41Bf16GemvArgs{ .x_va = x_d.va, .w_va = w_d.va, .out_va = o_got_d.va, .m_tokens = bm, .n_rows = bn, .k_cols = bk, .w_is_bf16 = 0, .out_f32 = 0, .pad0 = 0 };
        try launch(c, c.k.dense_bf16_gemv, .{ (bn + 3) / 4, bm, 1 }, .{ 128, 1, 1 }, gv_args);
        try launch(c, bf_gemm_k, .{ (bn + 63) / 64, (bm + 63) / 64, 1 }, .{ 128, 1, 1 }, gm_args);
        try arena.copyOut(device, std.mem.sliceAsBytes(ref_h), o_ref_d);
        try arena.copyOut(device, std.mem.sliceAsBytes(got_h), o_got_d);
        for (ref_h, ref64) |v, *d| d.* = util.common.f16BitsToF64(v);
        try report(out, "dsv41_dense_bf16_gemm_65x65x96", util.common.compareF16VsF64(got_h, ref64), 1e-3);

        // Also test w_is_bf16=1 parity path against CPU f64 reference.
        const w_bf_h = try allocator.alloc(u16, bn * bk);
        defer allocator.free(w_bf_h);
        for (w_bf_h, 0..) |*dst, idx| {
            const v: f32 = @as(f32, @floatFromInt(@as(i32, @intCast((idx * 13 + 7) % 97)) - 48)) * 0.02;
            dst.* = @intCast(@as(u32, @bitCast(v)) >> 16);
        }
        const w_bf_d = try arena.allocUpload(device, std.mem.sliceAsBytes(w_bf_h), 256);
        var bf_gv_args = gv_args;
        bf_gv_args.w_va = w_bf_d.va;
        bf_gv_args.w_is_bf16 = 1;
        var bf_gm_args = gm_args;
        bf_gm_args.w_va = w_bf_d.va;
        bf_gm_args.w_is_bf16 = 1;
        try launch(c, c.k.dense_bf16_gemv, .{ (bn + 3) / 4, bm, 1 }, .{ 128, 1, 1 }, bf_gv_args);
        try launch(c, bf_gemm_k, .{ (bn + 63) / 64, (bm + 63) / 64, 1 }, .{ 128, 1, 1 }, bf_gm_args);
        try arena.copyOut(device, std.mem.sliceAsBytes(ref_h), o_ref_d);
        try arena.copyOut(device, std.mem.sliceAsBytes(got_h), o_got_d);
        for (ref_h, ref64) |v, *d| d.* = util.common.f16BitsToF64(v);
        try report(out, "dsv41_dense_bf16_gemm_bf16_65x65x96", util.common.compareF16VsF64(got_h, ref64), 1e-3);

        // Verify small-value (<2^-24, 0x3280=2^-26) and >65504 BF16 fallback on dense_bf16_gemv vs CPU f64.
        const x_extreme_h = try allocator.alloc(u16, bm * bk);
        defer allocator.free(x_extreme_h);
        @memset(x_extreme_h, 0);
        @memset(w_bf_h, 0);
        for (0..bm) |mi| {
            if ((mi & 1) == 0) {
                // Even rows: x = 65504.0 (0x7bff) * w = 2^-26 (0x3280) -> ~0.000976 (non-zero iff not flushed to FP16 zero)
                x_extreme_h[mi * bk + 0] = 0x7bff;
            } else {
                // Odd rows: x = 2^-14 (0x0400) * w = 65536.0 (0x4780) -> 4.0 (Inf if narrowed to FP16)
                x_extreme_h[mi * bk + 1] = 0x0400;
            }
        }
        for (0..bn) |ni| {
            w_bf_h[ni * bk + 0] = 0x3280;
            w_bf_h[ni * bk + 1] = 0x4780;
        }
        const x_ext_d = try arena.allocUpload(device, std.mem.sliceAsBytes(x_extreme_h), 256);
        const w_ext_d = try arena.allocUpload(device, std.mem.sliceAsBytes(w_bf_h), 256);
        const ext_gv_args = Hix2Ds41Bf16GemvArgs{ .x_va = x_ext_d.va, .w_va = w_ext_d.va, .out_va = o_got_d.va, .m_tokens = bm, .n_rows = bn, .k_cols = bk, .w_is_bf16 = 1, .out_f32 = 0, .pad0 = 0 };
        try launch(c, c.k.dense_bf16_gemv, .{ (bn + 3) / 4, bm, 1 }, .{ 128, 1, 1 }, ext_gv_args);
        try arena.copyOut(device, std.mem.sliceAsBytes(got_h), o_got_d);
        const exp_small: f64 = 65504.0 * std.math.ldexp(@as(f64, 1.0), -26);
        const exp_large: f64 = std.math.ldexp(@as(f64, 1.0), -14) * 65536.0;
        for (0..bm) |mi| {
            const v = if ((mi & 1) == 0) exp_small else exp_large;
            @memset(ref64[mi * bn .. (mi + 1) * bn], v);
        }
        try report(out, "dsv41_dense_bf16_gemv_subnormal_overflow_65x65x96", util.common.compareF16VsF64(got_h, ref64), 1e-3);

        // Verify batched pad0=1 (uint4 + LDS s_x) matches CPU f64 for m=6, n=65, k=96
        const bm6: u32 = 6;
        for (0..bm6) |mi| {
            for (0..bk) |ki| x_h[mi * bk + ki] = util.common.f32ToF16Bits(@as(f32, @floatFromInt(@as(i32, @intCast((mi * 13 + ki * 7) % 19)) - 9)) * 0.15);
        }
        for (0..bn) |ni| {
            for (0..bk) |ki| {
                const fv = @as(f32, @floatFromInt(@as(i32, @intCast((ni * 5 + ki * 11) % 23)) - 11)) * 0.12;
                w_bf_h[ni * bk + ki] = @intCast(@as(u32, @bitCast(fv)) >> 16);
            }
        }
        try arena.copyIn(device, x_d, std.mem.sliceAsBytes(x_h));
        try arena.copyIn(device, w_bf_d, std.mem.sliceAsBytes(w_bf_h));
        const bat_gv_args = Hix2Ds41Bf16GemvArgs{ .x_va = x_d.va, .w_va = w_bf_d.va, .out_va = o_got_d.va, .m_tokens = bm6, .n_rows = bn, .k_cols = bk, .w_is_bf16 = 1, .out_f32 = 0, .pad0 = 1 };
        try launch(c, c.k.dense_bf16_gemv, .{ (bn + 3) / 4, 1, 1 }, .{ 128, 1, 1 }, bat_gv_args);
        try arena.copyOut(device, std.mem.sliceAsBytes(got_h[0 .. bm6 * bn]), .{ .va = o_got_d.va, .offset = o_got_d.offset, .size = bm6 * bn * 2 });
        for (0..bm6) |mi| {
            for (0..bn) |ni| {
                var acc: f64 = 0.0;
                for (0..bk) |ki| {
                    const wf: f64 = @floatCast(@as(f32, @bitCast(@as(u32, w_bf_h[ni * bk + ki]) << 16)));
                    acc += util.common.f16BitsToF64(x_h[mi * bk + ki]) * wf;
                }
                ref64[mi * bn + ni] = acc;
            }
        }
        try report(out, "dsv41_dense_bf16_gemv_batched_m6_6x65x96", util.common.compareF16VsF64(got_h[0 .. bm6 * bn], ref64[0 .. bm6 * bn]), 1e-3);
    }
    // Parity check DSV41 compact decode GEMV variants (m=1 and m=6) against sk8 on Metal
    if (is_metal) {
        const PR: u32 = 256;
        const PK: u32 = 512;
        const PM: u32 = 6;
        var psynth = try buildSynthV6(allocator, PR, PK, &dsv41_cids, 1, true, 0, 0xFACE_0123);
        defer psynth.deinit();
        const pblob = try arena.allocUpload(device, psynth.blob, 256);
        var pdesc_h: [1]abi.Hix2Hi2V6Desc = undefined;
        try hi2_blob.fillV6DescsFromBlob(psynth.blob, pblob.va, &pdesc_h);
        const pdesc_d = try arena.allocUpload(device, std.mem.sliceAsBytes(&pdesc_h), 128);
        const px_i8 = try allocator.alloc(i8, PM * PK);
        defer allocator.free(px_i8);
        for (px_i8, 0..) |*v, idx| v.* = @intCast(@as(i32, @intCast(idx % 17)) - 8);
        const px_sc = try allocator.alloc(f32, PM);
        defer allocator.free(px_sc);
        for (px_sc, 0..) |*v, idx| v.* = 0.02 + 0.004 * @as(f32, @floatFromInt(idx));
        const px_d = try arena.allocUpload(device, std.mem.sliceAsBytes(px_i8), 256);
        const psc_d = try arena.allocUpload(device, std.mem.sliceAsBytes(px_sc), 128);
        const po_ref_d = try arena.alloc(PM * PR * 2, 256);
        const po_got_d = try arena.alloc(PM * PR * 2, 256);
        const po_ref_h = try allocator.alloc(u16, PM * PR);
        defer allocator.free(po_ref_h);
        const po_got_h = try allocator.alloc(u16, PM * PR);
        defer allocator.free(po_got_h);
        const po_ref64 = try allocator.alloc(f64, PM * PR);
        defer allocator.free(po_ref64);
        const pv_ref = abi.Hix2V5GemvA8Args{
            .x_i8_va = px_d.va,
            .x_sc_va = psc_d.va,
            .desc_va = pdesc_d.va,
            .router_ids_va = 0,
            .out_va = po_ref_d.va,
            .m_tokens = PM,
            .out_stride = PR,
            .expert_mod = 1,
            .x_src_div = 1,
            .out_f32 = 0,
            .use_slc = 0,
        };
        var pv_got = pv_ref;
        pv_got.out_va = po_got_d.va;
        try launch(c, c.k.v6_gemv_a8_sk8, .{ PR / 16, PM, 1 }, .{ 256, 1, 1 }, pv_ref);
        try arena.copyOut(device, std.mem.sliceAsBytes(po_ref_h), po_ref_d);
        for (po_ref_h, po_ref64) |v, *d| d.* = util.common.f16BitsToF64(v);

        var pv_m1 = pv_got;
        pv_m1.m_tokens = 1;
        try launch(c, c.k.v6_gemv_a8_dsv41_sk16, .{ PR / 16, 1, 1 }, .{ 512, 1, 1 }, pv_m1);
        try arena.copyOut(device, std.mem.sliceAsBytes(po_got_h[0..PR]), .{ .va = po_got_d.va, .offset = po_got_d.offset, .size = PR * 2 });
        try report(out, "dsv41_gemv_dsv41_sk16_m1", util.common.compareF16VsF64(po_got_h[0..PR], po_ref64[0..PR]), 1e-4);

        try launch(c, c.k.v6_gemv_a8_dsv41_sk8_r2, .{ PR / 32, 1, 1 }, .{ 256, 1, 1 }, pv_m1);
        try arena.copyOut(device, std.mem.sliceAsBytes(po_got_h[0..PR]), .{ .va = po_got_d.va, .offset = po_got_d.offset, .size = PR * 2 });
        try report(out, "dsv41_gemv_dsv41_sk8_r2_m1", util.common.compareF16VsF64(po_got_h[0..PR], po_ref64[0..PR]), 1e-4);

        try launch(c, c.k.v6_gemv_a8_dsv41_sk16_m8, .{ PR / 16, 1, 1 }, .{ 512, 1, 1 }, pv_got);
        try arena.copyOut(device, std.mem.sliceAsBytes(po_got_h), po_got_d);
        try report(out, "dsv41_gemv_dsv41_sk16_m6", util.common.compareF16VsF64(po_got_h, po_ref64), 1e-4);

        // Grouped wo_a batched kernels (expert_mod=2 groups, PM=6) parity vs sk8 reference on group=0..1
        var pv_g1 = pv_got;
        pv_g1.expert_mod = 2;
        const g_descs_h = [2]abi.Hix2Hi2V6Desc{ pdesc_h[0], pdesc_h[0] };
        const g_descs_d = try arena.allocUpload(device, std.mem.sliceAsBytes(&g_descs_h), 256);
        pv_g1.desc_va = g_descs_d.va;
        pv_g1.m_tokens = 3; // 3 tokens * 2 groups = 6 x_rows
        try launch(c, c.k.v6_wo_a_dsv41_sk16_m8, .{ PR / 16, 2, 1 }, .{ 512, 1, 1 }, pv_g1);
        try arena.copyOut(device, std.mem.sliceAsBytes(po_got_h), po_got_d);
        try report(out, "dsv41_wo_a_sk16_m8", util.common.compareF16VsF64(po_got_h, po_ref64), 1e-4);

        try launch(c, c.k.v6_wo_a_tg_nax_64x64, .{ PR / 64, 1, 2 }, .{ 256, 1, 1 }, pv_g1);
        try arena.copyOut(device, std.mem.sliceAsBytes(po_got_h), po_got_d);
        try report(out, "dsv41_wo_a_tg_nax_64x64", util.common.compareF16VsF64(po_got_h, po_ref64), 1e-4);
    }
    if (is_metal) {
        try testTrellisMxMetalParity(c, hsaco_dir, out);
    } else {
        try testTrellisMxRdnaParity(c, hsaco_dir, out);
    }
    try out.print("[PASS] deepseek41: all HI2 v6.2 + mHC + Sparse MLA + MoE ({s}) parity tests passed\n", .{if (is_metal) "Metal" else "RDNA"});
}

fn fwhtInplaceF64(buf: []f64) void {
    var stride: usize = 1;
    while (stride < buf.len) : (stride <<= 1) {
        const blk = stride << 1;
        var base: usize = 0;
        while (base < buf.len) : (base += blk) {
            for (0..stride) |j| {
                const a = buf[base + j];
                const b = buf[base + j + stride];
                buf[base + j] = a + b;
                buf[base + j + stride] = a - b;
            }
        }
    }
    const inv = 1.0 / @sqrt(@as(f64, @floatFromInt(buf.len)));
    for (buf) |*v| v.* *= inv;
}

fn decodeTrellisTileWordRef(
    tile_u32: []const u32,
    rate: u8,
    bits: u32,
    exps: []const u8,
    r_total: u32,
    k_cols: u32,
    luts: *const trellismx_mod.TrellisLuts,
    out_w: []f64,
) void {
    const e2m1_vals = [16]f64{ 0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0, -0.0, -0.5, -1.0, -1.5, -2.0, -3.0, -4.0, -6.0 };
    const n_rt = r_total / 16;
    const n_kt = k_cols / 16;
    const n_k32 = k_cols / 32;
    const words_pt = 8 * bits;
    const ring_sz = 8 * bits;

    for (0..n_rt) |rt| {
        for (0..n_kt) |kt| {
            const tile = tile_u32[(rt * n_kt + kt) * words_pt ..][0..words_pt];
            const col32 = kt >> 1;
            for (0..32) |lane_usize| {
                const lane: u32 = @intCast(lane_usize);
                const b1: u32 = (8 * lane + 257) * bits;
                const b0: u32 = b1 - 16;
                const b2: u32 = b1 + 7 * bits;
                const widx0: u32 = b0 >> 5;
                const widx2: u32 = (b2 - 1) >> 5;
                const span: u32 = widx2 - widx0;
                const ia: u32 = if (widx0 >= ring_sz) widx0 - ring_sz else widx0;
                const ib: u32 = if (widx2 >= ring_sz) widx2 - ring_sz else widx2;
                const s2: u32 = (widx2 + 1) * 32 - b2;

                var wins: [8]u32 = undefined;
                if (span == 0) {
                    const w = tile[ia];
                    for (0..8) |j| {
                        wins[j] = (w >> @intCast(s2 + (7 - @as(u32, @intCast(j))) * bits)) & 0xFFFF;
                    }
                } else if (span == 1) {
                    const pair: u64 = (@as(u64, tile[ia]) << 32) | @as(u64, tile[ib]);
                    for (0..8) |j| {
                        wins[j] = @intCast((pair >> @intCast(s2 + (7 - @as(u32, @intCast(j))) * bits)) & 0xFFFF);
                    }
                } else {
                    const im_raw = widx0 + 1;
                    const im = if (im_raw >= ring_sz) im_raw - ring_sz else im_raw;
                    const w_ia: u64 = tile[ia];
                    const w_im: u64 = tile[im];
                    const w_ib: u64 = tile[ib];
                    const pair_hi = (w_im << 32) | w_ib;
                    const pair_lo = (w_ia << 32) | w_im;
                    const s2_lo = s2 + 4 * bits - 32;
                    for (0..4) |j| {
                        wins[j] = @intCast((pair_lo >> @intCast(s2_lo + (3 - @as(u32, @intCast(j))) * bits)) & 0xFFFF);
                    }
                    for (4..8) |j| {
                        wins[j] = @intCast((pair_hi >> @intCast(s2 + (7 - @as(u32, @intCast(j))) * bits)) & 0xFFFF);
                    }
                }

                const r = lane & 3;
                const n0 = 2 * (lane >> 3) + ((lane >> 2) & 1);
                const row0 = rt * 16 + n0;
                const row1 = row0 + 8;
                const exp0 = exps[row0 * n_k32 + col32];
                const exp1 = exps[row1 * n_k32 + col32];
                const sc0 = std.math.ldexp(@as(f64, 1.0), @as(i32, exp0) - 127);
                const sc1 = std.math.ldexp(@as(f64, 1.0), @as(i32, exp1) - 127);
                const cols = [4]usize{ kt * 16 + 2 * r + 0, kt * 16 + 2 * r + 1, kt * 16 + 2 * r + 8, kt * 16 + 2 * r + 9 };

                for (0..4) |j| {
                    const win = wins[j];
                    const qv: f64 = if (rate != trellismx_mod.RATE_K4)
                        e2m1_vals[(luts.e2m1_u32[win >> 3] >> @intCast((win & 7) * 4)) & 0xF]
                    else
                        @floatCast(mxfp_quant.fp8E4m3ToF32(luts.e4m3_u8[win]));
                    out_w[row0 * k_cols + cols[j]] = qv * sc0;
                }
                for (0..4) |j| {
                    const win = wins[j + 4];
                    const qv: f64 = if (rate != trellismx_mod.RATE_K4)
                        e2m1_vals[(luts.e2m1_u32[win >> 3] >> @intCast((win & 7) * 4)) & 0xF]
                    else
                        @floatCast(mxfp_quant.fp8E4m3ToF32(luts.e4m3_u8[win]));
                    out_w[row1 * k_cols + cols[j]] = qv * sc1;
                }
            }
        }
    }
}

fn uploadSynthTrellisDesc(
    c: Ctx,
    arena: *arena_mod.VramArena,
    r_total: u32,
    k_cols: u32,
    rate: u8,
    bits: u32,
    seed: u32,
    exps_out: []u8,
    w_ref_out: []f64,
    luts: *const trellismx_mod.TrellisLuts,
) !abi.Hix2Ds41TrellisDesc {
    const allocator = c.allocator;
    const words_pt = 8 * bits;
    const n_tiles = (r_total / 16) * (k_cols / 16);
    const tiles = try allocator.alloc(u32, n_tiles * words_pt);
    defer allocator.free(tiles);
    var s: u32 = seed;
    for (tiles) |*tw| tw.* = xs32(&s);
    const tile_va = (try arena.allocUpload(c.device, std.mem.sliceAsBytes(tiles), 256)).va;

    const n_k32 = k_cols / 32;
    for (0..r_total) |r| {
        const base_exp: u8 = @intCast(120 + (r % 5));
        for (0..n_k32) |col32| {
            var exp_v: u8 = base_exp + @as(u8, @intCast((col32 + r) & 1));
            // Inject positive and negative CSF exceptions on selected rows/blocks (span <= 3)
            if (rate != trellismx_mod.RATE_K4 and (r % 37 == 5) and (col32 == 3 or col32 == 11)) {
                exp_v = if (col32 == 3) base_exp + 2 else base_exp - 1;
            }
            exps_out[r * n_k32 + col32] = exp_v;
        }
    }
    decodeTrellisTileWordRef(tiles, rate, bits, exps_out, r_total, k_cols, luts, w_ref_out);

    var enc = try trellismx_mod.encodeMatrixScales(allocator, exps_out, r_total, n_k32, rate == trellismx_mod.RATE_K4);
    defer enc.deinit();

    if (enc.is_k4) {
        const sc_va = (try arena.allocUpload(c.device, enc.scale_meta, 256)).va;
        return .{
            .trellis_va = tile_va,
            .scale_base_va = 0,
            .scale_meta_va = sc_va,
            .scale_bp_va = 0,
            .exc_row_off_va = 0,
            .exc_col_va = 0,
            .exc_exp_va = 0,
            .r_total = r_total,
            .k_cols = k_cols,
            .rate = rate,
            .bits = bits,
            .words_per_tile = words_pt,
            .bp_words = 0,
            .flags = 0,
            .pad0 = 0,
        };
    }

    const base_va = (try arena.allocUpload(c.device, enc.scale_base, 256)).va;
    const meta_va = (try arena.allocUpload(c.device, enc.scale_meta, 256)).va;
    const bp_va = (try arena.allocUpload(c.device, std.mem.sliceAsBytes(enc.scale_bp), 256)).va;
    var exc_off_va: u64 = 0;
    var exc_col_va: u64 = 0;
    var exc_exp_va: u64 = 0;
    if (enc.exc_col.len > 0) {
        exc_off_va = (try arena.allocUpload(c.device, std.mem.sliceAsBytes(enc.exc_row_off), 256)).va;
        exc_col_va = (try arena.allocUpload(c.device, std.mem.sliceAsBytes(enc.exc_col), 256)).va;
        exc_exp_va = (try arena.allocUpload(c.device, enc.exc_exp, 256)).va;
    }
    return .{
        .trellis_va = tile_va,
        .scale_base_va = base_va,
        .scale_meta_va = meta_va,
        .scale_bp_va = bp_va,
        .exc_row_off_va = exc_off_va,
        .exc_col_va = exc_col_va,
        .exc_exp_va = exc_exp_va,
        .r_total = r_total,
        .k_cols = k_cols,
        .rate = rate,
        .bits = bits,
        .words_per_tile = words_pt,
        .bp_words = enc.bp_words,
        .flags = abi.HIX2_TRELLIS_FLAG_CSF,
        .pad0 = 0,
    };
}

fn testTrellisMxMetalParity(c: Ctx, hsaco_dir: []const u8, out: anytype) !void {
    const allocator = c.allocator;
    const device = c.device;
    const tm_mod = try device.loadHsacoFile(allocator, c.io, 0, hsaco_dir, "dsv41_trellismx.hsaco");
    const moe_mod = try device.loadHsacoFile(allocator, c.io, 0, hsaco_dir, "dsv41_moe.hsaco");
    const k_mk_chunks = try device.getKernel(moe_mod, "hix2_ds41_moe_make_chunks");
    const k_in_b = try device.getKernel(tm_mod, "hix2_ds41_trellismx_input_boundary_i8");
    const k_inter_b = try device.getKernel(tm_mod, "hix2_ds41_trellismx_inter_boundary_i8");
    const k_out_acc = try device.getKernel(tm_mod, "hix2_ds41_trellismx_output_accum");
    const k_quant = try device.getKernel(tm_mod, "hix2_ds41_quant_i8_row");
    const k_dec_csf = try device.getKernel(tm_mod, "hix2_ds41_trellismx_decode_i8_csf");
    const k_gemv = try device.getKernel(tm_mod, "hix2_ds41_trellismx_gemv_grouped");
    const k_gemv_fast = try device.getKernel(tm_mod, "hix2_ds41_trellismx_gemv_fast");
    const k_gemv_m1_lut = try device.getKernel(tm_mod, "hix2_ds41_trellismx_gemv_m1_lut");
    const k_gemv_m1_2rt = try device.getKernel(tm_mod, "hix2_ds41_trellismx_gemv_m1_2rt");
    const k_gemv_2rt_loop = try device.getKernel(tm_mod, "hix2_ds41_trellismx_gemv_2rt_loop");
    const k_gemv_2rt_m4 = try device.getKernel(tm_mod, "hix2_ds41_trellismx_gemv_2rt_m4");
    const k_bm16 = try device.getKernel(tm_mod, "hix2_ds41_trellismx_moe_nax_bm16_bn64");
    const k_bm16_bk128 = try device.getKernel(tm_mod, "hix2_ds41_trellismx_moe_nax_bm16_bk128");
    const k_bm64 = try device.getKernel(tm_mod, "hix2_ds41_trellismx_moe_nax_bm64_bn128");
    const k_bk128 = try device.getKernel(tm_mod, "hix2_ds41_trellismx_moe_nax_bm64_bk128");
    const k_bk128_chk = try device.getKernel(tm_mod, "hix2_ds41_trellismx_moe_nax_bm64_bk128_chunked");
    const k_u32_chk_t = try device.getKernel(tm_mod, "hix2_ds41_trellismx_moe_nax_bm64_bk128_u32_chunked");

    const arena = c.arena;
    const saved_arena = arena.mark();
    defer arena.reset(saved_arena);

    const luts = trellismx_mod.buildTrellisMxLuts();
    const lut2_va = (try arena.allocUpload(device, luts.e2m1CombinedBytes(), 256)).va;
    const lut8_va = (try arena.allocUpload(device, &luts.e4m3_u8, 256)).va;

    // 1. quant_i8_row parity vs CPU
    {
        const n_rows: u32 = 4;
        const k_cols: u32 = 256;
        const x_h = try allocator.alloc(u16, n_rows * k_cols);
        defer allocator.free(x_h);
        util.common.fillDetF16(x_h, 0x1357_2468, 0.25);
        const x_d = try arena.allocUpload(device, std.mem.sliceAsBytes(x_h), 256);
        const out_i8_d = try arena.alloc(n_rows * k_cols, 256);
        const out_sc_d = try arena.alloc(n_rows * 4, 256);
        try launch(c, k_quant, .{ n_rows, 1, 1 }, .{ 256, 1, 1 }, abi.Hix2Ds41QuantI8RowArgs{
            .x_va = x_d.va,
            .out_i8_va = out_i8_d.va,
            .out_sc_va = out_sc_d.va,
            .n_rows = n_rows,
            .k_cols = k_cols,
            .x_stride = 0,
            .pad0 = 0,
        });
        const got_i8 = try allocator.alloc(i8, n_rows * k_cols);
        defer allocator.free(got_i8);
        const got_sc = try allocator.alloc(f32, n_rows);
        defer allocator.free(got_sc);
        try arena.copyOut(device, std.mem.sliceAsBytes(got_i8), out_i8_d);
        try arena.copyOut(device, std.mem.sliceAsBytes(got_sc), out_sc_d);
        var max_q_diff: u32 = 0;
        for (0..n_rows) |r| {
            var amax: f32 = 0.0;
            for (0..k_cols) |ki| amax = @max(amax, @abs(@as(f32, @floatCast(@as(f16, @bitCast(x_h[r * k_cols + ki]))))));
            const sc: f32 = if (amax > 0.0) amax / 127.0 else 1.0;
            if (@abs(got_sc[r] - sc) > 1e-6) return error.VerificationFailed;
            for (0..k_cols) |ki| {
                const vf: f32 = @floatCast(@as(f16, @bitCast(x_h[r * k_cols + ki])));
                const q_ref: i32 = @intFromFloat(@max(@as(f32, -127.0), @min(@as(f32, 127.0), @round(vf * (127.0 / amax)))));
                max_q_diff = @max(max_q_diff, @abs(@as(i32, got_i8[r * k_cols + ki]) - q_ref));
            }
        }
        if (max_q_diff > 1) return error.VerificationFailed;
        try out.print("  [PASS] dsv41_trellismx_metal_quant_i8_row max_q_diff={d}\n", .{max_q_diff});
    }

    // 2. Expert kernels across K2, K3, K4 at m=1 (gemv_grouped), m=6 (bm16_bn64), m=64 (bm64_bn128 & bm64_bk128), plus decode_i8_csf
    const R: u32 = 256;
    const K: u32 = 512;
    const ne: u32 = 3;
    const rates = [3]u8{ trellismx_mod.RATE_K2, trellismx_mod.RATE_K3, trellismx_mod.RATE_K4 };
    const bits_arr = [3]u32{ 2, 3, 4 };
    var descs: [3]abi.Hix2Ds41TrellisDesc = undefined;
    const exps_buf = try allocator.alloc(u8, 3 * R * (K / 32));
    defer allocator.free(exps_buf);
    const w_refs = try allocator.alloc(f64, 3 * R * K);
    defer allocator.free(w_refs);

    for (0..3) |ei| {
        const exp_slice = exps_buf[ei * R * (K / 32) ..][0 .. R * (K / 32)];
        const w_slice = w_refs[ei * R * K ..][0 .. R * K];
        descs[ei] = try uploadSynthTrellisDesc(c, arena, R, K, rates[ei], bits_arr[ei], 0xCAFE_0001 + @as(u32, @intCast(ei)) * 97, exp_slice, w_slice, &luts);
    }
    const descs_d = try arena.allocUpload(device, std.mem.sliceAsBytes(&descs), 256);

    // Check decode_i8_csf parity on K2 and K3 against CPU reference
    {
        const w_i8_d = try arena.alloc(R * K, 256);
        const got_i8 = try allocator.alloc(i8, R * K);
        defer allocator.free(got_i8);
        for (0..2) |ei| {
            const n_tiles: u32 = (R / 16) * (K / 16);
            try launch(c, k_dec_csf, .{ (n_tiles + 7) / 8, 1, 1 }, .{ 256, 1, 1 }, abi.Hix2Ds41TrellisDecodeArgs{
                .desc_va = descs_d.va + ei * @sizeOf(abi.Hix2Ds41TrellisDesc),
                .lut_e2m1_va = lut2_va,
                .out_i8_va = w_i8_d.va,
                .r0 = 0,
                .ns = R,
                .k_cols = K,
                .pad0 = 0,
            });
            try arena.copyOut(device, std.mem.sliceAsBytes(got_i8), w_i8_d);
            const exp_slice = exps_buf[ei * R * (K / 32) ..][0 .. R * (K / 32)];
            const w_slice = w_refs[ei * R * K ..][0 .. R * K];
            var mismatches: usize = 0;
            for (0..R) |r| {
                const base_exp = exp_slice[r * (K / 32)];
                var min_exp: u8 = base_exp;
                for (0..(K / 32)) |col32| min_exp = @min(min_exp, exp_slice[r * (K / 32) + col32]);
                // decode_i8_csf outputs signed 2*E2M1 << shift, so its effective scale is 0.5 * 2^(min_exp - 127).
                const base_sc = std.math.ldexp(@as(f64, 1.0), @as(i32, min_exp) - 128);
                for (0..K) |kc| {
                    const got_f = @as(f64, @floatFromInt(got_i8[r * K + kc])) * base_sc;
                    if (@abs(got_f - w_slice[r * K + kc]) > 1e-6) mismatches += 1;
                }
            }
            if (mismatches != 0) return error.VerificationFailed;
        }
        try out.print("  [PASS] dsv41_trellismx_metal_decode_i8_csf bit-exact on K2/K3 with CSF exceptions\n", .{});
    }

    const M_MAX: u32 = 64;
    const TK: u32 = 3;
    const PAIRS_MAX: u32 = M_MAX * TK;
    const x_i8_h = try allocator.alloc(i8, M_MAX * K);
    defer allocator.free(x_i8_h);
    var xs: u32 = 0x9182_7364;
    for (x_i8_h) |*v| v.* = @intCast(@as(i32, @intCast(xs32(&xs) % 19)) - 9);
    const x_sc_h = try allocator.alloc(f32, M_MAX);
    defer allocator.free(x_sc_h);
    for (x_sc_h, 0..) |*v, idx| v.* = 0.015 + 0.002 * @as(f32, @floatFromInt(idx % 11));
    const rids_h = try allocator.alloc(i32, PAIRS_MAX);
    defer allocator.free(rids_h);
    for (0..M_MAX) |mi| {
        for (0..TK) |ti| rids_h[mi * TK + ti] = @intCast((mi + ti) % ne);
    }

    const x_i8_d = try arena.allocUpload(device, std.mem.sliceAsBytes(x_i8_h), 256);
    const x_sc_d = try arena.allocUpload(device, std.mem.sliceAsBytes(x_sc_h), 256);
    const rids_d = try arena.allocUpload(device, std.mem.sliceAsBytes(rids_h), 256);
    const act_eids_d = try arena.alloc(ne * 4, 256);
    const act_offs_d = try arena.alloc(ne * 8, 256);
    const sorted_d = try arena.alloc(PAIRS_MAX * 4, 256);
    const chunks_d = try arena.alloc((ne + PAIRS_MAX / 64 + 4) * 4, 256);
    const out_d = try arena.alloc(PAIRS_MAX * R * 2, 256);
    const got_h = try allocator.alloc(u16, PAIRS_MAX * R);
    defer allocator.free(got_h);
    const ref64 = try allocator.alloc(f64, PAIRS_MAX * R);
    defer allocator.free(ref64);

    const case_ms = [_]u32{ 1, 6, 16, 32, 64 };
    for (case_ms) |m_cur| {
        const pairs_cur = m_cur * TK;
        const max_act_u = @min(pairs_cur, ne);
        try launch(c, c.k.moe_bucket, .{ 1, 1, 1 }, .{ 256, 1, 1 }, abi.Hix2Ds41MoeBucketArgs{
            .eids_va = rids_d.va,
            .active_eids_va = act_eids_d.va,
            .active_offs_va = act_offs_d.va,
            .sorted_pairs_va = sorted_d.va,
            .pairs = pairs_cur,
            .n_experts = ne,
        });
        for (0..pairs_cur) |pid| {
            const mi = pid / TK;
            const eid: usize = @intCast(rids_h[pid]);
            const xsc_f: f64 = x_sc_h[mi];
            const w_slice = w_refs[eid * R * K ..][0 .. R * K];
            for (0..R) |rn| {
                var acc: f64 = 0.0;
                for (0..K) |kc| {
                    acc += w_slice[rn * K + kc] * (@as(f64, @floatFromInt(x_i8_h[mi * K + kc])) * xsc_f);
                }
                ref64[pid * R + rn] = acc;
            }
        }
        const mb_args = abi.Hix2Ds41TrellisMoeBucketArgs{
            .x_i8_va = x_i8_d.va,
            .x_sc_va = x_sc_d.va,
            .descs_va = descs_d.va,
            .lut_e2m1_va = lut2_va,
            .lut_e4m3_va = lut8_va,
            .active_eids_va = act_eids_d.va,
            .active_offs_va = act_offs_d.va,
            .sorted_pairs_va = sorted_d.va,
            .out_va = out_d.va,
            .max_active_u = max_act_u,
            .out_stride = R,
            .expert_mod = ne,
            .x_src_div = TK,
            .x_is_pid = 0,
            .use_slc = 0,
        };
        if (m_cur == 1) {
            const m1_cases = [_]struct {
                kern: hal.KernelDesc,
                grid_x: u32,
                blk_x: u32,
                name: []const u8,
            }{
                .{ .kern = k_gemv, .grid_x = R / 16, .blk_x = 128, .name = "dsv41_trellismx_metal_gemv_m1_k2k3k4" },
                .{ .kern = k_gemv_fast, .grid_x = R / 16, .blk_x = 256, .name = "dsv41_trellismx_metal_gemv_fast_k2k3k4" },
                .{ .kern = k_gemv_m1_lut, .grid_x = R / 16, .blk_x = 128, .name = "dsv41_trellismx_metal_gemv_m1_lut_k2k3k4" },
                .{ .kern = k_gemv_m1_2rt, .grid_x = (R / 16 + 1) / 2, .blk_x = 128, .name = "dsv41_trellismx_metal_gemv_m1_2rt_k2k3k4" },
                .{ .kern = k_gemv_2rt_m4, .grid_x = (R / 16 + 1) / 2, .blk_x = 128, .name = "dsv41_trellismx_metal_gemv_2rt_m4_m1_k2k3k4" },
            };
            for (m1_cases) |tc| {
                @memset(got_h[0 .. pairs_cur * R], 0x7E00);
                try arena.copyIn(device, .{ .va = out_d.va, .offset = out_d.offset, .size = pairs_cur * R * 2 }, std.mem.sliceAsBytes(got_h[0 .. pairs_cur * R]));
                try launch(c, tc.kern, .{ tc.grid_x, max_act_u, 1 }, .{ tc.blk_x, 1, 1 }, mb_args);
                try arena.copyOut(device, std.mem.sliceAsBytes(got_h[0 .. pairs_cur * R]), .{ .va = out_d.va, .offset = out_d.offset, .size = pairs_cur * R * 2 });
                try report(out, tc.name, util.common.compareF16VsF64(got_h[0 .. pairs_cur * R], ref64[0 .. pairs_cur * R]), 2e-3);
            }
        } else if (m_cur == 6) {
            const m6_cases = [_]struct {
                kern: hal.KernelDesc,
                grid_x: u32,
                blk_x: u32,
                name: []const u8,
            }{
                .{ .kern = k_gemv_2rt_loop, .grid_x = (R / 16 + 1) / 2, .blk_x = 128, .name = "dsv41_trellismx_metal_gemv_2rt_loop_m6_k2k3k4" },
                .{ .kern = k_gemv_2rt_m4, .grid_x = (R / 16 + 1) / 2, .blk_x = 128, .name = "dsv41_trellismx_metal_gemv_2rt_m4_m6_k2k3k4" },
                .{ .kern = k_bm16, .grid_x = R / 64, .blk_x = 128, .name = "dsv41_trellismx_metal_nax_bm16_m6_k2k3k4" },
                .{ .kern = k_bm16_bk128, .grid_x = R / 64, .blk_x = 256, .name = "dsv41_trellismx_metal_nax_bm16_bk128_m6_k2k3k4" },
                .{ .kern = k_gemv_fast, .grid_x = R / 16, .blk_x = 256, .name = "dsv41_trellismx_metal_gemv_fast_m6_k2k3k4" },
            };
            for (m6_cases) |tc| {
                @memset(got_h[0 .. pairs_cur * R], 0x7E00);
                try arena.copyIn(device, .{ .va = out_d.va, .offset = out_d.offset, .size = pairs_cur * R * 2 }, std.mem.sliceAsBytes(got_h[0 .. pairs_cur * R]));
                try launch(c, tc.kern, .{ tc.grid_x, max_act_u, 1 }, .{ tc.blk_x, 1, 1 }, mb_args);
                try arena.copyOut(device, std.mem.sliceAsBytes(got_h[0 .. pairs_cur * R]), .{ .va = out_d.va, .offset = out_d.offset, .size = pairs_cur * R * 2 });
                try report(out, tc.name, util.common.compareF16VsF64(got_h[0 .. pairs_cur * R], ref64[0 .. pairs_cur * R]), 2e-3);
            }
        } else {
            @memset(got_h[0 .. pairs_cur * R], 0x7E00);
            try arena.copyIn(device, .{ .va = out_d.va, .offset = out_d.offset, .size = pairs_cur * R * 2 }, std.mem.sliceAsBytes(got_h[0 .. pairs_cur * R]));
            try launch(c, k_bm64, .{ R / 128, max_act_u, 1 }, .{ 256, 1, 1 }, mb_args);
            try arena.copyOut(device, std.mem.sliceAsBytes(got_h[0 .. pairs_cur * R]), .{ .va = out_d.va, .offset = out_d.offset, .size = pairs_cur * R * 2 });
            try report(out, "dsv41_trellismx_metal_nax_bm64_bn128_m64_k2k3k4", util.common.compareF16VsF64(got_h[0 .. pairs_cur * R], ref64[0 .. pairs_cur * R]), 2e-3);

            @memset(got_h[0 .. pairs_cur * R], 0x7E00);
            try arena.copyIn(device, .{ .va = out_d.va, .offset = out_d.offset, .size = pairs_cur * R * 2 }, std.mem.sliceAsBytes(got_h[0 .. pairs_cur * R]));
            try launch(c, k_bk128, .{ R / 64, max_act_u, 1 }, .{ 256, 1, 1 }, mb_args);
            try arena.copyOut(device, std.mem.sliceAsBytes(got_h[0 .. pairs_cur * R]), .{ .va = out_d.va, .offset = out_d.offset, .size = pairs_cur * R * 2 });
            try report(out, "dsv41_trellismx_metal_nax_bm64_bk128_m64_k2k3k4", util.common.compareF16VsF64(got_h[0 .. pairs_cur * R], ref64[0 .. pairs_cur * R]), 2e-3);

            const max_chunks_p = max_act_u + pairs_cur / 64;
            try launch(c, k_mk_chunks, .{ 1, 1, 1 }, .{ 256, 1, 1 }, abi.Hix2Ds41MoeBucketArgs{
                .eids_va = 0,
                .active_eids_va = chunks_d.va,
                .active_offs_va = act_offs_d.va,
                .sorted_pairs_va = 0,
                .pairs = max_act_u,
                .n_experts = max_chunks_p,
            });
            const chk_args = abi.Hix2Ds41TrellisMoeChunkedArgs{
                .x_i8_va = x_i8_d.va,
                .x_sc_va = x_sc_d.va,
                .descs_va = descs_d.va,
                .lut_e2m1_va = lut2_va,
                .lut_e4m3_va = lut8_va,
                .active_eids_va = act_eids_d.va,
                .active_offs_va = act_offs_d.va,
                .sorted_pairs_va = sorted_d.va,
                .chunks_va = chunks_d.va,
                .out_va = out_d.va,
                .max_chunks = max_chunks_p,
                .out_stride = R,
                .expert_mod = ne,
                .x_src_div = TK,
                .x_is_pid = 0,
                .use_slc = 0,
            };
            try arena.zeroSlice(allocator, device, out_d);
            try launch(c, k_bk128_chk, .{ (R + 63) / 64, max_chunks_p, 1 }, .{ 256, 1, 1 }, chk_args);
            try arena.copyOut(device, std.mem.sliceAsBytes(got_h[0 .. pairs_cur * R]), .{ .va = out_d.va, .offset = out_d.offset, .size = pairs_cur * R * 2 });
            try report(out, "dsv41_trellismx_metal_nax_bm64_bk128_chunked_m64", util.common.compareF16VsF64(got_h[0 .. pairs_cur * R], ref64[0 .. pairs_cur * R]), 2e-3);

            try arena.zeroSlice(allocator, device, out_d);
            try launch(c, k_u32_chk_t, .{ (R + 63) / 64, max_chunks_p, 1 }, .{ 256, 1, 1 }, chk_args);
            try arena.copyOut(device, std.mem.sliceAsBytes(got_h[0 .. pairs_cur * R]), .{ .va = out_d.va, .offset = out_d.offset, .size = pairs_cur * R * 2 });
            try report(out, "dsv41_trellismx_metal_nax_bm64_bk128_u32_chunked_m64", util.common.compareF16VsF64(got_h[0 .. pairs_cur * R], ref64[0 .. pairs_cur * R]), 2e-3);
        }
    }

    // Full-range [-127, 127] activations including cancellation blocks for 2rt_m4 (m=1, m=6).
    for ([_]u32{ 1, 6 }) |m_cur| {
        for (0..m_cur) |mi| {
            for (0..K) |kc| {
                const mod8 = kc % 8;
                const val: i8 = switch (mod8) {
                    0 => 127,
                    1 => -119,
                    2 => -119,
                    3 => 119,
                    4 => -127,
                    5 => 119,
                    6 => 119,
                    else => -118,
                };
                x_i8_h[mi * K + kc] = if (((mi + kc / 8) % 3) == 0) val else @intCast(@as(i32, @intCast(xs32(&xs) % 255)) - 127);
            }
        }
        try arena.copyIn(device, .{ .va = x_i8_d.va, .offset = x_i8_d.offset, .size = m_cur * K }, std.mem.sliceAsBytes(x_i8_h[0 .. m_cur * K]));
        const pairs_cur = m_cur * TK;
        const max_act_u = @min(pairs_cur, ne);
        try launch(c, c.k.moe_bucket, .{ 1, 1, 1 }, .{ 256, 1, 1 }, abi.Hix2Ds41MoeBucketArgs{
            .eids_va = rids_d.va,
            .active_eids_va = act_eids_d.va,
            .active_offs_va = act_offs_d.va,
            .sorted_pairs_va = sorted_d.va,
            .pairs = pairs_cur,
            .n_experts = ne,
        });
        for (0..pairs_cur) |pid| {
            const mi = pid / TK;
            const eid: usize = @intCast(rids_h[pid]);
            const xsc_f: f64 = x_sc_h[mi];
            const w_slice = w_refs[eid * R * K ..][0 .. R * K];
            for (0..R) |rn| {
                var acc: f64 = 0.0;
                for (0..K) |kc| {
                    acc += w_slice[rn * K + kc] * (@as(f64, @floatFromInt(x_i8_h[mi * K + kc])) * xsc_f);
                }
                ref64[pid * R + rn] = acc;
            }
        }
        const mb_args = abi.Hix2Ds41TrellisMoeBucketArgs{
            .x_i8_va = x_i8_d.va,
            .x_sc_va = x_sc_d.va,
            .descs_va = descs_d.va,
            .lut_e2m1_va = lut2_va,
            .lut_e4m3_va = lut8_va,
            .active_eids_va = act_eids_d.va,
            .active_offs_va = act_offs_d.va,
            .sorted_pairs_va = sorted_d.va,
            .out_va = out_d.va,
            .max_active_u = max_act_u,
            .out_stride = R,
            .expert_mod = ne,
            .x_src_div = TK,
            .x_is_pid = 0,
            .use_slc = 0,
        };
        @memset(got_h[0 .. pairs_cur * R], 0x7E00);
        try arena.copyIn(device, .{ .va = out_d.va, .offset = out_d.offset, .size = pairs_cur * R * 2 }, std.mem.sliceAsBytes(got_h[0 .. pairs_cur * R]));
        try launch(c, k_gemv_2rt_m4, .{ (R / 16 + 1) / 2, max_act_u, 1 }, .{ 128, 1, 1 }, mb_args);
        try arena.copyOut(device, std.mem.sliceAsBytes(got_h[0 .. pairs_cur * R]), .{ .va = out_d.va, .offset = out_d.offset, .size = pairs_cur * R * 2 });
        const label = if (m_cur == 1) "dsv41_trellismx_metal_gemv_2rt_m4_m1_full_i8" else "dsv41_trellismx_metal_gemv_2rt_m4_m6_full_i8";
        try report(out, label, util.common.compareF16VsF64(got_h[0 .. pairs_cur * R], ref64[0 .. pairs_cur * R]), 2e-3);
    }

    // 3. Coupled boundary kernels + output_accum + Metal AqlGraph single-encoder capture/replay
    {
        const bm_b: u32 = 1;
        const bh: u32 = 512;
        const bi: u32 = 256;
        const btk: u32 = 2;
        const bpairs: u32 = bm_b * btk;
        const bx_h = try allocator.alloc(u16, bm_b * bh);
        defer allocator.free(bx_h);
        const bsuh_h = try allocator.alloc(u16, bh);
        defer allocator.free(bsuh_h);
        const bdsvh_h = try allocator.alloc(u16, bh);
        defer allocator.free(bdsvh_h);
        const bgate_h = try allocator.alloc(u16, bpairs * bi);
        defer allocator.free(bgate_h);
        const bup_h = try allocator.alloc(u16, bpairs * bi);
        defer allocator.free(bup_h);
        const bsvh_h = try allocator.alloc(u16, ne * 2 * bi);
        defer allocator.free(bsvh_h);
        const bdsuh_h = try allocator.alloc(u16, ne * bi);
        defer allocator.free(bdsuh_h);
        const brouted_h = try allocator.alloc(u16, bpairs * bh);
        defer allocator.free(brouted_h);
        const bshared_h = try allocator.alloc(u16, bm_b * bh);
        defer allocator.free(bshared_h);
        const bwts_h = [2]f32{ 0.65, 0.35 };

        util.common.fillDetF16(bx_h, 0x1111_2222, 0.05);
        util.common.fillDetF16(bgate_h, 0x3333_4444, 0.25);
        util.common.fillDetF16(bup_h, 0x5555_6666, 0.25);
        util.common.fillDetF16(brouted_h, 0x7777_8888, 0.04);
        util.common.fillDetF16(bshared_h, 0x9999_AAAA, 0.04);
        for (bsuh_h, 0..) |*v, i| v.* = util.common.f32ToF16Bits(if ((i & 1) == 0) 1.0 else -1.0);
        for (bdsvh_h, 0..) |*v, i| v.* = util.common.f32ToF16Bits(if ((i % 3) == 0) -0.75 else 1.25);
        for (bsvh_h, 0..) |*v, i| {
            const e_idx = i / (2 * bi);
            const sign: f32 = if (e_idx == 0) 1.0 else -1.0;
            v.* = util.common.f32ToF16Bits(sign * (if ((i & 2) == 0) @as(f32, 1.0) else -0.5));
        }
        for (bdsuh_h, 0..) |*v, i| {
            const e_idx = i / bi;
            const sign: f32 = if (e_idx == 0) 1.0 else -1.0;
            v.* = util.common.f32ToF16Bits(sign * (if ((i & 1) == 0) @as(f32, 0.5) else -1.0));
        }

        const bx_d = try arena.allocUpload(device, std.mem.sliceAsBytes(bx_h), 256);
        const bsuh_d = try arena.allocUpload(device, std.mem.sliceAsBytes(bsuh_h), 256);
        const bdsvh_d = try arena.allocUpload(device, std.mem.sliceAsBytes(bdsvh_h), 256);
        const bgate_d = try arena.allocUpload(device, std.mem.sliceAsBytes(bgate_h), 256);
        const bup_d = try arena.allocUpload(device, std.mem.sliceAsBytes(bup_h), 256);
        const bsvh_d = try arena.allocUpload(device, std.mem.sliceAsBytes(bsvh_h), 256);
        const bdsuh_d = try arena.allocUpload(device, std.mem.sliceAsBytes(bdsuh_h), 256);
        const brouted_d = try arena.allocUpload(device, std.mem.sliceAsBytes(brouted_h), 256);
        const bshared_d = try arena.allocUpload(device, std.mem.sliceAsBytes(bshared_h), 256);
        const bwts_d = try arena.allocUpload(device, std.mem.sliceAsBytes(&bwts_h), 256);
        const bout_i8_d = try arena.alloc(bpairs * bh, 256);
        const bout_sc_d = try arena.alloc(bpairs * 4, 256);
        const bdelta_eager_d = try arena.alloc(bm_b * bh * 2, 256);
        const bdelta_graph_d = try arena.alloc(bm_b * bh * 2, 256);

        // Input boundary vs CPU f64
        try launch(c, k_in_b, .{ bm_b, 1, 1 }, .{ 256, 1, 1 }, abi.Hix2Ds41TrellisInputArgs{
            .x_va = bx_d.va,
            .suh_va = bsuh_d.va,
            .out_i8_va = bout_i8_d.va,
            .out_sc_va = bout_sc_d.va,
            .m_tokens = bm_b,
            .hidden = bh,
        });
        const got_in_i8 = try allocator.alloc(i8, bh);
        defer allocator.free(got_in_i8);
        var got_in_sc: [1]f32 = undefined;
        try arena.copyOut(device, std.mem.sliceAsBytes(got_in_i8), .{ .va = bout_i8_d.va, .offset = bout_i8_d.offset, .size = bh });
        try arena.copyOut(device, std.mem.sliceAsBytes(&got_in_sc), .{ .va = bout_sc_d.va, .offset = bout_sc_d.offset, .size = 4 });
        const ref_in_f64 = try allocator.alloc(f64, bh);
        defer allocator.free(ref_in_f64);
        for (0..bh) |i| ref_in_f64[i] = util.common.f16BitsToF64(bx_h[i]);
        fwhtInplaceF64(ref_in_f64);
        for (0..bh) |i| ref_in_f64[i] *= util.common.f16BitsToF64(bsuh_h[i]);
        for (0..(bh / 128)) |sub_b| fwhtInplaceF64(ref_in_f64[sub_b * 128 ..][0..128]);
        var max_in_deq_diff: f64 = 0.0;
        var sum_sq_err: f64 = 0.0;
        var sum_sq_ref: f64 = 0.0;
        for (0..bh) |i| {
            const deq = @as(f64, @floatFromInt(got_in_i8[i])) * @as(f64, got_in_sc[0]);
            const err_v = deq - ref_in_f64[i];
            max_in_deq_diff = @max(max_in_deq_diff, @abs(err_v));
            sum_sq_err += err_v * err_v;
            sum_sq_ref += ref_in_f64[i] * ref_in_f64[i];
        }
        const in_rel_l2 = @sqrt(sum_sq_err / @max(sum_sq_ref, 1e-12));
        if (max_in_deq_diff > 0.6 * @as(f64, got_in_sc[0]) + 1e-3 or in_rel_l2 > 2e-2) {
            try out.print("FAIL input_boundary max_in_deq_diff={e} rel_l2={e} sc={e}\n", .{ max_in_deq_diff, in_rel_l2, got_in_sc[0] });
            return error.VerificationFailed;
        }

        // Inter boundary + output_accum eager vs Metal AqlGraph single-encoder replay
        try launch(c, k_inter_b, .{ bpairs, 1, 1 }, .{ 256, 1, 1 }, abi.Hix2Ds41TrellisInterArgs{
            .gate_va = bgate_d.va,
            .up_va = bup_d.va,
            .svh_interleaved_va = bsvh_d.va,
            .down_suh_va = bdsuh_d.va,
            .pre_signs_va = 0,
            .post_signs_va = 0,
            .router_ids_va = 0,
            .out_i8_va = bout_i8_d.va,
            .out_sc_va = bout_sc_d.va,
            .pairs = bpairs,
            .inter = bi,
            .n_experts = ne,
            .silu_limit = 7.0,
        });
        const inter_eid0_pair1 = try allocator.alloc(i8, bi);
        defer allocator.free(inter_eid0_pair1);
        try arena.copyOut(device, std.mem.sliceAsBytes(inter_eid0_pair1), .{ .va = bout_i8_d.va, .offset = bout_i8_d.offset + bi, .size = bi });

        try launch(c, k_inter_b, .{ bpairs, 1, 1 }, .{ 256, 1, 1 }, abi.Hix2Ds41TrellisInterArgs{
            .gate_va = bgate_d.va,
            .up_va = bup_d.va,
            .svh_interleaved_va = bsvh_d.va,
            .down_suh_va = bdsuh_d.va,
            .pre_signs_va = 0,
            .post_signs_va = 0,
            .router_ids_va = rids_d.va,
            .out_i8_va = bout_i8_d.va,
            .out_sc_va = bout_sc_d.va,
            .pairs = bpairs,
            .inter = bi,
            .n_experts = ne,
            .silu_limit = 7.0,
        });
        const inter_routed_pair1 = try allocator.alloc(i8, bi);
        defer allocator.free(inter_routed_pair1);
        try arena.copyOut(device, std.mem.sliceAsBytes(inter_routed_pair1), .{ .va = bout_i8_d.va, .offset = bout_i8_d.offset + bi, .size = bi });
        if (std.mem.eql(i8, inter_eid0_pair1, inter_routed_pair1)) return error.VerificationFailed;
        const eager_inter_i8 = try allocator.alloc(i8, bpairs * bi);
        defer allocator.free(eager_inter_i8);
        const eager_inter_sc = try allocator.alloc(f32, bpairs);
        defer allocator.free(eager_inter_sc);
        try arena.copyOut(device, std.mem.sliceAsBytes(eager_inter_i8), .{ .va = bout_i8_d.va, .offset = bout_i8_d.offset, .size = bpairs * bi });
        try arena.copyOut(device, std.mem.sliceAsBytes(eager_inter_sc), .{ .va = bout_sc_d.va, .offset = bout_sc_d.offset, .size = bpairs * 4 });
        try launch(c, k_in_b, .{ bm_b, 1, 1 }, .{ 256, 1, 1 }, abi.Hix2Ds41TrellisInputArgs{
            .x_va = bx_d.va,
            .suh_va = bsuh_d.va,
            .out_i8_va = bout_i8_d.va,
            .out_sc_va = bout_sc_d.va,
            .m_tokens = bm_b,
            .hidden = bh,
        });
        try launch(c, c.k.moe_bucket, .{ 1, 1, 1 }, .{ 256, 1, 1 }, abi.Hix2Ds41MoeBucketArgs{
            .eids_va = rids_d.va,
            .active_eids_va = act_eids_d.va,
            .active_offs_va = act_offs_d.va,
            .sorted_pairs_va = sorted_d.va,
            .pairs = btk,
            .n_experts = ne,
        });
        try launch(c, k_gemv, .{ R / 16, @min(btk, ne), 1 }, .{ 128, 1, 1 }, abi.Hix2Ds41TrellisMoeBucketArgs{
            .x_i8_va = bout_i8_d.va,
            .x_sc_va = bout_sc_d.va,
            .descs_va = descs_d.va,
            .lut_e2m1_va = lut2_va,
            .lut_e4m3_va = lut8_va,
            .active_eids_va = act_eids_d.va,
            .active_offs_va = act_offs_d.va,
            .sorted_pairs_va = sorted_d.va,
            .out_va = out_d.va,
            .max_active_u = @min(btk, ne),
            .out_stride = R,
            .expert_mod = ne,
            .x_src_div = btk,
            .x_is_pid = 0,
            .use_slc = 0,
        });
        const eager_gemv_out = try allocator.alloc(u16, btk * R);
        defer allocator.free(eager_gemv_out);
        try arena.copyOut(device, std.mem.sliceAsBytes(eager_gemv_out), .{ .va = out_d.va, .offset = out_d.offset, .size = btk * R * 2 });
        try launch(c, k_out_acc, .{ bm_b, bh / 512, 1 }, .{ 256, 1, 1 }, abi.Hix2Ds41TrellisOutputArgs{
            .routed_va = brouted_d.va,
            .shared_va = bshared_d.va,
            .weights_va = bwts_d.va,
            .down_svh_va = bdsvh_d.va,
            .out_va = bdelta_eager_d.va,
            .m_tokens = bm_b,
            .hidden = bh,
            .top_k = btk,
            .has_shared = 1,
        });

        var graph = try aql_graph.AqlGraph.init(allocator, device, 0, 64 * 1024);
        defer graph.deinit();
        try device.beginGraphCapture(c.q, &graph);
        try device.submitKernelEx(c.q, k_in_b, .{ bm_b, 1, 1 }, .{ 256, 1, 1 }, 0, std.mem.asBytes(&abi.Hix2Ds41TrellisInputArgs{
            .x_va = bx_d.va,
            .suh_va = bsuh_d.va,
            .out_i8_va = bout_i8_d.va,
            .out_sc_va = bout_sc_d.va,
            .m_tokens = bm_b,
            .hidden = bh,
        }), null, .{});
        try device.submitKernelEx(c.q, c.k.moe_bucket, .{ 1, 1, 1 }, .{ 256, 1, 1 }, 0, std.mem.asBytes(&abi.Hix2Ds41MoeBucketArgs{
            .eids_va = rids_d.va,
            .active_eids_va = act_eids_d.va,
            .active_offs_va = act_offs_d.va,
            .sorted_pairs_va = sorted_d.va,
            .pairs = btk,
            .n_experts = ne,
        }), null, .{});
        try device.submitKernelEx(c.q, k_gemv, .{ R / 16, @min(btk, ne), 1 }, .{ 128, 1, 1 }, 0, std.mem.asBytes(&abi.Hix2Ds41TrellisMoeBucketArgs{
            .x_i8_va = bout_i8_d.va,
            .x_sc_va = bout_sc_d.va,
            .descs_va = descs_d.va,
            .lut_e2m1_va = lut2_va,
            .lut_e4m3_va = lut8_va,
            .active_eids_va = act_eids_d.va,
            .active_offs_va = act_offs_d.va,
            .sorted_pairs_va = sorted_d.va,
            .out_va = out_d.va,
            .max_active_u = @min(btk, ne),
            .out_stride = R,
            .expert_mod = ne,
            .x_src_div = btk,
            .x_is_pid = 0,
            .use_slc = 0,
        }), null, .{});
        try device.submitKernelEx(c.q, k_inter_b, .{ bpairs, 1, 1 }, .{ 256, 1, 1 }, 0, std.mem.asBytes(&abi.Hix2Ds41TrellisInterArgs{
            .gate_va = bgate_d.va,
            .up_va = bup_d.va,
            .svh_interleaved_va = bsvh_d.va,
            .down_suh_va = bdsuh_d.va,
            .pre_signs_va = 0,
            .post_signs_va = 0,
            .router_ids_va = rids_d.va,
            .out_i8_va = bout_i8_d.va,
            .out_sc_va = bout_sc_d.va,
            .pairs = bpairs,
            .inter = bi,
            .n_experts = ne,
            .silu_limit = 7.0,
        }), null, .{});
        try device.submitKernelEx(c.q, k_out_acc, .{ bm_b, bh / 512, 1 }, .{ 256, 1, 1 }, 0, std.mem.asBytes(&abi.Hix2Ds41TrellisOutputArgs{
            .routed_va = brouted_d.va,
            .shared_va = bshared_d.va,
            .weights_va = bwts_d.va,
            .down_svh_va = bdsvh_d.va,
            .out_va = bdelta_graph_d.va,
            .m_tokens = bm_b,
            .hidden = bh,
            .top_k = btk,
            .has_shared = 1,
        }), null, .{});
        try device.endGraphCapture(c.q);
        try arena.zeroSlice(allocator, device, out_d);
        try arena.zeroSlice(allocator, device, bout_i8_d);
        try arena.zeroSlice(allocator, device, bout_sc_d);
        try arena.zeroSlice(allocator, device, bdelta_graph_d);
        try device.replayGraph(c.q, &graph, c.sig);
        try device.waitSignal(c.q, c.sig, 5_000_000_000);

        const graph_inter_i8 = try allocator.alloc(i8, bpairs * bi);
        defer allocator.free(graph_inter_i8);
        const graph_inter_sc = try allocator.alloc(f32, bpairs);
        defer allocator.free(graph_inter_sc);
        const graph_gemv_out = try allocator.alloc(u16, btk * R);
        defer allocator.free(graph_gemv_out);
        const eager_out = try allocator.alloc(u16, bm_b * bh);
        defer allocator.free(eager_out);
        const graph_out = try allocator.alloc(u16, bm_b * bh);
        defer allocator.free(graph_out);
        try arena.copyOut(device, std.mem.sliceAsBytes(graph_inter_i8), .{ .va = bout_i8_d.va, .offset = bout_i8_d.offset, .size = bpairs * bi });
        try arena.copyOut(device, std.mem.sliceAsBytes(graph_inter_sc), .{ .va = bout_sc_d.va, .offset = bout_sc_d.offset, .size = bpairs * 4 });
        try arena.copyOut(device, std.mem.sliceAsBytes(graph_gemv_out), .{ .va = out_d.va, .offset = out_d.offset, .size = btk * R * 2 });
        try arena.copyOut(device, std.mem.sliceAsBytes(eager_out), bdelta_eager_d);
        try arena.copyOut(device, std.mem.sliceAsBytes(graph_out), bdelta_graph_d);
        if (!std.mem.eql(i8, eager_inter_i8, graph_inter_i8)) return error.VerificationFailed;
        if (!std.mem.eql(f32, eager_inter_sc, graph_inter_sc)) return error.VerificationFailed;
        if (!std.mem.eql(u16, eager_gemv_out, graph_gemv_out)) return error.VerificationFailed;
        if (!std.mem.eql(u16, eager_out, graph_out)) return error.VerificationFailed;
        try out.print("  [PASS] dsv41_trellismx_metal boundary + output_accum + AqlGraph replay bit-exact (in_diff={e})\n", .{max_in_deq_diff});
    }
}

pub fn runTestDeepSeek41TrellisMx(
    allocator: std.mem.Allocator,
    io: std.Io,
    device: hal.DeviceHAL,
    q: hal.QueueHandle,
    sig: *hal.Signal,
    hsaco_dir: []const u8,
    mem_kind: hal.MemKind,
    out: anytype,
) !void {
    const is_metal = (device.gfxTarget(0) == hal.METAL_GFX_TARGET);
    var arena = try arena_mod.VramArena.init(device, 0, 128 * 1024 * 1024, mem_kind);
    defer arena.deinit(device);
    const k_dummy: MetalKernels = undefined;
    const c = Ctx{ .allocator = allocator, .io = io, .device = device, .q = q, .sig = sig, .k = &k_dummy, .arena = &arena };
    if (is_metal) {
        const k = try MetalKernels.loadEx(allocator, io, device, hsaco_dir, true);
        var cm = c;
        cm.k = &k;
        try testTrellisMxMetalParity(cm, hsaco_dir, out);
    } else {
        try testTrellisMxRdnaParity(c, hsaco_dir, out);
    }
    try out.print("[PASS] deepseek41-trellismx ({s}) parity tests passed\n", .{if (is_metal) "Metal" else "RDNA"});
}

fn testTrellisMxRdnaParity(c: Ctx, hsaco_dir: []const u8, out: anytype) !void {
    const allocator = c.allocator;
    const device = c.device;
    const tm_mod = try device.loadHsacoFile(allocator, c.io, 0, hsaco_dir, "dsv41_trellismx.hsaco");
    const qmoe_mod = try device.loadHsacoFile(allocator, c.io, 0, hsaco_dir, "qwen4_moe.hsaco");
    const mla_mod = try device.loadHsacoFile(allocator, c.io, 0, hsaco_dir, "dsv41_sparse_mla.hsaco");

    const k_in_b = try device.getKernel(tm_mod, "hix2_ds41_trellismx_input_boundary_i8");
    const k_inter_b = try device.getKernel(tm_mod, "hix2_ds41_trellismx_inter_boundary_i8");
    const k_out_acc = try device.getKernel(tm_mod, "hix2_ds41_trellismx_output_accum");
    const k_dec_csf = try device.getKernel(tm_mod, "hix2_ds41_trellismx_decode_i8_csf");
    const k_gemv = try device.getKernel(tm_mod, "hix2_ds41_trellismx_gemv_grouped");
    const k_gemv_i8 = try device.getKernel(tm_mod, "hix2_ds41_trellismx_gemv_grouped_i8");
    const k_gemv_k4 = try device.getKernel(tm_mod, "hix2_ds41_trellismx_gemv_grouped_k4");
    const k_moe_gemm = try device.getKernel(tm_mod, "hix2_ds41_trellismx_moe_gemm");
    const k_moe_gemm_i8 = try device.getKernel(tm_mod, "hix2_ds41_trellismx_moe_gemm_i8");
    const k_moe_gemm_k4 = try device.getKernel(tm_mod, "hix2_ds41_trellismx_moe_gemm_k4");
    const k_quant = try device.getKernel(tm_mod, "hix2_ds41_quant_i8_row");
    const k_i8_blk_gemv = try device.getKernel(tm_mod, "hix2_ds41_i8_blk64_gemv");
    const k_rmsnorm_quant = try device.getKernel(tm_mod, "hix2_ds41_rmsnorm_quant_i8_row");
    const k_swiglu_quant = try device.getKernel(tm_mod, "hix2_ds41_clamped_swiglu_quant_i8_row");
    const k_group_small_m = try device.getKernel(qmoe_mod, "hix2_qwen4_moe_group_small_m");
    const k_sort_tiles = try device.getKernel(qmoe_mod, "hix2_qwen4_moe_sort_tiles_1cta");
    const k_kv_quant_i8 = try device.getKernel(mla_mod, "hix2_ds41_kv_quant_i8_g32");

    const arena = c.arena;
    const saved_arena = arena.mark();
    defer arena.reset(saved_arena);

    const luts = trellismx_mod.buildTrellisMxLuts();
    const lut2_va = (try arena.allocUpload(device, luts.e2m1CombinedBytes(), 256)).va;
    const lut8_va = (try arena.allocUpload(device, &luts.e4m3_u8, 256)).va;

    // 1. quant_i8_row parity vs CPU
    {
        const n_rows: u32 = 8;
        const k_cols: u32 = 256;
        const x_h = try allocator.alloc(u16, n_rows * k_cols);
        defer allocator.free(x_h);
        util.common.fillDetF16(x_h, 0x1357_2468, 0.25);
        const x_d = try arena.allocUpload(device, std.mem.sliceAsBytes(x_h), 256);
        const out_i8_d = try arena.alloc(n_rows * k_cols, 256);
        const out_sc_d = try arena.alloc(n_rows * 4, 256);
        try launch(c, k_quant, .{ n_rows, 1, 1 }, .{ 256, 1, 1 }, abi.Hix2Ds41QuantI8RowArgs{
            .x_va = x_d.va,
            .out_i8_va = out_i8_d.va,
            .out_sc_va = out_sc_d.va,
            .n_rows = n_rows,
            .k_cols = k_cols,
            .x_stride = 0,
            .pad0 = 0,
        });
        const got_i8 = try allocator.alloc(i8, n_rows * k_cols);
        defer allocator.free(got_i8);
        const got_sc = try allocator.alloc(f32, n_rows);
        defer allocator.free(got_sc);
        try arena.copyOut(device, std.mem.sliceAsBytes(got_i8), out_i8_d);
        try arena.copyOut(device, std.mem.sliceAsBytes(got_sc), out_sc_d);
        var max_q_diff: u32 = 0;
        for (0..n_rows) |r| {
            var amax: f32 = 0.0;
            for (0..k_cols) |ki| amax = @max(amax, @abs(@as(f32, @floatCast(@as(f16, @bitCast(x_h[r * k_cols + ki]))))));
            const sc: f32 = if (amax > 0.0) amax / 127.0 else 1.0;
            if (@abs(got_sc[r] - sc) > 1e-6) return error.VerificationFailed;
            for (0..k_cols) |ki| {
                const vf: f32 = @floatCast(@as(f16, @bitCast(x_h[r * k_cols + ki])));
                const q_ref: i32 = @intFromFloat(@max(@as(f32, -127.0), @min(@as(f32, 127.0), @round(vf * (127.0 / amax)))));
                max_q_diff = @max(max_q_diff, @abs(@as(i32, got_i8[r * k_cols + ki]) - q_ref));
            }
        }
        if (max_q_diff > 1) return error.VerificationFailed;
        try out.print("  [PASS] dsv41_trellismx_rdna_quant_i8_row max_q_diff={d}\n", .{max_q_diff});

        // 1b. Padded dst_stride (pad0=320 for K=288, e.g. TP=8 shared_w2)
        const pk: u32 = 288;
        const pstr: u32 = 320;
        const px_h = try allocator.alloc(u16, n_rows * pk);
        defer allocator.free(px_h);
        util.common.fillDetF16(px_h, 0x2468_1357, 0.25);
        const px_d = try arena.allocUpload(device, std.mem.sliceAsBytes(px_h), 256);
        const pout_d = try arena.alloc(n_rows * pstr, 256);
        const psc_d = try arena.alloc(n_rows * 4, 256);
        const sent = try allocator.alloc(u8, n_rows * pstr);
        defer allocator.free(sent);
        @memset(sent, 0x7F);
        try arena.copyIn(device, pout_d, sent);
        try launch(c, k_quant, .{ n_rows, 1, 1 }, .{ 256, 1, 1 }, abi.Hix2Ds41QuantI8RowArgs{
            .x_va = px_d.va,
            .out_i8_va = pout_d.va,
            .out_sc_va = psc_d.va,
            .n_rows = n_rows,
            .k_cols = pk,
            .x_stride = 0,
            .pad0 = pstr,
        });
        const got_pi8 = try allocator.alloc(i8, n_rows * pstr);
        defer allocator.free(got_pi8);
        const got_psc = try allocator.alloc(f32, n_rows);
        defer allocator.free(got_psc);
        try arena.copyOut(device, std.mem.sliceAsBytes(got_pi8), pout_d);
        try arena.copyOut(device, std.mem.sliceAsBytes(got_psc), psc_d);
        for (0..n_rows) |r| {
            var amax: f32 = 0.0;
            for (0..pk) |ki| amax = @max(amax, @abs(@as(f32, @floatCast(@as(f16, @bitCast(px_h[r * pk + ki]))))));
            const sc: f32 = if (amax > 0.0) amax / 127.0 else 1.0;
            if (!std.math.isFinite(got_psc[r]) or @abs(got_psc[r] - sc) > 1e-6) return error.VerificationFailed;
            for (0..pk) |ki| {
                const vf: f32 = @floatCast(@as(f16, @bitCast(px_h[r * pk + ki])));
                const q_ref: i32 = @intFromFloat(@max(@as(f32, -127.0), @min(@as(f32, 127.0), @round(vf * (127.0 / amax)))));
                if (@abs(@as(i32, got_pi8[r * pstr + ki]) - q_ref) > 1) return error.VerificationFailed;
            }
            for (pk..pstr) |ki| {
                if (got_pi8[r * pstr + ki] != 0) return error.VerificationFailed;
            }
        }
        try out.print("  [PASS] dsv41_trellismx_rdna_quant_i8_row_padded 288->320\n", .{});

        // 1c. Fused rmsnorm_quant_i8_row (in_is_f32=0,1,2; w_is_bf16=0,1; out_f16_va=0/nonzero)
        const rn_m: u32 = 4;
        const rn_h: u32 = 1536;
        const rn_eps: f32 = 1e-6;
        const rn_x16 = try allocator.alloc(u16, rn_m * rn_h);
        defer allocator.free(rn_x16);
        const rn_x32 = try allocator.alloc(f32, rn_m * 4 * rn_h);
        defer allocator.free(rn_x32);
        const rn_gates = try allocator.alloc(f32, rn_m * 24);
        defer allocator.free(rn_gates);
        const rn_w16 = try allocator.alloc(u16, rn_h);
        defer allocator.free(rn_w16);
        const rn_wbf = try allocator.alloc(u16, rn_h);
        defer allocator.free(rn_wbf);
        util.common.fillDetF16(rn_x16, 0x3141_5926, 0.3);
        util.common.fillDetF16(rn_w16, 0x2718_2818, 0.5);
        for (rn_x32, 0..) |*v, i| v.* = @sin(@as(f32, @floatFromInt(i % 97)) * 0.13) * 0.4;
        for (rn_gates, 0..) |*v, i| v.* = if ((i % 24) < 4) 0.15 + 0.1 * @as(f32, @floatFromInt(i % 4)) else 0.0;
        for (rn_wbf, rn_w16) |*dst, src| {
            const fv: f32 = @floatCast(@as(f16, @bitCast(src)));
            dst.* = @truncate(@as(u32, @bitCast(fv)) >> 16);
        }
        const rn_x16_d = try arena.allocUpload(device, std.mem.sliceAsBytes(rn_x16), 256);
        const rn_x32_d = try arena.allocUpload(device, std.mem.sliceAsBytes(rn_x32), 256);
        const rn_gates_d = try arena.allocUpload(device, std.mem.sliceAsBytes(rn_gates), 256);
        const rn_w16_d = try arena.allocUpload(device, std.mem.sliceAsBytes(rn_w16), 256);
        const rn_wbf_d = try arena.allocUpload(device, std.mem.sliceAsBytes(rn_wbf), 256);
        const rn_o16_d = try arena.alloc(rn_m * rn_h * 2, 256);
        const rn_oi8_d = try arena.alloc(rn_m * rn_h, 256);
        const rn_osc_d = try arena.alloc(rn_m * 4, 256);
        const got_o16 = try allocator.alloc(u16, rn_m * rn_h);
        defer allocator.free(got_o16);
        const got_rn_i8 = try allocator.alloc(i8, rn_m * rn_h);
        defer allocator.free(got_rn_i8);
        const got_rn_sc = try allocator.alloc(f32, rn_m);
        defer allocator.free(got_rn_sc);
        const ref_row = try allocator.alloc(f32, rn_h);
        defer allocator.free(ref_row);
        const ref_h16 = try allocator.alloc(u16, rn_h);
        defer allocator.free(ref_h16);

        for ([_]u32{ 0, 1, 2 }) |in_mode| {
            for ([_]u32{ 0, 1 }) |w_bf16| {
                const want_o16 = (w_bf16 == 0);
                try launch(c, k_rmsnorm_quant, .{ rn_m, 1, 1 }, .{ 256, 1, 1 }, abi.Hix2Ds41RmsNormFwhtArgs{
                    .x_va = if (in_mode == 0) rn_x16_d.va else rn_x32_d.va,
                    .w_va = if (w_bf16 == 0) rn_w16_d.va else rn_wbf_d.va,
                    .out_f16_va = if (want_o16) rn_o16_d.va else 0,
                    .out_i8_va = rn_oi8_d.va,
                    .out_sc_va = rn_osc_d.va,
                    .prev_gates_va = if (in_mode == 2) rn_gates_d.va else 0,
                    .m_tokens = rn_m,
                    .hidden = rn_h,
                    .in_stride = if (in_mode == 2) 4 * rn_h else rn_h,
                    .w_is_bf16 = w_bf16,
                    .in_is_f32 = in_mode,
                    .rot_in = 0,
                    .col_off = 0,
                    .seed = 0,
                    .eps = rn_eps,
                    .has_prev = if (in_mode == 2) 1 else 0,
                });
                if (want_o16) try arena.copyOut(device, std.mem.sliceAsBytes(got_o16), rn_o16_d);
                try arena.copyOut(device, std.mem.sliceAsBytes(got_rn_i8), rn_oi8_d);
                try arena.copyOut(device, std.mem.sliceAsBytes(got_rn_sc), rn_osc_d);
                for (0..rn_m) |mr| {
                    var sq: f64 = 0.0;
                    for (0..rn_h) |ci| {
                        const xv: f32 = switch (in_mode) {
                            0 => @floatCast(@as(f16, @bitCast(rn_x16[mr * rn_h + ci]))),
                            1 => rn_x32[mr * rn_h + ci],
                            else => blk: {
                                var s: f32 = 0.0;
                                for (0..4) |st| s += rn_gates[mr * 24 + st] * rn_x32[(mr * 4 + st) * rn_h + ci];
                                break :blk s;
                            },
                        };
                        ref_row[ci] = xv;
                        sq += @as(f64, xv) * @as(f64, xv);
                    }
                    const rms_inv: f32 = @floatCast(1.0 / @sqrt(sq / @as(f64, @floatFromInt(rn_h)) + rn_eps));
                    var amax: f32 = 0.0;
                    for (0..rn_h) |ci| {
                        const wv: f32 = if (w_bf16 == 0)
                            @floatCast(@as(f16, @bitCast(rn_w16[ci])))
                        else
                            @bitCast(@as(u32, rn_wbf[ci]) << 16);
                        const hbits = util.common.f32ToF16Bits(ref_row[ci] * rms_inv * wv);
                        ref_h16[ci] = hbits;
                        if (want_o16) {
                            const gf = @as(f32, @floatCast(@as(f16, @bitCast(got_o16[mr * rn_h + ci]))));
                            const rf = @as(f32, @floatCast(@as(f16, @bitCast(hbits))));
                            const tol = @max(@as(f32, 2e-3), @abs(rf) * 1.5e-3);
                            if (!std.math.isFinite(gf) or @abs(gf - rf) > tol) return error.VerificationFailed;
                        }
                        amax = @max(amax, @abs(@as(f32, @floatCast(@as(f16, @bitCast(hbits))))));
                    }
                    const sc_ref: f32 = if (amax > 0.0) amax / 127.0 else 1.0;
                    if (!std.math.isFinite(got_rn_sc[mr]) or @abs(got_rn_sc[mr] - sc_ref) > 1e-5) return error.VerificationFailed;
                    const inv_sc: f32 = if (amax > 0.0) 127.0 / amax else 0.0;
                    for (0..rn_h) |ci| {
                        const vf: f32 = @floatCast(@as(f16, @bitCast(ref_h16[ci])));
                        const q_ref: i32 = @intFromFloat(@max(@as(f32, -127.0), @min(@as(f32, 127.0), @round(vf * inv_sc))));
                        if (@abs(@as(i32, got_rn_i8[mr * rn_h + ci]) - q_ref) > 1) return error.VerificationFailed;
                    }
                }
            }
        }
        try out.print("  [PASS] dsv41_trellismx_rdna_rmsnorm_quant_i8_row (in=0,1,2 w=f16,bf16 o16=0/on)\n", .{});

        // 1c-large. Large-M (m=864, h=5120, in=2: 67.5 MiB > 64 MiB L3/2, all 5 rx[5] slots active)
        {
            const mk = arena.mark();
            defer arena.reset(mk);
            const lm: u32 = 864;
            const lh: u32 = 5120;
            const l_x32 = try allocator.alloc(f32, lm * 4 * lh);
            defer allocator.free(l_x32);
            const l_gates = try allocator.alloc(f32, lm * 24);
            defer allocator.free(l_gates);
            const l_w16 = try allocator.alloc(u16, lh);
            defer allocator.free(l_w16);
            for (l_x32, 0..) |*v, i| v.* = @sin(@as(f32, @floatFromInt(i % 101)) * 0.11) * 0.35;
            for (l_gates, 0..) |*v, i| v.* = if ((i % 24) < 4) 0.1 + 0.12 * @as(f32, @floatFromInt(i % 4)) else 0.0;
            util.common.fillDetF16(l_w16, 0x1357_9BDF, 0.5);
            const l_x32_d = try arena.allocUpload(device, std.mem.sliceAsBytes(l_x32), 256);
            const l_gates_d = try arena.allocUpload(device, std.mem.sliceAsBytes(l_gates), 256);
            const l_w16_d = try arena.allocUpload(device, std.mem.sliceAsBytes(l_w16), 256);
            const l_o16_d = try arena.alloc(lm * lh * 2, 256);
            const l_oi8_d = try arena.alloc(lm * lh, 256);
            const l_osc_d = try arena.alloc(lm * 4, 256);
            try launch(c, k_rmsnorm_quant, .{ lm, 1, 1 }, .{ 256, 1, 1 }, abi.Hix2Ds41RmsNormFwhtArgs{
                .x_va = l_x32_d.va,
                .w_va = l_w16_d.va,
                .out_f16_va = l_o16_d.va,
                .out_i8_va = l_oi8_d.va,
                .out_sc_va = l_osc_d.va,
                .prev_gates_va = l_gates_d.va,
                .m_tokens = lm,
                .hidden = lh,
                .in_stride = 4 * lh,
                .w_is_bf16 = 0,
                .in_is_f32 = 2,
                .rot_in = 0,
                .col_off = 0,
                .seed = 0,
                .eps = rn_eps,
                .has_prev = 1,
            });
            const l_got_o16 = try allocator.alloc(u16, lh);
            defer allocator.free(l_got_o16);
            const l_got_i8 = try allocator.alloc(i8, lh);
            defer allocator.free(l_got_i8);
            const l_got_sc = try allocator.alloc(f32, lm);
            defer allocator.free(l_got_sc);
            const l_ref_row = try allocator.alloc(f32, lh);
            defer allocator.free(l_ref_row);
            const l_ref_h16 = try allocator.alloc(u16, lh);
            defer allocator.free(l_ref_h16);
            try arena.copyOut(device, std.mem.sliceAsBytes(l_got_sc), l_osc_d);
            for ([_]usize{ 0, 255, 511, 863 }) |mr| {
                try arena.copyOut(device, std.mem.sliceAsBytes(l_got_o16), .{ .va = l_o16_d.va + mr * lh * 2, .offset = l_o16_d.offset + mr * lh * 2, .size = lh * 2 });
                try arena.copyOut(device, std.mem.sliceAsBytes(l_got_i8), .{ .va = l_oi8_d.va + mr * lh, .offset = l_oi8_d.offset + mr * lh, .size = lh });
                var sq: f64 = 0.0;
                for (0..lh) |ci| {
                    var s: f32 = 0.0;
                    for (0..4) |st| s += l_gates[mr * 24 + st] * l_x32[(mr * 4 + st) * lh + ci];
                    l_ref_row[ci] = s;
                    sq += @as(f64, s) * @as(f64, s);
                }
                const rms_inv: f32 = @floatCast(1.0 / @sqrt(sq / @as(f64, @floatFromInt(lh)) + rn_eps));
                var amax: f32 = 0.0;
                for (0..lh) |ci| {
                    const wv: f32 = @floatCast(@as(f16, @bitCast(l_w16[ci])));
                    const hbits = util.common.f32ToF16Bits(l_ref_row[ci] * rms_inv * wv);
                    l_ref_h16[ci] = hbits;
                    const gf: f32 = @floatCast(@as(f16, @bitCast(l_got_o16[ci])));
                    const rf: f32 = @floatCast(@as(f16, @bitCast(hbits)));
                    const tol = @max(@as(f32, 2e-3), @abs(rf) * 1.5e-3);
                    if (!std.math.isFinite(gf) or @abs(gf - rf) > tol) return error.VerificationFailed;
                    amax = @max(amax, @abs(rf));
                }
                const sc_ref: f32 = if (amax > 0.0) amax / 127.0 else 1.0;
                if (!std.math.isFinite(l_got_sc[mr]) or @abs(l_got_sc[mr] - sc_ref) > 1e-5) return error.VerificationFailed;
                const inv_sc: f32 = if (amax > 0.0) 127.0 / amax else 0.0;
                for (0..lh) |ci| {
                    const vf: f32 = @floatCast(@as(f16, @bitCast(l_ref_h16[ci])));
                    const q_ref: i32 = @intFromFloat(@max(@as(f32, -127.0), @min(@as(f32, 127.0), @round(vf * inv_sc))));
                    if (@abs(@as(i32, l_got_i8[ci]) - q_ref) > 1) return error.VerificationFailed;
                }
            }
            try out.print("  [PASS] dsv41_trellismx_rdna_rmsnorm_quant_i8_row_large m=864 h=5120 (67.5 MiB)\n", .{});
        }

        // 1d. Fused clamped_swiglu_quant_i8_row (incl. TP=8 288->320 zero-pad tail)
        const sw_m: u32 = 4;
        const sw_i: u32 = 288;
        const sw_str: u32 = 320;
        const sw_lim: f32 = 10.0;
        const sw_g_h = try allocator.alloc(u16, sw_m * sw_i);
        defer allocator.free(sw_g_h);
        const sw_u_h = try allocator.alloc(u16, sw_m * sw_i);
        defer allocator.free(sw_u_h);
        util.common.fillDetF16(sw_g_h, 0xABCD_1234, 4.0);
        util.common.fillDetF16(sw_u_h, 0x5678_9ABC, 4.0);
        sw_g_h[0] = util.common.f32ToF16Bits(15.0);
        sw_u_h[0] = util.common.f32ToF16Bits(-14.0);
        const sw_g_d = try arena.allocUpload(device, std.mem.sliceAsBytes(sw_g_h), 256);
        const sw_u_d = try arena.allocUpload(device, std.mem.sliceAsBytes(sw_u_h), 256);
        const sw_oi8_d = try arena.alloc(sw_m * sw_str, 256);
        const sw_osc_d = try arena.alloc(sw_m * 4, 256);
        const sw_sent = try allocator.alloc(u8, sw_m * sw_str);
        defer allocator.free(sw_sent);
        @memset(sw_sent, 0x7F);
        try arena.copyIn(device, sw_oi8_d, sw_sent);
        try launch(c, k_swiglu_quant, .{ sw_m, 1, 1 }, .{ 256, 1, 1 }, abi.Hix2Ds41ClampedSwigluFwhtArgs{
            .gate_va = sw_g_d.va,
            .up_va = sw_u_d.va,
            .out_i8_va = sw_oi8_d.va,
            .out_sc_va = sw_osc_d.va,
            .n_rows = sw_m,
            .inter_dim = sw_i,
            .in_stride = sw_i,
            .rot_in = 0,
            .col_off = sw_str,
            .seed = 0,
            .limit = sw_lim,
            .pad0 = 0,
        });
        const got_sw_i8 = try allocator.alloc(i8, sw_m * sw_str);
        defer allocator.free(got_sw_i8);
        const got_sw_sc = try allocator.alloc(f32, sw_m);
        defer allocator.free(got_sw_sc);
        try arena.copyOut(device, std.mem.sliceAsBytes(got_sw_i8), sw_oi8_d);
        try arena.copyOut(device, std.mem.sliceAsBytes(got_sw_sc), sw_osc_d);
        const sw_ref_h = try allocator.alloc(u16, sw_i);
        defer allocator.free(sw_ref_h);
        for (0..sw_m) |mr| {
            var amax: f32 = 0.0;
            for (0..sw_i) |ci| {
                const g_raw: f32 = @floatCast(@as(f16, @bitCast(sw_g_h[mr * sw_i + ci])));
                const u_raw: f32 = @floatCast(@as(f16, @bitCast(sw_u_h[mr * sw_i + ci])));
                const g = @min(g_raw, sw_lim);
                const u = @min(@max(u_raw, -sw_lim), sw_lim);
                const y = (g / (1.0 + @exp(-g))) * u;
                const hb = util.common.f32ToF16Bits(y);
                sw_ref_h[ci] = hb;
                amax = @max(amax, @abs(@as(f32, @floatCast(@as(f16, @bitCast(hb))))));
            }
            const sc_ref: f32 = if (amax > 0.0) amax / 127.0 else 1.0;
            if (!std.math.isFinite(got_sw_sc[mr]) or @abs(got_sw_sc[mr] - sc_ref) > 1e-5) return error.VerificationFailed;
            const inv_sc: f32 = if (amax > 0.0) 127.0 / amax else 0.0;
            for (0..sw_i) |ci| {
                const vf: f32 = @floatCast(@as(f16, @bitCast(sw_ref_h[ci])));
                const q_ref: i32 = @intFromFloat(@max(@as(f32, -127.0), @min(@as(f32, 127.0), @round(vf * inv_sc))));
                if (@abs(@as(i32, got_sw_i8[mr * sw_str + ci]) - q_ref) > 1) return error.VerificationFailed;
            }
            for (sw_i..sw_str) |ci| {
                if (got_sw_i8[mr * sw_str + ci] != 0) return error.VerificationFailed;
            }
        }
        try out.print("  [PASS] dsv41_trellismx_rdna_clamped_swiglu_quant_i8_row 288->320\n", .{});
    }

    // 2. i8_blk64_gemv parity vs CPU f64 (m=1,4,6,8; use_slc=0,1)
    {
        const n_rows: u32 = 128;
        const k_cols: u32 = 512;
        const n_blk: u32 = k_cols / 64;
        const m_max: u32 = 8;
        const w_i8_h = try allocator.alloc(i8, n_rows * k_cols);
        defer allocator.free(w_i8_h);
        const blk_sc_h = try allocator.alloc(u16, n_rows * n_blk);
        defer allocator.free(blk_sc_h);
        const x_i8_h = try allocator.alloc(i8, m_max * k_cols);
        defer allocator.free(x_i8_h);
        const x_sc_h = try allocator.alloc(f32, m_max);
        defer allocator.free(x_sc_h);
        var xs_b: u32 = 0x5A3C_91E7;
        for (w_i8_h) |*v| v.* = @intCast(@as(i32, @intCast(xs32(&xs_b) % 255)) - 127);
        for (blk_sc_h, 0..) |*v, i| v.* = util.common.f32ToF16Bits(0.004 + 0.001 * @as(f32, @floatFromInt(i % 9)));
        for (x_i8_h) |*v| v.* = @intCast(@as(i32, @intCast(xs32(&xs_b) % 199)) - 99);
        for (x_sc_h, 0..) |*v, i| v.* = 0.01 + 0.002 * @as(f32, @floatFromInt(i % 7));

        const w_i8_d = try arena.allocUpload(device, std.mem.sliceAsBytes(w_i8_h), 256);
        const blk_sc_d = try arena.allocUpload(device, std.mem.sliceAsBytes(blk_sc_h), 256);
        const x_i8_d = try arena.allocUpload(device, std.mem.sliceAsBytes(x_i8_h), 256);
        const x_sc_d = try arena.allocUpload(device, std.mem.sliceAsBytes(x_sc_h), 256);
        const out_d = try arena.alloc(m_max * n_rows * 2, 256);
        const got_h = try allocator.alloc(u16, m_max * n_rows);
        defer allocator.free(got_h);
        const ref64 = try allocator.alloc(f64, m_max * n_rows);
        defer allocator.free(ref64);

        for (0..m_max) |mi| {
            const xsc_f: f64 = x_sc_h[mi];
            for (0..n_rows) |rn| {
                var acc: f64 = 0.0;
                for (0..n_blk) |bi| {
                    const bsc_f = util.common.f16BitsToF64(blk_sc_h[rn * n_blk + bi]);
                    var blk_dot: i64 = 0;
                    for (0..64) |ki| {
                        const kc = bi * 64 + ki;
                        blk_dot += @as(i64, w_i8_h[rn * k_cols + kc]) * @as(i64, x_i8_h[mi * k_cols + kc]);
                    }
                    acc += @as(f64, @floatFromInt(blk_dot)) * bsc_f;
                }
                ref64[mi * n_rows + rn] = acc * xsc_f;
            }
        }
        for ([_]u32{ 1, 4, 6, 8 }) |m_cur| {
            for ([_]u32{ 0, 1 }) |use_slc| {
                @memset(got_h[0 .. m_cur * n_rows], 0x7E00);
                try arena.copyIn(device, .{ .va = out_d.va, .offset = out_d.offset, .size = m_cur * n_rows * 2 }, std.mem.sliceAsBytes(got_h[0 .. m_cur * n_rows]));
                try launch(c, k_i8_blk_gemv, .{ (n_rows + 3) / 4, 1, 1 }, .{ 128, 1, 1 }, abi.Hix2Ds41I8BlkGemvArgs{
                    .x_i8_va = x_i8_d.va,
                    .x_sc_va = x_sc_d.va,
                    .w_i8_va = w_i8_d.va,
                    .blk_sc_va = blk_sc_d.va,
                    .out_va = out_d.va,
                    .m_tokens = m_cur,
                    .n_rows = n_rows,
                    .k_cols = k_cols,
                    .out_stride = n_rows,
                    .use_slc = use_slc,
                    .pad0 = 0,
                });
                try arena.copyOut(device, std.mem.sliceAsBytes(got_h[0 .. m_cur * n_rows]), .{ .va = out_d.va, .offset = out_d.offset, .size = m_cur * n_rows * 2 });
                var lbl_buf: [64]u8 = undefined;
                const lbl = try std.fmt.bufPrint(&lbl_buf, "dsv41_trellismx_rdna_i8_blk64_gemv_m{d}_slc{d}", .{ m_cur, use_slc });
                try report(out, lbl, util.common.compareF16VsF64(got_h[0 .. m_cur * n_rows], ref64[0 .. m_cur * n_rows]), 2e-3);
            }
        }
    }

    // 3. Synthetic K2/K3/K4 (+ CSF exceptions) experts for decode_i8_csf, gemv_grouped, moe_gemm
    const R: u32 = 256;
    const K: u32 = 512;
    const ne: u32 = 3;
    const rates = [3]u8{ trellismx_mod.RATE_K2, trellismx_mod.RATE_K3, trellismx_mod.RATE_K4 };
    const bits_arr = [3]u32{ 2, 3, 4 };
    var descs: [3]abi.Hix2Ds41TrellisDesc = undefined;
    const exps_buf = try allocator.alloc(u8, 3 * R * (K / 32));
    defer allocator.free(exps_buf);
    const w_refs = try allocator.alloc(f64, 3 * R * K);
    defer allocator.free(w_refs);

    for (0..3) |ei| {
        const exp_slice = exps_buf[ei * R * (K / 32) ..][0 .. R * (K / 32)];
        const w_slice = w_refs[ei * R * K ..][0 .. R * K];
        descs[ei] = try uploadSynthTrellisDesc(c, arena, R, K, rates[ei], bits_arr[ei], 0xCAFE_0001 + @as(u32, @intCast(ei)) * 97, exp_slice, w_slice, &luts);
    }
    const descs_d = try arena.allocUpload(device, std.mem.sliceAsBytes(&descs), 256);

    // 3a. decode_i8_csf: K2/K3 bit-exact + K4 uniform guard leaves sentinel untouched
    {
        const w_i8_d = try arena.alloc(R * K, 256);
        const sc_d = try arena.alloc(R * (K / 64) * 2, 256);
        const got_i8 = try allocator.alloc(i8, R * K);
        defer allocator.free(got_i8);
        const got_sc = try allocator.alloc(f32, R);
        defer allocator.free(got_sc);
        const n_tiles: u32 = (R / 16) * (K / 16);
        for (0..2) |ei| {
            try launch(c, k_dec_csf, .{ (n_tiles + 7) / 8, 1, 1 }, .{ 256, 1, 1 }, abi.Hix2Ds41TrellisDecodeArgs{
                .desc_va = descs_d.va + ei * @sizeOf(abi.Hix2Ds41TrellisDesc),
                .lut_e2m1_va = lut2_va,
                .lut_e4m3_va = lut8_va,
                .out_i8_va = w_i8_d.va,
                .out_scale_va = sc_d.va,
                .r0 = 0,
                .ns = R,
                .k_cols = K,
                .pad0 = 0,
            });
            try arena.copyOut(device, std.mem.sliceAsBytes(got_i8), w_i8_d);
            try arena.copyOut(device, std.mem.sliceAsBytes(got_sc), .{ .va = sc_d.va, .offset = sc_d.offset, .size = R * 4 });
            const exp_slice = exps_buf[ei * R * (K / 32) ..][0 .. R * (K / 32)];
            const w_slice = w_refs[ei * R * K ..][0 .. R * K];
            var mismatches: usize = 0;
            for (0..R) |r| {
                var min_exp: u8 = exp_slice[r * (K / 32)];
                for (0..(K / 32)) |col32| min_exp = @min(min_exp, exp_slice[r * (K / 32) + col32]);
                const base_sc = std.math.ldexp(@as(f64, 1.0), @as(i32, min_exp) - 128);
                if (@abs(@as(f64, got_sc[r]) - base_sc) > 1e-12) mismatches += 1;
                for (0..K) |kc| {
                    const got_f = @as(f64, @floatFromInt(got_i8[r * K + kc])) * base_sc;
                    if (@abs(got_f - w_slice[r * K + kc]) > 1e-6) mismatches += 1;
                }
            }
            if (mismatches != 0) return error.VerificationFailed;
        }
        const sent_i8 = try allocator.alloc(u8, R * K);
        defer allocator.free(sent_i8);
        @memset(sent_i8, 0xAA);
        const sent_sc = try allocator.alloc(u8, R * (K / 64) * 2);
        defer allocator.free(sent_sc);
        @memset(sent_sc, 0x55);
        try arena.copyIn(device, w_i8_d, sent_i8);
        try arena.copyIn(device, sc_d, sent_sc);
        try launch(c, k_dec_csf, .{ (n_tiles + 7) / 8, 1, 1 }, .{ 256, 1, 1 }, abi.Hix2Ds41TrellisDecodeArgs{
            .desc_va = descs_d.va + 2 * @sizeOf(abi.Hix2Ds41TrellisDesc),
            .lut_e2m1_va = lut2_va,
            .lut_e4m3_va = lut8_va,
            .out_i8_va = w_i8_d.va,
            .out_scale_va = sc_d.va,
            .r0 = 0,
            .ns = R,
            .k_cols = K,
            .pad0 = 0,
        });
        try arena.copyOut(device, sent_i8, w_i8_d);
        try arena.copyOut(device, sent_sc, sc_d);
        for (sent_i8) |b| if (b != 0xAA) return error.VerificationFailed;
        for (sent_sc) |b| if (b != 0x55) return error.VerificationFailed;
        try out.print("  [PASS] dsv41_trellismx_rdna_decode_i8_csf K2/K3 bit-exact + K4 guard clean\n", .{});
    }

    // 4. gemv_grouped (m=1,4,6,8; use_slc=0,1) + moe_gemm (m=32,64; use_slc=0,1) across K2/K3/K4 + CSF
    const M_MAX: u32 = 64;
    const TK: u32 = 3;
    const PAIRS_MAX: u32 = M_MAX * TK;
    const x_i8_h = try allocator.alloc(i8, M_MAX * K);
    defer allocator.free(x_i8_h);
    var xs: u32 = 0x9182_7364;
    for (x_i8_h) |*v| v.* = @intCast(@as(i32, @intCast(xs32(&xs) % 19)) - 9);
    const x_sc_h = try allocator.alloc(f32, M_MAX);
    defer allocator.free(x_sc_h);
    for (x_sc_h, 0..) |*v, idx| v.* = 0.015 + 0.002 * @as(f32, @floatFromInt(idx % 11));
    const rids_h = try allocator.alloc(i32, PAIRS_MAX);
    defer allocator.free(rids_h);
    for (0..M_MAX) |mi| {
        for (0..TK) |ti| rids_h[mi * TK + ti] = @intCast((mi + ti) % ne);
    }

    const x_i8_d = try arena.allocUpload(device, std.mem.sliceAsBytes(x_i8_h), 256);
    const x_sc_d = try arena.allocUpload(device, std.mem.sliceAsBytes(x_sc_h), 256);
    const rids_d = try arena.allocUpload(device, std.mem.sliceAsBytes(rids_h), 256);
    const groups_d = try arena.alloc(PAIRS_MAX * @sizeOf(abi.Hix2MoeUniqueGroup), 256);
    const num_uniq_d = try arena.alloc(64, 64);
    const sorted_ids_d = try arena.alloc((PAIRS_MAX + ne * 32 + 64) * 4, 256);
    const cta_info_d = try arena.alloc((PAIRS_MAX + ne + 64) * @sizeOf(abi.Hix2MoeCtaInfo), 256);
    const num_ctas_d = try arena.alloc(64, 64);
    const out_d = try arena.alloc(PAIRS_MAX * R * 2, 256);
    const got_h = try allocator.alloc(u16, PAIRS_MAX * R);
    defer allocator.free(got_h);
    const ref64 = try allocator.alloc(f64, PAIRS_MAX * R);
    defer allocator.free(ref64);

    for ([_]u32{ 1, 4, 6, 8 }) |m_cur| {
        const pairs_cur = m_cur * TK;
        for (0..pairs_cur) |pid| {
            const mi = pid / TK;
            const eid: usize = @intCast(rids_h[pid]);
            const xsc_f: f64 = x_sc_h[mi];
            const w_slice = w_refs[eid * R * K ..][0 .. R * K];
            for (0..R) |rn| {
                var acc: f64 = 0.0;
                for (0..K) |kc| {
                    acc += w_slice[rn * K + kc] * (@as(f64, @floatFromInt(x_i8_h[mi * K + kc])) * xsc_f);
                }
                ref64[pid * R + rn] = acc;
            }
        }
        try launch(c, k_group_small_m, .{ 1, 1, 1 }, .{ 64, 1, 1 }, abi.Hix2Qwen4MoeGroupSmallMArgs{
            .router_ids_va = rids_d.va,
            .groups_va = groups_d.va,
            .num_uniq_va = num_uniq_d.va,
            .pairs = pairs_cur,
            .top_k = TK,
            .expert_mod = ne,
            .pad = 2,
        });
        for ([_]u32{ 0, 1 }) |use_slc| {
            @memset(got_h[0 .. pairs_cur * R], 0x7E00);
            try arena.copyIn(device, .{ .va = out_d.va, .offset = out_d.offset, .size = pairs_cur * R * 2 }, std.mem.sliceAsBytes(got_h[0 .. pairs_cur * R]));
            try launch(c, k_gemv, .{ R / 16, pairs_cur, 1 }, .{ 128, 1, 1 }, abi.Hix2Ds41TrellisGemvGroupedArgs{
                .x_i8_va = x_i8_d.va,
                .x_sc_va = x_sc_d.va,
                .descs_va = descs_d.va,
                .lut_e2m1_va = lut2_va,
                .lut_e4m3_va = lut8_va,
                .groups_va = groups_d.va,
                .num_uniq_va = num_uniq_d.va,
                .out_va = out_d.va,
                .out_stride = R,
                .x_is_pid = 0,
                .use_slc = use_slc,
                .pad0 = 0,
            });
            try arena.copyOut(device, std.mem.sliceAsBytes(got_h[0 .. pairs_cur * R]), .{ .va = out_d.va, .offset = out_d.offset, .size = pairs_cur * R * 2 });
            var lbl_buf: [80]u8 = undefined;
            const lbl = try std.fmt.bufPrint(&lbl_buf, "dsv41_trellismx_rdna_gemv_grouped_m{d}_slc{d}_k2k3k4", .{ m_cur, use_slc });
            try report(out, lbl, util.common.compareF16VsF64(got_h[0 .. pairs_cur * R], ref64[0 .. pairs_cur * R]), 2e-3);

            @memset(got_h[0 .. pairs_cur * R], 0x7E00);
            try arena.copyIn(device, .{ .va = out_d.va, .offset = out_d.offset, .size = pairs_cur * R * 2 }, std.mem.sliceAsBytes(got_h[0 .. pairs_cur * R]));
            const gg_split = abi.Hix2Ds41TrellisGemvGroupedArgs{
                .x_i8_va = x_i8_d.va,
                .x_sc_va = x_sc_d.va,
                .descs_va = descs_d.va,
                .lut_e2m1_va = lut2_va,
                .lut_e4m3_va = lut8_va,
                .groups_va = groups_d.va,
                .num_uniq_va = num_uniq_d.va,
                .out_va = out_d.va,
                .out_stride = R,
                .x_is_pid = 0,
                .use_slc = use_slc,
                .pad0 = 0,
            };
            try launch(c, k_gemv_i8, .{ R / 16, pairs_cur, 1 }, .{ 128, 1, 1 }, gg_split);
            try launch(c, k_gemv_k4, .{ R / 16, pairs_cur, 1 }, .{ 128, 1, 1 }, gg_split);
            try arena.copyOut(device, std.mem.sliceAsBytes(got_h[0 .. pairs_cur * R]), .{ .va = out_d.va, .offset = out_d.offset, .size = pairs_cur * R * 2 });
            var lbl_sp: [80]u8 = undefined;
            try report(out, try std.fmt.bufPrint(&lbl_sp, "dsv41_trellismx_rdna_gemv_split_m{d}_slc{d}_k2k3k4", .{ m_cur, use_slc }), util.common.compareF16VsF64(got_h[0 .. pairs_cur * R], ref64[0 .. pairs_cur * R]), 2e-3);
        }
    }

    for ([_]u32{ 32, 64 }) |m_cur| {
        const pairs_cur = m_cur * TK;
        const tile_bm: u32 = 64;
        const max_ctas: u32 = @min(pairs_cur, ne) + (pairs_cur + tile_bm - 1) / tile_bm;
        for (0..pairs_cur) |pid| {
            const mi = pid / TK;
            const eid: usize = @intCast(rids_h[pid]);
            const xsc_f: f64 = x_sc_h[mi];
            const w_slice = w_refs[eid * R * K ..][0 .. R * K];
            for (0..R) |rn| {
                var acc: f64 = 0.0;
                for (0..K) |kc| {
                    acc += w_slice[rn * K + kc] * (@as(f64, @floatFromInt(x_i8_h[mi * K + kc])) * xsc_f);
                }
                ref64[pid * R + rn] = acc;
            }
        }
        try launch(c, k_sort_tiles, .{ 1, 1, 1 }, .{ 256, 1, 1 }, abi.Hix2MoeSortTilesArgs{
            .router_ids_va = rids_d.va,
            .sorted_ids_va = sorted_ids_d.va,
            .cta_info_va = cta_info_d.va,
            .num_ctas_va = num_ctas_d.va,
            .m_tokens = m_cur,
            .top_k = TK,
            .expert_mod = ne,
            .tile_bm = tile_bm,
        });
        for ([_]u32{ 0, 1 }) |use_slc| {
            @memset(got_h[0 .. pairs_cur * R], 0x7E00);
            try arena.copyIn(device, .{ .va = out_d.va, .offset = out_d.offset, .size = pairs_cur * R * 2 }, std.mem.sliceAsBytes(got_h[0 .. pairs_cur * R]));
            try launch(c, k_moe_gemm, .{ (R + 63) / 64, max_ctas, 1 }, .{ 256, 1, 1 }, abi.Hix2Ds41TrellisMoeGemmArgs{
                .x_i8_va = x_i8_d.va,
                .x_sc_va = x_sc_d.va,
                .descs_va = descs_d.va,
                .lut_e2m1_va = lut2_va,
                .lut_e4m3_va = lut8_va,
                .sorted_ids_va = sorted_ids_d.va,
                .cta_info_va = cta_info_d.va,
                .num_ctas_va = num_ctas_d.va,
                .out_va = out_d.va,
                .x_src_div = TK,
                .out_stride = R,
                .expert_mod = ne,
                .use_slc = use_slc,
            });
            try arena.copyOut(device, std.mem.sliceAsBytes(got_h[0 .. pairs_cur * R]), .{ .va = out_d.va, .offset = out_d.offset, .size = pairs_cur * R * 2 });
            var lbl_buf: [80]u8 = undefined;
            const lbl = try std.fmt.bufPrint(&lbl_buf, "dsv41_trellismx_rdna_moe_gemm_m{d}_slc{d}_k2k3k4", .{ m_cur, use_slc });
            try report(out, lbl, util.common.compareF16VsF64(got_h[0 .. pairs_cur * R], ref64[0 .. pairs_cur * R]), 2e-3);
        }
    }

    // 4b. Dual-grid fused w1|w3 parity (swapped descriptor order proves is_w3 selects w3_descs_va & out3_va)
    {
        const descs3 = [3]abi.Hix2Ds41TrellisDesc{ descs[1], descs[2], descs[0] };
        const descs3_d = try arena.allocUpload(device, std.mem.sliceAsBytes(&descs3), 256);
        const out3_d = try arena.alloc(PAIRS_MAX * R * 2, 256);
        const ref3 = try allocator.alloc(f64, PAIRS_MAX * R);
        defer allocator.free(ref3);

        for ([_]u32{ 1, 6 }) |m_cur| {
            const pairs_cur = m_cur * TK;
            for (0..pairs_cur) |pid| {
                const mi = pid / TK;
                const eid: usize = @intCast(rids_h[pid]);
                const eid3: usize = (eid + 1) % ne;
                const xsc_f: f64 = x_sc_h[mi];
                const w1_s = w_refs[eid * R * K ..][0 .. R * K];
                const w3_s = w_refs[eid3 * R * K ..][0 .. R * K];
                for (0..R) |rn| {
                    var a1: f64 = 0.0;
                    var a3: f64 = 0.0;
                    for (0..K) |kc| {
                        const xv = @as(f64, @floatFromInt(x_i8_h[mi * K + kc])) * xsc_f;
                        a1 += w1_s[rn * K + kc] * xv;
                        a3 += w3_s[rn * K + kc] * xv;
                    }
                    ref64[pid * R + rn] = a1;
                    ref3[pid * R + rn] = a3;
                }
            }
            try launch(c, k_group_small_m, .{ 1, 1, 1 }, .{ 64, 1, 1 }, abi.Hix2Qwen4MoeGroupSmallMArgs{
                .router_ids_va = rids_d.va,
                .groups_va = groups_d.va,
                .num_uniq_va = num_uniq_d.va,
                .pairs = pairs_cur,
                .top_k = TK,
                .expert_mod = ne,
                .pad = 2,
            });
            @memset(got_h[0 .. pairs_cur * R], 0x7E00);
            try arena.copyIn(device, .{ .va = out_d.va, .offset = out_d.offset, .size = pairs_cur * R * 2 }, std.mem.sliceAsBytes(got_h[0 .. pairs_cur * R]));
            try arena.copyIn(device, .{ .va = out3_d.va, .offset = out3_d.offset, .size = pairs_cur * R * 2 }, std.mem.sliceAsBytes(got_h[0 .. pairs_cur * R]));
            try launch(c, k_gemv, .{ 2 * (R / 16), pairs_cur, 1 }, .{ 128, 1, 1 }, abi.Hix2Ds41TrellisGemvGroupedArgs{
                .x_i8_va = x_i8_d.va,
                .x_sc_va = x_sc_d.va,
                .descs_va = descs_d.va,
                .lut_e2m1_va = descs3_d.va,
                .lut_e4m3_va = out3_d.va,
                .groups_va = groups_d.va,
                .num_uniq_va = num_uniq_d.va,
                .out_va = out_d.va,
                .out_stride = R,
                .x_is_pid = 0,
                .use_slc = 1,
                .pad0 = 0,
            });
            var lbl_buf: [80]u8 = undefined;
            try arena.copyOut(device, std.mem.sliceAsBytes(got_h[0 .. pairs_cur * R]), .{ .va = out_d.va, .offset = out_d.offset, .size = pairs_cur * R * 2 });
            try report(out, try std.fmt.bufPrint(&lbl_buf, "dsv41_trellismx_rdna_gemv_dual_w1_m{d}", .{m_cur}), util.common.compareF16VsF64(got_h[0 .. pairs_cur * R], ref64[0 .. pairs_cur * R]), 2e-3);
            try arena.copyOut(device, std.mem.sliceAsBytes(got_h[0 .. pairs_cur * R]), .{ .va = out3_d.va, .offset = out3_d.offset, .size = pairs_cur * R * 2 });
            try report(out, try std.fmt.bufPrint(&lbl_buf, "dsv41_trellismx_rdna_gemv_dual_w3_m{d}", .{m_cur}), util.common.compareF16VsF64(got_h[0 .. pairs_cur * R], ref3[0 .. pairs_cur * R]), 2e-3);

            @memset(got_h[0 .. pairs_cur * R], 0x7E00);
            try arena.copyIn(device, .{ .va = out_d.va, .offset = out_d.offset, .size = pairs_cur * R * 2 }, std.mem.sliceAsBytes(got_h[0 .. pairs_cur * R]));
            try arena.copyIn(device, .{ .va = out3_d.va, .offset = out3_d.offset, .size = pairs_cur * R * 2 }, std.mem.sliceAsBytes(got_h[0 .. pairs_cur * R]));
            const gg_split_dual = abi.Hix2Ds41TrellisGemvGroupedArgs{
                .x_i8_va = x_i8_d.va,
                .x_sc_va = x_sc_d.va,
                .descs_va = descs_d.va,
                .lut_e2m1_va = descs3_d.va,
                .lut_e4m3_va = out3_d.va,
                .groups_va = groups_d.va,
                .num_uniq_va = num_uniq_d.va,
                .out_va = out_d.va,
                .out_stride = R,
                .x_is_pid = 0,
                .use_slc = 1,
                .pad0 = 0,
            };
            try launch(c, k_gemv_i8, .{ 2 * (R / 16), pairs_cur, 1 }, .{ 128, 1, 1 }, gg_split_dual);
            try launch(c, k_gemv_k4, .{ 2 * (R / 16), pairs_cur, 1 }, .{ 128, 1, 1 }, gg_split_dual);
            try arena.copyOut(device, std.mem.sliceAsBytes(got_h[0 .. pairs_cur * R]), .{ .va = out_d.va, .offset = out_d.offset, .size = pairs_cur * R * 2 });
            try report(out, try std.fmt.bufPrint(&lbl_buf, "dsv41_trellismx_rdna_gemv_split_dual_w1_m{d}", .{m_cur}), util.common.compareF16VsF64(got_h[0 .. pairs_cur * R], ref64[0 .. pairs_cur * R]), 2e-3);
            try arena.copyOut(device, std.mem.sliceAsBytes(got_h[0 .. pairs_cur * R]), .{ .va = out3_d.va, .offset = out3_d.offset, .size = pairs_cur * R * 2 });
            try report(out, try std.fmt.bufPrint(&lbl_buf, "dsv41_trellismx_rdna_gemv_split_dual_w3_m{d}", .{m_cur}), util.common.compareF16VsF64(got_h[0 .. pairs_cur * R], ref3[0 .. pairs_cur * R]), 2e-3);
        }

        const m_dual: u32 = 64;
        const pairs_dual = m_dual * TK;
        const tile_bm: u32 = 64;
        const max_ctas: u32 = @min(pairs_dual, ne) + (pairs_dual + tile_bm - 1) / tile_bm;
        for (0..pairs_dual) |pid| {
            const mi = pid / TK;
            const eid: usize = @intCast(rids_h[pid]);
            const eid3: usize = (eid + 1) % ne;
            const xsc_f: f64 = x_sc_h[mi];
            const w1_s = w_refs[eid * R * K ..][0 .. R * K];
            const w3_s = w_refs[eid3 * R * K ..][0 .. R * K];
            for (0..R) |rn| {
                var a1: f64 = 0.0;
                var a3: f64 = 0.0;
                for (0..K) |kc| {
                    const xv = @as(f64, @floatFromInt(x_i8_h[mi * K + kc])) * xsc_f;
                    a1 += w1_s[rn * K + kc] * xv;
                    a3 += w3_s[rn * K + kc] * xv;
                }
                ref64[pid * R + rn] = a1;
                ref3[pid * R + rn] = a3;
            }
        }
        try launch(c, k_sort_tiles, .{ 1, 1, 1 }, .{ 256, 1, 1 }, abi.Hix2MoeSortTilesArgs{
            .router_ids_va = rids_d.va,
            .sorted_ids_va = sorted_ids_d.va,
            .cta_info_va = cta_info_d.va,
            .num_ctas_va = num_ctas_d.va,
            .m_tokens = m_dual,
            .top_k = TK,
            .expert_mod = ne,
            .tile_bm = tile_bm,
        });
        @memset(got_h[0 .. pairs_dual * R], 0x7E00);
        try arena.copyIn(device, .{ .va = out_d.va, .offset = out_d.offset, .size = pairs_dual * R * 2 }, std.mem.sliceAsBytes(got_h[0 .. pairs_dual * R]));
        try arena.copyIn(device, .{ .va = out3_d.va, .offset = out3_d.offset, .size = pairs_dual * R * 2 }, std.mem.sliceAsBytes(got_h[0 .. pairs_dual * R]));
        try launch(c, k_moe_gemm, .{ 2 * ((R + 63) / 64), max_ctas, 1 }, .{ 256, 1, 1 }, abi.Hix2Ds41TrellisMoeGemmArgs{
            .x_i8_va = x_i8_d.va,
            .x_sc_va = x_sc_d.va,
            .descs_va = descs_d.va,
            .lut_e2m1_va = descs3_d.va,
            .lut_e4m3_va = out3_d.va,
            .sorted_ids_va = sorted_ids_d.va,
            .cta_info_va = cta_info_d.va,
            .num_ctas_va = num_ctas_d.va,
            .out_va = out_d.va,
            .x_src_div = TK,
            .out_stride = R,
            .expert_mod = ne,
            .use_slc = 1,
        });
        try arena.copyOut(device, std.mem.sliceAsBytes(got_h[0 .. pairs_dual * R]), .{ .va = out_d.va, .offset = out_d.offset, .size = pairs_dual * R * 2 });
        try report(out, "dsv41_trellismx_rdna_moe_gemm_dual_w1_m64", util.common.compareF16VsF64(got_h[0 .. pairs_dual * R], ref64[0 .. pairs_dual * R]), 2e-3);
        try arena.copyOut(device, std.mem.sliceAsBytes(got_h[0 .. pairs_dual * R]), .{ .va = out3_d.va, .offset = out3_d.offset, .size = pairs_dual * R * 2 });
        try report(out, "dsv41_trellismx_rdna_moe_gemm_dual_w3_m64", util.common.compareF16VsF64(got_h[0 .. pairs_dual * R], ref3[0 .. pairs_dual * R]), 2e-3);

        // 4c. Split pure-sdot4 moe_gemm_i8 (BN=128) + pure-K4 moe_gemm_k4 (BN=64):
        //     single-grid m=32,64 (slc=0,1) + dual-grid w1|w3 m=64 (sentinel proves disjoint coverage).
        for ([_]u32{ 32, 64 }) |m_cur| {
            const pairs_cur = m_cur * TK;
            const max_ctas_cur: u32 = @min(pairs_cur, ne) + (pairs_cur + tile_bm - 1) / tile_bm;
            for (0..pairs_cur) |pid| {
                const mi = pid / TK;
                const eid: usize = @intCast(rids_h[pid]);
                const xsc_f: f64 = x_sc_h[mi];
                const w_slice = w_refs[eid * R * K ..][0 .. R * K];
                for (0..R) |rn| {
                    var acc: f64 = 0.0;
                    for (0..K) |kc| {
                        acc += w_slice[rn * K + kc] * (@as(f64, @floatFromInt(x_i8_h[mi * K + kc])) * xsc_f);
                    }
                    ref64[pid * R + rn] = acc;
                }
            }
            try launch(c, k_sort_tiles, .{ 1, 1, 1 }, .{ 256, 1, 1 }, abi.Hix2MoeSortTilesArgs{
                .router_ids_va = rids_d.va,
                .sorted_ids_va = sorted_ids_d.va,
                .cta_info_va = cta_info_d.va,
                .num_ctas_va = num_ctas_d.va,
                .m_tokens = m_cur,
                .top_k = TK,
                .expert_mod = ne,
                .tile_bm = tile_bm,
            });
            for ([_]u32{ 0, 1 }) |use_slc| {
                @memset(got_h[0 .. pairs_cur * R], 0x7E00);
                try arena.copyIn(device, .{ .va = out_d.va, .offset = out_d.offset, .size = pairs_cur * R * 2 }, std.mem.sliceAsBytes(got_h[0 .. pairs_cur * R]));
                const mg_split = abi.Hix2Ds41TrellisMoeGemmArgs{
                    .x_i8_va = x_i8_d.va,
                    .x_sc_va = x_sc_d.va,
                    .descs_va = descs_d.va,
                    .lut_e2m1_va = lut2_va,
                    .lut_e4m3_va = lut8_va,
                    .sorted_ids_va = sorted_ids_d.va,
                    .cta_info_va = cta_info_d.va,
                    .num_ctas_va = num_ctas_d.va,
                    .out_va = out_d.va,
                    .x_src_div = TK,
                    .out_stride = R,
                    .expert_mod = ne,
                    .use_slc = use_slc,
                };
                try launch(c, k_moe_gemm_i8, .{ (R + 127) / 128, max_ctas_cur, 1 }, .{ 256, 1, 1 }, mg_split);
                try launch(c, k_moe_gemm_k4, .{ (R + 63) / 64, max_ctas_cur, 1 }, .{ 256, 1, 1 }, mg_split);
                try arena.copyOut(device, std.mem.sliceAsBytes(got_h[0 .. pairs_cur * R]), .{ .va = out_d.va, .offset = out_d.offset, .size = pairs_cur * R * 2 });
                var lbl_buf: [80]u8 = undefined;
                const lbl = try std.fmt.bufPrint(&lbl_buf, "dsv41_trellismx_rdna_moe_gemm_split_m{d}_slc{d}_k2k3k4", .{ m_cur, use_slc });
                try report(out, lbl, util.common.compareF16VsF64(got_h[0 .. pairs_cur * R], ref64[0 .. pairs_cur * R]), 2e-3);
            }
        }
        try launch(c, k_sort_tiles, .{ 1, 1, 1 }, .{ 256, 1, 1 }, abi.Hix2MoeSortTilesArgs{
            .router_ids_va = rids_d.va,
            .sorted_ids_va = sorted_ids_d.va,
            .cta_info_va = cta_info_d.va,
            .num_ctas_va = num_ctas_d.va,
            .m_tokens = m_dual,
            .top_k = TK,
            .expert_mod = ne,
            .tile_bm = tile_bm,
        });
        @memset(got_h[0 .. pairs_dual * R], 0x7E00);
        try arena.copyIn(device, .{ .va = out_d.va, .offset = out_d.offset, .size = pairs_dual * R * 2 }, std.mem.sliceAsBytes(got_h[0 .. pairs_dual * R]));
        try arena.copyIn(device, .{ .va = out3_d.va, .offset = out3_d.offset, .size = pairs_dual * R * 2 }, std.mem.sliceAsBytes(got_h[0 .. pairs_dual * R]));
        const mg_split_dual = abi.Hix2Ds41TrellisMoeGemmArgs{
            .x_i8_va = x_i8_d.va,
            .x_sc_va = x_sc_d.va,
            .descs_va = descs_d.va,
            .lut_e2m1_va = descs3_d.va,
            .lut_e4m3_va = out3_d.va,
            .sorted_ids_va = sorted_ids_d.va,
            .cta_info_va = cta_info_d.va,
            .num_ctas_va = num_ctas_d.va,
            .out_va = out_d.va,
            .x_src_div = TK,
            .out_stride = R,
            .expert_mod = ne,
            .use_slc = 1,
        };
        try launch(c, k_moe_gemm_i8, .{ 2 * ((R + 127) / 128), max_ctas, 1 }, .{ 256, 1, 1 }, mg_split_dual);
        try launch(c, k_moe_gemm_k4, .{ 2 * ((R + 63) / 64), max_ctas, 1 }, .{ 256, 1, 1 }, mg_split_dual);
        try arena.copyOut(device, std.mem.sliceAsBytes(got_h[0 .. pairs_dual * R]), .{ .va = out_d.va, .offset = out_d.offset, .size = pairs_dual * R * 2 });
        try report(out, "dsv41_trellismx_rdna_moe_gemm_split_dual_w1_m64", util.common.compareF16VsF64(got_h[0 .. pairs_dual * R], ref64[0 .. pairs_dual * R]), 2e-3);
        try arena.copyOut(device, std.mem.sliceAsBytes(got_h[0 .. pairs_dual * R]), .{ .va = out3_d.va, .offset = out3_d.offset, .size = pairs_dual * R * 2 });
        try report(out, "dsv41_trellismx_rdna_moe_gemm_split_dual_w3_m64", util.common.compareF16VsF64(got_h[0 .. pairs_dual * R], ref3[0 .. pairs_dual * R]), 2e-3);
    }

    // 5. Coupled boundaries + output_accum + AQL decode/verify graph capture & replay
    //    (m=1 and m=6, FP16 KV and INT8 KV, enforce_zero_eager_decode non-empty check)
    {
        const bm_max: u32 = 6;
        const bh: u32 = 512;
        const bi: u32 = 256;
        const btk: u32 = 3;
        const bpairs_max: u32 = bm_max * btk;
        const n_blk_h: u32 = bh / 64;

        var w2_descs: [3]abi.Hix2Ds41TrellisDesc = undefined;
        const w2_exps = try allocator.alloc(u8, 3 * bh * (bi / 32));
        defer allocator.free(w2_exps);
        const w2_refs = try allocator.alloc(f64, 3 * bh * bi);
        defer allocator.free(w2_refs);
        for (0..3) |ei| {
            w2_descs[ei] = try uploadSynthTrellisDesc(
                c,
                arena,
                bh,
                bi,
                rates[ei],
                bits_arr[ei],
                0xBEEF_1001 + @as(u32, @intCast(ei)) * 53,
                w2_exps[ei * bh * (bi / 32) ..][0 .. bh * (bi / 32)],
                w2_refs[ei * bh * bi ..][0 .. bh * bi],
                &luts,
            );
        }
        const w2_descs_d = try arena.allocUpload(device, std.mem.sliceAsBytes(&w2_descs), 256);

        const bx_h = try allocator.alloc(u16, bm_max * bh);
        defer allocator.free(bx_h);
        const bsuh_h = try allocator.alloc(u16, bh);
        defer allocator.free(bsuh_h);
        const bdsvh_h = try allocator.alloc(u16, bh);
        defer allocator.free(bdsvh_h);
        const bsvh_h = try allocator.alloc(u16, ne * 2 * bi);
        defer allocator.free(bsvh_h);
        const bdsuh_h = try allocator.alloc(u16, ne * bi);
        defer allocator.free(bdsuh_h);
        const bshared_h = try allocator.alloc(u16, bm_max * bh);
        defer allocator.free(bshared_h);
        const bwts_h = try allocator.alloc(f32, bpairs_max);
        defer allocator.free(bwts_h);
        const dense_w_i8_h = try allocator.alloc(i8, bi * bh);
        defer allocator.free(dense_w_i8_h);
        const dense_blk_sc_h = try allocator.alloc(u16, bi * n_blk_h);
        defer allocator.free(dense_blk_sc_h);

        util.common.fillDetF16(bx_h, 0x1111_2222, 0.05);
        util.common.fillDetF16(bshared_h, 0x9999_AAAA, 0.04);
        for (bsuh_h, 0..) |*v, i| v.* = util.common.f32ToF16Bits(if ((i & 1) == 0) 1.0 else -1.0);
        for (bdsvh_h, 0..) |*v, i| v.* = util.common.f32ToF16Bits(if ((i % 3) == 0) -0.75 else 1.25);
        for (bsvh_h, 0..) |*v, i| {
            const e_idx = i / (2 * bi);
            const sign: f32 = if ((e_idx & 1) == 0) 1.0 else -1.0;
            v.* = util.common.f32ToF16Bits(sign * (if ((i & 2) == 0) @as(f32, 1.0) else -0.5));
        }
        for (bdsuh_h, 0..) |*v, i| {
            const e_idx = i / bi;
            const sign: f32 = if ((e_idx & 1) == 0) 1.0 else -1.0;
            v.* = util.common.f32ToF16Bits(sign * (if ((i & 1) == 0) @as(f32, 0.5) else -1.0));
        }
        for (bwts_h, 0..) |*v, i| v.* = 0.2 + 0.1 * @as(f32, @floatFromInt(i % 4));
        var xs_d: u32 = 0x4242_1919;
        for (dense_w_i8_h) |*v| v.* = @intCast(@as(i32, @intCast(xs32(&xs_d) % 127)) - 63);
        for (dense_blk_sc_h, 0..) |*v, i| v.* = util.common.f32ToF16Bits(0.003 + 0.001 * @as(f32, @floatFromInt(i % 5)));

        const bx_d = try arena.allocUpload(device, std.mem.sliceAsBytes(bx_h), 256);
        const bsuh_d = try arena.allocUpload(device, std.mem.sliceAsBytes(bsuh_h), 256);
        const bdsvh_d = try arena.allocUpload(device, std.mem.sliceAsBytes(bdsvh_h), 256);
        const bsvh_d = try arena.allocUpload(device, std.mem.sliceAsBytes(bsvh_h), 256);
        const bdsuh_d = try arena.allocUpload(device, std.mem.sliceAsBytes(bdsuh_h), 256);
        const bshared_d = try arena.allocUpload(device, std.mem.sliceAsBytes(bshared_h), 256);
        const bwts_d = try arena.allocUpload(device, std.mem.sliceAsBytes(bwts_h), 256);
        const dense_w_d = try arena.allocUpload(device, std.mem.sliceAsBytes(dense_w_i8_h), 256);
        const dense_sc_d = try arena.allocUpload(device, std.mem.sliceAsBytes(dense_blk_sc_h), 256);

        const dq_i8_d = try arena.alloc(bm_max * bh, 256);
        const dq_sc_d = try arena.alloc(bm_max * 4, 256);
        const dense_out_d = try arena.alloc(bm_max * bi * 2, 256);
        const bout_i8_d = try arena.alloc(bpairs_max * bh, 256);
        const bout_sc_d = try arena.alloc(bpairs_max * 4, 256);
        const bgate_d = try arena.alloc(bpairs_max * bi * 2, 256);
        const bup_d = try arena.alloc(bpairs_max * bi * 2, 256);
        const binter_i8_d = try arena.alloc(bpairs_max * bi, 256);
        const binter_sc_d = try arena.alloc(bpairs_max * 4, 256);
        const brouted_d = try arena.alloc(bpairs_max * bh * 2, 256);
        const bdelta_d = try arena.alloc(bm_max * bh * 2, 256);
        const kv_i8_rec_bytes: usize = bh + 4 * (bh / 32);
        const kv_i8_d = try arena.alloc(bm_max * kv_i8_rec_bytes, 256);

        // Input boundary parity vs CPU f64 (row 0)
        try launch(c, k_in_b, .{ 1, 1, 1 }, .{ 256, 1, 1 }, abi.Hix2Ds41TrellisInputArgs{
            .x_va = bx_d.va,
            .suh_va = bsuh_d.va,
            .out_i8_va = bout_i8_d.va,
            .out_sc_va = bout_sc_d.va,
            .m_tokens = 1,
            .hidden = bh,
        });
        const got_in_i8 = try allocator.alloc(i8, bh);
        defer allocator.free(got_in_i8);
        var got_in_sc: [1]f32 = undefined;
        try arena.copyOut(device, std.mem.sliceAsBytes(got_in_i8), .{ .va = bout_i8_d.va, .offset = bout_i8_d.offset, .size = bh });
        try arena.copyOut(device, std.mem.sliceAsBytes(&got_in_sc), .{ .va = bout_sc_d.va, .offset = bout_sc_d.offset, .size = 4 });
        const ref_in_f64 = try allocator.alloc(f64, bh);
        defer allocator.free(ref_in_f64);
        for (0..bh) |i| ref_in_f64[i] = util.common.f16BitsToF64(bx_h[i]);
        fwhtInplaceF64(ref_in_f64);
        for (0..bh) |i| ref_in_f64[i] *= util.common.f16BitsToF64(bsuh_h[i]);
        for (0..(bh / 128)) |sub_b| fwhtInplaceF64(ref_in_f64[sub_b * 128 ..][0..128]);
        var max_in_deq_diff: f64 = 0.0;
        var sum_sq_err: f64 = 0.0;
        var sum_sq_ref: f64 = 0.0;
        for (0..bh) |i| {
            const deq = @as(f64, @floatFromInt(got_in_i8[i])) * @as(f64, got_in_sc[0]);
            const err_v = deq - ref_in_f64[i];
            max_in_deq_diff = @max(max_in_deq_diff, @abs(err_v));
            sum_sq_err += err_v * err_v;
            sum_sq_ref += ref_in_f64[i] * ref_in_f64[i];
        }
        const in_rel_l2 = @sqrt(sum_sq_err / @max(sum_sq_ref, 1e-12));
        if (max_in_deq_diff > 0.6 * @as(f64, got_in_sc[0]) + 1e-3 or in_rel_l2 > 2e-2) {
            try out.print("FAIL rdna input_boundary max_in_deq_diff={e} rel_l2={e} sc={e}\n", .{ max_in_deq_diff, in_rel_l2, got_in_sc[0] });
            return error.VerificationFailed;
        }

        // inter_boundary_i8 routing sensitivity & negative-eid zeroing check
        const bgate_init = try allocator.alloc(u16, 2 * bi);
        defer allocator.free(bgate_init);
        const bup_init = try allocator.alloc(u16, 2 * bi);
        defer allocator.free(bup_init);
        util.common.fillDetF16(bgate_init, 0x3333_4444, 0.25);
        util.common.fillDetF16(bup_init, 0x5555_6666, 0.25);
        try arena.copyIn(device, .{ .va = bgate_d.va, .offset = bgate_d.offset, .size = 2 * bi * 2 }, std.mem.sliceAsBytes(bgate_init));
        try arena.copyIn(device, .{ .va = bup_d.va, .offset = bup_d.offset, .size = 2 * bi * 2 }, std.mem.sliceAsBytes(bup_init));
        try launch(c, k_inter_b, .{ 2, 1, 1 }, .{ 256, 1, 1 }, abi.Hix2Ds41TrellisInterArgs{
            .gate_va = bgate_d.va,
            .up_va = bup_d.va,
            .svh_interleaved_va = bsvh_d.va,
            .down_suh_va = bdsuh_d.va,
            .pre_signs_va = 0,
            .post_signs_va = 0,
            .router_ids_va = 0,
            .out_i8_va = binter_i8_d.va,
            .out_sc_va = binter_sc_d.va,
            .pairs = 2,
            .inter = bi,
            .n_experts = ne,
            .silu_limit = 7.0,
        });
        const inter_eid0 = try allocator.alloc(i8, bi);
        defer allocator.free(inter_eid0);
        try arena.copyOut(device, std.mem.sliceAsBytes(inter_eid0), .{ .va = binter_i8_d.va, .offset = binter_i8_d.offset + bi, .size = bi });
        const neg_rids = [2]i32{ -1, 1 };
        const neg_rids_d = try arena.allocUpload(device, std.mem.sliceAsBytes(&neg_rids), 256);
        try launch(c, k_inter_b, .{ 2, 1, 1 }, .{ 256, 1, 1 }, abi.Hix2Ds41TrellisInterArgs{
            .gate_va = bgate_d.va,
            .up_va = bup_d.va,
            .svh_interleaved_va = bsvh_d.va,
            .down_suh_va = bdsuh_d.va,
            .pre_signs_va = 0,
            .post_signs_va = 0,
            .router_ids_va = neg_rids_d.va,
            .out_i8_va = binter_i8_d.va,
            .out_sc_va = binter_sc_d.va,
            .pairs = 2,
            .inter = bi,
            .n_experts = ne,
            .silu_limit = 7.0,
        });
        const inter_neg0 = try allocator.alloc(i8, bi);
        defer allocator.free(inter_neg0);
        const inter_routed1 = try allocator.alloc(i8, bi);
        defer allocator.free(inter_routed1);
        var neg_sc: [1]f32 = undefined;
        try arena.copyOut(device, std.mem.sliceAsBytes(inter_neg0), .{ .va = binter_i8_d.va, .offset = binter_i8_d.offset, .size = bi });
        try arena.copyOut(device, std.mem.sliceAsBytes(inter_routed1), .{ .va = binter_i8_d.va, .offset = binter_i8_d.offset + bi, .size = bi });
        try arena.copyOut(device, std.mem.sliceAsBytes(&neg_sc), .{ .va = binter_sc_d.va, .offset = binter_sc_d.offset, .size = 4 });
        if (neg_sc[0] != 0.0) return error.VerificationFailed;
        for (inter_neg0) |v| if (v != 0) return error.VerificationFailed;
        if (std.mem.eql(i8, inter_eid0, inter_routed1)) return error.VerificationFailed;

        // output_accum parity vs CPU f64
        const brouted_init = try allocator.alloc(u16, 2 * bh);
        defer allocator.free(brouted_init);
        util.common.fillDetF16(brouted_init, 0x7777_8888, 0.04);
        try arena.copyIn(device, .{ .va = brouted_d.va, .offset = brouted_d.offset, .size = 2 * bh * 2 }, std.mem.sliceAsBytes(brouted_init));
        try launch(c, k_out_acc, .{ 1, bh / 512, 1 }, .{ 256, 1, 1 }, abi.Hix2Ds41TrellisOutputArgs{
            .routed_va = brouted_d.va,
            .shared_va = bshared_d.va,
            .weights_va = bwts_d.va,
            .down_svh_va = bdsvh_d.va,
            .out_va = bdelta_d.va,
            .m_tokens = 1,
            .hidden = bh,
            .top_k = 2,
            .has_shared = 1,
        });
        const got_acc_h = try allocator.alloc(u16, bh);
        defer allocator.free(got_acc_h);
        const ref_acc_f64 = try allocator.alloc(f64, bh);
        defer allocator.free(ref_acc_f64);
        try arena.copyOut(device, std.mem.sliceAsBytes(got_acc_h), .{ .va = bdelta_d.va, .offset = bdelta_d.offset, .size = bh * 2 });
        for (0..bh) |col| {
            var s: f64 = 0.0;
            for (0..2) |ki| s += @as(f64, bwts_h[ki]) * util.common.f16BitsToF64(brouted_init[ki * bh + col]);
            ref_acc_f64[col] = s;
        }
        for (0..(bh / 128)) |sub_b| fwhtInplaceF64(ref_acc_f64[sub_b * 128 ..][0..128]);
        for (0..bh) |col| ref_acc_f64[col] *= util.common.f16BitsToF64(bdsvh_h[col]);
        fwhtInplaceF64(ref_acc_f64);
        for (0..bh) |col| ref_acc_f64[col] += util.common.f16BitsToF64(bshared_h[col]);
        try report(out, "dsv41_trellismx_rdna_output_accum", util.common.compareF16VsF64(got_acc_h, ref_acc_f64), 2e-3);

        // AQL graph capture & replay (m=1 and m=6, FP16 KV and INT8 KV)
        const emitChain = struct {
            fn run(
                ctx: Ctx,
                graph_opt: ?*aql_graph.AqlGraph,
                m_cur: u32,
                use_kv_i8: bool,
                k_kvq: hal.KernelDesc,
                k_q: hal.KernelDesc,
                k_blk: hal.KernelDesc,
                k_in: hal.KernelDesc,
                k_grp: hal.KernelDesc,
                k_gv: hal.KernelDesc,
                k_int: hal.KernelDesc,
                k_acc: hal.KernelDesc,
                bx_va: u64,
                bsuh_va: u64,
                bdsvh_va: u64,
                bsvh_va: u64,
                bdsuh_va: u64,
                bsh_va: u64,
                bwts_va: u64,
                dw_va: u64,
                dsc_va: u64,
                d13_va: u64,
                d2_va: u64,
                l2_va: u64,
                l8_va: u64,
                r_va: u64,
                g_va: u64,
                nu_va: u64,
                kvi8_va: u64,
                dqi8_va: u64,
                dqsc_va: u64,
                dout_va: u64,
                bi8_va: u64,
                bsc_va: u64,
                bg_va: u64,
                bu_va: u64,
                ii8_va: u64,
                isc_va: u64,
                bro_va: u64,
                bde_va: u64,
            ) !void {
                const pairs_cur: u32 = m_cur * btk;
                const sub = struct {
                    fn go(cx: Ctx, go_opt: ?*aql_graph.AqlGraph, kd: hal.KernelDesc, grid: [3]u32, block: [3]u32, args: anytype) !void {
                        if (go_opt != null) {
                            try cx.device.submitKernelEx(cx.q, kd, grid, block, 0, std.mem.asBytes(&args), null, .{});
                        } else {
                            try launch(cx, kd, grid, block, args);
                        }
                    }
                }.go;
                if (use_kv_i8) {
                    try sub(ctx, graph_opt, k_kvq, .{ m_cur, (bh + 255) / 256, 1 }, .{ 256, 1, 1 }, abi.Hix2Ds41KvQuantI8G32Args{
                        .src_f16_va = bx_va,
                        .dst_i8_va = kvi8_va,
                        .n_rows = m_cur,
                        .head_dim = bh,
                        .src_stride = bh,
                        .pad0 = 0,
                    });
                }
                try sub(ctx, graph_opt, k_q, .{ m_cur, 1, 1 }, .{ 256, 1, 1 }, abi.Hix2Ds41QuantI8RowArgs{
                    .x_va = bx_va,
                    .out_i8_va = dqi8_va,
                    .out_sc_va = dqsc_va,
                    .n_rows = m_cur,
                    .k_cols = bh,
                    .x_stride = 0,
                    .pad0 = 0,
                });
                try sub(ctx, graph_opt, k_blk, .{ (bi + 3) / 4, 1, 1 }, .{ 128, 1, 1 }, abi.Hix2Ds41I8BlkGemvArgs{
                    .x_i8_va = dqi8_va,
                    .x_sc_va = dqsc_va,
                    .w_i8_va = dw_va,
                    .blk_sc_va = dsc_va,
                    .out_va = dout_va,
                    .m_tokens = m_cur,
                    .n_rows = bi,
                    .k_cols = bh,
                    .out_stride = bi,
                    .use_slc = 1,
                    .pad0 = 0,
                });
                try sub(ctx, graph_opt, k_in, .{ m_cur, 1, 1 }, .{ 256, 1, 1 }, abi.Hix2Ds41TrellisInputArgs{
                    .x_va = bx_va,
                    .suh_va = bsuh_va,
                    .out_i8_va = bi8_va,
                    .out_sc_va = bsc_va,
                    .m_tokens = m_cur,
                    .hidden = bh,
                });
                try sub(ctx, graph_opt, k_grp, .{ 1, 1, 1 }, .{ 64, 1, 1 }, abi.Hix2Qwen4MoeGroupSmallMArgs{
                    .router_ids_va = r_va,
                    .groups_va = g_va,
                    .num_uniq_va = nu_va,
                    .pairs = pairs_cur,
                    .top_k = btk,
                    .expert_mod = ne,
                    .pad = 2,
                });
                try sub(ctx, graph_opt, k_gv, .{ bi / 16, pairs_cur, 1 }, .{ 128, 1, 1 }, abi.Hix2Ds41TrellisGemvGroupedArgs{
                    .x_i8_va = bi8_va,
                    .x_sc_va = bsc_va,
                    .descs_va = d13_va,
                    .lut_e2m1_va = l2_va,
                    .lut_e4m3_va = l8_va,
                    .groups_va = g_va,
                    .num_uniq_va = nu_va,
                    .out_va = bg_va,
                    .out_stride = bi,
                    .x_is_pid = 0,
                    .use_slc = 1,
                    .pad0 = 0,
                });
                try sub(ctx, graph_opt, k_gv, .{ bi / 16, pairs_cur, 1 }, .{ 128, 1, 1 }, abi.Hix2Ds41TrellisGemvGroupedArgs{
                    .x_i8_va = bi8_va,
                    .x_sc_va = bsc_va,
                    .descs_va = d13_va,
                    .lut_e2m1_va = l2_va,
                    .lut_e4m3_va = l8_va,
                    .groups_va = g_va,
                    .num_uniq_va = nu_va,
                    .out_va = bu_va,
                    .out_stride = bi,
                    .x_is_pid = 0,
                    .use_slc = 1,
                    .pad0 = 0,
                });
                try sub(ctx, graph_opt, k_int, .{ pairs_cur, 1, 1 }, .{ 256, 1, 1 }, abi.Hix2Ds41TrellisInterArgs{
                    .gate_va = bg_va,
                    .up_va = bu_va,
                    .svh_interleaved_va = bsvh_va,
                    .down_suh_va = bdsuh_va,
                    .pre_signs_va = 0,
                    .post_signs_va = 0,
                    .router_ids_va = r_va,
                    .out_i8_va = ii8_va,
                    .out_sc_va = isc_va,
                    .pairs = pairs_cur,
                    .inter = bi,
                    .n_experts = ne,
                    .silu_limit = 10.0,
                });
                try sub(ctx, graph_opt, k_gv, .{ bh / 16, pairs_cur, 1 }, .{ 128, 1, 1 }, abi.Hix2Ds41TrellisGemvGroupedArgs{
                    .x_i8_va = ii8_va,
                    .x_sc_va = isc_va,
                    .descs_va = d2_va,
                    .lut_e2m1_va = l2_va,
                    .lut_e4m3_va = l8_va,
                    .groups_va = g_va,
                    .num_uniq_va = nu_va,
                    .out_va = bro_va,
                    .out_stride = bh,
                    .x_is_pid = 1,
                    .use_slc = 1,
                    .pad0 = 0,
                });
                try sub(ctx, graph_opt, k_acc, .{ m_cur, bh / 512, 1 }, .{ 256, 1, 1 }, abi.Hix2Ds41TrellisOutputArgs{
                    .routed_va = bro_va,
                    .shared_va = bsh_va,
                    .weights_va = bwts_va,
                    .down_svh_va = bdsvh_va,
                    .out_va = bde_va,
                    .m_tokens = m_cur,
                    .hidden = bh,
                    .top_k = btk,
                    .has_shared = 1,
                });
            }
        }.run;

        for ([_]u32{ 1, 6 }) |m_cur| {
            const pairs_cur = m_cur * btk;
            for ([_]bool{ false, true }) |use_kv_i8| {
                try emitChain(
                    c,
                    null,
                    m_cur,
                    use_kv_i8,
                    k_kv_quant_i8,
                    k_quant,
                    k_i8_blk_gemv,
                    k_in_b,
                    k_group_small_m,
                    k_gemv,
                    k_inter_b,
                    k_out_acc,
                    bx_d.va,
                    bsuh_d.va,
                    bdsvh_d.va,
                    bsvh_d.va,
                    bdsuh_d.va,
                    bshared_d.va,
                    bwts_d.va,
                    dense_w_d.va,
                    dense_sc_d.va,
                    descs_d.va,
                    w2_descs_d.va,
                    lut2_va,
                    lut8_va,
                    rids_d.va,
                    groups_d.va,
                    num_uniq_d.va,
                    kv_i8_d.va,
                    dq_i8_d.va,
                    dq_sc_d.va,
                    dense_out_d.va,
                    bout_i8_d.va,
                    bout_sc_d.va,
                    bgate_d.va,
                    bup_d.va,
                    binter_i8_d.va,
                    binter_sc_d.va,
                    brouted_d.va,
                    bdelta_d.va,
                );
                const e_dense = try allocator.alloc(u16, m_cur * bi);
                defer allocator.free(e_dense);
                const e_inter_i8 = try allocator.alloc(i8, pairs_cur * bi);
                defer allocator.free(e_inter_i8);
                const e_inter_sc = try allocator.alloc(f32, pairs_cur);
                defer allocator.free(e_inter_sc);
                const e_routed = try allocator.alloc(u16, pairs_cur * bh);
                defer allocator.free(e_routed);
                const e_delta = try allocator.alloc(u16, m_cur * bh);
                defer allocator.free(e_delta);
                const e_kvi8 = try allocator.alloc(u8, m_cur * kv_i8_rec_bytes);
                defer allocator.free(e_kvi8);
                try arena.copyOut(device, std.mem.sliceAsBytes(e_dense), .{ .va = dense_out_d.va, .offset = dense_out_d.offset, .size = m_cur * bi * 2 });
                try arena.copyOut(device, std.mem.sliceAsBytes(e_inter_i8), .{ .va = binter_i8_d.va, .offset = binter_i8_d.offset, .size = pairs_cur * bi });
                try arena.copyOut(device, std.mem.sliceAsBytes(e_inter_sc), .{ .va = binter_sc_d.va, .offset = binter_sc_d.offset, .size = pairs_cur * 4 });
                try arena.copyOut(device, std.mem.sliceAsBytes(e_routed), .{ .va = brouted_d.va, .offset = brouted_d.offset, .size = pairs_cur * bh * 2 });
                try arena.copyOut(device, std.mem.sliceAsBytes(e_delta), .{ .va = bdelta_d.va, .offset = bdelta_d.offset, .size = m_cur * bh * 2 });
                if (use_kv_i8) try arena.copyOut(device, e_kvi8, .{ .va = kv_i8_d.va, .offset = kv_i8_d.offset, .size = e_kvi8.len });

                var graph = try aql_graph.AqlGraph.init(allocator, device, 0, 64 * 1024);
                defer graph.deinit();
                try device.beginGraphCapture(c.q, &graph);
                try emitChain(
                    c,
                    &graph,
                    m_cur,
                    use_kv_i8,
                    k_kv_quant_i8,
                    k_quant,
                    k_i8_blk_gemv,
                    k_in_b,
                    k_group_small_m,
                    k_gemv,
                    k_inter_b,
                    k_out_acc,
                    bx_d.va,
                    bsuh_d.va,
                    bdsvh_d.va,
                    bsvh_d.va,
                    bdsuh_d.va,
                    bshared_d.va,
                    bwts_d.va,
                    dense_w_d.va,
                    dense_sc_d.va,
                    descs_d.va,
                    w2_descs_d.va,
                    lut2_va,
                    lut8_va,
                    rids_d.va,
                    groups_d.va,
                    num_uniq_d.va,
                    kv_i8_d.va,
                    dq_i8_d.va,
                    dq_sc_d.va,
                    dense_out_d.va,
                    bout_i8_d.va,
                    bout_sc_d.va,
                    bgate_d.va,
                    bup_d.va,
                    binter_i8_d.va,
                    binter_sc_d.va,
                    brouted_d.va,
                    bdelta_d.va,
                );
                try device.endGraphCapture(c.q);
                const g_ptrs = [_]*const aql_graph.AqlGraph{&graph};
                try aql_graph.validateMultiRankGraphsNonEmpty(&g_ptrs, true);

                try arena.zeroSlice(allocator, device, kv_i8_d);
                try arena.zeroSlice(allocator, device, dq_i8_d);
                try arena.zeroSlice(allocator, device, dq_sc_d);
                try arena.zeroSlice(allocator, device, dense_out_d);
                try arena.zeroSlice(allocator, device, bout_i8_d);
                try arena.zeroSlice(allocator, device, bout_sc_d);
                try arena.zeroSlice(allocator, device, bgate_d);
                try arena.zeroSlice(allocator, device, bup_d);
                try arena.zeroSlice(allocator, device, binter_i8_d);
                try arena.zeroSlice(allocator, device, binter_sc_d);
                try arena.zeroSlice(allocator, device, brouted_d);
                try arena.zeroSlice(allocator, device, bdelta_d);

                try device.replayGraph(c.q, &graph, c.sig);
                try device.waitSignal(c.q, c.sig, 10_000_000_000);

                const g_dense = try allocator.alloc(u16, m_cur * bi);
                defer allocator.free(g_dense);
                const g_inter_i8 = try allocator.alloc(i8, pairs_cur * bi);
                defer allocator.free(g_inter_i8);
                const g_inter_sc = try allocator.alloc(f32, pairs_cur);
                defer allocator.free(g_inter_sc);
                const g_routed = try allocator.alloc(u16, pairs_cur * bh);
                defer allocator.free(g_routed);
                const g_delta = try allocator.alloc(u16, m_cur * bh);
                defer allocator.free(g_delta);
                const g_kvi8 = try allocator.alloc(u8, m_cur * kv_i8_rec_bytes);
                defer allocator.free(g_kvi8);
                try arena.copyOut(device, std.mem.sliceAsBytes(g_dense), .{ .va = dense_out_d.va, .offset = dense_out_d.offset, .size = m_cur * bi * 2 });
                try arena.copyOut(device, std.mem.sliceAsBytes(g_inter_i8), .{ .va = binter_i8_d.va, .offset = binter_i8_d.offset, .size = pairs_cur * bi });
                try arena.copyOut(device, std.mem.sliceAsBytes(g_inter_sc), .{ .va = binter_sc_d.va, .offset = binter_sc_d.offset, .size = pairs_cur * 4 });
                try arena.copyOut(device, std.mem.sliceAsBytes(g_routed), .{ .va = brouted_d.va, .offset = brouted_d.offset, .size = pairs_cur * bh * 2 });
                try arena.copyOut(device, std.mem.sliceAsBytes(g_delta), .{ .va = bdelta_d.va, .offset = bdelta_d.offset, .size = m_cur * bh * 2 });
                if (use_kv_i8) try arena.copyOut(device, g_kvi8, .{ .va = kv_i8_d.va, .offset = kv_i8_d.offset, .size = g_kvi8.len });

                if (!std.mem.eql(u16, e_dense, g_dense)) return error.VerificationFailed;
                if (!std.mem.eql(i8, e_inter_i8, g_inter_i8)) return error.VerificationFailed;
                if (!std.mem.eql(f32, e_inter_sc, g_inter_sc)) return error.VerificationFailed;
                if (!std.mem.eql(u16, e_routed, g_routed)) return error.VerificationFailed;
                if (!std.mem.eql(u16, e_delta, g_delta)) return error.VerificationFailed;
                if (use_kv_i8 and !std.mem.eql(u8, e_kvi8, g_kvi8)) return error.VerificationFailed;
                try out.print("  [PASS] dsv41_trellismx_rdna_aql_graph m={d} kv={s} bit-exact (zero-eager ok)\n", .{ m_cur, if (use_kv_i8) "i8" else "f16" });
            }
        }
        try out.print("  [PASS] dsv41_trellismx_rdna boundary + output_accum parity (in_diff={e})\n", .{max_in_deq_diff});
    }
}

fn benchTrellisMxMetalGate3(
    allocator: std.mem.Allocator,
    io: std.Io,
    device: hal.DeviceHAL,
    q: hal.QueueHandle,
    sig: *hal.Signal,
    hsaco_dir: []const u8,
    k_moe_bucket: hal.KernelDesc,
    iters: u32,
    out: anytype,
) !void {
    const tm_mod = try device.loadHsacoFile(allocator, io, 0, hsaco_dir, "dsv41_trellismx.hsaco");
    const moe_mod = try device.loadHsacoFile(allocator, io, 0, hsaco_dir, "dsv41_moe.hsaco");
    const k_mk_chunks = try device.getKernel(moe_mod, "hix2_ds41_moe_make_chunks");
    const k_in = try device.getKernel(tm_mod, "hix2_ds41_trellismx_input_boundary_i8");
    const k_inter = try device.getKernel(tm_mod, "hix2_ds41_trellismx_inter_boundary_i8");
    const k_out_acc = try device.getKernel(tm_mod, "hix2_ds41_trellismx_output_accum");
    const k_gemv = try device.getKernel(tm_mod, "hix2_ds41_trellismx_gemv_grouped");
    const k_gemv_fast = try device.getKernel(tm_mod, "hix2_ds41_trellismx_gemv_fast");
    const k_gemv_m1_lut = try device.getKernel(tm_mod, "hix2_ds41_trellismx_gemv_m1_lut");
    const k_gemv_m1_2rt = try device.getKernel(tm_mod, "hix2_ds41_trellismx_gemv_m1_2rt");
    const k_gemv_2rt_loop = try device.getKernel(tm_mod, "hix2_ds41_trellismx_gemv_2rt_loop");
    const k_gemv_2rt_m4 = try device.getKernel(tm_mod, "hix2_ds41_trellismx_gemv_2rt_m4");
    const k_bm16 = try device.getKernel(tm_mod, "hix2_ds41_trellismx_moe_nax_bm16_bn64");
    const k_bm16_bk128 = try device.getKernel(tm_mod, "hix2_ds41_trellismx_moe_nax_bm16_bk128");
    const k_bm64 = try device.getKernel(tm_mod, "hix2_ds41_trellismx_moe_nax_bm64_bn128");
    const k_bk128 = try device.getKernel(tm_mod, "hix2_ds41_trellismx_moe_nax_bm64_bk128");
    const k_bk128_chk = try device.getKernel(tm_mod, "hix2_ds41_trellismx_moe_nax_bm64_bk128_chunked");
    const k_u32_chk = try device.getKernel(tm_mod, "hix2_ds41_trellismx_moe_nax_bm64_bk128_u32_chunked");

    var arena = try arena_mod.VramArena.init(device, 0, 2048 * 1024 * 1024, .device_cached);
    defer arena.deinit(device);

    const H: u32 = 5120;
    const I: u32 = 2304;
    const TK: u32 = 6;
    const NE: u32 = 48; // 48 distinct experts (>250 MB) to overflow M5U SLC cleanly
    const M_PF: u32 = 256;
    const PAIRS_PF: u32 = M_PF * TK;

    const luts = trellismx_mod.buildTrellisMxLuts();
    const lut2_va = (try arena.allocUpload(device, luts.e2m1CombinedBytes(), 256)).va;
    const lut8_va = (try arena.allocUpload(device, &luts.e4m3_u8, 256)).va;

    // Build 1 K2 and 1 K3 template per geometry, then clone across 48 distinct GPU buffers (44 K2 + 4 K3)
    const buildTemplate = struct {
        fn make(
            alloc: std.mem.Allocator,
            dev: hal.DeviceHAL,
            ar: *arena_mod.VramArena,
            r_tot: u32,
            k_tot: u32,
            rate: u8,
            bits: u32,
            seed: u32,
        ) !struct { raw: []u8, desc_tpl: abi.Hix2Ds41TrellisDesc } {
            const words_pt: u32 = 8 * bits;
            const n_tiles: usize = (@as(usize, r_tot) / 16) * (@as(usize, k_tot) / 16);
            const raw = try alloc.alloc(u8, n_tiles * words_pt * 4);
            errdefer alloc.free(raw);
            const raw_u32 = std.mem.bytesAsSlice(u32, raw);
            var s: u32 = seed;
            for (raw_u32) |*w| w.* = xs32(&s);

            const n_k32: usize = k_tot / 32;
            const exps = try alloc.alloc(u8, @as(usize, r_tot) * n_k32);
            defer alloc.free(exps);
            for (0..r_tot) |r| {
                const base_exp: u8 = @intCast(120 + (r % 5));
                for (0..n_k32) |c32| {
                    exps[r * n_k32 + c32] = base_exp + @as(u8, @intCast((r + c32) & 1));
                }
            }
            var enc = try trellismx_mod.encodeMatrixScales(alloc, exps, r_tot, n_k32, false);
            defer enc.deinit();
            const base_va = (try ar.allocUpload(dev, enc.scale_base, 256)).va;
            const meta_va = (try ar.allocUpload(dev, enc.scale_meta, 256)).va;
            const bp_va = (try ar.allocUpload(dev, std.mem.sliceAsBytes(enc.scale_bp), 256)).va;
            return .{
                .raw = raw,
                .desc_tpl = .{
                    .trellis_va = 0,
                    .scale_base_va = base_va,
                    .scale_meta_va = meta_va,
                    .scale_bp_va = bp_va,
                    .exc_row_off_va = 0,
                    .exc_col_va = 0,
                    .exc_exp_va = 0,
                    .r_total = r_tot,
                    .k_cols = k_tot,
                    .rate = rate,
                    .bits = bits,
                    .words_per_tile = words_pt,
                    .bp_words = enc.bp_words,
                    .flags = abi.HIX2_TRELLIS_FLAG_CSF,
                    .pad0 = 0,
                },
            };
        }
    };

    const tpl13_k2 = try buildTemplate.make(allocator, device, &arena, I, H, trellismx_mod.RATE_K2, 2, 0x1111_0001);
    defer allocator.free(tpl13_k2.raw);
    const tpl13_k3 = try buildTemplate.make(allocator, device, &arena, I, H, trellismx_mod.RATE_K3, 3, 0x1111_0003);
    defer allocator.free(tpl13_k3.raw);
    const tpl13_k4 = try buildTemplate.make(allocator, device, &arena, I, H, trellismx_mod.RATE_K4, 4, 0x1111_0004);
    defer allocator.free(tpl13_k4.raw);
    const tpl2_k2 = try buildTemplate.make(allocator, device, &arena, H, I, trellismx_mod.RATE_K2, 2, 0x2222_0001);
    defer allocator.free(tpl2_k2.raw);
    const tpl2_k3 = try buildTemplate.make(allocator, device, &arena, H, I, trellismx_mod.RATE_K3, 3, 0x2222_0003);
    defer allocator.free(tpl2_k3.raw);
    const tpl2_k4 = try buildTemplate.make(allocator, device, &arena, H, I, trellismx_mod.RATE_K4, 4, 0x2222_0004);
    defer allocator.free(tpl2_k4.raw);

    var w1_descs: [NE]abi.Hix2Ds41TrellisDesc = undefined;
    var w3_descs: [NE]abi.Hix2Ds41TrellisDesc = undefined;
    var w2_descs: [NE]abi.Hix2Ds41TrellisDesc = undefined;
    for (0..NE) |ei| {
        // Match FLARE-run rate distribution (~66.7% K2, 25% K3, 8.3% K4).
        const is_k4 = (ei % 12 == 11);
        const is_k3 = (!is_k4 and (ei % 4 == 3));
        const t13 = if (is_k4) tpl13_k4 else if (is_k3) tpl13_k3 else tpl13_k2;
        const t2 = if (is_k4) tpl2_k4 else if (is_k3) tpl2_k3 else tpl2_k2;
        w1_descs[ei] = t13.desc_tpl;
        w1_descs[ei].trellis_va = (try arena.allocUpload(device, t13.raw, 256)).va;
        w3_descs[ei] = t13.desc_tpl;
        w3_descs[ei].trellis_va = (try arena.allocUpload(device, t13.raw, 256)).va;
        w2_descs[ei] = t2.desc_tpl;
        w2_descs[ei].trellis_va = (try arena.allocUpload(device, t2.raw, 256)).va;
    }
    const w1_dva = (try arena.allocUpload(device, std.mem.sliceAsBytes(&w1_descs), 256)).va;
    const w3_dva = (try arena.allocUpload(device, std.mem.sliceAsBytes(&w3_descs), 256)).va;
    const w2_dva = (try arena.allocUpload(device, std.mem.sliceAsBytes(&w2_descs), 256)).va;

    const suh_d = try arena.alloc(H * 2, 256);
    const dsvh_d = try arena.alloc(H * 2, 256);
    const svh_d = try arena.alloc(NE * 2 * I * 2, 256);
    const dsuh_d = try arena.alloc(NE * I * 2, 256);
    const norm_d = try arena.alloc(M_PF * H * 2, 256);
    const shared_d = try arena.alloc(M_PF * H * 2, 256);
    const x_i8_d = try arena.alloc(PAIRS_PF * H, 256);
    const x_sc_d = try arena.alloc(PAIRS_PF * 4, 256);
    const gate_d = try arena.alloc(PAIRS_PF * I * 2, 256);
    const up_d = try arena.alloc(PAIRS_PF * I * 2, 256);
    const routed_d = try arena.alloc(PAIRS_PF * H * 2, 256);
    const delta_d = try arena.alloc(M_PF * H * 2, 256);
    const wts_d = try arena.alloc(PAIRS_PF * 4, 256);
    const ae_d = try arena.alloc(NE * 4, 256);
    const ao_d = try arena.alloc(NE * 8, 256);
    const sp_d = try arena.alloc(PAIRS_PF * 4, 256);

    try arena.zeroSlice(allocator, device, suh_d);
    try arena.zeroSlice(allocator, device, dsvh_d);
    try arena.zeroSlice(allocator, device, svh_d);
    try arena.zeroSlice(allocator, device, dsuh_d);
    try arena.zeroSlice(allocator, device, norm_d);
    try arena.zeroSlice(allocator, device, x_sc_d);
    try arena.zeroSlice(allocator, device, wts_d);

    const rids_h = try allocator.alloc(i32, PAIRS_PF);
    defer allocator.free(rids_h);
    for (0..M_PF) |mi| {
        for (0..TK) |ti| rids_h[mi * TK + ti] = @intCast((mi * 7 + ti * 7) % NE);
    }
    const rids_d = try arena.allocUpload(device, std.mem.sliceAsBytes(rids_h), 256);

    const runStep = struct {
        fn timeMoE(
            io_v: std.Io,
            dev: hal.DeviceHAL,
            qh: hal.QueueHandle,
            sg: *hal.Signal,
            k_bkt: hal.KernelDesc,
            kin: hal.KernelDesc,
            kint: hal.KernelDesc,
            kout: hal.KernelDesc,
            kproj: hal.KernelDesc,
            m_tok: u32,
            n_blk13: u32,
            n_blk2: u32,
            tg_b: [3]u32,
            rids_va: u64,
            ae_va: u64,
            ao_va: u64,
            sp_va: u64,
            suh_va: u64,
            dsvh_va: u64,
            svh_va: u64,
            dsuh_va: u64,
            norm_va: u64,
            shared_va: u64,
            xi8_va: u64,
            xsc_va: u64,
            g_va: u64,
            u_va: u64,
            rt_va: u64,
            dl_va: u64,
            wt_va: u64,
            w1_va: u64,
            w3_va: u64,
            w2_va: u64,
            l2_va: u64,
            l8_va: u64,
            n_it: u32,
        ) !struct { in_ms: f64, p13_ms: f64, int_ms: f64, p2_ms: f64, out_ms: f64, tot_ms: f64 } {
            const prs: u32 = m_tok * 6;
            const max_u: u32 = @min(prs, 48);
            const a_in = abi.Hix2Ds41TrellisInputArgs{ .x_va = norm_va, .suh_va = suh_va, .out_i8_va = xi8_va, .out_sc_va = xsc_va, .m_tokens = m_tok, .hidden = 5120 };
            const a_bkt = abi.Hix2Ds41MoeBucketArgs{ .eids_va = rids_va, .active_eids_va = ae_va, .active_offs_va = ao_va, .sorted_pairs_va = sp_va, .pairs = prs, .n_experts = 48 };
            const a_w1 = abi.Hix2Ds41TrellisMoeBucketArgs{ .x_i8_va = xi8_va, .x_sc_va = xsc_va, .descs_va = w1_va, .lut_e2m1_va = l2_va, .lut_e4m3_va = l8_va, .active_eids_va = ae_va, .active_offs_va = ao_va, .sorted_pairs_va = sp_va, .out_va = g_va, .max_active_u = max_u, .out_stride = 2304, .expert_mod = 48, .x_src_div = 6, .x_is_pid = 0, .use_slc = 0 };
            var a_w3 = a_w1;
            a_w3.descs_va = w3_va;
            a_w3.out_va = u_va;
            const a_int = abi.Hix2Ds41TrellisInterArgs{ .gate_va = g_va, .up_va = u_va, .svh_interleaved_va = svh_va, .down_suh_va = dsuh_va, .pre_signs_va = 0, .post_signs_va = 0, .router_ids_va = rids_va, .out_i8_va = xi8_va, .out_sc_va = xsc_va, .pairs = prs, .inter = 2304, .n_experts = 48, .silu_limit = 10.0 };
            const a_w2 = abi.Hix2Ds41TrellisMoeBucketArgs{ .x_i8_va = xi8_va, .x_sc_va = xsc_va, .descs_va = w2_va, .lut_e2m1_va = l2_va, .lut_e4m3_va = l8_va, .active_eids_va = ae_va, .active_offs_va = ao_va, .sorted_pairs_va = sp_va, .out_va = rt_va, .max_active_u = max_u, .out_stride = 5120, .expert_mod = 48, .x_src_div = 1, .x_is_pid = 1, .use_slc = 0 };
            const a_out = abi.Hix2Ds41TrellisOutputArgs{ .routed_va = rt_va, .shared_va = shared_va, .weights_va = wt_va, .down_svh_va = dsvh_va, .out_va = dl_va, .m_tokens = m_tok, .hidden = 5120, .top_k = 6, .has_shared = 1 };

            try dev.submitKernel(qh, k_bkt, .{ 1, 1, 1 }, .{ 256, 1, 1 }, 0, std.mem.asBytes(&a_bkt), sg);
            try dev.waitSignal(qh, sg, 5_000_000_000);
            for (0..4) |_| {
                try dev.submitKernelEx(qh, kin, .{ m_tok, 1, 1 }, .{ 256, 1, 1 }, 0, std.mem.asBytes(&a_in), null, .{ .flush_doorbell = false });
                try dev.submitKernelEx(qh, kproj, .{ n_blk13, max_u, 1 }, tg_b, 0, std.mem.asBytes(&a_w1), null, .{ .flush_doorbell = false });
                try dev.submitKernelEx(qh, kproj, .{ n_blk13, max_u, 1 }, tg_b, 0, std.mem.asBytes(&a_w3), null, .{ .flush_doorbell = false });
                try dev.submitKernelEx(qh, kint, .{ prs, 1, 1 }, .{ 256, 1, 1 }, 0, std.mem.asBytes(&a_int), null, .{ .flush_doorbell = false });
                try dev.submitKernelEx(qh, kproj, .{ n_blk2, max_u, 1 }, tg_b, 0, std.mem.asBytes(&a_w2), null, .{ .flush_doorbell = false });
                try dev.submitKernelEx(qh, kout, .{ m_tok, 5120 / 512, 1 }, .{ 256, 1, 1 }, 0, std.mem.asBytes(&a_out), null, .{ .flush_doorbell = false });
            }
            try dev.submitBarrier(qh, &.{}, sg);
            try dev.waitSignal(qh, sg, 5_000_000_000);
            const t_in = std.Io.Timestamp.now(io_v, .awake);
            for (0..n_it) |_| {
                try dev.submitKernelEx(qh, kin, .{ m_tok, 1, 1 }, .{ 256, 1, 1 }, 0, std.mem.asBytes(&a_in), null, .{ .flush_doorbell = false });
            }
            try dev.submitBarrier(qh, &.{}, sg);
            try dev.waitSignal(qh, sg, 5_000_000_000);
            const in_ms = @as(f64, @floatFromInt(t_in.durationTo(std.Io.Timestamp.now(io_v, .awake)).nanoseconds)) / (1.0e6 * @as(f64, @floatFromInt(n_it)));

            const t_p13 = std.Io.Timestamp.now(io_v, .awake);
            for (0..n_it) |_| {
                try dev.submitKernelEx(qh, kproj, .{ n_blk13, max_u, 1 }, tg_b, 0, std.mem.asBytes(&a_w1), null, .{ .flush_doorbell = false });
                try dev.submitKernelEx(qh, kproj, .{ n_blk13, max_u, 1 }, tg_b, 0, std.mem.asBytes(&a_w3), null, .{ .flush_doorbell = false });
            }
            try dev.submitBarrier(qh, &.{}, sg);
            try dev.waitSignal(qh, sg, 5_000_000_000);
            const p13_ms = @as(f64, @floatFromInt(t_p13.durationTo(std.Io.Timestamp.now(io_v, .awake)).nanoseconds)) / (1.0e6 * @as(f64, @floatFromInt(n_it)));

            const t_int = std.Io.Timestamp.now(io_v, .awake);
            for (0..n_it) |_| {
                try dev.submitKernelEx(qh, kint, .{ prs, 1, 1 }, .{ 256, 1, 1 }, 0, std.mem.asBytes(&a_int), null, .{ .flush_doorbell = false });
            }
            try dev.submitBarrier(qh, &.{}, sg);
            try dev.waitSignal(qh, sg, 5_000_000_000);
            const int_ms = @as(f64, @floatFromInt(t_int.durationTo(std.Io.Timestamp.now(io_v, .awake)).nanoseconds)) / (1.0e6 * @as(f64, @floatFromInt(n_it)));

            const t_p2 = std.Io.Timestamp.now(io_v, .awake);
            for (0..n_it) |_| {
                try dev.submitKernelEx(qh, kproj, .{ n_blk2, max_u, 1 }, tg_b, 0, std.mem.asBytes(&a_w2), null, .{ .flush_doorbell = false });
            }
            try dev.submitBarrier(qh, &.{}, sg);
            try dev.waitSignal(qh, sg, 5_000_000_000);
            const p2_ms = @as(f64, @floatFromInt(t_p2.durationTo(std.Io.Timestamp.now(io_v, .awake)).nanoseconds)) / (1.0e6 * @as(f64, @floatFromInt(n_it)));

            const t_out = std.Io.Timestamp.now(io_v, .awake);
            for (0..n_it) |_| {
                try dev.submitKernelEx(qh, kout, .{ m_tok, 5120 / 512, 1 }, .{ 256, 1, 1 }, 0, std.mem.asBytes(&a_out), null, .{ .flush_doorbell = false });
            }
            try dev.submitBarrier(qh, &.{}, sg);
            try dev.waitSignal(qh, sg, 5_000_000_000);
            const out_ms = @as(f64, @floatFromInt(t_out.durationTo(std.Io.Timestamp.now(io_v, .awake)).nanoseconds)) / (1.0e6 * @as(f64, @floatFromInt(n_it)));

            const t_tot = std.Io.Timestamp.now(io_v, .awake);
            for (0..n_it) |_| {
                try dev.submitKernelEx(qh, kin, .{ m_tok, 1, 1 }, .{ 256, 1, 1 }, 0, std.mem.asBytes(&a_in), null, .{ .flush_doorbell = false });
                try dev.submitKernelEx(qh, k_bkt, .{ 1, 1, 1 }, .{ 256, 1, 1 }, 0, std.mem.asBytes(&a_bkt), null, .{ .flush_doorbell = false });
                try dev.submitKernelEx(qh, kproj, .{ n_blk13, max_u, 1 }, tg_b, 0, std.mem.asBytes(&a_w1), null, .{ .flush_doorbell = false });
                try dev.submitKernelEx(qh, kproj, .{ n_blk13, max_u, 1 }, tg_b, 0, std.mem.asBytes(&a_w3), null, .{ .flush_doorbell = false });
                try dev.submitKernelEx(qh, kint, .{ prs, 1, 1 }, .{ 256, 1, 1 }, 0, std.mem.asBytes(&a_int), null, .{ .flush_doorbell = false });
                try dev.submitKernelEx(qh, kproj, .{ n_blk2, max_u, 1 }, tg_b, 0, std.mem.asBytes(&a_w2), null, .{ .flush_doorbell = false });
                try dev.submitKernelEx(qh, kout, .{ m_tok, 5120 / 512, 1 }, .{ 256, 1, 1 }, 0, std.mem.asBytes(&a_out), null, .{ .flush_doorbell = false });
            }
            try dev.submitBarrier(qh, &.{}, sg);
            try dev.waitSignal(qh, sg, 5_000_000_000);
            const tot_ms = @as(f64, @floatFromInt(t_tot.durationTo(std.Io.Timestamp.now(io_v, .awake)).nanoseconds)) / (1.0e6 * @as(f64, @floatFromInt(n_it)));
            return .{ .in_ms = in_ms, .p13_ms = p13_ms, .int_ms = int_ms, .p2_ms = p2_ms, .out_ms = out_ms, .tot_ms = tot_ms };
        }
    };

    const m1_gv = try runStep.timeMoE(io, device, q, sig, k_moe_bucket, k_in, k_inter, k_out_acc, k_gemv, 1, I / 16, H / 16, .{ 128, 1, 1 }, rids_d.va, ae_d.va, ao_d.va, sp_d.va, suh_d.va, dsvh_d.va, svh_d.va, dsuh_d.va, norm_d.va, shared_d.va, x_i8_d.va, x_sc_d.va, gate_d.va, up_d.va, routed_d.va, delta_d.va, wts_d.va, w1_dva, w3_dva, w2_dva, lut2_va, lut8_va, iters);
    const m1_fast = try runStep.timeMoE(io, device, q, sig, k_moe_bucket, k_in, k_inter, k_out_acc, k_gemv_fast, 1, I / 16, H / 16, .{ 256, 1, 1 }, rids_d.va, ae_d.va, ao_d.va, sp_d.va, suh_d.va, dsvh_d.va, svh_d.va, dsuh_d.va, norm_d.va, shared_d.va, x_i8_d.va, x_sc_d.va, gate_d.va, up_d.va, routed_d.va, delta_d.va, wts_d.va, w1_dva, w3_dva, w2_dva, lut2_va, lut8_va, iters);
    const m1_clut = try runStep.timeMoE(io, device, q, sig, k_moe_bucket, k_in, k_inter, k_out_acc, k_gemv_m1_lut, 1, I / 16, H / 16, .{ 128, 1, 1 }, rids_d.va, ae_d.va, ao_d.va, sp_d.va, suh_d.va, dsvh_d.va, svh_d.va, dsuh_d.va, norm_d.va, shared_d.va, x_i8_d.va, x_sc_d.va, gate_d.va, up_d.va, routed_d.va, delta_d.va, wts_d.va, w1_dva, w3_dva, w2_dva, lut2_va, lut8_va, iters);
    const m1_2rt = try runStep.timeMoE(io, device, q, sig, k_moe_bucket, k_in, k_inter, k_out_acc, k_gemv_m1_2rt, 1, (I / 16 + 1) / 2, (H / 16 + 1) / 2, .{ 128, 1, 1 }, rids_d.va, ae_d.va, ao_d.va, sp_d.va, suh_d.va, dsvh_d.va, svh_d.va, dsuh_d.va, norm_d.va, shared_d.va, x_i8_d.va, x_sc_d.va, gate_d.va, up_d.va, routed_d.va, delta_d.va, wts_d.va, w1_dva, w3_dva, w2_dva, lut2_va, lut8_va, iters);
    const m1_m4 = try runStep.timeMoE(io, device, q, sig, k_moe_bucket, k_in, k_inter, k_out_acc, k_gemv_2rt_m4, 1, (I / 16 + 1) / 2, (H / 16 + 1) / 2, .{ 128, 1, 1 }, rids_d.va, ae_d.va, ao_d.va, sp_d.va, suh_d.va, dsvh_d.va, svh_d.va, dsuh_d.va, norm_d.va, shared_d.va, x_i8_d.va, x_sc_d.va, gate_d.va, up_d.va, routed_d.va, delta_d.va, wts_d.va, w1_dva, w3_dva, w2_dva, lut2_va, lut8_va, iters);
    const m6_bm16 = try runStep.timeMoE(io, device, q, sig, k_moe_bucket, k_in, k_inter, k_out_acc, k_bm16, 6, (I + 63) / 64, (H + 63) / 64, .{ 128, 1, 1 }, rids_d.va, ae_d.va, ao_d.va, sp_d.va, suh_d.va, dsvh_d.va, svh_d.va, dsuh_d.va, norm_d.va, shared_d.va, x_i8_d.va, x_sc_d.va, gate_d.va, up_d.va, routed_d.va, delta_d.va, wts_d.va, w1_dva, w3_dva, w2_dva, lut2_va, lut8_va, iters);
    const m6_bk128 = try runStep.timeMoE(io, device, q, sig, k_moe_bucket, k_in, k_inter, k_out_acc, k_bm16_bk128, 6, (I + 63) / 64, (H + 63) / 64, .{ 256, 1, 1 }, rids_d.va, ae_d.va, ao_d.va, sp_d.va, suh_d.va, dsvh_d.va, svh_d.va, dsuh_d.va, norm_d.va, shared_d.va, x_i8_d.va, x_sc_d.va, gate_d.va, up_d.va, routed_d.va, delta_d.va, wts_d.va, w1_dva, w3_dva, w2_dva, lut2_va, lut8_va, iters);
    const m6_gv = try runStep.timeMoE(io, device, q, sig, k_moe_bucket, k_in, k_inter, k_out_acc, k_gemv, 6, I / 16, H / 16, .{ 128, 1, 1 }, rids_d.va, ae_d.va, ao_d.va, sp_d.va, suh_d.va, dsvh_d.va, svh_d.va, dsuh_d.va, norm_d.va, shared_d.va, x_i8_d.va, x_sc_d.va, gate_d.va, up_d.va, routed_d.va, delta_d.va, wts_d.va, w1_dva, w3_dva, w2_dva, lut2_va, lut8_va, iters);
    const m6_fast = try runStep.timeMoE(io, device, q, sig, k_moe_bucket, k_in, k_inter, k_out_acc, k_gemv_fast, 6, I / 16, H / 16, .{ 256, 1, 1 }, rids_d.va, ae_d.va, ao_d.va, sp_d.va, suh_d.va, dsvh_d.va, svh_d.va, dsuh_d.va, norm_d.va, shared_d.va, x_i8_d.va, x_sc_d.va, gate_d.va, up_d.va, routed_d.va, delta_d.va, wts_d.va, w1_dva, w3_dva, w2_dva, lut2_va, lut8_va, iters);
    // Realistic 34-unique (32 cnt=1, 2 cnt=2) m=6 router ids matching E=384 top-6 verify
    var rids_real6: [6 * TK]i32 = undefined;
    for (0..6 * TK) |pi| {
        rids_real6[pi] = if (pi < 4) @intCast(pi & 1) else @intCast((pi + 3) % NE);
    }
    const rids_real6_d = try arena.allocUpload(device, std.mem.sliceAsBytes(&rids_real6), 256);
    const bkt_r6 = abi.Hix2Ds41MoeBucketArgs{ .eids_va = rids_real6_d.va, .active_eids_va = ae_d.va, .active_offs_va = ao_d.va, .sorted_pairs_va = sp_d.va, .pairs = 6 * TK, .n_experts = NE };
    try device.submitKernelEx(q, k_moe_bucket, .{ 1, 1, 1 }, .{ 256, 1, 1 }, 0, std.mem.asBytes(&bkt_r6), null, .{ .flush_doorbell = false });
    try device.submitBarrier(q, &.{}, sig);
    try device.waitSignal(q, sig, 5_000_000_000);
    var mb_r6_13 = abi.Hix2Ds41TrellisMoeBucketArgs{ .x_i8_va = x_i8_d.va, .x_sc_va = x_sc_d.va, .descs_va = w1_dva, .lut_e2m1_va = lut2_va, .lut_e4m3_va = lut8_va, .active_eids_va = ae_d.va, .active_offs_va = ao_d.va, .sorted_pairs_va = sp_d.va, .out_va = gate_d.va, .max_active_u = 6 * TK, .out_stride = I, .expert_mod = NE, .x_src_div = TK, .x_is_pid = 0, .use_slc = 0 };
    const mb_r6_2 = abi.Hix2Ds41TrellisMoeBucketArgs{ .x_i8_va = x_i8_d.va, .x_sc_va = x_sc_d.va, .descs_va = w2_dva, .lut_e2m1_va = lut2_va, .lut_e4m3_va = lut8_va, .active_eids_va = ae_d.va, .active_offs_va = ao_d.va, .sorted_pairs_va = sp_d.va, .out_va = routed_d.va, .max_active_u = 6 * TK, .out_stride = H, .expert_mod = NE, .x_src_div = 1, .x_is_pid = 1, .use_slc = 0 };
    const t_r6_bm = std.Io.Timestamp.now(io, .awake);
    for (0..iters) |_| {
        mb_r6_13.descs_va = w1_dva;
        mb_r6_13.out_va = gate_d.va;
        try device.submitKernelEx(q, k_bm16, .{ (I + 63) / 64, 6 * TK, 1 }, .{ 128, 1, 1 }, 0, std.mem.asBytes(&mb_r6_13), null, .{ .flush_doorbell = false });
        mb_r6_13.descs_va = w3_dva;
        mb_r6_13.out_va = up_d.va;
        try device.submitKernelEx(q, k_bm16, .{ (I + 63) / 64, 6 * TK, 1 }, .{ 128, 1, 1 }, 0, std.mem.asBytes(&mb_r6_13), null, .{ .flush_doorbell = false });
        try device.submitKernelEx(q, k_bm16, .{ (H + 63) / 64, 6 * TK, 1 }, .{ 128, 1, 1 }, 0, std.mem.asBytes(&mb_r6_2), null, .{ .flush_doorbell = false });
    }
    try device.submitBarrier(q, &.{}, sig);
    try device.waitSignal(q, sig, 5_000_000_000);
    const r6_bm_ms = @as(f64, @floatFromInt(t_r6_bm.durationTo(std.Io.Timestamp.now(io, .awake)).nanoseconds)) / (1.0e6 * @as(f64, @floatFromInt(iters)));

    const t_r6_gv = std.Io.Timestamp.now(io, .awake);
    for (0..iters) |_| {
        mb_r6_13.descs_va = w1_dva;
        mb_r6_13.out_va = gate_d.va;
        try device.submitKernelEx(q, k_gemv_fast, .{ I / 16, 6 * TK, 1 }, .{ 256, 1, 1 }, 0, std.mem.asBytes(&mb_r6_13), null, .{ .flush_doorbell = false });
        mb_r6_13.descs_va = w3_dva;
        mb_r6_13.out_va = up_d.va;
        try device.submitKernelEx(q, k_gemv_fast, .{ I / 16, 6 * TK, 1 }, .{ 256, 1, 1 }, 0, std.mem.asBytes(&mb_r6_13), null, .{ .flush_doorbell = false });
        try device.submitKernelEx(q, k_gemv_fast, .{ H / 16, 6 * TK, 1 }, .{ 256, 1, 1 }, 0, std.mem.asBytes(&mb_r6_2), null, .{ .flush_doorbell = false });
    }
    try device.submitBarrier(q, &.{}, sig);
    try device.waitSignal(q, sig, 5_000_000_000);
    const r6_gv_ms = @as(f64, @floatFromInt(t_r6_gv.durationTo(std.Io.Timestamp.now(io, .awake)).nanoseconds)) / (1.0e6 * @as(f64, @floatFromInt(iters)));
    _ = r6_gv_ms;

    const t_r6_lp = std.Io.Timestamp.now(io, .awake);
    for (0..iters) |_| {
        mb_r6_13.descs_va = w1_dva;
        mb_r6_13.out_va = gate_d.va;
        try device.submitKernelEx(q, k_gemv_2rt_loop, .{ (I / 16 + 1) / 2, 6 * TK, 1 }, .{ 128, 1, 1 }, 0, std.mem.asBytes(&mb_r6_13), null, .{ .flush_doorbell = false });
        mb_r6_13.descs_va = w3_dva;
        mb_r6_13.out_va = up_d.va;
        try device.submitKernelEx(q, k_gemv_2rt_loop, .{ (I / 16 + 1) / 2, 6 * TK, 1 }, .{ 128, 1, 1 }, 0, std.mem.asBytes(&mb_r6_13), null, .{ .flush_doorbell = false });
        try device.submitKernelEx(q, k_gemv_2rt_loop, .{ (H / 16 + 1) / 2, 6 * TK, 1 }, .{ 128, 1, 1 }, 0, std.mem.asBytes(&mb_r6_2), null, .{ .flush_doorbell = false });
    }
    try device.submitBarrier(q, &.{}, sig);
    try device.waitSignal(q, sig, 5_000_000_000);
    const r6_lp_ms = @as(f64, @floatFromInt(t_r6_lp.durationTo(std.Io.Timestamp.now(io, .awake)).nanoseconds)) / (1.0e6 * @as(f64, @floatFromInt(iters)));

    const t_r6_m4 = std.Io.Timestamp.now(io, .awake);
    for (0..iters) |_| {
        mb_r6_13.descs_va = w1_dva;
        mb_r6_13.out_va = gate_d.va;
        try device.submitKernelEx(q, k_gemv_2rt_m4, .{ (I / 16 + 1) / 2, 6 * TK, 1 }, .{ 128, 1, 1 }, 0, std.mem.asBytes(&mb_r6_13), null, .{ .flush_doorbell = false });
        mb_r6_13.descs_va = w3_dva;
        mb_r6_13.out_va = up_d.va;
        try device.submitKernelEx(q, k_gemv_2rt_m4, .{ (I / 16 + 1) / 2, 6 * TK, 1 }, .{ 128, 1, 1 }, 0, std.mem.asBytes(&mb_r6_13), null, .{ .flush_doorbell = false });
        try device.submitKernelEx(q, k_gemv_2rt_m4, .{ (H / 16 + 1) / 2, 6 * TK, 1 }, .{ 128, 1, 1 }, 0, std.mem.asBytes(&mb_r6_2), null, .{ .flush_doorbell = false });
    }
    try device.submitBarrier(q, &.{}, sig);
    try device.waitSignal(q, sig, 5_000_000_000);
    const r6_m4_ms = @as(f64, @floatFromInt(t_r6_m4.durationTo(std.Io.Timestamp.now(io, .awake)).nanoseconds)) / (1.0e6 * @as(f64, @floatFromInt(iters)));

    try out.print(
        "  TRELLISMX_M6_REAL34u:   bm16={d:.3}ms | 2rt_lp={d:.3}ms (40L={d:.2}) | 2rt_m4={d:.3}ms (40L={d:.2})\n",
        .{ r6_bm_ms, r6_lp_ms, r6_lp_ms * 40.0, r6_m4_ms, r6_m4_ms * 40.0 },
    );

    const m256_bm128 = try runStep.timeMoE(io, device, q, sig, k_moe_bucket, k_in, k_inter, k_out_acc, k_bm64, M_PF, (I + 127) / 128, (H + 127) / 128, .{ 256, 1, 1 }, rids_d.va, ae_d.va, ao_d.va, sp_d.va, suh_d.va, dsvh_d.va, svh_d.va, dsuh_d.va, norm_d.va, shared_d.va, x_i8_d.va, x_sc_d.va, gate_d.va, up_d.va, routed_d.va, delta_d.va, wts_d.va, w1_dva, w3_dva, w2_dva, lut2_va, lut8_va, @max(1, iters / 4));
    const m256_bk128 = try runStep.timeMoE(io, device, q, sig, k_moe_bucket, k_in, k_inter, k_out_acc, k_bk128, M_PF, (I + 63) / 64, (H + 63) / 64, .{ 256, 1, 1 }, rids_d.va, ae_d.va, ao_d.va, sp_d.va, suh_d.va, dsvh_d.va, svh_d.va, dsuh_d.va, norm_d.va, shared_d.va, x_i8_d.va, x_sc_d.va, gate_d.va, up_d.va, routed_d.va, delta_d.va, wts_d.va, w1_dva, w3_dva, w2_dva, lut2_va, lut8_va, @max(1, iters / 4));

    try out.print(
        "  TRELLISMX_M1_MOE (ms):   in={d:.3} w13={d:.3} int={d:.3} w2={d:.3} out={d:.3} | 1L={d:.3}ms (40L={d:.2}ms)\n" ++
            "  TRELLISMX_M1_FAST (ms):  in={d:.3} w13={d:.3} int={d:.3} w2={d:.3} out={d:.3} | 1L={d:.3}ms (40L={d:.2}ms)\n" ++
            "  TRELLISMX_M1_CLUT (ms):  in={d:.3} w13={d:.3} int={d:.3} w2={d:.3} out={d:.3} | 1L={d:.3}ms (40L={d:.2}ms)\n",
        .{
            m1_gv.in_ms,   m1_gv.p13_ms,   m1_gv.int_ms,   m1_gv.p2_ms,   m1_gv.out_ms,   m1_gv.tot_ms,   m1_gv.tot_ms * 40.0,
            m1_fast.in_ms, m1_fast.p13_ms, m1_fast.int_ms, m1_fast.p2_ms, m1_fast.out_ms, m1_fast.tot_ms, m1_fast.tot_ms * 40.0,
            m1_clut.in_ms, m1_clut.p13_ms, m1_clut.int_ms, m1_clut.p2_ms, m1_clut.out_ms, m1_clut.tot_ms, m1_clut.tot_ms * 40.0,
        },
    );
    try out.print(
        "  TRELLISMX_M1_2RT (ms):   in={d:.3} w13={d:.3} int={d:.3} w2={d:.3} out={d:.3} | 1L={d:.3}ms (40L={d:.2}ms)\n" ++
            "  TRELLISMX_M1_M4 (ms):    in={d:.3} w13={d:.3} int={d:.3} w2={d:.3} out={d:.3} | 1L={d:.3}ms (40L={d:.2}ms)\n",
        .{
            m1_2rt.in_ms, m1_2rt.p13_ms, m1_2rt.int_ms, m1_2rt.p2_ms, m1_2rt.out_ms, m1_2rt.tot_ms, m1_2rt.tot_ms * 40.0,
            m1_m4.in_ms,  m1_m4.p13_ms,  m1_m4.int_ms,  m1_m4.p2_ms,  m1_m4.out_ms,  m1_m4.tot_ms,  m1_m4.tot_ms * 40.0,
        },
    );
    try out.print(
        "  TRELLISMX_M6_BM16 (ms): in={d:.3} w13={d:.3} int={d:.3} w2={d:.3} out={d:.3} | 1L={d:.3}ms (40L={d:.2}ms)\n",
        .{ m6_bm16.in_ms, m6_bm16.p13_ms, m6_bm16.int_ms, m6_bm16.p2_ms, m6_bm16.out_ms, m6_bm16.tot_ms, m6_bm16.tot_ms * 40.0 },
    );
    try out.print(
        "  TRELLISMX_M6_BK128 (ms): in={d:.3} w13={d:.3} int={d:.3} w2={d:.3} out={d:.3} | 1L={d:.3}ms (40L={d:.2}ms)\n" ++
            "  TRELLISMX_M6_GEMV (ms): in={d:.3} w13={d:.3} int={d:.3} w2={d:.3} out={d:.3} | 1L={d:.3}ms (40L={d:.2}ms)\n" ++
            "  TRELLISMX_M6_FAST (ms): in={d:.3} w13={d:.3} int={d:.3} w2={d:.3} out={d:.3} | 1L={d:.3}ms (40L={d:.2}ms)\n",
        .{
            m6_bk128.in_ms, m6_bk128.p13_ms, m6_bk128.int_ms, m6_bk128.p2_ms, m6_bk128.out_ms, m6_bk128.tot_ms, m6_bk128.tot_ms * 40.0,
            m6_gv.in_ms,    m6_gv.p13_ms,    m6_gv.int_ms,    m6_gv.p2_ms,    m6_gv.out_ms,    m6_gv.tot_ms,    m6_gv.tot_ms * 40.0,
            m6_fast.in_ms,  m6_fast.p13_ms,  m6_fast.int_ms,  m6_fast.p2_ms,  m6_fast.out_ms,  m6_fast.tot_ms,  m6_fast.tot_ms * 40.0,
        },
    );
    try out.print(
        "  TRELLISMX_PF_M256 (ms): bm64_bn128={d:.2} (w13={d:.2} w2={d:.2} int={d:.2}) | bm64_bk128={d:.2} (w13={d:.2} w2={d:.2})\n",
        .{
            m256_bm128.tot_ms, m256_bm128.p13_ms, m256_bm128.p2_ms, m256_bm128.int_ms,
            m256_bk128.tot_ms, m256_bk128.p13_ms, m256_bk128.p2_ms,
        },
    );

    // 4K skewed MoE prefill Gate 3 benchmark (4 hot experts get 40% of pairs -> ~2457 pairs/hot expert)
    {
        const m4k: u32 = 4096;
        const p4k: u32 = m4k * TK;
        const max_chunks_4k: u32 = NE + p4k / 64;
        const r4k_h = try allocator.alloc(i32, p4k);
        defer allocator.free(r4k_h);
        for (0..m4k) |mi| {
            for (0..TK) |ti| {
                const idx = mi * TK + ti;
                r4k_h[idx] = if ((idx % 10) < 4) @intCast(idx % 4) else @intCast(4 + ((mi * 7 + ti * 11) % (NE - 4)));
            }
        }
        const r4k_d = try arena.allocUpload(device, std.mem.sliceAsBytes(r4k_h), 256);
        const norm4k_d = try arena.alloc(m4k * H * 2, 256);
        const xi8_4k_d = try arena.alloc(p4k * H, 256);
        const xsc_4k_d = try arena.alloc(p4k * 4, 256);
        const gate4k_d = try arena.alloc(p4k * I * 2, 256);
        const up4k_d = try arena.alloc(p4k * I * 2, 256);
        const rt4k_d = try arena.alloc(p4k * H * 2, 256);
        const sp4k_d = try arena.alloc(p4k * 4, 256);
        const chk4k_d = try arena.alloc(max_chunks_4k * 4, 256);
        try arena.zeroSlice(allocator, device, norm4k_d);
        try arena.zeroSlice(allocator, device, xsc_4k_d);
        try device.submitKernelEx(q, k_moe_bucket, .{ 1, 1, 1 }, .{ 256, 1, 1 }, 0, std.mem.asBytes(&abi.Hix2Ds41MoeBucketArgs{
            .eids_va = r4k_d.va,
            .active_eids_va = ae_d.va,
            .active_offs_va = ao_d.va,
            .sorted_pairs_va = sp4k_d.va,
            .pairs = p4k,
            .n_experts = NE,
        }), null, .{ .flush_doorbell = false });
        try device.submitKernelEx(q, k_mk_chunks, .{ 1, 1, 1 }, .{ 256, 1, 1 }, 0, std.mem.asBytes(&abi.Hix2Ds41MoeBucketArgs{
            .eids_va = 0,
            .active_eids_va = chk4k_d.va,
            .active_offs_va = ao_d.va,
            .sorted_pairs_va = 0,
            .pairs = NE,
            .n_experts = max_chunks_4k,
        }), null, .{ .flush_doorbell = false });
        try device.submitKernelEx(q, k_in, .{ m4k, 1, 1 }, .{ 256, 1, 1 }, 0, std.mem.asBytes(&abi.Hix2Ds41TrellisInputArgs{
            .x_va = norm4k_d.va,
            .suh_va = suh_d.va,
            .out_i8_va = xi8_4k_d.va,
            .out_sc_va = xsc_4k_d.va,
            .m_tokens = m4k,
            .hidden = H,
        }), null, .{ .flush_doorbell = false });
        try device.submitBarrier(q, &.{}, sig);
        try device.waitSignal(q, sig, 10_000_000_000);

        const n_it_4k: u32 = @max(1, @min(iters / 4, 3));
        const a4k_bkt_1 = abi.Hix2Ds41TrellisMoeBucketArgs{
            .x_i8_va = xi8_4k_d.va,
            .x_sc_va = xsc_4k_d.va,
            .descs_va = w1_dva,
            .lut_e2m1_va = lut2_va,
            .lut_e4m3_va = lut8_va,
            .active_eids_va = ae_d.va,
            .active_offs_va = ao_d.va,
            .sorted_pairs_va = sp4k_d.va,
            .out_va = gate4k_d.va,
            .max_active_u = NE,
            .out_stride = I,
            .expert_mod = NE,
            .x_src_div = TK,
            .x_is_pid = 0,
            .use_slc = 0,
        };
        var a4k_bkt_3 = a4k_bkt_1;
        a4k_bkt_3.descs_va = w3_dva;
        a4k_bkt_3.out_va = up4k_d.va;
        const a4k_bkt_2 = abi.Hix2Ds41TrellisMoeBucketArgs{
            .x_i8_va = xi8_4k_d.va,
            .x_sc_va = xsc_4k_d.va,
            .descs_va = w2_dva,
            .lut_e2m1_va = lut2_va,
            .lut_e4m3_va = lut8_va,
            .active_eids_va = ae_d.va,
            .active_offs_va = ao_d.va,
            .sorted_pairs_va = sp4k_d.va,
            .out_va = rt4k_d.va,
            .max_active_u = NE,
            .out_stride = H,
            .expert_mod = NE,
            .x_src_div = 1,
            .x_is_pid = 1,
            .use_slc = 0,
        };
        const a4k_chk_1 = abi.Hix2Ds41TrellisMoeChunkedArgs{
            .x_i8_va = xi8_4k_d.va,
            .x_sc_va = xsc_4k_d.va,
            .descs_va = w1_dva,
            .lut_e2m1_va = lut2_va,
            .lut_e4m3_va = lut8_va,
            .active_eids_va = ae_d.va,
            .active_offs_va = ao_d.va,
            .sorted_pairs_va = sp4k_d.va,
            .chunks_va = chk4k_d.va,
            .out_va = gate4k_d.va,
            .max_chunks = max_chunks_4k,
            .out_stride = I,
            .expert_mod = NE,
            .x_src_div = TK,
            .x_is_pid = 0,
            .use_slc = 0,
        };
        var a4k_chk_3 = a4k_chk_1;
        a4k_chk_3.descs_va = w3_dva;
        a4k_chk_3.out_va = up4k_d.va;
        const a4k_chk_2 = abi.Hix2Ds41TrellisMoeChunkedArgs{
            .x_i8_va = xi8_4k_d.va,
            .x_sc_va = xsc_4k_d.va,
            .descs_va = w2_dva,
            .lut_e2m1_va = lut2_va,
            .lut_e4m3_va = lut8_va,
            .active_eids_va = ae_d.va,
            .active_offs_va = ao_d.va,
            .sorted_pairs_va = sp4k_d.va,
            .chunks_va = chk4k_d.va,
            .out_va = rt4k_d.va,
            .max_chunks = max_chunks_4k,
            .out_stride = H,
            .expert_mod = NE,
            .x_src_div = 1,
            .x_is_pid = 1,
            .use_slc = 0,
        };

        try device.submitKernelEx(q, k_bk128, .{ (I + 63) / 64, NE, 1 }, .{ 256, 1, 1 }, 0, std.mem.asBytes(&a4k_bkt_1), null, .{ .flush_doorbell = false });
        try device.submitKernelEx(q, k_bk128_chk, .{ (I + 63) / 64, max_chunks_4k, 1 }, .{ 256, 1, 1 }, 0, std.mem.asBytes(&a4k_chk_1), null, .{ .flush_doorbell = false });
        try device.submitBarrier(q, &.{}, sig);
        try device.waitSignal(q, sig, 10_000_000_000);

        const t_s0 = std.Io.Timestamp.now(io, .awake);
        for (0..n_it_4k) |_| {
            try device.submitKernelEx(q, k_bk128, .{ (I + 63) / 64, NE, 1 }, .{ 256, 1, 1 }, 0, std.mem.asBytes(&a4k_bkt_1), null, .{ .flush_doorbell = false });
            try device.submitKernelEx(q, k_bk128, .{ (I + 63) / 64, NE, 1 }, .{ 256, 1, 1 }, 0, std.mem.asBytes(&a4k_bkt_3), null, .{ .flush_doorbell = false });
            try device.submitKernelEx(q, k_bk128, .{ (H + 63) / 64, NE, 1 }, .{ 256, 1, 1 }, 0, std.mem.asBytes(&a4k_bkt_2), null, .{ .flush_doorbell = false });
        }
        try device.submitBarrier(q, &.{}, sig);
        try device.waitSignal(q, sig, 15_000_000_000);
        const s_old_ms = @as(f64, @floatFromInt(t_s0.durationTo(std.Io.Timestamp.now(io, .awake)).nanoseconds)) / (1.0e6 * @as(f64, @floatFromInt(n_it_4k)));

        const t_s1 = std.Io.Timestamp.now(io, .awake);
        for (0..n_it_4k) |_| {
            try device.submitKernelEx(q, k_bk128_chk, .{ (I + 63) / 64, max_chunks_4k, 1 }, .{ 256, 1, 1 }, 0, std.mem.asBytes(&a4k_chk_1), null, .{ .flush_doorbell = false });
            try device.submitKernelEx(q, k_bk128_chk, .{ (I + 63) / 64, max_chunks_4k, 1 }, .{ 256, 1, 1 }, 0, std.mem.asBytes(&a4k_chk_3), null, .{ .flush_doorbell = false });
            try device.submitKernelEx(q, k_bk128_chk, .{ (H + 63) / 64, max_chunks_4k, 1 }, .{ 256, 1, 1 }, 0, std.mem.asBytes(&a4k_chk_2), null, .{ .flush_doorbell = false });
        }
        try device.submitBarrier(q, &.{}, sig);
        try device.waitSignal(q, sig, 15_000_000_000);
        const s_chk_ms = @as(f64, @floatFromInt(t_s1.durationTo(std.Io.Timestamp.now(io, .awake)).nanoseconds)) / (1.0e6 * @as(f64, @floatFromInt(n_it_4k)));

        const t_s3 = std.Io.Timestamp.now(io, .awake);
        for (0..n_it_4k) |_| {
            try device.submitKernelEx(q, k_u32_chk, .{ (I + 63) / 64, max_chunks_4k, 1 }, .{ 256, 1, 1 }, 0, std.mem.asBytes(&a4k_chk_1), null, .{ .flush_doorbell = false });
            try device.submitKernelEx(q, k_u32_chk, .{ (I + 63) / 64, max_chunks_4k, 1 }, .{ 256, 1, 1 }, 0, std.mem.asBytes(&a4k_chk_3), null, .{ .flush_doorbell = false });
            try device.submitKernelEx(q, k_u32_chk, .{ (H + 63) / 64, max_chunks_4k, 1 }, .{ 256, 1, 1 }, 0, std.mem.asBytes(&a4k_chk_2), null, .{ .flush_doorbell = false });
        }
        try device.submitBarrier(q, &.{}, sig);
        try device.waitSignal(q, sig, 15_000_000_000);
        const s_u32_ms = @as(f64, @floatFromInt(t_s3.durationTo(std.Io.Timestamp.now(io, .awake)).nanoseconds)) / (1.0e6 * @as(f64, @floatFromInt(n_it_4k)));

        try out.print(
            "  TRELLISMX_PF_4K_SKEW:   bk128={d:.2}ms | bk128_chk={d:.2}ms | u32_chk={d:.2}ms\n",
            .{ s_old_ms, s_chk_ms, s_u32_ms },
        );
    }

    // Cold-DRAM MXFP8 dense Gate 3 bench: [25600, 6144] (150 MiB, exact Engram.wkv) + 8x[1024, 512] wo_a
    const mxfp_mod = try device.loadHsacoFile(allocator, io, 0, hsaco_dir, "mxfp_gemm.hsaco");
    const k_mx_old = try device.getKernel(mxfp_mod, "hix2_mxfp8_w8a16_gemv");
    const k_mx_fast = try device.getKernel(mxfp_mod, "hix2_mxfp8_w8a16_gemv_fast");
    const k_mx_fast_w1 = try device.getKernel(mxfp_mod, "hix2_mxfp8_w8a16_gemv_fast_w1");
    const k_mx_m8 = try device.getKernel(mxfp_mod, "hix2_mxfp8_w8a16_gemv_m8");
    const k_mx_m8w1 = try device.getKernel(mxfp_mod, "hix2_mxfp8_w8a16_gemv_m8_w1");
    const k_mx_16x64 = try device.getKernel(mxfp_mod, "hix2_mxfp8_w8a16_gemm_16x64");
    const k_mx_woa = try device.getKernel(mxfp_mod, "hix2_mxfp8_wo_a_gemv");
    const mx_r: u32 = 25600;
    const mx_k: u32 = 6144;
    const mx_q_d = try arena.alloc(@as(usize, mx_r) * mx_k, 256);
    const mx_sc_d = try arena.alloc(@as(usize, mx_r / 32) * (mx_k / 32), 256);
    const mx_a_d = try arena.alloc(8 * mx_k * 2, 256);
    const mx_c_d = try arena.alloc(8 * mx_r * 2, 256);
    const mx_a1 = abi.Hix2Mxfp8GemmArgs{
        .a_va = mx_a_d.va,
        .a_scale_va = 0,
        .b_q_va = mx_q_d.va,
        .b_scale_va = mx_sc_d.va,
        .c_va = mx_c_d.va,
        .m_tokens = 1,
        .n_rows = mx_r,
        .k_cols = mx_k,
        .ldc = mx_r,
        .group_size = 32,
        .scale_mode = abi.HIX2_MXFP_SCALE_UE8M0_32,
        .a_scale_k_groups = 0,
        .out_f32 = 0,
        .use_slc = 0,
        .layout_flags = abi.HIX2_MXFP_LAYOUT_N_MAJOR | abi.HIX2_MXFP_LAYOUT_SCALE_2D32,
    };
    var mx_a6 = mx_a1;
    mx_a6.m_tokens = 6;
    const woa_args = abi.Hix2Ds41Mxfp8WoAArgs{
        .a_va = mx_a_d.va,
        .b_q_va = mx_q_d.va,
        .b_scale_va = mx_sc_d.va,
        .c_va = mx_c_d.va,
        .m_tokens = 6,
        .o_groups = 8,
        .group_n = 1024,
        .group_k = 512,
        .q_stride = 1024 * 512,
        .sc_stride = 1024 * 16,
        .scale_mode = abi.HIX2_MXFP_SCALE_UE8M0_32,
        .layout_flags = abi.HIX2_MXFP_LAYOUT_N_MAJOR,
    };
    var woa_args1 = woa_args;
    woa_args1.m_tokens = 1;
    for (0..4) |_| {
        try device.submitKernelEx(q, k_mx_old, .{ (mx_r + 1) / 2, 1, 1 }, .{ 64, 1, 1 }, 0, std.mem.asBytes(&mx_a1), null, .{ .flush_doorbell = false });
        try device.submitKernelEx(q, k_mx_fast, .{ (mx_r + 7) / 8, 1, 1 }, .{ 128, 1, 1 }, 0, std.mem.asBytes(&mx_a1), null, .{ .flush_doorbell = false });
        try device.submitKernelEx(q, k_mx_m8, .{ (mx_r + 3) / 4, 1, 1 }, .{ 128, 1, 1 }, 0, std.mem.asBytes(&mx_a6), null, .{ .flush_doorbell = false });
        try device.submitKernelEx(q, k_mx_16x64, .{ (mx_r + 63) / 64, 1, 1 }, .{ 128, 1, 1 }, 0, std.mem.asBytes(&mx_a6), null, .{ .flush_doorbell = false });
    }
    try device.submitBarrier(q, &.{}, sig);
    try device.waitSignal(q, sig, 5_000_000_000);
    const mx_it: usize = 8;
    const t_mxo = std.Io.Timestamp.now(io, .awake);
    for (0..mx_it) |_| try device.submitKernelEx(q, k_mx_old, .{ (mx_r + 1) / 2, 1, 1 }, .{ 64, 1, 1 }, 0, std.mem.asBytes(&mx_a1), null, .{ .flush_doorbell = false });
    try device.submitBarrier(q, &.{}, sig);
    try device.waitSignal(q, sig, 5_000_000_000);
    const mxo_ms = @as(f64, @floatFromInt(t_mxo.durationTo(std.Io.Timestamp.now(io, .awake)).nanoseconds)) / (1.0e6 * @as(f64, @floatFromInt(mx_it)));

    const t_mxf = std.Io.Timestamp.now(io, .awake);
    for (0..mx_it) |_| try device.submitKernelEx(q, k_mx_fast, .{ (mx_r + 7) / 8, 1, 1 }, .{ 128, 1, 1 }, 0, std.mem.asBytes(&mx_a1), null, .{ .flush_doorbell = false });
    try device.submitBarrier(q, &.{}, sig);
    try device.waitSignal(q, sig, 5_000_000_000);
    const mxf_ms = @as(f64, @floatFromInt(t_mxf.durationTo(std.Io.Timestamp.now(io, .awake)).nanoseconds)) / (1.0e6 * @as(f64, @floatFromInt(mx_it)));

    const t_mx8 = std.Io.Timestamp.now(io, .awake);
    for (0..mx_it) |_| try device.submitKernelEx(q, k_mx_m8, .{ (mx_r + 3) / 4, 1, 1 }, .{ 128, 1, 1 }, 0, std.mem.asBytes(&mx_a6), null, .{ .flush_doorbell = false });
    try device.submitBarrier(q, &.{}, sig);
    try device.waitSignal(q, sig, 5_000_000_000);
    const mx8_ms = @as(f64, @floatFromInt(t_mx8.durationTo(std.Io.Timestamp.now(io, .awake)).nanoseconds)) / (1.0e6 * @as(f64, @floatFromInt(mx_it)));

    const t_mx16 = std.Io.Timestamp.now(io, .awake);
    for (0..mx_it) |_| try device.submitKernelEx(q, k_mx_16x64, .{ (mx_r + 63) / 64, 1, 1 }, .{ 128, 1, 1 }, 0, std.mem.asBytes(&mx_a6), null, .{ .flush_doorbell = false });
    try device.submitBarrier(q, &.{}, sig);
    try device.waitSignal(q, sig, 5_000_000_000);
    const mx16_ms = @as(f64, @floatFromInt(t_mx16.durationTo(std.Io.Timestamp.now(io, .awake)).nanoseconds)) / (1.0e6 * @as(f64, @floatFromInt(mx_it)));

    const t_wo1 = std.Io.Timestamp.now(io, .awake);
    for (0..mx_it) |_| try device.submitKernelEx(q, k_mx_woa, .{ 1024 / 4, 8, 1 }, .{ 128, 1, 1 }, 0, std.mem.asBytes(&woa_args1), null, .{ .flush_doorbell = false });
    try device.submitBarrier(q, &.{}, sig);
    try device.waitSignal(q, sig, 5_000_000_000);
    const wo1_ms = @as(f64, @floatFromInt(t_wo1.durationTo(std.Io.Timestamp.now(io, .awake)).nanoseconds)) / (1.0e6 * @as(f64, @floatFromInt(mx_it)));

    const t_wo6 = std.Io.Timestamp.now(io, .awake);
    for (0..mx_it) |_| try device.submitKernelEx(q, k_mx_woa, .{ 1024 / 4, 8, 1 }, .{ 128, 1, 1 }, 0, std.mem.asBytes(&woa_args), null, .{ .flush_doorbell = false });
    try device.submitBarrier(q, &.{}, sig);
    try device.waitSignal(q, sig, 5_000_000_000);
    const wo6_ms = @as(f64, @floatFromInt(t_wo6.durationTo(std.Io.Timestamp.now(io, .awake)).nanoseconds)) / (1.0e6 * @as(f64, @floatFromInt(mx_it)));

    // Exact DSV41 dense MXFP8 shapes: [32768,1280] wq_b + 2*[2304,5120] sh13 + [5120,2304] sh2 + [5120,8192] wo_b + [1280,5120] wq_a
    const dsv_shapes = [_][2]u32{ .{ 32768, 1280 }, .{ 2304, 5120 }, .{ 5120, 2304 }, .{ 5120, 8192 }, .{ 1280, 5120 }, .{ 512, 5120 } };
    const k_mx_m8_16t = device.getKernel(mxfp_mod, "hix2_mxfp8_w8a16_gemv_m8_16t") catch k_mx_m8;
    const k_mx_w13_sw = device.getKernel(mxfp_mod, "hix2_mxfp8_w13_swiglu_m8") catch null;
    const k_mx_w13_sw1 = device.getKernel(mxfp_mod, "hix2_mxfp8_w13_swiglu_m8_w1") catch null;
    const k_mx_gemm64 = device.getKernel(mxfp_mod, "hix2_mxfp8_w8a16_gemm_64x64") catch null;
    var dsv_m1_tot: f64 = 0;
    var dsv_m1w_tot: f64 = 0;
    var dsv_m6_tot: f64 = 0;
    var dsv_m6w_tot: f64 = 0;
    var dsv_m6_16t_tot: f64 = 0;
    for (dsv_shapes, 0..) |sh, si| {
        const rep: usize = if (si == 1) 2 else 1;
        var a_s1 = mx_a1;
        a_s1.n_rows = sh[0];
        a_s1.k_cols = sh[1];
        a_s1.ldc = sh[0];
        var a_s6 = a_s1;
        a_s6.m_tokens = 6;
        try device.submitKernelEx(q, k_mx_fast, .{ (sh[0] + 7) / 8, 1, 1 }, .{ 128, 1, 1 }, 0, std.mem.asBytes(&a_s1), null, .{ .flush_doorbell = false });
        try device.submitKernelEx(q, k_mx_m8, .{ (sh[0] + 3) / 4, 1, 1 }, .{ 128, 1, 1 }, 0, std.mem.asBytes(&a_s6), null, .{ .flush_doorbell = false });
        try device.submitBarrier(q, &.{}, sig);
        try device.waitSignal(q, sig, 5_000_000_000);
        const ts1 = std.Io.Timestamp.now(io, .awake);
        for (0..mx_it * rep) |_| try device.submitKernelEx(q, k_mx_fast, .{ (sh[0] + 7) / 8, 1, 1 }, .{ 128, 1, 1 }, 0, std.mem.asBytes(&a_s1), null, .{ .flush_doorbell = false });
        try device.submitBarrier(q, &.{}, sig);
        try device.waitSignal(q, sig, 5_000_000_000);
        const s1_ms = @as(f64, @floatFromInt(ts1.durationTo(std.Io.Timestamp.now(io, .awake)).nanoseconds)) / (1.0e6 * @as(f64, @floatFromInt(mx_it)));

        const ts1w = std.Io.Timestamp.now(io, .awake);
        for (0..mx_it * rep) |_| try device.submitKernelEx(q, k_mx_fast_w1, .{ (sh[0] + 1) / 2, 1, 1 }, .{ 32, 1, 1 }, 0, std.mem.asBytes(&a_s1), null, .{ .flush_doorbell = false });
        try device.submitBarrier(q, &.{}, sig);
        try device.waitSignal(q, sig, 5_000_000_000);
        const s1w_ms = @as(f64, @floatFromInt(ts1w.durationTo(std.Io.Timestamp.now(io, .awake)).nanoseconds)) / (1.0e6 * @as(f64, @floatFromInt(mx_it)));

        const ts6 = std.Io.Timestamp.now(io, .awake);
        for (0..mx_it * rep) |_| try device.submitKernelEx(q, k_mx_m8, .{ (sh[0] + 3) / 4, 1, 1 }, .{ 128, 1, 1 }, 0, std.mem.asBytes(&a_s6), null, .{ .flush_doorbell = false });
        try device.submitBarrier(q, &.{}, sig);
        try device.waitSignal(q, sig, 5_000_000_000);
        const s6_ms = @as(f64, @floatFromInt(ts6.durationTo(std.Io.Timestamp.now(io, .awake)).nanoseconds)) / (1.0e6 * @as(f64, @floatFromInt(mx_it)));

        const ts6w = std.Io.Timestamp.now(io, .awake);
        for (0..mx_it * rep) |_| try device.submitKernelEx(q, k_mx_m8w1, .{ sh[0], 1, 1 }, .{ 32, 1, 1 }, 0, std.mem.asBytes(&a_s6), null, .{ .flush_doorbell = false });
        try device.submitBarrier(q, &.{}, sig);
        try device.waitSignal(q, sig, 5_000_000_000);
        const s6w_ms = @as(f64, @floatFromInt(ts6w.durationTo(std.Io.Timestamp.now(io, .awake)).nanoseconds)) / (1.0e6 * @as(f64, @floatFromInt(mx_it)));

        const ts6_16 = std.Io.Timestamp.now(io, .awake);
        for (0..mx_it * rep) |_| try device.submitKernelEx(q, k_mx_m8_16t, .{ (sh[0] + 7) / 8, 1, 1 }, .{ 128, 1, 1 }, 0, std.mem.asBytes(&a_s6), null, .{ .flush_doorbell = false });
        try device.submitBarrier(q, &.{}, sig);
        try device.waitSignal(q, sig, 5_000_000_000);
        const s6_16_ms = @as(f64, @floatFromInt(ts6_16.durationTo(std.Io.Timestamp.now(io, .awake)).nanoseconds)) / (1.0e6 * @as(f64, @floatFromInt(mx_it)));

        dsv_m1_tot += s1_ms;
        dsv_m1w_tot += s1w_ms;
        dsv_m6_tot += s6_ms;
        dsv_m6w_tot += s6w_ms;
        dsv_m6_16t_tot += s6_16_ms;
        try out.print("  DSV41_MXFP8 [{d}x{d}]x{d}: m1={d:.3} m1_w1={d:.3} | m6_m8={d:.3} m6_w1={d:.3} m6_16t={d:.3}\n", .{ sh[0], sh[1], rep, s1_ms, s1w_ms, s6_ms, s6w_ms, s6_16_ms });
    }
    try out.print("  DSV41_MXFP8_SUM_40L (ms): m1={d:.2} m1_w1={d:.2} | m6_m8={d:.2} m6_w1={d:.2} m6_16t={d:.2}\n", .{ dsv_m1_tot * 40.0, dsv_m1w_tot * 40.0, dsv_m6_tot * 40.0, dsv_m6w_tot * 40.0, dsv_m6_16t_tot * 40.0 });
    if (k_mx_w13_sw != null and k_mx_w13_sw1 != null) {
        var sw1 = abi.Hix2Mxfp8W13SwigluArgs{ .a_va = mx_a_d.va, .w1_q_va = mx_q_d.va, .w1_scale_va = mx_sc_d.va, .w3_q_va = mx_q_d.va + 2304 * 5120, .w3_scale_va = mx_sc_d.va + 2304 * (5120 / 32), .c_va = mx_c_d.va, .m_tokens = 1, .n_rows = 2304, .k_cols = 5120, .ldc = 2304, .group_size = 32, .scale_mode = abi.HIX2_MXFP_SCALE_UE8M0_32, .layout_flags = abi.HIX2_MXFP_LAYOUT_N_MAJOR | abi.HIX2_MXFP_LAYOUT_SCALE_2D32, .limit = 10.0 };
        var sw6 = sw1;
        sw6.m_tokens = 6;
        const tsw1 = std.Io.Timestamp.now(io, .awake);
        for (0..mx_it) |_| try device.submitKernelEx(q, k_mx_w13_sw.?, .{ (2304 + 3) / 4, 1, 1 }, .{ 128, 1, 1 }, 0, std.mem.asBytes(&sw1), null, .{ .flush_doorbell = false });
        try device.submitBarrier(q, &.{}, sig);
        try device.waitSignal(q, sig, 5_000_000_000);
        const sw1_ms = @as(f64, @floatFromInt(tsw1.durationTo(std.Io.Timestamp.now(io, .awake)).nanoseconds)) / (1.0e6 * @as(f64, @floatFromInt(mx_it)));
        const tsw1w = std.Io.Timestamp.now(io, .awake);
        for (0..mx_it) |_| try device.submitKernelEx(q, k_mx_w13_sw1.?, .{ 2304, 1, 1 }, .{ 32, 1, 1 }, 0, std.mem.asBytes(&sw1), null, .{ .flush_doorbell = false });
        try device.submitBarrier(q, &.{}, sig);
        try device.waitSignal(q, sig, 5_000_000_000);
        const sw1w_ms = @as(f64, @floatFromInt(tsw1w.durationTo(std.Io.Timestamp.now(io, .awake)).nanoseconds)) / (1.0e6 * @as(f64, @floatFromInt(mx_it)));
        const tsw6 = std.Io.Timestamp.now(io, .awake);
        for (0..mx_it) |_| try device.submitKernelEx(q, k_mx_w13_sw.?, .{ (2304 + 3) / 4, 1, 1 }, .{ 128, 1, 1 }, 0, std.mem.asBytes(&sw6), null, .{ .flush_doorbell = false });
        try device.submitBarrier(q, &.{}, sig);
        try device.waitSignal(q, sig, 5_000_000_000);
        const sw6_ms = @as(f64, @floatFromInt(tsw6.durationTo(std.Io.Timestamp.now(io, .awake)).nanoseconds)) / (1.0e6 * @as(f64, @floatFromInt(mx_it)));
        const tsw6w = std.Io.Timestamp.now(io, .awake);
        for (0..mx_it) |_| try device.submitKernelEx(q, k_mx_w13_sw1.?, .{ 2304, 1, 1 }, .{ 32, 1, 1 }, 0, std.mem.asBytes(&sw6), null, .{ .flush_doorbell = false });
        try device.submitBarrier(q, &.{}, sig);
        try device.waitSignal(q, sig, 5_000_000_000);
        const sw6w_ms = @as(f64, @floatFromInt(tsw6w.durationTo(std.Io.Timestamp.now(io, .awake)).nanoseconds)) / (1.0e6 * @as(f64, @floatFromInt(mx_it)));
        try out.print("  DSV41_MXFP8_SH13_W13: m1={d:.3} w1={d:.3} (40L={d:.2}ms) | m6={d:.3} w1={d:.3} (40L={d:.2}ms)\n", .{ sw1_ms, sw1w_ms, @min(sw1_ms, sw1w_ms) * 40.0, sw6_ms, sw6w_ms, @min(sw6_ms, sw6w_ms) * 40.0 });
    }
    if (k_mx_gemm64) |kg64| {
        const k_mx_gemm128 = device.getKernel(mxfp_mod, "hix2_mxfp8_w8a16_gemm_64x128") catch null;
        const pf4k_a = try arena.alloc(4096 * 8192 * 2, 256);
        const pf4k_c = try arena.alloc(4096 * 32768 * 2, 256);
        var pf_tot_ms: f64 = 0;
        var pf128_tot_ms: f64 = 0;
        try out.print("  DSV41_MXFP8_PF_M4096:", .{});
        for (dsv_shapes, 0..) |sh, si| {
            const rep: usize = if (si == 1) 2 else 1;
            var pa = mx_a1;
            pa.a_va = pf4k_a.va;
            pa.c_va = pf4k_c.va;
            pa.m_tokens = 4096;
            pa.n_rows = sh[0];
            pa.k_cols = sh[1];
            pa.ldc = sh[0];
            try device.submitKernelEx(q, kg64, .{ (sh[0] + 63) / 64, 4096 / 64, 1 }, .{ 128, 1, 1 }, 0, std.mem.asBytes(&pa), null, .{ .flush_doorbell = false });
            try device.submitBarrier(q, &.{}, sig);
            try device.waitSignal(q, sig, 10_000_000_000);
            const tp = std.Io.Timestamp.now(io, .awake);
            for (0..2 * rep) |_| try device.submitKernelEx(q, kg64, .{ (sh[0] + 63) / 64, 4096 / 64, 1 }, .{ 128, 1, 1 }, 0, std.mem.asBytes(&pa), null, .{ .flush_doorbell = false });
            try device.submitBarrier(q, &.{}, sig);
            try device.waitSignal(q, sig, 10_000_000_000);
            const pms = @as(f64, @floatFromInt(tp.durationTo(std.Io.Timestamp.now(io, .awake)).nanoseconds)) / (1.0e6 * 2.0);
            pf_tot_ms += pms;
            if (k_mx_gemm128) |kg128| {
                try device.submitKernelEx(q, kg128, .{ (sh[0] + 127) / 128, 4096 / 64, 1 }, .{ 256, 1, 1 }, 0, std.mem.asBytes(&pa), null, .{ .flush_doorbell = false });
                try device.submitBarrier(q, &.{}, sig);
                try device.waitSignal(q, sig, 10_000_000_000);
                const tp128 = std.Io.Timestamp.now(io, .awake);
                for (0..2 * rep) |_| try device.submitKernelEx(q, kg128, .{ (sh[0] + 127) / 128, 4096 / 64, 1 }, .{ 256, 1, 1 }, 0, std.mem.asBytes(&pa), null, .{ .flush_doorbell = false });
                try device.submitBarrier(q, &.{}, sig);
                try device.waitSignal(q, sig, 10_000_000_000);
                const pms128 = @as(f64, @floatFromInt(tp128.durationTo(std.Io.Timestamp.now(io, .awake)).nanoseconds)) / (1.0e6 * 2.0);
                pf128_tot_ms += pms128;
                try out.print(" [{d}x{d}]x{d}={d:.2}/{d:.2}", .{ sh[0], sh[1], rep, pms, pms128 });
            } else {
                try out.print(" [{d}x{d}]x{d}={d:.2}", .{ sh[0], sh[1], rep, pms });
            }
        }
        if (k_mx_gemm128 != null) {
            try out.print(" | SUM_40L={d:.1}/{d:.1}ms\n", .{ pf_tot_ms * 40.0, pf128_tot_ms * 40.0 });
        } else {
            try out.print(" | SUM_40L={d:.1}ms\n", .{ pf_tot_ms * 40.0 });
        }
    }
    const k_woa_pf = device.getKernel(mxfp_mod, "hix2_mxfp8_wo_a_gemm") catch null;
    if (k_woa_pf) |kwp| {
        var woa_pf = woa_args;
        woa_pf.m_tokens = 256;
        const twp = std.Io.Timestamp.now(io, .awake);
        for (0..mx_it) |_| try device.submitKernelEx(q, kwp, .{ 1024 / 64, 256 / 64, 8 }, .{ 128, 1, 1 }, 0, std.mem.asBytes(&woa_pf), null, .{ .flush_doorbell = false });
        try device.submitBarrier(q, &.{}, sig);
        try device.waitSignal(q, sig, 5_000_000_000);
        const wpf_ms = @as(f64, @floatFromInt(twp.durationTo(std.Io.Timestamp.now(io, .awake)).nanoseconds)) / (1.0e6 * @as(f64, @floatFromInt(mx_it)));
        var woa_4k = woa_args;
        woa_4k.m_tokens = 4096;
        const a4k_woa = try arena.alloc(4096 * 512 * 2, 256);
        const c4k_woa = try arena.alloc(4096 * 8192 * 2, 256);
        woa_4k.a_va = a4k_woa.va;
        woa_4k.c_va = c4k_woa.va;
        const tw4k = std.Io.Timestamp.now(io, .awake);
        for (0..2) |_| try device.submitKernelEx(q, kwp, .{ 1024 / 64, 4096 / 64, 8 }, .{ 128, 1, 1 }, 0, std.mem.asBytes(&woa_4k), null, .{ .flush_doorbell = false });
        try device.submitBarrier(q, &.{}, sig);
        try device.waitSignal(q, sig, 10_000_000_000);
        const w4k_ms = @as(f64, @floatFromInt(tw4k.durationTo(std.Io.Timestamp.now(io, .awake)).nanoseconds)) / (1.0e6 * 2.0);
        try out.print("  DSV41_WOA_PF: M256={d:.3}ms | M4096={d:.3}ms (40L@4K={d:.1}ms)\n", .{ wpf_ms, w4k_ms, w4k_ms * 40.0 });
    }

    const mx_gb = @as(f64, @floatFromInt(mx_r)) * @as(f64, @floatFromInt(mx_k)) / 1.0e9;
    try out.print(
        "  MXFP8_COLD_25Kx6K (ms): m1_old={d:.3} ({d:.1} GB/s) m1_fast={d:.3} ({d:.1} GB/s) | m6_m8={d:.3} m6_nax16={d:.3} | woa_bat m1={d:.3} m6={d:.3}\n",
        .{ mxo_ms, mx_gb / (mxo_ms * 1.0e-3), mxf_ms, mx_gb / (mxf_ms * 1.0e-3), mx8_ms, mx16_ms, wo1_ms, wo6_ms },
    );
}

fn benchRdnaHi2V6Gate3(
    allocator: std.mem.Allocator,
    io: std.Io,
    device: hal.DeviceHAL,
    q: hal.QueueHandle,
    sig: *hal.Signal,
    hsaco_dir: []const u8,
    arena: *arena_mod.VramArena,
    v6_rdna_m: hal.ModuleHandle,
    k: *const MetalKernels,
    R: u32,
    K: u32,
    out: anytype,
) !void {
    const moe_rdna_m = try device.loadHsacoFile(allocator, io, 0, hsaco_dir, "dsv41_moe.hsaco");
    const qmoe_rdna_m = try device.loadHsacoFile(allocator, io, 0, hsaco_dir, "qwen4_moe.hsaco");
    const k_bm64_16 = try device.getKernel(v6_rdna_m, "hix2_v6_gemm_a8_bm64");
    const k_bm64_soa = try device.getKernel(v6_rdna_m, "hix2_v6_gemm_a8_bm64_bn128_soa");
    const k_bm32_soa = try device.getKernel(v6_rdna_m, "hix2_v6_gemm_a8_bm32_bn128_soa");
    const k_dec_coop = try device.getKernel(v6_rdna_m, "hix2_v6_decode_to_i8_soa_coop");
    const k_pf_dot4 = try device.getKernel(v6_rdna_m, "hix2_v6_pf_dot4_64x128x64");
    const k_sort_tiles = try device.getKernel(qmoe_rdna_m, "hix2_qwen4_moe_sort_tiles_1cta");
    const k_swiglu_fwht = try device.getKernel(moe_rdna_m, "hix2_ds41_clamped_swiglu_fwht_i8");
    const k_rmsnorm_fwht = try device.getKernel(moe_rdna_m, "hix2_ds41_rmsnorm_fwht_i8");

    const m_pf_lg: u32 = 2048;
    const inter_ep: u32 = 2304;
    const ne_ep: u32 = 32;
    const pairs_ep: u32 = m_pf_lg * 6;
    var synth_c6 = try buildSynthV6(allocator, R, K, &.{6}, 1, true, 0, 0xC6_4101);
    defer synth_c6.deinit();
    const blob_c6_d = try arena.allocUpload(device, synth_c6.blob, 256);
    var desc_c6_h: [1]abi.Hix2Hi2V6Desc = undefined;
    try hi2_blob.fillV6DescsFromBlob(synth_c6.blob, blob_c6_d.va, &desc_c6_h);
    const desc_c6_d = try arena.allocUpload(device, std.mem.sliceAsBytes(&desc_c6_h), 128);

    const x_lg_i8 = try arena.alloc(@as(usize, pairs_ep) * K, 256);
    const x_lg_sc = try arena.alloc(@as(usize, pairs_ep) * 4, 256);
    const out_ref_c6 = try arena.alloc(@as(usize, m_pf_lg) * R * 2, 256);
    const out_got_c6 = try arena.alloc(@as(usize, m_pf_lg) * R * 2, 256);
    const out_2p_c6 = try arena.alloc(@as(usize, m_pf_lg) * R * 2, 256);
    const w_slab_pf = try arena.alloc(@as(usize, 2048) * K, 256);
    const x_seed_i8 = try allocator.alloc(i8, @as(usize, pairs_ep) * K);
    defer allocator.free(x_seed_i8);
    for (x_seed_i8, 0..) |*xv, xi| xv.* = @intCast(@as(i32, @intCast((xi *% 17 +% 5) % 63)) - 31);
    try arena.copyIn(device, x_lg_i8, std.mem.sliceAsBytes(x_seed_i8));
    const x_seed_sc = try allocator.alloc(f32, pairs_ep);
    defer allocator.free(x_seed_sc);
    for (x_seed_sc, 0..) |*sv, si| sv.* = 0.015 + @as(f32, @floatFromInt(si & 7)) * 0.002;
    try arena.copyIn(device, x_lg_sc, std.mem.sliceAsBytes(x_seed_sc));

    const mm_c6 = abi.Hix2V5GemmA8Args{
        .x_i8_va = x_lg_i8.va,
        .x_sc_va = x_lg_sc.va,
        .sorted_ids_va = 0,
        .cta_info_va = 0,
        .num_ctas_va = 0,
        .descs_va = desc_c6_d.va,
        .out_va = out_ref_c6.va,
        .pairs = m_pf_lg,
        .x_src_div = 1,
        .out_stride = R,
        .expert_mod = 0,
        .out_f32 = 0,
        .split_k = 0,
    };
    var mm_c6_soa = mm_c6;
    mm_c6_soa.out_va = out_got_c6.va;
    try device.submitKernel(q, k_bm64_16, .{ (m_pf_lg + 63) / 64, R / 16, 1 }, .{ 128, 1, 1 }, 0, std.mem.asBytes(&mm_c6), null);
    try device.submitKernel(q, k_bm64_soa, .{ R / 128, (m_pf_lg + 63) / 64, 1 }, .{ 256, 1, 1 }, 0, std.mem.asBytes(&mm_c6_soa), null);
    const chunk_ns: u32 = 2048;
    var r0_c: u32 = 0;
    while (r0_c < R) : (r0_c += chunk_ns) {
        const ns_c = @min(chunk_ns, R - r0_c);
        const n_tiles_dec = ((ns_c + 15) / 16) * (K / 16);
        try device.submitKernelEx(q, k_dec_coop, .{ (n_tiles_dec + 7) / 8, 1, 1 }, .{ 256, 1, 1 }, 0, std.mem.asBytes(&abi.Hix2V6DecodeToI8Args{
            .desc_va = desc_c6_d.va,
            .out_i8_va = w_slab_pf.va,
            .r0 = r0_c,
            .ns = ns_c,
            .n_kt = K / 16,
            ._pad = 0,
        }), null, .{ .flush_doorbell = false });
        try device.submitBarrier(q, &.{}, null);
        try device.submitKernel(q, k_pf_dot4, .{ ((m_pf_lg + 63) / 64) * ((ns_c + 127) / 128), 1, 1 }, .{ 256, 1, 1 }, 0, std.mem.asBytes(&abi.Hix2V6PfDot4Args{
            .x_q_va = x_lg_i8.va,
            .x_sc_va = x_lg_sc.va,
            .w_i8_va = w_slab_pf.va,
            .blk_scale_va = 0,
            .row_scale_va = desc_c6_h[0].row_scale_va + @as(u64, r0_c) * 4,
            .out_va = out_2p_c6.va + @as(u64, r0_c) * 2,
            .M = m_pf_lg,
            .ns = ns_c,
            .K = K,
            .out_stride = R,
            .blk_k = 0,
            .n_blk = 0,
            .flags = abi.HIX2_V6_PF_FLAG_APPLY_RS,
            .split_k = 1,
        }), null);
        try device.submitBarrier(q, &.{}, null);
    }
    try device.submitBarrier(q, &.{}, sig);
    try device.waitSignal(q, sig, 10_000_000_000);

    const ref_c6_h = try allocator.alloc(u16, @as(usize, m_pf_lg) * R);
    defer allocator.free(ref_c6_h);
    const got_c6_h = try allocator.alloc(u16, @as(usize, m_pf_lg) * R);
    defer allocator.free(got_c6_h);
    const tp_c6_h = try allocator.alloc(u16, @as(usize, m_pf_lg) * R);
    defer allocator.free(tp_c6_h);
    try arena.copyOut(device, std.mem.sliceAsBytes(ref_c6_h), out_ref_c6);
    try arena.copyOut(device, std.mem.sliceAsBytes(got_c6_h), out_got_c6);
    try arena.copyOut(device, std.mem.sliceAsBytes(tp_c6_h), out_2p_c6);
    var c6_max_abs: f32 = 0.0;
    var c6_2p_abs: f32 = 0.0;
    for (ref_c6_h, got_c6_h, tp_c6_h) |r_u, g_u, t_u| {
        const rf: f32 = @floatCast(@as(f16, @bitCast(r_u)));
        const gf: f32 = @floatCast(@as(f16, @bitCast(g_u)));
        const tf: f32 = @floatCast(@as(f16, @bitCast(t_u)));
        if (!std.math.isFinite(rf) or !std.math.isFinite(gf) or !std.math.isFinite(tf)) {
            try out.print("PARITY FAIL cid=6 non-finite output ref={e} got={e} twopass={e}\n", .{ rf, gf, tf });
            return error.VerificationFailed;
        }
        const d1 = @abs(rf - gf);
        const d2 = @abs(rf - tf);
        if (d1 > c6_max_abs) c6_max_abs = d1;
        if (d2 > c6_2p_abs) c6_2p_abs = d2;
    }
    if (c6_max_abs > 2e-2 or c6_2p_abs > 2e-2) {
        try out.print("PARITY FAIL cid=6 bm64_bn128_soa max_abs={e} twopass_max_abs={e}\n", .{ c6_max_abs, c6_2p_abs });
        return error.VerificationFailed;
    }

    const t_c6_16 = std.Io.Timestamp.now(io, .awake);
    for (0..3) |_| {
        try device.submitKernelEx(q, k_bm64_16, .{ (m_pf_lg + 63) / 64, R / 16, 1 }, .{ 128, 1, 1 }, 0, std.mem.asBytes(&mm_c6), null, .{ .flush_doorbell = false });
    }
    try device.submitBarrier(q, &.{}, sig);
    try device.waitSignal(q, sig, 10_000_000_000);
    const c6_bm16_ms = @as(f64, @floatFromInt(t_c6_16.durationTo(std.Io.Timestamp.now(io, .awake)).nanoseconds)) / (1.0e6 * 3.0);

    const t_c6_128 = std.Io.Timestamp.now(io, .awake);
    for (0..3) |_| {
        try device.submitKernelEx(q, k_bm64_soa, .{ R / 128, (m_pf_lg + 63) / 64, 1 }, .{ 256, 1, 1 }, 0, std.mem.asBytes(&mm_c6_soa), null, .{ .flush_doorbell = false });
    }
    try device.submitBarrier(q, &.{}, sig);
    try device.waitSignal(q, sig, 10_000_000_000);
    const c6_bm128_ms = @as(f64, @floatFromInt(t_c6_128.durationTo(std.Io.Timestamp.now(io, .awake)).nanoseconds)) / (1.0e6 * 3.0);

    const t_c6_2p = std.Io.Timestamp.now(io, .awake);
    for (0..3) |_| {
        var r0_t: u32 = 0;
        while (r0_t < R) : (r0_t += chunk_ns) {
            const ns_c = @min(chunk_ns, R - r0_t);
            const n_tiles_dec = ((ns_c + 15) / 16) * (K / 16);
            try device.submitKernelEx(q, k_dec_coop, .{ (n_tiles_dec + 7) / 8, 1, 1 }, .{ 256, 1, 1 }, 0, std.mem.asBytes(&abi.Hix2V6DecodeToI8Args{
                .desc_va = desc_c6_d.va,
                .out_i8_va = w_slab_pf.va,
                .r0 = r0_t,
                .ns = ns_c,
                .n_kt = K / 16,
                ._pad = 0,
            }), null, .{ .flush_doorbell = false });
            try device.submitBarrier(q, &.{}, null);
            try device.submitKernelEx(q, k_pf_dot4, .{ ((m_pf_lg + 63) / 64) * ((ns_c + 127) / 128), 1, 1 }, .{ 256, 1, 1 }, 0, std.mem.asBytes(&abi.Hix2V6PfDot4Args{
                .x_q_va = x_lg_i8.va,
                .x_sc_va = x_lg_sc.va,
                .w_i8_va = w_slab_pf.va,
                .blk_scale_va = 0,
                .row_scale_va = desc_c6_h[0].row_scale_va + @as(u64, r0_t) * 4,
                .out_va = out_2p_c6.va + @as(u64, r0_t) * 2,
                .M = m_pf_lg,
                .ns = ns_c,
                .K = K,
                .out_stride = R,
                .blk_k = 0,
                .n_blk = 0,
                .flags = abi.HIX2_V6_PF_FLAG_APPLY_RS,
                .split_k = 1,
            }), null, .{ .flush_doorbell = false });
            try device.submitBarrier(q, &.{}, null);
        }
    }
    try device.submitBarrier(q, &.{}, sig);
    try device.waitSignal(q, sig, 10_000_000_000);
    const c6_2p_ms = @as(f64, @floatFromInt(t_c6_2p.durationTo(std.Io.Timestamp.now(io, .awake)).nanoseconds)) / (1.0e6 * 3.0);

    var synth_moe_ep = try buildSynthV6(allocator, inter_ep, K, &.{6}, 1, true, 0, 0xE8_2304);
    defer synth_moe_ep.deinit();
    const blob_moe_ep_d = try arena.allocUpload(device, synth_moe_ep.blob, 256);
    var moe_ep_descs: [ne_ep]abi.Hix2Hi2V6Desc = undefined;
    for (&moe_ep_descs) |*ed| try hi2_blob.fillV6DescsFromBlob(synth_moe_ep.blob, blob_moe_ep_d.va, ed[0..1]);
    const moe_ep_descs_d = try arena.allocUpload(device, std.mem.sliceAsBytes(&moe_ep_descs), 256);

    const ep_rids_h = try allocator.alloc(i32, pairs_ep);
    defer allocator.free(ep_rids_h);
    for (ep_rids_h, 0..) |*rv, pi| rv.* = @intCast((pi * 7 + pi / 6) % ne_ep);
    const ep_rids_d = try arena.allocUpload(device, std.mem.sliceAsBytes(ep_rids_h), 256);
    const ep_sorted_d = try arena.alloc(pairs_ep * 4, 256);
    const ep_cta_d = try arena.alloc((ne_ep + pairs_ep / 32 + 32) * @sizeOf(abi.Hix2MoeCtaInfo), 256);
    const ep_ncta_d = try arena.alloc(64, 64);
    const ep_out_d = try arena.alloc(@as(usize, pairs_ep) * inter_ep * 2, 256);

    try device.submitKernel(q, k_sort_tiles, .{ 1, 1, 1 }, .{ 256, 1, 1 }, 0, std.mem.asBytes(&abi.Hix2MoeSortTilesArgs{
        .router_ids_va = ep_rids_d.va,
        .sorted_ids_va = ep_sorted_d.va,
        .cta_info_va = ep_cta_d.va,
        .num_ctas_va = ep_ncta_d.va,
        .m_tokens = m_pf_lg,
        .top_k = 6,
        .expert_mod = ne_ep,
        .tile_bm = 64,
    }), sig);
    try device.waitSignal(q, sig, 5_000_000_000);
    const max_ctas_64: u32 = ne_ep + (pairs_ep + 63) / 64;
    const mm_moe_64 = abi.Hix2V5GemmA8Args{
        .x_i8_va = x_lg_i8.va,
        .x_sc_va = x_lg_sc.va,
        .sorted_ids_va = ep_sorted_d.va,
        .cta_info_va = ep_cta_d.va,
        .num_ctas_va = ep_ncta_d.va,
        .descs_va = moe_ep_descs_d.va,
        .out_va = ep_out_d.va,
        .pairs = pairs_ep,
        .x_src_div = 6,
        .out_stride = inter_ep,
        .expert_mod = ne_ep,
        .out_f32 = 0,
        .split_k = 0,
    };
    try device.submitKernel(q, k_bm64_16, .{ max_ctas_64, inter_ep / 16, 1 }, .{ 128, 1, 1 }, 0, std.mem.asBytes(&mm_moe_64), null);
    try device.submitKernel(q, k_bm64_soa, .{ inter_ep / 128, max_ctas_64, 1 }, .{ 256, 1, 1 }, 0, std.mem.asBytes(&mm_moe_64), null);
    try device.submitBarrier(q, &.{}, sig);
    try device.waitSignal(q, sig, 10_000_000_000);

    const t_moe_16 = std.Io.Timestamp.now(io, .awake);
    for (0..3) |_| {
        try device.submitKernelEx(q, k_bm64_16, .{ max_ctas_64, inter_ep / 16, 1 }, .{ 128, 1, 1 }, 0, std.mem.asBytes(&mm_moe_64), null, .{ .flush_doorbell = false });
    }
    try device.submitBarrier(q, &.{}, sig);
    try device.waitSignal(q, sig, 10_000_000_000);
    const moe_bm16_ms = @as(f64, @floatFromInt(t_moe_16.durationTo(std.Io.Timestamp.now(io, .awake)).nanoseconds)) / (1.0e6 * 3.0);

    const t_moe_128 = std.Io.Timestamp.now(io, .awake);
    for (0..3) |_| {
        try device.submitKernelEx(q, k_bm64_soa, .{ inter_ep / 128, max_ctas_64, 1 }, .{ 256, 1, 1 }, 0, std.mem.asBytes(&mm_moe_64), null, .{ .flush_doorbell = false });
    }
    try device.submitBarrier(q, &.{}, sig);
    try device.waitSignal(q, sig, 10_000_000_000);
    const moe_bm128_ms = @as(f64, @floatFromInt(t_moe_128.durationTo(std.Io.Timestamp.now(io, .awake)).nanoseconds)) / (1.0e6 * 3.0);

    try device.submitKernel(q, k_sort_tiles, .{ 1, 1, 1 }, .{ 256, 1, 1 }, 0, std.mem.asBytes(&abi.Hix2MoeSortTilesArgs{
        .router_ids_va = ep_rids_d.va,
        .sorted_ids_va = ep_sorted_d.va,
        .cta_info_va = ep_cta_d.va,
        .num_ctas_va = ep_ncta_d.va,
        .m_tokens = m_pf_lg,
        .top_k = 6,
        .expert_mod = ne_ep,
        .tile_bm = 32,
    }), sig);
    try device.waitSignal(q, sig, 5_000_000_000);
    const max_ctas_32: u32 = ne_ep + (pairs_ep + 31) / 32;
    const t_moe_bm32 = std.Io.Timestamp.now(io, .awake);
    for (0..3) |_| {
        try device.submitKernelEx(q, k_bm32_soa, .{ inter_ep / 128, max_ctas_32, 1 }, .{ 128, 1, 1 }, 0, std.mem.asBytes(&mm_moe_64), null, .{ .flush_doorbell = false });
    }
    try device.submitBarrier(q, &.{}, sig);
    try device.waitSignal(q, sig, 10_000_000_000);
    const moe_bm32_ms = @as(f64, @floatFromInt(t_moe_bm32.durationTo(std.Io.Timestamp.now(io, .awake)).nanoseconds)) / (1.0e6 * 3.0);

    const sw_rows: u32 = 256;
    const sw_gate_h = try allocator.alloc(u16, @as(usize, sw_rows) * inter_ep);
    defer allocator.free(sw_gate_h);
    const sw_up_h = try allocator.alloc(u16, @as(usize, sw_rows) * inter_ep);
    defer allocator.free(sw_up_h);
    for (0..sw_rows * inter_ep) |si| {
        const gf = @as(f32, @floatFromInt(@as(i32, @intCast((si * 7 + 3) % 41)) - 20)) * 0.4;
        const uf = @as(f32, @floatFromInt(@as(i32, @intCast((si * 11 + 1) % 37)) - 18)) * 0.35;
        sw_gate_h[si] = @bitCast(@as(f16, @floatCast(gf)));
        sw_up_h[si] = @bitCast(@as(f16, @floatCast(uf)));
    }
    const sw_gate_d = try arena.allocUpload(device, std.mem.sliceAsBytes(sw_gate_h), 256);
    const sw_up_d = try arena.allocUpload(device, std.mem.sliceAsBytes(sw_up_h), 256);
    const sw_tmp_d = try arena.alloc(@as(usize, sw_rows) * inter_ep * 2, 256);
    const sw_ref_i8 = try arena.alloc(@as(usize, sw_rows) * inter_ep, 256);
    const sw_got_i8 = try arena.alloc(@as(usize, sw_rows) * inter_ep, 256);
    const sw_ref_sc = try arena.alloc(@as(usize, sw_rows) * 4, 256);
    const sw_got_sc = try arena.alloc(@as(usize, sw_rows) * 4, 256);
    try device.submitKernel(q, k.clamped_swiglu, .{ (sw_rows * inter_ep + 255) / 256, 1, 1 }, .{ 256, 1, 1 }, 0, std.mem.asBytes(&abi.Hix2Ds41ClampedSwigluArgs{
        .gate_va = sw_gate_d.va,
        .up_va = sw_up_d.va,
        .out_va = sw_tmp_d.va,
        .n_rows = sw_rows,
        .inter_dim = inter_ep,
        .in_stride = inter_ep,
        .out_stride = inter_ep,
        .limit = 7.0,
        .pad0 = 0,
    }), null);
    try device.submitBarrier(q, &.{}, null);
    try device.submitKernel(q, k.fwht_quant_i8, .{ sw_rows, 1, 1 }, .{ 256, 1, 1 }, 0, std.mem.asBytes(&abi.Hix2FwhtQuantI8Args{
        .x_va = sw_tmp_d.va,
        .inv_col_scale_va = 0,
        .experts_desc_va = 0,
        .router_ids_va = 0,
        .out_i8_va = sw_ref_i8.va,
        .out_sc_va = sw_ref_sc.va,
        .n_rows = sw_rows,
        .x_src_div = 1,
        .expert_mod = 1,
        .k_cols = inter_ep,
        .rot_in = 128,
        .swiglu_mode = abi.HIX2_ACT_SWIGLU_NONE,
        .gate_cap = 0.0,
        .up_cap = 0.0,
        .col_off = 0,
        .seed = hi2_v6.SEED_COL,
    }), null);
    try device.submitKernel(q, k_swiglu_fwht, .{ sw_rows, 1, 1 }, .{ 256, 1, 1 }, 0, std.mem.asBytes(&abi.Hix2Ds41ClampedSwigluFwhtArgs{
        .gate_va = sw_gate_d.va,
        .up_va = sw_up_d.va,
        .out_i8_va = sw_got_i8.va,
        .out_sc_va = sw_got_sc.va,
        .n_rows = sw_rows,
        .inter_dim = inter_ep,
        .in_stride = inter_ep,
        .rot_in = 128,
        .col_off = 0,
        .seed = hi2_v6.SEED_COL,
        .limit = 7.0,
        .pad0 = 0,
    }), null);
    try device.submitBarrier(q, &.{}, sig);
    try device.waitSignal(q, sig, 5_000_000_000);
    const sw_ri8_h = try allocator.alloc(i8, @as(usize, sw_rows) * inter_ep);
    defer allocator.free(sw_ri8_h);
    const sw_gi8_h = try allocator.alloc(i8, @as(usize, sw_rows) * inter_ep);
    defer allocator.free(sw_gi8_h);
    const sw_rsc_h = try allocator.alloc(f32, sw_rows);
    defer allocator.free(sw_rsc_h);
    const sw_gsc_h = try allocator.alloc(f32, sw_rows);
    defer allocator.free(sw_gsc_h);
    try arena.copyOut(device, std.mem.sliceAsBytes(sw_ri8_h), sw_ref_i8);
    try arena.copyOut(device, std.mem.sliceAsBytes(sw_gi8_h), sw_got_i8);
    try arena.copyOut(device, std.mem.sliceAsBytes(sw_rsc_h), sw_ref_sc);
    try arena.copyOut(device, std.mem.sliceAsBytes(sw_gsc_h), sw_got_sc);
    var sw_i8_diff: i32 = 0;
    var sw_bad_idx: usize = 0;
    for (sw_ri8_h, sw_gi8_h, 0..) |rv, gv, si| {
        const d = @as(i32, rv) - @as(i32, gv);
        const ad = if (d < 0) -d else d;
        if (ad > sw_i8_diff) {
            sw_i8_diff = ad;
            sw_bad_idx = si;
        }
    }
    if (sw_i8_diff > 1) {
        const br = sw_bad_idx / inter_ep;
        const bc = sw_bad_idx % inter_ep;
        try out.print("PARITY FAIL clamped_swiglu_fwht_i8 max_i8={d} at ({d},{d}) ref={d} got={d} sc_ref={e} sc_got={e}\n", .{ sw_i8_diff, br, bc, sw_ri8_h[sw_bad_idx], sw_gi8_h[sw_bad_idx], sw_rsc_h[br], sw_gsc_h[br] });
        return error.VerificationFailed;
    }
    for (sw_rsc_h, sw_gsc_h, 0..) |sr, sg, ri| {
        const sc_tol = @max(@as(f32, 1e-4), @abs(sr) * 1e-3);
        if (!std.math.isFinite(sr) or !std.math.isFinite(sg) or @abs(sr - sg) > sc_tol) {
            try out.print("PARITY FAIL clamped_swiglu_fwht_i8 scale row={d} sc_ref={e} sc_got={e}\n", .{ ri, sr, sg });
            return error.VerificationFailed;
        }
    }

    const t_sw_unfused = std.Io.Timestamp.now(io, .awake);
    for (0..8) |_| {
        try device.submitKernelEx(q, k.clamped_swiglu, .{ (sw_rows * inter_ep + 255) / 256, 1, 1 }, .{ 256, 1, 1 }, 0, std.mem.asBytes(&abi.Hix2Ds41ClampedSwigluArgs{
            .gate_va = sw_gate_d.va,
            .up_va = sw_up_d.va,
            .out_va = sw_tmp_d.va,
            .n_rows = sw_rows,
            .inter_dim = inter_ep,
            .in_stride = inter_ep,
            .out_stride = inter_ep,
            .limit = 7.0,
            .pad0 = 0,
        }), null, .{ .flush_doorbell = false });
        try device.submitBarrier(q, &.{}, null);
        try device.submitKernelEx(q, k.fwht_quant_i8, .{ sw_rows, 1, 1 }, .{ 256, 1, 1 }, 0, std.mem.asBytes(&abi.Hix2FwhtQuantI8Args{
            .x_va = sw_tmp_d.va,
            .inv_col_scale_va = 0,
            .experts_desc_va = 0,
            .router_ids_va = 0,
            .out_i8_va = sw_ref_i8.va,
            .out_sc_va = sw_ref_sc.va,
            .n_rows = sw_rows,
            .x_src_div = 1,
            .expert_mod = 1,
            .k_cols = inter_ep,
            .rot_in = 128,
            .swiglu_mode = abi.HIX2_ACT_SWIGLU_NONE,
            .gate_cap = 0.0,
            .up_cap = 0.0,
            .col_off = 0,
            .seed = hi2_v6.SEED_COL,
        }), null, .{ .flush_doorbell = false });
        try device.submitBarrier(q, &.{}, null);
    }
    try device.submitBarrier(q, &.{}, sig);
    try device.waitSignal(q, sig, 5_000_000_000);
    const sw_unfused_ms = @as(f64, @floatFromInt(t_sw_unfused.durationTo(std.Io.Timestamp.now(io, .awake)).nanoseconds)) / (1.0e6 * 8.0);

    const t_sw_fused = std.Io.Timestamp.now(io, .awake);
    for (0..8) |_| {
        try device.submitKernelEx(q, k_swiglu_fwht, .{ sw_rows, 1, 1 }, .{ 256, 1, 1 }, 0, std.mem.asBytes(&abi.Hix2Ds41ClampedSwigluFwhtArgs{
            .gate_va = sw_gate_d.va,
            .up_va = sw_up_d.va,
            .out_i8_va = sw_got_i8.va,
            .out_sc_va = sw_got_sc.va,
            .n_rows = sw_rows,
            .inter_dim = inter_ep,
            .in_stride = inter_ep,
            .rot_in = 128,
            .col_off = 0,
            .seed = hi2_v6.SEED_COL,
            .limit = 7.0,
            .pad0 = 0,
        }), null, .{ .flush_doorbell = false });
        try device.submitBarrier(q, &.{}, null);
    }
    try device.submitBarrier(q, &.{}, sig);
    try device.waitSignal(q, sig, 5_000_000_000);
    const sw_fused_ms = @as(f64, @floatFromInt(t_sw_fused.durationTo(std.Io.Timestamp.now(io, .awake)).nanoseconds)) / (1.0e6 * 8.0);

    const rn_in_d = try arena.alloc(@as(usize, sw_rows) * K * 2, 256);
    const rn_w_d = try arena.alloc(@as(usize, K) * 2, 256);
    const rn_f16_d = try arena.alloc(@as(usize, sw_rows) * K * 2, 256);
    const rn_i8_d = try arena.alloc(@as(usize, sw_rows) * K, 256);
    const t_rn_fused = std.Io.Timestamp.now(io, .awake);
    for (0..8) |_| {
        try device.submitKernelEx(q, k_rmsnorm_fwht, .{ sw_rows, 1, 1 }, .{ 256, 1, 1 }, 0, std.mem.asBytes(&abi.Hix2Ds41RmsNormFwhtArgs{
            .x_va = rn_in_d.va,
            .w_va = rn_w_d.va,
            .out_f16_va = rn_f16_d.va,
            .out_i8_va = rn_i8_d.va,
            .out_sc_va = sw_got_sc.va,
            .prev_gates_va = 0,
            .m_tokens = sw_rows,
            .hidden = K,
            .in_stride = K,
            .w_is_bf16 = 1,
            .in_is_f32 = 0,
            .rot_in = 128,
            .col_off = 0,
            .seed = hi2_v6.SEED_COL,
            .eps = 1e-6,
            .has_prev = 0,
        }), null, .{ .flush_doorbell = false });
        try device.submitBarrier(q, &.{}, null);
    }
    try device.submitBarrier(q, &.{}, sig);
    try device.waitSignal(q, sig, 5_000_000_000);
    const rn_fused_ms = @as(f64, @floatFromInt(t_rn_fused.durationTo(std.Io.Timestamp.now(io, .awake)).nanoseconds)) / (1.0e6 * 8.0);

    // Wave 3D parity: hix2_ds41_clamped_swiglu_fwht_i8_cta (dense + EP-sparse), _w32 (<=512),
    // hix2_ds41_rmsnorm_fwht_router_i8, and hix2_ds41_moe_accum_vec8.
    const k_swiglu_fwht_cta = try device.getKernel(moe_rdna_m, "hix2_ds41_clamped_swiglu_fwht_i8_cta");
    const k_swiglu_fwht_w32 = try device.getKernel(moe_rdna_m, "hix2_ds41_clamped_swiglu_fwht_i8_w32");
    const k_rmsnorm_fwht_router = try device.getKernel(moe_rdna_m, "hix2_ds41_rmsnorm_fwht_router_i8");
    const k_router_quant_x = try device.getKernel(moe_rdna_m, "hix2_ds41_router_quant_x_i8");
    const k_moe_accum_vec8 = try device.getKernel(moe_rdna_m, "hix2_ds41_moe_accum_vec8");

    // 1) _cta dense parity vs sw_ri8_h / sw_rsc_h (sentinel-fill candidate outputs first)
    const sw_sent_i8 = try allocator.alloc(i8, @as(usize, sw_rows) * inter_ep);
    defer allocator.free(sw_sent_i8);
    @memset(sw_sent_i8, -128);
    const sw_sent_sc = try allocator.alloc(f32, sw_rows);
    defer allocator.free(sw_sent_sc);
    @memset(sw_sent_sc, std.math.nan(f32));
    try arena.copyIn(device, sw_got_i8, std.mem.sliceAsBytes(sw_sent_i8));
    try arena.copyIn(device, sw_got_sc, std.mem.sliceAsBytes(sw_sent_sc));
    try device.submitKernel(q, k_swiglu_fwht_cta, .{ sw_rows, 1, 1 }, .{ 128, 1, 1 }, 0, std.mem.asBytes(&abi.Hix2Ds41ClampedSwigluFwhtCtaArgs{
        .gate_va = sw_gate_d.va,
        .up_va = sw_up_d.va,
        .out_i8_va = sw_got_i8.va,
        .out_sc_va = sw_got_sc.va,
        .sorted_ids_va = 0,
        .cta_info_va = 0,
        .num_ctas_va = 0,
        .n_rows = sw_rows,
        .inter_dim = inter_ep,
        .in_stride = inter_ep,
        .rot_in = 128,
        .col_off = 0,
        .seed = hi2_v6.SEED_COL,
        .limit = 7.0,
        .pad0 = 0,
        .w2_descs_va = 0,
        .expert_mod = 0,
        .pad1 = 0,
    }), sig);
    try device.waitSignal(q, sig, 5_000_000_000);
    try arena.copyOut(device, std.mem.sliceAsBytes(sw_gi8_h), sw_got_i8);
    try arena.copyOut(device, std.mem.sliceAsBytes(sw_gsc_h), sw_got_sc);
    for (sw_ri8_h, sw_gi8_h, 0..) |rv, gv, si| {
        const d = @as(i32, rv) - @as(i32, gv);
        if (d < -1 or d > 1) {
            try out.print("PARITY FAIL swiglu_fwht_cta dense idx={d} ref={d} got={d}\n", .{ si, rv, gv });
            return error.VerificationFailed;
        }
    }
    for (sw_rsc_h, sw_gsc_h, 0..) |rs, gs, ri| {
        const tol: f32 = @max(@as(f32, 1e-6), @abs(rs) * 1e-5);
        if (!std.math.isFinite(rs) or !std.math.isFinite(gs) or @abs(rs - gs) > tol) {
            try out.print("PARITY FAIL swiglu_fwht_cta dense scale row={d} ref={e} got={e}\n", .{ ri, rs, gs });
            return error.VerificationFailed;
        }
    }

    // 2) _cta EP-sparse parity (only 1/8 active rows written)
    const sw_ep_rids_h = try allocator.alloc(i32, sw_rows);
    defer allocator.free(sw_ep_rids_h);
    for (sw_ep_rids_h, 0..) |*rv, ri| rv.* = if ((ri & 7) == 3) @intCast((ri >> 3) % ne_ep) else @bitCast(@as(u32, 0xFFFF_FFFF));
    const sw_ep_rids_d = try arena.allocUpload(device, std.mem.sliceAsBytes(sw_ep_rids_h), 256);
    const sw_ep_srt_d = try arena.alloc(sw_rows * 4, 256);
    const sw_ep_cta_d = try arena.alloc((ne_ep + sw_rows / 32 + 16) * @sizeOf(abi.Hix2MoeCtaInfo), 256);
    const sw_ep_ncta_d = try arena.alloc(64, 64);
    try device.submitKernel(q, k_sort_tiles, .{ 1, 1, 1 }, .{ 256, 1, 1 }, 0, std.mem.asBytes(&abi.Hix2MoeSortTilesArgs{
        .router_ids_va = sw_ep_rids_d.va,
        .sorted_ids_va = sw_ep_srt_d.va,
        .cta_info_va = sw_ep_cta_d.va,
        .num_ctas_va = sw_ep_ncta_d.va,
        .m_tokens = sw_rows,
        .top_k = 1,
        .expert_mod = ne_ep,
        .tile_bm = 32,
    }), null);
    try device.submitBarrier(q, &.{}, null);
    @memset(sw_sent_i8, -128);
    try arena.copyIn(device, sw_got_i8, std.mem.sliceAsBytes(sw_sent_i8));
    try arena.copyIn(device, sw_got_sc, std.mem.sliceAsBytes(sw_sent_sc));
    try device.submitKernel(q, k_swiglu_fwht_cta, .{ ne_ep + (sw_rows + 31) / 32, 8, 1 }, .{ 128, 1, 1 }, 0, std.mem.asBytes(&abi.Hix2Ds41ClampedSwigluFwhtCtaArgs{
        .gate_va = sw_gate_d.va,
        .up_va = sw_up_d.va,
        .out_i8_va = sw_got_i8.va,
        .out_sc_va = sw_got_sc.va,
        .sorted_ids_va = sw_ep_srt_d.va,
        .cta_info_va = sw_ep_cta_d.va,
        .num_ctas_va = sw_ep_ncta_d.va,
        .n_rows = sw_rows,
        .inter_dim = inter_ep,
        .in_stride = inter_ep,
        .rot_in = 128,
        .col_off = 0,
        .seed = hi2_v6.SEED_COL,
        .limit = 7.0,
        .pad0 = 0,
        .w2_descs_va = 0,
        .expert_mod = 0,
        .pad1 = 0,
    }), sig);
    try device.waitSignal(q, sig, 5_000_000_000);
    try arena.copyOut(device, std.mem.sliceAsBytes(sw_gi8_h), sw_got_i8);
    try arena.copyOut(device, std.mem.sliceAsBytes(sw_gsc_h), sw_got_sc);
    for (0..sw_rows) |ri| {
        if (sw_ep_rids_h[ri] < 0) continue;
        const rsc = sw_rsc_h[ri];
        const gsc = sw_gsc_h[ri];
        const sc_tol: f32 = @max(@as(f32, 1e-6), @abs(rsc) * 1e-5);
        if (!std.math.isFinite(rsc) or !std.math.isFinite(gsc) or @abs(rsc - gsc) > sc_tol) {
            try out.print("PARITY FAIL swiglu_fwht_cta sparse scale row={d} ref={e} got={e}\n", .{ ri, rsc, gsc });
            return error.VerificationFailed;
        }
        for (0..inter_ep) |ci| {
            const idx = ri * inter_ep + ci;
            const d = @as(i32, sw_ri8_h[idx]) - @as(i32, sw_gi8_h[idx]);
            if (d < -1 or d > 1) {
                try out.print("PARITY FAIL swiglu_fwht_cta sparse row={d} col={d} ref={d} got={d}\n", .{ ri, ci, sw_ri8_h[idx], sw_gi8_h[idx] });
                return error.VerificationFailed;
            }
        }
    }

    // 3) _w32 parity at inter=384 (<= 512, 1 Wave32 per row, 0B LDS)
    const sh_inter: u32 = 384;
    try device.submitKernel(q, k_swiglu_fwht, .{ sw_rows, 1, 1 }, .{ 256, 1, 1 }, 0, std.mem.asBytes(&abi.Hix2Ds41ClampedSwigluFwhtArgs{
        .gate_va = sw_gate_d.va,
        .up_va = sw_up_d.va,
        .out_i8_va = sw_ref_i8.va,
        .out_sc_va = sw_ref_sc.va,
        .n_rows = sw_rows,
        .inter_dim = sh_inter,
        .in_stride = sh_inter,
        .rot_in = 128,
        .col_off = 0,
        .seed = hi2_v6.SEED_COL,
        .limit = 7.0,
        .pad0 = 0,
    }), null);
    try arena.copyIn(device, sw_got_i8, std.mem.sliceAsBytes(sw_sent_i8));
    try arena.copyIn(device, sw_got_sc, std.mem.sliceAsBytes(sw_sent_sc));
    try device.submitKernel(q, k_swiglu_fwht_w32, .{ (sw_rows + 7) / 8, 1, 1 }, .{ 256, 1, 1 }, 0, std.mem.asBytes(&abi.Hix2Ds41ClampedSwigluFwhtArgs{
        .gate_va = sw_gate_d.va,
        .up_va = sw_up_d.va,
        .out_i8_va = sw_got_i8.va,
        .out_sc_va = sw_got_sc.va,
        .n_rows = sw_rows,
        .inter_dim = sh_inter,
        .in_stride = sh_inter,
        .rot_in = 128,
        .col_off = 0,
        .seed = hi2_v6.SEED_COL,
        .limit = 7.0,
        .pad0 = 0,
    }), sig);
    try device.waitSignal(q, sig, 5_000_000_000);
    try arena.copyOut(device, std.mem.sliceAsBytes(sw_ri8_h[0 .. sw_rows * sh_inter]), sw_ref_i8);
    try arena.copyOut(device, std.mem.sliceAsBytes(sw_gi8_h[0 .. sw_rows * sh_inter]), sw_got_i8);
    try arena.copyOut(device, std.mem.sliceAsBytes(sw_rsc_h), sw_ref_sc);
    try arena.copyOut(device, std.mem.sliceAsBytes(sw_gsc_h), sw_got_sc);
    for (0..sw_rows * sh_inter) |si| {
        if (sw_ri8_h[si] != sw_gi8_h[si]) {
            try out.print("PARITY FAIL swiglu_fwht_w32 idx={d} ref={d} got={d}\n", .{ si, sw_ri8_h[si], sw_gi8_h[si] });
            return error.VerificationFailed;
        }
    }
    for (sw_rsc_h, sw_gsc_h, 0..) |rs, gs, ri| {
        const sc_tol: f32 = @max(@as(f32, 1e-6), @abs(rs) * 1e-5);
        if (!std.math.isFinite(rs) or !std.math.isFinite(gs) or @abs(rs - gs) > sc_tol) {
            try out.print("PARITY FAIL swiglu_fwht_w32 scale row={d} ref={e} got={e}\n", .{ ri, rs, gs });
            return error.VerificationFailed;
        }
    }

    // 3b) Wave 3I parity: variable-inter (640/512) w1/w3 -> clamped_swiglu_fwht_i8_cta (w2_descs_va)
    //     -> w2 (x_stride=640, col_off=0/640) vs CPU FP64 oracle.
    if (k.v6_pf_dot4_32x128x64_soa) |k_pf_soa| {
        const vt_saved = arena.mark();
        defer arena.reset(vt_saved);
        const vt_m: u32 = 4;
        const vt_tk: u32 = 2;
        const vt_pairs: u32 = vt_m * vt_tk;
        const vt_h: u32 = 256;
        const vt_max_i: u32 = 640;
        const vt_inters = [2]u32{ 640, 512 };
        const vt_col_offs = [2]u32{ 0, 640 };
        const vt_limit: f32 = 7.0;

        var vt_w1_syn: [2]@TypeOf(try buildSynthV6(allocator, 640, vt_h, &.{6}, 1, true, 0, 0)) = undefined;
        var vt_w3_syn: [2]@TypeOf(try buildSynthV6(allocator, 640, vt_h, &.{6}, 1, true, 0, 0)) = undefined;
        var vt_w2_syn: [2]@TypeOf(try buildSynthV6(allocator, vt_h, 640, &.{6}, 1, true, 0, 0)) = undefined;
        var vt_w1_desc: [2]abi.Hix2Hi2V6Desc = undefined;
        var vt_w3_desc: [2]abi.Hix2Hi2V6Desc = undefined;
        var vt_w2_desc: [2]abi.Hix2Hi2V6Desc = undefined;
        var vt_inited: usize = 0;
        defer {
            for (0..vt_inited) |ei| {
                vt_w1_syn[ei].deinit();
                vt_w3_syn[ei].deinit();
                vt_w2_syn[ei].deinit();
            }
        }
        for (0..2) |ei| {
            const iv = vt_inters[ei];
            const seed_e: u32 = 0x3190_0000 + @as(u32, @intCast(ei)) * 17;
            vt_w1_syn[ei] = try buildSynthV6(allocator, iv, vt_h, &.{6}, 1, true, 0, seed_e + 1);
            vt_w3_syn[ei] = try buildSynthV6(allocator, iv, vt_h, &.{6}, 1, true, 0, seed_e + 2);
            vt_w2_syn[ei] = try buildSynthV6(allocator, vt_h, iv, &.{6}, 1, true, 0, seed_e + 3);
            vt_inited += 1;
            const b1_d = try arena.allocUpload(device, vt_w1_syn[ei].blob, 256);
            const b3_d = try arena.allocUpload(device, vt_w3_syn[ei].blob, 256);
            const b2_d = try arena.allocUpload(device, vt_w2_syn[ei].blob, 256);
            try hi2_blob.fillV6DescsFromBlob(vt_w1_syn[ei].blob, b1_d.va, vt_w1_desc[ei .. ei + 1]);
            try hi2_blob.fillV6DescsFromBlob(vt_w3_syn[ei].blob, b3_d.va, vt_w3_desc[ei .. ei + 1]);
            try hi2_blob.fillV6DescsFromBlob(vt_w2_syn[ei].blob, b2_d.va, vt_w2_desc[ei .. ei + 1]);
            vt_w2_desc[ei].col_off = vt_col_offs[ei];
        }
        const vt_w1_d = try arena.allocUpload(device, std.mem.sliceAsBytes(&vt_w1_desc), 256);
        const vt_w3_d = try arena.allocUpload(device, std.mem.sliceAsBytes(&vt_w3_desc), 256);
        const vt_w2_d = try arena.allocUpload(device, std.mem.sliceAsBytes(&vt_w2_desc), 256);

        const vt_x_f16 = try allocator.alloc(u16, @as(usize, vt_m) * vt_h);
        defer allocator.free(vt_x_f16);
        util.common.fillDetF16(vt_x_f16, 0x3191_BEEF, 0.02);
        const vt_x_f32 = try allocator.alloc(f32, vt_x_f16.len);
        defer allocator.free(vt_x_f32);
        for (vt_x_f16, vt_x_f32) |hv, *fv| fv.* = @floatCast(@as(f16, @bitCast(hv)));
        const vt_x_d = try arena.allocUpload(device, std.mem.sliceAsBytes(vt_x_f16), 256);
        const vt_xi_d = try arena.alloc(@as(usize, vt_m) * vt_h, 256);
        const vt_xs_d = try arena.alloc(@as(usize, vt_m) * 4, 128);
        try device.submitKernel(q, k.fwht_quant_i8, .{ vt_m, 1, 1 }, .{ 256, 1, 1 }, 0, std.mem.asBytes(&abi.Hix2FwhtQuantI8Args{
            .x_va = vt_x_d.va,
            .inv_col_scale_va = 0,
            .experts_desc_va = 0,
            .router_ids_va = 0,
            .out_i8_va = vt_xi_d.va,
            .out_sc_va = vt_xs_d.va,
            .n_rows = vt_m,
            .x_src_div = 1,
            .expert_mod = 1,
            .k_cols = vt_h,
            .rot_in = 128,
            .swiglu_mode = abi.HIX2_ACT_SWIGLU_NONE,
            .gate_cap = 0.0,
            .up_cap = 0.0,
            .col_off = 0,
            .seed = hi2_v6.SEED_COL,
        }), null);

        var vt_rids_h: [vt_pairs]i32 = undefined;
        for (&vt_rids_h, 0..) |*rv, pi| rv.* = @intCast(pi & 1);
        const vt_rids_d = try arena.allocUpload(device, std.mem.sliceAsBytes(&vt_rids_h), 256);
        const vt_srt_d = try arena.alloc(vt_pairs * 4, 256);
        const vt_cta_d = try arena.alloc((2 + 4) * @sizeOf(abi.Hix2MoeCtaInfo), 256);
        const vt_ncta_d = try arena.alloc(64, 64);
        const vt_gate_d = try arena.alloc(@as(usize, vt_pairs) * vt_max_i * 2, 256);
        const vt_up_d = try arena.alloc(@as(usize, vt_pairs) * vt_max_i * 2, 256);
        const vt_mid_i8_d = try arena.alloc(@as(usize, vt_pairs) * vt_max_i, 256);
        const vt_mid_sc_d = try arena.alloc(@as(usize, vt_pairs) * 4, 128);
        const vt_out_d = try arena.alloc(@as(usize, vt_pairs) * vt_h * 4, 256);

        try device.submitKernel(q, k_sort_tiles, .{ 1, 1, 1 }, .{ 256, 1, 1 }, 0, std.mem.asBytes(&abi.Hix2MoeSortTilesArgs{
            .router_ids_va = vt_rids_d.va,
            .sorted_ids_va = vt_srt_d.va,
            .cta_info_va = vt_cta_d.va,
            .num_ctas_va = vt_ncta_d.va,
            .m_tokens = vt_m,
            .top_k = vt_tk,
            .expert_mod = 2,
            .tile_bm = 32,
        }), null);
        try device.submitBarrier(q, &.{}, null);
        const vt_max_ctas: u32 = 2 + (vt_pairs + 31) / 32;
        const vt_mm1 = abi.Hix2V5GemmA8Args{
            .x_i8_va = vt_xi_d.va,
            .x_sc_va = vt_xs_d.va,
            .sorted_ids_va = vt_srt_d.va,
            .cta_info_va = vt_cta_d.va,
            .num_ctas_va = vt_ncta_d.va,
            .descs_va = vt_w1_d.va,
            .out_va = vt_gate_d.va,
            .pairs = vt_pairs,
            .x_src_div = vt_tk,
            .out_stride = vt_max_i,
            .expert_mod = 2,
            .out_f32 = 0,
            .split_k = 0,
        };
        try device.submitKernel(q, k_pf_soa, .{ vt_max_i / 128, vt_max_ctas, 1 }, .{ 256, 1, 1 }, 0, std.mem.asBytes(&vt_mm1), null);
        var vt_mm3 = vt_mm1;
        vt_mm3.descs_va = vt_w3_d.va;
        vt_mm3.out_va = vt_up_d.va;
        try device.submitKernel(q, k_pf_soa, .{ vt_max_i / 128, vt_max_ctas, 1 }, .{ 256, 1, 1 }, 0, std.mem.asBytes(&vt_mm3), null);
        try device.submitBarrier(q, &.{}, null);
        try device.submitKernel(q, k_swiglu_fwht_cta, .{ vt_max_ctas, 8, 1 }, .{ 128, 1, 1 }, 0, std.mem.asBytes(&abi.Hix2Ds41ClampedSwigluFwhtCtaArgs{
            .gate_va = vt_gate_d.va,
            .up_va = vt_up_d.va,
            .out_i8_va = vt_mid_i8_d.va,
            .out_sc_va = vt_mid_sc_d.va,
            .sorted_ids_va = vt_srt_d.va,
            .cta_info_va = vt_cta_d.va,
            .num_ctas_va = vt_ncta_d.va,
            .n_rows = vt_pairs,
            .inter_dim = vt_max_i,
            .in_stride = vt_max_i,
            .rot_in = 128,
            .col_off = 0,
            .seed = hi2_v6.SEED_COL,
            .limit = vt_limit,
            .pad0 = 0,
            .w2_descs_va = vt_w2_d.va,
            .expert_mod = 2,
            .pad1 = 0,
        }), null);
        try device.submitBarrier(q, &.{}, null);
        const vt_mm2 = abi.Hix2V5GemmA8Args{
            .x_i8_va = vt_mid_i8_d.va,
            .x_sc_va = vt_mid_sc_d.va,
            .sorted_ids_va = vt_srt_d.va,
            .cta_info_va = vt_cta_d.va,
            .num_ctas_va = vt_ncta_d.va,
            .descs_va = vt_w2_d.va,
            .out_va = vt_out_d.va,
            .pairs = vt_pairs,
            .x_src_div = 1,
            .out_stride = vt_h,
            .expert_mod = 2,
            .out_f32 = abi.HIX2_V5_GEMM_OUT_F32_BIT | (@as(u32, vt_max_i >> 4) << abi.HIX2_V5_GEMM_X_STRIDE_K16_SHIFT),
            .split_k = 0,
        };
        try device.submitKernel(q, k_pf_soa, .{ vt_h / 128, vt_max_ctas, 1 }, .{ 256, 1, 1 }, 0, std.mem.asBytes(&vt_mm2), sig);
        try device.waitSignal(q, sig, 5_000_000_000);

        const vt_got = try allocator.alloc(f32, @as(usize, vt_pairs) * vt_h);
        defer allocator.free(vt_got);
        try arena.copyOut(device, std.mem.sliceAsBytes(vt_got), vt_out_d);
        var vt_ref = try allocator.alloc(f32, @as(usize, vt_pairs) * vt_h);
        defer allocator.free(vt_ref);
        for (0..vt_pairs) |pi| {
            const ei: usize = @intCast(vt_rids_h[pi]);
            const iv = vt_inters[ei];
            const tok = pi / vt_tk;
            const g_f64 = try hi2_v6.evalLinearV6A8SimF64(allocator, vt_x_f32[tok * vt_h ..][0..vt_h], vt_w1_syn[ei].codes, vt_w1_syn[ei].tile_off, vt_w1_syn[ei].tile_cid, vt_w1_syn[ei].row_scale, 1, iv, vt_h, .{ .rot_in = 128, .rot_out = 1, .outer_svh = true, .col_seed = hi2_v6.SEED_COL, .row_seed = hi2_v6.SEED_ROW_V6, .blk_scale = vt_w1_syn[ei].blk_scale, .blk_k = 0 });
            defer allocator.free(g_f64);
            const u_f64 = try hi2_v6.evalLinearV6A8SimF64(allocator, vt_x_f32[tok * vt_h ..][0..vt_h], vt_w3_syn[ei].codes, vt_w3_syn[ei].tile_off, vt_w3_syn[ei].tile_cid, vt_w3_syn[ei].row_scale, 1, iv, vt_h, .{ .rot_in = 128, .rot_out = 1, .outer_svh = true, .col_seed = hi2_v6.SEED_COL, .row_seed = hi2_v6.SEED_ROW_V6, .blk_scale = vt_w3_syn[ei].blk_scale, .blk_k = 0 });
            defer allocator.free(u_f64);
            const mid_f32 = try allocator.alloc(f32, iv);
            defer allocator.free(mid_f32);
            for (0..iv) |ci| {
                const gf: f32 = @min(@as(f32, @floatCast(@as(f16, @floatCast(g_f64[ci])))), vt_limit);
                const uf: f32 = @min(@max(@as(f32, @floatCast(@as(f16, @floatCast(u_f64[ci])))), -vt_limit), vt_limit);
                mid_f32[ci] = (gf / (1.0 + @exp(-gf))) * uf;
            }
            const o_f64 = try hi2_v6.evalLinearV6A8SimF64(allocator, mid_f32, vt_w2_syn[ei].codes, vt_w2_syn[ei].tile_off, vt_w2_syn[ei].tile_cid, vt_w2_syn[ei].row_scale, 1, vt_h, iv, .{ .rot_in = 128, .rot_out = 1, .outer_svh = true, .col_seed = hi2_v6.SEED_COL, .row_seed = hi2_v6.SEED_ROW_V6, .col_off = vt_col_offs[ei], .blk_scale = vt_w2_syn[ei].blk_scale, .blk_k = 0 });
            defer allocator.free(o_f64);
            for (0..vt_h) |ci| vt_ref[pi * vt_h + ci] = @floatCast(o_f64[ci]);
        }
        try report(out, "dsv41_tp4ep2_var_inter_512_640_w13_swiglu_w2", util.common.compareF32(vt_got, vt_ref), 5e-2);
    }

    // 4) hix2_ds41_rmsnorm_fwht_router_i8 parity vs k_rmsnorm_fwht + k_router_quant_x
    const rn_m: u32 = 32;
    const rn_h: u32 = 5120;
    const rn_in_h = try allocator.alloc(f32, @as(usize, rn_m) * 4 * rn_h);
    defer allocator.free(rn_in_h);
    for (rn_in_h, 0..) |*rv, ri| rv.* = @as(f32, @floatFromInt(@as(i32, @intCast((ri * 13 + 7) % 39)) - 19)) * 0.125;
    const rn_w_h = try allocator.alloc(u16, rn_h);
    defer allocator.free(rn_w_h);
    for (rn_w_h, 0..) |*wv, wi| {
        const vf: f32 = 0.75 + @as(f32, @floatFromInt(wi % 17)) * 0.05;
        wv.* = @truncate(@as(u32, @bitCast(vf)) >> 16);
    }
    const rn4_in_d = try arena.allocUpload(device, std.mem.sliceAsBytes(rn_in_h), 256);
    const rn4_w_d = try arena.allocUpload(device, std.mem.sliceAsBytes(rn_w_h), 256);
    const rn4_f16_d = try arena.alloc(@as(usize, rn_m) * rn_h * 2, 256);
    const rn4_ref_i8 = try arena.alloc(@as(usize, rn_m) * rn_h, 256);
    const rn4_ref_sc = try arena.alloc(@as(usize, rn_m) * 4, 256);
    const rn4_ref_ri8 = try arena.alloc(@as(usize, rn_m) * rn_h, 256);
    const rn4_ref_rsc = try arena.alloc(@as(usize, rn_m) * 4, 256);
    const rn4_got_i8 = try arena.alloc(@as(usize, rn_m) * rn_h, 256);
    const rn4_got_sc = try arena.alloc(@as(usize, rn_m) * 4, 256);
    const rn4_got_ri8 = try arena.alloc(@as(usize, rn_m) * rn_h, 256);
    const rn4_got_rsc = try arena.alloc(@as(usize, rn_m) * 4, 256);
    try device.submitKernel(q, k_rmsnorm_fwht, .{ rn_m, 1, 1 }, .{ 256, 1, 1 }, 0, std.mem.asBytes(&abi.Hix2Ds41RmsNormFwhtArgs{
        .x_va = rn4_in_d.va,
        .w_va = rn4_w_d.va,
        .out_f16_va = rn4_f16_d.va,
        .out_i8_va = rn4_ref_i8.va,
        .out_sc_va = rn4_ref_sc.va,
        .prev_gates_va = 0,
        .m_tokens = rn_m,
        .hidden = rn_h,
        .in_stride = 4 * rn_h,
        .w_is_bf16 = 1,
        .in_is_f32 = 2,
        .rot_in = 128,
        .col_off = 0,
        .seed = hi2_v6.SEED_COL,
        .eps = 1e-6,
        .has_prev = 0,
    }), null);
    try device.submitBarrier(q, &.{}, null);
    try device.submitKernel(q, k_router_quant_x, .{ rn_m, 1, 1 }, .{ 256, 1, 1 }, 0, std.mem.asBytes(&abi.Hix2Ds41RmsNormFwhtArgs{
        .x_va = rn4_f16_d.va,
        .w_va = 0,
        .out_f16_va = 0,
        .out_i8_va = rn4_ref_ri8.va,
        .out_sc_va = rn4_ref_rsc.va,
        .prev_gates_va = 0,
        .m_tokens = rn_m,
        .hidden = rn_h,
        .in_stride = rn_h,
        .w_is_bf16 = 0,
        .in_is_f32 = 0,
        .rot_in = 0,
        .col_off = 0,
        .seed = 0,
        .eps = 0.0,
        .has_prev = 0,
    }), null);
    try device.submitKernel(q, k_rmsnorm_fwht_router, .{ rn_m, 1, 1 }, .{ 256, 1, 1 }, 0, std.mem.asBytes(&abi.Hix2Ds41RmsNormFwhtRouterArgs{
        .x_va = rn4_in_d.va,
        .w_va = rn4_w_d.va,
        .out_f16_va = 0,
        .out_i8_va = rn4_got_i8.va,
        .out_sc_va = rn4_got_sc.va,
        .out_router_i8_va = rn4_got_ri8.va,
        .out_router_sc_va = rn4_got_rsc.va,
        .prev_gates_va = 0,
        .m_tokens = rn_m,
        .hidden = rn_h,
        .in_stride = 4 * rn_h,
        .w_is_bf16 = 1,
        .in_is_f32 = 2,
        .rot_in = 128,
        .col_off = 0,
        .seed = hi2_v6.SEED_COL,
        .eps = 1e-6,
        .has_prev = 0,
    }), sig);
    try device.waitSignal(q, sig, 5_000_000_000);
    const rn_ref_a = try allocator.alloc(i8, @as(usize, rn_m) * rn_h);
    defer allocator.free(rn_ref_a);
    const rn_got_a = try allocator.alloc(i8, @as(usize, rn_m) * rn_h);
    defer allocator.free(rn_got_a);
    const rn_ref_sc_h = try allocator.alloc(f32, rn_m);
    defer allocator.free(rn_ref_sc_h);
    const rn_got_sc_h = try allocator.alloc(f32, rn_m);
    defer allocator.free(rn_got_sc_h);
    try arena.copyOut(device, std.mem.sliceAsBytes(rn_ref_a), rn4_ref_i8);
    try arena.copyOut(device, std.mem.sliceAsBytes(rn_got_a), rn4_got_i8);
    try arena.copyOut(device, std.mem.sliceAsBytes(rn_ref_sc_h), rn4_ref_sc);
    try arena.copyOut(device, std.mem.sliceAsBytes(rn_got_sc_h), rn4_got_sc);
    for (rn_ref_a, rn_got_a, 0..) |rv, gv, si| {
        if (rv != gv) {
            try out.print("PARITY FAIL rmsnorm_fwht_router rot idx={d} ref={d} got={d}\n", .{ si, rv, gv });
            return error.VerificationFailed;
        }
    }
    for (rn_ref_sc_h, rn_got_sc_h, 0..) |rs, gs, ri| {
        const sc_tol: f32 = @max(@as(f32, 1e-6), @abs(rs) * 1e-5);
        if (!std.math.isFinite(rs) or !std.math.isFinite(gs) or @abs(rs - gs) > sc_tol) {
            try out.print("PARITY FAIL rmsnorm_fwht_router rot scale row={d} ref={e} got={e}\n", .{ ri, rs, gs });
            return error.VerificationFailed;
        }
    }
    try arena.copyOut(device, std.mem.sliceAsBytes(rn_ref_a), rn4_ref_ri8);
    try arena.copyOut(device, std.mem.sliceAsBytes(rn_got_a), rn4_got_ri8);
    try arena.copyOut(device, std.mem.sliceAsBytes(rn_ref_sc_h), rn4_ref_rsc);
    try arena.copyOut(device, std.mem.sliceAsBytes(rn_got_sc_h), rn4_got_rsc);
    for (rn_ref_a, rn_got_a, 0..) |rv, gv, si| {
        if (rv != gv) {
            try out.print("PARITY FAIL rmsnorm_fwht_router unrot idx={d} ref={d} got={d}\n", .{ si, rv, gv });
            return error.VerificationFailed;
        }
    }
    for (rn_ref_sc_h, rn_got_sc_h, 0..) |rs, gs, ri| {
        const sc_tol: f32 = @max(@as(f32, 1e-6), @abs(rs) * 1e-5);
        if (!std.math.isFinite(rs) or !std.math.isFinite(gs) or @abs(rs - gs) > sc_tol) {
            try out.print("PARITY FAIL rmsnorm_fwht_router unrot scale row={d} ref={e} got={e}\n", .{ ri, rs, gs });
            return error.VerificationFailed;
        }
    }

    // 5) hix2_ds41_moe_accum_vec8 parity vs k.moe_accum (incl. zero-weight EP skip slots)
    const ac_m: u32 = 32;
    const ac_tk: u32 = 6;
    const ac_r_h = try allocator.alloc(u16, @as(usize, ac_m) * ac_tk * rn_h);
    defer allocator.free(ac_r_h);
    for (ac_r_h, 0..) |*v, i| v.* = @bitCast(@as(f16, @floatCast(@as(f32, @floatFromInt(@as(i32, @intCast((i * 5 + 1) % 31)) - 15)) * 0.25)));
    const ac_s_h = try allocator.alloc(u16, @as(usize, ac_m) * rn_h);
    defer allocator.free(ac_s_h);
    for (ac_s_h, 0..) |*v, i| v.* = @bitCast(@as(f16, @floatCast(@as(f32, @floatFromInt(@as(i32, @intCast((i * 3 + 2) % 23)) - 11)) * 0.2)));
    const ac_w_h = try allocator.alloc(f32, @as(usize, ac_m) * ac_tk);
    defer allocator.free(ac_w_h);
    for (ac_w_h, 0..) |*w, i| w.* = if ((i % 7) == 0 or (i % 7) == 2) @as(f32, @floatFromInt(1 + (i & 3))) * 0.15 else 0.0;
    const ac_r_d = try arena.allocUpload(device, std.mem.sliceAsBytes(ac_r_h), 256);
    const ac_s_d = try arena.allocUpload(device, std.mem.sliceAsBytes(ac_s_h), 256);
    const ac_w_d = try arena.allocUpload(device, std.mem.sliceAsBytes(ac_w_h), 256);
    const ac_ref_d = try arena.alloc(@as(usize, ac_m) * rn_h * 2, 256);
    const ac_got_d = try arena.alloc(@as(usize, ac_m) * rn_h * 2, 256);
    try device.submitKernel(q, k.moe_accum, .{ ac_m, (rn_h + 255) / 256, 1 }, .{ 256, 1, 1 }, 0, std.mem.asBytes(&abi.Hix2Ds41MoeAccumArgs{
        .routed_va = ac_r_d.va,
        .shared_va = ac_s_d.va,
        .weights_va = ac_w_d.va,
        .out_va = ac_ref_d.va,
        .m_tokens = ac_m,
        .hidden = rn_h,
        .top_k = ac_tk,
        .has_shared = 1,
    }), null);
    try device.submitKernel(q, k_moe_accum_vec8, .{ ac_m, (rn_h + 2047) / 2048, 1 }, .{ 256, 1, 1 }, 0, std.mem.asBytes(&abi.Hix2Ds41MoeAccumArgs{
        .routed_va = ac_r_d.va,
        .shared_va = ac_s_d.va,
        .weights_va = ac_w_d.va,
        .out_va = ac_got_d.va,
        .m_tokens = ac_m,
        .hidden = rn_h,
        .top_k = ac_tk,
        .has_shared = 1,
    }), sig);
    try device.waitSignal(q, sig, 5_000_000_000);
    const ac_ref_o = try allocator.alloc(u16, @as(usize, ac_m) * rn_h);
    defer allocator.free(ac_ref_o);
    const ac_got_o = try allocator.alloc(u16, @as(usize, ac_m) * rn_h);
    defer allocator.free(ac_got_o);
    try arena.copyOut(device, std.mem.sliceAsBytes(ac_ref_o), ac_ref_d);
    try arena.copyOut(device, std.mem.sliceAsBytes(ac_got_o), ac_got_d);
    for (ac_ref_o, ac_got_o, 0..) |rv, gv, si| {
        if (rv != gv) {
            try out.print("PARITY FAIL moe_accum_vec8 idx={d} ref=0x{x} got=0x{x}\n", .{ si, rv, gv });
            return error.VerificationFailed;
        }
    }

    const k_cta_sk4 = try device.getKernel(v6_rdna_m, "hix2_v6_gemv_a8_cta_sk4");
    const k_m4_gen = try device.getKernel(v6_rdna_m, "hix2_v6_gemv_a8_m4");
    const k_cid5_m4 = try device.getKernel(v6_rdna_m, "hix2_v6_gemv_a8_cid5_soa_m4");
    const k_cid6_m4 = try device.getKernel(v6_rdna_m, "hix2_v6_gemv_a8_cid6_soa_m4");
    const k_bm16_16 = try device.getKernel(v6_rdna_m, "hix2_v6_gemm_a8_bm16");

    var synth_c5 = try buildSynthV6(allocator, R, K, &.{5}, 1, true, 0, 0xC5_4101);
    defer synth_c5.deinit();
    const blob_c5_d = try arena.allocUpload(device, synth_c5.blob, 256);
    var desc_c5_h: [1]abi.Hix2Hi2V6Desc = undefined;
    try hi2_blob.fillV6DescsFromBlob(synth_c5.blob, blob_c5_d.va, &desc_c5_h);
    const desc_c5_d = try arena.allocUpload(device, std.mem.sliceAsBytes(&desc_c5_h), 128);

    const out_ref_m1 = try arena.alloc(@as(usize, R) * 2, 256);
    const m1_c6_args = abi.Hix2V5GemvA8Args{
        .x_i8_va = x_lg_i8.va,
        .x_sc_va = x_lg_sc.va,
        .router_ids_va = 0,
        .desc_va = desc_c6_d.va,
        .out_va = out_got_c6.va,
        .m_tokens = 1,
        .x_src_div = 1,
        .out_stride = R,
        .expert_mod = 0,
        .out_f32 = 0,
        .use_slc = 0,
    };
    var m1_c6_ref = m1_c6_args;
    m1_c6_ref.out_va = out_ref_m1.va;
    try device.submitKernel(q, k_cta_sk4, .{ R / 16, 1, 1 }, .{ 128, 1, 1 }, 0, std.mem.asBytes(&m1_c6_ref), null);
    try device.submitKernel(q, k_cid6_m4, .{ R / 16, 1, 1 }, .{ 128, 1, 1 }, 0, std.mem.asBytes(&m1_c6_args), sig);
    try device.waitSignal(q, sig, 5_000_000_000);
    const m1_ref_h = try allocator.alloc(u16, R);
    defer allocator.free(m1_ref_h);
    const m1_got_h = try allocator.alloc(u16, R);
    defer allocator.free(m1_got_h);
    try arena.copyOut(device, std.mem.sliceAsBytes(m1_ref_h), out_ref_m1);
    try arena.copyOut(device, std.mem.sliceAsBytes(m1_got_h), .{ .va = out_got_c6.va, .offset = out_got_c6.offset, .size = @as(usize, R) * 2 });
    var c6_m1_abs: f64 = 0.0;
    for (m1_ref_h, m1_got_h) |rv, gv| {
        c6_m1_abs = @max(c6_m1_abs, @abs(util.common.f16BitsToF64(rv) - util.common.f16BitsToF64(gv)));
    }
    if (!(c6_m1_abs <= 1e-3)) return error.VerificationFailed;

    var m1_c5_args = m1_c6_args;
    m1_c5_args.desc_va = desc_c5_d.va;
    try device.submitKernel(q, k_m4_gen, .{ R / 16, 1, 1 }, .{ 128, 1, 1 }, 0, std.mem.asBytes(&m1_c6_args), null);
    try device.submitKernel(q, k_cid5_m4, .{ R / 16, 1, 1 }, .{ 128, 1, 1 }, 0, std.mem.asBytes(&m1_c5_args), null);
    try device.submitBarrier(q, &.{}, sig);
    try device.waitSignal(q, sig, 5_000_000_000);

    const benchM1 = struct {
        fn run(dev: hal.DeviceHAL, qh: hal.QueueHandle, sg: *hal.Signal, io_v: std.Io, kd: hal.KernelDesc, n_rt: u32, args: *const abi.Hix2V5GemvA8Args) !f64 {
            const t0 = std.Io.Timestamp.now(io_v, .awake);
            for (0..32) |_| {
                try dev.submitKernelEx(qh, kd, .{ n_rt, 1, 1 }, .{ 128, 1, 1 }, 0, std.mem.asBytes(args), null, .{ .flush_doorbell = false });
            }
            try dev.submitBarrier(qh, &.{}, sg);
            try dev.waitSignal(qh, sg, 5_000_000_000);
            return @as(f64, @floatFromInt(t0.durationTo(std.Io.Timestamp.now(io_v, .awake)).nanoseconds)) / (1.0e6 * 32.0);
        }
    };
    const c6_sk4_ms = try benchM1.run(device, q, sig, io, k_cta_sk4, R / 16, &m1_c6_args);
    const c6_m4_ms = try benchM1.run(device, q, sig, io, k_m4_gen, R / 16, &m1_c6_args);
    const c6_soa_ms = try benchM1.run(device, q, sig, io, k_cid6_m4, R / 16, &m1_c6_args);
    const c5_sk4_ms = try benchM1.run(device, q, sig, io, k_cta_sk4, R / 16, &m1_c5_args);
    const c5_m4_ms = try benchM1.run(device, q, sig, io, k_m4_gen, R / 16, &m1_c5_args);
    const c5_soa_ms = try benchM1.run(device, q, sig, io, k_cid5_m4, R / 16, &m1_c5_args);

    // Also measure m=512 EP=8 MoE (8 tokens/expert) on 32x2304x5120
    const m_pf_512: u32 = 512;
    const pairs_512: u32 = m_pf_512 * 6;
    try device.submitKernel(q, k_sort_tiles, .{ 1, 1, 1 }, .{ 256, 1, 1 }, 0, std.mem.asBytes(&abi.Hix2MoeSortTilesArgs{
        .router_ids_va = ep_rids_d.va,
        .sorted_ids_va = ep_sorted_d.va,
        .cta_info_va = ep_cta_d.va,
        .num_ctas_va = ep_ncta_d.va,
        .m_tokens = m_pf_512,
        .top_k = 6,
        .expert_mod = ne_ep,
        .tile_bm = 16,
    }), sig);
    try device.waitSignal(q, sig, 5_000_000_000);
    var mm_512 = mm_moe_64;
    mm_512.pairs = pairs_512;
    mm_512.out_va = out_ref_c6.va;
    const ctas_512_16: u32 = ne_ep + (pairs_512 + 15) / 16;
    const t_512_16 = std.Io.Timestamp.now(io, .awake);
    for (0..3) |_| {
        try device.submitKernelEx(q, k_bm16_16, .{ ctas_512_16, inter_ep / 16, 1 }, .{ 64, 1, 1 }, 0, std.mem.asBytes(&mm_512), null, .{ .flush_doorbell = false });
    }
    try device.submitBarrier(q, &.{}, sig);
    try device.waitSignal(q, sig, 10_000_000_000);
    const moe512_bm16_ms = @as(f64, @floatFromInt(t_512_16.durationTo(std.Io.Timestamp.now(io, .awake)).nanoseconds)) / (1.0e6 * 3.0);

    try device.submitKernel(q, k_sort_tiles, .{ 1, 1, 1 }, .{ 256, 1, 1 }, 0, std.mem.asBytes(&abi.Hix2MoeSortTilesArgs{
        .router_ids_va = ep_rids_d.va,
        .sorted_ids_va = ep_sorted_d.va,
        .cta_info_va = ep_cta_d.va,
        .num_ctas_va = ep_ncta_d.va,
        .m_tokens = m_pf_512,
        .top_k = 6,
        .expert_mod = ne_ep,
        .tile_bm = 32,
    }), sig);
    try device.waitSignal(q, sig, 5_000_000_000);
    const ctas_512_32: u32 = ne_ep + (pairs_512 + 31) / 32;
    var mm_512_32 = mm_512;
    mm_512_32.out_va = out_got_c6.va;
    const t_512_32 = std.Io.Timestamp.now(io, .awake);
    for (0..3) |_| {
        try device.submitKernelEx(q, k_bm32_soa, .{ inter_ep / 128, ctas_512_32, 1 }, .{ 128, 1, 1 }, 0, std.mem.asBytes(&mm_512_32), null, .{ .flush_doorbell = false });
    }
    try device.submitBarrier(q, &.{}, sig);
    try device.waitSignal(q, sig, 10_000_000_000);
    const moe512_bm32_ms = @as(f64, @floatFromInt(t_512_32.durationTo(std.Io.Timestamp.now(io, .awake)).nanoseconds)) / (1.0e6 * 3.0);

    const moe_ref_h = try allocator.alloc(u16, @as(usize, pairs_512) * inter_ep);
    defer allocator.free(moe_ref_h);
    const moe_got_h = try allocator.alloc(u16, @as(usize, pairs_512) * inter_ep);
    defer allocator.free(moe_got_h);
    try arena.copyOut(device, std.mem.sliceAsBytes(moe_ref_h), .{ .va = out_ref_c6.va, .offset = out_ref_c6.offset, .size = moe_ref_h.len * 2 });
    try arena.copyOut(device, std.mem.sliceAsBytes(moe_got_h), .{ .va = out_got_c6.va, .offset = out_got_c6.offset, .size = moe_got_h.len * 2 });
    var moe_512_abs: f64 = 0.0;
    for (moe_ref_h, moe_got_h) |rv, gv| {
        moe_512_abs = @max(moe_512_abs, @abs(util.common.f16BitsToF64(rv) - util.common.f16BitsToF64(gv)));
    }
    if (!(moe_512_abs <= 1e-3)) return error.VerificationFailed;

    try out.print(
        "  [Gate3 cid=6 m=2048 5120^2] bm64(BN=16)={d:.2}ms bm64_bn128_soa={d:.2}ms twopass={d:.2}ms (parity abs={e}/{e})\n" ++
            "  [Gate3 cid=6 EP=8 32x2304x5120] m2048: bm64(BN=16)={d:.2}ms bm64_bn128_soa={d:.2}ms bm32_bn128_soa={d:.2}ms | m512: bm16={d:.2}ms bm32_bn128={d:.2}ms (abs={e})\n" ++
            "  [Gate3 m=1 5120^2] cid6: cta_sk4={d:.4}ms m4_gen={d:.4}ms cid6_soa={d:.4}ms (abs={e}) | cid5: cta_sk4={d:.4}ms m4_gen={d:.4}ms cid5_soa={d:.4}ms\n" ++
            "  [Gate3 fusions m=256] swiglu_fwht unfused={d:.3}ms fused={d:.3}ms (i8_diff={d}) | rmsnorm_fwht_m256={d:.3}ms\n",
        .{
            c6_bm16_ms,
            c6_bm128_ms,
            c6_2p_ms,
            c6_max_abs,
            c6_2p_abs,
            moe_bm16_ms,
            moe_bm128_ms,
            moe_bm32_ms,
            moe512_bm16_ms,
            moe512_bm32_ms,
            moe_512_abs,
            c6_sk4_ms,
            c6_m4_ms,
            c6_soa_ms,
            c6_m1_abs,
            c5_sk4_ms,
            c5_m4_ms,
            c5_soa_ms,
            sw_unfused_ms,
            sw_fused_ms,
            sw_i8_diff,
            rn_fused_ms,
        },
    );

    // Wave 3E parity + timing: 64x128x64_plain8 vs bm64_bn128_plain8 (m=2048 & m=47),
    // 32x128x64_cid6 EP=8 MoE, and indexer_score_i8_bm64 vs bm32_bn64_h4 (m=179).
    const k_pf_plain8 = try device.getKernel(v6_rdna_m, "hix2_v6_pf_dot4_64x128x64_plain8");
    const k_bm64_plain8 = try device.getKernel(v6_rdna_m, "hix2_v6_gemm_a8_bm64_bn128_plain8");
    const k_cid6_moe = try device.getKernel(v6_rdna_m, "hix2_v6_pf_dot4_32x128x64_cid6");
    const mla_rdna_m = try device.loadHsacoFile(allocator, io, 0, hsaco_dir, "dsv41_sparse_mla.hsaco");
    const k_idx_bm64 = try device.getKernel(mla_rdna_m, "hix2_ds41_indexer_score_i8_bm64");
    const k_idx_h4 = try device.getKernel(mla_rdna_m, "hix2_ds41_indexer_score_i8_bm32_bn64_h4");

    var synth_p8 = try buildSynthV6(allocator, R, K, &.{23}, 1, true, 0, 0x23_4102);
    defer synth_p8.deinit();
    const blob_p8_d = try arena.allocUpload(device, synth_p8.blob, 256);
    var desc_p8_h: [1]abi.Hix2Hi2V6Desc = undefined;
    try hi2_blob.fillV6DescsFromBlob(synth_p8.blob, blob_p8_d.va, &desc_p8_h);
    const desc_p8_d = try arena.allocUpload(device, std.mem.sliceAsBytes(&desc_p8_h), 128);

    const mm_p8_ref = abi.Hix2V5GemmA8Args{
        .x_i8_va = x_lg_i8.va,
        .x_sc_va = x_lg_sc.va,
        .sorted_ids_va = 0,
        .cta_info_va = 0,
        .num_ctas_va = 0,
        .descs_va = desc_p8_d.va,
        .out_va = out_ref_c6.va,
        .pairs = m_pf_lg,
        .x_src_div = 1,
        .out_stride = R,
        .expert_mod = 0,
        .out_f32 = 0,
        .split_k = 0,
    };
    var mm_p8_pf = mm_p8_ref;
    mm_p8_pf.out_va = out_got_c6.va;
    try device.submitKernel(q, k_bm64_plain8, .{ R / 128, (m_pf_lg + 63) / 64, 1 }, .{ 256, 1, 1 }, 0, std.mem.asBytes(&mm_p8_ref), null);
    try device.submitKernel(q, k_pf_plain8, .{ R / 128, (m_pf_lg + 63) / 64, 1 }, .{ 256, 1, 1 }, 0, std.mem.asBytes(&mm_p8_pf), sig);
    try device.waitSignal(q, sig, 10_000_000_000);
    try arena.copyOut(device, std.mem.sliceAsBytes(ref_c6_h), out_ref_c6);
    try arena.copyOut(device, std.mem.sliceAsBytes(got_c6_h), out_got_c6);
    var p8_max_abs: f32 = 0.0;
    for (ref_c6_h, got_c6_h) |r_u, g_u| {
        const rf: f32 = @floatCast(@as(f16, @bitCast(r_u)));
        const gf: f32 = @floatCast(@as(f16, @bitCast(g_u)));
        if (!std.math.isFinite(rf) or !std.math.isFinite(gf)) {
            try out.print("PARITY FAIL plain8_64x128x64 non-finite ref={e} got={e}\n", .{ rf, gf });
            return error.VerificationFailed;
        }
        p8_max_abs = @max(p8_max_abs, @abs(rf - gf));
    }
    if (p8_max_abs > 1e-3) {
        try out.print("PARITY FAIL plain8_64x128x64 max_abs={e}\n", .{p8_max_abs});
        return error.VerificationFailed;
    }

    const t_p8_old = std.Io.Timestamp.now(io, .awake);
    for (0..3) |_| {
        try device.submitKernelEx(q, k_bm64_plain8, .{ R / 128, (m_pf_lg + 63) / 64, 1 }, .{ 256, 1, 1 }, 0, std.mem.asBytes(&mm_p8_ref), null, .{ .flush_doorbell = false });
    }
    try device.submitBarrier(q, &.{}, sig);
    try device.waitSignal(q, sig, 10_000_000_000);
    const p8_old_ms = @as(f64, @floatFromInt(t_p8_old.durationTo(std.Io.Timestamp.now(io, .awake)).nanoseconds)) / (1.0e6 * 3.0);

    const t_p8_new = std.Io.Timestamp.now(io, .awake);
    for (0..3) |_| {
        try device.submitKernelEx(q, k_pf_plain8, .{ R / 128, (m_pf_lg + 63) / 64, 1 }, .{ 256, 1, 1 }, 0, std.mem.asBytes(&mm_p8_pf), null, .{ .flush_doorbell = false });
    }
    try device.submitBarrier(q, &.{}, sig);
    try device.waitSignal(q, sig, 10_000_000_000);
    const p8_new_ms = @as(f64, @floatFromInt(t_p8_new.durationTo(std.Io.Timestamp.now(io, .awake)).nanoseconds)) / (1.0e6 * 3.0);

    var mm_p8_47 = mm_p8_ref;
    mm_p8_47.pairs = 47;
    const t_p8_old47 = std.Io.Timestamp.now(io, .awake);
    for (0..10) |_| {
        try device.submitKernelEx(q, k_bm64_plain8, .{ R / 128, 1, 1 }, .{ 256, 1, 1 }, 0, std.mem.asBytes(&mm_p8_47), null, .{ .flush_doorbell = false });
    }
    try device.submitBarrier(q, &.{}, sig);
    try device.waitSignal(q, sig, 5_000_000_000);
    const p8_old47_ms = @as(f64, @floatFromInt(t_p8_old47.durationTo(std.Io.Timestamp.now(io, .awake)).nanoseconds)) / (1.0e6 * 10.0);

    const t_p8_new47 = std.Io.Timestamp.now(io, .awake);
    for (0..10) |_| {
        try device.submitKernelEx(q, k_pf_plain8, .{ R / 128, 1, 1 }, .{ 256, 1, 1 }, 0, std.mem.asBytes(&mm_p8_47), null, .{ .flush_doorbell = false });
    }
    try device.submitBarrier(q, &.{}, sig);
    try device.waitSignal(q, sig, 5_000_000_000);
    const p8_new47_ms = @as(f64, @floatFromInt(t_p8_new47.durationTo(std.Io.Timestamp.now(io, .awake)).nanoseconds)) / (1.0e6 * 10.0);

    // Check EP=8 cid6 32x128x64 parity against bm64_soa on m=2048 sorted tiles
    try device.submitKernel(q, k_sort_tiles, .{ 1, 1, 1 }, .{ 256, 1, 1 }, 0, std.mem.asBytes(&abi.Hix2MoeSortTilesArgs{
        .router_ids_va = ep_rids_d.va,
        .sorted_ids_va = ep_sorted_d.va,
        .cta_info_va = ep_cta_d.va,
        .num_ctas_va = ep_ncta_d.va,
        .m_tokens = m_pf_lg,
        .top_k = 6,
        .expert_mod = ne_ep,
        .tile_bm = 32,
    }), sig);
    try device.waitSignal(q, sig, 5_000_000_000);
    const ep_out_ref = try arena.alloc(@as(usize, pairs_ep) * inter_ep * 2, 256);
    const ep_out_sent = try allocator.alloc(u16, @as(usize, pairs_ep) * inter_ep);
    defer allocator.free(ep_out_sent);
    @memset(ep_out_sent, 0x7E00);
    try arena.copyIn(device, ep_out_d, std.mem.sliceAsBytes(ep_out_sent));
    var mm_moe_ref = mm_moe_64;
    mm_moe_ref.out_va = ep_out_ref.va;
    try device.submitKernel(q, k_bm32_soa, .{ inter_ep / 128, max_ctas_32, 1 }, .{ 128, 1, 1 }, 0, std.mem.asBytes(&mm_moe_ref), null);
    try device.submitKernel(q, k_cid6_moe, .{ inter_ep / 128, max_ctas_32, 1 }, .{ 256, 1, 1 }, 0, std.mem.asBytes(&mm_moe_64), sig);
    try device.waitSignal(q, sig, 10_000_000_000);
    const ep_moe_ref_h = try allocator.alloc(u16, @as(usize, pairs_ep) * inter_ep);
    defer allocator.free(ep_moe_ref_h);
    const ep_moe_got_h = try allocator.alloc(u16, @as(usize, pairs_ep) * inter_ep);
    defer allocator.free(ep_moe_got_h);
    try arena.copyOut(device, std.mem.sliceAsBytes(ep_moe_ref_h), ep_out_ref);
    try arena.copyOut(device, std.mem.sliceAsBytes(ep_moe_got_h), ep_out_d);
    var cid6_moe_abs: f32 = 0.0;
    for (ep_moe_ref_h, ep_moe_got_h) |rv, gv| {
        const rf: f32 = @floatCast(@as(f16, @bitCast(rv)));
        const gf: f32 = @floatCast(@as(f16, @bitCast(gv)));
        if (!std.math.isFinite(rf) or !std.math.isFinite(gf)) {
            try out.print("PARITY FAIL cid6_moe non-finite ref={e} got={e}\n", .{ rf, gf });
            return error.VerificationFailed;
        }
        cid6_moe_abs = @max(cid6_moe_abs, @abs(rf - gf));
    }
    if (cid6_moe_abs > 1e-3) {
        try out.print("PARITY FAIL cid6_moe max_abs={e}\n", .{cid6_moe_abs});
        return error.VerificationFailed;
    }
    const t_cid6_moe = std.Io.Timestamp.now(io, .awake);
    for (0..3) |_| {
        try device.submitKernelEx(q, k_cid6_moe, .{ inter_ep / 128, max_ctas_32, 1 }, .{ 256, 1, 1 }, 0, std.mem.asBytes(&mm_moe_64), null, .{ .flush_doorbell = false });
    }
    try device.submitBarrier(q, &.{}, sig);
    try device.waitSignal(q, sig, 10_000_000_000);
    const moe_cid6_ms = @as(f64, @floatFromInt(t_cid6_moe.durationTo(std.Io.Timestamp.now(io, .awake)).nanoseconds)) / (1.0e6 * 3.0);

    // Check indexer_score_i8_bm64 vs bm32_bn64_h4 (m=179, kv=179, dense)
    const im: u32 = 179;
    const ikv: u32 = 179;
    const ih: u32 = 32;
    const idim: u32 = 128;
    const iq_h = try allocator.alloc(i8, @as(usize, im) * ih * idim);
    defer allocator.free(iq_h);
    for (iq_h, 0..) |*v, idx_i| v.* = @intCast(@as(i32, @intCast((idx_i * 13 + 7) % 63)) - 31);
    const ik_h = try allocator.alloc(i8, @as(usize, ikv) * idim);
    defer allocator.free(ik_h);
    for (ik_h, 0..) |*v, idx_i| v.* = @intCast(@as(i32, @intCast((idx_i * 17 + 3) % 63)) - 31);
    const iq_sc_h = try allocator.alloc(f32, @as(usize, im) * ih);
    defer allocator.free(iq_sc_h);
    for (iq_sc_h, 0..) |*v, idx_i| v.* = 0.02 + @as(f32, @floatFromInt(idx_i & 7)) * 0.005;
    const ik_sc_h = try allocator.alloc(f32, ikv);
    defer allocator.free(ik_sc_h);
    for (ik_sc_h, 0..) |*v, idx_i| v.* = 0.03 + @as(f32, @floatFromInt(idx_i & 3)) * 0.004;
    const iw_h = try allocator.alloc(u16, @as(usize, im) * ih);
    defer allocator.free(iw_h);
    for (iw_h, 0..) |*v, idx_i| v.* = @bitCast(@as(f16, @floatCast(0.1 + @as(f32, @floatFromInt(idx_i & 5)) * 0.05)));
    const iq_d = try arena.allocUpload(device, std.mem.sliceAsBytes(iq_h), 256);
    const iq_sc_d = try arena.allocUpload(device, std.mem.sliceAsBytes(iq_sc_h), 256);
    const ik_d = try arena.allocUpload(device, std.mem.sliceAsBytes(ik_h), 256);
    const ik_sc_d = try arena.allocUpload(device, std.mem.sliceAsBytes(ik_sc_h), 256);
    const iw_d = try arena.allocUpload(device, std.mem.sliceAsBytes(iw_h), 256);
    const isc_ref_d = try arena.alloc(@as(usize, im) * ikv * 4, 256);
    const isc_got_d = try arena.alloc(@as(usize, im) * ikv * 4, 256);
    const idx_ref_a = abi.Hix2Ds41IndexerScoreI8Args{
        .q_i8_va = iq_d.va,
        .q_sc_va = iq_sc_d.va,
        .weights_va = iw_d.va,
        .k_i8_va = ik_d.va,
        .k_sc_va = ik_sc_d.va,
        .cand_mask_va = 0,
        .out_scores_va = isc_ref_d.va,
        .m_tokens = im,
        .kv_len = ikv,
        .max_kv_stride = ikv,
        .n_heads = ih,
        .head_dim = idim,
        .use_cand_mask = 0,
        .start_pos = 0,
        .ratio = 1,
        .weight_scale = 1.0,
        .pad0 = 0,
    };
    var idx_got_a = idx_ref_a;
    idx_got_a.out_scores_va = isc_got_d.va;
    try device.submitKernel(q, k_idx_h4, .{ (ikv + 63) / 64, (im + 31) / 32, 1 }, .{ 256, 1, 1 }, 0, std.mem.asBytes(&idx_ref_a), null);
    try device.submitKernel(q, k_idx_bm64, .{ (ikv + 127) / 128, (im + 63) / 64, 1 }, .{ 256, 1, 1 }, 0, std.mem.asBytes(&idx_got_a), sig);
    try device.waitSignal(q, sig, 5_000_000_000);
    const isc_ref_h = try allocator.alloc(f32, @as(usize, im) * ikv);
    defer allocator.free(isc_ref_h);
    const isc_got_h = try allocator.alloc(f32, @as(usize, im) * ikv);
    defer allocator.free(isc_got_h);
    try arena.copyOut(device, std.mem.sliceAsBytes(isc_ref_h), isc_ref_d);
    try arena.copyOut(device, std.mem.sliceAsBytes(isc_got_h), isc_got_d);
    var idx_max_abs: f32 = 0.0;
    for (isc_ref_h, isc_got_h, 0..) |rf, gf, ii| {
        if (rf == -std.math.inf(f32) and gf == -std.math.inf(f32)) continue;
        if (!std.math.isFinite(rf) or !std.math.isFinite(gf)) {
            try out.print("PARITY FAIL idx_bm64 non-finite idx={d} (m={d},k={d}) ref={e} got={e}\n", .{ ii, ii / ikv, ii % ikv, rf, gf });
            return error.VerificationFailed;
        }
        const d = @abs(rf - gf);
        if (d > idx_max_abs) idx_max_abs = d;
        if (d > 1e-2) {
            try out.print("PARITY FAIL idx_bm64 idx={d} (m={d},k={d}) ref={e} got={e}\n", .{ ii, ii / ikv, ii % ikv, rf, gf });
            return error.VerificationFailed;
        }
    }

    try out.print(
        "  [Wave3E parity+bench] plain8_2048: old={d:.2}ms new64x128={d:.2}ms (abs={e}) | plain8_47: old={d:.3}ms new={d:.3}ms | cid6_ep8_2048: cid6={d:.2}ms (abs={e}) | idx_bm64_179 max_abs={e}\n",
        .{ p8_old_ms, p8_new_ms, p8_max_abs, p8_old47_ms, p8_new47_ms, moe_cid6_ms, cid6_moe_abs, idx_max_abs },
    );
}

/// Gate 2 standalone 10s microbenchmarks (`hix2 bench deepseek41-kernels --backend metal`).
pub fn runBenchDeepSeek41Kernels(
    allocator: std.mem.Allocator,
    io: std.Io,
    device: hal.DeviceHAL,
    q: hal.QueueHandle,
    sig: *hal.Signal,
    hsaco_dir: []const u8,
    mem_kind: hal.MemKind,
    iters_in: u32,
    out: anytype,
) !void {
    @setEvalBranchQuota(20_000);
    const iters: u32 = if (iters_in > 0) @min(iters_in, 40) else 10;
    const batch: u32 = 16;
    const is_metal = (device.gfxTarget(0) == hal.METAL_GFX_TARGET);
    const k = try MetalKernels.loadEx(allocator, io, device, hsaco_dir, is_metal);
    var arena = try arena_mod.VramArena.init(device, 0, 2200 * 1024 * 1024, mem_kind);
    defer arena.deinit(device);

    const R: u32 = 5120;
    const K: u32 = 5120;
    const M_PF: u32 = 256;
    const V: u32 = 129_280;
    var synth = try buildSynthV6(allocator, R, K, &.{ 1, 2, 5, 6, 17, 23, 33, 38 }, 1, true, 0, 0xBEEF_1234);
    defer synth.deinit();

    const blob_dev = try arena.allocUpload(device, synth.blob, 256);
    var desc_host: [1]abi.Hix2Hi2V6Desc = undefined;
    try hi2_blob.fillV6DescsFromBlob(synth.blob, blob_dev.va, &desc_host);
    const desc_dev = try arena.allocUpload(device, std.mem.sliceAsBytes(&desc_host), 128);

    var synth_p8 = try buildSynthV6(allocator, R, K, &.{23}, 1, true, 0, 0xCAFE_1111);
    defer synth_p8.deinit();
    const blob_p8 = try arena.allocUpload(device, synth_p8.blob, 256);
    var desc_p8_h: [1]abi.Hix2Hi2V6Desc = undefined;
    try hi2_blob.fillV6DescsFromBlob(synth_p8.blob, blob_p8.va, &desc_p8_h);
    const desc_p8_d = try arena.allocUpload(device, std.mem.sliceAsBytes(&desc_p8_h), 128);
    const v6_mod_rdna_opt: ?hal.ModuleHandle = if (!is_metal) try device.loadHsacoFile(allocator, io, 0, hsaco_dir, "hi2_v6.hsaco") else null;

    const x_f16 = try arena.alloc(@as(usize, M_PF) * K * 2, 256);
    const x_i8 = try arena.alloc(@as(usize, M_PF) * K, 256);
    const x_sc = try arena.alloc(@as(usize, M_PF) * 4, 128);
    const w_i8 = try arena.alloc(@as(usize, R) * K, 256);
    const out_buf = try arena.alloc(@as(usize, M_PF) * R * 2, 256);
    const lm_w = try arena.alloc(@as(usize, V) * K * 2, 256);
    const lm_out = try arena.alloc(@as(usize, V) * 6 * 4, 256);
    const q_mla = try arena.alloc(@as(usize, M_PF) * 64 * 512 * 2, 256);
    const kv_mla = try arena.alloc(@as(usize, 2048) * 512 * 2, 256);
    const sel_mla = try arena.alloc(@as(usize, M_PF) * 512 * 4, 256);
    const sink_mla = try arena.alloc(64 * 4, 256);
    const o_mla = try arena.alloc(@as(usize, M_PF) * 64 * 512 * 2, 256);

    const d_args = abi.Hix2V5GemvA8Args{
        .x_i8_va = x_i8.va,
        .x_sc_va = x_sc.va,
        .desc_va = desc_dev.va,
        .router_ids_va = 0,
        .out_va = out_buf.va,
        .m_tokens = 1,
        .out_stride = R,
        .expert_mod = 1,
        .x_src_div = 1,
        .out_f32 = 0,
        .use_slc = 0,
    };
    const bx_sk8: u32 = if (is_metal) 256 else 128;
    for (0..3) |_| {
        for (0..batch) |_| {
            try device.submitKernelEx(q, k.v6_gemv_a8_sk8, .{ R / 16, 1, 1 }, .{ bx_sk8, 1, 1 }, 0, std.mem.asBytes(&d_args), null, .{ .flush_doorbell = false });
        }
        try device.submitBarrier(q, &.{}, sig);
        try device.waitSignal(q, sig, 5_000_000_000);
    }
    const t0 = std.Io.Timestamp.now(io, .awake);
    for (0..iters) |_| {
        for (0..batch) |_| {
            try device.submitKernelEx(q, k.v6_gemv_a8_sk8, .{ R / 16, 1, 1 }, .{ bx_sk8, 1, 1 }, 0, std.mem.asBytes(&d_args), null, .{ .flush_doorbell = false });
        }
        try device.submitBarrier(q, &.{}, sig);
        try device.waitSignal(q, sig, 5_000_000_000);
    }
    const gemv_ms = @as(f64, @floatFromInt(t0.durationTo(std.Io.Timestamp.now(io, .awake)).nanoseconds)) / (1.0e6 * @as(f64, @floatFromInt(iters * batch)));
    const bw_gbs = (@as(f64, @floatFromInt(synth.blob.len)) / 1.0e9) / (gemv_ms * 1.0e-3);

    const t_sk16 = std.Io.Timestamp.now(io, .awake);
    const k_sk16 = if (is_metal) k.v6_gemv_a8_sk16 else k.v6_gemv_a8_sk8;
    const bx_sk16: u32 = if (is_metal) 512 else 128;
    for (0..iters) |_| {
        for (0..batch) |_| {
            try device.submitKernelEx(q, k_sk16, .{ R / 16, 1, 1 }, .{ bx_sk16, 1, 1 }, 0, std.mem.asBytes(&d_args), null, .{ .flush_doorbell = false });
        }
        try device.submitBarrier(q, &.{}, sig);
        try device.waitSignal(q, sig, 5_000_000_000);
    }
    const sk16_ms = @as(f64, @floatFromInt(t_sk16.durationTo(std.Io.Timestamp.now(io, .awake)).nanoseconds)) / (1.0e6 * @as(f64, @floatFromInt(iters * batch)));
    const sk16_bw = (@as(f64, @floatFromInt(synth.blob.len)) / 1.0e9) / (sk16_ms * 1.0e-3);

    var d41_sk16_ms: f64 = 0.0;
    if (is_metal) {
        const t_d41_sk16 = std.Io.Timestamp.now(io, .awake);
        for (0..iters) |_| {
            for (0..batch) |_| {
                try device.submitKernelEx(q, k.v6_gemv_a8_dsv41_sk16, .{ R / 16, 1, 1 }, .{ 512, 1, 1 }, 0, std.mem.asBytes(&d_args), null, .{ .flush_doorbell = false });
            }
            try device.submitBarrier(q, &.{}, sig);
            try device.waitSignal(q, sig, 5_000_000_000);
        }
        d41_sk16_ms = @as(f64, @floatFromInt(t_d41_sk16.durationTo(std.Io.Timestamp.now(io, .awake)).nanoseconds)) / (1.0e6 * @as(f64, @floatFromInt(iters * batch)));
    }

    const LmArgs = extern struct {
        x_va: u64,
        w_va: u64,
        out_va: u64,
        m_tokens: u32,
        n_rows: u32,
        k_cols: u32,
        w_is_bf16: u32,
        out_f32: u32,
        pad0: u32 = 0,
    };
    var d6_args = d_args;
    d6_args.m_tokens = 6;
    const t_sk16_6x = std.Io.Timestamp.now(io, .awake);
    for (0..iters) |_| {
        for (0..batch) |_| {
            try device.submitKernelEx(q, k_sk16, .{ R / 16, 6, 1 }, .{ bx_sk16, 1, 1 }, 0, std.mem.asBytes(&d6_args), null, .{ .flush_doorbell = false });
        }
        try device.submitBarrier(q, &.{}, sig);
        try device.waitSignal(q, sig, 5_000_000_000);
    }
    const sk16_6x_ms = @as(f64, @floatFromInt(t_sk16_6x.durationTo(std.Io.Timestamp.now(io, .awake)).nanoseconds)) / (1.0e6 * @as(f64, @floatFromInt(iters * batch)));

    const k_sk16_m8 = if (is_metal) k.v6_gemv_a8_sk16_m8 else try device.getKernel(v6_mod_rdna_opt.?, "hix2_v6_gemv_a8_m8");
    const bx_sk16_m8: u32 = if (is_metal) 512 else 256;
    const gx_sk16_m8: u32 = R / 16;
    const t_sk16_m6 = std.Io.Timestamp.now(io, .awake);
    for (0..iters) |_| {
        for (0..batch) |_| {
            try device.submitKernelEx(q, k_sk16_m8, .{ gx_sk16_m8, 1, 1 }, .{ bx_sk16_m8, 1, 1 }, 0, std.mem.asBytes(&d6_args), null, .{ .flush_doorbell = false });
        }
        try device.submitBarrier(q, &.{}, sig);
        try device.waitSignal(q, sig, 5_000_000_000);
    }
    const sk16_m6_ms = @as(f64, @floatFromInt(t_sk16_m6.durationTo(std.Io.Timestamp.now(io, .awake)).nanoseconds)) / (1.0e6 * @as(f64, @floatFromInt(iters * batch)));

    var d41_m6_ms: f64 = 0.0;
    if (is_metal) {
        const t_sk16_m8_d41 = std.Io.Timestamp.now(io, .awake);
        for (0..iters) |_| {
            for (0..batch) |_| {
                try device.submitKernelEx(q, k.v6_gemv_a8_dsv41_sk16_m8, .{ R / 16, 1, 1 }, .{ 512, 1, 1 }, 0, std.mem.asBytes(&d6_args), null, .{ .flush_doorbell = false });
            }
            try device.submitBarrier(q, &.{}, sig);
            try device.waitSignal(q, sig, 5_000_000_000);
        }
        d41_m6_ms = @as(f64, @floatFromInt(t_sk16_m8_d41.durationTo(std.Io.Timestamp.now(io, .awake)).nanoseconds)) / (1.0e6 * @as(f64, @floatFromInt(iters * batch)));
    }

    const lm_args = LmArgs{ .x_va = x_f16.va, .w_va = lm_w.va, .out_va = lm_out.va, .m_tokens = 1, .n_rows = V, .k_cols = K, .w_is_bf16 = 1, .out_f32 = 1 };
    for (0..2) |_| {
        try device.submitKernel(q, k.dense_bf16_gemv, .{ (V + 3) / 4, 1, 1 }, .{ 128, 1, 1 }, 0, std.mem.asBytes(&lm_args), sig);
        try device.waitSignal(q, sig, 5_000_000_000);
    }
    const t_lm = std.Io.Timestamp.now(io, .awake);
    for (0..iters) |_| {
        try device.submitKernel(q, k.dense_bf16_gemv, .{ (V + 3) / 4, 1, 1 }, .{ 128, 1, 1 }, 0, std.mem.asBytes(&lm_args), sig);
        try device.waitSignal(q, sig, 5_000_000_000);
    }
    const lm_ms = @as(f64, @floatFromInt(t_lm.durationTo(std.Io.Timestamp.now(io, .awake)).nanoseconds)) / (1.0e6 * @as(f64, @floatFromInt(iters)));
    const lm_gb = (@as(f64, V) * @as(f64, K) * 2.0 / 1.0e9);

    const lm6_args = LmArgs{ .x_va = x_f16.va, .w_va = lm_w.va, .out_va = lm_out.va, .m_tokens = 6, .n_rows = V, .k_cols = K, .w_is_bf16 = 1, .out_f32 = 1, .pad0 = 1 };
    const t_lm6 = std.Io.Timestamp.now(io, .awake);
    for (0..iters) |_| {
        try device.submitKernel(q, k.dense_bf16_gemv, .{ (V + 3) / 4, 1, 1 }, .{ 128, 1, 1 }, 0, std.mem.asBytes(&lm6_args), sig);
        try device.waitSignal(q, sig, 5_000_000_000);
    }
    const lm6_ms = @as(f64, @floatFromInt(t_lm6.durationTo(std.Io.Timestamp.now(io, .awake)).nanoseconds)) / (1.0e6 * @as(f64, @floatFromInt(iters)));

    const fw_args = abi.Hix2FwhtQuantI8Args{
        .x_va = x_f16.va,
        .inv_col_scale_va = 0,
        .experts_desc_va = 0,
        .router_ids_va = 0,
        .out_i8_va = x_i8.va,
        .out_sc_va = x_sc.va,
        .n_rows = 1,
        .x_src_div = 1,
        .expert_mod = 1,
        .k_cols = K,
        .rot_in = 128,
        .swiglu_mode = abi.HIX2_ACT_SWIGLU_NONE,
        .gate_cap = 0.0,
        .up_cap = 0.0,
        .col_off = 0,
        .seed = hi2_v6.SEED_COL,
    };
    const t_fw = std.Io.Timestamp.now(io, .awake);
    for (0..iters) |_| {
        for (0..batch) |_| {
            try device.submitKernelEx(q, k.fwht_quant_i8, .{ 1, 1, 1 }, .{ 256, 1, 1 }, 0, std.mem.asBytes(&fw_args), null, .{ .flush_doorbell = false });
        }
        try device.submitBarrier(q, &.{}, sig);
        try device.waitSignal(q, sig, 5_000_000_000);
    }
    const fw_ms = @as(f64, @floatFromInt(t_fw.durationTo(std.Io.Timestamp.now(io, .awake)).nanoseconds)) / (1.0e6 * @as(f64, @floatFromInt(iters * batch)));
    if (k.ds41_rmsnorm_fwht_i8) |rf_k| {
        const rf_w_h = try allocator.alloc(u16, K);
        defer allocator.free(rf_w_h);
        for (rf_w_h, 0..) |*wv, wi| wv.* = @as(u16, 0x3F80) +% @as(u16, @intCast(wi & 0x3F));
        const rf_w = try arena.allocUpload(device, std.mem.sliceAsBytes(rf_w_h), 256);
        const rf_ref_f16 = try arena.alloc(K * 2, 256);
        const rf_got_f16 = try arena.alloc(K * 2, 256);
        const rf_ref_i8 = try arena.alloc(K, 256);
        const rf_got_i8 = try arena.alloc(K, 256);
        const rf_ref_sc = try arena.alloc(4, 256);
        const rf_got_sc = try arena.alloc(4, 256);
        try device.submitKernel(q, k.rmsnorm, .{ 1, 1, 1 }, .{ 256, 1, 1 }, 0, std.mem.asBytes(&abi.Hix2Ds41RmsNormArgs{
            .x_va = x_f16.va,
            .w_va = rf_w.va,
            .out_va = rf_ref_f16.va,
            .m_tokens = 1,
            .hidden = K,
            .in_stride = K,
            .out_stride = K,
            .w_is_bf16 = 1,
            .in_is_f32 = 0,
            .out_is_f32 = 0,
            .eps = 1e-6,
        }), sig);
        var fw_rf = fw_args;
        fw_rf.x_va = rf_ref_f16.va;
        fw_rf.out_i8_va = rf_ref_i8.va;
        fw_rf.out_sc_va = rf_ref_sc.va;
        try device.submitKernel(q, k.fwht_quant_i8, .{ 1, 1, 1 }, .{ 256, 1, 1 }, 0, std.mem.asBytes(&fw_rf), sig);
        try device.submitKernel(q, rf_k, .{ 1, 1, 1 }, .{ 256, 1, 1 }, 0, std.mem.asBytes(&abi.Hix2Ds41RmsNormFwhtArgs{
            .x_va = x_f16.va,
            .w_va = rf_w.va,
            .out_f16_va = rf_got_f16.va,
            .out_i8_va = rf_got_i8.va,
            .out_sc_va = rf_got_sc.va,
            .prev_gates_va = 0,
            .m_tokens = 1,
            .hidden = K,
            .in_stride = K,
            .w_is_bf16 = 1,
            .in_is_f32 = 0,
            .rot_in = 128,
            .col_off = 0,
            .seed = hi2_v6.SEED_COL,
            .eps = 1e-6,
            .has_prev = 0,
        }), sig);
        try device.waitSignal(q, sig, 5_000_000_000);
        const rf_ri8 = try allocator.alloc(i8, K);
        defer allocator.free(rf_ri8);
        const rf_gi8 = try allocator.alloc(i8, K);
        defer allocator.free(rf_gi8);
        var rf_rsc: [1]f32 = undefined;
        var rf_gsc: [1]f32 = undefined;
        try arena.copyOut(device, std.mem.sliceAsBytes(rf_ri8), rf_ref_i8);
        try arena.copyOut(device, std.mem.sliceAsBytes(rf_gi8), rf_got_i8);
        try arena.copyOut(device, std.mem.sliceAsBytes(&rf_rsc), rf_ref_sc);
        try arena.copyOut(device, std.mem.sliceAsBytes(&rf_gsc), rf_got_sc);
        var max_i8_diff: i32 = 0;
        for (rf_ri8, rf_gi8) |rv, gv| {
            const d = @as(i32, rv) - @as(i32, gv);
            const ad = if (d < 0) -d else d;
            if (ad > max_i8_diff) max_i8_diff = ad;
        }
        const sc_rel = @abs(rf_rsc[0] - rf_gsc[0]) / @max(@abs(rf_rsc[0]), 1e-12);
        if (max_i8_diff > 1 or sc_rel > 1e-4) {
            try out.print("PARITY FAIL rmsnorm_fwht_i8 max_i8={d} sc_rel={e}\n", .{ max_i8_diff, sc_rel });
            return error.VerificationFailed;
        }

        // Parity check for fused mhc_pre_mix + rmsnorm + fwht_quant_i8 (in_is_f32 == 2)
        const pm_res_h = try allocator.alloc(f32, 4 * K);
        defer allocator.free(pm_res_h);
        for (pm_res_h, 0..) |*rv, ridx| rv.* = @as(f32, @floatFromInt(@as(i32, @intCast((ridx * 13 + 7) % 31)) - 15)) * 0.125;
        const pm_gates_h = [24]f32{ 0.4, 0.3, 0.2, 0.1, 1, 1, 1, 1, 0.25, 0.25, 0.25, 0.25, 0.25, 0.25, 0.25, 0.25, 0.25, 0.25, 0.25, 0.25, 0.25, 0.25, 0.25, 0.25 };
        const pm_res = try arena.allocUpload(device, std.mem.sliceAsBytes(pm_res_h), 256);
        const pm_gates = try arena.allocUpload(device, std.mem.sliceAsBytes(&pm_gates_h), 128);
        const pm_lin = try arena.alloc(K * 4, 256);
        try device.submitKernel(q, k.mhc_pre_mix, .{ 1, (K + 255) / 256, 1 }, .{ 256, 1, 1 }, 0, std.mem.asBytes(&abi.Hix2Ds41MhcPreMixArgs{
            .res_va = pm_res.va,
            .prev_gates_va = pm_gates.va,
            .out_va = pm_lin.va,
            .m_tokens = 1,
            .hidden = K,
            .has_prev = 1,
            .io_flags = 3,
        }), null);
        try device.submitKernel(q, k.rmsnorm, .{ 1, 1, 1 }, .{ 256, 1, 1 }, 0, std.mem.asBytes(&abi.Hix2Ds41RmsNormArgs{
            .x_va = pm_lin.va,
            .w_va = rf_w.va,
            .out_va = rf_ref_f16.va,
            .m_tokens = 1,
            .hidden = K,
            .in_stride = K,
            .out_stride = K,
            .w_is_bf16 = 1,
            .in_is_f32 = 1,
            .out_is_f32 = 0,
            .eps = 1e-6,
        }), null);
        try device.submitKernel(q, k.fwht_quant_i8, .{ 1, 1, 1 }, .{ 256, 1, 1 }, 0, std.mem.asBytes(&fw_rf), null);
        try device.submitKernel(q, rf_k, .{ 1, 1, 1 }, .{ 256, 1, 1 }, 0, std.mem.asBytes(&abi.Hix2Ds41RmsNormFwhtArgs{
            .x_va = pm_res.va,
            .w_va = rf_w.va,
            .out_f16_va = rf_got_f16.va,
            .out_i8_va = rf_got_i8.va,
            .out_sc_va = rf_got_sc.va,
            .prev_gates_va = pm_gates.va,
            .m_tokens = 1,
            .hidden = K,
            .in_stride = 4 * K,
            .w_is_bf16 = 1,
            .in_is_f32 = 2,
            .rot_in = 128,
            .col_off = 0,
            .seed = hi2_v6.SEED_COL,
            .eps = 1e-6,
            .has_prev = 1,
        }), sig);
        try device.waitSignal(q, sig, 5_000_000_000);
        try arena.copyOut(device, std.mem.sliceAsBytes(rf_ri8), rf_ref_i8);
        try arena.copyOut(device, std.mem.sliceAsBytes(rf_gi8), rf_got_i8);
        try arena.copyOut(device, std.mem.sliceAsBytes(&rf_rsc), rf_ref_sc);
        try arena.copyOut(device, std.mem.sliceAsBytes(&rf_gsc), rf_got_sc);
        var pm_i8_diff: i32 = 0;
        for (rf_ri8, rf_gi8) |rv, gv| {
            const d = @as(i32, rv) - @as(i32, gv);
            const ad = if (d < 0) -d else d;
            if (ad > pm_i8_diff) pm_i8_diff = ad;
        }
        const pm_sc_rel = @abs(rf_rsc[0] - rf_gsc[0]) / @max(@abs(rf_rsc[0]), 1e-12);
        if (pm_i8_diff > 1 or pm_sc_rel > 1e-4) {
            try out.print("PARITY FAIL pre_mix_rmsnorm_fwht max_i8={d} sc_rel={e}\n", .{ pm_i8_diff, pm_sc_rel });
            return error.VerificationFailed;
        }
        if (k.moe_accum_mhc_combine) |am_k| {
            const am_rt_h = try allocator.alloc(u16, 6 * K);
            defer allocator.free(am_rt_h);
            for (am_rt_h, 0..) |*rv, ri| rv.* = @bitCast(@as(f16, @floatCast(@as(f32, @floatFromInt(@as(i32, @intCast((ri * 5 + 3) % 19)) - 9)) * 0.1)));
            const am_rt_d = try arena.allocUpload(device, std.mem.sliceAsBytes(am_rt_h), 256);
            const am_sh_d = try arena.allocUpload(device, std.mem.sliceAsBytes(am_rt_h[0..K]), 256);
            const am_wts_h = [6]f32{ 0.3, 0.25, 0.2, 0.1, 0.1, 0.05 };
            const am_wts_d = try arena.allocUpload(device, std.mem.sliceAsBytes(&am_wts_h), 128);
            const am_res_ref = try arena.allocUpload(device, std.mem.sliceAsBytes(pm_res_h), 256);
            const am_res_got = try arena.allocUpload(device, std.mem.sliceAsBytes(pm_res_h), 256);
            const am_delta = try arena.alloc(K * 2, 256);
            try device.submitKernel(q, k.moe_accum, .{ 1, (K + 255) / 256, 1 }, .{ 256, 1, 1 }, 0, std.mem.asBytes(&abi.Hix2Ds41MoeAccumArgs{
                .routed_va = am_rt_d.va,
                .shared_va = am_sh_d.va,
                .weights_va = am_wts_d.va,
                .out_va = am_delta.va,
                .m_tokens = 1,
                .hidden = K,
                .top_k = 6,
                .has_shared = 1,
            }), sig);
            try device.submitKernel(q, k.mhc_combine, .{ 1, (K + 255) / 256, 1 }, .{ 256, 1, 1 }, 0, std.mem.asBytes(&abi.Hix2Ds41MhcCombineArgs{
                .res_va = am_res_ref.va,
                .delta_va = am_delta.va,
                .gates_va = pm_gates.va,
                .m_tokens = 1,
                .hidden = K,
                .res_is_f32 = 1,
                .pad0 = 0,
            }), sig);
            try device.submitKernel(q, am_k, .{ 1, (K + 255) / 256, 1 }, .{ 256, 1, 1 }, 0, std.mem.asBytes(&abi.Hix2Ds41MoeAccumMhcArgs{
                .routed_va = am_rt_d.va,
                .shared_va = am_sh_d.va,
                .weights_va = am_wts_d.va,
                .res_va = am_res_got.va,
                .gates_va = pm_gates.va,
                .m_tokens = 1,
                .hidden = K,
                .top_k = 6,
                .has_shared = 1,
                .res_is_f32 = 1,
                .pad0 = 0,
            }), sig);
            try device.waitSignal(q, sig, 5_000_000_000);
            const am_ref_h = try allocator.alloc(f32, 4 * K);
            defer allocator.free(am_ref_h);
            const am_got_h = try allocator.alloc(f32, 4 * K);
            defer allocator.free(am_got_h);
            try arena.copyOut(device, std.mem.sliceAsBytes(am_ref_h), am_res_ref);
            try arena.copyOut(device, std.mem.sliceAsBytes(am_got_h), am_res_got);
            var am_diff: f64 = 0.0;
            for (am_ref_h, am_got_h) |rv, gv| {
                const d = @abs(@as(f64, rv) - @as(f64, gv));
                if (d > am_diff) am_diff = d;
            }
            if (am_diff > 1e-4) {
                try out.print("PARITY FAIL moe_accum_mhc_combine={e}\n", .{am_diff});
                return error.VerificationFailed;
            }
        }
    }

    const dec_args = abi.Hix2V6DecodeToI8Args{ .desc_va = desc_dev.va, .out_i8_va = w_i8.va, .r0 = 0, .ns = R, .n_kt = K / 16, ._pad = 0 };
    const pf_args = abi.Hix2V6PfDot4Args{
        .x_q_va = x_i8.va,
        .x_sc_va = x_sc.va,
        .w_i8_va = w_i8.va,
        .blk_scale_va = 0,
        .row_scale_va = desc_host[0].row_scale_va,
        .out_va = out_buf.va,
        .M = M_PF,
        .ns = R,
        .K = K,
        .out_stride = R,
        .blk_k = 0,
        .n_blk = 0,
        .flags = abi.HIX2_V6_PF_FLAG_APPLY_RS,
        .split_k = 1,
    };
    const dec_grid: [3]u32 = .{ ((R / 16) * (K / 16) + 7) / 8, 1, 1 };
    const pf_grid: [3]u32 = .{ (R + 31) / 32, (M_PF + 63) / 64, 1 };
    var pf_ms: f64 = 0.0;
    var tflops: f64 = 0.0;
    var p1_ms: f64 = 0.0;
    var p2_ms: f64 = 0.0;
    var p2_64_ms: f64 = 0.0;
    var p2_64_tflops: f64 = 0.0;
    var tg_ms: f64 = 0.0;
    var tg_tflops: f64 = 0.0;
    if (is_metal) {
        for (0..3) |_| {
            try device.submitKernel(q, k.v6_decode_i8_nosoa, dec_grid, .{ 256, 1, 1 }, 0, std.mem.asBytes(&dec_args), null);
            try device.submitKernel(q, k.v6_pf_nax_64x32, pf_grid, .{ 128, 1, 1 }, 0, std.mem.asBytes(&pf_args), sig);
            try device.waitSignal(q, sig, 5_000_000_000);
        }
        const t1 = std.Io.Timestamp.now(io, .awake);
        for (0..iters) |_| {
            try device.submitKernelEx(q, k.v6_decode_i8_nosoa, dec_grid, .{ 256, 1, 1 }, 0, std.mem.asBytes(&dec_args), null, .{ .flush_doorbell = false });
            try device.submitKernelEx(q, k.v6_pf_nax_64x32, pf_grid, .{ 128, 1, 1 }, 0, std.mem.asBytes(&pf_args), null, .{ .flush_doorbell = false });
            try device.submitBarrier(q, &.{}, sig);
            try device.waitSignal(q, sig, 5_000_000_000);
        }
        pf_ms = @as(f64, @floatFromInt(t1.durationTo(std.Io.Timestamp.now(io, .awake)).nanoseconds)) / (1.0e6 * @as(f64, @floatFromInt(iters)));
        tflops = (2.0 * @as(f64, M_PF) * @as(f64, R) * @as(f64, K) / 1.0e12) / (pf_ms * 1.0e-3);

        const t_p1 = std.Io.Timestamp.now(io, .awake);
        for (0..iters) |_| {
            try device.submitKernelEx(q, k.v6_decode_i8_nosoa, dec_grid, .{ 256, 1, 1 }, 0, std.mem.asBytes(&dec_args), null, .{ .flush_doorbell = false });
            try device.submitBarrier(q, &.{}, sig);
            try device.waitSignal(q, sig, 5_000_000_000);
        }
        p1_ms = @as(f64, @floatFromInt(t_p1.durationTo(std.Io.Timestamp.now(io, .awake)).nanoseconds)) / (1.0e6 * @as(f64, @floatFromInt(iters)));

        const t_p2 = std.Io.Timestamp.now(io, .awake);
        for (0..iters) |_| {
            try device.submitKernelEx(q, k.v6_pf_nax_64x32, pf_grid, .{ 128, 1, 1 }, 0, std.mem.asBytes(&pf_args), null, .{ .flush_doorbell = false });
            try device.submitBarrier(q, &.{}, sig);
            try device.waitSignal(q, sig, 5_000_000_000);
        }
        p2_ms = @as(f64, @floatFromInt(t_p2.durationTo(std.Io.Timestamp.now(io, .awake)).nanoseconds)) / (1.0e6 * @as(f64, @floatFromInt(iters)));

        const pf64_grid: [3]u32 = .{ (R + 63) / 64, (M_PF + 63) / 64, 1 };
        const t_p2_64 = std.Io.Timestamp.now(io, .awake);
        for (0..iters) |_| {
            try device.submitKernelEx(q, k.v6_pf_nax_64x64, pf64_grid, .{ 128, 1, 1 }, 0, std.mem.asBytes(&pf_args), null, .{ .flush_doorbell = false });
            try device.submitBarrier(q, &.{}, sig);
            try device.waitSignal(q, sig, 5_000_000_000);
        }
        p2_64_ms = @as(f64, @floatFromInt(t_p2_64.durationTo(std.Io.Timestamp.now(io, .awake)).nanoseconds)) / (1.0e6 * @as(f64, @floatFromInt(iters)));
        p2_64_tflops = (2.0 * @as(f64, M_PF) * @as(f64, R) * @as(f64, K) / 1.0e12) / (p2_64_ms * 1.0e-3);

        var tg_pf_args = d_args;
        tg_pf_args.m_tokens = M_PF;
        const t_tg = std.Io.Timestamp.now(io, .awake);
        for (0..iters) |_| {
            try device.submitKernelEx(q, k.v6_pf_tg_nax_64x64, .{ (R + 63) / 64, (M_PF + 63) / 64, 1 }, .{ 256, 1, 1 }, 0, std.mem.asBytes(&tg_pf_args), null, .{ .flush_doorbell = false });
            try device.submitBarrier(q, &.{}, sig);
            try device.waitSignal(q, sig, 5_000_000_000);
        }
        tg_ms = @as(f64, @floatFromInt(t_tg.durationTo(std.Io.Timestamp.now(io, .awake)).nanoseconds)) / (1.0e6 * @as(f64, @floatFromInt(iters)));
        tg_tflops = (2.0 * @as(f64, M_PF) * @as(f64, R) * @as(f64, K) / 1.0e12) / (tg_ms * 1.0e-3);
    } else {
        const bm64_bn128_k = try device.getKernel(v6_mod_rdna_opt.?, "hix2_v6_gemm_a8_bm64_bn128_plain8");
        const rdna_pf_args = abi.Hix2V5GemmA8Args{
            .x_i8_va = x_i8.va,
            .x_sc_va = x_sc.va,
            .sorted_ids_va = 0,
            .cta_info_va = 0,
            .num_ctas_va = 0,
            .descs_va = desc_p8_d.va,
            .out_va = out_buf.va,
            .pairs = M_PF,
            .x_src_div = 1,
            .out_stride = R,
            .expert_mod = 0,
            .out_f32 = 0,
            .split_k = 0,
        };
        const t_tg = std.Io.Timestamp.now(io, .awake);
        for (0..iters) |_| {
            try device.submitKernelEx(q, bm64_bn128_k, .{ (R + 127) / 128, (M_PF + 63) / 64, 1 }, .{ 256, 1, 1 }, 0, std.mem.asBytes(&rdna_pf_args), null, .{ .flush_doorbell = false });
            try device.submitBarrier(q, &.{}, sig);
            try device.waitSignal(q, sig, 5_000_000_000);
        }
        tg_ms = @as(f64, @floatFromInt(t_tg.durationTo(std.Io.Timestamp.now(io, .awake)).nanoseconds)) / (1.0e6 * @as(f64, @floatFromInt(iters)));
        tg_tflops = (2.0 * @as(f64, M_PF) * @as(f64, R) * @as(f64, K) / 1.0e12) / (tg_ms * 1.0e-3);
        pf_ms = tg_ms;
        tflops = tg_tflops;
    }

    var d_args_p8 = d_args;
    d_args_p8.desc_va = desc_p8_d.va;
    const p8_k = if (is_metal) k.v6_gemv_a8_sk8 else k.v6_gemv_a8_bucketed;
    const bx_p8: u32 = if (is_metal) 256 else 128;
    const t_p8 = std.Io.Timestamp.now(io, .awake);
    for (0..iters) |_| {
        for (0..batch) |_| {
            try device.submitKernelEx(q, p8_k, .{ R / 16, 1, 1 }, .{ bx_p8, 1, 1 }, 0, std.mem.asBytes(&d_args_p8), null, .{ .flush_doorbell = false });
        }
        try device.submitBarrier(q, &.{}, sig);
        try device.waitSignal(q, sig, 5_000_000_000);
    }
    const p8_ms = @as(f64, @floatFromInt(t_p8.durationTo(std.Io.Timestamp.now(io, .awake)).nanoseconds)) / (1.0e6 * @as(f64, @floatFromInt(iters * batch)));
    const p8_bw = (@as(f64, @floatFromInt(synth_p8.blob.len)) / 1.0e9) / (p8_ms * 1.0e-3);

    const sel_init = try allocator.alloc(i32, @as(usize, M_PF) * 512);
    defer allocator.free(sel_init);
    for (sel_init, 0..) |*sv, si| sv.* = @intCast((si * 3 + 1) % 2048);
    try arena.copyIn(device, sel_mla, std.mem.sliceAsBytes(sel_init));

    const mla_args = abi.Hix2Ds41SparseMlaArgs{
        .q_va = q_mla.va,
        .window_va = kv_mla.va,
        .recent_kv_va = kv_mla.va,
        .main_kv_va = kv_mla.va,
        .selected_va = sel_mla.va,
        .sink_va = sink_mla.va,
        .out_va = o_mla.va,
        .m_tokens = 1,
        .start_pos = 1500,
        .n_heads = 64,
        .head_dim = 512,
        .window_cap = 128,
        .ratio = 2,
        .selected_k = 512,
        .selected_stride = 512,
        .prefill_kv_len = 0,
        .scale = 0.044194,
    };
    const t_mla = std.Io.Timestamp.now(io, .awake);
    for (0..iters) |_| {
        for (0..batch) |_| {
            try device.submitKernelEx(q, k.sparse_mla, .{ 64, 1, 1 }, .{ 128, 1, 1 }, 0, std.mem.asBytes(&mla_args), null, .{ .flush_doorbell = false });
        }
        try device.submitBarrier(q, &.{}, sig);
        try device.waitSignal(q, sig, 5_000_000_000);
    }
    const mla_ms = @as(f64, @floatFromInt(t_mla.durationTo(std.Io.Timestamp.now(io, .awake)).nanoseconds)) / (1.0e6 * @as(f64, @floatFromInt(iters * batch)));
    var mla_mqa_m1_ms: f64 = 0.0;
    var mla_pf_base_ms: f64 = 0.0;
    var mla_pf_mqa_ms: f64 = 0.0;
    var mla_pf8_base_ms: f64 = 0.0;
    var mla_pf8_mqa_ms: f64 = 0.0;
    var mla_sk_m2k_ms: f64 = 0.0;
    var mla_sk_i8_m2k_ms: f64 = 0.0;
    if (!is_metal and k.sparse_mla_mqa8.symbol_ptr != 0) {
        const t_mqa1 = std.Io.Timestamp.now(io, .awake);
        for (0..iters) |_| {
            for (0..batch) |_| {
                try device.submitKernelEx(q, k.sparse_mla_mqa8, .{ 8, 1, 1 }, .{ 256, 1, 1 }, 0, std.mem.asBytes(&mla_args), null, .{ .flush_doorbell = false });
            }
            try device.submitBarrier(q, &.{}, sig);
            try device.waitSignal(q, sig, 5_000_000_000);
        }
        mla_mqa_m1_ms = @as(f64, @floatFromInt(t_mqa1.durationTo(std.Io.Timestamp.now(io, .awake)).nanoseconds)) / (1.0e6 * @as(f64, @floatFromInt(iters * batch)));

        var mla_pf_args = mla_args;
        mla_pf_args.m_tokens = M_PF;
        const t_mlapf = std.Io.Timestamp.now(io, .awake);
        for (0..3) |_| {
            try device.submitKernelEx(q, k.sparse_mla, .{ 64, M_PF, 1 }, .{ 128, 1, 1 }, 0, std.mem.asBytes(&mla_pf_args), null, .{ .flush_doorbell = false });
            try device.submitBarrier(q, &.{}, sig);
            try device.waitSignal(q, sig, 5_000_000_000);
        }
        mla_pf_base_ms = @as(f64, @floatFromInt(t_mlapf.durationTo(std.Io.Timestamp.now(io, .awake)).nanoseconds)) / (1.0e6 * 3.0);

        const t_mqapf = std.Io.Timestamp.now(io, .awake);
        for (0..3) |_| {
            try device.submitKernelEx(q, k.sparse_mla_mqa8, .{ 8, M_PF, 1 }, .{ 256, 1, 1 }, 0, std.mem.asBytes(&mla_pf_args), null, .{ .flush_doorbell = false });
            try device.submitBarrier(q, &.{}, sig);
            try device.waitSignal(q, sig, 5_000_000_000);
        }
        mla_pf_mqa_ms = @as(f64, @floatFromInt(t_mqapf.durationTo(std.Io.Timestamp.now(io, .awake)).nanoseconds)) / (1.0e6 * 3.0);

        mla_pf_args.n_heads = 8;
        const t_mla8 = std.Io.Timestamp.now(io, .awake);
        for (0..5) |_| {
            try device.submitKernelEx(q, k.sparse_mla, .{ 8, M_PF, 1 }, .{ 128, 1, 1 }, 0, std.mem.asBytes(&mla_pf_args), null, .{ .flush_doorbell = false });
            try device.submitBarrier(q, &.{}, sig);
            try device.waitSignal(q, sig, 5_000_000_000);
        }
        mla_pf8_base_ms = @as(f64, @floatFromInt(t_mla8.durationTo(std.Io.Timestamp.now(io, .awake)).nanoseconds)) / (1.0e6 * 5.0);

        const t_mqa8 = std.Io.Timestamp.now(io, .awake);
        for (0..5) |_| {
            try device.submitKernelEx(q, k.sparse_mla_mqa8, .{ 1, M_PF, 1 }, .{ 256, 1, 1 }, 0, std.mem.asBytes(&mla_pf_args), null, .{ .flush_doorbell = false });
            try device.submitBarrier(q, &.{}, sig);
            try device.waitSignal(q, sig, 5_000_000_000);
        }
        mla_pf8_mqa_ms = @as(f64, @floatFromInt(t_mqa8.durationTo(std.Io.Timestamp.now(io, .awake)).nanoseconds)) / (1.0e6 * 5.0);

        // Prefill MLA microbench matching TP=8 Wave 3J shape: m=2048, n_heads=8, head_dim=512,
        // swa=128, sel=512, split_k=1 over a 160 MiB KV pool (> 128 MiB MALL on gfx1030).
        const mla_rdna_mod = try device.loadHsacoFile(allocator, io, 0, hsaco_dir, "dsv41_sparse_mla.hsaco");
        if (device.getKernel(mla_rdna_mod, "hix2_ds41_sparse_mla_mqa8_splitk") catch null) |sk_k| {
            const m2k: u32 = 2048;
            const kv2k_rows: u32 = 163_840;
            const kv2k_h = try allocator.alloc(u16, @as(usize, kv2k_rows) * 512);
            defer allocator.free(kv2k_h);
            @memset(kv2k_h, 0x3400);
            const kv2k_dev = try arena.allocUpload(device, std.mem.sliceAsBytes(kv2k_h), 256);
            const sel2k_h = try allocator.alloc(i32, @as(usize, m2k) * 512);
            defer allocator.free(sel2k_h);
            for (0..m2k) |mi| {
                for (0..512) |si| {
                    sel2k_h[mi * 512 + si] = @intCast((mi * 997 + si * 313 + 17) % kv2k_rows);
                }
            }
            const sel2k_dev = try arena.allocUpload(device, std.mem.sliceAsBytes(sel2k_h), 256);
            const sk2k_args = abi.Hix2Ds41SparseMlaMqaArgs{
                .q_va = q_mla.va,
                .window_va = kv_mla.va,
                .recent_kv_va = kv_mla.va,
                .main_kv_va = kv2k_dev.va,
                .selected_va = sel2k_dev.va,
                .sink_va = sink_mla.va,
                .out_va = o_mla.va,
                .partial_o_va = 0,
                .partial_lse_va = 0,
                .m_tokens = m2k,
                .start_pos = 1500,
                .n_heads = 8,
                .head_dim = 512,
                .window_cap = 128,
                .ratio = 2,
                .selected_k = 512,
                .selected_stride = 512,
                .prefill_kv_len = 0,
                .split_k = 1,
                .scale = 0.044194,
                .pad0 = 0,
            };
            for (0..2) |_| {
                try device.submitKernelEx(q, sk_k, .{ 1, m2k, 1 }, .{ 256, 1, 1 }, 0, std.mem.asBytes(&sk2k_args), null, .{ .flush_doorbell = false });
                try device.submitBarrier(q, &.{}, sig);
                try device.waitSignal(q, sig, 5_000_000_000);
            }
            const sk2k_iters: usize = 5;
            const t_sk2k = std.Io.Timestamp.now(io, .awake);
            for (0..sk2k_iters) |_| {
                try device.submitKernelEx(q, sk_k, .{ 1, m2k, 1 }, .{ 256, 1, 1 }, 0, std.mem.asBytes(&sk2k_args), null, .{ .flush_doorbell = false });
                try device.submitBarrier(q, &.{}, sig);
                try device.waitSignal(q, sig, 5_000_000_000);
            }
            mla_sk_m2k_ms = @as(f64, @floatFromInt(t_sk2k.durationTo(std.Io.Timestamp.now(io, .awake)).nanoseconds)) / (1.0e6 * @as(f64, @floatFromInt(sk2k_iters)));

            // INT8 per-32 equivalent (576 B/row = 90 MiB for the same 163,840-row KV pool).
            if ((device.getKernel(mla_rdna_mod, "hix2_ds41_kv_quant_i8_g32") catch null)) |qkv_k| {
                if ((device.getKernel(mla_rdna_mod, "hix2_ds41_sparse_mla_mqa8_splitk_i8") catch null)) |ski8_k| {
                    const kv2k_i8_dev = try arena.alloc(@as(usize, kv2k_rows) * 576, 256);
                    try device.submitKernelEx(q, qkv_k, .{ kv2k_rows, 2, 1 }, .{ 256, 1, 1 }, 0, std.mem.asBytes(&abi.Hix2Ds41KvQuantI8G32Args{
                        .src_f16_va = kv2k_dev.va,
                        .dst_i8_va = kv2k_i8_dev.va,
                        .n_rows = kv2k_rows,
                        .head_dim = 512,
                        .src_stride = 512,
                        .pad0 = 0,
                    }), sig, .{ .flush_doorbell = true });
                    try device.waitSignal(q, sig, 5_000_000_000);
                    var ski8_args = sk2k_args;
                    ski8_args.main_kv_va = kv2k_i8_dev.va;
                    ski8_args.pad0 = abi.HIX2_DS41_MLA_FLAG_MAIN_KV_I8;
                    for (0..2) |_| {
                        try device.submitKernelEx(q, ski8_k, .{ 1, m2k, 1 }, .{ 256, 1, 1 }, 0, std.mem.asBytes(&ski8_args), null, .{ .flush_doorbell = false });
                        try device.submitBarrier(q, &.{}, sig);
                        try device.waitSignal(q, sig, 5_000_000_000);
                    }
                    const t_ski8 = std.Io.Timestamp.now(io, .awake);
                    for (0..sk2k_iters) |_| {
                        try device.submitKernelEx(q, ski8_k, .{ 1, m2k, 1 }, .{ 256, 1, 1 }, 0, std.mem.asBytes(&ski8_args), null, .{ .flush_doorbell = false });
                        try device.submitBarrier(q, &.{}, sig);
                        try device.waitSignal(q, sig, 5_000_000_000);
                    }
                    mla_sk_i8_m2k_ms = @as(f64, @floatFromInt(t_ski8.durationTo(std.Io.Timestamp.now(io, .awake)).nanoseconds)) / (1.0e6 * @as(f64, @floatFromInt(sk2k_iters)));
                }
            }
        }
    }

    var mla6_args = mla_args;
    mla6_args.m_tokens = 6;
    const t_mla6 = std.Io.Timestamp.now(io, .awake);
    for (0..iters) |_| {
        try device.submitKernelEx(q, k.sparse_mla, .{ 64, 6, 1 }, .{ 128, 1, 1 }, 0, std.mem.asBytes(&mla6_args), null, .{ .flush_doorbell = false });
        try device.submitBarrier(q, &.{}, sig);
        try device.waitSignal(q, sig, 5_000_000_000);
    }
    const mla6_ms = @as(f64, @floatFromInt(t_mla6.durationTo(std.Io.Timestamp.now(io, .awake)).nanoseconds)) / (1.0e6 * @as(f64, @floatFromInt(iters)));

    var mla_pf_args = mla_args;
    mla_pf_args.m_tokens = M_PF;
    mla_pf_args.prefill_kv_len = M_PF;
    const t_mla_pf = std.Io.Timestamp.now(io, .awake);
    for (0..5) |_| {
        try device.submitKernelEx(q, k.sparse_mla, .{ 64, M_PF, 1 }, .{ 128, 1, 1 }, 0, std.mem.asBytes(&mla_pf_args), null, .{ .flush_doorbell = false });
        try device.submitBarrier(q, &.{}, sig);
        try device.waitSignal(q, sig, 5_000_000_000);
    }
    const mla_pf_ms = @as(f64, @floatFromInt(t_mla_pf.durationTo(std.Io.Timestamp.now(io, .awake)).nanoseconds)) / (1.0e6 * 5.0);

    var mqa_m1_ms: f64 = 0.0;
    var mqa_m6_ms: f64 = 0.0;
    var mqa_pf_ms: f64 = 0.0;
    var mqa_i8_m1_ms: f64 = 0.0;
    var mqa_i8_m6_ms: f64 = 0.0;
    var mqa_i8_pf_ms: f64 = 0.0;
    if (k.sparse_mla_mqa_nax) |mqa_k| {
        const po_b = try arena.alloc(@as(usize, 8) * 16 * 64 * 512 * 4, 256);
        const pl_b = try arena.alloc(@as(usize, 8) * 16 * 64 * 8, 256);
        var mqa1 = abi.Hix2Ds41SparseMlaMqaArgs{
            .q_va = q_mla.va,
            .window_va = kv_mla.va,
            .recent_kv_va = kv_mla.va,
            .main_kv_va = kv_mla.va,
            .selected_va = sel_mla.va,
            .sink_va = sink_mla.va,
            .out_va = o_mla.va,
            .partial_o_va = po_b.va,
            .partial_lse_va = pl_b.va,
            .m_tokens = 1,
            .start_pos = 1500,
            .n_heads = 64,
            .head_dim = 512,
            .window_cap = 128,
            .ratio = 2,
            .selected_k = 512,
            .selected_stride = 512,
            .prefill_kv_len = 0,
            .split_k = 16,
            .scale = 0.044194,
            .pad0 = 0,
        };
        try device.submitKernelEx(q, mqa_k, .{ 2, 1, 16 }, .{ 256, 1, 1 }, 0, std.mem.asBytes(&mqa1), null, .{ .flush_doorbell = false });
        try device.submitKernelEx(q, k.sparse_mla_splitk_reduce, .{ 64, 1, 1 }, .{ 256, 1, 1 }, 0, std.mem.asBytes(&mqa1), null, .{ .flush_doorbell = false });
        try device.submitBarrier(q, &.{}, sig);
        try device.waitSignal(q, sig, 5_000_000_000);

        const t_mqa1 = std.Io.Timestamp.now(io, .awake);
        for (0..iters) |_| {
            for (0..batch) |_| {
                try device.submitKernelEx(q, mqa_k, .{ 2, 1, 16 }, .{ 256, 1, 1 }, 0, std.mem.asBytes(&mqa1), null, .{ .flush_doorbell = false });
                try device.submitKernelEx(q, k.sparse_mla_splitk_reduce, .{ 64, 1, 1 }, .{ 256, 1, 1 }, 0, std.mem.asBytes(&mqa1), null, .{ .flush_doorbell = false });
            }
            try device.submitBarrier(q, &.{}, sig);
            try device.waitSignal(q, sig, 5_000_000_000);
        }
        mqa_m1_ms = @as(f64, @floatFromInt(t_mqa1.durationTo(std.Io.Timestamp.now(io, .awake)).nanoseconds)) / (1.0e6 * @as(f64, @floatFromInt(iters * batch)));

        var mqa6 = mqa1;
        mqa6.m_tokens = 6;
        mqa6.split_k = 8;
        const t_mqa6 = std.Io.Timestamp.now(io, .awake);
        for (0..iters) |_| {
            try device.submitKernelEx(q, mqa_k, .{ 2, 6, 8 }, .{ 256, 1, 1 }, 0, std.mem.asBytes(&mqa6), null, .{ .flush_doorbell = false });
            try device.submitKernelEx(q, k.sparse_mla_splitk_reduce, .{ 64, 6, 1 }, .{ 256, 1, 1 }, 0, std.mem.asBytes(&mqa6), null, .{ .flush_doorbell = false });
            try device.submitBarrier(q, &.{}, sig);
            try device.waitSignal(q, sig, 5_000_000_000);
        }
        mqa_m6_ms = @as(f64, @floatFromInt(t_mqa6.durationTo(std.Io.Timestamp.now(io, .awake)).nanoseconds)) / (1.0e6 * @as(f64, @floatFromInt(iters)));

        var mqa_pf = mqa1;
        mqa_pf.m_tokens = M_PF;
        mqa_pf.prefill_kv_len = M_PF;
        mqa_pf.split_k = 1;
        const t_mqa_pf = std.Io.Timestamp.now(io, .awake);
        for (0..5) |_| {
            try device.submitKernelEx(q, mqa_k, .{ 2, M_PF, 1 }, .{ 256, 1, 1 }, 0, std.mem.asBytes(&mqa_pf), null, .{ .flush_doorbell = false });
            try device.submitBarrier(q, &.{}, sig);
            try device.waitSignal(q, sig, 5_000_000_000);
        }
        mqa_pf_ms = @as(f64, @floatFromInt(t_mqa_pf.durationTo(std.Io.Timestamp.now(io, .awake)).nanoseconds)) / (1.0e6 * 5.0);

        if (k.sparse_mla_mqa_i8_nax != null and k.sparse_mla_mqa_i8_nax_64h != null) {
            // Cold 128K-row compressed KV random gather (134MB FP16 vs 70MB INT8)
            const cold_rows: u32 = 131072;
            const cold_main_i8 = try arena.alloc(cold_rows * 512, 256);
            const cold_main_sc = try arena.alloc(cold_rows * 16 * 2, 256);
            const cold_sel_h = try allocator.alloc(i32, 6 * 512);
            defer allocator.free(cold_sel_h);
            for (0..6) |mi| {
                const step = cold_rows / 512;
                for (0..512) |si| {
                    cold_sel_h[mi * 512 + si] = @intCast((si * step + mi * 37) % cold_rows);
                }
            }
            const cold_sel_d = try arena.allocUpload(device, std.mem.sliceAsBytes(cold_sel_h), 256);
            var mqai1 = abi.Hix2Ds41SparseMlaMqaI8Args{
                .q_va = q_mla.va,
                .window_va = kv_mla.va,
                .recent_kv_va = kv_mla.va,
                .main_kv_i8_va = cold_main_i8.va,
                .selected_va = cold_sel_d.va,
                .sink_va = sink_mla.va,
                .out_va = o_mla.va,
                .partial_o_va = po_b.va,
                .partial_lse_va = pl_b.va,
                .m_tokens = 1,
                .start_pos = cold_rows * 2 - 1,
                .n_heads = 64,
                .head_dim = 512,
                .window_cap = 128,
                .ratio = 2,
                .selected_k = 512,
                .selected_stride = 512,
                .prefill_kv_len = 0,
                .split_k = 16,
                .scale = 0.044194,
                .pad0 = 0,
                .main_kv_sc_va = cold_main_sc.va,
            };
            try device.submitKernelEx(q, k.sparse_mla_mqa_i8_nax.?, .{ 2, 1, 16 }, .{ 256, 1, 1 }, 0, std.mem.asBytes(&mqai1), null, .{ .flush_doorbell = false });
            try device.submitKernelEx(q, k.sparse_mla_splitk_reduce, .{ 64, 1, 1 }, .{ 256, 1, 1 }, 0, std.mem.asBytes(&mqai1)[0..@sizeOf(abi.Hix2Ds41SparseMlaMqaArgs)], null, .{ .flush_doorbell = false });
            try device.submitBarrier(q, &.{}, sig);
            try device.waitSignal(q, sig, 5_000_000_000);
            const t_mi1 = std.Io.Timestamp.now(io, .awake);
            for (0..iters) |_| {
                for (0..batch) |_| {
                    try device.submitKernelEx(q, k.sparse_mla_mqa_i8_nax.?, .{ 2, 1, 16 }, .{ 256, 1, 1 }, 0, std.mem.asBytes(&mqai1), null, .{ .flush_doorbell = false });
                    try device.submitKernelEx(q, k.sparse_mla_splitk_reduce, .{ 64, 1, 1 }, .{ 256, 1, 1 }, 0, std.mem.asBytes(&mqai1)[0..@sizeOf(abi.Hix2Ds41SparseMlaMqaArgs)], null, .{ .flush_doorbell = false });
                }
                try device.submitBarrier(q, &.{}, sig);
                try device.waitSignal(q, sig, 5_000_000_000);
            }
            mqa_i8_m1_ms = @as(f64, @floatFromInt(t_mi1.durationTo(std.Io.Timestamp.now(io, .awake)).nanoseconds)) / (1.0e6 * @as(f64, @floatFromInt(iters * batch)));

            var mqai6 = mqai1;
            mqai6.m_tokens = 6;
            mqai6.split_k = 8;
            const t_mi6 = std.Io.Timestamp.now(io, .awake);
            for (0..iters) |_| {
                try device.submitKernelEx(q, k.sparse_mla_mqa_i8_nax.?, .{ 2, 6, 8 }, .{ 256, 1, 1 }, 0, std.mem.asBytes(&mqai6), null, .{ .flush_doorbell = false });
                try device.submitKernelEx(q, k.sparse_mla_splitk_reduce, .{ 64, 6, 1 }, .{ 256, 1, 1 }, 0, std.mem.asBytes(&mqai6)[0..@sizeOf(abi.Hix2Ds41SparseMlaMqaArgs)], null, .{ .flush_doorbell = false });
                try device.submitBarrier(q, &.{}, sig);
                try device.waitSignal(q, sig, 5_000_000_000);
            }
            mqa_i8_m6_ms = @as(f64, @floatFromInt(t_mi6.durationTo(std.Io.Timestamp.now(io, .awake)).nanoseconds)) / (1.0e6 * @as(f64, @floatFromInt(iters)));

            var mqaipf = mqai1;
            mqaipf.m_tokens = M_PF;
            mqaipf.prefill_kv_len = M_PF;
            mqaipf.split_k = 1;
            const t_mipf = std.Io.Timestamp.now(io, .awake);
            for (0..5) |_| {
                try device.submitKernelEx(q, k.sparse_mla_mqa_i8_nax_64h.?, .{ 1, M_PF, 1 }, .{ 256, 1, 1 }, 0, std.mem.asBytes(&mqaipf), null, .{ .flush_doorbell = false });
                try device.submitBarrier(q, &.{}, sig);
                try device.waitSignal(q, sig, 5_000_000_000);
            }
            mqa_i8_pf_ms = @as(f64, @floatFromInt(t_mipf.durationTo(std.Io.Timestamp.now(io, .awake)).nanoseconds)) / (1.0e6 * 5.0);
        }
    }

    // Benchmark 32K compressed rows (64K context) indexer scoring: 1-row/TG vs 8-row/TG shared-Q
    const idx_kv_len: u32 = 32_768;
    const idx_q = try arena.alloc(32 * 128 * 2, 256);
    const idx_w = try arena.alloc(32 * 2, 128);
    const idx_k = try arena.alloc(@as(usize, idx_kv_len) * 128 * 2, 256);
    const idx_sc = try arena.alloc(@as(usize, idx_kv_len) * 4, 256);
    const idx_args = abi.Hix2Ds41IndexerScoreArgs{
        .q_idx_va = idx_q.va,
        .weights_va = idx_w.va,
        .k_idx_va = idx_k.va,
        .cand_mask_va = 0,
        .out_scores_va = idx_sc.va,
        .m_tokens = 1,
        .kv_len = idx_kv_len,
        .max_kv_stride = idx_kv_len,
        .n_heads = 32,
        .head_dim = 128,
        .use_cand_mask = 0,
        .start_pos = 65_535,
        .ratio = 2,
        .weight_scale = 1.0 / 64.0,
        .pad0 = 0,
    };
    const t_ix1 = std.Io.Timestamp.now(io, .awake);
    for (0..iters) |_| {
        try device.submitKernelEx(q, k.indexer_score, .{ idx_kv_len, 1, 1 }, .{ 32, 1, 1 }, 0, std.mem.asBytes(&idx_args), null, .{ .flush_doorbell = false });
        try device.submitBarrier(q, &.{}, sig);
        try device.waitSignal(q, sig, 5_000_000_000);
    }
    const ix1_ms = @as(f64, @floatFromInt(t_ix1.durationTo(std.Io.Timestamp.now(io, .awake)).nanoseconds)) / (1.0e6 * @as(f64, @floatFromInt(iters)));

    const t_ix8 = std.Io.Timestamp.now(io, .awake);
    for (0..iters) |_| {
        try device.submitKernelEx(q, k.indexer_score_b8, .{ (idx_kv_len + 7) / 8, 1, 1 }, .{ 256, 1, 1 }, 0, std.mem.asBytes(&idx_args), null, .{ .flush_doorbell = false });
        try device.submitBarrier(q, &.{}, sig);
        try device.waitSignal(q, sig, 5_000_000_000);
    }
    const ix8_ms = @as(f64, @floatFromInt(t_ix8.durationTo(std.Io.Timestamp.now(io, .awake)).nanoseconds)) / (1.0e6 * @as(f64, @floatFromInt(iters)));

    var ix_m1_nax_ms: f64 = 0.0;
    if (k.indexer_score_m1_nax) |ix_m1_k| {
        const t_ix_n1 = std.Io.Timestamp.now(io, .awake);
        for (0..iters) |_| {
            for (0..batch) |_| {
                try device.submitKernelEx(q, ix_m1_k, .{ (idx_kv_len + 31) / 32, 1, 1 }, .{ 256, 1, 1 }, 0, std.mem.asBytes(&idx_args), null, .{ .flush_doorbell = false });
            }
            try device.submitBarrier(q, &.{}, sig);
            try device.waitSignal(q, sig, 5_000_000_000);
        }
        ix_m1_nax_ms = @as(f64, @floatFromInt(t_ix_n1.durationTo(std.Io.Timestamp.now(io, .awake)).nanoseconds)) / (1.0e6 * @as(f64, @floatFromInt(iters * batch)));
    }

    // Benchmark mHC gates (1-TG vs split64) and MoE router (1-TG vs split48) at H=5120, NE=384
    const mhc_res = try arena.alloc(4 * K * 2, 256);
    const mhc_fn = try arena.alloc(24 * 4 * K * 4, 256);
    const mhc_base = try arena.alloc(24 * 4, 128);
    const mhc_sc = try arena.alloc(16, 128);
    const mhc_part = try arena.alloc(64 * 25 * 4, 256);
    const mhc_out = try arena.alloc(24 * 4, 128);
    const mhc1_args = abi.Hix2Ds41MhcGatesArgs{
        .res_va = mhc_res.va,
        .fn_va = mhc_fn.va,
        .base_va = mhc_base.va,
        .scale_va = mhc_sc.va,
        .out_gates_va = mhc_out.va,
        .m_tokens = 1,
        .hidden = K,
        .sinkhorn_iters = 20,
        .res_is_f32 = 0,
        .hc_eps = 1e-6,
        .rms_eps = 1e-20,
    };
    const mhc2_args = abi.Hix2Ds41MhcGatesSplitArgs{
        .res_va = mhc_res.va,
        .fn_va = mhc_fn.va,
        .base_va = mhc_base.va,
        .scale_va = mhc_sc.va,
        .part_va = mhc_part.va,
        .out_gates_va = mhc_out.va,
        .m_tokens = 1,
        .hidden = K,
        .n_chunks = 64,
        .sinkhorn_iters = 20,
        .hc_eps = 1e-6,
        .rms_eps = 1e-20,
        .res_is_f32 = 0,
        .pad0 = 0,
    };
    const t_mhc1 = std.Io.Timestamp.now(io, .awake);
    for (0..iters) |_| {
        for (0..batch) |_| {
            try device.submitKernelEx(q, k.mhc_gates, .{ 1, 1, 1 }, .{ 256, 1, 1 }, 0, std.mem.asBytes(&mhc1_args), null, .{ .flush_doorbell = false });
        }
        try device.submitBarrier(q, &.{}, sig);
        try device.waitSignal(q, sig, 5_000_000_000);
    }
    const mhc1_ms = @as(f64, @floatFromInt(t_mhc1.durationTo(std.Io.Timestamp.now(io, .awake)).nanoseconds)) / (1.0e6 * @as(f64, @floatFromInt(iters * batch)));

    const t_mhc2 = std.Io.Timestamp.now(io, .awake);
    for (0..iters) |_| {
        for (0..batch) |_| {
            try device.submitKernelEx(q, k.mhc_gates_p1, .{ 1, 64, 1 }, .{ 128, 1, 1 }, 0, std.mem.asBytes(&mhc2_args), null, .{ .flush_doorbell = false });
            try device.submitKernelEx(q, k.mhc_gates_p2, .{ 1, 1, 1 }, .{ 32, 1, 1 }, 0, std.mem.asBytes(&mhc2_args), null, .{ .flush_doorbell = false });
        }
        try device.submitBarrier(q, &.{}, sig);
        try device.waitSignal(q, sig, 5_000_000_000);
    }
    const mhc2_ms = @as(f64, @floatFromInt(t_mhc2.durationTo(std.Io.Timestamp.now(io, .awake)).nanoseconds)) / (1.0e6 * @as(f64, @floatFromInt(iters * batch)));
    var mhc_r25_ms: f64 = 0.0;
    if (k.mhc_gates_p1_r25) |r25_k| {
        const mhc_r25_ref = try arena.alloc(24 * 4, 128);
        const mhc_r25_out = try arena.alloc(24 * 4, 128);
        var r25_ref_a = mhc2_args;
        r25_ref_a.out_gates_va = mhc_r25_ref.va;
        var r25_got_a = mhc2_args;
        r25_got_a.out_gates_va = mhc_r25_out.va;
        r25_got_a.n_chunks = 8;
        try device.submitKernel(q, k.mhc_gates_p1, .{ 1, 64, 1 }, .{ 128, 1, 1 }, 0, std.mem.asBytes(&r25_ref_a), sig);
        try device.submitKernel(q, k.mhc_gates_p2, .{ 1, 1, 1 }, .{ 32, 1, 1 }, 0, std.mem.asBytes(&r25_ref_a), sig);
        try device.submitKernel(q, r25_k, .{ 1, 25, 8 }, .{ 128, 1, 1 }, 0, std.mem.asBytes(&r25_got_a), sig);
        try device.submitKernel(q, k.mhc_gates_p2, .{ 1, 1, 1 }, .{ 32, 1, 1 }, 0, std.mem.asBytes(&r25_got_a), sig);
        try device.waitSignal(q, sig, 5_000_000_000);
        var r25_ref_h: [24]f32 = undefined;
        var r25_got_h: [24]f32 = undefined;
        try arena.copyOut(device, std.mem.sliceAsBytes(&r25_ref_h), mhc_r25_ref);
        try arena.copyOut(device, std.mem.sliceAsBytes(&r25_got_h), mhc_r25_out);
        var r25_diff: f64 = 0.0;
        for (r25_ref_h, r25_got_h) |rv, gv| {
            const d = @abs(@as(f64, rv) - @as(f64, gv));
            if (d > r25_diff) r25_diff = d;
        }
        if (r25_diff > 1e-4) {
            try out.print("PARITY FAIL mhc_r25={e}\n", .{r25_diff});
            return error.VerificationFailed;
        }
        const t_r25 = std.Io.Timestamp.now(io, .awake);
        for (0..iters) |_| {
            for (0..batch) |_| {
                try device.submitKernelEx(q, r25_k, .{ 1, 25, 8 }, .{ 128, 1, 1 }, 0, std.mem.asBytes(&r25_got_a), null, .{ .flush_doorbell = false });
                try device.submitKernelEx(q, k.mhc_gates_p2, .{ 1, 1, 1 }, .{ 32, 1, 1 }, 0, std.mem.asBytes(&r25_got_a), null, .{ .flush_doorbell = false });
            }
            try device.submitBarrier(q, &.{}, sig);
            try device.waitSignal(q, sig, 5_000_000_000);
        }
        mhc_r25_ms = @as(f64, @floatFromInt(t_r25.durationTo(std.Io.Timestamp.now(io, .awake)).nanoseconds)) / (1.0e6 * @as(f64, @floatFromInt(iters * batch)));
    }

    const r_gw = try arena.alloc(384 * K * 2, 256);
    const r_gb = try arena.alloc(384 * 4, 128);
    const r_sc = try arena.alloc(384 * 4, 256);
    const r_ch = try arena.alloc(384 * 4, 256);
    const r_eids = try arena.alloc(6 * 4, 128);
    const r_ew = try arena.alloc(6 * 4, 128);
    const r1_args = abi.Hix2Ds41RouterArgs{
        .x_va = x_f16.va,
        .gate_w_va = r_gw.va,
        .gate_bias_va = r_gb.va,
        .out_eids_va = r_eids.va,
        .out_weights_va = r_ew.va,
        .m_tokens = 1,
        .hidden = K,
        .n_experts = 384,
        .top_k = 6,
        .w_is_bf16 = 1,
        .scoring_sqrtsoftplus = 1,
        .norm_topk_prob = 1,
        .routed_scaling_factor = 1.5,
    };
    const r2_args = abi.Hix2Ds41RouterSplitArgs{
        .x_va = x_f16.va,
        .gate_w_va = r_gw.va,
        .gate_bias_va = r_gb.va,
        .scores_va = r_sc.va,
        .choices_va = r_ch.va,
        .out_eids_va = r_eids.va,
        .out_weights_va = r_ew.va,
        .m_tokens = 1,
        .hidden = K,
        .n_experts = 384,
        .top_k = 6,
        .w_is_bf16 = 1,
        .scoring_sqrtsoftplus = 1,
        .norm_topk_prob = 1,
        .routed_scaling_factor = 1.5,
    };
    const t_rt1 = std.Io.Timestamp.now(io, .awake);
    for (0..iters) |_| {
        for (0..batch) |_| {
            try device.submitKernelEx(q, k.router, .{ 1, 1, 1 }, .{ 256, 1, 1 }, 0, std.mem.asBytes(&r1_args), null, .{ .flush_doorbell = false });
        }
        try device.submitBarrier(q, &.{}, sig);
        try device.waitSignal(q, sig, 5_000_000_000);
    }
    const rt1_ms = @as(f64, @floatFromInt(t_rt1.durationTo(std.Io.Timestamp.now(io, .awake)).nanoseconds)) / (1.0e6 * @as(f64, @floatFromInt(iters * batch)));

    const t_rt2 = std.Io.Timestamp.now(io, .awake);
    for (0..iters) |_| {
        for (0..batch) |_| {
            try device.submitKernelEx(q, k.router_p1, .{ 48, 1, 1 }, .{ 256, 1, 1 }, 0, std.mem.asBytes(&r2_args), null, .{ .flush_doorbell = false });
            try device.submitKernelEx(q, k.router_p2, .{ 1, 1, 1 }, .{ 256, 1, 1 }, 0, std.mem.asBytes(&r2_args), null, .{ .flush_doorbell = false });
        }
        try device.submitBarrier(q, &.{}, sig);
        try device.waitSignal(q, sig, 5_000_000_000);
    }
    const rt2_ms = @as(f64, @floatFromInt(t_rt2.durationTo(std.Io.Timestamp.now(io, .awake)).nanoseconds)) / (1.0e6 * @as(f64, @floatFromInt(iters * batch)));

    // Microbench MoE bucketed SIMT vs TG-NAX for 1024 tokens * 6 slots routed across 384 experts (avg 16 tok/expert)
    const mb_m: u32 = 1024;
    const mb_ne: u32 = 384;
    const mb_r: u32 = 2304;
    const mb_pairs: u32 = mb_m * 6;
    const mb_x_i8 = try arena.alloc(@as(usize, mb_m) * K, 256);
    const mb_x_sc = try arena.alloc(@as(usize, mb_m) * 4, 128);
    const mb_eids_h = try allocator.alloc(i32, mb_pairs);
    defer allocator.free(mb_eids_h);
    for (mb_eids_h, 0..) |*e, i| e.* = @intCast((i * 17 + 5) % mb_ne);
    const mb_eids = try arena.allocUpload(device, std.mem.sliceAsBytes(mb_eids_h), 128);
    const mb_ae = try arena.alloc(mb_ne * 4, 128);
    const mb_ao = try arena.alloc(mb_ne * 8, 128);
    const mb_sp = try arena.alloc(mb_pairs * 4, 128);
    const mb_out = try arena.alloc(@as(usize, mb_pairs) * mb_r * 2, 256);
    var mb_synth = try buildSynthV6(allocator, mb_r, K, &.{ 1, 2, 5, 6, 17, 23, 33, 38 }, 1, true, 0, 0xCAFE_2304);
    defer mb_synth.deinit();
    const mb_blob = try arena.allocUpload(device, mb_synth.blob, 256);
    var mb_desc_one: [1]abi.Hix2Hi2V6Desc = undefined;
    try hi2_blob.fillV6DescsFromBlob(mb_synth.blob, mb_blob.va, &mb_desc_one);
    const mb_descs_h = try allocator.alloc(abi.Hix2Hi2V6Desc, mb_ne);
    defer allocator.free(mb_descs_h);
    for (mb_descs_h) |*d| d.* = mb_desc_one[0];
    const mb_descs_d = try arena.allocUpload(device, std.mem.sliceAsBytes(mb_descs_h), 256);
    try device.submitKernel(q, k.moe_bucket, .{ 1, 1, 1 }, .{ 256, 1, 1 }, 0, std.mem.asBytes(&abi.Hix2Ds41MoeBucketArgs{
        .eids_va = mb_eids.va,
        .active_eids_va = mb_ae.va,
        .active_offs_va = mb_ao.va,
        .sorted_pairs_va = mb_sp.va,
        .pairs = mb_pairs,
        .n_experts = mb_ne,
    }), sig);
    try device.waitSignal(q, sig, 5_000_000_000);
    const mb_args = abi.Hix2V6BucketGemvArgs{
        .x_i8_va = mb_x_i8.va,
        .x_sc_va = mb_x_sc.va,
        .desc_va = mb_descs_d.va,
        .active_eids_va = mb_ae.va,
        .active_offs_va = mb_ao.va,
        .sorted_pairs_va = mb_sp.va,
        .out_va = mb_out.va,
        .max_active_u = mb_ne,
        .out_stride = mb_r,
        .expert_mod = mb_ne,
        .x_src_div = 6,
        .out_f32 = 0,
        ._pad0 = 0,
    };
    var mb1_ms: f64 = 0.0;
    var mb2_ms: f64 = 0.0;
    var vm6_ms: f64 = 0.0;
    var vm6_d41_ms: f64 = 0.0;
    var mb2_bm64_ms: f64 = 0.0;
    var vm6_args = mb_args;
    vm6_args.max_active_u = 36;
    if (is_metal) {
        const t_mb1 = std.Io.Timestamp.now(io, .awake);
        for (0..iters) |_| {
            try device.submitKernelEx(q, k.v6_gemv_a8_bucketed, .{ (mb_r + 15) / 16, mb_ne, 1 }, .{ 256, 1, 1 }, 0, std.mem.asBytes(&mb_args), null, .{ .flush_doorbell = false });
            try device.submitBarrier(q, &.{}, sig);
            try device.waitSignal(q, sig, 5_000_000_000);
        }
        mb1_ms = @as(f64, @floatFromInt(t_mb1.durationTo(std.Io.Timestamp.now(io, .awake)).nanoseconds)) / (1.0e6 * @as(f64, @floatFromInt(iters)));

        const t_mb2 = std.Io.Timestamp.now(io, .awake);
        for (0..iters) |_| {
            try device.submitKernelEx(q, k.v6_moe_nax_bucketed, .{ (mb_r + 63) / 64, mb_ne, 1 }, .{ 256, 1, 1 }, 0, std.mem.asBytes(&mb_args), null, .{ .flush_doorbell = false });
            try device.submitBarrier(q, &.{}, sig);
            try device.waitSignal(q, sig, 5_000_000_000);
        }
        mb2_ms = @as(f64, @floatFromInt(t_mb2.durationTo(std.Io.Timestamp.now(io, .awake)).nanoseconds)) / (1.0e6 * @as(f64, @floatFromInt(iters)));

        const t_mb2_bm64 = std.Io.Timestamp.now(io, .awake);
        for (0..iters) |_| {
            try device.submitKernelEx(q, k.v6_moe_nax_bucketed_bm64, .{ (mb_r + 63) / 64, mb_ne, 1 }, .{ 128, 1, 1 }, 0, std.mem.asBytes(&mb_args), null, .{ .flush_doorbell = false });
            try device.submitBarrier(q, &.{}, sig);
            try device.waitSignal(q, sig, 5_000_000_000);
        }
        mb2_bm64_ms = @as(f64, @floatFromInt(t_mb2_bm64.durationTo(std.Io.Timestamp.now(io, .awake)).nanoseconds)) / (1.0e6 * @as(f64, @floatFromInt(iters)));

        try device.submitKernel(q, k.moe_bucket, .{ 1, 1, 1 }, .{ 256, 1, 1 }, 0, std.mem.asBytes(&abi.Hix2Ds41MoeBucketArgs{
            .eids_va = mb_eids.va,
            .active_eids_va = mb_ae.va,
            .active_offs_va = mb_ao.va,
            .sorted_pairs_va = mb_sp.va,
            .pairs = 36,
            .n_experts = mb_ne,
        }), sig);
        try device.waitSignal(q, sig, 5_000_000_000);
        const t_vm6 = std.Io.Timestamp.now(io, .awake);
        for (0..iters) |_| {
            try device.submitKernelEx(q, k.v6_gemv_a8_bucketed, .{ (mb_r + 15) / 16, 36, 1 }, .{ 256, 1, 1 }, 0, std.mem.asBytes(&vm6_args), null, .{ .flush_doorbell = false });
            try device.submitBarrier(q, &.{}, sig);
            try device.waitSignal(q, sig, 5_000_000_000);
        }
        vm6_ms = @as(f64, @floatFromInt(t_vm6.durationTo(std.Io.Timestamp.now(io, .awake)).nanoseconds)) / (1.0e6 * @as(f64, @floatFromInt(iters)));

        const t_vm6_d41 = std.Io.Timestamp.now(io, .awake);
        for (0..iters) |_| {
            try device.submitKernelEx(q, k.v6_gemv_a8_dsv41_bucketed_sk16, .{ (mb_r + 15) / 16, 36, 1 }, .{ 512, 1, 1 }, 0, std.mem.asBytes(&vm6_args), null, .{ .flush_doorbell = false });
            try device.submitBarrier(q, &.{}, sig);
            try device.waitSignal(q, sig, 5_000_000_000);
        }
        vm6_d41_ms = @as(f64, @floatFromInt(t_vm6_d41.durationTo(std.Io.Timestamp.now(io, .awake)).nanoseconds)) / (1.0e6 * @as(f64, @floatFromInt(iters)));
    }

    // Microbench MTP MXFP8 gemv vs gemm at m=5 (5120x5120) and MXFP4 MoE gemv at pairs=15 (128 experts, 2304x5120)
    const mk = try mtp_mod.MtpKernels.load(allocator, io, device, 0, hsaco_dir);
    const mxfp_mod = try device.loadHsacoFile(allocator, io, 0, hsaco_dir, "mxfp_gemm.hsaco");
    const mxfp8_gemm_64_k = device.getKernel(mxfp_mod, "hix2_mxfp8_w8a16_gemm_64x128") catch device.getKernel(mxfp_mod, "hix2_mxfp8_w8a16_gemm_64x64") catch mk.mxfp8_gemm;
    const mxfp8_is_128 = (device.getKernel(mxfp_mod, "hix2_mxfp8_w8a16_gemm_64x128") catch null != null);
    const mxfp4_gemv_k = try device.getKernel(mxfp_mod, "hix2_mxfp4_gemv_f16");
    const mxfp4_gemm_64_k = device.getKernel(mxfp_mod, "hix2_mxfp4_gemm_64x128_f16") catch device.getKernel(mxfp_mod, "hix2_mxfp4_gemm_64x64") catch mk.mxfp4_gemm;
    const mxfp4_is_128 = !is_metal and (device.getKernel(mxfp_mod, "hix2_mxfp4_gemm_64x128_f16") catch null != null);
    const mxfp4_moe_fast_k = device.getKernel(mxfp_mod, "hix2_mxfp4_moe_gemm_32x128_f16") catch mk.mxfp4_moe_gemm;
    const mxfp4_moe_is_128 = !is_metal and (device.getKernel(mxfp_mod, "hix2_mxfp4_moe_gemm_32x128_f16") catch null != null);
    const mxfp4_moe_16_k = device.getKernel(mxfp_mod, "hix2_mxfp4_moe_gemm_16x128_f16") catch mxfp4_moe_fast_k;
    const mxfp4_moe_is_16 = !is_metal and (device.getKernel(mxfp_mod, "hix2_mxfp4_moe_gemm_16x128_f16") catch null != null);
    const mxfp_q = try arena.alloc(K * K, 256);
    const mxfp_sc = try arena.alloc(K * (K / 32), 256);
    const mxfp_a = try arena.alloc(8 * K * 2, 256);
    const mxfp_c = try arena.alloc(8 * K * 2, 256);
    const mxfp_args = abi.Hix2Mxfp8GemmArgs{
        .a_va = mxfp_a.va,
        .a_scale_va = 0,
        .b_q_va = mxfp_q.va,
        .b_scale_va = mxfp_sc.va,
        .c_va = mxfp_c.va,
        .m_tokens = 5,
        .n_rows = K,
        .k_cols = K,
        .ldc = K,
        .group_size = 32,
        .scale_mode = abi.HIX2_MXFP_SCALE_UE8M0_32,
        .a_scale_k_groups = 0,
        .out_f32 = 0,
        .use_slc = 0,
        .layout_flags = abi.HIX2_MXFP_LAYOUT_N_MAJOR | abi.HIX2_MXFP_LAYOUT_SCALE_2D32,
    };
    var mxfp_m1_args = mxfp_args;
    mxfp_m1_args.m_tokens = 1;
    const t_mx8_gv1 = std.Io.Timestamp.now(io, .awake);
    for (0..iters) |_| {
        for (0..batch) |_| {
            try device.submitKernelEx(q, mk.mxfp8_gemv, .{ (K + 1) / 2, 1, 1 }, .{ 64, 1, 1 }, 0, std.mem.asBytes(&mxfp_m1_args), null, .{ .flush_doorbell = false });
        }
        try device.submitBarrier(q, &.{}, sig);
        try device.waitSignal(q, sig, 5_000_000_000);
    }
    const mx8_gv1_ms = @as(f64, @floatFromInt(t_mx8_gv1.durationTo(std.Io.Timestamp.now(io, .awake)).nanoseconds)) / (1.0e6 * @as(f64, @floatFromInt(iters * batch)));
    const t_mx8_gv = std.Io.Timestamp.now(io, .awake);
    for (0..iters) |_| {
        for (0..batch) |_| {
            try device.submitKernelEx(q, mk.mxfp8_gemv, .{ (K + 1) / 2, 2, 1 }, .{ 64, 1, 1 }, 0, std.mem.asBytes(&mxfp_args), null, .{ .flush_doorbell = false });
        }
        try device.submitBarrier(q, &.{}, sig);
        try device.waitSignal(q, sig, 5_000_000_000);
    }
    const mx8_gv_ms = @as(f64, @floatFromInt(t_mx8_gv.durationTo(std.Io.Timestamp.now(io, .awake)).nanoseconds)) / (1.0e6 * @as(f64, @floatFromInt(iters * batch)));
    const m5_gx: u32 = if (is_metal) (K + 63) / 64 else (K + 31) / 32;
    const t_mx8_gm = std.Io.Timestamp.now(io, .awake);
    for (0..iters) |_| {
        for (0..batch) |_| {
            try device.submitKernelEx(q, mk.mxfp8_gemm, .{ m5_gx, 1, 1 }, .{ 128, 1, 1 }, 0, std.mem.asBytes(&mxfp_args), null, .{ .flush_doorbell = false });
        }
        try device.submitBarrier(q, &.{}, sig);
        try device.waitSignal(q, sig, 5_000_000_000);
    }
    const mx8_gm_ms = @as(f64, @floatFromInt(t_mx8_gm.durationTo(std.Io.Timestamp.now(io, .awake)).nanoseconds)) / (1.0e6 * @as(f64, @floatFromInt(iters * batch)));

    // Prefill MXFP8/MXFP4 at M=256 (5120x5120) + MXFP4 MoE at M=1024 (384 experts, 2304x5120) using existing lm_w/o_mla staging
    var mxfp_pf_args = mxfp_args;
    mxfp_pf_args.a_va = o_mla.va;
    mxfp_pf_args.c_va = lm_out.va;
    mxfp_pf_args.m_tokens = M_PF;
    const pf_mx8_gx: u32 = if (mxfp8_is_128) (K + 127) / 128 else (K + 63) / 64;
    const pf_mx8_gy: u32 = if (is_metal or mxfp8_is_128) (M_PF + 63) / 64 else (M_PF + 31) / 32;
    const pf_mx8_bx: u32 = if (mxfp8_is_128) 256 else 128;
    const t_mx8_pf = std.Io.Timestamp.now(io, .awake);
    for (0..iters) |_| {
        for (0..batch) |_| {
            try device.submitKernelEx(q, mxfp8_gemm_64_k, .{ pf_mx8_gx, pf_mx8_gy, 1 }, .{ pf_mx8_bx, 1, 1 }, 0, std.mem.asBytes(&mxfp_pf_args), null, .{ .flush_doorbell = false });
        }
        try device.submitBarrier(q, &.{}, sig);
        try device.waitSignal(q, sig, 5_000_000_000);
    }
    const mx8_pf_ms = @as(f64, @floatFromInt(t_mx8_pf.durationTo(std.Io.Timestamp.now(io, .awake)).nanoseconds)) / (1.0e6 * @as(f64, @floatFromInt(iters * batch)));
    const mx8_pf_tf = (2.0 * @as(f64, M_PF) * @as(f64, K) * @as(f64, K)) / (mx8_pf_ms * 1.0e-3 * 1.0e12);

    // Engram-shaped MXFP8 W8A8 sdot4 64x128 microbench (M=2048, N=5120, K=1280)
    var mx8_sd_ms: f64 = 0.0;
    var mx8_sd_tf: f64 = 0.0;
    if (!is_metal) {
        if (device.getKernel(mxfp_mod, "hix2_mxfp8_w8a8_sdot4_gemm_64x128") catch null) |sd_k| {
            const sd_m: u32 = 2048;
            const sd_n: u32 = 5120;
            const sd_k_dim: u32 = 1280;
            const sd_a = try device.allocMem(0, @as(usize, sd_m) * sd_k_dim, mem_kind);
            defer device.freeMem(sd_a);
            const sd_asc = try device.allocMem(0, @as(usize, sd_m) * (sd_k_dim / 32), mem_kind);
            defer device.freeMem(sd_asc);
            const sd_b = try device.allocMem(0, @as(usize, sd_n) * sd_k_dim, mem_kind);
            defer device.freeMem(sd_b);
            const sd_bsc = try device.allocMem(0, @as(usize, sd_n) * (sd_k_dim / 32), mem_kind);
            defer device.freeMem(sd_bsc);
            const sd_c = try device.allocMem(0, @as(usize, sd_m) * sd_n * 2, mem_kind);
            defer device.freeMem(sd_c);
            const sd_args = abi.Hix2Mxfp8GemmArgs{
                .a_va = sd_a.va,
                .a_scale_va = sd_asc.va,
                .b_q_va = sd_b.va,
                .b_scale_va = sd_bsc.va,
                .c_va = sd_c.va,
                .m_tokens = sd_m,
                .n_rows = sd_n,
                .k_cols = sd_k_dim,
                .ldc = sd_n,
                .group_size = 32,
                .scale_mode = abi.HIX2_MXFP_SCALE_UE8M0_32,
                .a_scale_k_groups = sd_k_dim / 32,
                .out_f32 = 0,
                .use_slc = 1,
                .layout_flags = abi.HIX2_MXFP_LAYOUT_N_MAJOR,
            };
            const sd_grid: [3]u32 = .{ (sd_n + 127) / 128, (sd_m + 63) / 64, 1 };
            try device.submitKernelEx(q, sd_k, sd_grid, .{ 256, 1, 1 }, 0, std.mem.asBytes(&sd_args), null, .{ .flush_doorbell = false });
            try device.submitBarrier(q, &.{}, sig);
            try device.waitSignal(q, sig, 5_000_000_000);
            const t_mx8_sd = std.Io.Timestamp.now(io, .awake);
            for (0..iters) |_| {
                for (0..batch) |_| {
                    try device.submitKernelEx(q, sd_k, sd_grid, .{ 256, 1, 1 }, 0, std.mem.asBytes(&sd_args), null, .{ .flush_doorbell = false });
                }
                try device.submitBarrier(q, &.{}, sig);
                try device.waitSignal(q, sig, 5_000_000_000);
            }
            mx8_sd_ms = @as(f64, @floatFromInt(t_mx8_sd.durationTo(std.Io.Timestamp.now(io, .awake)).nanoseconds)) / (1.0e6 * @as(f64, @floatFromInt(iters * batch)));
            mx8_sd_tf = (2.0 * @as(f64, sd_m) * @as(f64, sd_n) * @as(f64, sd_k_dim)) / (mx8_sd_ms * 1.0e-3 * 1.0e12);
        }
    }

    const mx4_args = abi.Hix2Mxfp4GemmArgs{
        .a_va = mxfp_a.va,
        .a_scale_va = 0,
        .b_q_va = mxfp_q.va,
        .b_scale_va = mxfp_sc.va,
        .c_va = mxfp_c.va,
        .m_tokens = 1,
        .n_rows = K,
        .k_cols = K,
        .ldc = K,
        .out_f32 = 0,
        .use_slc = 0,
        .layout_flags = abi.HIX2_MXFP_LAYOUT_N_MAJOR,
        .split_k = 1,
    };
    const t_mx4_gv1 = std.Io.Timestamp.now(io, .awake);
    for (0..iters) |_| {
        for (0..batch) |_| {
            try device.submitKernelEx(q, mxfp4_gemv_k, .{ (K + 1) / 2, 1, 1 }, .{ 64, 1, 1 }, 0, std.mem.asBytes(&mx4_args), null, .{ .flush_doorbell = false });
        }
        try device.submitBarrier(q, &.{}, sig);
        try device.waitSignal(q, sig, 5_000_000_000);
    }
    const mx4_gv1_ms = @as(f64, @floatFromInt(t_mx4_gv1.durationTo(std.Io.Timestamp.now(io, .awake)).nanoseconds)) / (1.0e6 * @as(f64, @floatFromInt(iters * batch)));
    var mx4_pf_args = mx4_args;
    mx4_pf_args.a_va = o_mla.va;
    mx4_pf_args.c_va = lm_out.va;
    mx4_pf_args.m_tokens = M_PF;
    const pf_mx4_gx: u32 = if (mxfp4_is_128) (K + 127) / 128 else (K + 63) / 64;
    const pf_mx4_gy: u32 = if (is_metal or mxfp4_is_128) (M_PF + 63) / 64 else (M_PF + 31) / 32;
    const pf_mx4_bx: u32 = if (mxfp4_is_128) 256 else 128;
    const t_mx4_pf = std.Io.Timestamp.now(io, .awake);
    for (0..iters) |_| {
        for (0..batch) |_| {
            try device.submitKernelEx(q, mxfp4_gemm_64_k, .{ pf_mx4_gx, pf_mx4_gy, 1 }, .{ pf_mx4_bx, 1, 1 }, 0, std.mem.asBytes(&mx4_pf_args), null, .{ .flush_doorbell = false });
        }
        try device.submitBarrier(q, &.{}, sig);
        try device.waitSignal(q, sig, 5_000_000_000);
    }
    const mx4_pf_ms = @as(f64, @floatFromInt(t_mx4_pf.durationTo(std.Io.Timestamp.now(io, .awake)).nanoseconds)) / (1.0e6 * @as(f64, @floatFromInt(iters * batch)));
    const mx4_pf_tf = (2.0 * @as(f64, M_PF) * @as(f64, K) * @as(f64, K)) / (mx4_pf_ms * 1.0e-3 * 1.0e12);

    // MXFP4 MoE M=1024 (384 experts, 2304x5120)
    const mb_tk: u32 = 6;
    const mx4_n_exp_alloc: u32 = if (device.gpuInfo(0).vram_bytes >= 8 * 1024 * 1024 * 1024) mb_ne else 64;
    const mx4_moe_blocks: u32 = ((mb_pairs + mx4_n_exp_alloc * 31) / 32) + 1;
    const mx4_sorted = try arena.alloc((mb_pairs + mb_ne * 32) * 4, 128);
    const mx4_eids_blk = try arena.alloc(@max(mb_ne, mx4_moe_blocks) * 4, 128);
    const mx4_npad = try arena.alloc(64, 64);
    const mx4_q_bytes_per_exp: usize = @as(usize, mb_r) * (K / 2);
    const mx4_sc_bytes_per_exp: usize = @as(usize, mb_r) * (K / 32);
    var mx4_eids_buf = mb_eids;
    if (mx4_n_exp_alloc < mb_ne) {
        const clamped_h = try allocator.alloc(i32, mb_pairs);
        defer allocator.free(clamped_h);
        for (clamped_h, 0..) |*e, i| e.* = @intCast((i * 17 + 5) % mx4_n_exp_alloc);
        mx4_eids_buf = try arena.allocUpload(device, std.mem.sliceAsBytes(clamped_h), 128);
    }
    var mx4_moe_arena = try arena_mod.VramArena.init(
        device,
        0,
        @as(usize, mx4_n_exp_alloc) * (mx4_q_bytes_per_exp + mx4_sc_bytes_per_exp) + 1024 * 1024,
        mem_kind,
    );
    defer mx4_moe_arena.deinit(device);
    const mx4_moe_q = try mx4_moe_arena.alloc(@as(usize, mx4_n_exp_alloc) * mx4_q_bytes_per_exp, 256);
    const mx4_moe_sc = try mx4_moe_arena.alloc(@as(usize, mx4_n_exp_alloc) * mx4_sc_bytes_per_exp, 256);
    try device.submitKernel(q, mk.mxfp_moe_sort, .{ 1, 1, 1 }, .{ 256, 1, 1 }, 0, std.mem.asBytes(&abi.Hix2Ds41MxfpMoeSortArgs{
        .eids_va = mx4_eids_buf.va,
        .sorted_token_ids_va = mx4_sorted.va,
        .expert_ids_va = mx4_eids_blk.va,
        .num_tokens_post_padded_va = mx4_npad.va,
        .size_m = mb_m,
        .top_k = mb_tk,
        .n_experts = mx4_n_exp_alloc,
        .block_m = 32,
        .identity_routes = 0,
        .pad0 = 0,
    }), sig);
    try device.waitSignal(q, sig, 5_000_000_000);
    const mx4_moe_args = abi.Hix2Mxfp4MoeArgs{
        .a_va = o_mla.va,
        .a_scale_va = 0,
        .c_va = mb_out.va,
        .b_q_va = mx4_moe_q.va,
        .b_scale_va = mx4_moe_sc.va,
        .topk_weights_va = 0,
        .sorted_token_ids_va = mx4_sorted.va,
        .expert_ids_va = mx4_eids_blk.va,
        .num_tokens_post_padded_va = mx4_npad.va,
        .size_m = mb_m,
        .size_n = mb_r,
        .size_k = K,
        .top_k = mb_tk,
        .expert_weight_stride = (mb_r * (K / 2)) / 4,
        .expert_scales_stride = mb_r * (K / 32),
        .mul_topk_weight = 0,
        .output_topk = 0,
        .use_slc = 0,
        .out_f32 = 0,
    };
    const mx4_moe_gx: u32 = if (mxfp4_moe_is_128) (mb_r + 127) / 128 else (mb_r + 63) / 64;
    const mx4_moe_bx: u32 = if (mxfp4_moe_is_128) 256 else 128;
    const t_mx4_moe = std.Io.Timestamp.now(io, .awake);
    for (0..iters) |_| {
        try device.submitKernelEx(q, mxfp4_moe_fast_k, .{ mx4_moe_gx, mx4_moe_blocks, 1 }, .{ mx4_moe_bx, 1, 1 }, 0, std.mem.asBytes(&mx4_moe_args), null, .{ .flush_doorbell = false });
        try device.submitBarrier(q, &.{}, sig);
        try device.waitSignal(q, sig, 5_000_000_000);
    }
    const mx4_moe_ms = @as(f64, @floatFromInt(t_mx4_moe.durationTo(std.Io.Timestamp.now(io, .awake)).nanoseconds)) / (1.0e6 * @as(f64, @floatFromInt(iters)));

    // Benchmark batched wo_a (8 groups * 1024x4096) at m=6 & m=256 (Metal) + MXFP4 16x128 MoE (RDNA)
    var wo_synth = try buildSynthV6(allocator, 1024, 4096, &.{ 1, 2, 5, 6, 17, 23, 33, 38 }, 1, true, 0, 0xCAFE_1024);
    defer wo_synth.deinit();
    const wo_blob = try arena.allocUpload(device, wo_synth.blob, 256);
    var wo_desc1: [1]abi.Hix2Hi2V6Desc = undefined;
    try hi2_blob.fillV6DescsFromBlob(wo_synth.blob, wo_blob.va, &wo_desc1);
    const wo_descs_h = [8]abi.Hix2Hi2V6Desc{ wo_desc1[0], wo_desc1[0], wo_desc1[0], wo_desc1[0], wo_desc1[0], wo_desc1[0], wo_desc1[0], wo_desc1[0] };
    const wo_descs_d = try arena.allocUpload(device, std.mem.sliceAsBytes(&wo_descs_h), 256);
    const wo_xi8 = try arena.alloc(@as(usize, M_PF) * 8 * 4096, 256);
    const wo_xsc = try arena.alloc(@as(usize, M_PF) * 8 * 4, 256);
    const wo_out = try arena.alloc(@as(usize, M_PF) * 8 * 1024 * 2, 256);
    const wo6_args = abi.Hix2V5GemvA8Args{
        .x_i8_va = wo_xi8.va,
        .x_sc_va = wo_xsc.va,
        .desc_va = wo_descs_d.va,
        .router_ids_va = 0,
        .out_va = wo_out.va,
        .m_tokens = 6,
        .out_stride = 1024,
        .expert_mod = 8,
        .x_src_div = 1,
        .out_f32 = 0,
        .use_slc = 0,
    };
    var wo_pf_args = wo6_args;
    wo_pf_args.m_tokens = M_PF;
    var wo6_ms: f64 = 0.0;
    var wopf_ms: f64 = 0.0;
    if (is_metal) {
        const t_wo6 = std.Io.Timestamp.now(io, .awake);
        for (0..iters) |_| {
            try device.submitKernelEx(q, k.v6_wo_a_dsv41_sk16_m8, .{ 1024 / 16, 8, 1 }, .{ 512, 1, 1 }, 0, std.mem.asBytes(&wo6_args), null, .{ .flush_doorbell = false });
            try device.submitBarrier(q, &.{}, sig);
            try device.waitSignal(q, sig, 5_000_000_000);
        }
        wo6_ms = @as(f64, @floatFromInt(t_wo6.durationTo(std.Io.Timestamp.now(io, .awake)).nanoseconds)) / (1.0e6 * @as(f64, @floatFromInt(iters)));
        const t_wopf = std.Io.Timestamp.now(io, .awake);
        for (0..iters) |_| {
            try device.submitKernelEx(q, k.v6_wo_a_tg_nax_64x64, .{ 1024 / 64, M_PF / 64, 8 }, .{ 256, 1, 1 }, 0, std.mem.asBytes(&wo_pf_args), null, .{ .flush_doorbell = false });
            try device.submitBarrier(q, &.{}, sig);
            try device.waitSignal(q, sig, 5_000_000_000);
        }
        wopf_ms = @as(f64, @floatFromInt(t_wopf.durationTo(std.Io.Timestamp.now(io, .awake)).nanoseconds)) / (1.0e6 * @as(f64, @floatFromInt(iters)));
    }
    var mx4_moe16_ms: f64 = 0.0;
    if (mxfp4_moe_is_16) {
        const mx4_moe16_blocks: u32 = ((mb_pairs + mx4_n_exp_alloc * 15) / 16) + 1;
        const mx4_16_sorted = try arena.alloc((mb_pairs + mb_ne * 16) * 4, 128);
        const mx4_16_eids_blk = try arena.alloc(@max(mb_ne, mx4_moe16_blocks) * 4, 128);
        try device.submitKernel(q, mk.mxfp_moe_sort, .{ 1, 1, 1 }, .{ 256, 1, 1 }, 0, std.mem.asBytes(&abi.Hix2Ds41MxfpMoeSortArgs{
            .eids_va = mx4_eids_buf.va,
            .sorted_token_ids_va = mx4_16_sorted.va,
            .expert_ids_va = mx4_16_eids_blk.va,
            .num_tokens_post_padded_va = mx4_npad.va,
            .size_m = mb_m,
            .top_k = mb_tk,
            .n_experts = mx4_n_exp_alloc,
            .block_m = 16,
            .identity_routes = 0,
            .pad0 = 0,
        }), sig);
        try device.waitSignal(q, sig, 5_000_000_000);
        var mx4_moe16_args = mx4_moe_args;
        mx4_moe16_args.sorted_token_ids_va = mx4_16_sorted.va;
        mx4_moe16_args.expert_ids_va = mx4_16_eids_blk.va;
        const t_mx4_moe16 = std.Io.Timestamp.now(io, .awake);
        for (0..iters) |_| {
            try device.submitKernelEx(q, mxfp4_moe_16_k, .{ mx4_moe_gx, mx4_moe16_blocks, 1 }, .{ 256, 1, 1 }, 0, std.mem.asBytes(&mx4_moe16_args), null, .{ .flush_doorbell = false });
            try device.submitBarrier(q, &.{}, sig);
            try device.waitSignal(q, sig, 5_000_000_000);
        }
        mx4_moe16_ms = @as(f64, @floatFromInt(t_mx4_moe16.durationTo(std.Io.Timestamp.now(io, .awake)).nanoseconds)) / (1.0e6 * @as(f64, @floatFromInt(iters)));
    }

    // Markov bias 5x (V=129280, R=256)
    const mk_emb = try arena.alloc(V * 256 * 2, 256);
    const mk_head = try arena.alloc(V * 256 * 2, 256);
    const mk_out_e = try arena.alloc(256 * 2, 128);
    const mk_args = abi.Hix2Ds41DsparkMarkovArgs{
        .markov_embed_va = mk_emb.va,
        .markov_head_va = mk_head.va,
        .logits_va = lm_out.va,
        .out_embed_va = mk_out_e.va,
        .token_id = 0,
        .vocab = V,
        .rank = 256,
        .w_is_bf16 = 1,
        .out_embed_f16 = 1,
        .pad0 = 0,
    };
    const moe_mod_b = try device.loadHsacoFile(allocator, io, 0, hsaco_dir, "dsv41_moe.hsaco");
    const argmax_k = try device.getKernel(moe_mod_b, "hix2_ds41_argmax_f32");
    const arg_out = try arena.alloc(64, 64);
    const arg_args = abi.Hix2Ds41ArgmaxArgs{ .logits_va = lm_out.va, .out_ids_va = arg_out.va, .m_tokens = 1, .vocab = V };
    const t_mk5 = std.Io.Timestamp.now(io, .awake);
    for (0..iters) |_| {
        for (0..5) |_| {
            try device.submitKernelEx(q, mk.markov_bias, .{ (V + 3) / 4, 1, 1 }, .{ 128, 1, 1 }, 0, std.mem.asBytes(&mk_args), null, .{ .flush_doorbell = false });
            try device.submitKernelEx(q, argmax_k, .{ 1, 1, 1 }, .{ 256, 1, 1 }, 0, std.mem.asBytes(&arg_args), null, .{ .flush_doorbell = false });
            try device.submitBarrier(q, &.{}, sig);
            try device.waitSignal(q, sig, 5_000_000_000);
        }
    }
    const mk5_ms = @as(f64, @floatFromInt(t_mk5.durationTo(std.Io.Timestamp.now(io, .awake)).nanoseconds)) / (1.0e6 * @as(f64, @floatFromInt(iters)));

    // Indexer prefill m=64 at 32K compressed rows (representative chunk scaling)
    const idx64_q = try arena.alloc(64 * 32 * 128 * 2, 256);
    const idx64_w = try arena.alloc(64 * 32 * 2, 256);
    const idx64_sc = try arena.alloc(@as(usize, 64) * idx_kv_len * 4, 256);
    var idx64_args = idx_args;
    idx64_args.q_idx_va = idx64_q.va;
    idx64_args.weights_va = idx64_w.va;
    idx64_args.out_scores_va = idx64_sc.va;
    idx64_args.m_tokens = 64;
    const t_ix64 = std.Io.Timestamp.now(io, .awake);
    for (0..5) |_| {
        try device.submitKernelEx(q, k.indexer_score, .{ idx_kv_len, 64, 1 }, .{ 32, 1, 1 }, 0, std.mem.asBytes(&idx64_args), null, .{ .flush_doorbell = false });
        try device.submitBarrier(q, &.{}, sig);
        try device.waitSignal(q, sig, 5_000_000_000);
    }
    const ix64_ms = @as(f64, @floatFromInt(t_ix64.durationTo(std.Io.Timestamp.now(io, .awake)).nanoseconds)) / (1.0e6 * 5.0);

    var ix64_nax_ms: f64 = 0.0;
    if (is_metal) {
        const t_ix64_nax = std.Io.Timestamp.now(io, .awake);
        for (0..5) |_| {
            try device.submitKernelEx(q, k.indexer_score_nax, .{ (idx_kv_len + 31) / 32, 2, 1 }, .{ 256, 1, 1 }, 0, std.mem.asBytes(&idx64_args), null, .{ .flush_doorbell = false });
            try device.submitBarrier(q, &.{}, sig);
            try device.waitSignal(q, sig, 5_000_000_000);
        }
        ix64_nax_ms = @as(f64, @floatFromInt(t_ix64_nax.durationTo(std.Io.Timestamp.now(io, .awake)).nanoseconds)) / (1.0e6 * 5.0);
    } else {
        const t_ix64_b8 = std.Io.Timestamp.now(io, .awake);
        for (0..5) |_| {
            try device.submitKernelEx(q, k.indexer_score_b8, .{ (idx_kv_len + 7) / 8, 64, 1 }, .{ 256, 1, 1 }, 0, std.mem.asBytes(&idx64_args), null, .{ .flush_doorbell = false });
            try device.submitBarrier(q, &.{}, sig);
            try device.waitSignal(q, sig, 5_000_000_000);
        }
        ix64_nax_ms = @as(f64, @floatFromInt(t_ix64_b8.durationTo(std.Io.Timestamp.now(io, .awake)).nanoseconds)) / (1.0e6 * 5.0);
    }
    var ix64_bm32_ms: f64 = 0.0;
    if (!is_metal and k.indexer_score_bm32.symbol_ptr != 0) {
        const t_ix64_bm32 = std.Io.Timestamp.now(io, .awake);
        for (0..5) |_| {
            try device.submitKernelEx(q, k.indexer_score_bm32, .{ (idx_kv_len + 7) / 8, (64 + 31) / 32, 1 }, .{ 256, 1, 1 }, 0, std.mem.asBytes(&idx64_args), null, .{ .flush_doorbell = false });
            try device.submitBarrier(q, &.{}, sig);
            try device.waitSignal(q, sig, 5_000_000_000);
        }
        ix64_bm32_ms = @as(f64, @floatFromInt(t_ix64_bm32.durationTo(std.Io.Timestamp.now(io, .awake)).nanoseconds)) / (1.0e6 * 5.0);
    }

    var ix_i8_m1_ms: f64 = 0.0;
    var ix_i8_m1_crows_ms: f64 = 0.0;
    var ix_i8_pf64_ms: f64 = 0.0;
    if (k.indexer_score_i8_m1_nax != null and k.indexer_score_i8_nax != null) {
        const k_i8_d = try arena.alloc(idx_kv_len * 128, 256);
        const k_sc_d = try arena.alloc(idx_kv_len * 2, 128);
        const cr_h = try allocator.alloc(i32, 16384);
        defer allocator.free(cr_h);
        const cr_step = @max(@as(u32, 1), idx_kv_len / 16384);
        for (0..16384) |ci| cr_h[ci] = @intCast((@as(u32, @intCast(ci)) * cr_step) % idx_kv_len);
        const cr_d = try arena.allocUpload(device, std.mem.sliceAsBytes(cr_h), 256);
        const cl_d = try arena.allocUpload(device, std.mem.asBytes(&@as(u32, 16384)), 64);
        var i8m1_a = abi.Hix2Ds41IndexerScoreI8CrowsArgs{
            .q_idx_va = idx_q.va,
            .weights_va = idx_w.va,
            .k_idx_i8_va = k_i8_d.va,
            .k_idx_sc_va = k_sc_d.va,
            .cand_rows_va = 0,
            .cand_len_va = 0,
            .cand_mask_va = 0,
            .out_scores_va = idx_sc.va,
            .m_tokens = 1,
            .kv_len = idx_kv_len,
            .out_stride = idx_kv_len,
            .n_heads = 32,
            .head_dim = 128,
            .cand_row_stride = 16384,
            .start_pos = idx_kv_len - 1,
            .ratio = 1,
            .weight_scale = 1.0 / 64.0,
            .use_cand_mask = 0,
        };
        try device.submitKernel(q, k.indexer_score_i8_m1_nax.?, .{ (idx_kv_len + 31) / 32, 1, 1 }, .{ 256, 1, 1 }, 0, std.mem.asBytes(&i8m1_a), sig);
        try device.waitSignal(q, sig, 5_000_000_000);
        const t_i8m1 = std.Io.Timestamp.now(io, .awake);
        for (0..8) |_| {
            try device.submitKernelEx(q, k.indexer_score_i8_m1_nax.?, .{ (idx_kv_len + 31) / 32, 1, 1 }, .{ 256, 1, 1 }, 0, std.mem.asBytes(&i8m1_a), null, .{ .flush_doorbell = false });
        }
        try device.submitBarrier(q, &.{}, sig);
        try device.waitSignal(q, sig, 5_000_000_000);
        ix_i8_m1_ms = @as(f64, @floatFromInt(t_i8m1.durationTo(std.Io.Timestamp.now(io, .awake)).nanoseconds)) / (1.0e6 * 8.0);

        var i8cr_a = i8m1_a;
        i8cr_a.cand_rows_va = cr_d.va;
        i8cr_a.cand_len_va = cl_d.va;
        const t_i8cr = std.Io.Timestamp.now(io, .awake);
        for (0..8) |_| {
            try device.submitKernelEx(q, k.indexer_score_i8_m1_nax.?, .{ (16384 + 31) / 32, 1, 1 }, .{ 256, 1, 1 }, 0, std.mem.asBytes(&i8cr_a), null, .{ .flush_doorbell = false });
        }
        try device.submitBarrier(q, &.{}, sig);
        try device.waitSignal(q, sig, 5_000_000_000);
        ix_i8_m1_crows_ms = @as(f64, @floatFromInt(t_i8cr.durationTo(std.Io.Timestamp.now(io, .awake)).nanoseconds)) / (1.0e6 * 8.0);

        var i8pf_a = i8m1_a;
        i8pf_a.q_idx_va = idx64_q.va;
        i8pf_a.weights_va = idx64_w.va;
        i8pf_a.out_scores_va = idx64_sc.va;
        i8pf_a.m_tokens = 64;
        const t_i8pf = std.Io.Timestamp.now(io, .awake);
        for (0..5) |_| {
            try device.submitKernelEx(q, k.indexer_score_i8_nax.?, .{ (idx_kv_len + 31) / 32, 2, 1 }, .{ 256, 1, 1 }, 0, std.mem.asBytes(&i8pf_a), null, .{ .flush_doorbell = false });
            try device.submitBarrier(q, &.{}, sig);
            try device.waitSignal(q, sig, 5_000_000_000);
        }
        ix_i8_pf64_ms = @as(f64, @floatFromInt(t_i8pf.durationTo(std.Io.Timestamp.now(io, .awake)).nanoseconds)) / (1.0e6 * 5.0);
    }

    // Measure 256K indexer_topk, c32_h4 (m1_moe_6p & 5k), bucketed_lds_u4 (vm6_u4, 128t), m=4096 bm64, and 40L m=1 sim
    const sc256_n: u32 = 256_000;
    const sc256_host = try allocator.alloc(f32, sc256_n);
    defer allocator.free(sc256_host);
    for (sc256_host, 0..) |*v, i| {
        v.* = @as(f32, @floatFromInt(@as(u32, @intCast((i *% 2654435761) & 0xFFFF)))) * (1.0 / 65536.0);
    }
    const sc256_d = try arena.allocUpload(device, std.mem.sliceAsBytes(sc256_host), 256);
    const idx256_d = try arena.alloc(512 * 4, 256);
    const cand256_d = try arena.alloc(sc256_n, 256);
    const topk_cand_args = abi.Hix2Ds41IndexerTopkArgs{
        .scores_va = sc256_d.va,
        .out_indices_va = idx256_d.va,
        .out_cand_va = cand256_d.va,
        .m_tokens = 1,
        .score_stride = sc256_n,
        .start_pos = sc256_n - 1,
        .ratio = 1,
        .fixed_kv_len = 0,
        .topk = 512,
        .candidate_blocks = 2048,
        .block_size = 8,
    };
    var topk_mask_args = topk_cand_args;
    topk_mask_args.out_cand_va = 0;
    const tk_iters: usize = 8;
    try device.submitKernel(q, k.indexer_topk, .{ 1, 1, 1 }, .{ 256, 1, 1 }, 0, std.mem.asBytes(&topk_cand_args), sig);
    try device.waitSignal(q, sig, 5_000_000_000);
    const t_tkc = std.Io.Timestamp.now(io, .awake);
    for (0..tk_iters) |_| {
        try device.submitKernelEx(q, k.indexer_topk, .{ 1, 1, 1 }, .{ 256, 1, 1 }, 0, std.mem.asBytes(&topk_cand_args), null, .{ .flush_doorbell = false });
    }
    try device.submitBarrier(q, &.{}, sig);
    try device.waitSignal(q, sig, 5_000_000_000);
    const tk_cand_ms = @as(f64, @floatFromInt(t_tkc.durationTo(std.Io.Timestamp.now(io, .awake)).nanoseconds)) / (1.0e6 * @as(f64, @floatFromInt(tk_iters)));
    const t_tkm = std.Io.Timestamp.now(io, .awake);
    for (0..tk_iters) |_| {
        try device.submitKernelEx(q, k.indexer_topk, .{ 1, 1, 1 }, .{ 256, 1, 1 }, 0, std.mem.asBytes(&topk_mask_args), null, .{ .flush_doorbell = false });
    }
    try device.submitBarrier(q, &.{}, sig);
    try device.waitSignal(q, sig, 5_000_000_000);
    const tk_mask_ms = @as(f64, @floatFromInt(t_tkm.durationTo(std.Io.Timestamp.now(io, .awake)).nanoseconds)) / (1.0e6 * @as(f64, @floatFromInt(tk_iters)));

    if (!is_metal) {
        try out.print(
            "[dsv41-kernel-bench] 5120x5120 dsv41-v6.2 (blob={d:.2} MiB):\n" ++
                "  gemv_m1_dsv41 (sk8):   {d:.3} ms ({d:.1} GB/s)\n" ++
                "  gemv_m6_dsv41 (6x vs m8): {d:.3} ms vs {d:.3} ms\n" ++
                "  gemv_m1_plain8_soa:    {d:.3} ms ({d:.1} GB/s)\n" ++
                "  lm_head_bf16 (m1/m6):  {d:.3} ms ({d:.1} GB/s) | m6_batched={d:.3} ms\n" ++
                "  fwht_quant_m1:         {d:.4} ms\n" ++
                "  sparse_mla (640k):     m1={d:.3} vs mqa_sp16={d:.3} | m6={d:.3} vs mqa_sp8={d:.3} | m{d}={d:.3} ms\n" ++
                "  mxfp4_moe:             32x128={d:.2} ms | 16x128={d:.2} ms\n",
            .{
                @as(f64, @floatFromInt(synth.blob.len)) / (1024.0 * 1024.0),
                gemv_ms,
                bw_gbs,
                sk16_6x_ms,
                sk16_m6_ms,
                p8_ms,
                p8_bw,
                lm_ms,
                lm_gb / (lm_ms * 1.0e-3),
                lm6_ms,
                fw_ms,
                mla_ms,
                mqa_m1_ms,
                mla6_ms,
                mqa_m6_ms,
                M_PF,
                mla_pf_ms,
                mx4_moe_ms,
                mx4_moe16_ms,
            },
        );
        try out.print(
            "  mtp_mxfp8_m5 (5k):     gemv={d:.3} ms vs gemm={d:.3} ms | m1_gemv={d:.3} ms | markov_5x={d:.3} ms\n" ++
                "  mxfp_pf_m{d} (5k):    mxfp8={d:.3} ms ({d:.2} TF) | mxfp4={d:.3} ms ({d:.2} TF) | m1_fp4={d:.3} ms | engram_sdot4_2k={d:.3} ms ({d:.2} TF)\n" ++
                "  indexer_32k_m1:        1w={d:.3} ms vs b8_sharedQ={d:.3} ms | pf_m64={d:.2} ms | bm32={d:.2} ms\n" ++
                "  sparse_mla_mqa8:       m1(64h)={d:.3} ms | m256(64h)={d:.3}->{d:.3} ms | m256(8h)={d:.3}->{d:.3} ms | splitk_m2048(8h,sp1,160M)={d:.3} ms i8(90M)={d:.3} ms ({d:.2}x)\n" ++
                "  mhc_gates_m1 (24x20K): 1tg={d:.4} ms vs split64={d:.4} ms | r25={d:.4} ms\n" ++
                "  router_m1 (384x5120):  1tg={d:.4} ms vs split48={d:.4} ms\n" ++
                "  indexer_topk_256k:     cand={d:.3} ms | mask={d:.3} ms\n",
            .{
                mx8_gv_ms,
                mx8_gm_ms,
                mx8_gv1_ms,
                mk5_ms,
                M_PF,
                mx8_pf_ms,
                mx8_pf_tf,
                mx4_pf_ms,
                mx4_pf_tf,
                mx4_gv1_ms,
                mx8_sd_ms,
                mx8_sd_tf,
                ix1_ms,
                ix8_ms,
                ix64_ms,
                ix64_bm32_ms,
                mla_mqa_m1_ms,
                mla_pf_base_ms,
                mla_pf_mqa_ms,
                mla_pf8_base_ms,
                mla_pf8_mqa_ms,
                mla_sk_m2k_ms,
                mla_sk_i8_m2k_ms,
                if (mla_sk_i8_m2k_ms > 0.0) (mla_sk_m2k_ms / mla_sk_i8_m2k_ms) else 0.0,
                mhc1_ms,
                mhc2_ms,
                mhc_r25_ms,
                rt1_ms,
                rt2_ms,
                tk_cand_ms,
                tk_mask_ms,
            },
        );
        try benchRdnaHi2V6Gate3(allocator, io, device, q, sig, hsaco_dir, &arena, v6_mod_rdna_opt.?, &k, R, K, out);
        return;
    }

    var tk_w6_cand_ms: f64 = 0.0;
    var tk_w6_mask_ms: f64 = 0.0;
    var tk_w6_crows_ms: f64 = 0.0;
    if (k.indexer_topk_p1 != null and k.indexer_topk_fin != null) {
        const crows256_d = try arena.alloc(16384 * 4, 256);
        const clen256_d = try arena.alloc(64, 64);
        const ws256_d = try arena.alloc(2 * 1024 * 1024, 256);
        const w6c_args = abi.Hix2Ds41IndexerTopkMultiArgs{
            .scores_va = sc256_d.va,
            .out_indices_va = idx256_d.va,
            .out_cand_va = 0,
            .out_cand_rows_va = crows256_d.va,
            .out_cand_len_va = clen256_d.va,
            .scratch_va = ws256_d.va,
            .m_tokens = 1,
            .score_stride = sc256_n,
            .start_pos = sc256_n - 1,
            .ratio = 1,
            .fixed_kv_len = 0,
            .topk = 512,
            .candidate_blocks = 2048,
            .block_size = 8,
            .cand_row_stride = 16384,
            .n_tg = 16,
        };
        var w6m_args = w6c_args;
        w6m_args.candidate_blocks = 0;
        w6m_args.out_cand_rows_va = 0;
        w6m_args.out_cand_len_va = 0;
        var w6cr_args = w6c_args;
        w6cr_args.candidate_blocks = 0;
        w6cr_args.n_tg = 0;

        for (0..2) |_| {
            try device.submitKernelEx(q, k.indexer_topk_p1.?, .{ 16, 1, 1 }, .{ 256, 1, 1 }, 0, std.mem.asBytes(&w6c_args), null, .{ .flush_doorbell = false });
            try device.submitKernelEx(q, k.indexer_topk_fin.?, .{ 1, 1, 1 }, .{ 256, 1, 1 }, 0, std.mem.asBytes(&w6c_args), null, .{ .flush_doorbell = false });
        }
        try device.submitBarrier(q, &.{}, sig);
        try device.waitSignal(q, sig, 5_000_000_000);
        const t_w6c = std.Io.Timestamp.now(io, .awake);
        for (0..tk_iters) |_| {
            try device.submitKernelEx(q, k.indexer_topk_p1.?, .{ 16, 1, 1 }, .{ 256, 1, 1 }, 0, std.mem.asBytes(&w6c_args), null, .{ .flush_doorbell = false });
            try device.submitKernelEx(q, k.indexer_topk_fin.?, .{ 1, 1, 1 }, .{ 256, 1, 1 }, 0, std.mem.asBytes(&w6c_args), null, .{ .flush_doorbell = false });
        }
        try device.submitBarrier(q, &.{}, sig);
        try device.waitSignal(q, sig, 5_000_000_000);
        tk_w6_cand_ms = @as(f64, @floatFromInt(t_w6c.durationTo(std.Io.Timestamp.now(io, .awake)).nanoseconds)) / (1.0e6 * @as(f64, @floatFromInt(tk_iters)));

        const t_w6m = std.Io.Timestamp.now(io, .awake);
        for (0..tk_iters) |_| {
            try device.submitKernelEx(q, k.indexer_topk_p1.?, .{ 16, 1, 1 }, .{ 256, 1, 1 }, 0, std.mem.asBytes(&w6m_args), null, .{ .flush_doorbell = false });
            try device.submitKernelEx(q, k.indexer_topk_fin.?, .{ 1, 1, 1 }, .{ 256, 1, 1 }, 0, std.mem.asBytes(&w6m_args), null, .{ .flush_doorbell = false });
        }
        try device.submitBarrier(q, &.{}, sig);
        try device.waitSignal(q, sig, 5_000_000_000);
        tk_w6_mask_ms = @as(f64, @floatFromInt(t_w6m.durationTo(std.Io.Timestamp.now(io, .awake)).nanoseconds)) / (1.0e6 * @as(f64, @floatFromInt(tk_iters)));

        const t_w6cr = std.Io.Timestamp.now(io, .awake);
        for (0..tk_iters) |_| {
            try device.submitKernelEx(q, k.indexer_topk_fin.?, .{ 1, 1, 1 }, .{ 256, 1, 1 }, 0, std.mem.asBytes(&w6cr_args), null, .{ .flush_doorbell = false });
        }
        try device.submitBarrier(q, &.{}, sig);
        try device.waitSignal(q, sig, 5_000_000_000);
        tk_w6_crows_ms = @as(f64, @floatFromInt(t_w6cr.durationTo(std.Io.Timestamp.now(io, .awake)).nanoseconds)) / (1.0e6 * @as(f64, @floatFromInt(tk_iters)));
    }

    const m1_out_d = try arena.alloc(6 * mb_r * 2, 256);
    const m1_moe_args = abi.Hix2V5GemvA8Args{
        .x_i8_va = mb_args.x_i8_va,
        .x_sc_va = mb_args.x_sc_va,
        .desc_va = mb_args.desc_va,
        .router_ids_va = mb_eids.va,
        .out_va = m1_out_d.va,
        .m_tokens = 6,
        .out_stride = mb_r,
        .expert_mod = mb_ne,
        .x_src_div = 6,
        .out_f32 = 0,
        .use_slc = 0,
    };
    const m1_iters: usize = 32;
    try device.submitKernel(q, k.v6_gemv_a8_dsv41_sk16, .{ (mb_r + 15) / 16, 6, 1 }, .{ 512, 1, 1 }, 0, std.mem.asBytes(&m1_moe_args), sig);
    try device.waitSignal(q, sig, 5_000_000_000);
    const t_m1m = std.Io.Timestamp.now(io, .awake);
    for (0..m1_iters) |_| {
        try device.submitKernelEx(q, k.v6_gemv_a8_dsv41_sk16, .{ (mb_r + 15) / 16, 6, 1 }, .{ 512, 1, 1 }, 0, std.mem.asBytes(&m1_moe_args), null, .{ .flush_doorbell = false });
    }
    try device.submitBarrier(q, &.{}, sig);
    try device.waitSignal(q, sig, 5_000_000_000);
    const m1_moe_ms = @as(f64, @floatFromInt(t_m1m.durationTo(std.Io.Timestamp.now(io, .awake)).nanoseconds)) / (1.0e6 * @as(f64, @floatFromInt(m1_iters)));

    const ref_m1_bytes = try allocator.alloc(u16, 6 * mb_r);
    defer allocator.free(ref_m1_bytes);
    try device.submitKernel(q, k.v6_gemv_a8_dsv41_sk16, .{ (mb_r + 15) / 16, 6, 1 }, .{ 512, 1, 1 }, 0, std.mem.asBytes(&m1_moe_args), sig);
    try device.waitSignal(q, sig, 5_000_000_000);
    try arena.copyOut(device, std.mem.sliceAsBytes(ref_m1_bytes), m1_out_d);
    const got_m1_bytes = try allocator.alloc(u16, 6 * mb_r);
    defer allocator.free(got_m1_bytes);
    try device.submitKernel(q, k.v6_gemv_a8_dsv41_c32_h4, .{ (mb_r + 15) / 16, 6, 1 }, .{ 256, 1, 1 }, 0, std.mem.asBytes(&m1_moe_args), sig);
    try device.waitSignal(q, sig, 5_000_000_000);
    try arena.copyOut(device, std.mem.sliceAsBytes(got_m1_bytes), m1_out_d);
    var c32h4_diff: f64 = 0.0;
    for (ref_m1_bytes, got_m1_bytes) |rv, gv| {
        const d = @abs(util.common.f16BitsToF64(rv) - util.common.f16BitsToF64(gv));
        if (d > c32h4_diff) c32h4_diff = d;
    }
    if (c32h4_diff > 5e-3) {
        try out.print("PARITY FAIL c32_h4={e}\n", .{c32h4_diff});
        return error.VerificationFailed;
    }

    const t_c32h4 = std.Io.Timestamp.now(io, .awake);
    for (0..m1_iters) |_| {
        try device.submitKernelEx(q, k.v6_gemv_a8_dsv41_c32_h4, .{ (mb_r + 15) / 16, 6, 1 }, .{ 256, 1, 1 }, 0, std.mem.asBytes(&m1_moe_args), null, .{ .flush_doorbell = false });
    }
    try device.submitBarrier(q, &.{}, sig);
    try device.waitSignal(q, sig, 5_000_000_000);
    const m1_c32h4_ms = @as(f64, @floatFromInt(t_c32h4.durationTo(std.Io.Timestamp.now(io, .awake)).nanoseconds)) / (1.0e6 * @as(f64, @floatFromInt(m1_iters)));
    var m1_s16_ms: f64 = 0.0;
    if (k.v6_gemv_a8_dsv41_soa_u4_c32_s16) |s16_k| {
        try device.submitKernel(q, s16_k, .{ (mb_r + 15) / 16, 6, 1 }, .{ 256, 1, 1 }, 0, std.mem.asBytes(&m1_moe_args), sig);
        try device.waitSignal(q, sig, 5_000_000_000);
        const t_s16m = std.Io.Timestamp.now(io, .awake);
        for (0..m1_iters) |_| {
            try device.submitKernelEx(q, s16_k, .{ (mb_r + 15) / 16, 6, 1 }, .{ 256, 1, 1 }, 0, std.mem.asBytes(&m1_moe_args), null, .{ .flush_doorbell = false });
        }
        try device.submitBarrier(q, &.{}, sig);
        try device.waitSignal(q, sig, 5_000_000_000);
        m1_s16_ms = @as(f64, @floatFromInt(t_s16m.durationTo(std.Io.Timestamp.now(io, .awake)).nanoseconds)) / (1.0e6 * @as(f64, @floatFromInt(m1_iters)));
    }

    try device.submitKernel(q, k.v6_gemv_a8_dsv41_c32_h4, .{ R / 16, 1, 1 }, .{ 256, 1, 1 }, 0, std.mem.asBytes(&d_args), sig);
    try device.waitSignal(q, sig, 5_000_000_000);
    const t_5k_c32h4 = std.Io.Timestamp.now(io, .awake);
    for (0..iters) |_| {
        for (0..batch) |_| {
            try device.submitKernelEx(q, k.v6_gemv_a8_dsv41_c32_h4, .{ R / 16, 1, 1 }, .{ 256, 1, 1 }, 0, std.mem.asBytes(&d_args), null, .{ .flush_doorbell = false });
        }
        try device.submitBarrier(q, &.{}, sig);
        try device.waitSignal(q, sig, 5_000_000_000);
    }
    const d41_c32h4_ms = @as(f64, @floatFromInt(t_5k_c32h4.durationTo(std.Io.Timestamp.now(io, .awake)).nanoseconds)) / (1.0e6 * @as(f64, @floatFromInt(iters * batch)));

    const vm6_test_d = try arena.alloc(36 * mb_r * 2, 256);
    var vm6_ref_args = vm6_args;
    vm6_ref_args.out_va = vm6_test_d.va;
    try device.submitKernel(q, k.v6_gemv_a8_dsv41_bucketed_sk16, .{ (mb_r + 15) / 16, 36, 1 }, .{ 512, 1, 1 }, 0, std.mem.asBytes(&vm6_args), sig);
    try device.waitSignal(q, sig, 5_000_000_000);
    try device.submitKernel(q, k.v6_gemv_a8_dsv41_bucketed_lds_u4, .{ (mb_r + 15) / 16, 36, 1 }, .{ 128, 1, 1 }, 0, std.mem.asBytes(&vm6_ref_args), sig);
    try device.waitSignal(q, sig, 5_000_000_000);
    const vm6_ref_h = try allocator.alloc(u16, 36 * mb_r);
    defer allocator.free(vm6_ref_h);
    const vm6_got_h = try allocator.alloc(u16, 36 * mb_r);
    defer allocator.free(vm6_got_h);
    try arena.copyOut(device, std.mem.sliceAsBytes(vm6_ref_h), mb_out);
    try arena.copyOut(device, std.mem.sliceAsBytes(vm6_got_h), vm6_test_d);
    var vm6_max_diff: f64 = 0.0;
    for (vm6_ref_h, vm6_got_h) |r16, g16| {
        const d = @abs(@as(f64, @as(f16, @bitCast(r16))) - @as(f64, @as(f16, @bitCast(g16))));
        if (d > vm6_max_diff) vm6_max_diff = d;
    }
    if (vm6_max_diff > 1.0e-2) {
        try out.print("FAIL vm6_u4 parity max_diff={e:.4}\n", .{vm6_max_diff});
        return error.TestUnexpectedResult;
    }
    const t_vm6_u4 = std.Io.Timestamp.now(io, .awake);
    for (0..iters) |_| {
        try device.submitKernelEx(q, k.v6_gemv_a8_dsv41_bucketed_lds_u4, .{ (mb_r + 15) / 16, 36, 1 }, .{ 128, 1, 1 }, 0, std.mem.asBytes(&vm6_ref_args), null, .{ .flush_doorbell = false });
    }
    try device.submitBarrier(q, &.{}, sig);
    try device.waitSignal(q, sig, 5_000_000_000);
    const vm6_u4_ms = @as(f64, @floatFromInt(t_vm6_u4.durationTo(std.Io.Timestamp.now(io, .awake)).nanoseconds)) / (1.0e6 * @as(f64, @floatFromInt(iters)));

    const m4k_pairs: u32 = 4096 * 6;
    const m4k_eids_h = try allocator.alloc(i32, m4k_pairs);
    defer allocator.free(m4k_eids_h);
    for (m4k_eids_h, 0..) |*e, i| e.* = @intCast((i * 17 + 5) % mb_ne);
    const m4k_eids = try arena.allocUpload(device, std.mem.sliceAsBytes(m4k_eids_h), 128);
    const m4k_sp = try arena.alloc(m4k_pairs * 4, 128);
    const m4k_x_i8 = try arena.alloc(4096 * K, 256);
    const m4k_x_sc = try arena.alloc(4096 * 4, 256);
    const m4k_out = try arena.alloc(m4k_pairs * mb_r * 2, 256);
    try arena.zeroSlice(allocator, device, m4k_x_sc);
    try device.submitKernel(q, k.moe_bucket, .{ 1, 1, 1 }, .{ 256, 1, 1 }, 0, std.mem.asBytes(&abi.Hix2Ds41MoeBucketArgs{
        .eids_va = m4k_eids.va,
        .active_eids_va = mb_ae.va,
        .active_offs_va = mb_ao.va,
        .sorted_pairs_va = m4k_sp.va,
        .pairs = m4k_pairs,
        .n_experts = mb_ne,
    }), sig);
    try device.waitSignal(q, sig, 5_000_000_000);
    var m4k_args = mb_args;
    m4k_args.x_i8_va = m4k_x_i8.va;
    m4k_args.x_sc_va = m4k_x_sc.va;
    m4k_args.sorted_pairs_va = m4k_sp.va;
    m4k_args.out_va = m4k_out.va;
    try device.submitKernel(q, k.v6_moe_nax_bucketed_bm64, .{ (mb_r + 63) / 64, mb_ne, 1 }, .{ 128, 1, 1 }, 0, std.mem.asBytes(&m4k_args), sig);
    try device.waitSignal(q, sig, 5_000_000_000);
    const t_m4k_bm64 = std.Io.Timestamp.now(io, .awake);
    for (0..3) |_| {
        try device.submitKernelEx(q, k.v6_moe_nax_bucketed_bm64, .{ (mb_r + 63) / 64, mb_ne, 1 }, .{ 128, 1, 1 }, 0, std.mem.asBytes(&m4k_args), null, .{ .flush_doorbell = false });
        try device.submitBarrier(q, &.{}, sig);
        try device.waitSignal(q, sig, 5_000_000_000);
    }
    const m4k_bm64_ms = @as(f64, @floatFromInt(t_m4k_bm64.durationTo(std.Io.Timestamp.now(io, .awake)).nanoseconds)) / (1.0e6 * 3.0);

    const swiglu_sim_out = try arena.alloc(6 * mb_r * 2, 256);
    const t_sim_old = std.Io.Timestamp.now(io, .awake);
    for (0..40) |_| {
        for (0..5) |_| {
            try device.submitKernelEx(q, k.fwht_quant_i8, .{ 1, 1, 1 }, .{ 256, 1, 1 }, 0, std.mem.asBytes(&fw_args), null, .{ .flush_doorbell = false });
            try device.submitKernelEx(q, k.v6_gemv_a8_dsv41_sk16, .{ R / 16, 1, 1 }, .{ 512, 1, 1 }, 0, std.mem.asBytes(&d_args), null, .{ .flush_doorbell = false });
        }
        try device.submitKernelEx(q, k.mhc_gates_p1, .{ 1, 64, 1 }, .{ 128, 1, 1 }, 0, std.mem.asBytes(&mhc2_args), null, .{ .flush_doorbell = false });
        try device.submitKernelEx(q, k.mhc_gates_p2, .{ 1, 1, 1 }, .{ 32, 1, 1 }, 0, std.mem.asBytes(&mhc2_args), null, .{ .flush_doorbell = false });
        try device.submitKernelEx(q, k.router_p1, .{ (mb_ne + 7) / 8, 1, 1 }, .{ 256, 1, 1 }, 0, std.mem.asBytes(&r2_args), null, .{ .flush_doorbell = false });
        try device.submitKernelEx(q, k.router_p2, .{ 1, 1, 1 }, .{ 256, 1, 1 }, 0, std.mem.asBytes(&r2_args), null, .{ .flush_doorbell = false });
        try device.submitKernelEx(q, k.v6_gemv_a8_dsv41_sk16, .{ (mb_r + 15) / 16, 6, 1 }, .{ 512, 1, 1 }, 0, std.mem.asBytes(&m1_moe_args), null, .{ .flush_doorbell = false });
        try device.submitKernelEx(q, k.v6_gemv_a8_dsv41_sk16, .{ (mb_r + 15) / 16, 6, 1 }, .{ 512, 1, 1 }, 0, std.mem.asBytes(&m1_moe_args), null, .{ .flush_doorbell = false });
        try device.submitKernelEx(q, k.clamped_swiglu, .{ (6 * mb_r + 255) / 256, 1, 1 }, .{ 256, 1, 1 }, 0, std.mem.asBytes(&abi.Hix2Ds41ClampedSwigluArgs{ .gate_va = m1_out_d.va, .up_va = m1_out_d.va, .out_va = swiglu_sim_out.va, .n_rows = 6, .inter_dim = mb_r, .limit = 10.0 }), null, .{ .flush_doorbell = false });
        try device.submitKernelEx(q, k.fwht_quant_i8, .{ 6, 1, 1 }, .{ 256, 1, 1 }, 0, std.mem.asBytes(&fw_args), null, .{ .flush_doorbell = false });
        try device.submitKernelEx(q, k.v6_gemv_a8_dsv41_sk16, .{ (mb_r + 15) / 16, 6, 1 }, .{ 512, 1, 1 }, 0, std.mem.asBytes(&m1_moe_args), null, .{ .flush_doorbell = false });
    }
    try device.submitBarrier(q, &.{}, sig);
    try device.waitSignal(q, sig, 5_000_000_000);
    const sim_old_ms = @as(f64, @floatFromInt(t_sim_old.durationTo(std.Io.Timestamp.now(io, .awake)).nanoseconds)) / 1.0e6;

    const t_sim_new = std.Io.Timestamp.now(io, .awake);
    for (0..40) |_| {
        for (0..5) |_| {
            try device.submitKernelEx(q, k.fwht_quant_i8, .{ 1, 1, 1 }, .{ 256, 1, 1 }, 0, std.mem.asBytes(&fw_args), null, .{ .flush_doorbell = false });
            try device.submitKernelEx(q, k.v6_gemv_a8_dsv41_c32_h4, .{ R / 16, 1, 1 }, .{ 256, 1, 1 }, 0, std.mem.asBytes(&d_args), null, .{ .flush_doorbell = false });
        }
        try device.submitKernelEx(q, k.mhc_gates_p1, .{ 1, 64, 1 }, .{ 128, 1, 1 }, 0, std.mem.asBytes(&mhc2_args), null, .{ .flush_doorbell = false });
        try device.submitKernelEx(q, k.mhc_gates_p2, .{ 1, 1, 1 }, .{ 32, 1, 1 }, 0, std.mem.asBytes(&mhc2_args), null, .{ .flush_doorbell = false });
        try device.submitKernelEx(q, k.router_p1, .{ (mb_ne + 7) / 8, 1, 1 }, .{ 256, 1, 1 }, 0, std.mem.asBytes(&r2_args), null, .{ .flush_doorbell = false });
        try device.submitKernelEx(q, k.router_p2, .{ 1, 1, 1 }, .{ 256, 1, 1 }, 0, std.mem.asBytes(&r2_args), null, .{ .flush_doorbell = false });
        try device.submitKernelEx(q, k.v6_gemv_a8_dsv41_c32_h4, .{ (mb_r + 15) / 16, 6, 1 }, .{ 256, 1, 1 }, 0, std.mem.asBytes(&m1_moe_args), null, .{ .flush_doorbell = false });
        try device.submitKernelEx(q, k.v6_gemv_a8_dsv41_c32_h4, .{ (mb_r + 15) / 16, 6, 1 }, .{ 256, 1, 1 }, 0, std.mem.asBytes(&m1_moe_args), null, .{ .flush_doorbell = false });
        try device.submitKernelEx(q, k.clamped_swiglu, .{ (6 * mb_r + 255) / 256, 1, 1 }, .{ 256, 1, 1 }, 0, std.mem.asBytes(&abi.Hix2Ds41ClampedSwigluArgs{ .gate_va = m1_out_d.va, .up_va = m1_out_d.va, .out_va = swiglu_sim_out.va, .n_rows = 6, .inter_dim = mb_r, .limit = 10.0 }), null, .{ .flush_doorbell = false });
        try device.submitKernelEx(q, k.fwht_quant_i8, .{ 6, 1, 1 }, .{ 256, 1, 1 }, 0, std.mem.asBytes(&fw_args), null, .{ .flush_doorbell = false });
        try device.submitKernelEx(q, k.v6_gemv_a8_dsv41_c32_h4, .{ (mb_r + 15) / 16, 6, 1 }, .{ 256, 1, 1 }, 0, std.mem.asBytes(&m1_moe_args), null, .{ .flush_doorbell = false });
    }
    try device.submitBarrier(q, &.{}, sig);
    try device.waitSignal(q, sig, 5_000_000_000);
    const sim_new_ms = @as(f64, @floatFromInt(t_sim_new.durationTo(std.Io.Timestamp.now(io, .awake)).nanoseconds)) / 1.0e6;

    // Parity + Cold-DRAM (>512 MiB rotating) m=1 benchmark + m=4096 1-layer prefill breakdown
    var sk16h4_args = d_args;
    sk16h4_args.out_va = out_buf.va;
    try device.submitKernel(q, k.v6_gemv_a8_dsv41_sk16_h4, .{ R / 16, 1, 1 }, .{ 512, 1, 1 }, 0, std.mem.asBytes(&sk16h4_args), sig);
    try device.waitSignal(q, sig, 5_000_000_000);
    const sk16_ref_h = try allocator.alloc(u16, R);
    defer allocator.free(sk16_ref_h);
    const sk16_h4_h = try allocator.alloc(u16, R);
    defer allocator.free(sk16_h4_h);
    try arena.copyOut(device, std.mem.sliceAsBytes(sk16_h4_h), out_buf);
    try device.submitKernel(q, k.v6_gemv_a8_dsv41_sk16, .{ R / 16, 1, 1 }, .{ 512, 1, 1 }, 0, std.mem.asBytes(&d_args), sig);
    try device.waitSignal(q, sig, 5_000_000_000);
    try arena.copyOut(device, std.mem.sliceAsBytes(sk16_ref_h), out_buf);
    var sk16h4_diff: f64 = 0.0;
    for (sk16_ref_h, sk16_h4_h) |rv, gv| {
        const d = @abs(util.common.f16BitsToF64(rv) - util.common.f16BitsToF64(gv));
        if (d > sk16h4_diff) sk16h4_diff = d;
    }
    if (sk16h4_diff > 5e-3) {
        try out.print("PARITY FAIL sk16_h4={e}\n", .{sk16h4_diff});
        return error.VerificationFailed;
    }

    var cold_arena = try arena_mod.VramArena.init(device, 0, 5200 * 1024 * 1024, mem_kind);
    defer cold_arena.deinit(device);

    // Parity gates for Wave 4 kernels: soa_u4 / soa_mlp (HI2 + plain8 + m=6 MoE), decode_i8_soa_u4
    {
        try device.submitKernel(q, k.v6_gemv_a8_dsv41_soa_u4, .{ R / 16, 1, 1 }, .{ 128, 1, 1 }, 0, std.mem.asBytes(&d_args), sig);
        try device.waitSignal(q, sig, 5_000_000_000);
        try arena.copyOut(device, std.mem.sliceAsBytes(sk16_h4_h), out_buf);
        var soau4_diff: f64 = 0.0;
        for (sk16_ref_h, sk16_h4_h) |rv, gv| {
            const d = @abs(util.common.f16BitsToF64(rv) - util.common.f16BitsToF64(gv));
            if (d > soau4_diff) soau4_diff = d;
        }
        if (soau4_diff > 5e-3) {
            try out.print("PARITY FAIL soa_u4_hi2={e}\n", .{soau4_diff});
            return error.VerificationFailed;
        }
        if (k.v6_gemv_a8_dsv41_soa_mlp) |mlp_k| {
            try device.submitKernel(q, mlp_k, .{ R / 16, 1, 1 }, .{ 256, 1, 1 }, 0, std.mem.asBytes(&d_args), sig);
            try device.waitSignal(q, sig, 5_000_000_000);
            try arena.copyOut(device, std.mem.sliceAsBytes(sk16_h4_h), out_buf);
            var mlp_diff: f64 = 0.0;
            for (sk16_ref_h, sk16_h4_h) |rv, gv| {
                const d = @abs(util.common.f16BitsToF64(rv) - util.common.f16BitsToF64(gv));
                if (d > mlp_diff) mlp_diff = d;
            }
            if (mlp_diff > 5e-3) {
                try out.print("PARITY FAIL soa_mlp_hi2={e}\n", .{mlp_diff});
                return error.VerificationFailed;
            }
            try device.submitKernel(q, mlp_k, .{ (mb_r + 15) / 16, 6, 1 }, .{ 256, 1, 1 }, 0, std.mem.asBytes(&m1_moe_args), sig);
            try device.waitSignal(q, sig, 5_000_000_000);
            try arena.copyOut(device, std.mem.sliceAsBytes(got_m1_bytes), m1_out_d);
            var mlp_moe_diff: f64 = 0.0;
            for (ref_m1_bytes, got_m1_bytes) |rv, gv| {
                const d = @abs(util.common.f16BitsToF64(rv) - util.common.f16BitsToF64(gv));
                if (d > mlp_moe_diff) mlp_moe_diff = d;
            }
            if (mlp_moe_diff > 5e-3) {
                try out.print("PARITY FAIL soa_mlp_m6_moe={e}\n", .{mlp_moe_diff});
                return error.VerificationFailed;
            }
        }
        try device.submitKernel(q, k.v6_gemv_a8_dsv41_sk16, .{ R / 16, 1, 1 }, .{ 512, 1, 1 }, 0, std.mem.asBytes(&d_args_p8), sig);
        try device.waitSignal(q, sig, 5_000_000_000);
        try arena.copyOut(device, std.mem.sliceAsBytes(sk16_ref_h), out_buf);
        try device.submitKernel(q, k.v6_gemv_a8_dsv41_soa_u4, .{ R / 16, 1, 1 }, .{ 128, 1, 1 }, 0, std.mem.asBytes(&d_args_p8), sig);
        try device.waitSignal(q, sig, 5_000_000_000);
        try arena.copyOut(device, std.mem.sliceAsBytes(sk16_h4_h), out_buf);
        var p8u4_diff: f64 = 0.0;
        for (sk16_ref_h, sk16_h4_h) |rv, gv| {
            const d = @abs(util.common.f16BitsToF64(rv) - util.common.f16BitsToF64(gv));
            if (d > p8u4_diff) p8u4_diff = d;
        }
        if (p8u4_diff > 5e-3) {
            try out.print("PARITY FAIL soa_u4_plain8={e}\n", .{p8u4_diff});
            return error.VerificationFailed;
        }
        if (k.v6_gemv_a8_dsv41_soa_mlp) |mlp_k| {
            try device.submitKernel(q, mlp_k, .{ R / 16, 1, 1 }, .{ 256, 1, 1 }, 0, std.mem.asBytes(&d_args_p8), sig);
            try device.waitSignal(q, sig, 5_000_000_000);
            try arena.copyOut(device, std.mem.sliceAsBytes(sk16_h4_h), out_buf);
            var mlp_p8_diff: f64 = 0.0;
            for (sk16_ref_h, sk16_h4_h) |rv, gv| {
                const d = @abs(util.common.f16BitsToF64(rv) - util.common.f16BitsToF64(gv));
                if (d > mlp_p8_diff) mlp_p8_diff = d;
            }
            if (mlp_p8_diff > 5e-3) {
                try out.print("PARITY FAIL soa_mlp_plain8={e}\n", .{mlp_p8_diff});
                return error.VerificationFailed;
            }
        }

        // decode_to_i8_soa_u4 byte-exact check (HI2 + plain8)
        const w_ref_h = try allocator.alloc(u8, R * K);
        defer allocator.free(w_ref_h);
        const w_got_h = try allocator.alloc(u8, R * K);
        defer allocator.free(w_got_h);
        try device.submitKernel(q, k.v6_decode_i8_soa, dec_grid, .{ 256, 1, 1 }, 0, std.mem.asBytes(&dec_args), sig);
        try device.waitSignal(q, sig, 5_000_000_000);
        try arena.copyOut(device, w_ref_h, w_i8);
        try device.submitKernel(q, k.v6_decode_i8_soa_u4, .{ R / 16, ((K / 16) + 15) / 16, 1 }, .{ 128, 1, 1 }, 0, std.mem.asBytes(&dec_args), sig);
        try device.waitSignal(q, sig, 5_000_000_000);
        try arena.copyOut(device, w_got_h, w_i8);
        if (!std.mem.eql(u8, w_ref_h, w_got_h)) {
            try out.print("PARITY FAIL decode_to_i8_soa_u4 (HI2)\n", .{});
            return error.VerificationFailed;
        }
        var dec_p8 = dec_args;
        dec_p8.desc_va = desc_p8_d.va;
        try device.submitKernel(q, k.v6_decode_i8_soa, dec_grid, .{ 256, 1, 1 }, 0, std.mem.asBytes(&dec_p8), sig);
        try device.waitSignal(q, sig, 5_000_000_000);
        try arena.copyOut(device, w_ref_h, w_i8);
        try device.submitKernel(q, k.v6_decode_i8_soa_u4, .{ R / 16, ((K / 16) + 15) / 16, 1 }, .{ 128, 1, 1 }, 0, std.mem.asBytes(&dec_p8), sig);
        try device.waitSignal(q, sig, 5_000_000_000);
        try arena.copyOut(device, w_got_h, w_i8);
        if (!std.mem.eql(u8, w_ref_h, w_got_h)) {
            try out.print("PARITY FAIL decode_to_i8_soa_u4 (plain8)\n", .{});
            return error.VerificationFailed;
        }
        try device.submitKernel(q, k.v6_gemv_a8_dsv41_sk8_h4, .{ R / 16, 1, 1 }, .{ 256, 1, 1 }, 0, std.mem.asBytes(&d_args), sig);
        try device.waitSignal(q, sig, 5_000_000_000);
        try arena.copyOut(device, std.mem.sliceAsBytes(sk16_h4_h), out_buf);
        try device.submitKernel(q, k.v6_gemv_a8_dsv41_sk16, .{ R / 16, 1, 1 }, .{ 512, 1, 1 }, 0, std.mem.asBytes(&d_args), sig);
        try device.waitSignal(q, sig, 5_000_000_000);
        try arena.copyOut(device, std.mem.sliceAsBytes(sk16_ref_h), out_buf);
        var sk8h4_diff: f64 = 0.0;
        for (sk16_ref_h, sk16_h4_h) |rv, gv| {
            const d = @abs(util.common.f16BitsToF64(rv) - util.common.f16BitsToF64(gv));
            if (d > sk8h4_diff) sk8h4_diff = d;
        }
        if (sk8h4_diff > 5e-3) {
            try out.print("PARITY FAIL sk8_h4_hi2={e}\n", .{sk8h4_diff});
            return error.VerificationFailed;
        }
    }

    const COLD_N: usize = 48;
    var cold_5k_args: [COLD_N]abi.Hix2V5GemvA8Args = undefined;
    for (0..COLD_N) |ci| {
        const c_blob = try cold_arena.allocUpload(device, synth.blob, 256);
        var c_desc: [1]abi.Hix2Hi2V6Desc = undefined;
        try hi2_blob.fillV6DescsFromBlob(synth.blob, c_blob.va, &c_desc);
        const c_desc_d = try cold_arena.allocUpload(device, std.mem.sliceAsBytes(&c_desc), 128);
        cold_5k_args[ci] = d_args;
        cold_5k_args[ci].desc_va = c_desc_d.va;
    }
    // Cold 48-blob m=1 benchmark (48 * blob > 500 MB > SLC)
    const timeCold5k = struct {
        fn run(
            dev: hal.DeviceHAL,
            qh: hal.QueueHandle,
            sh: *hal.Signal,
            io_h: std.Io,
            kd: hal.KernelDesc,
            grid: [3]u32,
            block: [3]u32,
            args_arr: *const [COLD_N]abi.Hix2V5GemvA8Args,
        ) !f64 {
            for (0..COLD_N) |ci| {
                try dev.submitKernelEx(qh, kd, grid, block, 0, std.mem.asBytes(&args_arr[ci]), null, .{ .flush_doorbell = false });
            }
            try dev.submitBarrier(qh, &.{}, sh);
            try dev.waitSignal(qh, sh, 10_000_000_000);
            const t_c = std.Io.Timestamp.now(io_h, .awake);
            for (0..4) |_| {
                for (0..COLD_N) |ci| {
                    try dev.submitKernelEx(qh, kd, grid, block, 0, std.mem.asBytes(&args_arr[ci]), null, .{ .flush_doorbell = false });
                }
                try dev.submitBarrier(qh, &.{}, sh);
                try dev.waitSignal(qh, sh, 10_000_000_000);
            }
            return @as(f64, @floatFromInt(t_c.durationTo(std.Io.Timestamp.now(io_h, .awake)).nanoseconds)) / (1.0e6 * @as(f64, 4 * COLD_N));
        }
    };
    const cold_sk16_ms = try timeCold5k.run(device, q, sig, io, k.v6_gemv_a8_dsv41_sk16, .{ R / 16, 1, 1 }, .{ 512, 1, 1 }, &cold_5k_args);
    const cold_sk16_h4_ms = try timeCold5k.run(device, q, sig, io, k.v6_gemv_a8_dsv41_sk16_h4, .{ R / 16, 1, 1 }, .{ 512, 1, 1 }, &cold_5k_args);
    const cold_sk8_h4_ms = try timeCold5k.run(device, q, sig, io, k.v6_gemv_a8_dsv41_sk8_h4, .{ R / 16, 1, 1 }, .{ 256, 1, 1 }, &cold_5k_args);
    const cold_soa_u4_ms = try timeCold5k.run(device, q, sig, io, k.v6_gemv_a8_dsv41_soa_u4, .{ R / 16, 1, 1 }, .{ 128, 1, 1 }, &cold_5k_args);
    const cold_c32_h4_ms = try timeCold5k.run(device, q, sig, io, k.v6_gemv_a8_dsv41_c32_h4, .{ R / 16, 1, 1 }, .{ 256, 1, 1 }, &cold_5k_args);
    // Parity checks for soa_u4_c32 and soa_u4_c32_r2 (HI2 + m=6 MoE + plain8)
    {
        try device.submitKernel(q, k.v6_gemv_a8_dsv41_sk16, .{ R / 16, 1, 1 }, .{ 512, 1, 1 }, 0, std.mem.asBytes(&d_args), sig);
        try device.waitSignal(q, sig, 5_000_000_000);
        try arena.copyOut(device, std.mem.sliceAsBytes(sk16_ref_h), out_buf);
        if (k.v6_gemv_a8_dsv41_soa_u4_c32) |sc32_k| {
            try device.submitKernel(q, sc32_k, .{ R / 16, 1, 1 }, .{ 256, 1, 1 }, 0, std.mem.asBytes(&d_args), sig);
            try device.waitSignal(q, sig, 5_000_000_000);
            try arena.copyOut(device, std.mem.sliceAsBytes(sk16_h4_h), out_buf);
            var sc_diff: f64 = 0.0;
            for (sk16_ref_h, sk16_h4_h) |rv, gv| {
                const d = @abs(util.common.f16BitsToF64(rv) - util.common.f16BitsToF64(gv));
                if (d > sc_diff) sc_diff = d;
            }
            if (sc_diff > 5e-3) {
                try out.print("PARITY FAIL soa_u4_c32_hi2={e}\n", .{sc_diff});
                return error.VerificationFailed;
            }
            try device.submitKernel(q, sc32_k, .{ (mb_r + 15) / 16, 6, 1 }, .{ 256, 1, 1 }, 0, std.mem.asBytes(&m1_moe_args), sig);
            try device.waitSignal(q, sig, 5_000_000_000);
            try arena.copyOut(device, std.mem.sliceAsBytes(got_m1_bytes), m1_out_d);
            var sc_moe_diff: f64 = 0.0;
            for (ref_m1_bytes, got_m1_bytes) |rv, gv| {
                const d = @abs(util.common.f16BitsToF64(rv) - util.common.f16BitsToF64(gv));
                if (d > sc_moe_diff) sc_moe_diff = d;
            }
            if (sc_moe_diff > 5e-3) {
                try out.print("PARITY FAIL soa_u4_c32_m6={e}\n", .{sc_moe_diff});
                return error.VerificationFailed;
            }
        }
        if (k.v6_gemv_a8_dsv41_soa_u4_c32_r2) |sc32r2_k| {
            try device.submitKernel(q, sc32r2_k, .{ (R + 31) / 32, 1, 1 }, .{ 256, 1, 1 }, 0, std.mem.asBytes(&d_args), sig);
            try device.waitSignal(q, sig, 5_000_000_000);
            try arena.copyOut(device, std.mem.sliceAsBytes(sk16_h4_h), out_buf);
            var r2_diff: f64 = 0.0;
            for (sk16_ref_h, sk16_h4_h) |rv, gv| {
                const d = @abs(util.common.f16BitsToF64(rv) - util.common.f16BitsToF64(gv));
                if (d > r2_diff) r2_diff = d;
            }
            if (r2_diff > 5e-3) {
                try out.print("PARITY FAIL soa_u4_c32_r2={e}\n", .{r2_diff});
                return error.VerificationFailed;
            }
            try device.submitKernel(q, sc32r2_k, .{ (mb_r + 31) / 32, 6, 1 }, .{ 256, 1, 1 }, 0, std.mem.asBytes(&m1_moe_args), sig);
            try device.waitSignal(q, sig, 5_000_000_000);
            try arena.copyOut(device, std.mem.sliceAsBytes(got_m1_bytes), m1_out_d);
            var r2m_diff: f64 = 0.0;
            for (ref_m1_bytes, got_m1_bytes) |rv, gv| {
                const d = @abs(util.common.f16BitsToF64(rv) - util.common.f16BitsToF64(gv));
                if (d > r2m_diff) r2m_diff = d;
            }
            if (r2m_diff > 5e-3) {
                try out.print("PARITY FAIL soa_u4_c32_r2_m6={e}\n", .{r2m_diff});
                return error.VerificationFailed;
            }
        }
    }

    const cold_sk8_r2_ms = try timeCold5k.run(device, q, sig, io, k.v6_gemv_a8_dsv41_sk8_r2, .{ R / 32, 1, 1 }, .{ 256, 1, 1 }, &cold_5k_args);
    const cold_soa_mlp_ms = if (k.v6_gemv_a8_dsv41_soa_mlp) |mlp_k|
        try timeCold5k.run(device, q, sig, io, mlp_k, .{ R / 16, 1, 1 }, .{ 256, 1, 1 }, &cold_5k_args)
    else
        0.0;
    const cold_soa_c32_ms = if (k.v6_gemv_a8_dsv41_soa_u4_c32) |sc32_k|
        try timeCold5k.run(device, q, sig, io, sc32_k, .{ R / 16, 1, 1 }, .{ 256, 1, 1 }, &cold_5k_args)
    else
        0.0;
    const cold_soa_c32_r2_ms = if (k.v6_gemv_a8_dsv41_soa_u4_c32_r2) |sc32r2_k|
        try timeCold5k.run(device, q, sig, io, sc32r2_k, .{ (R + 31) / 32, 1, 1 }, .{ 256, 1, 1 }, &cold_5k_args)
    else
        0.0;

    // Real SoA HI2 (cid=6, is_soa=true, matching M5U-qad) parity & 48-blob cold DRAM benchmark
    var synth_soa_hi2 = try buildSynthV6(allocator, R, K, &.{6}, 1, true, 0, 0xBEEF_6666);
    defer synth_soa_hi2.deinit();
    var cold_soa_h4_ms: f64 = 0.0;
    var cold_soa_c32h4_ms: f64 = 0.0;
    var cold_soa_mlp_hi2_ms: f64 = 0.0;
    var cold_soa_c32_hi2_ms: f64 = 0.0;
    var cold_soa_c32_r2_hi2_ms: f64 = 0.0;
    var cold_soa_s16_ms: f64 = 0.0;
    var cold_soa_shfl_ms: f64 = 0.0;
    var cold_soa_fp16_ms: f64 = 0.0;
    var w6_soa_coal_ms: f64 = 0.0;
    var w6_qkv_h4_ms: f64 = 0.0;
    var w6_qkv_coal_ms: f64 = 0.0;
    var w6_m1_w13_ms: f64 = 0.0;
    {
        var soa_args = d_args;
        var cold_soa_args: [COLD_N]abi.Hix2V5GemvA8Args = undefined;
        for (0..COLD_N) |ci| {
            const sb = try cold_arena.allocUpload(device, synth_soa_hi2.blob, 256);
            var sd: [1]abi.Hix2Hi2V6Desc = undefined;
            try hi2_blob.fillV6DescsFromBlob(synth_soa_hi2.blob, sb.va, &sd);
            const sd_d = try cold_arena.allocUpload(device, std.mem.sliceAsBytes(&sd), 128);
            cold_soa_args[ci] = d_args;
            cold_soa_args[ci].desc_va = sd_d.va;
        }
        soa_args.desc_va = cold_soa_args[0].desc_va;

        try device.submitKernel(q, k.v6_gemv_a8_dsv41_sk16, .{ R / 16, 1, 1 }, .{ 512, 1, 1 }, 0, std.mem.asBytes(&soa_args), sig);
        try device.waitSignal(q, sig, 5_000_000_000);
        try arena.copyOut(device, std.mem.sliceAsBytes(sk16_ref_h), out_buf);
        if (k.v6_gemv_a8_dsv41_soa_u4_c32) |sc32_k| {
            try arena.zeroSlice(allocator, device, out_buf);
            try device.submitKernel(q, sc32_k, .{ R / 16, 1, 1 }, .{ 256, 1, 1 }, 0, std.mem.asBytes(&soa_args), sig);
            try device.waitSignal(q, sig, 5_000_000_000);
            try arena.copyOut(device, std.mem.sliceAsBytes(sk16_h4_h), out_buf);
            var diff_sc: f64 = 0.0;
            for (sk16_ref_h, sk16_h4_h) |rv, gv| {
                const d = @abs(util.common.f16BitsToF64(rv) - util.common.f16BitsToF64(gv));
                if (d > diff_sc) diff_sc = d;
            }
            if (diff_sc > 5e-3) {
                try out.print("PARITY FAIL soa_u4_c32_cid6={e}\n", .{diff_sc});
                return error.VerificationFailed;
            }
        }
        if (k.v6_gemv_a8_dsv41_soa_u4_c32_r2) |sc32r2_k| {
            try arena.zeroSlice(allocator, device, out_buf);
            try device.submitKernel(q, sc32r2_k, .{ (R + 31) / 32, 1, 1 }, .{ 256, 1, 1 }, 0, std.mem.asBytes(&soa_args), sig);
            try device.waitSignal(q, sig, 5_000_000_000);
            try arena.copyOut(device, std.mem.sliceAsBytes(sk16_h4_h), out_buf);
            var diff_r2: f64 = 0.0;
            for (sk16_ref_h, sk16_h4_h) |rv, gv| {
                const d = @abs(util.common.f16BitsToF64(rv) - util.common.f16BitsToF64(gv));
                if (d > diff_r2) diff_r2 = d;
            }
            if (diff_r2 > 5e-3) {
                try out.print("PARITY FAIL soa_u4_c32_r2_cid6={e}\n", .{diff_r2});
                return error.VerificationFailed;
            }
        }
        cold_soa_h4_ms = try timeCold5k.run(device, q, sig, io, k.v6_gemv_a8_dsv41_sk16_h4, .{ R / 16, 1, 1 }, .{ 512, 1, 1 }, &cold_soa_args);
        cold_soa_c32h4_ms = try timeCold5k.run(device, q, sig, io, k.v6_gemv_a8_dsv41_c32_h4, .{ R / 16, 1, 1 }, .{ 256, 1, 1 }, &cold_soa_args);
        if (k.v6_gemv_a8_dsv41_soa_mlp) |mlp_k| cold_soa_mlp_hi2_ms = try timeCold5k.run(device, q, sig, io, mlp_k, .{ R / 16, 1, 1 }, .{ 256, 1, 1 }, &cold_soa_args);
        if (k.v6_gemv_a8_dsv41_soa_u4_c32) |sc32_k| cold_soa_c32_hi2_ms = try timeCold5k.run(device, q, sig, io, sc32_k, .{ R / 16, 1, 1 }, .{ 256, 1, 1 }, &cold_soa_args);
        if (k.v6_gemv_a8_dsv41_soa_u4_c32_r2) |sc32r2_k| cold_soa_c32_r2_hi2_ms = try timeCold5k.run(device, q, sig, io, sc32r2_k, .{ (R + 31) / 32, 1, 1 }, .{ 256, 1, 1 }, &cold_soa_args);
        if (k.v6_gemv_a8_dsv41_soa_u4_c32_s16) |s16_k| {
            try arena.zeroSlice(allocator, device, out_buf);
            try device.submitKernel(q, s16_k, .{ R / 16, 1, 1 }, .{ 256, 1, 1 }, 0, std.mem.asBytes(&soa_args), sig);
            try device.waitSignal(q, sig, 5_000_000_000);
            try arena.copyOut(device, std.mem.sliceAsBytes(sk16_h4_h), out_buf);
            var diff_s16: f64 = 0.0;
            for (sk16_ref_h, sk16_h4_h) |rv, gv| {
                const d = @abs(util.common.f16BitsToF64(rv) - util.common.f16BitsToF64(gv));
                if (d > diff_s16) diff_s16 = d;
            }
            if (diff_s16 > 5e-3) {
                try out.print("PARITY FAIL soa_s16_cid6={e}\n", .{diff_s16});
                return error.VerificationFailed;
            }
            cold_soa_s16_ms = try timeCold5k.run(device, q, sig, io, s16_k, .{ R / 16, 1, 1 }, .{ 256, 1, 1 }, &cold_soa_args);
        }
        if (k.v6_gemv_a8_dsv41_soa_shfl) |shfl_k| {
            try arena.zeroSlice(allocator, device, out_buf);
            try device.submitKernel(q, shfl_k, .{ R / 16, 1, 1 }, .{ 256, 1, 1 }, 0, std.mem.asBytes(&soa_args), sig);
            try device.waitSignal(q, sig, 5_000_000_000);
            try arena.copyOut(device, std.mem.sliceAsBytes(sk16_h4_h), out_buf);
            var diff_shfl: f64 = 0.0;
            for (sk16_ref_h, sk16_h4_h) |rv, gv| {
                const d = @abs(util.common.f16BitsToF64(rv) - util.common.f16BitsToF64(gv));
                if (d > diff_shfl) diff_shfl = d;
            }
            if (diff_shfl > 5e-3) {
                try out.print("PARITY FAIL soa_shfl_cid6={e}\n", .{diff_shfl});
                return error.VerificationFailed;
            }
            cold_soa_shfl_ms = try timeCold5k.run(device, q, sig, io, shfl_k, .{ R / 16, 1, 1 }, .{ 256, 1, 1 }, &cold_soa_args);
        }
        if (k.v6_gemv_a8_dsv41_soa_h4) |h4_k| {
            try arena.zeroSlice(allocator, device, out_buf);
            try device.submitKernel(q, h4_k, .{ R / 16, 1, 1 }, .{ 256, 1, 1 }, 0, std.mem.asBytes(&soa_args), sig);
            try device.waitSignal(q, sig, 5_000_000_000);
            try arena.copyOut(device, std.mem.sliceAsBytes(sk16_h4_h), out_buf);
            var diff_h4: f64 = 0.0;
            for (sk16_ref_h, sk16_h4_h) |rv, gv| {
                const d = @abs(util.common.f16BitsToF64(rv) - util.common.f16BitsToF64(gv));
                if (d > diff_h4) diff_h4 = d;
            }
            if (diff_h4 > 5e-3) {
                try out.print("PARITY FAIL soa_h4_cid6={e}\n", .{diff_h4});
                return error.VerificationFailed;
            }
            cold_soa_fp16_ms = try timeCold5k.run(device, q, sig, io, h4_k, .{ R / 16, 1, 1 }, .{ 256, 1, 1 }, &cold_soa_args);
            if (k.v6_gemv_a8_dsv41_soa_coal) |sc_k| {
                try arena.zeroSlice(allocator, device, out_buf);
                try device.submitKernel(q, sc_k, .{ R / 16, 1, 1 }, .{ 256, 1, 1 }, 0, std.mem.asBytes(&soa_args), sig);
                try device.waitSignal(q, sig, 5_000_000_000);
                try arena.copyOut(device, std.mem.sliceAsBytes(sk16_h4_h), out_buf);
                var diff_sc_coal: f64 = 0.0;
                for (sk16_ref_h, sk16_h4_h) |rv, gv| {
                    const d = @abs(util.common.f16BitsToF64(rv) - util.common.f16BitsToF64(gv));
                    if (!std.math.isFinite(d)) return error.VerificationFailed;
                    diff_sc_coal = @max(diff_sc_coal, d);
                }
                if (diff_sc_coal > 5e-3) {
                    try out.print("PARITY FAIL soa_coal_cid6={e}\n", .{diff_sc_coal});
                    return error.VerificationFailed;
                }
                w6_soa_coal_ms = try timeCold5k.run(device, q, sig, io, sc_k, .{ R / 16, 1, 1 }, .{ 256, 1, 1 }, &cold_soa_args);

                // Verify tail (K=2304, n_kt=144), p3 (cid=17), and !has_f (cid=1) paths in soa_coal.
                const TailCase = struct { cid: u8, r: u32, k: u32, seed: u32 };
                const tcases = [_]TailCase{
                    .{ .cid = 6, .r = 256, .k = 2304, .seed = 0xD541_0614 },
                    .{ .cid = 17, .r = 256, .k = 5120, .seed = 0xD541_1750 },
                    .{ .cid = 1, .r = 256, .k = 5120, .seed = 0xD541_0150 },
                };
                for (tcases) |tc| {
                    var ts = try buildSynthV6(allocator, tc.r, tc.k, &.{tc.cid}, 1, true, 0, tc.seed);
                    defer ts.deinit();
                    const tb = try cold_arena.allocUpload(device, ts.blob, 256);
                    var td: [1]abi.Hix2Hi2V6Desc = undefined;
                    try hi2_blob.fillV6DescsFromBlob(ts.blob, tb.va, &td);
                    const td_d = try cold_arena.allocUpload(device, std.mem.sliceAsBytes(&td), 128);
                    const to_ref = try cold_arena.alloc(tc.r * 2, 256);
                    const to_got = try cold_arena.alloc(tc.r * 2, 256);
                    var ta_ref = soa_args;
                    ta_ref.desc_va = td_d.va;
                    ta_ref.out_va = to_ref.va;
                    var ta_got = ta_ref;
                    ta_got.out_va = to_got.va;
                    try device.submitKernel(q, k.v6_gemv_a8_dsv41_sk16, .{ tc.r / 16, 1, 1 }, .{ 512, 1, 1 }, 0, std.mem.asBytes(&ta_ref), sig);
                    try device.submitKernel(q, sc_k, .{ tc.r / 16, 1, 1 }, .{ 256, 1, 1 }, 0, std.mem.asBytes(&ta_got), sig);
                    try device.waitSignal(q, sig, 5_000_000_000);
                    const tr_h = try allocator.alloc(u16, tc.r);
                    defer allocator.free(tr_h);
                    const tg_h = try allocator.alloc(u16, tc.r);
                    defer allocator.free(tg_h);
                    try cold_arena.copyOut(device, std.mem.sliceAsBytes(tr_h), to_ref);
                    try cold_arena.copyOut(device, std.mem.sliceAsBytes(tg_h), to_got);
                    var tdiff: f64 = 0.0;
                    for (tr_h, tg_h) |rv, gv| {
                        const d = @abs(util.common.f16BitsToF64(rv) - util.common.f16BitsToF64(gv));
                        if (!std.math.isFinite(d)) return error.VerificationFailed;
                        tdiff = @max(tdiff, d);
                    }
                    if (tdiff > 5e-3) {
                        try out.print("PARITY FAIL soa_coal_cid{d}_K{d}={e}\n", .{ tc.cid, tc.k, tdiff });
                        return error.VerificationFailed;
                    }
                }
            }
            if (k.v6_gemv_qkv_soa_h4 != null or k.v6_gemv_qkv_soa_coal != null) {
                const qkv_ref_o = try arena.alloc(R * 2, 256);
                const qkv_got_q = try arena.alloc(1280 * 2, 256);
                const qkv_got_kv = try arena.alloc(576 * 2, 256);
                const qkv_got_idx = try arena.alloc(64 * 2, 256);
                var qref_a = cold_soa_args[0];
                qref_a.out_va = qkv_ref_o.va;
                try device.submitKernel(q, h4_k, .{ R / 16, 1, 1 }, .{ 256, 1, 1 }, 0, std.mem.asBytes(&qref_a), sig);
                const qkv_a = abi.Hix2V6QkvP8Args{
                    .x_i8_va = qref_a.x_i8_va,
                    .x_sc_va = qref_a.x_sc_va,
                    .wq_desc_va = cold_soa_args[0].desc_va,
                    .wkv_desc_va = cold_soa_args[1].desc_va,
                    .widx_desc_va = cold_soa_args[2].desc_va,
                    .out_q_va = qkv_got_q.va,
                    .out_kv_va = qkv_got_kv.va,
                    .out_idx_va = qkv_got_idx.va,
                    .r_q = 1280,
                    .r_kv = 576,
                    .r_idx = 32,
                    .pad0 = 0,
                };
                const got_q = try allocator.alloc(u16, 1280);
                defer allocator.free(got_q);
                const got_kv = try allocator.alloc(u16, 576);
                defer allocator.free(got_kv);
                const got_idx = try allocator.alloc(u16, 32);
                defer allocator.free(got_idx);
                if (k.v6_gemv_qkv_soa_h4) |qkv_soa_k| {
                    try device.submitKernel(q, qkv_soa_k, .{ (1280 + 15) / 16 + (576 + 15) / 16 + (32 + 15) / 16, 1, 1 }, .{ 256, 1, 1 }, 0, std.mem.asBytes(&qkv_a), sig);
                    try device.waitSignal(q, sig, 5_000_000_000);
                    try arena.copyOut(device, std.mem.sliceAsBytes(sk16_ref_h), qkv_ref_o);
                    try arena.copyOut(device, std.mem.sliceAsBytes(got_q), qkv_got_q);
                    try arena.copyOut(device, std.mem.sliceAsBytes(got_kv), qkv_got_kv);
                    try arena.copyOut(device, std.mem.sliceAsBytes(got_idx), qkv_got_idx);
                    var qkv_diff: f64 = 0.0;
                    for (got_q, 0..) |gv, qi| {
                        const d = @abs(util.common.f16BitsToF64(sk16_ref_h[qi]) - util.common.f16BitsToF64(gv));
                        if (!std.math.isFinite(d)) return error.VerificationFailed;
                        qkv_diff = @max(qkv_diff, d);
                    }
                    for (got_kv, 0..) |gv, qi| {
                        const d = @abs(util.common.f16BitsToF64(sk16_ref_h[qi]) - util.common.f16BitsToF64(gv));
                        if (!std.math.isFinite(d)) return error.VerificationFailed;
                        qkv_diff = @max(qkv_diff, d);
                    }
                    for (got_idx, 0..) |gv, qi| {
                        const d = @abs(util.common.f16BitsToF64(sk16_ref_h[qi]) - util.common.f16BitsToF64(gv));
                        if (!std.math.isFinite(d)) return error.VerificationFailed;
                        qkv_diff = @max(qkv_diff, d);
                    }
                    if (qkv_diff > 1e-4) {
                        try out.print("PARITY FAIL qkv_soa_h4={e}\n", .{qkv_diff});
                        return error.VerificationFailed;
                    }
                }
                if (k.v6_gemv_qkv_soa_coal) |qkv_coal_k| {
                    try arena.zeroSlice(allocator, device, qkv_got_q);
                    try arena.zeroSlice(allocator, device, qkv_got_kv);
                    try arena.zeroSlice(allocator, device, qkv_got_idx);
                    try device.submitKernel(q, qkv_coal_k, .{ (1280 + 15) / 16 + (576 + 15) / 16 + (32 + 15) / 16, 1, 1 }, .{ 256, 1, 1 }, 0, std.mem.asBytes(&qkv_a), sig);
                    try device.waitSignal(q, sig, 5_000_000_000);
                    try arena.copyOut(device, std.mem.sliceAsBytes(sk16_ref_h), qkv_ref_o);
                    try arena.copyOut(device, std.mem.sliceAsBytes(got_q), qkv_got_q);
                    try arena.copyOut(device, std.mem.sliceAsBytes(got_kv), qkv_got_kv);
                    try arena.copyOut(device, std.mem.sliceAsBytes(got_idx), qkv_got_idx);
                    var qkv_cdiff: f64 = 0.0;
                    for (got_q, 0..) |gv, qi| {
                        const d = @abs(util.common.f16BitsToF64(sk16_ref_h[qi]) - util.common.f16BitsToF64(gv));
                        if (!std.math.isFinite(d)) return error.VerificationFailed;
                        qkv_cdiff = @max(qkv_cdiff, d);
                    }
                    for (got_kv, 0..) |gv, qi| {
                        const d = @abs(util.common.f16BitsToF64(sk16_ref_h[qi]) - util.common.f16BitsToF64(gv));
                        if (!std.math.isFinite(d)) return error.VerificationFailed;
                        qkv_cdiff = @max(qkv_cdiff, d);
                    }
                    for (got_idx, 0..) |gv, qi| {
                        const d = @abs(util.common.f16BitsToF64(sk16_ref_h[qi]) - util.common.f16BitsToF64(gv));
                        if (!std.math.isFinite(d)) return error.VerificationFailed;
                        qkv_cdiff = @max(qkv_cdiff, d);
                    }
                    if (qkv_cdiff > 5e-3) {
                        try out.print("PARITY FAIL qkv_soa_coal={e}\n", .{qkv_cdiff});
                        return error.VerificationFailed;
                    }
                }
                // Cold QKV timing across 16 triplets (48 cold 5Kx5K blobs, grid r_q=2048 r_kv=576 r_idx=64)
                var qkv_cold_args: [COLD_N / 3]abi.Hix2V6QkvP8Args = undefined;
                for (0..COLD_N / 3) |ti| {
                    qkv_cold_args[ti] = qkv_a;
                    qkv_cold_args[ti].wq_desc_va = cold_soa_args[ti * 3 + 0].desc_va;
                    qkv_cold_args[ti].wkv_desc_va = cold_soa_args[ti * 3 + 1].desc_va;
                    qkv_cold_args[ti].widx_desc_va = cold_soa_args[ti * 3 + 2].desc_va;
                }
                const qkv_grid = .{ (1280 + 15) / 16 + (576 + 15) / 16 + (64 + 15) / 16, 1, 1 };
                if (k.v6_gemv_qkv_soa_h4) |qkv_soa_k| {
                    const t_qh = std.Io.Timestamp.now(io, .awake);
                    for (0..4) |_| {
                        for (0..COLD_N / 3) |ti| try device.submitKernelEx(q, qkv_soa_k, qkv_grid, .{ 256, 1, 1 }, 0, std.mem.asBytes(&qkv_cold_args[ti]), null, .{ .flush_doorbell = false });
                        try device.submitBarrier(q, &.{}, sig);
                        try device.waitSignal(q, sig, 10_000_000_000);
                    }
                    w6_qkv_h4_ms = @as(f64, @floatFromInt(t_qh.durationTo(std.Io.Timestamp.now(io, .awake)).nanoseconds)) / (1.0e6 * @as(f64, 4 * (COLD_N / 3)));
                }
                if (k.v6_gemv_qkv_soa_coal) |qkv_coal_k| {
                    const t_qc = std.Io.Timestamp.now(io, .awake);
                    for (0..4) |_| {
                        for (0..COLD_N / 3) |ti| try device.submitKernelEx(q, qkv_coal_k, qkv_grid, .{ 256, 1, 1 }, 0, std.mem.asBytes(&qkv_cold_args[ti]), null, .{ .flush_doorbell = false });
                        try device.submitBarrier(q, &.{}, sig);
                        try device.waitSignal(q, sig, 10_000_000_000);
                    }
                    w6_qkv_coal_ms = @as(f64, @floatFromInt(t_qc.durationTo(std.Io.Timestamp.now(io, .awake)).nanoseconds)) / (1.0e6 * @as(f64, 4 * (COLD_N / 3)));
                }
            }
        }
    }

    // Cold plain8 benchmark (16 blobs * 26.2 MB = 419 MB > SLC)
    const COLD_P8_N: usize = 16;
    var cold_p8_args: [COLD_P8_N]abi.Hix2V5GemvA8Args = undefined;
    for (0..COLD_P8_N) |ci| {
        const pb = try cold_arena.allocUpload(device, synth_p8.blob, 256);
        var pd: [1]abi.Hix2Hi2V6Desc = undefined;
        try hi2_blob.fillV6DescsFromBlob(synth_p8.blob, pb.va, &pd);
        const pd_d = try cold_arena.allocUpload(device, std.mem.sliceAsBytes(&pd), 128);
        cold_p8_args[ci] = d_args_p8;
        cold_p8_args[ci].desc_va = pd_d.va;
    }
    for (0..COLD_P8_N) |ci| {
        try device.submitKernelEx(q, k.v6_gemv_a8_dsv41_soa_u4, .{ R / 16, 1, 1 }, .{ 128, 1, 1 }, 0, std.mem.asBytes(&cold_p8_args[ci]), null, .{ .flush_doorbell = false });
    }
    try device.submitBarrier(q, &.{}, sig);
    try device.waitSignal(q, sig, 10_000_000_000);
    const t_cp8_u4 = std.Io.Timestamp.now(io, .awake);
    for (0..4) |_| {
        for (0..COLD_P8_N) |ci| {
            try device.submitKernelEx(q, k.v6_gemv_a8_dsv41_soa_u4, .{ R / 16, 1, 1 }, .{ 128, 1, 1 }, 0, std.mem.asBytes(&cold_p8_args[ci]), null, .{ .flush_doorbell = false });
        }
        try device.submitBarrier(q, &.{}, sig);
        try device.waitSignal(q, sig, 10_000_000_000);
    }
    const cold_p8_u4_ms = @as(f64, @floatFromInt(t_cp8_u4.durationTo(std.Io.Timestamp.now(io, .awake)).nanoseconds)) / (1.0e6 * @as(f64, 4 * COLD_P8_N));
    const t_cp8_h4 = std.Io.Timestamp.now(io, .awake);
    for (0..4) |_| {
        for (0..COLD_P8_N) |ci| {
            try device.submitKernelEx(q, k.v6_gemv_a8_dsv41_sk16_h4, .{ R / 16, 1, 1 }, .{ 512, 1, 1 }, 0, std.mem.asBytes(&cold_p8_args[ci]), null, .{ .flush_doorbell = false });
        }
        try device.submitBarrier(q, &.{}, sig);
        try device.waitSignal(q, sig, 10_000_000_000);
    }
    const cold_p8_h4_ms = @as(f64, @floatFromInt(t_cp8_h4.durationTo(std.Io.Timestamp.now(io, .awake)).nanoseconds)) / (1.0e6 * @as(f64, 4 * COLD_P8_N));
    var cold_p8_mlp_ms: f64 = 0.0;
    if (k.v6_gemv_a8_dsv41_soa_mlp) |mlp_k| {
        const t_cp8_mlp = std.Io.Timestamp.now(io, .awake);
        for (0..4) |_| {
            for (0..COLD_P8_N) |ci| {
                try device.submitKernelEx(q, mlp_k, .{ R / 16, 1, 1 }, .{ 256, 1, 1 }, 0, std.mem.asBytes(&cold_p8_args[ci]), null, .{ .flush_doorbell = false });
            }
            try device.submitBarrier(q, &.{}, sig);
            try device.waitSignal(q, sig, 10_000_000_000);
        }
        cold_p8_mlp_ms = @as(f64, @floatFromInt(t_cp8_mlp.durationTo(std.Io.Timestamp.now(io, .awake)).nanoseconds)) / (1.0e6 * @as(f64, 4 * COLD_P8_N));
    }
    var cold_p8_r4_ms: f64 = 0.0;
    if (k.v6_gemv_a8_dsv41_p8_r4) |r4_k| {
        var r4_ref_a = cold_p8_args[0];
        r4_ref_a.out_va = out_buf.va;
        try arena.zeroSlice(allocator, device, out_buf);
        try device.submitKernel(q, k.v6_gemv_a8_dsv41_soa_u4, .{ R / 16, 1, 1 }, .{ 128, 1, 1 }, 0, std.mem.asBytes(&r4_ref_a), sig);
        try device.waitSignal(q, sig, 5_000_000_000);
        try arena.copyOut(device, std.mem.sliceAsBytes(sk16_ref_h), out_buf);
        try arena.zeroSlice(allocator, device, out_buf);
        try device.submitKernel(q, r4_k, .{ R / 4, 1, 1 }, .{ 128, 1, 1 }, 0, std.mem.asBytes(&r4_ref_a), sig);
        try device.waitSignal(q, sig, 5_000_000_000);
        try arena.copyOut(device, std.mem.sliceAsBytes(sk16_h4_h), out_buf);
        var diff_r4: f64 = 0.0;
        for (sk16_ref_h, sk16_h4_h) |rv, gv| {
            const d = @abs(util.common.f16BitsToF64(rv) - util.common.f16BitsToF64(gv));
            if (d > diff_r4) diff_r4 = d;
        }
        if (diff_r4 > 5e-3) {
            try out.print("PARITY FAIL p8_r4={e}\n", .{diff_r4});
            return error.VerificationFailed;
        }
        const t_cp8_r4 = std.Io.Timestamp.now(io, .awake);
        for (0..4) |_| {
            for (0..COLD_P8_N) |ci| {
                try device.submitKernelEx(q, r4_k, .{ R / 4, 1, 1 }, .{ 128, 1, 1 }, 0, std.mem.asBytes(&cold_p8_args[ci]), null, .{ .flush_doorbell = false });
            }
            try device.submitBarrier(q, &.{}, sig);
            try device.waitSignal(q, sig, 10_000_000_000);
        }
        cold_p8_r4_ms = @as(f64, @floatFromInt(t_cp8_r4.durationTo(std.Io.Timestamp.now(io, .awake)).nanoseconds)) / (1.0e6 * @as(f64, 4 * COLD_P8_N));
        if (k.v6_gemv_qkv_p8_r4) |qkv_k| {
            const qkv_ref_o = try arena.alloc(R * 2, 256);
            const qkv_got_q = try arena.alloc(1536 * 2, 256);
            const qkv_got_kv = try arena.alloc(576 * 2, 256);
            const qkv_got_idx = try arena.alloc(32 * 2, 256);
            var qref_a = cold_p8_args[0];
            qref_a.out_va = qkv_ref_o.va;
            try device.submitKernel(q, r4_k, .{ R / 4, 1, 1 }, .{ 128, 1, 1 }, 0, std.mem.asBytes(&qref_a), sig);
            try device.submitKernel(q, qkv_k, .{ (1536 + 576 + 32) / 4, 1, 1 }, .{ 128, 1, 1 }, 0, std.mem.asBytes(&abi.Hix2V6QkvP8Args{
                .x_i8_va = qref_a.x_i8_va,
                .x_sc_va = qref_a.x_sc_va,
                .wq_desc_va = cold_p8_args[0].desc_va,
                .wkv_desc_va = cold_p8_args[1].desc_va,
                .widx_desc_va = cold_p8_args[2].desc_va,
                .out_q_va = qkv_got_q.va,
                .out_kv_va = qkv_got_kv.va,
                .out_idx_va = qkv_got_idx.va,
                .r_q = 1536,
                .r_kv = 576,
                .r_idx = 32,
                .pad0 = 0,
            }), sig);
            try device.waitSignal(q, sig, 5_000_000_000);
            try arena.copyOut(device, std.mem.sliceAsBytes(sk16_ref_h), qkv_ref_o);
            const got_q = try allocator.alloc(u16, 1536);
            defer allocator.free(got_q);
            const got_kv = try allocator.alloc(u16, 576);
            defer allocator.free(got_kv);
            const got_idx = try allocator.alloc(u16, 32);
            defer allocator.free(got_idx);
            try arena.copyOut(device, std.mem.sliceAsBytes(got_q), qkv_got_q);
            try arena.copyOut(device, std.mem.sliceAsBytes(got_kv), qkv_got_kv);
            try arena.copyOut(device, std.mem.sliceAsBytes(got_idx), qkv_got_idx);
            var qkv_diff: f64 = 0.0;
            for (got_q, 0..) |gv, qi| qkv_diff = @max(qkv_diff, @abs(util.common.f16BitsToF64(sk16_ref_h[qi]) - util.common.f16BitsToF64(gv)));
            for (got_kv, 0..) |gv, qi| qkv_diff = @max(qkv_diff, @abs(util.common.f16BitsToF64(sk16_ref_h[qi]) - util.common.f16BitsToF64(gv)));
            for (got_idx, 0..) |gv, qi| qkv_diff = @max(qkv_diff, @abs(util.common.f16BitsToF64(sk16_ref_h[qi]) - util.common.f16BitsToF64(gv)));
            if (qkv_diff > 1e-4) {
                try out.print("PARITY FAIL qkv_p8_r4={e}\n", .{qkv_diff});
                return error.VerificationFailed;
            }
        }
    }

    const COLD_FP4_N: usize = 24;
    var cold_fp4_args: [COLD_FP4_N]abi.Hix2Mxfp4GemmArgs = undefined;
    for (0..COLD_FP4_N) |ci| {
        const cq = try cold_arena.alloc(K * K / 2, 256);
        const csc = try cold_arena.alloc(K * (K / 32), 256);
        cold_fp4_args[ci] = mx4_args;
        cold_fp4_args[ci].b_q_va = cq.va;
        cold_fp4_args[ci].b_scale_va = csc.va;
    }
    for (0..COLD_FP4_N) |ci| {
        try device.submitKernelEx(q, mxfp4_gemv_k, .{ (K + 1) / 2, 1, 1 }, .{ 64, 1, 1 }, 0, std.mem.asBytes(&cold_fp4_args[ci]), null, .{ .flush_doorbell = false });
    }
    try device.submitBarrier(q, &.{}, sig);
    try device.waitSignal(q, sig, 10_000_000_000);
    const t_cfp4 = std.Io.Timestamp.now(io, .awake);
    for (0..4) |_| {
        for (0..COLD_FP4_N) |ci| {
            try device.submitKernelEx(q, mxfp4_gemv_k, .{ (K + 1) / 2, 1, 1 }, .{ 64, 1, 1 }, 0, std.mem.asBytes(&cold_fp4_args[ci]), null, .{ .flush_doorbell = false });
        }
        try device.submitBarrier(q, &.{}, sig);
        try device.waitSignal(q, sig, 10_000_000_000);
    }
    const cold_fp4_ms = @as(f64, @floatFromInt(t_cfp4.durationTo(std.Io.Timestamp.now(io, .awake)).nanoseconds)) / (1.0e6 * @as(f64, 4 * COLD_FP4_N));

    // Cold-DRAM 64-expert MoE (m=6 decode + m=4096 prefill + w2 + skewed)
    const COLD_MOE_E: usize = 64;
    const cold_moe_descs_h = try allocator.alloc(abi.Hix2Hi2V6Desc, COLD_MOE_E);
    defer allocator.free(cold_moe_descs_h);
    for (0..COLD_MOE_E) |ei| {
        const eb = try cold_arena.allocUpload(device, mb_synth.blob, 256);
        var ed: [1]abi.Hix2Hi2V6Desc = undefined;
        try hi2_blob.fillV6DescsFromBlob(mb_synth.blob, eb.va, &ed);
        cold_moe_descs_h[ei] = ed[0];
    }
    const cold_moe_descs_d = try cold_arena.allocUpload(device, std.mem.sliceAsBytes(cold_moe_descs_h), 256);

    // Cold m=6 MoE decode sweep rotating across all 64 cold experts (40 * 6 experts)
    var cold_moe6_args: [10]abi.Hix2V5GemvA8Args = undefined;
    for (0..10) |bi| {
        var rids: [6]i32 = undefined;
        for (0..6) |si| rids[si] = @intCast((bi * 6 + si) % COLD_MOE_E);
        const rd_d = try cold_arena.allocUpload(device, std.mem.sliceAsBytes(&rids), 64);
        cold_moe6_args[bi] = m1_moe_args;
        cold_moe6_args[bi].desc_va = cold_moe_descs_d.va;
        cold_moe6_args[bi].expert_mod = COLD_MOE_E;
        cold_moe6_args[bi].router_ids_va = rd_d.va;
    }
    const timeColdMoe6 = struct {
        fn run(dev: hal.DeviceHAL, qh: hal.QueueHandle, sh: *hal.Signal, io_h: std.Io, kd: hal.KernelDesc, blk: [3]u32, r_dim: u32, args_arr: *const [10]abi.Hix2V5GemvA8Args) !f64 {
            for (0..10) |bi| try dev.submitKernelEx(qh, kd, .{ (r_dim + 15) / 16, 6, 1 }, blk, 0, std.mem.asBytes(&args_arr[bi]), null, .{ .flush_doorbell = false });
            try dev.submitBarrier(qh, &.{}, sh);
            try dev.waitSignal(qh, sh, 10_000_000_000);
            const t_cm6 = std.Io.Timestamp.now(io_h, .awake);
            for (0..4) |_| {
                for (0..10) |bi| try dev.submitKernelEx(qh, kd, .{ (r_dim + 15) / 16, 6, 1 }, blk, 0, std.mem.asBytes(&args_arr[bi]), null, .{ .flush_doorbell = false });
                try dev.submitBarrier(qh, &.{}, sh);
                try dev.waitSignal(qh, sh, 10_000_000_000);
            }
            return @as(f64, @floatFromInt(t_cm6.durationTo(std.Io.Timestamp.now(io_h, .awake)).nanoseconds)) / (1.0e6 * 40.0);
        }
    };
    const cold_m6_sk16_ms = try timeColdMoe6.run(device, q, sig, io, k.v6_gemv_a8_dsv41_sk16, .{ 512, 1, 1 }, mb_r, &cold_moe6_args);
    const cold_m6_sk16h4_ms = try timeColdMoe6.run(device, q, sig, io, k.v6_gemv_a8_dsv41_sk16_h4, .{ 512, 1, 1 }, mb_r, &cold_moe6_args);
    const cold_m6_c32h4_ms = try timeColdMoe6.run(device, q, sig, io, k.v6_gemv_a8_dsv41_c32_h4, .{ 256, 1, 1 }, mb_r, &cold_moe6_args);
    const cold_m6_soa_mlp_ms = if (k.v6_gemv_a8_dsv41_soa_mlp) |mlp_k|
        try timeColdMoe6.run(device, q, sig, io, mlp_k, .{ 256, 1, 1 }, mb_r, &cold_moe6_args)
    else
        0.0;
    const cold_m6_soa_c32_ms = if (k.v6_gemv_a8_dsv41_soa_u4_c32) |sc32_k|
        try timeColdMoe6.run(device, q, sig, io, sc32_k, .{ 256, 1, 1 }, mb_r, &cold_moe6_args)
    else
        0.0;
    const cold_m6_soa_c32r2_ms = if (k.v6_gemv_a8_dsv41_soa_u4_c32_r2) |sc32r2_k| blk_r2: {
        for (0..10) |bi| try device.submitKernelEx(q, sc32r2_k, .{ (mb_r + 31) / 32, 6, 1 }, .{ 256, 1, 1 }, 0, std.mem.asBytes(&cold_moe6_args[bi]), null, .{ .flush_doorbell = false });
        try device.submitBarrier(q, &.{}, sig);
        try device.waitSignal(q, sig, 10_000_000_000);
        const t_cm6r2 = std.Io.Timestamp.now(io, .awake);
        for (0..4) |_| {
            for (0..10) |bi| try device.submitKernelEx(q, sc32r2_k, .{ (mb_r + 31) / 32, 6, 1 }, .{ 256, 1, 1 }, 0, std.mem.asBytes(&cold_moe6_args[bi]), null, .{ .flush_doorbell = false });
            try device.submitBarrier(q, &.{}, sig);
            try device.waitSignal(q, sig, 10_000_000_000);
        }
        break :blk_r2 @as(f64, @floatFromInt(t_cm6r2.durationTo(std.Io.Timestamp.now(io, .awake)).nanoseconds)) / (1.0e6 * 40.0);
    } else 0.0;

    // Non-zero activations for real MoE parity checks (bm64 vs bk128 vs bk128_z)
    {
        const m4k_xi8_h = try allocator.alloc(i8, 4096 * K);
        defer allocator.free(m4k_xi8_h);
        for (m4k_xi8_h, 0..) |*v, idx| v.* = @intCast(@as(i32, @intCast((idx * 13 + 7) % 127)) - 63);
        try arena.copyIn(device, m4k_x_i8, std.mem.sliceAsBytes(m4k_xi8_h));
        const sc_vals = try allocator.alloc(f32, 4096);
        defer allocator.free(sc_vals);
        @memset(sc_vals, 0.05);
        try arena.copyIn(device, m4k_x_sc, std.mem.sliceAsBytes(sc_vals));
    }

    var m4k_cold_args = m4k_args;
    m4k_cold_args.desc_va = cold_moe_descs_d.va;
    m4k_cold_args.expert_mod = COLD_MOE_E;
    try device.submitKernel(q, k.v6_moe_nax_bucketed_bm64, .{ (mb_r + 63) / 64, mb_ne, 1 }, .{ 128, 1, 1 }, 0, std.mem.asBytes(&m4k_cold_args), sig);
    try device.waitSignal(q, sig, 10_000_000_000);
    const t_m4k_cold = std.Io.Timestamp.now(io, .awake);
    for (0..3) |_| {
        try device.submitKernelEx(q, k.v6_moe_nax_bucketed_bm64, .{ (mb_r + 63) / 64, mb_ne, 1 }, .{ 128, 1, 1 }, 0, std.mem.asBytes(&m4k_cold_args), null, .{ .flush_doorbell = false });
        try device.submitBarrier(q, &.{}, sig);
        try device.waitSignal(q, sig, 10_000_000_000);
    }
    const m4k_cold_moe_ms = @as(f64, @floatFromInt(t_m4k_cold.durationTo(std.Io.Timestamp.now(io, .awake)).nanoseconds)) / (1.0e6 * 3.0);

    const ref_m4k = try allocator.alloc(u16, m4k_pairs * mb_r);
    defer allocator.free(ref_m4k);
    const got_m4k = try allocator.alloc(u16, m4k_pairs * mb_r);
    defer allocator.free(got_m4k);
    try arena.copyOut(device, std.mem.sliceAsBytes(ref_m4k), m4k_out);

    var m4k_bk128_ms: f64 = 0.0;
    var m4k_bk128z1_ms: f64 = 0.0;
    var m4k_bk128z4_ms: f64 = 0.0;
    const out_bk = try cold_arena.alloc(m4k_pairs * mb_r * 2, 256);
    if (k.v6_moe_nax_bucketed_bm64_bk128) |bk128_k| {
        var bka = m4k_cold_args;
        bka.out_va = out_bk.va;
        try device.submitKernel(q, bk128_k, .{ (mb_r + 63) / 64, mb_ne, 1 }, .{ 256, 1, 1 }, 0, std.mem.asBytes(&bka), sig);
        try device.waitSignal(q, sig, 10_000_000_000);
        try cold_arena.copyOut(device, std.mem.sliceAsBytes(got_m4k), out_bk);
        var bk_diff: f64 = 0.0;
        for (ref_m4k, got_m4k) |rv, gv| {
            const d = @abs(util.common.f16BitsToF64(rv) - util.common.f16BitsToF64(gv));
            if (d > bk_diff) bk_diff = d;
        }
        if (bk_diff > 5e-3) {
            try out.print("PARITY FAIL bk128={e}\n", .{bk_diff});
            return error.VerificationFailed;
        }
        const t_bk = std.Io.Timestamp.now(io, .awake);
        for (0..3) |_| {
            try device.submitKernelEx(q, bk128_k, .{ (mb_r + 63) / 64, mb_ne, 1 }, .{ 256, 1, 1 }, 0, std.mem.asBytes(&bka), null, .{ .flush_doorbell = false });
            try device.submitBarrier(q, &.{}, sig);
            try device.waitSignal(q, sig, 10_000_000_000);
        }
        m4k_bk128_ms = @as(f64, @floatFromInt(t_bk.durationTo(std.Io.Timestamp.now(io, .awake)).nanoseconds)) / (1.0e6 * 3.0);
    }
    if (k.v6_moe_nax_bucketed_bm64_bk128_z) |bkz_k| {
        for ([_]u32{ 1, 4 }) |gz| {
            var bza = m4k_cold_args;
            bza.out_va = out_bk.va;
            bza._pad0 = gz;
            try cold_arena.zeroSlice(allocator, device, out_bk);
            try device.submitKernel(q, bkz_k, .{ (mb_r + 63) / 64, mb_ne, gz }, .{ 256, 1, 1 }, 0, std.mem.asBytes(&bza), sig);
            try device.waitSignal(q, sig, 10_000_000_000);
            try cold_arena.copyOut(device, std.mem.sliceAsBytes(got_m4k), out_bk);
            var bkz_diff: f64 = 0.0;
            for (ref_m4k, got_m4k) |rv, gv| {
                const d = @abs(util.common.f16BitsToF64(rv) - util.common.f16BitsToF64(gv));
                if (d > bkz_diff) bkz_diff = d;
            }
            if (bkz_diff > 5e-3) {
                try out.print("PARITY FAIL bk128_z{d}={e}\n", .{ gz, bkz_diff });
                return error.VerificationFailed;
            }
            const t_bz = std.Io.Timestamp.now(io, .awake);
            for (0..3) |_| {
                try device.submitKernelEx(q, bkz_k, .{ (mb_r + 63) / 64, mb_ne, gz }, .{ 256, 1, 1 }, 0, std.mem.asBytes(&bza), null, .{ .flush_doorbell = false });
                try device.submitBarrier(q, &.{}, sig);
                try device.waitSignal(q, sig, 10_000_000_000);
            }
            const ms = @as(f64, @floatFromInt(t_bz.durationTo(std.Io.Timestamp.now(io, .awake)).nanoseconds)) / (1.0e6 * 3.0);
            if (gz == 1) m4k_bk128z1_ms = ms else m4k_bk128z4_ms = ms;
        }
    }

    // Skewed routing MoE + w2 (5120x2304) benchmark
    var skew_bm64_ms: f64 = 0.0;
    var skew_bk128_ms: f64 = 0.0;
    var skew_bkz4_ms: f64 = 0.0;
    var w2_bm64_ms: f64 = 0.0;
    var w2_bkz4_ms: f64 = 0.0;
    {
        const sk_eids_h = try allocator.alloc(i32, m4k_pairs);
        defer allocator.free(sk_eids_h);
        for (sk_eids_h, 0..) |*e, idx| {
            if ((idx % 10) < 6) e.* = @intCast(idx % 24) else e.* = @intCast(24 + ((idx * 13) % (mb_ne - 24)));
        }
        const sk_eids_d = try cold_arena.allocUpload(device, std.mem.sliceAsBytes(sk_eids_h), 128);
        const sk_ae = try cold_arena.alloc(mb_ne * 4, 128);
        const sk_ao = try cold_arena.alloc(mb_ne * 8, 128);
        const sk_sp = try cold_arena.alloc(m4k_pairs * 4, 128);
        try device.submitKernel(q, k.moe_bucket, .{ 1, 1, 1 }, .{ 256, 1, 1 }, 0, std.mem.asBytes(&abi.Hix2Ds41MoeBucketArgs{
            .eids_va = sk_eids_d.va,
            .active_eids_va = sk_ae.va,
            .active_offs_va = sk_ao.va,
            .sorted_pairs_va = sk_sp.va,
            .pairs = m4k_pairs,
            .n_experts = mb_ne,
        }), sig);
        try device.waitSignal(q, sig, 5_000_000_000);
        var ska = m4k_cold_args;
        ska.active_eids_va = sk_ae.va;
        ska.active_offs_va = sk_ao.va;
        ska.sorted_pairs_va = sk_sp.va;
        ska.out_va = out_bk.va;
        const t_sb64 = std.Io.Timestamp.now(io, .awake);
        for (0..3) |_| {
            try device.submitKernelEx(q, k.v6_moe_nax_bucketed_bm64, .{ (mb_r + 63) / 64, mb_ne, 1 }, .{ 128, 1, 1 }, 0, std.mem.asBytes(&ska), null, .{ .flush_doorbell = false });
            try device.submitBarrier(q, &.{}, sig);
            try device.waitSignal(q, sig, 10_000_000_000);
        }
        skew_bm64_ms = @as(f64, @floatFromInt(t_sb64.durationTo(std.Io.Timestamp.now(io, .awake)).nanoseconds)) / (1.0e6 * 3.0);
        if (k.v6_moe_nax_bucketed_bm64_bk128) |bk128_k| {
            const t_sbk = std.Io.Timestamp.now(io, .awake);
            for (0..3) |_| {
                try device.submitKernelEx(q, bk128_k, .{ (mb_r + 63) / 64, mb_ne, 1 }, .{ 256, 1, 1 }, 0, std.mem.asBytes(&ska), null, .{ .flush_doorbell = false });
                try device.submitBarrier(q, &.{}, sig);
                try device.waitSignal(q, sig, 10_000_000_000);
            }
            skew_bk128_ms = @as(f64, @floatFromInt(t_sbk.durationTo(std.Io.Timestamp.now(io, .awake)).nanoseconds)) / (1.0e6 * 3.0);
        }
        if (k.v6_moe_nax_bucketed_bm64_bk128_z) |bkz_k| {
            var skz = ska;
            skz._pad0 = 4;
            const t_sbz = std.Io.Timestamp.now(io, .awake);
            for (0..3) |_| {
                try device.submitKernelEx(q, bkz_k, .{ (mb_r + 63) / 64, mb_ne, 4 }, .{ 256, 1, 1 }, 0, std.mem.asBytes(&skz), null, .{ .flush_doorbell = false });
                try device.submitBarrier(q, &.{}, sig);
                try device.waitSignal(q, sig, 10_000_000_000);
            }
            skew_bkz4_ms = @as(f64, @floatFromInt(t_sbz.durationTo(std.Io.Timestamp.now(io, .awake)).nanoseconds)) / (1.0e6 * 3.0);
        }

        // w2 (5120 x 2304) with skewed routing
        var w2_synth = try buildSynthV6(allocator, K, mb_r, &.{ 1, 2, 5, 6, 17, 23, 33, 38 }, 1, true, 0, 0xCAFE_5122);
        defer w2_synth.deinit();
        const w2_descs_h = try allocator.alloc(abi.Hix2Hi2V6Desc, COLD_MOE_E);
        defer allocator.free(w2_descs_h);
        for (0..COLD_MOE_E) |ei| {
            const eb = try cold_arena.allocUpload(device, w2_synth.blob, 256);
            var ed: [1]abi.Hix2Hi2V6Desc = undefined;
            try hi2_blob.fillV6DescsFromBlob(w2_synth.blob, eb.va, &ed);
            w2_descs_h[ei] = ed[0];
        }
        const w2_descs_d = try cold_arena.allocUpload(device, std.mem.sliceAsBytes(w2_descs_h), 256);
        const w2_x_i8 = try cold_arena.alloc(@as(usize, m4k_pairs) * mb_r, 256);
        const w2_x_sc = try cold_arena.alloc(@as(usize, m4k_pairs) * 4, 256);
        try cold_arena.zeroSlice(allocator, device, w2_x_sc);
        const w2_out = try cold_arena.alloc(@as(usize, m4k_pairs) * K * 2, 256);
        var w2a = abi.Hix2V6BucketGemvArgs{
            .x_i8_va = w2_x_i8.va,
            .x_sc_va = w2_x_sc.va,
            .desc_va = w2_descs_d.va,
            .active_eids_va = sk_ae.va,
            .active_offs_va = sk_ao.va,
            .sorted_pairs_va = sk_sp.va,
            .out_va = w2_out.va,
            .max_active_u = mb_ne,
            .out_stride = K,
            .expert_mod = COLD_MOE_E,
            .x_src_div = 1,
            .out_f32 = 0,
            ._pad0 = 4,
        };
        try device.submitKernel(q, k.v6_moe_nax_bucketed_bm64, .{ (K + 63) / 64, mb_ne, 1 }, .{ 128, 1, 1 }, 0, std.mem.asBytes(&w2a), sig);
        try device.waitSignal(q, sig, 10_000_000_000);
        const t_w2b = std.Io.Timestamp.now(io, .awake);
        for (0..3) |_| {
            try device.submitKernelEx(q, k.v6_moe_nax_bucketed_bm64, .{ (K + 63) / 64, mb_ne, 1 }, .{ 128, 1, 1 }, 0, std.mem.asBytes(&w2a), null, .{ .flush_doorbell = false });
            try device.submitBarrier(q, &.{}, sig);
            try device.waitSignal(q, sig, 10_000_000_000);
        }
        w2_bm64_ms = @as(f64, @floatFromInt(t_w2b.durationTo(std.Io.Timestamp.now(io, .awake)).nanoseconds)) / (1.0e6 * 3.0);
        if (k.v6_moe_nax_bucketed_bm64_bk128_z) |bkz_k| {
            const t_w2z = std.Io.Timestamp.now(io, .awake);
            for (0..3) |_| {
                try device.submitKernelEx(q, bkz_k, .{ (K + 63) / 64, mb_ne, 4 }, .{ 256, 1, 1 }, 0, std.mem.asBytes(&w2a), null, .{ .flush_doorbell = false });
                try device.submitBarrier(q, &.{}, sig);
                try device.waitSignal(q, sig, 10_000_000_000);
            }
            w2_bkz4_ms = @as(f64, @floatFromInt(t_w2z.durationTo(std.Io.Timestamp.now(io, .awake)).nanoseconds)) / (1.0e6 * 3.0);
        }
    }

    // Fused w1+w3+swiglu vs separate w1+w3+clamped_swiglu parity + uniform/skewed/hot4 timing
    var w13_sep_unif_ms: f64 = 0.0;
    var w13_fus_unif_ms: f64 = 0.0;
    var w13_sep_hot4_ms: f64 = 0.0;
    var w13_fus_hot4_ms: f64 = 0.0;
    var moe_bkt_4k_ms: f64 = 0.0;
    var moe_swiglu_4k_ms: f64 = 0.0;
    if (k.v6_moe_w13_swiglu_bm64_bk128 != null and k.v6_moe_nax_bucketed_bm64_bk128 != null) {
        const bk128_k = k.v6_moe_nax_bucketed_bm64_bk128.?;
        const w13_k = k.v6_moe_w13_swiglu_bm64_bk128.?;
        // Build rotated w3 descs from cold_moe_descs_h (zero extra VRAM)
        const cold_w3_descs_h = try allocator.alloc(abi.Hix2Hi2V6Desc, COLD_MOE_E);
        defer allocator.free(cold_w3_descs_h);
        for (0..COLD_MOE_E) |ei| cold_w3_descs_h[ei] = cold_moe_descs_h[(ei + 1) % COLD_MOE_E];
        const cold_w3_descs_d = try cold_arena.allocUpload(device, std.mem.sliceAsBytes(cold_w3_descs_h), 256);

        var a_w1 = m4k_cold_args;
        a_w1.out_va = m4k_out.va;
        var a_w3 = m4k_cold_args;
        a_w3.desc_va = cold_w3_descs_d.va;
        a_w3.out_va = out_bk.va;
        const sw_args = abi.Hix2Ds41ClampedSwigluArgs{
            .gate_va = m4k_out.va,
            .up_va = out_bk.va,
            .out_va = m4k_out.va,
            .n_rows = m4k_pairs,
            .inter_dim = mb_r,
            .in_stride = mb_r,
            .out_stride = mb_r,
            .limit = 7.0,
            .pad0 = 0,
        };
        const w13_args = abi.Hix2V6MoeW13Args{
            .x_i8_va = m4k_cold_args.x_i8_va,
            .x_sc_va = m4k_cold_args.x_sc_va,
            .w1_desc_va = cold_moe_descs_d.va,
            .w3_desc_va = cold_w3_descs_d.va,
            .active_eids_va = m4k_cold_args.active_eids_va,
            .active_offs_va = m4k_cold_args.active_offs_va,
            .sorted_pairs_va = m4k_cold_args.sorted_pairs_va,
            .out_va = out_bk.va,
            .max_active_u = mb_ne,
            .out_stride = mb_r,
            .expert_mod = COLD_MOE_E,
            .x_src_div = 6,
            .out_f32 = 0,
            .grid_z = 1,
            .swiglu_limit = 7.0,
            ._pad0 = 0,
        };
        // Parity: m4k_out (sep) vs out_bk (fused)
        try device.submitKernelEx(q, bk128_k, .{ (mb_r + 63) / 64, mb_ne, 1 }, .{ 256, 1, 1 }, 0, std.mem.asBytes(&a_w1), null, .{ .flush_doorbell = false });
        try device.submitKernelEx(q, bk128_k, .{ (mb_r + 63) / 64, mb_ne, 1 }, .{ 256, 1, 1 }, 0, std.mem.asBytes(&a_w3), null, .{ .flush_doorbell = false });
        try device.submitKernelEx(q, k.clamped_swiglu, .{ (m4k_pairs * mb_r + 255) / 256, 1, 1 }, .{ 256, 1, 1 }, 0, std.mem.asBytes(&sw_args), null, .{ .flush_doorbell = false });
        try device.submitKernelEx(q, w13_k, .{ (mb_r + 63) / 64, mb_ne, 1 }, .{ 256, 1, 1 }, 0, std.mem.asBytes(&w13_args), null, .{ .flush_doorbell = false });
        try device.submitBarrier(q, &.{}, sig);
        try device.waitSignal(q, sig, 10_000_000_000);
        try arena.copyOut(device, std.mem.sliceAsBytes(ref_m4k), m4k_out);
        try cold_arena.copyOut(device, std.mem.sliceAsBytes(got_m4k), out_bk);
        var w13_diff: f64 = 0.0;
        var w13_err2: f64 = 0.0;
        var w13_ref2: f64 = 0.0;
        for (ref_m4k, got_m4k) |rv, gv| {
            const rf = util.common.f16BitsToF64(rv);
            const gf = util.common.f16BitsToF64(gv);
            const d = @abs(rf - gf);
            if (d > w13_diff) w13_diff = d;
            w13_err2 += d * d;
            w13_ref2 += rf * rf;
        }
        const w13_rel = @sqrt(w13_err2 / @max(w13_ref2, 1.0e-12));
        if (w13_rel > 1.0e-3 or w13_diff > 6.5e-2) {
            try out.print("PARITY FAIL w13_swiglu rel={e} max={e}\n", .{ w13_rel, w13_diff });
            return error.VerificationFailed;
        }

        const t_w13s = std.Io.Timestamp.now(io, .awake);
        for (0..3) |_| {
            try device.submitKernelEx(q, bk128_k, .{ (mb_r + 63) / 64, mb_ne, 1 }, .{ 256, 1, 1 }, 0, std.mem.asBytes(&a_w1), null, .{ .flush_doorbell = false });
            try device.submitKernelEx(q, bk128_k, .{ (mb_r + 63) / 64, mb_ne, 1 }, .{ 256, 1, 1 }, 0, std.mem.asBytes(&a_w3), null, .{ .flush_doorbell = false });
            try device.submitKernelEx(q, k.clamped_swiglu, .{ (m4k_pairs * mb_r + 255) / 256, 1, 1 }, .{ 256, 1, 1 }, 0, std.mem.asBytes(&sw_args), null, .{ .flush_doorbell = false });
            try device.submitBarrier(q, &.{}, sig);
            try device.waitSignal(q, sig, 10_000_000_000);
        }
        w13_sep_unif_ms = @as(f64, @floatFromInt(t_w13s.durationTo(std.Io.Timestamp.now(io, .awake)).nanoseconds)) / (1.0e6 * 3.0);

        const t_w13f = std.Io.Timestamp.now(io, .awake);
        for (0..3) |_| {
            try device.submitKernelEx(q, w13_k, .{ (mb_r + 63) / 64, mb_ne, 1 }, .{ 256, 1, 1 }, 0, std.mem.asBytes(&w13_args), null, .{ .flush_doorbell = false });
            try device.submitBarrier(q, &.{}, sig);
            try device.waitSignal(q, sig, 10_000_000_000);
        }
        w13_fus_unif_ms = @as(f64, @floatFromInt(t_w13f.durationTo(std.Io.Timestamp.now(io, .awake)).nanoseconds)) / (1.0e6 * 3.0);

        const t_sw = std.Io.Timestamp.now(io, .awake);
        for (0..3) |_| {
            try device.submitKernelEx(q, k.clamped_swiglu, .{ (m4k_pairs * mb_r + 255) / 256, 1, 1 }, .{ 256, 1, 1 }, 0, std.mem.asBytes(&sw_args), null, .{ .flush_doorbell = false });
            try device.submitBarrier(q, &.{}, sig);
            try device.waitSignal(q, sig, 10_000_000_000);
        }
        moe_swiglu_4k_ms = @as(f64, @floatFromInt(t_sw.durationTo(std.Io.Timestamp.now(io, .awake)).nanoseconds)) / (1.0e6 * 3.0);

        // Hot-4 routing skew (50% on 4 experts = ~3072 pairs/expert): compare bk128 z=1 sep vs w13 z=8
        const h4_eids_h = try allocator.alloc(i32, m4k_pairs);
        defer allocator.free(h4_eids_h);
        for (h4_eids_h, 0..) |*e, idx| {
            if ((idx & 1) == 0) e.* = @intCast(idx % 4) else e.* = @intCast(4 + ((idx * 17) % (mb_ne - 4)));
        }
        const h4_eids_d = try cold_arena.allocUpload(device, std.mem.sliceAsBytes(h4_eids_h), 128);
        const h4_bkt_a = abi.Hix2Ds41MoeBucketArgs{
            .eids_va = h4_eids_d.va,
            .active_eids_va = mb_ae.va,
            .active_offs_va = mb_ao.va,
            .sorted_pairs_va = m4k_sp.va,
            .pairs = m4k_pairs,
            .n_experts = mb_ne,
        };
        const t_bkt = std.Io.Timestamp.now(io, .awake);
        for (0..3) |_| {
            try device.submitKernelEx(q, k.moe_bucket, .{ 1, 1, 1 }, .{ 256, 1, 1 }, 0, std.mem.asBytes(&h4_bkt_a), null, .{ .flush_doorbell = false });
            try device.submitBarrier(q, &.{}, sig);
            try device.waitSignal(q, sig, 10_000_000_000);
        }
        moe_bkt_4k_ms = @as(f64, @floatFromInt(t_bkt.durationTo(std.Io.Timestamp.now(io, .awake)).nanoseconds)) / (1.0e6 * 3.0);

        const t_h4s = std.Io.Timestamp.now(io, .awake);
        for (0..3) |_| {
            try device.submitKernelEx(q, bk128_k, .{ (mb_r + 63) / 64, mb_ne, 1 }, .{ 256, 1, 1 }, 0, std.mem.asBytes(&a_w1), null, .{ .flush_doorbell = false });
            try device.submitKernelEx(q, bk128_k, .{ (mb_r + 63) / 64, mb_ne, 1 }, .{ 256, 1, 1 }, 0, std.mem.asBytes(&a_w3), null, .{ .flush_doorbell = false });
            try device.submitKernelEx(q, k.clamped_swiglu, .{ (m4k_pairs * mb_r + 255) / 256, 1, 1 }, .{ 256, 1, 1 }, 0, std.mem.asBytes(&sw_args), null, .{ .flush_doorbell = false });
            try device.submitBarrier(q, &.{}, sig);
            try device.waitSignal(q, sig, 10_000_000_000);
        }
        w13_sep_hot4_ms = @as(f64, @floatFromInt(t_h4s.durationTo(std.Io.Timestamp.now(io, .awake)).nanoseconds)) / (1.0e6 * 3.0);

        var w13_h4 = w13_args;
        w13_h4.grid_z = 8;
        const t_h4f = std.Io.Timestamp.now(io, .awake);
        for (0..3) |_| {
            try device.submitKernelEx(q, w13_k, .{ (mb_r + 63) / 64, mb_ne, 8 }, .{ 256, 1, 1 }, 0, std.mem.asBytes(&w13_h4), null, .{ .flush_doorbell = false });
            try device.submitBarrier(q, &.{}, sig);
            try device.waitSignal(q, sig, 10_000_000_000);
        }
        w13_fus_hot4_ms = @as(f64, @floatFromInt(t_h4f.durationTo(std.Io.Timestamp.now(io, .awake)).nanoseconds)) / (1.0e6 * 3.0);
    }

    // Dynamic chunked BK=128 MoE (moe_make_chunks + bk128_chunked): parity + hot4 w1+w3+swiglu timing
    var w13_chunk_hot4_ms: f64 = 0.0;
    if (k.moe_make_chunks != null and k.v6_moe_nax_bucketed_bm64_bk128_chunked != null and k.v6_moe_nax_bucketed_bm64_bk128 != null) {
        const mk_k = k.moe_make_chunks.?;
        const ch_k = k.v6_moe_nax_bucketed_bm64_bk128_chunked.?;
        const bk128_k = k.v6_moe_nax_bucketed_bm64_bk128.?;
        const max_chunks: u32 = mb_ne + m4k_pairs / 64;
        const chunks_d = try cold_arena.alloc(@as(usize, max_chunks) * 4, 128);
        const mkc_args = abi.Hix2Ds41MoeBucketArgs{
            .eids_va = 0,
            .active_eids_va = chunks_d.va,
            .active_offs_va = mb_ao.va,
            .sorted_pairs_va = 0,
            .pairs = mb_ne,
            .n_experts = max_chunks,
        };
        const ch_args1 = abi.Hix2V6MoeChunkedArgs{
            .x_i8_va = m4k_cold_args.x_i8_va,
            .x_sc_va = m4k_cold_args.x_sc_va,
            .desc_va = m4k_cold_args.desc_va,
            .active_eids_va = m4k_cold_args.active_eids_va,
            .active_offs_va = m4k_cold_args.active_offs_va,
            .sorted_pairs_va = m4k_cold_args.sorted_pairs_va,
            .chunks_va = chunks_d.va,
            .out_va = out_bk.va,
            .max_chunks = max_chunks,
            .out_stride = mb_r,
            .expert_mod = COLD_MOE_E,
            .x_src_div = 6,
            .out_f32 = 0,
            ._pad0 = 0,
        };
        var ref_a = m4k_cold_args;
        ref_a.out_va = m4k_out.va;
        try device.submitKernelEx(q, mk_k, .{ 1, 1, 1 }, .{ 256, 1, 1 }, 0, std.mem.asBytes(&mkc_args), null, .{ .flush_doorbell = false });
        try device.submitKernelEx(q, bk128_k, .{ (mb_r + 63) / 64, mb_ne, 1 }, .{ 256, 1, 1 }, 0, std.mem.asBytes(&ref_a), null, .{ .flush_doorbell = false });
        try device.submitKernelEx(q, ch_k, .{ (mb_r + 63) / 64, max_chunks, 1 }, .{ 256, 1, 1 }, 0, std.mem.asBytes(&ch_args1), null, .{ .flush_doorbell = false });
        try device.submitBarrier(q, &.{}, sig);
        try device.waitSignal(q, sig, 10_000_000_000);
        try arena.copyOut(device, std.mem.sliceAsBytes(ref_m4k), m4k_out);
        try cold_arena.copyOut(device, std.mem.sliceAsBytes(got_m4k), out_bk);
        var ch_diff: f64 = 0.0;
        for (ref_m4k, got_m4k) |rv, gv| {
            const d = @abs(util.common.f16BitsToF64(rv) - util.common.f16BitsToF64(gv));
            if (d > ch_diff) ch_diff = d;
        }
        if (ch_diff > 5e-3) {
            try out.print("PARITY FAIL bk128_chunked={e}\n", .{ch_diff});
            return error.VerificationFailed;
        }

        const sw_ch = abi.Hix2Ds41ClampedSwigluArgs{
            .gate_va = m4k_out.va,
            .up_va = out_bk.va,
            .out_va = m4k_out.va,
            .n_rows = m4k_pairs,
            .inter_dim = mb_r,
            .in_stride = mb_r,
            .out_stride = mb_r,
            .limit = 7.0,
            .pad0 = 0,
        };
        var ch_args3 = ch_args1;
        ch_args1_out: {
            var c1 = ch_args1;
            c1.out_va = m4k_out.va;
            const t_chk = std.Io.Timestamp.now(io, .awake);
            for (0..3) |_| {
                try device.submitKernelEx(q, mk_k, .{ 1, 1, 1 }, .{ 256, 1, 1 }, 0, std.mem.asBytes(&mkc_args), null, .{ .flush_doorbell = false });
                try device.submitKernelEx(q, ch_k, .{ (mb_r + 63) / 64, max_chunks, 1 }, .{ 256, 1, 1 }, 0, std.mem.asBytes(&c1), null, .{ .flush_doorbell = false });
                try device.submitKernelEx(q, ch_k, .{ (mb_r + 63) / 64, max_chunks, 1 }, .{ 256, 1, 1 }, 0, std.mem.asBytes(&ch_args3), null, .{ .flush_doorbell = false });
                try device.submitKernelEx(q, k.clamped_swiglu, .{ (m4k_pairs * mb_r + 255) / 256, 1, 1 }, .{ 256, 1, 1 }, 0, std.mem.asBytes(&sw_ch), null, .{ .flush_doorbell = false });
                try device.submitBarrier(q, &.{}, sig);
                try device.waitSignal(q, sig, 10_000_000_000);
            }
            w13_chunk_hot4_ms = @as(f64, @floatFromInt(t_chk.durationTo(std.Io.Timestamp.now(io, .awake)).nanoseconds)) / (1.0e6 * 3.0);
            break :ch_args1_out;
        }
    }

    var w13_chk_soa_ms: f64 = 0.0;
    var w13_shfl_hot4_ms: f64 = 0.0;
    var m6_soa_c32_ms: f64 = 0.0;
    var m6_soa_shfl_ms: f64 = 0.0;
    var m6_soa_h4_ms: f64 = 0.0;
    var m6_w13_fus_ms: f64 = 0.0;
    var w5_soa_h4_m8_ms: f64 = 0.0;
    var w5_sk16_m8_ms: f64 = 0.0;
    var w5_bkt_lds_36p_ms: f64 = 0.0;
    var w5_bkt_soa_36p_ms: f64 = 0.0;
    var w5_bkt_w13_36p_ms: f64 = 0.0;
    if (k.moe_make_chunks != null and k.v6_moe_nax_bk128_shfl != null and k.v6_moe_nax_bucketed_bm64_bk128_chunked != null) {
        const soa_cids = [_]u8{ 1, 2, 5, 6, 17, 33, 38 };
        const soa_moe_descs_h = try allocator.alloc(abi.Hix2Hi2V6Desc, COLD_MOE_E);
        defer allocator.free(soa_moe_descs_h);
        var soa_moe_blobs: [soa_cids.len]@TypeOf(try buildSynthV6(allocator, mb_r, K, &.{1}, 1, true, 0, 0)) = undefined;
        var n_init: usize = 0;
        errdefer for (0..n_init) |bi| soa_moe_blobs[bi].deinit();
        for (soa_cids, 0..) |cid_v, ci| {
            soa_moe_blobs[ci] = try buildSynthV6(allocator, mb_r, K, &.{cid_v}, 1, true, 0, 0xCAFE_6600 + @as(u32, cid_v));
            n_init += 1;
        }
        defer for (0..soa_cids.len) |bi| soa_moe_blobs[bi].deinit();
        for (0..COLD_MOE_E) |ei| {
            const sb = &soa_moe_blobs[ei % soa_cids.len];
            const eb = try cold_arena.allocUpload(device, sb.blob, 256);
            var ed: [1]abi.Hix2Hi2V6Desc = undefined;
            try hi2_blob.fillV6DescsFromBlob(sb.blob, eb.va, &ed);
            soa_moe_descs_h[ei] = ed[0];
        }
        const soa_moe_descs_d = try cold_arena.allocUpload(device, std.mem.sliceAsBytes(soa_moe_descs_h), 256);

        // Cold SoA m=6 MoE decode sweep (matching real M5U-qad SoA experts)
        var soa_m6_args: [10]abi.Hix2V5GemvA8Args = cold_moe6_args;
        for (0..10) |bi| soa_m6_args[bi].desc_va = soa_moe_descs_d.va;
        if (k.v6_gemv_a8_dsv41_soa_u4_c32) |sc_k| {
            m6_soa_c32_ms = try timeColdMoe6.run(device, q, sig, io, sc_k, .{ 256, 1, 1 }, mb_r, &soa_m6_args);
        }
        if (k.v6_gemv_a8_dsv41_soa_shfl) |sh_m1_k| {
            m6_soa_shfl_ms = try timeColdMoe6.run(device, q, sig, io, sh_m1_k, .{ 256, 1, 1 }, mb_r, &soa_m6_args);
        }
        if (k.v6_gemv_a8_dsv41_soa_h4) |h4_m1_k| {
            const m6_ref_out = try cold_arena.alloc(6 * mb_r * 2, 256);
            const m6_got_out = try cold_arena.alloc(6 * mb_r * 2, 256);
            var c_ref_a = soa_m6_args[0];
            c_ref_a.out_va = m6_ref_out.va;
            var c_got_a = soa_m6_args[0];
            c_got_a.out_va = m6_got_out.va;
            try device.submitKernel(q, k.v6_gemv_a8_dsv41_soa_u4_c32.?, .{ (mb_r + 15) / 16, 6, 1 }, .{ 256, 1, 1 }, 0, std.mem.asBytes(&c_ref_a), sig);
            try device.waitSignal(q, sig, 5_000_000_000);
            try device.submitKernel(q, h4_m1_k, .{ (mb_r + 15) / 16, 6, 1 }, .{ 256, 1, 1 }, 0, std.mem.asBytes(&c_got_a), sig);
            try device.waitSignal(q, sig, 5_000_000_000);
            const m6_rh = try allocator.alloc(u16, 6 * mb_r);
            defer allocator.free(m6_rh);
            const m6_gh = try allocator.alloc(u16, 6 * mb_r);
            defer allocator.free(m6_gh);
            try cold_arena.copyOut(device, std.mem.sliceAsBytes(m6_rh), m6_ref_out);
            try cold_arena.copyOut(device, std.mem.sliceAsBytes(m6_gh), m6_got_out);
            var m6_diff: f64 = 0.0;
            for (m6_rh, m6_gh) |rv, gv| {
                const d = @abs(util.common.f16BitsToF64(rv) - util.common.f16BitsToF64(gv));
                if (d > m6_diff) m6_diff = d;
            }
            if (m6_diff > 5e-3) {
                try out.print("PARITY FAIL soa6_h4={e}\n", .{m6_diff});
                return error.VerificationFailed;
            }
            m6_soa_h4_ms = try timeColdMoe6.run(device, q, sig, io, h4_m1_k, .{ 256, 1, 1 }, mb_r, &soa_m6_args);
        }
        if (k.v6_moe_m1_w13_swiglu) |w13_m1_k| {
            const f13_ref1 = try cold_arena.alloc(6 * mb_r * 2, 256);
            const f13_ref3 = try cold_arena.alloc(6 * mb_r * 2, 256);
            const f13_ref_sw = try cold_arena.alloc(6 * mb_r * 2, 256);
            const f13_got = try cold_arena.alloc(6 * mb_r * 2, 256);
            var a1_ref = soa_m6_args[0];
            a1_ref.out_va = f13_ref1.va;
            var a3_ref = soa_m6_args[0];
            a3_ref.out_va = f13_ref3.va;
            try device.submitKernel(q, k.v6_gemv_a8_dsv41_soa_u4_c32.?, .{ (mb_r + 15) / 16, 6, 1 }, .{ 256, 1, 1 }, 0, std.mem.asBytes(&a1_ref), sig);
            try device.submitKernel(q, k.v6_gemv_a8_dsv41_soa_u4_c32.?, .{ (mb_r + 15) / 16, 6, 1 }, .{ 256, 1, 1 }, 0, std.mem.asBytes(&a3_ref), sig);
            try device.submitKernel(q, k.clamped_swiglu, .{ (6 * mb_r + 255) / 256, 1, 1 }, .{ 256, 1, 1 }, 0, std.mem.asBytes(&abi.Hix2Ds41ClampedSwigluArgs{
                .gate_va = f13_ref1.va,
                .up_va = f13_ref3.va,
                .out_va = f13_ref_sw.va,
                .n_rows = 6,
                .inter_dim = mb_r,
                .in_stride = mb_r,
                .out_stride = mb_r,
                .limit = 10.0,
            }), sig);
            const f13_args = abi.Hix2V6MoeM1W13Args{
                .x_i8_va = a1_ref.x_i8_va,
                .x_sc_va = a1_ref.x_sc_va,
                .w1_desc_va = a1_ref.desc_va,
                .w3_desc_va = a3_ref.desc_va,
                .router_ids_va = a1_ref.router_ids_va,
                .out_va = f13_got.va,
                .m_tokens = 6,
                .out_stride = mb_r,
                .expert_mod = a1_ref.expert_mod,
                .x_src_div = a1_ref.x_src_div,
                .out_f32 = 0,
                .limit = 10.0,
            };
            try device.submitKernel(q, w13_m1_k, .{ (mb_r + 15) / 16, 6, 1 }, .{ 256, 1, 1 }, 0, std.mem.asBytes(&f13_args), sig);
            try device.waitSignal(q, sig, 5_000_000_000);
            const m6_rh = try allocator.alloc(u16, 6 * mb_r);
            defer allocator.free(m6_rh);
            const m6_gh = try allocator.alloc(u16, 6 * mb_r);
            defer allocator.free(m6_gh);
            try cold_arena.copyOut(device, std.mem.sliceAsBytes(m6_rh), f13_ref_sw);
            try cold_arena.copyOut(device, std.mem.sliceAsBytes(m6_gh), f13_got);
            var f13_diff: f64 = 0.0;
            for (m6_rh, m6_gh) |rv, gv| {
                const d = @abs(util.common.f16BitsToF64(rv) - util.common.f16BitsToF64(gv));
                if (d > f13_diff) f13_diff = d;
            }
            if (f13_diff > 1e-2) {
                try out.print("PARITY FAIL moe_m1_w13={e}\n", .{f13_diff});
                return error.VerificationFailed;
            }
            var cold_w13_a: [10]abi.Hix2V6MoeM1W13Args = undefined;
            for (0..10) |bi| {
                cold_w13_a[bi] = f13_args;
                cold_w13_a[bi].w1_desc_va = soa_m6_args[bi].desc_va;
                cold_w13_a[bi].w3_desc_va = soa_m6_args[(bi + 3) % 10].desc_va;
            }
            for (0..10) |bi| {
                try device.submitKernelEx(q, w13_m1_k, .{ (mb_r + 15) / 16, 6, 1 }, .{ 256, 1, 1 }, 0, std.mem.asBytes(&cold_w13_a[bi]), null, .{ .flush_doorbell = false });
            }
            try device.submitBarrier(q, &.{}, sig);
            try device.waitSignal(q, sig, 10_000_000_000);
            const t_w13f = std.Io.Timestamp.now(io, .awake);
            for (0..4) |_| {
                for (0..10) |bi| {
                    try device.submitKernelEx(q, w13_m1_k, .{ (mb_r + 15) / 16, 6, 1 }, .{ 256, 1, 1 }, 0, std.mem.asBytes(&cold_w13_a[bi]), null, .{ .flush_doorbell = false });
                }
                try device.submitBarrier(q, &.{}, sig);
                try device.waitSignal(q, sig, 10_000_000_000);
            }
            m6_w13_fus_ms = @as(f64, @floatFromInt(t_w13f.durationTo(std.Io.Timestamp.now(io, .awake)).nanoseconds)) / (1.0e6 * 40.0);
            if (k.v6_moe_m1_w13_coal) |w13_coal_k| {
                try cold_arena.zeroSlice(allocator, device, f13_got);
                try device.submitKernel(q, w13_coal_k, .{ (mb_r + 15) / 16, 6, 1 }, .{ 256, 1, 1 }, 0, std.mem.asBytes(&f13_args), sig);
                try device.waitSignal(q, sig, 5_000_000_000);
                try cold_arena.copyOut(device, std.mem.sliceAsBytes(m6_gh), f13_got);
                var f13_cdiff: f64 = 0.0;
                for (m6_rh, m6_gh) |rv, gv| {
                    const d = @abs(util.common.f16BitsToF64(rv) - util.common.f16BitsToF64(gv));
                    if (!std.math.isFinite(d)) return error.VerificationFailed;
                    f13_cdiff = @max(f13_cdiff, d);
                }
                if (f13_cdiff > 5e-3) {
                    try out.print("PARITY FAIL moe_m1_w13_coal={e}\n", .{f13_cdiff});
                    return error.VerificationFailed;
                }
                const t_w13c = std.Io.Timestamp.now(io, .awake);
                for (0..4) |_| {
                    for (0..10) |bi| {
                        try device.submitKernelEx(q, w13_coal_k, .{ (mb_r + 15) / 16, 6, 1 }, .{ 256, 1, 1 }, 0, std.mem.asBytes(&cold_w13_a[bi]), null, .{ .flush_doorbell = false });
                    }
                    try device.submitBarrier(q, &.{}, sig);
                    try device.waitSignal(q, sig, 10_000_000_000);
                }
                w6_m1_w13_ms = @as(f64, @floatFromInt(t_w13c.durationTo(std.Io.Timestamp.now(io, .awake)).nanoseconds)) / (1.0e6 * 40.0);
            }
        }

        const mk_k = k.moe_make_chunks.?;
        const ch_k = k.v6_moe_nax_bucketed_bm64_bk128_chunked.?;
        const sh_k = k.v6_moe_nax_bk128_shfl.?;
        const max_chunks: u32 = mb_ne + m4k_pairs / 64;
        const chunks_d = try cold_arena.alloc(@as(usize, max_chunks) * 4, 128);
        const mkc_args = abi.Hix2Ds41MoeBucketArgs{
            .eids_va = 0,
            .active_eids_va = chunks_d.va,
            .active_offs_va = mb_ao.va,
            .sorted_pairs_va = 0,
            .pairs = mb_ne,
            .n_experts = max_chunks,
        };
        var sh_a1 = abi.Hix2V6MoeChunkedArgs{
            .x_i8_va = m4k_cold_args.x_i8_va,
            .x_sc_va = m4k_cold_args.x_sc_va,
            .desc_va = soa_moe_descs_d.va,
            .active_eids_va = m4k_cold_args.active_eids_va,
            .active_offs_va = m4k_cold_args.active_offs_va,
            .sorted_pairs_va = m4k_cold_args.sorted_pairs_va,
            .chunks_va = chunks_d.va,
            .out_va = m4k_out.va,
            .max_chunks = max_chunks,
            .out_stride = mb_r,
            .expert_mod = COLD_MOE_E,
            .x_src_div = 6,
            .out_f32 = 0,
            ._pad0 = 0,
        };
        var sh_ref = sh_a1;
        sh_ref.out_va = m4k_out.va;
        sh_a1.out_va = out_bk.va;
        try cold_arena.zeroSlice(allocator, device, out_bk);
        try device.submitKernelEx(q, mk_k, .{ 1, 1, 1 }, .{ 256, 1, 1 }, 0, std.mem.asBytes(&mkc_args), null, .{ .flush_doorbell = false });
        try device.submitKernelEx(q, ch_k, .{ (mb_r + 63) / 64, max_chunks, 1 }, .{ 256, 1, 1 }, 0, std.mem.asBytes(&sh_ref), null, .{ .flush_doorbell = false });
        try device.submitKernelEx(q, sh_k, .{ (mb_r + 63) / 64, max_chunks, 1 }, .{ 256, 1, 1 }, 0, std.mem.asBytes(&sh_a1), null, .{ .flush_doorbell = false });
        try device.submitBarrier(q, &.{}, sig);
        try device.waitSignal(q, sig, 10_000_000_000);
        try arena.copyOut(device, std.mem.sliceAsBytes(ref_m4k), m4k_out);
        try cold_arena.copyOut(device, std.mem.sliceAsBytes(got_m4k), out_bk);
        var sh_diff: f64 = 0.0;
        for (ref_m4k, got_m4k) |rv, gv| {
            const d = @abs(util.common.f16BitsToF64(rv) - util.common.f16BitsToF64(gv));
            if (d > sh_diff) sh_diff = d;
        }
        if (sh_diff > 5e-3) {
            try out.print("PARITY FAIL bk128_shfl={e}\n", .{sh_diff});
            return error.VerificationFailed;
        }

        const sw_sh = abi.Hix2Ds41ClampedSwigluArgs{
            .gate_va = m4k_out.va,
            .up_va = out_bk.va,
            .out_va = m4k_out.va,
            .n_rows = m4k_pairs,
            .inter_dim = mb_r,
            .in_stride = mb_r,
            .out_stride = mb_r,
            .limit = 7.0,
            .pad0 = 0,
        };
        var sh_a3 = sh_a1;
        sh_a1.out_va = m4k_out.va;
        const t_chk_s = std.Io.Timestamp.now(io, .awake);
        for (0..3) |_| {
            try device.submitKernelEx(q, mk_k, .{ 1, 1, 1 }, .{ 256, 1, 1 }, 0, std.mem.asBytes(&mkc_args), null, .{ .flush_doorbell = false });
            try device.submitKernelEx(q, ch_k, .{ (mb_r + 63) / 64, max_chunks, 1 }, .{ 256, 1, 1 }, 0, std.mem.asBytes(&sh_a1), null, .{ .flush_doorbell = false });
            try device.submitKernelEx(q, ch_k, .{ (mb_r + 63) / 64, max_chunks, 1 }, .{ 256, 1, 1 }, 0, std.mem.asBytes(&sh_a3), null, .{ .flush_doorbell = false });
            try device.submitKernelEx(q, k.clamped_swiglu, .{ (m4k_pairs * mb_r + 255) / 256, 1, 1 }, .{ 256, 1, 1 }, 0, std.mem.asBytes(&sw_sh), null, .{ .flush_doorbell = false });
            try device.submitBarrier(q, &.{}, sig);
            try device.waitSignal(q, sig, 10_000_000_000);
        }
        w13_chk_soa_ms = @as(f64, @floatFromInt(t_chk_s.durationTo(std.Io.Timestamp.now(io, .awake)).nanoseconds)) / (1.0e6 * 3.0);

        const t_sh = std.Io.Timestamp.now(io, .awake);
        for (0..3) |_| {
            try device.submitKernelEx(q, mk_k, .{ 1, 1, 1 }, .{ 256, 1, 1 }, 0, std.mem.asBytes(&mkc_args), null, .{ .flush_doorbell = false });
            try device.submitKernelEx(q, sh_k, .{ (mb_r + 63) / 64, max_chunks, 1 }, .{ 256, 1, 1 }, 0, std.mem.asBytes(&sh_a1), null, .{ .flush_doorbell = false });
            try device.submitKernelEx(q, sh_k, .{ (mb_r + 63) / 64, max_chunks, 1 }, .{ 256, 1, 1 }, 0, std.mem.asBytes(&sh_a3), null, .{ .flush_doorbell = false });
            try device.submitKernelEx(q, k.clamped_swiglu, .{ (m4k_pairs * mb_r + 255) / 256, 1, 1 }, .{ 256, 1, 1 }, 0, std.mem.asBytes(&sw_sh), null, .{ .flush_doorbell = false });
            try device.submitBarrier(q, &.{}, sig);
            try device.waitSignal(q, sig, 10_000_000_000);
        }
        w13_shfl_hot4_ms = @as(f64, @floatFromInt(t_sh.durationTo(std.Io.Timestamp.now(io, .awake)).nanoseconds)) / (1.0e6 * 3.0);

        // Wave 5B Gate: m=6 SoA dense GEMV + 36p bucketed MoE SoA (w2 + fused w13_swiglu)
        if (k.v6_gemv_a8_dsv41_soa_h4_m8 != null and k.v6_moe_bucketed_soa_h4 != null and k.v6_moe_bucketed_w13_soa_h4 != null) {
            const w5_m8_k = k.v6_gemv_a8_dsv41_soa_h4_m8.?;
            const w5_bkt_k = k.v6_moe_bucketed_soa_h4.?;
            const w5_w13_k = k.v6_moe_bucketed_w13_soa_h4.?;

            // 1. m=6 dense SoA GEMV parity + timing (10 cold 2304x5120 descriptors, m=6)
            const m6_dense_out_ref = try cold_arena.alloc(6 * mb_r * 2, 256);
            const m6_dense_out_got = try cold_arena.alloc(6 * mb_r * 2, 256);
            var d_ref_a = soa_m6_args[0];
            d_ref_a.desc_va = soa_moe_descs_d.va;
            d_ref_a.router_ids_va = 0;
            d_ref_a.expert_mod = 1;
            d_ref_a.x_src_div = 1;
            d_ref_a.out_va = m6_dense_out_ref.va;
            var d_got_a = d_ref_a;
            d_got_a.out_va = m6_dense_out_got.va;
            try device.submitKernelEx(q, k.v6_gemv_a8_dsv41_sk16_m8, .{ (mb_r + 15) / 16, 1, 1 }, .{ 512, 1, 1 }, 0, std.mem.asBytes(&d_ref_a), null, .{ .flush_doorbell = false });
            try device.submitKernelEx(q, w5_m8_k, .{ (mb_r + 15) / 16, 1, 1 }, .{ 256, 1, 1 }, 0, std.mem.asBytes(&d_got_a), null, .{ .flush_doorbell = false });
            try device.submitBarrier(q, &.{}, sig);
            try device.waitSignal(q, sig, 5_000_000_000);
            const w5_rh = try allocator.alloc(u16, 6 * mb_r);
            defer allocator.free(w5_rh);
            const w5_gh = try allocator.alloc(u16, 6 * mb_r);
            defer allocator.free(w5_gh);
            try cold_arena.copyOut(device, std.mem.sliceAsBytes(w5_rh), m6_dense_out_ref);
            try cold_arena.copyOut(device, std.mem.sliceAsBytes(w5_gh), m6_dense_out_got);
            var m8_diff: f64 = 0.0;
            for (w5_rh, w5_gh) |rv, gv| {
                const rf = util.common.f16BitsToF64(rv);
                const gf = util.common.f16BitsToF64(gv);
                if (!std.math.isFinite(rf) or !std.math.isFinite(gf)) return error.VerificationFailed;
                const d = @abs(rf - gf);
                if (d > m8_diff) m8_diff = d;
            }
            if (m8_diff > 1e-3) {
                try out.print("PARITY FAIL w5_soa_h4_m8={e}\n", .{m8_diff});
                return error.VerificationFailed;
            }

            var d_cold_m8: [10]abi.Hix2V5GemvA8Args = undefined;
            for (0..10) |bi| {
                d_cold_m8[bi] = d_got_a;
                d_cold_m8[bi].desc_va = soa_moe_descs_d.va + @as(u64, bi * 5) * @sizeOf(abi.Hix2Hi2V6Desc);
            }
            for (0..10) |bi| {
                try device.submitKernelEx(q, w5_m8_k, .{ (mb_r + 15) / 16, 1, 1 }, .{ 256, 1, 1 }, 0, std.mem.asBytes(&d_cold_m8[bi]), null, .{ .flush_doorbell = false });
            }
            try device.submitBarrier(q, &.{}, sig);
            try device.waitSignal(q, sig, 10_000_000_000);
            const t_w5_m8 = std.Io.Timestamp.now(io, .awake);
            for (0..4) |_| {
                for (0..10) |bi| {
                    try device.submitKernelEx(q, w5_m8_k, .{ (mb_r + 15) / 16, 1, 1 }, .{ 256, 1, 1 }, 0, std.mem.asBytes(&d_cold_m8[bi]), null, .{ .flush_doorbell = false });
                }
                try device.submitBarrier(q, &.{}, sig);
                try device.waitSignal(q, sig, 10_000_000_000);
            }
            w5_soa_h4_m8_ms = @as(f64, @floatFromInt(t_w5_m8.durationTo(std.Io.Timestamp.now(io, .awake)).nanoseconds)) / (1.0e6 * 40.0);

            const t_w5_sk = std.Io.Timestamp.now(io, .awake);
            for (0..4) |_| {
                for (0..10) |bi| {
                    try device.submitKernelEx(q, k.v6_gemv_a8_dsv41_sk16_m8, .{ (mb_r + 15) / 16, 1, 1 }, .{ 512, 1, 1 }, 0, std.mem.asBytes(&d_cold_m8[bi]), null, .{ .flush_doorbell = false });
                }
                try device.submitBarrier(q, &.{}, sig);
                try device.waitSignal(q, sig, 10_000_000_000);
            }
            w5_sk16_m8_ms = @as(f64, @floatFromInt(t_w5_sk.durationTo(std.Io.Timestamp.now(io, .awake)).nanoseconds)) / (1.0e6 * 40.0);

            // 2. 36-pair (m=6 * tk=6) bucketed SoA verify MoE parity + timing (with duplicate hits!)
            var eids36: [36]i32 = undefined;
            for (0..36) |pi| eids36[pi] = @intCast((pi * 5) % 24);
            const eids36_d = try cold_arena.allocUpload(device, std.mem.sliceAsBytes(&eids36), 128);
            const ae36_d = try cold_arena.alloc(COLD_MOE_E * 4, 128);
            const ao36_d = try cold_arena.alloc(COLD_MOE_E * 8, 128);
            const sp36_d = try cold_arena.alloc(36 * 4, 128);
            const out36_ref1 = try cold_arena.alloc(36 * mb_r * 2, 256);
            const out36_ref3 = try cold_arena.alloc(36 * mb_r * 2, 256);
            const out36_ref_sw = try cold_arena.alloc(36 * mb_r * 2, 256);
            const out36_got = try cold_arena.alloc(36 * mb_r * 2, 256);
            try device.submitKernelEx(q, k.moe_bucket, .{ 1, 1, 1 }, .{ 256, 1, 1 }, 0, std.mem.asBytes(&abi.Hix2Ds41MoeBucketArgs{
                .eids_va = eids36_d.va,
                .active_eids_va = ae36_d.va,
                .active_offs_va = ao36_d.va,
                .sorted_pairs_va = sp36_d.va,
                .pairs = 36,
                .n_experts = COLD_MOE_E,
            }), null, .{ .flush_doorbell = false });
            const bkt36_ref_a = abi.Hix2V6BucketGemvArgs{
                .x_i8_va = d_got_a.x_i8_va,
                .x_sc_va = d_got_a.x_sc_va,
                .desc_va = soa_moe_descs_d.va,
                .active_eids_va = ae36_d.va,
                .active_offs_va = ao36_d.va,
                .sorted_pairs_va = sp36_d.va,
                .out_va = out36_ref1.va,
                .max_active_u = 36,
                .out_stride = mb_r,
                .expert_mod = COLD_MOE_E,
                .x_src_div = 6,
                .out_f32 = 0,
            };
            var bkt36_got_a = bkt36_ref_a;
            bkt36_got_a.out_va = out36_got.va;
            try device.submitKernelEx(q, k.v6_gemv_a8_dsv41_bucketed_lds_u4, .{ (mb_r + 15) / 16, 36, 1 }, .{ 128, 1, 1 }, 0, std.mem.asBytes(&bkt36_ref_a), null, .{ .flush_doorbell = false });
            try device.submitKernelEx(q, w5_bkt_k, .{ (mb_r + 15) / 16, 36, 1 }, .{ 256, 1, 1 }, 0, std.mem.asBytes(&bkt36_got_a), null, .{ .flush_doorbell = false });
            try device.submitBarrier(q, &.{}, sig);
            try device.waitSignal(q, sig, 5_000_000_000);
            const r36_h = try allocator.alloc(u16, 36 * mb_r);
            defer allocator.free(r36_h);
            const g36_h = try allocator.alloc(u16, 36 * mb_r);
            defer allocator.free(g36_h);
            try cold_arena.copyOut(device, std.mem.sliceAsBytes(r36_h), out36_ref1);
            try cold_arena.copyOut(device, std.mem.sliceAsBytes(g36_h), out36_got);
            var bkt36_diff: f64 = 0.0;
            for (r36_h, g36_h) |rv, gv| {
                const rf = util.common.f16BitsToF64(rv);
                const gf = util.common.f16BitsToF64(gv);
                if (!std.math.isFinite(rf) or !std.math.isFinite(gf)) return error.VerificationFailed;
                const d = @abs(rf - gf);
                if (d > bkt36_diff) bkt36_diff = d;
            }
            if (bkt36_diff > 1e-3) {
                try out.print("PARITY FAIL w5_bkt_soa_h4={e}\n", .{bkt36_diff});
                return error.VerificationFailed;
            }

            // Fused w13 parity
            var bkt36_w3_a = bkt36_ref_a;
            bkt36_w3_a.desc_va = soa_moe_descs_d.va + 8 * @sizeOf(abi.Hix2Hi2V6Desc);
            bkt36_w3_a.out_va = out36_ref3.va;
            const w13_36_a = abi.Hix2V6MoeW13Args{
                .x_i8_va = d_got_a.x_i8_va,
                .x_sc_va = d_got_a.x_sc_va,
                .w1_desc_va = soa_moe_descs_d.va,
                .w3_desc_va = bkt36_w3_a.desc_va,
                .active_eids_va = ae36_d.va,
                .active_offs_va = ao36_d.va,
                .sorted_pairs_va = sp36_d.va,
                .out_va = out36_got.va,
                .max_active_u = 36,
                .out_stride = mb_r,
                .expert_mod = COLD_MOE_E,
                .x_src_div = 6,
                .out_f32 = 0,
                .grid_z = 1,
                .swiglu_limit = 7.0,
            };
            try device.submitKernelEx(q, k.v6_gemv_a8_dsv41_bucketed_lds_u4, .{ (mb_r + 15) / 16, 36, 1 }, .{ 128, 1, 1 }, 0, std.mem.asBytes(&bkt36_w3_a), null, .{ .flush_doorbell = false });
            try device.submitKernelEx(q, k.clamped_swiglu, .{ (36 * mb_r + 255) / 256, 1, 1 }, .{ 256, 1, 1 }, 0, std.mem.asBytes(&abi.Hix2Ds41ClampedSwigluArgs{
                .gate_va = out36_ref1.va,
                .up_va = out36_ref3.va,
                .out_va = out36_ref_sw.va,
                .n_rows = 36,
                .inter_dim = mb_r,
                .in_stride = mb_r,
                .out_stride = mb_r,
                .limit = 7.0,
            }), null, .{ .flush_doorbell = false });
            try device.submitKernelEx(q, w5_w13_k, .{ (mb_r + 15) / 16, 36, 1 }, .{ 256, 1, 1 }, 0, std.mem.asBytes(&w13_36_a), null, .{ .flush_doorbell = false });
            try device.submitBarrier(q, &.{}, sig);
            try device.waitSignal(q, sig, 5_000_000_000);
            try cold_arena.copyOut(device, std.mem.sliceAsBytes(r36_h), out36_ref_sw);
            try cold_arena.copyOut(device, std.mem.sliceAsBytes(g36_h), out36_got);
            var w13_36_diff: f64 = 0.0;
            for (r36_h, g36_h) |rv, gv| {
                const rf = util.common.f16BitsToF64(rv);
                const gf = util.common.f16BitsToF64(gv);
                if (!std.math.isFinite(rf) or !std.math.isFinite(gf)) return error.VerificationFailed;
                const d = @abs(rf - gf);
                if (d > w13_36_diff) w13_36_diff = d;
            }
            if (w13_36_diff > 1e-2) {
                try out.print("PARITY FAIL w5_bkt_w13={e}\n", .{w13_36_diff});
                return error.VerificationFailed;
            }

            const t_lds36 = std.Io.Timestamp.now(io, .awake);
            for (0..4) |_| {
                try device.submitKernelEx(q, k.v6_gemv_a8_dsv41_bucketed_lds_u4, .{ (mb_r + 15) / 16, 36, 1 }, .{ 128, 1, 1 }, 0, std.mem.asBytes(&bkt36_got_a), null, .{ .flush_doorbell = false });
                try device.submitBarrier(q, &.{}, sig);
                try device.waitSignal(q, sig, 5_000_000_000);
            }
            w5_bkt_lds_36p_ms = @as(f64, @floatFromInt(t_lds36.durationTo(std.Io.Timestamp.now(io, .awake)).nanoseconds)) / (1.0e6 * 4.0);

            const t_soa36 = std.Io.Timestamp.now(io, .awake);
            for (0..4) |_| {
                try device.submitKernelEx(q, w5_bkt_k, .{ (mb_r + 15) / 16, 36, 1 }, .{ 256, 1, 1 }, 0, std.mem.asBytes(&bkt36_got_a), null, .{ .flush_doorbell = false });
                try device.submitBarrier(q, &.{}, sig);
                try device.waitSignal(q, sig, 5_000_000_000);
            }
            w5_bkt_soa_36p_ms = @as(f64, @floatFromInt(t_soa36.durationTo(std.Io.Timestamp.now(io, .awake)).nanoseconds)) / (1.0e6 * 4.0);

            const t_w13_36 = std.Io.Timestamp.now(io, .awake);
            for (0..4) |_| {
                try device.submitKernelEx(q, w5_w13_k, .{ (mb_r + 15) / 16, 36, 1 }, .{ 256, 1, 1 }, 0, std.mem.asBytes(&w13_36_a), null, .{ .flush_doorbell = false });
                try device.submitBarrier(q, &.{}, sig);
                try device.waitSignal(q, sig, 5_000_000_000);
            }
            w5_bkt_w13_36p_ms = @as(f64, @floatFromInt(t_w13_36.durationTo(std.Io.Timestamp.now(io, .awake)).nanoseconds)) / (1.0e6 * 4.0);

            var w5d_p8_soa_ms: f64 = 0.0;
            var w5d_p8_h4_ms: f64 = 0.0;
            var w5d_woa_p8_ms: f64 = 0.0;
            var w5d_p8_nax_ms: f64 = 0.0;
            var w5d_woa_nax_ms: f64 = 0.0;
            var w5d_bkt_w4_ms: f64 = 0.0;
            var w5d_w13_opt_ms: f64 = 0.0;
            if (k.v6_gemv_a8_dsv41_p8_r4_m8) |p8m8_k| {
                const t_ps = std.Io.Timestamp.now(io, .awake);
                for (0..4) |_| {
                    for (0..COLD_P8_N) |ci| {
                        var ca = cold_p8_args[ci];
                        ca.m_tokens = 6;
                        try device.submitKernelEx(q, w5_m8_k, .{ R / 16, 1, 1 }, .{ 256, 1, 1 }, 0, std.mem.asBytes(&ca), null, .{ .flush_doorbell = false });
                    }
                    try device.submitBarrier(q, &.{}, sig);
                    try device.waitSignal(q, sig, 10_000_000_000);
                }
                w5d_p8_soa_ms = @as(f64, @floatFromInt(t_ps.durationTo(std.Io.Timestamp.now(io, .awake)).nanoseconds)) / (1.0e6 * @as(f64, 4 * COLD_P8_N));
                const t_ph = std.Io.Timestamp.now(io, .awake);
                for (0..4) |_| {
                    for (0..COLD_P8_N) |ci| {
                        var ca = cold_p8_args[ci];
                        ca.m_tokens = 6;
                        try device.submitKernelEx(q, p8m8_k, .{ R / 4, 1, 1 }, .{ 128, 1, 1 }, 0, std.mem.asBytes(&ca), null, .{ .flush_doorbell = false });
                    }
                    try device.submitBarrier(q, &.{}, sig);
                    try device.waitSignal(q, sig, 10_000_000_000);
                }
                w5d_p8_h4_ms = @as(f64, @floatFromInt(t_ph.durationTo(std.Io.Timestamp.now(io, .awake)).nanoseconds)) / (1.0e6 * @as(f64, 4 * COLD_P8_N));
                if (k.v6_p8_nax_16x64) |pnx_k| {
                    const t_pn = std.Io.Timestamp.now(io, .awake);
                    for (0..4) |_| {
                        for (0..COLD_P8_N) |ci| {
                            var ca = cold_p8_args[ci];
                            ca.m_tokens = 6;
                            try device.submitKernelEx(q, pnx_k, .{ R / 64, 1, 1 }, .{ 128, 1, 1 }, 0, std.mem.asBytes(&ca), null, .{ .flush_doorbell = false });
                        }
                        try device.submitBarrier(q, &.{}, sig);
                        try device.waitSignal(q, sig, 10_000_000_000);
                    }
                    w5d_p8_nax_ms = @as(f64, @floatFromInt(t_pn.durationTo(std.Io.Timestamp.now(io, .awake)).nanoseconds)) / (1.0e6 * @as(f64, 4 * COLD_P8_N));
                }
                var wo_p8_s = try buildSynthV6(allocator, 1024, 4096, &.{23}, 1, true, 0, 0xCAFE_2323);
                defer wo_p8_s.deinit();
                const wo_p8_b = try cold_arena.allocUpload(device, wo_p8_s.blob, 256);
                var wo_p8_d1: [1]abi.Hix2Hi2V6Desc = undefined;
                try hi2_blob.fillV6DescsFromBlob(wo_p8_s.blob, wo_p8_b.va, &wo_p8_d1);
                const wo_p8_dh = [8]abi.Hix2Hi2V6Desc{ wo_p8_d1[0], wo_p8_d1[0], wo_p8_d1[0], wo_p8_d1[0], wo_p8_d1[0], wo_p8_d1[0], wo_p8_d1[0], wo_p8_d1[0] };
                const wo_p8_dd = try cold_arena.allocUpload(device, std.mem.sliceAsBytes(&wo_p8_dh), 256);
                var wo_p8_a = wo6_args;
                wo_p8_a.desc_va = wo_p8_dd.va;
                const t_wp8 = std.Io.Timestamp.now(io, .awake);
                for (0..4) |_| {
                    try device.submitKernelEx(q, p8m8_k, .{ 1024 / 4, 8, 1 }, .{ 128, 1, 1 }, 0, std.mem.asBytes(&wo_p8_a), null, .{ .flush_doorbell = false });
                    try device.submitBarrier(q, &.{}, sig);
                    try device.waitSignal(q, sig, 5_000_000_000);
                }
                w5d_woa_p8_ms = @as(f64, @floatFromInt(t_wp8.durationTo(std.Io.Timestamp.now(io, .awake)).nanoseconds)) / (1.0e6 * 4.0);
                if (k.v6_p8_nax_16x64) |pnx_k| {
                    const t_wn = std.Io.Timestamp.now(io, .awake);
                    for (0..4) |_| {
                        try device.submitKernelEx(q, pnx_k, .{ 1024 / 64, 1, 8 }, .{ 128, 1, 1 }, 0, std.mem.asBytes(&wo_p8_a), null, .{ .flush_doorbell = false });
                        try device.submitBarrier(q, &.{}, sig);
                        try device.waitSignal(q, sig, 5_000_000_000);
                    }
                    w5d_woa_nax_ms = @as(f64, @floatFromInt(t_wn.durationTo(std.Io.Timestamp.now(io, .awake)).nanoseconds)) / (1.0e6 * 4.0);
                }
            }
            if (k.v6_moe_bucketed_soa_h4_w4) |bw4_k| {
                const t_bw4 = std.Io.Timestamp.now(io, .awake);
                for (0..4) |_| {
                    try device.submitKernelEx(q, bw4_k, .{ (mb_r + 15) / 16, 36, 1 }, .{ 128, 1, 1 }, 0, std.mem.asBytes(&bkt36_got_a), null, .{ .flush_doorbell = false });
                    try device.submitBarrier(q, &.{}, sig);
                    try device.waitSignal(q, sig, 5_000_000_000);
                }
                w5d_bkt_w4_ms = @as(f64, @floatFromInt(t_bw4.durationTo(std.Io.Timestamp.now(io, .awake)).nanoseconds)) / (1.0e6 * 4.0);
            }
            if (k.v6_moe_bucketed_w13_soa_h4_opt) |wo_k| {
                const t_wo = std.Io.Timestamp.now(io, .awake);
                for (0..4) |_| {
                    try device.submitKernelEx(q, wo_k, .{ (mb_r + 15) / 16, 36, 1 }, .{ 128, 1, 1 }, 0, std.mem.asBytes(&w13_36_a), null, .{ .flush_doorbell = false });
                    try device.submitBarrier(q, &.{}, sig);
                    try device.waitSignal(q, sig, 5_000_000_000);
                }
                w5d_w13_opt_ms = @as(f64, @floatFromInt(t_wo.durationTo(std.Io.Timestamp.now(io, .awake)).nanoseconds)) / (1.0e6 * 4.0);
            }
            try out.print(
                "  W5D_OPT (m6):          p8_soa={d:.3}ms p8_r4={d:.3}ms nax16x64={d:.3}ms | woa: p8={d:.3} nax64={d:.3} | bkt_w4={d:.3}ms w13_opt={d:.3}ms\n",
                .{ w5d_p8_soa_ms, w5d_p8_h4_ms, w5d_p8_nax_ms, w5d_woa_p8_ms, w5d_woa_nax_ms, w5d_bkt_w4_ms, w5d_w13_opt_ms },
            );
        }
    }

    var w13_2p_hot4_ms: f64 = 0.0;
    if (k.v6_moe_pf_direct_nax) |dir_k| {
        const BATCH_E: u32 = 16;
        const gx_b = try cold_arena.alloc(m4k_pairs * K, 256);
        const gx_sc = try cold_arena.alloc(m4k_pairs * 4, 256);
        const w_b_i8 = try cold_arena.alloc(@as(usize, BATCH_E) * mb_r * K, 256);
        const gx_a = abi.Hix2V6BucketGemvArgs{
            .x_i8_va = m4k_cold_args.x_i8_va,
            .x_sc_va = m4k_cold_args.x_sc_va,
            .desc_va = gx_sc.va,
            .active_eids_va = 0,
            .active_offs_va = 0,
            .sorted_pairs_va = m4k_cold_args.sorted_pairs_va,
            .out_va = gx_b.va,
            .max_active_u = m4k_pairs,
            .out_stride = K,
            .expert_mod = K,
            .x_src_div = 6,
            .out_f32 = 0,
            ._pad0 = 0,
        };
        const sw_2p = abi.Hix2Ds41ClampedSwigluArgs{
            .gate_va = m4k_out.va,
            .up_va = out_bk.va,
            .out_va = m4k_out.va,
            .n_rows = m4k_pairs,
            .inter_dim = mb_r,
            .in_stride = mb_r,
            .out_stride = mb_r,
            .limit = 7.0,
            .pad0 = 0,
        };
        const t_2ph4 = std.Io.Timestamp.now(io, .awake);
        for (0..3) |_| {
            try device.submitKernelEx(q, k.moe_gather_x, .{ m4k_pairs, 1, 1 }, .{ 256, 1, 1 }, 0, std.mem.asBytes(&gx_a), null, .{ .flush_doorbell = false });
            var u_off: u32 = 0;
            while (u_off < mb_ne) : (u_off += BATCH_E) {
                const u_cnt = @min(BATCH_E, mb_ne - u_off);
                const max_mb: u32 = if (u_off == 0) 50 else 4;
                const bdec = abi.Hix2V6DecodeBatchI8Args{
                    .desc_va = m4k_cold_args.desc_va,
                    .active_eids_va = m4k_cold_args.active_eids_va,
                    .out_i8_va = w_b_i8.va,
                    .r_total = mb_r,
                    .n_kt = K / 16,
                    .expert_mod = COLD_MOE_E,
                    .u_off = u_off,
                    .u_cnt = u_cnt,
                    ._pad0 = 0,
                };
                const pf2_w1 = abi.Hix2V6MoeTwoPassArgs{
                    .x_g_i8_va = gx_b.va,
                    .x_g_sc_va = gx_sc.va,
                    .w_batch_i8_va = w_b_i8.va,
                    .desc_va = m4k_cold_args.desc_va,
                    .active_eids_va = m4k_cold_args.active_eids_va,
                    .active_offs_va = m4k_cold_args.active_offs_va,
                    .sorted_pairs_va = m4k_cold_args.sorted_pairs_va,
                    .out_va = m4k_out.va,
                    .out_stride = mb_r,
                    .expert_mod = COLD_MOE_E,
                    .u_off = u_off,
                    .u_cnt = u_cnt,
                    .out_f32 = 0,
                    ._pad0 = 0,
                };
                var pf2_w3 = pf2_w1;
                pf2_w3.out_va = out_bk.va;
                try device.submitKernelEx(q, k.v6_decode_batch_i8_soa_u4, .{ mb_r / 16, ((K / 16) + 15) / 16, u_cnt }, .{ 128, 1, 1 }, 0, std.mem.asBytes(&bdec), null, .{ .flush_doorbell = false });
                try device.submitKernelEx(q, dir_k, .{ (mb_r + 63) / 64, max_mb, u_cnt }, .{ 128, 1, 1 }, 0, std.mem.asBytes(&pf2_w1), null, .{ .flush_doorbell = false });
                try device.submitKernelEx(q, k.v6_decode_batch_i8_soa_u4, .{ mb_r / 16, ((K / 16) + 15) / 16, u_cnt }, .{ 128, 1, 1 }, 0, std.mem.asBytes(&bdec), null, .{ .flush_doorbell = false });
                try device.submitKernelEx(q, dir_k, .{ (mb_r + 63) / 64, max_mb, u_cnt }, .{ 128, 1, 1 }, 0, std.mem.asBytes(&pf2_w3), null, .{ .flush_doorbell = false });
            }
            try device.submitKernelEx(q, k.clamped_swiglu, .{ (m4k_pairs * mb_r + 255) / 256, 1, 1 }, .{ 256, 1, 1 }, 0, std.mem.asBytes(&sw_2p), null, .{ .flush_doorbell = false });
            try device.submitBarrier(q, &.{}, sig);
            try device.waitSignal(q, sig, 10_000_000_000);
        }
        w13_2p_hot4_ms = @as(f64, @floatFromInt(t_2ph4.durationTo(std.Io.Timestamp.now(io, .awake)).nanoseconds)) / (1.0e6 * 3.0);
    }

    // Cold 4096-row twopass (5120x5120, cycling cold blobs)
    const m4k_x_f16 = try cold_arena.alloc(4096 * 24576 * 2, 256);
    const m4k_x_i8_big = try cold_arena.alloc(4096 * 24576, 256);
    const m4k_x_sc_big = try cold_arena.alloc(4096 * 4, 256);
    const m4k_out_5k = try cold_arena.alloc(4096 * 5120 * 2, 256);
    try cold_arena.zeroSlice(allocator, device, m4k_x_sc_big);
    var pf4k_args = pf_args;
    pf4k_args.x_q_va = m4k_x_i8.va;
    pf4k_args.x_sc_va = m4k_x_sc.va;
    pf4k_args.out_va = m4k_out_5k.va;
    pf4k_args.M = 4096;
    const t_tw4k = std.Io.Timestamp.now(io, .awake);
    for (0..3) |_| {
        for (0..6) |ci| {
            var da = dec_args;
            da.desc_va = cold_5k_args[ci].desc_va;
            try device.submitKernelEx(q, k.v6_decode_i8_nosoa, dec_grid, .{ 256, 1, 1 }, 0, std.mem.asBytes(&da), null, .{ .flush_doorbell = false });
            try device.submitKernelEx(q, k.v6_pf_nax_64x64, .{ (R + 63) / 64, 4096 / 64, 1 }, .{ 128, 1, 1 }, 0, std.mem.asBytes(&pf4k_args), null, .{ .flush_doorbell = false });
        }
        try device.submitBarrier(q, &.{}, sig);
        try device.waitSignal(q, sig, 10_000_000_000);
    }
    const tw4k_6x_ms = @as(f64, @floatFromInt(t_tw4k.durationTo(std.Io.Timestamp.now(io, .awake)).nanoseconds)) / (1.0e6 * 3.0);

    const t_tw4k_u4 = std.Io.Timestamp.now(io, .awake);
    for (0..3) |_| {
        for (0..6) |ci| {
            var da = dec_args;
            da.desc_va = cold_5k_args[ci].desc_va;
            try device.submitKernelEx(q, k.v6_decode_i8_soa_u4, .{ R / 16, ((K / 16) + 15) / 16, 1 }, .{ 128, 1, 1 }, 0, std.mem.asBytes(&da), null, .{ .flush_doorbell = false });
            try device.submitKernelEx(q, k.v6_pf_nax_64x64, .{ (R + 63) / 64, 4096 / 64, 1 }, .{ 128, 1, 1 }, 0, std.mem.asBytes(&pf4k_args), null, .{ .flush_doorbell = false });
        }
        try device.submitBarrier(q, &.{}, sig);
        try device.waitSignal(q, sig, 10_000_000_000);
    }
    const tw4k_6x_u4_ms = @as(f64, @floatFromInt(t_tw4k_u4.durationTo(std.Io.Timestamp.now(io, .awake)).nanoseconds)) / (1.0e6 * 3.0);

    // Measure m=4096 mhc_gates_p1+p2, router_p1+p2, and NAX dense_bf16_gemm (384x5120)
    const m4k_res_f32 = try cold_arena.alloc(4096 * 4 * 5120 * 4, 256);
    const m4k_mhc_fn = try cold_arena.alloc(24 * 20480 * 4, 256);
    const m4k_mhc_part = try cold_arena.alloc(4096 * 64 * 25 * 4, 256);
    const m4k_mhc_a = abi.Hix2Ds41MhcGatesSplitArgs{
        .res_va = m4k_res_f32.va,
        .fn_va = m4k_mhc_fn.va,
        .base_va = m4k_mhc_fn.va,
        .scale_va = m4k_mhc_fn.va,
        .part_va = m4k_mhc_part.va,
        .out_gates_va = m4k_x_sc_big.va,
        .m_tokens = 4096,
        .hidden = 5120,
        .n_chunks = 64,
        .sinkhorn_iters = 20,
        .hc_eps = 1e-6,
        .rms_eps = 1e-6,
        .res_is_f32 = 1,
        .pad0 = 0,
    };
    const t_mhc4k = std.Io.Timestamp.now(io, .awake);
    for (0..3) |_| {
        try device.submitKernelEx(q, k.mhc_gates_p1, .{ 4096, 64, 1 }, .{ 128, 1, 1 }, 0, std.mem.asBytes(&m4k_mhc_a), null, .{ .flush_doorbell = false });
        try device.submitKernelEx(q, k.mhc_gates_p2, .{ 4096, 1, 1 }, .{ 32, 1, 1 }, 0, std.mem.asBytes(&m4k_mhc_a), null, .{ .flush_doorbell = false });
        try device.submitBarrier(q, &.{}, sig);
        try device.waitSignal(q, sig, 10_000_000_000);
    }
    const mhc4k_ms = @as(f64, @floatFromInt(t_mhc4k.durationTo(std.Io.Timestamp.now(io, .awake)).nanoseconds)) / (1.0e6 * 3.0);

    var mhc4k_nax_ms: f64 = 0.0;
    if (k.mhc_gates_pf_nax != null and k.mhc_gates_pf_sq_p2 != null) {
        // Initialize deterministic small non-zero data for parity
        const mhc_x_h = try allocator.alloc(f32, 64 * 20480);
        defer allocator.free(mhc_x_h);
        for (mhc_x_h, 0..) |*v, idx| v.* = @as(f32, @floatFromInt(@as(i32, @intCast((idx * 13 + 7) % 31)) - 15)) * 0.05;
        const mhc_fn_h = try allocator.alloc(f32, 24 * 20480);
        defer allocator.free(mhc_fn_h);
        for (mhc_fn_h, 0..) |*v, idx| v.* = @as(f32, @floatFromInt(@as(i32, @intCast((idx * 7 + 3) % 29)) - 14)) * 0.02;
        try cold_arena.copyIn(device, .{ .va = m4k_res_f32.va, .offset = m4k_res_f32.offset, .size = mhc_x_h.len * 4 }, std.mem.sliceAsBytes(mhc_x_h));
        try cold_arena.copyIn(device, m4k_mhc_fn, std.mem.sliceAsBytes(mhc_fn_h));

        const mhc_ref_g = try cold_arena.alloc(64 * 24 * 4, 256);
        const mhc_got_g = try cold_arena.alloc(64 * 24 * 4, 256);
        var mhc_p_a = m4k_mhc_a;
        mhc_p_a.m_tokens = 64;
        mhc_p_a.out_gates_va = mhc_ref_g.va;
        try device.submitKernelEx(q, k.mhc_gates_p1, .{ 64, 64, 1 }, .{ 128, 1, 1 }, 0, std.mem.asBytes(&mhc_p_a), null, .{ .flush_doorbell = false });
        try device.submitKernelEx(q, k.mhc_gates_p2, .{ 64, 1, 1 }, .{ 32, 1, 1 }, 0, std.mem.asBytes(&mhc_p_a), null, .{ .flush_doorbell = false });
        mhc_p_a.out_gates_va = mhc_got_g.va;
        try device.submitKernelEx(q, k.mhc_gates_pf_nax.?, .{ 1, 4, 1 }, .{ 128, 1, 1 }, 0, std.mem.asBytes(&mhc_p_a), null, .{ .flush_doorbell = false });
        try device.submitKernelEx(q, k.mhc_gates_pf_sq_p2.?, .{ 64, 1, 1 }, .{ 256, 1, 1 }, 0, std.mem.asBytes(&mhc_p_a), null, .{ .flush_doorbell = false });
        try device.submitBarrier(q, &.{}, sig);
        try device.waitSignal(q, sig, 10_000_000_000);
        const mr_h = try allocator.alloc(f32, 64 * 24);
        defer allocator.free(mr_h);
        const mg_h = try allocator.alloc(f32, 64 * 24);
        defer allocator.free(mg_h);
        try cold_arena.copyOut(device, std.mem.sliceAsBytes(mr_h), mhc_ref_g);
        try cold_arena.copyOut(device, std.mem.sliceAsBytes(mg_h), mhc_got_g);
        var mhc_diff: f64 = 0.0;
        for (mr_h, mg_h) |rv, gv| {
            const d = @abs(@as(f64, rv) - @as(f64, gv));
            if (d > mhc_diff) mhc_diff = d;
        }
        if (mhc_diff > 5e-4) {
            try out.print("PARITY FAIL mhc_gates_pf_nax={e}\n", .{mhc_diff});
            return error.VerificationFailed;
        }

        const t_mhcn = std.Io.Timestamp.now(io, .awake);
        for (0..3) |_| {
            try device.submitKernelEx(q, k.mhc_gates_pf_nax.?, .{ 1, 4096 / 16, 1 }, .{ 128, 1, 1 }, 0, std.mem.asBytes(&m4k_mhc_a), null, .{ .flush_doorbell = false });
            try device.submitKernelEx(q, k.mhc_gates_pf_sq_p2.?, .{ 4096, 1, 1 }, .{ 256, 1, 1 }, 0, std.mem.asBytes(&m4k_mhc_a), null, .{ .flush_doorbell = false });
            try device.submitBarrier(q, &.{}, sig);
            try device.waitSignal(q, sig, 10_000_000_000);
        }
        mhc4k_nax_ms = @as(f64, @floatFromInt(t_mhcn.durationTo(std.Io.Timestamp.now(io, .awake)).nanoseconds)) / (1.0e6 * 3.0);
    }

    const rt4k_sc = try cold_arena.alloc(4096 * 384 * 4, 256);
    const rt4k_ch = try cold_arena.alloc(4096 * 384 * 4, 256);
    const rt4k_gw = try cold_arena.alloc(384 * 5120 * 2, 256);
    const rt4k_a = abi.Hix2Ds41RouterSplitArgs{
        .x_va = m4k_x_f16.va,
        .gate_w_va = rt4k_gw.va,
        .gate_bias_va = 0,
        .scores_va = rt4k_sc.va,
        .choices_va = rt4k_ch.va,
        .out_eids_va = m4k_eids.va,
        .out_weights_va = m4k_x_sc_big.va,
        .m_tokens = 4096,
        .hidden = 5120,
        .n_experts = 384,
        .top_k = 6,
        .w_is_bf16 = 1,
        .scoring_sqrtsoftplus = 1,
        .norm_topk_prob = 1,
        .routed_scaling_factor = 1.0,
    };
    const t_rt4k = std.Io.Timestamp.now(io, .awake);
    for (0..3) |_| {
        try device.submitKernelEx(q, k.router_p1, .{ (384 + 7) / 8, 4096, 1 }, .{ 256, 1, 1 }, 0, std.mem.asBytes(&rt4k_a), null, .{ .flush_doorbell = false });
        try device.submitKernelEx(q, k.router_p2, .{ 4096, 1, 1 }, .{ 256, 1, 1 }, 0, std.mem.asBytes(&rt4k_a), null, .{ .flush_doorbell = false });
        try device.submitBarrier(q, &.{}, sig);
        try device.waitSignal(q, sig, 10_000_000_000);
    }
    const rt4k_ms = @as(f64, @floatFromInt(t_rt4k.durationTo(std.Io.Timestamp.now(io, .awake)).nanoseconds)) / (1.0e6 * 3.0);

    var rt4k_nax_ms: f64 = 0.0;
    if (k.router_pf_nax != null and k.router_p2_raw != null) {
        // Parity check on 64 tokens with deterministic f16 x & bf16 gate_w
        const rx_h = try allocator.alloc(u16, 64 * 5120);
        defer allocator.free(rx_h);
        for (rx_h, 0..) |*v, idx| {
            const fv = @as(f32, @floatFromInt(@as(i32, @intCast((idx * 11 + 3) % 29)) - 14)) * 0.05;
            v.* = @bitCast(@as(f16, @floatCast(fv)));
        }
        const rw_h = try allocator.alloc(u16, 384 * 5120);
        defer allocator.free(rw_h);
        for (rw_h, 0..) |*v, idx| {
            const eid = idx / 5120;
            const kcol = idx % 5120;
            const rx_sign: f32 = if (((kcol * 11 + 3) % 29) >= 14) 1.0 else -1.0;
            const fv: f32 = rx_sign * @as(f32, @floatFromInt(eid + 1)) * 0.0005 +
                @as(f32, @floatFromInt(@as(i32, @intCast((idx * 17 + 5) % 31)) - 15)) * 0.01;
            v.* = @intCast(@as(u32, @bitCast(fv)) >> 16);
        }
        try cold_arena.copyIn(device, .{ .va = m4k_x_f16.va, .offset = m4k_x_f16.offset, .size = rx_h.len * 2 }, std.mem.sliceAsBytes(rx_h));
        try cold_arena.copyIn(device, rt4k_gw, std.mem.sliceAsBytes(rw_h));

        const rt_ref_ids = try cold_arena.alloc(64 * 6 * 4, 128);
        const rt_got_ids = try cold_arena.alloc(64 * 6 * 4, 128);
        const rt_ref_w = try cold_arena.alloc(64 * 6 * 4, 128);
        const rt_got_w = try cold_arena.alloc(64 * 6 * 4, 128);
        var rp_a = rt4k_a;
        rp_a.m_tokens = 64;
        rp_a.out_eids_va = rt_ref_ids.va;
        rp_a.out_weights_va = rt_ref_w.va;
        try device.submitKernelEx(q, k.router_p1, .{ 384 / 8, 64, 1 }, .{ 256, 1, 1 }, 0, std.mem.asBytes(&rp_a), null, .{ .flush_doorbell = false });
        try device.submitKernelEx(q, k.router_p2, .{ 64, 1, 1 }, .{ 256, 1, 1 }, 0, std.mem.asBytes(&rp_a), null, .{ .flush_doorbell = false });
        rp_a.out_eids_va = rt_got_ids.va;
        rp_a.out_weights_va = rt_got_w.va;
        try device.submitKernelEx(q, k.router_pf_nax.?, .{ 384 / 64, 64 / 64, 1 }, .{ 128, 1, 1 }, 0, std.mem.asBytes(&rp_a), null, .{ .flush_doorbell = false });
        try device.submitKernelEx(q, k.router_p2_raw.?, .{ 64, 1, 1 }, .{ 256, 1, 1 }, 0, std.mem.asBytes(&rp_a), null, .{ .flush_doorbell = false });
        try device.submitBarrier(q, &.{}, sig);
        try device.waitSignal(q, sig, 10_000_000_000);

        const ri_h = try allocator.alloc(i32, 64 * 6);
        defer allocator.free(ri_h);
        const gi_h = try allocator.alloc(i32, 64 * 6);
        defer allocator.free(gi_h);
        const rw2_h = try allocator.alloc(f32, 64 * 6);
        defer allocator.free(rw2_h);
        const gw2_h = try allocator.alloc(f32, 64 * 6);
        defer allocator.free(gw2_h);
        try cold_arena.copyOut(device, std.mem.sliceAsBytes(ri_h), rt_ref_ids);
        try cold_arena.copyOut(device, std.mem.sliceAsBytes(gi_h), rt_got_ids);
        try cold_arena.copyOut(device, std.mem.sliceAsBytes(rw2_h), rt_ref_w);
        try cold_arena.copyOut(device, std.mem.sliceAsBytes(gw2_h), rt_got_w);
        for (ri_h, gi_h, rw2_h, gw2_h) |re, ge, rwf, gwf| {
            if (re != ge or @abs(@as(f64, rwf) - @as(f64, gwf)) > 5e-4) {
                try out.print("PARITY FAIL router_pf_nax id={d} vs {d} w={e} vs {e}\n", .{ re, ge, rwf, gwf });
                return error.VerificationFailed;
            }
        }

        const t_rtn = std.Io.Timestamp.now(io, .awake);
        for (0..3) |_| {
            try device.submitKernelEx(q, k.router_pf_nax.?, .{ 384 / 64, 4096 / 64, 1 }, .{ 128, 1, 1 }, 0, std.mem.asBytes(&rt4k_a), null, .{ .flush_doorbell = false });
            try device.submitKernelEx(q, k.router_p2_raw.?, .{ 4096, 1, 1 }, .{ 256, 1, 1 }, 0, std.mem.asBytes(&rt4k_a), null, .{ .flush_doorbell = false });
            try device.submitBarrier(q, &.{}, sig);
            try device.waitSignal(q, sig, 10_000_000_000);
        }
        rt4k_nax_ms = @as(f64, @floatFromInt(t_rtn.durationTo(std.Io.Timestamp.now(io, .awake)).nanoseconds)) / (1.0e6 * 3.0);
    }

    // wo_a at m=4096 (8*1024x4096)
    const wo4k_xi8 = try cold_arena.alloc(4096 * 8 * 4096, 256);
    const wo4k_xsc = try cold_arena.alloc(4096 * 8 * 4, 256);
    const wo4k_out = try cold_arena.alloc(4096 * 8 * 1024 * 2, 256);
    var wo4k_args = wo6_args;
    wo4k_args.x_i8_va = wo4k_xi8.va;
    wo4k_args.x_sc_va = wo4k_xsc.va;
    wo4k_args.out_va = wo4k_out.va;
    wo4k_args.m_tokens = 4096;
    const t_wo4k = std.Io.Timestamp.now(io, .awake);
    for (0..3) |_| {
        try device.submitKernelEx(q, k.v6_wo_a_tg_nax_64x64, .{ 1024 / 64, 4096 / 64, 8 }, .{ 256, 1, 1 }, 0, std.mem.asBytes(&wo4k_args), null, .{ .flush_doorbell = false });
        try device.submitBarrier(q, &.{}, sig);
        try device.waitSignal(q, sig, 10_000_000_000);
    }
    const wo4k_ms = @as(f64, @floatFromInt(t_wo4k.durationTo(std.Io.Timestamp.now(io, .awake)).nanoseconds)) / (1.0e6 * 3.0);

    // Measure 3-launch Two-Pass wo_a parity (M=256) and m=4096 benchmark
    const wo_w_i8 = try cold_arena.alloc(8 * 1024 * 4096, 256);
    var wo4k_2p_ms: f64 = 0.0;
    if (k.fwht_quant_i8_grouped != null and k.v6_wo_a_pf_nax_64x64_2p != null) {
        const fw_grp_k = k.fwht_quant_i8_grouped.?;
        const wo_2p_k = k.v6_wo_a_pf_nax_64x64_2p.?;
        const wop_in_h = try allocator.alloc(u16, 256 * 8 * 4096);
        defer allocator.free(wop_in_h);
        for (wop_in_h, 0..) |*v, idx| {
            const x = @as(f32, @floatFromInt(@as(i32, @intCast((idx * 7 + 3) % 29)) - 14)) * 0.05;
            v.* = @bitCast(@as(f16, @floatCast(x)));
        }
        try cold_arena.copyIn(device, .{ .va = m4k_x_f16.va, .offset = m4k_x_f16.offset, .size = wop_in_h.len * 2 }, std.mem.sliceAsBytes(wop_in_h));
        var wo_fw_args = fw_args;
        wo_fw_args.x_va = m4k_x_f16.va;
        wo_fw_args.out_i8_va = wo4k_xi8.va;
        wo_fw_args.out_sc_va = wo4k_xsc.va;
        wo_fw_args.n_rows = 256 * 8;
        wo_fw_args.k_cols = 4096;
        wo_fw_args.expert_mod = 8;
        const wo_bdec = abi.Hix2V6DecodeBatchI8Args{
            .desc_va = wo_descs_d.va,
            .active_eids_va = 0,
            .out_i8_va = wo_w_i8.va,
            .r_total = 1024,
            .n_kt = 256,
            .expert_mod = 8,
            .u_off = 0,
            .u_cnt = 8,
            ._pad0 = 0,
        };
        const wo_2p_p = abi.Hix2V6MoeTwoPassArgs{
            .x_g_i8_va = wo4k_xi8.va,
            .x_g_sc_va = wo4k_xsc.va,
            .w_batch_i8_va = wo_w_i8.va,
            .desc_va = wo_descs_d.va,
            .active_eids_va = 0,
            .active_offs_va = 0,
            .sorted_pairs_va = 0,
            .out_va = wo_out.va,
            .out_stride = 8 * 1024,
            .expert_mod = 8,
            .u_off = 256,
            .u_cnt = 8,
            .out_f32 = 0,
            ._pad0 = 0,
        };
        var wo_ref_args = wo4k_args;
        wo_ref_args.m_tokens = 256;
        wo_ref_args.out_va = wo4k_out.va;
        try device.submitKernelEx(q, k.fwht_quant_i8, .{ 256 * 8, 1, 1 }, .{ 256, 1, 1 }, 0, std.mem.asBytes(&wo_fw_args), null, .{ .flush_doorbell = false });
        try device.submitKernelEx(q, k.v6_wo_a_tg_nax_64x64, .{ 1024 / 64, 256 / 64, 8 }, .{ 256, 1, 1 }, 0, std.mem.asBytes(&wo_ref_args), null, .{ .flush_doorbell = false });
        try device.submitBarrier(q, &.{}, sig);
        try device.waitSignal(q, sig, 10_000_000_000);
        try device.submitKernelEx(q, fw_grp_k, .{ 256 * 8, 1, 1 }, .{ 256, 1, 1 }, 0, std.mem.asBytes(&wo_fw_args), null, .{ .flush_doorbell = false });
        try device.submitKernelEx(q, k.v6_decode_batch_i8_soa_u4, .{ 1024 / 16, 256 / 16, 8 }, .{ 128, 1, 1 }, 0, std.mem.asBytes(&wo_bdec), null, .{ .flush_doorbell = false });
        try device.submitKernelEx(q, wo_2p_k, .{ 1024 / 64, 256 / 64, 8 }, .{ 128, 1, 1 }, 0, std.mem.asBytes(&wo_2p_p), null, .{ .flush_doorbell = false });
        try device.submitBarrier(q, &.{}, sig);
        try device.waitSignal(q, sig, 10_000_000_000);
        const wop_ref_h = try allocator.alloc(u16, 256 * 8 * 1024);
        defer allocator.free(wop_ref_h);
        const wop_got_h = try allocator.alloc(u16, 256 * 8 * 1024);
        defer allocator.free(wop_got_h);
        try cold_arena.copyOut(device, std.mem.sliceAsBytes(wop_ref_h), .{ .va = wo4k_out.va, .offset = wo4k_out.offset, .size = wop_ref_h.len * 2 });
        try arena.copyOut(device, std.mem.sliceAsBytes(wop_got_h), .{ .va = wo_out.va, .offset = wo_out.offset, .size = wop_got_h.len * 2 });
        var wop_diff: f64 = 0.0;
        for (wop_ref_h, wop_got_h) |rv, gv| {
            const d = @abs(util.common.f16BitsToF64(rv) - util.common.f16BitsToF64(gv));
            if (d > wop_diff) wop_diff = d;
        }
        if (wop_diff > 5e-3) {
            try out.print("PARITY FAIL wo_a_2p={e}\n", .{wop_diff});
            return error.VerificationFailed;
        }

        var wo4k_fw = wo_fw_args;
        wo4k_fw.n_rows = 4096 * 8;
        var wo4k_2p = wo_2p_p;
        wo4k_2p.out_va = wo4k_out.va;
        wo4k_2p.u_off = 4096;
        try device.submitKernelEx(q, fw_grp_k, .{ 4096 * 8, 1, 1 }, .{ 256, 1, 1 }, 0, std.mem.asBytes(&wo4k_fw), null, .{ .flush_doorbell = false });
        try device.submitKernelEx(q, k.v6_decode_batch_i8_soa_u4, .{ 1024 / 16, 256 / 16, 8 }, .{ 128, 1, 1 }, 0, std.mem.asBytes(&wo_bdec), null, .{ .flush_doorbell = false });
        try device.submitKernelEx(q, wo_2p_k, .{ 1024 / 64, 4096 / 64, 8 }, .{ 128, 1, 1 }, 0, std.mem.asBytes(&wo4k_2p), null, .{ .flush_doorbell = false });
        try device.submitBarrier(q, &.{}, sig);
        try device.waitSignal(q, sig, 10_000_000_000);
        const t_wo4k_2p = std.Io.Timestamp.now(io, .awake);
        for (0..3) |_| {
            try device.submitKernelEx(q, fw_grp_k, .{ 4096 * 8, 1, 1 }, .{ 256, 1, 1 }, 0, std.mem.asBytes(&wo4k_fw), null, .{ .flush_doorbell = false });
            try device.submitKernelEx(q, k.v6_decode_batch_i8_soa_u4, .{ 1024 / 16, 256 / 16, 8 }, .{ 128, 1, 1 }, 0, std.mem.asBytes(&wo_bdec), null, .{ .flush_doorbell = false });
            try device.submitKernelEx(q, wo_2p_k, .{ 1024 / 64, 4096 / 64, 8 }, .{ 128, 1, 1 }, 0, std.mem.asBytes(&wo4k_2p), null, .{ .flush_doorbell = false });
            try device.submitBarrier(q, &.{}, sig);
            try device.waitSignal(q, sig, 10_000_000_000);
        }
        wo4k_2p_ms = @as(f64, @floatFromInt(t_wo4k_2p.durationTo(std.Io.Timestamp.now(io, .awake)).nanoseconds)) / (1.0e6 * 3.0);
    }

    // fwht_quant at 4096 rows and 24576 rows
    var fw4k_args = fw_args;
    fw4k_args.x_va = m4k_x_f16.va;
    fw4k_args.out_i8_va = m4k_x_i8_big.va;
    fw4k_args.out_sc_va = m4k_x_sc_big.va;
    fw4k_args.n_rows = 4096;
    const t_fw4k = std.Io.Timestamp.now(io, .awake);
    for (0..3) |_| {
        try device.submitKernelEx(q, k.fwht_quant_i8, .{ 4096, 1, 1 }, .{ 256, 1, 1 }, 0, std.mem.asBytes(&fw4k_args), null, .{ .flush_doorbell = false });
        try device.submitBarrier(q, &.{}, sig);
        try device.waitSignal(q, sig, 10_000_000_000);
    }
    const fw4k_ms = @as(f64, @floatFromInt(t_fw4k.durationTo(std.Io.Timestamp.now(io, .awake)).nanoseconds)) / (1.0e6 * 3.0);

    var fw24k_args = fw4k_args;
    fw24k_args.n_rows = 24576;
    const t_fw24k = std.Io.Timestamp.now(io, .awake);
    for (0..3) |_| {
        try device.submitKernelEx(q, k.fwht_quant_i8, .{ 24576, 1, 1 }, .{ 256, 1, 1 }, 0, std.mem.asBytes(&fw24k_args), null, .{ .flush_doorbell = false });
        try device.submitBarrier(q, &.{}, sig);
        try device.waitSignal(q, sig, 10_000_000_000);
    }
    const fw24k_ms = @as(f64, @floatFromInt(t_fw24k.durationTo(std.Io.Timestamp.now(io, .awake)).nanoseconds)) / (1.0e6 * 3.0);

    // sparse_mla_mqa(4096), indexer_score_nax(4096 x 4K kv), indexer_topk(4096 x 4K kv)
    const m4k_q_mla = try cold_arena.alloc(4096 * 64 * 512 * 2, 256);
    const m4k_kv_mla = try cold_arena.alloc(4096 * 512 * 2, 256);
    const m4k_o_mla = try cold_arena.alloc(4096 * 64 * 512 * 2, 256);
    var mqa_pf4k_ms: f64 = 0.0;
    if (k.sparse_mla_mqa_nax) |mqa_k| {
        const mqa4k = abi.Hix2Ds41SparseMlaMqaArgs{
            .q_va = m4k_q_mla.va,
            .window_va = m4k_kv_mla.va,
            .recent_kv_va = m4k_kv_mla.va,
            .main_kv_va = m4k_kv_mla.va,
            .selected_va = sel_mla.va,
            .sink_va = sink_mla.va,
            .out_va = m4k_o_mla.va,
            .partial_o_va = m4k_o_mla.va,
            .partial_lse_va = m4k_x_sc_big.va,
            .m_tokens = 4096,
            .start_pos = 0,
            .n_heads = 64,
            .head_dim = 512,
            .window_cap = 128,
            .ratio = 2,
            .selected_k = 512,
            .selected_stride = 512,
            .prefill_kv_len = 4096,
            .split_k = 1,
            .scale = 0.044194,
            .pad0 = 0,
        };
        const t_mqa4k = std.Io.Timestamp.now(io, .awake);
        for (0..3) |_| {
            try device.submitKernelEx(q, mqa_k, .{ 2, 4096, 1 }, .{ 256, 1, 1 }, 0, std.mem.asBytes(&mqa4k), null, .{ .flush_doorbell = false });
            try device.submitBarrier(q, &.{}, sig);
            try device.waitSignal(q, sig, 10_000_000_000);
        }
        mqa_pf4k_ms = @as(f64, @floatFromInt(t_mqa4k.durationTo(std.Io.Timestamp.now(io, .awake)).nanoseconds)) / (1.0e6 * 3.0);
    }

    const idx4k_kv: u32 = 4096;
    const idx4k_sc = try cold_arena.alloc(@as(usize, 4096) * idx4k_kv * 4, 256);
    const idx4k_out = try cold_arena.alloc(4096 * 512 * 4, 256);
    const idx4k_cand = try cold_arena.alloc(@as(usize, 4096) * idx4k_kv, 256);
    const idx4k_args = abi.Hix2Ds41IndexerScoreArgs{
        .q_idx_va = m4k_q_mla.va,
        .weights_va = m4k_x_f16.va,
        .k_idx_va = m4k_kv_mla.va,
        .cand_mask_va = 0,
        .out_scores_va = idx4k_sc.va,
        .m_tokens = 4096,
        .kv_len = idx4k_kv,
        .max_kv_stride = idx4k_kv,
        .n_heads = 32,
        .head_dim = 128,
        .use_cand_mask = 0,
        .start_pos = 4095,
        .ratio = 2,
        .weight_scale = 1.0 / 64.0,
        .pad0 = 0,
    };
    const t_ix4k = std.Io.Timestamp.now(io, .awake);
    for (0..3) |_| {
        try device.submitKernelEx(q, k.indexer_score_nax, .{ (idx4k_kv + 31) / 32, 4096 / 32, 1 }, .{ 256, 1, 1 }, 0, std.mem.asBytes(&idx4k_args), null, .{ .flush_doorbell = false });
        try device.submitBarrier(q, &.{}, sig);
        try device.waitSignal(q, sig, 10_000_000_000);
    }
    const ix4k_ms = @as(f64, @floatFromInt(t_ix4k.durationTo(std.Io.Timestamp.now(io, .awake)).nanoseconds)) / (1.0e6 * 3.0);

    const tk4k_args = abi.Hix2Ds41IndexerTopkArgs{
        .scores_va = idx4k_sc.va,
        .out_indices_va = idx4k_out.va,
        .out_cand_va = idx4k_cand.va,
        .m_tokens = 4096,
        .score_stride = idx4k_kv,
        .start_pos = 4095,
        .ratio = 2,
        .fixed_kv_len = idx4k_kv,
        .topk = 512,
        .candidate_blocks = 2048,
        .block_size = 8,
    };
    const t_tk4k = std.Io.Timestamp.now(io, .awake);
    for (0..3) |_| {
        try device.submitKernelEx(q, k.indexer_topk, .{ 4096, 1, 1 }, .{ 256, 1, 1 }, 0, std.mem.asBytes(&tk4k_args), null, .{ .flush_doorbell = false });
        try device.submitBarrier(q, &.{}, sig);
        try device.waitSignal(q, sig, 10_000_000_000);
    }
    const tk4k_ms = @as(f64, @floatFromInt(t_tk4k.durationTo(std.Io.Timestamp.now(io, .awake)).nanoseconds)) / (1.0e6 * 3.0);

    try out.print(
        "[dsv41-kernel-bench] 5120x5120 dsv41-v6.2 (blob={d:.2} MiB):\n" ++
            "  gemv_m1_dsv41 (sk8):   {d:.3} ms ({d:.1} GB/s)\n" ++
            "  gemv_m1_dsv41 (sk16):  {d:.3} ms ({d:.1} GB/s) | dsv41_sk16={d:.3} ms ({d:.1} GB/s) | c32_h4={d:.3} ms ({d:.1} GB/s)\n" ++
            "  gemv_m6_dsv41 (6x vs m8): {d:.3} ms vs {d:.3} ms | dsv41_m8={d:.3} ms\n" ++
            "  gemv_m1_plain8_soa:    {d:.3} ms ({d:.1} GB/s)\n" ++
            "  lm_head_bf16 (m1/m6):  {d:.3} ms ({d:.1} GB/s) | m6_batched={d:.3} ms\n" ++
            "  fwht_quant_m1:         {d:.4} ms\n",
        .{
            @as(f64, @floatFromInt(synth.blob.len)) / (1024.0 * 1024.0),
            gemv_ms,
            bw_gbs,
            sk16_ms,
            sk16_bw,
            d41_sk16_ms,
            (@as(f64, @floatFromInt(synth.blob.len)) / 1.0e9) / (d41_sk16_ms * 1.0e-3),
            d41_c32h4_ms,
            (@as(f64, @floatFromInt(synth.blob.len)) / 1.0e9) / (d41_c32h4_ms * 1.0e-3),
            sk16_6x_ms,
            sk16_m6_ms,
            d41_m6_ms,
            p8_ms,
            p8_bw,
            lm_ms,
            lm_gb / (lm_ms * 1.0e-3),
            lm6_ms,
            fw_ms,
        },
    );
    try out.print(
        "  sparse_mla (640k):     m1={d:.3} vs mqa_sp16={d:.3} i8={d:.3} | m6={d:.3} vs mqa_sp8={d:.3} i8={d:.3} | m{d}={d:.3} vs mqa={d:.3} i8_64h={d:.3} ms\n" ++
            "  wo_a_batched (8x1kx4k): m6_sk16={d:.3} ms | pf_m{d}_tgnax={d:.3} ms\n" ++
            "  twopass_nax_m{d}:     {d:.3} ms ({d:.2} TFLOP/s) [p1={d:.3} ms + p2_64x32={d:.3} ms | p2_64x64={d:.3} ms ({d:.2} TF)]\n" ++
            "  fused_tgnax_m{d}:      {d:.3} ms ({d:.2} TFLOP/s)\n",
        .{
            mla_ms,
            mqa_m1_ms,
            mqa_i8_m1_ms,
            mla6_ms,
            mqa_m6_ms,
            mqa_i8_m6_ms,
            M_PF,
            mla_pf_ms,
            mqa_pf_ms,
            mqa_i8_pf_ms,
            wo6_ms,
            M_PF,
            wopf_ms,
            M_PF,
            pf_ms,
            tflops,
            p1_ms,
            p2_ms,
            p2_64_ms,
            p2_64_tflops,
            M_PF,
            tg_ms,
            tg_tflops,
        },
    );
    try out.print(
        "  moe_m1024_384x2304x5k: simt={d:.2} ms vs tg_nax={d:.2} ms (bm64={d:.2}) | mxfp4_moe_32x128={d:.2} ms | 16x128={d:.2} ms\n" ++
            "  verify_moe_m6 (36p):   {d:.3} ms | dsv41_sk16={d:.3} ms | bucketed_lds_u4={d:.3} ms\n" ++
            "  mtp_mxfp8_m5 (5k):     gemv={d:.3} ms vs gemm_nax={d:.3} ms | m1_gemv={d:.3} ms | markov_5x={d:.3} ms\n" ++
            "  mxfp_pf_nax_m{d} (5k): mxfp8={d:.3} ms ({d:.2} TF) | mxfp4={d:.3} ms ({d:.2} TF) | m1_fp4={d:.3} ms\n",
        .{
            mb1_ms,
            mb2_ms,
            mb2_bm64_ms,
            mx4_moe_ms,
            mx4_moe16_ms,
            vm6_ms,
            vm6_d41_ms,
            vm6_u4_ms,
            mx8_gv_ms,
            mx8_gm_ms,
            mx8_gv1_ms,
            mk5_ms,
            M_PF,
            mx8_pf_ms,
            mx8_pf_tf,
            mx4_pf_ms,
            mx4_pf_tf,
            mx4_gv1_ms,
        },
    );
    try out.print(
        "  indexer_32k_m1:        1w={d:.3} ms vs b8_sharedQ={d:.3} ms | m1_nax={d:.3} ms | pf_m64={d:.2} ms vs nax={d:.2} ms | bm32={d:.2} ms\n" ++
            "  sparse_mla_mqa8:       m1(64h)={d:.3} ms | m256(64h)={d:.3}->{d:.3} ms | m256(8h)={d:.3}->{d:.3} ms\n" ++
            "  mhc_gates_m1 (24x20K): 1tg={d:.4} ms vs split64={d:.4} ms | r25={d:.4} ms\n" ++
            "  router_m1 (384x5120):  1tg={d:.4} ms vs split48={d:.4} ms\n",
        .{
            ix1_ms,
            ix8_ms,
            ix_m1_nax_ms,
            ix64_ms,
            ix64_nax_ms,
            ix64_bm32_ms,
            mla_mqa_m1_ms,
            mla_pf_base_ms,
            mla_pf_mqa_ms,
            mla_pf8_base_ms,
            mla_pf8_mqa_ms,
            mhc1_ms,
            mhc2_ms,
            mhc_r25_ms,
            rt1_ms,
            rt2_ms,
        },
    );
    try out.print(
        "  indexer_topk_256k:     cand={d:.3} ms | mask={d:.3} ms | w6_cand={d:.3} w6_mask={d:.3} w6_16k={d:.3}\n" ++
            "  indexer_i8_32k:        m1={d:.3}ms crows_16k={d:.3}ms | pf64={d:.2}ms\n" ++
            "  m1_moe_6p (6x2304x5k): sk16={d:.3} ms | c32_h4={d:.3} ms | soa_s16={d:.3} ms\n" ++
            "  moe_m4096_bm64:        {d:.2} ms | sim_40L_m1: old={d:.2} ms vs new={d:.2} ms\n",
        .{
            tk_cand_ms,
            tk_mask_ms,
            tk_w6_cand_ms,
            tk_w6_mask_ms,
            tk_w6_crows_ms,
            ix_i8_m1_ms,
            ix_i8_m1_crows_ms,
            ix_i8_pf64_ms,
            m1_moe_ms,
            m1_c32h4_ms,
            m1_s16_ms,
            m4k_bm64_ms,
            sim_old_ms,
            sim_new_ms,
        },
    );
    try out.print(
        "  COLD_512MB_m1 (5k):    sk16={d:.3}ms ({d:.1} GB/s) | sk16_h4={d:.3}ms ({d:.1} GB/s) | soa_c32={d:.3}ms ({d:.1} GB/s) | soa_c32_r2={d:.3}ms ({d:.1} GB/s) | c32_h4={d:.3}ms ({d:.1} GB/s) | fp4={d:.3}ms ({d:.1} GB/s)\n",
        .{
            cold_sk16_ms,
            (@as(f64, @floatFromInt(synth.blob.len)) / 1.0e9) / (cold_sk16_ms * 1.0e-3),
            cold_sk16_h4_ms,
            (@as(f64, @floatFromInt(synth.blob.len)) / 1.0e9) / (cold_sk16_h4_ms * 1.0e-3),
            cold_soa_c32_ms,
            (@as(f64, @floatFromInt(synth.blob.len)) / 1.0e9) / (cold_soa_c32_ms * 1.0e-3),
            cold_soa_c32_r2_ms,
            (@as(f64, @floatFromInt(synth.blob.len)) / 1.0e9) / (cold_soa_c32_r2_ms * 1.0e-3),
            cold_c32_h4_ms,
            (@as(f64, @floatFromInt(synth.blob.len)) / 1.0e9) / (cold_c32_h4_ms * 1.0e-3),
            cold_fp4_ms,
            (@as(f64, @floatFromInt(K * (K / 2) + K * (K / 32))) / 1.0e9) / (cold_fp4_ms * 1.0e-3),
        },
    );
    try out.print(
        "  COLD_PLAIN8_m1 (5k):   sk16_h4={d:.3}ms ({d:.1} GB/s) | soa_u4={d:.3}ms ({d:.1} GB/s) | soa_mlp={d:.3}ms ({d:.1} GB/s) | p8_r4={d:.3}ms ({d:.1} GB/s)\n" ++
            "  COLD_MOE_m6 (6x2304):  sk16={d:.3}ms | sk16_h4={d:.3}ms | c32_h4={d:.3}ms | soa_mlp={d:.3}ms | soa_c32={d:.3}ms | r2={d:.3}ms | soa6_c32={d:.3}ms h4={d:.3}ms w13={d:.3}ms\n",
        .{
            cold_p8_h4_ms,
            (@as(f64, @floatFromInt(synth_p8.blob.len)) / 1.0e9) / (cold_p8_h4_ms * 1.0e-3),
            cold_p8_u4_ms,
            (@as(f64, @floatFromInt(synth_p8.blob.len)) / 1.0e9) / (cold_p8_u4_ms * 1.0e-3),
            cold_p8_mlp_ms,
            (@as(f64, @floatFromInt(synth_p8.blob.len)) / 1.0e9) / (cold_p8_mlp_ms * 1.0e-3),
            cold_p8_r4_ms,
            (@as(f64, @floatFromInt(synth_p8.blob.len)) / 1.0e9) / (cold_p8_r4_ms * 1.0e-3),
            cold_m6_sk16_ms,
            cold_m6_sk16h4_ms,
            cold_m6_c32h4_ms,
            cold_m6_soa_mlp_ms,
            cold_m6_soa_c32_ms,
            cold_m6_soa_c32r2_ms,
            m6_soa_c32_ms,
            m6_soa_h4_ms,
            m6_w13_fus_ms,
        },
    );
    try out.print(
        "  COLD_SOA_HI2_m1 (cid6): sk16_h4={d:.3}ms ({d:.1} GB/s) | c32_h4={d:.3}ms ({d:.1} GB/s) | soa_mlp={d:.3}ms ({d:.1} GB/s) | soa_c32={d:.3}ms ({d:.1} GB/s) | soa_r2={d:.3}ms ({d:.1} GB/s) | soa_s16={d:.3}ms ({d:.1} GB/s) | soa_shfl={d:.3}ms ({d:.1} GB/s) | soa_h4={d:.3}ms ({d:.1} GB/s)\n",
        .{
            cold_soa_h4_ms,
            (@as(f64, @floatFromInt(synth_soa_hi2.blob.len)) / 1.0e9) / (cold_soa_h4_ms * 1.0e-3),
            cold_soa_c32h4_ms,
            (@as(f64, @floatFromInt(synth_soa_hi2.blob.len)) / 1.0e9) / (cold_soa_c32h4_ms * 1.0e-3),
            cold_soa_mlp_hi2_ms,
            (@as(f64, @floatFromInt(synth_soa_hi2.blob.len)) / 1.0e9) / (cold_soa_mlp_hi2_ms * 1.0e-3),
            cold_soa_c32_hi2_ms,
            (@as(f64, @floatFromInt(synth_soa_hi2.blob.len)) / 1.0e9) / (cold_soa_c32_hi2_ms * 1.0e-3),
            cold_soa_c32_r2_hi2_ms,
            (@as(f64, @floatFromInt(synth_soa_hi2.blob.len)) / 1.0e9) / (cold_soa_c32_r2_hi2_ms * 1.0e-3),
            cold_soa_s16_ms,
            (@as(f64, @floatFromInt(synth_soa_hi2.blob.len)) / 1.0e9) / (cold_soa_s16_ms * 1.0e-3),
            cold_soa_shfl_ms,
            (@as(f64, @floatFromInt(synth_soa_hi2.blob.len)) / 1.0e9) / (cold_soa_shfl_ms * 1.0e-3),
            cold_soa_fp16_ms,
            (@as(f64, @floatFromInt(synth_soa_hi2.blob.len)) / 1.0e9) / (cold_soa_fp16_ms * 1.0e-3),
        },
    );
    try out.print(
        "  W6_COAL (m1):          soa_coal={d:.3}ms ({d:.1} GB/s) | qkv: h4={d:.3}ms coal={d:.3}ms | m1_w13: sw={d:.3}ms coal={d:.3}ms\n",
        .{
            w6_soa_coal_ms,
            if (w6_soa_coal_ms > 0.0) (@as(f64, @floatFromInt(synth_soa_hi2.blob.len)) / 1.0e9) / (w6_soa_coal_ms * 1.0e-3) else 0.0,
            w6_qkv_h4_ms,
            w6_qkv_coal_ms,
            m6_w13_fus_ms,
            w6_m1_w13_ms,
        },
    );
    try out.print(
        "  PREFILL_4K_MOE (ms):   unif_bm64={d:.2} bk128={d:.2} | skew_bm64={d:.2} bk128={d:.2} z4={d:.2} | w2_bm64={d:.2} z4={d:.2} | w13_unif: sep={d:.2} fus={d:.2} | w13_hot4: sep={d:.2} fus_z8={d:.2} chk={d:.2} chk_soa={d:.2} shfl={d:.2} d2p={d:.2}\n" ++
            "  PREFILL_4K_OVHD (ms):  fw4k={d:.2} | fw24k={d:.2} | bkt={d:.2} | swiglu={d:.2} | tw6x={d:.2} | mhc4k={d:.2} mhc_nax={d:.2} | rt4k={d:.2} rt_nax={d:.2} | wo_2p={d:.2} | mqa={d:.2} | idx_sc={d:.2} | idx_tk={d:.2}\n",
        .{
            m4k_cold_moe_ms,
            m4k_bk128_ms,
            skew_bm64_ms,
            skew_bk128_ms,
            skew_bkz4_ms,
            w2_bm64_ms,
            w2_bkz4_ms,
            w13_sep_unif_ms,
            w13_fus_unif_ms,
            w13_sep_hot4_ms,
            w13_fus_hot4_ms,
            w13_chunk_hot4_ms,
            w13_chk_soa_ms,
            w13_shfl_hot4_ms,
            w13_2p_hot4_ms,
            fw4k_ms,
            fw24k_ms,
            moe_bkt_4k_ms,
            moe_swiglu_4k_ms,
            tw4k_6x_u4_ms,
            mhc4k_ms,
            mhc4k_nax_ms,
            rt4k_ms,
            rt4k_nax_ms,
            wo4k_2p_ms,
            mqa_pf4k_ms,
            ix4k_ms,
            tk4k_ms,
        },
    );

    // Wave 5 Gate 0 Roofline Profile: real Engram NVMe pread + 3-stage DSpark (b=5) breakdown
    {
        @setEvalBranchQuota(10_000);
        var eng_m1_ms: f64 = 0.0;
        var eng_m6_ms: f64 = 0.0;
        var eng_m4k_ms: f64 = 0.0;
        const dir_opt: ?st_dir_mod.SafetensorsDir = st_dir_mod.SafetensorsDir.open(allocator, "/Users/kletorch/models/DeepSeek-V4.1-Flash-1214-HI2-2.8-M5U-qad") catch null;
        if (dir_opt) |dir_val| {
            var dir = dir_val;
            defer dir.deinit();
            var nvme = engram_mod.EngramNvmeStore.init(allocator);
            defer nvme.deinit();
            var ok_eng = true;
            const lids = [_]u32{ 1, 14 };
            var nb: [128]u8 = undefined;
            for (lids, 0..) |lid, ei| {
                const wn = try std.fmt.bufPrint(&nb, "layers.{d}.engram.embed.weight", .{lid});
                var w_loc = (try dir.getTensorLocation(allocator, wn)) orelse {
                    ok_eng = false;
                    break;
                };
                defer w_loc.deinit(allocator);
                const sn = try std.fmt.bufPrint(&nb, "layers.{d}.engram.embed.scale", .{lid});
                var s_loc = (try dir.getTensorLocation(allocator, sn)) orelse {
                    ok_eng = false;
                    break;
                };
                defer s_loc.deinit(allocator);
                try nvme.registerLayerTable(ei, w_loc.shard_path, w_loc.file_offset, s_loc.shard_path, s_loc.file_offset, @intCast(w_loc.shape[0]), @intCast(w_loc.shape[1]), @intCast(s_loc.shape[1]));
            }
            if (ok_eng) {
                const max_r: usize = 4096 * 24;
                const rids = try allocator.alloc(u64, max_r);
                defer allocator.free(rids);
                const rq = try allocator.alloc(u8, max_r * 256);
                defer allocator.free(rq);
                const rsc = try allocator.alloc(u8, max_r * 8);
                defer allocator.free(rsc);
                var salt: u32 = 0x55AA_1234;
                const fillIds = struct {
                    fn go(out_r: []u64, s_seed: *u32, lim: u64) void {
                        for (out_r) |*rv| {
                            const r = xs32(s_seed);
                            rv.* = (@as(u64, r) *% 2654435761) % lim;
                        }
                    }
                }.go;
                // Warm thread pool once
                fillIds(rids[0..24], &salt, nvme.tables[0].?.total_rows);
                try nvme.gatherRows(0, rids[0..24], rq[0 .. 24 * 256], rsc[0 .. 24 * 8]);

                const m1_steps: usize = 8;
                const t_em1 = std.Io.Timestamp.now(io, .awake);
                for (0..m1_steps) |_| {
                    for (0..2) |ei| {
                        fillIds(rids[0..24], &salt, nvme.tables[ei].?.total_rows);
                        try nvme.gatherRows(ei, rids[0..24], rq[0 .. 24 * 256], rsc[0 .. 24 * 8]);
                    }
                }
                eng_m1_ms = @as(f64, @floatFromInt(t_em1.durationTo(std.Io.Timestamp.now(io, .awake)).nanoseconds)) / (1.0e6 * @as(f64, @floatFromInt(m1_steps)));

                const m6_steps: usize = 4;
                const t_em6 = std.Io.Timestamp.now(io, .awake);
                for (0..m6_steps) |_| {
                    for (0..2) |ei| {
                        fillIds(rids[0 .. 6 * 24], &salt, nvme.tables[ei].?.total_rows);
                        try nvme.gatherRows(ei, rids[0 .. 6 * 24], rq[0 .. 6 * 24 * 256], rsc[0 .. 6 * 24 * 8]);
                    }
                }
                eng_m6_ms = @as(f64, @floatFromInt(t_em6.durationTo(std.Io.Timestamp.now(io, .awake)).nanoseconds)) / (1.0e6 * @as(f64, @floatFromInt(m6_steps)));

                const t_em4k = std.Io.Timestamp.now(io, .awake);
                for (0..2) |ei| {
                    fillIds(rids, &salt, nvme.tables[ei].?.total_rows);
                    try nvme.gatherRows(ei, rids, rq, rsc);
                }
                eng_m4k_ms = @as(f64, @floatFromInt(t_em4k.durationTo(std.Io.Timestamp.now(io, .awake)).nanoseconds)) / 1.0e6;
            }
        }

        // DSpark 3-stage b=5 GPU breakdown (realistic dims: wq_b=32768x1280, wqa=1280x5120, wkv=576x5120, wo_b=5120x1024, sh=2048x5120, moe=128x1280x5120 tk=3)
        const d5_in = try arena.alloc(5 * 8192 * 2, 256);
        const d5_out = try arena.alloc(5 * 32768 * 2, 256);
        const d5_win = try arena.alloc(128 * 512 * 2, 256);
        const d5_dkv = try arena.alloc(5 * 512 * 2, 256);
        const d5_wq = try arena.alloc(32768 * 1280, 256);
        const d5_wqs = try arena.alloc(32768 * (1280 / 32), 256);
        const d5_woain = try arena.alloc(5 * 4096 * 2, 256);
        const d5_woao = try arena.alloc(5 * 1024 * 2, 256);
        const d5_mk_e = try arena.alloc(5 * 256 * 2, 256);
        const d5_conf_o = try arena.alloc(64, 64);

        const mkMxfp8 = struct {
            fn a(ava: u64, qva: u64, sva: u64, cva: u64, m: u32, nr: u32, kc: u32) abi.Hix2Mxfp8GemmArgs {
                return .{
                    .a_va = ava,
                    .a_scale_va = 0,
                    .b_q_va = qva,
                    .b_scale_va = sva,
                    .c_va = cva,
                    .m_tokens = m,
                    .n_rows = nr,
                    .k_cols = kc,
                    .ldc = nr,
                    .group_size = 32,
                    .scale_mode = abi.HIX2_MXFP_SCALE_UE8M0_32,
                    .a_scale_k_groups = 0,
                    .out_f32 = 0,
                    .use_slc = 0,
                    .layout_flags = abi.HIX2_MXFP_LAYOUT_N_MAJOR | abi.HIX2_MXFP_LAYOUT_SCALE_2D32,
                };
            }
        }.a;

        const wkv1_a = mkMxfp8(d5_in.va, mxfp_q.va, mxfp_sc.va, d5_out.va, 1, 576, K);
        const wqa_a = mkMxfp8(d5_in.va, mxfp_q.va, mxfp_sc.va, d5_out.va, 5, 1280, K);
        const wqb_a = mkMxfp8(d5_in.va, d5_wq.va, d5_wqs.va, d5_out.va, 5, 32768, 1280);
        const wkv5_a = mkMxfp8(d5_in.va, mxfp_q.va, mxfp_sc.va, d5_out.va, 5, 576, K);
        const woa_a = mkMxfp8(d5_woain.va, mxfp_q.va, mxfp_sc.va, d5_woao.va, 5, 1024, 4096);
        const wob_a = mkMxfp8(d5_in.va, mxfp_q.va, mxfp_sc.va, d5_out.va, 5, K, 1024);
        const sh13_a = mkMxfp8(d5_in.va, mxfp_q.va, mxfp_sc.va, d5_out.va, 5, 2048, K);
        const sh2_a = mkMxfp8(d5_in.va, mxfp_q.va, mxfp_sc.va, d5_out.va, 5, K, 2048);

        const timeOne = struct {
            fn ms(dev: hal.DeviceHAL, qu: hal.QueueHandle, sg: *hal.Signal, io_h: std.Io, kd: hal.KernelDesc, g: [3]u32, arg_bytes: []const u8) !f64 {
                try dev.submitKernelEx(qu, kd, g, .{ 64, 1, 1 }, 0, arg_bytes, null, .{ .flush_doorbell = false });
                try dev.submitBarrier(qu, &.{}, sg);
                try dev.waitSignal(qu, sg, 5_000_000_000);
                const ts0 = std.Io.Timestamp.now(io_h, .awake);
                for (0..3) |_| {
                    try dev.submitKernelEx(qu, kd, g, .{ 64, 1, 1 }, 0, arg_bytes, null, .{ .flush_doorbell = false });
                }
                try dev.submitBarrier(qu, &.{}, sg);
                try dev.waitSignal(qu, sg, 5_000_000_000);
                return @as(f64, @floatFromInt(ts0.durationTo(std.Io.Timestamp.now(io_h, .awake)).nanoseconds)) / 1.0e6;
            }
        }.ms;
        const t_wkv1 = try timeOne(device, q, sig, io, mk.mxfp8_gemv, .{ (576 + 1) / 2, 1, 1 }, std.mem.asBytes(&wkv1_a));
        const t_wqa = try timeOne(device, q, sig, io, mk.mxfp8_gemv, .{ (1280 + 1) / 2, 2, 1 }, std.mem.asBytes(&wqa_a));
        const t_wqb = try timeOne(device, q, sig, io, mk.mxfp8_gemv, .{ (32768 + 1) / 2, 5, 1 }, std.mem.asBytes(&wqb_a));
        const t_wkv5 = try timeOne(device, q, sig, io, mk.mxfp8_gemv, .{ (576 + 1) / 2, 5, 1 }, std.mem.asBytes(&wkv5_a));
        const t_wob = try timeOne(device, q, sig, io, mk.mxfp8_gemv, .{ (K + 1) / 2, 5, 1 }, std.mem.asBytes(&wob_a));
        const t_sh13 = try timeOne(device, q, sig, io, mk.mxfp8_gemv, .{ (2048 + 1) / 2, 5, 1 }, std.mem.asBytes(&sh13_a));
        const t_sh2 = try timeOne(device, q, sig, io, mk.mxfp8_gemv, .{ (K + 1) / 2, 5, 1 }, std.mem.asBytes(&sh2_a));
        const ds_dense_3x_ms = t_wkv1 + t_wqa + t_wqb + t_wkv5 + t_wob + 2.0 * t_sh13 + t_sh2;
        try out.print("  W5_DSPARK_DENSE_3x:    wkv1={d:.2} wqa={d:.2} wqb={d:.2} wkv5={d:.2} wob={d:.2} sh13={d:.2} sh2={d:.2}\n", .{ t_wkv1, t_wqa, t_wqb, t_wkv5, t_wob, t_sh13, t_sh2 });

        var ds_dense_opt_ms: f64 = ds_dense_3x_ms;
        if (mk.mxfp8_gemv_m8) |m8k| {
            const timeOneDisp = struct {
                fn ms(dev: hal.DeviceHAL, qu: hal.QueueHandle, sg: *hal.Signal, io_h: std.Io, kd: hal.KernelDesc, g: [3]u32, b: [3]u32, arg_bytes: []const u8) !f64 {
                    try dev.submitKernelEx(qu, kd, g, b, 0, arg_bytes, null, .{ .flush_doorbell = false });
                    try dev.submitBarrier(qu, &.{}, sg);
                    try dev.waitSignal(qu, sg, 5_000_000_000);
                    const ts0 = std.Io.Timestamp.now(io_h, .awake);
                    for (0..3) |_| {
                        try dev.submitKernelEx(qu, kd, g, b, 0, arg_bytes, null, .{ .flush_doorbell = false });
                    }
                    try dev.submitBarrier(qu, &.{}, sg);
                    try dev.waitSignal(qu, sg, 5_000_000_000);
                    return @as(f64, @floatFromInt(ts0.durationTo(std.Io.Timestamp.now(io_h, .awake)).nanoseconds)) / 1.0e6;
                }
            }.ms;
            const ot_wqa = if (mk.mxfp8_gemv_m8_w1) |w1k| try timeOneDisp(device, q, sig, io, w1k, .{ 1280, 1, 1 }, .{ 32, 1, 1 }, std.mem.asBytes(&wqa_a)) else try timeOneDisp(device, q, sig, io, m8k, .{ (1280 + 3) / 4, 1, 1 }, .{ 128, 1, 1 }, std.mem.asBytes(&wqa_a));
            const ot_wqb = if (mk.mxfp8_gemv_m8_16t) |t16| try timeOneDisp(device, q, sig, io, t16, .{ (32768 + 7) / 8, 1, 1 }, .{ 128, 1, 1 }, std.mem.asBytes(&wqb_a)) else try timeOneDisp(device, q, sig, io, m8k, .{ (32768 + 3) / 4, 1, 1 }, .{ 128, 1, 1 }, std.mem.asBytes(&wqb_a));
            const ot_wkv5 = if (mk.mxfp8_gemv_m8_w1) |w1k| try timeOneDisp(device, q, sig, io, w1k, .{ 576, 1, 1 }, .{ 32, 1, 1 }, std.mem.asBytes(&wkv5_a)) else try timeOneDisp(device, q, sig, io, m8k, .{ (576 + 3) / 4, 1, 1 }, .{ 128, 1, 1 }, std.mem.asBytes(&wkv5_a));
            const ot_wob = if (mk.mxfp8_gemv_m8_w1) |w1k| try timeOneDisp(device, q, sig, io, w1k, .{ K, 1, 1 }, .{ 32, 1, 1 }, std.mem.asBytes(&wob_a)) else try timeOneDisp(device, q, sig, io, m8k, .{ (K + 3) / 4, 1, 1 }, .{ 128, 1, 1 }, std.mem.asBytes(&wob_a));
            const ot_sh13 = if (mk.mxfp8_gemv_m8_w1) |w1k| try timeOneDisp(device, q, sig, io, w1k, .{ 2048, 1, 1 }, .{ 32, 1, 1 }, std.mem.asBytes(&sh13_a)) else try timeOneDisp(device, q, sig, io, m8k, .{ (2048 + 3) / 4, 1, 1 }, .{ 128, 1, 1 }, std.mem.asBytes(&sh13_a));
            const ot_sh2 = if (mk.mxfp8_gemv_m8_w1) |w1k| try timeOneDisp(device, q, sig, io, w1k, .{ K, 1, 1 }, .{ 32, 1, 1 }, std.mem.asBytes(&sh2_a)) else try timeOneDisp(device, q, sig, io, m8k, .{ (K + 3) / 4, 1, 1 }, .{ 128, 1, 1 }, std.mem.asBytes(&sh2_a));
            ds_dense_opt_ms = t_wkv1 + ot_wqa + ot_wqb + ot_wkv5 + ot_wob + 2.0 * ot_sh13 + ot_sh2;
        }

        const dsa_args = abi.Hix2Ds41DsparkSparseAttnArgs{
            .q_va = d5_out.va,
            .window_va = d5_win.va,
            .draft_kv_va = d5_dkv.va,
            .sink_va = sink_mla.va,
            .out_va = d5_out.va,
            .block_size = 5,
            .start_pos = 127,
            .n_heads = 64,
            .head_dim = 512,
            .window_cap = 128,
            .scale = 0.044194,
        };
        const t_ds_attn = std.Io.Timestamp.now(io, .awake);
        for (0..3) |_| {
            try device.submitKernelEx(q, mk.sparse_attn, .{ 64, 5, 1 }, .{ 128, 1, 1 }, 0, std.mem.asBytes(&dsa_args), null, .{ .flush_doorbell = false });
        }
        try device.submitBarrier(q, &.{}, sig);
        try device.waitSignal(q, sig, 5_000_000_000);
        const ds_attn_3x_ms = @as(f64, @floatFromInt(t_ds_attn.durationTo(std.Io.Timestamp.now(io, .awake)).nanoseconds)) / 1.0e6;

        var ds_attn_opt_ms: f64 = ds_attn_3x_ms;
        if (mk.sparse_attn_mqa) |mqa_k| {
            try device.submitKernelEx(q, mqa_k, .{ 64 / 8, 5, 1 }, .{ 256, 1, 1 }, 0, std.mem.asBytes(&dsa_args), null, .{ .flush_doorbell = false });
            try device.submitBarrier(q, &.{}, sig);
            try device.waitSignal(q, sig, 5_000_000_000);
            const t_opt_a = std.Io.Timestamp.now(io, .awake);
            for (0..3) |_| {
                try device.submitKernelEx(q, mqa_k, .{ 64 / 8, 5, 1 }, .{ 256, 1, 1 }, 0, std.mem.asBytes(&dsa_args), null, .{ .flush_doorbell = false });
            }
            try device.submitBarrier(q, &.{}, sig);
            try device.waitSignal(q, sig, 5_000_000_000);
            ds_attn_opt_ms = @as(f64, @floatFromInt(t_opt_a.durationTo(std.Io.Timestamp.now(io, .awake)).nanoseconds)) / 1.0e6;
        }

        const cp_in = abi.Hix2Ds41StridedCopy2dArgs{ .src_va = d5_out.va, .dst_va = d5_woain.va, .m_tokens = 5, .width = 4096, .src_stride = 32768, .dst_stride = 4096 };
        const cp_out = abi.Hix2Ds41StridedCopy2dArgs{ .src_va = d5_woao.va, .dst_va = d5_in.va, .m_tokens = 5, .width = 1024, .src_stride = 1024, .dst_stride = 8192 };
        const t_ds_woa = std.Io.Timestamp.now(io, .awake);
        for (0..3) |_| {
            for (0..8) |_| {
                try device.submitKernelEx(q, k.strided_copy_2d, .{ (5 * 4096 + 255) / 256, 1, 1 }, .{ 256, 1, 1 }, 0, std.mem.asBytes(&cp_in), null, .{ .flush_doorbell = false });
                try device.submitKernelEx(q, mk.mxfp8_gemv, .{ 1024 / 2, 2, 1 }, .{ 64, 1, 1 }, 0, std.mem.asBytes(&woa_a), null, .{ .flush_doorbell = false });
                try device.submitKernelEx(q, k.strided_copy_2d, .{ (5 * 1024 + 255) / 256, 1, 1 }, .{ 256, 1, 1 }, 0, std.mem.asBytes(&cp_out), null, .{ .flush_doorbell = false });
            }
        }
        try device.submitBarrier(q, &.{}, sig);
        try device.waitSignal(q, sig, 5_000_000_000);
        const ds_woa_3x_ms = @as(f64, @floatFromInt(t_ds_woa.durationTo(std.Io.Timestamp.now(io, .awake)).nanoseconds)) / 1.0e6;

        var ds_woa_opt_ms: f64 = ds_woa_3x_ms;
        if (mk.mxfp8_wo_a_gemv) |woa_k| {
            const woa_opt_a = abi.Hix2Ds41Mxfp8WoAArgs{
                .a_va = d5_out.va,
                .b_q_va = d5_wq.va,
                .b_scale_va = d5_wqs.va,
                .c_va = d5_in.va,
                .m_tokens = 5,
                .o_groups = 8,
                .group_n = 1024,
                .group_k = 4096,
                .q_stride = 1024 * 4096,
                .sc_stride = 1024 * 128,
                .scale_mode = abi.HIX2_MXFP_SCALE_UE8M0_32,
                .layout_flags = abi.HIX2_MXFP_LAYOUT_N_MAJOR,
            };
            try device.submitKernelEx(q, woa_k, .{ (1024 + 3) / 4, 8, 1 }, .{ 128, 1, 1 }, 0, std.mem.asBytes(&woa_opt_a), null, .{ .flush_doorbell = false });
            try device.submitBarrier(q, &.{}, sig);
            try device.waitSignal(q, sig, 5_000_000_000);
            const t_opt_w = std.Io.Timestamp.now(io, .awake);
            for (0..3) |_| {
                try device.submitKernelEx(q, woa_k, .{ (1024 + 3) / 4, 8, 1 }, .{ 128, 1, 1 }, 0, std.mem.asBytes(&woa_opt_a), null, .{ .flush_doorbell = false });
            }
            try device.submitBarrier(q, &.{}, sig);
            try device.waitSignal(q, sig, 5_000_000_000);
            ds_woa_opt_ms = @as(f64, @floatFromInt(t_opt_w.durationTo(std.Io.Timestamp.now(io, .awake)).nanoseconds)) / 1.0e6;
        }

        const d5_eids_h = [_]i32{ 0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14 };
        const d5_eids = try arena.allocUpload(device, std.mem.sliceAsBytes(&d5_eids_h), 128);
        try device.submitKernel(q, mk.mxfp_moe_sort, .{ 1, 1, 1 }, .{ 256, 1, 1 }, 0, std.mem.asBytes(&abi.Hix2Ds41MxfpMoeSortArgs{
            .eids_va = d5_eids.va,
            .sorted_token_ids_va = mx4_sorted.va,
            .expert_ids_va = mx4_eids_blk.va,
            .num_tokens_post_padded_va = mx4_npad.va,
            .size_m = 5,
            .top_k = 3,
            .n_experts = 128,
            .block_m = 4,
            .identity_routes = 0,
            .pad0 = 0,
        }), sig);
        try device.waitSignal(q, sig, 5_000_000_000);
        const d5_moe_blks: u32 = 15;
        const d5_mw1 = abi.Hix2Mxfp4MoeArgs{
            .a_va = d5_in.va,
            .a_scale_va = 0,
            .c_va = d5_out.va,
            .b_q_va = mx4_moe_q.va,
            .b_scale_va = mx4_moe_sc.va,
            .topk_weights_va = 0,
            .sorted_token_ids_va = mx4_sorted.va,
            .expert_ids_va = mx4_eids_blk.va,
            .num_tokens_post_padded_va = mx4_npad.va,
            .size_m = 5,
            .size_n = 1280,
            .size_k = K,
            .top_k = 3,
            .expert_weight_stride = (1280 * (K / 2)) / 4,
            .expert_scales_stride = 1280 * (K / 32),
            .mul_topk_weight = 0,
            .output_topk = 0,
            .use_slc = 0,
            .out_f32 = 0,
        };
        const d5_mw2 = blk_mw2: {
            var tmp = d5_mw1;
            tmp.size_m = 15;
            tmp.size_n = K;
            tmp.size_k = 1280;
            tmp.top_k = 1;
            break :blk_mw2 tmp;
        };
        const d5_sw = abi.Hix2Ds41ClampedSwigluArgs{ .gate_va = d5_out.va, .up_va = d5_out.va, .out_va = d5_out.va, .n_rows = 15, .inter_dim = 1280, .in_stride = 1280, .out_stride = 1280, .limit = 10.0 };
        const t_ds_moe = std.Io.Timestamp.now(io, .awake);
        for (0..3) |_| {
            try device.submitKernelEx(q, mk.mxfp4_moe_gemv, .{ 1280 / 2, d5_moe_blks, 1 }, .{ 64, 1, 1 }, 0, std.mem.asBytes(&d5_mw1), null, .{ .flush_doorbell = false });
            try device.submitKernelEx(q, mk.mxfp4_moe_gemv, .{ 1280 / 2, d5_moe_blks, 1 }, .{ 64, 1, 1 }, 0, std.mem.asBytes(&d5_mw1), null, .{ .flush_doorbell = false });
            try device.submitKernelEx(q, k.clamped_swiglu, .{ (15 * 1280 + 255) / 256, 1, 1 }, .{ 256, 1, 1 }, 0, std.mem.asBytes(&d5_sw), null, .{ .flush_doorbell = false });
            try device.submitKernelEx(q, mk.mxfp4_moe_gemv, .{ K / 2, d5_moe_blks, 1 }, .{ 64, 1, 1 }, 0, std.mem.asBytes(&d5_mw2), null, .{ .flush_doorbell = false });
        }
        try device.submitBarrier(q, &.{}, sig);
        try device.waitSignal(q, sig, 5_000_000_000);
        const ds_moe_3x_ms = @as(f64, @floatFromInt(t_ds_moe.durationTo(std.Io.Timestamp.now(io, .awake)).nanoseconds)) / 1.0e6;

        // 5x markov_bias + argmax + barrier/wait + 4B copyOut (exact current draftBlock sync loop)
        var tok_tmp: u32 = 0;
        const t_ds_mk5 = std.Io.Timestamp.now(io, .awake);
        for (0..5) |_| {
            try device.submitKernelEx(q, mk.markov_bias, .{ (V + 3) / 4, 1, 1 }, .{ 128, 1, 1 }, 0, std.mem.asBytes(&mk_args), null, .{ .flush_doorbell = false });
            try device.submitKernelEx(q, argmax_k, .{ 1, 1, 1 }, .{ 256, 1, 1 }, 0, std.mem.asBytes(&arg_args), null, .{ .flush_doorbell = false });
            try device.submitBarrier(q, &.{}, sig);
            try device.waitSignal(q, sig, 5_000_000_000);
            try arena.copyOut(device, std.mem.asBytes(&tok_tmp), .{ .va = arg_out.va, .offset = arg_out.offset, .size = 4 });
        }
        try device.submitKernelEx(q, mk.confidence, .{ 5, 1, 1 }, .{ 256, 1, 1 }, 0, std.mem.asBytes(&abi.Hix2Ds41DsparkConfidenceArgs{
            .hidden_va = d5_in.va,
            .markov_embed_va = d5_mk_e.va,
            .proj_w_va = lm_w.va,
            .out_conf_va = d5_conf_o.va,
            .block_size = 5,
            .hidden = K,
            .rank = 256,
            .w_dtype = 1,
        }), null, .{ .flush_doorbell = false });
        try device.submitBarrier(q, &.{}, sig);
        try device.waitSignal(q, sig, 5_000_000_000);
        const ds_mk5_sync_ms = @as(f64, @floatFromInt(t_ds_mk5.durationTo(std.Io.Timestamp.now(io, .awake)).nanoseconds)) / 1.0e6;

        var ds_mk5_nosync_ms: f64 = ds_mk5_sync_ms;
        if (mk.markov_bias_step) |mk_step_k| {
            var mk_step_a = abi.Hix2Ds41DsparkMarkovStepArgs{
                .markov_embed_va = lm_w.va,
                .markov_head_va = mk_head.va,
                .logits_va = lm_out.va,
                .out_embed_va = d5_mk_e.va,
                .tok_ids_va = arg_out.va,
                .tok_idx = 0,
                .vocab = V,
                .rank = 256,
                .w_is_bf16 = 1,
                .out_embed_f16 = 1,
            };
            try device.submitKernelEx(q, mk_step_k, .{ (V + 15) / 16, 1, 1 }, .{ 128, 1, 1 }, 0, std.mem.asBytes(&mk_step_a), null, .{ .flush_doorbell = false });
            try device.submitBarrier(q, &.{}, sig);
            try device.waitSignal(q, sig, 5_000_000_000);
            var draft5: [5]u32 = undefined;
            const t_ns = std.Io.Timestamp.now(io, .awake);
            for (0..5) |bi| {
                mk_step_a.out_embed_va = d5_mk_e.va + @as(u64, bi) * 256 * 2;
                try device.submitKernelEx(q, mk_step_k, .{ (V + 15) / 16, 1, 1 }, .{ 128, 1, 1 }, 0, std.mem.asBytes(&mk_step_a), null, .{ .flush_doorbell = false });
                try device.submitKernelEx(q, argmax_k, .{ 1, 1, 1 }, .{ 256, 1, 1 }, 0, std.mem.asBytes(&arg_args), null, .{ .flush_doorbell = false });
            }
            try device.submitKernelEx(q, mk.confidence, .{ 5, 1, 1 }, .{ 256, 1, 1 }, 0, std.mem.asBytes(&abi.Hix2Ds41DsparkConfidenceArgs{
                .hidden_va = d5_in.va,
                .markov_embed_va = d5_mk_e.va,
                .proj_w_va = lm_w.va,
                .out_conf_va = d5_conf_o.va,
                .block_size = 5,
                .hidden = K,
                .rank = 256,
                .w_dtype = 1,
            }), null, .{ .flush_doorbell = false });
            try device.submitBarrier(q, &.{}, sig);
            try device.waitSignal(q, sig, 5_000_000_000);
            try arena.copyOut(device, std.mem.sliceAsBytes(&draft5), .{ .va = arg_out.va, .offset = arg_out.offset, .size = 20 });
            ds_mk5_nosync_ms = @as(f64, @floatFromInt(t_ns.durationTo(std.Io.Timestamp.now(io, .awake)).nanoseconds)) / 1.0e6;
        }

        try out.print(
            "  W5_ENGRAM_NVME (ms):   m1={d:.3} | m6={d:.3} | m4096={d:.2}\n" ++
                "  W5_DSPARK_3STG (ms):   dense={d:.2} | attn={d:.2} | woa={d:.2} | moe={d:.2} | mk5_sync={d:.2} | lm_m6={d:.2}\n" ++
                "  W5C_DSPARK_OPT (ms):   dense_m8={d:.2} | attn_mqa={d:.2} | woa_bat={d:.2} | mk5_nosync={d:.2}\n" ++
                "  W5_VERIFY_M6 (ms):     dense_sk16={d:.3} soa_h4_m8={d:.3} | moe36_lds={d:.3} bkt_soa={d:.3} w13_soa={d:.3}\n",
            .{ eng_m1_ms, eng_m6_ms, eng_m4k_ms, ds_dense_3x_ms, ds_attn_3x_ms, ds_woa_3x_ms, ds_moe_3x_ms, ds_mk5_sync_ms, lm6_ms, ds_dense_opt_ms, ds_attn_opt_ms, ds_woa_opt_ms, ds_mk5_nosync_ms, w5_sk16_m8_ms, w5_soa_h4_m8_ms, w5_bkt_lds_36p_ms, w5_bkt_soa_36p_ms, w5_bkt_w13_36p_ms },
        );
        try benchTrellisMxMetalGate3(allocator, io, device, q, sig, hsaco_dir, k.moe_bucket, iters, out);
    }
    _ = cold_sk8_h4_ms;
    _ = cold_soa_u4_ms;
    _ = cold_sk8_r2_ms;
    _ = cold_soa_mlp_ms;
    _ = tw4k_6x_ms;
    _ = wo4k_ms;
}

fn uploadSynthHi2Matrix(
    allocator: std.mem.Allocator,
    device: hal.DeviceHAL,
    arena: *arena_mod.VramArena,
    rows: u32,
    cols: u32,
    uniform_cid_opt: ?u8,
    col_off: u32,
    apply_rs: bool,
    rs_val: f32,
    seed: u32,
) !@import("weights.zig").Ds41Mat {
    const n_rt: usize = (rows + 15) / 16;
    const n_kt: usize = (cols + 15) / 16;
    const n_tiles: usize = n_rt * n_kt;
    var rng_st: u32 = seed;
    const rs_host = try allocator.alloc(f32, @max(@as(usize, rows), 16));
    defer allocator.free(rs_host);
    for (rs_host, 0..) |*rv, i| {
        const sgn: f32 = if ((i & 1) == 0) 1.0 else -1.0;
        rv.* = if (apply_rs) sgn * rs_val else rs_val;
    }
    const rs_va = (try arena.allocUpload(device, std.mem.sliceAsBytes(rs_host), 64)).va;

    var desc: abi.Hix2Hi2V6Desc = std.mem.zeroes(abi.Hix2Hi2V6Desc);
    var codes_bytes: usize = 0;
    if (uniform_cid_opt) |cid| {
        const nw: usize = hi2_v6.CODES_V6[cid].n_words;
        const n_words_tot = n_rt * nw * n_kt;
        const codes_h = try allocator.alloc(u32, n_words_tot);
        defer allocator.free(codes_h);
        for (codes_h) |*cw| cw.* = xs32(&rng_st);
        const codes_va = (try arena.allocUpload(device, std.mem.sliceAsBytes(codes_h), 64)).va;
        codes_bytes = n_words_tot * 4;
        desc.codes_va = codes_va;
        desc.row_scale_va = rs_va;
        desc.r_total = rows;
        desc.k_cols = cols;
        desc.n_words = @intCast(nw);
        desc.uniform_cid = cid;
        desc.col_off = col_off;
        desc.rot_in = 128;
        desc.rot_out = 1;
        desc.flags = abi.HIX2_HI2V6_FLAG_SOA | (if (apply_rs) abi.HIX2_HI2V6_FLAG_APPLY_RS else 0);
    } else {
        // Mixed-rate non-SoA matching HI2-2.8bpw: cid5/cid6 dominant + {1, 2, 33} tiles.
        const mix_lut = [_]u8{ 5, 5, 5, 5, 5, 5, 6, 6, 2, 33 };
        const tc_h = try allocator.alloc(u8, n_tiles);
        defer allocator.free(tc_h);
        const to_h = try allocator.alloc(u32, n_tiles + 1);
        defer allocator.free(to_h);
        var tot_words: usize = 0;
        to_h[0] = 0;
        for (0..n_tiles) |ti| {
            const cid: u8 = if ((ti % 17) == 0) 1 else mix_lut[ti % mix_lut.len];
            tc_h[ti] = cid;
            tot_words += hi2_v6.CODES_V6[cid].n_words;
            to_h[ti + 1] = @intCast(tot_words);
        }
        const codes_h = try allocator.alloc(u32, tot_words);
        defer allocator.free(codes_h);
        for (codes_h) |*cw| cw.* = xs32(&rng_st);
        const codes_va = (try arena.allocUpload(device, std.mem.sliceAsBytes(codes_h), 64)).va;
        const to_va = (try arena.allocUpload(device, std.mem.sliceAsBytes(to_h), 64)).va;
        const tc_va = (try arena.allocUpload(device, tc_h, 64)).va;
        codes_bytes = tot_words * 4;
        desc.codes_va = codes_va;
        desc.tile_off_va = to_va;
        desc.tile_cid_va = tc_va;
        desc.row_scale_va = rs_va;
        desc.r_total = rows;
        desc.k_cols = cols;
        desc.n_words = 0;
        desc.uniform_cid = -1;
        desc.col_off = col_off;
        desc.rot_in = 128;
        desc.rot_out = 1;
        desc.flags = if (apply_rs) abi.HIX2_HI2V6_FLAG_APPLY_RS else 0;
    }
    const desc_va = (try arena.allocUpload(device, std.mem.asBytes(&desc), 64)).va;
    return .{ .hi2v6 = .{
        .desc = desc,
        .desc_va = desc_va,
        .blob_bytes = codes_bytes,
    } };
}

fn fillSynthF32(allocator: std.mem.Allocator, device: hal.DeviceHAL, arena: *arena_mod.VramArena, n: usize, scale: f32, seed: u32) !u64 {
    const buf = try allocator.alloc(f32, n);
    defer allocator.free(buf);
    var st = seed;
    for (buf) |*v| {
        const r: f32 = @floatFromInt(@as(i32, @intCast(xs32(&st) & 0xFFFF)) - 32768);
        v.* = (r / 32768.0) * scale;
    }
    return (try arena.allocUpload(device, std.mem.sliceAsBytes(buf), 64)).va;
}

fn fillSynthF16(allocator: std.mem.Allocator, device: hal.DeviceHAL, arena: *arena_mod.VramArena, n: usize, scale: f32, bias: f32, seed: u32) !u64 {
    const buf = try allocator.alloc(u16, n);
    defer allocator.free(buf);
    var st = seed;
    for (buf) |*v| {
        const r: f32 = @floatFromInt(@as(i32, @intCast(xs32(&st) & 0xFFFF)) - 32768);
        const h: f16 = @floatCast(bias + (r / 32768.0) * scale);
        v.* = @bitCast(h);
    }
    return (try arena.allocUpload(device, std.mem.sliceAsBytes(buf), 64)).va;
}

fn compareLogitsRow(a: []const f32, b: []const f32) struct { max_abs: f32, cosine: f64, argmax_a: u32, argmax_b: u32, finite: bool } {
    var max_abs: f32 = 0.0;
    var dot: f64 = 0.0;
    var na: f64 = 0.0;
    var nb: f64 = 0.0;
    var best_a: f32 = -std.math.inf(f32);
    var best_b: f32 = -std.math.inf(f32);
    var ia: u32 = 0;
    var ib: u32 = 0;
    var finite = true;
    for (a, b, 0..) |va, vb, i| {
        if (!std.math.isFinite(va) or !std.math.isFinite(vb)) finite = false;
        const d = @abs(va - vb);
        if (d > max_abs) max_abs = d;
        dot += @as(f64, va) * @as(f64, vb);
        na += @as(f64, va) * @as(f64, va);
        nb += @as(f64, vb) * @as(f64, vb);
        if (va > best_a) {
            best_a = va;
            ia = @intCast(i);
        }
        if (vb > best_b) {
            best_b = vb;
            ib = @intCast(i);
        }
    }
    const denom = @sqrt(na) * @sqrt(nb);
    return .{
        .max_abs = max_abs,
        .cosine = if (denom > 0.0) dot / denom else 0.0,
        .argmax_a = ia,
        .argmax_b = ib,
        .finite = finite,
    };
}

/// Fast (~2s boot, zero 200 GB load) synthetic TP=1..8 DeepSeek-V4.1 megakernel vs AQL-graph
/// parity check and m=1 / m=6 latency benchmark using real model dims, asymmetric
/// shared_expert [384,384,256x6], and mixed-rate cid5/cid6/{1,2,33} + uniform {17,23} tiles.
const SynthMegaTiming = struct {
    aql_m1_ms: f64,
    mega_m1_ms: f64,
    aql_m6_ms: f64,
    mega_m6_ms: f64,
    ok: bool,
};

fn printMegaProfileBuckets(out: anytype, label: []const u8, prof: [32]u64, ticks_per_ms: f64) !void {
    const ph_names = [_][]const u8{
        "embed", "engram", "attn_mhc", "qr_kv", "comp_idx", "mla", "wo_ar1", "ffn_ar2", "lm_head",
    };
    const site_names = [_][]const u8{
        "qkv", "wqb", "comp", "idx_wk", "idx_wqb", "wo_a", "wo_b", "sh_w13", "moe_w13", "moe_w2", "lm_v6",
    };
    var ph_sum: f64 = 0.0;
    try out.print("  PROFILE {s} (ms):\n    phases:", .{label});
    for (ph_names, 0..) |nm, bi| {
        const ms = @as(f64, @floatFromInt(prof[bi])) / ticks_per_ms;
        ph_sum += ms;
        if (ms > 0.001) try out.print(" {s}={d:.3}", .{ nm, ms });
    }
    try out.print(" | sum={d:.3}\n    v6_sites:", .{ph_sum});
    var site_sum: f64 = 0.0;
    for (site_names, 0..) |nm, si| {
        const ms = @as(f64, @floatFromInt(prof[9 + si])) / ticks_per_ms;
        site_sum += ms;
        if (ms > 0.001) try out.print(" {s}={d:.3}", .{ nm, ms });
    }
    try out.print(" | v6_sum={d:.3}", .{site_sum});
    const ar1_sync_ms = @as(f64, @floatFromInt(prof[20])) / ticks_per_ms;
    const ar2_sync_ms = @as(f64, @floatFromInt(prof[21])) / ticks_per_ms;
    const ar1_push_ms = @as(f64, @floatFromInt(prof[22])) / ticks_per_ms;
    const ar2_push_ms = @as(f64, @floatFromInt(prof[23])) / ticks_per_ms;
    if (ar1_push_ms > 0.001) try out.print(" ar1_push={d:.3}", .{ar1_push_ms});
    if (ar1_sync_ms > 0.001) try out.print(" ar1_sync={d:.3}", .{ar1_sync_ms});
    if (ar2_push_ms > 0.001) try out.print(" ar2_push={d:.3}", .{ar2_push_ms});
    if (ar2_sync_ms > 0.001) try out.print(" ar2_sync={d:.3}", .{ar2_sync_ms});
    try out.print("\n", .{});
}

fn printMegaRankSkew(out: anytype, label: []const u8, profs: []const [32]u64, ticks_per_ms: f64) !void {
    if (profs.len <= 1) return;
    const cols = [_]struct { idx: usize, name: []const u8 }{
        .{ .idx = 3, .name = "qr_kv" },
        .{ .idx = 9 + 0, .name = "qkv" },
        .{ .idx = 9 + 1, .name = "wqb" },
        .{ .idx = 4, .name = "comp_idx" },
        .{ .idx = 5, .name = "mla" },
        .{ .idx = 9 + 5, .name = "wo_a" },
        .{ .idx = 9 + 6, .name = "wo_b" },
        .{ .idx = 9 + 8, .name = "moe_w13" },
        .{ .idx = 9 + 9, .name = "moe_w2" },
        .{ .idx = 20, .name = "ar1_sync" },
        .{ .idx = 21, .name = "ar2_sync" },
    };
    try out.print("    rank_skew {s} (min..max ms [rmin/rmax]):", .{label});
    for (cols) |col| {
        var lo: u64 = profs[0][col.idx];
        var hi: u64 = profs[0][col.idx];
        var lo_r: usize = 0;
        var hi_r: usize = 0;
        for (profs[1..], 1..) |pf, ri| {
            const v = pf[col.idx];
            if (v < lo) {
                lo = v;
                lo_r = ri;
            }
            if (v > hi) {
                hi = v;
                hi_r = ri;
            }
        }
        if (hi > 0) {
            try out.print(" {s}={d:.3}..{d:.3}[r{d}/r{d}]", .{
                col.name,
                @as(f64, @floatFromInt(lo)) / ticks_per_ms,
                @as(f64, @floatFromInt(hi)) / ticks_per_ms,
                lo_r,
                hi_r,
            });
        }
    }
    try out.print("\n", .{});
}

fn runBenchDeepSeek41MegaCase(
    allocator: std.mem.Allocator,
    io: std.Io,
    device: hal.DeviceHAL,
    topo: hal.TopologyInfo,
    gpu_list: []const u32,
    q: hal.QueueHandle,
    sig: *hal.Signal,
    hsaco_dir: []const u8,
    mem_kind: hal.MemKind,
    n_layers: u32,
    iters: usize,
    want_parity: bool,
    want_profile: bool,
    out: anytype,
) !SynthMegaTiming {
    const ds41_cfg = @import("config.zig");
    const weights_mod = @import("weights.zig");
    const runner_mod = @import("runner.zig");
    const megakernel_mod = @import("megakernel.zig");

    const world: usize = gpu_list.len;
    const warmup: usize = 3;

    var mc = ds41_cfg.defaultModelConfig();
    mc.quant_format = .hi2_v6_0;
    mc.num_hidden_layers = n_layers;
    mc.hidden_size = 5120;
    mc.hc_count = 4;
    mc.hc_sinkhorn_iters = 20;
    mc.num_attention_heads = 64;
    mc.num_key_value_heads = 64;
    mc.head_dim = 512;
    mc.q_lora_rank = 1536;
    mc.kv_lora_rank = 512;
    mc.o_groups = 16;
    mc.o_lora_rank = 512;
    mc.qk_rope_head_dim = 64;
    mc.sliding_window_size = 128;
    mc.indexer_n_heads = 32;
    mc.indexer_head_dim = 128;
    mc.indexer_budget = 512;
    mc.candidate_source_layer_id = 0;
    mc.candidate_block_size = 64;
    mc.candidate_topk_blocks = 16;
    mc.n_routed_experts = 64;
    mc.num_experts_per_tok = 8;
    mc.intermediate_size = 1536;
    mc.shared_expert_intermediate_size = 2304;
    mc.vocab_size = 129_280;
    mc.padded_vocab_size = 129_280;
    mc.hi2_rot_in = 128;
    mc.hi2_rot_out = 1;
    mc.hi2_col_seed = 0x12345678;
    mc.kv_source_layer_ids_len = 2;
    mc.kv_source_layer_ids[0] = 0;
    mc.kv_source_layer_ids[1] = 2;
    mc.index_source_layer_ids_len = 2;
    mc.index_source_layer_ids[0] = 0;
    mc.index_source_layer_ids[1] = 2;
    mc.compress_ratios_len = @intCast(@min(@as(usize, n_layers), mc.compress_ratios.len));
    mc.compress_ratios = @splat(0);
    mc.compress_ratios[0] = 1;
    mc.compress_ratios[2] = 2;
    mc.engram_layer_ids_len = 0;
    mc.engram_layer_mask = 0;

    const t_boot = std.Io.Timestamp.now(io, .awake);
    const w_storage = try allocator.alloc(weights_mod.DeepSeek41Weights, world);
    defer allocator.free(w_storage);
    const w_ptrs = try allocator.alloc(*weights_mod.DeepSeek41Weights, world);
    defer allocator.free(w_ptrs);

    var built_ranks: usize = 0;
    defer for (0..built_ranks) |ri| w_storage[ri].deinit();

    const h: u32 = mc.hidden_size;
    const hc: u32 = mc.hc_count;
    const hd: u32 = mc.head_dim;
    const q_rank: u32 = mc.q_lora_rank;
    const o_rank: u32 = mc.o_lora_rank;
    const ne: u32 = mc.n_routed_experts;
    const idx_heads: u32 = mc.indexer_n_heads;
    const idx_dim: u32 = mc.indexer_head_dim;

    for (0..world) |ri| {
        const dev_i: u32 = @intCast(ri);
        const plan = try weights_mod.planTpShardingEx(&mc, @intCast(world), @intCast(ri), .padded);
        const v_loc: u32 = plan.head_vocab_local;
        const n_heads_loc: u32 = plan.n_heads_local;
        const o_groups_loc: u32 = plan.o_groups_local;
        const o_grp_in: u32 = (n_heads_loc * hd) / o_groups_loc;
        const o_tot_loc: u32 = o_groups_loc * o_rank;
        const sh_loc: u32 = plan.shared_inter_local;
        const ne_loc: u32 = plan.n_experts_local;

        // Size embed arena with full mc.vocab_size (fixed from hardcoded 4096).
        const glob_bytes: usize = (@as(usize, mc.vocab_size) + v_loc) * h * 2 + h * 4 + 16 * 1024 * 1024;
        var g_arena = try arena_mod.VramArena.init(device, dev_i, glob_bytes, mem_kind);
        errdefer g_arena.deinit(device);

        const embed_va = try fillSynthF16(allocator, device, &g_arena, @as(usize, mc.vocab_size) * h, 0.05, 0.0, 0x1001);
        const head_va = try fillSynthF16(allocator, device, &g_arena, @as(usize, v_loc) * h, 0.02, 0.0, 0x2001 + @as(u32, @intCast(ri)));
        const norm_va = try fillSynthF16(allocator, device, &g_arena, h, 0.1, 1.0, 0x3001);

        const layers = try allocator.alloc(weights_mod.LayerWeights, mc.num_hidden_layers);
        errdefer allocator.free(layers);
        var built_layers: usize = 0;
        errdefer for (0..built_layers) |li| {
            allocator.free(layers[li].wo_a_groups);
            layers[li].arena.deinit(device);
        };
        var total_vram: u64 = g_arena.usedBytes();

        for (0..mc.num_hidden_layers) |li| {
            const l_u32: u32 = @intCast(li);
            const lay_bytes: usize = 256 * 1024 * 1024;
            var l_arena = try arena_mod.VramArena.init(device, dev_i, lay_bytes, mem_kind);
            errdefer l_arena.deinit(device);
            const ls: u32 = 0x10000 * @as(u32, @intCast(li + 1)) + @as(u32, @intCast(ri)) * 97;

            const hc_attn = weights_mod.MhcGpu{
                .fn_va = try fillSynthF32(allocator, device, &l_arena, 24 * hc * h, 0.002, ls + 1),
                .base_va = try fillSynthF32(allocator, device, &l_arena, 24, 0.05, ls + 2),
                .scale_va = try fillSynthF32(allocator, device, &l_arena, 3, 0.05, ls + 3),
            };
            const hc_ffn = weights_mod.MhcGpu{
                .fn_va = try fillSynthF32(allocator, device, &l_arena, 24 * hc * h, 0.002, ls + 4),
                .base_va = try fillSynthF32(allocator, device, &l_arena, 24, 0.05, ls + 5),
                .scale_va = try fillSynthF32(allocator, device, &l_arena, 3, 0.05, ls + 6),
            };
            const attn_norm_va = try fillSynthF16(allocator, device, &l_arena, h, 0.05, 1.0, ls + 7);
            const q_norm_va = try fillSynthF16(allocator, device, &l_arena, q_rank, 0.05, 1.0, ls + 8);
            const kv_norm_va = try fillSynthF16(allocator, device, &l_arena, hd, 0.05, 1.0, ls + 9);
            const ffn_norm_va = try fillSynthF16(allocator, device, &l_arena, h, 0.05, 1.0, ls + 10);
            const gate_w_va = try fillSynthF16(allocator, device, &l_arena, @as(usize, ne) * h, 0.01, 0.0, ls + 11);
            const gate_bias_va = try fillSynthF32(allocator, device, &l_arena, ne, 0.05, ls + 12);
            const attn_sink_va = try fillSynthF32(allocator, device, &l_arena, n_heads_loc, 0.1, ls + 13);

            // Mix uniform SoA {17, 23, 2} and mixed-rate non-SoA cid5/cid6/{1,2,33} (uniform_cid=-1).
            // Test APPLY_RS==0 with poisoned row_scale=999.0 on wo_b to catch any apply_rs regression.
            const wq_a = try uploadSynthHi2Matrix(allocator, device, &l_arena, q_rank, h, 17, 0, true, 0.0005, ls + 20);
            const wkv = try uploadSynthHi2Matrix(allocator, device, &l_arena, hd, h, 23, 0, true, 0.0005, ls + 21);
            const wq_b = try uploadSynthHi2Matrix(allocator, device, &l_arena, n_heads_loc * hd, q_rank, null, 0, true, 0.0005, ls + 22);
            const wo_a_groups = try allocator.alloc(weights_mod.Ds41Mat, o_groups_loc);
            errdefer allocator.free(wo_a_groups);
            const wo_a_descs = try allocator.alloc(abi.Hix2Hi2V6Desc, o_groups_loc);
            defer allocator.free(wo_a_descs);
            for (0..o_groups_loc) |g| {
                const mat_g = try uploadSynthHi2Matrix(allocator, device, &l_arena, o_rank, o_grp_in, 2, 0, true, 0.0005, ls + 30 + @as(u32, @intCast(g)));
                wo_a_groups[g] = mat_g;
                wo_a_descs[g] = mat_g.hi2v6.desc;
            }
            const wo_a_descs_va = (try l_arena.allocUpload(device, std.mem.sliceAsBytes(wo_a_descs), 256)).va;
            const wo_b = try uploadSynthHi2Matrix(allocator, device, &l_arena, h, o_tot_loc, null, 0, false, 999.0, ls + 40);

            const is_kv_src = (l_u32 == 0 or l_u32 == 2);
            const comp_opt: ?weights_mod.CompressorGpu = if (is_kv_src) .{
                .wkv = try uploadSynthHi2Matrix(allocator, device, &l_arena, hd, h, 1, 0, true, 0.0005, ls + 50),
                .wgate = if (l_u32 == 2) try uploadSynthHi2Matrix(allocator, device, &l_arena, hd, h, 33, 0, true, 0.0005, ls + 51) else null,
                .norm_va = try fillSynthF16(allocator, device, &l_arena, hd, 0.05, 1.0, ls + 52),
                .norm_is_bf16 = false,
            } else null;
            const idx_opt: ?weights_mod.IndexerGpu = if (is_kv_src) .{
                .wq_b = try uploadSynthHi2Matrix(allocator, device, &l_arena, idx_heads * idx_dim, q_rank, 33, 0, true, 0.0005, ls + 60),
                .weights_proj = try uploadSynthHi2Matrix(allocator, device, &l_arena, idx_heads, h, 5, 0, true, 0.0005, ls + 61),
                .wk = try uploadSynthHi2Matrix(allocator, device, &l_arena, idx_dim, hd, 6, 0, true, 0.0005, ls + 62),
                .k_norm_va = try fillSynthF16(allocator, device, &l_arena, idx_dim, 0.05, 1.0, ls + 63),
                .k_norm_is_bf16 = false,
            } else null;

            const sh_w1 = try uploadSynthHi2Matrix(allocator, device, &l_arena, sh_loc, h, null, 0, true, 0.0005, ls + 70);
            const sh_w3 = try uploadSynthHi2Matrix(allocator, device, &l_arena, sh_loc, h, null, 0, true, 0.0005, ls + 71);
            const sh_w2 = try uploadSynthHi2Matrix(allocator, device, &l_arena, h, sh_loc, null, plan.shared_inter_start, true, 0.0005, ls + 72);
            const sh13_descs = [_]abi.Hix2Hi2V6Desc{ sh_w1.hi2v6.desc, sh_w3.hi2v6.desc };
            const sh13_dva = (try l_arena.allocUpload(device, std.mem.sliceAsBytes(&sh13_descs), 256)).va;

            const w1_descs = try allocator.alloc(abi.Hix2Hi2V6Desc, ne_loc);
            defer allocator.free(w1_descs);
            const w3_descs = try allocator.alloc(abi.Hix2Hi2V6Desc, ne_loc);
            defer allocator.free(w3_descs);
            const w2_descs = try allocator.alloc(abi.Hix2Hi2V6Desc, ne_loc);
            defer allocator.free(w2_descs);
            var w1_mask: u64 = 0;
            var w3_mask: u64 = 0;
            var w2_mask: u64 = 0;
            for (0..ne_loc) |ei| {
                const es = weights_mod.planMoeExpertSlice(plan, @intCast(ei));
                const e1 = try uploadSynthHi2Matrix(allocator, device, &l_arena, es.count, h, null, 0, true, 0.0005, ls + 100 + @as(u32, @intCast(ei * 3)));
                const e3 = try uploadSynthHi2Matrix(allocator, device, &l_arena, es.count, h, null, 0, true, 0.0005, ls + 101 + @as(u32, @intCast(ei * 3)));
                const e2 = try uploadSynthHi2Matrix(allocator, device, &l_arena, h, es.count, null, es.start, true, 0.0005, ls + 102 + @as(u32, @intCast(ei * 3)));
                w1_descs[ei] = e1.hi2v6.desc;
                w3_descs[ei] = e3.hi2v6.desc;
                w2_descs[ei] = e2.hi2v6.desc;
                w1_mask |= weights_mod.hi2DescCidMaskBit(w1_descs[ei]);
                w3_mask |= weights_mod.hi2DescCidMaskBit(w3_descs[ei]);
                w2_mask |= weights_mod.hi2DescCidMaskBit(w2_descs[ei]);
            }
            const w1_dva = (try l_arena.allocUpload(device, std.mem.sliceAsBytes(w1_descs), 256)).va;
            const w3_dva = (try l_arena.allocUpload(device, std.mem.sliceAsBytes(w3_descs), 256)).va;
            const w2_dva = (try l_arena.allocUpload(device, std.mem.sliceAsBytes(w2_descs), 256)).va;

            const kv_slot: ?usize = if (l_u32 < 2) 0 else 1;
            layers[li] = .{
                .arena = l_arena,
                .hc_attn = hc_attn,
                .hc_ffn = hc_ffn,
                .attn_norm_va = attn_norm_va,
                .attn_norm_is_bf16 = false,
                .wq_a = wq_a,
                .q_norm_va = q_norm_va,
                .q_norm_is_bf16 = false,
                .wq_b = wq_b,
                .wkv = wkv,
                .kv_norm_va = kv_norm_va,
                .kv_norm_is_bf16 = false,
                .wo_a_groups = wo_a_groups,
                .wo_a_descs_va = wo_a_descs_va,
                .wo_b = wo_b,
                .attn_sink_va = attn_sink_va,
                .compressor = comp_opt,
                .indexer = idx_opt,
                .ffn_norm_va = ffn_norm_va,
                .ffn_norm_is_bf16 = false,
                .gate_w_va = gate_w_va,
                .gate_w_is_bf16 = false,
                .gate_bias_va = gate_bias_va,
                .shared_w1 = sh_w1,
                .shared_w3 = sh_w3,
                .shared_w13_descs_va = sh13_dva,
                .shared_w2 = sh_w2,
                .experts = .{ .hi2v6 = .{
                    .w1_descs_va = w1_dva,
                    .w3_descs_va = w3_dva,
                    .w2_descs_va = w2_dva,
                    .w1_rows_local = plan.moe_inter_local,
                    .w1_cols = h,
                    .w2_rows = h,
                    .w2_cols_local = plan.moe_inter_local,
                    .w2_col_off = plan.moe_inter_start,
                    .has_blk_scales = false,
                    .has_cb3 = false,
                    .has_variable_inter = (plan.moe_inter_min != plan.moe_inter_local),
                    .n_experts_global = ne,
                    .n_experts_local = ne_loc,
                    .is_ep = plan.moe_is_ep,
                    .ep_rank = plan.moe_ep_rank,
                    .ep_world = plan.moe_ep_world,
                    .desc0_w1 = w1_descs[0],
                    .desc0_w2 = w2_descs[0],
                    .offloaded = false,
                    .w1_cid_mask = w1_mask,
                    .w3_cid_mask = w3_mask,
                    .w2_cid_mask = w2_mask,
                } },
                .compress_ratio = if (l_u32 < 2) 1 else 2,
                .kv_source_slot = kv_slot,
                .index_source_slot = kv_slot,
                .is_kv_source = is_kv_src,
                .is_index_source = is_kv_src,
            };
            total_vram += l_arena.usedBytes();
            built_layers += 1;
        }
        w_storage[ri] = .{
            .allocator = allocator,
            .device = device,
            .dev_idx = dev_i,
            .mc = mc,
            .quant_mode = .hi2_v6,
            .tp_plan = plan,
            .globals_arena = g_arena,
            .embed_va = embed_va,
            .embed_is_bf16 = false,
            .head_va = head_va,
            .head_is_bf16 = false,
            .norm_va = norm_va,
            .norm_is_bf16 = false,
            .layers = layers,
            .total_vram_bytes = total_vram,
        };
        w_ptrs[ri] = &w_storage[ri];
        built_ranks += 1;
    }

    const rcfg = runner_mod.RunnerConfig{
        .max_seq_len = 4096,
        .max_chunk = 136,
        .prefill_nax_min_m = 16,
        .nax_row_chunk = 2048,
        .allow_no_engram = true,
        .min_verify_logits_cap = 8,
    };
    const dev_indices = try allocator.alloc(u32, world);
    defer allocator.free(dev_indices);
    for (0..world) |ri| dev_indices[ri] = @intCast(ri);

    var prof_bufs: [abi.HIX2_TP_MAX_WORLD]?hal.GpuBuf = @splat(null);
    defer for (0..world) |ri| {
        if (prof_bufs[ri]) |pb| device.freeMem(pb);
    };
    var rn = try runner_mod.Runner.initEx(allocator, io, device, topo, dev_indices, q, sig, hsaco_dir, mem_kind, w_ptrs, rcfg);
    defer rn.deinit();
    if (want_profile) {
        for (0..world) |ri| {
            const pb = try device.allocMem(@intCast(ri), 32 * 8, .device_uncached);
            prof_bufs[ri] = pb;
            rn.mega_rank_profile_vas[ri] = pb.va;
        }
        rn.mega_profile_va = prof_bufs[0].?.va;
    }
    var kv = try runner_mod.KvState.initEx(device, dev_indices, mem_kind, &mc, rcfg);
    defer kv.deinit(device);

    const boot_ms = @as(f64, @floatFromInt(t_boot.durationTo(std.Io.Timestamp.now(io, .awake)).nanoseconds)) / 1.0e6;
    const gpu0 = device.gpuInfo(0);
    try out.print(
        "[DSV41-MEGA-SYNTH] world={d} layers={d} H={d} E={d} sh={d} vocab={d} ctas={d} boot={d:.0}ms (mixed cid5/6/{{1,2,33}} + {{17,23}}, apply_rs=0 poison=999)\n",
        .{ world, mc.num_hidden_layers, h, ne, mc.shared_expert_intermediate_size, mc.vocab_size, megakernel_mod.resolveMegaCtas(gpu0), boot_ms },
    );

    // Populate KV cache past window_cap=128 (so main_kv + indexer + sparse MLA are active).
    rn.mega_mode = .off;
    var prompt: [132]u32 = undefined;
    for (&prompt, 0..) |*pt, i| pt.* = @intCast((i * 37 + 11) % 1024);
    _ = try rn.forwardStep(&kv, &prompt, 0, null, false);

    // Snapshot exact KV arena bytes per rank after prefill so AQL & MEGA start bit-identically.
    const kv_snaps = try allocator.alloc([]u8, world);
    defer {
        for (kv_snaps) |s| allocator.free(s);
        allocator.free(kv_snaps);
    }
    for (0..world) |ri| {
        const used = kv.ranks[ri].arena.usedBytes();
        kv_snaps[ri] = try allocator.alloc(u8, used);
        try kv.ranks[ri].arena.copyOut(device, kv_snaps[ri], .{ .va = kv.ranks[ri].arena.buf.va, .offset = 0, .size = used });
    }
    const restoreKv = struct {
        fn run(dev: hal.DeviceHAL, kvs: *runner_mod.KvState, snaps: []const []u8) !void {
            for (snaps, 0..) |s, ri| {
                try kvs.ranks[ri].arena.copyIn(dev, .{ .va = kvs.ranks[ri].arena.buf.va, .offset = 0, .size = s.len }, s);
            }
        }
    }.run;

    var ok_all = true;
    const vtok6 = [_]u32{ 17, 29, 43, 59, 71, 83 };
    var am_aql: [6]u32 = undefined;
    var am_mega: [6]u32 = undefined;

    if (want_parity) {
        const v_sz: usize = mc.vocab_size;
        const aql_l6 = try allocator.alloc(f32, 6 * v_sz);
        defer allocator.free(aql_l6);
        const mega_l6 = try allocator.alloc(f32, 6 * v_sz);
        defer allocator.free(mega_l6);

        // 1. m=1 parity at pos=132 (even) and pos=133 (odd: exercises partial_kv / compress_pool).
        for ([_]u32{ 132, 133 }) |pos| {
            const tok = [_]u32{@intCast(pos + 7)};
            try restoreKv(device, &kv, kv_snaps);
            rn.mega_mode = .off;
            try rn.forwardVerifyStep(&kv, &tok, pos, null, aql_l6[0..v_sz], am_aql[0..1]);

            try restoreKv(device, &kv, kv_snaps);
            rn.mega_mode = .on;
            const steps0 = rn.total_megakernel_steps;
            try rn.forwardVerifyStep(&kv, &tok, pos, null, mega_l6[0..v_sz], am_mega[0..1]);
            const steps_d = rn.total_megakernel_steps - steps0;
            const cmp = compareLogitsRow(aql_l6[0..v_sz], mega_l6[0..v_sz]);
            const pass = cmp.finite and steps_d == 1 and cmp.cosine > 0.999 and cmp.argmax_a == cmp.argmax_b;
            if (!pass) ok_all = false;
            try out.print(
                "  PARITY m=1 pos={d}: steps={d} max_abs={e:.4} cos={d:.6} top1=({d} vs {d}) finite={} -> {s}\n",
                .{ pos, steps_d, cmp.max_abs, cmp.cosine, cmp.argmax_a, cmp.argmax_b, cmp.finite, if (pass) "PASS" else "FAIL" },
            );
        }

        // 2. m=6 verify parity at pos=132 (contiguous immediately after prompt[0..132], zero stale KV).
        try restoreKv(device, &kv, kv_snaps);
        rn.mega_mode = .off;
        try rn.forwardVerifyStep(&kv, &vtok6, 132, null, aql_l6, &am_aql);
        try restoreKv(device, &kv, kv_snaps);
        rn.mega_mode = .on;
        const vsteps0 = rn.total_megakernel_steps;
        try rn.forwardVerifyStep(&kv, &vtok6, 132, null, mega_l6, &am_mega);
        const vsteps_d = rn.total_megakernel_steps - vsteps0;
        var v6_min_cos: f64 = 1.0;
        var v6_max_abs: f32 = 0.0;
        var v6_match: usize = 0;
        var v6_finite = true;
        for (0..6) |ti| {
            const cmp = compareLogitsRow(aql_l6[ti * v_sz ..][0..v_sz], mega_l6[ti * v_sz ..][0..v_sz]);
            if (!cmp.finite) v6_finite = false;
            if (cmp.cosine < v6_min_cos) v6_min_cos = cmp.cosine;
            if (cmp.max_abs > v6_max_abs) v6_max_abs = cmp.max_abs;
            if (cmp.argmax_a == cmp.argmax_b) v6_match += 1;
            try out.print(
                "    m=6 ti={d} pos={d}: max_abs={e:.4} cos={d:.6} top1=({d} vs {d})\n",
                .{ ti, 132 + ti, cmp.max_abs, cmp.cosine, cmp.argmax_a, cmp.argmax_b },
            );
        }
        const v6_pass = v6_finite and vsteps_d == 1 and v6_min_cos > 0.999 and v6_match == 6;
        if (!v6_pass) ok_all = false;
        try out.print(
            "  PARITY m=6 pos=132: steps={d} max_abs={e:.4} min_cos={d:.6} top1_match={d}/6 finite={} -> {s}\n",
            .{ vsteps_d, v6_max_abs, v6_min_cos, v6_match, v6_finite, if (v6_pass) "PASS" else "FAIL" },
        );

        // Cross-check AQL m=6 vs sequential AQL 6x(m=1) to isolate AQL batching vs megakernel.
        const seq_l6 = try allocator.alloc(f32, 6 * v_sz);
        defer allocator.free(seq_l6);
        try restoreKv(device, &kv, kv_snaps);
        rn.mega_mode = .off;
        for (0..6) |ti| {
            var am1: [1]u32 = undefined;
            try rn.forwardVerifyStep(&kv, vtok6[ti .. ti + 1], 132 + @as(u32, @intCast(ti)), null, seq_l6[ti * v_sz ..][0..v_sz], &am1);
        }
        var seq_min_cos: f64 = 1.0;
        var seq_max_abs: f32 = 0.0;
        var seq_match_mega: usize = 0;
        for (0..6) |ti| {
            const cmp = compareLogitsRow(seq_l6[ti * v_sz ..][0..v_sz], mega_l6[ti * v_sz ..][0..v_sz]);
            if (cmp.cosine < seq_min_cos) seq_min_cos = cmp.cosine;
            if (cmp.max_abs > seq_max_abs) seq_max_abs = cmp.max_abs;
            if (cmp.argmax_a == cmp.argmax_b) seq_match_mega += 1;
        }
        try out.print(
            "  PARITY m=6 vs AQL_6x(m=1): max_abs={e:.4} min_cos={d:.6} top1_match={d}/6\n",
            .{ seq_max_abs, seq_min_cos, seq_match_mega },
        );
    }

    // 3. Latency timing (exact per-layer measurement; caller computes L=4/L=8 slope).
    const bench_m1 = struct {
        fn run(io_i: std.Io, r: *runner_mod.Runner, kvs: *runner_mod.KvState, mode: util.env.AutoToggle, wu: usize, it: usize) !f64 {
            r.mega_mode = mode;
            const tok = [_]u32{42};
            for (0..wu) |i| _ = try r.forwardStep(kvs, &tok, 132 + @as(u32, @intCast(i & 1)), null, false);
            const t0 = std.Io.Timestamp.now(io_i, .awake);
            for (0..it) |i| _ = try r.forwardStep(kvs, &tok, 132 + @as(u32, @intCast(i & 1)), null, false);
            return @as(f64, @floatFromInt(t0.durationTo(std.Io.Timestamp.now(io_i, .awake)).nanoseconds)) / (1.0e6 * @as(f64, @floatFromInt(it)));
        }
    }.run;
    const bench_m6 = struct {
        fn run(io_i: std.Io, r: *runner_mod.Runner, kvs: *runner_mod.KvState, mode: util.env.AutoToggle, tok6: []const u32, am6: []u32, wu: usize, it: usize) !f64 {
            r.mega_mode = mode;
            for (0..wu) |_| try r.forwardVerifyStep(kvs, tok6, 132, null, null, am6);
            const t0 = std.Io.Timestamp.now(io_i, .awake);
            for (0..it) |_| try r.forwardVerifyStep(kvs, tok6, 132, null, null, am6);
            return @as(f64, @floatFromInt(t0.durationTo(std.Io.Timestamp.now(io_i, .awake)).nanoseconds)) / (1.0e6 * @as(f64, @floatFromInt(it)));
        }
    }.run;

    const aql_m1_ms = try bench_m1(io, &rn, &kv, .off, warmup, iters);
    const mega_m1_ms = try bench_m1(io, &rn, &kv, .on, warmup, iters);
    const aql_m6_ms = try bench_m6(io, &rn, &kv, .off, &vtok6, &am_aql, warmup, iters);
    const mega_m6_ms = try bench_m6(io, &rn, &kv, .on, &vtok6, &am_mega, warmup, iters);
    try out.print(
        "  LATENCY (L={d}, iters={d}): AQL m=1={d:.3}ms MEGA m=1={d:.3}ms ({d:.2}x) | AQL m=6={d:.3}ms MEGA m=6={d:.3}ms ({d:.2}x) | mega_steps={d}\n",
        .{
            n_layers,
            iters,
            aql_m1_ms,
            mega_m1_ms,
            aql_m1_ms / mega_m1_ms,
            aql_m6_ms,
            mega_m6_ms,
            aql_m6_ms / mega_m6_ms,
            rn.total_megakernel_steps,
        },
    );

    if (prof_bufs[0] != null) {
        const zeros: [32]u64 = @splat(0);
        var prof_outs: [abi.HIX2_TP_MAX_WORLD][32]u64 = @splat(@splat(0));
        const tpm: f64 = 100_000.0; // gfx1030 wall-clock 100 MHz (100,000 ticks/ms)
        rn.mega_mode = .on;
        try restoreKv(device, &kv, kv_snaps);
        for (0..world) |ri| try device.copyH2D(prof_bufs[ri].?, 0, std.mem.sliceAsBytes(&zeros));
        const tok1 = [_]u32{42};
        _ = try rn.forwardStep(&kv, &tok1, 132, null, false);
        for (0..world) |ri| try device.copyD2H(std.mem.sliceAsBytes(&prof_outs[ri]), prof_bufs[ri].?, 0);
        const lbl1 = if (n_layers == 4) "m=1 (L=4)" else "m=1 (L=8)";
        try printMegaProfileBuckets(out, lbl1, prof_outs[0], tpm);
        try printMegaRankSkew(out, lbl1, prof_outs[0..world], tpm);

        try restoreKv(device, &kv, kv_snaps);
        for (0..world) |ri| try device.copyH2D(prof_bufs[ri].?, 0, std.mem.sliceAsBytes(&zeros));
        try rn.forwardVerifyStep(&kv, &vtok6, 132, null, null, &am_mega);
        for (0..world) |ri| try device.copyD2H(std.mem.sliceAsBytes(&prof_outs[ri]), prof_bufs[ri].?, 0);
        const lbl6 = if (n_layers == 4) "m=6 (L=4)" else "m=6 (L=8)";
        try printMegaProfileBuckets(out, lbl6, prof_outs[0], tpm);
        try printMegaRankSkew(out, lbl6, prof_outs[0..world], tpm);
    }
    try out.flush();
    return .{
        .aql_m1_ms = aql_m1_ms,
        .mega_m1_ms = mega_m1_ms,
        .aql_m6_ms = aql_m6_ms,
        .mega_m6_ms = mega_m6_ms,
        .ok = ok_all,
    };
}

pub fn runBenchDeepSeek41Mega(
    allocator: std.mem.Allocator,
    io: std.Io,
    device: hal.DeviceHAL,
    topo: hal.TopologyInfo,
    gpu_list: []const u32,
    q: hal.QueueHandle,
    sig: *hal.Signal,
    hsaco_dir: []const u8,
    mem_kind: hal.MemKind,
    iters_in: u32,
    out: anytype,
) !void {
    if (gpu_list.len == 0 or gpu_list.len > abi.HIX2_TP_MAX_WORLD) return error.UnsupportedTpWorld;
    const iters: usize = @max(@as(usize, iters_in), 5);
    const r4 = try runBenchDeepSeek41MegaCase(allocator, io, device, topo, gpu_list, q, sig, hsaco_dir, mem_kind, 4, iters, true, true, out);
    const r8 = try runBenchDeepSeek41MegaCase(allocator, io, device, topo, gpu_list, q, sig, hsaco_dir, mem_kind, 8, iters, false, false, out);

    const extrap = struct {
        fn calc(t4: f64, t8: f64) struct { fixed: f64, slope: f64, t40: f64 } {
            const slope = (t8 - t4) / 4.0;
            const fixed = t4 - 4.0 * slope;
            return .{ .fixed = fixed, .slope = slope, .t40 = fixed + 40.0 * slope };
        }
    }.calc;
    const em1_a = extrap(r4.aql_m1_ms, r8.aql_m1_ms);
    const em1_m = extrap(r4.mega_m1_ms, r8.mega_m1_ms);
    const em6_a = extrap(r4.aql_m6_ms, r8.aql_m6_ms);
    const em6_m = extrap(r4.mega_m6_ms, r8.mega_m6_ms);
    try out.print(
        "  SLOPE EXTRAP (L=4 vs L=8 -> 40L = fixed + 40*slope):\n" ++
            "    AQL  m=1: fixed={d:.3}ms slope={d:.3}ms/L -> ~{d:.2} ms/40L ({d:.1} tok/s)\n" ++
            "    MEGA m=1: fixed={d:.3}ms slope={d:.3}ms/L -> ~{d:.2} ms/40L ({d:.1} tok/s) | speedup={d:.2}x\n" ++
            "    AQL  m=6: fixed={d:.3}ms slope={d:.3}ms/L -> ~{d:.2} ms/40L\n" ++
            "    MEGA m=6: fixed={d:.3}ms slope={d:.3}ms/L -> ~{d:.2} ms/40L | speedup={d:.2}x\n",
        .{
            em1_a.fixed,           em1_a.slope, em1_a.t40,   1000.0 / em1_a.t40,
            em1_m.fixed,           em1_m.slope, em1_m.t40,   1000.0 / em1_m.t40,
            em1_a.t40 / em1_m.t40, em6_a.fixed, em6_a.slope, em6_a.t40,
            em6_m.fixed,           em6_m.slope, em6_m.t40,   em6_a.t40 / em6_m.t40,
        },
    );
    try out.flush();
    if (!r4.ok or !r8.ok) return error.MegakernelParityMismatch;
}
