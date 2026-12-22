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
const mtp_mod = @import("mtp.zig");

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
    v6_gemv_a8_sk16_m8: hal.KernelDesc,
    v6_gemv_a8_bucketed: hal.KernelDesc,
    v6_moe_nax_bucketed: hal.KernelDesc,
    v6_pf_tg_nax_64x64: hal.KernelDesc,
    v6_decode_i8_nosoa: hal.KernelDesc,
    v6_decode_i8_soa: hal.KernelDesc,
    v6_pf_nax_64x32: hal.KernelDesc,
    v6_pf_nax_64x64: hal.KernelDesc,
    v6_mul_row_scale: hal.KernelDesc,
    v6_unrot_out_128: hal.KernelDesc,
    // DSV41 mHC
    embed_gather: hal.KernelDesc,
    rmsnorm: hal.KernelDesc,
    mhc_gates: hal.KernelDesc,
    mhc_gates_p1: hal.KernelDesc,
    mhc_gates_p2: hal.KernelDesc,
    mhc_pre_mix: hal.KernelDesc,
    mhc_combine: hal.KernelDesc,
    mhc_collapse: hal.KernelDesc,
    // DSV41 Sparse MLA
    rope_partial: hal.KernelDesc,
    kv_window_store: hal.KernelDesc,
    compress_pool: hal.KernelDesc,
    indexer_score: hal.KernelDesc,
    indexer_score_b8: hal.KernelDesc,
    indexer_score_nax: hal.KernelDesc,
    indexer_topk: hal.KernelDesc,
    sparse_mla: hal.KernelDesc,
    strided_copy_2d: hal.KernelDesc,
    // DSV41 MoE + LM Head
    router: hal.KernelDesc,
    router_p1: hal.KernelDesc,
    router_p2: hal.KernelDesc,
    clamped_swiglu: hal.KernelDesc,
    moe_accum: hal.KernelDesc,
    dense_bf16_gemv: hal.KernelDesc,
    dense_bf16_gemm: ?hal.KernelDesc,
    moe_bucket: hal.KernelDesc,

    pub fn load(allocator: std.mem.Allocator, io: std.Io, device: hal.DeviceHAL, hsaco_dir: []const u8) !MetalKernels {
        const v6_mod = try device.loadHsacoFile(allocator, io, 0, hsaco_dir, "hi2_v6.hsaco");
        const mhc_mod = try device.loadHsacoFile(allocator, io, 0, hsaco_dir, "dsv41_mhc.hsaco");
        const mla_mod = try device.loadHsacoFile(allocator, io, 0, hsaco_dir, "dsv41_sparse_mla.hsaco");
        const moe_mod = try device.loadHsacoFile(allocator, io, 0, hsaco_dir, "dsv41_moe.hsaco");
        return .{
            .fwht_quant_i8 = try device.getKernel(v6_mod, "hix2_v5_fwht_quant_i8"),
            .v6_gemv_a8 = try device.getKernel(v6_mod, "hix2_v6_gemv_a8"),
            .v6_gemv_a8_sk8 = try device.getKernel(v6_mod, "hix2_v6_gemv_a8_sk8"),
            .v6_gemv_a8_sk16 = try device.getKernel(v6_mod, "hix2_v6_gemv_a8_sk16"),
            .v6_gemv_a8_sk16_m8 = try device.getKernel(v6_mod, "hix2_v6_gemv_a8_sk16_m8"),
            .v6_gemv_a8_bucketed = try device.getKernel(v6_mod, "hix2_v6_gemv_a8_bucketed"),
            .v6_moe_nax_bucketed = try device.getKernel(v6_mod, "hix2_v6_moe_nax_bucketed"),
            .v6_pf_tg_nax_64x64 = try device.getKernel(v6_mod, "hix2_v6_pf_tg_nax_64x64"),
            .v6_decode_i8_nosoa = try device.getKernel(v6_mod, "hix2_v6_decode_to_i8_nosoa"),
            .v6_decode_i8_soa = try device.getKernel(v6_mod, "hix2_v6_decode_to_i8_soa"),
            .v6_pf_nax_64x32 = try device.getKernel(v6_mod, "hix2_v6_pf_nax_64x32"),
            .v6_pf_nax_64x64 = try device.getKernel(v6_mod, "hix2_v6_pf_nax_64x64"),
            .v6_mul_row_scale = try device.getKernel(v6_mod, "hix2_v6_mul_row_scale"),
            .v6_unrot_out_128 = try device.getKernel(v6_mod, "hix2_v6_unrot_out_128"),
            .embed_gather = try device.getKernel(mhc_mod, "hix2_ds41_embed_gather"),
            .rmsnorm = try device.getKernel(mhc_mod, "hix2_ds41_rmsnorm"),
            .mhc_gates = try device.getKernel(mhc_mod, "hix2_ds41_mhc_gates"),
            .mhc_gates_p1 = try device.getKernel(mhc_mod, "hix2_ds41_mhc_gates_p1"),
            .mhc_gates_p2 = try device.getKernel(mhc_mod, "hix2_ds41_mhc_gates_p2"),
            .mhc_pre_mix = try device.getKernel(mhc_mod, "hix2_ds41_mhc_pre_mix"),
            .mhc_combine = try device.getKernel(mhc_mod, "hix2_ds41_mhc_combine"),
            .mhc_collapse = try device.getKernel(mhc_mod, "hix2_ds41_mhc_collapse"),
            .rope_partial = try device.getKernel(mla_mod, "hix2_ds41_rope_partial"),
            .kv_window_store = try device.getKernel(mla_mod, "hix2_ds41_kv_window_store"),
            .compress_pool = try device.getKernel(mla_mod, "hix2_ds41_compress_pool"),
            .indexer_score = try device.getKernel(mla_mod, "hix2_ds41_indexer_score"),
            .indexer_score_b8 = try device.getKernel(mla_mod, "hix2_ds41_indexer_score_b8"),
            .indexer_score_nax = try device.getKernel(mla_mod, "hix2_ds41_indexer_score_nax"),
            .indexer_topk = try device.getKernel(mla_mod, "hix2_ds41_indexer_topk"),
            .sparse_mla = try device.getKernel(mla_mod, "hix2_ds41_sparse_mla"),
            .strided_copy_2d = try device.getKernel(mla_mod, "hix2_ds41_strided_copy_2d"),
            .router = try device.getKernel(moe_mod, "hix2_ds41_router"),
            .router_p1 = try device.getKernel(moe_mod, "hix2_ds41_router_p1"),
            .router_p2 = try device.getKernel(moe_mod, "hix2_ds41_router_p2"),
            .clamped_swiglu = try device.getKernel(moe_mod, "hix2_ds41_clamped_swiglu"),
            .moe_accum = try device.getKernel(moe_mod, "hix2_ds41_moe_accum"),
            .dense_bf16_gemv = try device.getKernel(moe_mod, "hix2_ds41_dense_bf16_gemv"),
            .dense_bf16_gemm = device.getKernel(moe_mod, "hix2_ds41_dense_bf16_gemm") catch null,
            .moe_bucket = try device.getKernel(moe_mod, "hix2_ds41_moe_bucket"),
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
        const blk_x: u32 = if (is_sk8) 256 else 64;
        try launch(c, c.k.v6_gemv_a8, .{ (r_total + 15) / 16, m_tokens, 1 }, .{ blk_x, 1, 1 }, abi.Hix2V5GemvA8Args{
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

    // 2b. NAX batched indexer score parity (m=40, kv=160, causal + cand_mask)
    {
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
        try launch(c, c.k.indexer_score_nax, .{ (NKV + 31) / 32, (NM + 31) / 32, 1 }, .{ 256, 1, 1 }, abi.Hix2Ds41IndexerScoreArgs{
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
        try out.print("[PASS] dsv41_indexer_score_nax (40x160 causal+mask max_abs={e:.3})\n", .{max_err});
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

    try launch(c, c.k.v6_moe_nax_bucketed, .{ (B_R + 63) / 64, B_NE, 1 }, .{ 256, 1, 1 }, abi.Hix2V6BucketGemvArgs{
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
    const k = try MetalKernels.load(allocator, io, device, hsaco_dir);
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
    try testHi2V6Case(c, "hi2v6_metal_gemv_rotout128", 2, 256, 512, &mix_cids, 128, true, 0, false, out);
    try testHi2V6Case(c, "hi2v6_metal_gemv_blk128", 1, 128, 512, &.{18}, 1, true, 128, false, out);
    try testHi2V6Case(c, "hi2v6_metal_pf_nax_cid20", 64, 256, 512, &.{20}, 1, true, 0, true, out);
    try testHi2V6Case(c, "hi2v6_metal_pf_nax_mixed_aos", 64, 256, 512, &mix_cids, 1, true, 0, true, out);
    try testHi2V6Case(c, "hi2v6_metal_pf_nax_dsv41_aos", 64, 256, 512, &dsv41_cids, 1, true, 0, true, out);
    try testHi2V6Case(c, "hi2v6_metal_pf_nax_64x64_dsv41_aos", 64, 256, 512, &dsv41_cids, 1, true, 0, true, out);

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
    }
    try out.print("[PASS] deepseek41: all HI2 v6.2 + mHC + Sparse MLA + MoE Metal parity tests passed\n", .{});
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
    const iters: u32 = if (iters_in > 0) @min(iters_in, 40) else 10;
    const batch: u32 = 16;
    const k = try MetalKernels.load(allocator, io, device, hsaco_dir);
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
    for (0..3) |_| {
        for (0..batch) |_| {
            try device.submitKernelEx(q, k.v6_gemv_a8_sk8, .{ R / 16, 1, 1 }, .{ 256, 1, 1 }, 0, std.mem.asBytes(&d_args), null, .{ .flush_doorbell = false });
        }
        try device.submitBarrier(q, &.{}, sig);
        try device.waitSignal(q, sig, 5_000_000_000);
    }
    const t0 = std.Io.Timestamp.now(io, .awake);
    for (0..iters) |_| {
        for (0..batch) |_| {
            try device.submitKernelEx(q, k.v6_gemv_a8_sk8, .{ R / 16, 1, 1 }, .{ 256, 1, 1 }, 0, std.mem.asBytes(&d_args), null, .{ .flush_doorbell = false });
        }
        try device.submitBarrier(q, &.{}, sig);
        try device.waitSignal(q, sig, 5_000_000_000);
    }
    const gemv_ms = @as(f64, @floatFromInt(t0.durationTo(std.Io.Timestamp.now(io, .awake)).nanoseconds)) / (1.0e6 * @as(f64, @floatFromInt(iters * batch)));
    const bw_gbs = (@as(f64, @floatFromInt(synth.blob.len)) / 1.0e9) / (gemv_ms * 1.0e-3);

    const t_sk16 = std.Io.Timestamp.now(io, .awake);
    for (0..iters) |_| {
        for (0..batch) |_| {
            try device.submitKernelEx(q, k.v6_gemv_a8_sk16, .{ R / 16, 1, 1 }, .{ 512, 1, 1 }, 0, std.mem.asBytes(&d_args), null, .{ .flush_doorbell = false });
        }
        try device.submitBarrier(q, &.{}, sig);
        try device.waitSignal(q, sig, 5_000_000_000);
    }
    const sk16_ms = @as(f64, @floatFromInt(t_sk16.durationTo(std.Io.Timestamp.now(io, .awake)).nanoseconds)) / (1.0e6 * @as(f64, @floatFromInt(iters * batch)));
    const sk16_bw = (@as(f64, @floatFromInt(synth.blob.len)) / 1.0e9) / (sk16_ms * 1.0e-3);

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
            try device.submitKernelEx(q, k.v6_gemv_a8_sk16, .{ R / 16, 6, 1 }, .{ 512, 1, 1 }, 0, std.mem.asBytes(&d6_args), null, .{ .flush_doorbell = false });
        }
        try device.submitBarrier(q, &.{}, sig);
        try device.waitSignal(q, sig, 5_000_000_000);
    }
    const sk16_6x_ms = @as(f64, @floatFromInt(t_sk16_6x.durationTo(std.Io.Timestamp.now(io, .awake)).nanoseconds)) / (1.0e6 * @as(f64, @floatFromInt(iters * batch)));

    const t_sk16_m6 = std.Io.Timestamp.now(io, .awake);
    for (0..iters) |_| {
        for (0..batch) |_| {
            try device.submitKernelEx(q, k.v6_gemv_a8_sk16_m8, .{ R / 16, 1, 1 }, .{ 512, 1, 1 }, 0, std.mem.asBytes(&d6_args), null, .{ .flush_doorbell = false });
        }
        try device.submitBarrier(q, &.{}, sig);
        try device.waitSignal(q, sig, 5_000_000_000);
    }
    const sk16_m6_ms = @as(f64, @floatFromInt(t_sk16_m6.durationTo(std.Io.Timestamp.now(io, .awake)).nanoseconds)) / (1.0e6 * @as(f64, @floatFromInt(iters * batch)));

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
    const pf_ms = @as(f64, @floatFromInt(t1.durationTo(std.Io.Timestamp.now(io, .awake)).nanoseconds)) / (1.0e6 * @as(f64, @floatFromInt(iters)));
    const tflops = (2.0 * @as(f64, M_PF) * @as(f64, R) * @as(f64, K) / 1.0e12) / (pf_ms * 1.0e-3);

    const t_p1 = std.Io.Timestamp.now(io, .awake);
    for (0..iters) |_| {
        try device.submitKernelEx(q, k.v6_decode_i8_nosoa, dec_grid, .{ 256, 1, 1 }, 0, std.mem.asBytes(&dec_args), null, .{ .flush_doorbell = false });
        try device.submitBarrier(q, &.{}, sig);
        try device.waitSignal(q, sig, 5_000_000_000);
    }
    const p1_ms = @as(f64, @floatFromInt(t_p1.durationTo(std.Io.Timestamp.now(io, .awake)).nanoseconds)) / (1.0e6 * @as(f64, @floatFromInt(iters)));

    const t_p2 = std.Io.Timestamp.now(io, .awake);
    for (0..iters) |_| {
        try device.submitKernelEx(q, k.v6_pf_nax_64x32, pf_grid, .{ 128, 1, 1 }, 0, std.mem.asBytes(&pf_args), null, .{ .flush_doorbell = false });
        try device.submitBarrier(q, &.{}, sig);
        try device.waitSignal(q, sig, 5_000_000_000);
    }
    const p2_ms = @as(f64, @floatFromInt(t_p2.durationTo(std.Io.Timestamp.now(io, .awake)).nanoseconds)) / (1.0e6 * @as(f64, @floatFromInt(iters)));

    const pf64_grid: [3]u32 = .{ (R + 63) / 64, (M_PF + 63) / 64, 1 };
    const t_p2_64 = std.Io.Timestamp.now(io, .awake);
    for (0..iters) |_| {
        try device.submitKernelEx(q, k.v6_pf_nax_64x64, pf64_grid, .{ 128, 1, 1 }, 0, std.mem.asBytes(&pf_args), null, .{ .flush_doorbell = false });
        try device.submitBarrier(q, &.{}, sig);
        try device.waitSignal(q, sig, 5_000_000_000);
    }
    const p2_64_ms = @as(f64, @floatFromInt(t_p2_64.durationTo(std.Io.Timestamp.now(io, .awake)).nanoseconds)) / (1.0e6 * @as(f64, @floatFromInt(iters)));
    const p2_64_tflops = (2.0 * @as(f64, M_PF) * @as(f64, R) * @as(f64, K) / 1.0e12) / (p2_64_ms * 1.0e-3);

    var tg_pf_args = d_args;
    tg_pf_args.m_tokens = M_PF;
    const t_tg = std.Io.Timestamp.now(io, .awake);
    for (0..iters) |_| {
        try device.submitKernelEx(q, k.v6_pf_tg_nax_64x64, .{ (R + 63) / 64, (M_PF + 63) / 64, 1 }, .{ 256, 1, 1 }, 0, std.mem.asBytes(&tg_pf_args), null, .{ .flush_doorbell = false });
        try device.submitBarrier(q, &.{}, sig);
        try device.waitSignal(q, sig, 5_000_000_000);
    }
    const tg_ms = @as(f64, @floatFromInt(t_tg.durationTo(std.Io.Timestamp.now(io, .awake)).nanoseconds)) / (1.0e6 * @as(f64, @floatFromInt(iters)));
    const tg_tflops = (2.0 * @as(f64, M_PF) * @as(f64, R) * @as(f64, K) / 1.0e12) / (tg_ms * 1.0e-3);

    var synth_p8 = try buildSynthV6(allocator, R, K, &.{23}, 1, true, 0, 0xCAFE_1111);
    defer synth_p8.deinit();
    const blob_p8 = try arena.allocUpload(device, synth_p8.blob, 256);
    var desc_p8_h: [1]abi.Hix2Hi2V6Desc = undefined;
    try hi2_blob.fillV6DescsFromBlob(synth_p8.blob, blob_p8.va, &desc_p8_h);
    const desc_p8_d = try arena.allocUpload(device, std.mem.sliceAsBytes(&desc_p8_h), 128);
    var d_args_p8 = d_args;
    d_args_p8.desc_va = desc_p8_d.va;
    const t_p8 = std.Io.Timestamp.now(io, .awake);
    for (0..iters) |_| {
        for (0..batch) |_| {
            try device.submitKernelEx(q, k.v6_gemv_a8_sk8, .{ R / 16, 1, 1 }, .{ 256, 1, 1 }, 0, std.mem.asBytes(&d_args_p8), null, .{ .flush_doorbell = false });
        }
        try device.submitBarrier(q, &.{}, sig);
        try device.waitSignal(q, sig, 5_000_000_000);
    }
    const p8_ms = @as(f64, @floatFromInt(t_p8.durationTo(std.Io.Timestamp.now(io, .awake)).nanoseconds)) / (1.0e6 * @as(f64, @floatFromInt(iters * batch)));
    const p8_bw = (@as(f64, @floatFromInt(synth_p8.blob.len)) / 1.0e9) / (p8_ms * 1.0e-3);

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
    const t_mb1 = std.Io.Timestamp.now(io, .awake);
    for (0..iters) |_| {
        try device.submitKernelEx(q, k.v6_gemv_a8_bucketed, .{ (mb_r + 15) / 16, mb_ne, 1 }, .{ 256, 1, 1 }, 0, std.mem.asBytes(&mb_args), null, .{ .flush_doorbell = false });
        try device.submitBarrier(q, &.{}, sig);
        try device.waitSignal(q, sig, 5_000_000_000);
    }
    const mb1_ms = @as(f64, @floatFromInt(t_mb1.durationTo(std.Io.Timestamp.now(io, .awake)).nanoseconds)) / (1.0e6 * @as(f64, @floatFromInt(iters)));

    const t_mb2 = std.Io.Timestamp.now(io, .awake);
    for (0..iters) |_| {
        try device.submitKernelEx(q, k.v6_moe_nax_bucketed, .{ (mb_r + 63) / 64, mb_ne, 1 }, .{ 256, 1, 1 }, 0, std.mem.asBytes(&mb_args), null, .{ .flush_doorbell = false });
        try device.submitBarrier(q, &.{}, sig);
        try device.waitSignal(q, sig, 5_000_000_000);
    }
    const mb2_ms = @as(f64, @floatFromInt(t_mb2.durationTo(std.Io.Timestamp.now(io, .awake)).nanoseconds)) / (1.0e6 * @as(f64, @floatFromInt(iters)));

    // Microbench verify MoE at real DSV4.1 verify batch sizes: m=6 (pairs=36), m=4 (pairs=24), m=1 (sk16 pairs=6)
    var vm6_args = mb_args;
    try device.submitKernel(q, k.moe_bucket, .{ 1, 1, 1 }, .{ 256, 1, 1 }, 0, std.mem.asBytes(&abi.Hix2Ds41MoeBucketArgs{
        .eids_va = mb_eids.va,
        .active_eids_va = mb_ae.va,
        .active_offs_va = mb_ao.va,
        .sorted_pairs_va = mb_sp.va,
        .pairs = 36,
        .n_experts = mb_ne,
    }), sig);
    try device.waitSignal(q, sig, 5_000_000_000);
    vm6_args.max_active_u = 36;
    const t_vm6 = std.Io.Timestamp.now(io, .awake);
    for (0..iters) |_| {
        try device.submitKernelEx(q, k.v6_gemv_a8_bucketed, .{ (mb_r + 15) / 16, 36, 1 }, .{ 256, 1, 1 }, 0, std.mem.asBytes(&vm6_args), null, .{ .flush_doorbell = false });
        try device.submitBarrier(q, &.{}, sig);
        try device.waitSignal(q, sig, 5_000_000_000);
    }
    const vm6_ms = @as(f64, @floatFromInt(t_vm6.durationTo(std.Io.Timestamp.now(io, .awake)).nanoseconds)) / (1.0e6 * @as(f64, @floatFromInt(iters)));

    // Microbench MTP MXFP8 gemv vs gemm at m=5 (5120x5120) and MXFP4 MoE gemv at pairs=15 (128 experts, 2304x5120)
    const mk = try mtp_mod.MtpKernels.load(allocator, io, device, hsaco_dir);
    const mxfp_mod = try device.loadHsacoFile(allocator, io, 0, hsaco_dir, "mxfp_gemm.hsaco");
    const mxfp8_gemm_64_k = try device.getKernel(mxfp_mod, "hix2_mxfp8_w8a16_gemm_64x64");
    const mxfp4_gemv_k = try device.getKernel(mxfp_mod, "hix2_mxfp4_gemv_f16");
    const mxfp4_gemm_64_k = try device.getKernel(mxfp_mod, "hix2_mxfp4_gemm_64x64");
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
    const t_mx8_gm = std.Io.Timestamp.now(io, .awake);
    for (0..iters) |_| {
        for (0..batch) |_| {
            try device.submitKernelEx(q, mk.mxfp8_gemm, .{ (K + 63) / 64, 1, 1 }, .{ 128, 1, 1 }, 0, std.mem.asBytes(&mxfp_args), null, .{ .flush_doorbell = false });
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
    const t_mx8_pf = std.Io.Timestamp.now(io, .awake);
    for (0..iters) |_| {
        for (0..batch) |_| {
            try device.submitKernelEx(q, mxfp8_gemm_64_k, .{ (K + 63) / 64, (M_PF + 63) / 64, 1 }, .{ 128, 1, 1 }, 0, std.mem.asBytes(&mxfp_pf_args), null, .{ .flush_doorbell = false });
        }
        try device.submitBarrier(q, &.{}, sig);
        try device.waitSignal(q, sig, 5_000_000_000);
    }
    const mx8_pf_ms = @as(f64, @floatFromInt(t_mx8_pf.durationTo(std.Io.Timestamp.now(io, .awake)).nanoseconds)) / (1.0e6 * @as(f64, @floatFromInt(iters * batch)));
    const mx8_pf_tf = (2.0 * @as(f64, M_PF) * @as(f64, K) * @as(f64, K)) / (mx8_pf_ms * 1.0e-3 * 1.0e12);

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
    const t_mx4_pf = std.Io.Timestamp.now(io, .awake);
    for (0..iters) |_| {
        for (0..batch) |_| {
            try device.submitKernelEx(q, mxfp4_gemm_64_k, .{ (K + 63) / 64, (M_PF + 63) / 64, 1 }, .{ 128, 1, 1 }, 0, std.mem.asBytes(&mx4_pf_args), null, .{ .flush_doorbell = false });
        }
        try device.submitBarrier(q, &.{}, sig);
        try device.waitSignal(q, sig, 5_000_000_000);
    }
    const mx4_pf_ms = @as(f64, @floatFromInt(t_mx4_pf.durationTo(std.Io.Timestamp.now(io, .awake)).nanoseconds)) / (1.0e6 * @as(f64, @floatFromInt(iters * batch)));
    const mx4_pf_tf = (2.0 * @as(f64, M_PF) * @as(f64, K) * @as(f64, K)) / (mx4_pf_ms * 1.0e-3 * 1.0e12);

    // MXFP4 MoE M=1024 (384 experts, 2304x5120)
    const mb_tk: u32 = 6;
    const mx4_sorted = try arena.alloc((mb_pairs + mb_ne * 32) * 4, 128);
    const mx4_eids_blk = mb_ae;
    const mx4_npad = try arena.alloc(64, 64);
    const mx4_q_bytes_per_exp: usize = @as(usize, mb_r) * (K / 2);
    const mx4_sc_bytes_per_exp: usize = @as(usize, mb_r) * (K / 32);
    const mx4_n_exp_alloc: u32 = if (device.gpuInfo(0).vram_bytes >= 8 * 1024 * 1024 * 1024) mb_ne else 64;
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
    const mx4_moe_blocks: u32 = ((mb_pairs + mx4_n_exp_alloc * 31) / 32) + 1;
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
    const t_mx4_moe = std.Io.Timestamp.now(io, .awake);
    for (0..iters) |_| {
        try device.submitKernelEx(q, mk.mxfp4_moe_gemm, .{ (mb_r + 63) / 64, mx4_moe_blocks, 1 }, .{ 128, 1, 1 }, 0, std.mem.asBytes(&mx4_moe_args), null, .{ .flush_doorbell = false });
        try device.submitBarrier(q, &.{}, sig);
        try device.waitSignal(q, sig, 5_000_000_000);
    }
    const mx4_moe_ms = @as(f64, @floatFromInt(t_mx4_moe.durationTo(std.Io.Timestamp.now(io, .awake)).nanoseconds)) / (1.0e6 * @as(f64, @floatFromInt(iters)));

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

    const t_ix64_nax = std.Io.Timestamp.now(io, .awake);
    for (0..5) |_| {
        try device.submitKernelEx(q, k.indexer_score_nax, .{ (idx_kv_len + 31) / 32, 2, 1 }, .{ 256, 1, 1 }, 0, std.mem.asBytes(&idx64_args), null, .{ .flush_doorbell = false });
        try device.submitBarrier(q, &.{}, sig);
        try device.waitSignal(q, sig, 5_000_000_000);
    }
    const ix64_nax_ms = @as(f64, @floatFromInt(t_ix64_nax.durationTo(std.Io.Timestamp.now(io, .awake)).nanoseconds)) / (1.0e6 * 5.0);

    try out.print(
        "[dsv41-kernel-bench] 5120x5120 dsv41-v6.2 (blob={d:.2} MiB):\n" ++
            "  gemv_m1_dsv41 (sk8):   {d:.3} ms ({d:.1} GB/s)\n" ++
            "  gemv_m1_dsv41 (sk16):  {d:.3} ms ({d:.1} GB/s)\n" ++
            "  gemv_m6_dsv41 (6x vs m8): {d:.3} ms vs {d:.3} ms\n" ++
            "  gemv_m1_plain8_soa:    {d:.3} ms ({d:.1} GB/s)\n" ++
            "  lm_head_bf16 (m1/m6):  {d:.3} ms ({d:.1} GB/s) | m6_batched={d:.3} ms\n" ++
            "  fwht_quant_m1:         {d:.4} ms\n" ++
            "  sparse_mla_m1 (640k):  {d:.3} ms\n" ++
            "  twopass_nax_m{d}:     {d:.3} ms ({d:.2} TFLOP/s) [p1={d:.3} ms + p2_64x32={d:.3} ms | p2_64x64={d:.3} ms ({d:.2} TF)]\n" ++
            "  fused_tgnax_m{d}:      {d:.3} ms ({d:.2} TFLOP/s)\n",
        .{
            @as(f64, @floatFromInt(synth.blob.len)) / (1024.0 * 1024.0),
            gemv_ms,
            bw_gbs,
            sk16_ms,
            sk16_bw,
            sk16_6x_ms,
            sk16_m6_ms,
            p8_ms,
            p8_bw,
            lm_ms,
            lm_gb / (lm_ms * 1.0e-3),
            lm6_ms,
            fw_ms,
            mla_ms,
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
        "  moe_m1024_384x2304x5k: simt={d:.2} ms vs tg_nax={d:.2} ms | mxfp4_moe_nax={d:.2} ms\n" ++
            "  verify_moe_m6 (36p):   {d:.3} ms\n" ++
            "  mtp_mxfp8_m5 (5k):     gemv={d:.3} ms vs gemm_nax={d:.3} ms | m1_gemv={d:.3} ms | markov_5x={d:.3} ms\n" ++
            "  mxfp_pf_nax_m{d} (5k): mxfp8={d:.3} ms ({d:.2} TF) | mxfp4={d:.3} ms ({d:.2} TF) | m1_fp4={d:.3} ms\n" ++
            "  indexer_32k_m1:        1w={d:.3} ms vs b8_sharedQ={d:.3} ms | pf_m64={d:.2} ms vs nax={d:.2} ms\n" ++
            "  mhc_gates_m1 (24x20K): 1tg={d:.4} ms vs split64={d:.4} ms\n" ++
            "  router_m1 (384x5120):  1tg={d:.4} ms vs split48={d:.4} ms\n",
        .{
            mb1_ms,
            mb2_ms,
            mx4_moe_ms,
            vm6_ms,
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
            ix1_ms,
            ix8_ms,
            ix64_ms,
            ix64_nax_ms,
            mhc1_ms,
            mhc2_ms,
            rt1_ms,
            rt2_ms,
        },
    );
}
