// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the hix2 project
//! Standalone GPU/Metal parity harness for HI2 v7.0 (`hix2 test hi2-v7 --gpus 0`).
//! Exercises all 9 kernels in `hi2_v7.hsaco` / `hi2_v7.metallib` against the
//! bit-exact CPU reference in `src/quant/hi2_v7.zig`:
//!   - `hix2_v7_decode_to_i8` (cid 40/41/42/43, AoS & SoA, sub-slice r0=16/ns=16)
//!   - `hix2_v7_gemv_{w4nl_perm,mxfp_e2m1_k2,mxfp_e2m1_k3,draft_u2}`
//!   - `hix2_v7_gemm_{w4nl_perm,mxfp_e2m1_k2,mxfp_e2m1_k3}`
//!   - `hix2_v7_apply_epilogue`
//! Covers `input_major` SoA & AoS, `blk_k in {0, 32, 64}`, default & custom `w4nl_lut`,
//! `OutlierStrip` (`x_raw` f16 & f32), `QadDeltaOverlay` (`qad_scale_mult`), and f32/f16 outputs.

const std = @import("std");
const abi = @import("abi");
const util = @import("util");
const hal = @import("../hal/hal.zig");
const arena_mod = @import("../mem/arena.zig");
const hi2_v7 = @import("../quant/hi2_v7.zig");

const xs32 = util.common.xs32;

const Ctx = struct {
    allocator: std.mem.Allocator,
    io: std.Io,
    device: hal.DeviceHAL,
    q: hal.QueueHandle,
    sig: *hal.Signal,
    arena: *arena_mod.VramArena,
    is_metal: bool,
};

const Hi2V7Kernels = struct {
    decode_to_i8: hal.KernelDesc,
    gemv_w4nl_perm: hal.KernelDesc,
    gemv_mxfp_e2m1_k2: hal.KernelDesc,
    gemv_mxfp_e2m1_k3: hal.KernelDesc,
    gemv_draft_u2: hal.KernelDesc,
    gemm_w4nl_perm: hal.KernelDesc,
    gemm_mxfp_e2m1_k2: hal.KernelDesc,
    gemm_mxfp_e2m1_k3: hal.KernelDesc,
    gemm_v6_tri: ?hal.KernelDesc = null,
    gemm_v6_p3sum: ?hal.KernelDesc = null,
    gemm_plain8: ?hal.KernelDesc = null,
    gemm_plain8_bm64: ?hal.KernelDesc = null,
    gemm_plain8_bm64_bn128: ?hal.KernelDesc = null,
    gemm_p3tri_bm64: ?hal.KernelDesc = null,
    apply_epilogue: hal.KernelDesc,

    fn load(allocator: std.mem.Allocator, io: std.Io, device: hal.DeviceHAL, hsaco_dir: []const u8) !Hi2V7Kernels {
        const mod = try device.loadHsacoFile(allocator, io, 0, hsaco_dir, "hi2_v7.hsaco");
        return .{
            .decode_to_i8 = try device.getKernel(mod, "hix2_v7_decode_to_i8"),
            .gemv_w4nl_perm = try device.getKernel(mod, "hix2_v7_gemv_w4nl_perm"),
            .gemv_mxfp_e2m1_k2 = try device.getKernel(mod, "hix2_v7_gemv_mxfp_e2m1_k2"),
            .gemv_mxfp_e2m1_k3 = try device.getKernel(mod, "hix2_v7_gemv_mxfp_e2m1_k3"),
            .gemv_draft_u2 = try device.getKernel(mod, "hix2_v7_gemv_draft_u2"),
            .gemm_w4nl_perm = try device.getKernel(mod, "hix2_v7_gemm_w4nl_perm"),
            .gemm_mxfp_e2m1_k2 = try device.getKernel(mod, "hix2_v7_gemm_mxfp_e2m1_k2"),
            .gemm_mxfp_e2m1_k3 = try device.getKernel(mod, "hix2_v7_gemm_mxfp_e2m1_k3"),
            .gemm_v6_tri = device.getKernel(mod, "hix2_v7_gemm_v6_tri") catch null,
            .gemm_v6_p3sum = device.getKernel(mod, "hix2_v7_gemm_v6_p3sum") catch null,
            .gemm_plain8 = device.getKernel(mod, "hix2_v7_gemm_plain8") catch null,
            .gemm_plain8_bm64 = device.getKernel(mod, "hix2_v7_gemm_plain8_sdot4_bm64_bn64") catch null,
            .gemm_plain8_bm64_bn128 = device.getKernel(mod, "hix2_v7_gemm_plain8_sdot4_bm64_bn128") catch null,
            .gemm_p3tri_bm64 = device.getKernel(mod, "hix2_v7_gemm_p3tri_sdot4_bm64_bn64") catch null,
            .apply_epilogue = try device.getKernel(mod, "hix2_v7_apply_epilogue"),
        };
    }
};

fn launch(c: Ctx, kd: hal.KernelDesc, grid: [3]u32, block: [3]u32, args: anytype) !void {
    try c.device.submitKernel(c.q, kd, grid, block, 0, std.mem.asBytes(&args), c.sig);
    try c.device.waitSignal(c.q, c.sig, 10_000_000_000);
}

fn fillCodes(
    allocator: std.mem.Allocator,
    cid: u8,
    rows: u32,
    cols: u32,
    is_soa: bool,
    seed: u32,
) ![]u32 {
    const spec = try hi2_v7.codeSpecV7(cid);
    const n_rt: usize = rows / hi2_v7.TILE_H_V7;
    const n_kt: usize = cols / hi2_v7.TILE_W_V7;
    const nw: usize = spec.n_words;
    const codes = try allocator.alloc(u32, n_kt * n_rt * nw);
    errdefer allocator.free(codes);
    var rng = seed;
    for (0..n_kt) |kt| {
        for (0..n_rt) |rt| {
            const tid = hi2_v7.inputMajorTileIndex(rt, kt, n_rt, n_kt);
            for (0..nw) |w| {
                const v = xs32(&rng);
                if (is_soa) {
                    codes[hi2_v7.inputMajorSoaWordOffset(rt, kt, w, n_rt, nw)] = v;
                } else {
                    codes[tid * nw + w] = v;
                }
            }
        }
    }
    return codes;
}

fn maxAbsDiff(a: []const f32, b: []const f32) f32 {
    var m: f32 = 0.0;
    for (a, b) |x, y| {
        const d = @abs(x - y);
        if (d > m or std.math.isNan(d)) m = d;
    }
    return m;
}

fn checkF16Out(gpu_h: []const u16, ref_f32: []const f32) !f32 {
    var max_d: f32 = 0.0;
    for (gpu_h, ref_f32) |gh, rf| {
        const gf: f32 = @floatCast(@as(f16, @bitCast(gh)));
        const r_h: f32 = @floatCast(@as(f16, @floatCast(rf)));
        const d = @abs(gf - r_h);
        if (d > max_d or std.math.isNan(d)) max_d = d;
    }
    return max_d;
}

const SynthCase = struct {
    codes_va: u64,
    rs_va: u64,
    qm_va: u64,
    exp_va: u64,
    oi_va: u64,
    ow_va: u64,
    os_va: u64,
    ds_va: u64,
    dz_va: u64,
    desc_va: u64,
    codes: []u32,
    row_scale: []f32,
    qad_mult: []f32,
    exp_bytes: []u8,
    out_idx: [4]u16,
    out_w: []i8,
    out_scale: []u16,
    draft_sc: []u16,
    draft_zp: []u16,
    w4nl_lut: ?[16]i8,
    cid: u8,
    is_soa: bool,
    blk_k: u32,

    fn deinit(self: *SynthCase, allocator: std.mem.Allocator) void {
        allocator.free(self.codes);
        allocator.free(self.row_scale);
        allocator.free(self.qad_mult);
        allocator.free(self.exp_bytes);
        allocator.free(self.out_w);
        allocator.free(self.out_scale);
        allocator.free(self.draft_sc);
        allocator.free(self.draft_zp);
    }

    fn strip(self: *const SynthCase) hi2_v7.OutlierStrip {
        return .{ .k_out = 4, .idx = &self.out_idx, .w = self.out_w, .scale = self.out_scale };
    }

    fn microExp(self: *const SynthCase) hi2_v7.MicroExpU4 {
        return .{ .blk_k = self.blk_k, .packed_u4 = self.exp_bytes };
    }
};

fn buildAndUploadCase(
    c: Ctx,
    cid: u8,
    rows: u32,
    cols: u32,
    is_soa: bool,
    blk_k: u32,
    custom_lut: bool,
    seed: u32,
) !SynthCase {
    const allocator = c.allocator;
    const spec = try hi2_v7.codeSpecV7(cid);
    const codes = try fillCodes(allocator, cid, rows, cols, is_soa, seed);
    errdefer allocator.free(codes);

    var rng = seed ^ 0xA5A5_1234;
    const row_scale = try allocator.alloc(f32, rows);
    errdefer allocator.free(row_scale);
    const qad_mult = try allocator.alloc(f32, rows);
    errdefer allocator.free(qad_mult);
    for (0..rows) |r| {
        row_scale[r] = 0.015 + @as(f32, @floatFromInt(xs32(&rng) % 50)) * 0.002;
        qad_mult[r] = 0.85 + @as(f32, @floatFromInt(xs32(&rng) % 31)) * 0.01;
    }

    const exp_len: usize = if (blk_k > 0) @as(usize, rows) * (cols / blk_k) / 2 else 0;
    const exp_bytes = try allocator.alloc(u8, exp_len);
    errdefer allocator.free(exp_bytes);
    for (exp_bytes) |*eb| {
        const lo: u8 = @intCast(xs32(&rng) % 8);
        const hi: u8 = @intCast(xs32(&rng) % 8);
        eb.* = lo | (hi << 4);
    }

    const out_idx = [4]u16{ 3, 37, 129, 251 };
    const out_w = try allocator.alloc(i8, @as(usize, rows) * 4);
    errdefer allocator.free(out_w);
    const out_scale = try allocator.alloc(u16, rows);
    errdefer allocator.free(out_scale);
    for (0..rows) |r| {
        const sc_f: f16 = @floatCast(0.0625 + @as(f32, @floatFromInt((xs32(&rng) % 8) + 1)) * 0.03125);
        out_scale[r] = @bitCast(sc_f);
        for (0..4) |j| {
            out_w[r * 4 + j] = @intCast(@as(i32, @intCast(xs32(&rng) % 241)) - 120);
        }
    }

    const n_grp: usize = cols / hi2_v7.DRAFT_U2_GROUP_SIZE;
    const ds_len: usize = if (cid == hi2_v7.V7_DRAFT_U2_CODE_ID) @as(usize, rows) * n_grp else 0;
    const draft_sc = try allocator.alloc(u16, ds_len);
    errdefer allocator.free(draft_sc);
    const draft_zp = try allocator.alloc(u16, ds_len);
    errdefer allocator.free(draft_zp);
    for (0..ds_len) |i| {
        draft_sc[i] = @bitCast(@as(f16, @floatCast(0.0625 + @as(f32, @floatFromInt((xs32(&rng) % 10) + 1)) * 0.025)));
        draft_zp[i] = @bitCast(@as(f16, @floatCast(-0.5 + @as(f32, @floatFromInt(xs32(&rng) % 11)) * 0.1)));
    }

    const custom_lut_arr: [16]i8 = .{ 3, 11, 21, 33, 47, 63, 83, 109, -3, -11, -21, -33, -47, -63, -83, -109 };
    const lut_opt: ?[16]i8 = if (custom_lut) custom_lut_arr else null;
    const lut_words = hi2_v7.packLut16Words(lut_opt orelse hi2_v7.DEFAULT_W4NL_LUT);

    const codes_va = (try c.arena.allocUpload(c.device, std.mem.sliceAsBytes(codes), 256)).va;
    const rs_va = (try c.arena.allocUpload(c.device, std.mem.sliceAsBytes(row_scale), 256)).va;
    const qm_va = (try c.arena.allocUpload(c.device, std.mem.sliceAsBytes(qad_mult), 256)).va;
    const exp_va: u64 = if (exp_bytes.len > 0) (try c.arena.allocUpload(c.device, exp_bytes, 256)).va else 0;
    const oi_va = (try c.arena.allocUpload(c.device, std.mem.sliceAsBytes(&out_idx), 256)).va;
    const ow_va = (try c.arena.allocUpload(c.device, std.mem.sliceAsBytes(out_w), 256)).va;
    const os_va = (try c.arena.allocUpload(c.device, std.mem.sliceAsBytes(out_scale), 256)).va;
    const ds_va: u64 = if (draft_sc.len > 0) (try c.arena.allocUpload(c.device, std.mem.sliceAsBytes(draft_sc), 256)).va else 0;
    const dz_va: u64 = if (draft_zp.len > 0) (try c.arena.allocUpload(c.device, std.mem.sliceAsBytes(draft_zp), 256)).va else 0;

    var flags: u32 = abi.HIX2_HI2V7_FLAG_HAS_OUTLIER_STRIP | abi.HIX2_HI2V7_FLAG_HAS_QAD_SCALE_MULT;
    if (is_soa) flags |= abi.HIX2_HI2V7_FLAG_SOA;
    if (blk_k > 0) flags |= abi.HIX2_HI2V7_FLAG_HAS_MICRO_EXP_U4;
    if (custom_lut) flags |= abi.HIX2_HI2V7_FLAG_HAS_W4NL_LUT;

    const desc = abi.Hix2Hi2V7Desc{
        .codes_va = codes_va,
        .row_scale_va = rs_va,
        .qad_scale_mult_va = qm_va,
        .exp_u4_va = exp_va,
        .out_idx_va = oi_va,
        .out_w_va = ow_va,
        .out_scale_va = os_va,
        .draft_scale_va = ds_va,
        .draft_zp_va = dz_va,
        .w4nl_lut_words = lut_words,
        .r_total = rows,
        .k_cols = cols,
        .n_words = spec.n_words,
        .flags = flags,
        .blk_k = blk_k,
        .rot_in = 128,
        .rot_out = 1,
        .k_out = 4,
        .uniform_cid = cid,
        .tile_order = abi.HIX2_HI2V7_TILE_ORDER_INPUT_MAJOR,
        .col_seed = hi2_v7.SEED_COL,
        .row_seed = hi2_v7.SEED_ROW_V6,
        ._pad0 = 0,
    };
    const desc_va = (try c.arena.allocUpload(c.device, std.mem.asBytes(&desc), 256)).va;

    return .{
        .codes_va = codes_va,
        .rs_va = rs_va,
        .qm_va = qm_va,
        .exp_va = exp_va,
        .oi_va = oi_va,
        .ow_va = ow_va,
        .os_va = os_va,
        .ds_va = ds_va,
        .dz_va = dz_va,
        .desc_va = desc_va,
        .codes = codes,
        .row_scale = row_scale,
        .qad_mult = qad_mult,
        .exp_bytes = exp_bytes,
        .out_idx = out_idx,
        .out_w = out_w,
        .out_scale = out_scale,
        .draft_sc = draft_sc,
        .draft_zp = draft_zp,
        .w4nl_lut = lut_opt,
        .cid = cid,
        .is_soa = is_soa,
        .blk_k = blk_k,
    };
}

pub fn runTestHi2V7(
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
    var arena = try arena_mod.VramArena.init(device, 0, 32 * 1024 * 1024, mem_kind);
    defer arena.deinit(device);

    const k = try Hi2V7Kernels.load(allocator, io, device, hsaco_dir);
    const c = Ctx{
        .allocator = allocator,
        .io = io,
        .device = device,
        .q = q,
        .sig = sig,
        .arena = &arena,
        .is_metal = is_metal,
    };

    const rows: u32 = 32;
    const cols: u32 = 256;
    const m_tokens: u32 = 6;

    // Shared activations (post-FWHT i8 + row scale + unrotated raw f16 & f32).
    const x_i8 = try allocator.alloc(i8, @as(usize, m_tokens) * cols);
    defer allocator.free(x_i8);
    const x_raw_f32 = try allocator.alloc(f32, @as(usize, m_tokens) * cols);
    defer allocator.free(x_raw_f32);
    const x_raw_f16 = try allocator.alloc(u16, @as(usize, m_tokens) * cols);
    defer allocator.free(x_raw_f16);
    var rng: u32 = 0x1234_5678;
    for (0..x_i8.len) |i| {
        const qv: i8 = @intCast(@as(i32, @intCast(xs32(&rng) % 63)) - 31);
        x_i8[i] = qv;
        const rf: f32 = @as(f32, @floatFromInt(qv)) * 0.0625;
        const rh: f16 = @floatCast(rf);
        x_raw_f16[i] = @bitCast(rh);
        x_raw_f32[i] = @floatCast(rh);
    }
    const x_sc = try allocator.alloc(f32, m_tokens);
    defer allocator.free(x_sc);
    for (x_sc, 0..) |*s, i| s.* = 0.04 + @as(f32, @floatFromInt(i)) * 0.015;

    const x_i8_va = (try arena.allocUpload(device, std.mem.sliceAsBytes(x_i8), 256)).va;
    const x_sc_va = (try arena.allocUpload(device, std.mem.sliceAsBytes(x_sc), 256)).va;
    const x_raw_f32_va = (try arena.allocUpload(device, std.mem.sliceAsBytes(x_raw_f32), 256)).va;
    const x_raw_f16_va = (try arena.allocUpload(device, std.mem.sliceAsBytes(x_raw_f16), 256)).va;

    const ref_i8 = try allocator.alloc(i8, @as(usize, rows) * cols);
    defer allocator.free(ref_i8);
    const got_i8 = try allocator.alloc(i8, @as(usize, rows) * cols);
    defer allocator.free(got_i8);
    const ref_f32 = try allocator.alloc(f32, @as(usize, m_tokens) * rows);
    defer allocator.free(ref_f32);
    const got_f32 = try allocator.alloc(f32, @as(usize, m_tokens) * rows);
    defer allocator.free(got_f32);
    const got_f16 = try allocator.alloc(u16, @as(usize, m_tokens) * rows);
    defer allocator.free(got_f16);

    const configs = [_]struct { cid: u8, name: []const u8, is_soa: bool, blk_k: u32, custom_lut: bool, seed: u32 }{
        .{ .cid = hi2_v7.V7_W4NL_PERM_CODE_ID, .name = "w4nl_perm_aos_blk0", .is_soa = false, .blk_k = 0, .custom_lut = false, .seed = 0x101 },
        .{ .cid = hi2_v7.V7_W4NL_PERM_CODE_ID, .name = "w4nl_perm_soa_blk32_lut", .is_soa = true, .blk_k = 32, .custom_lut = true, .seed = 0x102 },
        .{ .cid = hi2_v7.V7_MXFP_E2M1_K2_CODE_ID, .name = "mxfp_e2m1_k2_aos_blk32", .is_soa = false, .blk_k = 32, .custom_lut = false, .seed = 0x201 },
        .{ .cid = hi2_v7.V7_MXFP_E2M1_K2_CODE_ID, .name = "mxfp_e2m1_k2_soa_blk64", .is_soa = true, .blk_k = 64, .custom_lut = false, .seed = 0x202 },
        .{ .cid = hi2_v7.V7_MXFP_E2M1_K3_CODE_ID, .name = "mxfp_e2m1_k3_aos_blk64", .is_soa = false, .blk_k = 64, .custom_lut = false, .seed = 0x301 },
        .{ .cid = hi2_v7.V7_MXFP_E2M1_K3_CODE_ID, .name = "mxfp_e2m1_k3_soa_blk32", .is_soa = true, .blk_k = 32, .custom_lut = false, .seed = 0x302 },
        .{ .cid = hi2_v7.V7_DRAFT_U2_CODE_ID, .name = "draft_u2_aos", .is_soa = false, .blk_k = 0, .custom_lut = false, .seed = 0x401 },
        .{ .cid = hi2_v7.V7_DRAFT_U2_CODE_ID, .name = "draft_u2_soa", .is_soa = true, .blk_k = 0, .custom_lut = false, .seed = 0x402 },
    };

    for (configs) |cfg| {
        const mark = arena.mark();
        defer arena.reset(mark);

        var sc = try buildAndUploadCase(c, cfg.cid, rows, cols, cfg.is_soa, cfg.blk_k, cfg.custom_lut, cfg.seed);
        defer sc.deinit(allocator);

        // 1. hix2_v7_decode_to_i8 (full matrix + sub-slice r0=16, ns=16)
        try hi2_v7.decodeSliceToI8(cfg.cid, cfg.is_soa, sc.codes, rows, cols, null, null, sc.w4nl_lut, true, ref_i8);
        const dec_d = try arena.alloc(@as(usize, rows) * cols, 256);
        try launch(c, k.decode_to_i8, .{ rows / 16, cols / 16, 1 }, .{ 32, 1, 1 }, abi.Hix2Hi2V7DecodeI8Args{
            .desc_va = sc.desc_va,
            .out_i8_va = dec_d.va,
            .r0 = 0,
            .ns = rows,
            .flags = abi.HIX2_HI2V7_USE_SLC_BIT,
            ._pad0 = 0,
        });
        try arena.copyOut(device, std.mem.sliceAsBytes(got_i8), dec_d);
        if (!std.mem.eql(i8, got_i8, ref_i8)) {
            try out.print("[FAIL] hi2_v7_decode_to_i8 {s}\n", .{cfg.name});
            return error.VerificationFailed;
        }
        const sub_bytes = @as(usize, 16) * cols;
        const sub_d = try arena.alloc(sub_bytes, 256);
        try launch(c, k.decode_to_i8, .{ 1, cols / 16, 1 }, .{ 32, 1, 1 }, abi.Hix2Hi2V7DecodeI8Args{
            .desc_va = sc.desc_va,
            .out_i8_va = sub_d.va,
            .r0 = 16,
            .ns = 16,
            .flags = 0,
            ._pad0 = 0,
        });
        try arena.copyOut(device, std.mem.sliceAsBytes(got_i8[0..sub_bytes]), sub_d);
        if (!std.mem.eql(i8, got_i8[0..sub_bytes], ref_i8[sub_bytes .. sub_bytes * 2])) {
            try out.print("[FAIL] hi2_v7_decode_to_i8 sub-slice {s}\n", .{cfg.name});
            return error.VerificationFailed;
        }

        // Reference GEMM/GEMV output with OutlierStrip + MicroExpU4 + QadDeltaOverlay.
        const ds_opt: ?[]const u16 = if (cfg.cid == hi2_v7.V7_DRAFT_U2_CODE_ID) sc.draft_sc else null;
        const dz_opt: ?[]const u16 = if (cfg.cid == hi2_v7.V7_DRAFT_U2_CODE_ID) sc.draft_zp else null;
        try hi2_v7.refGemmI8(
            cfg.cid,
            cfg.is_soa,
            sc.codes,
            sc.row_scale,
            sc.qad_mult,
            sc.microExp(),
            sc.strip(),
            ds_opt,
            dz_opt,
            x_i8,
            x_sc,
            x_raw_f32,
            m_tokens,
            rows,
            cols,
            128,
            null,
            null,
            sc.w4nl_lut,
            true,
            allocator,
            ref_f32,
        );

        const out_f32_d = try arena.alloc(@as(usize, m_tokens) * rows * 4, 256);
        const out_f16_d = try arena.alloc(@as(usize, m_tokens) * rows * 2, 256);

        // 2. GEMV parity (f32 + x_raw_f32 + use_slc=1, then f16 + x_raw_f16 + use_slc=0)
        const gemv_k = switch (cfg.cid) {
            hi2_v7.V7_W4NL_PERM_CODE_ID => k.gemv_w4nl_perm,
            hi2_v7.V7_MXFP_E2M1_K2_CODE_ID => k.gemv_mxfp_e2m1_k2,
            hi2_v7.V7_MXFP_E2M1_K3_CODE_ID => k.gemv_mxfp_e2m1_k3,
            hi2_v7.V7_DRAFT_U2_CODE_ID => k.gemv_draft_u2,
            else => unreachable,
        };
        try launch(c, gemv_k, .{ rows / 16, m_tokens, 1 }, .{ 32, 1, 1 }, abi.Hix2Hi2V7MatmulArgs{
            .x_i8_va = x_i8_va,
            .x_sc_va = x_sc_va,
            .x_raw_va = x_raw_f32_va,
            .desc_va = sc.desc_va,
            .out_va = out_f32_d.va,
            .m_tokens = m_tokens,
            .out_stride = rows,
            .x_stride = cols,
            .x_raw_stride = cols,
            .flags = abi.HIX2_HI2V7_USE_SLC_BIT | abi.HIX2_HI2V7_OUT_F32_BIT | abi.HIX2_HI2V7_X_RAW_F32_BIT,
            ._pad0 = 0,
        });
        try arena.copyOut(device, std.mem.sliceAsBytes(got_f32), out_f32_d);
        const gemv_err = maxAbsDiff(got_f32, ref_f32);
        if (gemv_err > 1e-4) {
            try out.print("[FAIL] hi2_v7_gemv {s}: max_abs={e:.3}\n", .{ cfg.name, gemv_err });
            return error.VerificationFailed;
        }

        try launch(c, gemv_k, .{ rows / 16, m_tokens, 1 }, .{ 32, 1, 1 }, abi.Hix2Hi2V7MatmulArgs{
            .x_i8_va = x_i8_va,
            .x_sc_va = x_sc_va,
            .x_raw_va = x_raw_f16_va,
            .desc_va = sc.desc_va,
            .out_va = out_f16_d.va,
            .m_tokens = m_tokens,
            .out_stride = rows,
            .x_stride = cols,
            .x_raw_stride = cols,
            .flags = 0,
            ._pad0 = 0,
        });
        try arena.copyOut(device, std.mem.sliceAsBytes(got_f16), out_f16_d);
        const gemv_h_err = try checkF16Out(got_f16, ref_f32);
        if (gemv_h_err > 1e-2) {
            try out.print("[FAIL] hi2_v7_gemv_f16 {s}: max_abs={e:.3}\n", .{ cfg.name, gemv_h_err });
            return error.VerificationFailed;
        }

        // 3. GEMM parity (non-draft codecs: cid 40, 41, 42)
        if (cfg.cid != hi2_v7.V7_DRAFT_U2_CODE_ID) {
            const gemm_k = switch (cfg.cid) {
                hi2_v7.V7_W4NL_PERM_CODE_ID => k.gemm_w4nl_perm,
                hi2_v7.V7_MXFP_E2M1_K2_CODE_ID => k.gemm_mxfp_e2m1_k2,
                hi2_v7.V7_MXFP_E2M1_K3_CODE_ID => k.gemm_mxfp_e2m1_k3,
                else => unreachable,
            };
            const grid: [3]u32 = if (is_metal)
                .{ (rows + 31) / 32, (m_tokens + 15) / 16, 1 }
            else
                .{ rows / 16, (m_tokens + 3) / 4, 1 };
            const block: [3]u32 = if (is_metal) .{ 128, 1, 1 } else .{ 32, 1, 1 };

            try launch(c, gemm_k, grid, block, abi.Hix2Hi2V7MatmulArgs{
                .x_i8_va = x_i8_va,
                .x_sc_va = x_sc_va,
                .x_raw_va = x_raw_f32_va,
                .desc_va = sc.desc_va,
                .out_va = out_f32_d.va,
                .m_tokens = m_tokens,
                .out_stride = rows,
                .x_stride = cols,
                .x_raw_stride = cols,
                .flags = abi.HIX2_HI2V7_USE_SLC_BIT | abi.HIX2_HI2V7_OUT_F32_BIT | abi.HIX2_HI2V7_X_RAW_F32_BIT,
                ._pad0 = 0,
            });
            try arena.copyOut(device, std.mem.sliceAsBytes(got_f32), out_f32_d);
            const gemm_err = maxAbsDiff(got_f32, ref_f32);
            if (gemm_err > 1e-4) {
                try out.print("[FAIL] hi2_v7_gemm {s}: max_abs={e:.3}\n", .{ cfg.name, gemm_err });
                return error.VerificationFailed;
            }
            try out.print("  [PASS] {s}: decode=0b gemv_f32={e:.2} gemv_f16={e:.2} gemm_f32={e:.2}\n", .{
                cfg.name, gemv_err, gemv_h_err, gemm_err,
            });
        } else {
            try out.print("  [PASS] {s}: decode=0b gemv_f32={e:.2} gemv_f16={e:.2}\n", .{
                cfg.name, gemv_err, gemv_h_err,
            });
        }
    }

    // 4. Standalone hix2_v7_apply_epilogue parity (f32 and f16 in-place).
    {
        const mark = arena.mark();
        defer arena.reset(mark);

        var sc = try buildAndUploadCase(c, hi2_v7.V7_W4NL_PERM_CODE_ID, rows, cols, false, 0, false, 0x999);
        defer sc.deinit(allocator);

        const base_f32 = try allocator.alloc(f32, @as(usize, m_tokens) * rows);
        defer allocator.free(base_f32);
        const base_f16 = try allocator.alloc(u16, @as(usize, m_tokens) * rows);
        defer allocator.free(base_f16);
        for (0..m_tokens) |mi| {
            for (0..rows) |r| {
                const idx = mi * rows + r;
                const b: f32 = @as(f32, @floatFromInt(@as(i32, @intCast(idx % 29)) - 14)) * 0.25;
                base_f32[idx] = b;
                base_f16[idx] = @bitCast(@as(f16, @floatCast(b)));
                var acc: f32 = 0.0;
                for (sc.out_idx, 0..) |col, j| {
                    acc += @as(f32, @floatFromInt(sc.out_w[r * 4 + j])) * x_raw_f32[mi * cols + col];
                }
                const os: f32 = @floatCast(@as(f16, @bitCast(sc.out_scale[r])));
                ref_f32[idx] = b * sc.qad_mult[r] + acc * os;
            }
        }

        const io_f32_d = try arena.allocUpload(device, std.mem.sliceAsBytes(base_f32), 256);
        try launch(c, k.apply_epilogue, .{ (rows + 31) / 32, m_tokens, 1 }, .{ 32, 1, 1 }, abi.Hix2Hi2V7EpilogueArgs{
            .x_raw_va = x_raw_f32_va,
            .desc_va = sc.desc_va,
            .inout_va = io_f32_d.va,
            .m_tokens = m_tokens,
            .out_stride = rows,
            .x_raw_stride = cols,
            .flags = abi.HIX2_HI2V7_OUT_F32_BIT | abi.HIX2_HI2V7_X_RAW_F32_BIT,
        });
        try arena.copyOut(device, std.mem.sliceAsBytes(got_f32), io_f32_d);
        const epi_f32_err = maxAbsDiff(got_f32, ref_f32);
        if (epi_f32_err > 1e-4) {
            try out.print("[FAIL] hi2_v7_apply_epilogue f32: max_abs={e:.3}\n", .{epi_f32_err});
            return error.VerificationFailed;
        }

        const io_f16_d = try arena.allocUpload(device, std.mem.sliceAsBytes(base_f16), 256);
        try launch(c, k.apply_epilogue, .{ (rows + 31) / 32, m_tokens, 1 }, .{ 32, 1, 1 }, abi.Hix2Hi2V7EpilogueArgs{
            .x_raw_va = x_raw_f16_va,
            .desc_va = sc.desc_va,
            .inout_va = io_f16_d.va,
            .m_tokens = m_tokens,
            .out_stride = rows,
            .x_raw_stride = cols,
            .flags = 0,
        });
        try arena.copyOut(device, std.mem.sliceAsBytes(got_f16), io_f16_d);
        const epi_f16_err = try checkF16Out(got_f16, ref_f32);
        if (epi_f16_err > 1e-2) {
            try out.print("[FAIL] hi2_v7_apply_epilogue f16: max_abs={e:.3}\n", .{epi_f16_err});
            return error.VerificationFailed;
        }
        try out.print("  [PASS] apply_epilogue: f32={e:.2} f16={e:.2}\n", .{ epi_f32_err, epi_f16_err });
    }

    // 5. RDNA bm64_bn64 sdot4 parity & speedup microbench (plain8 + all 7 p3tri codecs, AoS & SoA, k_out=4).
    if (!is_metal and k.gemm_plain8_bm64 != null and k.gemm_p3tri_bm64 != null) {
        const bm_m: u32 = 256;
        const bm_n: u32 = 1024;
        const bm_k: u32 = 1024;
        const bm_mark = arena.mark();
        defer arena.reset(bm_mark);

        const bm_xi8_h = try allocator.alloc(i8, @as(usize, bm_m) * bm_k);
        defer allocator.free(bm_xi8_h);
        const bm_xsc_h = try allocator.alloc(f32, bm_m);
        defer allocator.free(bm_xsc_h);
        const bm_xraw_h = try allocator.alloc(f32, @as(usize, bm_m) * bm_k);
        defer allocator.free(bm_xraw_h);
        const bm_ref_h = try allocator.alloc(f32, @as(usize, bm_m) * bm_n);
        defer allocator.free(bm_ref_h);
        const bm_got_h = try allocator.alloc(f32, @as(usize, bm_m) * bm_n);
        defer allocator.free(bm_got_h);
        for (0..bm_m) |mi| {
            bm_xsc_h[mi] = 0.015625 + @as(f32, @floatFromInt(mi % 7)) * 0.00390625;
            for (0..bm_k) |ki| {
                const v: i32 = @as(i32, @intCast((mi * 37 + ki * 13 + 7) % 19)) - 9;
                bm_xi8_h[mi * bm_k + ki] = @intCast(v);
                bm_xraw_h[mi * bm_k + ki] = @as(f32, @floatFromInt(v)) * 0.03125;
            }
        }
        const bm_xi8_d = try arena.allocUpload(device, std.mem.sliceAsBytes(bm_xi8_h), 256);
        const bm_xsc_d = try arena.allocUpload(device, std.mem.sliceAsBytes(bm_xsc_h), 256);
        const bm_xraw_d = try arena.allocUpload(device, std.mem.sliceAsBytes(bm_xraw_h), 256);
        const bm_out_ref_d = try arena.alloc(@as(usize, bm_m) * bm_n * 4, 256);
        const bm_out_got_d = try arena.alloc(@as(usize, bm_m) * bm_n * 4, 256);

        const bm_cases = [_]struct { cid: u8, name: []const u8, is_soa: bool, seed: u32 }{
            .{ .cid = 23, .name = "plain8_aos", .is_soa = false, .seed = 0x501 },
            .{ .cid = 5, .name = "cid5_aos", .is_soa = false, .seed = 0x502 },
            .{ .cid = 6, .name = "cid6_soa", .is_soa = true, .seed = 0x503 },
            .{ .cid = 9, .name = "cid9_aos", .is_soa = false, .seed = 0x504 },
            .{ .cid = 10, .name = "cid10_aos", .is_soa = false, .seed = 0x505 },
            .{ .cid = 10, .name = "cid10_soa", .is_soa = true, .seed = 0x506 },
            .{ .cid = 17, .name = "cid17_aos", .is_soa = false, .seed = 0x507 },
            .{ .cid = 18, .name = "cid18_soa", .is_soa = true, .seed = 0x508 },
            .{ .cid = 38, .name = "cid38_aos", .is_soa = false, .seed = 0x509 },
        };
        const iters: usize = 8;
        for (bm_cases) |bc| {
            const cmark = arena.mark();
            defer arena.reset(cmark);
            var sc = try buildAndUploadCase(c, bc.cid, bm_n, bm_k, bc.is_soa, 0, false, bc.seed);
            defer sc.deinit(allocator);
            const ref_k: hal.KernelDesc = switch (bc.cid) {
                23 => k.gemm_plain8.?,
                5, 6, 9, 10 => k.gemm_v6_tri.?,
                else => k.gemm_v6_p3sum.?,
            };
            const opt_k: hal.KernelDesc = if (bc.cid == 23) k.gemm_plain8_bm64.? else k.gemm_p3tri_bm64.?;
            const ref_args = abi.Hix2Hi2V7MatmulArgs{
                .x_i8_va = bm_xi8_d.va,
                .x_sc_va = bm_xsc_d.va,
                .x_raw_va = bm_xraw_d.va,
                .desc_va = sc.desc_va,
                .out_va = bm_out_ref_d.va,
                .m_tokens = bm_m,
                .out_stride = bm_n,
                .x_stride = bm_k,
                .x_raw_stride = bm_k,
                .flags = abi.HIX2_HI2V7_OUT_F32_BIT | abi.HIX2_HI2V7_X_RAW_F32_BIT,
                ._pad0 = 0,
            };
            var opt_args = ref_args;
            opt_args.out_va = bm_out_got_d.va;
            const ref_grid: [3]u32 = .{ bm_n / 16, (bm_m + 3) / 4, 1 };
            const opt_grid: [3]u32 = .{ (bm_n + 63) / 64, (bm_m + 63) / 64, 1 };
            try launch(c, ref_k, ref_grid, .{ 32, 1, 1 }, ref_args);
            try launch(c, opt_k, opt_grid, .{ 256, 1, 1 }, opt_args);
            try arena.copyOut(device, std.mem.sliceAsBytes(bm_ref_h), bm_out_ref_d);
            try arena.copyOut(device, std.mem.sliceAsBytes(bm_got_h), bm_out_got_d);
            const err = maxAbsDiff(bm_got_h, bm_ref_h);
            if (err > 1e-3) {
                try out.print("[FAIL] bm64_bn64 {s}: max_abs={e:.3}\n", .{ bc.name, err });
                return error.VerificationFailed;
            }
            const t_ref0 = std.Io.Clock.awake.now(c.io).nanoseconds;
            for (0..iters) |_| try launch(c, ref_k, ref_grid, .{ 32, 1, 1 }, ref_args);
            const t_ref1 = std.Io.Clock.awake.now(c.io).nanoseconds;
            const t_opt0 = std.Io.Clock.awake.now(c.io).nanoseconds;
            for (0..iters) |_| try launch(c, opt_k, opt_grid, .{ 256, 1, 1 }, opt_args);
            const t_opt1 = std.Io.Clock.awake.now(c.io).nanoseconds;
            const us_ref = @as(f64, @floatFromInt(t_ref1 - t_ref0)) / (@as(f64, @floatFromInt(iters)) * 1000.0);
            const us_opt = @as(f64, @floatFromInt(t_opt1 - t_opt0)) / (@as(f64, @floatFromInt(iters)) * 1000.0);
            try out.print("  [PASS] bm64_bn64 {s:<10}: max_abs={e:.2} untiled={d:.1}us bm64={d:.1}us speedup={d:.2}x\n", .{
                bc.name, err, us_ref, us_opt, us_ref / us_opt,
            });
            if (bc.cid == 23) if (k.gemm_plain8_bm64_bn128) |bn128_k| {
                const bn128_grid: [3]u32 = .{ (bm_n + 127) / 128, (bm_m + 63) / 64, 1 };
                try launch(c, bn128_k, bn128_grid, .{ 256, 1, 1 }, opt_args);
                try arena.copyOut(device, std.mem.sliceAsBytes(bm_got_h), bm_out_got_d);
                const err128 = maxAbsDiff(bm_got_h, bm_ref_h);
                if (err128 > 1e-3) {
                    try out.print("[FAIL] bm64_bn128 {s}: max_abs={e:.3}\n", .{ bc.name, err128 });
                    return error.VerificationFailed;
                }
                const t128_0 = std.Io.Clock.awake.now(c.io).nanoseconds;
                for (0..iters) |_| try launch(c, bn128_k, bn128_grid, .{ 256, 1, 1 }, opt_args);
                const t128_1 = std.Io.Clock.awake.now(c.io).nanoseconds;
                const us128 = @as(f64, @floatFromInt(t128_1 - t128_0)) / (@as(f64, @floatFromInt(iters)) * 1000.0);
                try out.print("  [PASS] bm64_bn128 {s:<9}: max_abs={e:.2} untiled={d:.1}us bn128={d:.1}us speedup={d:.2}x\n", .{
                    bc.name, err128, us_ref, us128, us_ref / us128,
                });
            };
        }
    }

    try out.print("[PASS] hi2-v7 ({s}) 9/9 kernel parity tests passed\n", .{if (is_metal) "Metal" else "RDNA"});
}
