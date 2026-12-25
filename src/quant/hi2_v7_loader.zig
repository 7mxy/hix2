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
const hal = @import("../hal/hal.zig");
const arena_mod = @import("../mem/arena.zig");
const hix2pack = @import("../loader/hix2pack.zig");
const st = @import("../loader/safetensors.zig");
const hi2_v7 = @import("hi2_v7.zig");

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

comptime {
    if (@sizeOf(Hix2V6UnrotOut128Args) != 48) {
        @compileError("Hix2V6UnrotOut128Args must be 48 bytes");
    }
    if (@sizeOf(abi.Hix2Hi2V7Desc) != 128) {
        @compileError("Hix2Hi2V7Desc must be 128 bytes");
    }
}

/// Returns true for codec IDs implemented directly in `hi2_v7.hsaco` / `hi2_v7.metallib`.
pub fn isGpuDirectCodec(cid: u8) bool {
    return switch (cid) {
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
    gemm_w4nl_perm: hal.KernelDesc,
    gemm_mxfp_e2m1_k2: hal.KernelDesc,
    gemm_mxfp_e2m1_k3: hal.KernelDesc,
    apply_epilogue: hal.KernelDesc,
    fwht_quant_i8: hal.KernelDesc,
    unrot_out_128: ?hal.KernelDesc = null,
    f32_to_f16: ?hal.KernelDesc = null,
    is_metal: bool,

    pub fn load(
        allocator: std.mem.Allocator,
        io: std.Io,
        device: hal.DeviceHAL,
        hsaco_dir: []const u8,
    ) !Hi2V7Kernels {
        const is_metal = (device.gfxTarget(0) == hal.METAL_GFX_TARGET);
        const v7_mod = try device.loadHsacoFile(allocator, io, 0, hsaco_dir, "hi2_v7.hsaco");
        const fwht_quant_i8, const unrot_out_128 = if (is_metal) blk: {
            const v6_mod = try device.loadHsacoFile(allocator, io, 0, hsaco_dir, "hi2_v6.hsaco");
            const fq = try device.getKernel(v6_mod, "hix2_v5_fwht_quant_i8");
            const un = device.getKernel(v6_mod, "hix2_v6_unrot_out_128") catch null;
            break :blk .{ fq, un };
        } else blk: {
            const v5_mod = try device.loadHsacoFile(allocator, io, 0, hsaco_dir, "hi2_v5.hsaco");
            const fq = try device.getKernel(v5_mod, "hix2_v5_fwht_quant_i8");
            const v6_mod = device.loadHsacoFile(allocator, io, 0, hsaco_dir, "hi2_v6.hsaco") catch null;
            const un = if (v6_mod) |m| device.getKernel(m, "hix2_v6_unrot_out_128") catch null else null;
            break :blk .{ fq, un };
        };
        const cvt_mod = device.loadHsacoFile(allocator, io, 0, hsaco_dir, "dsv41_engram_mtp.hsaco") catch null;
        const f32_to_f16 = if (cvt_mod) |m| device.getKernel(m, "hix2_ds41_safe_scale_f32_to_f16") catch null else null;
        return .{
            .decode_to_i8 = try device.getKernel(v7_mod, "hix2_v7_decode_to_i8"),
            .gemv_w4nl_perm = try device.getKernel(v7_mod, "hix2_v7_gemv_w4nl_perm"),
            .gemv_mxfp_e2m1_k2 = try device.getKernel(v7_mod, "hix2_v7_gemv_mxfp_e2m1_k2"),
            .gemv_mxfp_e2m1_k3 = try device.getKernel(v7_mod, "hix2_v7_gemv_mxfp_e2m1_k3"),
            .gemv_draft_u2 = try device.getKernel(v7_mod, "hix2_v7_gemv_draft_u2"),
            .gemm_w4nl_perm = try device.getKernel(v7_mod, "hix2_v7_gemm_w4nl_perm"),
            .gemm_mxfp_e2m1_k2 = try device.getKernel(v7_mod, "hix2_v7_gemm_mxfp_e2m1_k2"),
            .gemm_mxfp_e2m1_k3 = try device.getKernel(v7_mod, "hix2_v7_gemm_mxfp_e2m1_k3"),
            .apply_epilogue = try device.getKernel(v7_mod, "hix2_v7_apply_epilogue"),
            .fwht_quant_i8 = fwht_quant_i8,
            .unrot_out_128 = unrot_out_128,
            .f32_to_f16 = f32_to_f16,
            .is_metal = is_metal,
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
    const view = try hi2_v7.parseBlob(blob_bytes);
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
    if (m_tokens == 0) return;
    if (k_cols == 0 or (k_cols % rot_in) != 0) return error.InvalidHi2V7Shape;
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
        .rot_in = rot_in,
        .swiglu_mode = abi.HIX2_ACT_SWIGLU_NONE,
        .gate_cap = 0.0,
        .up_cap = 0.0,
        .col_off = 0,
        .seed = col_seed,
    };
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
    const outer_svh = (mat.flags & abi.HIX2_HI2V7_FLAG_OUTER_SVH) != 0;
    try validateRotOut(mat.rot_out, mat.rows, mat.k_out, outer_svh, mat.uniform_cid);
    if (mat.rot_out == 128 and outer_svh and mat.post_unrot_scale_va == 0) {
        return error.MissingOuterSvhRowScale;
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

        const use_gemv = (mc < 4 or mat.uniform_cid == hi2_v7.V7_DRAFT_U2_CODE_ID);
        const kd: hal.KernelDesc = if (use_gemv) switch (mat.uniform_cid) {
            hi2_v7.V7_W4NL_PERM_CODE_ID => k.gemv_w4nl_perm,
            hi2_v7.V7_MXFP_E2M1_K2_CODE_ID => k.gemv_mxfp_e2m1_k2,
            hi2_v7.V7_MXFP_E2M1_K3_CODE_ID => k.gemv_mxfp_e2m1_k3,
            hi2_v7.V7_DRAFT_U2_CODE_ID => k.gemv_draft_u2,
            else => return error.UnsupportedHi2V7Codec,
        } else switch (mat.uniform_cid) {
            hi2_v7.V7_W4NL_PERM_CODE_ID => k.gemm_w4nl_perm,
            hi2_v7.V7_MXFP_E2M1_K2_CODE_ID => k.gemm_mxfp_e2m1_k2,
            hi2_v7.V7_MXFP_E2M1_K3_CODE_ID => k.gemm_mxfp_e2m1_k3,
            else => return error.UnsupportedHi2V7Codec,
        };

        const grid: [3]u32, const block: [3]u32 = if (use_gemv)
            .{ .{ mat.rows / 16, mc, 1 }, .{ 32, 1, 1 } }
        else if (k.is_metal)
            .{ .{ (mat.rows + 31) / 32, (mc + 15) / 16, 1 }, .{ 128, 1, 1 } }
        else
            .{ .{ mat.rows / 16, (mc + 3) / 4, 1 }, .{ 32, 1, 1 } };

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
                .row_off = 0,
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

// ---------------------------------------------------------------------------
// Host unit tests
// ---------------------------------------------------------------------------

const TestFakeHal = struct {
    mem: []u8,
    submit_count: usize = 0,
    last_matmul_args: ?abi.Hix2Hi2V7MatmulArgs = null,
    last_unrot_args: ?Hix2V6UnrotOut128Args = null,
    last_cvt_args: ?abi.Hix2Ds41SafeScaleF32ToF16Args = null,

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
    fn allocMem(_: *anyopaque, _: u32, _: usize, _: hal.MemKind) hal.Error!hal.GpuBuf {
        unreachable;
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
    fn submitKernelEx(ctx: *anyopaque, _: hal.QueueHandle, _: hal.KernelDesc, _: [3]u32, _: [3]u32, _: u32, kernarg_bytes: []const u8, _: ?*hal.Signal, _: hal.DispatchOpts) hal.Error!void {
        const self: *TestFakeHal = @ptrCast(@alignCast(ctx));
        self.submit_count += 1;
        if (kernarg_bytes.len == @sizeOf(abi.Hix2Hi2V7MatmulArgs)) {
            var a: abi.Hix2Hi2V7MatmulArgs = undefined;
            @memcpy(std.mem.asBytes(&a), kernarg_bytes);
            self.last_matmul_args = a;
        } else if (kernarg_bytes.len == @sizeOf(Hix2V6UnrotOut128Args)) {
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
    fn simdCount(_: *anyopaque, _: u32) u32 {
        return 144;
    }
    fn beginGraphCapture(_: *anyopaque, _: hal.QueueHandle, _: *hal.AqlGraph) hal.Error!void {
        unreachable;
    }
    fn endGraphCapture(_: *anyopaque, _: hal.QueueHandle) hal.Error!void {
        unreachable;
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
        .beginGraphCapture = beginGraphCapture,
        .endGraphCapture = endGraphCapture,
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

    // Confirm non-direct codec (plain8 = 23) is rejected explicitly at GPU dispatch.
    var p8_codes: [(cols / 16) * 64]u32 = @splat(0);
    const p8_blob = try buildBlobBytes(a, .{
        .rows = rows,
        .cols = cols,
        .uniform_cid = abi.HIX2_HI2V7_CID_PLAIN8,
        .codes = &p8_codes,
        .row_scale = &row_scale,
    });
    defer a.free(p8_blob);
    const p8_mat = try uploadHi2V7Blob(fake.device(), &arena, p8_blob, .{}, rows, cols);
    const dummy_k = Hi2V7Kernels{
        .decode_to_i8 = undefined,
        .gemv_w4nl_perm = undefined,
        .gemv_mxfp_e2m1_k2 = undefined,
        .gemv_mxfp_e2m1_k3 = undefined,
        .gemv_draft_u2 = undefined,
        .gemm_w4nl_perm = undefined,
        .gemm_mxfp_e2m1_k2 = undefined,
        .gemm_mxfp_e2m1_k3 = undefined,
        .apply_epilogue = undefined,
        .fwht_quant_i8 = undefined,
        .is_metal = false,
    };
    try std.testing.expectError(
        error.UnsupportedHi2V7Codec,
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
        .gemm_w4nl_perm = dummy_kd,
        .gemm_mxfp_e2m1_k2 = dummy_kd,
        .gemm_mxfp_e2m1_k3 = dummy_kd,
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
