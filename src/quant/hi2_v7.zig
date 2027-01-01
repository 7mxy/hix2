// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the hix2 project
//! HI2 v7.0 normative runtime loader, `HI2BLOB7` parser/validator, tile decoders,
//! and CPU reference dequant/GEMV/GEMM matching `BlivionIaG/hi2` `hi2_v7.zig` bit-exact.
//!
//! Format highlights (`docs/specs/hi2-v7.md`):
//!   - `format_version: "7.0"`, blob magic `"HI2BLOB7"` (128-byte header)
//!   - Strict `<= 12 VALU/4w` RDNA2 decode ceiling
//!   - Slim uniform-codec-per-tensor layout (no intra-tensor CID mixing)
//!   - `tile_order: "input_major"` (SoA `[n_kt, n_words, n_rt]`, AoS `[n_kt, n_rt, n_words]`)
//!   - Completely drops `plain5`, `plain6` (cid 22), and `plain7` (cid 32)
//!   - 16 proven v6.2 codecs (delegated to `hi2_v6`) + 4 new v7 codecs:
//!       40: `v7_w4nl_perm`    (4.00 bpw, 6 VALU/4w)
//!       41: `v7_mxfp_e2m1_k2` (2.00 bpw, 9 VALU/4w, 2 x OCP E2M1)
//!       42: `v7_mxfp_e2m1_k3` (3.00 bpw, 9 VALU/4w, 2 x OCP E2M1)
//!       43: `v7_draft_u2`     (2.00 bpw + g128 scale/zp, 4 VALU/4w)

const std = @import("std");
const v6 = @import("../loader/hi2_v6.zig");

pub const FORMAT_VERSION_V7: []const u8 = "7.0";
pub const HI2_V7_BLOB_MAGIC: [8]u8 = "HI2BLOB7".*;
pub const MAX_VALU_PER_4W: u8 = 12;

pub const TILE_H_V7: u32 = v6.TILE_H_V6;
pub const TILE_W_V7: u32 = v6.TILE_W_V6;
pub const TILE_ELEMS_V7: u32 = v6.TILE_ELEMS_V6;

pub const SEED_COL: u32 = v6.SEED_COL;
pub const SEED_ROW_V6: u32 = v6.SEED_ROW_V6;

pub const BLOB_FLAG_SOA: u32 = 1 << 0;
pub const BLOB_FLAG_HAS_CB3: u32 = 1 << 1;
pub const BLOB_FLAG_OUTER_SVH: u32 = 1 << 2;
pub const BLOB_FLAG_HAS_MICRO_EXP_U4: u32 = 1 << 3;
pub const BLOB_FLAG_HAS_OUTLIER_STRIP: u32 = 1 << 4;
pub const BLOB_FLAG_HAS_W4NL_LUT: u32 = 1 << 5;
pub const BLOB_FLAG_HAS_QAD_SCALE_MULT: u32 = 1 << 6;
pub const BLOB_FLAG_APPLY_RS: u32 = 1 << 7;

pub const FAM_V7_W4NL_PERM: u8 = 8;
pub const FAM_V7_MXFP_E2M1: u8 = 9;
pub const FAM_V7_DRAFT_U2: u8 = 10;

pub const V7_W4NL_PERM_CODE_ID: u8 = 40;
pub const V7_MXFP_E2M1_K2_CODE_ID: u8 = 41;
pub const V7_MXFP_E2M1_K3_CODE_ID: u8 = 42;
pub const V7_DRAFT_U2_CODE_ID: u8 = 43;

pub const REMOVED_PLAIN6_CODE_ID: u8 = v6.PLAIN6_CODE_ID; // 22
pub const REMOVED_PLAIN7_CODE_ID: u8 = v6.PLAIN7_CODE_ID; // 32

pub const QAD_DELTA_OVERLAY_FILENAME: []const u8 = "hi2v7_qad_delta.safetensors";
pub const MIN_MOE_CALIB_TOKENS: u64 = 524_288;
pub const MIN_DENSE_CALIB_TOKENS: u64 = 262_144;

/// 16-level symmetric Lloyd-Max Gaussian positive magnitudes tuned on 786,432
/// real post-FWHT `LFM3-1.7B` weights (`corpus-curated-real.txt`).
pub const DEFAULT_W4NL_POS: [8]i8 = .{ 5, 16, 26, 38, 51, 66, 85, 114 };
pub const DEFAULT_W4NL_LUT: [16]i8 = .{
    5,  16,  26,  38,  51,  66,  85,  114,
    -5, -16, -26, -38, -51, -66, -85, -114,
};

/// `2 x OCP E2M1` exact integer values (`{0, ±1, ±2, ±3, ±4, ±6, ±8, ±12}`).
pub const OCP_E2M1_X2_POS: [8]i8 = .{ 0, 1, 2, 3, 4, 6, 8, 12 };
pub const OCP_E2M1_X2_LUT: [16]i8 = .{
    0, 1,  2,  3,  4,  6,  8,  12,
    0, -1, -2, -3, -4, -6, -8, -12,
};

pub const DRAFT_U2_GROUP_SIZE: u32 = 128;

pub const TileOrder = enum(u8) {
    input_major = 0,
};

pub fn parseTileOrder(name: []const u8) !TileOrder {
    if (std.mem.eql(u8, name, "input_major")) return .input_major;
    return error.UnsupportedTileOrder;
}

/// AoS `input_major` tile index: K-tile (`kt`) outer, row-tile (`rt`) inner.
pub fn inputMajorTileIndex(rt: usize, kt: usize, n_rt: usize, n_kt: usize) usize {
    std.debug.assert(rt < n_rt and kt < n_kt);
    return kt * n_rt + rt;
}

/// Uniform SoA `input_major` word offset (`[n_kt, n_words, n_rt]`).
pub fn inputMajorSoaWordOffset(
    rt: usize,
    kt: usize,
    word: usize,
    n_rt: usize,
    n_words: usize,
) usize {
    std.debug.assert(rt < n_rt and word < n_words);
    return (kt * n_words + word) * n_rt + rt;
}

pub fn validateRotIn(rot_in: u16) !void {
    switch (rot_in) {
        128, 256, 512 => {},
        else => return error.UnsupportedHi2V7Rotation,
    }
}

pub fn validateKOut(k_out: u16, cols: u32) !void {
    switch (k_out) {
        0, 4, 8, 16 => {},
        else => return error.InvalidOutlierStripWidth,
    }
    if (k_out > cols) return error.InvalidOutlierStripIndex;
}

pub fn validateBlkK(blk_k: u32, cols: u32, rot_in: u16) !void {
    switch (blk_k) {
        0 => return,
        32, 64 => {},
        else => return error.InvalidMicroExpBlockSize,
    }
    try validateRotIn(rot_in);
    if ((rot_in % blk_k) != 0 or (cols % (2 * blk_k)) != 0) {
        return error.InvalidMicroExpBlockSize;
    }
}

pub fn validateValuBudget(valu_per_4w: u8) !void {
    if (valu_per_4w > MAX_VALU_PER_4W) return error.ValuBudgetExceeded;
}

pub const V7CodeSpec = struct {
    code_id: u8,
    name: []const u8,
    n_words: u16,
    ks_c: u8,
    f_bits: u8,
    fam: u8,
    delta: u8,
    bpw_x100: u16,
    cb_pct: u16,
    valu_per_4w: u8,
};

fn fromV6(cid: u8, valu_per_4w: u8) V7CodeSpec {
    const s = v6.CODES_V6[cid];
    return .{
        .code_id = s.code_id,
        .name = s.name,
        .n_words = s.n_words,
        .ks_c = s.ks_c,
        .f_bits = s.f_bits,
        .fam = s.fam,
        .delta = s.delta,
        .bpw_x100 = s.bpw_x100,
        .cb_pct = s.cb_pct,
        .valu_per_4w = valu_per_4w,
    };
}

/// Normative HI2 v7 codec table: 16 proven v6.2 codecs + 4 new v7 codecs.
/// `plain5`, `plain6`, and `plain7` are completely removed.
pub const CODES_V7: [20]V7CodeSpec = .{
    fromV6(1, 7), // u24_tri_k2 (2.00 bpw)
    fromV6(33, 7), // u24_tri_k2p25 (2.25 bpw)
    fromV6(2, 7), // u24_tri_k2p5 (2.50 bpw)
    fromV6(5, 10), // u24_tri_f1_k2p75_d4 (2.75 bpw)
    fromV6(6, 10), // u24_tri_f1_k3_d3 (3.00 bpw)
    fromV6(17, 12), // u24_p3sum_k3p25 (3.25 bpw)
    fromV6(38, 10), // u24_p3sum_k3p5 (3.50 bpw)
    fromV6(18, 10), // u24_p3sum_k3p75 (3.75 bpw)
    fromV6(9, 10), // u24_tri_f2_k4_d2 (4.00 bpw)
    fromV6(10, 10), // u24_tri_f2_k4p25_d2 (4.25 bpw)
    fromV6(34, 10), // u24_tri_f2_k4p5_d2 (4.50 bpw)
    fromV6(35, 10), // u24_tri_f2_k4p75_d2 (4.75 bpw)
    fromV6(24, 12), // u24_p3sum_f3 (5.00 bpw)
    fromV6(26, 12), // u24_p3sum_f3_k5p25 (5.25 bpw)
    fromV6(28, 12), // u24_p3sum_f4 (6.00 bpw)
    fromV6(23, 0), // plain8 (8.00 bpw)
    .{
        .code_id = V7_W4NL_PERM_CODE_ID,
        .name = "v7_w4nl_perm",
        .n_words = 32,
        .ks_c = 0,
        .f_bits = 0,
        .fam = FAM_V7_W4NL_PERM,
        .delta = 0,
        .bpw_x100 = 400,
        .cb_pct = 100,
        .valu_per_4w = 6,
    },
    .{
        .code_id = V7_MXFP_E2M1_K2_CODE_ID,
        .name = "v7_mxfp_e2m1_k2",
        .n_words = 16,
        .ks_c = 8,
        .f_bits = 0,
        .fam = FAM_V7_MXFP_E2M1,
        .delta = 0,
        .bpw_x100 = 200,
        .cb_pct = 100,
        .valu_per_4w = 9,
    },
    .{
        .code_id = V7_MXFP_E2M1_K3_CODE_ID,
        .name = "v7_mxfp_e2m1_k3",
        .n_words = 24,
        .ks_c = 12,
        .f_bits = 0,
        .fam = FAM_V7_MXFP_E2M1,
        .delta = 0,
        .bpw_x100 = 300,
        .cb_pct = 100,
        .valu_per_4w = 9,
    },
    .{
        .code_id = V7_DRAFT_U2_CODE_ID,
        .name = "v7_draft_u2",
        .n_words = 16,
        .ks_c = 0,
        .f_bits = 0,
        .fam = FAM_V7_DRAFT_U2,
        .delta = 0,
        .bpw_x100 = 200,
        .cb_pct = 100,
        .valu_per_4w = 4,
    },
};

comptime {
    for (CODES_V7) |spec| {
        if (spec.valu_per_4w > MAX_VALU_PER_4W) @compileError("HI2 v7 codec exceeds 12 VALU/4w ceiling");
        if (spec.code_id == REMOVED_PLAIN6_CODE_ID or spec.code_id == REMOVED_PLAIN7_CODE_ID) {
            @compileError("plain6 and plain7 must not appear in CODES_V7");
        }
        if (std.mem.eql(u8, spec.name, "plain5") or
            std.mem.eql(u8, spec.name, "plain6") or
            std.mem.eql(u8, spec.name, "plain7"))
        {
            @compileError("plain5/plain6/plain7 must not appear in CODES_V7");
        }
    }
}

pub fn codeSpecV7(cid: u8) !V7CodeSpec {
    if (cid == REMOVED_PLAIN6_CODE_ID or cid == REMOVED_PLAIN7_CODE_ID) {
        return error.RemovedPlainCodec;
    }
    for (CODES_V7) |spec| {
        if (spec.code_id == cid) {
            try validateValuBudget(spec.valu_per_4w);
            return spec;
        }
    }
    return error.UnknownHi2V7CodeId;
}

pub fn codeSpecV7ByName(name: []const u8) !V7CodeSpec {
    if (std.mem.eql(u8, name, "plain5") or
        std.mem.eql(u8, name, "plain6") or
        std.mem.eql(u8, name, "plain7"))
    {
        return error.RemovedPlainCodec;
    }
    for (CODES_V7) |spec| {
        if (std.mem.eql(u8, spec.name, name)) {
            try validateValuBudget(spec.valu_per_4w);
            return spec;
        }
    }
    return error.UnknownHi2V7CodeId;
}

pub fn validateSpecV7(spec: V7CodeSpec) !void {
    try validateValuBudget(spec.valu_per_4w);
    _ = try codeSpecV7(spec.code_id);
}

pub fn validateUniformCodecIds(strip_cids: []const u8) !u8 {
    if (strip_cids.len == 0) return error.EmptyCodecIds;
    const cid0 = strip_cids[0];
    _ = try codeSpecV7(cid0);
    for (strip_cids[1..]) |cid| {
        if (cid != cid0) return error.MixedCodecIdsForbidden;
    }
    return cid0;
}

pub fn isValidOcpE2m1X2(v: i8) bool {
    return switch (v) {
        0, 1, -1, 2, -2, 3, -3, 4, -4, 6, -6, 8, -8, 12, -12 => true,
        else => false,
    };
}

pub fn e2m1X2ToCode(v: i8) !u4 {
    return switch (v) {
        0 => 0,
        1 => 1,
        2 => 2,
        3 => 3,
        4 => 4,
        6 => 5,
        8 => 6,
        12 => 7,
        -1 => 9,
        -2 => 10,
        -3 => 11,
        -4 => 12,
        -6 => 13,
        -8 => 14,
        -12 => 15,
        else => error.InvalidOcpE2m1Value,
    };
}

pub fn packLut16Words(lut: [16]i8) [4]u32 {
    var words: [4]u32 = @splat(0);
    for (0..4) |wi| {
        var w: u32 = 0;
        for (0..4) |bi| {
            w |= @as(u32, @as(u8, @bitCast(lut[wi * 4 + bi]))) << @intCast(8 * bi);
        }
        words[wi] = w;
    }
    return words;
}

pub fn unpackLut16Words(words: [4]u32) [16]i8 {
    var lut: [16]i8 = undefined;
    for (0..4) |wi| {
        const w = words[wi];
        for (0..4) |bi| {
            lut[wi * 4 + bi] = @bitCast(@as(u8, @truncate(w >> @intCast(8 * bi))));
        }
    }
    return lut;
}

pub fn streamBit(words: []const u32, total_bits: u32, pos: i64) u32 {
    const idx: usize = @intCast(@mod(pos, @as(i64, total_bits)));
    return (words[idx >> 5] >> @intCast(31 - (idx & 31))) & 1;
}

fn roundEvenF64(x: f64) f64 {
    const f = @floor(x);
    if (x - f == 0.5) {
        const fi: i64 = @intFromFloat(f);
        return if ((fi & 1) == 0) f else f + 1.0;
    }
    return @round(x);
}

fn positiveF16BitsFromF64(val: f64) u16 {
    if (!(val > 0.0) or !std.math.isFinite(val)) return @bitCast(@as(f16, 1.0));
    const h: f16 = @floatCast(val);
    const bits: u16 = @bitCast(h);
    if (v6.isPositiveFiniteF16Bits(bits)) return bits;
    if ((bits & 0x7C00) == 0x7C00) return 0x7BFF;
    return 0x0001;
}

/// Tier 1: sparse pre-FWHT outlier-channel strip (`K_out in {0, 4, 8, 16}`).
pub const OutlierStrip = struct {
    k_out: u16,
    idx: []const u16,
    w: []const i8,
    scale: []const u16, // f16 bits per row

    pub fn validate(self: OutlierStrip, rows: u32, cols: u32) !void {
        return self.validateEx(rows, cols, false);
    }

    pub fn validateEx(self: OutlierStrip, rows: u32, cols: u32, allow_dup_zero_w: bool) !void {
        try validateKOut(self.k_out, cols);
        if (self.k_out == 0) {
            if (self.idx.len != 0 or self.w.len != 0 or self.scale.len != 0) {
                return error.InvalidOutlierStripShape;
            }
            return;
        }
        if (self.idx.len != self.k_out or
            self.w.len != @as(usize, rows) * self.k_out or
            self.scale.len != rows)
        {
            return error.InvalidOutlierStripShape;
        }
        var seen_pad = false;
        for (self.idx, 0..) |col, i| {
            if (col >= cols) return error.InvalidOutlierStripIndex;
            if (i > 0) {
                if (col <= self.idx[i - 1]) {
                    if (!allow_dup_zero_w or col != self.idx[0]) return error.InvalidOutlierStripIndex;
                    for (0..rows) |r| {
                        if (self.w[r * self.k_out + i] != 0) return error.InvalidOutlierStripIndex;
                    }
                    seen_pad = true;
                } else if (seen_pad) {
                    return error.InvalidOutlierStripIndex;
                }
            }
        }
        for (self.w) |qv| {
            if (qv == -128) return error.InvalidPlain8Sentinel;
        }
        for (self.scale) |bits| {
            if (!v6.isPositiveFiniteF16Bits(bits)) return error.InvalidOutlierStripScale;
        }
    }

    pub fn applyToRowMajor(self: OutlierStrip, dst: []f64, rows: u32, cols: u32) !void {
        if (dst.len != @as(usize, rows) * cols) return error.LengthMismatch;
        try self.validate(rows, cols);
        if (self.k_out == 0) return;
        for (0..rows) |r| {
            const sc = v6.f16BitsToF64(self.scale[r]);
            const row = dst[r * cols ..][0..cols];
            const w_row = self.w[r * self.k_out ..][0..self.k_out];
            for (self.idx, 0..) |col, j| {
                row[col] += @as(f64, @floatFromInt(w_row[j])) * sc;
            }
        }
    }
};

pub const OutlierStripOwned = struct {
    k_out: u16,
    idx: []u16,
    w: []i8,
    scale: []u16,

    pub fn deinit(self: *OutlierStripOwned, allocator: std.mem.Allocator) void {
        allocator.free(self.idx);
        allocator.free(self.w);
        allocator.free(self.scale);
    }

    pub fn view(self: OutlierStripOwned) OutlierStrip {
        return .{
            .k_out = self.k_out,
            .idx = self.idx,
            .w = self.w,
            .scale = self.scale,
        };
    }

    pub fn extractFromRowMajor(
        allocator: std.mem.Allocator,
        src: []const f32,
        rows: u32,
        cols: u32,
        sorted_idx: []const u16,
    ) !OutlierStripOwned {
        if (src.len != @as(usize, rows) * cols) return error.LengthMismatch;
        const k_out: u16 = std.math.cast(u16, sorted_idx.len) orelse return error.InvalidOutlierStripWidth;
        try validateKOut(k_out, cols);
        for (sorted_idx, 0..) |col, i| {
            if (col >= cols) return error.InvalidOutlierStripIndex;
            if (i > 0 and col <= sorted_idx[i - 1]) return error.InvalidOutlierStripIndex;
        }
        if (k_out == 0) {
            return .{
                .k_out = 0,
                .idx = try allocator.alloc(u16, 0),
                .w = try allocator.alloc(i8, 0),
                .scale = try allocator.alloc(u16, 0),
            };
        }

        const idx_copy = try allocator.alloc(u16, k_out);
        errdefer allocator.free(idx_copy);
        @memcpy(idx_copy, sorted_idx);

        const w_out = try allocator.alloc(i8, @as(usize, rows) * k_out);
        errdefer allocator.free(w_out);
        const scale_out = try allocator.alloc(u16, rows);
        errdefer allocator.free(scale_out);

        for (0..rows) |r| {
            const row = src[r * cols ..][0..cols];
            var amax: f64 = 0.0;
            for (sorted_idx) |col| amax = @max(amax, @abs(@as(f64, row[col])));
            const sc_bits: u16 = if (amax > 0.0) positiveF16BitsFromF64(amax / 127.0) else @bitCast(@as(f16, 1.0));
            scale_out[r] = sc_bits;
            const sc = v6.f16BitsToF64(sc_bits);
            const inv = if (amax > 0.0) 1.0 / sc else 0.0;
            for (sorted_idx, 0..) |col, j| {
                const q = std.math.clamp(roundEvenF64(@as(f64, row[col]) * inv), -127.0, 127.0);
                w_out[r * k_out + j] = @intFromFloat(q);
            }
        }
        return .{
            .k_out = k_out,
            .idx = idx_copy,
            .w = w_out,
            .scale = scale_out,
        };
    }
};

/// Tier 2: packed `u4` relative power-of-2 micro-exponents (`blk_k in {0, 32, 64}`).
/// `eff_scale = row_scale[r] * 2^(-delta)`, `delta in 0..15`.
pub const MicroExpU4 = struct {
    blk_k: u32,
    packed_u4: []const u8,

    pub fn validate(self: MicroExpU4, rows: u32, cols: u32, rot_in: u16) !void {
        try validateBlkK(self.blk_k, cols, rot_in);
        if (self.blk_k == 0) {
            if (self.packed_u4.len != 0) return error.InvalidMicroExpShape;
            return;
        }
        const expected = @as(usize, rows) * (cols / self.blk_k) / 2;
        if (self.packed_u4.len != expected) return error.InvalidMicroExpShape;
    }

    pub fn pack(dst: []u8, deltas: []const u4) !void {
        if ((deltas.len & 1) != 0 or dst.len != deltas.len / 2) return error.InvalidMicroExpShape;
        for (0..dst.len) |i| {
            dst[i] = @as(u8, deltas[2 * i]) | (@as(u8, deltas[2 * i + 1]) << 4);
        }
    }

    pub fn unpack(row_bytes: []const u8, blk_idx: usize) u4 {
        const byte = row_bytes[blk_idx >> 1];
        return @intCast(if ((blk_idx & 1) == 0) byte & 0x0F else (byte >> 4) & 0x0F);
    }

    pub fn effectiveScale(row_scale: f64, delta: u4) f64 {
        return std.math.ldexp(row_scale, -@as(i32, delta));
    }

    pub fn effectiveScaleF32(row_scale: f32, delta: u4) f32 {
        const pow2: f32 = @bitCast((@as(u32, 127) - @as(u32, delta)) << 23);
        return row_scale * pow2;
    }
};

pub const QadDeltaOverlay = struct {
    format_version: []const u8 = FORMAT_VERSION_V7,
    filename: []const u8 = QAD_DELTA_OVERLAY_FILENAME,
    calib_tokens: u64,
    real_text_calib: bool,
    is_moe: bool,
    tensor_names: []const []const u8,

    pub fn validate(self: QadDeltaOverlay) !void {
        if (!std.mem.eql(u8, self.format_version, FORMAT_VERSION_V7)) {
            return error.UnsupportedHi2V7Version;
        }
        if (!std.mem.eql(u8, self.filename, QAD_DELTA_OVERLAY_FILENAME)) {
            return error.InvalidQadOverlayFilename;
        }
        if (!self.real_text_calib) return error.SyntheticCalibForbidden;
        const floor = if (self.is_moe) MIN_MOE_CALIB_TOKENS else MIN_DENSE_CALIB_TOKENS;
        if (self.calib_tokens < floor) return error.InsufficientCalibTokens;
        if (self.tensor_names.len == 0) return error.EmptyQadOverlay;
        for (self.tensor_names) |name| {
            const allowed = std.mem.indexOf(u8, name, "norm") != null or
                std.mem.indexOf(u8, name, "router") != null or
                std.mem.indexOf(u8, name, "engram") != null or
                std.mem.indexOf(u8, name, "row_scale") != null or
                std.mem.indexOf(u8, name, "scale_mult") != null or
                std.mem.indexOf(u8, name, "cb3") != null or
                std.mem.indexOf(u8, name, "w4nl_lut") != null;
            if (!allowed) return error.DisallowedQadOverlayTensor;
        }
    }
};

pub const Hi2V7BlobHeader = extern struct {
    magic: [8]u8 = HI2_V7_BLOB_MAGIC,
    num_slices: u32,
    r_slice: u32,
    k_pad: u32,
    n_words: u32,
    flags: u32,
    uniform_cid: u8,
    tile_order: u8 = @intFromEnum(TileOrder.input_major),
    k_out: u16 = 0,
    rot_in: u16 = 128,
    rot_out: u16 = 1,
    blk_k: u32 = 0,
    col_seed: u32 = SEED_COL,
    row_seed: u32 = SEED_ROW_V6,
    codes_off: u64 = 0,
    row_scale_off: u64 = 0,
    exp_u4_off: u64 = 0,
    out_idx_off: u64 = 0,
    out_w_off: u64 = 0,
    out_scale_off: u64 = 0,
    cb3_words_off: u64 = 0,
    w4nl_lut_off: u64 = 0,
    total_words: u64 = 0,
    /// Backwards-compatible column/row offsets in the original unsharded matrix
    /// (previously zeroed `_pad: [8]u8`). Existing blobs have both fields set to 0.
    col_off: u32 = 0,
    row_off: u32 = 0,
};

comptime {
    if (@sizeOf(Hi2V7BlobHeader) != 128) {
        @compileError("Hi2V7BlobHeader must be exactly 128 bytes");
    }
}

pub fn validateBlobHeader(hdr: *const Hi2V7BlobHeader) !V7CodeSpec {
    if (!std.mem.eql(u8, &hdr.magic, &HI2_V7_BLOB_MAGIC)) return error.InvalidHi2V7Magic;
    if (hdr.tile_order != @intFromEnum(TileOrder.input_major)) return error.UnsupportedTileOrder;
    const spec = try codeSpecV7(hdr.uniform_cid);
    if (hdr.n_words != spec.n_words) return error.InvalidHi2V7TileWords;
    if (hdr.num_slices == 0 or hdr.r_slice == 0 or hdr.k_pad == 0) return error.InvalidHi2V7Shape;
    if ((hdr.r_slice % TILE_H_V7) != 0 or (hdr.k_pad % TILE_W_V7) != 0) return error.InvalidHi2V7Shape;
    try validateRotIn(hdr.rot_in);
    if ((hdr.k_pad % hdr.rot_in) != 0) return error.InvalidHi2V7Shape;
    try validateKOut(hdr.k_out, hdr.k_pad);
    try validateBlkK(hdr.blk_k, hdr.k_pad, hdr.rot_in);
    if (hdr.uniform_cid == V7_DRAFT_U2_CODE_ID and hdr.blk_k != 0) {
        return error.InvalidMicroExpBlockSize;
    }
    if ((hdr.col_off % hdr.rot_in) != 0) return error.UnsupportedHi2V7Rotation;
    if (hdr.rot_out > 1 and (hdr.row_off % hdr.rot_out) != 0) return error.UnsupportedHi2V7Rotation;
    return spec;
}

pub const RowRange = struct {
    row_start: u32,
    row_count: u32,
};

const SlicedBlobLayout = struct {
    buf: []align(64) u8,
    hdr: Hi2V7BlobHeader,
};

fn allocSlicedBlob(
    allocator: std.mem.Allocator,
    src: Hi2V7BlobView,
    num_slices: u32,
    r_slice: u32,
    k_pad: u32,
    k_out: u16,
    col_off: u32,
    row_off: u32,
) !SlicedBlobLayout {
    const n_rt: u64 = r_slice / TILE_H_V7;
    const n_kt: u64 = k_pad / TILE_W_V7;
    const total_words: u64 = @as(u64, num_slices) * n_rt * n_kt * @as(u64, src.hdr.n_words);
    const total_rows: usize = @as(usize, num_slices) * @as(usize, r_slice);

    var flags: u32 = src.hdr.flags;
    flags &= ~(BLOB_FLAG_HAS_MICRO_EXP_U4 | BLOB_FLAG_HAS_OUTLIER_STRIP | BLOB_FLAG_HAS_CB3 | BLOB_FLAG_HAS_W4NL_LUT);

    var cursor: usize = @sizeOf(Hi2V7BlobHeader);
    const codes_off = cursor;
    cursor = std.mem.alignForward(usize, cursor + @as(usize, @intCast(total_words)) * @sizeOf(u32), 64);

    const rs_off = cursor;
    cursor = std.mem.alignForward(usize, cursor + total_rows * @sizeOf(f32), 64);

    var exp_off: usize = 0;
    if (src.hdr.blk_k > 0) {
        flags |= BLOB_FLAG_HAS_MICRO_EXP_U4;
        exp_off = cursor;
        const exp_len = total_rows * (k_pad / src.hdr.blk_k) / 2;
        cursor = std.mem.alignForward(usize, cursor + exp_len, 64);
    }

    var out_idx_off: usize = 0;
    var out_w_off: usize = 0;
    var out_sc_off: usize = 0;
    if (k_out > 0) {
        flags |= BLOB_FLAG_HAS_OUTLIER_STRIP;
        out_idx_off = cursor;
        cursor = std.mem.alignForward(usize, cursor + @as(usize, k_out) * @sizeOf(u16), 64);
        out_w_off = cursor;
        cursor = std.mem.alignForward(usize, cursor + total_rows * @as(usize, k_out) * @sizeOf(i8), 64);
        out_sc_off = cursor;
        cursor = std.mem.alignForward(usize, cursor + total_rows * @sizeOf(u16), 64);
    }

    var cb3_off: usize = 0;
    if (src.cb3_words != null) {
        flags |= BLOB_FLAG_HAS_CB3;
        cb3_off = cursor;
        cursor = std.mem.alignForward(usize, cursor + 4 * @sizeOf(u32), 64);
    }

    var lut_off: usize = 0;
    if (src.w4nl_lut != null) {
        flags |= BLOB_FLAG_HAS_W4NL_LUT;
        lut_off = cursor;
        cursor = std.mem.alignForward(usize, cursor + 16 * @sizeOf(i8), 64);
    }

    const buf = try allocator.alignedAlloc(u8, .fromByteUnits(64), cursor);
    errdefer allocator.free(buf);
    @memset(buf, 0);

    const hdr = Hi2V7BlobHeader{
        .num_slices = num_slices,
        .r_slice = r_slice,
        .k_pad = k_pad,
        .n_words = src.hdr.n_words,
        .flags = flags,
        .uniform_cid = src.hdr.uniform_cid,
        .tile_order = src.hdr.tile_order,
        .k_out = k_out,
        .rot_in = src.hdr.rot_in,
        .rot_out = src.hdr.rot_out,
        .blk_k = src.hdr.blk_k,
        .col_seed = src.hdr.col_seed,
        .row_seed = src.hdr.row_seed,
        .codes_off = codes_off,
        .row_scale_off = rs_off,
        .exp_u4_off = exp_off,
        .out_idx_off = out_idx_off,
        .out_w_off = out_w_off,
        .out_scale_off = out_sc_off,
        .cb3_words_off = cb3_off,
        .w4nl_lut_off = lut_off,
        .total_words = total_words,
        .col_off = col_off,
        .row_off = row_off,
    };
    @memcpy(buf[0..@sizeOf(Hi2V7BlobHeader)], std.mem.asBytes(&hdr));
    if (src.cb3_words) |cb3| {
        @memcpy(buf[cb3_off..][0 .. 4 * @sizeOf(u32)], std.mem.sliceAsBytes(&cb3));
    }
    if (src.w4nl_lut) |lut| {
        @memcpy(buf[lut_off..][0..16], std.mem.sliceAsBytes(&lut));
    }
    return .{ .buf = buf, .hdr = hdr };
}

/// Slices one or more row ranges from every slice of a `HI2BLOB7` container (`input_major`).
/// Preserves `is_soa`, `exp_u4`, `OutlierStrip`, `cb3_words`, `w4nl_lut`, `rot_in`, `rot_out`,
/// `col_seed`, `row_seed`, and propagates `row_off` when slicing a single contiguous range.
pub fn sliceHi2V7BlobRowRanges(
    allocator: std.mem.Allocator,
    src_blob: []const u8,
    ranges: []const RowRange,
) ![]align(64) u8 {
    const src = try parseBlob(src_blob);
    if (ranges.len == 0) return error.InvalidHi2V7Shape;

    var total_rows: u32 = 0;
    for (ranges) |rg| {
        if (rg.row_count == 0 or (rg.row_start % TILE_H_V7) != 0 or (rg.row_count % TILE_H_V7) != 0) {
            return error.InvalidHi2V7Shape;
        }
        const end = std.math.add(u32, rg.row_start, rg.row_count) catch return error.RowShardOutOfBounds;
        if (end > src.hdr.r_slice) return error.RowShardOutOfBounds;
        total_rows = std.math.add(u32, total_rows, rg.row_count) catch return error.InvalidHi2V7Shape;
    }
    if (src.hdr.rot_out > 1) {
        if (ranges.len != 1 or (ranges[0].row_start % src.hdr.rot_out) != 0 or (total_rows % src.hdr.rot_out) != 0) {
            return error.UnsupportedHi2V7Rotation;
        }
    }

    const row_off_out: u32 = if (ranges.len == 1) src.hdr.row_off + ranges[0].row_start else src.hdr.row_off;
    const out = try allocSlicedBlob(
        allocator,
        src,
        src.hdr.num_slices,
        total_rows,
        src.hdr.k_pad,
        src.hdr.k_out,
        src.hdr.col_off,
        row_off_out,
    );
    errdefer allocator.free(out.buf);

    const n_slices: usize = src.hdr.num_slices;
    const n_rt_src: usize = src.hdr.r_slice / TILE_H_V7;
    const n_rt_dst: usize = total_rows / TILE_H_V7;
    const n_kt: usize = src.hdr.k_pad / TILE_W_V7;
    const nw: usize = src.hdr.n_words;
    const is_soa = src.isSoa();
    const k_out: usize = src.hdr.k_out;
    const exp_row_bytes: usize = if (src.hdr.blk_k > 0) (src.hdr.k_pad / src.hdr.blk_k) / 2 else 0;

    const dst_codes: [*]u32 = @ptrCast(@alignCast(out.buf.ptr + out.hdr.codes_off));
    const dst_rs: [*]f32 = @ptrCast(@alignCast(out.buf.ptr + out.hdr.row_scale_off));
    const dst_exp: ?[*]u8 = if (exp_row_bytes > 0) out.buf.ptr + out.hdr.exp_u4_off else null;
    const dst_ow: ?[*]i8 = if (k_out > 0) @ptrCast(out.buf.ptr + out.hdr.out_w_off) else null;
    const dst_os: ?[*]u16 = if (k_out > 0) @ptrCast(@alignCast(out.buf.ptr + out.hdr.out_scale_off)) else null;
    if (k_out > 0) {
        const dst_oidx: [*]u16 = @ptrCast(@alignCast(out.buf.ptr + out.hdr.out_idx_off));
        @memcpy(dst_oidx[0..k_out], src.out_idx);
    }

    for (0..n_slices) |s| {
        const src_c_s = src.codes[s * n_rt_src * n_kt * nw ..][0 .. n_rt_src * n_kt * nw];
        const dst_c_s = dst_codes[s * n_rt_dst * n_kt * nw ..][0 .. n_rt_dst * n_kt * nw];
        const src_rs_s = src.row_scale[s * src.hdr.r_slice ..][0..src.hdr.r_slice];
        const dst_rs_s = dst_rs[s * total_rows ..][0..total_rows];

        var r_dst: usize = 0;
        var rt_dst: usize = 0;
        for (ranges) |rg| {
            const rt0: usize = rg.row_start / TILE_H_V7;
            const rt_cnt: usize = rg.row_count / TILE_H_V7;
            for (0..n_kt) |kt| {
                if (is_soa) {
                    for (0..nw) |wi| {
                        const sb = (kt * nw + wi) * n_rt_src + rt0;
                        const db = (kt * nw + wi) * n_rt_dst + rt_dst;
                        @memcpy(dst_c_s[db..][0..rt_cnt], src_c_s[sb..][0..rt_cnt]);
                    }
                } else {
                    const sb = (kt * n_rt_src + rt0) * nw;
                    const db = (kt * n_rt_dst + rt_dst) * nw;
                    @memcpy(dst_c_s[db..][0 .. rt_cnt * nw], src_c_s[sb..][0 .. rt_cnt * nw]);
                }
            }
            @memcpy(dst_rs_s[r_dst..][0..rg.row_count], src_rs_s[rg.row_start..][0..rg.row_count]);
            if (exp_row_bytes > 0) {
                const sb = (s * src.hdr.r_slice + rg.row_start) * exp_row_bytes;
                const db = (s * total_rows + r_dst) * exp_row_bytes;
                @memcpy(dst_exp.?[db..][0 .. rg.row_count * exp_row_bytes], src.exp_u4[sb..][0 .. rg.row_count * exp_row_bytes]);
            }
            if (k_out > 0) {
                const wb = (s * src.hdr.r_slice + rg.row_start) * k_out;
                const dwb = (s * total_rows + r_dst) * k_out;
                @memcpy(dst_ow.?[dwb..][0 .. rg.row_count * k_out], src.out_w[wb..][0 .. rg.row_count * k_out]);
                const sb = s * src.hdr.r_slice + rg.row_start;
                const dsb = s * total_rows + r_dst;
                @memcpy(dst_os.?[dsb..][0..rg.row_count], src.out_scale[sb..][0..rg.row_count]);
            }
            rt_dst += rt_cnt;
            r_dst += rg.row_count;
        }
    }

    _ = try parseBlob(out.buf);
    return out.buf;
}

pub fn sliceHi2V7BlobRowSharded(
    allocator: std.mem.Allocator,
    src_blob: []const u8,
    row_lo: u32,
    row_count: u32,
) ![]align(64) u8 {
    return sliceHi2V7BlobRowRanges(allocator, src_blob, &.{.{
        .row_start = row_lo,
        .row_count = row_count,
    }});
}

pub fn sliceHi2V7BlobSplitHalfRowSharded(
    allocator: std.mem.Allocator,
    src_blob: []const u8,
    half_rows: u32,
    part_row_lo: u32,
    part_row_count: u32,
) ![]align(64) u8 {
    if (half_rows == 0 or (half_rows % TILE_H_V7) != 0) return error.InvalidHi2V7Shape;
    const end_second = std.math.add(u32, half_rows, part_row_lo) catch return error.RowShardOutOfBounds;
    return sliceHi2V7BlobRowRanges(allocator, src_blob, &.{
        .{ .row_start = part_row_lo, .row_count = part_row_count },
        .{ .row_start = end_second, .row_count = part_row_count },
    });
}

/// Slices columns `[k0, k0 + k_len)` from every slice of a `HI2BLOB7` container for
/// row-parallel K sharding. Requires `rot_in` and `TILE_W_V7` alignment, updates `col_off`,
/// slices `exp_u4` (supporting even or odd `k0 / blk_k`), and filters+remaps `OutlierStrip`.
pub fn sliceHi2V7BlobKShard(
    allocator: std.mem.Allocator,
    src_blob: []const u8,
    k0: u32,
    k_len: u32,
) ![]align(64) u8 {
    return sliceHi2V7BlobKShardImpl(allocator, src_blob, k0, k_len, false);
}

/// Like `sliceHi2V7BlobKShard`, but when the filtered outlier count falls between
/// valid widths (`0, 4, 8, 16`), pads the tail with an already-kept local outlier index
/// and `out_w = 0` so column stripping remains harmless and K-sharded dots stay exact.
pub fn sliceHi2V7BlobKShardPadded(
    allocator: std.mem.Allocator,
    src_blob: []const u8,
    k0: u32,
    k_len: u32,
) ![]align(64) u8 {
    return sliceHi2V7BlobKShardImpl(allocator, src_blob, k0, k_len, true);
}

fn sliceHi2V7BlobKShardImpl(
    allocator: std.mem.Allocator,
    src_blob: []const u8,
    k0: u32,
    k_len: u32,
    pad_outliers: bool,
) ![]align(64) u8 {
    const src = try parseBlob(src_blob);
    if (k_len == 0 or (k0 % src.hdr.rot_in) != 0 or (k_len % src.hdr.rot_in) != 0) {
        return error.UnsupportedHi2V7Rotation;
    }
    const k_end = std.math.add(u32, k0, k_len) catch return error.KShardOutOfBounds;
    if ((k0 % TILE_W_V7) != 0 or (k_len % TILE_W_V7) != 0 or k_end > src.hdr.k_pad) {
        return error.KShardOutOfBounds;
    }
    if (src.hdr.blk_k > 0) {
        try validateBlkK(src.hdr.blk_k, k_len, src.hdr.rot_in);
        if ((k0 % src.hdr.blk_k) != 0) return error.InvalidMicroExpBlockSize;
    }

    var kept_pos: [16]usize = undefined;
    var kept_idx: [16]u16 = undefined;
    var k_out_kept: u16 = 0;
    var k_out_new: u16 = 0;
    if (src.hdr.k_out > 0) {
        for (src.out_idx, 0..) |col, j| {
            if (col >= k0 and col < k_end) {
                kept_pos[k_out_kept] = j;
                kept_idx[k_out_kept] = @intCast(col - k0);
                k_out_kept += 1;
            }
        }
        k_out_new = if (pad_outliers and k_out_kept > 0) blk_pad: {
            if (k_out_kept <= 4) break :blk_pad 4;
            if (k_out_kept <= 8) break :blk_pad 8;
            break :blk_pad 16;
        } else k_out_kept;
        for (k_out_kept..k_out_new) |j| {
            kept_pos[j] = kept_pos[0];
            kept_idx[j] = kept_idx[0];
        }
        try validateKOut(k_out_new, k_len);
    }

    const out = try allocSlicedBlob(
        allocator,
        src,
        src.hdr.num_slices,
        src.hdr.r_slice,
        k_len,
        k_out_new,
        src.hdr.col_off + k0,
        src.hdr.row_off,
    );
    errdefer allocator.free(out.buf);

    const n_slices: usize = src.hdr.num_slices;
    const n_rt: usize = src.hdr.r_slice / TILE_H_V7;
    const n_kt_src: usize = src.hdr.k_pad / TILE_W_V7;
    const kt0: usize = k0 / TILE_W_V7;
    const kt_new: usize = k_len / TILE_W_V7;
    const nw: usize = src.hdr.n_words;
    const words_per_kt: usize = n_rt * nw;

    const dst_codes: [*]u32 = @ptrCast(@alignCast(out.buf.ptr + out.hdr.codes_off));
    const dst_rs: [*]f32 = @ptrCast(@alignCast(out.buf.ptr + out.hdr.row_scale_off));
    const total_rows: usize = n_slices * @as(usize, src.hdr.r_slice);
    @memcpy(dst_rs[0..total_rows], src.row_scale[0..total_rows]);

    // In `input_major` order, `kt` is the outermost axis for BOTH AoS and SoA,
    // so K-sharding each slice is one contiguous memcpy!
    for (0..n_slices) |s| {
        const src_off = (s * n_kt_src + kt0) * words_per_kt;
        const dst_off = s * kt_new * words_per_kt;
        @memcpy(dst_codes[dst_off..][0 .. kt_new * words_per_kt], src.codes[src_off..][0 .. kt_new * words_per_kt]);
    }

    if (src.hdr.blk_k > 0) {
        const b0: usize = k0 / src.hdr.blk_k;
        const b_src: usize = src.hdr.k_pad / src.hdr.blk_k;
        const b_dst: usize = k_len / src.hdr.blk_k;
        const rb_src: usize = b_src / 2;
        const rb_dst: usize = b_dst / 2;
        const dst_exp: [*]u8 = out.buf.ptr + out.hdr.exp_u4_off;
        for (0..total_rows) |r| {
            const srow = src.exp_u4[r * rb_src ..][0..rb_src];
            const drow = dst_exp[r * rb_dst ..][0..rb_dst];
            if ((b0 & 1) == 0) {
                @memcpy(drow, srow[b0 >> 1 ..][0..rb_dst]);
            } else {
                for (0..rb_dst) |i| {
                    const d0 = MicroExpU4.unpack(srow, b0 + 2 * i);
                    const d1 = MicroExpU4.unpack(srow, b0 + 2 * i + 1);
                    drow[i] = @as(u8, d0) | (@as(u8, d1) << 4);
                }
            }
        }
    }

    if (k_out_new > 0) {
        const dst_oidx: [*]u16 = @ptrCast(@alignCast(out.buf.ptr + out.hdr.out_idx_off));
        const dst_ow: [*]i8 = @ptrCast(out.buf.ptr + out.hdr.out_w_off);
        const dst_os: [*]u16 = @ptrCast(@alignCast(out.buf.ptr + out.hdr.out_scale_off));
        @memcpy(dst_oidx[0..k_out_new], kept_idx[0..k_out_new]);
        @memcpy(dst_os[0..total_rows], src.out_scale[0..total_rows]);
        const ko_src: usize = src.hdr.k_out;
        for (0..total_rows) |r| {
            for (0..k_out_kept) |j| {
                dst_ow[r * k_out_new + j] = src.out_w[r * ko_src + kept_pos[j]];
            }
            for (k_out_kept..k_out_new) |j| {
                dst_ow[r * k_out_new + j] = 0;
            }
        }
    }

    _ = try parseBlobEx(out.buf, pad_outliers);
    return out.buf;
}

/// Extracts every expert slice `s` where `(s % ep_world) == ep_rank` into a compact `HI2BLOB7`
/// containing `hdr.num_slices / ep_world` slices with full rows and columns.
pub fn sliceHi2V7BlobExpertShard(
    allocator: std.mem.Allocator,
    src_blob: []const u8,
    ep_world: u32,
    ep_rank: u32,
) ![]align(64) u8 {
    const src = try parseBlob(src_blob);
    if (ep_world == 0 or ep_rank >= ep_world) return error.InvalidTpWorld;
    if ((src.hdr.num_slices % ep_world) != 0) return error.InvalidHi2V7Shape;

    const n_local: u32 = src.hdr.num_slices / ep_world;
    const out = try allocSlicedBlob(
        allocator,
        src,
        n_local,
        src.hdr.r_slice,
        src.hdr.k_pad,
        src.hdr.k_out,
        src.hdr.col_off,
        src.hdr.row_off,
    );
    errdefer allocator.free(out.buf);

    const n_rt: usize = src.hdr.r_slice / TILE_H_V7;
    const n_kt: usize = src.hdr.k_pad / TILE_W_V7;
    const words_per_slice: usize = n_rt * n_kt * @as(usize, src.hdr.n_words);
    const rows_per_slice: usize = src.hdr.r_slice;
    const exp_per_slice: usize = if (src.hdr.blk_k > 0) rows_per_slice * (src.hdr.k_pad / src.hdr.blk_k) / 2 else 0;
    const k_out: usize = src.hdr.k_out;
    const ow_per_slice: usize = rows_per_slice * k_out;

    const dst_codes: [*]u32 = @ptrCast(@alignCast(out.buf.ptr + out.hdr.codes_off));
    const dst_rs: [*]f32 = @ptrCast(@alignCast(out.buf.ptr + out.hdr.row_scale_off));
    const dst_exp: ?[*]u8 = if (exp_per_slice > 0) out.buf.ptr + out.hdr.exp_u4_off else null;
    const dst_ow: ?[*]i8 = if (k_out > 0) @ptrCast(out.buf.ptr + out.hdr.out_w_off) else null;
    const dst_os: ?[*]u16 = if (k_out > 0) @ptrCast(@alignCast(out.buf.ptr + out.hdr.out_scale_off)) else null;
    if (k_out > 0) {
        const dst_oidx: [*]u16 = @ptrCast(@alignCast(out.buf.ptr + out.hdr.out_idx_off));
        @memcpy(dst_oidx[0..k_out], src.out_idx);
    }

    const ew: usize = @intCast(ep_world);
    const er: usize = @intCast(ep_rank);
    for (0..n_local) |d| {
        const s = er + d * ew;
        @memcpy(dst_codes[d * words_per_slice ..][0..words_per_slice], src.codes[s * words_per_slice ..][0..words_per_slice]);
        @memcpy(dst_rs[d * rows_per_slice ..][0..rows_per_slice], src.row_scale[s * rows_per_slice ..][0..rows_per_slice]);
        if (exp_per_slice > 0) {
            @memcpy(dst_exp.?[d * exp_per_slice ..][0..exp_per_slice], src.exp_u4[s * exp_per_slice ..][0..exp_per_slice]);
        }
        if (k_out > 0) {
            @memcpy(dst_ow.?[d * ow_per_slice ..][0..ow_per_slice], src.out_w[s * ow_per_slice ..][0..ow_per_slice]);
            @memcpy(dst_os.?[d * rows_per_slice ..][0..rows_per_slice], src.out_scale[s * rows_per_slice ..][0..rows_per_slice]);
        }
    }

    _ = try parseBlob(out.buf);
    return out.buf;
}

fn checkAlignedSection(buf_len: usize, off: u64, byte_len: u64) !void {
    if ((off & 63) != 0) return error.UnalignedBlobSection;
    if (off < @sizeOf(Hi2V7BlobHeader)) return error.InvalidBlobSectionOffset;
    const end = std.math.add(u64, off, byte_len) catch return error.InvalidBlobSectionOffset;
    if (end > buf_len) return error.TruncatedHi2V7Blob;
}

fn sliceAsConst(comptime T: type, buf: []const u8, off: u64, count: usize) ![]const T {
    const byte_len = std.math.mul(u64, count, @sizeOf(T)) catch return error.InvalidBlobSectionOffset;
    try checkAlignedSection(buf.len, off, byte_len);
    const start: usize = @intCast(off);
    const end: usize = start + @as(usize, @intCast(byte_len));
    const ptr: [*]const T = @ptrCast(@alignCast(buf[start..end].ptr));
    return ptr[0..count];
}

/// Read-only validated view over a `HI2BLOB7` binary container.
pub const Hi2V7BlobView = struct {
    hdr: Hi2V7BlobHeader,
    spec: V7CodeSpec,
    codes: []const u32,
    row_scale: []const f32,
    exp_u4: []const u8,
    out_idx: []const u16,
    out_w: []const i8,
    out_scale: []const u16,
    cb3_words: ?[4]u32,
    w4nl_lut: ?[16]i8,

    pub fn isSoa(self: Hi2V7BlobView) bool {
        return (self.hdr.flags & BLOB_FLAG_SOA) != 0;
    }

    pub fn sliceRows(self: Hi2V7BlobView) u32 {
        return self.hdr.r_slice;
    }

    pub fn cols(self: Hi2V7BlobView) u32 {
        return self.hdr.k_pad;
    }

    pub fn outlierStrip(self: Hi2V7BlobView, slice_idx: usize) OutlierStrip {
        const k_out = self.hdr.k_out;
        if (k_out == 0) return .{ .k_out = 0, .idx = &.{}, .w = &.{}, .scale = &.{} };
        const rows: usize = self.hdr.r_slice;
        const w_off = slice_idx * rows * k_out;
        const s_off = slice_idx * rows;
        return .{
            .k_out = k_out,
            .idx = self.out_idx,
            .w = self.out_w[w_off..][0 .. rows * k_out],
            .scale = self.out_scale[s_off..][0..rows],
        };
    }

    pub fn microExp(self: Hi2V7BlobView, slice_idx: usize) MicroExpU4 {
        if (self.hdr.blk_k == 0) return .{ .blk_k = 0, .packed_u4 = &.{} };
        const rows: usize = self.hdr.r_slice;
        const row_bytes: usize = (self.hdr.k_pad / self.hdr.blk_k) / 2;
        const off = slice_idx * rows * row_bytes;
        return .{
            .blk_k = self.hdr.blk_k,
            .packed_u4 = self.exp_u4[off..][0 .. rows * row_bytes],
        };
    }
};

const SectionRange = struct {
    start: u64,
    end: u64,
};

const SectionTracker = struct {
    ranges: [8]SectionRange = undefined,
    count: usize = 0,

    fn add(self: *SectionTracker, start: u64, byte_len: u64) !void {
        if (byte_len == 0) return;
        const end = std.math.add(u64, start, byte_len) catch return error.InvalidBlobSectionOffset;
        for (self.ranges[0..self.count]) |r| {
            if (start < r.end and r.start < end) return error.OverlappingSection;
        }
        std.debug.assert(self.count < self.ranges.len);
        self.ranges[self.count] = .{ .start = start, .end = end };
        self.count += 1;
    }
};

/// Parses and validates a complete 64-byte-aligned `HI2BLOB7` buffer.
pub fn parseBlob(buf: []const u8) !Hi2V7BlobView {
    return parseBlobEx(buf, false);
}

/// Like `parseBlob`, optionally permitting trailing zero-weight duplicate `out_idx[0]`
/// padding slots produced by `sliceHi2V7BlobKShardPadded`.
pub fn parseBlobEx(buf: []const u8, allow_dup_zero_w: bool) !Hi2V7BlobView {
    if (buf.len < @sizeOf(Hi2V7BlobHeader)) return error.TruncatedHi2V7Blob;
    if ((@intFromPtr(buf.ptr) & 7) != 0) return error.UnalignedBlobBase;
    var hdr: Hi2V7BlobHeader = undefined;
    @memcpy(std.mem.asBytes(&hdr), buf[0..@sizeOf(Hi2V7BlobHeader)]);
    const spec = try validateBlobHeader(&hdr);

    const n_rt: u64 = hdr.r_slice / TILE_H_V7;
    const n_kt: u64 = hdr.k_pad / TILE_W_V7;
    const expected_words = std.math.mul(
        u64,
        std.math.mul(u64, hdr.num_slices, std.math.mul(u64, n_rt, n_kt) catch return error.InvalidHi2V7Shape) catch return error.InvalidHi2V7Shape,
        hdr.n_words,
    ) catch return error.InvalidHi2V7Shape;
    if (hdr.total_words != expected_words) return error.InvalidHi2V7TotalWords;

    const total_rows: usize = @intCast(std.math.mul(u64, hdr.num_slices, hdr.r_slice) catch return error.InvalidHi2V7Shape);
    var sections: SectionTracker = .{};
    const codes = try sliceAsConst(u32, buf, hdr.codes_off, @intCast(expected_words));
    try sections.add(hdr.codes_off, @intCast(expected_words * @sizeOf(u32)));
    const row_scale = try sliceAsConst(f32, buf, hdr.row_scale_off, total_rows);
    try sections.add(hdr.row_scale_off, total_rows * @sizeOf(f32));

    var exp_u4: []const u8 = &.{};
    if ((hdr.flags & BLOB_FLAG_HAS_MICRO_EXP_U4) != 0 or hdr.blk_k > 0) {
        if (hdr.blk_k == 0) return error.InvalidMicroExpShape;
        const exp_len = total_rows * (hdr.k_pad / hdr.blk_k) / 2;
        exp_u4 = try sliceAsConst(u8, buf, hdr.exp_u4_off, exp_len);
        try sections.add(hdr.exp_u4_off, exp_len);
    }

    var out_idx: []const u16 = &.{};
    var out_w: []const i8 = &.{};
    var out_scale: []const u16 = &.{};
    if ((hdr.flags & BLOB_FLAG_HAS_OUTLIER_STRIP) != 0 or hdr.k_out > 0) {
        if (hdr.k_out == 0) return error.InvalidOutlierStripShape;
        out_idx = try sliceAsConst(u16, buf, hdr.out_idx_off, hdr.k_out);
        try sections.add(hdr.out_idx_off, @as(usize, hdr.k_out) * @sizeOf(u16));
        out_w = try sliceAsConst(i8, buf, hdr.out_w_off, total_rows * hdr.k_out);
        try sections.add(hdr.out_w_off, total_rows * hdr.k_out * @sizeOf(i8));
        out_scale = try sliceAsConst(u16, buf, hdr.out_scale_off, total_rows);
        try sections.add(hdr.out_scale_off, total_rows * @sizeOf(u16));
        const full_strip = OutlierStrip{
            .k_out = hdr.k_out,
            .idx = out_idx,
            .w = out_w,
            .scale = out_scale,
        };
        try full_strip.validateEx(@intCast(total_rows), hdr.k_pad, allow_dup_zero_w);
    }

    var cb3_words: ?[4]u32 = null;
    if ((hdr.flags & BLOB_FLAG_HAS_CB3) != 0) {
        const words = try sliceAsConst(u32, buf, hdr.cb3_words_off, 4);
        try sections.add(hdr.cb3_words_off, 4 * @sizeOf(u32));
        cb3_words = words[0..4].*;
    }

    var w4nl_lut: ?[16]i8 = null;
    if ((hdr.flags & BLOB_FLAG_HAS_W4NL_LUT) != 0) {
        const lut_bytes = try sliceAsConst(i8, buf, hdr.w4nl_lut_off, 16);
        try sections.add(hdr.w4nl_lut_off, 16 * @sizeOf(i8));
        const lut: [16]i8 = lut_bytes[0..16].*;
        try validateW4nlLut(lut);
        w4nl_lut = lut;
    }

    return .{
        .hdr = hdr,
        .spec = spec,
        .codes = codes,
        .row_scale = row_scale,
        .exp_u4 = exp_u4,
        .out_idx = out_idx,
        .out_w = out_w,
        .out_scale = out_scale,
        .cb3_words = cb3_words,
        .w4nl_lut = w4nl_lut,
    };
}

/// Validates a custom or default 16-entry `v7_w4nl_perm` signed `int8` LUT (`-128` forbidden).
pub fn validateW4nlLut(lut: [16]i8) !void {
    for (lut) |v| {
        if (v == -128) return error.InvalidPlain8Sentinel;
    }
}

/// Packs 256 4-bit indices (`0..15`) into 32 `u32` words (8 LE nibbles/word).
pub fn encodeW4nlPermIndices(indices: *const [TILE_ELEMS_V7]u4, words_out: []u32) !void {
    if (words_out.len != 32) return error.InvalidHi2V7TileWords;
    for (0..32) |wi| {
        var w: u32 = 0;
        for (0..8) |ni| {
            w |= @as(u32, indices[wi * 8 + ni]) << @intCast(4 * ni);
        }
        words_out[wi] = w;
    }
}

/// Nearest-entry scalar quantization of a 16x16 tile onto `v7_w4nl_perm` (`4.00 bpw`).
pub fn encodeW4nlPermTileF32(
    target: *const [TILE_ELEMS_V7]f32,
    lut_opt: ?[16]i8,
    q_out: *[TILE_ELEMS_V7]i8,
    words_out: []u32,
) !void {
    const lut = lut_opt orelse DEFAULT_W4NL_LUT;
    try validateW4nlLut(lut);
    if (words_out.len != 32) return error.InvalidHi2V7TileWords;
    var indices: [TILE_ELEMS_V7]u4 = undefined;
    for (0..TILE_ELEMS_V7) |i| {
        const y = target[i];
        var best_idx: u4 = 0;
        var best_err: f32 = std.math.inf(f32);
        for (lut, 0..) |lv, li| {
            const d = @as(f32, @floatFromInt(lv)) - y;
            const e = d * d;
            if (e < best_err) {
                best_err = e;
                best_idx = @intCast(li);
            }
        }
        indices[i] = best_idx;
        q_out[i] = lut[best_idx];
    }
    try encodeW4nlPermIndices(&indices, words_out);
}

/// Reference decoder for `v7_w4nl_perm` (`4.00 bpw`, 32 words/tile).
pub fn decodeW4nlPermTile(
    words: []const u32,
    lut_opt: ?[16]i8,
    out_i8: *[TILE_ELEMS_V7]i8,
) !void {
    if (words.len != 32) return error.InvalidHi2V7TileWords;
    const lut = lut_opt orelse DEFAULT_W4NL_LUT;
    try validateW4nlLut(lut);
    for (0..32) |wi| {
        const w = words[wi];
        for (0..8) |ni| {
            const idx: usize = @intCast((w >> @intCast(4 * ni)) & 0x0F);
            out_i8[wi * 8 + ni] = lut[idx];
        }
    }
}

/// Reference decoder for `v7_mxfp_e2m1_k2` / `v7_mxfp_e2m1_k3`.
/// Verifies every decoded `int8` is strictly in `{0, ±1, ±2, ±3, ±4, ±6, ±8, ±12}`.
pub fn decodeMxfpE2m1Tile(
    cid: u8,
    words: []const u32,
    out_i8: *[TILE_ELEMS_V7]i8,
) !void {
    const spec = try codeSpecV7(cid);
    if (spec.fam != FAM_V7_MXFP_E2M1) return error.UnknownHi2V7CodeId;
    if (words.len != spec.n_words) return error.InvalidHi2V7TileWords;
    const ks: u32 = spec.ks_c;
    const bc: u32 = 64 * ks;
    for (0..64) |t| {
        const end_pos: i64 = @intCast((t + 1) * ks);
        var x: u32 = 0;
        for (0..24) |off| {
            x = (x << 1) | streamBit(words, bc, end_pos - 24 + @as(i64, @intCast(off)));
        }
        const a: u32 = x *% v6.U24_K0[t & 3];
        for (0..4) |lane| {
            const idx: usize = @intCast((a >> @intCast(8 * lane + 4)) & 0x0F);
            const val = OCP_E2M1_X2_LUT[idx];
            if (!isValidOcpE2m1X2(val)) return error.InvalidOcpE2m1Value;
            out_i8[t * 4 + lane] = val;
        }
    }
}

/// Packs 256 2-bit unsigned codes (`0..3`) into 16 `u32` words (16 LE codes/word).
pub fn encodeDraftU2Tile(codes: *const [TILE_ELEMS_V7]u2, words_out: []u32) !void {
    if (words_out.len != 16) return error.InvalidHi2V7TileWords;
    for (0..16) |wi| {
        var w: u32 = 0;
        for (0..16) |ci| {
            w |= @as(u32, codes[wi * 16 + ci]) << @intCast(2 * ci);
        }
        words_out[wi] = w;
    }
}

/// Unpacks 16 `u32` words of `v7_draft_u2` into `{0, 1, 2, 3}` `i8` values.
pub fn decodeDraftU2Tile(words: []const u32, out_i8: *[TILE_ELEMS_V7]i8) !void {
    if (words.len != 16) return error.InvalidHi2V7TileWords;
    for (0..16) |wi| {
        const w = words[wi];
        for (0..16) |ci| {
            out_i8[wi * 16 + ci] = @intCast((w >> @intCast(2 * ci)) & 0x03);
        }
    }
}

pub const DraftU2GroupParams = struct {
    scale: u16, // f16 bits (positive finite)
    zp: u16, // f16 bits (finite)

    pub fn validate(self: DraftU2GroupParams) !void {
        if (!v6.isPositiveFiniteF16Bits(self.scale)) return error.InvalidDraftU2Params;
        const zp_h: f16 = @bitCast(self.zp);
        if (!std.math.isFinite(zp_h)) return error.InvalidDraftU2Params;
    }
};

pub fn encodeDraftU2Group128(
    src: *const [DRAFT_U2_GROUP_SIZE]f32,
    codes_out: *[DRAFT_U2_GROUP_SIZE]u2,
) DraftU2GroupParams {
    var min_v: f64 = src[0];
    var max_v: f64 = src[0];
    for (src[1..]) |x| {
        const v: f64 = x;
        min_v = @min(min_v, v);
        max_v = @max(max_v, v);
    }
    const zp_h: f16 = @floatCast(min_v);
    const zp_bits: u16 = @bitCast(zp_h);
    const zp_f64: f64 = @floatCast(zp_h);
    const span = max_v - zp_f64;
    const scale_bits: u16 = if (span > 0.0) positiveF16BitsFromF64(span / 3.0) else @bitCast(@as(f16, 1.0));
    const scale_f64 = v6.f16BitsToF64(scale_bits);
    const inv = if (span > 0.0) 1.0 / scale_f64 else 0.0;
    for (src, 0..) |x, i| {
        const q = std.math.clamp(roundEvenF64((@as(f64, x) - zp_f64) * inv), 0.0, 3.0);
        codes_out[i] = @intFromFloat(q);
    }
    return .{ .scale = scale_bits, .zp = zp_bits };
}

pub fn decodeDraftU2Group128(
    codes: *const [DRAFT_U2_GROUP_SIZE]u2,
    params: DraftU2GroupParams,
    dst: *[DRAFT_U2_GROUP_SIZE]f64,
) !void {
    try params.validate();
    const scale_f64 = v6.f16BitsToF64(params.scale);
    const zp_f64 = v6.f16BitsToF64(params.zp);
    for (codes, 0..) |q, i| {
        dst[i] = zp_f64 + @as(f64, @floatFromInt(q)) * scale_f64;
    }
}

/// Unified HI2 v7 16x16 tile reference decoder (16 v6.2 + 4 v7 codecs).
pub fn decodeTileV7(
    cid: u8,
    words: []const u32,
    cb3_a: ?[8]i8,
    cb3_b: ?[8]i8,
    w4nl_lut: ?[16]i8,
    strict: bool,
    out_i8: *[TILE_ELEMS_V7]i8,
) !void {
    const spec = try codeSpecV7(cid);
    if (words.len != spec.n_words) return error.InvalidHi2V7TileWords;
    return switch (spec.fam) {
        FAM_V7_W4NL_PERM => decodeW4nlPermTile(words, w4nl_lut, out_i8),
        FAM_V7_MXFP_E2M1 => decodeMxfpE2m1Tile(cid, words, out_i8),
        FAM_V7_DRAFT_U2 => decodeDraftU2Tile(words, out_i8),
        else => v6.decodeTileV6(cid, words, cb3_a, cb3_b, strict, out_i8),
    };
}

/// Decodes a full `input_major` (SoA or AoS) slice into row-major `int8_t[rows, cols]`.
pub fn decodeSliceToI8(
    cid: u8,
    is_soa: bool,
    codes: []const u32,
    rows: u32,
    cols: u32,
    cb3_a: ?[8]i8,
    cb3_b: ?[8]i8,
    w4nl_lut: ?[16]i8,
    strict: bool,
    out_i8: []i8,
) !void {
    const spec = try codeSpecV7(cid);
    if (rows == 0 or (rows % TILE_H_V7) != 0 or cols == 0 or (cols % TILE_W_V7) != 0) {
        return error.InvalidHi2V7Shape;
    }
    const n_rt: usize = rows / TILE_H_V7;
    const n_kt: usize = cols / TILE_W_V7;
    const n_words: usize = spec.n_words;
    if (codes.len != n_kt * n_rt * n_words or out_i8.len != @as(usize, rows) * cols) {
        return error.LengthMismatch;
    }
    var tile_words: [64]u32 = undefined;
    var tile_i8: [TILE_ELEMS_V7]i8 = undefined;
    for (0..n_kt) |kt| {
        for (0..n_rt) |rt| {
            const words_slice: []const u32 = if (is_soa) blk: {
                for (0..n_words) |w| {
                    tile_words[w] = codes[inputMajorSoaWordOffset(rt, kt, w, n_rt, n_words)];
                }
                break :blk tile_words[0..n_words];
            } else blk: {
                const tid = inputMajorTileIndex(rt, kt, n_rt, n_kt);
                break :blk codes[tid * n_words ..][0..n_words];
            };
            try decodeTileV7(cid, words_slice, cb3_a, cb3_b, w4nl_lut, strict, &tile_i8);
            for (0..TILE_H_V7) |tr| {
                const r = rt * TILE_H_V7 + tr;
                @memcpy(
                    out_i8[r * cols + kt * TILE_W_V7 ..][0..TILE_W_V7],
                    tile_i8[tr * TILE_W_V7 ..][0..TILE_W_V7],
                );
            }
        }
    }
}

/// CPU reference dequantization of one `input_major` slice into row-major `f64[rows, cols]`,
/// including `MicroExpU4`, optional `qad_scale_mult`, `draft_scale`/`draft_zp` (for cid=43),
/// and optional `OutlierStrip`.
pub fn dequantSliceToF64(
    cid: u8,
    is_soa: bool,
    codes: []const u32,
    row_scale: []const f32,
    qad_scale_mult: ?[]const f32,
    exp_u4: MicroExpU4,
    outliers: OutlierStrip,
    draft_scale: ?[]const u16,
    draft_zp: ?[]const u16,
    rows: u32,
    cols: u32,
    rot_in: u16,
    cb3_a: ?[8]i8,
    cb3_b: ?[8]i8,
    w4nl_lut: ?[16]i8,
    strict: bool,
    allocator: std.mem.Allocator,
    out_f64: []f64,
) !void {
    if (out_f64.len != @as(usize, rows) * cols) return error.LengthMismatch;
    if (row_scale.len != rows) return error.LengthMismatch;
    if (qad_scale_mult) |qm| {
        if (qm.len != rows) return error.LengthMismatch;
    }
    try exp_u4.validate(rows, cols, rot_in);
    try outliers.validate(rows, cols);

    const q_buf = try allocator.alloc(i8, @as(usize, rows) * cols);
    defer allocator.free(q_buf);
    try decodeSliceToI8(cid, is_soa, codes, rows, cols, cb3_a, cb3_b, w4nl_lut, strict, q_buf);

    if (cid == V7_DRAFT_U2_CODE_ID) {
        if (exp_u4.blk_k != 0) return error.InvalidMicroExpBlockSize;
        const ds = draft_scale orelse return error.MissingDraftU2Params;
        const dz = draft_zp orelse return error.MissingDraftU2Params;
        const n_grp: usize = cols / DRAFT_U2_GROUP_SIZE;
        if (cols % DRAFT_U2_GROUP_SIZE != 0 or ds.len != @as(usize, rows) * n_grp or dz.len != @as(usize, rows) * n_grp) {
            return error.InvalidDraftU2Params;
        }
        for (0..rows) |r| {
            const qm: f64 = if (qad_scale_mult) |m| m[r] else 1.0;
            for (0..n_grp) |g| {
                const params = DraftU2GroupParams{ .scale = ds[r * n_grp + g], .zp = dz[r * n_grp + g] };
                try params.validate();
                const sc = v6.f16BitsToF64(params.scale);
                const zp = v6.f16BitsToF64(params.zp);
                for (0..DRAFT_U2_GROUP_SIZE) |ci| {
                    const c = g * DRAFT_U2_GROUP_SIZE + ci;
                    const qv: f64 = @floatFromInt(q_buf[r * cols + c]);
                    out_f64[r * cols + c] = (zp + qv * sc) * qm;
                }
            }
        }
    } else {
        const n_blk: usize = if (exp_u4.blk_k > 0) cols / exp_u4.blk_k else 0;
        const row_exp_bytes: usize = n_blk / 2;
        for (0..rows) |r| {
            const qm: f64 = if (qad_scale_mult) |m| m[r] else 1.0;
            const rs: f64 = @as(f64, row_scale[r]) * qm;
            for (0..cols) |c| {
                const eff = if (exp_u4.blk_k > 0) blk: {
                    const d = MicroExpU4.unpack(exp_u4.packed_u4[r * row_exp_bytes ..][0..row_exp_bytes], c / exp_u4.blk_k);
                    break :blk MicroExpU4.effectiveScale(rs, d);
                } else rs;
                out_f64[r * cols + c] = @as(f64, @floatFromInt(q_buf[r * cols + c])) * eff;
            }
        }
    }
    try outliers.applyToRowMajor(out_f64, rows, cols);
}

/// CPU reference quantized GEMM/GEMV matching the exact GPU integer accumulation
/// + `MicroExpU4` + `qad_scale_mult` + `OutlierStrip` epilogue contract.
pub fn refGemmI8(
    cid: u8,
    is_soa: bool,
    codes: []const u32,
    row_scale: []const f32,
    qad_scale_mult: ?[]const f32,
    exp_u4: MicroExpU4,
    outliers: OutlierStrip,
    draft_scale: ?[]const u16,
    draft_zp: ?[]const u16,
    x_i8: []const i8,
    x_sc: []const f32,
    x_raw: ?[]const f32,
    m_tokens: u32,
    rows: u32,
    cols: u32,
    rot_in: u16,
    cb3_a: ?[8]i8,
    cb3_b: ?[8]i8,
    w4nl_lut: ?[16]i8,
    strict: bool,
    allocator: std.mem.Allocator,
    out_f32: []f32,
) !void {
    if (x_i8.len != @as(usize, m_tokens) * cols or x_sc.len != m_tokens or out_f32.len != @as(usize, m_tokens) * rows) {
        return error.LengthMismatch;
    }
    if (x_raw) |xr| {
        if (xr.len != @as(usize, m_tokens) * cols) return error.LengthMismatch;
    }
    try exp_u4.validate(rows, cols, rot_in);
    try outliers.validate(rows, cols);

    const q_buf = try allocator.alloc(i8, @as(usize, rows) * cols);
    defer allocator.free(q_buf);
    try decodeSliceToI8(cid, is_soa, codes, rows, cols, cb3_a, cb3_b, w4nl_lut, strict, q_buf);

    if (cid == V7_DRAFT_U2_CODE_ID) {
        if (exp_u4.blk_k != 0) return error.InvalidMicroExpBlockSize;
        const ds = draft_scale orelse return error.MissingDraftU2Params;
        const dz = draft_zp orelse return error.MissingDraftU2Params;
        const n_grp: usize = cols / DRAFT_U2_GROUP_SIZE;
        if (cols % DRAFT_U2_GROUP_SIZE != 0 or ds.len != @as(usize, rows) * n_grp or dz.len != @as(usize, rows) * n_grp) {
            return error.InvalidDraftU2Params;
        }
        for (0..m_tokens) |m| {
            const x_row = x_i8[m * cols ..][0..cols];
            for (0..rows) |r| {
                const q_row = q_buf[r * cols ..][0..cols];
                var acc: f32 = 0.0;
                for (0..n_grp) |g| {
                    var dot_qx: i32 = 0;
                    var sum_x: i32 = 0;
                    for (0..DRAFT_U2_GROUP_SIZE) |ci| {
                        const c = g * DRAFT_U2_GROUP_SIZE + ci;
                        const xv: i32 = x_row[c];
                        dot_qx += @as(i32, q_row[c]) * xv;
                        sum_x += xv;
                    }
                    const sc_f: f32 = @floatCast(v6.f16BitsToF64(ds[r * n_grp + g]));
                    const zp_f: f32 = @floatCast(v6.f16BitsToF64(dz[r * n_grp + g]));
                    acc += zp_f * @as(f32, @floatFromInt(sum_x)) + sc_f * @as(f32, @floatFromInt(dot_qx));
                }
                const qm: f32 = if (qad_scale_mult) |qm_arr| qm_arr[r] else 1.0;
                var val: f32 = acc * x_sc[m] * qm;
                if (outliers.k_out > 0) {
                    if (x_raw) |xr| {
                        val += evalOutlierDot(outliers, r, xr[m * cols ..][0..cols]);
                    }
                }
                out_f32[m * rows + r] = val;
            }
        }
        return;
    }

    const n_blk: usize = if (exp_u4.blk_k > 0) cols / exp_u4.blk_k else 0;
    const row_exp_bytes: usize = n_blk / 2;
    const step_k: usize = if (exp_u4.blk_k > 0) exp_u4.blk_k else cols;

    for (0..m_tokens) |m| {
        const x_row = x_i8[m * cols ..][0..cols];
        for (0..rows) |r| {
            const q_row = q_buf[r * cols ..][0..cols];
            var acc: f32 = 0.0;
            var b: usize = 0;
            var c0: usize = 0;
            while (c0 < cols) : ({
                c0 += step_k;
                b += 1;
            }) {
                var dot: i32 = 0;
                for (0..step_k) |ci| {
                    dot += @as(i32, q_row[c0 + ci]) * @as(i32, x_row[c0 + ci]);
                }
                const p2: f32 = if (exp_u4.blk_k > 0) blk: {
                    const d = MicroExpU4.unpack(exp_u4.packed_u4[r * row_exp_bytes ..][0..row_exp_bytes], b);
                    break :blk MicroExpU4.effectiveScaleF32(1.0, d);
                } else 1.0;
                acc += @as(f32, @floatFromInt(dot)) * p2;
            }
            const qm: f32 = if (qad_scale_mult) |qm_arr| qm_arr[r] else 1.0;
            var val: f32 = acc * x_sc[m] * row_scale[r] * qm;
            if (outliers.k_out > 0) {
                if (x_raw) |xr| {
                    val += evalOutlierDot(outliers, r, xr[m * cols ..][0..cols]);
                }
            }
            out_f32[m * rows + r] = val;
        }
    }
}

fn evalOutlierDot(outliers: OutlierStrip, r: usize, x_raw_row: []const f32) f32 {
    var acc: f32 = 0.0;
    const w_row = outliers.w[r * outliers.k_out ..][0..outliers.k_out];
    for (outliers.idx, 0..) |col, j| {
        acc += @as(f32, @floatFromInt(w_row[j])) * x_raw_row[col];
    }
    const os: f32 = @floatCast(v6.f16BitsToF64(outliers.scale[r]));
    return acc * os;
}

/// Exact AMD RDNA1/2/3 hardware model of `v_perm_b32(src0, src1, sel)`:
///   - `0..3`: byte `sel` of `src1`
///   - `4..7`: byte `sel - 4` of `src0`
///   - `8..11`: sign-extension (bit 7) of byte `sel - 8` of `src1`
///   - `12`: constant `0x00`
///   - `>= 13`: constant `0xFF` (critical: NOT `0x00`!)
fn rdnaHwPermB32(src0: u32, src1: u32, sel: u32) u32 {
    var out: u32 = 0;
    for (0..4) |lane| {
        const s: u8 = @truncate(sel >> @intCast(8 * lane));
        const b: u32 = if (s < 4)
            (src1 >> @intCast(8 * s)) & 0xFF
        else if (s < 8)
            (src0 >> @intCast(8 * (s - 4))) & 0xFF
        else if (s < 12) blk: {
            const bit7 = (src1 >> @intCast(8 * (s - 8) + 7)) & 1;
            break :blk if (bit7 != 0) 0xFF else 0x00;
        } else if (s == 12)
            0x00
        else
            0xFF;
        out |= b << @intCast(8 * lane);
    }
    return out;
}

/// Hardware-exact 6-VALU/4w `v_perm_b32` 16-entry signed int8 LUT lookup used by
/// `hi2_v7.hip` (all selectors strictly in `0..7` — avoids `sel >= 13 -> 0xFF`).
pub fn rdnaHwLut16Decode4(lut_words: [4]u32, idx_w: u32) u32 {
    const m_sel: u32 = idx_w & 0x07070707;
    const lo = rdnaHwPermB32(lut_words[1], lut_words[0], m_sel);
    const hi = rdnaHwPermB32(lut_words[3], lut_words[2], m_sel);
    const s_sel: u32 = ((idx_w >> 1) & 0x04040404) | 0x03020100;
    return rdnaHwPermB32(hi, lo, s_sel);
}

// ---------------------------------------------------------------------------
// Tests
// ---------------------------------------------------------------------------

test "CODES_V7 has 20 codecs, <= 12 VALU/4w, and removes plain5/6/7" {
    try std.testing.expectEqual(@as(usize, 20), CODES_V7.len);
    for (CODES_V7) |spec| {
        try std.testing.expect(spec.valu_per_4w <= MAX_VALU_PER_4W);
        try std.testing.expectEqual(spec, try codeSpecV7(spec.code_id));
        try std.testing.expectEqual(spec, try codeSpecV7ByName(spec.name));
    }
    try std.testing.expectError(error.RemovedPlainCodec, codeSpecV7(22));
    try std.testing.expectError(error.RemovedPlainCodec, codeSpecV7(32));
    try std.testing.expectError(error.RemovedPlainCodec, codeSpecV7ByName("plain5"));
    try std.testing.expectError(error.RemovedPlainCodec, codeSpecV7ByName("plain6"));
    try std.testing.expectError(error.RemovedPlainCodec, codeSpecV7ByName("plain7"));
    try std.testing.expectError(error.UnknownHi2V7CodeId, codeSpecV7(11)); // legacy 16-VALU u24_ih4s
    try std.testing.expectError(error.UnknownHi2V7CodeId, codeSpecV7(99));
    try std.testing.expectError(error.UnknownHi2V7CodeId, codeSpecV7(255));
    // Verify cid=2 (u24_tri_k2p5) spec and decodeTileV7 normative vector parity.
    const c2 = try codeSpecV7(2);
    try std.testing.expectEqualStrings("u24_tri_k2p5", c2.name);
    try std.testing.expectEqual(@as(u8, 20), c2.n_words);
    try std.testing.expectEqual(@as(u8, 10), c2.ks_c);
    try std.testing.expectEqual(@as(u16, 250), c2.bpw_x100);
    try std.testing.expectEqual(@as(u8, 7), c2.valu_per_4w);
    var c2_raw: [80]u8 = undefined;
    for (0..80) |j| c2_raw[j] = @intCast((37 * j + 11) & 0xFF);
    var c2_words: [20]u32 = undefined;
    for (0..20) |wi| c2_words[wi] = std.mem.readInt(u32, c2_raw[wi * 4 ..][0..4], .little);
    var c2_out: [TILE_ELEMS_V7]i8 = undefined;
    try decodeTileV7(2, &c2_words, null, null, null, false, &c2_out);
    try std.testing.expectEqualSlices(i8, &.{ -7, 1, 13, -5, 2, -1, -7, 4 }, c2_out[0..8]);
    var c2_dig: [32]u8 = undefined;
    std.crypto.hash.sha2.Sha256.hash(std.mem.sliceAsBytes(&c2_out), &c2_dig, .{});
    const c2_hex = std.fmt.bytesToHex(c2_dig[0..8], .lower);
    try std.testing.expectEqualSlices(u8, "af8f8421fa1d2983", &c2_hex);
    try std.testing.expectError(error.ValuBudgetExceeded, validateValuBudget(13));
    try std.testing.expectError(error.MixedCodecIdsForbidden, validateUniformCodecIds(&.{ 1, 1, 5 }));
    try std.testing.expectEqual(@as(u8, 40), try validateUniformCodecIds(&.{ 40, 40, 40 }));
    try std.testing.expectError(error.UnsupportedTileOrder, parseTileOrder("row_major"));
    try std.testing.expectEqual(TileOrder.input_major, try parseTileOrder("input_major"));
}

test "packed ABI LUT words match normative W4NL and OCP E2M1x2 tables under true RDNA v_perm_b32" {
    const w4nl_words = packLut16Words(DEFAULT_W4NL_LUT);
    try std.testing.expectEqual([4]u32{ 0x261A1005, 0x72554233, 0xDAE6F0FB, 0x8EABBECD }, w4nl_words);
    const e2m1_words = packLut16Words(OCP_E2M1_X2_LUT);
    try std.testing.expectEqual([4]u32{ 0x03020100, 0x0C080604, 0xFDFEFF00, 0xF4F8FAFC }, e2m1_words);

    inline for (.{
        .{ w4nl_words, DEFAULT_W4NL_LUT },
        .{ e2m1_words, OCP_E2M1_X2_LUT },
    }) |pair| {
        const words = pair[0];
        const full_lut = pair[1];
        for (0..4) |base_idx| {
            const idx_w: u32 = @intCast(
                (base_idx * 4 + 0) |
                    ((base_idx * 4 + 1) << 8) |
                    ((base_idx * 4 + 2) << 16) |
                    ((base_idx * 4 + 3) << 24),
            );
            const q_w = rdnaHwLut16Decode4(words, idx_w);
            for (0..4) |lane| {
                const got: i8 = @bitCast(@as(u8, @truncate(q_w >> @intCast(8 * lane))));
                try std.testing.expectEqual(full_lut[base_idx * 4 + lane], got);
            }
        }
    }

    // Confirm naive dual-v_perm_b32 fails on idx in {13,14,15} under true RDNA2 ISA.
    const pos_lo: u32 = 0x261A1005;
    const pos_hi: u32 = 0x72554233;
    const bad_pos = rdnaHwPermB32(pos_hi, pos_lo, 0x0F0E0D0C);
    try std.testing.expectEqual(@as(u32, 0xFFFFFF00), bad_pos);

    for (OCP_E2M1_X2_LUT) |v| {
        try std.testing.expect(isValidOcpE2m1X2(v));
        const c = try e2m1X2ToCode(v);
        try std.testing.expectEqual(v, OCP_E2M1_X2_LUT[c]);
    }
    try std.testing.expectError(error.InvalidOcpE2m1Value, e2m1X2ToCode(5));
}

test "HI2BLOB7 parser validates alignment, uniform codec, input_major, OutlierStrip, and MicroExpU4" {
    const alloc = std.testing.allocator;
    const rows: u32 = 16;
    const cols: u32 = 128;
    const n_rt: usize = 1;
    const n_kt: usize = cols / TILE_W_V7;
    const n_words: usize = 32;
    const codes_len = n_rt * n_kt * n_words;

    const codes_off: usize = 128;
    const codes_bytes = codes_len * 4;
    const rs_off: usize = std.mem.alignForward(usize, codes_off + codes_bytes, 64);
    const rs_bytes = rows * 4;
    const exp_off: usize = std.mem.alignForward(usize, rs_off + rs_bytes, 64);
    const exp_bytes = rows * (cols / 64) / 2;
    const out_idx_off: usize = std.mem.alignForward(usize, exp_off + exp_bytes, 64);
    const out_idx_bytes = 4 * 2;
    const out_w_off: usize = std.mem.alignForward(usize, out_idx_off + out_idx_bytes, 64);
    const out_w_bytes = rows * 4;
    const out_sc_off: usize = std.mem.alignForward(usize, out_w_off + out_w_bytes, 64);
    const out_sc_bytes = rows * 2;
    const lut_off: usize = std.mem.alignForward(usize, out_sc_off + out_sc_bytes, 64);
    const total_len: usize = std.mem.alignForward(usize, lut_off + 16, 64);

    const buf = try alloc.alignedAlloc(u8, .@"64", total_len);
    defer alloc.free(buf);
    @memset(buf, 0);

    const hdr = Hi2V7BlobHeader{
        .num_slices = 1,
        .r_slice = rows,
        .k_pad = cols,
        .n_words = @intCast(n_words),
        .flags = BLOB_FLAG_SOA | BLOB_FLAG_HAS_MICRO_EXP_U4 | BLOB_FLAG_HAS_OUTLIER_STRIP | BLOB_FLAG_HAS_W4NL_LUT,
        .uniform_cid = V7_W4NL_PERM_CODE_ID,
        .k_out = 4,
        .rot_in = 128,
        .blk_k = 64,
        .codes_off = codes_off,
        .row_scale_off = rs_off,
        .exp_u4_off = exp_off,
        .out_idx_off = out_idx_off,
        .out_w_off = out_w_off,
        .out_scale_off = out_sc_off,
        .w4nl_lut_off = lut_off,
        .total_words = codes_len,
    };
    @memcpy(buf[0..128], std.mem.asBytes(&hdr));

    // Populate codes, row scales, micro-exponents, outlier strip, and custom LUT.
    const codes_ptr: [*]u32 = @ptrCast(@alignCast(buf[codes_off..].ptr));
    for (0..codes_len) |i| codes_ptr[i] = @intCast((i * 0x1357_9BDF) & 0xFFFF_FFFF);
    const rs_ptr: [*]f32 = @ptrCast(@alignCast(buf[rs_off..].ptr));
    for (0..rows) |r| rs_ptr[r] = 0.05 + @as(f32, @floatFromInt(r)) * 0.01;
    for (0..rows) |r| buf[exp_off + r] = @intCast(((r % 4) << 4) | (r % 3));
    const idx_ptr: [*]u16 = @ptrCast(@alignCast(buf[out_idx_off..].ptr));
    idx_ptr[0..4].* = .{ 1, 17, 63, 127 };
    const ow_ptr: [*]i8 = @ptrCast(@alignCast(buf[out_w_off..].ptr));
    for (0..rows * 4) |i| ow_ptr[i] = @intCast(@as(i32, @intCast(i % 21)) - 10);
    const osc_ptr: [*]u16 = @ptrCast(@alignCast(buf[out_sc_off..].ptr));
    for (0..rows) |r| osc_ptr[r] = @bitCast(@as(f16, 0.25));
    const lut_ptr: [*]i8 = @ptrCast(@alignCast(buf[lut_off..].ptr));
    lut_ptr[0..16].* = DEFAULT_W4NL_LUT;

    const view = try parseBlob(buf);
    try std.testing.expect(view.isSoa());
    try std.testing.expectEqual(@as(u8, V7_W4NL_PERM_CODE_ID), view.hdr.uniform_cid);

    var dq: [rows * cols]f64 = undefined;
    try dequantSliceToF64(
        view.hdr.uniform_cid,
        view.isSoa(),
        view.codes,
        view.row_scale,
        null,
        view.microExp(0),
        view.outlierStrip(0),
        null,
        null,
        rows,
        cols,
        view.hdr.rot_in,
        null,
        null,
        view.w4nl_lut,
        true,
        alloc,
        &dq,
    );

    // Reject bad magic, tile_order=1, plain6, and unaligned section.
    var bad_buf = try alloc.alignedAlloc(u8, .@"64", total_len);
    defer alloc.free(bad_buf);
    @memcpy(bad_buf, buf);
    bad_buf[7] = '6';
    try std.testing.expectError(error.InvalidHi2V7Magic, parseBlob(bad_buf));

    @memcpy(bad_buf, buf);
    var bad_hdr = hdr;
    bad_hdr.tile_order = 1;
    @memcpy(bad_buf[0..128], std.mem.asBytes(&bad_hdr));
    try std.testing.expectError(error.UnsupportedTileOrder, parseBlob(bad_buf));

    bad_hdr = hdr;
    bad_hdr.uniform_cid = REMOVED_PLAIN6_CODE_ID;
    @memcpy(bad_buf[0..128], std.mem.asBytes(&bad_hdr));
    try std.testing.expectError(error.RemovedPlainCodec, parseBlob(bad_buf));

    bad_hdr = hdr;
    bad_hdr.exp_u4_off += 4;
    @memcpy(bad_buf[0..128], std.mem.asBytes(&bad_hdr));
    try std.testing.expectError(error.UnalignedBlobSection, parseBlob(bad_buf));

    // Disjoint sections pass (already asserted above); reject overlapping 64-byte-aligned sections.
    bad_hdr = hdr;
    bad_hdr.row_scale_off = bad_hdr.codes_off;
    @memcpy(bad_buf[0..128], std.mem.asBytes(&bad_hdr));
    try std.testing.expectError(error.OverlappingSection, parseBlob(bad_buf));

    bad_hdr = hdr;
    bad_hdr.exp_u4_off = bad_hdr.codes_off + 64;
    @memcpy(bad_buf[0..128], std.mem.asBytes(&bad_hdr));
    try std.testing.expectError(error.OverlappingSection, parseBlob(bad_buf));

    bad_hdr = hdr;
    bad_hdr.w4nl_lut_off = bad_hdr.out_scale_off;
    @memcpy(bad_buf[0..128], std.mem.asBytes(&bad_hdr));
    try std.testing.expectError(error.OverlappingSection, parseBlob(bad_buf));
}

test "v7_w4nl_perm, v7_mxfp_e2m1_k2/k3, and v7_draft_u2 SoA/AoS decode and refGemmI8 parity" {
    const alloc = std.testing.allocator;
    const rows: u32 = 16;
    const cols: u32 = 128;
    const m: u32 = 2;
    const n_rt: usize = 1;
    const n_kt: usize = cols / TILE_W_V7;

    var x_i8: [m * cols]i8 = undefined;
    var x_raw: [m * cols]f32 = undefined;
    for (0..m * cols) |i| {
        x_i8[i] = @intCast(@as(i32, @intCast((i * 7 + 3) % 31)) - 15);
        x_raw[i] = @as(f32, @floatFromInt(x_i8[i])) * 0.125;
    }
    const x_sc = [m]f32{ 0.05, 0.08 };
    var row_scale: [rows]f32 = undefined;
    var qad_mult: [rows]f32 = undefined;
    for (0..rows) |r| {
        row_scale[r] = 0.02 + @as(f32, @floatFromInt(r)) * 0.005;
        qad_mult[r] = 0.9 + @as(f32, @floatFromInt(r)) * 0.02;
    }
    const out_idx = [4]u16{ 2, 19, 64, 125 };
    var out_w: [rows * 4]i8 = undefined;
    var out_scale: [rows]u16 = undefined;
    for (0..rows) |r| {
        out_scale[r] = @bitCast(@as(f16, 0.5));
        for (0..4) |j| out_w[r * 4 + j] = @intCast(@as(i32, @intCast((r * 5 + j * 3) % 25)) - 12);
    }
    const strip = OutlierStrip{ .k_out = 4, .idx = &out_idx, .w = &out_w, .scale = &out_scale };

    var exp_bytes: [rows * (cols / 32) / 2]u8 = undefined;
    for (0..rows) |r| {
        exp_bytes[r * 2 + 0] = @intCast(((r % 5) << 4) | (r % 3));
        exp_bytes[r * 2 + 1] = @intCast(((r % 4) << 4) | (r % 7));
    }
    const exp_u4 = MicroExpU4{ .blk_k = 32, .packed_u4 = &exp_bytes };

    const codecs = [_]u8{
        V7_W4NL_PERM_CODE_ID,
        V7_MXFP_E2M1_K2_CODE_ID,
        V7_MXFP_E2M1_K3_CODE_ID,
        V7_DRAFT_U2_CODE_ID,
    };

    var draft_sc: [rows]u16 = undefined;
    var draft_zp: [rows]u16 = undefined;
    for (0..rows) |r| {
        draft_sc[r] = @bitCast(@as(f16, 0.25));
        draft_zp[r] = @bitCast(@as(f16, -0.5));
    }

    for (codecs) |cid| {
        const spec = try codeSpecV7(cid);
        const nw: usize = spec.n_words;
        const total_words = n_kt * n_rt * nw;
        const aos = try alloc.alloc(u32, total_words);
        defer alloc.free(aos);
        const soa = try alloc.alloc(u32, total_words);
        defer alloc.free(soa);

        for (0..n_kt) |kt| {
            for (0..n_rt) |rt| {
                const tid = inputMajorTileIndex(rt, kt, n_rt, n_kt);
                for (0..nw) |w| {
                    const val: u32 = (@as(u32, cid) *% 0x0101_0101) ^ (@as(u32, @truncate(kt * 37 + w * 13 + rt)) *% 0x9E37_79B9);
                    aos[tid * nw + w] = val;
                    soa[inputMajorSoaWordOffset(rt, kt, w, n_rt, nw)] = val;
                }
            }
        }

        const is_draft = (cid == V7_DRAFT_U2_CODE_ID);
        const use_exp: MicroExpU4 = if (is_draft) .{ .blk_k = 0, .packed_u4 = &.{} } else exp_u4;
        const ds_opt: ?[]const u16 = if (is_draft) &draft_sc else null;
        const dz_opt: ?[]const u16 = if (is_draft) &draft_zp else null;

        var y_aos: [m * rows]f32 = undefined;
        var y_soa: [m * rows]f32 = undefined;
        try refGemmI8(cid, false, aos, &row_scale, &qad_mult, use_exp, strip, ds_opt, dz_opt, &x_i8, &x_sc, &x_raw, m, rows, cols, 128, null, null, null, true, alloc, &y_aos);
        try refGemmI8(cid, true, soa, &row_scale, &qad_mult, use_exp, strip, ds_opt, dz_opt, &x_i8, &x_sc, &x_raw, m, rows, cols, 128, null, null, null, true, alloc, &y_soa);
        try std.testing.expectEqualSlices(f32, &y_aos, &y_soa);

        // Cross-check refGemmI8 against dequantSliceToF64 dot product (including OutlierStrip!).
        var dq: [rows * cols]f64 = undefined;
        try dequantSliceToF64(cid, true, soa, &row_scale, &qad_mult, use_exp, strip, ds_opt, dz_opt, rows, cols, 128, null, null, null, true, alloc, &dq);
        // Zero-outlier version to verify main body vs x_i8*x_sc + outlier vs x_raw independently.
        var dq_main: [rows * cols]f64 = undefined;
        try dequantSliceToF64(cid, true, soa, &row_scale, &qad_mult, use_exp, .{ .k_out = 0, .idx = &.{}, .w = &.{}, .scale = &.{} }, ds_opt, dz_opt, rows, cols, 128, null, null, null, true, alloc, &dq_main);
        for (0..m) |mi| {
            for (0..rows) |r| {
                var ref: f64 = 0.0;
                for (0..cols) |c| {
                    ref += dq_main[r * cols + c] * @as(f64, @floatFromInt(x_i8[mi * cols + c])) * @as(f64, x_sc[mi]);
                }
                for (out_idx, 0..) |col, j| {
                    ref += @as(f64, @floatFromInt(out_w[r * 4 + j])) * v6.f16BitsToF64(out_scale[r]) * @as(f64, x_raw[mi * cols + col]);
                }
                try std.testing.expectApproxEqAbs(@as(f32, @floatCast(ref)), y_soa[mi * rows + r], 1e-4);
            }
        }
    }
}

test "QadDeltaOverlay rejects synthetic data and below-floor token counts" {
    const ok_overlay = QadDeltaOverlay{
        .calib_tokens = MIN_MOE_CALIB_TOKENS,
        .real_text_calib = true,
        .is_moe = true,
        .tensor_names = &.{ "layers.0.norm.weight", "layers.0.scale_mult", "layers.0.w4nl_lut" },
    };
    try ok_overlay.validate();

    var bad = ok_overlay;
    bad.real_text_calib = false;
    try std.testing.expectError(error.SyntheticCalibForbidden, bad.validate());

    bad = ok_overlay;
    bad.calib_tokens = MIN_DENSE_CALIB_TOKENS;
    try std.testing.expectError(error.InsufficientCalibTokens, bad.validate());

    bad = ok_overlay;
    bad.is_moe = false;
    bad.calib_tokens = MIN_DENSE_CALIB_TOKENS;
    try bad.validate();

    bad = ok_overlay;
    bad.tensor_names = &.{"layers.0.q_proj.weight"};
    try std.testing.expectError(error.DisallowedQadOverlayTensor, bad.validate());
}

test "GPU bit-exact decoder formulas match reference for w4nl_perm, mxfp_e2m1_k2/k3, and draft_u2" {
    // 1. v7_decode_w4nl_8 (even/odd hardware-exact LUT + interleave) vs decodeW4nlPermTile.
    const w4nl_words = packLut16Words(DEFAULT_W4NL_LUT);
    var tile32: [32]u32 = undefined;
    for (0..32) |i| tile32[i] = (@as(u32, @intCast(i)) *% 0x1122_3344) ^ 0xFEDC_BA98;
    var ref_w4nl: [TILE_ELEMS_V7]i8 = undefined;
    try decodeW4nlPermTile(&tile32, DEFAULT_W4NL_LUT, &ref_w4nl);
    for (0..32) |wi| {
        const w = tile32[wi];
        const m_e = w & 0x0707_0707;
        const s_e = ((w >> 1) & 0x0404_0404) | 0x0302_0100;
        const q_e = rdnaHwPermB32(
            rdnaHwPermB32(w4nl_words[3], w4nl_words[2], m_e),
            rdnaHwPermB32(w4nl_words[1], w4nl_words[0], m_e),
            s_e,
        );
        const m_o = (w >> 4) & 0x0707_0707;
        const s_o = ((w >> 5) & 0x0404_0404) | 0x0302_0100;
        const q_o = rdnaHwPermB32(
            rdnaHwPermB32(w4nl_words[3], w4nl_words[2], m_o),
            rdnaHwPermB32(w4nl_words[1], w4nl_words[0], m_o),
            s_o,
        );
        const q03 = rdnaHwPermB32(q_o, q_e, 0x0501_0400);
        const q47 = rdnaHwPermB32(q_o, q_e, 0x0703_0602);
        for (0..4) |b| {
            try std.testing.expectEqual(ref_w4nl[wi * 8 + b], @as(i8, @bitCast(@as(u8, @truncate(q03 >> @intCast(8 * b))))));
            try std.testing.expectEqual(ref_w4nl[wi * 8 + 4 + b], @as(i8, @bitCast(@as(u8, @truncate(q47 >> @intCast(8 * b))))));
        }
    }

    // 2. v7_extract_mxfp_window24 + v7_decode_mxfp_e2m1_4 vs decodeMxfpE2m1Tile (k2 & k3).
    const e2m1_words = packLut16Words(OCP_E2M1_X2_LUT);
    inline for (.{
        .{ V7_MXFP_E2M1_K2_CODE_ID, 16, 8 },
        .{ V7_MXFP_E2M1_K3_CODE_ID, 24, 12 },
    }) |cfg| {
        const cid: u8 = cfg[0];
        const nw: usize = cfg[1];
        const ks: u32 = cfg[2];
        const bc: u32 = 64 * ks;
        var tile: [24]u32 = @splat(0);
        for (0..nw) |i| tile[i] = (@as(u32, @intCast(i + 1)) *% 0x85EB_CA6B) ^ (@as(u32, cid) *% 0x27D4_EB2F);
        var ref_e2m1: [TILE_ELEMS_V7]i8 = undefined;
        try decodeMxfpE2m1Tile(cid, tile[0..nw], &ref_e2m1);
        for (0..64) |t| {
            const end_bit: u32 = @intCast((t + 1) * ks);
            var start_bit = end_bit + (bc - 24);
            if (start_bit >= bc) start_bit -= bc;
            const w0_idx: usize = start_bit >> 5;
            const w1_idx: usize = if (w0_idx + 1 == nw) 0 else w0_idx + 1;
            const sh: u5 = @intCast(start_bit & 31);
            const hi_w = tile[w0_idx];
            const lo_w = tile[w1_idx];
            const x24: u32 = if (sh == 0)
                (hi_w >> 8)
            else
                (((hi_w << sh) | (lo_w >> @intCast(32 - @as(u32, sh)))) >> 8);
            const a = (x24 & 0xFF_FFFF) *% v6.U24_K0[t & 3];
            const m_sel = (a >> 4) & 0x0707_0707;
            const lo = rdnaHwPermB32(e2m1_words[1], e2m1_words[0], m_sel);
            const hi = rdnaHwPermB32(e2m1_words[3], e2m1_words[2], m_sel);
            const s_sel = ((a >> 5) & 0x0404_0404) | 0x0302_0100;
            const q = rdnaHwPermB32(hi, lo, s_sel);
            for (0..4) |b| {
                const got: i8 = @bitCast(@as(u8, @truncate(q >> @intCast(8 * b))));
                try std.testing.expectEqual(ref_e2m1[t * 4 + b], got);
                try std.testing.expect(isValidOcpE2m1X2(got));
            }
        }
    }

    // 3. v7_decode_draft_u2_4 vs decodeDraftU2Tile.
    var tile16: [16]u32 = undefined;
    for (0..16) |i| tile16[i] = (@as(u32, @intCast(i + 1)) *% 0x9E37_79B9) ^ 0xA5A5_5A5A;
    var ref_u2: [TILE_ELEMS_V7]i8 = undefined;
    try decodeDraftU2Tile(&tile16, &ref_u2);
    for (0..16) |wi| {
        const w = tile16[wi];
        for (0..4) |q| {
            const s = w >> @intCast(q * 8);
            const packed4 = (s & 0x03) | ((s & 0x0C) << 6) | ((s & 0x30) << 12) | ((s & 0xC0) << 18);
            for (0..4) |b| {
                const got: i8 = @bitCast(@as(u8, @truncate(packed4 >> @intCast(8 * b))));
                try std.testing.expectEqual(ref_u2[wi * 16 + q * 4 + b], got);
            }
        }
    }
}

fn buildTestHi2V7MultiSliceBlob(
    allocator: std.mem.Allocator,
    num_slices: u32,
    rows: u32,
    cols: u32,
    is_soa: bool,
    with_exp: bool,
    out_idx: []const u16,
    with_cb3: bool,
    with_lut: bool,
) ![]align(64) u8 {
    const cid: u8 = V7_W4NL_PERM_CODE_ID;
    const nw: usize = 32;
    const n_rt: usize = rows / TILE_H_V7;
    const n_kt: usize = cols / TILE_W_V7;
    const total_words: usize = @as(usize, num_slices) * n_rt * n_kt * nw;
    const total_rows: usize = @as(usize, num_slices) * @as(usize, rows);
    const blk_k: u32 = if (with_exp) 32 else 0;
    const k_out: u16 = @intCast(out_idx.len);

    var flags: u32 = if (is_soa) BLOB_FLAG_SOA else 0;
    if (with_exp) flags |= BLOB_FLAG_HAS_MICRO_EXP_U4;
    if (k_out > 0) flags |= BLOB_FLAG_HAS_OUTLIER_STRIP;
    if (with_cb3) flags |= BLOB_FLAG_HAS_CB3;
    if (with_lut) flags |= BLOB_FLAG_HAS_W4NL_LUT;

    var cursor: usize = @sizeOf(Hi2V7BlobHeader);
    const codes_off = cursor;
    cursor = std.mem.alignForward(usize, cursor + total_words * @sizeOf(u32), 64);
    const rs_off = cursor;
    cursor = std.mem.alignForward(usize, cursor + total_rows * @sizeOf(f32), 64);
    const exp_off: usize = if (with_exp) cursor else 0;
    if (with_exp) cursor = std.mem.alignForward(usize, cursor + total_rows * (cols / blk_k) / 2, 64);
    const out_idx_off: usize = if (k_out > 0) cursor else 0;
    if (k_out > 0) cursor = std.mem.alignForward(usize, cursor + @as(usize, k_out) * @sizeOf(u16), 64);
    const out_w_off: usize = if (k_out > 0) cursor else 0;
    if (k_out > 0) cursor = std.mem.alignForward(usize, cursor + total_rows * @as(usize, k_out), 64);
    const out_sc_off: usize = if (k_out > 0) cursor else 0;
    if (k_out > 0) cursor = std.mem.alignForward(usize, cursor + total_rows * @sizeOf(u16), 64);
    const cb3_off: usize = if (with_cb3) cursor else 0;
    if (with_cb3) cursor = std.mem.alignForward(usize, cursor + 16, 64);
    const lut_off: usize = if (with_lut) cursor else 0;
    if (with_lut) cursor = std.mem.alignForward(usize, cursor + 16, 64);

    const buf = try allocator.alignedAlloc(u8, .fromByteUnits(64), cursor);
    @memset(buf, 0);
    const hdr = Hi2V7BlobHeader{
        .num_slices = num_slices,
        .r_slice = rows,
        .k_pad = cols,
        .n_words = nw,
        .flags = flags,
        .uniform_cid = cid,
        .tile_order = @intFromEnum(TileOrder.input_major),
        .k_out = k_out,
        .rot_in = 128,
        .rot_out = 1,
        .blk_k = blk_k,
        .col_seed = SEED_COL,
        .row_seed = SEED_ROW_V6,
        .codes_off = codes_off,
        .row_scale_off = rs_off,
        .exp_u4_off = exp_off,
        .out_idx_off = out_idx_off,
        .out_w_off = out_w_off,
        .out_scale_off = out_sc_off,
        .cb3_words_off = cb3_off,
        .w4nl_lut_off = lut_off,
        .total_words = total_words,
    };
    @memcpy(buf[0..@sizeOf(Hi2V7BlobHeader)], std.mem.asBytes(&hdr));

    const codes: [*]u32 = @ptrCast(@alignCast(buf.ptr + codes_off));
    for (0..num_slices) |s| {
        for (0..n_kt) |kt| {
            for (0..n_rt) |rt| {
                for (0..nw) |wi| {
                    const idx = if (is_soa)
                        s * n_kt * n_rt * nw + inputMajorSoaWordOffset(rt, kt, wi, n_rt, nw)
                    else
                        s * n_kt * n_rt * nw + inputMajorTileIndex(rt, kt, n_rt, n_kt) * nw + wi;
                    codes[idx] = @truncate(((s + 1) *% 0x1010_1011) ^ (kt *% 0x0103_0507) ^ (rt *% 0x090B_0D0F) ^ (wi *% 0x1113_1719));
                }
            }
        }
    }
    const rs: [*]f32 = @ptrCast(@alignCast(buf.ptr + rs_off));
    for (0..total_rows) |r| rs[r] = 0.01 * @as(f32, @floatFromInt((r % 37) + 1));

    if (with_exp) {
        const exp_ptr = buf.ptr + exp_off;
        const n_blk = cols / blk_k;
        for (0..total_rows) |r| {
            for (0..n_blk / 2) |bi| {
                const d0: u8 = @intCast((r + 2 * bi) & 3);
                const d1: u8 = @intCast((r + 2 * bi + 1) & 3);
                exp_ptr[r * (n_blk / 2) + bi] = d0 | (d1 << 4);
            }
        }
    }
    if (k_out > 0) {
        const oidx: [*]u16 = @ptrCast(@alignCast(buf.ptr + out_idx_off));
        @memcpy(oidx[0..k_out], out_idx);
        const ow: [*]i8 = @ptrCast(buf.ptr + out_w_off);
        const os: [*]u16 = @ptrCast(@alignCast(buf.ptr + out_sc_off));
        for (0..total_rows) |r| {
            os[r] = @bitCast(@as(f16, @floatCast(0.25 + 0.01 * @as(f32, @floatFromInt(r % 11)))));
            for (0..k_out) |j| {
                ow[r * k_out + j] = @intCast(@as(i32, @intCast((r * 7 + j * 13) % 91)) - 45);
            }
        }
    }
    if (with_cb3) {
        const cb3 = [4]u32{ 0x11223344, 0x55667788, 0x99AABBCC, 0xDDEEFF00 };
        @memcpy(buf[cb3_off..][0..16], std.mem.sliceAsBytes(&cb3));
    }
    if (with_lut) {
        const lut = [16]i8{ 3, 11, 22, 33, 44, 55, 70, 99, -3, -11, -22, -33, -44, -55, -70, -99 };
        @memcpy(buf[lut_off..][0..16], std.mem.sliceAsBytes(&lut));
    }
    _ = try parseBlob(buf);
    return buf;
}

fn dequantBlobSliceForTest(
    allocator: std.mem.Allocator,
    view: Hi2V7BlobView,
    slice_idx: usize,
    out_f64: []f64,
) !void {
    const rows: usize = view.hdr.r_slice;
    const cols: usize = view.hdr.k_pad;
    const n_rt: usize = rows / TILE_H_V7;
    const n_kt: usize = cols / TILE_W_V7;
    const words_per_slice: usize = n_rt * n_kt * @as(usize, view.hdr.n_words);
    try dequantSliceToF64(
        view.hdr.uniform_cid,
        view.isSoa(),
        view.codes[slice_idx * words_per_slice ..][0..words_per_slice],
        view.row_scale[slice_idx * rows ..][0..rows],
        null,
        view.microExp(slice_idx),
        view.outlierStrip(slice_idx),
        null,
        null,
        view.hdr.r_slice,
        view.hdr.k_pad,
        view.hdr.rot_in,
        null,
        null,
        view.w4nl_lut,
        true,
        allocator,
        out_f64,
    );
}

test "HI2BLOB7 TP sharding round-trip dequant parity (AoS and SoA, all shard modes)" {
    const allocator = std.testing.allocator;
    const rows: u32 = 128;
    const cols: u32 = 256;
    const out_idx_all = [_]u16{ 5, 19, 63, 120, 130, 160, 200, 250 };

    inline for (.{ false, true }) |is_soa| {
        const full_blob = try buildTestHi2V7MultiSliceBlob(
            allocator,
            4,
            rows,
            cols,
            is_soa,
            true,
            &out_idx_all,
            true,
            true,
        );
        defer allocator.free(full_blob);
        const full_view = try parseBlob(full_blob);

        var full_dq: [4][]f64 = undefined;
        for (0..4) |s| {
            full_dq[s] = try allocator.alloc(f64, @as(usize, rows) * cols);
            try dequantBlobSliceForTest(allocator, full_view, s, full_dq[s]);
        }
        defer for (full_dq) |d| allocator.free(d);

        // 1. row_shard
        const rs_blob = try sliceHi2V7BlobRowSharded(allocator, full_blob, 32, 64);
        defer allocator.free(rs_blob);
        const rs_view = try parseBlob(rs_blob);
        try std.testing.expectEqual(@as(u32, 32), rs_view.hdr.row_off);
        try std.testing.expectEqual(@as(u32, 0), rs_view.hdr.col_off);
        try std.testing.expectEqualSlices(u32, &full_view.cb3_words.?, &rs_view.cb3_words.?);
        try std.testing.expectEqualSlices(i8, &full_view.w4nl_lut.?, &rs_view.w4nl_lut.?);
        const rs_dq = try allocator.alloc(f64, 64 * cols);
        defer allocator.free(rs_dq);
        for (0..4) |s| {
            try dequantBlobSliceForTest(allocator, rs_view, s, rs_dq);
            try std.testing.expectEqualSlices(f64, full_dq[s][32 * cols ..][0 .. 64 * cols], rs_dq);
        }

        // 2. row_ranges
        const rr_blob = try sliceHi2V7BlobRowRanges(allocator, full_blob, &.{
            .{ .row_start = 0, .row_count = 16 },
            .{ .row_start = 64, .row_count = 32 },
        });
        defer allocator.free(rr_blob);
        const rr_view = try parseBlob(rr_blob);
        const rr_dq = try allocator.alloc(f64, 48 * cols);
        defer allocator.free(rr_dq);
        for (0..4) |s| {
            try dequantBlobSliceForTest(allocator, rr_view, s, rr_dq);
            try std.testing.expectEqualSlices(f64, full_dq[s][0 .. 16 * cols], rr_dq[0 .. 16 * cols]);
            try std.testing.expectEqualSlices(f64, full_dq[s][64 * cols ..][0 .. 32 * cols], rr_dq[16 * cols ..][0 .. 32 * cols]);
        }

        // 3. split_half_row_shard
        const sh_blob = try sliceHi2V7BlobSplitHalfRowSharded(allocator, full_blob, 64, 16, 32);
        defer allocator.free(sh_blob);
        const sh_view = try parseBlob(sh_blob);
        const sh_dq = try allocator.alloc(f64, 64 * cols);
        defer allocator.free(sh_dq);
        for (0..4) |s| {
            try dequantBlobSliceForTest(allocator, sh_view, s, sh_dq);
            try std.testing.expectEqualSlices(f64, full_dq[s][16 * cols ..][0 .. 32 * cols], sh_dq[0 .. 32 * cols]);
            try std.testing.expectEqualSlices(f64, full_dq[s][80 * cols ..][0 .. 32 * cols], sh_dq[32 * cols ..][0 .. 32 * cols]);
        }

        // 4. k_shard (with outlier strip filtered & remapped, plus col_off propagation)
        const k0_blob = try sliceHi2V7BlobKShard(allocator, full_blob, 0, 128);
        defer allocator.free(k0_blob);
        const k1_blob = try sliceHi2V7BlobKShard(allocator, full_blob, 128, 128);
        defer allocator.free(k1_blob);
        const k0_view = try parseBlob(k0_blob);
        const k1_view = try parseBlob(k1_blob);
        try std.testing.expectEqual(@as(u32, 0), k0_view.hdr.col_off);
        try std.testing.expectEqual(@as(u32, 128), k1_view.hdr.col_off);
        try std.testing.expectEqual(@as(u16, 4), k0_view.hdr.k_out);
        try std.testing.expectEqual(@as(u16, 4), k1_view.hdr.k_out);
        try std.testing.expectEqualSlices(u16, &.{ 5, 19, 63, 120 }, k0_view.out_idx);
        try std.testing.expectEqualSlices(u16, &.{ 2, 32, 72, 122 }, k1_view.out_idx);
        const k_dq = try allocator.alloc(f64, @as(usize, rows) * 128);
        defer allocator.free(k_dq);
        for (0..4) |s| {
            try dequantBlobSliceForTest(allocator, k0_view, s, k_dq);
            for (0..rows) |r| {
                try std.testing.expectEqualSlices(f64, full_dq[s][r * cols ..][0..128], k_dq[r * 128 ..][0..128]);
            }
            try dequantBlobSliceForTest(allocator, k1_view, s, k_dq);
            for (0..rows) |r| {
                try std.testing.expectEqualSlices(f64, full_dq[s][r * cols + 128 ..][0..128], k_dq[r * 128 ..][0..128]);
            }
        }

        // 5. expert_shard (EP=2)
        const ep0_blob = try sliceHi2V7BlobExpertShard(allocator, full_blob, 2, 0);
        defer allocator.free(ep0_blob);
        const ep1_blob = try sliceHi2V7BlobExpertShard(allocator, full_blob, 2, 1);
        defer allocator.free(ep1_blob);
        const ep0_view = try parseBlob(ep0_blob);
        const ep1_view = try parseBlob(ep1_blob);
        try std.testing.expectEqual(@as(u32, 2), ep0_view.hdr.num_slices);
        try std.testing.expectEqual(@as(u32, 2), ep1_view.hdr.num_slices);
        const ep_dq = try allocator.alloc(f64, @as(usize, rows) * cols);
        defer allocator.free(ep_dq);
        for (0..2) |d| {
            try dequantBlobSliceForTest(allocator, ep0_view, d, ep_dq);
            try std.testing.expectEqualSlices(f64, full_dq[d * 2], ep_dq);
            try dequantBlobSliceForTest(allocator, ep1_view, d, ep_dq);
            try std.testing.expectEqualSlices(f64, full_dq[d * 2 + 1], ep_dq);
        }
    }
}

test "HI2BLOB7 k_shard rejects invalid remaining outlier strip width and odd rot_in" {
    const allocator = std.testing.allocator;
    const out_idx_bad = [_]u16{ 5, 19, 130, 200 };
    const blob = try buildTestHi2V7MultiSliceBlob(allocator, 1, 32, 256, false, false, &out_idx_bad, false, false);
    defer allocator.free(blob);
    try std.testing.expectError(error.InvalidOutlierStripWidth, sliceHi2V7BlobKShard(allocator, blob, 0, 128));
    try std.testing.expectError(error.UnsupportedHi2V7Rotation, sliceHi2V7BlobKShard(allocator, blob, 64, 128));

    // Padded variant succeeds cleanly by repeating an already-kept local outlier with out_w=0.
    const out_idx_3_1 = [_]u16{ 5, 19, 63, 200 };
    const blob_p = try buildTestHi2V7MultiSliceBlob(allocator, 1, 32, 256, false, false, &out_idx_3_1, false, false);
    defer allocator.free(blob_p);
    const kp0 = try sliceHi2V7BlobKShardPadded(allocator, blob_p, 0, 128);
    defer allocator.free(kp0);
    const kp1 = try sliceHi2V7BlobKShardPadded(allocator, blob_p, 128, 128);
    defer allocator.free(kp1);
    const kp0_v = try parseBlobEx(kp0, true);
    const kp1_v = try parseBlobEx(kp1, true);
    try std.testing.expectError(error.InvalidOutlierStripIndex, parseBlob(kp0));
    try std.testing.expectEqual(@as(u16, 4), kp0_v.hdr.k_out);
    try std.testing.expectEqualSlices(u16, &.{ 5, 19, 63, 5 }, kp0_v.out_idx);
    try std.testing.expectEqual(@as(i8, 0), kp0_v.out_w[3]);
    try std.testing.expectEqual(@as(u16, 4), kp1_v.hdr.k_out);
    try std.testing.expectEqualSlices(u16, &.{ 72, 72, 72, 72 }, kp1_v.out_idx);
    for (1..4) |j| try std.testing.expectEqual(@as(i8, 0), kp1_v.out_w[j]);
}
