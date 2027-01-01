// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the hix2 project
//
// Attribution:
//   Shared FITQ v1.x / v2.0 checkpoint loader, rotation/sharding plan,
//   manifest/config validation, and FITQ 2.0 kernel-suite helpers reused
//   across Qwen4, Muse-Glimmer-1.5, and Mistral-5 (`Morrowmake/fitq` —
//   FORMAT.md CC-BY-4.0; reference decoders Apache-2.0).

const std = @import("std");
const abi = @import("abi");
const hal = @import("../hal/hal.zig");
const arena_mod = @import("../mem/arena.zig");
const expert_pager = @import("../mem/expert_pager.zig");
const model_config = @import("model_config.zig");
const fitq = @import("fitq.zig");
const fitq2 = @import("fitq2.zig");
const util = @import("util").common;

pub const TILE_HW: u32 = 16;

/// Code-ID bitmasks matching `kFitq2V4LoId` (`fq1p75..fq4p5`) and
/// `kFitq2V4HiId` (`fq5..fq6`) in `kernels/hip/quant/hix2_kir_fitq2.h`.
pub const FITQ2_V4_LO_CODE_MASK: u32 = ((@as(u32, 1) << 7) - 1) << abi.HIX2_FITQ_CODE_FQ1P75;
pub const FITQ2_V4_HI_CODE_MASK: u32 = ((@as(u32, 1) << 3) - 1) << abi.HIX2_FITQ_CODE_FQ5;

pub const QuantBlobShard = union(enum) {
    full,
    row_shard: struct { row_lo: u32, row_count: u32 },
    row_ranges: []const RowRange,
    k_shard: struct { k_lo: u32, k_slice: u32 },
    split_half_row_shard: struct { half_rows: u32, part_off: u32, part_len: u32 },
    expert_shard: struct { ep_world: u32, ep_rank: u32 },

    pub const RowRange = struct { row_start: u32, row_count: u32 };
};

pub const ModelNames = struct {
    layers: []const u8,
    experts: []const u8,
    embedding: []const u8,
    head: []const u8,
};

pub const MatrixKind = enum { exact, @"packed", plain8, signs, other };

pub const DirectU8View = struct {
    u8_bytes: []const u8,
    scale_bytes: []const u8,
    scale_is_f32: bool,
};

pub const DiskU8Loc = struct {
    shard_idx: usize,
    u8_file_off: u64,
    scale_shard_idx: usize,
    scale_file_off: u64,
    scale_is_f32: bool,
    xor_mask: u8,
};

pub const RecordMeta = struct {
    name: []const u8,
    kind: MatrixKind,
    role: []const u8,
    rank: u8,
    shape: [8]usize,
    skip_in_arena: bool = false,
    is_vision_or_table: bool = false,
    is_expert_role: bool = false,
    code_id: u32 = 0,
    w_words: usize = 0,
    unit: f32 = 1.0,
    rot_in: u32 = 1,
    rot_out: u32 = 1,
    input_major: bool = false,
    sign_in_name: ?[]const u8 = null,
    payload_bytes: u64 = 0,
    streams_or_u8: []const u8 = &.{},
    s_row_bytes: []const u8 = &.{},
    out_signs_bytes: []const u8 = &.{},
    signs_bits_bytes: []const u8 = &.{},
    exact_dtype: ?fitq.ExactDType = null,
    exact_data: []const u8 = &.{},
    direct_u8: ?DirectU8View = null,
    disk_u8: ?DiskU8Loc = null,
};

pub const CodecOptions = struct {
    plain8_code_id: u32,
    max_rot_in: u32,
    max_rot_out: u32 = 128,
    flag_base: u32 = 0,
    scale_is_f32: bool = false,
    pad_unit_in_desc: bool = false,
    tag: []const u8 = "fitq",
};

pub const v1_codec_opts: CodecOptions = .{
    .plain8_code_id = abi.HIX2_FITQ_CODE_PLAIN8,
    .max_rot_in = 4096,
    .max_rot_out = 128,
    .flag_base = 0,
    .scale_is_f32 = false,
    .pad_unit_in_desc = false,
    .tag = "fitq",
};

pub const v2_codec_opts: CodecOptions = .{
    .plain8_code_id = abi.HIX2_FITQ_CODE_V2_PLAIN8,
    .max_rot_in = 16384,
    .max_rot_out = 128,
    .flag_base = abi.HIX2_FITQ_FLAG_V2,
    .scale_is_f32 = true,
    .pad_unit_in_desc = true,
    .tag = "fitq2",
};

pub fn fitq1CodeToAbiId(code: fitq.CodeType) u32 {
    return switch (code) {
        .t2 => abi.HIX2_FITQ_CODE_T2,
        .t2p5 => abi.HIX2_FITQ_CODE_T2P5,
        .t3 => abi.HIX2_FITQ_CODE_T3,
        .t3p5 => abi.HIX2_FITQ_CODE_T3P5,
        .t4 => abi.HIX2_FITQ_CODE_T4,
        .t5 => abi.HIX2_FITQ_CODE_T5,
        .t6 => abi.HIX2_FITQ_CODE_T6,
    };
}

/// Extracts the checkpoint folder from either `<dir>` or `<dir>/fitq_manifest.json`.
pub fn fitq2DirPath(path: []const u8) []const u8 {
    if (std.mem.eql(u8, path, fitq2.manifest_filename)) return ".";
    if (std.mem.endsWith(u8, path, "/" ++ fitq2.manifest_filename)) {
        return std.fs.path.dirname(path) orelse ".";
    }
    return path;
}

/// Returns true when `path` points to a FITQ 2.0 directory or `fitq_manifest.json`.
pub fn isFitq2Path(io: std.Io, path: []const u8) bool {
    if (std.mem.endsWith(u8, path, ".fitq")) return false;
    return fitq2.isDir(io, fitq2DirPath(path)) catch false;
}

pub fn fitqBpwX16(is_v2: bool, code: u32) u32 {
    if (!is_v2) return 64;
    if (code >= abi.HIX2_FITQ_CODE_V2_BASE and code < abi.HIX2_FITQ_CODE_V2_PLAIN8) {
        const c: fitq2.Code = @fromBackingInt(@intCast(@as(u8, @intCast(code - abi.HIX2_FITQ_CODE_V2_BASE))));
        return @as(u32, c.spec().quarter_bits) * 4;
    }
    return 128;
}

pub fn skipVerifySha256Env() bool {
    if (comptime @import("builtin").os.tag == .windows) return false;
    return if (std.c.getenv("HIX2_FITQ_VERIFY_SHA256")) |v|
        std.mem.eql(u8, std.mem.sliceTo(v, 0), "0")
    else
        false;
}

/// Dynamic LDS byte count required by `fitq2_quant_a8_blk128` / `swiglu_quant_a8_blk128*`.
/// `rot_in <= 1024` uses zero-dyn-LDS Wave32 registers or static 4 KiB cross-wave FWHT.
pub inline fn quantDynLdsBytes(max_rot: u32) u32 {
    return if (max_rot > 1024) 16384 else 0;
}

pub fn findPartRef(refs: []const fitq2.PartRef, logical: []const u8) ?fitq2.PartRef {
    for (refs) |r| {
        if (std.mem.eql(u8, r.name, logical)) return r;
    }
    return null;
}

pub fn findFirstRecordName(idx: fitq2.Index, candidates: []const ?[]const u8) ![]const u8 {
    for (candidates) |cand_opt| {
        const cand = cand_opt orelse continue;
        if (idx.find(cand)) |rec| return rec.name;
    }
    return error.MissingFitqTensor;
}

pub fn findFirstFitq1RecordName(ff: *const fitq.FitqFile, candidates: []const []const u8) ![]const u8 {
    for (candidates) |cand| {
        if (ff.getRecord(cand) != null) return cand;
    }
    return error.MissingFitqTensor;
}

pub const decodeExactDataToF32Alloc = fitq.FitqFile.decodeExactDataToF32Alloc;

pub fn decodeInt8RowToF32Alloc(
    allocator: std.mem.Allocator,
    u8_bytes: []const u8,
    scale_bytes: []const u8,
    rows: usize,
    cols: usize,
) ![]f32 {
    if (u8_bytes.len != rows * cols) return error.InvalidFitqShape;
    const scale_is_f32 = if (scale_bytes.len == rows * 4)
        true
    else if (scale_bytes.len == rows * 2)
        false
    else
        return error.InvalidFitqShape;
    const out_nk = try allocator.alloc(f32, rows * cols);
    for (0..rows) |r| {
        const sc: f32 = if (scale_is_f32)
            @bitCast(std.mem.readInt(u32, scale_bytes[r * 4 ..][0..4], .little))
        else
            fitq.f16ToF32(std.mem.readInt(u16, scale_bytes[r * 2 ..][0..2], .little));
        for (0..cols) |col| {
            const q_i: i32 = @as(i32, u8_bytes[r * cols + col]) - 128;
            out_nk[r * cols + col] = @as(f32, @floatFromInt(q_i)) * sc;
        }
    }
    return out_nk;
}

pub fn headerRecordBytes(rec: *const fitq2.Record) u64 {
    return switch (rec.kind) {
        .@"packed" => blk: {
            const c2 = rec.code2 orelse return 0;
            const n: u64 = rec.shape[0];
            const k: u64 = rec.shape[1];
            const qbytes = (n / 16) * (k / 16) * @as(u64, c2.spec().W) * 4;
            const sbytes = n * 4;
            const osbytes: u64 = if (rec.rot_out > 1) ((n + 31) / 32) * 4 else 0;
            break :blk qbytes + sbytes + osbytes;
        },
        .plain8 => blk: {
            const n: u64 = rec.shape[0];
            const k: u64 = rec.shape[1];
            const osbytes: u64 = if (rec.rot_out > 1) ((n + 31) / 32) * 4 else 0;
            break :blk n * k + n * 4 + osbytes;
        },
        .int8row => blk: {
            const n: u64 = rec.shape[0];
            const k: u64 = rec.shape[1];
            const sc_bytes: u64 = if (rec.parts.scale.len > 0) @intCast(rec.parts.scale.len) else n * 2;
            break :blk n * k + sc_bytes;
        },
        .packedrow => blk: {
            const code = rec.code2 orelse return 0;
            const row_words = fitq2.packedRowWords(code.spec(), rec.shape[1]) catch return 0;
            const row_bytes = std.math.mul(u64, row_words, 4) catch return 0;
            const with_scale = std.math.add(u64, row_bytes, 2) catch return 0;
            break :blk std.math.mul(u64, rec.shape[0], with_scale) catch 0;
        },
        .exact => blk: {
            var elems: u64 = 1;
            for (rec.shapeSlice()) |d| elems *= @intCast(d);
            const bsz: u64 = if (rec.dtype) |dt| dt.byteSize() else 0;
            break :blk elems * bsz;
        },
        .signs => ((@as(u64, rec.shape[0]) + 31) / 32) * 4,
    };
}

pub fn sliceSignBits(allocator: std.mem.Allocator, src_words: []const u32, ranges: []const QuantBlobShard.RowRange) ![]u32 {
    var total_bits: usize = 0;
    for (ranges) |rg| total_bits += rg.row_count;
    const out_words = (total_bits + 31) / 32;
    const out = try allocator.alloc(u32, out_words);
    @memset(out, 0);
    var dst_bit: usize = 0;
    for (ranges) |rg| {
        if ((dst_bit & 31) == 0 and (rg.row_start & 31) == 0) {
            const w_src = rg.row_start >> 5;
            const w_dst = dst_bit >> 5;
            const full_w = rg.row_count >> 5;
            @memcpy(out[w_dst..][0..full_w], src_words[w_src..][0..full_w]);
            const tail = rg.row_count & 31;
            if (tail != 0) {
                const mask: u32 = (@as(u32, 1) << @intCast(tail)) - 1;
                out[w_dst + full_w] = src_words[w_src + full_w] & mask;
            }
            dst_bit += rg.row_count;
        } else {
            for (0..rg.row_count) |i| {
                const sb = rg.row_start + i;
                const bit = (src_words[sb >> 5] >> @intCast(sb & 31)) & 1;
                out[dst_bit >> 5] |= bit << @intCast(dst_bit & 31);
                dst_bit += 1;
            }
        }
    }
    return out;
}

pub fn sliceSignBitsBytes(allocator: std.mem.Allocator, src_bytes: []const u8, ranges: []const QuantBlobShard.RowRange) ![]u32 {
    const n_words = src_bytes.len / 4;
    const words = try allocator.alloc(u32, n_words);
    defer allocator.free(words);
    for (0..n_words) |wi| {
        words[wi] = std.mem.readInt(u32, src_bytes[wi * 4 ..][0..4], .little);
    }
    return try sliceSignBits(allocator, words, ranges);
}

pub fn quantizeRowI8WithF16Scale(row: []const f32, i8_dst: []u8) u16 {
    var amax: f32 = 0.0;
    for (row) |v| amax = @max(amax, @abs(v));
    const sc: f32 = if (amax > 0.0) amax / 127.0 else 0.0;
    const inv: f32 = if (amax > 0.0) 127.0 / amax else 0.0;
    for (row, 0..) |v, col| {
        const qi: i32 = @intFromFloat(@round(v * inv));
        const cl: i8 = @intCast(std.math.clamp(qi, -127, 127));
        i8_dst[col] = @bitCast(cl);
    }
    return @bitCast(@as(f16, @floatCast(sc)));
}

pub fn fillU8AndF16ScaleFromDirect(
    view: DirectU8View,
    rows: usize,
    cols: usize,
    i8_dst: []u8,
    sc_u16_dst: []u16,
) void {
    for (view.u8_bytes[0 .. rows * cols], 0..) |b, idx| i8_dst[idx] = b ^ 0x80;
    if (view.scale_is_f32) {
        for (0..rows) |r| {
            const sr: f32 = @bitCast(std.mem.readInt(u32, view.scale_bytes[r * 4 ..][0..4], .little));
            sc_u16_dst[r] = @bitCast(@as(f16, @floatCast(sr)));
        }
    } else {
        @memcpy(std.mem.sliceAsBytes(sc_u16_dst), view.scale_bytes[0 .. rows * 2]);
    }
}

pub const ResolvedMatrixPlan = struct {
    n_full: u32,
    k_full: u32,
    row_ranges_buf: [8]QuantBlobShard.RowRange,
    row_ranges_len: usize,
    r_out: u32,
    k_lo: u32,
    k_out: u32,
    needs_reencode_plain8: bool,
    plain8_code_id: u32,
    scale_is_f32: bool,
    input_major: bool,
    code_id: u32,
    w_words: usize,
    unit: f32,
    unit_bits: u32,
    rot_in: u32,
    rot_out: u32,
    flags: u32,
    sign_in_name: ?[]const u8,
    s_row_bytes: []const u8,
    out_signs_bytes: []const u8,
    qdata_src_bytes: []const u8,

    pub fn rowRanges(self: *const ResolvedMatrixPlan) []const QuantBlobShard.RowRange {
        return self.row_ranges_buf[0..self.row_ranges_len];
    }

    pub fn qdataLen(self: *const ResolvedMatrixPlan) usize {
        if (self.code_id == self.plain8_code_id) {
            return @as(usize, self.r_out) * self.k_out;
        }
        return (@as(usize, self.r_out) / 16) * (@as(usize, self.k_out) / 16) * self.w_words * 4;
    }

    pub fn effScaleLen(self: *const ResolvedMatrixPlan) usize {
        return @as(usize, self.r_out) * 4;
    }

    pub fn signInLen(self: *const ResolvedMatrixPlan) usize {
        return if (self.rot_in > 1) ((@as(usize, self.k_out) + 31) / 32) * 4 else 0;
    }

    pub fn outSignsLen(self: *const ResolvedMatrixPlan) usize {
        return if (self.rot_out > 1) ((@as(usize, self.r_out) + 31) / 32) * 4 else 0;
    }

    pub fn toPagerLayout(
        self: *const ResolvedMatrixPlan,
        fixed_sign_in_va: u64,
        fixed_out_signs_va: u64,
        omit_slab_sign_in: bool,
    ) expert_pager.FitqSliceLayout {
        return .{
            .r_total = self.r_out,
            .k_cols = self.k_out,
            .code = self.code_id,
            .rot_in = self.rot_in,
            .rot_out = self.rot_out,
            .flags = self.flags,
            .unit_bits = self.unit_bits,
            .fixed_sign_in_va = fixed_sign_in_va,
            .fixed_out_signs_va = fixed_out_signs_va,
            .qdata_len = self.qdataLen(),
            .eff_scale_len = self.effScaleLen(),
            .sign_in_len = if (omit_slab_sign_in) 0 else self.signInLen(),
            .out_signs_len = if (fixed_out_signs_va != 0) 0 else self.outSignsLen(),
        };
    }

    pub fn resolve(meta: RecordMeta, shard: QuantBlobShard, opts: CodecOptions) !ResolvedMatrixPlan {
        if (meta.rank != 2) return error.InvalidFitqShape;
        const n_full: u32 = @intCast(meta.shape[0]);
        const k_full: u32 = @intCast(meta.shape[1]);

        var row_ranges_buf: [8]QuantBlobShard.RowRange = undefined;
        var row_ranges_len: usize = 0;
        var r_out: u32 = n_full;
        var k_lo: u32 = 0;
        var k_out: u32 = k_full;

        switch (shard) {
            .full, .expert_shard => {
                row_ranges_buf[0] = .{ .row_start = 0, .row_count = n_full };
                row_ranges_len = 1;
            },
            .row_shard => |rs| {
                if ((rs.row_lo % TILE_HW) != 0 or (rs.row_count % TILE_HW) != 0 or rs.row_lo + rs.row_count > n_full) {
                    return error.InvalidRowSlice;
                }
                row_ranges_buf[0] = .{ .row_start = rs.row_lo, .row_count = rs.row_count };
                row_ranges_len = 1;
                r_out = rs.row_count;
            },
            .row_ranges => |rrs| {
                if (rrs.len == 0 or rrs.len > 8) return error.InvalidRowSlice;
                var sum_r: u32 = 0;
                for (rrs, 0..) |rg, idx| {
                    if ((rg.row_start % TILE_HW) != 0 or (rg.row_count % TILE_HW) != 0 or rg.row_start + rg.row_count > n_full) {
                        return error.InvalidRowSlice;
                    }
                    row_ranges_buf[idx] = rg;
                    sum_r += rg.row_count;
                }
                row_ranges_len = rrs.len;
                r_out = sum_r;
            },
            .split_half_row_shard => |shrs| {
                if ((shrs.half_rows * 2 != n_full) or (shrs.part_off % TILE_HW) != 0 or (shrs.part_len % TILE_HW) != 0 or shrs.part_off + shrs.part_len > shrs.half_rows) {
                    return error.InvalidRowSlice;
                }
                if (shrs.part_off == 0 and shrs.part_len == shrs.half_rows) {
                    row_ranges_buf[0] = .{ .row_start = 0, .row_count = n_full };
                    row_ranges_len = 1;
                } else {
                    row_ranges_buf[0] = .{ .row_start = shrs.part_off, .row_count = shrs.part_len };
                    row_ranges_buf[1] = .{ .row_start = shrs.half_rows + shrs.part_off, .row_count = shrs.part_len };
                    row_ranges_len = 2;
                }
                r_out = shrs.part_len * 2;
            },
            .k_shard => |ks| {
                if ((ks.k_lo % TILE_HW) != 0 or (ks.k_slice % TILE_HW) != 0 or ks.k_lo + ks.k_slice > k_full) {
                    return error.InvalidKSlice;
                }
                row_ranges_buf[0] = .{ .row_start = 0, .row_count = n_full };
                row_ranges_len = 1;
                k_lo = ks.k_lo;
                k_out = ks.k_slice;
            },
        }

        if ((r_out % TILE_HW) != 0 or (k_out % TILE_HW) != 0) return error.InvalidFitqShape;

        const row_ranges = row_ranges_buf[0..row_ranges_len];
        var code_id: u32 = opts.plain8_code_id;
        var w_words: usize = 0;
        var unit: f32 = 1.0;
        var unit_bits: u32 = 0;
        var rot_in: u32 = 1;
        var rot_out: u32 = 1;
        var input_major: bool = false;
        var sign_in_name: ?[]const u8 = null;
        var needs_reencode = false;

        switch (meta.kind) {
            .exact => needs_reencode = true,
            .@"packed" => {
                code_id = meta.code_id;
                w_words = meta.w_words;
                unit = meta.unit;
                unit_bits = if (opts.pad_unit_in_desc) @bitCast(unit) else 0;
                rot_in = meta.rot_in;
                rot_out = meta.rot_out;
                input_major = meta.input_major;
                sign_in_name = meta.sign_in_name;
            },
            .plain8 => {
                code_id = opts.plain8_code_id;
                rot_in = meta.rot_in;
                rot_out = meta.rot_out;
                sign_in_name = meta.sign_in_name;
            },
            else => return error.UnsupportedFitqMatrixKind,
        }

        if (!needs_reencode) {
            const out_rot_straddle = rot_out > 1 and blk_or: {
                for (row_ranges) |rg| {
                    if ((rg.row_start % rot_out) != 0 or (rg.row_count % rot_out) != 0) break :blk_or true;
                }
                break :blk_or false;
            };
            const in_rot_straddle = rot_in > 1 and ((k_lo % rot_in) != 0 or (k_out % rot_in) != 0);
            if (rot_in > opts.max_rot_in or rot_out > opts.max_rot_out or in_rot_straddle or out_rot_straddle) {
                needs_reencode = true;
                code_id = opts.plain8_code_id;
                w_words = 0;
                unit = 1.0;
                unit_bits = 0;
                rot_in = 1;
                rot_out = 1;
                input_major = false;
                sign_in_name = null;
            }
        }

        var flags: u32 = opts.flag_base;
        if (input_major and code_id != opts.plain8_code_id) flags |= abi.HIX2_FITQ_FLAG_INPUT_MAJOR;
        if (rot_out > 1) flags |= abi.HIX2_FITQ_FLAG_OUT_ROT;

        return .{
            .n_full = n_full,
            .k_full = k_full,
            .row_ranges_buf = row_ranges_buf,
            .row_ranges_len = row_ranges_len,
            .r_out = r_out,
            .k_lo = k_lo,
            .k_out = k_out,
            .needs_reencode_plain8 = needs_reencode,
            .plain8_code_id = opts.plain8_code_id,
            .scale_is_f32 = opts.scale_is_f32,
            .input_major = input_major,
            .code_id = code_id,
            .w_words = w_words,
            .unit = unit,
            .unit_bits = unit_bits,
            .rot_in = rot_in,
            .rot_out = rot_out,
            .flags = flags,
            .sign_in_name = sign_in_name,
            .s_row_bytes = meta.s_row_bytes,
            .out_signs_bytes = if (needs_reencode) &.{} else meta.out_signs_bytes,
            .qdata_src_bytes = meta.streams_or_u8,
        };
    }

    pub fn encodeF32SliceToPlain8Buffers(
        self: *const ResolvedMatrixPlan,
        full_f32: []const f32,
        q_u8_dst: []u8,
        eff_sc_dst: []u8,
    ) void {
        var row_dst: usize = 0;
        for (self.rowRanges()) |rg| {
            for (0..rg.row_count) |ri| {
                const r_src = rg.row_start + ri;
                const src_row = full_f32[@as(usize, r_src) * self.k_full + self.k_lo ..][0..self.k_out];
                var amax: f32 = 0.0;
                for (src_row) |v| amax = @max(amax, @abs(v));
                const sc: f32 = if (amax > 0.0) amax / 127.0 else 0.0;
                const inv: f32 = if (amax > 0.0) 127.0 / amax else 0.0;
                std.mem.writeInt(u32, eff_sc_dst[row_dst * 4 ..][0..4], @bitCast(sc), .little);
                const dst_row = q_u8_dst[row_dst * self.k_out ..][0..self.k_out];
                for (src_row, 0..) |v, col| {
                    const q_i = @as(i32, @intFromFloat(@round(v * inv)));
                    const clamped: i8 = @intCast(std.math.clamp(q_i, -127, 127));
                    dst_row[col] = @as(u8, @bitCast(clamped)) ^ 0x80;
                }
                row_dst += 1;
            }
        }
    }

    pub fn fillEffScaleBytes(self: *const ResolvedMatrixPlan, eff_sc_dst: []u8) !void {
        if (self.scale_is_f32) {
            if (self.s_row_bytes.len < @as(usize, self.n_full) * 4 or eff_sc_dst.len != self.effScaleLen()) {
                return error.InvalidFitqShape;
            }
            var off_dst: usize = 0;
            for (self.rowRanges()) |rg| {
                const byte_len = @as(usize, rg.row_count) * 4;
                @memcpy(eff_sc_dst[off_dst..][0..byte_len], self.s_row_bytes[@as(usize, rg.row_start) * 4 ..][0..byte_len]);
                off_dst += byte_len;
            }
            return;
        }
        if (self.s_row_bytes.len < @as(usize, self.n_full) * 2 or eff_sc_dst.len != self.effScaleLen()) {
            return error.InvalidFitqShape;
        }
        var rd: usize = 0;
        for (self.rowRanges()) |rg| {
            for (0..rg.row_count) |ri| {
                const raw_h = std.mem.readInt(u16, self.s_row_bytes[@as(usize, rg.row_start + ri) * 2 ..][0..2], .little);
                const sc: f32 = self.unit * fitq.f16ToF32(raw_h);
                std.mem.writeInt(u32, eff_sc_dst[rd * 4 ..][0..4], @bitCast(sc), .little);
                rd += 1;
            }
        }
    }

    pub fn copyOutSignsBytes(self: *const ResolvedMatrixPlan, allocator: std.mem.Allocator, out_signs_dst: []u8) !void {
        if (self.rot_out <= 1 or out_signs_dst.len == 0) return;
        const sliced = try sliceSignBitsBytes(allocator, self.out_signs_bytes, self.rowRanges());
        defer allocator.free(sliced);
        const bytes = std.mem.sliceAsBytes(sliced);
        if (bytes.len != out_signs_dst.len) return error.InvalidFitqSigns;
        @memcpy(out_signs_dst, bytes);
    }

    pub fn copyQdataBytes(self: *const ResolvedMatrixPlan, qdata_dst: []u8) !void {
        const src = self.qdata_src_bytes;
        const row_ranges = self.rowRanges();
        if (self.code_id == self.plain8_code_id) {
            if (self.k_lo == 0 and self.k_out == self.k_full and row_ranges.len == 1 and row_ranges[0].row_start == 0 and row_ranges[0].row_count == self.n_full) {
                if (src.len != qdata_dst.len) return error.InvalidFitqShape;
                @memcpy(qdata_dst, src);
                return;
            }
            var row_dst: usize = 0;
            for (row_ranges) |rg| {
                for (0..rg.row_count) |ri| {
                    const r_src = rg.row_start + ri;
                    @memcpy(qdata_dst[row_dst * self.k_out ..][0..self.k_out], src[@as(usize, r_src) * self.k_full + self.k_lo ..][0..self.k_out]);
                    row_dst += 1;
                }
            }
            return;
        }

        const tile_bytes = self.w_words * 4;
        const k_tiles_full: usize = self.k_full / 16;
        const k_tiles_out: usize = self.k_out / 16;
        const kt_lo: usize = self.k_lo / 16;
        const n_rt_full: usize = self.n_full / 16;
        const n_rt_out: usize = self.r_out / 16;

        if (self.k_lo == 0 and self.k_out == self.k_full and row_ranges.len == 1 and row_ranges[0].row_start == 0 and row_ranges[0].row_count == self.n_full) {
            if (src.len != qdata_dst.len) return error.InvalidFitqShape;
            @memcpy(qdata_dst, src);
            return;
        }

        if (self.input_major) {
            if (row_ranges.len == 1 and row_ranges[0].row_start == 0 and row_ranges[0].row_count == self.n_full) {
                const k_slab_bytes = n_rt_full * tile_bytes;
                @memcpy(qdata_dst, src[kt_lo * k_slab_bytes ..][0 .. k_tiles_out * k_slab_bytes]);
                return;
            }
            for (0..k_tiles_out) |kt_idx| {
                const kt_src = kt_lo + kt_idx;
                var rt_dst: usize = 0;
                for (row_ranges) |rg| {
                    const rt0 = rg.row_start / 16;
                    const rt_cnt = rg.row_count / 16;
                    const src_off = (kt_src * n_rt_full + rt0) * tile_bytes;
                    const dst_off = (kt_idx * n_rt_out + rt_dst) * tile_bytes;
                    @memcpy(qdata_dst[dst_off..][0 .. rt_cnt * tile_bytes], src[src_off..][0 .. rt_cnt * tile_bytes]);
                    rt_dst += rt_cnt;
                }
            }
            return;
        }

        var rt_dst: usize = 0;
        for (row_ranges) |rg| {
            const rt0 = rg.row_start / 16;
            const rt_cnt = rg.row_count / 16;
            if (self.k_lo == 0 and self.k_out == self.k_full) {
                const row_tile_bytes = k_tiles_full * tile_bytes;
                @memcpy(qdata_dst[rt_dst * row_tile_bytes ..][0 .. rt_cnt * row_tile_bytes], src[rt0 * row_tile_bytes ..][0 .. rt_cnt * row_tile_bytes]);
                rt_dst += rt_cnt;
            } else {
                const copy_bytes = k_tiles_out * tile_bytes;
                for (0..rt_cnt) |tri| {
                    const src_off = ((rt0 + tri) * k_tiles_full + kt_lo) * tile_bytes;
                    const dst_off = rt_dst * k_tiles_out * tile_bytes;
                    @memcpy(qdata_dst[dst_off..][0..copy_bytes], src[src_off..][0..copy_bytes]);
                    rt_dst += 1;
                }
            }
        }
    }
};

pub const Fitq1Source = struct {
    ff: *const fitq.FitqFile,

    pub fn names(self: *const Fitq1Source) !ModelNames {
        return .{
            .layers = self.ff.names.layers,
            .experts = self.ff.names.experts,
            .embedding = self.ff.names.embedding,
            .head = self.ff.names.head,
        };
    }

    pub fn recordCount(self: *const Fitq1Source) usize {
        return self.ff.records.len;
    }

    pub fn recordMetaAt(self: *const Fitq1Source, idx: usize) RecordMeta {
        return self.metaFromRecord(&self.ff.records[idx]);
    }

    pub fn hasRecord(self: *const Fitq1Source, name: []const u8) bool {
        return self.ff.getRecord(name) != null;
    }

    pub fn lookupMeta(self: *const Fitq1Source, name: []const u8) !RecordMeta {
        const rec = try self.ff.requireRecord(name);
        return self.metaFromRecord(rec);
    }

    pub fn openPleShardFd(self: *const Fitq1Source, allocator: std.mem.Allocator, shard_idx: usize) !util.Fd {
        if (shard_idx != 0) return error.InvalidShardIndex;
        const path_z = try allocator.allocSentinel(u8, self.ff.path.len, 0);
        defer allocator.free(path_z);
        @memcpy(path_z, self.ff.path);
        return try util.openFd(path_z.ptr, .read, 0);
    }

    pub fn pleCacheDir(self: *const Fitq1Source) []const u8 {
        return std.fs.path.dirname(self.ff.path) orelse "/tmp";
    }

    pub fn decodeToF32AllocFast(self: *const Fitq1Source, allocator: std.mem.Allocator, name: []const u8) ![]f32 {
        return self.decodeToF32Alloc(allocator, name);
    }

    pub fn decodeToF32Alloc(self: *const Fitq1Source, allocator: std.mem.Allocator, name: []const u8) ![]f32 {
        const rec = try self.ff.requireRecord(name);
        return switch (rec.payload) {
            .exact => try self.ff.decodeExactToF32(allocator, name),
            .@"packed", .plain8 => try self.ff.decodeMatrixToF32(allocator, name),
            .int8row, .packedrow => blk: {
                if (rec.shape.len != 2) return error.InvalidFitqShape;
                break :blk try self.ff.decodeTableRowsToF32(allocator, name, 0, @intCast(rec.shape[0]));
            },
            else => error.UnsupportedFitqTensorKind,
        };
    }

    pub fn decodeExactI64Alloc(self: *const Fitq1Source, allocator: std.mem.Allocator, name: []const u8) ![]i64 {
        const rec = try self.ff.requireRecord(name);
        if (rec.payload != .exact) return error.UnexpectedFitqKind;
        const ex = rec.payload.exact;
        if (ex.dtype != .I64) return error.UnexpectedFitqDtype;
        const bytes = self.ff.partBytes(ex.data);
        const n = bytes.len / 8;
        const out = try allocator.alloc(i64, n);
        for (0..n) |i| {
            out[i] = std.mem.readInt(i64, bytes[i * 8 ..][0..8], .little);
        }
        return out;
    }

    fn metaFromRecord(self: *const Fitq1Source, rec: *const fitq.TensorRecord) RecordMeta {
        var shape: [8]usize = @splat(0);
        const rank: u8 = @intCast(@min(rec.shape.len, 8));
        for (0..rank) |i| shape[i] = @intCast(rec.shape[i]);

        var payload_bytes: u64 = 0;
        for (rec.parts) |p| payload_bytes += p.span.nbytes;

        var m: RecordMeta = .{
            .name = rec.name,
            .kind = switch (rec.payload) {
                .exact => .exact,
                .@"packed" => .@"packed",
                .plain8 => .plain8,
                .signs => .signs,
                else => .other,
            },
            .role = rec.role_str,
            .rank = rank,
            .shape = shape,
            .skip_in_arena = rec.is_unknown or self.ff.isMtpRecord(rec),
            .is_vision_or_table = rec.role == .vision or rec.role == .table,
            .is_expert_role = rec.role == .experts,
            .payload_bytes = payload_bytes,
        };
        switch (rec.payload) {
            .@"packed" => |pk| {
                m.code_id = fitq1CodeToAbiId(pk.code);
                m.w_words = pk.code.spec().w;
                m.unit = pk.unit;
                m.rot_in = pk.rot_in;
                m.rot_out = pk.rot_out;
                m.sign_in_name = pk.sign_in;
                m.streams_or_u8 = self.ff.partBytes(pk.streams);
                m.s_row_bytes = self.ff.partBytes(pk.s_row);
                m.out_signs_bytes = if (pk.out_signs) |os| self.ff.partBytes(os) else &.{};
            },
            .plain8 => |p8| {
                m.code_id = abi.HIX2_FITQ_CODE_PLAIN8;
                m.rot_in = p8.rot_in;
                m.rot_out = p8.rot_out;
                m.sign_in_name = p8.sign_in;
                m.streams_or_u8 = self.ff.partBytes(p8.u8_part);
                m.s_row_bytes = self.ff.partBytes(p8.s_row);
                m.out_signs_bytes = if (p8.out_signs) |os| self.ff.partBytes(os) else &.{};
                if (p8.rot_in == 1 and p8.rot_out == 1) {
                    m.direct_u8 = .{
                        .u8_bytes = m.streams_or_u8,
                        .scale_bytes = m.s_row_bytes,
                        .scale_is_f32 = false,
                    };
                    m.disk_u8 = .{
                        .shard_idx = 0,
                        .u8_file_off = self.ff.payload0 + p8.u8_part.offset,
                        .scale_shard_idx = 0,
                        .scale_file_off = self.ff.payload0 + p8.s_row.offset,
                        .scale_is_f32 = false,
                        .xor_mask = 0x80,
                    };
                }
            },
            .int8row => |ir| {
                m.direct_u8 = .{
                    .u8_bytes = self.ff.partBytes(ir.u8_part),
                    .scale_bytes = self.ff.partBytes(ir.scale),
                    .scale_is_f32 = false,
                };
                m.disk_u8 = .{
                    .shard_idx = 0,
                    .u8_file_off = self.ff.payload0 + ir.u8_part.offset,
                    .scale_shard_idx = 0,
                    .scale_file_off = self.ff.payload0 + ir.scale.offset,
                    .scale_is_f32 = false,
                    .xor_mask = 0x80,
                };
            },
            .exact => |ex| {
                m.exact_dtype = ex.dtype;
                m.exact_data = self.ff.partBytes(ex.data);
            },
            .signs => |sg| {
                m.signs_bits_bytes = self.ff.partBytes(sg.bits);
            },
            else => {},
        }
        return m;
    }
};

pub const Fitq2Source = struct {
    head: *const fitq2.Head,
    c_opt: ?*const fitq2.Container = null,
    dir_path: []const u8 = "",

    pub fn openPleShardFd(self: *const Fitq2Source, allocator: std.mem.Allocator, shard_idx: usize) !util.Fd {
        if (shard_idx >= self.head.shards.len) return error.InvalidShardIndex;
        const sp = try std.fs.path.join(allocator, &.{ self.dir_path, self.head.shards[shard_idx].file });
        defer allocator.free(sp);
        const sp_z = try allocator.allocSentinel(u8, sp.len, 0);
        defer allocator.free(sp_z);
        @memcpy(sp_z, sp);
        return try util.openFd(sp_z.ptr, .read, 0);
    }

    pub fn pleCacheDir(self: *const Fitq2Source) []const u8 {
        return if (self.dir_path.len > 0) self.dir_path else "/tmp";
    }

    pub fn optionalNames(self: *const Fitq2Source) struct {
        layers: ?[]const u8,
        experts: ?[]const u8,
        embedding: ?[]const u8,
        head: ?[]const u8,
    } {
        const nm = self.head.meta.get("names") orelse return .{ .layers = null, .experts = null, .embedding = null, .head = null };
        return .{
            .layers = if (nm.get("layers")) |v| v.string() else null,
            .experts = if (nm.get("experts")) |v| v.string() else null,
            .embedding = if (nm.get("embedding")) |v| v.string() else null,
            .head = if (nm.get("head")) |v| v.string() else null,
        };
    }

    pub fn names(self: *const Fitq2Source) !ModelNames {
        const nm = self.head.meta.get("names") orelse return error.BadNames;
        return .{
            .layers = (nm.get("layers") orelse return error.BadNames).string() orelse return error.BadNames,
            .experts = (nm.get("experts") orelse return error.BadNames).string() orelse return error.BadNames,
            .embedding = (nm.get("embedding") orelse return error.BadNames).string() orelse return error.BadNames,
            .head = (nm.get("head") orelse return error.BadNames).string() orelse return error.BadNames,
        };
    }

    pub fn recordCount(self: *const Fitq2Source) usize {
        return self.head.records.len;
    }

    pub fn recordMetaAt(self: *const Fitq2Source, idx: usize) RecordMeta {
        return self.metaFromRecord(&self.head.records[idx]);
    }

    pub fn hasRecord(self: *const Fitq2Source, name: []const u8) bool {
        return self.head.index().find(name) != null;
    }

    pub fn lookupMeta(self: *const Fitq2Source, name: []const u8) !RecordMeta {
        const rec = try self.head.index().lookup(name, null);
        return self.metaFromRecord(rec);
    }

    pub fn decodeToF32Alloc(self: *const Fitq2Source, allocator: std.mem.Allocator, name: []const u8) ![]f32 {
        const c = self.c_opt orelse return error.InvalidFitqShape;
        const rec = try c.index().lookup(name, null);
        if (rec.kind == .exact) {
            var elems: usize = 1;
            for (rec.shapeSlice()) |d| elems *= d;
            return try decodeExactDataToF32Alloc(allocator, rec.dtype orelse return error.BadDType, rec.parts.data, elems);
        }
        if (rec.kind == .int8row) {
            if (rec.rank != 2) return error.InvalidFitqShape;
            return try decodeInt8RowToF32Alloc(allocator, rec.parts.u8, rec.parts.scale, rec.shape[0], rec.shape[1]);
        }
        if (rec.kind != .@"packed" and rec.kind != .plain8) return error.UnsupportedFitqMatrixKind;
        if (rec.rank != 2) return error.InvalidFitqShape;
        const n = rec.shape[0];
        const k = rec.shape[1];
        const sign_in_bits: []const u8 = if (rec.rot_in > 1) blk: {
            const sname = rec.sign_in orelse return error.MissingFitqSignIn;
            const srec = try c.index().lookup(sname, null);
            if (srec.kind != .signs) return error.InvalidFitqSignIn;
            break :blk srec.parts.bits;
        } else &.{};
        const out_nk = try allocator.alloc(f32, n * k);
        errdefer allocator.free(out_nk);
        const scratch_f64 = try allocator.alloc(f64, n * k);
        defer allocator.free(scratch_f64);
        const streams_or_u8 = if (rec.kind == .@"packed") rec.parts.streams else rec.parts.u8;
        fitq2.decodeMatrixOriginal(
            if (rec.kind == .@"packed") rec.code2 else null,
            streams_or_u8,
            rec.parts.s_row,
            sign_in_bits,
            rec.parts.out_signs,
            n,
            k,
            rec.rot_in,
            rec.rot_out,
            rec.unit32(),
            out_nk,
            scratch_f64,
        );
        return out_nk;
    }

    pub fn decodeToF32AllocFast(self: *const Fitq2Source, allocator: std.mem.Allocator, name: []const u8) ![]f32 {
        const c = self.c_opt orelse return error.InvalidFitqShape;
        const rec = try c.index().lookup(name, null);
        if (rec.kind != .@"packed" and rec.kind != .plain8) {
            return self.decodeToF32Alloc(allocator, name);
        }
        if (rec.rank != 2) return error.InvalidFitqShape;
        const n = rec.shape[0];
        const k = rec.shape[1];
        const sign_in_bits: []const u8 = if (rec.rot_in > 1) blk: {
            const sname = rec.sign_in orelse return error.MissingFitqSignIn;
            const srec = try c.index().lookup(sname, null);
            if (srec.kind != .signs) return error.InvalidFitqSignIn;
            break :blk srec.parts.bits;
        } else &.{};
        const out_nk = try allocator.alloc(f32, n * k);
        errdefer allocator.free(out_nk);
        const streams_or_u8 = if (rec.kind == .@"packed") rec.parts.streams else rec.parts.u8;
        fitq2.decodeMatrixOriginalFastF32(
            if (rec.kind == .@"packed") rec.code2 else null,
            streams_or_u8,
            rec.parts.s_row,
            sign_in_bits,
            rec.parts.out_signs,
            n,
            k,
            rec.rot_in,
            rec.rot_out,
            rec.unit32(),
            out_nk,
        );
        return out_nk;
    }

    /// Streams row-independent (`rot_out <= 1`) original-basis FP32 rows for `lm_head_q4`
    /// shadow construction without allocating the full `[vocab, H]` matrix.
    /// Returns `false` when the record layout does not support streaming row decode.
    pub fn decodeLmHeadRowsF32(
        self: *const Fitq2Source,
        name: []const u8,
        row_start: usize,
        row_count: usize,
        out_rk: []f32,
    ) !bool {
        const c = self.c_opt orelse return false;
        const rec = c.index().lookup(name, null) catch return false;
        if (rec.rank != 2 or (rec.kind != .@"packed" and rec.kind != .plain8)) return false;
        if (rec.rot_out > 1) return false;
        const n = rec.shape[0];
        const k = rec.shape[1];
        if (row_start + row_count > n or out_rk.len < row_count * k) return false;
        if (rec.kind == .@"packed" and ((n % 16) != 0 or (k % 16) != 0 or (row_start % 16) != 0 or (row_count % 16) != 0)) {
            return false;
        }
        const sign_in_bits: []const u8 = if (rec.rot_in > 1) blk: {
            const sname = rec.sign_in orelse return false;
            const srec = c.index().lookup(sname, null) catch return false;
            if (srec.kind != .signs) return false;
            break :blk srec.parts.bits;
        } else &.{};
        const streams_or_u8 = if (rec.kind == .@"packed") rec.parts.streams else rec.parts.u8;
        fitq2.decodeMatrixRowsOriginalF32(
            if (rec.kind == .@"packed") rec.code2 else null,
            streams_or_u8,
            rec.parts.s_row,
            sign_in_bits,
            n,
            k,
            rec.rot_in,
            rec.unit32(),
            row_start,
            row_count,
            out_rk,
        );
        return true;
    }

    pub fn decodeExactI64Alloc(self: *const Fitq2Source, allocator: std.mem.Allocator, name: []const u8) ![]i64 {
        const c = self.c_opt orelse return error.InvalidFitqShape;
        const rec = try c.index().lookup(name, null);
        if (rec.kind != .exact) return error.UnexpectedFitqKind;
        if ((rec.dtype orelse return error.BadDType) != .I64) return error.UnexpectedFitqDtype;
        const bytes = rec.parts.data;
        const n = bytes.len / 8;
        const out = try allocator.alloc(i64, n);
        for (0..n) |i| {
            out[i] = std.mem.readInt(i64, bytes[i * 8 ..][0..8], .little);
        }
        return out;
    }

    pub fn metaFromRecord(self: *const Fitq2Source, rec: *const fitq2.Record) RecordMeta {
        const is_vision_or_table = std.mem.eql(u8, rec.role, "vision") or std.mem.eql(u8, rec.role, "table");
        const is_mtp = std.mem.eql(u8, rec.role, "mtp") or std.mem.eql(u8, rec.role, "drafter");
        var m: RecordMeta = .{
            .name = rec.name,
            .kind = switch (rec.kind) {
                .exact => .exact,
                .@"packed" => .@"packed",
                .plain8 => .plain8,
                .signs => .signs,
                else => .other,
            },
            .role = rec.role,
            .rank = rec.rank,
            .shape = rec.shape,
            .skip_in_arena = is_mtp,
            .is_vision_or_table = is_vision_or_table,
            .is_expert_role = std.mem.eql(u8, rec.role, "experts"),
            .payload_bytes = headerRecordBytes(rec),
        };
        switch (rec.kind) {
            .@"packed" => {
                m.code_id = fitq2.abiCodeFor(rec.code2);
                m.w_words = if (rec.code2) |c2| c2.spec().W else 0;
                m.unit = rec.unit32();
                m.rot_in = @intCast(rec.rot_in);
                m.rot_out = @intCast(rec.rot_out);
                m.input_major = rec.input_major;
                m.sign_in_name = rec.sign_in;
                if (self.c_opt != null) {
                    m.streams_or_u8 = rec.parts.streams;
                    m.s_row_bytes = rec.parts.s_row;
                    m.out_signs_bytes = rec.parts.out_signs;
                }
            },
            .plain8 => {
                m.code_id = abi.HIX2_FITQ_CODE_V2_PLAIN8;
                m.rot_in = @intCast(rec.rot_in);
                m.rot_out = @intCast(rec.rot_out);
                m.input_major = rec.input_major;
                m.sign_in_name = rec.sign_in;
                if (self.c_opt) |c| {
                    m.streams_or_u8 = rec.parts.u8;
                    m.s_row_bytes = rec.parts.s_row;
                    m.out_signs_bytes = rec.parts.out_signs;
                    if (rec.rot_in == 1 and rec.rot_out == 1) {
                        m.direct_u8 = .{
                            .u8_bytes = rec.parts.u8,
                            .scale_bytes = rec.parts.s_row,
                            .scale_is_f32 = true,
                        };
                        if (findPartRef(rec.refs, "u8")) |ru8| {
                            if (findPartRef(rec.refs, "s_row")) |rsc| {
                                m.disk_u8 = .{
                                    .shard_idx = ru8.shard_idx,
                                    .u8_file_off = c.shards[ru8.shard_idx].header.data_offset + ru8.offset,
                                    .scale_shard_idx = rsc.shard_idx,
                                    .scale_file_off = c.shards[rsc.shard_idx].header.data_offset + rsc.offset,
                                    .scale_is_f32 = true,
                                    .xor_mask = 0x80,
                                };
                            }
                        }
                    }
                }
            },
            .int8row => {
                if (self.c_opt) |c| {
                    const scale_is_f32 = (rec.parts.scale.len == rec.shape[0] * 4);
                    m.direct_u8 = .{
                        .u8_bytes = rec.parts.u8,
                        .scale_bytes = rec.parts.scale,
                        .scale_is_f32 = scale_is_f32,
                    };
                    if (findPartRef(rec.refs, "u8")) |ru8| {
                        if (findPartRef(rec.refs, "scale")) |rsc| {
                            m.disk_u8 = .{
                                .shard_idx = ru8.shard_idx,
                                .u8_file_off = c.shards[ru8.shard_idx].header.data_offset + ru8.offset,
                                .scale_shard_idx = rsc.shard_idx,
                                .scale_file_off = c.shards[rsc.shard_idx].header.data_offset + rsc.offset,
                                .scale_is_f32 = scale_is_f32,
                                .xor_mask = 0x80,
                            };
                        }
                    }
                }
            },
            .exact => {
                if (self.c_opt != null) {
                    m.exact_dtype = rec.dtype;
                    m.exact_data = rec.parts.data;
                }
            },
            .signs => {
                if (self.c_opt != null) m.signs_bits_bytes = rec.parts.bits;
            },
            else => {},
        }
        return m;
    }
};

fn loadFitq2DirConfig(
    allocator: std.mem.Allocator,
    io: std.Io,
    dir_path: []const u8,
    expected_arch: ?model_config.ModelArch,
    apply_params_json: bool,
) !model_config.ModelConfig {
    var mc = (try model_config.loadFromDir(allocator, io, dir_path)) orelse return error.MissingConfigJson;
    if (expected_arch) |want| {
        if (mc.arch != want) return error.UnsupportedModelArchitecture;
    }
    if (apply_params_json) {
        const params_path = try std.fs.path.join(allocator, &.{ dir_path, "params.json" });
        defer allocator.free(params_path);
        if (std.Io.Dir.cwd().readFileAlloc(io, params_path, allocator, .limited(4 * 1024 * 1024))) |pb| {
            defer allocator.free(pb);
            model_config.applyParamsJson(&mc, allocator, pb);
        } else |_| {}
    }
    mc.quant_format = .fitq;
    mc.quant_version = 2;
    return mc;
}

pub const OpenedFitq1 = struct {
    ff: fitq.FitqFile,
    mc: model_config.ModelConfig,
};

pub const OpenedFitq2Header = struct {
    hdr: fitq2.Header,
    mc: model_config.ModelConfig,
};

pub const OpenedFitq2Container = struct {
    c: fitq2.Container,
    mc: model_config.ModelConfig,
    dir_path: []const u8,
};

pub fn openFitq1AndConfig(
    allocator: std.mem.Allocator,
    io: std.Io,
    fitq_path: []const u8,
    open_opts: fitq.OpenOptions,
    expected_arch: ?model_config.ModelArch,
) !OpenedFitq1 {
    var ff = try fitq.FitqFile.open(allocator, io, fitq_path, open_opts);
    errdefer ff.deinit();

    const dir_path = std.fs.path.dirname(fitq_path) orelse ".";
    var mc = (try model_config.loadFromDir(allocator, io, dir_path)) orelse blk: {
        if (ff.model_config_json) |cfg_json| {
            break :blk try model_config.parseConfigJson(allocator, cfg_json);
        }
        return error.MissingConfigJson;
    };
    if (expected_arch) |want| {
        if (mc.arch != want) return error.UnsupportedModelArchitecture;
    }
    mc.quant_format = .fitq;
    mc.quant_version = 1;
    return .{ .ff = ff, .mc = mc };
}

pub fn openFitq2HeaderAndConfig(
    allocator: std.mem.Allocator,
    io: std.Io,
    fitq2_path: []const u8,
    expected_arch: ?model_config.ModelArch,
) !OpenedFitq2Header {
    const dir_path = fitq2DirPath(fitq2_path);
    var hdr = try fitq2.readHeader(allocator, io, dir_path, null);
    errdefer hdr.deinit();
    const mc = try loadFitq2DirConfig(allocator, io, dir_path, expected_arch, expected_arch == .mistral5);
    return .{ .hdr = hdr, .mc = mc };
}

pub fn openFitq2ContainerAndConfig(
    allocator: std.mem.Allocator,
    io: std.Io,
    fitq2_path: []const u8,
    expected_arch: ?model_config.ModelArch,
    verify_payload: bool,
) !OpenedFitq2Container {
    return openFitq2ContainerAndConfigEx(allocator, io, fitq2_path, expected_arch, verify_payload, false);
}

pub fn openFitq2ContainerAndConfigEx(
    allocator: std.mem.Allocator,
    io: std.Io,
    fitq2_path: []const u8,
    expected_arch: ?model_config.ModelArch,
    verify_payload: bool,
    reuse_verified: bool,
) !OpenedFitq2Container {
    const dir_path = fitq2DirPath(fitq2_path);
    var c = try fitq2.open(allocator, io, dir_path, .{
        .check_config = true,
        .verify_payload = verify_payload,
        .reuse_verified = reuse_verified,
    });
    errdefer c.close();
    const mc = try loadFitq2DirConfig(allocator, io, dir_path, expected_arch, expected_arch == .mistral5);
    return .{ .c = c, .mc = mc, .dir_path = dir_path };
}

pub const SignCache = struct {
    map: std.StringHashMap(arena_mod.VramSlice),

    pub fn init(allocator: std.mem.Allocator) SignCache {
        return .{ .map = std.StringHashMap(arena_mod.VramSlice).init(allocator) };
    }

    pub fn deinit(self: *SignCache) void {
        self.map.deinit();
    }

    pub fn uploadSignIn(
        self: *SignCache,
        comptime SourceT: type,
        allocator: std.mem.Allocator,
        device: hal.DeviceHAL,
        arena: *arena_mod.VramArena,
        src: *const SourceT,
        sign_name: ?[]const u8,
        k_lo: u32,
        k_slice: u32,
        rot_in: u32,
        upload_ns: ?*u64,
    ) !u64 {
        if (rot_in <= 1) return 0;
        const sname = sign_name orelse return error.MissingFitqSignIn;
        const smeta = try src.lookupMeta(sname);
        if (smeta.kind != .signs) return error.InvalidFitqSignIn;
        const k_full: u32 = @intCast(smeta.shape[0]);
        if (k_lo == 0 and k_slice == k_full) {
            if (self.map.get(smeta.name)) |sl| return sl.va;
            const t0 = util.nowNs();
            const sl = try arena.allocUpload(device, smeta.signs_bits_bytes, 64);
            if (upload_ns) |un| un.* += @intCast(@max(@as(i128, 0), util.nowNs() - t0));
            try self.map.put(smeta.name, sl);
            return sl.va;
        }
        const sliced = try sliceSignBitsBytes(allocator, smeta.signs_bits_bytes, &.{.{ .row_start = k_lo, .row_count = k_slice }});
        defer allocator.free(sliced);
        const t0 = util.nowNs();
        const sl = try arena.allocUpload(device, std.mem.sliceAsBytes(sliced), 64);
        if (upload_ns) |un| un.* += @intCast(@max(@as(i128, 0), util.nowNs() - t0));
        return sl.va;
    }
};

pub fn buildSingleMatrixDesc(
    comptime SourceT: type,
    allocator: std.mem.Allocator,
    device: hal.DeviceHAL,
    arena: *arena_mod.VramArena,
    src: *const SourceT,
    sign_cache: *SignCache,
    opts: CodecOptions,
    meta: RecordMeta,
    shard: QuantBlobShard,
    upload_ns: ?*u64,
) !abi.Hix2FitqDesc {
    const plan = try ResolvedMatrixPlan.resolve(meta, shard, opts);
    return uploadMatrixPlan(SourceT, allocator, device, arena, src, sign_cache, opts, meta.name, &plan, upload_ns);
}

pub fn uploadMatrixPlan(
    comptime SourceT: type,
    allocator: std.mem.Allocator,
    device: hal.DeviceHAL,
    arena: *arena_mod.VramArena,
    src: *const SourceT,
    sign_cache: *SignCache,
    opts: CodecOptions,
    name: []const u8,
    plan: *const ResolvedMatrixPlan,
    upload_ns: ?*u64,
) !abi.Hix2FitqDesc {
    if (plan.needs_reencode_plain8) {
        const full_f32 = try src.decodeToF32Alloc(allocator, name);
        defer allocator.free(full_f32);
        const q_u8 = try allocator.alloc(u8, plan.qdataLen());
        defer allocator.free(q_u8);
        const eff_bytes = try allocator.alloc(u8, plan.effScaleLen());
        defer allocator.free(eff_bytes);
        plan.encodeF32SliceToPlain8Buffers(full_f32, q_u8, eff_bytes);
        const t0 = util.nowNs();
        const q_sl = try arena.allocUpload(device, q_u8, 64);
        const eff_sl = try arena.allocUpload(device, eff_bytes, 64);
        if (upload_ns) |un| un.* += @intCast(@max(@as(i128, 0), util.nowNs() - t0));
        return .{
            .qdata_va = q_sl.va,
            .eff_scale_va = eff_sl.va,
            .sign_in_va = 0,
            .out_signs_va = 0,
            .r_total = plan.r_out,
            .k_cols = plan.k_out,
            .code = opts.plain8_code_id,
            .rot_in = 1,
            .rot_out = 1,
            .flags = opts.flag_base,
            .pad = .{ 0, 0 },
        };
    }

    const q_buf = try allocator.alloc(u8, plan.qdataLen());
    defer allocator.free(q_buf);
    try plan.copyQdataBytes(q_buf);
    const t0_q = util.nowNs();
    const q_sl = try arena.allocUpload(device, q_buf, 64);
    if (upload_ns) |un| un.* += @intCast(@max(@as(i128, 0), util.nowNs() - t0_q));

    const eff_buf = try allocator.alloc(u8, plan.effScaleLen());
    defer allocator.free(eff_buf);
    try plan.fillEffScaleBytes(eff_buf);
    const t0_e = util.nowNs();
    const eff_sl = try arena.allocUpload(device, eff_buf, 64);
    if (upload_ns) |un| un.* += @intCast(@max(@as(i128, 0), util.nowNs() - t0_e));

    const sign_in_va = try sign_cache.uploadSignIn(SourceT, allocator, device, arena, src, plan.sign_in_name, plan.k_lo, plan.k_out, plan.rot_in, upload_ns);
    const out_signs_va: u64 = if (plan.rot_out > 1) blk_os: {
        const os_buf = try allocator.alloc(u8, plan.outSignsLen());
        defer allocator.free(os_buf);
        try plan.copyOutSignsBytes(allocator, os_buf);
        const t0_o = util.nowNs();
        const os_sl = try arena.allocUpload(device, os_buf, 64);
        if (upload_ns) |un| un.* += @intCast(@max(@as(i128, 0), util.nowNs() - t0_o));
        break :blk_os os_sl.va;
    } else 0;

    return .{
        .qdata_va = q_sl.va,
        .eff_scale_va = eff_sl.va,
        .sign_in_va = sign_in_va,
        .out_signs_va = out_signs_va,
        .r_total = plan.r_out,
        .k_cols = plan.k_out,
        .code = plan.code_id,
        .rot_in = plan.rot_in,
        .rot_out = plan.rot_out,
        .flags = plan.flags,
        .pad = .{ plan.unit_bits, 0 },
    };
}

/// Shared FITQ 2.0 kernel table (`fitq2_quant.hsaco` / `fitq2_metal.metallib`),
/// exposing `#336`'s `m4`/`m8`, `grouped_m4`, `bm64_bn128`, `splitk_reduce_unrot`,
/// `swiglu_quant_a8_blk128_dual`, `moe_unrot_reduce`, and split `v4_lo`/`v4_hi`.
pub const Fitq2CodeKernels = struct {
    compact_groups: ?hal.KernelDesc = null,
    compact_sk4: ?hal.KernelDesc = null,
    tile_sk4: ?hal.KernelDesc = null,
    verify_tile: ?hal.KernelDesc = null,
    verify_reuse8: ?hal.KernelDesc = null,
    verify_grid24: ?hal.KernelDesc = null,
    expand_tile: ?hal.KernelDesc = null,
    verify_bytes: ?hal.KernelDesc = null,
    gemv_a8: hal.KernelDesc = std.mem.zeroes(hal.KernelDesc),
    gemv_a8_cta_sk4: hal.KernelDesc = std.mem.zeroes(hal.KernelDesc),
    gemv_a8_m4: hal.KernelDesc = std.mem.zeroes(hal.KernelDesc),
    gemv_a8_m8: hal.KernelDesc = std.mem.zeroes(hal.KernelDesc),
    gemv_a8_m4_cta_sk4: hal.KernelDesc = std.mem.zeroes(hal.KernelDesc),
    gemv_a8_m4_cta_sk8: hal.KernelDesc = std.mem.zeroes(hal.KernelDesc),
    gemv_a8_cta_sk4_m4: ?hal.KernelDesc = null,
    gemv_a8_cta_sk4_m8: ?hal.KernelDesc = null,
    gemv_a8_cta_sk8_t2: ?hal.KernelDesc = null,
    gemv_a8_cta_sk8_t2_m4: ?hal.KernelDesc = null,
    gemv_a8_cta_sk8_t2_m8: ?hal.KernelDesc = null,
    gemv_a8_cta_sk8_t2_unrot128: ?hal.KernelDesc = null,
    gemv_a8_cta_sk8_t2_m4_unrot128: ?hal.KernelDesc = null,
    gemv_a8_cta_sk8_t2_m8_unrot128: ?hal.KernelDesc = null,
    gemv_a8_t1_sk8: ?hal.KernelDesc = null,
    gemv_a8_r8_sk8: ?hal.KernelDesc = null,
    gemv_a8_t1_sk8_unrot128: ?hal.KernelDesc = null,
    gemv_a8_t1_sk16: ?hal.KernelDesc = null,
    gemv_a8_t1_sk16_unrot128: ?hal.KernelDesc = null,
    gemv_a8_t1_sk16_routed: ?hal.KernelDesc = null,
    gemv_a8_cta_sk16_t2: ?hal.KernelDesc = null,
    gemv_a8_cta_sk16_t2_unrot128: ?hal.KernelDesc = null,
    gemv_a8_cta_sk8_t2_grouped: ?hal.KernelDesc = null,
    gemv_a8_cta_sk8_t2_grouped_m4: ?hal.KernelDesc = null,
    gemv_a8_cta_sk4_t2_unrot128: ?hal.KernelDesc = null,
    gemv_a8_cta_sk4_grouped_m4_unrot128: ?hal.KernelDesc = null,
    gemv_a8_noat128_grouped_m4_unrot128: ?hal.KernelDesc = null,
    gemv_a8_nax8_gsk: ?hal.KernelDesc = null,
    gemv_a8_nax8_gsk_128db: ?hal.KernelDesc = null,
    gemv_a8_nax8_gsk_128db_b16: ?hal.KernelDesc = null,
    gemv_a8_grouped: hal.KernelDesc = std.mem.zeroes(hal.KernelDesc),
    gemv_a8_grouped_m4: hal.KernelDesc = std.mem.zeroes(hal.KernelDesc),
    gemv_a8_cta_sk4_grouped: hal.KernelDesc = std.mem.zeroes(hal.KernelDesc),
    gemv_a8_cta_sk4_grouped_m4: hal.KernelDesc = std.mem.zeroes(hal.KernelDesc),
    gemm_a8: hal.KernelDesc = std.mem.zeroes(hal.KernelDesc),
    gemm_a8_splitk: hal.KernelDesc = std.mem.zeroes(hal.KernelDesc),
    gemm_a8_bm16: hal.KernelDesc = std.mem.zeroes(hal.KernelDesc),
    gemm_a8_bm16_splitk: hal.KernelDesc = std.mem.zeroes(hal.KernelDesc),
    gemm_a8_bm64: hal.KernelDesc = std.mem.zeroes(hal.KernelDesc),
    gemm_a8_bm64_splitk: hal.KernelDesc = std.mem.zeroes(hal.KernelDesc),
    gemm_a8_bm64_bn128: hal.KernelDesc = std.mem.zeroes(hal.KernelDesc),
    gemm_a8_bm64_bn128_bk128: ?hal.KernelDesc = null,
    gemm_a8_bm64_bn128_splitk: hal.KernelDesc = std.mem.zeroes(hal.KernelDesc),
    decode_to_i8: hal.KernelDesc = std.mem.zeroes(hal.KernelDesc),
    has_m4_m8: bool = false,
    has_m4_sk4: bool = false,
    has_m4_sk8: bool = false,
    has_bm64_bn128: bool = false,
    has_decode_to_i8: bool = false,

    pub fn selectGroupedKernel(self: Fitq2CodeKernels, is_fitq2: bool, use_sk4: bool, m_tokens: u32) hal.KernelDesc {
        const use_m4 = is_fitq2 and self.has_m4_m8 and m_tokens <= 4;
        if (use_m4) {
            return if (use_sk4) self.gemv_a8_cta_sk4_grouped_m4 else self.gemv_a8_grouped_m4;
        }
        return if (use_sk4) self.gemv_a8_cta_sk4_grouped else self.gemv_a8_grouped;
    }
};

test "FITQ2 grouped Wave32 stays off for TP8 and unsupported shapes" {
    const ok = Fitq2Kernels.canUseGroupedWave32;
    const t = std.testing;
    for ([_]u32{ 1, 2, 4 }) |tp| {
        for ([_]u32{ 2, 3, 4 }) |m| try t.expect(ok(tp, m, 24, 2304, 4096, 4096));
    }
    try t.expect(!ok(8, 4, 24, 2304, 4096, 4096));
    try t.expect(!ok(4, 5, 30, 2304, 4096, 4096));
    try t.expect(!ok(4, 1, 6, 2304, 4096, 4096));
    try t.expect(!ok(4, 4, 129, 2304, 4096, 4096));
    try t.expect(!ok(4, 4, 24, 2305, 4096, 4096));
    try t.expect(!ok(4, 4, 24, 2304, 4096, 2048));
}

test "FITQ2 Plain8 Wave32 stays off for TP8 and unsupported shapes" {
    const ok = Fitq2Kernels.canUsePlain8Wave32;
    const t = std.testing;
    for ([_]u32{ 4, 5, 6, 7, 8 }) |m| {
        for ([_]u32{ 1, 2, 4 }) |tp| try t.expect(ok(tp, m, 2304, 4096, 4128));
        try t.expect(!ok(8, m, 2304, 4096, 4096));
    }
    try t.expect(!ok(4, 3, 2304, 4096, 4096));
    try t.expect(!ok(4, 9, 2304, 4096, 4096));
    try t.expect(!ok(4, 4, 2305, 4096, 4096));
    try t.expect(!ok(4, 4, 2304, 4095, 4096));
    try t.expect(!ok(4, 4, 2304, 4096, 2048));
}

test "FITQ2 sorted BM16 Wave32 stays off for TP8 and unsupported shapes" {
    const ok = Fitq2Kernels.canUseBm16Wave32;
    const t = std.testing;
    for ([_]u32{ 1, 2, 4 }) |tp| try t.expect(ok(tp, 0x1000, 2304, 5120, 5120));
    try t.expect(!ok(8, 0x1000, 2304, 5120, 5120));
    try t.expect(!ok(4, 0x1004, 2304, 5120, 5120));
    try t.expect(!ok(4, 0x1000, 2303, 5120, 5120));
    try t.expect(!ok(4, 0x1000, 2304, 5120, 5119));
}

pub const Fitq2Kernels = struct {
    grouped_wave32: ?hal.KernelDesc = null,
    plain8_wave32: ?hal.KernelDesc = null,
    bm16_wave32: ?hal.KernelDesc = null,
    v4_lo_bm32_bn64: ?hal.KernelDesc = null,
    v4_hi_bm32_bn64: ?hal.KernelDesc = null,

    loaded: bool = false,
    has_v4_split: bool = false,
    has_twopass: bool = false,
    has_metal_nax_twopass: bool = false,
    is_metal: bool = false,
    quant_a8_blk128: hal.KernelDesc = std.mem.zeroes(hal.KernelDesc),
    quant_a8_blk128_rot128_1d: ?hal.KernelDesc = null,
    quant_a8_blk128_rot128_2d: ?hal.KernelDesc = null,
    unrot_quant_a8_blk128_rot128_1d: ?hal.KernelDesc = null,
    unrot_quant_a8_blk128_rot128_2d: ?hal.KernelDesc = null,
    swiglu_quant_a8_blk128: hal.KernelDesc = std.mem.zeroes(hal.KernelDesc),
    swiglu_quant_a8_blk128_128t: ?hal.KernelDesc = null,
    clamped_swiglu_quant_a8_blk128: ?hal.KernelDesc = null,
    swiglu_quant_a8_blk128_dual: hal.KernelDesc = std.mem.zeroes(hal.KernelDesc),
    swiglu_quant_a8_blk128_dual_128t: ?hal.KernelDesc = null,
    unrot_out: hal.KernelDesc = std.mem.zeroes(hal.KernelDesc),
    moe_unrot_reduce: hal.KernelDesc = std.mem.zeroes(hal.KernelDesc),
    splitk_reduce: hal.KernelDesc = std.mem.zeroes(hal.KernelDesc),
    splitk_reduce_unrot: hal.KernelDesc = std.mem.zeroes(hal.KernelDesc),
    i8_gemm_a8_bm64_bn128: hal.KernelDesc = std.mem.zeroes(hal.KernelDesc),
    i8_gemm_a8_bm64_bn128_splitk: hal.KernelDesc = std.mem.zeroes(hal.KernelDesc),
    pf_nax_i8_bm32_bn128: hal.KernelDesc = std.mem.zeroes(hal.KernelDesc),
    pf_nax_i8_bm32_bn128_unrot: hal.KernelDesc = std.mem.zeroes(hal.KernelDesc),
    pf_nax_i8_bm64_bn128: hal.KernelDesc = std.mem.zeroes(hal.KernelDesc),
    pf_nax_i8_bm64_bn128_nounrot: ?hal.KernelDesc = null,
    pf_nax_i8_chunk_bm32_bn128: ?hal.KernelDesc = null,
    pf_nax_i8_chunk_bm64_bn128: ?hal.KernelDesc = null,
    pf_nax_i8_chunk_bm64_bn128_nounrot: ?hal.KernelDesc = null,
    v4_lo: Fitq2CodeKernels = .{},
    v4_hi: Fitq2CodeKernels = .{},
    by_code: [16]Fitq2CodeKernels = std.mem.zeroes([16]Fitq2CodeKernels),

    pub fn canUseGroupedWave32(tp: u32, m: u32, pairs: u32, k: u32, n: u32, stride: u32) bool {
        return (tp == 1 or tp == 2 or tp == 4) and m >= 2 and m <= 4 and pairs >= m and pairs <= 128 and
            k > 0 and k % 128 == 0 and n > 0 and n % 32 == 0 and stride >= n;
    }

    pub fn loadGroupedWave32(allocator: std.mem.Allocator, io: std.Io, device: hal.DeviceHAL, dev_idx: u32, hsaco_dir: []const u8) !hal.KernelDesc {
        const mod = try device.loadHsacoFile(allocator, io, dev_idx, hsaco_dir, "fitq2_grouped_wave32.hsaco");
        return device.getKernel(mod, "hix2_fitq2_v4_lo_grouped_wave32");
    }

    pub fn canUsePlain8Wave32(tp: u32, m: u32, k: u32, n: u32, stride: u32) bool {
        return (tp == 1 or tp == 2 or tp == 4) and m >= 4 and m <= 8 and
            k > 0 and k % 128 == 0 and n > 0 and n % 32 == 0 and stride >= n;
    }

    pub fn loadPlain8Wave32(allocator: std.mem.Allocator, io: std.Io, device: hal.DeviceHAL, dev_idx: u32, hsaco_dir: []const u8) !hal.KernelDesc {
        const mod = try device.loadHsacoFile(allocator, io, dev_idx, hsaco_dir, "fitq2_plain8_wave32.hsaco");
        return device.getKernel(mod, "hix2_fitq2_plain8_wave32");
    }

    pub fn canUseBm16Wave32(tp: u32, activation_va: u64, k: u32, n: u32, stride: u32) bool {
        return (tp == 1 or tp == 2 or tp == 4) and activation_va != 0 and activation_va % 16 == 0 and
            k > 0 and k % 128 == 0 and n > 0 and n % 128 == 0 and stride >= n;
    }

    pub fn loadBm16Wave32(allocator: std.mem.Allocator, io: std.Io, device: hal.DeviceHAL, dev_idx: u32, hsaco_dir: []const u8) !hal.KernelDesc {
        const mod = try device.loadHsacoFile(allocator, io, dev_idx, hsaco_dir, "fitq2_bm16_wave32.hsaco");
        return device.getKernel(mod, "hix2_fitq2_v4_lo_bm16_wave32");
    }

    pub fn forCodeDecodeToI8(self: *const Fitq2Kernels, code_id: u32) ?hal.KernelDesc {
        const fk = self.forCode(code_id);
        if (fk.has_decode_to_i8) return fk.decode_to_i8;
        if (self.has_v4_split and code_id < 32) {
            const cbit = @as(u32, 1) << @intCast(code_id);
            if ((FITQ2_V4_LO_CODE_MASK & cbit) != 0 and self.v4_lo.has_decode_to_i8) return self.v4_lo.decode_to_i8;
            if ((FITQ2_V4_HI_CODE_MASK & cbit) != 0 and self.v4_hi.has_decode_to_i8) return self.v4_hi.decode_to_i8;
        }
        return null;
    }

    pub fn forCode(self: *const Fitq2Kernels, code_id: u32) Fitq2CodeKernels {
        const idx = if (code_id >= abi.HIX2_FITQ_CODE_V2_BASE)
            @min(code_id - abi.HIX2_FITQ_CODE_V2_BASE, 15)
        else
            0;
        return self.by_code[idx];
    }

    pub fn forCodeBm64Bn128(self: *const Fitq2Kernels, code_id: u32) Fitq2CodeKernels {
        const fk = self.forCode(code_id);
        if (fk.has_bm64_bn128) return fk;
        if (self.has_v4_split and code_id < 32) {
            const cbit = @as(u32, 1) << @intCast(code_id);
            if ((FITQ2_V4_LO_CODE_MASK & cbit) != 0 and self.v4_lo.has_bm64_bn128) return self.v4_lo;
            if ((FITQ2_V4_HI_CODE_MASK & cbit) != 0 and self.v4_hi.has_bm64_bn128) return self.v4_hi;
        }
        return fk;
    }

    pub fn forCodeM4Sk4(self: *const Fitq2Kernels, code_id: u32) Fitq2CodeKernels {
        const fk = self.forCode(code_id);
        if (fk.has_m4_sk4) return fk;
        if (self.has_v4_split and code_id < 32) {
            const cbit = @as(u32, 1) << @intCast(code_id);
            if ((FITQ2_V4_LO_CODE_MASK & cbit) != 0 and self.v4_lo.has_m4_sk4) return self.v4_lo;
            if ((FITQ2_V4_HI_CODE_MASK & cbit) != 0 and self.v4_hi.has_m4_sk4) return self.v4_hi;
        }
        return fk;
    }

    pub fn forCodeM4Sk8(self: *const Fitq2Kernels, code_id: u32) Fitq2CodeKernels {
        const fk = self.forCode(code_id);
        if (fk.has_m4_sk8) return fk;
        if (self.has_v4_split and code_id < 32) {
            const cbit = @as(u32, 1) << @intCast(code_id);
            if ((FITQ2_V4_LO_CODE_MASK & cbit) != 0 and self.v4_lo.has_m4_sk8) return self.v4_lo;
            if ((FITQ2_V4_HI_CODE_MASK & cbit) != 0 and self.v4_hi.has_m4_sk8) return self.v4_hi;
        }
        return fk;
    }

    fn loadCodeSuite(
        device: hal.DeviceHAL,
        mod: hal.ModuleHandle,
        comptime sfx: [:0]const u8,
        comptime has_grouped_m4: bool,
        comptime has_bn128: bool,
    ) !Fitq2CodeKernels {
        const gemv_grouped = try device.getKernel(mod, "hix2_fitq2_" ++ sfx ++ "_gemv_a8_grouped");
        const gemv_cta_sk4_grouped = try device.getKernel(mod, "hix2_fitq2_" ++ sfx ++ "_gemv_a8_cta_sk4_grouped");
        var out: Fitq2CodeKernels = .{
            .gemv_a8 = try device.getKernel(mod, "hix2_fitq2_" ++ sfx ++ "_gemv_a8"),
            .gemv_a8_cta_sk4 = try device.getKernel(mod, "hix2_fitq2_" ++ sfx ++ "_gemv_a8_cta_sk4"),
            .gemv_a8_m4 = try device.getKernel(mod, "hix2_fitq2_" ++ sfx ++ "_gemv_a8_m4"),
            .gemv_a8_m8 = try device.getKernel(mod, "hix2_fitq2_" ++ sfx ++ "_gemv_a8_m8"),
            .gemv_a8_cta_sk4_m4 = device.getKernel(mod, "hix2_fitq2_" ++ sfx ++ "_gemv_a8_cta_sk4_m4") catch null,
            .gemv_a8_cta_sk4_m8 = device.getKernel(mod, "hix2_fitq2_" ++ sfx ++ "_gemv_a8_cta_sk4_m8") catch null,
            .gemv_a8_cta_sk8_t2 = device.getKernel(mod, "hix2_fitq2_" ++ sfx ++ "_gemv_a8_cta_sk8_t2") catch null,
            .gemv_a8_cta_sk8_t2_m4 = device.getKernel(mod, "hix2_fitq2_" ++ sfx ++ "_gemv_a8_cta_sk8_t2_m4") catch null,
            .gemv_a8_cta_sk8_t2_m8 = device.getKernel(mod, "hix2_fitq2_" ++ sfx ++ "_gemv_a8_cta_sk8_t2_m8") catch null,
            .gemv_a8_cta_sk8_t2_unrot128 = device.getKernel(mod, "hix2_fitq2_" ++ sfx ++ "_gemv_a8_cta_sk8_t2_unrot128") catch null,
            .gemv_a8_cta_sk8_t2_m4_unrot128 = device.getKernel(mod, "hix2_fitq2_" ++ sfx ++ "_gemv_a8_cta_sk8_t2_m4_unrot128") catch null,
            .gemv_a8_cta_sk8_t2_m8_unrot128 = device.getKernel(mod, "hix2_fitq2_" ++ sfx ++ "_gemv_a8_cta_sk8_t2_m8_unrot128") catch null,
            .gemv_a8_t1_sk8 = device.getKernel(mod, "hix2_fitq2_" ++ sfx ++ "_gemv_a8_t1_sk8") catch null,
            .gemv_a8_r8_sk8 = device.getKernel(mod, "hix2_fitq2_" ++ sfx ++ "_gemv_a8_r8_sk8") catch null,
            .gemv_a8_t1_sk8_unrot128 = device.getKernel(mod, "hix2_fitq2_" ++ sfx ++ "_gemv_a8_t1_sk8_unrot128") catch null,
            .gemv_a8_t1_sk16 = device.getKernel(mod, "hix2_fitq2_" ++ sfx ++ "_gemv_a8_t1_sk16") catch null,
            .gemv_a8_t1_sk16_unrot128 = device.getKernel(mod, "hix2_fitq2_" ++ sfx ++ "_gemv_a8_t1_sk16_unrot128") catch null,
            .gemv_a8_t1_sk16_routed = device.getKernel(mod, "hix2_fitq2_" ++ sfx ++ "_gemv_a8_t1_sk16_routed") catch null,
            .gemv_a8_cta_sk16_t2 = device.getKernel(mod, "hix2_fitq2_" ++ sfx ++ "_gemv_a8_cta_sk16_t2") catch null,
            .gemv_a8_cta_sk16_t2_unrot128 = device.getKernel(mod, "hix2_fitq2_" ++ sfx ++ "_gemv_a8_cta_sk16_t2_unrot128") catch null,
            .gemv_a8_cta_sk8_t2_grouped = device.getKernel(mod, "hix2_fitq2_" ++ sfx ++ "_gemv_a8_cta_sk8_t2_grouped") catch null,
            .gemv_a8_cta_sk8_t2_grouped_m4 = if (has_grouped_m4)
                device.getKernel(mod, "hix2_fitq2_" ++ sfx ++ "_gemv_a8_cta_sk8_t2_grouped_m4") catch null
            else
                null,
            .gemv_a8_cta_sk4_t2_unrot128 = device.getKernel(mod, "hix2_fitq2_" ++ sfx ++ "_gemv_a8_cta_sk4_t2_unrot128") catch null,
            .gemv_a8_cta_sk4_grouped_m4_unrot128 = device.getKernel(mod, "hix2_fitq2_" ++ sfx ++ "_gemv_a8_cta_sk4_grouped_m4_unrot128") catch null,
            .gemv_a8_noat128_grouped_m4_unrot128 = device.getKernel(mod, "hix2_fitq2_" ++ sfx ++ "_gemv_a8_noat128_grouped_m4_unrot128") catch null,
            .gemv_a8_nax8_gsk = device.getKernel(mod, "hix2_fitq2_" ++ sfx ++ "_gemv_a8_nax8_gsk") catch null,
            .gemv_a8_nax8_gsk_128db = device.getKernel(mod, "hix2_fitq2_" ++ sfx ++ "_gemv_a8_nax8_gsk_128db") catch null,
            .gemv_a8_nax8_gsk_128db_b16 = device.getKernel(mod, "hix2_fitq2_" ++ sfx ++ "_gemv_a8_nax8_gsk_128db_b16") catch null,
            .gemv_a8_grouped = gemv_grouped,
            .gemv_a8_grouped_m4 = if (has_grouped_m4)
                try device.getKernel(mod, "hix2_fitq2_" ++ sfx ++ "_gemv_a8_grouped_m4")
            else
                gemv_grouped,
            .gemv_a8_cta_sk4_grouped = gemv_cta_sk4_grouped,
            .gemv_a8_cta_sk4_grouped_m4 = if (has_grouped_m4)
                try device.getKernel(mod, "hix2_fitq2_" ++ sfx ++ "_gemv_a8_cta_sk4_grouped_m4")
            else
                gemv_cta_sk4_grouped,
            .gemm_a8 = try device.getKernel(mod, "hix2_fitq2_" ++ sfx ++ "_gemm_a8"),
            .gemm_a8_splitk = try device.getKernel(mod, "hix2_fitq2_" ++ sfx ++ "_gemm_a8_splitk"),
            .gemm_a8_bm16 = try device.getKernel(mod, "hix2_fitq2_" ++ sfx ++ "_gemm_a8_bm16"),
            .gemm_a8_bm16_splitk = try device.getKernel(mod, "hix2_fitq2_" ++ sfx ++ "_gemm_a8_bm16_splitk"),
            .gemm_a8_bm64 = try device.getKernel(mod, "hix2_fitq2_" ++ sfx ++ "_gemm_a8_bm64"),
            .gemm_a8_bm64_splitk = try device.getKernel(mod, "hix2_fitq2_" ++ sfx ++ "_gemm_a8_bm64_splitk"),
            .has_m4_m8 = true,
        };
        if (has_bn128) {
            out.gemm_a8_bm64_bn128 = try device.getKernel(mod, "hix2_fitq2_" ++ sfx ++ "_gemm_a8_bm64_bn128");
            out.gemm_a8_bm64_bn128_bk128 = device.getKernel(mod, "hix2_fitq2_" ++ sfx ++ "_gemm_a8_bm64_bn128_bk128") catch null;
            out.gemm_a8_bm64_bn128_splitk = try device.getKernel(mod, "hix2_fitq2_" ++ sfx ++ "_gemm_a8_bm64_bn128_splitk");
            out.has_bm64_bn128 = true;
        }
        if (comptime !std.mem.eql(u8, sfx, "v2_plain8")) {
            if (device.getKernel(mod, "hix2_fitq2_" ++ sfx ++ "_decode_to_i8")) |dk| {
                out.decode_to_i8 = dk;
                out.has_decode_to_i8 = true;
            } else |_| {}
        }
        if (device.getKernel(mod, "hix2_fitq2_" ++ sfx ++ "_gemv_a8_m4_cta_sk4")) |mk4| {
            out.gemv_a8_m4_cta_sk4 = mk4;
            out.has_m4_sk4 = true;
        } else |_| {}
        if (device.getKernel(mod, "hix2_fitq2_" ++ sfx ++ "_gemv_a8_m4_cta_sk8")) |mk8| {
            out.gemv_a8_m4_cta_sk8 = mk8;
            out.has_m4_sk8 = true;
        } else |_| {}
        return out;
    }

    const code_names = [_][:0]const u8{
        "fq0p5", "fq0p75", "fq1", "fq1p25",
        "fq1p5", "fq1p75", "fq2", "fq2p5",
        "fq3",   "fq3p5",  "fq4", "fq4p5",
        "fq5",   "fq5p5",  "fq6", "v2_plain8",
    };

    pub fn loadFromModule(device: hal.DeviceHAL, mod: hal.ModuleHandle) !Fitq2Kernels {
        var fk: Fitq2Kernels = .{
            .loaded = true,
            .quant_a8_blk128 = try device.getKernel(mod, "hix2_fitq2_quant_a8_blk128"),
            .quant_a8_blk128_rot128_1d = device.getKernel(mod, "hix2_fitq2_quant_a8_blk128_rot128_1d") catch null,
            .quant_a8_blk128_rot128_2d = device.getKernel(mod, "hix2_fitq2_quant_a8_blk128_rot128_2d") catch null,
            .unrot_quant_a8_blk128_rot128_1d = device.getKernel(mod, "hix2_fitq2_unrot_quant_a8_blk128_rot128_1d") catch null,
            .unrot_quant_a8_blk128_rot128_2d = device.getKernel(mod, "hix2_fitq2_unrot_quant_a8_blk128_rot128_2d") catch null,
            .swiglu_quant_a8_blk128 = try device.getKernel(mod, "hix2_fitq2_swiglu_quant_a8_blk128"),
            .swiglu_quant_a8_blk128_128t = device.getKernel(mod, "hix2_fitq2_swiglu_quant_a8_blk128_128t") catch null,
            .clamped_swiglu_quant_a8_blk128 = device.getKernel(mod, "hix2_fitq2_clamped_swiglu_quant_a8_blk128") catch null,
            .swiglu_quant_a8_blk128_dual = try device.getKernel(mod, "hix2_fitq2_swiglu_quant_a8_blk128_dual"),
            .swiglu_quant_a8_blk128_dual_128t = device.getKernel(mod, "hix2_fitq2_swiglu_quant_a8_blk128_dual_128t") catch null,
            .unrot_out = try device.getKernel(mod, "hix2_fitq2_unrot_out"),
            .moe_unrot_reduce = try device.getKernel(mod, "hix2_fitq2_moe_unrot_reduce"),
            .splitk_reduce = try device.getKernel(mod, "hix2_fitq2_splitk_reduce"),
            .splitk_reduce_unrot = try device.getKernel(mod, "hix2_fitq2_splitk_reduce_unrot"),
            .by_code = undefined,
        };
        inline for (code_names, 0..) |sfx, ci| {
            const has_gm4 = comptime std.mem.eql(u8, sfx, "v2_plain8");
            const has_bn128 = comptime (ci >= 5);
            fk.by_code[ci] = try loadCodeSuite(device, mod, sfx, has_gm4, has_bn128);
        }
        fk.v4_lo = try loadCodeSuite(device, mod, "v4_lo", true, true);
        fk.v4_hi = try loadCodeSuite(device, mod, "v4_hi", true, true);
        fk.has_v4_split = true;
        fk.v4_lo_bm32_bn64 = device.getKernel(mod, "hix2_fitq2_v4_lo_gemm_a8_bm32_bn64") catch null;
        fk.v4_hi_bm32_bn64 = device.getKernel(mod, "hix2_fitq2_v4_hi_gemm_a8_bm32_bn64") catch null;
        if (device.getKernel(mod, "hix2_fitq2_i8_gemm_a8_bm64_bn128")) |p2| {
            if (device.getKernel(mod, "hix2_fitq2_i8_gemm_a8_bm64_bn128_splitk")) |p2_sk| {
                fk.i8_gemm_a8_bm64_bn128 = p2;
                fk.i8_gemm_a8_bm64_bn128_splitk = p2_sk;
                fk.has_twopass = true;
            } else |_| {}
        } else |_| {}
        if (device.getKernel(mod, "hix2_fitq2_pf_nax_i8_bm32_bn128")) |n32| {
            if (device.getKernel(mod, "hix2_fitq2_pf_nax_i8_bm32_bn128_unrot")) |n32u| {
                if (device.getKernel(mod, "hix2_fitq2_pf_nax_i8_bm64_bn128")) |n64| {
                    fk.pf_nax_i8_bm32_bn128 = n32;
                    fk.pf_nax_i8_bm32_bn128_unrot = n32u;
                    fk.pf_nax_i8_bm64_bn128 = n64;
                    fk.pf_nax_i8_bm64_bn128_nounrot = device.getKernel(mod, "hix2_fitq2_pf_nax_i8_bm64_bn128_nounrot") catch null;
                    fk.pf_nax_i8_chunk_bm32_bn128 = device.getKernel(mod, "hix2_fitq2_pf_nax_i8_chunk_bm32_bn128") catch null;
                    fk.pf_nax_i8_chunk_bm64_bn128 = device.getKernel(mod, "hix2_fitq2_pf_nax_i8_chunk_bm64_bn128") catch null;
                    fk.pf_nax_i8_chunk_bm64_bn128_nounrot = device.getKernel(mod, "hix2_fitq2_pf_nax_i8_chunk_bm64_bn128_nounrot") catch null;
                    fk.has_metal_nax_twopass = true;
                } else |_| {}
            } else |_| {}
        } else |_| {}
        return fk;
    }

    pub const QuantLaunch = struct {
        kd: hal.KernelDesc,
        grid: [3]u32,
        block: [3]u32,
        lds: u32,
    };

    /// Selects the zero-LDS rot_in in {1, 128} fast quant_a8_blk128 variant when available
    /// (2D grid for low-M decode <= 64 rows, 1D grid for wider prefill), else the generic kernel.
    pub fn selectQuantA8Blk128(
        self: *const Fitq2Kernels,
        tokens: u32,
        k_cols: u32,
        rot_in: u32,
    ) QuantLaunch {
        const k_blk = (k_cols + 127) / 128;
        if (!self.is_metal and (rot_in <= 1 or rot_in == 128) and k_blk > 0) {
            if (tokens <= 64) {
                if (self.quant_a8_blk128_rot128_2d) |kd| {
                    return .{
                        .kd = kd,
                        .grid = .{ (k_blk + 3) / 4, tokens, 1 },
                        .block = .{ 128, 1, 1 },
                        .lds = 0,
                    };
                }
            }
            if (self.quant_a8_blk128_rot128_1d) |kd| {
                return .{
                    .kd = kd,
                    .grid = .{ tokens, 1, 1 },
                    .block = .{ 256, 1, 1 },
                    .lds = 0,
                };
            }
        }
        return .{
            .kd = self.quant_a8_blk128,
            .grid = .{ tokens, 1, 1 },
            .block = .{ 256, 1, 1 },
            .lds = if (self.is_metal) 0 else quantDynLdsBytes(rot_in),
        };
    }

    /// Selects the fused zero-LDS unrot_out + quant_a8_blk128 variant when eligible.
    pub fn selectUnrotQuantA8Blk128(
        self: *const Fitq2Kernels,
        tokens: u32,
        k_cols: u32,
        rot_out: u32,
        rot_in: u32,
    ) ?QuantLaunch {
        const k_blk = (k_cols + 127) / 128;
        if (self.is_metal or k_blk == 0 or (rot_out > 1 and (rot_out > 128 or !std.math.isPowerOfTwo(rot_out))) or (rot_in > 1 and rot_in != 128)) return null;
        if (tokens <= 64) {
            if (self.unrot_quant_a8_blk128_rot128_2d) |kd| {
                return .{
                    .kd = kd,
                    .grid = .{ (k_blk + 3) / 4, tokens, 1 },
                    .block = .{ 128, 1, 1 },
                    .lds = 0,
                };
            }
        }
        if (self.unrot_quant_a8_blk128_rot128_1d) |kd| {
            return .{
                .kd = kd,
                .grid = .{ tokens, 1, 1 },
                .block = .{ 256, 1, 1 },
                .lds = 0,
            };
        }
        return null;
    }

    pub fn load(
        allocator: std.mem.Allocator,
        io: std.Io,
        device: hal.DeviceHAL,
        dev_idx: u32,
        hsaco_dir: []const u8,
    ) !Fitq2Kernels {
        const is_mtl = (device.gfxTarget(dev_idx) == hal.METAL_GFX_TARGET);
        const mod_name = if (is_mtl)
            "fitq2_metal.metallib"
        else
            "fitq2_quant.hsaco";
        const mod = try device.loadHsacoFile(allocator, io, dev_idx, hsaco_dir, mod_name);
        var fk = try loadFromModule(device, mod);
        fk.is_metal = is_mtl;
        if (!is_mtl) {
            if (device.loadHsacoFile(allocator, io, dev_idx, hsaco_dir, "dsv41_fitq2_verify_tile.hsaco")) |verifier| {
                fk.v4_lo.compact_sk4 = device.getKernel(verifier, "hix2_ds41_sk4_groups_lo") catch null;
                fk.v4_lo.compact_groups = device.getKernel(verifier, "hix2_ds41_verify_groups_lo") catch null;
                const is_gfx1030 = (device.gfxTarget(dev_idx) == hal.parseGfxTarget("gfx1030"));
                inline for (.{ abi.HIX2_FITQ_CODE_FQ4, abi.HIX2_FITQ_CODE_FQ5, abi.HIX2_FITQ_CODE_FQ5P5, abi.HIX2_FITQ_CODE_FQ6, abi.HIX2_FITQ_CODE_V2_PLAIN8 }) |id| {
                    const ci = id - abi.HIX2_FITQ_CODE_V2_BASE;
                    fk.by_code[ci].verify_tile = device.getKernel(verifier, "hix2_ds41_verify_" ++ code_names[ci]) catch null;
                    if (is_gfx1030) {
                        fk.by_code[ci].verify_grid24 = device.getKernel(verifier, "hix2_ds41_grid24_" ++ code_names[ci]) catch null;
                        fk.by_code[ci].verify_reuse8 = device.getKernel(verifier, "hix2_ds41_reuse8_" ++ code_names[ci]) catch null;
                    }
                    if (id != abi.HIX2_FITQ_CODE_V2_PLAIN8) {
                        fk.by_code[ci].tile_sk4 = device.getKernel(verifier, "hix2_ds41_sk4_" ++ code_names[ci]) catch null;
                        fk.by_code[ci].expand_tile = device.getKernel(verifier, "hix2_ds41_expand_tile_" ++ code_names[ci]) catch null;
                        fk.by_code[ci].verify_bytes = device.getKernel(verifier, "hix2_ds41_verify_bytes_" ++ code_names[ci]) catch null;
                    }
                }
            } else |_| {}
        }
        return fk;
    }
};

test "fitq_loader_common helpers: dir path, quantDynLdsBytes, v4 masks, selectGroupedKernel" {
    try std.testing.expectEqualStrings(".", fitq2DirPath("fitq_manifest.json"));
    try std.testing.expectEqualStrings("/models/m5", fitq2DirPath("/models/m5/fitq_manifest.json"));
    try std.testing.expectEqualStrings("/models/m5", fitq2DirPath("/models/m5"));
    try std.testing.expectEqual(@as(u32, 0), quantDynLdsBytes(128));
    try std.testing.expectEqual(@as(u32, 0), quantDynLdsBytes(1024));
    try std.testing.expectEqual(@as(u32, 16384), quantDynLdsBytes(2048));
    try std.testing.expectEqual(@as(u32, 7), @popCount(FITQ2_V4_LO_CODE_MASK));
    try std.testing.expectEqual(@as(u32, 3), @popCount(FITQ2_V4_HI_CODE_MASK));
    try std.testing.expectEqual(@as(u32, 0), FITQ2_V4_LO_CODE_MASK & FITQ2_V4_HI_CODE_MASK);
    try std.testing.expectEqual(@as(u32, 64), fitqBpwX16(false, abi.HIX2_FITQ_CODE_T4));
    try std.testing.expectEqual(@as(u32, 96), fitqBpwX16(true, abi.HIX2_FITQ_CODE_FQ6));
    try std.testing.expectEqual(@as(u32, 128), fitqBpwX16(true, abi.HIX2_FITQ_CODE_V2_PLAIN8));

    const mkDesc = struct {
        fn d(id: u64) hal.KernelDesc {
            var kd = std.mem.zeroes(hal.KernelDesc);
            kd.symbol_ptr = id;
            return kd;
        }
    }.d;
    const ck: Fitq2CodeKernels = .{
        .gemv_a8_grouped = mkDesc(0x101),
        .gemv_a8_cta_sk4_grouped = mkDesc(0x102),
        .gemv_a8_grouped_m4 = mkDesc(0x201),
        .gemv_a8_cta_sk4_grouped_m4 = mkDesc(0x202),
        .has_m4_m8 = true,
    };
    try std.testing.expectEqual(@as(u64, 0x201), ck.selectGroupedKernel(true, false, 4).symbol_ptr);
    try std.testing.expectEqual(@as(u64, 0x202), ck.selectGroupedKernel(true, true, 4).symbol_ptr);
    try std.testing.expectEqual(@as(u64, 0x101), ck.selectGroupedKernel(true, false, 5).symbol_ptr);
    try std.testing.expectEqual(@as(u64, 0x102), ck.selectGroupedKernel(false, true, 4).symbol_ptr);
}

test "Fitq2Kernels.selectQuantA8Blk128 and selectUnrotQuantA8Blk128" {
    const mkDesc = struct {
        fn d(id: u64) hal.KernelDesc {
            var kd = std.mem.zeroes(hal.KernelDesc);
            kd.symbol_ptr = id;
            return kd;
        }
    }.d;
    const fk: Fitq2Kernels = .{
        .quant_a8_blk128 = mkDesc(0x10),
        .quant_a8_blk128_rot128_1d = mkDesc(0x11),
        .quant_a8_blk128_rot128_2d = mkDesc(0x12),
        .unrot_quant_a8_blk128_rot128_1d = mkDesc(0x21),
        .unrot_quant_a8_blk128_rot128_2d = mkDesc(0x22),
    };
    // Low-M rot_in in {0, 1, 128} picks 2D fast kernel (ceil(5120/128/4) = 10 CTAs/row)
    const q8 = fk.selectQuantA8Blk128(8, 5120, 128);
    try std.testing.expectEqual(@as(u64, 0x12), q8.kd.symbol_ptr);
    try std.testing.expectEqual([3]u32{ 10, 8, 1 }, q8.grid);
    try std.testing.expectEqual([3]u32{ 128, 1, 1 }, q8.block);
    try std.testing.expectEqual(@as(u32, 0), q8.lds);

    const q64_r0 = fk.selectQuantA8Blk128(64, 1280, 0);
    try std.testing.expectEqual(@as(u64, 0x12), q64_r0.kd.symbol_ptr);
    try std.testing.expectEqual([3]u32{ 3, 64, 1 }, q64_r0.grid);

    // Wide prefill (> 64 rows) picks 1D fast kernel
    const q512 = fk.selectQuantA8Blk128(512, 5120, 128);
    try std.testing.expectEqual(@as(u64, 0x11), q512.kd.symbol_ptr);
    try std.testing.expectEqual([3]u32{ 512, 1, 1 }, q512.grid);
    try std.testing.expectEqual([3]u32{ 256, 1, 1 }, q512.block);

    // rot_in > 128 falls back to generic kernel with dynamic LDS
    const q256 = fk.selectQuantA8Blk128(8, 5120, 2048);
    try std.testing.expectEqual(@as(u64, 0x10), q256.kd.symbol_ptr);
    try std.testing.expectEqual(quantDynLdsBytes(2048), q256.lds);

    // Metal always stays on generic kernel
    var fk_m = fk;
    fk_m.is_metal = true;
    try std.testing.expectEqual(@as(u64, 0x10), fk_m.selectQuantA8Blk128(8, 5120, 128).kd.symbol_ptr);
    try std.testing.expect(fk_m.selectUnrotQuantA8Blk128(8, 5120, 128, 128) == null);

    // Fused unrot+quant selection
    const uq8 = fk.selectUnrotQuantA8Blk128(8, 5120, 128, 128).?;
    try std.testing.expectEqual(@as(u64, 0x22), uq8.kd.symbol_ptr);
    try std.testing.expectEqual([3]u32{ 10, 8, 1 }, uq8.grid);
    const uq512 = fk.selectUnrotQuantA8Blk128(512, 5120, 128, 1).?;
    try std.testing.expectEqual(@as(u64, 0x21), uq512.kd.symbol_ptr);
    try std.testing.expect(fk.selectUnrotQuantA8Blk128(8, 5120, 96, 128) == null);
    try std.testing.expect(fk.selectUnrotQuantA8Blk128(8, 5120, 256, 128) == null);
    try std.testing.expect(fk.selectUnrotQuantA8Blk128(8, 5120, 128, 256) == null);
}
