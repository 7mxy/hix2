// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the hix2 project
//! Lossless `qad_qwen4_run_v1` -> canonical 64B-aligned `HI2BLOB7` `.hix2pack` converter
//! for `Qwen4-35B-A3B` (`qad.json` + `ple_static.safetensors` + `head.safetensors` +
//! `layer_{l:02}.safetensors`).
//!
//! Each routed expert `L{l}.moe.e{e}.{w13,w2}.hi2v7_*` is repacked losslessly into its
//! own canonical 64B-aligned single-slice `HI2BLOB7` entry `L{l}.moe.e{e}.{w13,w2}.hi2v7blob`:
//!   - Bijective codec ID inference from `n_words = codes.len / (n_rt * n_kt)`
//!   - Lossless `F16` -> `f32` `row_scale` promotion
//!   - Canonical rotation/outlier stamps: `rot_in = 128`, `is_soa = false` (AoS `input_major`),
//!     `w13`: `rot_out = 1`, `k_out = out_idx.len` (`4`), `outer_svh = false`;
//!     `w2`: `rot_out = 128`, `k_out = 0`, `outer_svh = true`.
//! Frozen BF16/F16 projections (`lm_head`, `gdn.{qkv,z,out}`, `qsa.{q,k,v,o}`, `moe.sh_{gate,up,down}`)
//! are converted to canonical `plain8` (`cid = 23`) `HI2BLOB7` entries (`rot_in = 128`, `rot_out = 1`,
//! `k_out = 0`, `is_soa = false`) so the entire checkpoint runs natively through `hi2_v7_loader`.

const std = @import("std");
const util = @import("util");
const st = @import("../../loader/safetensors.zig");
const hix2pack = @import("../../loader/hix2pack.zig");
const hi2_v6 = @import("../../loader/hi2_v6.zig");
const hi2_v7 = @import("../../quant/hi2_v7.zig");
const hi2_v7_loader = @import("../../quant/hi2_v7_loader.zig");
const model_config = @import("../../loader/model_config.zig");
const model_pack = @import("../pack.zig");

pub const QAD_QWEN4_SCHEMA: []const u8 = "qad_qwen4_run_v1";

/// Bijective codec ID inference for the 8 `qad-qwen4` HI2 v7 lattice/plain8 codecs
/// `{5, 6, 9, 10, 17, 18, 23, 38}` from `n_words` per `16x16` tile.
pub fn inferHi2V7CidFromNWords(n_words: usize) !u8 {
    return switch (n_words) {
        22 => 5, // u24_tri_f1_k2p75_d4
        24 => 6, // u24_tri_f1_k3_d3
        26 => 17, // u24_p3sum_k3p25
        28 => 38, // u24_p3sum_k3p5
        30 => 18, // u24_p3sum_k3p75
        32 => 9, // u24_tri_f2_k4_d2
        34 => 10, // u24_tri_f2_k4p25_d2
        64 => 23, // plain8
        else => error.UnknownHi2V7TileWords,
    };
}

/// Returns true iff `model_dir/qad.json` exists and has `"schema": "qad_qwen4_run_v1"`.
pub fn isQadQwen4RunDir(allocator: std.mem.Allocator, model_dir: []const u8) bool {
    const p = std.fmt.allocPrintSentinel(allocator, "{s}/qad.json", .{model_dir}, 0) catch return false;
    defer allocator.free(p);
    const fd = util.common.openFd(p.ptr, .read, 0) catch return false;
    defer util.common.closeFd(fd);
    const fsize = util.common.lseekEnd(fd) catch return false;
    if (fsize == 0 or fsize > 16 * 1024 * 1024) return false;
    const buf = allocator.alloc(u8, @intCast(fsize)) catch return false;
    defer allocator.free(buf);
    util.common.preadExactFd(fd, buf, 0) catch return false;
    var parsed = std.json.parseFromSlice(std.json.Value, allocator, buf, .{}) catch return false;
    defer parsed.deinit();
    if (parsed.value != .object) return false;
    const sc = parsed.value.object.get("schema") orelse return false;
    return sc == .string and std.mem.eql(u8, sc.string, QAD_QWEN4_SCHEMA);
}

fn readFileAllocPath(allocator: std.mem.Allocator, path: []const u8, max_bytes: usize) ![]u8 {
    const pz = try allocator.allocSentinel(u8, path.len, 0);
    defer allocator.free(pz);
    @memcpy(pz, path);
    const fd = try util.common.openFd(pz.ptr, .read, 0);
    defer util.common.closeFd(fd);
    const fsize = try util.common.lseekEnd(fd);
    if (fsize > max_bytes) return error.FileTooBig;
    const buf = try allocator.alloc(u8, @intCast(fsize));
    errdefer allocator.free(buf);
    if (fsize > 0) try util.common.preadExactFd(fd, buf, 0);
    return buf;
}

fn decodeElementToF32(dt: st.DType, raw: []const u8, idx: usize) !f32 {
    return switch (dt) {
        .f32 => @bitCast(std.mem.readInt(u32, raw[idx * 4 ..][0..4], .little)),
        .f16 => @floatCast(@as(f16, @bitCast(std.mem.readInt(u16, raw[idx * 2 ..][0..2], .little)))),
        .bf16 => @bitCast(@as(u32, std.mem.readInt(u16, raw[idx * 2 ..][0..2], .little)) << 16),
        else => error.UnsupportedDType,
    };
}

fn convertTensorToF32(allocator: std.mem.Allocator, sf: *const st.SafetensorsFile, tm: *const st.TensorMeta) ![]f32 {
    const raw = sf.tensorBytes(tm);
    const n = tm.numel();
    const out = try allocator.alloc(f32, n);
    errdefer allocator.free(out);
    switch (tm.dtype) {
        .f32 => {
            for (0..n) |i| out[i] = @bitCast(std.mem.readInt(u32, raw[i * 4 ..][0..4], .little));
        },
        .f16 => {
            for (0..n) |i| out[i] = @floatCast(@as(f16, @bitCast(std.mem.readInt(u16, raw[i * 2 ..][0..2], .little))));
        },
        .bf16 => {
            for (0..n) |i| out[i] = @bitCast(@as(u32, std.mem.readInt(u16, raw[i * 2 ..][0..2], .little)) << 16);
        },
        else => return error.UnsupportedDType,
    }
    return out;
}

fn convertTensorToF16Bytes(allocator: std.mem.Allocator, sf: *const st.SafetensorsFile, tm: *const st.TensorMeta) ![]u8 {
    const raw = sf.tensorBytes(tm);
    const n = tm.numel();
    if (tm.dtype == .f16) return try allocator.dupe(u8, raw);
    const out = try allocator.alloc(u8, n * 2);
    errdefer allocator.free(out);
    for (0..n) |i| {
        const v: f16 = @floatCast(try decodeElementToF32(tm.dtype, raw, i));
        std.mem.writeInt(u16, out[i * 2 ..][0..2], @bitCast(v), .little);
    }
    return out;
}

/// Losslessly repacks one `L{l}.moe.e{e}.{w13,w2}.hi2v7_*` expert tensor group from `sf`
/// into a canonical 64-byte-aligned single-slice `HI2BLOB7` container.
pub fn repackHi2V7ExpertFieldsToBlob(
    allocator: std.mem.Allocator,
    sf: *const st.SafetensorsFile,
    prefix: []const u8,
    rows: u32,
    cols: u32,
    is_w2: bool,
) ![]align(64) u8 {
    if ((rows % hi2_v7.TILE_H_V7) != 0 or (cols % hi2_v7.TILE_W_V7) != 0) return error.InvalidHi2V7Shape;
    var nbuf: [256]u8 = undefined;

    const codes_tm = sf.getTensor(try std.fmt.bufPrint(&nbuf, "{s}.hi2v7_codes", .{prefix})) orelse return error.MissingHi2V7Codes;
    if (codes_tm.dtype != .u32) return error.InvalidHi2V7DType;
    const codes_raw = sf.tensorBytes(codes_tm);
    const n_words_tot: usize = codes_raw.len / 4;
    if (codes_raw.len != n_words_tot * 4) return error.InvalidHi2V7TileWords;

    const n_rt: usize = rows / hi2_v7.TILE_H_V7;
    const n_kt: usize = cols / hi2_v7.TILE_W_V7;
    const n_tiles: usize = n_rt * n_kt;
    if (n_tiles == 0 or (n_words_tot % n_tiles) != 0) return error.InvalidHi2V7TileWords;
    const nw = n_words_tot / n_tiles;
    const cid = try inferHi2V7CidFromNWords(nw);

    const codes = try allocator.alloc(u32, n_words_tot);
    defer allocator.free(codes);
    for (0..n_words_tot) |i| {
        codes[i] = std.mem.readInt(u32, codes_raw[i * 4 ..][0..4], .little);
    }

    const rs_tm = sf.getTensor(try std.fmt.bufPrint(&nbuf, "{s}.hi2v7_row_scale", .{prefix})) orelse return error.MissingHi2V7RowScale;
    if (rs_tm.numel() != rows) return error.ShapeMismatch;
    const row_scale = try convertTensorToF32(allocator, sf, rs_tm);
    defer allocator.free(row_scale);

    var exp_u4: []const u8 = &.{};
    var blk_k: u32 = 0;
    if (sf.getTensor(try std.fmt.bufPrint(&nbuf, "{s}.hi2v7_exp_u4", .{prefix}))) |etm| {
        if (etm.dtype != .u8) return error.InvalidHi2V7DType;
        exp_u4 = sf.tensorBytes(etm);
        if (exp_u4.len > 0) {
            const nibbles = exp_u4.len * 2;
            if ((nibbles % rows) != 0) return error.InvalidMicroExpShape;
            const n_blk = nibbles / rows;
            if (n_blk == 0 or (cols % n_blk) != 0) return error.InvalidMicroExpShape;
            blk_k = @intCast(cols / n_blk);
        }
    }

    var out_idx_owned: []u16 = &.{};
    defer if (out_idx_owned.len > 0) allocator.free(out_idx_owned);
    var out_w_owned: []i8 = &.{};
    defer if (out_w_owned.len > 0) allocator.free(out_w_owned);
    var out_sc_owned: []u16 = &.{};
    defer if (out_sc_owned.len > 0) allocator.free(out_sc_owned);

    if (sf.getTensor(try std.fmt.bufPrint(&nbuf, "{s}.hi2v7_out_idx", .{prefix}))) |itm| {
        if (is_w2) return error.InvalidOutlierStripForRotOut;
        if (itm.dtype != .u16) return error.InvalidHi2V7DType;
        const iraw = sf.tensorBytes(itm);
        const ko = iraw.len / 2;
        if (ko > std.math.maxInt(u16)) return error.InvalidOutlierStrip;
        const wtm = sf.getTensor(try std.fmt.bufPrint(&nbuf, "{s}.hi2v7_out_w", .{prefix})) orelse return error.MissingHi2V7Outliers;
        const stm = sf.getTensor(try std.fmt.bufPrint(&nbuf, "{s}.hi2v7_out_scale", .{prefix})) orelse return error.MissingHi2V7Outliers;
        if (wtm.dtype != .i8 or stm.dtype != .f16) return error.InvalidHi2V7DType;
        if (wtm.numel() != @as(usize, rows) * ko or stm.numel() != rows) return error.ShapeMismatch;

        out_idx_owned = try allocator.alloc(u16, ko);
        for (0..ko) |j| out_idx_owned[j] = std.mem.readInt(u16, iraw[j * 2 ..][0..2], .little);
        const wraw = sf.tensorBytes(wtm);
        out_w_owned = try allocator.alloc(i8, wraw.len);
        for (0..wraw.len) |j| out_w_owned[j] = @bitCast(wraw[j]);
        const sraw = sf.tensorBytes(stm);
        out_sc_owned = try allocator.alloc(u16, rows);
        for (0..rows) |j| out_sc_owned[j] = std.mem.readInt(u16, sraw[j * 2 ..][0..2], .little);
    }

    return try hi2_v7_loader.buildBlobBytes(allocator, .{
        .rows = rows,
        .cols = cols,
        .uniform_cid = cid,
        .is_soa = false,
        .outer_svh = is_w2,
        .blk_k = blk_k,
        .rot_in = 128,
        .rot_out = if (is_w2) 128 else 1,
        .col_seed = hi2_v7.SEED_COL,
        .row_seed = hi2_v7.SEED_ROW_V6,
        .codes = codes,
        .row_scale = row_scale,
        .exp_u4 = exp_u4,
        .out_idx = out_idx_owned,
        .out_w = out_w_owned,
        .out_scale = out_sc_owned,
    });
}

/// Converts a row-major `f32[rows, cols]` dense matrix (e.g. frozen BF16/F16 projections
/// from `qad_qwen4_run_v1`) into a canonical 64B-aligned `plain8` (`cid = 23`) `HI2BLOB7`
/// container (`rot_in = 128`, `rot_out = 1`, `k_out = 0`, AoS `input_major`).
pub fn packDenseF32ToPlain8Hi2V7Blob(
    allocator: std.mem.Allocator,
    w_f32: []const f32,
    rows: u32,
    cols: u32,
) ![]align(64) u8 {
    if ((rows % hi2_v7.TILE_H_V7) != 0 or (cols % 128) != 0) return error.InvalidHi2V7Shape;
    if (w_f32.len != @as(usize, rows) * @as(usize, cols)) return error.ShapeMismatch;

    const r_usize: usize = rows;
    const c_usize: usize = cols;
    const n_rt: usize = r_usize / hi2_v7.TILE_H_V7;
    const n_kt: usize = c_usize / hi2_v7.TILE_W_V7;
    const nw: usize = 64; // plain8: 256 i8 / 4 = 64 u32 words per 16x16 tile

    const q_mat = try allocator.alloc(i8, r_usize * c_usize);
    defer allocator.free(q_mat);
    const row_scale = try allocator.alloc(f32, r_usize);
    defer allocator.free(row_scale);
    const row_f64 = try allocator.alloc(f64, c_usize);
    defer allocator.free(row_f64);

    // Precompute SEED_COL signs matching `hi2_v6.pwSgnF64` / `hi2_v5_fwht_quant_i8`.
    const col_sgn = try allocator.alloc(f64, c_usize);
    defer allocator.free(col_sgn);
    for (0..c_usize) |col| col_sgn[col] = hi2_v6.pwSgnF64(@intCast(col), hi2_v7.SEED_COL);

    for (0..r_usize) |r| {
        const src = w_f32[r * c_usize ..][0..c_usize];
        for (0..c_usize) |col| row_f64[col] = @as(f64, src[col]) * col_sgn[col];
        hi2_v6.fwhtTileInplaceF64(row_f64, 128);
        var max_abs: f64 = 0.0;
        for (row_f64) |v| max_abs = @max(max_abs, @abs(v));
        const sc: f64 = if (max_abs > 0.0) max_abs / 127.0 else 0.0;
        row_scale[r] = @floatCast(sc);
        const dst = q_mat[r * c_usize ..][0..c_usize];
        if (sc > 0.0) {
            const inv_sc = 1.0 / sc;
            for (0..c_usize) |col| {
                const q = @round(row_f64[col] * inv_sc);
                dst[col] = @intFromFloat(std.math.clamp(q, -127.0, 127.0));
            }
        } else {
            @memset(dst, 0);
        }
    }

    const codes = try allocator.alloc(u32, n_kt * n_rt * nw);
    defer allocator.free(codes);
    for (0..n_kt) |kt| {
        for (0..n_rt) |rt| {
            const tile_off = (kt * n_rt + rt) * nw;
            for (0..16) |tr| {
                const r = rt * 16 + tr;
                const row_q = q_mat[r * c_usize + kt * 16 ..][0..16];
                for (0..4) |g| {
                    var word: u32 = 0;
                    for (0..4) |b| {
                        const byte: u8 = @bitCast(row_q[g * 4 + b]);
                        word |= @as(u32, byte) << @intCast(b * 8);
                    }
                    codes[tile_off + tr * 4 + g] = word;
                }
            }
        }
    }

    return try hi2_v7_loader.buildBlobBytes(allocator, .{
        .rows = rows,
        .cols = cols,
        .uniform_cid = 23, // plain8
        .is_soa = false,
        .outer_svh = false,
        .blk_k = 0,
        .rot_in = 128,
        .rot_out = 1,
        .col_seed = hi2_v7.SEED_COL,
        .row_seed = hi2_v7.SEED_ROW_V6,
        .codes = codes,
        .row_scale = row_scale,
    });
}

fn measurePlain8BlobBytes(rows: u32, cols: u32) u64 {
    const n_rt: u64 = rows / hi2_v7.TILE_H_V7;
    const n_kt: u64 = cols / hi2_v7.TILE_W_V7;
    const codes_bytes = std.mem.alignForward(u64, n_rt * n_kt * 64 * 4, 64);
    const rs_bytes = std.mem.alignForward(u64, @as(u64, rows) * 4, 64);
    return @sizeOf(hi2_v7.Hi2V7BlobHeader) + codes_bytes + rs_bytes;
}

fn measureRepackedExpertBytes(sf: *const st.SafetensorsFile, prefix: []const u8, rows: u32) !u64 {
    var nbuf: [256]u8 = undefined;
    const codes_tm = sf.getTensor(try std.fmt.bufPrint(&nbuf, "{s}.hi2v7_codes", .{prefix})) orelse return error.MissingHi2V7Codes;
    var cursor: u64 = @sizeOf(hi2_v7.Hi2V7BlobHeader);
    cursor = std.mem.alignForward(u64, cursor + codes_tm.numel() * 4, 64);
    cursor = std.mem.alignForward(u64, cursor + @as(u64, rows) * 4, 64);
    if (sf.getTensor(try std.fmt.bufPrint(&nbuf, "{s}.hi2v7_exp_u4", .{prefix}))) |etm| {
        if (etm.numel() > 0) cursor = std.mem.alignForward(u64, cursor + etm.numel(), 64);
    }
    if (sf.getTensor(try std.fmt.bufPrint(&nbuf, "{s}.hi2v7_out_idx", .{prefix}))) |itm| {
        const ko = itm.numel();
        if (ko > 0) {
            cursor = std.mem.alignForward(u64, cursor + ko * 2, 64);
            cursor = std.mem.alignForward(u64, cursor + @as(u64, rows) * ko, 64);
            cursor = std.mem.alignForward(u64, cursor + @as(u64, rows) * 2, 64);
        }
    }
    return cursor;
}

fn validateSidecarMeta(tm: *const st.TensorMeta, want_dtype: st.DType, want_len: usize) !void {
    if (tm.dtype != want_dtype) return error.InvalidHi2V7DType;
    if (tm.shapeSlice().len != 1 or tm.numel() != want_len) return error.ShapeMismatch;
}

fn planExpertSidecars(
    allocator: std.mem.Allocator,
    specs: *std.ArrayList(model_pack.PlanSpec),
    sf: *const st.SafetensorsFile,
    prefix: []const u8,
    rows: usize,
    cols: usize,
) !void {
    var sbuf: [320]u8 = undefined;
    const sm_name = try std.fmt.bufPrint(&sbuf, "{s}.hi2v7_scale_mult", .{prefix});
    if (sf.getTensor(sm_name)) |tm| {
        try validateSidecarMeta(tm, .f32, rows);
        try model_pack.pushPlanSpec(allocator, specs, sm_name, .f32, &.{rows});
    }
    const ics_name = try std.fmt.bufPrint(&sbuf, "{s}.hi2v7_inv_col_scale", .{prefix});
    if (sf.getTensor(ics_name)) |tm| {
        try validateSidecarMeta(tm, .f16, cols);
        try model_pack.pushPlanSpec(allocator, specs, ics_name, .f16, &.{cols});
    }
}

fn writeExpertSidecars(
    sw: *hix2pack.PackStreamWriter,
    sf: *const st.SafetensorsFile,
    prefix: []const u8,
    rows: usize,
    cols: usize,
) !void {
    var sbuf: [320]u8 = undefined;
    const sm_name = try std.fmt.bufPrint(&sbuf, "{s}.hi2v7_scale_mult", .{prefix});
    if (sf.getTensor(sm_name)) |tm| {
        try validateSidecarMeta(tm, .f32, rows);
        const raw = sf.tensorBytes(tm);
        if (raw.len != rows * @sizeOf(f32)) return error.ShapeMismatch;
        try sw.writeNextEntry(sm_name, raw);
    }
    const ics_name = try std.fmt.bufPrint(&sbuf, "{s}.hi2v7_inv_col_scale", .{prefix});
    if (sf.getTensor(ics_name)) |tm| {
        try validateSidecarMeta(tm, .f16, cols);
        const raw = sf.tensorBytes(tm);
        if (raw.len != cols * @sizeOf(u16)) return error.ShapeMismatch;
        try sw.writeNextEntry(ics_name, raw);
    }
}

fn defaultQwen4V7ConfigJson(allocator: std.mem.Allocator, num_layers: u32) ![]u8 {
    return try std.fmt.allocPrint(allocator,
        \\{{
        \\  "architectures": ["Qwen4ExpForConditionalGeneration"],
        \\  "model_type": "qwen4_exp",
        \\  "vocab_size": 248320,
        \\  "hidden_size": 2048,
        \\  "num_hidden_layers": {d},
        \\  "num_experts": 256,
        \\  "num_experts_per_tok": 8,
        \\  "moe_intermediate_size": 512,
        \\  "shared_expert_intermediate_size": 512,
        \\  "hc_count": 4,
        \\  "hc_lowrank": 256,
        \\  "num_attention_heads": 16,
        \\  "num_key_value_heads": 2,
        \\  "head_dim": 256,
        \\  "full_attention_interval": 4,
        \\  "indexer_budget": 2048,
        \\  "indexer_compress_ratio": 4,
        \\  "indexer_head_dim": 128,
        \\  "indexer_kv_heads": 1,
        \\  "indexer_n_heads": 4,
        \\  "linear_conv_kernel_dim": 4,
        \\  "linear_key_head_dim": 128,
        \\  "linear_num_key_heads": 16,
        \\  "linear_num_value_heads": 32,
        \\  "linear_value_head_dim": 128,
        \\  "ple_layer_id": 2,
        \\  "ple_embed_dim": 2048,
        \\  "ple_conv_kernel_size": 4,
        \\  "ngram_size": 3,
        \\  "heads_per_ngram": 8,
        \\  "split_ngram_parts": 128,
        \\  "make_ngram_vocab_size_divisible_by": 512
        \\}}
    , .{num_layers});
}

fn loadConfigForQadRun(allocator: std.mem.Allocator, model_dir: []const u8) !struct { cfg_json: []u8, gen_json: ?[]u8 } {
    const cfg_path = try std.fmt.allocPrint(allocator, "{s}/config.json", .{model_dir});
    defer allocator.free(cfg_path);
    const gen_path = try std.fmt.allocPrint(allocator, "{s}/generation_config.json", .{model_dir});
    defer allocator.free(gen_path);
    const gen_json = readFileAllocPath(allocator, gen_path, 4 * 1024 * 1024) catch null;
    errdefer if (gen_json) |g| allocator.free(g);
    if (readFileAllocPath(allocator, cfg_path, 16 * 1024 * 1024)) |b| {
        return .{ .cfg_json = b, .gen_json = gen_json };
    } else |_| {
        const qad_path = try std.fmt.allocPrint(allocator, "{s}/qad.json", .{model_dir});
        defer allocator.free(qad_path);
        const qbytes = try readFileAllocPath(allocator, qad_path, 16 * 1024 * 1024);
        defer allocator.free(qbytes);
        var parsed = try std.json.parseFromSlice(std.json.Value, allocator, qbytes, .{});
        defer parsed.deinit();
        const nl: u32 = if (parsed.value == .object)
            if (parsed.value.object.get("layers")) |lv| if (lv == .integer and lv.integer > 0) @intCast(lv.integer) else 40 else 40
        else
            40;
        return .{ .cfg_json = try defaultQwen4V7ConfigJson(allocator, nl), .gen_json = gen_json };
    }
}

/// Atomically repacks a `qad_qwen4_run_v1` output directory into a canonical `.hix2pack`
/// with single-slice 64B-aligned `HI2BLOB7` entries (`L{l}.moe.e{e}.{w13,w2}.hi2v7blob`
/// and `plain8` `HI2BLOB7` dense projections).
pub fn packQadQwen4RunAtomic(
    allocator: std.mem.Allocator,
    model_dir: []const u8,
    out_pack_path: []const u8,
    out: anytype,
) !hix2pack.Hix2PackHeader {
    const cfgs = try loadConfigForQadRun(allocator, model_dir);
    defer {
        allocator.free(cfgs.cfg_json);
        if (cfgs.gen_json) |g| allocator.free(g);
    }
    var mc = try model_config.parseConfigJson(allocator, cfgs.cfg_json);
    if (cfgs.gen_json) |gb| mc.applyGenerationConfigJson(allocator, gb);

    const H: usize = @intCast(mc.hidden_size);
    const HC: usize = @intCast(mc.hc_count);
    const HCH: usize = HC * H;
    const R_hc: usize = @intCast(mc.hc_lowrank);
    const vocab_size: usize = @intCast(mc.vocab_size);
    const num_layers: usize = @intCast(mc.num_hidden_layers);
    const n_exp: usize = @intCast(mc.n_routed_experts);
    const inter: usize = @intCast(mc.intermediate_size);
    const sh_inter: usize = @intCast(mc.shared_expert_intermediate_size);
    const h_k: usize = @intCast(mc.linear_num_key_heads);
    const d_k: usize = @intCast(mc.linear_key_head_dim);
    const h_v: usize = @intCast(mc.linear_num_value_heads);
    const d_v: usize = @intCast(mc.linear_value_head_dim);
    const c_gdn: usize = 2 * h_k * d_k + h_v * d_v;
    const vdim: usize = h_v * d_v;
    const h_q: usize = @intCast(mc.num_attention_heads);
    const h_kv: usize = @intCast(mc.num_key_value_heads);
    const D: usize = @intCast(mc.head_dim);
    const i_h: usize = @intCast(mc.indexer_n_heads);
    const i_d: usize = @intCast(mc.indexer_head_dim);

    const ple_path = try std.fmt.allocPrint(allocator, "{s}/ple_static.safetensors", .{model_dir});
    defer allocator.free(ple_path);
    const head_path = try std.fmt.allocPrint(allocator, "{s}/head.safetensors", .{model_dir});
    defer allocator.free(head_path);

    var ple_sf = try st.SafetensorsFile.open(allocator, ple_path);
    defer ple_sf.deinit();
    var head_sf = try st.SafetensorsFile.open(allocator, head_path);
    defer head_sf.deinit();

    var specs = std.ArrayList(model_pack.PlanSpec).empty;
    defer model_pack.deinitPlanSpecs(allocator, &specs);
    const addPlan = model_pack.pushPlanSpec;

    var kbuf: [256]u8 = undefined;
    var nbuf: [256]u8 = undefined;

    // 1. Plan static embedding + final HC + lm_head
    const emb_i8_tm = ple_sf.getTensor("embed.row_i8") orelse return error.MissingPackEntry;
    const emb_rows = emb_i8_tm.shapeSlice()[0];
    try addPlan(allocator, &specs, "embed.row_i8", .i8, &.{ emb_rows, H });
    try addPlan(allocator, &specs, "embed.row_scale", .f16, &.{emb_rows});
    try addPlan(allocator, &specs, "final_hc.norm", .f16, &.{HCH});
    try addPlan(allocator, &specs, "final_hc.down", .f16, &.{ R_hc, HCH });
    try addPlan(allocator, &specs, "final_hc.up", .f16, &.{ HCH, R_hc });
    const lm_tm = head_sf.getTensor("lm_head.weight") orelse return error.MissingPackEntry;
    const lm_rows: u32 = @intCast(lm_tm.shapeSlice()[0]);
    try addPlan(allocator, &specs, "lm_head.hi2v7blob", .u8, &.{measurePlain8BlobBytes(lm_rows, @intCast(H))});

    // 2. Plan per-layer entries by inspecting each layer_{l:02}.safetensors header
    for (0..num_layers) |l| {
        const lpath = try std.fmt.allocPrint(allocator, "{s}/layer_{d:0>2}.safetensors", .{ model_dir, l });
        defer allocator.free(lpath);
        var lsf = try st.SafetensorsFile.openHeaderOnly(allocator, lpath);
        defer lsf.deinit();

        if (mc.isPleLayer(@intCast(l))) {
            const ng_h: usize = @as(usize, @intCast(mc.ngram_size - 1)) * @as(usize, @intCast(mc.heads_per_ngram));
            const ng_e_hd: usize = @intCast(mc.ple_embed_dim / @as(u32, @intCast(ng_h)));
            try addPlan(allocator, &specs, try std.fmt.bufPrint(&nbuf, "L{d}.ple.key_proj", .{l}), .f16, &.{ HCH, H });
            try addPlan(allocator, &specs, try std.fmt.bufPrint(&nbuf, "L{d}.ple.value_proj", .{l}), .f16, &.{ H, H });
            try addPlan(allocator, &specs, try std.fmt.bufPrint(&nbuf, "L{d}.ple.norm_key", .{l}), .f16, &.{HCH});
            try addPlan(allocator, &specs, try std.fmt.bufPrint(&nbuf, "L{d}.ple.norm_query", .{l}), .f16, &.{HCH});
            try addPlan(allocator, &specs, try std.fmt.bufPrint(&nbuf, "L{d}.ple.norm_conv", .{l}), .f16, &.{HCH});
            try addPlan(allocator, &specs, try std.fmt.bufPrint(&nbuf, "L{d}.ple.conv1d", .{l}), .f16, &.{ HCH, @intCast(mc.ple_conv_kernel_size) });
            try addPlan(allocator, &specs, try std.fmt.bufPrint(&nbuf, "L{d}.ple.layer_multipliers", .{l}), .i64, &.{@intCast(mc.ngram_size)});
            try addPlan(allocator, &specs, try std.fmt.bufPrint(&nbuf, "L{d}.ple.ngram_offsets", .{l}), .i64, &.{ng_h});
            try addPlan(allocator, &specs, try std.fmt.bufPrint(&nbuf, "L{d}.ple.ngram_vocab_sizes", .{l}), .i64, &.{ng_h});
            for (0..@as(usize, @intCast(mc.split_ngram_parts))) |s| {
                const st_tm = ple_sf.getTensor(try std.fmt.bufPrint(&kbuf, "L{d}.ple.ngram.s{d}.row_i8", .{ l, s })) orelse return error.MissingPackEntry;
                const sh_rows = st_tm.shapeSlice()[0];
                try addPlan(allocator, &specs, try std.fmt.bufPrint(&nbuf, "L{d}.ple.ngram.s{d}.row_i8", .{ l, s }), .i8, &.{ sh_rows, ng_e_hd });
                try addPlan(allocator, &specs, try std.fmt.bufPrint(&nbuf, "L{d}.ple.ngram.s{d}.row_scale", .{ l, s }), .f16, &.{sh_rows});
            }
        }

        try addPlan(allocator, &specs, try std.fmt.bufPrint(&nbuf, "L{d}.attn_hc.norm", .{l}), .f16, &.{HCH});
        try addPlan(allocator, &specs, try std.fmt.bufPrint(&nbuf, "L{d}.attn_hc.down", .{l}), .f16, &.{ R_hc, HCH });
        try addPlan(allocator, &specs, try std.fmt.bufPrint(&nbuf, "L{d}.attn_hc.up", .{l}), .f16, &.{ HCH, R_hc });
        try addPlan(allocator, &specs, try std.fmt.bufPrint(&nbuf, "L{d}.attn_hc.inj", .{l}), .f16, &.{ HC, HCH });
        try addPlan(allocator, &specs, try std.fmt.bufPrint(&nbuf, "L{d}.mlp_hc.norm", .{l}), .f16, &.{HCH});
        try addPlan(allocator, &specs, try std.fmt.bufPrint(&nbuf, "L{d}.mlp_hc.down", .{l}), .f16, &.{ R_hc, HCH });
        try addPlan(allocator, &specs, try std.fmt.bufPrint(&nbuf, "L{d}.mlp_hc.up", .{l}), .f16, &.{ HCH, R_hc });
        try addPlan(allocator, &specs, try std.fmt.bufPrint(&nbuf, "L{d}.mlp_hc.inj", .{l}), .f16, &.{ HC, HCH });

        if (!mc.isFullAttnLayer(@intCast(l))) {
            try addPlan(allocator, &specs, try std.fmt.bufPrint(&nbuf, "L{d}.gdn.qkv.hi2v7blob", .{l}), .u8, &.{measurePlain8BlobBytes(@intCast(c_gdn), @intCast(H))});
            try addPlan(allocator, &specs, try std.fmt.bufPrint(&nbuf, "L{d}.gdn.z.hi2v7blob", .{l}), .u8, &.{measurePlain8BlobBytes(@intCast(vdim), @intCast(H))});
            try addPlan(allocator, &specs, try std.fmt.bufPrint(&nbuf, "L{d}.gdn.out.hi2v7blob", .{l}), .u8, &.{measurePlain8BlobBytes(@intCast(H), @intCast(vdim))});
            try addPlan(allocator, &specs, try std.fmt.bufPrint(&nbuf, "L{d}.gdn.in_proj_a", .{l}), .f16, &.{ h_v, H });
            try addPlan(allocator, &specs, try std.fmt.bufPrint(&nbuf, "L{d}.gdn.in_proj_b", .{l}), .f16, &.{ h_v, H });
            try addPlan(allocator, &specs, try std.fmt.bufPrint(&nbuf, "L{d}.gdn.conv1d", .{l}), .f16, &.{ c_gdn, @intCast(mc.linear_conv_kernel_dim) });
            try addPlan(allocator, &specs, try std.fmt.bufPrint(&nbuf, "L{d}.gdn.a_log", .{l}), .f32, &.{h_v});
            try addPlan(allocator, &specs, try std.fmt.bufPrint(&nbuf, "L{d}.gdn.dt_bias", .{l}), .f16, &.{h_v});
            try addPlan(allocator, &specs, try std.fmt.bufPrint(&nbuf, "L{d}.gdn.norm", .{l}), .f16, &.{d_v});
        } else {
            try addPlan(allocator, &specs, try std.fmt.bufPrint(&nbuf, "L{d}.qsa.q.hi2v7blob", .{l}), .u8, &.{measurePlain8BlobBytes(@intCast(2 * h_q * D), @intCast(H))});
            try addPlan(allocator, &specs, try std.fmt.bufPrint(&nbuf, "L{d}.qsa.k.hi2v7blob", .{l}), .u8, &.{measurePlain8BlobBytes(@intCast(h_kv * D), @intCast(H))});
            try addPlan(allocator, &specs, try std.fmt.bufPrint(&nbuf, "L{d}.qsa.v.hi2v7blob", .{l}), .u8, &.{measurePlain8BlobBytes(@intCast(h_kv * D), @intCast(H))});
            try addPlan(allocator, &specs, try std.fmt.bufPrint(&nbuf, "L{d}.qsa.o.hi2v7blob", .{l}), .u8, &.{measurePlain8BlobBytes(@intCast(H), @intCast(h_q * D))});
            try addPlan(allocator, &specs, try std.fmt.bufPrint(&nbuf, "L{d}.qsa.q_norm", .{l}), .f16, &.{D});
            try addPlan(allocator, &specs, try std.fmt.bufPrint(&nbuf, "L{d}.qsa.k_norm", .{l}), .f16, &.{D});
            try addPlan(allocator, &specs, try std.fmt.bufPrint(&nbuf, "L{d}.qsa.idx_qk", .{l}), .f16, &.{ (i_h + 1) * i_d, H });
            try addPlan(allocator, &specs, try std.fmt.bufPrint(&nbuf, "L{d}.qsa.idx_q_ln", .{l}), .f16, &.{i_d});
            try addPlan(allocator, &specs, try std.fmt.bufPrint(&nbuf, "L{d}.qsa.idx_k_ln", .{l}), .f16, &.{i_d});
        }

        try addPlan(allocator, &specs, try std.fmt.bufPrint(&nbuf, "L{d}.moe.gate", .{l}), .f16, &.{ n_exp, H });
        try addPlan(allocator, &specs, try std.fmt.bufPrint(&nbuf, "L{d}.moe.sh_gate_w", .{l}), .f16, &.{H});
        try addPlan(allocator, &specs, try std.fmt.bufPrint(&nbuf, "L{d}.moe.sh_gate.hi2v7blob", .{l}), .u8, &.{measurePlain8BlobBytes(@intCast(sh_inter), @intCast(H))});
        try addPlan(allocator, &specs, try std.fmt.bufPrint(&nbuf, "L{d}.moe.sh_up.hi2v7blob", .{l}), .u8, &.{measurePlain8BlobBytes(@intCast(sh_inter), @intCast(H))});
        try addPlan(allocator, &specs, try std.fmt.bufPrint(&nbuf, "L{d}.moe.sh_down.hi2v7blob", .{l}), .u8, &.{measurePlain8BlobBytes(@intCast(H), @intCast(sh_inter))});
        for (0..n_exp) |e| {
            const p13 = try std.fmt.bufPrint(&kbuf, "L{d}.moe.e{d}.w13", .{ l, e });
            const b13 = try measureRepackedExpertBytes(&lsf, p13, @intCast(2 * inter));
            try addPlan(allocator, &specs, try std.fmt.bufPrint(&nbuf, "L{d}.moe.e{d}.w13.hi2v7blob", .{ l, e }), .u8, &.{b13});
            try planExpertSidecars(allocator, &specs, &lsf, p13, 2 * inter, H);
            const p2 = try std.fmt.bufPrint(&kbuf, "L{d}.moe.e{d}.w2", .{ l, e });
            const b2 = try measureRepackedExpertBytes(&lsf, p2, @intCast(H));
            try addPlan(allocator, &specs, try std.fmt.bufPrint(&nbuf, "L{d}.moe.e{d}.w2.hi2v7blob", .{ l, e }), .u8, &.{b2});
            try planExpertSidecars(allocator, &specs, &lsf, p2, H, inter);
        }
    }

    var src_id: [32]u8 = @splat(0);
    std.crypto.hash.sha2.Sha256.hash(cfgs.cfg_json, &src_id, .{});
    try addPlan(allocator, &specs, "meta.config_json", .u8, &.{cfgs.cfg_json.len});
    try addPlan(allocator, &specs, "meta.source_id", .u8, &.{src_id.len});
    if (cfgs.gen_json) |gb| try addPlan(allocator, &specs, "meta.generation_config_json", .u8, &.{gb.len});

    const plan_items = try model_pack.allocPlanItems(allocator, specs.items);
    defer allocator.free(plan_items);
    const meta = hix2pack.ModelMeta{
        .tp_world = 1,
        .tp_rank = 0,
        .hidden_size = @intCast(H),
        .num_layers = @intCast(num_layers),
        .vocab_size = @intCast(vocab_size),
        .n_experts = @intCast(n_exp),
        .intermediate_size = @intCast(inter),
        .flags = hix2pack.PACK_FLAG_ARCH_QWEN4 | hix2pack.PACK_FLAG_SINGLE_COPY_MOE,
    };

    const tmp_path_z = try model_pack.allocTmpPathZ(allocator, out_pack_path);
    defer allocator.free(tmp_path_z);
    var sw = try hix2pack.PackStreamWriter.beginExclusive(allocator, tmp_path_z, meta, plan_items);
    var finished = false;
    errdefer if (!finished) util.common.unlinkZ(tmp_path_z.ptr);
    defer sw.deinit();

    const writeRaw = struct {
        fn go(writer: *hix2pack.PackStreamWriter, sf: *const st.SafetensorsFile, src_k: []const u8, dst_k: []const u8) !void {
            const tm = sf.getTensor(src_k) orelse return error.MissingPackEntry;
            try writer.writeNextEntry(dst_k, sf.tensorBytes(tm));
        }
    }.go;
    const writeF16 = struct {
        fn go(al: std.mem.Allocator, writer: *hix2pack.PackStreamWriter, sf: *const st.SafetensorsFile, src_k: []const u8, dst_k: []const u8) !void {
            const tm = sf.getTensor(src_k) orelse return error.MissingPackEntry;
            const b = try convertTensorToF16Bytes(al, sf, tm);
            defer al.free(b);
            try writer.writeNextEntry(dst_k, b);
        }
    }.go;
    const writeF32 = struct {
        fn go(al: std.mem.Allocator, writer: *hix2pack.PackStreamWriter, sf: *const st.SafetensorsFile, src_k: []const u8, dst_k: []const u8) !void {
            const tm = sf.getTensor(src_k) orelse return error.MissingPackEntry;
            const f = try convertTensorToF32(al, sf, tm);
            defer al.free(f);
            try writer.writeNextEntry(dst_k, std.mem.sliceAsBytes(f));
        }
    }.go;
    const writePlain8 = struct {
        fn go(al: std.mem.Allocator, writer: *hix2pack.PackStreamWriter, sf: *const st.SafetensorsFile, src_k: []const u8, dst_k: []const u8, rows: u32, cols: u32) !void {
            const tm = sf.getTensor(src_k) orelse return error.MissingPackEntry;
            const wf = try convertTensorToF32(al, sf, tm);
            defer al.free(wf);
            const blob = try packDenseF32ToPlain8Hi2V7Blob(al, wf, rows, cols);
            defer al.free(blob);
            try writer.writeNextEntry(dst_k, blob);
        }
    }.go;

    try out.print("[pack-qwen4-hi2v7] streaming {d} entries from qad_qwen4_run_v1 -> {s}\n", .{ specs.items.len, out_pack_path });
    try out.flush();

    try writeRaw(&sw, &ple_sf, "embed.row_i8", "embed.row_i8");
    try writeF16(allocator, &sw, &ple_sf, "embed.row_scale", "embed.row_scale");
    try writeF16(allocator, &sw, &head_sf, "final_hc.norm", "final_hc.norm");
    try writeF16(allocator, &sw, &head_sf, "final_hc.down", "final_hc.down");
    try writeF16(allocator, &sw, &head_sf, "final_hc.up", "final_hc.up");
    try writePlain8(allocator, &sw, &head_sf, "lm_head.weight", "lm_head.hi2v7blob", lm_rows, @intCast(H));

    for (0..num_layers) |l| {
        const lpath = try std.fmt.allocPrint(allocator, "{s}/layer_{d:0>2}.safetensors", .{ model_dir, l });
        defer allocator.free(lpath);
        var lsf = try st.SafetensorsFile.open(allocator, lpath);
        defer lsf.deinit();

        if (mc.isPleLayer(@intCast(l))) {
            try writeF16(allocator, &sw, &lsf, try std.fmt.bufPrint(&kbuf, "model.language_model.layers.{d}.ple.key_proj.weight", .{l}), try std.fmt.bufPrint(&nbuf, "L{d}.ple.key_proj", .{l}));
            try writeF16(allocator, &sw, &lsf, try std.fmt.bufPrint(&kbuf, "model.language_model.layers.{d}.ple.value_proj.weight", .{l}), try std.fmt.bufPrint(&nbuf, "L{d}.ple.value_proj", .{l}));
            try writeF16(allocator, &sw, &lsf, try std.fmt.bufPrint(&kbuf, "model.language_model.layers.{d}.ple.norm_key.weight", .{l}), try std.fmt.bufPrint(&nbuf, "L{d}.ple.norm_key", .{l}));
            try writeF16(allocator, &sw, &lsf, try std.fmt.bufPrint(&kbuf, "model.language_model.layers.{d}.ple.norm_query.weight", .{l}), try std.fmt.bufPrint(&nbuf, "L{d}.ple.norm_query", .{l}));
            try writeF16(allocator, &sw, &lsf, try std.fmt.bufPrint(&kbuf, "model.language_model.layers.{d}.ple.norm_conv.weight", .{l}), try std.fmt.bufPrint(&nbuf, "L{d}.ple.norm_conv", .{l}));
            try writeF16(allocator, &sw, &lsf, try std.fmt.bufPrint(&kbuf, "model.language_model.layers.{d}.ple.conv1d.weight", .{l}), try std.fmt.bufPrint(&nbuf, "L{d}.ple.conv1d", .{l}));
            try writeRaw(&sw, &lsf, try std.fmt.bufPrint(&kbuf, "model.language_model.layers.{d}.ple.ple_embedding.layer_multipliers", .{l}), try std.fmt.bufPrint(&nbuf, "L{d}.ple.layer_multipliers", .{l}));
            try writeRaw(&sw, &lsf, try std.fmt.bufPrint(&kbuf, "model.language_model.layers.{d}.ple.ple_embedding.ngram_heads_offsets", .{l}), try std.fmt.bufPrint(&nbuf, "L{d}.ple.ngram_offsets", .{l}));
            try writeRaw(&sw, &lsf, try std.fmt.bufPrint(&kbuf, "model.language_model.layers.{d}.ple.ple_embedding.ngram_heads_vocab_sizes", .{l}), try std.fmt.bufPrint(&nbuf, "L{d}.ple.ngram_vocab_sizes", .{l}));
            for (0..@as(usize, @intCast(mc.split_ngram_parts))) |s| {
                try writeRaw(&sw, &ple_sf, try std.fmt.bufPrint(&kbuf, "L{d}.ple.ngram.s{d}.row_i8", .{ l, s }), try std.fmt.bufPrint(&nbuf, "L{d}.ple.ngram.s{d}.row_i8", .{ l, s }));
                try writeF16(allocator, &sw, &ple_sf, try std.fmt.bufPrint(&kbuf, "L{d}.ple.ngram.s{d}.row_scale", .{ l, s }), try std.fmt.bufPrint(&nbuf, "L{d}.ple.ngram.s{d}.row_scale", .{ l, s }));
            }
        }

        try writeF16(allocator, &sw, &lsf, try std.fmt.bufPrint(&kbuf, "model.language_model.layers.{d}.attn_hyper_connection.hc_norm.weight", .{l}), try std.fmt.bufPrint(&nbuf, "L{d}.attn_hc.norm", .{l}));
        try writeF16(allocator, &sw, &lsf, try std.fmt.bufPrint(&kbuf, "model.language_model.layers.{d}.attn_hyper_connection.input_mix_weight_down.weight", .{l}), try std.fmt.bufPrint(&nbuf, "L{d}.attn_hc.down", .{l}));
        try writeF16(allocator, &sw, &lsf, try std.fmt.bufPrint(&kbuf, "model.language_model.layers.{d}.attn_hyper_connection.input_mix_weight_up.weight", .{l}), try std.fmt.bufPrint(&nbuf, "L{d}.attn_hc.up", .{l}));
        try writeF16(allocator, &sw, &lsf, try std.fmt.bufPrint(&kbuf, "model.language_model.layers.{d}.attn_hyper_connection.block_inject_weight.weight", .{l}), try std.fmt.bufPrint(&nbuf, "L{d}.attn_hc.inj", .{l}));
        try writeF16(allocator, &sw, &lsf, try std.fmt.bufPrint(&kbuf, "model.language_model.layers.{d}.mlp_hyper_connection.hc_norm.weight", .{l}), try std.fmt.bufPrint(&nbuf, "L{d}.mlp_hc.norm", .{l}));
        try writeF16(allocator, &sw, &lsf, try std.fmt.bufPrint(&kbuf, "model.language_model.layers.{d}.mlp_hyper_connection.input_mix_weight_down.weight", .{l}), try std.fmt.bufPrint(&nbuf, "L{d}.mlp_hc.down", .{l}));
        try writeF16(allocator, &sw, &lsf, try std.fmt.bufPrint(&kbuf, "model.language_model.layers.{d}.mlp_hyper_connection.input_mix_weight_up.weight", .{l}), try std.fmt.bufPrint(&nbuf, "L{d}.mlp_hc.up", .{l}));
        try writeF16(allocator, &sw, &lsf, try std.fmt.bufPrint(&kbuf, "model.language_model.layers.{d}.mlp_hyper_connection.block_inject_weight.weight", .{l}), try std.fmt.bufPrint(&nbuf, "L{d}.mlp_hc.inj", .{l}));

        if (!mc.isFullAttnLayer(@intCast(l))) {
            try writePlain8(allocator, &sw, &lsf, try std.fmt.bufPrint(&kbuf, "model.language_model.layers.{d}.linear_attn.in_proj_qkv.weight", .{l}), try std.fmt.bufPrint(&nbuf, "L{d}.gdn.qkv.hi2v7blob", .{l}), @intCast(c_gdn), @intCast(H));
            try writePlain8(allocator, &sw, &lsf, try std.fmt.bufPrint(&kbuf, "model.language_model.layers.{d}.linear_attn.in_proj_z.weight", .{l}), try std.fmt.bufPrint(&nbuf, "L{d}.gdn.z.hi2v7blob", .{l}), @intCast(vdim), @intCast(H));
            try writePlain8(allocator, &sw, &lsf, try std.fmt.bufPrint(&kbuf, "model.language_model.layers.{d}.linear_attn.out_proj.weight", .{l}), try std.fmt.bufPrint(&nbuf, "L{d}.gdn.out.hi2v7blob", .{l}), @intCast(H), @intCast(vdim));
            try writeF16(allocator, &sw, &lsf, try std.fmt.bufPrint(&kbuf, "model.language_model.layers.{d}.linear_attn.in_proj_a.weight", .{l}), try std.fmt.bufPrint(&nbuf, "L{d}.gdn.in_proj_a", .{l}));
            try writeF16(allocator, &sw, &lsf, try std.fmt.bufPrint(&kbuf, "model.language_model.layers.{d}.linear_attn.in_proj_b.weight", .{l}), try std.fmt.bufPrint(&nbuf, "L{d}.gdn.in_proj_b", .{l}));
            try writeF16(allocator, &sw, &lsf, try std.fmt.bufPrint(&kbuf, "model.language_model.layers.{d}.linear_attn.conv1d.weight", .{l}), try std.fmt.bufPrint(&nbuf, "L{d}.gdn.conv1d", .{l}));
            try writeF32(allocator, &sw, &lsf, try std.fmt.bufPrint(&kbuf, "model.language_model.layers.{d}.linear_attn.A_log", .{l}), try std.fmt.bufPrint(&nbuf, "L{d}.gdn.a_log", .{l}));
            try writeF16(allocator, &sw, &lsf, try std.fmt.bufPrint(&kbuf, "model.language_model.layers.{d}.linear_attn.dt_bias", .{l}), try std.fmt.bufPrint(&nbuf, "L{d}.gdn.dt_bias", .{l}));
            try writeF16(allocator, &sw, &lsf, try std.fmt.bufPrint(&kbuf, "model.language_model.layers.{d}.linear_attn.norm.weight", .{l}), try std.fmt.bufPrint(&nbuf, "L{d}.gdn.norm", .{l}));
        } else {
            try writePlain8(allocator, &sw, &lsf, try std.fmt.bufPrint(&kbuf, "model.language_model.layers.{d}.self_attn.q_proj.weight", .{l}), try std.fmt.bufPrint(&nbuf, "L{d}.qsa.q.hi2v7blob", .{l}), @intCast(2 * h_q * D), @intCast(H));
            try writePlain8(allocator, &sw, &lsf, try std.fmt.bufPrint(&kbuf, "model.language_model.layers.{d}.self_attn.k_proj.weight", .{l}), try std.fmt.bufPrint(&nbuf, "L{d}.qsa.k.hi2v7blob", .{l}), @intCast(h_kv * D), @intCast(H));
            try writePlain8(allocator, &sw, &lsf, try std.fmt.bufPrint(&kbuf, "model.language_model.layers.{d}.self_attn.v_proj.weight", .{l}), try std.fmt.bufPrint(&nbuf, "L{d}.qsa.v.hi2v7blob", .{l}), @intCast(h_kv * D), @intCast(H));
            try writePlain8(allocator, &sw, &lsf, try std.fmt.bufPrint(&kbuf, "model.language_model.layers.{d}.self_attn.o_proj.weight", .{l}), try std.fmt.bufPrint(&nbuf, "L{d}.qsa.o.hi2v7blob", .{l}), @intCast(H), @intCast(h_q * D));
            try writeF16(allocator, &sw, &lsf, try std.fmt.bufPrint(&kbuf, "model.language_model.layers.{d}.self_attn.q_norm.weight", .{l}), try std.fmt.bufPrint(&nbuf, "L{d}.qsa.q_norm", .{l}));
            try writeF16(allocator, &sw, &lsf, try std.fmt.bufPrint(&kbuf, "model.language_model.layers.{d}.self_attn.k_norm.weight", .{l}), try std.fmt.bufPrint(&nbuf, "L{d}.qsa.k_norm", .{l}));
            try writeF16(allocator, &sw, &lsf, try std.fmt.bufPrint(&kbuf, "model.language_model.layers.{d}.self_attn.indexer.index_qk_proj.weight", .{l}), try std.fmt.bufPrint(&nbuf, "L{d}.qsa.idx_qk", .{l}));
            try writeF16(allocator, &sw, &lsf, try std.fmt.bufPrint(&kbuf, "model.language_model.layers.{d}.self_attn.indexer.q_layernorm.weight", .{l}), try std.fmt.bufPrint(&nbuf, "L{d}.qsa.idx_q_ln", .{l}));
            try writeF16(allocator, &sw, &lsf, try std.fmt.bufPrint(&kbuf, "model.language_model.layers.{d}.self_attn.indexer.k_layernorm.weight", .{l}), try std.fmt.bufPrint(&nbuf, "L{d}.qsa.idx_k_ln", .{l}));
        }

        try writeF16(allocator, &sw, &lsf, try std.fmt.bufPrint(&kbuf, "model.language_model.layers.{d}.mlp.gate.weight", .{l}), try std.fmt.bufPrint(&nbuf, "L{d}.moe.gate", .{l}));
        try writeF16(allocator, &sw, &lsf, try std.fmt.bufPrint(&kbuf, "model.language_model.layers.{d}.mlp.shared_expert_gate.weight", .{l}), try std.fmt.bufPrint(&nbuf, "L{d}.moe.sh_gate_w", .{l}));
        try writePlain8(allocator, &sw, &lsf, try std.fmt.bufPrint(&kbuf, "model.language_model.layers.{d}.mlp.shared_expert.gate_proj.weight", .{l}), try std.fmt.bufPrint(&nbuf, "L{d}.moe.sh_gate.hi2v7blob", .{l}), @intCast(sh_inter), @intCast(H));
        try writePlain8(allocator, &sw, &lsf, try std.fmt.bufPrint(&kbuf, "model.language_model.layers.{d}.mlp.shared_expert.up_proj.weight", .{l}), try std.fmt.bufPrint(&nbuf, "L{d}.moe.sh_up.hi2v7blob", .{l}), @intCast(sh_inter), @intCast(H));
        try writePlain8(allocator, &sw, &lsf, try std.fmt.bufPrint(&kbuf, "model.language_model.layers.{d}.mlp.shared_expert.down_proj.weight", .{l}), try std.fmt.bufPrint(&nbuf, "L{d}.moe.sh_down.hi2v7blob", .{l}), @intCast(H), @intCast(sh_inter));
        for (0..n_exp) |e| {
            const p13 = try std.fmt.bufPrint(&kbuf, "L{d}.moe.e{d}.w13", .{ l, e });
            const b13 = try repackHi2V7ExpertFieldsToBlob(allocator, &lsf, p13, @intCast(2 * inter), @intCast(H), false);
            defer allocator.free(b13);
            try sw.writeNextEntry(try std.fmt.bufPrint(&nbuf, "L{d}.moe.e{d}.w13.hi2v7blob", .{ l, e }), b13);
            try writeExpertSidecars(&sw, &lsf, p13, 2 * inter, H);

            const p2 = try std.fmt.bufPrint(&kbuf, "L{d}.moe.e{d}.w2", .{ l, e });
            const b2 = try repackHi2V7ExpertFieldsToBlob(allocator, &lsf, p2, @intCast(H), @intCast(inter), true);
            defer allocator.free(b2);
            try sw.writeNextEntry(try std.fmt.bufPrint(&nbuf, "L{d}.moe.e{d}.w2.hi2v7blob", .{ l, e }), b2);
            try writeExpertSidecars(&sw, &lsf, p2, H, inter);
        }
    }

    try sw.writeNextEntry("meta.config_json", cfgs.cfg_json);
    try sw.writeNextEntry("meta.source_id", &src_id);
    if (cfgs.gen_json) |gb| try sw.writeNextEntry("meta.generation_config_json", gb);

    const hdr = try sw.finish();
    finished = true;
    try model_pack.renameTmpOver(allocator, tmp_path_z, out_pack_path);
    out.print("[PASS] pack_qwen4_hi2v7 ({s}): entries={d} payload={d:.2} GiB sha256_ok=true\n", .{
        out_pack_path,
        hdr.num_entries,
        @as(f64, @floatFromInt(hdr.payload_bytes)) / (1024.0 * 1024.0 * 1024.0),
    }) catch {};
    out.flush() catch {};
    return hdr;
}

test "hi2_v7_pack lossless codec inference, expert repack round-trip, and plain8 conversion" {
    const a = std.testing.allocator;
    const cases = [_]struct { nw: usize, cid: u8 }{
        .{ .nw = 22, .cid = 5 },
        .{ .nw = 24, .cid = 6 },
        .{ .nw = 26, .cid = 17 },
        .{ .nw = 28, .cid = 38 },
        .{ .nw = 30, .cid = 18 },
        .{ .nw = 32, .cid = 9 },
        .{ .nw = 34, .cid = 10 },
        .{ .nw = 64, .cid = 23 },
    };
    for (cases) |tc| {
        try std.testing.expectEqual(tc.cid, try inferHi2V7CidFromNWords(tc.nw));
    }
    try std.testing.expectError(error.UnknownHi2V7TileWords, inferHi2V7CidFromNWords(16));

    // Verify plain8 conversion round-trip & HI2BLOB7 validity.
    const rows: u32 = 128;
    const cols: u32 = 128;
    const wf = try a.alloc(f32, rows * cols);
    defer a.free(wf);
    for (wf, 0..) |*v, i| v.* = @sin(@as(f32, @floatFromInt(i)) * 0.13) * 0.5;
    const p8 = try packDenseF32ToPlain8Hi2V7Blob(a, wf, rows, cols);
    defer a.free(p8);
    const pv = try hi2_v7.parseBlob(p8);
    try std.testing.expectEqual(@as(u8, 23), pv.hdr.uniform_cid);
    try std.testing.expectEqual(@as(u16, 128), pv.hdr.rot_in);
    try std.testing.expectEqual(@as(u16, 1), pv.hdr.rot_out);
    try std.testing.expectEqual(@as(u32, 0), pv.hdr.flags & hi2_v7.BLOB_FLAG_SOA);

    // Build an in-memory safetensors with w13 (cid=38, k_out=4) and w2 (cid=10, rot_out=128, OUTER_SVH).
    const w13_nw: usize = 28; // cid=38
    const w13_codes = try a.alloc(u32, (rows / 16) * (cols / 16) * w13_nw);
    defer a.free(w13_codes);
    for (w13_codes, 0..) |*w, i| w.* = @truncate(i *% 2654435761 +% 17);
    const rs_f16 = try a.alloc(u16, rows);
    defer a.free(rs_f16);
    for (rs_f16, 0..) |*s, i| s.* = @bitCast(@as(f16, @floatCast(0.01 + @as(f32, @floatFromInt(i % 16)) * 0.005)));
    const out_idx = [_]u16{ 1, 5, 33, 99 };
    const out_w = try a.alloc(i8, rows * 4);
    defer a.free(out_w);
    @memset(out_w, 3);
    const out_sc = try a.alloc(u16, rows);
    defer a.free(out_sc);
    @memset(out_sc, @bitCast(@as(f16, 0.25)));

    const w2_nw: usize = 34; // cid=10
    const w2_codes = try a.alloc(u32, (rows / 16) * (cols / 16) * w2_nw);
    defer a.free(w2_codes);
    for (w2_codes, 0..) |*w, i| w.* = @truncate(i *% 40503 +% 9);

    const payload = try std.mem.concat(a, u8, &.{
        std.mem.sliceAsBytes(w13_codes),
        std.mem.sliceAsBytes(rs_f16),
        std.mem.sliceAsBytes(&out_idx),
        std.mem.sliceAsBytes(out_w),
        std.mem.sliceAsBytes(out_sc),
        std.mem.sliceAsBytes(w2_codes),
        std.mem.sliceAsBytes(rs_f16),
    });
    defer a.free(payload);

    var off: usize = 0;
    const o0 = off;
    off += w13_codes.len * 4;
    const o1 = off;
    off += rs_f16.len * 2;
    const o2 = off;
    off += out_idx.len * 2;
    const o3 = off;
    off += out_w.len;
    const o4 = off;
    off += out_sc.len * 2;
    const o5 = off;
    off += w2_codes.len * 4;
    const o6 = off;
    off += rs_f16.len * 2;

    const hdr_json = try std.fmt.allocPrint(
        a,
        "{{\"L0.moe.e0.w13.hi2v7_codes\":{{\"dtype\":\"U32\",\"shape\":[{d}],\"data_offsets\":[{d},{d}]}}," ++
            "\"L0.moe.e0.w13.hi2v7_row_scale\":{{\"dtype\":\"F16\",\"shape\":[{d}],\"data_offsets\":[{d},{d}]}}," ++
            "\"L0.moe.e0.w13.hi2v7_out_idx\":{{\"dtype\":\"U16\",\"shape\":[4],\"data_offsets\":[{d},{d}]}}," ++
            "\"L0.moe.e0.w13.hi2v7_out_w\":{{\"dtype\":\"I8\",\"shape\":[{d},4],\"data_offsets\":[{d},{d}]}}," ++
            "\"L0.moe.e0.w13.hi2v7_out_scale\":{{\"dtype\":\"F16\",\"shape\":[{d}],\"data_offsets\":[{d},{d}]}}," ++
            "\"L0.moe.e0.w2.hi2v7_codes\":{{\"dtype\":\"U32\",\"shape\":[{d}],\"data_offsets\":[{d},{d}]}}," ++
            "\"L0.moe.e0.w2.hi2v7_row_scale\":{{\"dtype\":\"F16\",\"shape\":[{d}],\"data_offsets\":[{d},{d}]}}}}",
        .{ w13_codes.len, o0, o1, rows, o1, o2, o2, o3, rows, o3, o4, rows, o4, o5, w2_codes.len, o5, o6, rows, o6, off },
    );
    defer a.free(hdr_json);
    var st_buf = std.ArrayList(u8).empty;
    defer st_buf.deinit(a);
    var hlen_le: [8]u8 = undefined;
    std.mem.writeInt(u64, &hlen_le, hdr_json.len, .little);
    try st_buf.appendSlice(a, &hlen_le);
    try st_buf.appendSlice(a, hdr_json);
    try st_buf.appendSlice(a, payload);

    var sf = try st.SafetensorsFile.fromSlice(a, st_buf.items);
    defer sf.deinit();

    const b13 = try repackHi2V7ExpertFieldsToBlob(a, &sf, "L0.moe.e0.w13", rows, cols, false);
    defer a.free(b13);
    const v13 = try hi2_v7.parseBlob(b13);
    try std.testing.expectEqual(@as(u8, 38), v13.hdr.uniform_cid);
    try std.testing.expectEqual(@as(u16, 128), v13.hdr.rot_in);
    try std.testing.expectEqual(@as(u16, 1), v13.hdr.rot_out);
    try std.testing.expectEqual(@as(u16, 4), v13.hdr.k_out);
    try std.testing.expectEqual(@as(u32, 0), v13.hdr.flags & hi2_v7.BLOB_FLAG_OUTER_SVH);
    try std.testing.expectApproxEqAbs(@as(f32, @floatCast(@as(f16, @bitCast(rs_f16[3])))), v13.row_scale[3], 1e-7);

    const b2 = try repackHi2V7ExpertFieldsToBlob(a, &sf, "L0.moe.e0.w2", rows, cols, true);
    defer a.free(b2);
    const v2 = try hi2_v7.parseBlob(b2);
    try std.testing.expectEqual(@as(u8, 10), v2.hdr.uniform_cid);
    try std.testing.expectEqual(@as(u16, 128), v2.hdr.rot_in);
    try std.testing.expectEqual(@as(u16, 128), v2.hdr.rot_out);
    try std.testing.expectEqual(@as(u16, 0), v2.hdr.k_out);
    try std.testing.expect((v2.hdr.flags & hi2_v7.BLOB_FLAG_OUTER_SVH) != 0);
}

test "hi2_v7_pack preserves optional hi2v7_scale_mult and hi2v7_inv_col_scale sidecars and validates dtype/shape" {
    const a = std.testing.allocator;
    const rows: usize = 128;
    const cols: usize = 128;
    const sm_vals = try a.alloc(f32, rows);
    defer a.free(sm_vals);
    const ics_vals = try a.alloc(u16, cols);
    defer a.free(ics_vals);
    for (sm_vals, 0..) |*v, i| v.* = 1.0 + @as(f32, @floatFromInt(i)) * 0.01;
    for (ics_vals, 0..) |*v, i| v.* = @bitCast(@as(f16, @floatCast(0.5 + @as(f32, @floatFromInt(i % 8)) * 0.125)));

    const payload = try std.mem.concat(a, u8, &.{
        std.mem.sliceAsBytes(sm_vals),
        std.mem.sliceAsBytes(ics_vals),
    });
    defer a.free(payload);

    const o0: usize = 0;
    const o1: usize = sm_vals.len * 4;
    const o2: usize = o1 + ics_vals.len * 2;
    const hdr_json = try std.fmt.allocPrint(
        a,
        "{{\"L0.moe.e0.w13.hi2v7_scale_mult\":{{\"dtype\":\"F32\",\"shape\":[{d}],\"data_offsets\":[{d},{d}]}}," ++
            "\"L0.moe.e0.w13.hi2v7_inv_col_scale\":{{\"dtype\":\"F16\",\"shape\":[{d}],\"data_offsets\":[{d},{d}]}}}}",
        .{ rows, o0, o1, cols, o1, o2 },
    );
    defer a.free(hdr_json);
    var st_buf = std.ArrayList(u8).empty;
    defer st_buf.deinit(a);
    var hlen_le: [8]u8 = undefined;
    std.mem.writeInt(u64, &hlen_le, hdr_json.len, .little);
    try st_buf.appendSlice(a, &hlen_le);
    try st_buf.appendSlice(a, hdr_json);
    try st_buf.appendSlice(a, payload);

    var sf = try st.SafetensorsFile.fromSlice(a, st_buf.items);
    defer sf.deinit();

    // Verify planning emits exact sibling entries matching loadHi2V7FromPack expectations.
    var specs = std.ArrayList(model_pack.PlanSpec).empty;
    defer model_pack.deinitPlanSpecs(a, &specs);
    try planExpertSidecars(a, &specs, &sf, "L0.moe.e0.w13", rows, cols);
    try std.testing.expectEqual(@as(usize, 2), specs.items.len);
    try std.testing.expectEqualStrings("L0.moe.e0.w13.hi2v7_scale_mult", specs.items[0].name);
    try std.testing.expectEqual(st.DType.f32, specs.items[0].dtype);
    try std.testing.expectEqualStrings("L0.moe.e0.w13.hi2v7_inv_col_scale", specs.items[1].name);
    try std.testing.expectEqual(st.DType.f16, specs.items[1].dtype);

    // Round-trip write into a real .hix2pack and read back byte-exact.
    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();
    const dir_p = try tmp.dir.realPathFileAlloc(std.testing.io, ".", a);
    defer a.free(dir_p);
    const pack_p = try std.fmt.allocPrint(a, "{s}/sidecars.hix2pack", .{dir_p});
    defer a.free(pack_p);

    const items = try model_pack.allocPlanItems(a, specs.items);
    defer a.free(items);
    var sw = try hix2pack.PackStreamWriter.beginExclusive(a, pack_p, .{
        .tp_world = 1,
        .tp_rank = 0,
        .hidden_size = @intCast(cols),
        .num_layers = 1,
        .vocab_size = 128,
        .n_experts = 1,
        .intermediate_size = @intCast(rows / 2),
        .flags = hix2pack.PACK_FLAG_ARCH_QWEN4,
    }, items);
    var sw_open = true;
    defer if (sw_open) sw.deinit();
    try writeExpertSidecars(&sw, &sf, "L0.moe.e0.w13", rows, cols);
    _ = try sw.finish();
    sw.deinit();
    sw_open = false;

    var stream = try hix2pack.Hix2PackStream.open(a, pack_p, false, false);
    defer stream.deinit();
    const got_sm = try stream.readEntryAlloc(a, "L0.moe.e0.w13.hi2v7_scale_mult");
    defer a.free(got_sm);
    const got_ics = try stream.readEntryAlloc(a, "L0.moe.e0.w13.hi2v7_inv_col_scale");
    defer a.free(got_ics);
    try std.testing.expectEqualSlices(u8, std.mem.sliceAsBytes(sm_vals), got_sm);
    try std.testing.expectEqualSlices(u8, std.mem.sliceAsBytes(ics_vals), got_ics);

    // Reject incompatible dtype and wrong shape (fail closed).
    const bad_dtype_hdr = try std.fmt.allocPrint(
        a,
        "{{\"L0.moe.e0.w13.hi2v7_scale_mult\":{{\"dtype\":\"F16\",\"shape\":[{d}],\"data_offsets\":[0,{d}]}}}}",
        .{ rows, rows * 2 },
    );
    defer a.free(bad_dtype_hdr);
    var bad_buf = std.ArrayList(u8).empty;
    defer bad_buf.deinit(a);
    std.mem.writeInt(u64, &hlen_le, bad_dtype_hdr.len, .little);
    try bad_buf.appendSlice(a, &hlen_le);
    try bad_buf.appendSlice(a, bad_dtype_hdr);
    try bad_buf.appendNTimes(a, 0, rows * 2);
    var bad_sf = try st.SafetensorsFile.fromSlice(a, bad_buf.items);
    defer bad_sf.deinit();
    try std.testing.expectError(error.InvalidHi2V7DType, planExpertSidecars(a, &specs, &bad_sf, "L0.moe.e0.w13", rows, cols));
    try std.testing.expectError(error.ShapeMismatch, planExpertSidecars(a, &specs, &sf, "L0.moe.e0.w13", rows + 16, cols));
}
