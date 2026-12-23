// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the hix2 project
//
// Attribution:
//   Loads FITQ v1.x checkpoints (`Morrowmake/fitq` FORMAT.md CC-BY-4.0;
//   codebooks/reference Apache-2.0) directly into Qwen4Weights VRAM arenas.

const std = @import("std");
const abi = @import("abi");
const hal = @import("../../hal/hal.zig");
const arena_mod = @import("../../mem/arena.zig");
const KvPagerMod = @import("../../mem/kv_pager.zig");
const model_config = @import("../../loader/model_config.zig");
const fitq = @import("../../loader/fitq.zig");
const expert_pager = @import("../../mem/expert_pager.zig");
const types = @import("types.zig");
const ngram = @import("ngram.zig");
const util = @import("util").common;
const weights = @import("weights.zig");

const TILE_HW: u32 = 16;

pub const QuantBlobShard = union(enum) {
    full,
    row_shard: struct { row_lo: u32, row_count: u32 },
    row_ranges: []const RowRange,
    k_shard: struct { k_lo: u32, k_slice: u32 },
    split_half_row_shard: struct { half_rows: u32, part_off: u32, part_len: u32 },
    expert_shard: struct { ep_world: u32, ep_rank: u32 },

    pub const RowRange = struct { row_start: u32, row_count: u32 };
};

fn codeToAbiId(code: fitq.CodeType) u32 {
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

fn sliceSignBits(allocator: std.mem.Allocator, src_words: []const u32, ranges: []const QuantBlobShard.RowRange) ![]u32 {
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

const FitqCtx = struct {
    allocator: std.mem.Allocator,
    device: hal.DeviceHAL,
    dev_idx: u32,
    sh: types.Qwen4ShardingPlan,
    mc: model_config.ModelConfig,
    ff: *const fitq.FitqFile,
    arena: *arena_mod.VramArena,
    sign_cache: std.StringHashMap(arena_mod.VramSlice),
    upload_ns: u64 = 0,
    host_embed: bool = false,
    host_embed_buf: ?hal.GpuBuf = null,

    fn uploadSlice(self: *FitqCtx, bytes: []const u8, alignment: usize) !arena_mod.VramSlice {
        const t0 = util.nowNs();
        const sl = try self.arena.allocUpload(self.device, bytes, alignment);
        self.upload_ns += @as(u64, @intCast(@max(@as(i128, 0), util.nowNs() - t0)));
        return sl;
    }

    fn requireFirstRecord(self: *const FitqCtx, candidates: []const []const u8) ![]const u8 {
        for (candidates) |c| {
            if (self.ff.getRecord(c) != null) return c;
        }
        return error.MissingFitqTensor;
    }

    fn layerName(self: *const FitqCtx, buf: []u8, layer_idx: usize, suffix: []const u8) ![]const u8 {
        return std.fmt.bufPrint(buf, "{s}{d}.{s}", .{ self.ff.names.layers, layer_idx, suffix });
    }

    fn decodeToF16Alloc(self: *const FitqCtx, name: []const u8) ![]u16 {
        const vals = try self.ff.decodeMatrixToF32(self.allocator, name);
        defer self.allocator.free(vals);
        const out = try self.allocator.alloc(u16, vals.len);
        for (vals, 0..) |v, i| {
            out[i] = @bitCast(@as(f16, @floatCast(v)));
        }
        return out;
    }

    fn decodeExactOrVectorToF16Alloc(self: *const FitqCtx, name: []const u8) ![]u16 {
        const vals = try self.ff.decodeExactToF32(self.allocator, name);
        defer self.allocator.free(vals);
        const out = try self.allocator.alloc(u16, vals.len);
        for (vals, 0..) |v, i| {
            out[i] = @bitCast(@as(f16, @floatCast(v)));
        }
        return out;
    }

    fn decodeVectorToF16Slice(self: *FitqCtx, name: []const u8, elem_off: usize, elem_count: usize) !arena_mod.VramSlice {
        const f16_vals = try self.decodeExactOrVectorToF16Alloc(name);
        defer self.allocator.free(f16_vals);
        if (elem_off + elem_count > f16_vals.len) return error.ShapeMismatch;
        return try self.uploadSlice(std.mem.sliceAsBytes(f16_vals[elem_off..][0..elem_count]), 128);
    }

    fn uploadExactOrConvertedF16(self: *FitqCtx, name: []const u8) !arena_mod.VramSlice {
        const rec = try self.ff.requireRecord(name);
        const f16_vals = switch (rec.payload) {
            .exact => try self.decodeExactOrVectorToF16Alloc(name),
            .@"packed", .plain8 => try self.decodeToF16Alloc(name),
            else => return error.UnsupportedFitqTensorKind,
        };
        defer self.allocator.free(f16_vals);
        return try self.uploadSlice(std.mem.sliceAsBytes(f16_vals), 128);
    }

    fn uploadExactF32Range(self: *FitqCtx, name: []const u8, elem_off: usize, elem_count: usize) !arena_mod.VramSlice {
        const vals = try self.ff.decodeExactToF32(self.allocator, name);
        defer self.allocator.free(vals);
        if (elem_off + elem_count > vals.len) return error.ShapeMismatch;
        return try self.uploadSlice(std.mem.sliceAsBytes(vals[elem_off..][0..elem_count]), 128);
    }

    fn decodeExactI64Alloc(self: *const FitqCtx, name: []const u8) ![]i64 {
        const rec = try self.ff.requireRecord(name);
        if (rec.payload != .exact) return error.UnexpectedFitqKind;
        const ex = rec.payload.exact;
        if (ex.dtype != .I64) return error.UnexpectedFitqDtype;
        const bytes = self.ff.partBytes(ex.data);
        const n = bytes.len / 8;
        const out = try self.allocator.alloc(i64, n);
        for (0..n) |i| {
            out[i] = std.mem.readInt(i64, bytes[i * 8 ..][0..8], .little);
        }
        return out;
    }

    fn uploadSignIn(self: *FitqCtx, sign_name: ?[]const u8, k_lo: u32, k_slice: u32, rot_in: u32) !u64 {
        if (rot_in <= 1) return 0;
        const sname = sign_name orelse return error.MissingFitqSignIn;
        const srec = try self.ff.requireRecord(sname);
        if (srec.payload != .signs) return error.InvalidFitqSigns;
        const sg = srec.payload.signs;
        if ((k_lo % rot_in) != 0 or (k_slice % rot_in) != 0) return error.UnsupportedFitqTpRotation;
        if (k_lo == 0 and k_slice == sg.n) {
            if (self.sign_cache.get(sname)) |cached| return cached.va;
            const raw_words = self.ff.partBytes(sg.bits);
            const sl = try self.uploadSlice(raw_words, 64);
            try self.sign_cache.put(sname, sl);
            return sl.va;
        }
        const words = try self.ff.partU32Words(sg.bits);
        const sliced = try sliceSignBits(self.allocator, words, &.{.{ .row_start = k_lo, .row_count = k_slice }});
        defer self.allocator.free(sliced);
        const sl = try self.uploadSlice(std.mem.sliceAsBytes(sliced), 64);
        return sl.va;
    }

    fn uploadHcProjectionWithI8(
        self: *FitqCtx,
        kind: enum { down, up },
        name: []const u8,
        want_i8: bool,
    ) !struct { f16_slice: arena_mod.VramSlice, i8_slice: arena_mod.VramSlice, sc_slice: arena_mod.VramSlice } {
        const HC: usize = @intCast(self.mc.hc_count);
        const H: usize = @intCast(self.mc.hidden_size);
        const R_hc: usize = @intCast(self.mc.hc_lowrank);
        const HCH: usize = HC * H;
        const full_f16 = try self.decodeToF16Alloc(name);
        defer self.allocator.free(full_f16);
        const raw = std.mem.sliceAsBytes(full_f16);

        var owned: ?[]u8 = null;
        defer if (owned) |b| self.allocator.free(b);
        var f16_bytes: []const u8 = undefined;
        var n_rows: usize = undefined;
        var k_cols: usize = undefined;
        switch (kind) {
            .down => {
                const R_loc: usize = if (self.sh.hc_sharded) @intCast(self.sh.hc_r_local) else R_hc;
                const row_bytes: usize = HCH * 2;
                const byte_off: usize = if (self.sh.hc_sharded) @as(usize, self.sh.hc_r_off) * row_bytes else 0;
                const byte_len: usize = R_loc * row_bytes;
                if (byte_off + byte_len > raw.len) return error.ShapeMismatch;
                f16_bytes = raw[byte_off..][0..byte_len];
                n_rows = R_loc;
                k_cols = HCH;
            },
            .up => {
                if (raw.len != HC * H * R_hc * 2) return error.ShapeMismatch;
                if (!self.sh.hc_sharded) {
                    f16_bytes = raw;
                    n_rows = HC * H;
                    k_cols = R_hc;
                } else {
                    const H_loc: usize = @intCast(self.sh.hc_h_local);
                    const chunk_bytes: usize = H_loc * R_hc * 2;
                    const src_chan_bytes: usize = H * R_hc * 2;
                    const off_bytes: usize = @as(usize, self.sh.hc_h_off) * R_hc * 2;
                    const dst = try self.allocator.alloc(u8, HC * chunk_bytes);
                    owned = dst;
                    for (0..HC) |c| {
                        @memcpy(dst[c * chunk_bytes ..][0..chunk_bytes], raw[c * src_chan_bytes + off_bytes ..][0..chunk_bytes]);
                    }
                    f16_bytes = dst;
                    n_rows = HC * H_loc;
                    k_cols = R_hc;
                }
            },
        }
        const empty = arena_mod.VramSlice{ .va = 0, .offset = 0, .size = 0 };
        const f16_sl = try self.uploadSlice(f16_bytes, 128);
        if (!want_i8) return .{ .f16_slice = f16_sl, .i8_slice = empty, .sc_slice = empty };

        const i8_buf = try self.allocator.alloc(u8, n_rows * k_cols);
        defer self.allocator.free(i8_buf);
        const sc_buf = try self.allocator.alloc(f32, n_rows);
        defer self.allocator.free(sc_buf);
        const f16_u16 = @as([*]const u16, @ptrCast(@alignCast(f16_bytes.ptr)))[0 .. f16_bytes.len / 2];
        for (0..n_rows) |r| {
            var amax: f32 = 0.0;
            const row = f16_u16[r * k_cols ..][0..k_cols];
            for (row) |h| amax = @max(amax, @abs(fitq.f16ToF32(h)));
            const sc: f32 = if (amax > 0.0) amax / 127.0 else 0.0;
            const inv: f32 = if (amax > 0.0) 127.0 / amax else 0.0;
            sc_buf[r] = sc;
            for (row, 0..) |h, c| {
                const q_i = @as(i32, @intFromFloat(@round(fitq.f16ToF32(h) * inv)));
                const clamped: i8 = @intCast(std.math.clamp(q_i, -127, 127));
                i8_buf[r * k_cols + c] = @bitCast(clamped);
            }
        }
        return .{
            .f16_slice = f16_sl,
            .i8_slice = try self.uploadSlice(i8_buf, 128),
            .sc_slice = try self.uploadSlice(std.mem.sliceAsBytes(sc_buf), 128),
        };
    }

    fn uploadGdnConv1dShard(self: *FitqCtx, name: []const u8, kernel_size: u32) !arena_mod.VramSlice {
        const f16_vals = try self.decodeExactOrVectorToF16Alloc(name);
        defer self.allocator.free(f16_vals);
        const bytes = std.mem.sliceAsBytes(f16_vals);
        if (self.sh.tp_world == 1) return try self.uploadSlice(bytes, 128);
        const row_bytes: usize = @as(usize, kernel_size) * 2;
        const dst = try self.allocator.alloc(u8, @as(usize, self.sh.c_gdn_local) * row_bytes);
        defer self.allocator.free(dst);
        const q_off = @as(usize, self.sh.gdn_q_row_off) * row_bytes;
        const k_off = @as(usize, self.sh.gdn_k_row_off) * row_bytes;
        const v_off = @as(usize, self.sh.gdn_v_row_off) * row_bytes;
        const q_len = @as(usize, self.sh.k_dim_local) * row_bytes;
        const v_len = @as(usize, self.sh.v_dim_local) * row_bytes;
        if (q_off + q_len > bytes.len or k_off + q_len > bytes.len or v_off + v_len > bytes.len) {
            return error.ShapeMismatch;
        }
        @memcpy(dst[0..q_len], bytes[q_off..][0..q_len]);
        @memcpy(dst[q_len..][0..q_len], bytes[k_off..][0..q_len]);
        @memcpy(dst[2 * q_len ..][0..v_len], bytes[v_off..][0..v_len]);
        return try self.uploadSlice(dst, 128);
    }

    fn v5MirrorFromFitqDesc(df: abi.Hix2FitqDesc) abi.Hix2Hi2V5Desc {
        var d5 = std.mem.zeroes(abi.Hix2Hi2V5Desc);
        d5.row_scale_va = df.eff_scale_va;
        d5.r_total = df.r_total;
        d5.k_cols = df.k_cols;
        d5.rot_in = @intCast(df.rot_in);
        d5.rot_out = @intCast(df.rot_out);
        return d5;
    }

    const ResolvedFitqMatrix = struct {
        n_full: u32,
        k_full: u32,
        row_ranges_buf: [8]QuantBlobShard.RowRange,
        row_ranges_len: usize,
        r_out: u32,
        k_lo: u32,
        k_out: u32,
        needs_reencode_plain8: bool,
        code_id: u32,
        w_words: usize,
        unit: f32,
        rot_in: u32,
        rot_out: u32,
        flags: u32,
        sign_in_name: ?[]const u8,
        s_row_span: fitq.PartSpan,
        out_signs_span: ?fitq.PartSpan,
        data_span: fitq.PartSpan,

        fn rowRanges(self: *const ResolvedFitqMatrix) []const QuantBlobShard.RowRange {
            return self.row_ranges_buf[0..self.row_ranges_len];
        }

        fn qdataLen(self: *const ResolvedFitqMatrix) usize {
            if (self.code_id == abi.HIX2_FITQ_CODE_PLAIN8) {
                return @as(usize, self.r_out) * self.k_out;
            }
            return (@as(usize, self.r_out) / 16) * (@as(usize, self.k_out) / 16) * self.w_words * 4;
        }

        fn effScaleLen(self: *const ResolvedFitqMatrix) usize {
            return @as(usize, self.r_out) * 4;
        }

        fn signInLen(self: *const ResolvedFitqMatrix) usize {
            return if (self.rot_in > 1) ((@as(usize, self.k_out) + 31) / 32) * 4 else 0;
        }

        fn outSignsLen(self: *const ResolvedFitqMatrix) usize {
            return if (self.rot_out > 1) ((@as(usize, self.r_out) + 31) / 32) * 4 else 0;
        }

        fn toPagerLayout(self: *const ResolvedFitqMatrix, fixed_sign_in_va: u64, omit_slab_sign_in: bool) expert_pager.FitqSliceLayout {
            return .{
                .r_total = self.r_out,
                .k_cols = self.k_out,
                .code = self.code_id,
                .rot_in = self.rot_in,
                .rot_out = self.rot_out,
                .flags = self.flags,
                .fixed_sign_in_va = fixed_sign_in_va,
                .qdata_len = self.qdataLen(),
                .eff_scale_len = self.effScaleLen(),
                .sign_in_len = if (omit_slab_sign_in) 0 else self.signInLen(),
                .out_signs_len = self.outSignsLen(),
            };
        }
    };

    fn resolveMatrixPlan(rec: *const fitq.TensorRecord, shard: QuantBlobShard) !ResolvedFitqMatrix {
        if (rec.shape.len != 2) return error.InvalidFitqShape;
        const n_full: u32 = @intCast(rec.shape[0]);
        const k_full: u32 = @intCast(rec.shape[1]);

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
        const zero_span = fitq.PartSpan{ .offset = 0, .nbytes = 0 };
        var code_id: u32 = abi.HIX2_FITQ_CODE_PLAIN8;
        var w_words: usize = 0;
        var unit: f32 = 1.0;
        var rot_in: u32 = 1;
        var rot_out: u32 = 1;
        var sign_in_name: ?[]const u8 = null;
        var s_row_span = zero_span;
        var out_signs_span: ?fitq.PartSpan = null;
        var data_span = zero_span;
        var needs_reencode = false;

        switch (rec.payload) {
            .exact => {
                needs_reencode = true;
            },
            .@"packed" => |pk| {
                code_id = codeToAbiId(pk.code);
                w_words = pk.code.spec().w;
                unit = pk.unit;
                rot_in = pk.rot_in;
                rot_out = pk.rot_out;
                sign_in_name = pk.sign_in;
                s_row_span = pk.s_row;
                out_signs_span = pk.out_signs;
                data_span = pk.streams;
            },
            .plain8 => |p8| {
                code_id = abi.HIX2_FITQ_CODE_PLAIN8;
                unit = 1.0;
                rot_in = p8.rot_in;
                rot_out = p8.rot_out;
                sign_in_name = p8.sign_in;
                s_row_span = p8.s_row;
                out_signs_span = p8.out_signs;
                data_span = p8.u8_part;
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
            if (rot_in > 4096 or rot_out > 128 or in_rot_straddle or out_rot_straddle) {
                needs_reencode = true;
                code_id = abi.HIX2_FITQ_CODE_PLAIN8;
                w_words = 0;
                unit = 1.0;
                rot_in = 1;
                rot_out = 1;
                sign_in_name = null;
                out_signs_span = null;
            }
        }

        return .{
            .n_full = n_full,
            .k_full = k_full,
            .row_ranges_buf = row_ranges_buf,
            .row_ranges_len = row_ranges_len,
            .r_out = r_out,
            .k_lo = k_lo,
            .k_out = k_out,
            .needs_reencode_plain8 = needs_reencode,
            .code_id = code_id,
            .w_words = w_words,
            .unit = unit,
            .rot_in = rot_in,
            .rot_out = rot_out,
            .flags = if (rot_out > 1) abi.HIX2_FITQ_FLAG_OUT_ROT else 0,
            .sign_in_name = sign_in_name,
            .s_row_span = s_row_span,
            .out_signs_span = out_signs_span,
            .data_span = data_span,
        };
    }

    fn encodeF32SliceToPlain8Buffers(
        full_f32: []const f32,
        plan: *const ResolvedFitqMatrix,
        q_u8_dst: []u8,
        eff_sc_dst: []u8,
    ) void {
        var row_dst: usize = 0;
        for (plan.rowRanges()) |rg| {
            for (0..rg.row_count) |ri| {
                const r_src = rg.row_start + ri;
                const src_row = full_f32[@as(usize, r_src) * plan.k_full + plan.k_lo ..][0..plan.k_out];
                var amax: f32 = 0.0;
                for (src_row) |v| amax = @max(amax, @abs(v));
                const sc: f32 = if (amax > 0.0) amax / 127.0 else 0.0;
                const inv: f32 = if (amax > 0.0) 127.0 / amax else 0.0;
                std.mem.writeInt(u32, eff_sc_dst[row_dst * 4 ..][0..4], @bitCast(sc), .little);
                const dst_row = q_u8_dst[row_dst * plan.k_out ..][0..plan.k_out];
                for (src_row, 0..) |v, c| {
                    const q_i = @as(i32, @intFromFloat(@round(v * inv)));
                    const clamped: i8 = @intCast(std.math.clamp(q_i, -127, 127));
                    dst_row[c] = @as(u8, @bitCast(clamped)) ^ 0x80;
                }
                row_dst += 1;
            }
        }
    }

    fn fillEffScaleBytes(ff: *const fitq.FitqFile, plan: *const ResolvedFitqMatrix, eff_sc_dst: []u8) !void {
        const srow_u16 = try ff.partU16Slice(plan.s_row_span);
        var rd: usize = 0;
        for (plan.rowRanges()) |rg| {
            for (0..rg.row_count) |ri| {
                const sc: f32 = plan.unit * fitq.f16ToF32(srow_u16[rg.row_start + ri]);
                std.mem.writeInt(u32, eff_sc_dst[rd * 4 ..][0..4], @bitCast(sc), .little);
                rd += 1;
            }
        }
    }

    fn copySignInBytes(
        allocator: std.mem.Allocator,
        ff: *const fitq.FitqFile,
        plan: *const ResolvedFitqMatrix,
        sign_in_dst: []u8,
    ) !void {
        if (plan.rot_in <= 1 or sign_in_dst.len == 0) return;
        const sname = plan.sign_in_name orelse return error.MissingFitqSignIn;
        const srec = try ff.requireRecord(sname);
        if (srec.payload != .signs) return error.InvalidFitqSigns;
        const sg = srec.payload.signs;
        if ((plan.k_lo % plan.rot_in) != 0 or (plan.k_out % plan.rot_in) != 0) return error.UnsupportedFitqTpRotation;
        if (plan.k_lo == 0 and plan.k_out == sg.n) {
            const raw_words = ff.partBytes(sg.bits);
            if (raw_words.len != sign_in_dst.len) return error.InvalidFitqSigns;
            @memcpy(sign_in_dst, raw_words);
            return;
        }
        const words = try ff.partU32Words(sg.bits);
        const sliced = try sliceSignBits(allocator, words, &.{.{ .row_start = plan.k_lo, .row_count = plan.k_out }});
        defer allocator.free(sliced);
        const sl_bytes = std.mem.sliceAsBytes(sliced);
        if (sl_bytes.len != sign_in_dst.len) return error.InvalidFitqSigns;
        @memcpy(sign_in_dst, sl_bytes);
    }

    fn copyOutSignsBytes(
        allocator: std.mem.Allocator,
        ff: *const fitq.FitqFile,
        plan: *const ResolvedFitqMatrix,
        out_signs_dst: []u8,
    ) !void {
        if (plan.rot_out <= 1 or out_signs_dst.len == 0) return;
        const os_span = plan.out_signs_span orelse return error.MissingFitqOutSigns;
        const src_words = try ff.partU32Words(os_span);
        const sliced_os = try sliceSignBits(allocator, src_words, plan.rowRanges());
        defer allocator.free(sliced_os);
        const os_bytes = std.mem.sliceAsBytes(sliced_os);
        if (os_bytes.len != out_signs_dst.len) return error.InvalidFitqSigns;
        @memcpy(out_signs_dst, os_bytes);
    }

    fn copyQdataBytes(
        ff: *const fitq.FitqFile,
        plan: *const ResolvedFitqMatrix,
        qdata_dst: []u8,
    ) !void {
        const src = ff.partBytes(plan.data_span);
        const row_ranges = plan.rowRanges();
        if (plan.code_id == abi.HIX2_FITQ_CODE_PLAIN8) {
            if (plan.k_lo == 0 and plan.k_out == plan.k_full and row_ranges.len == 1 and row_ranges[0].row_start == 0 and row_ranges[0].row_count == plan.n_full) {
                if (src.len != qdata_dst.len) return error.InvalidFitqShape;
                @memcpy(qdata_dst, src);
                return;
            }
            var row_dst: usize = 0;
            for (row_ranges) |rg| {
                for (0..rg.row_count) |ri| {
                    const r_src = rg.row_start + ri;
                    @memcpy(qdata_dst[row_dst * plan.k_out ..][0..plan.k_out], src[@as(usize, r_src) * plan.k_full + plan.k_lo ..][0..plan.k_out]);
                    row_dst += 1;
                }
            }
            return;
        }
        const tile_bytes = plan.w_words * 4;
        const k_tiles_full: usize = plan.k_full / 16;
        const k_tiles_out: usize = plan.k_out / 16;
        const kt_lo: usize = plan.k_lo / 16;
        if (plan.k_lo == 0 and plan.k_out == plan.k_full and row_ranges.len == 1 and row_ranges[0].row_start == 0 and row_ranges[0].row_count == plan.n_full) {
            if (src.len != qdata_dst.len) return error.InvalidFitqShape;
            @memcpy(qdata_dst, src);
            return;
        }
        var rt_dst: usize = 0;
        for (row_ranges) |rg| {
            const rt0 = rg.row_start / 16;
            const rt_cnt = rg.row_count / 16;
            if (plan.k_lo == 0 and plan.k_out == plan.k_full) {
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

    fn copyFitqSliceIntoSlab(
        allocator: std.mem.Allocator,
        ff: *const fitq.FitqFile,
        rec: *const fitq.TensorRecord,
        plan: *const ResolvedFitqMatrix,
        qdata_dst: []u8,
        eff_scale_dst: []u8,
        sign_in_dst: []u8,
        out_signs_dst: []u8,
    ) !void {
        if (plan.needs_reencode_plain8) {
            const full_f32 = try ff.decodeMatrixToF32(allocator, rec.name);
            defer allocator.free(full_f32);
            encodeF32SliceToPlain8Buffers(full_f32, plan, qdata_dst, eff_scale_dst);
            return;
        }
        try fillEffScaleBytes(ff, plan, eff_scale_dst);
        try copySignInBytes(allocator, ff, plan, sign_in_dst);
        try copyOutSignsBytes(allocator, ff, plan, out_signs_dst);
        try copyQdataBytes(ff, plan, qdata_dst);
    }

    fn buildSingleMatrixDesc(
        self: *FitqCtx,
        rec: *const fitq.TensorRecord,
        shard: QuantBlobShard,
    ) !abi.Hix2FitqDesc {
        const plan = try resolveMatrixPlan(rec, shard);
        if (plan.needs_reencode_plain8) {
            const full_f32 = try self.ff.decodeMatrixToF32(self.allocator, rec.name);
            defer self.allocator.free(full_f32);
            const q_u8 = try self.allocator.alloc(u8, plan.qdataLen());
            defer self.allocator.free(q_u8);
            const eff_bytes = try self.allocator.alloc(u8, plan.effScaleLen());
            defer self.allocator.free(eff_bytes);
            encodeF32SliceToPlain8Buffers(full_f32, &plan, q_u8, eff_bytes);
            const q_sl = try self.uploadSlice(q_u8, 64);
            const eff_sl = try self.uploadSlice(eff_bytes, 64);
            return .{
                .qdata_va = q_sl.va,
                .eff_scale_va = eff_sl.va,
                .sign_in_va = 0,
                .out_signs_va = 0,
                .r_total = plan.r_out,
                .k_cols = plan.k_out,
                .code = abi.HIX2_FITQ_CODE_PLAIN8,
                .rot_in = 1,
                .rot_out = 1,
                .flags = 0,
                .pad = .{ 0, 0 },
            };
        }

        const eff_bytes = try self.allocator.alloc(u8, plan.effScaleLen());
        defer self.allocator.free(eff_bytes);
        try fillEffScaleBytes(self.ff, &plan, eff_bytes);
        const eff_sl = try self.uploadSlice(eff_bytes, 64);
        const sign_in_va = try self.uploadSignIn(plan.sign_in_name, plan.k_lo, plan.k_out, plan.rot_in);

        var out_signs_va: u64 = 0;
        if (plan.rot_out > 1) {
            const os_bytes = try self.allocator.alloc(u8, plan.outSignsLen());
            defer self.allocator.free(os_bytes);
            try copyOutSignsBytes(self.allocator, self.ff, &plan, os_bytes);
            const os_sl = try self.uploadSlice(os_bytes, 64);
            out_signs_va = os_sl.va;
        }

        const row_ranges = plan.rowRanges();
        const is_full_contig = (plan.k_lo == 0 and plan.k_out == plan.k_full and row_ranges.len == 1 and row_ranges[0].row_start == 0 and row_ranges[0].row_count == plan.n_full);
        const q_sl = if (is_full_contig)
            try self.uploadSlice(self.ff.partBytes(plan.data_span), 64)
        else blk_q: {
            const q_buf = try self.allocator.alloc(u8, plan.qdataLen());
            defer self.allocator.free(q_buf);
            try copyQdataBytes(self.ff, &plan, q_buf);
            break :blk_q try self.uploadSlice(q_buf, 64);
        };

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
            .pad = .{ 0, 0 },
        };
    }

    fn uploadMatrix(self: *FitqCtx, name: []const u8, exp_rows: u32, exp_cols: u32, exact_rows: bool, shard: QuantBlobShard) !types.V5WeightHandle {
        const rec = try self.ff.requireRecord(name);
        if (rec.shape.len != 2 or rec.shape[1] != exp_cols) return error.InvalidFitqShape;
        if (exact_rows) {
            if (rec.shape[0] != exp_rows) return error.InvalidFitqShape;
        } else {
            if (rec.shape[0] < exp_rows) return error.InvalidFitqShape;
        }
        const d0 = try self.buildSingleMatrixDesc(rec, shard);
        const descs_sl = try self.uploadSlice(std.mem.asBytes(&d0), 64);
        return .{
            .version = .fitq,
            .blob = .{ .va = d0.qdata_va, .offset = 0, .size = 0 },
            .descs = descs_sl,
            .desc0 = v5MirrorFromFitqDesc(d0),
            .fitq_desc0 = d0,
            .fitq_code_mask = @as(u8, 1) << @intCast(d0.code),
            .fitq_has_out_rot = (d0.rot_out > 1),
            .num_slices = 1,
            .needs_pair_quant = false,
        };
    }

    fn initOffloadedExpertsHandle(
        self: *FitqCtx,
        layer_idx: usize,
        is_w13: bool,
        shard: QuantBlobShard,
        layouts: []expert_pager.FitqExpertLayout,
    ) !types.V5WeightHandle {
        const exp_count: u32 = @intCast(layouts.len);
        const host_descs = try self.allocator.alloc(abi.Hix2FitqDesc, exp_count);
        defer self.allocator.free(host_descs);
        const exp_exp_r: u64 = if (is_w13) 2 * @as(u64, self.mc.intermediate_size) else @as(u64, self.mc.hidden_size);
        const exp_exp_c: u64 = if (is_w13) @as(u64, self.mc.hidden_size) else @as(u64, self.mc.intermediate_size);
        var code_mask: u8 = 0;
        var has_out_rot: bool = false;
        var name_buf: [256]u8 = undefined;
        for (0..exp_count) |i| {
            const ename = if (is_w13)
                try std.fmt.bufPrint(&name_buf, "{s}{d}.{s}.{d}.gate_up", .{ self.ff.names.layers, layer_idx, self.ff.names.experts, i })
            else
                try std.fmt.bufPrint(&name_buf, "{s}{d}.{s}.{d}.down", .{ self.ff.names.layers, layer_idx, self.ff.names.experts, i });
            const rec = try self.ff.requireRecord(ename);
            if (rec.shape.len != 2 or rec.shape[0] != exp_exp_r or rec.shape[1] != exp_exp_c) return error.InvalidFitqShape;
            const plan = try resolveMatrixPlan(rec, shard);
            const sign_in_va: u64 = if (is_w13)
                try self.uploadSignIn(plan.sign_in_name, plan.k_lo, plan.k_out, plan.rot_in)
            else
                0;
            if (is_w13 and i > 0 and (plan.rot_in != host_descs[0].rot_in or sign_in_va != host_descs[0].sign_in_va)) {
                std.log.err("fitq layer {d} w13 expert {d} has mismatched rot_in/sign_in ({d}/{x} vs {d}/{x})", .{
                    layer_idx, i, plan.rot_in, sign_in_va, host_descs[0].rot_in, host_descs[0].sign_in_va,
                });
                return error.UnsupportedFitqRotationBlock;
            }
            if (plan.rot_out > 1) has_out_rot = true;
            host_descs[i] = .{
                .qdata_va = 0,
                .eff_scale_va = 0,
                .sign_in_va = sign_in_va,
                .out_signs_va = 0,
                .r_total = plan.r_out,
                .k_cols = plan.k_out,
                .code = plan.code_id,
                .rot_in = plan.rot_in,
                .rot_out = plan.rot_out,
                .flags = plan.flags,
                .pad = .{ 0, 0 },
            };
            code_mask |= @as(u8, 1) << @intCast(plan.code_id);
            if (is_w13) {
                layouts[i].w13 = plan.toPagerLayout(sign_in_va, true);
            } else {
                layouts[i].w2 = plan.toPagerLayout(0, false);
            }
        }
        const descs_sl = try self.uploadSlice(std.mem.sliceAsBytes(host_descs), 64);
        const d0 = host_descs[0];
        return .{
            .version = .fitq,
            .blob = .{ .va = 0, .offset = 0, .size = 0 },
            .descs = descs_sl,
            .desc0 = v5MirrorFromFitqDesc(d0),
            .fitq_desc0 = d0,
            .fitq_code_mask = code_mask,
            .fitq_has_out_rot = has_out_rot,
            .num_slices = exp_count,
            .needs_pair_quant = false,
        };
    }

    fn uploadExperts(
        self: *FitqCtx,
        layer_idx: usize,
        is_w13: bool,
        shard: QuantBlobShard,
    ) !types.V5WeightHandle {
        const total_exp: u32 = self.mc.n_routed_experts;
        var ep_world: u32 = 1;
        var ep_rank: u32 = 0;
        var exp_count: u32 = total_exp;
        if (shard == .expert_shard) {
            const es = shard.expert_shard;
            if (es.ep_world > 1) {
                if ((total_exp % es.ep_world) != 0) return error.InvalidShape;
                ep_world = es.ep_world;
                ep_rank = es.ep_rank;
                exp_count = total_exp / es.ep_world;
            }
        }
        const host_descs = try self.allocator.alloc(abi.Hix2FitqDesc, exp_count);
        defer self.allocator.free(host_descs);
        const exp_exp_r: u64 = if (is_w13) 2 * @as(u64, self.mc.intermediate_size) else @as(u64, self.mc.hidden_size);
        const exp_exp_c: u64 = if (is_w13) @as(u64, self.mc.hidden_size) else @as(u64, self.mc.intermediate_size);
        var code_mask: u8 = 0;
        var has_out_rot: bool = false;
        var name_buf: [256]u8 = undefined;
        for (0..exp_count) |i| {
            const eid: u32 = @as(u32, @intCast(i)) * ep_world + ep_rank;
            const ename = if (is_w13)
                try std.fmt.bufPrint(&name_buf, "{s}{d}.{s}.{d}.gate_up", .{ self.ff.names.layers, layer_idx, self.ff.names.experts, eid })
            else
                try std.fmt.bufPrint(&name_buf, "{s}{d}.{s}.{d}.down", .{ self.ff.names.layers, layer_idx, self.ff.names.experts, eid });
            const rec = try self.ff.requireRecord(ename);
            if (rec.shape.len != 2 or rec.shape[0] != exp_exp_r or rec.shape[1] != exp_exp_c) return error.InvalidFitqShape;
            const df = try self.buildSingleMatrixDesc(rec, shard);
            if (is_w13 and i > 0 and (df.rot_in != host_descs[0].rot_in or df.sign_in_va != host_descs[0].sign_in_va)) {
                std.log.err("fitq layer {d} w13 expert {d} has mismatched rot_in/sign_in ({d}/{x} vs {d}/{x})", .{
                    layer_idx, eid, df.rot_in, df.sign_in_va, host_descs[0].rot_in, host_descs[0].sign_in_va,
                });
                return error.UnsupportedFitqRotationBlock;
            }
            if (df.rot_out > 1) has_out_rot = true;
            host_descs[i] = df;
            code_mask |= @as(u8, 1) << @intCast(df.code);
        }
        const descs_sl = try self.uploadSlice(std.mem.sliceAsBytes(host_descs), 64);
        const d0 = host_descs[0];
        return .{
            .version = .fitq,
            .blob = .{ .va = d0.qdata_va, .offset = 0, .size = 0 },
            .descs = descs_sl,
            .desc0 = v5MirrorFromFitqDesc(d0),
            .fitq_desc0 = d0,
            .fitq_code_mask = code_mask,
            .fitq_has_out_rot = has_out_rot,
            .num_slices = exp_count,
            .needs_pair_quant = false,
        };
    }

    const EmbedSlices = struct { i8_sl: arena_mod.VramSlice, sc_sl: arena_mod.VramSlice };

    fn uploadEmbedBytes(self: *FitqCtx, i8_bytes: []const u8, sc_bytes: []const u8) !EmbedSlices {
        if (!self.host_embed) {
            return .{
                .i8_sl = try self.uploadSlice(i8_bytes, 128),
                .sc_sl = try self.uploadSlice(sc_bytes, 128),
            };
        }
        const i8_aligned = std.mem.alignForward(usize, @max(i8_bytes.len, 64), 128);
        const total_host = std.mem.alignForward(usize, i8_aligned + @max(sc_bytes.len, 64), 4096);
        const hbuf = try self.device.allocMem(self.dev_idx, total_host, .host_pinned);
        errdefer self.device.freeMem(hbuf);
        try self.device.copyH2D(hbuf, 0, i8_bytes);
        try self.device.copyH2D(hbuf, i8_aligned, sc_bytes);
        self.host_embed_buf = hbuf;
        return .{
            .i8_sl = .{ .va = hbuf.va, .offset = 0, .size = i8_bytes.len },
            .sc_sl = .{ .va = hbuf.va + i8_aligned, .offset = i8_aligned, .size = sc_bytes.len },
        };
    }

    fn uploadEmbed(self: *FitqCtx, name: []const u8) !EmbedSlices {
        const rec = try self.ff.requireRecord(name);
        if (rec.shape.len != 2) return error.InvalidFitqShape;
        const rows: usize = @intCast(rec.shape[0]);
        const d: usize = @intCast(rec.shape[1]);
        if (rows < self.mc.vocab_size or d != self.mc.hidden_size) return error.InvalidFitqShape;
        switch (rec.payload) {
            .int8row => |ir| {
                const u8_bytes = self.ff.partBytes(ir.u8_part);
                const i8_buf = try self.allocator.alloc(u8, u8_bytes.len);
                defer self.allocator.free(i8_buf);
                for (u8_bytes, 0..) |b, i| i8_buf[i] = b ^ 0x80;
                return try self.uploadEmbedBytes(i8_buf, self.ff.partBytes(ir.scale));
            },
            else => {
                const f32_all = try self.ff.decodeTableRowsToF32(self.allocator, name, 0, rows);
                defer self.allocator.free(f32_all);
                const i8_buf = try self.allocator.alloc(u8, rows * d);
                defer self.allocator.free(i8_buf);
                const sc_buf = try self.allocator.alloc(u16, rows);
                defer self.allocator.free(sc_buf);
                for (0..rows) |r| {
                    var amax: f32 = 0.0;
                    const row = f32_all[r * d ..][0..d];
                    for (row) |v| amax = @max(amax, @abs(v));
                    const sc: f32 = if (amax > 0.0) amax / 127.0 else 0.0;
                    const inv: f32 = if (amax > 0.0) 127.0 / amax else 0.0;
                    sc_buf[r] = @bitCast(@as(f16, @floatCast(sc)));
                    for (row, 0..) |v, c| {
                        const qi: i32 = @intFromFloat(@round(v * inv));
                        const cl: i8 = @intCast(std.math.clamp(qi, -127, 127));
                        i8_buf[r * d + c] = @bitCast(cl);
                    }
                }
                return try self.uploadEmbedBytes(i8_buf, std.mem.sliceAsBytes(sc_buf));
            },
        }
    }
};

fn isFitqRoutedExpertRecord(ff: *const fitq.FitqFile, rec: *const fitq.TensorRecord) bool {
    if (rec.role == .experts) return true;
    if (std.mem.startsWith(u8, rec.name, ff.names.layers)) {
        const rest = rec.name[ff.names.layers.len..];
        if (std.mem.indexOfScalar(u8, rest, '.')) |dot1| {
            const after_l = rest[dot1 + 1 ..];
            if (std.mem.startsWith(u8, after_l, ff.names.experts)) {
                const after_exp = after_l[ff.names.experts.len..];
                if (after_exp.len > 0 and after_exp[0] == '.' and
                    (std.mem.endsWith(u8, after_exp, ".gate_up") or std.mem.endsWith(u8, after_exp, ".down")))
                {
                    return true;
                }
            }
        }
    }
    return false;
}

fn fitqMoeShardsForLayer(
    mc: *const model_config.ModelConfig,
    sh: types.Qwen4ShardingPlan,
    layer_idx: usize,
) struct { w13: QuantBlobShard, w2: QuantBlobShard } {
    const moe_sh = sh.moeShardForLayer(mc, layer_idx);
    const w13_shard: QuantBlobShard = if (sh.moe_ep)
        .{ .expert_shard = .{ .ep_world = sh.moe_ep_world, .ep_rank = sh.moe_ep_rank } }
    else
        .{ .split_half_row_shard = .{ .half_rows = mc.intermediate_size, .part_off = moe_sh.off, .part_len = moe_sh.len } };
    const w2_shard: QuantBlobShard = if (sh.moe_ep)
        .{ .expert_shard = .{ .ep_world = sh.moe_ep_world, .ep_rank = sh.moe_ep_rank } }
    else
        .{ .k_shard = .{ .k_lo = moe_sh.off, .k_slice = moe_sh.len } };
    return .{ .w13 = w13_shard, .w2 = w2_shard };
}

pub fn measureFitqPageBytesPerLayer(
    allocator: std.mem.Allocator,
    ff: *const fitq.FitqFile,
    mc: *const model_config.ModelConfig,
    sh: types.Qwen4ShardingPlan,
) ![]usize {
    const num_layers: usize = @intCast(mc.num_hidden_layers);
    const n_exp: usize = @intCast(mc.n_routed_experts);
    const pb_per_layer = try allocator.alloc(usize, num_layers);
    errdefer allocator.free(pb_per_layer);
    const layouts = try allocator.alloc(expert_pager.FitqExpertLayout, n_exp);
    defer allocator.free(layouts);

    var nbuf: [256]u8 = undefined;
    for (0..num_layers) |l| {
        const shards = fitqMoeShardsForLayer(mc, sh, l);
        for (0..n_exp) |e| {
            const name13 = try std.fmt.bufPrint(&nbuf, "{s}{d}.{s}.{d}.gate_up", .{ ff.names.layers, l, ff.names.experts, e });
            const rec13 = try ff.requireRecord(name13);
            const plan13 = try FitqCtx.resolveMatrixPlan(rec13, shards.w13);

            const name2 = try std.fmt.bufPrint(&nbuf, "{s}{d}.{s}.{d}.down", .{ ff.names.layers, l, ff.names.experts, e });
            const rec2 = try ff.requireRecord(name2);
            const plan2 = try FitqCtx.resolveMatrixPlan(rec2, shards.w2);

            layouts[e] = .{
                .w13 = plan13.toPagerLayout(0, true),
                .w2 = plan2.toPagerLayout(0, false),
            };
        }
        pb_per_layer[l] = try expert_pager.computeFitqLayerPageBytes(layouts);
    }
    return pb_per_layer;
}

const FitqLayerCopyCtx = struct {
    allocator: std.mem.Allocator,
    ff: *const fitq.FitqFile,
    layer_idx: usize,
    w13_shard: QuantBlobShard,
    w2_shard: QuantBlobShard,

    fn copy(
        ctx_ptr: *const anyopaque,
        eid: usize,
        is_w13: bool,
        qdata_dst: []u8,
        eff_scale_dst: []u8,
        sign_in_dst: []u8,
        out_signs_dst: []u8,
    ) anyerror!void {
        const self: *const @This() = @ptrCast(@alignCast(ctx_ptr));
        var nbuf: [256]u8 = undefined;
        const ename = if (is_w13)
            try std.fmt.bufPrint(&nbuf, "{s}{d}.{s}.{d}.gate_up", .{ self.ff.names.layers, self.layer_idx, self.ff.names.experts, eid })
        else
            try std.fmt.bufPrint(&nbuf, "{s}{d}.{s}.{d}.down", .{ self.ff.names.layers, self.layer_idx, self.ff.names.experts, eid });
        const rec = try self.ff.requireRecord(ename);
        const shard = if (is_w13) self.w13_shard else self.w2_shard;
        const plan = try FitqCtx.resolveMatrixPlan(rec, shard);
        try FitqCtx.copyFitqSliceIntoSlab(
            self.allocator,
            self.ff,
            rec,
            &plan,
            qdata_dst,
            eff_scale_dst,
            sign_in_dst,
            out_signs_dst,
        );
    }
};

fn estimateFitqArenaBytes(ff: *const fitq.FitqFile, mc: *const model_config.ModelConfig, sh: types.Qwen4ShardingPlan, tp_world: u32, offload_moe: bool) u64 {
    var payload_sum: u64 = 0;
    var row_scale_f32_extra: u64 = 0;
    var n_matrices: u64 = 0;
    for (ff.records) |rec| {
        if (rec.is_unknown or ff.isMtpRecord(&rec)) continue;
        if (rec.role == .vision or rec.role == .table) continue;
        const is_exp = isFitqRoutedExpertRecord(ff, &rec);
        if (offload_moe and is_exp) continue;
        var rec_bytes: u64 = 0;
        for (rec.parts) |p| rec_bytes += p.span.nbytes;
        if (rec.payload == .@"packed" and rec.shape.len == 2 and
            (rec.payload.@"packed".rot_in > 4096 or (tp_world > 1 and !sh.moe_ep and is_exp)))
        {
            const exp_bytes = rec.shape[0] * rec.shape[1] + rec.shape[0] * 4;
            payload_sum += @max(rec_bytes, exp_bytes);
        } else {
            payload_sum += rec_bytes;
        }
        if (rec.payload == .@"packed" or rec.payload == .plain8 or (rec.payload == .exact and rec.shape.len == 2)) {
            row_scale_f32_extra += @intCast(rec.shape[0] * 4);
            n_matrices += 1;
        }
    }
    const w: u64 = @max(@as(u64, 1), tp_world);
    const base_tp = (payload_sum + row_scale_f32_extra) / w + payload_sum / 4;
    const hc_bytes = @as(u64, mc.num_hidden_layers) * 2 * @as(u64, mc.hc_count) * @as(u64, mc.hidden_size) * @as(u64, mc.hc_lowrank) * 4;
    const emb_extra = @as(u64, mc.vocab_size) * @as(u64, mc.hidden_size) + @as(u64, mc.vocab_size) * 4;
    const moe_desc_bytes: u64 = if (offload_moe)
        @as(u64, mc.num_hidden_layers) * @as(u64, mc.n_routed_experts) * @sizeOf(abi.Hix2FitqDesc) * 2 +
            @as(u64, mc.num_hidden_layers) * 512
    else
        0;
    return base_tp + hc_bytes + emb_extra + moe_desc_bytes + n_matrices * 256 + 128 * 1024 * 1024;
}

fn openFitqAndLoadConfig(
    allocator: std.mem.Allocator,
    fitq_path: []const u8,
) !struct { ff: fitq.FitqFile, mc: model_config.ModelConfig } {
    var threaded = std.Io.Threaded.init_single_threaded;
    const io = threaded.io();
    var ff = try fitq.FitqFile.open(allocator, io, fitq_path, .{
        .verify_signature = false,
        .verify_weights_sha256 = false,
        .verify_tensor_sha256 = false,
        .verify_pad_and_sign_bits = false,
    });
    errdefer ff.deinit();

    const dir_path = std.fs.path.dirname(fitq_path) orelse ".";
    var mc = (try model_config.loadFromDir(allocator, io, dir_path)) orelse blk: {
        if (ff.model_config_json) |cfg_json| {
            break :blk try model_config.parseConfigJson(allocator, cfg_json);
        }
        return error.MissingConfigJson;
    };
    mc.quant_format = .fitq;
    mc.quant_version = 1;
    return .{ .ff = ff, .mc = mc };
}

pub fn readFitqPageBytesPerLayer(
    allocator: std.mem.Allocator,
    fitq_path: []const u8,
    mc: *const model_config.ModelConfig,
    tp_world: u32,
    tp_rank: u32,
) !?[]usize {
    if (mc.n_routed_experts == 0) return null;
    var opened = try openFitqAndLoadConfig(allocator, fitq_path);
    defer opened.ff.deinit();
    const w: u32 = @max(@as(u32, 1), tp_world);
    const sh_off = try types.Qwen4ShardingPlan.initWithOptions(mc, w, tp_rank, .{
        .allow_hc_shard = true,
        .allow_moe_ep = false,
    });
    return try measureFitqPageBytesPerLayer(allocator, &opened.ff, mc, sh_off);
}

pub fn computeFitqColdRamNoSpillBytes(
    allocator: std.mem.Allocator,
    fitq_path: []const u8,
    mc: *const model_config.ModelConfig,
    tp_world: u32,
    moe_offload_vram_mb: usize,
    min_slots_per_layer: usize,
    non_inclusive: bool,
) !?u64 {
    if (mc.n_routed_experts == 0) return null;
    const w: u32 = @max(@as(u32, 1), tp_world);
    var opened = try openFitqAndLoadConfig(allocator, fitq_path);
    defer opened.ff.deinit();

    var max_cold_bytes: ?u64 = null;
    for (0..w) |r| {
        const sh_off = try types.Qwen4ShardingPlan.initWithOptions(mc, w, @intCast(r), .{
            .allow_hc_shard = true,
            .allow_moe_ep = false,
        });
        const pb_per_layer = try measureFitqPageBytesPerLayer(allocator, &opened.ff, mc, sh_off);
        defer allocator.free(pb_per_layer);
        const rank_cold = try expert_pager.MoeExpertPager.computeColdRamNoSpillBytes(
            allocator,
            pb_per_layer.len,
            @intCast(mc.n_routed_experts),
            pb_per_layer,
            .{
                .vram_budget_mb = moe_offload_vram_mb,
                .min_slots_per_layer = @max(@as(usize, 1), min_slots_per_layer),
                .non_inclusive = non_inclusive,
            },
        );
        max_cold_bytes = if (max_cold_bytes) |cur| @max(cur, rank_cold) else rank_cold;
    }
    return max_cold_bytes;
}

pub fn computeFitqPlannedRamBytes(
    allocator: std.mem.Allocator,
    fitq_path: []const u8,
    mc: *const model_config.ModelConfig,
    tp_world: u32,
    tp_rank: u32,
    pager_cfg: expert_pager.MoeOffloadConfig,
) !u64 {
    if (mc.n_routed_experts == 0) return 0;
    const pb_per_layer = (try readFitqPageBytesPerLayer(allocator, fitq_path, mc, tp_world, tp_rank)) orelse return 0;
    defer allocator.free(pb_per_layer);
    return try expert_pager.MoeExpertPager.computePlannedRamBytes(
        allocator,
        pb_per_layer.len,
        @intCast(mc.n_routed_experts),
        pb_per_layer,
        pager_cfg,
    );
}

pub fn readFitqVramInfo(
    allocator: std.mem.Allocator,
    fitq_path: []const u8,
    tp_world: u32,
) !weights.PackVramInfo {
    var opened = try openFitqAndLoadConfig(allocator, fitq_path);
    defer opened.ff.deinit();
    try weights.validateQwen4LoadInvariants(&opened.mc);
    const w: u32 = @max(@as(u32, 1), tp_world);
    const sh_full = try types.Qwen4ShardingPlan.initWithOptions(&opened.mc, w, 0, .{
        .allow_hc_shard = false,
        .allow_moe_ep = types.Qwen4ShardingPlan.resolveAllowMoeEp(&opened.mc, w),
    });
    const sh_off = try types.Qwen4ShardingPlan.initWithOptions(&opened.mc, w, 0, .{
        .allow_hc_shard = true,
        .allow_moe_ep = false,
    });
    const full_bytes = estimateFitqArenaBytes(&opened.ff, &opened.mc, sh_full, w, false);
    const off_bytes = @min(full_bytes, estimateFitqArenaBytes(&opened.ff, &opened.mc, sh_off, w, true));
    const min_moe_pool_per_slot_bytes: u64 = if (opened.mc.n_routed_experts > 0) blk_min: {
        const pb_per_layer = measureFitqPageBytesPerLayer(allocator, &opened.ff, &opened.mc, sh_off) catch break :blk_min 0;
        defer allocator.free(pb_per_layer);
        var max_pb: u64 = 0;
        for (pb_per_layer) |pb| max_pb = @max(max_pb, pb);
        break :blk_min @as(u64, pb_per_layer.len) * max_pb;
    } else 0;
    const min_moe_top_k: u64 = @max(@as(u64, 1), @min(@as(u64, @intCast(@max(opened.mc.n_routed_experts, 1))), @as(u64, @intCast(opened.mc.allocMoeTopk()))));
    const emb_est_bytes: u64 = @as(u64, opened.mc.vocab_size) * @as(u64, opened.mc.hidden_size) + @as(u64, opened.mc.vocab_size) * 4;
    return .{
        .mc = opened.mc,
        .full_weights_bytes = full_bytes,
        .offloaded_weights_bytes = off_bytes,
        .embed_bytes = emb_est_bytes,
        .min_moe_pool_bytes = min_moe_pool_per_slot_bytes * min_moe_top_k,
        .min_moe_pool_per_slot_bytes = min_moe_pool_per_slot_bytes,
        .has_mtp = false,
    };
}

fn freePleWeights(allocator: std.mem.Allocator, p: *types.LayerPleWeights) void {
    allocator.free(p.layer_multipliers);
    allocator.free(p.ngram_offsets);
    allocator.free(p.ngram_vocab_sizes);
    switch (p.ngram_backing) {
        .ram => |rm| {
            for (rm.i8_allocs) |b| allocator.free(b);
            for (rm.scale_allocs) |b| allocator.free(b);
            allocator.free(rm.i8_allocs);
            allocator.free(rm.scale_allocs);
            allocator.free(rm.views);
        },
        .disk => |d| allocator.free(d),
    }
}

pub fn estimateServingVramFromFitqTp(
    allocator: std.mem.Allocator,
    fitq_path: []const u8,
    max_seq: u32,
    max_chunk: u32,
    moe_offload_vram_mb: usize,
    kv_mode: KvPagerMod.KvCacheMode,
    tp_world: u32,
) !types.Qwen4VramEstimate {
    var opened = try openFitqAndLoadConfig(allocator, fitq_path);
    defer opened.ff.deinit();
    try weights.validateQwen4LoadInvariants(&opened.mc);
    const w: u32 = @max(@as(u32, 1), tp_world);
    const offload_moe = (moe_offload_vram_mb > 0);
    const sh = try types.Qwen4ShardingPlan.initWithOptions(&opened.mc, w, 0, .{
        .allow_hc_shard = offload_moe,
        .allow_moe_ep = (!offload_moe) and types.Qwen4ShardingPlan.resolveAllowMoeEp(&opened.mc, w),
    });
    const w_bytes = estimateFitqArenaBytes(&opened.ff, &opened.mc, sh, w, offload_moe) +
        (if (offload_moe) @as(u64, moe_offload_vram_mb) * 1024 * 1024 else 0);
    return try weights.estimateServingVramFromConfig(&opened.mc, w_bytes, max_seq, max_chunk, kv_mode, w, false);
}

pub fn buildFitqMoeOffloadConfig(
    dev_idx: u32,
    mem_kind: hal.MemKind,
    cfg: types.Qwen4EngineConfig,
    min_slots_per_layer: usize,
) expert_pager.MoeOffloadConfig {
    return .{
        .dev_idx = dev_idx,
        .vram_kind = mem_kind,
        .vram_budget_mb = cfg.moe_offload_vram_mb,
        .ram_budget_mb = cfg.moe_offload_ram_mb,
        .vram_slots_per_layer = cfg.moe_offload_vram_slots_per_layer,
        .ram_slots_per_layer = cfg.moe_offload_ram_slots_per_layer,
        .disk_path = cfg.moe_offload_disk_path,
        .ssd_cache_dir = cfg.moe_ssd_cache_dir,
        .ssd_offload = cfg.moe_ssd_offload,
        .min_slots_per_layer = min_slots_per_layer,
        .lookahead_stage_disk = false,
    };
}

pub fn initFromFitqShardedEx(
    allocator: std.mem.Allocator,
    device: hal.DeviceHAL,
    dev_idx: u32,
    mem_kind: hal.MemKind,
    fitq_path: []const u8,
    cfg: types.Qwen4EngineConfig,
    tp_world: u32,
    tp_rank: u32,
) !weights.Qwen4Weights {
    const t_total0 = util.nowNs();
    const t_open0 = util.nowNs();
    var threaded = std.Io.Threaded.init_single_threaded;
    const io = threaded.io();
    const skip_tsha = if (std.c.getenv("HIX2_FITQ_VERIFY_SHA256")) |v|
        std.mem.eql(u8, std.mem.sliceTo(v, 0), "0")
    else
        false;
    const verify_tsha = (tp_rank == 0) and !skip_tsha;
    var ff = try fitq.FitqFile.open(allocator, io, fitq_path, .{
        .verify_signature = (tp_rank == 0),
        .verify_weights_sha256 = (tp_rank == 0),
        .verify_part_gaps = (tp_rank == 0),
        .verify_tensor_sha256 = verify_tsha,
        .verify_pad_and_sign_bits = false,
    });
    defer ff.deinit();

    const dir_path = std.fs.path.dirname(fitq_path) orelse ".";
    if (tp_rank == 0 and ff.source_files.len > 0) {
        try ff.verifySourceFiles(io, dir_path, &.{ "config.json", "tokenizer.json", "tokenizer_config.json", "generation_config.json" });
    }
    var mc = (try model_config.loadFromDir(allocator, io, dir_path)) orelse blk: {
        if (ff.model_config_json) |cfg_json| {
            break :blk try model_config.parseConfigJson(allocator, cfg_json);
        }
        return error.MissingConfigJson;
    };
    mc.quant_format = .fitq;
    mc.quant_version = 1;
    try weights.validateQwen4LoadInvariants(&mc);
    mc.moe_topk_override = cfg.moe_topk_override;
    mc.moe_token_alpha = cfg.moe_token_alpha;
    try mc.validateMoeTopkOverride();

    const offload_moe = cfg.moeOffloadEnabled();
    if (cfg.ple_storage == .disk) return error.UnsupportedQuantMethod;
    if (cfg.mtp_model_path != null or cfg.speculator_mode == .mtp) return error.UnsupportedQuantMethod;
    const allow_moe_ep = (!offload_moe) and types.Qwen4ShardingPlan.resolveAllowMoeEp(&mc, tp_world);
    const allow_hc_shard = cfg.hc_sharded_opt orelse offload_moe;
    const sh = try types.Qwen4ShardingPlan.initWithOptions(&mc, tp_world, tp_rank, .{
        .allow_hc_shard = allow_hc_shard,
        .allow_moe_ep = allow_moe_ep,
    });
    if (tp_rank == 0 and tp_world > 1) {
        std.log.info(
            "qwen4 tp sharding: world={d} moe_ep={} ep_experts={d}/{d} inter_local={d} hc_sharded={}",
            .{ tp_world, sh.moe_ep, sh.n_routed_experts_local, mc.n_routed_experts, sh.inter_local, sh.hc_sharded },
        );
    }

    const num_layers: usize = @intCast(mc.num_hidden_layers);
    const pb_per_layer: ?[]usize = if (offload_moe)
        try measureFitqPageBytesPerLayer(allocator, &ff, &mc, sh)
    else
        null;
    defer if (pb_per_layer) |pb| allocator.free(pb);

    const pager_cfg_plan = buildFitqMoeOffloadConfig(
        dev_idx,
        mem_kind,
        cfg,
        @max(@as(usize, 1), @as(usize, @intCast(mc.allocMoeTopk()))),
    );
    const moe_planned_ram_bytes: u64 = if (pb_per_layer) |pb|
        try expert_pager.MoeExpertPager.computePlannedRamBytes(
            allocator,
            num_layers,
            @intCast(mc.n_routed_experts),
            pb,
            pager_cfg_plan,
        )
    else
        0;
    var ple_total_bytes_est: u64 = 0;
    if (tp_rank == 0) {
        for (ff.records) |rec| {
            if (std.mem.indexOf(u8, rec.name, ".ple.ple_embedding.ngram_embedding.shard_") != null) {
                if (rec.payload == .int8row) {
                    ple_total_bytes_est += ff.partBytes(rec.payload.int8row.u8_part).len + ff.partBytes(rec.payload.int8row.scale).len;
                } else if (rec.shape.len == 2) {
                    ple_total_bytes_est += rec.shape[0] * (rec.shape[1] + 2);
                }
            }
        }
    }
    const ple_reserved_ram_bytes: u64 =
        moe_planned_ram_bytes +
        @as(u64, cfg.kv_offload_ram_mb) * 1024 * 1024 +
        (if (offload_moe and cfg.moe_offload_disk_path != null) @as(u64, 4) * 1024 * 1024 * 1024 else 0);
    const ple_mode_est = ngram.resolvePleStorageModeEx(cfg.ple_storage, ple_total_bytes_est, ple_reserved_ram_bytes);
    if (tp_rank == 0 and cfg.ple_storage == .auto and ple_total_bytes_est > 0 and ple_mode_est == .disk) {
        std.log.warn(
            "fitq_loader: ple_storage=auto resolved to disk (ple_mib={d} reserved_mib={d}), but FITQ disk PLE is not supported; keeping PLE in RAM",
            .{ ple_total_bytes_est / (1024 * 1024), ple_reserved_ram_bytes / (1024 * 1024) },
        );
    }

    const emb_fitq_bytes: u64 = if (cfg.host_embed)
        @as(u64, mc.vocab_size) * @as(u64, mc.hidden_size) + @as(u64, mc.vocab_size) * 4
    else
        0;
    const vram_bytes = estimateFitqArenaBytes(&ff, &mc, sh, tp_world, offload_moe) -| emb_fitq_bytes;
    var weights_arena = try arena_mod.VramArena.init(device, dev_idx, vram_bytes, mem_kind);
    errdefer weights_arena.deinit(device);

    var q_copy: ?hal.QueueHandle = null;
    var ep_opt: ?expert_pager.MoeExpertPager = null;
    errdefer {
        if (ep_opt) |*ep| ep.deinit();
        if (q_copy) |qc| device.destroyQueue(qc);
    }
    if (pb_per_layer) |pb| {
        const qc = try device.createQueue(dev_idx, .normal);
        q_copy = qc;
        ep_opt = try expert_pager.MoeExpertPager.initStaged(
            allocator,
            device,
            qc,
            num_layers,
            @intCast(mc.n_routed_experts),
            pb,
            pager_cfg_plan,
        );
    }

    const layer_layouts: []expert_pager.FitqExpertLayout = if (offload_moe)
        try allocator.alloc(expert_pager.FitqExpertLayout, @intCast(mc.n_routed_experts))
    else
        &.{};
    defer if (layer_layouts.len > 0) allocator.free(layer_layouts);

    const layers = try allocator.alloc(types.LayerWeights, num_layers);
    errdefer allocator.free(layers);

    var ctx = FitqCtx{
        .allocator = allocator,
        .device = device,
        .dev_idx = dev_idx,
        .sh = sh,
        .mc = mc,
        .ff = &ff,
        .arena = &weights_arena,
        .sign_cache = std.StringHashMap(arena_mod.VramSlice).init(allocator),
        .host_embed = cfg.host_embed,
    };
    defer ctx.sign_cache.deinit();
    errdefer if (ctx.host_embed_buf) |hb| device.freeMem(hb);

    const emb = try ctx.uploadEmbed(ff.names.embedding);
    const f_norm_name = try ctx.requireFirstRecord(&.{
        "model.language_model.hyper_connection_mixer.hc_norm.weight",
        "model.language_model.norm.weight",
        "model.norm.weight",
        "final_hc.norm",
    });
    const f_down_name = try ctx.requireFirstRecord(&.{
        "model.language_model.hyper_connection_mixer.input_mix_weight_down.weight",
        "final_hc.down",
    });
    const f_up_name = try ctx.requireFirstRecord(&.{
        "model.language_model.hyper_connection_mixer.input_mix_weight_up.weight",
        "final_hc.up",
    });
    const final_hc_norm = try ctx.uploadExactOrConvertedF16(f_norm_name);
    const final_hc_down = (try ctx.uploadHcProjectionWithI8(.down, f_down_name, false)).f16_slice;
    const final_hc_up = (try ctx.uploadHcProjectionWithI8(.up, f_up_name, false)).f16_slice;

    const lm_head = try ctx.uploadMatrix(ff.names.head, mc.vocab_size, mc.hidden_size, false, .{
        .row_shard = .{ .row_lo = sh.lm_block_lo * 64, .row_count = sh.vocab_local },
    });

    var num_ple_layers: usize = 0;
    var ple_total_bytes: u64 = 0;
    var num_gdn_layers: usize = 0;
    var num_qsa_layers: usize = 0;
    var loaded_layers: usize = 0;
    errdefer {
        for (layers[0..loaded_layers]) |*lw| {
            if (lw.ple) |*p| freePleWeights(allocator, p);
        }
    }

    const H: usize = @intCast(mc.hidden_size);
    const n_parts: usize = @intCast(mc.split_ngram_parts);
    var nbuf: [256]u8 = undefined;

    for (0..num_layers) |l| {
        var lw: types.LayerWeights = undefined;
        lw.ple = null;
        lw.ple_idx = 0;
        var layer_committed = false;
        errdefer if (!layer_committed) {
            if (lw.ple) |*p| freePleWeights(allocator, p);
        };

        if (mc.isPleLayer(@intCast(l))) {
            var ple_owned = false;
            const mults = try ctx.decodeExactI64Alloc(try ctx.layerName(&nbuf, l, "ple.ple_embedding.layer_multipliers"));
            errdefer if (!ple_owned) allocator.free(mults);
            const offs = try ctx.decodeExactI64Alloc(try ctx.layerName(&nbuf, l, "ple.ple_embedding.ngram_heads_offsets"));
            errdefer if (!ple_owned) allocator.free(offs);
            const vszs = try ctx.decodeExactI64Alloc(try ctx.layerName(&nbuf, l, "ple.ple_embedding.ngram_heads_vocab_sizes"));
            errdefer if (!ple_owned) allocator.free(vszs);

            if (offs.len == 0 or vszs.len != offs.len) return error.InvalidFitqShape;
            for (vszs) |vs| {
                if (vs <= 0) return error.InvalidFitqShape;
            }
            const head_dim: u32 = if (mults.len > 0) mc.ple_embed_dim / @as(u32, @intCast(offs.len)) else 128;
            const spec = ngram.computeTableSpec(vszs, @intCast(n_parts), mc.make_ngram_vocab_size_divisible_by, head_dim);

            var views = try allocator.alloc(ngram.ShardInt8View, if (tp_rank > 0) 0 else n_parts);
            errdefer if (!ple_owned) allocator.free(views);
            var i8_allocs = try allocator.alloc([]align(64) u8, if (tp_rank > 0) 0 else n_parts);
            errdefer if (!ple_owned) allocator.free(i8_allocs);
            var sc_allocs = try allocator.alloc([]align(64) u8, if (tp_rank > 0) 0 else n_parts);
            errdefer if (!ple_owned) allocator.free(sc_allocs);

            var loaded_sh: usize = 0;
            errdefer if (!ple_owned) {
                for (0..loaded_sh) |si| {
                    allocator.free(i8_allocs[si]);
                    allocator.free(sc_allocs[si]);
                }
            };
            if (tp_rank == 0) {
                for (0..n_parts) |s| {
                    const sname = try std.fmt.bufPrint(&nbuf, "{s}{d}.ple.ple_embedding.ngram_embedding.shard_{d}.weight", .{ ff.names.layers, l, s });
                    const srec = try ff.requireRecord(sname);
                    if (srec.shape.len != 2 or srec.shape[0] == 0 or srec.shape[1] != head_dim) return error.InvalidFitqShape;
                    const rows: usize = @intCast(srec.shape[0]);
                    const i8_buf = try allocator.alignedAlloc(u8, .fromByteUnits(64), rows * head_dim);
                    errdefer allocator.free(i8_buf);
                    const sc_buf = try allocator.alignedAlloc(u8, .fromByteUnits(64), rows * 2);
                    errdefer allocator.free(sc_buf);

                    if (srec.payload == .int8row) {
                        const ir = srec.payload.int8row;
                        const u8_src = ff.partBytes(ir.u8_part);
                        for (u8_src, 0..) |b, idx| i8_buf[idx] = b ^ 0x80;
                        @memcpy(sc_buf, ff.partBytes(ir.scale));
                    } else {
                        const f32_rows = try ff.decodeTableRowsToF32(allocator, sname, 0, rows);
                        defer allocator.free(f32_rows);
                        const sc_u16 = @as([*]u16, @ptrCast(@alignCast(sc_buf.ptr)))[0..rows];
                        for (0..rows) |r| {
                            var amax: f32 = 0.0;
                            const row = f32_rows[r * head_dim ..][0..head_dim];
                            for (row) |v| amax = @max(amax, @abs(v));
                            const sc: f32 = if (amax > 0.0) amax / 127.0 else 0.0;
                            const inv: f32 = if (amax > 0.0) 127.0 / amax else 0.0;
                            sc_u16[r] = @bitCast(@as(f16, @floatCast(sc)));
                            for (row, 0..) |v, c| {
                                const cl: i8 = @intCast(std.math.clamp(@as(i32, @intFromFloat(@round(v * inv))), -127, 127));
                                i8_buf[r * head_dim + c] = @bitCast(cl);
                            }
                        }
                    }
                    i8_allocs[s] = i8_buf;
                    sc_allocs[s] = sc_buf;
                    loaded_sh = s + 1;
                    ple_total_bytes += i8_buf.len + sc_buf.len;
                    views[s] = .{
                        .rows = rows,
                        .row_i8 = @as([*]const i8, @ptrCast(i8_buf.ptr))[0..i8_buf.len],
                        .row_scale_f16 = @as([*]const u16, @ptrCast(@alignCast(sc_buf.ptr)))[0..rows],
                    };
                }
            }

            lw.ple = .{
                .key_proj = try ctx.uploadExactOrConvertedF16(try ctx.layerName(&nbuf, l, "ple.key_proj.weight")),
                .value_proj = try ctx.uploadExactOrConvertedF16(try ctx.layerName(&nbuf, l, "ple.value_proj.weight")),
                .norm_key = try ctx.uploadExactOrConvertedF16(try ctx.layerName(&nbuf, l, "ple.norm_key.weight")),
                .norm_query = try ctx.uploadExactOrConvertedF16(try ctx.layerName(&nbuf, l, "ple.norm_query.weight")),
                .norm_conv = try ctx.uploadExactOrConvertedF16(try ctx.layerName(&nbuf, l, "ple.norm_conv.weight")),
                .conv1d = try ctx.uploadExactOrConvertedF16(try ctx.layerName(&nbuf, l, "ple.conv1d.weight")),
                .layer_multipliers = mults,
                .ngram_offsets = offs,
                .ngram_vocab_sizes = vszs,
                .ngram_spec = spec,
                .ngram_backing = .{ .ram = .{ .views = views, .i8_allocs = i8_allocs, .scale_allocs = sc_allocs } },
            };
            ple_owned = true;
            lw.ple_idx = num_ple_layers;
            num_ple_layers += 1;
        }

        const attn_hc_down = try ctx.uploadHcProjectionWithI8(.down, try ctx.layerName(&nbuf, l, "attn_hyper_connection.input_mix_weight_down.weight"), true);
        const attn_hc_up = try ctx.uploadHcProjectionWithI8(.up, try ctx.layerName(&nbuf, l, "attn_hyper_connection.input_mix_weight_up.weight"), true);
        lw.attn_hc = .{
            .norm = try ctx.uploadExactOrConvertedF16(try ctx.layerName(&nbuf, l, "attn_hyper_connection.hc_norm.weight")),
            .down = attn_hc_down.f16_slice,
            .down_i8 = attn_hc_down.i8_slice,
            .down_sc = attn_hc_down.sc_slice,
            .up = attn_hc_up.f16_slice,
            .up_i8 = attn_hc_up.i8_slice,
            .up_sc = attn_hc_up.sc_slice,
            .inj = try ctx.uploadExactOrConvertedF16(try ctx.layerName(&nbuf, l, "attn_hyper_connection.block_inject_weight.weight")),
        };

        const mlp_hc_down = try ctx.uploadHcProjectionWithI8(.down, try ctx.layerName(&nbuf, l, "mlp_hyper_connection.input_mix_weight_down.weight"), true);
        const mlp_hc_up = try ctx.uploadHcProjectionWithI8(.up, try ctx.layerName(&nbuf, l, "mlp_hyper_connection.input_mix_weight_up.weight"), true);
        lw.mlp_hc = .{
            .norm = try ctx.uploadExactOrConvertedF16(try ctx.layerName(&nbuf, l, "mlp_hyper_connection.hc_norm.weight")),
            .down = mlp_hc_down.f16_slice,
            .down_i8 = mlp_hc_down.i8_slice,
            .down_sc = mlp_hc_down.sc_slice,
            .up = mlp_hc_up.f16_slice,
            .up_i8 = mlp_hc_up.i8_slice,
            .up_sc = mlp_hc_up.sc_slice,
            .inj = try ctx.uploadExactOrConvertedF16(try ctx.layerName(&nbuf, l, "mlp_hyper_connection.block_inject_weight.weight")),
        };

        if (!mc.isFullAttnLayer(@intCast(l))) {
            const gdn_k_dim = mc.linear_num_key_heads * mc.linear_key_head_dim;
            const gdn_v_dim = mc.linear_num_value_heads * mc.linear_value_head_dim;
            const qkv_ranges = [_]QuantBlobShard.RowRange{
                .{ .row_start = sh.gdn_q_row_off, .row_count = sh.k_dim_local },
                .{ .row_start = sh.gdn_k_row_off, .row_count = sh.k_dim_local },
                .{ .row_start = sh.gdn_v_row_off, .row_count = sh.v_dim_local },
            };
            const hv_off: usize = sh.gdn_hv_lo;
            const hv_loc: usize = sh.h_v_local;
            lw.attn = .{ .gdn = .{
                .qkv = try ctx.uploadMatrix(try ctx.layerName(&nbuf, l, "linear_attn.in_proj_qkv.weight"), 2 * gdn_k_dim + gdn_v_dim, mc.hidden_size, true, .{ .row_ranges = &qkv_ranges }),
                .z = try ctx.uploadMatrix(try ctx.layerName(&nbuf, l, "linear_attn.in_proj_z.weight"), gdn_v_dim, mc.hidden_size, true, .{ .row_shard = .{ .row_lo = sh.gdn_z_row_off, .row_count = sh.v_dim_local } }),
                .out = try ctx.uploadMatrix(try ctx.layerName(&nbuf, l, "linear_attn.out_proj.weight"), mc.hidden_size, gdn_v_dim, true, .{ .k_shard = .{ .k_lo = sh.gdn_out_k_lo, .k_slice = sh.v_dim_local } }),
                .in_proj_a = try ctx.decodeVectorToF16Slice(try ctx.layerName(&nbuf, l, "linear_attn.in_proj_a.weight"), hv_off * H, hv_loc * H),
                .in_proj_b = try ctx.decodeVectorToF16Slice(try ctx.layerName(&nbuf, l, "linear_attn.in_proj_b.weight"), hv_off * H, hv_loc * H),
                .conv1d = try ctx.uploadGdnConv1dShard(try ctx.layerName(&nbuf, l, "linear_attn.conv1d.weight"), mc.linear_conv_kernel_dim),
                .a_log = try ctx.uploadExactF32Range(try ctx.layerName(&nbuf, l, "linear_attn.A_log"), hv_off, hv_loc),
                .dt_bias = try ctx.decodeVectorToF16Slice(try ctx.layerName(&nbuf, l, "linear_attn.dt_bias"), hv_off, hv_loc),
                .norm = try ctx.uploadExactOrConvertedF16(try ctx.layerName(&nbuf, l, "linear_attn.norm.weight")),
            } };
            lw.sub_idx = num_gdn_layers;
            num_gdn_layers += 1;
        } else {
            const qsa_q_rows = 2 * mc.num_attention_heads * mc.head_dim;
            const qsa_kv_rows = mc.num_key_value_heads * mc.head_dim;
            const qsa_o_cols = mc.num_attention_heads * mc.head_dim;
            lw.attn = .{ .qsa = .{
                .q = try ctx.uploadMatrix(try ctx.layerName(&nbuf, l, "self_attn.q_proj.weight"), qsa_q_rows, mc.hidden_size, true, .{ .row_shard = .{ .row_lo = sh.qsa_q_row_off, .row_count = sh.qsa_q_rows_local } }),
                .k = if (sh.shard_qsa_kv)
                    try ctx.uploadMatrix(try ctx.layerName(&nbuf, l, "self_attn.k_proj.weight"), qsa_kv_rows, mc.hidden_size, true, .{ .row_shard = .{ .row_lo = sh.qsa_kv_row_off, .row_count = sh.qsa_kv_rows_local } })
                else
                    try ctx.uploadMatrix(try ctx.layerName(&nbuf, l, "self_attn.k_proj.weight"), qsa_kv_rows, mc.hidden_size, true, .full),
                .v = if (sh.shard_qsa_kv)
                    try ctx.uploadMatrix(try ctx.layerName(&nbuf, l, "self_attn.v_proj.weight"), qsa_kv_rows, mc.hidden_size, true, .{ .row_shard = .{ .row_lo = sh.qsa_kv_row_off, .row_count = sh.qsa_kv_rows_local } })
                else
                    try ctx.uploadMatrix(try ctx.layerName(&nbuf, l, "self_attn.v_proj.weight"), qsa_kv_rows, mc.hidden_size, true, .full),
                .o = try ctx.uploadMatrix(try ctx.layerName(&nbuf, l, "self_attn.o_proj.weight"), mc.hidden_size, qsa_o_cols, true, .{ .k_shard = .{ .k_lo = sh.qsa_o_k_lo, .k_slice = sh.qsa_o_k_slice } }),
                .q_norm = try ctx.uploadExactOrConvertedF16(try ctx.layerName(&nbuf, l, "self_attn.q_norm.weight")),
                .k_norm = try ctx.uploadExactOrConvertedF16(try ctx.layerName(&nbuf, l, "self_attn.k_norm.weight")),
                .idx_qk = try ctx.uploadExactOrConvertedF16(try ctx.layerName(&nbuf, l, "self_attn.indexer.index_qk_proj.weight")),
                .idx_q_ln = try ctx.uploadExactOrConvertedF16(try ctx.layerName(&nbuf, l, "self_attn.indexer.q_layernorm.weight")),
                .idx_k_ln = try ctx.uploadExactOrConvertedF16(try ctx.layerName(&nbuf, l, "self_attn.indexer.k_layernorm.weight")),
            } };
            lw.sub_idx = num_qsa_layers;
            num_qsa_layers += 1;
        }

        const moe_sh = sh.moeShardForLayer(&mc, l);
        const sh_sh = sh.shShardForLayer(&mc, l);
        const shards = fitqMoeShardsForLayer(&mc, sh, l);
        const w13_handle = if (offload_moe)
            try ctx.initOffloadedExpertsHandle(l, true, shards.w13, layer_layouts)
        else
            try ctx.uploadExperts(l, true, shards.w13);
        const w2_handle = if (offload_moe)
            try ctx.initOffloadedExpertsHandle(l, false, shards.w2, layer_layouts)
        else
            try ctx.uploadExperts(l, false, shards.w2);

        if (ep_opt) |*ep| {
            const copy_ctx = FitqLayerCopyCtx{
                .allocator = allocator,
                .ff = &ff,
                .layer_idx = l,
                .w13_shard = shards.w13,
                .w2_shard = shards.w2,
            };
            try ep.stageLayerFitq(l, .{
                .experts = layer_layouts,
                .copy_ctx = &copy_ctx,
                .copy_fn = FitqLayerCopyCtx.copy,
            });
            ep.attachLayerDescTables(
                l,
                weights_arena.buf,
                w13_handle.descs.offset,
                weights_arena.buf,
                w2_handle.descs.offset,
            );
        }

        lw.moe = .{
            .gate = try ctx.uploadExactOrConvertedF16(try ctx.layerName(&nbuf, l, "mlp.gate.weight")),
            .sh_gate_w = try ctx.uploadExactOrConvertedF16(try ctx.layerName(&nbuf, l, "mlp.shared_expert_gate.weight")),
            .w13 = w13_handle,
            .w2 = w2_handle,
            .sh_gate = try ctx.uploadMatrix(try ctx.layerName(&nbuf, l, "mlp.shared_expert.gate_proj.weight"), mc.shared_expert_intermediate_size, mc.hidden_size, true, .{ .row_shard = .{ .row_lo = sh_sh.off, .row_count = sh_sh.len } }),
            .sh_up = try ctx.uploadMatrix(try ctx.layerName(&nbuf, l, "mlp.shared_expert.up_proj.weight"), mc.shared_expert_intermediate_size, mc.hidden_size, true, .{ .row_shard = .{ .row_lo = sh_sh.off, .row_count = sh_sh.len } }),
            .sh_down = try ctx.uploadMatrix(try ctx.layerName(&nbuf, l, "mlp.shared_expert.down_proj.weight"), mc.hidden_size, mc.shared_expert_intermediate_size, true, .{ .k_shard = .{ .k_lo = sh_sh.off, .k_slice = sh_sh.len } }),
            .inter_local = moe_sh.len,
            .w13_part_off = moe_sh.off,
            .sh_inter_local = sh_sh.len,
        };

        layers[l] = lw;
        loaded_layers = l + 1;
        layer_committed = true;
    }

    const tot_ns: u64 = @intCast(@max(@as(i128, 0), util.nowNs() - t_total0));
    const open_ns: u64 = @intCast(@max(@as(i128, 0), util.nowNs() - t_open0));
    return .{
        .allocator = allocator,
        .device = device,
        .dev_idx = dev_idx,
        .tp_world = tp_world,
        .tp_rank = tp_rank,
        .sh = sh,
        .mc = mc,
        .stream = null,
        .mapped_pack = null,
        .owned_mmap = null,
        .q_copy = q_copy,
        .expert_pager = ep_opt,
        .profile = .{
            .open_mmap_ns = open_ns,
            .upload_ns = ctx.upload_ns,
            .rank_total_ns = tot_ns,
        },
        .ple_storage = .ram,
        .ple_total_bytes = ple_total_bytes,
        .weights_arena = weights_arena,
        .is_real_weights = num_layers >= 40,
        .has_vision = false,
        .host_embed = cfg.host_embed,
        .host_embed_buf = ctx.host_embed_buf,
        .mtp = null,
        .embed_row_i8 = emb.i8_sl,
        .embed_row_scale = emb.sc_sl,
        .final_hc_norm = final_hc_norm,
        .final_hc_down = final_hc_down,
        .final_hc_up = final_hc_up,
        .lm_head = lm_head,
        .layers = layers,
        .num_ple_layers = num_ple_layers,
        .num_gdn_layers = num_gdn_layers,
        .num_qsa_layers = num_qsa_layers,
    };
}

fn synthXs32(state: *u32) u32 {
    var x = state.*;
    x ^= x << 13;
    x ^= x >> 17;
    x ^= x << 5;
    state.* = x;
    return x;
}

/// Writes a self-contained synthetic Qwen4 FITQ v1 checkpoint (`config.json` + `model.fitq`)
/// with mixed `t2`/`t2p5`/`t3` routed experts, `rot_in=128`, `rot_out=128`, `sign_in`, `out_signs`,
/// GDN + QSA layers, and PLE layer 1. Used by host and GPU offload parity tests.
pub fn writeSyntheticQwen4FitqTestDir(
    allocator: std.mem.Allocator,
    io: std.Io,
    dir_path: []const u8,
    hidden: u32,
    inter: u32,
    n_exp: u32,
    n_layers: u32,
) !void {
    const H: usize = hidden;
    const HC: usize = 4;
    const HCH: usize = HC * H;
    const R_hc: usize = 64;
    const h_q: usize = 4;
    const h_kv: usize = 2;
    const D: usize = 256;
    const h_k: usize = 2;
    const h_v: usize = 4;
    const d_k: usize = 128;
    const d_v: usize = 128;
    const kdim: usize = h_k * d_k;
    const vdim: usize = h_v * d_v;
    const c_gdn: usize = 2 * kdim + vdim;
    const i_h: usize = 2;
    const i_d: usize = 128;
    const vocab: usize = 256;
    const ngram_parts: usize = 2;

    const cfg_json = try std.fmt.allocPrint(allocator,
        \\{{
        \\  "architectures": ["Qwen4MoeForConditionalGeneration"],
        \\  "model_type": "qwen4_moe",
        \\  "quantization_config": {{"quant_method": "fitq"}},
        \\  "text_config": {{
        \\    "hidden_size": {d},
        \\    "num_hidden_layers": {d},
        \\    "num_attention_heads": {d},
        \\    "num_key_value_heads": {d},
        \\    "head_dim": {d},
        \\    "num_experts": {d},
        \\    "num_experts_per_tok": 8,
        \\    "moe_intermediate_size": {d},
        \\    "shared_expert_intermediate_size": {d},
        \\    "hc_count": {d},
        \\    "hc_lowrank": {d},
        \\    "linear_conv_kernel_dim": 4,
        \\    "linear_key_head_dim": {d},
        \\    "linear_num_key_heads": {d},
        \\    "linear_num_value_heads": {d},
        \\    "linear_value_head_dim": {d},
        \\    "indexer_budget": 2048,
        \\    "indexer_compress_ratio": 4,
        \\    "indexer_head_dim": {d},
        \\    "indexer_kv_heads": 1,
        \\    "indexer_n_heads": {d},
        \\    "ple_embed_dim": {d},
        \\    "ple_conv_kernel_size": 4,
        \\    "ple_layer_ids": [2],
        \\    "ngram_size": 3,
        \\    "ngram_vocab_size_base": 64,
        \\    "heads_per_ngram": 8,
        \\    "split_ngram_parts": {d},
        \\    "make_ngram_vocab_size_divisible_by": 16,
        \\    "output_gate_type": "sigmoid",
        \\    "vocab_size": {d},
        \\    "max_position_embeddings": 4096,
        \\    "bos_token_id": 1,
        \\    "eos_token_id": 2,
        \\    "full_attention_interval": 4,
        \\    "layer_types": ["linear_attention", "linear_attention", "linear_attention", "full_attention"],
        \\    "rope_parameters": {{"rope_theta": 10000000, "partial_rotary_factor": 0.25}}
        \\  }}
        \\}}
    , .{ H, n_layers, h_q, h_kv, D, n_exp, inter, inter, HC, R_hc, d_k, h_k, h_v, d_v, i_d, i_h, H, ngram_parts, vocab });
    defer allocator.free(cfg_json);

    {
        const cp = try std.fmt.allocPrint(allocator, "{s}/config.json", .{dir_path});
        defer allocator.free(cp);
        const f = try std.Io.Dir.createFileAbsolute(io, cp, .{});
        defer f.close(io);
        try f.writeStreamingAll(io, cfg_json);
    }

    const PartData = struct {
        key: []const u8,
        bytes: []u8,
    };
    const RecEntry = struct {
        name: []const u8,
        meta_json: []const u8,
        parts: []const PartData,
    };

    var recs: std.ArrayList(RecEntry) = .empty;
    defer {
        for (recs.items) |r| {
            allocator.free(r.name);
            allocator.free(r.meta_json);
            for (r.parts) |p| allocator.free(p.bytes);
            allocator.free(r.parts);
        }
        recs.deinit(allocator);
    }

    const Helpers = struct {
        fn addExactF16(al: std.mem.Allocator, list: *std.ArrayList(RecEntry), name: []const u8, layer: i32, role: []const u8, shp: []const usize, seed: u32, bias: f64, scale: f64) !void {
            var nel: usize = 1;
            for (shp) |d| nel *= d;
            const buf = try al.alloc(u8, nel * 2);
            errdefer al.free(buf);
            var s = seed;
            for (0..nel) |i| {
                const rv: i32 = @as(i32, @intCast(synthXs32(&s) % 101)) - 50;
                const fv: f16 = @floatCast(bias + @as(f64, @floatFromInt(rv)) * scale);
                std.mem.writeInt(u16, buf[i * 2 ..][0..2], @bitCast(fv), .little);
            }
            var shp_s: std.ArrayList(u8) = .empty;
            defer shp_s.deinit(al);
            for (shp, 0..) |d, i| {
                if (i > 0) try shp_s.append(al, ',');
                var tb: [32]u8 = undefined;
                try shp_s.appendSlice(al, try std.fmt.bufPrint(&tb, "{d}", .{d}));
            }
            const parts = try al.alloc(PartData, 1);
            parts[0] = .{ .key = "data", .bytes = buf };
            errdefer al.free(parts);
            const mj = try std.fmt.allocPrint(
                al,
                "\"dtype\":\"F16\",\"kind\":\"exact\",\"layer\":{d},\"role\":\"{s}\",\"shape\":[{s}]",
                .{ layer, role, shp_s.items },
            );
            try list.append(al, .{ .name = try al.dupe(u8, name), .meta_json = mj, .parts = parts });
        }

        fn addExactF32(al: std.mem.Allocator, list: *std.ArrayList(RecEntry), name: []const u8, layer: i32, role: []const u8, shp: []const usize, val: f32) !void {
            var nel: usize = 1;
            for (shp) |d| nel *= d;
            const buf = try al.alloc(u8, nel * 4);
            errdefer al.free(buf);
            for (0..nel) |i| std.mem.writeInt(u32, buf[i * 4 ..][0..4], @bitCast(val), .little);
            const parts = try al.alloc(PartData, 1);
            parts[0] = .{ .key = "data", .bytes = buf };
            errdefer al.free(parts);
            const mj = try std.fmt.allocPrint(
                al,
                "\"dtype\":\"F32\",\"kind\":\"exact\",\"layer\":{d},\"role\":\"{s}\",\"shape\":[{d}]",
                .{ layer, role, shp[0] },
            );
            try list.append(al, .{ .name = try al.dupe(u8, name), .meta_json = mj, .parts = parts });
        }

        fn addExactI64(al: std.mem.Allocator, list: *std.ArrayList(RecEntry), name: []const u8, layer: i32, role: []const u8, vals: []const i64) !void {
            const buf = try al.alloc(u8, vals.len * 8);
            errdefer al.free(buf);
            for (vals, 0..) |v, i| std.mem.writeInt(i64, buf[i * 8 ..][0..8], v, .little);
            const parts = try al.alloc(PartData, 1);
            parts[0] = .{ .key = "data", .bytes = buf };
            errdefer al.free(parts);
            const mj = try std.fmt.allocPrint(
                al,
                "\"dtype\":\"I64\",\"kind\":\"exact\",\"layer\":{d},\"role\":\"{s}\",\"shape\":[{d}]",
                .{ layer, role, vals.len },
            );
            try list.append(al, .{ .name = try al.dupe(u8, name), .meta_json = mj, .parts = parts });
        }

        fn addInt8Row(al: std.mem.Allocator, list: *std.ArrayList(RecEntry), name: []const u8, layer: i32, role: []const u8, rows: usize, cols: usize, seed: u32, sc_val: f16) !void {
            const sc_b = try al.alloc(u8, rows * 2);
            errdefer al.free(sc_b);
            const u8_b = try al.alloc(u8, rows * cols);
            errdefer al.free(u8_b);
            var s = seed;
            for (0..rows) |r| {
                std.mem.writeInt(u16, sc_b[r * 2 ..][0..2], @bitCast(sc_val), .little);
                for (0..cols) |c| {
                    const qv: i8 = @intCast(@as(i32, @intCast(synthXs32(&s) % 41)) - 20);
                    u8_b[r * cols + c] = @as(u8, @bitCast(qv)) ^ 0x80;
                }
            }
            const parts = try al.alloc(PartData, 2);
            parts[0] = .{ .key = "scale", .bytes = sc_b };
            parts[1] = .{ .key = "u8", .bytes = u8_b };
            errdefer al.free(parts);
            const mj = try std.fmt.allocPrint(
                al,
                "\"kind\":\"int8row\",\"layer\":{d},\"role\":\"{s}\",\"shape\":[{d},{d}]",
                .{ layer, role, rows, cols },
            );
            try list.append(al, .{ .name = try al.dupe(u8, name), .meta_json = mj, .parts = parts });
        }

        fn addSigns(al: std.mem.Allocator, list: *std.ArrayList(RecEntry), name: []const u8, n: usize, blk: usize, seed: u32) !void {
            const nw = (n + 31) / 32;
            const buf = try al.alloc(u8, nw * 4);
            errdefer al.free(buf);
            var s = seed;
            for (0..nw) |wi| {
                std.mem.writeInt(u32, buf[wi * 4 ..][0..4], synthXs32(&s), .little);
            }
            const parts = try al.alloc(PartData, 1);
            parts[0] = .{ .key = "bits", .bytes = buf };
            errdefer al.free(parts);
            const mj = try std.fmt.allocPrint(
                al,
                "\"block\":{d},\"kind\":\"signs\",\"layer\":-1,\"n\":{d},\"role\":\"signs\",\"shape\":[{d}]",
                .{ blk, n, n },
            );
            try list.append(al, .{ .name = try al.dupe(u8, name), .meta_json = mj, .parts = parts });
        }

        fn addPlain8(al: std.mem.Allocator, list: *std.ArrayList(RecEntry), name: []const u8, layer: i32, role: []const u8, rows: usize, cols: usize, seed: u32, sc_f16: f16) !void {
            const sr_b = try al.alloc(u8, rows * 2);
            errdefer al.free(sr_b);
            const u8_b = try al.alloc(u8, rows * cols);
            errdefer al.free(u8_b);
            var s = seed;
            for (0..rows) |r| {
                std.mem.writeInt(u16, sr_b[r * 2 ..][0..2], @bitCast(sc_f16), .little);
                for (0..cols) |c| {
                    const qv: i8 = @intCast(@as(i32, @intCast(synthXs32(&s) % 33)) - 16);
                    u8_b[r * cols + c] = @as(u8, @bitCast(qv)) ^ 0x80;
                }
            }
            const parts = try al.alloc(PartData, 2);
            parts[0] = .{ .key = "s_row", .bytes = sr_b };
            parts[1] = .{ .key = "u8", .bytes = u8_b };
            errdefer al.free(parts);
            const mj = try std.fmt.allocPrint(
                al,
                "\"kind\":\"plain8\",\"layer\":{d},\"role\":\"{s}\",\"rot_in\":1,\"rot_out\":1,\"shape\":[{d},{d}],\"sign_in\":null",
                .{ layer, role, rows, cols },
            );
            try list.append(al, .{ .name = try al.dupe(u8, name), .meta_json = mj, .parts = parts });
        }

        fn addPacked(
            al: std.mem.Allocator,
            list: *std.ArrayList(RecEntry),
            name: []const u8,
            layer: i32,
            role: []const u8,
            code: fitq.CodeType,
            rows: usize,
            cols: usize,
            rot_in: u32,
            rot_out: u32,
            sign_in_opt: ?[]const u8,
            seed: u32,
        ) !void {
            const spec = code.spec();
            const n_blocks = (rows / 16) * (cols / 16);
            const st_words = n_blocks * spec.w;
            const st_b = try al.alloc(u8, st_words * 4);
            errdefer al.free(st_b);
            const sr_b = try al.alloc(u8, rows * 2);
            errdefer al.free(sr_b);
            var s = seed;
            for (0..rows) |r| {
                const sv: f16 = @floatCast(0.015 + 0.002 * @as(f64, @floatFromInt(r % 7)));
                std.mem.writeInt(u16, sr_b[r * 2 ..][0..2], @bitCast(sv), .little);
            }
            for (0..st_words) |wi| {
                std.mem.writeInt(u32, st_b[wi * 4 ..][0..4], synthXs32(&s), .little);
            }
            // Zero pad bits in final coarse/packed word of every 16x16 tile so verify_pad_and_sign_bits passes.
            if (spec.is_split) {
                const b_c: usize = (256 / @as(usize, spec.v)) * spec.ks_c;
                const w_c: usize = (b_c + 31) / 32;
                const cpad: u5 = @intCast(32 * w_c - b_c);
                if (cpad != 0) {
                    const mask: u32 = ~((@as(u32, 1) << cpad) - 1);
                    for (0..n_blocks) |bi| {
                        const off = (bi * spec.w + w_c - 1) * 4;
                        const v = std.mem.readInt(u32, st_b[off..][0..4], .little);
                        std.mem.writeInt(u32, st_b[off..][0..4], v & mask, .little);
                    }
                }
            } else {
                const b: usize = (256 / @as(usize, spec.v)) * spec.ks;
                const nw: usize = (b + 31) / 32;
                const pad: u5 = @intCast(32 * nw - b);
                if (pad != 0) {
                    const mask: u32 = ~((@as(u32, 1) << pad) - 1);
                    for (0..n_blocks) |bi| {
                        const off = (bi * spec.w + nw - 1) * 4;
                        const v = std.mem.readInt(u32, st_b[off..][0..4], .little);
                        std.mem.writeInt(u32, st_b[off..][0..4], v & mask, .little);
                    }
                }
            }

            const has_os = (rot_out > 1);
            const parts = try al.alloc(PartData, if (has_os) 3 else 2);
            errdefer al.free(parts);
            if (has_os) {
                const os_nw = (rows + 31) / 32;
                const os_b = try al.alloc(u8, os_nw * 4);
                errdefer al.free(os_b);
                for (0..os_nw) |wi| {
                    std.mem.writeInt(u32, os_b[wi * 4 ..][0..4], synthXs32(&s), .little);
                }
                parts[0] = .{ .key = "out_signs", .bytes = os_b };
                parts[1] = .{ .key = "s_row", .bytes = sr_b };
                parts[2] = .{ .key = "streams", .bytes = st_b };
            } else {
                parts[0] = .{ .key = "s_row", .bytes = sr_b };
                parts[1] = .{ .key = "streams", .bytes = st_b };
            }

            const sin_json = if (sign_in_opt) |sn|
                try std.fmt.allocPrint(al, "\"{s}\"", .{sn})
            else
                try al.dupe(u8, "null");
            defer al.free(sin_json);

            const mj = try std.fmt.allocPrint(
                al,
                "\"L\":{d},\"V\":{d},\"centre\":{d},\"code\":\"{s}\",\"effort\":\"e=1\",\"kS\":{d},\"kind\":\"packed\",\"layer\":{d},\"role\":\"{s}\",\"rot_in\":{d},\"rot_out\":{d},\"shape\":[{d},{d}],\"sign_in\":{s},\"unit\":0.125",
                .{ spec.l, spec.v, spec.centreF64(), spec.name, spec.ks, layer, role, rot_in, rot_out, rows, cols, sin_json },
            );
            try list.append(al, .{ .name = try al.dupe(u8, name), .meta_json = mj, .parts = parts });
        }
    };

    try Helpers.addInt8Row(allocator, &recs, "model.embed.weight", -1, "embedding", vocab, H, 0x9001, @floatCast(0.01));
    try Helpers.addExactF16(allocator, &recs, "model.language_model.hyper_connection_mixer.hc_norm.weight", -1, "mixer_final", &.{HCH}, 0x9002, 0.0, 0.002);
    try Helpers.addExactF16(allocator, &recs, "model.language_model.hyper_connection_mixer.input_mix_weight_down.weight", -1, "mixer_final", &.{ R_hc, HCH }, 0x9003, 0.0, 0.001);
    try Helpers.addExactF16(allocator, &recs, "model.language_model.hyper_connection_mixer.input_mix_weight_up.weight", -1, "mixer_final", &.{ HCH, R_hc }, 0x9004, 0.0, 0.002);
    try Helpers.addPlain8(allocator, &recs, "lm_head.weight", -1, "head", vocab, H, 0x9005, @floatCast(0.01));
    try Helpers.addSigns(allocator, &recs, "sign_in.h", H, 128, 0x9010);
    try Helpers.addSigns(allocator, &recs, "sign_in.inter", inter, 128, 0x9011);

    const exp_codes = [_]fitq.CodeType{ .t2, .t2p5, .t3 };
    var nbuf: [256]u8 = undefined;
    for (0..n_layers) |l_usize| {
        const l_i32: i32 = @intCast(l_usize);
        const lb: u32 = @intCast(0xA000 + l_usize * 128);
        if (l_usize == 1) {
            try Helpers.addExactF16(allocator, &recs, "model.layers.1.ple.key_proj.weight", l_i32, "ple_proj", &.{ HCH, H }, 0x9101, 0.0, 0.003);
            try Helpers.addExactF16(allocator, &recs, "model.layers.1.ple.value_proj.weight", l_i32, "ple_proj", &.{ H, H }, 0x9102, 0.0, 0.004);
            try Helpers.addExactF16(allocator, &recs, "model.layers.1.ple.norm_key.weight", l_i32, "norms", &.{HCH}, 0x9103, 0.0, 0.003);
            try Helpers.addExactF16(allocator, &recs, "model.layers.1.ple.norm_query.weight", l_i32, "norms", &.{HCH}, 0x9104, 0.0, 0.003);
            try Helpers.addExactF16(allocator, &recs, "model.layers.1.ple.norm_conv.weight", l_i32, "norms", &.{HCH}, 0x9105, 0.0, 0.003);
            try Helpers.addExactF16(allocator, &recs, "model.layers.1.ple.conv1d.weight", l_i32, "ple_proj", &.{ HCH, 1, 4 }, 0x9106, 0.0, 0.01);

            const mults = try ngram.computeLayerMultipliers(allocator, 3, @intCast(vocab), 4242, 0);
            defer allocator.free(mults);
            const sizes = try ngram.computeNgramVocabSizes(allocator, 16, 64, 0);
            defer allocator.free(sizes);
            const offs = try ngram.computeNgramOffsets(allocator, sizes);
            defer allocator.free(offs.offsets);

            try Helpers.addExactI64(allocator, &recs, "model.layers.1.ple.ple_embedding.layer_multipliers", l_i32, "exact_misc", mults);
            try Helpers.addExactI64(allocator, &recs, "model.layers.1.ple.ple_embedding.ngram_heads_offsets", l_i32, "exact_misc", offs.offsets);
            try Helpers.addExactI64(allocator, &recs, "model.layers.1.ple.ple_embedding.ngram_heads_vocab_sizes", l_i32, "exact_misc", sizes);

            const ple_ng_hd: usize = H / 16;
            const tspec = ngram.computeTableSpec(sizes, @intCast(ngram_parts), 16, @intCast(ple_ng_hd));
            const sh_rows: usize = @intCast(tspec.shard_rows);
            for (0..ngram_parts) |sh_idx| {
                const sname = try std.fmt.bufPrint(&nbuf, "model.layers.1.ple.ple_embedding.ngram_embedding.shard_{d}.weight", .{sh_idx});
                try Helpers.addInt8Row(allocator, &recs, sname, l_i32, "table", sh_rows, ple_ng_hd, @intCast(0x9200 + sh_idx), @floatCast(0.01));
            }
        }

        try Helpers.addExactF16(allocator, &recs, try std.fmt.bufPrint(&nbuf, "model.layers.{d}.attn_hyper_connection.hc_norm.weight", .{l_usize}), l_i32, "mixer", &.{HCH}, lb + 1, 0.0, 0.002);
        try Helpers.addExactF16(allocator, &recs, try std.fmt.bufPrint(&nbuf, "model.layers.{d}.attn_hyper_connection.input_mix_weight_down.weight", .{l_usize}), l_i32, "mixer", &.{ R_hc, HCH }, lb + 2, 0.0, 0.001);
        try Helpers.addExactF16(allocator, &recs, try std.fmt.bufPrint(&nbuf, "model.layers.{d}.attn_hyper_connection.input_mix_weight_up.weight", .{l_usize}), l_i32, "mixer", &.{ HCH, R_hc }, lb + 3, 0.0, 0.002);
        try Helpers.addExactF16(allocator, &recs, try std.fmt.bufPrint(&nbuf, "model.layers.{d}.attn_hyper_connection.block_inject_weight.weight", .{l_usize}), l_i32, "mixer_inject", &.{ HC, HCH }, lb + 4, 0.0, 0.002);

        try Helpers.addExactF16(allocator, &recs, try std.fmt.bufPrint(&nbuf, "model.layers.{d}.mlp_hyper_connection.hc_norm.weight", .{l_usize}), l_i32, "mixer", &.{HCH}, lb + 5, 0.0, 0.002);
        try Helpers.addExactF16(allocator, &recs, try std.fmt.bufPrint(&nbuf, "model.layers.{d}.mlp_hyper_connection.input_mix_weight_down.weight", .{l_usize}), l_i32, "mixer", &.{ R_hc, HCH }, lb + 6, 0.0, 0.001);
        try Helpers.addExactF16(allocator, &recs, try std.fmt.bufPrint(&nbuf, "model.layers.{d}.mlp_hyper_connection.input_mix_weight_up.weight", .{l_usize}), l_i32, "mixer", &.{ HCH, R_hc }, lb + 7, 0.0, 0.002);
        try Helpers.addExactF16(allocator, &recs, try std.fmt.bufPrint(&nbuf, "model.layers.{d}.mlp_hyper_connection.block_inject_weight.weight", .{l_usize}), l_i32, "mixer_inject", &.{ HC, HCH }, lb + 8, 0.0, 0.002);

        if (l_usize != 3) {
            try Helpers.addPlain8(allocator, &recs, try std.fmt.bufPrint(&nbuf, "model.layers.{d}.linear_attn.in_proj_qkv.weight", .{l_usize}), l_i32, "linear_attn", c_gdn, H, lb + 9, @floatCast(0.01));
            try Helpers.addPlain8(allocator, &recs, try std.fmt.bufPrint(&nbuf, "model.layers.{d}.linear_attn.in_proj_z.weight", .{l_usize}), l_i32, "linear_attn", vdim, H, lb + 10, @floatCast(0.01));
            try Helpers.addPlain8(allocator, &recs, try std.fmt.bufPrint(&nbuf, "model.layers.{d}.linear_attn.out_proj.weight", .{l_usize}), l_i32, "linear_attn", H, vdim, lb + 11, @floatCast(0.01));
            try Helpers.addExactF16(allocator, &recs, try std.fmt.bufPrint(&nbuf, "model.layers.{d}.linear_attn.in_proj_a.weight", .{l_usize}), l_i32, "linear_gate", &.{ h_v, H }, lb + 12, 0.0, 0.003);
            try Helpers.addExactF16(allocator, &recs, try std.fmt.bufPrint(&nbuf, "model.layers.{d}.linear_attn.in_proj_b.weight", .{l_usize}), l_i32, "linear_gate", &.{ h_v, H }, lb + 13, 0.0, 0.003);
            try Helpers.addExactF16(allocator, &recs, try std.fmt.bufPrint(&nbuf, "model.layers.{d}.linear_attn.conv1d.weight", .{l_usize}), l_i32, "linear_attn", &.{ c_gdn, 1, 4 }, lb + 14, 0.0, 0.01);
            try Helpers.addExactF32(allocator, &recs, try std.fmt.bufPrint(&nbuf, "model.layers.{d}.linear_attn.A_log", .{l_usize}), l_i32, "linear_attn", &.{h_v}, -1.2);
            try Helpers.addExactF16(allocator, &recs, try std.fmt.bufPrint(&nbuf, "model.layers.{d}.linear_attn.dt_bias", .{l_usize}), l_i32, "linear_attn", &.{h_v}, lb + 15, -0.4, 0.01);
            try Helpers.addExactF16(allocator, &recs, try std.fmt.bufPrint(&nbuf, "model.layers.{d}.linear_attn.norm.weight", .{l_usize}), l_i32, "norms", &.{d_v}, lb + 16, 1.0, 0.004);
        } else {
            try Helpers.addPlain8(allocator, &recs, "model.layers.3.self_attn.q_proj.weight", l_i32, "attn", h_q * 2 * D, H, lb + 9, @floatCast(0.01));
            try Helpers.addPlain8(allocator, &recs, "model.layers.3.self_attn.k_proj.weight", l_i32, "attn", h_kv * D, H, lb + 10, @floatCast(0.01));
            try Helpers.addPlain8(allocator, &recs, "model.layers.3.self_attn.v_proj.weight", l_i32, "attn", h_kv * D, H, lb + 11, @floatCast(0.01));
            try Helpers.addPlain8(allocator, &recs, "model.layers.3.self_attn.o_proj.weight", l_i32, "attn", H, h_q * D, lb + 12, @floatCast(0.01));
            try Helpers.addExactF16(allocator, &recs, "model.layers.3.self_attn.q_norm.weight", l_i32, "norms", &.{D}, lb + 13, 0.0, 0.003);
            try Helpers.addExactF16(allocator, &recs, "model.layers.3.self_attn.k_norm.weight", l_i32, "norms", &.{D}, lb + 14, 0.0, 0.003);
            try Helpers.addExactF16(allocator, &recs, "model.layers.3.self_attn.indexer.index_qk_proj.weight", l_i32, "indexer", &.{ (i_h + 1) * i_d, H }, lb + 15, 0.0, 0.003);
            try Helpers.addExactF16(allocator, &recs, "model.layers.3.self_attn.indexer.q_layernorm.weight", l_i32, "norms", &.{i_d}, lb + 16, 0.0, 0.003);
            try Helpers.addExactF16(allocator, &recs, "model.layers.3.self_attn.indexer.k_layernorm.weight", l_i32, "norms", &.{i_d}, lb + 17, 0.0, 0.003);
        }

        try Helpers.addExactF16(allocator, &recs, try std.fmt.bufPrint(&nbuf, "model.layers.{d}.mlp.gate.weight", .{l_usize}), l_i32, "router", &.{ n_exp, H }, lb + 20, 0.0, 0.002);
        try Helpers.addExactF16(allocator, &recs, try std.fmt.bufPrint(&nbuf, "model.layers.{d}.mlp.shared_expert_gate.weight", .{l_usize}), l_i32, "router", &.{ 1, H }, lb + 21, 0.0, 0.003);
        try Helpers.addPacked(allocator, &recs, try std.fmt.bufPrint(&nbuf, "model.layers.{d}.mlp.shared_expert.gate_proj.weight", .{l_usize}), l_i32, "shared", .t4, inter, H, 128, 1, "sign_in.h", lb + 24);
        try Helpers.addPacked(allocator, &recs, try std.fmt.bufPrint(&nbuf, "model.layers.{d}.mlp.shared_expert.up_proj.weight", .{l_usize}), l_i32, "shared", .t4, inter, H, 128, 1, "sign_in.h", lb + 25);
        try Helpers.addPacked(allocator, &recs, try std.fmt.bufPrint(&nbuf, "model.layers.{d}.mlp.shared_expert.down_proj.weight", .{l_usize}), l_i32, "shared", .t4, H, inter, 128, 1, "sign_in.inter", lb + 26);

        for (0..n_exp) |e| {
            const c13 = exp_codes[e % exp_codes.len];
            const c2 = exp_codes[(e + 1) % exp_codes.len];
            const e_seed13: u32 = lb +% 100 +% @as(u32, @intCast(e * 2));
            const e_seed2: u32 = lb +% 101 +% @as(u32, @intCast(e * 2));
            try Helpers.addPacked(allocator, &recs, try std.fmt.bufPrint(&nbuf, "model.layers.{d}.mlp.experts.{d}.gate_up", .{ l_usize, e }), l_i32, "experts", c13, 2 * inter, H, 128, 128, "sign_in.h", e_seed13);
            try Helpers.addPacked(allocator, &recs, try std.fmt.bufPrint(&nbuf, "model.layers.{d}.mlp.experts.{d}.down", .{ l_usize, e }), l_i32, "experts", c2, H, inter, 128, 128, "sign_in.inter", e_seed2);
        }
    }

    std.mem.sort(RecEntry, recs.items, {}, struct {
        fn lt(_: void, a: RecEntry, b: RecEntry) bool {
            return std.mem.lessThan(u8, a.name, b.name);
        }
    }.lt);

    var total_payload: usize = 0;
    for (recs.items) |r| {
        for (r.parts) |p| {
            total_payload = fitq.align64(total_payload) + p.bytes.len;
        }
    }
    const payload = try allocator.alloc(u8, total_payload);
    defer allocator.free(payload);
    @memset(payload, 0);

    var tsha_json = std.ArrayList(u8).empty;
    defer tsha_json.deinit(allocator);
    var tensors_json = std.ArrayList(u8).empty;
    defer tensors_json.deinit(allocator);
    try tsha_json.append(allocator, '{');
    try tensors_json.append(allocator, '{');

    var cur_off: usize = 0;
    for (recs.items, 0..) |r, ri| {
        if (ri > 0) {
            try tsha_json.append(allocator, ',');
            try tensors_json.append(allocator, ',');
        }
        var th = std.crypto.hash.sha2.Sha256.init(.{});
        var parts_json = std.ArrayList(u8).empty;
        defer parts_json.deinit(allocator);
        try parts_json.append(allocator, '{');
        for (r.parts, 0..) |p, pi| {
            if (pi > 0) try parts_json.append(allocator, ',');
            const p_off = fitq.align64(cur_off);
            @memcpy(payload[p_off .. p_off + p.bytes.len], p.bytes);
            cur_off = p_off + p.bytes.len;
            th.update(p.bytes);
            const pj = try std.fmt.allocPrint(allocator, "\"{s}\":[{d},{d}]", .{ p.key, p_off, p.bytes.len });
            defer allocator.free(pj);
            try parts_json.appendSlice(allocator, pj);
        }
        try parts_json.append(allocator, '}');

        var tdig: [32]u8 = undefined;
        th.final(&tdig);
        const thex = std.fmt.bytesToHex(tdig, .lower);

        const ts_e = try std.fmt.allocPrint(allocator, "\"{s}\":\"{s}\"", .{ r.name, thex });
        defer allocator.free(ts_e);
        try tsha_json.appendSlice(allocator, ts_e);

        const tr_e = try std.fmt.allocPrint(allocator, "\"{s}\":{{{s},\"parts\":{s}}}", .{ r.name, r.meta_json, parts_json.items });
        defer allocator.free(tr_e);
        try tensors_json.appendSlice(allocator, tr_e);
    }
    try tsha_json.append(allocator, '}');
    try tensors_json.append(allocator, '}');

    var wsha_h = std.crypto.hash.sha2.Sha256.init(.{});
    wsha_h.update("{\"tensor_sha256\":");
    wsha_h.update(tsha_json.items);
    wsha_h.update(",\"tensors\":");
    wsha_h.update(tensors_json.items);
    wsha_h.update("}");
    var wsha_dig: [32]u8 = undefined;
    wsha_h.final(&wsha_dig);
    const wsha_hex = std.fmt.bytesToHex(wsha_dig, .lower);

    const names_json = "{\"embedding\":\"model.embed.weight\",\"experts\":\"mlp.experts\",\"head\":\"lm_head.weight\",\"layers\":\"model.layers.\"}";
    const zeros64: [64]u8 = @splat('0');
    const pre_sig = try std.fmt.allocPrint(
        allocator,
        "{{\"format\":\"FITQ\",\"meta\":{{\"names\":{s},\"signature\":\"{s}\",\"snapshot\":\"1.1\",\"tensor_sha256\":{s},\"weights_sha256\":\"{s}\"}},\"tensors\":{s},\"version\":1}}",
        .{ names_json, zeros64[0..], tsha_json.items, wsha_hex, tensors_json.items },
    );
    defer allocator.free(pre_sig);

    var sig_dig: [32]u8 = undefined;
    std.crypto.hash.sha2.Sha256.hash(pre_sig, &sig_dig, .{});
    const sig_hex = std.fmt.bytesToHex(sig_dig, .lower);

    const sig_needle = "\"signature\":\"" ++ zeros64 ++ "\"";
    const sig_pos = std.mem.indexOf(u8, pre_sig, sig_needle).?;
    const hdr_json = try allocator.dupe(u8, pre_sig);
    defer allocator.free(hdr_json);
    @memcpy(hdr_json[sig_pos + "\"signature\":\"".len ..][0..64], &sig_hex);

    const total_hdr_aligned = fitq.align64(fitq.HEADER_PREAMBLE_BYTES + hdr_json.len);
    const hlen = total_hdr_aligned - fitq.HEADER_PREAMBLE_BYTES;
    const hdr_buf = try allocator.alloc(u8, total_hdr_aligned);
    defer allocator.free(hdr_buf);
    @memset(hdr_buf, ' ');
    @memcpy(hdr_buf[0..4], &fitq.FORMAT_MAGIC);
    std.mem.writeInt(u32, hdr_buf[4..8], fitq.CONTAINER_VERSION_1, .little);
    std.mem.writeInt(u64, hdr_buf[8..16], @intCast(hlen), .little);
    @memcpy(hdr_buf[fitq.HEADER_PREAMBLE_BYTES .. fitq.HEADER_PREAMBLE_BYTES + hdr_json.len], hdr_json);

    const fitq_path = try std.fmt.allocPrint(allocator, "{s}/model.fitq", .{dir_path});
    defer allocator.free(fitq_path);
    const f = try std.Io.Dir.createFileAbsolute(io, fitq_path, .{});
    defer f.close(io);
    try f.writeStreamingAll(io, hdr_buf);
    try f.writeStreamingAll(io, payload);
}

test "fitq_loader readFitqVramInfo, estimateServingVramFromFitqTp, and initFromFitqShardedEx offload" {
    const allocator = std.testing.allocator;
    const io = std.testing.io;

    const tmp_dir = try util.createPrivateTmpDir(allocator, "/tmp/hix2_fitq_loader_ut");
    defer {
        inline for (.{ "config.json", "model.fitq", "fitq_experts.bin" }) |fname| {
            if (std.fmt.allocPrint(allocator, "{s}/{s}", .{ tmp_dir, fname })) |p| {
                defer allocator.free(p);
                std.Io.Dir.deleteFileAbsolute(io, p) catch {};
            } else |_| {}
        }
        std.Io.Dir.deleteDirAbsolute(io, tmp_dir) catch {};
        allocator.free(tmp_dir);
    }

    try writeSyntheticQwen4FitqTestDir(allocator, io, tmp_dir, 128, 256, 16, 4);
    const fitq_path = try std.fmt.allocPrint(allocator, "{s}/model.fitq", .{tmp_dir});
    defer allocator.free(fitq_path);
    const disk_path = try std.fmt.allocPrint(allocator, "{s}/fitq_experts.bin", .{tmp_dir});
    defer allocator.free(disk_path);

    const vram_info = try readFitqVramInfo(allocator, fitq_path, 1);
    try std.testing.expect(vram_info.full_weights_bytes > vram_info.offloaded_weights_bytes);
    try std.testing.expect(vram_info.min_moe_pool_per_slot_bytes > 0);
    try std.testing.expect(vram_info.minMoePoolBytes() >= vram_info.min_moe_pool_per_slot_bytes * 8);

    const est_full = try estimateServingVramFromFitqTp(allocator, fitq_path, 512, 64, 0, .int8_per32, 1);
    const est_off_1 = try estimateServingVramFromFitqTp(allocator, fitq_path, 512, 64, 1, .int8_per32, 1);
    const est_off_32 = try estimateServingVramFromFitqTp(allocator, fitq_path, 512, 64, 32, .int8_per32, 1);
    try std.testing.expectEqual(vram_info.full_weights_bytes, est_full.weights_bytes);
    try std.testing.expectEqual(vram_info.offloaded_weights_bytes + 1024 * 1024, est_off_1.weights_bytes);
    try std.testing.expectEqual(@as(u64, 31) * 1024 * 1024, est_off_32.weights_bytes - est_off_1.weights_bytes);
    try std.testing.expect((est_off_1.weights_bytes - 1024 * 1024) < est_full.weights_bytes);

    const MockLoaderHal = struct {
        allocator: std.mem.Allocator,
        sig_vals: [128]i64 = @splat(0),
        next_sig: usize = 0,
        allocs: std.ArrayList([]align(4096) u8) = .empty,

        fn deinit(self: *@This()) void {
            for (self.allocs.items) |buf| self.allocator.free(buf);
            self.allocs.deinit(self.allocator);
        }
        fn initDevices(_: *anyopaque, _: []const u32) hal.Error!hal.TopologyInfo {
            unreachable;
        }
        fn deinitFn(_: *anyopaque) void {}
        fn allocMem(ctx_p: *anyopaque, dev: u32, bytes: usize, kind: hal.MemKind) hal.Error!hal.GpuBuf {
            const self: *@This() = @ptrCast(@alignCast(ctx_p));
            const buf = self.allocator.alignedAlloc(u8, .fromByteUnits(4096), @max(bytes, 4096)) catch return error.OutOfMemory;
            @memset(buf, 0);
            self.allocs.append(self.allocator, buf) catch return error.OutOfMemory;
            return .{
                .va = @intFromPtr(buf.ptr),
                .size = buf.len,
                .handle = self.allocs.items.len,
                .host_ptr = if (kind == .host_pinned or kind == .host_gpu_cached) buf.ptr else null,
                .kind = kind,
                .dev_idx = dev,
            };
        }
        fn importDmabuf(_: *anyopaque, _: u32, _: i32, _: usize) hal.Error!hal.GpuBuf {
            return error.Unsupported;
        }
        fn freeMem(_: *anyopaque, _: hal.GpuBuf) void {}
        fn enablePeer(_: *anyopaque, _: u32, _: u32, buf: hal.GpuBuf) hal.Error!u64 {
            return buf.va;
        }
        fn loadHsaco(_: *anyopaque, _: u32, _: []const u8) hal.Error!hal.ModuleHandle {
            return error.Unsupported;
        }
        fn getKernel(_: *anyopaque, _: hal.ModuleHandle, _: [:0]const u8) hal.Error!hal.KernelDesc {
            return error.Unsupported;
        }
        fn createQueue(_: *anyopaque, dev: u32, _: hal.QueuePriority) hal.Error!hal.QueueHandle {
            return .{ .dev_idx = dev, .idx = 1 };
        }
        fn destroyQueue(_: *anyopaque, _: hal.QueueHandle) void {}
        fn submitKernel(_: *anyopaque, _: hal.QueueHandle, _: hal.KernelDesc, _: [3]u32, _: [3]u32, _: u32, _: []const u8, _: ?*hal.Signal) hal.Error!void {}
        fn submitKernelEx(_: *anyopaque, _: hal.QueueHandle, _: hal.KernelDesc, _: [3]u32, _: [3]u32, _: u32, _: []const u8, _: ?*hal.Signal, _: hal.DispatchOpts) hal.Error!void {}
        fn flushQueue(_: *anyopaque, _: hal.QueueHandle) void {}
        fn submitBarrier(_: *anyopaque, _: hal.QueueHandle, _: []const hal.Signal, sig: ?*hal.Signal) hal.Error!void {
            if (sig) |s| s.host_ptr.?.* = 0;
        }
        fn waitSignal(_: *anyopaque, _: hal.QueueHandle, _: *hal.Signal, _: u64) hal.Error!void {}
        fn pollSignal(_: *anyopaque, _: *const hal.Signal) bool {
            return true;
        }
        fn submitCopyAsync(_: *anyopaque, _: hal.QueueHandle, _: u64, _: u64, _: usize, sig: ?*hal.Signal) hal.Error!void {
            if (sig) |s| s.host_ptr.?.* = 0;
        }
        fn submitCopyBatchAsync(_: *anyopaque, _: hal.QueueHandle, _: u64, _: u64, _: u32, sig: ?*hal.Signal) hal.Error!void {
            if (sig) |s| s.host_ptr.?.* = 0;
        }
        fn copyH2D(_: *anyopaque, buf: hal.GpuBuf, off: usize, src: []const u8) hal.Error!void {
            const dst: [*]u8 = @ptrFromInt(buf.va);
            @memcpy(dst[off .. off + src.len], src);
        }
        fn copyD2H(_: *anyopaque, dst: []u8, buf: hal.GpuBuf, off: usize) hal.Error!void {
            const src: [*]const u8 = @ptrFromInt(buf.va);
            @memcpy(dst, src[off .. off + dst.len]);
        }
        fn allocSignal(ctx_p: *anyopaque, _: u32) hal.Error!hal.Signal {
            const self: *@This() = @ptrCast(@alignCast(ctx_p));
            const idx = self.next_sig % self.sig_vals.len;
            self.next_sig += 1;
            self.sig_vals[idx] = 1;
            return .{
                .handle_va = @intFromPtr(&self.sig_vals[idx]) - 8,
                .host_ptr = @ptrCast(&self.sig_vals[idx]),
            };
        }
        fn freeSignal(_: *anyopaque, _: u32, _: hal.Signal) void {}
        fn simdCount(_: *anyopaque, _: u32) u32 {
            return 144;
        }
        fn gfxTarget(_: *anyopaque, _: u32) u32 {
            return 100300;
        }
        fn beginGraph(_: *anyopaque, _: hal.QueueHandle, _: *hal.AqlGraph) hal.Error!void {}
        fn endGraph(_: *anyopaque, _: hal.QueueHandle) hal.Error!void {}
        fn replayGraph(_: *anyopaque, _: hal.QueueHandle, _: *const hal.AqlGraph, _: ?*hal.Signal) hal.Error!void {}
        fn sdmaSupported(_: *anyopaque, _: u32, _: hal.SdmaLane) bool {
            return false;
        }

        const vtable = hal.DeviceHAL.VTable{
            .initDevices = initDevices,
            .deinit = deinitFn,
            .allocMem = allocMem,
            .importDmabuf = importDmabuf,
            .freeMem = freeMem,
            .enablePeerAccess = enablePeer,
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
            .beginGraphCapture = beginGraph,
            .endGraphCapture = endGraph,
            .replayGraph = replayGraph,
            .sdmaSupported = sdmaSupported,
        };
    };

    var mock = MockLoaderHal{ .allocator = allocator };
    defer mock.deinit();
    const dev = hal.DeviceHAL{ .ctx = &mock, .vtable = &MockLoaderHal.vtable };

    var w = try initFromFitqShardedEx(allocator, dev, 0, .device_cached, fitq_path, .{
        .moe_offload_vram_slots_per_layer = 8,
        .moe_offload_ram_slots_per_layer = 6,
        .moe_offload_disk_path = disk_path,
    }, 1, 0);
    defer w.deinit();

    // Verify exact per-layer FITQ page-size measurement & non-inclusive RAM planning across TP=1 and TP=4.
    const pb_tp1 = (try weights.readPackPageBytesPerLayer(allocator, fitq_path, &w.mc, 1, 0)).?;
    defer allocator.free(pb_tp1);
    try std.testing.expectEqual(w.expert_pager.?.core.num_layers, pb_tp1.len);
    for (pb_tp1, 0..) |pb_l, l| {
        try std.testing.expectEqual(w.expert_pager.?.core.layers[l].page_bytes, pb_l);
    }
    const cold_ni_tp1 = (try weights.computePackColdRamNoSpillBytes(allocator, fitq_path, &w.mc, 1, 0, 8, true)).?;
    const cold_inc_tp1 = (try weights.computePackColdRamNoSpillBytes(allocator, fitq_path, &w.mc, 1, 0, 8, false)).?;
    try std.testing.expectEqual(cold_inc_tp1 / 2, cold_ni_tp1);
    const planned_ni_tp1 = try computeFitqPlannedRamBytes(allocator, fitq_path, &w.mc, 1, 0, .{
        .vram_slots_per_layer = 8,
        .ram_slots_per_layer = 8,
        .min_slots_per_layer = 8,
        .non_inclusive = true,
    });
    const planned_tp1_all_in_vram = try computeFitqPlannedRamBytes(allocator, fitq_path, &w.mc, 1, 0, .{
        .vram_slots_per_layer = 16,
        .min_slots_per_layer = 8,
        .non_inclusive = true,
    });
    try std.testing.expectEqual(cold_ni_tp1, planned_ni_tp1);
    try std.testing.expectEqual(@as(u64, 0), planned_tp1_all_in_vram);

    for (0..2) |rk| {
        const pb_tp2 = (try weights.readPackPageBytesPerLayer(allocator, fitq_path, &w.mc, 2, @intCast(rk))).?;
        defer allocator.free(pb_tp2);
        try std.testing.expectEqual(pb_tp1.len, pb_tp2.len);
        for (pb_tp2, 0..) |pb_l, l| {
            try std.testing.expect(pb_l > 0);
            try std.testing.expect(pb_l < pb_tp1[l]);
        }
    }
    const cold_tp2 = (try weights.computePackColdRamNoSpillBytes(allocator, fitq_path, &w.mc, 2, 0, 8, true)).?;
    try std.testing.expect(cold_tp2 > 0 and cold_tp2 < cold_ni_tp1);

    try std.testing.expect(w.expert_pager != null);
    try std.testing.expect(w.q_copy != null);
    try std.testing.expect(w.layers[0].moe.w13.isFitq());
    try std.testing.expectEqual(@as(u8, 0b111), w.layers[0].moe.w13.fitq_code_mask);
    try std.testing.expectEqual(@as(u8, 0b111), w.layers[0].moe.w2.fitq_code_mask);
    try std.testing.expect(w.layers[0].moe.w2.fitq_has_out_rot);
    try std.testing.expect(w.layers[0].moe.w13.fitq_desc0.sign_in_va != 0);

    // Prepare experts across multiple cycles and inspect patched device Hix2FitqDesc tables.
    var ep = &(w.expert_pager.?);
    try ep.prepareLayerExperts(0, &.{ 0, 1, 2, 3, 4, 5, 6, 7 }, null);
    try ep.prepareLayerExperts(0, &.{ 8, 9, 10, 11, 12, 13, 14, 15 }, null);
    ep.unpinLayer(0);

    var d13_tbl: [16]abi.Hix2FitqDesc = undefined;
    var d2_tbl: [16]abi.Hix2FitqDesc = undefined;
    try dev.copyD2H(std.mem.sliceAsBytes(&d13_tbl), w.weights_arena.buf, w.layers[0].moe.w13.descs.offset);
    try dev.copyD2H(std.mem.sliceAsBytes(&d2_tbl), w.weights_arena.buf, w.layers[0].moe.w2.descs.offset);
    for (8..16) |eid| {
        try std.testing.expect(d13_tbl[eid].qdata_va != 0);
        try std.testing.expect(d13_tbl[eid].eff_scale_va > d13_tbl[eid].qdata_va);
        try std.testing.expectEqual(w.layers[0].moe.w13.fitq_desc0.sign_in_va, d13_tbl[eid].sign_in_va);
        try std.testing.expect(d13_tbl[eid].out_signs_va > d13_tbl[eid].eff_scale_va);
        try std.testing.expect(d2_tbl[eid].qdata_va > d13_tbl[eid].out_signs_va);
        try std.testing.expect(d2_tbl[eid].sign_in_va > d2_tbl[eid].eff_scale_va);
        try std.testing.expect(d2_tbl[eid].out_signs_va > d2_tbl[eid].sign_in_va);
    }
    const st = ep.snapshotStats();
    try std.testing.expect(st.bytes_disk_read > 0);
    try std.testing.expect(st.evictions_clean >= 8);
    if (ep.core.non_inclusive) {
        try std.testing.expect(st.evictions_demote_d2h > 0);
        try std.testing.expect(st.ram_slabs_released >= 4);
    }
    try std.testing.expectEqual(@as(u64, 0), st.evictions_dirty_d2h);

    var w_he = try initFromFitqShardedEx(allocator, dev, 0, .device_cached, fitq_path, .{
        .host_embed = true,
    }, 1, 0);
    defer w_he.deinit();
    try std.testing.expect(w_he.host_embed);
    try std.testing.expect(w_he.host_embed_buf != null);
    try std.testing.expectEqual(w_he.host_embed_buf.?.va, w_he.embed_row_i8.va);
    try std.testing.expect(w_he.embed_row_scale.va > w_he.embed_row_i8.va);
}

test "buildFitqMoeOffloadConfig forwards SSD cache options" {
    const oc = buildFitqMoeOffloadConfig(0, .device_cached, .{
        .moe_offload_vram_mb = 512,
        .moe_offload_ram_mb = 1024,
        .moe_ssd_cache_dir = "/nvme/hix2-cache",
        .moe_ssd_offload = true,
    }, 4);
    try std.testing.expectEqualStrings("/nvme/hix2-cache", oc.ssd_cache_dir.?);
    try std.testing.expectEqual(@as(?bool, true), oc.ssd_offload);
    try std.testing.expect(oc.resolveSsdOffload());
}
