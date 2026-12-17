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

    fn encodeF32SliceToPlain8Desc(
        self: *FitqCtx,
        full_f32: []const f32,
        k_full: u32,
        row_ranges: []const QuantBlobShard.RowRange,
        r_out: u32,
        k_lo: u32,
        k_out: u32,
    ) !abi.Hix2FitqDesc {
        if ((r_out % TILE_HW) != 0 or (k_out % TILE_HW) != 0) return error.InvalidFitqShape;
        const n_elem: usize = @as(usize, r_out) * k_out;
        const q_u8 = try self.allocator.alloc(u8, n_elem);
        defer self.allocator.free(q_u8);
        const eff_sc = try self.allocator.alloc(f32, r_out);
        defer self.allocator.free(eff_sc);

        var row_dst: usize = 0;
        for (row_ranges) |rg| {
            for (0..rg.row_count) |ri| {
                const r_src = rg.row_start + ri;
                const src_row = full_f32[@as(usize, r_src) * k_full + k_lo ..][0..k_out];
                var amax: f32 = 0.0;
                for (src_row) |v| amax = @max(amax, @abs(v));
                const sc: f32 = if (amax > 0.0) amax / 127.0 else 0.0;
                const inv: f32 = if (amax > 0.0) 127.0 / amax else 0.0;
                eff_sc[row_dst] = sc;
                const dst_row = q_u8[row_dst * k_out ..][0..k_out];
                for (src_row, 0..) |v, c| {
                    const q_i = @as(i32, @intFromFloat(@round(v * inv)));
                    const clamped: i8 = @intCast(std.math.clamp(q_i, -127, 127));
                    dst_row[c] = @as(u8, @bitCast(clamped)) ^ 0x80;
                }
                row_dst += 1;
            }
        }

        const q_sl = try self.uploadSlice(q_u8, 64);
        const eff_sl = try self.uploadSlice(std.mem.sliceAsBytes(eff_sc), 64);
        return .{
            .qdata_va = q_sl.va,
            .eff_scale_va = eff_sl.va,
            .sign_in_va = 0,
            .out_signs_va = 0,
            .r_total = r_out,
            .k_cols = k_out,
            .code = abi.HIX2_FITQ_CODE_PLAIN8,
            .rot_in = 1,
            .rot_out = 1,
            .flags = 0,
            .pad = .{ 0, 0 },
        };
    }

    fn buildSingleMatrixDesc(
        self: *FitqCtx,
        rec: *const fitq.TensorRecord,
        shard: QuantBlobShard,
    ) !abi.Hix2FitqDesc {
        if (rec.shape.len != 2) return error.InvalidFitqShape;
        const n_full: u32 = @intCast(rec.shape[0]);
        const k_full: u32 = @intCast(rec.shape[1]);

        var row_ranges_buf: [8]QuantBlobShard.RowRange = undefined;
        var row_ranges: []const QuantBlobShard.RowRange = &.{};
        var r_out: u32 = n_full;
        var k_lo: u32 = 0;
        var k_out: u32 = k_full;

        switch (shard) {
            .full, .expert_shard => {
                row_ranges_buf[0] = .{ .row_start = 0, .row_count = n_full };
                row_ranges = row_ranges_buf[0..1];
            },
            .row_shard => |rs| {
                if ((rs.row_lo % TILE_HW) != 0 or (rs.row_count % TILE_HW) != 0 or rs.row_lo + rs.row_count > n_full) {
                    return error.InvalidRowSlice;
                }
                row_ranges_buf[0] = .{ .row_start = rs.row_lo, .row_count = rs.row_count };
                row_ranges = row_ranges_buf[0..1];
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
                row_ranges = row_ranges_buf[0..rrs.len];
                r_out = sum_r;
            },
            .split_half_row_shard => |shrs| {
                if ((shrs.half_rows * 2 != n_full) or (shrs.part_off % TILE_HW) != 0 or (shrs.part_len % TILE_HW) != 0 or shrs.part_off + shrs.part_len > shrs.half_rows) {
                    return error.InvalidRowSlice;
                }
                row_ranges_buf[0] = .{ .row_start = shrs.part_off, .row_count = shrs.part_len };
                row_ranges_buf[1] = .{ .row_start = shrs.half_rows + shrs.part_off, .row_count = shrs.part_len };
                row_ranges = row_ranges_buf[0..2];
                r_out = shrs.part_len * 2;
            },
            .k_shard => |ks| {
                if ((ks.k_lo % TILE_HW) != 0 or (ks.k_slice % TILE_HW) != 0 or ks.k_lo + ks.k_slice > k_full) {
                    return error.InvalidKSlice;
                }
                row_ranges_buf[0] = .{ .row_start = 0, .row_count = n_full };
                row_ranges = row_ranges_buf[0..1];
                k_lo = ks.k_lo;
                k_out = ks.k_slice;
            },
        }

        var code_id: u32 = undefined;
        var w_words: usize = 0;
        var unit: f32 = 1.0;
        var rot_in: u32 = 1;
        var rot_out: u32 = 1;
        var sign_in_name: ?[]const u8 = null;
        var s_row_span: fitq.PartSpan = undefined;
        var out_signs_span: ?fitq.PartSpan = null;
        var data_span: fitq.PartSpan = undefined;

        switch (rec.payload) {
            .exact => {
                const full_f32 = try self.ff.decodeMatrixToF32(self.allocator, rec.name);
                defer self.allocator.free(full_f32);
                return try self.encodeF32SliceToPlain8Desc(full_f32, k_full, row_ranges, r_out, k_lo, k_out);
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

        const out_rot_straddle = rot_out > 1 and blk_or: {
            for (row_ranges) |rg| {
                if ((rg.row_start % rot_out) != 0 or (rg.row_count % rot_out) != 0) break :blk_or true;
            }
            break :blk_or false;
        };
        const in_rot_straddle = rot_in > 1 and ((k_lo % rot_in) != 0 or (k_out % rot_in) != 0);
        if (rot_in > 4096 or rot_out > 128 or in_rot_straddle or out_rot_straddle) {
            const full_f32 = try self.ff.decodeMatrixToF32(self.allocator, rec.name);
            defer self.allocator.free(full_f32);
            return try self.encodeF32SliceToPlain8Desc(full_f32, k_full, row_ranges, r_out, k_lo, k_out);
        }

        // Compute eff_scale[r_out] = unit * f16_to_f32(s_row[r])
        const srow_u16 = try self.ff.partU16Slice(s_row_span);
        const eff_sc = try self.allocator.alloc(f32, r_out);
        defer self.allocator.free(eff_sc);
        var rd: usize = 0;
        for (row_ranges) |rg| {
            for (0..rg.row_count) |ri| {
                eff_sc[rd] = unit * fitq.f16ToF32(srow_u16[rg.row_start + ri]);
                rd += 1;
            }
        }
        const eff_sl = try self.uploadSlice(std.mem.sliceAsBytes(eff_sc), 64);
        const sign_in_va = try self.uploadSignIn(sign_in_name, k_lo, k_out, rot_in);

        var out_signs_va: u64 = 0;
        if (rot_out > 1) {
            const os_span = out_signs_span orelse return error.MissingFitqOutSigns;
            const src_words = try self.ff.partU32Words(os_span);
            const sliced_os = try sliceSignBits(self.allocator, src_words, row_ranges);
            defer self.allocator.free(sliced_os);
            const os_sl = try self.uploadSlice(std.mem.sliceAsBytes(sliced_os), 64);
            out_signs_va = os_sl.va;
        }

        const qdata_bytes: []const u8 = blk: {
            if (code_id == abi.HIX2_FITQ_CODE_PLAIN8) {
                const src = self.ff.partBytes(data_span);
                if (k_lo == 0 and k_out == k_full and row_ranges.len == 1 and row_ranges[0].row_start == 0 and row_ranges[0].row_count == n_full) {
                    const sl = try self.uploadSlice(src, 64);
                    return .{
                        .qdata_va = sl.va,
                        .eff_scale_va = eff_sl.va,
                        .sign_in_va = sign_in_va,
                        .out_signs_va = out_signs_va,
                        .r_total = r_out,
                        .k_cols = k_out,
                        .code = code_id,
                        .rot_in = rot_in,
                        .rot_out = rot_out,
                        .flags = if (rot_out > 1) abi.HIX2_FITQ_FLAG_OUT_ROT else 0,
                        .pad = .{ 0, 0 },
                    };
                }
                const dst = try self.allocator.alloc(u8, @as(usize, r_out) * k_out);
                defer self.allocator.free(dst);
                var row_dst: usize = 0;
                for (row_ranges) |rg| {
                    for (0..rg.row_count) |ri| {
                        const r_src = rg.row_start + ri;
                        @memcpy(dst[row_dst * k_out ..][0..k_out], src[@as(usize, r_src) * k_full + k_lo ..][0..k_out]);
                        row_dst += 1;
                    }
                }
                const sl = try self.uploadSlice(dst, 64);
                return .{
                    .qdata_va = sl.va,
                    .eff_scale_va = eff_sl.va,
                    .sign_in_va = sign_in_va,
                    .out_signs_va = out_signs_va,
                    .r_total = r_out,
                    .k_cols = k_out,
                    .code = code_id,
                    .rot_in = rot_in,
                    .rot_out = rot_out,
                    .flags = if (rot_out > 1) abi.HIX2_FITQ_FLAG_OUT_ROT else 0,
                    .pad = .{ 0, 0 },
                };
            } else {
                const src = self.ff.partBytes(data_span);
                const tile_bytes = w_words * 4;
                const k_tiles_full: usize = k_full / 16;
                const k_tiles_out: usize = k_out / 16;
                const kt_lo: usize = k_lo / 16;
                if (k_lo == 0 and k_out == k_full and row_ranges.len == 1 and row_ranges[0].row_start == 0 and row_ranges[0].row_count == n_full) {
                    break :blk src;
                }
                const rt_out_total: usize = r_out / 16;
                const dst = try self.allocator.alloc(u8, rt_out_total * k_tiles_out * tile_bytes);
                errdefer self.allocator.free(dst);
                var rt_dst: usize = 0;
                for (row_ranges) |rg| {
                    const rt0 = rg.row_start / 16;
                    const rt_cnt = rg.row_count / 16;
                    if (k_lo == 0 and k_out == k_full) {
                        const row_tile_bytes = k_tiles_full * tile_bytes;
                        @memcpy(dst[rt_dst * row_tile_bytes ..][0 .. rt_cnt * row_tile_bytes], src[rt0 * row_tile_bytes ..][0 .. rt_cnt * row_tile_bytes]);
                        rt_dst += rt_cnt;
                    } else {
                        const copy_bytes = k_tiles_out * tile_bytes;
                        for (0..rt_cnt) |tri| {
                            const src_off = ((rt0 + tri) * k_tiles_full + kt_lo) * tile_bytes;
                            const dst_off = rt_dst * k_tiles_out * tile_bytes;
                            @memcpy(dst[dst_off..][0..copy_bytes], src[src_off..][0..copy_bytes]);
                            rt_dst += 1;
                        }
                    }
                }
                const sl = try self.uploadSlice(dst, 64);
                self.allocator.free(dst);
                return .{
                    .qdata_va = sl.va,
                    .eff_scale_va = eff_sl.va,
                    .sign_in_va = sign_in_va,
                    .out_signs_va = out_signs_va,
                    .r_total = r_out,
                    .k_cols = k_out,
                    .code = code_id,
                    .rot_in = rot_in,
                    .rot_out = rot_out,
                    .flags = if (rot_out > 1) abi.HIX2_FITQ_FLAG_OUT_ROT else 0,
                    .pad = .{ 0, 0 },
                };
            }
        };

        const q_sl = try self.uploadSlice(qdata_bytes, 64);
        return .{
            .qdata_va = q_sl.va,
            .eff_scale_va = eff_sl.va,
            .sign_in_va = sign_in_va,
            .out_signs_va = out_signs_va,
            .r_total = r_out,
            .k_cols = k_out,
            .code = code_id,
            .rot_in = rot_in,
            .rot_out = rot_out,
            .flags = if (rot_out > 1) abi.HIX2_FITQ_FLAG_OUT_ROT else 0,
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

    fn uploadEmbed(self: *FitqCtx, name: []const u8) !struct { i8_sl: arena_mod.VramSlice, sc_sl: arena_mod.VramSlice } {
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
                return .{
                    .i8_sl = try self.uploadSlice(i8_buf, 128),
                    .sc_sl = try self.uploadSlice(self.ff.partBytes(ir.scale), 128),
                };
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
                return .{
                    .i8_sl = try self.uploadSlice(i8_buf, 128),
                    .sc_sl = try self.uploadSlice(std.mem.sliceAsBytes(sc_buf), 128),
                };
            },
        }
    }
};

fn estimateFitqArenaBytes(ff: *const fitq.FitqFile, mc: *const model_config.ModelConfig, sh: types.Qwen4ShardingPlan, tp_world: u32) u64 {
    var payload_sum: u64 = 0;
    var row_scale_f32_extra: u64 = 0;
    var n_matrices: u64 = 0;
    for (ff.records) |rec| {
        if (rec.is_unknown or ff.isMtpRecord(&rec)) continue;
        if (rec.role == .vision or rec.role == .table) continue;
        var rec_bytes: u64 = 0;
        for (rec.parts) |p| rec_bytes += p.span.nbytes;
        if (rec.payload == .@"packed" and rec.shape.len == 2 and
            (rec.payload.@"packed".rot_in > 4096 or (tp_world > 1 and !sh.moe_ep and rec.role == .experts)))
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
    return base_tp + hc_bytes + emb_extra + n_matrices * 256 + 128 * 1024 * 1024;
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

pub fn readFitqVramInfo(
    allocator: std.mem.Allocator,
    fitq_path: []const u8,
    tp_world: u32,
) !weights.PackVramInfo {
    var opened = try openFitqAndLoadConfig(allocator, fitq_path);
    defer opened.ff.deinit();
    try weights.validateQwen4LoadInvariants(&opened.mc);
    const w: u32 = @max(@as(u32, 1), tp_world);
    const sh = try types.Qwen4ShardingPlan.initWithOptions(&opened.mc, w, 0, .{
        .allow_hc_shard = false,
        .allow_moe_ep = types.Qwen4ShardingPlan.resolveAllowMoeEp(&opened.mc, w),
    });
    const w_bytes = estimateFitqArenaBytes(&opened.ff, &opened.mc, sh, w);
    return .{
        .mc = opened.mc,
        .full_weights_bytes = w_bytes,
        .offloaded_weights_bytes = w_bytes,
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
    const sh = try types.Qwen4ShardingPlan.initWithOptions(&opened.mc, w, 0, .{
        .allow_hc_shard = false,
        .allow_moe_ep = types.Qwen4ShardingPlan.resolveAllowMoeEp(&opened.mc, w),
    });
    const w_bytes = estimateFitqArenaBytes(&opened.ff, &opened.mc, sh, w) +
        (if (moe_offload_vram_mb > 0) @as(u64, moe_offload_vram_mb) * 1024 * 1024 else 0);
    return try weights.estimateServingVramFromConfig(&opened.mc, w_bytes, max_seq, max_chunk, kv_mode, w, false);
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

    if (cfg.moeOffloadEnabled()) return error.UnsupportedQuantMethod;
    if (cfg.ple_storage == .disk) return error.UnsupportedQuantMethod;
    if (cfg.mtp_model_path != null or cfg.speculator_mode == .mtp) return error.UnsupportedQuantMethod;
    const allow_moe_ep = types.Qwen4ShardingPlan.resolveAllowMoeEp(&mc, tp_world);
    const sh = try types.Qwen4ShardingPlan.initWithOptions(&mc, tp_world, tp_rank, .{
        .allow_hc_shard = false,
        .allow_moe_ep = allow_moe_ep,
    });
    if (tp_rank == 0 and tp_world > 1) {
        std.log.info(
            "qwen4 tp sharding: world={d} moe_ep={} ep_experts={d}/{d} inter_local={d} hc_sharded={}",
            .{ tp_world, sh.moe_ep, sh.n_routed_experts_local, mc.n_routed_experts, sh.inter_local, sh.hc_sharded },
        );
    }

    const vram_bytes = estimateFitqArenaBytes(&ff, &mc, sh, tp_world);
    var weights_arena = try arena_mod.VramArena.init(device, dev_idx, vram_bytes, mem_kind);
    errdefer weights_arena.deinit(device);

    const num_layers: usize = @intCast(mc.num_hidden_layers);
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
    };
    defer ctx.sign_cache.deinit();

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
        const w13_shard: QuantBlobShard = if (sh.moe_ep)
            .{ .expert_shard = .{ .ep_world = sh.moe_ep_world, .ep_rank = sh.moe_ep_rank } }
        else
            .{ .split_half_row_shard = .{ .half_rows = mc.intermediate_size, .part_off = moe_sh.off, .part_len = moe_sh.len } };
        const w2_shard: QuantBlobShard = if (sh.moe_ep)
            .{ .expert_shard = .{ .ep_world = sh.moe_ep_world, .ep_rank = sh.moe_ep_rank } }
        else
            .{ .k_shard = .{ .k_lo = moe_sh.off, .k_slice = moe_sh.len } };

        lw.moe = .{
            .gate = try ctx.uploadExactOrConvertedF16(try ctx.layerName(&nbuf, l, "mlp.gate.weight")),
            .sh_gate_w = try ctx.uploadExactOrConvertedF16(try ctx.layerName(&nbuf, l, "mlp.shared_expert_gate.weight")),
            .w13 = try ctx.uploadExperts(l, true, w13_shard),
            .w2 = try ctx.uploadExperts(l, false, w2_shard),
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
