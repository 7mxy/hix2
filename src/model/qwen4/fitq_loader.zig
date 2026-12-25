// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the hix2 project
//
// Attribution:
//   Loads FITQ v1.x checkpoints (`Morrowmake/fitq` FORMAT.md CC-BY-4.0;
//   codebooks/reference Apache-2.0) directly into Qwen4Weights VRAM arenas.

const std = @import("std");
const abi = @import("abi");
const hal = @import("../../hal/hal.zig");
const KvPagerMod = @import("../../mem/kv_pager.zig");
const model_config = @import("../../loader/model_config.zig");
const fitq = @import("../../loader/fitq.zig");
const expert_pager = @import("../../mem/expert_pager.zig");
const types = @import("types.zig");
const ngram = @import("ngram.zig");
const util = @import("util").common;
const weights = @import("weights.zig");
const fitq_common = @import("fitq_common.zig");

pub const QuantBlobShard = fitq_common.QuantBlobShard;
pub const sliceSignBits = fitq_common.sliceSignBits;
pub const v5MirrorFromFitqDesc = fitq_common.v5MirrorFromFitqDesc;
pub const fitqMoeShardsForLayer = fitq_common.fitqMoeShardsForLayer;
pub const freePleWeights = fitq_common.freePleWeights;
pub const buildFitqMoeOffloadConfig = fitq_common.buildFitqMoeOffloadConfig;

const v1_codec_opts: fitq_common.CodecOptions = .{
    .plain8_code_id = abi.HIX2_FITQ_CODE_PLAIN8,
    .max_rot_in = 4096,
    .max_rot_out = 128,
    .flag_base = 0,
    .scale_is_f32 = false,
    .pad_unit_in_desc = false,
    .tag = "fitq",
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

const Fitq1Source = struct {
    ff: *const fitq.FitqFile,

    pub fn names(self: *const Fitq1Source) !fitq_common.ModelNames {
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

    pub fn recordMetaAt(self: *const Fitq1Source, idx: usize) fitq_common.RecordMeta {
        return self.metaFromRecord(&self.ff.records[idx]);
    }

    pub fn hasRecord(self: *const Fitq1Source, name: []const u8) bool {
        return self.ff.getRecord(name) != null;
    }

    pub fn lookupMeta(self: *const Fitq1Source, name: []const u8) !fitq_common.RecordMeta {
        const rec = try self.ff.requireRecord(name);
        return self.metaFromRecord(rec);
    }

    pub fn openPleShardFd(self: *const Fitq1Source, allocator: std.mem.Allocator, shard_idx: usize) !util.Fd {
        _ = allocator;
        if (shard_idx != 0) return error.InvalidShardIndex;
        const path_z = try std.posix.toPosixPath(self.ff.path);
        return try util.openFd(&path_z, .read, 0);
    }

    pub fn pleCacheDir(self: *const Fitq1Source) []const u8 {
        return std.fs.path.dirname(self.ff.path) orelse "/tmp";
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

    fn metaFromRecord(self: *const Fitq1Source, rec: *const fitq.TensorRecord) fitq_common.RecordMeta {
        var shape: [8]usize = @splat(0);
        const rank: u8 = @intCast(@min(rec.shape.len, 8));
        for (0..rank) |i| shape[i] = @intCast(rec.shape[i]);

        var payload_bytes: u64 = 0;
        for (rec.parts) |p| payload_bytes += p.span.nbytes;

        var m: fitq_common.RecordMeta = .{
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
                m.code_id = codeToAbiId(pk.code);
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
            .signs => |sg| {
                m.signs_bits_bytes = self.ff.partBytes(sg.bits);
            },
            else => {},
        }
        return m;
    }
};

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

pub fn measureFitqPageBytesPerLayer(
    allocator: std.mem.Allocator,
    ff: *const fitq.FitqFile,
    mc: *const model_config.ModelConfig,
    sh: types.Qwen4ShardingPlan,
) ![]usize {
    const src = Fitq1Source{ .ff = ff };
    return try fitq_common.measurePageBytesPerLayer(Fitq1Source, allocator, &src, mc, sh, v1_codec_opts);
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
    var opened = try openFitqAndLoadConfig(allocator, fitq_path);
    defer opened.ff.deinit();
    const src = Fitq1Source{ .ff = &opened.ff };
    return try fitq_common.computeColdRamNoSpillBytesFromSource(
        Fitq1Source,
        allocator,
        &src,
        mc,
        tp_world,
        moe_offload_vram_mb,
        min_slots_per_layer,
        non_inclusive,
        v1_codec_opts,
    );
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
    const src = Fitq1Source{ .ff = &opened.ff };
    return try fitq_common.readVramInfoFromSource(Fitq1Source, allocator, &src, &opened.mc, tp_world, v1_codec_opts);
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
    const src = Fitq1Source{ .ff = &opened.ff };
    return try fitq_common.estimateServingVramFromSourceTp(
        Fitq1Source,
        &src,
        &opened.mc,
        max_seq,
        max_chunk,
        moe_offload_vram_mb,
        kv_mode,
        tp_world,
        v1_codec_opts,
    );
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

    const src = Fitq1Source{ .ff = &ff };
    return try fitq_common.loadQwen4WeightsFromSource(
        Fitq1Source,
        allocator,
        device,
        dev_idx,
        mem_kind,
        &src,
        mc,
        cfg,
        tp_world,
        tp_rank,
        t_open0,
        v1_codec_opts,
    );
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
    try std.testing.expectEqual(@as(u32, 0b111), w.layers[0].moe.w13.fitq_code_mask);
    try std.testing.expectEqual(@as(u32, 0b111), w.layers[0].moe.w2.fitq_code_mask);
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
