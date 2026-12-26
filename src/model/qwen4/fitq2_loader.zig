// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the hix2 project
//
// Attribution:
//   Loads FITQ 2.0 directory checkpoints (`Morrowmake/fitq` FITQ 2.0 specification,
//   CC-BY-4.0 format & Apache-2.0 reference decoders) directly into Qwen4Weights
//   VRAM arenas and MoeExpertPager host/SSD slabs.

const std = @import("std");
const abi = @import("abi");
const hal = @import("../../hal/hal.zig");
const KvPagerMod = @import("../../mem/kv_pager.zig");
const model_config = @import("../../loader/model_config.zig");
const fitq = @import("../../loader/fitq.zig");
const fitq2 = @import("../../loader/fitq2.zig");
const types = @import("types.zig");
const ngram = @import("ngram.zig");
const util = @import("util").common;
const weights = @import("weights.zig");
const fitq_common = @import("fitq_common.zig");

pub const QuantBlobShard = fitq_common.QuantBlobShard;

const v2_codec_opts: fitq_common.CodecOptions = .{
    .plain8_code_id = abi.HIX2_FITQ_CODE_V2_PLAIN8,
    .max_rot_in = 16384,
    .max_rot_out = 128,
    .flag_base = abi.HIX2_FITQ_FLAG_V2,
    .scale_is_f32 = true,
    .pad_unit_in_desc = true,
    .tag = "fitq2",
};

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

fn decodeExactDataToF32Alloc(allocator: std.mem.Allocator, dtype: fitq.ExactDType, data: []const u8, elems: usize) ![]f32 {
    const bsz = dtype.byteSize();
    if (data.len < elems * bsz) return error.InvalidFitqShape;
    const out = try allocator.alloc(f32, elems);
    errdefer allocator.free(out);
    for (0..elems) |i| {
        const p = data[i * bsz ..];
        out[i] = switch (dtype) {
            .BOOL, .U8 => @floatFromInt(p[0]),
            .I8 => @floatFromInt(@as(i8, @bitCast(p[0]))),
            .F8_E4M3 => fitq.f8E4M3ToF32(p[0]),
            .F8_E5M2 => fitq.f8E5M2ToF32(p[0]),
            .U16 => @floatFromInt(std.mem.readInt(u16, p[0..2], .little)),
            .I16 => @floatFromInt(std.mem.readInt(i16, p[0..2], .little)),
            .F16 => fitq.f16ToF32(std.mem.readInt(u16, p[0..2], .little)),
            .BF16 => fitq.bf16ToF32(std.mem.readInt(u16, p[0..2], .little)),
            .U32 => @floatFromInt(std.mem.readInt(u32, p[0..4], .little)),
            .I32 => @floatFromInt(std.mem.readInt(i32, p[0..4], .little)),
            .F32 => @bitCast(std.mem.readInt(u32, p[0..4], .little)),
            .U64 => @floatFromInt(std.mem.readInt(u64, p[0..8], .little)),
            .I64 => @floatFromInt(std.mem.readInt(i64, p[0..8], .little)),
            .F64 => @floatCast(@as(f64, @bitCast(std.mem.readInt(u64, p[0..8], .little)))),
        };
    }
    return out;
}

fn headerRecordBytes(rec: *const fitq2.Record) u64 {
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
        .exact => blk: {
            var elems: u64 = 1;
            for (rec.shapeSlice()) |d| elems *= @intCast(d);
            const bsz: u64 = if (rec.dtype) |dt| dt.byteSize() else 0;
            break :blk elems * bsz;
        },
        .signs => ((@as(u64, rec.shape[0]) + 31) / 32) * 4,
        else => 0,
    };
}

pub const Fitq2Source = struct {
    head: *const fitq2.Head,
    c_opt: ?*const fitq2.Container = null,
    dir_path: []const u8 = "",

    pub fn openPleShardFd(self: *const Fitq2Source, allocator: std.mem.Allocator, shard_idx: usize) !util.Fd {
        if (shard_idx >= self.head.shards.len) return error.InvalidShardIndex;
        const sp = try std.fs.path.join(allocator, &.{ self.dir_path, self.head.shards[shard_idx].file });
        defer allocator.free(sp);
        const sp_z = try std.posix.toPosixPath(sp);
        return try util.openFd(&sp_z, .read, 0);
    }

    pub fn pleCacheDir(self: *const Fitq2Source) []const u8 {
        return if (self.dir_path.len > 0) self.dir_path else "/tmp";
    }

    fn findPartRef(refs: []const fitq2.PartRef, logical: []const u8) ?fitq2.PartRef {
        for (refs) |r| {
            if (std.mem.eql(u8, r.name, logical)) return r;
        }
        return null;
    }

    pub fn names(self: *const Fitq2Source) !fitq_common.ModelNames {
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

    pub fn recordMetaAt(self: *const Fitq2Source, idx: usize) fitq_common.RecordMeta {
        return self.metaFromRecord(&self.head.records[idx]);
    }

    pub fn hasRecord(self: *const Fitq2Source, name: []const u8) bool {
        return self.head.index().find(name) != null;
    }

    pub fn lookupMeta(self: *const Fitq2Source, name: []const u8) !fitq_common.RecordMeta {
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
            const n = rec.shape[0];
            const k = rec.shape[1];
            if (rec.parts.u8.len != n * k) return error.InvalidFitqShape;
            const scale_is_f32 = if (rec.parts.scale.len == n * 4)
                true
            else if (rec.parts.scale.len == n * 2)
                false
            else
                return error.InvalidFitqShape;
            const out_nk = try allocator.alloc(f32, n * k);
            for (0..n) |r| {
                const sc: f32 = if (scale_is_f32)
                    @bitCast(std.mem.readInt(u32, rec.parts.scale[r * 4 ..][0..4], .little))
                else
                    fitq.f16ToF32(std.mem.readInt(u16, rec.parts.scale[r * 2 ..][0..2], .little));
                for (0..k) |col| {
                    const q_i: i32 = @as(i32, rec.parts.u8[r * k + col]) - 128;
                    out_nk[r * k + col] = @as(f32, @floatFromInt(q_i)) * sc;
                }
            }
            return out_nk;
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

    fn metaFromRecord(self: *const Fitq2Source, rec: *const fitq2.Record) fitq_common.RecordMeta {
        const is_vision_or_table = std.mem.eql(u8, rec.role, "vision") or std.mem.eql(u8, rec.role, "table");
        const is_mtp = std.mem.eql(u8, rec.role, "mtp") or std.mem.eql(u8, rec.role, "drafter");
        var m: fitq_common.RecordMeta = .{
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
            .signs => {
                if (self.c_opt != null) m.signs_bits_bytes = rec.parts.bits;
            },
            else => {},
        }
        return m;
    }
};

fn openFitq2HeaderAndConfig(
    allocator: std.mem.Allocator,
    fitq2_path: []const u8,
) !struct { hdr: fitq2.Header, mc: model_config.ModelConfig } {
    var threaded = std.Io.Threaded.init_single_threaded;
    const io = threaded.io();
    const dir_path = fitq2DirPath(fitq2_path);
    var hdr = try fitq2.readHeader(allocator, io, dir_path, null);
    errdefer hdr.deinit();

    var mc = (try model_config.loadFromDir(allocator, io, dir_path)) orelse return error.MissingConfigJson;
    mc.quant_format = .fitq;
    mc.quant_version = 2;
    return .{ .hdr = hdr, .mc = mc };
}

pub fn measureFitq2PageBytesPerLayer(
    allocator: std.mem.Allocator,
    head: *const fitq2.Head,
    mc: *const model_config.ModelConfig,
    sh: types.Qwen4ShardingPlan,
) ![]usize {
    const src = Fitq2Source{ .head = head };
    return try fitq_common.measurePageBytesPerLayer(Fitq2Source, allocator, &src, mc, sh, v2_codec_opts);
}

pub fn readFitq2PageBytesPerLayer(
    allocator: std.mem.Allocator,
    fitq2_path: []const u8,
    mc: *const model_config.ModelConfig,
    tp_world: u32,
    tp_rank: u32,
) !?[]usize {
    if (mc.n_routed_experts == 0) return null;
    var opened = try openFitq2HeaderAndConfig(allocator, fitq2_path);
    defer opened.hdr.deinit();
    const w: u32 = @max(@as(u32, 1), tp_world);
    const sh_off = try types.Qwen4ShardingPlan.initWithOptions(mc, w, tp_rank, .{
        .allow_hc_shard = true,
        .allow_moe_ep = false,
    });
    return try measureFitq2PageBytesPerLayer(allocator, &opened.hdr.head, mc, sh_off);
}

pub fn computeFitq2ColdRamNoSpillBytes(
    allocator: std.mem.Allocator,
    fitq2_path: []const u8,
    mc: *const model_config.ModelConfig,
    tp_world: u32,
    moe_offload_vram_mb: usize,
    min_slots_per_layer: usize,
    non_inclusive: bool,
) !?u64 {
    if (mc.n_routed_experts == 0) return null;
    var opened = try openFitq2HeaderAndConfig(allocator, fitq2_path);
    defer opened.hdr.deinit();
    const src = Fitq2Source{ .head = &opened.hdr.head };
    return try fitq_common.computeColdRamNoSpillBytesFromSource(
        Fitq2Source,
        allocator,
        &src,
        mc,
        tp_world,
        moe_offload_vram_mb,
        min_slots_per_layer,
        non_inclusive,
        v2_codec_opts,
    );
}

pub fn readFitq2VramInfo(
    allocator: std.mem.Allocator,
    fitq2_path: []const u8,
    tp_world: u32,
) !weights.PackVramInfo {
    var opened = try openFitq2HeaderAndConfig(allocator, fitq2_path);
    defer opened.hdr.deinit();
    const src = Fitq2Source{ .head = &opened.hdr.head };
    return try fitq_common.readVramInfoFromSource(Fitq2Source, allocator, &src, &opened.mc, tp_world, v2_codec_opts);
}

pub fn estimateServingVramFromFitq2Tp(
    allocator: std.mem.Allocator,
    fitq2_path: []const u8,
    max_seq: u32,
    max_chunk: u32,
    moe_offload_vram_mb: usize,
    kv_mode: KvPagerMod.KvCacheMode,
    tp_world: u32,
) !types.Qwen4VramEstimate {
    var opened = try openFitq2HeaderAndConfig(allocator, fitq2_path);
    defer opened.hdr.deinit();
    const src = Fitq2Source{ .head = &opened.hdr.head };
    return try fitq_common.estimateServingVramFromSourceTp(
        Fitq2Source,
        &src,
        &opened.mc,
        max_seq,
        max_chunk,
        moe_offload_vram_mb,
        kv_mode,
        tp_world,
        v2_codec_opts,
    );
}

pub fn initFromFitq2ShardedEx(
    allocator: std.mem.Allocator,
    device: hal.DeviceHAL,
    dev_idx: u32,
    mem_kind: hal.MemKind,
    fitq2_path: []const u8,
    cfg: types.Qwen4EngineConfig,
    tp_world: u32,
    tp_rank: u32,
) !weights.Qwen4Weights {
    const t_open0 = util.nowNs();
    var threaded = std.Io.Threaded.init_single_threaded;
    const io = threaded.io();
    const dir_path = fitq2DirPath(fitq2_path);
    const skip_tsha = if (std.c.getenv("HIX2_FITQ_VERIFY_SHA256")) |v|
        std.mem.eql(u8, std.mem.sliceTo(v, 0), "0")
    else
        false;
    var c = try fitq2.open(allocator, io, dir_path, .{
        .check_config = true,
        .verify_payload = (tp_rank == 0) and !skip_tsha,
    });
    defer c.close();

    var mc = (try model_config.loadFromDir(allocator, io, dir_path)) orelse return error.MissingConfigJson;
    mc.quant_format = .fitq;
    mc.quant_version = 2;

    const src = Fitq2Source{ .head = &c.head, .c_opt = &c, .dir_path = dir_path };
    return try fitq_common.loadQwen4WeightsFromSource(
        Fitq2Source,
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
        v2_codec_opts,
    );
}

// ---------------------------------------------------------------------------
// Synthetic FITQ 2.0 Qwen4 unit tests (CPU-only mock HAL)
// ---------------------------------------------------------------------------

fn synthXs32(state: *u32) u32 {
    var x = state.*;
    x ^= x << 13;
    x ^= x >> 17;
    x ^= x << 5;
    state.* = x;
    return x;
}

fn writeCanonicalManifestAndShard(
    allocator: std.mem.Allocator,
    io: std.Io,
    dir: []const u8,
    opts: struct { e1_sign_in_alt: bool = false, with_ple_and_mtp: bool = false },
) !void {
    const H: usize = 128;
    const HC: usize = 4;
    const R_hc: usize = 64;
    const HCH: usize = HC * H;
    const K_EXP: usize = 256;
    const n_exp: usize = 4;

    const RecSpec = struct {
        name: []const u8,
        kind: enum { exact_f16, exact_f32, exact_i64, int8row_f16, plain8, pk, signs },
        layer: i32,
        role: []const u8,
        shape: [2]usize,
        rank: u8,
        code: fitq2.Code = .fq4,
        rot_in: usize = 1,
        rot_out: usize = 1,
        sign_in: ?[]const u8 = null,
        unit: f32 = 0.0625,
        block: usize = 0,
        seed: u32 = 1,
        i64_vals: []const i64 = &.{},
    };

    const base_specs = [_]RecSpec{
        .{ .name = "model.language_model.embed_tokens.weight", .kind = .plain8, .layer = -1, .role = "embedding", .shape = .{ 128, H }, .rank = 2, .seed = 10 },
        .{ .name = "model.language_model.hyper_connection_mixer.hc_norm.weight", .kind = .exact_f16, .layer = -1, .role = "mixer_final", .shape = .{ H, 1 }, .rank = 1, .seed = 11 },
        .{ .name = "model.language_model.hyper_connection_mixer.input_mix_weight_down.weight", .kind = .exact_f16, .layer = -1, .role = "mixer_final", .shape = .{ R_hc, HCH }, .rank = 2, .seed = 12 },
        .{ .name = "model.language_model.hyper_connection_mixer.input_mix_weight_up.weight", .kind = .exact_f16, .layer = -1, .role = "mixer_final", .shape = .{ HCH, R_hc }, .rank = 2, .seed = 13 },
        .{ .name = "lm_head.weight", .kind = .pk, .layer = -1, .role = "head", .shape = .{ 128, H }, .rank = 2, .code = .fq5, .rot_in = H, .sign_in = "signs.h", .unit = 0.03125, .seed = 14 },

        // Signs
        .{ .name = "signs.h", .kind = .signs, .layer = -1, .role = "signs", .shape = .{ H, 1 }, .rank = 1, .block = H, .seed = 20 },
        .{ .name = "signs.h_alt", .kind = .signs, .layer = -1, .role = "signs", .shape = .{ H, 1 }, .rank = 1, .block = H, .seed = 29 },
        .{ .name = "signs.o", .kind = .signs, .layer = -1, .role = "signs", .shape = .{ K_EXP, 1 }, .rank = 1, .block = 128, .seed = 21 },
        .{ .name = "signs.v", .kind = .signs, .layer = -1, .role = "signs", .shape = .{ 512, 1 }, .rank = 1, .block = 256, .seed = 22 },

        // Layer 0 (GDN)
        .{ .name = "model.language_model.layers.0.attn_hyper_connection.hc_norm.weight", .kind = .exact_f16, .layer = 0, .role = "mixer", .shape = .{ H, 1 }, .rank = 1, .seed = 30 },
        .{ .name = "model.language_model.layers.0.attn_hyper_connection.input_mix_weight_down.weight", .kind = .exact_f16, .layer = 0, .role = "mixer", .shape = .{ R_hc, HCH }, .rank = 2, .seed = 31 },
        .{ .name = "model.language_model.layers.0.attn_hyper_connection.input_mix_weight_up.weight", .kind = .exact_f16, .layer = 0, .role = "mixer", .shape = .{ HCH, R_hc }, .rank = 2, .seed = 32 },
        .{ .name = "model.language_model.layers.0.attn_hyper_connection.block_inject_weight.weight", .kind = .exact_f16, .layer = 0, .role = "mixer_inject", .shape = .{ HC, 1 }, .rank = 1, .seed = 33 },
        .{ .name = "model.language_model.layers.0.mlp_hyper_connection.hc_norm.weight", .kind = .exact_f16, .layer = 0, .role = "mixer", .shape = .{ H, 1 }, .rank = 1, .seed = 34 },
        .{ .name = "model.language_model.layers.0.mlp_hyper_connection.input_mix_weight_down.weight", .kind = .exact_f16, .layer = 0, .role = "mixer", .shape = .{ R_hc, HCH }, .rank = 2, .seed = 35 },
        .{ .name = "model.language_model.layers.0.mlp_hyper_connection.input_mix_weight_up.weight", .kind = .exact_f16, .layer = 0, .role = "mixer", .shape = .{ HCH, R_hc }, .rank = 2, .seed = 36 },
        .{ .name = "model.language_model.layers.0.mlp_hyper_connection.block_inject_weight.weight", .kind = .exact_f16, .layer = 0, .role = "mixer_inject", .shape = .{ HC, 1 }, .rank = 1, .seed = 37 },
        .{ .name = "model.language_model.layers.0.linear_attn.in_proj_qkv.weight", .kind = .pk, .layer = 0, .role = "linear_attn", .shape = .{ 1024, H }, .rank = 2, .code = .fq4, .rot_in = H, .sign_in = "signs.h", .unit = 0.0625, .seed = 40 },
        .{ .name = "model.language_model.layers.0.linear_attn.in_proj_z.weight", .kind = .pk, .layer = 0, .role = "linear_attn", .shape = .{ 512, H }, .rank = 2, .code = .fq3, .rot_in = H, .sign_in = "signs.h", .unit = 0.0625, .seed = 41 },
        .{ .name = "model.language_model.layers.0.linear_attn.out_proj.weight", .kind = .pk, .layer = 0, .role = "linear_attn", .shape = .{ H, 512 }, .rank = 2, .code = .fq4, .rot_in = 256, .sign_in = "signs.v", .unit = 0.0625, .seed = 42 },
        .{ .name = "model.language_model.layers.0.linear_attn.in_proj_a.weight", .kind = .exact_f16, .layer = 0, .role = "linear_gate", .shape = .{ 4, H }, .rank = 2, .seed = 43 },
        .{ .name = "model.language_model.layers.0.linear_attn.in_proj_b.weight", .kind = .exact_f16, .layer = 0, .role = "linear_gate", .shape = .{ 4, H }, .rank = 2, .seed = 44 },
        .{ .name = "model.language_model.layers.0.linear_attn.conv1d.weight", .kind = .exact_f16, .layer = 0, .role = "exact_misc", .shape = .{ 1024, 4 }, .rank = 2, .seed = 45 },
        .{ .name = "model.language_model.layers.0.linear_attn.A_log", .kind = .exact_f32, .layer = 0, .role = "exact_misc", .shape = .{ 4, 1 }, .rank = 1, .seed = 46 },
        .{ .name = "model.language_model.layers.0.linear_attn.dt_bias", .kind = .exact_f16, .layer = 0, .role = "exact_misc", .shape = .{ 4, 1 }, .rank = 1, .seed = 47 },
        .{ .name = "model.language_model.layers.0.linear_attn.norm.weight", .kind = .exact_f16, .layer = 0, .role = "norms", .shape = .{ 128, 1 }, .rank = 1, .seed = 48 },
        .{ .name = "model.language_model.layers.0.mlp.gate.weight", .kind = .exact_f16, .layer = 0, .role = "router", .shape = .{ n_exp, H }, .rank = 2, .seed = 49 },
        .{ .name = "model.language_model.layers.0.mlp.shared_expert_gate.weight", .kind = .exact_f16, .layer = 0, .role = "router", .shape = .{ 1, H }, .rank = 2, .seed = 50 },
        .{ .name = "model.language_model.layers.0.mlp.shared_expert.gate_proj.weight", .kind = .pk, .layer = 0, .role = "shared", .shape = .{ K_EXP, H }, .rank = 2, .code = .fq4, .rot_in = H, .sign_in = "signs.h", .unit = 0.0625, .seed = 51 },
        .{ .name = "model.language_model.layers.0.mlp.shared_expert.up_proj.weight", .kind = .pk, .layer = 0, .role = "shared", .shape = .{ K_EXP, H }, .rank = 2, .code = .fq4, .rot_in = H, .sign_in = "signs.h", .unit = 0.0625, .seed = 52 },
        .{ .name = "model.language_model.layers.0.mlp.shared_expert.down_proj.weight", .kind = .pk, .layer = 0, .role = "shared", .shape = .{ H, K_EXP }, .rank = 2, .code = .fq2, .rot_in = 128, .sign_in = "signs.o", .unit = 0.125, .seed = 53 },

        // Experts (mixed codes across experts to test fitq_code_mask u32)
        .{ .name = "model.language_model.layers.0.mlp.experts.0.gate_up", .kind = .pk, .layer = 0, .role = "experts", .shape = .{ 2 * K_EXP, H }, .rank = 2, .code = .fq4, .rot_in = H, .rot_out = 64, .sign_in = "signs.h", .unit = 0.0625, .seed = 60 },
        .{ .name = "model.language_model.layers.0.mlp.experts.0.down", .kind = .pk, .layer = 0, .role = "experts", .shape = .{ H, K_EXP }, .rank = 2, .code = .fq5, .rot_in = 128, .sign_in = "signs.o", .unit = 0.03125, .seed = 61 },
        .{ .name = "model.language_model.layers.0.mlp.experts.1.gate_up", .kind = .pk, .layer = 0, .role = "experts", .shape = .{ 2 * K_EXP, H }, .rank = 2, .code = .fq2p5, .rot_in = H, .sign_in = if (opts.e1_sign_in_alt) "signs.h_alt" else "signs.h", .unit = 0.0625, .seed = 62 },
        .{ .name = "model.language_model.layers.0.mlp.experts.1.down", .kind = .pk, .layer = 0, .role = "experts", .shape = .{ H, K_EXP }, .rank = 2, .code = .fq4, .rot_in = 128, .sign_in = "signs.o", .unit = 0.0625, .seed = 63 },
        .{ .name = "model.language_model.layers.0.mlp.experts.2.gate_up", .kind = .pk, .layer = 0, .role = "experts", .shape = .{ 2 * K_EXP, H }, .rank = 2, .code = .fq6, .rot_in = H, .sign_in = "signs.h", .unit = 0.015625, .seed = 64 },
        .{ .name = "model.language_model.layers.0.mlp.experts.2.down", .kind = .plain8, .layer = 0, .role = "experts", .shape = .{ H, K_EXP }, .rank = 2, .rot_in = 128, .sign_in = "signs.o", .seed = 65 },
        .{ .name = "model.language_model.layers.0.mlp.experts.3.gate_up", .kind = .pk, .layer = 0, .role = "experts", .shape = .{ 2 * K_EXP, H }, .rank = 2, .code = .fq3p5, .rot_in = H, .sign_in = "signs.h", .unit = 0.0625, .seed = 66 },
        .{ .name = "model.language_model.layers.0.mlp.experts.3.down", .kind = .pk, .layer = 0, .role = "experts", .shape = .{ H, K_EXP }, .rank = 2, .code = .fq1p5, .rot_in = 128, .sign_in = "signs.o", .unit = 0.125, .seed = 67 },
    };

    var spec_list: std.ArrayList(RecSpec) = .empty;
    defer spec_list.deinit(allocator);
    try spec_list.appendSlice(allocator, &base_specs);

    const ple_mults = [_]i64{ 17, 31 };
    const ple_offs = [_]i64{ 0, 8 };
    const ple_vszs = [_]i64{ 8, 8 };
    if (opts.with_ple_and_mtp) {
        const ple_specs = [_]RecSpec{
            .{ .name = "model.language_model.layers.0.ple.conv1d.weight", .kind = .exact_f16, .layer = 0, .role = "ple", .shape = .{ HCH, 4 }, .rank = 2, .seed = 70 },
            .{ .name = "model.language_model.layers.0.ple.key_proj.weight", .kind = .exact_f16, .layer = 0, .role = "ple", .shape = .{ HCH, H }, .rank = 2, .seed = 71 },
            .{ .name = "model.language_model.layers.0.ple.norm_conv.weight", .kind = .exact_f16, .layer = 0, .role = "ple", .shape = .{ 128, 1 }, .rank = 1, .seed = 72 },
            .{ .name = "model.language_model.layers.0.ple.norm_key.weight", .kind = .exact_f16, .layer = 0, .role = "ple", .shape = .{ 128, 1 }, .rank = 1, .seed = 73 },
            .{ .name = "model.language_model.layers.0.ple.norm_query.weight", .kind = .exact_f16, .layer = 0, .role = "ple", .shape = .{ 128, 1 }, .rank = 1, .seed = 74 },
            .{ .name = "model.language_model.layers.0.ple.ple_embedding.layer_multipliers", .kind = .exact_i64, .layer = 0, .role = "ple", .shape = .{ 2, 1 }, .rank = 1, .i64_vals = &ple_mults },
            .{ .name = "model.language_model.layers.0.ple.ple_embedding.ngram_embedding.shard_0.weight", .kind = .int8row_f16, .layer = 0, .role = "table", .shape = .{ 16, 128 }, .rank = 2, .seed = 75 },
            .{ .name = "model.language_model.layers.0.ple.ple_embedding.ngram_heads_offsets", .kind = .exact_i64, .layer = 0, .role = "ple", .shape = .{ 2, 1 }, .rank = 1, .i64_vals = &ple_offs },
            .{ .name = "model.language_model.layers.0.ple.ple_embedding.ngram_heads_vocab_sizes", .kind = .exact_i64, .layer = 0, .role = "ple", .shape = .{ 2, 1 }, .rank = 1, .i64_vals = &ple_vszs },
            .{ .name = "model.language_model.layers.0.ple.value_proj.weight", .kind = .exact_f16, .layer = 0, .role = "ple", .shape = .{ H, 256 }, .rank = 2, .seed = 76 },
        };
        try spec_list.appendSlice(allocator, &ple_specs);

        const qsa_q_rows: usize = 2 * 4 * 256;
        const qsa_kv_rows: usize = 2 * 256;
        const qsa_o_cols: usize = 4 * 256;
        const mtp_specs = [_]RecSpec{
            .{ .name = "mtp.pre_fc_norm_embedding.weight", .kind = .exact_f16, .layer = -1, .role = "mtp", .shape = .{ H, 1 }, .rank = 1, .seed = 80 },
            .{ .name = "mtp.pre_fc_norm_hidden.weight", .kind = .exact_f16, .layer = -1, .role = "mtp", .shape = .{ HCH, 1 }, .rank = 1, .seed = 81 },
            .{ .name = "mtp.fc_embedding.weight", .kind = .pk, .layer = -1, .role = "mtp", .shape = .{ H, H }, .rank = 2, .code = .fq4, .rot_in = H, .sign_in = "signs.h", .unit = 0.0625, .seed = 82 },
            .{ .name = "mtp.fc_hidden.weight", .kind = .pk, .layer = -1, .role = "mtp", .shape = .{ H, H }, .rank = 2, .code = .fq4, .rot_in = H, .sign_in = "signs.h", .unit = 0.0625, .seed = 83 },
            .{ .name = "mtp.hyper_connection_mixer.hc_norm.weight", .kind = .exact_f16, .layer = -1, .role = "mtp", .shape = .{ HCH, 1 }, .rank = 1, .seed = 84 },
            .{ .name = "mtp.hyper_connection_mixer.input_mix_weight_down.weight", .kind = .exact_f16, .layer = -1, .role = "mtp", .shape = .{ R_hc, HCH }, .rank = 2, .seed = 85 },
            .{ .name = "mtp.hyper_connection_mixer.input_mix_weight_up.weight", .kind = .exact_f16, .layer = -1, .role = "mtp", .shape = .{ HCH, R_hc }, .rank = 2, .seed = 86 },
            .{ .name = "mtp.layers.0.attn_hyper_connection.hc_norm.weight", .kind = .exact_f16, .layer = 0, .role = "mtp", .shape = .{ HCH, 1 }, .rank = 1, .seed = 87 },
            .{ .name = "mtp.layers.0.attn_hyper_connection.input_mix_weight_down.weight", .kind = .exact_f16, .layer = 0, .role = "mtp", .shape = .{ R_hc, HCH }, .rank = 2, .seed = 88 },
            .{ .name = "mtp.layers.0.attn_hyper_connection.input_mix_weight_up.weight", .kind = .exact_f16, .layer = 0, .role = "mtp", .shape = .{ HCH, R_hc }, .rank = 2, .seed = 89 },
            .{ .name = "mtp.layers.0.attn_hyper_connection.block_inject_weight.weight", .kind = .exact_f16, .layer = 0, .role = "mtp", .shape = .{ HC, HCH }, .rank = 2, .seed = 90 },
            .{ .name = "mtp.layers.0.mlp_hyper_connection.hc_norm.weight", .kind = .exact_f16, .layer = 0, .role = "mtp", .shape = .{ HCH, 1 }, .rank = 1, .seed = 91 },
            .{ .name = "mtp.layers.0.mlp_hyper_connection.input_mix_weight_down.weight", .kind = .exact_f16, .layer = 0, .role = "mtp", .shape = .{ R_hc, HCH }, .rank = 2, .seed = 92 },
            .{ .name = "mtp.layers.0.mlp_hyper_connection.input_mix_weight_up.weight", .kind = .exact_f16, .layer = 0, .role = "mtp", .shape = .{ HCH, R_hc }, .rank = 2, .seed = 93 },
            .{ .name = "mtp.layers.0.mlp_hyper_connection.block_inject_weight.weight", .kind = .exact_f16, .layer = 0, .role = "mtp", .shape = .{ HC, HCH }, .rank = 2, .seed = 94 },
            .{ .name = "mtp.layers.0.self_attn.q_proj.weight", .kind = .pk, .layer = 0, .role = "mtp", .shape = .{ qsa_q_rows, H }, .rank = 2, .code = .fq4, .rot_in = H, .sign_in = "signs.h", .unit = 0.0625, .seed = 95 },
            .{ .name = "mtp.layers.0.self_attn.k_proj.weight", .kind = .pk, .layer = 0, .role = "mtp", .shape = .{ qsa_kv_rows, H }, .rank = 2, .code = .fq4, .rot_in = H, .sign_in = "signs.h", .unit = 0.0625, .seed = 96 },
            .{ .name = "mtp.layers.0.self_attn.v_proj.weight", .kind = .pk, .layer = 0, .role = "mtp", .shape = .{ qsa_kv_rows, H }, .rank = 2, .code = .fq4, .rot_in = H, .sign_in = "signs.h", .unit = 0.0625, .seed = 97 },
            .{ .name = "mtp.layers.0.self_attn.o_proj.weight", .kind = .pk, .layer = 0, .role = "mtp", .shape = .{ H, qsa_o_cols }, .rank = 2, .code = .fq4, .rot_in = 1, .unit = 0.0625, .seed = 98 },
            .{ .name = "mtp.layers.0.self_attn.q_norm.weight", .kind = .exact_f16, .layer = 0, .role = "mtp", .shape = .{ 256, 1 }, .rank = 1, .seed = 99 },
            .{ .name = "mtp.layers.0.self_attn.k_norm.weight", .kind = .exact_f16, .layer = 0, .role = "mtp", .shape = .{ 256, 1 }, .rank = 1, .seed = 100 },
            .{ .name = "mtp.layers.0.self_attn.indexer.index_qk_proj.weight", .kind = .exact_f16, .layer = 0, .role = "mtp", .shape = .{ 3 * 128, H }, .rank = 2, .seed = 101 },
            .{ .name = "mtp.layers.0.self_attn.indexer.q_layernorm.weight", .kind = .exact_f16, .layer = 0, .role = "mtp", .shape = .{ 128, 1 }, .rank = 1, .seed = 102 },
            .{ .name = "mtp.layers.0.self_attn.indexer.k_layernorm.weight", .kind = .exact_f16, .layer = 0, .role = "mtp", .shape = .{ 128, 1 }, .rank = 1, .seed = 103 },
            .{ .name = "mtp.layers.0.mlp.gate.weight", .kind = .exact_f16, .layer = 0, .role = "mtp", .shape = .{ n_exp, H }, .rank = 2, .seed = 104 },
            .{ .name = "mtp.layers.0.mlp.shared_expert_gate.weight", .kind = .exact_f16, .layer = 0, .role = "mtp", .shape = .{ H, 1 }, .rank = 1, .seed = 105 },
            .{ .name = "mtp.layers.0.mlp.shared_expert.gate_proj.weight", .kind = .pk, .layer = 0, .role = "mtp", .shape = .{ K_EXP, H }, .rank = 2, .code = .fq4, .rot_in = H, .sign_in = "signs.h", .unit = 0.0625, .seed = 106 },
            .{ .name = "mtp.layers.0.mlp.shared_expert.up_proj.weight", .kind = .pk, .layer = 0, .role = "mtp", .shape = .{ K_EXP, H }, .rank = 2, .code = .fq4, .rot_in = H, .sign_in = "signs.h", .unit = 0.0625, .seed = 107 },
            .{ .name = "mtp.layers.0.mlp.shared_expert.down_proj.weight", .kind = .pk, .layer = 0, .role = "mtp", .shape = .{ H, K_EXP }, .rank = 2, .code = .fq4, .rot_in = 128, .sign_in = "signs.o", .unit = 0.0625, .seed = 108 },
            .{ .name = "mtp.layers.0.mlp.experts.0.gate_up", .kind = .pk, .layer = 0, .role = "mtp", .shape = .{ 2 * K_EXP, H }, .rank = 2, .code = .fq4, .rot_in = H, .sign_in = "signs.h", .unit = 0.0625, .seed = 109 },
            .{ .name = "mtp.layers.0.mlp.experts.0.down", .kind = .pk, .layer = 0, .role = "mtp", .shape = .{ H, K_EXP }, .rank = 2, .code = .fq4, .rot_in = 128, .sign_in = "signs.o", .unit = 0.0625, .seed = 110 },
            .{ .name = "mtp.layers.0.mlp.experts.1.gate_up", .kind = .pk, .layer = 0, .role = "mtp", .shape = .{ 2 * K_EXP, H }, .rank = 2, .code = .fq4, .rot_in = H, .sign_in = "signs.h", .unit = 0.0625, .seed = 111 },
            .{ .name = "mtp.layers.0.mlp.experts.1.down", .kind = .pk, .layer = 0, .role = "mtp", .shape = .{ H, K_EXP }, .rank = 2, .code = .fq4, .rot_in = 128, .sign_in = "signs.o", .unit = 0.0625, .seed = 112 },
            .{ .name = "mtp.layers.0.mlp.experts.2.gate_up", .kind = .pk, .layer = 0, .role = "mtp", .shape = .{ 2 * K_EXP, H }, .rank = 2, .code = .fq4, .rot_in = H, .sign_in = "signs.h", .unit = 0.0625, .seed = 113 },
            .{ .name = "mtp.layers.0.mlp.experts.2.down", .kind = .pk, .layer = 0, .role = "mtp", .shape = .{ H, K_EXP }, .rank = 2, .code = .fq4, .rot_in = 128, .sign_in = "signs.o", .unit = 0.0625, .seed = 114 },
            .{ .name = "mtp.layers.0.mlp.experts.3.gate_up", .kind = .pk, .layer = 0, .role = "mtp", .shape = .{ 2 * K_EXP, H }, .rank = 2, .code = .fq4, .rot_in = H, .sign_in = "signs.h", .unit = 0.0625, .seed = 115 },
            .{ .name = "mtp.layers.0.mlp.experts.3.down", .kind = .pk, .layer = 0, .role = "mtp", .shape = .{ H, K_EXP }, .rank = 2, .code = .fq4, .rot_in = 128, .sign_in = "signs.o", .unit = 0.0625, .seed = 116 },
        };
        try spec_list.appendSlice(allocator, &mtp_specs);
    }
    const specs = spec_list.items;

    // Sort indices by record name strictly ascending (required by FITQ 2.0).
    const order = try allocator.alloc(usize, specs.len);
    defer allocator.free(order);
    for (0..specs.len) |i| order[i] = i;
    std.sort.pdq(usize, order, specs, struct {
        fn lt(sp: []const RecSpec, a: usize, b: usize) bool {
            return std.mem.lessThan(u8, sp[a].name, sp[b].name);
        }
    }.lt);

    const BlobPart = struct { st_name: []u8, dtype_str: []const u8, shape: [3]usize, rank: u8, data: []u8 };
    var parts_list: std.ArrayList(BlobPart) = .empty;
    defer {
        for (parts_list.items) |p| {
            allocator.free(p.st_name);
            allocator.free(p.data);
        }
        parts_list.deinit(allocator);
    }

    const RecBuild = struct {
        rec_json: []u8,
        sha_hex: [64]u8,
        name: []const u8,
    };
    var rec_builds: std.ArrayList(RecBuild) = .empty;
    defer {
        for (rec_builds.items) |rb| allocator.free(rb.rec_json);
        rec_builds.deinit(allocator);
    }

    for (order) |si| {
        const sp = specs[si];
        var rng = sp.seed | 1;
        var hasher = std.crypto.hash.sha2.Sha256.init(.{});

        // Build part payloads in exact manifest parts order (lexicographical).
        var rj: std.Io.Writer.Allocating = .init(allocator);
        errdefer rj.deinit();
        const rw = &rj.writer;
        switch (sp.kind) {
            .exact_f16 => {
                const elems: usize = if (sp.rank == 1) sp.shape[0] else sp.shape[0] * sp.shape[1];
                const buf = try allocator.alloc(u8, elems * 2);
                for (0..elems) |ei| {
                    const val: f32 = @as(f32, @floatFromInt(@as(i32, @intCast(synthXs32(&rng) % 7)) - 3)) * 0.25 + 1.0;
                    std.mem.writeInt(u16, buf[ei * 2 ..][0..2], @bitCast(@as(f16, @floatCast(val))), .little);
                }
                hasher.update(buf);
                const stn = try std.fmt.allocPrint(allocator, "{s}::data", .{sp.name});
                try parts_list.append(allocator, .{ .st_name = stn, .dtype_str = "F16", .shape = .{ sp.shape[0], sp.shape[1], 0 }, .rank = sp.rank, .data = buf });
                try rw.print("{{\"dtype\":\"F16\",\"kind\":\"exact\",\"layer\":{d},\"parts\":{{\"data\":\"{s}\"}},\"role\":\"{s}\",\"shape\":", .{ sp.layer, stn, sp.role });
                if (sp.rank == 1) try rw.print("[{d}]", .{sp.shape[0]}) else try rw.print("[{d},{d}]", .{ sp.shape[0], sp.shape[1] });
                try rw.writeAll(",\"shard\":0}");
            },
            .exact_f32 => {
                const elems: usize = sp.shape[0];
                const buf = try allocator.alloc(u8, elems * 4);
                for (0..elems) |ei| {
                    const val: f32 = 0.5 + @as(f32, @floatFromInt(ei)) * 0.1;
                    std.mem.writeInt(u32, buf[ei * 4 ..][0..4], @bitCast(val), .little);
                }
                hasher.update(buf);
                const stn = try std.fmt.allocPrint(allocator, "{s}::data", .{sp.name});
                try parts_list.append(allocator, .{ .st_name = stn, .dtype_str = "F32", .shape = .{ sp.shape[0], 0, 0 }, .rank = 1, .data = buf });
                try rw.print("{{\"dtype\":\"F32\",\"kind\":\"exact\",\"layer\":{d},\"parts\":{{\"data\":\"{s}\"}},\"role\":\"{s}\",\"shape\":[{d}],\"shard\":0}}", .{ sp.layer, stn, sp.role, sp.shape[0] });
            },
            .exact_i64 => {
                const buf = try allocator.alloc(u8, sp.i64_vals.len * 8);
                for (sp.i64_vals, 0..) |iv, ei| {
                    std.mem.writeInt(i64, buf[ei * 8 ..][0..8], iv, .little);
                }
                hasher.update(buf);
                const stn = try std.fmt.allocPrint(allocator, "{s}::data", .{sp.name});
                try parts_list.append(allocator, .{ .st_name = stn, .dtype_str = "I64", .shape = .{ sp.i64_vals.len, 0, 0 }, .rank = 1, .data = buf });
                try rw.print("{{\"dtype\":\"I64\",\"kind\":\"exact\",\"layer\":{d},\"parts\":{{\"data\":\"{s}\"}},\"role\":\"{s}\",\"shape\":[{d}],\"shard\":0}}", .{ sp.layer, stn, sp.role, sp.i64_vals.len });
            },
            .int8row_f16 => {
                const n = sp.shape[0];
                const k = sp.shape[1];
                const sc_buf = try allocator.alloc(u8, n * 2);
                for (0..n) |r| {
                    const sc: f16 = @floatCast(0.05 + @as(f32, @floatFromInt(r % 5)) * 0.01);
                    std.mem.writeInt(u16, sc_buf[r * 2 ..][0..2], @bitCast(sc), .little);
                }
                hasher.update(sc_buf);
                const u8_buf = try allocator.alloc(u8, n * k);
                for (0..n * k) |idx| u8_buf[idx] = @truncate(synthXs32(&rng));
                hasher.update(u8_buf);
                const stn_sc = try std.fmt.allocPrint(allocator, "{s}::scale", .{sp.name});
                const stn_u8 = try std.fmt.allocPrint(allocator, "{s}::u8", .{sp.name});
                try parts_list.append(allocator, .{ .st_name = stn_sc, .dtype_str = "F16", .shape = .{ n, 0, 0 }, .rank = 1, .data = sc_buf });
                try parts_list.append(allocator, .{ .st_name = stn_u8, .dtype_str = "U8", .shape = .{ n, k, 0 }, .rank = 2, .data = u8_buf });
                try rw.print("{{\"kind\":\"int8row\",\"layer\":{d},\"parts\":{{\"scale\":\"{s}\",\"u8\":\"{s}\"}},\"role\":\"{s}\",\"shape\":[{d},{d}],\"shard\":0}}", .{ sp.layer, stn_sc, stn_u8, sp.role, n, k });
            },
            .signs => {
                const nw = (sp.shape[0] + 31) / 32;
                const buf = try allocator.alloc(u8, nw * 4);
                for (0..nw) |wi| {
                    var w = synthXs32(&rng);
                    if (wi + 1 == nw and (sp.shape[0] % 32) != 0) {
                        w &= (@as(u32, 1) << @intCast(sp.shape[0] % 32)) - 1;
                    }
                    std.mem.writeInt(u32, buf[wi * 4 ..][0..4], w, .little);
                }
                hasher.update(buf);
                const stn = try std.fmt.allocPrint(allocator, "{s}::bits", .{sp.name});
                try parts_list.append(allocator, .{ .st_name = stn, .dtype_str = "U32", .shape = .{ nw, 0, 0 }, .rank = 1, .data = buf });
                try rw.print("{{\"block\":{d},\"kind\":\"signs\",\"layer\":{d},\"n\":{d},\"parts\":{{\"bits\":\"{s}\"}},\"role\":\"{s}\",\"shape\":[{d}],\"shard\":0}}", .{ if (sp.block > 0) sp.block else sp.shape[0], sp.layer, sp.shape[0], stn, sp.role, sp.shape[0] });
            },
            .plain8 => {
                const n = sp.shape[0];
                const k = sp.shape[1];
                const os_len: usize = if (sp.rot_out > 1) ((n + 31) / 32) * 4 else 0;
                var os_buf: []u8 = &.{};
                if (os_len > 0) {
                    os_buf = try allocator.alloc(u8, os_len);
                    @memset(os_buf, 0x55);
                    hasher.update(os_buf);
                }
                const sr_buf = try allocator.alloc(u8, n * 4);
                for (0..n) |r| {
                    const sc: f32 = 0.02 + @as(f32, @floatFromInt(r % 5)) * 0.005;
                    std.mem.writeInt(u32, sr_buf[r * 4 ..][0..4], @bitCast(sc), .little);
                }
                hasher.update(sr_buf);
                const u8_buf = try allocator.alloc(u8, n * k);
                for (0..n * k) |idx| u8_buf[idx] = @truncate(synthXs32(&rng));
                hasher.update(u8_buf);

                const stn_sr = try std.fmt.allocPrint(allocator, "{s}::s_row", .{sp.name});
                const stn_u8 = try std.fmt.allocPrint(allocator, "{s}::u8", .{sp.name});
                if (os_len > 0) {
                    const stn_os = try std.fmt.allocPrint(allocator, "{s}::out_signs", .{sp.name});
                    try parts_list.append(allocator, .{ .st_name = stn_os, .dtype_str = "U32", .shape = .{ (n + 31) / 32, 0, 0 }, .rank = 1, .data = os_buf });
                    try parts_list.append(allocator, .{ .st_name = stn_sr, .dtype_str = "F32", .shape = .{ n, 0, 0 }, .rank = 1, .data = sr_buf });
                    try parts_list.append(allocator, .{ .st_name = stn_u8, .dtype_str = "U8", .shape = .{ n, k, 0 }, .rank = 2, .data = u8_buf });
                    try rw.print("{{\"kind\":\"plain8\",\"layer\":{d},\"parts\":{{\"out_signs\":\"{s}\",\"s_row\":\"{s}\",\"u8\":\"{s}\"}},\"role\":\"{s}\",\"rot_in\":{d},\"rot_out\":{d},\"shape\":[{d},{d}],\"shard\":0", .{ sp.layer, stn_os, stn_sr, stn_u8, sp.role, sp.rot_in, sp.rot_out, n, k });
                } else {
                    try parts_list.append(allocator, .{ .st_name = stn_sr, .dtype_str = "F32", .shape = .{ n, 0, 0 }, .rank = 1, .data = sr_buf });
                    try parts_list.append(allocator, .{ .st_name = stn_u8, .dtype_str = "U8", .shape = .{ n, k, 0 }, .rank = 2, .data = u8_buf });
                    try rw.print("{{\"kind\":\"plain8\",\"layer\":{d},\"parts\":{{\"s_row\":\"{s}\",\"u8\":\"{s}\"}},\"role\":\"{s}\",\"rot_in\":{d},\"rot_out\":{d},\"shape\":[{d},{d}],\"shard\":0", .{ sp.layer, stn_sr, stn_u8, sp.role, sp.rot_in, sp.rot_out, n, k });
                }
                if (sp.sign_in) |sn| try rw.print(",\"sign_in\":\"{s}\"", .{sn});
                try rw.writeAll("}");
            },
            .pk => {
                const n = sp.shape[0];
                const k = sp.shape[1];
                const W: usize = sp.code.spec().W;
                const os_len: usize = if (sp.rot_out > 1) ((n + 31) / 32) * 4 else 0;
                var os_buf: []u8 = &.{};
                if (os_len > 0) {
                    os_buf = try allocator.alloc(u8, os_len);
                    for (0..os_len / 4) |wi| {
                        std.mem.writeInt(u32, os_buf[wi * 4 ..][0..4], synthXs32(&rng), .little);
                    }
                    hasher.update(os_buf);
                }
                const sr_buf = try allocator.alloc(u8, n * 4);
                for (0..n) |r| {
                    const sc: f32 = 0.04 + @as(f32, @floatFromInt(r % 7)) * 0.01;
                    std.mem.writeInt(u32, sr_buf[r * 4 ..][0..4], @bitCast(sc), .little);
                }
                hasher.update(sr_buf);
                const st_len = (k / 16) * (n / 16) * W * 4;
                const st_buf = try allocator.alloc(u8, st_len);
                for (0..st_len / 4) |wi| {
                    std.mem.writeInt(u32, st_buf[wi * 4 ..][0..4], synthXs32(&rng), .little);
                }
                hasher.update(st_buf);

                const stn_sr = try std.fmt.allocPrint(allocator, "{s}::s_row", .{sp.name});
                const stn_st = try std.fmt.allocPrint(allocator, "{s}::streams", .{sp.name});
                if (os_len > 0) {
                    const stn_os = try std.fmt.allocPrint(allocator, "{s}::out_signs", .{sp.name});
                    try parts_list.append(allocator, .{ .st_name = stn_os, .dtype_str = "U32", .shape = .{ (n + 31) / 32, 0, 0 }, .rank = 1, .data = os_buf });
                    try parts_list.append(allocator, .{ .st_name = stn_sr, .dtype_str = "F32", .shape = .{ n, 0, 0 }, .rank = 1, .data = sr_buf });
                    try parts_list.append(allocator, .{ .st_name = stn_st, .dtype_str = "U32", .shape = .{ k / 16, n / 16, W }, .rank = 3, .data = st_buf });
                    try rw.print("{{\"code\":\"{s}\",\"kind\":\"packed\",\"layer\":{d},\"parts\":{{\"out_signs\":\"{s}\",\"s_row\":\"{s}\",\"streams\":\"{s}\"}},\"role\":\"{s}\",\"rot_in\":{d},\"rot_out\":{d},\"shape\":[{d},{d}],\"shard\":0", .{ sp.code.name(), sp.layer, stn_os, stn_sr, stn_st, sp.role, sp.rot_in, sp.rot_out, n, k });
                } else {
                    try parts_list.append(allocator, .{ .st_name = stn_sr, .dtype_str = "F32", .shape = .{ n, 0, 0 }, .rank = 1, .data = sr_buf });
                    try parts_list.append(allocator, .{ .st_name = stn_st, .dtype_str = "U32", .shape = .{ k / 16, n / 16, W }, .rank = 3, .data = st_buf });
                    try rw.print("{{\"code\":\"{s}\",\"kind\":\"packed\",\"layer\":{d},\"parts\":{{\"s_row\":\"{s}\",\"streams\":\"{s}\"}},\"role\":\"{s}\",\"rot_in\":{d},\"rot_out\":{d},\"shape\":[{d},{d}],\"shard\":0", .{ sp.code.name(), sp.layer, stn_sr, stn_st, sp.role, sp.rot_in, sp.rot_out, n, k });
                }
                if (sp.sign_in) |sn| try rw.print(",\"sign_in\":\"{s}\"", .{sn});
                try rw.print(",\"unit\":{d}}}", .{sp.unit});
            },
        }
        const dig = hasher.finalResult();
        try rec_builds.append(allocator, .{
            .rec_json = try rj.toOwnedSlice(),
            .sha_hex = std.fmt.bytesToHex(dig, .lower),
            .name = sp.name,
        });
    }

    // Write safetensors shard 0.
    var st_hdr: std.Io.Writer.Allocating = .init(allocator);
    defer st_hdr.deinit();
    try st_hdr.writer.writeByte('{');
    var off: u64 = 0;
    for (parts_list.items, 0..) |p, pi| {
        if (pi > 0) try st_hdr.writer.writeByte(',');
        const w = &st_hdr.writer;
        try w.print("\"{s}\":{{\"dtype\":\"{s}\",\"shape\":", .{ p.st_name, p.dtype_str });
        if (p.rank == 1)
            try w.print("[{d}]", .{p.shape[0]})
        else if (p.rank == 2)
            try w.print("[{d},{d}]", .{ p.shape[0], p.shape[1] })
        else
            try w.print("[{d},{d},{d}]", .{ p.shape[0], p.shape[1], p.shape[2] });
        try w.print(",\"data_offsets\":[{d},{d}]}}", .{ off, off + p.data.len });
        off += p.data.len;
    }
    try st_hdr.writer.writeByte('}');
    while ((st_hdr.written().len % 8) != 0) try st_hdr.writer.writeByte(' ');

    const shard_name = "model-00001-of-00001.safetensors";
    const shard_path = try std.fs.path.join(allocator, &.{ dir, shard_name });
    defer allocator.free(shard_path);
    const sf = try std.Io.Dir.cwd().createFile(io, shard_path, .{});
    defer sf.close(io);
    var sh_hash = std.crypto.hash.sha2.Sha256.init(.{});
    var len_le: [8]u8 = undefined;
    std.mem.writeInt(u64, &len_le, st_hdr.written().len, .little);
    try sf.writeStreamingAll(io, &len_le);
    sh_hash.update(&len_le);
    try sf.writeStreamingAll(io, st_hdr.written());
    sh_hash.update(st_hdr.written());
    for (parts_list.items) |p| {
        if (p.data.len > 0) {
            try sf.writeStreamingAll(io, p.data);
            sh_hash.update(p.data);
        }
    }
    const shard_bytes = 8 + st_hdr.written().len + off;
    const shard_doff = 8 + st_hdr.written().len;
    const shard_sha = std.fmt.bytesToHex(sh_hash.finalResult(), .lower);

    // Build tensor_sha256 & tensors strings and compute weights_sha256.
    var ts_buf: std.Io.Writer.Allocating = .init(allocator);
    defer ts_buf.deinit();
    try ts_buf.writer.writeByte('{');
    var t_buf: std.Io.Writer.Allocating = .init(allocator);
    defer t_buf.deinit();
    try t_buf.writer.writeByte('{');
    for (rec_builds.items, 0..) |rb, ri| {
        if (ri > 0) {
            try ts_buf.writer.writeByte(',');
            try t_buf.writer.writeByte(',');
        }
        try ts_buf.writer.print("\"{s}\":\"{s}\"", .{ rb.name, rb.sha_hex });
        try t_buf.writer.print("\"{s}\":{s}", .{ rb.name, rb.rec_json });
    }
    try ts_buf.writer.writeByte('}');
    try t_buf.writer.writeByte('}');

    const w_placeholder = "0000000000000000000000000000000000000000000000000000000000000000";
    // Canonical top-level keys: format, meta, tensors, tile_order, version.
    // Canonical meta keys: names, shards, signature, snapshot, tensor_sha256, weights_sha256.
    const names_json = "{\"embedding\":\"model.language_model.embed_tokens.weight\",\"experts\":\"mlp.experts\",\"head\":\"lm_head.weight\",\"layers\":\"model.language_model.layers.\"}";
    var man_aw: std.Io.Writer.Allocating = .init(allocator);
    defer man_aw.deinit();
    try man_aw.writer.print(
        "{{\"format\":\"FITQ\",\"meta\":{{\"names\":{s},\"shards\":[{{\"bytes\":{d},\"data_offset\":{d},\"file\":\"{s}\",\"group\":\"model\",\"sha256\":\"{s}\"}}],\"signature\":\"{s}\",\"snapshot\":\"2.0\",\"tensor_sha256\":{s},\"weights_sha256\":\"{s}\"}},\"tensors\":{s},\"tile_order\":\"input_major\",\"version\":2}}",
        .{ names_json, shard_bytes, shard_doff, shard_name, shard_sha, w_placeholder, ts_buf.written(), w_placeholder, t_buf.written() },
    );
    const man_bytes = man_aw.written();

    // Patch real weights_sha256 matching fitq2.weightsSha256 canonical JSON rules.
    const w_idx = std.mem.indexOf(u8, man_bytes, "\"weights_sha256\":\"").? + "\"weights_sha256\":\"".len;
    const w_hex_real = blk_wh: {
        const ts_slice = ts_buf.written();
        const parsed = try std.json.parseFromSlice(std.json.Value, allocator, t_buf.written(), .{});
        defer parsed.deinit();
        var wh = std.crypto.hash.sha2.Sha256.init(.{});
        wh.update("{\"tensor_sha256\":");
        wh.update(ts_slice);
        wh.update(",\"tensors\":{");
        for (rec_builds.items, 0..) |rb, ri| {
            if (ri > 0) wh.update(",");
            const key_hdr = try std.fmt.allocPrint(allocator, "\"{s}\":{{", .{rb.name});
            defer allocator.free(key_hdr);
            wh.update(key_hdr);
            const obj = parsed.value.object.get(rb.name).?.object;
            var obj_keys: std.ArrayList([]const u8) = .empty;
            defer obj_keys.deinit(allocator);
            var it = obj.iterator();
            while (it.next()) |e| {
                if (std.mem.eql(u8, e.key_ptr.*, "parts") or std.mem.eql(u8, e.key_ptr.*, "shard")) continue;
                try obj_keys.append(allocator, e.key_ptr.*);
            }
            std.sort.pdq([]const u8, obj_keys.items, {}, struct {
                fn lt(_: void, a: []const u8, b: []const u8) bool {
                    return std.mem.lessThan(u8, a, b);
                }
            }.lt);
            for (obj_keys.items, 0..) |k, ki| {
                if (ki > 0) wh.update(",");
                const v = obj.get(k).?;
                if (std.mem.eql(u8, k, "unit")) {
                    const fv: f64 = switch (v) {
                        .float => v.float,
                        .integer => @floatFromInt(v.integer),
                        else => unreachable,
                    };
                    var ub: [17]u8 = undefined;
                    wh.update(std.fmt.bufPrint(&ub, "\"unit\":\"{x:0>8}\"", .{@as(u32, @bitCast(@as(f32, @floatCast(fv))))}) catch unreachable);
                } else {
                    const val_json = try std.json.Stringify.valueAlloc(allocator, v, .{ .whitespace = .minified });
                    defer allocator.free(val_json);
                    const kv_s = try std.fmt.allocPrint(allocator, "\"{s}\":{s}", .{ k, val_json });
                    defer allocator.free(kv_s);
                    wh.update(kv_s);
                }
            }
            wh.update("}");
        }
        wh.update("}}");
        break :blk_wh std.fmt.bytesToHex(wh.finalResult(), .lower);
    };
    @memcpy(man_bytes[w_idx..][0..64], &w_hex_real);

    // Patch signature with SHA-256 of canonical manifest holding 64 zeros.
    const sig_idx = std.mem.indexOf(u8, man_bytes, "\"signature\":\"").? + "\"signature\":\"".len;
    var sh = std.crypto.hash.sha2.Sha256.init(.{});
    sh.update(man_bytes);
    const sig_hex = std.fmt.bytesToHex(sh.finalResult(), .lower);
    @memcpy(man_bytes[sig_idx..][0..64], &sig_hex);

    const cfg_json =
        \\{
        \\  "architectures": ["Qwen4MoeForConditionalGeneration"],
        \\  "model_type": "qwen4_moe",
        \\  "text_config": {
        \\    "hidden_size": 128,
        \\    "intermediate_size": 256,
        \\    "moe_intermediate_size": 256,
        \\    "shared_expert_intermediate_size": 256,
        \\    "num_hidden_layers": 1,
        \\    "num_attention_heads": 4,
        \\    "num_key_value_heads": 2,
        \\    "head_dim": 256,
        \\    "linear_num_key_heads": 2,
        \\    "linear_key_head_dim": 128,
        \\    "linear_num_value_heads": 4,
        \\    "linear_value_head_dim": 128,
        \\    "linear_conv_kernel_dim": 4,
        \\    "indexer_budget": 2048,
        \\    "indexer_compress_ratio": 4,
        \\    "indexer_head_dim": 128,
        \\    "indexer_kv_heads": 1,
        \\    "indexer_n_heads": 2,
        \\    "vocab_size": 128,
        \\    "num_experts": 4,
        \\    "num_experts_per_tok": 2,
        \\    "hc_count": 4,
        \\    "hc_lowrank": 64,
        \\    "full_attention_interval": 4
        \\  },
        \\  "quantization_config": {
        \\    "quant_method": "fitq",
        \\    "manifest": "fitq_manifest.json",
        \\    "tile_order": "input_major"
        \\  }
        \\}
    ;
    const cfg_ple_json =
        \\{
        \\  "architectures": ["Qwen4MoeForConditionalGeneration"],
        \\  "model_type": "qwen4_moe",
        \\  "text_config": {
        \\    "hidden_size": 128,
        \\    "intermediate_size": 256,
        \\    "moe_intermediate_size": 256,
        \\    "shared_expert_intermediate_size": 256,
        \\    "num_hidden_layers": 1,
        \\    "num_attention_heads": 4,
        \\    "num_key_value_heads": 2,
        \\    "head_dim": 256,
        \\    "linear_num_key_heads": 2,
        \\    "linear_key_head_dim": 128,
        \\    "linear_num_value_heads": 4,
        \\    "linear_value_head_dim": 128,
        \\    "linear_conv_kernel_dim": 4,
        \\    "indexer_budget": 2048,
        \\    "indexer_compress_ratio": 4,
        \\    "indexer_head_dim": 128,
        \\    "indexer_kv_heads": 1,
        \\    "indexer_n_heads": 2,
        \\    "vocab_size": 128,
        \\    "num_experts": 4,
        \\    "num_experts_per_tok": 2,
        \\    "hc_count": 4,
        \\    "hc_lowrank": 64,
        \\    "full_attention_interval": 4,
        \\    "ple_embed_dim": 256,
        \\    "ple_conv_kernel_size": 4,
        \\    "ple_layer_ids": [1],
        \\    "ngram_size": 2,
        \\    "heads_per_ngram": 1,
        \\    "split_ngram_parts": 1
        \\  },
        \\  "quantization_config": {
        \\    "quant_method": "fitq",
        \\    "manifest": "fitq_manifest.json",
        \\    "tile_order": "input_major"
        \\  }
        \\}
    ;
    const cfg_path = try std.fs.path.join(allocator, &.{ dir, "config.json" });
    defer allocator.free(cfg_path);
    try std.Io.Dir.cwd().writeFile(io, .{ .sub_path = cfg_path, .data = if (opts.with_ple_and_mtp) cfg_ple_json else cfg_json });

    const man_path = try std.fs.path.join(allocator, &.{ dir, fitq2.manifest_filename });
    defer allocator.free(man_path);
    try std.Io.Dir.cwd().writeFile(io, .{ .sub_path = man_path, .data = man_bytes });
}

test "fitq2_loader VRAM info, TP sharding, input_major k_shard, and MoeExpertPager offload" {
    const allocator = std.testing.allocator;
    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();
    const io = std.testing.io;
    const tmp_dir = try tmp.dir.realPathFileAlloc(io, ".", allocator);
    defer allocator.free(tmp_dir);
    try writeCanonicalManifestAndShard(allocator, io, tmp_dir, .{});
    try std.testing.expect(isFitq2Path(io, tmp_dir));

    const vinfo = try readFitq2VramInfo(allocator, tmp_dir, 1);
    try std.testing.expectEqual(@as(u32, 2), vinfo.mc.quant_version);
    try std.testing.expectEqual(model_config.QuantFormat.fitq, vinfo.mc.quant_format);
    try std.testing.expect(vinfo.full_weights_bytes > 0);
    try std.testing.expect(vinfo.min_moe_pool_bytes > 0);

    const pb_l0 = (try readFitq2PageBytesPerLayer(allocator, tmp_dir, &vinfo.mc, 1, 0)).?;
    defer allocator.free(pb_l0);
    try std.testing.expectEqual(@as(usize, 1), pb_l0.len);

    const cold_ram = (try computeFitq2ColdRamNoSpillBytes(allocator, tmp_dir, &vinfo.mc, 1, 64, 1, false)).?;
    try std.testing.expect(cold_ram > 0);

    const est = try estimateServingVramFromFitq2Tp(allocator, tmp_dir, 2048, 256, 32, .fp16, 1);
    try std.testing.expect(est.weights_bytes > 0);
    try std.testing.expect(est.scratch_bytes > 0);

    const MockHal = struct {
        allocs: std.ArrayList([]align(4096) u8) = .empty,
        sig_vals: [16]u64 align(64) = @splat(1),
        next_sig: usize = 0,
        allocator: std.mem.Allocator,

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

        fn halInterface(self: *@This()) hal.DeviceHAL {
            return .{
                .ctx = self,
                .vtable = &.{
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
                },
            };
        }
    };

    // 1. Offloaded TP=1 load verifying mixed code mask (u32), unit pad[0], and V2 flags.
    {
        var mock = MockHal{ .allocator = allocator };
        defer mock.deinit();
        var qw = try initFromFitq2ShardedEx(allocator, mock.halInterface(), 0, .device_cached, tmp_dir, .{
            .moe_offload_vram_slots_per_layer = 2,
            .moe_offload_ram_slots_per_layer = 2,
        }, 1, 0);
        defer qw.deinit();

        try std.testing.expect(qw.expert_pager != null);
        try std.testing.expect(qw.layers[0].moe.w13.isFitq2());
        try std.testing.expect((qw.layers[0].moe.w13.fitq_desc0.flags & abi.HIX2_FITQ_FLAG_V2) != 0);
        try std.testing.expect((qw.layers[0].moe.w13.fitq_desc0.flags & abi.HIX2_FITQ_FLAG_INPUT_MAJOR) != 0);
        try std.testing.expectEqual(@as(u32, @bitCast(@as(f32, 0.0625))), qw.layers[0].moe.w13.fitq_desc0.pad[0]);
        // Experts 0..3 w13 use fq4, fq2p5, fq6, fq3p5 -> 4 distinct bits in u32 fitq_code_mask.
        const expect_w13_mask: u32 =
            (@as(u32, 1) << abi.HIX2_FITQ_CODE_FQ4) |
            (@as(u32, 1) << abi.HIX2_FITQ_CODE_FQ2P5) |
            (@as(u32, 1) << abi.HIX2_FITQ_CODE_FQ6) |
            (@as(u32, 1) << abi.HIX2_FITQ_CODE_FQ3P5);
        try std.testing.expectEqual(expect_w13_mask, qw.layers[0].moe.w13.fitq_code_mask);
        const expect_w2_mask: u32 =
            (@as(u32, 1) << abi.HIX2_FITQ_CODE_FQ5) |
            (@as(u32, 1) << abi.HIX2_FITQ_CODE_FQ4) |
            (@as(u32, 1) << abi.HIX2_FITQ_CODE_V2_PLAIN8) |
            (@as(u32, 1) << abi.HIX2_FITQ_CODE_FQ1P5);
        try std.testing.expectEqual(expect_w2_mask, qw.layers[0].moe.w2.fitq_code_mask);
    }

    // 2. Resident TP=2 load verifying input_major k_shard & split_half_row_shard slicing.
    {
        var mock = MockHal{ .allocator = allocator };
        defer mock.deinit();
        var qw = try initFromFitq2ShardedEx(allocator, mock.halInterface(), 0, .device_cached, tmp_dir, .{}, 2, 1);
        defer qw.deinit();
        try std.testing.expect(qw.layers[0].moe.w13.isFitq2());
        try std.testing.expect(qw.layers[0].moe.sh_down.isFitq2());
        try std.testing.expectEqual(@as(u32, 128), qw.layers[0].moe.sh_down.fitq_desc0.k_cols);
    }

    // 3. Offloaded TP=1 load rejecting W13 experts with matching rot_in but different sign_in bits.
    {
        var tmp_bad = std.testing.tmpDir(.{});
        defer tmp_bad.cleanup();
        const bad_dir = try tmp_bad.dir.realPathFileAlloc(io, ".", allocator);
        defer allocator.free(bad_dir);
        try writeCanonicalManifestAndShard(allocator, io, bad_dir, .{ .e1_sign_in_alt = true });

        var mock = MockHal{ .allocator = allocator };
        defer mock.deinit();
        try std.testing.expectError(error.UnsupportedFitqRotationBlock, initFromFitq2ShardedEx(allocator, mock.halInterface(), 0, .device_cached, bad_dir, .{
            .moe_offload_vram_slots_per_layer = 2,
            .moe_offload_ram_slots_per_layer = 2,
        }, 1, 0));
    }

    // 4. Zero-copy Disk PLE + FITQ2 MTP wiring + bitwise parity vs RAM PLE.
    {
        var tmp_pm = std.testing.tmpDir(.{});
        defer tmp_pm.cleanup();
        const pm_dir = try tmp_pm.dir.realPathFileAlloc(io, ".", allocator);
        defer allocator.free(pm_dir);
        try writeCanonicalManifestAndShard(allocator, io, pm_dir, .{ .with_ple_and_mtp = true });

        const vinfo_pm = try readFitq2VramInfo(allocator, pm_dir, 1);
        try std.testing.expect(vinfo_pm.has_mtp);

        var mock_ram = MockHal{ .allocator = allocator };
        defer mock_ram.deinit();
        var qw_ram = try initFromFitq2ShardedEx(allocator, mock_ram.halInterface(), 0, .device_cached, pm_dir, .{
            .ple_storage = .ram,
            .speculator_mode = .mtp,
        }, 1, 0);
        defer qw_ram.deinit();
        try std.testing.expectEqual(ngram.PleStorageMode.ram, qw_ram.ple_storage);
        try std.testing.expectEqual(@as(usize, 0), qw_ram.ple_fds.len);
        try std.testing.expect(qw_ram.mtp != null);
        try std.testing.expect(qw_ram.mtp.?.lm_head_q4 == null);

        var mock_disk = MockHal{ .allocator = allocator };
        defer mock_disk.deinit();
        var qw_disk = try initFromFitq2ShardedEx(allocator, mock_disk.halInterface(), 0, .device_cached, pm_dir, .{
            .ple_storage = .disk,
            .speculator_mode = .mtp,
        }, 1, 0);
        defer qw_disk.deinit();
        try std.testing.expectEqual(ngram.PleStorageMode.disk, qw_disk.ple_storage);
        try std.testing.expect(qw_disk.ple_fds.len > 0);
        try std.testing.expect(qw_disk.mtp != null);

        const ple_ram = qw_ram.layers[0].ple.?;
        const ple_disk = qw_disk.layers[0].ple.?;
        var reader = try ngram.DiskPleReader.init(allocator, qw_disk.ple_fds[0], ple_disk.ngram_spec.head_dim);
        defer reader.deinit();
        const rids = [_]u64{ 0, 5, 11, 15 };
        var ram_out: [4 * 128]u16 = undefined;
        var disk_out: [4 * 128]u16 = undefined;
        try ngram.gatherInt8ShardsToF16(&rids, ple_ram.ngram_backing.ram.views, ple_ram.ngram_spec, &ram_out);
        try reader.gatherToF16(&rids, ple_disk.ngram_backing.disk, ple_disk.ngram_spec, &disk_out);
        try std.testing.expectEqualSlices(u16, &ram_out, &disk_out);
    }
}

test "fitq_common TP=2 input_major k_shard & split_half_row_shard numerical parity" {
    const allocator = std.testing.allocator;
    const io = std.testing.io;
    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();
    const tmp_dir = try tmp.dir.realPathFileAlloc(io, ".", allocator);
    defer allocator.free(tmp_dir);
    try writeCanonicalManifestAndShard(allocator, io, tmp_dir, .{});

    var c = try fitq2.open(allocator, io, tmp_dir, .{ .check_config = true, .verify_payload = true });
    defer c.close();
    const src = Fitq2Source{ .head = &c.head, .c_opt = &c, .dir_path = tmp_dir };

    // 1. split_half_row_shard on w13 expert 0 (fq4, rot_in=128, rot_out=64, input_major)
    {
        const rec = c.record("model.language_model.layers.0.mlp.experts.0.gate_up").?;
        const meta = src.metaFromRecord(rec);
        const full_f32 = try src.decodeToF32Alloc(allocator, rec.name);
        defer allocator.free(full_f32);

        const shard = fitq_common.QuantBlobShard{ .split_half_row_shard = .{ .half_rows = 256, .part_off = 128, .part_len = 128 } };
        const plan = try fitq_common.ResolvedMatrixPlan.resolve(meta, shard, v2_codec_opts);
        try std.testing.expect(!plan.needs_reencode_plain8);

        const qbuf = try allocator.alloc(u8, plan.qdataLen());
        defer allocator.free(qbuf);
        try plan.copyQdataBytes(qbuf);
        const sbuf = try allocator.alloc(u8, plan.effScaleLen());
        defer allocator.free(sbuf);
        try plan.fillEffScaleBytes(sbuf);
        const obuf = try allocator.alloc(u8, plan.outSignsLen());
        defer allocator.free(obuf);
        try plan.copyOutSignsBytes(allocator, obuf);
        const smeta = try src.lookupMeta(plan.sign_in_name.?);
        const got = try allocator.alloc(f32, @as(usize, plan.r_out) * plan.k_out);
        defer allocator.free(got);
        const scr = try allocator.alloc(f64, got.len);
        defer allocator.free(scr);
        fitq2.decodeMatrixOriginal(rec.code2, qbuf, sbuf, smeta.signs_bits_bytes, obuf, plan.r_out, plan.k_out, plan.rot_in, plan.rot_out, plan.unit, got, scr);

        for (0..128) |r| {
            try std.testing.expectEqualSlices(f32, full_f32[(128 + r) * 128 ..][0..128], got[r * 128 ..][0..128]);
            try std.testing.expectEqualSlices(f32, full_f32[(256 + 128 + r) * 128 ..][0..128], got[(128 + r) * 128 ..][0..128]);
        }
    }

    // 2. k_shard on sh_down (fq2, rot_in=128 <= k_slice=128, input_major)
    {
        const rec = c.record("model.language_model.layers.0.mlp.shared_expert.down_proj.weight").?;
        const meta = src.metaFromRecord(rec);
        const full_f32 = try src.decodeToF32Alloc(allocator, rec.name);
        defer allocator.free(full_f32);

        const shard = fitq_common.QuantBlobShard{ .k_shard = .{ .k_lo = 128, .k_slice = 128 } };
        const plan = try fitq_common.ResolvedMatrixPlan.resolve(meta, shard, v2_codec_opts);
        try std.testing.expect(!plan.needs_reencode_plain8);

        const qbuf = try allocator.alloc(u8, plan.qdataLen());
        defer allocator.free(qbuf);
        try plan.copyQdataBytes(qbuf);
        const sbuf = try allocator.alloc(u8, plan.effScaleLen());
        defer allocator.free(sbuf);
        try plan.fillEffScaleBytes(sbuf);
        const smeta = try src.lookupMeta(plan.sign_in_name.?);
        const sig_slice = try fitq_common.sliceSignBitsBytes(allocator, smeta.signs_bits_bytes, &.{.{ .row_start = plan.k_lo, .row_count = plan.k_out }});
        defer allocator.free(sig_slice);
        const got = try allocator.alloc(f32, @as(usize, plan.r_out) * plan.k_out);
        defer allocator.free(got);
        const scr = try allocator.alloc(f64, got.len);
        defer allocator.free(scr);
        fitq2.decodeMatrixOriginal(rec.code2, qbuf, sbuf, std.mem.sliceAsBytes(sig_slice), &.{}, plan.r_out, plan.k_out, plan.rot_in, plan.rot_out, plan.unit, got, scr);

        for (0..plan.r_out) |r| {
            try std.testing.expectEqualSlices(f32, full_f32[r * 256 + 128 ..][0..128], got[r * 128 ..][0..128]);
        }
    }

    // 3. k_shard with straddled rot_in (reencoded to v2_plain8) on out_proj (rot_in=256, k_slice=256? use k_lo=128, k_slice=128)
    {
        const rec = c.record("model.language_model.layers.0.linear_attn.out_proj.weight").?;
        const meta = src.metaFromRecord(rec);
        const full_f32 = try src.decodeToF32Alloc(allocator, rec.name);
        defer allocator.free(full_f32);

        const shard = fitq_common.QuantBlobShard{ .k_shard = .{ .k_lo = 128, .k_slice = 128 } };
        const plan = try fitq_common.ResolvedMatrixPlan.resolve(meta, shard, v2_codec_opts);
        try std.testing.expect(plan.needs_reencode_plain8);

        const qbuf = try allocator.alloc(u8, plan.qdataLen());
        defer allocator.free(qbuf);
        const sbuf = try allocator.alloc(u8, plan.effScaleLen());
        defer allocator.free(sbuf);
        plan.encodeF32SliceToPlain8Buffers(full_f32, qbuf, sbuf);
        const got = try allocator.alloc(f32, @as(usize, plan.r_out) * plan.k_out);
        defer allocator.free(got);
        const scr = try allocator.alloc(f64, got.len);
        defer allocator.free(scr);
        fitq2.decodeMatrixOriginal(null, qbuf, sbuf, &.{}, &.{}, plan.r_out, plan.k_out, plan.rot_in, plan.rot_out, 1.0, got, scr);

        var dot: f64 = 0.0;
        var na: f64 = 0.0;
        var nb: f64 = 0.0;
        for (0..plan.r_out) |r| {
            for (0..128) |col| {
                const a: f64 = full_f32[r * 512 + 128 + col];
                const b: f64 = got[r * 128 + col];
                dot += a * b;
                na += a * a;
                nb += b * b;
            }
        }
        const cos = dot / (@sqrt(na) * @sqrt(nb));
        try std.testing.expect(cos > 0.9999);
    }
}

test "fitq_common.estimateArenaBytes gates MTP allocation and removes redundant bloat" {
    const allocator = std.testing.allocator;
    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();
    const io = std.testing.io;
    const tmp_dir = try tmp.dir.realPathFileAlloc(io, ".", allocator);
    defer allocator.free(tmp_dir);
    try writeCanonicalManifestAndShard(allocator, io, tmp_dir, .{ .with_ple_and_mtp = true });

    var c = try fitq2.open(allocator, io, tmp_dir, .{ .check_config = true, .verify_payload = false });
    defer c.close();
    const mc = (try model_config.loadFromDir(allocator, io, tmp_dir)).?;
    const src = Fitq2Source{ .head = &c.head, .c_opt = &c, .dir_path = tmp_dir };
    const sh = try types.Qwen4ShardingPlan.initWithOptions(&mc, 1, 0, .{ .allow_hc_shard = true, .allow_moe_ep = false });

    const without_mtp = try fitq_common.estimateArenaBytes(Fitq2Source, &src, &mc, sh, 1, true, false, v2_codec_opts);
    const with_mtp = try fitq_common.estimateArenaBytes(Fitq2Source, &src, &mc, sh, 1, true, true, v2_codec_opts);
    const expected_mtp = types.Qwen4MtpWeights.computeWeightVramBytes(&mc, 1) + 128 * 1024;
    try std.testing.expectEqual(without_mtp + expected_mtp, with_mtp);

    const sh2 = try types.Qwen4ShardingPlan.initWithOptions(&mc, 2, 0, .{ .allow_hc_shard = false, .allow_moe_ep = true });
    const full_tp1 = try fitq_common.estimateArenaBytes(Fitq2Source, &src, &mc, sh, 1, false, false, v2_codec_opts);
    const full_tp2 = try fitq_common.estimateArenaBytes(Fitq2Source, &src, &mc, sh2, 2, false, false, v2_codec_opts);
    try std.testing.expect(full_tp2 <= full_tp1);
}
