// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the hix2 project
//! Native `FITQ 2.0` (`fitq_manifest.json`, `tile_order: "input_major"`) detection,
//! manifest sizing, dense/MoE/vision/DSpark-MTP weight loading, `expert_pager`
//! offload, and `Fitq2Kernels` dispatch helpers for `Inkling-2-Mini`.
//!
//! Reuses shared infrastructure without duplicating codec or paging logic:
//! - `src/loader/fitq2.zig` (manifest parser, SHA-256 verification, 15-code + `plain8` decoder)
//! - `src/loader/fitq_loader_common.zig` (`Fitq2Source`, `Fitq2Kernels`, `SignCache`,
//!   `ResolvedMatrixPlan`, `buildSingleMatrixDesc`, `isFitq2Path`, `fitq2DirPath`,
//!   `headerRecordBytes`, `decodeInt8RowToF32Alloc`, `decodeExactDataToF32Alloc`)
//! - `src/mem/expert_pager.zig` (`FitqSliceLayout`, `FitqExpertSpec`, `MoeExpertPager`)
//! - `src/model/inkling2/sharding.zig` (`Inkling2ShardingPlan`)
//!
//! Mirrors `hix2#430`'s minimal `decode.zig` hook layout (`Inkling2SourceFormat` enum
//! keeping legacy `HI2BLOB1` intact alongside `fitq2_dir`). Zero new `HIX2_*` env vars.

const std = @import("std");
const abi = @import("abi");
const util = @import("util");
const hal = @import("../../hal/hal.zig");
const arena_mod = @import("../../mem/arena.zig");
const expert_pager = @import("../../mem/expert_pager.zig");
const fitq2 = @import("../../loader/fitq2.zig");
const fitq_loader_common = @import("../../loader/fitq_loader_common.zig");
const model_config = @import("../../loader/model_config.zig");
const cfg = @import("config.zig").Inkling2Config;
const sharding = @import("sharding.zig");
const vision = @import("vision.zig");

pub const isFitq2Path = fitq_loader_common.isFitq2Path;
pub const fitq2DirPath = fitq_loader_common.fitq2DirPath;
pub const Fitq2Source = fitq_loader_common.Fitq2Source;
pub const Fitq2Kernels = fitq_loader_common.Fitq2Kernels;
pub const Fitq2CodeKernels = fitq_loader_common.Fitq2CodeKernels;
pub const SignCache = fitq_loader_common.SignCache;
pub const QuantBlobShard = fitq_loader_common.QuantBlobShard;
const v2_codec_opts = fitq_loader_common.v2_codec_opts;

pub const Inkling2SourceFormat = enum {
    hi2blob1_legacy,
    fitq2_dir,
};

pub const Inkling2MoeLayout = enum {
    split_w1_w3_w2,
    fused_w13_w2,
};

pub const RecordRole = enum {
    embed,
    lm_head,
    dense_sharded,
    dense_msg,
    dense_router,
    dense_other,
    moe_expert,
    vision,
    mtp,
    signs,
    other,
};

pub fn detectSourceFormat(io: std.Io, path: []const u8) Inkling2SourceFormat {
    return if (isFitq2Path(io, path)) .fitq2_dir else .hi2blob1_legacy;
}

/// Returns true iff `path` is a FITQ 2.0 directory (or `<dir>/fitq_manifest.json`)
/// whose `config.json` declares `model_type: "inkling2_loop"`.
pub fn isInkling2Fitq2Dir(allocator: std.mem.Allocator, io: std.Io, path: []const u8) bool {
    if (!isFitq2Path(io, path)) return false;
    const dir = fitq2DirPath(path);
    const mc = (model_config.loadFromDir(allocator, io, dir) catch return false) orelse return false;
    return mc.arch == .inkling2_loop;
}

/// Classifies an Inkling-2 FITQ 2.0 manifest record across all supported naming
/// families (`model.language_model.*`, `model.llm.*`, short `L{l}.*`, `vis.*`,
/// `model.visual.*`, `mtp.*`). Never drops vision or DSpark MTP records.
pub fn classifyRecord(name: []const u8, role: []const u8) RecordRole {
    if (std.mem.eql(u8, role, "signs")) return .signs;
    if (std.mem.eql(u8, role, "vision") or
        std.mem.startsWith(u8, name, "vis.") or
        std.mem.startsWith(u8, name, "model.visual."))
    {
        return .vision;
    }
    if (std.mem.eql(u8, role, "mtp") or
        std.mem.eql(u8, role, "drafter") or
        std.mem.startsWith(u8, name, "mtp."))
    {
        return .mtp;
    }
    if (std.mem.eql(u8, role, "experts") or
        std.mem.indexOf(u8, name, ".mlp.experts.") != null or
        std.mem.indexOf(u8, name, ".moe.e") != null)
    {
        return .moe_expert;
    }
    if (std.mem.eql(u8, role, "embedding") or
        std.mem.eql(u8, name, "embed_tokens.weight") or
        std.mem.eql(u8, name, "model.language_model.embed_tokens.weight") or
        std.mem.eql(u8, name, "model.llm.embed.weight"))
    {
        return .embed;
    }
    if (std.mem.eql(u8, role, "head") or
        std.mem.eql(u8, name, "lm_head.weight") or
        std.mem.eql(u8, name, "model.llm.unembed.weight"))
    {
        return .lm_head;
    }
    if (isShardedDenseName(name)) return .dense_sharded;
    if (isMsgDenseName(name)) return .dense_msg;
    if (std.mem.endsWith(u8, name, ".w_router") or std.mem.endsWith(u8, name, ".mlp.gate.weight")) {
        return .dense_router;
    }
    if (std.mem.startsWith(u8, name, "L") or
        std.mem.startsWith(u8, name, "model.language_model.") or
        std.mem.startsWith(u8, name, "model.llm.") or
        std.mem.eql(u8, role, "layers") or
        std.mem.eql(u8, role, "native"))
    {
        return .dense_other;
    }
    return .other;
}

fn isShardedDenseName(name: []const u8) bool {
    const suffixes = [_][]const u8{
        ".w_q",
        ".w_k",
        ".w_v",
        ".w_gate",
        ".w_rel",
        ".w_sink",
        ".w_o",
        ".w_dyn_k",
        ".w_dyn_v",
        ".self_attn.q_proj.linear.weight",
        ".self_attn.k_proj.linear.weight",
        ".self_attn.v_proj.linear.weight",
        ".self_attn.o_proj.linear.weight",
        ".self_attn.o_proj.gate_proj.weight",
        ".self_attn.relative_position_bias.linear.weight",
        ".self_attn.sink_proj.weight",
        ".self_attn.k_proj.sconv.weight_proj.weight",
        ".self_attn.v_proj.sconv.weight_proj.weight",
        ".attn.wq_du.weight",
        ".attn.wk_dv.weight",
        ".attn.wv_dv.weight",
        ".attn.wo_ud.weight",
        ".attn.gate_attn.weight",
        ".attn.wr_du.weight",
        ".attn.attn_sink_proj.weight",
        ".attn.k_sconv.weight_proj",
        ".attn.v_sconv.weight_proj",
    };
    for (suffixes) |sfx| {
        if (std.mem.endsWith(u8, name, sfx)) return true;
    }
    return false;
}

fn isMsgDenseName(name: []const u8) bool {
    return std.mem.endsWith(u8, name, "_msg_wd") or
        std.mem.endsWith(u8, name, "_msg_wf") or
        std.mem.endsWith(u8, name, "_msg_wg") or
        std.mem.indexOf(u8, name, "_message_gate.") != null;
}

/// Header-derived VRAM sizing summary matching `src/cli/serve.zig`'s `Inkling2PackSizing`.
pub const Fitq2PackSizing = struct {
    has_pack: bool = false,
    payload_bytes: u64 = 0,
    vis_bytes: u64 = 0,
    mtp_bytes: u64 = 0,
    embed_bytes: u64 = 0,
    embed_f16_bytes: u64 = 0,
    lm_head_bytes: u64 = 0,
    sharded_dense_bytes: u64 = 0,
    replicated_other_bytes: u64 = 0,
    hi2_bytes: u64 = 0,
    dense_i8_bytes: u64 = 0,
    has_dspark: bool = false,
    has_vision: bool = false,
    is_single_copy: bool = true,
    num_vision_records: usize = 0,
    num_mtp_records: usize = 0,
    num_expert_records: usize = 0,
};

/// Computes `Fitq2PackSizing` purely from the parsed `fitq_manifest.json` header
/// (zero shard payload reads), preserving all vision and DSpark MTP bytes.
pub fn readPackSizingFromHead(head: *const fitq2.Head, tp_world: u32) Fitq2PackSizing {
    const w64: u64 = @max(@as(u64, 1), tp_world);
    var sz: Fitq2PackSizing = .{
        .has_pack = true,
        .is_single_copy = true,
    };
    for (head.records) |*rec| {
        const b = fitq_loader_common.headerRecordBytes(rec);
        sz.payload_bytes +|= b;
        switch (classifyRecord(rec.name, rec.role)) {
            .vision => {
                sz.vis_bytes +|= b;
                sz.has_vision = true;
                sz.num_vision_records += 1;
            },
            .mtp => {
                sz.mtp_bytes +|= b;
                sz.has_dspark = true;
                sz.num_mtp_records += 1;
            },
            .moe_expert => {
                sz.hi2_bytes +|= b;
                sz.num_expert_records += 1;
            },
            .embed => {
                sz.embed_bytes +|= b;
                if (rec.rank == 2) {
                    sz.embed_f16_bytes +|= rec.shape[0] *| rec.shape[1] *| @sizeOf(u16);
                }
            },
            .lm_head => sz.lm_head_bytes +|= b,
            .dense_sharded => {
                sz.sharded_dense_bytes +|= b;
                if (rec.kind == .exact or rec.kind == .int8row) {
                    const rows: u64 = if (rec.rank >= 1) rec.shape[0] else 1;
                    const cols: u64 = if (rec.rank >= 2) rec.shape[1] else 1;
                    const tot_i8 = std.mem.alignForward(u64, rows * cols, 64) +
                        std.mem.alignForward(u64, rows * @sizeOf(f32), 64) + 128;
                    sz.dense_i8_bytes +|= (tot_i8 + w64 - 1) / w64 + 4096;
                }
            },
            .dense_msg => {
                sz.replicated_other_bytes +|= b;
                if (rec.kind == .exact or rec.kind == .int8row) {
                    const rows: u64 = if (rec.rank >= 1) rec.shape[0] else 1;
                    const cols: u64 = if (rec.rank >= 2) rec.shape[1] else 1;
                    sz.dense_i8_bytes +|= std.mem.alignForward(u64, rows * cols, 64) +
                        std.mem.alignForward(u64, rows * @sizeOf(f32), 64) + 128;
                }
                if (rec.kind != .exact and rec.rank == 2) {
                    const f16_bytes = rec.shape[0] *| rec.shape[1] *| @sizeOf(u16);
                    sz.replicated_other_bytes +|= f16_bytes -| b;
                }
            },
            .dense_router => {
                sz.replicated_other_bytes +|= b;
                sz.dense_i8_bytes +|= std.mem.alignForward(u64, b / 2, 64) + 64;
            },
            .dense_other, .signs, .other => sz.replicated_other_bytes +|= b,
        }
    }
    return sz;
}

pub fn readPackSizing(
    allocator: std.mem.Allocator,
    io: std.Io,
    fitq2_path: []const u8,
    tp_world: u32,
) !Fitq2PackSizing {
    var opened = try fitq_loader_common.openFitq2HeaderAndConfig(allocator, io, fitq2_path, .inkling2_loop);
    defer opened.hdr.deinit();
    return readPackSizingFromHead(&opened.hdr.head, tp_world);
}

// ---------------------------------------------------------------------------
// Dense Matrix & Tensor Uploaders
// ---------------------------------------------------------------------------

pub const Fitq2Mat = struct {
    desc: abi.Hix2FitqDesc = std.mem.zeroes(abi.Hix2FitqDesc),
    desc_va: u64 = 0,
    f16_va: u64 = 0,
    f32_va: u64 = 0,

    pub fn isFitq2(self: Fitq2Mat) bool {
        return (self.desc.flags & abi.HIX2_FITQ_FLAG_V2) != 0;
    }

    pub fn hasDesc(self: Fitq2Mat) bool {
        return self.desc.qdata_va != 0;
    }
};

/// Upper-bound VRAM bytes for a record materialized to FP16/FP32 (used by
/// `loadVisionFromFitq2` and `initDsparkFromFitq2`). Non-tensor metadata records
/// (`.signs`, `.packedrow`) stay sized by serialized payload.
pub fn estimateRecordVramBytes(rec: *const fitq2.Record) u64 {
    return switch (rec.kind) {
        .exact, .int8row, .@"packed", .plain8 => blk: {
            var elems: u64 = 1;
            for (rec.shapeSlice()) |d| elems *|= @intCast(d);
            break :blk elems *| 4 +| 256;
        },
        .signs => fitq_loader_common.headerRecordBytes(rec) +| 128,
        .packedrow => fitq_loader_common.headerRecordBytes(rec) +| 256,
    };
}

fn checkRecordShape2D(rec: *const fitq2.Record, expect_rows: usize, expect_cols: usize) !void {
    if (rec.rank != 2 or rec.shape[0] != expect_rows or rec.shape[1] != expect_cols) {
        return error.InvalidFitqShape;
    }
}

fn checkRotationLimits(rec: *const fitq2.Record) !void {
    if (rec.rot_in > v2_codec_opts.max_rot_in or rec.rot_out > v2_codec_opts.max_rot_out) {
        return error.UnsupportedFitqRotation;
    }
}

/// Uploads a 2D matrix from a `Fitq2Source`, preserving packed/plain8 records as
/// `abi.Hix2FitqDesc` (with `SignCache` deduplication and optional TP sharding).
/// Exact / `int8row` records upload as FP16 by default, or re-encode to `plain8`
/// `Hix2FitqDesc` when `force_desc` is true.
pub fn uploadFitq2Mat(
    allocator: std.mem.Allocator,
    device: hal.DeviceHAL,
    arena: *arena_mod.VramArena,
    src: *const Fitq2Source,
    sign_cache: *SignCache,
    name: []const u8,
    expect_rows: usize,
    expect_cols: usize,
    shard: QuantBlobShard,
    force_desc: bool,
) !Fitq2Mat {
    const rec = try src.head.index().lookup(name, null);
    try checkRecordShape2D(rec, expect_rows, expect_cols);
    const meta = src.metaFromRecord(rec);
    switch (rec.kind) {
        .@"packed", .plain8 => {
            try checkRotationLimits(rec);
            const desc = try fitq_loader_common.buildSingleMatrixDesc(
                Fitq2Source,
                allocator,
                device,
                arena,
                src,
                sign_cache,
                v2_codec_opts,
                meta,
                shard,
                null,
            );
            const desc_sl = try arena.allocUpload(device, std.mem.asBytes(&desc), 64);
            return .{ .desc = desc, .desc_va = desc_sl.va };
        },
        .exact, .int8row => {
            if (force_desc) {
                const desc = try fitq_loader_common.buildSingleMatrixDesc(
                    Fitq2Source,
                    allocator,
                    device,
                    arena,
                    src,
                    sign_cache,
                    v2_codec_opts,
                    meta,
                    shard,
                    null,
                );
                const desc_sl = try arena.allocUpload(device, std.mem.asBytes(&desc), 64);
                return .{ .desc = desc, .desc_va = desc_sl.va };
            }
            const f32_full = try src.decodeToF32Alloc(allocator, name);
            defer allocator.free(f32_full);
            var r_lo: usize = 0;
            var r_cnt: usize = expect_rows;
            var k_lo: usize = 0;
            var k_cnt: usize = expect_cols;
            switch (shard) {
                .full, .expert_shard => {},
                .row_shard => |rs| {
                    if (rs.row_lo + rs.row_count > expect_rows) return error.InvalidRowSlice;
                    r_lo = rs.row_lo;
                    r_cnt = rs.row_count;
                },
                .k_shard => |ks| {
                    if (ks.k_lo + ks.k_slice > expect_cols) return error.InvalidKSlice;
                    k_lo = ks.k_lo;
                    k_cnt = ks.k_slice;
                },
                else => return error.InvalidRowSlice,
            }
            const out_f16 = try allocator.alloc(u16, r_cnt * k_cnt);
            defer allocator.free(out_f16);
            for (0..r_cnt) |ri| {
                const src_row = f32_full[(r_lo + ri) * expect_cols + k_lo ..][0..k_cnt];
                for (src_row, 0..) |v, col| {
                    out_f16[ri * k_cnt + col] = @bitCast(@as(f16, @floatCast(v)));
                }
            }
            const sl = try arena.allocUpload(device, std.mem.sliceAsBytes(out_f16), 64);
            return .{ .f16_va = sl.va };
        },
        else => return error.UnsupportedFitqMatrixKind,
    }
}

/// Uploads any FITQ 2.0 record (exact, `int8row`, `plain8`, or packed) decoded to FP16.
pub fn uploadFitq2F16Tensor(
    allocator: std.mem.Allocator,
    device: hal.DeviceHAL,
    arena: *arena_mod.VramArena,
    src: *const Fitq2Source,
    name: []const u8,
    expect_elems: usize,
) !arena_mod.VramSlice {
    const f32_vals = try src.decodeToF32Alloc(allocator, name);
    defer allocator.free(f32_vals);
    if (f32_vals.len != expect_elems) return error.InvalidFitqShape;
    const f16_vals = try allocator.alloc(u16, expect_elems);
    defer allocator.free(f16_vals);
    for (f32_vals, 0..) |v, i| f16_vals[i] = @bitCast(@as(f16, @floatCast(v)));
    return try arena.allocUpload(device, std.mem.sliceAsBytes(f16_vals), 64);
}

/// Uploads any FITQ 2.0 2D matrix as a guaranteed FP16 buffer (`f16_va != 0`, `desc_va == 0`).
/// Exact records use the zero-dequant `uploadFitq2Mat` fast path; `.packed`/`.plain8`/`.int8row`
/// records are decoded straight to FP16 so raw-pointer consumers (embeddings, loop message gates)
/// never observe `f16_va == 0`.
pub fn uploadFitq2MatAsF16(
    allocator: std.mem.Allocator,
    device: hal.DeviceHAL,
    arena: *arena_mod.VramArena,
    src: *const Fitq2Source,
    sign_cache: *SignCache,
    name: []const u8,
    expected_rows: usize,
    expected_cols: usize,
) !Fitq2Mat {
    const rec = try src.head.index().lookup(name, null);
    if (rec.rank != 2 or rec.shape[0] != expected_rows or rec.shape[1] != expected_cols) return error.InvalidFitqShape;
    if (rec.kind == .exact) {
        const m = try uploadFitq2Mat(allocator, device, arena, src, sign_cache, name, expected_rows, expected_cols, .full, false);
        if (m.f16_va != 0) return m;
    }
    const f16_s = try uploadFitq2F16Tensor(allocator, device, arena, src, name, expected_rows * expected_cols);
    return .{ .f16_va = f16_s.va };
}

/// Uploads any FITQ 2.0 record (exact, `int8row`, `plain8`, or packed) decoded to FP32.
pub fn uploadFitq2F32Tensor(
    allocator: std.mem.Allocator,
    device: hal.DeviceHAL,
    arena: *arena_mod.VramArena,
    src: *const Fitq2Source,
    name: []const u8,
    expect_elems: usize,
) !arena_mod.VramSlice {
    const f32_vals = try src.decodeToF32Alloc(allocator, name);
    defer allocator.free(f32_vals);
    if (f32_vals.len != expect_elems) return error.InvalidFitqShape;
    return try arena.allocUpload(device, std.mem.sliceAsBytes(f32_vals), 64);
}

pub fn findLayerTensor(
    idx: fitq2.Index,
    layer_idx: usize,
    short_sfx: []const u8,
    lm_sfx: []const u8,
    llm_sfx: ?[]const u8,
) ![]const u8 {
    var b0: [192]u8 = undefined;
    var b1: [256]u8 = undefined;
    var b2: [256]u8 = undefined;
    const c0 = try std.fmt.bufPrint(&b0, "L{d}.{s}", .{ layer_idx, short_sfx });
    const c1 = try std.fmt.bufPrint(&b1, "model.language_model.layers.{d}.{s}", .{ layer_idx, lm_sfx });
    const c2: ?[]const u8 = if (llm_sfx) |ls|
        try std.fmt.bufPrint(&b2, "model.llm.layers.{d}.{s}", .{ layer_idx, ls })
    else
        null;
    return try fitq_loader_common.findFirstRecordName(idx, &.{ c0, c1, c2 });
}

// ---------------------------------------------------------------------------
// Dense Layer Loading (TP=1/2/4/8 via Inkling2ShardingPlan)
// ---------------------------------------------------------------------------

pub const Inkling2Fitq2GlobalWeights = struct {
    embed_tokens: Fitq2Mat,
    embed_norm_va: u64,
    norm_va: u64,
    final_ar_q_va: u64,
    lm_head: Fitq2Mat,
    msg_queries_va: u64 = 0,
};

pub const Inkling2Fitq2LayerWeights = struct {
    is_sliding: bool,
    is_loop: bool,
    attn_ar_q_va: u64,
    mlp_ar_q_va: u64,
    attn_norm_w_va: u64,
    post_attn_norm_w_va: u64,
    w_q: Fitq2Mat,
    w_k: Fitq2Mat,
    w_v: Fitq2Mat,
    w_gate: Fitq2Mat,
    w_rel: Fitq2Mat,
    w_sink: Fitq2Mat,
    w_o: Fitq2Mat,
    w_dyn_k: ?Fitq2Mat = null,
    w_dyn_v: ?Fitq2Mat = null,
    qkv_msg_wd: ?Fitq2Mat = null,
    qkv_msg_wf: ?Fitq2Mat = null,
    qkv_msg_wg: ?Fitq2Mat = null,
    mlp_msg_wd: ?Fitq2Mat = null,
    mlp_msg_wf: ?Fitq2Mat = null,
    mlp_msg_wg: ?Fitq2Mat = null,
    q_scale_va: u64,
    rel_scale_va: u64,
    rel_proj_t_va: u64,
    k_conv_w_va: u64,
    v_conv_w_va: u64,
    post_attn_conv_w_va: u64,
    post_mlp_conv_w_va: u64,
    w_router_va: u64,
    router_bias_va: u64,
    moe_layout: Inkling2MoeLayout = .split_w1_w3_w2,
    w1_descs_va: u64 = 0,
    w3_descs_va: u64 = 0,
    w2_descs_va: u64 = 0,
    has_fitq2_dense: bool = false,
    has_fitq2_moe: bool = false,
};

pub fn hasAnyFitq2DenseDesc(
    w_q: Fitq2Mat,
    w_k: Fitq2Mat,
    w_v: Fitq2Mat,
    w_gate: Fitq2Mat,
    w_rel: Fitq2Mat,
    w_sink: Fitq2Mat,
    w_o: Fitq2Mat,
    w_dyn_k: ?Fitq2Mat,
    w_dyn_v: ?Fitq2Mat,
) bool {
    return w_q.hasDesc() or w_k.hasDesc() or w_v.hasDesc() or
        w_gate.hasDesc() or w_rel.hasDesc() or w_sink.hasDesc() or w_o.hasDesc() or
        (if (w_dyn_k) |m| m.hasDesc() else false) or
        (if (w_dyn_v) |m| m.hasDesc() else false);
}

pub fn loadGlobals(
    allocator: std.mem.Allocator,
    device: hal.DeviceHAL,
    arena: *arena_mod.VramArena,
    src: *const Fitq2Source,
    sign_cache: *SignCache,
    mc: *const model_config.ModelConfig,
    sh: sharding.Inkling2ShardingPlan,
    force_dense_desc: bool,
    host_embed: bool,
) !Inkling2Fitq2GlobalWeights {
    const idx = src.head.index();
    const H: usize = @intCast(mc.hidden_size);
    const emb_name = try fitq_loader_common.findFirstRecordName(idx, &.{
        "embed_tokens.weight",
        "model.language_model.embed_tokens.weight",
        "model.llm.embed.weight",
    });
    const emb_rec = try idx.lookup(emb_name, null);
    if (emb_rec.rank != 2 or emb_rec.shape[1] != H) return error.InvalidFitqShape;
    const emb: Fitq2Mat = if (host_embed)
        .{}
    else
        try uploadFitq2MatAsF16(allocator, device, arena, src, sign_cache, emb_name, emb_rec.shape[0], H);

    const emb_norm_name = try fitq_loader_common.findFirstRecordName(idx, &.{
        "embed_norm.weight",
        "model.language_model.embed_tokens.embed_norm.weight",
        "model.llm.embed_norm.weight",
    });
    const norm_name = try fitq_loader_common.findFirstRecordName(idx, &.{
        "norm.weight",
        "model.language_model.norm.weight",
        "model.llm.norm.weight",
    });
    const far_name = try fitq_loader_common.findFirstRecordName(idx, &.{
        "final_ar_q",
        "model.language_model.final_input.query",
        "model.llm.attn_res.output_query",
    });
    const lm_name = try fitq_loader_common.findFirstRecordName(idx, &.{
        "lm_head.weight",
        "model.llm.unembed.weight",
    });
    const lm_rec = try idx.lookup(lm_name, null);
    if (lm_rec.rank != 2 or lm_rec.shape[1] != H) return error.InvalidFitqShape;
    const lm_shard: QuantBlobShard = if (sh.tp_world > 1)
        .{ .row_shard = .{ .row_lo = sh.vocabStart(), .row_count = sh.vocabLocal() } }
    else
        .full;
    const lm_head = try uploadFitq2Mat(allocator, device, arena, src, sign_cache, lm_name, lm_rec.shape[0], H, lm_shard, force_dense_desc);

    var msg_q_va: u64 = 0;
    if (fitq_loader_common.findFirstRecordName(idx, &.{
        "msg_queries",
        "model.language_model.message_input.query",
        "model.llm.middle_cycle_cross_pass_queries",
    })) |mq_name| {
        const mq_rec = try idx.lookup(mq_name, null);
        var elems: usize = 1;
        for (mq_rec.shapeSlice()) |d| elems *= d;
        msg_q_va = (try uploadFitq2F32Tensor(allocator, device, arena, src, mq_name, elems)).va;
    } else |_| {}

    return .{
        .embed_tokens = emb,
        .embed_norm_va = (try uploadFitq2F32Tensor(allocator, device, arena, src, emb_norm_name, H)).va,
        .norm_va = (try uploadFitq2F32Tensor(allocator, device, arena, src, norm_name, H)).va,
        .final_ar_q_va = (try uploadFitq2F32Tensor(allocator, device, arena, src, far_name, H)).va,
        .lm_head = lm_head,
        .msg_queries_va = msg_q_va,
    };
}

/// Decodes `embed_tokens` directly into a 4096-aligned `.host_pinned` GPU-accessible buffer
/// so tight-VRAM `host_embed` placement keeps embeddings out of the VRAM arena.
pub fn loadEmbedTableHostPinned(
    allocator: std.mem.Allocator,
    device: hal.DeviceHAL,
    dev_idx: u32,
    src: *const Fitq2Source,
    mc: *const model_config.ModelConfig,
) !hal.GpuBuf {
    const idx = src.head.index();
    const H: usize = @intCast(mc.hidden_size);
    const emb_name = try fitq_loader_common.findFirstRecordName(idx, &.{
        "embed_tokens.weight",
        "model.language_model.embed_tokens.weight",
        "model.llm.embed.weight",
    });
    const emb_rec = try idx.lookup(emb_name, null);
    if (emb_rec.rank != 2 or emb_rec.shape[1] != H) return error.InvalidFitqShape;
    const n_elems: usize = @intCast(emb_rec.shape[0] * H);
    const emb_len: usize = n_elems * @sizeOf(u16);
    const aligned_emb = std.mem.alignForward(usize, @max(emb_len, 64), 4096);

    const hbuf = try device.allocMem(dev_idx, aligned_emb, .host_pinned);
    errdefer device.freeMem(hbuf);
    const emb_f32 = try src.decodeToF32Alloc(allocator, emb_name);
    defer allocator.free(emb_f32);
    if (emb_f32.len != n_elems) return error.InvalidFitqShape;
    if (hbuf.host_ptr) |hp| {
        const dst_u16: []align(1) u16 = std.mem.bytesAsSlice(u16, hp[0..emb_len]);
        for (emb_f32, 0..) |fv, i| {
            dst_u16[i] = @bitCast(@as(f16, @floatCast(fv)));
        }
        if (aligned_emb > emb_len) @memset(hp[emb_len..aligned_emb], 0);
    } else {
        const f16_buf = try allocator.alloc(u16, n_elems);
        defer allocator.free(f16_buf);
        for (emb_f32, 0..) |fv, i| {
            f16_buf[i] = @bitCast(@as(f16, @floatCast(fv)));
        }
        try device.copyH2D(hbuf, 0, std.mem.sliceAsBytes(f16_buf));
    }
    return hbuf;
}

/// Loads all dense attention/norm/conv/message-gate/router tensors for one Inkling-2
/// layer from a FITQ 2.0 container with TP=1/2/4/8 sharding.
pub fn loadDenseLayer(
    allocator: std.mem.Allocator,
    device: hal.DeviceHAL,
    arena: *arena_mod.VramArena,
    src: *const Fitq2Source,
    sign_cache: *SignCache,
    mc: *const model_config.ModelConfig,
    sh: sharding.Inkling2ShardingPlan,
    layer_idx: usize,
    force_dense_desc: bool,
) !Inkling2Fitq2LayerWeights {
    const idx = src.head.index();
    const H: usize = @intCast(mc.hidden_size);
    const nh_glob: u32 = mc.num_attention_heads;
    const nkv_glob: u32 = mc.num_key_value_heads;
    const D: u32 = mc.head_dim;
    const d_rel: u32 = mc.d_rel;
    const rel_extent: usize = @intCast(mc.rel_extent);
    const q_ch_glob: usize = @as(usize, nh_glob) * D;
    const kv_ch_glob: usize = @as(usize, nkv_glob) * D;
    const nh_loc: u32 = sh.numHeadsLocal();
    const nkv_loc: u32 = sh.numKvHeadsLocal();
    const q_ch_loc: u32 = nh_loc * D;
    const kv_ch_loc: u32 = nkv_loc * D;
    const n_exp: usize = @intCast(mc.n_routed_experts);
    const sconv_k: usize = @intCast(mc.sconv_kernel_size);
    const is_sliding = mc.isSlidingLayer(@intCast(layer_idx));
    const is_loop = mc.isLoopLayer(@intCast(layer_idx));
    const g_ar: usize = if (is_sliding) 1 else 3;

    const q_shard: QuantBlobShard = if (sh.tp_world > 1)
        .{ .row_shard = .{ .row_lo = sh.tp_rank * q_ch_loc, .row_count = q_ch_loc } }
    else
        .full;
    const kv_shard: QuantBlobShard = if (sh.tp_world > 1)
        .{ .row_shard = .{ .row_lo = sh.tp_rank * kv_ch_loc, .row_count = kv_ch_loc } }
    else
        .full;
    const rel_shard: QuantBlobShard = if (sh.tp_world > 1)
        .{ .row_shard = .{ .row_lo = sh.tp_rank * nh_loc * d_rel, .row_count = nh_loc * d_rel } }
    else
        .full;
    const o_shard: QuantBlobShard = if (sh.tp_world > 1)
        .{ .k_shard = .{ .k_lo = sh.tp_rank * q_ch_loc, .k_slice = q_ch_loc } }
    else
        .full;
    const sink_shard: QuantBlobShard = if (sh.tp_world > 1)
        .{ .row_shard = .{ .row_lo = sh.tp_rank * nh_loc, .row_count = nh_loc } }
    else
        .full;

    const w_q = try uploadFitq2Mat(allocator, device, arena, src, sign_cache, try findLayerTensor(idx, layer_idx, "w_q", "self_attn.q_proj.linear.weight", "attn.wq_du.weight"), q_ch_glob, H, q_shard, force_dense_desc);
    const w_k = try uploadFitq2Mat(allocator, device, arena, src, sign_cache, try findLayerTensor(idx, layer_idx, "w_k", "self_attn.k_proj.linear.weight", "attn.wk_dv.weight"), kv_ch_glob, H, kv_shard, force_dense_desc);
    const w_v = try uploadFitq2Mat(allocator, device, arena, src, sign_cache, try findLayerTensor(idx, layer_idx, "w_v", "self_attn.v_proj.linear.weight", "attn.wv_dv.weight"), kv_ch_glob, H, kv_shard, force_dense_desc);
    const w_gate = try uploadFitq2Mat(allocator, device, arena, src, sign_cache, try findLayerTensor(idx, layer_idx, "w_gate", "self_attn.o_proj.gate_proj.weight", "attn.gate_attn.weight"), q_ch_glob, H, q_shard, force_dense_desc);
    const w_rel = try uploadFitq2Mat(allocator, device, arena, src, sign_cache, try findLayerTensor(idx, layer_idx, "w_rel", "self_attn.relative_position_bias.linear.weight", "attn.wr_du.weight"), @as(usize, nh_glob) * d_rel, H, rel_shard, force_dense_desc);
    const w_sink = try uploadFitq2Mat(allocator, device, arena, src, sign_cache, try findLayerTensor(idx, layer_idx, "w_sink", "self_attn.sink_proj.weight", "attn.attn_sink_proj.weight"), nh_glob, H, sink_shard, false);
    const w_o = try uploadFitq2Mat(allocator, device, arena, src, sign_cache, try findLayerTensor(idx, layer_idx, "w_o", "self_attn.o_proj.linear.weight", "attn.wo_ud.weight"), H, q_ch_glob, o_shard, force_dense_desc);

    var w_dyn_k: ?Fitq2Mat = null;
    var w_dyn_v: ?Fitq2Mat = null;
    if (!is_sliding) {
        const dyn_shard: QuantBlobShard = if (sh.tp_world > 1)
            .{ .row_shard = .{ .row_lo = sh.tp_rank * nkv_loc * 4, .row_count = nkv_loc * 4 } }
        else
            .full;
        w_dyn_k = try uploadFitq2Mat(allocator, device, arena, src, sign_cache, try findLayerTensor(idx, layer_idx, "w_dyn_k", "self_attn.k_proj.sconv.weight_proj.weight", "attn.k_sconv.weight_proj"), @as(usize, nkv_glob) * 4, H, dyn_shard, false);
        w_dyn_v = try uploadFitq2Mat(allocator, device, arena, src, sign_cache, try findLayerTensor(idx, layer_idx, "w_dyn_v", "self_attn.v_proj.sconv.weight_proj.weight", "attn.v_sconv.weight_proj"), @as(usize, nkv_glob) * 4, H, dyn_shard, false);
    }

    var qkv_msg_wd: ?Fitq2Mat = null;
    var qkv_msg_wf: ?Fitq2Mat = null;
    var qkv_msg_wg: ?Fitq2Mat = null;
    var mlp_msg_wd: ?Fitq2Mat = null;
    var mlp_msg_wf: ?Fitq2Mat = null;
    var mlp_msg_wg: ?Fitq2Mat = null;
    if (is_loop) {
        const gr: usize = @intCast(mc.loop_gate_rank);
        if (findLayerTensor(idx, layer_idx, "qkv_msg_wd", "q_message_gate.down_proj.weight", null)) |nm| {
            qkv_msg_wd = try uploadFitq2MatAsF16(allocator, device, arena, src, sign_cache, nm, 3 * gr, 2 * H);
        } else |_| {}
        if (findLayerTensor(idx, layer_idx, "qkv_msg_wf", "q_message_gate.forget_gate_proj.weight", null)) |nm| {
            qkv_msg_wf = try uploadFitq2MatAsF16(allocator, device, arena, src, sign_cache, nm, 3 * H, gr);
        } else |_| {}
        if (findLayerTensor(idx, layer_idx, "qkv_msg_wg", "q_message_gate.message_gate_proj.weight", null)) |nm| {
            qkv_msg_wg = try uploadFitq2MatAsF16(allocator, device, arena, src, sign_cache, nm, 3 * H, gr);
        } else |_| {}
        if (findLayerTensor(idx, layer_idx, "mlp_msg_wd", "mlp_message_gate.down_proj.weight", null)) |nm| {
            mlp_msg_wd = try uploadFitq2MatAsF16(allocator, device, arena, src, sign_cache, nm, gr, 2 * H);
        } else |_| {}
        if (findLayerTensor(idx, layer_idx, "mlp_msg_wf", "mlp_message_gate.forget_gate_proj.weight", null)) |nm| {
            mlp_msg_wf = try uploadFitq2MatAsF16(allocator, device, arena, src, sign_cache, nm, H, gr);
        } else |_| {}
        if (findLayerTensor(idx, layer_idx, "mlp_msg_wg", "mlp_message_gate.message_gate_proj.weight", null)) |nm| {
            mlp_msg_wg = try uploadFitq2MatAsF16(allocator, device, arena, src, sign_cache, nm, H, gr);
        } else |_| {}
    }

    const attn_ar_q_va: u64 = if (findLayerTensor(idx, layer_idx, "attn_ar_q", "attention_input.query", "attn_res.attn_query")) |nm|
        (try uploadFitq2F32Tensor(allocator, device, arena, src, nm, g_ar * H)).va
    else |_| blk_z: {
        if (layer_idx != 0) return error.MissingFitqTensor;
        const z = try allocator.alloc(f32, H);
        defer allocator.free(z);
        @memset(z, 0.0);
        break :blk_z (try arena.allocUpload(device, std.mem.sliceAsBytes(z), 64)).va;
    };
    const mlp_ar_q_va = (try uploadFitq2F32Tensor(allocator, device, arena, src, try findLayerTensor(idx, layer_idx, "mlp_ar_q", "mlp_input.query", "attn_res.mlp_query"), H)).va;
    const attn_norm_w_va = (try uploadFitq2F32Tensor(allocator, device, arena, src, try findLayerTensor(idx, layer_idx, "attn_norm_w", if (is_sliding) "input_layernorm.weight" else "q_input_layernorm.weight", if (is_sliding) "attn_norm.weight" else "q_input_norm.weight"), g_ar * H)).va;
    const post_attn_norm_w_va = (try uploadFitq2F32Tensor(allocator, device, arena, src, try findLayerTensor(idx, layer_idx, "post_attn_norm_w", "post_attention_layernorm.weight", "mlp_norm.weight"), H)).va;
    const q_scale_va = (try uploadFitq2F32Tensor(allocator, device, arena, src, try findLayerTensor(idx, layer_idx, "q_scale", "self_attn.q_proj.norm.scale", "attn.q_l2_clip.scale"), q_ch_glob)).va;
    const rel_scale_va = (try uploadFitq2F32Tensor(allocator, device, arena, src, try findLayerTensor(idx, layer_idx, "rel_scale", "self_attn.relative_position_bias.norm.scale", "attn.rel_l2_clip.scale"), @as(usize, nh_glob) * d_rel)).va;
    const rel_proj_t_va = (try uploadFitq2F16Tensor(allocator, device, arena, src, try findLayerTensor(idx, layer_idx, "rel_proj_t", "self_attn.relative_position_bias.proj", "attn.rel_logits_proj.proj"), rel_extent * d_rel)).va;
    const k_conv_w_va = (try uploadFitq2F32Tensor(allocator, device, arena, src, try findLayerTensor(idx, layer_idx, "k_conv_w", if (is_sliding) "self_attn.k_proj.sconv.conv1d.weight" else "self_attn.k_proj.sconv.static_weight", if (is_sliding) "attn.k_sconv.weight" else "attn.k_sconv.static_w"), sconv_k * kv_ch_glob)).va;
    const v_conv_w_va = (try uploadFitq2F32Tensor(allocator, device, arena, src, try findLayerTensor(idx, layer_idx, "v_conv_w", if (is_sliding) "self_attn.v_proj.sconv.conv1d.weight" else "self_attn.v_proj.sconv.static_weight", if (is_sliding) "attn.v_sconv.weight" else "attn.v_sconv.static_w"), sconv_k * kv_ch_glob)).va;
    const post_attn_conv_w_va = (try uploadFitq2F32Tensor(allocator, device, arena, src, try findLayerTensor(idx, layer_idx, "post_attn_conv_w", "post_attention_convolution.conv1d.weight", "attn_sconv.weight"), sconv_k * H)).va;
    const post_mlp_conv_w_va = (try uploadFitq2F32Tensor(allocator, device, arena, src, try findLayerTensor(idx, layer_idx, "post_mlp_conv_w", "post_mlp_convolution.conv1d.weight", "mlp_sconv.weight"), sconv_k * H)).va;
    const w_router_va = (try uploadFitq2F32Tensor(allocator, device, arena, src, try findLayerTensor(idx, layer_idx, "w_router", "mlp.gate.weight", "mlp.gate.weight"), n_exp * H)).va;
    const router_bias_va = (try uploadFitq2F32Tensor(allocator, device, arena, src, try findLayerTensor(idx, layer_idx, "router_bias", "mlp.gate.e_score_correction_bias", "mlp.gate.bias"), n_exp)).va;

    const has_f2 = hasAnyFitq2DenseDesc(w_q, w_k, w_v, w_gate, w_rel, w_sink, w_o, w_dyn_k, w_dyn_v);

    return .{
        .is_sliding = is_sliding,
        .is_loop = is_loop,
        .attn_ar_q_va = attn_ar_q_va,
        .mlp_ar_q_va = mlp_ar_q_va,
        .attn_norm_w_va = attn_norm_w_va,
        .post_attn_norm_w_va = post_attn_norm_w_va,
        .w_q = w_q,
        .w_k = w_k,
        .w_v = w_v,
        .w_gate = w_gate,
        .w_rel = w_rel,
        .w_sink = w_sink,
        .w_o = w_o,
        .w_dyn_k = w_dyn_k,
        .w_dyn_v = w_dyn_v,
        .qkv_msg_wd = qkv_msg_wd,
        .qkv_msg_wf = qkv_msg_wf,
        .qkv_msg_wg = qkv_msg_wg,
        .mlp_msg_wd = mlp_msg_wd,
        .mlp_msg_wf = mlp_msg_wf,
        .mlp_msg_wg = mlp_msg_wg,
        .q_scale_va = q_scale_va,
        .rel_scale_va = rel_scale_va,
        .rel_proj_t_va = rel_proj_t_va,
        .k_conv_w_va = k_conv_w_va,
        .v_conv_w_va = v_conv_w_va,
        .post_attn_conv_w_va = post_attn_conv_w_va,
        .post_mlp_conv_w_va = post_mlp_conv_w_va,
        .w_router_va = w_router_va,
        .router_bias_va = router_bias_va,
        .has_fitq2_dense = has_f2,
    };
}

// ---------------------------------------------------------------------------
// MoE Routed Experts: Resident + Offload (expert_pager.MoeExpertPager)
// ---------------------------------------------------------------------------

pub const ExpertRecordNames = struct {
    layout: Inkling2MoeLayout,
    w1_or_w13: []const u8,
    w3: ?[]const u8 = null,
    w2: []const u8,
};

pub fn resolveExpertRecordNames(idx: fitq2.Index, layer_idx: usize, expert_idx: usize) !ExpertRecordNames {
    var b0: [192]u8 = undefined;
    var b1: [256]u8 = undefined;
    var b2: [256]u8 = undefined;
    var b3: [256]u8 = undefined;

    const w2 = try fitq_loader_common.findFirstRecordName(idx, &.{
        try std.fmt.bufPrint(&b0, "L{d}.moe.e{d}.w2", .{ layer_idx, expert_idx }),
        try std.fmt.bufPrint(&b1, "model.language_model.layers.{d}.mlp.experts.e{d}.w2.weight", .{ layer_idx, expert_idx }),
        try std.fmt.bufPrint(&b2, "model.language_model.layers.{d}.mlp.experts.e{d}.down_proj.weight", .{ layer_idx, expert_idx }),
        try std.fmt.bufPrint(&b3, "model.llm.layers.{d}.mlp.experts.e{d}.w2.weight", .{ layer_idx, expert_idx }),
    });

    if (fitq_loader_common.findFirstRecordName(idx, &.{
        try std.fmt.bufPrint(&b0, "L{d}.moe.e{d}.w13", .{ layer_idx, expert_idx }),
        try std.fmt.bufPrint(&b1, "model.language_model.layers.{d}.mlp.experts.e{d}.w13.weight", .{ layer_idx, expert_idx }),
        try std.fmt.bufPrint(&b2, "model.language_model.layers.{d}.mlp.experts.e{d}.gate_up_proj.weight", .{ layer_idx, expert_idx }),
        try std.fmt.bufPrint(&b3, "model.llm.layers.{d}.mlp.experts.e{d}.w13.weight", .{ layer_idx, expert_idx }),
    })) |w13| {
        return .{ .layout = .fused_w13_w2, .w1_or_w13 = w13, .w3 = null, .w2 = w2 };
    } else |_| {}

    const w1 = try fitq_loader_common.findFirstRecordName(idx, &.{
        try std.fmt.bufPrint(&b0, "L{d}.moe.e{d}.w1", .{ layer_idx, expert_idx }),
        try std.fmt.bufPrint(&b1, "model.language_model.layers.{d}.mlp.experts.e{d}.w1.weight", .{ layer_idx, expert_idx }),
        try std.fmt.bufPrint(&b2, "model.language_model.layers.{d}.mlp.experts.e{d}.gate_proj.weight", .{ layer_idx, expert_idx }),
        try std.fmt.bufPrint(&b3, "model.llm.layers.{d}.mlp.experts.e{d}.w1.weight", .{ layer_idx, expert_idx }),
    });
    const w3 = try fitq_loader_common.findFirstRecordName(idx, &.{
        try std.fmt.bufPrint(&b0, "L{d}.moe.e{d}.w3", .{ layer_idx, expert_idx }),
        try std.fmt.bufPrint(&b1, "model.language_model.layers.{d}.mlp.experts.e{d}.w3.weight", .{ layer_idx, expert_idx }),
        try std.fmt.bufPrint(&b2, "model.language_model.layers.{d}.mlp.experts.e{d}.up_proj.weight", .{ layer_idx, expert_idx }),
        try std.fmt.bufPrint(&b3, "model.llm.layers.{d}.mlp.experts.e{d}.w3.weight", .{ layer_idx, expert_idx }),
    });
    return .{ .layout = .split_w1_w3_w2, .w1_or_w13 = w1, .w3 = w3, .w2 = w2 };
}

pub const ExpertGroupMeta = struct {
    uniform_code: u32 = abi.HIX2_FITQ_CODE_V2_PLAIN8,
    mixed_codes: bool = false,
    code_mask: u32 = 0,
    max_rot_in: u32 = 1,
    max_rot_out: u32 = 1,
    shared_sign_in_va: u64 = 0,
    shared_rot_in: u32 = 1,
    same_act_quant: bool = true,
    r_total: u32 = 0,
    k_cols: u32 = 0,

    pub fn fromDescs(descs: []const abi.Hix2FitqDesc) ExpertGroupMeta {
        if (descs.len == 0) return .{};
        var out: ExpertGroupMeta = .{
            .uniform_code = descs[0].code,
            .max_rot_in = descs[0].rot_in,
            .max_rot_out = descs[0].rot_out,
            .shared_sign_in_va = descs[0].sign_in_va,
            .shared_rot_in = descs[0].rot_in,
            .r_total = descs[0].r_total,
            .k_cols = descs[0].k_cols,
        };
        for (descs) |d| {
            if (d.code < 32) out.code_mask |= (@as(u32, 1) << @intCast(d.code));
            if (d.code != out.uniform_code) out.mixed_codes = true;
            if (d.rot_in > out.max_rot_in) out.max_rot_in = d.rot_in;
            if (d.rot_out > out.max_rot_out) out.max_rot_out = d.rot_out;
            if (d.rot_in != out.shared_rot_in or d.sign_in_va != out.shared_sign_in_va) {
                out.same_act_quant = false;
            }
        }
        return out;
    }
};

pub const LayerExpertMeta = struct {
    layout: Inkling2MoeLayout = .fused_w13_w2,
    w1_or_w13: ExpertGroupMeta = .{},
    w3: ?ExpertGroupMeta = null,
    w2: ExpertGroupMeta = .{},
};

pub const ResidentExpertDescs = struct {
    layout: Inkling2MoeLayout,
    w1_or_w13_va: u64,
    w3_va: u64 = 0,
    w2_va: u64,
    n_experts: usize,
    meta: LayerExpertMeta = .{},
};

/// Uploads all routed experts for one layer into `arena` as `abi.Hix2FitqDesc`
/// descriptor tables (`w1`/`w13`, optional `w3`, `w2`) with TP=1/2/4/8 sharding.
pub fn loadLayerExpertsResident(
    allocator: std.mem.Allocator,
    device: hal.DeviceHAL,
    arena: *arena_mod.VramArena,
    src: *const Fitq2Source,
    sign_cache: *SignCache,
    mc: *const model_config.ModelConfig,
    sh: sharding.Inkling2ShardingPlan,
    layer_idx: usize,
) !ResidentExpertDescs {
    const idx = src.head.index();
    const n_exp: usize = @intCast(mc.n_routed_experts);
    const inter_glob: u32 = mc.intermediate_size;
    const inter_loc: u32 = sh.interLocal();
    const H: usize = @intCast(mc.hidden_size);

    const w13_descs = try allocator.alloc(abi.Hix2FitqDesc, n_exp);
    defer allocator.free(w13_descs);
    const w2_descs = try allocator.alloc(abi.Hix2FitqDesc, n_exp);
    defer allocator.free(w2_descs);
    var w3_descs_opt: ?[]abi.Hix2FitqDesc = null;
    defer if (w3_descs_opt) |d| allocator.free(d);

    var layout: Inkling2MoeLayout = .fused_w13_w2;
    const w1_shard: QuantBlobShard = if (sh.tp_world > 1)
        .{ .row_shard = .{ .row_lo = sh.tp_rank * inter_loc, .row_count = inter_loc } }
    else
        .full;
    const w13_shard: QuantBlobShard = if (sh.tp_world > 1)
        .{ .split_half_row_shard = .{ .half_rows = inter_glob, .part_off = sh.tp_rank * inter_loc, .part_len = inter_loc } }
    else
        .full;
    const w2_shard: QuantBlobShard = if (sh.tp_world > 1)
        .{ .k_shard = .{ .k_lo = sh.tp_rank * inter_loc, .k_slice = inter_loc } }
    else
        .full;

    for (0..n_exp) |e| {
        const names = try resolveExpertRecordNames(idx, layer_idx, e);
        if (e == 0) {
            layout = names.layout;
            if (layout == .split_w1_w3_w2) {
                w3_descs_opt = try allocator.alloc(abi.Hix2FitqDesc, n_exp);
            }
        } else if (names.layout != layout) {
            return error.IncompatibleMoeLayout;
        }
        if (layout == .fused_w13_w2) {
            const m13 = try src.lookupMeta(names.w1_or_w13);
            if (m13.shape[0] != 2 * @as(usize, inter_glob) or m13.shape[1] != H) return error.InvalidFitqShape;
            w13_descs[e] = try fitq_loader_common.buildSingleMatrixDesc(Fitq2Source, allocator, device, arena, src, sign_cache, v2_codec_opts, m13, w13_shard, null);
        } else {
            const m1 = try src.lookupMeta(names.w1_or_w13);
            const m3 = try src.lookupMeta(names.w3.?);
            if (m1.shape[0] != inter_glob or m1.shape[1] != H) return error.InvalidFitqShape;
            if (m3.shape[0] != inter_glob or m3.shape[1] != H) return error.InvalidFitqShape;
            w13_descs[e] = try fitq_loader_common.buildSingleMatrixDesc(Fitq2Source, allocator, device, arena, src, sign_cache, v2_codec_opts, m1, w1_shard, null);
            w3_descs_opt.?[e] = try fitq_loader_common.buildSingleMatrixDesc(Fitq2Source, allocator, device, arena, src, sign_cache, v2_codec_opts, m3, w1_shard, null);
        }
        const m2 = try src.lookupMeta(names.w2);
        if (m2.shape[0] != H or m2.shape[1] != inter_glob) return error.InvalidFitqShape;
        w2_descs[e] = try fitq_loader_common.buildSingleMatrixDesc(Fitq2Source, allocator, device, arena, src, sign_cache, v2_codec_opts, m2, w2_shard, null);
    }

    const w1_va = (try arena.allocUpload(device, std.mem.sliceAsBytes(w13_descs), 64)).va;
    const w3_va: u64 = if (w3_descs_opt) |d3| (try arena.allocUpload(device, std.mem.sliceAsBytes(d3), 64)).va else 0;
    const w2_va = (try arena.allocUpload(device, std.mem.sliceAsBytes(w2_descs), 64)).va;
    const meta: LayerExpertMeta = .{
        .layout = layout,
        .w1_or_w13 = ExpertGroupMeta.fromDescs(w13_descs),
        .w3 = if (w3_descs_opt) |d3| ExpertGroupMeta.fromDescs(d3) else null,
        .w2 = ExpertGroupMeta.fromDescs(w2_descs),
    };
    return .{
        .layout = layout,
        .w1_or_w13_va = w1_va,
        .w3_va = w3_va,
        .w2_va = w2_va,
        .n_experts = n_exp,
        .meta = meta,
    };
}

/// Combined `[w1; w3]` FITQ 2.0 slice owned buffers, suitable for `expert_pager.FitqExpertSpec`.
pub const CombinedW13Buffers = struct {
    qdata: []u8,
    eff_scale: []f32,
    out_signs: []u32,
    sign_in: []u32,
    r_total: u32,
    k_cols: u32,
    code: u32,
    rot_in: u32,
    rot_out: u32,
    flags: u32,
    unit_bits: u32,

    pub fn deinit(self: *CombinedW13Buffers, allocator: std.mem.Allocator) void {
        allocator.free(self.qdata);
        allocator.free(self.eff_scale);
        if (self.out_signs.len > 0) allocator.free(self.out_signs);
        if (self.sign_in.len > 0) allocator.free(self.sign_in);
    }
};

/// Combines compatible split `w1` + `w3` resolved plans into one fused `w13` buffer
/// honoring `input_major` (`[k_tile][r_tile][W]`) vs row-major (`[r_tile][k_tile][W]`)
/// tile order and LSB-first `out_signs` bit concatenation.
pub fn combineSplitW1W3IntoW13(
    allocator: std.mem.Allocator,
    p1: *const fitq_loader_common.ResolvedMatrixPlan,
    p3: *const fitq_loader_common.ResolvedMatrixPlan,
    sign_in_words: []const u32,
) !CombinedW13Buffers {
    if (p1.code_id != p3.code_id or
        p1.k_out != p3.k_out or
        p1.rot_in != p3.rot_in or
        p1.rot_out != p3.rot_out or
        p1.flags != p3.flags or
        p1.unit_bits != p3.unit_bits or
        p1.input_major != p3.input_major or
        p1.w_words != p3.w_words)
    {
        return error.IncompatibleSplitW1W3;
    }
    if ((p1.r_out % 16) != 0 or (p3.r_out % 16) != 0) return error.InvalidFitqShape;
    const r_tot: u32 = p1.r_out + p3.r_out;
    const k_out: u32 = p1.k_out;
    const q1 = try allocator.alloc(u8, p1.qdataLen());
    defer allocator.free(q1);
    try p1.copyQdataBytes(q1);
    const q3 = try allocator.alloc(u8, p3.qdataLen());
    defer allocator.free(q3);
    try p3.copyQdataBytes(q3);

    const q_merged = try allocator.alloc(u8, q1.len + q3.len);
    errdefer allocator.free(q_merged);
    if (p1.code_id == p1.plain8_code_id or !p1.input_major) {
        @memcpy(q_merged[0..q1.len], q1);
        @memcpy(q_merged[q1.len..], q3);
    } else {
        const tile_bytes = p1.w_words * 4;
        const k_tiles: usize = k_out / 16;
        const r1_bytes: usize = (@as(usize, p1.r_out) / 16) * tile_bytes;
        const r3_bytes: usize = (@as(usize, p3.r_out) / 16) * tile_bytes;
        const dst_stride: usize = r1_bytes + r3_bytes;
        for (0..k_tiles) |kt| {
            const dst = q_merged[kt * dst_stride ..][0..dst_stride];
            @memcpy(dst[0..r1_bytes], q1[kt * r1_bytes ..][0..r1_bytes]);
            @memcpy(dst[r1_bytes..], q3[kt * r3_bytes ..][0..r3_bytes]);
        }
    }

    const s1_raw = try allocator.alloc(u8, p1.effScaleLen());
    defer allocator.free(s1_raw);
    try p1.fillEffScaleBytes(s1_raw);
    const s3_raw = try allocator.alloc(u8, p3.effScaleLen());
    defer allocator.free(s3_raw);
    try p3.fillEffScaleBytes(s3_raw);
    const eff_merged = try allocator.alloc(f32, r_tot);
    errdefer allocator.free(eff_merged);
    for (0..p1.r_out) |i| eff_merged[i] = @bitCast(std.mem.readInt(u32, s1_raw[i * 4 ..][0..4], .little));
    for (0..p3.r_out) |i| eff_merged[p1.r_out + i] = @bitCast(std.mem.readInt(u32, s3_raw[i * 4 ..][0..4], .little));

    var out_signs_merged: []u32 = &.{};
    if (p1.rot_out > 1) {
        const os1 = try allocator.alloc(u8, p1.outSignsLen());
        defer allocator.free(os1);
        try p1.copyOutSignsBytes(allocator, os1);
        const os3 = try allocator.alloc(u8, p3.outSignsLen());
        defer allocator.free(os3);
        try p3.copyOutSignsBytes(allocator, os3);
        const out_words = (@as(usize, r_tot) + 31) / 32;
        out_signs_merged = try allocator.alloc(u32, out_words);
        @memset(out_signs_merged, 0);
        for (0..p1.r_out) |bi| {
            const bit = (os1[bi >> 3] >> @intCast(bi & 7)) & 1;
            out_signs_merged[bi >> 5] |= @as(u32, bit) << @intCast(bi & 31);
        }
        for (0..p3.r_out) |bi| {
            const bit = (os3[bi >> 3] >> @intCast(bi & 7)) & 1;
            const db = p1.r_out + bi;
            out_signs_merged[db >> 5] |= @as(u32, bit) << @intCast(db & 31);
        }
    }
    errdefer if (out_signs_merged.len > 0) allocator.free(out_signs_merged);

    const sign_in_dup: []u32 = if (p1.rot_in > 1 and sign_in_words.len > 0)
        try allocator.dupe(u32, sign_in_words)
    else
        &.{};

    return .{
        .qdata = q_merged,
        .eff_scale = eff_merged,
        .out_signs = out_signs_merged,
        .sign_in = sign_in_dup,
        .r_total = r_tot,
        .k_cols = k_out,
        .code = p1.code_id,
        .rot_in = p1.rot_in,
        .rot_out = p1.rot_out,
        .flags = p1.flags,
        .unit_bits = p1.unit_bits,
    };
}

/// Computes cold offloaded expert RAM bytes per rank purely from `fitq_manifest.json`
/// header metadata (no shard payload reads), reusing `MoeExpertPager.computeColdRamNoSpillBytes`.
pub fn computeColdRamNoSpillBytesFromFitq2(
    allocator: std.mem.Allocator,
    io: std.Io,
    fitq2_path: []const u8,
    mc: *const model_config.ModelConfig,
    tp_world: u32,
    moe_offload_vram_mb: usize,
    min_slots_per_layer: usize,
    non_inclusive: bool,
) !?u64 {
    if (mc.n_routed_experts == 0) return null;
    var opened = try fitq_loader_common.openFitq2HeaderAndConfig(allocator, io, fitq2_path, .inkling2_loop);
    defer opened.hdr.deinit();
    const src = Fitq2Source{ .head = &opened.hdr.head };
    return try computeColdRamNoSpillBytesFromSource(
        allocator,
        &src,
        mc,
        tp_world,
        moe_offload_vram_mb,
        min_slots_per_layer,
        non_inclusive,
    );
}

pub fn computeColdRamNoSpillBytesFromSource(
    allocator: std.mem.Allocator,
    src: *const Fitq2Source,
    mc: *const model_config.ModelConfig,
    tp_world: u32,
    moe_offload_vram_mb: usize,
    min_slots_per_layer: usize,
    non_inclusive: bool,
) !?u64 {
    if (mc.n_routed_experts == 0) return null;
    const idx = src.head.index();
    const n_layers: usize = @intCast(mc.num_hidden_layers);
    const n_exp: usize = @intCast(mc.n_routed_experts);
    const w64: u64 = @max(@as(u64, 1), tp_world);

    const page_bytes = try allocator.alloc(usize, n_layers);
    defer allocator.free(page_bytes);
    @memset(page_bytes, 0);

    for (0..n_layers) |l| {
        var max_exp_bytes: u64 = 256;
        for (0..n_exp) |e| {
            const names = resolveExpertRecordNames(idx, l, e) catch return null;
            var total_e: u64 = 0;
            const r1 = idx.lookup(names.w1_or_w13, null) catch return null;
            total_e += (fitq_loader_common.headerRecordBytes(r1) + w64 - 1) / w64 + 128;
            if (names.w3) |n3| {
                const r3 = idx.lookup(n3, null) catch return null;
                total_e += (fitq_loader_common.headerRecordBytes(r3) + w64 - 1) / w64 + 128;
            }
            const r2 = idx.lookup(names.w2, null) catch return null;
            // K-sharding splits W2 columns (qdata), NOT its output row scales (r_out * 4).
            const r2_total_b = fitq_loader_common.headerRecordBytes(r2);
            const r2_scale_b: u64 = if (r2.rank >= 1) r2.shape[0] *| @sizeOf(f32) else 0;
            const r2_q_b = r2_total_b -| r2_scale_b;
            total_e += (r2_q_b + w64 - 1) / w64 +| r2_scale_b +| 256;
            max_exp_bytes = @max(max_exp_bytes, total_e);
        }
        page_bytes[l] = std.mem.alignForward(usize, @intCast(max_exp_bytes), 256);
    }

    return try expert_pager.MoeExpertPager.computeColdRamNoSpillBytes(allocator, n_layers, n_exp, page_bytes, .{
        .vram_budget_mb = moe_offload_vram_mb,
        .min_slots_per_layer = min_slots_per_layer,
        .non_inclusive = non_inclusive,
    });
}

fn buildFitqSliceSpecFromPlan(
    ta: std.mem.Allocator,
    src: *const Fitq2Source,
    meta: fitq_loader_common.RecordMeta,
    plan: *const fitq_loader_common.ResolvedMatrixPlan,
) !expert_pager.FitqSliceSpec {
    if (plan.needs_reencode_plain8) {
        const full_f32 = try src.decodeToF32Alloc(ta, meta.name);
        const q_u8 = try ta.alloc(u8, plan.qdataLen());
        const s_raw = try ta.alloc(u8, plan.effScaleLen());
        plan.encodeF32SliceToPlain8Buffers(full_f32, q_u8, s_raw);
        const s_f32 = try ta.alloc(f32, plan.r_out);
        for (0..plan.r_out) |i| s_f32[i] = @bitCast(std.mem.readInt(u32, s_raw[i * 4 ..][0..4], .little));
        return .{
            .r_total = plan.r_out,
            .k_cols = plan.k_out,
            .code = v2_codec_opts.plain8_code_id,
            .rot_in = 1,
            .rot_out = 1,
            .flags = v2_codec_opts.flag_base,
            .unit_bits = 0,
            .qdata = q_u8,
            .eff_scale = s_f32,
            .sign_in = &.{},
            .out_signs = &.{},
        };
    }
    const q = try ta.alloc(u8, plan.qdataLen());
    try plan.copyQdataBytes(q);
    const s_raw = try ta.alloc(u8, plan.effScaleLen());
    try plan.fillEffScaleBytes(s_raw);
    const s_f32 = try ta.alloc(f32, plan.r_out);
    for (0..plan.r_out) |i| s_f32[i] = @bitCast(std.mem.readInt(u32, s_raw[i * 4 ..][0..4], .little));
    const os: []u32 = if (plan.rot_out > 1) blk_os: {
        const os_b = try ta.alloc(u8, plan.outSignsLen());
        try plan.copyOutSignsBytes(ta, os_b);
        const os_w = try ta.alloc(u32, os_b.len / 4);
        for (0..os_w.len) |wi| os_w[wi] = std.mem.readInt(u32, os_b[wi * 4 ..][0..4], .little);
        break :blk_os os_w;
    } else &.{};
    const si: []u32 = if (plan.rot_in > 1) blk_si: {
        const smeta = try src.lookupMeta(plan.sign_in_name orelse return error.MissingFitqSignIn);
        break :blk_si try fitq_loader_common.sliceSignBitsBytes(ta, smeta.signs_bits_bytes, &.{.{ .row_start = plan.k_lo, .row_count = plan.k_out }});
    } else &.{};
    return .{
        .r_total = plan.r_out,
        .k_cols = plan.k_out,
        .code = plan.code_id,
        .rot_in = plan.rot_in,
        .rot_out = plan.rot_out,
        .flags = plan.flags,
        .unit_bits = plan.unit_bits,
        .qdata = q,
        .eff_scale = s_f32,
        .sign_in = si,
        .out_signs = os,
    };
}

fn fitqSliceLayoutFromPlan(plan: *const fitq_loader_common.ResolvedMatrixPlan) expert_pager.FitqSliceLayout {
    if (plan.needs_reencode_plain8) {
        return .{
            .r_total = plan.r_out,
            .k_cols = plan.k_out,
            .code = v2_codec_opts.plain8_code_id,
            .rot_in = 1,
            .rot_out = 1,
            .flags = v2_codec_opts.flag_base,
            .qdata_len = plan.qdataLen(),
            .eff_scale_len = plan.effScaleLen(),
            .sign_in_len = 0,
            .out_signs_len = 0,
        };
    }
    return .{
        .r_total = plan.r_out,
        .k_cols = plan.k_out,
        .code = plan.code_id,
        .rot_in = plan.rot_in,
        .rot_out = plan.rot_out,
        .flags = plan.flags,
        .unit_bits = plan.unit_bits,
        .qdata_len = plan.qdataLen(),
        .eff_scale_len = plan.effScaleLen(),
        .sign_in_len = if (plan.rot_in > 1) (@as(usize, plan.k_out) / 32) * @sizeOf(u32) else 0,
        .out_signs_len = if (plan.rot_out > 1) plan.outSignsLen() else 0,
    };
}

/// 3-tier MoE Expert Weight Pager wrapper for Inkling-2 FITQ 2.0 experts,
/// reusing `expert_pager.MoeExpertPager` (`initStaged` + `stageLayerFitqSpecs`)
/// so peak host staging RAM stays bounded to one layer at a time.
pub const Inkling2Fitq2Pager = struct {
    allocator: std.mem.Allocator,
    pager: expert_pager.MoeExpertPager,
    /// Per-layer uniform `sign_in` words (empty if `rot_in == 1` or non-uniform across experts).
    shared_w13_sign_in: [][]u32,
    shared_w2_sign_in: [][]u32,
    w13_same_act_transform: []bool,
    w2_same_act_transform: []bool,

    pub fn initFromSource(
        allocator: std.mem.Allocator,
        device: ?hal.DeviceHAL,
        q_copy: ?hal.QueueHandle,
        src: *const Fitq2Source,
        mc: *const model_config.ModelConfig,
        sh: sharding.Inkling2ShardingPlan,
        offload_cfg: expert_pager.MoeOffloadConfig,
    ) !Inkling2Fitq2Pager {
        const idx = src.head.index();
        const n_layers: usize = @intCast(mc.num_hidden_layers);
        const n_exp: usize = @intCast(mc.n_routed_experts);
        const inter_glob: u32 = mc.intermediate_size;
        const inter_loc: u32 = sh.interLocal();

        var arena_tmp = std.heap.ArenaAllocator.init(allocator);
        defer arena_tmp.deinit();
        const ta = arena_tmp.allocator();

        const shared_w13_si = try allocator.alloc([]u32, n_layers);
        @memset(shared_w13_si, &.{});
        errdefer {
            for (shared_w13_si) |s| if (s.len > 0) allocator.free(s);
            allocator.free(shared_w13_si);
        }
        const shared_w2_si = try allocator.alloc([]u32, n_layers);
        @memset(shared_w2_si, &.{});
        errdefer {
            for (shared_w2_si) |s| if (s.len > 0) allocator.free(s);
            allocator.free(shared_w2_si);
        }
        const w13_same = try allocator.alloc(bool, n_layers);
        errdefer allocator.free(w13_same);
        const w2_same = try allocator.alloc(bool, n_layers);
        errdefer allocator.free(w2_same);
        @memset(w13_same, true);
        @memset(w2_same, true);

        const w1_shard: QuantBlobShard = if (sh.tp_world > 1)
            .{ .row_shard = .{ .row_lo = sh.tp_rank * inter_loc, .row_count = inter_loc } }
        else
            .full;
        const w13_shard: QuantBlobShard = if (sh.tp_world > 1)
            .{ .split_half_row_shard = .{ .half_rows = inter_glob, .part_off = sh.tp_rank * inter_loc, .part_len = inter_loc } }
        else
            .full;
        const w2_shard: QuantBlobShard = if (sh.tp_world > 1)
            .{ .k_shard = .{ .k_lo = sh.tp_rank * inter_loc, .k_slice = inter_loc } }
        else
            .full;

        const page_bytes = try allocator.alloc(usize, n_layers);
        defer allocator.free(page_bytes);
        for (0..n_layers) |l| {
            var max_slab: usize = 256;
            for (0..n_exp) |e| {
                const names = try resolveExpertRecordNames(idx, l, e);
                const w13_lay: expert_pager.FitqSliceLayout = if (names.layout == .fused_w13_w2) blk_fl: {
                    const m13 = try src.lookupMeta(names.w1_or_w13);
                    const p13 = try fitq_loader_common.ResolvedMatrixPlan.resolve(m13, w13_shard, v2_codec_opts);
                    break :blk_fl fitqSliceLayoutFromPlan(&p13);
                } else blk_sl: {
                    const m1 = try src.lookupMeta(names.w1_or_w13);
                    const m3 = try src.lookupMeta(names.w3.?);
                    const p1 = try fitq_loader_common.ResolvedMatrixPlan.resolve(m1, w1_shard, v2_codec_opts);
                    const p3 = try fitq_loader_common.ResolvedMatrixPlan.resolve(m3, w1_shard, v2_codec_opts);
                    const l1 = fitqSliceLayoutFromPlan(&p1);
                    const l3 = fitqSliceLayoutFromPlan(&p3);
                    break :blk_sl .{
                        .r_total = l1.r_total + l3.r_total,
                        .k_cols = l1.k_cols,
                        .code = l1.code,
                        .rot_in = l1.rot_in,
                        .rot_out = l1.rot_out,
                        .flags = l1.flags,
                        .unit_bits = l1.unit_bits,
                        .qdata_len = l1.qdata_len + l3.qdata_len,
                        .eff_scale_len = l1.eff_scale_len + l3.eff_scale_len,
                        .sign_in_len = @max(l1.sign_in_len, l3.sign_in_len),
                        .out_signs_len = if (l1.rot_out > 1 or l3.rot_out > 1) ((@as(usize, l1.r_total + l3.r_total) + 31) / 32) * @sizeOf(u32) else 0,
                    };
                };
                const m2 = try src.lookupMeta(names.w2);
                const p2 = try fitq_loader_common.ResolvedMatrixPlan.resolve(m2, w2_shard, v2_codec_opts);
                const w2_lay = fitqSliceLayoutFromPlan(&p2);
                max_slab = @max(max_slab, try expert_pager.computeFitqExpertSlabBytes(.{ .w13 = w13_lay, .w2 = w2_lay }));
            }
            page_bytes[l] = max_slab;
        }

        var pager = try expert_pager.MoeExpertPager.initStaged(allocator, device, q_copy, n_layers, n_exp, page_bytes, offload_cfg);
        errdefer pager.deinit();

        for (0..n_layers) |l| {
            defer _ = arena_tmp.reset(.retain_capacity);
            const exps = try ta.alloc(expert_pager.FitqExpertSpec, n_exp);
            var ref_w13_rot: u32 = 0;
            var ref_w13_si: []const u32 = &.{};
            var ref_w2_rot: u32 = 0;
            var ref_w2_si: []const u32 = &.{};
            for (0..n_exp) |e| {
                const names = try resolveExpertRecordNames(idx, l, e);
                const w13_spec: expert_pager.FitqSliceSpec = if (names.layout == .fused_w13_w2) blk_f: {
                    const m13 = try src.lookupMeta(names.w1_or_w13);
                    const p13 = try fitq_loader_common.ResolvedMatrixPlan.resolve(m13, w13_shard, v2_codec_opts);
                    break :blk_f try buildFitqSliceSpecFromPlan(ta, src, m13, &p13);
                } else blk_s: {
                    const m1 = try src.lookupMeta(names.w1_or_w13);
                    const m3 = try src.lookupMeta(names.w3.?);
                    const p1 = try fitq_loader_common.ResolvedMatrixPlan.resolve(m1, w1_shard, v2_codec_opts);
                    const p3 = try fitq_loader_common.ResolvedMatrixPlan.resolve(m3, w1_shard, v2_codec_opts);
                    if (p1.needs_reencode_plain8 or p3.needs_reencode_plain8) {
                        const s1 = try buildFitqSliceSpecFromPlan(ta, src, m1, &p1);
                        const s3 = try buildFitqSliceSpecFromPlan(ta, src, m3, &p3);
                        if (s1.code != v2_codec_opts.plain8_code_id or s3.code != v2_codec_opts.plain8_code_id or s1.k_cols != s3.k_cols) {
                            return error.IncompatibleSplitW1W3;
                        }
                        const q_m = try ta.alloc(u8, s1.qdata.len + s3.qdata.len);
                        @memcpy(q_m[0..s1.qdata.len], s1.qdata);
                        @memcpy(q_m[s1.qdata.len..], s3.qdata);
                        const sc_m = try ta.alloc(f32, s1.eff_scale.len + s3.eff_scale.len);
                        @memcpy(sc_m[0..s1.eff_scale.len], s1.eff_scale);
                        @memcpy(sc_m[s1.eff_scale.len..], s3.eff_scale);
                        break :blk_s .{
                            .r_total = s1.r_total + s3.r_total,
                            .k_cols = s1.k_cols,
                            .code = v2_codec_opts.plain8_code_id,
                            .rot_in = 1,
                            .rot_out = 1,
                            .flags = v2_codec_opts.flag_base,
                            .unit_bits = 0,
                            .qdata = q_m,
                            .eff_scale = sc_m,
                            .sign_in = &.{},
                            .out_signs = &.{},
                        };
                    }
                    const si_words: []u32 = if (p1.rot_in > 1) blk_si: {
                        const smeta1 = try src.lookupMeta(p1.sign_in_name orelse return error.MissingFitqSignIn);
                        const si1 = try fitq_loader_common.sliceSignBitsBytes(ta, smeta1.signs_bits_bytes, &.{.{ .row_start = p1.k_lo, .row_count = p1.k_out }});
                        if (p3.rot_in > 1) {
                            const smeta3 = try src.lookupMeta(p3.sign_in_name orelse return error.MissingFitqSignIn);
                            const si3 = try fitq_loader_common.sliceSignBitsBytes(ta, smeta3.signs_bits_bytes, &.{.{ .row_start = p3.k_lo, .row_count = p3.k_out }});
                            if (!std.mem.eql(u32, si1, si3)) return error.IncompatibleSplitW1W3SignIn;
                        }
                        break :blk_si si1;
                    } else if (p3.rot_in > 1) {
                        return error.IncompatibleSplitW1W3SignIn;
                    } else &.{};
                    const merged = try combineSplitW1W3IntoW13(ta, &p1, &p3, si_words);
                    break :blk_s .{
                        .r_total = merged.r_total,
                        .k_cols = merged.k_cols,
                        .code = merged.code,
                        .rot_in = merged.rot_in,
                        .rot_out = merged.rot_out,
                        .flags = merged.flags,
                        .unit_bits = merged.unit_bits,
                        .qdata = merged.qdata,
                        .eff_scale = merged.eff_scale,
                        .sign_in = merged.sign_in,
                        .out_signs = merged.out_signs,
                    };
                };

                const m2 = try src.lookupMeta(names.w2);
                const p2 = try fitq_loader_common.ResolvedMatrixPlan.resolve(m2, w2_shard, v2_codec_opts);
                const w2_spec = try buildFitqSliceSpecFromPlan(ta, src, m2, &p2);

                if (e == 0) {
                    ref_w13_rot = w13_spec.rot_in;
                    ref_w13_si = w13_spec.sign_in;
                    ref_w2_rot = w2_spec.rot_in;
                    ref_w2_si = w2_spec.sign_in;
                } else {
                    if (w13_spec.rot_in != ref_w13_rot or !std.mem.eql(u32, w13_spec.sign_in, ref_w13_si)) {
                        w13_same[l] = false;
                    }
                    if (w2_spec.rot_in != ref_w2_rot or !std.mem.eql(u32, w2_spec.sign_in, ref_w2_si)) {
                        w2_same[l] = false;
                    }
                }

                exps[e] = .{
                    .w13 = w13_spec,
                    .w2 = w2_spec,
                };
            }
            if (w13_same[l] and ref_w13_si.len > 0) {
                shared_w13_si[l] = try allocator.dupe(u32, ref_w13_si);
            }
            if (w2_same[l] and ref_w2_si.len > 0) {
                shared_w2_si[l] = try allocator.dupe(u32, ref_w2_si);
            }
            try pager.stageLayerFitqSpecs(l, exps);
        }

        return .{
            .allocator = allocator,
            .pager = pager,
            .shared_w13_sign_in = shared_w13_si,
            .shared_w2_sign_in = shared_w2_si,
            .w13_same_act_transform = w13_same,
            .w2_same_act_transform = w2_same,
        };
    }

    pub fn deinit(self: *Inkling2Fitq2Pager) void {
        self.pager.deinit();
        for (self.shared_w13_sign_in) |s| if (s.len > 0) self.allocator.free(s);
        self.allocator.free(self.shared_w13_sign_in);
        for (self.shared_w2_sign_in) |s| if (s.len > 0) self.allocator.free(s);
        self.allocator.free(self.shared_w2_sign_in);
        self.allocator.free(self.w13_same_act_transform);
        self.allocator.free(self.w2_same_act_transform);
    }

    pub fn attachLayerDescTables(
        self: *Inkling2Fitq2Pager,
        layer_idx: usize,
        w13_buf: hal.GpuBuf,
        w13_off: usize,
        w2_buf: hal.GpuBuf,
        w2_off: usize,
    ) void {
        self.pager.attachLayerDescTables(layer_idx, w13_buf, w13_off, w2_buf, w2_off);
    }

    pub fn attachHostEmuDescs(
        self: *Inkling2Fitq2Pager,
        layer_idx: usize,
        w13_descs: []abi.Hix2FitqDesc,
        w2_descs: []abi.Hix2FitqDesc,
    ) void {
        self.pager.core.layers[layer_idx].tables.emu_fitq_descs_w13 = w13_descs;
        self.pager.core.layers[layer_idx].tables.emu_fitq_descs_w2 = w2_descs;
    }

    pub fn layerExpertMeta(
        self: *const Inkling2Fitq2Pager,
        layer_idx: usize,
        shared_w13_si_va: u64,
        shared_w2_si_va: u64,
    ) LayerExpertMeta {
        const lay = &self.pager.core.layers[layer_idx];
        const n_exp = lay.metas.len;
        if (n_exp == 0) return .{};

        const d13_0 = lay.metas[0].makeDescFitqW13(0);
        const d2_0 = lay.metas[0].makeDescFitqW2(0);
        var m13: ExpertGroupMeta = .{
            .uniform_code = d13_0.code,
            .max_rot_in = d13_0.rot_in,
            .max_rot_out = d13_0.rot_out,
            .shared_sign_in_va = if (self.w13_same_act_transform[layer_idx]) shared_w13_si_va else 0,
            .shared_rot_in = d13_0.rot_in,
            .same_act_quant = self.w13_same_act_transform[layer_idx],
            .r_total = d13_0.r_total,
            .k_cols = d13_0.k_cols,
        };
        var m2: ExpertGroupMeta = .{
            .uniform_code = d2_0.code,
            .max_rot_in = d2_0.rot_in,
            .max_rot_out = d2_0.rot_out,
            .shared_sign_in_va = if (self.w2_same_act_transform[layer_idx]) shared_w2_si_va else 0,
            .shared_rot_in = d2_0.rot_in,
            .same_act_quant = self.w2_same_act_transform[layer_idx],
            .r_total = d2_0.r_total,
            .k_cols = d2_0.k_cols,
        };
        for (lay.metas) |*rm| {
            const d13 = rm.makeDescFitqW13(0);
            if (d13.code < 32) m13.code_mask |= (@as(u32, 1) << @intCast(d13.code));
            if (d13.code != m13.uniform_code) m13.mixed_codes = true;
            if (d13.rot_in > m13.max_rot_in) m13.max_rot_in = d13.rot_in;
            if (d13.rot_out > m13.max_rot_out) m13.max_rot_out = d13.rot_out;
            const d2 = rm.makeDescFitqW2(0);
            if (d2.code < 32) m2.code_mask |= (@as(u32, 1) << @intCast(d2.code));
            if (d2.code != m2.uniform_code) m2.mixed_codes = true;
            if (d2.rot_in > m2.max_rot_in) m2.max_rot_in = d2.rot_in;
            if (d2.rot_out > m2.max_rot_out) m2.max_rot_out = d2.rot_out;
        }
        return .{
            .layout = .fused_w13_w2,
            .w1_or_w13 = m13,
            .w3 = null,
            .w2 = m2,
        };
    }

    pub fn layerVramSlots(self: *const Inkling2Fitq2Pager, layer_idx: usize) usize {
        return self.pager.layerVramSlots(layer_idx);
    }

    pub fn unpinLayer(self: *Inkling2Fitq2Pager, layer_idx: usize) void {
        self.pager.unpinLayer(layer_idx);
    }

    pub fn unpinAllLayers(self: *Inkling2Fitq2Pager) void {
        self.pager.unpinAllLayers();
    }

    pub fn prepareLayerExperts(
        self: *Inkling2Fitq2Pager,
        layer_idx: usize,
        expert_ids: []const u32,
        q_compute: ?hal.QueueHandle,
    ) !void {
        try self.pager.prepareLayerExperts(layer_idx, expert_ids, q_compute);
    }

    pub fn prepareLayerExpertsEx(
        self: *Inkling2Fitq2Pager,
        layer_idx: usize,
        expert_ids: []const u32,
        q_compute: ?hal.QueueHandle,
        is_scan: bool,
    ) !void {
        try self.pager.prepareLayerExpertsEx(layer_idx, expert_ids, q_compute, is_scan);
    }

    pub fn beginPrepareLayerExpertsEx(
        self: *Inkling2Fitq2Pager,
        layer_idx: usize,
        expert_ids: []const u32,
        is_scan: bool,
    ) !expert_pager.PrepareHandle {
        return try self.pager.beginPrepareLayerExpertsEx(layer_idx, expert_ids, is_scan);
    }

    pub fn finishPrepareLayerExperts(
        self: *Inkling2Fitq2Pager,
        handle: expert_pager.PrepareHandle,
        q_compute: ?hal.QueueHandle,
    ) !void {
        try self.pager.finishPrepareLayerExperts(handle, q_compute);
    }

    pub fn prefetchLayerExperts(
        self: *Inkling2Fitq2Pager,
        layer_idx: usize,
        expert_ids: []const u32,
    ) !void {
        try self.pager.prefetchLayerExperts(layer_idx, expert_ids);
    }

    pub fn isExpertResidentInVram(self: *const Inkling2Fitq2Pager, layer_idx: usize, eid: u32) bool {
        return self.pager.isExpertResidentInVram(layer_idx, eid);
    }
};

// ---------------------------------------------------------------------------
// Fitq2Kernels Dispatch Helpers (mirrors hi2_v7_pack.dispatchExpertProjV7)
// ---------------------------------------------------------------------------

pub const DenseDispatchRoute = enum {
    gemv_sk4,
    gemv,
    gemv_m4,
    gemv_m8,
    gemm_bm16,
    gemm_bm32,
    gemm_bm64,
    gemm_bm64_bn128,
};

pub fn fitq2SupportsBm64Bn128(code: u32) bool {
    if (code >= abi.HIX2_FITQ_CODE_FQ2P5 and code <= abi.HIX2_FITQ_CODE_V2_PLAIN8) return true;
    return false;
}

pub fn canShareActQuant(a: Fitq2Mat, b: Fitq2Mat) bool {
    return a.isFitq2() == b.isFitq2() and
        a.desc.k_cols == b.desc.k_cols and
        a.desc.rot_in == b.desc.rot_in and
        a.desc.sign_in_va == b.desc.sign_in_va;
}

pub fn selectDenseDispatchRoute(fm: Fitq2Mat, m_tokens: u32, cu_count: u32, has_m4_m8: bool, has_bm64_bn128: bool) DenseDispatchRoute {
    const fd = fm.desc;
    const g_r = (fd.r_total + 63) / 64;
    if (m_tokens <= 8) {
        if (has_m4_m8 and m_tokens <= 4) return .gemv_m4;
        if (has_m4_m8 and m_tokens <= 8) return .gemv_m8;
        if (g_r * m_tokens * 2 < cu_count and fd.k_cols >= 512) return .gemv_sk4;
        return .gemv;
    }
    if (m_tokens <= 16 and fd.r_total >= 128 and (fd.r_total & 127) == 0) return .gemm_bm16;
    if (m_tokens > 32) {
        if (has_bm64_bn128 and fitq2SupportsBm64Bn128(fd.code) and fd.r_total >= 128 and (fd.r_total & 127) == 0) {
            return .gemm_bm64_bn128;
        }
        return .gemm_bm64;
    }
    return .gemm_bm32;
}

pub fn dispatchQuantA8(
    device: hal.DeviceHAL,
    q: hal.QueueHandle,
    k: *const Fitq2Kernels,
    x_va: u64,
    sign_in_va: u64,
    out_i8_va: u64,
    out_sc_va: u64,
    out_sum_va: u64,
    n_rows: u32,
    k_cols: u32,
    rot_in: u32,
    x_stride: u32,
    opts: hal.DispatchOpts,
) !void {
    const args = abi.Hix2FitqQuantA8Blk128Args{
        .x_va = x_va,
        .sign_in_va = sign_in_va,
        .out_i8_va = out_i8_va,
        .out_sc_va = out_sc_va,
        .out_sum_va = out_sum_va,
        .n_rows = n_rows,
        .k_cols = k_cols,
        .rot_in = rot_in,
        .x_stride = x_stride,
        .blk_size = abi.HIX2_FITQ_A8_BLOCK_SIZE,
        ._pad = 0,
    };
    const is_metal = (device.gfxTarget(q.dev_idx) == hal.METAL_GFX_TARGET);
    const lds: u32 = if (is_metal) 0 else fitq_loader_common.quantDynLdsBytes(rot_in);
    try device.submitKernelEx(q, k.quant_a8_blk128, .{ n_rows, 1, 1 }, .{ 256, 1, 1 }, lds, std.mem.asBytes(&args), null, opts);
}

pub fn selectDenseGemvKernel(k: *const Fitq2Kernels, code_id: u32, m_tokens: u32) hal.KernelDesc {
    const ck = k.forCode(code_id);
    if (ck.has_m4_m8 and m_tokens <= 4) return ck.gemv_a8_m4;
    if (ck.has_m4_m8 and m_tokens <= 8) return ck.gemv_a8_m8;
    return ck.gemv_a8;
}

pub fn dispatchUnrotOut(
    device: hal.DeviceHAL,
    q: hal.QueueHandle,
    k: *const Fitq2Kernels,
    y_va: u64,
    out_signs_va: u64,
    descs_va: u64,
    eids_va: u64,
    n_rows: u32,
    n_cols: u32,
    rot_out: u32,
    out_stride: u32,
    expert_mod: u32,
    is_f32: bool,
    opts: hal.DispatchOpts,
) !void {
    const args = abi.Hix2FitqUnrotOutArgs{
        .y_va = y_va,
        .out_signs_va = out_signs_va,
        .descs_va = descs_va,
        .eids_va = eids_va,
        .n_rows = n_rows,
        .n_cols = n_cols,
        .rot_out = rot_out,
        .out_stride = if (out_stride != 0) out_stride else n_cols,
        .expert_mod = expert_mod,
        .is_f32 = @intFromBool(is_f32),
    };
    try device.submitKernelEx(q, k.unrot_out, .{ (n_cols + 511) / 512, n_rows, 1 }, .{ 128, 1, 1 }, 0, std.mem.asBytes(&args), null, opts);
}

pub fn dispatchDenseMatPreQuanted(
    device: hal.DeviceHAL,
    q: hal.QueueHandle,
    k: *const Fitq2Kernels,
    fm: Fitq2Mat,
    x_i8_va: u64,
    x_sc_va: u64,
    x_sum_va: u64,
    out_va: u64,
    m_tokens: u32,
    out_f32: bool,
    out_stride_override: u32,
    use_slc: bool,
    skip_unrot: bool,
    cu_count: u32,
    opts: hal.DispatchOpts,
) !void {
    if (!k.loaded) return error.MissingKernelModule;
    if (!fm.isFitq2()) return error.UnsupportedFitqVersion;
    if (fm.desc_va == 0) return error.MissingFitqDescVa;
    const fd = fm.desc;
    const g_r = (fd.r_total + 63) / 64;
    const out_stride: u32 = if (out_stride_override != 0) out_stride_override else fd.r_total;
    const fk = k.forCode(fd.code);
    const bn_fk = k.forCodeBm64Bn128(fd.code);
    const route = selectDenseDispatchRoute(fm, m_tokens, cu_count, fk.has_m4_m8, bn_fk.has_bm64_bn128);
    var fused_unrot = false;

    switch (route) {
        .gemv_sk4, .gemv, .gemv_m4, .gemv_m8 => {
            const use_v2_multi = (route == .gemv_m4 or route == .gemv_m8);
            const use_sk4 = (route == .gemv_sk4);
            const dv = abi.Hix2FitqGemvA8Args{
                .x_i8_va = x_i8_va,
                .x_sc_va = x_sc_va,
                .x_sum_va = x_sum_va,
                .desc_va = fm.desc_va,
                .router_ids_va = 0,
                .out_va = out_va,
                .m_tokens = m_tokens,
                .out_stride = out_stride,
                .expert_mod = 1,
                .x_src_div = 1,
                .out_f32 = @intFromBool(out_f32),
                .use_slc = @intFromBool(use_slc),
            };
            const dv_kern = switch (route) {
                .gemv_m4 => fk.gemv_a8_m4,
                .gemv_m8 => fk.gemv_a8_m8,
                .gemv_sk4 => fk.gemv_a8_cta_sk4,
                .gemv => fk.gemv_a8,
                else => unreachable,
            };
            const dv_gy: u32 = if (use_v2_multi) 1 else m_tokens;
            const nt: u32 = if (use_sk4) 256 else 64;
            try device.submitKernelEx(q, dv_kern, .{ g_r, dv_gy, 1 }, .{ nt, 1, 1 }, 0, std.mem.asBytes(&dv), null, opts);
        },
        .gemm_bm16, .gemm_bm32, .gemm_bm64, .gemm_bm64_bn128 => {
            fused_unrot = !skip_unrot and route == .gemm_bm64_bn128 and fd.rot_out == 128 and (fd.r_total & 127) == 0 and (out_stride & 3) == 0;
            const mm = abi.Hix2FitqGemmA8Args{
                .x_i8_va = x_i8_va,
                .x_sc_va = x_sc_va,
                .x_sum_va = x_sum_va,
                .sorted_ids_va = 0,
                .cta_info_va = 0,
                .num_ctas_va = 0,
                .descs_va = fm.desc_va,
                .out_va = out_va,
                .pairs = m_tokens,
                .x_src_div = 1,
                .out_stride = out_stride,
                .expert_mod = 1,
                .out_f32 = @intFromBool(out_f32),
                .split_k = if (fused_unrot) abi.HIX2_FITQ_GEMM_SPLITK_FLAG_UNROT else 0,
            };
            switch (route) {
                .gemm_bm16 => try device.submitKernelEx(q, fk.gemm_a8_bm16, .{ 1, (fd.r_total + 127) / 128, 1 }, .{ 128, 1, 1 }, 0, std.mem.asBytes(&mm), null, opts),
                .gemm_bm64_bn128 => try device.submitKernelEx(q, bn_fk.gemm_a8_bm64_bn128, .{ (m_tokens + 63) / 64, (fd.r_total + 127) / 128, 1 }, .{ 256, 1, 1 }, 0, std.mem.asBytes(&mm), null, opts),
                .gemm_bm64 => try device.submitKernelEx(q, fk.gemm_a8_bm64, .{ (m_tokens + 63) / 64, g_r, 1 }, .{ 256, 1, 1 }, 0, std.mem.asBytes(&mm), null, opts),
                .gemm_bm32 => try device.submitKernelEx(q, fk.gemm_a8, .{ (m_tokens + 31) / 32, g_r, 1 }, .{ 128, 1, 1 }, 0, std.mem.asBytes(&mm), null, opts),
                else => unreachable,
            }
        },
    }
    if (!skip_unrot and !fused_unrot and fd.rot_out > 1) {
        try dispatchUnrotOut(device, q, k, out_va, fd.out_signs_va, fm.desc_va, 0, m_tokens, fd.r_total, fd.rot_out, out_stride, 1, out_f32, .{ .barrier = true, .flush_doorbell = false });
    }
}

pub fn dispatchDenseProj(
    device: hal.DeviceHAL,
    q: hal.QueueHandle,
    k: *const Fitq2Kernels,
    desc: abi.Hix2FitqDesc,
    desc_va: u64,
    x_i8_va: u64,
    x_sc_va: u64,
    x_sum_va: u64,
    out_va: u64,
    m_tokens: u32,
    out_f32: bool,
    use_slc: bool,
    opts: hal.DispatchOpts,
) !void {
    const kern = selectDenseGemvKernel(k, desc.code, m_tokens);
    const ck = k.forCode(desc.code);
    const use_multi = ck.has_m4_m8 and m_tokens <= 8;
    const args = abi.Hix2FitqGemvA8Args{
        .x_i8_va = x_i8_va,
        .x_sc_va = x_sc_va,
        .x_sum_va = x_sum_va,
        .desc_va = desc_va,
        .router_ids_va = 0,
        .out_va = out_va,
        .m_tokens = m_tokens,
        .out_stride = desc.r_total,
        .expert_mod = 1,
        .x_src_div = 1,
        .out_f32 = if (out_f32) 1 else 0,
        .use_slc = if (use_slc) 1 else 0,
    };
    const grid_x = (desc.r_total + 63) / 64;
    const grid_y: u32 = if (use_multi) 1 else m_tokens;
    try device.submitKernelEx(q, kern, .{ grid_x, grid_y, 1 }, .{ 64, 1, 1 }, 0, std.mem.asBytes(&args), null, opts);
}

pub fn dispatchSoftcapSwigluF16(
    device: hal.DeviceHAL,
    q: hal.QueueHandle,
    swiglu_k: hal.KernelDesc,
    gate_up_va: u64,
    out_va: u64,
    n_rows: u32,
    inter_size: u32,
    gate_cap: f32,
    up_cap: f32,
    opts: hal.DispatchOpts,
) !void {
    const Args = extern struct {
        gate_up: u64,
        out: u64,
        n_rows: u32,
        inter_size: u32,
        gate_cap: f32,
        up_cap: f32,
    };
    const args: Args = .{
        .gate_up = gate_up_va,
        .out = out_va,
        .n_rows = n_rows,
        .inter_size = inter_size,
        .gate_cap = gate_cap,
        .up_cap = up_cap,
    };
    const total: u32 = n_rows * inter_size;
    const grid_x: u32 = (total + 255) / 256;
    try device.submitKernelEx(q, swiglu_k, .{ grid_x, 1, 1 }, .{ 256, 1, 1 }, 0, std.mem.asBytes(&args), null, opts);
}

pub fn dispatchBuildMoeUniqueGroups(
    device: hal.DeviceHAL,
    q: hal.QueueHandle,
    build_k: hal.KernelDesc,
    router_ids_va: u64,
    groups_va: u64,
    num_uniq_va: u64,
    m_batch: u32,
    top_k: u32,
    expert_mod: u32,
    max_groups: u32,
    opts: hal.DispatchOpts,
) !void {
    const Args = extern struct {
        router_ids: u64,
        groups_out: u64,
        num_uniq_out: u64,
        m_batch: u32,
        top_k: u32,
        expert_mod: u32,
        max_groups: u32,
    };
    const args: Args = .{
        .router_ids = router_ids_va,
        .groups_out = groups_va,
        .num_uniq_out = num_uniq_va,
        .m_batch = m_batch,
        .top_k = top_k,
        .expert_mod = expert_mod,
        .max_groups = max_groups,
    };
    try device.submitKernelEx(q, build_k, .{ 1, 1, 1 }, .{ 256, 1, 1 }, 0, std.mem.asBytes(&args), null, opts);
}

pub fn selectExpertGroupedKernel(k: *const Fitq2Kernels, code_id: u32, use_sk4: bool, m_tokens: u32) hal.KernelDesc {
    return k.forCode(code_id).selectGroupedKernel(true, use_sk4, m_tokens);
}

pub fn dispatchExpertGrouped(
    device: hal.DeviceHAL,
    q: hal.QueueHandle,
    k: *const Fitq2Kernels,
    code_id: u32,
    x_i8_va: u64,
    x_sc_va: u64,
    x_sum_va: u64,
    desc_va: u64,
    groups_va: u64,
    num_uniq_va: u64,
    out_va: u64,
    out_stride: u32,
    n_rows: u32,
    max_groups: u32,
    m_tokens: u32,
    x_is_pid: bool,
    out_f32: bool,
    use_slc: bool,
    use_sk4: bool,
    opts: hal.DispatchOpts,
) !void {
    const kern = selectExpertGroupedKernel(k, code_id, use_sk4, m_tokens);
    const args = abi.Hix2FitqGemvA8GroupedArgs{
        .x_i8_va = x_i8_va,
        .x_sc_va = x_sc_va,
        .x_sum_va = x_sum_va,
        .desc_va = desc_va,
        .groups_va = groups_va,
        .num_uniq_va = num_uniq_va,
        .out_va = out_va,
        .out_stride = out_stride,
        .out_f32 = @intFromBool(out_f32),
        .use_slc = @intFromBool(use_slc),
        .x_is_pid = @intFromBool(x_is_pid),
    };
    const grid_x = (n_rows + 63) / 64;
    const nt: u32 = if (use_sk4) 256 else 64;
    try device.submitKernelEx(q, kern, .{ grid_x, max_groups, 1 }, .{ nt, 1, 1 }, 0, std.mem.asBytes(&args), null, opts);
}

pub const MoeDispatchScratch = struct {
    x_i8_va: u64,
    x_sc_va: u64,
    x_sum_va: u64,
    gu_va: u64,
    swiglu_va: u64,
    exp_out_va: u64,
    sorted_ids_va: u64 = 0,
    cta_info_va: u64 = 0,
    num_ctas_va: u64 = 0,
    groups_va: u64 = 0,
    num_uniq_va: u64 = 0,
    max_groups: u32 = 0,
};

/// Prefill MoE dispatch reusing `fitq2_quant.hsaco` (`quant_a8_blk128`, `gemm_a8[_bm16]`,
/// `unrot_out`) + Inkling-2's `hix2_softcapped_swiglu_f16` (exact `gate_cap=4.0, up_cap=25.0`).
/// Supports both fused `w13`+`w2` and split `w1`+`w3`+`w2` layouts.
pub fn dispatchMoePrefill(
    device: hal.DeviceHAL,
    q: hal.QueueHandle,
    fk: *const Fitq2Kernels,
    swiglu_k: hal.KernelDesc,
    sort_k: hal.KernelDesc,
    lay_meta: LayerExpertMeta,
    w1_or_w13_va: u64,
    w3_va: u64,
    w2_va: u64,
    ln2_va: u64,
    rids_va: u64,
    sc: MoeDispatchScratch,
    m_tokens: u32,
    top_k: u32,
    h_dim: u32,
    inter_local: u32,
    expert_mod: u32,
    use_bm16: bool,
    opts_first: hal.DispatchOpts,
) !void {
    if (!fk.loaded) return error.MissingKernelModule;
    if (lay_meta.w1_or_w13.mixed_codes or lay_meta.w2.mixed_codes) return error.UnsupportedMixedExpertCodes;
    if (!lay_meta.w1_or_w13.same_act_quant or !lay_meta.w2.same_act_quant) return error.UnsupportedMixedExpertActTransform;
    const has_split_w3 = (lay_meta.layout == .split_w1_w3_w2 and w3_va != 0);
    if (has_split_w3) {
        if (lay_meta.w3) |m3| {
            if (m3.mixed_codes) return error.UnsupportedMixedExpertCodes;
            if (!m3.same_act_quant) return error.UnsupportedMixedExpertActTransform;
        }
    }
    const q_pipe = hal.DispatchOpts{ .barrier = true, .flush_doorbell = false };
    const q_par = hal.DispatchOpts{ .barrier = false, .flush_doorbell = false };
    const pairs: u32 = m_tokens * top_k;
    const tile_bm: u32 = if (use_bm16) 16 else 32;
    const max_ctas: u32 = (pairs + tile_bm - 1) / tile_bm + expert_mod;

    const sort_a = abi.Hix2MoeSortTilesArgs{
        .router_ids_va = rids_va,
        .sorted_ids_va = sc.sorted_ids_va,
        .cta_info_va = sc.cta_info_va,
        .num_ctas_va = sc.num_ctas_va,
        .m_tokens = m_tokens,
        .top_k = top_k,
        .expert_mod = expert_mod,
        .tile_bm = tile_bm,
    };
    try device.submitKernelEx(q, sort_k, .{ 1, 1, 1 }, .{ 256, 1, 1 }, 0, std.mem.asBytes(&sort_a), null, opts_first);

    // Quantize ln2 activations for w1/w13
    try dispatchQuantA8(device, q, fk, ln2_va, lay_meta.w1_or_w13.shared_sign_in_va, sc.x_i8_va, sc.x_sc_va, sc.x_sum_va, m_tokens, h_dim, lay_meta.w1_or_w13.shared_rot_in, 0, q_par);

    const k1 = fk.forCode(lay_meta.w1_or_w13.uniform_code);
    const kern1 = if (use_bm16) k1.gemm_a8_bm16 else k1.gemm_a8;
    const r1_out: u32 = if (lay_meta.layout == .fused_w13_w2) 2 * inter_local else inter_local;
    const gy1: u32 = if (use_bm16) (r1_out + 127) / 128 else (r1_out + 63) / 64;
    const mm1 = abi.Hix2FitqGemmA8Args{
        .x_i8_va = sc.x_i8_va,
        .x_sc_va = sc.x_sc_va,
        .x_sum_va = sc.x_sum_va,
        .sorted_ids_va = sc.sorted_ids_va,
        .cta_info_va = sc.cta_info_va,
        .num_ctas_va = sc.num_ctas_va,
        .descs_va = w1_or_w13_va,
        .out_va = sc.gu_va,
        .pairs = pairs,
        .x_src_div = top_k,
        .out_stride = 2 * inter_local,
        .expert_mod = expert_mod,
        .out_f32 = 0,
        .split_k = 0,
    };
    try device.submitKernelEx(q, kern1, .{ max_ctas, gy1, 1 }, .{ 128, 1, 1 }, 0, std.mem.asBytes(&mm1), null, q_pipe);

    if (has_split_w3) {
        const m3 = lay_meta.w3 orelse lay_meta.w1_or_w13;
        const w3_requant = (m3.shared_rot_in != lay_meta.w1_or_w13.shared_rot_in or
            m3.shared_sign_in_va != lay_meta.w1_or_w13.shared_sign_in_va);
        if (w3_requant) {
            try dispatchQuantA8(device, q, fk, ln2_va, m3.shared_sign_in_va, sc.x_i8_va, sc.x_sc_va, sc.x_sum_va, m_tokens, h_dim, m3.shared_rot_in, 0, q_pipe);
        }
        const k3 = fk.forCode(m3.uniform_code);
        const kern3 = if (use_bm16) k3.gemm_a8_bm16 else k3.gemm_a8;
        const mm3 = abi.Hix2FitqGemmA8Args{
            .x_i8_va = sc.x_i8_va,
            .x_sc_va = sc.x_sc_va,
            .x_sum_va = sc.x_sum_va,
            .sorted_ids_va = sc.sorted_ids_va,
            .cta_info_va = sc.cta_info_va,
            .num_ctas_va = sc.num_ctas_va,
            .descs_va = w3_va,
            .out_va = sc.gu_va + @as(u64, inter_local) * @sizeOf(u16),
            .pairs = pairs,
            .x_src_div = top_k,
            .out_stride = 2 * inter_local,
            .expert_mod = expert_mod,
            .out_f32 = 0,
            .split_k = 0,
        };
        try device.submitKernelEx(q, kern3, .{ max_ctas, gy1, 1 }, .{ 128, 1, 1 }, 0, std.mem.asBytes(&mm3), null, if (w3_requant) q_pipe else q_par);
    }

    var unrot_barriered = false;
    if (lay_meta.w1_or_w13.max_rot_out > 1) {
        try dispatchUnrotOut(device, q, fk, sc.gu_va, 0, w1_or_w13_va, rids_va, pairs, r1_out, lay_meta.w1_or_w13.max_rot_out, 2 * inter_local, expert_mod, false, q_pipe);
        unrot_barriered = true;
    }
    if (has_split_w3) {
        const m3 = lay_meta.w3 orelse lay_meta.w1_or_w13;
        if (m3.max_rot_out > 1) {
            try dispatchUnrotOut(device, q, fk, sc.gu_va + @as(u64, inter_local) * @sizeOf(u16), 0, w3_va, rids_va, pairs, inter_local, m3.max_rot_out, 2 * inter_local, expert_mod, false, if (unrot_barriered) q_par else q_pipe);
        }
    }

    // Softcapped SwiGLU (exact gate_cap=4.0, up_cap=25.0)
    try dispatchSoftcapSwigluF16(device, q, swiglu_k, sc.gu_va, sc.swiglu_va, pairs, inter_local, cfg.mlp_gate_softcap, cfg.mlp_up_softcap, q_pipe);

    // Quantize intermediate activations for w2
    try dispatchQuantA8(device, q, fk, sc.swiglu_va, lay_meta.w2.shared_sign_in_va, sc.x_i8_va, sc.x_sc_va, sc.x_sum_va, pairs, inter_local, lay_meta.w2.shared_rot_in, 0, q_pipe);

    const k2 = fk.forCode(lay_meta.w2.uniform_code);
    const kern2 = if (use_bm16) k2.gemm_a8_bm16 else k2.gemm_a8;
    const gy2: u32 = if (use_bm16) (h_dim + 127) / 128 else (h_dim + 63) / 64;
    const mm2 = abi.Hix2FitqGemmA8Args{
        .x_i8_va = sc.x_i8_va,
        .x_sc_va = sc.x_sc_va,
        .x_sum_va = sc.x_sum_va,
        .sorted_ids_va = sc.sorted_ids_va,
        .cta_info_va = sc.cta_info_va,
        .num_ctas_va = sc.num_ctas_va,
        .descs_va = w2_va,
        .out_va = sc.exp_out_va,
        .pairs = pairs,
        .x_src_div = 1,
        .out_stride = h_dim,
        .expert_mod = expert_mod,
        .out_f32 = 0,
        .split_k = 0,
    };
    try device.submitKernelEx(q, kern2, .{ max_ctas, gy2, 1 }, .{ 128, 1, 1 }, 0, std.mem.asBytes(&mm2), null, q_pipe);

    if (lay_meta.w2.max_rot_out > 1) {
        try dispatchUnrotOut(device, q, fk, sc.exp_out_va, 0, w2_va, rids_va, pairs, h_dim, lay_meta.w2.max_rot_out, h_dim, expert_mod, false, q_pipe);
    }
}

/// Batched/single-token decode MoE dispatch reusing `fitq2_quant.hsaco` grouped GEMV
/// (`gemv_a8_grouped[_m4]`) + `hix2_build_moe_unique_groups` + `hix2_softcapped_swiglu_f16`.
pub fn dispatchMoeGrouped(
    device: hal.DeviceHAL,
    q: hal.QueueHandle,
    fk: *const Fitq2Kernels,
    build_groups_k: hal.KernelDesc,
    swiglu_k: hal.KernelDesc,
    lay_meta: LayerExpertMeta,
    w1_or_w13_va: u64,
    w3_va: u64,
    w2_va: u64,
    ln2_va: u64,
    rids_va: u64,
    sc: MoeDispatchScratch,
    sub_b: u32,
    top_k: u32,
    h_dim: u32,
    inter_local: u32,
    expert_mod: u32,
    use_slc: bool,
) !void {
    if (!fk.loaded) return error.MissingKernelModule;
    if (lay_meta.w1_or_w13.mixed_codes or lay_meta.w2.mixed_codes) return error.UnsupportedMixedExpertCodes;
    if (!lay_meta.w1_or_w13.same_act_quant or !lay_meta.w2.same_act_quant) return error.UnsupportedMixedExpertActTransform;
    const has_split_w3 = (lay_meta.layout == .split_w1_w3_w2 and w3_va != 0);
    if (has_split_w3) {
        if (lay_meta.w3) |m3| {
            if (m3.mixed_codes) return error.UnsupportedMixedExpertCodes;
            if (!m3.same_act_quant) return error.UnsupportedMixedExpertActTransform;
        }
    }
    const q_pipe = hal.DispatchOpts{ .barrier = true, .flush_doorbell = false };
    const q_par = hal.DispatchOpts{ .barrier = false, .flush_doorbell = false };
    const pairs: u32 = sub_b * top_k;
    if (pairs == 0 or pairs > 256) return error.InvalidBatchSize;
    const max_g: u32 = if (sc.max_groups != 0) sc.max_groups else pairs;
    const use_sk4_1 = (h_dim >= 512);
    const use_sk4_2 = (inter_local >= 1024);

    try dispatchBuildMoeUniqueGroups(device, q, build_groups_k, rids_va, sc.groups_va, sc.num_uniq_va, sub_b, top_k, expert_mod, max_g, q_pipe);
    try dispatchQuantA8(device, q, fk, ln2_va, lay_meta.w1_or_w13.shared_sign_in_va, sc.x_i8_va, sc.x_sc_va, sc.x_sum_va, sub_b, h_dim, lay_meta.w1_or_w13.shared_rot_in, 0, q_par);

    const r1_out: u32 = if (lay_meta.layout == .fused_w13_w2) 2 * inter_local else inter_local;
    try dispatchExpertGrouped(device, q, fk, lay_meta.w1_or_w13.uniform_code, sc.x_i8_va, sc.x_sc_va, sc.x_sum_va, w1_or_w13_va, sc.groups_va, sc.num_uniq_va, sc.gu_va, 2 * inter_local, r1_out, max_g, sub_b, false, false, use_slc, use_sk4_1, q_pipe);

    if (has_split_w3) {
        const m3 = lay_meta.w3 orelse lay_meta.w1_or_w13;
        const w3_requant = (m3.shared_rot_in != lay_meta.w1_or_w13.shared_rot_in or
            m3.shared_sign_in_va != lay_meta.w1_or_w13.shared_sign_in_va);
        if (w3_requant) {
            try dispatchQuantA8(device, q, fk, ln2_va, m3.shared_sign_in_va, sc.x_i8_va, sc.x_sc_va, sc.x_sum_va, sub_b, h_dim, m3.shared_rot_in, 0, q_pipe);
        }
        try dispatchExpertGrouped(device, q, fk, m3.uniform_code, sc.x_i8_va, sc.x_sc_va, sc.x_sum_va, w3_va, sc.groups_va, sc.num_uniq_va, sc.gu_va + @as(u64, inter_local) * @sizeOf(u16), 2 * inter_local, inter_local, max_g, sub_b, false, false, use_slc, use_sk4_1, if (w3_requant) q_pipe else q_par);
    }

    var unrot_barriered = false;
    if (lay_meta.w1_or_w13.max_rot_out > 1) {
        try dispatchUnrotOut(device, q, fk, sc.gu_va, 0, w1_or_w13_va, rids_va, pairs, r1_out, lay_meta.w1_or_w13.max_rot_out, 2 * inter_local, expert_mod, false, q_pipe);
        unrot_barriered = true;
    }
    if (has_split_w3) {
        const m3 = lay_meta.w3 orelse lay_meta.w1_or_w13;
        if (m3.max_rot_out > 1) {
            try dispatchUnrotOut(device, q, fk, sc.gu_va + @as(u64, inter_local) * @sizeOf(u16), 0, w3_va, rids_va, pairs, inter_local, m3.max_rot_out, 2 * inter_local, expert_mod, false, if (unrot_barriered) q_par else q_pipe);
        }
    }

    try dispatchSoftcapSwigluF16(device, q, swiglu_k, sc.gu_va, sc.swiglu_va, pairs, inter_local, cfg.mlp_gate_softcap, cfg.mlp_up_softcap, q_pipe);
    try dispatchQuantA8(device, q, fk, sc.swiglu_va, lay_meta.w2.shared_sign_in_va, sc.x_i8_va, sc.x_sc_va, sc.x_sum_va, pairs, inter_local, lay_meta.w2.shared_rot_in, 0, q_pipe);
    try dispatchExpertGrouped(device, q, fk, lay_meta.w2.uniform_code, sc.x_i8_va, sc.x_sc_va, sc.x_sum_va, w2_va, sc.groups_va, sc.num_uniq_va, sc.exp_out_va, h_dim, h_dim, max_g, sub_b, true, false, use_slc, use_sk4_2, q_pipe);

    if (lay_meta.w2.max_rot_out > 1) {
        try dispatchUnrotOut(device, q, fk, sc.exp_out_va, 0, w2_va, rids_va, pairs, h_dim, lay_meta.w2.max_rot_out, h_dim, expert_mod, false, q_pipe);
    }
}

/// CPU reference oracle matching `hix2_build_moe_unique_groups`.
pub fn cpuBuildMoeUniqueGroups(
    router_ids: []const u32,
    m_batch: u32,
    top_k: u32,
    expert_mod: u32,
    groups_out: []abi.Hix2MoeUniqueGroup,
) u32 {
    const pairs: usize = @as(usize, m_batch) * top_k;
    if (pairs == 0 or pairs > 256 or top_k == 0 or expert_mod == 0 or expert_mod > 256) return 0;
    var n_uniq: u32 = 0;
    for (0..expert_mod) |e| {
        var cur: abi.Hix2MoeUniqueGroup = std.mem.zeroes(abi.Hix2MoeUniqueGroup);
        cur.eid = @intCast(e);
        var cnt: u32 = 0;
        for (0..pairs) |p| {
            if (router_ids[p] == abi.HIX2_MOE_SKIP_EID) continue;
            if ((router_ids[p] % expert_mod) != e) continue;
            cur.xrow[cnt] = @intCast(p / top_k);
            cur.out_pid[cnt] = @intCast(p);
            cnt += 1;
            if (cnt == 8) {
                cur.count = 8;
                if (n_uniq < groups_out.len) groups_out[n_uniq] = cur;
                n_uniq += 1;
                cur = std.mem.zeroes(abi.Hix2MoeUniqueGroup);
                cur.eid = @intCast(e);
                cnt = 0;
            }
        }
        if (cnt > 0) {
            cur.count = cnt;
            if (n_uniq < groups_out.len) groups_out[n_uniq] = cur;
            n_uniq += 1;
        }
    }
    return @min(n_uniq, @as(u32, @intCast(groups_out.len)));
}

/// CPU reference oracle matching `hix2_softcapped_swiglu_f16`.
pub fn cpuSoftcapSwigluF16(gate_up: []const u16, out: []u16, n_rows: usize, inter_size: usize, gate_cap: f32, up_cap: f32) void {
    for (0..n_rows) |r| {
        for (0..inter_size) |c| {
            const g: f32 = @floatCast(@as(f16, @bitCast(gate_up[r * 2 * inter_size + c])));
            const u: f32 = @floatCast(@as(f16, @bitCast(gate_up[r * 2 * inter_size + inter_size + c])));
            const y: f32 = (std.math.tanh(g / gate_cap) * gate_cap) * (1.0 / (1.0 + @exp(-g))) * (std.math.tanh(u / up_cap) * up_cap);
            out[r * inter_size + c] = @bitCast(@as(f16, @floatCast(y)));
        }
    }
}

pub fn dispatchMoeUnrotReduce(
    device: hal.DeviceHAL,
    q: hal.QueueHandle,
    k: *const Fitq2Kernels,
    y_pairs_va: u64,
    descs_va: u64,
    sorted_ids_va: u64,
    eids_va: u64,
    weights_va: u64,
    out_va: u64,
    n_tokens: u32,
    top_k: u32,
    n_cols: u32,
    expert_mod: u32,
    y_f32: bool,
    out_f32: bool,
    accum: bool,
    opts: hal.DispatchOpts,
) !void {
    const args = abi.Hix2FitqMoeUnrotReduceArgs{
        .y_pairs_va = y_pairs_va,
        .descs_va = descs_va,
        .sorted_ids_va = sorted_ids_va,
        .eids_va = eids_va,
        .weights_va = weights_va,
        .out_va = out_va,
        .n_tokens = n_tokens,
        .top_k = top_k,
        .n_cols = n_cols,
        .y_stride = n_cols,
        .out_stride = n_cols,
        .expert_mod = expert_mod,
        .y_f32 = if (y_f32) 1 else 0,
        .out_f32 = if (out_f32) 1 else 0,
        .accum = if (accum) 1 else 0,
        ._pad = 0,
    };
    try device.submitKernelEx(q, k.moe_unrot_reduce, .{ n_tokens, 1, 1 }, .{ 128, 1, 1 }, 0, std.mem.asBytes(&args), null, opts);
}

// ---------------------------------------------------------------------------
// DSpark MTP & Vision Tower Preservation + Loading
// ---------------------------------------------------------------------------

pub fn collectRecordsByRole(allocator: std.mem.Allocator, head: *const fitq2.Head, target: RecordRole) ![][]const u8 {
    var list = std.ArrayList([]const u8).empty;
    errdefer list.deinit(allocator);
    for (head.records) |*rec| {
        if (classifyRecord(rec.name, rec.role) == target) {
            try list.append(allocator, rec.name);
        }
    }
    return try list.toOwnedSlice(allocator);
}

pub fn findVisionTensor(idx: fitq2.Index, short_name: []const u8, hf_name: ?[]const u8) ![]const u8 {
    return try fitq_loader_common.findFirstRecordName(idx, &.{ short_name, hf_name });
}

/// Uploads the Inkling-2 ViT vision tower from a FITQ 2.0 container, accepting
/// both `vis.*` and `model.visual.*` naming and preserving every vision weight.
pub fn loadVisionFromFitq2(
    allocator: std.mem.Allocator,
    device: hal.DeviceHAL,
    mem_kind: hal.MemKind,
    src: *const Fitq2Source,
    max_cells: u32,
    max_images: u32,
) !vision.VisionModel {
    const vcfg = vision.VisionConfig{
        .dim = 1024,
        .mlp_dim = 4096,
        .proj_dim = 4096,
        .out_dim = 2304,
        .num_layers = 23,
        .pos_grid = 32,
        .eps = 1.0e-5,
        .pixel_norm = abi.HIX2_VIT_PIXEL_EXACT,
    };
    const d: usize = vcfg.dim;
    const m: usize = vcfg.mlp_dim;
    const pr: usize = vcfg.proj_dim;
    const od: usize = vcfg.out_dim;
    const max_patches: usize = 4 * @as(usize, max_cells);
    const max_tok: usize = max_patches + max_images;

    var w_bytes: usize = 128 * 1024 + d * abi.HIX2_VIT_PATCH_K_PAD * @sizeOf(u16);
    for (src.head.records) |*rec| {
        if (classifyRecord(rec.name, rec.role) == .vision) {
            w_bytes += std.mem.alignForward(usize, @intCast(estimateRecordVramBytes(rec)), 128) + 256;
        }
    }
    const act_bytes: usize =
        @as(usize, max_cells) * abi.HIX2_VIT_CELL * abi.HIX2_VIT_CELL * 3 * 2 +
        max_patches * abi.HIX2_VIT_PATCH_K_PAD * 2 +
        max_patches * d * 4 +
        max_tok * d * 4 +
        max_tok * 32 * 2 * 4 +
        max_tok * d * 2 +
        max_tok * @max(m, 3 * d) * 2 +
        max_patches * d * 2 +
        @as(usize, max_cells) * pr * 2 +
        @as(usize, max_cells) * od * 2 +
        16 * 1024 * 1024;

    var arena = try arena_mod.VramArena.init(device, 0, w_bytes + act_bytes, mem_kind);
    errdefer arena.deinit(device);

    const upF16 = struct {
        fn go(al: std.mem.Allocator, dev: hal.DeviceHAL, ar: *arena_mod.VramArena, s: *const Fitq2Source, sn: []const u8, hn: ?[]const u8) !u64 {
            const nm = try findVisionTensor(s.head.index(), sn, hn);
            const rec = try s.head.index().lookup(nm, null);
            var n: usize = 1;
            for (rec.shapeSlice()) |dim| n *= dim;
            return (try uploadFitq2F16Tensor(al, dev, ar, s, nm, n)).va;
        }
    }.go;
    const upF32 = struct {
        fn go(al: std.mem.Allocator, dev: hal.DeviceHAL, ar: *arena_mod.VramArena, s: *const Fitq2Source, sn: []const u8, hn: ?[]const u8) !u64 {
            const nm = try findVisionTensor(s.head.index(), sn, hn);
            const rec = try s.head.index().lookup(nm, null);
            var n: usize = 1;
            for (rec.shapeSlice()) |dim| n *= dim;
            return (try uploadFitq2F32Tensor(al, dev, ar, s, nm, n)).va;
        }
    }.go;

    var inv_freq_host: [16]f32 = undefined;
    for (0..16) |q| inv_freq_host[q] = @floatCast(std.math.pow(f64, 10000.0, -@as(f64, @floatFromInt(q)) / 16.0));

    const patch_w_va = blk_pw: {
        const pw_nm = try findVisionTensor(src.head.index(), "vis.patch_w", "model.visual.backbone.embeddings.patch_embedding.weight");
        const pw_rec = try src.head.index().lookup(pw_nm, null);
        var n_pw: usize = 1;
        for (pw_rec.shapeSlice()) |dim| n_pw *= dim;
        if (std.mem.eql(u8, pw_nm, "model.visual.backbone.embeddings.patch_embedding.weight") and n_pw == d * abi.HIX2_VIT_PATCH_K) {
            const raw_f32 = try src.decodeToF32Alloc(allocator, pw_nm);
            defer allocator.free(raw_f32);
            const pw_pad = try allocator.alloc(u16, d * abi.HIX2_VIT_PATCH_K_PAD);
            defer allocator.free(pw_pad);
            @memset(pw_pad, 0);
            for (0..d) |ri| {
                for (0..abi.HIX2_VIT_PATCH_K) |ki| {
                    pw_pad[ri * abi.HIX2_VIT_PATCH_K_PAD + ki] = @bitCast(@as(f16, @floatCast(raw_f32[ri * abi.HIX2_VIT_PATCH_K + ki])));
                }
            }
            break :blk_pw (try arena.allocUpload(device, std.mem.sliceAsBytes(pw_pad), 64)).va;
        }
        break :blk_pw (try uploadFitq2F16Tensor(allocator, device, &arena, src, pw_nm, n_pw)).va;
    };
    const pos_emb_va = try upF32(allocator, device, &arena, src, "vis.pos_emb", "model.visual.backbone.embeddings.position_embedding.weight");
    const cls_va = blk_cls: {
        const cls_nm = try findVisionTensor(src.head.index(), "vis.cls", "model.visual.backbone.embeddings.class_embedding");
        const cls_rec = try src.head.index().lookup(cls_nm, null);
        var n_cls: usize = 1;
        for (cls_rec.shapeSlice()) |dim| n_cls *= dim;
        if (std.mem.eql(u8, cls_nm, "model.visual.backbone.embeddings.class_embedding")) {
            if (src.head.index().lookup("model.visual.backbone.embeddings.cls_position_embedding", null)) |cp_rec| {
                var n_cp: usize = 1;
                for (cp_rec.shapeSlice()) |dim| n_cp *= dim;
                if (n_cp != n_cls) return error.InvalidFitqShape;
                const ce = try src.decodeToF32Alloc(allocator, cls_nm);
                defer allocator.free(ce);
                const cp = try src.decodeToF32Alloc(allocator, "model.visual.backbone.embeddings.cls_position_embedding");
                defer allocator.free(cp);
                for (0..n_cls) |i| ce[i] += cp[i];
                break :blk_cls (try arena.allocUpload(device, std.mem.sliceAsBytes(ce), 64)).va;
            } else |_| {}
        }
        break :blk_cls (try uploadFitq2F32Tensor(allocator, device, &arena, src, cls_nm, n_cls)).va;
    };
    const ln_pre_w_va = try upF32(
        allocator,
        device,
        &arena,
        src,
        "vis.ln_pre_w",
        fitq_loader_common.findFirstRecordName(src.head.index(), &.{
            "model.visual.backbone.ln_pre.weight",
            "model.visual.backbone.layernorm_pre.weight",
        }) catch "model.visual.backbone.layernorm_pre.weight",
    );
    const ln_pre_b_va = try upF32(
        allocator,
        device,
        &arena,
        src,
        "vis.ln_pre_b",
        fitq_loader_common.findFirstRecordName(src.head.index(), &.{
            "model.visual.backbone.ln_pre.bias",
            "model.visual.backbone.layernorm_pre.bias",
        }) catch "model.visual.backbone.layernorm_pre.bias",
    );
    const proj_in_w_va = try upF16(allocator, device, &arena, src, "vis.proj_in_w", "model.visual.proj_in.weight");
    const proj_out_w_va = try upF16(allocator, device, &arena, src, "vis.proj_out_w", "model.visual.proj_out.weight");
    const inv_sl = try arena.allocUpload(device, std.mem.sliceAsBytes(&inv_freq_host), 128);

    const layers_dev = try allocator.alloc(vision.VitLayerDevice, vcfg.num_layers);
    errdefer allocator.free(layers_dev);
    var kb: [96]u8 = undefined;
    var hb: [128]u8 = undefined;
    for (0..vcfg.num_layers) |l| {
        layers_dev[l] = .{
            .ln1_w = try upF32(allocator, device, &arena, src, try std.fmt.bufPrint(&kb, "vis.L{d}.ln1_w", .{l}), try std.fmt.bufPrint(&hb, "model.visual.backbone.layers.{d}.ln_1.weight", .{l})),
            .ln1_b = try upF32(allocator, device, &arena, src, try std.fmt.bufPrint(&kb, "vis.L{d}.ln1_b", .{l}), try std.fmt.bufPrint(&hb, "model.visual.backbone.layers.{d}.ln_1.bias", .{l})),
            .qkv_w = try upF16(allocator, device, &arena, src, try std.fmt.bufPrint(&kb, "vis.L{d}.qkv_w", .{l}), try std.fmt.bufPrint(&hb, "model.visual.backbone.layers.{d}.self_attn.qkv.weight", .{l})),
            .qkv_b = try upF32(allocator, device, &arena, src, try std.fmt.bufPrint(&kb, "vis.L{d}.qkv_b", .{l}), try std.fmt.bufPrint(&hb, "model.visual.backbone.layers.{d}.self_attn.qkv.bias", .{l})),
            .o_w = try upF16(allocator, device, &arena, src, try std.fmt.bufPrint(&kb, "vis.L{d}.o_w", .{l}), try std.fmt.bufPrint(&hb, "model.visual.backbone.layers.{d}.self_attn.out_proj.weight", .{l})),
            .o_b = try upF32(allocator, device, &arena, src, try std.fmt.bufPrint(&kb, "vis.L{d}.o_b", .{l}), try std.fmt.bufPrint(&hb, "model.visual.backbone.layers.{d}.self_attn.out_proj.bias", .{l})),
            .ls1_gamma = try upF32(allocator, device, &arena, src, try std.fmt.bufPrint(&kb, "vis.L{d}.ls1_gamma", .{l}), try std.fmt.bufPrint(&hb, "model.visual.backbone.layers.{d}.ls_1.gamma", .{l})),
            .ln2_w = try upF32(allocator, device, &arena, src, try std.fmt.bufPrint(&kb, "vis.L{d}.ln2_w", .{l}), try std.fmt.bufPrint(&hb, "model.visual.backbone.layers.{d}.ln_2.weight", .{l})),
            .ln2_b = try upF32(allocator, device, &arena, src, try std.fmt.bufPrint(&kb, "vis.L{d}.ln2_b", .{l}), try std.fmt.bufPrint(&hb, "model.visual.backbone.layers.{d}.ln_2.bias", .{l})),
            .fc_w = try upF16(allocator, device, &arena, src, try std.fmt.bufPrint(&kb, "vis.L{d}.fc_w", .{l}), try std.fmt.bufPrint(&hb, "model.visual.backbone.layers.{d}.mlp.c_fc.weight", .{l})),
            .fc_b = try upF32(allocator, device, &arena, src, try std.fmt.bufPrint(&kb, "vis.L{d}.fc_b", .{l}), try std.fmt.bufPrint(&hb, "model.visual.backbone.layers.{d}.mlp.c_fc.bias", .{l})),
            .proj_w = try upF16(allocator, device, &arena, src, try std.fmt.bufPrint(&kb, "vis.L{d}.proj_w", .{l}), try std.fmt.bufPrint(&hb, "model.visual.backbone.layers.{d}.mlp.c_proj.weight", .{l})),
            .proj_b = try upF32(allocator, device, &arena, src, try std.fmt.bufPrint(&kb, "vis.L{d}.proj_b", .{l}), try std.fmt.bufPrint(&hb, "model.visual.backbone.layers.{d}.mlp.c_proj.bias", .{l})),
            .ls2_gamma = try upF32(allocator, device, &arena, src, try std.fmt.bufPrint(&kb, "vis.L{d}.ls2_gamma", .{l}), try std.fmt.bufPrint(&hb, "model.visual.backbone.layers.{d}.ls_2.gamma", .{l})),
        };
    }

    const cells_sl = try arena.alloc(@as(usize, max_cells) * abi.HIX2_VIT_CELL * abi.HIX2_VIT_CELL * 3 * 2, 128);
    const patches_sl = try arena.alloc(max_patches * abi.HIX2_VIT_PATCH_K_PAD * 2, 128);
    const emb_sl = try arena.alloc(max_patches * d * 4, 128);
    const h_sl = try arena.alloc(max_tok * d * 4, 128);
    const cs_sl = try arena.alloc(max_tok * 32 * 2 * 4, 128);
    const a_sl = try arena.alloc(max_tok * d * 2, 128);
    const qkv_sl = try arena.alloc(max_tok * @max(m, 3 * d) * 2, 128);
    const pooled_sl = try arena.alloc(max_patches * d * 2, 128);
    const z_sl = try arena.alloc(@as(usize, max_cells) * pr * 2, 128);
    const out_sl = try arena.alloc(@as(usize, max_cells) * od * 2, 128);
    const meta_sl = try arena.alloc(@as(usize, max_images) * 4 * 4, 128);
    const blk_sl = try arena.alloc((@as(usize, max_images) + 1) * 4, 128);

    return .{
        .allocator = allocator,
        .device = device,
        .cfg = vcfg,
        .arena = arena,
        .layers_host = &.{},
        .layers_dev = layers_dev,
        .patch_w_host = &.{},
        .pos_emb_host = &.{},
        .cls_host = &.{},
        .ln_pre_w_host = &.{},
        .ln_pre_b_host = &.{},
        .proj_in_w_host = &.{},
        .proj_out_w_host = &.{},
        .inv_freq_host = inv_freq_host,
        .patch_w_va = patch_w_va,
        .pos_emb_va = pos_emb_va,
        .cls_va = cls_va,
        .ln_pre_w_va = ln_pre_w_va,
        .ln_pre_b_va = ln_pre_b_va,
        .proj_in_w_va = proj_in_w_va,
        .proj_out_w_va = proj_out_w_va,
        .inv_freq_va = inv_sl.va,
        .max_cells = max_cells,
        .max_images = max_images,
        .max_tokens = @intCast(max_tok),
        .cells_va = cells_sl.va,
        .patches_va = patches_sl.va,
        .emb_va = emb_sl.va,
        .h_va = h_sl.va,
        .cs_va = cs_sl.va,
        .a_va = a_sl.va,
        .qkv_va = qkv_sl.va,
        .pooled_va = pooled_sl.va,
        .z_va = z_sl.va,
        .out_va = out_sl.va,
        .meta_va = meta_sl.va,
        .blk_va = blk_sl.va,
    };
}

/// Folds `lm_head[rows] @ hidden_out_{w,b}` for DSpark MTP whether `lm_head` is
/// exact (`BF16`/`F16`/`F32`), `int8row`, `plain8`, or packed `FITQ 2.0`.
pub fn foldLmHeadIntoDspark(
    allocator: std.mem.Allocator,
    src: *const Fitq2Source,
    lm_head_name: []const u8,
    how_name: []const u8,
    hob_name: []const u8,
    draft_vocab_ids: ?[]const u32,
    hidden_size: usize,
    markov_rank: usize,
) !struct { fold_w: []u16, fold_b: []f32 } {
    const lm_f32 = try src.decodeToF32Alloc(allocator, lm_head_name);
    defer allocator.free(lm_f32);
    const how_f32 = try src.decodeToF32Alloc(allocator, how_name);
    defer allocator.free(how_f32);
    const hob_f32 = try src.decodeToF32Alloc(allocator, hob_name);
    defer allocator.free(hob_f32);

    const vocab_rows = lm_f32.len / hidden_size;
    if (lm_f32.len != vocab_rows * hidden_size) return error.InvalidFitqShape;
    if (how_f32.len != hidden_size * markov_rank or hob_f32.len != hidden_size) return error.InvalidFitqShape;

    const active_vocab: usize = if (draft_vocab_ids) |ids| ids.len else vocab_rows;
    const fw = try allocator.alloc(u16, active_vocab * markov_rank);
    errdefer allocator.free(fw);
    const fb = try allocator.alloc(f32, active_vocab);
    errdefer allocator.free(fb);

    for (0..active_vocab) |row_idx| {
        const v_row: usize = if (draft_vocab_ids) |ids| ids[row_idx] else row_idx;
        if (v_row >= vocab_rows) return error.InvalidTokenId;
        const lm_r = lm_f32[v_row * hidden_size ..][0..hidden_size];
        var b_acc: f32 = 0.0;
        for (0..hidden_size) |h_i| b_acc = @mulAdd(f32, lm_r[h_i], hob_f32[h_i], b_acc);
        fb[row_idx] = b_acc;

        for (0..markov_rank) |r_i| {
            var w_acc: f32 = 0.0;
            for (0..hidden_size) |h_i| {
                w_acc = @mulAdd(f32, lm_r[h_i], how_f32[h_i * markov_rank + r_i], w_acc);
            }
            fw[row_idx * markov_rank + r_i] = @bitCast(@as(f16, @floatCast(w_acc)));
        }
    }
    return .{ .fold_w = fw, .fold_b = fb };
}

pub fn resolveDraftVocabIdsFromFitq2(
    allocator: std.mem.Allocator,
    src: *const Fitq2Source,
    vocab_size: u32,
) !?[]u32 {
    if (src.c_opt) |c| {
        if (c.index().find("mtp.draft_vocab_ids")) |rec| {
            if (rec.kind == .exact and rec.dtype == .U32) {
                const raw = rec.parts.data;
                const n = raw.len / 4;
                const out = try allocator.alloc(u32, n);
                for (0..n) |i| out[i] = std.mem.readInt(u32, raw[i * 4 ..][0..4], .little);
                return out;
            }
        }
        if (c.index().find("mtp.w1") != null) {
            const w1_f32 = try src.decodeToF32Alloc(allocator, "mtp.w1");
            defer allocator.free(w1_f32);
            const rec = try c.index().lookup("mtp.w1", null);
            const cols: usize = if (rec.rank >= 2) rec.shape[1] else 0;
            if (cols > 0) {
                const w1_f16 = try allocator.alloc(u16, w1_f32.len);
                defer allocator.free(w1_f16);
                for (w1_f32, 0..) |v, i| w1_f16[i] = @bitCast(@as(f16, @floatCast(v)));
                const pack = @import("pack.zig");
                return try pack.computeHotVocabIdsFromMarkovW1(allocator, w1_f16, cols, vocab_size, pack.DEFAULT_DRAFT_VOCAB_SIZE);
            }
        }
    }
    return null;
}

// ---------------------------------------------------------------------------
// Synthetic FITQ 2.0 Inkling-2 Unit & Parity Tests (CPU-only mock HAL)
// ---------------------------------------------------------------------------

const RecordedLaunch = struct {
    symbol_ptr: u64,
    grid: [3]u32,
    block: [3]u32,
    lds_bytes: u32,
    args_len: usize,
    args_buf: [256]u8 align(8) = @splat(0),
};

const MockHal = struct {
    allocator: std.mem.Allocator,
    allocs: std.ArrayList([]align(4096) u8) = .empty,
    launches: std.ArrayList(RecordedLaunch) = .empty,
    record_launches: bool = false,

    fn deinitAll(self: *MockHal) void {
        self.launches.deinit(self.allocator);
        for (self.allocs.items) |b| self.allocator.free(b);
        self.allocs.deinit(self.allocator);
    }

    fn initDevices(_: *anyopaque, _: []const u32) hal.Error!hal.TopologyInfo {
        unreachable;
    }
    fn deinitFn(_: *anyopaque) void {}
    fn allocMem(ctx: *anyopaque, dev: u32, size: usize, kind: hal.MemKind) hal.Error!hal.GpuBuf {
        const self: *MockHal = @ptrCast(@alignCast(ctx));
        const buf = self.allocator.alignedAlloc(u8, .fromByteUnits(4096), @max(size, 4096)) catch return error.OutOfMemory;
        @memset(buf, 0);
        self.allocs.append(self.allocator, buf) catch return error.OutOfMemory;
        return .{ .va = @intFromPtr(buf.ptr), .size = buf.len, .dev_idx = dev, .kind = kind, .handle = 1, .host_ptr = buf.ptr };
    }
    fn importDmabuf(_: *anyopaque, _: u32, _: i32, _: usize) hal.Error!hal.GpuBuf {
        unreachable;
    }
    fn freeMem(_: *anyopaque, _: hal.GpuBuf) void {}
    fn enablePeerAccess(_: *anyopaque, _: u32, _: u32, _: hal.GpuBuf) hal.Error!u64 {
        unreachable;
    }
    fn canAccessPeer(_: *anyopaque, _: u32, _: u32) bool {
        return false;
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
    fn submitKernelEx(ctx: *anyopaque, _: hal.QueueHandle, k: hal.KernelDesc, grid: [3]u32, block: [3]u32, lds: u32, args: []const u8, _: ?*hal.Signal, _: hal.DispatchOpts) hal.Error!void {
        const self: *MockHal = @ptrCast(@alignCast(ctx));
        if (!self.record_launches) unreachable;
        var rl: RecordedLaunch = .{
            .symbol_ptr = k.symbol_ptr,
            .grid = grid,
            .block = block,
            .lds_bytes = lds,
            .args_len = args.len,
        };
        const copy_n = @min(args.len, rl.args_buf.len);
        @memcpy(rl.args_buf[0..copy_n], args[0..copy_n]);
        self.launches.append(self.allocator, rl) catch return error.OutOfMemory;
    }
    fn flushQueue(_: *anyopaque, _: hal.QueueHandle) void {}
    fn submitBarrier(_: *anyopaque, _: hal.QueueHandle, _: []const hal.Signal, _: ?*hal.Signal) hal.Error!void {
        unreachable;
    }
    fn waitSignal(_: *anyopaque, _: hal.QueueHandle, _: *hal.Signal, _: u64) hal.Error!void {
        unreachable;
    }
    fn pollSignal(_: *anyopaque, _: *const hal.Signal) bool {
        return true;
    }
    fn submitCopyAsync(_: *anyopaque, _: hal.QueueHandle, _: u64, _: u64, _: usize, _: ?*hal.Signal) hal.Error!void {
        unreachable;
    }
    fn submitCopyBatchAsync(_: *anyopaque, _: hal.QueueHandle, _: u64, _: u64, _: u32, _: ?*hal.Signal) hal.Error!void {
        unreachable;
    }
    fn copyH2D(_: *anyopaque, dst: hal.GpuBuf, off: usize, src: []const u8) hal.Error!void {
        @memcpy(dst.host_ptr.?[off..][0..src.len], src);
    }
    fn copyD2H(_: *anyopaque, dst: []u8, src: hal.GpuBuf, off: usize) hal.Error!void {
        @memcpy(dst, src.host_ptr.?[off..][0..dst.len]);
    }
    fn allocSignal(_: *anyopaque, _: u32) hal.Error!hal.Signal {
        unreachable;
    }
    fn freeSignal(_: *anyopaque, _: u32, _: hal.Signal) void {}
    fn simdCount(_: *anyopaque, _: u32) u32 {
        return 0;
    }
    fn gfxTarget(_: *anyopaque, _: u32) u32 {
        return 0x1030;
    }
    fn gpuInfo(_: *anyopaque, _: u32) hal.GpuInfo {
        return std.mem.zeroes(hal.GpuInfo);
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
        .gpuInfo = gpuInfo,
        .initDevices = initDevices,
        .deinit = deinitFn,
        .allocMem = allocMem,
        .importDmabuf = importDmabuf,
        .freeMem = freeMem,
        .enablePeerAccess = enablePeerAccess,
        .canAccessPeer = canAccessPeer,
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
};

const TestBuilder = struct {
    const PartBuild = struct {
        st_name: []const u8,
        dtype_str: []const u8,
        shape: [3]usize,
        rank: u8,
        data: []const u8,
    };
    const RecBuild = struct {
        name: []const u8,
        rec_json: []u8,
        sha_hex: [64]u8,
    };

    al: std.mem.Allocator,
    parts: std.ArrayList(PartBuild) = .empty,
    recs: std.ArrayList(RecBuild) = .empty,
    owned: std.ArrayList([]u8) = .empty,

    fn deinit(self: *TestBuilder) void {
        for (self.owned.items) |s| self.al.free(s);
        self.owned.deinit(self.al);
        for (self.recs.items) |r| self.al.free(r.rec_json);
        self.recs.deinit(self.al);
        self.parts.deinit(self.al);
    }

    fn keep(self: *TestBuilder, s: []u8) ![]u8 {
        try self.owned.append(self.al, s);
        return s;
    }

    fn addRec(self: *TestBuilder, name: []const u8, rec_json: []u8, sha: [32]u8) !void {
        try self.recs.append(self.al, .{ .name = name, .rec_json = rec_json, .sha_hex = std.fmt.bytesToHex(sha, .lower) });
    }

    fn addSigns(self: *TestBuilder, name: []const u8, k: usize, block: usize, pattern: u32) !void {
        const nw = (k + 31) / 32;
        const buf = try self.keep(try self.al.alloc(u8, nw * 4));
        for (0..nw) |i| std.mem.writeInt(u32, buf[i * 4 ..][0..4], pattern, .little);
        const pk = try self.keep(try std.fmt.allocPrint(self.al, "{s}::bits", .{name}));
        try self.parts.append(self.al, .{ .st_name = pk, .dtype_str = "U32", .shape = .{ nw, 0, 0 }, .rank = 1, .data = buf });
        var h = std.crypto.hash.sha2.Sha256.init(.{});
        h.update(buf);
        const rj = try std.fmt.allocPrint(self.al, "{{\"block\":{d},\"kind\":\"signs\",\"layer\":-1,\"n\":{d},\"parts\":{{\"bits\":\"{s}\"}},\"role\":\"signs\",\"shape\":[{d}],\"shard\":0}}", .{ block, k, pk, k });
        try self.addRec(name, rj, h.finalResult());
    }

    fn addExactF32(self: *TestBuilder, name: []const u8, role: []const u8, layer: i32, vals: []const f32, shape: []const usize) !void {
        const buf = try self.keep(try self.al.dupe(u8, std.mem.sliceAsBytes(vals)));
        const pk = try self.keep(try std.fmt.allocPrint(self.al, "{s}::data", .{name}));
        var sh3: [3]usize = .{ 0, 0, 0 };
        for (shape, 0..) |d, i| sh3[i] = d;
        try self.parts.append(self.al, .{ .st_name = pk, .dtype_str = "F32", .shape = sh3, .rank = @intCast(shape.len), .data = buf });
        var h = std.crypto.hash.sha2.Sha256.init(.{});
        h.update(buf);
        var rj: std.Io.Writer.Allocating = .init(self.al);
        try rj.writer.print("{{\"dtype\":\"F32\",\"kind\":\"exact\",\"layer\":{d},\"parts\":{{\"data\":\"{s}\"}},\"role\":\"{s}\",\"shape\":[", .{ layer, pk, role });
        for (shape, 0..) |d, i| {
            if (i > 0) try rj.writer.writeByte(',');
            try rj.writer.print("{d}", .{d});
        }
        try rj.writer.writeAll("],\"shard\":0}");
        try self.addRec(name, try rj.toOwnedSlice(), h.finalResult());
    }

    fn addExactBf16Val(self: *TestBuilder, name: []const u8, role: []const u8, layer: i32, s0: usize, s1: usize, val: f32) !void {
        const rank: u8 = if (s1 > 0) 2 else 1;
        const elems = s0 * (if (rank >= 2) s1 else 1);
        const buf = try self.keep(try self.al.alloc(u8, elems * 2));
        const bf: u16 = @intCast(@as(u32, @bitCast(val)) >> 16);
        for (0..elems) |i| std.mem.writeInt(u16, buf[i * 2 ..][0..2], bf, .little);
        const pk = try self.keep(try std.fmt.allocPrint(self.al, "{s}::data", .{name}));
        try self.parts.append(self.al, .{ .st_name = pk, .dtype_str = "BF16", .shape = .{ s0, s1, 0 }, .rank = rank, .data = buf });
        var h = std.crypto.hash.sha2.Sha256.init(.{});
        h.update(buf);
        var rj: std.Io.Writer.Allocating = .init(self.al);
        try rj.writer.print("{{\"dtype\":\"BF16\",\"kind\":\"exact\",\"layer\":{d},\"parts\":{{\"data\":\"{s}\"}},\"role\":\"{s}\",\"shape\":", .{ layer, pk, role });
        if (rank == 1) try rj.writer.print("[{d}]", .{s0}) else try rj.writer.print("[{d},{d}]", .{ s0, s1 });
        try rj.writer.writeAll(",\"shard\":0}");
        try self.addRec(name, try rj.toOwnedSlice(), h.finalResult());
    }

    fn addExactU32(self: *TestBuilder, name: []const u8, role: []const u8, vals: []const u32) !void {
        const buf = try self.keep(try self.al.dupe(u8, std.mem.sliceAsBytes(vals)));
        const pk = try self.keep(try std.fmt.allocPrint(self.al, "{s}::data", .{name}));
        try self.parts.append(self.al, .{ .st_name = pk, .dtype_str = "U32", .shape = .{ vals.len, 0, 0 }, .rank = 1, .data = buf });
        var h = std.crypto.hash.sha2.Sha256.init(.{});
        h.update(buf);
        const rj = try std.fmt.allocPrint(self.al, "{{\"dtype\":\"U32\",\"kind\":\"exact\",\"layer\":-1,\"parts\":{{\"data\":\"{s}\"}},\"role\":\"{s}\",\"shape\":[{d}],\"shard\":0}}", .{ pk, role, vals.len });
        try self.addRec(name, rj, h.finalResult());
    }

    fn addInt8Row(self: *TestBuilder, name: []const u8, role: []const u8, rows: usize, cols: usize, q_byte: u8, scale: f32) !void {
        const sc = try self.keep(try self.al.alloc(u8, rows * 4));
        for (0..rows) |r| std.mem.writeInt(u32, sc[r * 4 ..][0..4], @bitCast(scale), .little);
        const q = try self.keep(try self.al.alloc(u8, rows * cols));
        @memset(q, q_byte);
        const sc_k = try self.keep(try std.fmt.allocPrint(self.al, "{s}::scale", .{name}));
        const u8_k = try self.keep(try std.fmt.allocPrint(self.al, "{s}::u8", .{name}));
        try self.parts.append(self.al, .{ .st_name = sc_k, .dtype_str = "F32", .shape = .{ rows, 0, 0 }, .rank = 1, .data = sc });
        try self.parts.append(self.al, .{ .st_name = u8_k, .dtype_str = "U8", .shape = .{ rows, cols, 0 }, .rank = 2, .data = q });
        var h = std.crypto.hash.sha2.Sha256.init(.{});
        h.update(sc);
        h.update(q);
        const rj = try std.fmt.allocPrint(self.al, "{{\"kind\":\"int8row\",\"layer\":-1,\"parts\":{{\"scale\":\"{s}\",\"u8\":\"{s}\"}},\"role\":\"{s}\",\"shape\":[{d},{d}],\"shard\":0}}", .{ sc_k, u8_k, role, rows, cols });
        try self.addRec(name, rj, h.finalResult());
    }

    fn addPacked(self: *TestBuilder, name: []const u8, role: []const u8, layer: i32, code: fitq2.Code, rows: usize, cols: usize, rot_in: usize, rot_out: usize, sign_in: ?[]const u8, fill_byte: u8) !void {
        const W = code.spec().W;
        var h = std.crypto.hash.sha2.Sha256.init(.{});
        var rj: std.Io.Writer.Allocating = .init(self.al);
        const sr_k = try self.keep(try std.fmt.allocPrint(self.al, "{s}::s_row", .{name}));
        const st_k = try self.keep(try std.fmt.allocPrint(self.al, "{s}::streams", .{name}));
        var os_k: []const u8 = "";
        if (rot_out > 1) {
            const nw = (rows + 31) / 32;
            const os = try self.keep(try self.al.alloc(u8, nw * 4));
            for (0..nw) |i| {
                var word: u32 = if (fill_byte == 0x33) 0xAAAAAAAA else 0x55555555;
                if (i + 1 == nw and (rows & 31) != 0) word &= (@as(u32, 1) << @intCast(rows & 31)) - 1;
                std.mem.writeInt(u32, os[i * 4 ..][0..4], word, .little);
            }
            os_k = try self.keep(try std.fmt.allocPrint(self.al, "{s}::out_signs", .{name}));
            try self.parts.append(self.al, .{ .st_name = os_k, .dtype_str = "U32", .shape = .{ nw, 0, 0 }, .rank = 1, .data = os });
            h.update(os);
        }
        const sr = try self.keep(try self.al.alloc(u8, rows * 4));
        for (0..rows) |r| std.mem.writeInt(u32, sr[r * 4 ..][0..4], @bitCast(@as(f32, 0.05) + @as(f32, @floatFromInt(r % 4)) * 0.01), .little);
        const st_bytes = try self.keep(try self.al.alloc(u8, (cols / 16) * (rows / 16) * W * 4));
        @memset(st_bytes, fill_byte);
        try self.parts.append(self.al, .{ .st_name = sr_k, .dtype_str = "F32", .shape = .{ rows, 0, 0 }, .rank = 1, .data = sr });
        try self.parts.append(self.al, .{ .st_name = st_k, .dtype_str = "U32", .shape = .{ cols / 16, rows / 16, W }, .rank = 3, .data = st_bytes });
        h.update(sr);
        h.update(st_bytes);
        if (rot_out > 1) {
            try rj.writer.print("{{\"code\":\"{s}\",\"kind\":\"packed\",\"layer\":{d},\"parts\":{{\"out_signs\":\"{s}\",\"s_row\":\"{s}\",\"streams\":\"{s}\"}},\"role\":\"{s}\",\"rot_in\":{d},\"rot_out\":{d},\"shape\":[{d},{d}],\"shard\":0", .{ code.name(), layer, os_k, sr_k, st_k, role, rot_in, rot_out, rows, cols });
        } else {
            try rj.writer.print("{{\"code\":\"{s}\",\"kind\":\"packed\",\"layer\":{d},\"parts\":{{\"s_row\":\"{s}\",\"streams\":\"{s}\"}},\"role\":\"{s}\",\"rot_in\":{d},\"rot_out\":{d},\"shape\":[{d},{d}],\"shard\":0", .{ code.name(), layer, sr_k, st_k, role, rot_in, rot_out, rows, cols });
        }
        if (sign_in) |sn| try rj.writer.print(",\"sign_in\":\"{s}\"", .{sn});
        try rj.writer.print(",\"unit\":{d}}}", .{@as(f32, 0.0625)});
        try self.addRec(name, try rj.toOwnedSlice(), h.finalResult());
    }

    fn addPlain8(self: *TestBuilder, name: []const u8, role: []const u8, layer: i32, rows: usize, cols: usize, q_byte: u8, scale: f32) !void {
        const sr = try self.keep(try self.al.alloc(u8, rows * 4));
        for (0..rows) |r| std.mem.writeInt(u32, sr[r * 4 ..][0..4], @bitCast(scale), .little);
        const u8_b = try self.keep(try self.al.alloc(u8, rows * cols));
        @memset(u8_b, q_byte);
        const sr_k = try self.keep(try std.fmt.allocPrint(self.al, "{s}::s_row", .{name}));
        const u8_k = try self.keep(try std.fmt.allocPrint(self.al, "{s}::u8", .{name}));
        try self.parts.append(self.al, .{ .st_name = sr_k, .dtype_str = "F32", .shape = .{ rows, 0, 0 }, .rank = 1, .data = sr });
        try self.parts.append(self.al, .{ .st_name = u8_k, .dtype_str = "U8", .shape = .{ rows, cols, 0 }, .rank = 2, .data = u8_b });
        var h = std.crypto.hash.sha2.Sha256.init(.{});
        h.update(sr);
        h.update(u8_b);
        const rj = try std.fmt.allocPrint(self.al, "{{\"kind\":\"plain8\",\"layer\":{d},\"parts\":{{\"s_row\":\"{s}\",\"u8\":\"{s}\"}},\"role\":\"{s}\",\"rot_in\":1,\"rot_out\":1,\"shape\":[{d},{d}],\"shard\":0}}", .{ layer, sr_k, u8_k, role, rows, cols });
        try self.addRec(name, rj, h.finalResult());
    }

    fn finish(self: *TestBuilder, io_arg: std.Io, out_dir: []const u8, cfg_bytes: []const u8) !void {
        std.sort.pdq(RecBuild, self.recs.items, {}, struct {
            fn lt(_: void, lhs: RecBuild, rhs: RecBuild) bool {
                return std.mem.lessThan(u8, lhs.name, rhs.name);
            }
        }.lt);
        var st_hdr: std.Io.Writer.Allocating = .init(self.al);
        defer st_hdr.deinit();
        try st_hdr.writer.writeByte('{');
        var off: u64 = 0;
        for (self.parts.items, 0..) |p, pi| {
            if (pi > 0) try st_hdr.writer.writeByte(',');
            try st_hdr.writer.print("\"{s}\":{{\"dtype\":\"{s}\",\"shape\":", .{ p.st_name, p.dtype_str });
            if (p.rank == 1)
                try st_hdr.writer.print("[{d}]", .{p.shape[0]})
            else if (p.rank == 2)
                try st_hdr.writer.print("[{d},{d}]", .{ p.shape[0], p.shape[1] })
            else
                try st_hdr.writer.print("[{d},{d},{d}]", .{ p.shape[0], p.shape[1], p.shape[2] });
            try st_hdr.writer.print(",\"data_offsets\":[{d},{d}]}}", .{ off, off + p.data.len });
            off += p.data.len;
        }
        try st_hdr.writer.writeByte('}');
        while ((st_hdr.written().len % 8) != 0) try st_hdr.writer.writeByte(' ');

        const shard_name = "model-00001-of-00001.safetensors";
        const shard_path = try std.fs.path.join(self.al, &.{ out_dir, shard_name });
        defer self.al.free(shard_path);
        const sf = try std.Io.Dir.cwd().createFile(io_arg, shard_path, .{});
        defer sf.close(io_arg);
        var sh_hash = std.crypto.hash.sha2.Sha256.init(.{});
        var len_le: [8]u8 = undefined;
        std.mem.writeInt(u64, &len_le, st_hdr.written().len, .little);
        try sf.writeStreamingAll(io_arg, &len_le);
        sh_hash.update(&len_le);
        try sf.writeStreamingAll(io_arg, st_hdr.written());
        sh_hash.update(st_hdr.written());
        for (self.parts.items) |p| {
            try sf.writeStreamingAll(io_arg, p.data);
            sh_hash.update(p.data);
        }
        const shard_bytes = 8 + st_hdr.written().len + off;
        const shard_doff = 8 + st_hdr.written().len;
        const shard_sha = std.fmt.bytesToHex(sh_hash.finalResult(), .lower);

        var ts_buf: std.Io.Writer.Allocating = .init(self.al);
        defer ts_buf.deinit();
        var t_buf: std.Io.Writer.Allocating = .init(self.al);
        defer t_buf.deinit();
        try ts_buf.writer.writeByte('{');
        try t_buf.writer.writeByte('{');
        for (self.recs.items, 0..) |rb, ri| {
            if (ri > 0) {
                try ts_buf.writer.writeByte(',');
                try t_buf.writer.writeByte(',');
            }
            try ts_buf.writer.print("\"{s}\":\"{s}\"", .{ rb.name, &rb.sha_hex });
            try t_buf.writer.print("\"{s}\":{s}", .{ rb.name, rb.rec_json });
        }
        try ts_buf.writer.writeByte('}');
        try t_buf.writer.writeByte('}');

        const w_placeholder = "0000000000000000000000000000000000000000000000000000000000000000";
        const names_json = "{\"embedding\":\"embed_tokens.weight\",\"experts\":\"experts\",\"head\":\"lm_head.weight\",\"layers\":\"L\"}";
        var man_aw: std.Io.Writer.Allocating = .init(self.al);
        defer man_aw.deinit();
        try man_aw.writer.print(
            "{{\"format\":\"FITQ\",\"meta\":{{\"names\":{s},\"shards\":[{{\"bytes\":{d},\"data_offset\":{d},\"file\":\"{s}\",\"group\":\"model\",\"sha256\":\"{s}\"}}],\"signature\":\"{s}\",\"snapshot\":\"2.0\",\"tensor_sha256\":{s},\"weights_sha256\":\"{s}\"}},\"tensors\":{s},\"tile_order\":\"input_major\",\"version\":2}}",
            .{ names_json, shard_bytes, shard_doff, shard_name, &shard_sha, w_placeholder, ts_buf.written(), w_placeholder, t_buf.written() },
        );
        const man_bytes = man_aw.written();

        const parsed = try std.json.parseFromSlice(std.json.Value, self.al, t_buf.written(), .{});
        defer parsed.deinit();
        var wh = std.crypto.hash.sha2.Sha256.init(.{});
        wh.update("{\"tensor_sha256\":");
        wh.update(ts_buf.written());
        wh.update(",\"tensors\":{");
        for (self.recs.items, 0..) |rb, ri| {
            if (ri > 0) wh.update(",");
            const kh = try std.fmt.allocPrint(self.al, "\"{s}\":{{", .{rb.name});
            defer self.al.free(kh);
            wh.update(kh);
            const obj = parsed.value.object.get(rb.name).?.object;
            var okeys: std.ArrayList([]const u8) = .empty;
            defer okeys.deinit(self.al);
            var it = obj.iterator();
            while (it.next()) |e| {
                if (std.mem.eql(u8, e.key_ptr.*, "parts") or std.mem.eql(u8, e.key_ptr.*, "shard")) continue;
                try okeys.append(self.al, e.key_ptr.*);
            }
            std.sort.pdq([]const u8, okeys.items, {}, struct {
                fn lt(_: void, lhs: []const u8, rhs: []const u8) bool {
                    return std.mem.lessThan(u8, lhs, rhs);
                }
            }.lt);
            for (okeys.items, 0..) |k, ki| {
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
                    const vj = try std.json.Stringify.valueAlloc(self.al, v, .{ .whitespace = .minified });
                    defer self.al.free(vj);
                    const kvs = try std.fmt.allocPrint(self.al, "\"{s}\":{s}", .{ k, vj });
                    defer self.al.free(kvs);
                    wh.update(kvs);
                }
            }
            wh.update("}");
        }
        wh.update("}}");
        const w_hex_real = std.fmt.bytesToHex(wh.finalResult(), .lower);
        const w_idx = std.mem.indexOf(u8, man_bytes, "\"weights_sha256\":\"").? + "\"weights_sha256\":\"".len;
        @memcpy(man_bytes[w_idx..][0..64], &w_hex_real);

        var sh = std.crypto.hash.sha2.Sha256.init(.{});
        sh.update(man_bytes);
        const sig_hex = std.fmt.bytesToHex(sh.finalResult(), .lower);
        const sig_idx = std.mem.indexOf(u8, man_bytes, "\"signature\":\"").? + "\"signature\":\"".len;
        @memcpy(man_bytes[sig_idx..][0..64], &sig_hex);

        const cfg_p = try std.fs.path.join(self.al, &.{ out_dir, "config.json" });
        defer self.al.free(cfg_p);
        try std.Io.Dir.cwd().writeFile(io_arg, .{ .sub_path = cfg_p, .data = cfg_bytes });
        const man_p = try std.fs.path.join(self.al, &.{ out_dir, fitq2.manifest_filename });
        defer self.al.free(man_p);
        try std.Io.Dir.cwd().writeFile(io_arg, .{ .sub_path = man_p, .data = man_bytes });
    }
};

test "inkling2 fitq2_loader: auto-detect, sizing, dense TP=2, MoE resident+pager, DSpark MTP & vision preservation" {
    const allocator = std.testing.allocator;
    const io = std.testing.io;

    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();
    const dir_path = try tmp.dir.realPathFileAlloc(io, ".", allocator);
    defer allocator.free(dir_path);

    const cfg_json =
        \\{
        \\  "architectures": ["Inkling2LoopForConditionalGeneration"],
        \\  "model_type": "inkling2_loop",
        \\  "quantization_config": {
        \\    "quant_method": "fitq",
        \\    "manifest": "fitq_manifest.json",
        \\    "tile_order": "input_major",
        \\    "version": "2.0"
        \\  },
        \\  "text_config": {
        \\    "hidden_size": 128,
        \\    "num_hidden_layers": 1,
        \\    "n_routed_experts": 2,
        \\    "num_experts_per_tok": 1,
        \\    "intermediate_size": 64,
        \\    "vocab_size": 32,
        \\    "num_attention_heads": 4,
        \\    "num_key_value_heads": 2,
        \\    "head_dim": 32,
        \\    "d_rel": 16,
        \\    "rel_extent": 16,
        \\    "sconv_kernel_size": 4,
        \\    "n_layers_per_attn_res_block": 2,
        \\    "loop_config": { "core_start": 0, "core_end": 1, "num_passes": 1, "gate_rank": 16 }
        \\  }
        \\}
    ;

    var b: TestBuilder = .{ .al = allocator };
    defer b.deinit();

    // Signs
    try b.addSigns("sig.h128", 128, 128, 0x5A5A3C3C);
    try b.addSigns("sig.h128_b64", 128, 64, 0x5A5A3C3C);
    try b.addSigns("sig.i64_b32", 64, 32, 0x3C3C5A5A);

    // Globals
    try b.addExactBf16Val("embed_tokens.weight", "embedding", -1, 32, 128, 0.5);
    try b.addExactBf16Val("embed_norm.weight", "native", -1, 128, 0, 1.0);
    try b.addExactBf16Val("norm.weight", "native", -1, 128, 0, 1.0);
    try b.addExactBf16Val("final_ar_q", "native", -1, 128, 0, 0.25);
    try b.addPlain8("lm_head.weight", "head", -1, 32, 128, 132, 0.25); // (132-128)*0.25 = 1.0

    // Dense L0 (sliding, loop): use rot_out=64 on row-sharded w_q/w_gate and rot_in=64 on k-sharded w_o
    // so TP=2 shards align with FWHT blocks and stay packed fq4 (matching real Inkling-2-Mini 1536 % 128 == 0).
    try b.addPacked("L0.w_q", "layers", 0, .fq4, 128, 128, 128, 64, "sig.h128", 0x33);
    try b.addPacked("L0.w_k", "layers", 0, .fq2p5, 64, 128, 128, 1, "sig.h128", 0x33);
    try b.addPlain8("L0.w_v", "layers", 0, 64, 128, 129, 0.5);
    try b.addPacked("L0.w_gate", "layers", 0, .fq4, 128, 128, 128, 64, "sig.h128", 0x33);
    try b.addPacked("L0.w_rel", "layers", 0, .fq4, 64, 128, 128, 1, "sig.h128", 0x33);
    try b.addExactBf16Val("L0.w_sink", "layers", 0, 4, 128, 0.125);
    try b.addPacked("L0.w_o", "layers", 0, .fq4, 128, 128, 64, 128, "sig.h128_b64", 0x33);
    try b.addExactBf16Val("L0.mlp_ar_q", "layers", 0, 128, 0, 0.5);
    try b.addExactBf16Val("L0.attn_norm_w", "layers", 0, 128, 0, 1.0);
    try b.addExactBf16Val("L0.post_attn_norm_w", "layers", 0, 128, 0, 1.0);
    try b.addExactBf16Val("L0.q_scale", "layers", 0, 128, 0, 1.0);
    try b.addExactBf16Val("L0.rel_scale", "layers", 0, 64, 0, 1.0);
    try b.addExactBf16Val("L0.rel_proj_t", "layers", 0, 16, 16, 0.25);
    try b.addExactBf16Val("L0.k_conv_w", "layers", 0, 4 * 64, 0, 0.25);
    try b.addExactBf16Val("L0.v_conv_w", "layers", 0, 4 * 64, 0, 0.25);
    try b.addExactBf16Val("L0.post_attn_conv_w", "layers", 0, 4 * 128, 0, 0.25);
    try b.addExactBf16Val("L0.post_mlp_conv_w", "layers", 0, 4 * 128, 0, 0.25);
    try b.addInt8Row("L0.w_router", "layers", 2, 128, 132, 0.125);
    try b.addExactBf16Val("L0.router_bias", "layers", 0, 2, 0, 0.0);

    // Split MoE experts (e0, e1) with input_major packed codes
    for (0..2) |e| {
        try b.addPacked(try b.keep(try std.fmt.allocPrint(allocator, "L0.moe.e{d}.w1", .{e})), "experts", 0, .fq4, 64, 128, 128, 32, "sig.h128", 0x33);
        try b.addPacked(try b.keep(try std.fmt.allocPrint(allocator, "L0.moe.e{d}.w3", .{e})), "experts", 0, .fq4, 64, 128, 128, 32, "sig.h128", 0x44);
        try b.addPacked(try b.keep(try std.fmt.allocPrint(allocator, "L0.moe.e{d}.w2", .{e})), "experts", 0, .fq2p5, 128, 64, 32, 128, "sig.i64_b32", 0x33);
    }

    // Vision tower (must be preserved!)
    try b.addExactBf16Val("vis.patch_w", "vision", -1, 16, 64, 0.5);
    try b.addExactBf16Val("model.visual.proj_out.weight", "vision", -1, 16, 16, 0.25);

    // DSpark MTP (must be preserved!)
    const draft_ids = [_]u32{ 1, 5, 9, 13 };
    try b.addExactU32("mtp.draft_vocab_ids", "mtp", &draft_ids);
    try b.addExactF32("mtp.hidden_out_w", "mtp", -1, &@as([128 * 2]f32, @splat(0.5)), &.{ 128, 2 });
    try b.addExactF32("mtp.hidden_out_b", "mtp", -1, &@as([128]f32, @splat(0.25)), &.{128});
    try b.addExactBf16Val("mtp.fuse_weight", "mtp", -1, 4, 4, 1.0);

    try b.finish(io, dir_path, cfg_json);

    // 1. Auto-detection (directory AND direct fitq_manifest.json path)
    const man_path = try std.fs.path.join(allocator, &.{ dir_path, fitq2.manifest_filename });
    defer allocator.free(man_path);
    try std.testing.expect(isFitq2Path(io, dir_path));
    try std.testing.expect(isFitq2Path(io, man_path));
    try std.testing.expect(isInkling2Fitq2Dir(allocator, io, dir_path));
    try std.testing.expect(isInkling2Fitq2Dir(allocator, io, man_path));
    try std.testing.expectEqual(Inkling2SourceFormat.fitq2_dir, detectSourceFormat(io, dir_path));
    try std.testing.expectEqual(Inkling2SourceFormat.hi2blob1_legacy, detectSourceFormat(io, "/nonexistent/model.hix2pack"));

    // 2. Header-only sizing preserves vision, DSpark MTP, and experts
    const sz = try readPackSizing(allocator, io, dir_path, 2);
    try std.testing.expect(sz.has_pack);
    try std.testing.expect(sz.has_vision);
    try std.testing.expect(sz.has_dspark);
    try std.testing.expect(sz.is_single_copy);
    try std.testing.expectEqual(@as(usize, 2), sz.num_vision_records);
    try std.testing.expectEqual(@as(usize, 4), sz.num_mtp_records);
    try std.testing.expectEqual(@as(usize, 6), sz.num_expert_records);
    try std.testing.expect(sz.vis_bytes > 0 and sz.mtp_bytes > 0 and sz.hi2_bytes > 0);
    try std.testing.expect(sz.embed_bytes > 0 and sz.lm_head_bytes > 0);

    // 3. Open verified container & load globals + dense TP=2 layer + resident MoE
    var opened = try fitq_loader_common.openFitq2ContainerAndConfig(allocator, io, dir_path, .inkling2_loop, true);
    defer opened.c.close();
    const src = Fitq2Source{ .head = &opened.c.head, .c_opt = &opened.c, .dir_path = opened.dir_path };

    var mock = MockHal{ .allocator = allocator };
    defer mock.deinitAll();
    const dev = hal.DeviceHAL{ .ctx = &mock, .vtable = &MockHal.vtable };
    var arena = try arena_mod.VramArena.init(dev, 0, 16 * 1024 * 1024, .host_pinned);
    defer arena.deinit(dev);
    var sign_cache = SignCache.init(allocator);
    defer sign_cache.deinit();

    const sh2 = try sharding.Inkling2ShardingPlan.initForKernelAbi(4, 2, 64, 32, 2, 1);
    const gl = try loadGlobals(allocator, dev, &arena, &src, &sign_cache, &opened.mc, sh2, false, false);
    try std.testing.expect(gl.lm_head.isFitq2());
    try std.testing.expectEqual(@as(u32, 16), gl.lm_head.desc.r_total);

    // host_embed=true skips VRAM embed_tokens upload and loads into 4096-aligned host_pinned buffer
    const off_before_he = arena.offset;
    const gl_he = try loadGlobals(allocator, dev, &arena, &src, &sign_cache, &opened.mc, sh2, false, true);
    try std.testing.expectEqual(@as(u64, 0), gl_he.embed_tokens.f16_va);
    try std.testing.expectEqual(@as(u64, 0), gl_he.embed_tokens.desc_va);
    const emb_hbuf = try loadEmbedTableHostPinned(allocator, dev, 0, &src, &opened.mc);
    defer dev.freeMem(emb_hbuf);
    try std.testing.expect(emb_hbuf.va != 0 and emb_hbuf.size >= 32 * 128 * @sizeOf(u16));
    try std.testing.expect(arena.offset - off_before_he < 32 * 128 * @sizeOf(u16) + 4096);

    const lw = try loadDenseLayer(allocator, dev, &arena, &src, &sign_cache, &opened.mc, sh2, 0, false);
    try std.testing.expect(lw.has_fitq2_dense);
    try std.testing.expectEqual(abi.HIX2_FITQ_CODE_FQ4, lw.w_q.desc.code);
    try std.testing.expectEqual(@as(u32, 64), lw.w_q.desc.r_total);
    try std.testing.expectEqual(@as(u32, 64), lw.w_o.desc.k_cols);
    // Shared sign_in deduplicated across w_q, w_k, w_gate, w_rel
    try std.testing.expect(lw.w_q.desc.sign_in_va != 0);
    try std.testing.expectEqual(lw.w_q.desc.sign_in_va, lw.w_k.desc.sign_in_va);
    try std.testing.expectEqual(lw.w_q.desc.sign_in_va, lw.w_gate.desc.sign_in_va);
    try std.testing.expectEqual(lw.w_q.desc.sign_in_va, lw.w_rel.desc.sign_in_va);
    try std.testing.expectEqual(abi.HIX2_FITQ_CODE_V2_PLAIN8, lw.w_v.desc.code);

    const res_moe = try loadLayerExpertsResident(allocator, dev, &arena, &src, &sign_cache, &opened.mc, sh2, 0);
    try std.testing.expectEqual(Inkling2MoeLayout.split_w1_w3_w2, res_moe.layout);
    try std.testing.expectEqual(@as(usize, 2), res_moe.n_experts);
    try std.testing.expect(res_moe.w1_or_w13_va != 0 and res_moe.w3_va != 0 and res_moe.w2_va != 0);

    // 4. Cold RAM calculation + Inkling2Fitq2Pager offload lifecycle
    const cold_ram = try computeColdRamNoSpillBytesFromFitq2(allocator, io, dir_path, &opened.mc, 2, 1, 1, false);
    try std.testing.expect(cold_ram != null and cold_ram.? > 0);

    var pager = try Inkling2Fitq2Pager.initFromSource(allocator, null, null, &src, &opened.mc, sh2, .{
        .vram_budget_mb = 1,
        .ram_slots_per_layer = 2,
        .min_slots_per_layer = 1,
    });
    defer pager.deinit();
    var emu_w13: [2]abi.Hix2FitqDesc = undefined;
    var emu_w2: [2]abi.Hix2FitqDesc = undefined;
    pager.attachHostEmuDescs(0, &emu_w13, &emu_w2);
    try pager.prepareLayerExperts(0, &.{1}, null);
    try std.testing.expect(pager.isExpertResidentInVram(0, 1));
    try std.testing.expectEqual(@as(u32, 64), emu_w13[1].r_total); // 32 (w1) + 32 (w3) at TP=2
    try std.testing.expectEqual(@as(u32, 32), emu_w2[1].k_cols); // 64/2 at TP=2
    try std.testing.expectEqual(abi.HIX2_FITQ_CODE_FQ4, emu_w13[1].code);
    try std.testing.expectEqual(abi.HIX2_FITQ_CODE_FQ2P5, emu_w2[1].code);
    const p_meta = pager.layerExpertMeta(0, 0x77000, 0x78000);
    try std.testing.expectEqual(Inkling2MoeLayout.fused_w13_w2, p_meta.layout);
    try std.testing.expectEqual(abi.HIX2_FITQ_CODE_FQ4, p_meta.w1_or_w13.uniform_code);
    try std.testing.expectEqual(abi.HIX2_FITQ_CODE_FQ2P5, p_meta.w2.uniform_code);
    try std.testing.expect(p_meta.w1_or_w13.same_act_quant);
    try std.testing.expectEqual(@as(u64, 0x77000), p_meta.w1_or_w13.shared_sign_in_va);
    try std.testing.expectEqual(@as(u64, 0x78000), p_meta.w2.shared_sign_in_va);
    try std.testing.expectEqual(@as(u32, 64), p_meta.w1_or_w13.r_total);
    try std.testing.expectEqual(@as(u32, 32), p_meta.w2.k_cols);

    // 5. DSpark MTP & Vision preservation + foldLmHeadIntoDspark numerical parity
    const vis_recs = try collectRecordsByRole(allocator, &opened.c.head, .vision);
    defer allocator.free(vis_recs);
    try std.testing.expectEqual(@as(usize, 2), vis_recs.len);
    const mtp_recs = try collectRecordsByRole(allocator, &opened.c.head, .mtp);
    defer allocator.free(mtp_recs);
    try std.testing.expectEqual(@as(usize, 4), mtp_recs.len);

    const got_ids = (try resolveDraftVocabIdsFromFitq2(allocator, &src, 32)) orelse return error.TestUnexpectedResult;
    defer allocator.free(got_ids);
    try std.testing.expectEqualSlices(u32, &draft_ids, got_ids);

    // lm_head rows are all 1.0, how is all 0.5, hob is all 0.25 over H=128:
    // fold_w = 128 * 1.0 * 0.5 = 64.0, fold_b = 128 * 1.0 * 0.25 = 32.0.
    const folded = try foldLmHeadIntoDspark(allocator, &src, "lm_head.weight", "mtp.hidden_out_w", "mtp.hidden_out_b", got_ids, 128, 2);
    defer {
        allocator.free(folded.fold_w);
        allocator.free(folded.fold_b);
    }
    try std.testing.expectEqual(@as(usize, 4 * 2), folded.fold_w.len);
    try std.testing.expectApproxEqAbs(@as(f32, 64.0), @as(f32, @floatCast(@as(f16, @bitCast(folded.fold_w[0])))), 0.01);
    try std.testing.expectApproxEqAbs(@as(f32, 32.0), folded.fold_b[0], 0.01);

    // 6. Fail-closed shape & rotation-limit validation + input_major split->fused interleaving check
    try std.testing.expectError(error.InvalidFitqShape, uploadFitq2Mat(allocator, dev, &arena, &src, &sign_cache, "L0.w_q", 64, 128, .full, false));
    {
        const q_rec = try opened.c.index().lookup("L0.w_q", null);
        const saved_rot_out = @constCast(q_rec).rot_out;
        @constCast(q_rec).rot_out = 256;
        defer @constCast(q_rec).rot_out = saved_rot_out;
        try std.testing.expectError(error.UnsupportedFitqRotation, uploadFitq2Mat(allocator, dev, &arena, &src, &sign_cache, "L0.w_q", 128, 128, .full, false));
    }
    {
        const m1 = try src.lookupMeta("L0.moe.e0.w1");
        const m3 = try src.lookupMeta("L0.moe.e0.w3");
        const p1 = try fitq_loader_common.ResolvedMatrixPlan.resolve(m1, .full, v2_codec_opts);
        const p3 = try fitq_loader_common.ResolvedMatrixPlan.resolve(m3, .full, v2_codec_opts);
        var merged = try combineSplitW1W3IntoW13(allocator, &p1, &p3, &.{});
        defer merged.deinit(allocator);
        // k_tiles=8, r1_tiles=4 (fill 0x33), r3_tiles=4 (fill 0x44), W words/tile
        const tb = p1.w_words * 4;
        const r1_b = 4 * tb;
        const r3_b = 4 * tb;
        try std.testing.expectEqual(@as(usize, 8 * (r1_b + r3_b)), merged.qdata.len);
        for (0..8) |kt| {
            const slab = merged.qdata[kt * (r1_b + r3_b) ..][0 .. r1_b + r3_b];
            try std.testing.expect(std.mem.allEqual(u8, slab[0..r1_b], 0x33));
            try std.testing.expect(std.mem.allEqual(u8, slab[r1_b..], 0x44));
        }
        // out_signs: w1 fills 0xAAAAAAAA (64 bits), w3 fills 0x55555555 (64 bits)
        try std.testing.expectEqual(@as(usize, 4), merged.out_signs.len);
        try std.testing.expectEqual(@as(u32, 0xAAAAAAAA), merged.out_signs[0]);
        try std.testing.expectEqual(@as(u32, 0xAAAAAAAA), merged.out_signs[1]);
        try std.testing.expectEqual(@as(u32, 0x55555555), merged.out_signs[2]);
        try std.testing.expectEqual(@as(u32, 0x55555555), merged.out_signs[3]);
    }
    // 7. Verify vision tensor upload round-trip (both vis.* and model.visual.* naming)
    {
        const pw_sl = try uploadFitq2F16Tensor(allocator, dev, &arena, &src, try findVisionTensor(opened.c.index(), "vis.patch_w", null), 16 * 64);
        var pw_got: [16 * 64]u16 = undefined;
        try arena.copyOut(dev, std.mem.sliceAsBytes(&pw_got), pw_sl);
        try std.testing.expectEqual(@as(u16, @bitCast(@as(f16, 0.5))), pw_got[0]);

        const po_sl = try uploadFitq2F32Tensor(allocator, dev, &arena, &src, try findVisionTensor(opened.c.index(), "vis.proj_out_w", "model.visual.proj_out.weight"), 16 * 16);
        var po_got: [16 * 16]f32 = undefined;
        try arena.copyOut(dev, std.mem.sliceAsBytes(&po_got), po_sl);
        try std.testing.expectApproxEqAbs(@as(f32, 0.25), po_got[0], 1e-4);
    }
}

test "inkling2 fitq2_loader: dispatch kernel selectors pick m4/m8 and grouped variants" {
    const mk = struct {
        fn d(id: u64) hal.KernelDesc {
            var kd = std.mem.zeroes(hal.KernelDesc);
            kd.symbol_ptr = id;
            return kd;
        }
    }.d;
    var fk: Fitq2Kernels = .{ .loaded = true };
    const idx = abi.HIX2_FITQ_CODE_FQ4 - abi.HIX2_FITQ_CODE_V2_BASE;
    fk.by_code[idx] = .{
        .gemv_a8 = mk(0x10),
        .gemv_a8_m4 = mk(0x14),
        .gemv_a8_m8 = mk(0x18),
        .gemv_a8_grouped = mk(0x20),
        .gemv_a8_grouped_m4 = mk(0x24),
        .gemv_a8_cta_sk4_grouped = mk(0x30),
        .gemv_a8_cta_sk4_grouped_m4 = mk(0x34),
        .has_m4_m8 = true,
    };
    try std.testing.expectEqual(@as(u64, 0x14), selectDenseGemvKernel(&fk, abi.HIX2_FITQ_CODE_FQ4, 2).symbol_ptr);
    try std.testing.expectEqual(@as(u64, 0x18), selectDenseGemvKernel(&fk, abi.HIX2_FITQ_CODE_FQ4, 6).symbol_ptr);
    try std.testing.expectEqual(@as(u64, 0x10), selectDenseGemvKernel(&fk, abi.HIX2_FITQ_CODE_FQ4, 16).symbol_ptr);
    try std.testing.expectEqual(@as(u64, 0x24), selectExpertGroupedKernel(&fk, abi.HIX2_FITQ_CODE_FQ4, false, 4).symbol_ptr);
    try std.testing.expectEqual(@as(u64, 0x34), selectExpertGroupedKernel(&fk, abi.HIX2_FITQ_CODE_FQ4, true, 3).symbol_ptr);
    try std.testing.expectEqual(@as(u64, 0x30), selectExpertGroupedKernel(&fk, abi.HIX2_FITQ_CODE_FQ4, true, 8).symbol_ptr);
}

test "inkling2 fitq2_loader: classifyRecord maps HF/LLM/canonical names and never drops vision or MTP" {
    try std.testing.expectEqual(RecordRole.vision, classifyRecord("vis.L0.qkv_w", "vision"));
    try std.testing.expectEqual(RecordRole.vision, classifyRecord("model.visual.proj_out.weight", "native"));
    try std.testing.expectEqual(RecordRole.mtp, classifyRecord("mtp.fuse_weight", "mtp"));
    try std.testing.expectEqual(RecordRole.mtp, classifyRecord("mtp.L0.qkv_w", "drafter"));
    try std.testing.expectEqual(RecordRole.moe_expert, classifyRecord("L0.moe.e3.w13", "experts"));
    try std.testing.expectEqual(RecordRole.moe_expert, classifyRecord("model.language_model.layers.0.mlp.experts.e2.w2.weight", "layers"));
    try std.testing.expectEqual(RecordRole.dense_sharded, classifyRecord("model.llm.layers.0.attn.wq_du.weight", "layers"));
    try std.testing.expectEqual(RecordRole.dense_sharded, classifyRecord("model.language_model.layers.0.self_attn.o_proj.linear.weight", "layers"));
    try std.testing.expectEqual(RecordRole.dense_msg, classifyRecord("L6.qkv_msg_wd", "layers"));
    try std.testing.expectEqual(RecordRole.dense_msg, classifyRecord("model.language_model.layers.6.mlp_message_gate.down_proj.weight", "layers"));
    try std.testing.expectEqual(RecordRole.embed, classifyRecord("model.llm.embed.weight", "embedding"));
    try std.testing.expectEqual(RecordRole.lm_head, classifyRecord("model.llm.unembed.weight", "head"));
}

test "inkling2 fitq2_loader: runtime dense/MoE prefill + grouped decode dispatch & softcap/grouping parity" {
    const alloc = std.testing.allocator;
    const mk = struct {
        fn d(id: u64) hal.KernelDesc {
            var kd = std.mem.zeroes(hal.KernelDesc);
            kd.symbol_ptr = id;
            return kd;
        }
    }.d;
    var fk: Fitq2Kernels = .{
        .loaded = true,
        .quant_a8_blk128 = mk(0x1001),
        .unrot_out = mk(0x1002),
    };
    const fq4_idx = abi.HIX2_FITQ_CODE_FQ4 - abi.HIX2_FITQ_CODE_V2_BASE;
    const fq2p5_idx = abi.HIX2_FITQ_CODE_FQ2P5 - abi.HIX2_FITQ_CODE_V2_BASE;
    fk.by_code[fq4_idx] = .{
        .gemv_a8 = mk(0x2010),
        .gemv_a8_m4 = mk(0x2014),
        .gemv_a8_m8 = mk(0x2018),
        .gemv_a8_cta_sk4 = mk(0x201C),
        .gemv_a8_grouped = mk(0x2020),
        .gemv_a8_grouped_m4 = mk(0x2024),
        .gemv_a8_cta_sk4_grouped = mk(0x2030),
        .gemv_a8_cta_sk4_grouped_m4 = mk(0x2034),
        .gemm_a8 = mk(0x2040),
        .gemm_a8_bm16 = mk(0x2041),
        .gemm_a8_bm64 = mk(0x2042),
        .gemm_a8_bm64_bn128 = mk(0x2043),
        .has_m4_m8 = true,
        .has_bm64_bn128 = true,
    };
    fk.by_code[fq2p5_idx] = .{
        .gemv_a8 = mk(0x3010),
        .gemv_a8_grouped = mk(0x3020),
        .gemv_a8_grouped_m4 = mk(0x3024),
        .gemv_a8_cta_sk4_grouped = mk(0x3030),
        .gemv_a8_cta_sk4_grouped_m4 = mk(0x3034),
        .gemm_a8 = mk(0x3040),
        .gemm_a8_bm16 = mk(0x3041),
        .has_m4_m8 = true,
    };
    const sort_k = mk(0x9001);
    const swiglu_k = mk(0x9002);
    const build_grp_k = mk(0x9003);

    var mock = MockHal{ .allocator = alloc, .record_launches = true };
    defer mock.deinitAll();
    const dev = hal.DeviceHAL{ .ctx = &mock, .vtable = &MockHal.vtable };
    const q = hal.QueueHandle{ .dev_idx = 0, .idx = 0 };

    // 1. Dense bm64_bn128 with fused unrot (rot_out==128, r_total % 128 == 0)
    const fm_dense = Fitq2Mat{
        .desc = .{
            .qdata_va = 0x10000,
            .eff_scale_va = 0x20000,
            .sign_in_va = 0x30000,
            .out_signs_va = 0x40000,
            .r_total = 256,
            .k_cols = 128,
            .code = abi.HIX2_FITQ_CODE_FQ4,
            .rot_in = 128,
            .rot_out = 128,
            .flags = abi.HIX2_FITQ_FLAG_V2 | abi.HIX2_FITQ_FLAG_INPUT_MAJOR | abi.HIX2_FITQ_FLAG_OUT_ROT,
            .pad = .{ 0, 0 },
        },
        .desc_va = 0x50000,
    };
    try dispatchDenseMatPreQuanted(dev, q, &fk, fm_dense, 0xA000, 0xA100, 0xA200, 0xB000, 64, false, 0, false, false, 72, .{ .barrier = true, .flush_doorbell = false });
    try std.testing.expectEqual(@as(usize, 1), mock.launches.items.len);
    try std.testing.expectEqual(@as(u64, 0x2043), mock.launches.items[0].symbol_ptr);
    try std.testing.expectEqual([3]u32{ 1, 2, 1 }, mock.launches.items[0].grid);
    try std.testing.expectEqual([3]u32{ 256, 1, 1 }, mock.launches.items[0].block);
    const mm_args: *const abi.Hix2FitqGemmA8Args = @ptrCast(@alignCast(&mock.launches.items[0].args_buf));
    try std.testing.expectEqual(abi.HIX2_FITQ_GEMM_SPLITK_FLAG_UNROT, mm_args.split_k);

    // 2. Dense decode m=4 uses gemv_a8_m4 + standalone unrot_out
    mock.launches.clearRetainingCapacity();
    try dispatchDenseMatPreQuanted(dev, q, &fk, fm_dense, 0xA000, 0xA100, 0xA200, 0xB000, 4, false, 0, false, false, 72, .{ .barrier = true, .flush_doorbell = false });
    try std.testing.expectEqual(@as(usize, 2), mock.launches.items.len);
    try std.testing.expectEqual(@as(u64, 0x2014), mock.launches.items[0].symbol_ptr);
    try std.testing.expectEqual([3]u32{ 4, 1, 1 }, mock.launches.items[0].grid);
    try std.testing.expectEqual([3]u32{ 64, 1, 1 }, mock.launches.items[0].block);
    try std.testing.expectEqual(@as(u64, 0x1002), mock.launches.items[1].symbol_ptr);

    // 3. Split w1+w3+w2 MoE prefill launch sequence & softcap args (4.0, 25.0)
    mock.launches.clearRetainingCapacity();
    const lay_meta: LayerExpertMeta = .{
        .layout = .split_w1_w3_w2,
        .w1_or_w13 = .{ .uniform_code = abi.HIX2_FITQ_CODE_FQ4, .max_rot_in = 128, .max_rot_out = 128, .shared_sign_in_va = 0x30000, .shared_rot_in = 128 },
        .w3 = .{ .uniform_code = abi.HIX2_FITQ_CODE_FQ4, .max_rot_in = 128, .max_rot_out = 128, .shared_sign_in_va = 0x30000, .shared_rot_in = 128 },
        .w2 = .{ .uniform_code = abi.HIX2_FITQ_CODE_FQ2P5, .max_rot_in = 128, .max_rot_out = 128, .shared_sign_in_va = 0x31000, .shared_rot_in = 128 },
    };
    const msc: MoeDispatchScratch = .{
        .x_i8_va = 0xC000,
        .x_sc_va = 0xC100,
        .x_sum_va = 0xC200,
        .gu_va = 0xC300,
        .swiglu_va = 0xC400,
        .exp_out_va = 0xC500,
        .sorted_ids_va = 0xC600,
        .cta_info_va = 0xC700,
        .num_ctas_va = 0xC800,
        .groups_va = 0xC900,
        .num_uniq_va = 0xCA00,
        .max_groups = 16,
    };
    try dispatchMoePrefill(dev, q, &fk, swiglu_k, sort_k, lay_meta, 0xD100, 0xD300, 0xD200, 0xE000, 0xE100, msc, 4, 2, 2304, 576, 16, true, .{ .barrier = true, .flush_doorbell = false });
    // sort(0), q1(1), w1(2), w3(3), u1(4), u3(5), swi(6), q2(7), w2(8), u2(9)
    try std.testing.expectEqual(@as(usize, 10), mock.launches.items.len);
    try std.testing.expectEqual(@as(u64, 0x9001), mock.launches.items[0].symbol_ptr); // sort_tiles
    try std.testing.expectEqual(@as(u64, 0x1001), mock.launches.items[1].symbol_ptr); // quant w1/w3
    try std.testing.expectEqual(@as(u64, 0x2041), mock.launches.items[2].symbol_ptr); // w1 bm16
    try std.testing.expectEqual(@as(u64, 0x2041), mock.launches.items[3].symbol_ptr); // w3 bm16
    try std.testing.expectEqual(@as(u64, 0x1002), mock.launches.items[4].symbol_ptr); // unrot w1
    try std.testing.expectEqual(@as(u64, 0x1002), mock.launches.items[5].symbol_ptr); // unrot w3
    const u1a: *const abi.Hix2FitqUnrotOutArgs = @ptrCast(@alignCast(&mock.launches.items[4].args_buf));
    const u3a: *const abi.Hix2FitqUnrotOutArgs = @ptrCast(@alignCast(&mock.launches.items[5].args_buf));
    try std.testing.expectEqual(@as(u64, 0xE100), u1a.eids_va);
    try std.testing.expectEqual(@as(u64, 0xE100), u3a.eids_va);
    try std.testing.expectEqual(@as(u64, 0x9002), mock.launches.items[6].symbol_ptr); // softcapped swiglu
    const SwiArgs = extern struct { gu: u64, out: u64, nr: u32, inter: u32, gcap: f32, ucap: f32 };
    const swa: *const SwiArgs = @ptrCast(@alignCast(&mock.launches.items[6].args_buf));
    try std.testing.expectEqual(@as(f32, 4.0), swa.gcap);
    try std.testing.expectEqual(@as(f32, 25.0), swa.ucap);
    try std.testing.expectEqual(@as(u64, 0x1001), mock.launches.items[7].symbol_ptr); // quant w2
    try std.testing.expectEqual(@as(u64, 0x3041), mock.launches.items[8].symbol_ptr); // w2 bm16
    try std.testing.expectEqual(@as(u64, 0x1002), mock.launches.items[9].symbol_ptr); // unrot w2
    const u2a: *const abi.Hix2FitqUnrotOutArgs = @ptrCast(@alignCast(&mock.launches.items[9].args_buf));
    try std.testing.expectEqual(@as(u64, 0xE100), u2a.eids_va);

    // 13. estimateRecordVramBytes sizes plain8/packed records by decoded FP32 bytes (elems * 4 + 256)
    var fake_rec: fitq2.Record = std.mem.zeroes(fitq2.Record);
    fake_rec.kind = .plain8;
    fake_rec.rank = 2;
    fake_rec.shape[0] = 64;
    fake_rec.shape[1] = 128;
    try std.testing.expectEqual(@as(u64, 64 * 128 * 4 + 256), estimateRecordVramBytes(&fake_rec));
    fake_rec.kind = .@"packed";
    try std.testing.expectEqual(@as(u64, 64 * 128 * 4 + 256), estimateRecordVramBytes(&fake_rec));
    // Check exact count: sort(0), q1(1), w1(2), w3(3), u1(4), u3(5), swi(6), q2(7), w2(8), u2(9)

    // 4. Grouped decode MoE (m=4 uses gemv_a8_grouped_m4 + x_is_pid=0 for w1/w3, x_is_pid=1 for w2)
    mock.launches.clearRetainingCapacity();
    try dispatchMoeGrouped(dev, q, &fk, build_grp_k, swiglu_k, lay_meta, 0xD100, 0xD300, 0xD200, 0xE000, 0xE100, msc, 4, 2, 2304, 576, 16, false);
    try std.testing.expectEqual(@as(usize, 10), mock.launches.items.len);
    try std.testing.expectEqual(@as(u64, 0x9003), mock.launches.items[0].symbol_ptr); // build_moe_unique_groups
    try std.testing.expectEqual(@as(u64, 0x2034), mock.launches.items[2].symbol_ptr); // w1 sk4 grouped m4 (h_dim=2304 >= 512)
    const ga1: *const abi.Hix2FitqGemvA8GroupedArgs = @ptrCast(@alignCast(&mock.launches.items[2].args_buf));
    try std.testing.expectEqual(@as(u32, 0), ga1.x_is_pid);
    try std.testing.expectEqual(@as(u64, 0x3024), mock.launches.items[8].symbol_ptr); // w2 grouped m4 (inter=576 < 1024)
    const ga2: *const abi.Hix2FitqGemvA8GroupedArgs = @ptrCast(@alignCast(&mock.launches.items[8].args_buf));
    try std.testing.expectEqual(@as(u32, 1), ga2.x_is_pid);

    // 5. cpuBuildMoeUniqueGroups splits >8 hits per expert cleanly into multiple chunks
    var rids_10: [10]u32 = @splat(3);
    rids_10[9] = 7;
    var grps: [8]abi.Hix2MoeUniqueGroup = undefined;
    const n_g = cpuBuildMoeUniqueGroups(&rids_10, 5, 2, 16, &grps);
    try std.testing.expectEqual(@as(u32, 3), n_g);
    try std.testing.expectEqual(@as(u32, 3), grps[0].eid);
    try std.testing.expectEqual(@as(u32, 8), grps[0].count);
    try std.testing.expectEqual(@as(u32, 3), grps[1].eid);
    try std.testing.expectEqual(@as(u32, 1), grps[1].count);
    try std.testing.expectEqual(@as(u8, 8), grps[1].out_pid[0]);
    try std.testing.expectEqual(@as(u32, 7), grps[2].eid);
    try std.testing.expectEqual(@as(u32, 1), grps[2].count);
    try std.testing.expectEqual(@as(u8, 4), grps[2].xrow[0]);

    // 6. cpuSoftcapSwigluF16 clamps large gate/up via tanh softcaps (4.0, 25.0)
    const gu_in = [_]u16{
        @bitCast(@as(f16, 100.0)), @bitCast(@as(f16, 100.0)),
    };
    var sw_out: [1]u16 = undefined;
    cpuSoftcapSwigluF16(&gu_in, &sw_out, 1, 1, cfg.mlp_gate_softcap, cfg.mlp_up_softcap);
    try std.testing.expectApproxEqAbs(@as(f32, 100.0), @as(f32, @floatCast(@as(f16, @bitCast(sw_out[0])))), 0.2);

    // 7. cpuBuildMoeUniqueGroups skips HIX2_MOE_SKIP_EID cleanly (paged wave masks)
    var rids_skip = [_]u32{ 2, abi.HIX2_MOE_SKIP_EID, 2, abi.HIX2_MOE_SKIP_EID };
    var grps_skip: [4]abi.Hix2MoeUniqueGroup = undefined;
    const n_skip = cpuBuildMoeUniqueGroups(&rids_skip, 2, 2, 16, &grps_skip);
    try std.testing.expectEqual(@as(u32, 1), n_skip);
    try std.testing.expectEqual(@as(u32, 2), grps_skip[0].eid);
    try std.testing.expectEqual(@as(u32, 2), grps_skip[0].count);
    try std.testing.expectEqual(@as(u8, 0), grps_skip[0].out_pid[0]);
    try std.testing.expectEqual(@as(u8, 2), grps_skip[0].out_pid[1]);

    // 8. Reject mixed per-expert activation transforms in both prefill & grouped dispatch
    var bad_act_meta = lay_meta;
    bad_act_meta.w1_or_w13.same_act_quant = false;
    try std.testing.expectError(
        error.UnsupportedMixedExpertActTransform,
        dispatchMoePrefill(dev, q, &fk, swiglu_k, sort_k, bad_act_meta, 0xD100, 0xD300, 0xD200, 0xE000, 0xE100, msc, 4, 2, 2304, 576, 16, true, .{ .barrier = true, .flush_doorbell = false }),
    );
    try std.testing.expectError(
        error.UnsupportedMixedExpertActTransform,
        dispatchMoeGrouped(dev, q, &fk, build_grp_k, swiglu_k, bad_act_meta, 0xD100, 0xD300, 0xD200, 0xE000, 0xE100, msc, 4, 2, 2304, 576, 16, false),
    );

    // 9. Reject mixed split W3 codes in grouped MoE dispatch
    var bad_w3_meta = lay_meta;
    bad_w3_meta.w3 = .{ .uniform_code = abi.HIX2_FITQ_CODE_FQ4, .mixed_codes = true };
    try std.testing.expectError(
        error.UnsupportedMixedExpertCodes,
        dispatchMoeGrouped(dev, q, &fk, build_grp_k, swiglu_k, bad_w3_meta, 0xD100, 0xD300, 0xD200, 0xE000, 0xE100, msc, 4, 2, 2304, 576, 16, false),
    );

    // 10. Independent split W3 unrotation when w1.max_rot_out == 1 and w3.max_rot_out > 1
    //     + independent W3 quant_a8 when W3's activation transform differs from W1's
    const w3_ind_meta: LayerExpertMeta = .{
        .layout = .split_w1_w3_w2,
        .w1_or_w13 = .{ .uniform_code = abi.HIX2_FITQ_CODE_FQ4, .max_rot_in = 1, .max_rot_out = 1, .shared_sign_in_va = 0, .shared_rot_in = 1 },
        .w3 = .{ .uniform_code = abi.HIX2_FITQ_CODE_FQ4, .max_rot_in = 128, .max_rot_out = 128, .shared_sign_in_va = 0x32000, .shared_rot_in = 128 },
        .w2 = .{ .uniform_code = abi.HIX2_FITQ_CODE_FQ2P5, .max_rot_in = 128, .max_rot_out = 1, .shared_sign_in_va = 0x31000, .shared_rot_in = 128 },
    };
    mock.launches.clearRetainingCapacity();
    try dispatchMoePrefill(dev, q, &fk, swiglu_k, sort_k, w3_ind_meta, 0xD100, 0xD300, 0xD200, 0xE000, 0xE100, msc, 4, 2, 2304, 576, 16, true, .{ .barrier = true, .flush_doorbell = false });
    // sort(0), q1(1), w1(2), q3(3), w3(4), u3(5), swi(6), q2(7), w2(8)
    try std.testing.expectEqual(@as(usize, 9), mock.launches.items.len);
    try std.testing.expectEqual(@as(u64, 0x1001), mock.launches.items[3].symbol_ptr); // re-quant for w3
    try std.testing.expectEqual(@as(u64, 0x1002), mock.launches.items[5].symbol_ptr); // independent unrot w3
    mock.launches.clearRetainingCapacity();
    try dispatchMoeGrouped(dev, q, &fk, build_grp_k, swiglu_k, w3_ind_meta, 0xD100, 0xD300, 0xD200, 0xE000, 0xE100, msc, 4, 2, 2304, 576, 16, false);
    // grp(0), q1(1), w1(2), q3(3), w3(4), u3(5), swi(6), q2(7), w2(8)
    try std.testing.expectEqual(@as(usize, 9), mock.launches.items.len);
    try std.testing.expectEqual(@as(u64, 0x1001), mock.launches.items[3].symbol_ptr); // re-quant for w3
    try std.testing.expectEqual(@as(u64, 0x1002), mock.launches.items[5].symbol_ptr); // independent unrot w3

    // 11. dispatchMoeGrouped fails closed when pairs > 256 (Hix2MoeUniqueGroup out_pid is u8)
    try std.testing.expectError(
        error.InvalidBatchSize,
        dispatchMoeGrouped(dev, q, &fk, build_grp_k, swiglu_k, lay_meta, 0xD100, 0xD300, 0xD200, 0xE000, 0xE100, msc, 33, 8, 2304, 576, 16, false),
    );

    // 12. hasAnyFitq2DenseDesc catches descriptor-backed w_sink, w_dyn_k, and w_dyn_v
    var desc_mat: Fitq2Mat = .{};
    desc_mat.desc.qdata_va = 0x1234;
    const empty_mat: Fitq2Mat = .{};
    try std.testing.expect(!hasAnyFitq2DenseDesc(empty_mat, empty_mat, empty_mat, empty_mat, empty_mat, empty_mat, empty_mat, null, null));
    try std.testing.expect(hasAnyFitq2DenseDesc(empty_mat, empty_mat, empty_mat, empty_mat, empty_mat, desc_mat, empty_mat, null, null));
    try std.testing.expect(hasAnyFitq2DenseDesc(empty_mat, empty_mat, empty_mat, empty_mat, empty_mat, empty_mat, empty_mat, desc_mat, null));
    try std.testing.expect(hasAnyFitq2DenseDesc(empty_mat, empty_mat, empty_mat, empty_mat, empty_mat, empty_mat, empty_mat, null, desc_mat));
}

test "uploadFitq2MatAsF16 materializes plain8 embeddings and loop message gates to non-zero f16_va" {
    const allocator = std.testing.allocator;
    const io = std.testing.io;

    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();
    const dir_path = try tmp.dir.realPathFileAlloc(io, ".", allocator);
    defer allocator.free(dir_path);

    const cfg_json =
        \\{
        \\  "model_type": "inkling2_loop",
        \\  "quantization_config": {
        \\    "quant_method": "fitq",
        \\    "manifest": "fitq_manifest.json",
        \\    "tile_order": "input_major",
        \\    "version": "2.0"
        \\  },
        \\  "text_config": {
        \\    "hidden_size": 8,
        \\    "num_hidden_layers": 1,
        \\    "n_routed_experts": 1,
        \\    "num_experts_per_tok": 1,
        \\    "num_attention_heads": 1,
        \\    "num_key_value_heads": 1,
        \\    "head_dim": 8,
        \\    "intermediate_size": 8,
        \\    "vocab_size": 4
        \\  }
        \\}
    ;

    var b: TestBuilder = .{ .al = allocator };
    defer b.deinit();
    const rows: usize = 4;
    const cols: usize = 8;
    try b.addPlain8("embed_tokens.weight", "embedding", -1, rows, cols, 132, 0.5); // (132-128)*0.5 = 2.0
    try b.addPlain8("L6.qkv_msg_wd", "layers", 6, rows, cols, 131, 0.25); // (131-128)*0.25 = 0.75
    try b.addExactBf16Val("model.visual.backbone.layers.0.ln_1.weight", "vision", -1, cols, 0, 1.0);
    try b.finish(io, dir_path, cfg_json);

    var opened = try fitq_loader_common.openFitq2ContainerAndConfig(allocator, io, dir_path, .inkling2_loop, true);
    defer opened.c.close();
    const src = Fitq2Source{ .head = &opened.c.head, .c_opt = &opened.c, .dir_path = opened.dir_path };
    try std.testing.expectEqualStrings(
        "model.visual.backbone.layers.0.ln_1.weight",
        try findVisionTensor(opened.c.index(), "vis.L0.ln1_w", "model.visual.backbone.layers.0.ln_1.weight"),
    );

    // readPackSizingFromHead includes decoded FP16 headroom for non-exact dense_msg records
    const sz = readPackSizingFromHead(&opened.c.head, 1);
    const wd_f16_bytes: u64 = rows * cols * @sizeOf(u16);
    try std.testing.expect(sz.replicated_other_bytes >= wd_f16_bytes);

    var mock = MockHal{ .allocator = allocator };
    defer mock.deinitAll();
    const dev = hal.DeviceHAL{ .ctx = &mock, .vtable = &MockHal.vtable };
    var arena = try arena_mod.VramArena.init(dev, 0, 1024 * 1024, .host_pinned);
    defer arena.deinit(dev);
    var sign_cache = SignCache.init(allocator);
    defer sign_cache.deinit();

    const emb_m = try uploadFitq2MatAsF16(allocator, dev, &arena, &src, &sign_cache, "embed_tokens.weight", rows, cols);
    try std.testing.expect(emb_m.f16_va != 0);
    try std.testing.expectEqual(@as(u64, 0), emb_m.desc_va);
    const wd_m = try uploadFitq2MatAsF16(allocator, dev, &arena, &src, &sign_cache, "L6.qkv_msg_wd", rows, cols);
    try std.testing.expect(wd_m.f16_va != 0);
    try std.testing.expectEqual(@as(u64, 0), wd_m.desc_va);

    // Confirm decoded FP16 payload values in arena (2.0 and 0.75)
    var emb_out: [rows * cols]u16 = undefined;
    try arena.copyOut(dev, std.mem.sliceAsBytes(&emb_out), .{ .va = emb_m.f16_va, .offset = @intCast(emb_m.f16_va - arena.buf.va), .size = rows * cols * @sizeOf(u16) });
    try std.testing.expectApproxEqAbs(@as(f32, 2.0), @as(f32, @floatCast(@as(f16, @bitCast(emb_out[0])))), 0.001);
    var wd_out: [rows * cols]u16 = undefined;
    try arena.copyOut(dev, std.mem.sliceAsBytes(&wd_out), .{ .va = wd_m.f16_va, .offset = @intCast(wd_m.f16_va - arena.buf.va), .size = rows * cols * @sizeOf(u16) });
    try std.testing.expectApproxEqAbs(@as(f32, 0.75), @as(f32, @floatCast(@as(f16, @bitCast(wd_out[0])))), 0.001);
}

test "Inkling2Fitq2Pager rejects split W1/W3 merge with distinct sign_in payloads" {
    const allocator = std.testing.allocator;
    const io = std.testing.io;

    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();
    const dir_path = try tmp.dir.realPathFileAlloc(io, ".", allocator);
    defer allocator.free(dir_path);

    const cfg_json =
        \\{
        \\  "model_type": "inkling2_loop",
        \\  "quantization_config": {
        \\    "quant_method": "fitq",
        \\    "manifest": "fitq_manifest.json",
        \\    "tile_order": "input_major",
        \\    "version": "2.0"
        \\  },
        \\  "text_config": {
        \\    "hidden_size": 128,
        \\    "num_hidden_layers": 1,
        \\    "n_routed_experts": 1,
        \\    "num_experts_per_tok": 1,
        \\    "num_attention_heads": 4,
        \\    "num_key_value_heads": 2,
        \\    "head_dim": 32,
        \\    "intermediate_size": 64,
        \\    "vocab_size": 32
        \\  }
        \\}
    ;

    var b: TestBuilder = .{ .al = allocator };
    defer b.deinit();
    try b.addSigns("sig.w1", 128, 128, 0x5A5A3C3C);
    try b.addSigns("sig.w3", 128, 128, 0xA5A5C3C3);
    try b.addSigns("sig.w2", 64, 64, 0x3C3C5A5A);
    try b.addPacked("L0.moe.e0.w1", "experts", 0, .fq4, 64, 128, 128, 32, "sig.w1", 0x33);
    try b.addPacked("L0.moe.e0.w3", "experts", 0, .fq4, 64, 128, 128, 32, "sig.w3", 0x44);
    try b.addPacked("L0.moe.e0.w2", "experts", 0, .fq2p5, 128, 64, 64, 128, "sig.w2", 0x33);
    try b.finish(io, dir_path, cfg_json);

    var opened = try fitq_loader_common.openFitq2ContainerAndConfig(allocator, io, dir_path, .inkling2_loop, true);
    defer opened.c.close();
    const src = Fitq2Source{ .head = &opened.c.head, .c_opt = &opened.c, .dir_path = opened.dir_path };
    const sh1 = try sharding.Inkling2ShardingPlan.initForKernelAbi(4, 2, 64, 32, 1, 0);
    try std.testing.expectError(
        error.IncompatibleSplitW1W3SignIn,
        Inkling2Fitq2Pager.initFromSource(allocator, null, null, &src, &opened.mc, sh1, .{
            .vram_budget_mb = 1,
            .ram_slots_per_layer = 1,
            .min_slots_per_layer = 1,
        }),
    );
}
