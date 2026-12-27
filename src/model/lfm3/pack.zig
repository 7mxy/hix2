//! LFM3-Omni-2B checkpoint -> `.hix2pack`.
//!
//! The model is shipped unquantized (BF16). The pack keeps every HF tensor under its original
//! name (the runner indexes by those names, so there is no second key map to maintain) and
//! converts BF16 -> FP16, the gfx1030 compute dtype. F32 tensors (the codec iSTFT window) stay
//! F32. The audio codec lives in `audio_tokenizer/model.safetensors` and is stored in the same
//! pack under the `audio_tokenizer.` prefix.
const std = @import("std");
const util = @import("util");
const st = @import("../../loader/safetensors.zig");
const hix2pack = @import("../../loader/hix2pack.zig");
const st_dir = @import("../../loader/safetensors_dir.zig");
const model_config = @import("../../loader/model_config.zig");
const model_pack = @import("../pack.zig");
const hi4_dequant = @import("../../loader/hi4_dequant.zig");
const cfgm = @import("config.zig");

pub const CODEC_PREFIX = "audio_tokenizer.";

/// Largest finite FP16 magnitude. A BF16 weight above this would become +/-inf.
const F16_MAX: f32 = 65504.0;

const ItemKind = enum { tensor, sumq, hi4_v2_meta };

const Item = struct {
    dir: *st_dir.SafetensorsDir,
    prefix: []const u8,
    /// Original tensor key for `.tensor`; the weight prefix for `.hi4`.
    key: []const u8,
    name: []const u8,
    kind: ItemKind,
    rows: usize = 0,
    cols: usize = 0,
    group: usize = 0,
    escape_sumq: bool = false,
    meta_v2: [4]u32 = .{ 0, 0, 0, 0 },
};

fn isAllowedHi4Group(quant_version: u32, group: usize) bool {
    return if (quant_version == 2) (group == 32 or group == 128) else (group == 16 or group == 32);
}

fn inferHi4Group(
    allocator: std.mem.Allocator,
    dir: *st_dir.SafetensorsDir,
    base: []const u8,
    rows: usize,
    cols: usize,
    default_group: usize,
    quant_version: u32,
) !usize {
    const gs_key = try std.fmt.allocPrint(allocator, "{s}.hi4_group_scale", .{base});
    defer allocator.free(gs_key);
    if (try dir.getTensor(gs_key)) |gs| {
        const gshape = gs.meta.shapeSlice();
        if (gshape.len != 2 or gshape[0] != rows or gshape[1] == 0 or (cols % gshape[1]) != 0) {
            return error.InvalidHi4Tensor;
        }
        const g = cols / gshape[1];
        if (!isAllowedHi4Group(quant_version, g)) return error.InvalidHi4Tensor;
        return g;
    }
    if (!isAllowedHi4Group(quant_version, default_group)) return error.InvalidHi4Tensor;
    return default_group;
}

fn itemName(allocator: std.mem.Allocator, prefix: []const u8, key: []const u8) ![]const u8 {
    return std.fmt.allocPrint(allocator, "{s}{s}", .{ prefix, key });
}

fn addDirItems(
    allocator: std.mem.Allocator,
    list: *std.ArrayList(Item),
    dir: *st_dir.SafetensorsDir,
    prefix: []const u8,
    mc: anytype,
    text_only: bool,
) !void {
    var keys = std.ArrayList([]const u8).empty;
    try collectKeys(allocator, dir, &keys);
    for (keys.items) |k| {
        if (text_only and !cfgm.Lfm3Config.isTextBackboneTensor(k)) continue;
        if (std.mem.indexOf(u8, k, ".hi4_") != null) {
            try list.append(allocator, .{
                .dir = dir,
                .prefix = prefix,
                .key = k,
                .name = try itemName(allocator, prefix, k),
                .kind = .tensor,
            });
            if (std.mem.endsWith(u8, k, ".hi4_weight")) {
                const base = k[0 .. k.len - ".hi4_weight".len];
                const res = (try dir.getTensor(k)) orelse return error.MissingTensor;
                const shape = res.meta.shapeSlice();
                if (shape.len != 2 or shape[1] == 0) return error.InvalidHi4Tensor;
                const cols = shape[1] * 8;
                const group = try inferHi4Group(allocator, dir, base, shape[0], cols, mc.hi4_group_size, mc.quant_version);
                const group_words = group / 8;
                if (shape[1] % group_words != 0) return error.InvalidHi4Tensor;
                try list.append(allocator, .{
                    .dir = dir,
                    .prefix = prefix,
                    .key = base,
                    .name = try std.fmt.allocPrint(allocator, "{s}{s}.hi4_sumq", .{ prefix, base }),
                    .kind = .sumq,
                    .rows = shape[0],
                    .cols = cols,
                    .group = group,
                });
                if (mc.quant_version == 2) {
                    const flags: u32 = (if (mc.hi4_midrise16) @as(u32, 1) else 0) |
                        (if (mc.hi4_use_asym_zp) @as(u32, 2) else 0);
                    try list.append(allocator, .{
                        .dir = dir,
                        .prefix = prefix,
                        .key = base,
                        .name = try std.fmt.allocPrint(allocator, "{s}{s}.hi4_v2_meta", .{ prefix, base }),
                        .kind = .hi4_v2_meta,
                        .group = group,
                        .meta_v2 = .{ 2, flags, mc.hi4_had_block, @intCast(group) },
                    });
                }
            } else if (std.mem.endsWith(u8, k, ".hi4_esc_rows")) {
                if (mc.quant_version == 2) return error.UnsupportedHi4EscRows;
                const base = k[0 .. k.len - ".hi4_esc_rows".len];
                const er = (try dir.getTensor(k)) orelse return error.MissingTensor;
                const ek = try std.fmt.allocPrint(allocator, "{s}.hi4_esc_weight8", .{base});
                const ew = (try dir.getTensor(ek)) orelse return error.MissingTensor;
                const shape = ew.meta.shapeSlice();
                if (shape.len != 2 or shape[1] % mc.hi4_group_size != 0) return error.InvalidHi4Tensor;
                try list.append(allocator, .{
                    .dir = dir,
                    .prefix = prefix,
                    .key = base,
                    .name = try std.fmt.allocPrint(allocator, "{s}{s}.hi4_esc_sumq", .{ prefix, base }),
                    .kind = .sumq,
                    .rows = er.meta.numel(),
                    .cols = shape[1],
                    .group = mc.hi4_group_size,
                    .escape_sumq = true,
                });
            }
            continue;
        }
        try list.append(allocator, .{
            .dir = dir,
            .prefix = prefix,
            .key = k,
            .name = try itemName(allocator, prefix, k),
            .kind = .tensor,
        });
    }
}

fn nibbleSum(word: u32) i32 {
    var s: i32 = 0;
    inline for (0..8) |j| {
        const q: i32 = @intCast((word >> @as(u5, @intCast(j * 4))) & 0xF);
        s += if (q >= 8) q - 16 else q;
    }
    return s;
}

/// Pack-derived zero-point terms: sum of the int4 codes per group.
fn computeSumq(allocator: std.mem.Allocator, item: Item) ![]u8 {
    const suffix = if (item.escape_sumq) ".hi4_esc_weight8" else ".hi4_weight";
    const key = try std.fmt.allocPrint(allocator, "{s}{s}", .{ item.key, suffix });
    defer allocator.free(key);
    const res = (try item.dir.getTensor(key)) orelse return error.MissingTensor;
    const groups = item.cols / item.group;
    if (item.rows * groups == 0) return error.InvalidHi4Tensor;
    const out = try allocator.alloc(u8, item.rows * groups * 4);
    errdefer allocator.free(out);
    if (item.escape_sumq) {
        for (0..item.rows) |r| {
            for (0..groups) |g| {
                var s: i32 = 0;
                const base = r * item.cols + g * item.group;
                for (0..item.group) |j| s += @as(i8, @bitCast(res.bytes[base + j]));
                std.mem.writeInt(i32, out[(r * groups + g) * 4 ..][0..4], s, .little);
            }
        }
    } else {
        const gw = item.group / 8;
        for (0..item.rows) |r| {
            for (0..groups) |g| {
                var s: i32 = 0;
                const base = r * (item.cols / 8) + g * gw;
                for (0..gw) |j| {
                    const word = std.mem.readInt(u32, res.bytes[(base + j) * 4 ..][0..4], .little);
                    s += nibbleSum(word);
                }
                std.mem.writeInt(i32, out[(r * groups + g) * 4 ..][0..4], s, .little);
            }
        }
    }
    return out;
}

/// Fails if converting this BF16 tensor to FP16 would overflow.
pub fn checkBf16FitsF16(bytes: []const u8) !void {
    var i: usize = 0;
    while (i + 1 < bytes.len) : (i += 2) {
        const f = util.common.bf16BitsToF32(std.mem.readInt(u16, bytes[i..][0..2], .little));
        if (std.math.isFinite(f) and @abs(f) > F16_MAX) return error.Bf16OutOfFp16Range;
    }
}

fn outDtype(d: st.DType) !st.DType {
    return switch (d) {
        .bf16, .f16 => .f16,
        .f32 => .f32,
        .f8_e4m3, .i32, .u32, .i8, .u8, .bool_t => d,
        else => error.UnsupportedDType,
    };
}

fn lessStr(_: void, a: []const u8, b: []const u8) bool {
    return std.mem.lessThan(u8, a, b);
}

fn collectKeys(allocator: std.mem.Allocator, dir: *st_dir.SafetensorsDir, out: *std.ArrayList([]const u8)) !void {
    var it = dir.key_to_shard.keyIterator();
    while (it.next()) |k| try out.append(allocator, k.*);
    std.mem.sort([]const u8, out.items[out.items.len - dir.key_to_shard.count() ..], {}, lessStr);
}

fn cstr(allocator: std.mem.Allocator, s: []const u8) ![:0]u8 {
    const z = try allocator.allocSentinel(u8, s.len, 0);
    @memcpy(z, s);
    return z;
}

fn fileExists(allocator: std.mem.Allocator, path: []const u8) bool {
    const z = cstr(allocator, path) catch return false;
    defer allocator.free(z);
    return util.common.accessExistsZ(z.ptr);
}

const Hi4PackStats = struct {
    quantized_layers: usize = 0,
    copied_tensors: usize = 0,
    native_fields: usize = 0,
    sumq_entries: usize = 0,
    weight_fields: usize = 0,
    row_scale_fields: usize = 0,
    group_scale_fields: usize = 0,
    rot_signs_fields: usize = 0,
    weights: u64 = 0,
    qbytes: u64 = 0,
};

fn requireHi4Tensor(
    allocator: std.mem.Allocator,
    dir: *st_dir.SafetensorsDir,
    base: []const u8,
    suffix: []const u8,
    want_dtype: st.DType,
    want_shape: []const usize,
) !void {
    const name = try std.fmt.allocPrint(allocator, "{s}.{s}", .{ base, suffix });
    const res = (try dir.getTensor(name)) orelse return error.MissingHi4Field;
    if (res.meta.dtype != want_dtype) return error.InvalidHi4FieldDType;
    if (!std.mem.eql(usize, res.meta.shapeSlice(), want_shape)) return error.InvalidHi4FieldShape;
}

pub fn validateHi4WeightAlignment(quant_version: u32, cols: usize) !void {
    if (cols == 0 or (cols % 128) != 0) return error.InvalidHi4Tensor;
    // HI4-v2 fused act_prep requires K % 256 == 0 (matches Runner.canUseHi4V2Fused).
    if (quant_version == 2 and (cols % 256) != 0) return error.InvalidHi4Tensor;
}

pub fn validateHi4EscColsForVersion(quant_version: u32, raw: []const u8, cols: usize) !void {
    const max_esc: ?usize = if (quant_version == 2) hi4_dequant.max_v2_esc_cols else null;
    try hi4_dequant.validateEscColsBytes(raw, cols, max_esc);
}

pub fn validateHi4FieldForVersion(quant_version: u32, suffix: []const u8) !void {
    // HI4-v2 fused pipeline does not support escaped rows (matches Runner.canUseHi4V2Fused).
    if (quant_version == 2 and
        (std.mem.eql(u8, suffix, "esc_rows") or
            std.mem.eql(u8, suffix, "esc_weight8") or
            std.mem.eql(u8, suffix, "esc_sumq")))
    {
        return error.UnsupportedHi4EscRows;
    }
}

fn validateHi4Items(
    allocator: std.mem.Allocator,
    items: []const Item,
    mc: anytype,
) !Hi4PackStats {
    var stats = Hi4PackStats{};
    for (items) |item| {
        switch (item.kind) {
            .sumq => stats.sumq_entries += 1,
            .hi4_v2_meta => {},
            .tensor => {
                if (std.mem.indexOf(u8, item.key, ".hi4_") == null) {
                    stats.copied_tensors += 1;
                    continue;
                }
                stats.native_fields += 1;
                const res = (try item.dir.getTensor(item.key)) orelse return error.MissingTensor;
                stats.qbytes += @as(u64, @intCast(res.meta.numel())) *
                    @as(u64, @intCast(res.meta.dtype.byteSize()));
                const pos = std.mem.lastIndexOf(u8, item.key, ".hi4_") orelse return error.InvalidHi4Tensor;
                const base = item.key[0..pos];
                const suffix = item.key[pos + ".hi4_".len ..];
                try validateHi4FieldForVersion(mc.quant_version, suffix);
                if (std.mem.eql(u8, suffix, "weight")) {
                    stats.weight_fields += 1;
                    if (res.meta.ndim != 2 or res.meta.dtype != .i32) return error.InvalidHi4Tensor;
                    const shape = res.meta.shapeSlice();
                    if (shape[0] == 0 or shape[1] == 0) return error.InvalidHi4Tensor;
                    const cols = try std.math.mul(usize, shape[1], 8);
                    const group = try inferHi4Group(allocator, item.dir, base, shape[0], cols, mc.hi4_group_size, mc.quant_version);
                    const group_words = group / 8;
                    if (shape[1] % group_words != 0) return error.InvalidHi4Tensor;
                    try validateHi4WeightAlignment(mc.quant_version, cols);
                    const had_block: usize = if (mc.quant_version == 2) mc.hi4_had_block else 128;
                    if (had_block != 32 and had_block != 64 and had_block != 128) return error.InvalidHi4Tensor;
                    if (mc.hi4_rotation and cols % had_block != 0) return error.InvalidHi4Tensor;

                    const weight_name = try std.fmt.allocPrint(allocator, "{s}.weight", .{base});
                    if ((try item.dir.getTensor(weight_name)) != null) return error.DuplicateHi4WeightTensor;

                    const row_shape = try allocator.alloc(usize, 1);
                    row_shape[0] = shape[0];
                    try requireHi4Tensor(allocator, item.dir, base, "hi4_row_scale", .f16, row_shape);

                    const group_shape = try allocator.alloc(usize, 2);
                    group_shape[0] = shape[0];
                    group_shape[1] = cols / group;
                    try requireHi4Tensor(allocator, item.dir, base, "hi4_group_scale", .f8_e4m3, group_shape);

                    if (mc.hi4_rotation) {
                        const signs_shape = try allocator.alloc(usize, 2);
                        signs_shape[0] = cols / had_block;
                        signs_shape[1] = had_block;
                        try requireHi4Tensor(allocator, item.dir, base, "hi4_rot_signs", .i8, signs_shape);
                    }

                    const esc_cols_name = try std.fmt.allocPrint(allocator, "{s}.hi4_esc_cols", .{base});
                    if (try item.dir.getTensor(esc_cols_name)) |ec| {
                        if (ec.meta.dtype != .i32 or ec.meta.ndim != 1) return error.InvalidHi4EscCols;
                        try validateHi4EscColsForVersion(mc.quant_version, ec.bytes, cols);
                        const n_ec = ec.meta.numel();
                        if (n_ec > 0) {
                            const ecw_shape = try allocator.alloc(usize, 2);
                            ecw_shape[0] = shape[0];
                            ecw_shape[1] = n_ec;
                            try requireHi4Tensor(allocator, item.dir, base, "hi4_esc_col_weight8", .i8, ecw_shape);
                            const ecs_shape = try allocator.alloc(usize, 1);
                            ecs_shape[0] = n_ec;
                            try requireHi4Tensor(allocator, item.dir, base, "hi4_esc_col_scale", .f16, ecs_shape);
                        }
                    }

                    stats.quantized_layers += 1;
                    stats.weights = try std.math.add(
                        u64,
                        stats.weights,
                        try std.math.mul(u64, @intCast(shape[0]), @intCast(cols)),
                    );
                } else if (std.mem.eql(u8, suffix, "row_scale")) {
                    stats.row_scale_fields += 1;
                } else if (std.mem.eql(u8, suffix, "group_scale")) {
                    stats.group_scale_fields += 1;
                } else if (std.mem.eql(u8, suffix, "rot_signs")) {
                    stats.rot_signs_fields += 1;
                }
            },
        }
    }
    return stats;
}

pub fn packLfm3CheckpointAtomic(
    allocator: std.mem.Allocator,
    model_dir: []const u8,
    out_pack_path: []const u8,
    out: anytype,
) !hix2pack.Hix2PackHeader {
    return packLfm3CheckpointAtomicEx(allocator, model_dir, out_pack_path, false, out);
}

pub fn packLfm3CheckpointAtomicEx(
    allocator: std.mem.Allocator,
    model_dir: []const u8,
    out_pack_path: []const u8,
    text_only: bool,
    out: anytype,
) !hix2pack.Hix2PackHeader {
    var arena_state = std.heap.ArenaAllocator.init(allocator);
    defer arena_state.deinit();
    const arena = arena_state.allocator();

    const cfgs = try model_pack.loadModelConfigs(arena, model_dir, true);
    const cfg_bytes = cfgs.cfg_json.?;
    const gen_bytes = cfgs.gen_json;
    const mc = cfgs.mc;
    if (mc.arch != .lfm3_omni and mc.arch != .lfm3_vl and mc.arch != .lfm3) return error.UnsupportedModelArchitecture;
    try mc.validateKernelSupport();

    const tok_path = try std.fmt.allocPrint(arena, "{s}/tokenizer.json", .{model_dir});
    const tok_bytes = try model_config.readSmallFilePosix(arena, tok_path, 64 * 1024 * 1024);
    const cal_path = try std.fmt.allocPrint(arena, "{s}/calibration.json", .{model_dir});
    const cal_bytes = try model_config.readSmallFilePosix(arena, cal_path, 4 * 1024 * 1024);

    var main_dir = try st_dir.SafetensorsDir.open(arena, model_dir);
    defer main_dir.deinit();
    const codec_dir_path = try std.fmt.allocPrint(arena, "{s}/audio_tokenizer", .{model_dir});
    const codec_file = try std.fmt.allocPrint(arena, "{s}/model.safetensors", .{codec_dir_path});
    var codec_dir: ?st_dir.SafetensorsDir = null;
    if (!text_only and fileExists(arena, codec_file)) codec_dir = try st_dir.SafetensorsDir.open(arena, codec_dir_path);
    defer if (codec_dir) |*d| d.deinit();

    // Deterministic order: main items by name, then codec items by name.
    var items = std.ArrayList(Item).empty;
    try addDirItems(arena, &items, &main_dir, "", mc, text_only);
    if (codec_dir) |*cd| try addDirItems(arena, &items, cd, CODEC_PREFIX, mc, false);

    const hi4_stats = try validateHi4Items(arena, items.items, mc);
    const has_hi4_tensors = hi4_stats.native_fields != 0;
    if (mc.quant_format == .hi4_v0) {
        if (!has_hi4_tensors) return error.NoHi4Tensors;
        if (hi4_stats.quantized_layers == 0 or hi4_stats.weights == 0) return error.NoHi4QuantizedLayers;
    } else if (has_hi4_tensors) {
        return error.MissingHi4QuantMethod;
    }

    // Plan + source id (config, then every tensor name/dtype/shape).
    var id_hasher = std.crypto.hash.sha2.Sha256.init(.{});
    id_hasher.update("lfm3v1:");
    id_hasher.update(cfg_bytes);

    var plan = std.ArrayList(hix2pack.PackPlanItem).empty;
    for (items.items) |item| {
        var dt: st.DType = undefined;
        var shape: []const usize = undefined;
        var byte_len: usize = undefined;
        switch (item.kind) {
            .tensor => {
                const res = (try item.dir.getTensor(item.key)) orelse return error.MissingTensor;
                dt = try outDtype(res.meta.dtype);
                shape = try arena.dupe(usize, res.meta.shapeSlice());
                byte_len = res.meta.numel() * dt.byteSize();
            },
            .sumq => {
                if (item.group == 0 or item.cols % item.group != 0) return error.InvalidHi4Tensor;
                dt = .i32;
                shape = try arena.dupe(usize, &.{ item.rows, item.cols / item.group });
                byte_len = item.rows * (item.cols / item.group) * 4;
            },
            .hi4_v2_meta => {
                dt = .u32;
                shape = try arena.dupe(usize, &.{4});
                byte_len = 16;
            },
        }
        try plan.append(arena, .{ .name = item.name, .dtype = dt, .shape = shape, .byte_len = byte_len });
        id_hasher.update(item.name);
        id_hasher.update(&.{@as(u8, @backingInt(dt))});
        for (shape) |d| id_hasher.update(std.mem.asBytes(&@as(u64, d)));
    }
    var src_id: [32]u8 = undefined;
    id_hasher.final(&src_id);

    try plan.append(arena, .{ .name = "meta.config_json", .dtype = .u8, .shape = &.{cfg_bytes.len}, .byte_len = cfg_bytes.len });
    if (gen_bytes) |g| try plan.append(arena, .{ .name = "meta.generation_config_json", .dtype = .u8, .shape = &.{g.len}, .byte_len = g.len });
    if (tok_bytes) |tb| try plan.append(arena, .{ .name = "meta.tokenizer_json", .dtype = .u8, .shape = &.{tb.len}, .byte_len = tb.len });
    if (cal_bytes) |cbytes| try plan.append(arena, .{ .name = "meta.calibration_json", .dtype = .u8, .shape = &.{cbytes.len}, .byte_len = cbytes.len });
    try plan.append(arena, .{ .name = "meta.source_id", .dtype = .u8, .shape = &.{src_id.len}, .byte_len = src_id.len });

    const meta = hix2pack.ModelMeta{
        .hidden_size = mc.hidden_size,
        .num_layers = mc.num_hidden_layers,
        .vocab_size = mc.vocab_size,
        .n_experts = 0,
        .intermediate_size = mc.intermediate_size,
        .flags = hix2pack.PACK_FLAG_ARCH_LFM3,
    };

    const tmp_z = try model_pack.allocTmpPathZ(arena, out_pack_path);

    var sw = try hix2pack.PackStreamWriter.beginExclusive(arena, tmp_z, meta, plan.items);
    var finished = false;
    errdefer if (!finished) {
        util.common.unlinkZ(tmp_z.ptr);
    };
    defer sw.deinit();

    try out.print("[pack-lfm3] {d} weights -> {s}\n", .{ items.items.len, out_pack_path });
    if (has_hi4_tensors) {
        const bpw = 8.0 * @as(f64, @floatFromInt(hi4_stats.qbytes)) /
            @as(f64, @floatFromInt(hi4_stats.weights));
        try out.print(
            "[pack-lfm3] hi4: quant_method=hi4 group={d} rotation={s} quantized_layers={d} copied_tensors={d} native_fields={d} weight={d} row_scale={d} group_scale={d} rot_signs={d} sumq={d} weights={d} bpw={d:.4}\n",
            .{
                mc.hi4_group_size,
                if (mc.hi4_rotation) "had" else "none",
                hi4_stats.quantized_layers,
                hi4_stats.copied_tensors,
                hi4_stats.native_fields,
                hi4_stats.weight_fields,
                hi4_stats.row_scale_fields,
                hi4_stats.group_scale_fields,
                hi4_stats.rot_signs_fields,
                hi4_stats.sumq_entries,
                hi4_stats.weights,
                bpw,
            },
        );
    }
    try out.flush();

    for (items.items) |item| {
        switch (item.kind) {
            .tensor => {
                const res = (try item.dir.getTensor(item.key)) orelse return error.MissingTensor;
                if (res.meta.dtype == .bf16) try checkBf16FitsF16(res.bytes);
                const want = try outDtype(res.meta.dtype);
                const buf = try st_dir.tensorBytesConverted(allocator, res, want);
                defer allocator.free(buf);
                try sw.writeNextEntry(item.name, buf);
            },
            .sumq => {
                const buf = try computeSumq(allocator, item);
                defer allocator.free(buf);
                try sw.writeNextEntry(item.name, buf);
            },
            .hi4_v2_meta => {
                var buf: [16]u8 = undefined;
                inline for (0..4) |i| {
                    std.mem.writeInt(u32, buf[i * 4 ..][0..4], item.meta_v2[i], .little);
                }
                try sw.writeNextEntry(item.name, &buf);
            },
        }
    }
    try sw.writeNextEntry("meta.config_json", cfg_bytes);
    if (gen_bytes) |g| try sw.writeNextEntry("meta.generation_config_json", g);
    if (tok_bytes) |tb| try sw.writeNextEntry("meta.tokenizer_json", tb);
    if (cal_bytes) |cbytes| try sw.writeNextEntry("meta.calibration_json", cbytes);
    try sw.writeNextEntry("meta.source_id", &src_id);

    const hdr = try sw.finish();
    finished = true;
    try model_pack.renameTmpOver(arena, tmp_z, out_pack_path);
    try out.print("[PASS] pack_lfm3_checkpoint ({s}): entries={d} payload={d:.2} GiB\n", .{
        out_pack_path,
        hdr.num_entries,
        @as(f64, @floatFromInt(hdr.payload_bytes)) / (1024.0 * 1024.0 * 1024.0),
    });
    try out.flush();
    return hdr;
}

test "validateHi4WeightAlignment rejects K % 256 != 0 for hi4-v2" {
    try validateHi4WeightAlignment(2, 256);
    try validateHi4WeightAlignment(2, 512);
    try std.testing.expectError(error.InvalidHi4Tensor, validateHi4WeightAlignment(2, 384));
    try std.testing.expectError(error.InvalidHi4Tensor, validateHi4WeightAlignment(2, 128));
    // Legacy v0/v1 continue accepting K % 128 == 0.
    try validateHi4WeightAlignment(0, 384);
    try validateHi4WeightAlignment(1, 384);
    try std.testing.expectError(error.InvalidHi4Tensor, validateHi4WeightAlignment(1, 192));
}

test "validateHi4EscColsForVersion enforces max_v2_esc_cols for hi4-v2 only" {
    var raw17: [17 * 4]u8 = undefined;
    for (0..17) |i| {
        std.mem.writeInt(i32, raw17[i * 4 ..][0..4], @intCast(i * 4), .little);
    }
    try validateHi4EscColsForVersion(2, raw17[0 .. 16 * 4], 512);
    try std.testing.expectError(error.TooManyHi4EscCols, validateHi4EscColsForVersion(2, &raw17, 512));
    // Legacy v0/v1 are not capped at 16 escaped columns.
    try validateHi4EscColsForVersion(0, &raw17, 512);
    try validateHi4EscColsForVersion(1, &raw17, 512);
}

test "validateHi4FieldForVersion rejects esc_rows tensors for hi4-v2 only" {
    inline for (.{ "esc_rows", "esc_weight8", "esc_sumq" }) |suffix| {
        try std.testing.expectError(error.UnsupportedHi4EscRows, validateHi4FieldForVersion(2, suffix));
        try validateHi4FieldForVersion(0, suffix);
        try validateHi4FieldForVersion(1, suffix);
    }
    try validateHi4FieldForVersion(2, "weight");
    try validateHi4FieldForVersion(2, "esc_cols");
}
