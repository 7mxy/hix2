//! Safetensors tensor name mapper and manifest validator for `ACE-Music-V1-Flash`.
//! Reuses `src/loader/safetensors.zig` directly (zero duplicate header parsing).

const std = @import("std");
const safetensors = @import("../../loader/safetensors.zig");
const config = @import("config.zig");

pub const Error = error{
    MissingRequiredTensor,
    UnsupportedTensorDType,
    TensorShapeMismatch,
    InvalidLayerIndex,
    BufferTooSmall,
};

pub const GlobalRole = enum {
    time_embed_fc1_weight,
    time_embed_fc2_weight,
    text_proj_weight,
    patch_in_weight,
    patch_out_weight,
    final_adaln_weight,
};

pub const LayerRole = enum {
    adaln_weight,
    attn_qkv_weight,
    attn_q_norm_weight,
    attn_k_norm_weight,
    attn_out_weight,
    mlp_in_weight,
    mlp_out_weight,
};

pub const GLOBAL_SUFFIXES = [_]struct { role: GlobalRole, suffix: []const u8 }{
    .{ .role = .time_embed_fc1_weight, .suffix = "time_embed.fc1.weight" },
    .{ .role = .time_embed_fc2_weight, .suffix = "time_embed.fc2.weight" },
    .{ .role = .text_proj_weight, .suffix = "text_proj.weight" },
    .{ .role = .patch_in_weight, .suffix = "patch_in.weight" },
    .{ .role = .patch_out_weight, .suffix = "patch_out.weight" },
    .{ .role = .final_adaln_weight, .suffix = "final_adaln.weight" },
};

pub const LAYER_SUFFIXES = [_]struct { role: LayerRole, suffix: []const u8 }{
    .{ .role = .adaln_weight, .suffix = "adaln.weight" },
    .{ .role = .attn_qkv_weight, .suffix = "attn.qkv.weight" },
    .{ .role = .attn_q_norm_weight, .suffix = "attn.q_norm.weight" },
    .{ .role = .attn_k_norm_weight, .suffix = "attn.k_norm.weight" },
    .{ .role = .attn_out_weight, .suffix = "attn.out.weight" },
    .{ .role = .mlp_in_weight, .suffix = "mlp.in_proj.weight" },
    .{ .role = .mlp_out_weight, .suffix = "mlp.out_proj.weight" },
};

/// Candidate root prefixes observed across Diffusers / native safetensors exports.
pub const DEFAULT_PREFIXES = [_][]const u8{ "", "transformer.", "model." };

pub fn formatGlobalName(buf: []u8, prefix: []const u8, role: GlobalRole) Error![]const u8 {
    for (GLOBAL_SUFFIXES) |entry| {
        if (entry.role == role) {
            return std.fmt.bufPrint(buf, "{s}{s}", .{ prefix, entry.suffix }) catch Error.BufferTooSmall;
        }
    }
    unreachable;
}

pub fn formatLayerName(buf: []u8, prefix: []const u8, layer_idx: u32, role: LayerRole) Error![]const u8 {
    for (LAYER_SUFFIXES) |entry| {
        if (entry.role == role) {
            return std.fmt.bufPrint(buf, "{s}blocks.{d}.{s}", .{ prefix, layer_idx, entry.suffix }) catch Error.BufferTooSmall;
        }
    }
    unreachable;
}

pub fn isSupportedWeightDType(dt: safetensors.DType) bool {
    return switch (dt) {
        .f16, .bf16, .f32, .i8, .f8_e4m3 => true,
        else => false,
    };
}

pub const ResolvedGlobalTensors = struct {
    prefix: []const u8,
    time_embed_fc1_w: *const safetensors.TensorMeta,
    time_embed_fc2_w: *const safetensors.TensorMeta,
    text_proj_w: *const safetensors.TensorMeta,
    patch_in_w: *const safetensors.TensorMeta,
    patch_out_w: *const safetensors.TensorMeta,
    final_adaln_w: *const safetensors.TensorMeta,
};

pub const ResolvedLayerTensors = struct {
    adaln_w: *const safetensors.TensorMeta,
    attn_qkv_w: *const safetensors.TensorMeta,
    attn_q_norm_w: ?*const safetensors.TensorMeta,
    attn_k_norm_w: ?*const safetensors.TensorMeta,
    attn_out_w: *const safetensors.TensorMeta,
    mlp_in_w: *const safetensors.TensorMeta,
    mlp_out_w: *const safetensors.TensorMeta,
};

pub fn detectPrefix(st: *const safetensors.SafetensorsFile) ?[]const u8 {
    var name_buf: [160]u8 = undefined;
    for (DEFAULT_PREFIXES) |prefix| {
        const key = formatGlobalName(&name_buf, prefix, .patch_in_weight) catch continue;
        if (st.getTensor(key) != null) return prefix;
    }
    return null;
}

fn requireTensor(st: *const safetensors.SafetensorsFile, key: []const u8, expected_rank: u8) Error!*const safetensors.TensorMeta {
    const tm = st.getTensor(key) orelse return Error.MissingRequiredTensor;
    if (!isSupportedWeightDType(tm.dtype)) return Error.UnsupportedTensorDType;
    if (tm.ndim != expected_rank) return Error.TensorShapeMismatch;
    return tm;
}

fn checkShape2d(tm: *const safetensors.TensorMeta, out_dim: usize, in_dim: usize) Error!void {
    if (tm.ndim != 2 or tm.shape[0] != out_dim or tm.shape[1] != in_dim) return Error.TensorShapeMismatch;
}

fn checkShape1d(tm: *const safetensors.TensorMeta, dim: usize) Error!void {
    if (tm.ndim != 1 or tm.shape[0] != dim) return Error.TensorShapeMismatch;
}

pub fn resolveGlobal(st: *const safetensors.SafetensorsFile, prefix: []const u8) Error!ResolvedGlobalTensors {
    var buf: [192]u8 = undefined;
    return .{
        .prefix = prefix,
        .time_embed_fc1_w = try requireTensor(st, try formatGlobalName(&buf, prefix, .time_embed_fc1_weight), 2),
        .time_embed_fc2_w = try requireTensor(st, try formatGlobalName(&buf, prefix, .time_embed_fc2_weight), 2),
        .text_proj_w = try requireTensor(st, try formatGlobalName(&buf, prefix, .text_proj_weight), 2),
        .patch_in_w = try requireTensor(st, try formatGlobalName(&buf, prefix, .patch_in_weight), 2),
        .patch_out_w = try requireTensor(st, try formatGlobalName(&buf, prefix, .patch_out_weight), 2),
        .final_adaln_w = try requireTensor(st, try formatGlobalName(&buf, prefix, .final_adaln_weight), 2),
    };
}

pub fn resolveLayer(
    st: *const safetensors.SafetensorsFile,
    prefix: []const u8,
    layer_idx: u32,
    qk_norm_required: bool,
) Error!ResolvedLayerTensors {
    var buf: [192]u8 = undefined;
    const adaln_w = try requireTensor(st, try formatLayerName(&buf, prefix, layer_idx, .adaln_weight), 2);
    const attn_qkv_w = try requireTensor(st, try formatLayerName(&buf, prefix, layer_idx, .attn_qkv_weight), 2);
    const attn_out_w = try requireTensor(st, try formatLayerName(&buf, prefix, layer_idx, .attn_out_weight), 2);
    const mlp_in_w = try requireTensor(st, try formatLayerName(&buf, prefix, layer_idx, .mlp_in_weight), 2);
    const mlp_out_w = try requireTensor(st, try formatLayerName(&buf, prefix, layer_idx, .mlp_out_weight), 2);

    const q_key = try formatLayerName(&buf, prefix, layer_idx, .attn_q_norm_weight);
    const q_norm_w: ?*const safetensors.TensorMeta = if (qk_norm_required)
        try requireTensor(st, q_key, 1)
    else if (st.getTensor(q_key)) |tm| blk: {
        if (!isSupportedWeightDType(tm.dtype)) return Error.UnsupportedTensorDType;
        if (tm.ndim != 1) return Error.TensorShapeMismatch;
        break :blk tm;
    } else null;

    const k_key = try formatLayerName(&buf, prefix, layer_idx, .attn_k_norm_weight);
    const k_norm_w: ?*const safetensors.TensorMeta = if (qk_norm_required)
        try requireTensor(st, k_key, 1)
    else if (st.getTensor(k_key)) |tm| blk: {
        if (!isSupportedWeightDType(tm.dtype)) return Error.UnsupportedTensorDType;
        if (tm.ndim != 1) return Error.TensorShapeMismatch;
        break :blk tm;
    } else null;

    return .{
        .adaln_w = adaln_w,
        .attn_qkv_w = attn_qkv_w,
        .attn_q_norm_w = q_norm_w,
        .attn_k_norm_w = k_norm_w,
        .attn_out_w = attn_out_w,
        .mlp_in_w = mlp_in_w,
        .mlp_out_w = mlp_out_w,
    };
}

/// Validates that an opened `SafetensorsFile` contains every required global and per-layer
/// tensor for `cfg` with compatible dtypes and shapes.
pub fn validateManifest(st: *const safetensors.SafetensorsFile, cfg: *const config.AceMusicConfig) !ResolvedGlobalTensors {
    try cfg.validate();
    const prefix = detectPrefix(st) orelse return Error.MissingRequiredTensor;
    const globals = try resolveGlobal(st, prefix);

    const h: usize = cfg.hidden_size;
    const pd = try cfg.patchDim();
    const mlp_in_dim: usize = if (cfg.mlp_swiglu) 2 * @as(usize, cfg.intermediate_size) else cfg.intermediate_size;

    try checkShape2d(globals.time_embed_fc1_w, h, h);
    try checkShape2d(globals.time_embed_fc2_w, h, h);
    try checkShape2d(globals.text_proj_w, h, cfg.text_embed_dim);
    try checkShape2d(globals.patch_in_w, h, pd);
    try checkShape2d(globals.patch_out_w, pd, h);
    try checkShape2d(globals.final_adaln_w, 2 * h, h);

    for (0..cfg.num_hidden_layers) |l| {
        const layer = try resolveLayer(st, prefix, @intCast(l), cfg.qk_norm);
        try checkShape2d(layer.adaln_w, 6 * h, h);
        try checkShape2d(layer.attn_qkv_w, 3 * h, h);
        if (layer.attn_q_norm_w) |q| try checkShape1d(q, cfg.head_dim);
        if (layer.attn_k_norm_w) |k| try checkShape1d(k, cfg.head_dim);
        try checkShape2d(layer.attn_out_w, h, h);
        try checkShape2d(layer.mlp_in_w, mlp_in_dim, h);
        try checkShape2d(layer.mlp_out_w, h, cfg.intermediate_size);
    }

    return globals;
}

fn buildTestArchive(allocator: std.mem.Allocator, prefix: []const u8, dtype_str: []const u8, include_qk_norm: bool) ![]u8 {
    var header = std.ArrayList(u8).empty;
    defer header.deinit(allocator);
    try header.appendSlice(allocator, "{");

    // Tiny test dims: hidden=4, heads=2, head_dim=2, mlp=8, patch_dim=4, text_dim=4, layers=1
    const addEntry = struct {
        fn push(list: *std.ArrayList(u8), alloc: std.mem.Allocator, first: *bool, key: []const u8, dt: []const u8, shape: []const u8, off: *usize, nbytes: usize) !void {
            if (!first.*) try list.appendSlice(alloc, ",");
            first.* = false;
            const item = try std.fmt.allocPrint(alloc, "\"{s}\":{{\"dtype\":\"{s}\",\"shape\":{s},\"data_offsets\":[{d},{d}]}}", .{ key, dt, shape, off.*, off.* + nbytes });
            defer alloc.free(item);
            try list.appendSlice(alloc, item);
            off.* += nbytes;
        }
    }.push;

    var first = true;
    var off: usize = 0;
    const elem_b: usize = if (std.mem.eql(u8, dtype_str, "F32")) 4 else 2;
    var name_buf: [160]u8 = undefined;

    try addEntry(&header, allocator, &first, try formatGlobalName(&name_buf, prefix, .time_embed_fc1_weight), dtype_str, "[4,4]", &off, 16 * elem_b);
    try addEntry(&header, allocator, &first, try formatGlobalName(&name_buf, prefix, .time_embed_fc2_weight), dtype_str, "[4,4]", &off, 16 * elem_b);
    try addEntry(&header, allocator, &first, try formatGlobalName(&name_buf, prefix, .text_proj_weight), dtype_str, "[4,4]", &off, 16 * elem_b);
    try addEntry(&header, allocator, &first, try formatGlobalName(&name_buf, prefix, .patch_in_weight), dtype_str, "[4,4]", &off, 16 * elem_b);
    try addEntry(&header, allocator, &first, try formatGlobalName(&name_buf, prefix, .patch_out_weight), dtype_str, "[4,4]", &off, 16 * elem_b);
    try addEntry(&header, allocator, &first, try formatGlobalName(&name_buf, prefix, .final_adaln_weight), dtype_str, "[8,4]", &off, 32 * elem_b);

    try addEntry(&header, allocator, &first, try formatLayerName(&name_buf, prefix, 0, .adaln_weight), dtype_str, "[24,4]", &off, 96 * elem_b);
    try addEntry(&header, allocator, &first, try formatLayerName(&name_buf, prefix, 0, .attn_qkv_weight), dtype_str, "[12,4]", &off, 48 * elem_b);
    if (include_qk_norm) {
        try addEntry(&header, allocator, &first, try formatLayerName(&name_buf, prefix, 0, .attn_q_norm_weight), dtype_str, "[2]", &off, 2 * elem_b);
        try addEntry(&header, allocator, &first, try formatLayerName(&name_buf, prefix, 0, .attn_k_norm_weight), dtype_str, "[2]", &off, 2 * elem_b);
    }
    try addEntry(&header, allocator, &first, try formatLayerName(&name_buf, prefix, 0, .attn_out_weight), dtype_str, "[4,4]", &off, 16 * elem_b);
    try addEntry(&header, allocator, &first, try formatLayerName(&name_buf, prefix, 0, .mlp_in_weight), dtype_str, "[16,4]", &off, 64 * elem_b);
    try addEntry(&header, allocator, &first, try formatLayerName(&name_buf, prefix, 0, .mlp_out_weight), dtype_str, "[4,8]", &off, 32 * elem_b);
    try header.appendSlice(allocator, "}");

    var out = std.ArrayList(u8).empty;
    errdefer out.deinit(allocator);
    var len_bytes: [8]u8 = undefined;
    std.mem.writeInt(u64, &len_bytes, header.items.len, .little);
    try out.appendSlice(allocator, &len_bytes);
    try out.appendSlice(allocator, header.items);
    try out.appendNTimes(allocator, 0, off);
    return out.toOwnedSlice(allocator);
}

test "validateManifest accepts bare and prefixed safetensors archives" {
    const allocator = std.testing.allocator;
    const cfg = config.AceMusicConfig{
        .latent_dim = 2,
        .patch_size = 2,
        .hidden_size = 4,
        .num_hidden_layers = 1,
        .num_attention_heads = 2,
        .head_dim = 2,
        .intermediate_size = 8,
        .text_embed_dim = 4,
        .qk_norm = true,
        .mlp_swiglu = true,
    };

    inline for (.{ "", "transformer." }) |prefix| {
        const bytes = try buildTestArchive(allocator, prefix, "F16", true);
        defer allocator.free(bytes);
        var st = try safetensors.SafetensorsFile.fromSlice(allocator, bytes);
        defer st.deinit();

        const globals = try validateManifest(&st, &cfg);
        try std.testing.expectEqualStrings(prefix, globals.prefix);
        const layer = try resolveLayer(&st, prefix, 0, true);
        try std.testing.expect(layer.attn_q_norm_w != null);
        try std.testing.expectEqual(safetensors.DType.f16, layer.attn_qkv_w.dtype);
    }
}

test "validateManifest fails closed on missing QK norm or unsupported dtype" {
    const allocator = std.testing.allocator;
    const cfg = config.AceMusicConfig{
        .latent_dim = 2,
        .patch_size = 2,
        .hidden_size = 4,
        .num_hidden_layers = 1,
        .num_attention_heads = 2,
        .head_dim = 2,
        .intermediate_size = 8,
        .text_embed_dim = 4,
        .qk_norm = true,
        .mlp_swiglu = true,
    };

    const missing_qk = try buildTestArchive(allocator, "model.", "F16", false);
    defer allocator.free(missing_qk);
    var st_missing = try safetensors.SafetensorsFile.fromSlice(allocator, missing_qk);
    defer st_missing.deinit();
    try std.testing.expectError(Error.MissingRequiredTensor, validateManifest(&st_missing, &cfg));

    const bad_dt = try buildTestArchive(allocator, "", "BOOL", true);
    defer allocator.free(bad_dt);
    var st_dt = try safetensors.SafetensorsFile.fromSlice(allocator, bad_dt);
    defer st_dt.deinit();
    try std.testing.expectError(Error.UnsupportedTensorDType, validateManifest(&st_dt, &cfg));
}
