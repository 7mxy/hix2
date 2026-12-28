//! Safetensors tensor name mapper and manifest validator for `MiniMax-H3` video DiT (`§10F`).
//! Reuses `src/loader/safetensors.zig` directly.
//!
//! Schema scope: expects the converted `hix2` flat-key safetensors layout (`time_embed.*`,
//! `text_proj.*`, `patch_in.*`, `final_adaln.*`, `patch_out.*`, `blocks.{i}.*` under optional
//! `""`, `"transformer."`, or `"model."` prefixes). Direct loading of raw released `diffusers`
//! `MiniMaxAI/MiniMax-H3` checkpoints (`proj_in`, packed H3 attention/FFN blocks) is not yet
//! implemented and will land as a dedicated checkpoint adapter in a follow-up wave.

const std = @import("std");
const safetensors = @import("../../loader/safetensors.zig");
const config = @import("config.zig");

pub const Error = error{
    MissingRequiredTensor,
    UnsupportedTensorDType,
    TensorShapeMismatch,
    BufferTooSmall,
};

pub const GlobalRole = enum {
    time_embed_fc1_weight,
    time_embed_fc2_weight,
    text_proj_weight,
    patch_in_weight,
    final_adaln_weight,
    patch_out_weight,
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

pub const DEFAULT_PREFIXES = [_][]const u8{ "", "transformer.", "model." };

pub fn formatGlobalName(buf: []u8, prefix: []const u8, role: GlobalRole) Error![]const u8 {
    const suffix = switch (role) {
        .time_embed_fc1_weight => "time_embed.fc1.weight",
        .time_embed_fc2_weight => "time_embed.fc2.weight",
        .text_proj_weight => "text_proj.weight",
        .patch_in_weight => "patch_in.weight",
        .final_adaln_weight => "final_adaln.weight",
        .patch_out_weight => "patch_out.weight",
    };
    return std.fmt.bufPrint(buf, "{s}{s}", .{ prefix, suffix }) catch Error.BufferTooSmall;
}

pub fn formatLayerName(buf: []u8, prefix: []const u8, layer_idx: u32, role: LayerRole) Error![]const u8 {
    const suffix = switch (role) {
        .adaln_weight => "adaln.weight",
        .attn_qkv_weight => "attn.qkv.weight",
        .attn_q_norm_weight => "attn.q_norm.weight",
        .attn_k_norm_weight => "attn.k_norm.weight",
        .attn_out_weight => "attn.out.weight",
        .mlp_in_weight => "mlp.in_proj.weight",
        .mlp_out_weight => "mlp.out_proj.weight",
    };
    return std.fmt.bufPrint(buf, "{s}blocks.{d}.{s}", .{ prefix, layer_idx, suffix }) catch Error.BufferTooSmall;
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
    final_adaln_w: *const safetensors.TensorMeta,
    patch_out_w: *const safetensors.TensorMeta,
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
        .final_adaln_w = try requireTensor(st, try formatGlobalName(&buf, prefix, .final_adaln_weight), 2),
        .patch_out_w = try requireTensor(st, try formatGlobalName(&buf, prefix, .patch_out_weight), 2),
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

pub fn validateManifest(st: *const safetensors.SafetensorsFile, cfg: *const config.MiniMaxH3Config) !ResolvedGlobalTensors {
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
    try checkShape2d(globals.final_adaln_w, 2 * h, h);
    try checkShape2d(globals.patch_out_w, pd, h);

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
