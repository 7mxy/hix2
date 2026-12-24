//! DeepSeek-V4.1-Flash-1214 tensor layout, safetensors / `.hix2pack` descriptor
//! resolution, MXFP4/MXFP8 block-scale validation, and rank-sharded Engram geometry.

const std = @import("std");
const hix2pack = @import("../../loader/hix2pack.zig");
const model_config = @import("../../loader/model_config.zig");
const st = @import("../../loader/safetensors.zig");
const mxfp = @import("../../quant/mxfp.zig");
const ds41_cfg = @import("config.zig");

pub const MatrixQuantKind = enum {
    unquantized,
    mxfp4_ue8m0_32,
    mxfp8_ue8m0_32,
    mxfp8_e4m3_16,
    mxfp8_f16_grp,

    pub fn groupSize(self: MatrixQuantKind, cfg_gs: u32) u32 {
        return switch (self) {
            .unquantized => 1,
            .mxfp4_ue8m0_32, .mxfp8_ue8m0_32 => 32,
            .mxfp8_e4m3_16 => 16,
            .mxfp8_f16_grp => if (cfg_gs == 0) 32 else cfg_gs,
        };
    }

    pub fn scaleMode(self: MatrixQuantKind) mxfp.ScaleMode {
        return switch (self) {
            .mxfp4_ue8m0_32, .mxfp8_ue8m0_32 => .ue8m0_32,
            .mxfp8_e4m3_16 => .e4m3_16,
            .mxfp8_f16_grp, .unquantized => .f16_grp,
        };
    }
};

pub const MatrixTensorSpec = struct {
    q_name: []const u8,
    scale_name: ?[]const u8,
    kind: MatrixQuantKind,
    n_rows: usize,
    k_cols: usize,

    pub fn validateShapes(
        self: MatrixTensorSpec,
        q_dtype: st.DType,
        q_bytes: usize,
        scale_dtype: ?st.DType,
        scale_bytes: ?usize,
        cfg_gs: u32,
    ) !void {
        switch (self.kind) {
            .unquantized => {
                if (q_dtype != .f16 and q_dtype != .bf16) return error.InvalidWeightDType;
                if (q_bytes != self.n_rows * self.k_cols * 2) return error.InvalidWeightShape;
            },
            .mxfp4_ue8m0_32 => {
                if ((self.k_cols % 32) != 0) return error.UnalignedQuantK;
                if (q_dtype != .u8) return error.InvalidWeightDType;
                if (q_bytes != self.n_rows * (self.k_cols / 2)) return error.InvalidWeightShape;
                const sdt = scale_dtype orelse return error.MissingQuantScale;
                if (sdt != .u8 and sdt != .f8_e8m0) return error.InvalidScaleDType;
                const sb = scale_bytes orelse return error.MissingQuantScale;
                if (sb != self.n_rows * (self.k_cols / 32)) return error.InvalidScaleShape;
            },
            .mxfp8_ue8m0_32 => {
                if ((self.k_cols % 32) != 0) return error.UnalignedQuantK;
                if (q_dtype != .f8_e4m3 and q_dtype != .u8) return error.InvalidWeightDType;
                if (q_bytes != self.n_rows * self.k_cols) return error.InvalidWeightShape;
                const sdt = scale_dtype orelse return error.MissingQuantScale;
                if (sdt != .u8 and sdt != .f8_e8m0) return error.InvalidScaleDType;
                const sb = scale_bytes orelse return error.MissingQuantScale;
                if (sb != self.n_rows * (self.k_cols / 32)) return error.InvalidScaleShape;
            },
            .mxfp8_e4m3_16 => {
                if ((self.k_cols % 16) != 0) return error.UnalignedQuantK;
                if (q_dtype != .f8_e4m3 and q_dtype != .u8) return error.InvalidWeightDType;
                if (q_bytes != self.n_rows * self.k_cols) return error.InvalidWeightShape;
                const sdt = scale_dtype orelse return error.MissingQuantScale;
                if (sdt != .f8_e4m3 and sdt != .u8) return error.InvalidScaleDType;
                const sb = scale_bytes orelse return error.MissingQuantScale;
                if (sb != self.n_rows * (self.k_cols / 16)) return error.InvalidScaleShape;
            },
            .mxfp8_f16_grp => {
                const gs = self.kind.groupSize(cfg_gs);
                if (gs < 8 or (gs % 8) != 0) return error.UnsupportedQuantGroupSize;
                if ((self.k_cols % 16) != 0 or (self.k_cols % gs) != 0) return error.UnalignedQuantK;
                if (q_dtype != .f8_e4m3 and q_dtype != .u8) return error.InvalidWeightDType;
                if (q_bytes != self.n_rows * self.k_cols) return error.InvalidWeightShape;
                const sdt = scale_dtype orelse return error.MissingQuantScale;
                if (sdt != .f16 and sdt != .u16) return error.InvalidScaleDType;
                const sb = scale_bytes orelse return error.MissingQuantScale;
                if (sb != self.n_rows * (self.k_cols / gs) * 2) return error.InvalidScaleShape;
            },
        }
    }
};

pub const EngramRankSlice = struct {
    layer_idx: u32,
    head_idx: u32,
    row_start: u64,
    row_count: u64,
    row_bytes: u64,
    file_byte_offset: u64,
    byte_len: u64,
};

/// Compute contiguous rank-sharded byte range `[i0, i1)` for a DeepSeek-V4.1 Engram table
/// so multi-GPU TP ranks avoid shared mmap page-lock thrashing during NVMe prefetch.
pub fn computeEngramRankSlice(
    layer_idx: u32,
    head_idx: u32,
    num_rows: u64,
    head_dim: u32,
    elem_bytes: u32,
    tp_rank: u32,
    tp_world: u32,
) !EngramRankSlice {
    if (tp_world == 0 or tp_rank >= tp_world or head_dim == 0 or elem_bytes == 0) {
        return error.InvalidShardGeometry;
    }
    const base_chunk = num_rows / tp_world;
    const rem = num_rows % tp_world;
    const start_row: u64 = @as(u64, tp_rank) * base_chunk + @min(@as(u64, tp_rank), rem);
    const count: u64 = base_chunk + @as(u64, if (tp_rank < rem) 1 else 0);
    const row_b: u64 = @as(u64, head_dim) * @as(u64, elem_bytes);
    return .{
        .layer_idx = layer_idx,
        .head_idx = head_idx,
        .row_start = start_row,
        .row_count = count,
        .row_bytes = row_b,
        .file_byte_offset = start_row * row_b,
        .byte_len = count * row_b,
    };
}

/// Derive `.hix2pack` header flags for DeepSeek-V4.1 MXFP checkpoints.
pub fn packFlagsForConfig(mc: *const model_config.ModelConfig) !u32 {
    if (mc.arch != .deepseek41) return error.UnsupportedModelArchitecture;
    var flags: u32 = hix2pack.PACK_FLAG_ARCH_DEEPSEEK41 | hix2pack.PACK_FLAG_SINGLE_COPY_MOE;
    switch (mc.quant_format) {
        .mxfp4 => flags |= hix2pack.PACK_FLAG_MXFP4,
        .mxfp8 => flags |= hix2pack.PACK_FLAG_MXFP8,
        .mxfp4_mxfp8 => flags |= hix2pack.PACK_FLAG_MXFP4 | hix2pack.PACK_FLAG_MXFP8,
        .none => {},
        else => return error.UnsupportedQuantMethod,
    }
    return flags;
}

/// Classify a checkpoint tensor name cleanly for DeepSeek-V4.1 quant dispatch.
/// Mixed `mxfp4_mxfp8` uses MXFP4 for routed MoE projections and MXFP8 for attention/shared dense.
pub fn classifyLayerMatrixKind(
    mc: *const model_config.ModelConfig,
    tensor_name: []const u8,
) MatrixQuantKind {
    const is_shared = std.mem.indexOf(u8, tensor_name, "shared_expert") != null;
    const is_routed_moe = !is_shared and
        (std.mem.indexOf(u8, tensor_name, ".experts.") != null or
            std.mem.indexOf(u8, tensor_name, "routed_experts") != null);
    return switch (mc.quant_format) {
        .mxfp4 => .mxfp4_ue8m0_32,
        .mxfp8 => .mxfp8_ue8m0_32,
        .mxfp4_mxfp8 => if (is_routed_moe) .mxfp4_ue8m0_32 else .mxfp8_ue8m0_32,
        .trellismx => if (is_routed_moe) .unquantized else .mxfp8_ue8m0_32,
        else => .unquantized,
    };
}

/// Resolve the companion scale tensor name (`*.weight` -> `*.weight_scale_inv` or `*.blocks` -> `*.scales`).
pub fn resolveScaleTensorName(allocator: std.mem.Allocator, q_name: []const u8) ![]u8 {
    if (std.mem.endsWith(u8, q_name, ".blocks")) {
        const stem = q_name[0 .. q_name.len - ".blocks".len];
        return std.fmt.allocPrint(allocator, "{s}.scales", .{stem});
    }
    if (std.mem.endsWith(u8, q_name, "_blocks")) {
        const stem = q_name[0 .. q_name.len - "_blocks".len];
        return std.fmt.allocPrint(allocator, "{s}_scales", .{stem});
    }
    return std.fmt.allocPrint(allocator, "{s}_scale_inv", .{q_name});
}

// ---------------------------------------------------------------------------
// Tests
// ---------------------------------------------------------------------------

test "DeepSeek-V4.1 tensor classification, scale resolution, and shape validation" {
    const mc = ds41_cfg.defaultModelConfig();
    const flags = try packFlagsForConfig(&mc);
    try std.testing.expect((flags & hix2pack.PACK_FLAG_ARCH_DEEPSEEK41) != 0);
    try std.testing.expect((flags & hix2pack.PACK_FLAG_MXFP4) != 0);
    try std.testing.expect((flags & hix2pack.PACK_FLAG_MXFP8) != 0);

    try std.testing.expectEqual(
        MatrixQuantKind.mxfp4_ue8m0_32,
        classifyLayerMatrixKind(&mc, "model.layers.3.mlp.experts.7.down_proj.blocks"),
    );
    try std.testing.expectEqual(
        MatrixQuantKind.mxfp8_ue8m0_32,
        classifyLayerMatrixKind(&mc, "model.layers.3.mlp.shared_expert.down_proj.weight"),
    );
    try std.testing.expectEqual(
        MatrixQuantKind.mxfp8_ue8m0_32,
        classifyLayerMatrixKind(&mc, "model.layers.0.mlp.down_proj.weight"),
    );
    try std.testing.expectEqual(
        MatrixQuantKind.mxfp8_ue8m0_32,
        classifyLayerMatrixKind(&mc, "model.layers.3.self_attn.q_a_proj.weight"),
    );

    const sc1 = try resolveScaleTensorName(std.testing.allocator, "model.layers.3.mlp.experts.7.down_proj.blocks");
    defer std.testing.allocator.free(sc1);
    try std.testing.expectEqualStrings("model.layers.3.mlp.experts.7.down_proj.scales", sc1);

    const sc2 = try resolveScaleTensorName(std.testing.allocator, "model.layers.3.self_attn.q_a_proj.weight");
    defer std.testing.allocator.free(sc2);
    try std.testing.expectEqualStrings("model.layers.3.self_attn.q_a_proj.weight_scale_inv", sc2);

    const spec_fp4: MatrixTensorSpec = .{
        .q_name = "w.blocks",
        .scale_name = "w.scales",
        .kind = .mxfp4_ue8m0_32,
        .n_rows = 128,
        .k_cols = 256,
    };
    try spec_fp4.validateShapes(.u8, 128 * 128, .f8_e8m0, 128 * 8, 32);
    try std.testing.expectError(
        error.InvalidScaleShape,
        spec_fp4.validateShapes(.u8, 128 * 128, .f8_e8m0, 128 * 7, 32),
    );

    const spec_fp8_16: MatrixTensorSpec = .{
        .q_name = "k.weight",
        .scale_name = "k.scale",
        .kind = .mxfp8_e4m3_16,
        .n_rows = 64,
        .k_cols = 128,
    };
    try spec_fp8_16.validateShapes(.f8_e4m3, 64 * 128, .f8_e4m3, 64 * 8, 16);

    const spec_fp8_f16_8: MatrixTensorSpec = .{
        .q_name = "f.weight",
        .scale_name = "f.scale",
        .kind = .mxfp8_f16_grp,
        .n_rows = 64,
        .k_cols = 128,
    };
    try spec_fp8_f16_8.validateShapes(.f8_e4m3, 64 * 128, .f16, 64 * 16 * 2, 8);
    try std.testing.expectError(
        error.UnsupportedQuantGroupSize,
        spec_fp8_f16_8.validateShapes(.f8_e4m3, 64 * 128, .f16, 64 * 16 * 2, 4),
    );
    try std.testing.expectError(
        error.UnsupportedQuantGroupSize,
        spec_fp8_f16_8.validateShapes(.f8_e4m3, 64 * 128, .f16, 64 * 10 * 2, 12),
    );
    const spec_fp8_k24: MatrixTensorSpec = .{
        .q_name = "f24.weight",
        .scale_name = "f24.scale",
        .kind = .mxfp8_f16_grp,
        .n_rows = 16,
        .k_cols = 24,
    };
    try std.testing.expectError(
        error.UnalignedQuantK,
        spec_fp8_k24.validateShapes(.f8_e4m3, 16 * 24, .f16, 16 * 3 * 2, 8),
    );
    try std.testing.expectError(
        error.UnalignedQuantK,
        spec_fp8_k24.validateShapes(.f8_e4m3, 16 * 24, .f16, 16 * 1 * 2, 24),
    );
}

test "DeepSeek-V4.1 rank-sharded Engram slices partition rows disjointly without overlap" {
    const total_rows: u64 = 10_000_003;
    var covered: u64 = 0;
    var prev_end: u64 = 0;
    for (0..4) |r| {
        const s = try computeEngramRankSlice(1, 0, total_rows, 256, 2, @intCast(r), 4);
        try std.testing.expectEqual(prev_end, s.row_start);
        try std.testing.expectEqual(s.row_start * 512, s.file_byte_offset);
        try std.testing.expectEqual(s.row_count * 512, s.byte_len);
        prev_end = s.row_start + s.row_count;
        covered += s.row_count;
    }
    try std.testing.expectEqual(total_rows, covered);
}
