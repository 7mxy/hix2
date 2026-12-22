const std = @import("std");
const util = @import("util");
const st_port = @import("../../loader/safetensors_portable.zig");
const cfg_mod = @import("config.zig");

pub const LayerWeights = struct {
    attn_norm_w: ?[]f32 = null, // [hidden_size] (null on layer 0)
    attn_norm_b: ?[]f32 = null,
    wqkv_w: []f32 = &.{}, // [3 * hidden_size, hidden_size]
    wqkv_b: ?[]f32 = null,
    wo_w: []f32 = &.{}, // [hidden_size, hidden_size]
    wo_b: ?[]f32 = null,
    mlp_norm_w: []f32 = &.{}, // [hidden_size]
    mlp_norm_b: ?[]f32 = null,
    wi_w: []f32 = &.{}, // [2 * intermediate_size, hidden_size]
    wi_b: ?[]f32 = null,
    wo_mlp_w: []f32 = &.{}, // [hidden_size, intermediate_size]
    wo_mlp_b: ?[]f32 = null,

    pub fn deinit(self: *LayerWeights, allocator: std.mem.Allocator) void {
        if (self.attn_norm_w) |s| allocator.free(s);
        if (self.attn_norm_b) |s| allocator.free(s);
        if (self.wqkv_w.len > 0) allocator.free(self.wqkv_w);
        if (self.wqkv_b) |s| allocator.free(s);
        if (self.wo_w.len > 0) allocator.free(self.wo_w);
        if (self.wo_b) |s| allocator.free(s);
        if (self.mlp_norm_w.len > 0) allocator.free(self.mlp_norm_w);
        if (self.mlp_norm_b) |s| allocator.free(s);
        if (self.wi_w.len > 0) allocator.free(self.wi_w);
        if (self.wi_b) |s| allocator.free(s);
        if (self.wo_mlp_w.len > 0) allocator.free(self.wo_mlp_w);
        if (self.wo_mlp_b) |s| allocator.free(s);
        self.* = .{};
    }
};

pub const ModernBertWeights = struct {
    allocator: std.mem.Allocator,
    tok_embeddings: []f32 = &.{}, // [vocab_size, hidden_size]
    emb_norm_w: []f32 = &.{}, // [hidden_size]
    emb_norm_b: ?[]f32 = null,
    layers: []LayerWeights = &.{},
    final_norm_w: []f32 = &.{}, // [hidden_size]
    final_norm_b: ?[]f32 = null,
    head_dense_w: []f32 = &.{}, // [hidden_size, hidden_size]
    head_dense_b: ?[]f32 = null,
    head_norm_w: []f32 = &.{}, // [hidden_size]
    head_norm_b: ?[]f32 = null,
    classifier_w: []f32 = &.{}, // [num_labels, hidden_size]
    classifier_b: ?[]f32 = null,

    pub fn deinit(self: *ModernBertWeights) void {
        if (self.tok_embeddings.len > 0) self.allocator.free(self.tok_embeddings);
        if (self.emb_norm_w.len > 0) self.allocator.free(self.emb_norm_w);
        if (self.emb_norm_b) |s| self.allocator.free(s);
        for (self.layers) |*lw| lw.deinit(self.allocator);
        if (self.layers.len > 0) self.allocator.free(self.layers);
        if (self.final_norm_w.len > 0) self.allocator.free(self.final_norm_w);
        if (self.final_norm_b) |s| self.allocator.free(s);
        if (self.head_dense_w.len > 0) self.allocator.free(self.head_dense_w);
        if (self.head_dense_b) |s| self.allocator.free(s);
        if (self.head_norm_w.len > 0) self.allocator.free(self.head_norm_w);
        if (self.head_norm_b) |s| self.allocator.free(s);
        if (self.classifier_w.len > 0) self.allocator.free(self.classifier_w);
        if (self.classifier_b) |s| self.allocator.free(s);
        self.* = .{ .allocator = self.allocator };
    }
};

const ShardSet = struct {
    allocator: std.mem.Allocator,
    files: []st_port.SafetensorsFile,
    key_to_file: std.StringHashMap(usize),
    owned_keys: std.ArrayList([]u8),

    fn openDir(allocator: std.mem.Allocator, io: std.Io, dir_path: []const u8) !ShardSet {
        const trimmed = std.mem.trimEnd(u8, dir_path, "/");
        const index_path = try std.fmt.allocPrint(allocator, "{s}/model.safetensors.index.json", .{trimmed});
        defer allocator.free(index_path);

        if (std.Io.Dir.cwd().readFileAlloc(io, index_path, allocator, .limited(32 * 1024 * 1024))) |idx_bytes| {
            defer allocator.free(idx_bytes);
            const parsed = try std.json.parseFromSlice(std.json.Value, allocator, idx_bytes, .{});
            defer parsed.deinit();
            if (parsed.value != .object) return error.InvalidSafetensorsIndex;
            const wm = parsed.value.object.get("weight_map") orelse return error.InvalidSafetensorsIndex;
            if (wm != .object) return error.InvalidSafetensorsIndex;

            var shard_map = std.StringHashMap(usize).init(allocator);
            defer shard_map.deinit();
            var files_list = std.ArrayList(st_port.SafetensorsFile).empty;
            errdefer {
                for (files_list.items) |*sf| sf.deinit();
                files_list.deinit(allocator);
            }
            var key_to_file = std.StringHashMap(usize).init(allocator);
            errdefer key_to_file.deinit();
            var owned_keys = std.ArrayList([]u8).empty;
            errdefer {
                for (owned_keys.items) |k| allocator.free(k);
                owned_keys.deinit(allocator);
            }

            var it = wm.object.iterator();
            while (it.next()) |entry| {
                if (entry.value_ptr.* != .string) return error.InvalidSafetensorsIndex;
                const rel = entry.value_ptr.*.string;
                const f_idx = if (shard_map.get(rel)) |ex| ex else blk: {
                    const shard_path = try std.fmt.allocPrint(allocator, "{s}/{s}", .{ trimmed, rel });
                    defer allocator.free(shard_path);
                    const sf = try st_port.SafetensorsFile.open(allocator, io, shard_path);
                    const idx = files_list.items.len;
                    try files_list.append(allocator, sf);
                    try shard_map.put(rel, idx);
                    break :blk idx;
                };
                const k_dup = try allocator.dupe(u8, entry.key_ptr.*);
                try owned_keys.append(allocator, k_dup);
                try key_to_file.put(k_dup, f_idx);
            }
            return .{
                .allocator = allocator,
                .files = try files_list.toOwnedSlice(allocator),
                .key_to_file = key_to_file,
                .owned_keys = owned_keys,
            };
        } else |_| {}

        const single_path = try std.fmt.allocPrint(allocator, "{s}/model.safetensors", .{trimmed});
        defer allocator.free(single_path);
        var sf = try st_port.SafetensorsFile.open(allocator, io, single_path);
        errdefer sf.deinit();
        const files = try allocator.alloc(st_port.SafetensorsFile, 1);
        files[0] = sf;
        errdefer allocator.free(files);

        var key_to_file = std.StringHashMap(usize).init(allocator);
        errdefer key_to_file.deinit();
        var owned_keys = std.ArrayList([]u8).empty;
        errdefer {
            for (owned_keys.items) |k| allocator.free(k);
            owned_keys.deinit(allocator);
        }
        for (sf.tensors) |tm| {
            const k_dup = try allocator.dupe(u8, tm.name);
            try owned_keys.append(allocator, k_dup);
            try key_to_file.put(k_dup, 0);
        }
        return .{
            .allocator = allocator,
            .files = files,
            .key_to_file = key_to_file,
            .owned_keys = owned_keys,
        };
    }

    fn deinit(self: *ShardSet) void {
        self.key_to_file.deinit();
        for (self.owned_keys.items) |k| self.allocator.free(k);
        self.owned_keys.deinit(self.allocator);
        for (self.files) |*sf| sf.deinit();
        self.allocator.free(self.files);
    }

    fn find(self: *const ShardSet, name: []const u8) ?struct { meta: *const st_port.TensorMeta, bytes: []const u8 } {
        const f_idx = self.key_to_file.get(name) orelse return null;
        const sf = &self.files[f_idx];
        const meta = sf.get(name) orelse return null;
        return .{ .meta = meta, .bytes = sf.data(meta) };
    }
};

fn decodeTensorToF32(
    allocator: std.mem.Allocator,
    meta: *const st_port.TensorMeta,
    raw_bytes: []const u8,
    expected_shape: []const usize,
) ![]f32 {
    if (meta.ndim != expected_shape.len) return error.UnexpectedTensorShape;
    var expected_numel: usize = 1;
    for (expected_shape, 0..) |d, i| {
        if (meta.shape[i] != d) return error.UnexpectedTensorShape;
        expected_numel *= d;
    }
    const want_bytes = expected_numel * meta.dtype.byteSize();
    if (raw_bytes.len != want_bytes) return error.UnexpectedTensorSize;

    const out = try allocator.alloc(f32, expected_numel);
    errdefer allocator.free(out);

    switch (meta.dtype) {
        .f32 => {
            for (0..expected_numel) |i| {
                const bits = std.mem.readInt(u32, raw_bytes[i * 4 ..][0..4], .little);
                out[i] = @bitCast(bits);
            }
        },
        .f16 => {
            for (0..expected_numel) |i| {
                const bits = std.mem.readInt(u16, raw_bytes[i * 2 ..][0..2], .little);
                out[i] = util.common.f16BitsToF32(bits);
            }
        },
        .bf16 => {
            for (0..expected_numel) |i| {
                const bits = std.mem.readInt(u16, raw_bytes[i * 2 ..][0..2], .little);
                out[i] = util.common.bf16BitsToF32(bits);
            }
        },
        else => return error.UnsupportedTensorDType,
    }
    return out;
}

fn loadOptionalTensor(
    allocator: std.mem.Allocator,
    shards: *const ShardSet,
    candidates: []const []const u8,
    expected_shape: []const usize,
) !?[]f32 {
    for (candidates) |name| {
        if (shards.find(name)) |hit| {
            return try decodeTensorToF32(allocator, hit.meta, hit.bytes, expected_shape);
        }
    }
    return null;
}

fn loadRequiredTensor(
    allocator: std.mem.Allocator,
    shards: *const ShardSet,
    candidates: []const []const u8,
    expected_shape: []const usize,
) ![]f32 {
    return (try loadOptionalTensor(allocator, shards, candidates, expected_shape)) orelse error.MissingTensor;
}

pub fn loadFromDir(
    allocator: std.mem.Allocator,
    io: std.Io,
    dir_path: []const u8,
    cfg: *const cfg_mod.ModernBertConfig,
) !ModernBertWeights {
    try cfg.validate();

    var shards = try ShardSet.openDir(allocator, io, dir_path);
    defer shards.deinit();

    const h: usize = cfg.hidden_size;
    const inter: usize = cfg.intermediate_size;
    const vocab: usize = cfg.vocab_size;
    const labels: usize = cfg.num_labels;

    var w = ModernBertWeights{ .allocator = allocator };
    errdefer w.deinit();

    w.tok_embeddings = try loadRequiredTensor(allocator, &shards, &.{
        "model.embeddings.tok_embeddings.weight",
        "embeddings.tok_embeddings.weight",
    }, &.{ vocab, h });
    w.emb_norm_w = try loadRequiredTensor(allocator, &shards, &.{
        "model.embeddings.norm.weight",
        "embeddings.norm.weight",
    }, &.{h});
    w.emb_norm_b = try loadOptionalTensor(allocator, &shards, &.{
        "model.embeddings.norm.bias",
        "embeddings.norm.bias",
    }, &.{h});

    w.layers = try allocator.alloc(LayerWeights, cfg.num_hidden_layers);
    @memset(w.layers, .{});

    var name_buf_a: [160]u8 = undefined;
    var name_buf_b: [160]u8 = undefined;
    for (0..cfg.num_hidden_layers) |li| {
        const lw = &w.layers[li];

        const an_w_a = try std.fmt.bufPrint(&name_buf_a, "model.layers.{d}.attn_norm.weight", .{li});
        const an_w_b = try std.fmt.bufPrint(&name_buf_b, "layers.{d}.attn_norm.weight", .{li});
        lw.attn_norm_w = try loadOptionalTensor(allocator, &shards, &.{ an_w_a, an_w_b }, &.{h});
        if (li > 0 and lw.attn_norm_w == null) return error.MissingTensor;

        const an_b_a = try std.fmt.bufPrint(&name_buf_a, "model.layers.{d}.attn_norm.bias", .{li});
        const an_b_b = try std.fmt.bufPrint(&name_buf_b, "layers.{d}.attn_norm.bias", .{li});
        lw.attn_norm_b = try loadOptionalTensor(allocator, &shards, &.{ an_b_a, an_b_b }, &.{h});

        const wqkv_w_a = try std.fmt.bufPrint(&name_buf_a, "model.layers.{d}.attn.Wqkv.weight", .{li});
        const wqkv_w_b = try std.fmt.bufPrint(&name_buf_b, "layers.{d}.attn.Wqkv.weight", .{li});
        lw.wqkv_w = try loadRequiredTensor(allocator, &shards, &.{ wqkv_w_a, wqkv_w_b }, &.{ 3 * h, h });

        const wqkv_b_a = try std.fmt.bufPrint(&name_buf_a, "model.layers.{d}.attn.Wqkv.bias", .{li});
        const wqkv_b_b = try std.fmt.bufPrint(&name_buf_b, "layers.{d}.attn.Wqkv.bias", .{li});
        lw.wqkv_b = try loadOptionalTensor(allocator, &shards, &.{ wqkv_b_a, wqkv_b_b }, &.{3 * h});

        const wo_w_a = try std.fmt.bufPrint(&name_buf_a, "model.layers.{d}.attn.Wo.weight", .{li});
        const wo_w_b = try std.fmt.bufPrint(&name_buf_b, "layers.{d}.attn.Wo.weight", .{li});
        lw.wo_w = try loadRequiredTensor(allocator, &shards, &.{ wo_w_a, wo_w_b }, &.{ h, h });

        const wo_b_a = try std.fmt.bufPrint(&name_buf_a, "model.layers.{d}.attn.Wo.bias", .{li});
        const wo_b_b = try std.fmt.bufPrint(&name_buf_b, "layers.{d}.attn.Wo.bias", .{li});
        lw.wo_b = try loadOptionalTensor(allocator, &shards, &.{ wo_b_a, wo_b_b }, &.{h});

        const mn_w_a = try std.fmt.bufPrint(&name_buf_a, "model.layers.{d}.mlp_norm.weight", .{li});
        const mn_w_b = try std.fmt.bufPrint(&name_buf_b, "layers.{d}.mlp_norm.weight", .{li});
        lw.mlp_norm_w = try loadRequiredTensor(allocator, &shards, &.{ mn_w_a, mn_w_b }, &.{h});

        const mn_b_a = try std.fmt.bufPrint(&name_buf_a, "model.layers.{d}.mlp_norm.bias", .{li});
        const mn_b_b = try std.fmt.bufPrint(&name_buf_b, "layers.{d}.mlp_norm.bias", .{li});
        lw.mlp_norm_b = try loadOptionalTensor(allocator, &shards, &.{ mn_b_a, mn_b_b }, &.{h});

        const wi_w_a = try std.fmt.bufPrint(&name_buf_a, "model.layers.{d}.mlp.Wi.weight", .{li});
        const wi_w_b = try std.fmt.bufPrint(&name_buf_b, "layers.{d}.mlp.Wi.weight", .{li});
        lw.wi_w = try loadRequiredTensor(allocator, &shards, &.{ wi_w_a, wi_w_b }, &.{ 2 * inter, h });

        const wi_b_a = try std.fmt.bufPrint(&name_buf_a, "model.layers.{d}.mlp.Wi.bias", .{li});
        const wi_b_b = try std.fmt.bufPrint(&name_buf_b, "layers.{d}.mlp.Wi.bias", .{li});
        lw.wi_b = try loadOptionalTensor(allocator, &shards, &.{ wi_b_a, wi_b_b }, &.{2 * inter});

        const wom_w_a = try std.fmt.bufPrint(&name_buf_a, "model.layers.{d}.mlp.Wo.weight", .{li});
        const wom_w_b = try std.fmt.bufPrint(&name_buf_b, "layers.{d}.mlp.Wo.weight", .{li});
        lw.wo_mlp_w = try loadRequiredTensor(allocator, &shards, &.{ wom_w_a, wom_w_b }, &.{ h, inter });

        const wom_b_a = try std.fmt.bufPrint(&name_buf_a, "model.layers.{d}.mlp.Wo.bias", .{li});
        const wom_b_b = try std.fmt.bufPrint(&name_buf_b, "layers.{d}.mlp.Wo.bias", .{li});
        lw.wo_mlp_b = try loadOptionalTensor(allocator, &shards, &.{ wom_b_a, wom_b_b }, &.{h});
    }

    w.final_norm_w = try loadRequiredTensor(allocator, &shards, &.{
        "model.final_norm.weight",
        "final_norm.weight",
    }, &.{h});
    w.final_norm_b = try loadOptionalTensor(allocator, &shards, &.{
        "model.final_norm.bias",
        "final_norm.bias",
    }, &.{h});

    w.head_dense_w = try loadRequiredTensor(allocator, &shards, &.{"head.dense.weight"}, &.{ h, h });
    w.head_dense_b = try loadOptionalTensor(allocator, &shards, &.{"head.dense.bias"}, &.{h});
    w.head_norm_w = try loadRequiredTensor(allocator, &shards, &.{"head.norm.weight"}, &.{h});
    w.head_norm_b = try loadOptionalTensor(allocator, &shards, &.{"head.norm.bias"}, &.{h});

    w.classifier_w = try loadRequiredTensor(allocator, &shards, &.{"classifier.weight"}, &.{ labels, h });
    w.classifier_b = try loadOptionalTensor(allocator, &shards, &.{"classifier.bias"}, &.{labels});

    return w;
}
