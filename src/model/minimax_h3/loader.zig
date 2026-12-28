//! Safetensors weight loader for `MiniMax-H3` video DiT (`§10F`).
//! Supports F32, F16, and BF16 tensors plus optional linear RGB VAE head (`vae.decoder.proj.{weight,bias}`).
//! Expects the converted `hix2` flat-key schema documented in `tensor_map.zig` (raw released
//! `diffusers` `MiniMaxAI/MiniMax-H3` checkpoints require a follow-up adapter).

const std = @import("std");
const safetensors = @import("../../loader/safetensors.zig");
const dit = @import("../dit/mod.zig");
const config = @import("config.zig");
const tensor_map = @import("tensor_map.zig");
const pipeline = @import("pipeline.zig");

pub const Error = error{
    UnsupportedTensorDType,
    TensorShapeMismatch,
    ByteLengthMismatch,
    NonFiniteWeight,
    InvalidConfig,
    OutOfMemory,
};

pub const LoadedBlockWeights = struct {
    adaln_w: []f32,
    wqkv: []f32,
    q_norm_w: ?[]f32 = null,
    k_norm_w: ?[]f32 = null,
    wo: []f32,
    w_mlp_in: []f32,
    w_mlp_out: []f32,

    pub fn deinit(self: *LoadedBlockWeights, allocator: std.mem.Allocator) void {
        allocator.free(self.adaln_w);
        allocator.free(self.wqkv);
        if (self.q_norm_w) |q| allocator.free(q);
        if (self.k_norm_w) |k| allocator.free(k);
        allocator.free(self.wo);
        allocator.free(self.w_mlp_in);
        allocator.free(self.w_mlp_out);
        self.* = undefined;
    }

    pub fn asDitBlockWeights(self: *const LoadedBlockWeights) dit.block.DitBlockWeights {
        return .{
            .adaln_w = self.adaln_w,
            .wqkv = self.wqkv,
            .q_norm_w = self.q_norm_w,
            .k_norm_w = self.k_norm_w,
            .wo = self.wo,
            .w_mlp_in = self.w_mlp_in,
            .w_mlp_out = self.w_mlp_out,
        };
    }
};

pub const LoadedMiniMaxH3Weights = struct {
    allocator: std.mem.Allocator,
    time_embed_fc1_w: []f32,
    time_embed_fc2_w: []f32,
    text_proj_w: []f32,
    patch_in_w: []f32,
    final_adaln_w: []f32,
    patch_out_w: []f32,
    loaded_blocks: []LoadedBlockWeights,
    dit_blocks: []dit.block.DitBlockWeights,
    /// Optional linear RGB projection `[3, latent_channels]`.
    vae_proj_w: ?[]f32 = null,
    /// Optional linear RGB bias `[3]`.
    vae_proj_b: ?[]f32 = null,

    pub fn deinit(self: *LoadedMiniMaxH3Weights) void {
        const a = self.allocator;
        a.free(self.time_embed_fc1_w);
        a.free(self.time_embed_fc2_w);
        a.free(self.text_proj_w);
        a.free(self.patch_in_w);
        a.free(self.final_adaln_w);
        a.free(self.patch_out_w);
        for (self.loaded_blocks) |*b| b.deinit(a);
        a.free(self.loaded_blocks);
        a.free(self.dit_blocks);
        if (self.vae_proj_w) |w| a.free(w);
        if (self.vae_proj_b) |b| a.free(b);
        self.* = undefined;
    }

    pub fn asWeights(self: *const LoadedMiniMaxH3Weights, cfg: *const config.MiniMaxH3Config) !pipeline.MiniMaxH3Weights {
        const h: usize = cfg.hidden_size;
        const pd = try cfg.patchDim();
        return .{
            .time_mlp = .{
                .fc1 = .{ .in_dim = h, .out_dim = h, .weight = self.time_embed_fc1_w },
                .fc2 = .{ .in_dim = h, .out_dim = h, .weight = self.time_embed_fc2_w },
            },
            .text_proj = .{ .in_dim = cfg.text_embed_dim, .out_dim = h, .weight = self.text_proj_w },
            .patch_in = .{ .in_dim = pd, .out_dim = h, .weight = self.patch_in_w },
            .final_adaln = .{ .in_dim = h, .out_dim = 2 * h, .weight = self.final_adaln_w },
            .patch_out = .{ .in_dim = h, .out_dim = pd, .weight = self.patch_out_w },
            .blocks = self.dit_blocks,
            .vae_proj_w = self.vae_proj_w,
            .vae_proj_b = self.vae_proj_b,
        };
    }
};

pub const LoadedBundle = struct {
    cfg: config.MiniMaxH3Config,
    weights: LoadedMiniMaxH3Weights,

    pub fn deinit(self: *LoadedBundle) void {
        self.weights.deinit();
    }

    pub fn pipelineView(self: *const LoadedBundle) !pipeline.MiniMaxH3Pipeline {
        return pipeline.MiniMaxH3Pipeline.init(self.cfg, try self.weights.asWeights(&self.cfg));
    }
};

pub fn decodeTensorToF32(
    allocator: std.mem.Allocator,
    st: *const safetensors.SafetensorsFile,
    tm: *const safetensors.TensorMeta,
) Error![]f32 {
    const n = tm.numel();
    const expected_bytes = std.math.mul(usize, n, tm.dtype.byteSize()) catch return Error.ByteLengthMismatch;
    const raw = st.tensorBytes(tm);
    if (raw.len != expected_bytes) return Error.ByteLengthMismatch;
    switch (tm.dtype) {
        .f32, .f16, .bf16 => {},
        else => return Error.UnsupportedTensorDType,
    }
    const out = allocator.alloc(f32, n) catch return Error.OutOfMemory;
    errdefer allocator.free(out);
    switch (tm.dtype) {
        .f32 => for (0..n) |i| {
            const v: f32 = @bitCast(std.mem.readInt(u32, raw[i * 4 ..][0..4], .little));
            if (!std.math.isFinite(v)) return Error.NonFiniteWeight;
            out[i] = v;
        },
        .f16 => for (0..n) |i| {
            const h: f16 = @bitCast(std.mem.readInt(u16, raw[i * 2 ..][0..2], .little));
            const v: f32 = @floatCast(h);
            if (!std.math.isFinite(v)) return Error.NonFiniteWeight;
            out[i] = v;
        },
        .bf16 => for (0..n) |i| {
            const bf = std.mem.readInt(u16, raw[i * 2 ..][0..2], .little);
            const v: f32 = @bitCast(@as(u32, bf) << 16);
            if (!std.math.isFinite(v)) return Error.NonFiniteWeight;
            out[i] = v;
        },
        else => unreachable,
    }
    return out;
}

pub fn loadFromSafetensors(
    allocator: std.mem.Allocator,
    st: *const safetensors.SafetensorsFile,
    cfg: *const config.MiniMaxH3Config,
) !LoadedMiniMaxH3Weights {
    const globals = try tensor_map.validateManifest(st, cfg);
    const time_fc1 = try decodeTensorToF32(allocator, st, globals.time_embed_fc1_w);
    errdefer allocator.free(time_fc1);
    const time_fc2 = try decodeTensorToF32(allocator, st, globals.time_embed_fc2_w);
    errdefer allocator.free(time_fc2);
    const text_proj = try decodeTensorToF32(allocator, st, globals.text_proj_w);
    errdefer allocator.free(text_proj);
    const patch_in = try decodeTensorToF32(allocator, st, globals.patch_in_w);
    errdefer allocator.free(patch_in);
    const final_adaln = try decodeTensorToF32(allocator, st, globals.final_adaln_w);
    errdefer allocator.free(final_adaln);
    const patch_out = try decodeTensorToF32(allocator, st, globals.patch_out_w);
    errdefer allocator.free(patch_out);

    const num_layers: usize = cfg.num_hidden_layers;
    const loaded_blocks = try allocator.alloc(LoadedBlockWeights, num_layers);
    var init_n: usize = 0;
    errdefer {
        for (loaded_blocks[0..init_n]) |*b| b.deinit(allocator);
        allocator.free(loaded_blocks);
    }
    const dit_blocks = try allocator.alloc(dit.block.DitBlockWeights, num_layers);
    errdefer allocator.free(dit_blocks);

    for (0..num_layers) |l| {
        const lt = try tensor_map.resolveLayer(st, globals.prefix, @intCast(l), cfg.qk_norm);
        const adaln_w = try decodeTensorToF32(allocator, st, lt.adaln_w);
        errdefer allocator.free(adaln_w);
        const wqkv = try decodeTensorToF32(allocator, st, lt.attn_qkv_w);
        errdefer allocator.free(wqkv);
        const q_norm_w: ?[]f32 = if (lt.attn_q_norm_w) |q| try decodeTensorToF32(allocator, st, q) else null;
        errdefer if (q_norm_w) |q| allocator.free(q);
        const k_norm_w: ?[]f32 = if (lt.attn_k_norm_w) |k| try decodeTensorToF32(allocator, st, k) else null;
        errdefer if (k_norm_w) |k| allocator.free(k);
        const wo = try decodeTensorToF32(allocator, st, lt.attn_out_w);
        errdefer allocator.free(wo);
        const w_mlp_in = try decodeTensorToF32(allocator, st, lt.mlp_in_w);
        errdefer allocator.free(w_mlp_in);
        const w_mlp_out = try decodeTensorToF32(allocator, st, lt.mlp_out_w);

        loaded_blocks[l] = .{
            .adaln_w = adaln_w,
            .wqkv = wqkv,
            .q_norm_w = q_norm_w,
            .k_norm_w = k_norm_w,
            .wo = wo,
            .w_mlp_in = w_mlp_in,
            .w_mlp_out = w_mlp_out,
        };
        dit_blocks[l] = loaded_blocks[l].asDitBlockWeights();
        init_n += 1;
    }

    var w_buf: [192]u8 = undefined;
    const vae_w_key = std.fmt.bufPrint(&w_buf, "{s}vae.decoder.proj.weight", .{globals.prefix}) catch return Error.TensorShapeMismatch;
    var vae_w: ?[]f32 = null;
    var vae_b: ?[]f32 = null;
    errdefer if (vae_w) |w| allocator.free(w);
    if (st.getTensor(vae_w_key)) |wtm| {
        if (wtm.ndim != 2 or wtm.shape[0] != 3 or wtm.shape[1] != cfg.latent_channels) return Error.TensorShapeMismatch;
        vae_w = try decodeTensorToF32(allocator, st, wtm);
        var b_buf: [192]u8 = undefined;
        const vae_b_key = std.fmt.bufPrint(&b_buf, "{s}vae.decoder.proj.bias", .{globals.prefix}) catch return Error.TensorShapeMismatch;
        if (st.getTensor(vae_b_key)) |btm| {
            if (btm.ndim != 1 or btm.shape[0] != 3) return Error.TensorShapeMismatch;
            vae_b = try decodeTensorToF32(allocator, st, btm);
        }
    }

    return .{
        .allocator = allocator,
        .time_embed_fc1_w = time_fc1,
        .time_embed_fc2_w = time_fc2,
        .text_proj_w = text_proj,
        .patch_in_w = patch_in,
        .final_adaln_w = final_adaln,
        .patch_out_w = patch_out,
        .loaded_blocks = loaded_blocks,
        .dit_blocks = dit_blocks,
        .vae_proj_w = vae_w,
        .vae_proj_b = vae_b,
    };
}

pub fn loadConfigAndWeights(allocator: std.mem.Allocator, io: std.Io, model_dir: []const u8) !LoadedBundle {
    const trimmed = std.mem.trimEnd(u8, model_dir, "/");
    const cfg_path = try std.fmt.allocPrint(allocator, "{s}/config.json", .{trimmed});
    defer allocator.free(cfg_path);
    const st_path = try std.fmt.allocPrint(allocator, "{s}/model.safetensors", .{trimmed});
    defer allocator.free(st_path);

    const cfg_bytes = try std.Io.Dir.cwd().readFileAlloc(io, cfg_path, allocator, .limited(4 * 1024 * 1024));
    defer allocator.free(cfg_bytes);
    const cfg = try config.MiniMaxH3Config.parseFromJson(allocator, cfg_bytes);

    var st = try safetensors.SafetensorsFile.open(allocator, st_path);
    defer st.deinit();
    const weights = try loadFromSafetensors(allocator, &st, &cfg);
    return .{ .cfg = cfg, .weights = weights };
}

pub fn textToEmbedAlloc(allocator: std.mem.Allocator, prompt: []const u8, embed_dim: usize) Error![]f32 {
    if (embed_dim == 0) return Error.InvalidConfig;
    const out = allocator.alloc(f32, embed_dim) catch return Error.OutOfMemory;
    @memset(out, 0.0);
    if (prompt.len == 0) return out;
    var hash: u64 = 0xcbf29ce484222325;
    for (prompt, 0..) |b, i| {
        hash ^= @as(u64, b);
        hash *%= 0x100000001b3;
        const slot = (i + @as(usize, @intCast(hash & 0xffff))) % embed_dim;
        const sign: f32 = if ((hash & 0x10000) == 0) 1.0 else -1.0;
        out[slot] += sign * (0.5 + @as(f32, @floatFromInt((hash >> 17) & 0xff)) / 255.0);
    }
    var sq_sum: f64 = 0.0;
    for (out) |v| sq_sum += @as(f64, v) * @as(f64, v);
    if (sq_sum > 0.0) {
        const inv: f32 = @floatCast(1.0 / @sqrt(sq_sum));
        for (out) |*v| v.* *= inv;
    }
    return out;
}

pub fn buildSyntheticSafetensorsAlloc(
    allocator: std.mem.Allocator,
    cfg: *const config.MiniMaxH3Config,
    prefix: []const u8,
    dtype: safetensors.DType,
    include_vae_proj: bool,
    seed: u64,
) ![]u8 {
    var header = std.ArrayList(u8).empty;
    defer header.deinit(allocator);
    var payload = std.ArrayList(u8).empty;
    defer payload.deinit(allocator);
    try header.appendSlice(allocator, "{");

    var rng = std.Random.DefaultPrng.init(seed);
    var first = true;
    const dt_str = switch (dtype) {
        .f32 => "F32",
        .f16 => "F16",
        .bf16 => "BF16",
        else => return Error.UnsupportedTensorDType,
    };

    const add = struct {
        fn push(
            alloc: std.mem.Allocator,
            hdr: *std.ArrayList(u8),
            pay: *std.ArrayList(u8),
            is_first: *bool,
            prng: *std.Random.DefaultPrng,
            key: []const u8,
            dt: safetensors.DType,
            dt_name: []const u8,
            shape: []const usize,
            scale: f32,
        ) !void {
            if (!is_first.*) try hdr.appendSlice(alloc, ",");
            is_first.* = false;
            var numel: usize = 1;
            for (shape) |d| numel *= d;
            const start = pay.items.len;
            const r = prng.random();
            for (0..numel) |_| {
                const v: f32 = (r.float(f32) * 2.0 - 1.0) * scale;
                switch (dt) {
                    .f32 => {
                        var b: [4]u8 = undefined;
                        std.mem.writeInt(u32, &b, @bitCast(v), .little);
                        try pay.appendSlice(alloc, &b);
                    },
                    .f16 => {
                        const h: f16 = @floatCast(v);
                        var b: [2]u8 = undefined;
                        std.mem.writeInt(u16, &b, @bitCast(h), .little);
                        try pay.appendSlice(alloc, &b);
                    },
                    .bf16 => {
                        const bf: u16 = @intCast(@as(u32, @bitCast(v)) >> 16);
                        var b: [2]u8 = undefined;
                        std.mem.writeInt(u16, &b, bf, .little);
                        try pay.appendSlice(alloc, &b);
                    },
                    else => unreachable,
                }
            }
            const end = pay.items.len;
            const shape_str = if (shape.len == 1)
                try std.fmt.allocPrint(alloc, "[{d}]", .{shape[0]})
            else
                try std.fmt.allocPrint(alloc, "[{d},{d}]", .{ shape[0], shape[1] });
            defer alloc.free(shape_str);
            const entry = try std.fmt.allocPrint(
                alloc,
                "\"{s}\":{{\"dtype\":\"{s}\",\"shape\":{s},\"data_offsets\":[{d},{d}]}}",
                .{ key, dt_name, shape_str, start, end },
            );
            defer alloc.free(entry);
            try hdr.appendSlice(alloc, entry);
        }
    }.push;

    const h: usize = cfg.hidden_size;
    const pd = try cfg.patchDim();
    const mlp_in: usize = if (cfg.mlp_swiglu) 2 * @as(usize, cfg.intermediate_size) else cfg.intermediate_size;
    var buf: [192]u8 = undefined;

    try add(allocator, &header, &payload, &first, &rng, try tensor_map.formatGlobalName(&buf, prefix, .time_embed_fc1_weight), dtype, dt_str, &.{ h, h }, 0.1);
    try add(allocator, &header, &payload, &first, &rng, try tensor_map.formatGlobalName(&buf, prefix, .time_embed_fc2_weight), dtype, dt_str, &.{ h, h }, 0.1);
    try add(allocator, &header, &payload, &first, &rng, try tensor_map.formatGlobalName(&buf, prefix, .text_proj_weight), dtype, dt_str, &.{ h, cfg.text_embed_dim }, 0.15);
    try add(allocator, &header, &payload, &first, &rng, try tensor_map.formatGlobalName(&buf, prefix, .patch_in_weight), dtype, dt_str, &.{ h, pd }, 0.15);
    try add(allocator, &header, &payload, &first, &rng, try tensor_map.formatGlobalName(&buf, prefix, .final_adaln_weight), dtype, dt_str, &.{ 2 * h, h }, 0.1);
    try add(allocator, &header, &payload, &first, &rng, try tensor_map.formatGlobalName(&buf, prefix, .patch_out_weight), dtype, dt_str, &.{ pd, h }, 0.15);

    for (0..cfg.num_hidden_layers) |l| {
        const li: u32 = @intCast(l);
        try add(allocator, &header, &payload, &first, &rng, try tensor_map.formatLayerName(&buf, prefix, li, .adaln_weight), dtype, dt_str, &.{ 6 * h, h }, 0.1);
        try add(allocator, &header, &payload, &first, &rng, try tensor_map.formatLayerName(&buf, prefix, li, .attn_qkv_weight), dtype, dt_str, &.{ 3 * h, h }, 0.15);
        if (cfg.qk_norm) {
            try add(allocator, &header, &payload, &first, &rng, try tensor_map.formatLayerName(&buf, prefix, li, .attn_q_norm_weight), dtype, dt_str, &.{cfg.head_dim}, 1.0);
            try add(allocator, &header, &payload, &first, &rng, try tensor_map.formatLayerName(&buf, prefix, li, .attn_k_norm_weight), dtype, dt_str, &.{cfg.head_dim}, 1.0);
        }
        try add(allocator, &header, &payload, &first, &rng, try tensor_map.formatLayerName(&buf, prefix, li, .attn_out_weight), dtype, dt_str, &.{ h, h }, 0.15);
        try add(allocator, &header, &payload, &first, &rng, try tensor_map.formatLayerName(&buf, prefix, li, .mlp_in_weight), dtype, dt_str, &.{ mlp_in, h }, 0.15);
        try add(allocator, &header, &payload, &first, &rng, try tensor_map.formatLayerName(&buf, prefix, li, .mlp_out_weight), dtype, dt_str, &.{ h, cfg.intermediate_size }, 0.15);
    }

    if (include_vae_proj) {
        const wk = try std.fmt.bufPrint(&buf, "{s}vae.decoder.proj.weight", .{prefix});
        try add(allocator, &header, &payload, &first, &rng, wk, dtype, dt_str, &.{ 3, cfg.latent_channels }, 0.25);
        const bk = try std.fmt.bufPrint(&buf, "{s}vae.decoder.proj.bias", .{prefix});
        try add(allocator, &header, &payload, &first, &rng, bk, dtype, dt_str, &.{3}, 0.05);
    }
    try header.appendSlice(allocator, "}");

    var out = std.ArrayList(u8).empty;
    errdefer out.deinit(allocator);
    var hdr_len: [8]u8 = undefined;
    std.mem.writeInt(u64, &hdr_len, header.items.len, .little);
    try out.appendSlice(allocator, &hdr_len);
    try out.appendSlice(allocator, header.items);
    try out.appendSlice(allocator, payload.items);
    return out.toOwnedSlice(allocator);
}
