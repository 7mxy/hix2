//! Real safetensors weight loader & deterministic text-conditioning placeholder for `ACE-Music-V1-Flash`.
//! Reuses `src/loader/safetensors.zig` and `tensor_map.zig`; supports F32, F16, and BF16 tensors
//! and optional linear VAE decoder projection (`vae.decoder.proj.{weight,bias}`).

const std = @import("std");
const safetensors = @import("../../loader/safetensors.zig");
const dit = @import("../dit/mod.zig");
const config = @import("config.zig");
const tensor_map = @import("tensor_map.zig");
const pipeline = @import("pipeline.zig");

pub const Error = error{
    MissingRequiredTensor,
    UnsupportedTensorDType,
    TensorShapeMismatch,
    ByteLengthMismatch,
    NonFiniteWeight,
    InvalidConfig,
    BufferSizeMismatch,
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

pub const LoadedAceMusicWeights = struct {
    allocator: std.mem.Allocator,
    time_embed_fc1_w: []f32,
    time_embed_fc2_w: []f32,
    text_proj_w: []f32,
    patch_in_w: []f32,
    final_adaln_w: []f32,
    patch_out_w: []f32,
    loaded_blocks: []LoadedBlockWeights,
    dit_blocks: []dit.block.DitBlockWeights,
    /// Optional VAE decoder linear head `[audio_channels, latent_dim]`.
    vae_proj_w: ?[]f32 = null,
    /// Optional VAE decoder linear head bias `[audio_channels]`.
    vae_proj_b: ?[]f32 = null,

    pub fn deinit(self: *LoadedAceMusicWeights) void {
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

    pub fn asAceMusicWeights(self: *const LoadedAceMusicWeights, cfg: *const config.AceMusicConfig) pipeline.AceMusicWeights {
        const h: usize = cfg.hidden_size;
        const pd: usize = @as(usize, cfg.latent_dim) * @as(usize, cfg.patch_size);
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
    cfg: config.AceMusicConfig,
    weights: LoadedAceMusicWeights,

    pub fn deinit(self: *LoadedBundle) void {
        self.weights.deinit();
    }

    pub fn pipelineView(self: *const LoadedBundle) !pipeline.AceMusicPipeline {
        return pipeline.AceMusicPipeline.init(self.cfg, self.weights.asAceMusicWeights(&self.cfg));
    }
};

inline fn bf16ToF32(bits: u16) f32 {
    return @bitCast(@as(u32, bits) << 16);
}

inline fn f16ToF32(bits: u16) f32 {
    const h: f16 = @bitCast(bits);
    return @floatCast(h);
}

/// Decodes a `F32`, `F16`, or `BF16` tensor from `SafetensorsFile` into an owned `[]f32`.
/// Fails closed on mismatched byte lengths, unsupported dtypes, or non-finite values.
pub fn decodeTensorToF32(
    allocator: std.mem.Allocator,
    st: *const safetensors.SafetensorsFile,
    tm: *const safetensors.TensorMeta,
) Error![]f32 {
    var n: usize = 1;
    for (tm.shapeSlice()) |d| {
        n = std.math.mul(usize, n, d) catch return Error.ByteLengthMismatch;
    }
    const elem_bytes = tm.dtype.byteSize();
    const expected_bytes = std.math.mul(usize, n, elem_bytes) catch return Error.ByteLengthMismatch;
    const raw = st.tensorBytes(tm);
    if (raw.len != expected_bytes) return Error.ByteLengthMismatch;

    switch (tm.dtype) {
        .f32, .f16, .bf16 => {},
        else => return Error.UnsupportedTensorDType,
    }

    const out = allocator.alloc(f32, n) catch return Error.OutOfMemory;
    errdefer allocator.free(out);

    switch (tm.dtype) {
        .f32 => {
            for (0..n) |i| {
                const bits = std.mem.readInt(u32, raw[i * 4 ..][0..4], .little);
                const val: f32 = @bitCast(bits);
                if (!std.math.isFinite(val)) return Error.NonFiniteWeight;
                out[i] = val;
            }
        },
        .f16 => {
            for (0..n) |i| {
                const bits = std.mem.readInt(u16, raw[i * 2 ..][0..2], .little);
                const val = f16ToF32(bits);
                if (!std.math.isFinite(val)) return Error.NonFiniteWeight;
                out[i] = val;
            }
        },
        .bf16 => {
            for (0..n) |i| {
                const bits = std.mem.readInt(u16, raw[i * 2 ..][0..2], .little);
                const val = bf16ToF32(bits);
                if (!std.math.isFinite(val)) return Error.NonFiniteWeight;
                out[i] = val;
            }
        },
        else => unreachable,
    }
    return out;
}

fn loadOptionalVaeProj(
    allocator: std.mem.Allocator,
    st: *const safetensors.SafetensorsFile,
    prefix: []const u8,
    cfg: *const config.AceMusicConfig,
) Error!struct { w: ?[]f32, b: ?[]f32 } {
    var w_buf: [192]u8 = undefined;
    const w_key = std.fmt.bufPrint(&w_buf, "{s}vae.decoder.proj.weight", .{prefix}) catch return Error.TensorShapeMismatch;
    var b_buf: [192]u8 = undefined;
    const b_key = std.fmt.bufPrint(&b_buf, "{s}vae.decoder.proj.bias", .{prefix}) catch return Error.TensorShapeMismatch;
    const w_tm = st.getTensor(w_key) orelse {
        if (st.getTensor(b_key) != null) return Error.MissingRequiredTensor;
        return .{ .w = null, .b = null };
    };
    if (w_tm.ndim != 2 or w_tm.shape[0] != cfg.audio_channels or w_tm.shape[1] != cfg.latent_dim) {
        return Error.TensorShapeMismatch;
    }
    const w = try decodeTensorToF32(allocator, st, w_tm);
    errdefer allocator.free(w);

    var b: ?[]f32 = null;
    if (st.getTensor(b_key)) |b_tm| {
        if (b_tm.ndim != 1 or b_tm.shape[0] != cfg.audio_channels) return Error.TensorShapeMismatch;
        b = try decodeTensorToF32(allocator, st, b_tm);
    }
    return .{ .w = w, .b = b };
}

/// Validates and loads all `ACE-Music-V1-Flash` weights from an opened `SafetensorsFile`.
pub fn loadFromSafetensors(
    allocator: std.mem.Allocator,
    st: *const safetensors.SafetensorsFile,
    cfg: *const config.AceMusicConfig,
) !LoadedAceMusicWeights {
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
    var initialized: usize = 0;
    errdefer {
        for (loaded_blocks[0..initialized]) |*b| b.deinit(allocator);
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
        initialized += 1;
    }

    const vae = try loadOptionalVaeProj(allocator, st, globals.prefix, cfg);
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
        .vae_proj_w = vae.w,
        .vae_proj_b = vae.b,
    };
}

/// Loads `config.json` and `model.safetensors` from a local model directory.
pub fn loadConfigAndWeights(
    allocator: std.mem.Allocator,
    io: std.Io,
    model_dir: []const u8,
) !LoadedBundle {
    const trimmed = std.mem.trimEnd(u8, model_dir, "/");
    const cfg_path = try std.fmt.allocPrint(allocator, "{s}/config.json", .{trimmed});
    defer allocator.free(cfg_path);
    const st_path = try std.fmt.allocPrint(allocator, "{s}/model.safetensors", .{trimmed});
    defer allocator.free(st_path);

    const cfg_bytes = try std.Io.Dir.cwd().readFileAlloc(io, cfg_path, allocator, .limited(4 * 1024 * 1024));
    defer allocator.free(cfg_bytes);
    const cfg = try config.AceMusicConfig.parseFromJson(allocator, cfg_bytes);

    var st = try safetensors.SafetensorsFile.open(allocator, st_path);
    defer st.deinit();
    const weights = try loadFromSafetensors(allocator, &st, &cfg);
    return .{ .cfg = cfg, .weights = weights };
}

/// Deterministic, finite, unit-norm byte-hash text embedding placeholder
/// (used until a real T5/CLAP text encoder is wired into the media pipeline).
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
        const mag: f32 = 0.5 + @as(f32, @floatFromInt((hash >> 17) & 0xff)) / 255.0;
        out[slot] += sign * mag;
    }

    var sq_sum: f64 = 0.0;
    for (out) |v| sq_sum += @as(f64, v) * @as(f64, v);
    if (sq_sum > 0.0) {
        const inv_norm: f32 = @floatCast(1.0 / @sqrt(sq_sum));
        for (out) |*v| v.* *= inv_norm;
    }
    return out;
}

/// Test helper: synthesizes a complete valid safetensors archive for `cfg` in the chosen dtype (`F32`/`F16`/`BF16`).
pub fn buildSyntheticSafetensorsAlloc(
    allocator: std.mem.Allocator,
    cfg: *const config.AceMusicConfig,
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

    const pushTensor = struct {
        fn add(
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
                        const bits: u32 = @bitCast(v);
                        const bf: u16 = @intCast(bits >> 16);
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
    }.add;

    const h: usize = cfg.hidden_size;
    const pd = try cfg.patchDim();
    const mlp_in_dim: usize = if (cfg.mlp_swiglu) 2 * @as(usize, cfg.intermediate_size) else cfg.intermediate_size;
    var name_buf: [192]u8 = undefined;

    try pushTensor(allocator, &header, &payload, &first, &rng, try tensor_map.formatGlobalName(&name_buf, prefix, .time_embed_fc1_weight), dtype, dt_str, &.{ h, h }, 0.1);
    try pushTensor(allocator, &header, &payload, &first, &rng, try tensor_map.formatGlobalName(&name_buf, prefix, .time_embed_fc2_weight), dtype, dt_str, &.{ h, h }, 0.1);
    try pushTensor(allocator, &header, &payload, &first, &rng, try tensor_map.formatGlobalName(&name_buf, prefix, .text_proj_weight), dtype, dt_str, &.{ h, cfg.text_embed_dim }, 0.15);
    try pushTensor(allocator, &header, &payload, &first, &rng, try tensor_map.formatGlobalName(&name_buf, prefix, .patch_in_weight), dtype, dt_str, &.{ h, pd }, 0.15);
    try pushTensor(allocator, &header, &payload, &first, &rng, try tensor_map.formatGlobalName(&name_buf, prefix, .final_adaln_weight), dtype, dt_str, &.{ 2 * h, h }, 0.1);
    try pushTensor(allocator, &header, &payload, &first, &rng, try tensor_map.formatGlobalName(&name_buf, prefix, .patch_out_weight), dtype, dt_str, &.{ pd, h }, 0.15);

    for (0..cfg.num_hidden_layers) |l| {
        const li: u32 = @intCast(l);
        try pushTensor(allocator, &header, &payload, &first, &rng, try tensor_map.formatLayerName(&name_buf, prefix, li, .adaln_weight), dtype, dt_str, &.{ 6 * h, h }, 0.1);
        try pushTensor(allocator, &header, &payload, &first, &rng, try tensor_map.formatLayerName(&name_buf, prefix, li, .attn_qkv_weight), dtype, dt_str, &.{ 3 * h, h }, 0.15);
        if (cfg.qk_norm) {
            try pushTensor(allocator, &header, &payload, &first, &rng, try tensor_map.formatLayerName(&name_buf, prefix, li, .attn_q_norm_weight), dtype, dt_str, &.{cfg.head_dim}, 1.0);
            try pushTensor(allocator, &header, &payload, &first, &rng, try tensor_map.formatLayerName(&name_buf, prefix, li, .attn_k_norm_weight), dtype, dt_str, &.{cfg.head_dim}, 1.0);
        }
        try pushTensor(allocator, &header, &payload, &first, &rng, try tensor_map.formatLayerName(&name_buf, prefix, li, .attn_out_weight), dtype, dt_str, &.{ h, h }, 0.15);
        try pushTensor(allocator, &header, &payload, &first, &rng, try tensor_map.formatLayerName(&name_buf, prefix, li, .mlp_in_weight), dtype, dt_str, &.{ mlp_in_dim, h }, 0.15);
        try pushTensor(allocator, &header, &payload, &first, &rng, try tensor_map.formatLayerName(&name_buf, prefix, li, .mlp_out_weight), dtype, dt_str, &.{ h, cfg.intermediate_size }, 0.15);
    }

    if (include_vae_proj) {
        const w_key = try std.fmt.bufPrint(&name_buf, "{s}vae.decoder.proj.weight", .{prefix});
        try pushTensor(allocator, &header, &payload, &first, &rng, w_key, dtype, dt_str, &.{ cfg.audio_channels, cfg.latent_dim }, 0.25);
        const b_key = try std.fmt.bufPrint(&name_buf, "{s}vae.decoder.proj.bias", .{prefix});
        try pushTensor(allocator, &header, &payload, &first, &rng, b_key, dtype, dt_str, &.{cfg.audio_channels}, 0.05);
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

test "loadFromSafetensors supports F32, F16, BF16 and optional VAE decoder end-to-end" {
    const allocator = std.testing.allocator;
    const wav = @import("wav.zig");
    const cfg = config.AceMusicConfig{
        .sample_rate = 8_000,
        .audio_channels = 2,
        .latent_dim = 4,
        .latent_downsample_factor = 400,
        .hidden_size = 8,
        .num_hidden_layers = 1,
        .num_attention_heads = 2,
        .head_dim = 4,
        .intermediate_size = 8,
        .patch_size = 2,
        .text_embed_dim = 4,
        .max_duration_sec = 2.0,
        .guidance_scale = 1.5,
        .num_inference_steps = 2,
        .flow_shift = 2.0,
        .qk_norm = true,
        .mlp_swiglu = true,
    };

    const text_emb = try textToEmbedAlloc(allocator, "ambient synthwave pad", cfg.text_embed_dim);
    defer allocator.free(text_emb);

    inline for (.{ safetensors.DType.f32, safetensors.DType.f16, safetensors.DType.bf16 }) |dt| {
        const st_bytes = try buildSyntheticSafetensorsAlloc(allocator, &cfg, "transformer.", dt, true, 42);
        defer allocator.free(st_bytes);
        var st = try safetensors.SafetensorsFile.fromSlice(allocator, st_bytes);
        defer st.deinit();

        var loaded = try loadFromSafetensors(allocator, &st, &cfg);
        defer loaded.deinit();
        try std.testing.expect(loaded.vae_proj_w != null);
        try std.testing.expect(loaded.vae_proj_b != null);

        const pipe = try pipeline.AceMusicPipeline.init(cfg, loaded.asAceMusicWeights(&cfg));
        const wav_bytes = try pipe.generateWav(allocator, .{
            .text_embeds = text_emb,
            .duration_sec = 0.25,
            .scheduler = .euler,
            .seed = 123,
            .wav_format = .pcm16,
        });
        defer allocator.free(wav_bytes);

        const info = try wav.parseWav(wav_bytes);
        try std.testing.expectEqual(wav.SampleFormat.pcm16, info.format);
        try std.testing.expectEqual(@as(usize, 2_000), info.num_frames);
        try std.testing.expectEqual(@as(u16, 2), info.channels);
        const pcm = try wav.decodeSamplesAlloc(allocator, wav_bytes, info);
        defer allocator.free(pcm);
        for (pcm) |s| try std.testing.expect(std.math.isFinite(s) and @abs(s) <= 1.0);
    }
}

test "loadConfigAndWeights reads directory config.json + model.safetensors and rejects NaN weights" {
    const allocator = std.testing.allocator;
    const io = std.testing.io;
    const cfg_json =
        \\{"model_type":"ace_music_v1_flash","sample_rate":8000,"audio_channels":2,"latent_dim":4,"latent_downsample_factor":400,"hidden_size":8,"num_hidden_layers":1,"num_attention_heads":2,"head_dim":4,"intermediate_size":8,"patch_size":2,"text_embed_dim":4,"max_duration_sec":2.0,"num_inference_steps":2}
    ;
    const cfg = try config.AceMusicConfig.parseFromJson(allocator, cfg_json);
    const st_bytes = try buildSyntheticSafetensorsAlloc(allocator, &cfg, "", .f32, true, 77);
    defer allocator.free(st_bytes);

    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();
    try tmp.dir.writeFile(io, .{ .sub_path = "config.json", .data = cfg_json });
    try tmp.dir.writeFile(io, .{ .sub_path = "model.safetensors", .data = st_bytes });

    const dir_path = try tmp.dir.realPathFileAlloc(io, ".", allocator);
    defer allocator.free(dir_path);

    var bundle = try loadConfigAndWeights(allocator, io, dir_path);
    defer bundle.deinit();
    const pipe = try bundle.pipelineView();
    const text_emb = try textToEmbedAlloc(allocator, "lofi chill beats", bundle.cfg.text_embed_dim);
    defer allocator.free(text_emb);
    const wav_bytes = try pipe.generateWav(allocator, .{ .text_embeds = text_emb, .duration_sec = 0.1, .wav_format = .pcm16 });
    defer allocator.free(wav_bytes);
    try std.testing.expectEqualStrings("RIFF", wav_bytes[0..4]);
    try std.testing.expectEqualStrings("WAVE", wav_bytes[8..12]);

    // Corrupt a payload f32 with NaN and verify fail-closed rejection.
    const hdr_len: usize = @intCast(std.mem.readInt(u64, st_bytes[0..8], .little));
    var bad_bytes = try allocator.dupe(u8, st_bytes);
    defer allocator.free(bad_bytes);
    std.mem.writeInt(u32, bad_bytes[8 + hdr_len ..][0..4], @bitCast(std.math.nan(f32)), .little);
    var bad_st = try safetensors.SafetensorsFile.fromSlice(allocator, bad_bytes);
    defer bad_st.deinit();
    try std.testing.expectError(Error.NonFiniteWeight, loadFromSafetensors(allocator, &bad_st, &cfg));
}

test "decodeTensorToF32 rejects shape-product overflow and orphan VAE bias" {
    const allocator = std.testing.allocator;
    const cfg = config.AceMusicConfig{
        .sample_rate = 8_000,
        .audio_channels = 2,
        .latent_dim = 4,
        .latent_downsample_factor = 400,
        .hidden_size = 8,
        .num_hidden_layers = 1,
        .num_attention_heads = 2,
        .head_dim = 4,
        .intermediate_size = 8,
        .patch_size = 2,
        .text_embed_dim = 4,
        .max_duration_sec = 2.0,
        .num_inference_steps = 2,
    };

    // Overflowing shape product rejected before byte-length multiply / alloc.
    var st_empty = try safetensors.SafetensorsFile.fromSlice(allocator, "\x02\x00\x00\x00\x00\x00\x00\x00{}");
    defer st_empty.deinit();
    var ovf_tm = safetensors.TensorMeta{
        .name = &.{},
        .dtype = .f32,
        .shape = .{ std.math.maxInt(usize), 2, 0, 0, 0, 0, 0, 0 },
        .ndim = 2,
        .data_off_start = 0,
        .data_off_end = 0,
    };
    try std.testing.expectError(Error.ByteLengthMismatch, decodeTensorToF32(allocator, &st_empty, &ovf_tm));

    // Bias present without weight must fail closed.
    const bias_only_hdr = "{\"vae.decoder.proj.bias\":{\"dtype\":\"F32\",\"shape\":[2],\"data_offsets\":[0,8]}}";
    var bias_only = std.ArrayList(u8).empty;
    defer bias_only.deinit(allocator);
    var hl: [8]u8 = undefined;
    std.mem.writeInt(u64, &hl, bias_only_hdr.len, .little);
    try bias_only.appendSlice(allocator, &hl);
    try bias_only.appendSlice(allocator, bias_only_hdr);
    try bias_only.appendNTimes(allocator, 0, 8);
    var st_bias = try safetensors.SafetensorsFile.fromSlice(allocator, bias_only.items);
    defer st_bias.deinit();
    try std.testing.expectError(Error.MissingRequiredTensor, loadOptionalVaeProj(allocator, &st_bias, "", &cfg));
}
