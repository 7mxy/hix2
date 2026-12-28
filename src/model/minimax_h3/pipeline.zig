//! End-to-end CPU reference pipeline for `MiniMax-H3` video DiT + `hw_encode` wiring (`§10F`, `§10C.5`).
//! Reuses `src/model/dit/` (3D patchify, 3D factorized RoPE, AdaLN-Zero DiT blocks, Euler/Heun + CFG)
//! and streams decoded RGB24 frames directly into `src/media/hw_encode.zig::VideoEncoder`.
//! Note: expects weights converted to the `hix2` flat-key schema (see `tensor_map.zig`).

const std = @import("std");
const dit = @import("../dit/mod.zig");
const hw_encode = @import("../../media/hw_encode.zig");
const config = @import("config.zig");

pub const Error = error{
    InvalidConfig,
    BufferSizeMismatch,
    NonFiniteOutput,
    OutOfMemory,
};

pub const ConditioningInput = struct {
    text_embeds: []const f32,
    uncond_text_embeds: ?[]const f32 = null,
    guidance_scale: ?f32 = null,
    num_steps: ?u32 = null,
    scheduler: dit.scheduler.SchedulerKind = .euler,
    seed: u64 = 0,
    codec: hw_encode.VideoCodec = .raw_y4m,
    requested_backend: ?hw_encode.EncodeBackend = null,
    probe_opts: hw_encode.ProbeOptions = .{},
};

pub const MiniMaxH3Weights = struct {
    time_mlp: dit.timestep.TimestepMlp,
    text_proj: dit.timestep.Linear,
    patch_in: dit.timestep.Linear,
    final_adaln: dit.timestep.Linear,
    patch_out: dit.timestep.Linear,
    blocks: []const dit.block.DitBlockWeights,
    vae_proj_w: ?[]const f32 = null, // [3, latent_channels]
    vae_proj_b: ?[]const f32 = null, // [3]
};

pub const EncodedVideoResult = struct {
    bytes: []u8,
    backend: hw_encode.EncodeBackend,
    codec: hw_encode.VideoCodec,
    width: u32,
    height: u32,
    frame_count: usize,

    pub fn deinit(self: *EncodedVideoResult, allocator: std.mem.Allocator) void {
        allocator.free(self.bytes);
    }
};

pub const MiniMaxH3Pipeline = struct {
    cfg: config.MiniMaxH3Config,
    weights: MiniMaxH3Weights,

    pub fn init(cfg: config.MiniMaxH3Config, weights: MiniMaxH3Weights) !MiniMaxH3Pipeline {
        try cfg.validate();
        const h: usize = cfg.hidden_size;
        const pd = try cfg.patchDim();
        if (weights.blocks.len != cfg.num_hidden_layers) return Error.InvalidConfig;
        if (weights.text_proj.in_dim != cfg.text_embed_dim or weights.text_proj.out_dim != h) return Error.InvalidConfig;
        if (weights.patch_in.in_dim != pd or weights.patch_in.out_dim != h) return Error.InvalidConfig;
        if (weights.final_adaln.in_dim != h or weights.final_adaln.out_dim != 2 * h) return Error.InvalidConfig;
        try weights.final_adaln.validate();
        if (weights.patch_out.in_dim != h or weights.patch_out.out_dim != pd) return Error.InvalidConfig;
        try weights.time_mlp.validate();
        if (weights.time_mlp.fc2.out_dim != h) return Error.InvalidConfig;
        const blk_cfg = blockConfig(&cfg);
        for (weights.blocks) |*bw| try bw.validate(blk_cfg);
        if (weights.vae_proj_w) |vw| {
            const expected = std.math.mul(usize, 3, cfg.latent_channels) catch return Error.InvalidConfig;
            if (vw.len != expected) return Error.BufferSizeMismatch;
        }
        if (weights.vae_proj_b) |vb| {
            if (weights.vae_proj_w == null or vb.len != 3) return Error.BufferSizeMismatch;
        }
        return .{ .cfg = cfg, .weights = weights };
    }

    fn blockConfig(cfg: *const config.MiniMaxH3Config) dit.block.DitBlockConfig {
        return .{
            .hidden_size = cfg.hidden_size,
            .cond_dim = cfg.hidden_size,
            .num_heads = cfg.num_attention_heads,
            .mlp_dim = cfg.intermediate_size,
            .norm_eps = cfg.norm_eps,
            .qk_norm = cfg.qk_norm,
            .mlp_kind = if (cfg.mlp_swiglu) .swiglu else .gelu_tanh,
        };
    }

    fn predictVelocity(
        self: *const MiniMaxH3Pipeline,
        latents: []const f32,
        t: f32,
        cond_text: []const f32,
        out_v: []f32,
        allocator: std.mem.Allocator,
    ) !void {
        const h: usize = self.cfg.hidden_size;
        const shape = try self.cfg.video3dShape();
        const g = try shape.grid();
        const num_patches = try shape.numPatches();
        const patch_dim = try shape.patchDim();
        const total = try shape.totalElems();
        if (latents.len != total or out_v.len != total) return Error.BufferSizeMismatch;

        const patched = try allocator.alloc(f32, total);
        defer allocator.free(patched);
        try dit.patchify.patchifyVideo3d(latents, patched, shape);

        // Build 3D patch coordinates (t, h, w) for FactorizedRopeNd.
        const coords = try allocator.alloc(f32, num_patches * 3);
        defer allocator.free(coords);
        for (0..g.gt) |it| {
            for (0..g.gh) |ih| {
                for (0..g.gw) |iw| {
                    const tok = (it * g.gh + ih) * g.gw + iw;
                    coords[tok * 3 + 0] = @floatFromInt(it);
                    coords[tok * 3 + 1] = @floatFromInt(ih);
                    coords[tok * 3 + 2] = @floatFromInt(iw);
                }
            }
        }
        const rope = try dit.rope_nd.FactorizedRopeNd.init3d(
            self.cfg.rope_t_dim,
            self.cfg.rope_h_dim,
            self.cfg.rope_w_dim,
            self.cfg.rope_theta,
        );

        const time_emb = try allocator.alloc(f32, h);
        defer allocator.free(time_emb);
        const time_scratch = try allocator.alloc(f32, self.weights.time_mlp.fc1.in_dim + self.weights.time_mlp.fc1.out_dim);
        defer allocator.free(time_scratch);
        try self.weights.time_mlp.forward(t, time_scratch, time_emb);

        const cond = try allocator.alloc(f32, h);
        defer allocator.free(cond);
        try self.weights.text_proj.forward(cond_text, cond);
        for (cond, time_emb) |*c, te| c.* += te;

        const hidden_a = try allocator.alloc(f32, num_patches * h);
        defer allocator.free(hidden_a);
        const hidden_b = try allocator.alloc(f32, num_patches * h);
        defer allocator.free(hidden_b);
        for (0..num_patches) |p| {
            try self.weights.patch_in.forward(patched[p * patch_dim .. (p + 1) * patch_dim], hidden_a[p * h .. (p + 1) * h]);
        }

        const blk_cfg = blockConfig(&self.cfg);
        const scratch = try allocator.alloc(f32, try dit.block.scratchLen(blk_cfg, num_patches));
        defer allocator.free(scratch);

        var cur = hidden_a;
        var nxt = hidden_b;
        for (self.weights.blocks) |*bw| {
            try dit.block.forward(blk_cfg, bw, cur, cond, &rope, coords, num_patches, scratch, nxt);
            const tmp = cur;
            cur = nxt;
            nxt = tmp;
        }

        const cond_silu = try allocator.alloc(f32, h);
        defer allocator.free(cond_silu);
        for (cond, 0..) |v, i| cond_silu[i] = dit.timestep.silu(v);
        const final_mod = try allocator.alloc(f32, 2 * h);
        defer allocator.free(final_mod);
        try self.weights.final_adaln.forward(cond_silu, final_mod);
        try dit.adaln.layerNormNoAffine(cur, nxt, h, self.cfg.norm_eps);
        try dit.adaln.applyModulate(nxt, final_mod[0..h], final_mod[h .. 2 * h], cur);

        for (0..num_patches) |p| {
            try self.weights.patch_out.forward(cur[p * h .. (p + 1) * h], patched[p * patch_dim .. (p + 1) * patch_dim]);
        }
        try dit.patchify.unpatchifyVideo3d(patched, out_v, shape);
    }

    fn guidedVelocity(
        self: *const MiniMaxH3Pipeline,
        latents: []const f32,
        t: f32,
        cond_text: []const f32,
        uncond_text: []const f32,
        guidance_scale: f32,
        out_v: []f32,
        v_uncond: []f32,
        allocator: std.mem.Allocator,
    ) !void {
        if (guidance_scale == 1.0) return self.predictVelocity(latents, t, cond_text, out_v, allocator);
        if (guidance_scale == 0.0) return self.predictVelocity(latents, t, uncond_text, out_v, allocator);
        try self.predictVelocity(latents, t, uncond_text, v_uncond, allocator);
        try self.predictVelocity(latents, t, cond_text, out_v, allocator);
        try dit.scheduler.cfgCombine(out_v, v_uncond, out_v, guidance_scale);
    }

    pub fn generateLatents(
        self: *const MiniMaxH3Pipeline,
        allocator: std.mem.Allocator,
        input: ConditioningInput,
    ) ![]f32 {
        if (input.text_embeds.len != self.cfg.text_embed_dim) return Error.BufferSizeMismatch;
        if (input.uncond_text_embeds) |u| {
            if (u.len != self.cfg.text_embed_dim) return Error.BufferSizeMismatch;
        }
        const shape = try self.cfg.video3dShape();
        const total = try shape.totalElems();
        const g_scale = input.guidance_scale orelse self.cfg.guidance_scale;
        const steps: usize = input.num_steps orelse self.cfg.num_inference_steps;

        const schedule = try dit.scheduler.buildTimestepSchedule(allocator, .{
            .num_steps = steps,
            .shift = self.cfg.flow_shift,
        });
        defer allocator.free(schedule);

        const zero_uncond = try allocator.alloc(f32, self.cfg.text_embed_dim);
        defer allocator.free(zero_uncond);
        @memset(zero_uncond, 0.0);
        const uncond_text = input.uncond_text_embeds orelse zero_uncond;

        const latents = try allocator.alloc(f32, total);
        errdefer allocator.free(latents);
        var rng = std.Random.DefaultPrng.init(input.seed);
        const rand = rng.random();
        for (latents) |*v| v.* = rand.floatNorm(f32);

        const v1 = try allocator.alloc(f32, total);
        defer allocator.free(v1);
        const v2 = try allocator.alloc(f32, total);
        defer allocator.free(v2);
        const v_tmp = try allocator.alloc(f32, total);
        defer allocator.free(v_tmp);
        const x_pred = try allocator.alloc(f32, total);
        defer allocator.free(x_pred);

        for (0..steps) |s| {
            const dt = schedule[s + 1] - schedule[s];
            try self.guidedVelocity(latents, schedule[s], input.text_embeds, uncond_text, g_scale, v1, v_tmp, allocator);
            switch (input.scheduler) {
                .euler => try dit.scheduler.eulerStep(latents, latents, v1, dt),
                .heun => {
                    try dit.scheduler.heunPredict(x_pred, latents, v1, dt);
                    try self.guidedVelocity(x_pred, schedule[s + 1], input.text_embeds, uncond_text, g_scale, v2, v_tmp, allocator);
                    try dit.scheduler.heunStep(latents, latents, v1, v2, dt);
                },
            }
        }
        for (latents) |val| {
            if (!std.math.isFinite(val)) return Error.NonFiniteOutput;
        }
        return latents;
    }

    /// Maps an output video frame index to its causal VAE latent frame index:
    /// frame 0 -> latent 0; frames 1..tc -> latent 1; frames tc+1..2*tc -> latent 2; etc.
    pub fn causalLatentFrameIndex(frame_idx: usize, temporal_compression: usize, latent_frames: usize) usize {
        if (latent_frames == 0 or frame_idx == 0) return 0;
        const raw = 1 + ((frame_idx - 1) / @max(temporal_compression, 1));
        return @min(raw, latent_frames - 1);
    }

    fn decodeFrameRgb24(
        self: *const MiniMaxH3Pipeline,
        latents: []const f32,
        frame_idx: usize,
        rgb_out: []u8,
    ) !void {
        const ls = try self.cfg.latentShape();
        const lc: usize = self.cfg.latent_channels;
        const w: usize = self.cfg.width;
        const h: usize = self.cfg.height;
        const lt_idx = causalLatentFrameIndex(frame_idx, self.cfg.temporal_compression, ls.t);

        for (0..h) |row| {
            const lh_idx = @min((row * ls.h) / h, ls.h - 1);
            for (0..w) |col| {
                const lw_idx = @min((col * ls.w) / w, ls.w - 1);
                const px_off = (row * w + col) * 3;
                for (0..3) |ch| {
                    var acc: f32 = 0.0;
                    if (self.weights.vae_proj_w) |vw| {
                        acc = if (self.weights.vae_proj_b) |vb| vb[ch] else 0.0;
                        const row_w = vw[ch * lc .. (ch + 1) * lc];
                        for (0..lc) |c| {
                            const idx = ((c * ls.t + lt_idx) * ls.h + lh_idx) * ls.w + lw_idx;
                            acc += row_w[c] * latents[idx];
                        }
                    } else {
                        var c: usize = ch;
                        var cnt: usize = 0;
                        while (c < lc) : (c += 3) {
                            const idx = ((c * ls.t + lt_idx) * ls.h + lh_idx) * ls.w + lw_idx;
                            acc += latents[idx];
                            cnt += 1;
                        }
                        if (cnt > 0) acc /= @as(f32, @floatFromInt(cnt));
                    }
                    const u = (std.math.tanh(acc) * 0.5 + 0.5) * 255.0;
                    rgb_out[px_off + ch] = @intFromFloat(std.math.clamp(@round(u), 0.0, 255.0));
                }
            }
        }
    }

    /// Runs the full `MiniMax-H3` DiT sampling loop and encodes frames through `hw_encode.VideoEncoder`.
    /// Fails closed if `input.requested_backend` (`vcn_enc` / `videotoolbox`) is unavailable.
    pub fn generateVideo(
        self: *const MiniMaxH3Pipeline,
        allocator: std.mem.Allocator,
        input: ConditioningInput,
    ) !EncodedVideoResult {
        const caps = hw_encode.probeCapabilities(input.probe_opts);
        // Validate & open encoder BEFORE spending compute on denoising when HW backend is unavailable.
        var enc = try hw_encode.VideoEncoder.init(allocator, .{
            .width = self.cfg.width,
            .height = self.cfg.height,
            .fps_num = self.cfg.fps_num,
            .fps_den = self.cfg.fps_den,
            .codec = input.codec,
            .pixel_format = .rgb24,
            .requested_backend = input.requested_backend,
        }, &caps);
        defer enc.deinit();

        const latents = try self.generateLatents(allocator, input);
        defer allocator.free(latents);

        const rgb_bytes = std.math.mul(usize, @as(usize, self.cfg.width) * @as(usize, self.cfg.height), 3) catch return Error.InvalidConfig;
        const rgb_frame = try allocator.alloc(u8, rgb_bytes);
        defer allocator.free(rgb_frame);

        for (0..self.cfg.num_frames) |fi| {
            try self.decodeFrameRgb24(latents, fi, rgb_frame);
            try enc.pushFrame(rgb_frame);
        }

        const out_bytes = try enc.finishOwned();
        return .{
            .bytes = out_bytes,
            .backend = enc.backend,
            .codec = input.codec,
            .width = self.cfg.width,
            .height = self.cfg.height,
            .frame_count = self.cfg.num_frames,
        };
    }
};

test "MiniMaxH3Pipeline end-to-end safetensors load -> 3D DiT -> hw_encode Y4M and fail-closed HW" {
    const allocator = std.testing.allocator;
    const safetensors = @import("../../loader/safetensors.zig");
    const loader = @import("loader.zig");

    const cfg_json =
        \\{"model_type":"minimax_h3","width":8,"height":8,"num_frames":5,"fps_num":24,"fps_den":1,"latent_channels":2,"temporal_compression":2,"spatial_compression":2,"patch_t":1,"patch_h":2,"patch_w":2,"hidden_size":12,"num_hidden_layers":1,"num_attention_heads":2,"head_dim":6,"intermediate_size":12,"text_embed_dim":4,"rope_t_dim":2,"rope_h_dim":2,"rope_w_dim":2,"guidance_scale":1.5,"num_inference_steps":2}
    ;
    const cfg = try config.MiniMaxH3Config.parseFromJson(allocator, cfg_json);
    const st_bytes = try loader.buildSyntheticSafetensorsAlloc(allocator, &cfg, "transformer.", .bf16, true, 314);
    defer allocator.free(st_bytes);
    var st = try safetensors.SafetensorsFile.fromSlice(allocator, st_bytes);
    defer st.deinit();

    var loaded = try loader.loadFromSafetensors(allocator, &st, &cfg);
    defer loaded.deinit();
    const pipe = try MiniMaxH3Pipeline.init(cfg, try loaded.asWeights(&cfg));

    const text_emb = try loader.textToEmbedAlloc(allocator, "ocean waves at sunset", cfg.text_embed_dim);
    defer allocator.free(text_emb);

    var res = try pipe.generateVideo(allocator, .{
        .text_embeds = text_emb,
        .scheduler = .heun,
        .seed = 7,
        .codec = .raw_y4m,
    });
    defer res.deinit(allocator);

    try std.testing.expectEqual(hw_encode.EncodeBackend.builtin_y4m_wav, res.backend);
    const parsed = try hw_encode.parseY4m(res.bytes);
    try std.testing.expectEqual(@as(u32, 8), parsed.cfg.width);
    try std.testing.expectEqual(@as(u32, 8), parsed.cfg.height);
    try std.testing.expectEqual(@as(usize, 5), parsed.frame_count);

    // Explicit HW encode request fails closed when unavailable.
    try std.testing.expectError(hw_encode.Error.BackendUnavailable, pipe.generateVideo(allocator, .{
        .text_embeds = text_emb,
        .codec = .hevc,
        .requested_backend = .vcn_enc,
        .probe_opts = .{ .os_tag = .linux },
    }));
    try std.testing.expectError(hw_encode.Error.BackendUnavailable, pipe.generateVideo(allocator, .{
        .text_embeds = text_emb,
        .codec = .hevc,
        .requested_backend = .videotoolbox,
        .probe_opts = .{ .os_tag = .macos, .videotoolbox_available = false },
    }));
}

test "causalLatentFrameIndex maps frame 0 separately and 4-frame causal chunks after" {
    try std.testing.expectEqual(@as(usize, 0), MiniMaxH3Pipeline.causalLatentFrameIndex(0, 4, 5));
    for (1..5) |f| try std.testing.expectEqual(@as(usize, 1), MiniMaxH3Pipeline.causalLatentFrameIndex(f, 4, 5));
    for (5..9) |f| try std.testing.expectEqual(@as(usize, 2), MiniMaxH3Pipeline.causalLatentFrameIndex(f, 4, 5));
    for (9..13) |f| try std.testing.expectEqual(@as(usize, 3), MiniMaxH3Pipeline.causalLatentFrameIndex(f, 4, 5));
    for (13..17) |f| try std.testing.expectEqual(@as(usize, 4), MiniMaxH3Pipeline.causalLatentFrameIndex(f, 4, 5));
    // Clamps cleanly past the last latent frame.
    try std.testing.expectEqual(@as(usize, 4), MiniMaxH3Pipeline.causalLatentFrameIndex(99, 4, 5));
}
