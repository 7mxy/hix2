//! End-to-end CPU reference scaffolding pipeline for `ACE-Music-V1-Flash` (`§10E`).
//! Wires `config.zig`, shared `src/model/dit/` (timestep, patchify, DiT blocks, scheduler + CFG),
//! and `wav.zig`. The latent-to-waveform projection below is a deterministic placeholder until
//! real `ACE-Music` neural vocoder weights and GPU kernels are integrated.

const std = @import("std");
const dit = @import("../dit/mod.zig");
const config = @import("config.zig");
const wav = @import("wav.zig");

pub const Error = error{
    InvalidConfig,
    BufferSizeMismatch,
    NonFiniteOutput,
    OutOfMemory,
};

pub const ConditioningInput = struct {
    /// Text conditioning vector of length `cfg.text_embed_dim`.
    text_embeds: []const f32,
    /// Optional unconditional embedding (zeros when null).
    uncond_text_embeds: ?[]const f32 = null,
    duration_sec: f32,
    guidance_scale: ?f32 = null,
    num_steps: ?u32 = null,
    scheduler: dit.scheduler.SchedulerKind = .euler,
    seed: u64 = 0,
    wav_format: wav.SampleFormat = .pcm16,
};

pub const AceMusicWeights = struct {
    time_mlp: dit.timestep.TimestepMlp,
    text_proj: dit.timestep.Linear,
    patch_in: dit.timestep.Linear,
    final_adaln: dit.timestep.Linear,
    patch_out: dit.timestep.Linear,
    blocks: []const dit.block.DitBlockWeights,
    /// Optional linear VAE decoder projection `[audio_channels, latent_dim]`.
    vae_proj_w: ?[]const f32 = null,
    /// Optional linear VAE decoder bias `[audio_channels]`.
    vae_proj_b: ?[]const f32 = null,
};

pub const AceMusicPipeline = struct {
    cfg: config.AceMusicConfig,
    weights: AceMusicWeights,

    pub fn init(cfg: config.AceMusicConfig, weights: AceMusicWeights) !AceMusicPipeline {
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
            const expected_vw = std.math.mul(usize, cfg.audio_channels, cfg.latent_dim) catch return Error.InvalidConfig;
            if (vw.len != expected_vw) return Error.BufferSizeMismatch;
        }
        if (weights.vae_proj_b) |vb| {
            if (weights.vae_proj_w == null or vb.len != cfg.audio_channels) return Error.BufferSizeMismatch;
        }
        return .{ .cfg = cfg, .weights = weights };
    }

    fn blockConfig(cfg: *const config.AceMusicConfig) dit.block.DitBlockConfig {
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
        self: *const AceMusicPipeline,
        latents: []const f32,
        latent_frames: usize,
        t: f32,
        cond_text: []const f32,
        out_v: []f32,
        allocator: std.mem.Allocator,
    ) !void {
        const h: usize = self.cfg.hidden_size;
        const shape = dit.patchify.Audio1dShape{
            .channels = self.cfg.latent_dim,
            .frames = latent_frames,
            .patch_frames = self.cfg.patch_size,
        };
        const num_patches = try shape.numPatches();
        const patch_dim = try shape.patchDim();
        const total = try shape.totalElems();
        if (latents.len != total or out_v.len != total) return Error.BufferSizeMismatch;

        const patched = try allocator.alloc(f32, total);
        defer allocator.free(patched);
        try dit.patchify.patchifyAudio1d(latents, patched, shape);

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
            try self.weights.patch_in.forward(
                patched[p * patch_dim .. (p + 1) * patch_dim],
                hidden_a[p * h .. (p + 1) * h],
            );
        }

        const blk_cfg = blockConfig(&self.cfg);
        const scratch = try allocator.alloc(f32, try dit.block.scratchLen(blk_cfg, num_patches));
        defer allocator.free(scratch);

        var cur = hidden_a;
        var nxt = hidden_b;
        for (self.weights.blocks) |*bw| {
            try dit.block.forward(blk_cfg, bw, cur, cond, null, null, num_patches, scratch, nxt);
            const tmp = cur;
            cur = nxt;
            nxt = tmp;
        }

        // Apply validated final AdaLN modulation (LayerNorm + Linear(SiLU(cond)) -> shift/scale)
        // before projecting patches back to latent space.
        const cond_silu = try allocator.alloc(f32, h);
        defer allocator.free(cond_silu);
        for (cond, 0..) |v, i| cond_silu[i] = dit.timestep.silu(v);
        const final_mod = try allocator.alloc(f32, 2 * h);
        defer allocator.free(final_mod);
        try self.weights.final_adaln.forward(cond_silu, final_mod);
        try dit.adaln.layerNormNoAffine(cur, nxt, h, self.cfg.norm_eps);
        try dit.adaln.applyModulate(nxt, final_mod[0..h], final_mod[h .. 2 * h], cur);

        for (0..num_patches) |p| {
            try self.weights.patch_out.forward(
                cur[p * h .. (p + 1) * h],
                patched[p * patch_dim .. (p + 1) * patch_dim],
            );
        }
        try dit.patchify.unpatchifyAudio1d(patched, out_v, shape);
    }

    fn guidedVelocity(
        self: *const AceMusicPipeline,
        latents: []const f32,
        latent_frames: usize,
        t: f32,
        cond_text: []const f32,
        uncond_text: []const f32,
        guidance_scale: f32,
        out_v: []f32,
        v_uncond: []f32,
        allocator: std.mem.Allocator,
    ) !void {
        if (guidance_scale == 1.0) {
            try self.predictVelocity(latents, latent_frames, t, cond_text, out_v, allocator);
            return;
        }
        if (guidance_scale == 0.0) {
            try self.predictVelocity(latents, latent_frames, t, uncond_text, out_v, allocator);
            return;
        }
        try self.predictVelocity(latents, latent_frames, t, uncond_text, v_uncond, allocator);
        try self.predictVelocity(latents, latent_frames, t, cond_text, out_v, allocator);
        try dit.scheduler.cfgCombine(out_v, v_uncond, out_v, guidance_scale);
    }

    /// Runs the rectified-flow DiT denoising loop and returns owned latent buffer `[latent_dim, latent_frames]`.
    pub fn generateLatents(
        self: *const AceMusicPipeline,
        allocator: std.mem.Allocator,
        input: ConditioningInput,
    ) !struct { latents: []f32, latent_frames: usize } {
        if (input.text_embeds.len != self.cfg.text_embed_dim) return Error.BufferSizeMismatch;
        if (input.uncond_text_embeds) |u| {
            if (u.len != self.cfg.text_embed_dim) return Error.BufferSizeMismatch;
        }

        const latent_frames = try self.cfg.latentFramesForDuration(input.duration_sec);
        const total = std.math.mul(usize, self.cfg.latent_dim, latent_frames) catch return Error.InvalidConfig;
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
            const t_curr = schedule[s];
            const t_next = schedule[s + 1];
            const dt = t_next - t_curr;

            try self.guidedVelocity(latents, latent_frames, t_curr, input.text_embeds, uncond_text, g_scale, v1, v_tmp, allocator);
            switch (input.scheduler) {
                .euler => try dit.scheduler.eulerStep(latents, latents, v1, dt),
                .heun => {
                    try dit.scheduler.heunPredict(x_pred, latents, v1, dt);
                    try self.guidedVelocity(x_pred, latent_frames, t_next, input.text_embeds, uncond_text, g_scale, v2, v_tmp, allocator);
                    try dit.scheduler.heunStep(latents, latents, v1, v2, dt);
                },
            }
        }

        for (latents) |val| {
            if (!std.math.isFinite(val)) return Error.NonFiniteOutput;
        }
        return .{ .latents = latents, .latent_frames = latent_frames };
    }

    /// Placeholder CPU latent-to-PCM synthesis (replaces neural VAE vocoder until real weights land).
    /// Maps latent channel energy smoothly onto bounded interleaved PCM samples in `[-1, 1]`.
    pub fn latentsToPcmAlloc(
        self: *const AceMusicPipeline,
        allocator: std.mem.Allocator,
        latents: []const f32,
        latent_frames: usize,
        duration_sec: f32,
    ) ![]f32 {
        if (latent_frames == 0) return Error.InvalidConfig;
        _ = try self.cfg.latentFramesForDuration(duration_sec);
        const expected = std.math.mul(usize, self.cfg.latent_dim, latent_frames) catch return Error.InvalidConfig;
        if (latents.len != expected) return Error.BufferSizeMismatch;
        const frames_f = @round(@as(f64, duration_sec) * @as(f64, @floatFromInt(self.cfg.sample_rate)));
        const max_f: f64 = @floatFromInt(std.math.maxInt(usize));
        if (!std.math.isFinite(frames_f) or frames_f < 0.0 or frames_f >= max_f) return Error.InvalidConfig;
        const num_audio_frames: usize = @intFromFloat(frames_f);
        const channels: usize = self.cfg.audio_channels;
        const total_pcm = std.math.mul(usize, num_audio_frames, channels) catch return Error.InvalidConfig;
        const pcm = try allocator.alloc(f32, total_pcm);
        errdefer allocator.free(pcm);

        const l_dim: usize = self.cfg.latent_dim;
        for (0..num_audio_frames) |i| {
            const lf = @min((i * latent_frames) / @max(num_audio_frames, 1), latent_frames - 1);
            if (self.weights.vae_proj_w) |vw| {
                for (0..channels) |ch| {
                    var acc: f32 = if (self.weights.vae_proj_b) |vb| vb[ch] else 0.0;
                    const row = vw[ch * l_dim .. (ch + 1) * l_dim];
                    for (0..l_dim) |ld| {
                        acc += row[ld] * latents[ld * latent_frames + lf];
                    }
                    const val = std.math.tanh(acc);
                    if (!std.math.isFinite(val)) return Error.NonFiniteOutput;
                    pcm[i * channels + ch] = val;
                }
            } else {
                for (0..channels) |ch| {
                    var acc: f32 = 0.0;
                    var c_idx: usize = ch;
                    var count: usize = 0;
                    while (c_idx < l_dim) : (c_idx += channels) {
                        acc += latents[c_idx * latent_frames + lf];
                        count += 1;
                    }
                    const val = if (count > 0) std.math.tanh(acc / @as(f32, @floatFromInt(count))) else 0.0;
                    if (!std.math.isFinite(val)) return Error.NonFiniteOutput;
                    pcm[i * channels + ch] = val;
                }
            }
        }
        return pcm;
    }

    /// Full synthetic end-to-end audio generation returning a canonical RIFF/WAVE byte buffer.
    pub fn generateWav(
        self: *const AceMusicPipeline,
        allocator: std.mem.Allocator,
        input: ConditioningInput,
    ) ![]u8 {
        const gen = try self.generateLatents(allocator, input);
        defer allocator.free(gen.latents);

        const pcm = try self.latentsToPcmAlloc(allocator, gen.latents, gen.latent_frames, input.duration_sec);
        defer allocator.free(pcm);

        return wav.writeWavAlloc(allocator, pcm, self.cfg.sample_rate, @intCast(self.cfg.audio_channels), input.wav_format);
    }
};

fn fillPrng(rng: *std.Random.DefaultPrng, slice: []f32, scale: f32) void {
    const r = rng.random();
    for (slice) |*v| v.* = (r.float(f32) * 2.0 - 1.0) * scale;
}

test "AceMusicPipeline end-to-end synthetic WAV generation (Euler, Heun, CFG, determinism)" {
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
        .guidance_scale = 2.0,
        .num_inference_steps = 3,
        .flow_shift = 2.0,
        .qk_norm = true,
        .mlp_swiglu = true,
    };

    var rng = std.Random.DefaultPrng.init(2026);
    var t_w1: [8 * 8]f32 = undefined;
    var t_w2: [8 * 8]f32 = undefined;
    var text_w: [8 * 4]f32 = undefined;
    var pin_w: [8 * 8]f32 = undefined;
    var final_adaln_w: [2 * 8 * 8]f32 = undefined;
    var pout_w: [8 * 8]f32 = undefined;
    var adaln_w: [6 * 8 * 8]f32 = undefined;
    var wqkv: [3 * 8 * 8]f32 = undefined;
    var qn: [4]f32 = @splat(1.0);
    var kn: [4]f32 = @splat(1.0);
    var wo: [8 * 8]f32 = undefined;
    var mlp_in: [2 * 8 * 8]f32 = undefined;
    var mlp_out: [8 * 8]f32 = undefined;

    fillPrng(&rng, &t_w1, 0.1);
    fillPrng(&rng, &t_w2, 0.1);
    fillPrng(&rng, &text_w, 0.15);
    fillPrng(&rng, &pin_w, 0.15);
    fillPrng(&rng, &final_adaln_w, 0.15);
    fillPrng(&rng, &pout_w, 0.15);
    fillPrng(&rng, &adaln_w, 0.15);
    fillPrng(&rng, &wqkv, 0.15);
    fillPrng(&rng, &wo, 0.15);
    fillPrng(&rng, &mlp_in, 0.15);
    fillPrng(&rng, &mlp_out, 0.15);

    const blocks = [_]dit.block.DitBlockWeights{.{
        .adaln_w = &adaln_w,
        .wqkv = &wqkv,
        .q_norm_w = &qn,
        .k_norm_w = &kn,
        .wo = &wo,
        .w_mlp_in = &mlp_in,
        .w_mlp_out = &mlp_out,
    }};

    const pipe = try AceMusicPipeline.init(cfg, .{
        .time_mlp = .{
            .fc1 = .{ .in_dim = 8, .out_dim = 8, .weight = &t_w1 },
            .fc2 = .{ .in_dim = 8, .out_dim = 8, .weight = &t_w2 },
        },
        .text_proj = .{ .in_dim = 4, .out_dim = 8, .weight = &text_w },
        .patch_in = .{ .in_dim = 8, .out_dim = 8, .weight = &pin_w },
        .final_adaln = .{ .in_dim = 8, .out_dim = 16, .weight = &final_adaln_w },
        .patch_out = .{ .in_dim = 8, .out_dim = 8, .weight = &pout_w },
        .blocks = &blocks,
    });

    const text = [_]f32{ 0.5, -0.3, 0.8, 0.2 };
    const wav_euler_a = try pipe.generateWav(allocator, .{
        .text_embeds = &text,
        .duration_sec = 0.25,
        .scheduler = .euler,
        .seed = 99,
        .wav_format = .f32,
    });
    defer allocator.free(wav_euler_a);

    const wav_euler_b = try pipe.generateWav(allocator, .{
        .text_embeds = &text,
        .duration_sec = 0.25,
        .scheduler = .euler,
        .seed = 99,
        .wav_format = .f32,
    });
    defer allocator.free(wav_euler_b);

    // Deterministic for identical seed.
    try std.testing.expectEqualSlices(u8, wav_euler_a, wav_euler_b);

    const info = try wav.parseWav(wav_euler_a);
    try std.testing.expectEqual(@as(u32, 8_000), info.sample_rate);
    try std.testing.expectEqual(@as(u16, 2), info.channels);
    try std.testing.expectEqual(@as(usize, 2_000), info.num_frames);

    const dec = try wav.decodeSamplesAlloc(allocator, wav_euler_a, info);
    defer allocator.free(dec);
    for (dec) |s| try std.testing.expect(std.math.isFinite(s) and @abs(s) <= 1.0);

    // Heun scheduler + PCM16 produces a valid, distinct WAV buffer.
    const wav_heun = try pipe.generateWav(allocator, .{
        .text_embeds = &text,
        .duration_sec = 0.25,
        .scheduler = .heun,
        .seed = 99,
        .wav_format = .pcm16,
    });
    defer allocator.free(wav_heun);
    const info_h = try wav.parseWav(wav_heun);
    try std.testing.expectEqual(wav.SampleFormat.pcm16, info_h.format);
    try std.testing.expectEqual(@as(usize, 2_000), info_h.num_frames);

    // Different guidance scale alters latents.
    const l_cfg1 = try pipe.generateLatents(allocator, .{ .text_embeds = &text, .duration_sec = 0.25, .guidance_scale = 1.0, .seed = 7 });
    defer allocator.free(l_cfg1.latents);
    const l_cfg3 = try pipe.generateLatents(allocator, .{ .text_embeds = &text, .duration_sec = 0.25, .guidance_scale = 3.0, .seed = 7 });
    defer allocator.free(l_cfg3.latents);
    var delta: f32 = 0.0;
    for (l_cfg1.latents, l_cfg3.latents) |a, b| delta += @abs(a - b);
    try std.testing.expect(delta > 1e-4);

    try std.testing.expectError(Error.InvalidConfig, pipe.latentsToPcmAlloc(allocator, &.{}, 0, 0.25));
    try std.testing.expectError(config.Error.InvalidAceMusicConfig, pipe.latentsToPcmAlloc(allocator, l_cfg1.latents, l_cfg1.latent_frames, -1.0));
    try std.testing.expectError(config.Error.InvalidAceMusicConfig, pipe.latentsToPcmAlloc(allocator, l_cfg1.latents, l_cfg1.latent_frames, std.math.nan(f32)));
    try std.testing.expectError(config.Error.InvalidAceMusicConfig, pipe.latentsToPcmAlloc(allocator, l_cfg1.latents, l_cfg1.latent_frames, pipe.cfg.max_duration_sec + 1.0));
}
