//! OpenAI-compatible `/v1/audio/generations` HTTP request parser and execution helper (`§10E`).

const std = @import("std");
const dit = @import("../model/dit/mod.zig");
const ace_music = @import("../model/ace_music/mod.zig");

pub const Error = error{
    InvalidJsonBody,
    InvalidRequestField,
    ModelNotFound,
    OutOfMemory,
};

pub const AudioGenRequest = struct {
    allocator: std.mem.Allocator,
    model: []u8,
    prompt: []u8,
    duration_sec: f32 = 1.0,
    guidance_scale: ?f32 = null,
    num_steps: ?u32 = null,
    scheduler: dit.scheduler.SchedulerKind = .euler,
    seed: u64 = 0,
    wav_format: ace_music.wav.SampleFormat = .pcm16,

    pub fn deinit(self: *AudioGenRequest) void {
        self.allocator.free(self.model);
        self.allocator.free(self.prompt);
    }
};

pub const AudioGenResult = struct {
    wav_bytes: []u8,
    sample_rate: u32,
    channels: u32,
    duration_sec: f32,
    format: ace_music.wav.SampleFormat,

    pub fn deinit(self: *AudioGenResult, allocator: std.mem.Allocator) void {
        allocator.free(self.wav_bytes);
    }
};

fn jsonF32(v: std.json.Value) ?f32 {
    const f: f32 = switch (v) {
        .float => |x| @floatCast(x),
        .integer => |x| @floatFromInt(x),
        else => return null,
    };
    if (!std.math.isFinite(f)) return null;
    return f;
}

fn jsonU64(v: std.json.Value) ?u64 {
    return switch (v) {
        .integer => |x| if (x >= 0) @intCast(x) else null,
        .number_string => |s| std.fmt.parseInt(u64, s, 10) catch null,
        else => null,
    };
}

pub fn parseAudioGenRequest(
    allocator: std.mem.Allocator,
    body: []const u8,
    default_model: []const u8,
) !AudioGenRequest {
    var parsed = std.json.parseFromSlice(std.json.Value, allocator, body, .{}) catch {
        return Error.InvalidJsonBody;
    };
    defer parsed.deinit();
    if (parsed.value != .object) return Error.InvalidJsonBody;
    const obj = parsed.value.object;

    const prompt_val = obj.get("prompt") orelse return Error.InvalidRequestField;
    if (prompt_val != .string or std.mem.trim(u8, prompt_val.string, " \t\r\n").len == 0) {
        return Error.InvalidRequestField;
    }

    const model_str = if (obj.get("model")) |m| switch (m) {
        .null => default_model,
        .string => |s| blk: {
            if (s.len == 0) break :blk default_model;
            break :blk s;
        },
        else => return Error.InvalidRequestField,
    } else default_model;

    var duration_sec: f32 = 1.0;
    if (obj.get("duration_sec") orelse obj.get("duration")) |dv| {
        const d = jsonF32(dv) orelse return Error.InvalidRequestField;
        if (!(d > 0.0)) return Error.InvalidRequestField;
        duration_sec = d;
    }

    var guidance_scale: ?f32 = null;
    if (obj.get("guidance_scale")) |gv| {
        const g = jsonF32(gv) orelse return Error.InvalidRequestField;
        if (g < 0.0) return Error.InvalidRequestField;
        guidance_scale = g;
    }

    var num_steps: ?u32 = null;
    if (obj.get("num_inference_steps") orelse obj.get("steps")) |sv| {
        const s = jsonU64(sv) orelse return Error.InvalidRequestField;
        if (s == 0 or s > std.math.maxInt(u32)) return Error.InvalidRequestField;
        num_steps = @intCast(s);
    }

    var scheduler: dit.scheduler.SchedulerKind = .euler;
    if (obj.get("scheduler")) |sch| {
        if (sch != .string) return Error.InvalidRequestField;
        if (std.ascii.eqlIgnoreCase(sch.string, "euler")) {
            scheduler = .euler;
        } else if (std.ascii.eqlIgnoreCase(sch.string, "heun")) {
            scheduler = .heun;
        } else {
            return Error.InvalidRequestField;
        }
    }

    var wav_format: ace_music.wav.SampleFormat = .pcm16;
    if (obj.get("response_format")) |rf| {
        if (rf != .string) return Error.InvalidRequestField;
        if (std.ascii.eqlIgnoreCase(rf.string, "wav") or std.ascii.eqlIgnoreCase(rf.string, "pcm16")) {
            wav_format = .pcm16;
        } else if (std.ascii.eqlIgnoreCase(rf.string, "f32") or std.ascii.eqlIgnoreCase(rf.string, "wav_f32")) {
            wav_format = .f32;
        } else {
            return Error.InvalidRequestField;
        }
    }

    var seed: u64 = 0;
    if (obj.get("seed")) |sv| {
        seed = jsonU64(sv) orelse return Error.InvalidRequestField;
    }

    const model_copy = try allocator.dupe(u8, model_str);
    errdefer allocator.free(model_copy);
    const prompt_copy = try allocator.dupe(u8, prompt_val.string);
    return .{
        .allocator = allocator,
        .model = model_copy,
        .prompt = prompt_copy,
        .duration_sec = duration_sec,
        .guidance_scale = guidance_scale,
        .num_steps = num_steps,
        .scheduler = scheduler,
        .seed = seed,
        .wav_format = wav_format,
    };
}

/// Runs an end-to-end `/v1/audio/generations` request on a loaded `AceMusicPipeline`.
pub fn handleAudioGeneration(
    allocator: std.mem.Allocator,
    pipe: *const ace_music.pipeline.AceMusicPipeline,
    body: []const u8,
    default_model: []const u8,
) !AudioGenResult {
    var req = try parseAudioGenRequest(allocator, body, default_model);
    defer req.deinit();

    if (default_model.len > 0 and !std.mem.eql(u8, req.model, default_model)) {
        return Error.ModelNotFound;
    }

    const text_emb = try ace_music.loader.textToEmbedAlloc(allocator, req.prompt, pipe.cfg.text_embed_dim);
    defer allocator.free(text_emb);

    const wav_bytes = try pipe.generateWav(allocator, .{
        .text_embeds = text_emb,
        .duration_sec = req.duration_sec,
        .guidance_scale = req.guidance_scale,
        .num_steps = req.num_steps,
        .scheduler = req.scheduler,
        .seed = req.seed,
        .wav_format = req.wav_format,
    });
    return .{
        .wav_bytes = wav_bytes,
        .sample_rate = pipe.cfg.sample_rate,
        .channels = pipe.cfg.audio_channels,
        .duration_sec = req.duration_sec,
        .format = req.wav_format,
    };
}

/// Formats an HTTP/1.1 binary `audio/wav` response.
pub fn formatHttpWavResponse(
    allocator: std.mem.Allocator,
    status: []const u8,
    wav_bytes: []const u8,
    keep_alive: bool,
) ![]u8 {
    const conn = if (keep_alive) "keep-alive" else "close";
    const hdr = try std.fmt.allocPrint(
        allocator,
        "HTTP/1.1 {s}\r\nContent-Type: audio/wav\r\nContent-Length: {d}\r\nAccess-Control-Allow-Origin: *\r\nConnection: {s}\r\n\r\n",
        .{ status, wav_bytes.len, conn },
    );
    defer allocator.free(hdr);
    const out = try allocator.alloc(u8, hdr.len + wav_bytes.len);
    @memcpy(out[0..hdr.len], hdr);
    @memcpy(out[hdr.len..], wav_bytes);
    return out;
}

test "parseAudioGenRequest validates fields and rejects invalid payloads" {
    const allocator = std.testing.allocator;
    const valid =
        \\{"model":"ace-music-v1-flash","prompt":"upbeat electronic bassline","duration_sec":0.25,"guidance_scale":2.5,"steps":4,"scheduler":"heun","seed":42,"response_format":"wav"}
    ;
    var req = try parseAudioGenRequest(allocator, valid, "default");
    defer req.deinit();
    try std.testing.expectEqualStrings("ace-music-v1-flash", req.model);
    try std.testing.expectEqualStrings("upbeat electronic bassline", req.prompt);
    try std.testing.expectApproxEqAbs(@as(f32, 0.25), req.duration_sec, 1e-6);
    try std.testing.expectEqual(@as(?u32, 4), req.num_steps);
    try std.testing.expectEqual(dit.scheduler.SchedulerKind.heun, req.scheduler);
    try std.testing.expectEqual(@as(u64, 42), req.seed);
    try std.testing.expectEqual(ace_music.wav.SampleFormat.pcm16, req.wav_format);

    try std.testing.expectError(Error.InvalidJsonBody, parseAudioGenRequest(allocator, "{not-json", "m"));
    try std.testing.expectError(Error.InvalidRequestField, parseAudioGenRequest(allocator, "{}", "m"));
    try std.testing.expectError(Error.InvalidRequestField, parseAudioGenRequest(allocator, "{\"prompt\":\"   \"}", "m"));
    try std.testing.expectError(Error.InvalidRequestField, parseAudioGenRequest(allocator, "{\"prompt\":\"x\",\"duration_sec\":-1}", "m"));
    try std.testing.expectError(Error.InvalidRequestField, parseAudioGenRequest(allocator, "{\"prompt\":\"x\",\"scheduler\":\"ddpm\"}", "m"));
    try std.testing.expectError(Error.InvalidRequestField, parseAudioGenRequest(allocator, "{\"prompt\":\"x\",\"response_format\":\"mp3\"}", "m"));

    // Preserve full u64 seed range above maxInt(i64).
    var max_seed_req = try parseAudioGenRequest(allocator, "{\"prompt\":\"x\",\"seed\":18446744073709551615}", "m");
    defer max_seed_req.deinit();
    try std.testing.expectEqual(std.math.maxInt(u64), max_seed_req.seed);
    try std.testing.expectError(Error.InvalidRequestField, parseAudioGenRequest(allocator, "{\"prompt\":\"x\",\"seed\":18446744073709551616}", "m"));
}

test "handleAudioGeneration end-to-end returns valid HTTP audio/wav response" {
    const allocator = std.testing.allocator;
    const safetensors = @import("../loader/safetensors.zig");
    const cfg = ace_music.config.AceMusicConfig{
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
        .qk_norm = true,
        .mlp_swiglu = true,
    };
    const st_bytes = try ace_music.loader.buildSyntheticSafetensorsAlloc(allocator, &cfg, "transformer.", .f16, true, 55);
    defer allocator.free(st_bytes);
    var st = try safetensors.SafetensorsFile.fromSlice(allocator, st_bytes);
    defer st.deinit();
    var weights = try ace_music.loader.loadFromSafetensors(allocator, &st, &cfg);
    defer weights.deinit();
    const pipe = try ace_music.pipeline.AceMusicPipeline.init(cfg, weights.asAceMusicWeights(&cfg));

    var res = try handleAudioGeneration(
        allocator,
        &pipe,
        "{\"prompt\":\"cinematic piano chord\",\"duration_sec\":0.2,\"scheduler\":\"euler\",\"seed\":9,\"response_format\":\"wav\"}",
        "ace-music-v1-flash",
    );
    defer res.deinit(allocator);

    // Explicit matching model succeeds; null defaults cleanly; unserved model returns ModelNotFound.
    var res_match = try handleAudioGeneration(
        allocator,
        &pipe,
        "{\"model\":\"ace-music-v1-flash\",\"prompt\":\"chord\",\"duration_sec\":0.1}",
        "ace-music-v1-flash",
    );
    defer res_match.deinit(allocator);

    var res_null = try handleAudioGeneration(
        allocator,
        &pipe,
        "{\"model\":null,\"prompt\":\"chord\",\"duration_sec\":0.1}",
        "ace-music-v1-flash",
    );
    defer res_null.deinit(allocator);

    try std.testing.expectError(
        Error.ModelNotFound,
        handleAudioGeneration(
            allocator,
            &pipe,
            "{\"model\":\"other-model\",\"prompt\":\"chord\",\"duration_sec\":0.1}",
            "ace-music-v1-flash",
        ),
    );

    const info = try ace_music.wav.parseWav(res.wav_bytes);
    try std.testing.expectEqual(ace_music.wav.SampleFormat.pcm16, info.format);
    try std.testing.expectEqual(@as(usize, 1_600), info.num_frames);

    const http_resp = try formatHttpWavResponse(allocator, "200 OK", res.wav_bytes, true);
    defer allocator.free(http_resp);
    try std.testing.expect(std.mem.startsWith(u8, http_resp, "HTTP/1.1 200 OK\r\nContent-Type: audio/wav\r\n"));
    const body_start = std.mem.indexOf(u8, http_resp, "\r\n\r\n").? + 4;
    try std.testing.expectEqualSlices(u8, res.wav_bytes, http_resp[body_start..]);
}
