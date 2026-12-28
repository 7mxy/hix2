const std = @import("std");
const util = @import("util");
const model_config = @import("../loader/model_config.zig");
const mm = @import("multimodal_decode.zig");
const video_group = @import("video_group.zig");
const video_container = @import("video_container.zig");
const vcn = @import("../hal/vcn.zig");
const telemetry = @import("../gpu/telemetry.zig");
const mistral5_tools = @import("../model/mistral5/tools.zig");
const tool_calls_mod = @import("tool_calls.zig");
const grammar_mask = @import("grammar_mask.zig");

pub const SamplingParams = util.sampling.SamplingParams;
pub const ChatTemplate = model_config.ChatTemplateKind;
pub const ResponseFormat = struct {
    kind: grammar_mask.ConstraintKind = .none,
    schema_json: ?[]u8 = null,

    pub fn deinit(self: *ResponseFormat, allocator: std.mem.Allocator) void {
        if (self.schema_json) |s| allocator.free(s);
        self.* = .{};
    }
};

/// Default maximum completion tokens for HTTP API requests when `max_tokens` /
/// `max_completion_tokens` is omitted or `null` (engines still bound generation
/// by their active `max_seq_len`).
pub const DEFAULT_API_MAX_TOKENS: u32 = 16384;

pub const RouteKind = enum {
    health,
    models,
    metrics,
    debug_profile,
    completions,
    chat_completions,
    anthropic_messages,
    spotlight_probe,
    spotlight,
    decisions_probe,
    decisions,
    audio_generations,
    cors_preflight,
    not_found,
};

pub const EngineMetricsSnapshot = struct {
    active_requests: usize = 0,
    waiting_requests: usize = 0,
    max_active_seqs: usize = 8,
    tp_world: u32 = 1,
    kv_blocks_free: usize = 0,
    kv_blocks_total: usize = 0,
    total_radix_hits: u64 = 0,
    total_prefill_tokens_saved: u64 = 0,
    total_prefill_tokens_computed: u64 = 0,
    total_decode_steps: u64 = 0,
    total_megakernel_steps: u64 = 0,
    total_spec_steps: u64 = 0,
    total_spec_proposed: u64 = 0,
    total_spec_accepted: u64 = 0,
    total_suffix_proposals: u64 = 0,
    total_suffix_accepted: u64 = 0,
    total_vision_calls: u64 = 0,
    total_vcn_decodes: u64 = 0,
    total_metal_media_decodes: u64 = 0,
    total_preemptions: u64 = 0,
    total_radix_evictions: u64 = 0,
    total_ragged_steps: u64 = 0,
    total_requests_completed: u64 = 0,
    total_requests_cancelled: u64 = 0,
    moe_offload_vram_mb: usize = 0,
    moe_offload_hits: u64 = 0,
    moe_offload_demand_misses: u64 = 0,
    moe_offload_misses_h2d: u64 = 0,
    moe_offload_lookahead_prefetches: u64 = 0,
    moe_offload_lookahead_hits: u64 = 0,
    moe_offload_cpu_cold_evals: u64 = 0,
    moe_offload_rebalances: u64 = 0,
};

pub const ServerMetricsSnapshot = struct {
    engine: EngineMetricsSnapshot = .{},
    active_connections: usize = 0,
    http_err_400: u64 = 0,
    http_err_413: u64 = 0,
    http_err_422: u64 = 0,
    http_err_500: u64 = 0,
    gpu_telemetry: ?telemetry.TelemetrySnapshot = null,
};

pub const ParsedApiRequest = struct {
    allocator: std.mem.Allocator,
    route: RouteKind,
    model_name: []u8,
    prompt_text: []u8,
    images: []mm.DecodedImage,
    sampling: SamplingParams,
    include_usage: bool = false,
    allow_native_tools: bool = false,
    emit_anthropic_thinking: bool = false,
    response_format: ResponseFormat = .{},

    pub fn deinit(self: *ParsedApiRequest) void {
        self.allocator.free(self.model_name);
        self.allocator.free(self.prompt_text);
        self.response_format.deinit(self.allocator);
        for (self.images) |*img| img.deinit();
        self.allocator.free(self.images);
    }
};

/// Parses OpenAI `response_format: {"type": "text" | "json_object" | "json_schema"}`.
/// Validates `json_schema` immediately via `grammar_mask.CompiledSchema.compileFromJson`
/// so malformed or unsupported schemas fail fast with HTTP 400 before decode begins.
pub fn parseResponseFormat(allocator: std.mem.Allocator, root: std.json.ObjectMap) !ResponseFormat {
    const rf_val = root.get("response_format") orelse return .{};
    if (rf_val == .null) return .{};
    if (rf_val != .object) return error.InvalidJsonBody;
    const type_val = rf_val.object.get("type") orelse return error.InvalidJsonBody;
    if (type_val != .string) return error.InvalidJsonBody;

    if (std.mem.eql(u8, type_val.string, "text")) return .{};
    if (std.mem.eql(u8, type_val.string, "json_object")) {
        return .{ .kind = .json_object };
    }
    if (std.mem.eql(u8, type_val.string, "json_schema")) {
        const js_val = rf_val.object.get("json_schema") orelse return error.InvalidJsonBody;
        if (js_val != .object) return error.InvalidJsonBody;
        const schema_val = js_val.object.get("schema") orelse return error.InvalidJsonBody;
        if (schema_val != .object) return error.InvalidJsonBody;
        const schema_json = try std.json.Stringify.valueAlloc(allocator, schema_val, .{});
        errdefer allocator.free(schema_json);
        var compiled = try grammar_mask.CompiledSchema.compileFromJson(allocator, schema_json);
        compiled.deinit(allocator);
        return .{ .kind = .json_schema, .schema_json = schema_json };
    }
    return error.InvalidJsonBody;
}

fn isDecisionPath(path: []const u8) bool {
    return std.mem.eql(u8, path, "/v1/decisions") or
        std.mem.eql(u8, path, "/decisions/v1/systemone") or
        std.mem.eql(u8, path, "/v1/systemone") or
        std.mem.eql(u8, path, "/alpha/decisions");
}

fn isCorsPath(path: []const u8) bool {
    return std.mem.eql(u8, path, "/v1/spotlight") or
        isDecisionPath(path) or
        std.mem.eql(u8, path, "/v1/audio/generations") or
        std.mem.eql(u8, path, "/v1/chat/completions") or
        std.mem.eql(u8, path, "/v1/completions") or
        std.mem.eql(u8, path, "/v1/messages") or
        std.mem.eql(u8, path, "/v1/models") or
        std.mem.eql(u8, path, "/health");
}

pub fn matchRoute(method: []const u8, target: []const u8) RouteKind {
    const q = std.mem.indexOfScalar(u8, target, '?') orelse target.len;
    const path = target[0..q];
    if (std.mem.eql(u8, method, "OPTIONS") and isCorsPath(path)) return .cors_preflight;
    if (std.mem.eql(u8, method, "GET") and std.mem.eql(u8, path, "/health")) return .health;
    if (std.mem.eql(u8, method, "GET") and std.mem.eql(u8, path, "/v1/models")) return .models;
    if (std.mem.eql(u8, method, "GET") and std.mem.eql(u8, path, "/metrics")) return .metrics;
    if (std.mem.eql(u8, method, "GET") and std.mem.eql(u8, path, "/debug/profile")) return .debug_profile;
    if (std.mem.eql(u8, method, "POST") and std.mem.eql(u8, path, "/v1/completions")) return .completions;
    if (std.mem.eql(u8, method, "POST") and std.mem.eql(u8, path, "/v1/chat/completions")) return .chat_completions;
    if (std.mem.eql(u8, method, "POST") and std.mem.eql(u8, path, "/v1/messages")) return .anthropic_messages;
    if (std.mem.eql(u8, method, "GET") and std.mem.eql(u8, path, "/v1/spotlight")) return .spotlight_probe;
    if (std.mem.eql(u8, method, "POST") and std.mem.eql(u8, path, "/v1/spotlight")) return .spotlight;
    if (std.mem.eql(u8, method, "GET") and isDecisionPath(path)) return .decisions_probe;
    if (std.mem.eql(u8, method, "POST") and isDecisionPath(path)) return .decisions;
    if (std.mem.eql(u8, method, "POST") and std.mem.eql(u8, path, "/v1/audio/generations")) return .audio_generations;
    return .not_found;
}

fn jsonFloat(v: std.json.Value) ?f32 {
    const result: f32 = switch (v) {
        .float => |f| @floatCast(f),
        .integer => |i| @floatFromInt(i),
        .number_string => |s| std.fmt.parseFloat(f32, s) catch return null,
        else => return null,
    };
    if (!std.math.isFinite(result)) return null;
    return result;
}

fn jsonInt(v: std.json.Value) ?i64 {
    return switch (v) {
        .integer => |i| i,
        .number_string => |s| {
            const parsed = std.fmt.parseInt(i64, s, 10) catch return null;
            return parsed;
        },
        else => null,
    };
}

/// Decode a base64 WAV clip into an audio item and add its `<|content_audio|>` marker.
fn appendAudioBase64(
    allocator: std.mem.Allocator,
    b64: []const u8,
    prompt_out: *std.ArrayList(u8),
    imgs_out: *std.ArrayList(mm.DecodedImage),
) !void {
    const raw = mm.decodeBase64(allocator, b64) catch |err| switch (err) {
        error.OutOfMemory => return error.OutOfMemory,
        else => return error.InvalidMediaPayload,
    };
    defer allocator.free(raw);
    const pcm = mm.decodeWav(allocator, raw) catch |err| switch (err) {
        error.OutOfMemory => return error.OutOfMemory,
        else => return error.InvalidMediaPayload,
    };
    errdefer allocator.free(pcm);
    try imgs_out.append(allocator, .{ .allocator = allocator, .width = 0, .height = 0, .rgb = &.{}, .audio_f32 = pcm });
    try prompt_out.appendSlice(allocator, "<|content_audio|>");
}

/// Options of a `video` / `video_url` content part.
const VideoOpts = struct { fps: f32 = 0, audio: bool = true, container: bool = false };

/// `container`: video files are only understood by templates that group frames (LFM3); `audio` follows the soundtrack flag.
fn videoOpts(template: ChatTemplate, obj: std.json.ObjectMap) VideoOpts {
    var o = VideoOpts{ .fps = jsonFps(obj.get("fps")), .container = template == .lfm3 };
    if (obj.get("use_audio_in_video")) |v| if (v == .bool) {
        o.audio = v.bool;
    };
    return o;
}

/// Marks the images appended since `start` as frames of one video clip (grouped later for models that pair frames).
fn tagClip(imgs_out: *std.ArrayList(mm.DecodedImage), start: usize, fps: f32) void {
    for (imgs_out.items[start..]) |*im| {
        im.clip = @intCast(start + 1);
        im.clip_fps = fps;
    }
}

fn jsonFps(v: ?std.json.Value) f32 {
    const x = v orelse return 0;
    return if (jsonFloat(x)) |f| @floatCast(@max(f, 0)) else 0;
}

fn appendImageDataUri(
    allocator: std.mem.Allocator,
    uri: []const u8,
    vopts: VideoOpts,
    prompt_out: *std.ArrayList(u8),
    imgs_out: *std.ArrayList(mm.DecodedImage),
    opts: ParseOpts,
) !void {
    if (uri.len == 0) return error.InvalidDataUri;
    if (!opts.supports_vision) return error.VisionNotSupportedYet;
    if (std.mem.startsWith(u8, uri, "data:video/x-motion-jpeg") or std.mem.startsWith(u8, uri, "data:video/mjpeg")) {
        const raw = mm.parseDataUri(allocator, uri) catch |err| switch (err) {
            error.OutOfMemory => return error.OutOfMemory,
            else => return error.InvalidMediaPayload,
        };
        defer allocator.free(raw);
        // `data:video/x-motion-jpeg;fps=30;base64,...`: the clip's source frame rate (enables long clips + timestamps)
        const header = uri[0 .. std.mem.indexOfScalar(u8, uri, ',') orelse uri.len];
        var fps: f32 = 0;
        if (std.mem.indexOf(u8, header, "fps=")) |p| {
            const tail = header[p + 4 ..];
            const e = std.mem.indexOfScalar(u8, tail, ';') orelse tail.len;
            fps = std.fmt.parseFloat(f32, tail[0..e]) catch 0;
        }
        if (vopts.fps > 0) fps = vopts.fps;
        const frames = try vcn.splitMjpegFrames(allocator, raw, if (fps > 0) 1200 else 32);
        defer allocator.free(frames);
        if (frames.len == 0) return error.InvalidMediaPayload;
        const start = imgs_out.items.len;
        defer tagClip(imgs_out, start, fps);
        if (vopts.container) {
            // Subsample MJPEG frame slices before JPEG decoding so clipped frames are skipped.
            const jinfo = vcn.parseJpegHeader(frames[0]) catch return error.InvalidMediaPayload;
            const plan = try video_group.planClip(allocator, frames.len, fps, jinfo.width, jinfo.height);
            defer allocator.free(plan);
            for (plan) |fi| {
                var img = mm.decodeImageBytesOpts(allocator, frames[fi], opts.allow_vcn_defer) catch |err| switch (err) {
                    error.OutOfMemory => return error.OutOfMemory,
                    else => return error.InvalidMediaPayload,
                };
                img.src_index = @intCast(fi);
                try imgs_out.append(allocator, img);
                try prompt_out.appendSlice(allocator, "<|content_image|>");
            }
        } else {
            for (frames) |frame| {
                const img = mm.decodeImageBytesOpts(allocator, frame, opts.allow_vcn_defer) catch |err| switch (err) {
                    error.OutOfMemory => return error.OutOfMemory,
                    else => return error.InvalidMediaPayload,
                };
                try imgs_out.append(allocator, img);
                try prompt_out.appendSlice(allocator, "<|content_image|>");
            }
        }
        return;
    }
    const is_video_uri = std.mem.startsWith(u8, uri, "data:video/");
    if (is_video_uri and !(std.mem.startsWith(u8, uri, "data:video/mp4") or std.mem.startsWith(u8, uri, "data:video/quicktime") or std.mem.startsWith(u8, uri, "data:video/x-m4v"))) return error.UnsupportedMediaType;
    const raw = mm.parseDataUri(allocator, uri) catch |err| switch (err) {
        error.OutOfMemory => return error.OutOfMemory,
        else => return error.InvalidMediaPayload,
    };
    defer allocator.free(raw);
    if (is_video_uri) {
        if (!vopts.container or !video_container.isContainer(raw)) return error.UnsupportedMediaType;
        try video_container.append(allocator, raw, .{ .fps = vopts.fps, .audio = vopts.audio, .allow_vcn_defer = opts.allow_vcn_defer }, prompt_out, imgs_out);
        return;
    }
    const img = mm.decodeImageBytesOpts(allocator, raw, opts.allow_vcn_defer) catch |err| switch (err) {
        error.OutOfMemory => return error.OutOfMemory,
        error.UnsupportedImageFormat,
        error.UnsupportedPpm,
        error.UnsupportedBmp,
        error.UnsupportedPng,
        => return error.InvalidMediaPayload,
        else => return error.InvalidMediaPayload,
    };
    try imgs_out.append(allocator, img);
    try prompt_out.appendSlice(allocator, "<|content_image|>");
}

fn appendMediaFramesFromArray(
    allocator: std.mem.Allocator,
    items: []const std.json.Value,
    fps: f32,
    prompt_out: *std.ArrayList(u8),
    imgs_out: *std.ArrayList(mm.DecodedImage),
    opts: ParseOpts,
) !void {
    const start = imgs_out.items.len;
    defer tagClip(imgs_out, start, fps);
    for (items) |fv| {
        const uri: []const u8 = switch (fv) {
            .string => |s| s,
            .object => |fo| if (fo.get("url")) |uv| (if (uv == .string) uv.string else "") else "",
            else => "",
        };
        try appendImageDataUri(allocator, uri, .{}, prompt_out, imgs_out, opts);
    }
}

fn appendContentValueEx(
    allocator: std.mem.Allocator,
    val: std.json.Value,
    prompt_out: *std.ArrayList(u8),
    imgs_out: *std.ArrayList(mm.DecodedImage),
    opts: ParseOpts,
    allow_thinking: bool,
) !void {
    switch (val) {
        .string => |s| try prompt_out.appendSlice(allocator, s),
        .array => |arr| {
            for (arr.items) |part| {
                const obj = switch (part) {
                    .object => |o| o,
                    else => continue,
                };
                const ptype = if (obj.get("type")) |tv| switch (tv) {
                    .string => |s| s,
                    else => "",
                } else "";

                if (allow_thinking and std.mem.eql(u8, ptype, "thinking")) {
                    if (obj.get("thinking")) |thinking| {
                        if (thinking == .string) {
                            try prompt_out.appendSlice(allocator, "[THINK]");
                            try prompt_out.appendSlice(allocator, thinking.string);
                            const closed = if (obj.get("closed")) |cv| cv == .bool and cv.bool else true;
                            if (closed) try prompt_out.appendSlice(allocator, "[/THINK]");
                        }
                    }
                } else if (std.mem.eql(u8, ptype, "text")) {
                    if (obj.get("text")) |tx| {
                        if (tx == .string) try prompt_out.appendSlice(allocator, tx.string);
                    }
                } else if (std.mem.eql(u8, ptype, "image_url")) {
                    const iu = obj.get("image_url") orelse return error.InvalidDataUri;
                    const url = switch (iu) {
                        .object => |io| if (io.get("url")) |uv| (if (uv == .string) uv.string else "") else "",
                        .string => |s| s,
                        else => "",
                    };
                    try appendImageDataUri(allocator, url, .{}, prompt_out, imgs_out, opts);
                } else if (std.mem.eql(u8, ptype, "input_audio")) {
                    // OpenAI: {"type":"input_audio","input_audio":{"data":"<base64>","format":"wav"}}
                    if (obj.get("input_audio")) |ia| {
                        if (ia == .object) {
                            if (ia.object.get("data")) |dv| {
                                if (dv == .string) try appendAudioBase64(allocator, dv.string, prompt_out, imgs_out);
                            }
                        }
                    }
                } else if (std.mem.eql(u8, ptype, "audio_url")) {
                    if (obj.get("audio_url")) |au| {
                        const url = switch (au) {
                            .object => |ao| if (ao.get("url")) |uv| (if (uv == .string) uv.string else "") else "",
                            .string => |s| s,
                            else => "",
                        };
                        const comma = std.mem.indexOfScalar(u8, url, ',') orelse return error.InvalidMediaPayload;
                        if (!std.mem.startsWith(u8, url, "data:audio/")) return error.UnsupportedMediaType;
                        try appendAudioBase64(allocator, url[comma + 1 ..], prompt_out, imgs_out);
                    }
                } else if (std.mem.eql(u8, ptype, "video_url")) {
                    if (!opts.supports_vision) return error.VisionNotSupportedYet;
                    if (obj.get("video_url")) |vu| {
                        switch (vu) {
                            .string => |s| try appendImageDataUri(allocator, s, videoOpts(opts.template, obj), prompt_out, imgs_out, opts),
                            .object => |vo| {
                                if (vo.get("frames")) |fv| {
                                    if (fv != .array or fv.array.items.len == 0) return error.InvalidDataUri;
                                    try appendMediaFramesFromArray(allocator, fv.array.items, jsonFps(vo.get("fps")), prompt_out, imgs_out, opts);
                                } else if (vo.get("url")) |uv| {
                                    if (uv != .string) return error.InvalidDataUri;
                                    try appendImageDataUri(allocator, uv.string, videoOpts(opts.template, vo), prompt_out, imgs_out, opts);
                                } else return error.InvalidDataUri;
                            },
                            else => return error.InvalidDataUri,
                        }
                    } else if (obj.get("frames")) |fv| {
                        if (fv != .array or fv.array.items.len == 0) return error.InvalidDataUri;
                        try appendMediaFramesFromArray(allocator, fv.array.items, jsonFps(obj.get("fps")), prompt_out, imgs_out, opts);
                    } else return error.InvalidDataUri;
                } else if (std.mem.eql(u8, ptype, "video")) {
                    if (!opts.supports_vision) return error.VisionNotSupportedYet;
                    if (obj.get("frames")) |fv| {
                        if (fv != .array or fv.array.items.len == 0) return error.InvalidDataUri;
                        try appendMediaFramesFromArray(allocator, fv.array.items, jsonFps(obj.get("fps")), prompt_out, imgs_out, opts);
                    } else if (obj.get("video")) |vv| {
                        switch (vv) {
                            .string => |s| try appendImageDataUri(allocator, s, videoOpts(opts.template, obj), prompt_out, imgs_out, opts),
                            .array => |va| try appendMediaFramesFromArray(allocator, va.items, jsonFps(obj.get("fps")), prompt_out, imgs_out, opts),
                            .object => |vo| {
                                if (vo.get("frames")) |fv| {
                                    if (fv != .array or fv.array.items.len == 0) return error.InvalidDataUri;
                                    try appendMediaFramesFromArray(allocator, fv.array.items, jsonFps(vo.get("fps")), prompt_out, imgs_out, opts);
                                } else if (vo.get("url")) |uv| {
                                    if (uv != .string) return error.InvalidDataUri;
                                    try appendImageDataUri(allocator, uv.string, videoOpts(opts.template, vo), prompt_out, imgs_out, opts);
                                } else return error.InvalidDataUri;
                            },
                            else => return error.InvalidDataUri,
                        }
                    } else return error.InvalidDataUri;
                } else if (std.mem.eql(u8, ptype, "image")) {
                    if (!opts.supports_vision) return error.VisionNotSupportedYet;
                    const src_v = obj.get("source") orelse return error.InvalidDataUri;
                    const src_obj = switch (src_v) {
                        .object => |o| o,
                        else => return error.InvalidDataUri,
                    };
                    if (src_obj.get("type")) |stv| {
                        if (stv != .string or !std.mem.eql(u8, stv.string, "base64")) return error.InvalidDataUri;
                    }
                    const dv = src_obj.get("data") orelse return error.InvalidDataUri;
                    if (dv != .string or dv.string.len == 0) return error.InvalidDataUri;
                    const raw = mm.decodeBase64(allocator, dv.string) catch |err| switch (err) {
                        error.OutOfMemory => return error.OutOfMemory,
                        else => return error.InvalidMediaPayload,
                    };
                    defer allocator.free(raw);
                    const img = mm.decodeImageBytesOpts(allocator, raw, opts.allow_vcn_defer) catch |err| switch (err) {
                        error.OutOfMemory => return error.OutOfMemory,
                        else => return error.InvalidMediaPayload,
                    };
                    try imgs_out.append(allocator, img);
                    try prompt_out.appendSlice(allocator, "<|content_image|>");
                }
            }
        },
        else => {},
    }
}

fn appendContentValue(
    allocator: std.mem.Allocator,
    val: std.json.Value,
    prompt_out: *std.ArrayList(u8),
    imgs_out: *std.ArrayList(mm.DecodedImage),
    opts: ParseOpts,
) !void {
    return appendContentValueEx(allocator, val, prompt_out, imgs_out, opts, false);
}

fn appendChatTurn(
    allocator: std.mem.Allocator,
    prompt: *std.ArrayList(u8),
    role: []const u8,
    content_val: ?std.json.Value,
    images: *std.ArrayList(mm.DecodedImage),
    opts: ParseOpts,
) !void {
    return appendChatTurnEx(allocator, prompt, role, content_val, images, opts, null, null, null);
}

fn extractReasoningText(reasoning_content: ?std.json.Value, reasoning: ?std.json.Value) !?[]const u8 {
    if (reasoning_content) |rc| {
        if (rc != .null) {
            if (rc != .string) return error.InvalidJsonBody;
            return rc.string;
        }
    }
    if (reasoning) |r| {
        if (r != .null) {
            if (r != .string) return error.InvalidJsonBody;
            return r.string;
        }
    }
    return null;
}

/// Resolve the tool name for a `tool` / `tool_result` message by checking an explicit
/// `name` field first, then matching `tool_call_id` / `tool_use_id` against prior assistant
/// `tool_calls` (OpenAI) or `tool_use` content blocks (Anthropic).
fn resolveToolName(messages: []const std.json.Value, explicit_name: ?[]const u8, call_id: ?[]const u8) []const u8 {
    if (explicit_name) |n| if (n.len > 0) return n;
    if (call_id) |cid| if (cid.len > 0) {
        for (messages) |mv| {
            const mo = switch (mv) {
                .object => |o| o,
                else => continue,
            };
            if (mo.get("tool_calls")) |tcv| {
                if (tcv == .array) {
                    for (tcv.array.items) |item| {
                        if (item != .object) continue;
                        const id_v = item.object.get("id") orelse continue;
                        if (id_v != .string or !std.mem.eql(u8, id_v.string, cid)) continue;
                        const fn_obj = if (item.object.get("function")) |fv| (if (fv == .object) fv.object else continue) else item.object;
                        if (fn_obj.get("name")) |nv| if (nv == .string and nv.string.len > 0) return nv.string;
                    }
                }
            }
            if (mo.get("content")) |cv| {
                if (cv == .array) {
                    for (cv.array.items) |part| {
                        if (part != .object) continue;
                        const pt = if (part.object.get("type")) |tv| (if (tv == .string) tv.string else "") else "";
                        if (!std.mem.eql(u8, pt, "tool_use")) continue;
                        const id_v = part.object.get("id") orelse continue;
                        if (id_v != .string or !std.mem.eql(u8, id_v.string, cid)) continue;
                        if (part.object.get("name")) |nv| if (nv == .string and nv.string.len > 0) return nv.string;
                    }
                }
            }
        }
        return cid;
    };
    return "";
}

fn hasToolHistory(messages: []const std.json.Value) bool {
    for (messages) |mv| {
        const mo = switch (mv) {
            .object => |o| o,
            else => continue,
        };
        if (mo.get("role")) |rv| if (rv == .string and std.mem.eql(u8, rv.string, "tool")) return true;
        if (mo.get("tool_calls")) |tcv| if (tcv == .array and tcv.array.items.len > 0) return true;
        if (mo.get("reasoning_content")) |rc| if (rc == .string and rc.string.len > 0) return true;
        if (mo.get("content")) |cv| if (cv == .array) {
            for (cv.array.items) |part| {
                if (part != .object) continue;
                const pt = if (part.object.get("type")) |tv| (if (tv == .string) tv.string else "") else "";
                if (std.mem.eql(u8, pt, "tool_use") or std.mem.eql(u8, pt, "tool_result") or std.mem.eql(u8, pt, "thinking")) return true;
            }
        };
    }
    return false;
}

fn appendReasoningHistory(allocator: std.mem.Allocator, prompt: *std.ArrayList(u8), tpl: ChatTemplate, text: []const u8) !void {
    if (text.len == 0) return;
    switch (tpl) {
        .mistral5 => {
            try prompt.appendSlice(allocator, "[THINK]");
            try prompt.appendSlice(allocator, text);
            try prompt.appendSlice(allocator, "[/THINK]");
        },
        .chatml, .lfm3, .deepseek41 => {
            try prompt.appendSlice(allocator, "<think>");
            try prompt.appendSlice(allocator, text);
            try prompt.appendSlice(allocator, "</think>");
        },
        .muse_glimmer => {
            try prompt.appendSlice(allocator, "<|start|>assistant to=self<|message|>");
            try prompt.appendSlice(allocator, text);
            try prompt.appendSlice(allocator, "<|eom|>");
        },
        .inkling2 => {
            try prompt.appendSlice(allocator, tool_calls_mod.inkling_msg_model);
            try prompt.appendSlice(allocator, tool_calls_mod.inkling_content_thinking);
            try prompt.appendSlice(allocator, text);
            try prompt.appendSlice(allocator, tool_calls_mod.inkling_end_message);
        },
    }
}

fn appendAnthropicContentPart(
    allocator: std.mem.Allocator,
    prompt: *std.ArrayList(u8),
    role: []const u8,
    content_val: std.json.Value,
    images: *std.ArrayList(mm.DecodedImage),
    opts: ParseOpts,
    msgs: []const std.json.Value,
    structured_tools: bool,
    reasoning_text: ?[]const u8,
    tool_calls: ?std.json.Value,
) !void {
    // Handle Anthropic array content containing `thinking`, `tool_use`, or `tool_result` blocks.
    var has_anthropic_blocks = false;
    if (content_val == .array) {
        for (content_val.array.items) |part| {
            if (part != .object) continue;
            const pt = if (part.object.get("type")) |tv| (if (tv == .string) tv.string else "") else "";
            if (std.mem.eql(u8, pt, "thinking") or std.mem.eql(u8, pt, "tool_use") or std.mem.eql(u8, pt, "tool_result")) {
                has_anthropic_blocks = true;
                break;
            }
        }
    }
    if (!has_anthropic_blocks) {
        return appendChatTurnWithTools(allocator, prompt, role, content_val, images, opts, tool_calls, reasoning_text, "", structured_tools);
    }

    if (std.mem.eql(u8, role, "assistant")) {
        var thinking_buf = std.ArrayList(u8).empty;
        defer thinking_buf.deinit(allocator);
        var text_buf = std.ArrayList(u8).empty;
        defer text_buf.deinit(allocator);
        var tool_uses = std.json.Array.init(allocator);
        defer tool_uses.deinit();

        if (reasoning_text) |rt| try thinking_buf.appendSlice(allocator, rt);
        for (content_val.array.items) |part| {
            if (part != .object) continue;
            const pt = if (part.object.get("type")) |tv| (if (tv == .string) tv.string else "") else "";
            if (std.mem.eql(u8, pt, "thinking")) {
                if (part.object.get("thinking")) |th| if (th == .string) try thinking_buf.appendSlice(allocator, th.string);
            } else if (std.mem.eql(u8, pt, "text")) {
                if (part.object.get("text")) |tx| if (tx == .string) try text_buf.appendSlice(allocator, tx.string);
            } else if (std.mem.eql(u8, pt, "tool_use")) {
                try tool_uses.append(part);
            }
        }
        const tv: ?std.json.Value = if (tool_uses.items.len > 0) .{ .array = tool_uses } else tool_calls;
        const cv: ?std.json.Value = if (text_buf.items.len > 0) .{ .string = text_buf.items } else null;
        return appendChatTurnWithTools(allocator, prompt, "assistant", cv, images, opts, tv, if (thinking_buf.items.len > 0) thinking_buf.items else null, "", structured_tools);
    }

    // User turn with mixed `tool_result` and `text`/`image` blocks.
    var trailing_parts = std.json.Array.init(allocator);
    defer trailing_parts.deinit();
    for (content_val.array.items) |part| {
        if (part != .object) continue;
        const pt = if (part.object.get("type")) |tv| (if (tv == .string) tv.string else "") else "";
        if (std.mem.eql(u8, pt, "tool_result")) {
            if (trailing_parts.items.len > 0) {
                try appendChatTurnWithTools(allocator, prompt, "user", .{ .array = trailing_parts }, images, opts, null, null, "", structured_tools);
                trailing_parts.clearRetainingCapacity();
            }
            const tuid = if (part.object.get("tool_use_id")) |iv| (if (iv == .string) iv.string else null) else null;
            const tname = resolveToolName(msgs, null, tuid);
            try appendChatTurnWithTools(allocator, prompt, "tool", part.object.get("content"), images, opts, null, null, tname, structured_tools);
        } else {
            try trailing_parts.append(part);
        }
    }
    if (trailing_parts.items.len > 0) {
        try appendChatTurnWithTools(allocator, prompt, "user", .{ .array = trailing_parts }, images, opts, null, null, "", structured_tools);
    }
}

fn appendChatTurnWithTools(
    allocator: std.mem.Allocator,
    prompt: *std.ArrayList(u8),
    role: []const u8,
    content_val: ?std.json.Value,
    images: *std.ArrayList(mm.DecodedImage),
    opts: ParseOpts,
    tool_calls: ?std.json.Value,
    reasoning_text: ?[]const u8,
    tool_name: []const u8,
    structured_tools: bool,
) !void {
    if (opts.template == .mistral5) {
        if (std.mem.eql(u8, role, "system") or std.mem.eql(u8, role, "developer")) {
            try prompt.appendSlice(allocator, "[SYSTEM_PROMPT]");
            if (content_val) |cv| try appendContentValue(allocator, cv, prompt, images, opts);
            try prompt.appendSlice(allocator, "[/SYSTEM_PROMPT]");
        } else if (std.mem.eql(u8, role, "assistant")) {
            if (reasoning_text) |rt| try appendReasoningHistory(allocator, prompt, .mistral5, rt);
            if (content_val) |cv| try appendContentValueEx(allocator, cv, prompt, images, opts, true);
            if (tool_calls) |tc| try tool_calls_mod.appendToolCallHistory(allocator, prompt, .mistral5, tc);
            try prompt.appendSlice(allocator, "</s>");
        } else if (std.mem.eql(u8, role, "tool")) {
            try tool_calls_mod.appendToolResultOpen(allocator, prompt, .mistral5, tool_name);
            if (content_val) |cv| try appendContentValue(allocator, cv, prompt, images, opts);
            try tool_calls_mod.appendToolResultClose(allocator, prompt, .mistral5);
        } else {
            try prompt.appendSlice(allocator, "[INST]");
            if (content_val) |cv| try appendContentValue(allocator, cv, prompt, images, opts);
            try prompt.appendSlice(allocator, "[/INST]");
        }
        return;
    }
    if (opts.template == .deepseek41) {
        if (std.mem.eql(u8, role, "system") or std.mem.eql(u8, role, "developer")) {
            try prompt.appendSlice(allocator, "<｜System｜>");
            if (content_val) |cv| try appendContentValue(allocator, cv, prompt, images, opts);
        } else if (std.mem.eql(u8, role, "assistant")) {
            try prompt.appendSlice(allocator, "<｜Assistant｜>");
            if (reasoning_text) |rt| try appendReasoningHistory(allocator, prompt, .deepseek41, rt);
            if (content_val) |cv| try appendContentValue(allocator, cv, prompt, images, opts);
            if (tool_calls) |tc| try tool_calls_mod.appendToolCallHistory(allocator, prompt, .deepseek41, tc);
            try prompt.appendSlice(allocator, "<｜end▁of▁sentence｜>");
        } else if (std.mem.eql(u8, role, "tool")) {
            try tool_calls_mod.appendToolResultOpen(allocator, prompt, .deepseek41, tool_name);
            if (content_val) |cv| try appendContentValue(allocator, cv, prompt, images, opts);
            try tool_calls_mod.appendToolResultClose(allocator, prompt, .deepseek41);
        } else {
            try prompt.appendSlice(allocator, "<｜User｜>");
            if (content_val) |cv| try appendContentValue(allocator, cv, prompt, images, opts);
        }
        return;
    }
    if (opts.template == .muse_glimmer) {
        if (std.mem.eql(u8, role, "tool")) {
            try tool_calls_mod.appendToolResultOpen(allocator, prompt, .muse_glimmer, tool_name);
            if (content_val) |cv| try appendContentValue(allocator, cv, prompt, images, opts);
            try tool_calls_mod.appendToolResultClose(allocator, prompt, .muse_glimmer);
            return;
        }
        if (std.mem.eql(u8, role, "assistant") and (structured_tools or reasoning_text != null or (tool_calls != null and tool_calls.? == .array and tool_calls.?.array.items.len > 0))) {
            if (reasoning_text) |rt| try appendReasoningHistory(allocator, prompt, .muse_glimmer, rt);
            if (content_val) |cv| {
                const start_len = prompt.items.len;
                var tmp = std.ArrayList(u8).empty;
                defer tmp.deinit(allocator);
                try appendContentValue(allocator, cv, &tmp, images, opts);
                if (tmp.items.len > 0) {
                    const has_tc = tool_calls != null and tool_calls.? == .array and tool_calls.?.array.items.len > 0;
                    try prompt.appendSlice(allocator, if (has_tc) "<|start|>assistant to=commentary<|message|>" else "<|start|>assistant to=user<|message|>");
                    try prompt.appendSlice(allocator, tmp.items);
                    try prompt.appendSlice(allocator, if (has_tc) "<|eom|>" else "<|eot|>");
                }
                _ = start_len;
            }
            if (tool_calls) |tc| try tool_calls_mod.appendToolCallHistory(allocator, prompt, .muse_glimmer, tc);
            return;
        }
        try prompt.appendSlice(allocator, "<|start|>");
        try prompt.appendSlice(allocator, role);
        try prompt.appendSlice(allocator, "<|message|>");
        if (content_val) |cv| {
            try appendContentValue(allocator, cv, prompt, images, opts);
        }
        try prompt.appendSlice(allocator, "<|eot|>");
        return;
    }
    if (opts.template == .inkling2 and structured_tools) {
        if (std.mem.eql(u8, role, "system") or std.mem.eql(u8, role, "developer")) {
            try prompt.appendSlice(allocator, tool_calls_mod.inkling_msg_system);
            try prompt.appendSlice(allocator, tool_calls_mod.inkling_content_text);
            if (content_val) |cv| try appendContentValue(allocator, cv, prompt, images, opts);
            try prompt.appendSlice(allocator, tool_calls_mod.inkling_end_message);
        } else if (std.mem.eql(u8, role, "assistant")) {
            if (reasoning_text) |rt| try appendReasoningHistory(allocator, prompt, .inkling2, rt);
            if (content_val) |cv| {
                var tmp = std.ArrayList(u8).empty;
                defer tmp.deinit(allocator);
                try appendContentValue(allocator, cv, &tmp, images, opts);
                if (tmp.items.len > 0) {
                    try prompt.appendSlice(allocator, tool_calls_mod.inkling_msg_model);
                    try prompt.appendSlice(allocator, tool_calls_mod.inkling_content_text);
                    try prompt.appendSlice(allocator, tmp.items);
                    try prompt.appendSlice(allocator, tool_calls_mod.inkling_end_message);
                }
            }
            if (tool_calls) |tc| try tool_calls_mod.appendToolCallHistory(allocator, prompt, .inkling2, tc);
        } else if (std.mem.eql(u8, role, "tool")) {
            try tool_calls_mod.appendToolResultOpen(allocator, prompt, .inkling2, tool_name);
            if (content_val) |cv| try appendContentValue(allocator, cv, prompt, images, opts);
            try tool_calls_mod.appendToolResultClose(allocator, prompt, .inkling2);
        } else {
            try prompt.appendSlice(allocator, tool_calls_mod.inkling_msg_user);
            try prompt.appendSlice(allocator, tool_calls_mod.inkling_content_text);
            if (content_val) |cv| try appendContentValue(allocator, cv, prompt, images, opts);
            try prompt.appendSlice(allocator, tool_calls_mod.inkling_end_message);
        }
        return;
    }
    if (std.mem.eql(u8, role, "tool") and (opts.template == .chatml or opts.template == .lfm3)) {
        try tool_calls_mod.appendToolResultOpen(allocator, prompt, opts.template, tool_name);
        if (content_val) |cv| try appendContentValue(allocator, cv, prompt, images, opts);
        try tool_calls_mod.appendToolResultClose(allocator, prompt, opts.template);
        return;
    }
    const start_tag = switch (opts.template) {
        .inkling2 => "<|start|>",
        .chatml, .lfm3 => "<|im_start|>",
        .mistral5, .muse_glimmer, .deepseek41 => unreachable,
    };
    const end_tag = switch (opts.template) {
        .inkling2 => "<|end|>\n",
        .chatml, .lfm3 => "<|im_end|>\n",
        .mistral5, .muse_glimmer, .deepseek41 => unreachable,
    };
    try prompt.appendSlice(allocator, start_tag);
    try prompt.appendSlice(allocator, role);
    try prompt.append(allocator, '\n');
    if (std.mem.eql(u8, role, "assistant")) {
        if (reasoning_text) |rt| try appendReasoningHistory(allocator, prompt, opts.template, rt);
    }
    if (content_val) |cv| {
        try appendContentValue(allocator, cv, prompt, images, opts);
    }
    if (std.mem.eql(u8, role, "assistant")) {
        if (tool_calls) |tc| try tool_calls_mod.appendToolCallHistory(allocator, prompt, opts.template, tc);
    }
    try prompt.appendSlice(allocator, end_tag);
}

fn appendChatTurnEx(
    allocator: std.mem.Allocator,
    prompt: *std.ArrayList(u8),
    role: []const u8,
    content_val: ?std.json.Value,
    images: *std.ArrayList(mm.DecodedImage),
    opts: ParseOpts,
    tool_calls: ?std.json.Value,
    reasoning_content: ?std.json.Value,
    reasoning: ?std.json.Value,
) !void {
    const rt = try extractReasoningText(reasoning_content, reasoning);
    return appendChatTurnWithTools(allocator, prompt, role, content_val, images, opts, tool_calls, rt, "", false);
}

fn appendMistralModelSettings(allocator: std.mem.Allocator, prompt: *std.ArrayList(u8), effort: []const u8) !void {
    try prompt.appendSlice(allocator, "[MODEL_SETTINGS]{\"reasoning_effort\": \"");
    try prompt.appendSlice(allocator, effort);
    try prompt.appendSlice(allocator, "\"}[/MODEL_SETTINGS]");
}

fn appendChatAssistantPrefixOpts(
    allocator: std.mem.Allocator,
    prompt: *std.ArrayList(u8),
    template: ChatTemplate,
    structured_tools: bool,
    enable_thinking: ?bool,
) !void {
    switch (template) {
        .inkling2 => try prompt.appendSlice(allocator, if (structured_tools) tool_calls_mod.inkling_msg_model else "<|start|>assistant\n"),
        .chatml => {
            try prompt.appendSlice(allocator, "<|im_start|>assistant\n");
            if (enable_thinking) |et| try prompt.appendSlice(allocator, if (et) "<think>" else "<think></think>");
        },
        .lfm3 => {
            if (enable_thinking) |et| {
                try prompt.appendSlice(allocator, if (et) "<|im_start|>assistant\n<think>" else "<|im_start|>assistant\n<think></think>");
            } else {
                // Default LFM3 behavior: every assistant turn opens with an empty think block.
                try prompt.appendSlice(allocator, "<|im_start|>assistant\n<think></think>");
            }
        },
        // Mistral-5 begins generation immediately after `[/INST]`.
        .mistral5 => {},
        .muse_glimmer => try prompt.appendSlice(allocator, if (structured_tools) "<|start|>assistant" else "<|start|>assistant to=user<|message|>"),
        .deepseek41 => {
            if (enable_thinking) |et| {
                try prompt.appendSlice(allocator, if (et) "<｜Assistant｜><think>" else "<｜Assistant｜></think>");
            } else {
                try prompt.appendSlice(allocator, "<｜Assistant｜><think>");
            }
        },
    }
}

/// Text emitted once before the first turn (LFM3/Mistral-5/Glimmer templates start with their BOS token).
fn appendChatPromptPrefix(allocator: std.mem.Allocator, prompt: *std.ArrayList(u8), template: ChatTemplate) !void {
    switch (template) {
        .lfm3 => try prompt.appendSlice(allocator, "<|startoftext|>"),
        .mistral5 => try prompt.appendSlice(allocator, "<s>"),
        .muse_glimmer => try prompt.appendSlice(allocator, "<|begin_of_text|>"),
        .deepseek41 => try prompt.appendSlice(allocator, "<｜begin▁of▁sentence｜>"),
        else => {},
    }
}

const muse_glimmer_default_system_turn =
    "<|start|>system<|message|>You are an open source large language model trained by Meta Superintelligence Labs\n\n" ++
    "Knowledge cutoff: 2026-02-28.\n\n" ++
    "Reasoning strength: 512.\n\n" ++
    "- \"user\": messages that end the assistant turn, such as a completed response or clarification question that waits for the user's reply; do not use for pre-tool updates or partial responses.\n\n" ++
    "# Valid recipients: \"user\".<|eot|>";

pub const ParseOpts = struct {
    template: ChatTemplate = .inkling2,
    allow_vcn_defer: bool = true,
    supports_vision: bool = true,
};

pub fn parseApiRequest(allocator: std.mem.Allocator, method: []const u8, target: []const u8, body: []const u8) !ParsedApiRequest {
    return parseApiRequestWithOpts(allocator, method, target, body, "inkling-2-mini", .{});
}

pub fn parseApiRequestWithDefault(
    allocator: std.mem.Allocator,
    method: []const u8,
    target: []const u8,
    body: []const u8,
    default_model_name: []const u8,
) !ParsedApiRequest {
    return parseApiRequestWithOpts(allocator, method, target, body, default_model_name, .{});
}

pub fn parseApiRequestWithTemplate(
    allocator: std.mem.Allocator,
    method: []const u8,
    target: []const u8,
    body: []const u8,
    default_model_name: []const u8,
    template: ChatTemplate,
) !ParsedApiRequest {
    return parseApiRequestWithOpts(allocator, method, target, body, default_model_name, .{ .template = template });
}

pub fn parseApiRequestWithOpts(
    allocator: std.mem.Allocator,
    method: []const u8,
    target: []const u8,
    body: []const u8,
    default_model_name: []const u8,
    opts: ParseOpts,
) !ParsedApiRequest {
    const template = opts.template;
    const route = matchRoute(method, target);
    var model_name: []u8 = try allocator.dupe(u8, default_model_name);
    errdefer allocator.free(model_name);

    var prompt = std.ArrayList(u8).empty;
    errdefer prompt.deinit(allocator);
    var images = std.ArrayList(mm.DecodedImage).empty;
    errdefer {
        for (images.items) |*im| im.deinit();
        images.deinit(allocator);
    }

    var sampling = SamplingParams{ .max_tokens = DEFAULT_API_MAX_TOKENS, .seed = 0x1234_5678_9ABC_DEF0 };
    var include_usage = false;
    var allow_native_tools = false;
    var emit_anthropic_thinking = false;
    var enable_thinking_opt: ?bool = null;
    var mistral_reasoning_effort: []const u8 = "high";
    var mistral_thinking_disabled = false;
    if (route == .health or route == .models or route == .metrics or route == .debug_profile or route == .spotlight_probe or route == .spotlight or route == .decisions_probe or route == .decisions or route == .audio_generations or route == .cors_preflight or route == .not_found or body.len == 0) {
        return .{
            .allocator = allocator,
            .route = route,
            .model_name = model_name,
            .prompt_text = try prompt.toOwnedSlice(allocator),
            .images = try images.toOwnedSlice(allocator),
            .sampling = sampling,
            .include_usage = include_usage,
        };
    }

    var parse_arena = std.heap.ArenaAllocator.init(allocator);
    defer parse_arena.deinit();
    const parsed = std.json.parseFromSlice(std.json.Value, parse_arena.allocator(), body, .{ .parse_numbers = false }) catch |err| switch (err) {
        error.OutOfMemory => return error.OutOfMemory,
        else => return error.InvalidJsonBody,
    };
    const root = switch (parsed.value) {
        .object => |o| o,
        else => return error.InvalidJsonBody,
    };

    if (root.get("model")) |mv| {
        if (mv == .string) {
            allocator.free(model_name);
            model_name = try allocator.dupe(u8, mv.string);
        }
    }
    const max_tok_val: ?std.json.Value = blk: {
        if (root.get("max_tokens")) |mt| {
            if (mt != .null) break :blk mt;
        }
        if (root.get("max_completion_tokens")) |mt2| {
            if (mt2 != .null) break :blk mt2;
        }
        break :blk null;
    };
    if (max_tok_val) |mt| {
        if (jsonInt(mt)) |i| if (i > 0) {
            sampling.max_tokens = @intCast(@min(i, std.math.maxInt(u32)));
        };
    }
    if (root.get("temperature")) |tv| {
        if (jsonFloat(tv)) |f| sampling.temperature = @max(f, 0.0);
    }
    if (root.get("top_p")) |pv| {
        if (jsonFloat(pv)) |f| sampling.top_p = std.math.clamp(f, 0.0, 1.0);
    }
    if (root.get("top_k")) |kv| {
        if (jsonInt(kv)) |i| if (i >= 0) {
            sampling.top_k = @intCast(@min(i, std.math.maxInt(u32)));
        };
    }
    if (root.get("seed")) |sv| {
        if (jsonInt(sv)) |i| sampling.seed = @bitCast(i);
    }
    if (root.get("stream")) |stv| {
        if (stv == .bool) sampling.stream = stv.bool;
    }
    if (root.get("steer_alpha")) |sav| {
        if (sav == .null) {
            sampling.steer_alpha = null;
        } else if (jsonFloat(sav)) |f| {
            if (!std.math.isFinite(f)) return error.InvalidJsonBody;
            sampling.steer_alpha = f;
        } else {
            return error.InvalidJsonBody;
        }
    }
    if (root.get("stream_options")) |sov| {
        if (sov == .object) {
            if (sov.object.get("include_usage")) |iuv| {
                if (iuv == .bool) include_usage = iuv.bool;
            }
        }
    }
    if (route == .chat_completions or route == .anthropic_messages) {
        if (root.get("enable_thinking")) |enable_value| {
            if (enable_value != .bool) return error.InvalidJsonBody;
            enable_thinking_opt = enable_value.bool;
            if (template == .mistral5 and !enable_value.bool) {
                mistral_reasoning_effort = "low";
                mistral_thinking_disabled = true;
            }
        }
        if (route == .anthropic_messages) {
            if (root.get("thinking")) |tv| {
                if (tv == .object) {
                    if (tv.object.get("type")) |tt| {
                        if (tt == .string and (std.mem.eql(u8, tt.string, "enabled") or std.mem.eql(u8, tt.string, "adaptive"))) {
                            emit_anthropic_thinking = true;
                            if (enable_thinking_opt == null) enable_thinking_opt = true;
                        } else if (tt == .string and std.mem.eql(u8, tt.string, "disabled")) {
                            enable_thinking_opt = false;
                            if (template == .mistral5) {
                                mistral_reasoning_effort = "low";
                                mistral_thinking_disabled = true;
                            }
                        }
                    }
                }
            }
        }
        if (template == .mistral5) {
            if (root.get("reasoning_effort")) |effort_value| {
                if (effort_value != .null) {
                    if (effort_value != .string) return error.InvalidJsonBody;
                    const effort = effort_value.string;
                    if (std.mem.eql(u8, effort, "low") or std.mem.eql(u8, effort, "minimal")) {
                        mistral_reasoning_effort = "low";
                    } else if (std.mem.eql(u8, effort, "high") or std.mem.eql(u8, effort, "medium")) {
                        mistral_reasoning_effort = "high";
                    } else if (std.mem.eql(u8, effort, "max") or std.mem.eql(u8, effort, "xhigh")) {
                        mistral_reasoning_effort = "max";
                    } else if (std.mem.eql(u8, effort, "none")) {
                        mistral_reasoning_effort = "low";
                        mistral_thinking_disabled = true;
                    } else {
                        return error.InvalidJsonBody;
                    }
                }
            }
        }
    }

    var active_tools: ?std.json.Value = null;
    var tool_choice_hint_buf: [256]u8 = undefined;
    var tool_choice_hint: ?[]const u8 = null;
    if (route == .chat_completions or route == .anthropic_messages) {
        var tools_disabled = false;
        if (root.get("tool_choice")) |choice| {
            switch (choice) {
                .null => {},
                .string => |s| {
                    if (std.mem.eql(u8, s, "none")) {
                        tools_disabled = true;
                    } else if (std.mem.eql(u8, s, "auto")) {
                        // default
                    } else if (std.mem.eql(u8, s, "required") or std.mem.eql(u8, s, "any")) {
                        if (template == .mistral5) return error.InvalidJsonBody;
                        tool_choice_hint = "You must call at least one tool in your response.";
                    } else {
                        return error.InvalidJsonBody;
                    }
                },
                .object => |co| {
                    const ct = if (co.get("type")) |tv| (if (tv == .string) tv.string else return error.InvalidJsonBody) else return error.InvalidJsonBody;
                    if (std.mem.eql(u8, ct, "none")) {
                        tools_disabled = true;
                    } else if (std.mem.eql(u8, ct, "auto")) {
                        // default
                    } else if (template == .mistral5) {
                        return error.InvalidJsonBody;
                    } else if (std.mem.eql(u8, ct, "any")) {
                        tool_choice_hint = "You must call at least one tool in your response.";
                    } else if (std.mem.eql(u8, ct, "tool")) {
                        const nv = co.get("name") orelse return error.InvalidJsonBody;
                        if (nv != .string or nv.string.len == 0) return error.InvalidJsonBody;
                        tool_choice_hint = std.fmt.bufPrint(&tool_choice_hint_buf, "You must call the tool \"{s}\".", .{nv.string}) catch null;
                    } else if (std.mem.eql(u8, ct, "function")) {
                        const fv = co.get("function") orelse return error.InvalidJsonBody;
                        if (fv != .object) return error.InvalidJsonBody;
                        const nv = fv.object.get("name") orelse return error.InvalidJsonBody;
                        if (nv != .string or nv.string.len == 0) return error.InvalidJsonBody;
                        tool_choice_hint = std.fmt.bufPrint(&tool_choice_hint_buf, "You must call the tool \"{s}\".", .{nv.string}) catch null;
                    } else {
                        return error.InvalidJsonBody;
                    }
                },
                else => return error.InvalidJsonBody,
            }
        }
        if (root.get("tools")) |tools_value| {
            if (tools_value != .null) {
                if (tools_value != .array) return error.InvalidJsonBody;
                if (!tools_disabled and tools_value.array.items.len > 0) {
                    active_tools = tools_value;
                    allow_native_tools = true;
                }
            }
        }
    }

    var response_format = try parseResponseFormat(allocator, root);
    errdefer response_format.deinit(allocator);

    switch (route) {
        .completions => {
            if (root.get("prompt")) |pv| {
                if (pv == .string) {
                    try prompt.appendSlice(allocator, pv.string);
                } else if (pv == .array and pv.array.items.len > 0) {
                    if (pv.array.items[0] == .string) try prompt.appendSlice(allocator, pv.array.items[0].string);
                }
            }
        },
        .chat_completions => {
            try appendChatPromptPrefix(allocator, &prompt, template);
            var speech_sys: []const u8 = "";
            var speech_marker: []const u8 = "";
            if (template == .lfm3) {
                if (root.get("modalities")) |mv| if (mv == .array) {
                    var has_audio = false;
                    var has_text = false;
                    for (mv.array.items) |it| if (it == .string) {
                        if (std.mem.eql(u8, it.string, "audio")) has_audio = true;
                        if (std.mem.eql(u8, it.string, "text")) has_text = true;
                    };
                    if (has_audio) {
                        sampling.speech = if (has_text) 1 else 2;
                        var male = false;
                        if (root.get("audio")) |av| if (av == .object) if (av.object.get("voice")) |vv| if (vv == .string) {
                            male = std.mem.indexOf(u8, vv.string, "male") != null and std.mem.indexOf(u8, vv.string, "female") == null;
                        };
                        speech_sys = if (has_text) "Respond with interleaved text and audio." else if (male) "Perform TTS in American English using a male voice." else "Perform TTS in American English using a female voice.";
                        speech_marker = if (has_text) "<|mixed_start|>" else "<|audio_start|>";
                    }
                };
            }
            const msgs_slice: []const std.json.Value = if (root.get("messages")) |mv| (if (mv == .array) mv.array.items else &.{}) else &.{};
            const structured_tools = allow_native_tools or (msgs_slice.len > 0 and hasToolHistory(msgs_slice));
            var tools_emitted = false;
            var mistral_settings_emitted = false;

            // For non-Mistral/non-Inkling families without a leading system turn, inject tools in a synthetic system block.
            const has_system_msg = msgs_slice.len > 0 and msgs_slice[0] == .object and blk: {
                const rv = msgs_slice[0].object.get("role") orelse break :blk false;
                break :blk rv == .string and (std.mem.eql(u8, rv.string, "system") or std.mem.eql(u8, rv.string, "developer"));
            };
            if (active_tools) |tv| {
                if (template == .inkling2) {
                    try tool_calls_mod.appendToolsDeclaration(allocator, &prompt, .inkling2, tv, tool_choice_hint);
                    tools_emitted = true;
                } else if (!has_system_msg and template != .mistral5 and template != .muse_glimmer) {
                    switch (template) {
                        .chatml, .lfm3 => {
                            try prompt.appendSlice(allocator, "<|im_start|>system\n");
                            if (speech_sys.len > 0) {
                                try prompt.appendSlice(allocator, speech_sys);
                                try prompt.appendSlice(allocator, "\n\n");
                            }
                            try tool_calls_mod.appendToolsDeclaration(allocator, &prompt, template, tv, tool_choice_hint);
                            try prompt.appendSlice(allocator, "<|im_end|>\n");
                        },
                        .deepseek41 => {
                            try prompt.appendSlice(allocator, "<｜System｜>");
                            try tool_calls_mod.appendToolsDeclaration(allocator, &prompt, .deepseek41, tv, tool_choice_hint);
                        },
                        else => unreachable,
                    }
                    tools_emitted = true;
                }
            }

            if (root.get("messages")) |msgs_v| {
                if (msgs_v == .array) {
                    var first = true;
                    for (msgs_v.array.items) |msg_v| {
                        const m_obj = switch (msg_v) {
                            .object => |o| o,
                            else => continue,
                        };
                        const role = if (m_obj.get("role")) |rv| (if (rv == .string) rv.string else "user") else "user";
                        if (first and speech_sys.len > 0 and !tools_emitted) {
                            if (std.mem.eql(u8, role, "system") and m_obj.get("content") != null and m_obj.get("content").? == .string) {
                                try prompt.appendSlice(allocator, "<|im_start|>system\n");
                                try prompt.appendSlice(allocator, m_obj.get("content").?.string);
                                try prompt.append(allocator, '\n');
                                try prompt.appendSlice(allocator, speech_sys);
                                if (active_tools) |tv| {
                                    try prompt.appendSlice(allocator, "\n\n");
                                    try tool_calls_mod.appendToolsDeclaration(allocator, &prompt, template, tv, tool_choice_hint);
                                    tools_emitted = true;
                                }
                                try prompt.appendSlice(allocator, "<|im_end|>\n");
                                first = false;
                                continue;
                            }
                            try prompt.appendSlice(allocator, "<|im_start|>system\n");
                            try prompt.appendSlice(allocator, speech_sys);
                            try prompt.appendSlice(allocator, "<|im_end|>\n");
                        }
                        if (first and !tools_emitted and active_tools != null and (std.mem.eql(u8, role, "system") or std.mem.eql(u8, role, "developer"))) {
                            const tv = active_tools.?;
                            if (template == .chatml or template == .lfm3) {
                                try prompt.appendSlice(allocator, "<|im_start|>system\n");
                                if (m_obj.get("content")) |cv| try appendContentValue(allocator, cv, &prompt, &images, opts);
                                try prompt.appendSlice(allocator, "\n\n");
                                try tool_calls_mod.appendToolsDeclaration(allocator, &prompt, template, tv, tool_choice_hint);
                                try prompt.appendSlice(allocator, "<|im_end|>\n");
                                tools_emitted = true;
                                first = false;
                                continue;
                            } else if (template == .deepseek41) {
                                try prompt.appendSlice(allocator, "<｜System｜>");
                                if (m_obj.get("content")) |cv| try appendContentValue(allocator, cv, &prompt, &images, opts);
                                try prompt.appendSlice(allocator, "\n\n");
                                try tool_calls_mod.appendToolsDeclaration(allocator, &prompt, .deepseek41, tv, tool_choice_hint);
                                tools_emitted = true;
                                first = false;
                                continue;
                            } else if (template == .muse_glimmer) {
                                try prompt.appendSlice(allocator, "<|start|>system<|message|>");
                                if (m_obj.get("content")) |cv| try appendContentValue(allocator, cv, &prompt, &images, opts);
                                try prompt.appendSlice(allocator, "\n\n");
                                try tool_calls_mod.appendToolsDeclaration(allocator, &prompt, .muse_glimmer, tv, tool_choice_hint);
                                try prompt.appendSlice(allocator, "\n\n");
                                try tool_calls_mod.appendMuseValidRecipients(allocator, &prompt, tv);
                                try prompt.appendSlice(allocator, "<|eot|>");
                                tools_emitted = true;
                                first = false;
                                continue;
                            }
                        }
                        first = false;
                        if (template == .mistral5 and !mistral_settings_emitted and std.mem.eql(u8, role, "user")) {
                            if (active_tools) |tv| {
                                try tool_calls_mod.appendMistralAvailableToolsAny(allocator, &prompt, tv);
                                tools_emitted = true;
                            }
                            try appendMistralModelSettings(allocator, &prompt, mistral_reasoning_effort);
                            mistral_settings_emitted = true;
                        }
                        if (template == .muse_glimmer and prompt.items.len == "<|begin_of_text|>".len and
                            !std.mem.eql(u8, role, "system") and !std.mem.eql(u8, role, "developer"))
                        {
                            if (active_tools) |tv| {
                                try prompt.appendSlice(allocator, "<|start|>system<|message|>You are a helpful AI assistant.\n\n");
                                try tool_calls_mod.appendToolsDeclaration(allocator, &prompt, .muse_glimmer, tv, tool_choice_hint);
                                try prompt.appendSlice(allocator, "\n\n");
                                try tool_calls_mod.appendMuseValidRecipients(allocator, &prompt, tv);
                                try prompt.appendSlice(allocator, "<|eot|>");
                                tools_emitted = true;
                            } else {
                                try prompt.appendSlice(allocator, muse_glimmer_default_system_turn);
                            }
                        }
                        const rt = try extractReasoningText(m_obj.get("reasoning_content"), m_obj.get("reasoning"));
                        const explicit_name = if (m_obj.get("name")) |nv| (if (nv == .string) nv.string else null) else null;
                        const call_id = if (m_obj.get("tool_call_id")) |iv| (if (iv == .string) iv.string else null) else null;
                        const tname = if (std.mem.eql(u8, role, "tool")) resolveToolName(msgs_slice, explicit_name, call_id) else "";
                        try appendChatTurnWithTools(allocator, &prompt, role, m_obj.get("content"), &images, opts, m_obj.get("tool_calls"), rt, tname, structured_tools);
                    }
                    if (template == .mistral5 and !mistral_settings_emitted) {
                        if (active_tools) |tv| {
                            try tool_calls_mod.appendMistralAvailableToolsAny(allocator, &prompt, tv);
                            tools_emitted = true;
                        }
                        try appendMistralModelSettings(allocator, &prompt, mistral_reasoning_effort);
                        mistral_settings_emitted = true;
                    }
                    try appendChatAssistantPrefixOpts(allocator, &prompt, template, structured_tools, enable_thinking_opt);
                    if (template == .mistral5 and mistral_thinking_disabled) try prompt.appendSlice(allocator, "[THINK][/THINK]");
                    try prompt.appendSlice(allocator, speech_marker);
                }
            }
        },
        .anthropic_messages => {
            try appendChatPromptPrefix(allocator, &prompt, template);
            const msgs_slice: []const std.json.Value = if (root.get("messages")) |mv| (if (mv == .array) mv.array.items else &.{}) else &.{};
            const structured_tools = allow_native_tools or (msgs_slice.len > 0 and hasToolHistory(msgs_slice));
            const sys_v = root.get("system");
            if (template == .inkling2) {
                if (active_tools) |tv| try tool_calls_mod.appendToolsDeclaration(allocator, &prompt, .inkling2, tv, tool_choice_hint);
                if (sys_v) |sv| try appendChatTurnWithTools(allocator, &prompt, "system", sv, &images, opts, null, null, "", structured_tools);
            } else if (template == .mistral5) {
                if (sys_v) |sv| try appendChatTurnWithTools(allocator, &prompt, "system", sv, &images, opts, null, null, "", structured_tools);
            } else if (template == .muse_glimmer) {
                if (active_tools) |tv| {
                    try prompt.appendSlice(allocator, "<|start|>system<|message|>");
                    if (sys_v) |sv| {
                        try appendContentValue(allocator, sv, &prompt, &images, opts);
                    } else {
                        try prompt.appendSlice(allocator, "You are a helpful AI assistant.");
                    }
                    try prompt.appendSlice(allocator, "\n\n");
                    try tool_calls_mod.appendToolsDeclaration(allocator, &prompt, .muse_glimmer, tv, tool_choice_hint);
                    try prompt.appendSlice(allocator, "\n\n");
                    try tool_calls_mod.appendMuseValidRecipients(allocator, &prompt, tv);
                    try prompt.appendSlice(allocator, "<|eot|>");
                } else if (sys_v) |sv| {
                    try appendChatTurn(allocator, &prompt, "system", sv, &images, opts);
                } else {
                    try prompt.appendSlice(allocator, muse_glimmer_default_system_turn);
                }
            } else if (template == .chatml or template == .lfm3) {
                if (sys_v != null or active_tools != null) {
                    try prompt.appendSlice(allocator, "<|im_start|>system\n");
                    if (sys_v) |sv| try appendContentValue(allocator, sv, &prompt, &images, opts);
                    if (active_tools) |tv| {
                        if (sys_v != null) try prompt.appendSlice(allocator, "\n\n");
                        try tool_calls_mod.appendToolsDeclaration(allocator, &prompt, template, tv, tool_choice_hint);
                    }
                    try prompt.appendSlice(allocator, "<|im_end|>\n");
                }
            } else if (template == .deepseek41) {
                if (sys_v != null or active_tools != null) {
                    try prompt.appendSlice(allocator, "<｜System｜>");
                    if (sys_v) |sv| try appendContentValue(allocator, sv, &prompt, &images, opts);
                    if (active_tools) |tv| {
                        if (sys_v != null) try prompt.appendSlice(allocator, "\n\n");
                        try tool_calls_mod.appendToolsDeclaration(allocator, &prompt, .deepseek41, tv, tool_choice_hint);
                    }
                }
            }
            var mistral_settings_emitted = false;
            if (root.get("messages")) |msgs_v| {
                if (msgs_v == .array) {
                    for (msgs_v.array.items) |msg_v| {
                        const m_obj = switch (msg_v) {
                            .object => |o| o,
                            else => continue,
                        };
                        const role = if (m_obj.get("role")) |rv| (if (rv == .string) rv.string else "user") else "user";
                        if (template == .mistral5 and !mistral_settings_emitted and std.mem.eql(u8, role, "user")) {
                            if (active_tools) |tv| try tool_calls_mod.appendMistralAvailableToolsAny(allocator, &prompt, tv);
                            try appendMistralModelSettings(allocator, &prompt, mistral_reasoning_effort);
                            mistral_settings_emitted = true;
                        }
                        const rt = try extractReasoningText(m_obj.get("reasoning_content"), m_obj.get("reasoning"));
                        if (m_obj.get("content")) |cv| {
                            try appendAnthropicContentPart(allocator, &prompt, role, cv, &images, opts, msgs_slice, structured_tools, rt, m_obj.get("tool_calls"));
                        } else {
                            try appendChatTurnWithTools(allocator, &prompt, role, null, &images, opts, m_obj.get("tool_calls"), rt, "", structured_tools);
                        }
                    }
                    if (template == .mistral5 and !mistral_settings_emitted) {
                        if (active_tools) |tv| try tool_calls_mod.appendMistralAvailableToolsAny(allocator, &prompt, tv);
                        try appendMistralModelSettings(allocator, &prompt, mistral_reasoning_effort);
                        mistral_settings_emitted = true;
                    }
                    try appendChatAssistantPrefixOpts(allocator, &prompt, template, structured_tools, enable_thinking_opt);
                    if (template == .mistral5 and mistral_thinking_disabled) try prompt.appendSlice(allocator, "[THINK][/THINK]");
                }
            }
        },
        else => {},
    }

    if (template == .lfm3) try video_group.group(allocator, &prompt, &images);
    return .{
        .allocator = allocator,
        .route = route,
        .model_name = model_name,
        .prompt_text = try prompt.toOwnedSlice(allocator),
        .images = try images.toOwnedSlice(allocator),
        .sampling = sampling,
        .include_usage = include_usage,
        .allow_native_tools = allow_native_tools,
        .emit_anthropic_thinking = emit_anthropic_thinking,
        .response_format = response_format,
    };
}

pub fn appendJsonEscaped(allocator: std.mem.Allocator, out: *std.ArrayList(u8), s: []const u8) !void {
    try out.append(allocator, '"');
    for (s) |c| {
        switch (c) {
            '"' => try out.appendSlice(allocator, "\\\""),
            '\\' => try out.appendSlice(allocator, "\\\\"),
            '\n' => try out.appendSlice(allocator, "\\n"),
            '\r' => try out.appendSlice(allocator, "\\r"),
            '\t' => try out.appendSlice(allocator, "\\t"),
            0x08 => try out.appendSlice(allocator, "\\b"),
            0x0c => try out.appendSlice(allocator, "\\f"),
            else => {
                if (c < 0x20) {
                    var buf: [6]u8 = undefined;
                    const esc = try std.fmt.bufPrint(&buf, "\\u{x:0>4}", .{c});
                    try out.appendSlice(allocator, esc);
                } else {
                    try out.append(allocator, c);
                }
            },
        }
    }
    try out.append(allocator, '"');
}

pub fn formatHealthJson(allocator: std.mem.Allocator) ![]u8 {
    return try allocator.dupe(u8, "{\"status\":\"ok\",\"engine\":\"hix2\",\"backend\":\"kfd_aql\",\"zero_rocm\":true}\n");
}

pub const ModelCapabilities = struct {
    tools: bool = true,
    reasoning: bool = true,
    vision: bool = false,
    audio: bool = false,
    spotlight: bool = false,
    decisions: bool = false,
    moe_topk_active: u32 = 0,
    moe_topk_trained: u32 = 0,
    moe_token_alpha_active: bool = false,
};

pub fn formatModelsJsonWithInfo(
    allocator: std.mem.Allocator,
    model_id: []const u8,
    max_model_len: usize,
    caps: ModelCapabilities,
) ![]u8 {
    var out = std.ArrayList(u8).empty;
    errdefer out.deinit(allocator);
    try out.appendSlice(allocator, "{\"object\":\"list\",\"data\":[{\"id\":");
    try appendJsonEscaped(allocator, &out, model_id);
    const max_out: usize = if (max_model_len > 0) @min(max_model_len, DEFAULT_API_MAX_TOKENS) else DEFAULT_API_MAX_TOKENS;
    const base_suffix = try std.fmt.allocPrint(
        allocator,
        ",\"object\":\"model\",\"owned_by\":\"hix2\",\"max_model_len\":{d},\"context_window\":{d},\"max_output_tokens\":{d},\"reasoning\":{s},\"tools\":{s},\"capabilities\":{{\"tools\":{s},\"reasoning\":{s},\"vision\":{s},\"audio\":{s},\"spotlight\":{s},\"decisions\":{s}}}",
        .{
            max_model_len,
            max_model_len,
            max_out,
            if (caps.reasoning) "true" else "false",
            if (caps.tools) "true" else "false",
            if (caps.tools) "true" else "false",
            if (caps.reasoning) "true" else "false",
            if (caps.vision) "true" else "false",
            if (caps.audio) "true" else "false",
            if (caps.spotlight) "true" else "false",
            if (caps.decisions) "true" else "false",
        },
    );
    defer allocator.free(base_suffix);
    try out.appendSlice(allocator, base_suffix);
    if (caps.moe_topk_active > 0 and (caps.moe_topk_active != caps.moe_topk_trained or caps.moe_token_alpha_active)) {
        const moe_suffix = try std.fmt.allocPrint(
            allocator,
            ",\"moe_topk\":{d},\"moe_topk_trained\":{d},\"moe_token_alpha\":\"{s}\"",
            .{ caps.moe_topk_active, caps.moe_topk_trained, if (caps.moe_token_alpha_active) "on" else "off" },
        );
        defer allocator.free(moe_suffix);
        try out.appendSlice(allocator, moe_suffix);
    }
    try out.appendSlice(allocator, "}]}\n");
    return try out.toOwnedSlice(allocator);
}

pub fn formatModelsJson(allocator: std.mem.Allocator, model_id: []const u8, max_model_len: usize) ![]u8 {
    return formatModelsJsonWithMoe(allocator, model_id, max_model_len, 0, 0, false);
}

pub fn formatModelsJsonWithMoe(
    allocator: std.mem.Allocator,
    model_id: []const u8,
    max_model_len: usize,
    moe_topk_active: u32,
    moe_topk_trained: u32,
    moe_token_alpha_active: bool,
) ![]u8 {
    var out = std.ArrayList(u8).empty;
    errdefer out.deinit(allocator);
    try out.appendSlice(allocator, "{\"object\":\"list\",\"data\":[{\"id\":");
    try appendJsonEscaped(allocator, &out, model_id);
    if (moe_topk_active > 0 and (moe_topk_active != moe_topk_trained or moe_token_alpha_active)) {
        const suffix = try std.fmt.allocPrint(
            allocator,
            ",\"object\":\"model\",\"owned_by\":\"hix2\",\"max_model_len\":{d},\"moe_topk\":{d},\"moe_topk_trained\":{d},\"moe_token_alpha\":\"{s}\"}}]}}\n",
            .{ max_model_len, moe_topk_active, moe_topk_trained, if (moe_token_alpha_active) "on" else "off" },
        );
        defer allocator.free(suffix);
        try out.appendSlice(allocator, suffix);
    } else {
        const suffix = try std.fmt.allocPrint(allocator, ",\"object\":\"model\",\"owned_by\":\"hix2\",\"max_model_len\":{d}}}]}}\n", .{max_model_len});
        defer allocator.free(suffix);
        try out.appendSlice(allocator, suffix);
    }
    return try out.toOwnedSlice(allocator);
}

pub fn formatApiErrorJson(allocator: std.mem.Allocator, err_type: []const u8, message: []const u8) ![]u8 {
    var out = std.ArrayList(u8).empty;
    errdefer out.deinit(allocator);
    try out.appendSlice(allocator, "{\"error\":{\"type\":");
    try appendJsonEscaped(allocator, &out, err_type);
    try out.appendSlice(allocator, ",\"message\":");
    try appendJsonEscaped(allocator, &out, message);
    try out.appendSlice(allocator, "}}\n");
    return try out.toOwnedSlice(allocator);
}

fn appendScalarGpuGauge(
    allocator: std.mem.Allocator,
    out: *std.ArrayList(u8),
    metric_name: []const u8,
    gpus: []const telemetry.GpuTelemetrySample,
    comptime field_name: []const u8,
    comptime val_fmt: []const u8,
) !void {
    var any = false;
    for (gpus) |g| {
        if (g.valid and @field(g, field_name) != null) {
            any = true;
            break;
        }
    }
    if (!any) return;

    var buf: [256]u8 = undefined;
    try out.appendSlice(allocator, try std.fmt.bufPrint(&buf, "# TYPE {s} gauge\n", .{metric_name}));
    for (gpus) |g| {
        if (!g.valid) continue;
        if (@field(g, field_name)) |val| {
            try out.appendSlice(allocator, try std.fmt.bufPrint(
                &buf,
                "{s}{{gpu=\"{d}\",render=\"renderD{d}\"}} " ++ val_fmt ++ "\n",
                .{ metric_name, g.gpu_index, g.drm_render_minor, val },
            ));
        }
    }
}

fn appendGpuTelemetryPrometheus(
    allocator: std.mem.Allocator,
    out: *std.ArrayList(u8),
    gt: telemetry.TelemetrySnapshot,
) !void {
    const n = @min(gt.num_gpus, gt.gpus.len);
    const gpus = gt.gpus[0..n];
    var buf: [256]u8 = undefined;

    var any_temp = false;
    var any_clock = false;
    for (gpus) |g| {
        if (!g.valid) continue;
        if (g.temp_edge_c != null or g.temp_junction_c != null or g.temp_mem_c != null) any_temp = true;
        if (g.clock_sclk_mhz != null or g.clock_mclk_mhz != null) any_clock = true;
    }

    if (any_temp) {
        try out.appendSlice(allocator, "# TYPE hix2_gpu_temp_celsius gauge\n");
        for (gpus) |g| {
            if (!g.valid) continue;
            const sensors = [_]struct { name: []const u8, val: ?f64 }{
                .{ .name = "edge", .val = g.temp_edge_c },
                .{ .name = "junction", .val = g.temp_junction_c },
                .{ .name = "mem", .val = g.temp_mem_c },
            };
            for (sensors) |s| {
                if (s.val) |v| {
                    try out.appendSlice(allocator, try std.fmt.bufPrint(
                        &buf,
                        "hix2_gpu_temp_celsius{{gpu=\"{d}\",render=\"renderD{d}\",sensor=\"{s}\"}} {d:.3}\n",
                        .{ g.gpu_index, g.drm_render_minor, s.name, v },
                    ));
                }
            }
        }
    }

    try appendScalarGpuGauge(allocator, out, "hix2_gpu_power_watts", gpus, "power_watts", "{d:.3}");
    try appendScalarGpuGauge(allocator, out, "hix2_gpu_power_cap_watts", gpus, "power_cap_watts", "{d:.3}");

    if (any_clock) {
        try out.appendSlice(allocator, "# TYPE hix2_gpu_clock_mhz gauge\n");
        for (gpus) |g| {
            if (!g.valid) continue;
            const domains = [_]struct { name: []const u8, val: ?f64 }{
                .{ .name = "sclk", .val = g.clock_sclk_mhz },
                .{ .name = "mclk", .val = g.clock_mclk_mhz },
            };
            for (domains) |d| {
                if (d.val) |v| {
                    try out.appendSlice(allocator, try std.fmt.bufPrint(
                        &buf,
                        "hix2_gpu_clock_mhz{{gpu=\"{d}\",render=\"renderD{d}\",domain=\"{s}\"}} {d:.1}\n",
                        .{ g.gpu_index, g.drm_render_minor, d.name, v },
                    ));
                }
            }
        }
    }

    try appendScalarGpuGauge(allocator, out, "hix2_gpu_voltage_volts", gpus, "voltage_vddgfx_v", "{d:.3}");
    try appendScalarGpuGauge(allocator, out, "hix2_gpu_fan_rpm", gpus, "fan_rpm", "{d}");
    try appendScalarGpuGauge(allocator, out, "hix2_gpu_vram_used_bytes", gpus, "vram_used_bytes", "{d}");
    try appendScalarGpuGauge(allocator, out, "hix2_gpu_vram_total_bytes", gpus, "vram_total_bytes", "{d}");
    try appendScalarGpuGauge(allocator, out, "hix2_gpu_gtt_used_bytes", gpus, "gtt_used_bytes", "{d}");
    try appendScalarGpuGauge(allocator, out, "hix2_gpu_gtt_total_bytes", gpus, "gtt_total_bytes", "{d}");
    try appendScalarGpuGauge(allocator, out, "hix2_gpu_utilization_percent", gpus, "gpu_busy_percent", "{d}");
    try appendScalarGpuGauge(allocator, out, "hix2_gpu_mem_busy_percent", gpus, "mem_busy_percent", "{d}");
    try appendScalarGpuGauge(allocator, out, "hix2_gpu_pcie_link_speed_gts", gpus, "pcie_link_speed_gts", "{d:.1}");
    try appendScalarGpuGauge(allocator, out, "hix2_gpu_pcie_link_width", gpus, "pcie_link_width", "{d}");
    try appendScalarGpuGauge(allocator, out, "hix2_gpu_ecc_enabled", gpus, "ecc_enabled", "{d}");
    try appendScalarGpuGauge(allocator, out, "hix2_gpu_ecc_bad_pages", gpus, "ecc_bad_pages", "{d}");
    try appendScalarGpuGauge(allocator, out, "hix2_gpu_vcn_enabled", gpus, "vcn_enabled", "{d}");

    var any_umc_err = false;
    for (gpus) |g| {
        if (!g.valid) continue;
        if (g.ecc_umc_ce != null or g.ecc_umc_ue != null or g.ecc_umc_de != null) {
            any_umc_err = true;
            break;
        }
    }
    if (any_umc_err) {
        try out.appendSlice(allocator, "# TYPE hix2_gpu_ecc_umc_errors counter\n");
        for (gpus) |g| {
            if (!g.valid) continue;
            const err_types = [_]struct { name: []const u8, val: ?u64 }{
                .{ .name = "ce", .val = g.ecc_umc_ce },
                .{ .name = "ue", .val = g.ecc_umc_ue },
                .{ .name = "de", .val = g.ecc_umc_de },
            };
            for (err_types) |et| {
                if (et.val) |v| {
                    try out.appendSlice(allocator, try std.fmt.bufPrint(
                        &buf,
                        "hix2_gpu_ecc_umc_errors{{gpu=\"{d}\",render=\"renderD{d}\",type=\"{s}\"}} {d}\n",
                        .{ g.gpu_index, g.drm_render_minor, et.name, v },
                    ));
                }
            }
        }
    }

    if (gt.kfd_evicted_ms) |ev_ms| {
        try out.appendSlice(allocator, try std.fmt.bufPrint(
            &buf,
            "# TYPE hix2_kfd_evicted_ms gauge\nhix2_kfd_evicted_ms {d}\n",
            .{ev_ms},
        ));
    }
}

pub fn formatPrometheusMetrics(allocator: std.mem.Allocator, m: ServerMetricsSnapshot) ![]u8 {
    const e = m.engine;
    const spec_accept_rate: f64 = if (e.total_spec_proposed > 0)
        @as(f64, @floatFromInt(e.total_spec_accepted)) / @as(f64, @floatFromInt(e.total_spec_proposed))
    else
        0.0;
    const spec_tokens_per_step: f64 = if (e.total_spec_steps > 0)
        @as(f64, @floatFromInt(e.total_spec_steps + e.total_spec_accepted)) / @as(f64, @floatFromInt(e.total_spec_steps))
    else
        0.0;
    const suffix_hit_rate: f64 = if (e.total_suffix_proposals > 0)
        @as(f64, @floatFromInt(e.total_suffix_accepted)) / @as(f64, @floatFromInt(e.total_suffix_proposals))
    else
        0.0;
    const kv_usage_perc: f64 = if (e.kv_blocks_total > 0)
        @as(f64, @floatFromInt(e.kv_blocks_total -| e.kv_blocks_free)) / @as(f64, @floatFromInt(e.kv_blocks_total))
    else
        0.0;
    const prompt_tokens_total: u64 = e.total_prefill_tokens_computed + e.total_prefill_tokens_saved;
    // Only expose the acceptance-rate gauge once spec decoding has proposed tokens;
    // external harvesters such as `lmx` infer specDecoding=true if this gauge is present.
    const vllm_rate_suffix: []const u8 = if (e.total_spec_proposed > 0)
        try std.fmt.allocPrint(
            allocator,
            "# TYPE vllm:spec_decode_draft_acceptance_rate gauge\nvllm:spec_decode_draft_acceptance_rate {d:.6}\n",
            .{spec_accept_rate},
        )
    else
        "";
    defer if (e.total_spec_proposed > 0) allocator.free(vllm_rate_suffix);

    const vllm_compat = try std.fmt.allocPrint(
        allocator,
        \\# TYPE vllm:num_requests_running gauge
        \\vllm:num_requests_running {d}
        \\# TYPE vllm:num_requests_waiting gauge
        \\vllm:num_requests_waiting {d}
        \\# TYPE vllm:kv_cache_usage_perc gauge
        \\vllm:kv_cache_usage_perc {d:.6}
        \\# TYPE vllm:prompt_tokens_total counter
        \\vllm:prompt_tokens_total {d}
        \\# TYPE vllm:prompt_tokens_cached_total counter
        \\vllm:prompt_tokens_cached_total {d}
        \\# TYPE vllm:request_success_total counter
        \\vllm:request_success_total {d}
        \\# TYPE vllm:cache_config_info gauge
        \\vllm:cache_config_info{{block_size="16",num_gpu_blocks="{d}"}} 1
        \\# TYPE vllm:spec_decode_num_drafts_total counter
        \\vllm:spec_decode_num_drafts_total {d}
        \\# TYPE vllm:spec_decode_num_draft_tokens_total counter
        \\vllm:spec_decode_num_draft_tokens_total {d}
        \\# TYPE vllm:spec_decode_num_accepted_tokens_total counter
        \\vllm:spec_decode_num_accepted_tokens_total {d}
        \\{s}
    ,
        .{
            e.active_requests,
            e.waiting_requests,
            kv_usage_perc,
            prompt_tokens_total,
            e.total_prefill_tokens_saved,
            e.total_requests_completed,
            e.kv_blocks_total,
            e.total_spec_steps,
            e.total_spec_proposed,
            e.total_spec_accepted,
            vllm_rate_suffix,
        },
    );
    defer allocator.free(vllm_compat);

    const gpu_suffix: []const u8 = if (m.gpu_telemetry) |gt| blk_gpu: {
        var gpu_out = std.ArrayList(u8).empty;
        errdefer gpu_out.deinit(allocator);
        try appendGpuTelemetryPrometheus(allocator, &gpu_out, gt);
        break :blk_gpu try gpu_out.toOwnedSlice(allocator);
    } else "";
    defer if (m.gpu_telemetry != null) allocator.free(gpu_suffix);

    const moe_suffix = try std.fmt.allocPrint(
        allocator,
        \\# TYPE hix2_moe_offload_vram_mb gauge
        \\hix2_moe_offload_vram_mb {d}
        \\# TYPE hix2_moe_offload_hits_total counter
        \\hix2_moe_offload_hits_total {d}
        \\# TYPE hix2_moe_offload_demand_misses_total counter
        \\hix2_moe_offload_demand_misses_total {d}
        \\# TYPE hix2_moe_offload_misses_total counter
        \\hix2_moe_offload_misses_total {d}
        \\# TYPE hix2_moe_offload_lookahead_prefetches_total counter
        \\hix2_moe_offload_lookahead_prefetches_total {d}
        \\# TYPE hix2_moe_offload_lookahead_hits_total counter
        \\hix2_moe_offload_lookahead_hits_total {d}
        \\# TYPE hix2_moe_offload_cpu_cold_evals_total counter
        \\hix2_moe_offload_cpu_cold_evals_total {d}
        \\# TYPE hix2_moe_offload_rebalances_total counter
        \\hix2_moe_offload_rebalances_total {d}
        \\# TYPE hix2_spec_suffix_proposals_total counter
        \\hix2_spec_suffix_proposals_total {d}
        \\# TYPE hix2_spec_suffix_accepted_total counter
        \\hix2_spec_suffix_accepted_total {d}
        \\# TYPE hix2_spec_suffix_hit_rate gauge
        \\hix2_spec_suffix_hit_rate {d:.6}
        \\
    ,
        .{
            e.moe_offload_vram_mb,
            e.moe_offload_hits,
            e.moe_offload_demand_misses,
            e.moe_offload_misses_h2d,
            e.moe_offload_lookahead_prefetches,
            e.moe_offload_lookahead_hits,
            e.moe_offload_cpu_cold_evals,
            e.moe_offload_rebalances,
            e.total_suffix_proposals,
            e.total_suffix_accepted,
            suffix_hit_rate,
        },
    );
    defer allocator.free(moe_suffix);

    return try std.fmt.allocPrint(
        allocator,
        \\# TYPE hix2_requests_active gauge
        \\hix2_requests_active {d}
        \\# TYPE hix2_requests_waiting gauge
        \\hix2_requests_waiting {d}
        \\# TYPE hix2_connections_active gauge
        \\hix2_connections_active {d}
        \\# TYPE hix2_tp_world_size gauge
        \\hix2_tp_world_size {d}
        \\# TYPE hix2_kv_blocks_free gauge
        \\hix2_kv_blocks_free {d}
        \\# TYPE hix2_kv_blocks_total gauge
        \\hix2_kv_blocks_total {d}
        \\# TYPE hix2_requests_completed_total counter
        \\hix2_requests_completed_total {d}
        \\# TYPE hix2_requests_cancelled_total counter
        \\hix2_requests_cancelled_total {d}
        \\# TYPE hix2_http_errors_total counter
        \\hix2_http_errors_total{{code="400"}} {d}
        \\hix2_http_errors_total{{code="413"}} {d}
        \\hix2_http_errors_total{{code="422"}} {d}
        \\hix2_http_errors_total{{code="500"}} {d}
        \\# TYPE hix2_radix_hits_total counter
        \\hix2_radix_hits_total {d}
        \\# TYPE hix2_prefill_tokens_saved_total counter
        \\hix2_prefill_tokens_saved_total {d}
        \\# TYPE hix2_prefill_tokens_computed_total counter
        \\hix2_prefill_tokens_computed_total {d}
        \\# TYPE hix2_decode_steps_total counter
        \\hix2_decode_steps_total {d}
        \\# TYPE hix2_megakernel_steps_total counter
        \\hix2_megakernel_steps_total {d}
        \\# TYPE hix2_spec_steps_total counter
        \\hix2_spec_steps_total {d}
        \\# TYPE hix2_spec_proposed_total counter
        \\hix2_spec_proposed_total {d}
        \\# TYPE hix2_spec_accepted_total counter
        \\hix2_spec_accepted_total {d}
        \\# TYPE hix2_spec_accept_rate gauge
        \\hix2_spec_accept_rate {d:.6}
        \\# TYPE hix2_spec_tokens_per_step gauge
        \\hix2_spec_tokens_per_step {d:.6}
        \\# TYPE hix2_vision_calls_total counter
        \\hix2_vision_calls_total {d}
        \\# TYPE hix2_vcn_decodes_total counter
        \\hix2_vcn_decodes_total {d}
        \\# TYPE hix2_metal_media_decodes_total counter
        \\hix2_metal_media_decodes_total {d}
        \\# TYPE hix2_requests_preempted_total counter
        \\hix2_requests_preempted_total {d}
        \\# TYPE hix2_radix_blocks_evicted_total counter
        \\hix2_radix_blocks_evicted_total {d}
        \\# TYPE hix2_ragged_steps_total counter
        \\hix2_ragged_steps_total {d}
        \\{s}{s}{s}
    ,
        .{
            e.active_requests,
            e.waiting_requests,
            m.active_connections,
            e.tp_world,
            e.kv_blocks_free,
            e.kv_blocks_total,
            e.total_requests_completed,
            e.total_requests_cancelled,
            m.http_err_400,
            m.http_err_413,
            m.http_err_422,
            m.http_err_500,
            e.total_radix_hits,
            e.total_prefill_tokens_saved,
            e.total_prefill_tokens_computed,
            e.total_decode_steps,
            e.total_megakernel_steps,
            e.total_spec_steps,
            e.total_spec_proposed,
            e.total_spec_accepted,
            spec_accept_rate,
            spec_tokens_per_step,
            e.total_vision_calls,
            e.total_vcn_decodes,
            e.total_metal_media_decodes,
            e.total_preemptions,
            e.total_radix_evictions,
            e.total_ragged_steps,
            moe_suffix,
            vllm_compat,
            gpu_suffix,
        },
    );
}

fn appendUsageJson(
    allocator: std.mem.Allocator,
    out: *std.ArrayList(u8),
    prompt_tokens: usize,
    completion_tokens: usize,
    cached_prompt_tokens: usize,
) !void {
    var buf: [256]u8 = undefined;
    try out.appendSlice(allocator, try std.fmt.bufPrint(
        &buf,
        "{{\"prompt_tokens\":{d},\"completion_tokens\":{d},\"total_tokens\":{d},\"prompt_tokens_details\":{{\"cached_tokens\":{d}}}}}",
        .{ prompt_tokens, completion_tokens, prompt_tokens + completion_tokens, cached_prompt_tokens },
    ));
}

pub fn formatCompletionJson(
    allocator: std.mem.Allocator,
    req_id: u64,
    model_name: []const u8,
    text: []const u8,
    prompt_tokens: usize,
    completion_tokens: usize,
    cached_prompt_tokens: usize,
    finish_reason: []const u8,
) ![]u8 {
    var out = std.ArrayList(u8).empty;
    errdefer out.deinit(allocator);
    var buf: [256]u8 = undefined;
    try out.appendSlice(allocator, try std.fmt.bufPrint(&buf, "{{\"id\":\"cmpl-hix2-{d}\",\"object\":\"text_completion\",\"model\":", .{req_id}));
    try appendJsonEscaped(allocator, &out, model_name);
    try out.appendSlice(allocator, ",\"choices\":[{\"index\":0,\"text\":");
    try appendJsonEscaped(allocator, &out, text);
    try out.appendSlice(allocator, try std.fmt.bufPrint(&buf, ",\"finish_reason\":\"{s}\"}}],\"usage\":", .{finish_reason}));
    try appendUsageJson(allocator, &out, prompt_tokens, completion_tokens, cached_prompt_tokens);
    try out.appendSlice(allocator, "}\n");
    return try out.toOwnedSlice(allocator);
}

/// 24 kHz mono 16-bit RIFF/WAVE header for `n_samples` samples.
pub fn wavHeader(n_samples: usize, rate: u32) [44]u8 {
    var h: [44]u8 = undefined;
    const data: u32 = @intCast(n_samples * 2);
    @memcpy(h[0..4], "RIFF");
    std.mem.writeInt(u32, h[4..8], 36 + data, .little);
    @memcpy(h[8..16], "WAVEfmt ");
    std.mem.writeInt(u32, h[16..20], 16, .little);
    std.mem.writeInt(u16, h[20..22], 1, .little);
    std.mem.writeInt(u16, h[22..24], 1, .little);
    std.mem.writeInt(u32, h[24..28], rate, .little);
    std.mem.writeInt(u32, h[28..32], rate * 2, .little);
    std.mem.writeInt(u16, h[32..34], 2, .little);
    std.mem.writeInt(u16, h[34..36], 16, .little);
    @memcpy(h[36..40], "data");
    std.mem.writeInt(u32, h[40..44], data, .little);
    return h;
}

fn appendBase64(allocator: std.mem.Allocator, out: *std.ArrayList(u8), bytes: []const u8) !void {
    const n = std.base64.standard.Encoder.calcSize(bytes.len);
    const start = out.items.len;
    try out.resize(allocator, start + n);
    _ = std.base64.standard.Encoder.encode(out.items[start..], bytes);
}

/// Chat completion with spoken output and optional reasoning trace: `message.audio` carries the transcript and base64 WAV (24 kHz mono).
pub fn formatChatCompletionAudioJsonWithReasoning(
    allocator: std.mem.Allocator,
    req_id: u64,
    model_name: []const u8,
    text: []const u8,
    reasoning_content: ?[]const u8,
    pcm16: []const u8,
    prompt_tokens: usize,
    completion_tokens: usize,
    cached_prompt_tokens: usize,
    finish_reason: []const u8,
) ![]u8 {
    var out = std.ArrayList(u8).empty;
    errdefer out.deinit(allocator);
    var buf: [256]u8 = undefined;
    try out.appendSlice(allocator, try std.fmt.bufPrint(&buf, "{{\"id\":\"chatcmpl-hix2-{d}\",\"object\":\"chat.completion\",\"model\":", .{req_id}));
    try appendJsonEscaped(allocator, &out, model_name);
    try out.appendSlice(allocator, ",\"choices\":[{\"index\":0,\"message\":{\"role\":\"assistant\",\"content\":");
    try appendJsonEscaped(allocator, &out, text);
    if (reasoning_content) |reasoning| {
        try out.appendSlice(allocator, ",\"reasoning_content\":");
        try appendJsonEscaped(allocator, &out, reasoning);
    }
    try out.appendSlice(allocator, ",\"audio\":{\"format\":\"wav\",\"sample_rate\":24000,\"transcript\":");
    try appendJsonEscaped(allocator, &out, text);
    try out.appendSlice(allocator, ",\"data\":\"");
    const hdr = wavHeader(pcm16.len / 2, 24000);
    var wav = std.ArrayList(u8).empty;
    defer wav.deinit(allocator);
    try wav.appendSlice(allocator, &hdr);
    try wav.appendSlice(allocator, pcm16);
    try appendBase64(allocator, &out, wav.items);
    try out.appendSlice(allocator, try std.fmt.bufPrint(&buf, "\"}}}},\"finish_reason\":\"{s}\"}}],\"usage\":", .{finish_reason}));
    try appendUsageJson(allocator, &out, prompt_tokens, completion_tokens, cached_prompt_tokens);
    try out.appendSlice(allocator, "}\n");
    return try out.toOwnedSlice(allocator);
}

pub fn formatChatCompletionAudioJson(
    allocator: std.mem.Allocator,
    req_id: u64,
    model_name: []const u8,
    text: []const u8,
    pcm16: []const u8,
    prompt_tokens: usize,
    completion_tokens: usize,
    cached_prompt_tokens: usize,
    finish_reason: []const u8,
) ![]u8 {
    return formatChatCompletionAudioJsonWithReasoning(allocator, req_id, model_name, text, null, pcm16, prompt_tokens, completion_tokens, cached_prompt_tokens, finish_reason);
}

/// Shared helper for System One / Decision media items (`{"type":"image"|"audio"|"video", ...}` or data URI),
/// routing images/videos through the shared VCN / video_container / mm decoder pipeline and audio via WAV/PCM16k.
pub fn appendDecisionMediaItem(
    allocator: std.mem.Allocator,
    item: std.json.Value,
    prompt_out: *std.ArrayList(u8),
    imgs_out: *std.ArrayList(mm.DecodedImage),
    allow_vcn_defer: bool,
    supports_vision: bool,
    supports_audio: bool,
) !void {
    const parse_opts = ParseOpts{
        .template = .lfm3,
        .allow_vcn_defer = allow_vcn_defer,
        .supports_vision = supports_vision,
    };
    switch (item) {
        .string => |uri| {
            if (std.mem.startsWith(u8, uri, "data:audio/")) {
                if (!supports_audio) return error.UnsupportedMediaType;
                const comma = std.mem.indexOfScalar(u8, uri, ',') orelse return error.InvalidMediaPayload;
                try appendAudioBase64(allocator, uri[comma + 1 ..], prompt_out, imgs_out);
            } else if (std.mem.startsWith(u8, uri, "data:")) {
                try appendImageDataUri(allocator, uri, .{ .container = true, .audio = supports_audio }, prompt_out, imgs_out, parse_opts);
            } else {
                const raw = util.common.readFileMalloc(allocator, uri, 64 * 1024 * 1024) catch |err| switch (err) {
                    error.OutOfMemory => return error.OutOfMemory,
                    else => return error.InvalidMediaPayload,
                };
                defer allocator.free(raw);
                if (!supports_vision) return error.VisionNotSupportedYet;
                const img = mm.decodeImageBytesOpts(allocator, raw, allow_vcn_defer) catch |err| switch (err) {
                    error.OutOfMemory => return error.OutOfMemory,
                    else => return error.InvalidMediaPayload,
                };
                try imgs_out.append(allocator, img);
                try prompt_out.appendSlice(allocator, "<|content_image|>");
            }
        },
        .object => |obj| {
            const kind = if (obj.get("type")) |tv| (if (tv == .string) tv.string else "") else "";
            if (std.mem.eql(u8, kind, "image") or std.mem.eql(u8, kind, "image_url")) {
                if (!supports_vision) return error.VisionNotSupportedYet;
                const val_v = obj.get("image") orelse obj.get("url") orelse obj.get("data") orelse obj.get("path") orelse obj.get("image_url") orelse return error.InvalidMediaPayload;
                const s: []const u8 = switch (val_v) {
                    .string => |st| st,
                    .object => |io| if (io.get("url")) |uv| (if (uv == .string) uv.string else return error.InvalidMediaPayload) else if (io.get("data")) |dv| (if (dv == .string) dv.string else return error.InvalidMediaPayload) else return error.InvalidMediaPayload,
                    else => return error.InvalidMediaPayload,
                };
                if (std.mem.startsWith(u8, s, "data:")) {
                    try appendImageDataUri(allocator, s, .{}, prompt_out, imgs_out, parse_opts);
                } else if (obj.get("path") != null and !std.mem.startsWith(u8, s, "http")) {
                    const raw = util.common.readFileMalloc(allocator, s, 64 * 1024 * 1024) catch |err| switch (err) {
                        error.OutOfMemory => return error.OutOfMemory,
                        else => return error.InvalidMediaPayload,
                    };
                    defer allocator.free(raw);
                    const img = mm.decodeImageBytesOpts(allocator, raw, allow_vcn_defer) catch |err| switch (err) {
                        error.OutOfMemory => return error.OutOfMemory,
                        else => return error.InvalidMediaPayload,
                    };
                    try imgs_out.append(allocator, img);
                    try prompt_out.appendSlice(allocator, "<|content_image|>");
                } else {
                    const raw = mm.decodeBase64(allocator, s) catch |err| switch (err) {
                        error.OutOfMemory => return error.OutOfMemory,
                        else => return error.InvalidMediaPayload,
                    };
                    defer allocator.free(raw);
                    const img = mm.decodeImageBytesOpts(allocator, raw, allow_vcn_defer) catch |err| switch (err) {
                        error.OutOfMemory => return error.OutOfMemory,
                        else => return error.InvalidMediaPayload,
                    };
                    try imgs_out.append(allocator, img);
                    try prompt_out.appendSlice(allocator, "<|content_image|>");
                }
            } else if (std.mem.eql(u8, kind, "audio") or std.mem.eql(u8, kind, "input_audio") or std.mem.eql(u8, kind, "audio_url")) {
                if (!supports_audio) return error.UnsupportedMediaType;
                if (obj.get("audio")) |av| {
                    if (av == .array) {
                        const sr: u32 = if (obj.get("sampling_rate")) |srv| (if (srv == .integer and srv.integer > 0) @intCast(srv.integer) else mm.audio_sample_rate) else mm.audio_sample_rate;
                        const raw_pcm = try allocator.alloc(f32, av.array.items.len);
                        defer allocator.free(raw_pcm);
                        for (av.array.items, 0..) |sample_v, i| {
                            raw_pcm[i] = jsonFloat(sample_v) orelse return error.InvalidMediaPayload;
                        }
                        const pcm = try mm.resampleTo16k(allocator, raw_pcm, sr);
                        errdefer allocator.free(pcm);
                        try imgs_out.append(allocator, .{ .allocator = allocator, .width = 0, .height = 0, .rgb = &.{}, .audio_f32 = pcm });
                        try prompt_out.appendSlice(allocator, "<|content_audio|>");
                        return;
                    }
                }
                const s: []const u8 = if (obj.get("path")) |pv| (if (pv == .string) pv.string else return error.InvalidMediaPayload) else if (obj.get("url")) |uv| (if (uv == .string) uv.string else return error.InvalidMediaPayload) else if (obj.get("audio")) |av| (if (av == .string) av.string else return error.InvalidMediaPayload) else if (obj.get("data")) |dv| (if (dv == .string) dv.string else return error.InvalidMediaPayload) else if (obj.get("input_audio")) |iav| (if (iav == .object and iav.object.get("data") != null and iav.object.get("data").? == .string) iav.object.get("data").?.string else return error.InvalidMediaPayload) else return error.InvalidMediaPayload;

                if (std.mem.startsWith(u8, s, "data:audio/")) {
                    const comma = std.mem.indexOfScalar(u8, s, ',') orelse return error.InvalidMediaPayload;
                    try appendAudioBase64(allocator, s[comma + 1 ..], prompt_out, imgs_out);
                } else if (obj.get("path") != null) {
                    const raw = util.common.readFileMalloc(allocator, s, 64 * 1024 * 1024) catch |err| switch (err) {
                        error.OutOfMemory => return error.OutOfMemory,
                        else => return error.InvalidMediaPayload,
                    };
                    defer allocator.free(raw);
                    const pcm = mm.decodeWav(allocator, raw) catch |err| switch (err) {
                        error.OutOfMemory => return error.OutOfMemory,
                        else => return error.InvalidMediaPayload,
                    };
                    errdefer allocator.free(pcm);
                    try imgs_out.append(allocator, .{ .allocator = allocator, .width = 0, .height = 0, .rgb = &.{}, .audio_f32 = pcm });
                    try prompt_out.appendSlice(allocator, "<|content_audio|>");
                } else {
                    try appendAudioBase64(allocator, s, prompt_out, imgs_out);
                }
            } else if (std.mem.eql(u8, kind, "video") or std.mem.eql(u8, kind, "video_url")) {
                if (!supports_vision) return error.VisionNotSupportedYet;
                const vopts = VideoOpts{ .fps = jsonFps(obj.get("fps")), .audio = supports_audio, .container = true };
                if (obj.get("frames")) |fv| {
                    if (fv != .array or fv.array.items.len == 0) return error.InvalidDataUri;
                    try appendMediaFramesFromArray(allocator, fv.array.items, vopts.fps, prompt_out, imgs_out, parse_opts);
                } else if (obj.get("path")) |pv| {
                    if (pv != .string) return error.InvalidMediaPayload;
                    const raw = util.common.readFileMalloc(allocator, pv.string, 128 * 1024 * 1024) catch |err| switch (err) {
                        error.OutOfMemory => return error.OutOfMemory,
                        else => return error.InvalidMediaPayload,
                    };
                    defer allocator.free(raw);
                    if (!video_container.isContainer(raw)) return error.UnsupportedMediaType;
                    try video_container.append(allocator, raw, .{ .fps = vopts.fps, .audio = vopts.audio, .allow_vcn_defer = allow_vcn_defer }, prompt_out, imgs_out);
                } else {
                    const s: []const u8 = if (obj.get("video")) |vv| (if (vv == .string) vv.string else return error.InvalidDataUri) else if (obj.get("url")) |uv| (if (uv == .string) uv.string else return error.InvalidDataUri) else if (obj.get("video_url")) |vu| (if (vu == .string) vu.string else if (vu == .object and vu.object.get("url") != null and vu.object.get("url").? == .string) vu.object.get("url").?.string else return error.InvalidDataUri) else return error.InvalidDataUri;
                    try appendImageDataUri(allocator, s, vopts, prompt_out, imgs_out, parse_opts);
                }
            } else {
                return error.InvalidMediaPayload;
            }
        },
        else => return error.InvalidMediaPayload,
    }
}

pub fn groupDecisionVideo(
    allocator: std.mem.Allocator,
    prompt_out: *std.ArrayList(u8),
    imgs_out: *std.ArrayList(mm.DecodedImage),
) !void {
    try video_group.group(allocator, prompt_out, imgs_out);
}

/// Returns `s` formatted as a JSON string literal (including outer quotes); caller owns the slice.
pub fn jsonEscapedAlloc(allocator: std.mem.Allocator, s: []const u8) ![]u8 {
    var out = std.ArrayList(u8).empty;
    errdefer out.deinit(allocator);
    try appendJsonEscaped(allocator, &out, s);
    return try out.toOwnedSlice(allocator);
}

/// Appends an SSE chunk carrying a PCM16 (24 kHz mono, little endian) audio piece using a pre-escaped `model` JSON literal.
pub fn appendOpenAiSseAudioEscaped(
    allocator: std.mem.Allocator,
    out: *std.ArrayList(u8),
    req_id: u64,
    escaped_model: []const u8,
    pcm16: []const u8,
) !void {
    var buf: [256]u8 = undefined;
    try out.appendSlice(allocator, try std.fmt.bufPrint(&buf, "data: {{\"id\":\"chatcmpl-hix2-{d}\",\"object\":\"chat.completion.chunk\",\"model\":", .{req_id}));
    try out.appendSlice(allocator, escaped_model);
    try out.appendSlice(allocator, ",\"choices\":[{\"index\":0,\"delta\":{\"audio\":{\"format\":\"pcm16\",\"sample_rate\":24000,\"data\":\"");
    try appendBase64(allocator, out, pcm16);
    try out.appendSlice(allocator, "\"}},\"finish_reason\":null}]}\n\n");
}

/// SSE chunk carrying a PCM16 (24 kHz mono, little endian) audio piece, base64 in `delta.audio.data`.
pub fn formatOpenAiSseAudio(allocator: std.mem.Allocator, req_id: u64, model_name: []const u8, pcm16: []const u8) ![]u8 {
    var out = std.ArrayList(u8).empty;
    errdefer out.deinit(allocator);
    const esc_model = try jsonEscapedAlloc(allocator, model_name);
    defer allocator.free(esc_model);
    try appendOpenAiSseAudioEscaped(allocator, &out, req_id, esc_model, pcm16);
    return try out.toOwnedSlice(allocator);
}

fn appendToolCallJson(
    allocator: std.mem.Allocator,
    out: *std.ArrayList(u8),
    call: mistral5_tools.ToolCall,
    stream_index: ?usize,
) !void {
    if (stream_index) |index| {
        var buf: [64]u8 = undefined;
        try out.appendSlice(allocator, try std.fmt.bufPrint(&buf, "{{\"index\":{d},", .{index}));
    } else {
        try out.append(allocator, '{');
    }
    try out.appendSlice(allocator, "\"id\":");
    try appendJsonEscaped(allocator, out, call.id);
    try out.appendSlice(allocator, ",\"type\":\"function\",\"function\":{\"name\":");
    try appendJsonEscaped(allocator, out, call.name);
    try out.appendSlice(allocator, ",\"arguments\":");
    try appendJsonEscaped(allocator, out, call.arguments);
    try out.appendSlice(allocator, "}}");
}

fn formatChatCompletionJsonEx(
    allocator: std.mem.Allocator,
    req_id: u64,
    model_name: []const u8,
    text: []const u8,
    reasoning_content: ?[]const u8,
    tool_calls: ?[]const mistral5_tools.ToolCall,
    prompt_tokens: usize,
    completion_tokens: usize,
    cached_prompt_tokens: usize,
    finish_reason: []const u8,
) ![]u8 {
    var out = std.ArrayList(u8).empty;
    errdefer out.deinit(allocator);
    var buf: [256]u8 = undefined;
    try out.appendSlice(allocator, try std.fmt.bufPrint(&buf, "{{\"id\":\"chatcmpl-hix2-{d}\",\"object\":\"chat.completion\",\"model\":", .{req_id}));
    try appendJsonEscaped(allocator, &out, model_name);
    try out.appendSlice(allocator, ",\"choices\":[{\"index\":0,\"message\":{\"role\":\"assistant\",\"content\":");
    try appendJsonEscaped(allocator, &out, text);
    if (reasoning_content) |reasoning| {
        try out.appendSlice(allocator, ",\"reasoning_content\":");
        try appendJsonEscaped(allocator, &out, reasoning);
    }
    if (tool_calls) |calls| {
        if (calls.len > 0) {
            try out.appendSlice(allocator, ",\"tool_calls\":[");
            for (calls, 0..) |call, i| {
                if (i != 0) try out.append(allocator, ',');
                try appendToolCallJson(allocator, &out, call, null);
            }
            try out.append(allocator, ']');
        }
    }
    try out.appendSlice(allocator, try std.fmt.bufPrint(&buf, "}},\"finish_reason\":\"{s}\"}}],\"usage\":", .{finish_reason}));
    try appendUsageJson(allocator, &out, prompt_tokens, completion_tokens, cached_prompt_tokens);
    try out.appendSlice(allocator, "}\n");
    return try out.toOwnedSlice(allocator);
}

pub fn formatChatCompletionJson(
    allocator: std.mem.Allocator,
    req_id: u64,
    model_name: []const u8,
    text: []const u8,
    prompt_tokens: usize,
    completion_tokens: usize,
    cached_prompt_tokens: usize,
    finish_reason: []const u8,
) ![]u8 {
    return formatChatCompletionJsonEx(allocator, req_id, model_name, text, null, null, prompt_tokens, completion_tokens, cached_prompt_tokens, finish_reason);
}

pub fn formatChatCompletionJsonWithReasoning(
    allocator: std.mem.Allocator,
    req_id: u64,
    model_name: []const u8,
    text: []const u8,
    reasoning_content: ?[]const u8,
    prompt_tokens: usize,
    completion_tokens: usize,
    cached_prompt_tokens: usize,
    finish_reason: []const u8,
) ![]u8 {
    return formatChatCompletionJsonEx(allocator, req_id, model_name, text, reasoning_content, null, prompt_tokens, completion_tokens, cached_prompt_tokens, finish_reason);
}

pub fn formatChatCompletionJsonWithReasoningAndTools(
    allocator: std.mem.Allocator,
    req_id: u64,
    model_name: []const u8,
    text: []const u8,
    reasoning_content: ?[]const u8,
    tool_calls: []const mistral5_tools.ToolCall,
    prompt_tokens: usize,
    completion_tokens: usize,
    cached_prompt_tokens: usize,
    finish_reason: []const u8,
) ![]u8 {
    return formatChatCompletionJsonEx(allocator, req_id, model_name, text, reasoning_content, tool_calls, prompt_tokens, completion_tokens, cached_prompt_tokens, finish_reason);
}

pub fn formatChatCompletionJsonWithTools(
    allocator: std.mem.Allocator,
    req_id: u64,
    model_name: []const u8,
    text: []const u8,
    tool_calls: []const mistral5_tools.ToolCall,
    prompt_tokens: usize,
    completion_tokens: usize,
    cached_prompt_tokens: usize,
    finish_reason: []const u8,
) ![]u8 {
    return formatChatCompletionJsonEx(allocator, req_id, model_name, text, null, tool_calls, prompt_tokens, completion_tokens, cached_prompt_tokens, finish_reason);
}

/// Append a streaming OpenAI delta containing complete function calls. Mistral
/// 5 call payloads are buffered until their JSON object is complete, so each
/// streamed tool call is self-contained and has a stable index.
pub fn appendOpenAiSseToolCallsEscaped(
    allocator: std.mem.Allocator,
    out: *std.ArrayList(u8),
    req_id: u64,
    escaped_model: []const u8,
    tool_calls: []const mistral5_tools.ToolCall,
    finish_reason: []const u8,
) !void {
    var buf: [256]u8 = undefined;
    try out.appendSlice(allocator, try std.fmt.bufPrint(&buf, "data: {{\"id\":\"chatcmpl-hix2-{d}\",\"object\":\"chat.completion.chunk\",\"model\":", .{req_id}));
    try out.appendSlice(allocator, escaped_model);
    try out.appendSlice(allocator, ",\"choices\":[{\"index\":0,\"delta\":{\"tool_calls\":[");
    for (tool_calls, 0..) |call, i| {
        if (i != 0) try out.append(allocator, ',');
        try appendToolCallJson(allocator, out, call, i);
    }
    try out.appendSlice(allocator, "]},\"finish_reason\":");
    try appendJsonEscaped(allocator, out, finish_reason);
    try out.appendSlice(allocator, "}]}\n\n");
}

/// Appends the final OpenAI SSE usage chunk (`choices: []`, `usage` + `prompt_tokens_details.cached_tokens`).
pub fn appendOpenAiSseUsageEscaped(
    allocator: std.mem.Allocator,
    out: *std.ArrayList(u8),
    is_chat: bool,
    req_id: u64,
    escaped_model: []const u8,
    prompt_tokens: usize,
    completion_tokens: usize,
    cached_prompt_tokens: usize,
) !void {
    var buf: [256]u8 = undefined;
    const prefix = if (is_chat)
        try std.fmt.bufPrint(&buf, "data: {{\"id\":\"chatcmpl-hix2-{d}\",\"object\":\"chat.completion.chunk\",\"model\":", .{req_id})
    else
        try std.fmt.bufPrint(&buf, "data: {{\"id\":\"cmpl-hix2-{d}\",\"object\":\"text_completion\",\"model\":", .{req_id});
    try out.appendSlice(allocator, prefix);
    try out.appendSlice(allocator, escaped_model);
    try out.appendSlice(allocator, ",\"choices\":[],\"usage\":");
    try appendUsageJson(allocator, out, prompt_tokens, completion_tokens, cached_prompt_tokens);
    try out.appendSlice(allocator, "}\n\n");
}

pub fn formatAnthropicMessageJsonWithBlocks(
    allocator: std.mem.Allocator,
    req_id: u64,
    model_name: []const u8,
    reasoning_text: ?[]const u8,
    text: []const u8,
    tool_calls: []const mistral5_tools.ToolCall,
    input_tokens: usize,
    output_tokens: usize,
    stop_reason: []const u8,
) ![]u8 {
    var out = std.ArrayList(u8).empty;
    errdefer out.deinit(allocator);
    var buf: [256]u8 = undefined;
    try out.appendSlice(allocator, try std.fmt.bufPrint(&buf, "{{\"id\":\"msg_hix2_{d}\",\"type\":\"message\",\"role\":\"assistant\",\"model\":", .{req_id}));
    try appendJsonEscaped(allocator, &out, model_name);
    try out.appendSlice(allocator, ",\"content\":[");

    var emitted_any = false;
    if (reasoning_text) |rt| {
        if (rt.len > 0) {
            try out.appendSlice(allocator, "{\"type\":\"thinking\",\"thinking\":");
            try appendJsonEscaped(allocator, &out, rt);
            try out.append(allocator, '}');
            emitted_any = true;
        }
    }
    if (text.len > 0 or (!emitted_any and tool_calls.len == 0)) {
        if (emitted_any) try out.append(allocator, ',');
        try out.appendSlice(allocator, "{\"type\":\"text\",\"text\":");
        try appendJsonEscaped(allocator, &out, text);
        try out.append(allocator, '}');
        emitted_any = true;
    }
    for (tool_calls) |call| {
        if (emitted_any) try out.append(allocator, ',');
        try out.appendSlice(allocator, "{\"type\":\"tool_use\",\"id\":");
        try appendJsonEscaped(allocator, &out, call.id);
        try out.appendSlice(allocator, ",\"name\":");
        try appendJsonEscaped(allocator, &out, call.name);
        try out.appendSlice(allocator, ",\"input\":");
        // Embed valid JSON object/array verbatim; fall back to `{}` if unparseable.
        var valid_json = false;
        const trimmed = std.mem.trim(u8, call.arguments, " \t\r\n");
        if (trimmed.len > 0 and (trimmed[0] == '{' or trimmed[0] == '[')) {
            var arena = std.heap.ArenaAllocator.init(allocator);
            defer arena.deinit();
            if (std.json.parseFromSlice(std.json.Value, arena.allocator(), trimmed, .{ .parse_numbers = false })) |_| {
                try out.appendSlice(allocator, trimmed);
                valid_json = true;
            } else |_| {}
        }
        if (!valid_json) try out.appendSlice(allocator, "{}");
        try out.append(allocator, '}');
        emitted_any = true;
    }

    try out.appendSlice(allocator, try std.fmt.bufPrint(
        &buf,
        "],\"stop_reason\":\"{s}\",\"usage\":{{\"input_tokens\":{d},\"output_tokens\":{d}}}}}\n",
        .{ stop_reason, input_tokens, output_tokens },
    ));
    return try out.toOwnedSlice(allocator);
}

pub fn formatAnthropicMessageJson(
    allocator: std.mem.Allocator,
    req_id: u64,
    model_name: []const u8,
    text: []const u8,
    input_tokens: usize,
    output_tokens: usize,
    stop_reason: []const u8,
) ![]u8 {
    return formatAnthropicMessageJsonWithBlocks(allocator, req_id, model_name, null, text, &.{}, input_tokens, output_tokens, stop_reason);
}

/// Appends an OpenAI SSE delta directly into `out` using a pre-escaped `model` JSON literal.
pub fn appendOpenAiSseDeltaEscaped(
    allocator: std.mem.Allocator,
    out: *std.ArrayList(u8),
    is_chat: bool,
    req_id: u64,
    escaped_model: []const u8,
    delta_text: []const u8,
    finish_reason: ?[]const u8,
) !void {
    var buf: [256]u8 = undefined;
    if (is_chat) {
        try out.appendSlice(allocator, try std.fmt.bufPrint(&buf, "data: {{\"id\":\"chatcmpl-hix2-{d}\",\"object\":\"chat.completion.chunk\",\"model\":", .{req_id}));
        try out.appendSlice(allocator, escaped_model);
        try out.appendSlice(allocator, ",\"choices\":[{\"index\":0,\"delta\":{");
        if (delta_text.len > 0) {
            try out.appendSlice(allocator, "\"content\":");
            try appendJsonEscaped(allocator, out, delta_text);
        }
        if (finish_reason) |fr| {
            try out.appendSlice(allocator, try std.fmt.bufPrint(&buf, "}},\"finish_reason\":\"{s}\"}}]}}\n\n", .{fr}));
        } else {
            try out.appendSlice(allocator, "},\"finish_reason\":null}]}\n\n");
        }
    } else {
        try out.appendSlice(allocator, try std.fmt.bufPrint(&buf, "data: {{\"id\":\"cmpl-hix2-{d}\",\"object\":\"text_completion\",\"model\":", .{req_id}));
        try out.appendSlice(allocator, escaped_model);
        try out.appendSlice(allocator, ",\"choices\":[{\"index\":0,\"text\":");
        try appendJsonEscaped(allocator, out, delta_text);
        if (finish_reason) |fr| {
            try out.appendSlice(allocator, try std.fmt.bufPrint(&buf, ",\"finish_reason\":\"{s}\"}}]}}\n\n", .{fr}));
        } else {
            try out.appendSlice(allocator, ",\"finish_reason\":null}]}\n\n");
        }
    }
}

/// Append an OpenAI SSE delta containing Mistral reasoning text.
pub fn appendOpenAiSseReasoningDeltaEscaped(
    allocator: std.mem.Allocator,
    out: *std.ArrayList(u8),
    req_id: u64,
    escaped_model: []const u8,
    delta_text: []const u8,
    finish_reason: ?[]const u8,
) !void {
    var buf: [256]u8 = undefined;
    try out.appendSlice(allocator, try std.fmt.bufPrint(&buf, "data: {{\"id\":\"chatcmpl-hix2-{d}\",\"object\":\"chat.completion.chunk\",\"model\":", .{req_id}));
    try out.appendSlice(allocator, escaped_model);
    try out.appendSlice(allocator, ",\"choices\":[{\"index\":0,\"delta\":{");
    if (delta_text.len > 0) {
        try out.appendSlice(allocator, "\"reasoning_content\":");
        try appendJsonEscaped(allocator, out, delta_text);
    }
    if (finish_reason) |fr| {
        try out.appendSlice(allocator, try std.fmt.bufPrint(&buf, "}},\"finish_reason\":\"{s}\"}}]}}\n\n", .{fr}));
    } else {
        try out.appendSlice(allocator, "},\"finish_reason\":null}]}\n\n");
    }
}

pub fn formatOpenAiSseReasoningDelta(
    allocator: std.mem.Allocator,
    req_id: u64,
    model_name: []const u8,
    delta_text: []const u8,
    finish_reason: ?[]const u8,
) ![]u8 {
    var out = std.ArrayList(u8).empty;
    errdefer out.deinit(allocator);
    const esc_model = try jsonEscapedAlloc(allocator, model_name);
    defer allocator.free(esc_model);
    try appendOpenAiSseReasoningDeltaEscaped(allocator, &out, req_id, esc_model, delta_text, finish_reason);
    return try out.toOwnedSlice(allocator);
}

pub fn formatOpenAiSseDelta(
    allocator: std.mem.Allocator,
    is_chat: bool,
    req_id: u64,
    model_name: []const u8,
    delta_text: []const u8,
    finish_reason: ?[]const u8,
) ![]u8 {
    var out = std.ArrayList(u8).empty;
    errdefer out.deinit(allocator);
    const esc_model = try jsonEscapedAlloc(allocator, model_name);
    defer allocator.free(esc_model);
    try appendOpenAiSseDeltaEscaped(allocator, &out, is_chat, req_id, esc_model, delta_text, finish_reason);
    return try out.toOwnedSlice(allocator);
}

/// Appends an Anthropic `message_start` + `content_block_start` SSE event pair directly into `out`.
pub fn appendAnthropicSseStartEscaped(
    allocator: std.mem.Allocator,
    out: *std.ArrayList(u8),
    req_id: u64,
    escaped_model: []const u8,
    input_tokens: usize,
) !void {
    var buf: [256]u8 = undefined;
    try out.appendSlice(allocator, try std.fmt.bufPrint(
        &buf,
        "event: message_start\ndata: {{\"type\":\"message_start\",\"message\":{{\"id\":\"msg_hix2_{d}\",\"type\":\"message\",\"role\":\"assistant\",\"model\":",
        .{req_id},
    ));
    try out.appendSlice(allocator, escaped_model);
    try out.appendSlice(allocator, try std.fmt.bufPrint(
        &buf,
        ",\"content\":[],\"usage\":{{\"input_tokens\":{d},\"output_tokens\":0}}}}}}\n\nevent: content_block_start\ndata: {{\"type\":\"content_block_start\",\"index\":0,\"content_block\":{{\"type\":\"text\",\"text\":\"\"}}}}\n\n",
        .{input_tokens},
    ));
}

pub fn formatAnthropicSseStart(
    allocator: std.mem.Allocator,
    req_id: u64,
    model_name: []const u8,
    input_tokens: usize,
) ![]u8 {
    var out = std.ArrayList(u8).empty;
    errdefer out.deinit(allocator);
    const esc_model = try jsonEscapedAlloc(allocator, model_name);
    defer allocator.free(esc_model);
    try appendAnthropicSseStartEscaped(allocator, &out, req_id, esc_model, input_tokens);
    return try out.toOwnedSlice(allocator);
}

pub fn appendAnthropicSseMessageStartEscaped(
    allocator: std.mem.Allocator,
    out: *std.ArrayList(u8),
    req_id: u64,
    escaped_model: []const u8,
    input_tokens: usize,
) !void {
    var buf: [256]u8 = undefined;
    try out.appendSlice(allocator, try std.fmt.bufPrint(
        &buf,
        "event: message_start\ndata: {{\"type\":\"message_start\",\"message\":{{\"id\":\"msg_hix2_{d}\",\"type\":\"message\",\"role\":\"assistant\",\"model\":",
        .{req_id},
    ));
    try out.appendSlice(allocator, escaped_model);
    try out.appendSlice(allocator, try std.fmt.bufPrint(
        &buf,
        ",\"content\":[],\"usage\":{{\"input_tokens\":{d},\"output_tokens\":0}}}}}}\n\n",
        .{input_tokens},
    ));
}

pub fn appendAnthropicSseBlockStart(allocator: std.mem.Allocator, out: *std.ArrayList(u8), index: usize, block_type: []const u8) !void {
    var buf: [256]u8 = undefined;
    if (std.mem.eql(u8, block_type, "thinking")) {
        try out.appendSlice(allocator, try std.fmt.bufPrint(
            &buf,
            "event: content_block_start\ndata: {{\"type\":\"content_block_start\",\"index\":{d},\"content_block\":{{\"type\":\"thinking\",\"thinking\":\"\"}}}}\n\n",
            .{index},
        ));
    } else {
        try out.appendSlice(allocator, try std.fmt.bufPrint(
            &buf,
            "event: content_block_start\ndata: {{\"type\":\"content_block_start\",\"index\":{d},\"content_block\":{{\"type\":\"text\",\"text\":\"\"}}}}\n\n",
            .{index},
        ));
    }
}

pub fn appendAnthropicSseThinkingDeltaAt(allocator: std.mem.Allocator, out: *std.ArrayList(u8), index: usize, delta_text: []const u8) !void {
    var buf: [128]u8 = undefined;
    try out.appendSlice(allocator, try std.fmt.bufPrint(&buf, "event: content_block_delta\ndata: {{\"type\":\"content_block_delta\",\"index\":{d},\"delta\":{{\"type\":\"thinking_delta\",\"thinking\":", .{index}));
    try appendJsonEscaped(allocator, out, delta_text);
    try out.appendSlice(allocator, "}}\n\n");
}

pub fn appendAnthropicSseTextDeltaAt(allocator: std.mem.Allocator, out: *std.ArrayList(u8), index: usize, delta_text: []const u8) !void {
    var buf: [128]u8 = undefined;
    try out.appendSlice(allocator, try std.fmt.bufPrint(&buf, "event: content_block_delta\ndata: {{\"type\":\"content_block_delta\",\"index\":{d},\"delta\":{{\"type\":\"text_delta\",\"text\":", .{index}));
    try appendJsonEscaped(allocator, out, delta_text);
    try out.appendSlice(allocator, "}}\n\n");
}

pub fn appendAnthropicSseToolUseBlock(allocator: std.mem.Allocator, out: *std.ArrayList(u8), index: usize, call: mistral5_tools.ToolCall) !void {
    var buf: [128]u8 = undefined;
    try out.appendSlice(allocator, try std.fmt.bufPrint(&buf, "event: content_block_start\ndata: {{\"type\":\"content_block_start\",\"index\":{d},\"content_block\":{{\"type\":\"tool_use\",\"id\":", .{index}));
    try appendJsonEscaped(allocator, out, call.id);
    try out.appendSlice(allocator, ",\"name\":");
    try appendJsonEscaped(allocator, out, call.name);
    try out.appendSlice(allocator, ",\"input\":{}}}}\n\n");
    try out.appendSlice(allocator, try std.fmt.bufPrint(&buf, "event: content_block_delta\ndata: {{\"type\":\"content_block_delta\",\"index\":{d},\"delta\":{{\"type\":\"input_json_delta\",\"partial_json\":", .{index}));
    try appendJsonEscaped(allocator, out, call.arguments);
    try out.appendSlice(allocator, "}}\n\n");
    try appendAnthropicSseBlockStop(allocator, out, index);
}

pub fn appendAnthropicSseBlockStop(allocator: std.mem.Allocator, out: *std.ArrayList(u8), index: usize) !void {
    var buf: [128]u8 = undefined;
    try out.appendSlice(allocator, try std.fmt.bufPrint(&buf, "event: content_block_stop\ndata: {{\"type\":\"content_block_stop\",\"index\":{d}}}\n\n", .{index}));
}

pub fn appendAnthropicSseMessageEnd(allocator: std.mem.Allocator, out: *std.ArrayList(u8), output_tokens: usize, stop_reason: []const u8) !void {
    var buf: [256]u8 = undefined;
    try out.appendSlice(allocator, try std.fmt.bufPrint(
        &buf,
        "event: message_delta\ndata: {{\"type\":\"message_delta\",\"delta\":{{\"stop_reason\":\"{s}\"}},\"usage\":{{\"output_tokens\":{d}}}}}\n\nevent: message_stop\ndata: {{\"type\":\"message_stop\"}}\n\n",
        .{ stop_reason, output_tokens },
    ));
}

/// Appends an Anthropic `content_block_delta` SSE event directly into `out`.
pub fn appendAnthropicSseDelta(allocator: std.mem.Allocator, out: *std.ArrayList(u8), delta_text: []const u8) !void {
    return appendAnthropicSseTextDeltaAt(allocator, out, 0, delta_text);
}

pub fn formatAnthropicSseDelta(allocator: std.mem.Allocator, delta_text: []const u8) ![]u8 {
    var out = std.ArrayList(u8).empty;
    errdefer out.deinit(allocator);
    try appendAnthropicSseDelta(allocator, &out, delta_text);
    return try out.toOwnedSlice(allocator);
}

/// Appends the closing Anthropic SSE events directly into `out`.
pub fn appendAnthropicSseStop(
    allocator: std.mem.Allocator,
    out: *std.ArrayList(u8),
    output_tokens: usize,
    stop_reason: []const u8,
) !void {
    var buf: [512]u8 = undefined;
    try out.appendSlice(allocator, try std.fmt.bufPrint(
        &buf,
        "event: content_block_stop\ndata: {{\"type\":\"content_block_stop\",\"index\":0}}\n\nevent: message_delta\ndata: {{\"type\":\"message_delta\",\"delta\":{{\"stop_reason\":\"{s}\"}},\"usage\":{{\"output_tokens\":{d}}}}}\n\nevent: message_stop\ndata: {{\"type\":\"message_stop\"}}\n\n",
        .{ stop_reason, output_tokens },
    ));
}

pub fn formatAnthropicSseStop(allocator: std.mem.Allocator, output_tokens: usize, stop_reason: []const u8) ![]u8 {
    var out = std.ArrayList(u8).empty;
    errdefer out.deinit(allocator);
    try appendAnthropicSseStop(allocator, &out, output_tokens, stop_reason);
    return try out.toOwnedSlice(allocator);
}

test "OpenAI chat/completions + multimodal + Anthropic messages parsing & SSE formatting" {
    const allocator = std.testing.allocator;

    // 1x1 PPM base64: "P6\n1 1\n255\n" + {1,2,3}
    const ppm_raw = "P6\n1 1\n255\n\x01\x02\x03";
    const b64_len = std.base64.standard.Encoder.calcSize(ppm_raw.len);
    const b64 = try allocator.alloc(u8, b64_len);
    defer allocator.free(b64);
    _ = std.base64.standard.Encoder.encode(b64, ppm_raw);

    const chat_body = try std.fmt.allocPrint(
        allocator,
        "{{\"model\":\"inkling-2-mini\",\"stream\":true,\"max_tokens\":8,\"messages\":[{{\"role\":\"user\",\"content\":[{{\"type\":\"text\",\"text\":\"Describe \"}},{{\"type\":\"image_url\",\"image_url\":{{\"url\":\"data:image/x-portable-pixmap;base64,{s}\"}}}}]}}]}}",
        .{b64},
    );
    defer allocator.free(chat_body);

    var req = try parseApiRequest(allocator, "POST", "/v1/chat/completions", chat_body);
    defer req.deinit();
    try std.testing.expectEqual(RouteKind.chat_completions, req.route);
    try std.testing.expect(req.sampling.stream);
    try std.testing.expectEqual(@as(u32, 8), req.sampling.max_tokens);
    try std.testing.expectEqual(@as(usize, 1), req.images.len);
    try std.testing.expect(std.mem.indexOf(u8, req.prompt_text, "<|content_image|>") != null);

    const sse = try formatOpenAiSseDelta(allocator, true, 7, req.model_name, "hi\n\"you\"", null);
    defer allocator.free(sse);
    try std.testing.expect(std.mem.indexOf(u8, sse, "\"content\":\"hi\\n\\\"you\\\"\"") != null);

    const ant_start = try formatAnthropicSseStart(allocator, 3, "inkling-2-mini", 12);
    defer allocator.free(ant_start);
    try std.testing.expect(std.mem.indexOf(u8, ant_start, "event: message_start") != null);
    const ant_delta = try formatAnthropicSseDelta(allocator, "ok");
    defer allocator.free(ant_delta);
    try std.testing.expect(std.mem.indexOf(u8, ant_delta, "event: content_block_delta") != null);
}

test "parseResponseFormat handles text, json_object, json_schema, and rejects invalid schemas" {
    const allocator = std.testing.allocator;

    const body_text = "{\"model\":\"m\",\"response_format\":{\"type\":\"text\"},\"messages\":[{\"role\":\"user\",\"content\":\"hi\"}]}";
    var r_text = try parseApiRequest(allocator, "POST", "/v1/chat/completions", body_text);
    defer r_text.deinit();
    try std.testing.expectEqual(grammar_mask.ConstraintKind.none, r_text.response_format.kind);

    const body_obj = "{\"model\":\"m\",\"response_format\":{\"type\":\"json_object\"},\"messages\":[{\"role\":\"user\",\"content\":\"hi\"}]}";
    var r_obj = try parseApiRequest(allocator, "POST", "/v1/chat/completions", body_obj);
    defer r_obj.deinit();
    try std.testing.expectEqual(grammar_mask.ConstraintKind.json_object, r_obj.response_format.kind);

    const body_schema = "{\"model\":\"m\",\"response_format\":{\"type\":\"json_schema\",\"json_schema\":{\"name\":\"ans\",\"schema\":{\"type\":\"object\",\"required\":[\"ok\"],\"additionalProperties\":false,\"properties\":{\"ok\":{\"type\":\"boolean\"}}}}},\"messages\":[{\"role\":\"user\",\"content\":\"hi\"}]}";
    var r_schema = try parseApiRequest(allocator, "POST", "/v1/chat/completions", body_schema);
    defer r_schema.deinit();
    try std.testing.expectEqual(grammar_mask.ConstraintKind.json_schema, r_schema.response_format.kind);
    try std.testing.expect(r_schema.response_format.schema_json != null);

    // Invalid format / unsupported keyword fail fast.
    try std.testing.expectError(
        error.InvalidJsonBody,
        parseApiRequest(allocator, "POST", "/v1/chat/completions", "{\"response_format\":{\"type\":\"xml\"},\"messages\":[]}"),
    );
    try std.testing.expectError(
        error.InvalidJsonBody,
        parseApiRequest(allocator, "POST", "/v1/chat/completions", "{\"response_format\":{\"type\":\"json_schema\",\"json_schema\":{\"name\":\"x\"}},\"messages\":[]}"),
    );
    try std.testing.expectError(
        error.InvalidSchema,
        parseApiRequest(allocator, "POST", "/v1/chat/completions", "{\"response_format\":{\"type\":\"json_schema\",\"json_schema\":{\"name\":\"x\",\"schema\":{\"type\":\"string\",\"minLength\":2}}},\"messages\":[]}"),
    );
}

test "Prometheus /metrics, error JSON formatting, and video_url frame-list parsing" {
    const allocator = std.testing.allocator;

    try std.testing.expectEqual(RouteKind.metrics, matchRoute("GET", "/metrics"));
    try std.testing.expectEqual(RouteKind.metrics, matchRoute("GET", "/metrics?format=prom"));
    try std.testing.expectEqual(RouteKind.debug_profile, matchRoute("GET", "/debug/profile"));
    try std.testing.expectEqual(RouteKind.not_found, matchRoute("POST", "/debug/profile"));

    const prom = try formatPrometheusMetrics(allocator, .{
        .engine = .{
            .active_requests = 2,
            .waiting_requests = 1,
            .tp_world = 4,
            .kv_blocks_free = 100,
            .kv_blocks_total = 128,
            .total_prefill_tokens_saved = 50,
            .total_prefill_tokens_computed = 150,
            .total_requests_completed = 7,
            .total_requests_cancelled = 1,
            .total_vision_calls = 3,
        },
        .active_connections = 3,
        .http_err_400 = 1,
        .http_err_413 = 2,
        .http_err_422 = 3,
        .http_err_500 = 0,
    });
    defer allocator.free(prom);
    try std.testing.expect(std.mem.indexOf(u8, prom, "hix2_requests_active 2") != null);
    try std.testing.expect(std.mem.indexOf(u8, prom, "hix2_http_errors_total{code=\"413\"} 2") != null);
    try std.testing.expect(std.mem.indexOf(u8, prom, "hix2_requests_cancelled_total 1") != null);
    try std.testing.expect(std.mem.indexOf(u8, prom, "vllm:num_requests_running 2") != null);
    try std.testing.expect(std.mem.indexOf(u8, prom, "vllm:num_requests_waiting 1") != null);
    try std.testing.expect(std.mem.indexOf(u8, prom, "vllm:kv_cache_usage_perc 0.218750") != null);
    try std.testing.expect(std.mem.indexOf(u8, prom, "vllm:prompt_tokens_total 200") != null);
    try std.testing.expect(std.mem.indexOf(u8, prom, "vllm:prompt_tokens_cached_total 50") != null);
    try std.testing.expect(std.mem.indexOf(u8, prom, "vllm:request_success_total 7") != null);
    try std.testing.expect(std.mem.indexOf(u8, prom, "vllm:cache_config_info{block_size=\"16\",num_gpu_blocks=\"128\"} 1") != null);
    try std.testing.expect(std.mem.indexOf(u8, prom, "vllm:spec_decode_num_drafts_total 0") != null);
    try std.testing.expect(std.mem.indexOf(u8, prom, "vllm:spec_decode_num_draft_tokens_total 0") != null);
    try std.testing.expect(std.mem.indexOf(u8, prom, "vllm:spec_decode_num_accepted_tokens_total 0") != null);
    try std.testing.expect(std.mem.indexOf(u8, prom, "vllm:spec_decode_draft_acceptance_rate") == null);

    const prom_spec = try formatPrometheusMetrics(allocator, .{
        .engine = .{
            .total_spec_steps = 10,
            .total_spec_proposed = 20,
            .total_spec_accepted = 15,
            .total_suffix_proposals = 12,
            .total_suffix_accepted = 9,
        },
    });
    defer allocator.free(prom_spec);
    try std.testing.expect(std.mem.indexOf(u8, prom_spec, "hix2_spec_steps_total 10") != null);
    try std.testing.expect(std.mem.indexOf(u8, prom_spec, "hix2_spec_proposed_total 20") != null);
    try std.testing.expect(std.mem.indexOf(u8, prom_spec, "hix2_spec_accepted_total 15") != null);
    try std.testing.expect(std.mem.indexOf(u8, prom_spec, "hix2_spec_accept_rate 0.750000") != null);
    try std.testing.expect(std.mem.indexOf(u8, prom_spec, "hix2_spec_tokens_per_step 2.500000") != null);
    try std.testing.expect(std.mem.indexOf(u8, prom_spec, "hix2_spec_suffix_proposals_total 12") != null);
    try std.testing.expect(std.mem.indexOf(u8, prom_spec, "hix2_spec_suffix_accepted_total 9") != null);
    try std.testing.expect(std.mem.indexOf(u8, prom_spec, "hix2_spec_suffix_hit_rate 0.750000") != null);
    try std.testing.expect(std.mem.indexOf(u8, prom_spec, "vllm:spec_decode_num_drafts_total 10") != null);
    try std.testing.expect(std.mem.indexOf(u8, prom_spec, "vllm:spec_decode_num_draft_tokens_total 20") != null);
    try std.testing.expect(std.mem.indexOf(u8, prom_spec, "vllm:spec_decode_num_accepted_tokens_total 15") != null);
    try std.testing.expect(std.mem.indexOf(u8, prom_spec, "vllm:spec_decode_draft_acceptance_rate 0.750000") != null);

    const err_json = try formatApiErrorJson(allocator, "invalid_request_error", "bad \"json\"\nline");
    defer allocator.free(err_json);
    try std.testing.expect(std.mem.indexOf(u8, err_json, "\"type\":\"invalid_request_error\"") != null);
    try std.testing.expect(std.mem.indexOf(u8, err_json, "\"message\":\"bad \\\"json\\\"\\nline\"") != null);

    // 2-frame video_url list
    const ppm_raw = "P6\n1 1\n255\n\x10\x20\x30";
    const b64_len = std.base64.standard.Encoder.calcSize(ppm_raw.len);
    const b64 = try allocator.alloc(u8, b64_len);
    defer allocator.free(b64);
    _ = std.base64.standard.Encoder.encode(b64, ppm_raw);

    const vid_body = try std.fmt.allocPrint(
        allocator,
        "{{\"model\":\"inkling-2-mini\",\"messages\":[{{\"role\":\"user\",\"content\":[{{\"type\":\"video_url\",\"video_url\":{{\"frames\":[\"data:image/x-portable-pixmap;base64,{s}\",\"data:image/x-portable-pixmap;base64,{s}\"]}}}},{{\"type\":\"text\",\"text\":\"Describe clip\"}}]}}]}}",
        .{ b64, b64 },
    );
    defer allocator.free(vid_body);

    var vid_req = try parseApiRequest(allocator, "POST", "/v1/chat/completions", vid_body);
    defer vid_req.deinit();
    try std.testing.expectEqual(@as(usize, 2), vid_req.images.len);
    const first_m = std.mem.indexOf(u8, vid_req.prompt_text, "<|content_image|>") orelse return error.TestUnexpectedResult;
    try std.testing.expect(std.mem.indexOfPos(u8, vid_req.prompt_text, first_m + "<|content_image|>".len, "<|content_image|>") != null);

    // Raw video container URI cleanly returns error.UnsupportedMediaType (mapped to HTTP 422)
    const raw_vid_body = "{\"model\":\"inkling-2-mini\",\"messages\":[{\"role\":\"user\",\"content\":[{\"type\":\"video_url\",\"video_url\":{\"url\":\"data:video/mp4;base64,AAAA\"}}]}]}";
    try std.testing.expectError(error.UnsupportedMediaType, parseApiRequest(allocator, "POST", "/v1/chat/completions", raw_vid_body));
}

test "formatModelsJson escapes custom served model ids and parseApiRequestWithDefault uses default" {
    const allocator = std.testing.allocator;
    const j = try formatModelsJson(allocator, "BlivionIaG/Inkling-2-Mini-HI2-3.5bpw", 131_072);
    defer allocator.free(j);
    try std.testing.expect(std.mem.indexOf(u8, j, "\"id\":\"BlivionIaG/Inkling-2-Mini-HI2-3.5bpw\"") != null);
    try std.testing.expect(std.mem.indexOf(u8, j, ",\"object\":\"model\",\"owned_by\":\"hix2\",\"max_model_len\":131072}]}\n") != null);
    const parsed = try std.json.parseFromSlice(std.json.Value, allocator, j, .{});
    defer parsed.deinit();

    const no_model = "{\"prompt\":\"hello\"}";
    var req = try parseApiRequestWithDefault(allocator, "POST", "/v1/completions", no_model, "custom/model-1");
    defer req.deinit();
    try std.testing.expectEqualStrings("custom/model-1", req.model_name);

    const j_moe = try formatModelsJsonWithMoe(allocator, "Qwen/Qwen4-35B-A3B", 131_072, 16, 8, true);
    defer allocator.free(j_moe);
    try std.testing.expect(std.mem.indexOf(u8, j_moe, "\"moe_topk\":16,\"moe_topk_trained\":8,\"moe_token_alpha\":\"on\"") != null);
    const parsed_moe = try std.json.parseFromSlice(std.json.Value, allocator, j_moe, .{});
    defer parsed_moe.deinit();
}

test "parseApiRequestWithTemplate formats ChatML for OpenAI and Anthropic routes" {
    const allocator = std.testing.allocator;
    const oai_body = "{\"model\":\"qwen4-35b\",\"messages\":[{\"role\":\"system\",\"content\":\"Be concise.\"},{\"role\":\"user\",\"content\":\"Hi\"}]}";
    var oai_req = try parseApiRequestWithTemplate(allocator, "POST", "/v1/chat/completions", oai_body, "qwen4-35b", .chatml);
    defer oai_req.deinit();
    try std.testing.expectEqualStrings(
        "<|im_start|>system\nBe concise.<|im_end|>\n<|im_start|>user\nHi<|im_end|>\n<|im_start|>assistant\n",
        oai_req.prompt_text,
    );

    const ant_body = "{\"model\":\"qwen4-35b\",\"system\":\"Sys\",\"messages\":[{\"role\":\"user\",\"content\":\"Ping\"}]}";
    var lfm_req = try parseApiRequestWithTemplate(allocator, "POST", "/v1/chat/completions", oai_body, "lfm3", .lfm3);
    defer lfm_req.deinit();
    try std.testing.expectEqualStrings(
        "<|startoftext|><|im_start|>system\nBe concise.<|im_end|>\n<|im_start|>user\nHi<|im_end|>\n<|im_start|>assistant\n<think></think>",
        lfm_req.prompt_text,
    );
    var m5_req = try parseApiRequestWithTemplate(allocator, "POST", "/v1/chat/completions", oai_body, "mistral5", .mistral5);
    defer m5_req.deinit();
    try std.testing.expectEqualStrings(
        "<s>[SYSTEM_PROMPT]Be concise.[/SYSTEM_PROMPT][MODEL_SETTINGS]{\"reasoning_effort\": \"high\"}[/MODEL_SETTINGS][INST]Hi[/INST]",
        m5_req.prompt_text,
    );
    var mg_req = try parseApiRequestWithTemplate(allocator, "POST", "/v1/chat/completions", oai_body, "muse-glimmer-1.5-30b", .muse_glimmer);
    defer mg_req.deinit();
    try std.testing.expectEqualStrings(
        "<|begin_of_text|><|start|>system<|message|>Be concise.<|eot|><|start|>user<|message|>Hi<|eot|><|start|>assistant to=user<|message|>",
        mg_req.prompt_text,
    );
    const mg_no_sys_body = "{\"model\":\"muse-glimmer-1.5-30b\",\"messages\":[{\"role\":\"user\",\"content\":\"Hi\"}]}";
    var mg_no_sys_req = try parseApiRequestWithTemplate(allocator, "POST", "/v1/chat/completions", mg_no_sys_body, "muse-glimmer-1.5-30b", .muse_glimmer);
    defer mg_no_sys_req.deinit();
    try std.testing.expect(std.mem.indexOf(u8, mg_no_sys_req.prompt_text, "# Valid recipients: \"user\".<|eot|><|start|>user<|message|>Hi<|eot|><|start|>assistant to=user<|message|>") != null);
    var ant_req = try parseApiRequestWithTemplate(allocator, "POST", "/v1/messages", ant_body, "qwen4-35b", .chatml);
    defer ant_req.deinit();
    try std.testing.expectEqualStrings(
        "<|im_start|>system\nSys<|im_end|>\n<|im_start|>user\nPing<|im_end|>\n<|im_start|>assistant\n",
        ant_req.prompt_text,
    );
}

test "parseApiRequestWithOpts rejects vision when unsupported and decodes JPEG CPU fallback when VCN disabled" {
    const allocator = std.testing.allocator;
    const vcn_mod = @import("../hal/vcn.zig");
    const b64_len = std.base64.standard.Encoder.calcSize(vcn_mod.TEST_JPEG_64X64.len);
    const b64_buf = try allocator.alloc(u8, b64_len);
    defer allocator.free(b64_buf);
    _ = std.base64.standard.Encoder.encode(b64_buf, &vcn_mod.TEST_JPEG_64X64);

    const body = try std.fmt.allocPrint(
        allocator,
        "{{\"model\":\"test\",\"messages\":[{{\"role\":\"user\",\"content\":[{{\"type\":\"image_url\",\"image_url\":{{\"url\":\"data:image/jpeg;base64,{s}\"}}}},{{\"type\":\"text\",\"text\":\"describe\"}}]}}]}}",
        .{b64_buf},
    );
    defer allocator.free(body);

    try std.testing.expectError(
        error.VisionNotSupportedYet,
        parseApiRequestWithOpts(allocator, "POST", "/v1/chat/completions", body, "test", .{
            .template = .chatml,
            .allow_vcn_defer = false,
            .supports_vision = false,
        }),
    );

    var cpu_req = try parseApiRequestWithOpts(allocator, "POST", "/v1/chat/completions", body, "test", .{
        .template = .chatml,
        .allow_vcn_defer = false,
        .supports_vision = true,
    });
    defer cpu_req.deinit();
    try std.testing.expectEqual(@as(usize, 1), cpu_req.images.len);
    try std.testing.expect(cpu_req.images[0].jpeg_bytes == null);
    try std.testing.expectEqual(@as(usize, 64 * 64 * 3), cpu_req.images[0].rgb.len);
}

test "stream_options include_usage and prompt_tokens_details cached_tokens" {
    const allocator = std.testing.allocator;
    const body = "{\"model\":\"qwen4\",\"stream\":true,\"stream_options\":{\"include_usage\":true},\"messages\":[{\"role\":\"user\",\"content\":\"hi\"}]}";
    var req = try parseApiRequestWithTemplate(allocator, "POST", "/v1/chat/completions", body, "qwen4", .chatml);
    defer req.deinit();
    try std.testing.expect(req.include_usage);

    var sse_buf = std.ArrayList(u8).empty;
    defer sse_buf.deinit(allocator);
    try appendOpenAiSseUsageEscaped(allocator, &sse_buf, true, 9, "\"qwen4\"", 128, 16, 96);
    try std.testing.expect(std.mem.indexOf(u8, sse_buf.items, "\"choices\":[]") != null);
    try std.testing.expect(std.mem.indexOf(u8, sse_buf.items, "\"prompt_tokens\":128") != null);
    try std.testing.expect(std.mem.indexOf(u8, sse_buf.items, "\"completion_tokens\":16") != null);
    try std.testing.expect(std.mem.indexOf(u8, sse_buf.items, "\"cached_tokens\":96") != null);

    const rest_chat = try formatChatCompletionJson(allocator, 9, "qwen4", "ok", 128, 16, 64, "stop");
    defer allocator.free(rest_chat);
    try std.testing.expect(std.mem.indexOf(u8, rest_chat, "\"prompt_tokens_details\":{\"cached_tokens\":64}") != null);
}

test "formatPrometheusMetrics emits GPU telemetry gauges and omits null attributes" {
    const allocator = std.testing.allocator;

    var gt = telemetry.TelemetrySnapshot{
        .num_gpus = 2,
        .kfd_evicted_ms = 42,
    };
    gt.gpus[0] = .{
        .valid = true,
        .gpu_index = 0,
        .drm_render_minor = 128,
        .temp_edge_c = 44.0,
        .temp_junction_c = 51.0,
        .temp_mem_c = 58.0,
        .power_watts = 142.5,
        .power_cap_watts = 175.0,
        .clock_sclk_mhz = 2100.0,
        .clock_mclk_mhz = 1000.0,
        .voltage_vddgfx_v = 0.912,
        .fan_rpm = null,
        .vram_used_bytes = 1073741824,
        .vram_total_bytes = 32195477504,
        .gtt_used_bytes = 268435456,
        .gtt_total_bytes = 270329966592,
        .gpu_busy_percent = 73,
        .mem_busy_percent = 41,
        .pcie_link_speed_gts = 16.0,
        .pcie_link_width = 16,
        .ecc_enabled = 1,
        .ecc_umc_ce = 3,
        .ecc_umc_ue = 0,
        .ecc_umc_de = 1,
        .ecc_bad_pages = 0,
        .vcn_enabled = 1,
    };
    gt.gpus[1] = .{
        .valid = true,
        .gpu_index = 1,
        .drm_render_minor = 129,
        .temp_edge_c = 40.0,
        .fan_rpm = 1234,
        .ecc_enabled = 0,
        .vcn_enabled = 0,
    };

    const prom = try formatPrometheusMetrics(allocator, .{
        .gpu_telemetry = gt,
    });
    defer allocator.free(prom);

    // # TYPE header appears once per metric family
    const first_temp_hdr = std.mem.indexOf(u8, prom, "# TYPE hix2_gpu_temp_celsius gauge") orelse return error.TestUnexpectedResult;
    try std.testing.expect(std.mem.indexOfPos(u8, prom, first_temp_hdr + 1, "# TYPE hix2_gpu_temp_celsius gauge") == null);

    try std.testing.expect(std.mem.indexOf(u8, prom, "hix2_gpu_temp_celsius{gpu=\"0\",render=\"renderD128\",sensor=\"edge\"} 44.000") != null);
    try std.testing.expect(std.mem.indexOf(u8, prom, "hix2_gpu_temp_celsius{gpu=\"0\",render=\"renderD128\",sensor=\"junction\"} 51.000") != null);
    try std.testing.expect(std.mem.indexOf(u8, prom, "hix2_gpu_temp_celsius{gpu=\"0\",render=\"renderD128\",sensor=\"mem\"} 58.000") != null);
    try std.testing.expect(std.mem.indexOf(u8, prom, "hix2_gpu_temp_celsius{gpu=\"1\",render=\"renderD129\",sensor=\"edge\"} 40.000") != null);
    try std.testing.expect(std.mem.indexOf(u8, prom, "hix2_gpu_power_watts{gpu=\"0\",render=\"renderD128\"} 142.500") != null);
    try std.testing.expect(std.mem.indexOf(u8, prom, "hix2_gpu_power_cap_watts{gpu=\"0\",render=\"renderD128\"} 175.000") != null);
    try std.testing.expect(std.mem.indexOf(u8, prom, "hix2_gpu_clock_mhz{gpu=\"0\",render=\"renderD128\",domain=\"sclk\"} 2100.0") != null);
    try std.testing.expect(std.mem.indexOf(u8, prom, "hix2_gpu_clock_mhz{gpu=\"0\",render=\"renderD128\",domain=\"mclk\"} 1000.0") != null);
    try std.testing.expect(std.mem.indexOf(u8, prom, "hix2_gpu_voltage_volts{gpu=\"0\",render=\"renderD128\"} 0.912") != null);
    try std.testing.expect(std.mem.indexOf(u8, prom, "hix2_gpu_fan_rpm{gpu=\"0\",render=\"renderD128\"}") == null);
    try std.testing.expect(std.mem.indexOf(u8, prom, "hix2_gpu_fan_rpm{gpu=\"1\",render=\"renderD129\"} 1234") != null);
    try std.testing.expect(std.mem.indexOf(u8, prom, "hix2_gpu_vram_used_bytes{gpu=\"0\",render=\"renderD128\"} 1073741824") != null);
    try std.testing.expect(std.mem.indexOf(u8, prom, "hix2_gpu_vram_total_bytes{gpu=\"0\",render=\"renderD128\"} 32195477504") != null);
    try std.testing.expect(std.mem.indexOf(u8, prom, "hix2_gpu_gtt_used_bytes{gpu=\"0\",render=\"renderD128\"} 268435456") != null);
    try std.testing.expect(std.mem.indexOf(u8, prom, "hix2_gpu_gtt_total_bytes{gpu=\"0\",render=\"renderD128\"} 270329966592") != null);
    try std.testing.expect(std.mem.indexOf(u8, prom, "hix2_gpu_utilization_percent{gpu=\"0\",render=\"renderD128\"} 73") != null);
    try std.testing.expect(std.mem.indexOf(u8, prom, "hix2_gpu_mem_busy_percent{gpu=\"0\",render=\"renderD128\"} 41") != null);
    try std.testing.expect(std.mem.indexOf(u8, prom, "hix2_gpu_pcie_link_speed_gts{gpu=\"0\",render=\"renderD128\"} 16.0") != null);
    try std.testing.expect(std.mem.indexOf(u8, prom, "hix2_gpu_pcie_link_width{gpu=\"0\",render=\"renderD128\"} 16") != null);
    try std.testing.expect(std.mem.indexOf(u8, prom, "hix2_gpu_ecc_enabled{gpu=\"0\",render=\"renderD128\"} 1") != null);
    try std.testing.expect(std.mem.indexOf(u8, prom, "hix2_gpu_ecc_enabled{gpu=\"1\",render=\"renderD129\"} 0") != null);
    try std.testing.expect(std.mem.indexOf(u8, prom, "hix2_gpu_ecc_bad_pages{gpu=\"0\",render=\"renderD128\"} 0") != null);
    try std.testing.expect(std.mem.indexOf(u8, prom, "hix2_gpu_vcn_enabled{gpu=\"0\",render=\"renderD128\"} 1") != null);
    try std.testing.expect(std.mem.indexOf(u8, prom, "hix2_gpu_vcn_enabled{gpu=\"1\",render=\"renderD129\"} 0") != null);
    const first_ecc_hdr = std.mem.indexOf(u8, prom, "# TYPE hix2_gpu_ecc_umc_errors counter") orelse return error.TestUnexpectedResult;
    try std.testing.expect(std.mem.indexOfPos(u8, prom, first_ecc_hdr + 1, "# TYPE hix2_gpu_ecc_umc_errors counter") == null);
    try std.testing.expect(std.mem.indexOf(u8, prom, "hix2_gpu_ecc_umc_errors{gpu=\"0\",render=\"renderD128\",type=\"ce\"} 3") != null);
    try std.testing.expect(std.mem.indexOf(u8, prom, "hix2_gpu_ecc_umc_errors{gpu=\"0\",render=\"renderD128\",type=\"ue\"} 0") != null);
    try std.testing.expect(std.mem.indexOf(u8, prom, "hix2_gpu_ecc_umc_errors{gpu=\"0\",render=\"renderD128\",type=\"de\"} 1") != null);
    try std.testing.expect(std.mem.indexOf(u8, prom, "hix2_kfd_evicted_ms 42") != null);

    // Null attributes across all GPUs omit the metric family completely
    var empty_gt = telemetry.TelemetrySnapshot{ .num_gpus = 1 };
    empty_gt.gpus[0] = .{ .valid = true, .gpu_index = 0, .drm_render_minor = 128 };
    const prom_empty = try formatPrometheusMetrics(allocator, .{ .gpu_telemetry = empty_gt });
    defer allocator.free(prom_empty);
    try std.testing.expect(std.mem.indexOf(u8, prom_empty, "hix2_gpu_") == null);
    try std.testing.expect(std.mem.indexOf(u8, prom_empty, "hix2_kfd_evicted_ms") == null);
}

test "OpenAI chat/completions and Anthropic messages parse optional steer_alpha override" {
    const allocator = std.testing.allocator;

    // Default null when omitted
    {
        const body = "{\"model\":\"qwen4\",\"messages\":[{\"role\":\"user\",\"content\":\"hi\"}]}";
        var req = try parseApiRequestWithTemplate(allocator, "POST", "/v1/chat/completions", body, "qwen4", .chatml);
        defer req.deinit();
        try std.testing.expect(req.sampling.steer_alpha == null);
    }
    // Explicit 0.0 disables steering for request on OpenAI chat/completions
    {
        const body = "{\"model\":\"qwen4\",\"steer_alpha\":0.0,\"messages\":[{\"role\":\"user\",\"content\":\"hi\"}]}";
        var req = try parseApiRequestWithTemplate(allocator, "POST", "/v1/chat/completions", body, "qwen4", .chatml);
        defer req.deinit();
        try std.testing.expectEqual(@as(f32, 0.0), req.sampling.steer_alpha.?);
    }
    // Explicit float/int override on Anthropic /v1/messages
    {
        const body = "{\"model\":\"qwen4\",\"steer_alpha\":1.75,\"messages\":[{\"role\":\"user\",\"content\":\"hi\"}]}";
        var req = try parseApiRequestWithTemplate(allocator, "POST", "/v1/messages", body, "qwen4", .chatml);
        defer req.deinit();
        try std.testing.expectApproxEqAbs(@as(f32, 1.75), req.sampling.steer_alpha.?, 1e-6);
    }
    // Explicit null keeps server default
    {
        const body = "{\"model\":\"qwen4\",\"steer_alpha\":null,\"prompt\":\"hi\"}";
        var req = try parseApiRequestWithTemplate(allocator, "POST", "/v1/completions", body, "qwen4", .chatml);
        defer req.deinit();
        try std.testing.expect(req.sampling.steer_alpha == null);
    }
    // Invalid type rejected
    {
        const body = "{\"model\":\"qwen4\",\"steer_alpha\":\"bad\",\"messages\":[{\"role\":\"user\",\"content\":\"hi\"}]}";
        try std.testing.expectError(error.InvalidJsonBody, parseApiRequestWithTemplate(allocator, "POST", "/v1/chat/completions", body, "qwen4", .chatml));
    }
}

test "deepseek41 chat template marks prior assistant turns with Assistant token" {
    const allocator = std.testing.allocator;
    const body =
        "{\"model\":\"dsv41\",\"messages\":[" ++
        "{\"role\":\"system\",\"content\":\"Be concise.\"}," ++
        "{\"role\":\"developer\",\"content\":\"Use metric.\"}," ++
        "{\"role\":\"user\",\"content\":\"Hi\"}," ++
        "{\"role\":\"assistant\",\"content\":\"Hello!\"}," ++
        "{\"role\":\"user\",\"content\":\"2+2?\"}" ++
        "]}";
    var req = try parseApiRequestWithTemplate(allocator, "POST", "/v1/chat/completions", body, "dsv41", .deepseek41);
    defer req.deinit();
    try std.testing.expectEqualStrings(
        "<｜begin▁of▁sentence｜><｜System｜>Be concise.<｜System｜>Use metric.<｜User｜>Hi<｜Assistant｜>Hello!<｜end▁of▁sentence｜><｜User｜>2+2?<｜Assistant｜><think>",
        req.prompt_text,
    );
}

test "Mistral5 native tools render request history and structured responses" {
    const allocator = std.testing.allocator;
    const body =
        \\{"model":"mistral5","tools":[{"type":"function","function":{"name":"get_weather","description":"Weather","parameters":{"type":"object"}}}],"messages":[{"role":"system","content":"Sys"},{"role":"user","content":"Weather?"},{"role":"assistant","content":"","tool_calls":[{"id":"abc","type":"function","function":{"name":"get_weather","arguments":"{\"city\":\"Paris\"}"}}]},{"role":"tool","tool_call_id":"abc","content":"sunny"}]}
    ;
    var req = try parseApiRequestWithTemplate(allocator, "POST", "/v1/chat/completions", body, "mistral5", .mistral5);
    defer req.deinit();
    try std.testing.expect(req.allow_native_tools);
    try std.testing.expectEqualStrings(
        "<s>[SYSTEM_PROMPT]Sys[/SYSTEM_PROMPT][AVAILABLE_TOOLS][{\"type\":\"function\",\"function\":{\"name\":\"get_weather\",\"description\":\"Weather\",\"parameters\":{\"type\":\"object\"}}}][/AVAILABLE_TOOLS][MODEL_SETTINGS]{\"reasoning_effort\": \"high\"}[/MODEL_SETTINGS][INST]Weather?[/INST][TOOL_CALLS]get_weather[ARGS]{\"city\":\"Paris\"}</s>[TOOL_RESULTS]sunny[/TOOL_RESULTS]",
        req.prompt_text,
    );

    const none_body = "{\"model\":\"mistral5\",\"tool_choice\":\"none\",\"tools\":[{\"type\":\"function\",\"function\":{\"name\":\"get_weather\"}}],\"messages\":[{\"role\":\"user\",\"content\":\"Hi\"}]}";
    var none_req = try parseApiRequestWithTemplate(allocator, "POST", "/v1/chat/completions", none_body, "mistral5", .mistral5);
    defer none_req.deinit();
    try std.testing.expect(!none_req.allow_native_tools);
    try std.testing.expect(std.mem.indexOf(u8, none_req.prompt_text, "[AVAILABLE_TOOLS]") == null);

    const auto_body = "{\"model\":\"mistral5\",\"tool_choice\":\"auto\",\"tools\":[{\"type\":\"function\",\"function\":{\"name\":\"get_weather\"}}],\"messages\":[{\"role\":\"user\",\"content\":\"Hi\"}]}";
    var auto_req = try parseApiRequestWithTemplate(allocator, "POST", "/v1/chat/completions", auto_body, "mistral5", .mistral5);
    defer auto_req.deinit();
    try std.testing.expect(auto_req.allow_native_tools);

    const required_body = "{\"model\":\"mistral5\",\"tool_choice\":\"required\",\"tools\":[{\"type\":\"function\",\"function\":{\"name\":\"get_weather\"}}],\"messages\":[{\"role\":\"user\",\"content\":\"Hi\"}]}";
    try std.testing.expectError(error.InvalidJsonBody, parseApiRequestWithTemplate(allocator, "POST", "/v1/chat/completions", required_body, "mistral5", .mistral5));

    const named_body = "{\"model\":\"mistral5\",\"tool_choice\":{\"type\":\"function\",\"function\":{\"name\":\"get_weather\"}},\"tools\":[{\"type\":\"function\",\"function\":{\"name\":\"get_weather\"}}],\"messages\":[{\"role\":\"user\",\"content\":\"Hi\"}]}";
    try std.testing.expectError(error.InvalidJsonBody, parseApiRequestWithTemplate(allocator, "POST", "/v1/chat/completions", named_body, "mistral5", .mistral5));

    const sys_only_body = "{\"model\":\"mistral5\",\"reasoning_effort\":\"max\",\"tools\":[{\"type\":\"function\",\"function\":{\"name\":\"get_weather\"}}],\"messages\":[{\"role\":\"system\",\"content\":\"Sys\"}]}";
    var sys_only_req = try parseApiRequestWithTemplate(allocator, "POST", "/v1/chat/completions", sys_only_body, "mistral5", .mistral5);
    defer sys_only_req.deinit();
    try std.testing.expect(std.mem.indexOf(u8, sys_only_req.prompt_text, "[AVAILABLE_TOOLS]") != null);
    try std.testing.expect(std.mem.indexOf(u8, sys_only_req.prompt_text, "\"reasoning_effort\": \"max\"") != null);

    const sys_only_anth_body = "{\"model\":\"mistral5\",\"reasoning_effort\":\"max\",\"system\":\"Sys\",\"messages\":[]}";
    var sys_only_anth_req = try parseApiRequestWithTemplate(allocator, "POST", "/v1/messages", sys_only_anth_body, "mistral5", .mistral5);
    defer sys_only_anth_req.deinit();
    try std.testing.expect(std.mem.indexOf(u8, sys_only_anth_req.prompt_text, "\"reasoning_effort\": \"max\"") != null);

    const plain_body = "{\"model\":\"mistral5\",\"messages\":[{\"role\":\"user\",\"content\":\"Hi\"}]}";
    var plain_req = try parseApiRequestWithTemplate(allocator, "POST", "/v1/chat/completions", plain_body, "mistral5", .mistral5);
    defer plain_req.deinit();
    try std.testing.expect(!plain_req.allow_native_tools);

    const precision_body = "{\"model\":\"mistral5\",\"tools\":[{\"type\":\"function\",\"function\":{\"name\":\"get_weather\",\"parameters\":{\"type\":\"object\",\"maximum\":0.123456789012345678901}}}],\"messages\":[{\"role\":\"user\",\"content\":\"Hi\"}]}";
    var precision_req = try parseApiRequestWithTemplate(allocator, "POST", "/v1/chat/completions", precision_body, "mistral5", .mistral5);
    defer precision_req.deinit();
    try std.testing.expect(std.mem.indexOf(u8, precision_req.prompt_text, "0.123456789012345678901") != null);

    var parsed = try mistral5_tools.parseOutput(
        allocator,
        9,
        "Checking[TOOL_CALLS]get_weather[ARGS]{\"city\":\"Paris\"}",
    );
    defer parsed.deinit(allocator);
    const response = try formatChatCompletionJsonWithTools(allocator, 9, "mistral5", parsed.content, parsed.calls, 20, 8, 4, "tool_calls");
    defer allocator.free(response);
    const document = try std.json.parseFromSlice(std.json.Value, allocator, response, .{});
    defer document.deinit();
    const choice = document.value.object.get("choices").?.array.items[0].object;
    try std.testing.expectEqualStrings("tool_calls", choice.get("finish_reason").?.string);
    const message = choice.get("message").?.object;
    try std.testing.expectEqualStrings("Checking", message.get("content").?.string);
    const calls = message.get("tool_calls").?.array.items;
    try std.testing.expectEqual(@as(usize, 1), calls.len);
    try std.testing.expectEqualStrings("get_weather", calls[0].object.get("function").?.object.get("name").?.string);

    var sse = std.ArrayList(u8).empty;
    defer sse.deinit(allocator);
    try appendOpenAiSseToolCallsEscaped(allocator, &sse, 9, "\"mistral5\"", parsed.calls, "tool_calls");
    try std.testing.expect(std.mem.indexOf(u8, sse.items, "\"index\":0") != null);
    try std.testing.expect(std.mem.indexOf(u8, sse.items, "\"finish_reason\":\"tool_calls\"") != null);
}

test "request numeric overflow is rejected without contaminating sampling" {
    const allocator = std.testing.allocator;
    const body = "{\"model\":\"mistral5\",\"temperature\":1e999,\"top_p\":-1e999,\"messages\":[{\"role\":\"user\",\"content\":\"Hi\"}]}";
    var req = try parseApiRequestWithTemplate(allocator, "POST", "/v1/chat/completions", body, "mistral5", .mistral5);
    defer req.deinit();
    try std.testing.expectEqual(@as(f32, 0.0), req.sampling.temperature);
    try std.testing.expectEqual(@as(f32, 1.0), req.sampling.top_p);
    try std.testing.expect(jsonFloat(std.json.Value{ .number_string = "1e999" }) == null);
    try std.testing.expectEqual(@as(f32, 0.0), jsonFps(std.json.Value{ .number_string = "1e999" }));

    const steer_body = "{\"model\":\"mistral5\",\"steer_alpha\":1e999,\"messages\":[{\"role\":\"user\",\"content\":\"Hi\"}]}";
    try std.testing.expectError(error.InvalidJsonBody, parseApiRequestWithTemplate(allocator, "POST", "/v1/chat/completions", steer_body, "mistral5", .mistral5));
}

test "HTTP API defaults max_tokens when omitted or null and honors explicit values" {
    const allocator = std.testing.allocator;

    const omitted_body = "{\"model\":\"mistral5\",\"messages\":[{\"role\":\"user\",\"content\":\"Hi\"}]}";
    var omitted = try parseApiRequestWithTemplate(allocator, "POST", "/v1/chat/completions", omitted_body, "mistral5", .mistral5);
    defer omitted.deinit();
    try std.testing.expectEqual(DEFAULT_API_MAX_TOKENS, omitted.sampling.max_tokens);

    const null_body = "{\"model\":\"mistral5\",\"max_tokens\":null,\"messages\":[{\"role\":\"user\",\"content\":\"Hi\"}]}";
    var null_req = try parseApiRequestWithTemplate(allocator, "POST", "/v1/chat/completions", null_body, "mistral5", .mistral5);
    defer null_req.deinit();
    try std.testing.expectEqual(DEFAULT_API_MAX_TOKENS, null_req.sampling.max_tokens);

    const null_fallback_body = "{\"model\":\"mistral5\",\"max_tokens\":null,\"max_completion_tokens\":512,\"messages\":[{\"role\":\"user\",\"content\":\"Hi\"}]}";
    var fallback_req = try parseApiRequestWithTemplate(allocator, "POST", "/v1/chat/completions", null_fallback_body, "mistral5", .mistral5);
    defer fallback_req.deinit();
    try std.testing.expectEqual(@as(u32, 512), fallback_req.sampling.max_tokens);

    const null_both_body = "{\"model\":\"mistral5\",\"max_tokens\":null,\"max_completion_tokens\":null,\"messages\":[{\"role\":\"user\",\"content\":\"Hi\"}]}";
    var null_both = try parseApiRequestWithTemplate(allocator, "POST", "/v1/chat/completions", null_both_body, "mistral5", .mistral5);
    defer null_both.deinit();
    try std.testing.expectEqual(DEFAULT_API_MAX_TOKENS, null_both.sampling.max_tokens);

    const explicit_body = "{\"model\":\"mistral5\",\"max_tokens\":64,\"messages\":[{\"role\":\"user\",\"content\":\"Hi\"}]}";
    var explicit = try parseApiRequestWithTemplate(allocator, "POST", "/v1/chat/completions", explicit_body, "mistral5", .mistral5);
    defer explicit.deinit();
    try std.testing.expectEqual(@as(u32, 64), explicit.sampling.max_tokens);

    const anth_omitted_body = "{\"model\":\"mistral5\",\"messages\":[{\"role\":\"user\",\"content\":\"Hi\"}]}";
    var anth_omitted = try parseApiRequestWithTemplate(allocator, "POST", "/v1/messages", anth_omitted_body, "mistral5", .mistral5);
    defer anth_omitted.deinit();
    try std.testing.expectEqual(DEFAULT_API_MAX_TOKENS, anth_omitted.sampling.max_tokens);

    const huge_body = "{\"model\":\"mistral5\",\"max_tokens\":9999999999999,\"messages\":[{\"role\":\"user\",\"content\":\"Hi\"}]}";
    var huge = try parseApiRequestWithTemplate(allocator, "POST", "/v1/chat/completions", huge_body, "mistral5", .mistral5);
    defer huge.deinit();
    try std.testing.expectEqual(std.math.maxInt(u32), huge.sampling.max_tokens);
}

test "OMP and FreeHand routes, CORS preflight, and /v1/models capability metadata" {
    const allocator = std.testing.allocator;
    _ = tool_calls_mod;

    try std.testing.expectEqual(RouteKind.decisions_probe, matchRoute("GET", "/v1/systemone"));
    try std.testing.expectEqual(RouteKind.decisions, matchRoute("POST", "/v1/systemone"));
    try std.testing.expectEqual(RouteKind.decisions_probe, matchRoute("GET", "/alpha/decisions"));
    try std.testing.expectEqual(RouteKind.decisions, matchRoute("POST", "/alpha/decisions"));
    try std.testing.expectEqual(RouteKind.audio_generations, matchRoute("POST", "/v1/audio/generations"));
    try std.testing.expectEqual(RouteKind.cors_preflight, matchRoute("OPTIONS", "/v1/audio/generations"));
    try std.testing.expectEqual(RouteKind.cors_preflight, matchRoute("OPTIONS", "/v1/spotlight"));
    try std.testing.expectEqual(RouteKind.cors_preflight, matchRoute("OPTIONS", "/v1/systemone"));
    try std.testing.expectEqual(RouteKind.cors_preflight, matchRoute("OPTIONS", "/alpha/decisions"));
    try std.testing.expectEqual(RouteKind.cors_preflight, matchRoute("OPTIONS", "/v1/chat/completions"));
    try std.testing.expectEqual(RouteKind.cors_preflight, matchRoute("OPTIONS", "/v1/messages"));

    const models_json = try formatModelsJsonWithInfo(allocator, "Qwen/Qwen4-35B-A3B", 262_144, .{
        .tools = true,
        .reasoning = true,
        .vision = true,
        .audio = false,
        .spotlight = true,
        .decisions = false,
        .moe_topk_active = 16,
        .moe_topk_trained = 8,
        .moe_token_alpha_active = true,
    });
    defer allocator.free(models_json);
    const parsed = try std.json.parseFromSlice(std.json.Value, allocator, models_json, .{});
    defer parsed.deinit();
    const m = parsed.value.object.get("data").?.array.items[0].object;
    try std.testing.expectEqual(@as(i64, 262_144), m.get("context_window").?.integer);
    try std.testing.expectEqual(@as(i64, DEFAULT_API_MAX_TOKENS), m.get("max_output_tokens").?.integer);
    try std.testing.expect(m.get("reasoning").?.bool);
    try std.testing.expect(m.get("tools").?.bool);
    const caps = m.get("capabilities").?.object;
    try std.testing.expect(caps.get("vision").?.bool);
    try std.testing.expect(caps.get("spotlight").?.bool);
    try std.testing.expect(!caps.get("decisions").?.bool);
    try std.testing.expectEqual(@as(i64, 16), m.get("moe_topk").?.integer);
}

test "all 6 model families render OpenAI and Anthropic tool/reasoning round-trips" {
    const allocator = std.testing.allocator;
    const oai_body =
        \\{"model":"m","stream":true,"stream_options":{"include_usage":true},"tools":[{"type":"function","function":{"name":"bash","description":"Run shell","parameters":{"type":"object","properties":{"command":{"type":"string"}},"required":["command"]}}}],"messages":[{"role":"user","content":"uname"},{"role":"assistant","reasoning_content":"check os","content":"","tool_calls":[{"id":"c1","type":"function","function":{"name":"bash","arguments":"{\"command\":\"uname -a\"}"}}]},{"role":"tool","tool_call_id":"c1","content":"Linux"}]}
    ;
    const anth_body =
        \\{"model":"m","stream":true,"thinking":{"type":"enabled"},"tools":[{"name":"bash","description":"Run shell","input_schema":{"type":"object","properties":{"command":{"type":"string"}},"required":["command"]}}],"messages":[{"role":"user","content":"uname"},{"role":"assistant","content":[{"type":"thinking","thinking":"check os"},{"type":"tool_use","id":"tu1","name":"bash","input":{"command":"uname -a"}}]},{"role":"user","content":[{"type":"tool_result","tool_use_id":"tu1","content":"Linux"}]}]}
    ;

    const templates = [_]ChatTemplate{ .mistral5, .chatml, .lfm3, .deepseek41, .muse_glimmer, .inkling2 };
    for (templates) |tpl| {
        var oai_req = try parseApiRequestWithTemplate(allocator, "POST", "/v1/chat/completions", oai_body, "m", tpl);
        defer oai_req.deinit();
        try std.testing.expect(oai_req.allow_native_tools);
        try std.testing.expect(oai_req.include_usage);
        try std.testing.expect(std.mem.indexOf(u8, oai_req.prompt_text, "bash") != null);
        try std.testing.expect(std.mem.indexOf(u8, oai_req.prompt_text, "check os") != null);
        try std.testing.expect(std.mem.indexOf(u8, oai_req.prompt_text, "Linux") != null);

        var anth_req = try parseApiRequestWithTemplate(allocator, "POST", "/v1/messages", anth_body, "m", tpl);
        defer anth_req.deinit();
        try std.testing.expect(anth_req.allow_native_tools);
        try std.testing.expect(anth_req.emit_anthropic_thinking);
        try std.testing.expect(std.mem.indexOf(u8, anth_req.prompt_text, "bash") != null);
        try std.testing.expect(std.mem.indexOf(u8, anth_req.prompt_text, "check os") != null);
        try std.testing.expect(std.mem.indexOf(u8, anth_req.prompt_text, "Linux") != null);

        // Verify key template-specific markers on real round-trips.
        switch (tpl) {
            .mistral5 => {
                try std.testing.expect(std.mem.indexOf(u8, anth_req.prompt_text, "[AVAILABLE_TOOLS]") != null);
                try std.testing.expect(std.mem.indexOf(u8, anth_req.prompt_text, "[TOOL_CALLS]bash[ARGS]") != null);
                try std.testing.expect(std.mem.indexOf(u8, anth_req.prompt_text, "[TOOL_RESULTS]Linux[/TOOL_RESULTS]") != null);
            },
            .chatml => {
                try std.testing.expect(std.mem.indexOf(u8, oai_req.prompt_text, "<tools>") != null);
                try std.testing.expect(std.mem.indexOf(u8, oai_req.prompt_text, "<function=bash>") != null);
                try std.testing.expect(std.mem.indexOf(u8, oai_req.prompt_text, "<|im_start|>user\n<tool_response>") != null);
            },
            .lfm3 => {
                try std.testing.expect(std.mem.indexOf(u8, oai_req.prompt_text, "<tools>") != null);
                try std.testing.expect(std.mem.indexOf(u8, oai_req.prompt_text, "<|im_start|>tool\n<tool_response>") != null);
            },
            .deepseek41 => {
                try std.testing.expect(std.mem.indexOf(u8, oai_req.prompt_text, "<｜DSML｜ calls>") != null);
                try std.testing.expect(std.mem.indexOf(u8, oai_req.prompt_text, "<｜tool▁output▁begin｜>Linux<｜tool▁output▁end｜>") != null);
            },
            .muse_glimmer => {
                try std.testing.expect(std.mem.indexOf(u8, oai_req.prompt_text, "<atem:invoke name=\"bash\">") != null);
                try std.testing.expect(std.mem.indexOf(u8, oai_req.prompt_text, "<|start|>tool bash<|message|><tool_output name=\"bash\">") != null);
                try std.testing.expect(std.mem.endsWith(u8, oai_req.prompt_text, "<|start|>assistant"));
            },
            .inkling2 => {
                try std.testing.expect(std.mem.indexOf(u8, oai_req.prompt_text, "<|message_system|>tool_declare<|content_xml|>") != null);
                try std.testing.expect(std.mem.indexOf(u8, oai_req.prompt_text, "<|content_invoke_tool_json|>{\"args\":") != null);
                try std.testing.expect(std.mem.indexOf(u8, oai_req.prompt_text, "<|message_tool|>bash<|content_text|>Linux<|end_message|>") != null);
                try std.testing.expect(std.mem.endsWith(u8, oai_req.prompt_text, "<|message_model|>"));
            },
        }
    }

    // Anthropic tool_use response formatting (non-stream + SSE).
    const tc_id = try allocator.dupe(u8, "call_9_0");
    defer allocator.free(tc_id);
    const tc_name = try allocator.dupe(u8, "bash");
    defer allocator.free(tc_name);
    const tc_args = try allocator.dupe(u8, "{\"command\":\"pwd\"}");
    defer allocator.free(tc_args);
    const calls = [_]mistral5_tools.ToolCall{.{ .id = tc_id, .name = tc_name, .arguments = tc_args }};
    const resp = try formatAnthropicMessageJsonWithBlocks(allocator, 9, "qwen4", "thinking...", "ok", &calls, 10, 5, "tool_use");
    defer allocator.free(resp);
    const doc = try std.json.parseFromSlice(std.json.Value, allocator, resp, .{});
    defer doc.deinit();
    try std.testing.expectEqualStrings("tool_use", doc.value.object.get("stop_reason").?.string);
    const blocks = doc.value.object.get("content").?.array.items;
    try std.testing.expectEqual(@as(usize, 3), blocks.len);
    try std.testing.expectEqualStrings("thinking", blocks[0].object.get("type").?.string);
    try std.testing.expectEqualStrings("text", blocks[1].object.get("type").?.string);
    try std.testing.expectEqualStrings("tool_use", blocks[2].object.get("type").?.string);
    try std.testing.expectEqualStrings("pwd", blocks[2].object.get("input").?.object.get("command").?.string);

    var sse = std.ArrayList(u8).empty;
    defer sse.deinit(allocator);
    try appendAnthropicSseToolUseBlock(allocator, &sse, 1, calls[0]);
    try std.testing.expect(std.mem.indexOf(u8, sse.items, "\"type\":\"tool_use\"") != null);
    try std.testing.expect(std.mem.indexOf(u8, sse.items, "\"type\":\"input_json_delta\"") != null);
    try std.testing.expect(std.mem.indexOf(u8, sse.items, "\"partial_json\":\"{\\\"command\\\":\\\"pwd\\\"}\"") != null);

    // Muse Glimmer content-only assistant history inside a tool request must emit `to=user`.
    const muse_plain_hist =
        \\{"model":"muse","tools":[{"type":"function","function":{"name":"bash","parameters":{"type":"object"}}}],"messages":[{"role":"user","content":"hi"},{"role":"assistant","content":"Hello!"},{"role":"user","content":"run ls"}]}
    ;
    var muse_req = try parseApiRequestWithTemplate(allocator, "POST", "/v1/chat/completions", muse_plain_hist, "muse", .muse_glimmer);
    defer muse_req.deinit();
    try std.testing.expect(std.mem.indexOf(u8, muse_req.prompt_text, "<|start|>assistant to=user<|message|>Hello!<|eot|>") != null);

    // Audio response preserves both `audio` payload and `reasoning_content`.
    const pcm = [_]u8{ 0, 0, 1, 0 };
    const audio_json = try formatChatCompletionAudioJsonWithReasoning(allocator, 11, "lfm3-omni", "Hi", "plan", &pcm, 8, 4, 2, "stop");
    defer allocator.free(audio_json);
    const audio_doc = try std.json.parseFromSlice(std.json.Value, allocator, audio_json, .{});
    defer audio_doc.deinit();
    const audio_msg = audio_doc.value.object.get("choices").?.array.items[0].object.get("message").?.object;
    try std.testing.expectEqualStrings("plan", audio_msg.get("reasoning_content").?.string);
    try std.testing.expectEqualStrings("wav", audio_msg.get("audio").?.object.get("format").?.string);
    try std.testing.expectEqualStrings("Hi", audio_msg.get("audio").?.object.get("transcript").?.string);
}
