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
    responses,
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

pub const MAX_STOP_SEQUENCES: usize = 64;

pub const ReasoningEffort = enum {
    none,
    minimal,
    low,
    medium,
    high,
    max,
    xhigh,

    pub fn parse(s: []const u8) ?ReasoningEffort {
        if (std.mem.eql(u8, s, "none")) return .none;
        if (std.mem.eql(u8, s, "minimal")) return .minimal;
        if (std.mem.eql(u8, s, "low")) return .low;
        if (std.mem.eql(u8, s, "medium")) return .medium;
        if (std.mem.eql(u8, s, "high")) return .high;
        if (std.mem.eql(u8, s, "max")) return .max;
        if (std.mem.eql(u8, s, "xhigh")) return .xhigh;
        return null;
    }
};

pub const CacheControl = struct {
    kind: []u8 = &.{},
    ttl: ?[]u8 = null,

    pub fn deinit(self: *CacheControl, allocator: std.mem.Allocator) void {
        if (self.kind.len > 0) allocator.free(self.kind);
        if (self.ttl) |t| allocator.free(t);
        self.* = .{};
    }
};

/// Incremental stop-sequence matcher that holds back any trailing byte suffix
/// matching a prefix of a configured stop sequence so partial or complete stop
/// strings are never leaked into streaming SSE output.
pub const StopMatcher = struct {
    sequences: []const []const u8 = &.{},
    pending: std.ArrayList(u8) = .empty,
    matched: bool = false,

    pub const PushResult = struct {
        /// Safe bytes to emit (slice valid until next `push`/`flush`/`deinit`, or caller copies).
        emit: []u8 = &.{},
        matched: bool = false,

        pub fn deinit(self: *PushResult, allocator: std.mem.Allocator) void {
            if (self.emit.len > 0) allocator.free(self.emit);
            self.* = .{};
        }
    };

    pub fn init(sequences: []const []const u8) StopMatcher {
        return .{ .sequences = sequences };
    }

    pub fn deinit(self: *StopMatcher, allocator: std.mem.Allocator) void {
        self.pending.deinit(allocator);
        self.* = .{};
    }

    pub fn active(self: *const StopMatcher) bool {
        return self.sequences.len > 0;
    }

    fn earliestMatch(self: *const StopMatcher, buf: []const u8) ?usize {
        var best: ?usize = null;
        for (self.sequences) |seq| {
            if (seq.len == 0) continue;
            if (std.mem.indexOf(u8, buf, seq)) |idx| {
                if (best == null or idx < best.?) best = idx;
            }
        }
        return best;
    }

    fn holdbackLen(self: *const StopMatcher, buf: []const u8) usize {
        var best: usize = 0;
        for (self.sequences) |seq| {
            if (seq.len <= 1) continue;
            const max_len = @min(seq.len - 1, buf.len);
            var n: usize = max_len;
            while (n > best) : (n -= 1) {
                if (std.mem.eql(u8, buf[buf.len - n ..], seq[0..n])) {
                    best = n;
                    break;
                }
            }
        }
        return best;
    }

    pub fn push(self: *StopMatcher, allocator: std.mem.Allocator, piece: []const u8) !PushResult {
        if (self.matched) return .{ .matched = true };
        if (self.sequences.len == 0) {
            return .{ .emit = if (piece.len > 0) try allocator.dupe(u8, piece) else &.{}, .matched = false };
        }
        if (piece.len > 0) try self.pending.appendSlice(allocator, piece);
        if (self.earliestMatch(self.pending.items)) |idx| {
            self.matched = true;
            const emit: []u8 = if (idx > 0) try allocator.dupe(u8, self.pending.items[0..idx]) else try allocator.alloc(u8, 0);
            self.pending.clearRetainingCapacity();
            return .{ .emit = emit, .matched = true };
        }
        const hold = self.holdbackLen(self.pending.items);
        const safe = self.pending.items.len - hold;
        if (safe == 0) return .{ .matched = false };
        const emit = try allocator.dupe(u8, self.pending.items[0..safe]);
        if (hold > 0) {
            std.mem.copyForwards(u8, self.pending.items[0..hold], self.pending.items[safe..]);
        }
        self.pending.shrinkRetainingCapacity(hold);
        return .{ .emit = emit, .matched = false };
    }

    pub fn flush(self: *StopMatcher, allocator: std.mem.Allocator) !PushResult {
        if (self.matched) return .{ .matched = true };
        if (self.pending.items.len == 0) return .{ .matched = false };
        if (self.earliestMatch(self.pending.items)) |idx| {
            self.matched = true;
            const emit: []u8 = if (idx > 0) try allocator.dupe(u8, self.pending.items[0..idx]) else try allocator.alloc(u8, 0);
            self.pending.clearRetainingCapacity();
            return .{ .emit = emit, .matched = true };
        }
        const emit = try self.pending.toOwnedSlice(allocator);
        return .{ .emit = emit, .matched = false };
    }

    pub fn trimInPlace(text: []const u8, sequences: []const []const u8) struct { text: []const u8, matched: bool } {
        var best: ?usize = null;
        for (sequences) |seq| {
            if (seq.len == 0) continue;
            if (std.mem.indexOf(u8, text, seq)) |idx| {
                if (best == null or idx < best.?) best = idx;
            }
        }
        if (best) |idx| return .{ .text = text[0..idx], .matched = true };
        return .{ .text = text, .matched = false };
    }
};

pub const ToolChoiceConstraint = struct {
    pub const Mode = enum { none, required, named };
    mode: Mode = .none,
    tool_name: ?[]u8 = null,

    pub fn isConstrained(self: ToolChoiceConstraint) bool {
        return self.mode != .none;
    }

    pub fn deinit(self: *ToolChoiceConstraint, allocator: std.mem.Allocator) void {
        if (self.tool_name) |n| allocator.free(n);
        self.* = .{};
    }
};

pub const ParsedApiRequest = struct {
    allocator: std.mem.Allocator,
    route: RouteKind,
    model_name: []u8,
    prompt_text: []u8,
    /// Optional pre-tokenized prompt IDs (e.g. `/v1/completions` with integer array `prompt`).
    prompt_token_ids: ?[]u32 = null,
    /// Optional vLLM `add_special_tokens` override for `/v1/completions`.
    add_special_tokens: ?bool = null,
    images: []mm.DecodedImage,
    sampling: SamplingParams,
    include_usage: bool = false,
    allow_native_tools: bool = false,
    emit_anthropic_thinking: bool = false,
    parallel_tool_calls: bool = true,
    prompt_cache_key: ?[]u8 = null,
    cache_control: ?CacheControl = null,
    reasoning_effort: ?ReasoningEffort = null,
    stop_sequences: [][]u8 = &.{},
    response_format: ResponseFormat = .{},
    tool_choice_constraint: ToolChoiceConstraint = .{},
    /// True when client requested completion token logprobs (`logprobs: true` on chat, or `logprobs: int` on completions).
    logprobs: bool = false,
    /// Number of top alternative tokens requested (`0..20`).
    top_logprobs: u16 = 0,
    /// vLLM extension on `/v1/completions`: non-null requests prompt logprobs with this top-K (`0..256`).
    prompt_logprobs: ?u16 = null,
    /// OpenAI `/v1/completions` `echo` flag.
    echo: bool = false,
    /// Explicit thinking override parsed from `enable_thinking` or `chat_template_kwargs.enable_thinking`.
    enable_thinking: ?bool = null,
    tool_schemas: []tool_calls_mod.ToolSchema = &.{},

    pub fn hasDecodeConstraint(self: *const ParsedApiRequest) bool {
        return grammar_mask.shouldActivate(self.response_format.kind) or
            self.tool_choice_constraint.isConstrained();
    }

    pub fn requestsLogprobs(self: *const ParsedApiRequest) bool {
        return self.logprobs or self.prompt_logprobs != null;
    }

    /// Deterministic best-effort hash of `prompt_cache_key` for cache-affinity
    /// observation/routing on the shared radix prefix cache.
    pub fn promptCacheKeyHash(self: *const ParsedApiRequest) ?u64 {
        const key = self.prompt_cache_key orelse return null;
        if (key.len == 0) return null;
        return std.hash.Wyhash.hash(0, key);
    }

    pub fn deinit(self: *ParsedApiRequest) void {
        self.allocator.free(self.model_name);
        self.allocator.free(self.prompt_text);
        if (self.prompt_token_ids) |ids| self.allocator.free(ids);
        if (self.prompt_cache_key) |k| self.allocator.free(k);
        if (self.cache_control) |*cc| cc.deinit(self.allocator);
        for (self.stop_sequences) |s| self.allocator.free(s);
        if (self.stop_sequences.len > 0) self.allocator.free(self.stop_sequences);
        self.response_format.deinit(self.allocator);
        self.tool_choice_constraint.deinit(self.allocator);
        tool_calls_mod.freeToolSchemas(self.allocator, self.tool_schemas);
        self.tool_schemas = &.{};
        for (self.images) |*img| img.deinit();
        self.allocator.free(self.images);
    }
};

/// Builds a `grammar_mask.DecodeConstraint` from a parsed `ResponseFormat`.
/// Callers own the returned constraint and must call `deinit()`.
pub fn buildDecodeConstraint(
    allocator: std.mem.Allocator,
    rf: ResponseFormat,
    vocab_size: u32,
    cache_slots: usize,
) !grammar_mask.DecodeConstraint {
    return grammar_mask.DecodeConstraint.init(allocator, rf.kind, rf.schema_json, vocab_size, cache_slots);
}

fn parseCacheControlObject(allocator: std.mem.Allocator, val: std.json.Value) !CacheControl {
    if (val != .object) return error.InvalidJsonBody;
    const type_v = val.object.get("type") orelse return error.InvalidJsonBody;
    if (type_v != .string or !std.mem.eql(u8, type_v.string, "ephemeral")) return error.InvalidJsonBody;
    const kind = try allocator.dupe(u8, type_v.string);
    errdefer allocator.free(kind);
    var ttl: ?[]u8 = null;
    if (val.object.get("ttl")) |tv| {
        if (tv != .null) {
            if (tv != .string) return error.InvalidJsonBody;
            ttl = try allocator.dupe(u8, tv.string);
        }
    }
    return .{ .kind = kind, .ttl = ttl };
}

fn parseStopSequences(allocator: std.mem.Allocator, root: std.json.ObjectMap, is_anthropic: bool) ![][]u8 {
    var out = std.ArrayList([]u8).empty;
    errdefer {
        for (out.items) |s| allocator.free(s);
        out.deinit(allocator);
    }
    const field: []const u8 = if (is_anthropic) "stop_sequences" else "stop";
    const val = root.get(field) orelse return try out.toOwnedSlice(allocator);
    switch (val) {
        .null => {},
        .string => |s| {
            if (is_anthropic) return error.InvalidJsonBody;
            if (s.len > 0) try out.append(allocator, try allocator.dupe(u8, s));
        },
        .array => |arr| {
            if (arr.items.len > MAX_STOP_SEQUENCES) return error.InvalidJsonBody;
            for (arr.items) |item| {
                if (item != .string) return error.InvalidJsonBody;
                if (item.string.len > 0) try out.append(allocator, try allocator.dupe(u8, item.string));
            }
        },
        else => return error.InvalidJsonBody,
    }
    return try out.toOwnedSlice(allocator);
}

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
        std.mem.eql(u8, path, "/v1/responses") or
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
    if (std.mem.eql(u8, method, "POST") and std.mem.eql(u8, path, "/v1/responses")) return .responses;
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
                } else if (std.mem.eql(u8, ptype, "text") or std.mem.eql(u8, ptype, "input_text") or std.mem.eql(u8, ptype, "output_text")) {
                    if (obj.get("text")) |tx| {
                        if (tx == .string) try prompt_out.appendSlice(allocator, tx.string);
                    }
                } else if (std.mem.eql(u8, ptype, "image_url") or std.mem.eql(u8, ptype, "input_image")) {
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
        .chatml, .qwen4, .lfm3, .deepseek41 => {
            try prompt.appendSlice(allocator, "<think>");
            try prompt.appendSlice(allocator, text);
            try prompt.appendSlice(allocator, "</think>");
        },
        .hy41 => {
            try prompt.appendSlice(allocator, tool_calls_mod.hy_think_open);
            try prompt.appendSlice(allocator, text);
            try prompt.appendSlice(allocator, tool_calls_mod.hy_think_close);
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
            // The no-thinking generation prefix ends in </think>. It is
            // absent from the returned text. Restore it only for histories
            // explicitly identified as no-thinking, before tokenization.
            if (opts.ds41_no_think_history and reasoning_text == null and tool_calls == null) {
                if (content_val) |cv| {
                    const text = if (cv == .string) std.mem.trimStart(u8, cv.string, " \t\r\n") else "";
                    if (text.len != 0 and !std.mem.startsWith(u8, text, "<think>") and
                        !std.mem.startsWith(u8, text, "</think>"))
                        try prompt.appendSlice(allocator, "</think>");
                }
            }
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
        if (std.mem.eql(u8, role, "assistant")) {
            var emitted = false;
            if (reasoning_text) |rt| {
                try appendReasoningHistory(allocator, prompt, .muse_glimmer, rt);
                emitted = true;
            }
            const has_tc = tool_calls != null and tool_calls.? == .array and tool_calls.?.array.items.len > 0;
            if (content_val) |cv| {
                var tmp = std.ArrayList(u8).empty;
                defer tmp.deinit(allocator);
                try appendContentValue(allocator, cv, &tmp, images, opts);
                if (tmp.items.len > 0) {
                    try prompt.appendSlice(allocator, if (has_tc) "<|start|>assistant to=commentary<|message|>" else "<|start|>assistant to=user<|message|>");
                    try prompt.appendSlice(allocator, tmp.items);
                    try prompt.appendSlice(allocator, if (has_tc) "<|eom|>" else "<|eot|>");
                    emitted = true;
                }
            }
            if (tool_calls) |tc| {
                if (has_tc) {
                    try tool_calls_mod.appendToolCallHistory(allocator, prompt, .muse_glimmer, tc);
                    emitted = true;
                }
            }
            if (!emitted) {
                try prompt.appendSlice(allocator, "<|start|>assistant to=user<|message|><|eot|>");
            }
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
    if (std.mem.eql(u8, role, "tool") and (opts.template == .chatml or opts.template == .qwen4 or opts.template == .lfm3)) {
        try tool_calls_mod.appendToolResultOpen(allocator, prompt, opts.template, tool_name);
        if (content_val) |cv| try appendContentValue(allocator, cv, prompt, images, opts);
        try tool_calls_mod.appendToolResultClose(allocator, prompt, opts.template);
        return;
    }
    if (opts.template == .hy41) {
        if (std.mem.eql(u8, role, "system") or std.mem.eql(u8, role, "developer")) {
            try prompt.appendSlice(allocator, tool_calls_mod.hy_start ++ "system" ++ tool_calls_mod.hy_middle);
            if (content_val) |cv| try appendContentValue(allocator, cv, prompt, images, opts);
            try prompt.appendSlice(allocator, tool_calls_mod.hy_end);
        } else if (std.mem.eql(u8, role, "assistant")) {
            try prompt.appendSlice(allocator, tool_calls_mod.hy_start ++ "assistant" ++ tool_calls_mod.hy_middle);
            if (reasoning_text) |rt| {
                try appendReasoningHistory(allocator, prompt, .hy41, rt);
            } else {
                try prompt.appendSlice(allocator, tool_calls_mod.hy_think_open ++ tool_calls_mod.hy_think_close);
            }
            if (content_val) |cv| try appendContentValue(allocator, cv, prompt, images, opts);
            if (tool_calls) |tc| try tool_calls_mod.appendToolCallHistory(allocator, prompt, .hy41, tc);
            try prompt.appendSlice(allocator, tool_calls_mod.hy_end);
        } else if (std.mem.eql(u8, role, "tool")) {
            try tool_calls_mod.appendToolResultOpen(allocator, prompt, .hy41, tool_name);
            if (content_val) |cv| try appendContentValue(allocator, cv, prompt, images, opts);
            try tool_calls_mod.appendToolResultClose(allocator, prompt, .hy41);
        } else {
            try prompt.appendSlice(allocator, tool_calls_mod.hy_start ++ "user" ++ tool_calls_mod.hy_middle);
            if (content_val) |cv| try appendContentValue(allocator, cv, prompt, images, opts);
            try prompt.appendSlice(allocator, tool_calls_mod.hy_end);
        }
        return;
    }
    const start_tag = switch (opts.template) {
        .inkling2 => "<|start|>",
        .chatml, .qwen4, .lfm3 => "<|im_start|>",
        .mistral5, .muse_glimmer, .deepseek41, .hy41 => unreachable,
    };
    const end_tag = switch (opts.template) {
        .inkling2 => "<|end|>\n",
        .chatml, .qwen4, .lfm3 => "<|im_end|>\n",
        .mistral5, .muse_glimmer, .deepseek41, .hy41 => unreachable,
    };
    try prompt.appendSlice(allocator, start_tag);
    try prompt.appendSlice(allocator, if (opts.template == .qwen4 and std.mem.eql(u8, role, "developer")) "system" else role);
    try prompt.append(allocator, '\n');
    if (std.mem.eql(u8, role, "assistant")) {
        if (opts.template == .qwen4) {
            try prompt.appendSlice(allocator, "<think>");
            if (reasoning_text) |rt| try prompt.appendSlice(allocator, std.mem.trim(u8, rt, " \t\r\n"));
            try prompt.appendSlice(allocator, "</think>");
        } else if (reasoning_text) |rt| try appendReasoningHistory(allocator, prompt, opts.template, rt);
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

fn qwen4EffortStr(enable_thinking: ?bool, effort: ?ReasoningEffort) []const u8 {
    if (enable_thinking) |et| {
        if (!et) return "off";
        if (effort) |ef| return switch (ef) {
            .low => "low",
            .xhigh, .max => "xhigh",
            else => "high",
        };
        return "high";
    }
    if (effort) |ef| return switch (ef) {
        .none, .minimal => "off",
        .low => "low",
        .xhigh, .max => "xhigh",
        .medium, .high => "high",
    };
    return "high";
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
        .qwen4 => {
            if (enable_thinking != null and !enable_thinking.?) {
                try prompt.appendSlice(allocator, "<|im_start|>assistant\n<think></think>");
            } else {
                try prompt.appendSlice(allocator, "<|im_start|>assistant\n<think>");
            }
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
        .muse_glimmer => try prompt.appendSlice(
            allocator,
            if (!structured_tools and enable_thinking != null and !enable_thinking.?)
                "<|start|>assistant to=user<|message|>"
            else
                "<|start|>assistant",
        ),
        .deepseek41 => {
            if (enable_thinking) |et| {
                try prompt.appendSlice(allocator, if (et) "<｜Assistant｜><think>" else "<｜Assistant｜></think>");
            } else {
                try prompt.appendSlice(allocator, "<｜Assistant｜><think>");
            }
        },
        .hy41 => {
            if (enable_thinking) |et| {
                try prompt.appendSlice(allocator, if (et) tool_calls_mod.hy_start ++ "assistant" ++ tool_calls_mod.hy_middle ++ tool_calls_mod.hy_think_open else tool_calls_mod.hy_start ++ "assistant" ++ tool_calls_mod.hy_middle ++ tool_calls_mod.hy_think_open ++ tool_calls_mod.hy_think_close);
            } else {
                try prompt.appendSlice(allocator, tool_calls_mod.hy_start ++ "assistant" ++ tool_calls_mod.hy_middle ++ tool_calls_mod.hy_think_open);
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

fn museGlimmerReasoningStrength(enable_thinking: ?bool, effort: ?ReasoningEffort) []const u8 {
    if (enable_thinking) |et| {
        if (!et) return "8";
    }
    if (effort) |eff| {
        return switch (eff) {
            .none, .minimal, .low => "8",
            .medium => "32",
            .high => "256",
            .xhigh, .max => "512",
        };
    }
    return "512";
}

fn containsIgnoreCase(haystack: []const u8, needle: []const u8) bool {
    if (needle.len == 0 or haystack.len < needle.len) return false;
    var i: usize = 0;
    while (i + needle.len <= haystack.len) : (i += 1) {
        if (std.ascii.eqlIgnoreCase(haystack[i .. i + needle.len], needle)) return true;
    }
    return false;
}

fn appendMuseGlimmerSystemTurn(
    allocator: std.mem.Allocator,
    prompt: *std.ArrayList(u8),
    instructions: ?[]const u8,
    tools: ?std.json.Value,
    tool_choice_hint: ?[]const u8,
    enable_thinking: ?bool,
    effort: ?ReasoningEffort,
) !void {
    try prompt.appendSlice(allocator, "<|start|>system<|message|>You are an open source large language model trained by Meta Superintelligence Labs\n\nKnowledge cutoff: 2026-02-28.");
    var has_strength = false;
    if (instructions) |inst| {
        if (inst.len > 0) {
            try prompt.appendSlice(allocator, "\n\n");
            try prompt.appendSlice(allocator, inst);
            has_strength = containsIgnoreCase(inst, "reasoning strength:");
        }
    }
    if (tools) |tv| {
        try prompt.appendSlice(allocator, "\n\n");
        try tool_calls_mod.appendToolsDeclaration(allocator, prompt, .muse_glimmer, tv, tool_choice_hint);
    }
    if (!has_strength) {
        try prompt.appendSlice(allocator, "\n\nReasoning strength: ");
        try prompt.appendSlice(allocator, museGlimmerReasoningStrength(enable_thinking, effort));
        try prompt.appendSlice(allocator, ".");
    }
    try prompt.appendSlice(allocator, "\n\n");
    try tool_calls_mod.appendMuseValidRecipients(allocator, prompt, tools);
    try prompt.appendSlice(allocator, "<|eot|>");
}

pub const ParseOpts = struct {
    template: ChatTemplate = .inkling2,
    ds41_no_think_history: bool = false,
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
    var prompt_token_ids: ?[]u32 = null;
    errdefer if (prompt_token_ids) |ids| allocator.free(ids);
    var add_special_tokens: ?bool = null;
    var images = std.ArrayList(mm.DecodedImage).empty;
    errdefer {
        for (images.items) |*im| im.deinit();
        images.deinit(allocator);
    }

    var sampling = SamplingParams{ .max_tokens = DEFAULT_API_MAX_TOKENS, .seed = 0x1234_5678_9ABC_DEF0 };
    var include_usage = false;
    var allow_native_tools = false;
    var emit_anthropic_thinking = false;
    var parallel_tool_calls = true;
    var logprobs_req = false;
    var top_logprobs_req: u16 = 0;
    var prompt_logprobs_req: ?u16 = null;
    var echo_req = false;
    var prompt_cache_key: ?[]u8 = null;
    errdefer if (prompt_cache_key) |k| allocator.free(k);
    var cache_control: ?CacheControl = null;
    errdefer if (cache_control) |*cc| cc.deinit(allocator);
    var reasoning_effort_opt: ?ReasoningEffort = null;
    var stop_sequences: [][]u8 = &.{};
    errdefer {
        for (stop_sequences) |s| allocator.free(s);
        if (stop_sequences.len > 0) allocator.free(stop_sequences);
    }
    var enable_thinking_opt: ?bool = null;
    var replay_no_think = false;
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

    const preset = util.env.fitq2_preset;
    if (root.get("hix2_d7_ordered_pairs")) |raw| {
        if (raw != .bool) return error.InvalidJsonBody;
        sampling.hix2_d7_ordered_pairs = raw.bool;
    }
    if (root.get("hix2_d7_min_confidence")) |raw| {
        const pct = jsonInt(raw) orelse return error.InvalidJsonBody;
        if (pct < 0 or pct > 100) return error.InvalidJsonBody;
        sampling.hix2_d7_min_confidence = @intCast(pct);
    }
    if (preset.active != .off) {
        var mode = preset.active;
        if (root.get("hix2_tp4_case")) |v| {
            if (v != .string) return error.InvalidJsonBody;
            mode = std.meta.stringToEnum(preset.Mode, v.string) orelse return error.InvalidJsonBody;
        }
        preset.requestDefaults(mode, &sampling);
    }

    if (preset.active != .off) {
        if (root.get("hix2_draft_depth")) |depth| {
            if (jsonInt(depth)) |value| {
                if (value >= 0 and value <= 5) sampling.hix2_draft_depth = @intCast(value);
            }
        }
        if (root.get("hix2_fitq2_mask_copy")) |value| {
            if (value == .bool) sampling.hix2_fitq2_mask_copy = value.bool;
        }
        if (root.get("hix2_fitq2_pair_issue")) |value| {
            if (value == .bool) sampling.hix2_fitq2_pair_issue = value.bool;
        }
        if (root.get("hix2_fitq2_taper")) |value| {
            if (value == .bool) sampling.hix2_fitq2_taper = value.bool;
        }
        if (root.get("hix2_fitq2_shared_tail")) |value| {
            if (value == .bool) sampling.hix2_fitq2_shared_tail = value.bool;
        }
        if (root.get("hix2_fitq2_tail_cone")) |value| {
            if (value == .bool) sampling.hix2_fitq2_tail_cone = value.bool;
        }
        if (root.get("hix2_fitq2_copy_blocks")) |blocks| {
            if (jsonInt(blocks)) |v| {
                if (v == 1 or v == 2 or v == 4 or v == 8) sampling.hix2_fitq2_copy_blocks = @intCast(v);
            }
        }
        if (root.get("hix2_fitq2_stage_min_uses")) |minimum| {
            if (jsonInt(minimum)) |value| {
                if (value >= 0 and value <= 9) sampling.hix2_fitq2_stage_min_uses = @intCast(value);
            }
        }
        if (root.get("hix2_fitq2_align_tail")) |value| {
            if (value == .bool) sampling.hix2_fitq2_align_tail = value.bool;
        }
        if (root.get("hix2_fitq2_round_hint")) |value| {
            if (value == .bool) sampling.hix2_fitq2_round_hint = value.bool;
        }
        if (root.get("hix2_fitq2_sixth")) |value| {
            if (value == .bool) sampling.hix2_fitq2_sixth = value.bool;
        }
        if (root.get("hix2_fitq2_draft_stats")) |value| {
            if (value == .bool) sampling.hix2_fitq2_draft_stats = value.bool;
        }
        if (root.get("hix2_fitq2_gate_first")) |value| {
            if (value == .bool) sampling.hix2_fitq2_gate_first = value.bool;
        }
        if (root.get("hix2_fitq2_resident_first")) |value| {
            if (value == .bool) sampling.hix2_fitq2_resident_first = value.bool;
        }
        if (root.get("hix2_fitq2_frequency")) |value| {
            if (value == .bool) sampling.hix2_fitq2_frequency = value.bool;
        }
        if (root.get("hix2_fitq2_pipelined_copy")) |value| {
            if (value == .bool) sampling.hix2_fitq2_pipelined_copy = value.bool;
        }
        if (root.get("hix2_fitq2_adaptive_loan")) |value| {
            if (value == .bool) sampling.hix2_fitq2_adaptive_loan = value.bool;
        }
        if (root.get("hix2_fitq2_byte_cache")) |value| {
            if (value == .bool) sampling.hix2_fitq2_byte_cache = value.bool;
        }
        if (root.get("hix2_fitq2_plain8")) |value| {
            if (value == .bool) sampling.hix2_fitq2_plain8 = value.bool;
        }
        if (root.get("hix2_fitq2_reuse8")) |value| {
            if (value == .bool) sampling.hix2_fitq2_reuse8 = value.bool;
        }
        if (root.get("hix2_fitq2_row_select")) |value| {
            if (value == .bool) sampling.hix2_fitq2_row_select = value.bool;
        }
        if (root.get("hix2_fitq2_score_prefix")) |value| {
            if (value == .bool) sampling.hix2_fitq2_score_prefix = value.bool;
        }
        if (root.get("hix2_fitq2_joint_profile")) |value| {
            if (value == .bool) sampling.hix2_fitq2_joint_profile = value.bool;
        }
        if (root.get("hix2_fitq2_tile_verify")) |value| {
            if (value == .bool) sampling.hix2_fitq2_tile_verify = value.bool;
        }
        if (root.get("hix2_fitq2_joint16")) |value| {
            if (value == .bool) sampling.hix2_fitq2_joint16 = value.bool;
        }
        if (root.get("hix2_fitq2_joint24")) |value| {
            if (value == .bool) sampling.hix2_fitq2_joint24 = value.bool;
        }
        if (root.get("hix2_fitq2_score_floor")) |raw| {
            if (jsonInt(raw)) |v| {
                if (v >= 1 and v <= 100) sampling.hix2_fitq2_score_floor = @intCast(v);
            }
        }
        if (root.get("hix2_fitq2_vary_depth")) |value| {
            if (value == .bool) sampling.hix2_fitq2_vary_depth = value.bool;
        }
        if (root.get("hix2_fitq2_wide_prefill")) |value| {
            if (value == .bool) sampling.hix2_fitq2_wide_prefill = value.bool;
        }

        if (root.get("hix2_fitq2_check_joint_mla")) |value| {
            if (value == .bool) sampling.hix2_fitq2_check_joint_mla = value.bool;
        }
        if (root.get("hix2_fitq2_joint_mla")) |value| {
            if (value == .bool) sampling.hix2_fitq2_joint_mla = value.bool;
        }
        if (root.get("hix2_fitq2_drain")) |value| {
            if (value == .bool) sampling.hix2_fitq2_drain = value.bool;
        }
        if (root.get("hix2_fitq2_narrow_index")) |value| {
            if (value == .bool) sampling.hix2_fitq2_narrow_index = value.bool;
        }
        if (root.get("hix2_fitq2_gate_norm")) |value| {
            if (value == .bool) sampling.hix2_fitq2_gate_norm = value.bool;
        }
        if (root.get("hix2_fitq2_limit_gate")) |value| {
            if (value == .bool) sampling.hix2_fitq2_limit_gate = value.bool;
        }
        if (root.get("hix2_fitq2_mixed_budget")) |value| {
            if (value == .bool) sampling.hix2_fitq2_mixed_budget = value.bool;
        }
        if (root.get("hix2_fitq2_prefix_kv_only")) |value| {
            if (value == .bool) sampling.hix2_fitq2_prefix_kv_only = value.bool;
        }
        if (root.get("hix2_fitq2_pf_overlap")) |value| {
            if (value == .bool) sampling.hix2_fitq2_pf_overlap = value.bool;
        }
        if (root.get("hix2_fitq2_pf_fences")) |value| {
            if (value == .bool) sampling.hix2_fitq2_pf_fences = value.bool;
        }
        if (root.get("hix2_fitq2_pf_early")) |value| {
            if (value == .bool) sampling.hix2_fitq2_pf_early = value.bool;
        }
        if (root.get("hix2_fitq2_engram_cache")) |value| {
            if (value == .bool) sampling.hix2_fitq2_engram_cache = value.bool;
        }
        if (root.get("hix2_fitq2_engram_parallel")) |value| {
            if (value == .bool) sampling.hix2_fitq2_engram_parallel = value.bool;
        }
        if (root.get("hix2_fitq2_engram_wide")) |value| {
            if (value == .bool) sampling.hix2_fitq2_engram_wide = value.bool;
        }
        if (root.get("hix2_fitq2_engram_dual")) |value| {
            if (value == .bool) sampling.hix2_fitq2_engram_dual = value.bool;
        }
        if (root.get("hix2_fitq2_preserve_hot")) |value| {
            if (value == .bool) sampling.hix2_fitq2_preserve_hot = value.bool;
        }
        if (root.get("hix2_fitq2_pair_prefix")) |value| {
            if (value == .bool) sampling.hix2_fitq2_pair_prefix = value.bool;
        }
        if (root.get("hix2_fitq2_pair_overlap")) |value| {
            if (value == .bool) sampling.hix2_fitq2_pair_overlap = value.bool;
        }
        if (root.get("hix2_fitq2_pair_trace")) |value| {
            if (value == .bool) sampling.hix2_fitq2_pair_trace = value.bool;
        }
        if (root.get("hix2_fitq2_yield_tail")) |value| {
            if (value == .bool) sampling.hix2_fitq2_yield_tail = value.bool;
        }
        if (root.get("hix2_fitq2_mixed_start")) |value| {
            if (jsonInt(value)) |n| {
                if (n >= 1024 and n <= 2048 and @mod(n, 128) == 0) sampling.hix2_fitq2_mixed_start = @intCast(n);
            }
        }
        if (root.get("hix2_fitq2_mixed_floor")) |value| {
            if (value == .bool) sampling.hix2_fitq2_mixed_floor = value.bool;
        }
        if (root.get("hix2_fitq2_align_group")) |value| {
            if (value == .bool) sampling.hix2_fitq2_align_group = value.bool;
        }
        if (root.get("hix2_fitq2_rope_batch")) |value| {
            if (value == .bool) sampling.hix2_fitq2_rope_batch = value.bool;
        }
        if (root.get("hix2_fitq2_draft_batch")) |value| {
            if (value == .bool) sampling.hix2_fitq2_draft_batch = value.bool;
        }
        if (root.get("hix2_fitq2_draft_three")) |value| {
            if (value == .bool) sampling.hix2_fitq2_draft_three = value.bool;
        }
        if (root.get("hix2_fitq2_check_draft_batch")) |value| {
            if (value == .bool) sampling.hix2_fitq2_check_draft_batch = value.bool;
        }
        if (root.get("hix2_fitq2_group_index")) |value| {
            if (value == .bool) sampling.hix2_fitq2_group_index = value.bool;
        }
        if (root.get("hix2_fitq2_grid24")) |value| {
            if (value == .bool) sampling.hix2_fitq2_grid24 = value.bool;
        }
        if (root.get("hix2_fitq2_head24")) |value| {
            if (value == .bool) sampling.hix2_fitq2_head24 = value.bool;
        }
        if (root.get("hix2_fitq2_seed_tail")) |value| {
            if (value == .bool) sampling.hix2_fitq2_seed_tail = value.bool;
        }
        if (root.get("hix2_fitq2_check_index")) |value| {
            if (value == .bool) sampling.hix2_fitq2_check_index = value.bool;
        }
        if (root.get("hix2_fitq2_joint_shardq")) |value| {
            if (value == .bool) sampling.hix2_fitq2_joint_shardq = value.bool;
        }
        if (root.get("hix2_fitq2_joint")) |value| {
            if (value == .bool) sampling.hix2_fitq2_joint = value.bool;
        }
        if (root.get("hix2_fitq2_expert48")) |value| {
            if (value == .bool) sampling.hix2_fitq2_expert48 = value.bool;
        }
        if (root.get("hix2_fitq2_compact_groups")) |value| {
            if (value == .bool) sampling.hix2_fitq2_compact_groups = value.bool;
        }
        if (root.get("hix2_fitq2_host_reduce")) |value| {
            if (value == .bool) sampling.hix2_fitq2_host_reduce = value.bool;
        }
        if (root.get("hix2_fitq2_defer_engram")) |value| {
            if (value == .bool) sampling.hix2_fitq2_defer_engram = value.bool;
        }
        if (root.get("hix2_fitq2_profile_copy")) |value| {
            if (value == .bool) sampling.hix2_fitq2_profile_copy = value.bool;
        }
    }
    if (root.get("model")) |mv| {
        if (mv == .string) {
            allocator.free(model_name);
            model_name = try allocator.dupe(u8, mv.string);
        }
    }
    if (root.get("max_output_tokens")) |mt0| {
        if (mt0 != .null) {
            const parsed_i = jsonInt(mt0) orelse return error.InvalidJsonBody;
            if (parsed_i <= 0) return error.InvalidJsonBody;
            sampling.max_tokens = @intCast(@min(parsed_i, std.math.maxInt(u32)));
        }
    } else {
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
    if (root.get("parallel_tool_calls")) |ptcv| {
        if (ptcv != .null) {
            if (ptcv != .bool) return error.InvalidJsonBody;
            parallel_tool_calls = ptcv.bool;
        }
    }
    if (root.get("prompt_cache_key")) |pckv| {
        if (pckv != .null) {
            if (pckv != .string) return error.InvalidJsonBody;
            prompt_cache_key = try allocator.dupe(u8, pckv.string);
        }
    }
    if (root.get("cache_control")) |ccv| {
        if (ccv != .null) {
            cache_control = try parseCacheControlObject(allocator, ccv);
        }
    }
    stop_sequences = try parseStopSequences(allocator, root, route == .anthropic_messages);
    if (route == .chat_completions or route == .responses or route == .anthropic_messages) {
        if (root.get("enable_thinking")) |enable_value| {
            if (enable_value != .bool) return error.InvalidJsonBody;
            enable_thinking_opt = enable_value.bool;
            if (template == .mistral5 and !enable_value.bool) {
                mistral_reasoning_effort = "low";
                mistral_thinking_disabled = true;
            }
        }
        if (root.get("chat_template_kwargs")) |ctk_val| {
            if (ctk_val != .null) {
                if (ctk_val != .object) return error.InvalidJsonBody;
                if (template == .deepseek41 and route == .chat_completions) {
                    if (ctk_val.object.get("preserve_no_think_history")) |flag| {
                        if (flag != .bool) return error.InvalidJsonBody;
                        replay_no_think = flag.bool;
                    }
                }
                if (ctk_val.object.get("enable_thinking")) |et_val| {
                    if (et_val != .null) {
                        if (et_val != .bool) return error.InvalidJsonBody;
                        // Top-level `enable_thinking` takes precedence when both are present.
                        if (enable_thinking_opt == null) {
                            enable_thinking_opt = et_val.bool;
                            if (template == .mistral5 and !et_val.bool) {
                                mistral_reasoning_effort = "low";
                                mistral_thinking_disabled = true;
                            }
                        }
                    }
                }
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
        const effort_source: ?std.json.Value = blk_eff: {
            if (root.get("reasoning_effort")) |ev| {
                if (ev != .null) break :blk_eff ev;
            }
            if (route == .responses) {
                if (root.get("reasoning")) |rv| {
                    if (rv == .object) {
                        if (rv.object.get("effort")) |ev| {
                            if (ev != .null) break :blk_eff ev;
                        }
                    }
                }
            }
            break :blk_eff null;
        };
        if (effort_source) |effort_value| {
            if (effort_value != .string) return error.InvalidJsonBody;
            const parsed_effort = ReasoningEffort.parse(effort_value.string) orelse return error.InvalidJsonBody;
            reasoning_effort_opt = parsed_effort;
            switch (template) {
                .mistral5 => switch (parsed_effort) {
                    .low, .minimal => mistral_reasoning_effort = "low",
                    .high, .medium => mistral_reasoning_effort = "high",
                    .max, .xhigh => mistral_reasoning_effort = "max",
                    .none => {
                        mistral_reasoning_effort = "low";
                        mistral_thinking_disabled = true;
                    },
                },
                .chatml, .qwen4, .lfm3, .deepseek41, .hy41 => {
                    if (enable_thinking_opt == null) {
                        enable_thinking_opt = (parsed_effort != .none and parsed_effort != .minimal);
                    }
                },
                else => {},
            }
        }
    }

    var active_tools: ?std.json.Value = null;
    var tool_choice_hint_buf: [256]u8 = undefined;
    var tool_choice_hint: ?[]const u8 = null;
    var tool_choice_constraint: ToolChoiceConstraint = .{};
    errdefer tool_choice_constraint.deinit(allocator);
    if (route == .chat_completions or route == .responses or route == .anthropic_messages) {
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
                        tool_choice_constraint = .{ .mode = .required };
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
                        tool_choice_constraint = .{ .mode = .required };
                    } else if (std.mem.eql(u8, ct, "tool")) {
                        const nv = co.get("name") orelse return error.InvalidJsonBody;
                        if (nv != .string or nv.string.len == 0) return error.InvalidJsonBody;
                        tool_choice_hint = std.fmt.bufPrint(&tool_choice_hint_buf, "You must call the tool \"{s}\".", .{nv.string}) catch null;
                        tool_choice_constraint = .{ .mode = .named, .tool_name = try allocator.dupe(u8, nv.string) };
                    } else if (std.mem.eql(u8, ct, "function")) {
                        // Accept both Chat Completions nested `{"type":"function","function":{"name":...}}`
                        // and Responses API flat `{"type":"function","name":...}`.
                        const nv = if (co.get("function")) |fv| blk_fn: {
                            if (fv != .object) return error.InvalidJsonBody;
                            break :blk_fn fv.object.get("name") orelse return error.InvalidJsonBody;
                        } else (co.get("name") orelse return error.InvalidJsonBody);
                        if (nv != .string or nv.string.len == 0) return error.InvalidJsonBody;
                        tool_choice_hint = std.fmt.bufPrint(&tool_choice_hint_buf, "You must call the tool \"{s}\".", .{nv.string}) catch null;
                        tool_choice_constraint = .{ .mode = .named, .tool_name = try allocator.dupe(u8, nv.string) };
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
    if (route == .responses and response_format.kind == .none) {
        if (root.get("text")) |tv| {
            if (tv != .null) {
                if (tv != .object) return error.InvalidJsonBody;
                if (tv.object.get("format")) |fv| {
                    if (fv != .null) {
                        if (fv != .object) return error.InvalidJsonBody;
                        const ft = fv.object.get("type") orelse return error.InvalidJsonBody;
                        if (ft != .string) return error.InvalidJsonBody;
                        if (std.mem.eql(u8, ft.string, "text")) {
                            // Unconstrained text format (explicit no-op).
                        } else if (std.mem.eql(u8, ft.string, "json_object")) {
                            response_format = .{ .kind = .json_object };
                        } else if (std.mem.eql(u8, ft.string, "json_schema")) {
                            const schema_val = fv.object.get("schema") orelse return error.InvalidJsonBody;
                            if (schema_val != .object) return error.InvalidJsonBody;
                            const schema_json = try std.json.Stringify.valueAlloc(allocator, schema_val, .{});
                            errdefer allocator.free(schema_json);
                            var compiled = try grammar_mask.CompiledSchema.compileFromJson(allocator, schema_json);
                            compiled.deinit(allocator);
                            response_format = .{ .kind = .json_schema, .schema_json = schema_json };
                        } else {
                            return error.InvalidJsonBody;
                        }
                    }
                }
            }
        }
    }
    errdefer response_format.deinit(allocator);

    if (route == .chat_completions) {
        if (root.get("logprobs")) |lpv| {
            if (lpv != .null) {
                if (lpv != .bool) return error.InvalidJsonBody;
                logprobs_req = lpv.bool;
            }
        }
        if (root.get("top_logprobs")) |tlpv| {
            if (tlpv != .null) {
                const i = jsonInt(tlpv) orelse return error.InvalidJsonBody;
                if (i < 0 or i > 20) return error.InvalidJsonBody;
                top_logprobs_req = @intCast(i);
            }
        }
        if (top_logprobs_req > 0 and !logprobs_req) return error.InvalidJsonBody;
        sampling.logprobs = logprobs_req;
        sampling.top_logprobs = top_logprobs_req;
    } else if (route == .completions) {
        if (root.get("logprobs")) |lpv| {
            if (lpv != .null) {
                const i = jsonInt(lpv) orelse return error.InvalidJsonBody;
                if (i < 0 or i > 20) return error.InvalidJsonBody;
                logprobs_req = true;
                top_logprobs_req = @intCast(i);
            }
        }
        if (root.get("top_logprobs")) |tlpv| {
            if (tlpv != .null) {
                const i = jsonInt(tlpv) orelse return error.InvalidJsonBody;
                if (i < 0 or i > 20) return error.InvalidJsonBody;
                top_logprobs_req = @intCast(i);
            }
        }
        if (root.get("prompt_logprobs")) |plv| {
            switch (plv) {
                .null => {},
                .bool => |b| if (b) {
                    prompt_logprobs_req = 0;
                },
                else => {
                    const i = jsonInt(plv) orelse return error.InvalidJsonBody;
                    if (i < 0 or i > 256) return error.InvalidJsonBody;
                    prompt_logprobs_req = @intCast(i);
                },
            }
        }
        if (root.get("echo")) |ev| {
            if (ev != .null) {
                if (ev != .bool) return error.InvalidJsonBody;
                echo_req = ev.bool;
            }
        }
        if (root.get("add_special_tokens")) |astv| {
            if (astv != .null) {
                if (astv != .bool) return error.InvalidJsonBody;
                add_special_tokens = astv.bool;
            }
        }
        if (prompt_logprobs_req != null and sampling.stream) {
            return error.InvalidJsonBody;
        }
        if (echo_req and logprobs_req and sampling.stream) {
            return error.InvalidJsonBody;
        }
        sampling.logprobs = logprobs_req;
        sampling.top_logprobs = top_logprobs_req;
    }

    switch (route) {
        .completions => {
            if (root.get("prompt")) |pv| {
                if (pv == .string) {
                    try prompt.appendSlice(allocator, pv.string);
                } else if (pv == .array and pv.array.items.len > 0) {
                    if (pv.array.items[0] == .string) {
                        try prompt.appendSlice(allocator, pv.array.items[0].string);
                    } else if (jsonInt(pv.array.items[0]) != null) {
                        const ids = try allocator.alloc(u32, pv.array.items.len);
                        errdefer allocator.free(ids);
                        for (pv.array.items, 0..) |item, i| {
                            const iv = jsonInt(item) orelse return error.InvalidJsonBody;
                            if (iv < 0 or iv > std.math.maxInt(u32)) return error.InvalidJsonBody;
                            ids[i] = @intCast(iv);
                        }
                        prompt_token_ids = ids;
                    } else {
                        return error.InvalidJsonBody;
                    }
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
            if (template == .qwen4) {
                try prompt.appendSlice(allocator, "<|im_start|>system\nReasoning effort is set to ");
                try prompt.appendSlice(allocator, qwen4EffortStr(enable_thinking_opt, reasoning_effort_opt));
                try prompt.append(allocator, '.');
                if (active_tools) |tv| {
                    try prompt.appendSlice(allocator, "\n\n");
                    try tool_calls_mod.appendToolsDeclaration(allocator, &prompt, .qwen4, tv, tool_choice_hint);
                    tools_emitted = true;
                }
                try prompt.appendSlice(allocator, "<|im_end|>\n");
            } else if (template == .muse_glimmer and !has_system_msg) {
                try appendMuseGlimmerSystemTurn(allocator, &prompt, null, active_tools, tool_choice_hint, enable_thinking_opt, reasoning_effort_opt);
                if (active_tools != null) tools_emitted = true;
            } else if (active_tools) |tv| {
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
                        .hy41 => {
                            const eff_str = if (enable_thinking_opt != null and !enable_thinking_opt.?) "no_think" else "high";
                            try prompt.appendSlice(allocator, tool_calls_mod.hy_start ++ "system" ++ tool_calls_mod.hy_middle);
                            try tool_calls_mod.appendToolsDeclaration(allocator, &prompt, .hy41, tv, tool_choice_hint);
                            try prompt.appendSlice(allocator, tool_calls_mod.hy_reasoning_mode ++ "reasoning_effort:");
                            try prompt.appendSlice(allocator, eff_str);
                            try prompt.appendSlice(allocator, tool_calls_mod.hy_end);
                        },
                        else => unreachable,
                    }
                    tools_emitted = true;
                }
            } else if (template == .hy41 and !has_system_msg) {
                const eff_str = if (enable_thinking_opt != null and !enable_thinking_opt.?) "no_think" else "high";
                try prompt.appendSlice(allocator, tool_calls_mod.hy_start ++ "system" ++ tool_calls_mod.hy_middle ++ tool_calls_mod.hy_reasoning_mode ++ "reasoning_effort:");
                try prompt.appendSlice(allocator, eff_str);
                try prompt.appendSlice(allocator, tool_calls_mod.hy_end);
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
                        if (first and !tools_emitted and template == .muse_glimmer and (std.mem.eql(u8, role, "system") or std.mem.eql(u8, role, "developer"))) {
                            var sys_buf = std.ArrayList(u8).empty;
                            defer sys_buf.deinit(allocator);
                            if (m_obj.get("content")) |cv| try appendContentValue(allocator, cv, &sys_buf, &images, opts);
                            try appendMuseGlimmerSystemTurn(allocator, &prompt, if (sys_buf.items.len > 0) sys_buf.items else null, active_tools, tool_choice_hint, enable_thinking_opt, reasoning_effort_opt);
                            if (active_tools != null) tools_emitted = true;
                            first = false;
                            continue;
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
                            } else if (template == .hy41) {
                                const eff_str = if (enable_thinking_opt != null and !enable_thinking_opt.?) "no_think" else "high";
                                try prompt.appendSlice(allocator, tool_calls_mod.hy_start ++ "system" ++ tool_calls_mod.hy_middle);
                                try tool_calls_mod.appendToolsDeclaration(allocator, &prompt, .hy41, tv, tool_choice_hint);
                                if (m_obj.get("content")) |cv| {
                                    try prompt.appendSlice(allocator, "\n\n");
                                    try appendContentValue(allocator, cv, &prompt, &images, opts);
                                }
                                try prompt.appendSlice(allocator, tool_calls_mod.hy_reasoning_mode ++ "reasoning_effort:");
                                try prompt.appendSlice(allocator, eff_str);
                                try prompt.appendSlice(allocator, tool_calls_mod.hy_end);
                                tools_emitted = true;
                                first = false;
                                continue;
                            } else if (template == .muse_glimmer) {
                                unreachable;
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
                        const rt = try extractReasoningText(m_obj.get("reasoning_content"), m_obj.get("reasoning"));
                        const explicit_name = if (m_obj.get("name")) |nv| (if (nv == .string) nv.string else null) else null;
                        const call_id = if (m_obj.get("tool_call_id")) |iv| (if (iv == .string) iv.string else null) else null;
                        const tname = if (std.mem.eql(u8, role, "tool")) resolveToolName(msgs_slice, explicit_name, call_id) else "";
                        var turn_opts = opts;
                        turn_opts.ds41_no_think_history = replay_no_think and enable_thinking_opt == false;
                        try appendChatTurnWithTools(allocator, &prompt, role, m_obj.get("content"), &images, turn_opts, m_obj.get("tool_calls"), rt, tname, structured_tools);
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
        .responses => {
            // Translate OpenAI Responses API request into normalized chat turns and reuse chat rendering.
            const pa = parse_arena.allocator();
            var norm_msgs = std.json.Array.init(pa);
            if (root.get("instructions")) |iv| {
                if (iv == .string and iv.string.len > 0) {
                    var sys_obj: std.json.ObjectMap = .empty;
                    try sys_obj.put(pa, "role", .{ .string = "system" });
                    try sys_obj.put(pa, "content", .{ .string = iv.string });
                    try norm_msgs.append(.{ .object = sys_obj });
                } else if (iv != .null and iv != .string) {
                    return error.InvalidJsonBody;
                }
            }
            if (root.get("input")) |inp| {
                switch (inp) {
                    .string => |s| {
                        var u_obj: std.json.ObjectMap = .empty;
                        try u_obj.put(pa, "role", .{ .string = "user" });
                        try u_obj.put(pa, "content", .{ .string = s });
                        try norm_msgs.append(.{ .object = u_obj });
                    },
                    .array => |arr| {
                        for (arr.items) |item| {
                            if (item == .string) {
                                var u_obj: std.json.ObjectMap = .empty;
                                try u_obj.put(pa, "role", .{ .string = "user" });
                                try u_obj.put(pa, "content", item);
                                try norm_msgs.append(.{ .object = u_obj });
                                continue;
                            }
                            if (item != .object) continue;
                            const itype = if (item.object.get("type")) |tv| (if (tv == .string) tv.string else "") else "";
                            if (std.mem.eql(u8, itype, "function_call")) {
                                var a_obj: std.json.ObjectMap = .empty;
                                try a_obj.put(pa, "role", .{ .string = "assistant" });
                                try a_obj.put(pa, "content", .{ .string = "" });
                                var tc_arr = std.json.Array.init(pa);
                                var tc_obj: std.json.ObjectMap = .empty;
                                const cid = item.object.get("call_id") orelse item.object.get("id") orelse std.json.Value{ .string = "" };
                                try tc_obj.put(pa, "id", cid);
                                try tc_obj.put(pa, "type", .{ .string = "function" });
                                var fn_obj: std.json.ObjectMap = .empty;
                                if (item.object.get("name")) |nv| try fn_obj.put(pa, "name", nv);
                                if (item.object.get("arguments")) |av| try fn_obj.put(pa, "arguments", av);
                                try tc_obj.put(pa, "function", .{ .object = fn_obj });
                                try tc_arr.append(.{ .object = tc_obj });
                                try a_obj.put(pa, "tool_calls", .{ .array = tc_arr });
                                try norm_msgs.append(.{ .object = a_obj });
                            } else if (std.mem.eql(u8, itype, "function_call_output")) {
                                var t_obj: std.json.ObjectMap = .empty;
                                try t_obj.put(pa, "role", .{ .string = "tool" });
                                if (item.object.get("call_id")) |cid| try t_obj.put(pa, "tool_call_id", cid);
                                if (item.object.get("output")) |ov| {
                                    try t_obj.put(pa, "content", ov);
                                } else {
                                    try t_obj.put(pa, "content", .{ .string = "" });
                                }
                                try norm_msgs.append(.{ .object = t_obj });
                            } else if (std.mem.eql(u8, itype, "reasoning")) {
                                // Standalone reasoning output items have no role/content; omit rather than
                                // turning them into empty user messages in follow-up requests.
                                continue;
                            } else {
                                try norm_msgs.append(item);
                            }
                        }
                    },
                    .null => {},
                    else => return error.InvalidJsonBody,
                }
            }

            try appendChatPromptPrefix(allocator, &prompt, template);
            const msgs_slice: []const std.json.Value = norm_msgs.items;
            const structured_tools = allow_native_tools or (msgs_slice.len > 0 and hasToolHistory(msgs_slice));
            var tools_emitted = false;
            var mistral_settings_emitted = false;
            const has_system_msg = msgs_slice.len > 0 and msgs_slice[0] == .object and blk: {
                const rv = msgs_slice[0].object.get("role") orelse break :blk false;
                break :blk rv == .string and (std.mem.eql(u8, rv.string, "system") or std.mem.eql(u8, rv.string, "developer"));
            };
            if (template == .qwen4) {
                try prompt.appendSlice(allocator, "<|im_start|>system\nReasoning effort is set to ");
                try prompt.appendSlice(allocator, qwen4EffortStr(enable_thinking_opt, reasoning_effort_opt));
                try prompt.append(allocator, '.');
                if (active_tools) |tv| {
                    try prompt.appendSlice(allocator, "\n\n");
                    try tool_calls_mod.appendToolsDeclaration(allocator, &prompt, .qwen4, tv, tool_choice_hint);
                    tools_emitted = true;
                }
                try prompt.appendSlice(allocator, "<|im_end|>\n");
            } else if (template == .muse_glimmer and !has_system_msg) {
                try appendMuseGlimmerSystemTurn(allocator, &prompt, null, active_tools, tool_choice_hint, enable_thinking_opt, reasoning_effort_opt);
                if (active_tools != null) tools_emitted = true;
            } else if (active_tools) |tv| {
                if (template == .inkling2) {
                    try tool_calls_mod.appendToolsDeclaration(allocator, &prompt, .inkling2, tv, tool_choice_hint);
                    tools_emitted = true;
                } else if (!has_system_msg and template != .mistral5 and template != .muse_glimmer) {
                    switch (template) {
                        .chatml, .lfm3 => {
                            try prompt.appendSlice(allocator, "<|im_start|>system\n");
                            try tool_calls_mod.appendToolsDeclaration(allocator, &prompt, template, tv, tool_choice_hint);
                            try prompt.appendSlice(allocator, "<|im_end|>\n");
                        },
                        .deepseek41 => {
                            try prompt.appendSlice(allocator, "<｜System｜>");
                            try tool_calls_mod.appendToolsDeclaration(allocator, &prompt, .deepseek41, tv, tool_choice_hint);
                        },
                        .hy41 => {
                            const eff_str = if (enable_thinking_opt != null and !enable_thinking_opt.?) "no_think" else "high";
                            try prompt.appendSlice(allocator, tool_calls_mod.hy_start ++ "system" ++ tool_calls_mod.hy_middle);
                            try tool_calls_mod.appendToolsDeclaration(allocator, &prompt, .hy41, tv, tool_choice_hint);
                            try prompt.appendSlice(allocator, tool_calls_mod.hy_reasoning_mode ++ "reasoning_effort:");
                            try prompt.appendSlice(allocator, eff_str);
                            try prompt.appendSlice(allocator, tool_calls_mod.hy_end);
                        },
                        else => unreachable,
                    }
                    tools_emitted = true;
                }
            } else if (template == .hy41 and !has_system_msg) {
                const eff_str = if (enable_thinking_opt != null and !enable_thinking_opt.?) "no_think" else "high";
                try prompt.appendSlice(allocator, tool_calls_mod.hy_start ++ "system" ++ tool_calls_mod.hy_middle ++ tool_calls_mod.hy_reasoning_mode ++ "reasoning_effort:");
                try prompt.appendSlice(allocator, eff_str);
                try prompt.appendSlice(allocator, tool_calls_mod.hy_end);
            }
            var first = true;
            for (msgs_slice) |msg_v| {
                const m_obj = switch (msg_v) {
                    .object => |o| o,
                    else => continue,
                };
                const role = if (m_obj.get("role")) |rv| (if (rv == .string) rv.string else "user") else "user";
                if (first and !tools_emitted and template == .muse_glimmer and (std.mem.eql(u8, role, "system") or std.mem.eql(u8, role, "developer"))) {
                    var sys_buf = std.ArrayList(u8).empty;
                    defer sys_buf.deinit(allocator);
                    if (m_obj.get("content")) |cv| try appendContentValue(allocator, cv, &sys_buf, &images, opts);
                    try appendMuseGlimmerSystemTurn(allocator, &prompt, if (sys_buf.items.len > 0) sys_buf.items else null, active_tools, tool_choice_hint, enable_thinking_opt, reasoning_effort_opt);
                    if (active_tools != null) tools_emitted = true;
                    first = false;
                    continue;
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
                    } else if (template == .hy41) {
                        const eff_str = if (enable_thinking_opt != null and !enable_thinking_opt.?) "no_think" else "high";
                        try prompt.appendSlice(allocator, tool_calls_mod.hy_start ++ "system" ++ tool_calls_mod.hy_middle);
                        try tool_calls_mod.appendToolsDeclaration(allocator, &prompt, .hy41, tv, tool_choice_hint);
                        if (m_obj.get("content")) |cv| {
                            try prompt.appendSlice(allocator, "\n\n");
                            try appendContentValue(allocator, cv, &prompt, &images, opts);
                        }
                        try prompt.appendSlice(allocator, tool_calls_mod.hy_reasoning_mode ++ "reasoning_effort:");
                        try prompt.appendSlice(allocator, eff_str);
                        try prompt.appendSlice(allocator, tool_calls_mod.hy_end);
                        tools_emitted = true;
                        first = false;
                        continue;
                    } else if (template == .muse_glimmer) {
                        unreachable;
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
                const rt = try extractReasoningText(m_obj.get("reasoning_content"), m_obj.get("reasoning"));
                const explicit_name = if (m_obj.get("name")) |nv| (if (nv == .string) nv.string else null) else null;
                const call_id = if (m_obj.get("tool_call_id")) |iv| (if (iv == .string) iv.string else null) else null;
                const tname = if (std.mem.eql(u8, role, "tool")) resolveToolName(msgs_slice, explicit_name, call_id) else "";
                try appendChatTurnWithTools(allocator, &prompt, role, m_obj.get("content"), &images, opts, m_obj.get("tool_calls"), rt, tname, structured_tools);
            }
            if (template == .mistral5 and !mistral_settings_emitted) {
                if (active_tools) |tv| try tool_calls_mod.appendMistralAvailableToolsAny(allocator, &prompt, tv);
                try appendMistralModelSettings(allocator, &prompt, mistral_reasoning_effort);
            }
            try appendChatAssistantPrefixOpts(allocator, &prompt, template, structured_tools, enable_thinking_opt);
            if (template == .mistral5 and mistral_thinking_disabled) try prompt.appendSlice(allocator, "[THINK][/THINK]");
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
                var sys_buf = std.ArrayList(u8).empty;
                defer sys_buf.deinit(allocator);
                if (sys_v) |sv| try appendContentValue(allocator, sv, &sys_buf, &images, opts);
                try appendMuseGlimmerSystemTurn(allocator, &prompt, if (sys_buf.items.len > 0) sys_buf.items else null, active_tools, tool_choice_hint, enable_thinking_opt, reasoning_effort_opt);
            } else if (template == .qwen4) {
                try prompt.appendSlice(allocator, "<|im_start|>system\nReasoning effort is set to ");
                try prompt.appendSlice(allocator, qwen4EffortStr(enable_thinking_opt, reasoning_effort_opt));
                try prompt.append(allocator, '.');
                if (active_tools) |tv| {
                    try prompt.appendSlice(allocator, "\n\n");
                    try tool_calls_mod.appendToolsDeclaration(allocator, &prompt, .qwen4, tv, tool_choice_hint);
                }
                try prompt.appendSlice(allocator, "<|im_end|>\n");
                if (sys_v) |sv| try appendChatTurnWithTools(allocator, &prompt, "system", sv, &images, opts, null, null, "", structured_tools);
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
            } else if (template == .hy41) {
                const eff_str = if (enable_thinking_opt != null and !enable_thinking_opt.?) "no_think" else "high";
                try prompt.appendSlice(allocator, tool_calls_mod.hy_start ++ "system" ++ tool_calls_mod.hy_middle);
                if (active_tools) |tv| {
                    try tool_calls_mod.appendToolsDeclaration(allocator, &prompt, .hy41, tv, tool_choice_hint);
                    if (sys_v != null) try prompt.appendSlice(allocator, "\n\n");
                }
                if (sys_v) |sv| try appendContentValue(allocator, sv, &prompt, &images, opts);
                try prompt.appendSlice(allocator, tool_calls_mod.hy_reasoning_mode ++ "reasoning_effort:");
                try prompt.appendSlice(allocator, eff_str);
                try prompt.appendSlice(allocator, tool_calls_mod.hy_end);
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

    const tool_schemas: []tool_calls_mod.ToolSchema = if (active_tools) |tv|
        try tool_calls_mod.extractToolSchemas(allocator, tv)
    else
        &.{};
    errdefer tool_calls_mod.freeToolSchemas(allocator, tool_schemas);

    if (template == .lfm3) try video_group.group(allocator, &prompt, &images);
    return .{
        .allocator = allocator,
        .route = route,
        .model_name = model_name,
        .prompt_text = try prompt.toOwnedSlice(allocator),
        .prompt_token_ids = prompt_token_ids,
        .add_special_tokens = add_special_tokens,
        .images = try images.toOwnedSlice(allocator),
        .sampling = sampling,
        .include_usage = include_usage,
        .allow_native_tools = allow_native_tools,
        .emit_anthropic_thinking = emit_anthropic_thinking,
        .parallel_tool_calls = parallel_tool_calls,
        .prompt_cache_key = prompt_cache_key,
        .cache_control = cache_control,
        .reasoning_effort = reasoning_effort_opt,
        .stop_sequences = stop_sequences,
        .response_format = response_format,
        .tool_choice_constraint = tool_choice_constraint,
        .logprobs = logprobs_req,
        .top_logprobs = top_logprobs_req,
        .prompt_logprobs = prompt_logprobs_req,
        .echo = echo_req,
        .enable_thinking = enable_thinking_opt,
        .tool_schemas = tool_schemas,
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

/// Like `appendJsonEscaped`, but replaces any invalid UTF-8 byte sequence with U+FFFD
/// so partial BPE byte tokens always serialize to valid JSON strings.
pub fn appendJsonEscapedLossyUtf8(allocator: std.mem.Allocator, out: *std.ArrayList(u8), s: []const u8) !void {
    if (std.unicode.utf8ValidateSlice(s)) {
        return appendJsonEscaped(allocator, out, s);
    }
    try out.append(allocator, '"');
    var i: usize = 0;
    while (i < s.len) {
        const c = s[i];
        if (c < 0x80) {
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
                        try out.appendSlice(allocator, try std.fmt.bufPrint(&buf, "\\u{x:0>4}", .{c}));
                    } else {
                        try out.append(allocator, c);
                    }
                },
            }
            i += 1;
        } else {
            const seq_len = std.unicode.utf8ByteSequenceLength(c) catch {
                try out.appendSlice(allocator, "\\ufffd");
                i += 1;
                continue;
            };
            if (i + seq_len <= s.len and std.unicode.utf8ValidateSlice(s[i .. i + seq_len])) {
                try out.appendSlice(allocator, s[i .. i + seq_len]);
                i += seq_len;
            } else {
                try out.appendSlice(allocator, "\\ufffd");
                i += 1;
            }
        }
    }
    try out.append(allocator, '"');
}

pub const DecodedTopLogprob = struct {
    token_id: u32,
    token: []const u8,
    logprob: f32,
    rank: u32 = 1,
};

pub const DecodedTokenLogprob = struct {
    token_id: u32,
    token: []const u8,
    logprob: f32,
    rank: u32 = 1,
    top_logprobs: []const DecodedTopLogprob = &.{},
};

fn appendFiniteJsonFloat(allocator: std.mem.Allocator, out: *std.ArrayList(u8), v: f32) !void {
    const safe: f32 = if (std.math.isFinite(v)) v else -1.0e30;
    var buf: [64]u8 = undefined;
    try out.appendSlice(allocator, try std.fmt.bufPrint(&buf, "{d}", .{safe}));
}

fn appendJsonBytesArray(allocator: std.mem.Allocator, out: *std.ArrayList(u8), bytes: []const u8) !void {
    try out.append(allocator, '[');
    var buf: [16]u8 = undefined;
    for (bytes, 0..) |b, i| {
        if (i != 0) try out.append(allocator, ',');
        try out.appendSlice(allocator, try std.fmt.bufPrint(&buf, "{d}", .{b}));
    }
    try out.append(allocator, ']');
}

pub fn appendChatLogprobsJson(
    allocator: std.mem.Allocator,
    out: *std.ArrayList(u8),
    entries: []const DecodedTokenLogprob,
) !void {
    try out.appendSlice(allocator, "{\"content\":[");
    for (entries, 0..) |e, i| {
        if (i != 0) try out.append(allocator, ',');
        try out.appendSlice(allocator, "{\"token\":");
        try appendJsonEscapedLossyUtf8(allocator, out, e.token);
        try out.appendSlice(allocator, ",\"logprob\":");
        try appendFiniteJsonFloat(allocator, out, e.logprob);
        try out.appendSlice(allocator, ",\"bytes\":");
        try appendJsonBytesArray(allocator, out, e.token);
        try out.appendSlice(allocator, ",\"top_logprobs\":[");
        for (e.top_logprobs, 0..) |t, j| {
            if (j != 0) try out.append(allocator, ',');
            try out.appendSlice(allocator, "{\"token\":");
            try appendJsonEscapedLossyUtf8(allocator, out, t.token);
            try out.appendSlice(allocator, ",\"logprob\":");
            try appendFiniteJsonFloat(allocator, out, t.logprob);
            try out.appendSlice(allocator, ",\"bytes\":");
            try appendJsonBytesArray(allocator, out, t.token);
            try out.append(allocator, '}');
        }
        try out.appendSlice(allocator, "]}");
    }
    try out.appendSlice(allocator, "]}");
}

/// Appends OpenAI legacy `/v1/completions` `logprobs` object:
/// `{"text_offset":[...],"token_logprobs":[null|f32,...],"tokens":[...],"top_logprobs":[null|{tok:f32},...]}`.
/// Counts Unicode scalar characters using lossy UTF-8 decoding (invalid bytes count as 1 U+FFFD char).
pub fn countUtf8CharsLossy(bytes: []const u8) usize {
    var count: usize = 0;
    var i: usize = 0;
    while (i < bytes.len) {
        const seq_len = std.unicode.utf8ByteSequenceLength(bytes[i]) catch {
            count += 1;
            i += 1;
            continue;
        };
        if (i + seq_len > bytes.len or (std.unicode.utf8Decode(bytes[i .. i + seq_len]) catch null) == null) {
            count += 1;
            i += 1;
            continue;
        }
        count += 1;
        i += seq_len;
    }
    return count;
}

pub fn appendCompletionLogprobsJson(
    allocator: std.mem.Allocator,
    out: *std.ArrayList(u8),
    entries: []const ?DecodedTokenLogprob,
    text_tokens: []const []const u8,
) !void {
    return appendCompletionLogprobsJsonWithOffset(allocator, out, entries, text_tokens, 0);
}

pub fn appendCompletionLogprobsJsonWithOffset(
    allocator: std.mem.Allocator,
    out: *std.ArrayList(u8),
    entries: []const ?DecodedTokenLogprob,
    text_tokens: []const []const u8,
    base_offset: usize,
) !void {
    try out.appendSlice(allocator, "{\"text_offset\":[");
    var buf: [32]u8 = undefined;
    var offset: usize = base_offset;
    for (text_tokens, 0..) |tok_s, i| {
        if (i != 0) try out.append(allocator, ',');
        try out.appendSlice(allocator, try std.fmt.bufPrint(&buf, "{d}", .{offset}));
        offset += countUtf8CharsLossy(tok_s);
    }
    try out.appendSlice(allocator, "],\"token_logprobs\":[");
    for (entries, 0..) |eo, i| {
        if (i != 0) try out.append(allocator, ',');
        if (eo) |e| {
            try appendFiniteJsonFloat(allocator, out, e.logprob);
        } else {
            try out.appendSlice(allocator, "null");
        }
    }
    try out.appendSlice(allocator, "],\"tokens\":[");
    for (text_tokens, 0..) |tok_s, i| {
        if (i != 0) try out.append(allocator, ',');
        try appendJsonEscapedLossyUtf8(allocator, out, tok_s);
    }
    try out.appendSlice(allocator, "],\"top_logprobs\":[");
    for (entries, 0..) |eo, i| {
        if (i != 0) try out.append(allocator, ',');
        if (eo) |e| {
            try out.append(allocator, '{');
            var first = true;
            var wrote_target = false;
            for (e.top_logprobs) |t| {
                if (!first) try out.append(allocator, ',');
                first = false;
                if (t.token_id == e.token_id) wrote_target = true;
                try appendJsonEscapedLossyUtf8(allocator, out, t.token);
                try out.append(allocator, ':');
                try appendFiniteJsonFloat(allocator, out, t.logprob);
            }
            if (!wrote_target) {
                if (!first) try out.append(allocator, ',');
                try appendJsonEscapedLossyUtf8(allocator, out, e.token);
                try out.append(allocator, ':');
                try appendFiniteJsonFloat(allocator, out, e.logprob);
            }
            try out.append(allocator, '}');
        } else {
            try out.appendSlice(allocator, "null");
        }
    }
    try out.appendSlice(allocator, "]}");
}

/// Appends vLLM-compatible `choices[0].prompt_logprobs` array expected by QualityBench 0.3.0+:
/// `[null, {"<tok_id>": {"logprob": <f32>, "rank": <1-based>, "decoded_token": "<str>"}, ...}, ...]`.
/// Always includes the true prompt token `str(prompt_ids[p])` even when its rank exceeds `top_k`.
pub fn appendPromptLogprobsJson(
    allocator: std.mem.Allocator,
    out: *std.ArrayList(u8),
    positions: []const ?DecodedTokenLogprob,
) !void {
    try out.append(allocator, '[');
    var buf: [64]u8 = undefined;
    for (positions, 0..) |po, i| {
        if (i != 0) try out.append(allocator, ',');
        const p = po orelse {
            try out.appendSlice(allocator, "null");
            continue;
        };
        try out.append(allocator, '{');
        // Always emit the true prompt token first (guarantees presence even if rank > top_k).
        try out.appendSlice(allocator, try std.fmt.bufPrint(&buf, "\"{d}\":{{\"logprob\":", .{p.token_id}));
        try appendFiniteJsonFloat(allocator, out, p.logprob);
        try out.appendSlice(allocator, try std.fmt.bufPrint(&buf, ",\"rank\":{d},\"decoded_token\":", .{p.rank}));
        try appendJsonEscapedLossyUtf8(allocator, out, p.token);
        try out.append(allocator, '}');

        for (p.top_logprobs) |t| {
            if (t.token_id == p.token_id) continue;
            try out.appendSlice(allocator, try std.fmt.bufPrint(&buf, ",\"{d}\":{{\"logprob\":", .{t.token_id}));
            try appendFiniteJsonFloat(allocator, out, t.logprob);
            try out.appendSlice(allocator, try std.fmt.bufPrint(&buf, ",\"rank\":{d},\"decoded_token\":", .{t.rank}));
            try appendJsonEscapedLossyUtf8(allocator, out, t.token);
            try out.append(allocator, '}');
        }
        try out.append(allocator, '}');
    }
    try out.append(allocator, ']');
}

pub fn formatHealthJson(allocator: std.mem.Allocator) ![]u8 {
    return try allocator.dupe(u8, "{\"status\":\"ok\",\"engine\":\"hix2\",\"backend\":\"kfd_aql\",\"zero_rocm\":true}\n");
}

pub const PdHealthCapabilities = struct {
    model_fingerprint: ?[16]u8 = null,
    model_id: ?[]const u8 = null,
    quant_kind: ?u16 = null,
    kv_dtype: ?u16 = null,
    tp_size: ?u16 = null,
    steer_salt: ?[16]u8 = null,
    accept_prompt_cache_key: bool = false,
};

fn appendHex16JsonField(allocator: std.mem.Allocator, out: *std.ArrayList(u8), key: []const u8, bytes: [16]u8) !void {
    try out.print(allocator, ",\"{s}\":\"", .{key});
    const hex = "0123456789abcdef";
    for (bytes) |b| {
        try out.append(allocator, hex[b >> 4]);
        try out.append(allocator, hex[b & 0x0f]);
    }
    try out.append(allocator, '"');
}

pub fn formatHealthJsonWithPdCapabilities(
    allocator: std.mem.Allocator,
    max_seq_len: usize,
    supports_vision: bool,
    pd: PdHealthCapabilities,
) ![]u8 {
    var out = std.ArrayList(u8).empty;
    errdefer out.deinit(allocator);
    try out.print(
        allocator,
        "{{\"status\":\"ok\",\"engine\":\"hix2\",\"backend\":\"kfd_aql\",\"zero_rocm\":true,\"max_seq_len\":{d},\"supports_vision\":{}",
        .{ max_seq_len, supports_vision },
    );
    if (pd.quant_kind) |qk| try out.print(allocator, ",\"quant_kind\":{d}", .{qk});
    if (pd.kv_dtype) |kv| try out.print(allocator, ",\"kv_dtype\":{d}", .{kv});
    if (pd.tp_size) |tp| try out.print(allocator, ",\"tp_size\":{d}", .{tp});
    if (pd.model_fingerprint) |fp| try appendHex16JsonField(allocator, &out, "model_fingerprint", fp);
    if (pd.model_id) |mid| {
        if (mid.len > 0) {
            try out.appendSlice(allocator, ",\"model_id\":");
            try appendJsonEscaped(allocator, &out, mid);
        }
    }
    if (pd.steer_salt) |ss| try appendHex16JsonField(allocator, &out, "steer_salt", ss);
    if (pd.accept_prompt_cache_key) try out.appendSlice(allocator, ",\"accept_prompt_cache_key\":true");
    try out.appendSlice(allocator, "}\n");
    return try out.toOwnedSlice(allocator);
}

pub fn formatHealthJsonWithCapabilities(
    allocator: std.mem.Allocator,
    max_seq_len: usize,
    supports_vision: bool,
) ![]u8 {
    return try formatHealthJsonWithPdCapabilities(allocator, max_seq_len, supports_vision, .{});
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
    const max_out: usize = if (max_model_len > 0) max_model_len else DEFAULT_API_MAX_TOKENS;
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
    return formatCompletionJsonWithLogprobs(allocator, req_id, model_name, text, prompt_tokens, completion_tokens, cached_prompt_tokens, finish_reason, null, null, null);
}

pub fn formatCompletionJsonWithLogprobs(
    allocator: std.mem.Allocator,
    req_id: u64,
    model_name: []const u8,
    text: []const u8,
    prompt_tokens: usize,
    completion_tokens: usize,
    cached_prompt_tokens: usize,
    finish_reason: []const u8,
    logprobs_entries: ?[]const ?DecodedTokenLogprob,
    logprobs_tokens: ?[]const []const u8,
    prompt_logprobs: ?[]const ?DecodedTokenLogprob,
) ![]u8 {
    var out = std.ArrayList(u8).empty;
    errdefer out.deinit(allocator);
    var buf: [256]u8 = undefined;
    try out.appendSlice(allocator, try std.fmt.bufPrint(&buf, "{{\"id\":\"cmpl-hix2-{d}\",\"object\":\"text_completion\",\"model\":", .{req_id}));
    try appendJsonEscaped(allocator, &out, model_name);
    try out.appendSlice(allocator, ",\"choices\":[{\"index\":0,\"text\":");
    try appendJsonEscapedLossyUtf8(allocator, &out, text);
    if (logprobs_entries) |le| {
        if (logprobs_tokens) |lt| {
            try out.appendSlice(allocator, ",\"logprobs\":");
            try appendCompletionLogprobsJson(allocator, &out, le, lt);
        }
    }
    if (prompt_logprobs) |pl| {
        try out.appendSlice(allocator, ",\"prompt_logprobs\":");
        try appendPromptLogprobsJson(allocator, &out, pl);
    }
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
    logprobs: ?[]const DecodedTokenLogprob,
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
    try out.append(allocator, '}');
    if (logprobs) |lp| {
        try out.appendSlice(allocator, ",\"logprobs\":");
        try appendChatLogprobsJson(allocator, &out, lp);
    }
    try out.appendSlice(allocator, try std.fmt.bufPrint(&buf, ",\"finish_reason\":\"{s}\"}}],\"usage\":", .{finish_reason}));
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
    return formatChatCompletionJsonEx(allocator, req_id, model_name, text, null, null, null, prompt_tokens, completion_tokens, cached_prompt_tokens, finish_reason);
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
    return formatChatCompletionJsonEx(allocator, req_id, model_name, text, reasoning_content, null, null, prompt_tokens, completion_tokens, cached_prompt_tokens, finish_reason);
}

pub fn formatChatCompletionJsonWithReasoningAndLogprobs(
    allocator: std.mem.Allocator,
    req_id: u64,
    model_name: []const u8,
    text: []const u8,
    reasoning_content: ?[]const u8,
    logprobs: ?[]const DecodedTokenLogprob,
    prompt_tokens: usize,
    completion_tokens: usize,
    cached_prompt_tokens: usize,
    finish_reason: []const u8,
) ![]u8 {
    return formatChatCompletionJsonEx(allocator, req_id, model_name, text, reasoning_content, null, logprobs, prompt_tokens, completion_tokens, cached_prompt_tokens, finish_reason);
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
    return formatChatCompletionJsonEx(allocator, req_id, model_name, text, reasoning_content, tool_calls, null, prompt_tokens, completion_tokens, cached_prompt_tokens, finish_reason);
}

pub fn formatChatCompletionJsonWithReasoningToolsAndLogprobs(
    allocator: std.mem.Allocator,
    req_id: u64,
    model_name: []const u8,
    text: []const u8,
    reasoning_content: ?[]const u8,
    tool_calls: []const mistral5_tools.ToolCall,
    logprobs: ?[]const DecodedTokenLogprob,
    prompt_tokens: usize,
    completion_tokens: usize,
    cached_prompt_tokens: usize,
    finish_reason: []const u8,
) ![]u8 {
    return formatChatCompletionJsonEx(allocator, req_id, model_name, text, reasoning_content, tool_calls, logprobs, prompt_tokens, completion_tokens, cached_prompt_tokens, finish_reason);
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
    return formatChatCompletionJsonEx(allocator, req_id, model_name, text, null, tool_calls, null, prompt_tokens, completion_tokens, cached_prompt_tokens, finish_reason);
}

/// Append a streaming OpenAI delta containing complete function calls. Mistral
/// 5 call payloads are buffered until their JSON object is complete, so each
/// streamed tool call is self-contained and has a stable index.
pub fn appendOpenAiSseToolCallDeltaEscaped(
    allocator: std.mem.Allocator,
    out: *std.ArrayList(u8),
    req_id: u64,
    escaped_model: []const u8,
    delta: tool_calls_mod.ToolCallDelta,
) !void {
    var buf: [256]u8 = undefined;
    try out.appendSlice(allocator, try std.fmt.bufPrint(&buf, "data: {{\"id\":\"chatcmpl-hix2-{d}\",\"object\":\"chat.completion.chunk\",\"model\":", .{req_id}));
    try out.appendSlice(allocator, escaped_model);
    try out.appendSlice(allocator, try std.fmt.bufPrint(&buf, ",\"choices\":[{{\"index\":0,\"delta\":{{\"tool_calls\":[{{\"index\":{d}", .{delta.index}));
    if (delta.id.len > 0) {
        try out.appendSlice(allocator, ",\"id\":");
        try appendJsonEscaped(allocator, out, delta.id);
        try out.appendSlice(allocator, ",\"type\":\"function\",\"function\":{\"name\":");
        try appendJsonEscaped(allocator, out, delta.name);
        try out.appendSlice(allocator, ",\"arguments\":");
        try appendJsonEscaped(allocator, out, delta.arguments_delta);
        try out.appendSlice(allocator, "}");
    } else {
        try out.appendSlice(allocator, ",\"function\":{\"arguments\":");
        try appendJsonEscaped(allocator, out, delta.arguments_delta);
        try out.appendSlice(allocator, "}");
    }
    try out.appendSlice(allocator, "}]},\"finish_reason\":null}]}\n\n");
}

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

pub fn formatAnthropicMessageJsonWithBlocksAndCache(
    allocator: std.mem.Allocator,
    req_id: u64,
    model_name: []const u8,
    reasoning_text: ?[]const u8,
    text: []const u8,
    tool_calls: []const mistral5_tools.ToolCall,
    input_tokens: usize,
    output_tokens: usize,
    cache_read_input_tokens: usize,
    cache_creation_input_tokens: usize,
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
        "],\"stop_reason\":\"{s}\",\"usage\":{{\"input_tokens\":{d},\"output_tokens\":{d},\"cache_read_input_tokens\":{d},\"cache_creation_input_tokens\":{d}}}}}\n",
        .{ stop_reason, input_tokens, output_tokens, cache_read_input_tokens, cache_creation_input_tokens },
    ));
    return try out.toOwnedSlice(allocator);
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
    return formatAnthropicMessageJsonWithBlocksAndCache(allocator, req_id, model_name, reasoning_text, text, tool_calls, input_tokens, output_tokens, 0, 0, stop_reason);
}

pub fn formatAnthropicMessageJsonWithCache(
    allocator: std.mem.Allocator,
    req_id: u64,
    model_name: []const u8,
    text: []const u8,
    input_tokens: usize,
    output_tokens: usize,
    cache_read_input_tokens: usize,
    cache_creation_input_tokens: usize,
    stop_reason: []const u8,
) ![]u8 {
    return formatAnthropicMessageJsonWithBlocksAndCache(allocator, req_id, model_name, null, text, &.{}, input_tokens, output_tokens, cache_read_input_tokens, cache_creation_input_tokens, stop_reason);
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

/// Append an OpenAI legacy `/v1/completions` SSE delta chunk including `choices[0].logprobs`.
pub fn appendOpenAiSseCompletionDeltaWithLogprobsEscaped(
    allocator: std.mem.Allocator,
    out: *std.ArrayList(u8),
    req_id: u64,
    escaped_model: []const u8,
    delta_text: []const u8,
    entries: []const ?DecodedTokenLogprob,
    text_tokens: []const []const u8,
    base_offset: usize,
    finish_reason: ?[]const u8,
) !void {
    var buf: [256]u8 = undefined;
    try out.appendSlice(allocator, try std.fmt.bufPrint(&buf, "data: {{\"id\":\"cmpl-hix2-{d}\",\"object\":\"text_completion\",\"model\":", .{req_id}));
    try out.appendSlice(allocator, escaped_model);
    try out.appendSlice(allocator, ",\"choices\":[{\"index\":0,\"text\":");
    try appendJsonEscaped(allocator, out, delta_text);
    try out.appendSlice(allocator, ",\"logprobs\":");
    try appendCompletionLogprobsJsonWithOffset(allocator, out, entries, text_tokens, base_offset);
    if (finish_reason) |fr| {
        try out.appendSlice(allocator, try std.fmt.bufPrint(&buf, ",\"finish_reason\":\"{s}\"}}]}}\n\n", .{fr}));
    } else {
        try out.appendSlice(allocator, ",\"finish_reason\":null}]}\n\n");
    }
}

/// Append an OpenAI chat SSE delta chunk including `choices[0].logprobs.content`.
pub fn appendOpenAiSseDeltaWithLogprobsEscaped(
    allocator: std.mem.Allocator,
    out: *std.ArrayList(u8),
    req_id: u64,
    escaped_model: []const u8,
    delta_text: []const u8,
    logprobs: ?[]const DecodedTokenLogprob,
    finish_reason: ?[]const u8,
) !void {
    var buf: [256]u8 = undefined;
    try out.appendSlice(allocator, try std.fmt.bufPrint(&buf, "data: {{\"id\":\"chatcmpl-hix2-{d}\",\"object\":\"chat.completion.chunk\",\"model\":", .{req_id}));
    try out.appendSlice(allocator, escaped_model);
    try out.appendSlice(allocator, ",\"choices\":[{\"index\":0,\"delta\":{");
    if (delta_text.len > 0) {
        try out.appendSlice(allocator, "\"content\":");
        try appendJsonEscaped(allocator, out, delta_text);
    }
    try out.append(allocator, '}');
    if (logprobs) |lp| {
        try out.appendSlice(allocator, ",\"logprobs\":");
        try appendChatLogprobsJson(allocator, out, lp);
    }
    if (finish_reason) |fr| {
        try out.appendSlice(allocator, try std.fmt.bufPrint(&buf, ",\"finish_reason\":\"{s}\"}}]}}\n\n", .{fr}));
    } else {
        try out.appendSlice(allocator, ",\"finish_reason\":null}]}\n\n");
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

/// Appends a `response.created` SSE event with a monotonic `sequence_number`.
pub fn appendResponsesSseCreatedEscaped(
    allocator: std.mem.Allocator,
    out: *std.ArrayList(u8),
    req_id: u64,
    escaped_model: []const u8,
    seq: u32,
) !void {
    var buf: [256]u8 = undefined;
    try out.appendSlice(allocator, try std.fmt.bufPrint(&buf, "event: response.created\ndata: {{\"type\":\"response.created\",\"sequence_number\":{d},\"response\":{{\"id\":\"resp_hix2_{d}\",\"object\":\"response\",\"status\":\"in_progress\",\"model\":", .{ seq, req_id }));
    try out.appendSlice(allocator, escaped_model);
    try out.appendSlice(allocator, ",\"output\":[]}}\n\n");
}

pub fn appendResponsesSseReasoningItemAdded(
    allocator: std.mem.Allocator,
    out: *std.ArrayList(u8),
    req_id: u64,
    output_index: usize,
    seq: u32,
) !void {
    var buf: [256]u8 = undefined;
    try out.appendSlice(allocator, try std.fmt.bufPrint(
        &buf,
        "event: response.output_item.added\ndata: {{\"type\":\"response.output_item.added\",\"sequence_number\":{d},\"output_index\":{d},\"item\":{{\"type\":\"reasoning\",\"id\":\"rs_hix2_{d}\",\"summary\":[]}}}}\n\n",
        .{ seq, output_index, req_id },
    ));
}

pub fn appendResponsesSseReasoningSummaryTextDelta(
    allocator: std.mem.Allocator,
    out: *std.ArrayList(u8),
    req_id: u64,
    output_index: usize,
    delta_text: []const u8,
    seq: u32,
) !void {
    var buf: [256]u8 = undefined;
    try out.appendSlice(allocator, try std.fmt.bufPrint(
        &buf,
        "event: response.reasoning_summary_text.delta\ndata: {{\"type\":\"response.reasoning_summary_text.delta\",\"sequence_number\":{d},\"item_id\":\"rs_hix2_{d}\",\"output_index\":{d},\"summary_index\":0,\"delta\":",
        .{ seq, req_id, output_index },
    ));
    try appendJsonEscaped(allocator, out, delta_text);
    try out.appendSlice(allocator, "}\n\n");
}

pub fn appendResponsesSseReasoningItemDone(
    allocator: std.mem.Allocator,
    out: *std.ArrayList(u8),
    req_id: u64,
    output_index: usize,
    full_text: []const u8,
    seq: u32,
) !void {
    var buf: [288]u8 = undefined;
    try out.appendSlice(allocator, try std.fmt.bufPrint(
        &buf,
        "event: response.output_item.done\ndata: {{\"type\":\"response.output_item.done\",\"sequence_number\":{d},\"output_index\":{d},\"item\":{{\"type\":\"reasoning\",\"id\":\"rs_hix2_{d}\",\"summary\":[{{\"type\":\"summary_text\",\"text\":",
        .{ seq, output_index, req_id },
    ));
    try appendJsonEscaped(allocator, out, full_text);
    try out.appendSlice(allocator, "}]}}}\n\n");
}

pub fn appendResponsesSseMessageItemAdded(
    allocator: std.mem.Allocator,
    out: *std.ArrayList(u8),
    req_id: u64,
    output_index: usize,
    seq: u32,
) !void {
    var buf: [288]u8 = undefined;
    try out.appendSlice(allocator, try std.fmt.bufPrint(
        &buf,
        "event: response.output_item.added\ndata: {{\"type\":\"response.output_item.added\",\"sequence_number\":{d},\"output_index\":{d},\"item\":{{\"type\":\"message\",\"id\":\"msg_hix2_{d}\",\"role\":\"assistant\",\"status\":\"in_progress\",\"content\":[]}}}}\n\n",
        .{ seq, output_index, req_id },
    ));
}

pub fn appendResponsesSseContentPartAdded(
    allocator: std.mem.Allocator,
    out: *std.ArrayList(u8),
    req_id: u64,
    output_index: usize,
    seq: u32,
) !void {
    var buf: [288]u8 = undefined;
    try out.appendSlice(allocator, try std.fmt.bufPrint(
        &buf,
        "event: response.content_part.added\ndata: {{\"type\":\"response.content_part.added\",\"sequence_number\":{d},\"item_id\":\"msg_hix2_{d}\",\"output_index\":{d},\"content_index\":0,\"part\":{{\"type\":\"output_text\",\"text\":\"\"}}}}\n\n",
        .{ seq, req_id, output_index },
    ));
}

pub fn appendResponsesSseTextDelta(
    allocator: std.mem.Allocator,
    out: *std.ArrayList(u8),
    req_id: u64,
    output_index: usize,
    delta_text: []const u8,
    seq: u32,
) !void {
    var buf: [224]u8 = undefined;
    try out.appendSlice(allocator, try std.fmt.bufPrint(
        &buf,
        "event: response.output_text.delta\ndata: {{\"type\":\"response.output_text.delta\",\"sequence_number\":{d},\"item_id\":\"msg_hix2_{d}\",\"output_index\":{d},\"content_index\":0,\"delta\":",
        .{ seq, req_id, output_index },
    ));
    try appendJsonEscaped(allocator, out, delta_text);
    try out.appendSlice(allocator, "}\n\n");
}

pub fn appendResponsesSseContentPartDone(
    allocator: std.mem.Allocator,
    out: *std.ArrayList(u8),
    req_id: u64,
    output_index: usize,
    full_text: []const u8,
    seq: u32,
) !void {
    var buf: [256]u8 = undefined;
    try out.appendSlice(allocator, try std.fmt.bufPrint(
        &buf,
        "event: response.content_part.done\ndata: {{\"type\":\"response.content_part.done\",\"sequence_number\":{d},\"item_id\":\"msg_hix2_{d}\",\"output_index\":{d},\"content_index\":0,\"part\":{{\"type\":\"output_text\",\"text\":",
        .{ seq, req_id, output_index },
    ));
    try appendJsonEscaped(allocator, out, full_text);
    try out.appendSlice(allocator, "}}\n\n");
}

pub fn appendResponsesSseMessageItemDone(
    allocator: std.mem.Allocator,
    out: *std.ArrayList(u8),
    req_id: u64,
    output_index: usize,
    full_text: []const u8,
    seq: u32,
) !void {
    var buf: [288]u8 = undefined;
    try out.appendSlice(allocator, try std.fmt.bufPrint(
        &buf,
        "event: response.output_item.done\ndata: {{\"type\":\"response.output_item.done\",\"sequence_number\":{d},\"output_index\":{d},\"item\":{{\"type\":\"message\",\"id\":\"msg_hix2_{d}\",\"role\":\"assistant\",\"status\":\"completed\",\"content\":[{{\"type\":\"output_text\",\"text\":",
        .{ seq, output_index, req_id },
    ));
    try appendJsonEscaped(allocator, out, full_text);
    try out.appendSlice(allocator, "}]}}}\n\n");
}

pub fn appendResponsesSseOutputItemAdded(
    allocator: std.mem.Allocator,
    out: *std.ArrayList(u8),
    req_id: u64,
    output_index: usize,
    call_id: []const u8,
    name: []const u8,
    seq: u32,
) !void {
    var buf: [288]u8 = undefined;
    try out.appendSlice(allocator, try std.fmt.bufPrint(
        &buf,
        "event: response.output_item.added\ndata: {{\"type\":\"response.output_item.added\",\"sequence_number\":{d},\"output_index\":{d},\"item\":{{\"type\":\"function_call\",\"id\":\"fc_hix2_{d}_{d}\",\"call_id\":",
        .{ seq, output_index, req_id, output_index },
    ));
    try appendJsonEscaped(allocator, out, call_id);
    try out.appendSlice(allocator, ",\"name\":");
    try appendJsonEscaped(allocator, out, name);
    try out.appendSlice(allocator, ",\"arguments\":\"\",\"status\":\"in_progress\"}}\n\n");
}

pub fn appendResponsesSseFunctionArgsDelta(
    allocator: std.mem.Allocator,
    out: *std.ArrayList(u8),
    req_id: u64,
    output_index: usize,
    delta_json: []const u8,
    seq: u32,
) !void {
    var buf: [224]u8 = undefined;
    try out.appendSlice(allocator, try std.fmt.bufPrint(&buf, "event: response.function_call_arguments.delta\ndata: {{\"type\":\"response.function_call_arguments.delta\",\"sequence_number\":{d},\"item_id\":\"fc_hix2_{d}_{d}\",\"output_index\":{d},\"delta\":", .{ seq, req_id, output_index, output_index }));
    try appendJsonEscaped(allocator, out, delta_json);
    try out.appendSlice(allocator, "}\n\n");
}

pub fn appendResponsesSseFunctionArgsDone(
    allocator: std.mem.Allocator,
    out: *std.ArrayList(u8),
    req_id: u64,
    output_index: usize,
    arguments_json: []const u8,
    seq: u32,
) !void {
    var buf: [256]u8 = undefined;
    try out.appendSlice(allocator, try std.fmt.bufPrint(
        &buf,
        "event: response.function_call_arguments.done\ndata: {{\"type\":\"response.function_call_arguments.done\",\"sequence_number\":{d},\"item_id\":\"fc_hix2_{d}_{d}\",\"output_index\":{d},\"arguments\":",
        .{ seq, req_id, output_index, output_index },
    ));
    try appendJsonEscaped(allocator, out, arguments_json);
    try out.appendSlice(allocator, "}\n\n");
}

pub fn appendResponsesSseFunctionItemDone(
    allocator: std.mem.Allocator,
    out: *std.ArrayList(u8),
    req_id: u64,
    output_index: usize,
    call_id: []const u8,
    name: []const u8,
    arguments_json: []const u8,
    seq: u32,
) !void {
    var buf: [288]u8 = undefined;
    try out.appendSlice(allocator, try std.fmt.bufPrint(
        &buf,
        "event: response.output_item.done\ndata: {{\"type\":\"response.output_item.done\",\"sequence_number\":{d},\"output_index\":{d},\"item\":{{\"type\":\"function_call\",\"id\":\"fc_hix2_{d}_{d}\",\"call_id\":",
        .{ seq, output_index, req_id, output_index },
    ));
    try appendJsonEscaped(allocator, out, call_id);
    try out.appendSlice(allocator, ",\"name\":");
    try appendJsonEscaped(allocator, out, name);
    try out.appendSlice(allocator, ",\"arguments\":");
    try appendJsonEscaped(allocator, out, arguments_json);
    try out.appendSlice(allocator, ",\"status\":\"completed\"}}\n\n");
}

fn appendResponsesObjectJsonEx(
    allocator: std.mem.Allocator,
    out: *std.ArrayList(u8),
    req_id: u64,
    model_name: []const u8,
    finish_reason: []const u8,
    reasoning_text: ?[]const u8,
    text: []const u8,
    tool_calls: []const mistral5_tools.ToolCall,
    reasoning_output_index: ?usize,
    msg_output_index: ?usize,
    fc_output_indices: ?[]const usize,
    input_tokens: usize,
    output_tokens: usize,
    cached_prompt_tokens: usize,
) !void {
    const is_incomplete = std.mem.eql(u8, finish_reason, "length");
    const status: []const u8 = if (is_incomplete) "incomplete" else "completed";
    var buf: [256]u8 = undefined;
    try out.appendSlice(allocator, try std.fmt.bufPrint(&buf, "{{\"id\":\"resp_hix2_{d}\",\"object\":\"response\",\"status\":\"{s}\"", .{ req_id, status }));
    if (is_incomplete) {
        try out.appendSlice(allocator, ",\"incomplete_details\":{\"reason\":\"max_output_tokens\"}");
    }
    try out.appendSlice(allocator, ",\"model\":");
    try appendJsonEscaped(allocator, out, model_name);
    try out.appendSlice(allocator, ",\"output\":[");

    const OutEntry = struct {
        sort_idx: usize,
        kind: enum { reasoning, message, function_call },
        call_ord: usize = 0,
    };
    var entries = std.ArrayList(OutEntry).empty;
    defer entries.deinit(allocator);

    var fallback_idx: usize = 0;
    const has_reasoning = reasoning_text != null and reasoning_text.?.len > 0;
    if (has_reasoning) {
        const idx = reasoning_output_index orelse fallback_idx;
        fallback_idx += 1;
        try entries.append(allocator, .{ .sort_idx = idx, .kind = .reasoning });
    }
    const has_msg = text.len > 0 or (!has_reasoning and tool_calls.len == 0);
    if (has_msg) {
        const idx = msg_output_index orelse fallback_idx;
        fallback_idx += 1;
        try entries.append(allocator, .{ .sort_idx = idx, .kind = .message });
    }
    for (tool_calls, 0..) |_, i| {
        const idx = if (fc_output_indices) |idxs| (if (i < idxs.len) idxs[i] else fallback_idx + i) else fallback_idx + i;
        try entries.append(allocator, .{ .sort_idx = idx, .kind = .function_call, .call_ord = i });
    }
    std.mem.sort(OutEntry, entries.items, {}, struct {
        fn lessThan(_: void, a: OutEntry, b: OutEntry) bool {
            return a.sort_idx < b.sort_idx;
        }
    }.lessThan);

    for (entries.items, 0..) |entry, pos| {
        if (pos > 0) try out.append(allocator, ',');
        switch (entry.kind) {
            .reasoning => {
                try out.appendSlice(allocator, try std.fmt.bufPrint(&buf, "{{\"type\":\"reasoning\",\"id\":\"rs_hix2_{d}\",\"summary\":[{{\"type\":\"summary_text\",\"text\":", .{req_id}));
                try appendJsonEscaped(allocator, out, reasoning_text.?);
                try out.appendSlice(allocator, "}]}");
            },
            .message => {
                try out.appendSlice(allocator, try std.fmt.bufPrint(&buf, "{{\"type\":\"message\",\"id\":\"msg_hix2_{d}\",\"role\":\"assistant\",\"status\":\"{s}\",\"content\":[{{\"type\":\"output_text\",\"text\":", .{ req_id, status }));
                try appendJsonEscaped(allocator, out, text);
                try out.appendSlice(allocator, "}]}");
            },
            .function_call => {
                const call = tool_calls[entry.call_ord];
                try out.appendSlice(allocator, try std.fmt.bufPrint(&buf, "{{\"type\":\"function_call\",\"id\":\"fc_hix2_{d}_{d}\",\"call_id\":", .{ req_id, entry.sort_idx }));
                try appendJsonEscaped(allocator, out, call.id);
                try out.appendSlice(allocator, ",\"name\":");
                try appendJsonEscaped(allocator, out, call.name);
                try out.appendSlice(allocator, ",\"arguments\":");
                try appendJsonEscaped(allocator, out, call.arguments);
                try out.appendSlice(allocator, try std.fmt.bufPrint(&buf, ",\"status\":\"{s}\"}}", .{status}));
            },
        }
    }
    try out.appendSlice(allocator, try std.fmt.bufPrint(
        &buf,
        "],\"usage\":{{\"input_tokens\":{d},\"output_tokens\":{d},\"total_tokens\":{d},\"input_tokens_details\":{{\"cached_tokens\":{d}}}}}}}",
        .{ input_tokens, output_tokens, input_tokens + output_tokens, cached_prompt_tokens },
    ));
}

pub fn formatResponsesJsonEx(
    allocator: std.mem.Allocator,
    req_id: u64,
    model_name: []const u8,
    finish_reason: []const u8,
    reasoning_text: ?[]const u8,
    text: []const u8,
    tool_calls: []const mistral5_tools.ToolCall,
    input_tokens: usize,
    output_tokens: usize,
    cached_prompt_tokens: usize,
) ![]u8 {
    var out = std.ArrayList(u8).empty;
    errdefer out.deinit(allocator);
    try appendResponsesObjectJsonEx(allocator, &out, req_id, model_name, finish_reason, reasoning_text, text, tool_calls, null, null, null, input_tokens, output_tokens, cached_prompt_tokens);
    try out.append(allocator, '\n');
    return try out.toOwnedSlice(allocator);
}

pub fn formatResponsesJson(
    allocator: std.mem.Allocator,
    req_id: u64,
    model_name: []const u8,
    reasoning_text: ?[]const u8,
    text: []const u8,
    tool_calls: []const mistral5_tools.ToolCall,
    input_tokens: usize,
    output_tokens: usize,
    cached_prompt_tokens: usize,
) ![]u8 {
    return formatResponsesJsonEx(allocator, req_id, model_name, "stop", reasoning_text, text, tool_calls, input_tokens, output_tokens, cached_prompt_tokens);
}

pub fn appendResponsesSseCompletedOrdered(
    allocator: std.mem.Allocator,
    out: *std.ArrayList(u8),
    req_id: u64,
    model_name: []const u8,
    finish_reason: []const u8,
    reasoning_text: ?[]const u8,
    text: []const u8,
    tool_calls: []const mistral5_tools.ToolCall,
    reasoning_output_index: ?usize,
    msg_output_index: ?usize,
    fc_output_indices: ?[]const usize,
    input_tokens: usize,
    output_tokens: usize,
    cached_prompt_tokens: usize,
    seq: u32,
) !void {
    const ev_name: []const u8 = if (std.mem.eql(u8, finish_reason, "length")) "response.incomplete" else "response.completed";
    var buf: [160]u8 = undefined;
    try out.appendSlice(allocator, try std.fmt.bufPrint(&buf, "event: {s}\ndata: {{\"type\":\"{s}\",\"sequence_number\":{d},\"response\":", .{ ev_name, ev_name, seq }));
    try appendResponsesObjectJsonEx(allocator, out, req_id, model_name, finish_reason, reasoning_text, text, tool_calls, reasoning_output_index, msg_output_index, fc_output_indices, input_tokens, output_tokens, cached_prompt_tokens);
    try out.appendSlice(allocator, "}\n\n");
}

pub fn appendResponsesSseCompletedEx(
    allocator: std.mem.Allocator,
    out: *std.ArrayList(u8),
    req_id: u64,
    model_name: []const u8,
    finish_reason: []const u8,
    reasoning_text: ?[]const u8,
    text: []const u8,
    tool_calls: []const mistral5_tools.ToolCall,
    fc_output_indices: ?[]const usize,
    input_tokens: usize,
    output_tokens: usize,
    cached_prompt_tokens: usize,
    seq: u32,
) !void {
    return appendResponsesSseCompletedOrdered(allocator, out, req_id, model_name, finish_reason, reasoning_text, text, tool_calls, null, null, fc_output_indices, input_tokens, output_tokens, cached_prompt_tokens, seq);
}

pub fn appendResponsesSseCompleted(
    allocator: std.mem.Allocator,
    out: *std.ArrayList(u8),
    req_id: u64,
    model_name: []const u8,
    reasoning_text: ?[]const u8,
    text: []const u8,
    tool_calls: []const mistral5_tools.ToolCall,
    input_tokens: usize,
    output_tokens: usize,
    cached_prompt_tokens: usize,
    seq: u32,
) !void {
    return appendResponsesSseCompletedEx(allocator, out, req_id, model_name, "stop", reasoning_text, text, tool_calls, null, input_tokens, output_tokens, cached_prompt_tokens, seq);
}

pub fn appendAnthropicSseStartEscaped(
    allocator: std.mem.Allocator,
    out: *std.ArrayList(u8),
    req_id: u64,
    escaped_model: []const u8,
    input_tokens: usize,
) !void {
    return appendAnthropicSseStartEscapedWithCache(allocator, out, req_id, escaped_model, input_tokens, 0, 0);
}

pub fn appendAnthropicSseStartEscapedWithCache(
    allocator: std.mem.Allocator,
    out: *std.ArrayList(u8),
    req_id: u64,
    escaped_model: []const u8,
    input_tokens: usize,
    cache_read_input_tokens: usize,
    cache_creation_input_tokens: usize,
) !void {
    var buf: [384]u8 = undefined;
    try out.appendSlice(allocator, try std.fmt.bufPrint(
        &buf,
        "event: message_start\ndata: {{\"type\":\"message_start\",\"message\":{{\"id\":\"msg_hix2_{d}\",\"type\":\"message\",\"role\":\"assistant\",\"model\":",
        .{req_id},
    ));
    try out.appendSlice(allocator, escaped_model);
    try out.appendSlice(allocator, try std.fmt.bufPrint(
        &buf,
        ",\"content\":[],\"usage\":{{\"input_tokens\":{d},\"output_tokens\":0,\"cache_read_input_tokens\":{d},\"cache_creation_input_tokens\":{d}}}}}}}\n\nevent: content_block_start\ndata: {{\"type\":\"content_block_start\",\"index\":0,\"content_block\":{{\"type\":\"text\",\"text\":\"\"}}}}\n\n",
        .{ input_tokens, cache_read_input_tokens, cache_creation_input_tokens },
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
    return appendAnthropicSseMessageStartEscapedWithCache(allocator, out, req_id, escaped_model, input_tokens, 0, 0);
}

pub fn appendAnthropicSseMessageStartEscapedWithCache(
    allocator: std.mem.Allocator,
    out: *std.ArrayList(u8),
    req_id: u64,
    escaped_model: []const u8,
    input_tokens: usize,
    cache_read_input_tokens: usize,
    cache_creation_input_tokens: usize,
) !void {
    var buf: [384]u8 = undefined;
    try out.appendSlice(allocator, try std.fmt.bufPrint(
        &buf,
        "event: message_start\ndata: {{\"type\":\"message_start\",\"message\":{{\"id\":\"msg_hix2_{d}\",\"type\":\"message\",\"role\":\"assistant\",\"model\":",
        .{req_id},
    ));
    try out.appendSlice(allocator, escaped_model);
    try out.appendSlice(allocator, try std.fmt.bufPrint(
        &buf,
        ",\"content\":[],\"usage\":{{\"input_tokens\":{d},\"output_tokens\":0,\"cache_read_input_tokens\":{d},\"cache_creation_input_tokens\":{d}}}}}}}\n\n",
        .{ input_tokens, cache_read_input_tokens, cache_creation_input_tokens },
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

pub fn appendAnthropicSseToolUseStart(allocator: std.mem.Allocator, out: *std.ArrayList(u8), index: usize, id: []const u8, name: []const u8) !void {
    var buf: [128]u8 = undefined;
    try out.appendSlice(allocator, try std.fmt.bufPrint(&buf, "event: content_block_start\ndata: {{\"type\":\"content_block_start\",\"index\":{d},\"content_block\":{{\"type\":\"tool_use\",\"id\":", .{index}));
    try appendJsonEscaped(allocator, out, id);
    try out.appendSlice(allocator, ",\"name\":");
    try appendJsonEscaped(allocator, out, name);
    try out.appendSlice(allocator, ",\"input\":{}}}\n\n");
}

pub fn appendAnthropicSseInputJsonDelta(allocator: std.mem.Allocator, out: *std.ArrayList(u8), index: usize, partial_json: []const u8) !void {
    var buf: [128]u8 = undefined;
    try out.appendSlice(allocator, try std.fmt.bufPrint(&buf, "event: content_block_delta\ndata: {{\"type\":\"content_block_delta\",\"index\":{d},\"delta\":{{\"type\":\"input_json_delta\",\"partial_json\":", .{index}));
    try appendJsonEscaped(allocator, out, partial_json);
    try out.appendSlice(allocator, "}}\n\n");
}

pub fn appendAnthropicSseToolUseBlock(allocator: std.mem.Allocator, out: *std.ArrayList(u8), index: usize, call: mistral5_tools.ToolCall) !void {
    try appendAnthropicSseToolUseStart(allocator, out, index, call.id, call.name);
    try appendAnthropicSseInputJsonDelta(allocator, out, index, call.arguments);
    try appendAnthropicSseBlockStop(allocator, out, index);
}

pub fn appendAnthropicSseBlockStop(allocator: std.mem.Allocator, out: *std.ArrayList(u8), index: usize) !void {
    var buf: [128]u8 = undefined;
    try out.appendSlice(allocator, try std.fmt.bufPrint(&buf, "event: content_block_stop\ndata: {{\"type\":\"content_block_stop\",\"index\":{d}}}\n\n", .{index}));
}

pub fn appendAnthropicSseMessageEnd(allocator: std.mem.Allocator, out: *std.ArrayList(u8), output_tokens: usize, stop_reason: []const u8) !void {
    return appendAnthropicSseMessageEndWithCache(allocator, out, output_tokens, 0, 0, stop_reason);
}

pub fn appendAnthropicSseMessageEndWithCache(
    allocator: std.mem.Allocator,
    out: *std.ArrayList(u8),
    output_tokens: usize,
    cache_read_input_tokens: usize,
    cache_creation_input_tokens: usize,
    stop_reason: []const u8,
) !void {
    var buf: [384]u8 = undefined;
    try out.appendSlice(allocator, try std.fmt.bufPrint(
        &buf,
        "event: message_delta\ndata: {{\"type\":\"message_delta\",\"delta\":{{\"stop_reason\":\"{s}\"}},\"usage\":{{\"output_tokens\":{d},\"cache_read_input_tokens\":{d},\"cache_creation_input_tokens\":{d}}}}}\n\nevent: message_stop\ndata: {{\"type\":\"message_stop\"}}\n\n",
        .{ stop_reason, output_tokens, cache_read_input_tokens, cache_creation_input_tokens },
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
    return appendAnthropicSseStopWithCache(allocator, out, output_tokens, 0, 0, stop_reason);
}

pub fn appendAnthropicSseStopWithCache(
    allocator: std.mem.Allocator,
    out: *std.ArrayList(u8),
    output_tokens: usize,
    cache_read_input_tokens: usize,
    cache_creation_input_tokens: usize,
    stop_reason: []const u8,
) !void {
    var buf: [512]u8 = undefined;
    try out.appendSlice(allocator, try std.fmt.bufPrint(
        &buf,
        "event: content_block_stop\ndata: {{\"type\":\"content_block_stop\",\"index\":0}}\n\nevent: message_delta\ndata: {{\"type\":\"message_delta\",\"delta\":{{\"stop_reason\":\"{s}\"}},\"usage\":{{\"output_tokens\":{d},\"cache_read_input_tokens\":{d},\"cache_creation_input_tokens\":{d}}}}}\n\nevent: message_stop\ndata: {{\"type\":\"message_stop\"}}\n\n",
        .{ stop_reason, output_tokens, cache_read_input_tokens, cache_creation_input_tokens },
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
    try std.testing.expect(std.mem.startsWith(u8, mg_req.prompt_text, "<|begin_of_text|><|start|>system<|message|>You are an open source large language model trained by Meta Superintelligence Labs\n\nKnowledge cutoff: 2026-02-28.\n\nBe concise.\n\nReasoning strength: 512."));
    try std.testing.expect(std.mem.endsWith(u8, mg_req.prompt_text, "# Valid recipients: \"self\", \"commentary\", \"user\".<|eot|><|start|>user<|message|>Hi<|eot|><|start|>assistant"));
    const mg_no_sys_body = "{\"model\":\"muse-glimmer-1.5-30b\",\"messages\":[{\"role\":\"user\",\"content\":\"Hi\"}]}";
    var mg_no_sys_req = try parseApiRequestWithTemplate(allocator, "POST", "/v1/chat/completions", mg_no_sys_body, "muse-glimmer-1.5-30b", .muse_glimmer);
    defer mg_no_sys_req.deinit();
    try std.testing.expect(std.mem.indexOf(u8, mg_no_sys_req.prompt_text, "Reasoning strength: 512.") != null);
    try std.testing.expect(std.mem.endsWith(u8, mg_no_sys_req.prompt_text, "# Valid recipients: \"self\", \"commentary\", \"user\".<|eot|><|start|>user<|message|>Hi<|eot|><|start|>assistant"));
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
    try std.testing.expectEqual(@as(i64, 262_144), m.get("max_output_tokens").?.integer);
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

    const templates = [_]ChatTemplate{ .mistral5, .chatml, .qwen4, .lfm3, .deepseek41, .muse_glimmer, .inkling2, .hy41 };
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
            .qwen4 => {
                try std.testing.expect(std.mem.startsWith(u8, oai_req.prompt_text, "<|im_start|>system\nReasoning effort is set to high.\n\n# Tools\n\nYou may call one or more functions to assist with the user query."));
                try std.testing.expect(std.mem.indexOf(u8, oai_req.prompt_text, "<tools>") != null);
                try std.testing.expect(std.mem.indexOf(u8, oai_req.prompt_text, "<function=bash>") != null);
                try std.testing.expect(std.mem.indexOf(u8, oai_req.prompt_text, "<|im_start|>tool\nLinux\n<|im_end|>\n") != null);
                try std.testing.expect(std.mem.endsWith(u8, oai_req.prompt_text, "<|im_start|>assistant\n<think>"));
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
            .hy41 => {
                try std.testing.expect(std.mem.indexOf(u8, oai_req.prompt_text, tool_calls_mod.hy_reasoning_mode ++ "reasoning_effort:high") != null);
                try std.testing.expect(std.mem.indexOf(u8, oai_req.prompt_text, tool_calls_mod.hy_toolcalls_open ++ tool_calls_mod.hy_toolcall_open ++ "bash") != null);
                try std.testing.expect(std.mem.indexOf(u8, oai_req.prompt_text, tool_calls_mod.hy_toolresponse_open ++ "Linux" ++ tool_calls_mod.hy_toolresponse_close) != null);
                try std.testing.expect(std.mem.endsWith(u8, oai_req.prompt_text, tool_calls_mod.hy_start ++ "assistant" ++ tool_calls_mod.hy_middle ++ tool_calls_mod.hy_think_open));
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
    // Parse every emitted SSE `data:` line as strict JSON (catches brace mismatches!).
    var lines = std.mem.splitScalar(u8, sse.items, '\n');
    var data_count: usize = 0;
    while (lines.next()) |line| {
        if (std.mem.startsWith(u8, line, "data: ")) {
            const p_ev = try std.json.parseFromSlice(std.json.Value, allocator, line["data: ".len..], .{});
            p_ev.deinit();
            data_count += 1;
        }
    }
    try std.testing.expectEqual(@as(usize, 3), data_count);

    // Muse Glimmer content-only assistant history inside a tool request must emit `to=user`.
    const muse_plain_hist =
        \\{"model":"muse","tools":[{"type":"function","function":{"name":"bash","parameters":{"type":"object"}}}],"messages":[{"role":"user","content":"hi"},{"role":"assistant","content":"Hello!"},{"role":"user","content":"run ls"}]}
    ;
    var muse_req = try parseApiRequestWithTemplate(allocator, "POST", "/v1/chat/completions", muse_plain_hist, "muse", .muse_glimmer);
    defer muse_req.deinit();
    try std.testing.expect(std.mem.indexOf(u8, muse_req.prompt_text, "Knowledge cutoff:") != null);
    try std.testing.expect(std.mem.indexOf(u8, muse_req.prompt_text, "Reasoning strength:") != null);
    try std.testing.expect(std.mem.indexOf(u8, muse_req.prompt_text, "\"bash\"") != null);
    try std.testing.expect(std.mem.indexOf(u8, muse_req.prompt_text, "# Valid recipients:") != null);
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

test "Commit 1 parity: stop sequences, parallel_tool_calls, cache hints, chatml reasoning_effort, Anthropic cache tokens, max_output_tokens" {
    const allocator = std.testing.allocator;

    // 1. OpenAI stop (string + array) & Anthropic stop_sequences.
    var stop_str = try parseApiRequestWithTemplate(allocator, "POST", "/v1/chat/completions", "{\"model\":\"q\",\"stop\":\"END\",\"messages\":[{\"role\":\"user\",\"content\":\"hi\"}]}", "q", .chatml);
    defer stop_str.deinit();
    try std.testing.expectEqual(@as(usize, 1), stop_str.stop_sequences.len);
    try std.testing.expectEqualStrings("END", stop_str.stop_sequences[0]);

    var stop_arr = try parseApiRequestWithTemplate(allocator, "POST", "/v1/chat/completions", "{\"model\":\"q\",\"stop\":[\"STOP\",\"###\"],\"parallel_tool_calls\":false,\"prompt_cache_key\":\"sess-1\",\"cache_control\":{\"type\":\"ephemeral\",\"ttl\":\"5m\"},\"reasoning_effort\":\"none\",\"messages\":[{\"role\":\"user\",\"content\":\"hi\"}]}", "q", .chatml);
    defer stop_arr.deinit();
    try std.testing.expectEqual(@as(usize, 2), stop_arr.stop_sequences.len);
    try std.testing.expectEqualStrings("STOP", stop_arr.stop_sequences[0]);
    try std.testing.expectEqualStrings("###", stop_arr.stop_sequences[1]);
    try std.testing.expect(!stop_arr.parallel_tool_calls);
    try std.testing.expectEqualStrings("sess-1", stop_arr.prompt_cache_key.?);
    try std.testing.expect(stop_arr.promptCacheKeyHash() != null);
    try std.testing.expectEqualStrings("ephemeral", stop_arr.cache_control.?.kind);
    try std.testing.expectEqualStrings("5m", stop_arr.cache_control.?.ttl.?);
    try std.testing.expectError(error.InvalidJsonBody, parseApiRequestWithTemplate(allocator, "POST", "/v1/messages", "{\"cache_control\":{\"type\":\"bogus\"},\"messages\":[]}", "q", .chatml));
    try std.testing.expectError(error.InvalidJsonBody, parseApiRequestWithTemplate(allocator, "POST", "/v1/responses", "{\"max_output_tokens\":0,\"input\":\"hi\"}", "q", .chatml));
    try std.testing.expectError(error.InvalidJsonBody, parseApiRequestWithTemplate(allocator, "POST", "/v1/responses", "{\"max_output_tokens\":-4,\"input\":\"hi\"}", "q", .chatml));
    try std.testing.expectError(error.InvalidJsonBody, parseApiRequestWithTemplate(allocator, "POST", "/v1/responses", "{\"max_output_tokens\":\"abc\",\"input\":\"hi\"}", "q", .chatml));
    try std.testing.expectError(error.InvalidJsonBody, parseApiRequestWithTemplate(allocator, "POST", "/v1/responses", "{\"max_output_tokens\":1.5,\"input\":\"hi\"}", "q", .chatml));
    try std.testing.expectEqual(ReasoningEffort.none, stop_arr.reasoning_effort.?);
    try std.testing.expect(std.mem.endsWith(u8, stop_arr.prompt_text, "<think></think>"));

    // ChatML reasoning_effort: high opens <think>.
    var chatml_high = try parseApiRequestWithTemplate(allocator, "POST", "/v1/chat/completions", "{\"model\":\"q\",\"reasoning_effort\":\"high\",\"messages\":[{\"role\":\"user\",\"content\":\"hi\"}]}", "q", .chatml);
    defer chatml_high.deinit();
    try std.testing.expectEqual(ReasoningEffort.high, chatml_high.reasoning_effort.?);
    try std.testing.expect(std.mem.endsWith(u8, chatml_high.prompt_text, "<think>"));

    // Invalid reasoning_effort / parallel_tool_calls / stop rejected.
    try std.testing.expectError(error.InvalidJsonBody, parseApiRequestWithTemplate(allocator, "POST", "/v1/chat/completions", "{\"reasoning_effort\":\"turbo\",\"messages\":[]}", "q", .chatml));
    try std.testing.expectError(error.InvalidJsonBody, parseApiRequestWithTemplate(allocator, "POST", "/v1/chat/completions", "{\"parallel_tool_calls\":\"no\",\"messages\":[]}", "q", .chatml));
    try std.testing.expectError(error.InvalidJsonBody, parseApiRequestWithTemplate(allocator, "POST", "/v1/messages", "{\"stop_sequences\":\"bad\",\"messages\":[]}", "q", .chatml));

    // Anthropic stop_sequences.
    var anth_stop = try parseApiRequestWithTemplate(allocator, "POST", "/v1/messages", "{\"model\":\"q\",\"stop_sequences\":[\"</done>\",\"WAIT\"],\"messages\":[{\"role\":\"user\",\"content\":\"hi\"}]}", "q", .chatml);
    defer anth_stop.deinit();
    try std.testing.expectEqual(@as(usize, 2), anth_stop.stop_sequences.len);
    try std.testing.expectEqualStrings("</done>", anth_stop.stop_sequences[0]);

    // 2. StopMatcher streaming holdback never leaks stop sequence.
    const seqs = [_][]const u8{"</STOP>"};
    var sm = StopMatcher.init(&seqs);
    defer sm.deinit(allocator);
    var p1 = try sm.push(allocator, "hello </ST");
    defer p1.deinit(allocator);
    try std.testing.expect(!p1.matched);
    try std.testing.expectEqualStrings("hello ", p1.emit);
    var p2 = try sm.push(allocator, "OP> trailing");
    defer p2.deinit(allocator);
    try std.testing.expect(p2.matched);
    try std.testing.expectEqualStrings("", p2.emit);
    // False-alarm partial prefix flushed on end.
    var sm2 = StopMatcher.init(&seqs);
    defer sm2.deinit(allocator);
    var q1 = try sm2.push(allocator, "hi </ST");
    defer q1.deinit(allocator);
    try std.testing.expectEqualStrings("hi ", q1.emit);
    var q2 = try sm2.flush(allocator);
    defer q2.deinit(allocator);
    try std.testing.expect(!q2.matched);
    try std.testing.expectEqualStrings("</ST", q2.emit);

    // 3. Anthropic cache_read_input_tokens / cache_creation_input_tokens (non-stream + SSE).
    const anth_json = try formatAnthropicMessageJsonWithCache(allocator, 42, "qwen4", "hi", 100, 12, 80, 20, "end_turn");
    defer allocator.free(anth_json);
    const parsed_anth = try std.json.parseFromSlice(std.json.Value, allocator, anth_json, .{});
    defer parsed_anth.deinit();
    const usage = parsed_anth.value.object.get("usage").?.object;
    try std.testing.expectEqual(@as(i64, 80), usage.get("cache_read_input_tokens").?.integer);
    try std.testing.expectEqual(@as(i64, 20), usage.get("cache_creation_input_tokens").?.integer);

    var anth_sse = std.ArrayList(u8).empty;
    defer anth_sse.deinit(allocator);
    try appendAnthropicSseMessageStartEscapedWithCache(allocator, &anth_sse, 42, "\"qwen4\"", 100, 80, 20);
    try appendAnthropicSseMessageEndWithCache(allocator, &anth_sse, 12, 80, 20, "end_turn");
    try std.testing.expect(std.mem.indexOf(u8, anth_sse.items, "\"cache_read_input_tokens\":80,\"cache_creation_input_tokens\":20") != null);

    // 4. /v1/models max_output_tokens falls back to DEFAULT_API_MAX_TOKENS only when max_model_len == 0.
    const m0 = try formatModelsJsonWithInfo(allocator, "tiny", 0, .{});
    defer allocator.free(m0);
    const p0 = try std.json.parseFromSlice(std.json.Value, allocator, m0, .{});
    defer p0.deinit();
    try std.testing.expectEqual(@as(i64, DEFAULT_API_MAX_TOKENS), p0.value.object.get("data").?.array.items[0].object.get("max_output_tokens").?.integer);
}

test "Commit 3: POST /v1/responses request translation, non-streaming JSON, and SSE events" {
    const allocator = std.testing.allocator;
    try std.testing.expectEqual(RouteKind.responses, matchRoute("POST", "/v1/responses"));
    try std.testing.expectEqual(RouteKind.cors_preflight, matchRoute("OPTIONS", "/v1/responses"));

    // String input + instructions + reasoning.effort + max_output_tokens + flat tool schema.
    const req_body =
        \\{"model":"qwen4","instructions":"Be terse.","input":"check os","max_output_tokens":256,"temperature":0.2,"stream":true,"reasoning":{"effort":"high"},"tools":[{"type":"function","name":"bash","description":"Run cmd","parameters":{"type":"object","properties":{"command":{"type":"string"}}}}]}
    ;
    var r1 = try parseApiRequestWithTemplate(allocator, "POST", "/v1/responses", req_body, "qwen4", .chatml);
    defer r1.deinit();
    try std.testing.expectEqual(RouteKind.responses, r1.route);
    try std.testing.expect(r1.sampling.stream);
    try std.testing.expectEqual(@as(u32, 256), r1.sampling.max_tokens);
    try std.testing.expect(r1.allow_native_tools);
    try std.testing.expectEqual(ReasoningEffort.high, r1.reasoning_effort.?);
    try std.testing.expect(std.mem.indexOf(u8, r1.prompt_text, "Be terse.") != null);
    try std.testing.expect(std.mem.indexOf(u8, r1.prompt_text, "check os") != null);
    try std.testing.expect(std.mem.indexOf(u8, r1.prompt_text, "<tools>") != null);
    try std.testing.expect(std.mem.endsWith(u8, r1.prompt_text, "<think>"));

    // Array input with input_text, function_call, function_call_output.
    const arr_body =
        \\{"model":"qwen4","input":[{"role":"user","content":[{"type":"input_text","text":"uname?"}]},{"type":"function_call","call_id":"fc1","name":"bash","arguments":"{\"command\":\"uname\"}"},{"type":"function_call_output","call_id":"fc1","output":"Linux"}],"text":{"format":{"type":"json_object"}}}
    ;
    var r2 = try parseApiRequestWithTemplate(allocator, "POST", "/v1/responses", arr_body, "qwen4", .chatml);
    defer r2.deinit();
    try std.testing.expect(std.mem.indexOf(u8, r2.prompt_text, "uname?") != null);
    try std.testing.expect(std.mem.indexOf(u8, r2.prompt_text, "<function=bash>") != null);
    try std.testing.expect(std.mem.indexOf(u8, r2.prompt_text, "<tool_response>") != null);
    try std.testing.expectEqual(grammar_mask.ConstraintKind.json_object, r2.response_format.kind);

    // Unsupported or malformed Responses text.format fails fast with InvalidJsonBody.
    var r_txt_ok = try parseApiRequestWithTemplate(allocator, "POST", "/v1/responses", "{\"model\":\"qwen4\",\"input\":\"hi\",\"text\":{\"format\":{\"type\":\"text\"}}}", "qwen4", .chatml);
    defer r_txt_ok.deinit();
    try std.testing.expectEqual(grammar_mask.ConstraintKind.none, r_txt_ok.response_format.kind);
    try std.testing.expectError(error.InvalidJsonBody, parseApiRequestWithTemplate(allocator, "POST", "/v1/responses", "{\"model\":\"qwen4\",\"input\":\"hi\",\"text\":{\"format\":{\"type\":\"xml\"}}}", "qwen4", .chatml));
    try std.testing.expectError(error.InvalidJsonBody, parseApiRequestWithTemplate(allocator, "POST", "/v1/responses", "{\"model\":\"qwen4\",\"input\":\"hi\",\"text\":{\"format\":{}}}", "qwen4", .chatml));
    try std.testing.expectError(error.InvalidJsonBody, parseApiRequestWithTemplate(allocator, "POST", "/v1/responses", "{\"model\":\"qwen4\",\"input\":\"hi\",\"text\":{\"format\":\"json_object\"}}", "qwen4", .chatml));
    try std.testing.expectError(error.InvalidJsonBody, parseApiRequestWithTemplate(allocator, "POST", "/v1/responses", "{\"model\":\"qwen4\",\"input\":\"hi\",\"text\":\"bad\"}", "qwen4", .chatml));

    // Non-streaming JSON output.
    const tc_id = try allocator.dupe(u8, "call_1");
    defer allocator.free(tc_id);
    const tc_name = try allocator.dupe(u8, "bash");
    defer allocator.free(tc_name);
    const tc_args = try allocator.dupe(u8, "{\"command\":\"pwd\"}");
    defer allocator.free(tc_args);
    const calls = [_]mistral5_tools.ToolCall{.{ .id = tc_id, .name = tc_name, .arguments = tc_args }};
    const resp_json = try formatResponsesJson(allocator, 5, "qwen4", "thinking", "Running.", &calls, 40, 12, 16);
    defer allocator.free(resp_json);
    const parsed = try std.json.parseFromSlice(std.json.Value, allocator, resp_json, .{});
    defer parsed.deinit();
    try std.testing.expectEqualStrings("resp_hix2_5", parsed.value.object.get("id").?.string);
    try std.testing.expectEqualStrings("response", parsed.value.object.get("object").?.string);
    try std.testing.expectEqualStrings("completed", parsed.value.object.get("status").?.string);
    const out_items = parsed.value.object.get("output").?.array.items;
    try std.testing.expectEqual(@as(usize, 3), out_items.len);
    try std.testing.expectEqualStrings("reasoning", out_items[0].object.get("type").?.string);
    try std.testing.expectEqualStrings("message", out_items[1].object.get("type").?.string);
    try std.testing.expectEqualStrings("function_call", out_items[2].object.get("type").?.string);
    try std.testing.expectEqual(@as(i64, 16), parsed.value.object.get("usage").?.object.get("input_tokens_details").?.object.get("cached_tokens").?.integer);

    // SSE event sequence.
    var sse = std.ArrayList(u8).empty;
    defer sse.deinit(allocator);
    try appendResponsesSseCreatedEscaped(allocator, &sse, 5, "\"qwen4\"", 0);
    try appendResponsesSseMessageItemAdded(allocator, &sse, 5, 0, 1);
    try appendResponsesSseContentPartAdded(allocator, &sse, 5, 0, 2);
    try appendResponsesSseTextDelta(allocator, &sse, 5, 0, "Hel", 3);
    try appendResponsesSseContentPartDone(allocator, &sse, 5, 0, "Hel", 4);
    try appendResponsesSseMessageItemDone(allocator, &sse, 5, 0, "Hel", 5);
    try appendResponsesSseOutputItemAdded(allocator, &sse, 5, 1, "call_1", "bash", 6);
    try appendResponsesSseFunctionArgsDelta(allocator, &sse, 5, 1, "{\"a\":1}", 7);
    try appendResponsesSseFunctionItemDone(allocator, &sse, 5, 1, "call_1", "bash", "{\"a\":1}", 8);
    try appendResponsesSseCompleted(allocator, &sse, 5, "qwen4", null, "Hel", &calls, 40, 12, 16, 9);
    try std.testing.expect(std.mem.indexOf(u8, sse.items, "\"type\":\"response.created\",\"sequence_number\":0") != null);
    try std.testing.expect(std.mem.indexOf(u8, sse.items, "\"type\":\"response.output_item.added\",\"sequence_number\":1") != null);
    try std.testing.expect(std.mem.indexOf(u8, sse.items, "\"type\":\"response.content_part.added\",\"sequence_number\":2") != null);
    try std.testing.expect(std.mem.indexOf(u8, sse.items, "\"type\":\"response.output_text.delta\",\"sequence_number\":3,\"item_id\":\"msg_hix2_5\"") != null);
    try std.testing.expect(std.mem.indexOf(u8, sse.items, "\"type\":\"response.content_part.done\",\"sequence_number\":4") != null);
    try std.testing.expect(std.mem.indexOf(u8, sse.items, "\"type\":\"response.output_item.done\",\"sequence_number\":5") != null);
    try std.testing.expect(std.mem.indexOf(u8, sse.items, "\"type\":\"response.function_call_arguments.delta\",\"sequence_number\":7") != null);
    try std.testing.expect(std.mem.indexOf(u8, sse.items, "\"type\":\"response.output_item.done\",\"sequence_number\":8") != null);
    try std.testing.expect(std.mem.indexOf(u8, sse.items, "\"type\":\"response.completed\",\"sequence_number\":9") != null);

    // Flat Responses named-function tool_choice shape `{"type":"function","name":"foo"}`.
    const flat_tc_body =
        \\{"model":"qwen4","input":"hi","tool_choice":{"type":"function","name":"bash"},"tools":[{"type":"function","name":"bash","parameters":{"type":"object"}}]}
    ;
    var r_flat = try parseApiRequestWithTemplate(allocator, "POST", "/v1/responses", flat_tc_body, "qwen4", .chatml);
    defer r_flat.deinit();
    try std.testing.expect(r_flat.hasDecodeConstraint());
    try std.testing.expectEqual(ToolChoiceConstraint.Mode.named, r_flat.tool_choice_constraint.mode);
    try std.testing.expectEqualStrings("bash", r_flat.tool_choice_constraint.tool_name.?);
    try std.testing.expect(std.mem.indexOf(u8, r_flat.prompt_text, "You must call the tool \"bash\".") != null);

    // Standalone reasoning items in /v1/responses input are omitted (never rendered as empty user turns).
    const rsn_body =
        \\{"model":"qwen4","input":[{"type":"reasoning","id":"rs_1","summary":[{"type":"summary_text","text":"think"}]},{"role":"user","content":"next"}]}
    ;
    var r_rsn = try parseApiRequestWithTemplate(allocator, "POST", "/v1/responses", rsn_body, "qwen4", .chatml);
    defer r_rsn.deinit();
    try std.testing.expect(std.mem.indexOf(u8, r_rsn.prompt_text, "<|im_start|>user\n<|im_end|>") == null);
    try std.testing.expect(std.mem.indexOf(u8, r_rsn.prompt_text, "next") != null);

    // Incomplete Responses JSON + SSE event on finish_reason="length".
    const inc_json = try formatResponsesJsonEx(allocator, 6, "qwen4", "length", null, "trunc", &.{}, 10, 100, 0);
    defer allocator.free(inc_json);
    const inc_p = try std.json.parseFromSlice(std.json.Value, allocator, inc_json, .{});
    defer inc_p.deinit();
    try std.testing.expectEqualStrings("incomplete", inc_p.value.object.get("status").?.string);
    try std.testing.expectEqualStrings("max_output_tokens", inc_p.value.object.get("incomplete_details").?.object.get("reason").?.string);

    var inc_sse = std.ArrayList(u8).empty;
    defer inc_sse.deinit(allocator);
    try appendResponsesSseCompletedEx(allocator, &inc_sse, 6, "qwen4", "length", null, "trunc", &.{}, null, 10, 100, 0, 4);
    try std.testing.expect(std.mem.indexOf(u8, inc_sse.items, "event: response.incomplete\n") != null);
    try std.testing.expect(std.mem.indexOf(u8, inc_sse.items, "\"sequence_number\":4") != null);
}

test "Commit 4: tool_choice constraints and buildDecodeConstraint produce active logit masks" {
    const allocator = std.testing.allocator;

    var req_req = try parseApiRequestWithTemplate(
        allocator,
        "POST",
        "/v1/chat/completions",
        "{\"model\":\"q\",\"tool_choice\":\"required\",\"tools\":[{\"type\":\"function\",\"function\":{\"name\":\"bash\",\"parameters\":{\"type\":\"object\"}}}],\"messages\":[{\"role\":\"user\",\"content\":\"ls\"}]}",
        "q",
        .chatml,
    );
    defer req_req.deinit();
    try std.testing.expect(req_req.hasDecodeConstraint());
    try std.testing.expectEqual(ToolChoiceConstraint.Mode.required, req_req.tool_choice_constraint.mode);
    try std.testing.expect(req_req.tool_choice_constraint.tool_name == null);

    var req_named = try parseApiRequestWithTemplate(
        allocator,
        "POST",
        "/v1/chat/completions",
        "{\"model\":\"q\",\"tool_choice\":{\"type\":\"function\",\"function\":{\"name\":\"edit\"}},\"tools\":[{\"type\":\"function\",\"function\":{\"name\":\"edit\",\"parameters\":{\"type\":\"object\"}}}],\"messages\":[{\"role\":\"user\",\"content\":\"fix\"}]}",
        "q",
        .chatml,
    );
    defer req_named.deinit();
    try std.testing.expect(req_named.hasDecodeConstraint());
    try std.testing.expectEqual(ToolChoiceConstraint.Mode.named, req_named.tool_choice_constraint.mode);
    try std.testing.expectEqualStrings("edit", req_named.tool_choice_constraint.tool_name.?);

    var req_schema = try parseApiRequestWithTemplate(
        allocator,
        "POST",
        "/v1/chat/completions",
        "{\"model\":\"q\",\"response_format\":{\"type\":\"json_schema\",\"json_schema\":{\"name\":\"out\",\"schema\":{\"type\":\"object\",\"required\":[\"ok\"],\"additionalProperties\":false,\"properties\":{\"ok\":{\"type\":\"boolean\"}}}}},\"messages\":[{\"role\":\"user\",\"content\":\"go\"}]}",
        "q",
        .chatml,
    );
    defer req_schema.deinit();
    try std.testing.expect(req_schema.hasDecodeConstraint());

    var dc = try buildDecodeConstraint(allocator, req_schema.response_format, 4, 2);
    defer dc.deinit();
    try std.testing.expect(dc.enabled);
    const vocab_tokens = [_][]const u8{ "{", "x", "}", "\"ok\"" };
    const vocab = grammar_mask.VocabTable{ .tokens = &vocab_tokens, .vocab_size = 4 };
    var logits = [_]f32{ 1.0, 2.0, 3.0, 4.0 };
    const allowed = try dc.applyToLogitsF32(vocab, &logits);
    try std.testing.expect(allowed >= 1);
    try std.testing.expect(std.math.isFinite(logits[0])); // `{` allowed at start of JSON object
    try std.testing.expect(!std.math.isFinite(logits[1])); // `x` masked out
}

test "chat_template_kwargs.enable_thinking parsing, precedence, and validation" {
    const alloc = std.testing.allocator;
    // Nested false on ChatML suppresses <think>
    {
        var req = try parseApiRequestWithTemplate(alloc, "POST", "/v1/chat/completions", "{\"model\":\"qwen\",\"messages\":[{\"role\":\"user\",\"content\":\"hi\"}],\"chat_template_kwargs\":{\"enable_thinking\":false}}", "qwen", .chatml);
        defer req.deinit();
        try std.testing.expectEqual(@as(?bool, false), req.enable_thinking);
        try std.testing.expect(std.mem.indexOf(u8, req.prompt_text, "<think></think>") != null);
    }
    // Nested true on ChatML enables <think>
    {
        var req = try parseApiRequestWithTemplate(alloc, "POST", "/v1/chat/completions", "{\"model\":\"qwen\",\"messages\":[{\"role\":\"user\",\"content\":\"hi\"}],\"chat_template_kwargs\":{\"enable_thinking\":true}}", "qwen", .chatml);
        defer req.deinit();
        try std.testing.expectEqual(@as(?bool, true), req.enable_thinking);
        try std.testing.expect(std.mem.indexOf(u8, req.prompt_text, "<think></think>") == null);
    }
    // Top-level enable_thinking takes precedence over nested chat_template_kwargs.enable_thinking
    {
        var req = try parseApiRequestWithTemplate(alloc, "POST", "/v1/chat/completions", "{\"model\":\"qwen\",\"enable_thinking\":true,\"chat_template_kwargs\":{\"enable_thinking\":false},\"messages\":[{\"role\":\"user\",\"content\":\"hi\"}]}", "qwen", .chatml);
        defer req.deinit();
        try std.testing.expectEqual(@as(?bool, true), req.enable_thinking);
    }
    // Nested works on /v1/responses as well
    {
        var req = try parseApiRequestWithTemplate(alloc, "POST", "/v1/responses", "{\"model\":\"qwen\",\"input\":\"hi\",\"chat_template_kwargs\":{\"enable_thinking\":false}}", "qwen", .chatml);
        defer req.deinit();
        try std.testing.expectEqual(@as(?bool, false), req.enable_thinking);
    }
    // Invalid types fail closed with InvalidJsonBody
    try std.testing.expectError(error.InvalidJsonBody, parseApiRequestWithTemplate(alloc, "POST", "/v1/chat/completions", "{\"chat_template_kwargs\":\"bad\",\"messages\":[]}", "qwen", .chatml));
    try std.testing.expectError(error.InvalidJsonBody, parseApiRequestWithTemplate(alloc, "POST", "/v1/chat/completions", "{\"chat_template_kwargs\":{\"enable_thinking\":\"no\"},\"messages\":[]}", "qwen", .chatml));
}

test "logprobs, top_logprobs, prompt_logprobs, echo, and token-id prompt parsing + validation" {
    const alloc = std.testing.allocator;
    // Exact QualityBench 0.3.0 /v1/completions logprobs request
    {
        const body = "{\"model\":\"q\",\"prompt\":[1,2,3,4],\"max_tokens\":1,\"temperature\":0,\"prompt_logprobs\":64,\"add_special_tokens\":false}";
        var req = try parseApiRequestWithTemplate(alloc, "POST", "/v1/completions", body, "q", .chatml);
        defer req.deinit();
        try std.testing.expect(req.prompt_token_ids != null);
        try std.testing.expectEqualSlices(u32, &.{ 1, 2, 3, 4 }, req.prompt_token_ids.?);
        try std.testing.expectEqual(@as(?bool, false), req.add_special_tokens);
        try std.testing.expectEqual(@as(?u16, 64), req.prompt_logprobs);
        try std.testing.expect(req.requestsLogprobs());
    }
    // Exact QualityBench /v1/chat/completions spec_parity request
    {
        const body = "{\"model\":\"q\",\"messages\":[{\"role\":\"user\",\"content\":\"hi\"}],\"max_tokens\":256,\"temperature\":0.0,\"logprobs\":true,\"top_logprobs\":5,\"seed\":608}";
        var req = try parseApiRequestWithTemplate(alloc, "POST", "/v1/chat/completions", body, "q", .chatml);
        defer req.deinit();
        try std.testing.expect(req.logprobs);
        try std.testing.expectEqual(@as(u16, 5), req.top_logprobs);
        try std.testing.expect(req.sampling.logprobs);
        try std.testing.expectEqual(@as(u16, 5), req.sampling.top_logprobs);
    }
    // Completions echo + int logprobs
    {
        const body = "{\"model\":\"q\",\"prompt\":\"hi\",\"logprobs\":3,\"echo\":true,\"prompt_logprobs\":true}";
        var req = try parseApiRequestWithTemplate(alloc, "POST", "/v1/completions", body, "q", .chatml);
        defer req.deinit();
        try std.testing.expect(req.logprobs);
        try std.testing.expectEqual(@as(u16, 3), req.top_logprobs);
        try std.testing.expectEqual(@as(?u16, 0), req.prompt_logprobs);
        try std.testing.expect(req.echo);
    }
    // Bounds & type rejections
    try std.testing.expectError(error.InvalidJsonBody, parseApiRequestWithTemplate(alloc, "POST", "/v1/chat/completions", "{\"logprobs\":\"yes\",\"messages\":[]}", "q", .chatml));
    try std.testing.expectError(error.InvalidJsonBody, parseApiRequestWithTemplate(alloc, "POST", "/v1/chat/completions", "{\"logprobs\":true,\"top_logprobs\":21,\"messages\":[]}", "q", .chatml));
    try std.testing.expectError(error.InvalidJsonBody, parseApiRequestWithTemplate(alloc, "POST", "/v1/chat/completions", "{\"top_logprobs\":5,\"messages\":[]}", "q", .chatml));
    try std.testing.expectError(error.InvalidJsonBody, parseApiRequestWithTemplate(alloc, "POST", "/v1/completions", "{\"prompt\":\"hi\",\"logprobs\":true}", "q", .chatml));
    try std.testing.expectError(error.InvalidJsonBody, parseApiRequestWithTemplate(alloc, "POST", "/v1/completions", "{\"prompt\":\"hi\",\"logprobs\":25}", "q", .chatml));
    try std.testing.expectError(error.InvalidJsonBody, parseApiRequestWithTemplate(alloc, "POST", "/v1/completions", "{\"prompt\":\"hi\",\"prompt_logprobs\":257}", "q", .chatml));
    try std.testing.expectError(error.InvalidJsonBody, parseApiRequestWithTemplate(alloc, "POST", "/v1/completions", "{\"prompt\":\"hi\",\"prompt_logprobs\":64,\"stream\":true}", "q", .chatml));
    try std.testing.expectError(error.InvalidJsonBody, parseApiRequestWithTemplate(alloc, "POST", "/v1/completions", "{\"prompt\":\"hi\",\"echo\":true,\"logprobs\":5,\"stream\":true}", "q", .chatml));
    try std.testing.expectError(error.InvalidJsonBody, parseApiRequestWithTemplate(alloc, "POST", "/v1/completions", "{\"prompt\":\"hi\",\"echo\":1}", "q", .chatml));
    try std.testing.expectError(error.InvalidJsonBody, parseApiRequestWithTemplate(alloc, "POST", "/v1/completions", "{\"prompt\":[1,-2,3]}", "q", .chatml));
}

test "prompt_logprobs and chat logprobs JSON serializers match QualityBench 0.3.0 schema" {
    const alloc = std.testing.allocator;
    try std.testing.expectEqual(@as(usize, 1), countUtf8CharsLossy("é"));
    try std.testing.expectEqual(@as(usize, 3), countUtf8CharsLossy("é€a"));
    try std.testing.expectEqual(@as(usize, 2), countUtf8CharsLossy(&.{ 0xff, 'a' }));
    {
        var lp_buf = std.ArrayList(u8).empty;
        defer lp_buf.deinit(alloc);
        try appendCompletionLogprobsJson(alloc, &lp_buf, &.{ null, null, null }, &.{ "é", "!", "x" });
        try std.testing.expect(std.mem.indexOf(u8, lp_buf.items, "\"text_offset\":[0,1,2]") != null);
    }
    const top_p1 = [_]DecodedTopLogprob{
        .{ .token_id = 10, .token = "hello", .logprob = -0.25, .rank = 1 },
        .{ .token_id = 11, .token = "world", .logprob = -1.5, .rank = 2 },
    };
    const pl = [_]?DecodedTokenLogprob{
        null,
        .{ .token_id = 99, .token = "!", .logprob = -4.25, .rank = 17, .top_logprobs = &top_p1 },
    };
    const body = try formatCompletionJsonWithLogprobs(alloc, 7, "q", "x", 2, 1, 0, "length", &pl, &.{ "a", "!" }, &pl);
    defer alloc.free(body);

    const parsed = try std.json.parseFromSlice(std.json.Value, alloc, body, .{});
    defer parsed.deinit();
    const ch = parsed.value.object.get("choices").?.array.items[0].object;
    const ppl_arr = ch.get("prompt_logprobs").?.array.items;
    try std.testing.expectEqual(@as(usize, 2), ppl_arr.len);
    try std.testing.expect(ppl_arr[0] == .null);
    const p1 = ppl_arr[1].object;
    // Target token 99 MUST be present even though rank 17 > top_k
    try std.testing.expectEqual(@as(i64, 17), p1.get("99").?.object.get("rank").?.integer);
    try std.testing.expectApproxEqAbs(@as(f64, -4.25), p1.get("99").?.object.get("logprob").?.float, 1e-5);
    try std.testing.expectEqual(@as(i64, 1), p1.get("10").?.object.get("rank").?.integer);
    try std.testing.expectEqualStrings("hello", p1.get("10").?.object.get("decoded_token").?.string);

    // Invalid UTF-8 bytes in token serialize cleanly as valid JSON
    const raw_tok = [_]u8{ 0xff, 'A' };
    const chat_lp = [_]DecodedTokenLogprob{
        .{ .token_id = 5, .token = &raw_tok, .logprob = -0.1, .rank = 1, .top_logprobs = &.{.{ .token_id = 5, .token = &raw_tok, .logprob = -0.1, .rank = 1 }} },
    };
    const cbody = try formatChatCompletionJsonWithReasoningAndLogprobs(alloc, 8, "q", "hi", null, &chat_lp, 3, 1, 0, "stop");
    defer alloc.free(cbody);
    const cparsed = try std.json.parseFromSlice(std.json.Value, alloc, cbody, .{});
    defer cparsed.deinit();
    const content = cparsed.value.object.get("choices").?.array.items[0].object.get("logprobs").?.object.get("content").?.array.items;
    try std.testing.expectEqual(@as(usize, 1), content.len);
    try std.testing.expectEqual(@as(i64, 255), content[0].object.get("bytes").?.array.items[0].integer);
    try std.testing.expectEqual(@as(i64, 'A'), content[0].object.get("bytes").?.array.items[1].integer);

    // Legacy completions top_logprobs must always include the sampled token even when absent from top_k
    {
        const alt_only = [_]DecodedTopLogprob{
            .{ .token_id = 10, .token = "hello", .logprob = -0.25, .rank = 1 },
        };
        const entries = [_]?DecodedTokenLogprob{
            .{ .token_id = 99, .token = "rare", .logprob = -9.5, .rank = 50, .top_logprobs = &alt_only },
        };
        var lp_buf = std.ArrayList(u8).empty;
        defer lp_buf.deinit(alloc);
        try appendCompletionLogprobsJson(alloc, &lp_buf, &entries, &.{"rare"});
        try std.testing.expect(std.mem.indexOf(u8, lp_buf.items, "\"hello\":-0.25,\"rare\":-9.5") != null);
    }
}

test "qwen4 official chat_template.jinja header, tool rendering, and effort mapping" {
    const alloc = std.testing.allocator;
    const body =
        \\{"model":"qwen4","enable_thinking":false,"tools":[{"type":"function","function":{"name":"math.factorial","description":"Compute factorial","parameters":{"type":"object","properties":{"number":{"type":"integer"}}}}}],"messages":[{"role":"system","content":"Be concise."},{"role":"user","content":"5!"}]}
    ;
    var req = try parseApiRequestWithTemplate(alloc, "POST", "/v1/chat/completions", body, "qwen4", .qwen4);
    defer req.deinit();
    try std.testing.expectEqual(@as(usize, 1), req.tool_schemas.len);
    try std.testing.expectEqual(tool_calls_mod.ParamSchemaType.integer, tool_calls_mod.lookupParamSchemaType(req.tool_schemas, "math.factorial", "number"));
    try std.testing.expect(std.mem.startsWith(u8, req.prompt_text, "<|im_start|>system\nReasoning effort is set to off.\n\n# Tools\n\nYou may call one or more functions to assist with the user query."));
    try std.testing.expect(std.mem.indexOf(u8, req.prompt_text, "<|im_end|>\n<|im_start|>system\nBe concise.<|im_end|>\n<|im_start|>user\n5!<|im_end|>\n<|im_start|>assistant\n<think></think>") != null);

    // enable_thinking=true with reasoning_effort=low -> effort=low + open <think>
    const body_low = "{\"model\":\"qwen4\",\"enable_thinking\":true,\"reasoning_effort\":\"low\",\"messages\":[{\"role\":\"user\",\"content\":\"hi\"}]}";
    var req_low = try parseApiRequestWithTemplate(alloc, "POST", "/v1/chat/completions", body_low, "qwen4", .qwen4);
    defer req_low.deinit();
    try std.testing.expectEqualStrings("<|im_start|>system\nReasoning effort is set to low.<|im_end|>\n<|im_start|>user\nhi<|im_end|>\n<|im_start|>assistant\n<think>", req_low.prompt_text);

    // default (unset) -> effort=high + open <think>
    const body_def = "{\"model\":\"qwen4\",\"messages\":[{\"role\":\"user\",\"content\":\"hi\"}]}";
    var req_def = try parseApiRequestWithTemplate(alloc, "POST", "/v1/chat/completions", body_def, "qwen4", .qwen4);
    defer req_def.deinit();
    try std.testing.expectEqualStrings("<|im_start|>system\nReasoning effort is set to high.<|im_end|>\n<|im_start|>user\nhi<|im_end|>\n<|im_start|>assistant\n<think>", req_def.prompt_text);
}

test "deepseek41 chat no-think history preserves the original prefix only when requested" {
    const t = std.testing;
    const opts = "\"chat_template_kwargs\":{\"enable_thinking\":false,\"preserve_no_think_history\":true}";
    const input = "{\"messages\":[{\"role\":\"user\",\"content\":\"Report\"}";
    const follow = ",{\"role\":\"user\",\"content\":\"Next\"}],";
    const answer = ",{\"role\":\"assistant\",\"content\":\"OK\"}";
    const method = "/v1/chat/completions";
    var initial = try parseApiRequestWithTemplate(t.allocator, "POST", method, input ++ "]," ++ opts ++ "}", "dsv41", .deepseek41);
    defer initial.deinit();
    var resumed = try parseApiRequestWithTemplate(t.allocator, "POST", method, input ++ answer ++ follow ++ opts ++ "}", "dsv41", .deepseek41);
    defer resumed.deinit();
    try t.expect(std.mem.startsWith(u8, resumed.prompt_text, initial.prompt_text));
    try t.expectEqualStrings("OK<｜end▁of▁sentence｜><｜User｜>Next<｜Assistant｜></think>", resumed.prompt_text[initial.prompt_text.len..]);

    for ([_]struct { body: []const u8, expected: []const u8 }{
        .{ .body = input ++ ",{\"role\":\"assistant\",\"content\":\"\"}" ++ follow ++ opts ++ "}", .expected = "" },
        .{ .body = input ++ ",{\"role\":\"assistant\",\"content\":\" </think>OK\"}" ++ follow ++ opts ++ "}", .expected = " </think>OK" },
        .{ .body = input ++ ",{\"role\":\"assistant\",\"content\":[{\"type\":\"text\",\"text\":\"OK\"}]}" ++ follow ++ opts ++ "}", .expected = "OK" },
        .{ .body = input ++ ",{\"role\":\"assistant\",\"content\":\"OK\",\"tool_calls\":[]}" ++ follow ++ opts ++ "}", .expected = "OK" },
        .{ .body = input ++ answer ++ follow ++ "\"enable_thinking\":false}", .expected = "OK" },
        .{ .body = input ++ answer ++ follow ++ "\"enable_thinking\":true," ++ opts ++ "}", .expected = "OK" },
        .{ .body = input ++ answer ++ follow ++ "\"chat_template_kwargs\":{\"preserve_no_think_history\":true}}", .expected = "OK" },
        .{ .body = input ++ ",{\"role\":\"assistant\",\"content\":\"</think>OK\"}" ++ follow ++ opts ++ "}", .expected = "</think>OK" },
        .{ .body = input ++ ",{\"role\":\"assistant\",\"content\":\"<think>X</think>OK\"}" ++ follow ++ opts ++ "}", .expected = "<think>X</think>OK" },
        .{ .body = input ++ ",{\"role\":\"assistant\",\"content\":\"OK\",\"reasoning_content\":\"X\"}" ++ follow ++ opts ++ "}", .expected = "<think>X</think>OK" },
    }) |case| {
        var request = try parseApiRequestWithTemplate(t.allocator, "POST", method, case.body, "dsv41", .deepseek41);
        defer request.deinit();
        const text = request.prompt_text;
        const left = std.mem.indexOf(u8, text, "<｜Assistant｜>").? + "<｜Assistant｜>".len;
        const right = std.mem.indexOf(u8, text, "<｜end▁of▁sentence｜>").?;
        try t.expectEqualStrings(case.expected, text[left..right]);
    }
    try t.expectError(error.InvalidJsonBody, parseApiRequestWithTemplate(t.allocator, "POST", method, input ++ "],\"chat_template_kwargs\":{\"preserve_no_think_history\":1}}", "dsv41", .deepseek41));
}

test "FITQ2 mixed tail yielding requires an explicit bool and is request local" {
    const before = util.env.fitq2_preset.active;
    defer util.env.fitq2_preset.active = before;
    util.env.fitq2_preset.active = .c4;
    const t = std.testing;
    for ([_][]const u8{
        \\{"prompt":"a","hix2_fitq2_yield_tail":true,"hix2_fitq2_prefix_kv_only":true,"hix2_fitq2_pf_overlap":true,"hix2_fitq2_pf_fences":true,"hix2_fitq2_pf_early":true,"hix2_fitq2_engram_cache":true,"hix2_fitq2_engram_parallel":true,"hix2_fitq2_engram_wide":true,"hix2_fitq2_engram_dual":true}
        ,
        \\{"prompt":"b"}
        ,
        \\{"prompt":"c","hix2_fitq2_yield_tail":"true","hix2_fitq2_prefix_kv_only":"true","hix2_fitq2_pf_overlap":"true","hix2_fitq2_pf_fences":"true","hix2_fitq2_pf_early":"true","hix2_fitq2_engram_cache":"true","hix2_fitq2_engram_parallel":"true","hix2_fitq2_engram_wide":"true","hix2_fitq2_engram_dual":"true"}
        ,
        \\{"prompt":"d","hix2_fitq2_yield_tail":false,"hix2_fitq2_prefix_kv_only":false,"hix2_fitq2_pf_overlap":false,"hix2_fitq2_pf_fences":false,"hix2_fitq2_pf_early":false,"hix2_fitq2_engram_cache":false,"hix2_fitq2_engram_parallel":false,"hix2_fitq2_engram_wide":false,"hix2_fitq2_engram_dual":false}
        ,
    }, 0..) |body, i| {
        var req = try parseApiRequestWithOpts(t.allocator, "POST", "/v1/completions", body, "model", .{});
        defer req.deinit();
        try t.expectEqual(i == 0, req.sampling.hix2_fitq2_yield_tail);
        try t.expectEqual(i == 0, req.sampling.hix2_fitq2_prefix_kv_only);
        try t.expectEqual(i == 0, req.sampling.hix2_fitq2_pf_overlap);
        try t.expectEqual(i == 0, req.sampling.hix2_fitq2_pf_fences);
        try t.expectEqual(i == 0, req.sampling.hix2_fitq2_pf_early);
        try t.expectEqual(i == 0, req.sampling.hix2_fitq2_engram_cache);
        try t.expectEqual(i == 0, req.sampling.hix2_fitq2_engram_parallel);
        try t.expectEqual(i == 0, req.sampling.hix2_fitq2_engram_wide);
        try t.expectEqual(i == 0, req.sampling.hix2_fitq2_engram_dual);
        try t.expect(!req.sampling.hix2_fitq2_mixed_budget and !req.sampling.hix2_fitq2_mixed_floor);
    }
}

test "FITQ2 mixed start accepts only bounded row counts per request" {
    const t = std.testing;
    const before = util.env.fitq2_preset.active;
    defer util.env.fitq2_preset.active = before;
    util.env.fitq2_preset.active = .c4;
    const expected = [_]u16{ 2048, 0, 0, 0, 0, 0, 0, 1664, 1024 };
    for ([_][]const u8{
        \\{"prompt":"a","hix2_fitq2_mixed_start":2048}
        ,
        \\{"prompt":"b"}
        ,
        \\{"prompt":"c","hix2_fitq2_mixed_start":1025}
        ,
        \\{"prompt":"d","hix2_fitq2_mixed_start":2176}
        ,
        \\{"prompt":"e","hix2_fitq2_mixed_start":896}
        ,
        \\{"prompt":"f","hix2_fitq2_mixed_start":"1536"}
        ,
        \\{"prompt":"g","hix2_fitq2_mixed_start":-128}
        ,
        \\{"prompt":"h","hix2_fitq2_mixed_start":1664}
        ,
        \\{"prompt":"i","hix2_fitq2_mixed_start":1024}
        ,
    }, expected) |body, want| {
        var req = try parseApiRequestWithOpts(t.allocator, "POST", "/v1/completions", body, "model", .{});
        defer req.deinit();
        try t.expectEqual(want, req.sampling.hix2_fitq2_mixed_start);
        try t.expect(!req.sampling.hix2_fitq2_mixed_budget and !req.sampling.hix2_fitq2_mixed_floor);
    }
}

test "V620 preset accepts fixed chunk YOCO with drafting disabled" {
    const t = std.testing;
    const preset = util.env.fitq2_preset;
    const before = preset.active;
    defer preset.active = before;
    preset.active = .c1;
    const body =
        \\{"messages":[{"role":"user","content":"test"}],"temperature":0,"hix2_draft_depth":0,
        \\ "hix2_fitq2_tail_cone":true,"hix2_fitq2_align_tail":false,
        \\ "hix2_fitq2_taper":false,"hix2_fitq2_wide_prefill":true}
    ;
    var req = try parseApiRequestWithTemplate(t.allocator, "POST", "/v1/chat/completions", body, "mistral5", .mistral5);
    defer req.deinit();
    const s = req.sampling;
    try t.expect(s.hix2_draft_depth == 0);
    try t.expect(s.hix2_fitq2_tail_cone and s.hix2_fitq2_wide_prefill);
    try t.expect(!s.hix2_fitq2_align_tail and !s.hix2_fitq2_taper);
}

test "V620 preset sets request defaults without changing user sampling" {
    var params = SamplingParams{ .temperature = 0.75, .seed = 17 };
    const preset = util.env.fitq2_preset;
    preset.requestDefaults(.c4, &params);
    try std.testing.expect(params.hix2_fitq2_joint and params.hix2_fitq2_draft_batch);
    try std.testing.expect(params.temperature == 0.75 and params.seed == 17);
    var one = SamplingParams{};
    preset.requestDefaults(.c1, &one);
    try std.testing.expect(one.hix2_fitq2_joint and one.hix2_fitq2_narrow_index);
    var two = SamplingParams{};
    preset.requestDefaults(.c2, &two);
    try std.testing.expect(two.hix2_fitq2_joint and two.hix2_fitq2_align_group);
}

test "D7 confidence parser accepts integer percentages with or without the TP4 preset" {
    const preset = util.env.fitq2_preset;
    const before = preset.active;
    defer preset.active = before;
    const url = "/v1/chat/completions";
    const api = parseApiRequestWithTemplate;
    const alloc = std.testing.allocator;
    const msg = "\"messages\":[{\"role\":\"user\",\"content\":\"Hi\"}]}";
    const field = "{\"hix2_d7_min_confidence\":";
    for ([_]preset.Mode{ .off, .c1 }) |mode| {
        preset.active = mode;
        var base = try api(alloc, "POST", url, "{" ++ msg, "mistral5", .mistral5);
        defer base.deinit();
        try std.testing.expectEqual(@as(u8, 0), base.sampling.hix2_d7_min_confidence);
        try std.testing.expect(!base.sampling.hix2_d7_ordered_pairs);
        const pairs = "{\"hix2_d7_ordered_pairs\":";
        var joint = try api(alloc, "POST", url, pairs ++ "true,\"hix2_d7_min_confidence\":20," ++ msg, "mistral5", .mistral5);
        defer joint.deinit();
        try std.testing.expect(joint.sampling.hix2_d7_ordered_pairs);
        try std.testing.expectEqual(@as(u8, 20), joint.sampling.hix2_d7_min_confidence);
        try std.testing.expectError(error.InvalidJsonBody, api(alloc, "POST", url, pairs ++ "1," ++ msg, "mistral5", .mistral5));
        var capped = try api(alloc, "POST", url, field ++ "20," ++ msg, "mistral5", .mistral5);
        defer capped.deinit();
        try std.testing.expectEqual(@as(u8, 20), capped.sampling.hix2_d7_min_confidence);
        inline for (.{ "101", "-1", "0.5", "true" }) |bad| {
            try std.testing.expectError(error.InvalidJsonBody, api(alloc, "POST", url, field ++ bad ++ "," ++ msg, "mistral5", .mistral5));
        }
    }
}

test "V620 preset normal requests, concurrency selection, opt-out and overrides" {
    const preset = util.env.fitq2_preset;
    const before = preset.active;
    defer preset.active = before;
    const alloc = std.testing.allocator;
    const url = "/v1/chat/completions";
    const api = parseApiRequestWithTemplate;
    const msg = "\"messages\":[{\"role\":\"user\",\"content\":\"Hi\"}]}";
    const body = "{\"hix2_tp4_case\":\"c1\"," ++ msg;
    var plain = try api(alloc, "POST", url, body, "mistral5", .mistral5);
    defer plain.deinit();
    try std.testing.expect(!plain.sampling.hix2_fitq2_narrow_index);
    preset.active = .c4;
    var group = try api(alloc, "POST", url, "{" ++ msg, "mistral5", .mistral5);
    defer group.deinit();
    try std.testing.expect(group.sampling.hix2_fitq2_joint and group.sampling.hix2_fitq2_score_floor == 40 and group.sampling.hix2_fitq2_limit_gate);
    var single = try api(alloc, "POST", url, body, "mistral5", .mistral5);
    defer single.deinit();
    try std.testing.expect(single.sampling.hix2_fitq2_narrow_index and single.sampling.hix2_fitq2_joint);
    var custom = try api(alloc, "POST", url, "{\"hix2_fitq2_joint\":false,\"temperature\":0.75,\"max_tokens\":13," ++ msg, "mistral5", .mistral5);
    defer custom.deinit();
    try std.testing.expect(!custom.sampling.hix2_fitq2_joint and custom.sampling.temperature == 0.75 and custom.sampling.max_tokens == 13);
    var off = try api(alloc, "POST", url, "{\"hix2_tp4_case\":\"off\"," ++ msg, "mistral5", .mistral5);
    defer off.deinit();
    try std.testing.expect(!off.sampling.hix2_fitq2_joint);
    try std.testing.expectError(error.InvalidJsonBody, api(alloc, "POST", url, "{\"hix2_tp4_case\":\"typo\"," ++ msg, "mistral5", .mistral5));
}

test "muse_glimmer multi-turn non-tool history emits to=user and honors reasoning_effort and enable_thinking" {
    const t = std.testing;
    const alloc = t.allocator;
    const mt_body =
        \\{"model":"muse-glimmer-1.5-30b","messages":[{"role":"user","content":"Q1"},{"role":"assistant","content":"A1"},{"role":"user","content":"Q2"}]}
    ;
    var mt = try parseApiRequestWithTemplate(alloc, "POST", "/v1/chat/completions", mt_body, "muse-glimmer-1.5-30b", .muse_glimmer);
    defer mt.deinit();
    try t.expect(std.mem.indexOf(u8, mt.prompt_text, "Reasoning strength: 512.") != null);
    try t.expect(std.mem.indexOf(u8, mt.prompt_text, "# Valid recipients: \"self\", \"commentary\", \"user\".") != null);
    try t.expect(std.mem.indexOf(u8, mt.prompt_text, "<|start|>assistant to=user<|message|>A1<|eot|>") != null);
    try t.expect(std.mem.indexOf(u8, mt.prompt_text, "<|start|>assistant<|message|>A1<|eot|>") == null);
    try t.expect(std.mem.endsWith(u8, mt.prompt_text, "<|start|>user<|message|>Q2<|eot|><|start|>assistant"));

    for ([_]struct { eff: []const u8, want: []const u8 }{
        .{ .eff = "low", .want = "Reasoning strength: 8." },
        .{ .eff = "medium", .want = "Reasoning strength: 32." },
        .{ .eff = "high", .want = "Reasoning strength: 256." },
        .{ .eff = "xhigh", .want = "Reasoning strength: 512." },
    }) |tc| {
        const body = try std.fmt.allocPrint(alloc, "{{\"model\":\"muse\",\"reasoning_effort\":\"{s}\",\"messages\":[{{\"role\":\"user\",\"content\":\"Hi\"}}]}}", .{tc.eff});
        defer alloc.free(body);
        var req = try parseApiRequestWithTemplate(alloc, "POST", "/v1/chat/completions", body, "muse", .muse_glimmer);
        defer req.deinit();
        try t.expect(std.mem.indexOf(u8, req.prompt_text, tc.want) != null);
        try t.expect(std.mem.endsWith(u8, req.prompt_text, "<|start|>assistant"));
    }

    const no_think = "{\"model\":\"muse\",\"enable_thinking\":false,\"messages\":[{\"role\":\"user\",\"content\":\"Hi\"}]}";
    var nt = try parseApiRequestWithTemplate(alloc, "POST", "/v1/chat/completions", no_think, "muse", .muse_glimmer);
    defer nt.deinit();
    try t.expect(std.mem.indexOf(u8, nt.prompt_text, "Reasoning strength: 8.") != null);
    try t.expect(std.mem.endsWith(u8, nt.prompt_text, "<|start|>assistant to=user<|message|>"));

    const empty_asst = "{\"model\":\"muse\",\"messages\":[{\"role\":\"user\",\"content\":\"Hi\"},{\"role\":\"assistant\",\"content\":\"\"},{\"role\":\"user\",\"content\":\"Next\"}]}";
    var ea = try parseApiRequestWithTemplate(alloc, "POST", "/v1/chat/completions", empty_asst, "muse", .muse_glimmer);
    defer ea.deinit();
    try t.expect(std.mem.indexOf(u8, ea.prompt_text, "<|start|>assistant to=user<|message|><|eot|>") != null);

    const resp_body = "{\"model\":\"muse\",\"input\":[{\"role\":\"user\",\"content\":\"Hi\"},{\"role\":\"assistant\",\"content\":\"Hello\"},{\"role\":\"user\",\"content\":\"Again\"}]}";
    var resp = try parseApiRequestWithTemplate(alloc, "POST", "/v1/responses", resp_body, "muse", .muse_glimmer);
    defer resp.deinit();
    try t.expect(std.mem.indexOf(u8, resp.prompt_text, "Reasoning strength: 512.") != null);
    try t.expect(std.mem.indexOf(u8, resp.prompt_text, "# Valid recipients: \"self\", \"commentary\", \"user\".") != null);
    try t.expect(std.mem.indexOf(u8, resp.prompt_text, "<|start|>assistant to=user<|message|>Hello<|eot|>") != null);
    try t.expect(std.mem.endsWith(u8, resp.prompt_text, "<|start|>user<|message|>Again<|eot|><|start|>assistant"));

    const resp_tools_body = "{\"model\":\"muse\",\"tools\":[{\"type\":\"function\",\"name\":\"search\",\"parameters\":{\"type\":\"object\"}}],\"input\":[{\"role\":\"user\",\"content\":\"Find it\"}]}";
    var resp_tools = try parseApiRequestWithTemplate(alloc, "POST", "/v1/responses", resp_tools_body, "muse", .muse_glimmer);
    defer resp_tools.deinit();
    try t.expect(std.mem.indexOf(u8, resp_tools.prompt_text, "Knowledge cutoff:") != null);
    try t.expect(std.mem.indexOf(u8, resp_tools.prompt_text, "Reasoning strength: 512.") != null);
    try t.expect(std.mem.indexOf(u8, resp_tools.prompt_text, "\"search\"") != null);
    try t.expect(std.mem.indexOf(u8, resp_tools.prompt_text, "# Valid recipients: \"self\", \"commentary\", \"search.*\", \"user\".") != null);
}
