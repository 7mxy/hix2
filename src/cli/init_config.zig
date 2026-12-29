//! `hix2 init-config`: generate ready-to-use OMP (`19.8.16`), Microsoft FreeHand (`0.1.6`),
//! `pi` (`0.84.2`), or OpenCode (`v2.4.4`) local provider configs pointing at a running
//! `hix2 serve` instance.
//!
//! Pure host utility: performs no GPU or network access and refuses to clobber existing
//! files under `--write` unless `--force` is explicitly provided.
const std = @import("std");
const builtin = @import("builtin");

const is_linux = builtin.os.tag == .linux;
const is_darwin = builtin.os.tag == .macos;
const linux = std.os.linux;

pub const DEFAULT_URL: []const u8 = "http://127.0.0.1:8000";
pub const DEFAULT_MODEL: []const u8 = "qwen4-35b-a3b";
pub const DEFAULT_SPOTLIGHT_MODEL: []const u8 = "ctxprune-small";
pub const PROVIDER_ID: []const u8 = "hix2-local";
pub const QWEN4_PROVIDER_ID: []const u8 = "hix2-qwen4";
pub const HY41_PROVIDER_ID: []const u8 = "hix2-hy41";
pub const DEFAULT_CONTEXT_WINDOW: usize = 262_144;
pub const DEFAULT_MAX_TOKENS: usize = 16_384;
pub const DEFAULT_COMPACTION_THRESHOLD: usize = 200_000;

pub const Target = enum {
    omp,
    freehand,
    pi,
    opencode,

    pub fn parse(raw: []const u8) ?Target {
        if (std.mem.eql(u8, raw, "omp")) return .omp;
        if (std.mem.eql(u8, raw, "freehand")) return .freehand;
        if (std.mem.eql(u8, raw, "pi")) return .pi;
        if (std.mem.eql(u8, raw, "opencode")) return .opencode;
        return null;
    }

    pub fn label(self: Target) []const u8 {
        return switch (self) {
            .omp => "omp",
            .freehand => "freehand",
            .pi => "pi",
            .opencode => "opencode",
        };
    }
};

pub const ModelProfile = enum {
    qwen4,
    hy41,

    pub fn parse(raw: []const u8) ?ModelProfile {
        if (std.mem.eql(u8, raw, "qwen4")) return .qwen4;
        if (std.mem.eql(u8, raw, "hy41")) return .hy41;
        return null;
    }

    pub fn label(self: ModelProfile) []const u8 {
        return switch (self) {
            .qwen4 => "qwen4",
            .hy41 => "hy41",
        };
    }
};

pub const Options = struct {
    target: Target,
    url: []const u8 = DEFAULT_URL,
    model: []const u8 = DEFAULT_MODEL,
    spotlight_url: ?[]const u8 = null,
    model_profile: ?ModelProfile = null,
    write: bool = false,
    force: bool = false,
};

fn splitFlagEq(arg: []const u8) struct { flag: []const u8, eq_val: ?[]const u8 } {
    if (std.mem.startsWith(u8, arg, "--")) {
        if (std.mem.indexOfScalar(u8, arg, '=')) |idx| {
            return .{ .flag = arg[0..idx], .eq_val = arg[idx + 1 ..] };
        }
    }
    return .{ .flag = arg, .eq_val = null };
}

fn containsIgnoreCase(haystack: []const u8, needle: []const u8) bool {
    if (needle.len == 0 or needle.len > haystack.len) return false;
    var i: usize = 0;
    while (i + needle.len <= haystack.len) : (i += 1) {
        if (std.ascii.eqlIgnoreCase(haystack[i .. i + needle.len], needle)) return true;
    }
    return false;
}

/// Resolves the effective model profile. Explicit `--model-profile` wins; otherwise a model
/// id mentioning `hy41` auto-enables the greedy-only `.hy41` guard and a model id mentioning
/// `qwen4` auto-enables the `.qwen4` profile (preserving `input: [text, image]`).
pub fn resolveEffectiveProfile(opts: Options) ?ModelProfile {
    if (opts.model_profile) |p| return p;
    if (containsIgnoreCase(opts.model, "hy41")) return .hy41;
    if (containsIgnoreCase(opts.model, "qwen4")) return .qwen4;
    return null;
}

fn providerIdForProfile(profile: ?ModelProfile) []const u8 {
    return switch (profile orelse return PROVIDER_ID) {
        .qwen4 => QWEN4_PROVIDER_ID,
        .hy41 => HY41_PROVIDER_ID,
    };
}

/// Parses `hix2 init-config` sub-arguments independently of `src/cli/args.zig`.
/// Supports `<omp|freehand|pi|opencode>`, `--url`, `--model`, `--spotlight-url`,
/// `--model-profile {qwen4,hy41}`, `--write`, and `--force`.
pub fn parseSubArgs(argv: []const []const u8, out: *std.Io.Writer) !Options {
    var target: ?Target = null;
    var url: []const u8 = DEFAULT_URL;
    var model: []const u8 = DEFAULT_MODEL;
    var spotlight_url: ?[]const u8 = null;
    var model_profile: ?ModelProfile = null;
    var write = false;
    var force = false;

    var i: usize = 0;
    while (i < argv.len) : (i += 1) {
        const arg = argv[i];
        const sp = splitFlagEq(arg);
        if (std.mem.eql(u8, sp.flag, "--url")) {
            url = if (sp.eq_val) |v| v else blk: {
                i += 1;
                if (i >= argv.len) {
                    try out.print("Error: --url requires a value\n", .{});
                    return error.InvalidArgs;
                }
                break :blk argv[i];
            };
        } else if (std.mem.eql(u8, sp.flag, "--model")) {
            model = if (sp.eq_val) |v| v else blk: {
                i += 1;
                if (i >= argv.len) {
                    try out.print("Error: --model requires a value\n", .{});
                    return error.InvalidArgs;
                }
                break :blk argv[i];
            };
        } else if (std.mem.eql(u8, sp.flag, "--spotlight-url")) {
            spotlight_url = if (sp.eq_val) |v| v else blk: {
                i += 1;
                if (i >= argv.len) {
                    try out.print("Error: --spotlight-url requires a value\n", .{});
                    return error.InvalidArgs;
                }
                break :blk argv[i];
            };
        } else if (std.mem.eql(u8, sp.flag, "--model-profile")) {
            const raw = if (sp.eq_val) |v| v else blk: {
                i += 1;
                if (i >= argv.len) {
                    try out.print("Error: --model-profile requires a value (qwen4 or hy41)\n", .{});
                    return error.InvalidArgs;
                }
                break :blk argv[i];
            };
            model_profile = ModelProfile.parse(raw) orelse {
                try out.print("Error: unknown --model-profile '{s}' (expected qwen4 or hy41)\n", .{raw});
                return error.InvalidArgs;
            };
        } else if (std.mem.eql(u8, sp.flag, "--write")) {
            if (sp.eq_val != null) return error.InvalidArgs;
            write = true;
        } else if (std.mem.eql(u8, sp.flag, "--force")) {
            if (sp.eq_val != null) return error.InvalidArgs;
            force = true;
        } else if (std.mem.startsWith(u8, arg, "-")) {
            try out.print("Unknown init-config option: {s}\n", .{arg});
            return error.InvalidArgs;
        } else if (target == null) {
            target = Target.parse(arg) orelse {
                try out.print("Error: unknown init-config target '{s}' (expected omp, freehand, pi, or opencode)\n", .{arg});
                return error.InvalidArgs;
            };
        } else {
            try out.print("Unexpected init-config argument: {s}\n", .{arg});
            return error.InvalidArgs;
        }
    }

    const opts = Options{
        .target = target orelse {
            try out.print("Error: 'hix2 init-config' requires <omp|freehand|pi|opencode>\n", .{});
            return error.InvalidArgs;
        },
        .url = url,
        .model = model,
        .spotlight_url = spotlight_url,
        .model_profile = model_profile,
        .write = write,
        .force = force,
    };
    try validateOptions(opts, out);
    return opts;
}

const ParsedUrl = struct {
    scheme: []const u8,
    host: []const u8,
    trimmed: []const u8,
};

fn hasControlChars(s: []const u8) bool {
    for (s) |c| {
        if (c < 0x20 or c == 0x7f) return true;
    }
    return false;
}

fn validateUrl(raw: []const u8, flag_name: []const u8, require_loopback_for_http: bool, out: *std.Io.Writer) !ParsedUrl {
    const trimmed = std.mem.trimEnd(u8, raw, "/");
    if (trimmed.len == 0 or hasControlChars(trimmed) or std.mem.indexOfAny(u8, trimmed, " \t?#") != null) {
        try out.print("Error: invalid {s} '{s}' (expected http(s) URL without whitespace, query, or fragment)\n", .{ flag_name, raw });
        return error.InvalidArgs;
    }
    const scheme_sep = std.mem.indexOf(u8, trimmed, "://") orelse {
        try out.print("Error: invalid {s} '{s}' (expected http:// or https:// scheme)\n", .{ flag_name, raw });
        return error.InvalidArgs;
    };
    const scheme = trimmed[0..scheme_sep];
    if (!std.ascii.eqlIgnoreCase(scheme, "http") and !std.ascii.eqlIgnoreCase(scheme, "https")) {
        try out.print("Error: invalid {s} '{s}' (only http:// and https:// are supported)\n", .{ flag_name, raw });
        return error.InvalidArgs;
    }
    const rest = trimmed[scheme_sep + 3 ..];
    const path_start = std.mem.indexOfScalar(u8, rest, '/') orelse rest.len;
    const authority = rest[0..path_start];
    if (authority.len == 0) {
        try out.print("Error: invalid {s} '{s}' (missing host)\n", .{ flag_name, raw });
        return error.InvalidArgs;
    }
    if (std.mem.indexOfScalar(u8, authority, '@') != null) {
        try out.print("Error: invalid {s} '{s}' (credentials in URL are not allowed)\n", .{ flag_name, raw });
        return error.InvalidArgs;
    }

    const host = if (authority[0] == '[') blk: {
        const close_idx = std.mem.indexOfScalar(u8, authority, ']') orelse {
            try out.print("Error: invalid {s} '{s}' (unterminated IPv6 host)\n", .{ flag_name, raw });
            return error.InvalidArgs;
        };
        break :blk authority[1..close_idx];
    } else blk: {
        const colon_idx = std.mem.indexOfScalar(u8, authority, ':') orelse authority.len;
        break :blk authority[0..colon_idx];
    };
    if (host.len == 0) {
        try out.print("Error: invalid {s} '{s}' (missing host)\n", .{ flag_name, raw });
        return error.InvalidArgs;
    }

    if (require_loopback_for_http and std.ascii.eqlIgnoreCase(scheme, "http")) {
        const is_loopback = std.mem.eql(u8, host, "127.0.0.1") or
            std.ascii.eqlIgnoreCase(host, "localhost") or
            std.mem.eql(u8, host, "::1");
        if (!is_loopback) {
            try out.print("Error: freehand requires https:// for non-loopback URLs (http:// allowed only on 127.0.0.1, localhost, or ::1): '{s}'\n", .{raw});
            return error.InvalidArgs;
        }
    }

    return .{ .scheme = scheme, .host = host, .trimmed = trimmed };
}

pub fn validateOptions(opts: Options, out: *std.Io.Writer) !void {
    if (opts.force and !opts.write) {
        try out.print("Error: --force requires --write\n", .{});
        return error.InvalidArgs;
    }
    _ = try validateUrl(opts.url, "--url", opts.target == .freehand, out);
    if (opts.model.len == 0 or hasControlChars(opts.model)) {
        try out.print("Error: invalid --model '{s}' (must be non-empty without control characters)\n", .{opts.model});
        return error.InvalidArgs;
    }
    if (opts.spotlight_url) |su| {
        if (opts.target == .freehand) {
            try out.print("Error: --spotlight-url is only valid for 'omp', 'pi', or 'opencode'\n", .{});
            return error.InvalidArgs;
        }
        _ = try validateUrl(su, "--spotlight-url", false, out);
    }
    if (opts.model_profile != null and opts.target == .freehand) {
        try out.print("Error: --model-profile is only valid for 'omp', 'pi', or 'opencode'\n", .{});
        return error.InvalidArgs;
    }
}

pub fn normalizeApiBase(allocator: std.mem.Allocator, raw: []const u8) ![]u8 {
    const trimmed = std.mem.trimEnd(u8, raw, "/");
    if (std.mem.endsWith(u8, trimmed, "/v1")) {
        return allocator.dupe(u8, trimmed);
    }
    return std.fmt.allocPrint(allocator, "{s}/v1", .{trimmed});
}

pub fn normalizeSpotlightUrl(allocator: std.mem.Allocator, raw: []const u8) ![]u8 {
    const trimmed = std.mem.trimEnd(u8, raw, "/");
    if (std.mem.endsWith(u8, trimmed, "/v1/spotlight")) {
        return allocator.dupe(u8, trimmed);
    }
    if (std.mem.endsWith(u8, trimmed, "/v1")) {
        return std.fmt.allocPrint(allocator, "{s}/spotlight", .{trimmed});
    }
    return std.fmt.allocPrint(allocator, "{s}/v1/spotlight", .{trimmed});
}

fn isSafeYamlBareScalar(s: []const u8) bool {
    if (s.len == 0) return false;
    if (s[0] == '-' or s[0] == ':' or s[0] == '.' or s[0] == ' ' or s[s.len - 1] == ' ') return false;
    if (std.ascii.eqlIgnoreCase(s, "true") or
        std.ascii.eqlIgnoreCase(s, "false") or
        std.ascii.eqlIgnoreCase(s, "null") or
        std.ascii.eqlIgnoreCase(s, "yes") or
        std.ascii.eqlIgnoreCase(s, "no") or
        std.ascii.eqlIgnoreCase(s, "on") or
        std.ascii.eqlIgnoreCase(s, "off") or
        std.mem.eql(u8, s, "~"))
    {
        return false;
    }
    for (s) |c| {
        const ok = std.ascii.isAlphanumeric(c) or c == '-' or c == '_' or c == '.' or c == '/' or c == ':';
        if (!ok) return false;
    }
    return true;
}

fn writeYamlScalar(w: *std.Io.Writer, s: []const u8) !void {
    if (isSafeYamlBareScalar(s)) {
        try w.writeAll(s);
        return;
    }
    try w.writeByte('"');
    for (s) |c| {
        switch (c) {
            '\\' => try w.writeAll("\\\\"),
            '"' => try w.writeAll("\\\""),
            '\n' => try w.writeAll("\\n"),
            '\r' => try w.writeAll("\\r"),
            '\t' => try w.writeAll("\\t"),
            else => try w.writeByte(c),
        }
    }
    try w.writeByte('"');
}

fn writeYamlQuoted(w: *std.Io.Writer, s: []const u8) !void {
    try w.writeByte('"');
    for (s) |c| {
        switch (c) {
            '\\' => try w.writeAll("\\\\"),
            '"' => try w.writeAll("\\\""),
            '\n' => try w.writeAll("\\n"),
            '\r' => try w.writeAll("\\r"),
            '\t' => try w.writeAll("\\t"),
            else => try w.writeByte(c),
        }
    }
    try w.writeByte('"');
}

fn writeJsonString(w: *std.Io.Writer, s: []const u8) !void {
    try std.json.Stringify.encodeJsonString(s, .{}, w);
}

pub fn renderOmpModelsYml(allocator: std.mem.Allocator, opts: Options) ![]u8 {
    const api_base = try normalizeApiBase(allocator, opts.url);
    defer allocator.free(api_base);

    const profile = resolveEffectiveProfile(opts);
    const provider_id = providerIdForProfile(profile);
    const display_name = switch (profile orelse .qwen4) {
        .qwen4 => if (profile == null)
            try std.fmt.allocPrint(allocator, "{s} (hix2)", .{opts.model})
        else
            try std.fmt.allocPrint(allocator, "{s} (hix2 FITQ2)", .{opts.model}),
        .hy41 => try std.fmt.allocPrint(allocator, "{s} (hix2 DFly2.1)", .{opts.model}),
    };
    defer allocator.free(display_name);

    var aw: std.Io.Writer.Allocating = .init(allocator);
    errdefer aw.deinit();
    const w = &aw.writer;
    try w.print(
        \\providers:
        \\  {s}:
        \\    baseUrl: 
    , .{provider_id});
    try writeYamlScalar(w, api_base);
    try w.writeAll(
        \\
        \\    api: openai-completions
        \\    apiKey: none
        \\    models:
        \\      - id: 
    );
    try writeYamlScalar(w, opts.model);
    try w.writeAll("\n        name: ");
    if (isSafeYamlBareScalar(display_name)) {
        try w.writeAll(display_name);
    } else {
        try writeYamlQuoted(w, display_name);
    }
    const input_spec: []const u8 = if (profile == .qwen4) "[text, image]" else "[text]";
    try w.print(
        \\
        \\        reasoning: true
        \\        input: {s}
        \\        contextWindow: {d}
        \\        maxTokens: {d}
        \\        cost: {{ input: 0, output: 0, cacheRead: 0, cacheWrite: 0 }}
        \\
    , .{ input_spec, DEFAULT_CONTEXT_WINDOW, DEFAULT_MAX_TOKENS });

    if (profile) |p| {
        if (p == .hy41) {
            try w.writeAll(
                \\        samplingParams:
                \\          temperature: 0
                \\          top_p: 1
                \\          top_k: 0
                \\
            );
        }
        try w.writeAll(
            \\        compat:
            \\          supportsDeveloperRole: true
            \\          supportsReasoningEffort: false
            \\          thinkingFormat: qwen
            \\          reasoningContentField: reasoning_content
            \\          requiresReasoningContentForToolCalls: false
            \\
        );
    }
    return aw.toOwnedSlice();
}

pub fn renderOmpConfigYml(allocator: std.mem.Allocator, opts: Options) ![]u8 {
    const profile = resolveEffectiveProfile(opts);
    const provider_id = providerIdForProfile(profile);
    const role_ref = try std.fmt.allocPrint(allocator, "{s}/{s}", .{ provider_id, opts.model });
    defer allocator.free(role_ref);

    var aw: std.Io.Writer.Allocating = .init(allocator);
    errdefer aw.deinit();
    const w = &aw.writer;
    try w.writeAll("modelRoles:\n  default: ");
    try writeYamlScalar(w, role_ref);
    try w.writeByte('\n');

    if (profile) |p| {
        if (p == .hy41) {
            try w.writeAll("\ntask:\n  maxConcurrency: 1\n");
        }
        try w.writeAll("\ncompaction:\n  modelThresholds:\n    ");
        try writeYamlScalar(w, role_ref);
        try w.print(": {d}\n", .{DEFAULT_COMPACTION_THRESHOLD});
    }

    if (opts.spotlight_url) |su| {
        const spot_url = try normalizeSpotlightUrl(allocator, su);
        defer allocator.free(spot_url);
        try w.writeAll("\nspotlight:\n  url: ");
        try writeYamlScalar(w, spot_url);
        try w.writeAll("\n  model: ");
        try writeYamlScalar(w, DEFAULT_SPOTLIGHT_MODEL);
        try w.writeByte('\n');
    }
    return aw.toOwnedSlice();
}

/// Renders `~/.pi/agent/models.json` matching live `pi 0.84.2` `model-config.d.ts` schema.
pub fn renderPiModelsJson(allocator: std.mem.Allocator, opts: Options) ![]u8 {
    const api_base = try normalizeApiBase(allocator, opts.url);
    defer allocator.free(api_base);

    const profile = resolveEffectiveProfile(opts) orelse .qwen4;
    const provider_id = providerIdForProfile(profile);
    const provider_name = if (profile == .hy41) "hix2 Hy4.1-Flash (local)" else "hix2 Qwen4 (local)";
    const model_name = try std.fmt.allocPrint(
        allocator,
        "{s} ({s})",
        .{ opts.model, if (profile == .hy41) "hix2 DFly2.1" else "hix2 FITQ2" },
    );
    defer allocator.free(model_name);

    var aw: std.Io.Writer.Allocating = .init(allocator);
    errdefer aw.deinit();
    const w = &aw.writer;

    try w.writeAll("{\n  \"providers\": {\n    ");
    try writeJsonString(w, provider_id);
    try w.writeAll(": {\n      \"name\": ");
    try writeJsonString(w, provider_name);
    try w.writeAll(",\n      \"baseUrl\": ");
    try writeJsonString(w, api_base);
    try w.writeAll(",\n      \"api\": \"openai-completions\",\n      \"apiKey\": \"none\",\n      \"models\": [\n        {\n          \"id\": ");
    try writeJsonString(w, opts.model);
    try w.writeAll(",\n          \"name\": ");
    try writeJsonString(w, model_name);
    try w.writeAll(",\n          \"reasoning\": true,\n          \"input\": ");
    try w.writeAll(if (profile == .hy41) "[\"text\"]" else "[\"text\", \"image\"]");
    try w.print(
        ",\n          \"contextWindow\": {d},\n          \"maxTokens\": {d},\n          \"cost\": {{\n            \"input\": 0,\n            \"output\": 0,\n            \"cacheRead\": 0,\n            \"cacheWrite\": 0\n          }}",
        .{ DEFAULT_CONTEXT_WINDOW, DEFAULT_MAX_TOKENS },
    );
    if (profile == .hy41) {
        try w.writeAll(",\n          \"samplingParams\": {\n            \"temperature\": 0,\n            \"top_p\": 1,\n            \"top_k\": 0\n          }");
    }
    try w.writeAll(",\n          \"compat\": {\n            \"supportsDeveloperRole\": true,\n            \"supportsReasoningEffort\": false,\n            \"supportsUsageInStreaming\": true,\n            \"maxTokensField\": \"max_tokens\",\n            \"thinkingFormat\": \"qwen\",\n            \"requiresReasoningContentOnAssistantMessages\": false\n          }\n        }\n      ]\n    }\n  }\n}\n");
    return aw.toOwnedSlice();
}

/// Renders `~/.config/opencode/opencode.json` matching live OpenCode `v2.4.4` config schema.
pub fn renderOpencodeConfigJson(allocator: std.mem.Allocator, opts: Options) ![]u8 {
    const api_base = try normalizeApiBase(allocator, opts.url);
    defer allocator.free(api_base);

    const profile = resolveEffectiveProfile(opts) orelse .qwen4;
    const provider_id = providerIdForProfile(profile);
    const provider_name = if (profile == .hy41) "hix2 Hy4.1-Flash (local)" else "hix2 Qwen4 (local)";
    const model_ref = try std.fmt.allocPrint(allocator, "{s}/{s}", .{ provider_id, opts.model });
    defer allocator.free(model_ref);
    const model_name = try std.fmt.allocPrint(
        allocator,
        "{s} ({s})",
        .{ opts.model, if (profile == .hy41) "hix2 DFly2.1" else "hix2 FITQ2" },
    );
    defer allocator.free(model_name);

    var aw: std.Io.Writer.Allocating = .init(allocator);
    errdefer aw.deinit();
    const w = &aw.writer;

    try w.writeAll("{\n  \"$schema\": \"https://opencode.ai/v2/config.json\",\n  \"model\": ");
    try writeJsonString(w, model_ref);
    try w.writeAll(",\n  \"providers\": {\n    ");
    try writeJsonString(w, provider_id);
    try w.writeAll(": {\n      \"name\": ");
    try writeJsonString(w, provider_name);
    try w.writeAll(",\n      \"settings\": {\n        \"baseURL\": ");
    try writeJsonString(w, api_base);
    try w.writeAll(",\n        \"apiKey\": \"none\"\n      },\n      \"models\": {\n        ");
    try writeJsonString(w, opts.model);
    try w.writeAll(": {\n          \"name\": ");
    try writeJsonString(w, model_name);
    try w.print(
        ",\n          \"limit\": {{\n            \"context\": {d},\n            \"output\": {d}\n          }}",
        .{ DEFAULT_CONTEXT_WINDOW, DEFAULT_MAX_TOKENS },
    );
    if (profile == .hy41) {
        try w.writeAll(",\n          \"options\": {\n            \"temperature\": 0,\n            \"top_p\": 1,\n            \"top_k\": 0\n          }");
    }
    try w.writeAll(",\n          \"capabilities\": {\n            \"reasoning\": {\n              \"supported\": true,\n              \"toggle\": false\n            }\n          }\n        }\n      }\n    }\n  }\n}\n");
    return aw.toOwnedSlice();
}

/// Renders sibling `hix2-spotlight.config.json` consumed by `pi` and OpenCode Spotlight plugins.
pub fn renderSpotlightConfigJson(allocator: std.mem.Allocator, raw_spotlight_url: []const u8) ![]u8 {
    const spot_url = try normalizeSpotlightUrl(allocator, raw_spotlight_url);
    defer allocator.free(spot_url);

    var aw: std.Io.Writer.Allocating = .init(allocator);
    errdefer aw.deinit();
    const w = &aw.writer;

    try w.writeAll("{\n  \"url\": ");
    try writeJsonString(w, spot_url);
    try w.writeAll(",\n  \"model\": ");
    try writeJsonString(w, DEFAULT_SPOTLIGHT_MODEL);
    try w.writeAll("\n}\n");
    return aw.toOwnedSlice();
}

/// Renders `~/.freehand/config.json` matching `freehand 0.1.6` named connection schema:
/// flat active-connection keys alongside `connections.<id>` with `auth: "none"`.
pub fn renderFreehandConfigJson(allocator: std.mem.Allocator, opts: Options) ![]u8 {
    const api_base = try normalizeApiBase(allocator, opts.url);
    defer allocator.free(api_base);

    var aw: std.Io.Writer.Allocating = .init(allocator);
    errdefer aw.deinit();
    const w = &aw.writer;

    try w.writeAll("{\n  \"active_connection\": ");
    try writeJsonString(w, PROVIDER_ID);
    try w.writeAll(",\n  \"provider\": \"openai-chat\",\n  \"api_base\": ");
    try writeJsonString(w, api_base);
    try w.writeAll(",\n  \"model\": ");
    try writeJsonString(w, opts.model);
    try w.writeAll(",\n  \"auth\": \"none\",\n  \"connections\": {\n    ");
    try writeJsonString(w, PROVIDER_ID);
    try w.writeAll(": {\n      \"name\": \"hix2 local\",\n      \"config\": {\n        \"provider\": \"openai-chat\",\n        \"api_base\": ");
    try writeJsonString(w, api_base);
    try w.writeAll(",\n        \"model\": ");
    try writeJsonString(w, opts.model);
    try w.writeAll(",\n        \"auth\": \"none\"\n      }\n    }\n  }\n}\n");
    return aw.toOwnedSlice();
}

var tmp_seq: std.atomic.Value(u32) = .init(0);

fn renameNoReplacePaths(old_z: [*:0]const u8, new_z: [*:0]const u8) error{ FileAlreadyExists, RenameFailed }!void {
    if (comptime is_linux) {
        const at_fdcwd: linux.fd_t = -100;
        const e = linux.errno(linux.renameat2(at_fdcwd, old_z, at_fdcwd, new_z, .{ .NOREPLACE = true }));
        if (e == .SUCCESS) return;
        if (e == .EXIST) return error.FileAlreadyExists;
        return error.RenameFailed;
    } else if (comptime is_darwin) {
        const at_fdcwd: c_int = -2;
        if (std.c.renameatx_np(at_fdcwd, old_z, at_fdcwd, new_z, .{ .EXCL = true }) == 0) return;
        const err = std.posix.errno(-1);
        if (err == .EXIST) return error.FileAlreadyExists;
        return error.RenameFailed;
    } else {
        return error.RenameFailed;
    }
}

fn renameReplacePaths(old_z: [*:0]const u8, new_z: [*:0]const u8) error{RenameFailed}!void {
    if (comptime is_linux) {
        if (linux.errno(linux.rename(old_z, new_z)) != .SUCCESS) return error.RenameFailed;
    } else {
        if (std.c.rename(old_z, new_z) != 0) return error.RenameFailed;
    }
}

fn unlinkPath(path_z: [*:0]const u8) void {
    if (comptime is_linux) {
        _ = linux.unlink(path_z);
    } else {
        _ = std.c.unlink(path_z);
    }
}

fn fileExists(io: std.Io, path: []const u8) bool {
    _ = std.Io.Dir.cwd().statFile(io, path, .{}) catch return false;
    return true;
}

fn writeFileAtomic(allocator: std.mem.Allocator, io: std.Io, path: []const u8, data: []const u8, force: bool, out: *std.Io.Writer) !void {
    const parent = std.fs.path.dirname(path) orelse ".";
    try std.Io.Dir.cwd().createDirPath(io, parent);

    const pid: u32 = if (comptime is_linux) @intCast(linux.getpid()) else @intCast(std.c.getpid());
    const seq = tmp_seq.fetchAdd(1, .monotonic);
    const tmp_path = try std.fmt.allocPrint(allocator, "{s}.tmp.{d}.{d}", .{ path, pid, seq });
    defer allocator.free(tmp_path);

    const tmp_z = try std.fmt.allocPrintSentinel(allocator, "{s}", .{tmp_path}, 0);
    defer allocator.free(tmp_z);
    const dst_z = try std.fmt.allocPrintSentinel(allocator, "{s}", .{path}, 0);
    defer allocator.free(dst_z);

    const fd = blk: {
        if (comptime is_linux) {
            const flags: linux.O = .{ .ACCMODE = .WRONLY, .CREAT = true, .EXCL = true };
            const rc = linux.open(tmp_z.ptr, flags, 0o600);
            if (linux.errno(rc) != .SUCCESS) return error.TempCreateFailed;
            break :blk @as(linux.fd_t, @intCast(rc));
        } else {
            const flags: std.c.O = .{ .ACCMODE = .WRONLY, .CREAT = true, .EXCL = true };
            const rc = std.c.open(tmp_z.ptr, flags, @as(std.c.mode_t, 0o600));
            if (rc < 0) return error.TempCreateFailed;
            break :blk rc;
        }
    };

    var unlinked = false;
    errdefer if (!unlinked) unlinkPath(tmp_z.ptr);

    var write_ok = false;
    {
        defer {
            if (comptime is_linux) {
                _ = linux.close(fd);
            } else {
                _ = std.c.close(fd);
            }
        }
        var written: usize = 0;
        while (written < data.len) {
            if (comptime is_linux) {
                const rc = linux.write(fd, data[written..].ptr, data.len - written);
                const e = linux.errno(rc);
                if (e == .INTR) continue;
                if (e != .SUCCESS or rc == 0) return error.WriteFailed;
                written += rc;
            } else {
                const rc = std.c.write(fd, data[written..].ptr, data.len - written);
                if (rc < 0) {
                    if (std.posix.errno(rc) == .INTR) continue;
                    return error.WriteFailed;
                }
                if (rc == 0) return error.WriteFailed;
                written += @intCast(rc);
            }
        }
        if (comptime is_linux) {
            if (linux.errno(linux.fsync(fd)) != .SUCCESS) return error.WriteFailed;
        } else {
            if (std.c.fsync(fd) != 0) return error.WriteFailed;
        }
        write_ok = true;
    }
    if (!write_ok) return error.WriteFailed;

    if (force) {
        try renameReplacePaths(tmp_z.ptr, dst_z.ptr);
        unlinked = true;
    } else {
        renameNoReplacePaths(tmp_z.ptr, dst_z.ptr) catch |err| {
            if (err == error.FileAlreadyExists) {
                try out.print("Error: refusing to overwrite existing file '{s}' (pass --force to overwrite)\n", .{path});
            }
            return err;
        };
        unlinked = true;
    }
}

const OutputFile = struct {
    path: []const u8,
    content: []const u8,
};

pub fn runWithHome(allocator: std.mem.Allocator, io: std.Io, home_dir: []const u8, opts: Options, out: *std.Io.Writer) !void {
    try validateOptions(opts, out);

    switch (opts.target) {
        .omp => {
            const models_yml = try renderOmpModelsYml(allocator, opts);
            defer allocator.free(models_yml);
            const config_yml = try renderOmpConfigYml(allocator, opts);
            defer allocator.free(config_yml);

            if (!opts.write) {
                try out.print("# ~/.omp/agent/models.yml\n{s}\n# ~/.omp/agent/config.yml\n{s}", .{ models_yml, config_yml });
                try out.flush();
                return;
            }

            if (home_dir.len == 0) {
                try out.print("Error: HOME environment variable is not set (required for --write)\n", .{});
                return error.InvalidArgs;
            }
            const base = std.mem.trimEnd(u8, home_dir, "/");
            const models_path = try std.fmt.allocPrint(allocator, "{s}/.omp/agent/models.yml", .{base});
            defer allocator.free(models_path);
            const config_path = try std.fmt.allocPrint(allocator, "{s}/.omp/agent/config.yml", .{base});
            defer allocator.free(config_path);

            const files = [_]OutputFile{
                .{ .path = models_path, .content = models_yml },
                .{ .path = config_path, .content = config_yml },
            };
            if (!opts.force) {
                for (files) |f| {
                    if (fileExists(io, f.path)) {
                        try out.print("Error: refusing to overwrite existing file '{s}' (pass --force to overwrite)\n", .{f.path});
                        return error.FileAlreadyExists;
                    }
                }
            }
            for (files) |f| {
                try writeFileAtomic(allocator, io, f.path, f.content, opts.force, out);
                try out.print("[wrote] {s}\n", .{f.path});
            }
            try out.flush();
        },
        .freehand => {
            const cfg_json = try renderFreehandConfigJson(allocator, opts);
            defer allocator.free(cfg_json);

            if (!opts.write) {
                try out.writeAll(cfg_json);
                try out.flush();
                return;
            }

            if (home_dir.len == 0) {
                try out.print("Error: HOME environment variable is not set (required for --write)\n", .{});
                return error.InvalidArgs;
            }
            const base = std.mem.trimEnd(u8, home_dir, "/");
            const cfg_path = try std.fmt.allocPrint(allocator, "{s}/.freehand/config.json", .{base});
            defer allocator.free(cfg_path);

            if (!opts.force and fileExists(io, cfg_path)) {
                try out.print("Error: refusing to overwrite existing file '{s}' (pass --force to overwrite)\n", .{cfg_path});
                return error.FileAlreadyExists;
            }
            try writeFileAtomic(allocator, io, cfg_path, cfg_json, opts.force, out);
            try out.print("[wrote] {s}\n", .{cfg_path});
            try out.flush();
        },
        .pi => {
            const cfg_json = try renderPiModelsJson(allocator, opts);
            defer allocator.free(cfg_json);
            const spot_json = if (opts.spotlight_url) |su|
                try renderSpotlightConfigJson(allocator, su)
            else
                null;
            defer if (spot_json) |sj| allocator.free(sj);

            if (!opts.write) {
                if (spot_json) |sj| {
                    try out.print("# ~/.pi/agent/models.json\n{s}\n# ~/.pi/agent/extensions/hix2-spotlight.config.json\n{s}", .{ cfg_json, sj });
                } else {
                    try out.writeAll(cfg_json);
                }
                try out.flush();
                return;
            }

            if (home_dir.len == 0) {
                try out.print("Error: HOME environment variable is not set (required for --write)\n", .{});
                return error.InvalidArgs;
            }
            const base = std.mem.trimEnd(u8, home_dir, "/");
            const cfg_path = try std.fmt.allocPrint(allocator, "{s}/.pi/agent/models.json", .{base});
            defer allocator.free(cfg_path);
            const spot_path = if (spot_json != null)
                try std.fmt.allocPrint(allocator, "{s}/.pi/agent/extensions/hix2-spotlight.config.json", .{base})
            else
                null;
            defer if (spot_path) |sp| allocator.free(sp);

            if (!opts.force) {
                if (fileExists(io, cfg_path)) {
                    try out.print("Error: refusing to overwrite existing file '{s}' (pass --force to overwrite)\n", .{cfg_path});
                    return error.FileAlreadyExists;
                }
                if (spot_path) |sp| {
                    if (fileExists(io, sp)) {
                        try out.print("Error: refusing to overwrite existing file '{s}' (pass --force to overwrite)\n", .{sp});
                        return error.FileAlreadyExists;
                    }
                }
            }
            try writeFileAtomic(allocator, io, cfg_path, cfg_json, opts.force, out);
            try out.print("[wrote] {s}\n", .{cfg_path});
            if (spot_json) |sj| {
                const sp = spot_path.?;
                try writeFileAtomic(allocator, io, sp, sj, opts.force, out);
                try out.print("[wrote] {s}\n", .{sp});
                try out.print("[note] copy adapters/pi/spotlight-extension.ts to ~/.pi/agent/extensions/hix2-spotlight.ts\n", .{});
            }
            try out.flush();
        },
        .opencode => {
            const cfg_json = try renderOpencodeConfigJson(allocator, opts);
            defer allocator.free(cfg_json);
            const spot_json = if (opts.spotlight_url) |su|
                try renderSpotlightConfigJson(allocator, su)
            else
                null;
            defer if (spot_json) |sj| allocator.free(sj);

            if (!opts.write) {
                if (spot_json) |sj| {
                    try out.print("# ~/.config/opencode/opencode.json\n{s}\n# ~/.config/opencode/plugins/hix2-spotlight.config.json\n{s}", .{ cfg_json, sj });
                } else {
                    try out.writeAll(cfg_json);
                }
                try out.flush();
                return;
            }

            if (home_dir.len == 0) {
                try out.print("Error: HOME environment variable is not set (required for --write)\n", .{});
                return error.InvalidArgs;
            }
            const base = std.mem.trimEnd(u8, home_dir, "/");
            const cfg_path = try std.fmt.allocPrint(allocator, "{s}/.config/opencode/opencode.json", .{base});
            defer allocator.free(cfg_path);
            const spot_path = if (spot_json != null)
                try std.fmt.allocPrint(allocator, "{s}/.config/opencode/plugins/hix2-spotlight.config.json", .{base})
            else
                null;
            defer if (spot_path) |sp| allocator.free(sp);

            if (!opts.force) {
                if (fileExists(io, cfg_path)) {
                    try out.print("Error: refusing to overwrite existing file '{s}' (pass --force to overwrite)\n", .{cfg_path});
                    return error.FileAlreadyExists;
                }
                if (spot_path) |sp| {
                    if (fileExists(io, sp)) {
                        try out.print("Error: refusing to overwrite existing file '{s}' (pass --force to overwrite)\n", .{sp});
                        return error.FileAlreadyExists;
                    }
                }
            }
            try writeFileAtomic(allocator, io, cfg_path, cfg_json, opts.force, out);
            try out.print("[wrote] {s}\n", .{cfg_path});
            if (spot_json) |sj| {
                const sp = spot_path.?;
                try writeFileAtomic(allocator, io, sp, sj, opts.force, out);
                try out.print("[wrote] {s}\n", .{sp});
                try out.print("[note] copy adapters/opencode/spotlight-plugin.ts to ~/.config/opencode/plugins/hix2-spotlight.ts\n", .{});
            }
            try out.flush();
        },
    }
}

pub fn run(allocator: std.mem.Allocator, io: std.Io, home_dir: ?[]const u8, opts: Options, out: *std.Io.Writer) !void {
    return runWithHome(allocator, io, home_dir orelse "", opts, out);
}

// ===========================================================================
// Host Unit Tests
// ===========================================================================

test "URL normalization handles trailing slashes and /v1 suffixes" {
    const a = std.testing.allocator;

    const api1 = try normalizeApiBase(a, "http://127.0.0.1:8000");
    defer a.free(api1);
    try std.testing.expectEqualStrings("http://127.0.0.1:8000/v1", api1);

    const api2 = try normalizeApiBase(a, "http://127.0.0.1:8000/");
    defer a.free(api2);
    try std.testing.expectEqualStrings("http://127.0.0.1:8000/v1", api2);

    const api3 = try normalizeApiBase(a, "http://127.0.0.1:8000/v1/");
    defer a.free(api3);
    try std.testing.expectEqualStrings("http://127.0.0.1:8000/v1", api3);

    const s1 = try normalizeSpotlightUrl(a, "http://127.0.0.1:8001");
    defer a.free(s1);
    try std.testing.expectEqualStrings("http://127.0.0.1:8001/v1/spotlight", s1);

    const s2 = try normalizeSpotlightUrl(a, "http://127.0.0.1:8001/v1/");
    defer a.free(s2);
    try std.testing.expectEqualStrings("http://127.0.0.1:8001/v1/spotlight", s2);

    const s3 = try normalizeSpotlightUrl(a, "http://127.0.0.1:8001/v1/spotlight/");
    defer a.free(s3);
    try std.testing.expectEqualStrings("http://127.0.0.1:8001/v1/spotlight", s3);
}

test "validateOptions enforces freehand loopback HTTP rule, scheme, and flags" {
    var buf: [512]u8 = undefined;
    var w = std.Io.Writer.fixed(&buf);

    try validateOptions(.{ .target = .omp, .url = "http://192.168.1.84:8000", .spotlight_url = "http://127.0.0.1:8001" }, &w);
    try validateOptions(.{ .target = .freehand, .url = "http://127.0.0.1:8000" }, &w);
    try validateOptions(.{ .target = .freehand, .url = "http://localhost:8000" }, &w);
    try validateOptions(.{ .target = .freehand, .url = "http://[::1]:8000" }, &w);
    try validateOptions(.{ .target = .freehand, .url = "https://llm.example.com/v1" }, &w);

    w = std.Io.Writer.fixed(&buf);
    try std.testing.expectError(error.InvalidArgs, validateOptions(.{ .target = .freehand, .url = "http://192.168.1.84:8000" }, &w));
    w = std.Io.Writer.fixed(&buf);
    try std.testing.expectError(error.InvalidArgs, validateOptions(.{ .target = .freehand, .url = "http://127.0.0.1:8000", .spotlight_url = "http://127.0.0.1:8001" }, &w));
    w = std.Io.Writer.fixed(&buf);
    try std.testing.expectError(error.InvalidArgs, validateOptions(.{ .target = .omp, .url = "ftp://127.0.0.1:8000" }, &w));
    w = std.Io.Writer.fixed(&buf);
    try std.testing.expectError(error.InvalidArgs, validateOptions(.{ .target = .omp, .url = "http://user:pass@127.0.0.1:8000" }, &w));
    w = std.Io.Writer.fixed(&buf);
    try std.testing.expectError(error.InvalidArgs, validateOptions(.{ .target = .omp, .url = "http://127.0.0.1:8000?a=1" }, &w));
    w = std.Io.Writer.fixed(&buf);
    try std.testing.expectError(error.InvalidArgs, validateOptions(.{ .target = .omp, .model = "bad\nmodel" }, &w));
    w = std.Io.Writer.fixed(&buf);
    try std.testing.expectError(error.InvalidArgs, validateOptions(.{ .target = .omp, .force = true, .write = false }, &w));
}

test "renderOmp configs emit models.yml and config.yml with optional spotlight" {
    const a = std.testing.allocator;
    const models_yml = try renderOmpModelsYml(a, .{
        .target = .omp,
        .url = "http://127.0.0.1:8000",
        .model = "Qwen/Qwen4-35B-A3B",
    });
    defer a.free(models_yml);
    try std.testing.expect(std.mem.indexOf(u8, models_yml, "baseUrl: http://127.0.0.1:8000/v1") != null);
    try std.testing.expect(std.mem.indexOf(u8, models_yml, "api: openai-completions") != null);
    try std.testing.expect(std.mem.indexOf(u8, models_yml, "apiKey: none") != null);
    try std.testing.expect(std.mem.indexOf(u8, models_yml, "- id: Qwen/Qwen4-35B-A3B") != null);
    try std.testing.expect(std.mem.indexOf(u8, models_yml, "input: [text, image]") != null);

    // Default model (`qwen4-35b-a3b`) infers .qwen4 and preserves vision without --model-profile.
    const default_models_yml = try renderOmpModelsYml(a, .{ .target = .omp });
    defer a.free(default_models_yml);
    try std.testing.expect(std.mem.indexOf(u8, default_models_yml, "hix2-qwen4:") != null);
    try std.testing.expect(std.mem.indexOf(u8, default_models_yml, "input: [text, image]") != null);

    const cfg_no_spot = try renderOmpConfigYml(a, .{
        .target = .omp,
        .model = "Qwen/Qwen4-35B-A3B",
    });
    defer a.free(cfg_no_spot);
    try std.testing.expect(std.mem.indexOf(u8, cfg_no_spot, "default: hix2-qwen4/Qwen/Qwen4-35B-A3B") != null);
    try std.testing.expect(std.mem.indexOf(u8, cfg_no_spot, "spotlight:") == null);

    // Non-qwen4, non-hy41 models retain legacy hix2-local output when --model-profile is omitted.
    const legacy_cfg = try renderOmpConfigYml(a, .{
        .target = .omp,
        .model = "Mistral-5",
    });
    defer a.free(legacy_cfg);
    try std.testing.expect(std.mem.indexOf(u8, legacy_cfg, "default: hix2-local/Mistral-5") != null);

    const cfg_spot = try renderOmpConfigYml(a, .{
        .target = .omp,
        .model = "qwen4-35b-a3b",
        .spotlight_url = "http://127.0.0.1:8001",
    });
    defer a.free(cfg_spot);
    try std.testing.expect(std.mem.indexOf(u8, cfg_spot, "spotlight:\n  url: http://127.0.0.1:8001/v1/spotlight\n  model: ctxprune-small\n") != null);

    const quoted_model = try renderOmpModelsYml(a, .{
        .target = .omp,
        .model = "my \"model\" #1",
    });
    defer a.free(quoted_model);
    try std.testing.expect(std.mem.indexOf(u8, quoted_model, "- id: \"my \\\"model\\\" #1\"") != null);
}

test "renderFreehandConfigJson emits valid JSON matching freehand 0.1.6 schema" {
    const a = std.testing.allocator;
    const raw = try renderFreehandConfigJson(a, .{
        .target = .freehand,
        .url = "http://127.0.0.1:8000",
        .model = "qwen4 \"quoted\"\\test",
    });
    defer a.free(raw);

    var parsed = try std.json.parseFromSlice(std.json.Value, a, raw, .{});
    defer parsed.deinit();
    const root = parsed.value.object;
    try std.testing.expectEqualStrings("hix2-local", root.get("active_connection").?.string);
    try std.testing.expectEqualStrings("openai-chat", root.get("provider").?.string);
    try std.testing.expectEqualStrings("http://127.0.0.1:8000/v1", root.get("api_base").?.string);
    try std.testing.expectEqualStrings("qwen4 \"quoted\"\\test", root.get("model").?.string);
    try std.testing.expectEqualStrings("none", root.get("auth").?.string);

    const conn = root.get("connections").?.object.get("hix2-local").?.object;
    try std.testing.expectEqualStrings("hix2 local", conn.get("name").?.string);
    const cfg = conn.get("config").?.object;
    try std.testing.expectEqualStrings("openai-chat", cfg.get("provider").?.string);
    try std.testing.expectEqualStrings("http://127.0.0.1:8000/v1", cfg.get("api_base").?.string);
    try std.testing.expectEqualStrings("qwen4 \"quoted\"\\test", cfg.get("model").?.string);
    try std.testing.expectEqualStrings("none", cfg.get("auth").?.string);
}

test "runWithHome writes atomically, refuses clobber without --force, and avoids partial omp writes" {
    const a = std.testing.allocator;
    const io = std.testing.io;
    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();

    var home_buf: [256]u8 = undefined;
    const home = try std.fmt.bufPrint(&home_buf, ".zig-cache/tmp/{s}", .{tmp.sub_path});

    var out_buf: [4096]u8 = undefined;
    var out = std.Io.Writer.fixed(&out_buf);

    // 1. Freehand write -> create -> refuse overwrite -> overwrite with --force
    try runWithHome(a, io, home, .{
        .target = .freehand,
        .url = "http://127.0.0.1:8000",
        .model = "model-v1",
        .write = true,
        .force = false,
    }, &out);

    const fh_path = try std.fmt.allocPrint(a, "{s}/.freehand/config.json", .{home});
    defer a.free(fh_path);
    const fh1 = try std.Io.Dir.cwd().readFileAlloc(io, fh_path, a, .limited(64 * 1024));
    defer a.free(fh1);
    try std.testing.expect(std.mem.indexOf(u8, fh1, "\"model\": \"model-v1\"") != null);

    out = std.Io.Writer.fixed(&out_buf);
    try std.testing.expectError(error.FileAlreadyExists, runWithHome(a, io, home, .{
        .target = .freehand,
        .url = "http://127.0.0.1:8000",
        .model = "model-v2",
        .write = true,
        .force = false,
    }, &out));
    try std.testing.expect(std.mem.indexOf(u8, out_buf[0..out.end], "refusing to overwrite") != null);

    const fh_unchanged = try std.Io.Dir.cwd().readFileAlloc(io, fh_path, a, .limited(64 * 1024));
    defer a.free(fh_unchanged);
    try std.testing.expect(std.mem.indexOf(u8, fh_unchanged, "\"model\": \"model-v1\"") != null);

    out = std.Io.Writer.fixed(&out_buf);
    try runWithHome(a, io, home, .{
        .target = .freehand,
        .url = "http://127.0.0.1:8000",
        .model = "model-v2",
        .write = true,
        .force = true,
    }, &out);
    const fh2 = try std.Io.Dir.cwd().readFileAlloc(io, fh_path, a, .limited(64 * 1024));
    defer a.free(fh2);
    try std.testing.expect(std.mem.indexOf(u8, fh2, "\"model\": \"model-v2\"") != null);

    // 2. OMP pre-check prevents creating models.yml if config.yml already exists
    try tmp.dir.createDirPath(io, ".omp/agent");
    try tmp.dir.writeFile(io, .{ .sub_path = ".omp/agent/config.yml", .data = "existing: true\n" });

    out = std.Io.Writer.fixed(&out_buf);
    try std.testing.expectError(error.FileAlreadyExists, runWithHome(a, io, home, .{
        .target = .omp,
        .url = "http://127.0.0.1:8000",
        .model = "qwen4-35b-a3b",
        .spotlight_url = "http://127.0.0.1:8001",
        .write = true,
        .force = false,
    }, &out));

    const omp_models_path = try std.fmt.allocPrint(a, "{s}/.omp/agent/models.yml", .{home});
    defer a.free(omp_models_path);
    const omp_config_path = try std.fmt.allocPrint(a, "{s}/.omp/agent/config.yml", .{home});
    defer a.free(omp_config_path);
    try std.testing.expect(!fileExists(io, omp_models_path));

    // With --force both files are written atomically.
    out = std.Io.Writer.fixed(&out_buf);
    try runWithHome(a, io, home, .{
        .target = .omp,
        .url = "http://127.0.0.1:8000",
        .model = "qwen4-35b-a3b",
        .spotlight_url = "http://127.0.0.1:8001",
        .write = true,
        .force = true,
    }, &out);
    const m_txt = try std.Io.Dir.cwd().readFileAlloc(io, omp_models_path, a, .limited(64 * 1024));
    defer a.free(m_txt);
    const c_txt = try std.Io.Dir.cwd().readFileAlloc(io, omp_config_path, a, .limited(64 * 1024));
    defer a.free(c_txt);
    try std.testing.expect(std.mem.indexOf(u8, m_txt, "baseUrl: http://127.0.0.1:8000/v1") != null);
    try std.testing.expect(std.mem.indexOf(u8, c_txt, "url: http://127.0.0.1:8001/v1/spotlight") != null);

    // 3. pi and opencode preview + atomic writes with custom --spotlight-url
    out = std.Io.Writer.fixed(&out_buf);
    try runWithHome(a, io, home, .{
        .target = .pi,
        .url = "http://127.0.0.1:8000",
        .model = "qwen4-35b-a3b",
        .spotlight_url = "http://192.168.1.84:9001",
        .write = false,
    }, &out);
    try std.testing.expect(std.mem.indexOf(u8, out_buf[0..out.end], "http://192.168.1.84:9001/v1/spotlight") != null);
    try std.testing.expect(std.mem.indexOf(u8, out_buf[0..out.end], "127.0.0.1:8001") == null);

    out = std.Io.Writer.fixed(&out_buf);
    try runWithHome(a, io, home, .{
        .target = .pi,
        .url = "http://127.0.0.1:8000",
        .model = "qwen4-35b-a3b",
        .spotlight_url = "http://192.168.1.84:9001",
        .write = true,
    }, &out);
    const pi_path = try std.fmt.allocPrint(a, "{s}/.pi/agent/models.json", .{home});
    defer a.free(pi_path);
    const pi_txt = try std.Io.Dir.cwd().readFileAlloc(io, pi_path, a, .limited(64 * 1024));
    defer a.free(pi_txt);
    var pi_parsed = try std.json.parseFromSlice(std.json.Value, a, pi_txt, .{});
    defer pi_parsed.deinit();
    try std.testing.expect(pi_parsed.value.object.get("providers").?.object.get("hix2-qwen4") != null);
    const pi_spot_path = try std.fmt.allocPrint(a, "{s}/.pi/agent/extensions/hix2-spotlight.config.json", .{home});
    defer a.free(pi_spot_path);
    const pi_spot_txt = try std.Io.Dir.cwd().readFileAlloc(io, pi_spot_path, a, .limited(64 * 1024));
    defer a.free(pi_spot_txt);
    var pi_spot_parsed = try std.json.parseFromSlice(std.json.Value, a, pi_spot_txt, .{});
    defer pi_spot_parsed.deinit();
    try std.testing.expectEqualStrings("http://192.168.1.84:9001/v1/spotlight", pi_spot_parsed.value.object.get("url").?.string);
    try std.testing.expect(std.mem.indexOf(u8, out_buf[0..out.end], "spotlight-extension.ts") != null);

    out = std.Io.Writer.fixed(&out_buf);
    try runWithHome(a, io, home, .{
        .target = .opencode,
        .url = "http://127.0.0.1:8010",
        .model = "hy41-flash",
        .model_profile = .hy41,
        .spotlight_url = "http://192.168.1.84:9002",
        .write = false,
    }, &out);
    try std.testing.expect(std.mem.indexOf(u8, out_buf[0..out.end], "http://192.168.1.84:9002/v1/spotlight") != null);
    try std.testing.expect(std.mem.indexOf(u8, out_buf[0..out.end], "127.0.0.1:8001") == null);

    out = std.Io.Writer.fixed(&out_buf);
    try runWithHome(a, io, home, .{
        .target = .opencode,
        .url = "http://127.0.0.1:8010",
        .model = "hy41-flash",
        .model_profile = .hy41,
        .spotlight_url = "http://192.168.1.84:9002",
        .write = true,
    }, &out);
    const oc_path = try std.fmt.allocPrint(a, "{s}/.config/opencode/opencode.json", .{home});
    defer a.free(oc_path);
    const oc_txt = try std.Io.Dir.cwd().readFileAlloc(io, oc_path, a, .limited(64 * 1024));
    defer a.free(oc_txt);
    var oc_parsed = try std.json.parseFromSlice(std.json.Value, a, oc_txt, .{});
    defer oc_parsed.deinit();
    const oc_model = oc_parsed.value.object.get("providers").?.object.get("hix2-hy41").?.object.get("models").?.object.get("hy41-flash").?.object;
    try std.testing.expectEqual(@as(i64, 0), oc_model.get("options").?.object.get("temperature").?.integer);
    const oc_spot_path = try std.fmt.allocPrint(a, "{s}/.config/opencode/plugins/hix2-spotlight.config.json", .{home});
    defer a.free(oc_spot_path);
    const oc_spot_txt = try std.Io.Dir.cwd().readFileAlloc(io, oc_spot_path, a, .limited(64 * 1024));
    defer a.free(oc_spot_txt);
    var oc_spot_parsed = try std.json.parseFromSlice(std.json.Value, a, oc_spot_txt, .{});
    defer oc_spot_parsed.deinit();
    try std.testing.expectEqualStrings("http://192.168.1.84:9002/v1/spotlight", oc_spot_parsed.value.object.get("url").?.string);
    try std.testing.expect(std.mem.indexOf(u8, out_buf[0..out.end], "spotlight-plugin.ts") != null);
}

test "parseSubArgs parses targets, model-profile, and rejects invalid flags" {
    var buf: [512]u8 = undefined;
    var w = std.Io.Writer.fixed(&buf);

    const omp_q4 = try parseSubArgs(&.{ "omp", "--model-profile", "qwen4", "--url=http://127.0.0.1:8000" }, &w);
    try std.testing.expectEqual(Target.omp, omp_q4.target);
    try std.testing.expectEqual(@as(?ModelProfile, .qwen4), omp_q4.model_profile);

    const omp_hy = try parseSubArgs(&.{ "omp", "--model-profile=hy41", "--model", "hy41-flash", "--url", "http://127.0.0.1:8010" }, &w);
    try std.testing.expectEqual(Target.omp, omp_hy.target);
    try std.testing.expectEqual(@as(?ModelProfile, .hy41), omp_hy.model_profile);
    try std.testing.expectEqualStrings("hy41-flash", omp_hy.model);

    const pi_opts = try parseSubArgs(&.{ "pi", "--spotlight-url", "http://127.0.0.1:8001" }, &w);
    try std.testing.expectEqual(Target.pi, pi_opts.target);
    try std.testing.expectEqualStrings("http://127.0.0.1:8001", pi_opts.spotlight_url.?);

    const oc_opts = try parseSubArgs(&.{ "opencode", "--model", "hy41-flash" }, &w);
    try std.testing.expectEqual(Target.opencode, oc_opts.target);
    try std.testing.expectEqual(@as(?ModelProfile, .hy41), resolveEffectiveProfile(oc_opts));

    const bad = [_][]const []const u8{
        &.{ "omp", "--model-profile", "mistral" },
        &.{ "omp", "--model-profile" },
        &.{ "freehand", "--model-profile", "qwen4" },
        &.{"cursor"},
    };
    for (bad) |argv| {
        w = std.Io.Writer.fixed(&buf);
        try std.testing.expectError(error.InvalidArgs, parseSubArgs(argv, &w));
    }
}

test "renderOmp model profiles emit guard fields and no secrets" {
    const a = std.testing.allocator;

    const q4_models = try renderOmpModelsYml(a, .{
        .target = .omp,
        .model = "qwen4-35b-a3b",
        .model_profile = .qwen4,
    });
    defer a.free(q4_models);
    try std.testing.expect(std.mem.indexOf(u8, q4_models, "hix2-qwen4:") != null);
    try std.testing.expect(std.mem.indexOf(u8, q4_models, "api: openai-completions") != null);
    try std.testing.expect(std.mem.indexOf(u8, q4_models, "apiKey: none") != null);
    try std.testing.expect(std.mem.indexOf(u8, q4_models, "input: [text, image]") != null);
    try std.testing.expect(std.mem.indexOf(u8, q4_models, "contextWindow: 262144") != null);
    try std.testing.expect(std.mem.indexOf(u8, q4_models, "thinkingFormat: qwen") != null);
    try std.testing.expect(std.mem.indexOf(u8, q4_models, "samplingParams:") == null);

    const q4_cfg = try renderOmpConfigYml(a, .{
        .target = .omp,
        .model = "qwen4-35b-a3b",
        .model_profile = .qwen4,
    });
    defer a.free(q4_cfg);
    try std.testing.expect(std.mem.indexOf(u8, q4_cfg, "hix2-qwen4/qwen4-35b-a3b: 200000") != null);
    try std.testing.expect(std.mem.indexOf(u8, q4_cfg, "maxConcurrency:") == null);

    // Explicit .hy41 and implicit model-name guard emit temperature: 0 and maxConcurrency: 1.
    for ([_]?ModelProfile{ .hy41, null }) |mp| {
        const hy_models = try renderOmpModelsYml(a, .{
            .target = .omp,
            .url = "http://127.0.0.1:8010",
            .model = "hy41-flash",
            .model_profile = mp,
        });
        defer a.free(hy_models);
        try std.testing.expect(std.mem.indexOf(u8, hy_models, "hix2-hy41:") != null);
        try std.testing.expect(std.mem.indexOf(u8, hy_models, "api: openai-completions") != null);
        try std.testing.expect(std.mem.indexOf(u8, hy_models, "apiKey: none") != null);
        try std.testing.expect(std.mem.indexOf(u8, hy_models, "input: [text]") != null);
        try std.testing.expect(std.mem.indexOf(u8, hy_models, "image") == null);
        try std.testing.expect(std.mem.indexOf(u8, hy_models, "contextWindow: 262144") != null);
        try std.testing.expect(std.mem.indexOf(u8, hy_models, "temperature: 0") != null);
        try std.testing.expect(std.mem.indexOf(u8, hy_models, "top_p: 1") != null);
        try std.testing.expect(std.mem.indexOf(u8, hy_models, "top_k: 0") != null);

        const hy_cfg = try renderOmpConfigYml(a, .{
            .target = .omp,
            .model = "hy41-flash",
            .model_profile = mp,
        });
        defer a.free(hy_cfg);
        try std.testing.expect(std.mem.indexOf(u8, hy_cfg, "maxConcurrency: 1") != null);
        try std.testing.expect(std.mem.indexOf(u8, hy_cfg, "hix2-hy41/hy41-flash: 200000") != null);
    }
}

test "renderPiModelsJson and renderOpencodeConfigJson parse cleanly with required guards" {
    const a = std.testing.allocator;

    const pi_hy_raw = try renderPiModelsJson(a, .{
        .target = .pi,
        .url = "http://127.0.0.1:8010",
        .model = "hy41-flash",
        .model_profile = .hy41,
    });
    defer a.free(pi_hy_raw);
    var pi_hy = try std.json.parseFromSlice(std.json.Value, a, pi_hy_raw, .{});
    defer pi_hy.deinit();
    const pi_prov = pi_hy.value.object.get("providers").?.object.get("hix2-hy41").?.object;
    try std.testing.expectEqualStrings("openai-completions", pi_prov.get("api").?.string);
    try std.testing.expectEqualStrings("none", pi_prov.get("apiKey").?.string);
    const pi_m = pi_prov.get("models").?.array.items[0].object;
    try std.testing.expectEqual(@as(i64, 262_144), pi_m.get("contextWindow").?.integer);
    try std.testing.expectEqual(@as(usize, 1), pi_m.get("input").?.array.items.len);
    try std.testing.expectEqualStrings("text", pi_m.get("input").?.array.items[0].string);
    try std.testing.expectEqual(@as(i64, 0), pi_m.get("samplingParams").?.object.get("temperature").?.integer);
    try std.testing.expectEqualStrings("qwen", pi_m.get("compat").?.object.get("thinkingFormat").?.string);
    try std.testing.expect(!pi_m.get("compat").?.object.get("requiresReasoningContentOnAssistantMessages").?.bool);

    const pi_q4_raw = try renderPiModelsJson(a, .{
        .target = .pi,
        .url = "http://127.0.0.1:8000",
        .model = "qwen4-35b-a3b",
        .model_profile = .qwen4,
    });
    defer a.free(pi_q4_raw);
    var pi_q4 = try std.json.parseFromSlice(std.json.Value, a, pi_q4_raw, .{});
    defer pi_q4.deinit();
    const pi_q4_m = pi_q4.value.object.get("providers").?.object.get("hix2-qwen4").?.object.get("models").?.array.items[0].object;
    try std.testing.expectEqual(@as(usize, 2), pi_q4_m.get("input").?.array.items.len);
    try std.testing.expect(pi_q4_m.get("samplingParams") == null);

    const oc_hy_raw = try renderOpencodeConfigJson(a, .{
        .target = .opencode,
        .url = "http://127.0.0.1:8010",
        .model = "hy41-flash",
        .model_profile = .hy41,
    });
    defer a.free(oc_hy_raw);
    var oc_hy = try std.json.parseFromSlice(std.json.Value, a, oc_hy_raw, .{});
    defer oc_hy.deinit();
    try std.testing.expectEqualStrings("https://opencode.ai/v2/config.json", oc_hy.value.object.get("$schema").?.string);
    try std.testing.expectEqualStrings("hix2-hy41/hy41-flash", oc_hy.value.object.get("model").?.string);
    const oc_prov = oc_hy.value.object.get("providers").?.object.get("hix2-hy41").?.object;
    try std.testing.expectEqualStrings("none", oc_prov.get("settings").?.object.get("apiKey").?.string);
    const oc_m = oc_prov.get("models").?.object.get("hy41-flash").?.object;
    try std.testing.expectEqual(@as(i64, 262_144), oc_m.get("limit").?.object.get("context").?.integer);
    try std.testing.expectEqual(@as(i64, 0), oc_m.get("options").?.object.get("temperature").?.integer);
    try std.testing.expect(oc_m.get("capabilities").?.object.get("reasoning").?.object.get("supported").?.bool);
    try std.testing.expect(!oc_m.get("capabilities").?.object.get("reasoning").?.object.get("toggle").?.bool);

    const oc_q4_raw = try renderOpencodeConfigJson(a, .{
        .target = .opencode,
        .url = "http://127.0.0.1:8000",
        .model = "qwen4-35b-a3b",
        .model_profile = .qwen4,
    });
    defer a.free(oc_q4_raw);
    var oc_q4 = try std.json.parseFromSlice(std.json.Value, a, oc_q4_raw, .{});
    defer oc_q4.deinit();
    const oc_q4_m = oc_q4.value.object.get("providers").?.object.get("hix2-qwen4").?.object.get("models").?.object.get("qwen4-35b-a3b").?.object;
    try std.testing.expect(oc_q4_m.get("options") == null);
}
