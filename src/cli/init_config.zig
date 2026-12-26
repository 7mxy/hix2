//! `hix2 init-config`: generate ready-to-use OMP (`19.8.12`) or Microsoft FreeHand (`0.1.6`)
//! local provider configs pointing at a running `hix2 serve` instance.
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

pub const Target = enum {
    omp,
    freehand,

    pub fn parse(raw: []const u8) ?Target {
        if (std.mem.eql(u8, raw, "omp")) return .omp;
        if (std.mem.eql(u8, raw, "freehand")) return .freehand;
        return null;
    }

    pub fn label(self: Target) []const u8 {
        return switch (self) {
            .omp => "omp",
            .freehand => "freehand",
        };
    }
};

pub const Options = struct {
    target: Target,
    url: []const u8 = DEFAULT_URL,
    model: []const u8 = DEFAULT_MODEL,
    spotlight_url: ?[]const u8 = null,
    write: bool = false,
    force: bool = false,
};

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
        if (opts.target != .omp) {
            try out.print("Error: --spotlight-url is only valid for 'omp'\n", .{});
            return error.InvalidArgs;
        }
        _ = try validateUrl(su, "--spotlight-url", false, out);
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

    const display_name = try std.fmt.allocPrint(allocator, "{s} (hix2)", .{opts.model});
    defer allocator.free(display_name);

    var aw: std.Io.Writer.Allocating = .init(allocator);
    errdefer aw.deinit();
    const w = &aw.writer;
    try w.print(
        \\providers:
        \\  {s}:
        \\    baseUrl: 
    , .{PROVIDER_ID});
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
    try w.writeAll(
        \\
        \\        reasoning: true
        \\        input: [text]
        \\        contextWindow: 262144
        \\        maxTokens: 16384
        \\        cost: { input: 0, output: 0, cacheRead: 0, cacheWrite: 0 }
        \\
    );
    return aw.toOwnedSlice();
}

pub fn renderOmpConfigYml(allocator: std.mem.Allocator, opts: Options) ![]u8 {
    const role_ref = try std.fmt.allocPrint(allocator, "{s}/{s}", .{ PROVIDER_ID, opts.model });
    defer allocator.free(role_ref);

    var aw: std.Io.Writer.Allocating = .init(allocator);
    errdefer aw.deinit();
    const w = &aw.writer;
    try w.writeAll("modelRoles:\n  default: ");
    try writeYamlScalar(w, role_ref);
    try w.writeByte('\n');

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

    const cfg_no_spot = try renderOmpConfigYml(a, .{
        .target = .omp,
        .model = "Qwen/Qwen4-35B-A3B",
    });
    defer a.free(cfg_no_spot);
    try std.testing.expect(std.mem.indexOf(u8, cfg_no_spot, "default: hix2-local/Qwen/Qwen4-35B-A3B") != null);
    try std.testing.expect(std.mem.indexOf(u8, cfg_no_spot, "spotlight:") == null);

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
}
