// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the hix2 project
//! Native Zig port of `hi2/conformance_v6.py`, `hi2/numerics.py`, `hi2/errors.py`,
//! `hi2/paths.py`, and the checkpoint validation half of `hi2/checkpoint.py`.
//!
//! Codec decode, dequantization, linear evaluation, and plain6 tile packing
//! stay in the shared `hi2_v6`/`codecs_extra` primitives; row-table parsing and
//! gather validation reuse the shared `v5` port; the conformance suite only
//! supplies canonical v6 vectors, validation orchestration, and negative
//! controls.
//!
//! Module gate:
//!   zig test --dep hi2_v6 --dep safetensors --dep safetensors_write \
//!     --dep hi2_v5 --dep kir_compute \
//!     -Mroot=src/quantizer/port/conformance.zig \
//!     -Mhi2_v6=src/loader/hi2_v6.zig \
//!     -Msafetensors=src/loader/safetensors.zig \
//!     -Msafetensors_write=src/loader/safetensors_write.zig \
//!     --dep util --dep codebooks -Mhi2_v5=src/loader/hi2_v5.zig \
//!     -Mkir_compute=src/quantizer/kir_compute.zig \
//!     -Mutil=src/util/util.zig \
//!     -Mcodebooks=src/cpu/codebooks.zig
const std = @import("std");
const builtin = @import("builtin");
const hi2_v6 = @import("hi2_v6");
const safetensors = @import("safetensors");
const safetensors_write = @import("safetensors_write");
const codecs_extra = @import("codecs_extra.zig");
const v5 = @import("v5.zig");

// ---------------------------------------------------------------------------
// numerics.py: device-aware numeric precision and conformance tolerances
// ---------------------------------------------------------------------------

pub const ComputeDevice = enum { cpu, mps, other };
pub const FloatPrecision = enum { f32, f64 };
pub const TensorDType = enum { f16, bf16, f32, f64, other };

/// Best available floating dtype for a compute device. MPS has no f64.
pub fn highPrecision(device: ComputeDevice) FloatPrecision {
    return if (device == .mps) .f32 else .f64;
}

/// Work dtype for a floating transform over a tensor on `device`.
pub fn workDtype(tensor_dtype: TensorDType, device: ComputeDevice) FloatPrecision {
    if (device == .mps) return .f32;
    return switch (tensor_dtype) {
        .f32 => .f32,
        .f64 => .f64,
        else => .f64,
    };
}

pub const CONFORMANCE_MSE_MAX: f64 = 5e-3;
pub const CONFORMANCE_A16_MAX_ABS: f64 = 5e-2;
pub const CONFORMANCE_A8_PERT_ON_MAX_ABS: f64 = 0.5;

pub const ToleranceReport = struct {
    mse: f64,
    a16_max_abs: f64,
    a8_pertok_max_abs: f64,
};

/// Reject non-finite measurements. A value exactly on a tolerance is accepted,
/// matching the Python reference's `metric > threshold` checks.
pub fn checkConformanceTolerances(report: ToleranceReport) !void {
    if (!std.math.isFinite(report.mse) or report.mse > CONFORMANCE_MSE_MAX) {
        return error.DequantMseExceeded;
    }
    if (!std.math.isFinite(report.a16_max_abs) or report.a16_max_abs > CONFORMANCE_A16_MAX_ABS) {
        return error.A16ParityExceeded;
    }
    if (!std.math.isFinite(report.a8_pertok_max_abs) or report.a8_pertok_max_abs > CONFORMANCE_A8_PERT_ON_MAX_ABS) {
        return error.A8PertokParityExceeded;
    }
}

// ---------------------------------------------------------------------------
// errors.py: stable failure categories and remediation messages
// ---------------------------------------------------------------------------

pub const FailureKind = enum {
    interrupted,
    system_exit_string,
    incompatible_resume,
    quality_rejected,
    import_error,
    permission_error,
    memory_error,
    runtime_error,
    value_error,
    type_error,
    file_not_found,
    is_a_directory,
    not_a_directory,
    os_error,
    worker_failure,
};

pub const ErrorDescription = struct {
    category: []const u8,
    exit_code: u8,
    message: []const u8,
};

pub const MSG_INVALID_INPUT =
    "Correct the input or recipe; use COMMAND --help and quantize --dry-run before retrying.";
pub const MSG_BACKEND_RESOURCE =
    "Run hi2 doctor; check dependencies, selected devices, permissions and phase-specific resource estimates.";
pub const MSG_BACKEND_FS =
    "Check filesystem capacity and permissions; preserved work must be resumed with the same recipe.";
pub const MSG_WORKER_FAILURE =
    "Retry with --debug for a traceback; inspect preserved run/job diagnostics before changing or deleting artifacts.";
pub const MSG_INTERRUPTED =
    "Preserved work remains in place; inspect hi2 status WORKDIR and replay the unchanged recipe.";
pub const MSG_INCOMPATIBLE_RESUME =
    "Keep existing artifacts; choose fresh work/output paths for changed inputs or settings.";
pub const MSG_QUALITY_REJECTED =
    "Inspect hi2_quality.json; choose a higher-quality recipe and evaluate again on independent final data.";

/// Map an exception type name to the stable failure taxonomy. Pointer types
/// are intentionally uniform strings so callers can adapt their own errors.
pub fn classifyFailureType(type_name: []const u8) FailureKind {
    if (std.mem.eql(u8, type_name, "KeyboardInterrupt")) return .interrupted;
    if (std.mem.eql(u8, type_name, "IncompatibleResume")) return .incompatible_resume;
    if (std.mem.eql(u8, type_name, "QualityRejected")) return .quality_rejected;
    if (std.mem.eql(u8, type_name, "ImportError")) return .import_error;
    if (std.mem.eql(u8, type_name, "PermissionError")) return .permission_error;
    if (std.mem.eql(u8, type_name, "MemoryError")) return .memory_error;
    if (std.mem.eql(u8, type_name, "RuntimeError")) return .runtime_error;
    if (std.mem.eql(u8, type_name, "ValueError")) return .value_error;
    if (std.mem.eql(u8, type_name, "TypeError")) return .type_error;
    if (std.mem.eql(u8, type_name, "FileNotFoundError")) return .file_not_found;
    if (std.mem.eql(u8, type_name, "IsADirectoryError")) return .is_a_directory;
    if (std.mem.eql(u8, type_name, "NotADirectoryError")) return .not_a_directory;
    if (std.mem.eql(u8, type_name, "OSError")) return .os_error;
    return .worker_failure;
}

pub const IncompatibleResume = error{IncompatibleResume};

/// Return the stable category, process exit code, and remediation message.
pub fn describeError(kind: FailureKind) ErrorDescription {
    return switch (kind) {
        .interrupted => .{ .category = "interrupted", .exit_code = 130, .message = MSG_INTERRUPTED },
        .system_exit_string, .value_error, .type_error, .file_not_found, .is_a_directory, .not_a_directory => .{
            .category = "invalid_input",
            .exit_code = 2,
            .message = MSG_INVALID_INPUT,
        },
        .incompatible_resume => .{
            .category = "incompatible_resume",
            .exit_code = 4,
            .message = MSG_INCOMPATIBLE_RESUME,
        },
        .quality_rejected => .{
            .category = "quality_rejected",
            .exit_code = 5,
            .message = MSG_QUALITY_REJECTED,
        },
        .import_error, .permission_error, .memory_error, .runtime_error => .{
            .category = "backend_resource",
            .exit_code = 3,
            .message = MSG_BACKEND_RESOURCE,
        },
        .os_error => .{ .category = "backend_resource", .exit_code = 3, .message = MSG_BACKEND_FS },
        .worker_failure => .{ .category = "worker_failure", .exit_code = 6, .message = MSG_WORKER_FAILURE },
    };
}

// ---------------------------------------------------------------------------
// fs / path helpers shared by paths.py and checkpoint.py
// ---------------------------------------------------------------------------

const io_limit_json: usize = 256 * 1024 * 1024;

fn readFileAlloc(io: std.Io, allocator: std.mem.Allocator, path: []const u8, max_bytes: usize) ![]u8 {
    return std.Io.Dir.cwd().readFileAlloc(io, path, allocator, .limited(max_bytes));
}

fn openFileForRead(io: std.Io, path: []const u8) !std.Io.File {
    return if (std.fs.path.isAbsolute(path))
        std.Io.Dir.openFileAbsolute(io, path, .{})
    else
        std.Io.Dir.cwd().openFile(io, path, .{});
}

const PosixStat = struct {
    dev: u64,
    ino: u64,
};

/// Follow or lstat a path. Returns null when the path does not exist. On
/// Linux this uses statx; elsewhere it uses libc fstatat so dev+ino pairs are
/// comparable for hard-link detection.
fn statPath(allocator: std.mem.Allocator, path: []const u8, follow: bool) !?PosixStat {
    if (std.mem.indexOfScalar(u8, path, 0) != null) return error.InvalidPath;
    const pz = try allocator.allocSentinel(u8, path.len, 0);
    defer allocator.free(pz);
    @memcpy(pz[0..path.len], path);

    if (builtin.os.tag == .linux) {
        var stx: std.os.linux.Statx = undefined;
        const flags: u32 = if (follow) 0 else std.os.linux.AT.SYMLINK_NOFOLLOW;
        const rc = std.os.linux.statx(
            std.os.linux.AT.FDCWD,
            pz.ptr,
            flags,
            .{ .INO = true, .TYPE = true },
            &stx,
        );
        const err = std.os.linux.errno(rc);
        if (err != .SUCCESS) {
            if (err == .NOENT or err == .NOTDIR or err == .LOOP) return null;
            return error.StatFailed;
        }
        return .{
            .dev = (@as(u64, stx.dev_major) << 32) | @as(u64, stx.dev_minor),
            .ino = stx.ino,
        };
    } else {
        var st: std.c.Stat = undefined;
        const flags: u32 = if (follow) 0 else @intCast(std.posix.AT.SYMLINK_NOFOLLOW);
        const rc = std.c.fstatat(std.posix.AT.FDCWD, pz.ptr, &st, flags);
        if (rc != 0) {
            const err = std.posix.errno(rc);
            if (err == .NOENT or err == .NOTDIR or err == .LOOP) return null;
            return error.StatFailed;
        }
        return .{
            .dev = @intCast(@as(i64, @intCast(st.dev))),
            .ino = @intCast(@as(i64, @intCast(st.ino))),
        };
    }
}

fn pathExists(allocator: std.mem.Allocator, path: []const u8) !bool {
    return (try statPath(allocator, path, true)) != null;
}

fn pathExistsOrSymlink(allocator: std.mem.Allocator, path: []const u8) !bool {
    if (try statPath(allocator, path, true) != null) return true;
    return (try statPath(allocator, path, false)) != null;
}

fn sameFile(allocator: std.mem.Allocator, a: []const u8, b: []const u8) !bool {
    const sa = (try statPath(allocator, a, true)) orelse return false;
    const sb = (try statPath(allocator, b, true)) orelse return false;
    return sa.dev == sb.dev and sa.ino == sb.ino;
}

fn isFile(io: std.Io, path: []const u8) bool {
    const st = std.Io.Dir.cwd().statFile(io, path, .{ .follow_symlinks = true }) catch return false;
    return st.kind == .file;
}


fn openDirForIterate(io: std.Io, path: []const u8) !std.Io.Dir {
    const opts: std.Io.Dir.OpenOptions = .{ .iterate = true };
    return if (std.fs.path.isAbsolute(path))
        std.Io.Dir.openDirAbsolute(io, path, opts)
    else
        std.Io.Dir.cwd().openDir(io, path, opts);
}

fn currentDirPathAlloc(io: std.Io, allocator: std.mem.Allocator) ![]u8 {
    if (std.process.currentPathAlloc(io, allocator)) |p| {
        return p;
    } else |err| {
        if (err == error.OutOfMemory) return error.OutOfMemory;
    }
    return error.CannotResolvePaths;
}

fn pushPathComponents(
    allocator: std.mem.Allocator,
    stack: *std.ArrayList([]const u8),
    path: []const u8,
) !void {
    var parts = std.ArrayList([]const u8).empty;
    defer parts.deinit(allocator);
    var it = std.mem.splitScalar(u8, path, '/');
    while (it.next()) |part| {
        if (part.len == 0 or std.mem.eql(u8, part, ".")) continue;
        try parts.append(allocator, part);
    }
    var i = parts.items.len;
    while (i > 0) {
        i -= 1;
        try stack.append(allocator, parts.items[i]);
    }
}

fn appendPathComponent(allocator: std.mem.Allocator, out: *std.ArrayList(u8), comp: []const u8) !void {
    if (out.items.len == 0) {
        try out.append(allocator, '/');
    } else if (out.items[out.items.len - 1] != '/') {
        try out.append(allocator, '/');
    }
    try out.appendSlice(allocator, comp);
}

fn popPathComponent(out: *std.ArrayList(u8)) void {
    if (out.items.len <= 1) return;
    const idx = std.mem.lastIndexOfScalar(u8, out.items, '/') orelse return;
    if (idx == 0) {
        out.shrinkRetainingCapacity(1);
    } else {
        out.shrinkRetainingCapacity(idx);
    }
}

/// Resolve a path component by component, following symlinks even when their
/// targets are missing, and reject missing paths when `strict` is set.
fn resolvePathAlloc(io: std.Io, allocator: std.mem.Allocator, raw: []const u8, strict: bool) ![]u8 {
    if (raw.len == 0 or std.mem.indexOfScalar(u8, raw, 0) != null) return error.InvalidPath;

    var temp_state = std.heap.ArenaAllocator.init(allocator);
    defer temp_state.deinit();
    const temp = temp_state.allocator();

    const absolute = if (std.fs.path.isAbsolute(raw))
        try temp.dupe(u8, raw)
    else blk: {
        const cwd = try currentDirPathAlloc(io, temp);
        break :blk try std.fmt.allocPrint(temp, "{s}/{s}", .{ cwd, raw });
    };

    var stack = std.ArrayList([]const u8).empty;
    defer stack.deinit(temp);
    try pushPathComponents(temp, &stack, absolute);

    var resolved = std.ArrayList(u8).empty;
    defer resolved.deinit(temp);
    try resolved.append(temp, '/');

    var candidate = std.ArrayList(u8).empty;
    defer candidate.deinit(temp);

    var hops: usize = 0;
    while (stack.pop()) |comp| {
        if (std.mem.eql(u8, comp, "..")) {
            popPathComponent(&resolved);
            continue;
        }
        candidate.clearRetainingCapacity();
        try candidate.appendSlice(temp, resolved.items);
        if (candidate.items.len == 0 or candidate.items[candidate.items.len - 1] != '/') {
            try candidate.append(temp, '/');
        }
        try candidate.appendSlice(temp, comp);

        const lst = std.Io.Dir.cwd().statFile(io, candidate.items, .{ .follow_symlinks = false }) catch |err| {
            if (err == error.FileNotFound or err == error.NotDir) {
                try appendPathComponent(temp, &resolved, comp);
                continue;
            }
            return err;
        };
        if (lst.kind == .sym_link) {
            hops += 1;
            if (hops > 40) return error.SymlinkLoop;
            var link_buf: [std.fs.max_path_bytes]u8 = undefined;
            const link_len = try std.Io.Dir.cwd().readLink(io, candidate.items, &link_buf);
            const target = try temp.dupe(u8, link_buf[0..link_len]);
            if (std.fs.path.isAbsolute(target)) {
                resolved.clearRetainingCapacity();
                try resolved.append(temp, '/');
            }
            try pushPathComponents(temp, &stack, target);
            continue;
        }
        try appendPathComponent(temp, &resolved, comp);
    }

    if (strict) {
        if ((try statPath(temp, resolved.items, true)) == null) return error.FileNotFound;
    }
    return try allocator.dupe(u8, resolved.items);
}

fn pathIsRelativeTo(child: []const u8, base: []const u8) bool {
    if (std.mem.eql(u8, child, base)) return true;
    if (!std.mem.startsWith(u8, child, base)) return false;
    if (base.len == 0) return true;
    if (base[base.len - 1] == '/') return true;
    return child.len > base.len and child[base.len] == '/';
}

fn lexicalNormalizeRelative(allocator: std.mem.Allocator, name: []const u8) ![]u8 {
    if (name.len == 0 or name[0] == '/' or std.mem.indexOfScalar(u8, name, 0) != null) {
        return error.UnsafeCheckpointPath;
    }
    var out = std.ArrayList(u8).empty;
    errdefer out.deinit(allocator);
    var pieces = std.mem.splitScalar(u8, name, '/');
    while (pieces.next()) |piece| {
        if (piece.len == 0 or std.mem.eql(u8, piece, ".")) continue;
        if (std.mem.eql(u8, piece, "..")) return error.UnsafeCheckpointPath;
        if (out.items.len != 0) try out.append(allocator, '/');
        try out.appendSlice(allocator, piece);
    }
    if (out.items.len == 0) return error.UnsafeCheckpointPath;
    return try out.toOwnedSlice(allocator);
}

fn joinRootRelative(allocator: std.mem.Allocator, root: []const u8, rel: []const u8) ![]u8 {
    if (root.len == 0) return try allocator.dupe(u8, rel);
    if (root[root.len - 1] == '/') {
        return try std.fmt.allocPrint(allocator, "{s}{s}", .{ root, rel });
    }
    return try std.fmt.allocPrint(allocator, "{s}/{s}", .{ root, rel });
}

/// Port of checkpoint `_local_path`: reject lexical traversal (`..`, absolute,
/// empty, `.`), and when `contained` is set also reject escaping symlinks by
/// resolving the candidate and checking it stays under the resolved root.
pub fn localPath(
    allocator: std.mem.Allocator,
    io: std.Io,
    root: []const u8,
    name: []const u8,
    contained: bool,
) ![]u8 {
    const rel = try lexicalNormalizeRelative(allocator, name);
    defer allocator.free(rel);
    const full = try joinRootRelative(allocator, root, rel);
    if (!contained) return full;
    errdefer allocator.free(full);

    const resolved_root = resolvePathAlloc(io, allocator, root, false) catch |err| {
        if (err == error.OutOfMemory) return error.OutOfMemory;
        return error.PathResolutionFailed;
    };
    defer allocator.free(resolved_root);
    const resolved_full = resolvePathAlloc(io, allocator, full, false) catch |err| {
        if (err == error.OutOfMemory) return error.OutOfMemory;
        return error.PathResolutionFailed;
    };
    defer allocator.free(resolved_full);
    if (!pathIsRelativeTo(resolved_full, resolved_root)) return error.PathEscapesRoot;
    return full;
}

fn anyParentSameFile(allocator: std.mem.Allocator, path: []const u8, other: []const u8) !bool {
    var cur = path;
    while (true) {
        const parent = std.fs.path.dirname(cur) orelse break;
        if (std.mem.eql(u8, parent, cur)) break;
        if (try sameFile(allocator, parent, other)) return true;
        cur = parent;
    }
    return false;
}

fn pairOverlaps(allocator: std.mem.Allocator, resolved: []const u8, target: []const u8) !bool {
    if (std.mem.eql(u8, resolved, target) or pathIsRelativeTo(resolved, target) or
        pathIsRelativeTo(target, resolved)) return true;
    if (try sameFile(allocator, resolved, target)) return true;
    if (try pathExists(allocator, target)) {
        if (try anyParentSameFile(allocator, resolved, target)) return true;
    }
    if (try pathExists(allocator, resolved)) {
        if (try anyParentSameFile(allocator, target, resolved)) return true;
    }
    return false;
}

/// Port of paths.check_output_paths: reject aliases and overlapping trees
/// before any output is created. Missing paths resolve through existing
/// symlink parents; hard links and case-insensitive ancestor aliases count.
pub fn checkOutputPaths(
    allocator: std.mem.Allocator,
    io: std.Io,
    inputs: []const []const u8,
    outputs: []const []const u8,
) !void {
    var arena_state = std.heap.ArenaAllocator.init(allocator);
    defer arena_state.deinit();
    const arena = arena_state.allocator();

    const sources = try arena.alloc([]const u8, inputs.len);
    for (inputs, 0..) |input, i| {
        sources[i] = resolvePathAlloc(io, arena, input, false) catch |err| {
            if (err == error.OutOfMemory) return error.OutOfMemory;
            return error.CannotResolvePaths;
        };
    }
    const destinations = try arena.alloc([]const u8, outputs.len);
    for (outputs, 0..) |output, i| {
        destinations[i] = resolvePathAlloc(io, arena, output, false) catch |err| {
            if (err == error.OutOfMemory) return error.OutOfMemory;
            return error.CannotResolvePaths;
        };
    }

    for (destinations, 0..) |resolved, i| {
        for (sources) |target| {
            if (try pairOverlaps(arena, resolved, target)) return error.OutputPathOverlap;
        }
        for (destinations[0..i]) |target| {
            if (try pairOverlaps(arena, resolved, target)) return error.OutputPathOverlap;
        }
    }
}

// ---------------------------------------------------------------------------
// strict JSON + hashing helpers
// ---------------------------------------------------------------------------

pub const JsonParseError = error{
    DuplicateJsonKey,
    NonFiniteJsonValue,
    InvalidJson,
    JsonRootNotObject,
};

fn isIdentByte(c: u8) bool {
    return std.ascii.isAlphanumeric(c) or c == '_';
}

fn tokenAt(text: []const u8, pos: usize, token: []const u8) bool {
    if (!std.mem.startsWith(u8, text[pos..], token)) return false;
    const end = pos + token.len;
    if (end < text.len and isIdentByte(text[end])) return false;
    if (pos > 0 and isIdentByte(text[pos - 1])) return false;
    return true;
}

fn containsNonFiniteJsonToken(text: []const u8) bool {
    var in_string = false;
    var escaped = false;
    var i: usize = 0;
    while (i < text.len) : (i += 1) {
        const c = text[i];
        if (in_string) {
            if (escaped) {
                escaped = false;
            } else if (c == '\\') {
                escaped = true;
            } else if (c == '"') {
                in_string = false;
            }
            continue;
        }
        if (c == '"') {
            in_string = true;
            continue;
        }
        if (tokenAt(text, i, "NaN") or tokenAt(text, i, "Infinity") or tokenAt(text, i, "-Infinity")) {
            return true;
        }
    }
    return false;
}

pub fn parseJsonObjectStrict(allocator: std.mem.Allocator, text: []const u8) !std.json.Parsed(std.json.Value) {
    if (containsNonFiniteJsonToken(text)) return error.NonFiniteJsonValue;
    const parsed = std.json.parseFromSlice(std.json.Value, allocator, text, .{
        .allocate = .alloc_always,
    }) catch |err| {
        if (err == error.OutOfMemory) return error.OutOfMemory;
        if (err == error.DuplicateField) return error.DuplicateJsonKey;
        return error.InvalidJson;
    };
    errdefer parsed.deinit();
    switch (parsed.value) {
        .object => {},
        else => return error.JsonRootNotObject,
    }
    return parsed;
}

pub fn readJsonObject(allocator: std.mem.Allocator, io: std.Io, path: []const u8) !std.json.Parsed(std.json.Value) {
    const text = try readFileAlloc(io, allocator, path, io_limit_json);
    defer allocator.free(text);
    return parseJsonObjectStrict(allocator, text);
}

fn jsonObject(v: std.json.Value) ?std.json.ObjectMap {
    return switch (v) {
        .object => |o| o,
        else => null,
    };
}

fn jsonAsString(v: std.json.Value) ?[]const u8 {
    return switch (v) {
        .string => |s| s,
        else => null,
    };
}

fn jsonAsInt(v: std.json.Value) !i64 {
    return switch (v) {
        .integer => |i| i,
        .float => |f| {
            if (!std.math.isFinite(f) or f < -9.2233720368547758e18 or f >= 9.2233720368547758e18) {
                return error.InvalidJsonValue;
            }
            return @intFromFloat(@trunc(f));
        },
        else => error.InvalidJsonValue,
    };
}

fn jsonAsBool(v: std.json.Value) bool {
    return switch (v) {
        .bool => |b| b,
        .null => false,
        .integer => |i| i != 0,
        .float => |f| f != 0.0,
        .number_string => |s| s.len != 0 and !std.mem.eql(u8, s, "0"),
        .string => |s| s.len != 0,
        .array => |a| a.items.len != 0,
        .object => |o| o.count() != 0,
    };
}

fn jsonStringCoerced(v: std.json.Value) []const u8 {
    return switch (v) {
        .string => |s| s,
        .null => "",
        else => "",
    };
}

fn jsonIntOr(obj: std.json.ObjectMap, key: []const u8, default: i64) !i64 {
    const v = obj.get(key) orelse return default;
    return jsonAsInt(v);
}

fn jsonBoolOr(obj: std.json.ObjectMap, key: []const u8, default: bool) bool {
    const v = obj.get(key) orelse return default;
    return jsonAsBool(v);
}

pub fn sha256BytesHex(bytes: []const u8) [64]u8 {
    var digest: [32]u8 = undefined;
    std.crypto.hash.sha2.Sha256.hash(bytes, &digest, .{});
    return std.fmt.bytesToHex(digest, .lower);
}

pub fn fileDigestHex(io: std.Io, path: []const u8) ![64]u8 {
    var file = try openFileForRead(io, path);
    defer file.close(io);
    var hasher = std.crypto.hash.sha2.Sha256.init(.{});
    var buf: [64 * 1024]u8 = undefined;
    var offset: u64 = 0;
    while (true) {
        const n = try file.readPositionalAll(io, &buf, offset);
        if (n == 0) break;
        hasher.update(buf[0..n]);
        offset += n;
    }
    return std.fmt.bytesToHex(hasher.finalResult(), .lower);
}

fn atomicWriteFile(io: std.Io, path: []const u8, data: []const u8) !void {
    var af = try std.Io.Dir.cwd().createFileAtomic(io, path, .{
        .permissions = .default_file,
        .make_path = true,
        .replace = true,
    });
    defer af.deinit(io);
    try af.file.writeStreamingAll(io, data);
    try af.file.sync(io);
    try af.replace(io);
}

fn stringLessThan(_: void, a: []const u8, b: []const u8) bool {
    return std.mem.order(u8, a, b) == .lt;
}

// ---------------------------------------------------------------------------
// conformance_v6.py: canonical vectors, fault injection, and suite runner
// ---------------------------------------------------------------------------

pub const MANIFEST_FILENAME = "tensor_sha256_manifest.json";
pub const PORTABLE_MANIFEST_FILENAME = "hi2_portable_manifest.json";
pub const FORMAT_VERSION_V60 = "6.0";
pub const FORMAT_VERSION_V61 = "6.1";
pub const FORMAT_VERSION_V62 = "6.2";
pub const FORMAT_VERSION_V63 = "6.3";
pub const SUPPORTED_V6_VERSIONS = [_][]const u8{
    FORMAT_VERSION_V60,
    FORMAT_VERSION_V61,
    FORMAT_VERSION_V62,
    FORMAT_VERSION_V63,
};
pub const SUPPORTED_ROT_IN_V6 = [_]u32{ 128, 256, 512 };
pub const SUPPORTED_ROT_OUT_V6 = [_]u32{ 1, 128 };

pub const PLANT_FAULT_MODES_V6 = [_][]const u8{
    "payload_bit",
    "fine_word",
    "scale_byte",
    "blk_scale_byte",
    "header_rot_in",
    "header_rot_out",
    "tile_code_id",
    "cb3_byte",
    "plain6_bit",
};

pub const ConformanceVector = struct {
    name: []const u8,
    nbytes: usize,
    first8: [8]i8,
    want_dig: []const u8,
};

// Canonical 256-weight conformance vectors from docs/format-spec-v6.md §3.2.
pub const CONFORMANCE_VECTORS_V6 = [_]ConformanceVector{
    .{ .name = "u24_tri_k1p5", .nbytes = 48, .first8 = .{ 9, -7, 0, 0, 5, -4, -12, -1 }, .want_dig = "ac1e0572f3861b42" },
    .{ .name = "u24_tri_k2", .nbytes = 64, .first8 = .{ -3, 7, 3, 4, 0, -6, 2, 1 }, .want_dig = "52aa85572bd6d815" },
    .{ .name = "u24_tri_k2p5", .nbytes = 80, .first8 = .{ -7, 1, 13, -5, 2, -1, -7, 4 }, .want_dig = "af8f8421fa1d2983" },
    .{ .name = "u24_tri_f1_k2p5", .nbytes = 80, .first8 = .{ 13, -11, 4, -4, 9, -8, -16, 3 }, .want_dig = "145bc56c71b4d51a" },
    .{ .name = "u24_tri_f1_k2p5_d6", .nbytes = 80, .first8 = .{ 15, -13, 6, -6, 11, -10, -18, 5 }, .want_dig = "24828e5aec149932" },
    .{ .name = "u24_tri_f1_k2p75_d4", .nbytes = 88, .first8 = .{ -6, -1, 8, -7, 8, -12, 6, 1 }, .want_dig = "934fdeda7cc747ed" },
    .{ .name = "u24_tri_f1_k3_d3", .nbytes = 96, .first8 = .{ 0, 4, 6, 1, 3, -9, -1, 4 }, .want_dig = "23ef2317e0901688" },
    .{ .name = "u24_tri_f1_k3", .nbytes = 96, .first8 = .{ 3, 1, 9, -2, 6, -12, -4, 7 }, .want_dig = "770bf811d8291f78" },
    .{ .name = "u24_tri_k3", .nbytes = 96, .first8 = .{ 12, -4, 6, 9, 3, 9, -5, -8 }, .want_dig = "25556a9638f9285f" },
    .{ .name = "u24_tri_f2_k4_d2", .nbytes = 128, .first8 = .{ 3, 1, 1, 6, 2, -12, 0, 3 }, .want_dig = "1a950769c30e8434" },
    .{ .name = "u24_tri_f2_k4p25_d2", .nbytes = 136, .first8 = .{ 0, -4, -8, 12, -5, 11, -6, -4 }, .want_dig = "6043bbb6b0ba4de4" },
    .{ .name = "u24_ih4s_k3p5_d3", .nbytes = 112, .first8 = .{ 15, -3, 15, -8, 4, -12, 6, 8 }, .want_dig = "033fed9425098676" },
    .{ .name = "u24_ih4s_k3p5", .nbytes = 112, .first8 = .{ 18, -6, 14, -7, 5, -15, 5, 9 }, .want_dig = "ad7b35b9143e64bd" },
    .{ .name = "u24_q2z_k4", .nbytes = 128, .first8 = .{ 0, 2, 6, -7, -3, -9, 7, 2 }, .want_dig = "d31a9430142d0a40" },
    .{ .name = "u24_p3sum_k2", .nbytes = 64, .first8 = .{ -21, 39, 25, -31, -15, -19, 25, 2 }, .want_dig = "c1b9507830961001" },
    .{ .name = "u24_p3sum_k2p75", .nbytes = 88, .first8 = .{ -17, -57, 2, -41, 14, -15, 17, -33 }, .want_dig = "6d03e0a039f15d42" },
    .{ .name = "u24_p3sum_k3", .nbytes = 96, .first8 = .{ -1, 19, 45, -51, 5, -39, 5, 22 }, .want_dig = "2c2f992c43aaa37b" },
    .{ .name = "u24_p3sum_k3p25", .nbytes = 104, .first8 = .{ 24, -57, 40, -27, 1, 17, -43, 65 }, .want_dig = "5a6a7b3427b47734" },
    .{ .name = "u24_p3sum_k3p75", .nbytes = 120, .first8 = .{ -3, -71, -24, -15, -32, 11, 63, -79 }, .want_dig = "9a6bfaf8a0543caf" },
    .{ .name = "u24_p4sum_k3", .nbytes = 96, .first8 = .{ -6, 35, 55, -50, 3, -40, 17, 21 }, .want_dig = "78f1cc447ab39488" },
    .{ .name = "u24_p4sum_k3p25", .nbytes = 104, .first8 = .{ 19, -72, 49, -17, -3, 19, -60, 84 }, .want_dig = "ef8702dc31b044b8" },
    .{ .name = "u24_p4sum_k4p25", .nbytes = 136, .first8 = .{ 33, -86, 23, 9, -49, 45, -14, 38 }, .want_dig = "cce9b77be6282926" },
    .{ .name = "plain6", .nbytes = 192, .first8 = .{ -21, 16, -11, 26, 28, -16, 5, 25 }, .want_dig = "5f6e3a4eeb462ae4" },
    .{ .name = "plain8", .nbytes = 256, .first8 = .{ 11, 48, 85, 122, -97, -60, -23, 14 }, .want_dig = "d343deca35b6990f" },
    .{ .name = "u24_p3sum_f3", .nbytes = 160, .first8 = .{ -27, 15, 31, -43, -33, -7, 13, 20 }, .want_dig = "2140be4f2253a30f" },
    .{ .name = "u24_p4sum_f3", .nbytes = 160, .first8 = .{ -34, 23, 43, -46, -41, -4, 21, 25 }, .want_dig = "8cf88a1ef9a8bf08" },
    .{ .name = "u24_p3sum_f3_k5p25", .nbytes = 168, .first8 = .{ 4, -75, 36, -26, -6, 36, -16, 62 }, .want_dig = "288356f92c63f0a2" },
    .{ .name = "u24_p4sum_f3_k5p25", .nbytes = 168, .first8 = .{ -5, -88, 41, -17, -3, 27, -20, 68 }, .want_dig = "f6ed01b499d707ff" },
    .{ .name = "u24_p3sum_f4", .nbytes = 192, .first8 = .{ -12, 15, 16, -25, -27, -22, 28, 11 }, .want_dig = "1714b5d2d1867f58" },
    .{ .name = "u24_p4sum_f4", .nbytes = 192, .first8 = .{ -14, 23, 23, -22, -33, -24, 41, 13 }, .want_dig = "29b26d1b8709d769" },
    .{ .name = "u24_p3sum_f5", .nbytes = 224, .first8 = .{ -42, 59, 48, -27, -3, -54, 30, 12 }, .want_dig = "17f73364830504d6" },
    .{ .name = "u24_p4sum_f5", .nbytes = 224, .first8 = .{ -36, 55, 45, -10, 3, -46, 29, 11 }, .want_dig = "b74cb219368884c5" },
    .{ .name = "plain7", .nbytes = 224, .first8 = .{ -53, -16, 21, 58, -2, -56, 18, -36 }, .want_dig = "9c143510dc16532c" },
};
pub const CONFORMANCE_VECTOR_COUNT = CONFORMANCE_VECTORS_V6.len;

pub const VectorDigest = struct {
    name: []const u8,
    digest: [16]u8,
};

pub const GoldenVectorResult = struct {
    vectors_verified: usize,
    vector_digests: [CONFORMANCE_VECTOR_COUNT]VectorDigest,
};

pub fn xorshift32U32(allocator: std.mem.Allocator, count: usize, seed: u32) ![]u32 {
    const out = try allocator.alloc(u32, count);
    var x: u32 = if (seed == 0) 1 else seed;
    for (out) |*v| {
        x ^= x << 13;
        x ^= x >> 17;
        x ^= x << 5;
        v.* = x;
    }
    return out;
}

pub fn xorshift32Float(allocator: std.mem.Allocator, count: usize, seed: u32) ![]f32 {
    const raw = try xorshift32U32(allocator, count * 2, seed);
    defer allocator.free(raw);
    const out = try allocator.alloc(f32, count);
    const denom: f64 = 4294967296.0;
    for (0..count) |i| {
        const t0 = @as(f64, @floatFromInt(raw[2 * i])) / denom;
        const t1 = @as(f64, @floatFromInt(raw[2 * i + 1])) / denom;
        out[i] = @floatCast((t0 + t1 - 1.0) * 0.5);
    }
    return out;
}

pub fn xorshift32CodesU8(allocator: std.mem.Allocator, count: usize, mod: u32, seed: u32) ![]u8 {
    const raw = try xorshift32U32(allocator, count, seed);
    defer allocator.free(raw);
    const out = try allocator.alloc(u8, count);
    for (raw, 0..) |v, i| out[i] = @intCast(v % mod);
    return out;
}

pub fn xorshift32CodesSigned(allocator: std.mem.Allocator, count: usize, seed: u32) ![]i8 {
    const raw = try xorshift32U32(allocator, count, seed);
    defer allocator.free(raw);
    const out = try allocator.alloc(i8, count);
    for (raw, 0..) |v, i| {
        const c: i32 = @intCast(v % 255);
        out[i] = @intCast(c - 127);
    }
    return out;
}

pub fn roundHalfEvenF64(x: f64) f64 {
    if (!std.math.isFinite(x)) return x;
    if (@abs(x) >= 4503599627370496.0) return x;
    const floor_v = @floor(x);
    const frac = x - floor_v;
    if (frac == 0.5) {
        const fi: i64 = @intFromFloat(floor_v);
        return if ((fi & 1) == 0) floor_v else floor_v + 1.0;
    }
    return @round(x);
}

pub fn roundHalfEvenF32(x: f32) f32 {
    return @floatCast(roundHalfEvenF64(@floatCast(x)));
}

fn clampF32(x: f32, lo: f32, hi: f32) f32 {
    return @min(@max(x, lo), hi);
}


fn sqrtFinite(x: f64) f64 {
    return if (x <= 0.0) 0.0 else @sqrt(x);
}

fn tensorViewParams(t: Hi2V6TensorView) hi2_v6.DequantParamsV6 {
    return .{
        .rot_in = t.rot_in,
        .rot_out = t.rot_out,
        .outer_svh = t.outer_svh,
        .col_seed = t.col_seed,
        .row_seed = t.row_seed,
        .col_off = t.col_off,
        .row_off = t.row_off,
        .cb3_a = t.cb3_a,
        .cb3_b = t.cb3_b,
        .blk_scale = t.blk_scale,
        .blk_k = t.blk_k,
    };
}

pub const Hi2V6TensorView = struct {
    codes: []const u32,
    tile_off: []const u32,
    tile_code_id: []const u8,
    row_scale: []const f32,
    rows: u32,
    cols: u32,
    rot_in: u16 = 128,
    rot_out: u16 = 1,
    outer_svh: bool = true,
    col_seed: u32 = hi2_v6.SEED_COL,
    row_seed: u32 = hi2_v6.SEED_ROW_V6,
    col_off: u32 = 0,
    row_off: u32 = 0,
    cb3_a: ?[8]i8 = null,
    cb3_b: ?[8]i8 = null,
    blk_scale: ?[]const u16 = null,
    blk_k: u32 = 0,
    slim: bool = false,
};

fn dequantizeViewF64(allocator: std.mem.Allocator, t: Hi2V6TensorView) ![]f64 {
    return hi2_v6.dequantizeLinearV6F64(
        allocator,
        t.codes,
        t.tile_off,
        t.tile_code_id,
        t.row_scale,
        t.rows,
        t.cols,
        tensorViewParams(t),
    );
}

fn dequantizeViewF32(allocator: std.mem.Allocator, t: Hi2V6TensorView) ![]f32 {
    const w64 = try dequantizeViewF64(allocator, t);
    defer allocator.free(w64);
    const out = try allocator.alloc(f32, w64.len);
    for (w64, 0..) |v, i| out[i] = @floatCast(v);
    return out;
}

fn validateSupportedRotParams(rows: u32, cols: u32, rot_in: u32, rot_out: u32) !void {
    var ok_in = false;
    for (SUPPORTED_ROT_IN_V6) |v| {
        if (v == rot_in) ok_in = true;
    }
    var ok_out = false;
    for (SUPPORTED_ROT_OUT_V6) |v| {
        if (v == rot_out) ok_out = true;
    }
    if (!ok_in or !ok_out) return error.InvalidRotParams;
    if (rows == 0 or (rows % 16) != 0) return error.InvalidRotParams;
    if (cols == 0 or (cols % rot_in) != 0) return error.InvalidRotParams;
    if (rot_out > 1 and (rows % rot_out) != 0) return error.InvalidRotParams;
}


/// Rotate one 2-D f64 matrix in place: per row, apply sign flips then the
/// normalized FWHT in `tile`-wide blocks. Matches `transform.rot_1d` with the
/// shared `hi2_v6` FWHT primitive.
fn rot1dF64InPlace(allocator: std.mem.Allocator, data: []f64, rows: usize, cols: usize, tile: usize, col_seed: u32, col_off: u32) !void {
    if (cols == 0 or cols % tile != 0 or data.len != rows * cols) return error.InvalidRotation;
    _ = allocator;
    for (0..rows) |r| {
        const row = data[r * cols ..][0..cols];
        for (0..cols) |c| {
            row[c] *= hi2_v6.pwSgnF64(col_off + @as(u32, @intCast(c)), col_seed);
        }
        hi2_v6.fwhtTileInplaceF64(row, @intCast(tile));
    }
}


fn rotRows1dF64InPlace(allocator: std.mem.Allocator, data: []f64, rows: usize, cols: usize, tile: usize, row_seed: u32, row_off: u32) !void {
    if (rows == 0 or rows % tile != 0 or data.len != rows * cols) return error.InvalidRotation;
    const tmp = try allocator.alloc(f64, rows);
    defer allocator.free(tmp);
    for (0..cols) |c| {
        for (0..rows) |r| {
            tmp[r] = data[r * cols + c] * hi2_v6.pwSgnF64(row_off + @as(u32, @intCast(r)), row_seed);
        }
        hi2_v6.fwhtTileInplaceF64(tmp, @intCast(tile));
        for (0..rows) |r| data[r * cols + c] = tmp[r];
    }
}

fn rot1dF32(allocator: std.mem.Allocator, data: []f32, rows: usize, cols: usize, tile: usize, col_seed: u32, col_off: u32) !void {
    const work = try allocator.alloc(f64, data.len);
    defer allocator.free(work);
    for (data, 0..) |v, i| work[i] = @floatCast(v);
    try rot1dF64InPlace(allocator, work, rows, cols, tile, col_seed, col_off);
    for (work, 0..) |v, i| data[i] = @floatCast(v);
}

fn rotRows1dF32(allocator: std.mem.Allocator, data: []f32, rows: usize, cols: usize, tile: usize, row_seed: u32, row_off: u32) !void {
    const work = try allocator.alloc(f64, data.len);
    defer allocator.free(work);
    for (data, 0..) |v, i| work[i] = @floatCast(v);
    try rotRows1dF64InPlace(allocator, work, rows, cols, tile, row_seed, row_off);
    for (work, 0..) |v, i| data[i] = @floatCast(v);
}

fn unrotOutputF64InPlace(data: []f64, m: usize, rows: usize, tile: usize, row_seed: u32, row_off: u32) !void {
    if (rows == 0 or rows % tile != 0 or data.len != m * rows) return error.InvalidRotation;
    for (0..m) |mi| {
        const row = data[mi * rows ..][0..rows];
        hi2_v6.fwhtTileInplaceF64(row, @intCast(tile));
        for (0..rows) |r| {
            row[r] *= hi2_v6.pwSgnF64(row_off + @as(u32, @intCast(r)), row_seed);
        }
    }
}

fn rowStdF32(row: []const f32) f32 {
    if (row.len < 2) return 0.0;
    var sum: f64 = 0.0;
    for (row) |v| sum += @floatCast(v);
    const mean = sum / @as(f64, @floatFromInt(row.len));
    var acc: f64 = 0.0;
    for (row) |v| {
        const d = @as(f64, @floatCast(v)) - mean;
        acc += d * d;
    }
    const variance = acc / @as(f64, @floatFromInt(row.len - 1));
    return @floatCast(sqrtFinite(variance));
}

fn rowAmaxF32(row: []const f32) f32 {
    var mx: f32 = 0.0;
    for (row) |v| mx = @max(mx, @abs(v));
    return mx;
}

fn maxAbsDiffF64(a: []const f64, b: []const f64) f64 {
    var mx: f64 = 0.0;
    for (a, b) |va, vb| {
        if (!std.math.isFinite(va) or !std.math.isFinite(vb)) return std.math.inf(f64);
        mx = @max(mx, @abs(va - vb));
    }
    return mx;
}

fn mseF64(a: []const f64, b: []const f64) f64 {
    var acc: f64 = 0.0;
    for (a, b) |va, vb| {
        const d = va - vb;
        acc += d * d;
    }
    return acc / @as(f64, @floatFromInt(a.len));
}

fn allFiniteF64(values: []const f64) bool {
    for (values) |v| {
        if (!std.math.isFinite(v)) return false;
    }
    return true;
}


/// Build a row-major [rows, cols] f64 matrix from a v6 tensor view's q codes,
/// applying per-block row scales and rotations exactly like the a16 reference.
fn referenceLinearA16F64(
    allocator: std.mem.Allocator,
    x: []const f32,
    t: Hi2V6TensorView,
    m_tokens: u32,
) ![]f64 {
    const m: usize = m_tokens;
    const rows: usize = t.rows;
    const cols: usize = t.cols;
    if (x.len != m * cols or t.row_scale.len != rows) return error.LengthMismatch;
    const q_i8 = try hi2_v6.decodeTilesV6(allocator, t.codes, t.tile_off, t.tile_code_id, t.rows, t.cols, t.cb3_a, t.cb3_b, true);
    defer allocator.free(q_i8);

    const x_rot = try allocator.alloc(f64, m * cols);
    defer allocator.free(x_rot);
    for (0..m) |mi| {
        const src = x[mi * cols ..][0..cols];
        const dst = x_rot[mi * cols ..][0..cols];
        for (0..cols) |c| {
            dst[c] = @as(f64, @floatCast(src[c])) * hi2_v6.pwSgnF64(t.col_off + @as(u32, @intCast(c)), t.col_seed);
        }
        hi2_v6.fwhtTileInplaceF64(dst, t.rot_in);
    }
    // Activation f16 rounding matches reference_linear_v6's a16 path.
    const x_f16 = try allocator.alloc(f64, m * cols);
    defer allocator.free(x_f16);
    for (x_rot, 0..) |v, i| {
        const h: f16 = @floatCast(v);
        x_f16[i] = @floatCast(h);
    }

    const q_f16 = try allocator.alloc(f64, rows * cols);
    defer allocator.free(q_f16);
    for (q_i8, 0..) |q, i| {
        const h: f16 = @floatFromInt(q);
        q_f16[i] = @floatCast(h);
    }

    const y_rot = try allocator.alloc(f64, m * rows);
    defer allocator.free(y_rot);
    if (t.blk_scale) |bs| {
        const n_bk: usize = cols / t.blk_k;
        if (bs.len != rows * n_bk) return error.InvalidBlkScale;
        for (0..m) |mi| {
            for (0..rows) |r| {
                var sum: f64 = 0.0;
                for (0..n_bk) |b| {
                    var acc: f64 = 0.0;
                    const c0 = b * @as(usize, @intCast(t.blk_k));
                    const c1 = c0 + @as(usize, @intCast(t.blk_k));
                    for (c0..c1) |c| {
                        acc += x_f16[mi * cols + c] * q_f16[r * cols + c];
                    }
                    sum += acc * hi2_v6.f16BitsToF64(bs[r * n_bk + b]);
                }
                y_rot[mi * rows + r] = sum;
            }
        }
    } else {
        for (0..m) |mi| {
            for (0..rows) |r| {
                var acc: f64 = 0.0;
                for (0..cols) |c| {
                    acc += x_f16[mi * cols + c] * q_f16[r * cols + c];
                }
                y_rot[mi * rows + r] = acc;
            }
        }
    }

    if (t.outer_svh) {
        if (t.rot_out > 1) {
            try unrotOutputF64InPlace(y_rot, m, rows, t.rot_out, t.row_seed, t.row_off);
        }
        for (0..m) |mi| {
            for (0..rows) |r| {
                y_rot[mi * rows + r] *= @as(f64, @floatCast(t.row_scale[r]));
            }
        }
    } else {
        for (0..m) |mi| {
            for (0..rows) |r| {
                y_rot[mi * rows + r] *= @as(f64, @floatCast(t.row_scale[r]));
            }
        }
        if (t.rot_out > 1) {
            try unrotOutputF64InPlace(y_rot, m, rows, t.rot_out, t.row_seed, t.row_off);
        }
    }
    return allocator.dupe(f64, y_rot);
}

fn referenceLinearXWTransposeF64(allocator: std.mem.Allocator, x: []const f32, w: []const f64, m: usize, rows: usize, cols: usize) ![]f64 {
    if (x.len != m * cols or w.len != rows * cols) return error.LengthMismatch;
    const y = try allocator.alloc(f64, m * rows);
    for (0..m) |mi| {
        for (0..rows) |r| {
            var acc: f64 = 0.0;
            for (0..cols) |c| {
                acc += @as(f64, @floatCast(x[mi * cols + c])) * w[r * cols + c];
            }
            y[mi * rows + r] = acc;
        }
    }
    return y;
}

fn packTilesPlain6(q: []const i8, rows: usize, cols: usize, out_codes: []u32) !void {
    const n_rt = rows / 16;
    const n_kt = cols / 16;
    if (q.len != rows * cols or out_codes.len != n_rt * n_kt * 48) return error.InvalidTileElements;
    var tile_q: [256]i8 = undefined;
    var words: [48]u32 = undefined;
    var tid: usize = 0;
    for (0..n_rt) |rt| {
        for (0..n_kt) |kt| {
            for (0..16) |tr| {
                const src = (rt * 16 + tr) * cols + kt * 16;
                @memcpy(tile_q[tr * 16 ..][0..16], q[src..][0..16]);
            }
            try codecs_extra.packPlain6Tile(tile_q[0..], words[0..]);
            @memcpy(out_codes[tid * 48 ..][0..48], words[0..]);
            tid += 1;
        }
    }
}

/// Encode a rotated normalized matrix into a plain6 quantized v6 view. Shared
/// packing lives in codecs_extra; this helper only computes row scales and q.
fn encodePlain6Tensor(
    allocator: std.mem.Allocator,
    w: []const f32,
    rows: u32,
    cols: u32,
    rot_in: u16,
    rot_out: u16,
    outer_svh: bool,
    blk_scale_mode: bool,
) !Hi2V6TensorView {
    const r: usize = rows;
    const k: usize = cols;
    const tile: usize = rot_in;
    const n_rt = r / 16;
    const n_kt = k / 16;
    const n_tiles = n_rt * n_kt;

    const w_n = try allocator.alloc(f32, r * k);
    defer allocator.free(w_n);
    const svh = try allocator.alloc(f32, r);
    defer allocator.free(svh);
    const row_scale = try allocator.alloc(f32, r);
    errdefer allocator.free(row_scale);

    for (0..r) |ri| {
        const row = w[ri * k ..][0..k];
        const std_raw = rowStdF32(row);
        svh[ri] = @max(std_raw, 1e-6);
        for (0..k) |c| w_n[ri * k + c] = row[c] / svh[ri];
    }
    try rot1dF32(allocator, w_n, r, k, tile, hi2_v6.SEED_COL, 0);
    if (rot_out > 1) {
        try rotRows1dF32(allocator, w_n, r, k, rot_out, hi2_v6.SEED_ROW_V6, 0);
    }

    const q_i8 = try allocator.alloc(i8, r * k);
    errdefer allocator.free(q_i8);
    var blk_scale_out: ?[]u16 = null;
    var blk_k_out: u32 = 0;
    if (blk_scale_mode) {
        const n_bk: usize = k / tile;
        blk_k_out = @intCast(tile);
        const blk_raw = try allocator.alloc(f32, r * n_bk);
        defer allocator.free(blk_raw);
        const bs_bits = try allocator.alloc(u16, r * n_bk);
        errdefer allocator.free(bs_bits);
        for (0..r) |ri| {
            for (0..n_bk) |b| {
                const seg = w_n[ri * k + b * tile ..][0..tile];
                var amax: f32 = 0.0;
                for (seg) |v| amax = @max(amax, @abs(v));
                const raw_scale = @max(amax / 31.0, 1e-12);
                blk_raw[ri * n_bk + b] = raw_scale;
                for (seg, 0..) |v, j| {
                    const qv = roundHalfEvenF32(v / raw_scale);
                    q_i8[ri * k + b * tile + j] = @intFromFloat(clampF32(qv, -31.0, 31.0));
                }
            }
            var mean: f32 = 0.0;
            for (0..n_bk) |b| mean += blk_raw[ri * n_bk + b];
            mean /= @floatFromInt(n_bk);
            const base_r = @max(mean, 1e-12);
            row_scale[ri] = svh[ri] * base_r;
            for (0..n_bk) |b| {
                const ratio = clampF32(blk_raw[ri * n_bk + b] / base_r, 1e-4, 65504.0);
                const h: f16 = @floatCast(ratio);
                bs_bits[ri * n_bk + b] = @bitCast(h);
            }
        }
        blk_scale_out = bs_bits;
    } else {
        const amax = try allocator.alloc(f32, r);
        defer allocator.free(amax);
        for (0..r) |ri| {
            const row = w_n[ri * k ..][0..k];
            amax[ri] = rowAmaxF32(row);
            const raw_scale = amax[ri] / 31.0;
            row_scale[ri] = svh[ri] * raw_scale;
            for (0..k) |c| {
                const qv = if (raw_scale > 0.0) roundHalfEvenF32(row[c] / raw_scale) else 0.0;
                q_i8[ri * k + c] = @intFromFloat(clampF32(qv, -31.0, 31.0));
            }
        }
    }

    const codes = try allocator.alloc(u32, n_tiles * 48);
    errdefer allocator.free(codes);
    try packTilesPlain6(q_i8, r, k, codes);
    const tile_off = try allocator.alloc(u32, n_tiles + 1);
    errdefer allocator.free(tile_off);
    for (0..n_tiles + 1) |i| tile_off[i] = @intCast(i * 48);
    const tile_code_id = try allocator.alloc(u8, n_tiles);
    const plain6_id = hi2_v6.codeIdByName("plain6").?;
    @memset(tile_code_id, plain6_id);

    return Hi2V6TensorView{
        .codes = codes,
        .tile_off = tile_off,
        .tile_code_id = tile_code_id,
        .row_scale = row_scale,
        .rows = rows,
        .cols = cols,
        .rot_in = rot_in,
        .rot_out = rot_out,
        .outer_svh = outer_svh,
        .blk_scale = blk_scale_out,
        .blk_k = blk_k_out,
    };
}

pub const StackedV6Tensors = struct {
    codes: []u32,
    tile_off: []u32,
    tile_code_id: []u8,
    row_scale: []f32,
    part_off: []u32,
    cb3_a: ?[][8]i8 = null,
    cb3_b: ?[][8]i8 = null,
    blk_scale: ?[]u16 = null,
    blk_k: u32 = 0,
    slim: bool = false,
};

/// Free a stack produced by `buildStackV6`. Split views own only their derived
/// tile_off slices; see `SplitStackResult.deinit`.
pub fn freeStackedV6(allocator: std.mem.Allocator, stacked: StackedV6Tensors) void {
    allocator.free(stacked.codes);
    allocator.free(stacked.tile_off);
    allocator.free(stacked.tile_code_id);
    allocator.free(stacked.row_scale);
    allocator.free(stacked.part_off);
    if (stacked.cb3_a) |v| allocator.free(v);
    if (stacked.cb3_b) |v| allocator.free(v);
    if (stacked.blk_scale) |v| allocator.free(v);
}

/// Port of `build_stack_v6`: concatenate experts/parts into serialized fields.
pub fn buildStackV6(
    allocator: std.mem.Allocator,
    experts: []const []const Hi2V6TensorView,
) !StackedV6Tensors {
    if (experts.len == 0 or experts[0].len == 0) return error.EmptyV6Stack;
    const nparts = experts[0].len;
    const first = experts[0][0];
    const k = first.cols;
    const has_cb3 = first.cb3_a != null;
    const has_blk = first.blk_scale != null;
    const blk_k = first.blk_k;

    var n_pieces: usize = 0;
    for (experts) |parts| {
        if (parts.len != nparts) return error.InconsistentStackParts;
        for (parts) |p| {
            if (p.cols != k) return error.InconsistentStackCols;
            if (p.rot_in != first.rot_in or p.rot_out != first.rot_out or
                p.outer_svh != first.outer_svh or p.col_seed != first.col_seed or
                p.row_seed != first.row_seed or p.col_off != first.col_off or
                p.row_off != first.row_off) return error.InconsistentStackTransform;
            if ((p.cb3_a != null) != has_cb3 or (p.cb3_b != null) != has_cb3) {
                return error.InconsistentStackCb3;
            }
            if ((p.blk_scale != null) != has_blk or p.blk_k != blk_k) {
                return error.InconsistentStackBlkScale;
            }
            n_pieces += 1;
        }
    }

    var total_codes: usize = 0;
    var total_tiles: usize = 0;
    var total_rows: usize = 0;
    var total_blk: usize = 0;
    for (experts) |parts| {
        for (parts) |p| {
            if (p.tile_off.len == 0 or p.tile_off[0] != 0) return error.InvalidTileOff;
            const last: usize = p.tile_off[p.tile_off.len - 1];
            if (last != p.codes.len) return error.InvalidTileOff;
            if (p.tile_code_id.len != p.tile_off.len - 1) return error.InvalidTileOffsetLength;
            total_codes = std.math.add(usize, total_codes, last) catch return error.TileOffsetOverflow;
            total_tiles = std.math.add(usize, total_tiles, p.tile_off.len - 1) catch return error.TileOffsetOverflow;
            total_rows = std.math.add(usize, total_rows, p.rows) catch return error.TileOffsetOverflow;
            if (p.blk_scale) |bs| {
                total_blk = std.math.add(usize, total_blk, bs.len) catch return error.TileOffsetOverflow;
            }
        }
    }
    if (total_codes > std.math.maxInt(i32) or total_tiles > std.math.maxInt(i32) or
        total_rows > std.math.maxInt(u32) or total_blk > std.math.maxInt(usize) / 2)
    {
        return error.TileOffsetOverflow;
    }

    const stacked_codes = try allocator.alloc(u32, total_codes);
    errdefer allocator.free(stacked_codes);
    const stacked_tile_off = try allocator.alloc(u32, total_tiles + 1);
    errdefer allocator.free(stacked_tile_off);
    const stacked_tile_code_id = try allocator.alloc(u8, total_tiles);
    errdefer allocator.free(stacked_tile_code_id);
    const stacked_row_scale = try allocator.alloc(f32, total_rows);
    errdefer allocator.free(stacked_row_scale);
    const stacked_part_off = try allocator.alloc(u32, n_pieces + 1);
    errdefer allocator.free(stacked_part_off);
    const stacked_blk_scale = if (has_blk) try allocator.alloc(u16, total_blk) else null;
    errdefer if (stacked_blk_scale) |v| allocator.free(v);
    var stacked_cb3_a: ?[][8]i8 = null;
    var stacked_cb3_b: ?[][8]i8 = null;
    if (has_cb3) {
        stacked_cb3_a = try allocator.alloc([8]i8, n_pieces);
        errdefer allocator.free(stacked_cb3_a.?);
        stacked_cb3_b = try allocator.alloc([8]i8, n_pieces);
        errdefer allocator.free(stacked_cb3_b.?);
    }
    var stacked = StackedV6Tensors{
        .codes = stacked_codes,
        .tile_off = stacked_tile_off,
        .tile_code_id = stacked_tile_code_id,
        .row_scale = stacked_row_scale,
        .part_off = stacked_part_off,
        .cb3_a = stacked_cb3_a,
        .cb3_b = stacked_cb3_b,
        .blk_scale = stacked_blk_scale,
        .blk_k = blk_k,
    };

    var codes_pos: usize = 0;
    var tile_pos: usize = 0;
    var row_pos: usize = 0;
    var blk_pos: usize = 0;
    var piece_idx: usize = 0;
    stacked.tile_off[0] = 0;
    stacked.part_off[0] = 0;
    for (experts) |parts| {
        for (parts) |p| {
            const piece_codes = p.codes.len;
            @memcpy(stacked.codes[codes_pos ..][0..piece_codes], p.codes);
            const n_tiles = p.tile_off.len - 1;
            for (0..n_tiles) |t| {
                stacked.tile_off[tile_pos + t] = @intCast(p.tile_off[t] + codes_pos);
            }
            if (n_tiles > 0) stacked.tile_off[tile_pos + n_tiles] = @intCast(codes_pos + piece_codes);
            @memcpy(stacked.tile_code_id[tile_pos ..][0..n_tiles], p.tile_code_id);
            @memcpy(stacked.row_scale[row_pos..][0..p.rows], p.row_scale);
            if (has_cb3) {
                stacked.cb3_a.?[piece_idx] = p.cb3_a.?;
                stacked.cb3_b.?[piece_idx] = p.cb3_b.?;
            }
            if (p.blk_scale) |bs| {
                @memcpy(stacked.blk_scale.?[blk_pos..][0..bs.len], bs);
                blk_pos += bs.len;
            }
            codes_pos += piece_codes;
            tile_pos += n_tiles;
            row_pos += p.rows;
            stacked.part_off[piece_idx + 1] = @intCast(row_pos);
            piece_idx += 1;
        }
    }
    stacked.tile_off[total_tiles] = @intCast(total_codes);
    return stacked;
}

pub const SplitParams = struct {
    rot_in: u16 = 128,
    rot_out: u16 = 1,
    outer_svh: bool = true,
    col_seed: u32 = hi2_v6.SEED_COL,
    row_seed: u32 = hi2_v6.SEED_ROW_V6,
    col_off: u32 = 0,
    row_off: u32 = 0,
};

pub const SplitPart = struct {
    view: Hi2V6TensorView,
    owned_tile_off: ?[]u32 = null,
};

pub const SplitStackResult = struct {
    parts: []SplitPart,
    nparts: usize,

    pub fn expertPart(self: *const SplitStackResult, expert: usize, part: usize) Hi2V6TensorView {
        return self.parts[expert * self.nparts + part].view;
    }

    pub fn deinit(self: *SplitStackResult, allocator: std.mem.Allocator) void {
        for (self.parts) |part| {
            if (part.owned_tile_off) |buf| allocator.free(buf);
        }
        allocator.free(self.parts);
        self.* = undefined;
    }
};

/// Port of `split_stack_v6`: inverse of `buildStackV6`. `stacked.blk_k` carries
/// the inferred block width (k / blk_scale.shape[1]) from the serialized shape.
pub fn splitStackV6(
    allocator: std.mem.Allocator,
    stacked: StackedV6Tensors,
    nparts: usize,
    params: SplitParams,
) !SplitStackResult {
    if (nparts == 0) return error.InvalidStackParts;
    if (stacked.part_off.len < 2) return error.InvalidStackPartOff;
    if ((stacked.part_off.len - 1) % nparts != 0) return error.InvalidStackPartOff;
    const e_count = (stacked.part_off.len - 1) / nparts;
    const r_tot: usize = stacked.part_off[stacked.part_off.len - 1];
    if (r_tot == 0 or (r_tot % 16) != 0) return error.InvalidStackRows;
    if (r_tot > std.math.maxInt(u32)) return error.InvalidStackRows;
    const n_rt_tot = r_tot / 16;
    if (stacked.tile_code_id.len % n_rt_tot != 0) return error.InvalidStackTileIds;
    const n_kt = stacked.tile_code_id.len / n_rt_tot;
    const k_usize = std.math.mul(usize, n_kt, 16) catch return error.InvalidStackTileIds;
    if (k_usize == 0 or k_usize > std.math.maxInt(u32)) return error.InvalidStackTileIds;
    const k: u32 = @intCast(k_usize);
    if (stacked.row_scale.len < r_tot) return error.InvalidStackRowScale;

    const has_cb3 = stacked.cb3_a != null and stacked.cb3_b != null;
    const has_blk = stacked.blk_scale != null;
    var blk_k: u32 = 0;
    var n_bk: usize = 0;
    if (has_blk) {
        blk_k = stacked.blk_k;
        if (blk_k == 0 or k % blk_k != 0) return error.InvalidBlkScale;
        n_bk = @as(usize, k) / blk_k;
        try hi2_v6.validateBlkScale(stacked.blk_scale, 1, @intCast(r_tot), k, params.rot_in, blk_k);
    }
    if (has_cb3 and (stacked.cb3_a.?.len < e_count * nparts or stacked.cb3_b.?.len < e_count * nparts)) {
        return error.InvalidStackCb3;
    }

    const parts = try allocator.alloc(SplitPart, e_count * nparts);
    var built: usize = 0;
    errdefer {
        for (parts[0..built]) |p| {
            if (p.owned_tile_off) |buf| allocator.free(buf);
        }
        allocator.free(parts);
    }
    if (stacked.tile_off.len < 1 or stacked.tile_off[0] != 0) return error.InvalidStackTileOff;
    for (0..e_count) |_| {
        for (0..nparts) |_| {
            const idx = built;
            const r0: usize = stacked.part_off[idx];
            const r1: usize = stacked.part_off[idx + 1];
            if (r0 > r1 or r1 > r_tot or (r0 % 16) != 0 or (r1 % 16) != 0) return error.InvalidStackPartOff;
            const t0 = (r0 / 16) * n_kt;
            const t1 = (r1 / 16) * n_kt;
            if (t1 >= stacked.tile_code_id.len + 1 or t0 > t1) return error.InvalidStackTileIds;
            if (t1 + 1 > stacked.tile_off.len) return error.InvalidStackTileOff;
            const w0: usize = stacked.tile_off[t0];
            const w1: usize = stacked.tile_off[t1];
            if (w0 > w1 or w1 > stacked.codes.len) return error.InvalidStackTileOff;
            const toff = try allocator.dupe(u32, stacked.tile_off[t0 .. t1 + 1]);
            errdefer allocator.free(toff);
            for (toff) |*v| {
                if (v.* < w0) return error.InvalidStackTileOff;
                v.* -= @intCast(w0);
            }
            var cb_a: ?[8]i8 = null;
            var cb_b: ?[8]i8 = null;
            if (has_cb3) {
                cb_a = stacked.cb3_a.?[idx];
                cb_b = stacked.cb3_b.?[idx];
            }
            var bs_slice: ?[]const u16 = null;
            if (has_blk) {
                if (r1 * n_bk > stacked.blk_scale.?.len or r0 * n_bk > stacked.blk_scale.?.len) {
                    return error.InvalidBlkScale;
                }
                bs_slice = stacked.blk_scale.?[r0 * n_bk .. r1 * n_bk];
            }
            parts[built] = .{
                .owned_tile_off = toff,
                .view = .{
                    .codes = stacked.codes[w0..w1],
                    .tile_off = toff,
                    .tile_code_id = stacked.tile_code_id[t0..t1],
                    .row_scale = stacked.row_scale[r0..r1],
                    .rows = @intCast(r1 - r0),
                    .cols = k,
                    .rot_in = params.rot_in,
                    .rot_out = params.rot_out,
                    .outer_svh = params.outer_svh,
                    .col_seed = params.col_seed,
                    .row_seed = params.row_seed,
                    .col_off = params.col_off,
                    .row_off = params.row_off,
                    .cb3_a = cb_a,
                    .cb3_b = cb_b,
                    .blk_scale = bs_slice,
                    .blk_k = blk_k,
                    .slim = stacked.slim,
                },
            };
            built += 1;
        }
    }
    return .{ .parts = parts, .nparts = nparts };
}

fn decodeConformanceVector(allocator: std.mem.Allocator, v: ConformanceVector, words: []const u32) ![256]i8 {
    _ = allocator;
    const cid = hi2_v6.codeIdByName(v.name) orelse return error.UnknownHi2V6CodeId;
    const spec = try hi2_v6.codeSpec(cid);
    if (words.len != spec.n_words or v.nbytes != spec.n_words * 4) return error.InvalidVectorLength;
    var out: [256]i8 = undefined;
    try hi2_v6.decodeTileV6(cid, words, null, null, false, &out);
    return out;
}

/// Port of `_verify_golden_vectors_v6`: run canonical vectors plus rotate /
/// dequantize / parity / stack / cb3 controls. All failure modes return an
/// error; `plant_fault` selects a negative control that must trigger one.
pub fn verifyGoldenVectorsV6(allocator: std.mem.Allocator, plant_fault: ?[]const u8) !GoldenVectorResult {
    if (plant_fault) |fault| {
        var known = false;
        for (PLANT_FAULT_MODES_V6) |mode| {
            if (std.mem.eql(u8, mode, fault)) known = true;
        }
        if (!known) return error.InvalidPlantFault;
    }

    var arena_state = std.heap.ArenaAllocator.init(allocator);
    defer arena_state.deinit();
    const arena = arena_state.allocator();

    var digests: [CONFORMANCE_VECTOR_COUNT]VectorDigest = undefined;
    // ---- canonical 256-weight vectors ----
    for (CONFORMANCE_VECTORS_V6, 0..) |v, vi| {
        const raw = try arena.alloc(u8, v.nbytes);
        for (raw, 0..) |*b, i| b.* = @intCast((37 * i + 11) & 0xFF);
        const spec = try hi2_v6.codeSpec(hi2_v6.codeIdByName(v.name) orelse return error.UnknownHi2V6CodeId);
        const n_words: usize = spec.n_words;
        const words = try arena.alloc(u32, n_words);
        for (0..n_words) |wi| {
            words[wi] = std.mem.readInt(u32, raw[wi * 4 ..][0..4], .little);
        }
        if (plant_fault) |fault| {
            if (std.mem.eql(u8, fault, "payload_bit") and std.mem.eql(u8, v.name, "u24_tri_k2")) {
                words[0] ^= 1;
            }
            if (std.mem.eql(u8, fault, "fine_word") and std.mem.eql(u8, v.name, "u24_tri_f1_k3")) {
                words[n_words - 1] ^= 1;
            }
        }
        const out = try decodeConformanceVector(arena, v, words);
        for (0..8) |i| {
            if (out[i] != v.first8[i]) return error.ConformanceVectorFirst8Mismatch;
        }
        const out_bytes: []const u8 = std.mem.sliceAsBytes(out[0..]);
        const hex = sha256BytesHex(out_bytes);
        if (!std.mem.eql(u8, hex[0..16], v.want_dig)) return error.ConformanceVectorDigestMismatch;
        digests[vi] = .{ .name = v.name, .digest = hex[0..16].* };
    }

    // ---- plain6/7/8 roundtrip and bad-sentinel rejection ----
    {
        const plain6_id = hi2_v6.codeIdByName("plain6").?;
        const raw6 = try xorshift32CodesU8(arena, 8 * 256, 63, 0x6060);
        const src6 = try arena.alloc(i8, 8 * 256);
        for (raw6, 0..) |c, i| src6[i] = @intCast(@as(i32, @intCast(c)) - 31);
        const packed6 = try arena.alloc(u32, 8 * 48);
        for (0..8) |t| try codecs_extra.packPlain6Tile(src6[t * 256 ..][0..256], packed6[t * 48 ..][0..48]);
        if (plant_fault) |fault| {
            if (std.mem.eql(u8, fault, "plain6_bit")) packed6[0] ^= 1;
        }
        var got6: [256]i8 = undefined;
        for (0..8) |t| {
            try hi2_v6.decodeTileV6(plain6_id, packed6[t * 48 ..][0..48], null, null, true, &got6);
            if (!std.mem.eql(i8, src6[t * 256 ..][0..256], &got6)) return error.Plain6RoundtripMismatch;
        }
        const bad6: [256]i8 = @splat(-32);
        if (codecs_extra.packPlain6Tile(bad6[0..], packed6[0..48])) |_| return error.Plain6BadSentinelAccepted else |err| {
            if (err != error.InvalidPlainValue) return err;
        }

        const plain7_id = hi2_v6.codeIdByName("plain7").?;
        const raw7 = try xorshift32CodesU8(arena, 6 * 256, 127, 0x7070);
        const src7 = try arena.alloc(i8, 6 * 256);
        for (raw7, 0..) |c, i| src7[i] = @intCast(@as(i32, @intCast(c)) - 63);
        const packed7 = try arena.alloc(u32, 6 * 56);
        for (0..6) |t| try codecs_extra.packPlain7Tile(src7[t * 256 ..][0..256], packed7[t * 56 ..][0..56]);
        var got7: [256]i8 = undefined;
        for (0..6) |t| {
            try hi2_v6.decodeTileV6(plain7_id, packed7[t * 56 ..][0..56], null, null, true, &got7);
            if (!std.mem.eql(i8, src7[t * 256 ..][0..256], &got7)) return error.Plain7RoundtripMismatch;
        }
        const bad7: [256]i8 = @splat(-64);
        if (codecs_extra.packPlain7Tile(bad7[0..], packed7[0..56])) |_| return error.Plain7BadSentinelAccepted else |err| {
            if (err != error.InvalidPlainValue) return err;
        }

        const plain8_id = hi2_v6.codeIdByName("plain8").?;
        const src8 = try xorshift32CodesSigned(arena, 4 * 256, 0x8080);
        const packed8 = try arena.alloc(u32, 4 * 64);
        for (0..4) |t| try codecs_extra.packPlain8Tile(src8[t * 256 ..][0..256], packed8[t * 64 ..][0..64]);
        var got8: [256]i8 = undefined;
        for (0..4) |t| {
            try hi2_v6.decodeTileV6(plain8_id, packed8[t * 64 ..][0..64], null, null, true, &got8);
            if (!std.mem.eql(i8, src8[t * 256 ..][0..256], &got8)) return error.Plain8RoundtripMismatch;
        }
        const bad8: [256]i8 = @splat(-128);
        if (codecs_extra.packPlain8Tile(bad8[0..], packed8[0..64])) |_| return error.Plain8BadSentinelAccepted else |err| {
            if (err != error.InvalidPlainValue) return err;
        }
    }

    // ---- rotation / dequantize / a16 / a8 parity on all rot_in sizes ----
    for (SUPPORTED_ROT_IN_V6) |rot_in_u32| {
        const rot_in: u16 = @intCast(rot_in_u32);
        const rot_out: u16 = if (rot_in == 128) 128 else 1;
        const rows: u32 = 128;
        const cols: u32 = 512;
        const r: usize = rows;
        const k: usize = cols;
        const w = try xorshift32Float(arena, r * k, 0x900 + rot_in);
        var t = try encodePlain6Tensor(arena, w, rows, cols, rot_in, rot_out, true, false);
        if (plant_fault) |fault| {
            if (std.mem.eql(u8, fault, "header_rot_in") and rot_in == 256) {
                t.rot_in = 128;
            }
            if (std.mem.eql(u8, fault, "header_rot_out") and rot_in == 128) {
                t.rot_out = 1;
            }
            if (std.mem.eql(u8, fault, "tile_code_id") and rot_in == 128) {
                const id_copy = try arena.dupe(u8, t.tile_code_id);
                id_copy[0] = hi2_v6.codeIdByName("u24_tri_k2").?;
                t.tile_code_id = id_copy;
            }
            if (std.mem.eql(u8, fault, "scale_byte") and rot_in == 128) {
                const rs_copy = try arena.dupe(f32, t.row_scale);
                const bits: u32 = @as(u32, @bitCast(rs_copy[0])) ^ (1 << 30);
                rs_copy[0] = @bitCast(bits);
                t.row_scale = rs_copy;
            }
        }
        const w_rec = try dequantizeViewF64(arena, t);
        if (!allFiniteF64(w_rec)) return error.NonFiniteDequantizedWeights;
        const w_orig = try arena.alloc(f64, r * k);
        for (w, 0..) |v, i| w_orig[i] = @floatCast(v);
        const mse = mseF64(w_rec, w_orig);
        if (mse > CONFORMANCE_MSE_MAX) return error.DequantMseExceeded;

        const x = try xorshift32Float(arena, 4 * k, 0xA00 + rot_in);
        const y_true = try referenceLinearXWTransposeF64(arena, x, w_rec, 4, rows, cols);
        const y_a16 = try referenceLinearA16F64(arena, x, t, 4);
        const d16 = maxAbsDiffF64(y_true, y_a16);
        if (d16 > CONFORMANCE_A16_MAX_ABS) return error.A16ParityExceeded;

        const y_a8 = try hi2_v6.evalLinearV6A8SimF64(arena, x, t.codes, t.tile_off, t.tile_code_id, t.row_scale, 4, t.rows, t.cols, tensorViewParams(t));
        const d8 = maxAbsDiffF64(y_true, y_a8);
        if (d8 > CONFORMANCE_A8_PERT_ON_MAX_ABS) return error.A8PertokParityExceeded;
    }

    // ---- block-scale encoding / (de)quantization parity ----
    var blk_sample: ?Hi2V6TensorView = null;
    for (SUPPORTED_ROT_IN_V6) |rot_in_u32| {
        const rot_in: u16 = @intCast(rot_in_u32);
        const rot_out: u16 = if (rot_in == 128) 128 else 1;
        const rows: u32 = 128;
        const cols: u32 = 512;
        const r: usize = rows;
        const k: usize = cols;
        const n_bk: usize = k / rot_in;
        const w_raw = try xorshift32Float(arena, r * k, 0x961 + rot_in);
        const w = try arena.alloc(f32, r * k);
        for (0..n_bk) |b| {
            const frac = if (n_bk <= 1) 0.0 else @as(f32, @floatFromInt(b)) / @as(f32, @floatFromInt(n_bk - 1));
            const amp: f32 = 0.5 + 1.5 * frac;
            for (0..r) |ri| {
                for (0..rot_in_u32) |j| {
                    const idx = ri * k + @as(usize, b) * @as(usize, rot_in_u32) + j;
                    w[idx] = w_raw[idx] * amp;
                }
            }
        }
        var t = try encodePlain6Tensor(arena, w, rows, cols, rot_in, rot_out, true, true);
        if (plant_fault) |fault| {
            if (std.mem.eql(u8, fault, "blk_scale_byte") and rot_in == 128) {
                const bs_copy = try arena.dupe(u16, t.blk_scale.?);
                bs_copy[0] ^= 0x4000;
                t.blk_scale = bs_copy;
            }
        }
        if (rot_in == 128) blk_sample = t;
        const w_rec = try dequantizeViewF64(arena, t);
        if (!allFiniteF64(w_rec)) return error.NonFiniteDequantizedWeights;
        const w_orig = try arena.alloc(f64, r * k);
        for (w, 0..) |v, i| w_orig[i] = @floatCast(v);
        const mse = mseF64(w_rec, w_orig);
        if (mse > CONFORMANCE_MSE_MAX) return error.DequantMseExceeded;

        const x = try xorshift32Float(arena, 4 * k, 0xA61 + rot_in);
        const y_true = try referenceLinearXWTransposeF64(arena, x, w_rec, 4, rows, cols);
        const y_a16 = try referenceLinearA16F64(arena, x, t, 4);
        const d16 = maxAbsDiffF64(y_true, y_a16);
        if (d16 > CONFORMANCE_A16_MAX_ABS) return error.A16ParityExceeded;
        const y_a8 = try hi2_v6.evalLinearV6A8SimF64(arena, x, t.codes, t.tile_off, t.tile_code_id, t.row_scale, 4, t.rows, t.cols, tensorViewParams(t));
        const d8 = maxAbsDiffF64(y_true, y_a8);
        if (d8 > CONFORMANCE_A8_PERT_ON_MAX_ABS) return error.A8PertokParityExceeded;
    }

    // ---- stack / split roundtrip for a block-scaled container ----
    if (blk_sample) |bs_t| {
        const one = [_]Hi2V6TensorView{bs_t};
        const experts = [_][]const Hi2V6TensorView{ one[0..], one[0..] };
        const st = try buildStackV6(arena, experts[0..]);
        var split = try splitStackV6(arena, st, 1, .{ .rot_in = 128, .rot_out = 128 });
        defer split.deinit(arena);
        const sp_t = split.expertPart(0, 0);
        const w_sp = try dequantizeViewF32(arena, sp_t);
        const w_orig = try dequantizeViewF32(arena, bs_t);
        if (!std.mem.eql(f32, w_sp, w_orig)) return error.StackSplitRoundtripMismatch;
    }

    // ---- cb3 override fault control ----
    {
        const raw = try arena.alloc(u8, 64);
        for (raw, 0..) |*b, i| b.* = @intCast((37 * i + 11) & 0xFF);
        const words = try arena.alloc(u32, 16);
        for (0..16) |i| words[i] = std.mem.readInt(u32, raw[i * 4 ..][0..4], .little);
        const p3_cid = hi2_v6.codeIdByName("u24_p3sum_k2").?;
        var p3_ref: [256]i8 = undefined;
        try hi2_v6.decodeTileV6(p3_cid, words, null, null, false, &p3_ref);
        var cb3_a_use = hi2_v6.DEFAULT_CB3_A;
        if (plant_fault) |fault| {
            if (std.mem.eql(u8, fault, "cb3_byte")) {
                cb3_a_use[4] = cb3_a_use[4] + 1;
                cb3_a_use[3] = cb3_a_use[3] - 1;
            }
        }
        var p3_got: [256]i8 = undefined;
        try hi2_v6.decodeTileV6(p3_cid, words, cb3_a_use, hi2_v6.DEFAULT_CB3_B, false, &p3_got);
        if (!std.mem.eql(i8, &p3_ref, &p3_got)) return error.Cb3FaultDetected;
    }

    return .{ .vectors_verified = CONFORMANCE_VECTOR_COUNT, .vector_digests = digests };
}

test "golden vectors pass and planted faults fail" {
    const allocator = std.testing.allocator;
    const result = try verifyGoldenVectorsV6(allocator, null);
    try std.testing.expectEqual(@as(usize, CONFORMANCE_VECTOR_COUNT), result.vectors_verified);
    try std.testing.expectEqualStrings("ac1e0572f3861b42", &result.vector_digests[0].digest);
    for (PLANT_FAULT_MODES_V6) |fault| {
        if (verifyGoldenVectorsV6(allocator, fault)) |_| {
            std.debug.print("plant fault did not fail: {s}\n", .{fault});
            return error.PlantFaultNotDetected;
        } else |_| {}
    }
    try std.testing.expectError(error.InvalidPlantFault, verifyGoldenVectorsV6(allocator, "nope"));
}

// ---------------------------------------------------------------------------
// SAFETENSORS + checkpoint read/write validation
// ---------------------------------------------------------------------------

const OpenedSafetensors = struct {
    sf: safetensors.SafetensorsFile,
    owned_bytes: ?[]u8,
    allocator: std.mem.Allocator,

    fn deinit(self: *OpenedSafetensors) void {
        self.sf.deinit();
        if (self.owned_bytes) |b| self.allocator.free(b);
    }
};

fn openSafetensors(allocator: std.mem.Allocator, io: std.Io, path: []const u8) !OpenedSafetensors {
    if (builtin.os.tag == .linux) {
        const sf = safetensors.SafetensorsFile.open(allocator, path) catch |err| {
            if (err == error.OutOfMemory) return error.OutOfMemory;
            return error.UnreadableSafetensors;
        };
        return .{ .sf = sf, .owned_bytes = null, .allocator = allocator };
    }
    const bytes = readFileAlloc(io, allocator, path, 1 << 40) catch |err| {
        if (err == error.OutOfMemory) return error.OutOfMemory;
        return error.UnreadableSafetensors;
    };
    errdefer allocator.free(bytes);
    const sf = safetensors.SafetensorsFile.fromSlice(allocator, bytes) catch |err| {
        if (err == error.OutOfMemory) return error.OutOfMemory;
        return error.UnreadableSafetensors;
    };
    return .{ .sf = sf, .owned_bytes = bytes, .allocator = allocator };
}

fn torchDtypeName(dt: safetensors.DType) []const u8 {
    return switch (dt) {
        .f16 => "float16",
        .bf16 => "bfloat16",
        .f32 => "float32",
        .f64 => "float64",
        .i8 => "int8",
        .u8 => "uint8",
        .i16 => "int16",
        .u16 => "uint16",
        .i32 => "int32",
        .u32 => "uint32",
        .i64 => "int64",
        .u64 => "uint64",
        .bool_t => "bool",
    };
}

fn dtypeIsFloating(dt: safetensors.DType) bool {
    return switch (dt) {
        .f16, .bf16, .f32, .f64 => true,
        else => false,
    };
}

fn bytesAreFinite(dt: safetensors.DType, bytes: []const u8) bool {
    switch (dt) {
        .f32 => {
            if (bytes.len % 4 != 0) return false;
            var i: usize = 0;
            while (i < bytes.len) : (i += 4) {
                const bits = std.mem.readInt(u32, bytes[i..][0..4], .little);
                if ((bits & 0x7F800000) == 0x7F800000) return false;
            }
            return true;
        },
        .f64 => {
            if (bytes.len % 8 != 0) return false;
            var i: usize = 0;
            while (i < bytes.len) : (i += 8) {
                const bits = std.mem.readInt(u64, bytes[i..][0..8], .little);
                if ((bits & 0x7FF0000000000000) == 0x7FF0000000000000) return false;
            }
            return true;
        },
        .f16 => {
            if (bytes.len % 2 != 0) return false;
            var i: usize = 0;
            while (i < bytes.len) : (i += 2) {
                const bits = std.mem.readInt(u16, bytes[i..][0..2], .little);
                if ((bits & 0x7C00) == 0x7C00) return false;
            }
            return true;
        },
        .bf16 => {
            if (bytes.len % 2 != 0) return false;
            var i: usize = 0;
            while (i < bytes.len) : (i += 2) {
                const bits = std.mem.readInt(u16, bytes[i..][0..2], .little);
                if ((bits & 0x7F80) == 0x7F80) return false;
            }
            return true;
        },
        else => return true,
    }
}

const FieldView = struct {
    meta: *const safetensors.TensorMeta,
    bytes: []const u8,
};

fn checkFieldBytes(meta: *const safetensors.TensorMeta, bytes: []const u8, elem_size: usize) !void {
    if (bytes.len != meta.numel() * elem_size) return error.InvalidTensorSize;
}

fn fieldAsU32(allocator: std.mem.Allocator, f: FieldView) ![]u32 {
    try checkFieldBytes(f.meta, f.bytes, 4);
    const n = f.meta.numel();
    const out = try allocator.alloc(u32, n);
    for (0..n) |i| out[i] = std.mem.readInt(u32, f.bytes[i * 4 ..][0..4], .little);
    return out;
}


fn fieldAsF32(allocator: std.mem.Allocator, f: FieldView) ![]f32 {
    try checkFieldBytes(f.meta, f.bytes, 4);
    const n = f.meta.numel();
    const out = try allocator.alloc(f32, n);
    for (0..n) |i| {
        const bits = std.mem.readInt(u32, f.bytes[i * 4 ..][0..4], .little);
        out[i] = @bitCast(bits);
    }
    return out;
}

fn fieldAsU16(allocator: std.mem.Allocator, f: FieldView) ![]u16 {
    try checkFieldBytes(f.meta, f.bytes, 2);
    const n = f.meta.numel();
    const out = try allocator.alloc(u16, n);
    for (0..n) |i| out[i] = std.mem.readInt(u16, f.bytes[i * 2 ..][0..2], .little);
    return out;
}

fn fieldAsI8(allocator: std.mem.Allocator, f: FieldView) ![]i8 {
    try checkFieldBytes(f.meta, f.bytes, 1);
    const n = f.meta.numel();
    const out = try allocator.alloc(i8, n);
    for (f.bytes, 0..) |b, i| out[i] = @bitCast(b);
    return out;
}

fn checkFiniteField(f: FieldView) !void {
    if (!dtypeIsFloating(f.meta.dtype)) return;
    if (!bytesAreFinite(f.meta.dtype, f.bytes)) return error.NonFiniteTensorValues;
}

pub const WeightMapEntry = struct {
    name: []u8,
    shard: []u8,
};

pub const WeightMap = struct {
    allocator: std.mem.Allocator,
    entries: []WeightMapEntry,

    pub fn deinit(self: *WeightMap) void {
        for (self.entries) |entry| {
            self.allocator.free(entry.name);
            self.allocator.free(entry.shard);
        }
        self.allocator.free(self.entries);
        self.* = undefined;
    }

    pub fn lookup(self: *const WeightMap, name: []const u8) ?[]const u8 {
        for (self.entries) |entry| {
            if (std.mem.eql(u8, entry.name, name)) return entry.shard;
        }
        return null;
    }

    pub fn count(self: *const WeightMap) usize {
        return self.entries.len;
    }
};

/// Port of `weight_map`: tensor name -> shard file. A single-file checkpoint
/// has no index and maps every header tensor to `model.safetensors`.
pub fn weightMap(allocator: std.mem.Allocator, io: std.Io, d: []const u8) !WeightMap {
    const idx = try localPath(allocator, io, d, "model.safetensors.index.json", false);
    defer allocator.free(idx);
    if (try pathExistsOrSymlink(allocator, idx)) {
        const parsed = try readJsonObject(allocator, io, idx);
        defer parsed.deinit();
        const root = jsonObject(parsed.value) orelse return error.InvalidWeightMap;
        const wm_val = root.get("weight_map") orelse return error.InvalidWeightMap;
        const wm = jsonObject(wm_val) orelse return error.InvalidWeightMap;
        if (wm.count() == 0) return error.InvalidWeightMap;
        const entries = try allocator.alloc(WeightMapEntry, wm.count());
        var built: usize = 0;
        errdefer {
            for (entries[0..built]) |entry| {
                allocator.free(entry.name);
                allocator.free(entry.shard);
            }
            allocator.free(entries);
        }
        var it = wm.iterator();
        while (it.next()) |entry| {
            const name = entry.key_ptr.*;
            const shard = jsonAsString(entry.value_ptr.*) orelse return error.InvalidWeightMap;
            if (name.len == 0 or !std.mem.endsWith(u8, shard, ".safetensors")) {
                return error.InvalidWeightMap;
            }
            const checked = try localPath(allocator, io, d, shard, false);
            allocator.free(checked);
            const name_dup = try allocator.dupe(u8, name);
            errdefer allocator.free(name_dup);
            const shard_dup = try allocator.dupe(u8, shard);
            errdefer allocator.free(shard_dup);
            entries[built] = .{ .name = name_dup, .shard = shard_dup };
            built += 1;
        }
        return .{ .allocator = allocator, .entries = entries };
    }
    const file_path = try localPath(allocator, io, d, "model.safetensors", false);
    defer allocator.free(file_path);
    var opened = try openSafetensors(allocator, io, file_path);
    defer opened.deinit();
    var list = std.ArrayList(WeightMapEntry).empty;
    errdefer {
        for (list.items) |entry| {
            allocator.free(entry.name);
            allocator.free(entry.shard);
        }
        list.deinit(allocator);
    }
    for (opened.sf.tensors) |tm| {
        const name_dup = try allocator.dupe(u8, tm.name);
        errdefer allocator.free(name_dup);
        const shard_dup = try allocator.dupe(u8, "model.safetensors");
        errdefer allocator.free(shard_dup);
        try list.append(allocator, .{ .name = name_dup, .shard = shard_dup });
    }
    return .{ .allocator = allocator, .entries = try list.toOwnedSlice(allocator) };
}

const ManifestTensorEntry = struct {
    shard: []const u8,
    dtype: []const u8,
    shape: [8]usize,
    ndim: u8,
    nbytes: usize,
    sha256: [64]u8,
};

const AuxDigest = struct {
    name: []const u8,
    hex: [64]u8,
};

fn auxDigestLessThan(_: void, a: AuxDigest, b: AuxDigest) bool {
    return stringLessThan({}, a.name, b.name);
}

fn sortedStringKeys(allocator: std.mem.Allocator, keys: []const []const u8) ![][]const u8 {
    const out = try allocator.alloc([]const u8, keys.len);
    @memcpy(out, keys);
    std.mem.sort([]const u8, out, {}, stringLessThan);
    return out;
}

/// Port of `write_sha256_manifest_v6`: write tensor+metadata digests and
/// return the allocated manifest path.
pub fn writeSha256ManifestV6(
    allocator: std.mem.Allocator,
    io: std.Io,
    ckpt_dir: []const u8,
    format_version: []const u8,
) ![]u8 {
    var arena_state = std.heap.ArenaAllocator.init(allocator);
    defer arena_state.deinit();
    const arena = arena_state.allocator();

    const wmap = try weightMap(arena, io, ckpt_dir);
    const seen_shards: std.StringArrayHashMapUnmanaged(void) = blk: {
        var m: std.StringArrayHashMapUnmanaged(void) = .empty;
        for (wmap.entries) |entry| try m.put(arena, entry.shard, {});
        break :blk m;
    };
    const shard_names = try sortedStringKeys(arena, seen_shards.keys());

    var tensor_map: std.StringArrayHashMapUnmanaged(ManifestTensorEntry) = .empty;
    for (shard_names) |shard| {
        const shard_path = try localPath(arena, io, ckpt_dir, shard, false);
        var opened = try openSafetensors(arena, io, shard_path);
        defer opened.deinit();
        var names = std.ArrayList([]const u8).empty;
        for (opened.sf.tensors) |tm| try names.append(arena, tm.name);
        std.mem.sort([]const u8, names.items, {}, stringLessThan);
        for (names.items) |name| {
            const tm = opened.sf.getTensor(name).?;
            var shape: [8]usize = @splat(0);
            for (tm.shapeSlice(), 0..) |dim, di| shape[di] = dim;
            const name_dup = try arena.dupe(u8, name);
            try tensor_map.put(arena, name_dup, .{
                .shard = shard,
                .dtype = torchDtypeName(tm.dtype),
                .shape = shape,
                .ndim = tm.ndim,
                .nbytes = tm.numel() * tm.dtype.byteSize(),
                .sha256 = sha256BytesHex(opened.sf.tensorBytes(tm)),
            });
        }
    }

    const aux_fnames = [_][]const u8{
        "config.json",
        "model.safetensors.index.json",
        "tokenizer.json",
        "tokenizer_config.json",
        "tokenizer.model",
    };
    var aux = std.ArrayList(AuxDigest).empty;
    for (aux_fnames) |fname| {
        const p = try joinRootRelative(arena, ckpt_dir, fname);
        if (isFile(io, p)) {
            try aux.append(arena, .{ .name = fname, .hex = try fileDigestHex(io, p) });
        }
    }
    std.mem.sort(AuxDigest, aux.items, {}, auxDigestLessThan);

    var aw = std.Io.Writer.Allocating.init(allocator);
    defer aw.deinit();
    var stw: std.json.Stringify = .{ .writer = &aw.writer, .options = .{ .whitespace = .indent_2 } };
    try stw.beginObject();
    try stw.objectField("files");
    try stw.beginObject();
    for (aux.items) |a| {
        try stw.objectField(a.name);
        try stw.write(a.hex[0..]);
    }
    try stw.endObject();
    try stw.objectField("format_version");
    try stw.write(format_version);
    try stw.objectField("manifest_version");
    try stw.write(1);
    try stw.objectField("tensor_count");
    try stw.write(tensor_map.count());
    try stw.objectField("tensors");
    try stw.beginObject();
    const tensor_keys = try sortedStringKeys(arena, tensor_map.keys());
    for (tensor_keys) |key| {
        const entry = tensor_map.get(key).?;
        try stw.objectField(key);
        try stw.beginObject();
        try stw.objectField("dtype");
        try stw.write(entry.dtype);
        try stw.objectField("nbytes");
        try stw.write(entry.nbytes);
        try stw.objectField("sha256");
        try stw.write(entry.sha256[0..]);
        try stw.objectField("shape");
        try stw.beginArray();
        for (entry.shape[0..entry.ndim]) |dim| try stw.write(dim);
        try stw.endArray();
        try stw.objectField("shard");
        try stw.write(entry.shard);
        try stw.endObject();
    }
    try stw.endObject();
    try stw.endObject();
    try aw.writer.writeByte('\n');

    const out_path = try joinRootRelative(allocator, ckpt_dir, MANIFEST_FILENAME);
    errdefer allocator.free(out_path);
    try atomicWriteFile(io, out_path, aw.written());
    return out_path;
}

pub const ManifestVerifyResult = struct {
    manifest_ok: bool = true,
    checked_tensors: usize = 0,
    checked_files: usize = 0,
};

const ManifestTensorRef = struct {
    name: []const u8,
    shard: []const u8,
    dtype: []const u8,
    sha256: []const u8,
    shape: std.json.Value,
};

/// Port of `verify_sha256_manifest` for v6 metadata and tensor digests.
pub fn verifySha256Manifest(
    allocator: std.mem.Allocator,
    io: std.Io,
    ckpt_dir: []const u8,
) !ManifestVerifyResult {
    var arena_state = std.heap.ArenaAllocator.init(allocator);
    defer arena_state.deinit();
    const arena = arena_state.allocator();

    const mpath = try localPath(arena, io, ckpt_dir, MANIFEST_FILENAME, true);
    if (!isFile(io, mpath)) return error.MissingManifest;
    const parsed = try readJsonObject(arena, io, mpath);
    const root = jsonObject(parsed.value) orelse return error.InvalidManifest;

    var checked_files: usize = 0;
    if (root.get("files")) |fv| {
        const files = jsonObject(fv) orelse return error.InvalidManifest;
        var it = files.iterator();
        while (it.next()) |entry| {
            const fname = entry.key_ptr.*;
            const want_sha = jsonAsString(entry.value_ptr.*) orelse return error.InvalidManifest;
            const p = try localPath(arena, io, ckpt_dir, fname, true);
            if (!isFile(io, p)) return error.MissingTrackedFile;
            const got = try fileDigestHex(io, p);
            if (!std.mem.eql(u8, got[0..], want_sha)) return error.ManifestFileDigestMismatch;
            checked_files += 1;
        }
    }

    var by_shard: std.StringArrayHashMapUnmanaged(std.ArrayList(ManifestTensorRef)) = .empty;
    if (root.get("tensors")) |tv| {
        const tensors = jsonObject(tv) orelse return error.InvalidManifest;
        var it = tensors.iterator();
        while (it.next()) |entry| {
            const tname = entry.key_ptr.*;
            const eo = jsonObject(entry.value_ptr.*) orelse return error.InvalidManifest;
            const shard = jsonAsString(eo.get("shard") orelse return error.InvalidManifest) orelse return error.InvalidManifest;
            const dtype = jsonAsString(eo.get("dtype") orelse return error.InvalidManifest) orelse return error.InvalidManifest;
            const sha = jsonAsString(eo.get("sha256") orelse return error.InvalidManifest) orelse return error.InvalidManifest;
            const shape_v = eo.get("shape") orelse return error.InvalidManifest;
            if (shape_v != .array) return error.InvalidManifest;
            const gop = try by_shard.getOrPut(arena, shard);
            if (!gop.found_existing) gop.value_ptr.* = .empty;
            try gop.value_ptr.append(arena, .{
                .name = tname,
                .shard = shard,
                .dtype = dtype,
                .sha256 = sha,
                .shape = shape_v,
            });
        }
    }

    const shard_keys = try sortedStringKeys(arena, by_shard.keys());
    var checked_tensors: usize = 0;
    for (shard_keys) |shard| {
        const shard_path = try localPath(arena, io, ckpt_dir, shard, true);
        if (!isFile(io, shard_path)) return error.MissingManifestShard;
        var opened = try openSafetensors(arena, io, shard_path);
        defer opened.deinit();
        const items = by_shard.get(shard).?.items;
        for (items) |ref| {
            const tm = opened.sf.getTensor(ref.name) orelse return error.MissingManifestTensor;
            const shape_items = ref.shape.array.items;
            if (shape_items.len != tm.ndim) return error.ManifestShapeMismatch;
            for (shape_items, 0..) |dim_v, di| {
                if (dim_v != .integer) return error.ManifestShapeMismatch;
                const dim_i = dim_v.integer;
                if (dim_i < 0 or @as(usize, @intCast(dim_i)) != tm.shapeSlice()[di]) {
                    return error.ManifestShapeMismatch;
                }
            }
            if (!std.mem.eql(u8, torchDtypeName(tm.dtype), ref.dtype)) return error.ManifestDtypeMismatch;
            const got = sha256BytesHex(opened.sf.tensorBytes(tm));
            if (!std.mem.eql(u8, got[0..], ref.sha256)) return error.ManifestTensorDigestMismatch;
            checked_tensors += 1;
        }
    }
    return .{
        .manifest_ok = true,
        .checked_tensors = checked_tensors,
        .checked_files = checked_files,
    };
}

fn walkPortableDir(
    allocator: std.mem.Allocator,
    io: std.Io,
    dir_path: []const u8,
    rel_prefix: []const u8,
    out: *std.StringArrayHashMapUnmanaged(void),
) !void {
    var dir = try openDirForIterate(io, dir_path);
    defer dir.close(io);
    var it = dir.iterate();
    while (try it.next(io)) |entry| {
        if (std.mem.eql(u8, entry.name, ".") or std.mem.eql(u8, entry.name, "..")) continue;
        const rel = if (rel_prefix.len == 0)
            try allocator.dupe(u8, entry.name)
        else
            try std.fmt.allocPrint(allocator, "{s}/{s}", .{ rel_prefix, entry.name });
        const full = try joinRootRelative(allocator, dir_path, entry.name);
        const st = std.Io.Dir.cwd().statFile(io, full, .{ .follow_symlinks = false }) catch |err| {
            if (err == error.FileNotFound) continue;
            return err;
        };
        if (st.kind == .sym_link) return error.PortableSymlinkForbidden;
        if (st.kind == .directory) {
            try walkPortableDir(allocator, io, full, rel, out);
        } else if (st.kind == .file) {
            if (!std.mem.eql(u8, rel, PORTABLE_MANIFEST_FILENAME)) try out.put(allocator, rel, {});
        }
    }
}

fn jsonNumberEqualsInt(v: std.json.Value, expected: usize) bool {
    return switch (v) {
        .integer => |i| i >= 0 and @as(usize, @intCast(i)) == expected,
        .float => |f| std.math.isFinite(f) and f == @as(f64, @floatFromInt(expected)),
        else => false,
    };
}

/// Port of `_validate_portable_manifest`: false when no manifest exists;
/// otherwise validate schema, exact file coverage, symlinks, sizes and hashes.
pub fn validatePortableManifest(
    allocator: std.mem.Allocator,
    io: std.Io,
    dst: []const u8,
) !bool {
    var arena_state = std.heap.ArenaAllocator.init(allocator);
    defer arena_state.deinit();
    const arena = arena_state.allocator();

    const path = try localPath(arena, io, dst, PORTABLE_MANIFEST_FILENAME, true);
    if (!try pathExistsOrSymlink(arena, path)) return false;
    const parsed = try readJsonObject(arena, io, path);
    const root = jsonObject(parsed.value) orelse return error.UnsupportedPortableManifest;
    const files_val = root.get("files") orelse return error.UnsupportedPortableManifest;
    const files = jsonObject(files_val) orelse return error.UnsupportedPortableManifest;
    const schema_ok = if (root.get("schema_version")) |v| switch (v) {
        .integer => |i| i == 1,
        else => false,
    } else false;
    const format_ok = if (root.get("format")) |v| blk: {
        if (jsonAsString(v)) |s| break :blk std.mem.eql(u8, s, "hi2-portable");
        break :blk false;
    } else false;
    if (!schema_ok or !format_ok or files.count() == 0) return error.UnsupportedPortableManifest;

    var actual: std.StringArrayHashMapUnmanaged(void) = .empty;
    try walkPortableDir(arena, io, dst, "", &actual);
    if (actual.count() != files.count()) return error.PortableFileCoverageMismatch;
    for (files.keys()) |name| {
        if (!actual.contains(name)) return error.PortableFileCoverageMismatch;
    }
    for (actual.keys()) |name| {
        if (!files.contains(name)) return error.PortableFileCoverageMismatch;
    }

    var it = files.iterator();
    while (it.next()) |entry| {
        const name = entry.key_ptr.*;
        const entry_path = try localPath(arena, io, dst, name, true);
        const info = jsonObject(entry.value_ptr.*) orelse return error.PortableChecksumMismatch;
        const size_v = info.get("size_bytes") orelse return error.PortableChecksumMismatch;
        const sha_v = info.get("sha256") orelse return error.PortableChecksumMismatch;
        const want_sha = jsonAsString(sha_v) orelse return error.PortableChecksumMismatch;
        const st = std.Io.Dir.cwd().statFile(io, entry_path, .{ .follow_symlinks = true }) catch return error.PortableChecksumMismatch;
        if (!jsonNumberEqualsInt(size_v, @intCast(st.size))) return error.PortableChecksumMismatch;
        const got = try fileDigestHex(io, entry_path);
        if (!std.mem.eql(u8, got[0..], want_sha)) return error.PortableChecksumMismatch;
    }
    return true;
}

pub const ConformanceResult = struct {
    schema_version: u32 = 1,
    format_version: []const u8,
    vectors_verified: usize,
    vector_digests: [CONFORMANCE_VECTOR_COUNT]VectorDigest,
    checkpoint_validation: ?CheckpointValidation = null,
    manifest: ?ManifestVerifyResult = null,
};

fn staticVersionPtr(v: []const u8) ?[]const u8 {
    for (SUPPORTED_V6_VERSIONS) |supported| {
        if (std.mem.eql(u8, supported, v)) return supported;
    }
    return null;
}

/// Port of `run_spec_conformance_v6`.
pub fn runSpecConformanceV6(
    allocator: std.mem.Allocator,
    io: std.Io,
    options: struct {
        checkpoint: ?[]const u8 = null,
        plant_fault: ?[]const u8 = null,
        format_version: []const u8 = FORMAT_VERSION_V61,
    },
) !ConformanceResult {
    const static_version = staticVersionPtr(options.format_version) orelse return error.UnsupportedFormatVersion;
    if (options.plant_fault) |fault| {
        var known = false;
        for (PLANT_FAULT_MODES_V6) |mode| {
            if (std.mem.eql(u8, mode, fault)) known = true;
        }
        if (!known) return error.InvalidPlantFault;
    }
    const golden = try verifyGoldenVectorsV6(allocator, options.plant_fault);
    var result = ConformanceResult{
        .format_version = static_version,
        .vectors_verified = golden.vectors_verified,
        .vector_digests = golden.vector_digests,
    };
    if (options.checkpoint) |ckpt| {
        const val = try validateV6Checkpoint(allocator, io, ckpt, .{
            .require_report = false,
            .verify_manifest = true,
        });
        if (val.format_version.len > 0) result.format_version = val.format_version;
        if (val.sha256_manifest) |m| result.manifest = m;
        result.checkpoint_validation = val;
    }
    return result;
}

pub const ValidateOptions = struct {
    expected_tensors: ?[]const []const u8 = null,
    require_report: bool = true,
    verify_manifest: bool = true,
};

pub const CheckpointValidation = struct {
    mode: []const u8 = "full_structural",
    status: []const u8 = "ok",
    ok: bool = true,
    format_version: []const u8 = "",
    tensors: usize = 0,
    row_tables: usize = 0,
    stacks: usize = 0,
    codes_used: [hi2_v6.CODES_V6.len][]const u8 = @splat(""),
    codes_used_count: usize = 0,
    avg_bpw: f64 = 0.0,
    has_cb3_overrides: bool = false,
    non_quantized_tensors: usize = 0,
    shards: usize = 0,
    report_checked: bool = false,
    sha256_manifest: ?ManifestVerifyResult = null,
    portable_manifest_checked: ?bool = null,
    native_runtime: []const u8 = "not_run",
};

const ContainerInfo = struct {
    shard: []const u8,
    fields: std.StringArrayHashMapUnmanaged(void) = .empty,
};

const ContainerStats = struct {
    n_logical: usize,
    weight_sum: usize,
    bit_sum: f64,
    has_cb: bool,
    used_mask: [hi2_v6.CODES_V6.len]bool,
};

fn isSupportedRotIn(v: u32) bool {
    for (SUPPORTED_ROT_IN_V6) |s| {
        if (s == v) return true;
    }
    return false;
}

fn isSupportedRotOut(v: u32) bool {
    for (SUPPORTED_ROT_OUT_V6) |s| {
        if (s == v) return true;
    }
    return false;
}

fn splitAtLastDot(s: []const u8) struct { pre: []const u8, suffix: []const u8 } {
    if (std.mem.lastIndexOfScalar(u8, s, '.')) |idx| {
        return .{ .pre = s[0..idx], .suffix = s[idx + 1 ..] };
    }
    return .{ .pre = "", .suffix = s };
}

fn collectDirectSafetensors(
    allocator: std.mem.Allocator,
    io: std.Io,
    ckpt_dir: []const u8,
) !std.StringArrayHashMapUnmanaged(void) {
    var out: std.StringArrayHashMapUnmanaged(void) = .empty;
    var dir = try openDirForIterate(io, ckpt_dir);
    defer dir.close(io);
    var it = dir.iterate();
    while (try it.next(io)) |entry| {
        if (std.mem.endsWith(u8, entry.name, ".safetensors")) {
            try out.put(allocator, try allocator.dupe(u8, entry.name), {});
        }
    }
    return out;
}

fn fieldMapForContainer(
    allocator: std.mem.Allocator,
    sf: *const safetensors.SafetensorsFile,
    base: []const u8,
    mark: []const u8,
    flds: *const std.StringArrayHashMapUnmanaged(void),
) !std.StringArrayHashMapUnmanaged(FieldView) {
    var out: std.StringArrayHashMapUnmanaged(FieldView) = .empty;
    for (flds.keys()) |fld| {
        const key = try std.fmt.allocPrint(allocator, "{s}{s}{s}", .{ base, mark, fld });
        const tm = sf.getTensor(key) orelse return error.MissingContainerField;
        try out.put(allocator, fld, .{ .meta = tm, .bytes = sf.tensorBytes(tm) });
    }
    return out;
}

fn normalizeCb3Single(allocator: std.mem.Allocator, f: FieldView) ![8]i8 {
    if (f.meta.ndim != 1 or f.meta.numel() != 8) return error.InvalidCb3Table;
    const vals = try fieldAsI8(allocator, f);
    var out: [8]i8 = undefined;
    for (vals, 0..) |v, i| {
        if (v < -127) return error.InvalidCb3Table;
        out[i] = v;
    }
    for (0..8) |i| {
        if (@as(i32, out[i]) != -@as(i32, out[7 - i])) return error.InvalidCb3Table;
    }
    return out;
}

fn readStackCb3(allocator: std.mem.Allocator, f: FieldView, pieces: usize) ![][8]i8 {
    if (f.meta.ndim != 2) return error.InvalidStackCb3;
    const shape = f.meta.shapeSlice();
    if (shape[1] != 8 or shape[0] < pieces) return error.InvalidStackCb3;
    const vals = try fieldAsI8(allocator, f);
    const out = try allocator.alloc([8]i8, pieces);
    for (0..pieces) |p| {
        var row: [8]i8 = undefined;
        @memcpy(row[0..], vals[p * 8 ..][0..8]);
        out[p] = row;
    }
    return out;
}

fn tensorNbytesView(t: Hi2V6TensorView, n_tiles: usize, slim: bool) usize {
    var total: usize = 0;
    if (slim) {
        total = t.codes.len * 4 + @as(usize, t.rows) / 16 + t.row_scale.len * 4;
    } else {
        total = t.codes.len * 4 + (n_tiles + 1) * 4 + n_tiles + t.row_scale.len * 4;
    }
    if (t.cb3_a != null) total += 8;
    if (t.cb3_b != null) total += 8;
    if (t.blk_scale) |bs| total += bs.len * 2;
    return total;
}

fn validateV6Container(
    allocator: std.mem.Allocator,
    d: *const std.StringArrayHashMapUnmanaged(FieldView),
    rot_in: u16,
    rot_out: u16,
    outer_svh: bool,
    col_seed: u32,
    row_seed: u32,
    col_off: u32,
    row_off: u32,
    nparts: ?usize,
) !ContainerStats {
    const slim = !d.contains("tile_off");
    if (d.get("codes") == null or d.get("tile_code_id") == null or d.get("row_scale") == null) {
        return error.MissingContainerFields;
    }
    if (!slim and d.get("tile_off") == null) return error.MissingContainerFields;
    for (d.keys()) |fld| {
        const allowed = std.mem.eql(u8, fld, "codes") or
            std.mem.eql(u8, fld, "tile_off") or
            std.mem.eql(u8, fld, "tile_code_id") or
            std.mem.eql(u8, fld, "row_scale") or
            std.mem.eql(u8, fld, "part_off") or
            std.mem.eql(u8, fld, "cb3_a") or
            std.mem.eql(u8, fld, "cb3_b") or
            std.mem.eql(u8, fld, "blk_scale");
        if (!allowed) return error.UnsupportedContainerFields;
    }

    for (d.keys(), d.values()) |fld, fv| {
        const expected: safetensors.DType = if (std.mem.eql(u8, fld, "codes") or std.mem.eql(u8, fld, "tile_off") or std.mem.eql(u8, fld, "part_off"))
            .i32
        else if (std.mem.eql(u8, fld, "tile_code_id"))
            .u8
        else if (std.mem.eql(u8, fld, "row_scale"))
            .f32
        else if (std.mem.eql(u8, fld, "cb3_a") or std.mem.eql(u8, fld, "cb3_b"))
            .i8
        else if (std.mem.eql(u8, fld, "blk_scale"))
            .f16
        else
            return error.UnsupportedContainerFields;
        if (fv.meta.dtype != expected) return error.InvalidContainerFieldDtype;
        try checkFiniteField(fv);
    }

    const rs_fv = d.get("row_scale").?;
    if (rs_fv.meta.ndim != 1) return error.InvalidRowScale;
    const r_usize = rs_fv.meta.numel();
    if (r_usize == 0 or (r_usize % 16) != 0) return error.InvalidRowScale;
    const row_scale = try fieldAsF32(allocator, rs_fv);
    for (row_scale) |v| {
        if (v < 0.0) return error.InvalidRowScale;
    }
    if (r_usize > std.math.maxInt(u32)) return error.InvalidShape;
    const rows_u32: u32 = @intCast(r_usize);

    const codes_fv = d.get("codes").?;
    if (codes_fv.meta.ndim != 1) return error.InvalidContainerFields;
    const codes = try fieldAsU32(allocator, codes_fv);
    if (codes.len > std.math.maxInt(u32)) return error.InvalidTileOff;

    const cid_fv = d.get("tile_code_id").?;
    if (cid_fv.meta.ndim != 1) return error.InvalidContainerFields;
    try checkFieldBytes(cid_fv.meta, cid_fv.bytes, 1);
    const cid_strip = cid_fv.bytes;
    const n_rt_all = r_usize / 16;

    var tile_code_id: []const u8 = undefined;
    var tile_off: []u32 = undefined;
    var n_kt: usize = 0;
    if (slim) {
        if (cid_strip.len != n_rt_all) return error.InvalidTileCodeId;
        const nws = try allocator.alloc(usize, n_rt_all);
        var tot: usize = 0;
        for (cid_strip, 0..) |cid, i| {
            const spec = try hi2_v6.codeSpec(cid);
            if (spec.n_words == 0) return error.InvalidSlimLayout;
            nws[i] = spec.n_words;
            tot += spec.n_words;
        }
        if (tot == 0 or codes.len % tot != 0) return error.InvalidSlimLayout;
        n_kt = codes.len / tot;
        if (n_kt == 0) return error.InvalidSlimLayout;
        const ntiles = std.math.mul(usize, n_rt_all, n_kt) catch return error.InvalidSlimLayout;
        const cid_t = try allocator.alloc(u8, ntiles);
        const off = try allocator.alloc(u32, ntiles + 1);
        var base_word: usize = 0;
        for (0..n_rt_all) |strip| {
            const nw = nws[strip];
            for (0..n_kt) |kt| {
                cid_t[strip * n_kt + kt] = cid_strip[strip];
                const word_off = base_word + kt * nw;
                if (word_off > std.math.maxInt(u32)) return error.InvalidSlimLayout;
                off[strip * n_kt + kt] = @intCast(word_off);
            }
            base_word += nw * n_kt;
        }
        if (base_word != codes.len) return error.InvalidSlimLayout;
        off[ntiles] = @intCast(codes.len);
        tile_code_id = cid_t;
        tile_off = off;
    } else {
        const to_fv = d.get("tile_off").?;
        if (to_fv.meta.ndim != 1) return error.InvalidTileOff;
        const ntiles = cid_strip.len;
        if (ntiles == 0 or ntiles % n_rt_all != 0) return error.InvalidTileCodeId;
        if (to_fv.meta.numel() != ntiles + 1) return error.InvalidTileOff;
        const to_u = try fieldAsU32(allocator, to_fv);
        const codes_len_u32: u32 = @intCast(codes.len);
        if (to_u[0] != 0 or to_u[ntiles] != codes_len_u32) return error.InvalidTileOff;
        n_kt = ntiles / n_rt_all;
        tile_code_id = cid_strip;
        tile_off = to_u;
    }
    const k_usize = std.math.mul(usize, n_kt, 16) catch return error.InvalidShape;
    if (k_usize == 0 or k_usize > std.math.maxInt(u32)) return error.InvalidShape;
    const cols_u32: u32 = @intCast(k_usize);

    var used_mask: [hi2_v6.CODES_V6.len]bool = @splat(false);
    for (tile_code_id) |cid| {
        const spec = try hi2_v6.codeSpec(cid);
        used_mask[spec.code_id] = true;
    }
    const has_cb = d.contains("cb3_a") or d.contains("cb3_b");

    var blk_scale: ?[]u16 = null;
    var blk_k: u32 = 0;
    if (d.get("blk_scale")) |bs_fv| {
        if (bs_fv.meta.ndim != 2) return error.InvalidBlkScale;
        const bshape = bs_fv.meta.shapeSlice();
        if (bshape[0] != r_usize or bshape[1] == 0) return error.InvalidBlkScale;
        const n_bk = bshape[1];
        if (k_usize % n_bk != 0) return error.InvalidBlkScale;
        const inferred_bk = k_usize / n_bk;
        if (inferred_bk == 0 or inferred_bk > std.math.maxInt(u32)) return error.InvalidBlkScale;
        blk_k = @intCast(inferred_bk);
        const bits = try fieldAsU16(allocator, bs_fv);
        try hi2_v6.validateBlkScale(bits, 1, rows_u32, cols_u32, rot_in, blk_k);
        blk_scale = bits;
    }

    if (nparts) |np| {
        if (np == 0) return error.InvalidV6Stack;
        if (!isSupportedRotIn(rot_in) or !isSupportedRotOut(rot_out)) return error.InvalidRotParams;
        if ((k_usize % rot_in) != 0) return error.InvalidRotParams;
        const po_fv = d.get("part_off") orelse return error.InvalidStackPartOff;
        if (po_fv.meta.ndim != 1) return error.InvalidStackPartOff;
        try checkFieldBytes(po_fv.meta, po_fv.bytes, 4);
        const po_n = po_fv.meta.numel();
        if (po_n < 2 or (po_n - 1) % np != 0) return error.InvalidStackPartOff;
        const po_signed = try allocator.alloc(i64, po_n);
        for (0..po_n) |i| {
            const v = std.mem.readInt(i32, po_fv.bytes[i * 4 ..][0..4], .little);
            po_signed[i] = v;
        }
        if (po_signed[0] != 0 or po_signed[po_n - 1] != @as(i64, @intCast(r_usize))) {
            return error.InvalidStackPartOff;
        }
        for (1..po_n) |i| {
            if (po_signed[i] <= po_signed[i - 1]) return error.InvalidStackPartOff;
        }
        const part_off = try allocator.alloc(u32, po_n);
        for (po_signed, 0..) |v, i| {
            if (v < 0 or v > std.math.maxInt(u32)) return error.InvalidStackPartOff;
            part_off[i] = @intCast(v);
        }
        const pieces = po_n - 1;
        var cb_a: ?[][8]i8 = null;
        var cb_b: ?[][8]i8 = null;
        if (d.contains("cb3_a") and d.contains("cb3_b")) {
            cb_a = try readStackCb3(allocator, d.get("cb3_a").?, pieces);
            cb_b = try readStackCb3(allocator, d.get("cb3_b").?, pieces);
        }
        const cid_mut = try allocator.dupe(u8, tile_code_id);
        const stacked = StackedV6Tensors{
            .codes = codes,
            .tile_off = tile_off,
            .tile_code_id = cid_mut,
            .row_scale = row_scale,
            .part_off = part_off,
            .cb3_a = cb_a,
            .cb3_b = cb_b,
            .blk_scale = blk_scale,
            .blk_k = blk_k,
            .slim = slim,
        };
        var split = try splitStackV6(allocator, stacked, np, .{
            .rot_in = rot_in,
            .rot_out = rot_out,
            .outer_svh = outer_svh,
            .col_seed = col_seed,
            .row_seed = row_seed,
            .col_off = col_off,
            .row_off = row_off,
        });
        const e_count = split.parts.len / np;
        var n_logical: usize = 0;
        var weight_sum: usize = 0;
        var bit_sum: f64 = 0.0;
        for (0..e_count) |ei| {
            for (0..np) |pi| {
                const part = split.parts[ei * np + pi].view;
                try validateSupportedRotParams(part.rows, part.cols, rot_in, rot_out);
                n_logical += 1;
                const nw = @as(usize, part.rows) * @as(usize, part.cols);
                weight_sum += nw;
                const ntiles_part = part.tile_off.len - 1;
                const nbytes = tensorNbytesView(part, ntiles_part, slim);
                const bpw = 8.0 * @as(f64, @floatFromInt(nbytes)) /
                    @as(f64, @floatFromInt(@max(nw, 1)));
                bit_sum += bpw * @as(f64, @floatFromInt(nw));
                if (ei == 0 or (e_count <= 2 and part.rows <= 128)) {
                    const w_dec = try dequantizeViewF64(allocator, part);
                    if (!allFiniteF64(w_dec)) return error.NonFiniteDequantizedWeights;
                }
            }
        }
        split.deinit(allocator);
        return .{
            .n_logical = n_logical,
            .weight_sum = weight_sum,
            .bit_sum = bit_sum,
            .has_cb = has_cb,
            .used_mask = used_mask,
        };
    }

    try validateSupportedRotParams(rows_u32, cols_u32, rot_in, rot_out);
    var cb_a: ?[8]i8 = null;
    var cb_b: ?[8]i8 = null;
    if (d.get("cb3_a")) |f| cb_a = try normalizeCb3Single(allocator, f);
    if (d.get("cb3_b")) |f| cb_b = try normalizeCb3Single(allocator, f);
    const view = Hi2V6TensorView{
        .codes = codes,
        .tile_off = tile_off,
        .tile_code_id = tile_code_id,
        .row_scale = row_scale,
        .rows = rows_u32,
        .cols = cols_u32,
        .rot_in = rot_in,
        .rot_out = rot_out,
        .outer_svh = outer_svh,
        .col_seed = col_seed,
        .row_seed = row_seed,
        .col_off = col_off,
        .row_off = row_off,
        .cb3_a = cb_a,
        .cb3_b = cb_b,
        .blk_scale = blk_scale,
        .blk_k = blk_k,
        .slim = slim,
    };
    const w_dec = try dequantizeViewF64(allocator, view);
    if (!allFiniteF64(w_dec)) return error.NonFiniteDequantizedWeights;
    const ntiles = view.tile_off.len - 1;
    const nbytes = tensorNbytesView(view, ntiles, slim);
    const nw = r_usize * k_usize;
    const bpw = 8.0 * @as(f64, @floatFromInt(nbytes)) /
        @as(f64, @floatFromInt(@max(nw, 1)));
    return .{
        .n_logical = 1,
        .weight_sum = nw,
        .bit_sum = bpw * @as(f64, @floatFromInt(nw)),
        .has_cb = has_cb,
        .used_mask = used_mask,
    };
}

fn fieldToV5Tensor(allocator: std.mem.Allocator, fv: FieldView) !v5.TensorData {
    try checkFieldBytes(fv.meta, fv.bytes, fv.meta.dtype.byteSize());
    return switch (fv.meta.dtype) {
        .i8 => .{ .i8 = try fieldAsI8(allocator, fv) },
        .u8 => .{ .u8 = try allocator.dupe(u8, fv.bytes) },
        .f16 => blk: {
            const bits = try fieldAsU16(allocator, fv);
            const vals = try allocator.alloc(f16, bits.len);
            for (bits, 0..) |b, i| vals[i] = @as(f16, @bitCast(b));
            break :blk .{ .f16 = vals };
        },
        .f32 => .{ .f32 = try fieldAsF32(allocator, fv) },
        .i32 => blk: {
            const raw = try fieldAsU32(allocator, fv);
            const vals = try allocator.alloc(i32, raw.len);
            for (raw, 0..) |v, i| vals[i] = @as(i32, @bitCast(v));
            break :blk .{ .i32 = vals };
        },
        else => error.InvalidRowTableTensorDtype,
    };
}

fn metaToV5Shape(meta: *const safetensors.TensorMeta) !v5.TensorShape {
    const s = meta.shapeSlice();
    return switch (s.len) {
        1 => v5.TensorShape.init1(s[0]),
        2 => v5.TensorShape.init2(s[0], s[1]),
        else => error.InvalidRowTableTensorShape,
    };
}

/// Validate a row-table container through the shared `v5` port
/// (`fromRowTableTensors` + `gatherRowTable`), then require finite samples.
fn validateRowTableV5(
    allocator: std.mem.Allocator,
    sf: *const safetensors.SafetensorsFile,
    base: []const u8,
    flds: *const std.StringArrayHashMapUnmanaged(void),
) !void {
    var tensors = std.ArrayList(v5.NamedTensor).empty;
    for (flds.keys()) |fld| {
        const key = try std.fmt.allocPrint(allocator, "{s}{s}{s}", .{ base, v5.ROW_TABLE_MARK, fld });
        const tm = sf.getTensor(key) orelse return error.MissingContainerField;
        const fv = FieldView{ .meta = tm, .bytes = sf.tensorBytes(tm) };
        const full_name = try std.fmt.allocPrint(allocator, "{s}{s}{s}", .{ base, v5.ROW_TABLE_MARK, fld });
        try tensors.append(allocator, .{
            .name = full_name,
            .shape = try metaToV5Shape(tm),
            .data = try fieldToV5Tensor(allocator, fv),
        });
    }
    const rt = try v5.fromRowTableTensors(tensors.items, base, .{});
    if (rt.rows == 0) return error.InvalidRowTableShape;
    const idx = [_]usize{ 0, rt.rows - 1 };
    const sample = try v5.gatherRowTable(allocator, rt, &idx);
    for (sample) |v| {
        if (!std.math.isFinite(v)) return error.NonFiniteTensorValues;
    }
}

fn lookupLayerOverride(
    allocator: std.mem.Allocator,
    overrides: ?std.json.ObjectMap,
    base: []const u8,
) !?std.json.ObjectMap {
    const ov = overrides orelse return null;
    if (ov.get(base)) |v| {
        if (jsonAsBool(v)) {
            return jsonObject(v) orelse return error.InvalidLayerOverride;
        }
    }
    const wkey = try std.fmt.allocPrint(allocator, "{s}.weight", .{base});
    if (ov.get(wkey)) |v| {
        if (jsonAsBool(v)) {
            return jsonObject(v) orelse return error.InvalidLayerOverride;
        }
    }
    return null;
}

fn jsonU32Or(obj: std.json.ObjectMap, key: []const u8, default: u32) !u32 {
    const v = obj.get(key) orelse return default;
    const i = try jsonAsInt(v);
    if (i < 0 or i > std.math.maxInt(u32)) return error.InvalidJsonValue;
    return @intCast(i);
}

/// Port of `validate_v6_checkpoint`: structural validation across dense,
/// linear/stacked v6, and row-table containers, with index/manifest checks.
pub fn validateV6Checkpoint(
    allocator: std.mem.Allocator,
    io: std.Io,
    ckpt_dir: []const u8,
    options: ValidateOptions,
) !CheckpointValidation {
    var arena_state = std.heap.ArenaAllocator.init(allocator);
    defer arena_state.deinit();
    const arena = arena_state.allocator();

    const cfg_path = try localPath(arena, io, ckpt_dir, "config.json", true);
    if (!isFile(io, cfg_path)) return error.MissingConfig;
    const cfg_parsed = try readJsonObject(arena, io, cfg_path);
    const cfg_obj = jsonObject(cfg_parsed.value) orelse return error.InvalidConfig;
    const qcfg_val = cfg_obj.get("quantization_config") orelse return error.InvalidQuantMethod;
    const qcfg = jsonObject(qcfg_val) orelse return error.InvalidQuantMethod;
    const qm = if (qcfg.get("quant_method")) |v| jsonAsString(v) else null;
    if (qm == null or !std.mem.eql(u8, qm.?, "hi2")) return error.InvalidQuantMethod;
    const ver_str = if (qcfg.get("format_version")) |v| jsonStringCoerced(v) else "";
    const ver = staticVersionPtr(ver_str) orelse return error.UnsupportedFormatVersion;

    const def_rot_in_i = try jsonIntOr(qcfg, "rot_in", 128);
    const def_rot_out_i = try jsonIntOr(qcfg, "rot_out", 1);
    if (def_rot_in_i < 0 or def_rot_out_i < 0) return error.InvalidRotParams;
    const def_rot_in = std.math.cast(u32, def_rot_in_i) orelse return error.InvalidRotParams;
    const def_rot_out = std.math.cast(u32, def_rot_out_i) orelse return error.InvalidRotParams;
    if (!isSupportedRotIn(def_rot_in) or !isSupportedRotOut(def_rot_out)) return error.InvalidRotParams;

    const outer_svh = jsonBoolOr(qcfg, "outer_svh", true);
    const col_seed = try jsonU32Or(qcfg, "col_seed", hi2_v6.SEED_COL);
    const row_seed = try jsonU32Or(qcfg, "row_seed", hi2_v6.SEED_ROW_V6);
    const col_off = try jsonU32Or(qcfg, "col_off", 0);
    const row_off = try jsonU32Or(qcfg, "row_off", 0);

    var overrides: ?std.json.ObjectMap = null;
    if (qcfg.get("layer_overrides")) |v| {
        if (v != .object) return error.InvalidJsonValue;
        overrides = v.object;
    }
    const layout: []const u8 = if (qcfg.get("moe_layout")) |v| (jsonAsString(v) orelse "") else "per-expert";

    var groups: std.StringArrayHashMapUnmanaged([]const []const u8) = .empty;
    if (qcfg.get("moe_stacks")) |ms_val| {
        const ms = jsonObject(ms_val) orelse return error.InvalidMoeStacks;
        var mit = ms.iterator();
        while (mit.next()) |entry| {
            const gname = entry.key_ptr.*;
            const arr = switch (entry.value_ptr.*) {
                .array => |a| a,
                else => return error.InvalidMoeStacks,
            };
            const parts = try arena.alloc([]const u8, arr.items.len);
            for (arr.items, 0..) |pv, pi| {
                parts[pi] = jsonAsString(pv) orelse return error.InvalidMoeStacks;
            }
            try groups.put(arena, gname, parts);
        }
    } else {
        const gate_up = [_][]const u8{ "gate_proj", "up_proj" };
        const down = [_][]const u8{"down_proj"};
        const w13 = [_][]const u8{ "w1", "w3" };
        const w2 = [_][]const u8{"w2"};
        try groups.put(arena, "gate_up", try arena.dupe([]const u8, gate_up[0..]));
        try groups.put(arena, "down", try arena.dupe([]const u8, down[0..]));
        try groups.put(arena, "w13", try arena.dupe([]const u8, w13[0..]));
        try groups.put(arena, "w2", try arena.dupe([]const u8, w2[0..]));
    }

    const rep_path = try localPath(arena, io, ckpt_dir, "hi2v6_report.json", true);
    const has_report = try pathExists(arena, rep_path);
    if (options.require_report and !has_report) return error.MissingReport;

    var idx_total_size: ?i64 = null;
    const idx_path = try localPath(arena, io, ckpt_dir, "model.safetensors.index.json", true);
    if (try pathExists(arena, idx_path)) {
        const idx_parsed = try readJsonObject(arena, io, idx_path);
        if (jsonObject(idx_parsed.value)) |idx_root| {
            if (idx_root.get("metadata")) |mv| {
                if (jsonObject(mv)) |mo| {
                    if (mo.get("total_size")) |tv| {
                        if (tv == .integer) idx_total_size = tv.integer;
                    }
                }
            }
        }
    }

    const wmap = try weightMap(arena, io, ckpt_dir);
    const shards: std.StringArrayHashMapUnmanaged(void) = blk: {
        var set: std.StringArrayHashMapUnmanaged(void) = .empty;
        for (wmap.entries) |entry| try set.put(arena, entry.shard, {});
        break :blk set;
    };
    const present = try collectDirectSafetensors(arena, io, ckpt_dir);
    if (present.count() != shards.count()) return error.ShardIndexMismatch;
    for (present.keys()) |k| {
        if (!shards.contains(k)) return error.ShardIndexMismatch;
    }
    for (shards.keys()) |k| {
        if (!present.contains(k)) return error.ShardIndexMismatch;
    }

    const mark6 = ".hi2v6_";
    const mark5 = ".hi2v5_";
    const stack_mark = "part_off";

    var linear: std.StringArrayHashMapUnmanaged(ContainerInfo) = .empty;
    var row_tables: std.StringArrayHashMapUnmanaged(ContainerInfo) = .empty;
    var dense_set: std.StringArrayHashMapUnmanaged(void) = .empty;
    for (wmap.entries) |entry| {
        if (std.mem.lastIndexOf(u8, entry.name, mark6)) |idx| {
            const base = entry.name[0..idx];
            const fld = entry.name[idx + mark6.len ..];
            const gop = try linear.getOrPut(arena, base);
            if (!gop.found_existing) gop.value_ptr.* = .{ .shard = entry.shard };
            if (!std.mem.eql(u8, gop.value_ptr.shard, entry.shard)) return error.ContainerFieldsSplitAcrossShards;
            try gop.value_ptr.fields.put(arena, fld, {});
        } else if (std.mem.lastIndexOf(u8, entry.name, mark5)) |idx| {
            const base = entry.name[0..idx];
            const fld = entry.name[idx + mark5.len ..];
            const gop = try row_tables.getOrPut(arena, base);
            if (!gop.found_existing) gop.value_ptr.* = .{ .shard = entry.shard };
            if (!std.mem.eql(u8, gop.value_ptr.shard, entry.shard)) return error.ContainerFieldsSplitAcrossShards;
            try gop.value_ptr.fields.put(arena, fld, {});
        } else {
            try dense_set.put(arena, entry.name, {});
        }
    }
    if (linear.count() == 0 and row_tables.count() == 0) return error.ZeroQuantizedTensors;

    const linear_keys = try sortedStringKeys(arena, linear.keys());
    const row_table_keys = try sortedStringKeys(arena, row_tables.keys());
    const shard_keys = try sortedStringKeys(arena, shards.keys());

    var logical_count: usize = 0;
    var stack_count: usize = 0;
    var row_table_count: usize = 0;
    var weight_sum: usize = 0;
    var bit_sum: f64 = 0.0;
    var total_tensor_bytes: usize = 0;
    var has_cb_tables = false;
    var used_mask_all: [hi2_v6.CODES_V6.len]bool = @splat(false);
    var quant_logical: std.StringArrayHashMapUnmanaged(void) = .empty;

    for (shard_keys) |shard| {
        const shard_path = try localPath(arena, io, ckpt_dir, shard, true);
        var opened = try openSafetensors(arena, io, shard_path);
        defer opened.deinit();

        var actual_keys: std.StringArrayHashMapUnmanaged(void) = .empty;
        for (opened.sf.tensors) |tm| {
            try actual_keys.put(arena, tm.name, {});
        }
        var expected_keys: std.StringArrayHashMapUnmanaged(void) = .empty;
        for (wmap.entries) |entry| {
            if (std.mem.eql(u8, entry.shard, shard)) try expected_keys.put(arena, entry.name, {});
        }
        if (actual_keys.count() != expected_keys.count()) return error.TensorIndexCoverageMismatch;
        for (actual_keys.keys()) |k| {
            if (!expected_keys.contains(k)) return error.TensorIndexCoverageMismatch;
        }

        for (0..opened.sf.tensors.len) |ti| {
            const tm = &opened.sf.tensors[ti];
            const expected_bytes = std.math.mul(usize, tm.numel(), tm.dtype.byteSize()) catch return error.InvalidTensorSize;
            const bytes = opened.sf.tensorBytes(tm);
            if (bytes.len != expected_bytes) return error.InvalidTensorSize;
            total_tensor_bytes += expected_bytes;
        }

        for (0..opened.sf.tensors.len) |ti| {
            const tm = &opened.sf.tensors[ti];
            if (dense_set.contains(tm.name)) {
                try checkFiniteField(.{ .meta = tm, .bytes = opened.sf.tensorBytes(tm) });
            }
        }

        for (linear_keys) |base| {
            const info = linear.getPtr(base).?;
            if (!std.mem.eql(u8, info.shard, shard)) continue;
            const fmap = try fieldMapForContainer(arena, &opened.sf, base, mark6, &info.fields);

            var nparts: ?usize = null;
            if (info.fields.contains(stack_mark)) {
                if (!std.mem.eql(u8, layout, "stacked")) return error.InvalidV6Stack;
                const split = splitAtLastDot(base);
                const parts = groups.get(split.suffix) orelse return error.InvalidV6Stack;
                if (parts.len == 0) return error.InvalidV6Stack;
                nparts = parts.len;
                stack_count += 1;
                const po_fv = fmap.get(stack_mark) orelse return error.InvalidStackPartOff;
                if (po_fv.meta.ndim != 1) return error.InvalidStackPartOff;
                const po_n = po_fv.meta.numel();
                if (po_n < 2 or (po_n - 1) % nparts.? != 0) return error.InvalidStackPartOff;
                const e_cnt = (po_n - 1) / nparts.?;
                for (0..e_cnt) |ei| {
                    for (parts) |pname| {
                        const qname = try std.fmt.allocPrint(arena, "{s}.{d}.{s}.weight", .{ split.pre, ei, pname });
                        try quant_logical.put(arena, qname, {});
                    }
                }
            } else {
                const qname = try std.fmt.allocPrint(arena, "{s}.weight", .{base});
                try quant_logical.put(arena, qname, {});
            }

            var ri_i: i64 = @intCast(def_rot_in);
            var ro_i: i64 = @intCast(def_rot_out);
            if (try lookupLayerOverride(arena, overrides, base)) |ov_obj| {
                ri_i = try jsonIntOr(ov_obj, "rot_in", ri_i);
                ro_i = try jsonIntOr(ov_obj, "rot_out", ro_i);
            }
            if (ri_i < 0 or ro_i < 0) return error.InvalidRotParams;
            const ri_u32 = std.math.cast(u32, ri_i) orelse return error.InvalidRotParams;
            const ro_u32 = std.math.cast(u32, ro_i) orelse return error.InvalidRotParams;
            if (!isSupportedRotIn(ri_u32) or !isSupportedRotOut(ro_u32)) return error.InvalidRotParams;
            const stats = try validateV6Container(
                arena,
                &fmap,
                @intCast(ri_u32),
                @intCast(ro_u32),
                outer_svh,
                col_seed,
                row_seed,
                col_off,
                row_off,
                nparts,
            );
            logical_count += stats.n_logical;
            weight_sum += stats.weight_sum;
            bit_sum += stats.bit_sum;
            has_cb_tables = has_cb_tables or stats.has_cb;
            for (stats.used_mask, 0..) |used, ci| {
                if (used) used_mask_all[ci] = true;
            }
        }

        for (row_table_keys) |base| {
            const info = row_tables.getPtr(base).?;
            if (!std.mem.eql(u8, info.shard, shard)) continue;
            try validateRowTableV5(arena, &opened.sf, base, &info.fields);
            row_table_count += 1;
            const qname = try std.fmt.allocPrint(arena, "{s}.weight", .{base});
            try quant_logical.put(arena, qname, {});
        }
    }

    for (quant_logical.keys()) |name| {
        if (dense_set.contains(name)) return error.DuplicateLogicalTensors;
    }
    if (idx_total_size) |exp| {
        if (exp < 0 or @as(usize, @intCast(exp)) != total_tensor_bytes) return error.IndexTotalSizeMismatch;
    }
    if (qcfg.get("requires")) |req_val| {
        if (req_val == .array) {
            const req_arr = req_val.array;
            for (hi2_v6.CODES_V6, 0..) |spec, ci| {
                if (!used_mask_all[ci]) continue;
                var found = false;
                for (req_arr.items) |item| {
                    if (jsonAsString(item)) |s| {
                        if (std.mem.eql(u8, s, spec.name)) found = true;
                    }
                }
                if (!found) return error.RequiresMissesActiveCodes;
            }
        }
    }
    if (options.expected_tensors) |expected| {
        var expected_set: std.StringArrayHashMapUnmanaged(void) = .empty;
        for (expected) |name| try expected_set.put(arena, name, {});
        if (expected_set.count() != quant_logical.count()) return error.ExpectedTensorMismatch;
        for (expected_set.keys()) |name| {
            if (!quant_logical.contains(name)) return error.ExpectedTensorMismatch;
        }
    }

    var manifest_res: ?ManifestVerifyResult = null;
    if (options.verify_manifest) {
        const mpath = try joinRootRelative(arena, ckpt_dir, MANIFEST_FILENAME);
        if (isFile(io, mpath)) {
            manifest_res = try verifySha256Manifest(arena, io, ckpt_dir);
        }
    }

    var code_names: [hi2_v6.CODES_V6.len][]const u8 = @splat("");
    var code_count: usize = 0;
    for (hi2_v6.CODES_V6, 0..) |spec, ci| {
        if (used_mask_all[ci]) {
            code_names[code_count] = spec.name;
            code_count += 1;
        }
    }
    std.mem.sort([]const u8, code_names[0..code_count], {}, stringLessThan);

    const avg_bpw = bit_sum / @as(f64, @floatFromInt(@max(weight_sum, 1)));
    var result = CheckpointValidation{
        .format_version = ver,
        .tensors = logical_count,
        .row_tables = row_table_count,
        .stacks = stack_count,
        .codes_used_count = code_count,
        .avg_bpw = roundHalfEvenF64(avg_bpw * 1e6) / 1e6,
        .has_cb3_overrides = has_cb_tables,
        .non_quantized_tensors = dense_set.count(),
        .shards = shards.count(),
        .report_checked = has_report,
        .sha256_manifest = manifest_res,
    };
    @memcpy(result.codes_used[0..code_count], code_names[0..code_count]);
    return result;
}

/// Port of `checkpoint.validate_checkpoint` for v6: validate the checkpoint,
/// then check any portable bundle manifest (false when absent).
pub fn validateCheckpoint(
    allocator: std.mem.Allocator,
    io: std.Io,
    dst: []const u8,
    options: ValidateOptions,
) !CheckpointValidation {
    var result = try validateV6Checkpoint(allocator, io, dst, options);
    result.portable_manifest_checked = try validatePortableManifest(allocator, io, dst);
    return result;
}

// ---------------------------------------------------------------------------
// tests
// ---------------------------------------------------------------------------

fn testWriteFile(io: std.Io, path: []const u8, data: []const u8) !void {
    try std.Io.Dir.cwd().writeFile(io, .{ .sub_path = path, .data = data });
}

fn testLeU32(allocator: std.mem.Allocator, values: []const u32) ![]u8 {
    const out = try allocator.alloc(u8, values.len * 4);
    for (values, 0..) |v, i| std.mem.writeInt(u32, out[i * 4 ..][0..4], v, .little);
    return out;
}

fn testLeF32(allocator: std.mem.Allocator, values: []const f32) ![]u8 {
    const out = try allocator.alloc(u8, values.len * 4);
    for (values, 0..) |v, i| {
        const bits: u32 = @bitCast(v);
        std.mem.writeInt(u32, out[i * 4 ..][0..4], bits, .little);
    }
    return out;
}

fn testLeU16(allocator: std.mem.Allocator, values: []const u16) ![]u8 {
    const out = try allocator.alloc(u8, values.len * 2);
    for (values, 0..) |v, i| std.mem.writeInt(u16, out[i * 2 ..][0..2], v, .little);
    return out;
}

fn testValidCheckpointConfig(allocator: std.mem.Allocator, format_version: []const u8) ![]u8 {
    return std.fmt.allocPrint(
        allocator,
        "{{\"quantization_config\":{{\"quant_method\":\"hi2\",\"format_version\":\"{s}\",\"rot_in\":128,\"rot_out\":1,\"outer_svh\":true}},\"model_type\":\"qwen2\"}}\n",
        .{format_version},
    );
}

fn writeValidV6Checkpoint(
    allocator: std.mem.Allocator,
    io: std.Io,
    dir_path: []const u8,
    format_version: []const u8,
    slim: bool,
) !void {
    try std.Io.Dir.cwd().createDirPath(io, dir_path);
    const cfg_path = try std.fmt.allocPrint(allocator, "{s}/config.json", .{dir_path});
    try testWriteFile(io, cfg_path, try testValidCheckpointConfig(allocator, format_version));
    const rep_path = try std.fmt.allocPrint(allocator, "{s}/hi2v6_report.json", .{dir_path});
    try testWriteFile(io, rep_path, "{}\n");

    var zero_tile: [256]i8 = @splat(0);
    var words: [48]u32 = undefined;
    try codecs_extra.packPlain6Tile(&zero_tile, &words);
    const codes = try allocator.alloc(u32, 8 * 48);
    for (0..8) |t| @memcpy(codes[t * 48 ..][0..48], words[0..]);
    const codes_bytes = try testLeU32(allocator, codes);

    const off = try allocator.alloc(u32, 9);
    for (0..9) |i| off[i] = @intCast(i * 48);
    const off_bytes = try testLeU32(allocator, off);

    const cid_len: usize = if (slim) 1 else 8;
    const cid = try allocator.alloc(u8, cid_len);
    @memset(cid, hi2_v6.codeIdByName("plain6").?);

    const rs = try allocator.alloc(f32, 16);
    @memset(rs, 1.0);
    const rs_bytes = try testLeF32(allocator, rs);

    const prefix = "model.layers.0.linear.hi2v6_";
    const f_codes = try std.fmt.allocPrint(allocator, "{s}codes", .{prefix});
    const f_off = try std.fmt.allocPrint(allocator, "{s}tile_off", .{prefix});
    const f_cid = try std.fmt.allocPrint(allocator, "{s}tile_code_id", .{prefix});
    const f_rs = try std.fmt.allocPrint(allocator, "{s}row_scale", .{prefix});
    const shp_codes = [_]usize{384};
    const shp_off = [_]usize{9};
    const shp_cid_full = [_]usize{8};
    const shp_cid_slim = [_]usize{1};
    const shp_rs = [_]usize{16};

    const model_path = try std.fmt.allocPrint(allocator, "{s}/model.safetensors", .{dir_path});
    if (slim) {
        try safetensors_write.write(allocator, io, model_path, &.{
            .{ .name = f_codes, .dtype = "I32", .shape = &shp_codes, .data = codes_bytes },
            .{ .name = f_cid, .dtype = "U8", .shape = &shp_cid_slim, .data = cid },
            .{ .name = f_rs, .dtype = "F32", .shape = &shp_rs, .data = rs_bytes },
        });
    } else {
        try safetensors_write.write(allocator, io, model_path, &.{
            .{ .name = f_codes, .dtype = "I32", .shape = &shp_codes, .data = codes_bytes },
            .{ .name = f_off, .dtype = "I32", .shape = &shp_off, .data = off_bytes },
            .{ .name = f_cid, .dtype = "U8", .shape = &shp_cid_full, .data = cid },
            .{ .name = f_rs, .dtype = "F32", .shape = &shp_rs, .data = rs_bytes },
        });
    }
}

test "valid v6.1 and slim v6.2 checkpoints validate" {
    const allocator = std.testing.allocator;
    const io = std.testing.io;
    var arena_state = std.heap.ArenaAllocator.init(allocator);
    defer arena_state.deinit();
    const arena = arena_state.allocator();
    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();
    const root = try tmp.dir.realPathFileAlloc(io, ".", allocator);
    defer allocator.free(root);

    const dir61 = try std.fmt.allocPrint(arena, "{s}/ckpt61", .{root});
    try writeValidV6Checkpoint(arena, io, dir61, "6.1", false);
    const val61 = try validateCheckpoint(arena, io, dir61, .{});
    try std.testing.expectEqualStrings("6.1", val61.format_version);
    try std.testing.expectEqual(@as(usize, 1), val61.tensors);
    try std.testing.expectEqual(@as(usize, 0), val61.row_tables);
    try std.testing.expectEqual(@as(usize, 0), val61.stacks);
    try std.testing.expectEqual(@as(usize, 1), val61.codes_used_count);
    try std.testing.expectEqualStrings("plain6", val61.codes_used[0]);
    try std.testing.expectEqual(@as(usize, 1), val61.shards);
    try std.testing.expectEqual(@as(usize, 0), val61.non_quantized_tensors);
    try std.testing.expect(val61.report_checked);
    try std.testing.expectEqual(@as(?bool, false), val61.portable_manifest_checked);

    const dir62 = try std.fmt.allocPrint(arena, "{s}/ckpt62", .{root});
    try writeValidV6Checkpoint(arena, io, dir62, "6.2", true);
    const val62 = try validateV6Checkpoint(arena, io, dir62, .{ .require_report = false });
    try std.testing.expectEqualStrings("6.2", val62.format_version);
    try std.testing.expectEqual(@as(usize, 1), val62.tensors);
    try std.testing.expectEqualStrings("plain6", val62.codes_used[0]);
    try std.testing.expect(val62.avg_bpw > 6.2 and val62.avg_bpw < 6.3);

    const conf = try runSpecConformanceV6(arena, io, .{ .checkpoint = dir61 });
    try std.testing.expectEqualStrings("6.1", conf.format_version);
    try std.testing.expect(conf.checkpoint_validation != null);
    try std.testing.expectEqualStrings("plain6", conf.checkpoint_validation.?.codes_used[0]);
}

test "numerics boundaries and error taxonomy match reference" {
    try std.testing.expectEqual(FloatPrecision.f64, highPrecision(.cpu));
    try std.testing.expectEqual(FloatPrecision.f64, highPrecision(.other));
    try std.testing.expectEqual(FloatPrecision.f32, highPrecision(.mps));
    try std.testing.expectEqual(FloatPrecision.f32, workDtype(.f32, .cpu));
    try std.testing.expectEqual(FloatPrecision.f64, workDtype(.f64, .cpu));
    try std.testing.expectEqual(FloatPrecision.f64, workDtype(.f16, .cpu));
    try std.testing.expectEqual(FloatPrecision.f32, workDtype(.f64, .mps));
    try std.testing.expectEqual(FloatPrecision.f32, workDtype(.f16, .mps));

    const at_boundary = ToleranceReport{
        .mse = CONFORMANCE_MSE_MAX,
        .a16_max_abs = CONFORMANCE_A16_MAX_ABS,
        .a8_pertok_max_abs = CONFORMANCE_A8_PERT_ON_MAX_ABS,
    };
    try checkConformanceTolerances(at_boundary);
    try checkConformanceTolerances(.{ .mse = 0.0, .a16_max_abs = 0.0, .a8_pertok_max_abs = 0.0 });
    try std.testing.expectError(error.DequantMseExceeded, checkConformanceTolerances(.{
        .mse = CONFORMANCE_MSE_MAX + 1e-9,
        .a16_max_abs = 0.0,
        .a8_pertok_max_abs = 0.0,
    }));
    try std.testing.expectError(error.A16ParityExceeded, checkConformanceTolerances(.{
        .mse = 0.0,
        .a16_max_abs = CONFORMANCE_A16_MAX_ABS + 1e-9,
        .a8_pertok_max_abs = 0.0,
    }));
    try std.testing.expectError(error.A8PertokParityExceeded, checkConformanceTolerances(.{
        .mse = 0.0,
        .a16_max_abs = 0.0,
        .a8_pertok_max_abs = CONFORMANCE_A8_PERT_ON_MAX_ABS + 1e-9,
    }));
    try std.testing.expectError(error.DequantMseExceeded, checkConformanceTolerances(.{
        .mse = std.math.nan(f64),
        .a16_max_abs = 0.0,
        .a8_pertok_max_abs = 0.0,
    }));
    try std.testing.expectError(error.A16ParityExceeded, checkConformanceTolerances(.{
        .mse = 0.0,
        .a16_max_abs = std.math.inf(f64),
        .a8_pertok_max_abs = 0.0,
    }));

    try std.testing.expectEqual(FailureKind.interrupted, classifyFailureType("KeyboardInterrupt"));
    try std.testing.expectEqual(FailureKind.incompatible_resume, classifyFailureType("IncompatibleResume"));
    try std.testing.expectEqual(FailureKind.quality_rejected, classifyFailureType("QualityRejected"));
    try std.testing.expectEqual(FailureKind.import_error, classifyFailureType("ImportError"));
    try std.testing.expectEqual(FailureKind.permission_error, classifyFailureType("PermissionError"));
    try std.testing.expectEqual(FailureKind.memory_error, classifyFailureType("MemoryError"));
    try std.testing.expectEqual(FailureKind.runtime_error, classifyFailureType("RuntimeError"));
    try std.testing.expectEqual(FailureKind.value_error, classifyFailureType("ValueError"));
    try std.testing.expectEqual(FailureKind.type_error, classifyFailureType("TypeError"));
    try std.testing.expectEqual(FailureKind.file_not_found, classifyFailureType("FileNotFoundError"));
    try std.testing.expectEqual(FailureKind.is_a_directory, classifyFailureType("IsADirectoryError"));
    try std.testing.expectEqual(FailureKind.not_a_directory, classifyFailureType("NotADirectoryError"));
    try std.testing.expectEqual(FailureKind.os_error, classifyFailureType("OSError"));
    try std.testing.expectEqual(FailureKind.worker_failure, classifyFailureType("SomethingElse"));

    const d_int = describeError(.interrupted);
    try std.testing.expectEqualStrings("interrupted", d_int.category);
    try std.testing.expectEqual(@as(u8, 130), d_int.exit_code);
    try std.testing.expectEqualStrings(MSG_INTERRUPTED, d_int.message);
    const d_invalid = describeError(.value_error);
    try std.testing.expectEqualStrings("invalid_input", d_invalid.category);
    try std.testing.expectEqual(@as(u8, 2), d_invalid.exit_code);
    try std.testing.expectEqualStrings(
        "Correct the input or recipe; use COMMAND --help and quantize --dry-run before retrying.",
        d_invalid.message,
    );
    const d_resume = describeError(.incompatible_resume);
    try std.testing.expectEqualStrings("incompatible_resume", d_resume.category);
    try std.testing.expectEqual(@as(u8, 4), d_resume.exit_code);
    const d_quality = describeError(.quality_rejected);
    try std.testing.expectEqualStrings("quality_rejected", d_quality.category);
    try std.testing.expectEqual(@as(u8, 5), d_quality.exit_code);
    const d_backend = describeError(.runtime_error);
    try std.testing.expectEqualStrings("backend_resource", d_backend.category);
    try std.testing.expectEqual(@as(u8, 3), d_backend.exit_code);
    try std.testing.expectEqualStrings(MSG_BACKEND_RESOURCE, d_backend.message);
    const d_os = describeError(.os_error);
    try std.testing.expectEqualStrings("backend_resource", d_os.category);
    try std.testing.expectEqual(@as(u8, 3), d_os.exit_code);
    try std.testing.expectEqualStrings(MSG_BACKEND_FS, d_os.message);
    const d_worker = describeError(.worker_failure);
    try std.testing.expectEqualStrings("worker_failure", d_worker.category);
    try std.testing.expectEqual(@as(u8, 6), d_worker.exit_code);
    try std.testing.expectEqualStrings(MSG_WORKER_FAILURE, d_worker.message);
}

test "path resolution rejects escapes and symlink aliases while following dangling links" {
    const allocator = std.testing.allocator;
    const io = std.testing.io;
    var arena_state = std.heap.ArenaAllocator.init(allocator);
    defer arena_state.deinit();
    const arena = arena_state.allocator();
    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();
    const tmp_root = try tmp.dir.realPathFileAlloc(io, ".", allocator);
    defer allocator.free(tmp_root);

    const root = try std.fmt.allocPrint(arena, "{s}/root", .{tmp_root});
    const sub = try std.fmt.allocPrint(arena, "{s}/sub", .{root});
    const deep = try std.fmt.allocPrint(arena, "{s}/deep", .{sub});
    const outside = try std.fmt.allocPrint(arena, "{s}/outside", .{tmp_root});
    try std.Io.Dir.cwd().createDirPath(io, deep);
    try std.Io.Dir.cwd().createDirPath(io, outside);

    const link_in = try std.fmt.allocPrint(arena, "{s}/link_in", .{root});
    const link_out = try std.fmt.allocPrint(arena, "{s}/link_out", .{root});
    const dang_out = try std.fmt.allocPrint(arena, "{s}/dang_out", .{root});
    const dang_in = try std.fmt.allocPrint(arena, "{s}/dang_in", .{root});
    try std.Io.Dir.symLinkAbsolute(io, sub, link_in, .{ .is_directory = true });
    try std.Io.Dir.symLinkAbsolute(io, outside, link_out, .{ .is_directory = true });
    const outside_missing = try std.fmt.allocPrint(arena, "{s}/missing_out", .{outside});
    try std.Io.Dir.symLinkAbsolute(io, outside_missing, dang_out, .{ .is_directory = true });
    const sub_missing = try std.fmt.allocPrint(arena, "{s}/missing_in", .{sub});
    try std.Io.Dir.symLinkAbsolute(io, sub_missing, dang_in, .{ .is_directory = true });

    const p1 = try localPath(allocator, io, root, "sub/new.txt", true);
    defer allocator.free(p1);
    try std.testing.expectEqualStrings(try std.fmt.allocPrint(arena, "{s}/new.txt", .{sub}), p1);

    const p2 = try localPath(allocator, io, root, "link_in/deep/new.txt", true);
    defer allocator.free(p2);
    try std.testing.expectEqualStrings(try std.fmt.allocPrint(arena, "{s}/deep/new.txt", .{link_in}), p2);

    const p3 = try localPath(allocator, io, root, "dang_in/new.txt", true);
    defer allocator.free(p3);
    try std.testing.expectEqualStrings(try std.fmt.allocPrint(arena, "{s}/new.txt", .{dang_in}), p3);

    try std.testing.expectError(error.PathEscapesRoot, localPath(allocator, io, root, "link_out/x", true));
    try std.testing.expectError(error.PathEscapesRoot, localPath(allocator, io, root, "dang_out/x", true));
    try std.testing.expectError(error.UnsafeCheckpointPath, localPath(allocator, io, root, "../outside/x", true));
    try std.testing.expectError(error.UnsafeCheckpointPath, localPath(allocator, io, root, "/etc/passwd", true));
    try std.testing.expectError(error.UnsafeCheckpointPath, localPath(allocator, io, root, ".", true));
    try std.testing.expectError(error.UnsafeCheckpointPath, localPath(allocator, io, root, "", true));
    try std.testing.expectError(error.UnsafeCheckpointPath, localPath(allocator, io, root, "sub/../x", false));

    const p4 = try localPath(allocator, io, root, "sub/./x", false);
    defer allocator.free(p4);
    try std.testing.expectEqualStrings(try std.fmt.allocPrint(arena, "{s}/x", .{sub}), p4);

    const out_dir = try std.fmt.allocPrint(arena, "{s}/out", .{root});
    const out_child = try std.fmt.allocPrint(arena, "{s}/out_child", .{sub});
    const inputs = [_][]const u8{sub};
    try checkOutputPaths(allocator, io, &inputs, &[_][]const u8{out_dir});
    try std.testing.expectError(error.OutputPathOverlap, checkOutputPaths(allocator, io, &inputs, &[_][]const u8{out_child}));
    const input_child = try std.fmt.allocPrint(arena, "{s}/out/file", .{sub});
    try std.testing.expectError(error.OutputPathOverlap, checkOutputPaths(allocator, io, &[_][]const u8{input_child}, &[_][]const u8{sub}));
    const inputs_two = [_][]const u8{ sub, deep };
    try checkOutputPaths(allocator, io, &inputs_two, &[_][]const u8{out_dir});
    const o1 = try std.fmt.allocPrint(arena, "{s}/o1", .{root});
    const o2 = try std.fmt.allocPrint(arena, "{s}/o2", .{root});
    const o1_child = try std.fmt.allocPrint(arena, "{s}/o1/child", .{root});
    try checkOutputPaths(allocator, io, &[_][]const u8{}, &[_][]const u8{ o1, o2 });
    try std.testing.expectError(error.OutputPathOverlap, checkOutputPaths(allocator, io, &[_][]const u8{}, &[_][]const u8{ o1, o1_child }));
    try std.testing.expectError(error.OutputPathOverlap, checkOutputPaths(allocator, io, &[_][]const u8{}, &[_][]const u8{ o1, o1 }));
    try std.testing.expectError(error.OutputPathOverlap, checkOutputPaths(allocator, io, &inputs, &[_][]const u8{link_in}));
    const link_child = try std.fmt.allocPrint(arena, "{s}/child", .{link_in});
    try std.testing.expectError(error.OutputPathOverlap, checkOutputPaths(allocator, io, &inputs, &[_][]const u8{link_child}));

    const h1 = try std.fmt.allocPrint(arena, "{s}/hard1", .{root});
    const h2 = try std.fmt.allocPrint(arena, "{s}/hard2", .{root});
    try testWriteFile(io, h1, "x");
    try std.Io.Dir.cwd().hardLink(h1, std.Io.Dir.cwd(), h2, io, .{});
    try std.testing.expectError(error.OutputPathOverlap, checkOutputPaths(allocator, io, &[_][]const u8{h1}, &[_][]const u8{h2}));
    const h3 = try std.fmt.allocPrint(arena, "{s}/hard3", .{root});
    try checkOutputPaths(allocator, io, &[_][]const u8{h1}, &[_][]const u8{h3});

    // Missing target through a dangling symlink inside the root still overlaps.
    const alias_missing = try std.fmt.allocPrint(arena, "{s}/alias_missing", .{root});
    const missing_target = try std.fmt.allocPrint(arena, "{s}/future", .{root});
    try std.Io.Dir.symLinkAbsolute(io, missing_target, alias_missing, .{ .is_directory = true });
    const future_file = try std.fmt.allocPrint(arena, "{s}/file", .{missing_target});
    try std.testing.expectError(error.OutputPathOverlap, checkOutputPaths(allocator, io, &[_][]const u8{future_file}, &[_][]const u8{alias_missing}));
}

test "conformance runner validates format version and plant fault options" {
    const allocator = std.testing.allocator;
    const io = std.testing.io;
    const golden = try verifyGoldenVectorsV6(allocator, null);
    try std.testing.expectEqual(@as(usize, 33), golden.vectors_verified);
    try std.testing.expectEqualStrings("u24_tri_k1p5", golden.vector_digests[0].name);
    try std.testing.expectEqualStrings("ac1e0572f3861b42", &golden.vector_digests[0].digest);

    try std.testing.expectError(error.UnsupportedFormatVersion, runSpecConformanceV6(allocator, io, .{ .format_version = "5.0" }));
    try std.testing.expectError(error.InvalidPlantFault, runSpecConformanceV6(allocator, io, .{ .plant_fault = "bogus" }));

    const res = try runSpecConformanceV6(allocator, io, .{ .format_version = "6.3" });
    try std.testing.expectEqualStrings("6.3", res.format_version);
    try std.testing.expectEqual(@as(usize, 33), res.vectors_verified);
    try std.testing.expect(res.checkpoint_validation == null);
    try std.testing.expect(res.manifest == null);
}

fn writeRawCheckpoint(
    allocator: std.mem.Allocator,
    io: std.Io,
    dir_path: []const u8,
    qcfg_json: []const u8,
    fields: []const safetensors_write.Field,
    with_report: bool,
) !void {
    try std.Io.Dir.cwd().createDirPath(io, dir_path);
    const cfg_json = try std.fmt.allocPrint(
        allocator,
        "{{\"quantization_config\":{s},\"model_type\":\"qwen2\"}}\n",
        .{qcfg_json},
    );
    const cfg_path = try std.fmt.allocPrint(allocator, "{s}/config.json", .{dir_path});
    try testWriteFile(io, cfg_path, cfg_json);
    if (with_report) {
        const rep_path = try std.fmt.allocPrint(allocator, "{s}/hi2v6_report.json", .{dir_path});
        try testWriteFile(io, rep_path, "{}\n");
    }
    const model_path = try std.fmt.allocPrint(allocator, "{s}/model.safetensors", .{dir_path});
    try safetensors_write.write(allocator, io, model_path, fields);
}

fn defaultV6Qcfg(arena: std.mem.Allocator) ![]u8 {
    return arena.dupe(u8, "{\"quant_method\":\"hi2\",\"format_version\":\"6.1\",\"rot_in\":128,\"rot_out\":1,\"outer_svh\":true}");
}

const LinearModelParts = struct {
    codes_bytes: []const u8,
    off_bytes: ?[]const u8,
    cid_bytes: []const u8,
    rs_bytes: []const u8,
};

fn makeZeroLinearModelParts(arena: std.mem.Allocator) !LinearModelParts {
    var zero_tile: [256]i8 = @splat(0);
    var words: [48]u32 = undefined;
    try codecs_extra.packPlain6Tile(&zero_tile, &words);
    const codes = try arena.alloc(u32, 8 * 48);
    for (0..8) |t| @memcpy(codes[t * 48 ..][0..48], words[0..]);
    const off = try arena.alloc(u32, 9);
    for (0..9) |i| off[i] = @intCast(i * 48);
    const cid = try arena.alloc(u8, 8);
    @memset(cid, hi2_v6.codeIdByName("plain6").?);
    const rs = try arena.alloc(f32, 16);
    @memset(rs, 1.0);
    return .{
        .codes_bytes = try testLeU32(arena, codes),
        .off_bytes = try testLeU32(arena, off),
        .cid_bytes = cid,
        .rs_bytes = try testLeF32(arena, rs),
    };
}

fn writeLinearCheckpointCustom(
    allocator: std.mem.Allocator,
    io: std.Io,
    dir_path: []const u8,
    qcfg_json: []const u8,
    parts: LinearModelParts,
    extra_fields: []const safetensors_write.Field,
) !void {
    const prefix = "model.layers.0.linear.hi2v6_";
    const f_codes = try std.fmt.allocPrint(allocator, "{s}codes", .{prefix});
    const f_off = try std.fmt.allocPrint(allocator, "{s}tile_off", .{prefix});
    const f_cid = try std.fmt.allocPrint(allocator, "{s}tile_code_id", .{prefix});
    const f_rs = try std.fmt.allocPrint(allocator, "{s}row_scale", .{prefix});
    const shp_codes = [_]usize{parts.codes_bytes.len / 4};
    const shp_off = [_]usize{if (parts.off_bytes) |b| b.len / 4 else 0};
    const shp_cid = [_]usize{parts.cid_bytes.len};
    const shp_rs = [_]usize{parts.rs_bytes.len / 4};

    var fields = std.ArrayList(safetensors_write.Field).empty;
    try fields.append(allocator, .{ .name = f_codes, .dtype = "I32", .shape = &shp_codes, .data = parts.codes_bytes });
    if (parts.off_bytes) |off_bytes| {
        try fields.append(allocator, .{ .name = f_off, .dtype = "I32", .shape = &shp_off, .data = off_bytes });
    }
    try fields.append(allocator, .{ .name = f_cid, .dtype = "U8", .shape = &shp_cid, .data = parts.cid_bytes });
    try fields.append(allocator, .{ .name = f_rs, .dtype = "F32", .shape = &shp_rs, .data = parts.rs_bytes });
    for (extra_fields) |f| try fields.append(allocator, f);
    try writeRawCheckpoint(allocator, io, dir_path, qcfg_json, fields.items, true);
}

fn writePortableManifestFor(allocator: std.mem.Allocator, io: std.Io, dir_path: []const u8) ![]const u8 {
    const names = [_][]const u8{ "config.json", "hi2v6_report.json", "model.safetensors" };
    var aw = std.Io.Writer.Allocating.init(allocator);
    defer aw.deinit();
    var s: std.json.Stringify = .{ .writer = &aw.writer, .options = .{ .whitespace = .indent_2 } };
    try s.beginObject();
    try s.objectField("asset_policy");
    try s.write("portable");
    try s.objectField("files");
    try s.beginObject();
    for (names) |name| {
        const path = try std.fmt.allocPrint(allocator, "{s}/{s}", .{ dir_path, name });
        const st = try std.Io.Dir.cwd().statFile(io, path, .{});
        const hex = try fileDigestHex(io, path);
        try s.objectField(name);
        try s.beginObject();
        try s.objectField("sha256");
        try s.write(hex[0..]);
        try s.objectField("size_bytes");
        try s.write(st.size);
        try s.endObject();
    }
    try s.endObject();
    try s.objectField("format");
    try s.write("hi2-portable");
    try s.objectField("quantized_weights");
    try s.write("byte_identical");
    try s.objectField("schema_version");
    try s.write(1);
    try s.endObject();
    try aw.writer.writeByte('\n');
    const out_path = try std.fmt.allocPrint(allocator, "{s}/{s}", .{ dir_path, PORTABLE_MANIFEST_FILENAME });
    try testWriteFile(io, out_path, aw.written());
    return out_path;
}

test "sha256 manifest write/verify and portable bundle checks" {
    const allocator = std.testing.allocator;
    const io = std.testing.io;
    var arena_state = std.heap.ArenaAllocator.init(allocator);
    defer arena_state.deinit();
    const arena = arena_state.allocator();
    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();
    const root = try tmp.dir.realPathFileAlloc(io, ".", allocator);
    defer allocator.free(root);

    const dir = try std.fmt.allocPrint(arena, "{s}/ckpt", .{root});
    try writeValidV6Checkpoint(arena, io, dir, "6.1", false);
    try std.testing.expectError(error.MissingManifest, verifySha256Manifest(arena, io, dir));

    const manifest_path = try writeSha256ManifestV6(allocator, io, dir, "6.1");
    defer allocator.free(manifest_path);
    try std.testing.expect(std.mem.endsWith(u8, manifest_path, MANIFEST_FILENAME));
    const parsed = try readJsonObject(arena, io, manifest_path);
    const root_obj = parsed.value.object;
    try std.testing.expectEqualStrings("6.1", root_obj.get("format_version").?.string);
    try std.testing.expectEqual(@as(i64, 1), root_obj.get("manifest_version").?.integer);
    try std.testing.expectEqual(@as(i64, 4), root_obj.get("tensor_count").?.integer);
    try std.testing.expectEqual(@as(usize, 4), root_obj.get("tensors").?.object.count());
    try std.testing.expect(root_obj.get("files").?.object.get("config.json") != null);

    const verified = try verifySha256Manifest(arena, io, dir);
    try std.testing.expect(verified.manifest_ok);
    try std.testing.expectEqual(@as(usize, 4), verified.checked_tensors);
    try std.testing.expectEqual(@as(usize, 1), verified.checked_files);

    const val = try validateV6Checkpoint(arena, io, dir, .{});
    try std.testing.expect(val.sha256_manifest != null);
    try std.testing.expectEqual(@as(usize, 4), val.sha256_manifest.?.checked_tensors);
    const val_no_manifest = try validateV6Checkpoint(arena, io, dir, .{ .verify_manifest = false });
    try std.testing.expect(val_no_manifest.sha256_manifest == null);

    const conf = try runSpecConformanceV6(arena, io, .{ .checkpoint = dir });
    try std.testing.expect(conf.manifest != null);
    try std.testing.expect(conf.checkpoint_validation.?.sha256_manifest != null);

    // Tampered aux file digest.
    const cfg_path = try std.fmt.allocPrint(arena, "{s}/config.json", .{dir});
    try testWriteFile(io, cfg_path, "{\"quantization_config\":{\"quant_method\":\"hi2\",\"format_version\":\"6.1\"}}\n");
    try std.testing.expectError(error.ManifestFileDigestMismatch, verifySha256Manifest(arena, io, dir));
    try testWriteFile(io, cfg_path, try testValidCheckpointConfig(arena, "6.1"));
    _ = try verifySha256Manifest(arena, io, dir);

    // Tampered tensor digest in the manifest.
    const mtext = try readFileAlloc(io, arena, manifest_path, io_limit_json);
    const marker = "\"sha256\": \"";
    const last = std.mem.lastIndexOf(u8, mtext, marker).?;
    const hex_pos = last + marker.len;
    const orig_char = mtext[hex_pos];
    const Mutable = struct {
        fn flip(alloc: std.mem.Allocator, s: []const u8, idx: usize) ![]u8 {
            const out = try alloc.dupe(u8, s);
            out[idx] = if (out[idx] == '0') '1' else '0';
            return out;
        }
    };
    const tampered = try Mutable.flip(arena, mtext, hex_pos);
    _ = orig_char;
    try testWriteFile(io, manifest_path, tampered);
    try std.testing.expectError(error.ManifestTensorDigestMismatch, verifySha256Manifest(arena, io, dir));

    // Rewrite the valid manifest, then remove a tracked file.
    const manifest_path2 = try writeSha256ManifestV6(allocator, io, dir, "6.1");
    allocator.free(manifest_path2);
    try std.Io.Dir.cwd().deleteFile(io, cfg_path);
    try std.testing.expectError(error.MissingTrackedFile, verifySha256Manifest(arena, io, dir));
    try testWriteFile(io, cfg_path, try testValidCheckpointConfig(arena, "6.1"));
    _ = try verifySha256Manifest(arena, io, dir);

    // Portable manifest validation and failure modes.
    try std.Io.Dir.cwd().deleteFile(io, manifest_path);
    try std.testing.expectEqual(false, try validatePortableManifest(arena, io, dir));
    _ = try writePortableManifestFor(arena, io, dir);
    try std.testing.expectEqual(true, try validatePortableManifest(arena, io, dir));
    const val_portable = try validateCheckpoint(arena, io, dir, .{});
    try std.testing.expectEqual(@as(?bool, true), val_portable.portable_manifest_checked);

    const rep_path = try std.fmt.allocPrint(arena, "{s}/hi2v6_report.json", .{dir});
    try testWriteFile(io, rep_path, "{\"tampered\":true}\n");
    try std.testing.expectError(error.PortableChecksumMismatch, validatePortableManifest(arena, io, dir));
    try testWriteFile(io, rep_path, "{}\n");

    const extra_path = try std.fmt.allocPrint(arena, "{s}/extra.txt", .{dir});
    try testWriteFile(io, extra_path, "x");
    try std.testing.expectError(error.PortableFileCoverageMismatch, validatePortableManifest(arena, io, dir));
    try std.Io.Dir.cwd().deleteFile(io, extra_path);

    const link_path = try std.fmt.allocPrint(arena, "{s}/link.txt", .{dir});
    try std.Io.Dir.symLinkAbsolute(io, cfg_path, link_path, .{});
    try std.testing.expectError(error.PortableSymlinkForbidden, validatePortableManifest(arena, io, dir));
    try std.Io.Dir.cwd().deleteFile(io, link_path);
    try std.testing.expectEqual(true, try validatePortableManifest(arena, io, dir));

    const portable_path = try std.fmt.allocPrint(arena, "{s}/{s}", .{ dir, PORTABLE_MANIFEST_FILENAME });
    try testWriteFile(io, portable_path, "{\"schema_version\":2,\"format\":\"hi2-portable\",\"files\":{\"x\":{}}}\n");
    try std.testing.expectError(error.UnsupportedPortableManifest, validatePortableManifest(arena, io, dir));
    try std.Io.Dir.cwd().deleteFile(io, portable_path);
    try std.testing.expectEqual(false, try validatePortableManifest(arena, io, dir));
}

test "row-table validation reuses shared v5 primitives and rejects malformed data" {
    const allocator = std.testing.allocator;
    const io = std.testing.io;
    var arena_state = std.heap.ArenaAllocator.init(allocator);
    defer arena_state.deinit();
    const arena = arena_state.allocator();
    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();
    const root = try tmp.dir.realPathFileAlloc(io, ".", allocator);
    defer allocator.free(root);

    const qcfg = try defaultV6Qcfg(arena);
    const ckpt_int8 = try std.fmt.allocPrint(arena, "{s}/int8row", .{root});
    const i8_data = try arena.alloc(u8, 32);
    for (i8_data, 0..) |*b, i| b.* = @bitCast(@as(i8, @intCast(@as(i32, @intCast(i % 17)) - 8)));
    const i8_vals = try arena.alloc(i8, 32);
    for (i8_data, 0..) |b, i| i8_vals[i] = @bitCast(b);
    const f16_bits = try arena.alloc(u16, 4);
    @memset(f16_bits, 0x3C00);
    const shp_ri8 = [_]usize{ 4, 8 };
    const shp_rs = [_]usize{4};
    try writeRawCheckpoint(arena, io, ckpt_int8, qcfg, &.{
        .{ .name = "model.embed.hi2v5_row_i8", .dtype = "I8", .shape = &shp_ri8, .data = std.mem.sliceAsBytes(i8_vals) },
        .{ .name = "model.embed.hi2v5_row_scale", .dtype = "F16", .shape = &shp_rs, .data = try testLeU16(arena, f16_bits) },
    }, true);
    const val_int8 = try validateCheckpoint(arena, io, ckpt_int8, .{});
    try std.testing.expectEqual(@as(usize, 0), val_int8.tensors);
    try std.testing.expectEqual(@as(usize, 1), val_int8.row_tables);
    try std.testing.expectEqual(@as(usize, 0), val_int8.non_quantized_tensors);
    try std.testing.expectEqual(@as(usize, 0), val_int8.codes_used_count);

    const ckpt_bad_i8 = try std.fmt.allocPrint(arena, "{s}/bad_int8row", .{root});
    i8_vals[0] = -128;
    try writeRawCheckpoint(arena, io, ckpt_bad_i8, qcfg, &.{
        .{ .name = "model.embed.hi2v5_row_i8", .dtype = "I8", .shape = &shp_ri8, .data = std.mem.sliceAsBytes(i8_vals) },
        .{ .name = "model.embed.hi2v5_row_scale", .dtype = "F16", .shape = &shp_rs, .data = try testLeU16(arena, f16_bits) },
    }, true);
    try std.testing.expectError(error.ForbiddenInt8RowCode, validateV6Checkpoint(arena, io, ckpt_bad_i8, .{}));
    i8_vals[0] = 0;

    const ckpt_packed = try std.fmt.allocPrint(arena, "{s}/packedrow", .{root});
    const rc_words = try arena.alloc(u32, 4);
    @memset(rc_words, 0);
    const rnb = [_]u8{ 4, 4 };
    const rsc_vals = [_]f32{ 1.0, 1.0 };
    const shp_rc = [_]usize{4};
    const shp_rnb = [_]usize{2};
    const shp_rsc = [_]usize{2};
    try writeRawCheckpoint(arena, io, ckpt_packed, qcfg, &.{
        .{ .name = "model.embed.hi2v5_row_codes", .dtype = "I32", .shape = &shp_rc, .data = try testLeU32(arena, rc_words) },
        .{ .name = "model.embed.hi2v5_row_nbits", .dtype = "U8", .shape = &shp_rnb, .data = &rnb },
        .{ .name = "model.embed.hi2v5_row_scale", .dtype = "F32", .shape = &shp_rsc, .data = try testLeF32(arena, &rsc_vals) },
    }, true);
    const val_packed = try validateCheckpoint(arena, io, ckpt_packed, .{});
    try std.testing.expectEqual(@as(usize, 0), val_packed.tensors);
    try std.testing.expectEqual(@as(usize, 1), val_packed.row_tables);

    const ckpt_bad_packed = try std.fmt.allocPrint(arena, "{s}/bad_packedrow", .{root});
    const bad_nb = [_]u8{ 5, 4 };
    try writeRawCheckpoint(arena, io, ckpt_bad_packed, qcfg, &.{
        .{ .name = "model.embed.hi2v5_row_codes", .dtype = "I32", .shape = &shp_rc, .data = try testLeU32(arena, rc_words) },
        .{ .name = "model.embed.hi2v5_row_nbits", .dtype = "U8", .shape = &shp_rnb, .data = &bad_nb },
        .{ .name = "model.embed.hi2v5_row_scale", .dtype = "F32", .shape = &shp_rsc, .data = try testLeF32(arena, &rsc_vals) },
    }, true);
    try std.testing.expectError(error.UnsupportedRowTableNbits, validateV6Checkpoint(arena, io, ckpt_bad_packed, .{}));
}

fn writeStackedCheckpoint(
    allocator: std.mem.Allocator,
    io: std.Io,
    dir_path: []const u8,
    base: []const u8,
    qcfg_json: []const u8,
    part_off_vals: []const u32,
) !void {
    var zero_tile: [256]i8 = @splat(0);
    var words: [48]u32 = undefined;
    try codecs_extra.packPlain6Tile(&zero_tile, &words);
    const n_tiles = 32;
    const codes = try allocator.alloc(u32, n_tiles * 48);
    for (0..n_tiles) |t| @memcpy(codes[t * 48 ..][0..48], words[0..]);
    const off = try allocator.alloc(u32, n_tiles + 1);
    for (0..n_tiles + 1) |i| off[i] = @intCast(i * 48);
    const cid = try allocator.alloc(u8, n_tiles);
    @memset(cid, hi2_v6.codeIdByName("plain6").?);
    const rs = try allocator.alloc(f32, 64);
    @memset(rs, 1.0);

    const p = "hi2v6_";
    const f_codes = try std.fmt.allocPrint(allocator, "{s}.{s}codes", .{ base, p });
    const f_off = try std.fmt.allocPrint(allocator, "{s}.{s}tile_off", .{ base, p });
    const f_cid = try std.fmt.allocPrint(allocator, "{s}.{s}tile_code_id", .{ base, p });
    const f_rs = try std.fmt.allocPrint(allocator, "{s}.{s}row_scale", .{ base, p });
    const f_po = try std.fmt.allocPrint(allocator, "{s}.{s}part_off", .{ base, p });
    const shp_codes = [_]usize{n_tiles * 48};
    const shp_off = [_]usize{n_tiles + 1};
    const shp_cid = [_]usize{n_tiles};
    const shp_rs = [_]usize{64};
    const shp_po = [_]usize{part_off_vals.len};
    try writeRawCheckpoint(allocator, io, dir_path, qcfg_json, &.{
        .{ .name = f_codes, .dtype = "I32", .shape = &shp_codes, .data = try testLeU32(allocator, codes) },
        .{ .name = f_off, .dtype = "I32", .shape = &shp_off, .data = try testLeU32(allocator, off) },
        .{ .name = f_cid, .dtype = "U8", .shape = &shp_cid, .data = cid },
        .{ .name = f_rs, .dtype = "F32", .shape = &shp_rs, .data = try testLeF32(allocator, rs) },
        .{ .name = f_po, .dtype = "I32", .shape = &shp_po, .data = try testLeU32(allocator, part_off_vals) },
    }, true);
}

fn expectV6Error(
    allocator: std.mem.Allocator,
    io: std.Io,
    dir: []const u8,
    expected: anyerror,
) !void {
    if (validateV6Checkpoint(allocator, io, dir, .{})) |_| {
        std.debug.print("expected error {s} for {s}\n", .{ @errorName(expected), dir });
        return error.TestExpectedError;
    } else |err| {
        if (err != expected) {
            std.debug.print("expected {s}, got {s} for {s}\n", .{ @errorName(expected), @errorName(err), dir });
            return error.TestUnexpectedError;
        }
    }
}


test "malformed v6 checkpoints and path escapes are rejected" {
    const allocator = std.testing.allocator;
    const io = std.testing.io;
    var arena_state = std.heap.ArenaAllocator.init(allocator);
    defer arena_state.deinit();
    const arena = arena_state.allocator();
    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();
    const root = try tmp.dir.realPathFileAlloc(io, ".", allocator);
    defer allocator.free(root);

    const qcfg = try defaultV6Qcfg(arena);
    const parts = try makeZeroLinearModelParts(arena);

    // Missing / malformed config and report.
    const dir_empty = try std.fmt.allocPrint(arena, "{s}/empty", .{root});
    try std.Io.Dir.cwd().createDirPath(io, dir_empty);
    try expectV6Error(arena, io, dir_empty, error.MissingConfig);

    const dir_bad_json = try std.fmt.allocPrint(arena, "{s}/bad_json", .{root});
    try std.Io.Dir.cwd().createDirPath(io, dir_bad_json);
    try testWriteFile(io, try std.fmt.allocPrint(arena, "{s}/config.json", .{dir_bad_json}), "{bad");
    try expectV6Error(arena, io, dir_bad_json, error.InvalidJson);

    const dir_root_arr = try std.fmt.allocPrint(arena, "{s}/root_arr", .{root});
    try std.Io.Dir.cwd().createDirPath(io, dir_root_arr);
    try testWriteFile(io, try std.fmt.allocPrint(arena, "{s}/config.json", .{dir_root_arr}), "[]\n");
    try expectV6Error(arena, io, dir_root_arr, error.JsonRootNotObject);

    const dir_dup = try std.fmt.allocPrint(arena, "{s}/dup_json", .{root});
    try std.Io.Dir.cwd().createDirPath(io, dir_dup);
    try testWriteFile(io, try std.fmt.allocPrint(arena, "{s}/config.json", .{dir_dup}), "{\"x\":1,\"x\":2}\n");
    try expectV6Error(arena, io, dir_dup, error.DuplicateJsonKey);

    const dir_nan = try std.fmt.allocPrint(arena, "{s}/nan_json", .{root});
    try std.Io.Dir.cwd().createDirPath(io, dir_nan);
    try testWriteFile(io, try std.fmt.allocPrint(arena, "{s}/config.json", .{dir_nan}), "{\"quantization_config\":{\"quant_method\":\"hi2\",\"rot_in\":NaN}}\n");
    try expectV6Error(arena, io, dir_nan, error.NonFiniteJsonValue);

    const dir_hi4 = try std.fmt.allocPrint(arena, "{s}/hi4", .{root});
    try writeLinearCheckpointCustom(arena, io, dir_hi4, "{\"quant_method\":\"hi4\",\"format_version\":\"6.1\"}", parts, &.{});
    try expectV6Error(arena, io, dir_hi4, error.InvalidQuantMethod);

    const dir_v5 = try std.fmt.allocPrint(arena, "{s}/v5ver", .{root});
    try writeLinearCheckpointCustom(arena, io, dir_v5, "{\"quant_method\":\"hi2\",\"format_version\":\"5.0\"}", parts, &.{});
    try expectV6Error(arena, io, dir_v5, error.UnsupportedFormatVersion);

    const dir_bad_rot = try std.fmt.allocPrint(arena, "{s}/bad_rot", .{root});
    try writeLinearCheckpointCustom(arena, io, dir_bad_rot, "{\"quant_method\":\"hi2\",\"format_version\":\"6.1\",\"rot_in\":64}", parts, &.{});
    try expectV6Error(arena, io, dir_bad_rot, error.InvalidRotParams);

    const dir_bad_override = try std.fmt.allocPrint(arena, "{s}/bad_override", .{root});
    try writeLinearCheckpointCustom(
        arena,
        io,
        dir_bad_override,
        "{\"quant_method\":\"hi2\",\"format_version\":\"6.1\",\"layer_overrides\":{\"model.layers.0.linear\":5}}",
        parts,
        &.{},
    );
    try expectV6Error(arena, io, dir_bad_override, error.InvalidLayerOverride);

    const dir_no_report = try std.fmt.allocPrint(arena, "{s}/no_report", .{root});
    try std.Io.Dir.cwd().createDirPath(io, dir_no_report);
    const prefix = "model.layers.0.linear.hi2v6_";
    const f_codes = try std.fmt.allocPrint(arena, "{s}codes", .{prefix});
    const f_off = try std.fmt.allocPrint(arena, "{s}tile_off", .{prefix});
    const f_cid = try std.fmt.allocPrint(arena, "{s}tile_code_id", .{prefix});
    const f_rs = try std.fmt.allocPrint(arena, "{s}row_scale", .{prefix});
    const shp_codes = [_]usize{parts.codes_bytes.len / 4};
    const shp_off = [_]usize{if (parts.off_bytes) |b| b.len / 4 else 0};
    const shp_cid = [_]usize{parts.cid_bytes.len};
    const shp_rs = [_]usize{parts.rs_bytes.len / 4};
    const base_fields = [_]safetensors_write.Field{
        .{ .name = f_codes, .dtype = "I32", .shape = &shp_codes, .data = parts.codes_bytes },
        .{ .name = f_off, .dtype = "I32", .shape = &shp_off, .data = parts.off_bytes.? },
        .{ .name = f_cid, .dtype = "U8", .shape = &shp_cid, .data = parts.cid_bytes },
        .{ .name = f_rs, .dtype = "F32", .shape = &shp_rs, .data = parts.rs_bytes },
    };
    try writeRawCheckpoint(arena, io, dir_no_report, qcfg, &base_fields, false);
    try expectV6Error(arena, io, dir_no_report, error.MissingReport);
    const no_rep_val = try validateV6Checkpoint(arena, io, dir_no_report, .{ .require_report = false });
    try std.testing.expect(!no_rep_val.report_checked);

    // Container structure and dtype errors.
    const dir_missing_codes = try std.fmt.allocPrint(arena, "{s}/missing_codes", .{root});
    try writeRawCheckpoint(arena, io, dir_missing_codes, qcfg, &.{
        base_fields[1], base_fields[2], base_fields[3],
    }, true);
    try expectV6Error(arena, io, dir_missing_codes, error.MissingContainerFields);

    const bogus_data = try testLeU32(arena, &[_]u32{0});
    const f_bogus = try std.fmt.allocPrint(arena, "{s}bogus", .{prefix});
    const shp_one = [_]usize{1};
    const dir_unknown_field = try std.fmt.allocPrint(arena, "{s}/unknown_field", .{root});
    try writeLinearCheckpointCustom(arena, io, dir_unknown_field, qcfg, parts, &.{
        .{ .name = f_bogus, .dtype = "I32", .shape = &shp_one, .data = bogus_data },
    });
    try expectV6Error(arena, io, dir_unknown_field, error.UnsupportedContainerFields);

    const dir_wrong_dtype = try std.fmt.allocPrint(arena, "{s}/wrong_dtype", .{root});
    const f16_rs_data = try testLeU16(arena, &[_]u16{0x3C00});
    const shp_rs16 = [_]usize{1};
    try writeRawCheckpoint(arena, io, dir_wrong_dtype, qcfg, &.{
        base_fields[0], base_fields[1], base_fields[2],
        .{ .name = f_rs, .dtype = "F16", .shape = &shp_rs16, .data = f16_rs_data },
    }, true);
    try expectV6Error(arena, io, dir_wrong_dtype, error.InvalidContainerFieldDtype);

    const rs_neg = try arena.alloc(f32, 16);
    @memset(rs_neg, -1.0);
    const parts_neg = LinearModelParts{
        .codes_bytes = parts.codes_bytes,
        .off_bytes = parts.off_bytes,
        .cid_bytes = parts.cid_bytes,
        .rs_bytes = try testLeF32(arena, rs_neg),
    };
    const dir_neg_scale = try std.fmt.allocPrint(arena, "{s}/neg_scale", .{root});
    try writeLinearCheckpointCustom(arena, io, dir_neg_scale, qcfg, parts_neg, &.{});
    try expectV6Error(arena, io, dir_neg_scale, error.InvalidRowScale);

    const rs_nan = try arena.alloc(f32, 16);
    @memset(rs_nan, 1.0);
    rs_nan[0] = std.math.nan(f32);
    const parts_nan = LinearModelParts{
        .codes_bytes = parts.codes_bytes,
        .off_bytes = parts.off_bytes,
        .cid_bytes = parts.cid_bytes,
        .rs_bytes = try testLeF32(arena, rs_nan),
    };
    const dir_nan_scale = try std.fmt.allocPrint(arena, "{s}/nan_scale", .{root});
    try writeLinearCheckpointCustom(arena, io, dir_nan_scale, qcfg, parts_nan, &.{});
    try expectV6Error(arena, io, dir_nan_scale, error.NonFiniteTensorValues);

    const off_bad_first = [_]u32{ 1, 48, 96, 144, 192, 240, 288, 336, 384 };
    const parts_bad_first = LinearModelParts{
        .codes_bytes = parts.codes_bytes,
        .off_bytes = try testLeU32(arena, &off_bad_first),
        .cid_bytes = parts.cid_bytes,
        .rs_bytes = parts.rs_bytes,
    };
    const dir_bad_first = try std.fmt.allocPrint(arena, "{s}/bad_off_first", .{root});
    try writeLinearCheckpointCustom(arena, io, dir_bad_first, qcfg, parts_bad_first, &.{});
    try expectV6Error(arena, io, dir_bad_first, error.InvalidTileOff);

    const off_bad_last = [_]u32{ 0, 48, 96, 144, 192, 240, 288, 336, 383 };
    const parts_bad_last = LinearModelParts{
        .codes_bytes = parts.codes_bytes,
        .off_bytes = try testLeU32(arena, &off_bad_last),
        .cid_bytes = parts.cid_bytes,
        .rs_bytes = parts.rs_bytes,
    };
    const dir_bad_last = try std.fmt.allocPrint(arena, "{s}/bad_off_last", .{root});
    try writeLinearCheckpointCustom(arena, io, dir_bad_last, qcfg, parts_bad_last, &.{});
    try expectV6Error(arena, io, dir_bad_last, error.InvalidTileOff);

    const cid_bad_slim = try arena.alloc(u8, 2);
    @memset(cid_bad_slim, hi2_v6.codeIdByName("plain6").?);
    const parts_bad_slim = LinearModelParts{
        .codes_bytes = parts.codes_bytes,
        .off_bytes = null,
        .cid_bytes = cid_bad_slim,
        .rs_bytes = parts.rs_bytes,
    };
    const dir_bad_slim = try std.fmt.allocPrint(arena, "{s}/bad_slim", .{root});
    try writeLinearCheckpointCustom(arena, io, dir_bad_slim, qcfg, parts_bad_slim, &.{});
    try expectV6Error(arena, io, dir_bad_slim, error.InvalidTileCodeId);

    const cid_unknown = try arena.alloc(u8, 8);
    @memset(cid_unknown, 99);
    const parts_unknown = LinearModelParts{
        .codes_bytes = parts.codes_bytes,
        .off_bytes = parts.off_bytes,
        .cid_bytes = cid_unknown,
        .rs_bytes = parts.rs_bytes,
    };
    const dir_unknown_cid = try std.fmt.allocPrint(arena, "{s}/unknown_cid", .{root});
    try writeLinearCheckpointCustom(arena, io, dir_unknown_cid, qcfg, parts_unknown, &.{});
    try expectV6Error(arena, io, dir_unknown_cid, error.UnknownHi2V6CodeId);

    const cb3_data = [_]u8{ 1, 2, 3, 4, 5, 6, 7, 8 };
    const f_cb3 = try std.fmt.allocPrint(arena, "{s}cb3_a", .{prefix});
    const shp_cb3 = [_]usize{8};
    const dir_bad_cb3 = try std.fmt.allocPrint(arena, "{s}/bad_cb3", .{root});
    try writeLinearCheckpointCustom(arena, io, dir_bad_cb3, qcfg, parts, &.{
        .{ .name = f_cb3, .dtype = "I8", .shape = &shp_cb3, .data = &cb3_data },
    });
    try expectV6Error(arena, io, dir_bad_cb3, error.InvalidCb3Table);

    const blk_bits = try arena.alloc(u16, 64);
    @memset(blk_bits, 0x3C00);
    const f_blk = try std.fmt.allocPrint(arena, "{s}blk_scale", .{prefix});
    const shp_blk = [_]usize{ 16, 4 };
    const dir_bad_blk = try std.fmt.allocPrint(arena, "{s}/bad_blk", .{root});
    try writeLinearCheckpointCustom(arena, io, dir_bad_blk, qcfg, parts, &.{
        .{ .name = f_blk, .dtype = "F16", .shape = &shp_blk, .data = try testLeU16(arena, blk_bits) },
    });
    try expectV6Error(arena, io, dir_bad_blk, error.InvalidHi2V6BlkScale);

    // plain8 -128 sentinel rejection through strict tile decode.
    const plain8_id = hi2_v6.codeIdByName("plain8").?;
    const p8_codes = try arena.alloc(u32, 8 * 64);
    @memset(p8_codes, 0);
    const p8_codes_bytes = try testLeU32(arena, p8_codes);
    p8_codes_bytes[0] = 0x80;
    const p8_off = try arena.alloc(u32, 9);
    for (0..9) |i| p8_off[i] = @intCast(i * 64);
    const p8_cid = try arena.alloc(u8, 8);
    @memset(p8_cid, plain8_id);
    const parts_p8 = LinearModelParts{
        .codes_bytes = p8_codes_bytes,
        .off_bytes = try testLeU32(arena, p8_off),
        .cid_bytes = p8_cid,
        .rs_bytes = parts.rs_bytes,
    };
    const dir_plain8 = try std.fmt.allocPrint(arena, "{s}/plain8_sentinel", .{root});
    try writeLinearCheckpointCustom(arena, io, dir_plain8, qcfg, parts_p8, &.{});
    try expectV6Error(arena, io, dir_plain8, error.InvalidPlain8Sentinel);

    // Dense tensor validation and duplicate logical names.
    const dense_nan_vals = [_]f32{ 1.0, std.math.nan(f32) };
    const f_dense = try arena.dupe(u8, "dense.weight");
    const shp_dense = [_]usize{2};
    const dir_dense_nan = try std.fmt.allocPrint(arena, "{s}/dense_nan", .{root});
    try writeLinearCheckpointCustom(arena, io, dir_dense_nan, qcfg, parts, &.{
        .{ .name = f_dense, .dtype = "F32", .shape = &shp_dense, .data = try testLeF32(arena, &dense_nan_vals) },
    });
    try expectV6Error(arena, io, dir_dense_nan, error.NonFiniteTensorValues);

    const dense_vals = [_]f32{ 1.0, 2.0 };
    const f_dup = try arena.dupe(u8, "model.layers.0.linear.weight");
    const dir_dup_logical = try std.fmt.allocPrint(arena, "{s}/dup_logical", .{root});
    try writeLinearCheckpointCustom(arena, io, dir_dup_logical, qcfg, parts, &.{
        .{ .name = f_dup, .dtype = "F32", .shape = &shp_dense, .data = try testLeF32(arena, &dense_vals) },
    });
    try expectV6Error(arena, io, dir_dup_logical, error.DuplicateLogicalTensors);

    // requires and expected_tensors checks.
    const dir_requires = try std.fmt.allocPrint(arena, "{s}/requires_bad", .{root});
    try writeLinearCheckpointCustom(
        arena,
        io,
        dir_requires,
        "{\"quant_method\":\"hi2\",\"format_version\":\"6.1\",\"requires\":[\"u24_tri_k2\"]}",
        parts,
        &.{},
    );
    try expectV6Error(arena, io, dir_requires, error.RequiresMissesActiveCodes);
    const dir_requires_ok = try std.fmt.allocPrint(arena, "{s}/requires_ok", .{root});
    try writeLinearCheckpointCustom(
        arena,
        io,
        dir_requires_ok,
        "{\"quant_method\":\"hi2\",\"format_version\":\"6.1\",\"requires\":[\"plain6\"]}",
        parts,
        &.{},
    );
    _ = try validateV6Checkpoint(arena, io, dir_requires_ok, .{});

    const dir_expected = try std.fmt.allocPrint(arena, "{s}/expected", .{root});
    try writeLinearCheckpointCustom(arena, io, dir_expected, qcfg, parts, &.{});
    const one_expected = [_][]const u8{"model.layers.0.linear.weight"};
    _ = try validateV6Checkpoint(arena, io, dir_expected, .{ .expected_tensors = &one_expected });
    const wrong_expected = [_][]const u8{"some.other.weight"};
    try std.testing.expectError(
        error.ExpectedTensorMismatch,
        validateV6Checkpoint(arena, io, dir_expected, .{ .expected_tensors = &wrong_expected }),
    );

    // Index validation: total_size, coverage, shards, traversal, duplicate keys.
    const dir_idx_total = try std.fmt.allocPrint(arena, "{s}/idx_total", .{root});
    try writeLinearCheckpointCustom(arena, io, dir_idx_total, qcfg, parts, &.{});
    const idx_names = [_][]const u8{ f_codes, f_off, f_cid, f_rs };
    {
        var aw = std.Io.Writer.Allocating.init(arena);
        var s: std.json.Stringify = .{ .writer = &aw.writer, .options = .{} };
        try s.beginObject();
        try s.objectField("metadata");
        try s.beginObject();
        try s.objectField("total_size");
        try s.write(1);
        try s.endObject();
        try s.objectField("weight_map");
        try s.beginObject();
        for (idx_names) |n| {
            try s.objectField(n);
            try s.write("model.safetensors");
        }
        try s.endObject();
        try s.endObject();
        try testWriteFile(io, try std.fmt.allocPrint(arena, "{s}/model.safetensors.index.json", .{dir_idx_total}), aw.written());
    }
    try expectV6Error(arena, io, dir_idx_total, error.IndexTotalSizeMismatch);

    const dir_idx_cov = try std.fmt.allocPrint(arena, "{s}/idx_cov", .{root});
    try writeLinearCheckpointCustom(arena, io, dir_idx_cov, qcfg, parts, &.{});
    {
        var aw = std.Io.Writer.Allocating.init(arena);
        var s: std.json.Stringify = .{ .writer = &aw.writer, .options = .{} };
        try s.beginObject();
        try s.objectField("weight_map");
        try s.beginObject();
        try s.objectField(f_codes);
        try s.write("model.safetensors");
        try s.endObject();
        try s.endObject();
        try testWriteFile(io, try std.fmt.allocPrint(arena, "{s}/model.safetensors.index.json", .{dir_idx_cov}), aw.written());
    }
    try expectV6Error(arena, io, dir_idx_cov, error.TensorIndexCoverageMismatch);

    const dir_idx_missing = try std.fmt.allocPrint(arena, "{s}/idx_missing", .{root});
    try writeLinearCheckpointCustom(arena, io, dir_idx_missing, qcfg, parts, &.{});
    {
        var aw = std.Io.Writer.Allocating.init(arena);
        var s: std.json.Stringify = .{ .writer = &aw.writer, .options = .{} };
        try s.beginObject();
        try s.objectField("weight_map");
        try s.beginObject();
        for (idx_names) |n| {
            try s.objectField(n);
            try s.write("missing.safetensors");
        }
        try s.endObject();
        try s.endObject();
        try testWriteFile(io, try std.fmt.allocPrint(arena, "{s}/model.safetensors.index.json", .{dir_idx_missing}), aw.written());
    }
    try expectV6Error(arena, io, dir_idx_missing, error.ShardIndexMismatch);

    const dir_idx_traversal = try std.fmt.allocPrint(arena, "{s}/idx_traversal", .{root});
    try writeLinearCheckpointCustom(arena, io, dir_idx_traversal, qcfg, parts, &.{});
    {
        var aw = std.Io.Writer.Allocating.init(arena);
        var s: std.json.Stringify = .{ .writer = &aw.writer, .options = .{} };
        try s.beginObject();
        try s.objectField("weight_map");
        try s.beginObject();
        for (idx_names) |n| {
            try s.objectField(n);
            try s.write("../escape.safetensors");
        }
        try s.endObject();
        try s.endObject();
        try testWriteFile(io, try std.fmt.allocPrint(arena, "{s}/model.safetensors.index.json", .{dir_idx_traversal}), aw.written());
    }
    try expectV6Error(arena, io, dir_idx_traversal, error.UnsafeCheckpointPath);

    const dir_idx_dup = try std.fmt.allocPrint(arena, "{s}/idx_dup", .{root});
    try writeLinearCheckpointCustom(arena, io, dir_idx_dup, qcfg, parts, &.{});
    try testWriteFile(
        io,
        try std.fmt.allocPrint(arena, "{s}/model.safetensors.index.json", .{dir_idx_dup}),
        "{\"weight_map\":{\"a.safetensors\":\"model.safetensors\",\"a.safetensors\":\"model.safetensors\"}}\n",
    );
    try expectV6Error(arena, io, dir_idx_dup, error.DuplicateJsonKey);

    const dir_extra_shard = try std.fmt.allocPrint(arena, "{s}/extra_shard", .{root});
    try writeLinearCheckpointCustom(arena, io, dir_extra_shard, qcfg, parts, &.{});
    const model_src = try std.fmt.allocPrint(arena, "{s}/model.safetensors", .{dir_extra_shard});
    const model_extra = try std.fmt.allocPrint(arena, "{s}/extra.safetensors", .{dir_extra_shard});
    const model_bytes = try readFileAlloc(io, arena, model_src, 1 << 30);
    try testWriteFile(io, model_extra, model_bytes);
    try expectV6Error(arena, io, dir_extra_shard, error.ShardIndexMismatch);

    // Symlink shard escape.
    const dir_link = try std.fmt.allocPrint(arena, "{s}/link_escape", .{root});
    try writeLinearCheckpointCustom(arena, io, dir_link, qcfg, parts, &.{});
    const outside_model = try std.fmt.allocPrint(arena, "{s}/outside_model.safetensors", .{root});
    const link_model_bytes = try readFileAlloc(io, arena, try std.fmt.allocPrint(arena, "{s}/model.safetensors", .{dir_link}), 1 << 30);
    try testWriteFile(io, outside_model, link_model_bytes);
    try std.Io.Dir.cwd().deleteFile(io, try std.fmt.allocPrint(arena, "{s}/model.safetensors", .{dir_link}));
    try std.Io.Dir.symLinkAbsolute(io, outside_model, try std.fmt.allocPrint(arena, "{s}/model.safetensors", .{dir_link}), .{});
    try expectV6Error(arena, io, dir_link, error.PathEscapesRoot);

}

test "stacked v6 checkpoint validation and malformed stacks" {
    const allocator = std.testing.allocator;
    const io = std.testing.io;
    var arena_state = std.heap.ArenaAllocator.init(allocator);
    defer arena_state.deinit();
    const arena = arena_state.allocator();
    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();
    const root = try tmp.dir.realPathFileAlloc(io, ".", allocator);
    defer allocator.free(root);

    const qcfg_stacked = "{\"quant_method\":\"hi2\",\"format_version\":\"6.2\",\"rot_in\":128,\"rot_out\":1,\"outer_svh\":true,\"moe_layout\":\"stacked\"}";
    const base = "model.layers.0.mlp.experts.gate_up";
    const po_vals = [_]u32{ 0, 16, 32, 48, 64 };
    const dir = try std.fmt.allocPrint(arena, "{s}/stacked", .{root});
    try writeStackedCheckpoint(arena, io, dir, base, qcfg_stacked, &po_vals);
    const val = try validateCheckpoint(arena, io, dir, .{});
    try std.testing.expectEqual(@as(usize, 1), val.stacks);
    try std.testing.expectEqual(@as(usize, 4), val.tensors);
    try std.testing.expectEqual(@as(usize, 1), val.codes_used_count);
    try std.testing.expectEqualStrings("plain6", val.codes_used[0]);
    try std.testing.expectApproxEqAbs(@as(f64, 6.421875), val.avg_bpw, 1e-9);

    const expected = [_][]const u8{
        "model.layers.0.mlp.experts.0.gate_proj.weight",
        "model.layers.0.mlp.experts.0.up_proj.weight",
        "model.layers.0.mlp.experts.1.gate_proj.weight",
        "model.layers.0.mlp.experts.1.up_proj.weight",
    };
    const val_expected = try validateV6Checkpoint(arena, io, dir, .{ .expected_tensors = &expected });
    try std.testing.expectEqual(@as(usize, 4), val_expected.tensors);
    const wrong_expected = [_][]const u8{expected[0]};
    try std.testing.expectError(error.ExpectedTensorMismatch, validateV6Checkpoint(arena, io, dir, .{ .expected_tensors = &wrong_expected }));

    const bad_po = [_]u32{ 0, 16, 32, 48, 32 };
    const dir_bad_po = try std.fmt.allocPrint(arena, "{s}/stacked_bad_po", .{root});
    try writeStackedCheckpoint(arena, io, dir_bad_po, base, qcfg_stacked, &bad_po);
    try std.testing.expectError(error.InvalidStackPartOff, validateV6Checkpoint(arena, io, dir_bad_po, .{}));

    const dir_bad_group = try std.fmt.allocPrint(arena, "{s}/stacked_bad_group", .{root});
    try writeStackedCheckpoint(arena, io, dir_bad_group, "model.layers.0.mlp.experts.bogus", qcfg_stacked, &po_vals);
    try std.testing.expectError(error.InvalidV6Stack, validateV6Checkpoint(arena, io, dir_bad_group, .{}));

    const qcfg_not_stacked = "{\"quant_method\":\"hi2\",\"format_version\":\"6.2\",\"rot_in\":128,\"rot_out\":1,\"outer_svh\":true,\"moe_layout\":\"per-expert\"}";
    const dir_not_stacked = try std.fmt.allocPrint(arena, "{s}/stacked_layout_bad", .{root});
    try writeStackedCheckpoint(arena, io, dir_not_stacked, base, qcfg_not_stacked, &po_vals);
    try std.testing.expectError(error.InvalidV6Stack, validateV6Checkpoint(arena, io, dir_not_stacked, .{}));
}
