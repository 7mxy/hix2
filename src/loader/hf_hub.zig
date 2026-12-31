const std = @import("std");
const builtin = @import("builtin");
const is_linux = builtin.os.tag == .linux;
const linux = if (is_linux) std.os.linux else struct {};
const util = @import("util");
const gguf = @import("gguf.zig");

const writeAllFd = util.common.writeAllFd;

pub const DEFAULT_HF_ENDPOINT = "https://huggingface.co";
pub const DEFAULT_REVISION = "main";

pub const ModelSpecKind = enum {
    local_pack,
    local_dir,
    hf_repo,
};

pub const ParsedModelSpec = struct {
    kind: ModelSpecKind,
    target: []const u8, // file path, dir path, or org/repo
    inline_revision: ?[]const u8 = null,
};

pub const RepoFileInfo = struct {
    rfilename: []const u8,
    size: u64 = 0,
    lfs_sha256: ?[64]u8 = null,
    lfs_size: ?u64 = null,
};

pub const RepoMeta = struct {
    allocator: std.mem.Allocator,
    repo_id: []u8,
    sha: []u8,
    files: []RepoFileInfo,

    pub fn deinit(self: *RepoMeta) void {
        self.allocator.free(self.repo_id);
        self.allocator.free(self.sha);
        for (self.files) |f| self.allocator.free(f.rfilename);
        self.allocator.free(self.files);
    }

    pub fn findFile(self: *const RepoMeta, name: []const u8) ?*const RepoFileInfo {
        for (self.files) |*f| {
            if (std.mem.eql(u8, f.rfilename, name)) return f;
        }
        return null;
    }

    /// Returns single `.hix2pack` file in the repo if present (preferring `model.hix2pack`).
    pub fn findPrebuiltHix2Pack(self: *const RepoMeta) ?*const RepoFileInfo {
        if (self.findFile("model.hix2pack")) |m| return m;
        for (self.files) |*f| {
            if (std.mem.endsWith(u8, f.rfilename, ".hix2pack")) return f;
        }
        return null;
    }

    /// Returns single top-level `*.fitq` file in the repo if present; errors if >1 (FITQ §3).
    pub fn findUniqueFitq(self: *const RepoMeta) error{MultipleFitqFiles}!?*const RepoFileInfo {
        var found: ?*const RepoFileInfo = null;
        for (self.files) |*f| {
            if (std.mem.indexOfScalar(u8, f.rfilename, '/') != null) continue;
            if (!std.mem.endsWith(u8, f.rfilename, ".fitq")) continue;
            if (found != null) return error.MultipleFitqFiles;
            found = f;
        }
        return found;
    }

    /// Returns highest-ranked top-level `*.gguf` file in the repo (skipping `mmproj`).
    pub fn findPreferredGguf(self: *const RepoMeta) ?*const RepoFileInfo {
        var best: ?*const RepoFileInfo = null;
        var best_rank: u8 = 0;
        for (self.files) |*f| {
            if (std.mem.indexOfScalar(u8, f.rfilename, '/') != null) continue;
            const r = gguf.rankGgufFilename(f.rfilename) orelse continue;
            if (best == null or r > best_rank) {
                best = f;
                best_rank = r;
            }
        }
        return best;
    }
};

fn isValidRepoSegment(seg: []const u8) bool {
    if (seg.len == 0) return false;
    for (seg) |c| {
        if (std.ascii.isAlphanumeric(c) or c == '-' or c == '_' or c == '.') continue;
        return false;
    }
    return true;
}

fn pathIsExistingDir(io: std.Io, path: []const u8) bool {
    var d = std.Io.Dir.cwd().openDir(io, path, .{}) catch return false;
    d.close(io);
    return true;
}

fn pathIsExistingFile(io: std.Io, path: []const u8) bool {
    const f = std.Io.Dir.cwd().openFile(io, path, .{}) catch return false;
    f.close(io);
    return true;
}

/// Classifies a model specifier into a local `.hix2pack`, local directory, or HuggingFace `org/repo`.
pub fn parseModelSpec(io: std.Io, raw_spec: []const u8) !ParsedModelSpec {
    const spec = std.mem.trim(u8, raw_spec, " \t\r\n");
    if (spec.len == 0) return error.InvalidModelSpec;

    if (std.mem.endsWith(u8, spec, ".hix2pack")) {
        return .{ .kind = .local_pack, .target = spec };
    }

    if (std.mem.startsWith(u8, spec, "hf://")) {
        const rest = spec["hf://".len..];
        return try parseHfRepoId(rest);
    }

    if (std.mem.startsWith(u8, spec, "/") or
        std.mem.startsWith(u8, spec, "./") or
        std.mem.startsWith(u8, spec, "../"))
    {
        return .{ .kind = .local_dir, .target = spec };
    }

    if (pathIsExistingFile(io, spec) and std.mem.endsWith(u8, spec, ".hix2pack")) {
        return .{ .kind = .local_pack, .target = spec };
    }
    if (pathIsExistingDir(io, spec)) {
        return .{ .kind = .local_dir, .target = spec };
    }

    return parseHfRepoId(spec) catch error.InvalidModelSpec;
}

fn parseHfRepoId(spec: []const u8) !ParsedModelSpec {
    const at_pos = std.mem.indexOfScalar(u8, spec, '@');
    const repo_part = if (at_pos) |p| spec[0..p] else spec;
    const rev_part: ?[]const u8 = if (at_pos) |p| blk: {
        const r = spec[p + 1 ..];
        if (r.len == 0) return error.InvalidModelSpec;
        break :blk r;
    } else null;

    const slash = std.mem.indexOfScalar(u8, repo_part, '/') orelse return error.InvalidModelSpec;
    if (std.mem.indexOfScalar(u8, repo_part[slash + 1 ..], '/') != null) return error.InvalidModelSpec;
    const org = repo_part[0..slash];
    const repo = repo_part[slash + 1 ..];
    if (!isValidRepoSegment(org) or !isValidRepoSegment(repo)) return error.InvalidModelSpec;

    return .{
        .kind = .hf_repo,
        .target = repo_part,
        .inline_revision = rev_part,
    };
}

fn dirIsWritable(allocator: std.mem.Allocator, io: std.Io, dir_path: []const u8) bool {
    var d = std.Io.Dir.cwd().openDir(io, dir_path, .{}) catch return false;
    d.close(io);
    const probe_z = std.fmt.allocPrintSentinel(allocator, "{s}/.hix2_write_probe.{d}", .{ dir_path, util.common.getPid() }, 0) catch return false;
    defer allocator.free(probe_z);
    const fd = util.common.openFd(probe_z.ptr, .write_trunc, 0o644) catch return false;
    util.common.closeFd(fd);
    util.common.unlinkZ(probe_z.ptr);
    return true;
}

pub fn ensureDirPath(io: std.Io, path: []const u8) !void {
    try std.Io.Dir.cwd().createDirPath(io, path);
}

/// Resolves the cache root directory matching the classic HuggingFace cache layout:
/// `--cache-dir` -> `HF_HOME` (falling through if `/cache/huggingface` is
/// unmounted/unwritable) -> `/cache/huggingface` (if writable) -> `/cache` (if writable)
/// -> `$XDG_CACHE_HOME/huggingface` -> `$HOME/.cache/huggingface` -> `$TMPDIR/hix2-cache`
/// -> `/tmp/hix2-cache` (last-resort POSIX fallback when all above are unset/unwritable).
pub fn resolveCacheDir(
    allocator: std.mem.Allocator,
    io: std.Io,
    override_dir: ?[]const u8,
    environ: *const std.process.Environ.Map,
) ![]u8 {
    if (override_dir) |d| {
        if (d.len > 0) {
            try ensureDirPath(io, d);
            return try allocator.dupe(u8, d);
        }
    }
    if (environ.get("HF_HOME")) |hf_home| {
        if (hf_home.len > 0) {
            if (ensureDirPath(io, hf_home)) {
                if (dirIsWritable(allocator, io, hf_home)) {
                    return try allocator.dupe(u8, hf_home);
                }
            } else |_| {}
            // In containers with `ENV HF_HOME=/cache/huggingface` and no `-v ...:/cache/huggingface` mount,
            // fall through cleanly instead of failing with AccessDenied.
            if (!std.mem.eql(u8, hf_home, "/cache/huggingface")) {
                try ensureDirPath(io, hf_home);
                return try allocator.dupe(u8, hf_home);
            }
        }
    }
    if (comptime @import("builtin").os.tag != .windows) {
        if (dirIsWritable(allocator, io, "/cache/huggingface")) {
            return try allocator.dupe(u8, "/cache/huggingface");
        }
        if (dirIsWritable(allocator, io, "/cache")) {
            return try allocator.dupe(u8, "/cache");
        }
    }
    if (comptime @import("builtin").os.tag == .windows) {
        if (environ.get("LOCALAPPDATA")) |lad| {
            const trimmed = std.mem.trimEnd(u8, lad, "\\/");
            if (trimmed.len > 0) {
                const p = try std.fmt.allocPrint(allocator, "{s}\\huggingface", .{trimmed});
                if (ensureDirPath(io, p)) {
                    if (dirIsWritable(allocator, io, p)) return p;
                } else |_| {}
                allocator.free(p);
            }
        }
        if (environ.get("USERPROFILE")) |up| {
            const trimmed = std.mem.trimEnd(u8, up, "\\/");
            if (trimmed.len > 0) {
                const p = try std.fmt.allocPrint(allocator, "{s}\\.cache\\huggingface", .{trimmed});
                if (ensureDirPath(io, p)) {
                    if (dirIsWritable(allocator, io, p)) return p;
                } else |_| {}
                allocator.free(p);
            }
        }
        if (environ.get("TEMP") orelse environ.get("TMP")) |tmpdir| {
            const trimmed = std.mem.trimEnd(u8, tmpdir, "\\/");
            if (trimmed.len > 0) {
                const p = try std.fmt.allocPrint(allocator, "{s}\\hix2-cache", .{trimmed});
                if (ensureDirPath(io, p)) {
                    if (dirIsWritable(allocator, io, p)) return p;
                } else |_| {}
                allocator.free(p);
            }
        }
    }
    if (environ.get("XDG_CACHE_HOME")) |xdg| {
        const trimmed = std.mem.trimEnd(u8, xdg, "/\\");
        if (trimmed.len > 0) {
            const p = try std.fmt.allocPrint(allocator, "{s}/huggingface", .{trimmed});
            if (ensureDirPath(io, p)) {
                if (dirIsWritable(allocator, io, p)) {
                    return p;
                }
            } else |_| {}
            allocator.free(p);
        }
    }
    if (environ.get("HOME")) |home| {
        const trimmed = std.mem.trimEnd(u8, home, "/\\");
        if (trimmed.len > 0) {
            const p = try std.fmt.allocPrint(allocator, "{s}/.cache/huggingface", .{trimmed});
            if (ensureDirPath(io, p)) {
                if (dirIsWritable(allocator, io, p)) {
                    return p;
                }
            } else |_| {}
            allocator.free(p);
        }
    }
    if (environ.get("TMPDIR")) |tmpdir| {
        const trimmed = std.mem.trimEnd(u8, tmpdir, "/\\");
        if (trimmed.len > 0) {
            const p = try std.fmt.allocPrint(allocator, "{s}/hix2-cache", .{trimmed});
            if (ensureDirPath(io, p)) {
                if (dirIsWritable(allocator, io, p)) {
                    return p;
                }
            } else |_| {}
            allocator.free(p);
        }
    }
    const tmp_p = try allocator.dupe(u8, if (comptime @import("builtin").os.tag == .windows) "hix2-cache" else "/tmp/hix2-cache");
    errdefer allocator.free(tmp_p);
    try ensureDirPath(io, tmp_p);
    return tmp_p;
}

pub fn resolveHfEndpoint(environ: *const std.process.Environ.Map) []const u8 {
    if (environ.get("HF_ENDPOINT")) |ep| {
        if (ep.len > 0) return std.mem.trimEnd(u8, ep, "/");
    }
    return DEFAULT_HF_ENDPOINT;
}

pub fn resolveHfToken(
    allocator: std.mem.Allocator,
    io: std.Io,
    override_token: ?[]const u8,
    environ: *const std.process.Environ.Map,
) !?[]u8 {
    if (override_token) |t| {
        const trimmed = std.mem.trim(u8, t, " \t\r\n");
        if (trimmed.len > 0) return try allocator.dupe(u8, trimmed);
    }
    if (environ.get("HF_TOKEN")) |t| {
        const trimmed = std.mem.trim(u8, t, " \t\r\n");
        if (trimmed.len > 0) return try allocator.dupe(u8, trimmed);
    }
    if (environ.get("HUGGING_FACE_HUB_TOKEN")) |t| {
        const trimmed = std.mem.trim(u8, t, " \t\r\n");
        if (trimmed.len > 0) return try allocator.dupe(u8, trimmed);
    }
    if (environ.get("HF_HOME")) |hf_home| {
        if (hf_home.len > 0) {
            const p = try std.fmt.allocPrint(allocator, "{s}/token", .{hf_home});
            defer allocator.free(p);
            if (readSmallTrimmedFile(allocator, io, p)) |tok| return tok;
        }
    }
    if (environ.get("HOME") orelse if (comptime @import("builtin").os.tag == .windows) environ.get("USERPROFILE") else null) |home| {
        if (home.len > 0) {
            const p = try std.fmt.allocPrint(allocator, "{s}/.cache/huggingface/token", .{home});
            defer allocator.free(p);
            if (readSmallTrimmedFile(allocator, io, p)) |tok| return tok;
        }
    }
    return null;
}

fn readSmallTrimmedFile(allocator: std.mem.Allocator, io: std.Io, path: []const u8) ?[]u8 {
    const raw = std.Io.Dir.cwd().readFileAlloc(io, path, allocator, .limited(4096)) catch return null;
    defer allocator.free(raw);
    const trimmed = std.mem.trim(u8, raw, " \t\r\n");
    if (trimmed.len == 0) return null;
    return allocator.dupe(u8, trimmed) catch null;
}

pub fn repoDirName(allocator: std.mem.Allocator, repo_id: []const u8) ![]u8 {
    const slash = std.mem.indexOfScalar(u8, repo_id, '/') orelse return error.InvalidModelSpec;
    const org = repo_id[0..slash];
    const repo = repo_id[slash + 1 ..];
    return try std.fmt.allocPrint(allocator, "models--{s}--{s}", .{ org, repo });
}

pub fn snapshotDirPath(
    allocator: std.mem.Allocator,
    cache_dir: []const u8,
    repo_id: []const u8,
    commit_sha: []const u8,
) ![]u8 {
    const rname = try repoDirName(allocator, repo_id);
    defer allocator.free(rname);
    return try std.fmt.allocPrint(allocator, "{s}/hub/{s}/snapshots/{s}", .{ cache_dir, rname, commit_sha });
}

fn sanitizeRefName(allocator: std.mem.Allocator, revision: []const u8) ![]u8 {
    const out = try allocator.dupe(u8, revision);
    for (out) |*c| {
        if (c.* == '/') c.* = '_';
    }
    return out;
}

pub fn readCachedRevisionSha(
    allocator: std.mem.Allocator,
    io: std.Io,
    cache_dir: []const u8,
    repo_id: []const u8,
    revision: []const u8,
) !?[]u8 {
    const rname = try repoDirName(allocator, repo_id);
    defer allocator.free(rname);
    const srev = try sanitizeRefName(allocator, revision);
    defer allocator.free(srev);
    const ref_path = try std.fmt.allocPrint(allocator, "{s}/hub/{s}/refs/{s}", .{ cache_dir, rname, srev });
    defer allocator.free(ref_path);
    return readSmallTrimmedFile(allocator, io, ref_path);
}

pub fn writeCachedRevisionSha(
    allocator: std.mem.Allocator,
    io: std.Io,
    cache_dir: []const u8,
    repo_id: []const u8,
    revision: []const u8,
    commit_sha: []const u8,
) !void {
    const rname = try repoDirName(allocator, repo_id);
    defer allocator.free(rname);
    const refs_dir = try std.fmt.allocPrint(allocator, "{s}/hub/{s}/refs", .{ cache_dir, rname });
    defer allocator.free(refs_dir);
    try ensureDirPath(io, refs_dir);

    const srev = try sanitizeRefName(allocator, revision);
    defer allocator.free(srev);
    const ref_path = try std.fmt.allocPrint(allocator, "{s}/{s}", .{ refs_dir, srev });
    defer allocator.free(ref_path);
    const tmp_path = try std.fmt.allocPrint(allocator, "{s}.tmp.{d}", .{ ref_path, util.common.getPid() });
    defer allocator.free(tmp_path);

    const tmp_z = try allocator.allocSentinel(u8, tmp_path.len, 0);
    defer allocator.free(tmp_z);
    @memcpy(tmp_z, tmp_path);
    const ref_z = try allocator.allocSentinel(u8, ref_path.len, 0);
    defer allocator.free(ref_z);
    @memcpy(ref_z, ref_path);

    const fd = try util.common.openFd(tmp_z.ptr, .write_trunc, 0o644);
    errdefer util.common.closeFd(fd);
    errdefer util.common.unlinkZ(tmp_z.ptr);
    try writeAllFd(fd, commit_sha);
    try writeAllFd(fd, "\n");
    util.common.closeFd(fd);

    try util.common.renameZ(tmp_z.ptr, ref_z.ptr);
}

pub fn parseRepoMetaJson(allocator: std.mem.Allocator, repo_id: []const u8, body: []const u8) !RepoMeta {
    var parsed = try std.json.parseFromSlice(std.json.Value, allocator, body, .{});
    defer parsed.deinit();
    if (parsed.value != .object) return error.InvalidHfMetadata;
    const obj = parsed.value.object;

    const sha_val = obj.get("sha") orelse return error.InvalidHfMetadata;
    if (sha_val != .string or sha_val.string.len < 7) return error.InvalidHfMetadata;

    const sib_val = obj.get("siblings") orelse return error.InvalidHfMetadata;
    if (sib_val != .array) return error.InvalidHfMetadata;

    var files_list = std.ArrayList(RepoFileInfo).empty;
    errdefer {
        for (files_list.items) |f| allocator.free(f.rfilename);
        files_list.deinit(allocator);
    }

    for (sib_val.array.items) |item| {
        if (item != .object) continue;
        const rfn_val = item.object.get("rfilename") orelse continue;
        if (rfn_val != .string or rfn_val.string.len == 0) continue;

        var info: RepoFileInfo = .{
            .rfilename = try allocator.dupe(u8, rfn_val.string),
        };
        if (item.object.get("size")) |sz| {
            if (sz == .integer and sz.integer >= 0) info.size = @intCast(sz.integer);
        }
        if (item.object.get("lfs")) |lfs_val| {
            if (lfs_val == .object) {
                if (lfs_val.object.get("size")) |lsz| {
                    if (lsz == .integer and lsz.integer >= 0) {
                        info.lfs_size = @intCast(lsz.integer);
                        if (info.size == 0) info.size = @intCast(lsz.integer);
                    }
                }
                if (lfs_val.object.get("sha256")) |shv| {
                    if (shv == .string and shv.string.len == 64) {
                        var hex: [64]u8 = undefined;
                        @memcpy(&hex, shv.string);
                        info.lfs_sha256 = hex;
                    }
                }
            }
        }
        try files_list.append(allocator, info);
    }

    return .{
        .allocator = allocator,
        .repo_id = try allocator.dupe(u8, repo_id),
        .sha = try allocator.dupe(u8, sha_val.string),
        .files = try files_list.toOwnedSlice(allocator),
    };
}

pub const HttpStatusError = error{
    HfAuthRequired,
    HfNotFound,
    HfRateLimited,
    HfServerError,
    HfHttpError,
};

fn httpStatusToError(status: std.http.Status) ?HttpStatusError {
    return switch (status) {
        .ok, .partial_content => null,
        .unauthorized, .forbidden => error.HfAuthRequired,
        .not_found => error.HfNotFound,
        .too_many_requests => error.HfRateLimited,
        else => if (@backingInt(status) >= 500) error.HfServerError else error.HfHttpError,
    };
}

pub fn fetchRepoMeta(
    allocator: std.mem.Allocator,
    io: std.Io,
    repo_id: []const u8,
    revision: []const u8,
    token: ?[]const u8,
    endpoint: []const u8,
) !RepoMeta {
    const url = try std.fmt.allocPrint(allocator, "{s}/api/models/{s}/revision/{s}?blobs=true", .{ endpoint, repo_id, revision });
    defer allocator.free(url);

    const bytes = try httpGetBytesWithRetry(allocator, io, url, token, 8 * 1024 * 1024);
    defer allocator.free(bytes);
    return try parseRepoMetaJson(allocator, repo_id, bytes);
}

fn httpGetBytesWithRetry(
    allocator: std.mem.Allocator,
    io: std.Io,
    url: []const u8,
    token: ?[]const u8,
    max_bytes: usize,
) ![]u8 {
    var attempt: usize = 0;
    while (true) : (attempt += 1) {
        return httpGetBytesOnce(allocator, io, url, token, max_bytes) catch |err| {
            const retryable = (err == error.HfRateLimited or err == error.HfServerError or err == error.ConnectionResetByPeer or err == error.UnexpectedEndOfStream);
            if (!retryable or attempt >= 3) return err;
            const backoff_ns: u64 = @as(u64, 500_000_000) << @intCast(attempt);
            util.common.nanosleepNs(backoff_ns);
            continue;
        };
    }
}

fn httpGetBytesOnce(
    allocator: std.mem.Allocator,
    io: std.Io,
    url: []const u8,
    token: ?[]const u8,
    max_bytes: usize,
) ![]u8 {
    var client: std.http.Client = .{ .allocator = allocator, .io = io };
    defer client.deinit();

    const uri = try std.Uri.parse(url);
    var auth_buf: ?[]u8 = null;
    defer if (auth_buf) |ab| allocator.free(ab);
    var priv_hdrs: [1]std.http.Header = undefined;
    const priv_slice: []const std.http.Header = if (token) |tok| blk: {
        auth_buf = try std.fmt.allocPrint(allocator, "Bearer {s}", .{tok});
        priv_hdrs[0] = .{ .name = "authorization", .value = auth_buf.? };
        break :blk priv_hdrs[0..1];
    } else &.{};

    var req = try client.request(.GET, uri, .{
        .redirect_behavior = @fromBackingInt(@intCast(10)),
        .headers = .{
            .accept_encoding = .omit,
            .user_agent = .{ .override = "hix2/0.1" },
        },
        .privileged_headers = priv_slice,
    });
    defer req.deinit();

    try req.sendBodiless();
    var redirect_buf: [8192]u8 = undefined;
    var response = try req.receiveHead(&redirect_buf);

    if (httpStatusToError(response.head.status)) |e| return e;

    var transfer_buf: [32768]u8 = undefined;
    const rdr = response.reader(&transfer_buf);

    var out = std.ArrayList(u8).empty;
    errdefer out.deinit(allocator);
    var chunk: [32768]u8 = undefined;
    while (true) {
        const n = rdr.readSliceShort(&chunk) catch |err| switch (err) {
            error.ReadFailed => return response.bodyErr() orelse error.ReadFailed,
        };
        if (n == 0) break;
        if (out.items.len + n > max_bytes) return error.ResponseTooLarge;
        try out.appendSlice(allocator, chunk[0..n]);
        if (n < chunk.len) break;
    }
    return try out.toOwnedSlice(allocator);
}

fn hashFileSha256(fd: util.common.Fd) ![32]u8 {
    var buf: [262144]u8 = undefined;
    var hasher = std.crypto.hash.sha2.Sha256.init(.{});
    var off: u64 = 0;
    while (true) {
        const n = try util.common.preadSomeFd(fd, &buf, off);
        if (n == 0) break;
        hasher.update(buf[0..n]);
        off += n;
    }
    var digest: [32]u8 = undefined;
    hasher.final(&digest);
    return digest;
}

pub fn sha256HexMatches(digest: *const [32]u8, expected_hex: *const [64]u8) bool {
    const hex_chars = "0123456789abcdef";
    for (digest, 0..) |b, i| {
        const hi = hex_chars[b >> 4];
        const lo = hex_chars[b & 0xf];
        if (std.ascii.toLower(expected_hex[i * 2]) != hi) return false;
        if (std.ascii.toLower(expected_hex[i * 2 + 1]) != lo) return false;
    }
    return true;
}

fn fileLenFd(fd: util.common.Fd) !u64 {
    return util.common.lseekEnd(fd) catch error.StatFailed;
}

/// Downloads `{endpoint}/{repo_id}/resolve/{commit_sha}/{rfilename}` to `dst_path`
/// via `.part` + `Range` resume, optional LFS SHA256 verification, and atomic rename.
pub fn downloadRepoFile(
    allocator: std.mem.Allocator,
    io: std.Io,
    repo_id: []const u8,
    commit_sha: []const u8,
    file_info: *const RepoFileInfo,
    dst_path: []const u8,
    token: ?[]const u8,
    endpoint: []const u8,
    log_out: anytype,
) !void {
    const expected_size: ?u64 = file_info.lfs_size orelse (if (file_info.size > 0) file_info.size else null);
    if (std.Io.Dir.cwd().openFile(io, dst_path, .{})) |existing| {
        const existing_len = existing.length(io) catch 0;
        existing.close(io);
        if (expected_size == null or existing_len == expected_size.?) {
            return;
        }
    } else |_| {}

    if (std.fs.path.dirname(dst_path)) |parent| {
        try ensureDirPath(io, parent);
    }

    const part_z = try std.fmt.allocPrintSentinel(allocator, "{s}.part", .{dst_path}, 0);
    defer allocator.free(part_z);
    const dst_z = try allocator.allocSentinel(u8, dst_path.len, 0);
    defer allocator.free(dst_z);
    @memcpy(dst_z, dst_path);

    const url = try std.fmt.allocPrint(allocator, "{s}/{s}/resolve/{s}/{s}", .{ endpoint, repo_id, commit_sha, file_info.rfilename });
    defer allocator.free(url);

    var attempt: usize = 0;
    while (true) : (attempt += 1) {
        downloadRepoFileOnce(allocator, io, url, file_info, expected_size, part_z, dst_z, token, log_out) catch |err| {
            const retryable = (err == error.HfRateLimited or err == error.HfServerError or err == error.ConnectionResetByPeer or err == error.UnexpectedEndOfStream or err == error.IncompleteDownload);
            if (!retryable or attempt >= 3) return err;
            const backoff_ns: u64 = @as(u64, 500_000_000) << @intCast(attempt);
            util.common.nanosleepNs(backoff_ns);
            continue;
        };
        return;
    }
}

fn downloadRepoFileOnce(
    allocator: std.mem.Allocator,
    io: std.Io,
    url: []const u8,
    file_info: *const RepoFileInfo,
    expected_size: ?u64,
    part_z: [:0]const u8,
    dst_z: [:0]const u8,
    token: ?[]const u8,
    log_out: anytype,
) !void {
    var existing_len: u64 = 0;
    if (std.Io.Dir.cwd().openFile(io, part_z, .{})) |pf| {
        existing_len = pf.length(io) catch 0;
        pf.close(io);
    } else |_| {}

    if (expected_size) |exp| {
        if (existing_len == exp) {
            if (util.common.openFd(part_z.ptr, .read, 0)) |vfd| {
                defer util.common.closeFd(vfd);
                var sha_ok = true;
                if (file_info.lfs_sha256) |exp_hex| {
                    const dig = try hashFileSha256(vfd);
                    sha_ok = sha256HexMatches(&dig, &exp_hex);
                }
                if (sha_ok) {
                    try util.common.renameZ(part_z.ptr, dst_z.ptr);
                    return;
                }
            } else |_| {}
            util.common.unlinkZ(part_z.ptr);
            existing_len = 0;
        } else if (existing_len > exp) {
            util.common.unlinkZ(part_z.ptr);
            existing_len = 0;
        }
    }

    var client: std.http.Client = .{ .allocator = allocator, .io = io };
    defer client.deinit();

    const uri = try std.Uri.parse(url);
    var auth_buf: ?[]u8 = null;
    defer if (auth_buf) |ab| allocator.free(ab);
    var priv_hdrs: [1]std.http.Header = undefined;
    const priv_slice: []const std.http.Header = if (token) |tok| blk: {
        auth_buf = try std.fmt.allocPrint(allocator, "Bearer {s}", .{tok});
        priv_hdrs[0] = .{ .name = "authorization", .value = auth_buf.? };
        break :blk priv_hdrs[0..1];
    } else &.{};

    var range_buf: ?[]u8 = null;
    defer if (range_buf) |rb| allocator.free(rb);
    var extra_hdrs: [1]std.http.Header = undefined;
    const extra_slice: []const std.http.Header = if (existing_len > 0) blk: {
        range_buf = try std.fmt.allocPrint(allocator, "bytes={d}-", .{existing_len});
        extra_hdrs[0] = .{ .name = "range", .value = range_buf.? };
        break :blk extra_hdrs[0..1];
    } else &.{};

    var req = try client.request(.GET, uri, .{
        .redirect_behavior = @fromBackingInt(@intCast(10)),
        .headers = .{
            .accept_encoding = .omit,
            .user_agent = .{ .override = "hix2/0.1" },
        },
        .extra_headers = extra_slice,
        .privileged_headers = priv_slice,
    });
    defer req.deinit();

    try req.sendBodiless();
    var redirect_buf: [8192]u8 = undefined;
    var response = try req.receiveHead(&redirect_buf);

    if (response.head.status == .range_not_satisfiable and existing_len > 0) {
        if (expected_size != null and existing_len == expected_size.?) {
            // Complete .part waiting for verification & rename.
            if (util.common.openFd(part_z.ptr, .read, 0)) |vfd| {
                defer util.common.closeFd(vfd);
                if (file_info.lfs_sha256) |exp_hex| {
                    const dig = try hashFileSha256(vfd);
                    if (!sha256HexMatches(&dig, &exp_hex)) {
                        util.common.unlinkZ(part_z.ptr);
                        return error.ChecksumMismatch;
                    }
                }
                try util.common.renameZ(part_z.ptr, dst_z.ptr);
                return;
            } else |_| {}
        }
        util.common.unlinkZ(part_z.ptr);
        return error.IncompleteDownload;
    }

    if (httpStatusToError(response.head.status)) |e| return e;

    const appending = (response.head.status == .partial_content and existing_len > 0);
    const open_mode: util.common.OpenMode = if (appending) .rdwr_creat_append else .rdwr_creat_trunc;
    const fd = try util.common.openFd(part_z.ptr, open_mode, 0o644);
    var fd_open = true;
    errdefer if (fd_open) {
        util.common.closeFd(fd);
    };

    const resp_content_len = response.head.content_length;
    var transfer_buf: [65536]u8 = undefined;
    const rdr = response.reader(&transfer_buf);

    var total_bytes: u64 = if (appending) existing_len else 0;
    const target_total: ?u64 = expected_size orelse if (!appending) resp_content_len else null;
    var hasher = std.crypto.hash.sha2.Sha256.init(.{});
    const hash_inline = (!appending and file_info.lfs_sha256 != null);

    var next_report: u64 = (total_bytes / (256 * 1024 * 1024) + 1) * (256 * 1024 * 1024);
    var chunk: [65536]u8 = undefined;
    while (true) {
        const n = rdr.readSliceShort(&chunk) catch |err| switch (err) {
            error.ReadFailed => return response.bodyErr() orelse error.ReadFailed,
        };
        if (n == 0) break;
        try writeAllFd(fd, chunk[0..n]);
        if (hash_inline) hasher.update(chunk[0..n]);
        total_bytes += n;
        if (target_total != null and target_total.? >= 64 * 1024 * 1024 and total_bytes >= next_report) {
            const pct = @divTrunc(total_bytes * 100, target_total.?);
            const mb_done = total_bytes / (1024 * 1024);
            const mb_tot = target_total.? / (1024 * 1024);
            log_out.print("  [hf] {s}: {d}/{d} MiB ({d}%)\n", .{ file_info.rfilename, mb_done, mb_tot, pct }) catch {};
            log_out.flush() catch {};
            next_report += 256 * 1024 * 1024;
        }
        if (n < chunk.len) break;
    }

    if (expected_size) |exp| {
        const actual = try fileLenFd(fd);
        if (actual != exp) return error.IncompleteDownload;
    }

    if (file_info.lfs_sha256) |exp_hex| {
        const dig = if (hash_inline) blk: {
            var d: [32]u8 = undefined;
            hasher.final(&d);
            break :blk d;
        } else try hashFileSha256(fd);
        if (!sha256HexMatches(&dig, &exp_hex)) {
            util.common.closeFd(fd);
            fd_open = false;
            util.common.unlinkZ(part_z.ptr);
            return error.ChecksumMismatch;
        }
    }

    util.common.closeFd(fd);
    fd_open = false;
    try util.common.renameZ(part_z.ptr, dst_z.ptr);
}

test "parseModelSpec classifies local pack, local dir, and hf repo" {
    const io = std.testing.io;
    const p1 = try parseModelSpec(io, "/weights/model.hix2pack");
    try std.testing.expectEqual(ModelSpecKind.local_pack, p1.kind);

    const p2 = try parseModelSpec(io, "./checkpoints/inkling");
    try std.testing.expectEqual(ModelSpecKind.local_dir, p2.kind);

    const p3 = try parseModelSpec(io, "BlivionIaG/Inkling-2-Mini-HI2-3.5bpw");
    try std.testing.expectEqual(ModelSpecKind.hf_repo, p3.kind);
    try std.testing.expectEqualStrings("BlivionIaG/Inkling-2-Mini-HI2-3.5bpw", p3.target);
    try std.testing.expect(p3.inline_revision == null);

    const p4 = try parseModelSpec(io, "hf://org/model-v1@v4.1");
    try std.testing.expectEqual(ModelSpecKind.hf_repo, p4.kind);
    try std.testing.expectEqualStrings("org/model-v1", p4.target);
    try std.testing.expectEqualStrings("v4.1", p4.inline_revision.?);

    try std.testing.expectError(error.InvalidModelSpec, parseModelSpec(io, "not_a_repo"));
    try std.testing.expectError(error.InvalidModelSpec, parseModelSpec(io, "a/b/c"));
}

test "parseRepoMetaJson extracts sha and lfs siblings" {
    const sample =
        \\{"sha":"abc123def456","siblings":[
        \\  {"rfilename":"config.json","size":1234},
        \\  {"rfilename":"model-00001-of-00001.safetensors","size":14000,"lfs":{"sha256":"0123456789abcdef0123456789abcdef0123456789abcdef0123456789abcdef","size":14000}}
        \\]}
    ;
    var meta = try parseRepoMetaJson(std.testing.allocator, "org/repo", sample);
    defer meta.deinit();
    try std.testing.expectEqualStrings("abc123def456", meta.sha);
    try std.testing.expectEqual(@as(usize, 2), meta.files.len);
    const sf = meta.findFile("model-00001-of-00001.safetensors").?;
    try std.testing.expectEqual(@as(u64, 14000), sf.size);
    try std.testing.expect(sf.lfs_sha256 != null);
    try std.testing.expect(meta.findPrebuiltHix2Pack() == null);
}

test "sha256HexMatches validates digest hex case-insensitively" {
    var hasher = std.crypto.hash.sha2.Sha256.init(.{});
    hasher.update("abc");
    var dig: [32]u8 = undefined;
    hasher.final(&dig);
    const exp = "BA7816BF8F01CFEA414140DE5DAE2223B00361A396177A9CB410FF61F20015AD";
    try std.testing.expect(sha256HexMatches(&dig, exp));
}

test "findPreferredGguf picks best top-level GGUF and skips mmproj" {
    const sample =
        \\{"sha":"112233445566","siblings":[
        \\  {"rfilename":"mmproj-F16.gguf","size":100},
        \\  {"rfilename":"sub/drafter-Q4_K_M.gguf","size":200},
        \\  {"rfilename":"drafter-Q6_K.gguf","size":300},
        \\  {"rfilename":"drafter-Q4_K_M.gguf","size":250}
        \\]}
    ;
    var meta = try parseRepoMetaJson(std.testing.allocator, "org/df2-gguf", sample);
    defer meta.deinit();
    const picked = meta.findPreferredGguf().?;
    try std.testing.expectEqualStrings("drafter-Q4_K_M.gguf", picked.rfilename);
}

test "resolveCacheDir prefers TMPDIR over /tmp/hix2-cache fallback" {
    var threaded = std.Io.Threaded.init(std.testing.allocator, .{});
    defer threaded.deinit();
    const io = threaded.io();

    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();
    const tmp_abs = try tmp.dir.realPathFileAlloc(io, ".", std.testing.allocator);
    defer std.testing.allocator.free(tmp_abs);
    const tmp_with_slash = try std.fmt.allocPrint(std.testing.allocator, "{s}/", .{tmp_abs});
    defer std.testing.allocator.free(tmp_with_slash);

    var env_map = std.process.Environ.Map.init(std.testing.allocator);
    defer env_map.deinit();
    try env_map.put("TMPDIR", tmp_with_slash);

    const resolved = try resolveCacheDir(std.testing.allocator, io, null, &env_map);
    defer std.testing.allocator.free(resolved);

    if (dirIsWritable(std.testing.allocator, io, "/cache/huggingface")) {
        try std.testing.expectEqualStrings("/cache/huggingface", resolved);
    } else if (dirIsWritable(std.testing.allocator, io, "/cache")) {
        try std.testing.expectEqualStrings("/cache", resolved);
    } else {
        const expected = try std.fmt.allocPrint(std.testing.allocator, "{s}/hix2-cache", .{tmp_abs});
        defer std.testing.allocator.free(expected);
        try std.testing.expectEqualStrings(expected, resolved);
    }
}

test "resolveCacheDir falls back to /tmp/hix2-cache when TMPDIR is unusable" {
    var threaded = std.Io.Threaded.init(std.testing.allocator, .{});
    defer threaded.deinit();
    const io = threaded.io();

    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();
    const f = try tmp.dir.createFile(io, "not-a-dir", .{});
    f.close(io);
    const bad_tmpdir = try tmp.dir.realPathFileAlloc(io, "not-a-dir", std.testing.allocator);
    defer std.testing.allocator.free(bad_tmpdir);

    var env_map = std.process.Environ.Map.init(std.testing.allocator);
    defer env_map.deinit();
    try env_map.put("TMPDIR", bad_tmpdir);

    const resolved = try resolveCacheDir(std.testing.allocator, io, null, &env_map);
    defer std.testing.allocator.free(resolved);

    if (dirIsWritable(std.testing.allocator, io, "/cache/huggingface")) {
        try std.testing.expectEqualStrings("/cache/huggingface", resolved);
    } else if (dirIsWritable(std.testing.allocator, io, "/cache")) {
        try std.testing.expectEqualStrings("/cache", resolved);
    } else {
        try std.testing.expectEqualStrings("/tmp/hix2-cache", resolved);
    }
}

test "resolveCacheDir prefers XDG_CACHE_HOME over HOME and TMPDIR and falls through if unwritable" {
    var threaded = std.Io.Threaded.init(std.testing.allocator, .{});
    defer threaded.deinit();
    const io = threaded.io();

    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();
    try tmp.dir.createDirPath(io, "xdg");
    try tmp.dir.createDirPath(io, "home");
    try tmp.dir.createDirPath(io, "tmp");
    const bad_f = try tmp.dir.createFile(io, "bad-xdg", .{});
    bad_f.close(io);

    const xdg_abs = try tmp.dir.realPathFileAlloc(io, "xdg", std.testing.allocator);
    defer std.testing.allocator.free(xdg_abs);
    const home_abs = try tmp.dir.realPathFileAlloc(io, "home", std.testing.allocator);
    defer std.testing.allocator.free(home_abs);
    const tmp_abs = try tmp.dir.realPathFileAlloc(io, "tmp", std.testing.allocator);
    defer std.testing.allocator.free(tmp_abs);
    const bad_xdg = try tmp.dir.realPathFileAlloc(io, "bad-xdg", std.testing.allocator);
    defer std.testing.allocator.free(bad_xdg);

    if (dirIsWritable(std.testing.allocator, io, "/cache/huggingface") or dirIsWritable(std.testing.allocator, io, "/cache")) {
        return;
    }

    var env_map = std.process.Environ.Map.init(std.testing.allocator);
    defer env_map.deinit();
    try env_map.put("XDG_CACHE_HOME", xdg_abs);
    try env_map.put("HOME", home_abs);
    try env_map.put("TMPDIR", tmp_abs);

    const r_xdg = try resolveCacheDir(std.testing.allocator, io, null, &env_map);
    defer std.testing.allocator.free(r_xdg);
    const exp_xdg = try std.fmt.allocPrint(std.testing.allocator, "{s}/huggingface", .{xdg_abs});
    defer std.testing.allocator.free(exp_xdg);
    try std.testing.expectEqualStrings(exp_xdg, r_xdg);

    // Unwritable XDG_CACHE_HOME falls through cleanly to HOME/.cache/huggingface.
    try env_map.put("XDG_CACHE_HOME", bad_xdg);
    const r_home = try resolveCacheDir(std.testing.allocator, io, null, &env_map);
    defer std.testing.allocator.free(r_home);
    const exp_home = try std.fmt.allocPrint(std.testing.allocator, "{s}/.cache/huggingface", .{home_abs});
    defer std.testing.allocator.free(exp_home);
    try std.testing.expectEqualStrings(exp_home, r_home);
}
