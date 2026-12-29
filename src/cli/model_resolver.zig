const std = @import("std");
const builtin = @import("builtin");
const is_linux = builtin.os.tag == .linux;
const linux = if (is_linux) std.os.linux else struct {};
const util_mod = @import("util");
const hf_hub = @import("../loader/hf_hub.zig");
const fitq = @import("../loader/fitq.zig");
const fitq2 = @import("../loader/fitq2.zig");
const fitq_loader_common = @import("../loader/fitq_loader_common.zig");
const gguf = @import("../loader/gguf.zig");
const hix2pack = @import("../loader/hix2pack.zig");
const st_loader = @import("../loader/safetensors.zig");
const st_dir = @import("../loader/safetensors_dir.zig");
const model_config = @import("../loader/model_config.zig");
const model_pack = @import("../model/pack.zig");
const qwen4_pack_gguf = @import("../model/qwen4/pack_gguf.zig");
const glimmer_weights = @import("../model/glimmer/weights.zig");

pub const ResolvedModel = struct {
    allocator: std.mem.Allocator,
    pack_path: []u8,
    tokenizer_path: ?[]u8 = null,
    served_model_name: []u8,
    config: model_config.ModelConfig = .{},
    eos_token_id: ?u32 = null,
    snapshot_dir: ?[]u8 = null,
    from_cache: bool = false,
    packed_now: bool = false,
    pruned_bytes: u64 = 0,
    pruned_files: usize = 0,

    pub fn deinit(self: *ResolvedModel) void {
        self.allocator.free(self.pack_path);
        if (self.tokenizer_path) |tp| self.allocator.free(tp);
        self.allocator.free(self.served_model_name);
        if (self.snapshot_dir) |sd| self.allocator.free(sd);
    }
};

pub const ResolveOptions = struct {
    model_spec: ?[]const u8 = null,
    pack_file_override: ?[]const u8 = null,
    model_dir_override: ?[]const u8 = null,
    tokenizer_override: ?[]const u8 = null,
    served_model_name_override: ?[]const u8 = null,
    revision: ?[]const u8 = null,
    cache_dir: ?[]const u8 = null,
    hf_token: ?[]const u8 = null,
    offline: bool = false,
    prune_safetensors: bool = false,
};

pub const PruneStats = struct {
    files_removed: usize = 0,
    bytes_freed: u64 = 0,
};

fn pathExists(io: std.Io, path: []const u8) bool {
    const f = std.Io.Dir.cwd().openFile(io, path, .{}) catch return false;
    f.close(io);
    return true;
}

fn canOpenPack(allocator: std.mem.Allocator, pack_path: []const u8) bool {
    var s = hix2pack.Hix2PackStream.open(allocator, pack_path, false, false) catch return false;
    s.deinit();
    return true;
}

fn canOpenHfPack(allocator: std.mem.Allocator, pack_path: []const u8) bool {
    var s = hix2pack.Hix2PackStream.open(allocator, pack_path, false, false) catch return false;
    defer s.deinit();
    return (s.header.meta.flags & hix2pack.PACK_FLAG_GGML) == 0;
}

fn loadConfigFromPackPath(allocator: std.mem.Allocator, pack_path: []const u8) ?model_config.ModelConfig {
    var s = hix2pack.Hix2PackStream.open(allocator, pack_path, false, false) catch return null;
    defer s.deinit();
    return (hix2pack.loadModelConfigFromPack(allocator, &s) catch null);
}

fn readConfigMetadataInDirOrPack(allocator: std.mem.Allocator, io: std.Io, dir_path: []const u8, pack_path: ?[]const u8) !model_config.ModelConfig {
    if (try model_config.loadFromDir(allocator, io, dir_path)) |mc| {
        try mc.validateKernelSupport();
        return mc;
    }
    if (pack_path) |pp| {
        if (loadConfigFromPackPath(allocator, pp)) |mc| {
            try mc.validateKernelSupport();
            return mc;
        }
    }
    return .{};
}

pub fn extractWeightMapFiles(allocator: std.mem.Allocator, index_json_bytes: []const u8) ![][]u8 {
    var parsed = try std.json.parseFromSlice(std.json.Value, allocator, index_json_bytes, .{});
    defer parsed.deinit();
    if (parsed.value != .object) return error.InvalidSafetensorsIndex;
    const wm = parsed.value.object.get("weight_map") orelse return error.InvalidSafetensorsIndex;
    if (wm != .object) return error.InvalidSafetensorsIndex;

    var seen = std.StringHashMap(void).init(allocator);
    defer seen.deinit();
    var files = std.ArrayList([]u8).empty;
    errdefer {
        for (files.items) |f| allocator.free(f);
        files.deinit(allocator);
    }

    var it = wm.object.iterator();
    while (it.next()) |entry| {
        if (entry.value_ptr.* != .string) continue;
        const fname = entry.value_ptr.*.string;
        if (fname.len == 0 or seen.contains(fname)) continue;
        try seen.put(fname, {});
        try files.append(allocator, try allocator.dupe(u8, fname));
    }
    return try files.toOwnedSlice(allocator);
}

/// Extracts unique shard filenames from `fitq_manifest.json`'s `meta.shards` array.
pub fn extractFitq2ShardFiles(allocator: std.mem.Allocator, manifest_bytes: []const u8) ![][]u8 {
    var parsed = try std.json.parseFromSlice(std.json.Value, allocator, manifest_bytes, .{});
    defer parsed.deinit();
    if (parsed.value != .object) return error.BadShards;
    const meta = parsed.value.object.get("meta") orelse return error.BadShards;
    if (meta != .object) return error.BadShards;
    const shards_val = meta.object.get("shards") orelse return error.BadShards;
    if (shards_val != .array or shards_val.array.items.len == 0) return error.BadShards;

    var seen = std.StringHashMap(void).init(allocator);
    defer seen.deinit();
    var files = std.ArrayList([]u8).empty;
    errdefer {
        for (files.items) |f| allocator.free(f);
        files.deinit(allocator);
    }

    for (shards_val.array.items) |item| {
        if (item != .object) return error.BadShards;
        const fv = item.object.get("file") orelse return error.BadShards;
        if (fv != .string or fv.string.len == 0) return error.BadShards;
        if (std.fs.path.isAbsolute(fv.string) or std.mem.indexOf(u8, fv.string, "..") != null) return error.BadShards;
        if (seen.contains(fv.string)) continue;
        try seen.put(fv.string, {});
        try files.append(allocator, try allocator.dupe(u8, fv.string));
    }
    return try files.toOwnedSlice(allocator);
}

fn defaultServedNameForPath(allocator: std.mem.Allocator, path: []const u8) ![]u8 {
    const trimmed = std.mem.trimEnd(u8, path, "/");
    const base = std.fs.path.basename(trimmed);
    if (std.mem.endsWith(u8, base, ".hix2pack")) {
        if (std.mem.eql(u8, base, "model.hix2pack")) {
            if (std.fs.path.dirname(trimmed)) |parent| {
                const pbase = std.fs.path.basename(parent);
                if (pbase.len > 0 and !std.mem.eql(u8, pbase, "tmp")) {
                    return try allocator.dupe(u8, pbase);
                }
            }
        }
        const stem = base[0 .. base.len - ".hix2pack".len];
        if (stem.len > 0) return try allocator.dupe(u8, stem);
    } else if (std.mem.endsWith(u8, base, ".fitq")) {
        if (std.mem.eql(u8, base, "model.fitq")) {
            if (std.fs.path.dirname(trimmed)) |parent| {
                const pbase = std.fs.path.basename(parent);
                if (pbase.len > 0 and !std.mem.eql(u8, pbase, "tmp")) {
                    return try allocator.dupe(u8, pbase);
                }
            }
        }
        const stem = base[0 .. base.len - ".fitq".len];
        if (stem.len > 0) return try allocator.dupe(u8, stem);
    } else if (base.len > 0) {
        return try allocator.dupe(u8, base);
    }
    return try allocator.dupe(u8, "inkling-2-mini");
}

const ArchivedShardExpectation = struct {
    identity: st_loader.FileIdentity,
    sha256: [32]u8,
};

fn parseArchivedShardAllowlist(
    allocator: std.mem.Allocator,
    archived_shards: []const u8,
) !std.StringHashMap(ArchivedShardExpectation) {
    var map = std.StringHashMap(ArchivedShardExpectation).init(allocator);
    errdefer map.deinit();
    var lines = std.mem.splitScalar(u8, archived_shards, '\n');
    while (lines.next()) |line| {
        if (line.len == 0) continue;
        var fields = std.mem.splitScalar(u8, line, '\t');
        const name = fields.next() orelse return error.CannotPruneWithoutValidPack;
        const ident_str = fields.next() orelse return error.CannotPruneWithoutValidPack;
        const hex_str = fields.next() orelse return error.CannotPruneWithoutValidPack;
        if (fields.next() != null or name.len == 0 or hex_str.len != 64) {
            return error.CannotPruneWithoutValidPack;
        }
        const ident = st_loader.FileIdentity.parseIdentitySlice(ident_str) catch return error.CannotPruneWithoutValidPack;
        var sha256: [32]u8 = undefined;
        _ = std.fmt.hexToBytes(&sha256, hex_str) catch return error.CannotPruneWithoutValidPack;
        try map.put(name, .{ .identity = ident, .sha256 = sha256 });
    }
    return map;
}

var prune_stage_seq: std.atomic.Value(u32) = std.atomic.Value(u32).init(0);

fn renameAtNoReplace(dir_fd: st_loader.Fd, src: [*:0]const u8, dst: [*:0]const u8) bool {
    if (comptime is_linux) {
        return linux.errno(linux.renameat2(dir_fd, src, dir_fd, dst, .{ .NOREPLACE = true })) == .SUCCESS;
    } else if (comptime builtin.os.tag.isDarwin()) {
        return std.c.renameatx_np(dir_fd, src, dir_fd, dst, .{ .EXCL = true }) == 0;
    } else {
        return std.c.renameat(dir_fd, src, dir_fd, dst) == 0;
    }
}

fn openAtReadOnlyNoFollow(dir_fd: st_loader.Fd, name: [*:0]const u8) ?st_loader.Fd {
    if (comptime is_linux) {
        const rc = linux.openat(dir_fd, name, .{ .ACCMODE = .RDONLY, .NOFOLLOW = true, .CLOEXEC = true }, 0);
        if (linux.errno(rc) != .SUCCESS) return null;
        return @intCast(rc);
    } else {
        const rc = std.c.openat(dir_fd, name, .{ .ACCMODE = .RDONLY, .NOFOLLOW = true, .CLOEXEC = true }, @as(std.c.mode_t, 0));
        if (rc < 0) return null;
        return @intCast(rc);
    }
}

fn unlinkAtDir(dir_fd: st_loader.Fd, name: [*:0]const u8) bool {
    if (comptime is_linux) {
        return linux.errno(linux.unlinkat(dir_fd, name, 0)) == .SUCCESS;
    } else {
        return std.c.unlinkat(dir_fd, name, 0) == 0;
    }
}

fn pruneShardWithExactIdentity(
    allocator: std.mem.Allocator,
    dir_fd: st_loader.Fd,
    name: []const u8,
    expected: ArchivedShardExpectation,
    hash_buf: []u8,
) !?u64 {
    const name_z = try allocator.allocSentinel(u8, name.len, 0);
    defer allocator.free(name_z);
    @memcpy(name_z, name);

    const pre_id = st_loader.FileIdentity.statAtNoFollow(dir_fd, name_z.ptr) catch return null;
    if (!std.meta.eql(pre_id, expected.identity)) return null;

    const pid: u32 = util_mod.common.getPid();
    const seq = prune_stage_seq.fetchAdd(1, .monotonic);
    const stage_z = try std.fmt.allocPrintSentinel(allocator, ".hix2_prune_stage.{d}.{d}", .{ pid, seq }, 0);
    defer allocator.free(stage_z);

    if (!renameAtNoReplace(dir_fd, name_z.ptr, stage_z.ptr)) {
        return null;
    }

    const stage_fd = openAtReadOnlyNoFollow(dir_fd, stage_z.ptr) orelse {
        _ = renameAtNoReplace(dir_fd, stage_z.ptr, name_z.ptr);
        return null;
    };
    var closed = false;
    defer if (!closed) {
        util_mod.common.closeFd(stage_fd);
    };

    const staged_id = st_loader.FileIdentity.statFd(stage_fd) catch {
        _ = renameAtNoReplace(dir_fd, stage_z.ptr, name_z.ptr);
        return null;
    };
    if (!staged_id.sameFileContent(expected.identity)) {
        _ = renameAtNoReplace(dir_fd, stage_z.ptr, name_z.ptr);
        return null;
    }
    const staged_sha256 = st_loader.hashFdSha256(stage_fd, expected.identity.size, hash_buf) catch {
        _ = renameAtNoReplace(dir_fd, stage_z.ptr, name_z.ptr);
        return null;
    };
    const post_id = st_loader.FileIdentity.statFd(stage_fd) catch {
        _ = renameAtNoReplace(dir_fd, stage_z.ptr, name_z.ptr);
        return null;
    };
    if (!post_id.sameFileContent(expected.identity) or !std.mem.eql(u8, &staged_sha256, &expected.sha256)) {
        _ = renameAtNoReplace(dir_fd, stage_z.ptr, name_z.ptr);
        return null;
    }
    util_mod.common.closeFd(stage_fd);
    closed = true;

    if (!unlinkAtDir(dir_fd, stage_z.ptr)) {
        _ = renameAtNoReplace(dir_fd, stage_z.ptr, name_z.ptr);
        return error.DeleteFailed;
    }
    return staged_id.size;
}

/// Safely deletes only top-level `*.safetensors` regular files in `dir_path`
/// after verifying `verify_pack_path` opens cleanly as a valid `.hix2pack`.
/// When `meta.source_shards` is embedded in the archive (mandatory for
/// DeepSeek-V4.1), pruning is serialized under `PackLock`, the archive SHA-256
/// is verified on the same descriptor, and each shard is moved to a private
/// staging name and verified by `FileIdentity` before unlinking.
pub fn pruneSafetensorsInDir(
    allocator: std.mem.Allocator,
    io: std.Io,
    dir_path: []const u8,
    verify_pack_path: []const u8,
) !PruneStats {
    if (comptime builtin.os.tag == .windows) return error.UnsupportedOs;
    const lock = try model_pack.PackLock.acquire(allocator, verify_pack_path);
    defer lock.release();

    var pf = hix2pack.Hix2PackStream.open(allocator, verify_pack_path, false, false) catch return error.CannotPruneWithoutValidPack;
    defer pf.deinit();
    if ((pf.header.meta.flags & hix2pack.PACK_FLAG_GGML) != 0) return error.CannotPruneWithoutValidPack;
    const has_source_shards = pf.getEntry("meta.source_shards") != null;
    if ((pf.header.meta.flags & hix2pack.PACK_FLAG_ARCH_DEEPSEEK41) != 0 and !has_source_shards) {
        return error.CannotPruneWithoutValidPack;
    }
    const archived_shards_opt = if (has_source_shards)
        (pf.readVerifiedEntryAlloc(allocator, "meta.source_shards") catch return error.CannotPruneWithoutValidPack)
    else
        null;
    defer if (archived_shards_opt) |b| allocator.free(b);

    var allowlist_opt: ?std.StringHashMap(ArchivedShardExpectation) = if (archived_shards_opt) |archived|
        try parseArchivedShardAllowlist(allocator, archived)
    else
        null;
    defer if (allowlist_opt) |*al| al.deinit();

    var dir = try std.Io.Dir.cwd().openDir(io, dir_path, .{ .iterate = true });
    defer dir.close(io);

    const dir_path_z = try allocator.allocSentinel(u8, dir_path.len, 0);
    defer allocator.free(dir_path_z);
    @memcpy(dir_path_z, dir_path);
    const dir_fd: st_loader.Fd = if (comptime is_linux) blk_lnx: {
        const dir_fd_rc = linux.open(dir_path_z.ptr, .{ .ACCMODE = .RDONLY, .DIRECTORY = true, .CLOEXEC = true }, 0);
        if (linux.errno(dir_fd_rc) != .SUCCESS) return error.OpenFailed;
        break :blk_lnx @intCast(dir_fd_rc);
    } else blk_pos: {
        const dir_fd_rc = std.c.open(dir_path_z.ptr, .{ .ACCMODE = .RDONLY, .DIRECTORY = true, .CLOEXEC = true }, @as(std.c.mode_t, 0));
        if (dir_fd_rc < 0) return error.OpenFailed;
        break :blk_pos @intCast(dir_fd_rc);
    };
    defer util_mod.common.closeFd(dir_fd);

    const PruneTarget = struct {
        name: []u8,
        expected: ?ArchivedShardExpectation,
    };
    var to_delete = std.ArrayList(PruneTarget).empty;
    defer {
        for (to_delete.items) |t| allocator.free(t.name);
        to_delete.deinit(allocator);
    }

    var it = dir.iterate();
    while (try it.next(io)) |entry| {
        if (entry.kind != .file) continue;
        if (!std.mem.endsWith(u8, entry.name, ".safetensors")) continue;
        const expected: ?ArchivedShardExpectation = if (allowlist_opt) |*al| blk_id: {
            const exp = al.get(entry.name) orelse continue;
            const name_z = try allocator.allocSentinel(u8, entry.name.len, 0);
            defer allocator.free(name_z);
            @memcpy(name_z, entry.name);
            const cur = st_loader.FileIdentity.statAtNoFollow(dir_fd, name_z.ptr) catch continue;
            if (!std.meta.eql(cur, exp.identity)) continue;
            break :blk_id exp;
        } else null;
        try to_delete.append(allocator, .{ .name = try allocator.dupe(u8, entry.name), .expected = expected });
    }

    const hash_buf: ?[]u8 = if (allowlist_opt != null) try allocator.alloc(u8, 1024 * 1024) else null;
    defer if (hash_buf) |b| allocator.free(b);

    var stats: PruneStats = .{};
    for (to_delete.items) |target| {
        if (target.expected) |exp| {
            if (try pruneShardWithExactIdentity(allocator, dir_fd, target.name, exp, hash_buf.?)) |sz| {
                stats.files_removed += 1;
                stats.bytes_freed += sz;
            }
        } else {
            var fsize: u64 = 0;
            if (dir.openFile(io, target.name, .{})) |f| {
                fsize = f.length(io) catch 0;
                f.close(io);
            } else |_| {}
            try dir.deleteFile(io, target.name);
            stats.files_removed += 1;
            stats.bytes_freed += fsize;
        }
    }
    return stats;
}

pub fn defaultGgufPackPath(allocator: std.mem.Allocator, gguf_path: []const u8) ![]u8 {
    const dir_path = std.fs.path.dirname(gguf_path) orelse ".";
    const base = std.fs.path.basename(gguf_path);
    const no_ext = if (std.mem.endsWith(u8, base, ".gguf")) base[0 .. base.len - ".gguf".len] else base;
    const stem = if (std.mem.lastIndexOf(u8, no_ext, "-of-")) |of_pos| blk: {
        const before_of = no_ext[0..of_pos];
        const dash_pos = std.mem.lastIndexOfScalar(u8, before_of, '-') orelse break :blk no_ext;
        const idx_s = before_of[dash_pos + 1 ..];
        const tot_s = no_ext[of_pos + 4 ..];
        if (idx_s.len == 0 or tot_s.len == 0) break :blk no_ext;
        _ = std.fmt.parseInt(u32, idx_s, 10) catch break :blk no_ext;
        _ = std.fmt.parseInt(u32, tot_s, 10) catch break :blk no_ext;
        break :blk before_of[0..dash_pos];
    } else no_ext;
    const safe_stem = if (stem.len > 0) stem else "model";
    return std.fmt.allocPrint(allocator, "{s}/{s}.gguf.hix2pack", .{ std.mem.trimEnd(u8, dir_path, "/"), safe_stem });
}

fn findTokenizerInDir(allocator: std.mem.Allocator, io: std.Io, dir_path: []const u8) !?[]u8 {
    const trimmed = std.mem.trimEnd(u8, dir_path, "/");
    const candidates = [_][]const u8{
        "tekken.json",
        "tokenizer.json",
        "tokenizer-compat/tokenizer.json",
        "tiktoken.model",
        "tiktoken/tokenizer.model",
    };
    for (candidates) |rel| {
        const cand = try std.fmt.allocPrint(allocator, "{s}/{s}", .{ trimmed, rel });
        if (pathExists(io, cand)) return cand;
        allocator.free(cand);
    }
    return null;
}

fn hasHfCheckpointInDir(allocator: std.mem.Allocator, io: std.Io, dir_path: []const u8) !bool {
    const trimmed = std.mem.trimEnd(u8, dir_path, "/");
    const cfg_p = try std.fmt.allocPrint(allocator, "{s}/config.json", .{trimmed});
    defer allocator.free(cfg_p);
    const params_p = try std.fmt.allocPrint(allocator, "{s}/params.json", .{trimmed});
    defer allocator.free(params_p);
    if (!pathExists(io, cfg_p) and !pathExists(io, params_p)) return false;

    const raw_files = [_][]const u8{
        "model.safetensors",
        "consolidated.safetensors",
    };
    for (raw_files) |rel| {
        const p = try std.fmt.allocPrint(allocator, "{s}/{s}", .{ trimmed, rel });
        defer allocator.free(p);
        if (pathExists(io, p)) return true;
    }

    const index_files = [_][]const u8{
        "model.safetensors.index.json",
        "consolidated.safetensors.index.json",
    };
    for (index_files) |rel| {
        const p = try std.fmt.allocPrint(allocator, "{s}/{s}", .{ trimmed, rel });
        defer allocator.free(p);
        if (!pathExists(io, p)) continue;
        var sd = st_dir.SafetensorsDir.open(allocator, trimmed) catch continue;
        defer sd.deinit();
        if (sd.shard_names.items.len == 0) continue;
        var all_exist = true;
        for (sd.shard_names.items) |shard_rel| {
            const sp = try std.fmt.allocPrint(allocator, "{s}/{s}", .{ trimmed, shard_rel });
            defer allocator.free(sp);
            if (!pathExists(io, sp)) {
                all_exist = false;
                break;
            }
        }
        if (all_exist) return true;
    }
    return false;
}

fn cachedGgufPackMatchesSource(allocator: std.mem.Allocator, pack_path: []const u8, src_path: []const u8) bool {
    var ps = hix2pack.Hix2PackStream.open(allocator, pack_path, false, false) catch return false;
    defer ps.deinit();
    if ((ps.header.meta.flags & hix2pack.PACK_FLAG_GGML) == 0) return false;
    const got_id = ps.readEntryOptAlloc(allocator, "meta.source_id") catch return false;
    defer if (got_id) |b| allocator.free(b);
    const id_bytes = got_id orelse return false;
    const want_id = qwen4_pack_gguf.computeSourceIdForPath(allocator, src_path) catch return false;
    return std.mem.eql(u8, id_bytes, &want_id);
}

fn prepareDirPack(
    allocator: std.mem.Allocator,
    io: std.Io,
    dir_path: []const u8,
    opts: ResolveOptions,
    default_served_name: []const u8,
    out: anytype,
) !ResolvedModel {
    const is_gguf_file = std.mem.endsWith(u8, dir_path, ".gguf");
    const is_fitq_file = std.mem.endsWith(u8, dir_path, ".fitq");
    const is_fitq2_manifest = std.mem.eql(u8, dir_path, fitq2.manifest_filename) or
        std.mem.endsWith(u8, dir_path, "/" ++ fitq2.manifest_filename);
    const effective_dir: []const u8 = if (is_gguf_file or is_fitq_file)
        (std.fs.path.dirname(dir_path) orelse ".")
    else if (is_fitq2_manifest)
        fitq_loader_common.fitq2DirPath(dir_path)
    else
        dir_path;

    const is_fitq2_dir = if (is_fitq_file or is_gguf_file) false else try fitq2.isDir(io, effective_dir);
    if (is_fitq2_dir) {
        try fitq2.checkConfig(allocator, io, effective_dir, null);
        var hdr = try fitq2.readHeader(allocator, io, effective_dir, null);
        defer hdr.deinit();
        var cfg_f2 = (try model_config.loadFromDir(allocator, io, effective_dir)) orelse return error.BadQuantConfig;
        try cfg_f2.validateKernelSupport();
        cfg_f2.quant_format = .fitq;
        cfg_f2.quant_version = 2;
        var tok_f2: ?[]u8 = if (opts.tokenizer_override) |t| try allocator.dupe(u8, t) else null;
        errdefer if (tok_f2) |tp| allocator.free(tp);
        if (tok_f2 == null) {
            tok_f2 = try findTokenizerInDir(allocator, io, effective_dir);
        }
        const served_name = try allocator.dupe(u8, opts.served_model_name_override orelse default_served_name);
        errdefer allocator.free(served_name);
        const snap_dir_dup = try allocator.dupe(u8, effective_dir);
        errdefer allocator.free(snap_dir_dup);
        const ret_pack = try allocator.dupe(u8, effective_dir);
        return .{
            .allocator = allocator,
            .pack_path = ret_pack,
            .tokenizer_path = tok_f2,
            .served_model_name = served_name,
            .config = cfg_f2,
            .eos_token_id = cfg_f2.eos_token_id,
            .snapshot_dir = snap_dir_dup,
            .from_cache = true,
            .packed_now = false,
        };
    }

    const has_hf = if (is_gguf_file or is_fitq_file) false else try hasHfCheckpointInDir(allocator, io, effective_dir);
    const pack_path = if (opts.pack_file_override) |pf|
        try allocator.dupe(u8, pf)
    else if (is_gguf_file)
        try defaultGgufPackPath(allocator, dir_path)
    else
        try std.fmt.allocPrint(allocator, "{s}/model.hix2pack", .{std.mem.trimEnd(u8, effective_dir, "/")});
    errdefer allocator.free(pack_path);

    if (is_gguf_file) {
        var is_glimmer_gguf = false;
        var glimmer_mc: model_config.ModelConfig = undefined;
        if (gguf.GgufFile.open(allocator, dir_path)) |gf_val| {
            var gf = gf_val;
            defer gf.deinit();
            if (blk: {
                const is_glimmer_arch = if (gf.getString("general.architecture")) |arch|
                    std.mem.eql(u8, arch, "muse-glimmer") or std.mem.eql(u8, arch, "muse_glimmer")
                else
                    false;
                break :blk is_glimmer_arch or
                    (gf.findTensor("blk.0.attn_gate.weight") != null and
                        gf.findTensor("blk.0.ssm_a") == null and
                        gf.findTensor("blk.0.ssm_conv1d.weight") == null and
                        gf.findTensor("blk.0.attn_qkv.weight") == null);
            }) {
                is_glimmer_gguf = true;
                glimmer_mc = try glimmer_weights.parseConfigFromGguf(allocator, io, &gf, dir_path);
            }
        } else |_| {}
        if (is_glimmer_gguf) {
            var tok_gguf: ?[]u8 = if (opts.tokenizer_override) |t| try allocator.dupe(u8, t) else null;
            errdefer if (tok_gguf) |tp| allocator.free(tp);
            if (tok_gguf == null) {
                tok_gguf = try findTokenizerInDir(allocator, io, effective_dir);
            }
            const served_name = try allocator.dupe(u8, opts.served_model_name_override orelse default_served_name);
            errdefer allocator.free(served_name);
            const snap_dir_dup = try allocator.dupe(u8, effective_dir);
            errdefer allocator.free(snap_dir_dup);
            const ret_pack = try allocator.dupe(u8, dir_path);
            allocator.free(pack_path);
            return .{
                .allocator = allocator,
                .pack_path = ret_pack,
                .tokenizer_path = tok_gguf,
                .served_model_name = served_name,
                .config = glimmer_mc,
                .eos_token_id = glimmer_mc.eos_token_id,
                .snapshot_dir = snap_dir_dup,
                .from_cache = true,
                .packed_now = false,
            };
        }
    }

    const has_existing_pack = !is_fitq_file and !is_gguf_file and canOpenPack(allocator, pack_path);
    const is_gguf_source = is_gguf_file or (!has_hf and qwen4_pack_gguf.isGgufSourcePath(allocator, dir_path));
    const dir_fitq_path: ?[]u8 = if (is_fitq_file)
        try allocator.dupe(u8, dir_path)
    else if (!is_gguf_source and !has_hf and !has_existing_pack)
        try fitq.findUniqueFitqFile(allocator, io, effective_dir)
    else
        null;
    errdefer if (dir_fitq_path) |fp| allocator.free(fp);

    if (dir_fitq_path) |fitq_path| {
        var cfg_fitq: model_config.ModelConfig = if (try model_config.loadFromDir(allocator, io, effective_dir)) |mc_dir| blk_dir: {
            try mc_dir.validateKernelSupport();
            break :blk_dir mc_dir;
        } else blk_emb: {
            var ff = try fitq.FitqFile.open(allocator, io, fitq_path, .{
                .verify_signature = false,
                .verify_weights_sha256 = false,
                .verify_part_gaps = false,
                .verify_tensor_sha256 = false,
                .verify_pad_and_sign_bits = false,
            });
            defer ff.deinit();
            if (ff.model_config_json) |cfg_json| {
                var mc_emb = try model_config.parseConfigJson(allocator, cfg_json);
                const gen_path = try std.fmt.allocPrint(allocator, "{s}/generation_config.json", .{std.mem.trimEnd(u8, effective_dir, "/")});
                defer allocator.free(gen_path);
                if (std.Io.Dir.cwd().readFileAlloc(io, gen_path, allocator, .limited(4 * 1024 * 1024))) |gen_bytes| {
                    defer allocator.free(gen_bytes);
                    mc_emb.applyGenerationConfigJson(allocator, gen_bytes);
                } else |_| {}
                try mc_emb.validateKernelSupport();
                break :blk_emb mc_emb;
            }
            if (ff.getRecord("model.language_model.layers.0.self_attn.gate_proj.weight") != null or
                ff.getRecord("model.layers.0.self_attn.gate_proj.weight") != null)
            {
                break :blk_emb model_config.defaultsForArch(.muse_glimmer);
            }
            break :blk_emb try readConfigMetadataInDirOrPack(allocator, io, effective_dir, null);
        };
        cfg_fitq.quant_format = .fitq;
        cfg_fitq.quant_version = 1;
        if (cfg_fitq.arch == .deepseek41) return error.UnsupportedPackFormat;
        var tok_fitq: ?[]u8 = if (opts.tokenizer_override) |t| try allocator.dupe(u8, t) else null;
        errdefer if (tok_fitq) |tp| allocator.free(tp);
        if (tok_fitq == null) {
            tok_fitq = try findTokenizerInDir(allocator, io, effective_dir);
        }
        const served_name = try allocator.dupe(u8, opts.served_model_name_override orelse default_served_name);
        errdefer allocator.free(served_name);
        const snap_dir_dup = try allocator.dupe(u8, effective_dir);
        errdefer allocator.free(snap_dir_dup);
        allocator.free(pack_path);
        return .{
            .allocator = allocator,
            .pack_path = fitq_path,
            .tokenizer_path = tok_fitq,
            .served_model_name = served_name,
            .config = cfg_fitq,
            .eos_token_id = cfg_fitq.eos_token_id,
            .snapshot_dir = snap_dir_dup,
            .from_cache = true,
            .packed_now = false,
        };
    }

    const cache_hit = if (is_gguf_source)
        cachedGgufPackMatchesSource(allocator, pack_path, dir_path)
    else if (!has_hf)
        canOpenPack(allocator, pack_path)
    else
        canOpenHfPack(allocator, pack_path);

    var cfg_info = if (is_gguf_source and cache_hit)
        (loadConfigFromPackPath(allocator, pack_path) orelse try readConfigMetadataInDirOrPack(allocator, io, effective_dir, pack_path))
    else
        try readConfigMetadataInDirOrPack(allocator, io, effective_dir, if (cache_hit) pack_path else null);

    if (!is_gguf_source and (cfg_info.arch == .muse_glimmer or cfg_info.arch == .deepseek41 or cfg_info.arch == .modernbert or cfg_info.arch == .hy41)) {
        var tok_gl: ?[]u8 = if (opts.tokenizer_override) |t| try allocator.dupe(u8, t) else null;
        errdefer if (tok_gl) |tp| allocator.free(tp);
        if (tok_gl == null) {
            tok_gl = try findTokenizerInDir(allocator, io, effective_dir);
        }
        const served_name = try allocator.dupe(u8, opts.served_model_name_override orelse default_served_name);
        errdefer allocator.free(served_name);
        const snap_dir_dup = try allocator.dupe(u8, effective_dir);
        errdefer allocator.free(snap_dir_dup);
        const use_packed = (cfg_info.arch == .deepseek41 and !has_hf and cache_hit);
        const ret_pack = if (use_packed) pack_path else try allocator.dupe(u8, effective_dir);
        if (!use_packed) allocator.free(pack_path);
        return .{
            .allocator = allocator,
            .pack_path = ret_pack,
            .tokenizer_path = tok_gl,
            .served_model_name = served_name,
            .config = cfg_info,
            .eos_token_id = cfg_info.eos_token_id,
            .snapshot_dir = snap_dir_dup,
            .from_cache = true,
            .packed_now = false,
        };
    }

    var from_cache = false;
    var packed_now = false;
    if (cache_hit) {
        from_cache = true;
    } else {
        if (!has_hf and !is_gguf_source) {
            return error.MissingModelWeights;
        }
        try out.print("[pack] packing {s} checkpoint '{s}' -> '{s}'...\n", .{
            if (is_gguf_source) "GGUF" else "HF",
            dir_path,
            pack_path,
        });
        try out.flush();
        _ = try model_pack.packCheckpointAtomic(allocator, dir_path, pack_path, out);
        packed_now = true;
        if (loadConfigFromPackPath(allocator, pack_path)) |mc_pack| cfg_info = mc_pack;
    }

    var pruned_bytes: u64 = 0;
    var pruned_files: usize = 0;
    if (opts.prune_safetensors and !is_gguf_source and canOpenHfPack(allocator, pack_path)) {
        const st = try pruneSafetensorsInDir(allocator, io, effective_dir, pack_path);
        pruned_files = st.files_removed;
        pruned_bytes = st.bytes_freed;
        if (st.files_removed > 0) {
            try out.print("[prune] removed {d} safetensors file(s), freed {d} MiB\n", .{ st.files_removed, st.bytes_freed / (1024 * 1024) });
            try out.flush();
        }
    }

    var tok_path: ?[]u8 = null;
    if (opts.tokenizer_override) |to| {
        tok_path = try allocator.dupe(u8, to);
    } else if (is_gguf_source) {
        const pack_tok = try qwen4_pack_gguf.siblingTokenizerPath(allocator, pack_path);
        if (pathExists(io, pack_tok)) {
            tok_path = pack_tok;
        } else {
            allocator.free(pack_tok);
        }
    } else {
        tok_path = try findTokenizerInDir(allocator, io, effective_dir);
    }
    errdefer if (tok_path) |tp| allocator.free(tp);

    const served = try allocator.dupe(u8, opts.served_model_name_override orelse default_served_name);
    errdefer allocator.free(served);
    const snap_dup = try allocator.dupe(u8, effective_dir);

    return .{
        .allocator = allocator,
        .pack_path = pack_path,
        .tokenizer_path = tok_path,
        .served_model_name = served,
        .config = cfg_info,
        .eos_token_id = cfg_info.eos_token_id,
        .snapshot_dir = snap_dup,
        .from_cache = from_cache,
        .packed_now = packed_now,
        .pruned_bytes = pruned_bytes,
        .pruned_files = pruned_files,
    };
}

fn ensureDownloadedRepoFile(
    allocator: std.mem.Allocator,
    io: std.Io,
    meta: *const hf_hub.RepoMeta,
    snap_dir: []const u8,
    filename: []const u8,
    token: ?[]const u8,
    endpoint: []const u8,
    log_out: anytype,
) !bool {
    const info = meta.findFile(filename) orelse return false;
    const dst = try std.fmt.allocPrint(allocator, "{s}/{s}", .{ snap_dir, filename });
    defer allocator.free(dst);
    if (std.fs.path.dirname(dst)) |parent| {
        try hf_hub.ensureDirPath(io, parent);
    }
    try hf_hub.downloadRepoFile(allocator, io, meta.repo_id, meta.sha, info, dst, token, endpoint, log_out);
    return true;
}

fn downloadFitq2Snapshot(
    allocator: std.mem.Allocator,
    io: std.Io,
    meta: *const hf_hub.RepoMeta,
    snap_dir: []const u8,
    token: ?[]const u8,
    endpoint: []const u8,
    log_out: anytype,
) !void {
    if (!try ensureDownloadedRepoFile(allocator, io, meta, snap_dir, fitq2.manifest_filename, token, endpoint, log_out)) {
        return error.MissingModelWeights;
    }
    const man_path = try std.fmt.allocPrint(allocator, "{s}/{s}", .{ snap_dir, fitq2.manifest_filename });
    defer allocator.free(man_path);
    const man_bytes = try std.Io.Dir.cwd().readFileAlloc(io, man_path, allocator, .limited(256 * 1024 * 1024));
    defer allocator.free(man_bytes);
    const shards = try extractFitq2ShardFiles(allocator, man_bytes);
    defer {
        for (shards) |s| allocator.free(s);
        allocator.free(shards);
    }
    for (shards) |shard_name| {
        if (!try ensureDownloadedRepoFile(allocator, io, meta, snap_dir, shard_name, token, endpoint, log_out)) {
            return error.MissingRemoteShard;
        }
    }
    for ([_][]const u8{ "tokenizer_config.json", "tokenizer.json", "tekken.json", "tiktoken.model", "tiktoken/tokenizer.model" }) |tf| {
        if (meta.findFile(tf) != null) {
            _ = try ensureDownloadedRepoFile(allocator, io, meta, snap_dir, tf, token, endpoint, log_out);
        }
    }
}

/// Resolves `--model`, `--pack-file`, and/or `--model-dir` into a runnable `.hix2pack` + tokenizer + model name.
pub fn resolveAndPrepareModel(
    allocator: std.mem.Allocator,
    io: std.Io,
    environ: *const std.process.Environ.Map,
    opts: ResolveOptions,
    out: anytype,
) !ResolvedModel {
    if (opts.model_spec == null) {
        if (opts.pack_file_override) |pf| {
            const def_name = try defaultServedNameForPath(allocator, pf);
            defer allocator.free(def_name);
            var mc: model_config.ModelConfig = .{};
            if (opts.model_dir_override) |md| {
                mc = try readConfigMetadataInDirOrPack(allocator, io, md, pf);
            } else if (std.fs.path.dirname(pf)) |pdir| {
                mc = readConfigMetadataInDirOrPack(allocator, io, pdir, pf) catch .{};
            } else if (loadConfigFromPackPath(allocator, pf)) |pm| {
                mc = pm;
            }
            var tok_path: ?[]u8 = if (opts.tokenizer_override) |t| try allocator.dupe(u8, t) else null;
            if (tok_path == null) {
                if (opts.model_dir_override) |md| {
                    tok_path = try findTokenizerInDir(allocator, io, md);
                } else if (std.fs.path.dirname(pf)) |pdir| {
                    tok_path = try findTokenizerInDir(allocator, io, pdir);
                }
            }
            return .{
                .allocator = allocator,
                .pack_path = try allocator.dupe(u8, pf),
                .tokenizer_path = tok_path,
                .served_model_name = try allocator.dupe(u8, opts.served_model_name_override orelse def_name),
                .config = mc,
                .eos_token_id = mc.eos_token_id,
                .from_cache = true,
            };
        }
        if (opts.model_dir_override) |md| {
            const def_name = try defaultServedNameForPath(allocator, md);
            defer allocator.free(def_name);
            return try prepareDirPack(allocator, io, md, opts, def_name, out);
        }
        return error.NoModelSpecified;
    }

    if (std.mem.endsWith(u8, opts.model_spec.?, ".gguf") or
        std.mem.endsWith(u8, opts.model_spec.?, ".fitq") or
        std.mem.eql(u8, opts.model_spec.?, fitq2.manifest_filename) or
        std.mem.endsWith(u8, opts.model_spec.?, "/" ++ fitq2.manifest_filename))
    {
        const def_name = try defaultServedNameForPath(allocator, opts.model_spec.?);
        defer allocator.free(def_name);
        return try prepareDirPack(allocator, io, opts.model_spec.?, opts, def_name, out);
    }

    const parsed = try hf_hub.parseModelSpec(io, opts.model_spec.?);
    switch (parsed.kind) {
        .local_pack => {
            const def_name = try defaultServedNameForPath(allocator, parsed.target);
            defer allocator.free(def_name);
            var mc: model_config.ModelConfig = .{};
            var tok_path: ?[]u8 = if (opts.tokenizer_override) |t| try allocator.dupe(u8, t) else null;
            if (std.fs.path.dirname(parsed.target)) |pdir| {
                mc = readConfigMetadataInDirOrPack(allocator, io, pdir, parsed.target) catch .{};
                if (tok_path == null) {
                    tok_path = try findTokenizerInDir(allocator, io, pdir);
                }
            } else if (loadConfigFromPackPath(allocator, parsed.target)) |pm| {
                mc = pm;
            }
            return .{
                .allocator = allocator,
                .pack_path = try allocator.dupe(u8, parsed.target),
                .tokenizer_path = tok_path,
                .served_model_name = try allocator.dupe(u8, opts.served_model_name_override orelse def_name),
                .config = mc,
                .eos_token_id = mc.eos_token_id,
                .from_cache = true,
            };
        },
        .local_dir => {
            const def_name = try defaultServedNameForPath(allocator, parsed.target);
            defer allocator.free(def_name);
            return try prepareDirPack(allocator, io, parsed.target, opts, def_name, out);
        },
        .hf_repo => {
            const rev = parsed.inline_revision orelse opts.revision orelse hf_hub.DEFAULT_REVISION;
            const cache_dir = try hf_hub.resolveCacheDir(allocator, io, opts.cache_dir, environ);
            defer allocator.free(cache_dir);

            if (opts.offline) {
                const cached_sha = (try hf_hub.readCachedRevisionSha(allocator, io, cache_dir, parsed.target, rev)) orelse
                    return error.OfflineCacheMiss;
                defer allocator.free(cached_sha);
                const snap_dir = try hf_hub.snapshotDirPath(allocator, cache_dir, parsed.target, cached_sha);
                defer allocator.free(snap_dir);
                return try prepareDirPack(allocator, io, snap_dir, opts, parsed.target, out);
            }

            const endpoint = hf_hub.resolveHfEndpoint(environ);
            const token = try hf_hub.resolveHfToken(allocator, io, opts.hf_token, environ);
            defer if (token) |t| allocator.free(t);

            try out.print("[hf] resolving {s}@{s} from {s}...\n", .{ parsed.target, rev, endpoint });
            try out.flush();

            var meta = try hf_hub.fetchRepoMeta(allocator, io, parsed.target, rev, token, endpoint);
            defer meta.deinit();

            const snap_dir = try hf_hub.snapshotDirPath(allocator, cache_dir, parsed.target, meta.sha);
            defer allocator.free(snap_dir);
            try hf_hub.ensureDirPath(io, snap_dir);

            const meta_files = [_][]const u8{ "config.json", "params.json", "generation_config.json", "packed_quant_config.json" };
            for (meta_files) |mf| {
                if (meta.findFile(mf) != null) {
                    _ = try ensureDownloadedRepoFile(allocator, io, &meta, snap_dir, mf, token, endpoint, out);
                }
            }
            if (opts.tokenizer_override == null) {
                for ([_][]const u8{ "tokenizer.json", "tekken.json", "tiktoken.model", "tiktoken/tokenizer.model", "tokenizer_config.json" }) |tf| {
                    if (meta.findFile(tf) != null) {
                        _ = try ensureDownloadedRepoFile(allocator, io, &meta, snap_dir, tf, token, endpoint, out);
                    }
                }
            }

            const pack_path = if (opts.pack_file_override) |pf|
                try allocator.dupe(u8, pf)
            else
                try std.fmt.allocPrint(allocator, "{s}/model.hix2pack", .{snap_dir});
            defer allocator.free(pack_path);

            const hf_dir_cfg = try model_config.loadFromDir(allocator, io, snap_dir);
            const is_ds41_hf = if (hf_dir_cfg) |hc| hc.arch == .deepseek41 else false;
            if (is_ds41_hf and opts.pack_file_override != null) return error.UnsupportedPackFormat;
            if (is_ds41_hf or !canOpenPack(allocator, pack_path)) {
                if (if (!is_ds41_hf) meta.findPrebuiltHix2Pack() else null) |prebuilt| {
                    try out.print("[hf] downloading prebuilt pack '{s}'...\n", .{prebuilt.rfilename});
                    try out.flush();
                    try hf_hub.downloadRepoFile(allocator, io, meta.repo_id, meta.sha, prebuilt, pack_path, token, endpoint, out);
                } else {
                    const cfg_info_pre = try readConfigMetadataInDirOrPack(allocator, io, snap_dir, null);
                    _ = cfg_info_pre;

                    const idx_name_opt: ?[]const u8 = for ([_][]const u8{ "model.safetensors.index.json", "consolidated.safetensors.index.json" }) |cand| {
                        if (meta.findFile(cand) != null) break cand;
                    } else null;
                    const single_name_opt: ?[]const u8 = if (idx_name_opt == null)
                        for ([_][]const u8{ "model.safetensors", "consolidated.safetensors" }) |cand| {
                            if (meta.findFile(cand) != null) break cand;
                        } else null
                    else
                        null;

                    if (!is_ds41_hf and meta.findFile(fitq2.manifest_filename) != null) {
                        try out.print("[hf] downloading FITQ 2.0 manifest & shards...\n", .{});
                        try out.flush();
                        try downloadFitq2Snapshot(allocator, io, &meta, snap_dir, token, endpoint, out);
                    } else if (idx_name_opt) |idx_name| {
                        _ = try ensureDownloadedRepoFile(allocator, io, &meta, snap_dir, idx_name, token, endpoint, out);
                        const idx_path = try std.fmt.allocPrint(allocator, "{s}/{s}", .{ snap_dir, idx_name });
                        defer allocator.free(idx_path);
                        const idx_bytes = try std.Io.Dir.cwd().readFileAlloc(io, idx_path, allocator, .limited(32 * 1024 * 1024));
                        defer allocator.free(idx_bytes);
                        const shards = try extractWeightMapFiles(allocator, idx_bytes);
                        defer {
                            for (shards) |s| allocator.free(s);
                            allocator.free(shards);
                        }
                        for (shards) |shard_name| {
                            if (!try ensureDownloadedRepoFile(allocator, io, &meta, snap_dir, shard_name, token, endpoint, out)) {
                                return error.MissingRemoteShard;
                            }
                        }
                    } else if (single_name_opt) |single_name| {
                        _ = try ensureDownloadedRepoFile(allocator, io, &meta, snap_dir, single_name, token, endpoint, out);
                    } else if (!is_ds41_hf) {
                        if (try meta.findUniqueFitq()) |fitq_info| {
                            try out.print("[hf] downloading FITQ checkpoint '{s}'...\n", .{fitq_info.rfilename});
                            try out.flush();
                            _ = try ensureDownloadedRepoFile(allocator, io, &meta, snap_dir, fitq_info.rfilename, token, endpoint, out);
                            for ([_][]const u8{ "tokenizer_config.json", "tokenizer.json", "tekken.json", "tiktoken.model", "tiktoken/tokenizer.model" }) |tf| {
                                if (meta.findFile(tf) != null) {
                                    _ = try ensureDownloadedRepoFile(allocator, io, &meta, snap_dir, tf, token, endpoint, out);
                                }
                            }
                        } else {
                            return error.MissingModelWeights;
                        }
                    } else {
                        return error.MissingModelWeights;
                    }

                    if (meta.findFile("mtp.safetensors") != null) {
                        _ = try ensureDownloadedRepoFile(allocator, io, &meta, snap_dir, "mtp.safetensors", token, endpoint, out);
                    }
                    if (meta.findFile("model-vision.safetensors") != null) {
                        _ = try ensureDownloadedRepoFile(allocator, io, &meta, snap_dir, "model-vision.safetensors", token, endpoint, out);
                    }
                }
            }

            try hf_hub.writeCachedRevisionSha(allocator, io, cache_dir, parsed.target, rev, meta.sha);
            return try prepareDirPack(allocator, io, snap_dir, opts, parsed.target, out);
        },
    }
}

/// Resolves a companion model spec (e.g., `--dflash2-model <org/repo|dir|file>`)
/// to a local directory or weight file path, downloading HF snapshots when needed.
pub fn resolveCompanionSpec(
    allocator: std.mem.Allocator,
    io: std.Io,
    environ: *const std.process.Environ.Map,
    raw_spec: []const u8,
    opts: ResolveOptions,
    out: anytype,
) ![]u8 {
    const trimmed = std.mem.trim(u8, raw_spec, " \t\r\n");
    if (trimmed.len == 0) return error.InvalidModelSpec;
    if (std.mem.endsWith(u8, trimmed, ".gguf") or
        std.mem.endsWith(u8, trimmed, ".fitq") or
        std.mem.endsWith(u8, trimmed, ".safetensors"))
    {
        return allocator.dupe(u8, trimmed);
    }
    const parsed = try hf_hub.parseModelSpec(io, trimmed);
    if (parsed.kind != .hf_repo) {
        return allocator.dupe(u8, parsed.target);
    }

    const rev = parsed.inline_revision orelse opts.revision orelse hf_hub.DEFAULT_REVISION;
    const cache_dir = try hf_hub.resolveCacheDir(allocator, io, opts.cache_dir, environ);
    defer allocator.free(cache_dir);

    if (opts.offline) {
        const cached_sha = (try hf_hub.readCachedRevisionSha(allocator, io, cache_dir, parsed.target, rev)) orelse
            return error.OfflineCacheMiss;
        defer allocator.free(cached_sha);
        return hf_hub.snapshotDirPath(allocator, cache_dir, parsed.target, cached_sha);
    }

    const endpoint = hf_hub.resolveHfEndpoint(environ);
    const token = try hf_hub.resolveHfToken(allocator, io, opts.hf_token, environ);
    defer if (token) |t| allocator.free(t);

    try out.print("[hf] resolving companion {s}@{s} from {s}...\n", .{ parsed.target, rev, endpoint });
    try out.flush();

    var meta = try hf_hub.fetchRepoMeta(allocator, io, parsed.target, rev, token, endpoint);
    defer meta.deinit();

    const snap_dir = try hf_hub.snapshotDirPath(allocator, cache_dir, parsed.target, meta.sha);
    errdefer allocator.free(snap_dir);
    try hf_hub.ensureDirPath(io, snap_dir);

    for ([_][]const u8{ "config.json", "generation_config.json", "packed_quant_config.json" }) |mf| {
        if (meta.findFile(mf) != null) {
            _ = try ensureDownloadedRepoFile(allocator, io, &meta, snap_dir, mf, token, endpoint, out);
        }
    }
    if (meta.findFile(fitq2.manifest_filename) != null) {
        try downloadFitq2Snapshot(allocator, io, &meta, snap_dir, token, endpoint, out);
    } else if (meta.findFile("model.safetensors") != null) {
        _ = try ensureDownloadedRepoFile(allocator, io, &meta, snap_dir, "model.safetensors", token, endpoint, out);
    } else if (try meta.findUniqueFitq()) |fitq_info| {
        _ = try ensureDownloadedRepoFile(allocator, io, &meta, snap_dir, fitq_info.rfilename, token, endpoint, out);
    } else if (meta.findPreferredGguf()) |gguf_info| {
        _ = try ensureDownloadedRepoFile(allocator, io, &meta, snap_dir, gguf_info.rfilename, token, endpoint, out);
    } else if (meta.findFile("model.safetensors.index.json") != null) {
        return error.UnsupportedIndexedCompanion;
    } else {
        return error.MissingModelWeights;
    }

    try hf_hub.writeCachedRevisionSha(allocator, io, cache_dir, parsed.target, rev, meta.sha);
    return snap_dir;
}

/// Validates HF Hub HTTPS resolution + `config.json` validation without downloading multi-GB shards.
pub fn runHfSelfTest(
    allocator: std.mem.Allocator,
    io: std.Io,
    environ: *const std.process.Environ.Map,
    raw_spec: []const u8,
    revision_override: ?[]const u8,
    token_override: ?[]const u8,
    cache_dir_override: ?[]const u8,
    offline: bool,
    out: anytype,
) !void {
    const parsed = try hf_hub.parseModelSpec(io, raw_spec);
    if (parsed.kind != .hf_repo) return error.ExpectedHfRepo;
    const rev = parsed.inline_revision orelse revision_override orelse hf_hub.DEFAULT_REVISION;
    const cache_dir = try hf_hub.resolveCacheDir(allocator, io, cache_dir_override, environ);
    defer allocator.free(cache_dir);

    if (offline) {
        const cached_sha = (try hf_hub.readCachedRevisionSha(allocator, io, cache_dir, parsed.target, rev)) orelse
            return error.OfflineCacheMiss;
        defer allocator.free(cached_sha);
        const snap_dir = try hf_hub.snapshotDirPath(allocator, cache_dir, parsed.target, cached_sha);
        defer allocator.free(snap_dir);
        const cfg_info = (try model_config.loadFromDir(allocator, io, snap_dir)) orelse return error.OfflineCacheMiss;
        try cfg_info.validateKernelSupport();
        try out.print(
            "[PASS] hf_hub_resolve (offline): repo={s} sha={s} hidden={d} layers={d} experts={d} eos={any} cache={s}\n",
            .{
                parsed.target,
                cached_sha,
                cfg_info.hidden_size,
                cfg_info.num_hidden_layers,
                cfg_info.n_routed_experts,
                cfg_info.eos_token_id,
                cache_dir,
            },
        );
        try out.flush();
        return;
    }

    const endpoint = hf_hub.resolveHfEndpoint(environ);
    const token = try hf_hub.resolveHfToken(allocator, io, token_override, environ);
    defer if (token) |t| allocator.free(t);

    var meta = try hf_hub.fetchRepoMeta(allocator, io, parsed.target, rev, token, endpoint);
    defer meta.deinit();

    var total_bytes: u64 = 0;
    for (meta.files) |f| total_bytes += f.size;

    const snap_dir = try hf_hub.snapshotDirPath(allocator, cache_dir, parsed.target, meta.sha);
    defer allocator.free(snap_dir);
    try hf_hub.ensureDirPath(io, snap_dir);

    var cfg_info: model_config.ModelConfig = .{};
    if (meta.findFile("config.json") != null) {
        _ = try ensureDownloadedRepoFile(allocator, io, &meta, snap_dir, "config.json", token, endpoint, out);
        cfg_info = try readConfigMetadataInDirOrPack(allocator, io, snap_dir, null);
    }

    try out.print(
        "[PASS] hf_hub_resolve: repo={s} sha={s} files={d} total_mib={d} hidden={d} layers={d} experts={d} eos={any} cache={s}\n",
        .{
            parsed.target,
            meta.sha,
            meta.files.len,
            total_bytes / (1024 * 1024),
            cfg_info.hidden_size,
            cfg_info.num_hidden_layers,
            cfg_info.n_routed_experts,
            cfg_info.eos_token_id,
            cache_dir,
        },
    );
    try out.flush();
}

test "model_resolver validates Inkling-2-Mini config via model_config" {
    const good =
        \\{
        \\  "architectures": ["Inkling2LoopForConditionalGeneration"],
        \\  "model_type": "inkling2_loop",
        \\  "eos_token_id": 200006,
        \\  "quantization_config": {"quant_method": "hi2", "version": "4.1"},
        \\  "text_config": {"hidden_size": 2304, "num_hidden_layers": 24, "n_routed_experts": 128, "unpadded_vocab_size": 200058}
        \\}
    ;
    const info = try model_config.parseConfigJson(std.testing.allocator, good);
    try info.validateKernelSupport();
    try std.testing.expectEqual(@as(?u32, 200006), info.eos_token_id);
    try std.testing.expectEqual(@as(u32, 2304), info.hidden_size);
    try std.testing.expectEqual(@as(u32, 24), info.num_hidden_layers);
    try std.testing.expectEqual(@as(u32, 128), info.n_routed_experts);
    try std.testing.expectEqual(@as(u32, 200058), info.vocab_size);
}

test "DeepSeek config resolves directory directly without pre-packing" {
    const allocator = std.testing.allocator;
    const io = std.testing.io;
    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();
    const path = try std.fmt.allocPrint(allocator, ".zig-cache/tmp/{s}", .{tmp.sub_path});
    defer allocator.free(path);
    try tmp.dir.writeFile(io, .{ .sub_path = "config.json", .data =
        \\{"architectures":["DeepseekV41ForCausalLM"],"hidden_size":128,"num_hidden_layers":1,
        \\ "num_attention_heads":4,"qk_rope_head_dim":32}
    });
    var out: [512]u8 = undefined;
    var writer = std.Io.Writer.fixed(&out);
    var resolved = try prepareDirPack(allocator, io, path, .{}, "deepseek", &writer);
    defer resolved.deinit();
    try std.testing.expectEqual(model_config.ModelArch.deepseek41, resolved.config.arch);
    try std.testing.expectEqualStrings(path, resolved.pack_path);
}

test "DeepSeek FITQ2 resolves the published model directory without pre-packing" {
    const path = util_mod.env.getSlice("HIX2_DS41_FITQ2_DIR") orelse return error.SkipZigTest;
    var out: [512]u8 = undefined;
    var writer = std.Io.Writer.fixed(&out);
    var resolved = try prepareDirPack(std.testing.allocator, std.testing.io, path, .{}, "deepseek-fitq2", &writer);
    defer resolved.deinit();
    try std.testing.expectEqual(model_config.ModelArch.deepseek41, resolved.config.arch);
    try std.testing.expectEqual(model_config.QuantFormat.fitq, resolved.config.quant_format);
    try std.testing.expectEqual(@as(u32, 2), resolved.config.quant_version);
    try std.testing.expectEqualStrings(path, resolved.pack_path);
    try std.testing.expect(resolved.tokenizer_path != null);
    try std.testing.expect(!resolved.packed_now);
}

test "extractWeightMapFiles deduplicates safetensors shard filenames" {
    const idx =
        \\{
        \\  "weight_map": {
        \\    "a": "model-00001-of-00002.safetensors",
        \\    "b": "model-00001-of-00002.safetensors",
        \\    "c": "model-00002-of-00002.safetensors"
        \\  }
        \\}
    ;
    const shards = try extractWeightMapFiles(std.testing.allocator, idx);
    defer {
        for (shards) |s| std.testing.allocator.free(s);
        std.testing.allocator.free(shards);
    }
    try std.testing.expectEqual(@as(usize, 2), shards.len);
}

test "pruneSafetensorsInDir deletes only safetensors and keeps pack, json, npy" {
    const allocator = std.testing.allocator;
    const io = std.testing.io;
    const dir_path = "/tmp/hix2_test_prune_dir";
    util_mod.common.unlinkZ("/tmp/hix2_test_prune_dir/model.hix2pack");
    util_mod.common.unlinkZ("/tmp/hix2_test_prune_dir/model-00001-of-00001.safetensors");
    util_mod.common.unlinkZ("/tmp/hix2_test_prune_dir/mtp.safetensors");
    util_mod.common.unlinkZ("/tmp/hix2_test_prune_dir/config.json");
    util_mod.common.unlinkZ("/tmp/hix2_test_prune_dir/tokenizer.json");
    util_mod.common.unlinkZ("/tmp/hix2_test_prune_dir/draft.npy");
    try hf_hub.ensureDirPath(io, dir_path);

    const pack_path = "/tmp/hix2_test_prune_dir/model.hix2pack";
    const dummy = [_]u8{ 1, 2, 3, 4 };
    const meta = hix2pack.ModelMeta{ .vocab_size = 4 };
    const items = [_]hix2pack.PackWriteItem{
        .{ .name = "t", .dtype = .u8, .shape = &.{4}, .data = &dummy },
    };
    _ = try hix2pack.writePackFile(allocator, pack_path, meta, &items);

    const files = [_]struct { p: []const u8, content: []const u8 }{
        .{ .p = "/tmp/hix2_test_prune_dir/model-00001-of-00001.safetensors", .content = "12345678" },
        .{ .p = "/tmp/hix2_test_prune_dir/mtp.safetensors", .content = "abcd" },
        .{ .p = "/tmp/hix2_test_prune_dir/config.json", .content = "{}" },
        .{ .p = "/tmp/hix2_test_prune_dir/tokenizer.json", .content = "{}" },
        .{ .p = "/tmp/hix2_test_prune_dir/draft.npy", .content = "npy" },
    };
    for (files) |f| {
        const pz = try allocator.allocSentinel(u8, f.p.len, 0);
        defer allocator.free(pz);
        @memcpy(pz, f.p);
        const fd = try util_mod.common.openFd(pz.ptr, .write_trunc, 0o644);
        defer util_mod.common.closeFd(fd);
        try util_mod.common.writeAllFd(fd, f.content);
    }

    const st = try pruneSafetensorsInDir(allocator, io, dir_path, pack_path);
    try std.testing.expectEqual(@as(usize, 2), st.files_removed);
    try std.testing.expectEqual(@as(u64, 12), st.bytes_freed);
    try std.testing.expect(pathExists(io, pack_path));
    try std.testing.expect(pathExists(io, "/tmp/hix2_test_prune_dir/config.json"));
    try std.testing.expect(pathExists(io, "/tmp/hix2_test_prune_dir/tokenizer.json"));
    try std.testing.expect(pathExists(io, "/tmp/hix2_test_prune_dir/draft.npy"));
    try std.testing.expect(!pathExists(io, "/tmp/hix2_test_prune_dir/model-00001-of-00001.safetensors"));
    try std.testing.expect(!pathExists(io, "/tmp/hix2_test_prune_dir/mtp.safetensors"));

    util_mod.common.unlinkZ(pack_path);
    util_mod.common.unlinkZ("/tmp/hix2_test_prune_dir/model.hix2pack.lock");
    util_mod.common.unlinkZ("/tmp/hix2_test_prune_dir/config.json");
    util_mod.common.unlinkZ("/tmp/hix2_test_prune_dir/tokenizer.json");
    util_mod.common.unlinkZ("/tmp/hix2_test_prune_dir/draft.npy");
}

test "pruneSafetensorsInDir restricts DeepSeek-V4.1 pruning to verified meta.source_shards and matching identity" {
    const allocator = std.testing.allocator;
    const io = std.testing.io;
    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();
    const dir_path = try std.fmt.allocPrint(allocator, ".zig-cache/tmp/{s}", .{tmp.sub_path});
    defer allocator.free(dir_path);
    const pack_path = try std.fmt.allocPrint(allocator, "{s}/model.hix2pack", .{dir_path});
    defer allocator.free(pack_path);

    try tmp.dir.writeFile(io, .{ .sub_path = "model-00001-of-00001.safetensors", .data = "12345678" });
    try tmp.dir.writeFile(io, .{ .sub_path = "replaced.safetensors", .data = "newbytes" });
    try tmp.dir.writeFile(io, .{ .sub_path = "rewritten.safetensors", .data = "same_sz!" });
    try tmp.dir.writeFile(io, .{ .sub_path = "extra.safetensors", .data = "extra" });
    try tmp.dir.writeFile(io, .{ .sub_path = "mtp.safetensors", .data = "mtp" });

    const dummy = [_]u8{ 1, 2, 3, 4 };
    const meta = hix2pack.ModelMeta{ .vocab_size = 4, .flags = hix2pack.PACK_FLAG_ARCH_DEEPSEEK41 };
    const missing_list_items = [_]hix2pack.PackWriteItem{
        .{ .name = "t", .dtype = .u8, .shape = &.{4}, .data = &dummy },
    };
    _ = try hix2pack.writePackFile(allocator, pack_path, meta, &missing_list_items);
    try std.testing.expectError(error.CannotPruneWithoutValidPack, pruneSafetensorsInDir(allocator, io, dir_path, pack_path));

    const shard_path_z = try std.fmt.allocPrintSentinel(allocator, "{s}/model-00001-of-00001.safetensors", .{dir_path}, 0);
    defer allocator.free(shard_path_z);
    const shard_id = try st_loader.FileIdentity.statPathNoFollow(shard_path_z.ptr);
    const replaced_path_z = try std.fmt.allocPrintSentinel(allocator, "{s}/replaced.safetensors", .{dir_path}, 0);
    defer allocator.free(replaced_path_z);
    var bad_id = try st_loader.FileIdentity.statPathNoFollow(replaced_path_z.ptr);
    bad_id.inode +%= 1;
    bad_id.size +%= 1;
    const rewritten_path_z = try std.fmt.allocPrintSentinel(allocator, "{s}/rewritten.safetensors", .{dir_path}, 0);
    defer allocator.free(rewritten_path_z);
    const rewritten_id = try st_loader.FileIdentity.statPathNoFollow(rewritten_path_z.ptr);
    var shard_sha: [32]u8 = undefined;
    std.crypto.hash.sha2.Sha256.hash("12345678", &shard_sha, .{});
    const shard_hex = std.fmt.bytesToHex(shard_sha, .lower);
    var wrong_sha: [32]u8 = undefined;
    std.crypto.hash.sha2.Sha256.hash("oldbytes", &wrong_sha, .{});
    const wrong_hex = std.fmt.bytesToHex(wrong_sha, .lower);
    var id_buf: [192]u8 = undefined;
    var bad_buf: [192]u8 = undefined;
    var rewritten_buf: [192]u8 = undefined;
    const source_shards = try std.fmt.allocPrint(allocator, "model-00001-of-00001.safetensors\t{s}\t{s}\nreplaced.safetensors\t{s}\t{s}\nrewritten.safetensors\t{s}\t{s}\n", .{
        try shard_id.formatSlice(&id_buf),
        &shard_hex,
        try bad_id.formatSlice(&bad_buf),
        &wrong_hex,
        try rewritten_id.formatSlice(&rewritten_buf),
        &wrong_hex,
    });
    defer allocator.free(source_shards);

    const items = [_]hix2pack.PackWriteItem{
        .{ .name = "t", .dtype = .u8, .shape = &.{4}, .data = &dummy },
        .{ .name = "meta.source_shards", .dtype = .u8, .shape = &.{source_shards.len}, .data = source_shards },
    };
    const hdr = try hix2pack.writePackFile(allocator, pack_path, meta, &items);

    // Corrupted payload must fail SHA-256 verification before pruning anything.
    const pack_z = try allocator.allocSentinel(u8, pack_path.len, 0);
    defer allocator.free(pack_z);
    @memcpy(pack_z, pack_path);
    {
        const fd = try util_mod.common.openFd(pack_z.ptr, .rdwr_creat, 0o600);
        defer util_mod.common.closeFd(fd);
        var b: [1]u8 = undefined;
        try util_mod.common.preadExactFd(fd, &b, hdr.payload_offset);
        b[0] ^= 0xff;
        try util_mod.common.pwriteExactFd(fd, &b, hdr.payload_offset);
    }
    try std.testing.expectError(error.CannotPruneWithoutValidPack, pruneSafetensorsInDir(allocator, io, dir_path, pack_path));
    try tmp.dir.access(io, "model-00001-of-00001.safetensors", .{});

    _ = try hix2pack.writePackFile(allocator, pack_path, meta, &items);
    const prune_stats = try pruneSafetensorsInDir(allocator, io, dir_path, pack_path);
    try std.testing.expectEqual(@as(usize, 1), prune_stats.files_removed);
    try std.testing.expectEqual(@as(u64, 8), prune_stats.bytes_freed);
    try std.testing.expectError(error.FileNotFound, tmp.dir.access(io, "model-00001-of-00001.safetensors", .{}));
    try tmp.dir.access(io, "replaced.safetensors", .{});
    try tmp.dir.access(io, "rewritten.safetensors", .{});
    try tmp.dir.access(io, "extra.safetensors", .{});
    try tmp.dir.access(io, "mtp.safetensors", .{});
}

test "runHfSelfTest offline uses local cache without network and fails on cache miss" {
    const allocator = std.testing.allocator;
    const io = std.testing.io;
    const util = @import("util");

    const tmp_cache = try util.common.createPrivateTmpDir(allocator, "/tmp/hix2_hf_offline_ut");
    defer {
        if (allocator.allocSentinel(u8, tmp_cache.len, 0)) |dz| {
            @memcpy(dz, tmp_cache);
            util.common.rmdirZ(dz.ptr);
            allocator.free(dz);
        } else |_| {}
        allocator.free(tmp_cache);
    }

    var env_map = std.process.Environ.Map.init(allocator);
    defer env_map.deinit();
    var out_buf: [1024]u8 = undefined;
    var ow = std.Io.Writer.fixed(&out_buf);

    try std.testing.expectError(
        error.OfflineCacheMiss,
        runHfSelfTest(allocator, io, &env_map, "BlivionIaG/TestOfflineRepo", null, null, tmp_cache, true, &ow),
    );

    const sha = "0123456789abcdef0123456789abcdef01234567";
    try hf_hub.writeCachedRevisionSha(allocator, io, tmp_cache, "BlivionIaG/TestOfflineRepo", "main", sha);
    const snap_dir = try hf_hub.snapshotDirPath(allocator, tmp_cache, "BlivionIaG/TestOfflineRepo", sha);
    defer allocator.free(snap_dir);
    try hf_hub.ensureDirPath(io, snap_dir);

    // Ref cached but snapshot directory has no config.json -> must fail with OfflineCacheMiss
    try std.testing.expectError(
        error.OfflineCacheMiss,
        runHfSelfTest(allocator, io, &env_map, "BlivionIaG/TestOfflineRepo", null, null, tmp_cache, true, &ow),
    );

    const cfg_path = try std.fmt.allocPrintSentinel(allocator, "{s}/config.json", .{snap_dir}, 0);
    defer allocator.free(cfg_path);
    const cfg_body =
        \\{"architectures":["Inkling2LoopForConditionalGeneration"],"model_type":"inkling2_loop","hidden_size":2304,"num_hidden_layers":24,"n_routed_experts":128,"unpadded_vocab_size":200058}
    ;
    const fd = try util.common.openFd(cfg_path.ptr, .write_trunc, 0o600);
    try util.common.writeAllFd(fd, cfg_body);
    util.common.closeFd(fd);
    defer {
        util.common.unlinkZ(cfg_path.ptr);
        if (std.fmt.allocPrintSentinel(allocator, "{s}/hub/models--BlivionIaG--TestOfflineRepo/refs/main", .{tmp_cache}, 0)) |rp| {
            util.common.unlinkZ(rp.ptr);
            allocator.free(rp);
        } else |_| {}
        const snap_z = allocator.allocSentinel(u8, snap_dir.len, 0) catch null;
        if (snap_z) |sz| {
            @memcpy(sz, snap_dir);
            util.common.rmdirZ(sz.ptr);
            allocator.free(sz);
        }
        inline for (.{ "hub/models--BlivionIaG--TestOfflineRepo/snapshots", "hub/models--BlivionIaG--TestOfflineRepo/refs", "hub/models--BlivionIaG--TestOfflineRepo", "hub" }) |rel| {
            if (std.fmt.allocPrintSentinel(allocator, "{s}/{s}", .{ tmp_cache, rel }, 0)) |dp| {
                util.common.rmdirZ(dp.ptr);
                allocator.free(dp);
            } else |_| {}
        }
    }

    try runHfSelfTest(allocator, io, &env_map, "BlivionIaG/TestOfflineRepo", null, null, tmp_cache, true, &ow);
}

test "defaultGgufPackPath separates distinct GGUF models and groups split shards" {
    const alloc = std.testing.allocator;
    const p1 = try defaultGgufPackPath(alloc, "/models/Qwen4-IQ4_NL.gguf");
    defer alloc.free(p1);
    const p2 = try defaultGgufPackPath(alloc, "/models/Qwen4-Q5_K_M.gguf");
    defer alloc.free(p2);
    const p3 = try defaultGgufPackPath(alloc, "/models/model.gguf");
    defer alloc.free(p3);
    try std.testing.expectEqualStrings("/models/Qwen4-IQ4_NL.gguf.hix2pack", p1);
    try std.testing.expectEqualStrings("/models/Qwen4-Q5_K_M.gguf.hix2pack", p2);
    try std.testing.expectEqualStrings("/models/model.gguf.hix2pack", p3);
    try std.testing.expect(!std.mem.eql(u8, p1, p2));

    const s1 = try defaultGgufPackPath(alloc, "/models/Qwen4-UD-00001-of-00002.gguf");
    defer alloc.free(s1);
    const s2 = try defaultGgufPackPath(alloc, "/models/Qwen4-UD-00002-of-00002.gguf");
    defer alloc.free(s2);
    try std.testing.expectEqualStrings("/models/Qwen4-UD.gguf.hix2pack", s1);
    try std.testing.expectEqualStrings(s1, s2);
}

test "resolveOrAcquireModel supports standalone DeepSeek-V4.1 .hix2pack and pruned pack dir" {
    const allocator = std.testing.allocator;
    const io = std.testing.io;
    const util = @import("util");

    const tmp_dir = try util.common.createPrivateTmpDir(allocator, "/tmp/hix2_ds41_res_ut");
    defer {
        const dz = allocator.allocSentinel(u8, tmp_dir.len, 0) catch null;
        if (dz) |d| {
            @memcpy(d, tmp_dir);
            util.common.rmdirZ(d.ptr);
            allocator.free(d);
        }
        allocator.free(tmp_dir);
    }

    const cfg_path = try std.fmt.allocPrintSentinel(allocator, "{s}/config.json", .{tmp_dir}, 0);
    defer {
        util.common.unlinkZ(cfg_path.ptr);
        allocator.free(cfg_path);
    }
    const cfg_json =
        \\{"architectures":["DeepseekV41ForCausalLM"],"model_type":"deepseek41","hidden_size":128,"num_hidden_layers":1,"num_attention_heads":4,"o_groups":4,"qk_nope_head_dim":32,"qk_rope_head_dim":32,"v_head_dim":64,"vocab_size":64,"quantization_config":{"quant_method":"mxfp4"}}
    ;
    const cfd = try util.common.openFd(cfg_path.ptr, .write_trunc, 0o600);
    try util.common.writeAllFd(cfd, cfg_json);
    util.common.closeFd(cfd);

    const pack_path = try std.fmt.allocPrintSentinel(allocator, "{s}/model.hix2pack", .{tmp_dir}, 0);
    defer {
        util.common.unlinkZ(pack_path.ptr);
        allocator.free(pack_path);
    }
    var meta: hix2pack.ModelMeta = .{};
    meta.hidden_size = 64;
    meta.num_layers = 1;
    meta.vocab_size = 64;
    const dummy: [64]u8 = @splat(1);
    const shape = [_]usize{ 1, 64 };
    _ = try hix2pack.writePackFile(allocator, pack_path, meta, &.{.{
        .name = "norm.weight",
        .dtype = .u8,
        .shape = &shape,
        .data = &dummy,
    }});

    var env_map = std.process.Environ.Map.init(allocator);
    defer env_map.deinit();
    var out_buf: [1024]u8 = undefined;
    var ow = std.Io.Writer.fixed(&out_buf);

    // 1. Standalone .hix2pack spec
    var res_file = try resolveAndPrepareModel(allocator, io, &env_map, .{
        .model_spec = pack_path,
    }, &ow);
    defer res_file.deinit();
    try std.testing.expectEqualStrings(pack_path, res_file.pack_path);
    try std.testing.expectEqual(model_config.ModelArch.deepseek41, res_file.config.arch);

    // 2. Directory containing config.json + model.hix2pack + leftover pruned index JSON
    const idx_path = try std.fmt.allocPrintSentinel(allocator, "{s}/model.safetensors.index.json", .{tmp_dir}, 0);
    defer {
        util.common.unlinkZ(idx_path.ptr);
        allocator.free(idx_path);
    }
    const ifd = try util.common.openFd(idx_path.ptr, .write_trunc, 0o600);
    try util.common.writeAllFd(ifd, "{\"weight_map\":{\"norm.weight\":\"model-00001-of-00001.safetensors\"}}");
    util.common.closeFd(ifd);

    var res_dir = try resolveAndPrepareModel(allocator, io, &env_map, .{
        .model_spec = tmp_dir,
    }, &ow);
    defer res_dir.deinit();
    try std.testing.expectEqualStrings(pack_path, res_dir.pack_path);
    try std.testing.expectEqual(model_config.ModelArch.deepseek41, res_dir.config.arch);
}

test "resolveAndPrepareModel auto-detects FITQ 2.0 folder and refuses competing model.fitq" {
    const allocator = std.testing.allocator;
    const io = std.testing.io;
    const Sha256 = std.crypto.hash.sha2.Sha256;

    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();
    const dir = try tmp.dir.realPathFileAlloc(io, ".", allocator);
    defer allocator.free(dir);

    const cfg_json =
        \\{"architectures":["MuseGlimmerForCausalLM"],"model_type":"muse_glimmer","hidden_size":256,"intermediate_size":256,"num_hidden_layers":1,"num_attention_heads":2,"num_key_value_heads":2,"head_dim":128,"vocab_size":64,"quantization_config":{"manifest":"fitq_manifest.json","quant_method":"fitq","tile_order":"input_major","version":"2.0"}}
    ;
    try tmp.dir.writeFile(io, .{ .sub_path = "config.json", .data = cfg_json });

    const exact_data = [_]u8{ 0, 1, 2, 3, 4, 5, 6, 7 };
    const hdr = "{\"a.exact\":{\"dtype\":\"BF16\",\"shape\":[2,2],\"data_offsets\":[0,8]}}";
    const data_off = std.mem.alignForward(usize, 8 + hdr.len, 256);
    const shard = try allocator.alloc(u8, data_off + exact_data.len);
    defer allocator.free(shard);
    std.mem.writeInt(u64, shard[0..8], data_off - 8, .little);
    @memcpy(shard[8..][0..hdr.len], hdr);
    @memset(shard[8 + hdr.len .. data_off], ' ');
    @memcpy(shard[data_off..][0..exact_data.len], &exact_data);
    try tmp.dir.writeFile(io, .{ .sub_path = "model.safetensors", .data = shard });

    var sdig: [32]u8 = undefined;
    Sha256.hash(shard, &sdig, .{});
    var shex: [64]u8 = undefined;
    _ = std.fmt.bufPrint(&shex, "{x}", .{sdig}) catch unreachable;
    var tdig: [32]u8 = undefined;
    Sha256.hash(&exact_data, &tdig, .{});
    var thex: [64]u8 = undefined;
    _ = std.fmt.bufPrint(&thex, "{x}", .{tdig}) catch unreachable;

    const logical = try std.fmt.allocPrint(allocator, "{{\"tensor_sha256\":{{\"a.exact\":\"{s}\"}},\"tensors\":{{\"a.exact\":{{\"dtype\":\"BF16\",\"kind\":\"exact\",\"layer\":-1,\"role\":\"native\",\"shape\":[2,2]}}}}}}", .{thex});
    defer allocator.free(logical);
    var wdig: [32]u8 = undefined;
    Sha256.hash(logical, &wdig, .{});
    var whex: [64]u8 = undefined;
    _ = std.fmt.bufPrint(&whex, "{x}", .{wdig}) catch unreachable;

    const zeros64 = "0000000000000000000000000000000000000000000000000000000000000000";
    const unsigned = try std.fmt.allocPrint(
        allocator,
        "{{\"format\":\"FITQ\",\"meta\":{{\"names\":{{\"embedding\":\"e\",\"experts\":\"x\",\"head\":\"h\",\"layers\":\"l\"}},\"partial\":null,\"shards\":[{{\"bytes\":{d},\"data_offset\":{d},\"file\":\"model.safetensors\",\"group\":\"core\",\"sha256\":\"{s}\"}}],\"signature\":\"{s}\",\"snapshot\":\"2.0\",\"tensor_sha256\":{{\"a.exact\":\"{s}\"}},\"weights_sha256\":\"{s}\"}},\"tensors\":{{\"a.exact\":{{\"dtype\":\"BF16\",\"kind\":\"exact\",\"layer\":-1,\"parts\":{{\"data\":\"a.exact\"}},\"role\":\"native\",\"shape\":[2,2],\"shard\":0}}}},\"tile_order\":\"input_major\",\"version\":2}}",
        .{ shard.len, data_off, shex, zeros64, thex, whex },
    );
    defer allocator.free(unsigned);
    var sigdig: [32]u8 = undefined;
    Sha256.hash(unsigned, &sigdig, .{});
    var sighex: [64]u8 = undefined;
    _ = std.fmt.bufPrint(&sighex, "{x}", .{sigdig}) catch unreachable;
    const at = std.mem.indexOf(u8, unsigned, zeros64) orelse return error.TestUnexpectedResult;
    @memcpy(unsigned[at..][0..64], &sighex);
    try tmp.dir.writeFile(io, .{ .sub_path = fitq2.manifest_filename, .data = unsigned });

    var env_map = std.process.Environ.Map.init(allocator);
    defer env_map.deinit();
    var out_buf: [1024]u8 = undefined;
    var ow = std.Io.Writer.fixed(&out_buf);
    var resolved = try resolveAndPrepareModel(allocator, io, &env_map, .{ .model_spec = dir }, &ow);
    defer resolved.deinit();
    try std.testing.expectEqual(model_config.QuantFormat.fitq, resolved.config.quant_format);
    try std.testing.expectEqual(@as(u32, 2), resolved.config.quant_version);
    try std.testing.expectEqualStrings(dir, resolved.pack_path);

    // Adding a competing model.fitq must fail closed with AmbiguousFolder.
    try tmp.dir.writeFile(io, .{ .sub_path = "model.fitq", .data = "FITQ" });
    try std.testing.expectError(error.AmbiguousFolder, resolveAndPrepareModel(allocator, io, &env_map, .{ .model_spec = dir }, &ow));
}

test "extractFitq2ShardFiles extracts ordered shard filenames cleanly" {
    const allocator = std.testing.allocator;
    const json =
        \\{"format":"FITQ","meta":{"shards":[{"file":"model-00001-of-00002.safetensors"},{"file":"model-00002-of-00002.safetensors"}]},"tensors":{},"tile_order":"input_major","version":2}
    ;
    const shards = try extractFitq2ShardFiles(allocator, json);
    defer {
        for (shards) |s| allocator.free(s);
        allocator.free(shards);
    }
    try std.testing.expectEqual(@as(usize, 2), shards.len);
    try std.testing.expectEqualStrings("model-00001-of-00002.safetensors", shards[0]);
    try std.testing.expectEqualStrings("model-00002-of-00002.safetensors", shards[1]);
}

test "resolveAndPrepareModel auto-detects inkling2_loop fitq_manifest.json by dir or manifest path" {
    const allocator = std.testing.allocator;
    const io = std.testing.io;
    const Sha256 = std.crypto.hash.sha2.Sha256;
    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();
    const dir = try tmp.dir.realPathFileAlloc(io, ".", allocator);
    defer allocator.free(dir);

    try tmp.dir.writeFile(io, .{
        .sub_path = "config.json",
        .data =
        \\{"model_type":"inkling2_loop","quantization_config":{"quant_method":"fitq","manifest":"fitq_manifest.json","tile_order":"input_major","version":"2.0"},"text_config":{"hidden_size":2304,"num_hidden_layers":24,"n_routed_experts":128,"intermediate_size":1152,"vocab_size":200058,"num_attention_heads":24,"num_key_value_heads":8,"head_dim":128}}
        ,
    });

    const hdr_json = "{\"a.exact::data\":{\"dtype\":\"BF16\",\"shape\":[2,2],\"data_offsets\":[0,8]}}";
    const exact_data = [_]u8{ 0, 0x3f, 0, 0x40, 0, 0x3f, 0, 0x40 };
    var shard = std.ArrayList(u8).empty;
    defer shard.deinit(allocator);
    var hl_le: [8]u8 = undefined;
    std.mem.writeInt(u64, &hl_le, hdr_json.len, .little);
    try shard.appendSlice(allocator, &hl_le);
    try shard.appendSlice(allocator, hdr_json);
    try shard.appendSlice(allocator, &exact_data);
    try tmp.dir.writeFile(io, .{ .sub_path = "model.safetensors", .data = shard.items });

    var sdig: [32]u8 = undefined;
    Sha256.hash(shard.items, &sdig, .{});
    const shex = std.fmt.bytesToHex(sdig, .lower);
    var tdig: [32]u8 = undefined;
    Sha256.hash(&exact_data, &tdig, .{});
    const thex = std.fmt.bytesToHex(tdig, .lower);

    const logical = try std.fmt.allocPrint(allocator, "{{\"tensor_sha256\":{{\"a.exact\":\"{s}\"}},\"tensors\":{{\"a.exact\":{{\"dtype\":\"BF16\",\"kind\":\"exact\",\"layer\":-1,\"role\":\"native\",\"shape\":[2,2]}}}}}}", .{thex});
    defer allocator.free(logical);
    var wdig: [32]u8 = undefined;
    Sha256.hash(logical, &wdig, .{});
    const whex = std.fmt.bytesToHex(wdig, .lower);

    const zeros64 = "0000000000000000000000000000000000000000000000000000000000000000";
    const unsigned = try std.fmt.allocPrint(
        allocator,
        "{{\"format\":\"FITQ\",\"meta\":{{\"names\":{{\"embedding\":\"e\",\"experts\":\"x\",\"head\":\"h\",\"layers\":\"l\"}},\"partial\":null,\"shards\":[{{\"bytes\":{d},\"data_offset\":{d},\"file\":\"model.safetensors\",\"group\":\"core\",\"sha256\":\"{s}\"}}],\"signature\":\"{s}\",\"snapshot\":\"2.0\",\"tensor_sha256\":{{\"a.exact\":\"{s}\"}},\"weights_sha256\":\"{s}\"}},\"tensors\":{{\"a.exact\":{{\"dtype\":\"BF16\",\"kind\":\"exact\",\"layer\":-1,\"parts\":{{\"data\":\"a.exact::data\"}},\"role\":\"native\",\"shape\":[2,2],\"shard\":0}}}},\"tile_order\":\"input_major\",\"version\":2}}",
        .{ shard.items.len, 8 + hdr_json.len, &shex, zeros64, &thex, &whex },
    );
    defer allocator.free(unsigned);
    var sigdig: [32]u8 = undefined;
    Sha256.hash(unsigned, &sigdig, .{});
    const sighex = std.fmt.bytesToHex(sigdig, .lower);
    const at = std.mem.indexOf(u8, unsigned, zeros64) orelse return error.TestUnexpectedResult;
    @memcpy(unsigned[at..][0..64], &sighex);
    try tmp.dir.writeFile(io, .{ .sub_path = fitq2.manifest_filename, .data = unsigned });

    var env_map = std.process.Environ.Map.init(allocator);
    defer env_map.deinit();
    var out_buf: [1024]u8 = undefined;
    var ow = std.Io.Writer.fixed(&out_buf);

    const man_path = try std.fs.path.join(allocator, &.{ dir, fitq2.manifest_filename });
    defer allocator.free(man_path);
    var res_man = try resolveAndPrepareModel(allocator, io, &env_map, .{ .model_spec = man_path }, &ow);
    defer res_man.deinit();
    try std.testing.expectEqual(model_config.ModelArch.inkling2_loop, res_man.config.arch);
    try std.testing.expectEqual(model_config.QuantFormat.fitq, res_man.config.quant_format);
    try std.testing.expectEqual(@as(u32, 2), res_man.config.quant_version);
    try std.testing.expectEqualStrings(dir, res_man.pack_path);
}

test "findTokenizerInDir discovers tiktoken.model fallback without breaking precedence" {
    const allocator = std.testing.allocator;
    const io = std.testing.io;
    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();
    const dir = try tmp.dir.realPathFileAlloc(io, ".", allocator);
    defer allocator.free(dir);

    try std.testing.expect((try findTokenizerInDir(allocator, io, dir)) == null);

    try tmp.dir.writeFile(io, .{ .sub_path = "tiktoken.model", .data = "YQ== 0\n" });
    {
        const found = (try findTokenizerInDir(allocator, io, dir)) orelse return error.TestUnexpectedResult;
        defer allocator.free(found);
        try std.testing.expect(std.mem.endsWith(u8, found, "/tiktoken.model"));
    }

    try tmp.dir.writeFile(io, .{ .sub_path = "tokenizer.json", .data = "{}" });
    {
        const found = (try findTokenizerInDir(allocator, io, dir)) orelse return error.TestUnexpectedResult;
        defer allocator.free(found);
        try std.testing.expect(std.mem.endsWith(u8, found, "/tokenizer.json"));
    }

    try tmp.dir.writeFile(io, .{ .sub_path = "tekken.json", .data = "{}" });
    {
        const found = (try findTokenizerInDir(allocator, io, dir)) orelse return error.TestUnexpectedResult;
        defer allocator.free(found);
        try std.testing.expect(std.mem.endsWith(u8, found, "/tekken.json"));
    }
}
