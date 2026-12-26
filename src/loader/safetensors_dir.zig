const std = @import("std");
const util = @import("util");
const st = @import("safetensors.zig");

/// Lazy multi-shard safetensors directory reader supporting indexed shards (`model.safetensors.index.json`),
/// single `model.safetensors`, and optional companion `mtp.safetensors`.
pub const SafetensorsDir = struct {
    allocator: std.mem.Allocator,
    dir_path: []u8,
    shard_names: std.ArrayList([]u8),
    shard_files: std.ArrayList(?st.SafetensorsFile),
    key_to_shard: std.StringHashMap(usize),
    mtp_file: ?st.SafetensorsFile,

    pub const LookupResult = struct {
        meta: *const st.TensorMeta,
        bytes: []const u8,
    };

    pub fn open(allocator: std.mem.Allocator, dir_path: []const u8) !SafetensorsDir {
        var self = SafetensorsDir{
            .allocator = allocator,
            .dir_path = try allocator.dupe(u8, dir_path),
            .shard_names = std.ArrayList([]u8).empty,
            .shard_files = std.ArrayList(?st.SafetensorsFile).empty,
            .key_to_shard = std.StringHashMap(usize).init(allocator),
            .mtp_file = null,
        };
        errdefer self.deinit();

        var shard_map = std.StringHashMap(usize).init(allocator);
        defer shard_map.deinit();

        const idx_candidates = [_][]const u8{
            "model.safetensors.index.json",
            "consolidated.safetensors.index.json",
        };
        var loaded_index = false;
        for (idx_candidates) |idx_name| {
            const index_path = try std.fmt.allocPrint(allocator, "{s}/{s}", .{ dir_path, idx_name });
            defer allocator.free(index_path);
            if (util.common.readFileMalloc(allocator, index_path, 64 * 1024 * 1024)) |idx_bytes| {
                defer allocator.free(idx_bytes);
                const parsed = try std.json.parseFromSlice(std.json.Value, allocator, idx_bytes, .{});
                defer parsed.deinit();
                const root = switch (parsed.value) {
                    .object => |o| o,
                    else => return error.InvalidSafetensorsIndex,
                };
                const wm_val = root.get("weight_map") orelse return error.InvalidSafetensorsIndex;
                const wm = switch (wm_val) {
                    .object => |o| o,
                    else => return error.InvalidSafetensorsIndex,
                };
                var it = wm.iterator();
                while (it.next()) |entry| {
                    const shard_rel = switch (entry.value_ptr.*) {
                        .string => |s| s,
                        else => return error.InvalidSafetensorsIndex,
                    };
                    const s_idx = if (shard_map.get(shard_rel)) |existing|
                        existing
                    else blk: {
                        const dup = try allocator.dupe(u8, shard_rel);
                        var dup_owned = true;
                        errdefer if (dup_owned) allocator.free(dup);
                        const ni = self.shard_names.items.len;
                        try self.shard_names.append(allocator, dup);
                        dup_owned = false;
                        try self.shard_files.append(allocator, null);
                        try shard_map.put(dup, ni);
                        break :blk ni;
                    };
                    const k_dup = try allocator.dupe(u8, entry.key_ptr.*);
                    errdefer allocator.free(k_dup);
                    try self.key_to_shard.put(k_dup, s_idx);
                }
                loaded_index = true;
                break;
            } else |_| {}
        }

        if (!loaded_index) {
            const single_candidates = [_][]const u8{
                "model.safetensors",
                "consolidated.safetensors",
            };
            var loaded_single = false;
            var last_err: anyerror = error.FileNotFound;
            for (single_candidates) |single_name| {
                const single_path = try std.fmt.allocPrint(allocator, "{s}/{s}", .{ dir_path, single_name });
                defer allocator.free(single_path);
                if (st.SafetensorsFile.open(allocator, single_path)) |opened_sf| {
                    var sf = opened_sf;
                    var sf_owned = true;
                    errdefer if (sf_owned) sf.deinit();

                    const s_dup = try allocator.dupe(u8, single_name);
                    var s_owned = true;
                    errdefer if (s_owned) allocator.free(s_dup);
                    try self.shard_names.append(allocator, s_dup);
                    s_owned = false;
                    try self.shard_files.append(allocator, sf);
                    sf_owned = false;
                    for (sf.tensors) |tm| {
                        const k_dup = try allocator.dupe(u8, tm.name);
                        errdefer allocator.free(k_dup);
                        try self.key_to_shard.put(k_dup, 0);
                    }
                    loaded_single = true;
                    break;
                } else |err| {
                    last_err = err;
                }
            }
            if (!loaded_single) return last_err;
        }

        const mtp_path = try std.fmt.allocPrint(allocator, "{s}/mtp.safetensors", .{dir_path});
        defer allocator.free(mtp_path);
        if (st.SafetensorsFile.open(allocator, mtp_path)) |mtp_sf| {
            self.mtp_file = mtp_sf;
        } else |_| {}

        return self;
    }

    pub fn deinit(self: *SafetensorsDir) void {
        var it = self.key_to_shard.keyIterator();
        while (it.next()) |kp| self.allocator.free(kp.*);
        self.key_to_shard.deinit();
        for (self.shard_files.items) |*opt_sf| {
            if (opt_sf.*) |*sf| sf.deinit();
        }
        self.shard_files.deinit(self.allocator);
        for (self.shard_names.items) |sn| self.allocator.free(sn);
        self.shard_names.deinit(self.allocator);
        if (self.mtp_file) |*mf| mf.deinit();
        self.allocator.free(self.dir_path);
    }

    pub fn totalKeys(self: *const SafetensorsDir) usize {
        return self.key_to_shard.count() + if (self.mtp_file) |m| m.tensors.len else 0;
    }

    /// If `rel_filename` exists inside `self.dir_path`, append it as a shard and override
    /// `key_to_shard` mappings for every tensor it defines (e.g. `model-qad-engram-norm-delta.safetensors`).
    pub fn applyOverlayIfExists(self: *SafetensorsDir, rel_filename: []const u8) !bool {
        const full_path = try std.fmt.allocPrint(self.allocator, "{s}/{s}", .{ self.dir_path, rel_filename });
        defer self.allocator.free(full_path);

        _ = std.Io.Dir.cwd().statFile(std.Io.Threaded.global_single_threaded.io(), full_path, .{}) catch |err| switch (err) {
            error.FileNotFound => return false,
            else => return err,
        };
        var sf = try st.SafetensorsFile.openHeaderOnly(self.allocator, full_path);
        defer sf.deinit();

        const s_idx = self.shard_names.items.len;
        const s_dup = try self.allocator.dupe(u8, rel_filename);
        var s_owned = true;
        errdefer if (s_owned) self.allocator.free(s_dup);
        try self.shard_names.append(self.allocator, s_dup);
        s_owned = false;
        errdefer {
            if (self.shard_names.items.len > s_idx) {
                self.allocator.free(self.shard_names.pop().?);
            }
        }
        try self.shard_files.append(self.allocator, null);
        errdefer {
            if (self.shard_files.items.len > s_idx) {
                _ = self.shard_files.pop();
            }
        }

        for (sf.tensors) |tm| {
            if (self.key_to_shard.getPtr(tm.name)) |existing_ptr| {
                existing_ptr.* = s_idx;
            } else {
                const k_dup = try self.allocator.dupe(u8, tm.name);
                errdefer self.allocator.free(k_dup);
                try self.key_to_shard.put(k_dup, s_idx);
            }
        }
        return true;
    }

    pub fn shardCount(self: *const SafetensorsDir) usize {
        return self.shard_names.items.len;
    }

    /// Release all currently mapped shard files while keeping the key->shard index intact.
    /// Useful on unified-memory hosts when loading >150 GiB sharded checkpoints so OS mmap
    /// pages do not accumulate alongside freshly allocated GPU weight buffers.
    pub fn releaseShards(self: *SafetensorsDir) void {
        for (self.shard_files.items) |*opt_sf| {
            if (opt_sf.*) |*sf| {
                sf.deinit();
                opt_sf.* = null;
            }
        }
    }

    /// Map every shard now, so later getTensor() calls are read-only and may run
    /// concurrently from several threads.
    pub fn openAllShards(self: *SafetensorsDir) !void {
        for (0..self.shard_files.items.len) |i| _ = try self.openShard(i);
    }

    pub fn openShard(self: *SafetensorsDir, shard_idx: usize) !*const st.SafetensorsFile {
        if (shard_idx >= self.shard_files.items.len) return error.InvalidShard;
        if (self.shard_files.items[shard_idx] == null) {
            const full_path = try std.fmt.allocPrint(self.allocator, "{s}/{s}", .{
                self.dir_path,
                self.shard_names.items[shard_idx],
            });
            defer self.allocator.free(full_path);
            self.shard_files.items[shard_idx] = try st.SafetensorsFile.open(self.allocator, full_path);
        }
        return &self.shard_files.items[shard_idx].?;
    }

    pub const TensorLocation = struct {
        shard_path: []u8,
        file_offset: u64,
        byte_len: usize,
        dtype: st.DType,
        shape: [8]usize,
        ndim: u8,

        pub fn deinit(self: *TensorLocation, allocator: std.mem.Allocator) void {
            allocator.free(self.shard_path);
        }

        pub fn shapeSlice(self: *const TensorLocation) []const usize {
            return self.shape[0..self.ndim];
        }
    };

    /// Resolves shard path + byte offset via header-only pread without mmap-ing large shards (e.g. 101 GiB Engram tables).
    pub fn getTensorLocation(self: *const SafetensorsDir, allocator: std.mem.Allocator, name: []const u8) !?TensorLocation {
        if (self.key_to_shard.get(name)) |shard_idx| {
            const full_path = try std.fmt.allocPrint(allocator, "{s}/{s}", .{
                self.dir_path,
                self.shard_names.items[shard_idx],
            });
            errdefer allocator.free(full_path);

            if (self.shard_files.items[shard_idx]) |*open_sf| {
                const tm = open_sf.getTensor(name) orelse {
                    allocator.free(full_path);
                    return null;
                };
                return .{
                    .shard_path = full_path,
                    .file_offset = @as(u64, open_sf.payload_start) + tm.data_off_start,
                    .byte_len = tm.data_off_end - tm.data_off_start,
                    .dtype = tm.dtype,
                    .shape = tm.shape,
                    .ndim = tm.ndim,
                };
            }
            var hdr_sf = try st.SafetensorsFile.openHeaderOnly(allocator, full_path);
            defer hdr_sf.deinit();
            const tm = hdr_sf.getTensor(name) orelse {
                allocator.free(full_path);
                return null;
            };
            return .{
                .shard_path = full_path,
                .file_offset = @as(u64, hdr_sf.payload_start) + tm.data_off_start,
                .byte_len = tm.data_off_end - tm.data_off_start,
                .dtype = tm.dtype,
                .shape = tm.shape,
                .ndim = tm.ndim,
            };
        }
        return null;
    }

    pub fn getTensor(self: *SafetensorsDir, name: []const u8) !?LookupResult {
        if (self.mtp_file) |*mf| {
            if (mf.getTensor(name)) |tm| {
                return .{ .meta = tm, .bytes = mf.tensorBytes(tm) };
            }
        }
        if (self.key_to_shard.get(name)) |shard_idx| {
            const sf = try self.openShard(shard_idx);
            if (sf.getTensor(name)) |tm| {
                return .{ .meta = tm, .bytes = sf.tensorBytes(tm) };
            }
        }
        return null;
    }
};

pub fn tensorBytesConverted(
    allocator: std.mem.Allocator,
    res: SafetensorsDir.LookupResult,
    want_dtype: st.DType,
) ![]align(64) u8 {
    if (res.meta.dtype == want_dtype) {
        const out = try allocator.alignedAlloc(u8, .fromByteUnits(64), res.bytes.len);
        @memcpy(out, res.bytes);
        return out;
    }
    if (res.meta.dtype == .bf16 and want_dtype == .f16) {
        const n = res.meta.numel();
        const out = try allocator.alignedAlloc(u8, .fromByteUnits(64), n * 2);
        for (0..n) |i| {
            const b = std.mem.readInt(u16, res.bytes[i * 2 ..][0..2], .little);
            std.mem.writeInt(u16, out[i * 2 ..][0..2], util.common.bf16BitsToF16Bits(b), .little);
        }
        return out;
    }
    if (res.meta.dtype == .bf16 and want_dtype == .f32) {
        const n = res.meta.numel();
        const out = try allocator.alignedAlloc(u8, .fromByteUnits(64), n * 4);
        for (0..n) |i| {
            const b = std.mem.readInt(u16, res.bytes[i * 2 ..][0..2], .little);
            const f: f32 = util.common.bf16BitsToF32(b);
            std.mem.writeInt(u32, out[i * 4 ..][0..4], @bitCast(f), .little);
        }
        return out;
    }
    if (res.meta.dtype == .f32 and want_dtype == .f16) {
        const n = res.meta.numel();
        const out = try allocator.alignedAlloc(u8, .fromByteUnits(64), n * 2);
        for (0..n) |i| {
            const u = std.mem.readInt(u32, res.bytes[i * 4 ..][0..4], .little);
            const f: f32 = @bitCast(u);
            const h: f16 = @floatCast(f);
            std.mem.writeInt(u16, out[i * 2 ..][0..2], @bitCast(h), .little);
        }
        return out;
    }
    if (res.meta.dtype == .f16 and want_dtype == .f32) {
        const n = res.meta.numel();
        const out = try allocator.alignedAlloc(u8, .fromByteUnits(64), n * 4);
        for (0..n) |i| {
            const u = std.mem.readInt(u16, res.bytes[i * 2 ..][0..2], .little);
            const h: f16 = @bitCast(u);
            const f: f32 = @floatCast(h);
            std.mem.writeInt(u32, out[i * 4 ..][0..4], @bitCast(f), .little);
        }
        return out;
    }
    return error.UnsupportedDTypeConversion;
}

pub fn getTensorReq(dir: *SafetensorsDir, name: []const u8) !SafetensorsDir.LookupResult {
    return (try dir.getTensor(name)) orelse {
        std.debug.print("Missing required tensor in safetensors: {s}\n", .{name});
        return error.MissingTensor;
    };
}

pub fn loadTensorAsF16U16(allocator: std.mem.Allocator, dir: *SafetensorsDir, name: []const u8) ![]u16 {
    const res = (try dir.getTensor(name)) orelse return error.MissingRequiredTensor;
    return switch (res.meta.dtype) {
        .f16 => blk: {
            if (res.bytes.len % 2 != 0) return error.InvalidTensorSize;
            const out = try allocator.alloc(u16, res.bytes.len / 2);
            @memcpy(std.mem.sliceAsBytes(out), res.bytes);
            break :blk out;
        },
        .bf16 => try util.common.bf16BytesToF16(allocator, res.bytes),
        else => error.UnsupportedDType,
    };
}

/// Unified lookup wrapper for either a standalone `.safetensors` file (e.g. `mtp.safetensors`)
/// or a full checkpoint directory (`SafetensorsDir`).
pub const MtpTensorSource = union(enum) {
    file: st.SafetensorsFile,
    dir: SafetensorsDir,

    pub fn open(allocator: std.mem.Allocator, path: []const u8) !MtpTensorSource {
        if (std.mem.endsWith(u8, path, ".safetensors")) {
            return .{ .file = try st.SafetensorsFile.open(allocator, path) };
        }
        return .{ .dir = try SafetensorsDir.open(allocator, path) };
    }

    pub fn deinit(self: *MtpTensorSource) void {
        switch (self.*) {
            .file => |*f| f.deinit(),
            .dir => |*d| d.deinit(),
        }
    }

    pub fn getTensor(self: *MtpTensorSource, name: []const u8) !?SafetensorsDir.LookupResult {
        return switch (self.*) {
            .file => |*f| if (f.getTensor(name)) |tm| .{ .meta = tm, .bytes = f.tensorBytes(tm) } else null,
            .dir => |*d| try d.getTensor(name),
        };
    }

    pub fn loadTensorAsF16U16(self: *MtpTensorSource, allocator: std.mem.Allocator, name: []const u8) ![]u16 {
        const res = (try self.getTensor(name)) orelse return error.MissingRequiredTensor;
        return switch (res.meta.dtype) {
            .f16 => blk: {
                if (res.bytes.len % 2 != 0) return error.InvalidTensorSize;
                const out = try allocator.alloc(u16, res.bytes.len / 2);
                @memcpy(std.mem.sliceAsBytes(out), res.bytes);
                break :blk out;
            },
            .bf16 => try util.common.bf16BytesToF16(allocator, res.bytes),
            else => error.UnsupportedDType,
        };
    }
};
