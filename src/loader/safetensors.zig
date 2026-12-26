const std = @import("std");
const builtin = @import("builtin");
const is_linux = builtin.os.tag == .linux;
const linux = if (is_linux) std.os.linux else struct {};

pub const DType = enum {
    f16,
    bf16,
    f32,
    f64,
    i8,
    u8,
    i16,
    u16,
    i32,
    u32,
    i64,
    u64,
    bool_t,
    f8_e4m3,
    f8_e8m0,

    pub fn fromStr(s: []const u8) !DType {
        if (std.mem.eql(u8, s, "F16")) return .f16;
        if (std.mem.eql(u8, s, "BF16")) return .bf16;
        if (std.mem.eql(u8, s, "F32")) return .f32;
        if (std.mem.eql(u8, s, "F64")) return .f64;
        if (std.mem.eql(u8, s, "I8")) return .i8;
        if (std.mem.eql(u8, s, "U8")) return .u8;
        if (std.mem.eql(u8, s, "I16")) return .i16;
        if (std.mem.eql(u8, s, "U16")) return .u16;
        if (std.mem.eql(u8, s, "I32")) return .i32;
        if (std.mem.eql(u8, s, "U32")) return .u32;
        if (std.mem.eql(u8, s, "I64")) return .i64;
        if (std.mem.eql(u8, s, "U64")) return .u64;
        if (std.mem.eql(u8, s, "BOOL")) return .bool_t;
        if (std.mem.eql(u8, s, "F8_E4M3")) return .f8_e4m3;
        if (std.mem.eql(u8, s, "F8_E8M0") or std.mem.eql(u8, s, "F8_E8M0FNU")) return .f8_e8m0;
        return error.UnsupportedDType;
    }

    pub fn byteSize(self: DType) usize {
        return switch (self) {
            .i8, .u8, .bool_t, .f8_e4m3, .f8_e8m0 => 1,
            .f16, .bf16, .i16, .u16 => 2,
            .f32, .i32, .u32 => 4,
            .f64, .i64, .u64 => 8,
        };
    }
};

pub const TensorMeta = struct {
    name: []u8,
    dtype: DType,
    shape: [8]usize,
    ndim: u8,
    data_off_start: usize,
    data_off_end: usize,

    pub fn shapeSlice(self: *const TensorMeta) []const usize {
        return self.shape[0..self.ndim];
    }

    pub fn numel(self: *const TensorMeta) usize {
        var n: usize = 1;
        for (self.shape[0..self.ndim]) |d| n *= d;
        return n;
    }
};

pub const Fd = if (is_linux) linux.fd_t else std.c.fd_t;

/// Identity captured from the descriptor that backs a safetensors mapping.
pub const FileIdentity = struct {
    device_major: u32,
    device_minor: u32,
    inode: u64,
    size: u64,
    mtime_sec: i64,
    mtime_nsec: u32,
    ctime_sec: i64,
    ctime_nsec: u32,

    fn fromPosixStat(info: std.c.Stat) FileIdentity {
        const dev: u64 = @bitCast(@as(i64, @intCast(info.dev)));
        const mt = info.mtime();
        const ct = info.ctime();
        return .{
            .device_major = @intCast((dev >> 24) & 0xff),
            .device_minor = @intCast(dev & 0xffffff),
            .inode = @intCast(info.ino),
            .size = @intCast(info.size),
            .mtime_sec = @intCast(mt.sec),
            .mtime_nsec = @intCast(mt.nsec),
            .ctime_sec = @intCast(ct.sec),
            .ctime_nsec = @intCast(ct.nsec),
        };
    }

    fn statAt(fd: Fd, path: [*:0]const u8, flags: u32) !FileIdentity {
        if (comptime is_linux) {
            var info: linux.Statx = undefined;
            const rc = linux.statx(fd, path, flags, .{ .INO = true, .SIZE = true, .MTIME = true, .CTIME = true }, &info);
            if (linux.errno(rc) != .SUCCESS or !info.mask.INO or !info.mask.SIZE or !info.mask.MTIME or !info.mask.CTIME) return error.StatFailed;
            return .{
                .device_major = info.dev_major,
                .device_minor = info.dev_minor,
                .inode = info.ino,
                .size = info.size,
                .mtime_sec = info.mtime.sec,
                .mtime_nsec = info.mtime.nsec,
                .ctime_sec = info.ctime.sec,
                .ctime_nsec = info.ctime.nsec,
            };
        } else {
            var info: std.c.Stat = undefined;
            if (std.c.fstatat(fd, path, &info, flags) != 0) return error.StatFailed;
            return fromPosixStat(info);
        }
    }

    pub fn statPath(path: [*:0]const u8) !FileIdentity {
        if (comptime is_linux) {
            return statAt(linux.AT.FDCWD, path, 0);
        } else {
            return statAt(std.c.AT.FDCWD, path, 0);
        }
    }

    pub fn statPathNoFollow(path: [*:0]const u8) !FileIdentity {
        if (comptime is_linux) {
            return statAt(linux.AT.FDCWD, path, linux.AT.SYMLINK_NOFOLLOW);
        } else {
            return statAt(std.c.AT.FDCWD, path, std.c.AT.SYMLINK_NOFOLLOW);
        }
    }

    pub fn statAtNoFollow(dir_fd: Fd, path: [*:0]const u8) !FileIdentity {
        if (comptime is_linux) {
            return statAt(dir_fd, path, linux.AT.SYMLINK_NOFOLLOW);
        } else {
            return statAt(dir_fd, path, std.c.AT.SYMLINK_NOFOLLOW);
        }
    }

    pub fn statFd(fd: Fd) !FileIdentity {
        if (comptime is_linux) {
            return statAt(fd, "", linux.AT.EMPTY_PATH);
        } else {
            var info: std.c.Stat = undefined;
            if (std.c.fstat(fd, &info) != 0) return error.StatFailed;
            return fromPosixStat(info);
        }
    }

    pub fn sameFileContent(self: FileIdentity, other: FileIdentity) bool {
        return self.device_major == other.device_major and
            self.device_minor == other.device_minor and
            self.inode == other.inode and
            self.size == other.size and
            self.mtime_sec == other.mtime_sec and
            self.mtime_nsec == other.mtime_nsec;
    }

    pub fn formatSlice(self: FileIdentity, buf: *[192]u8) ![]const u8 {
        return std.fmt.bufPrint(buf, "{d}:{d}:{d}:{d}:{d}:{d}:{d}:{d}", .{
            self.device_major, self.device_minor, self.inode,     self.size,
            self.mtime_sec,    self.mtime_nsec,   self.ctime_sec, self.ctime_nsec,
        });
    }

    pub fn parseIdentitySlice(s: []const u8) !FileIdentity {
        var it = std.mem.splitScalar(u8, s, ':');
        const dmaj = try std.fmt.parseInt(u32, it.next() orelse return error.InvalidFileIdentity, 10);
        const dmin = try std.fmt.parseInt(u32, it.next() orelse return error.InvalidFileIdentity, 10);
        const ino = try std.fmt.parseInt(u64, it.next() orelse return error.InvalidFileIdentity, 10);
        const sz = try std.fmt.parseInt(u64, it.next() orelse return error.InvalidFileIdentity, 10);
        const ms = try std.fmt.parseInt(i64, it.next() orelse return error.InvalidFileIdentity, 10);
        const mn = try std.fmt.parseInt(u32, it.next() orelse return error.InvalidFileIdentity, 10);
        const cs = try std.fmt.parseInt(i64, it.next() orelse return error.InvalidFileIdentity, 10);
        const cn = try std.fmt.parseInt(u32, it.next() orelse return error.InvalidFileIdentity, 10);
        if (it.next() != null) return error.InvalidFileIdentity;
        return .{
            .device_major = dmaj,
            .device_minor = dmin,
            .inode = ino,
            .size = sz,
            .mtime_sec = ms,
            .mtime_nsec = mn,
            .ctime_sec = cs,
            .ctime_nsec = cn,
        };
    }
};

pub fn hashFdSha256(fd: Fd, expected_size: u64, buf: []u8) ![32]u8 {
    std.debug.assert(buf.len > 0);
    var h = std.crypto.hash.sha2.Sha256.init(.{});
    var offset: u64 = 0;
    while (offset < expected_size) {
        const want: usize = @intCast(@min(@as(u64, buf.len), expected_size - offset));
        const n: usize = if (comptime is_linux) blk_lnx: {
            const off = std.math.cast(linux.off_t, offset) orelse return error.ReadFailed;
            const rc = linux.pread(fd, buf.ptr, want, off);
            const err = linux.errno(rc);
            if (err == .INTR) continue;
            if (err != .SUCCESS) return error.ReadFailed;
            break :blk_lnx @intCast(rc);
        } else blk_pos: {
            const off = std.math.cast(std.c.off_t, offset) orelse return error.ReadFailed;
            const rc = std.c.pread(fd, buf.ptr, want, off);
            if (rc < 0) {
                if (std.c.errno(rc) == .INTR) continue;
                return error.ReadFailed;
            }
            break :blk_pos @intCast(rc);
        };
        if (n == 0) return error.UnexpectedEof;
        h.update(buf[0..n]);
        offset += n;
    }
    var extra: [1]u8 = undefined;
    while (true) {
        if (comptime is_linux) {
            const off = std.math.cast(linux.off_t, offset) orelse return error.ReadFailed;
            const rc = linux.pread(fd, &extra, 1, off);
            const err = linux.errno(rc);
            if (err == .INTR) continue;
            if (err != .SUCCESS) return error.ReadFailed;
            if (rc != 0) return error.UnexpectedFileGrowth;
            break;
        } else {
            const off = std.math.cast(std.c.off_t, offset) orelse return error.ReadFailed;
            const rc = std.c.pread(fd, &extra, 1, off);
            if (rc < 0) {
                if (std.c.errno(rc) == .INTR) continue;
                return error.ReadFailed;
            }
            if (rc != 0) return error.UnexpectedFileGrowth;
            break;
        }
    }
    return h.finalResult();
}

fn shardPrefetchEnabled() bool {
    if (comptime !is_linux) return false;
    const raw = std.c.getenv("HIX2_ST_PREFETCH") orelse return false;
    return std.mem.eql(u8, std.mem.sliceTo(raw, 0), "1");
}

/// HIX2_ST_PREFETCH=1: stream the whole shard into the page cache on a detached
/// thread (sequential POSIX_FADV_WILLNEED readahead) while the loader faults its
/// tensors in. On NFS, scattered per-expert faults otherwise run latency-bound
/// (~30-80 MB/s) instead of at link speed. Best effort; failures are ignored.
fn startShardPrefetch(fd: i32) void {
    const dup_rc = linux.dup(fd);
    if (linux.errno(dup_rc) != .SUCCESS) return;
    const dfd: i32 = @intCast(dup_rc);
    const t = std.Thread.spawn(.{ .stack_size = 64 * 1024 }, shardPrefetchWorker, .{dfd}) catch {
        _ = linux.close(dfd);
        return;
    };
    t.detach();
}

fn shardPrefetchWorker(fd: i32) void {
    defer _ = linux.close(fd);
    const chunk: i64 = 64 * 1024 * 1024;
    var off: i64 = 0;
    const end_rc = linux.lseek(fd, 0, linux.SEEK.END);
    if (linux.errno(@as(usize, @intCast(end_rc))) != .SUCCESS) return;
    const size: i64 = @intCast(end_rc);
    while (off < size) : (off += chunk) {
        _ = linux.fadvise(fd, off, @min(chunk, size - off), linux.POSIX_FADV.WILLNEED);
    }
}

pub const SafetensorsFile = struct {
    allocator: std.mem.Allocator,
    mapped: ?[]align(4096) const u8,
    identity: ?FileIdentity = null,
    raw_slice: []const u8,
    payload_start: usize,
    tensors: []TensorMeta,
    name_map: std.StringHashMap(usize),

    /// Zero-copy mmap loader using direct open/lseek/mmap syscalls.
    pub fn open(allocator: std.mem.Allocator, path: []const u8) !SafetensorsFile {
        const path_z = try allocator.allocSentinel(u8, path.len, 0);
        defer allocator.free(path_z);
        @memcpy(path_z, path);

        var identity: FileIdentity = undefined;
        var file_size: usize = 0;
        var mapped_slice: []align(4096) const u8 = undefined;
        if (comptime is_linux) {
            const open_rc = linux.open(path_z.ptr, .{ .ACCMODE = .RDONLY, .CLOEXEC = true }, 0);
            if (linux.errno(open_rc) != .SUCCESS) return error.OpenFailed;
            const fd: i32 = @intCast(open_rc);
            defer _ = linux.close(fd);

            identity = try FileIdentity.statAt(fd, "", linux.AT.EMPTY_PATH);
            file_size = std.math.cast(usize, identity.size) orelse return error.InvalidSafetensors;
            if (file_size < 8) return error.InvalidSafetensors;

            const map_rc = linux.mmap(
                null,
                file_size,
                .{ .READ = true },
                .{ .TYPE = .PRIVATE },
                fd,
                0,
            );
            if (linux.errno(map_rc) != .SUCCESS) return error.MmapFailed;
            if (shardPrefetchEnabled()) startShardPrefetch(fd);
            const mapped_ptr: [*]align(4096) const u8 = @ptrFromInt(map_rc);
            mapped_slice = mapped_ptr[0..file_size];
        } else {
            const fd = std.c.open(path_z.ptr, .{ .ACCMODE = .RDONLY, .CLOEXEC = true }, @as(std.c.mode_t, 0));
            if (fd < 0) return error.OpenFailed;
            defer _ = std.c.close(fd);
            if (comptime builtin.os.tag == .macos) {
                const f_nocache: c_int = 48; // F_NOCACHE on Darwin
                _ = std.c.fcntl(fd, f_nocache, @as(c_int, 1));
            }

            identity = try FileIdentity.statFd(fd);
            file_size = std.math.cast(usize, identity.size) orelse return error.InvalidSafetensors;
            if (file_size < 8) return error.InvalidSafetensors;

            const res = std.c.mmap(null, file_size, .{ .READ = true }, .{ .TYPE = .PRIVATE }, fd, 0);
            if (res == std.c.MAP_FAILED) return error.MmapFailed;
            const mapped_ptr: [*]align(4096) const u8 = @ptrCast(@alignCast(res));
            mapped_slice = mapped_ptr[0..file_size];
        }
        errdefer if (comptime is_linux) {
            _ = linux.munmap(@ptrFromInt(@intFromPtr(mapped_slice.ptr)), file_size);
        } else {
            _ = std.c.munmap(@ptrCast(@alignCast(@constCast(mapped_slice.ptr))), file_size);
        };

        var st = try parseSlice(allocator, mapped_slice);
        st.mapped = mapped_slice;
        st.identity = identity;
        return st;
    }

    /// Reads ONLY the JSON header without mapping the tensor payload (ideal for 100 GiB+ NVMe-streamed Engram shards).
    pub fn openHeaderOnly(allocator: std.mem.Allocator, path: []const u8) !SafetensorsFile {
        const path_z = try allocator.allocSentinel(u8, path.len, 0);
        defer allocator.free(path_z);
        @memcpy(path_z, path);

        var file_size: usize = 0;
        const fd: Fd = if (comptime is_linux) blk_l: {
            const rc = linux.open(path_z.ptr, .{ .ACCMODE = .RDONLY, .CLOEXEC = true }, 0);
            if (linux.errno(rc) != .SUCCESS) return error.OpenFailed;
            break :blk_l @intCast(rc);
        } else blk_m: {
            const rc = std.c.open(path_z.ptr, .{ .ACCMODE = .RDONLY, .CLOEXEC = true }, @as(std.c.mode_t, 0));
            if (rc < 0) return error.OpenFailed;
            break :blk_m @intCast(rc);
        };
        defer if (comptime is_linux) {
            _ = linux.close(fd);
        } else {
            _ = std.c.close(fd);
        };

        const identity: FileIdentity = if (comptime is_linux)
            try FileIdentity.statAt(fd, "", linux.AT.EMPTY_PATH)
        else
            try FileIdentity.statFd(fd);
        file_size = std.math.cast(usize, identity.size) orelse return error.InvalidSafetensors;
        if (file_size < 8) return error.InvalidSafetensors;

        var len_buf: [8]u8 = undefined;
        try preadExactFd(fd, &len_buf, 0);
        const hdr_len_u64 = std.mem.readInt(u64, &len_buf, .little);
        if (hdr_len_u64 > file_size - 8 or hdr_len_u64 > 256 * 1024 * 1024) {
            return error.InvalidSafetensors;
        }
        const hdr_len: usize = @intCast(hdr_len_u64);
        const hdr_buf = try allocator.alloc(u8, hdr_len);
        defer allocator.free(hdr_buf);
        try preadExactFd(fd, hdr_buf, 8);

        var sf = try parseHeaderBytes(allocator, hdr_buf, 8 + hdr_len, file_size);
        sf.identity = identity;
        return sf;
    }

    fn preadExactFd(fd: Fd, dst: []u8, off: u64) !void {
        var done: usize = 0;
        while (done < dst.len) {
            if (comptime is_linux) {
                const rc = linux.pread(fd, dst[done..].ptr, dst.len - done, @intCast(off + done));
                const err = linux.errno(rc);
                if (err == .INTR) continue;
                if (err != .SUCCESS or rc == 0) return error.UnexpectedEof;
                done += rc;
            } else {
                const rc = std.posix.system.pread(fd, dst[done..].ptr, dst.len - done, @intCast(off + done));
                if (rc < 0) {
                    if (std.posix.errno(rc) == .INTR) continue;
                    return error.ReadFailed;
                }
                if (rc == 0) return error.UnexpectedEof;
                done += @intCast(rc);
            }
        }
    }

    /// Non-owning in-memory parse helper (for tests and pre-loaded buffers).
    pub fn fromSlice(allocator: std.mem.Allocator, data: []const u8) !SafetensorsFile {
        return parseSlice(allocator, data);
    }

    fn parseSlice(allocator: std.mem.Allocator, data: []const u8) !SafetensorsFile {
        if (data.len < 8) return error.InvalidSafetensors;
        const hdr_len_u64 = std.mem.readInt(u64, data[0..8], .little);
        if (hdr_len_u64 > data.len - 8 or hdr_len_u64 > 256 * 1024 * 1024) {
            return error.InvalidSafetensors;
        }
        const hdr_len: usize = @intCast(hdr_len_u64);
        const payload_start = 8 + hdr_len;
        var sf = try parseHeaderBytes(allocator, data[8..payload_start], payload_start, data.len);
        sf.raw_slice = data;
        return sf;
    }

    fn parseHeaderBytes(allocator: std.mem.Allocator, hdr_json: []const u8, payload_start: usize, total_file_len: usize) !SafetensorsFile {
        const payload_len = total_file_len - payload_start;

        const parsed = try std.json.parseFromSlice(
            std.json.Value,
            allocator,
            hdr_json,
            .{},
        );
        defer parsed.deinit();

        const root = switch (parsed.value) {
            .object => |obj| obj,
            else => return error.InvalidSafetensors,
        };

        var list = std.ArrayList(TensorMeta).empty;
        errdefer {
            for (list.items) |tm| allocator.free(tm.name);
            list.deinit(allocator);
        }
        var name_map = std.StringHashMap(usize).init(allocator);
        errdefer name_map.deinit();

        var it = root.iterator();
        while (it.next()) |entry| {
            const name = entry.key_ptr.*;
            if (std.mem.eql(u8, name, "__metadata__")) continue;

            const obj = switch (entry.value_ptr.*) {
                .object => |o| o,
                else => return error.InvalidSafetensors,
            };

            const dtype_val = obj.get("dtype") orelse return error.InvalidSafetensors;
            const dtype_str = switch (dtype_val) {
                .string => |s| s,
                else => return error.InvalidSafetensors,
            };
            const dtype = try DType.fromStr(dtype_str);

            const shape_val = obj.get("shape") orelse return error.InvalidSafetensors;
            const shape_arr = switch (shape_val) {
                .array => |a| a,
                else => return error.InvalidSafetensors,
            };
            if (shape_arr.items.len > 8) return error.UnsupportedShapeRank;

            var shape: [8]usize = @splat(0);
            for (shape_arr.items, 0..) |dim_v, idx| {
                const dim_i = switch (dim_v) {
                    .integer => |v| v,
                    else => return error.InvalidSafetensors,
                };
                if (dim_i < 0) return error.InvalidSafetensors;
                shape[idx] = @intCast(dim_i);
            }

            const off_val = obj.get("data_offsets") orelse return error.InvalidSafetensors;
            const off_arr = switch (off_val) {
                .array => |a| a,
                else => return error.InvalidSafetensors,
            };
            if (off_arr.items.len != 2) return error.InvalidSafetensors;
            const off0_i = switch (off_arr.items[0]) {
                .integer => |v| v,
                else => return error.InvalidSafetensors,
            };
            const off1_i = switch (off_arr.items[1]) {
                .integer => |v| v,
                else => return error.InvalidSafetensors,
            };
            if (off0_i < 0 or off1_i < off0_i) return error.InvalidSafetensors;
            const off0: usize = @intCast(off0_i);
            const off1: usize = @intCast(off1_i);
            if (off1 > payload_len) return error.InvalidSafetensors;

            const name_dup = try allocator.dupe(u8, name);
            errdefer allocator.free(name_dup);

            try list.append(allocator, .{
                .name = name_dup,
                .dtype = dtype,
                .shape = shape,
                .ndim = @intCast(shape_arr.items.len),
                .data_off_start = off0,
                .data_off_end = off1,
            });
            try name_map.put(name_dup, list.items.len - 1);
        }

        return .{
            .allocator = allocator,
            .mapped = null,
            .raw_slice = &.{},
            .payload_start = payload_start,
            .tensors = try list.toOwnedSlice(allocator),
            .name_map = name_map,
        };
    }

    pub fn deinit(self: *SafetensorsFile) void {
        self.name_map.deinit();
        for (self.tensors) |tm| self.allocator.free(tm.name);
        self.allocator.free(self.tensors);
        if (self.mapped) |m| {
            if (comptime is_linux) {
                _ = linux.munmap(@constCast(m.ptr), m.len);
            } else {
                const ptr: [*]align(4096) u8 = @ptrCast(@alignCast(@constCast(m.ptr)));
                if (comptime builtin.os.tag == .macos) {
                    const madv_dontneed: c_int = 4; // MADV_DONTNEED on Darwin
                    _ = std.c.madvise(@ptrCast(@alignCast(ptr)), m.len, madv_dontneed);
                }
                _ = std.c.munmap(@ptrCast(@alignCast(ptr)), m.len);
            }
        }
    }

    pub fn getTensor(self: *const SafetensorsFile, name: []const u8) ?*const TensorMeta {
        const idx = self.name_map.get(name) orelse return null;
        return &self.tensors[idx];
    }

    pub fn tensorBytes(self: *const SafetensorsFile, tm: *const TensorMeta) []const u8 {
        const s = self.payload_start + tm.data_off_start;
        const e = self.payload_start + tm.data_off_end;
        return self.raw_slice[s..e];
    }

    /// Hint the kernel to read a mmapped tensor range ahead in one batch.
    /// On network filesystems (NFS) page-fault-driven reads of a cold mapping
    /// arrive in small synchronous windows; MADV_WILLNEED queues readahead for
    /// the whole range so the following copy runs at link speed. No-op off Linux.
    pub fn adviseWillNeed(bytes: []const u8) void {
        if (comptime !is_linux) return;
        if (bytes.len == 0) return;
        const page: usize = std.heap.pageSize();
        const start = std.mem.alignBackward(usize, @intFromPtr(bytes.ptr), page);
        const end = std.mem.alignForward(usize, @intFromPtr(bytes.ptr) + bytes.len, page);
        _ = linux.madvise(@ptrFromInt(start), end - start, linux.MADV.WILLNEED);
    }

    pub fn countPrefix(self: *const SafetensorsFile, needle: []const u8) usize {
        var n: usize = 0;
        for (self.tensors) |tm| {
            if (std.mem.indexOf(u8, tm.name, needle) != null) n += 1;
        }
        return n;
    }
};

test "safetensors in-memory parse and zero-copy slice" {
    const allocator = std.testing.allocator;
    const hdr =
        \\{"__metadata__":{"quant_method":"hi2"},"layer.hi2v4_codes":{"dtype":"I32","shape":[3],"data_offsets":[0,12]},"layer.hi2v4_row_scale":{"dtype":"F16","shape":[2],"data_offsets":[12,16]},"layer.hi2v4_row_nbits":{"dtype":"U8","shape":[2],"data_offsets":[16,18]}}
    ;
    var buf = std.ArrayList(u8).empty;
    defer buf.deinit(allocator);

    var hdr_len_bytes: [8]u8 = undefined;
    std.mem.writeInt(u64, &hdr_len_bytes, hdr.len, .little);
    try buf.appendSlice(allocator, &hdr_len_bytes);
    try buf.appendSlice(allocator, hdr);

    const payload = [_]u8{
        1, 0, 0, 0, 2, 0, 0, 0, 3, 0, 0, 0, // 3x I32 codes
        0x00, 0x3c, 0x00, 0x40, // 2x F16 (1.0, 2.0)
        3, 4, // 2x U8 row_nbits
    };
    try buf.appendSlice(allocator, &payload);

    var st = try SafetensorsFile.fromSlice(allocator, buf.items);
    defer st.deinit();

    try std.testing.expectEqual(@as(usize, 3), st.tensors.len);
    try std.testing.expectEqual(@as(usize, 3), st.countPrefix("hi2v4_"));

    const codes = st.getTensor("layer.hi2v4_codes").?;
    try std.testing.expectEqual(DType.i32, codes.dtype);
    try std.testing.expectEqualSlices(usize, &.{3}, codes.shapeSlice());
    const cbytes = st.tensorBytes(codes);
    try std.testing.expectEqual(@as(usize, 12), cbytes.len);
    try std.testing.expectEqual(@as(u32, 2), std.mem.readInt(u32, cbytes[4..8], .little));

    const nb = st.getTensor("layer.hi2v4_row_nbits").?;
    try std.testing.expectEqual(DType.u8, nb.dtype);
    try std.testing.expectEqualSlices(u8, &.{ 3, 4 }, st.tensorBytes(nb));
}

test "F8_E4M3 dtype parses for HI4 group scales" {
    try std.testing.expectEqual(DType.f8_e4m3, try DType.fromStr("F8_E4M3"));
    try std.testing.expectEqual(@as(usize, 1), DType.f8_e4m3.byteSize());
    try std.testing.expectEqual(DType.f8_e8m0, try DType.fromStr("F8_E8M0"));
    try std.testing.expectEqual(DType.f8_e8m0, try DType.fromStr("F8_E8M0FNU"));
    try std.testing.expectEqual(@as(usize, 1), DType.f8_e8m0.byteSize());
}
