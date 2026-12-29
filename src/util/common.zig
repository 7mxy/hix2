const std = @import("std");
const builtin = @import("builtin");
const is_linux = builtin.os.tag == .linux;
const is_windows = builtin.os.tag == .windows;
const is_darwin = builtin.os.tag == .macos;
const linux = if (is_linux) std.os.linux else struct {};

pub const Fd = if (is_linux) std.os.linux.fd_t else std.posix.fd_t;
pub const INVALID_FD: Fd = if (is_windows) @ptrFromInt(std.math.maxInt(usize)) else -1;
pub const IoVec = if (is_windows) extern struct {
    base: [*]u8,
    len: usize,
} else std.posix.iovec;

pub const win32 = if (is_windows) struct {
    pub const HANDLE = *anyopaque;
    pub const DWORD = u32;
    pub const BOOL = i32;
    pub const LONG = i32;
    pub const LARGE_INTEGER = i64;
    pub const ULONG_PTR = usize;
    pub const SIZE_T = usize;
    pub const LPCWSTR = [*:0]const u16;
    pub const LPVOID = ?*anyopaque;
    pub const LPCVOID = ?*const anyopaque;

    pub const INVALID_HANDLE_VALUE: HANDLE = @ptrFromInt(std.math.maxInt(usize));
    pub const GENERIC_READ: DWORD = 0x80000000;
    pub const GENERIC_WRITE: DWORD = 0x40000000;
    pub const FILE_SHARE_READ: DWORD = 0x00000001;
    pub const FILE_SHARE_WRITE: DWORD = 0x00000002;
    pub const FILE_SHARE_DELETE: DWORD = 0x00000004;
    pub const FILE_SHARE_ALL: DWORD = FILE_SHARE_READ | FILE_SHARE_WRITE | FILE_SHARE_DELETE;

    pub const CREATE_NEW: DWORD = 1;
    pub const CREATE_ALWAYS: DWORD = 2;
    pub const OPEN_EXISTING: DWORD = 3;
    pub const OPEN_ALWAYS: DWORD = 4;
    pub const TRUNCATE_EXISTING: DWORD = 5;

    pub const FILE_ATTRIBUTE_NORMAL: DWORD = 0x00000080;
    pub const FILE_ATTRIBUTE_DIRECTORY: DWORD = 0x00000010;
    pub const FILE_ATTRIBUTE_REPARSE_POINT: DWORD = 0x00000400;
    pub const INVALID_FILE_ATTRIBUTES: DWORD = 0xFFFFFFFF;
    pub const FILE_FLAG_NO_BUFFERING: DWORD = 0x20000000;
    pub const FILE_FLAG_SEQUENTIAL_SCAN: DWORD = 0x08000000;
    pub const FILE_FLAG_RANDOM_ACCESS: DWORD = 0x10000000;
    pub const FILE_FLAG_BACKUP_SEMANTICS: DWORD = 0x02000000;
    pub const FILE_FLAG_OPEN_REPARSE_POINT: DWORD = 0x00200000;

    pub const PAGE_READONLY: DWORD = 0x02;
    pub const PAGE_READWRITE: DWORD = 0x04;
    pub const FILE_MAP_READ: DWORD = 0x0004;
    pub const FILE_MAP_WRITE: DWORD = 0x0002;
    pub const FILE_MAP_COPY: DWORD = 0x0001;

    pub const MOVEFILE_REPLACE_EXISTING: DWORD = 0x00000001;
    pub const MOVEFILE_WRITE_THROUGH: DWORD = 0x00000008;

    pub const LOCKFILE_EXCLUSIVE_LOCK: DWORD = 0x00000002;

    pub const ERROR_FILE_NOT_FOUND: DWORD = 2;
    pub const ERROR_PATH_NOT_FOUND: DWORD = 3;
    pub const ERROR_FILE_EXISTS: DWORD = 80;
    pub const ERROR_ALREADY_EXISTS: DWORD = 183;
    pub const ERROR_HANDLE_EOF: DWORD = 38;

    pub const FILE_BEGIN: DWORD = 0;
    pub const FILE_CURRENT: DWORD = 1;
    pub const FILE_END: DWORD = 2;

    pub const OVERLAPPED = extern struct {
        Internal: ULONG_PTR = 0,
        InternalHigh: ULONG_PTR = 0,
        Offset: DWORD = 0,
        OffsetHigh: DWORD = 0,
        hEvent: ?HANDLE = null,
    };

    pub extern "kernel32" fn GetLastError() callconv(.winapi) DWORD;
    pub extern "kernel32" fn GetCurrentProcessId() callconv(.winapi) DWORD;
    pub extern "kernel32" fn QueryPerformanceCounter(lpPerformanceCount: *LARGE_INTEGER) callconv(.winapi) BOOL;
    pub extern "kernel32" fn QueryPerformanceFrequency(lpFrequency: *LARGE_INTEGER) callconv(.winapi) BOOL;
    pub extern "kernel32" fn Sleep(dwMilliseconds: DWORD) callconv(.winapi) void;

    pub extern "kernel32" fn CreateFileW(
        lpFileName: LPCWSTR,
        dwDesiredAccess: DWORD,
        dwShareMode: DWORD,
        lpSecurityAttributes: LPVOID,
        dwCreationDisposition: DWORD,
        dwFlagsAndAttributes: DWORD,
        hTemplateFile: ?HANDLE,
    ) callconv(.winapi) HANDLE;
    pub extern "kernel32" fn CloseHandle(hObject: HANDLE) callconv(.winapi) BOOL;
    pub extern "kernel32" fn ReadFile(
        hFile: HANDLE,
        lpBuffer: [*]u8,
        nNumberOfBytesToRead: DWORD,
        lpNumberOfBytesRead: ?*DWORD,
        lpOverlapped: ?*OVERLAPPED,
    ) callconv(.winapi) BOOL;
    pub extern "kernel32" fn WriteFile(
        hFile: HANDLE,
        lpBuffer: [*]const u8,
        nNumberOfBytesToWrite: DWORD,
        lpNumberOfBytesWritten: ?*DWORD,
        lpOverlapped: ?*OVERLAPPED,
    ) callconv(.winapi) BOOL;
    pub extern "kernel32" fn SetFilePointerEx(
        hFile: HANDLE,
        liDistanceToMove: LARGE_INTEGER,
        lpNewFilePointer: ?*LARGE_INTEGER,
        dwMoveMethod: DWORD,
    ) callconv(.winapi) BOOL;
    pub extern "kernel32" fn GetFileSizeEx(hFile: HANDLE, lpFileSize: *LARGE_INTEGER) callconv(.winapi) BOOL;
    pub extern "kernel32" fn FlushFileBuffers(hFile: HANDLE) callconv(.winapi) BOOL;
    pub extern "kernel32" fn CreateDirectoryW(lpPathName: LPCWSTR, lpSecurityAttributes: LPVOID) callconv(.winapi) BOOL;
    pub extern "kernel32" fn RemoveDirectoryW(lpPathName: LPCWSTR) callconv(.winapi) BOOL;
    pub extern "kernel32" fn DeleteFileW(lpFileName: LPCWSTR) callconv(.winapi) BOOL;
    pub extern "kernel32" fn MoveFileExW(lpExistingFileName: LPCWSTR, lpNewFileName: LPCWSTR, dwFlags: DWORD) callconv(.winapi) BOOL;
    pub extern "kernel32" fn GetFileAttributesW(lpFileName: LPCWSTR) callconv(.winapi) DWORD;
    pub extern "kernel32" fn GetTempPathW(nBufferLength: DWORD, lpBuffer: [*]u16) callconv(.winapi) DWORD;
    pub extern "kernel32" fn LockFileEx(
        hFile: HANDLE,
        dwFlags: DWORD,
        dwReserved: DWORD,
        nNumberOfBytesToLockLow: DWORD,
        nNumberOfBytesToLockHigh: DWORD,
        lpOverlapped: *OVERLAPPED,
    ) callconv(.winapi) BOOL;
    pub extern "kernel32" fn UnlockFileEx(
        hFile: HANDLE,
        dwReserved: DWORD,
        nNumberOfBytesToUnlockLow: DWORD,
        nNumberOfBytesToUnlockHigh: DWORD,
        lpOverlapped: *OVERLAPPED,
    ) callconv(.winapi) BOOL;
    pub extern "kernel32" fn CreateFileMappingW(
        hFile: HANDLE,
        lpFileMappingAttributes: LPVOID,
        flProtect: DWORD,
        dwMaximumSizeHigh: DWORD,
        dwMaximumSizeLow: DWORD,
        lpName: ?LPCWSTR,
    ) callconv(.winapi) ?HANDLE;
    pub extern "kernel32" fn MapViewOfFile(
        hFileMappingObject: HANDLE,
        dwDesiredAccess: DWORD,
        dwFileOffsetHigh: DWORD,
        dwFileOffsetLow: DWORD,
        dwNumberOfBytesToMap: SIZE_T,
    ) callconv(.winapi) LPVOID;
    pub const FILETIME = extern struct {
        dwLowDateTime: DWORD,
        dwHighDateTime: DWORD,
    };

    pub const BY_HANDLE_FILE_INFORMATION = extern struct {
        dwFileAttributes: DWORD,
        ftCreationTime: FILETIME,
        ftLastAccessTime: FILETIME,
        ftLastWriteTime: FILETIME,
        dwVolumeSerialNumber: DWORD,
        nFileSizeHigh: DWORD,
        nFileSizeLow: DWORD,
        nNumberOfLinks: DWORD,
        nFileIndexHigh: DWORD,
        nFileIndexLow: DWORD,
    };

    pub extern "kernel32" fn GetFileInformationByHandle(
        hFile: HANDLE,
        lpFileInformation: *BY_HANDLE_FILE_INFORMATION,
    ) callconv(.winapi) BOOL;
    pub extern "kernel32" fn UnmapViewOfFile(lpBaseAddress: LPCVOID) callconv(.winapi) BOOL;

    pub const WPath = struct {
        buf: [1024]u16 = undefined,
        heap: ?[:0]u16 = null,

        pub fn initZ(path_z: [*:0]const u8) !WPath {
            return initSlice(std.mem.span(path_z));
        }

        pub fn initSlice(path: []const u8) !WPath {
            var self: WPath = .{};
            if (path.len < self.buf.len) {
                const n = std.unicode.utf8ToUtf16Le(self.buf[0 .. self.buf.len - 1], path) catch return error.InvalidUtf8;
                self.buf[n] = 0;
                return self;
            }
            const h = try std.unicode.utf8ToUtf16LeAllocZ(std.heap.c_allocator, path);
            self.heap = h;
            return self;
        }

        pub fn ptr(self: *const WPath) [*:0]const u16 {
            if (self.heap) |h| return h.ptr;
            return @ptrCast(&self.buf);
        }

        pub fn deinit(self: *WPath) void {
            if (self.heap) |h| {
                std.heap.c_allocator.free(h);
                self.heap = null;
            }
        }
    };

    var qpc_freq: std.atomic.Value(i64) = .init(0);

    pub fn monotonicNs() i128 {
        var freq = qpc_freq.load(.monotonic);
        if (freq == 0) {
            var f: LARGE_INTEGER = 0;
            _ = QueryPerformanceFrequency(&f);
            freq = if (f > 0) f else 1;
            qpc_freq.store(freq, .monotonic);
        }
        var cnt: LARGE_INTEGER = 0;
        _ = QueryPerformanceCounter(&cnt);
        return @divFloor(@as(i128, cnt) * 1_000_000_000, @as(i128, freq));
    }
} else struct {};

pub const MappedFile = struct {
    slice: []align(4096) const u8,
    mapping: if (is_windows) ?win32.HANDLE else void = if (is_windows) null else {},

    pub fn mapReadOnly(fd: Fd, size: usize) !MappedFile {
        if (comptime is_windows) {
            if (size == 0) return error.MmapFailed;
            const max_high: win32.DWORD = @intCast((@as(u64, size) >> 32) & 0xFFFF_FFFF);
            const max_low: win32.DWORD = @intCast(@as(u64, size) & 0xFFFF_FFFF);
            const h_map = win32.CreateFileMappingW(fd, null, win32.PAGE_READONLY, max_high, max_low, null) orelse return error.MmapFailed;
            const raw = win32.MapViewOfFile(h_map, win32.FILE_MAP_READ, 0, 0, size) orelse {
                _ = win32.CloseHandle(h_map);
                return error.MmapFailed;
            };
            const ptr: [*]align(4096) const u8 = @ptrCast(@alignCast(raw));
            return .{ .slice = ptr[0..size], .mapping = h_map };
        } else {
            return .{ .slice = try mmapReadPrivate(fd, size) };
        }
    }

    pub fn deinit(self: *MappedFile) void {
        if (comptime is_windows) {
            if (self.slice.len > 0) _ = win32.UnmapViewOfFile(self.slice.ptr);
            if (self.mapping) |h| _ = win32.CloseHandle(h);
            self.mapping = null;
        } else {
            if (self.slice.len > 0) munmapSlice(self.slice);
        }
        self.slice = &.{};
    }
};

pub fn nowNs() i128 {
    if (comptime is_linux) {
        var ts: linux.timespec = undefined;
        _ = linux.clock_gettime(.MONOTONIC, &ts);
        return @as(i128, ts.sec) * 1_000_000_000 + ts.nsec;
    } else if (comptime is_windows) {
        return win32.monotonicNs();
    } else {
        var ts: std.c.timespec = undefined;
        _ = std.c.clock_gettime(std.c.CLOCK.MONOTONIC, &ts);
        return @as(i128, ts.sec) * 1_000_000_000 + ts.nsec;
    }
}

pub fn nanosleepNs(ns: u64) void {
    if (comptime is_linux) {
        var ts = linux.timespec{ .sec = @intCast(ns / 1_000_000_000), .nsec = @intCast(ns % 1_000_000_000) };
        _ = linux.nanosleep(&ts, null);
    } else if (comptime is_windows) {
        const ms_u64 = (ns + 999_999) / 1_000_000;
        const ms: win32.DWORD = @intCast(@min(ms_u64, std.math.maxInt(win32.DWORD)));
        win32.Sleep(ms);
    } else {
        var ts = std.c.timespec{ .sec = @intCast(ns / 1_000_000_000), .nsec = @intCast(ns % 1_000_000_000) };
        _ = std.c.nanosleep(&ts, null);
    }
}

pub fn getPid() u32 {
    if (comptime is_linux) {
        return @intCast(linux.getpid());
    } else if (comptime is_windows) {
        return win32.GetCurrentProcessId();
    } else {
        return @intCast(std.c.getpid());
    }
}

pub const FutexMutex = if (is_linux) struct {
    state: std.atomic.Value(u32) = .init(0),

    pub fn lock(self: *FutexMutex) void {
        if (self.state.cmpxchgWeak(0, 1, .acquire, .monotonic) == null) return;
        while (true) {
            if (self.state.swap(2, .acquire) == 0) return;
            _ = linux.futex_4arg(&self.state.raw, .{ .cmd = .WAIT, .private = true }, 2, null);
        }
    }

    pub fn unlock(self: *FutexMutex) void {
        if (self.state.swap(0, .release) == 2) {
            _ = linux.futex_3arg(&self.state.raw, .{ .cmd = .WAKE, .private = true }, 1);
        }
    }
} else struct {
    mu: std.Io.Mutex = .init,

    pub fn lock(self: *FutexMutex) void {
        self.mu.lockUncancelable(std.Io.Threaded.global_single_threaded.io());
    }

    pub fn unlock(self: *FutexMutex) void {
        self.mu.unlock(std.Io.Threaded.global_single_threaded.io());
    }
};

pub const LockedAllocator = struct {
    child: std.mem.Allocator,
    mu: FutexMutex = .{},

    const vtable: std.mem.Allocator.VTable = .{
        .alloc = alloc,
        .resize = resize,
        .remap = remap,
        .free = free,
    };

    pub fn allocator(self: *LockedAllocator) std.mem.Allocator {
        return .{
            .ptr = self,
            .vtable = &vtable,
        };
    }

    fn fromCtx(ctx: *anyopaque) *LockedAllocator {
        return @ptrCast(@alignCast(ctx));
    }

    fn alloc(ctx: *anyopaque, len: usize, alignment: std.mem.Alignment, ret_addr: usize) ?[*]u8 {
        const self = fromCtx(ctx);
        self.mu.lock();
        defer self.mu.unlock();
        return self.child.vtable.alloc(self.child.ptr, len, alignment, ret_addr);
    }

    fn resize(ctx: *anyopaque, memory: []u8, alignment: std.mem.Alignment, new_len: usize, ret_addr: usize) bool {
        const self = fromCtx(ctx);
        self.mu.lock();
        defer self.mu.unlock();
        return self.child.vtable.resize(self.child.ptr, memory, alignment, new_len, ret_addr);
    }

    fn remap(ctx: *anyopaque, memory: []u8, alignment: std.mem.Alignment, new_len: usize, ret_addr: usize) ?[*]u8 {
        const self = fromCtx(ctx);
        self.mu.lock();
        defer self.mu.unlock();
        return self.child.vtable.remap(self.child.ptr, memory, alignment, new_len, ret_addr);
    }

    fn free(ctx: *anyopaque, memory: []u8, alignment: std.mem.Alignment, ret_addr: usize) void {
        const self = fromCtx(ctx);
        self.mu.lock();
        defer self.mu.unlock();
        self.child.vtable.free(self.child.ptr, memory, alignment, ret_addr);
    }
};

pub fn f16BitsToF32(b: u16) f32 {
    return @floatCast(@as(f16, @bitCast(b)));
}

pub fn f16BitsToF64(b: u16) f64 {
    return @floatCast(@as(f16, @bitCast(b)));
}

pub fn bf16BitsToF32(b: u16) f32 {
    return @bitCast(@as(u32, b) << 16);
}

pub fn bf16BitsToF64(b: u16) f64 {
    return @floatCast(bf16BitsToF32(b));
}

pub fn bf16BitsToF16Bits(b: u16) u16 {
    return @bitCast(@as(f16, @floatCast(bf16BitsToF32(b))));
}

pub fn bf16BytesToF16(allocator: std.mem.Allocator, src_bytes: []const u8) ![]u16 {
    if ((src_bytes.len & 1) != 0) return error.LengthMismatch;
    const n = src_bytes.len / 2;
    const out = try allocator.alloc(u16, n);
    for (0..n) |i| {
        const b = std.mem.readInt(u16, src_bytes[i * 2 ..][0..2], .little);
        out[i] = bf16BitsToF16Bits(b);
    }
    return out;
}

pub fn cosineSimilarityF32(a: []const f32, b: []const f32) f64 {
    var dot: f64 = 0.0;
    var na: f64 = 0.0;
    var nb: f64 = 0.0;
    for (a, b) |x, y| {
        const fx: f64 = @floatCast(x);
        const fy: f64 = @floatCast(y);
        dot += fx * fy;
        na += fx * fx;
        nb += fy * fy;
    }
    const denom = @sqrt(na) * @sqrt(nb);
    return if (denom > 0.0) (dot / denom) else 0.0;
}

pub fn cosineSimilarityBf16(a: []const u16, b: []const u16) f64 {
    var dot: f64 = 0.0;
    var na: f64 = 0.0;
    var nb: f64 = 0.0;
    for (a, b) |xb, yb| {
        const fx: f64 = bf16BitsToF64(xb);
        const fy: f64 = bf16BitsToF64(yb);
        dot += fx * fy;
        na += fx * fx;
        nb += fy * fy;
    }
    const denom = @sqrt(na) * @sqrt(nb);
    return if (denom > 0.0) (dot / denom) else 0.0;
}

pub fn rankInLogits(logits: []const f32, tok: u32) usize {
    if (tok >= logits.len) return logits.len + 1;
    const tv = logits[tok];
    var rank: usize = 1;
    for (logits) |v| {
        if (v > tv) rank += 1;
    }
    return rank;
}

pub fn alignUp(val: usize, alignment: usize) usize {
    return std.mem.alignForward(usize, val, alignment);
}

pub fn alignUpU64(val: u64, alignment: u64) u64 {
    return std.mem.alignForward(u64, val, alignment);
}

pub fn writeAllFd(fd: Fd, data: []const u8) !void {
    var off: usize = 0;
    while (off < data.len) {
        if (comptime is_linux) {
            const w = linux.write(fd, data[off..].ptr, data.len - off);
            const err = linux.errno(w);
            if (err != .SUCCESS) {
                if (err == .INTR or err == .AGAIN) continue;
                return error.WriteFailed;
            }
            if (w == 0) return error.WriteFailed;
            off += w;
        } else if (comptime is_windows) {
            const chunk: win32.DWORD = @intCast(@min(data.len - off, 0x4000_0000));
            var wrote: win32.DWORD = 0;
            if (win32.WriteFile(fd, data[off..].ptr, chunk, &wrote, null) == 0) return error.WriteFailed;
            if (wrote == 0) return error.WriteFailed;
            off += wrote;
        } else {
            const rc = std.c.write(fd, data[off..].ptr, data.len - off);
            if (rc < 0) {
                const err = std.c.errno(rc);
                if (err == .INTR or err == .AGAIN) continue;
                return error.WriteFailed;
            }
            if (rc == 0) return error.WriteFailed;
            off += @intCast(rc);
        }
    }
}

pub fn readExactFd(fd: Fd, dst: []u8) !void {
    var got: usize = 0;
    while (got < dst.len) {
        if (comptime is_linux) {
            const rc = linux.read(fd, dst[got..].ptr, dst.len - got);
            const err = linux.errno(rc);
            if (err == .INTR) continue;
            if (err != .SUCCESS) return error.ReadFailed;
            if (rc == 0) return error.UnexpectedEof;
            got += rc;
        } else if (comptime is_windows) {
            const chunk: win32.DWORD = @intCast(@min(dst.len - got, 0x4000_0000));
            var nread: win32.DWORD = 0;
            if (win32.ReadFile(fd, dst[got..].ptr, chunk, &nread, null) == 0) {
                if (win32.GetLastError() == win32.ERROR_HANDLE_EOF) return error.UnexpectedEof;
                return error.ReadFailed;
            }
            if (nread == 0) return error.UnexpectedEof;
            got += nread;
        } else {
            const rc = std.c.read(fd, dst[got..].ptr, dst.len - got);
            if (rc < 0) {
                if (std.c.errno(rc) == .INTR) continue;
                return error.ReadFailed;
            }
            if (rc == 0) return error.UnexpectedEof;
            got += @intCast(rc);
        }
    }
}

var tmp_dir_seq_counter: std.atomic.Value(u32) = std.atomic.Value(u32).init(0);

/// Returns a platform-native temporary directory without a trailing separator.
/// On Windows queries `GetTempPathW` (respecting `TMP`/`TEMP`/`USERPROFILE`).
pub fn tempDir(buf: []u8) []const u8 {
    if (comptime is_windows) {
        var wbuf: [512]u16 = undefined;
        const wlen = win32.GetTempPathW(@intCast(wbuf.len), &wbuf);
        if (wlen > 0 and wlen < wbuf.len) {
            const n = std.unicode.utf16LeToUtf8(buf, wbuf[0..wlen]) catch return ".";
            const trimmed = std.mem.trimEnd(u8, buf[0..n], "\\/");
            if (trimmed.len > 0) return trimmed;
        }
        inline for (.{ "TEMP", "TMP", "TMPDIR" }) |k| {
            if (std.c.getenv(k)) |raw| {
                const s = std.mem.trimEnd(u8, std.mem.span(raw), "\\/");
                if (s.len > 0 and s.len <= buf.len) {
                    @memcpy(buf[0..s.len], s);
                    return buf[0..s.len];
                }
            }
        }
        return ".";
    }
    if (std.c.getenv("TMPDIR")) |raw| {
        const s = std.mem.trimEnd(u8, std.mem.span(raw), "/");
        if (s.len > 0 and s.len <= buf.len) {
            @memcpy(buf[0..s.len], s);
            return buf[0..s.len];
        }
    }
    return "/tmp";
}

/// Normalizes a POSIX `/tmp` or `/tmp/...` prefix to the active Windows temp root.
pub fn normalizeTmpPrefix(allocator: std.mem.Allocator, prefix: []const u8) ![]u8 {
    if (comptime !is_windows) return allocator.dupe(u8, prefix);
    const is_exact_tmp = std.mem.eql(u8, prefix, "/tmp") or std.mem.eql(u8, prefix, "\\tmp");
    const has_tmp_slash = std.mem.startsWith(u8, prefix, "/tmp/") or std.mem.startsWith(u8, prefix, "\\tmp\\");
    if (!is_exact_tmp and !has_tmp_slash) {
        return allocator.dupe(u8, prefix);
    }
    var tbuf: [512]u8 = undefined;
    const base = tempDir(&tbuf);
    if (is_exact_tmp) return allocator.dupe(u8, base);
    const tail = prefix[5..];
    return std.fmt.allocPrint(allocator, "{s}\\{s}", .{ base, tail });
}

/// Creates any missing parent directory components for `path` (Windows helper).
pub fn ensureParentDirs(path: []const u8) void {
    if (comptime !is_windows) return;
    var i: usize = 0;
    // Skip drive prefix like `C:\`.
    if (path.len >= 3 and path[1] == ':' and (path[2] == '\\' or path[2] == '/')) {
        i = 3;
    } else if (path.len >= 2 and (path[0] == '\\' or path[0] == '/')) {
        i = 1;
    }
    while (i < path.len) : (i += 1) {
        if (path[i] == '\\' or path[i] == '/') {
            if (i == 0) continue;
            var wp = win32.WPath.initSlice(path[0..i]) catch return;
            defer wp.deinit();
            _ = win32.CreateDirectoryW(wp.ptr(), null);
        }
    }
}

pub fn createPrivateTmpDir(allocator: std.mem.Allocator, prefix: []const u8) ![]u8 {
    const pid = getPid();
    const norm_prefix = try normalizeTmpPrefix(allocator, prefix);
    defer allocator.free(norm_prefix);
    for (0..256) |_| {
        const seq = tmp_dir_seq_counter.fetchAdd(1, .monotonic);
        const dir_z = try std.fmt.allocPrintSentinel(allocator, "{s}_{d}_{d}", .{ norm_prefix, pid, seq }, 0);
        if (comptime is_linux) {
            const rc = linux.mkdir(dir_z.ptr, 0o700);
            const err = linux.errno(rc);
            if (err == .SUCCESS) {
                const out_dir = allocator.dupe(u8, dir_z) catch |e| {
                    _ = linux.rmdir(dir_z.ptr);
                    allocator.free(dir_z);
                    return e;
                };
                allocator.free(dir_z);
                return out_dir;
            }
            allocator.free(dir_z);
            if (err != .EXIST) return error.MkdirFailed;
        } else if (comptime is_windows) {
            ensureParentDirs(dir_z);
            var wp = win32.WPath.initZ(dir_z.ptr) catch {
                allocator.free(dir_z);
                return error.MkdirFailed;
            };
            defer wp.deinit();
            if (win32.CreateDirectoryW(wp.ptr(), null) != 0) {
                const out_dir = allocator.dupe(u8, dir_z) catch |e| {
                    _ = win32.RemoveDirectoryW(wp.ptr());
                    allocator.free(dir_z);
                    return e;
                };
                allocator.free(dir_z);
                return out_dir;
            }
            const err = win32.GetLastError();
            allocator.free(dir_z);
            if (err != win32.ERROR_ALREADY_EXISTS) return error.MkdirFailed;
        } else {
            const rc = std.c.mkdir(dir_z.ptr, 0o700);
            if (rc == 0) {
                const out_dir = allocator.dupe(u8, dir_z) catch |e| {
                    _ = std.c.rmdir(dir_z.ptr);
                    allocator.free(dir_z);
                    return e;
                };
                allocator.free(dir_z);
                return out_dir;
            }
            const err = std.c.errno(rc);
            allocator.free(dir_z);
            if (err != .EXIST) return error.MkdirFailed;
        }
    }
    return error.TooManyTmpRetries;
}

pub fn preadSomeFd(fd: Fd, dst: []u8, offset: u64) !usize {
    while (true) {
        if (comptime is_linux) {
            const rc = linux.pread(fd, dst.ptr, dst.len, @intCast(offset));
            const err = linux.errno(rc);
            if (err == .INTR) continue;
            if (err != .SUCCESS) return error.ReadFailed;
            return @intCast(rc);
        } else if (comptime is_windows) {
            if (dst.len == 0) return 0;
            const chunk: win32.DWORD = @intCast(@min(dst.len, 0x4000_0000));
            var ov: win32.OVERLAPPED = .{
                .Offset = @intCast(offset & 0xFFFF_FFFF),
                .OffsetHigh = @intCast((offset >> 32) & 0xFFFF_FFFF),
            };
            var nread: win32.DWORD = 0;
            if (win32.ReadFile(fd, dst.ptr, chunk, &nread, &ov) == 0) {
                if (win32.GetLastError() == win32.ERROR_HANDLE_EOF) return 0;
                return error.ReadFailed;
            }
            return @intCast(nread);
        } else {
            const rc = std.c.pread(fd, dst.ptr, dst.len, @intCast(offset));
            if (rc < 0) {
                if (std.c.errno(rc) == .INTR) continue;
                return error.ReadFailed;
            }
            return @intCast(rc);
        }
    }
}

pub fn preadExactFd(fd: Fd, dst: []u8, offset: u64) !void {
    var off: usize = 0;
    while (off < dst.len) {
        if (comptime is_linux) {
            const rc = linux.pread(fd, dst[off..].ptr, dst.len - off, @intCast(offset + off));
            const err = linux.errno(rc);
            if (err == .INTR) continue;
            if (err != .SUCCESS) return error.ReadFailed;
            const n: usize = rc;
            if (n == 0) return error.UnexpectedEof;
            off += n;
        } else if (comptime is_windows) {
            const n = try preadSomeFd(fd, dst[off..], offset + off);
            if (n == 0) return error.UnexpectedEof;
            off += n;
        } else {
            const rc = std.c.pread(fd, dst[off..].ptr, dst.len - off, @intCast(offset + off));
            if (rc < 0) {
                if (std.c.errno(rc) == .INTR) continue;
                return error.ReadFailed;
            }
            const n: usize = @intCast(rc);
            if (n == 0) return error.UnexpectedEof;
            off += n;
        }
    }
}

pub fn pwriteExactFd(fd: Fd, src: []const u8, offset: u64) !void {
    var off: usize = 0;
    while (off < src.len) {
        if (comptime is_linux) {
            const rc = linux.pwrite(fd, src[off..].ptr, src.len - off, @intCast(offset + off));
            const err = linux.errno(rc);
            if (err == .INTR) continue;
            if (err != .SUCCESS) return error.WriteFailed;
            const n: usize = rc;
            if (n == 0) return error.WriteFailed;
            off += n;
        } else if (comptime is_windows) {
            const chunk: win32.DWORD = @intCast(@min(src.len - off, 0x4000_0000));
            const pos = offset + off;
            var ov: win32.OVERLAPPED = .{
                .Offset = @intCast(pos & 0xFFFF_FFFF),
                .OffsetHigh = @intCast((pos >> 32) & 0xFFFF_FFFF),
            };
            var wrote: win32.DWORD = 0;
            if (win32.WriteFile(fd, src[off..].ptr, chunk, &wrote, &ov) == 0) return error.WriteFailed;
            if (wrote == 0) return error.WriteFailed;
            off += wrote;
        } else {
            const rc = std.c.pwrite(fd, src[off..].ptr, src.len - off, @intCast(offset + off));
            if (rc < 0) {
                if (std.c.errno(rc) == .INTR) continue;
                return error.WriteFailed;
            }
            const n: usize = @intCast(rc);
            if (n == 0) return error.WriteFailed;
            off += n;
        }
    }
}

pub const OpenMode = enum { read, write_trunc, write_excl, rdwr_creat, rdwr_creat_trunc, rdwr_creat_append, rdwr_creat_excl_nofollow, rdonly_creat_excl };

pub fn openFd(path_z: [*:0]const u8, mode: OpenMode, perm: u32) !Fd {
    if (comptime is_linux) {
        const flags: linux.O = switch (mode) {
            .read => .{ .ACCMODE = .RDONLY, .CLOEXEC = true },
            .write_trunc => .{ .ACCMODE = .WRONLY, .CREAT = true, .TRUNC = true, .CLOEXEC = true },
            .write_excl => .{ .ACCMODE = .WRONLY, .CREAT = true, .EXCL = true, .CLOEXEC = true },
            .rdwr_creat => .{ .ACCMODE = .RDWR, .CREAT = true, .CLOEXEC = true },
            .rdwr_creat_trunc => .{ .ACCMODE = .RDWR, .CREAT = true, .TRUNC = true, .CLOEXEC = true },
            .rdwr_creat_append => .{ .ACCMODE = .RDWR, .CREAT = true, .APPEND = true, .CLOEXEC = true },
            .rdwr_creat_excl_nofollow => .{ .ACCMODE = .RDWR, .CREAT = true, .EXCL = true, .NOFOLLOW = true, .CLOEXEC = true },
            .rdonly_creat_excl => .{ .ACCMODE = .RDONLY, .CREAT = true, .EXCL = true, .CLOEXEC = true },
        };
        const rc = linux.open(path_z, flags, @intCast(perm));
        const err = linux.errno(rc);
        if (err != .SUCCESS) {
            if (mode == .write_excl and err == .EXIST) return error.PathAlreadyExists;
            return error.OpenFailed;
        }
        return @intCast(rc);
    } else if (comptime is_windows) {
        var wp = win32.WPath.initZ(path_z) catch return error.OpenFailed;
        defer wp.deinit();
        const access: win32.DWORD = switch (mode) {
            .read, .rdonly_creat_excl => win32.GENERIC_READ,
            .write_trunc, .write_excl => win32.GENERIC_WRITE,
            .rdwr_creat, .rdwr_creat_trunc, .rdwr_creat_append, .rdwr_creat_excl_nofollow => win32.GENERIC_READ | win32.GENERIC_WRITE,
        };
        const disp: win32.DWORD = switch (mode) {
            .read => win32.OPEN_EXISTING,
            .write_trunc, .rdwr_creat_trunc => win32.CREATE_ALWAYS,
            .write_excl, .rdwr_creat_excl_nofollow, .rdonly_creat_excl => win32.CREATE_NEW,
            .rdwr_creat, .rdwr_creat_append => win32.OPEN_ALWAYS,
        };
        const h = win32.CreateFileW(wp.ptr(), access, win32.FILE_SHARE_ALL, null, disp, win32.FILE_ATTRIBUTE_NORMAL, null);
        if (h == win32.INVALID_HANDLE_VALUE) {
            const err = win32.GetLastError();
            if (mode == .write_excl and (err == win32.ERROR_FILE_EXISTS or err == win32.ERROR_ALREADY_EXISTS)) {
                return error.PathAlreadyExists;
            }
            return error.OpenFailed;
        }
        if (mode == .rdwr_creat_append) {
            _ = win32.SetFilePointerEx(h, 0, null, win32.FILE_END);
        }
        return h;
    } else {
        const flags: std.c.O = switch (mode) {
            .read => .{ .ACCMODE = .RDONLY, .CLOEXEC = true },
            .write_trunc => .{ .ACCMODE = .WRONLY, .CREAT = true, .TRUNC = true, .CLOEXEC = true },
            .write_excl => .{ .ACCMODE = .WRONLY, .CREAT = true, .EXCL = true, .CLOEXEC = true },
            .rdwr_creat => .{ .ACCMODE = .RDWR, .CREAT = true, .CLOEXEC = true },
            .rdwr_creat_trunc => .{ .ACCMODE = .RDWR, .CREAT = true, .TRUNC = true, .CLOEXEC = true },
            .rdwr_creat_append => .{ .ACCMODE = .RDWR, .CREAT = true, .APPEND = true, .CLOEXEC = true },
            .rdwr_creat_excl_nofollow => .{ .ACCMODE = .RDWR, .CREAT = true, .EXCL = true, .NOFOLLOW = true, .CLOEXEC = true },
            .rdonly_creat_excl => .{ .ACCMODE = .RDONLY, .CREAT = true, .EXCL = true, .CLOEXEC = true },
        };
        const rc = std.c.open(path_z, flags, @as(std.c.mode_t, @intCast(perm)));
        if (rc < 0) {
            const err = std.c.errno(rc);
            if (mode == .write_excl and err == .EXIST) return error.PathAlreadyExists;
            return error.OpenFailed;
        }
        return @intCast(rc);
    }
}

/// Opens an existing file read-only without following symlinks / Windows reparse points.
pub fn openReadNoFollowFd(path_z: [*:0]const u8) !Fd {
    if (comptime is_linux) {
        const rc = linux.open(path_z, .{ .ACCMODE = .RDONLY, .NOFOLLOW = true, .CLOEXEC = true }, 0);
        if (linux.errno(rc) != .SUCCESS) return error.OpenFailed;
        return @intCast(rc);
    } else if (comptime is_windows) {
        var wp = win32.WPath.initZ(path_z) catch return error.OpenFailed;
        defer wp.deinit();
        const h = win32.CreateFileW(
            wp.ptr(),
            win32.GENERIC_READ,
            win32.FILE_SHARE_ALL,
            null,
            win32.OPEN_EXISTING,
            win32.FILE_ATTRIBUTE_NORMAL | win32.FILE_FLAG_OPEN_REPARSE_POINT,
            null,
        );
        if (h == win32.INVALID_HANDLE_VALUE) return error.OpenFailed;
        var info: win32.BY_HANDLE_FILE_INFORMATION = undefined;
        if (win32.GetFileInformationByHandle(h, &info) == 0 or
            (info.dwFileAttributes & win32.FILE_ATTRIBUTE_REPARSE_POINT) != 0)
        {
            _ = win32.CloseHandle(h);
            return error.OpenFailed;
        }
        return h;
    } else {
        const rc = std.c.open(path_z, .{ .ACCMODE = .RDONLY, .NOFOLLOW = true, .CLOEXEC = true }, @as(std.c.mode_t, 0));
        if (rc < 0) return error.OpenFailed;
        return @intCast(rc);
    }
}

pub fn closeFd(fd: Fd) void {
    if (comptime is_linux) {
        _ = linux.close(fd);
    } else if (comptime is_windows) {
        if (fd != INVALID_FD) _ = win32.CloseHandle(fd);
    } else {
        _ = std.c.close(fd);
    }
}

pub fn fsyncFd(fd: Fd) !void {
    if (comptime is_linux) {
        if (linux.errno(linux.fsync(fd)) != .SUCCESS) return error.WriteFailed;
    } else if (comptime is_windows) {
        if (win32.FlushFileBuffers(fd) == 0) return error.WriteFailed;
    } else {
        if (std.c.fsync(fd) != 0) return error.WriteFailed;
    }
}

pub fn lseekSet(fd: Fd, offset: u64) !void {
    if (comptime is_linux) {
        if (linux.errno(linux.lseek(fd, @intCast(offset), linux.SEEK.SET)) != .SUCCESS) return error.SeekFailed;
    } else if (comptime is_windows) {
        if (win32.SetFilePointerEx(fd, @intCast(offset), null, win32.FILE_BEGIN) == 0) return error.SeekFailed;
    } else {
        if (std.c.lseek(fd, @intCast(offset), std.c.SEEK.SET) < 0) return error.SeekFailed;
    }
}

pub fn lseekEnd(fd: Fd) !u64 {
    if (comptime is_linux) {
        const rc = linux.lseek(fd, 0, linux.SEEK.END);
        if (linux.errno(rc) != .SUCCESS) return error.SeekFailed;
        return @intCast(rc);
    } else if (comptime is_windows) {
        var sz: win32.LARGE_INTEGER = 0;
        if (win32.GetFileSizeEx(fd, &sz) == 0 or sz < 0) return error.SeekFailed;
        return @intCast(sz);
    } else {
        const rc = std.c.lseek(fd, 0, std.c.SEEK.END);
        if (rc < 0) return error.SeekFailed;
        return @intCast(rc);
    }
}

pub fn mmapReadPrivate(fd: Fd, size: usize) ![]align(std.heap.page_size_min) const u8 {
    if (comptime is_linux) {
        const rc = linux.mmap(null, size, .{ .READ = true }, .{ .TYPE = .PRIVATE }, fd, 0);
        if (linux.errno(rc) != .SUCCESS) return error.MmapFailed;
        const ptr: [*]align(std.heap.page_size_min) const u8 = @ptrFromInt(rc);
        return ptr[0..size];
    } else if (comptime is_windows) {
        // Prefer MappedFile on Windows so the mapping handle is cleanly released.
        const max_high: win32.DWORD = @intCast((@as(u64, size) >> 32) & 0xFFFF_FFFF);
        const max_low: win32.DWORD = @intCast(@as(u64, size) & 0xFFFF_FFFF);
        const h_map = win32.CreateFileMappingW(fd, null, win32.PAGE_READONLY, max_high, max_low, null) orelse return error.MmapFailed;
        defer _ = win32.CloseHandle(h_map);
        const raw = win32.MapViewOfFile(h_map, win32.FILE_MAP_READ, 0, 0, size) orelse return error.MmapFailed;
        const ptr: [*]align(std.heap.page_size_min) const u8 = @ptrCast(@alignCast(raw));
        return ptr[0..size];
    } else {
        const res = std.c.mmap(null, size, .{ .READ = true }, .{ .TYPE = .PRIVATE }, fd, 0);
        if (res == std.c.MAP_FAILED) return error.MmapFailed;
        const ptr: [*]align(std.heap.page_size_min) const u8 = @ptrCast(@alignCast(res));
        return ptr[0..size];
    }
}

pub fn munmapSlice(slice: []align(4096) const u8) void {
    if (comptime is_linux) {
        _ = linux.munmap(@ptrFromInt(@intFromPtr(slice.ptr)), slice.len);
    } else if (comptime is_windows) {
        if (slice.len > 0) _ = win32.UnmapViewOfFile(slice.ptr);
    } else {
        _ = std.c.munmap(@ptrCast(@alignCast(@constCast(slice.ptr))), slice.len);
    }
}

pub fn unlinkZ(path_z: [*:0]const u8) void {
    if (comptime is_linux) {
        _ = linux.unlink(path_z);
    } else if (comptime is_windows) {
        var wp = win32.WPath.initZ(path_z) catch return;
        defer wp.deinit();
        _ = win32.DeleteFileW(wp.ptr());
    } else {
        _ = std.c.unlink(path_z);
    }
}

pub fn renameZ(old_z: [*:0]const u8, new_z: [*:0]const u8) !void {
    if (comptime is_linux) {
        if (linux.errno(linux.rename(old_z, new_z)) != .SUCCESS) return error.RenameFailed;
    } else if (comptime is_windows) {
        var wo = win32.WPath.initZ(old_z) catch return error.RenameFailed;
        defer wo.deinit();
        var wn = win32.WPath.initZ(new_z) catch return error.RenameFailed;
        defer wn.deinit();
        if (win32.MoveFileExW(wo.ptr(), wn.ptr(), win32.MOVEFILE_REPLACE_EXISTING) == 0) return error.RenameFailed;
    } else {
        if (std.c.rename(old_z, new_z) != 0) return error.RenameFailed;
    }
}

pub fn renameNoReplaceZ(old_z: [*:0]const u8, new_z: [*:0]const u8) error{ FileAlreadyExists, RenameFailed }!void {
    if (comptime is_linux) {
        const at_fdcwd: linux.fd_t = -100;
        const e = linux.errno(linux.renameat2(at_fdcwd, old_z, at_fdcwd, new_z, .{ .NOREPLACE = true }));
        if (e == .SUCCESS) return;
        if (e == .EXIST) return error.FileAlreadyExists;
        return error.RenameFailed;
    } else if (comptime is_windows) {
        var wo = win32.WPath.initZ(old_z) catch return error.RenameFailed;
        defer wo.deinit();
        var wn = win32.WPath.initZ(new_z) catch return error.RenameFailed;
        defer wn.deinit();
        if (win32.MoveFileExW(wo.ptr(), wn.ptr(), 0) != 0) return;
        const err = win32.GetLastError();
        if (err == win32.ERROR_ALREADY_EXISTS or err == win32.ERROR_FILE_EXISTS) return error.FileAlreadyExists;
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

pub fn rmdirZ(path_z: [*:0]const u8) void {
    if (comptime is_linux) {
        _ = linux.rmdir(path_z);
    } else if (comptime is_windows) {
        var wp = win32.WPath.initZ(path_z) catch return;
        defer wp.deinit();
        _ = win32.RemoveDirectoryW(wp.ptr());
    } else {
        _ = std.c.rmdir(path_z);
    }
}

pub fn accessExistsZ(path_z: [*:0]const u8) bool {
    if (comptime is_linux) {
        return linux.errno(linux.access(path_z, 0)) == .SUCCESS;
    } else if (comptime is_windows) {
        var wp = win32.WPath.initZ(path_z) catch return false;
        defer wp.deinit();
        return win32.GetFileAttributesW(wp.ptr()) != win32.INVALID_FILE_ATTRIBUTES;
    } else {
        return std.c.access(path_z, 0) == 0;
    }
}

pub fn flockEx(fd: Fd) !void {
    const LOCK_EX: c_int = 2;
    while (true) {
        if (comptime is_linux) {
            const frc = linux.syscall2(.flock, @as(usize, @bitCast(@as(isize, fd))), LOCK_EX);
            const ferr = linux.errno(frc);
            if (ferr == .SUCCESS) return;
            if (ferr == .INTR) continue;
            return error.LockFailed;
        } else if (comptime is_windows) {
            var ov: win32.OVERLAPPED = .{};
            if (win32.LockFileEx(fd, win32.LOCKFILE_EXCLUSIVE_LOCK, 0, 0xFFFF_FFFF, 0xFFFF_FFFF, &ov) == 0) {
                return error.LockFailed;
            }
            return;
        } else {
            const rc = std.c.flock(fd, LOCK_EX);
            if (rc == 0) return;
            if (std.c.errno(rc) == .INTR) continue;
            return error.LockFailed;
        }
    }
}

pub fn flockUn(fd: Fd) void {
    const LOCK_UN: c_int = 8;
    if (comptime is_linux) {
        _ = linux.syscall2(.flock, @as(usize, @bitCast(@as(isize, fd))), LOCK_UN);
    } else if (comptime is_windows) {
        var ov: win32.OVERLAPPED = .{};
        _ = win32.UnlockFileEx(fd, 0, 0xFFFF_FFFF, 0xFFFF_FFFF, &ov);
    } else {
        _ = std.c.flock(fd, LOCK_UN);
    }
}

pub fn readFileMalloc(allocator: std.mem.Allocator, path: []const u8, max_bytes: usize) ![]u8 {
    const path_z = try allocator.allocSentinel(u8, path.len, 0);
    defer allocator.free(path_z);
    @memcpy(path_z, path);

    const fd = try openFd(path_z.ptr, .read, 0);
    defer closeFd(fd);

    const file_size_u64 = try lseekEnd(fd);
    const file_size: usize = @intCast(file_size_u64);
    if (file_size > max_bytes) return error.FileTooBig;

    const out = try allocator.alloc(u8, file_size);
    errdefer allocator.free(out);
    try preadExactFd(fd, out, 0);
    return out;
}

pub fn roundF16(v: f64) f64 {
    const h: f16 = @floatCast(v);
    return @floatCast(h);
}

pub fn f32ToF16Bits(v: f32) u16 {
    return @bitCast(@as(f16, @floatCast(v)));
}

pub fn roundF16F32(v: f32) f32 {
    const h: f16 = @floatCast(v);
    return @floatCast(h);
}

pub fn f64ToF16Bits(v: f64) u16 {
    return @bitCast(@as(f16, @floatCast(v)));
}

pub const SPLITMIX_GAMMA: u64 = 0x9E37_79B9_7F4A_7C15;
pub const SPLITMIX_M1: u64 = 0xBF58_476D_1CE4_E5B9;
pub const SPLITMIX_M2: u64 = 0x94D0_49BB_1331_11EB;

pub fn splitmix64Mix(z_in: u64) u64 {
    var v = z_in;
    v = (v ^ (v >> 30)) *% SPLITMIX_M1;
    v = (v ^ (v >> 27)) *% SPLITMIX_M2;
    return v ^ (v >> 31);
}

pub fn splitmix64(v_in: u64) u64 {
    return splitmix64Mix(v_in +% SPLITMIX_GAMMA);
}

pub fn argmaxF32(logits: []const f32) u32 {
    var best_v: f32 = -std.math.inf(f32);
    var best_i: u32 = 0;
    for (logits, 0..) |v, idx| {
        if (!std.math.isNan(v) and v > best_v) {
            best_v = v;
            best_i = @intCast(idx);
        }
    }
    return best_i;
}

pub const ErrorStats = struct {
    max_abs: f64,
    rel_l2: f64,
    ref_max_abs: f64 = 0.0,

    pub fn exceedsRel(self: ErrorStats, max_rel: f64) bool {
        return !(self.rel_l2 <= max_rel) or !std.math.isFinite(self.max_abs);
    }

    pub fn exceedsAbs(self: ErrorStats, max_abs_tol: f64) bool {
        return !(self.max_abs <= max_abs_tol) or !std.math.isFinite(self.rel_l2);
    }
};

fn compareWithConv(
    comptime TGot: type,
    comptime TRef: type,
    got: []const TGot,
    ref: []const TRef,
    comptime toF64Got: fn (TGot) f64,
    comptime toF64Ref: fn (TRef) f64,
) ErrorStats {
    var max_err: f64 = 0.0;
    var diff_sq: f64 = 0.0;
    var ref_sq: f64 = 0.0;
    var ref_max: f64 = 0.0;
    for (got, ref) |gv, rv| {
        const g = toF64Got(gv);
        const r = toF64Ref(rv);
        const d = @abs(g - r);
        if (d > max_err) max_err = d;
        if (@abs(r) > ref_max) ref_max = @abs(r);
        diff_sq += d * d;
        ref_sq += r * r;
    }
    return .{
        .max_abs = max_err,
        .rel_l2 = if (ref_sq > 0.0) @sqrt(diff_sq / ref_sq) else @sqrt(diff_sq),
        .ref_max_abs = ref_max,
    };
}

fn idF64(v: f64) f64 {
    return v;
}

fn f32ToF64(v: f32) f64 {
    return @floatCast(v);
}

pub fn compareF32(got: []const f32, ref: []const f32) ErrorStats {
    return compareWithConv(f32, f32, got, ref, f32ToF64, f32ToF64);
}

pub fn compareF16(got: []const u16, ref: []const u16) ErrorStats {
    return compareWithConv(u16, u16, got, ref, f16BitsToF64, f16BitsToF64);
}

pub fn compareBf16(got: []const u16, ref: []const u16) ErrorStats {
    return compareWithConv(u16, u16, got, ref, bf16BitsToF64, bf16BitsToF64);
}

pub fn compareF16VsF64(got: []const u16, ref: []const f64) ErrorStats {
    return compareWithConv(u16, f64, got, ref, f16BitsToF64, idF64);
}

pub fn compareF32VsF64(got: []const f32, ref: []const f64) ErrorStats {
    return compareWithConv(f32, f64, got, ref, f32ToF64, idF64);
}

/// Deterministic xorshift32 for synthetic test data.
pub fn xs32(state: *u32) u32 {
    var s = state.*;
    if (s == 0) s = 1;
    s ^= s << 13;
    s ^= s >> 17;
    s ^= s << 5;
    state.* = s;
    return s;
}

pub fn fillDetF16(buf: []u16, seed: u32, scale: f64) void {
    var s = seed;
    for (buf) |*v| {
        const r = @as(i32, @intCast(xs32(&s) % 199)) - 99;
        v.* = @bitCast(@as(f16, @floatCast(@as(f64, @floatFromInt(r)) * scale)));
    }
}

pub fn fillSmallF16(buf: []u16, seed: u32, bias: f64, scale: f64) void {
    var s = seed;
    for (buf) |*v| {
        const r = @as(i32, @intCast(xs32(&s) % 101)) - 50;
        v.* = @bitCast(@as(f16, @floatCast(bias + @as(f64, @floatFromInt(r)) * scale)));
    }
}

test "common error stats, splitmix64, and argmaxF32" {
    const a = [_]f32{ 1.0, 2.0, -3.5 };
    const b = [_]f32{ 1.0, 2.5, -3.5 };
    const st = compareF32(&a, &b);
    try std.testing.expectApproxEqAbs(@as(f64, 0.5), st.max_abs, 1e-12);
    try std.testing.expectEqual(@as(u32, 1), argmaxF32(&b));
    const h = f64ToF16Bits(1.5);
    try std.testing.expectApproxEqAbs(@as(f64, 1.5), f16BitsToF64(h), 1e-6);
    try std.testing.expect(splitmix64(0) != splitmix64(1));
}

pub const WmmaMode = enum(u8) {
    auto = 0,
    on = 1,
    off = 2,
};

pub fn parseWmmaMode(s: []const u8) ?WmmaMode {
    if (std.ascii.eqlIgnoreCase(s, "auto")) return .auto;
    if (std.ascii.eqlIgnoreCase(s, "on") or std.mem.eql(u8, s, "1") or std.ascii.eqlIgnoreCase(s, "true")) return .on;
    if (std.ascii.eqlIgnoreCase(s, "off") or std.mem.eql(u8, s, "0") or std.ascii.eqlIgnoreCase(s, "false")) return .off;
    return null;
}

test "WmmaMode parser handles auto|on|off|1|0" {
    try std.testing.expectEqual(@as(?WmmaMode, .auto), parseWmmaMode("auto"));
    try std.testing.expectEqual(@as(?WmmaMode, .on), parseWmmaMode("on"));
    try std.testing.expectEqual(@as(?WmmaMode, .on), parseWmmaMode("1"));
    try std.testing.expectEqual(@as(?WmmaMode, .off), parseWmmaMode("off"));
    try std.testing.expectEqual(@as(?WmmaMode, .off), parseWmmaMode("0"));
    try std.testing.expectEqual(@as(?WmmaMode, null), parseWmmaMode("invalid"));
}

test "LockedAllocator serializes multi-threaded allocations without leaks" {
    var locked = LockedAllocator{ .child = std.testing.allocator };
    const ts_alloc = locked.allocator();
    const Worker = struct {
        fn run(a: std.mem.Allocator) void {
            for (0..64) |i| {
                const buf = a.alloc(u8, 64 + (i % 13) * 16) catch unreachable;
                @memset(buf, @intCast(i & 0xff));
                a.free(buf);
            }
        }
    };
    var thrs: [4]std.Thread = undefined;
    for (0..thrs.len) |i| {
        thrs[i] = try std.Thread.spawn(.{}, Worker.run, .{ts_alloc});
    }
    for (thrs) |t| t.join();
}
