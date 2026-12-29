//! Capacity for the packed Engram row cache, evaluated only at table open.
const std = @import("std");
const builtin = @import("builtin");

pub const small = 131_072;
pub const large = 1_048_576;
const gib = 1 << 30;
const threshold = 192 * gib;

pub fn defaultBuckets() usize {
    return forRam(detectRam());
}

fn forRam(bytes: u64) usize {
    return if (bytes >= threshold) large else small;
}

fn detectRam() u64 {
    if (comptime builtin.os.tag != .linux and builtin.os.tag != .macos) return 0;
    const bytes = std.process.totalSystemMemory() catch return 0;
    if (comptime builtin.os.tag == .macos) return bytes;
    if (bytes < threshold) return bytes;
    var buf: [8192]u8 = undefined;
    const membership = readFile("/proc/self/cgroup", &buf) orelse return 0;
    return constrained(bytes, membership, readFile);
}

// Procfs and cgroup files need not have a meaningful stat size. Reject
// partial reads so a truncated path or memory limit cannot enable a big cache.
fn readFile(path: [:0]const u8, buf: []u8) ?[]const u8 {
    const linux = std.os.linux;
    const fd = linux.open(path.ptr, .{ .ACCMODE = .RDONLY, .CLOEXEC = true }, 0);
    if (linux.errno(fd) != .SUCCESS) return null;
    defer _ = linux.close(@intCast(fd));
    var used: usize = 0;
    while (used < buf.len) {
        const n = linux.read(@intCast(fd), buf[used..].ptr, buf.len - used);
        switch (linux.errno(n)) {
            .INTR => continue,
            .SUCCESS => if (n == 0) return buf[0..used],
            else => return null,
        }
        used += n;
    }
    return null;
}

const Group = struct { path: []const u8, legacy: bool };

fn memoryGroup(membership: []const u8) ?Group {
    var unified: ?Group = null;
    var lines = std.mem.tokenizeScalar(u8, membership, '\n');
    while (lines.next()) |line| {
        var fields = std.mem.splitScalar(u8, line, ':');
        const id = fields.first();
        const names = fields.next() orelse return null;
        const path = fields.rest();
        if (std.mem.eql(u8, id, "0") and names.len == 0) unified = .{ .path = path, .legacy = false };
        // A hybrid system may still have its memory controller on v1.
        var controllers = std.mem.tokenizeScalar(u8, names, ',');
        while (controllers.next()) |name| {
            if (std.mem.eql(u8, name, "memory")) return .{ .path = path, .legacy = true };
        }
    }
    return unified;
}

fn constrained(physical: u64, membership: []const u8, comptime read: anytype) u64 {
    const group = memoryGroup(membership) orelse return 0;
    var path = group.path;
    if (path.len == 0 or path[0] != '/') return 0;
    var parts = std.mem.tokenizeScalar(u8, path, '/');
    while (parts.next()) |part| {
        if (std.mem.eql(u8, part, "..") or std.mem.eql(u8, part, ".")) return 0;
    }
    const mount = if (group.legacy) "/sys/fs/cgroup/memory" else "/sys/fs/cgroup";
    const file = if (group.legacy) "/memory.limit_in_bytes" else "/memory.max";
    var limit = physical;
    // A leaf with memory.max=max can inherit a smaller parent ceiling.
    while (true) {
        const root = path.len == 1;
        var name: [4096]u8 = undefined;
        const full = std.fmt.bufPrintSentinel(&name, "{s}{s}{s}", .{ mount, if (root) "" else path, file }, 0) catch return 0;
        var buf: [64]u8 = undefined;
        const raw = read(full, &buf) orelse {
            // The real cgroup2 root has no memory.max. A namespace root
            // backed by a non-root group can have one, so try it first.
            if (root and !group.legacy and read("/sys/fs/cgroup/cgroup.type", &buf) == null and
                read("/sys/fs/cgroup/cgroup.subtree_control", &buf) != null) return limit;
            return 0;
        };
        const value = std.mem.trim(u8, raw, " \n\t");
        if (group.legacy or !std.mem.eql(u8, value, "max")) {
            limit = @min(limit, std.fmt.parseInt(u64, value, 10) catch return 0);
        }
        if (root or limit < threshold) return limit;
        path = std.fs.path.dirnamePosix(path) orelse return 0;
    }
}

test "deepseek41 Engram cache selects capacity at 192 GiB" {
    try std.testing.expectEqual(small, forRam(0));
    try std.testing.expectEqual(small, forRam(threshold - 1));
    try std.testing.expectEqual(large, forRam(threshold));
    try std.testing.expectEqual(large, forRam(256 * gib));
}

test "deepseek41 Engram cache observes inherited and namespaced Linux memory limits" {
    const mock = struct {
        fn read(path: [:0]const u8, _: []u8) ?[]const u8 {
            if (std.mem.eql(u8, path, "/sys/fs/cgroup/job/worker/memory.max")) return "max\n";
            if (std.mem.eql(u8, path, "/sys/fs/cgroup/job/memory.max")) return "68719476736\n";
            if (std.mem.eql(u8, path, "/sys/fs/cgroup/memory.max")) return "214748364800\n";
            if (std.mem.eql(u8, path, "/sys/fs/cgroup/memory/old/memory.limit_in_bytes")) return "8589934592\n";
            if (std.mem.eql(u8, path, "/sys/fs/cgroup/bad/memory.max")) return "broken";
            return null;
        }
    };
    const host = 256 * gib;
    try std.testing.expectEqual(64 * gib, constrained(host, "0::/job/worker\n", mock.read));
    try std.testing.expectEqual(200 * gib, constrained(host, "0::/\n", mock.read));
    try std.testing.expectEqual(8 * gib, constrained(host, "0::/\n4:cpu,memory:/old\n", mock.read));
    try std.testing.expectEqual(threshold, constrained(threshold, "0::/\n", mock.read));
    for ([_][]const u8{ "", "0::/bad", "0::relative", "0::/../", "0::/missing", "malformed" }) |bad| {
        try std.testing.expectEqual(0, constrained(host, bad, mock.read));
    }
}

test "deepseek41 Engram cache distinguishes an uncapped hierarchy from unreadable limits" {
    const mock = struct {
        fn read(path: [:0]const u8, _: []u8) ?[]const u8 {
            if (std.mem.eql(u8, path, "/sys/fs/cgroup/job/memory.max")) return "max\n";
            if (std.mem.eql(u8, path, "/sys/fs/cgroup/cgroup.subtree_control")) return "";
            return null;
        }
    };
    try std.testing.expectEqual(threshold, constrained(threshold, "0::/job", mock.read));
    try std.testing.expectEqual(0, constrained(threshold, "0::/unknown", mock.read));
}
