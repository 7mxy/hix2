//! Build-time host packer producing a compressed multi-arch `.hsaco` bundle (`H2HBZ1`)
//! for `-Dembed-hsaco=true`.
//!
//! Usage:
//!   pack_hsaco_bundle --out <path> [--codec raw|zlib] [--entry-meta <arch>:<name> --entry-file=<path>]...

const std = @import("std");
const hsaco_bundle = @import("hsaco_bundle");

const EntrySpec = struct {
    arch: []const u8,
    name: []const u8,
    data: []u8,
};

pub fn main(init: std.process.Init) !u8 {
    const allocator = init.gpa;
    const io = init.io;

    var stderr_buf: [2048]u8 = undefined;
    var stderr_w = std.Io.File.stderr().writerStreaming(io, &stderr_buf);
    const err_w = &stderr_w.interface;
    defer err_w.flush() catch {};

    var out_path_opt: ?[]const u8 = null;
    var codec: hsaco_bundle.Codec = .zlib;
    var pending_meta: ?[]const u8 = null;

    var loaded: std.ArrayList(EntrySpec) = .empty;
    defer {
        for (loaded.items) |e| allocator.free(e.data);
        loaded.deinit(allocator);
    }

    var it = std.process.Args.iterate(init.minimal.args);
    _ = it.next();
    while (it.next()) |arg| {
        if (std.mem.eql(u8, arg, "--out")) {
            out_path_opt = it.next() orelse {
                try err_w.writeAll("pack_hsaco_bundle: missing value for --out\n");
                return 2;
            };
        } else if (std.mem.eql(u8, arg, "--codec")) {
            const c = it.next() orelse {
                try err_w.writeAll("pack_hsaco_bundle: missing value for --codec\n");
                return 2;
            };
            if (std.mem.eql(u8, c, "raw")) {
                codec = .raw;
            } else if (std.mem.eql(u8, c, "zlib")) {
                codec = .zlib;
            } else {
                try err_w.print("pack_hsaco_bundle: unsupported codec '{s}' (expected raw or zlib)\n", .{c});
                return 2;
            }
        } else if (std.mem.eql(u8, arg, "--entry-meta")) {
            if (pending_meta != null) {
                try err_w.writeAll("pack_hsaco_bundle: --entry-meta must be followed by --entry-file=<path>\n");
                return 2;
            }
            pending_meta = it.next() orelse {
                try err_w.writeAll("pack_hsaco_bundle: missing value for --entry-meta\n");
                return 2;
            };
        } else if (std.mem.startsWith(u8, arg, "--entry-file=")) {
            const meta = pending_meta orelse {
                try err_w.writeAll("pack_hsaco_bundle: --entry-file= without preceding --entry-meta\n");
                return 2;
            };
            pending_meta = null;
            const sep = std.mem.indexOfScalar(u8, meta, ':') orelse {
                try err_w.print("pack_hsaco_bundle: invalid --entry-meta '{s}' (expected <arch>:<name>)\n", .{meta});
                return 2;
            };
            const arch = meta[0..sep];
            const name = meta[sep + 1 ..];
            if (arch.len == 0 or name.len == 0) {
                try err_w.print("pack_hsaco_bundle: empty arch or name in '{s}'\n", .{meta});
                return 2;
            }
            const src_path = arg["--entry-file=".len..];
            const data = try std.Io.Dir.cwd().readFileAlloc(io, src_path, allocator, .limited(64 * 1024 * 1024));
            try loaded.append(allocator, .{ .arch = arch, .name = name, .data = data });
        } else {
            try err_w.print("pack_hsaco_bundle: unknown arg '{s}'\n", .{arg});
            return 2;
        }
    }

    if (pending_meta != null) {
        try err_w.writeAll("pack_hsaco_bundle: dangling --entry-meta without --entry-file=\n");
        return 2;
    }
    const out_path = out_path_opt orelse {
        try err_w.writeAll("pack_hsaco_bundle: --out is required\n");
        return 2;
    };

    const entries = try allocator.alloc(hsaco_bundle.Entry, loaded.items.len);
    defer allocator.free(entries);
    for (loaded.items, 0..) |e, i| {
        entries[i] = .{ .arch = e.arch, .name = e.name, .data = e.data };
    }

    const bundle = try hsaco_bundle.encodeBundle(allocator, entries, codec);
    defer allocator.free(bundle);

    try std.Io.Dir.cwd().writeFile(io, .{ .sub_path = out_path, .data = bundle });
    return 0;
}
