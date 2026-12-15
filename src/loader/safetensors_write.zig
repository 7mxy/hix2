// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the hix2 project
//! Minimal safetensors writer for one quantized tensor container.
//! It intentionally supports only the 1-D F32/I32/U8 fields the v6.2 slim
//! writer emits; the hix2 loader reads this file through its normal reader.

const std = @import("std");

pub const Field = struct {
    name: []const u8,
    dtype: []const u8,
    shape: []const usize,
    data: []const u8,
};

pub fn write(
    allocator: std.mem.Allocator,
    io: std.Io,
    path: []const u8,
    fields: []const Field,
) !void {
    var header = std.ArrayList(u8).empty;
    defer header.deinit(allocator);
    try header.append(allocator, '{');
    var off: usize = 0;
    for (fields, 0..) |field, i| {
        if (i != 0) try header.append(allocator, ',');
        const elem_size = dtypeSize(field.dtype) orelse return error.UnsupportedDType;
        var n_elem: usize = 1;
        for (field.shape) |d| n_elem *= d;
        if (n_elem * elem_size != field.data.len) return error.InvalidFieldSize;
        var shape_buf = std.ArrayList(u8).empty;
        defer shape_buf.deinit(allocator);
        for (field.shape, 0..) |d, j| {
            if (j != 0) try shape_buf.append(allocator, ',');
            const ds = try std.fmt.allocPrint(allocator, "{d}", .{d});
            defer allocator.free(ds);
            try shape_buf.appendSlice(allocator, ds);
        }
        const piece = try std.fmt.allocPrint(
            allocator,
            "\"{s}\":{{\"dtype\":\"{s}\",\"shape\":[{s}],\"data_offsets\":[{d},{d}]}}",
            .{ field.name, field.dtype, shape_buf.items, off, off + field.data.len },
        );
        defer allocator.free(piece);
        try header.appendSlice(allocator, piece);
        off += field.data.len;
    }
    try header.append(allocator, '}');

    var len_buf: [8]u8 = undefined;
    std.mem.writeInt(u64, &len_buf, @intCast(header.items.len), .little);
    const file = if (std.fs.path.isAbsolute(path))
        try std.Io.Dir.createFileAbsolute(io, path, .{})
    else
        try std.Io.Dir.cwd().createFile(io, path, .{});
    defer file.close(io);
    try file.writeStreamingAll(io, &len_buf);
    try file.writeStreamingAll(io, header.items);
    for (fields) |field| try file.writeStreamingAll(io, field.data);
}

fn dtypeSize(dtype: []const u8) ?usize {
    if (std.mem.eql(u8, dtype, "F32") or std.mem.eql(u8, dtype, "I32")) return 4;
    if (std.mem.eql(u8, dtype, "F16") or std.mem.eql(u8, dtype, "BF16") or
        std.mem.eql(u8, dtype, "I16") or std.mem.eql(u8, dtype, "U16")) return 2;
    if (std.mem.eql(u8, dtype, "U8") or std.mem.eql(u8, dtype, "I8") or
        std.mem.eql(u8, dtype, "BOOL")) return 1;
    if (std.mem.eql(u8, dtype, "F64") or std.mem.eql(u8, dtype, "I64") or
        std.mem.eql(u8, dtype, "U64")) return 8;
    return null;
}

test "writer emits a readable safetensors header" {
    const allocator = std.testing.allocator;
    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();
    var data: [8]u8 = undefined;
    std.mem.writeInt(u32, data[0..4], 7, .little);
    std.mem.writeInt(u32, data[4..8], 9, .little);
    var path_buf: [std.fs.max_path_bytes]u8 = undefined;
    const dir_len = try tmp.dir.realPath(std.testing.io, &path_buf);
    const out_path = try std.fmt.allocPrint(allocator, "{s}/out.safetensors", .{path_buf[0..dir_len]});
    defer allocator.free(out_path);
    try write(allocator, std.testing.io, out_path, &.{
        .{ .name = "x.hi2v6_codes", .dtype = "I32", .data = &data },
    });
}
