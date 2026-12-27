const std = @import("std");
const hi4 = @import("hi4_dequant.zig");

fn f16At(bytes: []const u8, idx: usize) f32 {
    const bits = std.mem.readInt(u16, bytes[idx * 2 ..][0..2], .little);
    const h: f16 = @bitCast(bits);
    return @floatCast(h);
}

test "e4m3 decode covers subnormal, max finite and nan" {
    try std.testing.expectApproxEqAbs(@as(f32, 0.0), hi4.e4m3ToF32(0), 0.0);
    try std.testing.expectApproxEqAbs(@as(f32, 0.001953125), hi4.e4m3ToF32(0x01), 1e-9);
    try std.testing.expectApproxEqAbs(@as(f32, 448.0), hi4.e4m3ToF32(0x7E), 1e-4);
    try std.testing.expect(std.math.isNan(hi4.e4m3ToF32(0x7F)));
}

test "canonical hi4 midrise16, group in {32,128}, had_block in {32,64,128}, and pre-FWHT esc_cols overwrite" {
    const alloc = std.testing.allocator;
    const rows: usize = 2;
    const cols: usize = 128;
    const wpr = cols / 8;

    const w_bytes = try alloc.alloc(u8, rows * wpr * 4);
    defer alloc.free(w_bytes);
    @memset(w_bytes, 0);

    var s1_bytes: [rows * 2]u8 = undefined;
    for (0..rows) |r| {
        const h: f16 = 1.0;
        std.mem.writeInt(u16, s1_bytes[r * 2 ..][0..2], @bitCast(h), .little);
    }
    var signs: [cols]i8 = undefined;
    @memset(&signs, 1);

    var esc_cols: [4]u8 = undefined;
    std.mem.writeInt(i32, &esc_cols, 5, .little);
    var esc_cw8: [rows]u8 = .{ 100, @bitCast(@as(i8, -80)) };
    var esc_cs: [2]u8 = undefined;
    std.mem.writeInt(u16, &esc_cs, @bitCast(@as(f16, 0.5)), .little);

    for ([_]usize{ 32, 128 }) |group| {
        const s2_bytes = try alloc.alloc(u8, rows * (cols / group));
        defer alloc.free(s2_bytes);
        @memset(s2_bytes, 0x38); // E4M3 1.0

        const parts: hi4.Parts = .{
            .weight = w_bytes,
            .row_scale = &s1_bytes,
            .group_scale = s2_bytes,
            .rot_signs = std.mem.sliceAsBytes(&signs),
            .esc_cols = &esc_cols,
            .esc_col_weight8 = &esc_cw8,
            .esc_col_scale = &esc_cs,
        };

        for ([_]usize{ 32, 64, 128 }) |hb| {
            const out = try hi4.dequantize(alloc, .{
                .rows = rows,
                .cols = cols,
                .group = group,
                .rotation = true,
                .had_block = hb,
            }, parts);
            defer alloc.free(out);

            try std.testing.expectApproxEqAbs(@as(f32, 50.0), f16At(out, 0 * cols + 5), 1e-3);
            try std.testing.expectApproxEqAbs(@as(f32, -40.0), f16At(out, 1 * cols + 5), 1e-3);

            const expected_dc = 0.5 * @sqrt(@as(f32, @floatFromInt(hb)));
            try std.testing.expectApproxEqAbs(expected_dc, f16At(out, 0), 1e-2);
            try std.testing.expectApproxEqAbs(@as(f32, 0.0), f16At(out, 1), 1e-3);
        }
    }

    var s2_g32: [rows * (cols / 32)]u8 = @splat(0x38);
    const parts_g32: hi4.Parts = .{
        .weight = w_bytes,
        .row_scale = &s1_bytes,
        .group_scale = &s2_g32,
        .rot_signs = std.mem.sliceAsBytes(&signs),
        .esc_cols = &esc_cols,
        .esc_col_weight8 = &esc_cw8,
        .esc_col_scale = &esc_cs,
    };

    try std.testing.expectError(error.InvalidHi4HadBlock, hi4.dequantize(alloc, .{
        .rows = rows,
        .cols = cols,
        .group = 32,
        .rotation = true,
        .had_block = 48,
    }, parts_g32));

    // Legacy group=16 is rejected.
    var s2_g16: [rows * (cols / 16)]u8 = @splat(0x38);
    var parts_g16 = parts_g32;
    parts_g16.group_scale = &s2_g16;
    try std.testing.expectError(error.UnsupportedHi4Group, hi4.dequantize(alloc, .{
        .rows = rows,
        .cols = cols,
        .group = 16,
        .rotation = true,
        .had_block = 128,
    }, parts_g16));
}

test "validateEscColsBytes enforces ascending unique in-bounds <= max_esc_cols" {
    var ok_cols: [8]u8 = undefined;
    std.mem.writeInt(i32, ok_cols[0..4], 4, .little);
    std.mem.writeInt(i32, ok_cols[4..8], 300, .little);
    try hi4.validateEscColsBytes(&ok_cols, 512, hi4.max_esc_cols);

    var unsorted: [8]u8 = undefined;
    std.mem.writeInt(i32, unsorted[0..4], 300, .little);
    std.mem.writeInt(i32, unsorted[4..8], 4, .little);
    try std.testing.expectError(error.UnsortedHi4EscCols, hi4.validateEscColsBytes(&unsorted, 512, hi4.max_esc_cols));

    var dup: [8]u8 = undefined;
    std.mem.writeInt(i32, dup[0..4], 4, .little);
    std.mem.writeInt(i32, dup[4..8], 4, .little);
    try std.testing.expectError(error.UnsortedHi4EscCols, hi4.validateEscColsBytes(&dup, 512, hi4.max_esc_cols));

    var oob: [4]u8 = undefined;
    std.mem.writeInt(i32, &oob, 512, .little);
    try std.testing.expectError(error.InvalidHi4EscCols, hi4.validateEscColsBytes(&oob, 512, hi4.max_esc_cols));

    var neg: [4]u8 = undefined;
    std.mem.writeInt(i32, &neg, -1, .little);
    try std.testing.expectError(error.InvalidHi4EscCols, hi4.validateEscColsBytes(&neg, 512, hi4.max_esc_cols));

    var too_many: [17 * 4]u8 = undefined;
    for (0..17) |i| {
        std.mem.writeInt(i32, too_many[i * 4 ..][0..4], @intCast(i * 4), .little);
    }
    try std.testing.expectError(error.TooManyHi4EscCols, hi4.validateEscColsBytes(&too_many, 512, hi4.max_esc_cols));
}
