//! DeepSeek-V4.1 FITQ2 dense-projection preflight against a real checkpoint (CPU only, headers only).
//! Set HIX2_DS41_FITQ2_DIR to a FITQ2 export (manifest + shard headers; payloads may be sparse).

const std = @import("std");
const util = @import("util");
const fitq = @import("../../loader/fitq_loader_common.zig");
const model_config = @import("../../loader/model_config.zig");
const weights = @import("weights.zig");
const dense = @import("fitq2_dense.zig");

const Planner = struct {
    pub fn slice(_: Planner, mc: *const model_config.ModelConfig, world: u32, rank: u32) !dense.TpSlice {
        const p = try weights.planTpShardingEx(mc, world, rank, .padded);
        return .{
            .tp_world = p.tp_world,
            .tp_rank = p.tp_rank,
            .n_heads_local = p.n_heads_local,
            .head_start = p.head_start,
            .o_groups_local = p.o_groups_local,
            .o_group_start = p.o_group_start,
            .shared_active = p.shared_active,
            .shared_inter_local = p.shared_inter_local,
            .shared_inter_start = p.shared_inter_start,
            .head_sharded = p.head_sharded,
            .head_vocab_local = p.head_vocab_local,
            .head_vocab_offset = p.head_vocab_offset,
        };
    }
};

test "deepseek41 FITQ2 dense preflight on the real checkpoint (TP4 and TP8, every layer and rank)" {
    const dir = util.env.getSlice("HIX2_DS41_FITQ2_DIR") orelse return error.SkipZigTest;
    const allocator = std.testing.allocator;
    const io = std.testing.io;
    var opened = try fitq.openFitq2ContainerAndConfig(allocator, io, dir, .deepseek41, false);
    defer opened.c.close();
    const src: fitq.Fitq2Source = .{ .head = &opened.c.head, .c_opt = &opened.c, .dir_path = opened.dir_path };
    for ([_]u32{ 4, 8 }) |world| {
        const sum = try dense.preflight(&src, &opened.mc, world, Planner{});
        try std.testing.expectEqual(world, sum.ranks);
        std.debug.print(
            "[ds41-fitq2-dense] layers={d} ranks={d} packed={d} plain8={d} exact_mats={d} (rank 0 counts)\n",
            .{ sum.layers, sum.ranks, sum.n_packed, sum.n_plain8, sum.n_exact_mats },
        );
        for (0..sum.ranks) |r| {
            std.debug.print("[ds41-fitq2-dense] rank={d} dense={d:.2} GiB head={d:.2} GiB\n", .{
                r,
                @as(f64, @floatFromInt(sum.dense_bytes_per_rank[r])) / (1024.0 * 1024.0 * 1024.0),
                @as(f64, @floatFromInt(sum.head_bytes_per_rank[r])) / (1024.0 * 1024.0 * 1024.0),
            });
            try std.testing.expect(sum.dense_bytes_per_rank[r] > 0);
        }
    }
}

test "deepseek41 FITQ2 footprint from the real checkpoint headers (TP4 and TP8)" {
    const dir = util.env.getSlice("HIX2_DS41_FITQ2_DIR") orelse return error.SkipZigTest;
    const allocator = std.testing.allocator;
    const io = std.testing.io;
    var opened = try fitq.openFitq2ContainerAndConfig(allocator, io, dir, .deepseek41, false);
    const mc = opened.mc;
    opened.c.close();
    for ([_]u32{ 4, 8 }) |world| {
        for (0..world) |r| {
            var fp = try weights.measureModelFootprintIo(allocator, io, dir, mc, world, @intCast(r), false);
            defer fp.deinit(allocator);
            const gib = 1024.0 * 1024.0 * 1024.0;
            std.debug.print("[ds41-fitq2-footprint] tp={d} rank={d} globals={d:.2} GiB dense+engram={d:.2} GiB experts={d:.2} GiB page={d} B\n", .{
                world,                                                    r,
                @as(f64, @floatFromInt(fp.globals_bytes)) / gib,          @as(f64, @floatFromInt(fp.dense_bytes)) / gib,
                @as(f64, @floatFromInt(fp.experts_resident_bytes)) / gib, fp.layer_geoms[0].slot_stride_bytes,
            });
            try std.testing.expect(fp.dense_bytes > 0 and fp.experts_resident_bytes > 0);
        }
    }
}

test {
    _ = dense;
}
