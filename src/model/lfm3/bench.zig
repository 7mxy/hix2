//! LFM3 text-backbone prefill/decode timing (`hix2 bench lfm3 --model P [--prefill-len N] [--iters I] [--profile]`).
//! Reports best-of-N backbone prefill time and a single-token decode step at context = prefill length.
const std = @import("std");
const hal = @import("../../hal/hal.zig");
const arena_mod = @import("../../mem/arena.zig");
const hix2pack = @import("../../loader/hix2pack.zig");
const runner = @import("runner.zig");
const cfgm = @import("config.zig");

const C = cfgm.Lfm3Config;

fn ms(io: std.Io, t0: std.Io.Timestamp) f64 {
    return @as(f64, @floatFromInt(t0.durationTo(std.Io.Timestamp.now(io, .awake)).nanoseconds)) / 1.0e6;
}

pub fn runBench(
    allocator: std.mem.Allocator,
    io: std.Io,
    device: hal.DeviceHAL,
    q: hal.QueueHandle,
    sig: *hal.Signal,
    hsaco_dir: []const u8,
    mem_kind: hal.MemKind,
    pack_path: []const u8,
    tokens: u32,
    iters: u32,
    profile: bool,
    out: *std.Io.Writer,
) !void {
    const k = try runner.loadKernels(allocator, io, device, hsaco_dir);
    const arena_bytes: usize = 3584 * 1024 * 1024 +
        runner.Runner.bytes(tokens, 1) +
        runner.SeqState.bytes(tokens + 64) +
        @as(usize, tokens) * C.hidden * 2 +
        64 * 1024 * 1024;
    var arena = try arena_mod.VramArena.init(device, 0, arena_bytes, mem_kind);
    defer arena.deinit(device);
    var pack = try hix2pack.Hix2PackStream.open(allocator, pack_path, false, false);
    defer pack.deinit();
    const w = try runner.loadWeights(allocator, device, &arena, &pack);
    var rn = try runner.Runner.init(allocator, device, q, sig, k, w, &arena, tokens, 1);
    defer rn.deinit();
    const st = try runner.SeqState.init(allocator, device, &arena, tokens + 64);
    const h = try arena.alloc(@as(usize, tokens) * C.hidden * 2, 256);
    const ids = try allocator.alloc(u32, tokens);
    defer allocator.free(ids);
    for (ids, 0..) |*id, t| id.* = @intCast((t * 7919 + 13) % C.vocab_size);
    try rn.embed(&arena, ids, h.va);
    try out.print("[lfm3-bench] weights+state {d:.2} GiB, {d} tokens\n", .{ @as(f64, @floatFromInt(arena.usedBytes())) / (1024.0 * 1024.0 * 1024.0), tokens });

    try rn.forward(&st, h.va, tokens, 0, null); // warm-up
    var best: f64 = std.math.inf(f64);
    for (0..iters) |_| {
        try rn.embed(&arena, ids, h.va);
        const t0 = std.Io.Timestamp.now(io, .awake);
        try rn.forward(&st, h.va, tokens, 0, null);
        best = @min(best, ms(io, t0));
    }
    try out.print("  prefill {d} tok: {d:.1} ms  ({d:.0} tok/s)\n", .{ tokens, best, @as(f64, @floatFromInt(tokens)) * 1000.0 / best });
    var dbest: f64 = std.math.inf(f64);
    for (0..iters) |i| {
        const t0 = std.Io.Timestamp.now(io, .awake);
        try rn.forward(&st, h.va, 1, tokens + @as(u32, @intCast(i % 32)), null);
        dbest = @min(dbest, ms(io, t0));
    }
    const w_gb: f64 = @as(f64, @floatFromInt(runner.Runner.layerWeightBytes())) / 1.0e9;
    try out.print("  decode step (ctx {d}): {d:.2} ms ({d:.1} tok/s, {d:.1} GB/s layer-w, backbone only)\n", .{ tokens, dbest, 1000.0 / dbest, w_gb / (dbest / 1000.0) });
    var e2e_best: f64 = std.math.inf(f64);
    const embed_gb: f64 = @as(f64, C.vocab_size) * C.hidden * 2.0 / 1.0e9;
    var sp_out: [1]u32 = undefined;
    for (0..iters) |i| {
        const t0 = std.Io.Timestamp.now(io, .awake);
        const ref = [_]runner.SeqRef{.{ .st = &st, .start_pos = tokens + @as(u32, @intCast(i % 32)), .rows = 1 }};
        if (rn.canMegaDecode(1)) {
            try rn.decodeMegaStep(&ref, h.va, &.{0}, 0, &.{.{}}, &.{0.0}, &sp_out);
        } else {
            try rn.forwardBatchAsync(&ref, h.va, null);
            try rn.sampleRows(h.va, &.{.{}}, &.{0.0}, &sp_out);
        }
        e2e_best = @min(e2e_best, ms(io, t0));
    }
    try out.print("  decode e2e  (ctx {d}): {d:.2} ms ({d:.1} tok/s, {d:.1} GB/s w+lm_head)\n", .{ tokens, e2e_best, 1000.0 / e2e_best, (w_gb + embed_gb) / (e2e_best / 1000.0) });
    if (rn.mega_hi4_available) {
        const h_tmp = try allocator.alloc(u8, C.hidden * 2);
        defer allocator.free(h_tmp);
        try device.copyD2H(h_tmp, arena.buf, @intCast(h.va - arena.buf.va));

        const p_ref = [_]runner.SeqRef{.{ .st = &st, .start_pos = tokens, .rows = 1, .update_conv_state = false }};
        var tok_unfused: [1]u32 = undefined;
        var tok_mega_f16: [1]u32 = undefined;
        var tok_mega_i8: [1]u32 = undefined;

        rn.setMegaHi4Enabled(false);
        try rn.forwardBatchAsync(&p_ref, h.va, null);
        try rn.sampleRows(h.va, &.{.{}}, &.{0.0}, &tok_unfused);
        const log_ref = try allocator.alloc(f32, C.vocab_size);
        defer allocator.free(log_ref);
        const log_mega = try allocator.alloc(f32, C.vocab_size);
        defer allocator.free(log_mega);
        try device.copyD2H(std.mem.sliceAsBytes(log_ref), arena.buf, @intCast(rn.logits - arena.buf.va));
        try device.copyH2D(arena.buf, @intCast(h.va - arena.buf.va), h_tmp);

        rn.setMegaHi4Enabled(true);
        try rn.setLmHeadI8(false);
        try rn.submitMegaDecode(&p_ref, h.va, &.{0}, 0, 2, 0);
        try rn.sync();
        try device.copyD2H(std.mem.sliceAsBytes(&tok_mega_f16), rn.mega_io_buf.?, 0);
        try device.copyD2H(std.mem.sliceAsBytes(log_mega), arena.buf, @intCast(rn.logits - arena.buf.va));
        var max_diff_f16: f32 = 0.0;
        var dot_f16: f64 = 0.0;
        var na_f16: f64 = 0.0;
        var nb_f16: f64 = 0.0;
        for (log_ref, log_mega) |a, b| {
            const d = @abs(a - b);
            if (d > max_diff_f16) max_diff_f16 = d;
            dot_f16 += @as(f64, a) * @as(f64, b);
            na_f16 += @as(f64, a) * @as(f64, a);
            nb_f16 += @as(f64, b) * @as(f64, b);
        }
        const cos_f16 = if (na_f16 > 0 and nb_f16 > 0) dot_f16 / @sqrt(na_f16 * nb_f16) else 0.0;
        try device.copyH2D(arena.buf, @intCast(h.va - arena.buf.va), h_tmp);

        try rn.setLmHeadI8(true);
        try rn.submitMegaDecode(&p_ref, h.va, &.{0}, 0, 2, 0);
        try rn.sync();
        try device.copyD2H(std.mem.sliceAsBytes(&tok_mega_i8), rn.mega_io_buf.?, 0);
        try device.copyD2H(std.mem.sliceAsBytes(log_mega), arena.buf, @intCast(rn.logits - arena.buf.va));
        var max_diff_i8: f32 = 0.0;
        var dot_i8: f64 = 0.0;
        var nb_i8: f64 = 0.0;
        for (log_ref, log_mega) |a, b| {
            const d = @abs(a - b);
            if (d > max_diff_i8) max_diff_i8 = d;
            dot_i8 += @as(f64, a) * @as(f64, b);
            nb_i8 += @as(f64, b) * @as(f64, b);
        }
        const cos_i8 = if (na_f16 > 0 and nb_i8 > 0) dot_i8 / @sqrt(na_f16 * nb_i8) else 0.0;
        try out.print("  [mega-hi4 parity] ctas={d} unfused_tok={d} mega_f16lm_tok={d} (match={} max={d:.4} cos={d:.6}) mega_i8lm_tok={d} (match={} max={d:.4} cos={d:.6})\n", .{
            rn.mega_hi4_ctas, tok_unfused[0], tok_mega_f16[0], tok_unfused[0] == tok_mega_f16[0], max_diff_f16, cos_f16,
            tok_mega_i8[0], tok_unfused[0] == tok_mega_i8[0], max_diff_i8, cos_i8,
        });

        var e2e_i8: f64 = std.math.inf(f64);
        for (0..iters) |i| {
            const t0 = std.Io.Timestamp.now(io, .awake);
            const ref = [_]runner.SeqRef{.{ .st = &st, .start_pos = tokens + @as(u32, @intCast(i % 32)), .rows = 1 }};
            try rn.decodeMegaStep(&ref, h.va, &.{0}, 0, &.{.{}}, &.{0.0}, &sp_out);
            e2e_i8 = @min(e2e_i8, ms(io, t0));
        }
        try out.print("  decode e2e  (ctx {d}, lm_head=i8): {d:.2} ms ({d:.1} tok/s)\n", .{ tokens, e2e_i8, 1000.0 / e2e_i8 });
        try rn.setLmHeadI8(false);
    }
    if (profile) {
        try rn.profileDecode(&st, h.va, tokens, out);
    }
    try out.flush();
}
