//! GPU parity for the DS4.1 FITQ2 dense projections on real checkpoint payloads.
//!
//! For one layer and every TP rank's slice (TP4 by default), uploads each dense matrix the
//! way the loader does (`fitq2_dense.MatPlan.upload`), runs the FITQ2 projection kernels on
//! random F16 activations and compares against an FP64 CPU matmul over the same rows/columns
//! of the fully decoded record. This checks the row and K slicing of every dense plan, not
//! only the kernels. Run: `hix2 test fitq2 --golden-dir <full FITQ2 dir>` with
//! `HIX2_DS41_FITQ2_DENSE=1` (optional `HIX2_DS41_FITQ2_DENSE_LAYER`, default 2).

const std = @import("std");
const builtin = @import("builtin");
const util = @import("util");
const hal = @import("../../hal/hal.zig");
const arena_mod = @import("../../mem/arena.zig");
const fitq = @import("../../loader/fitq_loader_common.zig");
const model_config = @import("../../loader/model_config.zig");
const ebpf_monitor = @import("../../sched/ebpf_monitor.zig");
const weights = @import("weights.zig");
const dense = @import("fitq2_dense.zig");
const projection = @import("fitq2_projection.zig");

pub fn tpSliceFor(mc: *const model_config.ModelConfig, world: u32, rank: u32) !dense.TpSlice {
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

fn envU32(name: [*:0]const u8, default: u32) u32 {
    const v = std.c.getenv(name) orelse return default;
    return std.fmt.parseInt(u32, std.mem.span(v), 10) catch default;
}

pub fn enabled() bool {
    const v = std.c.getenv("HIX2_DS41_FITQ2_DENSE") orelse return false;
    return std.mem.span(v).len > 0 and !std.mem.eql(u8, std.mem.span(v), "0");
}

fn fillRandF16(dst: []f16, seed: u32) void {
    var st: u32 = seed | 1;
    for (dst) |*v| {
        st ^= st << 13;
        st ^= st >> 17;
        st ^= st << 5;
        v.* = @floatCast((@as(f32, @floatFromInt(st & 0xFFFF)) / 65535.0 - 0.5) * 2.0);
    }
}

const Stats = struct { cos: f64, rel_l2: f64, nans: usize };

fn compare(got: []const f16, ref: []const f64) Stats {
    var dot: f64 = 0;
    var gn: f64 = 0;
    var rn: f64 = 0;
    var e2: f64 = 0;
    var nans: usize = 0;
    for (got, ref) |g16, r| {
        const g: f64 = @floatCast(g16);
        if (!std.math.isFinite(g) or !std.math.isFinite(r)) {
            nans += 1;
            continue;
        }
        dot += g * r;
        gn += g * g;
        rn += r * r;
        e2 += (g - r) * (g - r);
    }
    const den = @sqrt(gn) * @sqrt(rn);
    return .{ .cos = if (den > 0) dot / den else 0, .rel_l2 = if (rn > 0) @sqrt(e2 / rn) else @sqrt(e2), .nans = nans };
}

/// FP64 reference of x[m, k_slice] * W[row_lo.., k_lo..k_lo+k_slice]^T from the full decoded record.
fn refSliced(allocator: std.mem.Allocator, x: []const f16, w_full: []const f32, k_full: usize, m: usize, row_lo: usize, rows: usize, k_lo: usize, k_slice: usize) ![]f64 {
    const out = try allocator.alloc(f64, m * rows);
    for (0..m) |i| {
        const xr = x[i * k_slice ..][0..k_slice];
        for (0..rows) |r| {
            const wr = w_full[(row_lo + r) * k_full + k_lo ..][0..k_slice];
            var acc: f64 = 0;
            for (xr, wr) |xv, wv| acc += @as(f64, @floatCast(xv)) * @as(f64, wv);
            out[i * rows + r] = acc;
        }
    }
    return out;
}

const Case = struct { label: []const u8, mp: *const dense.MatPlan };

pub fn validateTpWorld(world: u32) !void {
    switch (world) {
        1, 2, 4, 8 => {},
        else => return error.InvalidTpWorld,
    }
}

pub fn run(
    allocator: std.mem.Allocator,
    io: std.Io,
    device: hal.DeviceHAL,
    q: hal.QueueHandle,
    sig: *hal.Signal,
    hsaco_dir: []const u8,
    mem_kind: hal.MemKind,
    dir: []const u8,
    out: anytype,
) !void {
    if (comptime builtin.os.tag != .linux) return error.UnsupportedPlatform;
    const ev_start = ebpf_monitor.readKfdEvictedMs();
    var opened = try fitq.openFitq2ContainerAndConfig(allocator, io, dir, .deepseek41, false);
    defer opened.c.close();
    const src: fitq.Fitq2Source = .{ .head = &opened.c.head, .c_opt = &opened.c, .dir_path = opened.dir_path };
    const mc = &opened.mc;
    const layer = envU32("HIX2_DS41_FITQ2_DENSE_LAYER", 2);
    const world = envU32("HIX2_DS41_FITQ2_DENSE_TP", 4);
    try validateTpWorld(world);
    const kernels = try fitq.Fitq2Kernels.load(allocator, io, device, 0, hsaco_dir);
    const tile = projection.Prefill.select(util.env.getSlice(util.env.Names.ds41_fitq2_prefill_tile) orelse "", world, device.gfxTarget(0) == hal.parseGfxTarget("gfx1030"));
    var wide_pass: u32 = 0;
    var n_pass: u32 = 0;

    for (0..world) |ri| {
        const tp = try tpSliceFor(mc, world, @intCast(ri));
        const plan = try dense.DenseLayerPlan.resolve(&src, mc, tp, layer);
        var cases: std.ArrayList(Case) = .empty;
        defer cases.deinit(allocator);
        try cases.append(allocator, .{ .label = "wq_a", .mp = &plan.wq_a });
        try cases.append(allocator, .{ .label = "wq_b", .mp = &plan.wq_b });
        try cases.append(allocator, .{ .label = "wkv", .mp = &plan.wkv });
        try cases.append(allocator, .{ .label = "wo_a[g0]", .mp = &plan.wo_a[0] });
        if (plan.n_wo_a > 1) try cases.append(allocator, .{ .label = "wo_a[glast]", .mp = &plan.wo_a[plan.n_wo_a - 1] });
        try cases.append(allocator, .{ .label = "wo_b", .mp = &plan.wo_b });
        if (plan.sh_w1) |*m| try cases.append(allocator, .{ .label = "sh_w1", .mp = m });
        if (plan.sh_w2) |*m| try cases.append(allocator, .{ .label = "sh_w2", .mp = m });
        if (plan.idx_wq_b) |*m| try cases.append(allocator, .{ .label = "idx_wq_b", .mp = m });
        if (plan.idx_wk) |*a| if (a.* == .quant) try cases.append(allocator, .{ .label = "idx_wk", .mp = &a.quant });

        for (cases.items) |c| {
            const p = &c.mp.plan;
            const meta = try src.lookupMeta(c.mp.name);
            const n_full: usize = meta.shape[0];
            const k_full: usize = meta.shape[1];
            // Row range / K range this plan covers in the full record.
            const rr = p.rowRanges()[0];
            const row_lo: usize = rr.row_start;
            const rows: usize = p.r_out;
            const k_slice: usize = p.k_out;
            const k_lo: usize = p.k_lo;
            if (row_lo + rows > n_full or k_lo + k_slice > k_full) return error.InvalidFitq2DenseShape;

            const w_full = try src.decodeToF32Alloc(allocator, c.mp.name);
            defer allocator.free(w_full);

            var arena = try arena_mod.VramArena.init(device, 0, c.mp.arenaBytes() + 64 * 1024 * 1024, mem_kind);
            defer arena.deinit(device);
            var signs = fitq.SignCache.init(allocator);
            defer signs.deinit();
            const proj = try c.mp.upload(allocator, device, &arena, &src, &signs);

            // Compare the opt-in kernel against the stock path on an
            // incomplete tile, including untouched padding in every row.
            if (tile.supported(193, @intCast(k_slice), @intCast(rows), kernels.forCode(proj.desc.code).has_bm64_bn128)) {
                const mark = arena.mark();
                defer arena.reset(mark);
                const count = 193;
                const stride = rows + 32;
                const x = try allocator.alloc(f16, count * k_slice);
                defer allocator.free(x);
                fillRandF16(x, 0xD5E1 + @as(u32, @intCast(ri)));
                const x_sl = try arena.allocUpload(device, std.mem.sliceAsBytes(x), 128);
                const scratch = try projection.Scratch.alloc(&arena, count, @intCast(k_slice));
                const y_sl = try arena.alloc(count * stride * 2, 256);
                const reference = try allocator.alloc(u16, count * stride);
                defer allocator.free(reference);
                const result = try allocator.alloc(u16, count * stride);
                defer allocator.free(result);
                for ([_]projection.Prefill{ .base, tile }, [_][]u16{ reference, result }) |mode, dst| {
                    @memset(dst, 0x7e00);
                    try arena.copyIn(device, y_sl, std.mem.sliceAsBytes(dst));
                    var matrix = proj;
                    matrix.prefill = mode;
                    try matrix.submit(device, q, &kernels, scratch, x_sl.va, @intCast(k_slice), y_sl.va, @intCast(stride), count, .{});
                    try device.submitBarrierEx(q, &.{}, sig, .{ .release = .system });
                    try device.waitSignal(q, sig, 10_000_000_000);
                    try arena.copyOut(device, std.mem.sliceAsBytes(dst), y_sl);
                    for (0..count) |i| {
                        const row = dst[i * stride ..][0..stride];
                        if (std.mem.indexOfScalar(u16, row[0..rows], 0x7e00) != null or !std.mem.allEqual(u16, row[rows..], 0x7e00))
                            return error.VerificationFailed;
                    }
                }
                if (!std.mem.eql(u16, reference, result)) return error.VerificationFailed;
                wide_pass += 1;
            }
            for ([_]u32{ 1, 33 }) |m| {
                const x = try allocator.alloc(f16, m * k_slice);
                defer allocator.free(x);
                fillRandF16(x, 0xD5E1 + m * 131 + @as(u32, @intCast(ri)) * 7);
                const x_sl = try arena.allocUpload(device, std.mem.sliceAsBytes(x), 128);
                const scratch = try projection.Scratch.alloc(&arena, m, @intCast(k_slice));
                const y_sl = try arena.alloc(m * rows * 2, 256);
                try proj.submit(device, q, &kernels, scratch, x_sl.va, @intCast(k_slice), y_sl.va, @intCast(rows), m, .{});
                try device.submitBarrierEx(q, &.{}, sig, .{ .release = .system });
                try device.waitSignal(q, sig, 10_000_000_000);
                const y = try allocator.alloc(f16, m * rows);
                defer allocator.free(y);
                try arena.copyOut(device, std.mem.sliceAsBytes(y), y_sl);
                const ref = try refSliced(allocator, x, w_full, k_full, m, row_lo, rows, k_lo, k_slice);
                defer allocator.free(ref);
                const st = compare(y, ref);
                const pass = st.nans == 0 and st.cos >= 0.999 and st.rel_l2 <= 0.05;
                try out.print("[{s}] DS4.1 FITQ2 dense L{d} rank={d}/{d} {s} M={d} rows={d}+{d} k={d}+{d}: cos={d:.6} rel={e:.3} nan={d}\n", .{
                    if (pass) "PASS" else "FAIL", layer, ri, world, c.label, m, row_lo, rows, k_lo, k_slice, st.cos, st.rel_l2, st.nans,
                });
                try out.flush();
                if (!pass) return error.VerificationFailed;
                n_pass += 1;
            }
        }
    }
    if (tile == .wide) {
        if (wide_pass == 0) return error.VerificationFailed;
        try out.print("[DS4.1 FITQ2 dense] wide_prefill_exact={d}\n", .{wide_pass});
    }
    const ev_delta = ebpf_monitor.readKfdEvictedMs() -| ev_start;
    try out.print("[DS4.1 FITQ2 dense] passed={d} kfd_evicted_ms_delta={d} ms\n", .{ n_pass, ev_delta });
    try out.flush();
    if (ev_delta != 0) return error.KfdEvictions;
}

test "validateTpWorld accepts only 1, 2, 4, or 8" {
    for ([_]u32{ 1, 2, 4, 8 }) |w| try validateTpWorld(w);
    for ([_]u32{ 0, 3, 5, 6, 7, 16 }) |w| try std.testing.expectError(error.InvalidTpWorld, validateTpWorld(w));
}
