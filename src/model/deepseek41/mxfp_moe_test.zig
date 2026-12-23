//! Check existing MXFP routed-expert GEMV/GEMM kernels against a CPU oracle.
//! Run: hix2 test deepseek-mxfp-moe --backend kfd --gpus <gpu_index>

const std = @import("std");
const abi = @import("abi");
const util = @import("util");
const hal = @import("../../hal/hal.zig");
const VramArena = @import("../../mem/arena.zig").VramArena;
const dense = @import("mxfp_test.zig");

const expert_count = 5;
const top_k = 3;
const n = 65; // Odd GEMV tail and partial GEMM column tile.
const k = 128;
const groups = k / 32;
const max_m = 35;
const max_routes = max_m * top_k;
const max_padded = max_routes + expert_count * 31 + 32;

const Activation = enum { f16, i8, e4m3 };
const Output = enum { routes, weighted_routes, weighted_sum };

const Case = struct {
    kernel: [:0]const u8,
    fp8: bool,
    activation: Activation,
    tile_m: usize,
};

const cases = [_]Case{
    .{ .kernel = "hix2_mxfp4_moe_gemv_f16", .fp8 = false, .activation = .f16, .tile_m = 4 },
    .{ .kernel = "hix2_mxfp4_moe_w4a8_gemv", .fp8 = false, .activation = .i8, .tile_m = 4 },
    .{ .kernel = "hix2_mxfp4_moe_gemm_f16", .fp8 = false, .activation = .f16, .tile_m = 32 },
    .{ .kernel = "hix2_mxfp4_moe_gemm_32x128_f16", .fp8 = false, .activation = .f16, .tile_m = 32 },
    .{ .kernel = "hix2_mxfp4_moe_gemm_16x128_f16", .fp8 = false, .activation = .f16, .tile_m = 16 },
    .{ .kernel = "hix2_mxfp8_moe_w8a16_gemv", .fp8 = true, .activation = .f16, .tile_m = 4 },
    .{ .kernel = "hix2_mxfp8_moe_w8a8_gemv", .fp8 = true, .activation = .e4m3, .tile_m = 4 },
    .{ .kernel = "hix2_mxfp8_moe_w8a16_gemm", .fp8 = true, .activation = .f16, .tile_m = 32 },
    .{ .kernel = "hix2_mxfp8_moe_w8a16_gemm_32x128", .fp8 = true, .activation = .f16, .tile_m = 32 },
    .{ .kernel = "hix2_mxfp8_moe_w8a16_gemm_16x128", .fp8 = true, .activation = .f16, .tile_m = 16 },
};

const Routing = struct {
    route_experts: [max_routes]usize,
    weights: [max_routes]f32,
    sorted: [max_padded]i32,
    experts: [max_padded / 4]i32,
    num_pad: i32,
};

fn makeRouting(m: usize, tile_m: usize) Routing {
    var r: Routing = undefined;
    const route_count = m * top_k;
    const sentinel: i32 = @intCast(route_count);
    @memset(&r.sorted, sentinel);
    @memset(&r.experts, -1);

    const weights = [_]f32{ 0.5, 0.3125, 0.1875 };
    for (0..m) |token| {
        // Expert 0 spans multiple tiles; expert 3 receives no routes.
        const second: usize = if (token % 2 == 0) 2 else 4;
        const third: usize = if (token % 3 == 0) 1 else 6 - second;
        r.route_experts[token * top_k ..][0..top_k].* = .{ 0, second, third };
        for (0..top_k) |slot| {
            r.weights[token * top_k + slot] = weights[(token + slot) % top_k];
        }
    }

    var pos: usize = 0;
    for (0..expert_count) |expert| {
        const start = pos;
        for (r.route_experts[0..route_count], 0..) |eid, route| {
            if (eid != expert) continue;
            r.sorted[pos] = @intCast(route);
            pos += 1;
        }
        pos = ((pos + tile_m - 1) / tile_m) * tile_m;
        for (start / tile_m..pos / tile_m) |block| r.experts[block] = @intCast(expert);
    }
    r.num_pad = @intCast(pos);

    // Launch one extra block with a valid route and expert. It must be skipped
    // by num_tokens_post_padded, including in the atomic accumulation path.
    r.sorted[pos] = 0;
    r.experts[pos / tile_m] = 3;
    return r;
}

/// Compute from original unsorted route assignments, independent of tile packing.
fn oracle(r: *const Routing, a: []const f32, w: []const f32, ref: []f32, m: usize, cols: usize, inner: usize, mode: Output) void {
    for (0..m) |token| {
        for (0..cols) |col| {
            var sum: f64 = 0;
            for (0..top_k) |slot| {
                const route = token * top_k + slot;
                const expert = r.route_experts[route];
                var dot: f64 = 0;
                for (0..inner) |i| {
                    dot += @as(f64, a[token * inner + i]) * @as(f64, w[(expert * cols + col) * inner + i]);
                }
                if (mode != .routes) dot *= r.weights[route];
                if (mode == .weighted_sum) {
                    sum += dot;
                } else {
                    ref[route * cols + col] = @floatCast(dot);
                }
            }
            if (mode == .weighted_sum) ref[token * cols + col] = @floatCast(sum);
        }
    }
}

fn runCase(
    parent: std.mem.Allocator,
    device: hal.DeviceHAL,
    q: hal.QueueHandle,
    sig: *hal.Signal,
    module: hal.ModuleHandle,
    mem_kind: hal.MemKind,
    out: anytype,
    case: Case,
) !bool {
    var host = std.heap.ArenaAllocator.init(parent);
    defer host.deinit();
    const allocator = host.allocator();
    const gemv = case.tile_m == 4;
    const m: usize = if (gemv) 7 else max_m;
    const routes = m * top_k;
    const r = makeRouting(m, case.tile_m);
    const padded: usize = @intCast(r.num_pad);
    const blocks = padded / case.tile_m + 1;

    // Exercise nontrivial weight/scale strides, including alignment padding.
    const q_size: usize = if (case.fp8) n * k else n * k / 2;
    const q_stride = q_size + 16;
    const s_stride = n * groups + 8;
    const b_q = try allocator.alloc(u8, expert_count * q_stride);
    const b_sc = try allocator.alloc(u8, expert_count * s_stride);
    const w_src = try allocator.alloc(f32, n * k);
    const w_deq = try allocator.alloc(f32, expert_count * n * k);
    @memset(b_q, 0xA5);
    @memset(b_sc, 127);
    const group_factors = [_]f32{ 0.25, 0.5, 1.0 };
    for (0..expert_count) |expert| {
        dense.fillDetF32(w_src, 0x9ABC_DEF0 + @as(u32, @intCast(expert)), 0.02);
        // Vary scale exponents across groups and experts to expose scale indexing errors.
        for (w_src, 0..) |*v, i| v.* *= group_factors[(i / 32 + expert) % group_factors.len];
        const quantized = b_q[expert * q_stride ..][0..q_size];
        const scales = b_sc[expert * s_stride ..][0 .. n * groups];
        const decoded = w_deq[expert * n * k ..][0 .. n * k];
        if (case.fp8) {
            dense.quantMxfp8NMajorUe8(w_src, n, k, quantized, scales);
            dense.dequantMxfp8NMajor(quantized, scales, n, k, decoded);
        } else {
            dense.quantMxfp4NMajor(w_src, n, k, quantized, scales);
            dense.dequantMxfp4NMajor(quantized, scales, n, k, decoded);
        }
    }

    const a_f16 = try allocator.alloc(u16, m * k);
    const a_deq = try allocator.alloc(f32, m * k);
    util.common.fillDetF16(a_f16, 0x1234_5678, 0.01);
    for (a_f16, a_deq, 0..) |*bits, *v, i| {
        bits.* = util.common.f32ToF16Bits(util.common.f16BitsToF32(bits.*) * group_factors[(i / 32) % group_factors.len]);
        v.* = util.common.f16BitsToF32(bits.*);
    }

    var a_bytes: []const u8 = std.mem.sliceAsBytes(a_f16);
    var a_sc_bytes: []const u8 = &.{};
    switch (case.activation) {
        .f16 => {},
        .i8 => {
            const aq = try allocator.alloc(i8, m * k);
            const scales = try allocator.alloc(f32, m * groups);
            dense.quantActW4A8(a_f16, m, k, aq, scales);
            for (aq, a_deq, 0..) |v, *dst, i| {
                dst.* = @as(f32, @floatFromInt(v)) * scales[i / 32];
            }
            a_bytes = std.mem.sliceAsBytes(aq);
            a_sc_bytes = std.mem.sliceAsBytes(scales);
        },
        .e4m3 => {
            const aq = try allocator.alloc(u8, m * k);
            const scales = try allocator.alloc(u8, m * groups);
            dense.quantMxfp8NMajorUe8(a_deq, m, k, aq, scales);
            dense.dequantMxfp8NMajor(aq, scales, m, k, a_deq);
            a_bytes = aq;
            a_sc_bytes = scales;
        },
    }

    const c = try allocator.alloc(f32, (routes + 1) * n);
    const ref = try allocator.alloc(f32, routes * n);
    const weights_bytes = std.mem.sliceAsBytes(r.weights[0..routes]);
    const sorted_bytes = std.mem.sliceAsBytes(r.sorted[0 .. blocks * case.tile_m]);
    const experts_bytes = std.mem.sliceAsBytes(r.experts[0..blocks]);
    const total = a_bytes.len + a_sc_bytes.len + b_q.len + b_sc.len +
        weights_bytes.len + sorted_bytes.len + experts_bytes.len + @sizeOf(i32) +
        c.len * @sizeOf(f32) + 10 * 256;
    var arena = try VramArena.init(device, 0, total, mem_kind);
    defer arena.deinit(device);

    const a_dev = try arena.allocUpload(device, a_bytes, 256);
    const a_sc_dev = try arena.allocUpload(device, a_sc_bytes, 256);
    const b_q_dev = try arena.allocUpload(device, b_q, 256);
    const b_sc_dev = try arena.allocUpload(device, b_sc, 256);
    const weights_dev = try arena.allocUpload(device, weights_bytes, 256);
    const sorted_dev = try arena.allocUpload(device, sorted_bytes, 256);
    const experts_dev = try arena.allocUpload(device, experts_bytes, 256);
    const pad_dev = try arena.allocUpload(device, std.mem.asBytes(&r.num_pad), 256);
    const c_dev = try arena.alloc(c.len * @sizeOf(f32), 256);

    const is_metal = (device.gfxTarget(0) == hal.METAL_GFX_TARGET);
    const kern = device.getKernel(module, case.kernel) catch |err| {
        if (is_metal and std.mem.indexOf(u8, case.kernel, "x128") != null) return false;
        return err;
    };
    const is_bn128 = std.mem.indexOf(u8, case.kernel, "x128") != null;
    const grid: [3]u32 = .{ if (gemv) (n + 1) / 2 else if (is_bn128) (n + 127) / 128 else (n + 63) / 64, @intCast(blocks), 1 };
    const block: [3]u32 = .{ if (gemv) 64 else if (is_bn128) 256 else 128, 1, 1 };
    const scale_va = if (case.activation == .f16) 0 else a_sc_dev.va;
    const guard: f32 = 12345.0;

    for ([_]Output{ .routes, .weighted_routes, .weighted_sum }) |mode| {
        const sum = mode == .weighted_sum;
        const count = (if (sum) m else routes) * n;
        @memset(c[0..count], if (sum) 0.0 else std.math.nan(f32));
        @memset(c[count..], guard);
        try arena.copyIn(device, c_dev, std.mem.sliceAsBytes(c));
        oracle(&r, a_deq, w_deq, ref[0..count], m, n, k, mode);
        if (case.fp8) {
            const args = abi.Hix2Mxfp8MoeArgs{
                .a_va = a_dev.va,
                .a_scale_va = scale_va,
                .c_va = c_dev.va,
                .b_q_va = b_q_dev.va,
                .b_scale_va = b_sc_dev.va,
                .topk_weights_va = weights_dev.va,
                .sorted_token_ids_va = sorted_dev.va,
                .expert_ids_va = experts_dev.va,
                .num_tokens_post_padded_va = pad_dev.va,
                .size_m = @intCast(m),
                .size_n = n,
                .size_k = k,
                .group_size = 32,
                .scale_mode = abi.HIX2_MXFP_SCALE_UE8M0_32,
                .top_k = top_k,
                .expert_weight_stride = @intCast(q_stride), // bytes
                .expert_scales_stride = @intCast(s_stride),
                .mul_topk_weight = @intFromBool(mode != .routes),
                .output_topk = @intFromBool(sum),
                .use_slc = 0,
                .a_scale_k_groups = if (case.activation == .e4m3) groups else 0,
                .out_f32 = 1,
                .pad = 0,
            };
            try device.submitKernel(q, kern, grid, block, 0, std.mem.asBytes(&args), sig);
        } else {
            const args = abi.Hix2Mxfp4MoeArgs{
                .a_va = a_dev.va,
                .a_scale_va = scale_va,
                .c_va = c_dev.va,
                .b_q_va = b_q_dev.va,
                .b_scale_va = b_sc_dev.va,
                .topk_weights_va = weights_dev.va,
                .sorted_token_ids_va = sorted_dev.va,
                .expert_ids_va = experts_dev.va,
                .num_tokens_post_padded_va = pad_dev.va,
                .size_m = @intCast(m),
                .size_n = n,
                .size_k = k,
                .top_k = top_k,
                .expert_weight_stride = @intCast(q_stride / 4), // u32 words
                .expert_scales_stride = @intCast(s_stride),
                .mul_topk_weight = @intFromBool(mode != .routes),
                .output_topk = @intFromBool(sum),
                .use_slc = 0,
                .out_f32 = 1,
            };
            try device.submitKernel(q, kern, grid, block, 0, std.mem.asBytes(&args), sig);
        }
        try device.waitSignal(q, sig, 10_000_000_000);
        try arena.copyOut(device, std.mem.sliceAsBytes(c), c_dev);

        const stats = util.common.compareF32(c[0..count], ref[0..count]);
        const rel_tol = 2.0e-5;
        const abs_tol = 2.0e-4;
        var guard_ok = true;
        for (c[count..]) |v| guard_ok = guard_ok and v == guard;
        const pass = guard_ok and !stats.exceedsRel(rel_tol) and !stats.exceedsAbs(abs_tol);
        try out.print("[{s}] deepseek_mxfp_moe {s} {s} M={d} N={d} K={d}: rel_l2={e:.4} max_abs={e:.4} guard={s}\n", .{
            if (pass) "PASS" else "FAIL", case.kernel, @tagName(mode), m, n, k, stats.rel_l2, stats.max_abs, if (guard_ok) "ok" else "corrupt",
        });
        if (!pass) return error.VerificationFailed;
    }
    return true;
}

pub fn runTestDeepSeekMxfpMoe(
    allocator: std.mem.Allocator,
    io: std.Io,
    device: hal.DeviceHAL,
    q: hal.QueueHandle,
    sig: *hal.Signal,
    hsaco_dir: []const u8,
    mem_kind: hal.MemKind,
    out: anytype,
) !void {
    const module = try device.loadHsacoFile(allocator, io, 0, hsaco_dir, "mxfp_gemm.hsaco");
    const total_cases: usize = cases.len * 3;
    var ran_cases: usize = 0;
    for (cases) |case| {
        if (try runCase(allocator, device, q, sig, module, mem_kind, out, case)) ran_cases += 3;
    }
    const skipped = total_cases - ran_cases;
    if (skipped > 0) {
        try out.print("[PASS] deepseek_mxfp_moe: {d}/{d} MXFP4/MXFP8 routed-expert cases within tolerance ({d} skipped)\n", .{ ran_cases, total_cases, skipped });
    } else {
        try out.print("[PASS] deepseek_mxfp_moe: {d}/{d} MXFP4/MXFP8 routed-expert cases within tolerance\n", .{ ran_cases, total_cases });
    }
}

test "MoE fixture covers every route once with valid expert tiles and padding" {
    for ([_]usize{ 4, 16, 32 }) |tile_m| {
        const m: usize = if (tile_m == 4) 7 else max_m;
        const r = makeRouting(m, tile_m);
        const padded: usize = @intCast(r.num_pad);
        try std.testing.expectEqual(@as(usize, 0), padded % tile_m);
        var counts: [max_routes]usize = @splat(0);
        var hot_blocks: usize = 0;
        var padding: usize = 0;
        for (r.experts[0 .. padded / tile_m], 0..) |expert, block| {
            try std.testing.expect(expert >= 0 and expert < expert_count and expert != 3);
            if (expert == 0) hot_blocks += 1;
            for (r.sorted[block * tile_m ..][0..tile_m]) |id| {
                if (id == m * top_k) {
                    padding += 1;
                    continue;
                }
                try std.testing.expect(id >= 0 and id < m * top_k);
                const route: usize = @intCast(id);
                try std.testing.expectEqual(r.route_experts[route], @as(usize, @intCast(expert)));
                counts[route] += 1;
            }
        }
        for (counts[0 .. m * top_k]) |count| try std.testing.expectEqual(@as(usize, 1), count);
        try std.testing.expect(hot_blocks > 1 and padding > 0);
        try std.testing.expectEqual(@as(i32, 0), r.sorted[padded]);
        try std.testing.expectEqual(@as(i32, 3), r.experts[padded / tile_m]);
    }
}

test "MoE oracle selects each expert and applies route weights" {
    const r = makeRouting(1, 4); // experts 0, 2, 1
    const a = [_]f32{ 2, 3 };
    const w = [_]f32{ 1, 2, 3, 4, 5, 6, 7, 8, 9, 10 };
    var ref: [top_k]f32 = undefined;
    oracle(&r, &a, &w, &ref, 1, 1, 2, .routes);
    try std.testing.expectEqualSlices(f32, &.{ 8, 28, 18 }, &ref);
    oracle(&r, &a, &w, &ref, 1, 1, 2, .weighted_routes);
    try std.testing.expectEqualSlices(f32, &.{ 4, 8.75, 3.375 }, &ref);
    oracle(&r, &a, &w, ref[0..1], 1, 1, 2, .weighted_sum);
    try std.testing.expectEqual(@as(f32, 16.125), ref[0]);
}
